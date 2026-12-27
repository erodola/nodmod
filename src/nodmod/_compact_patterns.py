"""Pattern, order, effect and channel passes for Song.compact."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from ._edit_playback import check_grid_budget
from ._song_util import _rebuild_order_list
from .types import Pattern


def _sequences(song):
    return getattr(song, 'sequences', (song,))


def _pattern_key(pat: Pattern) -> tuple:
    # Include the full cell state (including exceptional pitches) and ignore the
    # storage choice. A sparse pattern must not acquire a grid just for comparison.
    empty = pat._note_class().__getstate__()
    return tuple((ch, row, tuple(state.items())) for ch, row, cell in pat._cells_by_channel()
                 if (state := cell.__getstate__()) != empty)


def _metadata(pat: Pattern) -> dict:
    # This includes e.g. 669 speeds and breaks, MPTM time signatures, swing,
    # plugin commands and opaque records preserved by format-specific writers.
    skip = ('_cells', '_data', '_row_index', '_dbm_index', '_unstored', '_med_missing', '_imf_skipped', '_dbm_skipped')
    return {k: v for k, v in vars(pat).items() if k not in skip}


def _check_patterns(song) -> None:
    if any(song._is_placeholder(pat) for pat in song.patterns) or getattr(song, '_unplayable', None):
        raise ValueError("unstored patterns")
    if getattr(song, '_pnam_key', None) is not None:
        raise ValueError("opaque pattern names")


def _fixed_orders(song, mapping: dict[int, int]) -> None:
    # Some formats keep the markers and orders past an end in a fixed table,
    # distinct from the editable sequence. Never resurrect a missing pattern.
    count = song._fixed_order_count()
    if count:
        raw = song._order_raw
        song._order_raw = bytes(mapping.get(v, v) if v < song._ORDER_SKIP else v for v in raw[:count]) + raw[count:]


def _sync_orders(song) -> None:
    """Reconcile edits before duplicate IDs make skip positions ambiguous."""
    count = song._fixed_order_count()
    if count:
        raw = song._order_raw[:count]
        normalized = song._normalized(raw) if song.file_extension == 'okt' else song._normalized_order_list(list(raw))
        if normalized != list(song.pattern_seq):
            raise ValueError("the editable sequence no longer matches the stored order table")
    if song.file_extension in ('imf', 'stm', 'stx', '669'):
        # IMF attaches skips to surviving entries. The other writers discard
        # the tail after an end marker when the editable sequence has changed.
        song.order_list_raw = song._orders_for_save()
    if song.file_extension == 'med':
        for seq in song.sequences:
            seq.order_list_raw = song._sequence_orders(seq)
    if song.file_extension in ('it', 'mptm', 's3m', 'dbm'):
        for seq in _sequences(song):
            seq.order_list_raw = _rebuild_order_list(seq.order_list_raw, seq.pattern_seq,
                                                     song._ORDER_SKIP, song._ORDER_END)


def remove_unused_patterns(song) -> list[str]:
    _check_patterns(song)
    _sync_orders(song)
    count = song._fixed_order_count()
    if count and any(v < song._ORDER_SKIP and v not in song.pattern_seq for v in song._order_raw[:count]):
        raise ValueError("additional references in stored orders")
    old = len(song.patterns)
    kept = song.remove_unused_patterns()
    if len(kept) == old:
        return []
    _fixed_orders(song, kept)
    return [f"removed pattern {i}" for i in range(old) if i not in kept]


def merge_patterns(song) -> list[str]:
    if song.file_extension == 'dsym':
        # Each order stores its own list of track numbers. The writer already
        # shares identical tracks. Whole pattern aliases cannot survive reload.
        raise ValueError("Digital Symphony stores a track list per order")
    _check_patterns(song)
    _sync_orders(song)
    names = getattr(song, 'pattern_names', [])
    groups: dict[tuple, list[int]] = defaultdict(list)
    mapping: dict[int, int] = {}
    keep: list[int] = []
    actions = []
    delays = song._fine_delays() if song.file_extension == 'stp' else {}
    for i, pat in enumerate(song.patterns):
        name = names[i] if i < len(names) else ''
        # Index a digest-sized key, but require full equality before merging.
        cells = _pattern_key(pat)
        group = groups[name, pat.n_rows, pat.n_channels, tuple(delays.get(id(pat), {}).items()), hash(cells)]
        meta = _metadata(pat)
        for previous in group:
            if meta == _metadata(song.patterns[previous]) and cells == _pattern_key(song.patterns[previous]):
                mapping[i] = mapping[previous]
                actions.append(f"merged pattern {i} into {previous} (now {mapping[i]})")
                break
        else:
            group.append(i)
            mapping[i] = len(keep)
            keep.append(i)
    if not actions:
        return []
    if song.file_extension == 'stp':
        # Preserve storage order and any records that set fractional speed.
        song.pattern_seq = [keep[mapping[v]] if v in mapping else v for v in song.pattern_seq]
        if sorted(song.remove_unused_patterns()) != keep:
            raise ValueError("other unreferenced STP patterns would also be removed")
        return actions
    for seq in _sequences(song):
        seq.pattern_seq = [mapping.get(v, v) for v in seq.pattern_seq]
        if hasattr(seq, 'order_list_raw'):
            seq.order_list_raw = [mapping.get(v, v) if v < song._ORDER_SKIP else v for v in seq.order_list_raw]
    _fixed_orders(song, mapping)
    song.patterns = [song.patterns[i] for i in keep]
    if names:
        song.pattern_names = [names[i] for i in keep if i < len(names)]
    song._patterns_renumbered(mapping)
    return actions


def prune_unreachable_orders(song) -> list[str]:
    """Delete unvisited pattern entries. Keep markers and all positions needed by other sequences."""
    if song.file_extension not in ('mod', 'xm', 's3m', 'it', 'dbm', 'mptm') or getattr(song, '_stk_version', None):
        raise ValueError("format-specific order layout")
    actions = []
    sequences = _sequences(song)
    for idx, seq in enumerate(sequences):
        skip, end = song._ORDER_SKIP, song._ORDER_END
        marked = hasattr(seq, 'order_list_raw')
        raw = _rebuild_order_list(seq.order_list_raw, seq.pattern_seq, skip, end) if marked else seq.pattern_seq
        visited = {row.order_idx for row in song._simulate(sequence=idx)}
        if not visited:
            continue
        # A jump belongs to a pattern, potentially shared by several sequences.
        # In that case only shorten the suffix, leaving all live targets in place.
        last = max(visited)
        drop = {i for i, value in enumerate(raw) if i not in visited and 0 <= value < len(song.patterns)
                and (i > last or len(sequences) == 1)}
        if not drop:
            continue
        positions: dict[int, int] = {}
        kept: list[int] = []
        for i, value in enumerate(raw):
            positions[i] = len(kept)
            if i not in drop:
                kept.append(value)
            else:
                actions.append(f"removed order {i} (pattern {value}) in sequence {idx}")
        restart = song._view_restart_position()
        if marked:
            seq.order_list_raw = kept
            head = kept[:kept.index(end)] if end in kept else kept
            seq.pattern_seq = [v for v in head if v != skip]
        else:
            seq.pattern_seq = kept
        if min(drop) < last:
            check_grid_budget([song])
            song._renumber_jumps(positions.get)
            if restart and restart in positions:
                song.set_restart_position(positions[restart])
    return actions


def remove_empty_channels(song) -> list[str]:
    check_grid_budget([song])
    if any(getattr(p, '_mptm_pc', None) for p in song.patterns) or getattr(song, '_plugin_data', None):
        raise ValueError("plugin channels")
    if song.file_extension in ('mod', 'digi') and any(
            n.period or getattr(n, '_raw_pitch', 0) for p in song.patterns for _, _, n in p._cells_by_channel()):
        raise ValueError("channel count affects mix level")
    highest = 0
    for pat in song.patterns:
        empty = pat._note_class().__getstate__()
        highest = max(highest, max((c for c, _, n in pat._cells_by_channel()
                                    if n.__getstate__() != empty), default=0))
    actions = []
    while song.n_channels > highest + 1:
        ch = song.n_channels - 1
        song.remove_channel(ch)
        actions.append(f"removed channel {ch}")
    return actions


def strip_noop_effects(song: Any) -> list[str]:
    check_grid_budget([song])
    # Only local volume settings on channels that can never start a voice,
    # or local commands on channels whose effects the format itself ignores.
    fmt = song.file_extension
    if fmt not in ('mod', 'xm', 's3m') or getattr(song, '_stk_version', None):
        raise ValueError("no safe effect rule for this format")
    sounding = {c for pat in song.patterns for c, _, n in pat._cells_by_channel()
                if n.period or n.instrument_idx or getattr(n, '_raw_pitch', 0)}
    actions = []
    for i, pat in enumerate(song.patterns):
        for c, r, note in pat._cells_by_channel():
            effect = note.effect
            if not effect:
                continue
            if fmt == 's3m':
                if song.is_channel_enabled(c) or effect[0] not in 'DEFGHIJKLMOPQRUX':
                    continue
            elif c in sounding or not effect.startswith('C'):
                continue
            pat._build_grid_for_edit()
            note.effect = ''
            actions.append(f"removed {effect} at pattern {i}, row {r}, channel {c}")
    return actions
