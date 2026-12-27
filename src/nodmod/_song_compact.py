"""Opt-in, same-format compaction. Candidates are checked on independent song copies."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from typing import TYPE_CHECKING, Iterator, cast

from . import _compact_patterns as _patterns, _compact_samples as _samples
from .playback import PlaybackTrace, row_notes

if TYPE_CHECKING:
    from .song import Song
    from .views import SubsongInfo


@dataclass(frozen=True, slots=True)
class CompactReport:
    """Sizes from the format's default writer and an ordered record of the compaction passes.

    ``actions`` uses the indices at the start of each pass. ``skipped`` includes disabled
    passes, passes with nothing to do and changes declined by the safety checks.
    PCM savings count uncompressed sample bytes, independently of the file's encoding.
    """

    bytes_before: int
    bytes_after: int
    patterns_merged: int
    patterns_removed: int
    orders_removed: int
    instruments_removed: int
    samples_removed: int
    samples_trimmed: int
    samples_reduced: int
    samples_made_mono: int
    pcm_bytes_saved: int
    channels_removed: int
    effects_removed: int
    actions: tuple[str, ...]
    skipped: tuple[str, ...]

    @property
    def bytes_saved(self) -> int:
        """Bytes saved on disk with the default writer."""
        return self.bytes_before - self.bytes_after


class _SongCompactMixin:
    def compact(
        self, *, merge_patterns: bool = True, remove_unused_patterns: bool = True,
        remove_unused_instruments: bool = True, remove_unused_samples: bool = True,
        trim_samples: bool = True, reduce_bit_depth: bool = True, stereo_to_mono: bool = True,
        prune_unreachable_orders: bool = False, remove_empty_channels: bool = False,
        strip_noop_effects: bool = False,
    ) -> CompactReport:
        """Compact this song in place and return a :class:`CompactReport`.

        All switches are independent. By default all orders (even hidden subsongs) are
        retained. Opt into discarding unplayed orders, dropping empty trailing channels
        and stripping provable no-op effects separately. Use ``song.copy().compact()``
        to preview savings. ``optimize()`` is an alias.
        """
        return _compact(cast('Song', self), {
            'prune_unreachable_orders': prune_unreachable_orders,
            'remove_unused_patterns': remove_unused_patterns,
            'strip_noop_effects': strip_noop_effects,
            'remove_empty_channels': remove_empty_channels,
            'merge_patterns': merge_patterns,
            'remove_unused_instruments': remove_unused_instruments,
            'remove_unused_samples': remove_unused_samples,
            'trim_samples': trim_samples,
            'reduce_bit_depth': reduce_bit_depth,
            'stereo_to_mono': stereo_to_mono,
        })

    optimize = compact


def _playback(song: Song, sequence: int | None, start: int | None, pruning: bool) -> Iterator[tuple]:
    """Compare row timing, loop entry and resolved note lives for one start."""
    trace = PlaybackTrace(ticks=True)
    positions: dict[int, int] = {}
    for row in song._simulate(sequence=sequence, start_order=start, trace=trace):
        # Pruning can renumber orders. Identify each by its first visit instead.
        order = positions.setdefault(row.order_idx, len(positions)) if pruning else row.order_idx
        notes = row_notes(song.patterns[row.pattern_idx], row.row)
        yield (order, row.row, row.start, row.end, row.speed, row.tempo, trace.ticks,
               tuple((ch, n.instrument_idx, n.period) for ch, n in enumerate(notes)
                     if n.instrument_idx or n.period))
    end = trace.end
    assert end is not None
    target = end.loop_order
    if pruning and target is not None:
        target = positions[target]
    yield end.reason, end.intro_seconds, end.loop_seconds, target, end.loop_row, end.restarts
    for e in song.iter_note_events(sequence=sequence, start_order=start):
        yield (e.channel, e.start_sec, e.end_sec, e.period, e.midi_note, e.instrument_idx,
               e.sample_idx, e.volume, e.end_reason, e.row)


def _subsongs(song: Song) -> dict[int | None, list[SubsongInfo]]:
    # Discovery puts the selected sequence first. DBM doesn't store that selection.
    found: dict[int | None, list[SubsongInfo]] = {seq: [] for seq in song._subsong_sequences()}
    for sub in song.discover_subsongs():
        found[sub.sequence_idx].append(sub)
    return found


def _verify(before: Song, after: Song, size: int, name: str) -> int:
    from ._musical_diff import _compare
    from .loader import load_song_from_bytes

    data = after.copy().to_bytes()
    if len(data) > size:
        raise ValueError("the file would grow")
    restored = load_song_from_bytes(data, filename='song.' + after.file_extension)
    try:
        after._check_same_format(restored, 'compact')
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    if restored.load_warnings:
        raise ValueError("the format did not reload cleanly")

    # All starts, including those past a jump or end marker, must survive.
    # Only explicit order pruning can discard a subsong or renumber a jump.
    pruning = name == 'prune_unreachable_orders'
    starts = _subsongs(after)
    if _subsongs(restored) != starts or not pruning and _subsongs(before) != starts:
        raise ValueError("subsongs or loop points changed in memory or after reload")
    # Two passes intentionally rewrite commands. Compare those with their new
    # spelling. Read a copy so resolving sounds keeps the candidate lazy.
    expected = (after if pruning or name == 'strip_noop_effects' else before).copy()
    for sequence, subsongs in starts.items():
        if sequence is not None:
            getattr(expected, 'select_sequence')(sequence)
            getattr(restored, 'select_sequence')(sequence)
        for start in [None, *(sub.start_order for sub in subsongs[1:])]:
            songs = (after, restored) if pruning and start is not None else (before, after, restored)
            walks = (_playback(song, sequence, start, pruning) for song in songs)
            for rows in zip_longest(*walks):
                if any(row != rows[0] for row in rows[1:]):
                    raise ValueError("playback changed in memory or after reload")
            if next(_compare(expected, restored, 0, False, start_order=start), None) is not None:
                raise ValueError("resolved sounds or commands changed on reload")
    return len(data)


_PASSES = {
    'prune_unreachable_orders': ('orders_removed', _patterns.prune_unreachable_orders),
    'remove_unused_patterns': ('patterns_removed', _patterns.remove_unused_patterns),
    'strip_noop_effects': ('effects_removed', _patterns.strip_noop_effects),
    'merge_patterns': ('patterns_merged', _patterns.merge_patterns),
    'remove_empty_channels': ('channels_removed', _patterns.remove_empty_channels),
    'remove_unused_instruments': ('instruments_removed', _samples.remove_unused_instruments),
    'remove_unused_samples': ('samples_removed', _samples.remove_unused_samples),
    'trim_samples': ('samples_trimmed', None),
    'reduce_bit_depth': ('samples_reduced', None),
    'stereo_to_mono': ('samples_made_mono', None),
}


def _compact(song: Song, flags: dict[str, bool]) -> CompactReport:
    for name, enabled in flags.items():
        if not isinstance(enabled, bool):
            raise TypeError(f"{name} must be a bool (got {enabled!r}).")
    original_size = size = len(song.copy().to_bytes())
    current = song.copy()
    original_pcm = _samples.pcm_size(current)
    actions: list[str] = []
    skipped: list[str] = []
    counts: dict[str, int] = {}
    for name, (field, apply) in _PASSES.items():
        counts[field] = 0
        if not flags[name]:
            skipped.append(f"{name}: disabled")
            continue
        candidate = current.copy()
        reasons: list[str] = []
        try:
            edits = apply(candidate) if apply else _samples.edit_pcm(candidate, name, reasons)
            if edits:
                candidate._on_mutation()
                new_size = _verify(current, candidate, size, name)
                actions.extend(f"{name}: {detail}" for detail in edits)
                actions.append(f"{name}: {size} -> {new_size} bytes")
                counts[field] = len(edits)
                current, size = candidate, new_size
            elif not reasons:
                reasons.append("nothing to change")
        except (ValueError, IndexError, NotImplementedError, RuntimeError, OverflowError) as exc:
            reasons.append(str(exc))
        skipped.extend(f"{name}: {reason}" for reason in reasons)
    if actions:
        song.__dict__ = current.__dict__
    return CompactReport(bytes_before=original_size, bytes_after=size, actions=tuple(actions),
                         skipped=tuple(skipped), pcm_bytes_saved=original_pcm - _samples.pcm_size(current),
                         **counts)
