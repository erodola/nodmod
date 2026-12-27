"""Split a song into independently editable copies that share its playback clock."""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, TypeVar, cast

from ._edit_playback import GlobalVolumes, VolumeRow, check_grid_budget
from .effects import _played_effect_letter
from .instrument_memory import _NON_TRIGGER_PERIODS, _Retrigger, _delay_skipped, _rows_with_retriggers
from .playback import PlayedRow, row_cells
from .types import Note, Pattern

if TYPE_CHECKING:
    from .itsong import ITSong
    from .song import Song
    from .types import ITNote, XMNote

_SongT = TypeVar('_SongT', bound='_SongStemsMixin')


class _SongStemsMixin:
    def split_stems(self: _SongT, *, by: str = 'channel', prune_unused: bool = True) -> dict[int, _SongT]:
        """Return independent songs keyed by original channel (0-based) or sound number (1-based).

        Follow the rows played by :meth:`iter_playback_rows`. A channel is active if it has a
        pitched note. Instruments include numbers set without a note. Where notes name samples
        directly, 'instrument' and 'sample' are equivalent. With a keyboard map, 'sample' uses
        the sample selected by each pitch, numbered as in :meth:`iter_samples`.

        Global effects stay in place. Notes that recall a number follow channel memory in played
        order, detaching shared patterns when needed. Separating tracker cells can change how
        individual notes sound. Removing a trigger can let the preceding note ring longer.

        :param by: 'channel', 'instrument' or 'sample'.
        :param prune_unused: Remove unused instruments and samples and renumber references in
            each stem. False keeps the original banks and numbers.
        :raises TypeError: Invalid argument type.
        :raises ValueError: Unknown grouping, conflicting assignments within one order, or a
            stem that cannot preserve the song's timing.
        :raises RuntimeError: Playback exceeds the usual 250,000-row limit.
        """
        if not isinstance(by, str):
            raise TypeError(f"Invalid by {by!r} (expected a string).")
        if by not in ('channel', 'instrument', 'sample'):
            raise ValueError(f"Invalid by {by!r} (expected 'channel', 'instrument' or 'sample').")
        if type(prune_unused) is not bool:
            raise TypeError(f"Invalid prune_unused {prune_unused!r} (expected True or False).")

        source = cast('Song', self)
        retriggers: dict[tuple[int, int], _Retrigger] = {}
        rows = []
        for visit, (played, triggers) in enumerate(_rows_with_retriggers(source, resolve=by != 'channel')):
            rows.append(played)
            for ch, trigger in triggers.items():
                retriggers[visit, ch] = trigger
        if not rows:
            return {}
        check_grid_budget([source])
        reader = GlobalVolumes(source)
        volumes = [reader.read(source.patterns[r.pattern_idx], r.row) for r in rows]
        clock = _clock(source, rows)
        if by == 'channel':
            groups = _channels(source, rows)
        else:
            groups = _sounds(source, clock, rows, by, retriggers)
        _pack_grids(clock)
        stems: dict[int, _SongT] = {}
        for key in sorted(groups):
            stem = clock.copy()
            for pattern, channel, row, note, number in groups[key]:
                cell = copy.copy(note)
                if number:
                    cell.instrument_idx = number
                stem.patterns[pattern].data[channel][row] = cell
            stem._on_mutation()
            if prune_unused:
                if stem.file_extension in ('it', 'mptm'):
                    it = cast('ITSong', stem)
                    if not it.uses_instruments:
                        # Every keyboard is dormant and would retain stale sample indices.
                        it.instruments.clear()
                stem._remove_unused_sounds()
            _pack_grids(stem)
            _check_timing(stem, rows, volumes, by, key)
            stems[key] = cast(_SongT, stem)
        return stems


def _pack_grids(song: Song) -> None:
    """Avoid retaining a full empty grid for each channel in every stem.

    Only plain grids can be rebuilt from their cells alone. Leave patterns
    with format-specific metadata or cached source records intact.
    """
    if song.file_extension not in ('mod', 'xm', 'it', 'mptm', 's3m'):
        return
    for i, pat in enumerate(song.patterns):
        if type(pat) is not Pattern or vars(pat).keys() != {'n_rows', 'n_channels', '_note_class', '_data'}:
            continue
        cells: dict[int, dict[int, Note]] = {}
        empty = pat._note_class().__getstate__()
        for ch, column in enumerate(pat.data):
            for row, note in enumerate(column):
                if note.__getstate__() != empty:
                    cells.setdefault(ch, {})[row] = note
        song.patterns[i] = Pattern._from_cells(pat.n_rows, pat.n_channels, pat._note_class, cells)


def _check_timing(stem: Song, rows: list[PlayedRow], volumes: list[VolumeRow], by: str, key: int) -> None:
    """Only pattern numbers may differ, when a repeated order needed a copy."""
    actual = stem._simulate()
    reader = GlobalVolumes(stem)
    for expected, commands in zip(rows, volumes):
        played = next(actual, None)
        if played is None or played._replace(pattern_idx=expected.pattern_idx) != expected:
            raise ValueError(f"Splitting by {by} would change timing in stem {key} at "
                             f"order {expected.order_idx}, row {expected.row}.")
        if reader.read(stem.patterns[played.pattern_idx], played.row) != commands:
            raise ValueError(f"Splitting by {by} would change global volume in stem {key} at "
                             f"order {expected.order_idx}, row {expected.row}.")
    if next(actual, None) is not None:
        raise ValueError(f"Splitting by {by} would make stem {key} play extra rows.")


def _clock(song: Song, rows: list[PlayedRow]) -> Song:
    """Use each format's own clearing rules, including effect-column precedence and SoundFX breaks."""
    clock = song.copy()
    for channel in range(clock.n_channels):
        clock.clear_channel_notes(channel)
    if song.file_extension in ('imf', 'dbm'):
        # The two effect columns compete for one slot. Clearing local commands can
        # expose a timing effect, and DBM can move one to a newly free channel.
        before, after = song._timing_setup().commands, clock._timing_setup().commands
        for played in rows:
            p, row = played.pattern_idx, played.row
            if before(song.patterns[p], row) != after(clock.patterns[p], row):
                for channel, note in row_cells(song.patterns[p], row):
                    target = clock.patterns[p].data[channel][row]
                    target.effect = note.effect
                    setattr(target, 'effect2', getattr(note, 'effect2'))
    elif song.file_extension in ('it', 'mptm', 's3m'):
        # S00 may recall a pattern loop. Keep the S command memory on channels that use
        # it, even a local Sxx that stops a later S00 recalling an earlier SBx.
        recall = {c for pat in song.patterns for c, _, note in pat._cells_by_channel()
                  if note.effect[1:] == '00' and _played_effect_letter(note.effect) == 'S'}
        it = cast('ITSong', song) if song.file_extension in ('it', 'mptm') else None
        ignored = (it._cell_is_ignored if it is not None and it.uses_instruments and it._ignores_unmapped_cells()
                   else None)
        last: list[int | None] = [0] * song.n_channels
        for played in rows:
            pat = song.patterns[played.pattern_idx]
            for channel, note in row_cells(pat, played.row):
                target = clock.patterns[played.pattern_idx].data[channel][played.row]
                if ignored is not None and ignored(cast('ITNote', note), channel, last):
                    # An unmapped IT note can suppress its whole cell, including the effect.
                    target.effect = ''
                elif len(note.effect) == 3:
                    # Commands beyond Z can play as ordinary command letters.
                    letter = _played_effect_letter(note.effect)
                    special = letter == 'S' and (channel in recall or note.effect[1] in '6BE')
                    if special or letter in clock.GLOBAL_EFFECTS:
                        target.effect = note.effect
    return clock


# Each entry restores a cell to the cleared grid. A nonzero final field writes
# a number explicitly when the cell that supplied it belongs to another sample.
_Groups = dict[int, list[tuple[int, int, int, Note, int]]]


def _channels(song: Song, rows: list[PlayedRow]) -> _Groups:
    active = {channel for played in rows
              for channel, note in row_cells(song.patterns[played.pattern_idx], played.row)
              if note.period not in _NON_TRIGGER_PERIODS}
    groups: _Groups = {channel: [] for channel in active}
    for pattern, pat in enumerate(song.patterns):
        for channel, row, note in pat._cells_by_channel():
            if channel in active and not note.is_empty():
                groups[channel].append((pattern, channel, row, note, 0))
    return groups


def _sample_number(song: Song, number: int, period: str, first: list[int]) -> int:
    """The sample a mapped note selects, flattened in iter_samples order."""
    instruments = getattr(song, 'instruments', ())
    if not 1 <= number <= len(instruments) or period in _NON_TRIGGER_PERIODS:
        return 0
    inst = instruments[number - 1]
    if song.file_extension == 'gt2':
        slot, _, _ = getattr(song, '_resolve_sample')(number, song._note_number(period))
        return int(slot)
    if song.file_extension in ('it', 'mptm'):
        it = cast('ITSong', song)
        sample = inst.keyboard[it.note_index(period)][1]
        return int(sample) if 1 <= sample <= len(it.samples) else 0
    if song.file_extension == 'xm':
        local = inst.sample_map[song.note_to_index(period)] if inst.sample_map else 0
    else:                                                   # IMF, MDL and AMS
        local = getattr(song, '_mapped_sample')(inst, period)
    if local is None or not 0 <= local < len(inst.samples):
        return 0
    return first[number - 1] + int(local)


# (channel, row) -> (stem, explicit replacement number, inherited attack, original cell).
_Assignments = dict[tuple[int, int], tuple[int, int, _Retrigger | None, Note]]


def _sounds(song: Song, clock: Song, rows: list[PlayedRow], by: str,
            retriggers: dict[tuple[int, int], _Retrigger]) -> _Groups:
    """Resolve the original cells before removing anything that could supply a later note's number."""
    mapped = by == 'sample' and (song.file_extension in ('xm', 'imf', 'mdl', 'ams')
                                 or getattr(song, 'uses_instruments', False))
    first: list[int] = []
    if mapped and song.file_extension not in ('it', 'mptm', 'gt2'):
        flat = 1
        for inst in getattr(song, 'instruments'):
            first.append(flat)
            flat += len(inst.samples)

    resolve = song._resolve_cell_instrument
    assert resolve is not None
    latched = [0] * song.n_channels
    owner = [0] * song.n_channels
    pitch_owner = [0] * song.n_channels
    supplied_by = [0] * song.n_channels
    orders: dict[tuple[int, int, int | None], _Assignments] = {}
    for visit, played in enumerate(rows):
        p, row = played.pattern_idx, played.row
        assignments = orders.setdefault((p, played.order_idx, played.sequence_idx), {})
        for channel, note in row_cells(song.patterns[p], row):
            if note.is_empty() or note._fields() == clock.patterns[p].data[channel][row]._fields():
                continue
            if _delay_skipped(song.file_extension, note.effect, played.speed):
                continue
            previous_number = latched[channel]
            number, latched[channel] = resolve(note, previous_number, played.speed)
            attack = retriggers.get((visit, channel))
            period = attack.pitch if attack else note.period
            previous = owner[channel]
            explicit = 0
            if number or note.period not in _NON_TRIGGER_PERIODS:
                if mapped:
                    if not period and number == previous_number and song.file_extension in ('it', 'mptm'):
                        sample = previous  # an unchanged, still-sounding voice
                    else:
                        sample = _sample_number(song, number, period, first)
                    if note.instrument_idx:
                        supplied_by[channel] = sample
                    elif sample != supplied_by[channel]:
                        explicit = number
                    owner[channel] = sample
                else:
                    owner[channel] = number
            # Releases, volume changes and local effects follow the preceding sound.
            # Only actual attacks have a resolved pitch. A skipped delayed note
            # can belong to this stem without supplying the pitch it needs.
            if attack and song.file_extension == 'xm' and pitch_owner[channel] == owner[channel]:
                attack = None  # The stem still has the note that EDx recalls.
            if attack and not note.instrument_idx:
                explicit = number
            if period not in _NON_TRIGGER_PERIODS:
                pitch_owner[channel] = owner[channel]
            assignment = owner[channel], explicit, attack, note
            if assignments.setdefault((channel, row), assignment) != assignment:
                raise ValueError(f"Cannot split by {by}: order {played.order_idx}, row {row}, channel {channel} "
                                 "needs different cells on successive loop visits.")

    # Distinct orders can share a grid except where the same cell needs different owners.
    patterns: dict[int, _Assignments] = {}
    for (p, order, position), cells in orders.items():
        current = patterns.setdefault(p, {})
        if any(current.get(at, value) != value for at, value in cells.items()):
            if position is None or position >= len(clock.pattern_seq) or clock.pattern_seq[position] != p:
                raise ValueError(f"Cannot detach shared pattern {p} at order {order} to split by {by}.")
            p = clock.detach_pattern(position)
            current = patterns[p] = {}
        current.update(cells)

    groups: _Groups = {}
    for pattern, cells in patterns.items():
        for (channel, row), (key, explicit, attack, note) in cells.items():
            if key:
                if attack:
                    note = copy.copy(note)
                    note.period = attack.pitch
                    if attack.volume is not None:
                        xm = cast('XMNote', note)
                        if not xm.vol_cmd:
                            xm.vol_cmd, xm.vol_val = 'v', attack.volume
                        elif xm.vol_cmd != 'v':
                            raise ValueError(f"Cannot preserve inherited XM volume at pattern {pattern}, "
                                             f"row {row}, channel {channel} with an occupied volume column.")
                groups.setdefault(key, []).append((pattern, channel, row, note, explicit))
    return groups
