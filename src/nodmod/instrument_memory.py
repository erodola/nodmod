"""Channel-local instrument (MOD: sample) memory for the resolved read APIs of every format.

In XM and S3M a cell may carry a note without restating its instrument
(instrument ``0`` means "no instrument in this cell"). Playback then uses the
instrument most recently latched on that channel; MOD and the formats built on
it (MTM, DIGI, OKT, SFX, STP) recall the sample number the same way. This module provides
resolved ("effective") read views on top of the raw stored cells.

Resolution rules (shared by every format):

1. A cell with ``instrument_idx > 0`` latches that instrument on its channel.
2. A note-trigger cell is one whose period is a note (not ``''``, ``'off'``, or IT's ``'cut'``/``'fade'``).
3. A note-trigger cell with ``instrument_idx == 0`` resolves to the channel's
   latched instrument.
4. If nothing has been latched on that channel yet, it resolves to ``0``.
5. Empty cells and ``'off'``/``'cut'``/``'fade'`` cells never take an instrument from the latch.
6. Instrument-only cells (no note, ``instrument_idx > 0``) update the latch.

The latch carries across rows and pattern boundaries in traversal order:
order-list order for ``sequence`` scope, played order for ``reachable`` scope.
In played order an XM or MPTM note delayed past the last tick does not latch a number.
Results are cached and invalidated through ``Song._on_mutation()``, which every
nodmod mutator calls. Code that edits ``pattern.data`` directly should call
``song.invalidate_caches()`` afterwards.
"""
from __future__ import annotations

import operator
import copy
from typing import TYPE_CHECKING, Generic, Iterator, NamedTuple, TypeVar

from ._song_util import _parse_effect
from .playback import PlaybackTrace, PlayedRow, pattern_notes, row_cells, row_notes
from .types import Note
from .views import CellView, PlaybackRowView, RowView

if TYPE_CHECKING:
    from .song import Song
    _Host = Song   # type checkers see the mixin as the song it is mixed into
else:
    _Host = object

__all__: list[str] = []

_NON_TRIGGER_PERIODS = frozenset({'', 'off', 'cut', 'fade', 'stp', 'brk'})   # SoundFX stp / brk play no sample


def _delay_skipped(fmt: str, effect: str, speed: int) -> bool:
    """XM EDx and MPTM SDx must trigger inside one repeat to latch an instrument."""
    if len(effect) != 3 or fmt not in ('xm', 'mptm') or effect[:2].upper() != ('ED' if fmt == 'xm' else 'SD'):
        return False
    command = _parse_effect(effect, True)
    return command is not None and max(command[1] & 15, 1 if fmt == 'mptm' else 0) >= speed


def _has_number_only_cells(song: Song) -> bool:
    return any(n.instrument_idx and not n.period for pat in song.patterns for n in pattern_notes(pat))


def _xm_delayed_recall(note: Note) -> bool:
    """A nonzero EDx without a pitch strikes the recalled note at tick x."""
    return not note.period and len(note.effect) == 3 and note.effect[:2].upper() == 'ED' and note.effect[2] != '0'


def _needs_pitch_history(song: Song) -> bool:
    if song.file_extension == 'xm':
        return any(_xm_delayed_recall(n) for pat in song.patterns for n in pattern_notes(pat))
    return song.file_extension in ('it', 'mptm') and _has_number_only_cells(song)


class _Retrigger(NamedTuple):
    pitch: str
    volume: int | None


def _rows_with_retriggers(song: Song, *, resolve: bool) -> Iterator[tuple[PlayedRow, dict[int, _Retrigger]]]:
    """Resolve number-only attacks with the player's actual note and voice history.

    A number may just reset a sounding voice's volume. Only request ticks for
    songs where a number or an XM delay alone could strike a note.
    """
    from ._note_events import _Player
    if not resolve or not _needs_pitch_history(song):
        for played in song._simulate():
            yield played, {}
        return
    player = _Player(song)
    trace = PlaybackTrace(ticks=True)
    for played in song._simulate(trace=trace):
        assert trace.ticks is not None
        triggers: dict[int, _Retrigger] = {}
        attacks = player.play_row(played, trace.ticks)
        if attacks:
            notes = row_notes(song.patterns[played.pattern_idx], played.row)
            for voice in attacks:
                cell = notes[voice.channel]
                if song.file_extension == 'xm':
                    recall = _xm_delayed_recall(cell)
                else:
                    recall = not cell.period and cell.instrument_idx == voice.sound.instrument_idx
                if recall:
                    # Supplying an instrument for an implicit XM attack resets
                    # the channel volume. Remember the level that it inherited.
                    volume = round(voice.volume) if song.file_extension == 'xm' and not cell.instrument_idx else None
                    triggers[voice.channel] = _Retrigger(player.sounds._name(voice.note), volume)
        yield played, triggers


_NoteT = TypeVar('_NoteT', bound=Note)
_CellT = TypeVar('_CellT', bound=Note)


class InstrumentMemoryMixin(Generic[_NoteT], _Host):
    """Resolved instrument-memory read APIs for formats with per-channel instrument recall.

    Mix in before ``Song`` (``class XMSong(InstrumentMemoryMixin[XMNote], Song)``). The
    host class must provide ``get_note_raw(sequence_idx, row, channel)``.
    """

    if TYPE_CHECKING:
        def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> _NoteT: ...
        def get_note_rc(self, sequence_idx: int, row: int, channel: int) -> _NoteT: ...

    # Class-level defaults so caches work regardless of __init__ ordering and
    # for instances created through copy()/load().
    _memory_version: int = 0
    # (version, overrides {(sequence_idx, row, channel): effective}, first_use)
    _memory_sequence_cache: tuple | None = None
    # (version, played_rows, overrides {(visit_idx, channel): effective}, first_use)
    _memory_reachable_cache: tuple | None = None

    def _on_mutation(self) -> None:
        """Invalidate resolved instrument-memory caches after a mutation."""
        self._memory_version += 1
        super()._on_mutation()

    @staticmethod
    def _resolve_effective_instrument(raw_instrument: int, period: str, latched: int) -> tuple[int, int]:
        """Apply the module rules to one cell.

        :return: ``(effective_instrument, new_latched_instrument)``.
        """
        if raw_instrument > 0:
            return raw_instrument, raw_instrument
        if period not in _NON_TRIGGER_PERIODS:
            return latched, latched
        return raw_instrument, latched

    def _resolve_cell_instrument(self, note: Note, latched: int, speed: int | None) -> tuple[int, int]:
        if speed is not None and note.effect and _delay_skipped(self.file_extension, note.effect, speed):
            return 0, latched
        if speed is not None and self.file_extension == 'xm' and not note.instrument_idx and _xm_delayed_recall(note):
            return latched, latched
        return self._resolve_effective_instrument(int(note.instrument_idx), note.period, latched)

    # -- cache builders -------------------------------------------------

    def _memory_resolve_cells(self, rows) -> tuple[dict, list[int]]:
        """Resolve cells for ``rows`` = iterable of ``(key, pattern, row, speed)``.

        Returns a sparse ``{(key, channel): effective}`` dict holding only cells
        whose effective instrument differs from the raw one, plus first-use order.
        """
        latched: dict[int, int] = {}
        overrides: dict[tuple, int] = {}
        seen: set[int] = set()
        first_use: list[int] = []
        resolve = self._resolve_cell_instrument
        for key, pat, row, speed in rows:
            for channel, note in row_cells(pat, row):
                raw = int(note.instrument_idx)
                effective, latched[channel] = resolve(note, latched.get(channel, 0), speed)
                if effective != raw:
                    overrides[(key, channel)] = effective
                if effective > 0 and effective not in seen:
                    seen.add(effective)
                    first_use.append(effective)
        return overrides, first_use

    def _memory_sequence(self) -> tuple[dict, list[int]]:
        """Return ``(overrides keyed by (sequence_idx, row, channel), first_use)`` for sequence scope."""
        cache = self._memory_sequence_cache
        if cache is not None and cache[0] == self._memory_version:
            return cache[1], cache[2]

        def rows():
            for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only=True):
                pat = self.patterns[pattern_idx]
                for row in range(pat.n_rows):
                    yield (sequence_idx, row), pat, row, None

        overrides, first_use = self._memory_resolve_cells(rows())
        flat = {(k[0][0], k[0][1], k[1]): v for k, v in overrides.items()}
        self._memory_sequence_cache = (self._memory_version, flat, first_use)
        return flat, first_use

    def _memory_reachable(self) -> tuple[tuple[PlaybackRowView, ...], dict, list[int]]:
        """Return ``(played_rows, overrides keyed by (visit_idx, channel), first_use)`` for reachable scope."""
        cache = self._memory_reachable_cache
        if cache is not None and cache[0] == self._memory_version:
            return cache[1], cache[2], cache[3]

        played_rows = tuple(self._memory_valid_played_rows())

        def rows():
            for played in played_rows:
                yield played.visit_idx, self.patterns[played.pattern_idx], played.row, played.speed

        overrides, first_use = self._memory_resolve_cells(rows())
        self._memory_reachable_cache = (self._memory_version, played_rows, overrides, first_use)
        return played_rows, overrides, first_use

    def _memory_valid_played_rows(self) -> Iterator[PlaybackRowView]:
        for played in self.iter_playback_rows():
            if 0 <= played.pattern_idx < len(self.patterns) and 0 <= played.row < self.patterns[played.pattern_idx].n_rows:
                yield played

    @staticmethod
    def _memory_view_note(raw_note: _CellT, effective: int | None) -> _CellT:
        """Return ``raw_note`` itself, or a detached copy carrying the effective instrument."""
        if effective is None:
            return raw_note
        resolved = copy.copy(raw_note)
        resolved.instrument_idx = effective
        return resolved

    def _memory_used_instruments(self, scope: str, resolved: bool) -> list[int]:
        """First-use list of instrument indices under ``scope``."""
        return list(dict.fromkeys(instrument for instrument, _ in self._memory_instrument_notes(scope, resolved)))

    def _memory_instrument_notes(self, scope: str, resolved: bool) -> list[tuple[int, str]]:
        """The distinct ``(instrument, period)`` pairs of cells with an instrument, in first-use order.

        The instrument is the effective one when ``resolved`` (see the module
        rules), else the stored one; cells whose instrument is 0 are left out.
        This is what used-instrument and used-sample queries need, found in one
        pass over the pattern columns. Not cached: it reads the cells as they are now.
        """
        if scope == 'reachable':
            return self._played_instrument_notes(resolved)
        runs = [(self.patterns[p], range(self.patterns[p].n_rows))
                for _, p in self._iter_pattern_entries(sequence_only=True)]
        n_channels = max((pat.n_channels for pat, _ in runs), default=0)
        first: dict[tuple[int, str], tuple[int, int]] = {}  # pair -> (row position, channel) of its first use
        non_trigger = _NON_TRIGGER_PERIODS
        for channel in range(n_channels):
            latched = 0
            position = 0
            for pat, rows in runs:
                if channel >= pat.n_channels:
                    position += len(rows)
                    continue
                stored = pat._stored_cells()
                if stored is not None:
                    # The grid is not built: only stored cells can hold an instrument or a note.
                    column = stored.get(channel)
                    if not column:
                        position += len(rows)
                        continue
                    base = position
                    for offset, note in column.items():
                        if offset >= len(rows):
                            continue
                        instrument = note.instrument_idx
                        if instrument:
                            latched = instrument
                        elif resolved and latched and note.period not in non_trigger:
                            instrument = latched
                        else:
                            continue
                        pair = (instrument, note.period)
                        where = (base + offset, channel)
                        known = first.get(pair)
                        if known is None or where < known:
                            first[pair] = where
                    position = base + len(rows)
                    continue
                cells = pat.data[channel]
                for row in rows:
                    note = cells[row]
                    instrument = note.instrument_idx
                    if instrument:
                        latched = instrument
                    elif resolved and latched and note.period not in non_trigger:
                        instrument = latched
                    else:
                        position += 1
                        continue
                    pair = (instrument, note.period)
                    where = (position, channel)
                    known = first.get(pair)
                    if known is None or where < known:  # channels are walked one after another
                        first[pair] = where
                    position += 1
        return sorted(first, key=first.__getitem__)

    def _played_instrument_notes(self, resolved: bool) -> list[tuple[int, str]]:
        """Walk visits in order so speed changes and per-channel pitch memory survive jumps."""
        first: dict[tuple[int, str], None] = {}
        latched: dict[int, int] = {}
        for played, triggers in _rows_with_retriggers(self, resolve=resolved):
            for channel, note in row_cells(self.patterns[played.pattern_idx], played.row):
                if not note.instrument_idx and not note.period and channel not in triggers:
                    continue
                number = note.instrument_idx
                period = note.period
                if resolved:
                    number, latched[channel] = self._resolve_cell_instrument(note, latched.get(channel, 0), played.speed)
                    if not period and channel in triggers:
                        period = triggers[channel].pitch
                if number:
                    first[number, period] = None
        return list(first)

    # -- public read APIs -----------------------------------------------

    def get_note(self, sequence_idx: int, row: int, channel: int, *, resolved: bool = True) -> _NoteT:
        """Return a note cell with raw or effective instrument semantics.

        - ``resolved=True`` (default): a note cell without an instrument reports
          the instrument latched on its channel in order-list (sequence) order.
          See ``nodmod.instrument_memory`` for the exact rules.
        - ``resolved=False``: the stored cell, identical to ``get_note_raw()``.

        The stored (mutable) note object is returned whenever its raw and
        effective instrument agree. Otherwise a detached copy carrying the
        effective instrument is returned; edit cells through the setters or
        ``get_note_raw()``, not through such a copy.
        """
        raw_note = self.get_note_raw(sequence_idx, row, channel)
        if not resolved:
            return raw_note
        overrides, _ = self._memory_sequence()
        try:
            override = overrides.get((sequence_idx, row, channel))
        except TypeError:       # 0-d numpy arrays (get_note_raw took them): looked up by the ints they hold
            override = overrides.get((operator.index(sequence_idx), operator.index(row), operator.index(channel)))
        return self._memory_view_note(raw_note, override)

    def iter_cells(self, *, sequence_only: bool = True, resolved: bool = True) -> Iterator[CellView]:
        """Yield immutable cell snapshots.

        With ``resolved=True`` (default) and ``sequence_only=True``,
        ``CellView.instrument_idx`` is the effective instrument under channel
        instrument memory. With ``resolved=False`` or ``sequence_only=False``
        (pattern pool order has no playback context) raw stored values are used.
        """
        if not resolved or not sequence_only:
            yield from super().iter_cells(sequence_only=sequence_only)
            return
        overrides, _ = self._memory_sequence()
        make_view = self._make_cell_view
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only=True):
            for row, channel, note in self.patterns[pattern_idx]._cells_by_row():
                effective = overrides.get((sequence_idx, row, channel))
                if effective is not None:
                    note = self._memory_view_note(note, effective)
                yield make_view(sequence_idx=sequence_idx, pattern_idx=pattern_idx, row=row, channel=channel,
                                note=note)

    def iter_rows(self, *, sequence_only: bool = True, reachable_only: bool = False,
                  resolved: bool = True) -> Iterator[RowView]:
        """Yield immutable row snapshots.

        With ``resolved=True`` (default), ``CellView.instrument_idx`` follows
        channel instrument memory in sequence order, or in played order when
        ``reachable_only=True``. With ``resolved=False`` raw stored values are used.
        """
        if not resolved or (not sequence_only and not reachable_only):
            yield from super().iter_rows(sequence_only=sequence_only, reachable_only=reachable_only)
            return

        if reachable_only:
            played_rows, overrides, _ = self._memory_reachable()
            for played in played_rows:
                pat = self.patterns[played.pattern_idx]
                yield RowView(
                    sequence_idx=played.sequence_idx,
                    pattern_idx=played.pattern_idx,
                    row=played.row,
                    cells=tuple(
                        self._make_cell_view(
                            sequence_idx=played.sequence_idx,
                            pattern_idx=played.pattern_idx,
                            row=played.row,
                            channel=channel,
                            note=self._memory_view_note(
                                pat.data[channel][played.row], overrides.get((played.visit_idx, channel))
                            ),
                        )
                        for channel in range(pat.n_channels)
                    ),
                )
            return

        overrides, _ = self._memory_sequence()
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only=True):
            pat = self.patterns[pattern_idx]
            for row in range(pat.n_rows):
                yield RowView(
                    sequence_idx=sequence_idx,
                    pattern_idx=pattern_idx,
                    row=row,
                    cells=tuple(
                        self._make_cell_view(
                            sequence_idx=sequence_idx,
                            pattern_idx=pattern_idx,
                            row=row,
                            channel=channel,
                            note=self._memory_view_note(pat.data[channel][row], overrides.get((sequence_idx, row, channel))),
                        )
                        for channel in range(pat.n_channels)
                    ),
                )
