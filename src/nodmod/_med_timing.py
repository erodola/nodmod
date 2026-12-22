"""MEDSong's timing: play rules, tempo modes and the played cells (a mixin of :class:`~nodmod.MEDSong`)."""

from __future__ import annotations

import collections.abc
import copy
import struct

from typing import Any, Iterator, cast

from ._effect_helpers import _timing_kind
from ._song_timing import _SongTimingMixin
from ._song_util import _index
from .playback import ORDER_END, ORDER_SKIP, PlaybackTrace, PlayedRow, simulate as _playback_simulate, TimingSetup
from .types import Note, Pattern
from .medsong import (
    _CMD_JUMP, _CMD_STOP, _effect_bytes, _HELPER_ROW, _is_hex, _K_BREAK, _K_EXTENDED, _K_JUMP, _K_NONE, _K_PANNING,
    _K_SPEED, _K_TEMPO, _K_VOLUME, _K_XPARAM, _MEDSongBase, _PAGE_COLUMNS, _paged_cells, _SECTIONS_MAX, _set_tempo,
    _TEMPO_RULE, _timing_words, FLAG_VOLHEX, MEDNote
)


class _MEDTimingMixin(_MEDSongBase):
    """MEDSong's timing methods; composed into :class:`~nodmod.MEDSong`."""

    # Timing --------------------------------------------------------------------------

    def _played_rows(self, pat: Pattern) -> list[list[tuple[int, str, Any]]]:
        """The timing commands of each row of a block, in the IT letters the playback rules read (``e_commands`` off).

        ``09xx`` (1-32) sets the speed; ``0F01``-``0FF0`` the tempo, rounded to the whole BPM. A tempo
        past 255 BPM needs the next row of its track for its low byte: on a block's last row, or when
        that cell's command takes its place (see ``_keeps_tempo_byte``), it plays at 255 BPM. ``0F00``
        breaks to row 0 of the next block, ``1Dxx`` to row ``xx``; ``0Bxx`` jumps; ``16xx`` loops (``x``
        from 0 to 15); the rightmost ``1Exx`` repeats the row ``xx`` times (at most 15).
        """
        n_rows, n_ch = pat.n_rows, self._stored_tracks(pat)
        columns: dict[int, dict[int, Note]] = {}
        stored = pat._stored_cells()
        if stored is not None:
            columns = {ch: dict(rows) for ch, rows in stored.items() if ch < n_ch}
        else:
            for ch in range(min(n_ch, len(pat.data))):
                columns[ch] = {row: note for row, note in enumerate(pat.data[ch])
                               if note.effect or getattr(note, 'effect2', '') or getattr(note, 'effect3', '')
                               or getattr(note, 'effect4', '')}
        more = self._more_pages(pat, n_ch)
        if more or any(getattr(note, 'effect2', '') or getattr(note, 'effect3', '') or getattr(note, 'effect4', '')
                       for column in columns.values() for note in column.values()):
            return self._played_paged_rows(pat, columns, more, n_ch)
        out: list[list[tuple[int, str, Any]]] = [[] for _ in range(n_rows)]
        delays: dict[int, int] = {}
        for ch in sorted(columns):
            column = columns[ch]
            for row, note in column.items():
                effect = note.effect
                if row >= n_rows or len(effect) != 4:
                    continue
                command, param = int(effect[:2], 16), int(effect[2:], 16)
                if command == 0x09 and 0 < param <= 0x20:
                    out[row].append((ch, 'A', param))
                elif command == 0x0F and param == 0:
                    out[row].append((ch, 'C', 0))
                elif command == 0x0F and param <= 0xF0:
                    out[row].append((ch, 'T', self._command_tempo(pat, column, row, effect)))
                elif command == 0x0B:
                    out[row].append((ch, 'B', param))
                elif command == 0x1D:
                    out[row].append((ch, 'C', param))
                elif command == 0x16:
                    out[row].append((ch, 'S', 0xB0 | min(param, 15)))
                elif command == 0x1E:
                    delays[row] = 0xE0 | min(param, 15)      # the rightmost one counts
        for row, param in delays.items():
            out[row].append((n_ch, 'S', param))
        for commands in out:
            commands.sort(key=lambda command: command[0])
        return out

    def _more_pages(self, pat: Pattern, n_ch: int) -> list[tuple[int, bytes]]:
        """The command pages past the first three a block stores, while it keeps its size: ``(index of the page's
        command data, its cells)`` for each page that holds a command, its cells in the block's channels and
        rows as they are now (see :meth:`_moved`)."""
        pages = getattr(pat, '_med_pages', None)
        raw = getattr(pat, '_med_raw', None)
        if not pages or len(pages) <= len(_PAGE_COLUMNS) or raw is None or (pat.n_rows, n_ch) != raw[:2]:
            return []
        return [(1 + k, self._moved(pat, page, 2)) for k, page in enumerate(pages) if k >= len(_PAGE_COLUMNS)
                and page is not None and any(page)]

    @staticmethod
    def _follows_moves(pat: Pattern) -> bool:
        """Whether a block keeps data of its cells nodmod does not model (command data, the command pages past
        the third), which follows them as channels and rows move (see :meth:`_moved`)."""
        return getattr(pat, '_med_cmdext', None) is not None or len(getattr(pat, '_med_pages', None) or ()) > \
            len(_PAGE_COLUMNS)

    @staticmethod
    def _moved(pat: Pattern, data: bytes, width: int) -> bytes:
        """Data a block stores per cell (``width`` bytes each, row by row) in its channels and rows as they are
        now, as they moved since loaded (``swap_channels``, ``shift_pattern``, ...); a cell that moved in from
        none loaded gets zeros."""
        chmap = getattr(pat, '_med_chmap', None)
        rowmap = getattr(pat, '_med_rowmap', None)
        raw = getattr(pat, '_med_raw', None)
        if (chmap is None and rowmap is None) or raw is None:
            return data
        old_rows, tracks = raw[:2]
        out = bytearray(len(data))
        for row in range(min(pat.n_rows, len(data) // (width * tracks))):
            origin = rowmap[row] if rowmap is not None and row < len(rowmap) else (row if rowmap is None else None)
            if origin is None or origin >= old_rows:
                continue
            for ch in range(tracks):
                source = chmap[ch] if chmap is not None and ch < len(chmap) else (ch if chmap is None else None)
                if source is None or source >= tracks:
                    continue
                at, was = (row * tracks + ch) * width, (origin * tracks + source) * width
                out[at:at + width] = data[was:was + width]
        return bytes(out)

    def _played_paged_rows(self, pat: Pattern, columns: dict[int, dict[int, Note]], more: list[tuple[int, bytes]],
                           n_ch: int) -> list[list[tuple[int, str, Any]]]:
        """``_played_rows`` for a block with command pages (see ``_paged_track``)."""
        out: list[list[tuple[int, str, Any]]] = [[] for _ in range(pat.n_rows)]
        delays: dict[int, int] = {}
        extra = self._extra_now(pat, n_ch)
        for ch in range(n_ch):
            for row, commands in self._paged_timing(pat, columns.get(ch, {}), ch, n_ch, more, extra).items():
                for letter, param in commands:
                    if letter == 'S' and param >> 4 == 0xE:
                        delays[row] = param              # the rightmost one counts
                    else:
                        out[row].append((ch, letter, param))
        for row, param in delays.items():
            out[row].append((n_ch, 'S', param))
        return out

    def _paged_timing(self, pat: Pattern, column: dict[int, Note], ch: int, n_ch: int, more: list[tuple[int, bytes]],
                      extra: list[bytes | None] | None) -> dict[int, list[tuple[str, int]]]:
        """The timing commands ``(letter, parameter)`` each row of a track of a block with command pages
        plays (``column``: its cells by row; ``more``: the block's pages past the third; ``extra``: its
        command data, see :meth:`_extra_now`)."""
        played = self._track_played(pat, column, ch, n_ch, more, extra)
        out: dict[int, list[tuple[str, int]]] = {}
        for row, (kind, param) in played.items():
            if kind in (_K_TEMPO, _K_BREAK, _K_JUMP):
                below = played.get(row + 1)
                if below is not None and below[0] == _K_XPARAM:
                    param = param << 8 | below[1]    # the low byte the row below holds
            if kind == _K_SPEED:
                out.setdefault(row, []).append(('A', param))
            elif kind == _K_TEMPO:
                if param:
                    out.setdefault(row, []).append(('T', min(param, self.MAX_TEMPO)))
            elif kind == _K_BREAK:
                out.setdefault(row, []).append(('C', param))
            elif kind == _K_JUMP:
                out.setdefault(row, []).append(('B', param))
            elif kind == _K_EXTENDED and param >> 4 == 0x6:
                out.setdefault(row, []).append(('S', 0xB0 | param & 0x0F))
            elif kind == _K_EXTENDED and param >> 4 == 0xE:
                out.setdefault(row, []).append(('S', param))
        return out

    def _jump_place(self, pat: Pattern) -> tuple[int, int] | None:
        """``(row, channel)`` where a play sequence's jump command goes in the block played before it, or None.

        The jump goes on the block's last row, into the first channel whose command slot is free (channels
        past the block's tracks, up to the song's width and at least 4, are), else into the first one
        holding a panning command (which then plays from the volume column); on a row with neither, on the
        row before. A row that already has a jump keeps its own, and the command is not written.
        """
        n_ch = self._stored_tracks(pat)
        more = self._more_pages(pat, n_ch)
        columns = self._block_columns(pat, n_ch)
        extra = self._extra_now(pat, n_ch)
        tracks = [self._track_played(pat, columns[ch], ch, n_ch, more, extra) for ch in range(n_ch)]
        width = max(4, self.n_channels, n_ch)
        for row in range(pat.n_rows - 1, -1, -1):
            kinds = [track.get(row, (_K_NONE, 0))[0] for track in tracks]
            if _K_JUMP in kinds:
                return None
            free = [ch for ch, kind in enumerate(kinds) if kind == _K_NONE] + list(range(n_ch, width))
            free += [ch for ch, kind in enumerate(kinds) if kind == _K_PANNING]   # (moves to the volume column)
            if free:
                return row, free[0]
        return None

    def _extra_now(self, pat: Pattern, n_ch: int) -> list[bytes | None] | None:
        """A block's command data as it plays: the block's array first, then the array of each command page
        (None: none, as zeros), or None for a block without command data (see :meth:`_current_cmdext`)."""
        if getattr(pat, '_med_cmdext', None) is None:
            return None
        return self._current_cmdext(pat, n_ch)

    def _same_pages(self, pat: Pattern, tracks: int) -> bool:
        """Whether a block keeps its command pages and command data as loaded (its rows and tracks as loaded;
        MMD1 to MMD3 store the same bytes)."""
        stored = getattr(pat, '_med_raw', None)
        return stored is not None and stored[0] == pat.n_rows and stored[1] == tracks \
            and getattr(pat, '_med_width', (0,))[0] == self._layout()[0]

    def _track_played(self, pat: Pattern, column: dict[int, Note], ch: int, n_ch: int, more: list[tuple[int, bytes]],
                      extra: list[bytes | None] | None) -> dict[int, tuple[int, int]]:
        """What each row of a track holds in its command slot, ``row -> (kind, parameter byte)`` (see
        ``_paged_track``), from its cells (``column``, by row), the block's pages past the third (``more``)
        and its command data (``extra``)."""
        return {row: (cell[0], cell[1]) for row, cell in self._track_cells(pat, column, ch, n_ch, more, extra).items()}

    def _track_state(self, pat: Pattern, ch: int) -> dict[int, set[tuple[int, int | None]]]:
        """What each row of a track of a block plays, to compare before and after an edit: ``row -> {(kind,
        parameter)}``, from its command slot and its volume column (see ``_paged_cells``), without the values of
        tempos and their low bytes."""
        n_ch = self._stored_tracks(pat)
        if ch >= n_ch:
            return {}
        cells = self._track_cells(pat, dict(enumerate(pat.data[ch])), ch, n_ch, self._more_pages(pat, n_ch),
                                  self._extra_now(pat, n_ch))
        out: dict[int, set[tuple[int, int | None]]] = {}
        for row, (kind, param, volume) in cells.items():
            for kind, param in [(kind, param)] + ([volume] if volume else []):
                if kind != _K_NONE:
                    out.setdefault(row, set()).add((kind, None if kind in (_K_TEMPO, _K_XPARAM) else param))
        return out

    def _track_cells(self, pat: Pattern, column: dict[int, Note], ch: int, n_ch: int, more: list[tuple[int, bytes]],
                     extra: list[bytes | None] | None, rows: range | None = None) -> dict[int, list]:
        """:meth:`_track_played`, each row as ``[kind, parameter, volume column]`` (see ``_paged_cells``); ``rows``:
        only the cells of these rows (``column`` holding no others)."""
        n_rows = pat.n_rows
        pages: list[dict[int, tuple[int, int, int]]] = []
        for k, name in enumerate(('effect',) + _PAGE_COLUMNS):
            bytes_k = extra[k] if extra is not None and k < len(extra) else None
            page = {}
            for row, note in column.items():
                effect = getattr(note, name, '')
                if len(effect) == 4 and _is_hex(effect) and row < n_rows:
                    command, param = _effect_bytes(effect)
                    page[row] = (command, param, bytes_k[row * n_ch + ch] if bytes_k else 0)
            pages.append(page)
        for k, data in more:
            bytes_k = extra[k] if extra is not None and k < len(extra) else None
            page = {}
            for row in range(n_rows) if rows is None else rows:
                at = row * n_ch + ch
                if data[2 * at] or data[2 * at + 1]:
                    page[row] = (data[2 * at], data[2 * at + 1], bytes_k[at] if bytes_k else 0)
            pages.append(page)
        notes = {row for row, note in column.items() if note.period}
        return _paged_cells(pages, notes, n_rows, bool(self.flags & FLAG_VOLHEX), self.flags, self.flags2)

    def _cell_plays(self, note) -> set[tuple[int, int]]:
        """The commands ``(kind, parameter)`` a cell plays on its own, in its command slot and its volume
        column (see ``_paged_track``)."""
        pages = []
        for column in self._EFFECT_COLUMNS:
            effect = getattr(note, column)
            pages.append({0: (*_effect_bytes(effect), 0)} if len(effect) == 4 and _is_hex(effect) else {})
        cell = _paged_cells(pages, {0} if note.period else set(), 2, bool(self.flags & FLAG_VOLHEX), self.flags,
                            self.flags2).get(0)
        if cell is None:
            return set()
        return {(cell[0], cell[1])} | ({cell[2]} if cell[2] else set())

    @staticmethod
    def _has_pages(cells) -> bool:
        return any(note.effect2 or note.effect3 or note.effect4 for note in cells)

    def _settle_track(self, pat: Pattern, ch: int, before: list, kept: set[tuple[int, str]]) -> None:
        """After an edit of a track of a block with command pages (``before``: its cells before), drop the
        speed, tempo, jump, break, loop and row delay commands the edit would make start playing (a
        command of another column kept one from playing), except those in ``kept`` (``(row, column)``:
        written by the edit). A row that still plays other timing commands gets its cells back."""
        after = pat.data[ch]
        if not (self._has_pages(before) or self._has_pages(after)):
            return
        n_ch = self._stored_tracks(pat)
        more = self._more_pages(pat, n_ch)
        extra = self._extra_now(pat, n_ch)
        old = self._paged_timing(pat, dict(enumerate(before)), ch, n_ch, more, extra)

        def changed() -> list[int]:
            new = self._paged_timing(pat, dict(enumerate(after)), ch, n_ch, more, self._extra_now(pat, n_ch))
            return [row for row in range(len(after)) if sorted(old.get(row, [])) != sorted(new.get(row, []))]
        for row in changed():
            cell = after[row]
            if cell is before[row]:
                continue
            for column in self._EFFECT_COLUMNS:
                if (row, column) not in kept and self._global_effect_kind(getattr(cell, column)):
                    alone = MEDNote(effect=getattr(cell, column))
                    if not set(self._paged_timing(pat, {row: alone}, ch, n_ch, [], extra).get(row, [])) \
                            <= set(old.get(row, [])):
                        setattr(cell, column, '')
        rows = changed()
        written = {row for row, _ in kept}
        restored: set[int] = set()
        while rows:
            # A tempo past 255 BPM plays with the next row (see _paged_track): the rows next to it count.
            near = {near for row in rows for near in (row - 1, row, row + 1) if 0 <= near < len(after)}
            progress = False
            for row in sorted(near):
                if after[row] is before[row]:
                    continue
                if row not in restored:
                    # First the effects the edit did not write, then (but on a row written) the whole cell.
                    cell = copy.copy(after[row])
                    for column in self._EFFECT_COLUMNS:
                        if (row, column) not in kept:
                            setattr(cell, column, getattr(before[row], column))
                    after[row] = cell
                    restored.add(row)
                    progress = True
                elif row not in written:
                    after[row] = before[row]
                    progress = True
            if not progress:
                return
            rows = changed()

    # Where the effect helpers write: a tempo past 255 BPM takes the row below it (see _TEMPO_RULE)

    def _write_named_effect(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                            if_occupied: str = 'replace') -> int | None:
        """Write the named effect as the base method does, also checking the rows next to the cell: see
        :meth:`_track_conflict`."""
        if sequence_idx.__class__ is not int or channel.__class__ is not int or row.__class__ is not int:
            sequence_idx, channel = _index('sequence index', sequence_idx), _index('channel index', channel)
            row = _index('row index', row)
        token = _HELPER_ROW.set((self, sequence_idx, row))
        try:
            return super()._write_named_effect(sequence_idx, channel, row, name, value, if_occupied=if_occupied)
        finally:
            _HELPER_ROW.reset(token)

    def _helper_row(self, note, channel: int) -> tuple[int, int] | None:
        """``(sequence position, row)`` of ``note`` when it is the cell an effect helper writes into, else None."""
        writing = _HELPER_ROW.get()
        if writing is None or writing[0] is not self:
            return None
        _, sequence_idx, row = writing
        data = self._get_sequence_pattern(sequence_idx).data
        return (sequence_idx, row) if channel < len(data) and row < len(data[channel]) \
            and data[channel][row] is note else None

    def _column_conflict(self, note, channel: int, column: str, new: str) -> str | None:
        """See the base method; in the cell an effect helper writes into, the rows next to it count too (see
        :meth:`_track_conflict`)."""
        problem = super()._column_conflict(note, channel, column, new)
        where = self._helper_row(note, channel) if problem is None else None
        if where is not None:
            problem = self._track_conflict(where[0], channel, where[1], column, new)
        return problem

    def _column_plays(self, note, channel: int, column: str) -> bool:
        """See the base method; in the cell an effect helper writes into, also with the rows next to it."""
        plays = super()._column_plays(note, channel, column)
        where = self._helper_row(note, channel) if plays else None
        if where is not None:
            return self._track_conflict(where[0], channel, where[1], column, getattr(note, column)) is None
        return plays

    def _playing_place(self, sequence_idx: int, channel: int, row: int, column: str, new: str,
                       policy: str) -> tuple[int, str]:
        """See the base method. A cell whose other effect columns are free cannot clear one to make room: what
        keeps ``new`` from playing there is a row next to it (see :meth:`_track_conflict`)."""
        note = self.get_note_raw(sequence_idx, row, channel)
        kind = self._global_effect_kind(new)
        if not (kind and policy == 'free_channel') and not any(
                getattr(note, other) for other in self._EFFECT_COLUMNS if other != column):
            problem = self._column_conflict(note, channel, column, new)
            if problem is not None:
                hint = ""
                if kind:
                    try:
                        self._free_effect_channel(sequence_idx, channel, row, new)
                        hint = " Use a free channel (if_occupied='free_channel')."
                    except ValueError:
                        pass                     # (no channel of the row plays it)
                raise ValueError(f"Sequence position {sequence_idx}, channel {channel}, row {row}: {problem}.{hint}")
            return channel, column
        return super()._playing_place(sequence_idx, channel, row, column, new, policy)

    def _free_effect_channel(self, sequence_idx: int, channel: int, row: int, new: str) -> int:
        """The nearest channel (right first) whose effect columns are free on this row, for a global effect, where
        ``new`` plays and the rows next to it keep playing what they play (see :meth:`_track_conflict`)."""
        super()._free_effect_channel(sequence_idx, channel, row, new)   # checks new, and that a channel is free
        problems = []
        for other in list(range(channel + 1, self.n_channels)) + list(range(channel - 1, -1, -1)):
            note = self.get_note_raw(sequence_idx, row, other)
            if any(getattr(note, column) for column in self._EFFECT_COLUMNS):
                continue
            problem = self._track_conflict(sequence_idx, other, row, 'effect', new)
            if problem is None:
                return other
            problems.append(f"channel {other}: {problem}")
        raise ValueError(f"Sequence position {sequence_idx}, row {row} has no channel with a free effect column "
                         f"where {new} plays ({'; '.join(problems)}).")

    def _cell_timing(self, note, channel: int) -> collections.Counter:
        """See the base method: the cell alone on the first row of an empty block, in this song's tempo mode."""
        scratch = type(self)()
        scratch.version, scratch.flags, scratch.flags2 = self.version, self.flags, self.flags2
        pat = Pattern._from_cells(self.ROWS, channel + 1, MEDNote, {channel: {0: note}})
        return collections.Counter((letter, param) for _, letter, param in scratch._played_rows(pat)[0])

    def _fast_tempo_near(self, pat: Pattern, channel: int, row: int, new: str,
                         more: list[tuple[int, bytes]] | None = None) -> bool:
        """Whether ``new`` or a cell of the track on this row or the one above holds a tempo past 255 BPM (on any
        command page), so that a write there can change what the rows next to it play; or the block has command
        pages past the third (``more``: see :meth:`_more_pages`)."""
        if more is None:
            more = self._more_pages(pat, self._stored_tracks(pat))
        if (self.get_bpm(new) or 0) > 255 or more:
            return True
        column = pat.data[channel]
        return any((self.get_bpm(getattr(column[near], name)) or 0) > 255 for near in (row - 1, row)
                   if 0 <= near < len(column) for name in self._EFFECT_COLUMNS)

    def _volume_fits(self, pat: Pattern, channel: int, row: int, column: str, volume: str,
                     more: list[tuple[int, bytes]], extra: list[bytes | None] | None) -> bool:
        """Whether a volume written into a free column of a cell plays there, with the cell playing what it plays,
        and leaves every other row of its track playing what it plays (see ``_paged_cells``; ``more`` and
        ``extra``: the block's pages past the third and its command data, see :meth:`_track_cells`).

        A cell's commands change what its own row and the rows next to it play, and what a row plays depends on
        the cells two rows around it at most: the rows around the cell are enough to tell (so the rows playing
        the same, the timing commands do too)."""
        n_ch = self._stored_tracks(pat)
        if channel >= n_ch:
            return True
        cells = pat.data[channel]
        near = range(max(0, row - 3), min(pat.n_rows, row + 4))
        before = self._track_cells(pat, {at: cells[at] for at in near}, channel, n_ch, more, extra, near)
        cell = cells[row]
        setattr(cell, column, volume)
        try:
            after = self._track_cells(pat, {at: cells[at] for at in near}, channel, n_ch, more, extra, near)
        finally:
            setattr(cell, column, '')

        def plays(state: list | None) -> set:
            return set() if state is None else {(state[0], state[1])} | ({state[2]} if state[2] else set())
        here = plays(after.get(row))
        return _K_VOLUME in {kind for kind, _ in here} and plays(before.get(row)) <= here and all(
            plays(before.get(at)) == plays(after.get(at)) for at in (row - 1, row + 1))

    def _track_conflict(self, sequence_idx: int, channel: int, row: int, column: str, new: str) -> str | None:
        """Why ``new`` written into a cell's ``column`` would not play as it does alone, would stop a command of
        its row (other than one setting what ``new`` sets) or would change what another row plays; or None.

        A tempo past 255 BPM takes the next row of its track for its low byte (see ``_TEMPO_RULE``), and only the
        rightmost row repeat of a row plays.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        fast = self._fast_tempo_near(pat, channel, row, new)
        if not (fast or self._global_effect_kind(new)):
            return None
        # (no final period: the helpers' messages go on)
        rule = f" {_TEMPO_RULE[:-1]}" if fast else " Of a row's row repeats, the rightmost plays"
        cell = pat.data[channel][row]
        before = self._played_rows(pat)
        held = getattr(cell, column)
        setattr(cell, column, new)
        try:
            after = self._played_rows(pat)
        finally:
            setattr(cell, column, held)
        alone = copy.copy(cell)
        for other in self._EFFECT_COLUMNS:
            setattr(alone, other, new if other == column else '')
        plays = self._cell_timing(alone, channel)
        here = collections.Counter((letter, param) for _, letter, param in after[row])
        missing = plays - here
        if missing:
            return f"{new} would not play its {', '.join(map(_timing_words, sorted(missing)))}.{rule}"
        sets = {_timing_kind(command) for command in plays}
        was = collections.Counter((letter, param) for _, letter, param in before[row])
        stopped = [command for command in sorted((was - here).elements()) if _timing_kind(command) not in sets]
        if stopped:
            return f"{new} would stop the row's {', '.join(map(_timing_words, stopped))}.{rule}"
        for at in range(len(before)):
            if at != row and sorted(before[at]) != sorted(after[at]):
                old = ', '.join(_timing_words(command[1:]) for command in sorted(before[at])) or 'nothing'
                now = ', '.join(_timing_words(command[1:]) for command in sorted(after[at])) or 'nothing'
                return f"{new} would change what row {at} plays ({old}; it would play {now}).{rule}"
        return None

    def _timing_setup(self) -> TimingSetup:
        return self._timing()[0]

    def _sequence_timing_setup(self, sequence: int | None) -> TimingSetup:
        return _SongTimingMixin._sequence_timing_setup(self, sequence)   # the song plays its sections, as one list

    def _simulate(self, max_steps: int = 250_000, *, sequence: int | None = None, start_order: int | None = None,
                  start_row: int = 0, trace: PlaybackTrace | None = None) -> Iterator[PlayedRow]:
        """The rows played (see :meth:`_timing`): a row of a block played before a play sequence's jump is
        that block's; a jump that no block holds (from a first position) plays a row of its own, which is
        left out (the rows after it start later; ``trace`` counts it, see :class:`~nodmod.playback.PlaybackEnd`)."""
        if sequence is not None:
            self._sequence_timing_setup(sequence)   # (checks it)
        setup, stand_ins = self._timing()
        rows = _playback_simulate(setup, max_steps, start_order=start_order, start_row=start_row, trace=trace)
        if not stand_ins:
            return rows
        return (played if played.pattern_idx not in stand_ins else played._replace(
            pattern_idx=cast(int, stand_ins[played.pattern_idx])) for played in rows
            if stand_ins.get(played.pattern_idx, played.pattern_idx) is not None)

    # Subsongs (see _SongSubsongsMixin) -------------------------------------------------

    def _subsong_sequences(self) -> list[int | None]:
        return [None]                                   # the song plays its sections as one list

    def _keep_sequence(self, sequence: int | None) -> None:
        pass                                            # (_store_orders does)

    def _order_pattern(self, setup: TimingSetup, order: int) -> int:
        number = setup.orders[order]
        # A stand-in block: the one it stands in for (a jump's row of its own: none, a skipped entry).
        return number if number < len(self.patterns) else self._section_orders()[0][order]

    def _store_orders(self, orders, layout, setup, entry_of) -> None:
        """One play sequence (MMD2, MMD3: in one section), with the jump and stop commands of the orders it plays."""
        seq = self._seq()
        blocks: list[int] = []
        entries: list[int | None] = []
        jumps: list[tuple[int, int]] = []               # (position, order it jumps to)
        stops: list[int] = []
        targets = dict(self._section_orders()[2]) if self.version >= 2 else {}
        at = {}

        def command(position_of: list) -> None:
            position_of.append(len(entries))
            entries.append(None)
            blocks.append(blocks[-1])                   # (a command's entry plays no block)

        for order, block in zip(layout.entries, orders):
            at[order] = len(entries)
            entries.append(order)
            if block == ORDER_SKIP:                     # a jump that plays a row of its own
                jumps.append((at[order], targets[order]))
                blocks.append(next((b for b in orders if b is not None and b >= 0), 0))
                continue
            blocks.append(block)
            if setup.orders[order] >= len(self.patterns):
                places: list[int] = []
                command(places)
                jumps.append((places[0], targets[order + 1]))
        if entries[-1] is not None and entries[-1] + 1 in setup.halts:
            command(stops)
        layout.jumps[:] = [(at[layout.entries[entry]], at[layout.entries[target]] if target < len(layout.entries)
                            else len(entries)) for entry, target in layout.jumps]
        layout.entries[:] = entries
        layout.at = at
        seq.order_list_raw, seq.pattern_seq = list(blocks), list(blocks)
        seq.commands = [(place, _CMD_STOP, b'') for place in stops]
        for place, order in jumps:
            target = entry_of(order)
            seq.commands.append((place, _CMD_JUMP, struct.pack('>H', len(entries) if target is None else target)))
        self.sequences, self._current_sequence = [seq], 0
        if self.version >= 2:
            self.sections[:] = [0]
        self._sequence_changed()

    def get_song_duration(self) -> float:
        """See :meth:`Song.get_song_duration` (a row of a play sequence's jump that no block holds counts too)."""
        end = 0.0
        for played in _playback_simulate(self._timing_setup()):
            end = played.end
        return end

    def timestamp(self) -> list[list[tuple[float, int, int]]]:
        """See :meth:`Song.timestamp`. A row of a play sequence's jump that no block holds (left out of
        :meth:`~nodmod.Song.iter_playback_rows`) is a stretch of its own here, so that the last row ends with the song
        (:meth:`get_song_duration`, ``get_song_info()['duration_seconds']``)."""
        timestamps: list[list[tuple[float, int, int]]] = []
        last_order = None
        rows: Any = _playback_simulate(self._timing_setup())     # (tempos as Song.timestamp gives them)
        for played in rows:
            if played.jumped or played.order_idx != last_order or not timestamps:
                timestamps.append([])
                last_order = played.order_idx
            timestamps[-1].append((played.end, played.speed, played.tempo))
        return timestamps

    def _timing(self) -> tuple[TimingSetup, dict[int, int | None]]:
        """Describe the song for the playback simulation (see ``_played_rows`` for the commands).

        Loops are per channel; a loop does not start while another channel's loop runs; a jump
        or break is not taken on a row whose loop jumps back; jumping to another order ends the
        running loops; a loop jumping back from a repeated row continues one row after its start.
        Orders naming a block the file does not store are skipped; the song restarts at its first order.

        MMD2 and MMD3 songs play their sections: each section's play sequence in turn, as one order list
        with a skipped entry between two sections (``0Bxx`` jumps count its entries). A play sequence's
        stop command ends the song at its position; a jump command jumps from there, as a ``0Bxx`` on the
        last row of the block before it would (from a first position, a row of its own). That row keeps a
        jump of its own instead; with every command slot of the row taken, the jump goes on the row before
        (see :meth:`_jump_place`).

        Such a jump plays from a stand-in block: the second value maps its index to the block it stands in
        for (None: a jump's row of its own).
        """
        played: dict[int, list] = {}
        stand_ins: dict[int, int | None] = {}
        # id(stand-in block) -> (block, jump target, (row, channel) of the jump)
        jumps: dict[int, tuple[Pattern | None, int, tuple[int, int]]] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, Any]]:
            source, target, (at_row, channel) = jumps.get(id(pat), (pat, -1, (-1, 0)))
            if source is None:
                return [(0, 'B', target)]
            rows = played.get(id(source))
            if rows is None:
                rows = played[id(source)] = self._played_rows(source)
            if row == at_row:
                return sorted(rows[row] + [(channel, 'B', target)], key=lambda command: command[0])
            return rows[row]

        patterns: list[Pattern | None] = [pat if self._pattern_is_stored(pat) else None for pat in self.patterns]
        orders, positions = list(self.pattern_seq), None
        if self.version >= 2:
            orders, positions, seq_jumps = self._section_orders()
            # Of two jumps at one position the later one counts; they are written in the order of their positions.
            for at, target in sorted(dict(seq_jumps).items()):
                before = orders[at - 1] if at > 0 else ORDER_SKIP
                base = patterns[before] if 0 <= before < len(patterns) else None
                if base is not None and id(base) in jumps and jumps[id(base)][0] is None:
                    continue                     # a jump's own row before it: that jump plays
                source: Pattern | None
                place = (0, 0)
                if base is not None:
                    found = self._jump_place(base)
                    if found is None:
                        continue                 # the row has a jump of its own: that one plays
                    place = found
                    source = base
                    stand_in = Pattern._from_cells(base.n_rows, 1, MEDNote, {})
                    stand_ins[len(patterns)] = stand_ins.get(before, before)
                    orders[at - 1] = len(patterns)
                elif target == at + 1:
                    continue
                else:
                    source, stand_in = None, Pattern._from_cells(1, 1, MEDNote, {})
                    stand_ins[len(patterns)] = None
                    orders[at] = len(patterns)
                jumps[id(stand_in)] = (source, min(target, 255), place)
                patterns.append(stand_in)
        return TimingSetup(rules=self._timing_rules(), orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.default_speed,
                           tempo=self.default_tempo, restart=0, tempo_command=_set_tempo,
                           sequence_positions=positions,
                           halts={at for at, order in enumerate(orders) if order == ORDER_END}), stand_ins

    def _section_orders(self) -> tuple[list[int], list[int | None], list[tuple[int, int]]]:
        """MMD2/MMD3: ``(orders, positions in pattern_seq, play sequence jumps (at, target))`` the sections
        play (see :meth:`_timing_setup`). The selected play sequence's first section gives the positions.
        The song plays at most 65535 entries (sections past them are not played)."""
        orders: list[int] = []
        positions: list[int | None] = []
        jumps: list[tuple[int, int]] = []
        selected = self.current_sequence
        for section in self.sections:
            if not 0 <= section < len(self.sequences):
                continue
            seq = self.sequences[section]
            if len(orders) >= _SECTIONS_MAX:
                break
            if orders:
                orders.append(ORDER_SKIP)
                positions.append(None)
            start = len(orders)
            entries = seq.pattern_seq[:_SECTIONS_MAX - start]
            orders.extend(entries)
            positions.extend(range(len(entries)) if section == selected else [None] * len(entries))
            selected = -1 if section == selected else selected
            for offset, command, extra in seq.commands:
                at = start + offset
                if at >= len(orders):
                    break
                if command == _CMD_STOP:
                    orders[at], positions[at] = ORDER_END, None
                elif command == _CMD_JUMP:
                    jumps.append((at, struct.unpack_from('>H', bytes(extra).ljust(2, b'\x00'))[0]))
                    orders[at], positions[at] = ORDER_SKIP, None
        return orders, positions, jumps
