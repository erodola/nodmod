"""Song's loop points and subsongs: where playback loops, the subsongs an order list holds, and a subsong as a song
of its own. A mixin of :class:`~nodmod.Song`, on the playback engine (:mod:`nodmod.playback`)."""

from typing import TYPE_CHECKING, Callable, Iterator, TypeVar

from ._song_base import _SongBase
from ._song_util import _index
from .playback import ORDER_END, ORDER_SKIP, PlaybackEnd, PlaybackTrace, PlayedRow, TimingSetup, playable_orders
from .views import LoopInfo, SubsongInfo

if TYPE_CHECKING:
    from .types import Note, Pattern

_SongT = TypeVar('_SongT', bound='_SongSubsongsMixin')

_LOOPING = ('backward_jump', 'order_wrap')   # the PlaybackEnd.reason values of a song that loops


def _intro_and_loop(end: PlaybackEnd) -> tuple[float, float]:
    """The intro and loop seconds, which add up to the length exactly, as floats.

    ``total - intro`` is exact unless the intro is the shorter part; where rounding then leaves the sum off,
    the loop is the longer part, and so ``total - loop`` is exact: the intro is taken as that, at most a
    rounding step away from the time the loop's first row starts.
    """
    if end.reason not in _LOOPING:
        return end.total_seconds, 0.0
    intro, loop = end.intro_seconds, end.total_seconds - end.intro_seconds
    if intro + loop != end.total_seconds:
        intro = end.total_seconds - loop
    return intro, loop


class _Layout:
    """The order list of an extracted subsong.

    ``entries`` holds positions of the original's order list (None: an end marker). ``at`` maps an original
    position to the entry playing it. ``jumps`` lists the entries that must be left by a jump the original does
    not have, ``(entry, target entry)``, for playback to go where it went by moving on.
    """

    def __init__(self, start: int, follows: dict[int, int | None], visited: list[int], markers: bool) -> None:
        # Runs of orders playback moves through one after another; the subsong starts with the first of its run.
        self.entries: list[int | None] = []
        self.jumps: list[tuple[int, int]] = []
        after = {order: following for order, following in follows.items() if following is not None}
        back = {order for order, following in after.items() if following == start}   # (they jump to it instead)
        inner = {following for order, following in after.items() if order not in back}
        runs = []
        for head in [start] + sorted(order for order in visited if order != start and order not in inner):
            run = [head]
            while run[-1] in after and run[-1] not in back:
                run.append(after[run[-1]])
            runs.append(run)
        ends = [run for run in runs[1:] if follows.get(run[-1], 0) is None]
        runs = [run for run in runs if run not in ends] + ends
        for number, run in enumerate(runs):
            self.entries += run
            if follows.get(run[-1], 0) is None and number < len(runs) - 1:
                if markers:
                    self.entries.append(None)
                else:
                    self.jumps.append((len(self.entries) - 1, -1))
        self.at = {order: entry for entry, order in enumerate(self.entries) if order is not None}
        self.jumps = [(entry, len(self.entries)) for entry, _ in self.jumps]
        self.jumps += [(self.at[order], 0) for order in sorted(back)]


class _SongSubsongsMixin(_SongBase):
    """Song's loop points and subsongs; composed into :class:`~nodmod.Song`."""

    if TYPE_CHECKING:
        # The engine's way in and the timing description, from _SongTimingMixin, and Song's copy().
        def _simulate(self, max_steps: int = 250_000, *, sequence: int | None = None, start_order: int | None = None,
                      start_row: int = 0, trace: PlaybackTrace | None = None) -> Iterator[PlayedRow]: ...
        def _sequence_timing_setup(self, sequence: int | None) -> TimingSetup: ...
        def _timing_setup(self) -> TimingSetup: ...
        def copy(self: _SongT) -> _SongT: ...
        remove_unused_patterns: Callable[[], dict[int, int]]

    # Where an order list with a marker ending the song in the middle can be stored (see _store_orders).
    _STORES_END_MARKERS = False

    def get_loop_info(self, *, sequence: int | None = None, start_order: int | None = None,
                      max_steps: int = 250_000) -> LoopInfo:
        """Where the song loops: its intro and loop lengths, the row the loop starts at and the last one it plays.

        The song is played as :meth:`iter_playback_rows` plays it, until it comes back to a row it played
        in the same state. It loops when it does: by a jump back (``termination_reason`` ``'backward_jump'``),
        or at the end of its order list (or an end marker), where playback goes on at the restart position
        (``'order_wrap'``). ``total_sec`` is :meth:`get_song_duration`, and ``intro_sec + loop_sec`` is
        ``total_sec`` exactly.

        :param sequence: The sequence to play (MPTM and DBM songs), without selecting it. None: the selected
            one. Other formats play one, number 0 (MED: the song's sections).
        :param start_order: The position in the **stored order list** to start at, as a hidden subsong does, with
            the song's initial speed and tempo (see :meth:`discover_subsongs`). It is the position ``Bxx``
            jumps count, not an index in ``pattern_seq``, which leaves out ``+++`` entries and stops at the
            first ``---``. They are the same in songs without such entries; with them, position ``o`` before the
            first ``---`` is ``pattern_seq[i]`` for ``i`` the number of entries of ``order_list_raw[:o]`` other
            than ``+++`` (in MED, positions count the entries of all the song's sections, one between two
            sections included). None: the first order that plays, as the song does. A subsong started past
            that one stops at the order list's end or an end marker (``'order_end'``) unless the restart
            position is at ``start_order`` or after it.
        :param max_steps: The most rows to play.
        :raises IndexError: The song has no such sequence or order.
        :raises TypeError: ``sequence``, ``start_order`` or ``max_steps`` is a bool or not an int.
        :raises ValueError: ``max_steps`` is not positive.
        :raises RuntimeError: More than ``max_steps`` rows were played.
        """
        end = self._playback_end(sequence, start_order, max_steps)
        intro, loop = _intro_and_loop(end)
        loops = end.reason in _LOOPING
        return LoopInfo(
            loops=loops, termination_reason=end.reason, total_sec=end.total_seconds, intro_sec=intro, loop_sec=loop,
            loop_start_order=end.loop_order if loops else None, loop_start_row=end.loop_row if loops else None,
            loop_end_order=end.last_order if loops else None, loop_end_row=end.last_row if loops else None)

    def _playback_end(self, sequence: int | None, start_order: int | None, max_steps: int) -> PlaybackEnd:
        """Play the song, or a subsong, to its end."""
        trace = PlaybackTrace()
        for _ in self._simulate(max_steps, sequence=sequence, start_order=start_order, trace=trace):
            pass
        assert trace.end is not None
        return trace.end

    def _subsong_sequences(self) -> list[int | None]:
        """The sequences :meth:`discover_subsongs` looks into, the one the song plays first."""
        return [None]

    def discover_subsongs(self, *, max_steps: int = 250_000) -> list[SubsongInfo]:
        """The song and the subsongs hidden in its order list, each with its length and loop.

        The first is the song as it plays (:meth:`get_song_duration`), unless that plays nothing (an MPTM or DBM
        song whose selected sequence is empty), which is left out: the list then starts with the first subsong
        of another sequence. The next one starts at the first order
        naming a stored pattern that none of those before it played, and so on until every such order is
        played: no order is left out, however short what it plays. MPTM and DBM songs are searched sequence
        by sequence, the selected one first. A song that plays nothing has none.

        Each subsong is what plays from its ``start_order``, so one that jumps or runs into orders of an
        earlier one counts them too (``visited_orders`` tells: the same orders are then in both).

        ``start_order`` and the other orders are positions in the stored order list, which ``Bxx`` jumps count,
        not indices in ``pattern_seq`` (see :meth:`get_loop_info` for going from one to the other). Pass
        ``start_order`` and ``sequence=sequence_idx`` to :meth:`get_loop_info` and :meth:`extract_subsong`.

        :param max_steps: The most rows to play for each subsong.
        :raises TypeError: ``max_steps`` is a bool or not an int.
        :raises ValueError: ``max_steps`` is not positive.
        :raises RuntimeError: A subsong plays more than ``max_steps`` rows.
        """
        max_steps = _index('max_steps', max_steps)
        if max_steps <= 0:                       # (checked here too: a song that plays nothing plays no row)
            raise ValueError(f"Invalid max_steps {max_steps} (expected > 0).")
        found = []
        for sequence in self._subsong_sequences():
            unplayed = playable_orders(self._sequence_timing_setup(sequence))
            start_order = None
            while unplayed:
                end = self._playback_end(sequence, start_order, max_steps)
                intro, loop = _intro_and_loop(end)
                loops = end.reason in _LOOPING
                orders = tuple(end.visited_orders)
                found.append(SubsongInfo(
                    start_order=orders[0], sequence_idx=sequence, visited_orders=orders,
                    duration_sec=end.total_seconds, loops=loops, loop_order=end.loop_order if loops else None,
                    loop_row=end.loop_row if loops else None, intro_sec=intro, loop_sec=loop,
                    termination_reason=end.reason))
                unplayed = [order for order in unplayed if order not in end.visited_orders]
                start_order = unplayed[0] if unplayed else None
        return found

    def extract_subsong(self: _SongT, start_order: int, *, sequence: int | None = None,
                        prune_unused: bool = True, max_steps: int = 250_000) -> _SongT:
        """Return a subsong as a song of its own, which plays the same rows at the same times.

        The new song's order list holds the orders the subsong plays, from ``start_order`` on; every position
        jump (``Bxx``) and the restart position are renumbered to match. A jump that never plays to
        an order left out keeps its parameter. Where playback moved on between two orders that cannot
        stay next to each other, a jump is written in a free effect column of the row it left. This song is
        not changed.

        A song of its own restarts when its order list ends: a subsong that stops there (``'order_end'``, see
        :meth:`get_loop_info`) is a song that loops from its start (``'order_wrap'``), of the same length.

        :param start_order: The position in the **stored order list** the subsong starts at: the position ``Bxx``
            jumps count and :meth:`discover_subsongs` gives, not an index in ``pattern_seq`` (see
            :meth:`get_loop_info` for going from one to the other).
        :param sequence: The sequence it is in (MPTM and DBM songs); None: the selected one. The new song has
            this sequence only.
        :param prune_unused: Also remove the patterns, instruments and samples the subsong does not use, as
            ``remove_unused_patterns``, ``remove_unused_instruments`` and ``remove_unused_samples`` do (the
            patterns stay where removing them would change how the song plays: MTM, for one, plays speed
            commands by what all its patterns hold). False: keep them all (but the last ones no order names
            in SoundFX songs, whose files cannot store them).
        :param max_steps: The most rows the subsong may play.
        :raises IndexError: The song has no such sequence or order.
        :raises TypeError: ``sequence``, ``start_order`` or ``max_steps`` is a bool or not an int, or
            ``prune_unused`` not a bool.
        :raises RuntimeError: The subsong plays more than ``max_steps`` rows.
        :raises ValueError: ``max_steps`` is not positive, the subsong plays nothing, or no song of this format plays it alone: one stopping at the
            end of its order list with pattern loops still running would start over in another state, and play
            on; and a row that must get a jump may have no free effect column.
        """
        if prune_unused.__class__ is not bool:
            raise TypeError(f"Invalid prune_unused {prune_unused!r} (expected True or False).")
        setup = self._sequence_timing_setup(sequence)
        trace = PlaybackTrace()
        rows: list[PlayedRow] = []
        follows: dict[int, int | None] = {}     # order -> the one playback moved on to (None: past the list's end)
        left: dict[int, set[tuple[int, str]]] = {}   # order -> the rows it moved on from, and how
        for played in self._simulate(max_steps, sequence=sequence, start_order=start_order, trace=trace):
            if rows and trace.came_by != 'jump' and (trace.came_past_end or played.order_idx != rows[-1].order_idx):
                follows[rows[-1].order_idx] = None if trace.came_past_end else played.order_idx
                left.setdefault(rows[-1].order_idx, set()).add((rows[-1].row, str(trace.came_by)))
            rows.append(played)
        end = trace.end
        assert end is not None
        if end.last_order is None or not rows:
            raise ValueError(f"No order from {start_order} on plays a pattern: there is no subsong to extract.")
        if end.via != 'jump' and (end.ran_out or end.loop_order not in (None, end.last_order)):
            follows[end.last_order] = None if end.ran_out else end.loop_order
            left.setdefault(end.last_order, set()).add((end.last_row or 0, str(end.via)))
        layout = _Layout(next(iter(end.visited_orders)), follows, list(end.visited_orders), self._STORES_END_MARKERS)

        problem = ''
        attempts = [(prune, wrap) for prune in ((True, False) if prune_unused else (False,)) for wrap in (False, True)]
        for prune, wrap in attempts:
            # (wrap: the last entry goes back by moving on past the list's end, not by a jump, which a row ending
            # a pattern loop may not hold)
            try:
                song = self._song_of_layout(setup, end, layout, sequence, left, wrap)
            except ValueError as error:
                if not wrap:
                    continue
                raise error
            if prune:
                song.remove_unused_patterns()
            problem = song._playback_difference(rows, end)
            if not problem:
                break
        else:
            raise ValueError(f"The subsong at order {start_order} cannot be a song of its own in {self._format_label()}: "
                             f"{problem}.")
        if prune_unused:
            song._remove_unused_sounds()
        return song

    def _song_of_layout(self: _SongT, setup: TimingSetup, end: PlaybackEnd, layout: _Layout, sequence: int | None,
                        left: dict[int, set[tuple[int, str]]], wrap: bool = False) -> _SongT:
        """A copy of this song playing ``layout``'s orders, with its jumps and restart position renumbered."""
        song = self.copy()
        song._keep_sequence(sequence)
        n_orders = len(setup.orders)
        playable = set(end.visited_orders)

        def entry_of(order: int) -> int | None:
            """Where a jump to ``order`` of the original leads: the entry playing what it led to (past the last
            one for the order list's end); None for orders the subsong does not play."""
            while order < n_orders and setup.orders[order] != ORDER_END:
                if order in playable:
                    return layout.at[order]
                pat_idx = setup.orders[order]
                if pat_idx != ORDER_SKIP and 0 <= pat_idx < len(setup.patterns) and setup.patterns[pat_idx] is not None:
                    return None                  # it plays, but the subsong never gets there
                order += 1
            return len(layout.entries)

        song._store_orders([None if order is None else self._order_pattern(setup, order) for order in layout.entries],
                           layout, setup, entry_of)
        restart = entry_of(setup.restart) if 0 <= setup.restart < n_orders else 0
        if restart is None or restart >= len(layout.entries):
            restart = 0                          # (the subsong never gets there)
        if song._timing_setup().restart != restart:
            set_restart = getattr(song, 'set_restart_position', None)
            if set_restart is not None:          # (the others restart at order 0)
                set_restart(restart)
        song._renumber_jumps(entry_of)
        restart = song._timing_setup().restart
        for entry, target in layout.jumps:
            if wrap and entry == len(layout.entries) - 1 and target in (restart, len(layout.entries)):
                continue                         # moving on from the last entry goes there by itself
            order = layout.entries[entry]
            assert order is not None
            try:
                song._leave_by_jump(entry, target, left[order])
            except ValueError as error:
                raise ValueError(f"The subsong cannot be a song of its own in {self._format_label()}: where it "
                                 f"moves on from order {order}, {error}.") from error
        song._on_mutation()
        return song

    def _playback_difference(self, rows: list[PlayedRow], end: PlaybackEnd) -> str:
        """How this song's playback differs from ``rows`` and ``end`` (those of the subsong it was made from),
        or ''."""
        place = None
        trace = PlaybackTrace()
        played_rows = []
        for at, played in enumerate(self._simulate(len(rows) + 1, trace=trace)):
            played_rows.append(played)
            if at == len(rows):
                return ("it would not end where the subsong does (it would start over with pattern loops still running, "
                        "for one)")
            was = rows[at]
            if (was.row, was.start, was.end, was.speed, was.tempo) != (played.row, played.start, played.end, played.speed,
                                                                       played.tempo):
                return f"it would play differently from order {was.order_idx}, row {was.row}, on"
            place = at
        if place != len(rows) - 1:
            return "it would end before the subsong does"
        mine = trace.end
        assert mine is not None

        def target(ending: PlaybackEnd, played: list[PlayedRow]) -> int | None:
            """The row playback comes back to, as a position in ``played``."""
            return next((at for at, row in enumerate(played)
                         if (row.order_idx, row.row) == (ending.loop_order, ending.loop_row)), None)

        if end.reason in _LOOPING:
            expected = (target(end, rows), *_intro_and_loop(end))
        else:                                    # (a song of its own loops from its start: see extract_subsong)
            expected = (0, 0.0, end.total_seconds) if end.reason != 'halt' else (None, end.total_seconds, 0.0)
        got = (target(mine, played_rows), *_intro_and_loop(mine)) if mine.reason != 'halt' else \
            (None, mine.total_seconds, 0.0)
        if got[0] != expected[0] or any(abs(a - b) > 1e-9 for a, b in zip(got[1:], expected[1:])):
            return "it would loop back to another row than the subsong does"
        return ''

    # What differs between formats ------------------------------------------------------

    def _keep_sequence(self, sequence: int | None) -> None:
        """Drop the other sequences (MPTM, DBM)."""

    def _remove_unused_sounds(self) -> None:
        """Remove the instruments and samples no note names, by the methods the format has for it."""
        for name in ('remove_unused_instruments', 'remove_unused_samples'):
            remove = getattr(self, name, None)
            if remove is not None:
                remove()

    def _order_pattern(self, setup: TimingSetup, order: int) -> int:
        """The pattern an entry of ``setup.orders`` plays."""
        return setup.orders[order]

    def _store_orders(self, orders: list[int | None], layout: _Layout, setup: TimingSetup, entry_of) -> None:
        """Make ``orders`` (None: an end marker, in formats with ``_STORES_END_MARKERS``) the stored order list."""
        raw = [self._ORDER_END if order is None else order for order in orders]
        first = [order for order in orders[:orders.index(None) if None in orders else None] if order is not None]
        if getattr(self, 'order_list_raw', None) is not None:
            self.order_list_raw = raw
        if hasattr(self, '_order_raw'):
            self._order_raw = b''                # (the stored entries: the ones past the song's end go too)
        self.pattern_seq = first
        self._sequence_changed()

    def _jump_text(self, effect: str) -> str:
        """Position jump in the form used for relocation, ending in the order byte."""
        return effect

    def _is_jump(self, effect: str) -> bool:
        """Whether an effect is the format's position jump."""
        return self.decode_effect(effect).name == 'position_jump'   # type: ignore[attr-defined]   # (Song's)

    def _jump_extension(self, pat: 'Pattern', channel: int, row: int) -> 'Note | None':
        """The cell holding the low byte of the jump in a cell (MPTM), or None: the jump holds all of it."""
        return None

    def _renumber_jumps(self, entry_of) -> None:
        """Make every position jump lead to ``entry_of(its order)``; one it gives None for is kept."""
        kinds: dict[str, bool] = {}
        for pat in self.patterns:
            changes = []
            for channel, row, note in pat._cells_by_channel():
                for column in self._EFFECT_COLUMNS:
                    effect = getattr(note, column)
                    if not effect:
                        continue
                    jumps = kinds.get(effect)
                    if jumps is None:
                        jumps = kinds[effect] = self._is_jump(effect)
                    if not jumps:
                        continue
                    low = self._jump_extension(pat, channel, row)
                    effect = self._jump_text(effect)
                    order = int(effect[-2:], 16)
                    entry = entry_of(order if low is None else order << 8 | int(low.effect[-2:], 16))
                    if entry is None:
                        continue
                    if entry > (0xFF if low is None else 0xFFFF):
                        raise ValueError(f"A jump to order {entry} of the subsong does not fit an effect (0-255).")
                    changes.append((note, column, effect[:-2] + f'{entry if low is None else entry >> 8:02X}'))
                    if low is not None:
                        changes.append((low, 'effect', low.effect[:-2] + f'{entry & 0xFF:02X}'))
            changes = [change for change in changes if getattr(change[0], change[1]) != change[2]]
            if changes:
                pat._build_grid_for_edit()
            for note, column, effect in changes:
                setattr(note, column, effect)

    def _leave_by_jump(self, entry: int, target: int, rows: set[tuple[int, str]]) -> None:
        """Make playback go from ``entry`` to ``target`` where it moved on, by a jump on the rows it left
        ``entry`` from, in a copy of the pattern of its own if other entries play it."""
        if entry >= len(self.pattern_seq):
            raise ValueError("a jump is needed after an end marker, where none can be written")
        orders = list(self.pattern_seq)
        if orders.count(orders[entry]) > 1:
            number = self.duplicate_pattern(entry)   # type: ignore[attr-defined]   # (it adds an order: not kept)
            raw = getattr(self, 'order_list_raw', None)
            self.pattern_seq = orders[:entry] + [number] + orders[entry + 1:]
            if raw is not None:
                self.order_list_raw = list(self.pattern_seq)
            self._sequence_changed()
        rules = self._timing_setup().rules
        for row, _ in sorted(rows):
            try:
                channel = self.set_position_jump(entry, 0, row, target, if_occupied='free_channel')
            except ValueError as error:
                raise ValueError(f"no channel has a free effect column in row {row}, for the jump it needs "
                                 "there") from error
            if channel is None:
                continue
            # A jump to the right of a break goes to row 0 (MOD, XM), and a pattern loop cancels a jump to its left
            # only (IT, MPTM): the jump goes to the left of them.
            kinds = (('pattern_break',) if rules.bxx_after_dxx_row0 else ()) + \
                (('pattern_loop',) if rules.loop_cancels_jump else ())
            for left in range(channel):
                note = self.get_note_raw(entry, row, left)
                effect = note.effect
                if not effect or self.decode_effect(effect).name not in kinds:   # type: ignore[attr-defined]
                    continue
                if self.decode_effect(effect).name == 'pattern_loop':            # type: ignore[attr-defined]
                    raise ValueError(f"row {row} ends a pattern loop in channel {left + 1}, left of every free "
                                     "effect column, and a jump must go to its left")
                jump = self.get_note_raw(entry, row, channel).effect
                self.set_effect(entry, left, row, '')
                self.set_effect(entry, channel, row, effect)     # (a break plays from any channel)
                self.set_effect(entry, left, row, jump)
                break
