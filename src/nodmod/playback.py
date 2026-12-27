"""Playback order and row timing shared by every format.

One walk through the order list, row by row, following the trackers' rules
for the play position and the row timing, with the differences between
ProTracker (MOD), FastTracker 2 (XM), Scream Tracker 3 (S3M) and Impulse
Tracker (IT). Each format describes its song with a :class:`TimingSetup`;
:func:`simulate` yields the rows that play, with their start and end times.

Only effects that move the play position or change the timing matter here:

=================  ==========  ==========  =====================================
what               MOD / XM    S3M / IT    notes
=================  ==========  ==========  =====================================
speed              ``F01-F1F``  ``Axx``    ``F00`` / ``A00`` are ignored
tempo              ``F20-FFF``  ``Txx``    S3M/IT: ``T0x``/``T1x`` slide, ``T00`` repeats
position jump      ``Bxx``     ``Bxx``     to an order-list position
pattern break      ``Dxx``     ``Cxx``     MOD/XM/S3M: decimal row; IT: hex row
pattern loop       ``E6x``     ``SBx``     ``x = 0`` marks the loop start
row delay          ``EEx``     ``SEx``     repeat the row ``x`` more times
fine row delay     (none)      ``S6x``     ``x`` extra ticks per repeat
=================  ==========  ==========  =====================================

Playback ends when a row comes round a second time with the same pattern
loop counters: that is where a song loops, so its length ends there. When
the order list runs out, playback continues at the restart position, so a
song that never jumps back ends there. A :class:`PlaybackTrace` tells which of these
it was, where playback came back to, and each row's ticks.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterator, NamedTuple, Sequence

from ._song_util import _index

if TYPE_CHECKING:
    from .types import Note, Pattern

# Order-list entry that is skipped (Scream/Impulse Tracker's "+++").
ORDER_SKIP = -1
# Order-list entry that ends the song (Scream/Impulse Tracker's "---", Scream Tracker 2's 99).
ORDER_END = -2

# Ticks per second factor: a tick lasts 2.5 / tempo seconds (the classic rule: 125 BPM is 50 ticks per second).
_TICK_SECONDS_AT_TEMPO_1 = 2.5


@dataclass(frozen=True)
class TimingRules:
    """A tracker's playback rules, as :func:`simulate` reads them.

    :data:`RULES` holds the presets (``'mod'``, ``'xm'``, ``'s3m'``, ``'it'``, ``'stm'``
    and ``'mtm'``); each format states its own as a ``_TIMING_RULES`` class attribute,
    a preset or a ``dataclasses.replace`` of one.

    :param e_commands: The ProTracker letters: ``Fxx`` speed (below 0x20) or tempo, ``Dxx``
        break, ``E6x`` loop and ``EEx`` row delay (the rightmost wins); an ``S6x`` adds ``x`` ticks
        to the row (STP's fractional speeds). False: ``Axx`` speed, ``Txx`` tempo, ``Cxx`` break,
        ``SBx`` loop, ``S6x`` fine row delay and ``SEx`` row delay (the leftmost wins), ``S00``
        repeating the channel's last ``Sxx``.
    :param st2_speed: ``Axy`` sets the speed to ``x`` and the tempo from the whole byte
        (Scream Tracker 2, see :func:`st2_tempo`).
    :param decimal_break: A break's parameter is two decimal digits; False: the row itself.
    :param break_limit_64: A break to row 64 or past it is ignored.
    :param ignore_se0: ``SE0`` is not a row delay.
    :param bxx_after_dxx_row0: A ``Bxx`` to the right of a break goes to row 0.
    :param xm_pattern_start_row: The next pattern starts at the row of the last ``E6x``
        loop target, unless a break or jump follows; an ``E6x`` loop jumping back replaces a
        break to its left, and a break or jump is taken on a row whose loop jumps back.
    :param mod_delayed_break: A break on a row with a row delay skips the row it breaks to.
    :param shared_loop: One pattern loop for all channels; its start goes back to row 0 at
        every pattern change.
    :param min_tempo: The lowest tempo a ``Txx`` sets; lower parameters slide.
    :param max_tempo: The highest tempo a ``Txx`` sets or slides to.
    :param loop_target_reset: A finished pattern loop moves its start to the next row.
    :param exclusive_loops: A pattern loop does not start while another channel's loop runs.
    :param jump_during_loop: A ``Bxx`` jump is taken on a row whose loop jumps back.
    :param loop_cancels_jump: A loop command cancels a ``Bxx`` to its left.
    :param reset_loops_on_jump: A break or jump to another order ends every running pattern loop.
    :param loop_skips_delayed_row: A pattern loop jumping back from a row with a row delay
        continues one row after the loop start.
    :param vblank: Every ``Fxx`` sets the speed (old Amiga timing).
    :param tempo_slide_per_tick: ``T0x``/``T1x`` change the tempo tick by tick, as in
        playback (True), or the whole row is timed at the tempo reached at its end, a length
        estimate (False; see ``Song._SLIDE_TEMPO_PER_TICK``).
    """

    e_commands: bool = False
    st2_speed: bool = False
    decimal_break: bool = True
    break_limit_64: bool = False
    ignore_se0: bool = False
    bxx_after_dxx_row0: bool = False
    xm_pattern_start_row: bool = False
    mod_delayed_break: bool = False
    shared_loop: bool = False
    min_tempo: float = 32
    max_tempo: float = 255
    loop_target_reset: bool = False
    exclusive_loops: bool = False
    jump_during_loop: bool = False
    loop_cancels_jump: bool = False
    reset_loops_on_jump: bool = False
    loop_skips_delayed_row: bool = False
    vblank: bool = False
    tempo_slide_per_tick: bool = True


RULES: dict[str, TimingRules] = {
    # ProTracker
    'mod': TimingRules(e_commands=True, min_tempo=1, bxx_after_dxx_row0=True, mod_delayed_break=True,
                       loop_skips_delayed_row=True),
    # FastTracker 2
    'xm': TimingRules(e_commands=True, min_tempo=1, bxx_after_dxx_row0=True, xm_pattern_start_row=True,
                      loop_skips_delayed_row=True),
    # ProTracker's commands without its break-on-delayed-row and Bxx-after-Dxx rules
    # (MTM, DigiBooster, OKT, SoundFX, PTM and STP)
    'mtm': TimingRules(e_commands=True, min_tempo=1, exclusive_loops=True, loop_skips_delayed_row=True),
    # Scream Tracker 3
    's3m': TimingRules(break_limit_64=True, ignore_se0=True, shared_loop=True, loop_target_reset=True,
                       reset_loops_on_jump=True),
    # Impulse Tracker
    'it': TimingRules(decimal_break=False, loop_target_reset=True, jump_during_loop=True, loop_cancels_jump=True),
    # Scream Tracker 2: the commands are the file's, converted to how they play (see
    # ``STMSong._timing_setup``): ``A`` (speed in the high nibble, tick length from the whole
    # byte), ``B`` (position jump) and ``C`` (break, row in hex). Its tempos are not limited.
    'stm': TimingRules(st2_speed=True, decimal_break=False, min_tempo=0, max_tempo=1 << 30),
}


@dataclass(kw_only=True)
class TimingSetup:
    """What :func:`simulate` needs to know about a song.

    :param rules: The :class:`TimingRules` that apply.
    :param family: A :data:`RULES` preset name, a shortcut for ``rules=RULES[family]`` when
        ``rules`` is not given.
    :param orders: The order list. Entries are pattern indices,
        :data:`ORDER_SKIP` or :data:`ORDER_END`; an index without a stored
        pattern is skipped too. Playback reaching an :data:`ORDER_END` entry or
        the list's end continues at ``restart``; a jump past an
        :data:`ORDER_END` entry plays the orders there.
    :param patterns: Stored patterns by index; ``None`` marks an index the
        file does not store. Trailing ``None`` entries play as indices past the
        list (the pattern count ends at the last stored pattern); one before a stored pattern as a
        pattern that failed to load.
    :param commands: ``commands(pattern, row)`` returns the row's effects as
        ``(channel, letter, param)`` in channel order, without the cells the
        tracker ignores. ``letter`` is the effect letter (uppercase) and
        ``param`` its two hex digits as an int. With ``rules.e_commands`` the row-delay
        and loop effects are written ``'E'`` with the full ``Exy`` parameter, else
        ``'S'`` with ``xy``. The internal ``'jump_current'`` command jumps to
        the order currently playing, even when several orders share a pattern.
    :param speed: Ticks per row at the start of the song.
    :param tempo: Tempo (BPM) at the start of the song.
    :param restart: Order-list position playback continues at after the last order.
    :param tick_duration: Seconds per tick at a given tempo (the song's ``get_tick_duration``).
    :param row_seconds: When given, ``row_seconds(pattern, row, speed, tick_tempos)``
        returns how long a played row lasts (``tick_tempos`` holds the tempo of each of its
        ticks), replacing ``tick_duration`` (MPTM's alternative and modern tempo modes).
        It is called once per played row, in playback order. When the ticks are asked for
        (``PlaybackTrace(ticks=True)``) it gets a fifth argument, a list to append the seconds from
        the row's start to the start of each of its ticks to.
    :param tempo_command: When given, ``tempo_command(param)`` says how a ``T`` command plays:
        ``('set', bpm)``, or ``('slide', param)`` (``0x``/``1x``: down / up by ``x`` on every tick
        but the first, keeping the tempo within the rules' limits). It replaces the rules'
        (a parameter of 0 repeating the channel's last one; ones lower than ``min_tempo``
        sliding). Digitrakker's tempo command sets any tempo from 1, and has no memory.
    :param sequence_positions: When given, the ``PlayedRow.sequence_idx`` of each entry of ``orders``
        (None: an entry of no position in the song's ``pattern_seq``). OctaMED plays several order
        lists in turn (sections of play sequences); its ``pattern_seq`` is one of them.
    :param halts: The :data:`ORDER_END` entries of ``orders`` that are a command stopping the song (OctaMED's
        play sequences have one). They play as the others; :class:`PlaybackEnd` tells them apart.
    """

    orders: Sequence[int]
    patterns: Sequence[Pattern | None]
    commands: Callable[[Pattern, int], list[tuple[int, str, int]]]
    speed: int
    tempo: float
    rules: TimingRules = None  # type: ignore[assignment]   # set from ``family`` when not given
    family: str | None = None
    restart: int = 0
    tick_duration: Callable[[float], float] | None = None
    row_seconds: Callable[..., float] | None = None
    tempo_command: Callable[[int], tuple[str, int]] | None = None
    sequence_positions: Sequence[int | None] | None = None
    halts: Collection[int] = ()

    def __post_init__(self) -> None:
        if self.rules is None:
            if self.family is None:
                raise TypeError("TimingSetup needs rules or family.")
            self.rules = RULES[self.family]


class PlayedRow(NamedTuple):
    """One played row: where it comes from and when it plays."""

    order_idx: int      # position in TimingSetup.orders
    sequence_idx: int | None  # position in the song's pattern_seq (orders without skip markers);
    #                           None after the first ORDER_END (reached only by a jump)
    pattern_idx: int
    row: int
    start: float        # seconds
    end: float          # seconds
    speed: int          # ticks per row at the start of the row
    tempo: float        # tempo on the row's first tick (fractional in some formats)
    jumped: bool        # reached by a jump, break or loop rather than by moving on one row


class RowTicks(NamedTuple):
    """The ticks of one played row: ``repeats`` times ``ticks_per_repeat`` of them."""

    ticks_per_repeat: int   # the speed the row plays at (its own speed command included), plus fine_delay
    repeats: int            # 1, plus the row delay (EEx / SEx)
    fine_delay: int         # extra ticks of every repeat (S6x), counted in ticks_per_repeat
    times: tuple[float, ...]  # seconds: the start of every tick, then the end of the last one. The first is
    #                           the row's ``start`` and the last its ``end``, exactly


@dataclass(frozen=True, slots=True)
class PlaybackEnd:
    """Why and where a walk ended, and what it came back to (:attr:`reason` sums it up).

    Orders are positions in ``TimingSetup.orders``, as ``PlayedRow.order_idx`` is; :func:`order_positions`
    gives their positions in the song's ``pattern_seq``. Seconds count from the start of the walk.
    Rows a format leaves out of ``Song._simulate`` (the row of its own an OctaMED play sequence's jump
    can play) count here, since they take time.
    """

    via: str | None             # how playback left the last row: 'next' (moving on one row, or to the next
    #                             order), 'break', 'jump' (Bxx) or 'loop' (pattern loop); None: no row played
    ran_out: bool               # leaving the last row reached the order list's end or an end marker (by moving
    #                             on, a break or a jump): playback continued at the restart position, or stopped
    halted: bool                # ... and that marker is a command stopping the song (``TimingSetup.halts``)
    loop_order: int | None      # the already played row playback came back to; None if it stopped (halted,
    loop_row: int | None        # at the end of a subsong, nothing more to play, or no row played)
    intro_seconds: float        # when that row first started (total_seconds without one)
    loop_seconds: float         # from there to the end (0.0 without one)
    total_seconds: float        # the end of the last row
    last_order: int | None      # the last row played; None if no row played
    last_row: int | None
    visited_orders: dict[int, float]  # the orders rows played in, as first reached: {order: seconds}
    restarts: tuple[float, ...]  # every time playback reached the list's end or an end marker and went on at
    #                              the restart position (the last one included, a halt not); empty if never

    @property
    def reason(self) -> str:
        """``'empty'`` (no row played), ``'halt'`` (a command stopping the song), ``'order_end'`` (the order list
        ended and nothing played after it: see ``start_order`` in :func:`simulate`), ``'order_wrap'`` (the order
        list ended and playback came back to played rows from the restart position) or ``'backward_jump'`` (a
        jump, break or pattern loop did). It comes back to ``loop_order``, ``loop_row`` in the last two only."""
        if self.last_order is None:
            return 'empty'
        if self.halted:
            return 'halt'
        if self.loop_order is None:
            return 'order_end'
        # Moving on into played rows: what led back is the restart, when there was one since they first played.
        wrapped = self.via != 'jump' and bool(self.restarts) and self.restarts[-1] > self.intro_seconds
        return 'order_wrap' if self.ran_out or wrapped else 'backward_jump'


class PlaybackTrace:
    """Collects what :func:`simulate` knows beyond its rows; pass a new one to each walk.

    :param ticks: True to work out every row's ticks.

    ``came_by`` and ``came_past_end`` tell how playback came to the row last yielded: what
    ``PlaybackEnd.via`` and ``ran_out`` tell of the way out of the last row (None, False: the first row).
    ``ticks`` holds the :class:`RowTicks` of the row last yielded (None unless asked for): read it
    before taking the next row. ``restarts`` grows as playback goes: it is not empty once a row
    after the order list's end is yielded. ``end`` is the :class:`PlaybackEnd`, None until the walk
    has ended by itself (it stays None when the rows are not all taken or ``max_steps`` is exceeded).
    """

    __slots__ = ('want_ticks', 'ticks', 'restarts', 'end', 'came_by', 'came_past_end', '_last', '_via', '_ran_out', '_halted')

    def __init__(self, *, ticks: bool = False) -> None:
        self.want_ticks = ticks
        self.ticks: RowTicks | None = None
        self.restarts: list[float] = []
        self.end: PlaybackEnd | None = None
        self.came_by: str | None = None
        self.came_past_end = False
        self._last: tuple[int, int] | None = None
        self._via: str | None = None
        self._ran_out = False
        self._halted = False

    def _row_played(self, order_idx: int, row: int) -> None:
        self.came_by, self.came_past_end = self._via, self._ran_out
        self._last, self._via, self._ran_out, self._halted = (order_idx, row), 'next', False, False

    def _order_end(self, elapsed: float, halted: bool, stops: bool) -> None:
        """Playback left the last row for the order list's end or an end marker (``halted``: a command stopping
        the song), and continues at the restart position unless it ``stops``."""
        if not self._ran_out:
            self._ran_out, self._halted = True, halted
            if not (stops or halted):
                self.restarts.append(elapsed)

    def _finish(self, visited: dict[tuple, float], key: tuple | None, playable: set[int], elapsed: float) -> None:
        """The walk ended, stepping again on the ``visited`` entry ``key`` (None: nothing more was playable)."""
        if self._halted:
            key = None                       # the song stopped: the walk went to the restart position to end
        loop: tuple[int, int, float] | None = None
        orders: dict[int, float] = {}
        found = False
        for entry, seconds in visited.items():
            found = found or entry == key    # (None is no entry)
            order_idx, row, ignored, _ = entry
            if ignored or order_idx not in playable:
                continue                     # no row played: what it came back to is the next row that did
            orders.setdefault(order_idx, seconds)
            if found and loop is None:
                loop = order_idx, row, seconds
        loop_order, loop_row, intro = loop or (None, None, elapsed)
        last_order, last_row = self._last or (None, None)
        self.end = PlaybackEnd(via=self._via, ran_out=self._ran_out, halted=self._halted, loop_order=loop_order,
                               loop_row=loop_row, intro_seconds=intro, loop_seconds=elapsed - intro, total_seconds=elapsed,
                               last_order=last_order, last_row=last_row, visited_orders=orders,
                               restarts=tuple(self.restarts))


def order_positions(setup: TimingSetup) -> dict[int, int]:
    """``{order: position in the song's pattern_seq}`` of the entries of ``setup.orders`` that have one:
    the ``PlayedRow.sequence_idx`` of their rows."""
    if setup.sequence_positions is not None:
        return {idx: pos for idx, pos in enumerate(setup.sequence_positions) if pos is not None}
    positions: dict[int, int] = {}
    for order_idx, pat_idx in enumerate(setup.orders):
        if pat_idx == ORDER_END:
            break
        if pat_idx != ORDER_SKIP:
            positions[order_idx] = len(positions)
    return positions


def playable_orders(setup: TimingSetup) -> list[int]:
    """The entries of ``setup.orders`` that name a stored pattern, in order (those past an end marker included)."""
    patterns = setup.patterns
    n_patterns = len(patterns)
    return [order_idx for order_idx, pat_idx in enumerate(setup.orders)
            if 0 <= pat_idx < n_patterns and patterns[pat_idx] is not None]


def row_cells(pat: Pattern, row: int) -> Sequence[tuple[int, Note]]:
    """A row's ``(channel, note)`` cells, for ``commands``: only the cells a loaded pattern stores
    while its grid is not built (scanning a song does not build it), else one per channel."""
    stored = pat._rows_of_cells()
    if stored is not None:
        return stored[row]
    data = pat.data
    return [(channel, data[channel][row]) for channel in range(pat.n_channels)]


def row_notes(pat: Pattern, row: int) -> list[Note]:
    """Every channel's note on a row, to read only: while a loaded pattern's grid is not built (reading
    a row does not build it), the cells it does not store share one empty note."""
    stored = pat._rows_of_cells()
    if stored is None:
        data = pat.data
        return [data[channel][row] for channel in range(pat.n_channels)]
    notes = [pat._note_class()] * pat.n_channels
    for channel, note in stored[row]:
        notes[channel] = note
    return notes


def pattern_notes(pat: Pattern) -> Iterator[Note]:
    """A pattern's cells, channel by channel: only the cells a loaded pattern stores while its grid
    is not built (the others are empty), else every cell."""
    stored = pat._stored_cells()
    if stored is not None:
        for rows in stored.values():
            yield from rows.values()
    else:
        for column in pat.data:
            yield from column


def cell_columns(pat: Pattern, empty: Note) -> list[list[Note]]:
    """Each channel's cells by row, to read only: for a loaded pattern whose grid is not built, its
    stored cells and ``empty`` (one shared note) for the others, without building the grid."""
    stored = pat._stored_cells()
    if stored is None:
        return pat.data
    columns = []
    for channel in range(pat.n_channels):
        column = [empty] * pat.n_rows
        for row, note in stored.get(channel, {}).items():
            if row < pat.n_rows:
                column[row] = note
        columns.append(column)
    return columns


def is_blank(pat: Pattern) -> bool:
    """Whether every cell of a pattern is empty (a placeholder pattern that plays nothing)."""
    return all(note.is_empty() for note in pattern_notes(pat))


def tick_seconds(tempo: float) -> float:
    """Duration of one tick at ``tempo`` BPM, in seconds."""
    return _TICK_SECONDS_AT_TEMPO_1 / tempo


_ST2_TEMPO_FACTOR = (140, 50, 25, 15, 10, 7, 6, 4, 3, 3, 2, 2, 2, 2, 1, 1)


def st2_tempo(param: int) -> float:
    """The tempo (BPM) Scream Tracker 2's ``Axy`` byte gives.

    ST2 ties the tick length to the speed: it divides its mixing rate, 23863 Hz,
    by ``50`` minus a factor of ``x`` times ``y``. ``A60`` is about 125 BPM.
    """
    param = _index('tempo parameter', param)   # TypeError for a bool or a non-int
    rate = 23863
    divisor = 50 - ((_ST2_TEMPO_FACTOR[param >> 4] * (param & 0x0F)) >> 4)
    # The tick length is unsigned 16-bit: a divisor of 0 or less gives 0 samples, which wraps to 65536.
    samples_per_tick = rate // divisor if divisor > 0 else 0
    if samples_per_tick <= 0:
        samples_per_tick += 65536
    denominator = samples_per_tick * 2
    return ((rate * 5 * 10000 + denominator // 2) // denominator) / 10000


def _decimal_row(param: int) -> int:
    """Row number of a ``Dxx`` / S3M ``Cxx`` break: the two digits are read as decimal."""
    return (param >> 4) * 10 + (param & 0x0F)


def simulate(setup: TimingSetup, max_steps: int = 250_000, *, start_order: int | None = None, start_row: int = 0,
             trace: PlaybackTrace | None = None) -> Iterator[PlayedRow]:
    """Yield the rows of a song in playback order, with their timing.

    :param start_order: The position in ``setup.orders`` playback starts at, at 0 seconds, with the
        song's initial speed and tempo and no effect memory, as a subsong does. Entries that play
        no pattern are passed over, as at the start of the song (end markers included); no row
        plays when none after them does. None: the first order that plays a pattern. After that
        one (a subsong), the order list's end and end markers stop playback, rather than
        continuing at the restart position, unless that is ``start_order`` or after it.
    :param start_row: The row it starts at.
    :param trace: A new :class:`PlaybackTrace`, to learn how playback ended and, if it asks for
        them, the ticks of every row.
    :raises RuntimeError: More than ``max_steps`` rows were played.
    :raises IndexError: ``start_order`` is not in ``setup.orders``, or ``start_row`` not in the
        pattern playback starts with.
    :raises TypeError: ``max_steps`` is a bool or not an int.
    :raises ValueError: ``max_steps`` is not positive.
    """
    return _simulate(setup, max_steps, start_order=start_order, start_row=start_row, trace=trace)


def _simulate(setup: TimingSetup, max_steps: int = 250_000, *, start_order: int | None = None, start_row: int = 0,
              trace: PlaybackTrace | None = None, one_pattern: bool = False,
              repeats: list[int] | None = None) -> Iterator[PlayedRow]:
    """:func:`simulate`, with two options for ``Song.get_effective_row_count``.

    :param one_pattern: Stop when playback leaves the first order (by a jump,
        a break or the pattern's end; a pattern loop stays).
    :param repeats: A list to append how many times each played row plays
        (1, plus its row delay) to.
    """
    if max_steps.__class__ is not int:
        max_steps = _index('max_steps', max_steps)
    if max_steps <= 0:
        raise ValueError(f"Invalid max_steps {max_steps} (expected > 0).")
    rules = setup.rules
    mod_like = rules.e_commands            # ProTracker-style E-commands
    st2_speed = rules.st2_speed
    decimal_break = rules.decimal_break
    break_limit_64 = rules.break_limit_64
    ignore_se0 = rules.ignore_se0
    bxx_after_dxx_row0 = rules.bxx_after_dxx_row0
    xm_rules = rules.xm_pattern_start_row
    mod_delayed_break = rules.mod_delayed_break
    shared_loop = rules.shared_loop
    vblank = rules.vblank
    reset_loops_on_jump = rules.reset_loops_on_jump
    loop_skips_delayed_row = rules.loop_skips_delayed_row
    tempo_slide_per_tick = rules.tempo_slide_per_tick
    loop_target_reset, exclusive_loops = rules.loop_target_reset, rules.exclusive_loops
    jump_during_loop, loop_cancels_jump = rules.jump_during_loop, rules.loop_cancels_jump
    min_tempo, max_tempo = rules.min_tempo, rules.max_tempo
    orders = list(setup.orders)
    while orders and orders[-1] == ORDER_END:
        orders.pop()                       # trailing end markers are dropped: the list ends there anyway
    patterns = setup.patterns

    # The pattern count: placeholders past the last stored pattern (``None`` at the end) are past it,
    # like indices past the list; a ``None`` before a stored pattern is a pattern that failed to load.
    n_stored = len(patterns)
    while n_stored and patterns[n_stored - 1] is None:
        n_stored -= 1

    playable = set(playable_orders(setup))
    start_row = _index('start row', start_row)
    order_idx = 0
    if start_order is not None:
        order_idx = start_order = _index('start order', start_order)
        if not 0 <= start_order < len(setup.orders):
            raise IndexError(f"Invalid start order {start_order} (the order list has {len(setup.orders)} entries).")
    while order_idx < len(orders) and order_idx not in playable:
        order_idx += 1                 # playback starts at the first pattern; the entries before it are not visited
    if order_idx >= len(orders):
        if trace is not None:
            trace._finish({}, None, playable, 0.0)
        return
    first = patterns[orders[order_idx]]
    if start_row and (first is None or not 0 <= start_row < first.n_rows):
        raise IndexError(f"Invalid start row {start_row} (order {order_idx}'s pattern has "
                         f"{0 if first is None else first.n_rows} rows).")
    seq_of_order = order_positions(setup)
    restart = setup.restart if 0 <= setup.restart < len(orders) else 0
    # A subsong does not run into the song before it.
    stops_at_end = start_order is not None and restart < start_order and order_idx > min(playable)
    halts = setup.halts

    speed, tempo = setup.speed, setup.tempo
    tick_duration = setup.tick_duration or tick_seconds
    n_ch = 256
    tempo_memory = [0] * n_ch      # T00 repeats the channel's last Txx
    cmd_ex_memory = [0] * n_ch     # S00 repeats the channel's last Sxx
    loop_start = [0] * n_ch
    loop_count = [0] * n_ch
    loops_key: tuple = ()          # the running pattern loops, part of a row's state (() if none)
    seconds_at: dict[float, float] = {}   # tick_duration per tempo, for rows with one tempo
    next_pattern_start_row = 0     # FT2 E60 quirk (XM)
    visited: dict[tuple, float] = {}   # the entries playback stepped on -> when it first did
    elapsed = 0.0
    steps = 0
    tick_tempos: list[float] | None    # a row's tempo on each tick (None: the same on all, without a tempo command)
    offsets: list[float]               # its ticks' starts, when asked for and timed by row_seconds
    row = start_row
    jumped = False
    ignore_row = False             # ProTracker: the target of a break on a delayed row is skipped

    while True:
        # Find the next order that plays. Skipped entries keep a pending
        # break row. An entry without a pattern counts as visited once playback stepped onto it, and
        # stepping onto it again ends the song.
        guard = 0
        while order_idx not in playable:
            guard += 1
            if guard > 4 * len(orders) + 8:
                if trace is not None:
                    trace._finish(visited, None, playable, elapsed)
                return
            while order_idx >= len(orders) or not 0 <= orders[order_idx] < n_stored:
                if order_idx >= len(orders) or orders[order_idx] == ORDER_END:
                    if trace is not None:
                        trace._order_end(elapsed, order_idx in halts, stops_at_end)
                        if stops_at_end:
                            trace._finish(visited, None, playable, elapsed)
                    if stops_at_end:
                        return
                    if order_idx == restart:
                        break
                    order_idx = restart
                else:
                    order_idx += 1
                if order_idx < len(orders) and order_idx not in playable:
                    skipped = (order_idx, 0, ignore_row, loops_key)
                    if skipped in visited:
                        if trace is not None:
                            trace._finish(visited, skipped, playable, elapsed)
                        return
                    visited[skipped] = elapsed
            if order_idx in playable:
                break
            if order_idx == restart:
                if trace is not None:
                    trace._finish(visited, None, playable, elapsed)
                return
            order_idx += 1
        pat_idx = orders[order_idx]
        pat = patterns[pat_idx]
        assert pat is not None               # it is playable
        n_rows = pat.n_rows
        if row >= n_rows:
            row = 0

        key = (order_idx, row, ignore_row, loops_key)
        if key in visited:
            if trace is not None:
                trace._finish(visited, key, playable, elapsed)
            return
        visited[key] = elapsed
        if steps >= max_steps:
            raise RuntimeError(f"Playback exceeded max_steps={max_steps}; possible runaway playback loop.")
        steps += 1

        # Where playback goes after this row unless an effect says otherwise.
        next_order, next_row = order_idx, row + 1
        if next_row >= n_rows:
            next_order, next_row = order_idx + 1, 0
            if xm_rules:
                next_row, next_pattern_start_row = next_pattern_start_row, 0

        if ignore_row:
            ignore_row = False
            order_idx, row = next_order, next_row
            continue

        commands = setup.commands(pat, row)

        # First pass: speed and delays decide how many ticks the row lasts.
        row_delay = None          # extra repeats of the row
        fine_delay = 0            # extra ticks per repeat
        resolved: list[tuple[int, str, Any]] = []   # (channel, letter, param): STM's tempos are floats
        for channel, letter, param in commands:
            if mod_like:
                if letter == 'F':
                    if param < 0x20 or vblank:
                        if param:
                            speed = param
                        continue
                elif letter == 'E' and param >> 4 == 0xE:
                    row_delay = param & 0x0F          # the rightmost EEx wins
                elif letter == 'S' and param >> 4 == 0x6:
                    fine_delay += param & 0x0F        # STP fractional speed (written by STP's timing commands)
                    continue
            elif letter == 'A':
                if st2_speed:
                    if param:
                        speed = max(param >> 4, 1)
                        resolved.append((channel, 'T', st2_tempo(param)))
                    continue
                if param:
                    speed = param
                continue
            elif letter == 'S':
                sub, x = param >> 4, param & 0x0F   # delays use the written value...
                if sub == 0x6:
                    fine_delay += x
                elif sub == 0xE and row_delay is None and (not ignore_se0 or x):
                    row_delay = x                    # ...the leftmost SEx wins (ST3 ignores SE0)
                if param:                            # ...other S commands recall S00
                    cmd_ex_memory[channel] = param
                else:
                    param = cmd_ex_memory[channel]
            resolved.append((channel, letter, param))

        # Second pass, in channel order: tempo, jumps, breaks and pattern loops.
        jump_order = None
        break_row = None
        loop_target = None
        tempo_cmds: list[tuple[str, float]] = []   # ('set', bpm) and ('slide', param)
        for channel, letter, param in resolved:
            if letter in ('B', 'jump_current'):
                next_pattern_start_row = 0
                if bxx_after_dxx_row0 and break_row is not None:
                    break_row = 0                    # Bxx after Dxx: FT2/ProTracker go to row 0
                jump_order = order_idx if letter == 'jump_current' else param
            elif letter == ('D' if mod_like else 'C'):
                row_target = _decimal_row(param) if decimal_break else param
                if break_limit_64 and row_target >= 64:
                    continue                         # ST3 ignores invalid breaks
                next_pattern_start_row = 0
                break_row = row_target
            elif letter == ('F' if mod_like else 'T'):
                if mod_like:
                    tempo_cmds.append(('set', param))
                    continue
                if setup.tempo_command is not None:
                    tempo_cmds.append(setup.tempo_command(param))
                    continue
                if param:
                    # the memory keeps only the low byte of an MPTM tempo past 255 (Txx with #xx)
                    tempo_memory[channel] = param & 0xFF if type(param) is int and param > 0xFF else param
                else:
                    param = tempo_memory[channel]
                tempo_cmds.append(('set', param) if param >= min_tempo else ('slide', param))
            elif (mod_like and letter == 'E' and param >> 4 == 0x6) or (not mod_like and letter == 'S' and param >> 4 == 0xB):
                target = _pattern_loop(0 if shared_loop else channel, row, param & 0x0F, loop_start, loop_count,
                                       loop_target_reset, exclusive_loops)
                loops_key = tuple(loop_count) if any(loop_count) else ()
                if target is None:
                    continue
                next_pattern_start_row = target      # FT2 E60 quirk
                if xm_rules and break_row is not None:
                    break_row = target               # FT2: E6x overrides a Dxx to its left
                loop_target = target
                if loop_cancels_jump:
                    jump_order = None                # IT: SBx overrides a Bxx to its left

        ticks_per_repeat = speed + fine_delay
        n_ticks = ticks_per_repeat * (1 + (row_delay or 0))
        start = elapsed
        if setup.row_seconds is not None:
            tick_tempos = (_row_tempos(tempo, n_ticks, ticks_per_repeat, tempo_cmds, min_tempo, max_tempo,
                                       tempo_slide_per_tick) if tempo_cmds else [tempo] * n_ticks)
            row_tempo = tick_tempos[0] if tick_tempos else tempo
            if tick_tempos:
                tempo = tick_tempos[-1]
            if trace is not None and trace.want_ticks:
                offsets = []
                elapsed += setup.row_seconds(pat, row, speed, tick_tempos, offsets)
            else:
                elapsed += setup.row_seconds(pat, row, speed, tick_tempos)
        elif not tempo_cmds:
            # No tempo command: every tick at the current tempo (what _row_tempos returns), one addition each.
            row_tempo, tick_tempos = tempo, None
            seconds = seconds_at.get(tempo)
            if seconds is None:
                seconds = seconds_at[tempo] = tick_duration(tempo)
            for _ in range(n_ticks):
                elapsed += seconds
        else:
            tick_tempos = _row_tempos(tempo, n_ticks, ticks_per_repeat, tempo_cmds, min_tempo, max_tempo,
                                      tempo_slide_per_tick)
            row_tempo = tick_tempos[0] if tick_tempos else tempo
            if tick_tempos:
                tempo = tick_tempos[-1]
            if tick_tempos and tick_tempos.count(tick_tempos[0]) == len(tick_tempos):
                # One tempo for the whole row: the same additions, with one tick_duration call.
                seconds = tick_duration(tick_tempos[0])
                for _ in tick_tempos:
                    elapsed += seconds
            else:
                for tick_tempo in tick_tempos:
                    elapsed += tick_duration(tick_tempo)
        if repeats is not None:
            repeats.append(1 + (row_delay or 0))
        if trace is not None:
            trace._row_played(order_idx, row)
            if trace.want_ticks:
                times: tuple[float, ...]
                if setup.row_seconds is not None:
                    times = (start, *[min(start + offset, elapsed) for offset in offsets[1:]],
                             *([elapsed] if offsets else []))
                else:                        # the additions made above, one by one
                    times = tuple(accumulate([seconds_at[tempo]] * n_ticks if tick_tempos is None
                                             else map(tick_duration, tick_tempos), initial=start))
                trace.ticks = RowTicks(ticks_per_repeat, 1 + (row_delay or 0), fine_delay, times)
        yield PlayedRow(order_idx, seq_of_order.get(order_idx), pat_idx, row, start, elapsed, speed, row_tempo, jumped)

        # Decide where to go next: a jump, break or pattern loop target, or the next row.
        do_jump, do_break, do_loop = jump_order is not None, break_row is not None, loop_target is not None
        break_to_row = False
        if (do_jump or do_break) and (not do_loop or xm_rules or (jump_during_loop and do_jump)):
            if jump_order is None:               # not do_jump
                jump_order = order_idx + 1
            if break_row is None:                # not do_break
                break_row = 0
            if trace is not None:
                trace._via = 'jump' if do_jump else 'break'
            if jump_order >= len(orders) and not stops_at_end:   # (else the end is reached above)
                if trace is not None:
                    trace._order_end(elapsed, jump_order in halts, False)
                jump_order = restart
            if reset_loops_on_jump and jump_order != order_idx:
                loop_count[:] = [0] * n_ch       # leaving the pattern ends running loops
                loops_key = ()
            next_order, next_row = jump_order, break_row
            break_to_row = True
        elif loop_target is not None:            # do_loop
            if trace is not None:
                trace._via = 'loop'
            next_order, next_row = order_idx, loop_target
            if row_delay is not None and loop_skips_delayed_row:
                next_row += 1                    # FT2/ProTracker skip the loop's first row after a row delay
            if loop_target >= n_rows:
                next_order, next_row = order_idx + 1, 0

        if one_pattern and (break_to_row or next_order != order_idx):
            return
        # A MOD break on a row with EEx (x >= 1) skips the row it breaks to.
        ignore_row = mod_delayed_break and break_to_row and (row_delay or 0) >= 1
        if shared_loop and (next_row == 0 or break_to_row):
            loop_start[:] = [0] * n_ch           # ST3 resets loop starts at every pattern change
        jumped = break_to_row or do_loop
        order_idx, row = next_order, next_row


def _pattern_loop(slot: int, row: int, x: int,
                  loop_start: list[int], loop_count: list[int],
                  target_reset: bool, exclusive: bool) -> int | None:
    """Apply a pattern-loop command; return the row to loop back to, or None.

    ``slot`` is the loop's: the channel's, or 0 for all channels (``TimingRules.shared_loop``).
    With ``target_reset`` a finished loop starts the next loop on the row after it (unless a
    new loop start is set); with ``exclusive`` a loop does not start while another channel's
    loop is running.
    """
    if x == 0:
        loop_start[slot] = row
        return None
    if loop_count[slot]:
        loop_count[slot] -= 1
        if not loop_count[slot]:
            if target_reset:
                loop_start[slot] = row + 1
            return None
    else:
        if exclusive and any(count for ch, count in enumerate(loop_count) if ch != slot):
            return None
        loop_count[slot] = x
    return loop_start[slot]


def _row_tempos(tempo: float, n_ticks: int, ticks_per_repeat: int, tempo_cmds: list[tuple[str, float]],
                min_tempo: float, max_tempo: float, per_tick: bool) -> list[float]:
    """Return the tempo in effect on each tick of a row.

    ``tempo_cmds`` holds ``('set', bpm)`` and ``('slide', param)`` in channel
    order. Sets act on the first tick of every repeat (row delay), slides
    (``T0x`` down, ``T1x`` up) on every other tick.
    """
    def slide(t: float, param: int) -> float:
        delta = param & 0x0F
        t = t + delta if param & 0xF0 == 0x10 else t - delta
        return min(max_tempo, max(min_tempo, t))

    if not per_tick:
        # The whole-row length estimate: commands in channel order, each slide applied
        # once per non-first tick, and the whole row timed at the final tempo.
        slide_ticks = n_ticks - n_ticks // ticks_per_repeat
        for kind, value in tempo_cmds:
            if kind == 'set':
                tempo = min(max_tempo, value)
            else:
                for _ in range(slide_ticks):
                    tempo = slide(tempo, int(value))   # slide parameters are ints
        return [tempo] * n_ticks

    tempos = []
    for tick in range(n_ticks):
        first = tick % ticks_per_repeat == 0
        for kind, value in tempo_cmds:
            if kind == 'set' and first:
                tempo = min(max_tempo, value)
            elif kind == 'slide' and not first:
                tempo = slide(tempo, int(value))   # slide parameters are ints
        tempos.append(tempo)
    return tempos
