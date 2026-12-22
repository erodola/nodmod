"""What the playback engine tells beyond its rows (#237, #218): how playback ended, where it came back to,
the ticks of each row, and playback from a later order."""
from __future__ import annotations

from typing import Any

import pytest

from nodmod import DBMSong, ITSong, MODSong, MPTMSong, load_song_from_bytes
from nodmod.medsong import MEDSong
from nodmod.playback import (ORDER_END, ORDER_SKIP, PlaybackTrace, TimingSetup, order_positions, playable_orders,
                             simulate)
from nodmod.types import MODNote, Pattern
TICK = 0.02                   # at 125 BPM
ROW = 6 * TICK


def _setup(orders: list[int], rows: dict[tuple[int, int], list], family: str = 'mod', n_patterns: int = 3,
           n_rows: int = 4, **options: Any) -> TimingSetup:
    """A song of ``n_rows``-row patterns whose commands are ``rows[pattern, row] = [(channel, letter, param)]``."""
    patterns = [Pattern._from_cells(n_rows, 4, MODNote, {}) for _ in range(n_patterns)]
    number = {id(pat): i for i, pat in enumerate(patterns)}
    return TimingSetup(family=family, orders=orders, patterns=patterns, speed=6, tempo=125,
                       commands=lambda pat, row: rows.get((number[id(pat)], row), []), **options)


def _walk(setup: TimingSetup, **options: Any) -> tuple[list, list, Any]:
    """``(rows, ticks of each row, end)`` of a walk, checked to give the rows an untraced one gives."""
    trace = PlaybackTrace(ticks=True)
    rows, ticks = [], []
    for played in simulate(setup, trace=trace, **options):
        assert trace.end is None
        rows.append(played)
        assert trace.ticks is not None
        ticks.append(trace.ticks)
    for played, tick in zip(rows, ticks):
        assert tick.times[0] == played.start and tick.times[-1] == played.end
        assert len(tick.times) == tick.ticks_per_repeat * tick.repeats + 1 and list(tick.times) == sorted(tick.times)
    assert rows == list(simulate(setup, **options))
    assert trace.end is not None
    assert trace.end.total_seconds == (rows[-1].end if rows else 0.0)
    return rows, ticks, trace.end


def _places(rows: list) -> list[tuple[int, int]]:
    return [(row.order_idx, row.row) for row in rows]


def test_jump_back_with_an_intro() -> None:
    rows, _, end = _walk(_setup([0, 1, 2], {(2, 3): [(0, 'B', 1)]}))
    assert (end.via, end.ran_out, end.restarts, end.reason) == ('jump', False, (), 'backward_jump')
    assert (end.loop_order, end.loop_row, end.last_order, end.last_row) == (1, 0, 2, 3)
    assert end.intro_seconds == rows[4].start and end.intro_seconds + end.loop_seconds == pytest.approx(12 * ROW)
    assert end.visited_orders == {0: 0.0, 1: rows[4].start, 2: rows[8].start}


def test_jump_back_into_a_pattern_and_orders_never_reached() -> None:
    rows, _, end = _walk(_setup([0, 1, 2], {(1, 1): [(0, 'B', 0), (1, 'D', 2)]}))
    assert (end.via, end.loop_order, end.loop_row, end.last_order, end.last_row) == ('jump', 0, 2, 1, 1)
    assert end.intro_seconds == rows[2].start and list(end.visited_orders) == [0, 1]


@pytest.mark.parametrize('restart', [0, 1])
@pytest.mark.parametrize('leave, via', [([], 'next'), ([(0, 'D', 0)], 'break'), ([(0, 'B', 9)], 'jump')])
def test_running_off_the_end(restart: int, leave: list, via: str) -> None:
    """Moving on from the last order, a break on it and a jump past the list all continue at the restart position."""
    rows, _, end = _walk(_setup([0, 1], {(1, 3): leave}, restart=restart))
    assert (end.via, end.ran_out, end.loop_order, end.loop_row) == (via, True, restart, 0)
    assert end.reason == 'order_wrap'
    assert end.intro_seconds == rows[4 * restart].start and end.restarts == (rows[-1].end,)


def test_restart_at_rows_not_played_yet() -> None:
    """The list runs out, playback goes on at orders jumped over, and comes back by moving on: both show."""
    rows, _, end = _walk(_setup([0, 1, 2], {(0, 3): [(0, 'B', 2)]}, restart=1))
    assert [row.order_idx for row in rows[::4]] == [0, 2, 1]
    assert (end.via, end.ran_out, end.loop_order) == ('next', False, 2) and end.restarts == (rows[7].end,)
    assert end.reason == 'order_wrap' and end.intro_seconds == rows[4].start
    assert list(end.visited_orders) == [0, 2, 1]


def test_end_markers() -> None:
    orders = [0, ORDER_SKIP, 1, ORDER_END, 2]
    rows, _, end = _walk(_setup(orders, {}, 's3m'))
    assert (end.via, end.ran_out, end.loop_order, end.last_order) == ('next', True, 0, 2)
    assert list(end.visited_orders) == [0, 2]
    # a jump past the marker, to a subsong that jumps back within itself
    rows, _, end = _walk(_setup(orders, {(0, 0): [(0, 'B', 4)], (2, 3): [(0, 'B', 4)]}, 's3m'))
    assert (end.via, end.ran_out, end.loop_order, end.restarts) == ('jump', False, 4, ())
    assert order_positions(_setup(orders, {})) == {0: 0, 2: 1}
    assert playable_orders(_setup(orders, {})) == [0, 2, 4]


def test_nothing_more_playable() -> None:
    """The restart entry is an end marker itself: playback stops there."""
    rows, _, end = _walk(_setup([0, ORDER_END, 1], {}, 's3m', restart=1))
    assert [row.order_idx for row in rows[::4]] == [0]
    assert (end.ran_out, end.loop_order, end.loop_row, end.loop_seconds) == (True, None, None, 0.0)
    assert end.reason == 'order_end'
    assert end.intro_seconds == end.total_seconds == rows[-1].end
    _, _, end = _walk(_setup([ORDER_SKIP, 7], {}))
    assert (end.via, end.last_order, end.loop_order, end.visited_orders) == (None, None, None, {})
    assert end.reason == 'empty'


def test_coming_back_to_a_skipped_order_gives_the_row_after_it() -> None:
    rows, _, end = _walk(_setup([0, ORDER_SKIP, ORDER_SKIP, 1], {(1, 3): [(0, 'B', 1)]}, 's3m'))
    assert len(rows) == 8 and (end.via, end.ran_out) == ('jump', False)
    assert (end.loop_order, end.loop_row, end.intro_seconds) == (3, 0, rows[4].start) and end.reason == 'backward_jump'


def test_pattern_loops_are_not_the_end() -> None:
    """A pattern loop repeats rows in another state, and playback goes on."""
    rows, _, end = _walk(_setup([0], {(0, 1): [(0, 'E', 0x60)], (0, 2): [(0, 'E', 0x62)]}))
    assert [row.row for row in rows] == [0, 1, 2, 1, 2, 1, 2, 3]
    assert (end.via, end.ran_out, end.loop_row, end.last_row) == ('next', True, 0, 3)


def test_delayed_break_comes_back_to_the_row_after_the_one_it_skips() -> None:
    """ProTracker: a break on a row with a row delay skips the row it breaks to, which plays no row here."""
    rows, ticks, end = _walk(_setup([0], {(0, 3): [(0, 'E', 0xE1), (1, 'B', 0), (2, 'D', 1)]}))
    assert _places(rows) == [(0, 0), (0, 1), (0, 2), (0, 3)] and ticks[3].repeats == 2
    assert (end.via, end.loop_order, end.loop_row) == ('jump', 0, 2) and end.intro_seconds == rows[2].start


def test_ticks_of_row_delays_and_fine_delays() -> None:
    _, ticks, _ = _walk(_setup([0], {(0, 0): [(0, 'A', 3), (1, 'S', 0xE2), (2, 'S', 0x61), (3, 'S', 0x62)]}, 's3m'))
    assert (ticks[0].ticks_per_repeat, ticks[0].repeats, ticks[0].fine_delay) == (6, 3, 3)
    assert ticks[0].times == pytest.approx([TICK * tick for tick in range(19)])
    assert (ticks[1].ticks_per_repeat, ticks[1].repeats, ticks[1].fine_delay) == (3, 1, 0)


def test_ticks_of_tempo_slides() -> None:
    _, ticks, _ = _walk(_setup([0], {(0, 1): [(0, 'T', 0x1A)]}, 'it'))
    lengths = [b - a for a, b in zip(ticks[1].times, ticks[1].times[1:])]
    assert lengths == pytest.approx([2.5 / tempo for tempo in (125, 135, 145, 155, 165, 175)])


@pytest.mark.parametrize('mode', ['classic', 'alternative', 'modern'])
@pytest.mark.parametrize('rate', [None, 48000])
def test_mptm_ticks(mode: str, rate: int | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ticks add up to the rows in the modes that time whole rows too, with a swing and tempo slides."""
    monkeypatch.setattr(MPTMSong, '_MIX_RATE', rate)
    song = MPTMSong()
    song.tempo_mode = mode
    song.set_effect(0, 0, 1, 'T13')
    song.set_effect(0, 1, 2, 'SE2')
    if mode == 'modern':
        song.tempo_swing = [18000000, 15554432, 16777216, 16777216]
    plain = list(song._simulate())
    trace = PlaybackTrace(ticks=True)
    lengths = []
    for at, played in enumerate(song._simulate(trace=trace)):
        ticks = trace.ticks
        assert played == plain[at] and ticks is not None
        assert (ticks.times[0], ticks.times[-1]) == (played.start, played.end)
        assert len(ticks.times) == ticks.ticks_per_repeat * ticks.repeats + 1
        lengths.append([b - a for a, b in zip(ticks.times, ticks.times[1:])])
        assert min(lengths[-1]) > 0
    assert len(lengths[2]) == 3 * len(lengths[0])
    assert lengths[0] == pytest.approx([lengths[0][0]] * len(lengths[0]), abs=1e-4)
    assert lengths[1] == sorted(lengths[1], reverse=True) and lengths[1][0] > lengths[1][-1]


def test_start_at_a_later_order() -> None:
    """A subsong starts with the song's speed and tempo, whatever the orders before it set."""
    song = {(0, 0): [(0, 'F', 3), (1, 'F', 0x80)], (2, 3): [(0, 'B', 2)]}
    rows, _, end = _walk(_setup([0, 1, 2], song), start_order=2)
    assert _places(rows) == [(2, row) for row in range(4)]
    assert (rows[0].start, rows[0].speed, rows[0].tempo) == (0.0, 6, 125)
    assert (end.loop_order, end.intro_seconds, list(end.visited_orders)) == (2, 0.0, [2])
    assert end.loop_seconds == pytest.approx(4 * ROW)
    rows, _, end = _walk(_setup([0, 1, 2], song), start_order=2, start_row=2)
    assert _places(rows) == [(2, 2), (2, 3), (2, 0), (2, 1)] and end.loop_row == 2
    # no effect memory: T00 and S00 recall nothing from before the start
    memory = {(0, 0): [(0, 'T', 0x90)], (1, 0): [(0, 'T', 0)]}
    rows, _, _ = _walk(_setup([0, 1], memory, 'it'), start_order=1)
    assert rows[0].tempo == 125


@pytest.mark.parametrize('leave', [[], [(0, 'C', 0)], [(0, 'B', 9)]])
@pytest.mark.parametrize('tail', [[], [ORDER_END], [ORDER_END, 0]])
def test_a_subsong_stops_where_the_order_list_ends(leave: list, tail: list[int]) -> None:
    """A start after the first playable order does not run into the song at the restart position."""
    if leave and leave[0][1] == 'B' and tail:
        leave = [(0, 'B', 4)]                       # onto the marker
    setup = _setup([0, ORDER_END, 1, 2, *tail], {(2, 3): leave}, 's3m')
    for start in (1, 2):                            # (entries playing nothing are passed over)
        rows, _, end = _walk(setup, start_order=start)
        assert [row.order_idx for row in rows] == [2] * 4 + [3] * 4 and rows[0].sequence_idx is None
        assert (end.reason, end.ran_out, end.restarts, end.loop_order) == ('order_end', True, (), None)
        assert (end.intro_seconds, end.loop_seconds) == (end.total_seconds, 0.0)
        assert end.visited_orders == {2: 0.0, 3: rows[4].start}
    setup = _setup([0, 1, 2], {}, 's3m')
    for options in ({}, {'start_order': 0}):        # the song itself wraps as it always did
        _, _, end = _walk(setup, **options)
        assert (end.reason, end.loop_order) == ('order_wrap', 0)


def test_a_subsong_wraps_to_a_restart_position_of_its_own() -> None:
    rows, _, end = _walk(_setup([0, 1, 2], {}, restart=2), start_order=1)
    assert [row.order_idx for row in rows[::4]] == [1, 2]
    assert (end.reason, end.loop_order, end.intro_seconds) == ('order_wrap', 2, rows[4].start)
    rows, _, end = _walk(_setup([0, 1, 2], {}, restart=1), start_order=2)
    assert (end.reason, len(rows)) == ('order_end', 4)


def test_start_errors() -> None:
    setup = _setup([0, ORDER_SKIP], {})
    for options in ({'start_order': 2}, {'start_order': -1}, {'start_row': 4}, {'start_row': -1}):
        with pytest.raises(IndexError, match='Invalid start'):
            next(simulate(setup, **options))
    for bad in (1.5, True, '1'):
        with pytest.raises(TypeError, match='Invalid start order'):
            next(simulate(setup, start_order=bad))  # type: ignore[arg-type]
    assert _walk(setup, start_order=1)[0] == []


def test_max_steps_still_ends_playback() -> None:
    trace = PlaybackTrace(ticks=True)
    with pytest.raises(RuntimeError, match='max_steps=3'):
        list(simulate(_setup([0], {}), 3, trace=trace))
    assert trace.end is None


def _end(song: Any, **options: Any) -> Any:
    trace = PlaybackTrace()
    rows = list(song._simulate(trace=trace, **options))
    return rows, trace.end


def test_mod_restart_vblank_and_order_ff() -> None:
    song = MODSong()
    for _ in range(2):
        song.add_pattern()
    song.set_sequence([0, 1, 2])
    song.set_restart_position(1)
    _, end = _end(song)
    assert (end.ran_out, end.loop_order) == (True, 1) and end.intro_seconds == pytest.approx(64 * ROW)
    song.pattern_seq = [0, 0xFF, 2]
    rows, end = _end(song, start_order=2)
    assert (rows[0].order_idx, rows[0].sequence_idx) == (2, 2)
    song.pattern_seq = [0, 0xFF, 2, 1]
    song.set_restart_position(0)
    rows, end = _end(song)
    assert (end.ran_out, end.last_order, end.total_seconds) == (True, 0, song.get_song_duration())
    noisetracker = MODSong()
    noisetracker.set_effect(0, 0, 0, 'F20')         # a speed of 32 with VBlank timing
    data = bytearray(noisetracker.to_bytes())
    data[1080:1084] = b'N.T.'
    vblank = load_song_from_bytes(bytes(data))
    trace = PlaybackTrace(ticks=True)
    next(vblank._simulate(trace=trace))
    assert trace.ticks is not None and trace.ticks.ticks_per_repeat == 32


def test_med_jump_row_of_its_own_and_stop() -> None:
    """A play sequence's jump from its first position plays a row of its own, which the song's rows leave out."""
    song = MEDSong()
    song.version = 2
    song.resize_pattern(0, 16)
    for _ in range(2):
        song.add_pattern(16)
    song.sequences[0].pattern_seq = [0, 1, 2]
    song.sequences[0].commands = [(0, 2, b'\x00\x02')]
    rows, end = _end(song)
    everything = list(simulate(song._timing_setup()))
    assert len(everything) == len(rows) + 1 and everything[0].end == rows[0].start > 0
    assert end.total_seconds == song.get_song_duration() and end.reason == 'order_wrap'
    assert (end.loop_order, end.loop_row, end.intro_seconds) == (0, 0, 0.0)   # (that row)
    for commands in ([(2, 1, b'')], [(1, 1, b'')]):                           # a stop command, last or not
        song.sequences[0].commands = commands
        rows, end = _end(song)
        assert len(rows) == 16 * commands[0][0] and end.total_seconds == song.get_song_duration()
        assert (end.reason, end.halted, end.last_order) == ('halt', True, commands[0][0] - 1)
        assert (end.loop_order, end.loop_seconds, end.intro_seconds) == (None, 0.0, end.total_seconds)
        assert end.restarts == () and [row.pattern_idx for row in rows[::16]] == [0, 1][:commands[0][0]]
    # two play sequences, each with its stop: the second is a subsong, and stops there too
    song.add_sequence()
    song.sequences[1].pattern_seq = [2, 1, 0]
    song.sequences[1].commands = [(2, 1, b'')]
    song.sections = [0, 1]
    rows, end = _end(song, start_order=4)
    assert [row.pattern_idx for row in rows[::16]] == [2, 1] and end.reason == 'halt'


@pytest.mark.parametrize('cls', [MPTMSong, DBMSong])
def test_another_sequence_plays_without_being_selected(cls: Any) -> None:
    song = cls()
    for _ in range(2):
        song.add_pattern()
    song.set_sequence([0, 1])
    other = song.add_sequence('other')
    song.sequences[other].pattern_seq = [2, 2, 1]
    song.sequences[other].order_list_raw = [2, 2, 1]
    if cls is MPTMSong:
        song.sequences[other].initial_speed, song.sequences[other].restart_position = 3, 1
    own = list(song._simulate())
    rows, end = _end(song, sequence=other)
    assert song.current_sequence == 0 and list(song._simulate(sequence=0)) == own != rows
    assert end.loop_order == (1 if cls is MPTMSong else 0)
    song.current_sequence = other
    assert rows == list(song._simulate())
    with pytest.raises(IndexError, match='sequence 2'):
        song._simulate(sequence=2)
    for bad in (True, 1.0):
        with pytest.raises(TypeError, match='sequence'):
            song._simulate(sequence=bad)


@pytest.mark.parametrize('cls', [MODSong, ITSong, MEDSong])
def test_one_sequence_formats_take_number_0_only(cls: Any) -> None:
    song = cls()
    assert list(song._simulate(sequence=0)) == list(song._simulate())
    with pytest.raises(IndexError, match='sequence 1'):
        song._simulate(sequence=1)
    with pytest.raises(TypeError, match='sequence'):
        song._simulate(sequence=False)
