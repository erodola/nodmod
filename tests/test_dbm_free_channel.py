"""DBM ``if_occupied='free_channel'`` and the global commands playback moves to a free channel (#244).

A DBM cell plays one of its two effects (and the other in the volume column when it fits); a global command it
loses moves to the first channel of its row whose effect is free, unless the row has that command already (any
``Exx`` for an ``Exx``). Durations of these rows were checked against openmpt123.
"""
from __future__ import annotations

import pytest

from nodmod import DBMSong


def _song(*cells: tuple[int, int, str, str]) -> DBMSong:
    song = DBMSong()
    for channel, row, effect, effect2 in cells:
        song.set_note(0, channel, row, 0, '', effect, effect2)
    return song


def _commands(song: DBMSong, row: int) -> list[tuple[int, str, int]]:
    pat = song.patterns[song.pattern_seq[0]]
    return sorted(song._timing_setup().commands(pat, row))


def _cells(song: DBMSong, row: int) -> list[tuple[str, str]]:
    return [(song.get_note_raw(0, row, ch).effect, song.get_note_raw(0, row, ch).effect2)
            for ch in range(song.n_channels)]


def test_a_delay_is_not_written_where_it_drops_a_loop_moved_by_a_jump() -> None:
    song = _song((0, 0, 'B01', 'E62'))
    assert _commands(song, 0) == [(0, 'B', 0x01), (1, 'S', 0xB2)]     # the E62 loop plays from channel 1
    cells = _cells(song, 0)
    with pytest.raises(ValueError, match=r"EE2 on any free channel would stop .*channel 0 holds B01 and E62"):
        song.set_pattern_delay(0, 0, 0, 2, if_occupied='free_channel')    # any Exx on the row drops the loop
    assert _cells(song, 0) == cells and _commands(song, 0) == [(0, 'B', 0x01), (1, 'S', 0xB2)]


@pytest.mark.parametrize('first', ['F03', 'B01'])
def test_a_loop_is_not_written_where_it_drops_a_moved_delay(first) -> None:
    song = _song((0, 0, first, 'EE2'))                # the speed or jump plays, the delay moves to channel 1
    before = _commands(song, 0)
    assert before[1:] == [(1, 'S', 0xE2)]
    with pytest.raises(ValueError, match="E62 on any free channel would stop"):
        song.set_pattern_loop(0, 0, 0, 2, if_occupied='free_channel')
    assert _commands(song, 0) == before


def test_a_moved_loop_keeps_its_channel() -> None:
    # The loop starts on channel 1 (E60, row 2); the E62 channel 0 loses plays on channel 1 too. A tempo
    # written there would push the loop to channel 2, which loops from row 0 instead.
    song = _song((1, 2, 'E60', ''), (0, 6, 'F03', 'E62'))
    before = _commands(song, 6)
    assert before == [(0, 'A', 3), (1, 'S', 0xB2)]
    assert song.set_tempo(0, 0, 6, 0x80, if_occupied='free_channel') == 2
    assert _commands(song, 6) == [(0, 'A', 3), (1, 'S', 0xB2), (2, 'T', 0x80)]


def test_a_moved_jump_may_move_on() -> None:
    song = _song((0, 0, 'D00', 'B01'))                # the break plays, the jump moves to channel 1
    assert _commands(song, 0) == [(0, 'C', 0), (1, 'B', 1)]
    assert song.set_speed(0, 0, 0, 4, if_occupied='free_channel') == 1
    assert _commands(song, 0) == [(0, 'C', 0), (1, 'A', 4), (2, 'B', 1)]   # it still plays, from channel 2


def test_a_command_may_replace_a_moved_one_of_its_kind() -> None:
    song = _song((0, 0, 'F03', 'EE5'), (1, 0, '401', ''))
    assert _commands(song, 0) == [(0, 'A', 3), (2, 'S', 0xE5)]
    assert song.set_pattern_delay(0, 1, 0, 2, if_occupied='free_channel') == 2
    assert _commands(song, 0) == [(0, 'A', 3), (2, 'S', 0xE2)]


def test_rows_without_moved_commands_take_the_nearest_free_channel() -> None:
    song = _song((0, 0, 'F03', ''), (1, 0, '401', ''))
    assert song.set_tempo(0, 0, 0, 0x80, if_occupied='free_channel') == 2
    song = _song((2, 0, '401', ''))
    song.set_note(0, 3, 0, 0, '', '402', '')
    assert song.set_tempo(0, 2, 0, 0x80, if_occupied='free_channel') == 1
