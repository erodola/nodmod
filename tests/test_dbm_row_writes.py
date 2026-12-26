"""DBM effect helpers keep what the rest of the row plays (#251).

A global command a DBM cell loses moves to the first channel of its row whose effect is free, unless the row
has that command (any ``Exx`` for an ``Exx``), and only the rightmost ``EEx`` of a row counts. A write into the
free cell receiving a moved command, or into a cell whose own lost command would move, must not stop a command
of the row nor move a loop to another channel (which loops from that channel's loop start); the helpers refuse,
or with ``if_occupied='free_channel'`` pick a channel where everything still plays. Durations of these rows were
checked against openmpt123.
"""
from __future__ import annotations

import pytest

from nodmod import DBMSong


def _song(*cells: tuple[int, int, str, str]) -> DBMSong:
    song = DBMSong()
    for channel, row, effect, effect2 in cells:
        song.set_note(0, channel, row, 0, '', effect, effect2)
    return song


def _commands(song: DBMSong, row: int = 0) -> list[tuple[int, str, int]]:
    pat = song.patterns[song.pattern_seq[0]]
    return sorted(song._timing_setup().commands(pat, row))


def _cells(song: DBMSong, row: int = 0) -> list[tuple[str, str]]:
    return [(song.get_note_raw(0, row, ch).effect, song.get_note_raw(0, row, ch).effect2)
            for ch in range(song.n_channels)]


MOVED_LOOP = [(0, 'S', 0xB2), (2, 'B', 0x01)]     # channel 2 plays B01; the E62 it loses plays on channel 0


@pytest.mark.parametrize('policy', ['replace', 'raise', 'second_column'])
@pytest.mark.parametrize('call, args', [('set_pattern_delay', (2,)), ('set_speed', (3,)), ('set_tempo', (0x80,)),
                                        ('set_pattern_break', (5,)), ('set_volume_slide', (2,)),
                                        ('set_fine_portamento', (2,))])
def test_a_write_into_the_cell_a_moved_loop_plays_from_is_refused(call, args, policy) -> None:
    song = _song((2, 0, 'B01', 'E62'))
    assert _commands(song) == MOVED_LOOP
    cells = _cells(song)
    with pytest.raises(ValueError, match="would stop or move the row's loop E62 on channel 0"):
        getattr(song, call)(0, 0, 0, *args, if_occupied=policy)
    assert _cells(song) == cells and _commands(song) == MOVED_LOOP


def test_free_channel_writes_beside_a_moved_loop() -> None:
    song = _song((2, 0, 'B01', 'E62'))
    assert song.set_speed(0, 0, 0, 3, if_occupied='free_channel') == 1
    assert _commands(song) == [(0, 'S', 0xB2), (1, 'A', 3), (2, 'B', 1)]
    with pytest.raises(ValueError, match="EE2 on any free channel would stop or move"):
        song.set_pattern_delay(0, 0, 0, 2, if_occupied='free_channel')   # any Exx on the row drops the loop
    with pytest.raises(ValueError, match="would stop or move the row's loop E62 on channel 0"):
        song.set_volume_slide(0, 0, 0, 2, if_occupied='free_channel')    # acts on its own channel: no other


def test_a_loop_may_replace_a_moved_loop() -> None:
    song = _song((2, 0, 'B01', 'E62'))
    assert song.set_pattern_loop(0, 0, 0, 3) == 0
    assert _commands(song) == [(0, 'S', 0xB3), (2, 'B', 1)]


def test_a_command_moving_within_its_cell_keeps_the_loop_channel() -> None:
    song = _song((0, 0, '', 'E62'))
    assert _commands(song) == [(0, 'S', 0xB2)]
    with pytest.raises(ValueError, match="D05 would stop or move the row's loop E62 on channel 0"):
        song.set_pattern_break(0, 0, 0, 5)              # the break would play, and the loop move to channel 1
    assert _commands(song) == [(0, 'S', 0xB2)]
    assert song.set_pattern_break(0, 0, 0, 5, if_occupied='free_channel') == 1
    assert _commands(song) == [(0, 'S', 0xB2), (1, 'C', 5)]


def test_a_loop_written_into_the_second_column_plays_on_its_channel() -> None:
    song = _song((0, 0, 'B01', ''))
    with pytest.raises(ValueError, match="E62 would not play on channel 0"):
        song.set_pattern_loop(0, 0, 0, 2, if_occupied='second_column')   # the jump plays, the loop moves
    assert _cells(song)[0] == ('B01', '')


def test_free_channel_puts_a_row_delay_right_of_the_others() -> None:
    song = _song((0, 0, 'A01', ''), (2, 0, 'EE1', ''))
    assert song.set_pattern_delay(0, 0, 0, 3, if_occupied='free_channel') == 3   # channel 1: EE1 would win
    assert _commands(song) == [(3, 'S', 0xE3)]
    song = _song((0, 0, 'A01', ''), (3, 0, 'EE1', ''))
    with pytest.raises(ValueError, match="EE3 on any free channel"):
        song.set_pattern_delay(0, 0, 0, 3, if_occupied='free_channel')
    song = _song((3, 0, 'EE1', ''))
    with pytest.raises(ValueError, match="EE3 would not play"):
        song.set_pattern_delay(0, 0, 0, 3)
    assert song.set_pattern_delay(0, 3, 0, 3) == 3   # it replaces the one that counts
    assert _commands(song) == [(3, 'S', 0xE3)]


def test_rows_without_moved_commands_are_written_as_before() -> None:
    song = _song((1, 0, 'E60', ''), (2, 0, 'F80', ''))
    assert song.set_speed(0, 0, 0, 3) == 0
    assert song.set_pattern_delay(0, 3, 0, 2) == 3
    assert _commands(song) == [(0, 'A', 3), (1, 'S', 0xB0), (2, 'T', 0x80), (3, 'S', 0xE2)]


@pytest.mark.parametrize('effects', [('E62', 'B01'), ('B01', 'E62')])
def test_free_channel_preserves_a_loop_already_playing_on_the_destination(effects) -> None:
    song = _song((0, 0, *effects))
    before = _commands(song)
    assert before == [(0, 'B', 1), (1, 'S', 0xB2)]
    assert song.set_pattern_loop(0, 0, 0, 2, if_occupied='free_channel') == 1
    assert _cells(song)[:2] == [effects, ('E62', '')]
    assert _commands(song) == before


def test_a_loop_already_in_the_cell_counts_only_where_it_plays() -> None:
    song = _song((0, 0, 'B01', 'E62'))                # the jump plays; the E62 it loses plays from channel 1
    assert _commands(song) == [(0, 'B', 1), (1, 'S', 0xB2)]
    with pytest.raises(ValueError, match="E62 would not play on channel 0"):
        song.set_pattern_loop(0, 0, 0, 2)
    for policy in ('raise', 'second_column'):
        with pytest.raises(ValueError, match="already holds B01"):
            song.set_pattern_loop(0, 0, 0, 2, if_occupied=policy)


@pytest.mark.parametrize('policy', ['replace', 'raise', 'second_column', 'free_channel'])
def test_a_row_delay_already_in_the_cell_that_does_not_count_is_not_taken_as_written(policy) -> None:
    song = _song((0, 0, '', 'EE2'), (3, 0, 'EE1', ''))    # the rightmost row delay counts
    with pytest.raises(ValueError, match="EE2 (would not play|on any free channel)"):
        song.set_pattern_delay(0, 0, 0, 2, if_occupied=policy)
    assert _commands(song) == [(3, 'S', 0xE1)]


def test_a_command_already_playing_in_the_cell_is_still_taken_as_written() -> None:
    song = _song((0, 0, '', 'E62'))
    assert song.set_pattern_loop(0, 0, 0, 2, if_occupied='raise') == 0
    assert _cells(song)[0] == ('', 'E62')
