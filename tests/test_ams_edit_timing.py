"""AMS edits that keep what a cell plays (#242).

Durations were checked against openmpt123: a cell plays one command, so in
``('0E62', '0110')`` the portamento drops the loop (7.68 s, not 7.92 s), and
``('0E31', '3FEE')`` plays a row delay.
"""
from __future__ import annotations

import pytest

from nodmod import AMSSong

from .test_ams import ROW, _load, _v2


def _effects(song: AMSSong, row: int, channel: int = 0, sequence_idx: int = 0) -> tuple[str, ...]:
    cell = song.get_note_raw(sequence_idx, row, channel)
    return (cell.effect, cell.effect2, cell.effect3, cell.effect4)


# clear_channel_notes ------------------------------------------------------------------------------

def test_clear_channel_notes_does_not_start_a_global_effect_a_channel_effect_dropped() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0E62', effect2='0110')    # the portamento outranks the loop
    song.set_note(0, 0, 4, 1, 'C-4')
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.clear_channel_notes(0)
    assert _effects(song, 0) == ('', '', '', '')
    assert song.get_song_duration() == pytest.approx(64 * ROW)


@pytest.mark.parametrize('cell', [
    ('0E62', '0E31', '', ''),          # an extended command of the same rank comes later and wins
    ('0F03', '0D00', '0E62', ''),      # a break outranks the speed; the loop after them is dropped
    ('0E62', '0110', '2D01', ''),      # the 2D changes the portamento's parameter
    ('0F40', '0F03', '0110', ''),      # the speed holds the slot: both global effects stay
])
def test_clear_channel_notes_keeps_each_cells_timing(cell) -> None:
    song = AMSSong()
    song.set_n_channels(2)
    song.set_note(0, 0, 0, 1, 'C-4', cell[0], cell[1], effect3=cell[2], effect4=cell[3])
    song.set_note(0, 1, 6, 1, 'C-4', '0E60')
    song.set_note(0, 1, 7, 1, 'C-4', '0E61')
    before = song.get_song_duration()
    rows = [(row.sequence_idx, row.row, row.speed, row.tempo) for row in song.iter_playback_rows()]
    song.clear_channel_notes(0)
    assert song.get_song_duration() == pytest.approx(before)
    assert [(row.sequence_idx, row.row, row.speed, row.tempo) for row in song.iter_playback_rows()] == rows
    if cell[:2] == ('0F40', '0F03'):
        assert _effects(song, 0) == ('0F40', '0F03', '', '')


def test_clear_channel_notes_keeps_a_channel_effect_made_a_timing_command() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0E31', effect2='0401', effect3='3FEE')   # a row delay of 14
    before = song.get_song_duration()
    assert before == pytest.approx(64 * ROW + 14 * ROW)
    song.clear_channel_notes(0)
    assert _effects(song, 0) == ('0E31', '', '3FEE', '')
    assert song.get_song_duration() == pytest.approx(before)


def test_clear_channel_notes_drops_a_dropped_global_effect_on_a_loaded_cell(tmp_path) -> None:
    data = _v2([(64, {(0, 0): (None, 0, [(0x0E, 0x62), (0x01, 0x10)]), (4, 0): (50, 1, [])})], [0])
    song = _load(tmp_path, data)
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.clear_channel_notes(0)
    assert _effects(song, 0) == ('', '', '', '')
    assert song.get_song_duration() == pytest.approx(64 * ROW)


# set_note -------------------------------------------------------------------------------------

def test_set_note_keeps_the_modifier_of_a_kept_global_effect() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F60', effect2='2D80')
    assert AMSSong.get_bpm(song.get_note_raw(0, 0, 0)) == 128
    before = song.get_song_duration()
    song.set_note(0, 0, 0, 1, 'C-4', effect='', effect2='')
    assert _effects(song, 0) == ('0F60', '2D80', '', '')
    assert AMSSong.get_bpm(song.get_note_raw(0, 0, 0)) == 128
    assert song.get_song_duration() == pytest.approx(before)


def test_set_note_modifiers_across_empty_and_dropped_columns() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F60', effect2='0110', effect3='2D80')   # the porta is dropped
    song.set_note(0, 0, 0, 1, 'C-4', effect='', effect2='', effect3='')
    assert _effects(song, 0) == ('0F60', '', '2D80', '')
    song.set_note(0, 0, 1, 1, 'C-4', effect='0F60', effect2='', effect3='', effect4='2E80')
    song.set_note(0, 0, 1, 1, 'C-4', effect4='')                         # the tempo is left as it is
    assert _effects(song, 1) == ('0F60', '', '', '2E80')


def test_set_note_clears_a_modifier_of_a_channel_effect_or_a_new_effect() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0110', effect2='2D80')
    song.set_note(0, 0, 0, 1, 'C-4', effect2='')                         # changes the portamento: cleared
    assert _effects(song, 0) == ('0110', '', '', '')
    song.set_note(0, 0, 1, 1, 'C-4', effect='0F60', effect2='2D80')
    song.set_note(0, 0, 1, 1, 'C-4', effect='0F70', effect2='')          # a new tempo: its own value plays
    assert _effects(song, 1) == ('0F70', '', '', '')
    assert AMSSong.get_bpm(song.get_note_raw(0, 1, 0)) == 0x70
    song.set_note(0, 0, 2, 1, 'C-4', effect='0F60', effect2='0110', effect3='2D80')
    song.set_note(0, 0, 2, 1, 'C-4', effect3='2D90')                     # a modifier given is written
    assert _effects(song, 2) == ('0F60', '0110', '2D90', '')


# scale_tempo on an Extreme's Tracker song ---------------------------------------------------------

def test_v1_scale_tempo_skips_a_missing_first_pattern(tmp_path) -> None:
    # A Velvet Studio file that ends before pattern 2, which the first order names: playback skips it. Saved
    # as Extreme's Tracker 1.x, scale_tempo writes the starting tempo into the first pattern played.
    full = _v2([(64, {}), (64, {}), (64, {})], [2, 1])
    song = _load(tmp_path, full[:-(4 + 3 + 64)])
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.version = 0x130
    song.scale_tempo(2.0)
    assert _effects(song, 0, sequence_idx=1) == ('0FFA', '', '', '')
    assert all(not any(_effects(song, row, ch, sequence_idx=0)) for row in range(64) for ch in range(4))
    assert song.get_effective_row_count(0) == 0                         # still not played
    assert song.get_song_duration() == pytest.approx(64 * ROW / 2)
