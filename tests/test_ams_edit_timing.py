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

@pytest.mark.parametrize('version', [0x102, 0x130])
def test_v1_scale_tempo_skips_a_missing_first_pattern(tmp_path, version) -> None:
    # A Velvet Studio file that ends before pattern 2, which the first order names: playback skips it. Saved
    # as Extreme's Tracker 1.x, scale_tempo writes the starting tempo into the first pattern played (#242, #256).
    full = _v2([(64, {}), (64, {}), (64, {})], [2, 1])
    song = _load(tmp_path, full[:-(4 + 3 + 64)])
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.version = version
    song.scale_tempo(2.0)
    assert _effects(song, 0, sequence_idx=1) == ('0FFA', '', '', '')
    assert all(not any(_effects(song, row, ch, sequence_idx=0)) for row in range(64) for ch in range(4))
    assert song.get_effective_row_count(0) == 0                         # still not played
    assert song.get_song_duration() == pytest.approx(64 * ROW / 2)


# scale_tempo on a cell with 2D-3F commands (#256) ------------------------------------------------

def test_scale_tempo_scales_a_tempo_set_after_a_modifier() -> None:
    # 0110 takes the effect slot and 2D05 changes its parameter; 0F80 then takes the slot (a tempo outranks a
    # portamento) with its own parameter: the cell plays tempo 0x80, which 0F80 sets, not 2D05.
    for factor, expected in [(1.0, '0F80'), (1.5, '0FC0'), (0.5, '0F40')]:
        song = AMSSong()
        song.set_note(0, 0, 0, 1, 'C-4', effect='0110', effect2='2D05', effect3='0F80')
        before = song.get_song_duration()
        song.scale_tempo(factor)
        assert _effects(song, 0) == ('0110', '2D05', expected, '')
        assert song.get_song_duration() == pytest.approx(before / factor, rel=0.01)
    song = AMSSong()                                     # a 2D-3F after it gives the tempo: that one is scaled
    song.set_note(0, 0, 0, 1, 'C-4', effect='0110', effect2='2D05', effect3='0F80', effect4='2D60')
    song.scale_tempo(1.5)
    assert _effects(song, 0) == ('0110', '2D05', '0F80', '2D90')
    song = AMSSong()                                     # a portamento after the tempo is dropped: 2D80 sets it
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F60', effect2='0110', effect3='2D80')
    song.scale_tempo(1.5)
    assert _effects(song, 0) == ('0F60', '0110', '2DC0', '')


def test_scale_tempo_of_random_cells_with_modifiers_scales_what_plays() -> None:
    import random

    from nodmod.amssong import _played_effect
    rng = random.Random(256)
    codes = [0x01, 0x0A, 0x0F, 0x0F, 0x2D, 0x2D, 0x30, 0x3F]
    for _ in range(400):
        texts = ['' if rng.random() < 0.2 else f"{rng.choice(codes):02X}{rng.randrange(0x20, 0x80):02X}"
                 for _ in range(4)]
        texts[rng.randrange(4)] = f"2D{rng.randrange(0x20, 0x80):02X}"
        song = AMSSong()
        song.set_note(0, 0, 0, 0, '', texts[0], texts[1], effect3=texts[2], effect4=texts[3])
        cell = song.get_note_raw(0, 0, 0)
        stored = [cell.effect, cell.effect2, cell.effect3, cell.effect4]
        commands = [(int(text[:2], 16), int(text[2:], 16)) for text in stored if text]
        kind, param = _played_effect(commands)
        song.scale_tempo(1.0)
        assert _effects(song, 0) == tuple(stored), texts
        song.scale_tempo(1.5)
        after = list(_effects(song, 0))
        assert sum(a != b for a, b in zip(after, stored)) <= 1, texts
        played = _played_effect([(int(text[:2], 16), int(text[2:], 16)) for text in after if text])
        assert played == ((kind, param) if kind != 'tempo' else ('tempo', (param * 3 + 1) // 2)), texts


# set_note that keeps or clears columns (#252) ---------------------------------------------------

def _looping(*effects: str) -> AMSSong:
    """Row 0 of channel 0 holds ``effects``, row 4 a note: an ``0E62`` loop that plays adds 2 rows."""
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effects[0], effects[1], effect3=effects[2] if len(effects) > 2 else None)
    song.set_note(0, 0, 4, 1, 'C-4')
    return song


@pytest.mark.parametrize('effect, effect2, expected', [
    ('', '', ('', '', '', '')),               # the loop would play once the portamento goes: it goes too
    (None, '', ('', '', '', '')),             # kept as it is, it would play too
    (None, '0E00', ('', '0E00', '', '')),     # an effect written that does not outrank it
    ('', None, ('0E62', '0110', '', '')),     # what the cell plays does not change
])
def test_set_note_does_not_start_a_loop_the_cell_did_not_play(effect, effect2, expected) -> None:
    song = _looping('0E62', '0110')                       # the portamento outranks the loop: not played
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.set_note(0, 0, 0, 1, 'C-4', effect, effect2)
    assert _effects(song, 0) == expected
    assert song.get_song_duration() == pytest.approx(64 * ROW)     # openmpt123: 7.68 s (7.92 s with the loop)


def test_set_note_keeps_a_channel_effect_made_a_row_delay() -> None:
    song = _looping('0E31', '3FEE')                       # a row delay of 14 rows
    assert song.get_song_duration() == pytest.approx(78 * ROW)
    song.set_note(0, 0, 0, 1, 'C-4', '', '')
    assert _effects(song, 0) == ('0E31', '3FEE', '', '')
    assert song.get_song_duration() == pytest.approx(78 * ROW)     # openmpt123: 9.36 s


def test_set_note_written_effects_still_change_what_plays() -> None:
    song = _looping('', '0E62')
    assert song.get_song_duration() == pytest.approx(66 * ROW)
    song.set_note(0, 0, 0, 1, 'C-4', '0110')              # the portamento written drops the loop
    assert _effects(song, 0) == ('0110', '0E62', '', '')
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.set_note(0, 0, 0, 1, 'C-4', '0E61')              # the loop written plays; 0E62, of the same rank after
    assert _effects(song, 0) == ('0E61', '', '', '')      # it, would win and start playing: dropped
    assert song.get_song_duration() == pytest.approx(65 * ROW)
    song = _looping('0F06', '2D03')                       # the 2D makes it speed 3
    song.set_note(0, 0, 0, 1, 'C-4', None, '0110')        # overwritten: the speed plays its own value
    assert _effects(song, 0) == ('0F06', '0110', '', '')
    assert song.get_song_duration() == pytest.approx(64 * ROW)


def _random_effect(rng) -> str:
    if rng.random() < 0.3:
        return ''
    code = rng.choice([0x00, 0x01, 0x03, 0x04, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x1D, 0x1E, 0x2C, 0x2D,
                       0x30, 0x3F])
    param = rng.choice([0x00, 0x31, 0x60, 0x62, 0xE2, 0xA3, 0x80, 0x9F]) if code == 0x0E else rng.randrange(256)
    text = f"{code:02X}{param:02X}"
    return '' if text == '0000' else text


def test_random_cells_keep_their_timing_when_columns_are_kept_or_cleared() -> None:
    import random
    rng = random.Random(252)
    for _ in range(1500):
        texts = [_random_effect(rng) for _ in range(4)]
        song = AMSSong()
        song.set_note(0, 0, 0, 0, '', texts[0], texts[1], effect3=texts[2], effect4=texts[3])
        before = list(song._timing_setup().commands(song.patterns[0], 0))
        given = [rng.choice([None, '']) for _ in range(4)]
        song.set_note(0, 0, 0, 0, '', given[0], given[1], effect3=given[2], effect4=given[3])
        assert list(song._timing_setup().commands(song.patterns[0], 0)) == before, (texts, given)
