"""OpenMPT modules (#143): load, edit, save and time them as OpenMPT plays them.

Durations were checked against ``openmpt123 --info``.
"""
from __future__ import annotations

import pytest

from nodmod import MPTMSequence, MPTMSong, detect_format, load_song, probe_file
from nodmod.mptmsong import ORDER_END_MPTM, ORDER_SKIP_MPTM, SWING_UNITY


def _roundtrip(song: MPTMSong, tmp_path, name: str = 'song.mptm') -> MPTMSong:
    path = tmp_path / name
    song.save(str(path))
    again = load_song(str(path))
    assert type(again) is MPTMSong
    assert song.diff(again) == []
    again.save(str(tmp_path / ('again-' + name)))
    assert (tmp_path / ('again-' + name)).read_bytes() == path.read_bytes()   # saving nodmod output again: same bytes
    return again


def test_a_new_song_saves_and_is_detected(tmp_path) -> None:
    song = MPTMSong()
    song.set_note(0, 0, 0, 1, 'C-5')
    path = tmp_path / 'new.mptm'
    song.save(str(path))
    assert detect_format(str(path)) == 'mptm'
    result = probe_file(str(path))
    assert result.supported and result.detected_format == 'mptm' and result.loader == 'MPTMSong'
    _roundtrip(song, tmp_path)


def test_limits(tmp_path) -> None:
    song = MPTMSong()
    song.n_channels = 127
    song.resize_pattern(0, 1024)
    song.set_note(0, 126, 1023, 1, 'C-5')
    for _ in range(299):
        song.add_pattern(16)
    song.set_sequence(list(range(300)) * 2)            # 600 orders, patterns past 255
    song.set_default_tempo(1000)
    again = _roundtrip(song, tmp_path)
    assert again.n_channels == 127 and again.patterns[0].n_rows == 1024
    assert again.get_note_raw(0, 1023, 126).period == 'C-5'
    assert len(again.pattern_seq) == 600 and again.initial_tempo == 1000
    with pytest.raises(ValueError):
        song.n_channels = 128
    with pytest.raises(ValueError):
        song.add_pattern(1025)
    for bad in (31, 1001):
        with pytest.raises(ValueError):
            song.set_default_tempo(bad)


def test_fractional_tempo(tmp_path) -> None:
    song = MPTMSong()
    song.set_default_tempo(125.5)
    assert _roundtrip(song, tmp_path).initial_tempo == 125.5


@pytest.mark.parametrize('mode, seconds', [('classic', 7.68), ('alternative', 3.072), ('modern', 8.0)])
def test_tempo_modes(tmp_path, mode, seconds) -> None:
    """64 rows at speed 3, tempo 120 (modern: 4 rows per beat, whatever the speed); 125 / 6 otherwise."""
    song = MPTMSong()
    song.set_tempo_mode(mode)
    if mode == 'modern':
        song.set_default_tempo(120)
        song.set_default_speed(3)
    assert abs(song.get_song_duration() - seconds) < 1e-9
    again = _roundtrip(song, tmp_path)
    assert again.tempo_mode == mode and abs(again.get_song_duration() - seconds) < 1e-9
    with pytest.raises(ValueError):
        song.set_tempo_mode('fast')


def test_swing_and_time_signature(tmp_path) -> None:
    song = MPTMSong()
    song.set_tempo_mode('modern')
    song.set_default_tempo(120)
    song.set_time_signature(2, 8)
    song.set_tempo_swing([3 * SWING_UNITY // 4, 5 * SWING_UNITY // 4])
    rows = list(song.iter_playback_rows())
    assert [round(r.end_sec - r.start_sec, 6) for r in rows[:3]] == [0.1875, 0.3125, 0.1875]
    assert abs(song.get_song_duration() - 16.0) < 1e-9
    song.set_tempo_swing([SWING_UNITY, 3 * SWING_UNITY])          # normalized to average 1, as OpenMPT does
    assert song.tempo_swing == [SWING_UNITY // 2, 3 * SWING_UNITY // 2]
    with pytest.raises(ValueError, match='time signature first'):
        song.set_pattern_tempo_swing(0, [SWING_UNITY])
    song.set_pattern_time_signature(0, 3)
    song.set_pattern_tempo_swing(0, [SWING_UNITY] * 3)
    again = _roundtrip(song, tmp_path)
    assert again.get_pattern_time_signature(0) == (3, 12) and again.get_pattern_tempo_swing(0) == [SWING_UNITY] * 3
    assert (again.rows_per_beat, again.rows_per_measure) == (2, 8)
    with pytest.raises(ValueError):
        song.set_time_signature(4, 2)


def test_parameter_extension() -> None:
    """``#xx`` in the next row extends a Txx: T01 #F4 is tempo 500."""
    song = MPTMSong()
    song.set_effect(0, 0, 0, 'T01')
    song.set_effect(0, 0, 1, '#F4')
    assert abs(song.get_song_duration() - 1.92) < 1e-9


def test_sequences(tmp_path) -> None:
    song = MPTMSong()
    song.add_pattern()
    assert len(song.sequences) == 1 and song.current_sequence == 0
    assert song.add_sequence('B', copy_of=0) == 1
    song.select_sequence(1)
    song.set_sequence([1, 1, 0])
    song.set_default_speed(3)
    assert song.sequences[0].pattern_seq == [0, 1] and song.sequences[0].initial_speed == 6
    assert abs(song.get_song_duration() - 3 * 64 * 0.06) < 1e-9
    song.set_sequence_name(0, 'A')
    song.add_sequence()
    again = _roundtrip(song, tmp_path)
    assert [s.name for s in again.sequences] == ['A', 'B', '']
    assert again.current_sequence == 1 and again.pattern_seq == [1, 1, 0] and again.initial_speed == 3
    again.select_sequence(0)
    assert again.pattern_seq == [0, 1] and again.initial_speed == 6
    song.remove_sequence(1)                                  # the selected one: the next takes its place
    assert song.current_sequence == 1 and [s.name for s in song.sequences] == ['A', '']
    song.remove_sequence(1)
    assert song.current_sequence == 0
    with pytest.raises(ValueError, match='last sequence'):
        song.remove_sequence(0)
    with pytest.raises(IndexError):
        song.select_sequence(5)
    assert isinstance(song.sequences[0], MPTMSequence)


def test_unused_patterns_are_counted_over_all_sequences() -> None:
    song = MPTMSong()
    song.add_pattern()
    song.add_pattern()
    song.set_sequence([2])
    song.add_sequence(copy_of=0)
    song.select_sequence(1)
    song.set_sequence([1])
    assert song.remove_unused_patterns() == {1: 0, 2: 1}
    assert song.pattern_seq == [0] and song.sequences[0].pattern_seq == [1]


def test_order_markers(tmp_path) -> None:
    song = MPTMSong()
    song.add_pattern()
    song.order_list_raw = [0, ORDER_SKIP_MPTM, 1, ORDER_END_MPTM, 0]
    song.pattern_seq = [0, 1]
    again = _roundtrip(song, tmp_path)
    assert again.order_list_raw[:4] == [0, ORDER_SKIP_MPTM, 1, ORDER_END_MPTM] and again.pattern_seq == [0, 1]


def test_cells(tmp_path) -> None:
    song = MPTMSong()
    song.set_note(0, 0, 0, 1, 'fade')
    song.set_note(0, 1, 0, 1, 'C-5', '\\20', 'o', 5)        # smooth MIDI macro; volume-column offset
    song.set_effect(0, 2, 0, ':21')                          # delay-cut
    song.set_effect(0, 3, 0, '+10')
    again = _roundtrip(song, tmp_path)
    assert again.get_note_raw(0, 0, 0).period == 'fade'
    cell = again.get_note_raw(0, 0, 1)
    assert (cell.effect, cell.vol_cmd, cell.vol_val) == ('\\20', 'o', 5)
    assert again.get_note_raw(0, 0, 2).effect == ':21' and again.get_note_raw(0, 0, 3).effect == '+10'


def test_parameter_control_notes_follow_their_channel(tmp_path) -> None:
    song = MPTMSong()
    song.patterns[0]._mptm_pc = {(3, 2): (0xFC, 1, 0, 5, 0, 0x40)}
    again = _roundtrip(song, tmp_path)
    assert again.patterns[0]._mptm_pc == {(3, 2): (0xFC, 1, 0, 5, 0, 0x40)}
    again.remove_channel(0)
    assert again.patterns[0]._mptm_pc == {(3, 1): (0xFC, 1, 0, 5, 0, 0x40)}


def test_song_properties_are_found_in_a_song_without_data(tmp_path) -> None:
    """With no samples and only empty 64-row patterns, the first pattern is stored so readers find the
    song properties (OpenMPT looks for them after the last sample or pattern data)."""
    song = MPTMSong()
    song.set_tempo_mode('alternative')
    song.set_default_tempo(500)
    again = _roundtrip(song, tmp_path)
    assert again.tempo_mode == 'alternative' and again.initial_tempo == 500
