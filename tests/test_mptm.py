"""OpenMPT modules (#143): load, edit, save and time them as OpenMPT plays them.

Durations were checked against ``openmpt123 --info``.
"""
from __future__ import annotations

import pytest

from nodmod import ITInstrument, ITSample, MPTMSequence, MPTMSong, detect_format, load_song, probe_file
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


# Audit fixes (#177). Durations were checked against openmpt123.

def test_each_sequence_keeps_its_restart_position(tmp_path) -> None:
    song = MPTMSong()
    song.add_pattern()
    song.set_sequence([0, 1])
    song.add_sequence(copy_of=0)
    song.set_restart_position(1)
    assert song.get_restart_position() == 1 and song.view().restart_position == 1
    with pytest.raises(IndexError):
        song.set_restart_position(2)
    again = _roundtrip(song, tmp_path)
    assert [s.restart_position for s in again.sequences] == [1, 0]


def test_swing_is_fitted_to_the_rows_per_beat(tmp_path) -> None:
    """Missing factors are 1, extra ones dropped, and the rest normalized again, as OpenMPT loads them."""
    u = SWING_UNITY
    song = MPTMSong()
    song.set_tempo_mode('modern')
    song.set_default_tempo(120)
    song.set_tempo_swing([u // 2, 3 * u // 2])
    assert len(song.tempo_swing) == song.rows_per_beat == 4
    assert abs(song.get_song_duration() - 8.0) < 1e-9
    assert abs(_roundtrip(song, tmp_path).get_song_duration() - 8.0) < 1e-9
    song = MPTMSong()
    song.set_tempo_mode('modern')
    song.set_default_tempo(120)
    song.set_pattern_time_signature(0, 3, 12)
    song.set_pattern_tempo_swing(0, [u // 2, 3 * u // 2, u, u // 3, 2 * u, u])
    assert len(song.get_pattern_tempo_swing(0)) == 3
    assert abs(song.get_song_duration() - 10.5833) < 1e-4
    assert abs(_roundtrip(song, tmp_path).get_song_duration() - 10.5833) < 1e-4
    song.set_pattern_time_signature(0, None)                 # the pattern's swing goes with it
    assert song.get_pattern_tempo_swing(0) == []
    _roundtrip(song, tmp_path)


def test_scale_tempo_covers_extensions_and_every_sequence() -> None:
    song = MPTMSong()
    song.set_default_tempo(300)
    song.scale_tempo(1.1)
    assert song.initial_tempo == 330                          # above 255: MPTM's limit is 1000
    song = MPTMSong()
    song.set_effect(0, 0, 0, 'T01')
    song.set_effect(0, 0, 1, '#F4')                           # tempo 500
    song.scale_tempo(2.0)
    assert (song.get_note_raw(0, 0, 0).effect, song.get_note_raw(0, 1, 0).effect) == ('T03', '#E8')
    assert abs(song.get_song_duration() - 0.96) < 1e-9
    song.scale_tempo(0.25)                                    # 250: one command again
    assert (song.get_note_raw(0, 0, 0).effect, song.get_note_raw(0, 1, 0).effect) == ('TFA', '')
    song = MPTMSong()
    song.add_sequence(copy_of=0)
    song.select_sequence(1)
    song.set_default_tempo(200)
    song.scale_tempo(1.5)
    assert [s.initial_tempo for s in song.sequences] == [188, 300]


def test_openmpt_effects_have_names() -> None:
    song = MPTMSong()
    names = {fx: song.decode_effect(fx).name for fx in ('#F4', '\\20', ':21', '+10', '*10')}
    assert names == {'#F4': 'parameter_extension', '\\20': 'smooth_midi_macro', ':21': 'delay_cut',
                     '+10': 'channel_finetune', '*10': 'smooth_channel_finetune'}
    with pytest.raises(ValueError, match=r'A-Z, #'):
        song.set_effect(0, 0, 0, '!01')


def test_a_song_without_patterns_keeps_its_properties(tmp_path) -> None:
    """An empty pattern is stored to mark where the properties are (it loads back unused)."""
    song = MPTMSong()
    song.set_tempo_mode('modern')
    song.n_channels = 1
    song.add_sequence()
    song.remove_all_patterns(sequence_only=False)
    assert all(not s.order_list_raw for s in song.sequences)
    path = tmp_path / 'empty.mptm'
    song.save(str(path))
    assert detect_format(str(path)) == 'mptm'
    again = load_song(str(path))
    assert again.tempo_mode == 'modern' and len(again.patterns) == 1 and again.pattern_seq == []


def test_shrinking_the_channel_count_keeps_names_and_events_in_range(tmp_path) -> None:
    song = MPTMSong()
    song.n_channels = 127
    song.set_channel_name(100, 'lead100')
    song.patterns[0]._mptm_pc = {(3, 1): (0xFC, 1, 0, 5, 0, 0x40), (3, 100): (0xFC, 1, 0, 5, 0, 0x40)}
    song.n_channels = 64
    assert song.channel_names == [] and list(song.patterns[0]._mptm_pc) == [(3, 1)]
    assert _roundtrip(song, tmp_path).n_channels == 64


def test_pattern_edits_move_parameter_control_notes(tmp_path) -> None:
    event = (0xFC, 1, 0, 5, 0, 0x40)

    def song_with_events() -> MPTMSong:
        song = MPTMSong()
        song.patterns[0]._mptm_pc = {(3, 1): event, (10, 2): event}
        return song

    def events(song: MPTMSong) -> list:
        return sorted(getattr(song.patterns[0], '_mptm_pc', {}))

    song = song_with_events()
    song.shift_pattern(0, 2)
    assert events(song) == [(5, 1), (12, 2)]
    song = song_with_events()
    song.copy_row(0, 3, 0, 20)
    assert events(song) == [(3, 1), (10, 2), (20, 1)]
    song = song_with_events()
    song.copy_channel_data(0, 2, 0, 5)
    assert events(song) == [(3, 1), (10, 2), (10, 5)]
    song = song_with_events()
    song.resize_pattern(0, 8)
    assert events(song) == [(3, 1)]
    song = song_with_events()
    song.clear_note(0, 1, 3)
    song.clear_row(0, 10)
    assert events(song) == []
    song = song_with_events()
    song.clear_channel(2)
    assert events(song) == [(3, 1)]
    song.clear_pattern(0)
    assert events(song) == []
    for edit in ('shift', 'copy'):
        song = song_with_events()
        song.shift_pattern(0, 1) if edit == 'shift' else song.copy_row(0, 3, 0, 4)
        _roundtrip(song, tmp_path)


def test_out_of_range_sequence_tempo_and_speed_are_clamped() -> None:
    from nodmod import _ssb
    item = _ssb.Block(b'mptSeq')
    item.entries += [(b't', (10000 * 10000).to_bytes(4, 'little')), (b's', (300).to_bytes(2, 'little'))]
    block = _ssb.Block(b'mptSeqC')
    block.entries += [(b'n', b'\x01'), (b'c', b'\x00'), (b'\x00', _ssb.write(item))]
    song = MPTMSong()
    legacy = {'restart_position': 0, 'initial_tempo': 125, 'initial_speed': 6}
    song._read_sequences(_ssb.write(block), song.sequences, legacy)
    assert (song.sequences[0].initial_tempo, song.sequences[0].initial_speed) == (MPTMSong.MAX_TEMPO, 255)
    assert len(song.load_warnings) == 2


def test_probe_reads_the_order_count_and_tempo_past_the_it_header(tmp_path) -> None:
    song = MPTMSong()
    song.set_default_tempo(300)
    for _ in range(299):
        song.add_to_sequence(0)
    path = tmp_path / 'long.mptm'
    song.save(str(path))
    metadata = probe_file(str(path)).metadata
    assert (metadata['order_count'], metadata['initial_tempo']) == (300, 300)


def test_sample_and_instrument_limits_are_checked_on_the_edit() -> None:
    song = MPTMSong()
    song.samples = [ITSample() for _ in range(MPTMSong.MAX_SAMPLES)]
    with pytest.raises(ValueError, match='at most'):
        song.add_sample(ITSample())
    song.instruments = [ITInstrument() for _ in range(MPTMSong.MAX_INSTRUMENTS)]
    with pytest.raises(ValueError, match='at most'):
        song.add_instrument(ITInstrument())
    with pytest.raises(ValueError, match='MPTM pattern row count'):
        song.resize_pattern(0, 2000)


# Re-audit follow-ups (#181).

@pytest.mark.parametrize('rows', [1, 2])
def test_a_minimal_song_is_padded_so_its_block_starts_at_0x100(tmp_path, rows) -> None:
    import struct
    song = MPTMSong()
    song.n_channels = 1
    song.resize_pattern(0, rows)
    song.set_note(0, 0, 0, 0, 'C-5')
    again = _roundtrip(song, tmp_path)
    data = (tmp_path / 'song.mptm').read_bytes()
    assert struct.unpack_from('<I', data, len(data) - 4)[0] >= 0x100
    assert detect_format(str(tmp_path / 'song.mptm')) == 'mptm' and again.n_channels == 1


def test_a_selected_sequence_number_past_255_is_ignored(tmp_path, monkeypatch) -> None:
    from nodmod import _ssb
    import nodmod.mptmsong as mptmsong
    original = mptmsong.MPTMSong._mptm_block

    def selected_300(self, *args):
        top = original(self, *args)
        for i, (key, value) in enumerate(top.entries):
            if key == b'mptSeqC':
                block, _ = _ssb.read(value)
                block.entries = [(k, (300).to_bytes(2, 'little') if k == b'c' else v) for k, v in block.entries]
                top.entries[i] = (key, _ssb.write(block))
        return top

    song = MPTMSong()
    song.add_sequence()
    monkeypatch.setattr(mptmsong.MPTMSong, '_mptm_block', selected_300)
    song.save(str(tmp_path / 'c.mptm'))
    monkeypatch.undo()
    assert probe_file(str(tmp_path / 'c.mptm')).supported
    assert load_song(str(tmp_path / 'c.mptm')).current_sequence == 0


def test_an_empty_sequence_keeps_restart_position_0(tmp_path) -> None:
    song = MPTMSong()
    song.add_pattern()
    song.set_sequence([0, 1])
    song.set_restart_position(1)
    song.add_sequence('empty')
    again = _roundtrip(song, tmp_path)
    assert [s.restart_position for s in again.sequences] == [1, 0]


# Found by mypy (#185): a second _build_file hid the checks of the first, so these were saved changed
# (speed and tempo clamped) or failed with an unhelpful message.
@pytest.mark.parametrize('change, message', [
    (lambda song: setattr(song, 'tempo_mode', 'fast'), 'Invalid tempo mode'),
    (lambda song: setattr(song.sequences[0], 'initial_speed', 0), 'Invalid speed 0'),
    (lambda song: setattr(song.sequences[0], 'initial_speed', 300), 'Invalid speed 300'),
    (lambda song: setattr(song.sequences[0], 'initial_tempo', 20), 'Invalid tempo 20'),
    (lambda song: setattr(song.sequences[0], 'initial_tempo', MPTMSong.MAX_TEMPO + 1), 'Invalid tempo'),
    (lambda song: setattr(song, 'samples', [ITSample() for _ in range(MPTMSong.MAX_SAMPLES + 1)]), 'samples'),
    (lambda song: setattr(song, 'instruments', [ITInstrument() for _ in range(MPTMSong.MAX_INSTRUMENTS + 1)]),
     'instruments'),
])
def test_saving_refuses_what_the_file_cannot_store(change, message) -> None:
    song = MPTMSong()
    change(song)
    with pytest.raises(ValueError, match=message):
        song.to_bytes()


def test_sample_cue_points_follow_the_samples() -> None:
    """OpenMPT's sample cue points (``CUES`` entries) belong to their samples, whichever their number (#218)."""
    import struct
    import warnings

    from nodmod import load_song_from_bytes
    song = MPTMSong()
    song.load_sample_from_raw([0.1] * 200, 1)
    song.load_sample_from_raw([0.2] * 300, 2)
    song.set_note(0, 0, 0, 2, 'C-5')
    cues = struct.pack('<9I', *range(10, 100, 10))
    song.samples[1]._mptm_cues = cues                                # (as loading a file sets them)
    song = load_song_from_bytes(song.to_bytes())
    assert song.samples[1]._mptm_cues == cues and song.to_bytes() == load_song_from_bytes(song.to_bytes()).to_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        song.remove_unused_samples()
        back = load_song_from_bytes(song.to_bytes())
    assert len(back.samples) == 1 and back.samples[0]._mptm_cues == cues
    assert [value for code, value in back._stpm if code == b'CUES'] == [struct.pack('<H', 1) + cues]
