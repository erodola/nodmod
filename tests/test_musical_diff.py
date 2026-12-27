"""Played-order comparisons use the same test bank as the format contract."""
from array import array
from dataclasses import FrozenInstanceError

import pytest

import nodmod as n
from .test_format_contract import formats, populated


@formats
def test_pcm_across_formats(spec):
    song = populated(spec)
    other = song.copy()
    other._all_samples()[0].name = 'renamed'
    assert n.musical_diff(song, other) == []
    other._all_samples()[0].waveform[1] += 1
    change, = other.musical_diff(song, max_differences=1)
    assert isinstance(change, n.MusicalDifference)
    assert change.visit_idx == change.time_sec == change.time_seconds == 0
    assert change.kind == 'sample' and change.a != change.b
    with pytest.raises(FrozenInstanceError):
        change.a = 1


def tune(channel=0, slot=1):
    song = n.MODSong()
    song.set_sample_pcm(slot, array('b', [0, 40, -40, 0] * 16))
    song.set_note(0, channel, 4, slot, 'C-4')
    song.set_note(0, channel, 7, 0, 'D-4')
    return song


def test_played_order_ignores_layout():
    a, b = tune(), tune(slot=3)
    a.pattern_seq.append(0)
    b.add_pattern()
    b.patterns[1] = b.copy().patterns[0]
    b.pattern_seq = [1, 0]
    b.set_sample_pcm(2, array('b', [0, -4] * 16))
    for p in (0, 1):
        a.set_effect(p, channel=0, row=4, effect='F05')
        b.set_effect(p, channel=2, row=4, effect='F05')
    assert a.diff(b)
    assert a.musical_diff(b) == []
    b.samples[2].volume -= 1
    assert [d.visit_idx for d in a.musical_diff(b)] == [4, 7, 68, 71]


def test_change_locations_and_bound():
    a, b = tune(), tune()
    b.set_note(0, 0, 4, 1, 'E-4')
    b.set_effect(0, channel=1, row=6, effect='C10')
    b.set_effect(0, channel=2, row=9, effect='F03')
    changes = a.musical_diff(b)
    assert [d.visit_idx for d in changes[:3]] == [4, 6, 9]
    assert changes[0].time_seconds == pytest.approx(0.48)
    assert changes[0].a == 'C-4' and changes[0].b == 'E-4'
    assert a.musical_diff(b, max_differences=2) == changes[:2]


def test_channel_permutation_must_hold_across_rows_and_match_pan():
    a, b = tune(), tune(channel=3)
    assert a.musical_diff(b)
    assert not a.musical_diff(b, ignore_channel_order=True)
    assert a.musical_diff(tune(channel=1), ignore_channel_order=True)
    b.set_note(0, 3, 7, 0, '')
    b.set_note(0, 0, 7, 1, 'D-4')
    assert a.musical_diff(b, ignore_channel_order=True)[0].visit_idx == 7


def test_same_format_and_valid_options():
    with pytest.raises(TypeError):
        n.musical_diff(tune(), n.XMSong())
    for limit in (0, True, 1.5, -1):
        with pytest.raises(ValueError):
            tune().musical_diff(tune(), max_differences=limit)
    for tol in (float('nan'), float('inf'), -1, True):
        with pytest.raises(ValueError):
            tune().musical_diff(tune(), time_tol=tol)


def test_effective_global_state():
    a, b = n.ITSong(), n.ITSong()
    b.global_volume = 64
    for ch, effect in enumerate(('T7D', 'A06', 'V40')):
        a.set_effect(0, ch, 0, effect)
    assert a.musical_diff(b) == []
    b.set_effect(0, 3, 5, 'V10')
    assert a.musical_diff(b)[0].visit_idx == 5


def test_restart_is_part_of_playback():
    a = tune()
    a.add_pattern()
    b = a.copy()
    b.set_restart_position(1)
    assert a.musical_diff(b)[0].kind == 'loop'


def test_instrument_map_and_stereo():
    a, b = n.ITSong(), n.ITSong()
    for song, slot in ((a, 1), (b, 2)):
        for _ in range(slot):
            song.load_sample_from_raw(array('b', [0, 20, -20, 0] * 16).tobytes(), 1)
        song.new_instrument('Test', sample_idx=slot)
        song.set_note(0, 0, 2, 1, 'C-5')
    assert a.musical_diff(b) == []
    b.instruments[0].use_panning = True
    b.instruments[0].panning = 10
    assert a.musical_diff(b)[0].visit_idx == 2
    b.instruments[0].use_panning = False
    sample = b.samples[1]
    sample.is_stereo = True
    sample.waveform_right = sample.waveform[:]
    assert not a.musical_diff(b)
    sample.waveform_right[2] += 1
    diff = a.musical_diff(b, ignore_channel_order=True)[0]
    assert diff.a != diff.b and 'waveform_right' in diff.detail


def test_time_tolerance_and_early_exit(monkeypatch):
    from dataclasses import replace
    a, b = tune(), tune()
    rows = b.iter_playback_rows

    def shifted(**kwargs):
        for row in rows(**kwargs):
            yield replace(row, end_sec=row.end_sec + 0.00005)

    monkeypatch.setattr(b, 'iter_playback_rows', shifted)
    assert a.musical_diff(b) == []

    def one_row(**kwargs):
        yield next(shifted(**kwargs))
        pytest.fail('visited a second row')

    monkeypatch.setattr(b, 'iter_playback_rows', one_row)
    diff, = n.musical_diff(a, b, max_differences=1, time_tol=0)
    assert diff.kind == 'timing' and diff.detail == 'end_seconds'


def test_limit_accepts_numpy():
    np = pytest.importorskip('numpy')
    diff, = tune().musical_diff(tune(channel=1), max_differences=np.int64(1))
    assert diff.visit_idx == 4


def test_mapped_pitch_without_pcm():
    a = n.ITSong()
    a.new_instrument('External')
    a.instruments[0].midi_channel = 1
    a.set_note(0, 0, 1, 1, 'C-5')
    b = a.copy()
    b.instruments[0].keyboard[60] = (72, 0)
    change, = a.musical_diff(b)
    assert (change.visit_idx, change.a, change.b) == (1, 60, 72)


def test_envelope_numbers_and_played_values():
    a = n.MDLSong()
    a.load_sample_from_raw(a.new_instrument('Test'), bytes([0, 40] * 64), 1)
    a.set_note(0, 0, 2, 1, 'C-4')
    a.set_volume_envelope(1, [(0, 63)], number=1)
    b = a.copy()
    b.set_volume_envelope(1, [(0, 0)], number=1)
    assert a.musical_diff(b)[0].visit_idx == 2
    b.set_volume_envelope(1, [(0, 63)], number=2)
    assert a.musical_diff(b, ignore_channel_order=True) == []


def test_instrument_only_without_pitch_does_not_read_an_unused_sample():
    a = n.ITSong()
    for _ in range(2):
        a.load_sample_from_raw(bytes([0, 40] * 64), 1)
    a.new_instrument('Test', sample_idx=1)
    a.instruments[0].keyboard[60] = (60, 2)
    a.set_note(0, 0, 0, 1, '')
    a.set_note(0, 0, 3, 0, 'D-5')
    b = a.copy()
    b.samples[1].waveform[1] += 1
    assert a.musical_diff(b) == []
    b.samples[0].waveform[1] += 1
    assert a.musical_diff(b)[0].visit_idx == 3


def test_explicit_retrigger_resets_volume():
    a = tune()
    a.set_effect(0, 0, 4, 'C10')
    b = a.copy()
    b.set_note(0, 0, 7, 1, 'D-4')
    assert [event.volume for event in a.iter_note_events()] == [16, 16]
    assert [event.volume for event in b.iter_note_events()] == [16, 64]
    assert a.musical_diff(b)[0].visit_idx == 7


def test_stereo_loop_end_is_in_frames():
    a = n.XMSong()
    a.load_sample_from_raw(a.new_instrument('Test'), bytes([0, 40] * 64), 1)
    a.set_note(0, 0, 0, 1, 'C-4')
    sample = a.instruments[0].samples[0]
    sample.is_stereo = True
    sample.waveform_right = sample.waveform[:]
    sample.repeat_point, sample.repeat_len, sample.loop_type = 4, 12, 1
    b = a.copy()
    trimmed = b.instruments[0].samples[0]
    trimmed.waveform = trimmed.waveform[:16]
    trimmed.waveform_right = trimmed.waveform_right[:16]
    assert not a.musical_diff(b)


def test_okt_channel_split_and_sample_type():
    a = n.OKTSong()
    a.set_sample_pcm(1, array('b', [0, 40, -40, 0] * 16))
    a.set_note(0, 0, 4, 1, 'C-5')
    b = a.copy()
    b.set_sample_type(1, 0)
    assert a.musical_diff(b)[0].visit_idx == 4
    b = a.copy()
    b.set_channel_split(0, True)
    assert a.musical_diff(b)[0].visit_idx == 4


@pytest.mark.parametrize('name', ['midi_channel', 'midi_preset'])
def test_med_external_destination(name):
    a = n.MEDSong()
    a.samples[0].midi_channel = 1
    a.set_note(0, 0, 2, 1, 'C-5')
    b = a.copy()
    setattr(b.samples[0], name, 2)
    assert a.musical_diff(b)[0].visit_idx == 2


@pytest.mark.parametrize('cls', [n.ITSong, n.MPTMSong])
def test_implicit_volume_reset_on_keyboard_sample_change(cls):
    a = cls()
    for _ in range(2):
        a.load_sample_from_raw(bytes([0, 40] * 64), 1)
    a.new_instrument('Test', sample_idx=1)
    a.set_note(0, 0, 1, 1, 'C-5', vol_cmd='v', vol_val=16)
    a.set_note(0, 0, 2, 0, 'D-5')
    b = a.copy()
    b.instruments[0].keyboard[62] = (62, 2)
    assert [e.volume for e in a.iter_note_events()] == [16, 16]
    assert [e.volume for e in b.iter_note_events()] == [16, 64]
    assert a.musical_diff(b)[0].visit_idx == 2


def test_med_hybrid_pcm():
    a = n.MEDSong()
    a.samples[0].synth = n.MEDSynth(sample=bytes([0, 40] * 64))
    a.set_note(0, 0, 2, 1, 'C-5')
    b = a.copy()
    b.samples[0].synth.sample[1] += 1
    assert a.musical_diff(b, ignore_channel_order=True)[0].visit_idx == 2


@pytest.mark.parametrize('cls, speed, volume', [
    (n.IMFSong, '106', 'V30'), (n.MDLSong, 'F06', 'C30'), (n.AMSSong, '0F06', '2C30'),
])
def test_moving_a_suppressed_command_can_make_it_play(cls, speed, volume):
    a = cls()
    a.set_effect(0, 0, 1, speed)
    b = a.copy()
    a.set_effect2(0, 0, 1, volume)
    b.set_effect(0, 1, 1, volume)
    assert a.musical_diff(b)[0].visit_idx == 1


def test_disabled_channel_cannot_play_global_volume():
    a = n.S3MSong()
    a.set_channel_enabled(0, False)
    b = a.copy()
    a.set_global_volume(0, 0, 1, 0)
    b.set_global_volume(0, 1, 1, 0)
    assert a.musical_diff(b)[0].visit_idx == 1


def test_med_hybrid_loop():
    a = n.MEDSong()
    a.samples[0].synth = n.MEDSynth(sample=bytes([0, 40] * 64))
    a.set_note(0, 0, 2, 1, 'C-5')
    b = a.copy()
    b.samples[0].repeat_point, b.samples[0].repeat_len = 4, 32
    b.samples[0].validate_loop()
    assert n.load_song_from_bytes(a.to_bytes()).musical_diff(n.load_song_from_bytes(b.to_bytes()))[0].visit_idx == 2
