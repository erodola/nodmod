"""Synthetic regression cases for sample planes and packed command fields."""
from array import array
from io import BytesIO
import pickle
import wave

import pytest

import nodmod as n


@pytest.mark.parametrize('width, code', [(1, 'b'), (2, 'h')])
def test_stereo_channels_and_loop_units(width, code):
    song = n.XMSong()
    song.new_instrument('Test')
    song.add_sample(1, n.XMSample())
    left = array(code, [10, 11, 12, 13, 14, 15])
    right = array(code, [-10, -11, -12, -13, -14, -15])
    song.set_sample_pcm(1, 1, left, right=right)
    song.set_sample_loop(1, 1, 1, 4)
    smp = song.get_sample(1, 1)
    smp.name = 'stereo'
    data = song.to_bytes()
    start = data.index(b'stereo') - 18
    assert data[start + 14] == 0x21 + 16 * (width - 1)
    assert data[start:start + 12] == b''.join((i * width * 2).to_bytes(4, 'little') for i in [6, 1, 4])
    assert data[start + 40 + 6 * width:][:width] == (-10).to_bytes(width, 'little', signed=True)
    again = n.load_song_from_bytes(data)
    sample = again.get_sample(1, 1)
    assert (sample.n_channels, sample.length, sample.repeat_point, sample.repeat_len) == (2, 6, 1, 4)
    assert again.to_bytes() == data and '_pending' in vars(sample)
    assert again.get_sample_pcm(1, 1, right=True) == right
    assert again.get_sample_pcm(1, 1) == left
    assert again.to_bytes() == data
    unaligned = bytearray(data)
    unaligned[start + 4] += 1
    unaligned[start + 8] += 1
    assert n.load_song_from_bytes(unaligned).to_bytes() == unaligned
    buf = BytesIO()
    again.save_sample(1, 1, buf)
    with wave.open(BytesIO(buf.getvalue())) as wav:
        assert (wav.getnchannels(), wav.getnframes(), wav.getsampwidth()) == (2, 6, width)
    xi = BytesIO()
    again.save_instrument(1, xi)
    xi.seek(0)
    inst = again.load_instrument(xi)
    assert again.get_sample_pcm(inst, 1, right=True) == right
    with pytest.raises(ValueError, match='same length'):
        song.set_sample_pcm(1, 1, left, right=right[:2])
    assert song.to_bytes() == data
    song.set_sample_pcm(1, 1, left)
    assert smp.n_channels == 1 and smp.waveform_right is None
    with pytest.raises(ValueError, match='mono'):
        song.get_sample_pcm(1, 1, right=True)
    sample.waveform = array(code)
    with pytest.raises(ValueError, match='right channel'):
        again.to_bytes()


def test_stereo_timing_and_legacy_pickle():
    song = n.XMSong()
    song.load_sample_from_raw(song.new_instrument(), bytes(8363), 1)
    song.set_sample_pcm(1, 1, bytes(8363), right=bytes(8363))
    song.set_note(0, 0, 0, 1, 'C-5')
    again = n.load_song_from_bytes(song.to_bytes())
    assert next(again.iter_note_events()).end_seconds == pytest.approx(1)
    assert song.get_duration() == again.get_duration()
    old = n.XMSample()
    del old.is_stereo
    old._type_extra = 0x20
    old.waveform = array('b', [10, 12, 15, 16])
    recovered = pickle.loads(pickle.dumps(old))
    assert recovered.is_stereo and list(recovered.waveform_right) == [3, 4]


def test_parameter_without_s3m_command():
    song = n.S3MSong()
    song.set_effect(0, 0, 0, 'J37')
    song.set_effect(0, 0, 1, 'J00')
    data = song.to_bytes().replace(b'\x80\x0a\x37', b'\x80\x00\x37')
    loaded = n.load_song_from_bytes(data)
    assert loaded.get_note_raw(0, 0, 0).effect == '@37'
    assert loaded.to_bytes() == data
    song.set_effect(0, 0, 0, '@00')
    assert n.load_song_from_bytes(song.to_bytes()).to_bytes() == song.to_bytes()


@pytest.mark.parametrize('value', [0, 9])
def test_it_extended_volume_offset(value):
    song = n.ITSong()
    song.set_note(0, 0, 0, 1, 'C-5', vol_cmd='o', vol_val=value)
    data = song.to_bytes()
    loaded = n.load_song_from_bytes(data)
    note = loaded.get_note_raw(0, 0, 0)
    assert (note.vol_cmd, note.vol_val) == ('o', value)
    assert loaded.to_bytes() == data
