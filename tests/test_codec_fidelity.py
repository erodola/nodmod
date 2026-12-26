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


@pytest.mark.parametrize('width, code', [(1, 'b'), (2, 'h')])
@pytest.mark.parametrize('offset', ['', '901'])
def test_stereo_xm_preserves_legacy_note_ends(width, code, offset):
    song = n.XMSong()
    song.load_sample_from_raw(song.new_instrument(), bytes(2 * 8363 * width), width)
    song.set_note(0, 0, 0, 1, 'C-5', effect=offset)
    # Before stereo support the note clock saw both planes as one sequence of values.
    expected = list(song.iter_note_events())
    assert expected[0].end_seconds == pytest.approx(2 - (256 / 8363 if offset else 0))
    duration = song.get_song_duration()
    plane = array(code, [0]) * 8363
    song.set_sample_pcm(1, 1, plane, right=plane)
    for candidate in (song, n.load_song_from_bytes(song.to_bytes())):
        assert candidate.get_sample(1, 1).length == 8363
        assert candidate.get_sample_duration(1, 1) == pytest.approx(1)
        assert list(candidate.iter_note_events()) == expected
        assert candidate.get_song_duration() == duration


@pytest.mark.parametrize('width', [1, 2])
@pytest.mark.parametrize('start,length', [(0, 257), (1, 256), (256, 1)])
def test_stereo_unaligned_loop_preserves_event_at_offset(width, start, length):
    song = n.XMSong()
    song.load_sample_from_raw(song.new_instrument(), bytes(1024 * width), width)
    song.get_sample(1, 1).name = 'odd loop'
    song.set_sample_loop(1, 1, start, length)
    song.set_note(0, 0, 0, 1, 'C-5', effect='901')
    expected = list(song.iter_note_events())
    assert expected[0].end_reason == 'song_end'
    data = bytearray(song.to_bytes())
    data[data.index(b'odd loop') - 4] |= 0x20
    again = n.load_song_from_bytes(data)
    assert again.to_bytes() == data
    assert list(again.iter_note_events()) == expected
    again.set_sample_loop(1, 1, 0, 128)
    assert not list(again.iter_note_events())


@pytest.mark.parametrize('length', [256, 257])
def test_stereo_replacement_takes_the_source_loop_bytes(length):
    song = n.XMSong()
    song.load_sample_from_raw(song.new_instrument(), bytes(1024), 1)
    song.get_sample(1, 1).name = 'replacement'
    song.set_note(0, 0, 0, 1, 'C-5', effect='901')

    def loaded(size):
        song.set_sample_loop(1, 1, 0, size)
        data = bytearray(song.to_bytes())
        data[data.index(b'replacement') - 4] |= 0x20
        return n.load_song_from_bytes(data)

    target, source = loaded(513 - length), loaded(length)
    target.replace_sample(1, 1, source.get_sample(1, 1), keep_loop=False)
    assert target.to_bytes() == source.to_bytes()
    assert list(target.iter_note_events()) == list(source.iter_note_events())


def test_stereo_legacy_pickle():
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
