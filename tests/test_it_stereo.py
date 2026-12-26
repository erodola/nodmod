"""IT and MPTM sample replacement and stereo output."""

import array
import io

import pytest

from nodmod import ITSample, ITSong, MPTMSong, load_song_from_bytes


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('stereo, right', [(False, [1, 2, 3]), (True, [1, 2]), (True, None)])
def test_bad_channels_fail_before_replacement_or_write(cls, stereo, right) -> None:
    song = cls()
    song.load_sample_from_raw(b'\x11\x22', 1, name='original')
    original = song.to_bytes(compress_samples='it215')
    song = load_song_from_bytes(original)
    target = song.get_sample(1)
    donor = ITSample()
    donor.waveform = array.array('b', [9, 8, 7])
    donor.waveform_right = None if right is None else array.array('b', right)
    donor.is_stereo = stereo
    donor.c5speed = 22050
    with pytest.raises(ValueError, match='waveform_right'):
        song.replace_sample(1, donor, keep_loop=False)
    assert song.get_sample(1) is target and '_pending' in vars(target)
    assert song.to_bytes(compress_samples='preserve') == original

    song.add_sample(donor)
    with pytest.raises(ValueError, match='waveform_right'):
        song.validate_samples()
    for mode in (False, 'it214', 'it215', 'preserve'):
        with pytest.raises(ValueError, match='waveform_right'):
            song.to_bytes(compress_samples=mode)
    for fmt in ('wav', 'its', '8svx'):
        out = io.BytesIO()
        with pytest.raises(ValueError, match='waveform_right'):
            song.save_sample(2, out, file_format=fmt)
        assert not out.getvalue()


def test_stereo_replacement_copies_both_channels_and_mono_allows_empty_right() -> None:
    song = ITSong()
    song.new_sample()
    donor = ITSample()
    donor.waveform = array.array('b', [1, 2])
    donor.is_stereo = True
    donor.waveform_right = array.array('b', [-1, -2])
    song.replace_sample(1, donor)
    donor.waveform_right.pop()
    assert list(load_song_from_bytes(song.to_bytes()).samples[0].waveform_right) == [-1, -2]
    donor.is_stereo = False
    donor.waveform_right.pop()
    song.replace_sample(1, donor)
    got = load_song_from_bytes(song.to_bytes(validate_samples=True)).samples[0]
    assert not got.is_stereo and got.waveform_right is None


def test_unmarked_right_channel_cannot_be_hidden_by_opl_patch() -> None:
    song = ITSong()
    song.new_sample()
    donor = ITSample()
    donor.opl_patch = bytes(12)
    donor.waveform_right = array.array('b', [1])
    with pytest.raises(ValueError, match='waveform_right'):
        song.replace_sample(1, donor)
    song.add_sample(donor)
    with pytest.raises(ValueError, match='waveform_right'):
        song.to_bytes()


def test_stereo_flag_change_does_not_hide_pending_audio() -> None:
    song = ITSong()
    song.load_sample_from_raw(b'\x11\x22', 1)
    sample = song.get_sample(1)
    sample.is_stereo = True
    sample.waveform_right = array.array('b', [-1, -2])
    data = song.to_bytes(compress_samples='it214')
    loaded = load_song_from_bytes(data)
    pending = loaded.get_sample(1)
    pending.is_stereo = False
    with pytest.raises(ValueError, match='is_stereo'):
        loaded.validate_samples()
    with pytest.raises(ValueError, match='is_stereo'):
        loaded.to_bytes(compress_samples='preserve')
    assert '_pending' in vars(pending)
    pending.is_stereo = True
    assert loaded.to_bytes(compress_samples='preserve') == data


def test_replacement_checks_stereo_channel_widths() -> None:
    song = ITSong()
    song.new_sample()
    donor = ITSample()
    donor.waveform = array.array('b', [1, 2])
    donor.is_stereo = True
    donor.waveform_right = array.array('h', [1, 2])
    with pytest.raises(ValueError, match='8-bit samples'):
        song.replace_sample(1, donor)
    assert not song.get_sample(1).has_data


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('mode', [False, 'it214', 'it215'])
def test_stereo_exports_cannot_discard_or_widen_right_pcm(cls, mode):
    song = cls()
    song.load_sample_from_raw(bytes(8), 2)
    sample = song.get_sample(1)
    sample.is_stereo = True
    sample.waveform_right = array.array('h', [1, 2, 3, 4])
    saved = song.to_bytes(compress_samples=mode)
    loaded = load_song_from_bytes(saved)
    sample = loaded.get_sample(1)
    pending = '_pending' in vars(sample)
    loaded.validate_samples()
    assert ('_pending' in vars(sample)) == pending
    sample.is_stereo = False
    with pytest.raises(ValueError, match='Sample 1.*is_stereo'):
        loaded.to_dict(include_waveforms=True)
    sample.is_stereo = True
    sample.waveform_right = array.array('b', [1, 2, 3, 4])
    for call in (loaded.validate_samples, loaded.to_bytes,
                 lambda: loaded.to_json(include_waveforms=True)):
        with pytest.raises(ValueError, match='Sample 1.*waveform_right.*16-bit'):
            call()
    sample.waveform_right = array.array('h', [1, 2, 3, 4])
    assert loaded.to_bytes(compress_samples='preserve') == saved
