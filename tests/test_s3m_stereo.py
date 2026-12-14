"""Stereo S3M samples: load, edit, WAV I/O and save (#241); STX keeps refusing them."""
from __future__ import annotations

import array
import struct
import sys
import wave
from pathlib import Path

import pytest

import nodmod

from nodmod import (Composer669Song, FARSong, ITSong, PTMSong, S3MSong, STMSong, STXSong, ULTSong,
                    load_song_from_bytes, probe_bytes, probe_file)

FRAMES = 48     # frames per channel


def _left_right(is_16bit: bool) -> tuple[array.array, array.array]:
    typecode, scale = ('h', 251) if is_16bit else ('b', 1)
    left = array.array(typecode, [((i * 37) % 256 - 128) * scale for i in range(FRAMES)])
    right = array.array(typecode, [((i * 91 + 13) % 256 - 128) * scale for i in range(FRAMES)])
    return left, right


def _le_bytes(pcm: array.array) -> bytes:
    """Signed little-endian PCM bytes, as load_sample_from_raw takes them."""
    pcm = array.array(pcm.typecode, pcm)
    if sys.byteorder == 'big':
        pcm.byteswap()
    return pcm.tobytes()


def _instrument_header_at(data: bytes, inst_idx: int = 1) -> int:
    """Where an S3M file's instrument header starts."""
    order_count = struct.unpack_from('<H', data, 32)[0]
    return struct.unpack_from('<H', data, 96 + order_count + 2 * (inst_idx - 1))[0] << 4


def _sample_data_at(data: bytes, header: int) -> int:
    return ((data[header + 13] << 16) | struct.unpack_from('<H', data, header + 14)[0]) << 4


def _mono_file(sample_type: int, is_16bit: bool) -> bytes:
    """An S3M file with one mono sample holding the left frames, then the right ones (2 * FRAMES frames)."""
    left, right = _left_right(is_16bit)
    song = S3MSong()
    song.sample_type = sample_type
    song.load_sample_from_raw(_le_bytes(left + right), 2 if is_16bit else 1)
    song.set_note(0, 0, 0, 1, 'C-4')
    return song.to_bytes()


def _as_stereo(data: bytes) -> bytes:
    """The same file with the sample header marking a stereo sample of FRAMES frames per channel."""
    out = bytearray(data)
    header = _instrument_header_at(out)
    assert struct.unpack_from('<I', out, header + 16)[0] == 2 * FRAMES
    struct.pack_into('<I', out, header + 16, FRAMES)
    out[header + 31] |= 0x02
    return bytes(out)


LAYOUTS = [(1, False), (1, True), (2, False), (2, True)]   # (sample_type: 1 signed / 2 unsigned, 16-bit)


@pytest.mark.parametrize('sample_type,is_16bit', LAYOUTS)
def test_stereo_sample_reads_left_then_right_and_saves_the_same_bytes(sample_type: int, is_16bit: bool) -> None:
    data = _as_stereo(_mono_file(sample_type, is_16bit))
    song = load_song_from_bytes(data)
    smp = song.get_sample(1)
    left, right = _left_right(is_16bit)
    assert smp.is_stereo and smp.is_16bit == is_16bit and smp.length == FRAMES
    assert smp.waveform == left and smp.waveform_right == right
    assert song.to_bytes() == data                     # the file round-trips byte for byte
    edited = load_song_from_bytes(data)
    edited.set_sample_name(1, 'renamed')                # a changed song saves the same sample data
    saved = edited.to_bytes()
    header = _instrument_header_at(saved)
    at = _sample_data_at(saved, header)
    width = 2 if is_16bit else 1
    assert saved[at:at + 2 * FRAMES * width] == data[_sample_data_at(data, _instrument_header_at(data)):][:2 * FRAMES * width]
    assert struct.unpack_from('<I', saved, header + 16)[0] == FRAMES and saved[header + 31] & 0x02


@pytest.mark.parametrize('sample_type,is_16bit', LAYOUTS)
def test_new_stereo_sample_stores_each_channel_in_the_songs_sample_type(sample_type: int, is_16bit: bool) -> None:
    song = S3MSong()
    song.sample_type = sample_type
    left, right = _left_right(is_16bit)
    song.load_sample_from_raw(_le_bytes(left), 2 if is_16bit else 1)
    smp = song.get_sample(1)
    smp.is_stereo, smp.waveform_right = True, array.array(right.typecode, right)
    data = song.to_bytes()
    header = _instrument_header_at(data)
    at, width = _sample_data_at(data, header), 2 if is_16bit else 1

    def stored(channel: array.array) -> bytes:
        values = [v + (1 << (8 * width - 1)) if sample_type == 2 else v for v in channel]
        return b''.join(v.to_bytes(width, 'little', signed=sample_type == 1) for v in values)

    assert data[at:at + 2 * FRAMES * width] == stored(left) + stored(right)
    assert struct.unpack_from('<I', data, header + 16)[0] == FRAMES
    assert data[header + 31] & 0x06 == (0x06 if is_16bit else 0x02)
    back = load_song_from_bytes(data)
    assert back.get_sample(1).waveform_right == right and back.to_bytes() == data


def test_stereo_sample_cut_short_is_padded_as_a_mono_one_is() -> None:
    # (#305: it raised "truncated sample data" before)
    data = _as_stereo(_mono_file(1, False))
    at = _sample_data_at(data, _instrument_header_at(data))
    whole = load_song_from_bytes(data[:at + 2 * FRAMES])     # just fits
    assert len(whole.get_sample(1).waveform_right) == FRAMES and whole.load_warnings == []
    left, right = whole.get_sample(1).waveform, whole.get_sample(1).waveform_right
    for end in (at + 2 * FRAMES - 1, at + FRAMES + 1, at + FRAMES, at + 3):   # in the right channel, then the left
        assert nodmod.probe_bytes(data[:end]).supported
        song = load_song_from_bytes(data[:end])
        smp = song.get_sample(1)
        held = end - at       # the bytes of the sample the file holds: the left channel, then the right one
        assert len(smp.waveform) == len(smp.waveform_right) == FRAMES
        assert list(smp.waveform) == list(left[:held]) + [0] * max(0, FRAMES - held)
        assert list(smp.waveform_right) == list(right[:max(0, held - FRAMES)]) + [0] * min(FRAMES, 2 * FRAMES - held)
        assert song.load_warnings == ["Sample 1 is cut short by the end of the file; the missing part is silent."]


def _stereo_wav(path: Path, width: int, left, right, rate: int = 22050) -> None:
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(2)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        frames = bytearray()
        for lv, rv in zip(left, right):
            for v in (lv, rv):
                frames += bytes([v + 128]) if width == 1 else v.to_bytes(2, 'little', signed=True)
        wav.writeframes(bytes(frames))


@pytest.mark.parametrize('is_16bit', [False, True])
def test_stereo_wav_loads_saves_and_writes_back(tmp_path: Path, is_16bit: bool) -> None:
    left, right = _left_right(is_16bit)
    width = 2 if is_16bit else 1
    src = tmp_path / 'in.wav'
    _stereo_wav(src, width, left, right)
    song = S3MSong()
    idx = song.load_sample(str(src))
    smp = song.get_sample(idx)
    assert smp.is_stereo and smp.flags & 0x02 and smp.c2spd == 22050
    assert smp.waveform == left and smp.waveform_right == right
    out = tmp_path / 'out.wav'
    song.save_sample(idx, str(out))
    with wave.open(str(out)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (2, width, 22050, FRAMES)
    assert out.read_bytes() == src.read_bytes()       # the same stereo WAV
    back = load_song_from_bytes(song.to_bytes())
    assert back.get_sample(idx).waveform_right == right and back.diff(song) == []


def test_stereo_sample_needs_a_right_channel_as_long_as_the_left_one() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(range(20)), 1)
    smp = song.get_sample(1)
    smp.is_stereo = True
    with pytest.raises(ValueError, match="waveform_right needs the same length"):
        song.to_bytes()                                # no right channel
    smp.waveform_right = array.array('b', bytes(19))
    with pytest.raises(ValueError, match=r"20 frames; found 19 frames"):
        song.to_bytes()
    with pytest.raises(ValueError, match="same length"):
        song.save_sample(1, '/nonexistent/never-written.wav')
    smp.waveform_right = array.array('b', bytes(20))
    assert load_song_from_bytes(song.to_bytes()).get_sample(1).is_stereo


def _stereo_song() -> S3MSong:
    return load_song_from_bytes(_as_stereo(_mono_file(2, True)))


def test_copy_diff_views_and_info() -> None:
    song = _stereo_song()
    twin = song.copy()
    assert twin.get_sample(1).waveform_right is not song.get_sample(1).waveform_right and twin.diff(song) == []
    twin.get_sample(1).waveform_right[5] += 1
    assert [d.field for d in twin.diff(song)] == ['waveform_right[5]'] and twin.diff(song, waveforms=False) == []
    view = next(song.iter_samples(include_empty=False))
    assert (view.sample_idx, view.length) == (1, FRAMES)
    assert song.get_sample_duration(1) == pytest.approx(FRAMES / 8363)
    assert song.get_song_info()['format'] == 's3m'
    song.sanitize_samples()
    song.validate_samples()
    song.set_sample_loop(1, 4, FRAMES - 4)
    back = load_song_from_bytes(song.to_bytes())
    assert (back.get_sample(1).repeat_point, back.get_sample(1).repeat_len) == (4, FRAMES - 4)


def test_pcm_calls_and_copies_between_s3m_songs(tmp_path: Path) -> None:
    song = _stereo_song()
    left, right = _left_right(True)
    assert song.get_sample_pcm(1) == left and song.get_sample_pcm(1, right=True) == right
    assert song.get_sample_pcm(1, right=True, normalized=True)[0] == right[0] / 32768
    other = S3MSong()
    assert other.copy_sample_from(song, 1) == 1 and other.get_sample(1).waveform_right == right
    other.copy_samples_from(song, [1])
    assert other.get_sample(2).is_stereo
    target = S3MSong()
    target.load_sample_from_raw(bytes(8), 1, name='kept')
    target.replace_sample(1, song.get_sample(1))      # a stereo sample object keeps its two channels
    assert target.get_sample(1).name == 'kept' and target.get_sample(1).waveform_right == right
    assert target.get_sample(1).flags & 0x06 == 0x06
    song.set_sample_pcm(1, [0.5, -0.5])                 # mono data: the sample becomes mono
    smp = song.get_sample(1)
    assert not smp.is_stereo and smp.waveform_right is None and not smp.flags & 0x02
    with pytest.raises(ValueError, match="mono"):
        song.get_sample_pcm(1, right=True)
    wav = tmp_path / 'st.wav'
    _stereo_wav(wav, 1, *_left_right(False))
    song.replace_sample(1, str(wav))                    # a stereo WAV makes it stereo again
    assert song.get_sample(1).is_stereo and song.get_sample(1).waveform_right == _left_right(False)[1]


def test_to_numpy_right_channel() -> None:
    np = pytest.importorskip('numpy')
    smp = _stereo_song().get_sample(1)
    assert np.array_equal(smp.to_numpy(normalized=False, right=True), np.array(_left_right(True)[1], dtype=np.int16))


def test_other_formats_refuse_stereo_samples(tmp_path: Path) -> None:
    stereo = _stereo_song().get_sample(1)
    for cls in (STMSong, STXSong, Composer669Song, PTMSong, FARSong, ULTSong):
        song = cls()
        song.load_sample_from_raw(bytes(8), 1)
        with pytest.raises(ValueError, match="mono"):
            song.replace_sample(1, stereo, keep_tuning=True)
        assert not song.get_sample(1).is_stereo
    for src in (ITSong(), STXSong()):                   # other formats' songs and samples: refused, as before
        with pytest.raises(TypeError):
            S3MSong().copy_sample_from(src, 1)
    it = ITSong()
    it.load_sample_from_raw(bytes(8), 1)
    with pytest.raises(TypeError):
        S3MSong().replace_sample(1, it.get_sample(1))


def test_probe_accepts_stereo_samples(tmp_path: Path) -> None:
    data = _as_stereo(_mono_file(1, True))
    result = probe_bytes(data)
    assert result.supported and result.loader == 'S3MSong' and not result.errors
    path = tmp_path / 'stereo.s3m'
    path.write_bytes(data)
    assert probe_file(str(path)).supported


# STX: STM2STX converts Scream Tracker 2 modules, whose samples are 8-bit mono -------------------

def _stx_with_stereo_flag() -> bytes:
    song = STXSong()
    song.load_sample_from_raw(bytes(range(40)), 1)
    data = bytearray(song.to_bytes())
    smp_table = struct.unpack_from('<H', data, 34)[0] << 4
    header = struct.unpack_from('<H', data, smp_table)[0] << 4
    data[header + 31] |= 0x02
    return bytes(data)


def test_stx_refuses_stereo_samples_on_load_and_save(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="not part of the STX format.*8-bit mono"):
        load_song_from_bytes(_stx_with_stereo_flag())
    song = STXSong()
    song.set_sample(1, _stereo_song().get_sample(1))
    song.get_sample(1).is_16bit = False
    song.get_sample(1).waveform = array.array('b', bytes(FRAMES))
    song.get_sample(1).waveform_right = array.array('b', bytes(FRAMES))
    with pytest.raises(ValueError, match="Sample 1 is stereo; STX samples are mono"):
        song.to_bytes()
    wav = tmp_path / 'st.wav'
    _stereo_wav(wav, 1, *_left_right(False))
    mixed = STXSong()
    smp = mixed.get_sample(mixed.load_sample(str(wav)))   # a stereo WAV is mixed down
    assert not smp.is_stereo and smp.waveform_right is None and len(smp.waveform) == FRAMES


def test_diff_without_waveforms_leaves_out_a_right_channel_one_side_lacks() -> None:
    a = S3MSong()
    a.load_sample_from_raw(bytes(1000), 1)
    b = a.copy()
    smp = b.get_sample(1)
    smp.is_stereo = True
    smp.waveform_right = array.array('b', bytes(1000))
    b._sample_changed(smp)
    assert {d.field for d in a.diff(b, waveforms=False)} == {'flags', 'is_stereo'}
    assert 'waveform_right' in {d.field for d in a.diff(b)}
