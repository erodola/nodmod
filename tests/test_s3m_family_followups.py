"""S3M-family sample follow-ups of v1.2.8: stereo checks on save (#304, #310), S3M and STX samples cut short
by the end of the file (#305), 256 S3M orders (#305), and probe agreeing with load on cut files (#306)."""
from __future__ import annotations

import array
import io
import struct
import wave
from pathlib import Path

import pytest

import nodmod
from nodmod import (Composer669Song, FARSong, PTMSong, S3MSong, STMSong, STXSong, ULTSong, load_song_from_bytes)

_REPO = Path(__file__).resolve().parent.parent
_CORPUS = Path.home() / '.cache' / 'nodmod-corpus'


# --- #310: stereo samples on save, save_sample, reload and reads -------------------------------------------

def test_stx_refuses_an_empty_sample_marked_stereo() -> None:
    song = STXSong()
    smp = song.get_sample(1)
    smp.instrument_type = 1
    smp.is_stereo = True
    with pytest.raises(ValueError, match="Sample 1 is stereo; STX samples are mono"):
        song.to_bytes()


def test_save_sample_refuses_a_stereo_sample_without_its_right_channel(tmp_path: Path) -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 1)
    song.get_sample(1).is_stereo = True
    with pytest.raises(ValueError, match="stereo: waveform_right needs the same length.*found none"):
        song.save_sample(1, str(tmp_path / 'x.wav'))


def test_save_refuses_a_right_channel_without_a_left_one() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 1)
    smp = song.get_sample(1)
    smp.is_stereo = True
    smp.waveform = array.array('b')
    smp.waveform_right = array.array('b', b'\x01\x02')
    with pytest.raises(ValueError, match=r"0 frames; found 2 frames"):
        song.to_bytes()


def test_a_0_frame_stereo_wav_round_trips(tmp_path: Path) -> None:
    path = tmp_path / 'empty.wav'
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b'')
    song = S3MSong()
    idx = song.load_sample(str(path))
    back = load_song_from_bytes(song.to_bytes())
    assert song.diff(back) == []
    assert back.get_sample(idx).is_stereo and back.get_sample_pcm(idx, right=True) == array.array('h')


def test_a_stale_right_channel_of_a_mono_sample_is_not_read() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 1)
    song.get_sample(1).waveform_right = array.array('b', bytes(4))   # is_stereo stays False
    with pytest.raises(ValueError, match="mono"):
        song.get_sample_pcm(1, right=True)
    pytest.importorskip('numpy')
    with pytest.raises(ValueError, match="mono"):
        song.get_sample(1).to_numpy(right=True)


def test_16_bit_signed_lists_are_clamped_as_the_other_sample_types_are() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 2)
    song.get_sample(1).waveform = [40000, -40000]
    for sample_type in (1, 2):      # signed (raised OverflowError before), unsigned
        song.sample_type = sample_type
        assert list(load_song_from_bytes(song.to_bytes()).get_sample(1).waveform) == [32767, -32768]


def test_data_of_the_other_width_is_refused_on_save_and_save_sample(tmp_path: Path) -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 2)
    song.get_sample(1).waveform = array.array('b', [1, 2])
    with pytest.raises(ValueError, match=r"waveform is array\('b'\), but the sample is 16-bit"):
        song.to_bytes()
    with pytest.raises(ValueError, match=r"waveform is array\('b'\), but the sample is 16-bit"):
        song.save_sample(1, str(tmp_path / 'x.wav'))


def test_bytes_in_a_right_channel_are_signed_pcm_on_save_and_save_sample(tmp_path: Path) -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 1)
    smp = song.get_sample(1)
    smp.is_stereo = True
    smp.waveform_right = b'\x01\x02\x80\xff'
    assert list(load_song_from_bytes(song.to_bytes()).get_sample(1).waveform_right) == [1, 2, -128, -1]
    song.save_sample(1, str(tmp_path / 'x.wav'))
    other = S3MSong()
    assert list(other.get_sample(other.load_sample(str(tmp_path / 'x.wav'))).waveform_right) == [1, 2, -128, -1]


# --- #304: mono-only formats, the STX probe, the 2-D PCM message --------------------------------------------

@pytest.mark.parametrize('cls', [STMSong, Composer669Song, PTMSong, FARSong, ULTSong])
def test_mono_only_formats_refuse_a_stereo_sample_on_save(cls) -> None:
    song = cls()
    song.load_sample_from_raw(bytes(10), 1)
    smp = song.get_sample(1)
    smp.is_stereo = True
    smp.waveform_right = array.array('b', bytes(10))
    with pytest.raises(ValueError, match=f"Sample 1 is stereo; {song._FORMAT_NAME} samples are mono"):
        song.to_bytes()


def test_stx_probe_refuses_a_stereo_flag_as_load_does() -> None:
    song = STXSong()
    song.load_sample_from_raw(bytes(range(40)), 1)
    data = bytearray(song.to_bytes())
    header = struct.unpack_from('<H', data, struct.unpack_from('<H', data, 34)[0] << 4)[0] << 4
    data[header + 31] |= 0x02
    result = nodmod.probe_bytes(bytes(data))
    assert not result.supported and 'Stereo samples are not part of the STX format' in result.errors[0]
    with pytest.raises(NotImplementedError, match='Stereo samples'):
        load_song_from_bytes(bytes(data))


def test_2d_pcm_message_names_no_single_format() -> None:
    np = pytest.importorskip('numpy')
    with pytest.raises(ValueError, match="one channel.*waveform_right") as exc:
        S3MSong().set_sample_pcm(1, np.zeros((2, 4), dtype=np.int8))
    assert 'IT' not in str(exc.value)


# --- #305: cut-short S3M and STX samples, 256 S3M orders ----------------------------------------------------

@pytest.mark.parametrize('cls', [S3MSong, STXSong])
def test_a_last_sample_cut_short_is_padded_and_warned_about(cls) -> None:
    song = cls()
    song.set_sample_pcm(1, bytes(range(256)) * 3 + bytes(32))
    data = song.to_bytes()[:-100]
    assert nodmod.probe_bytes(data).supported
    back = cls()
    back.load(io.BytesIO(data))
    smp = back.get_sample(1)
    assert len(smp.waveform) == 800 and list(smp.waveform[700:]) == [0] * 100
    assert smp.waveform[:700] == song.get_sample(1).waveform[:700]
    assert back.load_warnings == ["Sample 1 is cut short by the end of the file; the missing part is silent."]


def test_a_long_sample_cut_short_keeps_the_frames_the_file_holds() -> None:
    song = S3MSong()
    song.set_sample_pcm(1, bytes(0x40001))      # past the frames a cut sample keeps
    data = song.to_bytes()[:-1000]
    back = load_song_from_bytes(data)
    assert len(back.get_sample(1).waveform) == 0x40001 - 1000
    assert back.load_warnings == ["Sample 1 claims 262145 frames, but the file ends after 261145; only those "
                                  "are loaded."]


def test_s3m_saves_256_orders_without_an_end_marker() -> None:
    song = S3MSong()
    song.set_sequence([0] * 256)
    back = load_song_from_bytes(song.to_bytes())
    assert back.pattern_seq == [0] * 256 and back.diff(song) == []
    song.pattern_seq = [0] * 257
    with pytest.raises(ValueError, match=r"Pattern sequence too long \(257\)"):
        song.to_bytes()


# --- #306: probe and load agree on cut S3M and STX files ----------------------------------------------------

def _stx_song(pattern_format: int = 1) -> bytes:
    song = STXSong()
    for k in range(1, 4):
        song.set_sample_pcm(k, bytes(range(k * 50)))
    song.insert_pattern(0)
    song.insert_pattern(1)
    song._pattern_format = pattern_format     # 0: each pattern starts with its size (#318)
    return song.to_bytes()


def _s3m_stereo_song() -> bytes:
    song = S3MSong()
    song.set_sample_pcm(1, bytes(300))
    song.set_sample_pcm(2, array.array('h', range(-200, 200)))
    smp = song.get_sample(2)
    smp.is_stereo, smp.waveform_right = True, array.array('h', range(400))
    song._sample_changed(smp)
    return song.to_bytes()


def _fixed_files() -> list[tuple[str, bytes]]:
    files = [('stereo.s3m', _s3m_stereo_song()), ('three.stx', _stx_song()), ('old.stx', _stx_song(0))]
    for name in ('c2/s3m/openmpt_tests/AmigaLimits.s3m', 'c2/s3m/openmpt_tests/OffsetPastSampleEnd.s3m',
                 'stx/1B3bZd3_k7flG1YhOT4lmB0xKQYrU32Zj.stx', 'stx/1z2EMvwT5MwjjMCPgfqXqeHynUXlIKiD5.stx'):
        path = _CORPUS / name
        if path.is_file():         # (the local corpus, where it is present)
            files.append((name, path.read_bytes()))
    return files


@pytest.mark.parametrize('name,data', _fixed_files(), ids=lambda v: v if isinstance(v, str) else '')
def test_probe_and_load_agree_on_cut_s3m_and_stx_files(name: str, data: bytes) -> None:
    cuts = sorted({len(data) * k // 40 for k in range(1, 40)} | set(range(64, min(len(data), 1200), 23)))
    for cut in cuts:
        try:
            load_song_from_bytes(data[:cut])
            loads = True
        except (NotImplementedError, ValueError):
            loads = False
        result = nodmod.probe_bytes(data[:cut])
        assert result.supported == loads, (name, cut, result.errors)


def test_stx_sample_loaded_short_saves_the_length_it_has() -> None:
    # A header claiming more than 0x40000 frames keeps the frames the file holds; the stored header (its
    # length and loop) was written back with only those frames, and the reload read past them (#305).
    song = STXSong()
    song.set_sample_pcm(1, bytes(range(200)))
    song.set_sample_pcm(2, bytes(300))
    data = bytearray(song.to_bytes())
    header = struct.unpack_from('<H', data, struct.unpack_from('<H', data, 34)[0] << 4)[0] << 4
    struct.pack_into('<I', data, header + 16, 0x50000)
    loaded = load_song_from_bytes(bytes(data))
    kept = len(loaded.get_sample(1).waveform)
    assert kept < 0x50000 and loaded.load_warnings
    back = load_song_from_bytes(loaded.to_bytes())
    assert len(back.get_sample(1).waveform) == kept and back.load_warnings == [] and loaded.diff(back) == []
    untouched = song.to_bytes()
    assert load_song_from_bytes(untouched).to_bytes() == untouched


def test_s3m_too_long_message_names_the_orders_given_and_the_kept_markers() -> None:
    song = S3MSong()
    song.set_sequence([0, 0])
    song.order_list_raw = [0, 0xFE, 0]
    song.pattern_seq = [0] * 256
    with pytest.raises(ValueError, match=r"too long \(256; with the 1 \+\+\+ / --- marker kept from the file, "
                                         r"257 entries\)"):
        song.to_bytes()
