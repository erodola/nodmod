"""S3M-family follow-ups of v1.2.9: 16-bit sample data given as bytes counts frames (#314), the STX probe
agrees with load on order lists and old-format pattern sizes (#318), and only formats with Adlib instruments
exempt them from the mono-only check (#318)."""
from __future__ import annotations

import array
import struct

import pytest

import nodmod
from nodmod import (Composer669Song, FARSong, PTMSong, S3MSong, STMSong, STXSong, ULTSong, load_song_from_bytes)


# --- #314: 16-bit data given as bytes, bytearray or memoryview ----------------------------------------------

_KINDS = [bytes, bytearray, memoryview]


@pytest.mark.parametrize('kind', _KINDS)
def test_16bit_mono_bytes_save_their_frame_count(kind) -> None:
    song = S3MSong()
    smp = song.get_sample(1)
    smp.instrument_type, smp.is_16bit = 1, True
    smp.waveform = kind(b'\x01\x00\x02\x00')          # 2 frames (4 bytes)
    back = load_song_from_bytes(song.to_bytes())
    assert list(back.get_sample(1).waveform) == [1, 2] and back.load_warnings == []


@pytest.mark.parametrize('kind', _KINDS)
def test_16bit_stereo_bytes_compare_frames(kind) -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    smp = song.get_sample(1)
    smp.waveform = kind(bytes(8))
    smp.is_stereo, smp.waveform_right = True, kind(b'\x01\x00' * 4)
    song._sample_changed(smp)
    back = load_song_from_bytes(song.to_bytes()).get_sample(1)
    assert list(back.waveform) == [0] * 4 and list(back.waveform_right) == [1] * 4


def test_16bit_stereo_bytes_of_another_length_are_named_in_frames() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    smp = song.get_sample(1)
    smp.waveform = bytes(8)
    smp.is_stereo, smp.waveform_right = True, array.array('h', [0] * 3)
    with pytest.raises(ValueError, match=r"\(4 frames; found 3 frames\)"):
        song.to_bytes()


def test_16bit_bytes_loop_check_counts_frames() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    song.get_sample(1).waveform = bytes(8)            # 4 frames
    song.set_sample_loop(1, 0, 4)
    with pytest.raises(ValueError, match=r"does not fit sample 1 \(4 samples\)"):
        song.set_sample_loop(1, 1, 4)


def test_16bit_bytes_with_an_odd_byte_are_refused() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    song.get_sample(1).waveform = bytes(9)
    with pytest.raises(ValueError, match="has 9 bytes; 16-bit data takes 2 bytes a frame"):
        song.set_sample_loop(1, 0, 2)
    with pytest.raises(ValueError, match="has 9 bytes; 16-bit data takes 2 bytes a frame"):
        song.to_bytes()



@pytest.mark.parametrize('kind', _KINDS)
def test_iter_samples_counts_frames_of_16bit_bytes(kind) -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    song.get_sample(1).waveform = kind(bytes(8))       # 4 frames
    assert [v.length for v in song.iter_samples(include_empty=False)] == [4]


def test_validate_samples_counts_frames_of_16bit_bytes() -> None:
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    smp = song.get_sample(1)
    smp.waveform, smp.repeat_point, smp.repeat_len = bytes(8), 2, 4      # 4 frames: the loop ends past them
    with pytest.raises(ValueError, match="Loop end 6 exceeds sample length 4"):
        song.validate_samples()


def test_replace_sample_checks_the_frames_of_16bit_bytes(monkeypatch) -> None:
    source = S3MSong()
    source.load_sample_from_raw(bytes(8), 2)
    source.get_sample(1).waveform = bytes(8)          # 4 frames
    song = S3MSong()
    song.load_sample_from_raw(bytes(4), 1)
    monkeypatch.setattr(song, '_sample_frame_limit', lambda is_16bit: 4)   # a format holding 4 frames
    song.replace_sample(1, source.get_sample(1))
    assert song.get_sample(1).waveform == bytes(8)
    source.get_sample(1).waveform = b'\x01'           # no whole frame
    with pytest.raises(ValueError, match="no waveform data"):
        song.replace_sample(1, source.get_sample(1))

# --- #318 item 4: the STX probe agrees with load ------------------------------------------------------------
# (STX order lists end at 99 or 255, as in STM; 254 is no marker in STX)

def _stx(pattern_format: int = 1) -> bytes:
    song = STXSong()
    song.set_sample_pcm(1, bytes(range(40)))
    song.insert_pattern(0)
    song.set_sequence([0, 1])
    song._pattern_format = pattern_format
    return song.to_bytes()


def _agree(data: bytes) -> bool:
    result = nodmod.probe_bytes(data)
    try:
        load_song_from_bytes(data)
        loads = True
    except NotImplementedError:
        loads = False
    assert result.supported == loads, result.errors
    return loads


@pytest.mark.parametrize('order,loads', [(63, True), (64, False), (99, True), (100, False), (0xFE, False), (0xFF, True)])
def test_stx_probe_and_load_agree_on_order_entries(order: int, loads: bool) -> None:
    data = bytearray(_stx())
    entries = (struct.unpack_from('<H', data, 36)[0] << 4) + 32
    data[entries + 5] = order
    assert _agree(bytes(data)) is loads


@pytest.mark.parametrize('size,loads', [(0x840, True), (0x841, False), (0xFFFF, False)])
def test_stx_probe_and_load_agree_on_old_format_pattern_sizes(size: int, loads: bool) -> None:
    data = bytearray(_stx(pattern_format=0))
    pointers = struct.unpack_from('<H', data, 32)[0] << 4
    first, second = (ptr << 4 for ptr in struct.unpack_from('<2H', data, pointers))
    assert struct.unpack_from('<H', data, first)[0] == struct.unpack_from('<H', data, 28)[0]   # format 0
    struct.pack_into('<H', data, second, size)
    assert _agree(bytes(data)) is loads


# --- #318 item 5: formats without Adlib instruments refuse a stereo sample of any instrument type -----------

@pytest.mark.parametrize('cls', [STMSong, Composer669Song, PTMSong, FARSong, ULTSong])
def test_mono_only_formats_refuse_a_stereo_sample_typed_as_adlib(cls) -> None:
    song = cls()
    song.load_sample_from_raw(bytes(10), 1)
    smp = song.get_sample(1)
    smp.is_stereo, smp.waveform_right = True, array.array('b', bytes(10))
    smp.instrument_type = 2
    with pytest.raises(ValueError, match=f"Sample 1 is stereo; {song._FORMAT_NAME} samples are mono"):
        song.to_bytes()


def test_stx_adlib_instrument_keeps_its_exemption() -> None:
    song = STXSong()
    smp = song.get_sample(1)
    smp.instrument_type, smp.opl_registers, smp.is_stereo = 2, bytes(12), True
    song.to_bytes()       # an Adlib instrument has no sample data: its stereo flag is not a stereo sample
