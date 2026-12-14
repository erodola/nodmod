"""S3M-family follow-ups of v1.2.9: 16-bit sample data given as bytes counts frames (#314)."""
from __future__ import annotations

import array

import pytest

from nodmod import S3MSong, load_song_from_bytes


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
