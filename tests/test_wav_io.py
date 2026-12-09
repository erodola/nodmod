"""WAV sample import without pydub (#96): the encodings MOD and XM load, with the values pydub gave."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

from nodmod import MODSong, XMSong
from nodmod import _wav


def _wav_file(path: Path, data: bytes, tag: int, width: int, channels: int = 1, rate: int = 8363,
              extensible: bool = False) -> str:
    fmt = struct.pack('<HHIIHH', 0xFFFE if extensible else tag, channels, rate, rate * width * channels,
                      width * channels, width * 8)
    if extensible:
        fmt += struct.pack('<HHIH', 22, width * 8, 0, tag) + bytes(14)
    junk = b'LIST' + struct.pack('<I', 3) + b'abc\x00'           # odd-sized chunk, padded
    body = b'WAVE' + junk + b'fmt ' + struct.pack('<I', len(fmt)) + fmt + b'data' + struct.pack('<I', len(data)) + data
    path.write_bytes(b'RIFF' + struct.pack('<I', len(body)) + body)
    return str(path)


def test_float_wavs_load_as_ffmpeg_converts_them(tmp_path: Path) -> None:
    values = [0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -2.0, 0.25 / 2 ** 31]
    for code, width in (('f', 4), ('d', 8)):
        path = _wav_file(tmp_path / f"f{width}.wav", struct.pack(f'<{len(values)}{code}', *values), 3, width)
        audio = _wav.read_wav(path)
        assert audio.width == 4
        assert audio.samples == [0, 2 ** 30, -2 ** 30, 2 ** 31 - 1, -2 ** 31, 2 ** 31 - 1, -2 ** 31, 0]
    xm = XMSong()
    xm.load_sample(xm.new_instrument("f"), path)
    assert list(xm.get_sample(1, 1).waveform) == [0, 16384, -16384, 32767, -32768, 32767, -32768, 0]


def test_24_bit_multichannel_and_extensible_wavs(tmp_path: Path) -> None:
    # Three channels, 24-bit: pydub keeps the value in the top bytes (0xFF low byte when negative)
    # and mixes down as the sum of each channel's share, rounded down.
    frames = [(0x123456, -0x123456, 3), (-1, -1, -1)]
    data = b''.join(v.to_bytes(3, 'little', signed=True) for frame in frames for v in frame)
    path = _wav_file(tmp_path / "s24.wav", data, 1, 3, channels=3, extensible=True)
    audio = _wav.read_wav(path)
    assert audio.width == 4 and audio.channels == 3
    assert audio.samples[:3] == [0x12345600, -0x12345600 | 0xFF, 0x300]
    mono = _wav.to_mono(audio)
    assert mono.samples == [sum(v // 3 for v in audio.samples[0:3]), sum(v // 3 for v in audio.samples[3:6])]


def test_mod_resamples_like_audioop_ratecv(tmp_path: Path) -> None:
    # 8-bit stereo at twice MOD's rate: mono is the floor of the mean, then every other frame
    # (linear interpolation lands on input frames).
    frames = [(10, 20), (-7, -8), (100, -100), (-128, 127)]
    data = bytes((v + 128) & 0xFF for frame in frames for v in frame)
    path = _wav_file(tmp_path / "st.wav", data, 1, 1, channels=2, rate=2 * MODSong.NTSC_SR)
    _, smp = MODSong().load_sample(path)
    assert list(smp.waveform) == [15, 0]
    assert _wav.resample(_wav.WavAudio([0, 64], 1, 1, 2), 4).samples == [0, 32, 64]


@pytest.mark.parametrize("content, message", [
    (b"not a wav file at all", "not a WAV file"),
    (b"RIFF\x04\x00\x00\x00WAVE", "no fmt chunk"),
])
def test_bad_wavs_raise_value_error(tmp_path: Path, content: bytes, message: str) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        MODSong().load_sample(str(path))


def test_compressed_wavs_are_refused_clearly(tmp_path: Path) -> None:
    path = _wav_file(tmp_path / "alaw.wav", bytes(16), 6, 1)          # A-law
    with pytest.raises(ValueError, match="format 0x0006"):
        MODSong().load_sample(path)
