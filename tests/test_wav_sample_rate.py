"""WAV import keeps the original pitch: the note C-5 plays a loaded WAV at its own rate, in every format."""
from __future__ import annotations

import array
import math
import wave

import pytest

from nodmod import ITSong, MODSong, XMSong
from .test_helpers import assert_raises_msg, assert_true

pytest.importorskip("pydub")


def _write_wav(path, rate: int, seconds: float, width: int = 2, channels: int = 1) -> None:
    n = int(rate * seconds)
    peak = (1 << (8 * width - 1)) - 1
    frames = bytearray()
    for i in range(n):
        value = int(peak * 0.5 * math.sin(2 * math.pi * 440 * i / rate))
        raw = (value + 128 if width == 1 else value).to_bytes(width, 'little', signed=width > 1)
        frames += raw * channels
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))


def test_xm_tuning_follows_the_wav_rate(tmp_path) -> None:
    song = XMSong()
    inst = song.new_instrument("x")
    for rate, expected in ((8363, (0, 0)), (16726, (12, 0)), (44100, (29, -28)), (22050, (17, -28))):
        _write_wav(tmp_path / "s.wav", rate, 0.05)
        smp = song.get_sample(inst, song.load_sample(inst, str(tmp_path / "s.wav")))
        assert_true((smp.relative_note, smp.finetune) == expected, f"{rate} Hz: {(smp.relative_note, smp.finetune)}")
        assert_true(abs(XMSong._rate_for_tuning(*expected) - rate) / rate < 0.001, "the tuning plays at the WAV rate")


@pytest.mark.parametrize("width", [3, 4])
def test_xm_wide_wavs_become_16_bit(tmp_path, width: int) -> None:
    _write_wav(tmp_path / "wide.wav", 8363, 0.05, width=width, channels=2)
    song = XMSong()
    inst = song.new_instrument("x")
    smp = song.get_sample(inst, song.load_sample(inst, str(tmp_path / "wide.wav")))
    assert_true(smp.is_16bit and smp.waveform.typecode == 'h', "stored as 16-bit")
    assert_true(max(smp.waveform) in range(16000, 16400), f"the level is kept: {max(smp.waveform)}")
    path = tmp_path / "wide.xm"
    song.save(str(path))  # the sample saves and loads back
    loaded = XMSong()
    loaded.load(str(path))
    assert_true(list(loaded.get_sample(inst, 1).waveform) == list(smp.waveform), "round trip")


def test_xm_save_sample_writes_the_sample_rate(tmp_path) -> None:
    _write_wav(tmp_path / "in.wav", 22050, 0.05)
    song = XMSong()
    inst = song.new_instrument("x")
    idx = song.load_sample(inst, str(tmp_path / "in.wav"))
    song.save_sample(inst, idx, str(tmp_path / "out.wav"))
    with wave.open(str(tmp_path / "out.wav")) as wav:
        assert_true(abs(wav.getframerate() - 22050) <= 10, f"rate {wav.getframerate()}")


def test_mod_wav_is_resampled_to_the_c5_rate(tmp_path) -> None:
    _write_wav(tmp_path / "s.wav", 44100, 0.5)
    song = MODSong()
    idx, smp = song.load_sample(str(tmp_path / "s.wav"))
    assert_true(abs(len(smp.waveform) - MODSong.NTSC_SR * 0.5) <= 2, f"{len(smp.waveform)} bytes for 0.5 s")


def test_mod_too_long_wav_fails_at_load(tmp_path) -> None:
    _write_wav(tmp_path / "long.wav", 8287, 16.0, width=1)  # over 131070 bytes at 8287 Hz
    song = MODSong()
    assert_raises_msg(ValueError, "MOD samples hold at most 131070 bytes", song.load_sample, str(tmp_path / "long.wav"))
    assert_true(song.samples[0].waveform == array.array('b') or len(song.samples[0].waveform) == 0, "nothing stored")


def test_mod_odd_length_sample_saves_without_changing_the_song(tmp_path) -> None:
    song = MODSong()
    song.set_sample_pcm_i8(1, bytes([5] * 101))
    song.save(str(tmp_path / "odd.mod"))
    assert_true(len(song.samples[0].waveform) == 101, "the song's waveform is not padded")
    loaded = MODSong()
    loaded.load(str(tmp_path / "odd.mod"))
    assert_true(list(loaded.samples[0].waveform) == [5] * 101 + [0], "the file holds whole words")


def test_it_wav_rate_unchanged(tmp_path) -> None:
    _write_wav(tmp_path / "s.wav", 32000, 0.05)
    song = ITSong()
    assert_true(song.get_sample(song.load_sample(str(tmp_path / "s.wav"))).c5speed == 32000, "IT keeps the rate")


def test_xm_set_and_get_sample_rate() -> None:
    song = XMSong()
    inst = song.new_instrument("x")
    idx = song.load_sample_from_raw(inst, [0.0] * 10, 1)
    for hz in (8363, 44100, 22050, 11025, 48000):
        song.set_sample_rate(inst, idx, hz)
        got = song.get_sample_rate(inst, idx)
        assert_true(abs(got - hz) / hz < 0.0025, f"{hz} Hz -> {got} Hz")
    song.set_sample_rate(inst, idx, 8363)
    smp = song.get_sample(inst, idx)
    assert_true((smp.relative_note, smp.finetune) == (0, 0), "8363 Hz is the untransposed tuning")
    for bad in (0, -5, 10, 5_000_000, True):
        assert_raises_msg(ValueError, "ample rate", song.set_sample_rate, inst, idx, bad)
    it = ITSong()
    s = it.load_sample_from_raw([0.0] * 10, 1, c5speed=32000)
    assert_true(it.get_sample_rate(s) == 32000, "IT get_sample_rate")


def test_xm_tuning_at_the_top_of_the_range() -> None:
    rate = XMSong.BASE_RATE * 2 ** (95.4999 / 12)
    assert_true(XMSong._tuning_for_rate(rate) == (95, 63), f"{XMSong._tuning_for_rate(rate)}")
