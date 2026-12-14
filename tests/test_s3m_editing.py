"""S3M editing calls shared with the other formats (#65)."""
from __future__ import annotations

import os
import wave

from nodmod import S3MSong, load_song
from .test_helpers import assert_raises_msg, assert_true


def _write_wav(path: str, channels: int, width: int, rate: int, frames: bytes) -> None:
    with wave.open(path, 'wb') as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(frames)


def test_s3m_wav_load_save_and_sample_setters(tmp_dir: str) -> None:
    src = os.path.join(tmp_dir, "s3m_in.wav")
    _write_wav(src, 2, 2, 22050, (1000).to_bytes(2, 'little', signed=True) * 2 * 100
               + (-3000).to_bytes(2, 'little', signed=True) * 2 * 100)
    song = S3MSong()
    idx = song.load_sample(src)
    assert_true(idx == 1 and song.get_sample_rate(1) == 22050, "first slot, WAV rate")
    smp = song.get_sample(1)
    assert_true(smp.is_16bit and smp.is_stereo and len(smp.waveform) == len(smp.waveform_right) == 200
                and smp.waveform[0] == smp.waveform_right[0] == 1000, "a stereo WAV stays stereo (#241)")
    song.set_sample_name(1, "pad")
    song.set_sample_volume(1, 40)
    song.set_sample_loop(1, 10, 100)
    song.set_sample_rate(1, 11025)
    raw = song.load_sample_from_raw([0.5, -0.5] * 20, 1, name="blip", sample_idx=5)
    assert_true(raw == 5 and song.load_sample_from_raw(b"\x01\x02", 1) == 2, "explicit and first free slot")
    song.remove_sample(2)
    out = os.path.join(tmp_dir, "s3m_out.wav")
    song.save_sample(1, out)
    with wave.open(out) as wav:
        assert_true((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (2, 2, 11025, 200),
                    "stereo 16-bit WAV at c2spd")
    path = os.path.join(tmp_dir, "edited.s3m")
    song.save(path)
    back = load_song(path)
    s = back.get_sample(1)
    assert_true((s.name, s.volume, s.repeat_point, s.repeat_len, s.c2spd) == ("pad", 40, 10, 100, 11025), f"{vars(s)}")
    assert_true(len(back.get_sample(2).waveform) == 0 and back.get_sample(5).name == "blip", "slots kept")
    assert_raises_msg(ValueError, "does not fit", song.set_sample_loop, 1, 150, 100)
    assert_raises_msg(ValueError, "longer than 28", song.set_sample_name, 1, "x" * 29)


def test_s3m_default_speed_tempo_and_channel_panning(tmp_dir: str) -> None:
    song = S3MSong()
    song.set_n_channels(4)
    song.set_default_speed(4)
    song.set_default_tempo(150)
    song.set_default_channel_panning(1, 64)
    song.set_default_channel_panning(2, 0)
    song.set_default_channel_panning(2, None)
    assert_raises_msg(ValueError, "tempo", song.set_default_tempo, 32)
    path = os.path.join(tmp_dir, "pan.s3m")
    song.save(path)
    back = load_song(path)
    view = back.view()
    assert_true((view.default_speed, view.default_tempo) == (4, 150), "speed and tempo saved")
    raw1, raw2 = back.compact_to_raw_channel[1], back.compact_to_raw_channel[2]
    assert_true(back.default_panning[raw1] == 0x2F and not back.default_panning[raw2] & 0x20, f"{back.default_panning}")
