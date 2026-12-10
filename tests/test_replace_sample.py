"""replace_sample(): new audio in the same slot, keeping name, volume, users, and (optionally) loop and tuning."""
from __future__ import annotations

import array
import copy
import os
import wave

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong
from .test_helpers import assert_raises_msg, assert_true


def _wav(path: str, n: int, rate: int) -> str:
    with wave.open(path, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array.array('h', [((i % 50) - 25) * 800 for i in range(n)]).tobytes())
    return path


def test_replace_sample_s3m_and_it(tmp_dir: str) -> None:
    wav = _wav(os.path.join(tmp_dir, "new.wav"), 300, 22050)
    for song, rate_field in ((S3MSong(), 'c2spd'), (ITSong(), 'c5speed')):
        idx = song.load_sample_from_raw([0.25] * 1000, 1, name="old")
        song.set_sample_volume(idx, 33)
        song.set_sample_loop(idx, 200, 600)
        if isinstance(song, ITSong):
            inst = song.new_instrument("uses it", idx)
        old = song.get_sample(idx)
        song.replace_sample(idx, wav)
        smp = song.get_sample(idx)
        assert_true(smp is old and smp.name == "old" and smp.volume == 33, "same object, same name and volume")
        assert_true(len(smp.waveform) == 300 and smp.is_16bit, "new audio")
        assert_true((smp.repeat_point, smp.repeat_len) == (200, 100), "loop cut to the new length")
        assert_true(getattr(smp, rate_field) == 22050, "tuned to the WAV's rate")
        if isinstance(song, ITSong):
            assert_true(song.instruments[inst - 1].keyboard[60][1] == idx, "the instrument still plays it")
        setattr(smp, rate_field, 10000)
        song.replace_sample(idx, wav, keep_loop=False, keep_tuning=True)
        assert_true(getattr(smp, rate_field) == 10000 and smp.repeat_len == 0, "tuning kept, loop dropped")
        other = type(song)()
        copy_idx = other.load_sample_from_raw([0.1] * 40, 1)
        song.replace_sample(idx, other.get_sample(copy_idx))
        assert_true(len(smp.waveform) == 40, "a sample object as the source")
        assert_raises_msg(TypeError, "Expected", song.replace_sample, idx, 42)


def test_replace_sample_mod_and_xm(tmp_dir: str) -> None:
    wav = _wav(os.path.join(tmp_dir, "new.wav"), 400, 8287)
    mod = MODSong()
    mod.load_sample_from_raw([0.3] * 1000, 1)
    mod.set_sample_name(1, "keep me")
    mod.set_sample_finetune(1, 3)
    mod.replace_sample(1, wav)
    smp = mod.get_sample(1)
    assert_true(smp.name == "keep me" and smp.finetune == 0 and len(smp.waveform) == 400, f"MOD {smp.name} {smp.finetune}")
    xm = XMSong()
    inst = xm.new_instrument("i")
    s = xm.load_sample_from_raw(inst, [0.3] * 1000, 2)
    xm.set_sample_rate(inst, s, 44100)
    xm.replace_sample(inst, s, wav, keep_tuning=True)
    assert_true(abs(xm.get_sample_rate(inst, s) - 44100) < 50 and len(xm.get_sample(inst, s).waveform) == 400, "XM")


# v1.1.8 audit (#169) ---------------------------------------------------------------


def test_669_keeps_its_loop_when_the_new_sample_is_resampled() -> None:
    from nodmod import Composer669Song
    src = S3MSong()
    src.load_sample_from_raw(bytes(16000), 1, 16726)
    src.set_sample_loop(1, 1000, 2000)
    song = Composer669Song()
    song.load_sample_from_raw(bytes(8000), 1)
    song.set_sample_loop(1, 100, 400)
    song.replace_sample(1, src.get_sample(1), keep_loop=True)
    smp = song.get_sample(1)
    assert (len(smp.waveform), smp.repeat_point, smp.repeat_len, smp.c2spd) == (8000, 100, 400, 8363)
    song.replace_sample(1, src.get_sample(1), keep_loop=False)
    assert (smp.repeat_point, smp.repeat_len) == (500, 1000)          # its own loop, at 8363 Hz

    bad = copy.deepcopy(src.get_sample(1))
    bad.c2spd = -5
    for target in (song, S3MSong()):
        with pytest.raises(ValueError, match="rate"):
            target.replace_sample(1, bad)


def test_s3m_replacement_in_an_empty_slot_sets_its_flags() -> None:
    src = S3MSong()
    src.load_sample_from_raw(bytes(200), 2)
    src.set_sample_loop(1, 0, 50)
    song = S3MSong()
    song.replace_sample(5, src.get_sample(1), keep_loop=False)
    assert song.get_sample(5).flags & 0x05 == 0x05                     # looped, 16-bit


def test_okt_keeps_loops_in_whole_words(tmp_dir: str) -> None:
    from nodmod import OKTSong, load_song
    song = OKTSong()
    song.load_sample_from_raw(bytes(20), 1)
    song.set_sample_loop(1, 2, 10)
    song.set_sample_pcm(1, bytes(5))
    path = os.path.join(tmp_dir, 'cut.okt')
    song.save(path)
    assert load_song(path).get_sample(1).repeat_len % 2 == 0
