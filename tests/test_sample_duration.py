"""get_sample_duration() in XM, S3M (and STM, STX, 669) and IT, and S3M's sample-bank helpers (#135)."""
from __future__ import annotations

import array
import os

import pytest

from nodmod import Composer669Song, ITSong, S3MSong, STMSong, STXSong, XMSong, load_song
from nodmod.types import S3MSample, XMSample

MUSIC = os.path.join(os.path.dirname(__file__), '..', 'music')


@pytest.mark.parametrize("cls, reference", [(S3MSong, 'C-4'), (STMSong, 'C-2'), (STXSong, 'C-2'),
                                            (Composer669Song, 'C-5')])
def test_s3m_family_durations_use_the_note_get_sample_rate_names(cls, reference) -> None:
    song = cls()
    idx = song.load_sample_from_raw(bytes(4000), 1)
    rate = song.get_sample_rate(idx)
    assert song.get_sample_duration(idx) == pytest.approx(4000 / rate)
    assert song.get_sample_duration(idx, reference) == song.get_sample_duration(idx)
    up = song.transpose_note(reference, 12)
    assert song.get_sample_duration(idx, up) == pytest.approx(4000 / rate / 2)       # an octave up: half as long
    assert song.get_sample_duration(idx, song.transpose_note(reference, 7)) == pytest.approx(
        4000 / (rate * 2 ** (7 / 12)))


def test_s3m_and_it_rates() -> None:
    s3m = S3MSong()
    idx = s3m.load_sample_from_raw(bytes(16000), 1)
    s3m.set_sample_rate(idx, 16000)
    assert s3m.get_sample_duration(idx) == pytest.approx(1.0)
    s3m.get_sample(idx).c2spd = 0                                   # stored as 0: saved, and played, as 8363
    assert s3m.get_sample_duration(idx) == pytest.approx(16000 / 8363)

    it = ITSong()
    idx = it.load_sample_from_raw(bytes(22050), 1)
    it.set_sample_rate(idx, 22050)
    assert it.get_sample_duration(idx) == pytest.approx(1.0)
    assert it.get_sample_duration(idx, 'C-4') == pytest.approx(2.0)
    it.get_sample(idx).c5speed = 0
    assert it.get_sample_duration(idx) == pytest.approx(22050 / 8363)


def test_xm_duration_follows_relative_note_and_finetune() -> None:
    song = XMSong()
    inst = song.new_instrument("x")
    smp = XMSample()
    smp.waveform = array.array('h', bytes(2 * 8363))
    smp.is_16bit = True
    song.add_sample(inst, smp)
    assert song.get_sample_duration(inst, 1) == pytest.approx(1.0)
    assert song.get_sample_duration(inst, 1, 'C-6') == pytest.approx(0.5)
    smp.relative_note, smp.finetune = 12, 0
    assert song.get_sample_duration(inst, 1) == pytest.approx(0.5)
    smp.relative_note, smp.finetune = 0, 64                         # half a semitone up
    assert song.get_sample_duration(inst, 1) == pytest.approx(1 / 2 ** (0.5 / 12))
    song.set_sample_rate(inst, 1, 44100)
    assert song.get_sample_duration(inst, 1) == pytest.approx(8363 / song.get_sample_rate(inst, 1), rel=1e-3)


def test_duration_does_not_decode_pending_samples() -> None:
    song = load_song(os.path.join(MUSIC, "catch_22.xm"))
    smp = song.instruments[0].samples[0]
    assert '_pending' in vars(smp)
    seconds = song.get_sample_duration(1, 1)
    assert '_pending' in vars(smp), "still undecoded"
    assert seconds == pytest.approx(len(smp.waveform) / (8363 * 2 ** ((smp.relative_note + smp.finetune / 128) / 12)))


def test_duration_errors() -> None:
    s3m = S3MSong()
    with pytest.raises(ValueError, match="no waveform data"):
        s3m.get_sample_duration(1)
    with pytest.raises(IndexError):
        s3m.get_sample_duration(0)
    idx = s3m.load_sample_from_raw(bytes(10), 1)
    with pytest.raises(ValueError, match="Invalid note"):
        s3m.get_sample_duration(idx, 'H-4')
    xm = XMSong()
    inst = xm.new_instrument("x")
    xm.add_sample(inst, XMSample())
    with pytest.raises(ValueError, match="Instrument 1 sample 1 has no waveform data"):
        xm.get_sample_duration(inst, 1)
    with pytest.raises(ValueError, match="no waveform data"):
        _empty_it_duration()


def _empty_it_duration():
    it = ITSong()
    smp_idx = it.load_sample_from_raw(bytes(4), 1)
    it.get_sample(smp_idx).waveform = array.array('b')
    return it.get_sample_duration(smp_idx)


def test_s3m_copy_and_keep_samples() -> None:
    src = S3MSong()
    for n in (10, 20, 30):
        src.load_sample_from_raw(bytes(n), 1, name=f"s{n}")
    dst = S3MSong()
    dst.load_sample_from_raw(bytes(5), 1, name="first")
    assert dst.copy_samples_from(src, [3, 1]) == [2, 3]
    assert [dst.get_sample(i).name for i in (1, 2, 3)] == ["first", "s30", "s10"]
    with pytest.raises(TypeError, match="needs a STMSong source"):
        STMSong().copy_samples_from(src, [1])                         # same format only

    dst.keep_sample(2)
    assert dst.get_sample(2).name == "s30" and len(dst.get_sample(2).waveform) == 30
    assert all(len(dst.get_sample(i).waveform) == 0 for i in (1, 3))
    with pytest.raises(IndexError):
        dst.keep_sample(0)


def test_s3m_loop_validation_and_sanitizing_follow_s3m_rules() -> None:
    song = S3MSong()
    idx = song.load_sample_from_raw(bytes(100), 1)
    smp = song.get_sample(idx)
    song.set_sample_loop(idx, 99, 1)                                 # a 1-frame loop is valid in S3M
    song.validate_sample_loop(idx)
    smp.repeat_point, smp.repeat_len = 40, 0                         # off, with the start a file kept
    song.validate_samples()

    smp.repeat_point, smp.repeat_len = 90, 20
    with pytest.raises(ValueError, match="Loop end 110 exceeds sample length 100"):
        song.validate_sample_loop(idx)
    with pytest.raises(ValueError, match="Sample 1: Loop end"):
        song.validate_samples()

    adlib = S3MSample()
    adlib.instrument_type = 2
    adlib.repeat_point, adlib.repeat_len = 5, 5                      # no waveform, no loop: ignored
    song.samples[1] = adlib
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == (90, 10) and smp.flags & 1
    assert (adlib.repeat_point, adlib.repeat_len) == (5, 5)
    song.validate_samples()

    smp.repeat_point, smp.repeat_len = 150, 10                       # starts past the end: turned off
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == (0, 0) and not smp.flags & 1
    with pytest.raises(ValueError, match="mode"):
        song.sanitize_samples(mode="strict")
