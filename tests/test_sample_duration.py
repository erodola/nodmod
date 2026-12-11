"""get_sample_duration() in every format, and S3M's sample-bank helpers (#135)."""
from __future__ import annotations

import array
import os

import pytest

import wave

from nodmod import (Composer669Song, DIGISong, ITSong, MODSong, MTMSong, OKTSong, PTMSong, FARSong, S3MSong, STMSong, STPSong,
                    STXSong, ULTSong, XMSong, load_song)
from nodmod.modsong import _ProTrackerSong
from nodmod.types import S3MSample, XMSample

MUSIC = os.path.join(os.path.dirname(__file__), '..', 'music')


# Lengths openmpt123 played (--render --filter 1 --ramping 0, 48 kHz) a one-note song for, with a
# square-wave sample of ``frames`` frames. ``tuning``: XM (relative_note, finetune); IT c5speed;
# S3M, STM and STX c2spd; MOD and MTM the finetune nibble (8 is -8). OpenMPT plays notes from
# periods, so notes other than C are up to about 0.3% off equal temperament.
_MEASURED = [
    ('xm', 'C-5', None, 4000, 0.4782), ('xm', 'C-4', None, 4000, 0.9565), ('xm', 'G-5', None, 4000, 0.3185),
    ('xm', 'C-5', (12, 64), 4000, 0.2324), ('xm', 'C-5', (-7, -100), 4000, 0.7515),
    ('it', 'C-5', 22050, 4000, 0.1814), ('it', 'C-6', 22050, 4000, 0.0907), ('it', 'C-5', 100, 1000, 3.9043),
    ('it', 'C-5', 0, 4000, 0.4782),
    ('s3m', 'C-4', 8363, 4000, 0.4782), ('s3m', 'C-3', 8363, 4000, 0.9565), ('s3m', 'C-4', 16726, 4000, 0.2391),
    ('s3m', 'C-4', 500, 4000, 3.9055), ('s3m', 'C-4', 0, 4000, 0.4782),
    ('stm', 'C-2', 8363, 4000, 0.4782), ('stm', 'C-1', 8363, 4000, 0.9565), ('stm', 'C-2', 500, 1000, 1.9990),
    ('stm', 'C-2', 0, 4000, 0.4782),
    ('stx', 'C-2', 8363, 4000, 0.4782), ('stx', 'C-3', 8363, 4000, 0.2391), ('stx', 'C-2', 500, 4000, 3.9055),
    ('669', 'C-5', None, 4000, 0.4782), ('669', 'C-4', None, 4000, 0.9566),
    ('mod', 'C-5', 0, 4000, 0.4826), ('mod', 'C-4', 8, 4000, 1.0228), ('mod', 'G-5', 5, 4000, 0.3107),
    ('mtm', 'C-5', 0, 4000, 0.4782), ('mtm', 'C-4', 0, 4000, 0.9565), ('mtm', 'F-4', 3, 4000, 0.7017),
    ('mtm', 'C-5', 8, 4000, 0.5067),
]


def _duration_at(fmt: str, frames: int, tuning):
    """A song with one sample of ``frames`` frames, tuned by ``tuning``: return its duration function."""
    raw = bytes(frames)
    if fmt == 'xm':
        song = XMSong()
        inst = song.new_instrument('x')
        idx = song.load_sample_from_raw(inst, raw, 1)
        if tuning:
            song.get_sample(inst, idx).relative_note, song.get_sample(inst, idx).finetune = tuning
        return lambda note: song.get_sample_duration(inst, idx, note)
    if fmt in ('mod', 'mtm'):
        song = MODSong() if fmt == 'mod' else MTMSong()
        song.samples[0].waveform = array.array('b', raw)
        song.samples[0].finetune = tuning
        return lambda note: song.get_sample_duration(1, note)
    song = {'it': ITSong, 's3m': S3MSong, 'stm': STMSong, 'stx': STXSong, '669': Composer669Song}[fmt]()
    idx = song.load_sample_from_raw(raw, 1)
    if tuning is not None:
        setattr(song.get_sample(idx), 'c5speed' if fmt == 'it' else 'c2spd', tuning)
    return lambda note: song.get_sample_duration(idx, note)


@pytest.mark.parametrize("fmt, note, tuning, frames, seconds", _MEASURED)
def test_durations_match_what_openmpt_plays(fmt, note, tuning, frames, seconds) -> None:
    assert _duration_at(fmt, frames, tuning)(note) == pytest.approx(seconds, rel=0.004)


@pytest.mark.parametrize("make, args, reference", [
    (lambda: _song_with(XMSong), (1, 1), 'C-5'), (lambda: _song_with(ITSong), (1,), 'C-5'),
    (lambda: _song_with(S3MSong), (1,), 'C-4'), (lambda: _song_with(STMSong), (1,), 'C-2'),
    (lambda: _song_with(Composer669Song), (1,), 'C-5'), (lambda: _song_with(MODSong), (1,), 'C-5'),
    (lambda: _song_with(MTMSong), (1,), 'C-5'), (lambda: _song_with(DIGISong), (1,), 'C-5'),
    (lambda: _song_with(OKTSong), (1,), 'C-5'), (lambda: _song_with(STPSong), (1,), 'C-5'),
])
def test_period_none_is_the_reference_note_and_bad_notes_are_refused(make, args, reference) -> None:
    song = make()
    assert song.get_sample_duration(*args, None) == song.get_sample_duration(*args, reference)
    assert song.get_sample_duration(*args, reference.lower()) == song.get_sample_duration(*args, reference)
    lo, hi = song._NOTE_OCTAVES
    for bad in ('H-4', 'off', 5, f'C-{hi + 1}' if hi < 9 else 'C-10', f'B-{lo - 1}' if lo else 'C--1'):
        with pytest.raises(ValueError, match="Invalid note"):
            song.get_sample_duration(*args, bad)


def _song_with(cls):
    song = cls()
    if cls is XMSong:
        song.load_sample_from_raw(song.new_instrument('x'), bytes(100), 1)
    elif issubclass(cls, _ProTrackerSong):            # MOD, MTM, DIGI, OKT
        song.samples[0].waveform = array.array('b', bytes(100))
    else:
        song.load_sample_from_raw(bytes(100), 1)
    return song


def test_mod_bad_note_is_still_a_key_error() -> None:
    song = _song_with(MODSong)
    with pytest.raises(KeyError):                                    # what MOD raised before (now also a ValueError)
        song.get_sample_duration(1, 'C-9')
    with pytest.raises(KeyError):
        song.save_sample(1, os.devnull, period='X-1')


def test_negative_rates_are_refused() -> None:
    s3m = _song_with(S3MSong)
    s3m.get_sample(1).c2spd = -5
    with pytest.raises(ValueError, match="negative rate"):
        s3m.get_sample_duration(1)
    it = _song_with(ITSong)
    it.get_sample(1).c5speed = -5
    with pytest.raises(ValueError, match="negative C5 speed"):
        it.get_sample_duration(1)


@pytest.mark.parametrize("cls, field", [(S3MSong, 'c2spd'), (STMSong, 'c2spd'), (ITSong, 'c5speed')])
def test_rate_0_saves_a_wav_at_8363_hz(tmp_path, cls, field: str) -> None:
    song = _song_with(cls)
    setattr(song.get_sample(1), field, 0)
    song.save_sample(1, str(tmp_path / "s.wav"))
    with wave.open(str(tmp_path / "s.wav")) as wav:
        assert wav.getframerate() == 8363


def test_mtm_wavs_load_and_save_at_8363_hz(tmp_path) -> None:
    path = str(tmp_path / "in.wav")
    with wave.open(path, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(8363)
        wav.writeframes(bytes(range(256)) * 4)
    song = MTMSong()
    idx, smp = song.load_sample(path)
    assert len(smp.waveform) == 1024                                 # not resampled: C-5 plays 8363 Hz
    assert song.get_sample_duration(idx) == pytest.approx(1024 / 8363, rel=1e-3)
    song.save_sample(idx, str(tmp_path / "out.wav"))
    with wave.open(str(tmp_path / "out.wav")) as wav:
        assert wav.getframerate() == 8363
    assert len(MODSong().load_sample(path)[1].waveform) == 1014     # MOD resamples to 8287 Hz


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
    s3m.get_sample(idx).c2spd = 500                                 # under 1024 Hz plays at 1024 Hz
    assert s3m.get_sample_duration(idx) == pytest.approx(16000 / 1024)

    it = ITSong()
    idx = it.load_sample_from_raw(bytes(22050), 1)
    it.set_sample_rate(idx, 22050)
    assert it.get_sample_duration(idx) == pytest.approx(1.0)
    assert it.get_sample_duration(idx, 'C-4') == pytest.approx(2.0)
    it.get_sample(idx).c5speed = 0
    assert it.get_sample_duration(idx) == pytest.approx(22050 / 8363)
    it.get_sample(idx).c5speed = 100                                # under 256 Hz plays at 256 Hz
    assert it.get_sample_duration(idx) == pytest.approx(22050 / 256)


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
    song.set_sample_loop(idx, 99, 1)                                 # a 1-frame loop at the end is valid
    song.validate_sample_loop(idx)
    smp.repeat_point, smp.repeat_len = 0, 1                          # ends before frame 2: S3M ignores it
    with pytest.raises(ValueError, match="before frame 2"):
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

    smp.repeat_point, smp.repeat_len = 150, 10                       # starts past the end: S3M plays the last frame
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == (99, 1) and smp.flags & 1
    smp.repeat_point, smp.repeat_len = 0, 1                          # does not play: turned off
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == (0, 0) and not smp.flags & 1
    smp.repeat_point, smp.repeat_len = -3, 5                         # negatives become 0
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == (0, 5)
    with pytest.raises(ValueError, match="mode"):
        song.sanitize_samples(mode="strict")


@pytest.mark.parametrize("cls, s3m_rules", [(STXSong, True), (STMSong, False), (Composer669Song, False),
                                             (PTMSong, False), (FARSong, False), (ULTSong, False)])
def test_loop_rules_of_the_formats_sharing_s3m_helpers(cls, s3m_rules: bool) -> None:
    song = cls()
    idx = song.load_sample_from_raw(bytes(100), 1)
    smp = song.get_sample(idx)
    smp.repeat_point, smp.repeat_len = 0, 1
    if s3m_rules:
        with pytest.raises(ValueError, match="before frame 2"):
            song.validate_sample_loop(idx)
    else:
        song.validate_sample_loop(idx)                               # STM and 669 play it
    smp.repeat_point, smp.repeat_len = 150, 10
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == ((99, 1) if s3m_rules else (0, 0))
    smp.repeat_point, smp.repeat_len = 90, 20
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len) == (90, 10)
    song.validate_samples()


def test_copy_samples_skips_adlib_slots_and_refuses_before_copying() -> None:
    src = S3MSong()
    src.load_sample_from_raw(bytes(10), 1, name="a")
    adlib = S3MSample()
    adlib.instrument_type, adlib.name = 2, "fm"
    src.samples[1] = adlib
    dst = S3MSong()
    dst_adlib = S3MSample()
    dst_adlib.instrument_type, dst_adlib.name = 2, "keep"
    dst.samples[0] = dst_adlib
    assert dst.copy_samples_from(src, [1, 2]) == [2, 3]              # slot 1 holds an Adlib instrument
    assert [dst.get_sample(i).name for i in (1, 2, 3)] == ["keep", "a", "fm"]

    before = [dst.get_sample(i).name for i in range(1, 6)]
    with pytest.raises(ValueError, match="Source sample 3 is empty"):
        dst.copy_samples_from(src, [1, 3])
    full = S3MSong()
    for i in range(1, full.MAX_SAMPLES):
        full.load_sample_from_raw(bytes(2), 1)
    with pytest.raises(ValueError, match="2 samples to copy, but only 1 free slots"):
        full.copy_samples_from(src, [1, 2])
    assert [dst.get_sample(i).name for i in range(1, 6)] == before   # nothing copied
    assert len(full.get_sample(full.MAX_SAMPLES).waveform) == 0
    assert dst.copy_sample_from(src, 1) == 4                         # single copies skip Adlib too
