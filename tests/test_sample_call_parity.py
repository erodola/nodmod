"""Additive API parity (#295 B10): ``list_samples``, ``get_sample_loop_type``, ``sanitize_samples`` and
``XMSong.clear_envelope`` where they were missing."""
from __future__ import annotations

import inspect

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)
from nodmod.types import Sample

ALL = [AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong,
       MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong]
NESTED = [XMSong, IMFSong, MDLSong, AMSSong]                    # samples addressed as (instrument, sample)
PINGPONG = [XMSong, ITSong, MPTMSong, IMFSong, MDLSong, AMSSong, DBMSong, PTMSong, ULTSong]


def _song_with_sample(cls, frames: int = 16):
    """A new song of ``cls`` with one sample of ``frames`` frames, and the sample's address."""
    song = cls()
    if cls in NESTED:
        inst = song.new_instrument()
        return song, (inst, song.load_sample_from_raw(inst, [0.1] * frames, 1))
    if cls is MEDSong:
        song.set_sample_pcm(1, bytes(frames))
        return song, (1,)
    idx = song.load_sample_from_raw([0.1] * frames, 1)
    return song, (idx[0] if isinstance(idx, tuple) else idx,)


def _params(func) -> list[tuple[str, object, object]]:
    return [(p.name, p.kind, p.default) for p in inspect.signature(func).parameters.values()]


# -- B10: get_sample_loop_type everywhere ----------------------------------------------------------------

@pytest.mark.parametrize("cls", ALL)
def test_get_sample_loop_type_takes_get_samples_address(cls) -> None:
    assert _params(cls.get_sample_loop_type) == _params(cls.get_sample)


@pytest.mark.parametrize("cls", ALL)
def test_get_sample_loop_type_follows_the_loop(cls) -> None:
    song, addr = _song_with_sample(cls)
    assert song.get_sample_loop_type(*addr) == 'none'
    song.set_sample_loop(*addr, 0, 8)
    assert song.get_sample_loop_type(*addr) == 'forward'
    if cls in PINGPONG:
        song.set_sample_loop(*addr, 0, 8, 'pingpong')
        assert song.get_sample_loop_type(*addr) == 'pingpong'
    song.set_sample_loop(*addr, 0, 0)
    assert song.get_sample_loop_type(*addr) == 'none'


@pytest.mark.parametrize("cls", [MODSong, MTMSong, OKTSong, SFXSong, STPSong])   # DIGI: see test_digi_loop_rule
def test_get_sample_loop_type_one_word_loop_is_none_in_the_protracker_family(cls) -> None:
    song, addr = _song_with_sample(cls)
    smp = song.get_sample(*addr)
    smp.repeat_point, smp.repeat_len = 0, 2            # how such files store "no loop"
    assert song.get_sample_loop_type(*addr) == 'none'
    smp.repeat_len = 6 if cls is MTMSong else 4        # MTM: a loop of 4 bytes or fewer is none
    assert song.get_sample_loop_type(*addr) == 'forward'


def test_it_get_sample_loop_type_ignores_the_sustain_loop() -> None:
    song, addr = _song_with_sample(ITSong)
    song.set_sample_sustain_loop(*addr, 0, 8, 'pingpong')
    assert song.get_sample_loop_type(*addr) == 'none'


# -- B10: list_samples ------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls", NESTED)
def test_list_samples_is_flat_in_iter_samples_order(cls) -> None:
    song, (inst1, _) = _song_with_sample(cls, 8)
    song.load_sample_from_raw(inst1, [0.2] * 4, 1)
    inst2 = song.new_instrument()
    song.load_sample_from_raw(inst2, [0.3] * 6, 1)
    listed = song.list_samples()
    expected = [song.get_sample(v.instrument_idx, v.instrument_sample_idx) for v in song.iter_samples()]
    assert len(listed) == 3
    assert all(a is b for a, b in zip(listed, expected, strict=True))
    listed.clear()                                      # a new list: the instruments keep their samples
    assert len(song.list_samples()) == 3


@pytest.mark.parametrize("cls", NESTED)
def test_list_samples_takes_no_arguments(cls) -> None:
    assert _params(cls.list_samples) == _params(ITSong.list_samples)
    assert cls().list_samples() == []


# -- B10: sanitize_samples on XM, IT and MPTM --------------------------------------------------------------

@pytest.mark.parametrize("cls", [XMSong, ITSong, MPTMSong])
def test_sanitize_samples_signature_matches_the_other_formats(cls) -> None:
    assert _params(cls.sanitize_samples) == _params(S3MSong.sanitize_samples) == _params(IMFSong.sanitize_samples)


@pytest.mark.parametrize("cls", [XMSong, ITSong, MPTMSong])
def test_sanitize_samples_makes_validate_samples_pass(cls) -> None:
    song, addr = _song_with_sample(cls, 16)
    smp = song.get_sample(*addr)
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_PINGPONG, 10, 20     # past the end
    with pytest.raises(ValueError):
        song.validate_samples()
    song.sanitize_samples()
    song.validate_samples()
    assert (smp.repeat_point, smp.repeat_len, smp.loop_type) == (10, 6, Sample.LOOP_PINGPONG)


@pytest.mark.parametrize("cls", [XMSong, ITSong, MPTMSong])
@pytest.mark.parametrize("start, length, expected", [
    (-3, 5, (0, 5, Sample.LOOP_FORWARD)),       # negative start becomes 0
    (20, 4, (0, 0, Sample.LOOP_NONE)),          # starts past the end: off
    (4, 0, (0, 0, Sample.LOOP_NONE)),           # empty: off
    (2, 8, (2, 8, Sample.LOOP_FORWARD)),        # valid: unchanged
])
def test_sanitize_samples_coerces(cls, start, length, expected) -> None:
    song, addr = _song_with_sample(cls, 16)
    smp = song.get_sample(*addr)
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_FORWARD, start, length
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len, smp.loop_type) == expected
    song.validate_samples()


@pytest.mark.parametrize("cls", [XMSong, ITSong, MPTMSong])
def test_sanitize_samples_leaves_loops_that_are_off(cls) -> None:
    song, addr = _song_with_sample(cls, 16)
    smp = song.get_sample(*addr)
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_NONE, 30, 40     # kept as stored
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len, smp.loop_type) == (30, 40, Sample.LOOP_NONE)


@pytest.mark.parametrize("cls", [ITSong, MPTMSong])
def test_it_sanitize_samples_fixes_the_sustain_loop(cls) -> None:
    song, addr = _song_with_sample(cls, 16)
    smp = song.get_sample(*addr)
    smp.sustain_loop_type, smp.sustain_loop_start, smp.sustain_loop_len = Sample.LOOP_FORWARD, 12, 10
    with pytest.raises(ValueError, match="Sustain loop"):
        song.validate_samples()
    song.sanitize_samples()
    song.validate_samples()
    assert (smp.sustain_loop_start, smp.sustain_loop_len) == (12, 4)


@pytest.mark.parametrize("cls", [XMSong, ITSong, MPTMSong])
def test_sanitize_samples_rejects_an_unknown_mode(cls) -> None:
    with pytest.raises(ValueError, match="sanitize mode"):
        cls().sanitize_samples(mode="strict")


# -- B10: XMSong.clear_envelope ----------------------------------------------------------------------------

def test_xm_clear_envelope_signature_matches_it() -> None:
    assert _params(XMSong.clear_envelope) == _params(ITSong.clear_envelope)


@pytest.mark.parametrize("kind", ["volume", "panning"])
def test_xm_clear_envelope(kind) -> None:
    song = XMSong()
    inst = song.new_instrument()
    getattr(song, f"set_{kind}_envelope")(inst, [(0, 64), (10, 32)], sustain=1, loop=(0, 1))
    other = song.copy()
    song.clear_envelope(inst, kind)
    getattr(other, f"clear_{kind}_envelope")(inst)
    cleared = song.get_instrument(inst)
    assert getattr(cleared, f"{kind}_envelope") == [] and getattr(cleared, f"{kind}_type") == 0
    assert song.diff(other) == other.diff(song) == []
    assert vars(cleared) == vars(other.get_instrument(inst))


def test_xm_clear_envelope_rejects_an_unknown_kind() -> None:
    song = XMSong()
    inst = song.new_instrument()
    with pytest.raises(ValueError, match="'pitch'"):
        song.clear_envelope(inst, 'pitch')
