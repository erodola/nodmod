"""#328: a sample value a file field cannot hold makes ``save()`` / ``to_bytes()`` raise a ValueError naming
the sample (and its instrument where the format has them), never a raw ``struct.error`` / ``OverflowError``,
and before anything is written; ``validate_samples`` is not needed for it."""
from __future__ import annotations

import io
import re
import warnings

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)

ALL = [AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong,
       MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong]
NESTED = [XMSong, IMFSong, MDLSong, AMSSong]                    # samples addressed as (instrument, sample)
FIELDS = ('repeat_point', 'repeat_len', 'sustain_loop_start', 'sustain_loop_len', 'c2spd', 'c5speed', 'rate',
          'volume', 'finetune', 'panning', 'relative_note', 'global_volume', 'flags')
VALUES = (-1, -129, 256, 1 << 16, 1 << 31, 1 << 32, 10 ** 12)
NAMED = re.compile(r"(Instrument 1|[Ss]ample 1)\b")


def _song_with_looped_sample(cls, frames: int = 16):
    """A new song of ``cls`` with one looped sample, and the sample."""
    song = cls()
    if cls in NESTED:
        inst = song.new_instrument()
        addr: tuple = (inst, song.load_sample_from_raw(inst, [0.1] * frames, 1))
    elif cls is MEDSong:
        song.set_sample_pcm(1, bytes(frames))
        addr = (1,)
    else:
        idx = song.load_sample_from_raw([0.1] * frames, 1)
        addr = (idx[0] if isinstance(idx, tuple) else idx,)
    song.set_sample_loop(*addr, 0, 8)
    if cls in (ITSong, MPTMSong):
        song.set_sample_sustain_loop(*addr, 0, 8)
    return song, song.get_sample(*addr)


def _save_outcome(song) -> str | None:
    """None when the song saves; the error text when it refuses with a ValueError naming the sample."""
    target = io.BytesIO()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.save(target)
    except ValueError as exc:
        assert NAMED.search(str(exc)), f"the error does not name the sample: {exc}"
        assert target.getvalue() == b'', "bytes were written before the error"
        return str(exc)
    return None


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_out_of_range_sample_fields_raise_a_named_value_error(cls) -> None:
    probe, _ = _song_with_looped_sample(cls)
    assert _save_outcome(probe) is None
    for field in FIELDS:
        for value in VALUES:
            song, smp = _song_with_looped_sample(cls)
            if not hasattr(smp, field) or isinstance(getattr(smp, field), bool):
                continue
            setattr(smp, field, value)
            try:
                _save_outcome(song)
            except AssertionError:
                raise
            except Exception as exc:     # struct.error, OverflowError, ... (#328)
                pytest.fail(f"{field} = {value}: {type(exc).__name__}: {exc}")


@pytest.mark.parametrize("cls, field, value", [
    (MODSong, 'repeat_point', 10 ** 12), (MODSong, 'repeat_point', -2), (MODSong, 'finetune', -1),
    (MODSong, 'volume', -1),
    (XMSong, 'repeat_point', -1), (XMSong, 'repeat_len', 1 << 32),
    (S3MSong, 'repeat_point', -1), (S3MSong, 'c2spd', -1), (STXSong, 'c2spd', 1 << 32),
    (ITSong, 'sustain_loop_start', -1), (ITSong, 'repeat_point', -1), (ITSong, 'c5speed', 1 << 32),
    (MPTMSong, 'sustain_loop_len', 1 << 32),
    (PTMSong, 'repeat_point', -1), (ULTSong, 'repeat_len', 1 << 32), (FARSong, 'repeat_point', -1),
    (IMFSong, 'repeat_point', -1), (STPSong, 'repeat_len', -1), (AMSSong, 'repeat_point', -1),
    (Composer669Song, 'repeat_point', -1), (DIGISong, 'repeat_point', -1), (MTMSong, 'repeat_point', -1),
    (SFXSong, 'repeat_point', -2), (STMSong, 'repeat_point', -1),
])
def test_writers_refuse_what_their_fields_cannot_hold(cls, field, value) -> None:
    song, smp = _song_with_looped_sample(cls)
    setattr(smp, field, value)
    assert _save_outcome(song) is not None


def test_it_negative_sustain_loop_start_from_the_ticket() -> None:
    s = ITSong()
    i = s.load_sample_from_raw(bytes(32), 1)
    smp = s.get_sample(i)
    smp.sustain_loop_start, smp.sustain_loop_len, smp.sustain_loop_type = -1, 4, 1
    with pytest.raises(ValueError, match=r"Sample 1 sustain loop start -1"):
        s.to_bytes()


def test_xm_error_names_instrument_and_sample() -> None:
    song, smp = _song_with_looped_sample(XMSong)
    smp.repeat_point = -1
    with pytest.raises(ValueError, match=r"Instrument 1 sample 1 loop start -1"):
        song.to_bytes()
