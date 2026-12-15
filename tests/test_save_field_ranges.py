"""#328: a sample value a file field cannot hold makes ``save()`` / ``to_bytes()`` raise a ValueError naming
the sample (and its instrument where the format has them), never a raw ``struct.error`` / ``OverflowError``,
and before anything is written; ``validate_samples`` is not needed for it."""
from __future__ import annotations

import io
import pickle
import re
import warnings

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)

ALL = [AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong,
       MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong]
NESTED = [XMSong, IMFSong, MDLSong, AMSSong]                    # samples addressed as (instrument, sample)
FIELDS = ('repeat_point', 'repeat_len', 'sustain_loop_start', 'sustain_loop_len', 'c2spd', 'c5speed', 'rate',
          'volume', 'finetune', 'panning', 'relative_note', 'global_volume', 'flags', 'loop_type', 'dsk')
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


# v1.3.1 follow-ups: values the writers masked or clamped silently -------------------------------------

@pytest.mark.parametrize("cls, field, value", [
    (ITSong, 'panning', 65), (ITSong, 'panning', 128), (ITSong, 'panning', -1), (MPTMSong, 'panning', 200),
    (MODSong, 'finetune', 16), (MODSong, 'finetune', 0x37), (MODSong, 'finetune', -8),
    (XMSong, 'loop_type', 4), (XMSong, 'loop_type', -1),
    (S3MSong, 'dsk', 256), (S3MSong, 'dsk', -1), (STXSong, 'dsk', 300),
    (S3MSong, 'volume', -1), (MTMSong, 'volume', -1), (DIGISong, 'volume', -1), (STMSong, 'volume', -1),
    (OKTSong, 'volume', -1), (SFXSong, 'volume', -1),
])
def test_writers_refuse_what_they_masked_or_clamped(cls, field, value) -> None:
    song, smp = _song_with_looped_sample(cls)
    setattr(smp, field, value)
    assert _save_outcome(song) is not None


def test_it_instrument_panning_past_64_is_refused() -> None:
    song = ITSong()
    inst = song.new_instrument()
    song.instruments[inst - 1].panning = 100
    with pytest.raises(ValueError, match=rf"Instrument {inst} panning 100 does not fit the file \(expected 0-64\)"):
        song.to_bytes()


def test_it_panning_64_and_xm_loop_type_3_still_save() -> None:
    song, smp = _song_with_looped_sample(ITSong)
    smp.panning = 64
    song.to_bytes()
    song, smp = _song_with_looped_sample(XMSong)
    smp.loop_type = 3                       # what a file's two loop bits can hold, kept as loaded
    song.to_bytes()


@pytest.mark.parametrize("cls", [S3MSong, STXSong, MTMSong, DIGISong, STMSong, OKTSong, SFXSong, MODSong])
def test_volume_past_64_is_saved_as_64_with_a_warning(cls) -> None:
    song, smp = _song_with_looped_sample(cls)
    smp.volume = 80
    with pytest.warns(UserWarning, match=r"Truncating max sample volume from 80 to 64\."):
        data = song.to_bytes()
    reloaded = cls()
    reloaded.load(io.BytesIO(data))
    assert reloaded.get_sample(1).volume == 64


# Loaded values: a value the file stores is saved again as stored while it is unchanged -------------

def _it_file_with_panning(value: int) -> bytes:
    """An IT file whose one sample and one instrument store a default panning of ``value`` (0-127)."""
    song = ITSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(bytes(32), 1)
    song.instruments[inst - 1].use_panning = True
    song.get_sample(1).use_panning = True
    data = bytearray(song.to_bytes())
    smp_at, inst_at = data.index(b'IMPS'), data.index(b'IMPI')
    data[smp_at + 0x2F] = 0x80 | value
    data[inst_at + 0x19] = value
    return bytes(data)


def test_it_panning_past_64_from_the_file_saves_untouched() -> None:
    data = _it_file_with_panning(100)
    song = ITSong()
    song.load(io.BytesIO(data))
    assert song.get_sample(1).panning == 100 and song.instruments[0].panning == 100
    assert song.to_bytes() == data


@pytest.mark.parametrize("where", ['sample', 'instrument'])
def test_it_panning_past_64_set_by_the_user_is_refused(where) -> None:
    song = ITSong()
    song.load(io.BytesIO(_it_file_with_panning(40)))
    target = song.get_sample(1) if where == 'sample' else song.instruments[0]
    target.panning = 100
    with pytest.raises(ValueError, match=r"(Sample|Instrument) 1 panning 100 does not fit the file \(expected 0-64\)"):
        song.to_bytes()


def test_it_panning_from_the_file_changed_to_another_bad_value_is_refused() -> None:
    song = ITSong()
    song.load(io.BytesIO(_it_file_with_panning(100)))
    song.get_sample(1).panning = 101
    with pytest.raises(ValueError, match=r"Sample 1 panning 101"):
        song.to_bytes()
    song.get_sample(1).panning = 32
    song.to_bytes()


@pytest.mark.parametrize("value", [16, 0x37, -1])
def test_sfx_finetune_outside_the_nibble_is_refused(value) -> None:
    song, smp = _song_with_looped_sample(SFXSong)
    smp.finetune = value
    with pytest.raises(ValueError, match=rf"Sample 1 finetune {value} does not fit the file \(expected 0-15\)"):
        song.to_bytes()


def test_s3m_volume_past_64_from_the_file_saves_untouched_without_a_warning() -> None:
    song, smp = _song_with_looped_sample(S3MSong)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        data = bytearray(song.to_bytes())
    at = data.index(b'SCRS') - 76          # the instrument header of sample 1
    data[at + 28] = 80
    loaded = S3MSong()
    loaded.load(io.BytesIO(bytes(data)))
    assert loaded.get_sample(1).volume == 80
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert loaded.to_bytes() == bytes(data)
    loaded.get_sample(1).volume = 81
    with pytest.warns(UserWarning, match=r"Truncating max sample volume from 81 to 64\."):
        loaded.to_bytes()


# Songs pickled before 1.3.1 hold no ``_stored_panning``: a panning past 64 one of them holds came from a file.

def _as_pickled_before_1_3_1(song: ITSong) -> ITSong:
    song = pickle.loads(pickle.dumps(song))
    for target in [*song.instruments, *(song.get_sample(i) for i in range(1, len(song.samples) + 1))]:
        del target.__dict__['_stored_panning']
    return pickle.loads(pickle.dumps(song))


@pytest.mark.parametrize("cls", [ITSong, MPTMSong])
def test_it_panning_past_64_in_a_song_pickled_before_1_3_1_saves_as_it_did(cls) -> None:
    data = _it_file_with_panning(100)
    song = cls()
    song.load(io.BytesIO(data))
    old = _as_pickled_before_1_3_1(song)
    assert old.get_sample(1).panning == 100 and old.instruments[0].panning == 100
    assert old.to_bytes() == song.to_bytes()
    old.get_sample(1).panning = 101          # changed since: refused, as in a song loaded by 1.3.1
    with pytest.raises(ValueError, match=r"Sample 1 panning 101"):
        old.to_bytes()


def test_it_panning_in_range_in_a_song_pickled_before_1_3_1_is_checked_as_usual() -> None:
    song = ITSong()
    song.load(io.BytesIO(_it_file_with_panning(40)))
    old = _as_pickled_before_1_3_1(song)
    assert old.get_sample(1)._stored_panning is None and old.instruments[0]._stored_panning is None
    old.instruments[0].panning = 100
    with pytest.raises(ValueError, match=r"Instrument 1 panning 100"):
        old.to_bytes()
