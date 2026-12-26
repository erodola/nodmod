"""numpy integers (and 0-d integer arrays) stand for the ints they hold: arithmetic is done on Python ints,
and what is stored is an ``int``."""
from __future__ import annotations

import io

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)
from nodmod.effects import encode_mod_effect, merge_xy, split_xy
from nodmod.types import EnvelopePoint

np = pytest.importorskip("numpy")

ALL = [AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong,
       MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong]
KINDS = [np.int8, np.uint8, np.int64, np.array]


def _song(cls):
    song = cls()
    while len(song.pattern_seq) < 2:
        song.add_pattern()
    return song


def _cells(song) -> list:
    return [[(c.period, c.instrument_idx, c.effect, getattr(c, 'effect2', None), getattr(c, 'vol_cmd', None),
              getattr(c, 'vol_val', None)) for c in channel] for pat in song.patterns for channel in pat.data]


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: getattr(k, '__name__', 'array'))
def test_xy_helpers_return_ints_without_overflow(kind) -> None:
    assert merge_xy(kind(15), kind(15)) == 255 and type(merge_xy(kind(15), kind(15))) is int
    assert split_xy(kind(127)) == (7, 15) and all(type(x) is int for x in split_xy(kind(127)))
    assert encode_mod_effect('A', kind(127)) == 'A7F'


@pytest.mark.parametrize("kind", KINDS)
def test_xm_volume_parameter_stored_as_python_int(kind) -> None:
    song = XMSong()
    song.set_note(0, 0, 0, 1, "C-4", vol_cmd="v", vol_val=kind(64))
    value = song.get_note_raw(0, 0, 0).vol_val
    assert value == 64 and type(value) is int
    song.to_bytes()


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("kind", KINDS, ids=lambda k: getattr(k, '__name__', 'array'))
def test_effect_helpers_take_numpy_ints_as_ints(cls, kind) -> None:
    calls = [('set_volume_slide', (15,)), ('set_volume_slide', (-15,)), ('set_vibrato', (15, 15)),
             ('set_tone_portamento', (127,)), ('set_sample_offset', (127,))]
    for name, values in calls:
        if kind is np.uint8 and min(values) < 0:
            continue
        expected, got = _song(cls), _song(cls)
        try:
            getattr(expected, name)(0, 1, 2, *values)
        except (ValueError, NotImplementedError, AttributeError):
            continue
        getattr(got, name)(kind(0), kind(1), kind(2), *(kind(v) for v in values))
        assert _cells(got) == _cells(expected), name


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_zero_d_arrays_are_indexes(cls) -> None:
    song = _song(cls)
    song.set_note(np.array(0), np.array(1), np.array(2), np.array(1), 'C-5')
    assert song.get_note(np.array(0), np.array(2), np.array(1)).period == 'C-5'
    song.clear_channel(np.array(1))
    assert song.get_note(0, 2, 1).period == ''
    song.add_to_sequence(np.array(0))
    song.set_sequence([np.int64(0), np.array(1), np.uint8(0)])
    assert [type(x) for x in song.pattern_seq] == [int, int, int]
    with pytest.raises(TypeError, match=r"Invalid row index array\(True\) \(expected an int\)\."):
        song.set_note(0, 1, np.array(True), 1, 'C-5')
    with pytest.raises(TypeError, match=r"Invalid channel index array\(\[1\]\) \(expected an int\)\."):
        song.clear_channel(np.array([1]))


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_transpose_checks_each_channel_row_and_instrument(cls) -> None:
    song = _song(cls)
    song.set_note(0, 1, 2, 1, 'C-5')
    with pytest.raises(TypeError, match=r"Invalid channel index True \(expected an int\)\."):
        song.transpose(1, channels=[True])
    with pytest.raises(TypeError, match=r"Invalid row index 2\.0 \(expected an int\)\."):
        song.transpose(1, rows=[2.0])
    with pytest.raises(TypeError, match=r"Invalid instrument number False \(expected an int\)\."):
        song.transpose(1, instruments=[False])
    assert song.get_note(0, 2, 1).period == 'C-5'
    assert song.transpose(1, channels=[np.int64(1)], rows=range(64)) == 1
    assert song.get_note(0, 2, 1).period == 'C#5'


def test_xm_envelope_points_from_numpy_save() -> None:
    song = XMSong()
    inst = song.new_instrument()
    song.set_volume_envelope(inst, [EnvelopePoint(np.int64(0), np.int8(64)), (np.uint8(10), np.int64(32))],
                             sustain=np.int64(1), loop=(np.int64(0), np.int64(1)))
    i = song.instruments[inst - 1]
    assert all(type(v) is int for p in i.volume_envelope for v in (p.frame, p.value))
    assert type(i.volume_sustain_point) is int and type(i.volume_loop_end) is int
    song.to_bytes()


def test_it_envelope_ticks_are_stepped_as_ints() -> None:
    song = ITSong()
    inst = song.new_instrument()
    song.set_volume_envelope(inst, [(np.int8(0), np.int8(64)), (np.int8(100), np.int8(0)),
                                    (np.uint8(250), np.uint8(32))])
    song.to_bytes()


def test_mptm_swing_factors_are_ints() -> None:
    song = MPTMSong()
    song.set_tempo_swing([np.int64(0x1000000), np.uint32(0x1000000)])
    assert all(type(f) is int for f in song.tempo_swing)
    song.to_bytes()


@pytest.mark.parametrize("value", [125.0, 125.5, True])
def test_xm_default_tempo_and_speed_refuse_non_ints(value) -> None:
    song = XMSong()
    with pytest.raises(ValueError, match=r"Invalid default tempo"):
        song.set_default_tempo(value)
    with pytest.raises(ValueError, match=r"Invalid default speed"):
        song.set_default_speed(value / 20 if value is not True else value)
    song.set_default_tempo(np.int64(140))
    song.set_default_speed(np.array(5))
    assert (type(song.default_tempo), type(song.default_speed)) == (int, int)
    data = song.to_bytes()
    reloaded = XMSong()
    reloaded.load(io.BytesIO(data))
    assert (reloaded.default_tempo, reloaded.default_speed) == (140, 5)
