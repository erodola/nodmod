"""Envelope setters of IT, MPTM, IMF, DBM, MDL and AMS (#329, v1.3.1)."""

from __future__ import annotations

import io

import pytest

from nodmod import AMSSong, DBMSong, IMFSong, ITSong, MDLSong, MPTMSong
from nodmod.types import EnvelopePoint

_POINTS = [(0, 10), (5, 20), (10, 0)]


def _it(cls=ITSong):
    song = cls()
    song.new_instrument()
    return song


def _with_instrument(cls):
    song = cls()
    song.new_instrument()
    if cls is AMSSong:      # (an AMS instrument without samples stores no envelopes)
        song.load_sample_from_raw(1, [0.1] * 16, 1)
    return song


# ---- #329 item 1: IT/MPTM float sustain and loop indices ------------------------------------------

@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('kw', [{'loop': (0.0, 1.0)}, {'sustain': (0.0, 1.0)}, {'sustain': (True, True)},
                                {'loop': ('0', '1')}, {'loop': (0, 1.0)}])
def test_it_non_int_mark_pairs_are_refused(cls, kw) -> None:
    song = _it(cls)
    with pytest.raises(ValueError, match="expected a \\(first, last\\) pair of point indices 0-1"):
        song.set_volume_envelope(1, [(0, 1), (2, 1)], **kw)
    song.to_bytes()     # nothing was stored, so the save works


@pytest.mark.parametrize('kw', [{'loop': True}, {'sustain': False}])
def test_it_bool_marks_stay_type_errors(kw) -> None:
    with pytest.raises(TypeError):
        _it().set_volume_envelope(1, [(0, 1), (2, 1)], **kw)


# ---- #329 item 2: IT/MPTM refuse string, float and bool points ----------------------------------------

@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize(('points', 'message'), [
    ([('0', 1), (2.7, '5')], "Invalid envelope tick '0' (expected an int)."),
    ([(0, 1), (2.7, 5)], "Invalid envelope tick 2.7 (expected an int)."),
    ([(0, 1.0), (2, 5)], "Invalid volume envelope value 1.0 (expected 0-64)."),
    ([(0, True), (2, 5)], "Invalid volume envelope value True (expected 0-64)."),
    ([(False, 1), (2, 5)], "Invalid envelope tick False (expected an int)."),
])
def test_it_non_int_points_are_refused(cls, points, message) -> None:
    song = _it(cls)
    with pytest.raises(ValueError) as info:
        song.set_volume_envelope(1, points)
    assert str(info.value) == message
    assert song.get_instrument(1).volume_envelope.nodes == []


def test_it_takes_envelope_points() -> None:
    song = _it()
    song.set_volume_envelope(1, [EnvelopePoint(0, 10), EnvelopePoint(5, 20)])
    assert song.get_instrument(1).volume_envelope.nodes == [(0, 10), (5, 20)]


# ---- #329 item 3: MDL marks on an envelope without points ---------------------------------------------

@pytest.mark.parametrize('kw', [{'sustain': 0}, {'loop': (0, 0)}])
def test_mdl_marks_without_points_are_refused(kw) -> None:
    song = _with_instrument(MDLSong)
    with pytest.raises(ValueError, match="An envelope without points has no sustain or loop point."):
        song.set_volume_envelope(1, [], **kw)
    assert song.set_volume_envelope(1, []) == 0     # without marks it is still taken


# ---- numpy ints are ints -----------------------------------------------------------------------------

@pytest.mark.parametrize(('cls', 'kw'), [
    (ITSong, {'sustain': 1, 'loop': (0, 2)}), (MPTMSong, {'sustain': (1, 1), 'loop': (0, 2)}),
    (IMFSong, {'sustain': 1, 'loop': (0, 2)}), (DBMSong, {'sustain': 1, 'sustain2': 2, 'loop': (0, 2)}),
    (MDLSong, {'sustain': 1, 'loop': (0, 2)}), (AMSSong, {'sustain': 1, 'loop': (0, 2)}),
])
def test_numpy_ints_are_taken(cls, kw) -> None:
    np = pytest.importorskip('numpy')
    song = _with_instrument(cls)
    points = [(np.int64(t), np.int16(v)) for t, v in _POINTS]
    numpy_kw = {key: (tuple(np.int32(i) for i in value) if isinstance(value, tuple) else np.uint8(value))
                for key, value in kw.items()}
    song.set_volume_envelope(1, points, **numpy_kw)
    plain = _with_instrument(cls)
    plain.set_volume_envelope(1, _POINTS, **kw)
    assert song.to_bytes() == plain.to_bytes()


# ---- #329 item 4: equal ticks -------------------------------------------------------------------------

_EQUAL = [(0, 10), (5, 20), (5, 0)]


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, IMFSong, DBMSong, AMSSong])
def test_equal_ticks_are_taken_where_files_keep_them(cls) -> None:
    song = _with_instrument(cls)
    song.set_volume_envelope(1, _EQUAL)
    assert song.get_instrument(1).volume_envelope.nodes == _EQUAL
    again = cls()
    again.load(io.BytesIO(song.to_bytes()))
    assert again.get_instrument(1).volume_envelope.nodes == _EQUAL
    with pytest.raises(ValueError, match="must not decrease"):
        song.set_volume_envelope(1, [(0, 10), (5, 20), (4, 0)])


def test_mdl_still_refuses_equal_ticks() -> None:
    """MDL files store each point's distance from the one before, and a distance of 0 ends the envelope."""
    with pytest.raises(ValueError, match="must increase"):
        _with_instrument(MDLSong).set_volume_envelope(1, _EQUAL)


# ---- #329 item 5: setting the values an envelope has keeps it as loaded ------------------------------------

def _loaded_it(cls=ITSong):
    song = _it(cls)
    song.set_volume_envelope(1, _POINTS, sustain=1, carry=True)
    env = song.get_instrument(1).volume_envelope
    env._flags_extra, env._reserved = 0x30, 0x5A          # as a file may store them
    env.loop_start, env.loop_end = 2, 1                   # loop off: stored, not used
    loaded = cls()
    loaded.load(io.BytesIO(song.to_bytes()))
    return loaded


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_it_unchanged_envelope_keeps_its_stored_bits(cls) -> None:
    song = _loaded_it(cls)
    before = song.to_bytes()
    env = song.get_instrument(1).volume_envelope
    assert (env._flags_extra, env._reserved) == (0x30, 0x5A)
    song.set_volume_envelope(1, list(env.nodes), sustain=(1, 1), carry=True)
    song.set_volume_envelope(1, list(env.nodes), sustain=1, carry=True)
    assert song.to_bytes() == before
    song.set_volume_envelope(1, list(env.nodes), sustain=1, carry=False)      # changed: written clean
    env = song.get_instrument(1).volume_envelope
    assert (env._flags_extra, env._reserved, env.loop_start, env.loop_end) == (0, 0, 0, 0)


def _unchanged_kw(cls, env) -> dict:
    kw = {'sustain': env.sustain_point if env.sustain else None,
          'loop': (env.loop_start, env.loop_end) if env.loop else None, 'enabled': env.enabled}
    if cls is DBMSong:
        kw['sustain2'] = env.sustain2_point if env.sustain2 else None
    if cls is AMSSong:
        kw.update(break_loop=env.break_loop, curves=list(env.curves))
    return kw


@pytest.mark.parametrize('cls', [IMFSong, DBMSong, AMSSong])
def test_unchanged_envelope_is_kept_as_loaded(cls) -> None:
    song = _with_instrument(cls)
    song.set_volume_envelope(1, _POINTS, sustain=1)
    env = song.get_instrument(1).volume_envelope
    env.loop_start, env.loop_end = 2, 0                    # loop off: stored, not used
    loaded = cls()
    loaded.load(io.BytesIO(song.to_bytes()))
    before = loaded.to_bytes()
    env = loaded.get_instrument(1).volume_envelope
    loaded.set_volume_envelope(1, list(env.nodes), **_unchanged_kw(cls, env))
    assert loaded.get_instrument(1).volume_envelope is env
    assert loaded.to_bytes() == before


def test_mdl_unchanged_table_is_kept_as_loaded() -> None:
    song = _with_instrument(MDLSong)
    song.load_sample_from_raw(1, [0.1] * 16, 1)
    number = song.set_volume_envelope(1, _POINTS, sustain=1)
    song.volume_envelopes[number].loop_start = 2         # loop off: stored, not used
    loaded = MDLSong()
    loaded.load(io.BytesIO(song.to_bytes()))
    before = loaded.to_bytes()
    env = loaded.volume_envelopes[number]
    assert loaded.set_volume_envelope(1, list(env.nodes), sustain=1) == number
    assert loaded.set_volume_envelope(1, list(env.nodes), sustain=1, number=number) == number
    assert loaded.volume_envelopes[number] is env
    assert loaded.to_bytes() == before


def test_unchanged_envelope_with_marks_the_setters_refuse() -> None:
    """A file's loop the setters cannot take (first after last) can still be set back unchanged."""
    song = _with_instrument(IMFSong)
    song.set_volume_envelope(1, _POINTS, loop=(1, 2))
    env = song.get_instrument(1).volume_envelope
    env.loop_start, env.loop_end = 2, 1
    song.set_volume_envelope(1, _POINTS, loop=(2, 1))
    assert song.get_instrument(1).volume_envelope is env
    with pytest.raises(ValueError, match="Invalid loop"):
        song.set_volume_envelope(1, _POINTS[:2] + [(11, 0)], loop=(2, 1))


def test_an_envelope_without_points_follows_the_rules_once_changed() -> None:
    """IT envelopes need points: an empty one given other values is refused."""
    song = _it()
    song.set_volume_envelope(1, [], enabled=False)          # the values it has (a new song's): kept
    for kw in ({}, {'carry': True}, {'sustain': 0}):
        with pytest.raises(ValueError, match="1-25 points"):
            song.set_volume_envelope(1, [], enabled=not kw, **kw)


# ---- envelopes without points, as files store them -----------------------------------------------------

@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_it_unchanged_empty_envelope_keeps_its_stored_bits(cls) -> None:
    song = _it(cls)
    song.set_volume_envelope(1, [(0, 1)])
    env = song.get_instrument(1).volume_envelope
    env.nodes, env.enabled, env.sustain_loop = [], True, True      # a file's envelope without points
    env.sustain_start, env.sustain_end, env._flags_extra, env._reserved = 1, 2, 0x40, 0x11
    loaded = cls()
    loaded.load(io.BytesIO(song.to_bytes()))
    before = loaded.to_bytes()
    env = loaded.get_instrument(1).volume_envelope
    assert env.nodes == [] and env._flags_extra == 0x40
    loaded.set_volume_envelope(1, [], sustain=(1, 2), enabled=True)
    assert loaded.get_instrument(1).volume_envelope is env
    assert loaded.to_bytes() == before
    with pytest.raises(ValueError, match="1-25 points"):
        loaded.set_volume_envelope(1, [], enabled=True)


@pytest.mark.parametrize('cls', [IMFSong, AMSSong])
def test_unchanged_empty_envelope_is_kept_as_loaded(cls) -> None:
    song = _with_instrument(cls)
    env = song.get_instrument(1).volume_envelope
    env.sustain_point, env.loop_start, env.loop_end = 3, 2, 5      # stored, with no points to use them
    loaded = cls()
    loaded.load(io.BytesIO(song.to_bytes()))
    before = loaded.to_bytes()
    env = loaded.get_instrument(1).volume_envelope
    assert env.nodes == [] and env.loop_end == 5
    loaded.set_volume_envelope(1, [], **_unchanged_kw(cls, env))
    assert loaded.get_instrument(1).volume_envelope is env
    assert loaded.to_bytes() == before


def test_mdl_unchanged_empty_table_with_a_sustain_is_kept() -> None:
    song = _with_instrument(MDLSong)
    song.load_sample_from_raw(1, [0.1] * 16, 1)
    number = song.set_volume_envelope(1, [])
    table = song.volume_envelopes[number]
    table.sustain, table.sustain_point = True, 2             # a file's table without points
    song.set_volume_envelope(1, [], sustain=2)
    assert song.volume_envelopes[number] is table
    with pytest.raises(ValueError, match="An envelope without points has no sustain or loop point."):
        song.set_volume_envelope(1, [], sustain=1)


# ---- MDL reuses a table that plays the same ----------------------------------------------------------------

def test_mdl_reuses_a_loaded_table_that_plays_the_same() -> None:
    song = MDLSong()
    for _ in range(2):
        song.new_instrument()
        song.load_sample_from_raw(len(song.instruments), [0.1] * 16, 1)
    number = song.set_volume_envelope(1, _POINTS)
    song.volume_envelopes[number].sustain_point = 2          # sustain off: stored, not played
    song.volume_envelopes[number].loop_start = 1             # loop off: stored, not played
    loaded = MDLSong()
    loaded.load(io.BytesIO(song.to_bytes()))
    table = loaded.volume_envelopes[number]
    loaded.get_instrument(2).samples[0].volume_envelope = 7     # names no table
    before = loaded.to_bytes()
    assert loaded.set_volume_envelope(2, _POINTS) == number
    assert loaded.volume_envelopes[number] is table and len(loaded.volume_envelopes) == 1
    again = MDLSong()
    again.load(io.BytesIO(loaded.to_bytes()))
    kept = again.volume_envelopes[number]
    assert (kept.sustain_point, kept.loop_start) == (2, 1)     # the table's stored record is kept
    assert len(loaded.to_bytes()) == len(before)
    assert loaded.set_volume_envelope(2, _POINTS, sustain=1) != number    # plays differently: a new table
