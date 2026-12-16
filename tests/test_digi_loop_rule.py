"""DIGI's loop rule, XM envelope edits (#330), and loops running past the sample's end at save (v1.3.1)."""

from __future__ import annotations

import io
import struct

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong,
                    _iff8svx)


# ---- #330: the DIGI loop rule ------------------------------------------------------------------------------

def _digi(loop_len: int) -> DIGISong:
    song = DIGISong()
    song.load_sample_from_raw([0.1] * 16, 1)
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len = 4, loop_len
    return song


@pytest.mark.parametrize('loop_len', [1, 2, 3])
def test_digi_short_loops_agree(loop_len: int) -> None:
    song = _digi(loop_len)
    assert song.get_sample_loop_type(1) == 'forward'
    data = song.to_bytes()
    assert struct.unpack_from('>I', data, 300)[0] == 4
    assert struct.unpack_from('>I', data, 424)[0] == loop_len
    out = io.BytesIO()
    song.save_sample(1, out, file_format='8svx')
    svx = _iff8svx.read(out.getvalue())
    assert (svx.loop_start, svx.loop_length) == (4, loop_len)
    again = DIGISong()
    again.load(io.BytesIO(data))
    assert (again.get_sample(1).repeat_point, again.get_sample(1).repeat_len) == (4, loop_len)


def test_digi_no_loop() -> None:
    song = _digi(0)
    assert song.get_sample_loop_type(1) == 'none'
    assert struct.unpack_from('>I', song.to_bytes(), 424)[0] == 0


def test_mod_two_frame_loop_is_still_no_loop() -> None:
    song = MODSong()
    song.load_sample_from_raw([0.1] * 16, 1)
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len = 4, 2
    assert song.get_sample_loop_type(1) == 'none'


# ---- #330: XM clear_* report the change --------------------------------------------------------------------

@pytest.mark.parametrize('call', [
    lambda s: s.clear_volume_envelope(1), lambda s: s.clear_panning_envelope(1),
    lambda s: s.clear_envelope(1, 'volume'), lambda s: s.clear_envelope(1, 'panning'),
    lambda s: s.set_volume_envelope(1, [(0, 64), (4, 0)]), lambda s: s.set_panning_envelope(1, [(0, 32)]),
])
def test_xm_envelope_edits_call_on_mutation(call, monkeypatch) -> None:
    song = XMSong()
    song.new_instrument()
    calls = []
    monkeypatch.setattr(song, '_on_mutation', lambda: calls.append(1))
    call(song)
    assert calls


# ---- a loop starting at or past the end plays as no loop (v1.3.1 audit) --------------------------------

_ONE_INDEX = [DIGISong, MODSong, MTMSong, OKTSong, SFXSong, STPSong, S3MSong, STMSong, STXSong, Composer669Song,
              PTMSong, FARSong, ULTSong, ITSong, MPTMSong, DBMSong, MEDSong]
_TWO_INDICES = [XMSong, IMFSong, MDLSong, AMSSong]


@pytest.mark.parametrize(('cls', 'addr'), [(cls, (1,)) for cls in _ONE_INDEX] + [(cls, (1, 1)) for cls in _TWO_INDICES],
                         ids=lambda v: getattr(v, '__name__', ''))
@pytest.mark.parametrize('start', [16, 20])
def test_loop_past_the_end_is_none(cls, addr, start: int) -> None:
    song = cls()
    if len(addr) == 2:
        song.new_instrument()
    song.load_sample_from_raw(*addr[:-1], [0.1] * 16, 1)
    song.set_sample_loop(*addr, 0, 8)
    assert song.get_sample_loop_type(*addr) == 'forward'
    smp = song.get_sample(*addr)
    smp.repeat_point = start
    assert song.get_sample_loop_type(*addr) == 'none'
    out = io.BytesIO()
    song.save_sample(*addr, out, file_format='8svx')
    assert _iff8svx.read(out.getvalue()).loop_length == 0
    smp.repeat_point = 14 if cls is MEDSong else 15   # MED cuts the loop at the end: 1 frame is none
    assert song.get_sample_loop_type(*addr) == 'forward'


def test_digi_loop_past_the_end_is_not_saved() -> None:
    song = _digi(8)
    song.get_sample(1).repeat_point = 16
    assert song.get_sample_loop_type(1) == 'none'
    assert struct.unpack_from('>I', song.to_bytes(), 424)[0] == 0


def test_opl_sample_loop_is_not_checked_against_frames() -> None:
    song = ITSong()
    song.load_sample_from_raw([0.1] * 16, 1)
    song.set_sample_loop(1, 0, 8)
    smp = song.get_sample(1)
    smp.waveform, smp.opl_patch = smp.waveform[:0], bytes(12)      # an FM patch: no frames
    assert song.get_sample_loop_type(1) == 'forward'


# ---- a loop starting inside the sample but running past its end (follow-up to #328) -------------------------
# These writers store no such loop: save refuses it, naming the sample, where it dropped or cut it silently
# while get_sample_loop_type said 'forward'.

_STORE_NO_LOOP_PAST_THE_END = [DIGISong, MTMSong, Composer669Song, OKTSong, SFXSong, STMSong]


def _looped(cls):
    song = cls()
    song.load_sample_from_raw([0.1] * 64, 1)
    song.set_sample_loop(1, 8, 32)
    return song


@pytest.mark.parametrize('cls', _STORE_NO_LOOP_PAST_THE_END, ids=lambda c: c.__name__)
@pytest.mark.parametrize('length', [58, 1000, 10**12])
def test_loop_running_past_the_end_is_refused(cls, length: int) -> None:
    song = _looped(cls)
    song.get_sample(1).repeat_len = length
    assert song.get_sample_loop_type(1) == 'forward'
    with pytest.raises(ValueError, match=rf"^Sample 1 loop \(8, {length}\) runs past the sample's end \(64 frames\)\.$"):
        song.to_bytes()


@pytest.mark.parametrize('cls', _STORE_NO_LOOP_PAST_THE_END, ids=lambda c: c.__name__)
def test_loop_ending_at_the_end_is_saved(cls) -> None:
    song = _looped(cls)
    song.get_sample(1).repeat_len = 56
    back = cls()
    back.load(io.BytesIO(song.to_bytes()))
    smp = back.get_sample(1)
    assert (smp.repeat_point, smp.repeat_len) == (8, 56)
    assert back.get_sample_loop_type(1) == 'forward'


@pytest.mark.parametrize('cls', _STORE_NO_LOOP_PAST_THE_END, ids=lambda c: c.__name__)
@pytest.mark.parametrize(('start', 'length'), [(64, 10**12), (10**12, 10**12), (8, 0), (8, -5), (10**12, -5)])
def test_loop_that_is_none_is_still_dropped(cls, start: int, length: int) -> None:
    song = _looped(cls)
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len = start, length
    assert song.get_sample_loop_type(1) == 'none'
    back = cls()
    back.load(io.BytesIO(song.to_bytes()))
    assert back.get_sample_loop_type(1) == 'none'


@pytest.mark.parametrize('cls', [DIGISong, OKTSong], ids=lambda c: c.__name__)
def test_loaded_loop_past_shortened_data_is_refused(cls) -> None:
    song = _looped(cls)
    loaded = cls()
    loaded.load(io.BytesIO(song.to_bytes()))
    assert loaded.to_bytes() == song.to_bytes()
    smp = loaded.get_sample(1)
    smp.waveform = smp.waveform[:32]          # the loaded loop (8, 32) now runs past the end
    with pytest.raises(ValueError, match=r"^Sample 1 loop \(8, 32\) runs past the sample's end \(32 frames\)\.$"):
        loaded.to_bytes()
