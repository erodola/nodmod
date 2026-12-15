"""DIGI's loop rule and XM envelope edits (#330, v1.3.1)."""

from __future__ import annotations

import io
import struct

import pytest

from nodmod import DIGISong, MODSong, XMSong, _iff8svx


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
