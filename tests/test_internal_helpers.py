"""Shared private helpers (#193) give the results of the per-format code they replaced.

The ``_old_*`` functions are verbatim copies of the replaced code, kept here as the reference.
"""
from __future__ import annotations

import array
import itertools
import sys

import pytest

from nodmod._pcm_codec import le_pcm_bytes, pcm_from_le
from nodmod.song import _decode_padded


# --- Padded text (A3) -------------------------------------------------------------------------------------

def _old_it_s3m_decode_text(raw) -> str:      # ITSong, _ScreamTrackerSong and ULTSong ._decode_text
    return raw.split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' ')


def _old_mdl_decode_text(raw: bytes) -> str:  # mdlsong _decode_text
    return raw.split(b'\x00', 1)[0].decode('latin-1').rstrip(' ')


def _outcome(fn, *args):
    try:
        return 'value', fn(*args)
    except Exception as exc:                 # the same exception type and message
        return 'raise', type(exc), str(exc)


@pytest.mark.parametrize('raw', [b'', b'\x00', b'   ', b'abc', b'abc   ', b'abc\x00def', b'  abc  \x00xyz  ',
                                 b'a b \x00', b'tab\t ', b'\xff\xe9\x80\x00\xff', bytes(range(1, 256)),
                                 bytearray(b'name  \x00junk'), b'\x00name', memoryview(b'ab')])
def test_decode_padded_matches_the_per_format_decoders(raw) -> None:
    new = _outcome(_decode_padded, raw)
    assert new == _outcome(_old_it_s3m_decode_text, raw)
    assert new == _outcome(_old_mdl_decode_text, raw)


def test_decode_text_names_still_work() -> None:
    from nodmod import ITSong, MPTMSong, S3MSong, ULTSong
    from nodmod import mdlsong
    for decode in (ITSong._decode_text, MPTMSong._decode_text, S3MSong._decode_text, ULTSong._decode_text,
                   mdlsong._decode_text, ITSong()._decode_text, ULTSong()._decode_text):
        assert decode(b'name  \x00junk') == 'name'


# --- PCM (A2) ---------------------------------------------------------------------------------------------

def _old_mdl_ams_encode_pcm(waveform: array.array) -> bytes:      # mdlsong and amssong _encode_pcm
    if waveform.typecode == 'h':
        if sys.byteorder == 'little':
            return waveform.tobytes()     # already in the stored byte order
        pcm = array.array('h', waveform)
        pcm.byteswap()
        return pcm.tobytes()
    if waveform.typecode == 'b':
        return waveform.tobytes()
    return array.array('b', waveform).tobytes()


def _old_imf_decode_pcm(raw: bytes, wide: bool) -> array.array:  # imfsong _decode_pcm
    out = array.array('h' if wide else 'b')
    out.frombytes(raw[:len(raw) - len(raw) % 2] if wide else raw)
    if wide and sys.byteorder == 'big':
        out.byteswap()
    return out


def _old_imf_encode_pcm(waveform, wide: bool) -> bytes:           # imfsong _encode_pcm
    data = array.array('h' if wide else 'b', waveform)
    if wide and sys.byteorder == 'big':
        data.byteswap()
    return data.tobytes()


def _old_ult_decode_pcm(raw: bytes, wide: bool) -> array.array:  # ultsong _decode_pcm
    if not wide:
        return array.array('b', raw)
    pcm = array.array('h', raw[:len(raw) & ~1])
    if sys.byteorder == 'big':
        pcm.byteswap()
    return pcm


def _old_ult_encode_pcm(waveform, wide: bool) -> bytes:           # ultsong _encode_pcm
    pcm = array.array('h' if wide else 'b', waveform)
    if wide and sys.byteorder == 'big':
        pcm.byteswap()
    return pcm.tobytes()


_RAW = [b'', b'\x00', b'\x80', b'\x01\x02', b'\xff\x7f\x00\x80', b'\x01\x02\x03', bytes(range(256)),
        bytes(range(255)), bytearray(b'\x10\x20\x30')]
_WAVES = [array.array('b'), array.array('h'), array.array('b', [0, 1, -1, 127, -128]),
          array.array('h', [0, 1, -1, 32767, -32768, 0x1234]), array.array('B', [0, 5, 127]),
          array.array('B', [200]), array.array('h', [300]), array.array('i', [3, -4]),
          array.array('b', [-128, 127])]


def _pcm_outcome(fn, *args):
    try:
        out = fn(*args)
    except Exception as exc:                 # the same exception type and message
        return 'raise', type(exc), str(exc)
    if isinstance(out, array.array):
        return 'array', out.typecode, out.tobytes()
    return 'bytes', type(out), out


@pytest.fixture(params=['little', 'big'])
def byteorder(request, monkeypatch):
    """Run on both byte orders: the helpers read ``sys.byteorder`` when called."""
    monkeypatch.setattr(sys, 'byteorder', request.param)
    return request.param


def test_pcm_from_le_matches_imf_and_ult(byteorder) -> None:
    for raw, wide in itertools.product(_RAW, (False, True)):
        new = _pcm_outcome(pcm_from_le, raw, wide)
        assert new == _pcm_outcome(_old_imf_decode_pcm, raw, wide), (raw, wide)
        assert new == _pcm_outcome(_old_ult_decode_pcm, raw, wide), (raw, wide)


def test_le_pcm_bytes_matches_mdl_and_ams(byteorder) -> None:
    for wave in _WAVES + [[], [1, 2]]:      # a list has no typecode: AttributeError, as before
        assert _pcm_outcome(le_pcm_bytes, wave) == _pcm_outcome(_old_mdl_ams_encode_pcm, wave), wave


def test_le_pcm_bytes_with_width_matches_imf_and_ult(byteorder) -> None:
    for wave, wide in itertools.product(_WAVES + [[1, -2, 3]], (False, True)):
        new = _pcm_outcome(le_pcm_bytes, wave, wide)
        assert new == _pcm_outcome(_old_imf_encode_pcm, wave, wide), (wave, wide)
        assert new == _pcm_outcome(_old_ult_encode_pcm, wave, wide), (wave, wide)


def test_pcm_round_trip(byteorder) -> None:
    for wave in (array.array('b', [0, 1, -1, 127, -128]), array.array('h', [0, 1, -1, 32767, -32768])):
        wide = wave.typecode == 'h'
        assert pcm_from_le(le_pcm_bytes(wave), wide) == wave


def test_pcm_is_little_endian() -> None:
    assert le_pcm_bytes(array.array('h', [0x1234])) == b'\x34\x12'
    assert pcm_from_le(b'\x34\x12\x56', True) == array.array('h', [0x1234])
