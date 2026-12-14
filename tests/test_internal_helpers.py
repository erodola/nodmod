"""Shared private helpers (#193) give the results of the per-format code they replaced.

The ``_old_*`` functions are verbatim copies of the replaced code, kept here as the reference.
"""
from __future__ import annotations

import pytest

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
