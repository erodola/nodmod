"""Signed PCM sample data as files store it: 8-bit, or 16-bit little-endian."""
from __future__ import annotations

import array
import sys
from typing import Any

__all__: list[str] = []


def pcm_from_le(raw: bytes | bytearray, wide: bool) -> array.array:
    """Signed 8-bit, or (``wide``) 16-bit little-endian, sample data; an odd last byte of 16-bit data is dropped."""
    out = array.array('h' if wide else 'b')
    out.frombytes(raw[:len(raw) & ~1] if wide else raw)
    if wide and sys.byteorder == 'big':
        out.byteswap()
    return out


def le_pcm_bytes(waveform: Any, wide: bool | None = None) -> bytes:
    """The bytes of signed sample values: 8-bit, or (``wide``) 16-bit little-endian.

    ``wide`` None: 16-bit if ``waveform`` (an ``array.array``) has typecode ``'h'``. Values out of the
    width's range raise ``OverflowError``.
    """
    if wide is None:
        wide = waveform.typecode == 'h'
    is_16bit_array = isinstance(waveform, array.array) and waveform.typecode == 'h'
    if wide:
        if is_16bit_array and sys.byteorder == 'little':
            return waveform.tobytes()     # already in the stored byte order
        pcm = array.array('h', waveform)
        if sys.byteorder == 'big':
            pcm.byteswap()
        return pcm.tobytes()
    if isinstance(waveform, array.array) and waveform.typecode == 'b':
        return waveform.tobytes()
    return array.array('b', waveform).tobytes()
