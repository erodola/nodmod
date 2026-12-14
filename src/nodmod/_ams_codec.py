"""Velvet Studio (AMS) packed sample data.

Velvet Studio packs sample data in three steps, undone here in reverse: byte deltas, then the bits
spread over bit planes (the first plane holds every byte's top bit, and so on), then runs of a byte
written as the pack character, a count and the byte. :mod:`nodmod.amssong` re-exports these names.
"""
from __future__ import annotations

import array
import itertools
import sys

__all__: list[str] = []


_ROTATE_LEFT = [bytes(((b << s) | (b >> (8 - s))) & 0xFF for b in range(256)) for s in range(8)]
_BIT_SPREAD = [bytes((b >> (7 - i)) & 1 for i in range(8)) for b in range(256)]
_DELTA_STEP = bytes(((-b) & 0xFF) if b <= 0x80 else b & 0x7F for b in range(256))
_LOW_BYTES = slice(0, None, 8) if sys.byteorder == 'little' else slice(7, None, 8)


def _unrun(src: bytes, n: int, mark: int) -> bytes:
    """Expand the runs: ``mark, count, byte`` is ``count`` bytes (``mark, 0`` and a last ``mark`` are the mark)."""
    out = bytearray()
    i, size = 0, len(src)
    needle = bytes([mark])
    while i < size and len(out) < n:
        at = src.find(needle, i)
        if at < 0:
            out += src[i:i + n - len(out)]
            break
        out += src[i:min(at, i + n - len(out))]
        if len(out) >= n:
            break
        i = at + 1
        if i >= size:
            out.append(mark)
            break
        count = min(src[i], n - len(out))
        i += 1
        if i < size and count:
            out += src[i:i + 1] * count
            i += 1
        else:
            out.append(mark)
    return bytes(out)



def _unpack(src: bytes, n: int, mark: int) -> bytes:
    """``n`` bytes of sample data from Velvet Studio's packed form.

    Where the packed data ends before ``n`` bytes, the bytes past those it gives keep the bits the bit planes
    spread into them, without the delta step (they are not silent); with no packed data at all, the ``n``
    bytes are 0.
    """
    temp = _unrun(src, n, mark)
    used = len(temp)
    if not used:
        return bytes(n)
    # Byte i starts at plane (8 * i) // n; its bits are read starting that many places further on.
    rotated = bytearray(temp)
    for shift in range(1, 8):
        start, end = -(-shift * n // 8), min(used, -(-(shift + 1) * n // 8))
        if start >= used:
            break
        if start < end:
            rotated[start:end] = temp[start:end].translate(_ROTATE_LEFT[shift])
    bits = int.from_bytes(rotated, 'big')
    total = used * 8
    planes = 0
    for plane in range(-(-total // n)):
        lo = plane * n
        width = min(total, lo + n) - lo
        chunk = (bits >> (total - lo - width)) & ((1 << width) - 1)
        size = -(-width // 8)
        spread = b''.join(map(_BIT_SPREAD.__getitem__, (chunk << (size * 8 - width)).to_bytes(size, 'big')))
        planes |= int.from_bytes(spread[:width], 'big') << (8 * (n - width) + 7 - plane)
    data = planes.to_bytes(n, 'big')
    sums = array.array('q', itertools.accumulate(data[:used].translate(_DELTA_STEP)))
    return sums.tobytes()[_LOW_BYTES] + data[used:]
