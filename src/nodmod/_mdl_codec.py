"""Digitrakker (MDL) packed sample data (pack types 1 and 2): Huffman-coded byte deltas.

:mod:`nodmod.mdlsong` re-exports these names.
"""
from __future__ import annotations

import array
import functools
import sys

__all__: list[str] = []


@functools.lru_cache(maxsize=1)
def _code_table() -> list[int]:
    """For every 16 bits ahead in the stream (the next bit lowest): ``bits << 8 | delta``, or 0 when the code
    is longer than 16 bits."""
    table = [0] * 65536
    for window in range(65536):
        if window & 2:
            value, bits = (window >> 2) & 7, 5
        else:
            pos = 2
            while pos < 16 and not (window >> pos) & 1:
                pos += 1
            if pos + 5 > 16:
                continue
            value, bits = (8 + 16 * (pos - 2) + ((window >> (pos + 1)) & 15)) & 0xFF, pos + 5
        if window & 1:
            value ^= 0xFF
        table[window] = bits << 8 | value
    return table



def _long_code(data: bytes, bitpos: int, total: int) -> tuple[int, int] | None:
    """``(bits, delta)`` of a code longer than 16 bits at ``bitpos``, or None if the data ends inside it."""
    if bitpos + 2 > total:
        return None
    sign = data[bitpos >> 3] >> (bitpos & 7) & 1
    pos = bitpos + 2                       # the second bit is 0: a long code
    zeros = 0
    while True:
        if pos >= total:
            return None
        byte = data[pos >> 3] >> (pos & 7)
        if byte:
            run = (byte & -byte).bit_length() - 1
            zeros += run
            pos += run
            break
        skipped = 8 - (pos & 7)
        zeros += skipped
        pos += skipped
        if not pos & 7:                    # whole zero bytes: skip them at once
            index = pos >> 3
            rest = data[index:total >> 3]
            nonzero = len(rest) - len(rest.lstrip(b'\x00'))
            zeros += 8 * nonzero
            pos += 8 * nonzero
    if pos + 5 > total:
        return None
    nibble = (data[(pos + 1) >> 3] | data[min((pos + 1 >> 3) + 1, len(data) - 1)] << 8) >> ((pos + 1) & 7) & 15
    value = (8 + 16 * zeros + nibble) & 0xFF
    if sign:
        value ^= 0xFF
    return pos + 5 - bitpos, value



def _unpack_sample(packed: bytes, frames: int, wide: bool) -> array.array:
    """Digitrakker's packed sample data: Huffman-coded byte deltas (16-bit: a raw low byte before each).

    The sample is ``frames`` long; when the data ends, the rest is silent.
    """
    out = array.array('h' if wide else 'b', bytes(frames * (2 if wide else 1)))
    if not frames:
        return out
    total = len(packed) * 8
    data = packed + bytes(8)
    words = array.array('I')
    if words.itemsize != 4:                # pragma: no cover - every platform nodmod runs on
        words = array.array('L')
    words.frombytes(data[:len(data) // 4 * 4])
    if sys.byteorder == 'big':
        words.byteswap()
    table = _code_table()
    bitpos = 0
    delta = 0
    lead = 8 if wide else 0
    for j in range(frames):
        k = bitpos >> 5
        window = (words[k] | words[k + 1] << 32) >> (bitpos & 31)
        entry = table[(window >> lead) & 0xFFFF]
        if entry:
            bits = lead + (entry >> 8)
            value = entry & 0xFF
        else:
            found = _long_code(data, bitpos + lead, total)
            if found is None:
                break
            bits, value = lead + found[0], found[1]
        if bitpos + bits > total:
            break
        bitpos += bits
        delta = (delta + value) & 0xFF
        if wide:
            word = (window & 0xFF) | delta << 8
            out[j] = word - 0x10000 if word & 0x8000 else word
        else:
            out[j] = delta - 0x100 if delta & 0x80 else delta
    return out
