"""Impulse Tracker (IT) 2.14 / 2.15 compressed sample data: the blocks of one channel.

:mod:`nodmod.itsong` re-exports these names.
"""
from __future__ import annotations

import array
import sys
from typing import Callable

__all__: list[str] = []


# 32-bit unsigned array type, and bit masks for 0-17 bits (IT sample decompression).
_WORD32 = 'I' if array.array('I').itemsize == 4 else 'L'
_BIT_MASKS = [(1 << n) - 1 for n in range(18)]


def _past_empty_blocks(read: Callable[[int, int], bytes], size: int, pos: int) -> int:
    """Where the run of empty blocks (block size 0, nothing else stored) starting at ``pos`` ends, in a file
    ``size`` bytes long (``read(at, n)``: its bytes): at the first block size that is not 0, or where fewer
    than 2 bytes are left. Each empty block only moves on by its 2 size bytes, so a run is skipped at once."""
    while pos + 2 <= size:
        chunk = read(pos, min(size - pos, 0x1000))
        if not chunk:
            break
        zeros = len(chunk) - len(chunk.lstrip(b'\x00'))
        pos += zeros & ~1
        if zeros < len(chunk):
            break
    return pos


def _compressed_channel_end(data: bytes, pos: int, length: int, is_16bit: bool) -> int:
    """Where one compressed channel's blocks end, found from the block sizes alone (no decoding).

    Walks the blocks exactly as :func:`_decompress_it_channel` consumes them.
    """
    block_samples = 0x4000 if is_16bit else 0x8000
    written, end = 0, len(data)
    while written < length and pos + 2 <= end:
        block_size = data[pos] | (data[pos + 1] << 8)
        if block_size == 0:
            pos = _past_empty_blocks(lambda at, n: data[at:at + n], end, pos)
            continue
        pos += 2 + block_size
        written += min(length - written, block_samples)
    return pos



def _compressed_channel_scan(read: Callable[[int, int], bytes], size: int, pos: int, length: int,
                             is_16bit: bool) -> tuple[int, int, int]:
    """Walk the blocks of one compressed channel of ``length`` frames from their sizes alone, as
    :func:`_decompress_it_channel` consumes them (``read(at, n)``: the file's bytes, ``size`` long).

    A frame takes at least one bit, so a block holds at most 8 frames per byte it stores: the frames past
    those, and those of blocks the file lacks, are silent.

    :return: ``(where the blocks end, the frames before the first silent one, the silent frames)``.
    """
    block_samples = 0x4000 if is_16bit else 0x8000
    written = silent = 0
    prefix = -1
    while written < length and pos + 2 <= size:
        block_size = int.from_bytes(read(pos, 2), 'little')
        if block_size == 0:
            pos = _past_empty_blocks(read, size, pos)
            continue
        pos += 2
        target = min(length - written, block_samples)
        held = min(target, 8 * max(0, min(block_size, size - pos)))
        if held < target:
            silent += target - held
            if prefix < 0:
                prefix = written + held
        pos += block_size
        written += target
    silent += length - written
    return pos, written if prefix < 0 else prefix, silent



def _decompress_it_channel(
    data: bytes, pos: int, length: int, is_16bit: bool, it215: bool
) -> tuple[array.array, int]:
    """Decode one channel of an IT 2.14 / 2.15 compressed sample.

    The data is a sequence of blocks,
    each prefixed by its 16-bit compressed size and holding up to 0x8000 bytes
    of decoded audio. Values are variable-width delta codes (twice integrated
    for IT 2.15). Truncated or malformed blocks leave the rest of the block silent.

    :return: ``(signed sample values, position after the consumed blocks)``.
    """
    if is_16bit:
        block_samples, def_width, fetch_a, lower_b, upper_b, mask = 0x4000, 17, 4, -8, 7, 0xFFFF
    else:
        block_samples, def_width, fetch_a, lower_b, upper_b, mask = 0x8000, 9, 3, -4, 3, 0xFF
    sign = (mask + 1) >> 1
    out = array.array('h' if is_16bit else 'b')
    written = 0
    end = len(data)

    while written < length and pos + 2 <= end:
        block_size = data[pos] | (data[pos + 1] << 8)
        if block_size == 0:
            pos = _past_empty_blocks(lambda at, n: data[at:at + n], end, pos)
            continue
        pos += 2
        block = data[pos:pos + block_size]
        pos += block_size

        target = min(length - written, block_samples)
        # The block as 64-bit windows starting every 32 bits, so reading the n
        # (at most 17) bits at bit position p is one index, a shift and a mask.
        words = array.array(_WORD32)
        words.frombytes(block + bytes(8 - len(block) % 4))
        if sys.byteorder == 'big':
            words.byteswap()
        windows = [low | high << 32 for low, high in zip(words, words[1:])]
        n_bits = len(block) * 8
        p = 0
        mem1 = mem2 = 0
        values: list[int] = []
        append = values.append
        produced = 0
        # Per-width constants, recomputed only when the width changes.
        width = def_width
        width_mask, top = _BIT_MASKS[width], 1 << (width - 1)
        b_low, b_high = top + lower_b, top + upper_b

        while produced < target:
            if p + width > n_bits:
                break  # the block ends: the rest of it stays silent
            v = (windows[p >> 5] >> (p & 31)) & width_mask
            p += width
            if width <= 6:
                # Mode A: 1-6 bits; the top-bit value announces a width change.
                if v == top:
                    if p + fetch_a > n_bits:
                        break
                    new_width = ((windows[p >> 5] >> (p & 31)) & _BIT_MASKS[fetch_a]) + 1
                    p += fetch_a
                    width = new_width + 1 if new_width >= width else new_width
                    width_mask, top = _BIT_MASKS[width], 1 << (width - 1)
                    b_low, b_high = top + lower_b, top + upper_b
                    continue
                if v & top:
                    v -= top << 1
            elif width < def_width:
                # Mode B: 7..8 (16) bits; a small window around the top bit changes width.
                if b_low <= v <= b_high:
                    new_width = v - b_low + 1
                    width = new_width + 1 if new_width >= width else new_width
                    width_mask, top = _BIT_MASKS[width], 1 << (width - 1)
                    b_low, b_high = top + lower_b, top + upper_b
                    continue
                if v & top:
                    v -= top << 1
            elif v & top:
                # Mode C: 9 (17) bits; the top bit announces a width change.
                width = (v & ~top) + 1
                if width > def_width:
                    break  # invalid width: abandon the rest of this block
                width_mask, top = _BIT_MASKS[width], 1 << (width - 1)
                b_low, b_high = top + lower_b, top + upper_b
                continue
            mem1 = (mem1 + v) & mask
            if it215:
                mem2 = (mem2 + mem1) & mask
                append((mem2 ^ sign) - sign)
            else:
                append((mem1 ^ sign) - sign)
            produced += 1

        out.extend(array.array(out.typecode, values))
        # Positions a broken block did not fill stay silent.
        if len(values) < target:
            out.frombytes(bytes((target - len(values)) * out.itemsize))
        written += target

    if written < length:
        # Missing blocks are silent; fill in bulk (a damaged header can claim a huge length).
        out.frombytes(bytes((length - written) * out.itemsize))
    return out, pos
