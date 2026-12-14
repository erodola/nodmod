"""Impulse Tracker (IT) 2.14 / 2.15 compressed sample data: the blocks of one channel.

:mod:`nodmod.itsong` re-exports these names.
"""
from __future__ import annotations

import array
import sys
from itertools import groupby
from operator import add, and_, itemgetter
from typing import Callable, Sequence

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


# ----------------------------------------------------------------------------------------------------------
# Encoding

# Per bit depth: (bits, default width, escape bits of widths 1-6, lowest escape offset of widths 7..default-1).
_CODEC_8 = (8, 9, 3, -4)
_CODEC_16 = (16, 17, 4, -8)
_WIDTH_TABLES: dict[int, bytes] = {}


def _width_table(bits: int) -> bytes:
    """The fewest bits each ``bits``-bit value (indexed by its two's complement form) is coded in.

    Width 1 codes only 0; widths 2-6 code ``-(2**(w-1) - 1)`` to ``2**(w-1) - 1`` (``-2**(w-1)`` announces a
    width change); widths 7 to ``bits`` lose ``-2**(w-1)`` to ``-2**(w-1) + k - 1`` and ``2**(w-1) - k`` to
    ``2**(w-1) - 1`` (``k`` = 4 for 8-bit data, 8 for 16-bit) to the width changes; width ``bits + 1`` codes any.
    """
    table = _WIDTH_TABLES.get(bits)
    if table is None:
        size, k = 1 << bits, 4 if bits == 8 else 8
        out = bytearray([bits + 1]) * size
        for width in range(bits, 0, -1):        # the ranges nest: each narrower one overwrites
            top = 1 << (width - 1)
            hi = 0 if width == 1 else top - 1 if width <= 6 else top - k - 1
            out[0:hi + 1] = bytes([width]) * (hi + 1)
            neg = hi if width <= 6 else hi + 1
            if neg:
                out[size - neg:size] = bytes([width]) * neg
        table = _WIDTH_TABLES[bits] = bytes(out)
    return table


def _compress_it_block(values: list[int], is_16bit: bool, it215: bool) -> bytes:
    """Encode one block (at most 0x8000 bytes of decoded audio) of an IT 2.14 / 2.15 compressed channel,
    prefixed by its 16-bit size, as :func:`_decompress_it_channel` decodes it.

    Each value is the difference from the previous one (IT 2.15: the difference of those differences), from 0
    at the block's start. The widths are chosen per run of values needing the same width, the fewest bits in
    all: a dynamic program over the widths, a width change costing what its code takes at the old width.
    The work per value is done by C loops (``map``, ``bytes.translate``, ``str.join``); Python code runs
    once per run of values of one width.
    """
    bits, def_width, fetch_a, lower_b = _CODEC_16 if is_16bit else _CODEC_8
    mask = (1 << bits) - 1
    deltas = [(b - a) & mask for a, b in zip([0] + values, values)]
    if it215:
        deltas = [(b - a) & mask for a, b in zip([0] + deltas, deltas)]
    table = _width_table(bits)
    needed = bytes(map(table.__getitem__, deltas)) if is_16bit else bytes(deltas).translate(table)
    needs = [width for width, _ in groupby(needed)]
    counts = list(map(len, map(list, map(itemgetter(1), groupby(needed)))))

    # costs[w]: the fewest bits that code the values so far, ending at width w (index 0 unused).
    inf = 1 << 62
    switch = [inf] + [w + fetch_a if w <= 6 else w for w in range(1, def_width + 1)]
    widths = range(def_width + 1)
    costs = [inf] * def_width + [0]
    history: list[tuple[list[int], int]] = [([], 0)] * len(needs)
    for j, (need, count) in enumerate(zip(needs, counts)):
        best = min(map(add, costs, switch))       # the cheapest way to change width before this run
        history[j] = (costs, best)
        costs = [inf] * need + [count * w + (c if c <= best else best) for w, c in zip(widths[need:], costs[need:])]
    chosen = [0] * len(needs)
    width = costs.index(min(costs))
    for j in range(len(needs) - 1, -1, -1):
        chosen[j] = width
        before, best = history[j]
        if before[width] > best:
            width = [c + s for c, s in zip(before, switch)].index(best)

    # The codes in order: (value, mask, format), the width changes included.
    codes: list[int] = []
    masks: list[int] = []
    formats: list[str] = []
    width, pos = def_width, 0
    spec = f'0{width}b'
    for count, new in zip(counts, chosen):
        if new != width:
            top = 1 << (width - 1)
            code = new - 1 if new < width else new - 2
            if width <= 6:
                codes += (top, code)
                masks += (-1, -1)
                formats += (spec, f'0{fetch_a}b')
            else:
                codes += (top + lower_b + code if width < def_width else top | (new - 1),)
                masks += (-1,)
                formats += (spec,)
            width = new
            spec = f'0{width}b'
        codes += deltas[pos:pos + count]
        masks += [_BIT_MASKS[width] if width < def_width else -1] * count
        formats += [spec] * count
        pos += count
    # The bit stream as text, its first code last: each code's bits most significant first.
    stream = ''.join(map(format, map(and_, reversed(codes), reversed(masks)), reversed(formats)))
    size = (len(stream) + 7) >> 3
    return size.to_bytes(2, 'little') + (int(stream, 2).to_bytes(size, 'little') if stream else b'')


def _compress_it_channel(values: Sequence[int], is_16bit: bool, it215: bool) -> bytes:
    """Encode one channel of signed sample values as IT 2.14 (or, with ``it215``, IT 2.15) compressed blocks:
    0x8000 bytes of decoded audio each (32,768 8-bit or 16,384 16-bit frames)."""
    per_block = 0x4000 if is_16bit else 0x8000
    return b''.join(_compress_it_block(list(values[i:i + per_block]), is_16bit, it215)
                    for i in range(0, len(values), per_block))


def _compressed_extent(data: bytes, pos: int, length: int, is_16bit: bool, n_channels: int) -> int | None:
    """Where the blocks of a compressed sample of ``length`` frames a channel, its channels stored one after
    the other from ``pos``, end: when the file holds every block whole, none empty, and each holding at least
    one bit per frame (so its bytes, copied, decode to the same frames, none silent); else None."""
    block_samples = 0x4000 if is_16bit else 0x8000
    size = len(data)
    for _ in range(n_channels):
        written = 0
        while written < length:
            if pos + 2 > size:
                return None
            block_size = data[pos] | (data[pos + 1] << 8)
            target = min(length - written, block_samples)
            pos += 2 + block_size
            if pos > size or 8 * block_size < target:
                return None
            written += target
    return pos
