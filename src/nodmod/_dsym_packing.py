"""Digital Symphony's word-aligned, least-significant-bit-first packed streams."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Budget:
    """One allowance shared by the order table, tracks, samples and message."""

    remaining: int

    def charge(self, size: int) -> None:
        if size > self.remaining:
            raise ValueError("DSym packed data exceeds max_decompressed_bytes.")
        self.remaining -= size


class _Bits:
    """The alignment is relative to the beginning of each individual bitstream."""

    def __init__(self, data: bytes, pos: int):
        self.data = data
        self.start = self.pos = pos
        self.bits = 0
        self.available = 0

    def read(self, width: int) -> int:
        while self.available < width:
            if self.pos >= len(self.data):
                raise ValueError("Truncated DSym bitstream.")
            self.bits |= self.data[self.pos] << self.available
            self.available += 8
            self.pos += 1
        value = self.bits & ((1 << width) - 1)
        self.bits >>= width
        self.available -= width
        return value

    def end(self) -> int:
        end = self.start + ((self.pos - self.start + 3) & ~3)
        if end > len(self.data):
            raise ValueError("Truncated DSym bitstream padding.")
        return end


def lzw(data: bytes, pos: int, size: int, *, scan: bool = False) -> tuple[bytes, int]:
    """Read an LZW block. Scanning a sample tracks phrase lengths without expanding audio."""
    bits = _Bits(data, pos)
    out = bytearray()
    lengths = [1] * 256 + [0, 0]
    words = [bytes([x]) for x in range(256)] + [b'', b''] if not scan else []
    width = 9
    previous = produced = 0
    last = b''
    while True:
        code = bits.read(width)
        if code == 257:
            if produced != size:
                raise ValueError("Short DSym LZW output.")
            return bytes(out), bits.end()
        if code == 256:
            del lengths[258:]
            del words[258:]
            width = 9
            previous = 0
            last = b''
            continue
        if code > len(lengths) or (code == len(lengths) and not previous):
            raise ValueError("Invalid DSym LZW dictionary index.")
        length = lengths[code] if code < len(lengths) else previous + 1
        produced += length
        if produced > size:
            raise ValueError("DSym LZW output exceeds its declared length.")
        if not scan:
            word = words[code] if code < len(words) else last + last[:1]
            out.extend(word)
        if previous and len(lengths) < 8192:
            lengths.append(previous + 1)
            if not scan:
                words.append(last + word[:1])
            if len(lengths) == 1 << width and width < 13:
                width += 1
        previous = length
        if not scan:
            last = word


def sigma_delta(data: bytes, pos: int, size: int, *, scan: bool = False) -> tuple[bytes, int]:
    """Decode unsigned samples. Zero widens the next code, small deltas narrow it."""
    if pos >= len(data) or size <= 0:
        raise ValueError("Missing DSym sigma-delta data.")
    threshold = data[pos]
    bits = _Bits(data, pos + 1)
    value = bits.read(8)
    out = bytearray([value]) if not scan else bytearray()
    width = 8
    small = 0
    remaining = size - 1
    while remaining:
        code = bits.read(width)
        if code == 0:
            if width == 9:
                raise ValueError("Invalid DSym sigma-delta code width.")
            width += 1
            small = 0
            continue
        if not scan:
            delta = code >> 1
            value = (value - delta if code & 1 else value + delta) & 255
            out.append(value)
        remaining -= 1
        if code & (1 << (width - 1)):
            small = 0
        else:
            small += 1
            if small >= threshold and width > 1:
                width -= 1
                small = 0
    return bytes(out), bits.end()


def block(data: bytes, pos: int, size: int, budget: Budget) -> tuple[bytes, int]:
    """Read one raw or LZW order, track or message block."""
    if pos >= len(data):
        raise ValueError("Missing DSym block.")
    if data[pos] == 1:
        budget.charge(size)
        return lzw(data, pos + 1, size)
    if data[pos] != 0:
        raise ValueError("Invalid DSym block type.")
    end = pos + 1 + size
    if end > len(data):
        raise ValueError("Truncated DSym block.")
    return data[pos + 1:end], end
