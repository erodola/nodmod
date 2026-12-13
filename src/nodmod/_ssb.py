"""OpenMPT's serialized blocks (``srlztn``), which MPTM files store at their end (#143).

A block starts with ``228``, an id (``mptm``, ``mptSeqC``, ``mptPc``, ...),
header flags and a version, then holds entries, each an id and its bytes,
found through a map that follows the data. Entries can be blocks themselves.
Integers in the header and the map are "adaptive": their lowest bits tell how
many bytes they take. This module reads any block OpenMPT writes and writes
blocks in the layout OpenMPT uses: variable-length ids, a map with each
entry's position and size, and a version number.
"""
from __future__ import annotations

import struct

_START = b'228'


class SsbError(ValueError):
    """A serialized block that cannot be read."""


def _adaptive(data: bytes, pos: int, bits: int) -> tuple[int, int]:
    """Read an adaptive integer of 16, 32 or 64 bits at ``pos``; return ``(value, next position)``."""
    if pos >= len(data):
        raise SsbError("the block ends inside a number")
    first = data[pos]
    if bits == 16:
        extra, shift = first & 1, 1
    elif bits == 32:
        extra, shift = first & 3, 2
    else:
        extra, shift = (1 << (first & 3)) - 1, 2
    if pos + 1 + extra > len(data):
        raise SsbError("the block ends inside a number")
    value = first >> shift
    for i in range(extra):
        value |= data[pos + 1 + i] << ((i + 1) * 8 - shift)
    return value, pos + 1 + extra


def _byte(data: bytes, pos: int) -> int:
    if pos >= len(data):
        raise SsbError("the block ends in its header")
    return data[pos]


def _write_adaptive64(value: int, size: int = 0) -> bytes:
    """An adaptive 64-bit integer, in ``size`` bytes (1, 2, 4 or 8; 0: the fewest)."""
    for n, limit, tag in ((1, 0x40, 0), (2, 0x4000, 1), (4, 0x40000000, 2), (8, 1 << 62, 3)):
        if (size in (0, n)) and value < limit:
            return ((value << 2) | tag).to_bytes(n, 'little')
    raise ValueError(f"Number {value} does not fit a {size or 8}-byte field.")


def _write_adaptive16(value: int) -> bytes:
    if value < 0x80:
        return bytes([value << 1])
    if value < 0x8000:
        return ((value << 1) | 1).to_bytes(2, 'little')
    raise ValueError(f"Number {value} does not fit an adaptive 16-bit field.")


def _write_adaptive32(value: int) -> bytes:
    for n, limit, tag in ((1, 0x40, 0), (2, 0x4000, 1), (3, 0x400000, 2), (4, 0x40000000, 3)):
        if value < limit:
            return ((value << 2) | tag).to_bytes(n, 'little')
    raise ValueError(f"Number {value} does not fit an adaptive 32-bit field.")


class Block:
    """A serialized block: its id, version and entries ``[(id, bytes)]`` in stored order."""

    def __init__(self, ident: bytes, entries: list[tuple[bytes, bytes]] | None = None, version: int | None = None):
        self.id = ident
        self.entries = list(entries or [])
        self.version = version

    def get(self, ident: bytes, default: bytes | None = None) -> bytes | None:
        """The bytes of the first entry named ``ident``, or ``default``."""
        for key, value in self.entries:
            if key == ident:
                return value
        return default

    def __contains__(self, ident: bytes) -> bool:
        return any(key == ident for key, _ in self.entries)

    def __repr__(self) -> str:
        return f"Block({self.id!r}, {[key for key, _ in self.entries]})"


def read(data: bytes, pos: int = 0) -> tuple[Block, int]:
    """Read the block at ``pos``; return it and the position after its data and map.

    :raises SsbError: The bytes are not a block OpenMPT could read.
    """
    start = pos
    if data[pos:pos + 3] != _START:
        raise SsbError("no serialized block (228) here")
    pos += 3
    id_len = _byte(data, pos)
    ident = bytes(data[pos + 1:pos + 1 + id_len])
    pos += 1 + id_len
    header = _byte(data, pos)
    pos += 1
    id_bytes: int | None = 4 if header & 3 == 3 else header & 3   # None: variable-length ids
    header_size, pos = _adaptive(data, pos, 32)
    flags = 0
    if header_size >= 2:
        if _byte(data, pos) == 0:
            flags = _byte(data, pos + 1)
        pos += header_size
    elif header_size:
        pos += header_size
    version = None
    if header & 0x10:
        version, pos = _adaptive(data, pos, 64)
    if header & 0x20:
        pos += 1 + _byte(data, pos)
    if flags & 1:
        n = _byte(data, pos)
        pos += 1
        id_bytes = None if n & 1 else n >> 1
    fixed_size = 0
    if flags & 2:
        fixed_size, pos = _adaptive(data, pos, 32)
    if flags & 4:
        length, pos = _adaptive(data, pos, 16)
        pos += length * (2 if header & 0x40 else 1)
    if flags & 8:
        pos += 5
    count, pos = _adaptive(data, pos, 64)
    if count > 16000:
        raise SsbError(f"{count} entries (OpenMPT reads at most 16000)")
    has_start, has_size, has_desc = bool(header & 4), bool(header & 8), bool(header & 0x80)
    has_map = id_bytes != 0 or has_start or has_size or has_desc
    map_at = None
    if has_map:
        map_at, pos = _adaptive(data, pos, 64)
    end_of_header = pos - start
    if not has_map and not fixed_size:
        raise SsbError("blocks without a map are not supported")
    entries: list[tuple[bytes, int, int]] = []
    p = start + (map_at if map_at is not None else end_of_header)
    for i in range(count):
        if id_bytes is None:
            n, p = _adaptive(data, p, 16)
        else:
            n = id_bytes
        if p + n > len(data):
            raise SsbError("the map ends past the data")
        key = bytes(data[p:p + n])
        p += n
        rpos: int | None = None
        size: int | None = None
        if has_start:
            rpos, p = _adaptive(data, p, 64)
        if fixed_size:
            size = fixed_size
        elif has_size:
            size, p = _adaptive(data, p, 64)
        if has_desc:
            length, p = _adaptive(data, p, 16)
            p += length * (2 if header & 0x40 else 1)
            if p > len(data):
                raise SsbError("the map ends past the data")
        if rpos is None:
            rpos = entries[-1][1] + entries[-1][2] - start if entries else end_of_header
        if size is None:
            raise SsbError("entries without a size are not supported")
        entries.append((key, start + rpos, size))
    map_end = p
    block = Block(ident, version=version)
    for key, at, size in entries:
        if at < start or at + size > len(data):
            raise SsbError(f"entry {key!r} ends past the data")
        block.entries.append((key, bytes(data[at:at + size])))
    end = max([map_end] + [at + size for _, at, size in entries])
    return block, end


def write(block: Block) -> bytes:
    """Serialize ``block`` as OpenMPT writes blocks (variable ids, positions and sizes in the map)."""
    out = bytearray(_START)
    out += bytes([len(block.id)]) + block.id
    out.append(0x1F)                         # 3: variable ids; 4, 8: start and size in the map; 0x10: version
    out += _write_adaptive32(2) + b'\x00\x01'  # header data: flag byte 1 (custom id size)
    out += _write_adaptive64(block.version or 0)
    out.append(1)                            # custom id size: variable
    count_at = len(out)
    out += b'\x00\x00'                       # entry count, written below (2 bytes)
    map_pos_at = len(out)
    out += bytes(8)                          # map position, written below (8 bytes)
    table = bytearray()
    for key, value in block.entries:
        table += _write_adaptive16(len(key)) + key
        table += _write_adaptive64(len(out)) + _write_adaptive64(len(value))
        out += value
    out[count_at:count_at + 2] = _write_adaptive64(len(block.entries), 2)
    out[map_pos_at:map_pos_at + 8] = _write_adaptive64(len(out), 8)
    return bytes(out + table)


# Entry values ---------------------------------------------------------------

def uint(raw: bytes | None, default: int = 0) -> int:
    """An integer entry (OpenMPT writes them little-endian, at the width of their type)."""
    return int.from_bytes(raw, 'little') if raw else default


def text(raw: bytes | None) -> bytes:
    """A string entry: a 32-bit word ``length << 4 | 12`` (fewer bytes for short ones), then the bytes.

    :raises SsbError: The entry ends inside its length word.
    """
    if not raw:
        return b''
    first = raw[0]
    n_size = (first & 12) >> 2
    if len(raw) < 1 + min(3, n_size):
        raise SsbError("a text entry ends inside its length")
    word = first
    for i in range(min(3, n_size)):
        word |= raw[1 + i] << (8 * (i + 1))
    length = word >> 4
    at = 1 + min(3, n_size)
    return bytes(raw[at:at + length])


def write_text(value: bytes) -> bytes:
    """A string entry, as OpenMPT writes them (a 4-byte length word)."""
    return struct.pack('<I', (len(value) << 4) | 12) + value
