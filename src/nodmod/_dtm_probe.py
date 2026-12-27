"""Digital Tracker's big-endian chunk directory, shared by probing and loading."""
from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._song_util import _decode_padded

if TYPE_CHECKING:
    from ._module_io import Peek
    from .probe import ProbeResult


VERSIONS = {bytes(4): 'legacy', b'2.04': '2.04', b'2.06': '2.06'}
MAX_ROWS = 1024
MAX_SLOTS = 63
MAX_CHANNELS = 32
MAX_PATTERNS = 128
MAX_ORDERS = 128


@dataclass(frozen=True)
class Chunk:
    tag: bytes
    offset: int
    size: int
    index: int = -1


@dataclass(frozen=True)
class Layout:
    chunks: list[Chunk]
    version: str
    title: str
    speed: int
    tempo: float
    channels: int
    orders: list[int]
    restart: int
    patterns: int
    slots: list[int]


def u16(b: bytes, pos: int = 0) -> int:
    return int.from_bytes(b[pos:pos + 2], 'big')


def _slots(table: bytes, extended: bool) -> dict[int, int]:
    """Slot -> sample byte length. Extended headers carry explicit, possibly sparse indices."""
    count = u16(table)
    if bool(count & 0x8000) != extended:
        raise ValueError("Inconsistent DTM instrument layout.")
    count &= 0x7fff
    if count > MAX_SLOTS:
        raise ValueError("Too many DTM instruments.")
    needed = 4 + 67 * count if extended else 2 + 50 * count
    if len(table) != needed:
        raise ValueError("Invalid DTM instrument table length.")
    slots: dict[int, int] = {}
    pos = 2
    for i in range(count):
        slot = i
        if extended:
            slot = u16(table, pos)
            pos += 2
            if slot >= MAX_SLOTS or slot in slots:
                raise ValueError("Invalid or repeated DTM instrument number.")
        length = int.from_bytes(table[pos + 4:pos + 8], 'big')
        if length and table[pos + 41] not in (8, 16):
            raise ValueError("Unsupported DTM sample width.")
        slots[slot] = length
        pos += 50
    if extended:
        extensions = {u16(table, pos + 2 + i * 15) for i in range(count)}
        if extensions != slots.keys():
            raise ValueError("Invalid DTM extended instrument index.")
    return slots


def layout(at: Callable[[int, int], bytes], size: int) -> Layout:
    """Check extents without reading patterns or audio. Chunk sizes exclude the header, with no padding."""
    chunks: list[Chunk] = []
    fields: dict[bytes, bytes] = {}
    patterns: dict[int, tuple[int, int]] = {}
    samples: dict[int, int] = {}
    limits = {b'D.T.': (14, 142), b'PATT': (8, 8), b'S.Q.': (9, 8 + MAX_ORDERS),
              b'INST': (2, 4 + 67 * MAX_SLOTS)}
    pos = 0
    fraction: int | None = None
    while pos < size:
        if len(chunks) >= 1024:
            raise ValueError("Too many DTM chunks.")
        if size - pos < 8:
            raise ValueError("Truncated DTM chunk header.")
        tag, length = struct.unpack('>4sI', at(pos, 8))
        if not pos and tag != b'D.T.':
            raise ValueError("Missing D.T. signature.")
        pos += 8
        if length > size - pos:
            raise ValueError(f"Truncated DTM {tag!r} chunk.")
        index = -1
        if tag in limits:
            lo, hi = limits[tag]
            if tag in fields or not lo <= length <= hi:
                raise ValueError(f"Invalid or duplicate DTM {tag!r} chunk.")
            fields[tag] = at(pos, length)
        elif tag == b'SV19' and length >= 6:
            if fraction is not None:
                raise ValueError("Repeated DTM tempo extension.")
            fraction = int.from_bytes(at(pos + 2, 4), 'big')
        elif tag == b'DAPT':
            if length < 8:
                raise ValueError("Truncated DTM pattern header.")
            index, rows = struct.unpack('>HH', at(pos + 4, 4))
            if index >= MAX_PATTERNS or index in patterns:
                raise ValueError("Invalid or repeated DTM pattern number.")
            patterns[index] = rows, length
        elif tag == b'DAIT':
            if length < 2:
                raise ValueError("Truncated DTM sample number.")
            index = u16(at(pos, 2))
            if index >= MAX_SLOTS or index in samples:
                raise ValueError("Invalid or repeated DTM sample number.")
            samples[index] = length - 2
        chunks.append(Chunk(tag, pos, length, index))
        pos += length

    if fields.keys() != limits.keys():
        raise ValueError("Incomplete DTM header, order, pattern or instrument table.")
    header, seq, info = fields[b'D.T.'], fields[b'S.Q.'], fields[b'PATT']
    speed, tempo = u16(header, 6) or 6, u16(header, 8) or 125
    if speed > 255 or not 32 <= tempo <= 255:
        raise ValueError("Invalid DTM initial speed or tempo.")
    channels = u16(info)
    if not 1 <= channels <= MAX_CHANNELS:
        raise ValueError("Invalid DTM channel count.")
    version = VERSIONS.get(info[4:8])
    if version is None:
        raise ValueError("Unsupported DTM pattern layout.")
    extended = version == '2.06'
    if not patterns or len(patterns) != u16(info, 2):
        raise ValueError("Incorrect DTM pattern count.")
    for rows, length in patterns.values():
        if extended:
            rows //= speed
            if not 12 + 2 * channels <= length <= 12 + 65538 * channels:
                raise ValueError("Invalid DTM track block length.")
        elif length != 8 + 4 * channels * rows:
            raise ValueError("Invalid DTM pattern length.")
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError("Invalid DTM pattern row count.")
    count = u16(seq)
    orders = list(seq[8:8 + count])
    if not count or len(orders) != count or any(i not in patterns for i in orders):
        raise ValueError("Invalid DTM order list or missing pattern.")
    slots = _slots(fields[b'INST'], extended)
    if samples.keys() - slots.keys() or any(samples.get(i, 0) != n for i, n in slots.items()):
        raise ValueError("DTM sample data does not match the instrument table.")
    return Layout(chunks, version, _decode_padded(header[14:]), speed, tempo + (fraction or 0) / 2**32, channels, orders,
                  u16(seq, 2), max(patterns) + 1, list(slots))


def _probe_dtm(path: str | bytes, src: Peek) -> ProbeResult:
    from .probe import ProbeResult
    try:
        index = layout(src.at, src.size)
    except ValueError as exc:
        return ProbeResult(path, 'dtm', False, None, (), (str(exc),), {})
    metadata = {
        'songname': index.title,
        'n_channels': index.channels,
        'n_orders': len(index.orders),
        'n_patterns': index.patterns,
        'n_samples': max(index.slots, default=-1) + 1,
        'default_speed': index.speed,
        'default_tempo': index.tempo,
        'version': index.version,
    }
    return ProbeResult(path, 'dtm', True, 'DTMSong', (), (), metadata)
