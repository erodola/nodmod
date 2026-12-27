"""Header and track reference checks for Digital Symphony."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._dsym_packing import Budget, block

if TYPE_CHECKING:
    from ._module_io import Peek
    from .probe import ProbeResult


MAGIC = bytes.fromhex('02 01 13 13 14 12 01 0B')
EMPTY_TRACK = 4096
MAX_ORDERS = 4096
TRACKS_PER_BLOCK = 2000
SLOTS = 63


@dataclass(frozen=True)
class Header:
    version: int
    channels: int
    orders: int
    tracks: int
    message_size: int
    samples: tuple[tuple[int, int], ...]
    title: str
    effects: bytes
    end: int


def header(data: bytes) -> Header:
    """Parse just the variable header (at most 533 bytes)."""
    if len(data) < 17 or not data.startswith(MAGIC):
        raise ValueError("Missing or incomplete DSym header.")
    version, channels, orders, tracks = struct.unpack_from('<BBHH', data, 8)
    if version > 1:
        raise ValueError(f"Unsupported DSym version {version}.")
    if not 1 <= channels <= 8 or not 1 <= orders <= MAX_ORDERS or tracks > EMPTY_TRACK:
        raise ValueError("Invalid DSym channel, order or track count.")
    message_size = int.from_bytes(data[14:17], 'little')
    samples = []
    pos = 17
    for _ in range(SLOTS):
        if pos >= len(data):
            raise ValueError("Truncated DSym sample descriptors.")
        tag = data[pos]
        pos += 1
        length = 0
        if not tag & 128:
            length = int.from_bytes(data[pos:pos + 3], 'little') * 2
            pos += 3
        samples.append((tag, length))
    if pos >= len(data) or pos + 9 + data[pos] > len(data):
        raise ValueError("Truncated DSym title or command mask.")
    end = pos + 1 + data[pos]
    title = data[pos + 1:end].decode('latin-1')
    return Header(version, channels, orders, tracks, message_size, tuple(samples), title, data[end:end + 8], end + 8)


def order_table(data: bytes, h: Header, budget: Budget) -> tuple[bytes, int]:
    table, pos = block(data, h.end, h.channels * h.orders * 2, budget)
    for (number,) in struct.iter_unpack('<H', table):
        if number != EMPTY_TRACK and number >= h.tracks:
            raise ValueError(f"DSym order references missing track {number}.")
    return table, pos


def _probe_dsym(path: str | bytes, src: Peek) -> ProbeResult:
    """Bound the table read independently of the size of the tracks, message and audio."""
    from .probe import ProbeResult

    try:
        h = header(src.head)
        budget = Budget(src.max_decompressed_bytes)
        # A word-aligned LZW table needs at most 13 bits per byte plus resets.
        limit = h.end + 4 * h.orders * h.channels * 2 + 8
        _, pos = order_table(src.at(0, limit), h, budget)
        minimum = sum((tag & 127) + (0 if tag & 128 else 8) + int(bool(n)) for tag, n in h.samples)
        if h.tracks:
            marker = src.at(pos, 1)
            if marker == b'\x01':
                budget.charge(min(h.tracks, TRACKS_PER_BLOCK) * 256)
                minimum += 5
            elif marker == b'\x00':
                minimum += 1 + min(h.tracks, TRACKS_PER_BLOCK) * 256
            else:
                raise ValueError("Invalid or missing DSym track block.")
        if pos + minimum + bool(h.message_size) > src.size:
            raise ValueError("Truncated DSym module.")
    except ValueError as exc:
        return ProbeResult(path, 'dsym', False, None, (), (str(exc),), {})
    metadata = {'songname': h.title, 'n_channels': h.channels, 'n_orders': h.orders,
                'n_patterns': h.orders, 'n_samples': SLOTS, 'version': h.version}
    return ProbeResult(path, 'dsym', True, 'DSymSong', (), (), metadata)
