"""Bounded GDM layout validation shared by detection and loading."""
from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._song_util import _decode_padded

if TYPE_CHECKING:
    from ._module_io import Peek
    from .probe import ProbeResult

HEADER = 157
SAMPLE_HEADER = 62
ORDERS, PATTERNS, SAMPLES, AUDIO = 118, 123, 128, 132


@dataclass(frozen=True)
class Layout:
    """Absolute extents of the four blocks. The order and sample tables can trade places."""

    channels: int
    orders: int
    samples: int
    patterns: tuple[tuple[int, int], ...]
    blocks: dict[int, tuple[int, int]]


def layout(header: bytes, at: Callable[[int, int], bytes], size: int) -> Layout:
    """Read at most 256 sample headers and 256 pattern sizes, never the PCM."""
    if len(header) < HEADER:
        raise ValueError("GDM header is truncated.")
    if header[:4] != b'GDM\xfe' or header[71:75] != b'GMFS':
        raise ValueError("Missing GDM or GMFS signature.")
    if header[75:77] != b'\x01\x00':
        raise ValueError(f"Unsupported GDM version {header[75]}.{header[76]}.")
    channels = len(header[81:113].split(b'\xff', 1)[0])
    if not channels:
        raise ValueError("A GDM needs at least one active channel.")
    if header[113] > 64 or not header[114] or header[115] < 32:
        raise ValueError("Invalid GDM global volume, speed or tempo.")
    order, last_order, pattern, last_pattern, sample, pcm, last_sample = struct.unpack_from('<IBIBIIB', header, ORDERS)
    samples, orders = last_sample + 1, last_order + 1
    table_size = samples * SAMPLE_HEADER
    if min(order, pattern, sample, pcm) < HEADER or max(order + orders, pattern + 2, sample + table_size, pcm) > size:
        raise ValueError("GDM table offset or length is outside the module.")
    table = at(sample, table_size)
    if len(table) != table_size:
        raise ValueError("Truncated GDM sample table.")
    pcm_end = pcm
    for pos in range(0, table_size, SAMPLE_HEADER):
        length = struct.unpack_from('<I', table, pos + 45)[0]
        if table[pos + 57] & 2 and length % 2:
            raise ValueError("Odd byte length for a GDM 16-bit sample.")
        pcm_end += length
    if pcm_end > size:
        raise ValueError("Truncated GDM sample data.")
    patterns = []
    pos = pattern
    for idx in range(last_pattern + 1):
        field = at(pos, 2)
        length = int.from_bytes(field, 'little')
        if len(field) != 2 or length < 2 or pos + length > size:
            raise ValueError(f"Invalid GDM pattern {idx} length.")
        patterns.append((pos, pos + length))
        pos += length
    blocks = {ORDERS: (order, order + orders), PATTERNS: (pattern, pos),
              SAMPLES: (sample, sample + table_size), AUDIO: (pcm, pcm_end)}
    previous = HEADER
    for start, end in sorted(blocks.values()):
        if start < previous:
            raise ValueError("Overlapping GDM sections.")
        previous = end
    return Layout(channels, orders, samples, tuple(patterns), blocks)


def _probe_gdm(path: str | bytes, src: Peek) -> ProbeResult:
    from .probe import ProbeResult
    data = src.head
    try:
        index = layout(data, src.at, src.size)
    except ValueError as exc:
        return ProbeResult(path, 'gdm', False, None, (), (str(exc),), {})
    metadata = {
        'songname': _decode_padded(data[4:36]),
        'artist': _decode_padded(data[36:68]),
        'n_channels': index.channels,
        'n_orders': index.orders,
        'n_patterns': len(index.patterns),
        'n_samples': index.samples,
        'default_speed': data[114],
        'default_tempo': data[115],
    }
    return ProbeResult(path, 'gdm', True, 'GDMSong', (), (), metadata)
