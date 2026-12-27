"""Identification and size checks shared by AMF probing and loading."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._module_io import Peek
from ._song_util import _decode_padded as text_field

if TYPE_CHECKING:
    from .probe import ProbeResult


ASYLUM = b'ASYLUM Music Format V1.0'
DSMI_VERSIONS = (1, 8, 9, 10, 11, 12, 13, 14)
ASYLUM_HEADER = 294
ASYLUM_SAMPLE = struct.Struct('<22sBBBIII')
ASYLUM_PATTERNS = ASYLUM_HEADER + 64 * ASYLUM_SAMPLE.size
ASYLUM_PATTERN_SIZE = 8 * 64 * 4
_SHORT_SAMPLE = struct.Struct('<B32s13sIHHBHH')
_LONG_SAMPLE = struct.Struct('<B32s13sIIHBII')


def sample_struct(version: int) -> struct.Struct:
    return _SHORT_SAMPLE if version < 10 else _LONG_SAMPLE


def channel_limit(version: int) -> int:
    return 4 if version < 9 else 16 if version <= 11 else 32


def header_size(version: int) -> int:
    if version < 9:
        return 40
    return 41 + channel_limit(version) + (2 if version >= 13 else 0)


def check_dimensions(rows: list[int], channels: int) -> None:
    if min(rows) < 1 or max(rows) > 256 or sum(rows) * channels > 1_000_000:
        raise ValueError("invalid or excessive DSMI pattern dimensions")


@dataclass(frozen=True)
class Header:
    family: str
    version: int
    title: str
    channels: int
    samples: int
    orders: int
    patterns: int
    speed: int
    tempo: int
    restart: int = 0
    tracks: int = 0
    sample_offset: int = ASYLUM_HEADER


def read_header(data: bytes, size: int | None) -> Header:
    """Check the signature and fixed tables without decoding any cells or PCM."""
    if data.startswith(ASYLUM):
        if len(data) < ASYLUM_PATTERNS:
            raise ValueError("truncated Asylum header or sample table")
        speed, tempo, samples, patterns, orders, restart = data[32:38]
        if 0 < tempo < 32:
            raise ValueError("invalid Asylum initial tempo")
        if samples > 64 or not patterns or not orders:
            raise ValueError("invalid Asylum sample, pattern or order count")
        if restart >= orders or max(data[38:38 + orders]) >= patterns:
            raise ValueError("Asylum order or restart outside the song")
        end = ASYLUM_PATTERNS + patterns * ASYLUM_PATTERN_SIZE
        for i in range(samples):
            end += struct.unpack_from('<I', data, ASYLUM_HEADER + i * ASYLUM_SAMPLE.size + 25)[0]
        if size is not None and size < end:
            raise ValueError("truncated Asylum patterns or sample data")
        return Header('asylum', 1, '', 8, samples, orders, patterns, speed or 6, tempo or 125, restart)
    if not data.startswith(b'AMF') or len(data) < 4:
        raise ValueError("missing AMF signature")
    version = data[3]
    if version not in DSMI_VERSIONS:
        raise ValueError(f"unsupported DSMI AMF version {version} (expected 1 or 8-14)")
    length = header_size(version)
    if len(data) < length:
        raise ValueError("truncated DSMI header")
    samples, orders, tracks = struct.unpack_from('<BBH', data, 36)
    channels = data[40] if version >= 9 else 4
    if not 1 <= channels <= channel_limit(version) or not orders:
        raise ValueError("invalid DSMI channel or order count")
    tempo, speed = data[73:75] if version >= 13 else (125, 6)
    if 0 < tempo < 32:
        raise ValueError("invalid DSMI initial tempo")
    width = 2 * (channels + (version == 14))
    offset = length + orders * width
    end = offset + samples * sample_struct(version).size + tracks * 2
    if len(data) < offset or (size is not None and size < end):
        raise ValueError("truncated DSMI order, sample or track table")
    records = {data[pos:pos + width] for pos in range(length, offset, width)}
    if version == 14:
        check_dimensions([struct.unpack_from('<H', record)[0] for record in records], channels)
    return Header('dsmi', version, text_field(data[4:36]), channels, samples, orders, len(records),
                  speed or 6, tempo or 125, tracks=tracks, sample_offset=offset)


def track_layout(src: Peek, h: Header, size: int) -> tuple[tuple[int, ...], list[tuple[int, int]], int]:
    """Validate the map and physical track spans before expanding references."""
    fmt = sample_struct(h.version)
    sample_table = src.at(h.sample_offset, h.samples * fmt.size)
    if len(sample_table) != h.samples * fmt.size:
        raise ValueError("truncated DSMI sample table")
    remaining = size
    seen: set[int] = set()
    for slot, sample in enumerate(fmt.iter_unpack(sample_table), 1):
        kind, _, _, index, length = sample[:5]
        if kind not in (0, 1):
            raise ValueError(f"Unknown DSMI sample type {kind} in slot {slot}.")
        if kind and length:
            if not 1 <= index <= h.samples or index in seen:
                raise ValueError(f"Invalid DSMI PCM index {index} in slot {slot}.")
            seen.add(index)
            remaining -= length
    pos = h.sample_offset + len(sample_table)
    raw = src.at(pos, h.tracks * 2)
    pos += h.tracks * 2
    if pos > remaining or len(raw) != h.tracks * 2:
        raise ValueError("truncated DSMI track table or sample data")
    mapping = struct.unpack(f'<{h.tracks}H', raw)
    spans = []
    for _ in range(max(mapping, default=0)):
        count = src.at(pos, 3)
        if len(count) != 3:
            raise ValueError("truncated DSMI track length")
        pos += 3
        # Version 1 counts events before the terminating triplet.
        end = pos + 3 * (int.from_bytes(count, 'little') + (h.version == 1))
        if end > remaining:
            raise ValueError("truncated DSMI track events or sample data")
        spans.append((pos, end))
        pos = end
    return mapping, spans, pos


def _probe_amf(path: str | bytes, src: Peek) -> ProbeResult:
    from .probe import ProbeResult

    try:
        size = src.known_size
        h = read_header(src.head, size)
        if size is not None and h.family == 'dsmi':
            track_layout(src, h, size)
    except ValueError as exc:
        return ProbeResult(path, 'amf', False, None, (), (f"Not an AMF module: {exc}.",), {})
    return ProbeResult(path, 'amf', True, 'AMFSong', (), (), {
        'family': h.family, 'version': h.version, 'songname': h.title, 'n_samples': h.samples,
        'n_channels': h.channels, 'n_patterns': h.patterns, 'n_orders': h.orders,
        'default_speed': h.speed, 'default_tempo': h.tempo,
    })
