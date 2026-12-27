"""Bounded walks of the big-endian GTK tables and GT2 chunk directory."""
from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ._song_util import _check_field, _decode_padded

if TYPE_CHECKING:
    from ._module_io import Peek
    from .probe import ProbeResult

Read = Callable[[int, int], bytes]
MAX_PATTERNS = 256
MAX_ORDERS = 256
MAX_CHANNELS = 32
MAX_ROWS = 256
MAX_SLOTS = 255
MAX_CHUNKS = 4096
MAX_CELLS = 1_048_576
SIDECARS = (b'PAIN', b'PAFX', b'PAMI')


@dataclass(frozen=True)
class Block:
    tag: bytes
    start: int
    end: int
    slot: int = 0


@dataclass
class Layout:
    version: int
    title: str
    channels: int = 0
    restart: int = 0
    orders: tuple[int, ...] = ()
    patterns: dict[int, Block] = field(default_factory=dict)
    samples: dict[int, Block] = field(default_factory=dict)
    instruments: dict[int, Block] = field(default_factory=dict)
    chunks: list[Block] = field(default_factory=list)
    rows: int = 0
    table: int = 0
    end: int = 0


def word(h: bytes | bytearray, pos: int) -> int:
    return int.from_bytes(h[pos:pos + 2], 'big')


def dword(h: bytes, pos: int) -> int:
    return int.from_bytes(h[pos:pos + 4], 'big')


def _grid(rows: int, channels: int, cells: int) -> None:
    if not 1 <= rows <= MAX_ROWS or not 1 <= channels <= MAX_CHANNELS or cells > MAX_CELLS:
        raise ValueError('Invalid Graoumf pattern dimensions or excessive cell count.')


def inspect_gtk(read: Read, size: int) -> Layout:
    head = read(0, 206)
    if len(head) != 206 or head[:3] != b'GTK' or head[3] not in (1, 2, 3, 4):
        raise ValueError('Expected a complete GTK v1–4 header.')
    n, rows, channels, count, restart = struct.unpack_from('>5H', head, 196)
    if n > MAX_SLOTS or not 1 <= count <= MAX_ORDERS:
        raise ValueError('Invalid GTK sample or order count.')
    info = Layout(head[3], _decode_padded(head[4:36]), channels, restart, rows=rows)
    stride = 48 if info.version < 3 else 64
    info.table = 206 + n * stride
    tables = read(206, n * stride + 512)
    if len(tables) != n * stride + 512:
        raise ValueError('Truncated GTK sample or order table.')
    info.orders = struct.unpack_from(f'>{count}H', tables, n * stride)
    patterns = max(info.orders) + 1
    if patterns > MAX_PATTERNS:
        raise ValueError('Invalid GTK pattern number.')
    cells = rows * channels
    _grid(rows, channels, cells * patterns)
    pos = info.table + 512
    step = cells * (5 if info.version == 4 else 4)
    if pos + patterns * step > size:
        raise ValueError('Truncated GTK patterns.')
    for i in range(patterns):
        info.patterns[i] = Block(b'', pos, pos + step, i)
        pos += step
    for i in range(1, n + 1):
        length = dword(tables, stride * i - 16)
        width = 1 if info.version == 1 else word(tables, stride * i - 20)
        if length and (width not in (1, 2) or length % width or pos + length > size):
            raise ValueError(f'Invalid GTK sample {i} width or extent.')
        info.samples[i] = Block(b'', pos, pos + length, i)
        pos += length
    info.end = pos
    return info


def _check_sample(head: bytes, length: int, slot: int) -> None:
    if head[:4] == b'SAMP':
        if length < 64 or word(head, 62):
            raise ValueError('Invalid GT2 sample header or unsupported coding.')
        bits = word(head, 42)
        width = (bits // 8) * (1 + (word(head, 38) & 1))
        count = dword(head, 46)
        if bits not in (8, 16) or count % width or 64 + count > length:
            raise ValueError(f'Invalid GT2 sample {slot} width or length.')
    else:
        if length < 86 or word(head, 38) != 0:
            raise ValueError('Truncated or external GT2 sample.')
        bits, channels, offset = word(head, 40), word(head, 44), dword(head, 82)
        if bits not in (8, 16) or channels not in (1, 2) or not 86 <= offset <= length:
            raise ValueError('Invalid GT2 SAM2 dimensions.')
        if offset + dword(head, 66) * channels * (bits // 8) > length:
            raise ValueError(f'Truncated GT2 sample {slot}.')


def check_gt2_timing(speed: int, tempo: int) -> None:
    _check_field('GT2 initial speed', speed, 1, 255)
    _check_field('GT2 initial tempo', tempo, 32, 255)


def inspect_gt2(read: Read, size: int) -> Layout:
    head = read(0, 228)
    if len(head) != 228 or head[:3] != b'GT2' or head[3] not in (1, 2, 3, 4, 6, 7, 8, 9):
        raise ValueError('Expected a complete GT2 header of a supported version.')
    info = Layout(head[3], _decode_padded(head[8:40]))
    pos = cells = 0
    count = None
    tracks: set[int] = set()
    seen: set[tuple[bytes, int]] = set()
    while pos < size:
        prefix = read(pos, 8)
        if pos and prefix == bytes(8):
            break  # optional zero padding after the directory
        if len(info.chunks) >= MAX_CHUNKS:
            raise ValueError('Too many GT2 chunks.')
        tag, length = prefix[:4], dword(prefix, 4)
        if length < 8 or pos + length > size:
            raise ValueError('Invalid GT2 chunk length.')
        slot = 0
        if not pos:
            if length < (236 if info.version < 6 else 228):
                raise ValueError('Truncated GT2 header.')
            if info.version < 6:
                h = read(228, 8)
                check_gt2_timing(word(h, 0), word(h, 2))
                if 236 + 2 * word(h, 6) > length:
                    raise ValueError('Truncated GT2 channel panning table.')
        elif tag in (b'PATS', b'SONG', b'TCN2'):
            if (tag, 0) in seen or length < (16 if tag == b'TCN2' else 12):
                raise ValueError('Truncated or duplicate GT2 song settings.')
            h = read(pos, 16 if tag == b'TCN2' else 12)
            if tag == b'PATS':
                info.channels, count = word(h, 8), word(h, 10)
                if not 1 <= info.channels <= MAX_CHANNELS or not 1 <= count <= MAX_PATTERNS:
                    raise ValueError('Invalid GT2 pattern or channel count.')
            elif tag == b'SONG':
                n, info.restart = word(h, 8), word(h, 10)
                if not 1 <= n <= MAX_ORDERS or length < 12 + n * 2:
                    raise ValueError('Invalid GT2 order count.')
                info.orders = struct.unpack(f'>{n}H', read(pos + 12, 2 * n))
            elif info.version >= 6:
                check_gt2_timing(word(h, 14), word(h, 10))
        elif tag == b'TVOL':
            if (tag, 0) in seen or length < 10 or 10 + 2 * word(read(pos, 10), 8) > length:
                raise ValueError('Truncated or duplicate GT2 channel volume table.')
        elif tag in SIDECARS:
            if length < 10:
                raise ValueError('Truncated GT2 pattern extension.')
            slot = word(read(pos, 10), 8)
            if (tag, slot) in seen:
                raise ValueError('Invalid duplicate GT2 pattern extension.')
        elif tag == b'PATD':
            if length < 32:
                raise ValueError('Truncated GT2 pattern header.')
            h = read(pos, 32)
            slot = word(h, 8)
            coding, rows, channels = struct.unpack_from('>3H', h, 26)
            cells += rows * channels
            _grid(rows, channels, cells)
            tracks.add(channels)
            if slot >= MAX_PATTERNS or slot in info.patterns or coding not in (0, 1):
                raise ValueError('Invalid GT2 pattern number or coding.')
            if 32 + 5 * rows * channels > length:
                raise ValueError('Truncated GT2 pattern.')
            info.patterns[slot] = Block(tag, pos, pos + length, slot)
        elif tag in (b'SAMP', b'SAM2', b'INST', b'VENV', b'TENV', b'PENV'):
            h = read(pos, min(86, length))
            slot = word(h, 8)
            if not 1 <= slot <= MAX_SLOTS or (tag, slot) in seen:
                raise ValueError('Invalid or duplicate GT2 slot number.')
            if tag in (b'SAMP', b'SAM2'):
                if slot in info.samples:
                    raise ValueError('Duplicate GT2 sample number.')
                _check_sample(h, length, slot)
                info.samples[slot] = Block(tag, pos, pos + length, slot)
            elif tag == b'INST':
                if length < 316:
                    raise ValueError('Truncated GT2 instrument.')
                info.instruments[slot] = Block(tag, pos, pos + length, slot)
            elif length < 32:
                raise ValueError('Truncated GT2 envelope.')
        seen.add((tag, slot))
        info.chunks.append(Block(tag, pos, pos + length, slot))
        pos += length
        if tag == b'ENDC':
            break
    if not info.orders or count is None or tracks != {info.channels} or sorted(info.patterns) != list(range(count)):
        raise ValueError('Missing or inconsistent GT2 song and pattern tables.')
    if max(info.orders) >= count:
        raise ValueError('GT2 order references a missing pattern.')
    info.end = pos
    return info


def _probe(path: str | bytes, src: Peek, fmt: str) -> ProbeResult:
    from .probe import ProbeResult
    try:
        info = (inspect_gtk if fmt == 'gtk' else inspect_gt2)(src.at, src.size)
    except ValueError as exc:
        return ProbeResult(path, fmt, False, None, (), (str(exc),), {})
    return ProbeResult(path, fmt, True, fmt.upper() + 'Song', (), (), {
        'songname': info.title, 'version': info.version, 'n_channels': info.channels,
        'n_orders': len(info.orders), 'n_patterns': len(info.patterns),
        'n_samples': max(info.samples, default=0), 'n_instruments': max(info.instruments, default=0),
    })


def _probe_gtk(path: str | bytes, src: Peek) -> ProbeResult:
    return _probe(path, src, 'gtk')


def _probe_gt2(path: str | bytes, src: Peek) -> ProbeResult:
    return _probe(path, src, 'gt2')
