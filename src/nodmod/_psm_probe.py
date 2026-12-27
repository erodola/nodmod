"""PSM layouts. Inspect the address tables without reading the sample bodies."""
from __future__ import annotations

import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._module_io import Peek
    from .probe import ProbeResult

Read = Callable[[int, int], bytes]
MAX_PATTERNS = 1000
MAX_CELLS = 4_194_304
MAX_SEQUENCES = 256
MAX_ORDERS = 4096
MAX_SAMPLES = 255
MAX_CHANNELS = 32


@dataclass(frozen=True)
class Block:
    tag: bytes
    start: int
    end: int

    def body(self, data: bytes) -> bytes:
        return data[self.start:self.end]


@dataclass
class Layout:
    dialect: str
    title: str = ''
    channels: int = 0
    orders: int = 0
    chunks: list[Block] = field(default_factory=list)
    patterns: dict[int, Block] = field(default_factory=dict)
    samples: dict[int, Block] = field(default_factory=dict)
    songs: list[Block] = field(default_factory=list)


def title_text(value: bytes) -> str:
    """PSM titles can have NULs inside them, even in the first position."""
    return value.rstrip(b' \0').decode('latin-1')


def word(data: bytes, pos: int) -> int:
    return int.from_bytes(data[pos:pos + 2], 'little')


def dword(data: bytes, pos: int) -> int:
    return int.from_bytes(data[pos:pos + 4], 'little')


def pattern_number(raw: bytes) -> int:
    prefix = b'PATT' if len(raw) == 8 else b'P'
    digits = raw[len(prefix):].rstrip(b' \0')
    if not raw.startswith(prefix) or not digits.isdigit() or int(digits) >= MAX_PATTERNS:
        raise ValueError(f'Invalid PSM pattern identifier {raw!r}.')
    return int(digits)


def chunks(read: Read, pos: int, end: int) -> Iterator[Block]:
    count = 0
    while pos < end:
        count += 1
        if count > 4096:
            raise ValueError('Too many PSM chunks.')
        if end - pos < 8:
            raise ValueError('Truncated PSM chunk header.')
        header = read(pos, 8)
        stop = pos + 8 + dword(header, 4)
        if stop > end:
            raise ValueError(f'Truncated PSM {header[:4]!r} chunk.')
        yield Block(header[:4], pos + 8, stop)
        pos = stop


def operations(data: bytes, wide: bool) -> Iterator[bytes]:
    """The first word is advisory. Chunk size bounds the actual program."""
    lengths = {0: 1, 1: 9 if wide else 5, 2: 7, 3: 4, 4: 3, 5: 3, 6: 2, 7: 2, 8: 2, 12: 7, 13: 4, 14: 3}
    pos = 2
    while pos < len(data):
        size = lengths.get(data[pos])
        if size is None or pos + size > len(data):
            raise ValueError(f'Invalid PSM order command at byte {pos}.')
        yield data[pos:pos + size]
        pos += size


def _legacy(read: Read, size: int) -> Layout:
    if size < 146:
        raise ValueError('Truncated PSM16 header.')
    header = read(0, 146)
    if header[63] != 26 or header[65] not in (1, 16) or header[66] != 0:
        raise ValueError('Unsupported PSM16 header version.')
    _, orders, pats, samples, play, channels, order, pan, pat, smp, _, total = struct.unpack_from('<6H6I', header, 70)
    channels = max(channels, play)
    if not (1 <= orders <= 256 and 1 <= pats <= 255 and 1 <= channels <= 32 and samples <= MAX_SAMPLES):
        raise ValueError('Invalid PSM16 table counts.')
    if any(n and (off < 146 or off + n > size) for off, n in (
            (order, orders), (pan, channels if pan else 0), (pat, total), (smp, 64 * samples))):
        raise ValueError('PSM16 table outside the module.')
    if max(read(order, orders)) >= pats:
        raise ValueError('PSM16 order names a missing pattern.')
    layout = Layout('old', title_text(header[4:63]), channels, orders)
    end = pat + total
    for number in range(pats):
        if pat + 4 > end:
            raise ValueError('Truncated PSM16 pattern header.')
        length, rows, width = struct.unpack('<HBB', read(pat, 4))
        if length < 4 + rows or not 1 <= rows <= 64 or not 1 <= width <= 32 or pat + length > end:
            raise ValueError('Invalid PSM16 pattern size.')
        layout.patterns[number] = Block(b'PPAT', pat, pat + length)
        pat += (length + 15) & ~15
    for start in range(smp, smp + 64 * samples, 64):
        h = read(start, 64)
        slot = word(h, 45)
        if not 1 <= slot <= MAX_SAMPLES or slot in layout.samples:
            raise ValueError('Invalid or duplicate PSM16 sample number.')
        if h[47] & 0x45:
            raise ValueError('Unsupported PSM16 sample encoding.')
        if dword(h, 37) + dword(h, 48) > size:
            raise ValueError('Truncated PSM16 sample.')
        layout.samples[slot] = Block(b'PSAH', start, start + 64)
    spans = [(dword(h, 37), dword(h, 37) + dword(h, 48)) for block in layout.samples.values()
             if (h := read(block.start, 64)) and dword(h, 48)]
    spans.extend([(order, order + orders), (dword(header, 90), end), (smp, smp + 64 * samples)])
    if pan:
        spans.append((pan, pan + channels))
    last = 146
    for left, right in sorted(spans):
        if right > left:
            if left < last:
                raise ValueError('Overlapping PSM16 data blocks.')
            last = right
    return layout


def inspect(read: Read, size: int) -> Layout:
    header = read(0, 12)
    if header.startswith(b'PSM\xfe'):
        return _legacy(read, size)
    if header[:4] != b'PSM ' or header[8:12] != b'FILE' or dword(header, 4) + 12 != size:
        raise ValueError('Missing PSM FILE header or invalid file length.')
    layout = Layout('file')
    layout.chunks = list(chunks(read, 12, size))
    width = 0
    rows_total = 0
    for block in layout.chunks:
        length = block.end - block.start
        if block.tag == b'PBOD':
            h = read(block.start, min(length, 14))
            w = 8 if h[4:8] == b'PATT' else 4
            if (width and w != width) or length < 6 + w or dword(h, 0) != length:
                raise ValueError('Invalid PSM pattern header.')
            width = w
            rows = word(h, w + 4)
            rows_total += rows
            number = pattern_number(h[4:4 + w])
            if not 1 <= rows <= 1024 or length < 6 + w + rows * 2 or number in layout.patterns:
                raise ValueError('Invalid PSM row count or duplicate pattern.')
            layout.patterns[number] = block
        elif block.tag == b'TITL':
            layout.title = title_text(read(block.start, min(256, length)))
        elif block.tag == b'SONG':
            if length < 11 or len(layout.songs) >= MAX_SEQUENCES:
                raise ValueError('Invalid PSM song header or too many sequences.')
            compression, channels = read(block.start + 9, 2)
            if compression != 1 or not 1 <= channels <= MAX_CHANNELS:
                raise ValueError('Unsupported PSM song compression or channel count.')
            layout.channels = max(channels, layout.channels)
            layout.songs.append(block)
    if not layout.songs or not layout.patterns or rows_total * layout.channels > MAX_CELLS:
        raise ValueError('Missing PSM songs or invalid pattern grid size.')
    wide = width == 8
    if wide:
        layout.dialect = 'sinaria'
    for block in layout.chunks:
        if block.tag != b'DSMP':
            continue
        if block.end - block.start < 96:
            raise ValueError('Truncated PSM sample header.')
        h = read(block.start + (56 if wide else 52), 6)
        slot = word(h, 0) + 1
        if slot > MAX_SAMPLES or slot in layout.samples:
            raise ValueError('Invalid or duplicate PSM sample number.')
        if dword(h, 2) > block.end - block.start - 96:
            raise ValueError('Truncated PSM sample body.')
        layout.samples[slot] = block
    for song in layout.songs:
        seen = False
        for part in chunks(read, song.start + 11, song.end):
            if part.tag != b'OPLH':
                continue
            if seen or not 2 <= part.end - part.start <= 65536:
                raise ValueError('Invalid PSM order program length or duplicate order program.')
            seen = True
            count = 0
            for op in operations(read(part.start, part.end - part.start), wide):
                if op[0] == 1:
                    if pattern_number(op[1:]) not in layout.patterns:
                        raise ValueError('PSM order names a missing pattern.')
                    count += 1
            if not count or count > MAX_ORDERS:
                raise ValueError('Invalid PSM order count.')
            if song == layout.songs[0]:
                layout.orders = count
        if not seen:
            raise ValueError('Missing PSM order program.')
    return layout


def _probe_psm(path: str | bytes, src: Peek) -> ProbeResult:
    from .probe import ProbeResult

    try:
        layout = inspect(src.at, src.size)
    except ValueError as exc:
        return ProbeResult(path, 'psm', False, None, (), (str(exc),), {})
    return ProbeResult(path, 'psm', True, 'PSMSong', (), (), {
        'songname': layout.title, 'dialect': layout.dialect,
        'n_channels': layout.channels, 'n_orders': layout.orders, 'n_patterns': len(layout.patterns),
        'n_samples': len(layout.samples), 'n_sequences': len(layout.songs) or 1,
    })
