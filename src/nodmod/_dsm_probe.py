"""Walk the DSIK chunk table without decoding pattern cells or sample data."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._module_io import Peek

if TYPE_CHECKING:
    from .probe import ProbeResult


@dataclass(frozen=True)
class Directory:
    song: bytes
    chunks: list[tuple[bytes, int, int]]
    end: int

    @property
    def counts(self) -> tuple[int, int, int, int]:
        return struct.unpack_from('<4H', self.song, 36)


def directory(src: Peek) -> Directory:
    head = src.head
    if head[:4] != b'RIFF' or head[8:12] != b'DSMF':
        raise ValueError("Missing DSM RIFF/DSMF signature.")
    end = 8 + int.from_bytes(head[4:8], 'little')
    size = src.known_size
    if size is not None and end > size:
        raise ValueError("DSM RIFF length exceeds the file.")
    chunks: list[tuple[bytes, int, int]] = []
    pos = 12
    song = b''
    samples = patterns = 0
    while pos < end:
        if len(chunks) >= 4096:
            raise ValueError("Too many DSM chunks.")
        raw = src.at(pos, 8)
        if len(raw) != 8:
            raise ValueError("Truncated DSM chunk header.")
        tag, length = struct.unpack('<4sI', raw)
        pos += 8
        if pos + length > end:
            raise ValueError(f"DSM chunk {tag!r} extends beyond RIFF.")
        if tag == b'SONG':
            if song or length < 192:
                raise ValueError("Duplicate or incomplete DSM SONG chunk.")
            song = src.at(pos, 192)
            if len(song) < 192:
                raise ValueError("Truncated DSM song header.")
        elif tag == b'PATT':
            patterns += 1
            if length < 66 or length > 65535 or int.from_bytes(src.at(pos, 2), 'little') != length:
                raise ValueError("Invalid DSM pattern length.")
        elif tag == b'INST':
            samples += 1
            sample = src.at(pos, min(64, length))
            if len(sample) != 64 or int.from_bytes(sample[16:20], 'little') > length - 64:
                raise ValueError("Truncated DSM sample.")
            if int.from_bytes(sample[13:15], 'little') & ~3:
                raise ValueError("Unsupported DSM sample encoding.")
        chunks.append((tag, pos, length))
        pos += length  # DSIK does not pad odd-sized chunks to word boundaries.
    if not song or (size is None and not src.at(end - 1, 1)):
        raise ValueError("Missing or incomplete DSM song.")
    result = Directory(song, chunks, end)
    count, nsmp, npat, channels = result.counts
    if not (1 <= count <= 128 and 1 <= channels <= 16 and nsmp <= 255 and 1 <= npat <= 254):
        raise ValueError("Invalid DSM order, channel, sample or pattern count.")
    if samples != nsmp or patterns != npat:
        raise ValueError("DSM chunk counts disagree with SONG.")
    if not song[46] or song[47] < 32:
        raise ValueError("Invalid DSM initial speed or tempo.")
    return result


def _probe_dsm(path: str | bytes, src: Peek) -> ProbeResult:
    from .probe import ProbeResult
    try:
        table = directory(src)
    except ValueError as exc:
        return ProbeResult(path, 'dsm', False, None, (), (str(exc),), {})
    orders, samples, patterns, channels = table.counts
    metadata = dict(songname=table.song[:28].partition(b'\0')[0].decode('latin1').rstrip(' '),
                    n_orders=orders, n_samples=samples, n_patterns=patterns, n_channels=channels,
                    default_speed=table.song[46], default_tempo=table.song[47])
    return ProbeResult(path, 'dsm', True, 'DSMSong', (), (), metadata)
