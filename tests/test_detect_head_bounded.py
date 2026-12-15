"""detect_format stays within the first 64 KiB of a module, plus its size and a few small ranges (#333)."""

from __future__ import annotations

import gzip
import io
import struct
import tracemalloc

import pytest

import nodmod
from nodmod import detect_format, probe_file

_HEAD = 1 << 16
_BIG = 80 * 1000 * 1000


class _Synthetic(io.RawIOBase):
    """A seekable file of ``size`` bytes: ``start``, then zeros (with ``tail``: ``{offset: bytes}`` placed
    there), none of it held in memory.
    Records the furthest byte read and the bytes read in all."""

    def __init__(self, start: bytes, size: int, tail: dict[int, bytes] | None = None) -> None:
        self._start, self._size, self._pos = start, size, 0
        self._tail = tail or {}
        self.furthest = self.total = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._pos = offset if whence == io.SEEK_SET else (self._pos + offset if whence == io.SEEK_CUR
                                                         else self._size + offset)
        return self._pos

    def readinto(self, buffer) -> int:
        n = max(0, min(len(buffer), self._size - self._pos))
        view = memoryview(buffer)
        view[:n] = bytes(n)
        lo, hi = self._pos, self._pos + n
        if lo < len(self._start):
            part = self._start[lo:hi]
            view[:len(part)] = part
        for at, data in self._tail.items():
            s, e = max(lo, at), min(hi, at + len(data))
            if s < e:
                view[s - lo:e - lo] = data[s - at:e - at]
        self._pos = hi
        self.furthest = max(self.furthest, hi)
        self.total += n
        return n


def _detect(start: bytes, size: int = _BIG, tail: dict[int, bytes] | None = None,
            filename: str = '') -> tuple[str | None, _Synthetic, int]:
    stream = _Synthetic(start, size, tail)
    tracemalloc.start()
    try:
        found = detect_format(stream, filename=filename)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return found, stream, peak


def _c669(n_patterns: int) -> bytes:
    """A 669 header with one sample and ``n_patterns`` patterns (each 1,536 bytes)."""
    head = bytearray(0x1F1)
    head[:2] = b'if'
    head[110], head[111], head[112] = 1, n_patterns, 0
    head[113:241] = bytes(range(n_patterns)) + b'\xff' * (128 - n_patterns)
    head[241:369] = bytes([4]) * 128
    head[369:497] = bytes([63]) * 128
    sample = bytearray(25)
    struct.pack_into('<I', sample, 13, 1000)
    return bytes(head + sample)


def _check_bounded(stream: _Synthetic, peak: int, extra: int = 4096) -> None:
    assert stream.total <= _HEAD + extra, (stream.furthest, stream.total)
    assert peak < 2 * 1024 * 1024


def test_669_whose_patterns_run_past_the_head_is_detected_from_the_head_and_the_size() -> None:
    found, stream, peak = _detect(_c669(100))           # 100 patterns: 154 KB of them
    assert found == '669'
    assert stream.furthest <= _HEAD
    _check_bounded(stream, peak)


def test_669_cut_inside_its_patterns_is_still_refused_by_detection() -> None:
    found, stream, _ = _detect(_c669(100), size=_HEAD + 1000)
    assert found is None
    assert stream.furthest <= _HEAD


@pytest.mark.parametrize('start', [
    b'if' + bytes(200), b'JN' + b'\x01' * 600,                         # 669 signatures, no valid header
    b'MTM\x10' + bytes(100), b'DBM0' + bytes(100), b'DMDL\x00' + bytes(100),
    b'Extreme\x00\x01' + bytes(100), b'AMShdr\x1a\x00\x02\x02' + bytes(100),
    bytes(60) + b'IM10' + bytes(600), bytes(20) + b'ABCDEFGH' + bytes(32) + b'SCRM' + bytes(100),
    b'MMD0' + bytes(100),
])
def test_80_mb_file_with_a_signature_is_detected_from_its_head(start: bytes) -> None:
    _, stream, peak = _detect(start)
    _check_bounded(stream, peak)


def test_80_mb_non_module_starting_with_if_peaks_far_below_its_size(tmp_path) -> None:
    path = tmp_path / 'big.bin'
    with open(path, 'wb') as handle:
        handle.write(b'if')
        handle.seek(_BIG - 1)
        handle.write(b'\x00')
    tracemalloc.start()
    try:
        assert detect_format(path) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024


def _dbm_with_info_past_the_head(n_channels: int = 4) -> tuple[bytes, dict[int, bytes]]:
    name = b'NAME' + struct.pack('>I', 70000)
    info_at = 8 + 8 + 70000
    info = b'INFO' + struct.pack('>I', 10) + struct.pack('>5H', 1, 1, 1, 1, n_channels)
    return b'DBM0\x03\x00\x00\x00' + name, {info_at: info}


def test_dbm_whose_info_chunk_lies_past_the_head_reads_only_its_chunk_headers() -> None:
    start, tail = _dbm_with_info_past_the_head()
    found, stream, peak = _detect(start, tail=tail)
    assert found == 'dbm'
    _check_bounded(stream, peak)
    start, tail = _dbm_with_info_past_the_head(n_channels=200)   # more channels than nodmod loads
    found, stream, _ = _detect(start, tail=tail, filename='x.bin')
    assert found == 'dbm'                                        # (as a damaged one, as before)
    assert stream.total <= _HEAD + 4096


def test_mdl_whose_info_chunk_lies_past_the_head_reads_only_its_chunk_headers() -> None:
    start = b'DMDL\x10' + b'ME' + struct.pack('<I', 70000)
    info = b'IN' + struct.pack('<I', 91) + bytes(91)
    found, stream, peak = _detect(start, tail={5 + 6 + 70000: info})
    assert found == 'mdl'
    _check_bounded(stream, peak)


def test_detection_of_a_long_669_matches_probe_and_load(tmp_path) -> None:
    song = nodmod.Composer669Song()
    data = _c669(60)
    data += bytes(60 * 1536) + bytes(1000)
    path = tmp_path / 'x.bin'
    path.write_bytes(data)
    assert len(data) > _HEAD
    assert detect_format(path) == '669'
    assert probe_file(path).supported
    song.load(str(path))
    cut = tmp_path / 'cut.bin'
    cut.write_bytes(data[:_HEAD + 100])
    assert detect_format(cut) is None
    assert not probe_file(cut).supported


def test_gzip_of_a_long_669_is_detected_from_its_first_64_kib(tmp_path) -> None:
    data = _c669(100) + bytes(100 * 1536 + 1000)
    path = tmp_path / 'x.669.gz'
    path.write_bytes(gzip.compress(data))
    assert detect_format(path) == '669'
