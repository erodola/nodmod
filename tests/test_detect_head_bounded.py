"""detect_format stays within the first 64 KiB of a module, plus its size and a few small ranges (#333)."""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import random
import struct
import tracemalloc
import zipfile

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


class _Pipe(io.RawIOBase):
    """A stream that cannot seek."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        return self._data.readinto(buffer)


def _impm(body: int, marker_from_end: int | None) -> bytes:
    """An IMPM file with an MPTM version, ``body`` bytes long; ``marker_from_end``: where the ``228`` its last
    4 bytes point to lies (None: no such pointer)."""
    data = bytearray(b'IMPM' + bytes(0x24) + b'\x89\x08' + bytes(body))
    if marker_from_end is not None:
        ptr = len(data) - marker_from_end
        data[ptr:ptr + 3] = b'228'
        data[-4:] = struct.pack('<I', ptr)
    return bytes(data)


def _peak(fn) -> tuple[object, int]:
    tracemalloc.start()
    try:
        result = fn()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_mptm_check_in_a_container_streams_to_the_end_without_keeping_it() -> None:
    # #333 follow-up: the IT / MPTM check needs the module's last 4 bytes; in a container, detection held
    # the whole decompressed module (20 MB here).
    packed = gzip.compress(_impm(20_000_000, None))
    found, peak = _peak(lambda: detect_format(io.BytesIO(packed), filename='x.it.gz'))
    assert found == 'it' and peak < 6_000_000
    found, peak = _peak(lambda: nodmod.detect_format_from_bytes(packed))
    assert found == 'it' and peak < 6_000_000
    found, peak = _peak(lambda: detect_format(gzip.GzipFile(fileobj=_Pipe(packed))))   # (only seeks forward)
    assert found == 'it' and peak < 6_000_000


@pytest.mark.parametrize('marker_from_end', [100, 2_000_000])
def test_mptm_detected_in_a_container_wherever_its_data_lies(marker_from_end) -> None:
    data = _impm(3_000_000, marker_from_end)
    packed = gzip.compress(data)
    assert nodmod.detect_format_from_bytes(data) == 'mptm'
    assert nodmod.detect_format_from_bytes(packed) == 'mptm'
    assert detect_format(io.BytesIO(packed)) == 'mptm'
    stream = gzip.GzipFile(fileobj=_Pipe(packed))
    # A stream that only seeks forward keeps the last 256 KiB once read to its end: MPTM data before
    # them is not looked for (corpus MPTM files have it within 22 KB of the end).
    assert detect_format(stream) == ('mptm' if marker_from_end < (1 << 18) else 'it')


def test_a_container_streamed_to_its_end_still_reads_whole() -> None:
    from nodmod import _containers, _module_io
    data = _impm(500_000, 300_000)
    with _containers.unwrap(_module_io.Peek.of(gzip.compress(data)), 'x.gz', 1 << 26) as inner:
        src = inner.src
        assert src.end(4, keep=False) == (len(data), data[-4:])
        assert src.at(len(data) - 300_000, 3) == b'228' and src.at(70_000, 10) == data[70_000:70_010]
        assert src.size == len(data) and src.whole() == data


class _SyntheticPipe(_Synthetic):
    """``_Synthetic`` as a stream that cannot seek (a pipe)."""

    def seekable(self) -> bool:
        return False

    def tell(self) -> int:
        raise OSError("not seekable")

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        raise OSError("not seekable")


@pytest.mark.parametrize('start, expected', [(_c669(100), '669'), (b'if' + bytes(200), None),
                                             (b'MTM\x10' + bytes(100), 'mtm'), (b'DBM0' + bytes(100), 'dbm')])
def test_a_stream_that_cannot_seek_is_detected_from_its_head(start, expected) -> None:
    # #333 follow-up: such a stream was read whole (80 MB here) before detection.
    stream = _SyntheticPipe(start, _BIG)
    found, peak = _peak(lambda: detect_format(stream))
    assert found == expected
    assert stream.total <= _HEAD and peak < 2 * 1024 * 1024


def test_mptm_in_a_stream_that_cannot_seek_is_read_to_its_end_without_keeping_it() -> None:
    size = 20_000_000
    marker = size - 1000
    stream = _SyntheticPipe(b'IMPM' + bytes(0x24) + b'\x89\x08', size,
                            {marker: b'228', size - 4: struct.pack('<I', marker)})
    found, peak = _peak(lambda: detect_format(stream))
    assert found == 'mptm' and peak < 4_000_000
    stream = _SyntheticPipe(b'IMPM' + bytes(0x24) + b'\x89\x08', size)
    assert detect_format(stream) == 'it'


def test_probe_and_load_read_a_stream_that_cannot_seek_as_far_as_they_need(tmp_path) -> None:
    data = _c669(60) + bytes(60 * 1536) + bytes(1000)
    stream = _Pipe(data)
    assert probe_file(stream, filename='x.669').supported
    song = nodmod.load_song(_Pipe(data), filename='x.669')
    assert type(song) is nodmod.Composer669Song
    packed = gzip.compress(data)
    assert detect_format(_Pipe(packed)) == '669' and probe_file(_Pipe(packed)).supported
    assert type(nodmod.load_song(_Pipe(packed))) is nodmod.Composer669Song


def _info_at_the_head_end(name: str, body: int = 40_000_000) -> bytes:
    """A DigiBooster Pro or Digitrakker module whose song information chunk header ends within the last
    bytes of the first 64 KiB (its payload runs past them), then a ``body``-byte chunk."""
    if name == 'dbm':
        start = b'DBM0\x02\x00\x00\x00'
        name_chunk = b'NAME' + struct.pack('>I', 65524 - 16) + bytes(65524 - 16)
        info = b'INFO' + struct.pack('>I', 210) + struct.pack('>5H', 1, 1, 1, 1, 4) + bytes(200)
        return start + name_chunk + info + b'SONG' + struct.pack('>I', body) + bytes(body)
    start = b'DMDL\x10'
    me = b'ME' + struct.pack('<I', 65526 - 11) + bytes(65526 - 11)
    return start + me + b'IN' + struct.pack('<I', 91) + bytes(91) + b'PA' + struct.pack('<I', body) + bytes(body)


@pytest.mark.parametrize('name', ['dbm', 'mdl'])
def test_info_chunk_past_the_head_of_a_compressed_module_is_read_on_to_its_end_only(name) -> None:
    # #333 audit: the payload read past the head decompressed (or read) the whole module: 88 MB.
    packed = gzip.compress(_info_at_the_head_end(name), compresslevel=1)
    found, peak = _peak(lambda: detect_format(io.BytesIO(packed)))
    assert found == name and peak < 3_000_000
    found, peak = _peak(lambda: detect_format(gzip.GzipFile(fileobj=_Pipe(packed))))    # (only seeks forward)
    assert found == name and peak < 3_000_000
    found, peak = _peak(lambda: detect_format(_Pipe(packed)))
    assert found == name and peak < 3_000_000


def test_compressed_mptm_in_a_pipe_is_streamed_not_held() -> None:
    # #333 audit: the pipe's compressed bytes were all kept (and joined over and over).
    data = bytearray(_impm(10_000_000, 1000))
    data[100:-2000] = random.Random(1).randbytes(len(data) - 2100)     # (compressed, still about 10 MB)
    for packer, most in ((lambda raw: gzip.compress(raw, compresslevel=1), 4_000_000),
                         (lambda raw: lzma.compress(raw, preset=0), 6_000_000)):    # (xz: its own dictionary)
        packed = packer(bytes(data))
        assert len(packed) > 9_000_000
        found, peak = _peak(lambda: detect_format(_Pipe(packed)))
        assert found == 'mptm' and peak < most
    assert detect_format(_Pipe(bz2.compress(_impm(1_000_000, 1000)))) == 'mptm'
    data = bytearray(_impm(3_000_000, 2_000_000))
    data[100:-2_000_100] = random.Random(2).randbytes(len(data) - 2_000_200)
    packed = gzip.compress(bytes(data), compresslevel=1)
    assert len(packed) > 1_000_000
    assert detect_format(io.BytesIO(packed)) == 'mptm'      # (read again from the start)
    assert detect_format(_Pipe(packed)) == "it"             # (a pipe cannot be: not looked for)
    assert probe_file(_Pipe(packed)).detected_format == 'mptm'   # (probe_file keeps what it reads)


def test_zip_in_a_pipe_is_read_to_its_end() -> None:
    data = _impm(3_000_000, 1000)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('x.mptm', data)
    stream = _Pipe(buffer.getvalue())
    assert detect_format(stream) == 'mptm' and stream.read() == b''


class _NoSeekBack(io.RawIOBase):
    """Says it can seek, and seeks to its end, but not back."""

    def __init__(self, data: bytes) -> None:
        self._data, self._pos = data, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        target = offset if whence == io.SEEK_SET else (self._pos + offset if whence == io.SEEK_CUR
                                                       else len(self._data) + offset)
        if target < self._pos:
            raise OSError("cannot seek back")
        self._pos = target
        return target

    def readinto(self, buffer) -> int:
        part = self._data[self._pos:self._pos + len(buffer)]
        buffer[:len(part)] = part
        self._pos += len(part)
        return len(part)


def test_probe_file_reads_on_a_stream_that_cannot_seek_back() -> None:
    # #333 audit: probe_file raised OSError (it could seek to its end, but not back).
    data = _c669(60) + bytes(60 * 1536) + bytes(1000)
    assert detect_format(_NoSeekBack(data), filename='x.669') == '669'
    assert probe_file(_NoSeekBack(data), filename='x.669') == probe_file(io.BytesIO(data), filename='x.669')
    assert type(nodmod.load_song(_NoSeekBack(data), filename='x.669')) is nodmod.Composer669Song


def test_a_stream_that_cannot_seek_is_read_to_its_end_once() -> None:
    # Audit 2: reading such a stream to its end held 4 times its size (the parts, the buffer, a copy of it
    # and the joined head); now about once (one buffer that becomes the module's bytes).
    data = bytes(29) + b'\x10' + bytes(14) + b'SCRM' + bytes(30 << 20)
    result, peak = _peak(lambda: probe_file(_Pipe(data)))
    assert result.detected_format == 's3m' and peak < 1.5 * len(data)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
        archive.writestr('a.s3m', data)
    stored = buffer.getvalue()
    del buffer
    found, peak = _peak(lambda: detect_format(_Pipe(stored)))
    assert found == 's3m' and peak < 1.5 * len(stored)


def _many_chunks(name: str, n_bytes: int = 8 << 20) -> bytes:
    if name == 'dbm':
        data = b'DBM0\x02\x00\x00\x00' + b'INFO' + struct.pack('>I', 10) + struct.pack('>5H', 1, 1, 1, 1, 4)
    else:
        data = b'DMDL\x11' + b'IN' + struct.pack('<I', 91) + bytes(91)
    return data + bytes(n_bytes - len(data))          # then empty chunks (a zero tag, a zero length)


@pytest.mark.parametrize('name', ['dbm', 'mdl'])
def test_files_of_many_empty_chunks_are_refused_alike_and_quickly(name) -> None:
    # Audit 2: every chunk was kept (about 100 bytes for each 6-8 file bytes): an 8 MB file of empty chunks
    # took 181 MB (DBM) or 251 MB (MDL) and seconds to load or probe, and detection from bytes 108-143 MB.
    data = _many_chunks(name)
    found, peak = _peak(lambda: nodmod.detect_format_from_bytes(data))
    assert found == name and peak < 2_000_000
    found, peak = _peak(lambda: detect_format(io.BytesIO(data)))
    assert found == name and peak < 2_000_000
    result, peak = _peak(lambda: nodmod.probe_bytes(data))
    assert not result.supported and 'more than 1024 chunks' in result.errors[0] and peak < 2_000_000
    with pytest.raises(NotImplementedError, match='more than 1024 chunks'):
        nodmod.load_song_from_bytes(data)
    header, first = (8, 26) if name == 'dbm' else (6, 102)        # (the song information chunk ends at ``first``)
    check = (nodmod.dbmsong.dbm_header_problem if name == 'dbm' else nodmod.mdlsong.mdl_header_problem)
    assert check(_many_chunks(name, first + 1023 * header)) is None                     # 1,024 chunks
    assert 'more than 1024' in check(_many_chunks(name, first + 1024 * header))          # 1,025
    assert 'more than 1024' not in str(nodmod.probe_bytes(_many_chunks(name, first + 1023 * header)).errors)


class _Window(io.RawIOBase):
    """Says it can seek, but goes back at most ``window`` bytes from the furthest byte it read."""

    def __init__(self, data: bytes, window: int) -> None:
        self._data, self._pos, self._furthest, self._window = data, 0, 0, window

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        target = offset if whence == io.SEEK_SET else (self._pos + offset if whence == io.SEEK_CUR
                                                       else len(self._data) + offset)
        if target < self._furthest - self._window:
            raise OSError("too far back")
        self._pos = target
        self._furthest = max(self._furthest, target)
        return target

    def readinto(self, buffer) -> int:
        part = self._data[self._pos:self._pos + len(buffer)]
        buffer[:len(part)] = part
        self._pos += len(part)
        self._furthest = max(self._furthest, self._pos)
        return len(part)


def test_a_stream_that_goes_back_only_a_little_is_read_in_order() -> None:
    # Audit 2: it passed the one-byte check, seeked to its end and could not come back (OSError).
    data = _c669(60) + bytes(60 * 1536) + bytes(1000)
    assert detect_format(_Window(data, 4096), filename='x.669') == '669'
    assert probe_file(_Window(data, 4096), filename='x.669') == probe_file(io.BytesIO(data), filename='x.669')


def test_read_forward_after_end_gives_the_bytes_kept() -> None:
    from nodmod import _module_io
    data = bytes(range(256)) * 1024
    with _module_io.Peek(_Pipe(data), _HEAD) as src:
        assert src.end(4, keep=False) == (len(data), data[-4:])
        assert src.read_forward(len(data) - 100, 50) == data[-100:-50]
        assert src.read_forward(10, 5) == data[10:15]
