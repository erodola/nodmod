"""Probing file objects that seek without saying so (#274), buffered gzip files over pipes (#280), gzip files over
readers without ``seek`` and spooled files holding a named temporary file (#289)."""
from __future__ import annotations

import dataclasses
import gzip
import io
import mmap
import sys
import tempfile

import pytest

import nodmod
from nodmod import _module_io, detect_format, detect_format_from_bytes, load_song, probe_bytes, probe_file

from .test_memory_io import FORMATS, _CountingFile, _UnseekableRaw, _with_large_samples

# Formats whose probe reads past the first 64 KiB of these songs (their size, or data at their end).
_PAST_THE_HEAD = ["S3MSong", "ITSong", "MPTMSong", "DBMSong", "MDLSong", "AMSSong", "MEDSong"]


class _SeekTellOnly:
    """A file object with ``seek`` and ``tell`` but no ``seekable()``, as a ``SpooledTemporaryFile`` and an
    ``mmap`` are on Python 3.10."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def read(self) -> bytes:
        return self._data.read()

    def tell(self) -> int:
        return self._data.tell()

    def seek(self, position: int, whence: int = 0) -> int:
        return self._data.seek(position, whence)


class _ReadOnly:
    def read(self) -> bytes:
        return b""

    def tell(self) -> int:
        return 0


class _NoTell(_SeekTellOnly):
    def tell(self) -> int:
        raise OSError("tell")


def test_seekable_without_a_seekable_method() -> None:
    """The standard library's files without ``seekable()`` seek; other objects without one are not sought."""
    assert not _module_io.seekable(_SeekTellOnly(b"abc"))
    assert not _module_io.seekable(_NoTell(b"abc"))
    assert not _module_io.seekable(_ReadOnly())
    with tempfile.SpooledTemporaryFile() as f:
        assert _module_io.seekable(f)
    with tempfile.TemporaryFile() as handle:
        handle.write(b"abc")
        handle.flush()
        with mmap.mmap(handle.fileno(), 0) as m:
            assert _module_io.seekable(m)


class _SeekFails(_SeekTellOnly):
    def seek(self, position: int, whence: int = 0) -> int:
        raise NotImplementedError("seek")


class _SeekWithoutDefault(_SeekTellOnly):
    def seek(self, position: int, whence: int) -> int:     # type: ignore[override]
        return self._data.seek(position, whence)


@pytest.mark.parametrize("cls", [_SeekTellOnly, _SeekFails, _SeekWithoutDefault])
def test_a_reader_of_ones_own_without_seekable_is_read_where_it_is(cls) -> None:
    """Such a reader is read from where it is and never sought: its ``seek`` may not work as a file's does."""
    data = nodmod.MODSong().to_bytes()
    assert detect_format(cls(data)) == "mod"
    assert probe_file(cls(data)) == probe_bytes(data)
    reader = cls(b"\x00" * 3 + data)
    reader._data.seek(3)
    assert type(load_song(reader)) is nodmod.MODSong


@pytest.mark.parametrize("rolled", [False, True], ids=["in_memory", "on_disk"])
@pytest.mark.parametrize("cls_name", FORMATS)
def test_spooled_temporary_files_are_read_as_far_as_needed_and_put_back(cls_name: str, rolled: bool) -> None:
    """A ``SpooledTemporaryFile`` is read only as far as needed and put back, so ``load_song`` reads it
    next (#274; Python 3.10 read it whole and left it at its end)."""
    cls = getattr(nodmod, cls_name)
    data = _with_large_samples(cls).to_bytes()
    with tempfile.SpooledTemporaryFile(max_size=10 if rolled else 10**8) as f:
        f.write(b"\x00" * 3 + data)
        f.seek(3)
        assert detect_format(f) == detect_format_from_bytes(data) and f.tell() == 3
        # On Windows a file rolled over to disk has a path, which the probe reports; the rest must match.
        assert dataclasses.replace(probe_file(f), path="") == probe_bytes(data)
        assert f.tell() == 3
        assert type(load_song(f)) is cls
    with tempfile.SpooledTemporaryFile(max_size=10**8) as f:
        f._file = counting = _CountingFile(data)                    # what it reads from
        detect_format(f)
        assert counting.bytes_read <= 65_536 + 16 and f.tell() == 0
        counting.bytes_read = 0
        probe_file(f)
        assert f.tell() == 0
        whole = cls_name in ("AMSSong", "MDLSong")                  # their probes read every pattern
        assert counting.bytes_read == len(data) if whole else counting.bytes_read <= 65_536 + 256


@pytest.mark.parametrize("cls_name", FORMATS)
def test_mmaps_are_put_back(cls_name: str, tmp_path) -> None:
    """An ``mmap.mmap`` is read only as far as needed and put back (#274)."""
    cls = getattr(nodmod, cls_name)
    data = _with_large_samples(cls).to_bytes()
    path = tmp_path / "m.bin"
    path.write_bytes(b"\x00" * 3 + data)
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as m:
        m.seek(3)
        assert detect_format(m) == detect_format_from_bytes(data) and m.tell() == 3
        assert probe_file(m) == probe_bytes(data) and m.tell() == 3
        assert type(load_song(m)) is cls


def test_seeks_back_unwraps_buffered_streams() -> None:
    def over_pipe():
        return gzip.GzipFile(fileobj=_UnseekableRaw(gzip.compress(b"abc")), mode="rb")

    assert not _module_io.seeks_back(over_pipe())
    assert not _module_io.seeks_back(io.BufferedReader(over_pipe()))
    assert not _module_io.seeks_back(io.BufferedReader(io.BufferedReader(over_pipe())))
    assert _module_io.seeks_back(io.BufferedReader(gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(b"abc")))))
    assert _module_io.seeks_back(io.BufferedReader(io.BytesIO(b"abc")))
    assert _module_io.seeks_back(io.BytesIO(b"abc"))
    detached = io.BufferedReader(io.BytesIO(b"abc"))
    detached.detach()
    assert _module_io.seeks_back(detached)


@pytest.mark.parametrize("cls_name", _PAST_THE_HEAD)
def test_probe_and_detect_on_a_buffered_gzip_file_over_a_pipe(cls_name: str) -> None:
    """``io.BufferedReader(gzip.GzipFile(pipe))`` past 64 KiB: the rest is read instead of seeking to its end,
    which it cannot come back from (#280; it raised ``OSError: BufferedReader could seek to its end, but not
    back``)."""
    data = _with_large_samples(getattr(nodmod, cls_name)).to_bytes()
    assert len(data) > 120_000
    packed = gzip.compress(data)

    def stream() -> io.BufferedReader:
        return io.BufferedReader(gzip.GzipFile(fileobj=_UnseekableRaw(packed), mode="rb"))

    assert detect_format(stream()) == detect_format_from_bytes(data)
    assert probe_file(stream()) == probe_bytes(data)
    assert type(load_song(stream())) is getattr(nodmod, cls_name)


class _MinimalReader:
    """A reader of one's own with ``read`` only: no ``seek``, ``tell`` or ``seekable``."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def read(self, size: int = -1) -> bytes:
        return self._data.read(size)


@pytest.mark.parametrize("buffered", [False, True], ids=["gzip", "buffered_gzip"])
@pytest.mark.parametrize("cls_name", ["MODSong", *_PAST_THE_HEAD])
def test_probe_and_detect_on_a_gzip_file_over_a_reader_without_seek(cls_name: str, buffered: bool) -> None:
    """Such a gzip file says it can seek, and going back asks its reader to seek: ``AttributeError``, a seek that
    fails (#289; from Python 3.12 on, ``detect_format`` and ``probe_file`` raised it putting the file back)."""
    data = _with_large_samples(getattr(nodmod, cls_name)).to_bytes()
    packed = gzip.compress(data)

    def stream():
        gz = gzip.GzipFile(fileobj=_MinimalReader(packed), mode="rb")
        return io.BufferedReader(gz) if buffered else gz  # type: ignore[arg-type]

    assert detect_format(stream()) == detect_format_from_bytes(data)
    assert probe_file(stream()) == probe_bytes(data)
    assert type(load_song(stream())) is getattr(nodmod, cls_name)
    read = gzip.GzipFile(fileobj=_MinimalReader(packed), mode="rb")
    assert read.read() == data
    assert not _module_io.try_seek(read, 0)


@pytest.mark.parametrize("cls_name", FORMATS)
def test_a_spooled_file_holding_a_named_temporary_file(cls_name: str) -> None:
    """On Windows, a ``SpooledTemporaryFile`` rolled over to disk holds a ``NamedTemporaryFile`` (there, the
    ``TemporaryFile``): it is read only as far as needed and put back too (#289; Python 3.10 read it whole)."""
    data = _with_large_samples(getattr(nodmod, cls_name)).to_bytes()
    counting = _CountingFile(data)
    with tempfile.SpooledTemporaryFile(max_size=10) as f:
        f._file = tempfile._TemporaryFileWrapper(counting, "spooled", False)  # type: ignore[attr-defined]
        f._rolled = True  # type: ignore[attr-defined]
        if sys.version_info < (3, 11):                              # (from 3.11 on, the spooled file is the stream)
            assert _module_io._sized_reader(f) is counting
        assert detect_format(f) == detect_format_from_bytes(data) and f.tell() == 0
        assert counting.bytes_read <= 65_536 + 16
        counting.bytes_read = 0
        assert dataclasses.replace(probe_file(f), path="") == probe_bytes(data) and f.tell() == 0  # path: its name
        whole = cls_name in ("AMSSong", "MDLSong")                  # their probes read every pattern
        assert counting.bytes_read == len(data) if whole else counting.bytes_read <= 65_536 + 256
        assert type(load_song(f)) is getattr(nodmod, cls_name)
