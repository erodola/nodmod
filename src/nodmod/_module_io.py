"""Module-file I/O shared by loading, probing and saving: a path or a binary file object (#184).

A source is a binary file object when it has ``read`` (a target when it has
``write``); anything else is a path, opened as before (``str``, ``bytes`` and
``os.PathLike`` paths keep their meaning). Raw ``bytes`` payloads have their own
functions (``load_song_from_bytes``, ``probe_bytes``, ``detect_format_from_bytes``),
since ``bytes`` is also a valid path.
"""
from __future__ import annotations

import io
import os
import sys
from typing import TYPE_CHECKING

from .types import BinaryReader, BinaryWriter, FileSource, FileTarget

if TYPE_CHECKING:
    import mmap

    from typing_extensions import TypeIs

__all__: list[str] = []


def is_reader(source: object) -> TypeIs[BinaryReader]:
    """Whether ``source`` is a readable binary file object rather than a path."""
    return hasattr(source, 'read')


def is_writer(target: object) -> TypeIs[BinaryWriter]:
    """Whether ``target`` is a writable binary file object rather than a path."""
    return hasattr(target, 'write')


def seekable(stream) -> bool:
    """Whether ``stream`` can seek: ``seekable()`` says so (a ZIP member has ``seek`` but cannot).

    The standard library's files with no ``seekable()`` can (#274): an ``mmap.mmap`` before Python
    3.13 and a ``tempfile.SpooledTemporaryFile`` on Python 3.10. Other objects without one are not
    sought, as their ``seek`` may not work.
    """
    method = getattr(stream, 'seekable', None)
    if method is None:
        return _seeks_without_saying(stream)
    try:
        return bool(method())
    except (OSError, ValueError, AttributeError):  # a streaming tar member's seekable() asks its stream, which has none
        return False


def _seeks_without_saying(stream) -> bool:
    mmap = sys.modules.get('mmap')                 # not imported: ``stream`` is not an mmap
    tempfile = sys.modules.get('tempfile')
    return ((mmap is not None and isinstance(stream, mmap.mmap))
            or (tempfile is not None and isinstance(stream, tempfile.SpooledTemporaryFile)))


def tell(stream) -> int | None:
    """Where a seekable ``stream`` is, or None: it cannot seek, or says it can but ``tell()`` fails
    (or has none, or gives no ``int``)."""
    method = getattr(stream, 'tell', None)
    if method is None or not seekable(stream):
        return None
    try:
        position = method()
    except (OSError, ValueError, AttributeError):  # (io.UnsupportedOperation is both; see try_seek)
        return None
    return position if isinstance(position, int) else None


def try_seek(stream, position: int) -> bool:
    """Move a seekable ``stream`` to ``position``; False if it cannot seek, or says it can but fails.

    Some streams say they can seek and cannot: a ``gzip.GzipFile`` reading a pipe or an HTTP body
    can only seek forward, and fails going back; one reading a file object with no ``seek`` at all
    (a reader of one's own, :class:`~nodmod.types.BinaryReader`) raises ``AttributeError`` going
    back (#289). Such a stream is left wherever the failure left it.
    """
    method = getattr(stream, 'seek', None)
    if method is None or not seekable(stream):
        return False
    try:
        method(position)
    except (OSError, ValueError, AttributeError):
        return False
    return True


def _steps_back(stream, origin: int) -> bool:
    """Whether a seekable ``stream`` can go back to ``origin`` (the module's start; and then comes back
    where it was): one that says it can seek may fail going back, or going back far (one that holds a
    window of what it read), and would lose the bytes a seek to its end skips."""
    try:
        here = stream.tell()
    except (OSError, ValueError, AttributeError):
        return False
    if not isinstance(here, int) or here <= origin:
        return isinstance(here, int)
    if try_seek(stream, origin) and try_seek(stream, here):
        return True
    _return_to(stream, here)
    return False


def _return_to(stream, here: int) -> None:
    """Put ``stream`` back at ``here`` after a seek that failed (#341): it is left there, or moved there by
    reading on from where the failure left it (before ``here``); else ``OSError``, as the bytes read from it
    next would not be the module's."""
    try:
        now = stream.tell()
    except (OSError, ValueError, AttributeError):
        now = None
    if isinstance(now, int) and now <= here:
        while now < here:
            part = stream.read(min(_STREAM_CHUNK, here - now))
            if not part:
                break
            now += len(part)
        if now == here:
            return
    raise OSError(f"{type(stream).__name__} could not come back to byte {here} after a seek back failed.")


def seeks_back(stream) -> bool:
    """Whether a ``stream`` that says it can seek can also go back: not a ``gzip.GzipFile`` reading
    one that cannot seek (a pipe, an HTTP body), which says it can (#254), nor a buffered stream
    (``io.BufferedReader``) over such a file (#280).

    Such a file seeks forward by reading, and a seek back fails, on Python 3.10 losing bytes it had
    read ahead. Other compressed files (``bz2``, ``lzma``) say they cannot seek in that case.
    """
    gzip = sys.modules.get('gzip')                 # not imported: ``stream`` is not a gzip file
    while True:
        if gzip is not None and isinstance(stream, gzip.GzipFile):
            stream = stream.fileobj
        elif isinstance(stream, io.BufferedIOBase):
            try:
                stream = getattr(stream, 'raw', None)  # (a BytesIO has none; a detached buffer raises)
            except ValueError:
                return True
            if stream is None:
                return True
        else:
            return True
        if not seekable(stream):
            return False


def check_binary(stream, mode: str) -> None:
    """Refuse a text stream before using it, with the binary ``mode`` to open the file in.

    Reading one first would fail inside its decoder (``UnicodeDecodeError``) on a module's bytes.
    """
    if isinstance(stream, io.TextIOBase):
        raise TypeError(f"Expected a binary file object, got a text stream ({type(stream).__name__}): "
                        f"open the file in binary mode, '{mode}'.")


def name_hint(filename) -> str:
    """A ``filename`` hint as text ('' for None or '')."""
    return os.fsdecode(filename) if filename else ''


def stream_name(stream, filename: str | None = '') -> str:
    """The name of a file object: the ``filename`` hint, else its ``name`` if that is a path, else ''."""
    if filename:
        return name_hint(filename)
    name = getattr(stream, 'name', None)
    if isinstance(name, (str, bytes, os.PathLike)):
        return os.fsdecode(name)
    return ''                                      # in memory (BytesIO), or a file descriptor number


def label(source, filename: str | None = '') -> str:
    """What messages call a module: a path as text, a file object by its name (``'<stream>'`` if it has none)."""
    if is_reader(source) or is_writer(source):
        return stream_name(source, filename) or '<stream>'
    return os.fsdecode(source)


def as_read_bytes(data, stream) -> bytes:
    """What ``stream.read()`` returned, as ``bytes``; ``TypeError`` if it is not binary data."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"Expected a binary file object, but {type(stream).__name__}.read() returned "
                    f"{type(data).__name__} (open the file in binary mode, 'rb').")


def read(source: FileSource) -> bytes:
    """All the bytes of a module: a path's file, or a file object read from its current position.

    A path is ``str``, ``bytes`` or ``os.PathLike``; anything else (a file descriptor number)
    raises ``TypeError``, as :func:`os.fspath` does.
    """
    if is_reader(source):
        check_binary(source, 'rb')
        return as_read_bytes(source.read(), source)
    with open(os.fspath(source), 'rb') as handle:
        return handle.read()


# How many of a module's last bytes ``Peek.end(keep=False)`` keeps (the MPTM data an IT file's last 4 bytes
# point to: at most 22 KB from the end in the corpus), and how much it reads at a time.
END_WINDOW = 1 << 18
_STREAM_CHUNK = 1 << 20


class Peek:
    """A module's bytes, read from a path or a file object only as far as they are needed (#199).

    ``head`` holds the start of the module: at most ``head_size`` bytes, or all of them when the
    module is shorter. :attr:`size`, :meth:`at` and :meth:`whole` read further only when asked,
    seeking where the source can. A file object is read from its current position.

    Seeking needs an :class:`io.IOBase` stream (an open file, ``io.BytesIO``, a ``zipfile`` or
    ``gzip`` file, a ``tempfile.NamedTemporaryFile`` or ``SpooledTemporaryFile``, an ``mmap.mmap``...)
    that can seek, from its end too. One that cannot seek (a pipe, a member of a ``zipfile`` that
    cannot) is read on, and kept, as far as :meth:`at` asks, and to its end for :attr:`size` and
    :meth:`whole`. A reader of one's own is read to its end at once (its ``read()`` is called with
    no size, see :class:`~nodmod.types.BinaryReader`). One that can only seek forward (a
    ``gzip.GzipFile`` reading a pipe, :func:`seeks_back`) is read to its end the first time more
    than the head is needed (see also :meth:`end`). Use it in a ``with`` block: a path's file is closed at the end, and a file object that
    can seek, of one's own too, is put back where it was (:func:`try_seek`: one that says it can
    seek but fails is left wherever the reads and the failed seek left it; one that can only seek
    forward is left where the reads left it).
    """

    head: bytes
    # A seeking probe may also unpack tables inside the module itself.
    max_decompressed_bytes: int = 64 * 1024 * 1024
    _file: io.BufferedReader | None       # a path's file, opened here
    _source: BinaryReader | None          # the file object to put back at ``_origin`` (if not None)
    _origin: int | None
    _stream: io.IOBase | mmap.mmap | None  # where the bytes past ``head`` are read from (None: all are read)
    _size: int | None
    _dropped: tuple[int, bytes] | None    # read to the end without keeping it: (offset, the bytes kept)
    _extra: bytearray                     # bytes a stream read forward kept past ``head``
    _passed: int                          # bytes read_forward read past those, without keeping them
    _forward: bool | None                 # whether the stream is read forward (None: not known yet)

    def __init__(self, source: FileSource, head_size: int) -> None:
        if is_reader(source):
            check_binary(source, 'rb')
            self._file, reader = None, source
        else:
            self._file = reader = open(os.fspath(source), 'rb')
        self._source = reader
        self._origin = tell(reader)              # any file object that can seek is put back (#254)
        self._stream = self._size = self._dropped = self._forward = None
        self._extra, self._passed = bytearray(), 0
        try:
            stream = _sized_reader(reader)
            if stream is None:                   # its read() takes no size: all of it at once
                self.head = as_read_bytes(reader.read(), reader)
            else:
                self.head = _read_up_to(stream, head_size)
                if len(self.head) == head_size:
                    self._stream = stream
        except BaseException:
            self.close()
            raise

    @classmethod
    def of(cls, data: bytes) -> Peek:
        """All the bytes of a module held in memory."""
        peek = cls.__new__(cls)
        peek.head = data
        peek._file = peek._source = peek._stream = None
        peek._origin = peek._size = peek._dropped = peek._forward = None
        peek._extra, peek._passed = bytearray(), 0
        return peek

    def __enter__(self) -> Peek:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Close a path's file, or put a seekable file object back where it was."""
        if self._file is not None:
            self._file.close()
        elif self._origin is not None and (seeks_back(self._source) or sys.version_info >= (3, 12)):
            # A gzip file over a stream that cannot seek goes back within what it has buffered (Python
            # 3.14 buffers 128 KiB); from 3.12 on, a seek back that fails leaves it where it was.
            try_seek(self._source, self._origin)

    @property
    def complete(self) -> bool:
        """Whether ``head`` holds every byte of the module."""
        return self._stream is None

    @property
    def size(self) -> int:
        """The module's size in bytes (found by seeking to the end, or by reading to it)."""
        if self._stream is not None and self._size is None:
            if not self._reads_forward():
                self._size = self._seek_end(self._stream)
            if self._size is None:                       # it cannot seek from its end: read the rest
                self._read_on(None)
        return self._size if self._stream is not None and self._size is not None else len(self.head)

    @property
    def known_size(self) -> int | None:
        """The module's size if it can be found without reading the rest of the module (by seeking to
        its end), else None."""
        if self._stream is None:
            return len(self.head)
        if self._reads_forward():
            return None
        if self._size is None:
            self._size = self._seek_end(self._stream)
        return self.size if self._size is not None else None

    @property
    def reads_forward(self) -> bool:
        """Whether the bytes past those read so far can only be read in order (a stream that cannot seek,
        or cannot go back): :meth:`read_forward` can then read them without keeping them."""
        return self._stream is not None and self._reads_forward()

    def _reads_forward(self) -> bool:
        if self._forward is None:
            assert self._stream is not None
            self._forward = self._origin is None or not seeks_back(self._stream) \
                or not _steps_back(self._stream, self._origin)
        return self._forward

    def _kept_end(self) -> int:
        """Where the bytes read and kept end (``head``, then those a stream read forward kept)."""
        return len(self.head) + len(self._extra)

    def _kept(self, offset: int, end: int) -> bytes:
        """Bytes ``offset`` to ``end`` of those kept."""
        if end <= len(self.head) or not self._extra:
            return self.head[offset:end]
        if offset >= len(self.head):
            return bytes(self._extra[offset - len(self.head):end - len(self.head)])
        return self.head[offset:] + bytes(self._extra[:end - len(self.head)])

    def _read_on(self, end: int | None) -> None:
        """Read a stream read forward on to byte ``end`` (None: to its end), keeping what it reads."""
        assert self._stream is not None
        if self._passed:
            raise RuntimeError("The stream was read on without keeping it (read_forward).")
        wanted = None if end is None else end - self._kept_end()
        if wanted is not None and wanted <= 0:
            return
        if wanted is None:
            # To its end, in parts, into one buffer that becomes ``head`` (``getvalue`` shares its bytes):
            # about the module's size at the peak.
            buffer = io.BytesIO()
            buffer.write(self.head)
            buffer.write(self._extra)
            self._extra = bytearray()
            while part := as_read_bytes(self._stream.read(_STREAM_CHUNK), self._stream):
                buffer.write(part)
            del part
            self.head = buffer.getvalue()
            del buffer
            self._stream = self._size = None
            return
        before = len(self._extra)
        while len(self._extra) - before < wanted:
            part = as_read_bytes(self._stream.read(min(_STREAM_CHUNK, wanted - (len(self._extra) - before))),
                                 self._stream)
            if not part:                                 # its end: every byte is kept
                extra, self._extra = self._extra, bytearray()
                self.head = self.head + extra            # (joined once: twice what was kept at the peak)
                del extra
                self._stream = self._size = None
                return
            self._extra += part

    def read_forward(self, offset: int, length: int) -> bytes:
        """The ``length`` bytes at ``offset`` of a stream read forward (:attr:`reads_forward`), those past
        what was kept read without keeping them: ``offset`` must be where the last such read ended. Then
        only the bytes kept can be read (:meth:`at`); :attr:`size` and :meth:`whole` cannot be asked for.
        Detection reads a container this way (#333). After :meth:`end` read the stream to its end without
        keeping it, the bytes it kept are given (as :meth:`at` gives them)."""
        if self._dropped is not None:
            return self.at(offset, length)
        kept_end = self._kept_end()
        out = self._kept(offset, min(offset + length, kept_end)) if offset < kept_end else b''
        rest = length - len(out)
        if rest > 0 and self._stream is not None:
            if max(offset, kept_end) != kept_end + self._passed:
                raise OSError(f"A stream read forward cannot go back to byte {offset}.")
            more = _read_up_to(self._stream, rest)
            self._passed += len(more)
            out += more
        return out

    def read_ahead(self, offset: int, length: int) -> bytes:
        """The ``length`` bytes at ``offset``, for reads at offsets that never decrease (detection's chunk
        walks, #341): in a stream read forward (:attr:`reads_forward`), those past the bytes kept are read
        without keeping them, the bytes up to ``offset`` too, as :meth:`read_forward` reads; elsewhere, as
        :meth:`at` reads them."""
        if not self.reads_forward or offset + length <= self._kept_end() or self._dropped is not None:
            return self.at(offset, length)
        assert self._stream is not None
        position = self._kept_end() + self._passed
        while position < offset:
            part = _read_up_to(self._stream, min(_STREAM_CHUNK, offset - position))
            if not part:
                return b''
            self._passed += len(part)
            position += len(part)
        return self.read_forward(offset, length)

    def end(self, length: int, keep: bool = True) -> tuple[int, bytes]:
        """The module's size and its last ``length`` bytes.

        With ``keep`` False, a stream whose size cannot be found by seeking (one that can only seek
        forward) is read to its end without keeping what it holds past the bytes kept so far, but its
        last ``END_WINDOW`` bytes: :meth:`at` then gives only bytes from these or those kept (``b''``
        elsewhere), and :meth:`whole` cannot be called. Detection asks for this (#333).
        """
        if not keep and self._stream is not None and self._dropped is None and not self._passed \
                and self.known_size is None:
            stream, size = self._stream, self._kept_end()
            tail = bytearray(self.head[-END_WINDOW:]) + self._extra
            del tail[:-END_WINDOW]
            while part := as_read_bytes(stream.read(_STREAM_CHUNK), stream):
                size += len(part)
                tail += part
                del tail[:-END_WINDOW]
            self._dropped, self._size = (size - len(tail), bytes(tail)), size
        size = self.size
        return size, self.at(max(0, size - length), min(length, size))

    def at(self, offset: int, length: int) -> bytes:
        """The ``length`` bytes at ``offset`` (fewer past the end of the module).

        A stream read forward (:attr:`reads_forward`) is read on, and kept, only up to the range's end.
        """
        end = offset + length
        if self._dropped is not None and end > self._kept_end():
            start, tail = self._dropped
            end = min(end, start + len(tail))
            return tail[offset - start:end - start] if offset >= start else (
                self._kept(offset, end) if end <= self._kept_end() else b'')
        if end <= len(self.head) or self._stream is None:
            return self.head[offset:end]
        if self._reads_forward():
            if self._passed:
                return self._kept(offset, min(end, self._kept_end()))
            self._read_on(end)
            return self._kept(offset, end)
        end = min(end, self.size)
        if end <= len(self.head) or self._stream is None or self._origin is None:
            return self.head[offset:end]
        if offset >= end:
            return b''
        if not try_seek(self._stream, self._origin + offset):
            raise OSError(f"{type(self._stream).__name__} could seek to its end, but not to byte {offset}.")
        return _read_up_to(self._stream, end - offset)

    def whole(self) -> bytes:
        """Every byte of the module."""
        if self._dropped is not None:
            raise RuntimeError("The module was read to its end without keeping it (end(keep=False)).")
        if self._stream is not None and self._reads_forward():
            self._read_on(None)
        elif self._stream is not None and self.size > len(self.head):
            size, stream = self.size, self._stream
            if self._origin is None or not try_seek(stream, self._origin + len(self.head)):
                raise OSError(f"{type(stream).__name__} could seek to its end, but not to byte {len(self.head)}.")
            self.head = _read_after(stream, self.head, size)
        self._stream = None
        return self.head

    def _seek_end(self, stream: io.IOBase | mmap.mmap) -> int | None:
        """The size, found by seeking to the end and back; None if the stream cannot seek from its end."""
        assert self._origin is not None
        if not seeks_back(stream):                       # it would read to its end, and not come back
            return None
        try:
            end = stream.seek(0, io.SEEK_END)
            if end is None:                              # an mmap before Python 3.13 says nothing
                end = stream.tell()
        except (OSError, ValueError, AttributeError):    # (see try_seek)
            return None
        if not isinstance(end, int) or not try_seek(stream, self._origin + len(self.head)):
            raise OSError(f"{type(stream).__name__} could seek to its end, but not back.")
        return max(end - self._origin, len(self.head))


def _sized_reader(reader: BinaryReader) -> io.IOBase | mmap.mmap | None:
    """The stream to read ``reader`` from by sizes, seeking: ``reader`` if it is an :class:`io.IOBase`
    or an ``mmap.mmap``, the file a ``tempfile.NamedTemporaryFile`` wraps (its ``file``, #254) or a
    ``tempfile.SpooledTemporaryFile`` holds (its ``_file``: on Python 3.10 it is no
    :class:`io.IOBase`, #274), else None.

    A spooled file rolled over to disk on Python 3.10 under Windows or Cygwin holds a
    ``tempfile.NamedTemporaryFile`` (their ``tempfile.TemporaryFile``), whose ``file`` is the stream
    (#289).
    """
    if isinstance(reader, io.IOBase):
        return reader
    mmap_module = sys.modules.get('mmap')          # not imported: ``reader`` is not an mmap
    if mmap_module is not None and isinstance(reader, mmap_module.mmap):
        return reader
    tempfile = sys.modules.get('tempfile')         # not imported: ``reader`` is not a temporary file
    held: object = reader
    spooled = getattr(tempfile, 'SpooledTemporaryFile', None)
    if spooled is not None and isinstance(held, spooled):
        held = getattr(held, '_file', None)
        if isinstance(held, io.IOBase):
            return held
    named = getattr(tempfile, '_TemporaryFileWrapper', None)
    if named is not None and isinstance(held, named):
        file = getattr(held, 'file', None)
        if isinstance(file, io.IOBase):
            return file
    return None


def _read_after(stream, head: bytes, size: int) -> bytes:
    """``head`` and the bytes after it in ``stream`` (from where it is) up to ``size`` bytes in all (fewer at
    its end), read into one buffer of that size that becomes the bytes returned (``getvalue`` shares them):
    about ``size`` at the peak, where the head and the rest joined took twice it (#341)."""
    buffer = io.BytesIO()
    buffer.write(head)
    if size > len(head):
        buffer.seek(size - 1)
        buffer.write(b'\x00')                        # (sized at once)
    filled = len(head)
    readinto = getattr(stream, 'readinto', None)
    view = buffer.getbuffer()
    try:
        while filled < size:
            if readinto is not None:
                part = view[filled:]
                count = readinto(part)
                del part
            else:
                data = as_read_bytes(stream.read(min(_STREAM_CHUNK, size - filled)), stream)
                count = len(data)
                view[filled:filled + count] = data
                del data
            if not count:
                break
            filled += count
    finally:
        view.release()
    buffer.truncate(filled)
    return buffer.getvalue()


def _read_up_to(stream, size: int | None) -> bytes:
    """``size`` bytes of ``stream`` (all that is left if None), or fewer at its end: a raw stream can
    return fewer bytes than asked for, so it is read again until it ends."""
    if size is None:
        return as_read_bytes(stream.read(), stream)
    parts = []
    while size > 0:
        part = as_read_bytes(stream.read(size), stream)
        if not part:
            break
        parts.append(part)
        size -= len(part)
    return b''.join(parts)


def write(target: FileTarget, data: bytes | bytearray) -> None:
    """Write a module's bytes to a path (the file is replaced) or a writable binary file object."""
    if not is_writer(target):
        with open(os.fspath(target), 'wb') as handle:
            handle.write(data)
        return
    check_binary(target, 'wb')
    data = bytes(data)
    while data:
        written = target.write(data)
        if not isinstance(written, int) or written >= len(data):   # None: one that reports nothing took it all
            break
        if written <= 0:
            raise OSError(f"{type(target).__name__}.write() took none of the {len(data)} bytes left.")
        data = data[written:]                          # a raw stream can take part of it


def as_payload(data) -> bytes:
    """The bytes of an in-memory module (``bytes``, ``bytearray`` or ``memoryview``)."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"Expected the module's bytes (bytes, bytearray or memoryview), got {type(data).__name__}.")


def payload_reader(data) -> io.IOBase:
    """A seekable binary file object over the bytes of an in-memory module (``bytes``, ``bytearray`` or
    ``memoryview``) that does not copy them: reads copy only the bytes they return (#341)."""
    if isinstance(data, bytes):
        return io.BytesIO(data)                      # (shares the bytes until written to)
    if isinstance(data, (bytearray, memoryview)):
        view = memoryview(data)
        return _ViewReader(view.cast('B') if view.c_contiguous else memoryview(bytes(view)))
    raise TypeError(f"Expected the module's bytes (bytes, bytearray or memoryview), got {type(data).__name__}.")


class _ViewReader(io.RawIOBase):
    """A seekable binary file over a byte ``memoryview``, read without copying the whole of it."""

    def __init__(self, view: memoryview) -> None:
        super().__init__()
        self._view, self._pos = view, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        end = len(self._view) if size is None or size < 0 else min(len(self._view), self._pos + size)
        out = bytes(self._view[self._pos:end]) if end > self._pos else b''
        self._pos = max(self._pos, end)
        return out

    def readall(self) -> bytes:
        return self.read()

    def readinto(self, buffer) -> int:
        out = self.read(len(buffer))
        memoryview(buffer).cast('B')[:len(out)] = out
        return len(out)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: len(self._view)}[whence]
        if base + offset < 0:
            raise ValueError(f"negative seek position {base + offset}")
        self._pos = base + offset
        return self._pos

    def tell(self) -> int:
        return self._pos
