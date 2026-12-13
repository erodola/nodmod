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
from typing import TYPE_CHECKING

from .types import BinaryReader, BinaryWriter, FileSource, FileTarget

if TYPE_CHECKING:
    from typing_extensions import TypeIs

__all__: list[str] = []


def is_reader(source: object) -> TypeIs[BinaryReader]:
    """Whether ``source`` is a readable binary file object rather than a path."""
    return hasattr(source, 'read')


def is_writer(target: object) -> TypeIs[BinaryWriter]:
    """Whether ``target`` is a writable binary file object rather than a path."""
    return hasattr(target, 'write')


def seekable(stream) -> bool:
    """Whether ``stream`` can seek: ``seekable()`` says so (a ZIP member has ``seek`` but cannot)."""
    method = getattr(stream, 'seekable', None)
    if method is None:
        return False
    try:
        return bool(method())
    except (OSError, ValueError):
        return False


def tell(stream) -> int | None:
    """Where a seekable ``stream`` is, or None: it cannot seek, or says it can but ``tell()`` fails."""
    if not seekable(stream):
        return None
    try:
        return stream.tell()
    except (OSError, ValueError):                  # io.UnsupportedOperation is both
        return None


def try_seek(stream, position: int) -> bool:
    """Move a seekable ``stream`` to ``position``; False if it cannot seek, or says it can but fails.

    Some streams say they can seek and cannot: a ``gzip.GzipFile`` reading a pipe or an HTTP body
    can only seek forward, and fails going back. Such a stream is left wherever the failure left it.
    """
    if not seekable(stream):
        return False
    try:
        stream.seek(position)
    except (OSError, ValueError):
        return False
    return True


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


def peek(source: FileSource) -> bytes:
    """Like :func:`read`, but a seekable file object is put back where it was.

    A stream that says it can seek but fails to (see :func:`try_seek`) is read all the same and
    its bytes returned; it is left wherever the read and the failed seek left it.
    """
    if not is_reader(source):
        return read(source)
    check_binary(source, 'rb')
    position = tell(source)
    try:
        return as_read_bytes(source.read(), source)
    finally:
        if position is not None:
            try_seek(source, position)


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
