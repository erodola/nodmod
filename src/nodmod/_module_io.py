"""Module-file I/O shared by loading, probing and saving: a path or a binary file object (#184).

A source is a binary file object when it has ``read`` (a target when it has
``write``); anything else is a path, opened as before (``str``, ``bytes`` and
``os.PathLike`` paths keep their meaning). Raw ``bytes`` payloads have their own
functions (``load_song_from_bytes``, ``probe_bytes``, ``detect_format_from_bytes``),
since ``bytes`` is also a valid path.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from typing_extensions import TypeIs

__all__: list[str] = []


def is_reader(source: object) -> TypeIs[BinaryIO]:
    """Whether ``source`` is a readable binary file object rather than a path."""
    return hasattr(source, 'read')


def is_writer(target) -> bool:
    """Whether ``target`` is a writable binary file object rather than a path."""
    return hasattr(target, 'write')


def _seekable(stream) -> bool:
    """Whether ``stream`` can seek: ``seekable()`` says so (a ZIP member has ``seek`` but cannot)."""
    seekable = getattr(stream, 'seekable', None)
    if seekable is None:
        return False
    try:
        return bool(seekable())
    except (OSError, ValueError):
        return False


def stream_name(stream, filename: str = '') -> str:
    """The name of a file object: the ``filename`` hint, else its ``name`` if that is a path, else ''."""
    if filename:
        return os.fsdecode(filename)
    name = getattr(stream, 'name', None)
    if isinstance(name, (str, bytes, os.PathLike)):
        return os.fsdecode(name)
    return ''                                      # in memory (BytesIO), or a file descriptor number


def label(source, filename: str = ''):
    """What messages call a module: a path as given, a file object by its name (``'<stream>'`` if it has none)."""
    if is_reader(source) or is_writer(source):
        return stream_name(source, filename) or '<stream>'
    return source


def _as_bytes(data, stream) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"Expected a binary file object, but {type(stream).__name__}.read() returned "
                    f"{type(data).__name__} (open the file in binary mode, 'rb').")


def read(source) -> bytes:
    """All the bytes of a module: a path's file, or a file object read from its current position."""
    if is_reader(source):
        return _as_bytes(source.read(), source)
    with open(source, 'rb') as handle:
        return handle.read()


def peek(source) -> bytes:
    """Like :func:`read`, but a seekable file object is put back where it was."""
    if not is_reader(source):
        return read(source)
    position = source.tell() if _seekable(source) else None
    try:
        return _as_bytes(source.read(), source)
    finally:
        if position is not None:
            source.seek(position)


def write(target, data: bytes | bytearray) -> None:
    """Write a module's bytes to a path (the file is replaced) or a writable binary file object."""
    if not is_writer(target):
        with open(target, 'wb') as handle:
            handle.write(data)
        return
    data = bytes(data)
    while data:
        written = target.write(data)
        if written is None or written >= len(data):   # None: a writer that reports nothing took it all
            break
        if written <= 0:
            raise OSError(f"{type(target).__name__}.write() took none of the {len(data)} bytes left.")
        data = data[written:]                          # a raw stream can take part of it


def as_payload(data) -> bytes:
    """The bytes of an in-memory module (``bytes``, ``bytearray`` or ``memoryview``)."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"Expected the module's bytes (bytes, bytearray or memoryview), got {type(data).__name__}.")
