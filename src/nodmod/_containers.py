"""Compressed containers around a module: gzip, bzip2, xz and single-module zip files (#239).

A container is told by its first bytes, not by its name, so bytes and file objects work as paths do.
One layer is unwrapped, never more: what a container holds goes to format detection as it is (a
container inside a container is not a module). Decompression is incremental and bounded: at most
``limit`` bytes come out, and a container holding more raises ``ValueError`` once ``limit + 1`` bytes
have come out, whatever its headers declare. Detection and probes get the first bytes only
(:class:`InnerPeek`), and decompress further only when they ask for more.

A container that cannot be read (a damaged or cut-short stream, a zip archive holding no module or
several, or a member name that is not valid UTF-8 where the archive says it is) raises
:class:`ContainerError`, a ``ValueError``: loading lets it through, detection and probes take the file
for an unsupported one. Going past ``limit`` raises a plain ``ValueError`` everywhere, and so does an
xz or LZMA-compressed zip member whose dictionary is larger than ``max(limit, 64 MiB)``: LZMA decoders
allocate the whole dictionary its header declares before decompressing anything.
"""
from __future__ import annotations

import bz2
import contextlib
import dataclasses
import gzip
import io
import lzma
import operator
import os
import zipfile
import zlib
from typing import IO, TYPE_CHECKING, Iterator, Union, cast

from . import _formats, _module_io

if TYPE_CHECKING:
    from .probe import ProbeResult

__all__: list[str] = []

DEFAULT_LIMIT = 64 * 1024 * 1024
_Reader = Union[io.BufferedIOBase, io.RawIOBase, IO[bytes]]      # a decompressing file
_CHUNK = 1 << 20
_READ_ON = 1 << 16          # InnerPeek.at decompresses on for a range ending this far past what it holds

# The largest LZMA dictionary taken whatever the limit: that of xz's and Python's highest preset (-9).
# A larger one is taken up to the limit (a dictionary larger than the bytes it decompresses to is never
# needed). An xz decoder also takes some memory besides its dictionary (about 100 KiB with a filter
# chain; ``_LZMA_OVERHEAD`` leaves room for it).
_LZMA_DICTIONARY = 64 * 1024 * 1024
_LZMA_OVERHEAD = 1024 * 1024

# The first bytes of each container (gzip: deflate method 8; bzip2: a block-size digit and either a
# first block or the end of an empty stream), so that a module is not taken for one.
_GZIP_MAGIC = b'\x1f\x8b\x08'
_XZ_MAGIC = b'\xfd7zXZ\x00'
_ZIP_MAGIC = b'PK\x03\x04'
_BZIP2_BLOCK = (b'1AY&SY', b'\x17rE8P\x90')

# A gzip, bzip2 or xz file's extension, and the extension of the module it holds ('': none).
_INNER_EXTENSIONS = {
    '.gz': '', '.bz2': '', '.xz': '',
    '.mdz': '.mod', '.xmz': '.xm', '.s3z': '.s3m', '.itz': '.it',
}

# Zip members that are not the module: text, readme, checksum, image and program files, and the files
# operating systems add (``__MACOSX/`` folders, ``._`` AppleDouble files, ``.DS_Store``, ``Thumbs.db``).
# None is a module's extension (``_formats.EXTENSIONS``).
_COMPANION_EXTENSIONS = frozenset({
    '.txt', '.nfo', '.diz', '.doc', '.docx', '.rtf', '.md', '.me', '.1st', '.htm', '.html', '.pdf',
    '.url', '.lnk', '.sfv', '.md5', '.sha1', '.sha256', '.sha512', '.crc', '.log', '.ini', '.readme',
    '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.ico', '.tif', '.tiff', '.webp', '.svg', '.iff', '.ilbm',
    '.exe', '.com', '.bat', '.cmd', '.m3u', '.pls',
}) - _formats.EXTENSIONS
_COMPANION_NAMES = frozenset({
    'file_id.diz', 'readme', 'read.me', 'license', 'copying', 'authors', '.ds_store', 'thumbs.db',
    'desktop.ini',
})


def check_limit(value: object, name: str = 'max_uncompressed_size') -> int:
    """``max_uncompressed_size`` as an int: a positive integer (``TypeError`` / ``ValueError`` otherwise)."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not bool.")
    try:
        limit = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}.") from None
    if limit <= 0:
        raise ValueError(f"{name} must be positive, got {limit}.")
    return limit


def byte_limits(data: bytes | bytearray | memoryview, max_input_bytes: int | None,
                max_decompressed_bytes: int | None, max_uncompressed_size: int) -> int:
    """Check buffer size before copying and apply the tighter container budget."""
    if max_input_bytes is not None:
        maximum = check_limit(max_input_bytes, 'max_input_bytes')
        if memoryview(data).nbytes > maximum:
            raise ValueError(f"Input exceeds max_input_bytes ({maximum} bytes).")
    limit = check_limit(max_uncompressed_size)
    if max_decompressed_bytes is not None:
        limit = min(limit, check_limit(max_decompressed_bytes, 'max_decompressed_bytes'))
    return limit


def kind(head: bytes) -> str | None:
    """The container ``head`` (the first bytes of a file) starts: 'gzip', 'bzip2', 'xz' or 'zip'; None if none."""
    if head.startswith(_GZIP_MAGIC):
        return 'gzip'
    if head[:3] == b'BZh' and head[3:4] in b'123456789' and head[3:4] and head[4:10] in _BZIP2_BLOCK:
        return 'bzip2'
    if head.startswith(_XZ_MAGIC):
        return 'xz'
    if head.startswith(_ZIP_MAGIC):
        return 'zip'
    return None


def inner_name(name: str) -> str:
    """The name of the module a gzip, bzip2 or xz file called ``name`` holds: ``song.mod.gz`` holds
    ``song.mod``, ``song.mdz`` ``song.mod`` (``.xmz``: ``.xm``, ``.s3z``: ``.s3m``, ``.itz``: ``.it``)."""
    stem, extension = os.path.splitext(name)
    inner = _INNER_EXTENSIONS.get(extension.lower())
    if inner is None:
        return name
    return stem + (inner.upper() if extension.isupper() else inner)


class ContainerError(ValueError):
    """A container that cannot be read, or a zip archive that does not hold one module (``container``:
    its kind). Going past ``max_uncompressed_size`` is a plain ``ValueError``, not this."""

    def __init__(self, message: str, container: str) -> None:
        super().__init__(message)
        self.container = container


def is_companion(info: zipfile.ZipInfo) -> bool:
    """Whether a zip member is not a module: a folder, or a text, readme, image or system file. Only a
    system file can have a module's extension (``readme_theme.mod`` is a module), and a name with the
    Amiga ``mod.`` prefix is a module whatever its extension (``mod.txt``, ``mod.1st``)."""
    if info.is_dir() or info.filename.endswith('\\'):      # (a folder stored with a DOS separator)
        return True
    parts = info.filename.replace('\\', '/').split('/')
    base = parts[-1].lower()
    if '__MACOSX' in parts or base.startswith('._') or base in _COMPANION_NAMES:
        return True
    extension = os.path.splitext(base)[1]
    if extension in _formats.EXTENSIONS or base.startswith('mod.'):     # (Amiga names: mod.songname)
        return False
    return base.startswith('readme') or extension in _COMPANION_EXTENSIONS


@dataclasses.dataclass
class Unwrapped:
    """What :func:`unwrap` gives: the module's bytes (``src``), the name detection goes by, and the
    container it came out of (None: the bytes as they are)."""

    src: _module_io.Peek
    name: str
    container: str | None

    def tag(self, result: ProbeResult) -> ProbeResult:
        """``result`` with the container it was probed in."""
        return result if self.container is None else dataclasses.replace(result, container=self.container)


@contextlib.contextmanager
def unwrap(src: _module_io.Peek, name: str, limit: int, decompress: bool = True,
           head_size: int = 1 << 16, keep: bool = True) -> Iterator[Unwrapped]:
    """The module in ``src``: what it holds if it is a container (one layer) and ``decompress`` is
    true, else ``src`` itself. ``name`` is the outer file's name; ``head_size`` how much of the
    module to decompress at first (see :class:`InnerPeek`). ``keep`` False (detection): a gzip,
    bzip2 or xz container in a stream read forward (a pipe) is decompressed without keeping the
    compressed bytes past those read so far (a zip archive is read to its end and kept: its
    directory is at its end)."""
    container = kind(src.head[:16]) if decompress else None
    if container is None:
        yield Unwrapped(src, name, None)
        return
    with contextlib.ExitStack() as stack:
        reader: _Reader
        forward = not keep and container != 'zip' and src.reads_forward
        raw = cast(IO[bytes], _PeekReader(src, forward))
        try:
            if container == 'zip':
                archive = stack.enter_context(zipfile.ZipFile(raw))
                member = _member(archive, name)
                _check_lzma_member(src, member, limit)
                reader = stack.enter_context(archive.open(member))
                name = member.filename
            else:
                if container == 'gzip':
                    reader = gzip.GzipFile(fileobj=raw, mode='rb')
                elif container == 'bzip2':
                    reader = bz2.BZ2File(raw)
                else:
                    reader = _XZReader(raw, limit)
                stack.enter_context(reader)
                name = inner_name(name)
        except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, EOFError, RuntimeError,
                NotImplementedError, UnicodeDecodeError) as exc:     # (a name not in UTF-8, flagged as such)
            raise ContainerError(f"Cannot read the {container} container {name or '<data>'!r}: {exc}",
                                 container) from exc
        inner = InnerPeek(reader, head_size, limit, container)
        inner._rereadable = not forward
        yield Unwrapped(inner, name, container)


def _member(archive: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
    """The one module in a zip archive (``ValueError`` if it holds none, or several)."""
    candidates = [info for info in archive.infolist() if not is_companion(info)]
    if len(candidates) != 1:
        found = ', '.join(repr(info.filename) for info in candidates[:5]) + (', ...' if len(candidates) > 5 else '')
        what = f"{len(candidates)} candidate modules ({found})" if candidates else "no candidate module"
        raise ContainerError(f"Expected one module in the zip archive {name or '<data>'!r}, found {what}; "
                             f"text, readme, image and system files are ignored. Open the member with "
                             f"zipfile and pass it to the function instead.", 'zip')
    return candidates[0]


def _lzma_dictionary_limit(limit: int) -> int:
    """The largest LZMA dictionary taken under ``max_uncompressed_size`` ``limit``."""
    return max(limit, _LZMA_DICTIONARY)


def _refuse_dictionary(container: str, limit: int, size: int | None = None) -> ValueError:
    declared = f"a {size}-byte LZMA dictionary" if size is not None else "an LZMA dictionary"
    return ValueError(f"The {container} container needs {declared}, more than max_uncompressed_size "
                      f"({limit} bytes) allows (at most {_lzma_dictionary_limit(limit)} bytes): refused.")


def _check_lzma_member(src: _module_io.Peek, member: zipfile.ZipInfo, limit: int) -> None:
    """Refuse (``ValueError``) an LZMA-compressed zip member whose dictionary (bytes 5-8 of the LZMA
    properties starting its data) is larger than :func:`_lzma_dictionary_limit` allows. What zipfile
    refuses itself (a damaged local header, an encrypted member) is left to it."""
    if member.compress_type != zipfile.ZIP_LZMA or member.flag_bits & 1:
        return
    header = src.at(member.header_offset, 30)
    if len(header) < 30 or not header.startswith(_ZIP_MAGIC):
        return
    start = member.header_offset + 30 + int.from_bytes(header[26:28], 'little') \
        + int.from_bytes(header[28:30], 'little')
    properties = src.at(start, 9)        # version (2 bytes), properties size (2), properties (5)
    if len(properties) < 9 or int.from_bytes(properties[2:4], 'little') < 5:
        return
    size = int.from_bytes(properties[5:9], 'little')
    if size > _lzma_dictionary_limit(limit):
        raise _refuse_dictionary('zip', limit, size)


class _XZReader(io.RawIOBase):
    """The bytes an xz file decompresses to (its streams one after the other, with or without stream
    padding between and after them; anything else after a stream is refused), decoded in at most
    :func:`_lzma_dictionary_limit` bytes of dictionary under ``limit`` (and ``_LZMA_OVERHEAD`` more:
    ``ValueError`` past it, before the decoder allocates the dictionary). Seeking back decompresses
    again from the start."""

    def __init__(self, raw: IO[bytes], limit: int) -> None:
        super().__init__()
        self._raw = raw
        self._limit = limit
        self._memlimit = _lzma_dictionary_limit(limit) + _LZMA_OVERHEAD
        self._rewind()

    def _rewind(self) -> None:
        self._raw.seek(0)
        self._decompressor = lzma.LZMADecompressor(lzma.FORMAT_XZ, memlimit=self._memlimit)
        self._pos = 0
        self._eof = False

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        with memoryview(buffer) as view, view.cast('B') as out:
            data = self._read(len(out))
            out[:len(data)] = data
        return len(data)

    def _decompress(self, data: bytes, size: int) -> bytes:
        try:
            return self._decompressor.decompress(data, size)
        except lzma.LZMAError as exc:
            if 'memory usage limit' in str(exc).lower():
                raise _refuse_dictionary('xz', self._limit) from exc
            raise

    def _read(self, size: int) -> bytes:
        data = b''
        while not self._eof and size > 0 and not data:
            if self._decompressor.eof:
                block = self._past_padding()
                if not block:
                    self._eof = True
                    break
                self._decompressor = lzma.LZMADecompressor(lzma.FORMAT_XZ, memlimit=self._memlimit)
                data = self._decompress(block, size)
            else:
                block = self._raw.read(_READ_ON) if self._decompressor.needs_input else b''
                if not block and self._decompressor.needs_input:
                    raise EOFError("The xz stream ends before its end marker.")
                data = self._decompress(block, size)
        self._pos += len(data)
        return data

    def _past_padding(self) -> bytes:
        """After a stream: the bytes that follow its stream padding (null bytes, a multiple of 4 of them;
        ``lzma.LZMAError`` otherwise), b'' at the end of the file."""
        block, padding = self._decompressor.unused_data, 0
        while True:
            rest = block.lstrip(b'\x00')
            padding += len(block) - len(rest)
            if rest:
                break
            block = self._raw.read(_READ_ON)
            if not block:
                break
        if padding % 4:
            raise lzma.LZMAError(f"Stream padding of {padding} bytes (not a multiple of 4).")
        return rest

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self._pos
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid whence {whence}.")
        if offset < self._pos:
            self._rewind()
        while self._pos < offset and self._read(min(_CHUNK, offset - self._pos)):
            pass
        return self._pos

    def tell(self) -> int:
        return self._pos


class InnerPeek(_module_io.Peek):
    """A :class:`~nodmod._module_io.Peek` of the module a container holds: ``head`` holds its first
    ``head_size`` bytes, and :attr:`size`, :meth:`at` and :meth:`whole` decompress the rest (up to
    ``limit`` bytes) when asked for anything past them."""

    def __init__(self, reader: _Reader, head_size: int, limit: int, container: str) -> None:
        self._file = self._source = self._stream = self._dropped = self._forward = None
        self._origin = self._size = None
        self._extra, self._passed = bytearray(), 0
        self._rereadable = True              # False: the container's bytes cannot be read again
        self._end: tuple[int, bytes] | None = None   # (size, last bytes) once streamed to the end (end())
        self.head = b''
        self._reader = reader
        self._limit = limit
        self._container = container
        buffer = bytearray()
        self._more = self._fill(buffer, min(head_size, limit + 1))
        self.head = bytes(buffer)
        self._more = self._more and len(self.head) == head_size
        self._check(len(self.head))

    def _fill(self, buffer: bytearray, size: int) -> bool:
        """Decompress up to ``size`` more bytes into ``buffer``; False if the module ended first."""
        read = getattr(self._reader, 'read1', self._reader.read)    # (one step: what it decompressed is kept)
        while size > 0:
            try:
                part = read(min(size, _CHUNK))
            except gzip.BadGzipFile as exc:
                if (buffer or self.head) and str(exc).startswith('Not a gzipped file'):
                    return False          # bytes after the last member (padding): ignored, as bzip2 does
                raise ContainerError(f"Cannot decompress the {self._container} container: {exc}",
                                     self._container) from exc
            except (zipfile.BadZipFile, OSError, EOFError, zlib.error, lzma.LZMAError, RuntimeError) as exc:
                raise ContainerError(f"Cannot decompress the {self._container} container: {exc}",
                                     self._container) from exc
            if not part:
                return False
            buffer += part
            size -= len(part)
        return True

    def _check(self, size: int) -> None:
        if size > self._limit:
            raise ValueError(f"The {self._container} container holds more than max_uncompressed_size "
                             f"({self._limit} bytes): refused.")

    @property
    def complete(self) -> bool:
        return not self._more

    @property
    def size(self) -> int:
        return self._end[0] if self._end is not None else len(self.whole())

    @property
    def known_size(self) -> int | None:
        if self._end is not None:
            return self._end[0]
        return None if self._more else len(self.head)      # (finding it means decompressing the rest)

    def end(self, length: int, keep: bool = True) -> tuple[int, bytes]:
        """As :meth:`Peek.end`; with ``keep`` False, the rest is decompressed (still up to ``limit`` bytes)
        without keeping it, but its last ``END_WINDOW`` bytes; :meth:`at` decompresses again from the
        start for bytes before those, and :meth:`whole` too."""
        if not keep and self._more and self._end is None:
            self._back_to_head()
            size, tail = len(self.head), bytearray(self.head[-_module_io.END_WINDOW:])
            more = True
            while more:
                part = bytearray()
                more = self._fill(part, _CHUNK)
                size += len(part)
                self._check(size)
                tail += part
                del tail[:-_module_io.END_WINDOW]
            self._end = (size, bytes(tail))
        size = self.size
        return size, self.at(max(0, size - length), min(length, size))

    def read_ahead(self, offset: int, length: int) -> bytes:
        """As :meth:`Peek.read_ahead`: past the bytes decompressed and kept, the module is decompressed on
        without keeping it; :meth:`at`, :meth:`end` and :meth:`whole` then decompress again from the start."""
        kept = len(self.head)
        if offset + length <= kept or not self._more or self._end is not None:
            return self.at(offset, length)
        out = self.head[offset:] if offset < kept else b''
        start, position = max(offset, kept), kept + self._passed
        if start < position:
            raise OSError(f"A module decompressed on cannot go back to byte {start}.")
        while True:
            part = bytearray()
            wanted = start - position if position < start else offset + length - position
            self._fill(part, min(_CHUNK, wanted))
            self._passed += len(part)
            self._check(kept + self._passed)
            if position >= start:
                return out + bytes(part)
            position += len(part)
            if not part:
                return out

    def _back_to_head(self) -> None:
        """Decompress again from the start, up to the bytes kept, after :meth:`read_ahead` read past them."""
        if self._passed:
            if not self._rereadable:
                raise RuntimeError("The container was decompressed on without keeping it (read_ahead).")
            self._reread(len(self.head), 0)
            self._passed = 0

    def at(self, offset: int, length: int) -> bytes:
        if offset + length <= len(self.head):
            return self.head[offset:offset + length]
        self._back_to_head()
        if self._end is not None:
            size, tail = self._end
            end, start = min(offset + length, size), size - len(tail)
            if offset >= start:
                return tail[offset - start:end - start]
            return self._reread(offset, max(0, end - offset)) if self._rereadable else b''
        if self._more and offset + length - len(self.head) <= _READ_ON:
            # A small range just past what is decompressed (detection's): decompress on to its end only.
            buffer = bytearray(self.head)
            self._more = self._fill(buffer, offset + length - len(buffer))
            self._check(len(buffer))
            self.head = bytes(buffer)
            return self.head[offset:offset + length]
        self.whole()
        return self.head[offset:offset + length]

    def _reread(self, offset: int, length: int) -> bytes:
        """``length`` bytes at ``offset``, decompressed again (the reader seeks back to its start)."""
        try:
            self._reader.seek(offset)
        except (zipfile.BadZipFile, OSError, EOFError, zlib.error, lzma.LZMAError, RuntimeError) as exc:
            raise ContainerError(f"Cannot decompress the {self._container} container: {exc}",
                                 self._container) from exc
        buffer = bytearray()
        self._fill(buffer, length)
        return bytes(buffer)

    def whole(self) -> bytes:
        if self._more:
            self._back_to_head()
            if self._end is not None:          # streamed to its end: decompress again from the head on
                if not self._rereadable:
                    raise RuntimeError("The container was read to its end without keeping it.")
                self._reread(len(self.head), 0)
                self._end = None
            buffer = bytearray(self.head)
            self._fill(buffer, self._limit + 1 - len(buffer))
            self._check(len(buffer))
            self.head = bytes(buffer)
            self._more = False
        return self.head

    def close(self) -> None:
        pass                              # (the reader is closed by unwrap)


class _PeekReader(io.RawIOBase):
    """A seekable binary file over the bytes of a :class:`~nodmod._module_io.Peek` (read as asked for)."""

    def __init__(self, src: _module_io.Peek, forward: bool = False) -> None:
        super().__init__()
        self._src = src
        self._pos = 0
        self._forward = forward          # read past what ``src`` kept without keeping it (read_forward)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        data = (self._src.read_forward if self._forward else self._src.at)(self._pos, len(buffer))
        buffer[:len(data)] = data
        self._pos += len(data)
        return len(data)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self._pos
        elif whence == io.SEEK_END:
            offset += self._src.size
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid whence {whence}.")
        if offset < 0:
            raise OSError(f"Negative seek position {offset}.")     # (as a file's: zipfile takes it for 'not a zip file')
        self._pos = offset
        return offset

    def tell(self) -> int:
        return self._pos
