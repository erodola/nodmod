"""Lightweight module probing utilities for format/capability inspection."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import io
import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from . import _containers, _formats, _module_io
from .types import FileSource
from . import _ssb
from . import soundtracker as _stk

if TYPE_CHECKING:
    from .amssong import AMSSong
    from .mdlsong import MDLSong
    from .song import Song

__all__ = ['ProbeResult', 'detect_format', 'detect_format_from_bytes', 'probe_bytes', 'probe_file']

# Tags (bytes 1080-1083) with a fixed channel count. Others name the count:
# xCHN (1-9 channels), xxCH / xxCN (10-32), TDZx (1-9).
_MOD_MAGIC_CHANNELS = {
    'M.K.': 4, 'M!K!': 4, 'M&K!': 4, 'FEST': 4, 'N.T.': 4,  # ProTracker, (His Master's) NoiseTracker
    'FLT4': 4, 'EXO4': 4, 'FLT8': 8, 'EXO8': 8,              # StarTrekker
    'OKTA': 8, 'OCTA': 8, 'CD81': 8, 'CD61': 6,              # Oktalyzer, Octalyser
}


def mod_tag_channels(tag: str) -> int | None:
    """Return the channel count a MOD format tag gives, or None if it is not a MOD tag nodmod loads."""
    if tag in _MOD_MAGIC_CHANNELS:
        return _MOD_MAGIC_CHANNELS[tag]
    if len(tag) == 4 and tag[0].isdigit() and tag[1:] == 'CHN' and tag[0] != '0':
        return int(tag[0])
    if len(tag) == 4 and tag[:2].isdigit() and tag[2:] in ('CH', 'CN') and 10 <= int(tag[:2]) <= 32:
        return int(tag[:2])
    if len(tag) == 4 and tag[:3] == 'TDZ' and tag[3].isdigit() and tag[3] != '0':
        return int(tag[3])
    return None


@dataclass(frozen=True)
class ProbeResult:
    """Structured result returned by :func:`probe_file` and :func:`probe_bytes`.

    ``path`` is the probed path, or for a file object or bytes the file name
    they go by (the ``filename`` hint, else a file object's ``name``; '' if none).
    ``container`` is the compressed container the module was found in
    (``'gzip'``, ``'bzip2'``, ``'xz'`` or ``'zip'``), or None.
    """

    path: str
    """The probed path, or the file name a file object or bytes go by ('' if none)."""
    detected_format: str | None
    """The detected format's name (``'mod'``, ``'xm'``...), or None."""
    supported: bool
    """Whether the module can be loaded."""
    loader: str | None
    """The name of the class that loads it (``'MODSong'``...), or None."""
    warnings: tuple[str, ...]
    """What is unusual about the module, though it loads (a missing format tag, a value read as another)."""
    errors: tuple[str, ...]
    """Why the module cannot be loaded (empty if it can)."""
    metadata: dict[str, object]
    """What the header says (title, channel, pattern and sample counts...); the keys depend on the format."""
    container: str | None = None
    """The compressed container the module was found in (``'gzip'``, ``'bzip2'``, ``'xz'`` or
    ``'zip'``), or None."""


def _looks_like_mod_tag(tag: bytes) -> bool:
    """Return True for a MOD format tag (bytes 1080-1083), supported or not.

    Besides M.K., M!K! and FLT4: xCHN / xxCH / xxCN channel counts, FLT8, CD81,
    OKTA, OCTA and TDZx. Files without a tag (15-sample SoundTracker modules)
    are recognized by their .mod extension only.
    """
    text = tag.decode('latin-1')
    if text in _MOD_MAGIC_CHANNELS or text in ('FLT8', 'CD81', 'OKTA', 'OCTA', 'M&K!', 'N.T.'):
        return True
    return ((text[0].isdigit() and text[1:] == 'CHN') or (text[:2].isdigit() and text[2:] in ('CH', 'CN'))
            or (text[:3] == 'TDZ' and text[3].isdigit()))


def _is_mptm(src: _module_io.Peek, keep: bool = True) -> bool:
    """An IT file OpenMPT extended (MPTM): its version is 0x889-0xFFF and the last 4 bytes point to OpenMPT's data.

    With ``keep`` False (detection only), a module whose size cannot be found by seeking (in a container, or
    a stream that can only seek forward) is read to its end without keeping more than its last bytes
    (:meth:`~nodmod._module_io.Peek.end`)."""
    data = src.head
    if len(data) < 0x2A or not 0x888 < struct.unpack_from('<H', data, 0x28)[0] <= 0xFFF:
        return False
    size, last = src.end(4, keep)
    if size < 0xC4:
        return False
    ptr = struct.unpack('<I', last)[0]
    return 0x100 <= ptr < size and src.at(ptr, 3) == b'228'


# The module and function that check each format's header for detection, imported on first use.
_HEADER_CHECKS = {
    'stm': ('stmsong', 'stm_header_problem'),
    'stx': ('stxsong', 'stx_header_problem'),
    'mtm': ('mtmsong', 'mtm_header_problem'),
    '669': ('composer669song', 'c669_header_problem'),
    'ptm': ('ptmsong', 'ptm_header_problem'),
    'imf': ('imfsong', 'imf_header_problem'),
    'dbm': ('dbmsong', 'dbm_header_problem'),
    'mdl': ('mdlsong', 'mdl_header_problem'),
    'ams': ('amssong', 'ams_header_problem'),
    'digi': ('digisong', 'digi_header_problem'),
    'okt': ('oktsong', 'okt_header_problem'),
    'stp': ('stpsong', 'stp_header_problem'),
    'ult': ('ultsong', 'ult_header_problem'),
}


def _header_problem(name: str, data: bytes, size: int | None = None) -> str | None:
    """What is wrong with ``data`` as a header of format ``name`` (a key of ``_HEADER_CHECKS``), or None.
    ``size``: the module's size, when ``data`` is only its head (the 669, MTM, STX, IMF and AMS checks)."""
    module, function = _HEADER_CHECKS[name]
    check: Callable[..., str | None] = getattr(importlib.import_module(f'.{module}', __package__), function)
    return check(data) if size is None else check(data, size)


# Probing reads the first 64 KiB of a module (#199), and further only when a check needs it: the
# end of an IT file (MPTM), the headers an IT, S3M or DigiBooster Pro probe points to, or the whole
# file for the Digitrakker and AMS probes and for the rare header that runs past the head (a check
# that fails there is run again on the whole file). Detection reads the head, the module's size
# (found by seeking to its end) and a few small ranges: the end of an IT file (MPTM), and the chunk
# headers of a DigiBooster Pro or Digitrakker module whose song information lies past the head (#333).
_HEAD_SIZE = 1 << 16

# Detection's stand-in for the size of a module that cannot be found without reading all of it (one in
# a container, or in a stream that cannot seek from its end): a size no header needs more than.
_UNKNOWN_SIZE = 1 << 62

# How far a FAR header and order list can run: a 98-byte header, a message of up to 65,535 bytes and the
# 771-byte order list header.
_FAR_HEADER_REACH = 98 + 0xFFFF + 771

# The most chunk headers detection reads looking for an Oktalyzer channel setup chunk.
_MAX_CHUNK_WALK = 4096


def _detection_size(src: _module_io.Peek) -> int:
    """The module's size, for detection: ``_UNKNOWN_SIZE`` if it cannot be found without reading the rest."""
    size = src.known_size
    return _UNKNOWN_SIZE if size is None else size


def _sized_header_passes(name: str, src: _module_io.Peek) -> bool:
    """Whether the header check of format ``name`` (669, MTM, STX, IMF or AMS) passes, for detection: run on
    the module's head, the lengths it checks taken against the module's size."""
    return _header_problem(name, src.head, _detection_size(src)) is None


def _chunk_header(name: str, src: _module_io.Peek, keep: bool = True) -> bytes:
    """The start of a DigiBooster Pro (``'dbm'``) or Digitrakker (``'mdl'``) module followed by its song
    information chunk (``INFO`` / ``IN``, at most its first 128 bytes) only, found by reading the chunk
    headers before it; the start alone if it is not among the first ``MAX_CHUNKS`` chunks (the most a module
    of these formats holds) or the module ends first.

    The headers are read where they lie, past the head too: where the module's size is not known (in a
    container, or a stream that cannot seek) by reading on, so that detection decides the same as on the
    whole module; with ``keep`` False (``src`` is used for detection only), without keeping what lies past
    the head (:meth:`~nodmod._module_io.Peek.read_ahead`)."""
    from . import dbmsong, mdlsong
    start, tag, length_format, max_chunks = ((8, b'INFO', '>I', dbmsong.MAX_CHUNKS) if name == 'dbm'
                                             else (5, b'IN', '<I', mdlsong.MAX_CHUNKS))
    header = len(tag) + 4
    size = src.known_size
    read = src.read_ahead if size is None and not keep else src.at
    pos = start
    for _ in range(max_chunks):
        if size is not None and pos + header > size:
            break
        raw = read(pos, header)
        if len(raw) < header:                        # (the end of a module whose size is not known)
            break
        length = struct.unpack_from(length_format, raw, len(tag))[0]
        if raw[:len(tag)] == tag:
            payload = read(pos + header, min(length, 128))
            return src.head[:start] + tag + struct.pack(length_format, len(payload)) + payload
        pos += header + length
    return src.head[:start]


def _start_header_claims(src: _module_io.Peek, dbm: bool, mdl: bool, ams: bool, keep: bool = True) -> bool:
    """Whether a whole DigiBooster Pro, Digitrakker or AMS header (whose signature is at the start) is there."""
    return any(signature and _start_header_passes(name, src, keep)
               for name, signature in (('dbm', dbm), ('mdl', mdl), ('ams', ams)))


def _start_header_passes(name: str, src: _module_io.Peek, keep: bool = True) -> bool:
    """Whether a whole header of format ``name`` (``'dbm'``, ``'mdl'`` or ``'ams'``) is there, for detection.

    A DigiBooster Pro or Digitrakker header is its signature, version and song information chunk, the first
    one among the chunks (:func:`_chunk_header`), wherever it lies: detection decides the same from a path,
    a container, a stream that cannot seek and the whole module (#341). The chunk count past it is left to
    ``probe_file`` and ``load``, which refuse a module of more than ``MAX_CHUNKS`` chunks: counting them all
    would mean reading the whole module where its size is not known."""
    if name == 'ams':
        return _sized_header_passes(name, src)
    return _header_problem(name, _chunk_header(name, src, keep)) is None


def _head_header_passes(name: str, src: _module_io.Peek) -> bool:
    """Whether the header check of format ``name`` passes, for detection: run on the module's head, the
    lengths and pointers it checks taken against the module's size where it is known.

    DigiBooster 1.x, Soundtracker Pro II and UltraTracker headers lie in the head (at most 610, 204 and
    25,297 bytes long). The OctaMED check reads the first 52 bytes, and checks the pointers there against
    the file's size. A FAR header and order list run to at most 66,404 bytes: their lengths are checked
    against the file's size (where it cannot be found by seeking, against the bytes up to there). An Oktalyzer module's channel setup (its ``CMOD`` chunk, the first
    chunk in files Oktalyzer writes) is looked for past the head by reading the chunk headers before it.
    Where the size cannot be found without reading the rest (in a container, or a stream that cannot
    seek), the chunk is not looked for past the head: such a file is taken for Oktalyzer only if its first
    chunk is the channel setup (:func:`_okt_channel_setup_first`), and probe_file and load check the rest.
    """
    data = src.head
    if name == 'med':
        return _med_header_problem(data, _detection_size(src)) is None
    if name == 'far':
        from .farsong import far_header_problem
        if src.complete:
            return far_header_problem(data) is None
        size = src.known_size
        if size is None:            # (the bytes up to the longest header and order list: a small range)
            size = len(data) + len(src.at(len(data), max(0, _FAR_HEADER_REACH - len(data))))
        return far_header_problem(data, size=size) is None
    problem = _header_problem(name, data)
    if problem is not None and name == 'okt' and not src.complete and data.startswith(b'OKTASONG'):
        size = src.known_size
        return _okt_channel_setup_first(data) if size is None else _okt_channel_setup_in(src, size)
    return problem is None


def _okt_channel_setup_first(head: bytes) -> bool:
    """Whether the first chunk of an Oktalyzer module is its channel setup (``CMOD``, of at least the 8 bytes
    it holds, in ``head``), as in every file Oktalyzer writes: what detection takes for an Oktalyzer module
    whose size is not known and whose channel setup is not found in the head otherwise. A module of another
    format whose title starts with ``OKTASONG`` fails it unless its title goes on with such a chunk."""
    return (len(head) >= 24 and head[8:12] == b'CMOD'
            and struct.unpack_from('>I', head, 12)[0] >= 8)


def _okt_channel_setup_in(src: _module_io.Peek, size: int) -> bool:
    """Whether an Oktalyzer module of ``size`` bytes has a channel setup (``CMOD`` chunk), found by
    reading its chunk headers up to the first that holds another ID, as ``load`` reads them (in
    ``_MAX_CHUNK_WALK`` chunks: past them, taken as found)."""
    from .oktsong import CHUNK_IDS
    pos = 8
    for _ in range(_MAX_CHUNK_WALK):
        if pos + 8 > size:
            return False
        raw = src.at(pos, 8)
        if raw[:4] not in CHUNK_IDS:
            return False
        length = struct.unpack_from('>I', raw, 4)[0]
        if raw[:4] == b'CMOD' and length >= 8 and pos + 16 <= size:
            return True
        pos += 8 + length
    return True


def _dbm_info_in(data: bytes) -> bool:
    """Whether the counts ``dbm_header_problem`` checks are in ``data``, the head of a DigiBooster Pro
    module: the rest of the module does not change what it finds there (#254)."""
    from .dbmsong import _read_chunks
    info = next((payload for tag, _, payload in _read_chunks(data)[0] if tag == b'INFO'), None)
    return info is not None and len(info) >= 10


def _detect_format_from_data(path: str, data: bytes) -> str | None:
    """:func:`detect_format` for the bytes of a whole module: as for a file object of them, from their head."""
    with _module_io.Peek(io.BytesIO(data), _HEAD_SIZE) as src:
        return _detect(path, src)


def _detect(path: str, src: _module_io.Peek, keep: bool = True) -> str | None:
    """The format of a module, from its head (and its size and a few small ranges, see ``_HEAD_SIZE``).
    ``keep`` False: ``src`` is used for detection only (see :func:`_is_mptm`)."""
    return _detect_from(path, src, keep)


class _Clues:
    """What detection reads of a module: its head (or all of it, ``data``) and the signatures found there,
    each computed when a rule first asks for it."""

    def __init__(self, path: str, src: _module_io.Peek, keep: bool = True) -> None:
        self.path, self.src, self.data, self.keep = path, src, src.head, keep

    @functools.cached_property
    def s3m_signature(self) -> bool:
        return len(self.data) >= 48 and self.data[44:48] == b'SCRM'

    @functools.cached_property
    def dbm_signature(self) -> bool:
        return self.data[:4] == b'DBM0'

    @functools.cached_property
    def mdl_signature(self) -> bool:
        return self.data[:4] == b'DMDL'

    @functools.cached_property
    def ams_signature(self) -> bool:
        return self.data[:7] in (b'Extreme', b'AMShdr\x1a')

    @functools.cached_property
    def mtm_signature(self) -> bool:
        return self.data[:3] == b'MTM' and len(self.data) >= 66

    @functools.cached_property
    def digi_signature(self) -> bool:
        return self.data[:20] == b'DIGI Booster module\x00'

    @functools.cached_property
    def okt_signature(self) -> bool:
        return self.data[:8] == b'OKTASONG'

    @functools.cached_property
    def far_signature(self) -> bool:
        return self.data[:4] == b'FAR\xfe'

    @functools.cached_property
    def stp_signature(self) -> bool:
        return self.data[:4] == b'STP3'

    @functools.cached_property
    def ult_signature(self) -> bool:
        return self.data[:14] == b'MAS_UTrack_V00'

    @functools.cached_property
    def imf_signature(self) -> bool:
        return len(self.data) >= 64 and self.data[60:64] == b'IM10'

    @functools.cached_property
    def med_signature(self) -> bool:
        return self.data[:3] == b'MMD' and self.data[3:4] in (b'0', b'1', b'2', b'3', b'C')

    @functools.cached_property
    def ptm_signature(self) -> bool:
        return len(self.data) >= 48 and self.data[44:48] == b'PTMF'

    @functools.cached_property
    def stx_signature(self) -> bool:
        return len(self.data) >= 64 and self.data[60:64] == b'SCRM'

    @functools.cached_property
    def c669(self) -> bool:
        """A Composer 669 signature (weak) with a whole header."""
        return self.data[:2] in (b'if', b'JN') and _sized_header_passes('669', self.src)

    def signature_passes(self, name: str) -> bool:
        """Whether the signature of start-header format ``name`` (``'dbm'``, ``'mdl'`` or ``'ams'``) is there
        with a whole header."""
        return bool(getattr(self, f'{name}_signature')) and _start_header_passes(name, self.src, self.keep)


def _s3m_rule(c: _Clues) -> bool:
    # SCRM at byte 44 with the S3M type byte (0x10) at 29, unless a whole DigiBooster Pro, Digitrakker or
    # AMS header claims the file: bytes 29 and 44 lie in their header fields (an AMS title is 0-30
    # characters long, so its speed or a count can land on byte 29), and an S3M whose title starts with
    # their signature fails their header checks. Without the type byte the file is still taken for a
    # damaged S3M, but only after the signatures at the start of the file.
    return c.s3m_signature and c.data[29] == 0x10 and not _start_header_claims(
        c.src, c.dbm_signature, c.mdl_signature, c.ams_signature, c.keep)


def _mod_tag_rule(c: _Clues) -> bool:
    data = c.data
    return len(data) >= 1084 and _looks_like_mod_tag(data[1080:1084]) and not (c.c669 and _mod_probe_refuses(data))


def _soundtracker_rule(c: _Clues) -> bool:
    # An untagged 15-sample module named as one ("title", Amiga-style "mod.title", or a MOD extension:
    # .mod, .stk, .m15).
    name = os.path.basename(c.path.lower())
    return (not os.path.splitext(name)[1] or name.startswith('mod.') or name.endswith(_MOD_EXTENSIONS)) \
        and _stk.looks_like_soundtracker(c.data)


_MOD_EXTENSIONS = _formats.BY_NAME['mod'].extensions


# Detection: the first rule whose test passes names the format; failing them all, the extension fallback
# (``_EXTENSION_FORMATS``). The checks read ``data``: the head of the module, or all of it. Those whose
# header can run past the head check its lengths against the module's size (_sized_header_passes); the
# others read at most its first 22 KB (a PTM header and sample headers).
#
# 'signature': strong signatures, most with a whole header. Signatures at the start of the file come
# before the MOD tag at byte 1080, which these formats can hold by chance (in a sample name, say).
# 'weak': weak signatures (a damaged S3M once the start-of-file signatures are ruled out, PTM, SoundFX,
# STX, Scream Tracker 2's header values, the MOD tag, Composer 669), each with its whole header first.
# 'damaged': a signature whose header check failed, once no other format claims the file (probe_file
# and load say what is wrong); an untagged Soundtracker module named as one comes first, as its title
# can start with one of these signatures.
_DETECTION_RULES: tuple[tuple[str, str, Callable[[_Clues], bool]], ...] = (
    ('signature', 'xm', lambda c: c.data.startswith(b'Extended Module: ')),
    ('signature', 'mptm', lambda c: c.data.startswith(b'IMPM') and _is_mptm(c.src, c.keep)),
    ('signature', 'it', lambda c: c.data.startswith(b'IMPM')),
    ('signature', 's3m', _s3m_rule),
    ('signature', 'mtm', lambda c: c.mtm_signature and _sized_header_passes('mtm', c.src)),
    ('signature', 'digi', lambda c: c.digi_signature and _head_header_passes('digi', c.src)),
    ('signature', 'okt', lambda c: c.okt_signature and _head_header_passes('okt', c.src)),
    ('signature', 'far', lambda c: c.far_signature and _head_header_passes('far', c.src)),
    ('signature', 'stp', lambda c: c.stp_signature and _head_header_passes('stp', c.src)),
    ('signature', 'ult', lambda c: c.ult_signature and _head_header_passes('ult', c.src)),
    ('signature', 'imf', lambda c: c.imf_signature and _sized_header_passes('imf', c.src)),
    ('signature', 'med', lambda c: c.med_signature and _head_header_passes('med', c.src)),
    ('signature', 'dbm', lambda c: c.signature_passes('dbm')),
    ('signature', 'mdl', lambda c: c.signature_passes('mdl')),
    ('signature', 'ams', lambda c: c.signature_passes('ams')),
    ('weak', 's3m', lambda c: c.s3m_signature),          # a damaged one
    # PTMF at byte 44 is weaker (an STP order list, a 669 message or a MOD / STM name can hold it).
    ('weak', 'ptm', lambda c: c.ptm_signature and _header_problem('ptm', c.data) is None),
    # SoundFX: a signature at byte 60 or 124 (a valid Scream Tracker 2 header wins).
    ('weak', 'sfx', lambda c: _sfx_signature(c.data) and _header_problem('stm', c.data) is not None),
    # Scream Tracker Music Interface Kit (often named .stm).
    ('weak', 'stx', lambda c: c.stx_signature and _sized_header_passes('stx', c.src)),
    # Scream Tracker 2: no magic, but a header with several fixed values (checked before the MOD tag).
    ('weak', 'stm', lambda c: _header_problem('stm', c.data) is None),
    ('weak', 'mod', _mod_tag_rule),
    ('weak', 'stx', lambda c: c.stx_signature),          # a damaged one
    ('weak', '669', lambda c: c.c669),                   # Composer 669: a weak signature, so a whole header
    ('weak', 'ptm', lambda c: c.ptm_signature),          # a damaged one
    ('damaged', 'mod', _soundtracker_rule),
    ('damaged', 'mtm', lambda c: c.mtm_signature),
    ('damaged', 'digi', lambda c: c.digi_signature),
    ('damaged', 'okt', lambda c: c.okt_signature),
    ('damaged', 'far', lambda c: c.far_signature),
    ('damaged', 'stp', lambda c: c.stp_signature),
    ('damaged', 'ult', lambda c: c.ult_signature),
    ('damaged', 'imf', lambda c: c.imf_signature),
    ('damaged', 'dbm', lambda c: c.dbm_signature),
    ('damaged', 'mdl', lambda c: c.mdl_signature),
    ('damaged', 'ams', lambda c: c.ams_signature),
    ('damaged', 'med', lambda c: c.med_signature),
)

# The extension fallback of detection, in the order it is tried (``str.endswith``: a bare ``.mod`` name
# matches too).
_EXTENSION_FORMATS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    (spec.extensions, spec.name) for spec in _formats.FORMATS)


def _detect_from(path: str, src: _module_io.Peek, keep: bool = True) -> str | None:
    clues = _Clues(path, src, keep)
    for _, name, test in _DETECTION_RULES:
        if test(clues):
            return name
    lower = path.lower()
    for suffixes, fmt in _EXTENSION_FORMATS:
        if lower.endswith(suffixes):
            return fmt
    return None


def _med_header_problem(data: bytes, size: int) -> str | None:
    """What is wrong with an OctaMED header (MMD0-MMD3, or MMDC), its pointers checked against the file's size."""
    from .medsong import med_header_problem
    if data[:4] == b'MMDC':
        data = b'MMD0' + data[4:]           # packed by MMDC: the same header
    return med_header_problem(data, size)


def _sfx_signature(data: bytes) -> bool:
    """Whether a SoundFX header (``SONG`` at byte 60 or ``SO31`` at 124) is valid."""
    from .sfxsong import sfx_header_problem
    return (data[60:64] == b'SONG' or data[124:128] == b'SO31') and sfx_header_problem(data) is None


def detect_format(path: FileSource, *, filename: str | None = "", decompress: bool = True,
                  max_uncompressed_size: int = 64 * 1024 * 1024) -> str | None:
    """Detect likely tracker format from lightweight file signatures.

    Reads the first 64 KiB of the module, its size (where seeking finds it) and a
    few small ranges. An IMPM file with an MPTM version is read to its end, without
    keeping it, where its size cannot be found by seeking (in a container, or a
    stream that cannot seek; a gzip, bzip2 or xz container read from such a stream
    is decompressed without keeping its compressed bytes, while a zip archive is
    read to its end, its directory being there).

    :param path: A path, or a readable binary file object (read from its current
        position; a seekable one is put back where it was, one that cannot seek,
        such as a pipe, is left after what was read, and a reader of one's own
        whose ``read()`` takes no size is read to its end).
    :param filename: For a file object, the file name to go by (default: the
        object's ``name``, if it has one), for modules recognized by their
        extension only. Ignored for paths.
    :param decompress: True (the default) to look inside a gzip, bzip2, xz or
        single-module zip container, told by its first bytes (see
        :func:`~nodmod.load_song`); False to detect the bytes as they are.
    :param max_uncompressed_size: The most bytes a container may decompress to
        (default 64 MiB); past it, ``ValueError``. Detection decompresses only
        the module's first 64 KiB, unless a header check needs more.
    :return: The format's name (``'mod'``, ``'xm'``...), or None. None too for
        a container that cannot be read (damaged, or cut short where detection
        reads) and for a zip archive that does not hold one module (a ``.docx``,
        a ``.jar``...).
    :raises OSError: A file object that seeks to its end and then cannot seek back to where it
        was (the bytes between are lost to it; one that cannot go back to the module's start at
        all is read in order instead).
    """
    limit = _containers.check_limit(max_uncompressed_size)
    try:
        with _module_io.Peek(path, _HEAD_SIZE) as src, \
                _containers.unwrap(src, _detection_name(path, filename), limit, decompress,
                                   keep=False) as inner:
            return _detect(inner.name, inner.src, keep=False)
    except _containers.ContainerError:
        return None


def detect_format_from_bytes(data: bytes | bytearray | memoryview, *, filename: str | None = "",
                             decompress: bool = True,
                             max_uncompressed_size: int = 64 * 1024 * 1024, max_input_bytes: int | None = None,
                             max_decompressed_bytes: int | None = None) -> str | None:
    """:func:`detect_format` for a module held in memory (``filename``, ``decompress`` and
    ``max_uncompressed_size`` as there). Optional positive limits cap the input
    buffer size and the number of bytes decompressed during detection."""
    limit = _containers.byte_limits(data, max_input_bytes, max_decompressed_bytes, max_uncompressed_size)
    try:            # (read as a file object of the bytes is: from their head, #333 audit)
        with _module_io.Peek(_module_io.payload_reader(data), _HEAD_SIZE) as src, \
                _containers.unwrap(src, _module_io.name_hint(filename), limit, decompress, keep=False) as inner:
            return _detect(inner.name, inner.src, keep=False)
    except _containers.ContainerError:
        return None


def _detection_name(source, filename: str | None) -> str:
    """The file name detection goes by: a path's, or a file object's (see :func:`detect_format`)."""
    if _module_io.is_reader(source):
        return _module_io.stream_name(source, filename)
    return os.fsdecode(source) if isinstance(source, (str, bytes, os.PathLike)) else ''


def _probe_mod(path: str, data: bytes) -> ProbeResult:
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}

    tag = data[1080:1084].decode('latin-1') if len(data) >= 1084 else ''
    if mod_tag_channels(tag) is None and _stk.looks_like_soundtracker(data):
        song_length = data[470]
        metadata.update(magic=None, n_samples=15, n_channels=4, song_length=song_length,
                        tempo_byte=data[471], max_pattern_index=max(data[472:472 + song_length], default=0))
        warnings.append("No format tag: recognized as a 15-sample Soundtracker module by checking its header.")
        return ProbeResult(path, 'mod', True, 'MODSong', tuple(warnings), tuple(errors), metadata)

    if len(data) < 1084:
        errors.append(f"MOD header is truncated ({len(data)} bytes, expected at least 1084).")
        return ProbeResult(path, 'mod', False, None, tuple(warnings), tuple(errors), metadata)

    magic = data[1080:1084].decode('latin-1', errors='replace')
    song_length = data[950]
    restart_raw = data[951]
    table = data[952:1080]
    max_pattern_index = max(table[:song_length]) if song_length > 0 else 0

    metadata['magic'] = magic
    metadata['song_length'] = song_length
    metadata['restart_raw'] = restart_raw
    metadata['max_pattern_index'] = max_pattern_index
    metadata['n_channels'] = mod_tag_channels(magic)
    metadata['n_samples'] = 31

    if song_length > 128:
        warnings.append(f"MOD song length {song_length} is past the 128 orders the file stores; read as 128.")
    if mod_tag_channels(magic) is None:
        errors.append(
            f"Unsupported MOD magic {magic!r}. Supported: {', '.join(sorted(_MOD_MAGIC_CHANNELS))}, "
            "xCHN, xxCH, xxCN and TDZx."
        )
    if song_length == 0:
        warnings.append("MOD song length is 0.")

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='mod',
        supported=supported,
        loader='MODSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _stk_pattern_problem(src: _module_io.Peek) -> str | None:
    """The error ``MODSong``'s load raises for a 15-sample Soundtracker module too short for the patterns and
    samples its header describes (see ``soundtracker.pattern_count``); None if it does not."""
    data = src.head
    if len(data) >= 1084 and mod_tag_channels(data[1080:1084].decode('latin-1')) is not None:
        return None                                          # (a tagged MOD)
    total = sum(2 * _stk.sample_header(data, i)[1] for i in range(15))
    start = src.at(0, min(src.size, _stk.HEADER_SIZE + 129 * _stk.PATTERN_SIZE))   # (a hidden pattern included)
    if _stk.pattern_count(start, total, size=src.size) is None:
        return "Not a supported MOD file: too short for the Soundtracker module its header describes."
    return None


def _probe_xm(path: str, src: _module_io.Peek) -> ProbeResult:
    from ._xm_validation import xm_header_problem, xm_pattern_problem
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}
    data = src.head

    if len(data) < 80:
        errors.append(f"XM header is truncated ({len(data)} bytes, expected at least 80).")
        return ProbeResult(path, 'xm', False, None, tuple(warnings), tuple(errors), metadata)

    if not data.startswith(b'Extended Module: '):
        errors.append("Missing XM signature 'Extended Module: '.")
        return ProbeResult(path, 'xm', False, None, tuple(warnings), tuple(errors), metadata)

    # What load refuses (the header, then the 9-byte pattern headers, read where they are).
    problem = xm_header_problem(data, src.size) or xm_pattern_problem(
        src.at, 60 + struct.unpack_from('<I', data, 60)[0], struct.unpack_from('<H', data, 70)[0], src.size)
    if problem:
        return ProbeResult(path, 'xm', False, None, (), (problem,), {})

    tracker_name = data[38:58].rstrip(b'\x00').decode('latin-1', errors='replace')
    metadata['tracker_name'] = tracker_name
    metadata['version'] = struct.unpack_from('<H', data, 58)[0]
    header_size = struct.unpack_from('<I', data, 60)[0]
    metadata['header_size'] = header_size

    metadata['song_length'] = struct.unpack_from('<H', data, 64)[0]
    metadata['restart_position'] = struct.unpack_from('<H', data, 66)[0]
    metadata['n_channels'] = struct.unpack_from('<H', data, 68)[0]
    metadata['n_patterns'] = struct.unpack_from('<H', data, 70)[0]
    metadata['n_instruments'] = struct.unpack_from('<H', data, 72)[0]
    metadata['default_speed'] = struct.unpack_from('<H', data, 76)[0]
    metadata['default_tempo'] = struct.unpack_from('<H', data, 78)[0]

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='xm',
        supported=supported,
        loader='XMSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _s3m_sample_repeats(src: _module_io.Peek, offsets: list[int], stereo: bool = True) -> str | None:
    """The error S3M and STX loads raise for the instrument headers at ``offsets``: a header past the end of
    the file, a type or packing they do not take, a stereo sample in STX (``stereo=False``), or samples reading
    stored data again past the load's budget (see ``song._Padding``); None if they raise none. Sample data the
    end of the file cuts short loads (#305), its frames counted as the load counts them."""
    from .song import _Padding, _planar_frames_to_load
    padding = _Padding(src.size)
    for idx, offset in enumerate(offsets, start=1):
        if offset + 80 > src.size:
            return f"Invalid S3M instrument pointer at slot {idx}."
        header = src.at(offset, 32)
        if header[0] != 1:
            if header[0] > 7:
                return f"Unsupported S3M instrument type {header[0]} at instrument {idx}."
            continue    # an empty slot, or an Adlib instrument (loaded and saved as stored)
        if header[30] != 0:
            return f"Packed S3M samples are unsupported (instrument {idx})."
        if header[31] & 0x02 and not stereo:     # (#304)
            from .stxsong import STXSong
            return (f"Stereo samples are not part of the STX format (instrument {idx}): "
                    f"{STXSong._MONO_SAMPLES_REASON}")
        start = (header[13] << 16 | struct.unpack_from('<H', header, 14)[0]) << 4
        # (16-bit: 2 bytes a frame; stereo: the left channel, then the right one)
        width, channels = (2 if header[31] & 0x04 else 1), (2 if header[31] & 0x02 else 1)
        frames = struct.unpack_from('<I', header, 16)[0] if start else 0
        kept = _planar_frames_to_load(frames, src.size - start, width, channels, padding) if frames else 0
        if kept:
            try:
                padding.claim(start, start + frames * width * channels, kept * width * channels)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _stx_word(src: _module_io.Peek, offset: int) -> int:
    """The little-endian word at ``offset``, or 0 past the end of the module (as STXSong.load reads it)."""
    word = src.at(offset, 2)
    return struct.unpack('<H', word)[0] if len(word) == 2 else 0


def _stx_sample_repeats(src: _module_io.Peek) -> str | None:
    """:func:`_s3m_sample_repeats` for an STX module (its sample table, as STXSong.load reads it), and the
    order list and patterns the load refuses (#318)."""
    from .stmsong import _ORDER_END
    from .stxsong import _MAX_PATTERN_BYTES, _NEW_PATTERN_SIZE
    orders_at, n_orders = (struct.unpack_from('<H', src.head, 36)[0] << 4) + 32, struct.unpack_from('<H', src.head, 52)[0]
    entries = src.at(orders_at, 5 * n_orders)
    if any(order > 63 and order not in (_ORDER_END, 255) for order in entries[::5]):
        return "Not an STX module: the order list names patterns past 63."
    patterns, n_patterns = struct.unpack_from('<H', src.head, 32)[0] << 4, struct.unpack_from('<H', src.head, 48)[0]
    pointers = src.at(patterns, 2 * n_patterns)
    pattern_ptrs = struct.unpack(f'<{len(pointers) // 2}H', pointers)
    for p_idx, ptr in enumerate(pattern_ptrs):
        if ptr << 4 > src.size:     # (as the load refuses it)
            return f"Not an STX module: pattern {p_idx} starts past the end of the file."
    pattern_size = struct.unpack_from('<H', src.head, 28)[0]
    if pattern_ptrs and pattern_size != _NEW_PATTERN_SIZE and _stx_word(src, pattern_ptrs[0] << 4) == pattern_size:
        for p_idx, ptr in enumerate(pattern_ptrs):     # the old format: each pattern starts with its size
            if _stx_word(src, ptr << 4) > _MAX_PATTERN_BYTES:
                return f"Not an STX module: pattern {p_idx} is too large."
    table, n_samples = struct.unpack_from('<H', src.head, 34)[0] << 4, struct.unpack_from('<H', src.head, 50)[0]
    pointers = src.at(table, 2 * n_samples)
    return _s3m_sample_repeats(src, [para << 4 for para in struct.unpack(f'<{len(pointers) // 2}H', pointers)],
                               stereo=False)


def _stm_sample_repeats(src: _module_io.Peek) -> str | None:
    """The error a Scream Tracker 2 load raises for samples reading stored data again past the load's budget
    (see ``song._Padding``); None if they do not."""
    from .stmsong import _HEADER_SIZE, _SAMPLE_HEADER_SIZE, _sample_span
    from .song import _Padding
    padding = _Padding(src.size)
    for idx in range(31):
        header = src.at(_HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE, _SAMPLE_HEADER_SIZE)
        if len(header) < _SAMPLE_HEADER_SIZE:
            break
        offset, length, kept, _ = _sample_span(header, src.size, padding)
        if length and _HEADER_SIZE < offset < src.size:
            try:
                padding.claim(offset, offset + kept, kept)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _ptm_sample_repeats(src: _module_io.Peek) -> str | None:
    """The error a PTM load raises for samples reading stored data again past the load's budget (see
    ``song._Padding``); None if they do not."""
    from .ptmsong import _HEADER_SIZE, _SAMPLE_HEADER_SIZE, _loaded_length
    from .song import _Padding
    padding = _Padding(src.size)
    for idx in range(struct.unpack_from('<H', src.head, 34)[0]):
        header = src.at(_HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE, _SAMPLE_HEADER_SIZE).ljust(_SAMPLE_HEADER_SIZE,
                                                                                             b'\x00')
        offset, length = struct.unpack_from('<2I', header, 18)
        if header[0] & 0x03 == 1 and length:
            length = _loaded_length(offset, length, 2 if header[0] & 0x10 else 1, src.size, padding)[0]
            try:
                padding.claim(offset, offset + length, length)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _probe_s3m(path: str, src: _module_io.Peek) -> ProbeResult:
    data = src.head
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}

    if len(data) < 96:
        errors.append(f"S3M header is truncated ({len(data)} bytes, expected at least 96).")
        return ProbeResult(path, 's3m', False, None, tuple(warnings), tuple(errors), metadata)

    sig1 = data[28]
    song_type = data[29]
    sig = data[44:48]
    order_count, instrument_count, pattern_count, _flags, _tracker, sample_type = struct.unpack_from('<6H', data, 32)

    metadata['sig1'] = sig1
    metadata['song_type'] = song_type
    metadata['signature'] = sig.decode('latin-1', errors='replace')
    metadata['order_count'] = order_count
    metadata['instrument_count'] = instrument_count
    metadata['pattern_count'] = pattern_count
    metadata['sample_type'] = sample_type

    if song_type != 0x10:
        errors.append(f"Not an S3M module (type={song_type:#04x}, expected 0x10).")
    if sig1 != 0x1A:
        warnings.append(f"Non-standard S3M EOF marker at byte 28 ({sig1:#04x}, expected 0x1a); loading anyway.")
    if sig != b'SCRM':
        errors.append(f"Missing S3M signature 'SCRM' (found {sig!r}).")
    if sample_type not in (1, 2):
        errors.append(f"Unsupported S3M sample type {sample_type}.")
    if instrument_count > 99:
        errors.append(f"Too many instruments {instrument_count} (supported up to 99).")

    table_offset = 96 + order_count
    table_size = 2 * instrument_count + 2 * pattern_count
    if src.size < table_offset + table_size:
        errors.append("Truncated S3M parapointer tables.")
    else:
        instrument_ptrs = struct.unpack(f'<{instrument_count}H', src.at(table_offset, 2 * instrument_count))

        for inst_idx, para in enumerate(instrument_ptrs, start=1):
            inst_offset = para << 4
            if inst_offset + 80 > src.size:
                errors.append(f"Invalid S3M instrument pointer at slot {inst_idx}.")
                continue
            header = src.at(inst_offset, 32)
            inst_type = header[0]
            if 2 <= inst_type <= 7:
                continue  # Adlib instrument: loaded and saved as stored
            if inst_type not in (0, 1):
                errors.append(f"Unsupported S3M instrument type {inst_type} at instrument {inst_idx}.")
                continue
            if inst_type == 1 and header[30] != 0:   # (stereo samples, flag 0x02, load)
                errors.append(f"Packed S3M samples are unsupported (instrument {inst_idx}).")
        pattern_ptrs = struct.unpack(f'<{pattern_count}H', src.at(table_offset + 2 * instrument_count,
                                                                  2 * pattern_count))
        for pat_idx, para in enumerate(pattern_ptrs):
            if para and (para << 4) + 2 > src.size:     # (as the load refuses it)
                errors.append(f"Invalid S3M pattern pointer for pattern {pat_idx}.")
                break
        if not errors:
            problem = _s3m_sample_repeats(src, [para << 4 for para in instrument_ptrs])
            if problem:
                errors.append(problem)
        if not errors:
            from .s3msong import _pattern_spans as _s3m_pattern_spans
            from .song import _check_pattern_repeats
            try:
                _check_pattern_repeats(_s3m_pattern_spans(src.at, src.size, [para << 4 for para in pattern_ptrs]),
                                       src.size)
            except NotImplementedError as exc:
                errors.append(str(exc))

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='s3m',
        supported=supported,
        loader='S3MSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _probe_mptm(path: str, src: _module_io.Peek) -> ProbeResult:
    result = _probe_it(path, src)
    errors = list(result.errors)
    is_mptm = _is_mptm(src)
    if not is_mptm:
        errors.append("Not an MPTM file: no OpenMPT data at the end of the file.")
    elif 0x88A < struct.unpack_from('<H', src.head, 0x28)[0] <= 0x88D:
        errors.append("MPTM files of OpenMPT 1.17.02.46-48 (an older order-list layout) are unsupported.")
    supported = not errors
    metadata = dict(result.metadata)
    warnings = list(result.warnings)
    if is_mptm:
        try:
            metadata.update(_mptm_sequence_metadata(src))
        except _ssb.SsbError as exc:
            warnings.append(f"OpenMPT's order lists cannot be read ({exc}); the IT header's values are given.")
    return dataclasses.replace(result, detected_format='mptm', supported=supported,
                               loader='MPTMSong' if supported else None, errors=tuple(errors),
                               warnings=tuple(warnings), metadata=metadata)


def _mptm_sequence_metadata(src: _module_io.Peek) -> dict[str, object]:
    """The selected sequence's order count, speed and tempo, from OpenMPT's block at the end of an MPTM file
    (the IT header holds at most 256 orders and a tempo of 255)."""
    ptr = struct.unpack('<I', src.at(src.size - 4, 4))[0]
    top, _ = _ssb.read(src.at(ptr, src.size - ptr))      # the block's offsets count from its start
    out: dict[str, object] = {}
    legacy = top.get(b'2')
    if legacy is not None and len(legacy) >= 2:
        out['order_count'] = min(struct.unpack_from('<H', legacy)[0], (len(legacy) - 2) // 2)
    raw = top.get(b'mptSeqC')
    if raw is None:
        return out
    block, _ = _ssb.read(raw)
    current = _ssb.uint(block.get(b'c'))
    entry = block.get(bytes([current])) if current < 256 else None   # sequence keys are one byte
    if entry is None:
        return out
    item, _ = _ssb.read(entry)
    orders = item.get(b'a')
    if b'l' in item:
        out['order_count'] = min(_ssb.uint(item.get(b'l')), len(orders) // 2 if orders is not None else 0)
    tempo, speed = _ssb.uint(item.get(b't')), _ssb.uint(item.get(b's'))
    if tempo > 0:                        # 1/10000 BPM
        out['initial_tempo'] = tempo // 10000 if tempo % 10000 == 0 else tempo / 10000
    if speed > 0:
        out['initial_speed'] = speed
    return out


def _probe_it(path: str, src: _module_io.Peek) -> ProbeResult:
    data = src.head
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}

    if len(data) < 0xC0 or not data.startswith(b'IMPM'):
        errors.append(f"IT header is truncated or missing 'IMPM' ({len(data)} bytes).")
        return ProbeResult(path, 'it', False, None, tuple(warnings), tuple(errors), metadata)

    order_count, instrument_count, sample_count, pattern_count, cwt, cmwt, flags, special = struct.unpack_from(
        '<8H', data, 0x20
    )
    metadata['songname'] = data[4:30].split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' ')
    metadata['created_with'] = cwt
    metadata['compatible_with'] = cmwt
    metadata['flags'] = flags
    metadata['special'] = special
    metadata['uses_instruments'] = bool(flags & 0x04)
    metadata['order_count'] = order_count
    metadata['instrument_count'] = instrument_count
    metadata['sample_count'] = sample_count
    metadata['pattern_count'] = pattern_count
    metadata['initial_speed'] = data[0x32]
    metadata['initial_tempo'] = data[0x33]

    table_offset = 0xC0 + order_count
    table_size = 4 * (instrument_count + sample_count + pattern_count)
    if src.size < table_offset + table_size:
        errors.append("Truncated IT offset tables.")
    else:
        from .itsong import _MAX_SAMPLE_LENGTH, _sample_frames
        from .song import _Padding
        sample_ptrs = struct.unpack(f'<{sample_count}I', src.at(table_offset + 4 * instrument_count, 4 * sample_count))
        compressed = 0
        padding = _Padding(src.size)     # the samples' data as ITSong._load_sample counts it (see _Padding)
        for smp_idx, ptr in enumerate(sample_ptrs, start=1):
            if ptr == 0:
                continue
            raw = src.at(ptr, 0x50).ljust(0x50, b'\x00') if ptr + 4 <= src.size else bytes(0x50)
            length = min(struct.unpack_from('<I', raw, 0x30)[0], _MAX_SAMPLE_LENGTH)
            data_ptr, smp_flags = struct.unpack_from('<I', raw, 0x48)[0], raw[0x12]
            if raw[:4] == b'IMPS' and smp_flags & 0x01 and length and raw[0x2E] != 0x40 and not errors:
                width = 2 if smp_flags & 0x02 else 1
                n_channels = 2 if smp_flags & 0x04 and cwt >= 0x214 else 1
                kept, end, _ = _sample_frames(src.at, src.size, data_ptr, length, width, n_channels,
                                              bool(smp_flags & 0x08), padding)
                try:
                    if smp_flags & 0x08:     # (compressed: the blocks read count even when none decode)
                        if min(end, src.size) > data_ptr:
                            padding.claim(data_ptr, end, max(n_channels * kept * width, min(end, src.size) - data_ptr))
                    elif kept:
                        padding.claim(data_ptr, end, n_channels * kept * width)
                except NotImplementedError as exc:
                    errors.append(str(exc))
            header = src.at(ptr, 0x30) if ptr + 80 <= src.size else b''
            if header[:4] != b'IMPS':
                warnings.append(f"Invalid IT sample header at sample {smp_idx}; it loads as empty.")
                continue
            smp_flags, cvt = header[0x12], header[0x2E]
            if not smp_flags & 0x01:
                continue
            if smp_flags & 0x08:
                compressed += 1
            elif not smp_flags & 0x02 and cvt == 0xFF:
                errors.append(f"ADPCM-compressed IT samples are unsupported (sample {smp_idx}).")
            elif smp_flags & 0x02 and cvt & 0x08:
                errors.append(f"PTM 8-to-16-bit IT samples are unsupported (sample {smp_idx}).")
        metadata['compressed_samples'] = compressed
        from .itsong import _pattern_spans
        from .song import _check_pattern_repeats
        pattern_ptrs = list(struct.unpack(f'<{pattern_count}I', src.at(table_offset + 4 * (instrument_count
                                                                                          + sample_count),
                                                                         4 * pattern_count)))
        try:
            _check_pattern_repeats(_pattern_spans(src.at, src.size, pattern_ptrs), src.size)
        except NotImplementedError as exc:
            errors.append(str(exc))

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='it',
        supported=supported,
        loader='ITSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _probe_stm(path: str, data: bytes) -> ProbeResult:
    problem = _header_problem('stm', data)
    if problem:
        return ProbeResult(path, 'stm', False, None, (), (f"Not a Scream Tracker 2 module: {problem}.",), {})
    metadata = {
        'tracker_name': data[20:28].decode('latin-1'),
        'version': f"{data[30]}.{data[31]:02d}",
        'n_patterns': data[33],
        'tempo_byte': data[32],
        'n_channels': 4,
    }
    return ProbeResult(path, 'stm', True, 'STMSong', (), (), metadata)


def _probe_stx(path: str, data: bytes) -> ProbeResult:
    problem = _header_problem('stx', data)
    if problem:
        return ProbeResult(path, 'stx', False, None, (), (f"Not an STX module: {problem}.",), {})
    n_patterns, n_samples, n_orders = struct.unpack_from('<3H', data, 48)
    metadata = {
        'tracker_name': data[20:28].decode('latin-1'),
        'n_patterns': n_patterns,
        'n_samples': n_samples,
        'n_orders': n_orders,
        'tempo_byte': data[43],
        'n_channels': 4,
    }
    return ProbeResult(path, 'stx', True, 'STXSong', (), (), metadata)


def _mod_probe_refuses(data: bytes) -> bool:
    """True if the file is not a plausible MOD despite its tag: too many implausible bytes in the 31 sample
    headers (volume above 64, finetune above 15, loop start past the sample), more than 40 (1 for Inconexia's
    ``M\\0\\0\\0`` / ``8\\0\\0\\0`` tags)."""
    score = 0
    for i in range(31):
        length, finetune, volume, loop_start = struct.unpack_from('>HBBH', data, 20 + 30 * i + 22)
        score += (volume > 64) + (finetune > 15) + (loop_start > length * 2)
    return score > (1 if data[1080:1084] in (b'M\x00\x00\x00', b'8\x00\x00\x00') else 40)


def _probe_669(path: str, data: bytes) -> ProbeResult:
    problem = _header_problem('669', data)
    if problem:
        return ProbeResult(path, '669', False, None, (), (f"Not a 669 module: {problem}.",), {})
    metadata: dict[str, object] = {
        'tracker': 'UNIS 669' if data[:2] == b'JN' else 'Composer 669',
        'n_samples': data[110],
        'n_patterns': data[111],
        'n_channels': 8,
    }
    return ProbeResult(path, '669', True, 'Composer669Song', (), (), metadata)


def _probe_digi(path: str, data: bytes) -> ProbeResult:
    from .digisong import digi_header_problem
    problem = digi_header_problem(data)
    if problem:
        return ProbeResult(path, 'digi', False, None, (), (f"Not a DigiBooster module: {problem}.",), {})
    metadata = {
        'version': data[20:24].decode('latin-1'),
        'n_channels': data[25],
        'n_patterns': data[46] + 1,
        'n_orders': data[47] + 1,
        'packed': bool(data[26]),
    }
    return ProbeResult(path, 'digi', True, 'DIGISong', (), (), metadata)


def _probe_okt(path: str, data: bytes) -> ProbeResult:
    from .oktsong import okt_channel_split, okt_header_problem
    problem = okt_header_problem(data)
    if problem:
        return ProbeResult(path, 'okt', False, None, (), (f"Not an Oktalyzer module: {problem}.",), {})
    split = okt_channel_split(data)
    assert split is not None              # okt_header_problem checked it
    metadata: dict[str, object] = {'n_channels': 4 + sum(1 for c in split if c), 'channel_split': list(split)}
    return ProbeResult(path, 'okt', True, 'OKTSong', (), (), metadata)


def _probe_sfx(path: str, data: bytes) -> ProbeResult:
    from .sfxsong import _HEADER_AT, _HEADER_SIZE, _SAMPLE_HEADER_SIZE, _variant, sfx_header_problem
    problem = sfx_header_problem(data)
    if problem:
        return ProbeResult(path, 'sfx', False, None, (), (f"Not a SoundFX module: {problem}.",), {})
    n_samples = _variant(data)
    assert n_samples is not None          # sfx_header_problem checked it
    orders_at = _HEADER_AT[n_samples] + _HEADER_SIZE + _SAMPLE_HEADER_SIZE * n_samples
    n_orders = data[orders_at]
    metadata: dict[str, object] = {
        'n_samples': n_samples,
        'n_channels': 4,
        'n_orders': n_orders,
        'n_patterns': max(data[orders_at + 2:orders_at + 2 + n_orders], default=-1) + 1,
    }
    return ProbeResult(path, 'sfx', True, 'SFXSong', (), (), metadata)


def _probe_ptm(path: str, data: bytes) -> ProbeResult:
    from .ptmsong import ptm_header_problem
    problem = ptm_header_problem(data)
    if problem:
        return ProbeResult(path, 'ptm', False, None, (), (f"Not a PTM module: {problem}.",), {})
    n_orders, n_samples, n_patterns, n_channels = struct.unpack_from('<4H', data, 32)
    metadata = {
        'songname': data[:28].split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' '),
        'n_samples': n_samples,
        'n_channels': n_channels,
        'n_orders': n_orders,
        'n_patterns': n_patterns,
    }
    return ProbeResult(path, 'ptm', True, 'PTMSong', (), (), metadata)


def _probe_far(path: str, data: bytes) -> ProbeResult:
    from .farsong import _HEADER_SIZE, far_header_problem
    problem = far_header_problem(data)
    if problem:
        return ProbeResult(path, 'far', False, None, (), (f"Not a FAR module: {problem}.",), {})
    at = _HEADER_SIZE + struct.unpack_from('<H', data, 96)[0]
    sizes = struct.unpack_from('<256H', data, at + 259)
    metadata = {
        'songname': data[4:44].split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' '),
        'n_channels': 16,
        'n_orders': data[at + 257],
        'n_patterns': sum(1 for size in sizes if size),
    }
    return ProbeResult(path, 'far', True, 'FARSong', (), (), metadata)


def _probe_stp(path: str, data: bytes) -> ProbeResult:
    from .stpsong import STPSong, stp_header_problem
    problem = stp_header_problem(data)
    if problem:
        return ProbeResult(path, 'stp', False, None, (), (f"Not a Soundtracker Pro II module: {problem}.",), {})
    metadata = {
        'version': struct.unpack_from('>H', data, 4)[0],
        'n_orders': data[6],
        'n_samples': struct.unpack_from('>H', data, 200)[0],
    }
    return ProbeResult(path, 'stp', True, STPSong.__name__, (), (), metadata)


def _probe_ult(path: str, data: bytes) -> ProbeResult:
    from .ultsong import ULTSong, _decode_title, _sample_header_size, ult_header_problem
    problem = ult_header_problem(data)
    if problem:
        return ProbeResult(path, 'ult', False, None, (), (f"Not an UltraTracker module: {problem}.",), {})
    version = data[14] - 0x30
    at = 48 + data[47] * 32
    n_samples = data[at]
    at += 1 + n_samples * _sample_header_size(version)
    orders = data[at:at + 256]
    metadata = {
        'version': version,
        'songname': _decode_title(data[15:47]),
        'n_channels': data[at + 256] + 1,
        'n_patterns': data[at + 257] + 1,
        'n_orders': sum(1 for order in orders.split(b'\xff', 1)[0] if order != 0xFE),
        'n_samples': n_samples,
    }
    return ProbeResult(path, 'ult', True, ULTSong.__name__, (), (), metadata)


def _probe_imf(path: str, data: bytes) -> ProbeResult:
    from .imfsong import IMFSong, _channel_count, imf_header_problem
    problem = imf_header_problem(data)
    if problem:
        return ProbeResult(path, 'imf', False, None, (), (f"Not an Imago Orpheus module: {problem}.",), {})
    n_orders, n_patterns, n_instruments = struct.unpack_from('<3H', data, 32)
    metadata = {
        'songname': data[:31].split(b'\x00', 1)[0].decode('latin-1'),
        'n_channels': _channel_count([data[64 + 16 * ch + 15] for ch in range(32)]),
        'n_patterns': n_patterns,
        'n_orders': sum(1 for order in data[576:576 + n_orders] if order != 0xFF),
        'n_instruments': n_instruments,
        'default_speed': data[48],
        'default_tempo': data[49],
    }
    return ProbeResult(path, 'imf', True, IMFSong.__name__, (), (), metadata)


def _dbm_sample_repeats(src: _module_io.Peek, places: dict[bytes, tuple[int, int]], n_instruments: int,
                        n_samples: int) -> str | None:
    """The error a DigiBooster Pro load raises for instruments naming one stored sample past the load's budget
    (see ``song._Padding``), from the INST records and the SMPL chunk's sample headers (as
    ``DBMSong._read_bank`` reads them); None if they do not."""
    from .dbmsong import _INST_SIZE
    from .song import _Padding, _frames_to_load
    if b'SMPL' not in places or b'INST' not in places:
        return None
    at, size = places[b'SMPL']
    padding = _Padding(size)
    decoded: list[int | None] = []       # the bytes each stored sample decodes to (None: no data)
    pos = 0
    for _ in range(n_samples):
        if pos + 8 > size:
            decoded.append(None)
            pos = size
            continue
        flags, length = struct.unpack('>2I', src.at(at + pos, 8))
        width = 0 if not flags & 7 else 4 if flags & 4 else 2 if flags & 2 else 1
        start, end = pos + 8, pos + 8 + length * width
        frames = _frames_to_load(length, size - start, width, padding) if width else 0
        decoded.append(frames * (1 if width == 1 else 2) if width else None)
        pos = size if width and end > size else end
    inst_at, inst_size = places[b'INST']
    records = src.at(inst_at, min(inst_size, n_instruments * _INST_SIZE))
    for idx in range(len(records) // _INST_SIZE):
        ref = struct.unpack_from('>H', records, idx * _INST_SIZE + 30)[0]
        held = decoded[ref - 1] if 1 <= ref <= len(decoded) else None
        if held is not None:
            try:
                padding.claim_stored(ref, held)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _probe_dbm(path: str, src: _module_io.Peek) -> ProbeResult:
    from . import dbmsong
    from .dbmsong import DBMSong, dbm_header_problem
    problem = dbm_header_problem(src.head)
    if problem and not src.complete and not _dbm_info_in(src.head):
        problem = dbm_header_problem(src.whole())
    if problem:
        return ProbeResult(path, 'dbm', False, None, (), (f"Not a DigiBooster Pro module: {problem}.",), {})
    # The first NAME, INFO and SONG chunks (the chunks as dbmsong._read_chunks reads them; the others are skipped).
    chunks: dict[bytes, bytes] = {}
    places: dict[bytes, tuple[int, int]] = {}    # the first INST and SMPL chunks: where, and how long (as cut)
    pos, count = 8, 0
    while pos + 8 <= src.size:
        count += 1
        if count > dbmsong.MAX_CHUNKS:       # (as dbm_header_problem finds on the whole file)
            return ProbeResult(path, 'dbm', False, None, (), (f"Not a DigiBooster Pro module: more than "
                                                              f"{dbmsong.MAX_CHUNKS} chunks.",), {})
        header = src.at(pos, 8)
        tag, length = header[:4], struct.unpack_from('>I', header, 4)[0]
        if tag in (b'NAME', b'INFO', b'SONG') and tag not in chunks:
            chunks[tag] = src.at(pos + 8, length)
        if tag in (b'INST', b'SMPL') and tag not in places:
            places[tag] = (pos + 8, max(0, min(length, src.size - pos - 8)))
        pos += 8 + length
    n_instruments, n_samples, n_songs, n_patterns, n_channels = struct.unpack_from('>5H', chunks[b'INFO'])
    problem = _dbm_sample_repeats(src, places, n_instruments, n_samples)
    if problem:
        return ProbeResult(path, 'dbm', False, None, (), (problem,), {})
    song = chunks.get(b'SONG', b'')
    n_orders = 0
    if n_songs and len(song) >= 46:   # no songs: the file plays nothing, whatever the SONG chunk holds
        count = struct.unpack_from('>H', song, 44)[0]
        orders = struct.unpack_from(f'>{count}H', song, 46) if 46 + 2 * count <= len(song) else ()
        orders = orders[:orders.index(0xFFFF)] if 0xFFFF in orders else orders
        n_orders = sum(1 for order in orders if order != 0xFFFE)
    metadata = {
        'version': f"{src.head[4]:x}.{src.head[5]:02x}",
        'songname': chunks.get(b'NAME', b'').split(b'\x00', 1)[0].decode('latin-1'),
        'n_channels': max(1, n_channels),
        'n_patterns': n_patterns,
        'n_orders': n_orders,
        'n_instruments': n_instruments,
        'n_samples': n_samples,
        'n_subsongs': max(1, n_songs),
    }
    return ProbeResult(path, 'dbm', True, DBMSong.__name__, (), (), metadata)


def _probe_mdl(path: str, data: bytes, song: MDLSong | None = None) -> ProbeResult:
    """Probe a Digitrakker module by loading it: into ``song`` if given (see :func:`_probe_data`)."""
    from .mdlsong import MDLSong, mdl_header_problem
    problem = mdl_header_problem(data)
    if problem:
        return ProbeResult(path, 'mdl', False, None, (), (f"Not a Digitrakker module: {problem}.",), {})
    song = MDLSong() if song is None else song
    try:
        song._load_data(data)
    except (IndexError, struct.error, KeyError) as exc:
        return ProbeResult(path, 'mdl', False, None, (), (f"Damaged Digitrakker module: {exc!r}.",), {})
    except NotImplementedError as exc:     # (samples reading the same data again past the load's budget)
        return ProbeResult(path, 'mdl', False, None, (), (str(exc),), {})
    metadata = {
        'version': f"{data[4] >> 4}.{data[4] & 0x0F}",
        'songname': song.songname,
        'artist': song.artist,
        'n_channels': song.n_channels,
        'n_orders': len(song.pattern_seq),
        'n_patterns': len(song.patterns),
        'n_instruments': len(song.instruments),   # version 0 files: one per sample, as they load
        'n_samples': len(song._bank),
    }
    return ProbeResult(path, 'mdl', True, MDLSong.__name__, tuple(song.load_warnings), (), metadata)


def _probe_ams(path: str, data: bytes, song: AMSSong | None = None) -> ProbeResult:
    """Probe an AMS module by loading it: into ``song`` if given (see :func:`_probe_data`)."""
    from .amssong import AMSSong, ams_header_problem
    problem = ams_header_problem(data)
    if problem:
        return ProbeResult(path, 'ams', False, None, (), (f"Not an AMS module: {problem}.",), {})
    song = AMSSong() if song is None else song
    try:
        song._load_data(data)
    except (IndexError, struct.error, KeyError, ValueError) as exc:
        return ProbeResult(path, 'ams', False, None, (), (f"Damaged AMS module: {exc!r}.",), {})
    except NotImplementedError as exc:     # (samples reading the same data again past the load's budget)
        return ProbeResult(path, 'ams', False, None, (), (str(exc),), {})
    metadata = {
        'version': f"{song.version >> 8}.{song.version & 0xFF:02d}",
        'tracker': song._tracker_text(),
        'songname': song.songname,
        'artist': song.artist,
        'n_channels': song.n_channels,
        'n_orders': len(song.pattern_seq),
        'n_patterns': len(song.patterns),
        'n_instruments': len(song.instruments),   # Extreme's Tracker files: one per sample, as they load
        'n_samples': sum(len(inst.samples) for inst in song.instruments),
    }
    return ProbeResult(path, 'ams', True, AMSSong.__name__, tuple(song.load_warnings), (), metadata)


def _probe_med(path: str, src: _module_io.Peek) -> ProbeResult:
    """Probe an OctaMED module: its header, song structure, block headers and song name."""
    from .medsong import (MEDSong, tempo_to_bpm, _block_memory, _LOAD_CUT_ENTRIES, _LOAD_FACTOR,
                          _LOAD_STORED_SLACK, _PSEQ_HEAD, _entries_empty, _entries_held, _load_too_large,
                          _instruments_problem, _grids_too_large, _grids_too_large_text,
                          _patterns_loaded)
    from . import _mmdc
    from ._song_util import _Padding
    head = src.head
    problem = _med_header_problem(head, src.size)
    if problem:
        return ProbeResult(path, 'med', False, None, (), (f"Not an OctaMED module: {problem}.",), {})
    variant = head[:4].decode('latin-1')
    metadata: dict[str, object] = {'version': variant}
    song_at, blocks_at, exp_at = (struct.unpack_from('>I', head, at)[0] for at in (8, 16, 32))
    song = src.at(song_at, 788)
    n_blocks, n_orders = struct.unpack_from('>HH', song, 504)
    n_slots = song[787]
    n_sections = n_orders
    orders = list(song[508:508 + n_orders])     # MMD0/MMD1 (MMD2/MMD3: the play sequences', below)
    modern = variant in ('MMD2', 'MMD3')
    if n_slots > 63 or n_blocks > 0x7FFF or (not modern and n_orders > 256):
        return ProbeResult(path, 'med', False, None, (), (
            f"Damaged OctaMED module: {n_slots} instruments, {n_blocks} blocks, {n_orders} orders.",), metadata)
    if modern:
        # MMD2/MMD3: the song length counts sections; the orders are the first play sequence's (as loaded).
        table, n_seqs = struct.unpack_from('>I', song, 508)[0], struct.unpack_from('>H', song, 522)[0]
        first = struct.unpack('>I', src.at(table, 4).ljust(4, b'\x00'))[0] if table >= 52 and n_seqs else 0
        n_orders = 0
        if first >= 52:
            raw = src.at(first, 42)
            if len(raw) == 42:
                length = struct.unpack_from('>H', raw, 40)[0]
                entries = src.at(first + 42, 2 * length)
                # (entries from 0x8000 are skipped; load drops those naming blocks past the file's and 255)
                n_orders = sum(1 for (order,) in struct.iter_unpack('>H', entries[:len(entries) // 2 * 2])
                               if order < max(n_blocks, 256))
        metadata['n_subsongs'] = max(1, n_seqs)
    if modern and not (table and n_seqs):
        orders = []
    ptrs = src.at(blocks_at, 4 * n_blocks) if blocks_at and n_blocks else b''
    old_style = variant in ('MMD0', 'MMDC')      # MMDC: an MMD0 module with packed blocks (headers as stored)
    head_size = 2 if old_style else 8
    tracks = []
    too_large = ProbeResult(path, 'med', False, None, (), (_load_too_large(src.size),), metadata)
    # The blocks and play sequences that load nothing from the file (see MEDSong._claim_entries and _claim_empty):
    # those listed past the pointers the file holds, those whose pointer names nothing in the file, and (counted
    # below) blocks whose header holds no playable size.
    held_blocks = _entries_held(blocks_at, n_blocks, src.size)
    block_ptrs = struct.unpack(f'>{n_blocks}I', ptrs.ljust(4 * n_blocks, b'\x00'))
    listed_cut = n_blocks - held_blocks + _entries_empty(block_ptrs[:held_blocks], src.size, head_size)
    seq_ptrs: tuple[int, ...] = ()
    if modern:
        listed_cut += n_seqs - _entries_held(table, n_seqs, src.size)
        if table and n_seqs:
            held_ptrs = src.at(table, 4 * _entries_held(table, n_seqs, src.size))
            seq_ptrs = struct.unpack(f'>{len(held_ptrs) // 4}I', held_ptrs)
            listed_cut += _entries_empty(seq_ptrs, src.size, _PSEQ_HEAD)
    if listed_cut > _LOAD_CUT_ENTRIES:
        return too_large
    # The bytes the blocks claim (see MEDSong._claim): the pointers the file holds, zeros for those its end cuts off;
    # MMD2/MMD3: the play sequences' pointers too.
    stored, cut = len(ptrs), 4 * n_blocks - len(ptrs) if blocks_at else 0
    if modern and table and n_seqs:
        held = max(0, min(4 * n_seqs, src.size - table))
        stored, cut = stored + held, cut + 4 * n_seqs - held
        claimed, orders = _med_sequence_claims(src, seq_ptrs, _LOAD_FACTOR * src.size + _LOAD_STORED_SLACK - stored)
        stored += claimed
        if _med_past_budget(stored, cut, src.size):
            return too_large
    if modern:
        # (the sections, and the tracks' volumes and panning: see MEDSong._load_play_sequences)
        sections_at, vols_at, n_tracks, pans_at = (struct.unpack_from('>IIHxxI', song, 512))
        for at, length in ((sections_at, 2 * n_sections), (vols_at, n_tracks), (pans_at, n_tracks)):
            if at and length:
                stored += max(0, min(length, src.size - at))
    infos: dict[tuple[int, int, int], tuple[int, int]] = {}   # (info, rows, tracks) -> what its block info claims
    unpacked = 0                           # MMDC: what the blocks unpack to (see _mmdc.check_size)
    packed: dict[int, tuple[int, int] | None] = {}   # MMDC: the bytes each block takes, packed, and those stored
                                                     # as they are (by offset)
    repeats = _Padding(src.size)           # the stored bytes the blocks read (see MEDSong._claim_repeat)
    blocks: list[tuple[int, int]] = []     # each block's tracks and rows (see MEDSong._claim_grids)
    earning: list[tuple[int, int | None]] = []   # the bytes each stores that no block before it does, and the
                                                 # cells that may not be empty (likewise)
    for idx, at in enumerate(block_ptrs):    # (as MEDSong._load_blocks loads them)
        if variant == 'MMDC' and at:
            sizes = src.at(at, 2)
            unpacked += sizes[0] * (sizes[1] + 1) * 3 if len(sizes) == 2 else 0
        block = src.at(at, head_size) if at >= 52 else b''
        if len(block) != head_size:
            continue
        n, lines = (block[0], block[1]) if old_style else struct.unpack_from('>HH', block)
        if not (1 <= n <= 64 and lines < 4096):
            listed_cut += 1                    # (loads as an empty block: see MEDSong._load_blocks)
            if listed_cut > _LOAD_CUT_ENTRIES:
                return too_large
            continue
        tracks.append(n)
        blocks.append((n, lines + 1))
        memory = _block_memory(n, lines + 1)    # (a block read again: see MEDSong._claim_repeat)
        if variant == 'MMDC':
            # Packed: what the block's packed bytes take (see MEDSong._unpack_block).
            if at not in packed:
                size = n * (lines + 1) * 3
                counts = _mmdc.packed_counts(src.at(at + 2, 2 * size), size)
                packed[at] = None if counts is None else (2 + counts[0], counts[1])
            kept = packed[at]
            if kept is None:
                return ProbeResult(path, 'med', False, None, (), (
                    f"Damaged MMDC module: block {idx}'s packed data is cut short by the end of the file.",),
                    metadata)
            stored += kept[0]
            repeated = repeats.claim(at, at + kept[0], 0)
            stored += _block_memory(n, lines + 1, kept[1]) if repeated else 0
            earning.append((0 if repeated else kept[0], kept[1]))
            continue
        size = head_size + n * (lines + 1) * (3 if variant == 'MMD0' else 4)
        held = max(0, min(size, src.size - at))
        stored, cut = stored + held, cut + size - held
        repeated = repeats.claim(at, at + size, 0)
        stored += memory if repeated else 0
        earning.append((0 if repeated else held, None))
        info = 0 if old_style else struct.unpack_from('>I', block, 4)[0]
        if info:
            # MMD1-MMD3: the block info, its highlight mask, name, command pages and command data.
            key = (info, lines + 1, n)
            if key not in infos:
                infos[key] = _med_block_info_claims(src, info, lines + 1, n)
            stored, cut = stored + infos[key][0], cut + infos[key][1]
        if _med_past_budget(stored, cut, src.size):
            return too_large
    if _grids_too_large(src.size, blocks, _patterns_loaded(n_blocks, orders), lambda: earning):
        return ProbeResult(path, 'med', False, None, (), (_grids_too_large_text(src.size),), metadata)
    if exp_at:
        # The MMDInfo chain (see MEDSong._load_exp): each entry's 12-byte header and data, cut at the end of
        # the file.
        at, seen = struct.unpack('>I', src.at(exp_at + 56, 4).ljust(4, b'\x00'))[0], set[int]()
        while at >= 52 and at + 12 <= src.size and at not in seen and len(seen) < 64:
            seen.add(at)
            entry = src.at(at, 12)
            stored += min(12 + struct.unpack_from('>I', entry, 8)[0], src.size - at)
            at = struct.unpack_from('>I', entry)[0]
    smplarr = struct.unpack_from('>I', head, 24)[0]
    if smplarr and n_slots:
        # The instruments' pointers, zeros for those the end of the file cuts off (see MEDSong._read_pointers).
        cut += 4 * n_slots - max(0, min(4 * n_slots, src.size - smplarr))
    if _med_past_budget(stored, cut, src.size):
        return too_large
    problem = _instruments_problem(src.at, src.size, struct.unpack_from('>I', head, 24)[0], n_slots)
    if problem:
        return ProbeResult(path, 'med', False, None, (), (problem,), metadata)
    if unpacked > _mmdc.MAX_RATIO * src.size:
        return ProbeResult(path, 'med', False, None, (), (
            f"Damaged MMDC module: its blocks unpack to {unpacked} bytes, more than {_mmdc.MAX_RATIO} times the "
            "file's size.",), metadata)
    songname = ''
    warnings: list[str] = []
    if exp_at:
        exp = src.at(exp_at, 80).ljust(80, b'\x00')
        name_at, name_len = struct.unpack_from('>II', exp, 44)
        if name_at >= 52 and name_len:
            name = b''
            while len(name) < name_len and b'\x00' not in name:    # (read in steps: lengths can be damaged)
                part = src.at(name_at + len(name), min(name_len - len(name), 0x10000))
                if not part:
                    break
                name += part
            songname = name.split(b'\x00', 1)[0].decode('latin-1')
        if head[51] or struct.unpack_from('>I', exp)[0]:
            warnings.append(f"The file holds {max(head[51], 1)} more song(s); the first one is loaded.")
    metadata.update(songname=songname, n_channels=max(tracks or [4]),
                    n_orders=n_orders, n_patterns=n_blocks, n_instruments=n_slots,
                    default_speed=min(32, max(1, song[769])),
                    default_tempo=tempo_to_bpm(struct.unpack_from('>H', song, 764)[0], song[767], song[768]) or 125.0)
    return ProbeResult(path, 'med', True, MEDSong.__name__, tuple(warnings), (), metadata)


def _med_past_budget(stored: int, cut: int, size: int) -> bool:
    """Whether the bytes a MED load claims are past its budget (see ``MEDSong._claim``)."""
    from .medsong import _LOAD_CUT_SLACK, _LOAD_FACTOR, _LOAD_STORED_SLACK
    return stored > _LOAD_FACTOR * size + _LOAD_STORED_SLACK or cut > _LOAD_FACTOR * size + _LOAD_CUT_SLACK


def _med_pointer_ok(at: int, size: int, length: int = 1) -> bool:
    return 52 <= at and at + length <= size       # (see MEDSong._pointer_ok)


def _med_block_info_claims(src: _module_io.Peek, info: int, rows: int, tracks: int) -> tuple[int, int]:
    """The bytes loading a block's info claims (read from the file, and zeros for what its end cuts off): the
    info, its highlight mask and name, its command page table and pages, and its command data table and data
    (see ``MEDSong._load_block_info``)."""
    size = src.size
    if not _med_pointer_ok(info, size, 36):
        return 0, 0
    stored, cut = 36, 0
    mask, name, name_len, table, ext_table = struct.unpack_from('>IIIII', src.at(info, 20))
    if mask and _med_pointer_ok(mask, size):
        stored += min((rows + 31) // 32 * 4, size - mask)
    if name and name_len and _med_pointer_ok(name, size):
        stored += min(name_len, size - name)
    cells = rows * tracks
    n_pages = 0
    for at, length, first in ((table, 2 * cells, True), (ext_table, cells, False)):
        if not (at and _med_pointer_ok(at, size, 4)):
            continue
        count = min(struct.unpack('>H', src.at(at, 2))[0], 256) if first else 1 + n_pages
        n_pages = count if first else n_pages
        start = at + 4 if first else at        # (the page table: a 4-byte head, then its pointers)
        kept = max(0, min(4 * count, size - start))
        stored, cut = stored + kept + (start - at), cut + 4 * count - kept
        raw = src.at(start, kept).ljust(4 * count, b'\x00')
        for ptr in struct.unpack(f'>{count}I', raw):
            if ptr and _med_pointer_ok(ptr, size):
                held = min(length, size - ptr)
                stored, cut = stored + held, cut + length - held
    return stored, cut


class _BlockReader:
    """A module's bytes read in blocks of 4 KiB, each read once when first needed: structures that overlap or
    repeat (play sequences 4 bytes apart, command tables they share) read no byte of the file twice."""

    _BLOCK = 1 << 12

    def __init__(self, src: _module_io.Peek) -> None:
        self.src = src
        self.size = src.size
        self._blocks: dict[int, bytes] = {}

    def at(self, offset: int, length: int) -> bytes:
        """The ``length`` bytes at ``offset`` (fewer past the end of the module)."""
        end = min(offset + length, self.size)
        if offset >= end:
            return b''
        first, last = offset // self._BLOCK, (end - 1) // self._BLOCK
        parts = []
        for k in range(first, last + 1):
            block = self._blocks.get(k)
            if block is None:
                block = self._blocks[k] = self.src.at(k * self._BLOCK, self._BLOCK)
            parts.append(block)
        joined = parts[0] if len(parts) == 1 else b''.join(parts)
        return joined[offset - first * self._BLOCK:end - first * self._BLOCK]


def _med_sequence_claims(src: _module_io.Peek, pointers: tuple[int, ...], limit: int) -> tuple[int, list[int]]:
    """The bytes loading MMD2/MMD3 play sequences claims: each one's head and orders, and its command table,
    and the memory of those whose bytes overlap another's (see ``MEDSong._load_play_sequences`` and
    ``medsong._LOAD_SEQUENCE``); counted until past ``limit``. And the highest block the sequences counted name
    (entries from 0x8000 left out), as a list (empty if none)."""
    from .medsong import _LOAD_COMMAND, _LOAD_ORDER, _LOAD_SEQUENCE, _PSEQ_HEAD, _SEQ_SKIP
    from ._song_util import _Padding
    size = src.size
    reader = _BlockReader(src)
    heads: dict[int, tuple[int, int]] = {}            # (by offset: each one's bytes, and its command table's offset)
    top: list[int] = []
    spans: dict[int, tuple[int, int]] = {}            # the command tables' bytes and commands (by offset)
    seqs, tables = _Padding(size), _Padding(size)     # the stored bytes read so far (see MEDSong._claim_repeat)
    total = 0
    for at in pointers:
        if not _med_pointer_ok(at, size, _PSEQ_HEAD):
            continue
        if at not in heads:
            head = reader.at(at, _PSEQ_HEAD)
            commands_at, length = struct.unpack_from('>I', head, 32)[0], struct.unpack_from('>H', head, 40)[0]
            heads[at] = min(_PSEQ_HEAD + 2 * length, size - at), commands_at
            entries = reader.at(at + _PSEQ_HEAD, (heads[at][0] - _PSEQ_HEAD) // 2 * 2)
            named = [order for (order,) in struct.iter_unpack('>H', entries) if order < _SEQ_SKIP]
            top = [max(top + named)] if top or named else top
        held, commands_at = heads[at]
        total += held
        total += _LOAD_SEQUENCE + _LOAD_ORDER * ((held - _PSEQ_HEAD) // 2) if seqs.claim(at, at + held, 0) else 0
        if commands_at and _med_pointer_ok(commands_at, size, 4):
            if commands_at not in spans:
                spans[commands_at] = _med_command_span(reader, commands_at)
            span, count = spans[commands_at]
            total += span + (_LOAD_COMMAND * count if tables.claim(commands_at, commands_at + span, 0) else 0)
        if total > limit:
            break
    return total, top


def _med_command_span(reader: _BlockReader, at: int) -> tuple[int, int]:
    """The bytes a play sequence's command table at ``at`` takes, up to its end mark, cut at the end of the
    file, and how many commands it holds (see ``MEDSong._load_sequence_commands``)."""
    size, pos, count = reader.size, at, 0
    while pos + 4 <= size and count < 0x10000:
        head = reader.at(pos, 4)
        offset, length = struct.unpack_from('>H', head)[0], head[3]
        pos += 4
        if offset == 0xFFFF:
            break
        count += 1
        pos += length
    return min(pos, size) - at, count


def _probe_mtm(path: str, data: bytes) -> ProbeResult:
    from .mtmsong import mtm_header_problem
    problem = mtm_header_problem(data)
    if problem:
        return ProbeResult(path, 'mtm', False, None, (), (f"Not a supported MTM module: {problem}.",), {})
    metadata = {
        'version': f"{data[3] >> 4}.{data[3] & 0x0F}",
        'n_channels': data[33],
        'n_patterns': data[27] + 1,
        'n_orders': data[28] + 1,
    }
    return ProbeResult(path, 'mtm', True, 'MTMSong', (), (), metadata)


def probe_file(path: FileSource, *, filename: str | None = "", decompress: bool = True,
               max_uncompressed_size: int = 64 * 1024 * 1024) -> ProbeResult:
    """Probe module format, support, and lightweight metadata without full song loading.

    Only headers are read: the start of the file and, for some formats, the headers it points
    to. Digitrakker (MDL) and AMS files are read whole (probing them loads them).

    :param path: A path, or a readable binary file object (read from its current
        position; a seekable one is put back where it was). A file object that cannot
        seek (a pipe, a ``zipfile`` member of an archive that cannot) is read as far as
        the probe needs, and left there; a reader of one's own whose ``read()`` takes
        no size is read to its end.
    :param filename: For a file object, the file name to go by (default: the
        object's ``name``, if it has one), for modules recognized by their
        extension only; it is also the result's ``path``. Ignored for paths.
    :param decompress: True (the default) to probe the module inside a gzip,
        bzip2, xz or single-module zip container (see :func:`~nodmod.load_song`);
        the result's ``container`` names it. False to probe the bytes as they are.
        A container that cannot be read (damaged, or cut short where the probe
        reads), or a zip archive that does not hold one module (a ``.docx``, a
        ``.jar``...), gives an unsupported result: its ``errors`` say why, and
        its ``container`` names the container.
    :param max_uncompressed_size: The most bytes a container may decompress to
        (default 64 MiB); past it, ``ValueError``. Only as much is decompressed as
        the probe reads, so a container whose module is larger than this, or
        whose checksum is wrong past what the probe reads, can probe as
        supported and still fail to load.
    :return: A :class:`ProbeResult`. Its ``path`` is the path as given
        (``os.fspath``), or for a file object the name above ('' if none).
    :raises OSError: A file object that seeks to its end and then cannot seek back to where it
        was (the bytes between are lost to it; one that cannot go back to the module's start at
        all is read in order instead).
    """
    limit = _containers.check_limit(max_uncompressed_size)
    source: FileSource
    resolved: str | bytes
    if _module_io.is_reader(path):
        source, resolved = path, _module_io.stream_name(path, filename)
    else:
        source = resolved = os.fspath(path)
    try:
        with _module_io.Peek(source, _HEAD_SIZE) as src, \
                _containers.unwrap(src, os.fsdecode(resolved), limit, decompress) as inner:
            return inner.tag(_probe(resolved, inner.src, inner.name))
    except _containers.ContainerError as exc:
        return _container_problem(resolved, exc)


def probe_bytes(data: bytes | bytearray | memoryview, *, filename: str | None = "", decompress: bool = True,
                max_uncompressed_size: int = 64 * 1024 * 1024, max_input_bytes: int | None = None,
                max_decompressed_bytes: int | None = None) -> ProbeResult:
    """:func:`probe_file` for a module held in memory (``filename``, ``decompress`` and
    ``max_uncompressed_size`` as there). Optional positive limits cap the input
    buffer size and the number of bytes decompressed during probing."""
    limit = _containers.byte_limits(data, max_input_bytes, max_decompressed_bytes, max_uncompressed_size)
    name = _module_io.name_hint(filename)
    src = _module_io.Peek.of(_module_io.as_payload(data))
    try:
        with _containers.unwrap(src, name, limit, decompress) as inner:
            return inner.tag(_probe(name, inner.src, inner.name))
    except _containers.ContainerError as exc:
        return _container_problem(name, exc)


def _container_problem(resolved, exc: _containers.ContainerError) -> ProbeResult:
    """The result of probing a container that cannot be read, or a zip archive not holding one module."""
    return ProbeResult(resolved, None, False, None, (), (str(exc),), {}, container=exc.container)


def _probe_data(resolved, data: bytes, name: str | None = None, *, song: Song | None = None) -> ProbeResult:
    """probe_file for the bytes of a whole module (load_song reads the file once).

    ``resolved`` is the result's ``path``; ``name`` the file name detection goes by (default: ``resolved``).
    The Digitrakker and AMS probes load the module: into ``song`` when it is given (an empty
    MDLSong or AMSSong), so that :func:`~nodmod.load_song` does not parse the file twice (#199).
    """
    return _probe(resolved, _module_io.Peek.of(data), name, song)


def _probe(resolved, src: _module_io.Peek, name: str | None = None, song: Song | None = None) -> ProbeResult:
    detected = _detect(resolved if name is None else name, src)
    head_probe = _HEAD_PROBES.get(detected)
    if head_probe is not None:
        result = head_probe(resolved, src.head)
        if not result.supported and not src.complete:    # a header check may need more than the head
            result = head_probe(resolved, src.whole())
        repeats = _SAMPLE_REPEATS.get(detected)
        problem = repeats(src) if repeats is not None and result.supported else None
        if problem:
            result = dataclasses.replace(result, supported=False, loader=None, errors=(problem,))
        return result
    if detected in _SEEKING_PROBES:
        return _SEEKING_PROBES[detected](resolved, src)
    if detected in _WHOLE_PROBES:
        if song is not None and type(song).__name__ != _formats.BY_NAME[str(detected)].song_class:
            song = None                                  # (a song of another format is not loaded into)
        return _WHOLE_PROBES[detected](resolved, src.whole(), song)
    return ProbeResult(
        path=resolved,
        detected_format=None,
        supported=False,
        loader=None,
        warnings=(),
        errors=("Unrecognized tracker module format.",),
        metadata={},
    )


# Probes given the head of the module (``data``): what they read lies in the header their format's
# header check reads, which fails on the head when it runs past it (they then get the whole file).
_HEAD_PROBES: dict[str | None, Callable[[str, bytes], ProbeResult]] = {
    spec.name: globals()[spec.probe] for spec in _formats.FORMATS if spec.probe_kind == 'head'}
# Probes that read the headers they need where the module's tables point.
_SEEKING_PROBES: dict[str | None, Callable[[str, _module_io.Peek], ProbeResult]] = {
    spec.name: globals()[spec.probe] for spec in _formats.FORMATS if spec.probe_kind == 'seeking'}
# Probes given the whole module, which they load (into ``song`` when one is given).
_WHOLE_PROBES: dict[str | None, Callable[[str, bytes, Song | None], ProbeResult]] = {
    spec.name: globals()[spec.probe] for spec in _formats.FORMATS if spec.probe_kind == 'whole'}
# Head probes of formats whose sample headers point at their data: a load refuses samples reading the same
# data again past its budget (see song._Padding), checked here once the header is.
_SAMPLE_REPEATS: dict[str | None, Callable[[_module_io.Peek], str | None]] = {
    'stm': _stm_sample_repeats, 'stx': _stx_sample_repeats, 'ptm': _ptm_sample_repeats,
    'mod': _stk_pattern_problem,     # (not sample repeats: a Soundtracker module's length, checked as it loads)
}
