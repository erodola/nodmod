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

from . import _containers, _formats, _module_io, _probe_head, _probe_seeking, _probe_whole
from . import soundtracker as _stk
from ._dsym_probe import MAGIC as _DSYM_SIGNATURE
from ._probe_med import _med_header_problem
from ._probe_samples import _ptm_sample_repeats, _stk_pattern_problem, _stm_sample_repeats, _stx_sample_repeats
from .types import FileSource

if TYPE_CHECKING:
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

    path: str | bytes
    """The probed path as given (including a bytes path), or the name of a stream or buffer ('' if none)."""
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


class _AmbiguousFormat(ValueError):
    """Two independent module headers fit. A filename cannot settle which to edit."""


def _title_format(c: _Clues) -> str | None:
    """A competing header whose title at offset zero could contain a signature."""
    data = c.data
    if (c.s3m_signature and len(data) >= 96 and data[29] == 0x10
            and data[42:44] in (b'\x01\x00', b'\x02\x00')):
        return 's3m'
    if c.imf_signature and _sized_header_passes('imf', c.src):
        return 'imf'
    if c.ptm_signature and _header_problem('ptm', data) is None:
        return 'ptm'
    if c.stx_signature and _sized_header_passes('stx', c.src):
        return 'stx'
    if data[29:30] == b'\x02' and _header_problem('stm', data) is None:
        return 'stm'
    # A tag alone can be part of an IT/XM sample. Check the orders and sample
    # headers, too. Untagged Soundtracker has its own stricter plausibility test.
    if _mod_tag_rule(c) and data[950] and not _mod_probe_refuses(data, strict=_prefix_header(c) is not None):
        return 'mod'
    # Sparse pattern data may pass the untagged 15-sample heuristic. It is
    # weaker evidence than two consecutive, correctly positioned DTM chunks.
    if data.startswith(b'D.T.') and _prefix_header(c) == 'DTM':
        end = 8 + int.from_bytes(data[4:8], 'big')
        if data[end:end + 4] in (b'S.Q.', b'VERS', b'PATT', b'SV19', b'INST', b'PATN', b'TRKN', b'TEXT'):
            return None
    if _stk.looks_like_soundtracker(data):
        return 'mod'
    return None


def _prefix_header(c: _Clues) -> str | None:
    """Evidence beyond the prefix, needed only when a second header fits."""
    # Use only the shared detection window. Larger lengths can appear to
    # fit an unknown-size stream even when they exceed the actual file.
    data, size = c.data, min(len(c.data), _HEAD_SIZE)
    if data.startswith(b'Extended Module: '):
        from ._xm_validation import xm_header_problem
        return 'XM' if xm_header_problem(data, size) is None else None
    if data.startswith((b'AMF', b'ASYLUM Music Format V1.0')):
        from ._amf_probe import read_header
        try:
            read_header(data, None)
        except ValueError:
            return None
        return 'AMF'
    if data.startswith(b'D.T.'):
        length = int.from_bytes(data[4:8], 'big')
        return 'DTM' if 10 <= length <= size - 8 and data[8:10] == b'\0\0' else None
    if data.startswith(_DSYM_SIGNATURE):
        return 'DSym' if size >= 80 and data[8] <= 1 and 1 <= data[9] <= 8 else None
    if data.startswith(b'GTK'):
        return 'GTK' if size >= 206 and 1 <= data[3] <= 4 and 1 <= int.from_bytes(data[200:202], 'big') <= 32 else None
    if data.startswith(b'GT2'):
        return 'GT2' if size >= 228 and 1 <= data[3] <= 9 and 228 <= int.from_bytes(data[4:8], 'big') <= size else None
    if data.startswith(b'PSM\xfe'):
        return 'PSM' if size >= 146 and data[63] == 26 and data[65] in (1, 16) and data[66] == 0 else None
    if data.startswith(b'PSM '):
        return 'PSM' if data[8:12] == b'FILE' and data[12:16] in (b'TITL', b'SDFT', b'PBOD', b'SONG') else None
    if data.startswith(b'RIFF'):
        return 'DSM' if data[8:16] == b'DSMFSONG' and size >= 212 else None
    if data.startswith(b'GDM\xfe'):
        return 'GDM' if size >= 157 and data[71:77] == b'GMFS\x01\x00' else None
    if len(data) >= 0xC0:
        # The permissive IT loader can turn a title and all-zero sample names
        # into an empty song. The compatibility version alone overlaps a MOD
        # sample length. Check for version fields and a plausible table layout.
        orders, instruments, samples, patterns, created, compatible = struct.unpack_from('<6H', data, 32)
        if (created >= 0x100 and 0x100 <= compatible < 0x1000
                and 0xC0 + orders + 4 * (instruments + samples + patterns) <= size):
            return 'IT'
    return None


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
    ('signature', 'dsm', lambda c: c.data.startswith(b'RIFF') and c.data[8:12] == b'DSMF'),
    ('signature', 'gdm', lambda c: c.data.startswith(b'GDM\xfe') and c.data[71:75] == b'GMFS'),
    ('signature', 'amf', lambda c: c.data.startswith(b'ASYLUM Music Format V1.0') or
     c.data.startswith(b'AMF') and len(c.data) >= 41 and c.data[3] in (1, 8, 9, 10, 11, 12, 13, 14)),
    ('signature', 'psm', lambda c: c.data.startswith(b'PSM\xfe') or
     c.data.startswith(b'PSM ') and c.data[8:12] == b'FILE'),
    ('signature', 'dtm', lambda c: c.data.startswith(b'D.T.')),
    ('signature', 'dsym', lambda c: c.data.startswith(_DSYM_SIGNATURE)),
    ('signature', 'gtk', lambda c: c.data.startswith(b'GTK') and len(c.data) >= 4 and 1 <= c.data[3] <= 4),
    ('signature', 'gt2', lambda c: c.data.startswith(b'GT2') and len(c.data) >= 4 and 1 <= c.data[3] <= 9),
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
    ('damaged', 'amf', lambda c: c.data.startswith(b'AMF')),
    ('damaged', 'gdm', lambda c: c.data.startswith(b'GDM\xfe')),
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
    # Resolve title collisions before even looking for the MPTM footer. A MOD
    # sample name can supply a spurious MPTM version as well as an IT title.
    if clues.data.startswith((b'IMPM', b'Extended Module: ', b'AMF', b'ASYLUM Music Format V1.0',
                              b'GDM\xfe', b'PSM\xfe', b'PSM ', b'RIFF', b'D.T.', _DSYM_SIGNATURE, b'GTK', b'GT2')):
        competing = _title_format(clues)
        if competing:
            prefix = _prefix_header(clues)
            if prefix:
                raise _AmbiguousFormat(f"Ambiguous module format: both {prefix} and {competing.upper()} headers.")
            return competing
    for _, name, test in _DETECTION_RULES:
        if test(clues):
            return name
    lower = path.lower()
    for suffixes, fmt in _EXTENSION_FORMATS:
        if lower.endswith(suffixes):
            return fmt
    return None


def _mod_probe_refuses(data: bytes, *, strict: bool = False) -> bool:
    """True if the file is not a plausible MOD despite its tag: too many implausible bytes in the 31 sample
    headers (volume above 64, finetune above 15, loop start past the sample), more than 40 (1 for Inconexia's
    ``M\\0\\0\\0`` / ``8\\0\\0\\0`` tags)."""
    score = 0
    for i in range(31):
        length, finetune, volume, loop_start = struct.unpack_from('>HBBH', data, 20 + 30 * i + 22)
        # A disabled loop can retain its old offset after sample replacement.
        bad_loop = loop_start > length * 2 and (not strict or struct.unpack_from('>H', data, 48 + 30 * i)[0] > 1)
        score += (volume > 64) + (finetune > 15) + bad_loop
    if strict:  # Every sample header must be credible to outweigh an IT or XM signature.
        return score > 0
    return score > (1 if data[1080:1084] in (b'M\x00\x00\x00', b'8\x00\x00\x00') else 40)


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
    except (_containers.ContainerError, _AmbiguousFormat):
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
    except (_containers.ContainerError, _AmbiguousFormat):
        return None


def _detection_name(source: FileSource, filename: str | None) -> str:
    """The file name detection goes by: a path's, or a file object's (see :func:`detect_format`)."""
    if _module_io.is_reader(source):
        return _module_io.stream_name(source, filename)
    return os.fsdecode(source) if isinstance(source, (str, bytes, os.PathLike)) else ''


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
            return inner.tag(_probe(resolved, inner.src, inner.name, limit=limit))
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
            return inner.tag(_probe(name, inner.src, inner.name, limit=limit))
    except _containers.ContainerError as exc:
        return _container_problem(name, exc)


def _container_problem(resolved: str | bytes, exc: _containers.ContainerError) -> ProbeResult:
    """The result of probing a container that cannot be read, or a zip archive not holding one module."""
    return ProbeResult(resolved, None, False, None, (), (str(exc),), {}, container=exc.container)


def _probe_data(resolved: str | bytes, data: bytes, name: str | None = None, *,
                song: Song | None = None, limit: int = 64 * 1024 * 1024) -> ProbeResult:
    """probe_file for the bytes of a whole module (load_song reads the file once).

    ``resolved`` is the result's ``path``; ``name`` the file name detection goes by (default: ``resolved``).
    The Digitrakker and AMS probes load the module: into ``song`` when it is given (an empty
    MDLSong or AMSSong), so that :func:`~nodmod.load_song` does not parse the file twice (#199).
    """
    return _probe(resolved, _module_io.Peek.of(data), name, song, limit=limit)


def _probe(resolved: str | bytes, src: _module_io.Peek, name: str | None = None,
           song: Song | None = None, *, limit: int = 64 * 1024 * 1024) -> ProbeResult:
    try:
        detected = _detect(os.fsdecode(resolved) if name is None else name, src)
    except _AmbiguousFormat as exc:
        return ProbeResult(resolved, None, False, None, (), (str(exc),), {})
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
        src.max_decompressed_bytes = limit
        return _SEEKING_PROBES[detected](resolved, src)
    if detected in _WHOLE_PROBES:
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
_HEAD_PROBES: dict[str | None, Callable[[str | bytes, bytes], ProbeResult]] = {
    spec.name: getattr(_probe_head, spec.probe) for spec in _formats.FORMATS if spec.probe_kind == 'head'}
# Probes that read the headers they need where the module's tables point.
_SEEKING_PROBES: dict[str | None, Callable[[str | bytes, _module_io.Peek], ProbeResult]] = {
    spec.name: getattr(_probe_seeking, spec.probe) for spec in _formats.FORMATS if spec.probe_kind == 'seeking'}
# Probes given the whole module, which they load (into ``song`` when one is given).
_WHOLE_PROBES: dict[str | None, Callable[[str | bytes, bytes, Song | None], ProbeResult]] = {
    spec.name: getattr(_probe_whole, spec.probe) for spec in _formats.FORMATS if spec.probe_kind == 'whole'}
# Head probes of formats whose sample headers point at their data: a load refuses samples reading the same
# data again past its budget (see song._Padding), checked here once the header is.
_SAMPLE_REPEATS: dict[str | None, Callable[[_module_io.Peek], str | None]] = {
    'stm': _stm_sample_repeats, 'stx': _stx_sample_repeats, 'ptm': _ptm_sample_repeats,
    'mod': _stk_pattern_problem,     # (not sample repeats: a Soundtracker module's length, checked as it loads)
}
