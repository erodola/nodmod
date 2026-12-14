"""Convenience helpers for loading tracker songs with automatic format dispatch."""

from __future__ import annotations

import io
import os

from . import _containers, _module_io
from .types import FileSource
from .song import Song
from .modsong import MODSong
from .probe import _detect_format_from_data, _probe_data
from .itsong import ITSong
from .s3msong import S3MSong
from .stmsong import STMSong
from .stxsong import STXSong
from .mtmsong import MTMSong
from .composer669song import Composer669Song
from .digisong import DIGISong
from .oktsong import OKTSong
from .sfxsong import SFXSong
from .ptmsong import PTMSong
from .farsong import FARSong
from .stpsong import STPSong
from .ultsong import ULTSong
from .imfsong import IMFSong
from .mptmsong import MPTMSong
from .dbmsong import DBMSong
from .mdlsong import MDLSong
from .amssong import AMSSong
from .medsong import MEDSong
from .xmsong import XMSong

__all__ = ["load_song", "load_song_from_bytes"]


def load_song(path: FileSource, *, verbose: bool = False, filename: str | None = "", decompress: bool = True,
              max_uncompressed_size: int = _containers.DEFAULT_LIMIT) -> Song:
    """Detect file format, instantiate the matching Song subtype, and load it.

    A module in a compressed container is unwrapped first: gzip (``.gz``, and
    the ``.mdz``, ``.xmz``, ``.s3z`` and ``.itz`` files of ``.mod``, ``.xm``,
    ``.s3m`` and ``.it`` modules), bzip2 (``.bz2``), xz (``.xz``), or a zip
    archive holding one module. Containers are told by their first bytes, not
    their name; the module's name is the container's without its extension
    (``song.mod.gz``: ``song.mod``; ``song.mdz``: ``song.mod``), or the zip
    member's. Zip members that are folders, text, readme or system files
    (``.txt``, ``.nfo``, ``file_id.diz``, ``__MACOSX/``...) are ignored; an
    archive with no other member, or several, raises ``ValueError``. One layer
    is unwrapped: a container in a container is not a module.

    :param path: The module: a path, or a readable binary file object (an open
        file, ``io.BytesIO``, a ``zipfile`` member...), read from its current
        position to the end. Seeking is not needed. For raw bytes use
        :func:`load_song_from_bytes`.
    :param verbose: True to print progress messages (default: quiet).
    :param filename: For a file object, the file name to go by (default: the
        object's ``name``, if it has one). Only its extension matters here, for
        modules without a signature (15-sample Soundtracker MODs are recognized
        by their name). Ignored for paths.
    :param decompress: True (the default) to unwrap a compressed container;
        False to load the bytes as they are.
    :param max_uncompressed_size: The most bytes a container may decompress to
        (default 64 MiB): decompression stops past it, with ``ValueError``,
        whatever the container's headers declare. A positive int.
    """
    limit = _containers.check_limit(max_uncompressed_size)
    if _module_io.is_reader(path):
        data = _module_io.read(path)       # read once: detection, probe and loader share it
        name = _module_io.stream_name(path, filename)
        label = name or '<stream>'
    else:
        path = os.fspath(path)
        with open(path, 'rb') as handle:
            data = handle.read()           # read once: detection, probe and loader share it
        name = label = os.fsdecode(path)
    with _containers.unwrap(_module_io.Peek.of(data), name, limit, decompress) as inner:
        data, name = inner.src.whole(), inner.name
    detected = _detect_format_from_data(name, data)
    if detected is None:
        raise ValueError(f"Unsupported or unrecognized tracker module format: {label!r}.")

    song = _SONG_TYPES[detected]()
    # The Digitrakker and AMS probes load the module: into ``song``, which is not loaded again (#199).
    loaded_by_probe = detected in ('mdl', 'ams')
    probe = _probe_data(label, data, name, song=song if loaded_by_probe else None)
    if not probe.supported:
        fmt = detected.upper()
        details = "; ".join(probe.errors) if probe.errors else "unsupported module variant."
        raise NotImplementedError(f"Unsupported {fmt} module: {details}")
    if loaded_by_probe:
        if verbose:
            print(f'Loading {song._module_label(path, filename)}... done.')   # as load() prints it
        return song

    song._preloaded = (path, data)
    try:
        song.load(path, verbose=verbose, filename=filename)
    finally:
        song.__dict__.pop('_preloaded', None)
    return song


_SONG_TYPES: dict[str, type[Song]] = {
    'mod': MODSong, 'xm': XMSong, 's3m': S3MSong, 'it': ITSong, 'stm': STMSong, 'stx': STXSong,
    'mtm': MTMSong, '669': Composer669Song, 'digi': DIGISong, 'okt': OKTSong, 'sfx': SFXSong,
    'ptm': PTMSong, 'far': FARSong, 'stp': STPSong, 'ult': ULTSong, 'imf': IMFSong, 'mptm': MPTMSong,
    'dbm': DBMSong, 'mdl': MDLSong, 'ams': AMSSong, 'med': MEDSong,
}


def load_song_from_bytes(data: bytes | bytearray | memoryview, *, filename: str | None = "", verbose: bool = False,
                         decompress: bool = True, max_uncompressed_size: int = _containers.DEFAULT_LIMIT) -> Song:
    """:func:`load_song` for a module held in memory.

    :param data: The module's bytes.
    :param filename: The file name to go by (optional): only its extension
        matters, for modules without a signature (15-sample Soundtracker MODs).
    :param verbose: True to print progress messages (default: quiet).
    :param decompress: As for :func:`load_song`.
    :param max_uncompressed_size: As for :func:`load_song`.
    """
    return load_song(io.BytesIO(_module_io.as_payload(data)), verbose=verbose, filename=filename,
                     decompress=decompress, max_uncompressed_size=max_uncompressed_size)
