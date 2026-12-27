"""Convenience helpers for loading tracker songs with automatic format dispatch."""

from __future__ import annotations

import io
import os
from collections.abc import Iterator, Mapping

from . import _containers, _formats, _module_io
from .types import FileSource
from .song import Song
from .probe import ProbeResult, _detect_format_from_data, _probe_data

__all__ = ["load_song", "load_song_from_bytes"]


def load_song(path: FileSource, *, verbose: bool = False, filename: str | None = "", decompress: bool = True,
              max_uncompressed_size: int = 64 * 1024 * 1024) -> Song:
    """Detect file format, instantiate the matching Song subtype, and load it.

    A module in a compressed container is unwrapped first: gzip (``.gz``, and
    the ``.mdz``, ``.xmz``, ``.s3z`` and ``.itz`` files of ``.mod``, ``.xm``,
    ``.s3m`` and ``.it`` modules), bzip2 (``.bz2``), xz (``.xz``), or a zip
    archive holding one module. Containers are told by their first bytes, not
    their name; the module's name is the container's without its extension
    (``song.mod.gz``: ``song.mod``; ``song.mdz``: ``song.mod``), or the zip
    member's. ZIP folders and system metadata such as ``__MACOSX/`` and
    ``._theme.mod`` are always ignored. Text, readme and image files are
    skipped, but ordinary module names such as ``readme_theme.mod`` remain
    eligible. A damaged archive or one without exactly one candidate raises
    ``ValueError``.
    One layer is unwrapped: a container in a container is not a module.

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
        whatever the container's headers declare. The same limit applies
        separately to the packed blocks inside a Digital Symphony module.
        A positive int.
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

    song, probe = _probed_song(detected, label, data, name, limit)
    if probe.detected_format != detected:
        # The probe detects on the whole module. Detection on its head decides the same (#341); should they
        # still differ, the probe's format is loaded (an empty song of the other format is never returned).
        detected = probe.detected_format
        if detected is None:
            raise ValueError(f"Unsupported or unrecognized tracker module format: {label!r}.")
        song, probe = _probed_song(detected, label, data, name, limit)
        if probe.detected_format != detected:
            raise RuntimeError(f"Format detection of {label!r} is not stable: {detected!r}, then "
                               f"{probe.detected_format!r}.")
    if not probe.supported:
        fmt = detected.upper()
        details = "; ".join(probe.errors) if probe.errors else "unsupported module variant."
        raise NotImplementedError(f"Unsupported {fmt} module: {details}")
    if _formats.BY_NAME[detected].probe_kind == 'whole':
        if verbose:
            print(f'Loading {song._module_label(path, filename)}... done.')   # as load() prints it
        return song

    song._preloaded = (path, data)
    try:
        if detected == 'dsym':
            from .dsymsong import DSymSong
            assert isinstance(song, DSymSong)
            song.load(path, verbose=verbose, filename=filename, max_decompressed_bytes=limit)
        else:
            song.load(path, verbose=verbose, filename=filename)
    finally:
        song.__dict__.pop('_preloaded', None)
    return song


def _probed_song(detected: str, label: str, data: bytes, name: str, limit: int) -> tuple[Song, ProbeResult]:
    """An empty song of format ``detected`` and the probe of ``data``. The Digitrakker and AMS probes load the
    module: into that song, which is not loaded again (#199), when the probe detects that format."""
    song = _SONG_TYPES[detected]()
    loaded_by_probe = _formats.BY_NAME[detected].probe_kind == 'whole'
    return song, _probe_data(label, data, name, song=song if loaded_by_probe else None, limit=limit)


class _SongTypes(Mapping[str, type[Song]]):
    """Resolve a single registered class without importing the other formats."""

    def __getitem__(self, key: str) -> type[Song]:
        return _formats.BY_NAME[key].load_class()

    def __iter__(self) -> Iterator[str]:
        return iter(_formats.BY_NAME)

    def __len__(self) -> int:
        return len(_formats.BY_NAME)


_SONG_TYPES = _SongTypes()
_SONG_CLASSES: dict[str, _formats.FormatSpec] = {spec.song_class: spec for spec in _formats.FORMATS}


def __getattr__(name: str) -> type[Song]:
    """The Song classes by name (``from nodmod.loader import XMSong``), as this module imported them
    before the registry of formats: taken from it."""
    spec = _SONG_CLASSES.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return spec.load_class()


def load_song_from_bytes(data: bytes | bytearray | memoryview, *, filename: str | None = "", verbose: bool = False,
                         decompress: bool = True, max_uncompressed_size: int = 64 * 1024 * 1024,
                         max_input_bytes: int | None = None, max_decompressed_bytes: int | None = None) -> Song:
    """:func:`load_song` for a module held in memory.

    :param data: The module's bytes.
    :param filename: The file name to go by (optional): only its extension
        matters, for modules without a signature (15-sample Soundtracker MODs).
    :param verbose: True to print progress messages (default: quiet).
    :param decompress: As for :func:`load_song`.
    :param max_uncompressed_size: As for :func:`load_song`.
    :param max_input_bytes: Refuse a larger input buffer before copying it.
    :param max_decompressed_bytes: Additional ceiling on container output and
        separately on the total output of packed Digital Symphony blocks.
    """
    limit = _containers.byte_limits(data, max_input_bytes, max_decompressed_bytes, max_uncompressed_size)
    return load_song(io.BytesIO(_module_io.as_payload(data)), verbose=verbose, filename=filename,
                     decompress=decompress, max_uncompressed_size=limit)
