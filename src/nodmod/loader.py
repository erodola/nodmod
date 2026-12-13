"""Convenience helpers for loading tracker songs with automatic format dispatch."""

from __future__ import annotations

import io
import os
from typing import BinaryIO

from . import _module_io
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
from .xmsong import XMSong

__all__ = ["load_song", "load_song_from_bytes"]


def load_song(path: str | os.PathLike[str] | BinaryIO, *, verbose: bool = False, filename: str = "") -> Song:
    """Detect file format, instantiate the matching Song subtype, and load it.

    :param path: The module: a path, or a readable binary file object (an open
        file, ``io.BytesIO``, a ``zipfile`` member...), read from its current
        position to the end. Seeking is not needed. For raw bytes use
        :func:`load_song_from_bytes`.
    :param verbose: True to print progress messages (default: quiet).
    :param filename: For a file object, the file name to go by (default: the
        object's ``name``, if it has one). Only its extension matters here, for
        modules without a signature (15-sample Soundtracker MODs are recognized
        by their name). Ignored for paths.
    """
    if _module_io.is_reader(path):
        data = _module_io.read(path)       # read once: detection, probe and loader share it
        name = _module_io.stream_name(path, filename)
        label = name or '<stream>'
    else:
        path = os.fspath(path)
        with open(path, 'rb') as handle:
            data = handle.read()           # read once: detection, probe and loader share it
        name = os.fsdecode(path)
        label = path
    detected = _detect_format_from_data(name, data)
    if detected is None:
        raise ValueError(f"Unsupported or unrecognized tracker module format: {label!r}.")

    probe = _probe_data(label, data, name)
    if not probe.supported:
        fmt = detected.upper()
        details = "; ".join(probe.errors) if probe.errors else "unsupported module variant."
        raise NotImplementedError(f"Unsupported {fmt} module: {details}")

    song: Song
    if detected == "mod":
        song = MODSong()
    elif detected == "xm":
        song = XMSong()
    elif detected == "s3m":
        song = S3MSong()
    elif detected == "it":
        song = ITSong()
    elif detected == "stm":
        song = STMSong()
    elif detected == "stx":
        song = STXSong()
    elif detected == "mtm":
        song = MTMSong()
    elif detected == "669":
        song = Composer669Song()
    elif detected == "digi":
        song = DIGISong()
    elif detected == "okt":
        song = OKTSong()
    elif detected == "sfx":
        song = SFXSong()
    elif detected == "ptm":
        song = PTMSong()
    elif detected == "far":
        song = FARSong()
    elif detected == "stp":
        song = STPSong()
    elif detected == "ult":
        song = ULTSong()
    elif detected == "imf":
        song = IMFSong()
    elif detected == "mptm":
        song = MPTMSong()
    elif detected == "dbm":
        song = DBMSong()
    elif detected == "mdl":
        song = MDLSong()
    elif detected == "ams":
        song = AMSSong()
    else:
        raise ValueError(f"Unsupported or unrecognized tracker module format: {label!r}.")

    song._preloaded = (path, data)
    try:
        song.load(path, verbose=verbose, filename=filename)
    finally:
        song.__dict__.pop('_preloaded', None)
    return song


def load_song_from_bytes(data: bytes | bytearray | memoryview, *, filename: str = "", verbose: bool = False) -> Song:
    """:func:`load_song` for a module held in memory.

    :param data: The module's bytes.
    :param filename: The file name to go by (optional): only its extension
        matters, for modules without a signature (15-sample Soundtracker MODs).
    :param verbose: True to print progress messages (default: quiet).
    """
    return load_song(io.BytesIO(_module_io.as_payload(data)), verbose=verbose, filename=filename)
