"""Convenience helpers for loading tracker songs with automatic format dispatch."""

from __future__ import annotations

from .modsong import MODSong
import os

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

__all__ = ["load_song"]


def load_song(path: str, *, verbose: bool = False):
    """Detect file format, instantiate the matching Song subtype, and load it."""
    path = os.fspath(path)
    with open(path, 'rb') as handle:
        data = handle.read()               # read once: detection, probe and loader share it
    detected = _detect_format_from_data(path, data)
    if detected is None:
        raise ValueError(f"Unsupported or unrecognized tracker module format: {path!r}.")

    probe = _probe_data(path, data)
    if not probe.supported:
        fmt = detected.upper()
        details = "; ".join(probe.errors) if probe.errors else "unsupported module variant."
        raise NotImplementedError(f"Unsupported {fmt} module: {details}")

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
        raise ValueError(f"Unsupported or unrecognized tracker module format: {path!r}.")

    song._preloaded = (path, data)
    try:
        song.load(path, verbose=verbose)
    finally:
        song.__dict__.pop('_preloaded', None)
    return song
