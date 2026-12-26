"""Probes that read the whole module into the song returned by the loader."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .probe import ProbeResult
    from .song import Song


def _probe_mdl(path: str | bytes, data: bytes, song: Song | None = None) -> ProbeResult:
    """Probe a Digitrakker module by loading it: into ``song`` if given (see :func:`_probe_data`)."""
    from .probe import ProbeResult
    from .mdlsong import MDLSong, mdl_header_problem
    problem = mdl_header_problem(data)
    if problem:
        return ProbeResult(path, 'mdl', False, None, (), (f"Not a Digitrakker module: {problem}.",), {})
    if not isinstance(song, MDLSong):
        song = MDLSong()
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


def _probe_ams(path: str | bytes, data: bytes, song: Song | None = None) -> ProbeResult:
    """Probe an AMS module by loading it: into ``song`` if given (see :func:`_probe_data`)."""
    from .probe import ProbeResult
    from .amssong import AMSSong, ams_header_problem
    problem = ams_header_problem(data)
    if problem:
        return ProbeResult(path, 'ams', False, None, (), (f"Not an AMS module: {problem}.",), {})
    if not isinstance(song, AMSSong):
        song = AMSSong()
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
