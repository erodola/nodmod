"""Asking ``openmpt123`` (libopenmpt) about a module: its info, its subsongs and their lengths, and libopenmpt itself
when each channel sounds, for the tests that check nodmod against them."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

OPENMPT123 = shutil.which(os.environ.get("OPENMPT123") or "openmpt123")
needs_openmpt = pytest.mark.skipif(OPENMPT123 is None, reason="openmpt123 is not installed (set OPENMPT123)")


def openmpt_info(path: Path | str, subsong: int = 0) -> dict[str, str]:
    """The ``openmpt123 --info`` fields of a module, for one subsong (0-based): ``Duration``, ``Orders`` and
    ``Title`` are the subsong's. A file openmpt123 does not load, or a subsong it has not, has no ``Duration``."""
    assert OPENMPT123 is not None
    done = subprocess.run([OPENMPT123, "--info", "--subsong", str(subsong), "--", str(path)], capture_output=True,
                          timeout=120)
    info = {}
    for line in done.stdout.decode("utf-8", errors="replace").splitlines():
        key, sep, value = line.partition(": ")
        if sep and key.rstrip("."):
            info[key.rstrip(".").strip()] = value.strip()
    return info


def seconds(text: str) -> float:
    """The seconds of a ``Duration`` field (``mm:ss.fff``, or ``h:mm:ss.fff``)."""
    *hours_minutes, last = text.split(":")
    total = float(last)
    for i, part in enumerate(reversed(hours_minutes)):
        total += int(part) * 60 ** (i + 1)
    return total


def openmpt_subsongs(path: Path | str, limit: int | None = None) -> list[float]:
    """The lengths (seconds) of the subsongs openmpt123 finds in a module, in its order (the first ``limit`` of
    them, if given); ``[]`` for a file it does not load."""
    first = openmpt_info(path)
    if "Duration" not in first:
        return []
    count = int(first.get("Subsongs", "1"))
    lengths = [seconds(first["Duration"])]
    for subsong in range(1, count if limit is None else min(count, limit)):
        lengths.append(seconds(openmpt_info(path, subsong)["Duration"]))
    return lengths


# --- one channel at a time, with libopenmpt itself ---------------------------------------------------------------

RATE = 8000                                # of the sound channel_sound() looks at
_LOG = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)
_ERROR = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
_MUTE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int)
_VOLUME = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_double)
_silent, _keep = _LOG(lambda message, user: None), _ERROR(lambda error, user: 0)


def libopenmpt() -> Any:
    """The libopenmpt library (``LIBOPENMPT`` or the system's), or None."""
    homebrew = "/opt/homebrew/lib/libopenmpt.dylib"
    name = os.environ.get("LIBOPENMPT") or ctypes.util.find_library("openmpt") or (
        homebrew if os.path.exists(homebrew) else None)
    if name is None:
        return None
    try:
        lib = ctypes.CDLL(name)
        create = lib.openmpt_module_ext_create_from_memory
    except (OSError, AttributeError):
        return None
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    create.restype, lib.openmpt_module_ext_get_module.restype = pointer, pointer
    create.argtypes = [ctypes.c_char_p, size, _LOG, pointer, _ERROR, pointer, pointer, pointer, pointer]
    for function in (lib.openmpt_module_ext_get_module, lib.openmpt_module_ext_destroy):
        function.argtypes = [pointer]
    lib.openmpt_module_ext_get_interface.argtypes = [pointer, ctypes.c_char_p, pointer, size]
    lib.openmpt_module_set_render_param.argtypes = [pointer, ctypes.c_int, ctypes.c_int32]
    lib.openmpt_module_select_subsong.argtypes = [pointer, ctypes.c_int32]
    read = lib.openmpt_module_read_interleaved_float_stereo
    read.argtypes, read.restype = [pointer, ctypes.c_int32, size, pointer], size
    return lib


def channel_sound(lib: Any, data: bytes, channel: int, n_channels: int, length: float, by_volume: bool,
                  *, rate: int = RATE) -> Any:
    """Whether a channel sounds at each 1/``rate`` s of a module's first ``length`` seconds, as a numpy bool array
    (None: libopenmpt does not load it). The module's samples must be constant levels: any other sample value is
    silence in places. The other channels are muted, or with ``by_volume`` (formats whose muted channels lose their
    commands too) turned down."""
    import numpy as np
    options = (ctypes.c_char_p * 4)(b"load.skip_plugins", b"1", None, None)
    ext = lib.openmpt_module_ext_create_from_memory(data, len(data), _silent, None, _keep, None, None, None, options)
    if not ext:
        return None
    try:
        module = lib.openmpt_module_ext_get_module(ext)
        for parameter, value in ((2, 200), (3, 1), (4, 0)):      # full separation, no interpolation, no ramping
            lib.openmpt_module_set_render_param(module, parameter, value)
        lib.openmpt_module_select_subsong(module, 0)
        table = (ctypes.c_void_p * 16)()
        assert lib.openmpt_module_ext_get_interface(ext, b"interactive", table, ctypes.sizeof(table))
        turn_down, mute = _VOLUME(table[8]), _MUTE(table[10])
        for other in range(n_channels):
            if by_volume and other != channel:
                turn_down(ext, other, 0.0)
            elif not by_volume:
                mute(ext, other, int(other != channel))
        total, got = int(length * rate), 0
        sound = np.zeros((total, 2), np.float32)
        while got < total:
            n = lib.openmpt_module_read_interleaved_float_stereo(module, rate, min(4096, total - got),
                                                                 sound[got:].ctypes.data)
            if not n:
                break
            got += n
    finally:
        lib.openmpt_module_ext_destroy(ext)
    # A voice that stops leaves a tail falling by 1/256 a frame, against clicks: taken out.
    level = sound[:got].astype(np.float64)
    level[1:] -= level[:-1].copy() * (255 / 256)
    heard = np.abs(level * 256).max(axis=1) > 3e-5
    return heard & (np.roll(heard, 1) | np.roll(heard, -1))      # (a single frame is the edge of a level)
