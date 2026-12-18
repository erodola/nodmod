"""Asking ``openmpt123`` (libopenmpt) about a module: its info, its subsongs and their lengths, for the tests that
check nodmod against it."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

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
