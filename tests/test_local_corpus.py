"""Opt-in checks over a local folder of real-world modules.

The repository only ships a few fixture modules, which is not enough to catch
problems such as playback-simulation hangs that only real songs trigger. Point
``NODMOD_CORPUS_DIR`` at a folder (searched recursively, following links) of
modules in any format nodmod reads to run these checks on every module there:

    NODMOD_CORPUS_DIR=~/modules pytest tests/test_local_corpus.py

Without the variable every test is skipped, so CI is unaffected. Modules the
library rejects as unsupported (``NotImplementedError``, e.g. IT ADPCM samples)
are skipped with the loader's reason. When ``openmpt123`` (libopenmpt) is
installed, every song's length is also checked against it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import warnings
from pathlib import Path

import pytest

from nodmod import ITSong, MPTMSong, S3MSong, Song, XMSong, load_song
from nodmod.modsong import _ProTrackerSong   # MOD, MTM, DIGI, OKT, SFX and STP
from nodmod.s3msong import _ScreamTrackerSong   # S3M, STM, STX, 669, PTM, FAR and ULT
from .test_helpers import assert_true, compare_it_songs, compare_mod_songs, compare_s3m_songs, compare_scream_tracker_songs, compare_xm_songs

CORPUS_DIR = os.environ.get("NODMOD_CORPUS_DIR", "")
EXTENSIONS = {".mod", ".xm", ".s3m", ".it", ".stm", ".stx", ".mtm", ".669", ".digi", ".okt", ".okta", ".sfx", ".sfx2", ".mms", ".ptm", ".far", ".stp", ".ult", ".imf", ".mptm", ".dbm", ".mdl", ".ams", ".med", ".mmd0", ".mmd1", ".mmd2", ".mmd3", ".mmdc"}
TIMEOUT_S = float(os.environ.get("NODMOD_CORPUS_TIMEOUT", "30"))


def _corpus_files() -> list[Path]:
    if not CORPUS_DIR:
        return []
    root = Path(CORPUS_DIR).expanduser()
    return sorted(Path(folder) / name for folder, _, names in os.walk(root, followlinks=True)
                  for name in names if Path(name).suffix.lower() in EXTENSIONS)


FILES = _corpus_files()
pytestmark = pytest.mark.skipif(not CORPUS_DIR, reason="set NODMOD_CORPUS_DIR to run local corpus checks")


def _with_timeout(fn, what: str):
    """Run fn in a daemon thread so a hang fails the test instead of the session."""
    result: dict = {}

    def run() -> None:
        try:
            result["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(TIMEOUT_S)
    assert_true(not thread.is_alive(), f"{what} did not finish within {TIMEOUT_S:.0f}s")
    if "error" in result:
        raise result["error"]
    return result["value"]


def _load(path: Path):
    try:
        return load_song(str(path), verbose=False)
    except NotImplementedError as exc:
        pytest.skip(f"unsupported module: {exc}")


def _openmpt_duration(path: Path) -> float | None:
    """Return OpenMPT's reported length of the first subsong, or None without openmpt123."""
    exe = shutil.which("openmpt123")
    if exe is None:
        return None
    out = subprocess.run([exe, "--info", "--subsong", "0", str(path)], capture_output=True, text=True, timeout=60).stdout
    for line in out.splitlines():
        if line.startswith("Duration"):
            # mm:ss.fff, or h:mm:ss.fff for songs longer than an hour
            *hours_minutes, seconds = line.split(": ", 1)[1].strip().split(":")
            total = float(seconds)
            for i, part in enumerate(reversed(hours_minutes)):
                total += int(part) * 60 ** (i + 1)
            return total
    return None


@pytest.mark.parametrize("path", FILES, ids=[str(p.name) for p in FILES])
def test_corpus_loads_and_reads(path: Path) -> None:
    song = _load(path)
    rows = _with_timeout(lambda: sum(1 for _ in song.iter_rows()), "iter_rows()")
    assert_true(rows >= 0, "iter_rows() failed")
    used = song.get_used_samples()
    n_samples = sum(1 for _ in song.iter_samples())
    assert_true(all(1 <= idx <= n_samples for idx in used), f"used samples out of range: {used}")
    assert_true(isinstance(song.to_ascii(), str), "to_ascii() failed")


@pytest.mark.parametrize("path", FILES, ids=[str(p.name) for p in FILES])
def test_corpus_playback_terminates_and_duration_matches(path: Path) -> None:
    song = _load(path)
    rows = _with_timeout(lambda: list(song.iter_playback_rows()), "iter_playback_rows()")
    duration = _with_timeout(song.get_song_duration, "get_song_duration()")
    if rows:
        assert_true(abs(duration - rows[-1].end_sec) < 1e-6, f"duration {duration} != last row end {rows[-1].end_sec}")
    info = _with_timeout(song.get_song_info, "get_song_info()")
    assert_true(abs(info["duration_seconds"] - duration) < 1e-6, "get_song_info duration mismatch")


def _openmpt_tick(bpm: float) -> float:
    """A tick as OpenMPT plays it: whole samples at 48 kHz (tempos have 1/10000 BPM steps, for STM's)."""
    return (48000 * 50000 // (round(bpm * 10000) * 2)) / 48000


@pytest.mark.parametrize("path", FILES, ids=[str(p.name) for p in FILES])
def test_corpus_duration_matches_openmpt(path: Path, monkeypatch, tmp_path: Path) -> None:
    """The song length matches ``openmpt123 --info`` (skipped when openmpt123 is not installed).

    OpenMPT reports the length with whole-sample ticks at 48 kHz and times
    tempo-slide rows at their final tempo, so both are mimicked here.
    ``openmpt123`` does not load OctaMED ``MMDC`` files (``MMD0`` modules with
    packed blocks): they are timed by it as the ``MMD0`` file nodmod saves them as.
    """
    played = path
    if path.suffix.lower() == ".mmdc" and shutil.which("openmpt123") is not None:
        played = tmp_path / "unpacked.mmd0"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            played.write_bytes(_load(path).to_bytes())
    reference = _openmpt_duration(played)
    if reference is None:
        pytest.skip("openmpt123 is not installed")
    monkeypatch.setattr(Song, "get_tick_duration", staticmethod(_openmpt_tick))
    monkeypatch.setattr(Song, "_SLIDE_TEMPO_PER_TICK", False)
    monkeypatch.setattr(MPTMSong, "_MIX_RATE", 48000)      # modern-tempo ticks in whole samples too
    duration = _with_timeout(_load(path).get_song_duration, "get_song_duration()")
    assert_true(abs(duration - reference) < 0.0015, f"duration {duration:.3f} s, openmpt123 reports {reference:.3f} s")


@pytest.mark.parametrize("path", FILES, ids=[str(p.name) for p in FILES])
def test_corpus_save_reload_preserves_music(path: Path, tmp_path: Path) -> None:
    song = _load(path)
    out = tmp_path / f"roundtrip{path.suffix.lower()}"
    song.save(str(out), verbose=False)
    reloaded = load_song(str(out), verbose=False)
    if isinstance(song, _ProTrackerSong):
        compare_mod_songs(song, reloaded)
    elif isinstance(song, XMSong):
        compare_xm_songs(song, reloaded)
    elif isinstance(song, S3MSong):
        compare_s3m_songs(song, reloaded)
    elif isinstance(song, _ScreamTrackerSong):
        compare_scream_tracker_songs(song, reloaded)
    elif isinstance(song, ITSong):
        compare_it_songs(song, reloaded)
    differences = reloaded.diff(song)
    assert_true(differences == [], f"save and reload changed: {differences[:3]}")
    # nodmod writes one canonical layout, so re-saving its own output must not change a byte.
    again = tmp_path / f"roundtrip-again{path.suffix.lower()}"
    reloaded.save(str(again), verbose=False)
    assert_true(again.read_bytes() == out.read_bytes(), "re-saving nodmod's own output changed its bytes")
    assert_true(
        abs(_with_timeout(reloaded.get_song_duration, "reloaded duration") - song.get_song_duration()) < 1e-6,
        "duration changed after save/reload",
    )
