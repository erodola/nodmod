"""Opt-in oracle checks against ``openmpt123`` (libopenmpt) over a folder of real modules (#340).

These tests carry the ``oracle`` marker, which the default run deselects. Run them with::

    NODMOD_ORACLE_DIR=~/modules pytest -m oracle tests/test_oracle_openmpt.py

``NODMOD_ORACLE_DIR`` (or else ``NODMOD_CORPUS_DIR``) is searched recursively, following links, for files with a
module's extension, and for OctaMED files (``MMD0`` to ``MMD3``, ``MMDC``) whatever their name. The run ends with
the formats, and the OctaMED versions, the folder has no file for. openmpt123 does not load ``MMDC``. The
``openmpt123`` program comes from ``OPENMPT123`` or the ``PATH``; without it the tests that need it skip.
``NODMOD_ORACLE_END_TIME`` (seconds, default 60) bounds each render, and ``NODMOD_ORACLE_SUBSONGS`` (default 8) the
subsongs compared in each module.

- Untouched round trip: the original and nodmod's untouched save render to the same 16-bit PCM, every
  subsong openmpt123 finds, and so do IT and MPTM saves with IT 2.14 / 2.15 compressed samples.
- Edited round trips: after a cell edit, an envelope edit, a sample replace, a channel count change
  or a mute, openmpt123 loads and renders the saved file, and its length is the original's, changed
  by as much as the edit changes nodmod's own timing (a stored S3M or FAR mute drops the channel's effects).
- Containers: gzip, bzip2, xz and zip copies load to the same ``to_bytes()`` (no openmpt123 needed).
- Metadata: nodmod's channel count and song name, and the saved file's counts in ``openmpt123 --info``,
  match the original's, with the subsongs' number and lengths.

- Note events: libopenmpt renders each channel alone, every sample a constant level, and the channel sounds when
  ``iter_note_events()`` says it has a note (needs numpy and the libopenmpt library: ``LIBOPENMPT`` or the system's).
  No note ends after the length ``openmpt123 --info`` gives.

The song length itself is checked by ``tests/test_local_corpus.py``.
"""
from __future__ import annotations

import bz2
import gzip
import inspect
import io
import lzma
import math
import os
import struct
import subprocess
import wave
import warnings
import zipfile
from array import array
from pathlib import Path

import pytest

from nodmod import MPTMSong, Song, _formats, detect_format, load_song, load_song_from_bytes, probe_file
from nodmod.playback import PlaybackTrace

from .openmpt_helpers import (OPENMPT123, RATE, channel_sound, libopenmpt, needs_openmpt, openmpt_info as _info,
                              openmpt_subsongs, seconds as _seconds)
from .test_local_corpus import _openmpt_tick

ORACLE_DIR = os.environ.get("NODMOD_ORACLE_DIR") or os.environ.get("NODMOD_CORPUS_DIR", "")
END_TIME = float(os.environ.get("NODMOD_ORACLE_END_TIME", "60"))
MAX_SUBSONGS = max(1, int(os.environ.get("NODMOD_ORACLE_SUBSONGS", "8")))
# Fixed render settings: 48 kHz, stereo, 16-bit integers, linear interpolation, no dither.
RENDER_ARGS = ["--batch", "--stdout", "--quiet", "--no-float", "--samplerate", "48000", "--channels", "2",
               "--filter", "2", "--dither", "0", "--ramping", "0", "--end-time", str(END_TIME)]
INFO_FIELDS = ("Channels", "Orders", "Patterns", "Instruments", "Samples", "Title", "Subsongs")


MED_VERSIONS = ("MMD0", "MMD1", "MMD2", "MMD3", "MMDC")


def _med_version(path: Path) -> str:
    """An OctaMED file's signature (one of ``MED_VERSIONS``), or ``''``."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(4).decode("latin-1")
    except OSError:
        return ""
    return head if head in MED_VERSIONS else ""


def _oracle_files(folder: str = ORACLE_DIR) -> list[Path]:
    if not folder:
        return []
    paths = (Path(at) / name for at, _, names in os.walk(Path(folder).expanduser(), followlinks=True)
             for name in names)
    # (probed, so that a text file starting "MMD1" is not taken for a module)
    return sorted(p for p in paths if p.suffix.lower() in _formats.EXTENSIONS
                  or _med_version(p) and probe_file(str(p)).supported)


def missing_formats(files: list[Path]) -> str:
    """The formats, and the OctaMED versions, none of ``files`` is in (tests/conftest.py ends an oracle run with it)."""
    found = {detect_format(str(p)) for p in files}
    formats = [spec.name for spec in _formats.FORMATS if spec.name not in found]
    versions = {_med_version(p) for p in files}
    return (f"{len(files)} files; no file for {len(formats)} of {len(_formats.FORMATS)} formats: "
            f"{', '.join(formats) or 'none missing'}; nor for OctaMED versions: "
            f"{', '.join(v for v in MED_VERSIONS if v not in versions) or 'none missing'}")


FILES = _oracle_files()
IDS = [f"{p.parent.name}/{p.name}" for p in FILES]
pytestmark = [
    pytest.mark.oracle,
    pytest.mark.skipif(not ORACLE_DIR, reason="set NODMOD_ORACLE_DIR (or NODMOD_CORPUS_DIR) to run the oracle tier"),
]


def _load(source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return load_song(str(source), verbose=False) if isinstance(source, Path) else load_song_from_bytes(source)
        except NotImplementedError as exc:
            pytest.skip(f"unsupported module: {exc}")


def _save(song, folder: Path, stem: str) -> Path:
    path = folder / f"{stem}.{song.file_extension}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path.write_bytes(song.to_bytes())
    return path


def _render(path: Path, subsong: int = 0) -> bytes:
    """Render a subsong of ``path`` to raw 16-bit stereo PCM; fail on any openmpt123 error."""
    assert OPENMPT123 is not None
    done = subprocess.run([OPENMPT123, *RENDER_ARGS, "--subsong", str(subsong), "--", str(path)], capture_output=True,
                          timeout=300)
    if done.returncode != 0 or not done.stdout:
        raise AssertionError(f"openmpt123 failed on {path.name}, subsong {subsong} (exit {done.returncode}): "
                             f"{done.stderr.decode(errors='replace').strip()[-500:]}")
    return done.stdout


def _original_info(path: Path) -> dict[str, str]:
    """The original's info, skipping files openmpt123 cannot play (e.g. OctaMED MMDC)."""
    info = _info(path)
    if "Duration" not in info:
        pytest.skip("openmpt123 does not load the original")
    return info


def _pcm_mismatch(a: bytes, b: bytes) -> str:
    """Describe how two 16-bit stereo renders differ: lengths, the first differing frame, the largest difference."""
    x, y = array("h", a[:len(a) // 2 * 2]), array("h", b[:len(b) // 2 * 2])
    n = min(len(x), len(y))
    first = next((i for i in range(n) if x[i] != y[i]), None)
    peak = max((abs(x[i] - y[i]) for i in range(first, n)), default=0) if first is not None else 0
    where = (f"first differing frame {first // 2} ({first // 2 / 48000:.3f} s), max |diff| {peak}"
             if first is not None else "identical common part")
    return f"{len(a) // 4} vs {len(b) // 4} frames; {where}"


def _assert_same_render(song, path: Path, saved_path: Path, tmp_path: Path) -> None:
    """Compare every subsong openmpt123 finds (at most ``MAX_SUBSONGS``). One whose render is random does not keep
    the others from being compared: the test skips (or xfails) after all of them."""
    count = int(_original_info(path).get("Subsongs", "1"))
    saved_count = int(_info(saved_path).get("Subsongs", "0"))
    assert saved_count == count, f"{saved_count} subsongs after saving, the original has {count}"
    losses, skips = [], []
    for subsong in range(min(count, MAX_SUBSONGS)):
        original, saved, random = _renders(song, path, saved_path, tmp_path, subsong)
        where = f"subsong {subsong}: " if count > 1 else ""
        if random:
            skips.append(where + random)
        elif saved != original:
            lost = [w for w in song.load_warnings if "not saved" in w]
            text = f"{where}renders differ: {_pcm_mismatch(original, saved)}"
            assert lost, text
            losses.append(f"documented loss ({lost[0]}); {text}")
    if losses:
        pytest.xfail("; ".join(losses))
    if skips:
        pytest.skip("; ".join(skips))


def _renders(song, path: Path, saved_path: Path, tmp_path: Path, subsong: int) -> tuple[bytes, bytes, str]:
    """A subsong's renders, the original's and the saved file's, and why they do not compare (``''`` if they do)."""
    original, saved = _render(path, subsong), _render(saved_path, subsong)
    if saved == original or _render(path, subsong) == original:
        return original, saved, ""
    # libopenmpt seeds its random generator anew on each run: IT/MPTM random volume and panning swing
    # and random vibrato, tremolo and panbrello waveforms change every render of the module. Without
    # the swing, in both files, the renders compare again if no random waveform is played.
    if song.file_extension not in ("it", "mptm"):
        return original, saved, "openmpt123 renders the original differently on each run"
    steady = tmp_path / f"steady.{song.file_extension}"
    steady.write_bytes(_without_swing(path.read_bytes()))
    original = _render(steady, subsong)
    if _render(steady, subsong) != original:
        return original, saved, "openmpt123 renders the original differently on each run (random waveforms)"
    saved_steady = tmp_path / f"saved-steady.{song.file_extension}"
    saved_steady.write_bytes(_without_swing(saved_path.read_bytes()))
    return original, _render(saved_steady, subsong), ""


@needs_openmpt
@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_untouched_save_renders_identically(path: Path, tmp_path: Path) -> None:
    song = _load(path)
    _assert_same_render(song, path, _save(song, tmp_path, "untouched"), tmp_path)


IT_FILES = [p for p in FILES if p.suffix.lower() in (".it", ".mptm")]


@needs_openmpt
@pytest.mark.parametrize("compress", ["it214", "it215", "preserve"])
@pytest.mark.parametrize("path", IT_FILES, ids=[f"{p.parent.name}/{p.name}" for p in IT_FILES])
def test_compressed_it_save_renders_identically(path: Path, compress: str, tmp_path: Path) -> None:
    """IT and MPTM samples saved IT 2.14 or 2.15 compressed (or as loaded) play as the original's.

    IT 2.15 samples need a file compatible with IT 2.15: the save raises ``compatible_with`` to 0x0215, and
    warns when that changes how players treat the file (libopenmpt tells trackers apart by the versions).
    Then the original's versions are put back before rendering, so the compressed sample data is compared.
    """
    song = _load(path)
    saved = tmp_path / f"{compress}.{song.file_extension}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = bytearray(song.to_bytes(compress_samples=compress))
    if any("compatible_with is raised" in str(w.message) for w in caught):
        data[0x28:0x2C] = path.read_bytes()[0x28:0x2C]
    saved.write_bytes(bytes(data))
    _assert_same_render(song, path, saved, tmp_path)


def _without_swing(data: bytes) -> bytes:
    """An IT or MPTM file with its instruments' random volume and panning swing set to 0."""
    out = bytearray(data)
    n_orders, n_instruments = struct.unpack_from("<HH", out, 0x20)
    for i in range(n_instruments):
        offset = struct.unpack_from("<I", out, 0xC0 + n_orders + 4 * i)[0]
        if out[offset:offset + 4] == b"IMPI" and struct.unpack_from("<H", out, 0x2A)[0] >= 0x200:
            out[offset + 0x1A:offset + 0x1C] = b"\0\0"
    return bytes(out)


@needs_openmpt
@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_metadata_matches_openmpt_info(path: Path, tmp_path: Path) -> None:
    song = _load(path)
    original = _original_info(path)
    saved_path = _save(song, tmp_path, "untouched")
    saved = _info(saved_path)
    changed = {k: (original.get(k), saved.get(k)) for k in INFO_FIELDS if original.get(k) != saved.get(k)}
    assert not changed, f"openmpt123 --info differs after saving (original, saved): {changed}"
    subsongs = [openmpt_subsongs(p, MAX_SUBSONGS) for p in (path, saved_path)]
    assert subsongs[0] == subsongs[1], f"subsong lengths differ after saving (original, saved): {subsongs}"
    if not (song.file_extension == "ams" and original.get("Type", "").endswith("(Velvet Studio)")):
        # openmpt123 gives every Velvet Studio module 32 channels; nodmod counts those the file stores.
        # openmpt123 also counts the channels an IT file's mix-plugin chunk (CHFX) names
        plugins = getattr(song, "_plugin_data", b"")
        at = plugins.find(b"CHFX")
        named = struct.unpack_from("<I", plugins, at + 4)[0] // 4 if 0 <= at <= len(plugins) - 8 else 0
        assert int(original["Channels"]) in (song.n_channels, max(song.n_channels, min(named, 127))), \
            f"{song.n_channels} channels, openmpt123: {original['Channels']}"
    # (of an OctaMED file of several songs, nodmod loads the first; openmpt123 shows the last one's title)
    if original.get("Title") and not any("more song(s)" in w for w in song.load_warnings):
        # nodmod keeps a name's bytes as Latin-1 text, NULs inside it included; openmpt123 shows some formats'
        # names as code page 437, and NULs inside them as spaces.
        name = song.songname.replace("\0", " ").strip()
        if not name and getattr(song, "sequences", None):
            name = song.sequences[0].name.strip()   # a DBM file's title is empty: its first song's name shows
        assert original["Title"] in (name, name.encode("latin-1", "replace").decode("cp437")), \
            f"song name {song.songname!r}, openmpt123: {original['Title']!r}"


# --- edited round trips -----------------------------------------------------------------------------------------

def _wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16726)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(i / 8))) for i in range(4000)))
    return buffer.getvalue()


def _edit_cell(song, tmp_path: Path) -> str:
    for seq in range(min(len(song.pattern_seq), 4)):
        for row in range(16):
            for channel in range(song.n_channels):
                try:
                    note = song.get_note(seq, row, channel)
                except (IndexError, ValueError, KeyError):
                    continue
                if getattr(note, "period", "") or getattr(note, "effect", ""):
                    continue
                for period in ("C-4", "C-3", "C-5", "C-2", "C-1"):
                    try:
                        song.set_note(seq, channel, row, 1, period)
                        return f"note {period} at order {seq}, row {row}, channel {channel}"
                    except (ValueError, IndexError):
                        continue
    pytest.skip("no empty cell takes a note")


def _edit_envelope(song, tmp_path: Path) -> str:
    if not hasattr(song, "set_volume_envelope"):
        pytest.skip(f"{type(song).__name__} has no envelopes")
    for idx in range(1, 33):
        try:
            song.set_volume_envelope(idx, [(0, 32), (10, 16), (20, 0)])
            return f"volume envelope of instrument {idx}"
        except (ValueError, IndexError, KeyError):
            continue
    pytest.skip("no instrument takes a volume envelope")


def _edit_sample(song, tmp_path: Path) -> str:
    wav = tmp_path / "replacement.wav"
    wav.write_bytes(_wav_bytes())
    first = next(iter(inspect.signature(song.replace_sample).parameters))
    used = sorted(song.get_used_samples()) or [1]
    for idx in [*used[:4], *range(1, 9)]:
        try:
            if first == "instrument_idx":
                song.replace_sample(idx, 1, str(wav))
            else:
                song.replace_sample(idx, str(wav))
            return f"sample {idx} replaced by a WAV"
        except (ValueError, IndexError, KeyError):
            continue
    pytest.skip("no sample slot takes the WAV")


def _edit_channels(song, tmp_path: Path) -> str:
    n = song.n_channels
    try:
        song.set_n_channels(n + 1)
        return f"{n} -> {n + 1} channels"
    except (ValueError, NotImplementedError, AttributeError):
        pass
    try:
        song.set_n_channels(n - 1)
        return f"{n} -> {n - 1} channels"
    except (ValueError, NotImplementedError, AttributeError):
        pytest.skip(f"{type(song).__name__} keeps {n} channels")


def _edit_mute(song, tmp_path: Path) -> str:
    song.set_channel_enabled(0, False)
    return "channel 0 muted"


EDITS = {"cell": _edit_cell, "envelope": _edit_envelope, "sample": _edit_sample, "channels": _edit_channels,
         "mute": _edit_mute}


@needs_openmpt
@pytest.mark.parametrize("edit", list(EDITS))
@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_edited_save_renders(path: Path, edit: str, tmp_path: Path, monkeypatch) -> None:
    song = _load(path)
    original = _original_info(path)
    # nodmod's timing on openmpt123's tick model (as in test_local_corpus.py), to tell how the edit changes the length
    monkeypatch.setattr(Song, "get_tick_duration", staticmethod(_openmpt_tick))
    monkeypatch.setattr(Song, "_SLIDE_TEMPO_PER_TICK", False)
    monkeypatch.setattr(MPTMSong, "_MIX_RATE", 48000)
    before = song.get_song_duration()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        what = EDITS[edit](song, tmp_path)
        try:
            saved = _save(song, tmp_path, f"edited-{edit}")
        except ValueError as exc:   # a documented refusal, e.g. an envelope in a version 0 MDL file
            pytest.skip(f"save refuses the file after {what}: {exc}")
    pcm = _render(saved)
    info = _info(saved)
    assert "Duration" in info, f"openmpt123 does not load the file after {what}"
    # The edit changes openmpt123's length as much as nodmod's: a stored mute (S3M, FAR) drops the channel's
    # effects, a removed channel takes its effects with it, and other edits leave the length alone.
    expected = _seconds(original["Duration"]) + song.get_song_duration() - before
    got = _seconds(info["Duration"])
    assert abs(got - expected) < 0.01, f"after {what}: openmpt123 length {got:.3f} s, expected {expected:.3f} s"
    frames = len(pcm) // 4
    assert frames >= int(min(got, END_TIME) * 48000) - 48000, f"after {what}: only {frames} frames rendered"


# --- containers -------------------------------------------------------------------------------------------------

def _zip(data: bytes, name: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize("container", ["gzip", "bzip2", "xz", "zip"])
@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_container_loads_like_raw(path: Path, container: str, tmp_path: Path) -> None:
    raw = path.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _load(path).to_bytes()
        wrapped = {"gzip": lambda: gzip.compress(raw, mtime=0), "bzip2": lambda: bz2.compress(raw),
                   "xz": lambda: lzma.compress(raw), "zip": lambda: _zip(raw, path.name)}[container]()
        suffix = {"gzip": ".gz", "bzip2": ".bz2", "xz": ".xz", "zip": ".zip"}[container]
        packed = tmp_path / f"{path.name}{suffix}"
        packed.write_bytes(wrapped)
        assert load_song(str(packed), verbose=False).to_bytes() == expected, f"{container} copy loads differently"


# --- note events ------------------------------------------------------------------------------------------------

# What iter_note_events() documents as left out: a channel with one of these is not compared, nor a song
# with a global volume command.
_PITCH_SLIDES = ("portamento_up", "portamento_down", "note_slide", "channel_volume", "tremor", "tremolo", "backward",
                 "reverse", "cutoff", "resonance", "filter", "midi_macro")
_VOLUME_DOWN = ("s3m", "stm", "mtm", "669", "far")     # their muted channels lose their commands


def _constant_samples(song: Song) -> None:
    """Make every sample a constant level, so a channel is silent only when its notes are."""
    fmt = song._effect_format
    if fmt in ("xm", "imf", "mdl", "ams"):
        samples = [sample for instrument in song.instruments                      # type: ignore[attr-defined]
                   for sample in instrument.samples]
    elif fmt == "dbm":
        samples = [instrument.sample for instrument in song.instruments]           # type: ignore[attr-defined]
    else:
        samples = song.samples                                                    # type: ignore[attr-defined]
    for instrument in song.instruments if fmt in ("it", "mptm") else ():          # type: ignore[attr-defined]
        instrument.use_filter_cutoff = instrument.use_filter_resonance = False    # (a filter bends the level)
        if instrument.pitch_envelope.filter:
            instrument.pitch_envelope.enabled = False
    for sample in samples:
        n = sample._frame_count()
        if n:
            wide = getattr(sample, "is_16bit", False)
            stereo = getattr(sample, "waveform_right", None) is not None
            sample.waveform = array("h", [30000]) * n if wide else array("b", [120]) * n
            if stereo:
                sample.waveform_right = array("h", [30000]) * n if wide else array("b", [120]) * n


def _not_compared(song: Song) -> set[int] | None:
    """The channels with commands the events leave out (None: the whole song)."""
    skip: set[int] = set()
    for effect in song.iter_effects():
        # MED defines 0A00 as a zero slide. A renderer may repeat the previous slide here.
        if song.file_extension == "med" and effect.raw.upper() == "0A00":
            skip.add(effect.channel)
        name = effect.name
        if name is None:
            continue
        if "global" in name:
            return None
        if any(word in name for word in _PITCH_SLIDES):
            skip.add(effect.channel)
    return skip


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_note_events_sound_when_openmpt_does(path: Path, monkeypatch) -> None:
    """A channel sounds in libopenmpt's render while ``iter_note_events()`` has a note on it, within 10% of the time
    (what is left out can add up: pitch envelopes, envelopes that carry on)."""
    np = pytest.importorskip("numpy")
    lib = libopenmpt()
    if lib is None:
        pytest.skip("the libopenmpt library is not installed (set LIBOPENMPT)")
    monkeypatch.setattr(Song, "_SLIDE_TEMPO_PER_TICK", False)
    monkeypatch.setattr(Song, "get_tick_duration", staticmethod(
        lambda bpm: (RATE * 50000 // (round(bpm * 10000) * 2)) / RATE))
    monkeypatch.setattr(MPTMSong, "_MIX_RATE", RATE)
    song = _load(path)
    skip = _not_compared(song)
    if skip is None:
        pytest.skip("the song changes its global volume")
    _constant_samples(song)
    data = song.to_bytes()
    song = load_song_from_bytes(data)
    length = min(END_TIME, song.get_song_duration())
    events: dict[int, list] = {}
    for event in song.iter_note_events():
        # MIDI, synthetic and OPL sounds (S3M, IT and MPTM samples that are OPL patches) are no constant level
        stored = getattr(song, "samples", None) if event.sample_idx is not None else None
        sample = stored[event.sample_idx - 1] if stored is not None else None
        if event.sample_idx is None or getattr(sample, "is_adlib", False) or \
                getattr(sample, "opl_patch", None) is not None:
            skip.add(event.channel)
        events.setdefault(event.channel, []).append(event)
    edge, sounding, wrong = int(0.012 * RATE), 0, 0
    for channel in sorted(events.keys() - skip):
        heard = channel_sound(lib, data, channel, song.n_channels, length, song._effect_format in _VOLUME_DOWN)
        if heard is None:
            pytest.skip("libopenmpt does not load it")
        # A note may be silent for a while, but not from before its end on.
        last = np.maximum.accumulate(np.where(heard, np.arange(len(heard)), -1))     # the last frame heard, by frame
        played, silent = np.zeros(len(heard), bool), np.zeros(len(heard), bool)
        for event in events[channel]:
            start, end = round(event.start_sec * RATE), min(len(heard), round(event.end_sec * RATE))
            if start < end:
                played[start:end] = True
                silent[max(start, last[end - 1] + 1 + edge):end] = True
        count = np.concatenate([[0], np.cumsum(played)])
        at = np.arange(len(played))
        close = count[np.minimum(len(at), at + edge + 1)] > count[np.maximum(0, at - edge)]
        sounding += int((heard | played).sum())
        wrong += int((heard & ~close).sum() + silent.sum())
    if not sounding:
        pytest.skip("no channel to compare")
    assert wrong <= 0.1 * sounding, f"notes and sound differ {wrong / sounding:.2%} of the {sounding / RATE:.1f} s"


@needs_openmpt
@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_note_events_end_with_the_song(path: Path, monkeypatch) -> None:
    """No note ends after the length openmpt123 reports, and those the song's end stops end there."""
    info = _info(path)
    if "Duration" not in info:
        pytest.skip("openmpt123 does not load it")
    monkeypatch.setattr(Song, "get_tick_duration", staticmethod(_openmpt_tick))
    monkeypatch.setattr(Song, "_SLIDE_TEMPO_PER_TICK", False)
    monkeypatch.setattr(MPTMSong, "_MIX_RATE", 48000)
    length = _seconds(info["Duration"])
    song = _load(path)
    restarts = PlaybackTrace()
    for _ in song._simulate(trace=restarts):
        pass
    for event in song.iter_note_events():
        assert event.end_sec < length + 0.0015
        if event.end_reason == "song_end" and not restarts.restarts:
            assert abs(event.end_sec - length) < 0.0015
