"""Type-checking smoke test: nodmod's public API as an installed package's users see it (#185).

Not a pytest module (the name does not match ``test_*.py``). Check it with mypy, which reads
nodmod's annotations through its ``py.typed`` marker::

    uv run --with mypy==2.4.1 mypy tests/typing_smoke.py

Running it (``python tests/typing_smoke.py``) exercises the same calls on the bundled music.
"""
from __future__ import annotations

import array
import io
import os
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import nodmod
from nodmod import (CellView, EffectInfo, EffectView, ITSong, MODSong, PlaybackRowView, ProbeResult, S3MSong,
                    SampleView, Song, SongView, XMSong)

if TYPE_CHECKING:
    from typing_extensions import assert_type
else:
    def assert_type(value, _type):
        return value

MUSIC = Path(__file__).resolve().parents[1] / "music"


def loading(path: Path) -> Song:
    song = assert_type(nodmod.load_song(path), Song)
    assert_type(nodmod.load_song(str(path), verbose=False), Song)
    with open(path, "rb") as stream:
        assert_type(nodmod.load_song(stream, filename=path.name), Song)
    data = path.read_bytes()
    assert_type(nodmod.load_song(io.BytesIO(data)), Song)
    assert_type(nodmod.load_song_from_bytes(data, filename=path.name), Song)
    return song


def probing(path: Path) -> None:
    result = assert_type(nodmod.probe_file(path), ProbeResult)
    assert_type(result.detected_format, "str | None")
    assert_type(result.supported, bool)
    assert_type(nodmod.probe_bytes(path.read_bytes(), filename=path.name), ProbeResult)
    assert_type(nodmod.detect_format(os.fspath(path)), "str | None")
    assert_type(nodmod.detect_format_from_bytes(path.read_bytes()), "str | None")


def formats(mod_path: Path, xm_path: Path, s3m_path: Path, out: Path) -> None:
    mod = MODSong()
    mod.load(mod_path)
    mod.save(out / "copy.mod")
    assert_type(mod.to_bytes(), bytes)
    assert_type(mod.copy(), MODSong)

    xm = XMSong()
    xm.load(xm_path)
    buffer = io.BytesIO()
    xm.save(buffer)
    assert_type(xm.to_bytes(), bytes)

    s3m = S3MSong()
    s3m.load(s3m_path)
    assert_type(s3m.to_bytes(), bytes)

    it = ITSong()
    it.save(out / "new.it")
    assert_type(it.copy(), ITSong)
    assert_type(nodmod.MPTMSong().copy(), nodmod.MPTMSong)


def views(song: Song) -> None:
    view = assert_type(song.view(), SongView)
    assert_type(view.n_channels, int)
    cells: Iterator[CellView] = song.iter_cells()
    for cell in cells:
        assert_type(cell.sequence_idx, "int | None")
        assert_type(cell.effect, str)
        break
    for effect in song.iter_effects():
        assert_type(effect, EffectView)
        assert_type(effect.command, "str | None")
        break
    for row in song.iter_playback_rows():
        assert_type(row, PlaybackRowView)
        assert_type(row.tempo, float)
        break
    for sample in song.iter_samples():
        assert_type(sample, SampleView)
        break
    info = assert_type(nodmod.decode_effect("F06", "mod"), EffectInfo)
    assert_type(info.command, str)
    assert_type(song.decode_effect("F06"), EffectInfo)
    assert_type(song.get_song_duration(), float)


def pcm() -> None:
    data = assert_type(nodmod.floats_to_pcm([0.0, 0.5, -0.5], 2), array.array)
    assert_type(nodmod.pcm_to_floats(data), "list[float]")
    assert_type(nodmod.as_pcm([0, 1, -1], 1), array.array)


def main() -> None:
    import tempfile

    mod_path, xm_path, s3m_path = MUSIC / "spice_it_up.mod", MUSIC / "catch_22.xm", MUSIC / "celestial_lullabye.s3m"
    song = loading(mod_path)
    probing(xm_path)
    with tempfile.TemporaryDirectory() as folder:
        formats(mod_path, xm_path, s3m_path, Path(folder))
    views(song)
    pcm()
    print("typing smoke: ok")


if __name__ == "__main__":
    main()
