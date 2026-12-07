"""nodmod's writers are stable: saving a loaded nodmod file again gives the same bytes.

Files written by other trackers are re-laid out in nodmod's canonical layout on the
first save (header bytes nodmod does not model, block order, pattern packing), so
the check starts from nodmod's own output. ``tests/test_local_corpus.py`` runs the
same check over a local corpus.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from nodmod import ITSong, load_song
from .test_helpers import assert_true

MUSIC_DIR = Path(__file__).resolve().parents[1] / "music"


def _demo_it() -> ITSong:
    song = ITSong()
    song.set_n_channels(4)
    sample = song.load_sample_from_raw([0.5, -0.5] * 50, 2, c5speed=22050, name="square")
    inst = song.new_instrument("lead", sample)
    song.set_volume_envelope(inst, [(0, 64), (10, 32)], sustain=1)
    song.add_pattern(48)
    for row in range(0, 64, 4):
        song.set_note(0, 0, row, inst, "C-5", vol_cmd="v", vol_val=40)
    song.set_note(1, 1, 3, inst, "off")
    song.set_tempo(0, 2, 0, 140)
    return song


@pytest.mark.parametrize("name", ["spice_it_up.mod", "catch_22.xm", "celestial_lullabye.s3m", "demo.it"])
def test_resaving_nodmod_output_keeps_every_byte(name: str, tmp_path) -> None:
    first = tmp_path / f"first{Path(name).suffix}"
    second = tmp_path / f"second{Path(name).suffix}"
    song = _demo_it() if name == "demo.it" else load_song(str(MUSIC_DIR / name))
    song.save(str(first))
    load_song(str(first)).save(str(second))
    a, b = first.read_bytes(), second.read_bytes()
    if a != b:
        offset = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        raise AssertionError(f"{name}: bytes differ from offset {offset} (sizes {len(a)} / {len(b)}): "
                             f"{a[offset:offset + 16].hex()} vs {b[offset:offset + 16].hex()}")
    assert_true(len(a) > 0, "something was written")
