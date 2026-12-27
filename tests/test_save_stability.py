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


def _generated(cls):
    """A small song of the format: one named sample and two notes, written through the API."""
    song = cls()
    pcm = bytes(range(0, 128, 4))
    if cls.__name__ in ("XMSong", "IMFSong", "MDLSong", "AMSSong"):
        sample = song.new_instrument()
        song.load_sample_from_raw(sample, pcm, 1)
    elif cls.__name__ == "GT2Song":
        sample = song.load_sample_from_raw(pcm, 1)
        song.new_instrument('Test', sample_idx=sample)
    elif cls.__name__ in ("ITSong", "MPTMSong", "DBMSong"):
        sample = song.load_sample_from_raw(pcm, 1)
    else:
        song.set_sample_pcm(1, pcm)
        sample = 1
    song.set_sample_name(*((sample, 1) if cls.__name__ in ("XMSong", "IMFSong", "MDLSong", "AMSSong") else (sample,)), "smp")
    song.set_note(0, 0, 0, sample, "C-5")
    song.set_note(0, 1, 4, sample, "E-5")
    return song


@pytest.mark.parametrize("cls_name", ["MODSong", "XMSong", "S3MSong", "ITSong", "MPTMSong", "STMSong", "STXSong",
                                      "MTMSong", "Composer669Song", "DIGISong", "OKTSong", "SFXSong", "PTMSong",
                                      "FARSong", "STPSong", "ULTSong", "IMFSong", "DBMSong", "MDLSong",
                                      "AMSSong", "MEDSong", "DSMSong", "GDMSong", "AMFSong", "PSMSong",
                                      "DTMSong", "DSymSong", "GTKSong", "GT2Song"])
def test_resaving_a_generated_song_keeps_every_byte(cls_name: str, tmp_path) -> None:
    """Every format: a song written through the API saves, reloads unchanged and saves the same bytes (#176)."""
    import nodmod
    song = _generated(getattr(nodmod, cls_name))
    first, second = tmp_path / f"first.{song.file_extension}", tmp_path / f"second.{song.file_extension}"
    song.save(str(first))
    again = load_song(str(first))
    assert type(again) is type(song) and song.diff(again) == []
    again.save(str(second))
    assert first.read_bytes() == second.read_bytes()
