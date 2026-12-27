"""Every format has ``load_warnings``: empty on a new song, the warnings of the last load after one (#296)."""
from __future__ import annotations

import io
import warnings

import pytest

import nodmod

from .test_save_stability import _generated

FORMATS = sorted(n for n in nodmod.__all__ if n.endswith("Song") and n != "Song")
# Formats whose load reports a sample cut short by the end of the file (S3M and STX refuse such a file).
CUT_SAMPLE_WARNS = {"MODSong", "Composer669Song", "DIGISong", "FARSong", "MEDSong", "MTMSong", "PTMSong", "SFXSong",
                    "STMSong", "STPSong", "ULTSong"}


def test_every_format_is_covered() -> None:
    assert set(FORMATS) == {spec.song_class for spec in nodmod._formats.FORMATS}


@pytest.mark.parametrize("cls_name", FORMATS)
def test_a_new_song_has_no_load_warnings(cls_name: str) -> None:
    song = getattr(nodmod, cls_name)()
    assert song.load_warnings == []
    assert song.copy().load_warnings == []


@pytest.mark.parametrize("cls_name", FORMATS)
def test_a_load_replaces_the_load_warnings(cls_name: str) -> None:
    cls = getattr(nodmod, cls_name)
    data = _generated(cls).to_bytes()
    song = cls()
    song.load_warnings.append("stale")
    song.load(io.BytesIO(data))
    assert song.load_warnings == []
    assert nodmod.load_song_from_bytes(data).load_warnings == []


@pytest.mark.parametrize("cls_name", sorted(CUT_SAMPLE_WARNS))
def test_a_cut_short_sample_is_reported(cls_name: str) -> None:
    cls = getattr(nodmod, cls_name)
    song = cls()
    song.set_sample_pcm(1, bytes(range(200)) * 4)
    data = song.to_bytes()[:-100]
    with warnings.catch_warnings():
        warnings.simplefilter("error")        # the problems go to load_warnings, not to warnings.warn
        again = cls()
        again.load(io.BytesIO(data))
    assert len(again.load_warnings) == 1
    assert again.load_warnings[0].startswith(("Sample 1 ", "Instrument 1 "))
    clean = cls()
    clean.load(io.BytesIO(song.to_bytes()))
    assert clean.load_warnings == []
