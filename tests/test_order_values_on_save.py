"""Every format: save() refuses an order its file cannot store, naming the order and the patterns orders name (#291)."""
from __future__ import annotations

import re

import pytest

import nodmod

# Last legal index in a new song. AMF, DSM, PSM and MTM require patterns to exist.
TOP = {"AMFSong": 0, "DSMSong": 0, "GDMSong": 253, "PSMSong": 0,
       "DTMSong": 0, "DSymSong": 0, "GTKSong": 0, "GT2Song": 0,
       "AMSSong": 0xFFFF, "Composer669Song": 127, "DBMSong": 0xFFFD, "DIGISong": 255, "FARSong": 253,
       "IMFSong": 254, "ITSong": 253, "MDLSong": 255, "MEDSong": 255, "MPTMSong": 3999, "MODSong": 255,
       "MTMSong": 0, "OKTSong": 253, "PTMSong": 127, "S3MSong": 253, "SFXSong": 255, "STMSong": 63,
       "STPSong": 255, "STXSong": 63, "ULTSong": 253, "XMSong": 255}


def test_every_format_is_covered() -> None:
    assert sorted(TOP) == sorted(n for n in nodmod.__all__ if n.endswith("Song") and n != "Song")


def _song(cls_name: str):
    song = getattr(nodmod, cls_name)()
    if not song.patterns:
        song.add_pattern()
    return song


@pytest.mark.parametrize("cls_name", sorted(TOP))
@pytest.mark.parametrize("which", ["negative", "past the top"])
def test_an_order_the_file_cannot_store_is_named(cls_name: str, which: str) -> None:
    top = TOP[cls_name]
    bad = -1 if which == "negative" else top + 1
    song = _song(cls_name)
    song.pattern_seq = [0, bad]
    with pytest.raises(ValueError) as info:
        song.to_bytes()
    message = str(info.value)
    assert re.search(rf"\b[Oo]rder 1 names (pattern|block) {bad}, which cannot be saved: .*\b0-{top}\b", message), message


@pytest.mark.parametrize("bad", [254, 255])
def test_s3m_orders_name_patterns_0_to_253(bad: int) -> None:
    """254 and 255 are the +++ and --- markers in an S3M order list: 255 would end the reloaded song there."""
    song = nodmod.S3MSong()
    song.pattern_seq = [0, bad, 0]
    with pytest.raises(ValueError, match=rf"Order 1 names pattern {bad}, .*S3M orders name patterns 0-253 \(254 and 255"):
        song.to_bytes()


def test_xm_order_list_holds_256_orders() -> None:
    """The XM order table holds 256 entries: a longer order list saved a file that did not load."""
    song = nodmod.XMSong()
    song.pattern_seq = [0] * 256
    assert len(nodmod.load_song_from_bytes(song.to_bytes()).pattern_seq) == 256
    song.pattern_seq = [0] * 257
    with pytest.raises(ValueError, match=r"Pattern sequence too long \(257\)\. XM supports up to 256 orders"):
        song.to_bytes()


@pytest.mark.parametrize("cls_name", ["DBMSong", "MPTMSong"])
def test_multi_sequence_formats_name_the_sequence(cls_name: str) -> None:
    song = _song(cls_name)
    song.add_sequence()
    song.select_sequence(1)
    song.pattern_seq = [0, -1]
    with pytest.raises(ValueError, match=r"^(Song|Sequence) 1: order 1 names pattern -1, which cannot be saved"):
        song.to_bytes()
