"""copy_row / copy_channel_data onto the same row or channel leave it as it is (#245)."""
from __future__ import annotations

import pytest

import nodmod
from nodmod import MPTMSong, load_song_from_bytes
from .test_helpers import assert_true
from .test_save_stability import _generated

_FORMATS = ["MODSong", "XMSong", "S3MSong", "ITSong", "MPTMSong", "STMSong", "STXSong", "MTMSong",
            "Composer669Song", "DIGISong", "OKTSong", "SFXSong", "PTMSong", "FARSong", "STPSong", "ULTSong",
            "IMFSong", "DBMSong", "MDLSong", "AMSSong"]


def _copies_onto_itself(song) -> None:
    song.copy_row(0, 0, 0, 0)               # row 0 holds a note on channel 0
    song.copy_row(0, 4, 0, 4)               # row 4 one on channel 1
    song.copy_channel_data(0, 0, 0, 0)
    song.copy_channel_data(0, 1, 0, 1)


@pytest.mark.parametrize("cls_name", _FORMATS)
def test_copy_onto_itself_keeps_the_cells(cls_name: str) -> None:
    song = _generated(getattr(nodmod, cls_name))
    before = song.copy()
    data = song.to_bytes()
    _copies_onto_itself(song)
    assert_true(song.diff(before) == [], "the row and the channel are unchanged")
    assert_true(song.to_bytes() == data, "the same bytes")


@pytest.mark.parametrize("cls_name", _FORMATS)
def test_copy_onto_itself_in_a_loaded_pattern(cls_name: str) -> None:
    """A loaded pattern whose grid is not built keeps its cells, and stays unbuilt."""
    data = _generated(getattr(nodmod, cls_name)).to_bytes()
    song = load_song_from_bytes(data)
    pat = song.patterns[song.pattern_seq[0]]
    lazy = pat._stored_cells() is not None
    _copies_onto_itself(song)
    assert_true(song.to_bytes() == data, "the same bytes")
    assert_true(song.diff(load_song_from_bytes(data)) == [], "the same cells")
    if lazy:
        assert_true(pat._stored_cells() is not None, "the grid is still not built")


@pytest.mark.parametrize("cls_name", ["MODSong", "XMSong", "ITSong", "AMSSong"])
def test_copy_from_another_order_playing_the_same_pattern(cls_name: str) -> None:
    song = _generated(getattr(nodmod, cls_name))
    song.add_to_sequence(song.pattern_seq[0])        # orders 0 and 1 play the same pattern
    before = song.copy()
    song.copy_row(1, 0, 0, 0)
    song.copy_channel_data(0, 1, 1, 1)
    assert_true(song.diff(before) == [], "the row and the channel are unchanged")


def test_copies_to_other_rows_and_channels_still_replace_them() -> None:
    song = _generated(nodmod.XMSong)
    song.copy_row(0, 0, 0, 4)                         # row 4's note on channel 1 goes, channel 0 gets row 0's
    assert_true(song.get_note(0, 4, 0, resolved=False).period == "C-5" and song.get_note(0, 4, 1, resolved=False).is_empty(), "row replaced")
    song.copy_channel_data(0, 0, 0, 1)
    assert_true(song.get_note(0, 0, 1, resolved=False).period == "C-5" and song.get_note(0, 4, 1, resolved=False).period == "C-5",
                "channel replaced")


def test_mptm_parameter_control_events_stay() -> None:
    song = MPTMSong()
    events = {(3, 1): object(), (10, 2): object()}
    song.patterns[0]._mptm_pc = dict(events)
    song.copy_row(0, 3, 0, 3)
    song.copy_channel_data(0, 2, 0, 2)
    assert_true(song.patterns[0]._mptm_pc == events, "the events stay where they are")
