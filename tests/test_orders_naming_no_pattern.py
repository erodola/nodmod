"""Every format: calls on an order naming pattern -1, or one the song does not have, raise IndexError rather than
reach the last pattern (#289). A resize to the rows a pattern has keeps a loaded pattern unbuilt (#289)."""
from __future__ import annotations

import pytest

import nodmod
from nodmod import load_song_from_bytes

from .test_memory_io import FORMATS
from .test_save_stability import _generated


def _calls(song, rows: int) -> dict:
    return {
        "resize_pattern": lambda: song.resize_pattern(1, rows),
        "get_note_raw": lambda: song.get_note_raw(1, 0, 0),
        "get_note": lambda: song.get_note(1, 0, 0),
        "set_effect": lambda: song.set_effect(1, 0, 0, ""),
        "clear_note": lambda: song.clear_note(1, 0, 0),
        "clear_pattern": lambda: song.clear_pattern(1),
        "insert_pattern": lambda: song.insert_pattern(1),
        "duplicate_pattern": lambda: song.duplicate_pattern(1),
    }


@pytest.mark.parametrize("order", [-1, 7])
@pytest.mark.parametrize("cls_name", FORMATS)
def test_calls_on_an_order_naming_no_pattern_raise(cls_name: str, order: int) -> None:
    song = getattr(nodmod, cls_name)()
    while len(song.patterns) < 2:
        song.add_pattern()
    song.pattern_seq = [0, order]
    last = song.patterns[-1]
    rows = last.n_rows
    for name, call in _calls(song, rows).items():
        with pytest.raises(IndexError, match=f"Order 1 names pattern {order}, which the song does not have"):
            call()
        assert len(song.patterns) == 2 and song.pattern_seq == [0, order], name
    if cls_name not in ("MODSong", "SFXSong", "DIGISong", "MTMSong", "S3MSong", "STMSong", "STXSong",
                        "Composer669Song", "PTMSong", "ULTSong"):         # (formats with patterns of any length)
        with pytest.raises(IndexError):
            song.resize_pattern(1, 16)
    assert last.n_rows == rows and all(len(column) == rows for column in last.data)


@pytest.mark.parametrize("cls_name", FORMATS)
def test_a_resize_to_the_rows_a_pattern_has_keeps_it_unbuilt(cls_name: str) -> None:
    data = _generated(getattr(nodmod, cls_name)).to_bytes()
    song = load_song_from_bytes(data)
    built = [pat._stored_cells() is None for pat in song.patterns]
    for i, pattern_idx in enumerate(song.pattern_seq):
        song.resize_pattern(i, song.patterns[pattern_idx].n_rows)
    assert [pat._stored_cells() is None for pat in song.patterns] == built and song.to_bytes() == data
