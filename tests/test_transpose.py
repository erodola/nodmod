"""song.transpose(): each stored pattern once, filters, range handling."""
from __future__ import annotations

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong
from .test_helpers import assert_raises_msg, assert_true


def _song(cls):
    song = cls()
    if cls is not MODSong:
        song.set_n_channels(4)
    song.add_pattern()
    song.set_sequence([0, 1, 0])
    song.set_note(0, 0, 0, 1, 'C-5', effect='A' + '01' if cls in (S3MSong, ITSong) else 'F03')
    song.set_note(0, 1, 2, 2, 'E-5')
    song.set_note(1, 0, 0, 1, 'G-4')
    song.set_note(1, 0, 1, 1, 'off' if cls is not MODSong else '')
    return song


@pytest.mark.parametrize("cls", [MODSong, XMSong, S3MSong, ITSong])
def test_transpose_changes_each_pattern_once(cls) -> None:
    song = _song(cls)
    effect = song.get_note_raw(0, 0, 0).effect
    assert_true(song.transpose(3) == 3, "three notes, although pattern 0 is played twice")
    assert_true(song.get_note_raw(0, 0, 0).period == 'D#5' and song.get_note_raw(2, 0, 0).period == 'D#5', "C-5 -> D#5")
    assert_true(song.get_note_raw(1, 0, 0).period == 'A#4', "G-4 -> A#4")
    assert_true(song.get_note_raw(0, 0, 0).effect == effect, "effects stay")
    if cls is not MODSong:
        assert_true(song.get_note_raw(1, 1, 0).period == 'off', "note off stays")


@pytest.mark.parametrize("selection", [
    {"channels": [0, -1]}, {"rows": [0, -1]}, {"rows": range(-1, 2)}, {"instruments": [1, -1]},
])
def test_negative_transpose_selectors_fail_before_any_edits(selection):
    song = _song(XMSong)
    before = song.to_bytes()
    with pytest.raises(IndexError):
        song.transpose(-1, **selection)
    assert song.to_bytes() == before


def test_transpose_filters() -> None:
    song = _song(XMSong)
    assert_true(song.transpose(-12, sequence_idx=1) == 1 and song.get_note_raw(1, 0, 0).period == 'G-3', "one position")
    assert_true(song.transpose(1, channels=[1]) == 1 and song.get_note_raw(0, 2, 1).period == 'F-5', "one channel")
    assert_true(song.transpose(1, rows=range(1, 64)) == 1, "rows")
    song.set_note(0, 0, 8, 0, 'C-5')  # no instrument number: plays instrument 1 (channel memory)
    assert_true(song.transpose(2, instruments=[1]) == 3, "two numbered notes, and the bare note counts as instrument 1")
    assert_true(song.get_note_raw(0, 8, 0).period == 'D-5', "bare note moved")


def test_transpose_out_of_range() -> None:
    song = MODSong()
    song.set_note(0, 0, 0, 1, 'B-8')
    song.set_note(0, 0, 1, 1, 'C-5')
    assert_raises_msg(ValueError, "leaves the MOD range C-2 to B-8", song.transpose, 1)
    assert_true(song.get_note_raw(0, 1, 0).period == 'C-5', "nothing changed")
    assert_true(song.transpose(1, out_of_range='skip') == 1 and song.get_note_raw(0, 0, 0).period == 'B-8', "skip")
    assert_true(song.transpose(5, out_of_range='clamp') == 2 and song.get_note_raw(0, 0, 0).period == 'B-8', "clamp")
