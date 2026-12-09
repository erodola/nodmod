from __future__ import annotations

import pytest

from nodmod import MODSong, XMSong
from nodmod.types import XMNote


def test_mod_write_and_get_note():
    song = MODSong()
    song.set_note(0, 0, 0, 1, "C-4", "F06")
    note = song.get_note(0, 0, 0)
    assert note.instrument_idx == 1
    assert note.period == "C-4"
    assert note.effect == "F06"


def test_xm_write_and_get_note_with_volume():
    song = XMSong()
    song.add_pattern(n_rows=64)
    song.set_note(0, 0, 0, 1, "C-4", "F06", vol_cmd="v", vol_val=40)
    note = song.get_note(0, 0, 0)
    assert isinstance(note, XMNote)
    assert note.instrument_idx == 1
    assert note.period == "C-4"
    assert note.effect == "F06"
    assert note.vol_cmd == "v"
    assert note.vol_val == 40


def test_xm_write_preserves_volume_when_not_specified():
    song = XMSong()
    song.add_pattern(n_rows=64)
    song.set_note(0, 0, 0, 1, "C-4", "F06", vol_cmd="v", vol_val=40)
    song.set_note(0, 0, 0, 1, "D-4", "F06")
    note = song.get_note(0, 0, 0)
    assert note.period == "D-4"
    assert note.vol_cmd == "v"
    assert note.vol_val == 40


def main() -> int:
    test_mod_write_and_get_note()
    test_xm_write_and_get_note_with_volume()
    test_xm_write_preserves_volume_when_not_specified()
    print("OK: note editing tests passed")
    return 0


if __name__ == "__main__":
    rc = main()
    if rc == 0:
        print("OK: test_note_editing.py")
    raise SystemExit(rc)


@pytest.mark.parametrize("cls", ["S3MSong", "STXSong", "ITSong", "XMSong", "MODSong", "Song"])
def test_transpose_note_covers_octaves_0_to_9(cls) -> None:
    """S3M and STX hold C-0 to B-9 like IT; transpose_note no longer stops at octaves 1-8 (#95)."""
    import nodmod
    helper = getattr(nodmod, cls)
    assert helper.transpose_note('C-0', 1) == 'C#0' and helper.transpose_note('A-8', 5) == 'D-9'
    assert helper.transpose_note('c-4', -48) == 'C-0' and helper.transpose_note('B-9', -1) == 'A#9'
    assert helper.transpose_note('off', 3) == 'off' and helper.transpose_note('', 3) == ''
    with pytest.raises((IndexError, ValueError)):
        helper.transpose_note('B-9', 1)
    with pytest.raises((IndexError, ValueError)):
        helper.transpose_note('C-0', -1)


def test_note_in_range_takes_octaves_0_to_9() -> None:
    from nodmod import Song
    assert Song.note_in_range('C-0', 'C-0', 'B-9') and Song.note_in_range('B-9', 'C-0', 'B-9')
    assert not Song.note_in_range('C-0', 'C-1', 'B-8')
    assert Song.note_in_range('C-1', 0, 95) and not Song.note_in_range('C-0', 0, 95)   # integers: note_to_index's
    with pytest.raises(ValueError):
        Song.note_in_range('H-4', 'C-0', 'B-9')
