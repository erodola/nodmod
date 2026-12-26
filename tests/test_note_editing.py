from __future__ import annotations

import pytest

from nodmod import DIGISong, MODSong, SFXSong, XMSong, load_song_from_bytes
from nodmod.types import XMNote


@pytest.mark.parametrize("cls", [MODSong, DIGISong, SFXSong])
@pytest.mark.parametrize("pitch", ["C-５", "C-٥", "C-²"])
def test_non_ascii_octaves_cannot_leave_unsavable_cells(cls, pitch):
    song = cls()
    before = song.to_bytes()
    with pytest.raises(ValueError, match="note"):
        song.set_note(0, 0, 0, 1, pitch)
    assert song.to_bytes() == before


@pytest.mark.parametrize("cmd,value", [
    ("v", 3.2), ("v", "3"), ("v", True), ("v", 65), ("v", -2), ("v", -1),
    ("z", 1), ("d", 16), ("g", -1), ("p", 65), ("", 5),
])
def test_xm_rejects_bad_volume_before_changing_note(cmd, value):
    song = XMSong()
    song.set_note(0, 0, 0, 1, "C-4", "F06", "v", 20)
    before = song.to_bytes()
    with pytest.raises((TypeError, ValueError), match="volume-column"):
        song.set_note(0, 0, 0, 1, "C-5", vol_cmd=cmd, vol_val=value)
    assert song.to_bytes() == before


def test_xm_volume_edits_keep_the_omitted_field_and_survive_reload():
    song = XMSong()
    song.set_note(0, 0, 0, 1, "C-4", "F06", "v", 20)
    song.set_note(0, 0, 0, 1, "C-5", vol_val=12)
    song.set_note(0, 0, 0, 1, "C-5", vol_cmd="d")
    cell = load_song_from_bytes(song.to_bytes()).get_note_raw(0, 0, 0)
    assert (cell.vol_cmd, cell.vol_val, cell.effect) == ("d", 12, "F06")
    song.set_note(0, 0, 0, 1, "C-5", vol_cmd="")
    assert song.get_note_raw(0, 0, 0).vol_val == -1


@pytest.mark.parametrize("cmd", list("vdcbauhplrg"))
def test_xm_volume_column_limits_round_trip(cmd):
    song = XMSong()
    limit = 64 if cmd in ("v", "p") else 15
    for row, value in enumerate((0, limit)):
        song.set_note(0, 0, row, 1, "C-4", vol_cmd=cmd, vol_val=value)
    saved = song.to_bytes()
    restored = load_song_from_bytes(saved)
    for row, expected in enumerate((0, 60 if cmd == "p" else limit)):
        for s in (song, restored):
            cell = s.get_note_raw(0, row, 0)
            assert (cell.vol_cmd, cell.vol_val) == (cmd, expected)
    assert restored.to_bytes() == saved


def test_xm_invalid_raw_volume_does_not_change_command_on_save():
    song = XMSong()
    song.set_note(0, 1, 2, 1, "C-4", vol_cmd="d", vol_val=15)
    song.patterns[0].data[1][2].vol_val = 16
    with pytest.raises(ValueError, match="Pattern 0, row 2, channel 1: Invalid XM volume-column"):
        song.to_bytes()


def test_xm_implicit_playback_has_no_stored_order():
    song = XMSong()
    song.set_sequence([])
    for s in (song, load_song_from_bytes(song.to_bytes())):
        rows = list(s.iter_playback_rows(include_cells=True))
        assert len(rows) == 64 and rows[-1].end_seconds == pytest.approx(7.68)
        assert all(r.pattern_idx == 0 and r.sequence_idx is None for r in rows)
        assert all(c.sequence_idx is None for r in rows for c in r.cells)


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
