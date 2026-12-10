"""set_volume_column(): named volume-column commands, saved and loaded back in XM and IT."""
from __future__ import annotations

import os

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong, load_song
from .test_helpers import assert_raises_msg, assert_true


@pytest.mark.parametrize("cls", [XMSong, ITSong])
def test_every_command_round_trips(cls, tmp_dir: str) -> None:
    song = cls()
    fmt = song.file_extension
    commands = [(name, limits[fmt]) for name, (_, limits) in cls.VOLUME_COLUMN_COMMANDS.items() if fmt in limits]
    song.set_effect(0, 0, 0, 'F03' if cls is XMSong else 'A03')
    for row, (name, top) in enumerate(commands):
        song.set_volume_column(0, 0, row, name, top if name != 'panning' else 32)
    assert_true(song.get_note_raw(0, 0, 0).effect in ('F03', 'A03'), "the effect column stays")
    path = os.path.join(tmp_dir, f"volcol.{fmt}")
    song.save(path)
    back = load_song(path)
    for row, (name, top) in enumerate(commands):
        letter = cls.VOLUME_COLUMN_COMMANDS[name][0]
        note = back.get_note_raw(0, row, 0)
        assert_true((note.vol_cmd, note.vol_val) == (letter, top if name != 'panning' else 32), f"{fmt} {name}: {note}")


def test_volume_column_limits_and_formats() -> None:
    xm, it, s3m = XMSong(), ITSong(), S3MSong()
    xm.set_volume_column(0, 0, 0, 'panning', 64)
    assert_true(xm.get_note_raw(0, 0, 0).vol_val == 60, "XM panning: 16 positions")
    assert_raises_msg(ValueError, "0-9", it.set_volume_column, 0, 0, 0, 'vibrato_depth', 10)
    assert_raises_msg(NotImplementedError, "no 'vibrato_speed'", it.set_volume_column, 0, 0, 0, 'vibrato_speed', 1)
    assert_raises_msg(ValueError, "Unknown volume-column command", xm.set_volume_column, 0, 0, 0, 'vibrato', 1)
    s3m.set_volume_column(0, 0, 0, 'volume', 20)
    assert_true(s3m.get_note_raw(0, 0, 0).volume == 20, "S3M volume")
    s3m.set_volume_column(0, 0, 0, None)
    assert_true(s3m.get_note_raw(0, 0, 0).volume == -1, "S3M cleared")
    assert_raises_msg(NotImplementedError, "no volume column", MODSong().set_volume_column, 0, 0, 0, 'volume', 1)
    xm.set_volume_column(0, 0, 0, None)
    assert_true(xm.get_note_raw(0, 0, 0).vol_cmd == '', "XM cleared")


# #159: STM, STX and 669 cells hold a volume, written and emptied like S3M's.

from nodmod import Composer669Song, DIGISong, MTMSong, OKTSong, STMSong, STXSong  # noqa: E402


@pytest.mark.parametrize("cls, top", [(STMSong, 64), (STXSong, 64), (Composer669Song, 15)])
def test_volume_only_columns_write_save_and_reload(cls, top, tmp_dir: str) -> None:
    song = cls()
    song.set_note(0, 0, 0, 1, 'C-3', volume=1)
    song.set_volume_column(0, 0, 0, 'volume', top)          # the note's volume
    song.set_volume_column(0, 1, 5, 'volume', 0)            # a volume alone
    song.set_volume_column(0, 2, 6, 'volume', 3)
    song.set_volume_column(0, 2, 6, None)
    with pytest.raises(ValueError, match=f"0-{top}"):
        song.set_volume_column(0, 0, 0, 'volume', top + 1)
    with pytest.raises(NotImplementedError, match=f"The {song.file_extension.upper()} volume column has no 'panning'"):
        song.set_volume_column(0, 0, 0, 'panning', 32)
    path = os.path.join(tmp_dir, f"volcol.{song.file_extension}")
    song.save(path)
    back = load_song(path)
    assert [back.get_note_raw(0, r, c).volume for r, c in ((0, 0), (5, 1), (6, 2))] == [top, 0, -1]


def test_a_669_note_keeps_its_volume() -> None:
    song = Composer669Song()
    song.set_note(0, 0, 0, 1, 'C-5', volume=9)
    with pytest.raises(ValueError, match="always has a volume"):
        song.set_volume_column(0, 0, 0, None)
    assert song.get_note_raw(0, 0, 0).volume == 9
    song.set_volume(0, 0, 1, 4)                             # a volume without a note can be emptied
    song.set_volume_column(0, 0, 1, None)
    assert song.get_note_raw(0, 1, 0).volume == -1


@pytest.mark.parametrize("cls", [MODSong, MTMSong, DIGISong, OKTSong])
def test_formats_without_a_volume_column_name_themselves(cls) -> None:
    name = cls().file_extension.upper()
    for args in (('volume', 1), (None,)):
        with pytest.raises(NotImplementedError, match=f"^{name} cells have no volume column"):
            cls().set_volume_column(0, 0, 0, *args)
