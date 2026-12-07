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
