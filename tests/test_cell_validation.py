"""Notes, effects and sample numbers are checked when written, and saved files keep every effect."""
from __future__ import annotations

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong
from .test_helpers import assert_raises_msg, assert_true

FORMATS = {
    'mod': (MODSong, 'F06', 'Z06', 'C-9', 32),
    'xm': (XMSong, 'F06', '!06', 'C-9', 129),
    's3m': (S3MSong, 'A06', '106', 'C-X', 100),
    'it': (ITSong, 'A06', '106', 'H-5', 256),
}


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_set_effect_and_set_note_check_their_arguments(fmt: str) -> None:
    cls, good, bad_effect, bad_note, bad_number = FORMATS[fmt]
    song = cls()
    song.set_effect(0, channel=0, row=0, effect=good.lower())
    assert_true(song.get_note_raw(0, 0, 0).effect == good, "effects are stored in upper case")
    for args, message in (
        (('set_effect', 0, 0, 1, bad_effect), f"Invalid {fmt.upper()} effect {bad_effect!r}"),
        (('set_effect', 0, 0, 1, 'F0'), "two hex digits"),
        (('set_effect', 0, 0, 1, 'FXY'), "two hex digits"),
        (('set_note', 0, 0, 1, 1, bad_note), f"Invalid {fmt.upper()} note {bad_note!r}"),
        (('set_note', 0, 0, 1, bad_number, 'C-5'), f"number {bad_number}"),
    ):
        method, *rest = args
        assert_raises_msg(ValueError, message, getattr(song, method), *rest)
    song.set_note(0, 0, 2, 1, 'c#5' if fmt != 'mod' else 'c#4')
    assert_true(song.get_note_raw(0, 2, 0).period in ('C#5', 'C#4'), "notes are stored in upper case")


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_save_names_the_cell_it_cannot_write(fmt: str, tmp_path) -> None:
    cls, _, bad_effect, _, _ = FORMATS[fmt]
    song = cls()
    song.patterns[0].data[1][3].effect = bad_effect  # direct edits skip the checks
    assert_raises_msg(ValueError, "Pattern 0, row 3, channel 1", song.save, str(tmp_path / f"bad.{fmt}"))


def test_xm_keeps_every_effect_type(tmp_path) -> None:
    song = XMSong()
    song.new_instrument("x")  # (OpenMPT reads the last pattern only when something follows it)
    letters = 'IJMNOQSUVWYZ'  # types FT2 does not use, written by other trackers
    for row, letter in enumerate(letters):
        song.set_effect(0, channel=0, row=row, effect=f"{letter}12")
    song.patterns[0].data[1][0].effect = chr(0xE000 + 0x24) + '34'  # type 36, past Z
    path = tmp_path / "types.xm"
    song.save(str(path))
    loaded = XMSong()
    loaded.load(str(path))
    assert_true([loaded.get_note_raw(0, r, 0).effect for r in range(len(letters))] == [f"{x}12" for x in letters],
                "letters I-Z load back")
    assert_true(loaded.get_note_raw(0, 0, 1).effect == chr(0xE024) + '34', "types past Z load back")


def test_s3m_keeps_commands_past_z_and_plays_them_as_openmpt(tmp_path) -> None:
    song = S3MSong()
    song.set_n_channels(4)
    song.add_pattern()
    song.patterns[0].data[0][3].effect = chr(0xE000 + 0x42) + '01'  # byte 0x42 plays as B (jump to order 1)
    path = tmp_path / "past_z.s3m"
    song.save(str(path))
    loaded = S3MSong()
    loaded.load(str(path))
    assert_true(loaded.get_note_raw(0, 3, 0).effect == chr(0xE042) + '01', "command 0x42 loads back")
    rows = list(loaded.iter_playback_rows())
    assert_true([(r.sequence_idx, r.row) for r in rows[3:5]] == [(0, 3), (1, 0)], "it acts as Bxx")


def test_copy_pattern_from_checks_format_and_channels() -> None:
    src = XMSong()
    src.set_n_channels(8)
    src.set_note(0, 2, 0, 1, 'C-5')
    dst = XMSong()
    dst.set_n_channels(4)
    idx = dst.copy_pattern_from(src, 0)
    assert_true(dst.patterns[idx].n_channels == 4 and dst.patterns[idx].data[2][0].period == 'C-5', "fits 4 channels")
    src.set_note(0, 6, 0, 1, 'C-5')
    assert_raises_msg(ValueError, "notes on channels 4-7", dst.copy_pattern_from, src, 0)
    wide = XMSong()
    wide.set_n_channels(12)
    idx = wide.copy_pattern_from(src, 0)
    assert_true(len(wide.patterns[idx].data) == 12 and wide.patterns[idx].data[11][0].is_empty(), "padded")
    assert_raises_msg(TypeError, "needs a MODSong source, got XMSong", MODSong().copy_pattern_from, src, 0)
