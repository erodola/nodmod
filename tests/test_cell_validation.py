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


def test_swap_channels_moves_channel_settings() -> None:
    it = ITSong()
    it.set_n_channels(4)
    it.set_default_channel_panning(0, 0)
    it.set_default_channel_volume(0, 10)
    it.set_channel_name(0, "kick")
    it.set_channel_enabled(0, False)
    it.swap_channels(0, 2)
    assert_true((it.channel_panning[2] & 0x7F, it.channel_volume[2], it.channel_names[2]) == (0, 10, "kick"), "IT")
    assert_true(not it.is_channel_enabled(2) and it.is_channel_enabled(0), "the mute moves with the channel")
    s3m = S3MSong()
    s3m.set_n_channels(4)
    s3m.set_channel_enabled(1, False)
    before = list(s3m.channel_settings)
    s3m.swap_channels(1, 3)
    assert_true(s3m.is_channel_enabled(1) and not s3m.is_channel_enabled(3), "S3M flag moves")
    assert_true(s3m.channel_settings[3] == before[1] and s3m.channel_settings[1] == before[3], "S3M settings")
    assert_raises_msg(IndexError, "Invalid channel index 9", s3m.swap_channels, 0, 9)


def test_small_api_errors_are_clear(tmp_path) -> None:
    it = ITSong()
    it.pattern_seq = [0, 3]
    assert_raises_msg(IndexError, "Order 1 names pattern 3", it.get_note, 1, 0, 0)
    for _ in range(253):
        it.add_pattern()
    assert_raises_msg(ValueError, "patterns 0-253", it.add_pattern)
    assert_raises_msg(NotImplementedError, "filter cutoff effect (set_filter_cutoff", XMSong().set_filter_cutoff, 0, 0, 0, 64)
    xm = XMSong()
    xm.new_instrument("a")
    assert_raises_msg(TypeError, "needs a ITSong source, got XMSong", ITSong().copy_instrument_from, xm, 1)
    mod = MODSong()
    mod.pattern_seq = []
    assert_raises_msg(ValueError, "at least one order", mod.save, str(tmp_path / "e.mod"))
    assert_raises_msg(TypeError, "point index", xm.get_instrument(1).set_volume_envelope, [(0, 64), (5, 0)], sustain=True)
    inst = it.new_instrument("b")
    assert_raises_msg(TypeError, "point index", it.set_volume_envelope, inst, [(0, 64), (5, 0)], sustain=True)


def test_non_module_files_are_not_reported_as_mods(tmp_path) -> None:
    from nodmod import detect_format, load_song
    path = tmp_path / "notes.txt"
    path.write_text("hello world" * 200)
    assert_true(detect_format(str(path)) is None, "a text file is no format")
    assert_raises_msg(ValueError, "unrecognized tracker module format", load_song, str(path))
    mod = tmp_path / "eight.mod"
    mod.write_bytes(bytes(1080) + b"8CHN" + bytes(100))
    assert_true(detect_format(str(mod)) == "mod", "an 8CHN tag is a MOD (unsupported, but a MOD)")


def test_names_outside_latin1_warn(tmp_path) -> None:
    for cls, ext in ((MODSong, 'mod'), (XMSong, 'xm'), (S3MSong, 's3m'), (ITSong, 'it')):
        song = cls()
        song.songname = "Café ♪"
        with pytest.warns(UserWarning, match="saved as '\\?'"):
            song.save(str(tmp_path / f"u.{ext}"))
        loaded = cls()
        loaded.load(str(tmp_path / f"u.{ext}"))
        assert_true(loaded.songname == "Café ?", f"{ext}: {loaded.songname!r}")


def test_unnamed_characters_for_lettered_commands_become_letters() -> None:
    xm = XMSong()
    xm.set_effect(0, 0, 0, chr(0xE000 + 0xF) + '06')  # XM type 15 is F
    assert_true(xm.get_note_raw(0, 0, 0).effect == 'F06', "XM type 15 is stored as F")
    s3m = S3MSong()
    s3m.set_effect(0, 0, 0, chr(0xE000 + 1) + '03')  # S3M command 1 is A
    assert_true(s3m.get_note_raw(0, 0, 0).effect == 'A03', "S3M command 1 is stored as A")
    s3m.set_effect(0, 0, 1, chr(0xE000 + 0x42) + '01')
    assert_true(s3m.get_note_raw(0, 1, 0).effect == chr(0xE042) + '01', "commands past Z stay unnamed")


def test_song_view_has_the_same_fields_in_every_format() -> None:
    mod = MODSong()
    mod.set_default_tempo(150)
    v = mod.view()
    assert_true((v.default_speed, v.default_tempo, v.restart_position, v.n_instruments) == (6, 150, 0, 0), f"MOD {v}")
    xm = XMSong()
    xm.set_default_speed(4)
    xm.set_song_restart(0)
    v = xm.view()
    assert_true((v.default_speed, v.restart_position, v.tracker) == (4, 0, xm.tracker_name.rstrip()), f"XM {v}")
    s3m = S3MSong()
    v = s3m.view()
    assert_true(v.tracker == "Scream Tracker 3.20" and v.restart_position is None, f"S3M {v}")
    it = ITSong()
    it.load_sample_from_raw([0.1] * 10, 1)
    it.set_note(0, 0, 0, 1, 'C-5')
    v = it.view()
    assert_true((v.tracker, v.n_samples, v.n_used_samples) == ("Impulse Tracker 2.14", 1, 1), f"IT {v}")


def test_playback_rows_with_cells_follow_the_played_order() -> None:
    song = XMSong()
    song.set_n_channels(2)
    song.new_instrument("a")
    song.new_instrument("b")
    song.add_pattern()
    song.add_pattern()
    song.set_sequence([1, 0, 2, 0])
    song.set_note(0, 0, 0, 1, 'C-5')   # pattern 1: instrument 1
    song.set_note(2, 0, 0, 2, 'E-5')   # pattern 2: instrument 2
    song.set_note(1, 0, 4, 0, 'D-5')   # pattern 0: a note without an instrument number
    rows = list(song.iter_playback_rows(include_cells=True))
    bare = [r.cells[0].instrument_idx for r in rows if r.pattern_idx == 0 and r.row == 4]
    assert_true(bare == [1, 2], f"the bare note plays the channel's last instrument in played order: {bare}")
    raw = [r.cells[0].instrument_idx for r in song.iter_playback_rows(include_cells=True, resolved=False)
           if r.pattern_idx == 0 and r.row == 4]
    assert_true(raw == [0, 0], "resolved=False gives the stored number")
    assert_true(all(r.cells == () for r in song.iter_playback_rows()), "no cells unless asked")


# #163: MTM and 669 names and messages, and IT messages, warn like other names do.

def _set_mtm_name(song):
    song.songname = "Café ♪"


def _set_mtm_message(song):
    song.message = "ok\nnote ♪"


def _set_669_message(song):
    song.message = "line ♪"


def _set_669_sample(song):
    song.load_sample_from_raw(bytes(8), 1, name="smp ♪")


def _set_mtm_sample(song):
    song.load_sample_from_raw(bytes(8), 1)
    song.get_sample(1).name = "smp ♪"


def _set_it_message(song):
    song.message = "hello ♪"


@pytest.mark.parametrize("cls, ext, edit", [
    ('MTMSong', 'mtm', _set_mtm_name), ('MTMSong', 'mtm', _set_mtm_message), ('MTMSong', 'mtm', _set_mtm_sample),
    ('Composer669Song', '669', _set_669_message), ('Composer669Song', '669', _set_669_sample),
    ('ITSong', 'it', _set_it_message)], ids=lambda v: getattr(v, '__name__', str(v)))
def test_more_text_outside_latin1_warns(cls, ext, edit, tmp_path) -> None:
    import nodmod
    song = getattr(nodmod, cls)()
    edit(song)
    with pytest.warns(UserWarning, match="saved as '\\?'") as record:
        song.save(str(tmp_path / f"u.{ext}"))
    assert record[0].filename == __file__        # the warning points at the caller
