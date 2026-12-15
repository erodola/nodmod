"""Scream Tracker 2 (STM) modules (#56)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from nodmod import STMSong, load_song, probe_file
from nodmod.playback import st2_tempo
from .test_helpers import assert_true


def _rows(song):
    return [(r.sequence_idx, r.row) for r in song.iter_playback_rows()]


def _two_patterns() -> STMSong:
    song = STMSong()
    song.add_pattern()
    song.pattern_seq = [0, 1, 0]
    return song


def test_new_song_round_trip(tmp_dir: str) -> None:
    song = STMSong()
    smp = song.load_sample_from_raw(bytes(range(0, 200, 2)), 1)
    song.get_sample(smp).repeat_point, song.get_sample(smp).repeat_len = 10, 40
    song.get_sample(smp).name = "bass.smp"
    song.set_note(0, 0, 0, smp, 'C-4')
    song.set_volume(0, 0, 0, 40)
    song.set_note(0, 3, 5, smp, 'B-5', 'H48')
    song.songname = "test song"
    out = os.path.join(tmp_dir, "a.stm")
    song.save(out)
    assert_true(probe_file(out).detected_format == 'stm' and probe_file(out).supported, "probed")
    back = load_song(out)
    assert_true(isinstance(back, STMSong) and song.diff(back) == [], f"same song: {song.diff(back)}")
    again = os.path.join(tmp_dir, "b.stm")
    back.save(again)
    assert_true(Path(out).read_bytes() == Path(again).read_bytes(), "saving nodmod's file again gives the same bytes")


def test_speed_and_tick_length() -> None:
    song = STMSong()
    assert_true(song.default_speed == 6 and song.default_tempo == st2_tempo(0x60), "A60 by default")
    song.set_effect(0, 0, 0, 'A4F')        # speed 4, a shorter-than-default tick
    row = next(song.iter_playback_rows())
    assert_true(row.speed == 4 and abs(row.tempo - st2_tempo(0x4F)) < 1e-9, "Axy sets both")
    assert_true(abs(row.end_sec - 4 * 2.5 / st2_tempo(0x4F)) < 1e-9, "row length")
    song.set_effect(0, 1, 1, 'A00')        # no effect memory: A00 does nothing
    rows = list(song.iter_playback_rows())
    assert_true(rows[1].speed == 4, "A00 ignored")
    with pytest.raises(NotImplementedError, match="no tempo command"):
        song.set_tempo(0, 0, 2, 140)
    with pytest.raises(NotImplementedError):
        song.scale_tempo(1.1)


def test_old_versions_store_decimal_digits(tmp_dir: str) -> None:
    song = STMSong()
    song.version_minor = 10
    song.set_speed(0, 0, 0, 4)
    assert_true(song.get_note_raw(0, 0, 0).effect == 'A28', "40 decimal = 0x28")
    assert_true(next(song.iter_playback_rows()).speed == 4, "read as 0x40")
    song.tempo_byte = 30                   # decimal 30: speed 3
    assert_true(song.default_speed == 3, "header byte too")
    song.set_default_speed(5)
    assert_true(song.tempo_byte == 50, "stored as decimal")


def test_position_jump_waits_for_the_end_of_the_pattern() -> None:
    song = _two_patterns()
    song.set_effect(0, 0, 10, 'B02')       # order 2 after this pattern: no jump at row 10
    rows = _rows(song)
    assert_true(rows[11] == (0, 11) and rows[64] == (2, 0), "B jumps when the pattern ends")
    song = _two_patterns()
    song.set_effect(0, 0, 10, 'B02')
    song.set_effect(0, 1, 20, 'C00')       # B + C00: the jump happens at the break
    rows = _rows(song)
    assert_true(rows[20] == (0, 20) and rows[21] == (2, 0), "jump at the break")
    song = _two_patterns()
    song.set_effect(0, 0, 3, 'C16')        # break: OpenMPT reads the row as (0x10 * 10 + 6) & 255
    assert_true(_rows(song)[4] == (1, 0), "row 166 is past the pattern: row 0")


def test_stm_limits() -> None:
    song = STMSong()
    with pytest.raises(NotImplementedError):
        song.add_channel()
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 1, 'C-6')
    with pytest.raises(ValueError):
        song.set_effect(0, 0, 0, 'T80')
    with pytest.raises(ValueError):
        song.set_sample_pcm(1, bytes(4), sample_width=2)
    with pytest.raises(ValueError):
        song.add_pattern(32)
    assert_true(song.is_channel_enabled(3), "channels are always on")


def test_stx_files_are_named(tmp_dir: str) -> None:
    data = bytearray(1300)
    data[20:28] = b'!Scream!'
    data[60:64] = b'SCRM'                  # Scream Tracker Music Interface Kit
    path = os.path.join(tmp_dir, "x.stm")
    with open(path, 'wb') as handle:
        handle.write(data)
    with pytest.raises(NotImplementedError, match="STX"):
        load_song(path)


@pytest.mark.parametrize('where, value', [('order', 64), ('order', 129), ('sample', 7)])
def test_probe_refuses_what_load_refuses(where, value) -> None:
    # v1.3.1 audit: orders past 63 and a sample header whose byte 12 is not 0 or 46 made load refuse
    # the file, while probe_file said supported: the header check refuses them now, for both.
    from nodmod import load_song_from_bytes, probe_bytes
    from nodmod.stmsong import stm_header_problem
    data = bytearray(STMSong().to_bytes())
    assert data[31] == 21 and probe_bytes(bytes(data), filename='a.stm').supported
    if where == 'order':
        data[48 + 31 * 32 + 100] = value
    else:
        data[48 + 2 * 32 + 12] = value
    assert stm_header_problem(bytes(data)) is not None
    assert not probe_bytes(bytes(data), filename='a.stm').supported
    with pytest.raises((NotImplementedError, ValueError)):
        load_song_from_bytes(bytes(data), filename='a.stm')
