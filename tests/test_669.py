"""Composer 669 / UNIS 669 modules (#57)."""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from nodmod import Composer669Song, S3MSong, load_song, load_song_from_bytes, probe_file
from .test_helpers import assert_true

TICK = 2.5 / 78


def _rows(song):
    return [(r.sequence_idx, r.row, r.speed) for r in song.iter_playback_rows()]


def _new_song() -> Composer669Song:
    song = Composer669Song()
    song.load_sample_from_raw(bytes(range(0, 200, 2)), 1)
    return song


def test_new_song_round_trip(tmp_dir: str) -> None:
    song = _new_song()
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len = 10, 40
    smp.name = "bass.smp"
    song.load_sample_from_raw(bytes(50), 1, sample_idx=2)
    with pytest.raises(ValueError, match="8-bit"):
        song.load_sample_from_raw(bytes(50), 2)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_note(0, 3, 5, 2, 'D#8', 'E05', volume=7)
    song.set_volume(0, 4, 6, 3)                        # a volume alone
    song.message = "test song\nsecond line"
    song.set_pattern_speed(0, 5)
    song.set_break_row(0, 31)
    out = os.path.join(tmp_dir, "a.669")
    song.save(out)
    assert_true(probe_file(out).detected_format == '669' and probe_file(out).supported, "probed")
    back = load_song(out)
    assert_true(isinstance(back, Composer669Song) and song.diff(back) == [], f"same song: {song.diff(back)}")
    assert_true(back.songname == "test song" and back.get_note_raw(0, 0, 0).volume == 15, "title, default volume")
    assert_true(back.get_sample(2).repeat_len == 0 and back.get_pattern_speed(0) == 5
                and back.get_break_row(0) == 31, "loops, speed and break row")
    data = Path(out).read_bytes()
    assert_true(struct.unpack_from('<3I', data, 497 + 25 + 13) == (50, 0, 0xFFFFF), "no loop as 669 writes it")
    again = os.path.join(tmp_dir, "b.669")
    back.save(again)
    assert_true(data == Path(again).read_bytes(), "saving nodmod's file again gives the same bytes")


def test_pattern_speed_and_break_row() -> None:
    song = _new_song()
    song.add_pattern()
    song.set_pattern_speed(0, 3)
    song.set_break_row(0, 15)
    rows = _rows(song)
    assert_true(len(rows) == 16 + 64 and rows[15] == (0, 15, 3) and rows[16] == (1, 0, 4), "break, then speed 4")
    assert_true(song.get_effective_row_count(0) == 16, "row count")
    assert_true(abs(song.get_song_duration() - (16 * 3 + 64 * 4) * TICK) < 1e-9, "fixed tick length")
    song.set_effect(1, 2, 10, 'F06')
    assert_true(_rows(song)[16 + 11][2] == 6, "F0x sets the speed")
    with pytest.raises(NotImplementedError, match="fixed tempo"):
        song.set_tempo(0, 0, 0, 125)
    with pytest.raises(NotImplementedError, match="set_break_row"):
        song.set_pattern_break(0, 0, 0, 0)
    with pytest.raises(NotImplementedError):
        song.scale_tempo(1.1)
    with pytest.raises(ValueError):
        song.set_pattern_speed(0, 16)


def test_openmpt_places_speed_and_break_in_free_channels() -> None:
    song = _new_song()
    song.add_pattern()
    song.set_pattern_speed(0, 3)
    song.set_pattern_speed(1, 5)
    song.set_effect(1, 7, 0, 'F00')                  # row 0 has a speed command: the pattern speed is not written
    assert_true(_rows(song)[64][2] == 3, "F00 on row 0 keeps the previous speed")
    song.set_effect(1, 7, 0, '')
    for ch in range(8):
        song.set_effect(0, ch, 0, 'A01')             # row 0 full: the speed goes to row 1
    rows = _rows(song)
    assert_true(rows[0][2] == 4 and rows[1][2] == 3, "speed written on the next row")
    song.set_break_row(0, 0)
    song.set_effect(0, 0, 0, '')                     # one free channel on row 0: the break takes it
    rows = _rows(song)
    assert_true(rows[1] == (1, 0, 5) and rows[0][2] == 4, "break on row 0, speed pushed past the end")


def test_balance_slide_repeats_until_the_next_note() -> None:
    song = Composer669Song()
    song.signature = 'JN'
    song.set_break_row(0, 1)
    for ch in range(8):
        song.set_effect(0, ch, 0, 'G00')
    song.set_effect(0, 0, 0, '')                     # only channel 0 is free on row 0...
    song.set_effect(0, 0, 0, 'A01')                  # ...not any more
    song.set_effect(0, 0, 1, 'A01')                  # row 1: the G00s carry over to channels 1-7, A01 fills 0
    rows = _rows(song)
    assert_true(len(rows) == 3, f"row 1 full: the break moves to row 2 ({len(rows)} rows)")
    song.set_effect(0, 5, 1, 'G02')                  # G02 does nothing, and channel 5 is free on row 1
    rows = _rows(song)
    assert_true(len(rows) == 2, "the break is written once a channel is free")


def test_cell_rules(tmp_dir: str) -> None:
    song = _new_song()
    with pytest.raises(ValueError, match="sample number"):
        song.set_note(0, 0, 0, 0, 'C-5')
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 1, 'E-8')               # above D#8
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 1, 'C-5', volume=16)
    with pytest.raises(ValueError, match="one hex digit"):
        song.set_effect(0, 0, 0, 'F10')
    with pytest.raises(ValueError):
        song.set_effect(0, 0, 0, 'P0F')
    with pytest.raises(ValueError):
        song.set_volume(0, 0, 0, 16)
    song.load_sample_from_raw(bytes(10), 1, sample_idx=40)
    with pytest.raises(ValueError, match="D#8 only with samples 1-32"):
        song.set_note(0, 0, 0, 40, 'D#8')                  # refused on edit (#161)...
    song.set_note(0, 0, 0, 32, 'D#8')
    song.get_note_raw(0, 0, 0).instrument_idx = 40         # ...and on save, if set directly
    with pytest.raises(ValueError, match="D#8"):
        song.save(os.path.join(tmp_dir, "x.669"))
    with pytest.raises(NotImplementedError):
        song.add_channel()
    with pytest.raises(NotImplementedError):
        song.set_sample_volume(1, 30)
    song.songname = "a" * 36
    with pytest.raises(ValueError):
        song.songname = "a" * 37


def test_ignored_bytes_and_order_list_are_kept(tmp_dir: str) -> None:
    song = _new_song()
    song.add_pattern()
    song.set_note(0, 1, 1, 1, 'C-4', volume=9)
    out = os.path.join(tmp_dir, "a.669")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    patterns = 497 + 25
    data[patterns + 3 * 2 + 1] = 0x5A                # an empty cell's ignored second byte
    data[patterns + 3 * 3] = 0xFE
    data[patterns + 3 * 3 + 1] = 0x37                # a volume-only cell: the sample nibble is ignored
    data[113:116] = bytes([1, 0xFE, 0])              # orders 1, skip, 0
    data[112] = 2                                    # restart at order 2
    data[241 + 2] = 4                                # OpenMPT pairs order 2 with speed entry 2
    src = os.path.join(tmp_dir, "b.669")
    Path(src).write_bytes(bytes(data))
    song = load_song(src)
    assert_true(song.pattern_seq == [1, 0] and song.get_note_raw(1, 0, 3).volume == 7, "loaded")
    assert_true(song.get_restart_position() == 2 and [r.sequence_idx for r in song.iter_playback_rows()][64] == 1,
                "skip marker")
    again = os.path.join(tmp_dir, "c.669")
    song.save(again)
    assert_true(Path(again).read_bytes() == bytes(data), "ignored bytes and skip markers saved back")


def test_scale_volume_stops_at_15() -> None:
    song = _new_song()
    song.load_sample_from_raw(bytes(10), 1, sample_idx=2)
    song.set_note(0, 0, 0, 1, 'C-5', volume=8)
    song.set_volume(0, 0, 1, 12)                     # volume alone: still sample 1 on this channel
    song.set_note(0, 1, 0, 2, 'C-5', volume=8)
    notes = song.scale_volume(1.5, sample=1)
    assert_true([song.get_note_raw(0, r, c).volume for r, c in ((0, 0), (1, 0), (0, 1))] == [12, 15, 8],
                "scaled, capped, other sample untouched")
    assert_true(len(notes) == 1 and "15" in notes[0], f"one note on the cap: {notes}")
    assert_true(song.get_sample(1).volume == 64, "samples have no volume to scale")


def test_vibrato_has_one_digit() -> None:
    song = Composer669Song()
    song.load_sample_from_raw([0.5, -0.5] * 20, 1)
    song.set_vibrato(0, 0, 0, 4, 4)
    assert_true(song.get_note_raw(0, 0, 0).effect == 'E04', "one digit, played as speed and depth")
    with pytest.raises(ValueError, match="speed=4"):
        song.set_vibrato(0, 0, 1, 2, 4)


def test_transpose_stays_in_the_669_range() -> None:
    song = Composer669Song()
    song.load_sample_from_raw([0.5, -0.5] * 20, 1)
    song.set_note(0, 0, 0, 1, 'D#8')
    with pytest.raises(ValueError, match="C-3 to D#8"):
        song.transpose(1)
    assert_true(song.transpose(1, out_of_range='skip') == 0 and song.get_note_raw(0, 0, 0).period == 'D#8', "skipped")


# #158: WAVs keep their pitch (resampled to 8363 Hz); sample names are at most 12 characters.

def _sine_wav(path, rate: int, frames: int) -> str:
    import array
    import math
    import wave
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array.array('h', [int(20000 * math.sin(2 * math.pi * 441 * i / rate))
                                        for i in range(frames)]).tobytes())
    return str(path)


def test_wav_keeps_its_pitch_and_a_short_name(tmp_dir: str) -> None:
    song = Composer669Song()
    idx = song.load_sample(_sine_wav(os.path.join(tmp_dir, "a_long_sine_wave_name.wav"), 44100, 4410))
    smp = song.get_sample(idx)
    assert smp.c2spd == 8363 and abs(len(smp.waveform) - 836) <= 1     # 0.1 s at 8363 Hz
    assert smp.name == 'a_long_sine_' and not smp.is_16bit
    path = os.path.join(tmp_dir, "x.669")
    song.save(path)
    assert song.diff(load_song(path)) == []
    with pytest.raises(ValueError, match="12 characters"):
        song.set_sample_name(idx, 'x' * 13)
    with pytest.raises(ValueError, match="12 characters"):
        song.load_sample(_sine_wav(os.path.join(tmp_dir, "b.wav"), 8363, 100), name='x' * 13)


def test_replacement_at_another_rate_keeps_its_pitch() -> None:
    src = S3MSong()
    i = src.load_sample_from_raw([0.5, -0.5] * 150, 1, c2spd=16726)
    src.set_sample_loop(i, 100, 200)
    song = Composer669Song()
    j = song.load_sample_from_raw(bytes(4), 1)
    song.replace_sample(j, src.get_sample(i), keep_loop=False)
    smp = song.get_sample(j)
    assert (smp.c2spd, len(smp.waveform), smp.repeat_point, smp.repeat_len) == (8363, 150, 50, 100)
    assert len(src.get_sample(i).waveform) == 300 and src.get_sample(i).c2spd == 16726


def test_a_nul_inside_a_message_line_is_a_space() -> None:
    """The line goes on after the NUL, as players show it; an untouched save keeps the bytes."""
    data = bytearray(_new_song().to_bytes())
    data[2:110] = b'  \x00_TITLE_'.ljust(36, b' ') + b'RENAISS\x00ANCE'.ljust(36, b'\x00') + bytes(36)
    song = load_song_from_bytes(bytes(data))
    assert song.songname == '   _TITLE_'
    assert song.message == '   _TITLE_\nRENAISS ANCE'
    assert song.to_bytes() == bytes(data)
    song.songname = 'New'
    assert song.to_bytes()[2:110] == b'New'.ljust(36) + b'RENAISS ANCE'.ljust(72)
