"""Scream Tracker Music Interface Kit (STX) modules (#88)."""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from nodmod import STMSong, STXSong, load_song, probe_file
from .test_helpers import assert_true


def _song() -> STXSong:
    song = STXSong()
    song.load_sample_from_raw([0.5, -0.5] * 100, 1, name='square')
    song.add_pattern()
    return song


def _pattern_at(data: bytes, p_idx: int) -> int:
    table = struct.unpack_from('<H', data, 32)[0] << 4
    return struct.unpack_from('<H', data, table + 2 * p_idx)[0] << 4


def test_new_song_round_trip(tmp_dir: str) -> None:
    song = _song()
    song.set_note(0, 0, 0, 1, 'C-4', 'A84')
    song.set_note(0, 1, 5, 1, 'B-9', volume=40)
    song.set_effect(1, 3, 30, 'C10')
    song.songname = "an STX song"
    out = os.path.join(tmp_dir, "a.stm")                   # STX files are often named .stm
    song.save(out)
    data = Path(out).read_bytes()
    assert_true(data[60:64] == b'SCRM' and probe_file(out).detected_format == 'stx', "detected by content")
    back = load_song(out)
    assert_true(isinstance(back, STXSong) and back.diff(song) == [], f"same song: {back.diff(song)}")
    again = os.path.join(tmp_dir, "b.stx")
    back.save(again)
    assert_true(Path(again).read_bytes() == data, "saving nodmod's file again gives the same bytes")
    with pytest.raises(NotImplementedError, match="STX"):
        STMSong().load(out)


def test_timing_is_scream_tracker_2s() -> None:
    song = _song()
    song.set_effect(0, 0, 0, 'A84')                      # always hex, as in Scream Tracker 2.21
    rows = list(song.iter_playback_rows())
    assert_true(rows[0].speed == 8 and song.get_ticks_per_row('A84') == 8, "speed 8")
    song.set_effect(0, 1, 10, 'B01')                     # Bxx waits for the pattern's end, as in STM
    assert_true([r.row for r in song.iter_playback_rows()][63:65] == [63, 0], "B01 at the end of the pattern")
    with pytest.raises(NotImplementedError):
        song.set_tempo(0, 0, 0, 125)


def test_cells_as_openmpt_reads_them(tmp_dir: str) -> None:
    song = _song()
    out = os.path.join(tmp_dir, "a.stx")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    # pattern 0, moved to the file's end: row 0 has channel 0 with volume 80 and command 17 (read as 1, A)
    # and channel 5 (ignored); the other 63 rows are empty
    block = bytes([0x40 | 0x80, 80, 17, 0x30, 0x80 | 5, 2, 0x11, 0]) + bytes(63)
    data += bytes(-len(data) % 16)
    table = struct.unpack_from('<H', data, 32)[0] << 4
    struct.pack_into('<H', data, table, len(data) >> 4)
    data += block
    src = os.path.join(tmp_dir, "b.stx")
    Path(src).write_bytes(bytes(data))
    song = load_song(src)
    cell = song.get_note_raw(0, 0, 0)
    assert_true(cell.volume == 64 and cell.effect == 'A30', f"volume capped, low nibble of the command: {cell}")
    assert_true(song.get_ticks_per_row(cell) == 3 and list(song.iter_playback_rows())[0].speed == 3, "speed 3")
    again = os.path.join(tmp_dir, "c.stx")
    song.save(again)
    saved = Path(again).read_bytes()
    assert_true(saved[_pattern_at(saved, 0):].startswith(block), "unchanged pattern saved as stored")
    song.set_note(0, 2, 1, 1, 'D-5')
    song.save(again)
    back = load_song(again)
    assert_true(back.get_note_raw(0, 1, 2).period == 'D-5' and back.get_note_raw(0, 0, 0).effect == 'A30',
                "an edited pattern is packed again")


def test_old_pattern_format_is_kept(tmp_dir: str) -> None:
    song = _song()
    song.set_note(0, 0, 0, 1, 'C-4')
    out = os.path.join(tmp_dir, "a.stx")
    song.save(out)
    data = Path(out).read_bytes()
    # STM2STX 1.0: each pattern starts with its size, and the header holds the first one's
    blocks = []
    for p_idx in range(2):
        at = _pattern_at(data, p_idx)
        end = at
        row = 0
        while row < 64:
            info = data[end]
            end += 1 + 2 * bool(info & 0x20) + bool(info & 0x40) + 2 * bool(info & 0x80)
            row += info == 0
        blocks.append(data[at:end])
    sized = [struct.pack('<H', len(b) + 2) + b for b in blocks]
    song._pattern_format = 0
    song.patterns[0]._stx_raw = song.patterns[1]._stx_raw = None
    song.save(out)
    data = Path(out).read_bytes()
    assert_true(data[_pattern_at(data, 0):].startswith(sized[0]) and struct.unpack_from('<H', data, 28)[0]
                == len(sized[0]), "sizes written")
    back = load_song(out)
    assert_true(back._pattern_format == 0 and back.diff(song) == [] and back._tracker_text() == 'STM2STX 1.0', "read")


def test_limits(tmp_dir: str) -> None:
    song = _song()
    song.load_sample_from_raw([0.5, -0.5] * 10, 1, sample_idx=96)
    song.set_note(0, 0, 0, 96, 'C-4')
    out = os.path.join(tmp_dir, "a.stx")
    song.save(out)
    assert_true(load_song(out).get_note_raw(0, 0, 0).instrument_idx == 96, "96 samples")
    with pytest.raises(NotImplementedError):
        song.add_channel()
    with pytest.raises(ValueError):
        song.load_sample_from_raw(bytes(10), 2)        # 16-bit
        song.save(out)


def test_effect_helpers_use_stm_commands() -> None:
    from nodmod import decode_effect
    song = _song()
    song.set_note(0, 0, 0, 1, 'C-4', volume=40)
    song.set_speed(0, 1, 0, 3)
    song.set_pattern_break(0, 2, 5, 12)
    song.scale_volume(1.5, sample=1)
    assert_true(song.get_note_raw(0, 0, 1).effect == 'A30' and song.get_note_raw(0, 5, 2).effect == 'C12'
                and song.get_note_raw(0, 0, 0).volume == 60, "as in STM")
    assert_true(decode_effect('C12', song.file_extension).name == 'pattern_break', "decode_effect takes 'stx'")


def test_damaged_files(tmp_dir: str) -> None:
    song = STXSong()
    cell = song.get_note_raw(0, 0, 0)
    cell.period, cell.instrument_idx, cell.effect = 'C-4', 1, 'A03'
    out = os.path.join(tmp_dir, "a.stx")
    song.save(out)
    data = Path(out).read_bytes()
    at = _pattern_at(data, 0)
    cut = os.path.join(tmp_dir, "cut.stx")
    Path(cut).write_bytes(data[:at + 3])                      # ends inside row 0's cell
    back = load_song(cut)
    assert_true(back.load_warnings and back.get_note_raw(0, 0, 0).period == '', "the rest of the pattern is empty")
    again = os.path.join(tmp_dir, "again.stx")
    back.save(again)
    assert_true(load_song(again).diff(back) == [], "saved as loaded")
    bad = bytearray(data)
    struct.pack_into('<H', bad, struct.unpack_from('<H', bad, 32)[0] << 4, 0x7FFF)
    Path(cut).write_bytes(bytes(bad))
    with pytest.raises(NotImplementedError, match="past the end"):
        load_song(cut)                                        # OpenMPT refuses it too


def test_header_checks_are_not_public_api() -> None:
    import nodmod
    assert_true(not [name for name in dir(nodmod) if name.endswith('_header_problem')], "kept internal")
