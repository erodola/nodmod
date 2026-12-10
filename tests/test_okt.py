"""Oktalyzer modules (#55)."""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from nodmod import OKTSong, load_song, probe_file
from nodmod.effects import decode_effect
from .test_helpers import assert_true

TICK = 2.5 / 125


def _song() -> OKTSong:
    song = OKTSong()
    song.load_sample_from_raw([0.5, -0.5] * 50)
    return song


def _chunks(data: bytes) -> list[tuple[bytes, int]]:
    """``(id, offset of the body)`` of each chunk."""
    out, pos = [], 8
    while pos + 8 <= len(data):
        out.append((data[pos:pos + 4], pos + 8))
        pos += 8 + struct.unpack_from('>I', data, pos + 4)[0]
    return out


def test_new_song_round_trip(tmp_dir: str) -> None:
    song = _song()
    song.set_channel_split(1, True)
    song.set_channel_split(3, True)
    song.add_pattern()
    song.resize_pattern(1, 32)
    song.set_note(0, 2, 4, 1, 'C-4', 'V20')
    song.set_note(1, 5, 31, 1, 'B-6', 'S03')
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len, smp.volume, smp.name = 10, 40, 50, "bass"
    song.set_sample_type(1, 0)
    song.set_default_speed(4)
    out = os.path.join(tmp_dir, "a.okt")
    song.save(out)
    probe = probe_file(out)
    assert_true(probe.detected_format == 'okt' and probe.supported and probe.metadata['n_channels'] == 6, "probed")
    back = load_song(out)
    assert_true(isinstance(back, OKTSong) and song.diff(back) == [], f"same song: {song.diff(back)}")
    assert_true(back.channel_split == [0, 1, 0, 1] and back.get_sample(1).sample_type == 0
                and back.initial_speed == 4, "split, sample type and speed")
    again = os.path.join(tmp_dir, "b.okt")
    back.save(again)
    assert_true(Path(out).read_bytes() == Path(again).read_bytes(), "saving nodmod's file again gives the same bytes")


def test_speed_and_position_jump() -> None:
    song = _song()
    song.add_pattern()
    song.set_effect(0, 0, 10, 'S03')
    song.set_effect(0, 1, 20, 'P01')                 # jump: the rest of pattern 0 is skipped
    song.set_effect(1, 0, 0, 'S20')                  # 32 and up: ignored
    song.set_effect(1, 1, 1, 'S00')                  # 0: ignored
    rows = [(r.sequence_idx, r.row, r.speed) for r in song.iter_playback_rows()]
    assert_true(len(rows) == 21 + 64 and rows[10][2] == 3 and rows[21] == (1, 0, 3) and rows[-1][2] == 3,
                f"S sets the speed, P jumps: {rows[19:23]}")
    assert_true(abs(song.get_song_duration() - (10 * 6 + 75 * 3) * TICK) < 1e-9, "fixed tempo of 125")
    assert_true(song.get_effective_row_count(0) == 21, "row count stops at the jump")
    song.set_speed(1, 2, 5, 7)
    assert_true(song.get_note_raw(1, 5, 2).effect == 'S07', "set_speed writes Sxx")
    with pytest.raises(NotImplementedError, match="fixed tempo"):
        song.set_tempo(0, 0, 0, 125)
    with pytest.raises(NotImplementedError):
        song.set_default_tempo(125)
    with pytest.raises(NotImplementedError):
        song.scale_tempo(1.1)


def test_channel_split() -> None:
    song = _song()
    song.set_note(0, 2, 0, 1, 'C-4')
    song.set_channel_split(1, True)
    assert_true(song.n_channels == 5 and song.get_note_raw(0, 0, 3).period == 'C-4', "split adds channel 2")
    assert_true([song.is_split_channel(c) for c in range(5)] == [False, True, True, False, False], "split channels")
    song.set_note(0, 2, 0, 1, 'D-4')
    with pytest.raises(ValueError, match="not empty"):
        song.set_channel_split(1, False)
    song.clear_note(0, 2, 0)
    song.set_channel_split(1, False)
    assert_true(song.n_channels == 4 and song.get_note_raw(0, 0, 2).period == 'C-4', "joined back")
    with pytest.raises(NotImplementedError, match="set_channel_split"):
        song.add_channel()


def test_cell_rules(tmp_dir: str) -> None:
    song = _song()
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 1, 'C-3')               # below C-4
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 1, 'C-7')               # above B-6
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 37, 'C-4')              # samples 1-36
    with pytest.raises(ValueError):
        song.resize_pattern(0, 129)
    with pytest.raises(ValueError, match="sample number"):
        song.set_note(0, 0, 0, 0, 'C-4')               # refused when written
    song.get_note_raw(0, 0, 0).period = 'C-4'          # and at save, for a cell changed directly
    with pytest.raises(ValueError, match="sample number"):
        song.save(os.path.join(tmp_dir, "x.okt"))
    assert_true(song.view().restart_position is None, "no restart position")
    with pytest.raises(ValueError, match="title"):
        song.songname = "a title"


def test_stored_bytes_kept(tmp_dir: str) -> None:
    song = _song()
    song.add_pattern()
    song.set_note(0, 0, 0, 1, 'C-4')
    out = os.path.join(tmp_dir, "a.okt")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    chunks = dict(_chunks(bytes(data)))
    data[chunks[b'PBOD'] + 2 + 4 + 1] = 5                # an empty cell's ignored sample byte
    data[chunks[b'PATT'] + 2] = 0xFE                     # a skip marker...
    data[chunks[b'PLEN'] + 1] = 3                        # ...inside the order list
    samp = chunks[b'SAMP']
    data[samp + 23] |= 1                                 # an odd sample length (OpenMPT drops the last byte)
    src = os.path.join(tmp_dir, "b.okt")
    Path(src).write_bytes(bytes(data))
    song = load_song(src)
    assert_true(song.pattern_seq == [0, 1] and song.get_note_raw(0, 1, 0).is_empty(), "loaded")
    again = os.path.join(tmp_dir, "c.okt")
    song.save(again)
    assert_true(Path(again).read_bytes() == bytes(data), "ignored bytes, skip marker and sample length saved back")


def test_short_sample_chunk(tmp_dir: str) -> None:
    song = _song()
    out = os.path.join(tmp_dir, "a.okt")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    sbod = dict(_chunks(bytes(data)))[b'SBOD']
    data[sbod - 4:sbod] = struct.pack('>I', 99)          # one byte short of the 100 the header says
    del data[sbod + 99]
    src = os.path.join(tmp_dir, "b.okt")
    Path(src).write_bytes(bytes(data))
    song = load_song(src)
    assert_true(len(song.get_sample(1).waveform) == 99 and song.load_warnings, "shortened, as OpenMPT reads it")
    again = os.path.join(tmp_dir, "c.okt")
    song.save(again)
    assert_true(Path(again).read_bytes() == bytes(data), "saved back as stored")
    song.get_sample(1).waveform[0] = 7               # edited: an odd length cannot be written
    with pytest.raises(ValueError, match="odd length"):
        song.save(again)


def test_effect_names() -> None:
    assert_true(decode_effect('V20', 'okt').name == 'volume', "V00-V40 set the volume")
    assert_true(decode_effect('V45', 'okt').name == 'volume_slide_down', "V4x slides down")
    assert_true(decode_effect('S06', 'okt').name == 'speed', "S sets the speed")
    assert_true(decode_effect('P02', 'okt').name == 'position_jump', "P jumps")


def test_scale_volume() -> None:
    song = _song()
    song.set_note(0, 0, 0, 1, 'C-4', 'V20')
    song.set_note(0, 0, 1, 0, '', 'V64')                # fine slide down by 4
    song.set_note(0, 0, 2, 0, '', 'C37')                # an arpeggio, not a volume
    song.scale_volume(1.5, sample=1)
    effects = [song.get_note_raw(0, r, 0).effect for r in range(3)]
    assert_true(effects == ['V30', 'V66', 'C37'], f"volume and slide scaled, arpeggio untouched: {effects}")


def test_samples_and_rows_past_mod_limits() -> None:
    song = OKTSong()
    song.resize_pattern(0, 128)
    song.load_sample_from_raw([0.5, -0.5] * 10, sample_idx=36)
    song.set_note(0, 3, 100, 36, 'C-5')
    assert_true(song.get_note_raw(0, 100, 3).instrument_idx == 36 and song.get_sample(36).length == 20,
                "sample 36 on row 100")
    song.clear_channel(3)
    assert_true(song.get_note_raw(0, 100, 3).is_empty(), "cleared to the last row")


def test_samples_from_shared_code_get_a_type(tmp_dir: str) -> None:
    song = OKTSong()
    idx, _ = song.load_sample_from_raw([0.5, -0.5] * 10, sample_idx=3)
    assert_true(song.get_sample(idx).sample_type == 2, "plays on any channel")
    out = os.path.join(tmp_dir, "a.okt")
    song.save(out)
    assert_true(load_song(out).diff(song) == [], "same song")


def test_odd_samples_are_padded_and_cells_checked(tmp_dir: str) -> None:
    song = OKTSong()
    idx, _ = song.load_sample_from_raw([0.5, -0.5] * 50 + [0.5])
    assert_true(len(song.get_sample(idx).waveform) == 102, "padded to whole words when set")
    song.set_sample_pcm(idx, [0.25] * 7)
    assert_true(len(song.get_sample(idx).waveform) == 8, "set_sample_pcm too")
    with pytest.raises(ValueError, match="needs a sample"):
        song.set_note(0, 0, 0, 0, 'C-5')
    with pytest.raises(ValueError, match="only with a note"):
        song.set_note(0, 0, 0, 1, '')
    song.set_note(0, 0, 0, idx, 'C-5')
    out = os.path.join(tmp_dir, "a.okt")
    song.save(out)
    assert_true(load_song(out).diff(song) == [], "saved")


def test_empty_order_list_has_no_length() -> None:
    song = _song()
    song.pattern_seq = []
    assert_true(song.get_song_duration() == 0 and list(song.iter_playback_rows()) == [], "nothing plays, as in OpenMPT")


def test_volume_slides(tmp_dir: str) -> None:
    """V4x / V5x slide on every tick but the first; V6x / V7x once (#116)."""
    song = _song()
    song.set_volume_slide(0, 0, 0, 3)
    song.set_volume_slide(0, 1, 0, -5)
    song.set_fine_volume_slide(0, 2, 0, 2)
    assert_true([song.get_note_raw(0, 0, c).effect for c in range(3)] == ['V53', 'V45', 'V72'], "written")
    with pytest.raises(ValueError):
        song.set_volume_slide(0, 0, 1, 16)
    out = os.path.join(tmp_dir, "slides.okt")
    song.save(out)
    assert_true(load_song(out).diff(song) == [], "saved")


# #160: splitting and joining a hardware channel keeps the mutes on the same channels.

def test_split_and_join_keep_mutes_in_place() -> None:
    song = OKTSong()
    song.set_channel_split(1, True)                     # channels 0 | 1 2 | 3 | 4
    for channel in (0, 3, 4):
        song.set_channel_enabled(channel, False)
    song.set_channel_split(0, True)                     # a channel at 1: 0 1 | 2 3 | 4 | 5
    assert [c for c in range(song.n_channels) if not song.is_channel_enabled(c)] == [0, 4, 5]
    song.set_channel_enabled(1, False)                  # the new channel, removed by the join
    song.set_channel_split(0, False)
    assert [c for c in range(song.n_channels) if not song.is_channel_enabled(c)] == [0, 3, 4]
    assert song._muted_channels == frozenset({0, 3, 4})
    song.set_channel_split(1, False)                    # channel 2 removed: 4 -> 3
    assert song.n_channels == 4 and song._muted_channels == frozenset({0, 2, 3})
