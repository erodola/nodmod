"""DigiBooster 1.x modules (#87)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from nodmod import DIGISong, MODSong, load_song, probe_file
from .test_helpers import assert_true


def _song() -> DIGISong:
    song = DIGISong()
    idx, _ = song.load_sample_from_raw([0.5, -0.5] * 50)
    song.set_note(0, 1, 2, idx, 'C-4', 'F04')
    song.add_pattern()
    return song


@pytest.mark.parametrize('packed', [True, False])
def test_new_song_round_trip(tmp_dir: str, packed: bool) -> None:
    song = _song()
    song.pack_patterns = packed
    song.songname = "a DigiBooster song"
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len, smp.volume, smp.finetune = 10, 40, 50, 3
    song.set_effect(1, 3, 7, 'E31')
    out = os.path.join(tmp_dir, "a.digi")
    song.save(out)
    probe = probe_file(out)
    assert_true(probe.detected_format == 'digi' and probe.supported and probe.metadata['packed'] == packed, "probed")
    back = load_song(out)
    assert_true(isinstance(back, DIGISong) and song.diff(back) == [], f"same song: {song.diff(back)}")
    assert_true(back.pack_patterns == packed, "packing kept")
    again = os.path.join(tmp_dir, "b.digi")
    back.save(again)
    assert_true(Path(out).read_bytes() == Path(again).read_bytes(), "saving nodmod's file again gives the same bytes")


def test_no_protracker_quirks() -> None:
    song = _song()
    song.set_effect(0, 0, 5, 'EE1')
    song.set_effect(0, 1, 5, 'D10')                  # a break on a delayed row
    rows = [(r.sequence_idx, r.row) for r in song.iter_playback_rows()]
    assert_true(rows[6] == (1, 10), f"the row broken to plays (MOD would skip it): {rows[5:8]}")
    mod = MODSong()
    mod.add_pattern()
    mod.set_effect(0, 0, 5, 'EE1')
    mod.set_effect(0, 1, 5, 'D10')
    assert_true([(r.sequence_idx, r.row) for r in mod.iter_playback_rows()][6] == (1, 11), "MOD skips it")


def test_limits() -> None:
    song = _song()
    song.add_channel(4)
    with pytest.raises(ValueError):
        song.add_channel()
    with pytest.raises(NotImplementedError):
        song.set_restart_position(1)
    with pytest.raises(NotImplementedError):
        song.set_panning(0, 0, 0, 128)               # 8xx is DigiBooster's robot effect
    assert_true(song.restart_position is None, "no restart position")


def test_stored_bytes_kept(tmp_dir: str) -> None:
    song = _song()
    out = os.path.join(tmp_dir, "a.digi")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    patterns = 610 + 32 + 31 * 30
    size = int.from_bytes(data[patterns:patterns + 2], 'big')
    data[patterns + 2] |= 0x80                       # row 0, channel 0: an empty cell stored anyway
    data[patterns:patterns + 2] = (size + 4).to_bytes(2, 'big')
    data[patterns + 2 + 64:patterns + 2 + 64] = bytes(4)
    data[48 + 2] = 7                                 # an order past the song's end
    src = os.path.join(tmp_dir, "b.digi")
    Path(src).write_bytes(bytes(data))
    song = load_song(src)
    assert_true(song.diff(load_song(out)) == [], "same song")
    again = os.path.join(tmp_dir, "c.digi")
    song.save(again)
    assert_true(Path(again).read_bytes() == bytes(data), "stored bytes saved back")
    song.set_note(0, 0, 0, 1, 'D-4')
    song.save(again)
    assert_true(load_song(again).get_note_raw(0, 0, 0).period == 'D-4', "an edited pattern is packed again")


def test_unstored_pattern_is_skipped(tmp_dir: str) -> None:
    song = _song()
    out = os.path.join(tmp_dir, "a.digi")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    data[47] = 2                                     # three orders...
    data[48 + 2] = 9                                 # ...the last names pattern 9, not stored
    src = os.path.join(tmp_dir, "b.digi")
    Path(src).write_bytes(bytes(data))
    song = load_song(src)
    assert_true(song.pattern_seq == [0, 1, 9] and len(list(song.iter_playback_rows())) == 128, "skipped")
    again = os.path.join(tmp_dir, "c.digi")
    song.save(again)
    assert_true(Path(again).read_bytes() == bytes(data), "saved back")


def test_a_loop_does_not_start_while_another_runs() -> None:
    song = DIGISong()
    song.set_effect(0, 0, 3, 'E61')
    song.set_effect(0, 1, 3, 'E61')                  # ignored while channel 0's loop runs
    song.set_effect(0, 1, 1, 'E60')
    rows = [r.row for r in song.iter_playback_rows()]
    # channel 0 loops back to row 0; when it is done, channel 1's loop starts (back to row 1)
    assert_true(rows[:12] == [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 4], f"as OpenMPT plays it: {rows[:12]}")


def test_e40_stops_the_sample() -> None:
    # DigiBooster (and OpenMPT) play E40 as "stop the sample", not as MOD's sine vibrato waveform
    from nodmod import decode_effect
    assert_true(decode_effect('E40', 'digi').name == 'stop_sample' and decode_effect('E42', 'digi').name
                == 'vibrato_waveform', "E40 stops; E41-E43 select a waveform")
    song = _song()
    song.set_vibrato_waveform(0, 0, 0, 2)
    assert_true(song.get_note_raw(0, 0, 0).effect == 'E42', "square")
    with pytest.raises(ValueError, match="stop the sample"):
        song.set_vibrato_waveform(0, 0, 1, 0)
