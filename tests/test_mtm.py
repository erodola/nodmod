"""MultiTracker (MTM) modules (#54)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from nodmod import MTMSong, load_song, probe_file
from .test_helpers import assert_true


def _rows(song):
    return [(r.sequence_idx, r.row) for r in song.iter_playback_rows()]


def _song(n_channels: int = 4) -> MTMSong:
    song = MTMSong()
    song.set_n_channels(n_channels)
    return song


def test_new_song_round_trip(tmp_dir: str) -> None:
    song = _song(6)
    smp, _ = song.load_sample_from_raw([0.0, 0.5, -0.5, 0.25] * 50, 1)
    song.set_sample_loop(smp, 8, 100)
    song.get_sample(smp).name = "lead "
    song.set_note(0, 0, 0, smp, 'C#3')
    song.set_note(0, 5, 1, smp, 'D#8', 'A0F')
    song.set_note(0, 2, 63, smp, 'c-5')
    song.add_pattern()
    song.pattern_seq = [0, 1, 0]
    song.message = "first line\nsecond line, longer than thirty-nine characters"
    song.set_default_channel_panning(1, 255)
    song.songname = "mtm test"
    out = os.path.join(tmp_dir, "a.mtm")
    song.save(out)
    probe = probe_file(out)
    assert_true(probe.detected_format == 'mtm' and probe.supported, "probed")
    back = load_song(out)
    assert_true(isinstance(back, MTMSong), "loaded as MTM")
    assert_true(back.message == "first line\nsecond line, longer than thirty-nine ch\naracters", back.message)
    back.message = song.message
    assert_true(song.diff(back) == [], f"same song: {song.diff(back)}")
    assert_true(back.get_default_channel_panning(1) == 0xF8, "panning in 16 steps")
    again = os.path.join(tmp_dir, "b.mtm")
    load_song(out).save(again)
    assert_true(Path(out).read_bytes() == Path(again).read_bytes(), "saving nodmod's file again gives the same bytes")


def test_tracks_are_stored_once(tmp_dir: str) -> None:
    song = _song(4)
    for ch in range(4):
        song.set_note(0, ch, 0, 0, 'C-5')         # four identical tracks
    song.add_pattern()
    song.pattern_seq = [0, 1]
    out = os.path.join(tmp_dir, "t.mtm")
    song.save(out)
    data = Path(out).read_bytes()
    assert_true(int.from_bytes(data[24:26], 'little') == 1, "one distinct track (empty ones are track 0)")


def test_note_range() -> None:
    song = _song()
    for bad in ('C-3', 'E-8', 'C-2'):
        with pytest.raises(ValueError):
            song.set_note(0, 0, 0, 0, bad)
    song.set_note(0, 0, 0, 0, 'C#3')
    song.set_note(0, 0, 1, 0, 'D#8')


def test_multitracker_speed_and_tempo_reset() -> None:
    # Speed and tempo commands, never on the same row: speed also sets tempo 125, tempo also speed 6.
    song = _song()
    song.set_effect(0, 0, 0, 'F78')       # tempo 120 (and speed 6)
    song.set_effect(0, 0, 1, 'F03')       # speed 3 (and tempo 125)
    rows = list(song.iter_playback_rows())
    assert_true(rows[0].tempo == 120 and rows[0].speed == 6, "tempo row")
    assert_true(rows[1].tempo == 125 and rows[1].speed == 3, "speed row resets the tempo")
    song.set_effect(0, 1, 5, 'F78')       # now both on one row: ProTracker rules
    song.set_effect(0, 2, 5, 'F04')
    rows = list(song.iter_playback_rows())
    assert_true(rows[1].tempo == 120 and rows[1].speed == 3, "no reset")


def test_unplayed_commands_and_mod_quirks() -> None:
    song = _song()
    song.set_effect(0, 0, 4, 'E62')       # pattern loops do not play in MultiTracker
    song.set_effect(0, 0, 8, 'E61')
    assert_true(len(_rows(song)) == 64, "E6x ignored")
    song = _song()
    song.add_pattern()
    song.pattern_seq = [0, 1]
    song.set_effect(0, 0, 3, 'D10')       # break to row 10...
    song.set_effect(0, 1, 3, 'EE1')       # ...on a delayed row: ProTracker skips row 10, MultiTracker does not
    assert_true(_rows(song)[4] == (1, 10), "break target plays")
    song = _song()
    song.add_pattern()
    song.pattern_seq = [0, 1, 0]
    song.set_effect(0, 0, 3, 'D10')
    song.set_effect(0, 1, 3, 'B01')       # Bxx after Dxx keeps the break row (ProTracker: row 0)
    assert_true(_rows(song)[4] == (1, 10), "jump keeps the row")
    assert_true(song.view().restart_position is None, "no restart position")
    assert_true(song.set_panning(0, 0, 0, 0x80) == 0 and song.get_note_raw(0, 0, 0).effect == 'E88', "E8x panning")


def test_scale_tempo_with_multitracker_rule() -> None:
    song = _song()
    song.set_effect(0, 0, 0, 'F78')       # the rule is on: tempo rows imply speed 6, speed rows tempo 125
    song.set_effect(0, 0, 32, 'F03')
    before = song.get_song_duration()
    notes = song.scale_tempo(1.25)
    assert_true(abs(before / song.get_song_duration() / 1.25 - 1) < 0.005, "every tempo scaled (tempo 125 -> 156), the implied ones too")
    assert_true(any('written out' in n for n in notes), str(notes))
    assert_true(song.get_note_raw(0, 32, 1).effect == 'F9C', "implied tempo 125 written and scaled (156)")


def test_scale_tempo_keeps_the_rule_off() -> None:
    song = _song()
    song.set_effect(0, 0, 16, 'F03')      # speed commands only, none on row 0
    before = song.get_song_duration()
    notes = song.scale_tempo(1.25)
    assert_true(abs(before / song.get_song_duration() / 1.25 - 1) < 0.005, "scaled (tempo 125 -> 156)")
    assert_true(not song._multitracker_reset(), "the rule stays off")
    assert_true(any('F06' in n for n in notes), str(notes))


def test_refused_scale_tempo_leaves_the_song_unchanged() -> None:
    song = _song()
    for ch in range(4):
        song.set_effect(0, ch, 0, 'C20')  # row 0 full: the starting tempo goes on row 1...
    song.set_effect(0, 0, 16, 'F03')      # ...away from any speed command, which would turn the rule on
    original = song.copy()
    with pytest.raises(ValueError, match="MultiTracker"):
        song.scale_tempo(1.25)
    assert_true(song.diff(original) == [], f"unchanged: {song.diff(original)}")


def test_16bit_samples(tmp_dir: str) -> None:
    import array
    import struct
    song = _song()
    song.set_sample_pcm(1, array.array('h', [-32768, 0, 32767] + [100] * 97))
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len = 10, 50
    out = os.path.join(tmp_dir, "a.mtm")
    song.save(out)
    data = Path(out).read_bytes()
    length, loop_start, loop_end, _, _, attribute = struct.unpack_from('<IIIbBB', data, 66 + 22)
    assert_true((length, loop_start, loop_end, attribute & 1) == (200, 20, 121, 1), "bytes, as MultiTracker stores them")
    assert_true(data[-200:-194] == bytes([0, 0, 0, 0x80, 0xFF, 0xFF]), "unsigned 16-bit little-endian")
    back = load_song(out)
    assert_true(back.diff(song) == [] and back.get_sample(1).waveform.typecode == 'h', "same song, 16-bit")
    again = os.path.join(tmp_dir, "b.mtm")
    back.save(again)
    assert_true(Path(again).read_bytes() == data, "saved again unchanged")


def test_samples_past_31(tmp_dir: str) -> None:
    song = _song()
    song.load_sample_from_raw([0.5, -0.5] * 20, sample_idx=63)
    song.set_note(0, 0, 0, 63, 'C-5')
    with pytest.raises(ValueError):
        song.set_note(0, 0, 1, 64, 'C-5')
    out = os.path.join(tmp_dir, "a.mtm")
    song.save(out)
    back = load_song(out)
    assert_true(back.diff(song) == [] and back.get_note_raw(0, 0, 0).instrument_idx == 63, "sample 63")
    assert_true(Path(out).read_bytes()[30] == 63, "63 sample headers")


def test_sample_headers_past_63_are_kept(tmp_dir: str) -> None:
    song = _song()
    song.load_sample_from_raw([0.5, -0.5] * 20, sample_idx=63)
    out = os.path.join(tmp_dir, "a.mtm")
    song.save(out)
    data = bytearray(Path(out).read_bytes())
    data[30] = 64                                      # one more header, with 10 bytes of data
    header = b'extra'.ljust(22, b'\x00') + (10).to_bytes(4, 'little') + bytes(8) + bytes([0, 64, 0])
    at = 66 + 37 * 63
    data[at:at] = header
    data += bytes(range(10))
    src = os.path.join(tmp_dir, "b.mtm")
    Path(src).write_bytes(bytes(data))
    back = load_song(src)
    assert_true(back.diff(song) == [] and back.load_warnings, "the 64th sample is not part of the song")
    again = os.path.join(tmp_dir, "c.mtm")
    back.save(again)
    assert_true(Path(again).read_bytes() == bytes(data), "kept as stored")


def test_rows_per_pattern(tmp_dir: str) -> None:
    song = _song()
    song.set_rows_per_pattern(32)
    song.add_pattern()
    song.set_note(1, 0, 31, 0, '', 'F03')
    assert_true(song.patterns[1].n_rows == 32 and len(_rows(song)) == 64, "two 32-row patterns")
    with pytest.raises(ValueError, match="set_rows_per_pattern"):
        song.resize_pattern(0, 16)
    with pytest.raises(ValueError):
        song.set_rows_per_pattern(65)
    out = os.path.join(tmp_dir, "a.mtm")
    song.save(out)
    data = Path(out).read_bytes()
    assert_true(data[32] == 32, "rows byte")
    back = load_song(out)
    assert_true(back.diff(song) == [] and back.rows_per_pattern == 32, "loaded")
    # openmpt123: 32 rows at speed 6 and 31 rows at speed 6, then 1 at speed 3 (125 BPM)
    assert_true(abs(back.get_song_duration() - (63 * 6 + 3) * 0.02) < 1e-9, "timed with 32-row patterns")
    back.set_rows_per_pattern(64)
    assert_true(back.get_note_raw(1, 31, 0).effect == 'F03' and back.patterns[0].n_rows == 64, "extended")


def test_swap_channels_swaps_panning() -> None:
    song = _song()
    song.channel_panning[:4] = [0, 5, 10, 15]
    song.set_note(0, 0, 0, 1, 'C-5')
    song.swap_channels(0, 3)
    assert_true(song.channel_panning[:4] == [15, 5, 10, 0] and song.get_note_raw(0, 0, 3).period == 'C-5',
                "the panning moves with its channel")


def test_transpose_stays_in_the_mtm_range() -> None:
    song = _song()
    song.set_note(0, 0, 0, 1, 'D#8')
    song.set_note(0, 1, 0, 1, 'C#3')
    with pytest.raises(ValueError, match="C#3 to D#8"):
        song.transpose(1)
    with pytest.raises(ValueError, match="C#3 to D#8"):
        song.transpose(-1, channels=[1])
    song.transpose(1, out_of_range='clamp')
    assert_true(song.get_note_raw(0, 0, 0).period == 'D#8' and song.get_note_raw(0, 0, 1).period == 'D-3', "clamped")


def test_16_bit_sample_cut_inside_a_frame_loads_as_the_probe_says() -> None:
    # v1.3.1 audit: a 16-bit sample the end of the file cuts after an odd byte raised a raw ValueError
    # (bytes length not a multiple of item size) in load, while probe_file said supported.
    import array
    from nodmod import load_song_from_bytes, probe_bytes
    song = MTMSong()
    song.samples[0].waveform = array.array('h', range(0, 2000, 2))
    data = song.to_bytes()
    cut = data[:len(data) - 101]
    assert probe_bytes(cut, filename='a.mtm').supported
    loaded = load_song_from_bytes(cut, filename='a.mtm')
    assert list(loaded.samples[0].waveform[:949]) == list(range(0, 1898, 2))
    assert any('cut short' in warning for warning in loaded.load_warnings)


def test_a_nul_inside_a_message_line_is_a_space() -> None:
    """The line goes on after the NUL, as players show it; an untouched save keeps the bytes."""
    from nodmod import load_song_from_bytes
    song = _song()
    song.message = "first\nRENAISSxANCE"
    data = song.to_bytes().replace(b'RENAISSxANCE', b'RENAISS\x00ANCE')
    back = load_song_from_bytes(data)
    assert back.message == "first\nRENAISS ANCE"
    assert back.to_bytes() == data
    back.message = "edited\nRENAISS ANCE"
    assert load_song_from_bytes(back.to_bytes()).message == "edited\nRENAISS ANCE"
