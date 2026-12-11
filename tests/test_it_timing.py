"""IT playback timing: rules checked against OpenMPT, and the timing APIs."""
from __future__ import annotations

import pytest

from nodmod import ITSong, load_song
from .test_helpers import assert_true

TICK = 2.5 / 125  # one tick at the default tempo 125


def song(n_patterns: int = 1, rows: int = 32, orders: list[int] | None = None) -> ITSong:
    """Return a 4-channel song of ``n_patterns`` empty patterns played in order, at speed 6."""
    s = ITSong()
    s.n_channels = 4
    s.patterns[0] = s._new_pattern(rows, 4)
    for _ in range(n_patterns - 1):
        s.add_pattern(rows)
    if orders is not None:
        s.order_list_raw = list(orders) + [0xFF]
        s.pattern_seq = [o for o in orders if o != 0xFE]
    s.patterns[0].data[3][0].effect = 'A06'
    return s


def fx(s: ITSong, *cells: tuple[int, int, int, str]) -> ITSong:
    """Set effects given as ``(pattern, channel, row, effect)``."""
    for pat, ch, row, effect in cells:
        s.patterns[pat].data[ch][row].effect = effect
    return s


def _short_last_pattern() -> ITSong:
    s = song(2, rows=16)
    s.patterns[1] = s._new_pattern(8, 4)
    return fx(s, (0, 0, 12, 'SB0'), (1, 0, 3, 'SB1'))


# Song lengths reported by `openmpt123 --info --subsong 0` (libopenmpt 0.8.10) for these songs.
OPENMPT_CASES = {
    'two SEx: the leftmost wins (SE2 SE5)': (lambda: fx(song(), (0, 0, 4, 'SE2'), (0, 1, 4, 'SE5')), 4.080),
    'two SEx: the leftmost wins (SE5 SE2)': (lambda: fx(song(), (0, 0, 4, 'SE5'), (0, 1, 4, 'SE2')), 4.440),
    'S6x on two channels add up': (lambda: fx(song(), (0, 0, 4, 'S62'), (0, 1, 4, 'S63')), 3.940),
    'SEx with S6x': (lambda: fx(song(), (0, 0, 4, 'SE3'), (0, 1, 4, 'S62')), 4.360),
    'loop start carries into the next pattern': (lambda: fx(song(2), (0, 0, 10, 'SB0'), (1, 0, 5, 'SB2')), 22.080),
    'forward loop target': (lambda: fx(song(2), (0, 0, 10, 'SB0'), (1, 0, 5, 'SB1')), 14.880),
    'next loop starts after a finished loop': (lambda: fx(song(), (0, 0, 8, 'SB1'), (0, 0, 20, 'SB1')), 6.360),
    'loops on two channels on one row': (
        lambda: fx(song(), (0, 0, 2, 'SB0'), (0, 0, 6, 'SB2'), (0, 1, 6, 'SB1')), 13.560),
    'loop start past the pattern end': (_short_last_pattern, 5.280),
    'S00 repeats SB1': (lambda: fx(song(), (0, 0, 2, 'SB0'), (0, 0, 6, 'SB1'), (0, 0, 9, 'S00')), 4.800),
    'S00 does not repeat SE3': (lambda: fx(song(), (0, 0, 2, 'SE3'), (0, 0, 6, 'S00')), 4.200),
    'Cxx is hexadecimal': (lambda: fx(song(2), (0, 0, 3, 'C10')), 2.400),
    'Cxx past the pattern end': (lambda: fx(song(2), (0, 0, 3, 'C28')), 4.320),
    'two Cxx: the rightmost wins': (lambda: fx(song(2), (0, 0, 3, 'C05'), (0, 1, 3, 'C09')), 3.240),
    'Cxx and Bxx on one row': (lambda: fx(song(3), (0, 0, 3, 'C05'), (0, 1, 3, 'B02')), 3.720),
    'two Bxx: the rightmost wins': (lambda: fx(song(3), (0, 0, 3, 'B02'), (0, 1, 3, 'B01')), 8.160),
    'Bxx to a +++ entry': (lambda: fx(song(3, orders=[0, 0xFE, 1, 2]), (0, 0, 3, 'B01')), 8.160),
    'Cxx row kept through skipped entries': (lambda: fx(song(3, orders=[0, 0xFE, 1, 5, 2]), (0, 0, 1, 'C03')), 7.560),
    'Bxx past the order list': (lambda: fx(song(2), (0, 0, 3, 'B09')), 0.480),
    'B00 jumps back to the start': (lambda: fx(song(2), (0, 0, 3, 'B00')), 0.480),
    'SBx takes priority over Cxx': (
        lambda: fx(song(2), (0, 0, 6, 'SB0'), (0, 0, 9, 'SB1'), (0, 1, 9, 'C04')), 5.040),
    'Bxx right of SBx wins': (lambda: fx(song(3), (0, 0, 3, 'SB0'), (0, 0, 6, 'SB1'), (0, 1, 6, 'B02')), 9.360),
    'SBx wins over Bxx on its left': (
        lambda: fx(song(3), (0, 1, 3, 'SB0'), (0, 1, 6, 'SB1'), (0, 0, 6, 'B02')), 5.160),
    'revisiting a pattern later': (
        lambda: fx(song(2, orders=[0, 1, 0]), (1, 0, 3, 'SB0'), (1, 0, 5, 'SB1')), 11.880),
    'T00 repeats the last slide': (lambda: fx(song(), (0, 0, 2, 'T05'), (0, 0, 5, 'T00')), 6.090),
    'T00 memory is per channel': (lambda: fx(song(), (0, 0, 2, 'T05'), (0, 1, 5, 'T00')), 4.740),
    'T00 repeats a tempo set': (lambda: fx(song(), (0, 0, 2, 'T80'), (0, 0, 3, 'T50'), (0, 0, 6, 'T00')), 5.795),
    'A00 is ignored': (lambda: fx(song(), (0, 0, 0, 'A00'), (0, 1, 1, 'T1F')), 2.445),
    'tempo slide with SEx': (lambda: fx(song(), (0, 0, 4, 'T03'), (0, 1, 4, 'SE2')), 6.105),
    'tempo slide with S6x and a tempo set': (
        lambda: fx(song(), (0, 0, 4, 'T13'), (0, 1, 4, 'S64'), (0, 2, 4, 'T80')), 3.838),
    'tempo slide stops at 32': (lambda: fx(song(), (0, 0, 4, 'T0F'), (0, 1, 4, 'SE5'), (0, 2, 9, 'T0F')), 15.949),
    'tempo slide stops at 255': (lambda: fx(song(), (0, 0, 4, 'TF0'), (0, 1, 5, 'T1F'), (0, 1, 6, 'T00')), 2.129),
    'tempo slide, set, SEx and S6x': (
        lambda: fx(song(), (0, 0, 3, 'SE2'), (0, 1, 3, 'S63'), (0, 2, 3, 'T12'), (0, 3, 3, 'T90')), 3.744),
}


@pytest.mark.parametrize("name", list(OPENMPT_CASES))
def test_song_length_matches_openmpt(name: str, monkeypatch) -> None:
    # OpenMPT reports lengths with whole-sample ticks at 48 kHz, timing tempo-slide rows at their final tempo.
    monkeypatch.setattr(ITSong, "get_tick_duration", staticmethod(lambda bpm: (120000 // bpm) / 48000))
    monkeypatch.setattr(ITSong, "_SLIDE_TEMPO_PER_TICK", False)
    build, expected = OPENMPT_CASES[name]
    duration = build().get_song_duration()
    assert_true(abs(duration - expected) < 0.0015, f"{name}: {duration:.4f} s, OpenMPT {expected:.3f} s")


def test_plain_song_duration_and_rows() -> None:
    s = song(2)
    rows = list(s.iter_playback_rows())
    assert_true(len(rows) == 64, "every row plays once")
    assert_true([(r.sequence_idx, r.pattern_idx, r.row) for r in rows[31:33]] == [(0, 0, 31), (1, 1, 0)], "order")
    assert_true(all(a.end_sec == b.start_sec for a, b in zip(rows, rows[1:])), "rows are contiguous")
    assert_true(rows[0].speed == 6 and rows[0].tempo == 125, "speed and tempo")
    assert_true(abs(s.get_song_duration() - 64 * 6 * TICK) < 1e-9, "duration")
    assert_true(abs(s.get_song_info()["duration_seconds"] - s.get_song_duration()) < 1e-9, "song info")


def test_speed_tempo_and_delays() -> None:
    s = fx(song(), (0, 0, 1, 'A03'), (0, 1, 2, 'T96'), (0, 0, 4, 'SE2'), (0, 1, 4, 'S61'))
    rows = list(s.iter_playback_rows())
    assert_true((rows[1].speed, rows[2].tempo) == (3, 0x96), "a row reports the speed and tempo it plays at")
    assert_true(rows[1].tempo == 125, "tempo before the change")
    assert_true(rows[3].tempo == 150, "tempo from the next row on")
    expected = 6 * TICK + 3 * TICK + 3 * 2.5 / 150 + 3 * 2.5 / 150 + 3 * (3 + 1) * 2.5 / 150 + 27 * 3 * 2.5 / 150
    assert_true(abs(s.get_song_duration() - expected) < 1e-9, "duration")


def test_tempo_slide_is_applied_tick_by_tick() -> None:
    s = fx(song(1, rows=2), (0, 0, 0, 'T05'))
    tempos = [125, 120, 115, 110, 105, 100]  # the first tick keeps the old tempo
    expected = sum(2.5 / t for t in tempos) + 6 * 2.5 / 100
    assert_true(abs(s.get_song_duration() - expected) < 1e-9, "per-tick slide")
    rows = list(s.iter_playback_rows())
    assert_true((rows[0].tempo, rows[1].tempo) == (125, 100), "tempo at row start")


def test_pattern_loop_rows_and_timestamps() -> None:
    s = fx(song(1, rows=8), (0, 0, 2, 'SB0'), (0, 0, 4, 'SB2'))
    rows = [r.row for r in s.iter_playback_rows()]
    assert_true(rows == [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6, 7], f"loop rows {rows}")
    stretches = [len(block) for block in s.timestamp()]
    assert_true(stretches == [5, 3, 6], f"a new timestamp list starts at each jump back: {stretches}")
    ends = [t for block in s.timestamp() for t, _, _ in block]
    assert_true(abs(ends[-1] - 14 * 6 * TICK) < 1e-9 and ends == sorted(ends), "row end times")


def test_jumps_breaks_and_skipped_orders() -> None:
    s = fx(song(3, orders=[0, 0xFE, 1, 5, 2]), (0, 0, 1, 'C03'))
    visits = [(r.sequence_idx, r.pattern_idx, r.row) for r in s.iter_playback_rows()]
    assert_true(visits[:3] == [(0, 0, 0), (0, 0, 1), (1, 1, 3)], f"break into the next stored pattern: {visits[:3]}")
    assert_true(visits[-1] == (3, 2, 31), "the missing pattern 5 is skipped")
    assert_true(len(visits) == 2 + 29 + 32, "row count")
    looping = fx(song(2), (1, 0, 10, 'B00'))
    assert_true(len(list(looping.iter_playback_rows())) == 32 + 11, "a jump back ends the song")


def test_effective_row_count() -> None:
    s = fx(song(2), (0, 0, 3, 'SE2'), (0, 1, 3, 'SE4'), (0, 2, 9, 'C00'), (1, 0, 0, 'SE0'))
    assert_true(s.get_effective_row_count(0) == 10 + 2, "SE repeats count, Cxx stops")
    assert_true(s.get_effective_row_count(1) == 32, "SE0 adds nothing")


def test_max_steps() -> None:
    s = song()
    with pytest.raises(ValueError):
        list(s.iter_playback_rows(max_steps=0))
    with pytest.raises(RuntimeError):
        list(s.iter_playback_rows(max_steps=5))
    assert_true(len(list(s.iter_playback_rows(max_steps=32))) == 32, "exact budget is enough")


def test_song_without_playable_orders() -> None:
    s = song()
    s.order_list_raw = [0xFE, 7, 0xFF]
    s.pattern_seq = [7]
    assert_true(list(s.iter_playback_rows()) == [] and s.get_song_duration() == 0.0, "nothing to play")


def test_duration_survives_save(tmp_path) -> None:
    s = fx(song(2), (0, 0, 2, 'SB0'), (0, 0, 5, 'SB3'), (0, 1, 6, 'T08'), (1, 2, 9, 'C10'))
    path = tmp_path / "timing.it"
    s.save(str(path), verbose=False)
    from nodmod import load_song
    assert_true(abs(load_song(str(path), verbose=False).get_song_duration() - s.get_song_duration()) < 1e-12, "same")


def test_reachable_scope_follows_playback() -> None:
    s = fx(song(3), (0, 0, 3, 'B02'))  # pattern 1 is never played
    for _ in range(3):
        s.load_sample_from_raw([0.0] * 16, 1)
    for pat, sample in ((0, 1), (1, 2), (2, 3)):
        note = s.patterns[pat].data[0][1]
        note.period, note.instrument_idx = 'C-5', sample
    assert_true(s.get_used_samples() == [1, 2, 3], "sequence scope sees every pattern")
    assert_true(s.get_used_samples(scope="reachable") == [1, 3], "reachable scope skips pattern 1")
    played = {row.pattern_idx for row in s.iter_rows(reachable_only=True)}
    assert_true(played == {0, 2}, f"reachable rows {played}")


def test_cell_with_unmapped_instrument_is_ignored() -> None:
    """Impulse Tracker skips a cell whose instrument maps its note to no sample (OpenMPT: NoMapEffects.it)."""
    s = song()
    s.load_sample_from_raw([0.0] * 16, 1)
    mapped = s.new_instrument("mapped", sample_idx=1)
    empty = s.new_instrument("no samples")
    s.set_note(0, 0, 2, empty, 'C-5', 'T40')  # ignored: tempo stays 125
    s.set_note(0, 1, 4, mapped, 'C-5', 'A03')  # played
    s.set_note(0, 2, 6, empty, '', 'B00')  # no note: the channel's note memory (C-0) is unmapped too
    rows = list(s.iter_playback_rows())
    assert_true(len(rows) == 32 and rows[2].tempo == 125 and rows[4].speed == 3, "unmapped cells ignored")
    s.instruments[empty - 1].midi_channel = 1
    assert_true(list(s.iter_playback_rows())[2].tempo == 0x40, "instruments sending to MIDI are not ignored")


def test_commands_past_z_round_trip_and_alias(tmp_path) -> None:
    """Command bytes past Z load as private-use characters, save unchanged, and play as ``c | 0x40``."""
    s = song()
    s.patterns[0].data[1][1].effect = chr(0xE000 + 0x41) + '03'  # byte 0x41 plays as A (speed 3)
    s.patterns[0].data[1][2].effect = chr(0xE000 + 0x21) + '05'  # byte 0x21 is 'a': nothing
    rows = list(s.iter_playback_rows())
    assert_true((rows[1].speed, rows[2].speed) == (3, 3), "0x41 acts as Axx")
    path = tmp_path / "unnamed.it"
    s.save(str(path), verbose=False)
    loaded = ITSong()
    loaded.load(str(path), verbose=False)
    assert_true([loaded.get_note_raw(0, r, 1).effect for r in (1, 2)] == [chr(0xE041) + '03', chr(0xE021) + '05'],
                "saved unchanged")


def test_transpose_note_covers_the_it_range() -> None:
    assert_true(ITSong.transpose_note('A-8', 5) == 'D-9' and ITSong.transpose_note('C-0', 1) == 'C#0', "range")
    assert_true(ITSong.transpose_note('fade', 3) == 'fade', "note fade has no pitch")
    with pytest.raises(ValueError):
        ITSong.transpose_note('B-9', 1)


def _with_missing_patterns(orders, effects, n_patterns):
    song = ITSong()
    while len(song.patterns) < n_patterns:
        song.add_pattern()
    for pat, row, channel, effect in effects:
        song.set_effect(pat, channel, row, effect)
    song.order_list_raw = list(orders)     # 5 names a pattern the song does not have
    song.pattern_seq = list(orders)
    return song


def test_order_entries_without_a_pattern_are_skipped_as_openmpt_does() -> None:
    """Values from openmpt123 --info. The song starts at its first pattern; entries skipped later count as
    visited, and reaching one again ends the song (a Bxx into them ends it here, though rows are unplayed)."""
    a = _with_missing_patterns([5, 5, 0, 5], [(0, 10, 0, 'C3C')], 1)
    assert abs(a.get_song_duration() - 1.8) < 1e-9          # rows 0-10, then 60-63 after the wrap: 15 rows
    b = _with_missing_patterns([0, 5, 5, 1], [(0, 3, 0, 'C00'), (1, 3, 0, 'B01'), (1, 3, 1, 'C20')], 2)
    assert abs(b.get_song_duration() - 0.96) < 1e-9         # 4 rows of each pattern


def test_placeholder_patterns_play_as_patterns_the_file_does_not_have(tmp_path) -> None:
    """S3M (and the other formats with placeholders): orders naming patterns past the stored ones are stepped
    over as in IT above, also after a reload, where the placeholders are not stored (#176; openmpt123)."""
    from nodmod import S3MSong

    def song(orders, effects, n_patterns):
        s = S3MSong()
        while len(s.patterns) < n_patterns:
            s.add_pattern()
        for pat, row, channel, effect in effects:
            s.set_effect(pat, channel, row, effect)
        s.order_list_raw = list(orders)
        s.pattern_seq = list(orders)
        s.save(str(tmp_path / 'song.s3m'))
        return load_song(str(tmp_path / 'song.s3m'))

    assert abs(song([5, 5, 0, 5], [(0, 10, 0, 'C60')], 1).get_song_duration() - 1.8) < 1e-9
    b = song([0, 5, 5, 1], [(0, 3, 0, 'C00'), (1, 3, 0, 'B01'), (1, 3, 1, 'C20')], 2)
    assert abs(b.get_song_duration() - 0.96) < 1e-9
