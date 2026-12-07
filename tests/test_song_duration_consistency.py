"""get_song_duration() must equal the end of the last played row for every format (issue #39).

S3M timestamp() used to record row-start times while MOD/XM recorded row-end
times, so S3M durations were one row short.
"""
from __future__ import annotations

from nodmod import MODSong, S3MSong, Song, XMSong
from .test_helpers import assert_true


def _new(cls) -> Song:
    song = cls()
    if cls is not MODSong:
        song.n_channels = 1
    return song


def _assert_duration_matches_playback(song: Song, label: str) -> None:
    rows = list(song.iter_playback_rows())
    last_end = rows[-1].end_sec
    assert_true(abs(song.get_song_duration() - last_end) < 1e-9, f"{label}: duration != last row end_sec")
    last_ts = song.timestamp()[-1][-1][0]
    assert_true(abs(last_ts - last_end) < 1e-9, f"{label}: last timestamp should be a row-end time")


def test_empty_song_duration_is_full_pattern_for_all_formats() -> None:
    durations = {}
    for cls in (MODSong, XMSong, S3MSong):
        song = _new(cls)
        _assert_duration_matches_playback(song, cls.__name__)
        durations[cls.__name__] = song.get_song_duration()
    assert_true(abs(durations["MODSong"] - durations["S3MSong"]) < 1e-9, "MOD and S3M empty-song durations differ")
    assert_true(abs(durations["XMSong"] - durations["S3MSong"]) < 1e-9, "XM and S3M empty-song durations differ")


def test_s3m_duration_includes_last_row_delay() -> None:
    song = _new(S3MSong)
    song.set_effect(0, 0, 63, "SE3")  # last row lasts 4x
    _assert_duration_matches_playback(song, "S3M with SEx on last row")
    row = Song.get_tick_duration(song.initial_tempo) * song.initial_speed
    assert_true(abs(song.get_song_duration() - (63 + 4) * row) < 1e-9, "S3M duration should include the last row's delay")


def test_s3m_duration_with_break_matches_playback() -> None:
    song = _new(S3MSong)
    song.add_pattern()
    song.set_sequence([0, 1])
    song.set_effect(0, 0, 9, "C05")
    song.set_ticks_per_row(1, 0, 20, 3)
    _assert_duration_matches_playback(song, "S3M with break and speed change")


if __name__ == "__main__":
    test_empty_song_duration_is_full_pattern_for_all_formats()
    test_s3m_duration_includes_last_row_delay()
    test_s3m_duration_with_break_matches_playback()
    print("OK: test_song_duration_consistency.py")
