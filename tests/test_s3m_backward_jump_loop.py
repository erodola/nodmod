"""Regression tests for S3M backward position-jump loops (issue #36).

A backward order jump (``Bxx`` with xx below the current order) makes the
song loop forever. Like MOD and XM, S3M playback simulation treats it as the
end of the song. Before the fix, only self-jumps were bounded, so any
multi-order cycle hung ``timestamp()``, ``iter_playback_rows()``,
``get_song_duration()`` and ``get_song_info()``.

Every simulation runs under a watchdog so a regression fails the suite
instead of hanging it.
"""
from __future__ import annotations

import threading

from nodmod import MODSong, S3MSong, Song
from .test_helpers import assert_true


def _call_with_timeout(fn, timeout_s: float = 10.0):
    """Run fn in a daemon thread; fail (rather than hang) if it never returns."""
    result: dict = {}

    def run() -> None:
        try:
            result["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert_true(not thread.is_alive(), "playback simulation did not terminate (jump loop?)")
    if "error" in result:
        raise result["error"]
    return result["value"]


def _song(cls, n_orders: int, jumps: list[tuple[int, int, int]]):
    """Build a song with orders [0..n-1]; jumps are (order, row, target)."""
    song = cls()
    if cls is S3MSong:
        song.n_channels = 1
    for _ in range(n_orders - 1):
        song.add_pattern()
    song.set_sequence(list(range(n_orders)))
    for order, row, target in jumps:
        song.set_effect(order, 0, row, "B%02X" % target)
    return song


def _row_seconds(song: Song) -> float:
    return Song.get_tick_duration(song.initial_tempo) * song.initial_speed


def _group_sizes(song: S3MSong) -> list[int]:
    return [len(g) for g in _call_with_timeout(song.timestamp)]


def test_s3m_backward_jump_to_start_ends_song() -> None:
    song = _song(S3MSong, 2, [(1, 63, 0)])  # orders 0,1 then B00
    assert_true(_group_sizes(song) == [64, 64], "S3M backward jump should end playback after one pass")
    duration = _call_with_timeout(song.get_song_duration)
    assert_true(abs(duration - 128 * _row_seconds(song)) < 1e-9, "S3M looping song should report a single pass")


def test_s3m_backward_jump_to_middle_ends_song() -> None:
    song = _song(S3MSong, 3, [(2, 31, 1)])  # orders 0,1,2 (truncated at row 31) then B01
    assert_true(_group_sizes(song) == [64, 64, 32], "S3M mid-song backward jump should end playback")


def test_s3m_forward_then_backward_cycle_terminates() -> None:
    # 0 --B02--> 2 --B00--> 0: the forward jump used to reset the loop counter.
    song = _song(S3MSong, 3, [(0, 63, 2), (2, 63, 0)])
    assert_true(_group_sizes(song) == [64, 64], "S3M forward+backward jump cycle should terminate")


def test_s3m_self_jump_limit_preserved() -> None:
    song = _song(S3MSong, 1, [(0, 63, 0)])
    assert_true(len(_group_sizes(song)) == 6, "S3M self-jump should keep the existing limit of 5 repetitions")


def test_s3m_backward_jump_playback_rows_match_timestamp() -> None:
    song = _song(S3MSong, 3, [(0, 63, 2), (2, 63, 0)])
    rows = _call_with_timeout(lambda: list(song.iter_playback_rows()))
    assert_true(len(rows) == 128, "S3M iter_playback_rows should stop at a backward jump")
    assert_true([r.sequence_idx for r in rows[::64]] == [0, 2], "S3M playback should visit orders 0 then 2")


def test_s3m_backward_jump_visits_same_rows_as_mod() -> None:
    jumps = [(0, 63, 2), (2, 63, 0)]

    def visited(song) -> list[tuple[int, int]]:
        return [(r.sequence_idx, r.row) for r in _call_with_timeout(lambda: list(song.iter_playback_rows()))]

    s3m_rows = visited(_song(S3MSong, 3, jumps))
    mod_rows = visited(_song(MODSong, 3, jumps))
    assert_true(s3m_rows == mod_rows, "S3M and MOD should visit the same rows on a backward-jump loop")


if __name__ == "__main__":
    test_s3m_backward_jump_to_start_ends_song()
    test_s3m_backward_jump_to_middle_ends_song()
    test_s3m_forward_then_backward_cycle_terminates()
    test_s3m_self_jump_limit_preserved()
    test_s3m_backward_jump_playback_rows_match_timestamp()
    test_s3m_backward_jump_visits_same_rows_as_mod()
    print("OK: test_s3m_backward_jump_loop.py")
