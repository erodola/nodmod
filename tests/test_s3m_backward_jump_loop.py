"""Regression tests for backward position-jump loops (issue #36).

A module whose order list loops back to an earlier position (e.g. B00 at
the last order) must terminate in timestamp() / iter_playback_rows().
Before the fix, only self-jumps (Bxx at order xx) were counted against
the loop limit, so multi-position cycles spun forever.
"""
from __future__ import annotations

import threading

from nodmod import S3MSong
from .test_helpers import assert_true


def _call_with_timeout(fn, timeout_s: float = 10.0):
    """Run fn in a daemon thread so a regression fails instead of hanging.

    Note: on regression the daemon thread keeps spinning until process
    exit; the failing assertion is still reported immediately.
    """
    result: dict = {}

    def run() -> None:
        try:
            result["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert_true(not thread.is_alive(), "playback simulation did not terminate (backward-jump infinite loop?)")
    if "error" in result:
        raise result["error"]
    return result["value"]


def _loopback_song(n_orders: int, jump_target: int) -> S3MSong:
    song = S3MSong()
    song.n_channels = 1
    for _ in range(n_orders - 1):
        song.add_pattern()
    song.set_sequence(list(range(n_orders)))
    # Bxx at the final row of the last order: jump back to an earlier order.
    song.set_effect(n_orders - 1, 0, 63, "B%02X" % jump_target)
    return song


def test_s3m_backward_jump_to_start_terminates() -> None:
    song = _loopback_song(2, 0)  # orders [0, 1], B00 at end -> cycle 0..1
    ts = _call_with_timeout(song.timestamp)
    # Initial pass plus 5 loop repetitions (backward_jump limit), 2 groups each.
    assert_true(len(ts) == 12, "S3M backward-jump loop should be bounded by the jump limit")
    duration = song.get_song_duration()
    single_pass = 2 * 64 * song.get_tick_duration(song.initial_tempo) * song.initial_speed
    assert_true(duration > single_pass, "looping song should be longer than a single pass")
    assert_true(abs(duration - (12 * 64 - 1) * song.get_tick_duration(song.initial_tempo) * song.initial_speed) < 1e-9,
                "S3M looping duration mismatch")


def test_s3m_backward_jump_to_middle_terminates() -> None:
    song = _loopback_song(3, 1)  # orders [0, 1, 2], B01 at end -> cycle 1..2
    ts = _call_with_timeout(song.timestamp)
    # Order 0 played once, then 6 passes over orders 1..2 (2 groups each).
    assert_true(len(ts) == 13, "S3M mid-song backward-jump loop should be bounded")


def test_s3m_self_jump_still_bounded() -> None:
    song = _loopback_song(1, 0)  # single order, B00 at end -> self-jump
    ts = _call_with_timeout(song.timestamp)
    assert_true(len(ts) == 6, "S3M self-jump loop should keep the existing limit of 5 repetitions")


def test_s3m_backward_jump_playback_rows_terminate() -> None:
    song = _loopback_song(2, 0)
    rows = _call_with_timeout(lambda: list(song.iter_playback_rows()))
    assert_true(len(rows) == 12 * 64, "iter_playback_rows should be bounded on backward-jump loops")


if __name__ == "__main__":
    test_s3m_backward_jump_to_start_terminates()
    test_s3m_backward_jump_to_middle_terminates()
    test_s3m_self_jump_still_bounded()
    test_s3m_backward_jump_playback_rows_terminate()