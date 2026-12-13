"""MOD (not FLT8): a played order byte of 0xFF naming no stored pattern ends the song (#263).

Pattern ``k`` plays ``k % 64 + 1`` rows of 0.62 s (see ``_pattern``), so durations name the patterns played.
Durations are ``openmpt123 --info --subsong 0`` ones.
"""
from __future__ import annotations

import pytest

from .test_mod_high_order_bytes import _load, _mod

FF, FE = 0xFF, 0xFE


def _with_jump(data: bytes, pattern: int, target: int) -> bytes:
    """``data`` with ``Bxx`` to order ``target`` on row 0, channel 2 of ``pattern``."""
    out = bytearray(data)
    at = 1084 + pattern * 1024 + 8
    out[at:at + 4] = bytes([0, 0, 0x0B, target])
    return bytes(out)


def test_played_ff_ends_the_song_with_a_warning_and_saves_back() -> None:
    data = _mod(3, [0, FF, 1], 2)
    song = _load(data)
    assert song.pattern_seq == [0, FF, 1] and len(song.patterns) == 2
    assert song.get_song_duration() == pytest.approx(0.62)  # openmpt123: 00:00.620 (was 1.86)
    assert [(r.sequence_idx, r.pattern_idx) for r in song.iter_playback_rows()] == [(0, 0)]
    assert len(song.load_warnings) == 1 and '0xFF (order 1)' in song.load_warnings[0]
    assert 'ends the song' in song.load_warnings[0]
    assert song.to_bytes() == data


@pytest.mark.parametrize(('length', 'orders', 'seconds'), [
    (4, [0, FE, FF, 1], 0.62),   # 0xFE skipped, then 0xFF ends the song
    (4, [0, 200, FF, 1], 0.62),
    (4, [0, FF, 1, FF], 0.62),
    (3, [0, FE, 1], 1.86),       # 0xFE is skipped
    (3, [FF, 0, 1], 1.86),       # the song starts at its first pattern
    (3, [0, 1, FF], 1.86),
    (2, [0, 1, FF], 1.86),       # past the song length: not played
])
def test_played_ff_positions(length: int, orders: list[int], seconds: float) -> None:
    data = _mod(length, orders, 2)
    song = _load(data)
    assert song.get_song_duration() == pytest.approx(seconds)
    assert song.to_bytes() == data


@pytest.mark.parametrize(('restart', 'seconds'), [(127, 0.62), (0, 0.62), (1, 0.62), (2, 1.86)])
def test_played_ff_goes_on_at_the_restart_position(restart: int, seconds: float) -> None:
    data = bytearray(_mod(3, [0, FF, 1], 2))
    data[951] = restart
    song = _load(bytes(data))
    assert song.get_song_duration() == pytest.approx(seconds)
    assert song.to_bytes() == data


def test_jump_past_played_ff_plays_on() -> None:
    song = _load(_with_jump(_mod(3, [0, FF, 1], 2), 0, 2))
    assert song.get_song_duration() == pytest.approx(1.86)  # openmpt123: 00:01.859
    # pattern_seq keeps the 0xFF, so the order after it is sequence index 2
    assert [(r.sequence_idx, r.pattern_idx) for r in song.iter_playback_rows()] == [(0, 0), (2, 1), (2, 1)]
    song = _load(_with_jump(_mod(3, [0, FF, 1], 2), 0, 1))  # a jump onto it ends the song
    assert song.get_song_duration() == pytest.approx(0.62)
    song = _load(_with_jump(_mod(4, [0, 1, FF, 2], 3), 2, 1))  # pattern 2 is not reached
    assert song.get_song_duration() == pytest.approx(1.86)


def test_played_ff_the_file_stores_is_played() -> None:
    # The file size fits 256 patterns: 0xFF names a stored pattern (and 0xFE names one when it fits 255).
    song = _load(_mod(3, [0, FF, 1], 256))
    assert len(song.patterns) == 256 and song.get_song_duration() == pytest.approx(41.54)  # openmpt123: 41.539
    assert not any('0xFF' in w for w in song.load_warnings)
    song = _load(_mod(3, [0, FE, 1, FF], 256))
    assert song.get_song_duration() == pytest.approx(40.92)  # openmpt123: 40.919


@pytest.mark.parametrize('byte', [FE, FF])
def test_flt8_order_bytes_fe_ff_are_skipped(byte: int) -> None:
    # FLT8 orders name 4-channel halves: 0xFE / 0xFF name pattern 127, which the file does not store.
    data = bytearray(_mod(3, [0, byte, 2], 4))
    data[1080:1084] = b'FLT8'
    song = _load(bytes(data))
    assert song.pattern_seq == [0, 127, 1]
    assert song.get_song_duration() == pytest.approx(2.48)  # openmpt123: 00:02.480
