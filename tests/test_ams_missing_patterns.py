"""A Velvet Studio file that ends before patterns its orders name saves them unplayed (#253).

Players skip orders naming a pattern the file does not store. The cut file
below plays pattern 1 only (openmpt123: 7.68 s); saved with its missing pattern
stored as an empty one it played twice as long (15.36 s). Durations were
checked against openmpt123.
"""
from __future__ import annotations

import struct

import pytest

from nodmod import AMSSong, load_song_from_bytes

from .test_ams import ROW, _v2

N_C4 = 2 + 48
_COUNT = 7 + 8 + 3          # the pattern count's offset: magic, the song name 'crafted', version and instruments


def _cut(orders=(2, 1)) -> bytes:
    """Patterns 0 and 1 stored (a note in 1), and the file ends before pattern 2."""
    full = _v2([(64, {}), (64, {(0, 0): (N_C4, 1, [])}), (64, {})], list(orders))
    return full[:-(4 + 3 + 64)]


def _load(data: bytes) -> AMSSong:
    song = load_song_from_bytes(data, filename='cut.ams')
    assert isinstance(song, AMSSong)
    return song


def _reloaded(song: AMSSong) -> tuple[bytes, AMSSong]:
    data = song.to_bytes()
    back = _load(data)
    assert back.to_bytes() == data
    return data, back


def test_an_unchanged_save_keeps_the_missing_pattern_unplayed() -> None:
    cut = _cut()
    song = _load(cut)
    assert song.load_warnings == ["The file ends before pattern 2; the orders naming the missing patterns are "
                                  "skipped, and saving keeps them skipped while those patterns stay empty."]
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    data, back = _reloaded(song)
    assert data == cut[:_COUNT] + struct.pack('<H', 2) + cut[_COUNT + 2:]     # the file as loaded, storing 2
    assert back.pattern_seq == [2, 1] and len(back.patterns) == 2
    assert back.get_song_duration() == pytest.approx(64 * ROW)                # openmpt123: 7.68 s (was 15.36 s)
    song.version = 0x130                                                      # as Extreme's Tracker 1.x too
    _, back = _reloaded(song)
    assert back.pattern_seq == [2, 1] and back.get_song_duration() == pytest.approx(64 * ROW)


def test_a_missing_pattern_before_a_stored_one_is_stored_but_not_played() -> None:
    song = _load(_cut())
    song.add_pattern()                                    # pattern 3, after the placeholder 2
    song.set_note(2, 0, 3, 1, 'C-4')
    assert song.get_song_duration() == pytest.approx(128 * ROW)
    _, back = _reloaded(song)
    assert len(back.patterns) == 4 and back.pattern_seq == [4, 1, 3]       # 2 is stored, its order skipped
    assert back.is_pattern_empty(1) is False and all(note.is_empty() for column in back.patterns[2].data
                                                     for note in column)
    assert back.get_song_duration() == pytest.approx(128 * ROW)            # openmpt123: 15.36 s


def test_missing_patterns_written_into_are_saved_and_played() -> None:
    song = _load(_cut())
    song.set_note(0, 0, 3, 1, 'C-4')                      # order 0 names the missing pattern 2
    assert song.get_song_duration() == pytest.approx(128 * ROW)
    _, back = _reloaded(song)
    assert len(back.patterns) == 3 and back.pattern_seq == [2, 1]
    assert back.get_song_duration() == pytest.approx(128 * ROW)


def test_a_file_missing_every_pattern_stores_one_unplayed() -> None:
    song = _load(_v2([(64, {}), (64, {})], [0, 1, 0])[:-2 * (4 + 3 + 64)])
    assert song.get_song_duration() == 0
    _, back = _reloaded(song)
    assert len(back.patterns) == 1 and back.pattern_seq == [2, 1, 2]       # the format stores one at least
    assert back.get_song_duration() == 0                                   # openmpt123: 0 s
