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


# The placeholders through _PlaceholderPatterns (#295 B3): the same rules as before ------------------------------

def test_missing_patterns_are_placeholders_of_the_shared_mixin() -> None:
    from nodmod.song import _PlaceholderPatterns
    song = _load(_cut())
    assert isinstance(song, _PlaceholderPatterns)
    assert [song._is_placeholder(pat) for pat in song.patterns] == [False, False, True]
    assert song._missing_patterns == frozenset({2})
    assert not hasattr(song, '_placeholders')


def test_a_placeholder_resized_to_its_rows_stays_one_and_resized_otherwise_is_owned() -> None:
    cut = _cut()
    song = _load(cut)
    song.resize_pattern(0, 64)                            # order 0 names the placeholder 2: nothing changes
    assert song._missing_patterns == frozenset({2}) and song.get_song_duration() == pytest.approx(64 * ROW)
    assert song.to_bytes() == _load(cut).to_bytes()
    song.resize_pattern(0, 32)
    assert song._missing_patterns == frozenset() and song.get_song_duration() == pytest.approx(96 * ROW)
    song.resize_pattern(0, 64)                            # back to 64 blank rows: still a pattern of its own
    assert song._missing_patterns == frozenset() and song.get_song_duration() == pytest.approx(128 * ROW)
    _, back = _reloaded(song)
    assert len(back.patterns) == 3 and back.get_song_duration() == pytest.approx(128 * ROW)


def test_a_placeholder_written_into_and_cleared_stays_owned() -> None:
    song = _load(_cut())
    song.set_note(0, 0, 3, 1, 'C-4')
    song.set_note(0, 0, 3, 0, '')
    assert song.is_pattern_empty(0)
    assert song._missing_patterns == frozenset() and song.get_song_duration() == pytest.approx(128 * ROW)
    _, back = _reloaded(song)
    assert len(back.patterns) == 3 and back.get_song_duration() == pytest.approx(128 * ROW)


def test_copies_of_a_placeholder_are_owned_and_copies_of_the_song_keep_it() -> None:
    song = _load(_cut())
    src = _load(_cut())
    idx = song.copy_pattern_from(src, 2)                  # the placeholder of another song: a pattern of its own
    assert idx == 3 and song._missing_patterns == frozenset({2})
    song = _load(_cut())
    song.insert_pattern(0)                                # a copy of order 0's pattern (the placeholder)
    assert song._missing_patterns == frozenset({2})
    copy = _load(_cut()).copy()
    assert copy._missing_patterns == frozenset({2}) and copy.get_song_duration() == pytest.approx(64 * ROW)


def test_a_song_pickled_with_a_placeholder_list_keeps_its_placeholders() -> None:
    import pickle
    song = _load(_cut())
    for pat in song.patterns:
        pat.__dict__.pop('_unstored', None)
    state = dict(song.__dict__)
    state['_placeholders'] = [song.patterns[2]]          # as nodmod 1.2.x pickled it
    old = AMSSong.__new__(AMSSong)
    old.__setstate__(pickle.loads(pickle.dumps(state)))
    assert old._missing_patterns == frozenset({2}) and old.get_song_duration() == pytest.approx(64 * ROW)
    assert old.to_bytes() == _load(_cut()).to_bytes()
    back = pickle.loads(pickle.dumps(_load(_cut())))
    assert back._missing_patterns == frozenset({2})
