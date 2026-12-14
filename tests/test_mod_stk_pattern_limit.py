"""MOD: a 15-sample Soundtracker module holds patterns 0-63, so at most 64 patterns (#297).

Its orders name patterns 0-63 (a file whose orders name more does not read as one), so adding a 65th pattern and
saving an order past 63 are refused.
"""
from __future__ import annotations

import copy
import io
import os

import pytest

from nodmod import MODSong, load_song, load_song_from_bytes

from .test_mod_soundtracker import _stk_file


def _stk(tmp_dir: str) -> MODSong:
    path = os.path.join(tmp_dir, "stk.mod")
    _stk_file(path, {}, orders=[0, 1])
    song = load_song(path)
    assert isinstance(song, MODSong) and song.n_sample_slots == 15
    return song


# #297 ----------------------------------------------------------------------------------------------------------------

def test_a_15_sample_song_refuses_the_65th_pattern(tmp_dir: str) -> None:
    song = _stk(tmp_dir)
    while len(song.patterns) < 64:
        song.add_pattern()
    song.add_to_sequence(63)
    for add in (song.add_pattern, lambda: song.duplicate_pattern(0), lambda: song.insert_pattern(0),
                lambda: song.copy_pattern_from(song, 0)):
        with pytest.raises(ValueError, match="15-sample Soundtracker MOD files hold at most 64 patterns"):
            add()
    assert len(song.patterns) == 64
    again = load_song_from_bytes(song.to_bytes(), filename="stk.mod")
    assert isinstance(again, MODSong) and again.n_sample_slots == 15
    assert len(again.patterns) == 64 and again.pattern_seq == song.pattern_seq


def test_a_15_sample_song_saves_no_order_past_63(tmp_dir: str) -> None:
    song = _stk(tmp_dir)
    while len(song.patterns) < 64:
        song.add_pattern()
    song.patterns.append(copy.deepcopy(song.patterns[0]))       # past the edit checks: 65 patterns
    with pytest.raises(OverflowError, match=r"Too many patterns \(65\)\. A 15-sample Soundtracker MOD holds up to 64"):
        song.to_bytes()
    del song.patterns[64]
    song.pattern_seq = [0, 64]
    with pytest.raises(ValueError, match="Order 1 names pattern 64, which cannot be saved: a 15-sample Soundtracker "
                                         "order holds patterns 0-63"):
        song.to_bytes()


def test_a_converted_song_takes_more_patterns(tmp_dir: str) -> None:
    song = _stk(tmp_dir)
    while len(song.patterns) < 64:
        song.add_pattern()
    song.convert_to_31_samples()
    song.add_pattern()
    song.add_to_sequence(64)
    again = load_song_from_bytes(song.to_bytes(), filename="pt.mod")
    assert isinstance(again, MODSong) and again.n_sample_slots == 31 and len(again.patterns) == 65


def test_saved_bytes_of_a_15_sample_song_are_unchanged(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "stk.mod")
    _stk_file(path, {}, orders=[0, 1])
    with open(path, "rb") as f:
        data = f.read()
    song = MODSong()
    song.load(io.BytesIO(data))
    assert song.to_bytes() == data
