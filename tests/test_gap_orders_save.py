"""MOD and SoundFX: an order naming a pattern the song does not have is refused on save, unless its value names
no stored pattern (#284).

Such a file stores every pattern up to the highest one its orders name, so it would hold a blank pattern there,
which plays; in the song, such an order plays no rows. The saved file and the song must agree.
"""
from __future__ import annotations

import io
import os

import pytest

from nodmod import MODSong, SFXSong, load_song, load_song_from_bytes

from .test_mod_flt8_limit_and_song_length import _flt8
from .test_mod_soundtracker import _stk_file


def _song(cls):
    song = cls()
    if not song.patterns:
        song.add_pattern()
    song.set_sample_pcm(1, bytes(range(0, 256, 2)) * 8)     # sample data follows the patterns
    return song


def _rows(song) -> list[int]:
    return [song.get_effective_row_count(i) for i in range(len(song.pattern_seq))]


def _agrees_with_its_file(song) -> None:
    back = load_song_from_bytes(song.to_bytes())
    assert back.pattern_seq == song.pattern_seq and _rows(back) == _rows(song)
    assert back.get_song_duration() == pytest.approx(song.get_song_duration())


@pytest.mark.parametrize("cls", [MODSong, SFXSong])
def test_an_order_naming_a_missing_pattern_is_refused_on_save(cls) -> None:
    song = _song(cls)
    song.pattern_seq = [0, 3, 0]
    assert _rows(song) == [64, 0, 64]                                   # in the song, the order plays no rows
    target = io.BytesIO()
    with pytest.raises(ValueError, match="Order 1 names pattern 3, which the song does not have"):
        song.save(target)
    assert target.getvalue() == b""                                     # nothing written
    for _ in range(3):
        song.add_pattern()
    song.pattern_seq = [0, 3, 0]
    assert _rows(song) == [64, 64, 64]
    _agrees_with_its_file(song)


def test_mod_orders_naming_no_stored_pattern_still_save() -> None:
    song = _song(MODSong)
    song.pattern_seq = [0, 130, 0]                                      # 128 and up: no stored pattern
    assert _rows(song) == [64, 0, 64]
    _agrees_with_its_file(song)


def test_flt8_orders_below_64_must_name_a_pattern() -> None:
    song = _flt8()
    song.pattern_seq = [0, 10]
    with pytest.raises(ValueError, match="Order 1 names pattern 10"):
        song.to_bytes()
    song.pattern_seq = [0, 70]                                          # a half from 128 on: no stored pattern
    _agrees_with_its_file(song)


def test_a_15_sample_mod_has_no_order_naming_no_stored_pattern(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "stk.mod")
    _stk_file(path, {}, orders=[0, 1])
    song = load_song(path)
    assert isinstance(song, MODSong) and song.soundtracker_version is not None
    song.pattern_seq = [0, 1, 200]
    with pytest.raises(ValueError, match="Order 2 names pattern 200"):
        song.to_bytes()
