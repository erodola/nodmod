"""get_effective_row_count() is 0 for an order that plays no pattern, in every format (#271).

An order naming a pattern the file does not store is skipped, and a played MOD order byte of 0xFF naming none
ends the song (#263): either way the order plays no rows, as the timing has it.
"""
from __future__ import annotations

import pytest

import nodmod
from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)
from nodmod import playback

from .test_mod_high_order_bytes import _load, _mod

_ALL = [MODSong, XMSong, MTMSong, DIGISong, OKTSong, SFXSong, STPSong, S3MSong, STMSong, STXSong, ITSong,
        Composer669Song, PTMSong, FARSong, ULTSong, IMFSong, MPTMSong, DBMSong, MDLSong, AMSSong, MEDSong]
# Formats whose saved files keep an order naming a pattern they do not store.
_SAVED_MISSING = [XMSong, ITSong, MPTMSong, DBMSong, MDLSong, AMSSong]


def _played_rows(song) -> dict[int, int]:
    """The rows each order plays, one per repeat, as the timing has them."""
    rows: dict[int, int] = {}
    for row in playback.simulate(song._timing_setup()):
        rows[row.order_idx] = rows.get(row.order_idx, 0) + 1
    return rows


@pytest.mark.parametrize('orders', [[0, 200, 1], [0, 0xFF, 1], [0, 0xFE, 1]])
def test_mod_order_naming_no_stored_pattern(orders) -> None:
    song = _load(_mod(3, orders, 2))
    assert song.get_effective_row_count(1) == song.get_effective_row_count(1, include_loops=False) == 0
    assert song.get_effective_row_count(0) == 1
    assert song.get_effective_row_count(2) == 2        # (0xFF ends the song before it: its own rows count)
    assert _played_rows(song).get(1, 0) == 0


def test_mod_rows_match_the_timing_up_to_a_played_ff() -> None:
    song = _load(_mod(4, [0, 200, 1, 0xFF], 2))
    assert [song.get_effective_row_count(i) for i in range(4)] == [1, 0, 2, 0]
    assert _played_rows(song) == {0: 1, 2: 2}


@pytest.mark.parametrize('cls', _ALL, ids=lambda c: c.__name__)
def test_order_naming_a_missing_pattern_in_memory(cls) -> None:
    song = cls()
    song.pattern_seq = [0, 5, 0]
    assert song.get_effective_row_count(1) == 0
    assert song.get_effective_row_count(0) == song.get_effective_row_count(2) == 64
    with pytest.raises(IndexError):
        song.get_effective_row_count(3)
    with pytest.raises(IndexError):
        song.get_effective_row_count(-1)


@pytest.mark.parametrize('cls', _SAVED_MISSING, ids=lambda c: c.__name__)
def test_order_naming_a_missing_pattern_in_a_file(cls) -> None:
    song = cls()
    song.pattern_seq = [0, 5, 0]
    loaded = nodmod.load_song_from_bytes(song.to_bytes(), filename='x.' + song.file_extension)
    assert loaded.pattern_seq == [0, 5, 0] and len(loaded.patterns) == 1
    assert [loaded.get_effective_row_count(i) for i in range(3)] == [64, 0, 64]
    assert loaded.get_song_duration() == pytest.approx(song.get_song_duration())


def test_editing_an_order_naming_no_pattern_says_it_plays_no_rows() -> None:
    song = _load(_mod(3, [0, 0xFF, 1], 2))
    with pytest.raises(IndexError, match='plays no rows'):
        song.set_effect(1, 0, 0, 'F06')
