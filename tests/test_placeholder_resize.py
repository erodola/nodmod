"""A placeholder pattern (an order naming a pattern the file lacks) resized, or given a 669 speed or break row,
is a pattern of the song's own: saved and played, as one written into (#259)."""
from __future__ import annotations

import pytest

from nodmod import (Composer669Song, DIGISong, FARSong, IMFSong, OKTSong, PTMSong, S3MSong, STMSong, STPSong, STXSong,
                    ULTSong, load_song)
from nodmod.types import Pattern

from . import test_far

_EXTENSIONS = {S3MSong: 's3m', STMSong: 'stm', STXSong: 'stx', Composer669Song: '669', PTMSong: 'ptm',
               FARSong: 'far', ULTSong: 'ult', DIGISong: 'digi', OKTSong: 'okt', IMFSong: 'imf', STPSong: 'stp'}
_RESIZABLE = [FARSong, OKTSong, IMFSong, STPSong]
_FIXED_ROWS = [S3MSong, STMSong, STXSong, Composer669Song, PTMSong, ULTSong, DIGISong]


def _with_placeholder(cls):
    song = cls()
    first = song.patterns[0]
    placeholder = Pattern._from_cells(first.n_rows, first.n_channels, first._note_class, {})
    placeholder._unstored = True              # as the loaders mark an order naming a pattern the file lacks
    song.patterns.append(placeholder)
    song.set_sequence([0, 1])
    return song


def _reloaded(tmp_path, song):
    path = str(tmp_path / f'out.{_EXTENSIONS[type(song)]}')
    song.save(path)
    return load_song(path)


@pytest.mark.parametrize('cls', _RESIZABLE)
def test_resized_placeholder_is_saved_and_played(cls, tmp_path) -> None:
    song = _with_placeholder(cls)
    assert song.get_effective_row_count(1) == 0
    song.resize_pattern(1, 32)
    assert song.get_effective_row_count(1) == 32
    back = _reloaded(tmp_path, song)
    assert back.patterns[1].n_rows == 32 and back.get_effective_row_count(1) == 32
    assert back.get_song_duration() == pytest.approx(song.get_song_duration())


@pytest.mark.parametrize('cls', _RESIZABLE)
def test_placeholder_resized_back_stays_played(cls, tmp_path) -> None:
    song = _with_placeholder(cls)
    song.resize_pattern(1, 32)
    song.resize_pattern(1, 64)
    assert song.get_effective_row_count(1) == 64
    assert _reloaded(tmp_path, song).get_effective_row_count(1) == 64


@pytest.mark.parametrize('cls', _RESIZABLE + _FIXED_ROWS)
def test_resize_to_the_rows_it_has_leaves_a_placeholder_skipped(cls, tmp_path) -> None:
    song = _with_placeholder(cls)
    song.resize_pattern(1, song.patterns[1].n_rows)          # changes nothing, as writing an empty cell
    assert song.get_effective_row_count(1) == 0 and song.patterns[1]._unstored
    assert _reloaded(tmp_path, song).get_effective_row_count(1) == 0


@pytest.mark.parametrize(('method', 'value', 'played'), [('set_break_row', 10, 11), ('set_pattern_speed', 9, 64)])
def test_669_placeholder_given_a_speed_or_break_row_is_saved(method: str, value: int, played: int, tmp_path) -> None:
    song = _with_placeholder(Composer669Song)
    getattr(song, method)(1, value)
    assert song.get_effective_row_count(1) == played
    back = _reloaded(tmp_path, song)
    assert back.get_effective_row_count(1) == played
    assert (back.get_break_row(1), back.get_pattern_speed(1)) == (song.get_break_row(1), song.get_pattern_speed(1))
    unchanged = _with_placeholder(Composer669Song)
    getattr(unchanged, method)(1, getattr(unchanged, method.replace('set_', 'get_'))(1))   # the value it has
    assert unchanged.get_effective_row_count(1) == 0


def test_far_loaded_placeholder_resize_survives_save(tmp_path) -> None:
    # The report in #259, from a loaded file: order 1 names pattern 1, which the file lacks.
    song = load_song(test_far._write(tmp_path, test_far._build(patterns={0: test_far._pattern(32)}, orders=(0, 1))))
    assert song.pattern_seq == [0, 1] and song.get_effective_row_count(1) == 0
    song.resize_pattern(1, 16)
    back = _reloaded(tmp_path, song)
    assert back.patterns[1].n_rows == 16 and back.get_effective_row_count(1) == 16
