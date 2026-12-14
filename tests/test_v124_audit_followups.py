"""Follow-ups to the v1.2.4 fixes (#280): DBM save's instrument check on empty cells, MTM's starting tempo on the
first pattern played, OKT's no-op resize, MDL's volume removal, and views unpickled from shorter states."""
from __future__ import annotations

import io
import pickle

import pytest

from nodmod import CellView, DBMSong, EffectView, MTMSong, OKTSong

from .test_mdl_edit_timing import ROW, _cell, _song


@pytest.mark.parametrize("value", [False, 0.0, True, 1.0])
def test_dbm_save_refuses_a_non_int_instrument_on_an_empty_cell(value) -> None:
    song = DBMSong()
    song.patterns[0].data[0][0].instrument_idx = value
    with pytest.raises(TypeError, match="must be an int"):
        song.to_bytes()


def test_dbm_save_takes_an_int_zero_instrument_on_an_empty_cell() -> None:
    song = DBMSong()
    data = song.to_bytes()
    song.patterns[0].data[0][0].instrument_idx = 0
    assert song.to_bytes() == data


def test_mtm_scale_tempo_writes_on_the_first_pattern_played() -> None:
    song = MTMSong()
    song.set_effect(0, 0, 3, 'F03')                      # speed commands only, none on the first row
    song.pattern_seq = [5, 0]                            # order 0 names a pattern the song does not have
    song.scale_tempo(1.2)
    row0 = [song.patterns[0].data[ch][0].effect for ch in range(song.n_channels)]
    assert row0[:2] == ['F96', 'F06']                    # tempo 150, and speed 6 keeping MultiTracker's rule off


def test_okt_resize_to_the_rows_a_pattern_has_keeps_it_lazy() -> None:
    song = OKTSong()
    song.set_note(0, 0, 1, 1, 'C-5')
    data = song.to_bytes()
    loaded = OKTSong()
    loaded.load(io.BytesIO(data))
    pat = loaded.patterns[0]
    assert pat._stored_cells() is not None
    loaded.resize_pattern(0, pat.n_rows)
    assert pat._stored_cells() is not None and loaded.to_bytes() == data
    loaded.resize_pattern(0, 16)
    assert pat.n_rows == 16 and len(pat.data[0]) == 16


def test_mdl_removing_the_volume_does_not_start_the_loop() -> None:
    song = _song('E61', 'G08', 40)                       # with a volume, the slide outranks the loop
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.set_volume_column(0, 0, 0, None)                # without one, the slide would move to the volume column
    assert _cell(song) == ('', 'G08', 0)                 # as set_note(..., volume=0) leaves it
    assert song.get_song_duration() == pytest.approx(64 * ROW)     # openmpt123: 7.68 s (7.80 s with the loop)
    song = _song('F03', 'G08', 40)                       # a command the cell plays stays
    song.set_volume_column(0, 0, 0, None)
    assert _cell(song) == ('F03', 'G08', 0)
    song = _song('E61', '', 40)
    song.set_volume_column(0, 0, 0, None)
    assert _cell(song) == ('E61', '', 0)


@pytest.mark.parametrize("view, short", [
    (CellView(0, 1, 2, 3, 4, 'C-5', 'F06', effect2='G01'), (0, 1, 2, 3, 4, 'C-5', 'F06')),
    (EffectView(0, 1, 2, 3, 'F06', 'F', 6, 0, 6, None, 'speed', 6), (0, 1, 2, 3, 'F06', 'F', 6, 0, 6, None)),
])
def test_views_unpickled_from_fewer_values_take_the_defaults(view, short) -> None:
    assert pickle.loads(pickle.dumps(view)) == view
    old = type(view).__new__(type(view))
    old.__setstate__(short)                              # as pickled by a version whose view lacked the last fields
    assert old == type(view)(*short)
    assert repr(old) == repr(type(view)(*short)) and hash(old) == hash(type(view)(*short))
