"""Loaded XM/S3M/IT patterns keep their stored cells until ``pattern.data`` is first used (#82)."""
from __future__ import annotations

import copy
import os
import pickle

import pytest

import nodmod
from nodmod import ITSong, load_song, load_song_from_bytes
from nodmod.types import Pattern, S3MNote
from .test_helpers import assert_true

MUSIC = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'music')


def _it_file(tmp_dir: str) -> str:
    song = ITSong()
    song.load_sample_from_raw([0.5, -0.5] * 50, 1)
    song.set_note(0, 2, 0, 1, 'C-5')
    song.set_effect(0, 3, 1, 'A04')
    path = os.path.join(tmp_dir, 'a.it')
    song.save(path)
    return path


@pytest.mark.parametrize('name', ['catch_22.xm', 'celestial_lullabye.s3m', None])
def test_scans_do_not_build_grids_and_edits_still_work(name, tmp_dir: str) -> None:
    path = os.path.join(MUSIC, name) if name else _it_file(tmp_dir)
    song = load_song(path)
    built = lambda: sum(1 for pat in song.patterns if pat._stored_cells() is None)  # noqa: E731
    assert_true(built() == 0, "nothing built at load")
    duration = song.get_song_duration()
    song.get_used_samples()
    assert_true(built() == 0, "lengths and used samples read the stored cells")
    pat_idx = song.pattern_seq[0]
    data = song.patterns[pat_idx].data
    assert_true(len(data) == song.patterns[pat_idx].n_channels and built() == 1, "the grid is built when used")
    clone = pickle.loads(pickle.dumps(song))
    assert_true(clone.diff(song) == [] and copy.deepcopy(song).diff(song) == [], "pickle and deepcopy keep the cells")
    assert_true(abs(clone.get_song_duration() - duration) < 1e-9, "same length")
    song.set_effect(0, 0, 0, song.get_note_raw(0, 0, 0).effect or '')
    out = os.path.join(tmp_dir, 'out' + os.path.splitext(path)[1])
    song.save(out)
    assert_true(load_song(out).diff(song) == [], "saved as edited")


def test_pattern_cells_and_old_pickles() -> None:
    a, b = S3MNote(1, 'C-5', 'A06'), S3MNote(2, 'D-5')
    pat = Pattern._from_cells(4, 3, S3MNote, {2: {1: a}, 0: {1: b, 3: S3MNote(effect='C00')}})
    rows = pat._rows_of_cells()
    assert_true([c for c, _ in rows[1]] == [0, 2] and rows[0] == [], "rows list stored cells in channel order")
    assert_true(pat.data[2][1] is a and pat.data[1][0].is_empty() and pat._rows_of_cells() is None, "grid built")
    pat.data[1][2].effect = 'A03'
    assert_true(pat.data[1][2].effect == 'A03', "edits stay")
    old = Pattern.__new__(Pattern)
    old.__setstate__({'n_rows': 1, 'n_channels': 1, 'data': [[S3MNote(effect='A01')]]})  # nodmod 1.1.1 pickle
    assert_true(old.data[0][0].effect == 'A01', "old pickles load")


_LAZY_LOADS = ['MODSong', 'MTMSong', 'STPSong', 'PTMSong', 'FARSong', 'Composer669Song', 'STMSong', 'STXSong',
               'DIGISong', 'OKTSong', 'SFXSong']


@pytest.mark.parametrize('cls_name', _LAZY_LOADS)
def test_more_formats_load_unbuilt_patterns(cls_name: str, tmp_dir: str) -> None:
    """#199: these formats load stored cells only; scans and an untouched save do not build the grids."""
    song = getattr(nodmod, cls_name)()
    sample = song.load_sample_from_raw(bytes(range(0, 200, 2)), 1)
    sample = sample[0] if isinstance(sample, (list, tuple)) else sample
    song.set_note(0, 1, 2, sample, 'C-4')
    if cls_name != 'SFXSong':      # (SoundFX has no speed command)
        song.set_speed(0, 0, 4, 3)
    data = song.to_bytes()
    loaded = load_song_from_bytes(data)
    built = lambda: sum(1 for pat in loaded.patterns if pat._stored_cells() is None)  # noqa: E731
    assert_true(built() == 0, "nothing built at load")
    assert_true(abs(loaded.get_song_duration() - song.get_song_duration()) < 1e-9, "same length")
    assert_true(loaded.get_used_samples() == song.get_used_samples(), "same samples used")
    assert_true(loaded.to_bytes() == data and built() == 0, "an untouched save keeps the bytes, grids unbuilt")
    pat = loaded.patterns[loaded.pattern_seq[0]]
    assert_true(pat.data[1][2].period == 'C-4' and pat.data[0][0].is_empty() and built() == 1, "built when used")
    assert_true(loaded.diff(song) == [] and loaded.to_bytes() == data, "the built grid saves the same")
    loaded.set_note(0, 2, 3, sample, 'D-4')
    out = os.path.join(tmp_dir, f"out.{loaded.file_extension}")
    loaded.save(out)
    assert_true(load_song(out).diff(loaded) == [], "an edit saves")


@pytest.mark.parametrize('cls_name', ['XMSong', 'S3MSong', 'ITSong', 'MPTMSong', 'ULTSong', 'IMFSong'])
def test_untouched_saves_do_not_build_grids(cls_name: str) -> None:
    """#200: saving a loaded song unchanged encodes the stored cells; the grids stay unbuilt."""
    from .test_save_stability import _generated
    song = _generated(getattr(nodmod, cls_name))
    song.set_effect(0, 2, 8, 'A04' if cls_name in ('S3MSong', 'ITSong', 'MPTMSong') else 'F04')
    data = song.to_bytes()
    loaded = load_song_from_bytes(data)
    built = lambda: sum(1 for pat in loaded.patterns if pat._stored_cells() is None)  # noqa: E731
    assert_true(loaded.to_bytes() == data and built() == 0, "the same bytes, grids unbuilt")
    loaded.patterns[loaded.pattern_seq[0]].data   # noqa: B018  (built: saved from the grid)
    assert_true(built() == 1 and loaded.to_bytes() == data, "a built grid saves the same")


@pytest.mark.parametrize('cls_name', ['AMSSong', 'PTMSong', 'ULTSong'])
def test_repeated_pitches_share_text_but_edit_independently(cls_name: str) -> None:
    """#352: a loaded pitch needs one string, even when it occurs in many stored cells."""
    from .test_save_stability import _generated
    song = _generated(getattr(nodmod, cls_name))
    song.set_note(0, 0, 2, 1, 'C-5')
    song.set_speed(0, 1, 4, 3)
    raw = song.to_bytes()
    loaded = load_song_from_bytes(raw)
    assert loaded.get_song_duration() == song.get_song_duration()
    assert loaded.to_bytes() == raw
    cells = loaded.patterns[0]._stored_cells()
    assert cells is not None
    assert cells[0][0].period is cells[0][2].period
    clone = pickle.loads(pickle.dumps(loaded.copy()))
    assert clone.to_bytes() == raw and clone.patterns[0]._stored_cells() is not None
    column = clone.patterns[0].data[0]
    assert clone.to_bytes() == raw
    column[2].period = 'D-5'
    assert column[0].period == 'C-5'
    assert load_song_from_bytes(clone.to_bytes()).diff(clone) == []
    column[2].period = 'C-5'
    assert clone.to_bytes() == loaded.to_bytes() == raw


@pytest.mark.parametrize('name', ['spice_it_up.mod', 'catch_22.xm', 'celestial_lullabye.s3m'])
def test_played_cells_build_no_grid(name: str) -> None:
    """#351: the cells of the rows played are read from the stored cells, and are those of the built patterns."""
    lazy, built = load_song(os.path.join(MUSIC, name)), load_song(os.path.join(MUSIC, name))
    for pat in built.patterns:
        assert pat.data
    for resolved in (True, False):
        rows = list(lazy.iter_playback_rows(include_cells=True, resolved=resolved))
        assert rows == list(built.iter_playback_rows(include_cells=True, resolved=resolved))
        assert all(len(row.cells) == lazy.patterns[row.pattern_idx].n_channels for row in rows)
    assert all(pat._stored_cells() is not None for pat in lazy.patterns)


@pytest.mark.parametrize('cls', ['XMSong', 'S3MSong', 'ITSong', 'MPTMSong', 'MEDSong'])
def test_played_cells_resolve_memory_lazily(cls: str) -> None:
    song = getattr(nodmod, cls)()
    if cls == 'XMSong':
        song.load_sample_from_raw(song.new_instrument('a'), bytes(100), sample_width=1)
    else:
        song.load_sample_from_raw(bytes(100), 1)
    song.set_note(0, 1, 2, 1, 'C-5')
    song.set_note(0, 1, 5, 0, 'D-5')
    loaded = load_song_from_bytes(song.to_bytes())
    rows = list(loaded.iter_playback_rows(include_cells=True))
    assert rows[5].cells[1].instrument_idx == rows[2].cells[1].instrument_idx == 1
    assert rows[5].cells[0].period == '' and [cell.channel for cell in rows[5].cells] == list(range(len(rows[5].cells)))
    assert all(pat._stored_cells() is not None for pat in loaded.patterns)
