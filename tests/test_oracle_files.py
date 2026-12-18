"""The files the openmpt123 oracle tier takes from its folder, and the subsongs it compares (#351)."""
from __future__ import annotations

import os

import pytest

from nodmod import MEDSong, MODSong

from . import test_oracle_openmpt as oracle
from .openmpt_helpers import needs_openmpt, openmpt_subsongs, seconds


def test_oracle_takes_octamed_files_whatever_their_name(tmp_path) -> None:
    names = {'song.med': 0, 'song.mmd1': 1, 'med.song': 2, 'noextension': 3, 'song.bin': 1}
    for name, version in names.items():
        song = MEDSong()
        song.version = version
        (tmp_path / name).write_bytes(song.to_bytes())
    (tmp_path / 'README.md').write_text('MMD1 files')
    (tmp_path / 'short').write_bytes(b'MM')
    files = oracle._oracle_files(str(tmp_path))
    assert sorted(p.name for p in files) == ['med.song', 'noextension', 'song.bin', 'song.med', 'song.mmd1']
    text = oracle.missing_formats(files)
    assert '20 of 21 formats' in text and ' med' not in text.split(';')[0] and text.endswith('OctaMED versions: MMDC')
    (tmp_path / 'song.mod').write_bytes(MODSong().to_bytes())
    os.remove(tmp_path / 'med.song')
    text = oracle.missing_formats(oracle._oracle_files(str(tmp_path)))
    assert '19 of 21 formats' in text and text.endswith('OctaMED versions: MMD2, MMDC')


def _two_subsongs(second_note: str = 'C-5', second_rows: int = 32) -> bytes:
    """A MOD whose first order jumps back to itself, with a second song behind it."""
    song = MODSong()
    song.load_sample_from_raw([0.5, -0.5] * 2000, 1)
    song.add_pattern()
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_effect(0, 1, 63, 'B00')
    song.set_note(1, 0, 0, 1, second_note)
    song.set_effect(1, 1, second_rows - 1, 'B01')
    return song.to_bytes()


def test_seconds_reads_openmpt123_durations() -> None:
    assert seconds('00:07.680') == 7.68 and seconds('04:57.773') == 297.773 and seconds('1:00:01.500') == 3601.5


@needs_openmpt
def test_openmpt_subsongs_lists_every_subsong(tmp_path) -> None:
    path = tmp_path / 'two.mod'
    path.write_bytes(_two_subsongs())
    assert openmpt_subsongs(path) == pytest.approx([7.68, 3.84], abs=0.01)
    assert len(openmpt_subsongs(path, 1)) == 1
    (tmp_path / 'text.mod').write_text('no module')
    assert openmpt_subsongs(tmp_path / 'text.mod') == []


@needs_openmpt
def test_oracle_compares_the_subsongs_past_the_first(tmp_path, monkeypatch) -> None:
    path, same, other = (tmp_path / name for name in ('a.mod', 'same.mod', 'other.mod'))
    path.write_bytes(_two_subsongs())
    same.write_bytes(path.read_bytes())
    other.write_bytes(_two_subsongs('E-5'))              # only the second subsong sounds different
    song = oracle._load(path)
    oracle._assert_same_render(song, path, same, tmp_path)
    with pytest.raises(AssertionError, match='subsong 1: renders differ'):
        oracle._assert_same_render(song, path, other, tmp_path)
    monkeypatch.setattr(oracle, 'MAX_SUBSONGS', 1)       # (the cap)
    oracle._assert_same_render(song, path, other, tmp_path)
