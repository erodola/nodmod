"""Placeholder patterns (orders naming patterns a file lacks) once written into and cleared again (#243)."""
from __future__ import annotations

import pytest

from nodmod import Composer669Song, S3MSong, STMSong, STXSong, load_song
from nodmod.types import Pattern

from . import test_far, test_ptm, test_ult


def _s3m_with_placeholder(tmp_path) -> str:
    song = S3MSong()
    song.add_pattern()
    song.set_sequence([0, 1])
    path = tmp_path / 'unstored.s3m'
    song.save(str(path))
    data = bytearray(path.read_bytes())
    data[97] = 5                      # order 1 names pattern 5; the file stores patterns 0-1
    path.write_bytes(bytes(data))
    return str(path)


def test_s3m_written_placeholder_stays_played_once_cleared(tmp_path) -> None:
    song = load_song(_s3m_with_placeholder(tmp_path))
    assert song.pattern_seq == [0, 5] and song.get_effective_row_count(1) == 0       # skipped, as in players
    song.set_note(1, 0, 0, 1, 'C-5')
    assert song.get_effective_row_count(1) == 64
    song.clear_pattern(1)
    assert song.get_effective_row_count(1) == 64                                       # still a pattern of its own
    out = str(tmp_path / 'out.s3m')
    song.save(out)
    back = load_song(out)
    assert back.pattern_count == 6 and back.get_effective_row_count(1) == 64          # saved, and played


def test_s3m_untouched_placeholder_is_still_skipped(tmp_path) -> None:
    song = load_song(_s3m_with_placeholder(tmp_path))
    song.set_note(0, 0, 0, 1, 'C-5')          # an edit elsewhere
    song.clear_pattern(1)                     # clearing a blank placeholder writes nothing into it
    assert song.get_effective_row_count(1) == 0
    copy = song.copy()
    copy.set_note(1, 0, 0, 1, 'C-5')
    copy.clear_pattern(1)
    assert copy.get_effective_row_count(1) == 64 and song.get_effective_row_count(1) == 0   # the copy's own


def test_s3m_reloaded_song_collects_its_own_placeholders(tmp_path) -> None:
    song = S3MSong()
    song.set_note(0, 0, 0, 1, 'C-5')                # the scan of the new song's patterns
    song.load(_s3m_with_placeholder(tmp_path))
    song.set_note(1, 0, 0, 1, 'C-5')
    song.clear_pattern(1)
    assert song.get_effective_row_count(1) == 64


def _written_then_cleared(song, seq: int) -> tuple[int, int, int]:
    skipped = song.get_effective_row_count(seq)
    song.set_note(seq, 0, 0, 1, 'C-5')
    written = song.get_effective_row_count(seq)
    song.clear_pattern(seq)
    return skipped, written, song.get_effective_row_count(seq)


def test_ptm_written_placeholder_stays_played(tmp_path) -> None:
    data = test_ptm._build(orders=(0, 1, 5), patterns=(b'\x00' * 64, b'\x00' * 64))
    song = load_song(test_ptm._write(tmp_path, data))
    assert song.pattern_seq == [0, 1, 5] and _written_then_cleared(song, 2) == (0, 64, 64)


def test_ult_written_placeholder_stays_played(tmp_path) -> None:
    song = load_song(test_ult._write(tmp_path, test_ult._build(orders=(0, 3))))
    assert song.pattern_seq == [0, 3] and _written_then_cleared(song, 1) == (0, 64, 64)


def test_far_written_placeholder_between_stored_patterns_stays_played(tmp_path) -> None:
    data = test_far._build(patterns={0: test_far._pattern(32), 2: test_far._pattern(10)}, orders=(0, 2, 1))
    song = load_song(test_far._write(tmp_path, data))
    assert song.pattern_seq == [0, 2, 1] and _written_then_cleared(song, 2) == (0, 64, 64)
    out = test_far._write(tmp_path, b'', 'out.far')
    song.save(out)
    assert load_song(out).get_effective_row_count(2) == 64


@pytest.mark.parametrize('cls', [STMSong, STXSong, Composer669Song])
def test_scream_tracker_family_written_placeholder_stays_played(cls) -> None:
    song = cls()
    first = song.patterns[0]
    placeholder = Pattern._from_cells(first.n_rows, first.n_channels, first._note_class, {})
    placeholder._unstored = True              # as the loaders mark an order naming a pattern the file lacks
    song.patterns.append(placeholder)
    song.set_sequence([0, 1])
    assert _written_then_cleared(song, 1) == (0, 64, 64)
