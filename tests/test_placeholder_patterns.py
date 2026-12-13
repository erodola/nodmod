"""Placeholder patterns (orders naming patterns a file lacks) once written into and cleared again (#243, #249),
and their copies (#250)."""
from __future__ import annotations

import struct

import pytest

from nodmod import (Composer669Song, DIGISong, FARSong, IMFSong, OKTSong, PTMSong, S3MSong, STMSong, STPSong, STXSong,
                    ULTSong, load_song)
from nodmod.types import Pattern

from . import test_digi, test_far, test_imf, test_ptm, test_stp, test_ult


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


# DIGI, OKT, IMF and STP placeholders follow the same rule (#249).

def _digi_with_placeholder(tmp_path) -> str:
    song = test_digi._song()
    path = tmp_path / 'a.digi'
    song.save(str(path))
    data = bytearray(path.read_bytes())
    data[47] = 2                                     # three orders...
    data[48 + 2] = 9                                 # ...the last names pattern 9, not stored
    path.write_bytes(bytes(data))
    return str(path)


def test_digi_written_placeholder_stays_played(tmp_path) -> None:
    song = load_song(_digi_with_placeholder(tmp_path))
    assert song.pattern_seq == [0, 1, 9] and _written_then_cleared(song, 2) == (0, 64, 64)
    out = str(tmp_path / 'out.digi')
    song.save(out)
    back = load_song(out)
    assert len(back.patterns) == 10 and back.get_effective_row_count(2) == 64


def test_digi_reloaded_song_collects_its_own_placeholders(tmp_path) -> None:
    song = DIGISong()
    song.set_note(0, 0, 0, 1, 'C-5')                # the scan of the new song's patterns
    song.load(_digi_with_placeholder(tmp_path))
    assert _written_then_cleared(song, 2) == (0, 64, 64)
    untouched = load_song(_digi_with_placeholder(tmp_path))
    untouched.set_note(0, 0, 0, 1, 'C-5')            # an edit elsewhere
    untouched.clear_pattern(2)                       # clearing a blank placeholder writes nothing into it
    assert untouched.get_effective_row_count(2) == 0


def test_imf_written_placeholder_stays_played(tmp_path) -> None:
    song = load_song(test_imf._write(tmp_path, test_imf._build(orders=(0, 1))))    # pattern 1 is not in the file
    assert song.pattern_seq == [0, 1] and _written_then_cleared(song, 1) == (0, 64, 64)
    assert len(test_imf._reloaded(tmp_path, song).patterns) == 2


def test_imf_written_pattern_of_0_rows_stays_played(tmp_path) -> None:
    # A stored pattern of 0 rows is read as a skipped placeholder that saves back as stored.
    data = test_imf._build(orders=(0, 1), patterns=[test_imf._pattern({}), struct.pack('<2H', 4, 0)])
    song = load_song(test_imf._write(tmp_path, data))
    assert _written_then_cleared(song, 1) == (0, 64, 64)
    back = test_imf._reloaded(tmp_path, song)
    assert back.patterns[1].n_rows == 64 and back.get_effective_row_count(1) == 64


def test_stp_written_placeholder_stays_played(tmp_path) -> None:
    song = load_song(test_stp._write(tmp_path, test_stp._build({0: (4, 4, {})}, orders=(0, 2))))
    assert song.patterns[1]._unstored and song.patterns[2]._unstored
    assert _written_then_cleared(song, 1) == (0, 64, 64)
    assert not song.patterns[2]._unstored and song.patterns[1]._unstored          # pattern 1: not written
    path = test_stp._write(tmp_path, b'', 'out.stp')
    song.save(path)
    assert load_song(path).get_effective_row_count(1) == 64


@pytest.mark.parametrize('cls', [DIGISong, OKTSong, IMFSong, STPSong])
def test_written_placeholder_stays_played(cls) -> None:
    song = cls()
    first = song.patterns[0]
    placeholder = Pattern._from_cells(64, first.n_channels, first._note_class, {})
    placeholder._unstored = True
    song.patterns.append(placeholder)
    song.set_sequence([0, 1])
    assert _written_then_cleared(song, 1) == (0, 64, 64)
    copy = song.copy()
    assert copy.get_effective_row_count(1) == 64


# A copy of a placeholder is a new pattern of the song's own, not a second placeholder (#250).

_PLACEHOLDER_FORMATS = [S3MSong, STMSong, STXSong, Composer669Song, PTMSong, FARSong, ULTSong,
                        DIGISong, OKTSong, IMFSong, STPSong]


def _with_placeholder(cls):
    song = cls()
    first = song.patterns[0]
    placeholder = Pattern._from_cells(first.n_rows, first.n_channels, first._note_class, {})
    placeholder._unstored = True              # as the loaders mark an order naming a pattern the file lacks
    song.patterns.append(placeholder)
    song.set_sequence([0, 1])
    return song


@pytest.mark.parametrize('how', ['duplicate_pattern', 'insert_pattern', 'copy_pattern_from'])
@pytest.mark.parametrize('cls', _PLACEHOLDER_FORMATS)
def test_copy_of_a_placeholder_is_played(cls, how: str) -> None:
    song = _with_placeholder(cls)
    rows = song.patterns[0].n_rows
    if how == 'copy_pattern_from':
        new_idx = song.copy_pattern_from(_with_placeholder(cls), 1)
    else:
        new_idx = getattr(song, how)(1)
    assert new_idx == 2 and not getattr(song.patterns[2], '_unstored', False)
    seq = song.pattern_seq.index(2)
    assert song.get_effective_row_count(seq) == rows
    # The placeholder itself: skipped as before, except where a pattern stored after it makes
    # the file store it too (all but FAR and STP, which store each pattern in its own slot).
    assert song.get_effective_row_count(song.pattern_seq.index(1)) == (0 if cls in (FARSong, STPSong) else rows)


def test_s3m_duplicate_of_a_placeholder_is_saved(tmp_path) -> None:
    song = load_song(_s3m_with_placeholder(tmp_path))
    song.duplicate_pattern(1)
    assert song.pattern_seq == [0, 5, 6] and [song.get_effective_row_count(i) for i in range(3)] == [64, 64, 64]
    out = str(tmp_path / 'out.s3m')
    song.save(out)
    back = load_song(out)
    assert back.pattern_count == 7 and [back.get_effective_row_count(i) for i in range(3)] == [64, 64, 64]


def test_imf_duplicate_of_a_pattern_of_0_rows_is_played(tmp_path) -> None:
    data = test_imf._build(orders=(0, 1), patterns=[test_imf._pattern({}), struct.pack('<2H', 4, 0)])
    song = load_song(test_imf._write(tmp_path, data))
    song.duplicate_pattern(1)
    assert [song.get_effective_row_count(i) for i in range(3)] == [64, 0, 64]
    back = test_imf._reloaded(tmp_path, song)
    assert [back.get_effective_row_count(i) for i in range(3)] == [64, 0, 64]
