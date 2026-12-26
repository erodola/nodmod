"""15-sample MOD pitch edits must leave a recognizable file (#379)."""
import io

import pytest

from nodmod import MODSong, load_song_from_bytes, probe_bytes
from .test_mod_soundtracker import _stk_file


def _load(data: bytes | bytearray) -> MODSong:
    song = load_song_from_bytes(data, filename='test.mod')
    assert isinstance(song, MODSong) and song.n_sample_slots == 15
    return song


@pytest.mark.parametrize('edge,shift', [('B-6', 1), ('C-4', -1)])
def test_transpose_stays_in_the_legacy_range(tmp_path, edge, shift) -> None:
    song = _load(_stk_file(str(tmp_path / 'test.mod'), {}))
    for row in range(9):
        song.set_note(0, 1, row, 1, edge)
    original = song.to_bytes()
    song = _load(original)
    with pytest.raises(ValueError, match='C-4 to B-6'):
        song.transpose(shift)
    assert song.to_bytes() == original
    for mode in ('skip', 'clamp'):
        edited = song.copy()
        edited.transpose(shift, out_of_range=mode)
        saved = edited.to_bytes()
        assert probe_bytes(saved, filename='test.mod').supported
        back = _load(saved)
        assert [back.get_note_raw(0, r, 1).period for r in range(9)] == [edge] * 9
        assert back.to_bytes() == saved and not edited.diff(back)


@pytest.mark.parametrize('pitch', ['B-3', 'C-7'])
def test_limit_follows_the_layout(tmp_path, pitch) -> None:
    song = _load(_stk_file(str(tmp_path / 'test.mod'), {}))
    source = MODSong()
    source.set_note(0, 0, 0, 1, pitch)
    original = song.to_bytes()
    for change in (lambda: song.set_note(0, 1, 0, 1, pitch), lambda: song.copy_pattern_from(source, 0)):
        with pytest.raises(ValueError, match='C-4 to B-6'):
            change()
        assert song.to_bytes() == original and len(song.patterns) == 2

    song.patterns[0].data[0][1].period = pitch
    with pytest.raises(ValueError, match='Pattern 0, row 1, channel 0: .*C-4 to B-6'):
        song.to_bytes()
    song.convert_to_31_samples()
    song.set_note(0, 1, 0, 1, pitch)
    assert load_song_from_bytes(song.to_bytes()).get_note_raw(0, 0, 1).period == pitch
    song.load(io.BytesIO(original), filename='test.mod')
    with pytest.raises(ValueError, match='C-4 to B-6'):
        song.set_note(0, 1, 0, 1, pitch)
    song.load(io.BytesIO(source.to_bytes()))
    song.set_note(0, 1, 0, 1, pitch)


def test_loaded_periods_belong_to_individual_cells(tmp_path) -> None:
    data = bytearray(_stk_file(str(tmp_path / 'test.mod'), {}))
    for row, period in enumerate([107, 108, 427, 0xFFF]):
        start = 604 + 16 * row
        data[start:start + 2] = period.to_bytes(2, 'big')
    song = _load(data)
    assert song.to_bytes() == data and song.patterns[0]._stored_cells() is not None
    changed = song.copy()
    changed.set_effect(0, 1, 1, 'C10')
    changed.set_note(0, 1, 2, 0, 'C-5')
    expected = data.copy()
    expected[622:624] = bytes([12, 16])
    expected[636:638] = (428).to_bytes(2, 'big')
    assert changed.to_bytes() == expected and _load(expected).to_bytes() == expected
    assert song.to_bytes() == data
    changed.patterns[0].data[1][1].period = 'B-6'
    assert changed.to_bytes()[620:622] == bytes([0, 113])
    changed.patterns[0].data[1][1].period = 'C-7'
    with pytest.raises(ValueError, match='C-4 to B-6'):
        changed.to_bytes()


def test_off_table_pitch_uses_standard_encoding_after_conversion_or_copy(tmp_path) -> None:
    data = bytearray(_stk_file(str(tmp_path / 'test.mod'), {}))
    data[600:602] = (427).to_bytes(2, 'big')
    song = _load(data)
    dest = MODSong()
    dest.copy_pattern_from(song, 0)
    assert song.to_bytes() == data
    song.convert_to_31_samples()
    for edited in (song, dest):
        saved = edited.to_bytes()
        assert load_song_from_bytes(saved).to_bytes() == saved


def test_legacy_empty_pitch_loses_its_marker_only_in_standard_layout(tmp_path) -> None:
    data = bytearray(_stk_file(str(tmp_path / 'test.mod'), {}))
    data[604:608] = bytes([15, 255, 0, 0])
    song = _load(data)
    dest = MODSong()
    dest.copy_pattern_from(song, 0)
    assert not song.get_note_raw(0, 0, 1).is_empty() and song.to_bytes() == data
    song.convert_to_31_samples()
    for edited, pos in ((song, 0), (dest, 1)):
        assert edited.get_note_raw(pos, 0, 1).is_empty()
        assert load_song_from_bytes(edited.to_bytes()).get_note_raw(pos, 0, 1).is_empty()


def test_zero_transpose_preserves_out_of_range_original(tmp_path) -> None:
    data = bytearray(_stk_file(str(tmp_path / 'test.mod'), {}))
    data[605] = 107
    song = _load(data)
    for mode in ('raise', 'clamp', 'skip'):
        song.transpose(0, out_of_range=mode)
        assert song.to_bytes() == data


def test_excessive_original_outliers_still_fail_recognition(tmp_path) -> None:
    data = bytearray(_stk_file(str(tmp_path / 'test.mod'), {}))
    for row in range(8):
        data[605 + 16 * row] = 107
    song = _load(data)
    data[605 + 16 * 8] = 107
    assert not probe_bytes(data, filename='test.mod').supported
    song.copy_row(0, 0, 0, 8)
    with pytest.raises(ValueError, match='15-sample'):
        song.to_bytes()


def test_duplicating_a_pattern_cannot_exceed_the_total_score(tmp_path) -> None:
    data = bytearray(_stk_file(str(tmp_path / 'test.mod'), {}))
    data[1624:2648] = bytes([0, 107, 0, 0]) * 256
    song = _load(data)
    assert song.to_bytes() == data
    song.copy_pattern_from(song, 1)
    with pytest.raises(ValueError, match='15-sample'):
        song.to_bytes()
