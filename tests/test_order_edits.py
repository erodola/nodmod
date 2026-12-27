"""Edits at one order of a shared pattern, including stored orders with markers."""

import pickle
import struct

import pytest

import nodmod as n
from .test_format_contract import formats, populated


@pytest.mark.parametrize('cls', [n.MODSong, n.XMSong, n.ITSong, n.S3MSong])
def test_filtered_transpose_uses_selected_positions(cls):
    song = cls()
    if cls is n.XMSong:
        song.new_instrument('a')
        song.new_instrument('b')
    song.add_pattern()
    song.add_pattern()
    song.set_sequence([0, 1, 2, 1])
    song.set_note(0, 0, 0, 2, 'C-4')
    song.set_note(1, 0, 0, 0, 'D-5')
    song.set_note(2, 0, 0, 1, 'E-4')
    for s in (song, n.load_song_from_bytes(song.to_bytes())):
        assert [s.get_note(i, 0, 0).instrument_idx for i in (1, 3)] == [2, 1]
        assert s.transpose(7, sequence_idx=3, instruments=[2]) == 0
        assert s.transpose(7, sequence_idx=3, instruments=[1]) == 1
        assert s.get_note_raw(1, 0, 0).period == 'A-5'
        assert s.transpose(-7, sequence_idx=[1, 3, 3], instruments=[1]) == 1
        assert s.get_note_raw(3, 0, 0).period == 'D-5'
        assert s.transpose(1, sequence_idx=[3, 1], instruments=[1, 2]) == 1


def _with_skip():
    s = n.ITSong()
    s.load_sample_from_raw(bytes([0, 2, 0, 254]) * 16, 1)
    s.set_sequence([0, 0])
    s.order_list_raw = [0, 254, 0, 255, 0]
    s.invalidate_caches()
    s.set_position_jump(0, channel=2, row=8, pos=1)
    s.set_note_rc(0, 4, 1, 1, 'F-5')
    return n.load_song_from_bytes(s.to_bytes())


def test_split_keeps_marker_jump_and_hidden_order():
    s = _with_skip()
    before = s.get_duration()
    assert before == pytest.approx(2.16)
    events = list(s.iter_note_events())
    assert [(e.order_idx, e.sequence_idx) for e in events] == [(0, 0), (2, 1)]
    assert pickle.loads(pickle.dumps(events[1])).sequence_idx == 1
    assert next(s.iter_note_events(start_order=4)).sequence_idx is None
    assert s.detach_pattern(events[1].sequence_idx) == 1
    assert s.order_list_raw == [0, 254, 1, 255, 0]
    s.set_note_rc(1, 4, 1, 1, 'G-5')
    again = n.load_song_from_bytes(s.to_bytes())
    assert again.order_list_raw == [0, 254, 1, 255, 0]
    assert again.get_duration() == before
    assert [e.period for e in again.iter_note_events()] == ['F-5', 'G-5']


def test_legacy_duplicate_and_set_keeps_skip_after_the_common_prefix():
    s = _with_skip()
    order = s.pattern_seq.copy()
    order[1] = s.duplicate_pattern(1)
    s.set_sequence(order)
    assert s.order_list_raw == [0, 254, 1, 255, 0]
    assert s.get_duration() == pytest.approx(2.16)


@formats
def test_detach_never_appends_an_order(spec):
    s = populated(spec)
    s.set_sequence([0, 0])
    before = s.get_duration()
    assert s.detach_pattern(1) == 1
    assert s.pattern_seq == [0, 1] and s.get_duration() == before
    s.set_note(1, 0, 0, 1, 'D-5')
    assert s.get_note_raw(0, 0, 0).period != 'D-5'
    raw = s.to_bytes()
    restored = n.load_song_from_bytes(raw)
    assert restored.get_note_raw(1, 0, 0).period == 'D-5'
    assert restored.get_note_raw(0, 0, 0).period != 'D-5'
    assert restored.to_bytes() == raw


@pytest.mark.parametrize('cls', [n.MPTMSong, n.DBMSong, n.MEDSong])
def test_detach_in_another_sequence(cls):
    s = cls()
    if cls is n.MEDSong:
        s.version = 2
    s.set_note(0, 0, 0, 1, 'C-5')
    s.select_sequence(s.add_sequence(copy_of=0))
    marker = s._ORDER_SKIP
    s.order_list_raw = [marker, 0]
    s.detach_pattern(0)
    assert s.order_list_raw == [marker, 1]
    s.set_note(0, 0, 0, 1, 'D-5')
    assert s.sequences[0].pattern_seq == [0]
    s.select_sequence(0)
    assert s.get_note_raw(0, 0, 0).period == 'C-5'


def test_detach_validation_is_atomic():
    s = n.XMSong()
    s.set_sequence([0, 0])
    before = s.to_bytes()
    for pos, error in ((-1, IndexError), (2, IndexError), (False, TypeError)):
        with pytest.raises(error):
            s.detach_pattern(pos)
    s._MAX_PATTERNS = 1
    with pytest.raises(ValueError, match='patterns'):
        s.detach_pattern(1)
    assert s.to_bytes() == before
    s._MAX_PATTERNS = 2
    s._MAX_ORDERS = 2
    assert s.detach_pattern(1) == 1


@pytest.mark.parametrize('cls', [n.PTMSong, n.FARSong, n.ULTSong, n.OKTSong])
def test_detach_in_fixed_order_table(cls):
    song = cls()
    song.set_sequence([0] * 5)
    song = n.load_song_from_bytes(song.to_bytes())
    song._order_raw = bytes([0, 254, 0, 255, 0]) + song._order_raw[5:]
    song.set_sequence([0, 0])
    song = n.load_song_from_bytes(song.to_bytes())
    assert song._order_raw[:5] == bytes([0, 254, 0, 255, 0])
    song.detach_pattern(1)
    restored = n.load_song_from_bytes(song.to_bytes())
    assert restored._order_raw[:5] == bytes([0, 254, 1, 255, 0])
    assert restored.pattern_seq == [0, 1]


def test_ptm_hidden_missing_pattern_cannot_be_activated():
    s = n.PTMSong()
    s.set_sequence([0] * 5)
    data = bytearray(s.to_bytes())
    data[96:101] = bytes([0, 254, 0, 255, 1])
    s = n.load_song_from_bytes(data)
    before = s.to_bytes()
    with pytest.raises(ValueError, match='missing pattern|placeholder'):
        s.detach_pattern(1)
    assert s.to_bytes() == before


def test_detach_does_not_activate_missing_patterns():
    s = _with_skip()
    s.order_list_raw[-1] = len(s.patterns)
    with pytest.raises(ValueError, match='missing pattern'):
        s.detach_pattern(1)
    assert len(s.patterns) == 1 and s.pattern_seq == [0, 0]


def test_dbm_skipped_source_stays_skipped():
    s = n.DBMSong()
    s.add_pattern()
    s.set_sequence([0, 1, 0])
    data = bytearray(s.to_bytes())
    at = data.index(b'PATT') + 8
    data[at:at+2] = bytes(2)
    s = n.load_song_from_bytes(data)
    before = s.to_bytes()
    with pytest.raises(ValueError, match='placeholder'):
        s.detach_pattern(2)
    assert s.to_bytes() == before


def test_med_missing_source_stays_skipped():
    s = n.MEDSong()
    s.add_pattern()
    s.set_sequence([0, 1, 1])
    data = bytearray(s.to_bytes())
    struct.pack_into('>I', data, struct.unpack_from('>I', data, 16)[0] + 4, 0)
    s = n.load_song_from_bytes(data)
    before = s.to_bytes()
    with pytest.raises(ValueError, match='placeholder'):
        s.detach_pattern(2)
    assert s.to_bytes() == before


@pytest.mark.parametrize("version", [0, 1, 2])
def test_stp_detach_refuses_a_change_in_fractional_speed(version):
    song = n.STPSong()
    song.version = version
    song.add_pattern()
    song.set_effect(1, 0, 0, '0F62')
    song.set_sequence([0, 1, 0])
    before = song.to_bytes()
    with pytest.raises(ValueError, match='fractional speed'):
        song.detach_pattern(2)
    assert song.to_bytes() == before
    song.set_effect(1, 0, 0, '0F60')
    duration = song.get_duration()
    assert song.detach_pattern(2) == 2
    assert n.load_song_from_bytes(song.to_bytes()).get_duration() == duration


@formats
def test_single_cell_snapshot_keeps_sparse_patterns_and_copy_isolation(spec):
    source = populated(spec)
    source.set_sequence([0, 0])
    data = source.to_bytes()
    s = n.load_song_from_bytes(data)
    pat = s.patterns[0]
    sparse = pat._stored_cells()
    snap = s.get_cell(1, row=0, channel=0)
    assert snap.instrument_idx == 1
    # DSym reconstructs one pattern per order, even when track indices repeat.
    second = 1 if spec.name == 'dsym' else 0
    assert (snap.sequence_idx, snap.pattern_idx, snap.row, snap.channel) == (1, second, 0, 0)
    assert s.get_cell(0, 2, 1).period == ''
    assert pat._stored_cells() is sparse
    with pytest.raises(AttributeError):
        snap.period = ''
    copy = s.copy()
    assert (copy.patterns[0]._stored_cells() is None) == (sparse is None)
    copy.clear_note(1, row=0, channel=0)
    other_period = snap.period if second else ''
    assert copy.get_cell(0, 0, 0).period == other_period
    assert s.get_cell(1, 0, 0) == snap and s.to_bytes() == data
    s.clear_note(0, row=0, channel=0)
    assert s.get_cell(1, 0, 0).period == other_period and snap.period


def test_cell_coordinates_and_instrument_memory():
    s = n.MODSong()
    s.set_note_rc(0, 0, 1, 2, 'C-4')
    s.set_note_rc(0, 3, 1, 0, 'E-4')
    assert s.get_cell(0, 3, 1).instrument_idx == 0
    assert s.get_note(0, 3, 1).instrument_idx == 2
    for cell in ((0, -1, 0), (0, 0, -1), (0, 64, 0), (0, 1, 4), (1, 0, 0)):
        with pytest.raises(IndexError):
            s.get_cell(*cell)
    with pytest.raises(TypeError):
        s.get_cell(0, True, 0)


def test_numpy_cell_indices():
    np = pytest.importorskip('numpy')
    s = n.ITSong()
    assert s.detach_pattern(np.int64(0)) == 1
    cell = s.get_cell(np.int32(0), np.int64(2), np.int16(1))
    assert cell == s.get_cell(0, 2, 1)
