"""Loop points, hidden subsongs and their extraction: get_loop_info, discover_subsongs, extract_subsong (#218)."""
from __future__ import annotations

import copy
import os
import pickle
from typing import Any

import pytest

import nodmod
from nodmod import (Composer669Song, DBMSong, ITSong, LoopInfo, MEDSong, MODSong, MPTMSong, MTMSong, S3MSong, SFXSong,
                    STMSong, SubsongInfo, ULTSong, XMSong, load_song, load_song_from_bytes)
from nodmod.playback import PlaybackTrace, simulate
from .openmpt_helpers import needs_openmpt, openmpt_subsongs

MUSIC = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'music')
ALL = ['AMSSong', 'Composer669Song', 'DBMSong', 'DIGISong', 'FARSong', 'IMFSong', 'ITSong', 'MDLSong', 'MEDSong',
       'MODSong', 'MPTMSong', 'MTMSong', 'OKTSong', 'PTMSong', 'S3MSong', 'SFXSong', 'STMSong', 'STPSong', 'STXSong',
       'ULTSong', 'XMSong']
JUMPING = [name for name in ALL if name not in ('Composer669Song', 'FARSong', 'SFXSong', 'ULTSong')]   # (no jumps there)


def _song(cls: Any, orders: list[int], n_patterns: int | None = None) -> Any:
    """A song of ``orders`` whose pattern ``n`` has a note on row ``n + 1``."""
    song = getattr(nodmod, cls)() if isinstance(cls, str) else cls()
    if type(song).__name__ in ('XMSong', 'IMFSong', 'MDLSong', 'AMSSong'):
        song.load_sample_from_raw(song.new_instrument('a'), bytes(range(100)), sample_width=1)
    else:
        song.load_sample_from_raw(bytes(range(100)), 1)
    while len(song.patterns) < (n_patterns or max(orders) + 1):
        song.add_pattern()
    song.set_sequence(list(range(len(song.patterns))))
    for number in range(len(song.patterns)):
        song.set_note(number, 1, number + 1, 1, 'C-5' if type(song).__name__ != 'SFXSong' else 'C-4')
    song.set_sequence(orders)
    return song


def _last_row(song: Any, sequence_idx: int) -> int:
    return song.patterns[song.pattern_seq[sequence_idx]].n_rows - 1


def _rows(song: Any, **options: Any) -> list[tuple]:
    """What plays: the time, speed, tempo and cells of each row."""
    rows = []
    for played in song._simulate(**options):
        cells = song.patterns[played.pattern_idx]._cells_by_row()
        notes = [(note.period, note.instrument_idx) for row, _, note in cells if row == played.row]
        rows.append((played.row, played.start, played.end, played.speed, played.tempo, notes))
    return rows


def _check_extracted(song: Any, start: int, sequence: int | None = None, **options: Any) -> Any:
    """Extract a subsong, check that it plays as it does in ``song``, saved and reloaded too, and return it."""
    info = song.get_loop_info(start_order=start, sequence=sequence)
    before, cells = song.to_bytes(), copy.deepcopy(song.patterns)
    alone = song.extract_subsong(start, sequence=sequence, **options)
    assert type(alone) is type(song)
    rows = _rows(song, start_order=start, sequence=sequence)
    for copied in (alone, load_song_from_bytes(alone.to_bytes())):
        assert _rows(copied) == rows
        found = copied.get_loop_info()
        assert (found.total_sec, found.intro_sec, found.loop_sec) == (
            (info.total_sec, info.intro_sec, info.loop_sec) if info.loops else (info.total_sec, 0.0, info.total_sec))
        assert found.loop_start_row == (info.loop_start_row if info.loops else 0)
        assert len(copied.discover_subsongs()) == 1
    assert song.to_bytes() == before and [repr(pat) for pat in song.patterns] == [repr(pat) for pat in cells]
    return alone


# get_loop_info ------------------------------------------------------------------------


@pytest.mark.parametrize('cls', ALL)
def test_a_song_that_runs_off_its_order_list_loops_from_the_restart_position(cls: str) -> None:
    song = _song(cls, [0, 1, 2])
    info = song.get_loop_info()
    assert isinstance(info, LoopInfo) and info.loops and info.termination_reason == 'order_wrap'
    assert (info.total_sec, info.intro_sec, info.loop_sec) == (song.get_song_duration(), 0.0, song.get_song_duration())
    assert (info.loop_start_order, info.loop_start_row) == (0, 0)
    assert (info.loop_end_order, info.loop_end_row) == (2, song.patterns[2].n_rows - 1)


@pytest.mark.parametrize('cls', [MODSong, XMSong, MPTMSong, Composer669Song, SFXSong])
def test_an_explicit_restart_position_makes_an_intro(cls: Any) -> None:
    song = _song(cls, [0, 1, 2])
    song.set_restart_position(1)
    info = song.get_loop_info()
    third = [row.start_sec for row in song.iter_playback_rows() if row.sequence_idx == 1][0]
    assert (info.termination_reason, info.loop_start_order, info.intro_sec) == ('order_wrap', 1, third)
    assert info.intro_sec + info.loop_sec == info.total_sec == song.get_song_duration()


@pytest.mark.parametrize('cls', JUMPING)
def test_a_jump_back_splits_at_its_target(cls: str) -> None:
    song = _song(cls, [0, 1, 2, 3])
    song.set_position_jump(2, 0, _last_row(song, 2), 1)
    info = song.get_loop_info()
    assert (info.loops, info.termination_reason) == (True, 'backward_jump')
    assert (info.loop_start_order, info.loop_start_row, info.loop_end_order) == (1, 0, 2)
    assert info.intro_sec + info.loop_sec == info.total_sec == song.get_song_duration()
    assert info.intro_sec == [row.start_sec for row in song.iter_playback_rows() if row.sequence_idx == 1][0]


def test_songs_that_do_not_loop() -> None:
    song = _song(MODSong, [0, 1, 2])
    song.set_position_jump(0, 0, 63, 0)
    info = song.get_loop_info(start_order=1)
    assert info == LoopInfo(False, 'order_end', info.total_sec, info.total_sec, 0.0, None, None, None, None)
    assert info.total_sec == pytest.approx(2 * song.get_song_duration())
    empty = ITSong()
    empty.remove_all_patterns(False)
    assert empty.get_loop_info() == LoopInfo(False, 'empty', 0.0, 0.0, 0.0, None, None, None, None)
    assert empty.discover_subsongs() == []
    med = _song(MEDSong, [0, 1, 1])
    med.version = 2
    med.sequences[0].commands = [(2, 1, b'')]
    info = med.get_loop_info()
    assert (info.loops, info.termination_reason, info.intro_sec) == (False, 'halt', med.get_song_duration())


def test_intro_and_loop_add_up_exactly_whatever_the_rounding() -> None:
    """Many lengths: the two floats always add up to the length, the intro within a rounding of its row's start."""
    moved = 0
    for tempo in range(33, 255):
        song = _song(MODSong, [0, 1, 2])
        song.set_tempo(0, 0, 0, tempo)
        song.set_tempo(1, 0, 7, 288 - tempo)
        song.set_position_jump(2, 0, 50, 1)
        info, trace = song.get_loop_info(), PlaybackTrace()
        list(song._simulate(trace=trace))
        assert trace.end is not None
        assert info.intro_sec + info.loop_sec == info.total_sec == song.get_song_duration()
        assert info.intro_sec == pytest.approx(trace.end.intro_seconds, rel=1e-15)
        moved += info.intro_sec != trace.end.intro_seconds
    assert moved < 222


def test_arguments_are_checked() -> None:
    song = _song(MODSong, [0, 1])
    for call in (song.get_loop_info, lambda **kw: song.extract_subsong(kw.pop('start_order', 0), **kw)):
        for bad in (2, -1):
            with pytest.raises(IndexError, match='start order'):
                call(start_order=bad)
        with pytest.raises(IndexError, match='sequence 1'):
            call(sequence=1)
        for wrong in (True, 1.0, '1'):
            with pytest.raises(TypeError):
                call(start_order=wrong)
            with pytest.raises(TypeError):
                call(sequence=wrong)
    with pytest.raises(RuntimeError, match='max_steps=5'):
        song.get_loop_info(max_steps=5)
    with pytest.raises(RuntimeError, match='max_steps=5'):
        song.discover_subsongs(max_steps=5)
    with pytest.raises(RuntimeError, match='max_steps=5'):
        song.extract_subsong(0, max_steps=5)
    assert len(song.extract_subsong(0, max_steps=128).pattern_seq) == 2     # (exactly the rows it plays)


def test_views_are_frozen_and_pickle() -> None:
    song = _song(MODSong, [0, 1])
    for view in (song.get_loop_info(), song.discover_subsongs()[0]):
        assert pickle.loads(pickle.dumps(view)) == view == copy.deepcopy(view) and hash(view) == hash(copy.copy(view))
        with pytest.raises(AttributeError):
            view.loops = False   # type: ignore[misc]


# discover_subsongs --------------------------------------------------------------------


@pytest.mark.parametrize('cls', JUMPING)
def test_subsongs_between_backward_jumps(cls: str) -> None:
    song = _song(cls, [0, 1, 2, 3, 4])
    song.set_position_jump(1, 0, _last_row(song, 1), 0)
    song.set_position_jump(3, 0, _last_row(song, 3), 3)
    found = song.discover_subsongs()
    assert all(isinstance(sub, SubsongInfo) for sub in found)
    assert [(sub.start_order, sub.visited_orders, sub.termination_reason) for sub in found] == [
        (0, (0, 1), 'backward_jump'), (2, (2, 3), 'backward_jump'), (4, (4,), 'order_end')]
    assert [(sub.loops, sub.loop_order, sub.loop_row) for sub in found] == [(True, 0, 0), (True, 3, 0), (False, None, None)]
    assert found[0].duration_sec == song.get_song_duration()
    for sub in found:
        info = song.get_loop_info(start_order=sub.start_order, sequence=sub.sequence_idx)
        assert (info.total_sec, info.intro_sec, info.loop_sec) == (sub.duration_sec, sub.intro_sec, sub.loop_sec)
        _check_extracted(song, sub.start_order, sub.sequence_idx)


@pytest.mark.parametrize('cls', [S3MSong, ITSong, STMSong, ULTSong, Composer669Song])
def test_subsongs_between_end_markers(cls: Any) -> None:
    """ULT and 669 have no jump to the orders after an end marker, but they can hold them."""
    end = 99 if cls is STMSong else 255
    song = _song(cls, [0, 1, 2])
    raw = [0, end, 1, 2, end, 2, end]
    if cls is ULTSong:
        song._order_raw = bytes(raw + [255] * (256 - len(raw)))
    else:
        song.order_list_raw = raw + [255] * (128 - len(raw)) if cls is Composer669Song else raw
    song.pattern_seq = [0]
    data = song.to_bytes()
    song = load_song_from_bytes(data)
    assert len(list(song.iter_playback_rows())) == 64
    found = song.discover_subsongs()
    assert [(sub.start_order, sub.visited_orders) for sub in found] == [(0, (0,)), (2, (2, 3)), (5, (5,))]
    assert [sub.termination_reason for sub in found] == ['order_wrap', 'order_end', 'order_end']
    assert all(pat._stored_cells() is not None for pat in song.patterns) and song.to_bytes() == data
    alone = _check_extracted(song, 2)
    assert len(alone.patterns) == 2 and len(song.extract_subsong(2, prune_unused=False).patterns) == 3


def test_a_subsong_running_into_an_earlier_one_counts_its_orders() -> None:
    song = _song(MODSong, [0, 1, 2])
    song.set_position_jump(1, 0, 63, 0)
    song.set_position_jump(2, 0, 63, 1)
    found = song.discover_subsongs()
    assert [sub.visited_orders for sub in found] == [(0, 1), (2, 1, 0)]
    assert (found[1].loop_order, found[1].termination_reason) == (1, 'backward_jump')
    _check_extracted(song, 2)


@pytest.mark.parametrize('cls', [MPTMSong, DBMSong])
def test_each_sequence_is_searched_the_selected_one_first(cls: Any) -> None:
    song = _song(cls, [0, 1])
    second = song.add_sequence('second')
    song.current_sequence = second
    song.set_sequence([2, 1, 0]) if len(song.patterns) > 2 else song.set_sequence([1, 0, 1])
    song.set_position_jump(1, 0, 63, 0)             # (pattern 0: in both sequences)
    if cls is MPTMSong:
        song.initial_speed = 3
    found = song.discover_subsongs()
    assert [(sub.sequence_idx, sub.start_order, sub.visited_orders) for sub in found] == [
        (1, 0, (0, 1)), (1, 2, (2,)), (0, 0, (0,)), (0, 1, (1,))]
    assert found[0].duration_sec == song.get_song_duration() and song.current_sequence == second
    for sub in found:
        alone = _check_extracted(song, sub.start_order, sub.sequence_idx)
        assert len(alone.sequences) == 1 and alone.current_sequence == 0


# extract_subsong ----------------------------------------------------------------------


def test_a_pattern_played_at_several_orders_keeps_one_jump() -> None:
    song = _song(XMSong, [0, 1, 2, 1, 2])
    song.set_position_jump(1, 0, 63, 2)             # (pattern 1 at orders 1 and 3: both go to order 2)
    song.set_position_jump(2, 0, 10, 4)
    song.set_restart_position(3)
    alone = _check_extracted(song, 1)
    assert len(alone.patterns) == 2
    _check_extracted(song, 3)


def test_restart_position_is_renumbered() -> None:
    song = _song(XMSong, [0, 1, 2, 3])
    song.set_position_jump(0, 0, 63, 0)
    song.set_restart_position(2)
    info = song.get_loop_info(start_order=1)
    assert (info.termination_reason, info.loop_start_order) == ('order_wrap', 2)
    alone = _check_extracted(song, 1)
    assert alone.get_restart_position() == 1 and alone.pattern_seq == [0, 1, 2]


@pytest.mark.parametrize('cls', [MODSong, XMSong, S3MSong, ITSong, MTMSong, MEDSong, MPTMSong])
def test_a_start_in_the_middle_of_a_run_of_orders(cls: Any) -> None:
    """The song jumps back to its first order and runs into the start: there a jump takes the place of moving on."""
    song = _song(cls, [0, 1, 1, 2])
    song.set_position_jump(3, 0, _last_row(song, 3), 0)
    alone = _check_extracted(song, 2)
    assert alone.get_loop_info().loop_start_order == 0 and len(alone.pattern_seq) == 4


def test_orders_after_an_end_marker_in_the_middle() -> None:
    """Order 0 jumps past the end marker and comes back before it: the marker stays between the two runs."""
    song = _song(S3MSong, [0, 1, 2])
    song.set_position_jump(0, 0, 63, 4)
    song.set_position_jump(2, 0, 63, 1)
    song.order_list_raw, song.pattern_seq = [0, 254, 1, 255, 2, 255], [0, 1]
    info = song.get_loop_info()
    assert (info.termination_reason, info.loop_start_order, info.loop_end_order) == ('order_wrap', 0, 2)
    alone = _check_extracted(song, 0)
    assert [order for order in alone.order_list_raw if order < 254] == [0, 2, 1]


def test_jumps_past_the_list_and_ones_that_never_play() -> None:
    song = _song(MODSong, [0, 1, 2])
    song.set_position_jump(0, 0, 63, 0)
    song.set_position_jump(1, 0, 63, 2)
    song.set_position_jump(2, 0, 5, 0x7F)           # past the order list: the end of the song
    song.set_position_jump(2, 0, 20, 0)             # on a row that never plays
    info = song.get_loop_info(start_order=1)
    assert (info.termination_reason, info.loops) == ('order_end', False)
    alone = _check_extracted(song, 1)
    assert [alone.get_note_raw(1, row, 0).effect for row in (5, 20)] == ['B02', 'B00']


def test_mptm_jumps_of_two_cells() -> None:
    song = MPTMSong()
    song.add_pattern()
    song.set_sequence([0] * 300 + [1, 0, 1])
    song.set_position_jump(300, 0, 62, 0x01)        # #2C on the next row: order 0x12C (300)
    song.set_effect(300, 0, 63, '#2C')
    info = song.get_loop_info(start_order=300)
    assert (info.termination_reason, info.loop_start_order, info.loop_end_order) == ('backward_jump', 300, 300)
    alone = _check_extracted(song, 300)
    assert (alone.get_note_raw(0, 62, 0).effect, alone.get_note_raw(0, 63, 0).effect) == ('B00', '#00')


def test_med_sections_become_one_play_sequence_with_its_commands() -> None:
    song = _song(MEDSong, [0, 1, 2, 2], 3)
    song.version = 2
    song.sequences[0].commands = [(3, 2, b'\x00\x01')]          # after block 2, jump to position 1
    song.add_sequence('second')
    song.sequences[1].pattern_seq = [2, 1, 0]
    song.sequences[1].commands = [(2, 1, b'')]                  # stops after two blocks
    song.sections = [0, 1]
    found = song.discover_subsongs()
    assert [(sub.start_order, sub.termination_reason) for sub in found] == [(0, 'backward_jump'), (5, 'halt')]
    alone = _check_extracted(song, 0)
    assert alone.sections == [0] and alone.sequences[0].commands == [(3, 2, b'\x00\x01')]
    alone = song.extract_subsong(5)
    assert _rows(load_song_from_bytes(alone.to_bytes())) == _rows(song, start_order=5)
    assert alone.get_loop_info().termination_reason == 'halt' and alone.sequences[0].commands == [(2, 1, b'')]


def test_unused_patterns_and_samples_go_unless_kept() -> None:
    song = _song(ITSong, [0, 1])
    song.set_position_jump(0, 0, 63, 0)
    song.load_sample_from_raw(bytes(50), 1)
    song.set_note(1, 0, 0, 2, 'C-5')
    data = song.to_bytes()
    assert (len(song.extract_subsong(0).patterns), len(song.extract_subsong(0).samples)) == (1, 1)
    assert len(song.extract_subsong(1).samples) == 2
    kept = song.extract_subsong(0, prune_unused=False)
    assert (len(kept.patterns), len(kept.samples)) == (2, 2) and song.to_bytes() == data


def test_mtm_keeps_patterns_that_change_how_the_song_plays() -> None:
    """MultiTracker plays speed commands by what every pattern of the file holds."""
    song = _song(MTMSong, [0, 1, 2])
    song.set_position_jump(0, 0, 63, 0)
    song.set_speed(1, 0, 0, 3)
    song.set_tempo(1, 1, 5, 80)
    song.set_speed(2, 0, 0, 5)
    song.set_tempo(2, 1, 0, 90)                     # a row with both: commands do not reset each other
    song.set_position_jump(1, 2, 63, 1)
    assert _rows(song.extract_subsong(1)) == _rows(song, start_order=1)
    assert len(song.extract_subsong(1).patterns) == 3


@pytest.mark.parametrize('cls', [ITSong, XMSong])
def test_openmpt_instrument_properties_follow_the_instruments(cls: Any) -> None:
    song = _song(cls, [0, 1])
    if cls is ITSong:
        song.new_instrument('a')           # (instrument mode: the sample gets an instrument, and this is another)
    else:
        song.new_instrument('b')
    song.set_position_jump(0, 0, 63, 0)
    n = len(song.instruments)
    assert n == 2 and len(song.extract_subsong(0).instruments) == 1
    song.set_note(0, 0, 5, 2, 'C-5')           # instrument 2 only in the subsong
    song.set_note(0, 1, 1, 0, '')
    block = b'XTPM' + b'..MF' + (1).to_bytes(2, 'little')
    song = load_song_from_bytes(song.to_bytes() + block + b'\x00\x01')
    alone = song.extract_subsong(0)
    assert len(alone.instruments) == 1 and alone.to_bytes().endswith(block + b'\x01')


def test_s3m_order_counts_keep_telling_the_tracker() -> None:
    """Players tell which tracker wrote an S3M, and so how it plays, by its order count among other things."""
    song = _song(S3MSong, [0, 1, 2])
    song.set_position_jump(0, 0, 63, 0)
    song.order_list_raw = [0, 1, 2] + [255] * 13
    song.default_panning = [0x27] * 32
    song.tracker_version, song.flags, song.special, song.ultra_click_removal, song.default_pan_flag = 0x1320, 0, 0, 0, 252
    song = load_song_from_bytes(song.to_bytes())
    alone = song.extract_subsong(1)
    data = alone.to_bytes()
    assert data[0x20:0x22] == b'\x10\x00' and data[0x60:0x70] == bytes([0, 1] + [255] * 14)
    assert alone.pattern_seq == [0, 1]


def test_subsongs_that_cannot_be_songs() -> None:
    song = _song(S3MSong, [0])
    song.order_list_raw, song.pattern_seq = [0, 255, 254, 255], [0]
    with pytest.raises(ValueError, match='No order from 2 on plays a pattern'):
        song.extract_subsong(2)
    song = _song(MODSong, [0, 1, 2])
    song.set_position_jump(2, 0, 63, 0)             # order 0 runs on into the start: it needs a jump there
    for channel in range(4):
        song.set_effect(0, channel, 63, 'C20')
    with pytest.raises(ValueError, match='moves on from order 0, no channel has a free effect column in row 63'):
        song.extract_subsong(1)


@pytest.mark.parametrize('name', ['spice_it_up.mod', 'catch_22.xm', 'celestial_lullabye.s3m'])
def test_loop_info_and_discovery_build_no_grid(name: str) -> None:
    song = load_song(os.path.join(MUSIC, name))
    info, found = song.get_loop_info(), song.discover_subsongs()
    assert info.total_sec == found[0].duration_sec == song.get_song_duration()
    assert all(pat._stored_cells() is not None for pat in song.patterns)
    _check_extracted(song, found[0].start_order, prune_unused=False)   # (the sample numbers stay)


@needs_openmpt
def test_openmpt123_finds_the_same_subsongs(tmp_path) -> None:
    for cls in (MODSong, XMSong, S3MSong, ITSong):
        song = _song(cls, [0, 1, 2, 3, 4])
        song.set_position_jump(1, 0, 63, 0)
        song.set_position_jump(3, 0, 31, 3)
        path = tmp_path / f'a.{song.file_extension}'
        song.save(str(path))
        found = song.discover_subsongs()
        assert openmpt_subsongs(path) == pytest.approx([sub.duration_sec for sub in found], abs=0.005)
        for sub in found:
            song.extract_subsong(sub.start_order).save(str(path))
            assert openmpt_subsongs(path) == pytest.approx([sub.duration_sec], abs=0.005)


# Audit of #218 ----------------------------------------------------------------------------

def _break_left_by_a_jump(cls: Any, *, last: bool) -> Any:
    """Order 2 starts a subsong that comes back to it by a break (D05 on row 10, channel 0): from the last of its
    orders (``last``), or from one in between."""
    if last:                                         # orders 2, 3, 4, then 1, which breaks into order 2
        song = _song(cls, [0, 1, 2, 1, 3])
        song.set_position_jump(4, 0, 63, 1)
    else:                                            # orders 2, 4, 5, then 1, which is not the last entry
        song = _song(cls, [0, 5, 1, 2, 3, 4])
        song.set_position_jump(2, 0, 63, 4)
        song.set_position_jump(5, 0, 63, 1)
    song.set_position_jump(0, 0, 63, 0)
    song.set_pattern_break(1, 0, 10, 5)
    return song


@pytest.mark.parametrize('last', [True, False])
@pytest.mark.parametrize('cls', [MODSong, XMSong, S3MSong, ITSong, MPTMSong])
def test_a_jump_written_on_a_row_with_a_break_keeps_its_target_row(cls: Any, last: bool) -> None:
    song = _break_left_by_a_jump(cls, last=last)
    info = song.get_loop_info(start_order=2)
    assert (info.loop_start_order, info.loop_start_row) == (2, 5)
    alone = _check_extracted(song, 2)
    found = alone.get_loop_info()
    assert (found.loop_start_order, found.loop_start_row, found.intro_sec) == (0, 5, info.intro_sec)


def test_the_extracted_song_must_loop_back_to_the_subsongs_row() -> None:
    song = _break_left_by_a_jump(MODSong, last=False)
    trace = PlaybackTrace()
    rows = list(song._simulate(start_order=2, trace=trace))
    alone = song.extract_subsong(2)
    assert alone._playback_difference(rows, trace.end) == ''
    jump = alone.patterns[alone.pattern_seq[1]]
    left, right = jump.data[0][10], jump.data[1][10]
    assert (left.effect, right.effect) == ('B00', 'D05')     # (to the right, the jump would go to row 0)
    left.effect, right.effect = right.effect, left.effect
    assert alone._playback_difference(rows, trace.end) == "it would loop back to another row than the subsong does"


@pytest.mark.parametrize('cls', [MODSong, XMSong, S3MSong, ITSong, MPTMSong])
def test_a_row_ending_a_pattern_loop_is_left_for_the_subsongs_start(cls: Any) -> None:
    song = _song(cls, [0, 1, 2, 1, 3])
    song.set_position_jump(0, 0, 63, 0)
    song.set_position_jump(4, 0, 63, 1)
    song.set_pattern_loop(1, 0, 60, 0)
    song.set_pattern_loop(1, 0, 63, 1)
    _check_extracted(song, 2)


def test_a_jump_cannot_go_left_of_a_pattern_loop_in_the_first_channel() -> None:
    song = _break_left_by_a_jump(ITSong, last=False)
    song.set_effect(1, 0, 10, '')
    song.set_pattern_loop(1, 0, 60, 0)
    song.set_pattern_loop(1, 0, 63, 1)
    with pytest.raises(ValueError, match='ends a pattern loop in channel 1, left of every free effect column'):
        song.extract_subsong(2)


@pytest.mark.parametrize('cls', [MPTMSong, DBMSong])
def test_an_empty_selected_sequence_is_left_out_of_the_subsongs(cls: Any) -> None:
    song = _song(cls, [0, 1])
    song.set_position_jump(0, 0, 63, 0)
    song.current_sequence = song.add_sequence('empty')
    assert song.get_song_duration() == 0.0 and song.get_loop_info().termination_reason == 'empty'
    found = song.discover_subsongs()
    assert [(sub.sequence_idx, sub.start_order) for sub in found] == [(0, 0), (0, 1)]


@pytest.mark.parametrize('value', [True, 1.5, None, '9'])
def test_max_steps_must_be_an_int(value: Any) -> None:
    song = _song(MODSong, [0, 1])
    calls = [lambda: song.get_loop_info(max_steps=value), lambda: song.discover_subsongs(max_steps=value),
             lambda: song.extract_subsong(0, max_steps=value), lambda: list(song.iter_note_events(max_steps=value)),
             lambda: list(simulate(song._timing_setup(), value))]
    for call in calls:
        with pytest.raises(TypeError, match='Invalid max_steps'):
            call()
    with pytest.raises(TypeError, match='Invalid max_steps'):
        empty = ITSong()
        empty.remove_all_patterns(False)
        empty.discover_subsongs(max_steps=value)              # (a song that plays nothing checks it too)


@pytest.mark.parametrize('value', [None, 0, 1, 'yes'])
def test_prune_unused_must_be_a_bool(value: Any) -> None:
    with pytest.raises(TypeError, match='Invalid prune_unused'):
        _song(MODSong, [0, 1]).extract_subsong(0, prune_unused=value)
