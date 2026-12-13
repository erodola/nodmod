"""get_effective_row_count(): one implementation on the playback simulation, the same in every format (#107)."""
from __future__ import annotations

import pytest

from nodmod import DIGISong, ITSong, MODSong, MTMSong, OKTSong, PTMSong, FARSong, STPSong, S3MSong, STMSong, STXSong, ULTSong, XMSong, Composer669Song, IMFSong, MPTMSong, DBMSong, MDLSong, AMSSong, MEDSong
from nodmod import playback

_ALL = [MODSong, XMSong, MTMSong, DIGISong, OKTSong, S3MSong, STMSong, STXSong, ITSong, Composer669Song, PTMSong, FARSong, STPSong, ULTSong, IMFSong, MPTMSong, DBMSong, MDLSong, AMSSong, MEDSong]
_MOD_LIKE = [MODSong, XMSong, DIGISong, PTMSong, DBMSong, MDLSong]  # E6x loops and EEx row delays
_ST3_LIKE = [S3MSong, ITSong]                    # SBx loops and SEx row delays


@pytest.mark.parametrize("cls", _ALL, ids=lambda c: c.__name__)
def test_one_signature_everywhere(cls) -> None:
    song = cls()
    assert song.get_effective_row_count(0) == song.get_effective_row_count(0, include_loops=False) == 64
    with pytest.raises(IndexError):
        song.get_effective_row_count(len(song.pattern_seq))


@pytest.mark.parametrize("cls", _MOD_LIKE + _ST3_LIKE + [AMSSong, MEDSong], ids=lambda c: c.__name__)
def test_loops_and_row_delays(cls) -> None:
    start, end, delay = (('E60', 'E62', 'EE3') if cls in _MOD_LIKE else ('SB0', 'SB2', 'SE3'))
    if cls is AMSSong:
        start, end, delay = '0E60', '0E62', '0EE3'
    if cls is MEDSong:
        start, end, delay = '1600', '1602', '1E03'
    song = cls()
    song.set_effect(0, 0, 4, start)
    song.set_effect(0, 0, 9, end)                 # rows 4-9 play three times: 12 more rows
    song.set_effect(0, 1, 20, delay)              # row 20 plays four times: 3 more
    assert song.get_effective_row_count(0) == 64 + 12 + 3
    assert song.get_effective_row_count(0, include_loops=False) == 64 + 3


@pytest.mark.parametrize("cls, effect", [(MODSong, 'D00'), (XMSong, 'B00'), (S3MSong, 'C00'), (ITSong, 'B00'),
                                         (MTMSong, 'D00'), (DIGISong, 'B00'), (OKTSong, 'P00'), (ULTSong, 'D00'), (IMFSong, 'U00'),
                                         (IMFSong, 'T00'), (MPTMSong, 'B00'), (MPTMSong, 'C00'),
                                         (DBMSong, 'B00'), (DBMSong, 'D00'), (MDLSong, 'B00'), (MDLSong, 'D00'),
                                         (AMSSong, '0B00'), (AMSSong, '0D00'), (AMSSong, '1D00'),
                                         (MEDSong, '0B00'), (MEDSong, '0F00'), (MEDSong, '1D00')],
                         ids=lambda v: getattr(v, '__name__', v))
def test_a_jump_or_break_ends_the_pattern(cls, effect) -> None:
    song = cls()
    song.set_effect(0, 1, 7, effect)
    assert song.get_effective_row_count(0) == 8


def test_format_rules_apply() -> None:
    mtm = MTMSong()                               # MultiTracker plays no E6x loops
    mtm.set_effect(0, 0, 10, 'E60')
    mtm.set_effect(0, 0, 11, 'E61')
    assert mtm.get_effective_row_count(0) == 64
    for cls in (STMSong, STXSong):                # a Bxx waits for the pattern's end (or a Cxx row)
        song = cls()
        song.set_effect(0, 0, 5, 'B00')
        assert song.get_effective_row_count(0) == 64
    s3m = S3MSong()                               # effects on a disabled channel do not play
    s3m.set_effect(0, 0, 5, 'C00')
    s3m.set_channel_enabled(0, False)
    assert s3m.get_effective_row_count(0) == 64
    c669 = Composer669Song()
    c669.set_break_row(0, 15)
    assert c669.get_effective_row_count(0) == 16


@pytest.mark.parametrize("cls", _MOD_LIKE + _ST3_LIKE, ids=lambda c: c.__name__)
def test_matches_playback(cls) -> None:
    """The first order plays exactly the rows get_effective_row_count counts (one row per repeat)."""
    start, end, brk = (('E60', 'E61', 'D00' if cls is not XMSong else 'B00') if cls in _MOD_LIKE
                       else ('SB0', 'SB1', 'C00'))
    song = cls()
    song.set_effect(0, 0, 2, start)
    song.set_effect(0, 0, 5, end)
    song.set_effect(0, 1, 30, brk)
    played = []
    for row in playback.simulate(song._timing_setup()):
        if played and row.order_idx != 0:
            break
        played.append(row.row)
    assert played == list(range(0, 6)) + list(range(2, 31))
    assert song.get_effective_row_count(0) == len(played)


@pytest.mark.parametrize("cls, ends", [(DIGISong, True), (STPSong, True), (MODSong, False), (PTMSong, False)],
                         ids=lambda v: getattr(v, '__name__', str(v)))
def test_leaving_the_pattern_ends_a_running_loop(cls, ends: bool) -> None:
    """OpenMPT ends running pattern loops on a jump to another order in DIGI and STP, not in MOD or PTM."""
    brk, loop = ('1205', '4E61') if cls is STPSong else ('D05', 'E61')
    song = cls()
    song.add_pattern()
    song.set_effect(0, 0, 0, brk)                 # order 0 breaks to order 1 row 5 ...
    song.set_effect(1, 0, 8, brk)                 # ... which breaks past the end: order 0 row 5
    song.set_effect(0, 1, 12, loop)               # loops back to row 0 and its break: still running?
    rows = [(r.sequence_idx, r.row) for r in song.iter_playback_rows()]
    # a reset loop starts over at row 12 forever, so the song stops at the first repeat
    assert (rows[13:14] == [(0, 0)] and len(rows) == 14) == ends


@pytest.mark.parametrize("cls, seconds", [(MODSong, 24.6), (XMSong, 17.04)], ids=lambda v: getattr(v, '__name__', str(v)))
def test_a_delayed_loop_back_to_the_last_row_wraps_as_openmpt(cls, seconds, monkeypatch) -> None:
    """A loop to row 63 (its start set in an earlier pattern) on a row with ``EE1``: FT2 / ProTracker skip the
    loop's first row, which leaves the pattern; OpenMPT then plays the same pattern from row 0 (openmpt123)."""
    from nodmod import Song
    monkeypatch.setattr(Song, 'get_tick_duration', staticmethod(
        lambda bpm: (48000 * 50000 // (round(bpm * 10000) * 2)) / 48000))
    song = cls()
    song.add_pattern()
    song.add_pattern()
    song.set_sequence([0, 1, 2])
    song.set_effect(0, 0, 63, 'E60')
    song.set_effect(1, 0, 10, 'E61')
    song.set_effect(1, 1, 10, 'EE1')
    rows = [(r.sequence_idx, r.row) for r in song.iter_playback_rows()]
    assert rows[rows.index((1, 10)) + 1] == (1, 0)
    assert song.get_song_duration() == pytest.approx(seconds, abs=0.002)
