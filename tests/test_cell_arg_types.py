"""Cell and timing methods refuse a bool or non-int sequence index, row or channel with the shared
TypeError, before anything changes, in every format; numpy ints still work."""
from __future__ import annotations

import warnings

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)

ALL = [AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong,
       MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong]
BAD = [True, False, 1.0, '1']
S, R, C = 'sequence index', 'row index', 'channel index'
# method: (good arguments, {position: what it names})
CALLS = {
    'get_note': ((0, 1, 1), {0: S, 1: R, 2: C}),
    'get_note_raw': ((0, 1, 1), {0: S, 1: R, 2: C}),
    'get_note_rc': ((0, 1, 1), {0: S, 1: R, 2: C}),
    'set_note': ((0, 1, 1, 1, 'C-5'), {0: S, 1: C, 2: R}),
    'set_note_rc': ((0, 1, 1, 1, 'C-5'), {0: S, 1: R, 2: C}),
    'set_effect': ((0, 1, 1, ''), {0: S, 1: C, 2: R}),
    'set_effect_rc': ((0, 1, 1, ''), {0: S, 1: R, 2: C}),
    'clear_note': ((0, 1, 1), {0: S, 1: C, 2: R}),
    'clear_note_rc': ((0, 1, 1), {0: S, 1: R, 2: C}),
    'set_volume': ((0, 1, 1, 32), {0: S, 1: C, 2: R}),
    'set_speed': ((0, 1, 1, 6), {0: S, 1: C, 2: R}),
    'set_vibrato': ((0, 1, 1, 4, 4), {0: S, 1: C, 2: R}),
    'set_pattern_break': ((0, 1, 1, 0), {0: S, 1: C, 2: R}),
    'clear_row': ((0, 1), {0: S, 1: R}),
    'get_effective_row_count': ((0,), {0: S}),
    'keep_pattern': ((0,), {0: S}),
}


def _song(cls):
    song = cls()
    while len(song.pattern_seq) < 2:
        song.add_pattern()
    song.set_note(0, 1, 0, 1, 'C-5')
    return song


def _works(cls, method, args) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            getattr(_song(cls), method)(*args)
    except (ValueError, NotImplementedError):
        return False                       # not a call this format takes
    return True


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_cell_methods_refuse_bools_and_non_ints(cls) -> None:
    for method, (good, positions) in CALLS.items():
        if not _works(cls, method, good):
            continue
        for pos, what in positions.items():
            for bad in BAD:
                song = _song(cls)
                before = song.copy()
                args = list(good)
                args[pos] = bad
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    with pytest.raises(TypeError, match=rf"^Invalid {what} .* \(expected an int\)\.$"):
                        getattr(song, method)(*args)
                assert before.diff(song) == [], (method, args)


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_cell_methods_take_numpy_ints(cls) -> None:
    np = pytest.importorskip("numpy")
    song = _song(cls)
    song.set_note(np.int64(0), np.int64(1), np.int32(2), 1, 'C-5')
    assert song.get_note(np.int64(0), np.int64(2), np.int64(1)).period == 'C-5'
    assert song.get_effective_row_count(np.int64(0)) == song.get_effective_row_count(0)


@pytest.mark.parametrize("bad", [True, 1.0, '0', [0, True], [0.0]])
def test_transpose_checks_each_sequence_index(bad) -> None:
    song = _song(ITSong)
    before = song.copy()
    with pytest.raises(TypeError, match=r"Invalid sequence index .* \(expected an int\)\."):
        song.transpose(12, sequence_idx=bad)
    assert before.diff(song) == []
