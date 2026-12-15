"""Every format's channel and pattern methods refuse a bool or non-int index or count with the shared
TypeError, before anything changes; numpy ints still work."""
from __future__ import annotations

import warnings

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong,
                    MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)

ALL = [AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong,
       MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong]
BAD = [True, False, 1.0, 1.5, '1', b'\x01']
# method: (good arguments, the positions to replace, the text naming them)
CALLS = {
    'clear_channel': ((1,), {0: 'channel index'}),
    'remove_channel': ((1,), {0: 'channel index'}),
    'clear_channel_notes': ((1,), {0: 'channel index'}),
    'mute_channel': ((1,), {0: 'channel index'}),
    'set_channel_enabled': ((1, False), {0: 'channel index'}),
    'is_channel_enabled': ((1,), {0: 'channel index'}),
    'swap_channels': ((0, 1), {0: 'channel index', 1: 'channel index'}),
    'add_channel': ((1,), {0: 'channel count'}),
    'set_n_channels': ((4,), {0: 'channel count'}),
    'add_pattern': ((64,), {0: 'row count'}),
    'resize_pattern': ((0, 32), {0: 'sequence index', 1: 'row count'}),
    'clear_pattern': ((0,), {0: 'sequence index'}),
    'remove_pattern': ((0,), {0: 'sequence index'}),
    'insert_pattern': ((0,), {0: 'sequence index'}),
    'duplicate_pattern': ((0,), {0: 'sequence index'}),
    'remove_patterns_after': ((0,), {0: 'sequence index'}),
    'keep_pattern': ((0,), {0: 'sequence index'}),
    'shift_pattern': ((0, 1), {0: 'sequence index', 1: 'row shift'}),
    'add_to_sequence': ((0,), {0: 'pattern index'}),
}


def _song(cls):
    song = cls()
    while len(song.pattern_seq) < 2:
        song.add_pattern()
    song.set_note(0, 1, 0, 1, 'C-5')
    return song


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_channel_and_pattern_methods_refuse_bools_and_non_ints(cls) -> None:
    for method, (good, positions) in CALLS.items():
        if method == 'add_pattern' and 'n_rows' not in getattr(cls, method).__code__.co_varnames:
            positions = {}                     # MOD's add_pattern takes no row count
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
                assert (song.n_channels, song.pattern_seq) == (before.n_channels, before.pattern_seq), (method, args)


def test_keywords_are_checked_too() -> None:
    song = _song(ITSong)
    with pytest.raises(TypeError, match=r"Invalid row count True \(expected an int\)\."):
        song.resize_pattern(sequence_idx=0, n_rows=True)
    with pytest.raises(TypeError, match=r"Invalid channel index 1\.0 \(expected an int\)\."):
        song.scale_volume(0.5, channel=1.0)


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_numpy_ints_still_work(cls) -> None:
    np = pytest.importorskip("numpy")
    song = _song(cls)
    song.clear_channel(np.int64(1))
    song.swap_channels(np.int64(0), np.int64(1))
    song.clear_pattern(np.int32(0))
    song.duplicate_pattern(np.int64(0))
    song.remove_pattern(np.int64(2))
    assert len(song.pattern_seq) == 2


def test_methods_keep_their_signatures_and_docs() -> None:
    import inspect
    assert list(inspect.signature(ITSong.resize_pattern).parameters) == ['self', 'sequence_idx', 'n_rows']
    assert XMSong.clear_channel.__doc__ and 'channel' in XMSong.clear_channel.__doc__
