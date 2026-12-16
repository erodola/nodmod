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


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_numpy_ints_as_channel_counts_and_volume_channels(cls) -> None:
    np = pytest.importorskip("numpy")
    song = _song(cls)
    song.scale_volume(0.5, channel=np.int64(1))
    song.scale_volume(0.5, channel=np.uint8(0))
    if cls in (Composer669Song, FARSong, OKTSong, SFXSong, STPSong, STMSong, STXSong):
        return                          # fixed channel counts
    n = song.n_channels
    song.set_n_channels(np.int64(n + 1))
    assert song.n_channels == n + 1 and type(song.n_channels) is int
    song.set_n_channels(np.int32(n))
    song.add_channel(np.int64(1))
    song.remove_channel(np.int16(n))
    assert song.n_channels == n


@pytest.mark.parametrize("cls", ALL, ids=lambda cls: cls.__name__)
def test_numpy_ints_are_stored_as_ints(cls) -> None:
    np = pytest.importorskip("numpy")
    song = _song(cls)
    song.set_note(np.int64(0), np.int64(0), np.int64(2), np.int64(1), 'C-5')
    assert type(song.get_note_raw(0, 0, 2).instrument_idx) is int
    song.transpose(np.int64(1))
    if cls in (MTMSong, PTMSong, FARSong, ULTSong, IMFSong, MDLSong):
        song.set_default_channel_panning(np.int64(1), np.int64(2))
        assert all(type(x) is int for x in song.channel_panning)
    for value in vars(song).values():
        if isinstance(value, list):
            assert not any(isinstance(x, np.generic) for x in value[:256])
        else:
            assert not isinstance(value, np.generic)
    song.to_bytes()


class _UserMixin:
    def clear_channel(self, channel):
        return channel


class _UserSong(_UserMixin, MODSong):
    def remove_channel(self, channel):
        return channel

    @staticmethod
    def add_channel(count=1):
        return count

    @classmethod
    def mute_channel(cls, channel, *args):
        return channel

    swap_channels = len         # a callable whose signature cannot be read


def test_user_subclasses_and_mixins_are_left_as_they_are() -> None:
    import inspect
    assert _UserSong().remove_channel('lead') == 'lead'
    assert _UserSong().clear_channel('lead') == 'lead'
    assert _UserMixin().clear_channel('lead') == 'lead'
    assert _UserSong.add_channel('x') == 'x' and _UserSong().add_channel('x') == 'x'
    assert _UserSong.mute_channel('lead') == 'lead'
    assert isinstance(inspect.getattr_static(_UserSong, 'add_channel'), staticmethod)
    assert isinstance(inspect.getattr_static(_UserSong, 'mute_channel'), classmethod)
    assert _UserSong.swap_channels is len
    assert not hasattr(_UserMixin.clear_channel, '_checks_int_arguments')
    assert not hasattr(_UserSong.remove_channel, '_checks_int_arguments')
    # nodmod's own methods stay checked, in the user's subclass too
    with pytest.raises(TypeError, match=r"Invalid channel index 'lead' \(expected an int\)\."):
        _UserSong().clear_channel_notes('lead')
    with pytest.raises(TypeError, match=r"Invalid channel index 'lead' \(expected an int\)\."):
        MODSong().remove_channel('lead')


def test_a_subclass_with_a_nodmod_like_module_name_is_left_as_it_is() -> None:
    namespace: dict = {'__name__': 'nodmod_extras', 'MODSong': MODSong}
    exec("class Ext(MODSong):\n    def clear_channel(self, channel):\n        return channel\n", namespace)
    assert namespace['Ext']().clear_channel('lead') == 'lead'
