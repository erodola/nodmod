"""v1.3.2 follow-up (#343 residuals): module-level functions refuse bools and floats and take numpy ints and
0-d integer arrays, and so do the private range checks every path reaches, wrapped or not."""
from __future__ import annotations

import pytest

from nodmod import DBMSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong, PTMSong, ULTSong, XMSong
from nodmod import effects, playback, scaling, soundtracker
from nodmod import medsong, stpsong

FUNCTIONS = [
    (medsong.tempo_to_bpm, (33,)), (playback.st2_tempo, (0x60,)), (soundtracker.cia_tempo, (100,)),
    (stpsong.cia_tempo, (14187,)), (scaling.scale_rate, (3, 2.0)), (scaling.scale_slide_arg, (0x12, 2.0, False)),
    (effects.split_xy, (0x12,)), (effects.merge_xy, (1, 2)),
]


@pytest.mark.parametrize('func, args', FUNCTIONS, ids=lambda v: getattr(v, '__qualname__', ''))
@pytest.mark.parametrize('bad', [True, False, 1.0, '1'])
def test_module_functions_refuse_bools_and_floats(func, args, bad) -> None:
    with pytest.raises(TypeError):
        func(bad, *args[1:])


def test_module_function_keywords_refuse_bools() -> None:
    with pytest.raises(TypeError):
        medsong.tempo_to_bpm(33, flags=True)
    with pytest.raises(TypeError):
        scaling.scale_rate(3, 2.0, top=True)
    with pytest.raises(TypeError):
        soundtracker.played_effect('A01', True, False)


@pytest.mark.parametrize('func, args', FUNCTIONS, ids=lambda v: getattr(v, '__qualname__', ''))
def test_module_functions_take_numpy_ints(func, args) -> None:
    np = pytest.importorskip('numpy')
    expected = func(*args)
    for value in (np.int64(args[0]), np.array(args[0])):
        result = func(value, *args[1:])
        assert result == expected and type(result) is type(expected)


def test_private_range_checks_take_0d_arrays_and_refuse_bools() -> None:
    np = pytest.importorskip('numpy')
    zero = np.array(0)
    checks = [
        (ITSong()._check_channel, zero), (IMFSong()._check_channel, zero), (MDLSong()._check_channel, zero),
        (DBMSong()._check_channel, zero), (XMSong()._check_rows, np.array(64)), (MEDSong()._check_tracks, np.array(4)),
        (MEDSong()._check_rows, np.array(64)), (MPTMSong()._check_sequence, zero), (DBMSong()._check_rows, np.array(64)),
    ]
    for check, value in checks:
        check(value)
        with pytest.raises((TypeError, ValueError, IndexError)):
            check(True)
    assert ITSong._note_arg(np.array(60)) == 60 and type(ITSong._note_arg(np.int64(60))) is int
    with pytest.raises(TypeError):
        ITSong._note_arg(True)


def test_channel_methods_take_0d_arrays_in_every_path() -> None:
    np = pytest.importorskip('numpy')
    for cls in (PTMSong, ULTSong, MODSong):
        song = cls()
        song.add_channel(np.array(1))
        song.remove_channel(np.array(0))
        assert type(song.n_channels) is int
    song = ITSong()
    song.scale_volume(0.5, channel=np.array(0))
