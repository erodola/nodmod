"""Keyword-rename shims (#295 B11): XM's ``inst_idx`` family and ``copy_pattern_from(src_song=)`` renamed, the old
keywords kept with a ``DeprecationWarning``."""
from __future__ import annotations

import inspect
import io
import warnings

import pytest

from nodmod import ITSong, MODSong, MPTMSong, S3MSong, XMSong


_OLD_XM_NAMES = {'inst_idx', 'src_inst_idx', 'dst_inst_idx', 'inst_indices'}
_XM_NOT_RENAMED = {'set_note', 'set_note_rc',          # a cell's instrument, always called instrument_idx
                   'clear_envelope', 'get_sample_loop_type'}   # new in 1.3.0


def _xm_methods_with(name: str) -> list[str]:
    return sorted(m for m, f in vars(XMSong).items()
                  if callable(f) and not m.startswith('_') and name in inspect.signature(f).parameters)


def test_xm_signatures_use_the_new_names() -> None:
    for m, f in vars(XMSong).items():
        if callable(f) and not m.startswith('_'):
            assert not _OLD_XM_NAMES & set(inspect.signature(f).parameters), m


@pytest.mark.parametrize("method", [m for m in _xm_methods_with('instrument_idx') if m not in _XM_NOT_RENAMED]
                         + ['copy_sample_from', 'copy_samples_from', 'copy_instruments_from'])
def test_every_renamed_xm_method_has_the_shim(method) -> None:
    """Giving both names fails in the shim, before the method runs."""
    params = inspect.signature(getattr(XMSong, method)).parameters
    old, new = (('inst_indices', 'instrument_indices') if 'instrument_indices' in params
                else ('src_inst_idx', 'src_instrument_idx') if 'src_instrument_idx' in params
                else ('inst_idx', 'instrument_idx'))
    with pytest.raises(TypeError, match=f"got both '{old}' and '{new}'"):
        getattr(XMSong(), method)(**{old: 1, new: 1})


def test_the_renamed_xm_methods() -> None:
    assert len(_xm_methods_with('instrument_idx')) >= 40


def _xm_song() -> tuple[XMSong, int]:
    song = XMSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, [0.1] * 8, 1)
    return song, inst


def test_old_xm_keyword_warns_and_works() -> None:
    song, inst = _xm_song()
    with pytest.warns(DeprecationWarning, match=r"XMSong\.set_sample_volume\(inst_idx=\.\.\.\) is deprecated; "
                                                r"use instrument_idx="):
        song.set_sample_volume(inst_idx=inst, sample_idx=1, volume=33)
    assert song.get_sample(inst, 1).volume == 33
    with pytest.warns(DeprecationWarning, match="instrument_idx"):
        assert song.get_instrument(inst_idx=inst) is song.get_instrument(inst)


def test_new_xm_keyword_is_silent_and_positional_calls_are_unchanged() -> None:
    song, inst = _xm_song()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        song.set_sample_volume(instrument_idx=inst, sample_idx=1, volume=20)
        song.set_sample_volume(inst, 1, 21)
        assert song.get_sample(inst, 1) is song.get_sample(instrument_idx=inst, sample_idx=1)
        song.set_sample_loop(inst, 1, 0, 4, 2)
    assert song.get_sample(inst, 1).loop_type == 2
    assert song.get_sample(inst, 1).volume == 21


def test_both_xm_keywords_raise() -> None:
    song, inst = _xm_song()
    with pytest.raises(TypeError, match="got both 'inst_idx' and 'instrument_idx'"):
        song.get_sample(inst_idx=inst, instrument_idx=inst, sample_idx=1)


def test_xm_copy_sample_keywords() -> None:
    src, src_inst = _xm_song()
    dst = XMSong()
    dst_inst = dst.new_instrument()
    with pytest.warns(DeprecationWarning) as record:
        dst.copy_sample_from(src, src_inst_idx=src_inst, src_sample_idx=1, dst_inst_idx=dst_inst)
    assert sorted(str(w.message).split('(')[1].split('=')[0] for w in record) == ['dst_inst_idx', 'src_inst_idx']
    assert any("use instrument_idx=" in str(w.message) for w in record)
    with pytest.warns(DeprecationWarning, match="use src_instrument_idx="):
        dst.copy_samples_from(src, src_inst_idx=src_inst, src_sample_indices=[1], instrument_idx=dst_inst)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dst.copy_sample_from(src, src_instrument_idx=src_inst, src_sample_idx=1, instrument_idx=dst_inst)
        dst.copy_samples_from(src, src_inst, [1], dst_inst)
    assert len(dst.get_instrument(dst_inst).samples) == 4
    with pytest.raises(TypeError, match="got both 'dst_inst_idx' and 'instrument_idx'"):
        dst.copy_sample_from(src, src_inst, 1, dst_inst_idx=dst_inst, instrument_idx=dst_inst)


def test_xm_copy_instruments_from_keyword() -> None:
    src, src_inst = _xm_song()
    dst = XMSong()
    with pytest.warns(DeprecationWarning, match=r"copy_instruments_from\(inst_indices=\.\.\.\).*instrument_indices="):
        dst.copy_instruments_from(src, inst_indices=[src_inst])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dst.copy_instruments_from(src, instrument_indices=[src_inst])
        dst.copy_instruments_from(src, [src_inst])
    assert len(dst.instruments) == 3
    with pytest.raises(TypeError, match="got both"):
        dst.copy_instruments_from(src, inst_indices=[1], instrument_indices=[1])


def test_old_keyword_warning_points_at_the_caller() -> None:
    song, inst = _xm_song()
    with pytest.warns(DeprecationWarning) as record:
        song.get_instrument(inst_idx=inst)
    assert record[0].filename == __file__


@pytest.mark.parametrize("cls", [MODSong, XMSong, ITSong, MPTMSong, S3MSong])
def test_copy_pattern_from_src_keyword(cls) -> None:
    src, dst = cls(), cls()
    for song in (src, dst):
        if not song.patterns:
            song.add_pattern()
    assert list(inspect.signature(cls.copy_pattern_from).parameters)[1:] == ['src', 'src_pattern_idx']
    with pytest.warns(DeprecationWarning, match=rf"{cls.__name__}\.copy_pattern_from\(src_song=\.\.\.\) is deprecated; "
                                                r"use src="):
        dst.copy_pattern_from(src_song=src, src_pattern_idx=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dst.copy_pattern_from(src=src, src_pattern_idx=0)
        dst.copy_pattern_from(src, 0)
    with pytest.raises(TypeError, match="got both 'src_song' and 'src'"):
        dst.copy_pattern_from(src_song=src, src=src, src_pattern_idx=0)


def test_xm_load_sample_old_keyword() -> None:
    """``load_sample`` has a second decorator (file sources): the shim runs before it."""
    song, inst = _xm_song()
    wav = io.BytesIO()
    song.save_sample(inst, 1, wav)
    wav.seek(0)
    with pytest.warns(DeprecationWarning, match="use instrument_idx="):
        assert song.load_sample(inst_idx=inst, fname=wav) == 2
