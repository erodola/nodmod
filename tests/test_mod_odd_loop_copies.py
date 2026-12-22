"""Samples put into a MOD get loops its files store: whole words (#351)."""
from __future__ import annotations

import array
import warnings

import pytest

from nodmod import MODSong, OKTSong, SFXSong, load_song_from_bytes

from .test_mod_soundtracker import _stk_file


def _soundtracker(tmp_path, *loops: tuple[int, int]) -> MODSong:
    """A 15-sample module; sample 1, 2... (named ``smp0``, ``smp1``...) with these loops."""
    path = str(tmp_path / 'stk.mod')
    _stk_file(path, {})
    song = MODSong()
    song.load(path)
    for n, (start, length) in enumerate(loops, start=1):
        song.set_sample_pcm(n, array.array('b', range(100)))
        song.set_sample_loop(n, start, length)
    song.to_bytes()                      # a 15-sample file stores them
    return song


def test_mod_copy_drops_an_odd_loop_start_with_a_warning(tmp_path) -> None:
    src, song = _soundtracker(tmp_path, (11, 40)), MODSong()
    with pytest.warns(UserWarning, match=r"Source sample 1 \('smp0'\): loop \(11, 40\) is not in whole words: MOD "
                                         r"loop points are even; the loop is dropped\.") as caught:
        assert song.copy_sample_from(src, 1) == 1
    assert [w.filename for w in caught] == [__file__]
    assert song.get_sample_loop_type(1) == 'none' and len(song.get_sample(1).waveform) == 100
    back = load_song_from_bytes(song.to_bytes())
    assert list(back.get_sample(1).waveform) == list(range(100)) and back.get_sample_loop_type(1) == 'none'
    assert src.get_sample(1).repeat_point == 11          # the source is left alone


def test_mod_copy_samples_warns_for_the_ones_it_changes(tmp_path) -> None:
    src, song = _soundtracker(tmp_path, (11, 40), (12, 40)), MODSong()
    with pytest.warns(UserWarning) as caught:
        assert song.copy_samples_from(src, [1, 2]) == [1, 2]
    assert len(caught) == 1 and "'smp0'" in str(caught[0].message)
    assert (song.get_sample(2).repeat_point, song.get_sample(2).repeat_len) == (12, 40)
    song.to_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        other = MODSong()
        with pytest.raises(UserWarning):
            other.copy_samples_from(src, [2, 1])         # all or nothing with warnings as errors too
        assert other.n_actual_samples == 0 and not len(other.get_sample(1).waveform)


def test_mod_set_and_replace_sample_fit_odd_loops(tmp_path) -> None:
    src, song = _soundtracker(tmp_path, (11, 40)), MODSong()
    with pytest.warns(UserWarning, match="the loop is dropped"):
        song.set_sample(1, src.get_sample(1))
    assert src.get_sample(1).repeat_point == 11 and song.get_sample(1).repeat_len == 0
    with pytest.warns(UserWarning, match="the loop is dropped"):
        song.replace_sample(1, src.get_sample(1), keep_loop=False)
    song.to_bytes()
    plain = _soundtracker(tmp_path, (12, 40)).get_sample(1)
    song.set_sample(2, plain)
    assert song.get_sample(2) is plain                   # a sample the file stores is put in as it is


def test_mod_copies_without_a_loop_to_lose_do_not_warn(tmp_path) -> None:
    src = _soundtracker(tmp_path, (11, 40), (3, 2))      # (3, 2): no loop, from an odd byte
    other = _soundtracker(tmp_path, (12, 40))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        song = MODSong()
        song.copy_sample_from(src, 2)
        song.to_bytes()
        other.copy_sample_from(src, 1, 5)                # 15 samples to 15: kept, in bytes
        assert (other.get_sample(5).repeat_point, other.get_sample(5).repeat_len) == (11, 40)
        other.to_bytes()


def test_mod_convert_to_31_samples_saves_with_odd_loop_starts(tmp_path) -> None:
    src = _soundtracker(tmp_path, (11, 40), (3, 2))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        src.convert_to_31_samples()                      # the loop stays: the data before it goes
    assert (src.get_sample(1).repeat_point, src.get_sample(1).repeat_len) == (0, 40)
    assert src.get_sample_loop_type(2) == 'none'
    load_song_from_bytes(src.to_bytes())


def test_okt_and_sfx_copies_save_as_their_source() -> None:
    """Every Oktalyzer (and every SoundFX) song has the same loop rules, so a sample that saves there saves here."""
    okt = OKTSong()
    okt.load_sample_from_raw([0.1] * 64, 1)
    okt.set_sample_loop(1, 10, 20)
    to = OKTSong()
    to.copy_sample_from(okt, 1)
    assert load_song_from_bytes(to.to_bytes()).get_sample(1).repeat_point == 10
    for slots in (15, 31):
        sfx, other = SFXSong(15), SFXSong(slots)
        sfx.load_sample_from_raw([0.1] * 64, 1)
        sfx.set_sample_loop(1, 11, 20)                   # (SoundFX loop starts are in bytes)
        other.copy_sample_from(sfx, 1)
        assert load_song_from_bytes(other.to_bytes()).get_sample(1).repeat_point == 11
        sfx.convert_to_31_samples()
        assert load_song_from_bytes(sfx.to_bytes()).get_sample(1).repeat_point == 11
