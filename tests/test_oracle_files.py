"""The files the openmpt123 oracle tier takes from its folder, and the subsongs it compares (#351)."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from nodmod import IMFSong, ITSong, MEDSong, MODSong, S3MSong, XMSong

from . import test_oracle_openmpt as oracle
from .openmpt_helpers import needs_openmpt, openmpt_subsongs, seconds


@pytest.mark.parametrize("fmt", ["dsm", "gdm", "amf", "psm", "dtm", "dsym", "gtk", "gt2"])
def test_isolated_voice_keeps_speed_from_another_channel(fmt: str) -> None:
    from array import array
    from nodmod import _formats
    np, lib = oracle.channel_tools()
    song = _formats.BY_NAME[fmt].load_class()()
    song.set_sample_pcm(1, array('b', [120]) * 300)
    if fmt == 'gt2':
        song.new_instrument('Test', sample_idx=1)
    song.set_speed(0, 1, 0, 3)
    song.set_note(0, 0, 3, 1, 'C-4')
    heard = oracle.channel_sound(lib, song.to_bytes(), 0, song.n_channels, .5, fmt in oracle._VOLUME_DOWN)
    assert np.flatnonzero(heard)[0] == round(.18 * oracle.RATE)


def test_oracle_takes_octamed_files_whatever_their_name(tmp_path) -> None:
    names = {'song.med': 0, 'song.mmd1': 1, 'med.song': 2, 'noextension': 3, 'song.bin': 1}
    for name, version in names.items():
        song = MEDSong()
        song.version = version
        (tmp_path / name).write_bytes(song.to_bytes())
    (tmp_path / 'README.md').write_text('MMD1 files')
    (tmp_path / 'short').write_bytes(b'MM')
    files = oracle._oracle_files(str(tmp_path))
    assert sorted(p.name for p in files) == ['med.song', 'noextension', 'song.bin', 'song.med', 'song.mmd1']
    text = oracle.missing_formats(files)
    assert '28 of 29 formats' in text and ' med' not in text.split(';')[0] and text.endswith('OctaMED versions: MMDC')
    (tmp_path / 'song.mod').write_bytes(MODSong().to_bytes())
    os.remove(tmp_path / 'med.song')
    text = oracle.missing_formats(oracle._oracle_files(str(tmp_path)))
    assert '27 of 29 formats' in text and text.endswith('OctaMED versions: MMD2, MMDC')


def _two_subsongs(second_note: str = 'C-5', second_rows: int = 32) -> bytes:
    """A MOD whose first order jumps back to itself, with a second song behind it."""
    song = MODSong()
    song.load_sample_from_raw([0.5, -0.5] * 2000, 1)
    song.add_pattern()
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_effect(0, 1, 63, 'B00')
    song.set_note(1, 0, 0, 1, second_note)
    song.set_effect(1, 1, second_rows - 1, 'B01')
    return song.to_bytes()


def test_seconds_reads_openmpt123_durations() -> None:
    assert seconds('00:07.680') == 7.68 and seconds('04:57.773') == 297.773 and seconds('1:00:01.500') == 3601.5


@needs_openmpt
def test_openmpt_subsongs_lists_every_subsong(tmp_path) -> None:
    path = tmp_path / 'two.mod'
    path.write_bytes(_two_subsongs())
    assert openmpt_subsongs(path) == pytest.approx([7.68, 3.84], abs=0.01)
    assert len(openmpt_subsongs(path, 1)) == 1
    (tmp_path / 'text.mod').write_text('no module')
    assert openmpt_subsongs(tmp_path / 'text.mod') == []


@needs_openmpt
class TestSubsongAudio:
    @pytest.mark.parametrize('cls', [ITSong, XMSong, S3MSong])
    @pytest.mark.parametrize('length', [3, 4, 24])
    def test_interpolation_at_loop_end(self, tmp_path, monkeypatch, cls, length):
        settings = oracle.PCM_ARGS.copy()
        settings[settings.index('--filter') + 1] = '8'
        monkeypatch.setattr(oracle, 'PCM_ARGS', settings)
        song = cls()
        bank = (song.new_instrument(),) if cls is XMSong else ()
        song.load_sample_from_raw(*bank, bytes(8 + length) + bytes([127] * 128), 1)
        song.set_sample_loop(*bank, 1, 8, length)
        song.set_note(0, 0, 0, 1, 'C-5')
        before = oracle._save(song, tmp_path, 'before')
        after = oracle._compacted(song, tmp_path)
        oracle._assert_same_render(song, before, after, tmp_path, compact=True)

    def test_oracle_compares_the_subsongs_past_the_first(self, tmp_path, monkeypatch) -> None:
        path, same, other = (tmp_path / name for name in ('a.mod', 'same.mod', 'other.mod'))
        path.write_bytes(_two_subsongs())
        same.write_bytes(path.read_bytes())
        other.write_bytes(_two_subsongs('E-5'))              # only the second subsong sounds different
        song = oracle._load(path)
        oracle._assert_same_render(song, path, same, tmp_path)
        with pytest.raises(AssertionError, match='subsong 1: renders differ'):
            oracle._assert_same_render(song, path, other, tmp_path)
        monkeypatch.setattr(oracle, 'MAX_SUBSONGS', 1)       # (the cap)
        with pytest.raises(pytest.skip.Exception, match='subsong cap'):
            oracle._assert_same_render(song, path, other, tmp_path)

    def test_only_the_second_traversal_changes(self, tmp_path) -> None:
        song = IMFSong()
        song.load_sample_from_raw(song.new_instrument(), bytes([20, 40] * 32), 1)
        song.set_effect(0, 0, 0, 'T00')
        song.add_pattern()
        song.set_note(1, 0, 0, 1, 'C-5')
        song.add_pattern()
        song.set_note(2, 0, 0, 1, 'D-5', 'T02')
        song.order_list_raw = [0, 255, 1, 2]
        before = oracle._save(song, tmp_path, 'before')
        song.order_list_raw = [0, 1, 255, 2]
        after = oracle._save(song, tmp_path, 'after')
        with pytest.raises(AssertionError, match='subsong 1: repeat: renders differ'):
            oracle._assert_same_render(song, before, after, tmp_path)


def _compare_synthetic(tmp_path, monkeypatch, render, *, input_count=2, saved_count=2):
    original, saved = tmp_path / "in.mod", tmp_path / "out.mod"

    def info(path, subsong=0):
        return {"Subsongs": str(input_count if path == original else saved_count), "Duration": "00:01.000"}

    monkeypatch.setattr(oracle, "_info", info)
    monkeypatch.setattr(oracle, "_full_render", render)
    song = SimpleNamespace(file_extension="mod", load_warnings=[])
    oracle._assert_same_render(song, original, saved, tmp_path)


def test_late_repeat_mismatch(tmp_path, monkeypatch):
    visits = set()

    def render(path, subsong, repeat):
        visits.add((path.name, subsong, repeat))
        return 12, b"changed" if (path.name, subsong, repeat) == ("out.mod", 1, 1) else b"same"

    with pytest.raises(AssertionError, match="subsong 1.*repeat"):
        _compare_synthetic(tmp_path, monkeypatch, render)
    assert len(visits) == 8


def test_missing_alternate_start(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match="subsongs"):
        _compare_synthetic(tmp_path, monkeypatch, None, saved_count=1)


def test_random_start_cannot_hide_a_later_failure(tmp_path, monkeypatch):
    observations = iter(range(50))

    def render(path, subsong, repeat):
        return 16, next(observations) if not subsong else path.name

    with pytest.raises(AssertionError, match="subsong 1"):
        _compare_synthetic(tmp_path, monkeypatch, render)


def test_variable_source_skips_after_checking_every_start(tmp_path, monkeypatch):
    visits = []

    def render(path, subsong, repeat):
        visits.append((subsong, repeat))
        return 16, len(visits) if not subsong else 0

    with pytest.raises(pytest.skip.Exception, match="variable"):
        _compare_synthetic(tmp_path, monkeypatch, render)
    assert (1, 1) in visits


def test_time_limit_is_inconclusive(tmp_path, monkeypatch):
    def render(path: Path, subsong: int, repeat: int):
        if repeat:
            raise oracle.RenderLimit("render time cap")
        return 16, b"a"

    with pytest.raises(pytest.skip.Exception, match="time cap"):
        _compare_synthetic(tmp_path, monkeypatch, render)


def test_cap_is_inconclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(oracle, "MAX_SUBSONGS", 1)
    with pytest.raises(pytest.skip.Exception, match="subsong cap"):
        _compare_synthetic(tmp_path, monkeypatch, lambda *args: (16, b"a"))


def test_swing_normalization_does_not_certify_an_unstable_original(tmp_path, monkeypatch):
    visits = iter(range(50))

    def render(path, subsong, repeat):
        return 16, b'stable' if 'steady' in path.name else next(visits)

    monkeypatch.setattr(oracle, '_info', lambda path: {'Duration': '00:01.000'})
    monkeypatch.setattr(oracle, '_full_render', render)
    monkeypatch.setattr(oracle, '_without_swing', lambda data: data)
    original, saved = tmp_path / 'original.it', tmp_path / 'saved.it'
    original.write_bytes(b'original')
    saved.write_bytes(b'saved')
    with pytest.raises(pytest.skip.Exception, match='variable'):
        oracle._assert_same_render(SimpleNamespace(file_extension='it'), original, saved, tmp_path, compact=True)


def test_declared_swing_cannot_pass_on_matching_random_draws(tmp_path, monkeypatch):
    song = ITSong()
    song.load_sample_from_raw(bytes([20, 40] * 128), 1)
    song.new_instrument('pulse', sample_idx=1)
    song.set_instrument_random_variation(1, volume=3)
    song.set_note(0, 0, 0, 1, 'C-5', 'B00')
    a, b = (oracle._save(song, tmp_path, stem) for stem in ('a', 'b'))
    monkeypatch.setattr(oracle, '_info', lambda path: {'Duration': '00:01.000'})
    monkeypatch.setattr(oracle, '_full_render', lambda *args: (16, b'same'))
    with pytest.raises(pytest.skip.Exception, match='variable'):
        oracle._assert_same_render(song, a, b, tmp_path, compact=True)
