"""remove_unused_patterns / _instruments / _samples renumber references, so the song plays the same."""
from __future__ import annotations

import os

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong, load_song
from .test_helpers import assert_true


def _played(song) -> list:
    return [tuple((c.period, c.instrument_idx) for c in r.cells)
            for r in song.iter_playback_rows(include_cells=True, resolved=False)]


@pytest.mark.parametrize("cls", [MODSong, XMSong, S3MSong, ITSong])
def test_remove_unused_patterns(cls, tmp_dir: str) -> None:
    song = cls()
    for _ in range(3):
        song.add_pattern()
    song.set_sequence([3, 1, 3])
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_note(1, 0, 0, 1, 'E-5')
    before = _played(song)
    mapping = song.remove_unused_patterns()
    assert_true(mapping == {1: 0, 3: 1} and len(song.patterns) == 2 and song.pattern_seq == [1, 0, 1], f"{mapping}")
    assert_true(_played(song) == before, "plays the same")
    path = os.path.join(tmp_dir, f"unused.{song.file_extension}")
    song.save(path)
    assert_true(_played(load_song(path)) == before, "and after saving")


def test_remove_unused_patterns_keeps_s3m_skip_markers() -> None:
    song = S3MSong()
    for _ in range(3):
        song.add_pattern()
    song.order_list_raw = [2, 0xFE, 3, 0xFF]
    song.pattern_seq = [2, 3]
    assert_true(song.remove_unused_patterns() == {2: 0, 3: 1} and song.order_list_raw == [0, 0xFE, 1, 0xFF],
                f"{song.order_list_raw}")


@pytest.mark.parametrize("cls", [MODSong, S3MSong])
def test_remove_unused_samples_mod_s3m(cls) -> None:
    song = cls()
    for idx in (1, 2, 3):
        song.load_sample_from_raw([0.1 * idx] * 20, sample_idx=idx) if cls is MODSong else \
            song.load_sample_from_raw([0.1 * idx] * 20, 1, sample_idx=idx)
    song.set_note(0, 0, 0, 3, 'C-5')
    song.set_note(0, 1, 0, 3, 'D-5')
    wave3 = list(song.get_sample(3).waveform)
    assert_true(song.remove_unused_samples() == {3: 1}, "sample 3 becomes 1")
    assert_true(list(song.get_sample(1).waveform) == wave3 and len(song.get_sample(2).waveform) == 0, "compacted")
    assert_true(song.get_note_raw(0, 0, 1).instrument_idx == 1, "notes renumbered")


def test_remove_unused_instruments_and_samples_it() -> None:
    song = ITSong()
    samples = [song.load_sample_from_raw([0.1 * i] * 20, 1, name=f"s{i}") for i in (1, 2, 3)]
    insts = [song.new_instrument(f"i{i}", smp) for i, smp in zip((1, 2, 3), samples)]
    song.set_note(0, 0, 0, insts[2], 'C-5')
    assert_true(song.remove_unused_instruments() == {3: 1} and len(song.instruments) == 1, "instrument 3 -> 1")
    assert_true(song.get_note_raw(0, 0, 0).instrument_idx == 1, "note renumbered")
    assert_true(song.remove_unused_samples() == {3: 1} and song.get_sample(1).name == "s3", "sample 3 -> 1")
    assert_true(song.instruments[0].keyboard[60][1] == 1, "keyboard renumbered")


def test_remove_unused_instruments_and_samples_xm() -> None:
    song = XMSong()
    for name in ("a", "b", "c"):
        inst = song.new_instrument(name)
        song.load_sample_from_raw(inst, [0.2] * 20, 1)
        song.load_sample_from_raw(inst, [0.4] * 20, 1)
    song.get_instrument(3).sample_map = [1] * 96       # instrument c only plays its second sample
    song.set_note(0, 0, 0, 3, 'C-5')
    assert_true(song.remove_unused_instruments() == {3: 1}, "instrument 3 -> 1")
    assert_true(song.get_instrument(1).name.startswith("c") and song.get_note_raw(0, 0, 0).instrument_idx == 1, "renumbered")
    assert_true(song.remove_unused_samples() == {(1, 2): 1}, "sample 2 -> 1")
    inst = song.get_instrument(1)
    assert_true(len(inst.samples) == 1 and inst.samples[0].waveform[0] == int(0.4 * 127) and inst.sample_map == [0] * 96,
                "map renumbered")


def test_remove_unused_patterns_keeps_it_pattern_names() -> None:
    song = ITSong()
    song.add_pattern()
    song.add_pattern()
    song.set_sequence([0, 2])
    song.pattern_names = ['intro', 'unused', 'chorus']
    song.remove_unused_patterns()
    assert_true(song.pattern_names == ['intro', 'chorus'], f"{song.pattern_names}")
