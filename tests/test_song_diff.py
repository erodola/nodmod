"""song.diff(other) lists song-field, cell, instrument and sample differences."""
from __future__ import annotations

import os

import pytest

from nodmod import ITSong, MODSong, S3MSong, SongDifference, XMSong, load_song
from .test_helpers import assert_raises_msg, assert_true

MUSIC = os.path.join(os.path.dirname(__file__), '..', 'music')


@pytest.mark.parametrize("name", ["spice_it_up.mod", "catch_22.xm", "celestial_lullabye.s3m"])
def test_same_song_has_no_differences(name: str, tmp_dir: str) -> None:
    song = load_song(os.path.join(MUSIC, name))
    assert_true(song.diff(load_song(os.path.join(MUSIC, name))) == [], "loaded twice")
    assert_true(song.diff(song.copy()) == [], "a copy")
    path = os.path.join(tmp_dir, name)
    song.save(path)
    assert_true(song.diff(load_song(path)) == [], "saved and loaded")


def test_cell_and_song_field_differences() -> None:
    song = load_song(os.path.join(MUSIC, "catch_22.xm"))
    edited = song.copy()
    edited.set_note(0, 1, 4, 2, 'C-6', 'A0F')
    edited.set_songname("renamed")
    edited.default_tempo += 1
    found = song.diff(edited)
    fields = {(d.section, d.index, d.field) for d in found}
    assert_true(('song', (), 'songname') in fields and ('song', (), 'default_tempo') in fields, f"{fields}")
    cell = [d for d in found if d.section == 'cell']
    pattern = song.pattern_seq[0]
    assert_true({d.index for d in cell} == {(pattern, 1, 4)}, f"{cell}")
    assert_true(any(d.field == 'effect' and d.b == 'A0F' for d in cell), f"{cell}")
    assert_true(str(next(d for d in cell if d.field == 'effect')).startswith(f"cell (pattern {pattern}, channel 1, row 4) effect:"),
                str(cell[0]))
    assert_true(len(song.diff(edited, max_differences=1)) == 1, "stops early")


def test_xm_instrument_and_sample_differences() -> None:
    song = load_song(os.path.join(MUSIC, "catch_22.xm"))
    edited = song.copy()
    edited.instruments[0].volume_fadeout += 1
    edited.instruments[1].samples[0].volume = 1
    edited.instruments[1].samples[0].waveform[3] += 1
    edited.instruments[0].volume_envelope[1].value += 1
    found = {(d.section, d.index, d.field) for d in song.diff(edited)}
    assert_true(('instrument', (1,), 'volume_fadeout') in found, f"{found}")
    assert_true(('instrument', (1,), 'volume_envelope[1].value') in found, f"{found}")
    assert_true(('sample', (2, 1), 'volume') in found and ('sample', (2, 1), 'waveform[3]') in found, f"{found}")
    assert_true(not any(d.field.startswith('waveform') for d in song.diff(edited, waveforms=False)), "waveforms skipped")


@pytest.mark.parametrize("cls", [MODSong, XMSong, S3MSong, ITSong])
def test_patterns_and_samples_only_one_song_has(cls) -> None:
    a = cls()
    b = a.copy()
    b.add_pattern()
    b.set_sequence([0, 1])
    found = a.diff(b)
    assert_true(SongDifference('pattern', (1,), 'present', False, True) in found, f"{found}")
    assert_true(any(d.section == 'song' and d.field == 'pattern_seq' for d in found), f"{found}")


def test_mod_sample_and_format_tag() -> None:
    song = load_song(os.path.join(MUSIC, "spice_it_up.mod"))
    edited = song.copy()
    edited.set_n_channels(6)
    edited.get_sample(3).finetune = 5
    found = {(d.section, d.index, d.field) for d in song.diff(edited)}
    assert_true(('song', (), 'n_channels') in found and ('pattern', (0,), 'n_channels') in found, f"{found}")
    assert_true(('sample', (3,), 'finetune') in found, f"{found}")


def test_diff_refuses_other_formats() -> None:
    assert_raises_msg(TypeError, "Cannot diff MODSong with XMSong", MODSong().diff, XMSong())
    assert_raises_msg(ValueError, "max_differences", MODSong().diff, MODSong(), max_differences=0)


def test_diff_without_waveforms_does_not_decode() -> None:
    a, b = load_song(os.path.join(MUSIC, "catch_22.xm")), load_song(os.path.join(MUSIC, "catch_22.xm"))
    assert_true(a.diff(b, waveforms=False) == [], "same")
    assert_true(all('_pending' in vars(smp) for inst in a.instruments for smp in inst.samples if smp.length), "undecoded")


def test_used_queries_follow_direct_edits() -> None:
    song = load_song(os.path.join(MUSIC, "catch_22.xm"))
    before = song.get_used_instruments(resolved=False)
    song.pattern_seq = song.pattern_seq[:1]
    after = song.get_used_instruments(resolved=False)
    assert_true(len(after) < len(before), f"{before} -> {after}")
