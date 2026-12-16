"""A version 0 MDL song refuses up front, with save's message and before anything changes, the settings its
files cannot store (v1.3.2 audit)."""
from __future__ import annotations

import os

import pytest

from nodmod import MDLSample, MDLSong, load_song_from_bytes

V0_SETTINGS = "settings version 0 MDL files cannot store"


def _v0_song() -> MDLSong:
    song = MDLSong()
    song.version = 0
    song.new_instrument()
    song.load_sample_from_raw(1, [0.1] * 32, 1)
    data = song.to_bytes()
    loaded = load_song_from_bytes(data)
    assert isinstance(loaded, MDLSong) and loaded._v0
    return loaded


@pytest.mark.parametrize('call,args,match', [
    ('set_volume_envelope', (1, [(0, 32), (10, 16), (20, 0)]), V0_SETTINGS),
    ('set_panning_envelope', (1, [(0, 32)]), V0_SETTINGS),
    ('set_pitch_envelope', (1, [(0, 32)]), V0_SETTINGS),
    ('set_sample_last_note', (1, 1, 'C-3'), V0_SETTINGS),
    ('set_sample_panning', (1, 1, 10), V0_SETTINGS),
    ('set_sample_fadeout', (1, 1, 5), V0_SETTINGS),
    ('set_sample_vibrato', (1, 1, 1, 1), V0_SETTINGS),
    ('set_sample_volume', (1, 1, None), V0_SETTINGS),
    ('set_instrument_name', (1, 'lead'), "has a name"),
    ('new_instrument', ('lead',), "has a name"),
    ('duplicate_sample', (1, 1), "play one sample per number"),
])
def test_v0_setters_refuse_what_save_refuses(call, args, match) -> None:
    song = _v0_song()
    before = song.to_bytes()
    with pytest.raises(ValueError, match=match):
        getattr(song, call)(*args)
    assert song.to_bytes() == before


def test_v0_add_sample_with_settings_is_refused() -> None:
    song = MDLSong()
    song.version = 0
    song.new_instrument()
    smp = MDLSample()
    smp.fadeout = 100
    with pytest.raises(ValueError, match=V0_SETTINGS):
        song.add_sample(1, smp)
    assert not song.get_instrument(1).samples


def test_v0_setters_take_what_save_stores() -> None:
    song = _v0_song()
    song.set_sample_volume(1, 1, 40)
    song.set_sample_fadeout(1, 1, 0)
    song.set_instrument_name(1, '')
    assert load_song_from_bytes(song.to_bytes()).get_sample(1, 1).volume == 40


def test_v1_song_still_takes_them() -> None:
    song = MDLSong()
    song.new_instrument('lead')
    song.load_sample_from_raw(1, [0.1] * 32, 1)
    song.set_volume_envelope(1, [(0, 32), (10, 16), (20, 0)])
    song.set_sample_fadeout(1, 1, 5)
    song.to_bytes()


def test_ultrashort_corpus_file() -> None:
    path = os.path.expanduser('~/.cache/nodmod-corpus/mdl/ultrashort.mdl')
    if not os.path.isfile(path):
        pytest.skip("local corpus file not present")
    from nodmod import load_song
    song = load_song(path)
    before = song.to_bytes()
    with pytest.raises(ValueError, match=V0_SETTINGS):
        song.set_volume_envelope(1, [(0, 32), (10, 16), (20, 0)])
    assert song.to_bytes() == before
