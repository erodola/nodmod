"""Channels of formats with no mute flag are muted in memory (#77, #116): render leaves them out, save keeps every note."""
from __future__ import annotations

import os

import pytest

from nodmod import MODSong, XMSong, load_song
from .test_helpers import assert_raises, assert_true


@pytest.mark.parametrize("cls", [MODSong, XMSong])
def test_mute_keeps_notes_and_follows_channel_changes(cls, tmp_dir: str) -> None:
    song = cls()
    song.set_n_channels(6)
    song.set_note(0, 2, 0, 1, 'C-5', 'F03')
    song.set_note(0, 4, 1, 1, 'E-5')
    song.set_channel_enabled(2, False)
    song.set_channel_enabled(4, False)
    assert_true(not song.is_channel_enabled(2) and song.is_channel_enabled(3), "muted")
    assert_true(song.get_note(0, 0, 2).period == 'C-5', "notes kept")
    # render() plays a copy without the muted notes, keeping speed/tempo effects.
    played = song._render_source()
    assert_true(played is not song and played.get_note(0, 0, 2).period == '' and played.get_note(0, 0, 2).effect == 'F03',
                "render copy")
    assert_true(song.copy().is_channel_enabled(2) is False, "copies keep the mute")
    # Saved files have every note; the mute is not stored.
    path = os.path.join(tmp_dir, f"m.{song.file_extension}")
    song.save(path)
    back = load_song(path)
    assert_true(back.get_note(0, 0, 2).period == 'C-5' and back.is_channel_enabled(2), "saved unmuted")
    # Removing a channel keeps the mutes on the same channels.
    song.remove_channel(0)
    assert_true([song.is_channel_enabled(c) for c in range(5)] == [True, False, True, False, True], "shifted")
    song.set_n_channels(2)  # channel 3's mute goes with it
    assert_true(song._muted_channels == frozenset({1}), f"{song._muted_channels}")
    song.set_channel_enabled(1, True)
    assert_true(song.is_channel_enabled(1) and song._render_source() is song, "unmuted")
    assert_raises(IndexError, song.set_channel_enabled, 2, False)
    assert_raises(IndexError, song.is_channel_enabled, -1)


def test_mute_shows_in_diff() -> None:
    song = XMSong()
    muted = song.copy()
    muted.set_channel_enabled(0, False)
    found = song.diff(muted)
    assert_true([(d.field, d.a, d.b) for d in found] == [('muted_channels', frozenset(), frozenset({0}))], f"{found}")


@pytest.mark.parametrize("cls", [MODSong, XMSong])
def test_swap_channels_moves_the_mute(cls) -> None:
    song = cls()
    song.set_channel_enabled(0, False)
    song.swap_channels(0, 1)
    assert_true(song.is_channel_enabled(0) and not song.is_channel_enabled(1), "mute follows its channel")


@pytest.mark.parametrize("cls", ['STMSong', 'STXSong', 'Composer669Song', 'PTMSong'])
def test_fixed_channel_formats_mute_in_memory(cls, tmp_dir: str) -> None:
    """STM, STX, 669 and PTM store no mute either (#116)."""
    import nodmod
    song = getattr(nodmod, cls)()
    song.load_sample_from_raw([0.5, -0.5] * 50, 1)
    if not song.patterns:
        song.add_pattern()
    effect = {'Composer669Song': '', 'PTMSong': 'F03'}.get(cls, 'A03')
    song.set_note(0, 1, 0, 1, 'C-5', effect)
    song.set_channel_enabled(1, False)
    assert_true(not song.is_channel_enabled(1) and song.is_channel_enabled(0), "muted")
    assert_true(song.get_note(0, 0, 1).period == 'C-5', "notes kept")
    played = song._render_source()
    assert_true(played.get_note(0, 0, 1).period == '' and played.get_note(0, 0, 1).effect == effect,
                "render leaves the notes out, keeps the effects")
    assert_true(list(song.iter_playback_rows()) == list(played.iter_playback_rows()), "timing unchanged")
    assert_true(not song.copy().is_channel_enabled(1), "copies keep the mute")
    song.swap_channels(1, 2)
    assert_true(song.is_channel_enabled(1) and not song.is_channel_enabled(2), "follows its channel")
    path = os.path.join(tmp_dir, f"m.{song.file_extension}")
    song.save(path)
    assert_true(load_song(path).is_channel_enabled(2), "not stored")
    assert_raises(IndexError, song.set_channel_enabled, song.n_channels, False)
