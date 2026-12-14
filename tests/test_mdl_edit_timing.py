"""MDL edits that keep or clear a cell's columns do not start a timing command it did not play (#252).

A cell plays one of its two effects (the other from its volume column when it
fits there and the cell has no volume): in ``('E61', 'G01')`` the volume slide
keeps the loop from playing. Durations were checked against openmpt123.
"""
from __future__ import annotations

import random

import pytest

from nodmod import MDLSong
from nodmod.mdlsong import _played_timing

ROW = 6 * 2.5 / 125


def _song(effect: str, effect2: str, volume: int = 0) -> MDLSong:
    """Row 0 of channel 0 holds the effects, row 4 a note: an ``E61`` loop that plays adds a row."""
    song = MDLSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(64), 1)
    song.set_note(0, 0, 0, 0, '', effect, effect2, volume)
    song.set_note(0, 0, 4, inst, 'C-4')
    return song


def _cell(song: MDLSong) -> tuple[str, str, int]:
    note = song.get_note_raw(0, 0, 0)
    return note.effect, note.effect2, note.volume


@pytest.mark.parametrize('edit', [
    lambda song: song.clear_channel_notes(0),
    lambda song: song.set_note(0, 0, 0, 0, '', '', ''),
    lambda song: song.set_note(0, 0, 0, 0, '', None, ''),
])
def test_clearing_the_slide_does_not_start_the_loop(edit) -> None:
    song = _song('E61', 'G01')
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    edit(song)
    assert _cell(song) == ('', '', 0)
    assert song.get_song_duration() == pytest.approx(64 * ROW)     # openmpt123: 7.68 s (7.80 s with the loop)


def test_taking_the_volume_away_does_not_start_the_loop() -> None:
    song = _song('E61', 'G08', 40)                        # with a volume, the slide outranks the loop
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.set_note(0, 0, 0, 0, '', None, None, 0)          # without one, the slide would move to the volume column
    assert _cell(song) == ('', 'G08', 0)
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song = _song('E61', 'G08', 40)
    song.clear_channel_notes(0)
    assert _cell(song) == ('', '', 0)
    assert song.get_song_duration() == pytest.approx(64 * ROW)


def test_set_note_writes_a_volume_as_given_and_set_volume_checks_it() -> None:
    # A cell with a volume plays one of its two effects (#261): set_note writes the volume it is given, even
    # one that stops the loop; set_volume refuses it and leaves the cell as it was.
    song = _song('E61', 'G08')
    assert song.get_song_duration() == pytest.approx(65 * ROW)
    with pytest.raises(ValueError, match="volume 40 would keep a command of the cell.s E61 and G08 from playing"):
        song.set_volume(0, 0, 0, 40)
    assert _cell(song) == ('E61', 'G08', 0)
    assert song.get_song_duration() == pytest.approx(65 * ROW)
    song.set_note(0, 0, 0, 0, '', None, None, 40)
    assert _cell(song) == ('E61', 'G08', 40)
    assert song.get_song_duration() == pytest.approx(64 * ROW)     # openmpt123: 7.68 s (7.80 s with the loop)


def test_what_the_cell_plays_and_written_effects_are_kept() -> None:
    song = _song('E61', 'G08')                            # the slide fits the volume column: the loop plays
    assert song.get_song_duration() == pytest.approx(65 * ROW)
    song.clear_channel_notes(0)
    assert _cell(song) == ('E61', '', 0)
    assert song.get_song_duration() == pytest.approx(65 * ROW)
    song = _song('E61', 'G01')
    song.set_note(0, 0, 0, 0, '', None, 'F06')            # a speed written plays: the loop is not dropped
    assert _cell(song) == ('E61', 'F06', 0)
    song = _song('', 'EE2')
    song.set_note(0, 0, 0, 0, '', '160')                  # the portamento written plays from the volume column
    assert _cell(song) == ('160', 'EE2', 0)
    assert song.get_song_duration() == pytest.approx(66 * ROW)


def test_random_cells_keep_their_timing_when_columns_are_kept_or_cleared() -> None:
    rng = random.Random(252)
    done = 0
    while done < 1500:
        effect = '' if rng.random() < 0.2 else rng.choice('123456789ABCDEF') + rng.choice(
            ['60', '61', 'E2', 'A3', '01', '06', '80', f"{rng.randrange(256):02X}"])
        letter = rng.choice('GHGHIJKL7BDEF')
        effect2 = '' if rng.random() < 0.2 else letter + f"{rng.choice([1, 4, 8, 0x40, 0xE1, rng.randrange(256)]):02X}"
        song = MDLSong()
        try:
            song.set_note(0, 0, 0, 0, '', effect, effect2, rng.choice([0, 40]))
        except ValueError:
            continue
        done += 1
        note = song.get_note_raw(0, 0, 0)
        before = _played_timing(note.volume, note.effect, note.effect2)
        if rng.random() < 0.3:
            song.clear_channel_notes(0)
        else:
            song.set_note(0, 0, 0, 0, '', rng.choice([None, '']), rng.choice([None, '']), rng.choice([None, 0]))
        note = song.get_note_raw(0, 0, 0)
        assert _played_timing(note.volume, note.effect, note.effect2) == before, (effect, effect2)
