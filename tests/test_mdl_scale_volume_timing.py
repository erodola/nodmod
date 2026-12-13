"""MDL ``scale_volume`` keeps what a cell's two effects play (#233).

A cell without a volume plays a second-column volume slide from its volume
column when it fits there (``G04`` and up; ``G01``-``G03`` amount to a slide of
0, which does not), and otherwise only the higher-ranked of its two effects; a
cell with a volume plays only the higher-ranked one. Durations were checked
against openmpt123.
"""
from __future__ import annotations

import pytest

from nodmod import MDLSong

ROW = 6 * 2.5 / 125


def _song(effect: str, effect2: str, volume: int = 0, *, shared: bool = False) -> tuple[MDLSong, int]:
    song = MDLSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(4), 1)
    song.set_note(0, 0, 0, inst, 'C-4', effect, effect2, volume)
    if shared:
        song.set_note(0, 1, 2, inst, 'C-4')            # another channel plays the sample: no default to scale
    return song, inst


def _cell(song: MDLSong) -> tuple[str, str, int]:
    note = song.get_note_raw(0, 0, 0)
    return note.effect, note.effect2, note.volume


def test_a_scaled_slide_does_not_stop_a_loop() -> None:
    song, _ = _song('E61', 'G08')
    assert song.get_effective_row_count(0) == 65
    before = song.get_song_duration()
    notes = song.scale_volume(0.1, channel=0)
    assert _cell(song) == ('E61', 'G04', 0)               # G01 would play no slide, and lose to nothing
    assert song.get_effective_row_count(0) == 65
    assert song.get_song_duration() == pytest.approx(before) == pytest.approx(65 * ROW)
    assert notes == ["1 volume slide next to a speed, tempo, jump, break, loop or row delay was scaled less than "
                     "asked: the scaled value would have changed which of its cell's two effects plays"]


@pytest.mark.parametrize('effect, effect2, factor, expected', [
    ('E61', 'H08', 0.1, 'H04'),
    ('EE2', 'G08', 0.2, 'G04'),
    ('E61', 'G01', 10, 'G03'),          # a larger slide would make the loop play
    ('E61', 'G10', 0, 'G04'),
])
def test_scaled_slides_keep_the_cells_timing(effect, effect2, factor, expected) -> None:
    song, _ = _song(effect, effect2)
    before = song.get_song_duration()
    rows = song.get_effective_row_count(0)
    notes = song.scale_volume(factor, channel=0)
    assert _cell(song)[1] == expected
    assert song.get_effective_row_count(0) == rows
    assert song.get_song_duration() == pytest.approx(before)
    assert len(notes) == 1 + (factor == 10)         # x10: the volume also reached the maximum


def test_slides_that_keep_the_timing_are_scaled_as_before() -> None:
    song, _ = _song('E61', 'G40')
    assert song.scale_volume(0.5, channel=0) == []
    assert _cell(song) == ('E61', 'G20', 0)
    song, _ = _song('E61', 'G08', 40)                 # with a volume, the slide outranks the loop at any size
    assert song.get_effective_row_count(0) == 64
    assert song.scale_volume(0.1, channel=0) == []
    assert _cell(song) == ('E61', 'G01', 4)
    song, _ = _song('F03', 'G08')                    # the speed outranks the slide: it plays either way
    song.scale_volume(0.1, channel=0)
    assert _cell(song) == ('F03', 'G01', 0)
    song, _ = _song('', 'G08')
    song.scale_volume(0.1, channel=0)
    assert _cell(song) == ('', 'G01', 0)


def test_no_volume_is_written_where_it_would_stop_a_loop() -> None:
    song, _ = _song('E61', 'G08', shared=True)
    before = song.get_song_duration()
    notes = song.scale_volume(0.5, channel=0)
    assert _cell(song) == ('E61', 'G04', 0)               # a volume would make the slide outrank the loop
    assert song.get_effective_row_count(0) == 65
    assert song.get_song_duration() == pytest.approx(before)
    assert notes == ["1 note with an instrument number had no free column for a volume; left at the default "
                     "volume: pattern 0 row 0 channel 0"]
    song, _ = _song('F03', 'G08', shared=True)       # the speed plays either way: the volume is written
    assert song.scale_volume(0.5, channel=0) == []
    assert _cell(song) == ('F03', 'G04', 128)


def test_sample_and_instrument_scaling_keep_the_timing_too() -> None:
    song, inst = _song('E61', 'G08')
    before = song.get_song_duration()
    song.scale_volume(0.1, instrument=inst)
    assert _cell(song) == ('E61', 'G04', 0)
    assert song.get_song_duration() == pytest.approx(before)
    song, inst = _song('E61', 'G08')
    song.scale_volume(0.1, sample=(inst, 1))
    assert _cell(song) == ('E61', 'G04', 0)
