"""scale_tempo and scale_volume (#68)."""
from __future__ import annotations

import math
import os

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong, load_song
from .test_helpers import assert_true

MUSIC = os.path.join(os.path.dirname(__file__), "..", "music")


def _cell(song, row, ch, seq=0):
    return song.get_note_raw(seq, row, ch)


# Tempo ------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["spice_it_up.mod", "catch_22.xm", "celestial_lullabye.s3m"])
@pytest.mark.parametrize("factor", [0.8, 1.2])
def test_scale_tempo_keeps_rows_and_scales_duration(name: str, factor: float) -> None:
    song = load_song(os.path.join(MUSIC, name))
    rows = [(r.sequence_idx, r.row, r.speed) for r in song.iter_playback_rows()]
    before = song.get_song_duration()
    notes = song.scale_tempo(factor)
    assert_true([(r.sequence_idx, r.row, r.speed) for r in song.iter_playback_rows()] == rows, "same rows")
    assert_true(abs(before / song.get_song_duration() / factor - 1) < 0.01, f"{factor}x as fast; {notes}")


def test_scale_tempo_commands_and_starting_tempo() -> None:
    xm = XMSong()
    xm.set_effect(0, 0, 4, 'F96')   # tempo 150
    xm.set_effect(0, 1, 5, 'F06')   # speed: unchanged
    assert_true(xm.scale_tempo(0.5) == [], "no notes")
    assert_true(xm.default_tempo == 63 and _cell(xm, 4, 0).effect == 'F4B' and _cell(xm, 5, 1).effect == 'F06', "scaled")
    it = ITSong()
    it.set_effect(0, 0, 3, 'T96')
    it.set_effect(0, 0, 5, 'T14')   # tempo slide up by 4
    it.set_effect(0, 0, 6, 'T00')   # repeat the last slide
    it.scale_tempo(0.5)
    assert_true(it.initial_tempo == 63 and [_cell(it, r, 0).effect for r in (3, 5, 6)] == ['T4B', 'T12', 'T00'], "IT")
    s3m = S3MSong()
    with pytest.raises(ValueError, match="starting tempo 125 would become 25"):
        s3m.scale_tempo(0.2)


def test_scale_tempo_out_of_range_changes_nothing() -> None:
    song = XMSong()
    song.set_effect(0, 0, 0, 'FFA')  # 250
    song.set_effect(0, 1, 2, 'F40')
    with pytest.raises(ValueError, match="tempo 250 would become 300"):
        song.scale_tempo(1.2)
    assert_true(_cell(song, 0, 0).effect == 'FFA' and _cell(song, 2, 1).effect == 'F40' and song.default_tempo == 125,
                "unchanged")
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            song.scale_tempo(bad)
    with pytest.raises(TypeError):
        song.scale_tempo(True)


def test_scale_tempo_mod_starting_tempo() -> None:
    song = MODSong()
    song.scale_tempo(1.2)
    assert_true(any(_cell(song, 0, ch).effect == 'F96' for ch in range(4)), "F96 (150) on the first row")
    assert_true(song.default_tempo == 150, "starts at 150")
    full = MODSong()
    for ch in range(4):
        full.set_effect(0, ch, 0, 'C20')
    notes = full.scale_tempo(1.2)
    assert_true(_cell(full, 1, 0).effect == 'F96' and "row 1" in notes[0], f"written on row 1: {notes}")


def test_scale_tempo_refuses_vblank_mod() -> None:
    song = MODSong()
    song._magic = "N.T."  # NoiseTracker: VBlank timing only
    with pytest.raises(ValueError, match="VBlank"):
        song.scale_tempo(1.5)


# Volume (MOD, XM, S3M) --------------------------------------------------------

def _mod_with_samples(n: int = 2) -> MODSong:
    song = MODSong()
    for i in range(1, n + 1):
        song.set_sample_pcm(i, bytes(range(16)), sample_width=1)
        song.samples[i - 1].volume = 40
    return song


def test_scale_volume_mod_sample() -> None:
    song = _mod_with_samples()
    song.set_note(0, 0, 0, 1, 'C-3', 'C30')   # sample 1 at 48
    song.set_note(0, 0, 4, 0, '', 'C20')      # no sample number: still sample 1 playing
    song.set_note(0, 0, 6, 0, '', 'A04')      # volume slide down 4: sample 1
    song.set_note(0, 1, 0, 2, 'C-3', 'C30')   # sample 2: untouched
    assert_true(song.scale_volume(0.5, sample=1) == [], "no notes")
    assert_true(song.samples[0].volume == 20 and song.samples[1].volume == 40, "default volume")
    assert_true([_cell(song, r, 0).effect for r in (0, 4, 6)] == ['C18', 'C10', 'A02'], "Cxx and slides of sample 1")
    assert_true(_cell(song, 0, 1).effect == 'C30', "sample 2 untouched")


def test_scale_volume_reports_ambiguous_cells_and_caps() -> None:
    song = _mod_with_samples()
    song.add_pattern()
    song.add_pattern()
    # Pattern 0 plays after pattern 1 (sample 1 latched) and after pattern 2 (sample 2 latched).
    song.pattern_seq = [1, 0, 2, 0]
    song.set_note(0, 0, 0, 1, 'C-3', '')  # order 0: pattern 1
    song.set_note(2, 0, 0, 2, 'C-3', '')  # order 2: pattern 2
    song.patterns[0].data[0][5].effect = 'C30'
    song.invalidate_caches()
    notes = song.scale_volume(2, sample=1)
    assert_true(song.patterns[0].data[0][5].effect == 'C30', "ambiguous cell left alone")
    assert_true(any("pattern 0 row 5 channel 0" in n for n in notes), notes)
    assert_true(song.samples[0].volume == 64 and any("maximum" in n for n in notes), notes)


def test_scale_volume_channel_writes_scaled_defaults() -> None:
    song = S3MSong()
    a = song.load_sample_from_raw(bytes(16), 1)
    b = song.load_sample_from_raw(bytes(16), 1)
    song.get_sample(a).volume, song.get_sample(b).volume = 40, 60
    song.set_note(0, 0, 0, a, 'C-4')
    song.set_note(0, 0, 4, b, 'C-4')      # sample b also plays on channel 1: not channel 0's alone
    song.set_note(0, 1, 0, b, 'C-4')
    song.set_note(0, 0, 8, 0, 'D-4')      # no instrument: keeps its volume
    song.set_volume(0, 0, 12, 50)
    assert_true(song.scale_volume(0.5, channel=0) == [], "no notes")
    assert_true(song.get_sample(a).volume == 20, "sample a: only channel 0 plays it, default scaled")
    assert_true(song.get_sample(b).volume == 60 and _cell(song, 4, 0).volume == 30, "b: scaled default written")
    assert_true(_cell(song, 0, 0).volume == -1 and _cell(song, 8, 0).volume == -1, "nothing written")
    assert_true(_cell(song, 12, 0).volume == 25 and _cell(song, 0, 1).volume == -1, "set volume scaled; ch 1 not")


def test_scale_volume_mod_channel_without_room() -> None:
    song = _mod_with_samples()
    song.set_note(0, 0, 0, 1, 'C-3', '')
    song.set_note(0, 1, 0, 1, 'C-3', '')
    song.set_note(0, 0, 4, 1, 'C-3', '401')    # no free effect column
    notes = song.scale_volume(0.5, channel=0)
    assert_true(_cell(song, 0, 0).effect == 'C14', "Cxx written")
    assert_true(len(notes) == 1 and "pattern 0 row 4 channel 0" in notes[0], notes)


def test_scale_volume_xm_instrument() -> None:
    song = XMSong()
    inst = song.new_instrument("i")
    song.load_sample_from_raw(inst, bytes(16), 1)
    song.get_sample(inst, 1).volume = 64
    song.set_note(0, 0, 0, inst, 'C-4')
    song.set_volume(0, 0, 0, 40)
    song.set_effect(0, 0, 2, 'A20')            # slide up 2
    song.get_note_raw(0, 3, 0).vol_cmd, song.get_note_raw(0, 3, 0).vol_val = 'd', 4
    song.scale_volume(0.5, instrument=inst)
    assert_true(song.get_sample(inst, 1).volume == 32 and _cell(song, 0, 0).vol_val == 20, "volumes")
    assert_true(_cell(song, 2, 0).effect == 'A10' and _cell(song, 3, 0).vol_val == 2, "slides")
    song.scale_volume(0.5, sample=(inst, 1))
    assert_true(song.get_sample(inst, 1).volume == 16, "by (instrument, sample)")


def test_scale_volume_arguments() -> None:
    song = _mod_with_samples()
    with pytest.raises(TypeError, match="one of"):
        song.scale_volume(0.5)
    with pytest.raises(TypeError, match="one of"):
        song.scale_volume(0.5, sample=1, channel=0)
    with pytest.raises(ValueError, match="no instruments"):
        song.scale_volume(0.5, instrument=1)
    with pytest.raises(IndexError):
        song.scale_volume(0.5, channel=4)
    with pytest.raises(ValueError):
        song.scale_volume(-1, sample=1)
    with pytest.raises(TypeError, match="pairs"):
        XMSong().scale_volume(0.5, sample=1)


# Volume (IT) ------------------------------------------------------------------

def test_scale_volume_it() -> None:
    song = ITSong()
    idx = song.load_sample_from_raw(bytes(16), 1)
    song.scale_volume(0.5, sample=idx)
    assert_true(song.get_sample(idx).global_volume == 32, "sample global volume")
    song.set_effect(0, 2, 0, 'M30')
    song.set_effect(0, 2, 1, 'N20')
    song.scale_volume(0.5, channel=2)
    assert_true(song.channel_volume[2] == 32 and _cell(song, 0, 2).effect == 'M18' and _cell(song, 1, 2).effect == 'N10',
                "channel volume, Mxx, Nxy")
    notes = song.scale_volume(4, channel=2)
    assert_true(song.channel_volume[2] == 64 and "maximum, 64" in notes[0], notes)
    with pytest.raises(ValueError, match="instruments"):
        song.scale_volume(0.5, instrument=1)


# The two-column formats through the shared _Volumes (#295 B4) ------------------------------------------------

def test_volumes_iterate_the_effect_columns_with_per_format_slide_flags() -> None:
    from nodmod import dbmsong, imfsong, scaling, ultsong
    assert hasattr(scaling._Volumes, 'slide_flags')
    for cls in (imfsong._IMFVolumes, dbmsong._DBMVolumes, ultsong._ULTVolumes):
        assert not {'explicit', 'slides', 'write', 'free_place'} & set(vars(cls)), cls


def _two_column_song(cls):
    song = cls()
    for ch in range(4):
        song.set_note(0, ch, 0, 0, '')
    return song


def test_scale_volume_imf_both_columns() -> None:
    from nodmod import IMFSong
    song = _two_column_song(IMFSong)
    for row, (effect, effect2) in enumerate([('', 'C30'), ('D0F', 'DF2'), ('E0F', 'EF0'), ('C40', 'D40')]):
        song.set_note(0, 0, row, 0, '', effect, effect2)
    assert song.scale_volume(0.5, channel=0) == []
    cells = [(song.patterns[0].data[0][row].effect, song.patterns[0].data[0][row].effect2) for row in range(4)]
    assert cells == [('', 'C18'), ('D08', 'D81'), ('E08', 'E80'), ('C20', 'D20')]


def test_scale_volume_dbm_both_columns() -> None:
    from nodmod import DBMSong
    song = _two_column_song(DBMSong)
    for row, (effect, effect2) in enumerate([('', 'C30'), ('A8F', 'AF8'), ('EA4', 'EB6'), ('C40', 'A40')]):
        song.set_note(0, 0, row, 0, '', effect, effect2)
    assert song.scale_volume(0.5, channel=0) == []
    cells = [(song.patterns[0].data[0][row].effect, song.patterns[0].data[0][row].effect2) for row in range(4)]
    assert cells == [('', 'C18'), ('A4F', 'AF4'), ('EA2', 'EB3'), ('C20', 'A20')]


def test_scale_volume_ult_both_columns_up_to_255() -> None:
    from nodmod import ULTSong
    song = _two_column_song(ULTSong)
    for row, (effect, effect2) in enumerate([('', 'CC0'), ('A8F', 'AF8'), ('EA4', 'EB6'), ('C40', 'A40')]):
        song.set_note(0, 0, row, 0, '', effect, effect2)
    assert song.scale_volume(0.5, channel=0) == []
    cells = [(song.patterns[0].data[0][row].effect, song.patterns[0].data[0][row].effect2) for row in range(4)]
    assert cells == [('', 'C60'), ('A48', 'A84'), ('EA2', 'EB3'), ('C20', 'A20')]
