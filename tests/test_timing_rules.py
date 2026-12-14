"""Playback rules as data (#295 B7): every format states its ``TimingRules``, ``simulate`` reads
only them, patching a class's rules changes its timing, and ``_SLIDE_TEMPO_PER_TICK`` reaches
every format (D17)."""
from __future__ import annotations

import dataclasses
import inspect

import pytest

import nodmod
from nodmod import playback
from nodmod.playback import RULES, TimingRules, TimingSetup
from nodmod.song import Song

FORMATS = ["MODSong", "XMSong", "S3MSong", "ITSong", "MPTMSong", "STMSong", "STXSong", "MTMSong", "DIGISong",
           "OKTSong", "SFXSong", "PTMSong", "STPSong", "Composer669Song", "FARSong", "ULTSong", "IMFSong",
           "DBMSong", "MDLSong", "AMSSong", "MEDSong"]
# Formats with no pattern-break command, or one that always goes to row 0.
NO_BREAK_ROW = {"OKTSong", "SFXSong", "Composer669Song", "FARSong"}
# MPTM files choose their loop rules, tempo clamp and loop reset (the song's playback flags).
FILE_RULES = {"max_tempo", "loop_target_reset", "exclusive_loops", "jump_during_loop", "loop_cancels_jump",
              "reset_loops_on_jump"}


def _cls(name: str) -> type[Song]:
    return getattr(nodmod, name)


def test_simulate_reads_no_family() -> None:
    for fn in (playback._simulate, playback._pattern_loop):
        assert "family" not in inspect.getsource(fn)
    assert "family" not in inspect.getsource(Song.get_effective_row_count)


@pytest.mark.parametrize("name", FORMATS)
def test_every_format_states_its_rules(name: str) -> None:
    cls = _cls(name)
    owner = next(klass for klass in cls.__mro__ if "_TIMING_RULES" in vars(klass))
    assert owner is not Song and issubclass(owner, Song)
    assert isinstance(cls._TIMING_RULES, TimingRules)
    rules = cls()._timing_setup().rules
    fields = [f.name for f in dataclasses.fields(TimingRules)]
    skip = FILE_RULES if name == "MPTMSong" else set()
    assert {f: getattr(rules, f) for f in fields if f not in skip} == \
        {f: getattr(cls._TIMING_RULES, f) for f in fields if f not in skip}


def test_rules_of_formats_that_differ_from_their_preset() -> None:
    assert nodmod.DBMSong._TIMING_RULES == dataclasses.replace(RULES['it'], loop_skips_delayed_row=True)
    assert nodmod.ULTSong._TIMING_RULES == RULES['it']
    assert nodmod.STPSong._TIMING_RULES == dataclasses.replace(RULES['mtm'], decimal_break=False,
                                                                reset_loops_on_jump=True)
    med = nodmod.MEDSong._TIMING_RULES
    assert (med.loop_target_reset, med.exclusive_loops, med.jump_during_loop, med.loop_cancels_jump) == \
        (False, True, False, False)
    assert med.reset_loops_on_jump and med.loop_skips_delayed_row and med.max_tempo == nodmod.MEDSong.MAX_TEMPO


@pytest.mark.parametrize("name", [n for n in FORMATS if n not in NO_BREAK_ROW])
def test_patching_a_class_rules_changes_its_timing(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cls = _cls(name)
    song = cls()
    song.set_pattern_break(0, 0, 0, 16)
    before = song.get_song_duration()
    rules = cls._TIMING_RULES
    monkeypatch.setattr(cls, "_TIMING_RULES", dataclasses.replace(rules, decimal_break=not rules.decimal_break))
    assert song._timing_setup().rules.decimal_break is not rules.decimal_break
    if name not in ("STMSong", "STXSong"):    # Scream Tracker 2's break plays its own way (see STMSong)
        assert song.get_song_duration() != before
    monkeypatch.undo()
    assert song.get_song_duration() == before


@pytest.mark.parametrize("name", FORMATS)
def test_slide_tempo_hook_reaches_every_format(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cls = _cls(name)
    assert cls()._timing_setup().rules.tempo_slide_per_tick is True
    monkeypatch.setattr(cls, "_SLIDE_TEMPO_PER_TICK", False)
    assert cls()._timing_setup().rules.tempo_slide_per_tick is False
    assert cls._TIMING_RULES.tempo_slide_per_tick is True       # the class's rules are not changed


def test_mod_vblank_is_a_rule() -> None:
    song = nodmod.MODSong()
    assert song._timing_setup(vblank=True).rules.vblank is True
    assert song._timing_setup(vblank=False).rules == RULES['mod']


def test_family_stays_a_constructor_shortcut() -> None:
    setup = TimingSetup(family='xm', orders=[0], patterns=[], commands=lambda pat, row: [], speed=6, tempo=125)
    assert setup.rules is RULES['xm']
    with pytest.raises(TypeError):
        TimingSetup(orders=[0], patterns=[], commands=lambda pat, row: [], speed=6, tempo=125)
