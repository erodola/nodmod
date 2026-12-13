"""Fast copies, cells with ``__slots__``, a diff that keeps patterns as stored, bulk edits that build
only the patterns they change (#201)."""
from __future__ import annotations

import copy
import copyreg
import dataclasses
import io
import os
import pickle

import pytest

import nodmod
from nodmod import (AMSNote, CellView, DBMNote, EffectView, IMFNote, ITNote, MDLNote, MODSong, Note, S3MNote,
                    S3MSong, SongDifference, STPNote, ULTNote, XMNote, load_song)
from nodmod import scaling
from nodmod.effects import EFFECT_CODES, decode_effect
from nodmod.types import Pattern
from .test_helpers import assert_true

MUSIC = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'music')
FIXTURES = ('catch_22.xm', 'celestial_lullabye.s3m', 'spice_it_up.mod')

CELLS = [
    Note(1, 'C-5', 'A06'),
    XMNote(2, 'D-4', 'F06', 'v', 40),
    S3MNote(3, 'E-3', 'T80', 32),
    ITNote(4, 'off', 'SB2', 'p', 12),
    STPNote(5, 'F-2', '4F06'),
    ULTNote(6, 'G-1', 'F06', 'A0F'),
    IMFNote(7, 'A-2', '106', 'D0F'),
    DBMNote(8, 'B-3', 'F06', 'A0F'),
    MDLNote(9, 'C#4', '106', 'G0F', 200),
    AMSNote(10, 'D#5', '0F80', '', 40, '0A01', '2D05'),
]


def _load(name: str):
    return load_song(os.path.join(MUSIC, name))


def _stored(song) -> list[bool]:
    return [pat._stored_cells() is not None for pat in song.patterns]


def _built(song):
    for pat in song.patterns:
        pat.data  # noqa: B018 - builds the grid
    return song


# Cells: __slots__, copies, pickles ----------------------------------------------------------------

@pytest.mark.parametrize('note', CELLS, ids=lambda n: type(n).__name__)
def test_cells_hold_their_fields_only(note) -> None:
    assert_true(not hasattr(note, '__dict__'), "no __dict__")
    with pytest.raises(AttributeError):
        note.anything_else = 1
    assert_true(list(note._fields()) == list(type(note)._FIELDS), "fields in order")
    assert_true(set(type(note)._FIELDS) == {name for cls in type(note).__mro__ for name in getattr(cls, '__slots__', ())},
                "_FIELDS lists every slot")
    fresh = type(note)()
    assert_true(repr(fresh) == repr(type(note)()) and fresh.is_empty(), "defaults")


@pytest.mark.parametrize('note', CELLS, ids=lambda n: type(n).__name__)
def test_cell_copies_and_pickles(note) -> None:
    for other in [copy.copy(note), copy.deepcopy(note)] + [
            pickle.loads(pickle.dumps(note, protocol)) for protocol in range(pickle.HIGHEST_PROTOCOL + 1)]:
        assert_true(type(other) is type(note) and other is not note, "a new cell of the same class")
        assert_true(other._fields() == note._fields() and repr(other) == repr(note), "same fields")
    copied = copy.copy(note)
    copied.effect = ''
    assert_true(note.effect != '', "a copy is independent")


# Pickles written by nodmod 1.2.1, whose cells and views had a __dict__ (protocols 0, 2 and 5).
OLD_PICKLES = [
    (b'ccopy_reg\n_reconstructor\np0\n(cnodmod.types\nS3MNote\np1\nc__builtin__\nobject\np2\nNtp3\nRp4\n(dp5\n'
     b'Vinstrument_idx\np6\nI3\nsVperiod\np7\nVC-5\np8\nsVeffect\np9\nVA06\np10\nsVvolume\np11\nI32\nsb.',
     S3MNote(3, 'C-5', 'A06', 32)),
    (b'\x80\x02cnodmod.types\nS3MNote\nq\x00)\x81q\x01}q\x02(X\x0e\x00\x00\x00instrument_idxq\x03K\x03X\x06\x00\x00'
     b'\x00periodq\x04X\x03\x00\x00\x00C-5q\x05X\x06\x00\x00\x00effectq\x06X\x03\x00\x00\x00A06q\x07X\x06\x00\x00\x00'
     b'volumeq\x08K ub.',
     S3MNote(3, 'C-5', 'A06', 32)),
    (b'\x80\x05\x95\x8d\x00\x00\x00\x00\x00\x00\x00\x8c\x0enodmod.amssong\x94\x8c\x07AMSNote\x94\x93\x94)\x81\x94}'
     b'\x94(\x8c\x0einstrument_idx\x94K\x02\x8c\x06period\x94\x8c\x03D-4\x94\x8c\x06volume\x94K(\x8c\x06effect\x94'
     b'\x8c\x040F80\x94\x8c\x07effect2\x94\x8c\x00\x94\x8c\x07effect3\x94h\x0c\x8c\x07effect4\x94\x8c\x040A01\x94ub.',
     AMSNote(2, 'D-4', '0F80', '', 40, '', '0A01')),
]


@pytest.mark.parametrize('data,expected', OLD_PICKLES)
def test_cells_pickled_by_1_2_1_load(data: bytes, expected) -> None:
    note = pickle.loads(data)
    assert_true(type(note) is type(expected) and note._fields() == expected._fields(), f"{note!r}")


class _OldPickler(pickle.Pickler):
    """Pickles cells as nodmod 1.2.1 did, with a dict of attributes as their state."""

    def __init__(self, file, protocol: int, state: dict) -> None:
        super().__init__(file, protocol)
        self.protocol, self.state = protocol, state

    def reducer_override(self, obj):
        if isinstance(obj, Note):
            if self.protocol < 2:
                return copyreg._reconstructor, (type(obj), object, None), self.state
            return copyreg.__newobj__, (type(obj),), self.state
        return NotImplemented


@pytest.mark.parametrize('protocol', range(pickle.HIGHEST_PROTOCOL + 1))
def test_old_pickles_with_missing_or_extra_attributes(protocol: int) -> None:
    buffer = io.BytesIO()
    _OldPickler(buffer, protocol, {'instrument_idx': 4, 'period': 'C-5', 'vol_cmd': 'v', '_marker': 1}).dump(XMNote())
    note = pickle.loads(buffer.getvalue())
    assert_true(note._fields() == XMNote(4, 'C-5', '', 'v', -1)._fields(), "missing fields take their defaults")
    assert_true(not hasattr(note, '_marker'), "other attributes are dropped")


def test_views_have_slots_and_pickle() -> None:
    cell = CellView(0, 1, 2, 3, 4, 'C-5', 'A01', volume=7)
    effect = EffectView(0, 1, 2, 3, 'A01', 'A', 1, 0, 1, None, 'speed', 1)
    for view in (cell, effect, SongDifference('cell', (0, 1, 2), 'effect', 'A01', '')):
        assert_true(not hasattr(view, '__dict__'), "slots")
        for name in ('index', 'row', 'other'):   # a field of some views, of others, of none
            with pytest.raises(dataclasses.FrozenInstanceError, match=f"cannot assign to field '{name}'"):
                setattr(view, name, 5)
            with pytest.raises(dataclasses.FrozenInstanceError, match=f"cannot delete field '{name}'"):
                delattr(view, name)
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            assert_true(pickle.loads(pickle.dumps(view, protocol)) == view, f"pickle {protocol}")
        assert_true(copy.copy(view) == view and copy.deepcopy(view) == view and hash(copy.copy(view)) == hash(view),
                    "copies are equal")
    assert_true(dataclasses.replace(cell, row=9) == CellView(0, 1, 9, 3, 4, 'C-5', 'A01', volume=7), "replace")
    assert_true(str(SongDifference('cell', (0, 1, 2), 'effect', 'A01', '')).startswith('cell (pattern 0'), "str")
    # A CellView pickled by nodmod 1.2.1.
    old = (b'\x80\x02cnodmod.views\nCellView\nq\x00)\x81q\x01}q\x02(X\x0c\x00\x00\x00sequence_idxq\x03K\x00X\x0b'
           b'\x00\x00\x00pattern_idxq\x04K\x01X\x03\x00\x00\x00rowq\x05K\x02X\x07\x00\x00\x00channelq\x06K\x03X\x0e'
           b'\x00\x00\x00instrument_idxq\x07K\x04X\x06\x00\x00\x00periodq\x08X\x03\x00\x00\x00C-5q\tX\x06\x00\x00\x00'
           b'effectq\nX\x03\x00\x00\x00A01q\x0bX\x07\x00\x00\x00vol_cmdq\x0cNX\x07\x00\x00\x00vol_valq\rNX\x06\x00'
           b'\x00\x00volumeq\x0eK\x07X\x07\x00\x00\x00effect2q\x0fNX\x07\x00\x00\x00effect3q\x10NX\x07\x00\x00\x00'
           b'effect4q\x11Nub.')
    assert_true(pickle.loads(old) == cell, "a view pickled by 1.2.1 loads")


# Copies of patterns and songs ---------------------------------------------------------------------

def test_pattern_deepcopy_is_independent() -> None:
    a = S3MNote(1, 'C-5', 'A06')
    lazy = Pattern._from_cells(4, 3, S3MNote, {2: {1: a}, 0: {3: S3MNote(effect='C00')}})
    lazy._rows_of_cells()
    lazy._extra = {'kept': [1, 2]}
    clone = copy.deepcopy(lazy)
    assert_true(clone._stored_cells() is not None and '_row_index' not in vars(clone), "still stored")
    assert_true(clone._stored_cells()[2][1] is not a and clone._stored_cells()[2][1]._fields() == a._fields(), "copied")
    assert_true(clone._extra == lazy._extra and clone._extra['kept'] is not lazy._extra['kept'], "other attributes")
    assert_true(repr(clone) == repr(lazy), "same cells")
    clone.data[2][1].effect = 'A01'
    assert_true(a.effect == 'A06', "independent")
    built = copy.deepcopy(clone)
    assert_true(built.data is not clone.data and built.data[2][1] is not clone.data[2][1], "grid copied")
    assert_true(repr(built) == repr(clone), "same cells")


@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('build', [False, True])
def test_song_copy_isolation(name: str, build: bool) -> None:
    song = _load(name)
    if build:
        _built(song)
    clone = song.copy()
    assert_true(clone.diff(song) == [] and clone.to_bytes() == song.to_bytes(), "same song")
    assert_true(_stored(clone) == _stored(song), "copies keep patterns as stored")
    originals = {id(note) for pat in song.patterns for column in pat.data for note in column}
    assert_true(not any(id(note) in originals for pat in clone.patterns for column in pat.data for note in column),
                "no cell shared")
    clone.patterns[0].data[0][0].period = 'C-3'
    assert_true(song.patterns[0].data[0][0].period != 'C-3', "independent")


def test_shift_copy_row_and_channel_copy_cells() -> None:
    song = S3MSong()
    song.set_note(0, 0, 0, 1, 'C-5', 'A06')
    song.set_note(0, 1, 1, 2, 'D-5')
    song.add_pattern()
    song.copy_row(0, 0, 1, 5)
    song.copy_channel_data(0, 1, 1, 2)
    song.shift_pattern(0, 2)
    first, second = song.patterns[0], song.patterns[1]
    assert_true(second.data[0][5]._fields() == first.data[0][2]._fields() and second.data[0][5] is not first.data[0][2],
                "row copied")
    assert_true(second.data[2][1].period == 'D-5' and second.data[2][1] is not first.data[1][3], "channel copied")
    assert_true(first.data[0][0].is_empty() and first.data[0][2].effect == 'A06' and first.data[1][3].period == 'D-5',
                "shifted down")
    song.shift_pattern(0, -3)
    assert_true(first.data[1][0].period == 'D-5' and first.data[0][63].is_empty(), "shifted up")


# diff() -------------------------------------------------------------------------------------------

def _all_diffs(a, b) -> list:
    return [(d.section, d.index, d.field, d.a, d.b) for d in a.diff(b)]


@pytest.mark.parametrize('name', ['catch_22.xm', 'celestial_lullabye.s3m'])
def test_diff_keeps_patterns_stored(name: str) -> None:
    a, b = _load(name), _load(name)
    assert_true(a.diff(b) == [] and all(_stored(a)) and all(_stored(b)), "no grid built")
    # One cell changed in b: the same differences, whichever patterns are built.
    b.set_note(0, 1, 3, 2, 'C-4', 'A0B')
    expected = _all_diffs(_built(copy.deepcopy(a)), _built(copy.deepcopy(b)))
    assert_true(expected and _all_diffs(a, b) == expected, "stored against built")
    assert_true(all(_stored(a)) and sum(_stored(b)) == len(b.patterns) - 1, "only the edited pattern is built")
    assert_true(_all_diffs(b, a) == [(s, i, f, y, x) for s, i, f, x, y in expected], "built against stored")
    assert_true(_all_diffs(a, copy.deepcopy(b)) == expected, "a copy keeps its patterns as stored")


def test_diff_of_stored_cells_outside_the_pattern_and_empty_cells() -> None:
    a = Pattern._from_cells(4, 2, S3MNote, {0: {1: S3MNote(1, 'C-5')}, 5: {0: S3MNote(effect='A01')}})
    b = Pattern._from_cells(4, 2, S3MNote, {0: {1: S3MNote(1, 'C-5'), 2: S3MNote()}, 1: {9: S3MNote(2)}})
    song_a, song_b = S3MSong(), S3MSong()
    song_a.patterns, song_b.patterns = [a], [b]
    assert_true(song_a.diff(song_b) == [], "cells past the pattern and stored empty cells are no difference")
    b._stored_cells()[1][3] = S3MNote(volume=10)
    assert_true(_all_diffs(song_a, song_b) == [('cell', (0, 1, 3), 'volume', -1, 10)], "a stored difference")
    assert_true(_all_diffs(song_a, _built(copy.deepcopy(song_b))) == [('cell', (0, 1, 3), 'volume', -1, 10)], "same")


# scale_tempo, transpose and the note scans --------------------------------------------------------

def test_tempo_prefilter_keeps_every_tempo_command() -> None:
    """Every effect that decodes to a tempo or tempo slide starts with a character _tempo_command_starts gives."""
    digits = '0123456789ABCDEF'
    letters = sorted({c for codes in EFFECT_CODES.values() for template in codes.values() for c in template[:2]
                      if c.isalnum()} | set(digits) | set('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
    for fmt in EFFECT_CODES:
        starts = scaling._tempo_command_starts(fmt)
        if fmt in ('stp', 'ams'):
            effects = [f"{a}{b}{c}{d}" for a in digits for b in digits for c in digits for d in '0F']
        else:
            effects = [f"{cmd}{x}{y}" for cmd in letters for x in digits for y in digits]
        for effect in effects:
            for text in (effect, effect.lower()):
                try:
                    name = decode_effect(text, fmt).name
                except ValueError:
                    continue
                if name in scaling._TEMPO_NAMES:
                    assert text.strip()[:1].upper() in starts, (fmt, text, name)


@pytest.mark.parametrize('name', FIXTURES)
@pytest.mark.parametrize('factor', [1.1, 0.8])
def test_scale_tempo_builds_only_the_patterns_it_changes(name: str, factor: float) -> None:
    song, reference = _load(name), _built(_load(name))
    stored_before = _stored(song)
    assert_true(song.scale_tempo(factor) == reference.scale_tempo(factor), "same notes")
    with_tempo = {p for p, pat in enumerate(reference.patterns)
                  if any(song.is_tempo_effect(note.effect) for column in pat.data for note in column if note.effect)}
    assert_true([s and p not in with_tempo for p, s in enumerate(stored_before)] == _stored(song),
                "patterns without tempo commands stay stored")
    assert_true(song.diff(reference) == [] and song.get_song_duration() == reference.get_song_duration(), "same")
    assert_true(song.to_bytes() == reference.to_bytes(), "saved the same")


def test_refused_scale_tempo_restores_what_it_changed(monkeypatch) -> None:
    song = _load('celestial_lullabye.s3m')
    song.patterns[0].data  # noqa: B018 - one pattern built before, the others stored
    before, tempo = song.to_bytes(), song.initial_tempo

    def refuse() -> None:
        raise ValueError("refused")
    monkeypatch.setattr(song, '_check_tempo_scaled', refuse)
    with pytest.raises(ValueError, match="refused"):
        song.scale_tempo(1.3)
    assert_true(song.to_bytes() == before and song.initial_tempo == tempo, "unchanged")
    assert_true(song.diff(_load('celestial_lullabye.s3m')) == [], "same cells")


def test_refused_mod_scale_tempo_restores_the_first_row(monkeypatch) -> None:
    """MOD writes the starting tempo on the first row (``initial()``); a refused scale takes it back."""
    song = MODSong()
    song.add_pattern()
    song.set_effect(0, 0, 0, 'F03')   # a speed on row 0: the starting tempo goes next to it
    song.set_effect(1, 1, 4, 'F7D')
    original = song.copy()
    scaled = song.copy()
    scaled.scale_tempo(1.5)
    assert_true(scaled.get_note_raw(0, 0, 1).effect == 'FBC' and scaled.get_note_raw(1, 4, 1).effect == 'FBC',
                "a starting tempo and a scaled command")

    def refuse() -> None:
        raise ValueError("refused")
    monkeypatch.setattr(song, '_check_tempo_scaled', refuse)
    with pytest.raises(ValueError, match="refused"):
        song.scale_tempo(1.5)
    assert_true(song.diff(original) == [] and song.to_bytes() == original.to_bytes(), "unchanged")


@pytest.mark.parametrize('name', FIXTURES)
def test_transpose_and_note_scans_build_only_changed_patterns(name: str) -> None:
    song, reference = _load(name), _built(_load(name))
    stored_before = _stored(song)
    assert_true(song._note_numbers_used(255) == reference._note_numbers_used(255) and _stored(song) == stored_before,
                "used numbers read the stored cells")
    count = song.transpose(1, channels=[1], out_of_range='skip')
    assert_true(count == reference.transpose(1, channels=[1], out_of_range='skip') and count > 0, "same count")
    has_notes = [any(len(note.period) == 3 for note in pat.data[1]) for pat in reference.patterns]
    assert_true(_stored(song) == [s and not n for s, n in zip(stored_before, has_notes)], "only changed ones built")
    assert_true(song.diff(reference) == [] and song.to_bytes() == reference.to_bytes(), "same result")


def test_renumbering_builds_only_changed_patterns() -> None:
    song = S3MSong()
    song.set_sample_pcm(3, [0.5, -0.5] * 20)
    song.set_note(0, 0, 0, 3, 'C-5')
    song.add_pattern()
    song.set_effect(1, 0, 0, 'A06')
    data = song.to_bytes()
    song = nodmod.load_song_from_bytes(data)
    reference = _built(nodmod.load_song_from_bytes(data))
    assert_true(song.remove_unused_samples() == reference.remove_unused_samples(), "same mapping")
    assert_true(_stored(song) == [False, True], "the pattern without notes stays stored")
    assert_true(song.get_note_raw(0, 0, 0).instrument_idx == 1 and song.diff(reference) == [], "renumbered")


@pytest.mark.parametrize('name', FIXTURES)
def test_song_info_simulates_once(name: str, monkeypatch) -> None:
    song = _load(name)
    timestamps = song.timestamp()
    expected = timestamps[-1][-1][0]
    calls = []
    simulate = song._simulate
    monkeypatch.setattr(song, '_simulate', lambda *args: calls.append(1) or simulate(*args))
    assert_true(song.get_song_duration() == expected and len(calls) == 1, "duration: one pass")
    info = song.get_song_info()
    assert_true(len(calls) == 2 and info['duration_seconds'] == expected, "info: one pass")
    assert_true((info['speed'], info['bpm']) == timestamps[0][0][1:], "first row")
