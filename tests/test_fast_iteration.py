"""Cell and effect iteration, text dumps and decode_effect's cache (#202): the same results, read from
the cells a pattern stores when its grid is not built."""
from __future__ import annotations

import os

import pytest

from nodmod import AMSSong, EffectView, MDLSong, ULTSong, load_song, load_song_from_bytes
from nodmod.effects import EffectInfo, decode_effect
from .test_helpers import assert_true

MUSIC = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'music')
FIXTURES = ('catch_22.xm', 'celestial_lullabye.s3m', 'spice_it_up.mod')


def _several_columns(cls):
    """A song of a format with several effect columns, saved and loaded again (its patterns stored)."""
    song = cls()
    song.set_note(0, 0, 0, 1, 'C-4', song._canonical_effect('F06') if cls is not AMSSong else '0F06')
    song.set_effect(0, 1, 3, 'A0F' if cls is not AMSSong else '0A0F')
    song.set_effect(0, 1, 3, 'D0F' if cls is not AMSSong else '0A01', column='effect2')
    if cls is AMSSong:
        song.set_effect(0, 2, 5, '2D05', column='effect4')
    return load_song_from_bytes(song.to_bytes())


def _songs():
    for name in FIXTURES:
        yield name, lambda name=name: load_song(os.path.join(MUSIC, name))
    for cls in (AMSSong, MDLSong, ULTSong):
        yield cls.__name__, lambda cls=cls: _several_columns(cls)


SONGS = dict(_songs())


def _stored(song) -> list[bool]:
    return [pat._stored_cells() is not None for pat in song.patterns]


def _built(song):
    for pat in song.patterns:
        pat.data  # noqa: B018 - builds the grid
    return song


def _effects_from_cells(song, *, sequence_only: bool, include_empty: bool, decoded: bool) -> list[EffectView]:
    """iter_effects as nodmod 1.2.1 wrote it, from iter_cells."""
    views = []
    for cell in song.iter_cells(sequence_only=sequence_only):
        for column in song._EFFECT_COLUMNS:
            raw = getattr(cell, column) or ''
            if not include_empty and raw == '':
                continue
            info = None
            if decoded and raw:
                try:
                    info = decode_effect(raw, song._effect_format)
                except (TypeError, ValueError):
                    info = None
            fields = dict(command=None, arg=None, x=None, y=None, extended_cmd=None) if info is None else dict(
                command=info.command, arg=info.arg, x=info.x, y=info.y, extended_cmd=info.extended_cmd,
                name=info.name, value=info.value)
            views.append(EffectView(sequence_idx=cell.sequence_idx, pattern_idx=cell.pattern_idx, row=cell.row,
                                    channel=cell.channel, raw=raw, column=column, **fields))
    return views


@pytest.mark.parametrize('name', SONGS)
def test_iteration_keeps_patterns_stored_and_matches_the_grid(name: str) -> None:
    song, reference = SONGS[name](), _built(SONGS[name]())
    stored = _stored(song)
    assert_true(any(stored) or name.endswith('.mod'), "the song loads with stored patterns (MOD: built)")
    for sequence_only in (True, False):
        assert_true(list(song.iter_cells(sequence_only=sequence_only))
                    == list(reference.iter_cells(sequence_only=sequence_only)), "iter_cells")
        for include_empty in (False, True):
            for decoded in (False, True):
                kwargs = dict(sequence_only=sequence_only, include_empty=include_empty, decoded=decoded)
                effects = list(song.iter_effects(**kwargs))
                assert_true(effects == list(reference.iter_effects(**kwargs)), f"iter_effects {kwargs}")
                assert_true(effects == _effects_from_cells(song, **kwargs), f"iter_effects from cells {kwargs}")
    assert_true(song.to_ascii() == reference.to_ascii(), "to_ascii")
    assert_true(song.to_ascii(sequence_only=False, include_headers=True)
                == reference.to_ascii(sequence_only=False, include_headers=True), "to_ascii with headers")
    assert_true([repr(pat) for pat in song.patterns] == [repr(pat) for pat in reference.patterns], "repr")
    assert_true(_stored(song) == stored, "nothing built a grid")


def test_iter_effects_reads_several_columns() -> None:
    song = SONGS['AMSSong']()
    effects = [(view.row, view.channel, view.column, view.raw) for view in song.iter_effects()]
    assert_true(effects == [(0, 0, 'effect', '0F06'), (3, 1, 'effect', '0A0F'), (3, 1, 'effect2', '0A01'),
                            (5, 2, 'effect4', '2D05')], f"{effects}")


def test_pattern_repr_text() -> None:
    song = SONGS['spice_it_up.mod']()
    pat = song.patterns[0]
    lines = repr(pat).split('\n')
    assert_true(len(lines) == pat.n_rows + 1 and lines[-1] == '', "one line per row")
    data = pat.data
    assert_true(lines[1] == '| '.join(f"{data[channel][1]} " for channel in range(pat.n_channels)), "a row")


# decode_effect's cache -------------------------------------------------------------------------

def test_decode_effect_cache_shares_results() -> None:
    first = decode_effect('F06', 'mod')
    assert_true(decode_effect('F06', 'mod') is first, "decoded once")
    assert_true(isinstance(first, EffectInfo) and first.name == 'speed' and first.value == 6, "decoded")
    assert_true(decode_effect('f06', 'MOD') == first and decode_effect(' F06 ', 'mod') == first, "same meaning")
    assert_true(decode_effect.__name__ == 'decode_effect' and 'Decode an effect' in (decode_effect.__doc__ or ''),
                "the public function keeps its name and documentation")


@pytest.mark.parametrize('effect, fmt, error, match', [
    (None, 'mod', TypeError, 'Invalid effect type NoneType'),
    (['F06'], 'mod', TypeError, 'Invalid effect type list'),
    (b'F06', 'mod', TypeError, 'Invalid effect type bytes'),
    ('F06', ['mod'], TypeError, 'unhashable'),
    ('F06', None, ValueError, 'Unknown format None'),
    ('F06', 'wav', ValueError, "Unknown format 'wav'"),
    ('F0', 'mod', ValueError, 'expected 3 characters'),
    ('Z06', 'mod', ValueError, 'Invalid MOD effect command'),
    ('FGG', 'mod', ValueError, 'Invalid MOD effect argument'),
    ('4F06', 'ams', ValueError, 'the command byte goes from 00 to 3F'),
])
def test_decode_effect_errors_are_raised_every_time(effect, fmt, error, match) -> None:
    for _ in range(2):
        with pytest.raises(error, match=match):
            decode_effect(effect, fmt)


def test_decode_effect_takes_string_subclasses() -> None:
    class Text(str):
        def __hash__(self) -> int:
            raise TypeError("not hashable")

    assert_true(decode_effect(Text('F06'), Text('mod')) == decode_effect('F06', 'mod'), "decoded as text")
