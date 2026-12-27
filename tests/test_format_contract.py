"""Cross-format contract. Every registered codec participates automatically."""
from __future__ import annotations

import copy
import json
import pickle
from array import array

import pytest

import nodmod as n
from nodmod import _formats, effects, playback

formats = pytest.mark.parametrize('spec', _formats.FORMATS, ids=lambda spec: spec.name)


@pytest.mark.parametrize('cls', [n.DSMSong, n.AMFSong, n.PSMSong, n.GDMSong])
def test_adding_a_sample_does_not_decode_occupied_slots(cls):
    song = cls()
    song.set_sample_pcm(1, bytes(512))
    restored = n.load_song_from_bytes(song.to_bytes())
    sample = restored.get_sample(1)
    pending = sample.__dict__['_pending']
    assert restored.load_sample_from_raw(bytes(512), 1) == 2
    assert sample.__dict__['_pending'] is pending


def populated(spec):
    song = spec.load_class()()
    fmt = spec.name
    data = array('b', [0, 40, -40, 0] * 16)
    if fmt in ('xm', 'imf', 'mdl', 'ams'):
        song.load_sample_from_raw(song.new_instrument('Test'), data.tobytes(), 1)
    elif fmt in ('it', 'mptm', 'gt2'):
        song.new_instrument('Test', sample_idx=song.load_sample_from_raw(data.tobytes(), 1))
    elif fmt == 'dbm':
        song.load_sample_from_raw(data.tobytes(), 1)
    else:
        song.set_sample_pcm(1, data)
    note = 'C-2' if fmt in ('stm', 'stx') else (
        'C-4' if fmt in ('s3m', 'far', 'ptm', 'ult', 'mdl', 'ams', 'dsm', 'amf', 'psm', 'gdm',
                         'dtm', 'gtk', 'gt2') else 'C-5')
    song.set_note(0, 0, 0, 1, note)
    return song


@formats
def test_effect_and_timing_registry(spec):
    song = spec.load_class()()
    key = song._effect_format
    for table in (effects._EFFECT_COMMANDS, effects._EXTENDED_COMMANDS, effects._NAME_PATTERNS, n.EFFECT_CODES):
        assert key in table
    assert isinstance(song._timing_rules(), playback.TimingRules)
    descriptions = song.get_effect_descriptions()
    assert descriptions.keys() == n.EFFECT_CODES[key].keys()
    assert descriptions and all(v.strip() for v in descriptions.values())
    for name, words in {'panning': ('left', 'right'), 'panning_slide': ('positive', 'negative'),
                        'volume_slide': ('up', 'down'), 'speed': ('ticks', 'row'), 'tempo': ('BPM',)}.items():
        if name in descriptions:
            assert all(word in descriptions[name] for word in words)
    song.set_effect(0, channel=0, row=1, effect=song._EFFECT_EXAMPLE)
    effect = next(song.iter_effects())
    info = n.decode_effect(effect.raw, spec.name)
    assert n.decode_effect(info, spec.name) == n.decode_effect(effect, spec.name) == info
    assert n.is_speed_effect(effect, spec.name) == n.is_speed_effect(effect.raw, spec.name)
    assert n.is_tempo_effect(info, spec.name) == n.is_tempo_effect(effect.raw, spec.name)


@formats
def test_isolated_patterns_copies_and_reload(spec):
    song = spec.load_class()()
    assert song.pattern_seq == [0] and len(song.patterns) == 1
    assert song.is_pattern_empty(0)
    assert song.add_pattern() == 1
    song.set_note(0, 1, 3, 1, 'C-5')
    song.set_note(0, 0, 3, 1, 'D-5')
    assert song.get_note_raw(0, row=3, channel=1).period == 'C-5'
    assert song.is_pattern_empty(1)
    song.set_effect(1, channel=1, row=1, effect=song._EFFECT_EXAMPLE)
    if spec.name in ('okt', 'sfx', 'stp'):
        with pytest.raises(ValueError, match='title'):
            song.set_songname('Contract')
    else:
        song.set_songname('Contract')
    data = song.to_bytes()
    restored = n.load_song_from_bytes(data)
    assert restored.songname == song.songname
    assert restored.to_bytes() == data
    assert restored.pattern_seq == [0, 1]
    assert restored.get_note_raw(0, row=3, channel=0).period == 'D-5'
    assert restored.get_note_raw(0, row=3, channel=1).period == 'C-5'
    assert restored.get_note_raw(1, row=1, channel=1).effect == song._EFFECT_EXAMPLE
    for duplicate in (song.copy(), copy.copy(song), copy.deepcopy(song), pickle.loads(pickle.dumps(song))):
        duplicate.clear_note(0, channel=0, row=3)
        duplicate.pattern_seq.pop()
        assert song.pattern_seq == [0, 1]
        assert song.to_bytes() == data
    assert restored.get_loop_info().total_seconds == restored.get_duration()


@formats
def test_sample_pitch_and_exports(spec):
    song = populated(spec)
    saved = song.to_bytes()
    again = n.load_song_from_bytes(saved)
    assert again.to_bytes() == saved
    assert next(again.iter_note_events()).midi_note == 60
    assert list(again._all_samples()[0].waveform) == list(song._all_samples()[0].waveform)
    lazy = n.load_song_from_bytes(saved)
    pending = [s.__dict__.get('_pending') for s in lazy._all_samples()]
    grids = [p._stored_cells() for p in lazy.patterns]
    snapshot = lazy.to_dict()
    assert json.loads(lazy.to_json()) == snapshot
    assert snapshot['patterns'][0]['cells'][0]['instrument_idx'] == 1
    assert snapshot['duration_seconds'] == lazy.get_duration()
    assert all(p._stored_cells() is old for p, old in zip(lazy.patterns, grids))
    assert all(s.__dict__.get('_pending') is old for s, old in zip(lazy._all_samples(), pending))
    assert lazy.to_midi().startswith(b'MThd')
    assert json.loads(lazy.to_json(include_waveforms=True))['samples'][0]['pcm_base64'][0]
    edited = copy.copy(again)
    if hasattr(edited, 'instruments'):
        edited.instruments[0].name = 'Changed'
    edited._all_samples()[0].waveform[0] = -9
    edited.transpose(-1, out_of_range='clamp')
    changed = edited.to_bytes()
    assert again.to_bytes() == saved
    restored = n.load_song_from_bytes(changed)
    assert restored.to_bytes() == changed
    assert next(restored.iter_note_events()).midi_note == 59
    assert restored._all_samples()[0].waveform[0] == -9
    if hasattr(restored, 'instruments'):
        assert restored.instruments[0].name == 'Changed'
    for shift, bound in zip((-12, 12), song._note_index_bounds()):
        name = ('C-', 'C#', 'D-', 'D#', 'E-', 'F-', 'F#', 'G-', 'G#', 'A-', 'A#', 'B-')[bound % 12]
        song.set_note(0, 0, 0, 1, name + str(bound // 12))
        song.transpose(shift, out_of_range='clamp')
        n.load_song_from_bytes(song.to_bytes())
