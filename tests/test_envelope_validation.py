"""Envelope validation of IT, IMF, DBM, MDL and AMS (#295 B2).

A table of calls to every envelope method of the five formats, over valid and invalid inputs. Each
call's outcome (accepted with the stored envelope, or the exception type) is compared with
``envelope_outcomes.json``, recorded before the checks moved into ``nodmod._envelope``: the shared
checks accept and refuse exactly what each format accepted and refused before, with the same
exception types. Only the messages changed; a few are checked below.

Recorded again for #329 (v1.3.1), changing only these outcomes: IT refuses string, float, bool and
None ticks and values and non-int sustain and loop pairs (ValueError), and takes ``EnvelopePoint``
points; MDL refuses a sustain or loop on an envelope without points (ValueError); IT, IMF, DBM and
AMS take equal consecutive ticks; IT keeps a new song's disabled envelope without points when
given those values.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from nodmod import AMSSong, DBMSong, IMFSong, ITSong, MDLSong
from nodmod.types import EnvelopePoint

_OUTCOMES = Path(__file__).with_name('envelope_outcomes.json')

_SETTERS = {
    'it': ('set_volume_envelope', 'set_panning_envelope', 'set_pitch_envelope'),
    'imf': ('set_volume_envelope', 'set_panning_envelope', 'set_filter_envelope'),
    'dbm': ('set_volume_envelope', 'set_panning_envelope'),
    'dbm3': ('set_volume_envelope', 'set_panning_envelope'),
    'mdl': ('set_volume_envelope', 'set_panning_envelope', 'set_pitch_envelope'),
    'ams': ('set_volume_envelope', 'set_panning_envelope', 'set_vibrato_envelope'),
    'ams1': ('set_volume_envelope',),
}
_KINDS = {
    'it': ('volume', 'panning', 'pitch'), 'imf': ('volume', 'panning', 'filter'),
    'dbm': ('volume', 'panning'), 'dbm3': ('volume', 'panning'), 'mdl': ('volume', 'panning', 'pitch'),
    'ams': ('volume', 'panning', 'vibrato'), 'ams1': ('volume',),
}
_MAX_POINTS = {'it': 25, 'imf': 16, 'dbm': 32, 'dbm3': 32, 'mdl': 15, 'ams': 63, 'ams1': 63}


def _song(fmt: str):
    if fmt == 'it':
        song = ITSong()
    elif fmt == 'imf':
        song = IMFSong()
    elif fmt in ('dbm', 'dbm3'):
        song = DBMSong()
        song.version = 0x300 if fmt == 'dbm3' else 0x200
    elif fmt == 'mdl':
        song = MDLSong()
    else:
        song = AMSSong()
    song.new_instrument()
    if fmt == 'ams1':
        song.version = 0x130
    return song


def _ramp(n: int, step: int = 1, value: int = 1) -> list[tuple[int, int]]:
    return [(i * step, value) for i in range(n)]


_POINTS: dict[str, object] = {
    'three': [(0, 10), (5, 20), (10, 0)],
    'two': [(0, 10), (4, 0)],
    'one': [(0, 10)],
    'empty': [],
    'tuple_of_lists': ([0, 10], [5, 20]),
    'generator': 'generator',
    'first_tick_3': [(3, 10), (5, 20)],
    'first_tick_511': [(511, 1), (512, 2)],
    'first_tick_512': [(512, 1), (513, 2)],
    'equal_ticks': [(0, 1), (5, 2), (5, 3)],
    'decreasing': [(0, 1), (5, 2), (4, 3)],
    'step_255': [(0, 1), (255, 2)],
    'step_256': [(0, 1), (256, 2)],
    'step_511': [(0, 1), (511, 2)],
    'step_512': [(0, 1), (512, 2)],
    'tick_ffff': [(0, 1), (0xFFFF, 2)],
    'tick_10000': [(0, 1), (0x10000, 2)],
    'negative_tick': [(-1, 1), (2, 1)],
    'float_tick': [(0.0, 1), (2.5, 3)],
    'float_value': [(0, 1.0), (2, 3)],
    'str_tick': [('0', 1), ('2', 3)],
    'str_value': [(0, '1'), (2, 3)],
    'bad_str': [(0, 1), ('x', 3)],
    'bool_tick': [(False, 1), (True, 2)],
    'bool_value': [(0, True), (2, 3)],
    'none_tick': [(None, 1), (2, 3)],
    'point_int': [(0, 1), 5],
    'bad_value_then_point_int': [(0, 999), 5],
    'point_triple': [(0, 1, 2)],
    'point_single': [(0,)],
    'envelope_points': 'envelope_points',
    'not_iterable': 5,
    'none': None,
}
for _v in (-129, -128, -33, -32, -1, 0, 63, 64, 65, 127, 128, 129, 255, 256):
    _POINTS[f'value_{_v}'] = [(0, _v), (2, 0)]
for _n in (12, 15, 16, 17, 25, 26, 32, 33, 63, 64):
    _POINTS[f'count_{_n}'] = _ramp(_n)
_POINTS['count_17_bad_value'] = [(0, 999)] + _ramp(17)[1:]

_INDICES: dict[str, object] = {
    'none': None, '0': 0, '1': 1, '2': 2, '3': 3, '-1': -1, 'true': True, 'false': False,
    'pair_0_1': (0, 1), 'pair_1_0': (1, 0), 'pair_0_0': (0, 0), 'pair_2_2': (2, 2), 'pair_0_3': (0, 3),
    'pair_-1_1': (-1, 1), 'list_1_2': [1, 2], 'float': 1.0, 'float_pair': (0.0, 1.0), 'str': 'a',
    'str2': 'ab', 'triple': (0, 1, 2), 'bool_pair': (True, True), 'str_pair': ('a', 'b'),
    'none_pair': (None, None), 'mixed_pair': (1, 'b'),
}


def _points(name: str):
    spec = _POINTS[name]
    if spec == 'generator':
        return ((t, v) for t, v in [(0, 10), (5, 20)])
    if spec == 'envelope_points':
        return [EnvelopePoint(0, 10), EnvelopePoint(5, 20)]
    return spec


def _cases() -> list[tuple[str, str, int, str, dict]]:
    """(case id, format, instrument, method, keyword names) for every call of the table."""
    cases = []
    for fmt, setters in _SETTERS.items():
        for method in setters:
            for pname in _POINTS:
                for enabled in (True, False):
                    cases.append((fmt, 1, method, {'points': pname, 'enabled': enabled}))
            for base in ('three', 'one', 'empty'):
                for key in ('sustain', 'loop') + (('sustain2',) if fmt.startswith('dbm') else ()):
                    for iname in _INDICES:
                        for enabled in (True, False):
                            cases.append((fmt, 1, method, {'points': base, key: iname, 'enabled': enabled}))
            for pname in ('three', 'decreasing', 'point_int', 'value_999'):
                for inst in (0, 2):
                    cases.append((fmt, inst, method, {'points': pname if pname in _POINTS else 'value_256'}))
            cases.append((fmt, 1, method, {'points': 'three', 'sustain': 'pair_0_1', 'loop': 'pair_1_0'}))
            cases.append((fmt, 1, method, {'points': 'point_int', 'loop': 'str'}))
            cases.append((fmt, 1, method, {'points': 'three', 'sustain': 'str', 'loop': '3'}))
            if fmt.startswith('ams'):
                for curves in ('none', 'zeros', 'mixed', 'three_bad', 'short', 'int', 'bools', 'str'):
                    cases.append((fmt, 1, method, {'points': 'three', 'curves': curves}))
                    cases.append((fmt, 1, method, {'points': 'three', 'curves': curves, 'sustain': 'str'}))
                    cases.append((fmt, 1, method, {'points': 'three', 'curves': curves, 'loop': 'str'}))
                cases.append((fmt, 1, method, {'points': 'three', 'break_loop': True}))
            if fmt == 'mdl':
                for number in (None, 0, 63, 64, -1, True):
                    cases.append((fmt, 1, method, {'points': 'three', 'number': number}))
                    cases.append((fmt, 1, method, {'points': 'value_256', 'number': number}))
                for sample_idx in (1, 0):
                    cases.append((fmt, 1, method, {'points': 'three', 'sample_idx': sample_idx}))
                    cases.append((fmt, 1, method, {'points': 'value_256', 'sample_idx': sample_idx}))
            if fmt == 'it':
                cases.append((fmt, 1, method, {'points': 'three', 'carry': True}))
                if method == 'set_pitch_envelope':
                    cases.append((fmt, 1, method, {'points': 'three', 'filter': True}))
        for kind in _KINDS[fmt] + ('pitch', 'vibrato', 'filter', 'x', None, 5, ['volume'], 'Volume'):
            for inst in (1, 0, 2):
                cases.append((fmt, inst, 'clear_envelope', {'kind': kind}))
                if fmt == 'mdl':
                    cases.append((fmt, inst, 'clear_envelope', {'kind': kind, 'sample_idx': 1}))
                    cases.append((fmt, inst, 'get_envelope', {'kind': kind, 'sample_idx': 1}))
    return [(f"{fmt}-{inst}-{method}-{json.dumps(kw, sort_keys=True)}", fmt, inst, method, kw)
            for fmt, inst, method, kw in cases]


_CURVES = {'none': None, 'zeros': [0, 0, 0], 'mixed': [0, 1, 2], 'three_bad': [3, 0, 0], 'short': [0, 0],
           'int': 5, 'bools': [True, 0, 0], 'str': 'abc'}


def _state(song, fmt: str) -> str:
    inst = song.get_instrument(1)
    parts = []
    for kind in _KINDS[fmt]:
        if fmt == 'mdl':
            parts.append(repr(sorted((n, vars(e)) for n, e in song._envelope_table(kind).items())))
            parts.append(repr([(getattr(s, f"{kind}_envelope"), getattr(s, f"{kind}_envelope_enabled"))
                               for s in inst.samples]))
        else:
            env = getattr(inst, f"{kind}_envelope")
            parts.append(repr(None if env is None else sorted(vars(env).items())))
    return '|'.join(parts)


def run_case(fmt: str, inst: int, method: str, kw: dict) -> tuple[str, str]:
    """Run one call: ``('ok', digest of the stored envelopes)`` or ``(exception type, message)``."""
    song = _song(fmt)
    args: dict = {}
    for key, value in kw.items():
        if key == 'points':
            args[key] = _points(value)
        elif key in ('sustain', 'loop', 'sustain2'):
            args[key] = _INDICES[value]
        elif key == 'curves':
            args[key] = _CURVES[value]
        else:
            args[key] = value
    try:
        if method == 'clear_envelope':
            kind = args.pop('kind')
            song.clear_envelope(inst, kind, **args)
        elif method == 'get_envelope':
            song.get_envelope(inst, args['sample_idx'], args['kind'])
        else:
            points = args.pop('points')
            getattr(song, method)(inst, points, **args)
    except Exception as exc:  # noqa: BLE001 - the type is the outcome
        return type(exc).__name__, str(exc)
    return 'ok', hashlib.sha1(_state(song, fmt).encode()).hexdigest()[:16]


CASES = _cases()


def outcome_code(kind: str, detail: str) -> str:
    """``ok:<digest>`` for an accepted call, else the exception type's short name."""
    return f"ok:{detail[:8]}" if kind == 'ok' else _SHORT.get(kind, kind)


_SHORT = {'ValueError': 'V', 'TypeError': 'T', 'IndexError': 'I'}


def cases_digest() -> str:
    return hashlib.sha1('\n'.join(case[0] for case in CASES).encode()).hexdigest()


@pytest.fixture(scope='module')
def outcomes() -> dict[str, str]:
    recorded = json.loads(_OUTCOMES.read_text())
    assert recorded['cases'] == cases_digest(), "the case table changed: record the outcomes again"
    return dict(zip((case[0] for case in CASES), recorded['outcomes']))


@pytest.mark.parametrize('fmt', list(_SETTERS))
def test_outcomes_match_the_recorded_ones(fmt: str, outcomes) -> None:
    """Same accept/refuse outcome, same exception type and, when accepted, the same stored envelopes."""
    differences = []
    for case_id, case_fmt, inst, method, kw in CASES:
        if case_fmt != fmt:
            continue
        kind, detail = run_case(case_fmt, inst, method, kw)
        if outcome_code(kind, detail) != outcomes[case_id]:
            differences.append((case_id, outcomes[case_id], kind, detail))
    assert not differences, differences[:5]


@pytest.mark.parametrize(('fmt', 'points', 'message'), [
    ('it', [(0, 1), (5, 2), (4, 3)], "Envelope ticks must not decrease from one point to the next (point 2: 4 after 5)."),
    ('imf', [(0, 1), (5, 2), (4, 3)], "Envelope ticks must not decrease from one point to the next (point 2: 4 after 5)."),
    ('dbm', [(0, 1), (5, 2), (4, 3)], "Envelope ticks must not decrease from one point to the next (point 2: 4 after 5)."),
    ('mdl', [(0, 1), (5, 2), (5, 3)], "Envelope ticks must increase from one point to the next (point 2: 5 after 5)."),
    ('ams', [(0, 1), (5, 2), (4, 3)], "Envelope ticks must not decrease from one point to the next (point 2: 4 after 5)."),
    ('it', [(3, 1)], "An IT envelope starts at tick 0 (got 3)."),
    ('mdl', [(3, 1)], "An MDL envelope starts at tick 0 (got 3)."),
    ('mdl', [(0, 1), (256, 2)], "Invalid envelope tick step 256 at point 1 (expected 1-255)."),
    ('ams', [(0, 1), (512, 2)], "Invalid envelope tick step 512 at point 1 (expected 1-511)."),
    ('ams', [(512, 1), (513, 2)], "Invalid first envelope tick 512 (expected 0-511)."),
    ('imf', [(0, 1), (0x10000, 2)], "Invalid envelope tick 65536 (expected 0-65535)."),
    ('it', _ramp(26), "An IT envelope has 1-25 points (got 26)."),
    ('imf', _ramp(17), "An IMF envelope has at most 16 points (got 17)."),
    ('dbm', [], "A DBM envelope has 1-32 points (got 0)."),
    ('imf', [(0, 1)], "An enabled IMF envelope needs at least 2 points (got 1)."),
    ('ams', [(0, 1)], "An enabled AMS envelope needs at least 2 points (got 1)."),
    ('mdl', [(0, 64)], "Invalid volume envelope value 64 (expected 0-63)."),
    ('ams', [(0, 'x'), (2, 1)], "Invalid volume envelope value 'x' (expected 0-127)."),
    ('mdl', [(0.5, 1)], "Invalid envelope tick 0.5 (expected an int)."),
])
def test_one_set_of_node_messages(fmt: str, points, message: str) -> None:
    song = _song(fmt)
    with pytest.raises(ValueError) as info:
        song.set_volume_envelope(1, points)
    assert str(info.value) == message


@pytest.mark.parametrize(('fmt', 'kw', 'message'), [
    ('it', {'sustain': 3}, "Invalid sustain point 3 (expected a point index 0-2)."),
    ('imf', {'sustain': 3}, "Invalid sustain point 3 (expected a point index 0-2)."),
    ('dbm', {'sustain2': 3}, "Invalid second sustain point 3 (expected a point index 0-2)."),
    ('mdl', {'sustain': -1}, "Invalid sustain point -1 (expected a point index 0-2)."),
    ('ams', {'sustain': True}, "Invalid sustain point True (expected a point index 0-2)."),
    ('it', {'loop': (2, 1)}, "Invalid loop (2, 1) (expected a (first, last) pair of point indices 0-2)."),
    ('imf', {'loop': (2, 1)}, "Invalid loop (2, 1) (expected a (first, last) pair of point indices 0-2)."),
    ('dbm', {'loop': (0, 3)}, "Invalid loop (0, 3) (expected a (first, last) pair of point indices 0-2)."),
    ('mdl', {'loop': (-1, 1)}, "Invalid loop (-1, 1) (expected a (first, last) pair of point indices 0-2)."),
    ('ams', {'loop': (0, 3)}, "Invalid loop (0, 3) (expected a (first, last) pair of point indices 0-2)."),
])
def test_one_set_of_index_messages(fmt: str, kw: dict, message: str) -> None:
    song = _song(fmt)
    with pytest.raises(ValueError) as info:
        song.set_volume_envelope(1, [(0, 10), (5, 20), (10, 0)], **kw)
    assert str(info.value) == message


def test_it_takes_a_sustain_range_and_a_bool_is_a_type_error() -> None:
    song = _song('it')
    song.set_volume_envelope(1, [(0, 10), (5, 20), (10, 0)], sustain=(0, 2), loop=1)
    env = song.get_instrument(1).volume_envelope
    assert (env.sustain_start, env.sustain_end, env.loop_start, env.loop_end) == (0, 2, 1, 1)
    with pytest.raises(TypeError, match=r"sustain takes a point index or a \(first, last\) pair"):
        song.set_volume_envelope(1, [(0, 10)], sustain=True)


def test_an_envelope_without_points_has_no_sustain_or_loop() -> None:
    for fmt in ('imf', 'ams'):
        song = _song(fmt)
        with pytest.raises(ValueError, match="An envelope without points has no sustain or loop point."):
            song.set_volume_envelope(1, [], enabled=False, loop=(0, 0))
