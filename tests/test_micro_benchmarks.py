"""Smoke test for benchmarks/micro.py (#189): a few cases run, write JSON, compare and profile."""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = ('fx.mod.load_song', 'fx.mod.iter_effects', 'syn.dbm.save_untouched', 'syn.dbm.set_vibrato_x2048',
         'fx.mod.iter_note_events', 'fx.mod.to_dict', 'fx.mod.to_json', 'fx.mod.to_midi',
         'codec.ams.8bit_64k.load_decode', 'mem.fx_mod.lazy', 'codec.mdl.packed.load_song')


def _micro():
    spec = importlib.util.spec_from_file_location('nodmod_micro', os.path.join(ROOT, 'benchmarks', 'micro.py'))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_micro_runs_compares_and_profiles(tmp_path, capsys) -> None:
    micro = _micro()
    out = tmp_path / 'run.json'
    common = ['--tmpdir', str(tmp_path), '--corpus', str(tmp_path)]   # no packed-sample files there
    assert micro.main(['--quick', '--repeats', '1', '--min-time', '0', '--filter', ','.join(CASES),
                       '--json', str(out), *common]) == 0
    report = json.loads(out.read_text())
    assert set(report['cases']) == set(CASES)
    assert report['meta']['nodmod_path'] and report['meta']['cpu_count'] and report['meta']['python']
    for name, case in report['cases'].items():
        if name.startswith('codec.mdl.packed'):
            assert case['status'] == 'skipped'
            continue
        assert case['status'] == 'ok' and case['deterministic'], (name, case)
    assert report['cases']['mem.fx_mod.lazy']['bytes_per_cell'] > 0
    assert report['cases']['fx.mod.iter_effects']['check'].startswith('1431 items')
    for op in ('iter_note_events', 'to_dict', 'to_json', 'to_midi'):
        lazy = report['cases']['fx.mod.' + op]['lazy']
        remaining, total = lazy.split('/')
        assert remaining == total
    capsys.readouterr()

    assert micro.main(['--compare', str(out), str(out), '--markdown']) == 0
    text = capsys.readouterr().out
    assert '| `fx.mod.load_song` |' in text and '1.00x' in text and 'DIFFERS' not in text

    assert micro.main(['--profile', 'fx.mod.iter_effects', '--top', '5', *common]) == 0
    assert 'iter_effects' in capsys.readouterr().out

    assert micro.main(['--list', '--filter', 'syn.*.load_song', *common]) == 0
    listed = capsys.readouterr().out.split()
    assert {f'syn.{fmt}.load_song' for fmt in micro.SYN_FORMATS} <= set(listed)


def _run(cases: dict) -> dict:
    meta = {'nodmod_version': '0', 'nodmod_path': '.', 'python': '3', 'platform': 'p', 'cpu_count': 1,
            'mode': 'quick', 'warmup': 1, 'repeats': 1}
    return {'meta': meta, 'cases': cases}


def test_workflow_benchmarks_check_state_and_fidelity(tmp_path):
    micro = _micro()
    out = tmp_path / 'workflows.json'
    names = ['cold.import', 'cold.mod.first_load', 'fx.mod.inspect_copy', 'fx.mod.edit_roundtrip',
             'codec.it.8bit_64k.preserve_after_read', 'codec.mptm.8bit_64k.preserve_after_read']
    assert micro.main(['--quick', '--filter', ','.join(names), '--peak', '--json', str(out)]) == 0
    results = json.loads(out.read_text())['cases']
    assert set(results) == set(names)
    for name, result in results.items():
        assert result['status'] == 'ok' and result['deterministic']
        assert len(result['samples_ns']) == 2
        assert result['median_ns'] <= result['p95_ns'] <= result['p99_ns'] <= result['max_ns']
        assert ('peak_bytes' in result) == (not name.startswith('cold.'))
    left, total = results['fx.mod.inspect_copy']['lazy'].split('/')
    assert left == total
    for name in names[3:]:
        assert results[name]['semantic_match'] and results[name]['byte_stable']


def _summary_rows(text: str) -> list[list[str]]:
    return [line.split()[:4] for line in text.splitlines() if line.startswith('all ')]


def test_compare_filters_and_sums_up_time_and_memory_apart(tmp_path, capsys) -> None:
    """#257: ``--filter`` also narrows the cases found in one run only, and time and memory ratios are
    summed up in rows of their own."""
    micro = _micro()
    timed = {'status': 'ok', 'kind': 'time', 'median_ns': 2_000_000, 'check': 'c'}
    memory = {'status': 'ok', 'kind': 'memory', 'retained_bytes': 1000, 'check': 'c'}
    old, new = tmp_path / 'old.json', tmp_path / 'new.json'
    old.write_text(json.dumps(_run({'fx.mod.a': timed, 'mem.mod.a': {**memory, 'retained_bytes': 4000},
                                    'fx.mod.gone': timed, 'syn.xm.gone': timed})))
    new.write_text(json.dumps(_run({'fx.mod.a': {**timed, 'median_ns': 1_000_000}, 'mem.mod.a': memory,
                                    'fx.mod.added': timed, 'syn.xm.added': timed})))
    assert micro.main(['--compare', str(old), str(new)]) == 0
    text = capsys.readouterr().out
    assert _summary_rows(text) == [['all', 'time', '1', '2.00x'], ['all', 'memory', '1', '4.00x']]
    assert 'in one run only: fx.mod.added, fx.mod.gone, syn.xm.added, syn.xm.gone\n' in text
    assert micro.main(['--compare', str(old), str(new), '--filter', 'fx.']) == 0
    text = capsys.readouterr().out
    assert 'in one run only: fx.mod.added, fx.mod.gone\n' in text and 'mem.mod.a' not in text
    assert _summary_rows(text) == [['all', 'time', '1', '2.00x']]


def test_a_missing_corpus_is_named_where_packed_cases_are_skipped(tmp_path) -> None:
    micro = _micro()
    missing = tmp_path / 'no-corpus'
    out = tmp_path / 'run.json'
    assert micro.main(['--quick', '--filter', 'codec.mdl.packed.load_song', '--tmpdir', str(tmp_path),
                       '--corpus', str(missing), '--json', str(out)]) == 0
    case = json.loads(out.read_text())['cases']['codec.mdl.packed.load_song']
    assert case['status'] == 'skipped' and case['reason'].endswith(f"under --corpus {missing} (no such folder)")


def _scan():
    spec = importlib.util.spec_from_file_location('nodmod_scan', os.path.join(ROOT, 'benchmarks', 'scan.py'))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scan_refuses_repeat_below_one_and_takes_zero_times(tmp_path, capsys, monkeypatch) -> None:
    """#257: ``--repeat 0`` is refused when parsing (every file was reported refused), and a format
    scanned in no measurable time prints no files-per-minute rate instead of dividing by zero."""
    scan = _scan()
    (tmp_path / 'a.mod').write_bytes(b'')
    for bad in ('0', '-2'):
        with pytest.raises(SystemExit) as exit_:
            scan.main([str(tmp_path), '--repeat', bad])
        assert exit_.value.code == 2 and 'must be at least 1' in capsys.readouterr().err
    monkeypatch.setattr(scan, 'scan', lambda path: (0.0, 0.0, 0.0))
    assert scan.main([str(tmp_path), '--repeat', '2']) == 0
    line = capsys.readouterr().out.splitlines()[-1].split()
    assert line[:2] == ['mod', '1'] and line[-1] == '-'


def test_scan_takes_its_formats_and_extensions_from_the_registry(tmp_path) -> None:
    """#331: scan.py's format and extension tables are nodmod's registry."""
    from nodmod import _formats
    scan = _scan()
    assert scan.FORMATS == tuple(spec.name for spec in _formats.FORMATS)
    assert set(scan.EXTENSIONS) == _formats.EXTENSIONS
    for name in ('a.stk', 'b.M15', 'c.mod', 'd.mmdc', 'e.okta', 'f.txt'):
        (tmp_path / name).write_bytes(b'')
    found = scan.find_modules([str(tmp_path)])
    assert {fmt: [os.path.basename(p) for p in paths] for fmt, paths in found.items()} == {
        'mod': ['a.stk', 'b.M15', 'c.mod'], 'med': ['d.mmdc'], 'okt': ['e.okta']}
