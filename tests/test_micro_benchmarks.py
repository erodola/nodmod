"""Smoke test for benchmarks/micro.py (#189): a few cases run, write JSON, compare and profile."""
from __future__ import annotations

import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = ('fx.mod.load_song', 'fx.mod.iter_effects', 'syn.dbm.save_untouched', 'syn.dbm.set_vibrato_x2048',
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
    capsys.readouterr()

    assert micro.main(['--compare', str(out), str(out), '--markdown']) == 0
    text = capsys.readouterr().out
    assert '| `fx.mod.load_song` |' in text and '1.00x' in text and 'DIFFERS' not in text

    assert micro.main(['--profile', 'fx.mod.iter_effects', '--top', '5', *common]) == 0
    assert 'iter_effects' in capsys.readouterr().out

    assert micro.main(['--list', '--filter', 'syn.*.load_song', *common]) == 0
    listed = capsys.readouterr().out.split()
    assert {f'syn.{fmt}.load_song' for fmt in micro.SYN_FORMATS} <= set(listed)
