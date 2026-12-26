"""Synthetic checks of the local corpus runner. No external files or programs required."""
from __future__ import annotations

import csv
import gzip
import json
import sqlite3
from contextlib import closing

import pytest

from benchmarks import corpus_stress as runner
from nodmod import MODSong, XMSong, _formats
from .test_save_stability import _generated


@pytest.mark.parametrize('spec', _formats.FORMATS, ids=lambda spec: spec.name)
def test_generated_song_all_checks(tmp_path, spec):
    song = _generated(spec.load_class())
    path = tmp_path / ('example.' + spec.name)
    path.write_bytes(song.to_bytes())
    result = runner.check(path, runner.CHECKS)
    assert result.fmt == spec.name
    assert result.status == 'ok' and result.roundtrip, result.findings


def test_parallel_checks_and_resume(tmp_path, capsys):
    song = MODSong()
    song.set_sample_pcm(1, bytes(range(32)))
    song.set_note(0, 0, 0, 1, 'C-5')
    (tmp_path / 'a.MOD').write_bytes(song.to_bytes())
    sub = tmp_path / 'sub'
    sub.mkdir()
    (sub / 'b.xm.gz').write_bytes(gzip.compress(XMSong().to_bytes()))
    (sub / 'skip.txt').write_text('notes')
    ledger = str(tmp_path / 'run.db')
    args = [str(tmp_path), '--resume', ledger, '--workers', '2', '--recycle', '1', '--archives']
    assert runner.main(args) == 0
    with closing(sqlite3.connect(ledger)) as db:
        rows = db.execute('SELECT format,roundtrip,duration FROM results ORDER BY format').fetchall()
    assert [(fmt, passed) for fmt, passed, _ in rows] == [('mod', 1), ('xm', 1)]
    assert all(duration >= 0 for _, _, duration in rows)
    report = json.loads((tmp_path / 'run.db.json').read_text())
    assert report['buckets'] == []
    assert all(row['roundtrip_pass_rate'] == 1 and len(row['load_ms']) == 3 for row in report['formats'])
    assert '| mod | 1 |' in (tmp_path / 'run.db.md').read_text()
    assert runner.main(args) == 0
    assert '0 checked this run' in capsys.readouterr().out
    (tmp_path / 'a.MOD').write_bytes(XMSong().to_bytes())
    assert runner.main(args) == 0
    assert '1 checked this run' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        runner.main(args + ['--checks', 'load'])


def test_manifest_durations_buckets_and_retest(tmp_path):
    song = MODSong()
    paths = [tmp_path / f'{i}.mod' for i in range(3)]
    for path in paths:
        path.write_bytes(song.to_bytes())
    manifest = tmp_path / 'files.txt'
    manifest.write_text(''.join(f'{path}\n' for path in paths[:2]), encoding='utf-8')
    durations = tmp_path / 'durations.csv'
    with durations.open('w', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerows((path, i + 100) for i, path in enumerate(paths))
    args = ['--resume', str(tmp_path / 'run.db'), '--manifest', str(manifest), '--workers', '1',
            '--checks', 'duration', '--durations', str(durations)]
    assert runner.main(args) == 1
    report = json.loads((tmp_path / 'run.db.json').read_text())
    bucket, = report['buckets']
    assert bucket['kind'] == 'DurationMismatch' and bucket['n'] == 2
    row, = report['formats']
    assert row['duration_match_rate'] == 0 and row['roundtrip_pass_rate'] is None
    assert runner.main(args[:-2] + ['--retest-failures']) == 1  # Retain saved references.
    with durations.open('w', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerows((path, song.get_song_duration()) for path in paths)
    manifest.write_text(''.join(f'{path}\n' for path in paths), encoding='utf-8')
    assert runner.main(args + ['--retest-failures']) == 0
    report = json.loads((tmp_path / 'run.db.json').read_text())
    assert report['buckets'] == []
    assert report['formats'][0]['files'] == 2
    assert report['formats'][0]['duration_match_rate'] == 1


def test_interrupted_run_retains_unchecked_references(tmp_path, monkeypatch):
    song = MODSong()
    paths = [tmp_path / f'{i}.mod' for i in range(102)]
    data = song.to_bytes()
    for path in paths:
        path.write_bytes(data)
    manifest = tmp_path / 'files.txt'
    manifest.write_text(''.join(f'{path}\n' for path in paths), encoding='utf-8')
    duration = song.get_song_duration()
    refs = tmp_path / 'refs.csv'
    with refs.open('w', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerows((p, duration + (p == paths[-1])) for p in paths)
    args = ['--manifest', str(manifest), '--resume', str(tmp_path / 'run.db'), '--checks', 'duration']

    def interrupt(jobs, options):
        # One file past the checkpoint, with one still waiting for a worker.
        for _ in range(101):
            job = next(jobs)
            yield job, runner.check(job[0], options.checks, job[-1]), 0.01
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(runner, 'run', interrupt)
        assert runner.main(args + ['--durations', str(refs)]) == 130
    refs.unlink()
    assert runner.main(args) == 1
    report = json.loads((tmp_path / 'run.db.json').read_text())
    assert report['formats'][0]['comparisons'] == 102
    assert report['buckets'][0]['kind'] == 'DurationMismatch'


def test_timeout_and_replacement(tmp_path):
    for name in ('a.mod', 'b.mod'):
        (tmp_path / name).write_bytes(MODSong().to_bytes())
    args = [str(tmp_path), '--resume', str(tmp_path / 'run.db'), '--workers', '1']
    assert runner.main(args + ['--timeout', '0.000001']) == 1
    report = json.loads((tmp_path / 'run.db.json').read_text())
    bucket, = report['buckets']
    assert bucket['kind'] == 'Timeout' and bucket['n'] == 2
    assert runner.main(args + ['--retest-failures']) == 0


def _exit_without_result(conn, checks, tolerance):
    with conn:
        conn.recv()


def test_worker_exit_is_recorded(tmp_path, monkeypatch):
    (tmp_path / 'a.mod').write_bytes(MODSong().to_bytes())
    monkeypatch.setattr(runner, '_worker', _exit_without_result)
    assert runner.main([str(tmp_path), '--resume', str(tmp_path / 'run.db')]) == 1
    report = json.loads((tmp_path / 'run.db.json').read_text())
    assert report['buckets'][0]['kind'] == 'WorkerExit'


def test_only_input_errors_are_refusals(monkeypatch):
    def refuse(path):
        raise ValueError(f'Cannot load {path!r}')

    monkeypatch.setattr(runner, 'load_song', refuse)
    result = runner.check('demo.mod', {'load'})
    assert result.status == 'refused' and result.findings[0][3] == 'Cannot load <path>'
    monkeypatch.setattr(runner, 'load_song', lambda path: MODSong())
    monkeypatch.setattr(MODSong, 'to_bytes', refuse)
    result = runner.check('demo.mod', {'roundtrip'})
    assert result.status == 'failed' and result.findings[0][:2] == ('save', 'ValueError')


def test_diff_does_not_mask_instability(monkeypatch, tmp_path):
    path = tmp_path / 'song.mod'
    path.write_bytes(MODSong().to_bytes())
    changed = MODSong()
    changed.set_songname('changed')
    monkeypatch.setattr(runner, 'load_song_from_bytes', lambda *args, **kwargs: changed)
    result = runner.check(path, {'roundtrip'})
    assert not result.roundtrip
    assert [finding[:2] for finding in result.findings] == [('diff', 'Difference'), ('idempotency', 'ByteMismatch')]
