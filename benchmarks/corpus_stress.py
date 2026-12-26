"""Check local modules in isolated workers, checkpointing the results in SQLite.

    python benchmarks/corpus_stress.py ~/modules --workers 8 --resume run.db --archives
    python benchmarks/corpus_stress.py ~/modules --resume run.db --archives --retest-failures
    python benchmarks/corpus_stress.py --manifest files.txt --resume quick.db --checks load,duration

The manifest lists one file per line. Optional reference durations are CSV rows
of path,seconds (no header). Relative paths use the working directory. A CSV
updates the listed paths before any work starts. References for other paths
and for files not yet checked survive an interruption and a resume without CSV.
Use one ledger per corpus and set of checks. Reports (run.db.json, run.db.md)
cover the entire ledger, including earlier runs. Unchanged paths are skipped
unless retesting failures. Exit 1 means failures remain in the ledger. Documented
input refusals are counted separately. No module is written to disk. The
ledger checkpoints every 100 files. Interrupted batches can be replayed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import re
import signal
import sqlite3
import sys
import traceback
import warnings
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic

from nodmod import _formats, detect_format, load_song, load_song_from_bytes, probe_file

try:
    import resource
except ImportError:  # Windows
    resource = None

CHECKS = ('load', 'probe', 'inspect', 'copy', 'duration', 'roundtrip')
EXTENSIONS = {ext: spec.name for spec in _formats.FORMATS for ext in spec.extensions}
ARCHIVES = {'.zip', '.gz', '.bz2', '.xz', '.mdz', '.xmz', '.s3z', '.itz'}


@dataclass
class Result:
    fmt: str
    status: str = 'ok'
    load_ms: float | None = None
    save_ms: float | None = None
    duration: float | None = None
    roundtrip: bool | None = None
    matched: bool | None = None
    rss_mib: float | None = None
    findings: list[tuple] = field(default_factory=list)

    def record(self, stage, kind, message, frame='', *, refused=False):
        self.status = 'refused' if refused else 'failed'
        message = ' '.join(message.split())[:400]
        template = re.sub(r'0x[0-9a-fA-F]+|\d+(?:\.\d+)?', '#', message)
        self.findings.append((stage, kind, frame, template, message))

    def compare(self, stage, other, original):
        differences = other.diff(original, max_differences=1)
        if differences:
            diff = differences[0]
            self.record(stage, 'Difference', f'{diff.section} {diff.field} at {diff.index}')


def check(path, checks, reference=None, tolerance=0.0015):
    """Keep independent discrepancies, including byte instability after a semantic difference."""
    path = os.fspath(path)
    result = Result(EXTENSIONS.get(Path(path).suffix.lower(), 'unknown'))
    stage = 'detect'
    try:
        if 'probe' in checks:
            detected = detect_format(path)
            result.fmt = detected or result.fmt
            stage = 'probe'
            probe = probe_file(path)
        stage = 'load'
        start = monotonic()
        song = load_song(path)
        result.load_ms = (monotonic() - start) * 1000
        result.fmt = song.file_extension
        if 'probe' in checks and (detected != result.fmt or probe.detected_format != result.fmt or not probe.supported):
            result.record('probe', 'Disagreement', f'detected {detected}, probed {probe.detected_format}, '
                          f'supported {probe.supported}, loaded {result.fmt}')
        if 'inspect' in checks:
            stage = 'inspect'
            song.view()
            song.get_used_samples()
            deque(song.iter_rows(), maxlen=0)
            deque(song.iter_effects(), maxlen=0)
            stage = 'decode'
            for sample in song._all_samples():
                _ = sample.waveform
        if 'copy' in checks:
            stage = 'copy'
            result.compare(stage, song.copy(), song)
        if 'duration' in checks:
            stage = 'duration'
            result.duration = song.get_song_duration()
            if not math.isfinite(result.duration) or result.duration < 0:
                result.record(stage, 'InvalidDuration', str(result.duration))
            if reference is not None:
                result.matched = abs(result.duration - reference) <= tolerance
                if not result.matched:
                    result.record(stage, 'DurationMismatch', f'{result.duration:.6f} vs {reference:.6f} s')
        if 'roundtrip' in checks:
            result.roundtrip = False
            before = len(result.findings)
            stage = 'save'
            start = monotonic()
            data = song.to_bytes()
            result.save_ms = (monotonic() - start) * 1000
            stage = 'reload'
            other = load_song_from_bytes(data, filename='saved.' + result.fmt)
            stage = 'diff'
            result.compare(stage, other, song)
            stage = 'idempotency'
            if other.to_bytes() != data:
                result.record(stage, 'ByteMismatch', 'Resaving changed the bytes')
            if result.duration is not None:
                stage = 'reload_duration'
                duration = other.get_song_duration()
                if not math.isclose(result.duration, duration, abs_tol=1e-6, rel_tol=0):
                    result.record(stage, 'DurationMismatch', f'{result.duration:.6f} vs {duration:.6f} s')
            result.roundtrip = before == len(result.findings)
    except Exception as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        frame = next((f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in reversed(frames)
                      if Path(f.filename).parent.name == 'nodmod'), '')
        refused = stage in ('detect', 'probe', 'load') and isinstance(exc, (ValueError, NotImplementedError))
        message = str(exc).replace(repr(path), '<path>').replace(path, '<path>')
        result.record(stage, type(exc).__name__, message, frame, refused=refused)
    return result


def _worker(conn, checks, tolerance):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    warnings.simplefilter('ignore')
    with conn:
        while True:
            try:
                path, reference = conn.recv()
            except EOFError:
                return
            result = check(path, checks, reference, tolerance)
            if resource:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                result.rss_mib = rss / (1024 ** 2 if sys.platform == 'darwin' else 1024)
            conn.send(result)


def run(jobs, args):
    """One outstanding job per pipe. A dead worker loses only its own file."""
    ctx = mp.get_context('spawn')
    active = {}

    def dispatch(job, conn=None, proc=None, count=0):
        if conn is None:
            conn, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, args.checks, args.tolerance), daemon=True)
            proc.start()
            child.close()
        active[conn] = proc, count + 1, job, monotonic()
        conn.send((job[0], job[-1]))

    def retire(conn):
        proc, *_ = active.pop(conn)
        conn.close()
        if proc.is_alive():
            proc.kill()
        proc.join()
        proc.close()

    try:
        for _ in range(args.workers):
            job = next(jobs, None)
            if job is None:
                break
            dispatch(job)
        while active:
            deadline = min(start for _, _, _, start in active.values()) + args.timeout
            ready = wait(active, timeout=max(0, deadline - monotonic()))
            now = monotonic()
            for conn, (proc, count, job, start) in list(active.items()):
                if conn in ready:
                    try:
                        result = conn.recv()
                    except (EOFError, OSError):
                        result = Result(EXTENSIONS.get(Path(job[0]).suffix.lower(), 'unknown'))
                        result.record('worker', 'WorkerExit', f'Exit code {proc.exitcode}')
                        retire(conn)
                elif now - start >= args.timeout:
                    retire(conn)
                    result = Result(EXTENSIONS.get(Path(job[0]).suffix.lower(), 'unknown'))
                    result.record('worker', 'Timeout', f'Exceeded {args.timeout} s')
                else:
                    continue
                yield job, result, now - start
                following = next(jobs, None)
                if conn in active and (following is None or count >= args.recycle or
                                       (args.rss_mib and result.rss_mib >= args.rss_mib)):
                    retire(conn)
                if following is not None:
                    if conn in active:
                        dispatch(following, conn, proc, count)
                    else:
                        dispatch(following)
    finally:
        for conn in list(active):
            retire(conn)


def walk(folder, extensions):
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from walk(entry.path, extensions)
            elif os.path.splitext(entry.name)[1].lower() in extensions and entry.is_file():
                yield entry.path


def paths(args):
    extensions = _formats.EXTENSIONS | ARCHIVES if args.archives else _formats.EXTENSIONS
    for folder in args.folders:
        yield from walk(folder, extensions)
    if args.manifest:
        with open(args.manifest, encoding='utf-8') as stream:
            for line in stream:
                if line.rstrip('\r\n'):
                    yield line.rstrip('\r\n')


def prepare(db, args):
    db.executescript("""
        PRAGMA temp_store=FILE;
        CREATE TABLE IF NOT EXISTS results(
            path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, reference REAL,
            format TEXT, status TEXT, elapsed REAL, load_ms REAL, save_ms REAL,
            duration REAL, roundtrip INTEGER, matched INTEGER, rss_mib REAL);
        CREATE TABLE IF NOT EXISTS findings(
            path TEXT, stage TEXT, kind TEXT, frame TEXT, template TEXT, message TEXT);
        CREATE INDEX IF NOT EXISTS by_path ON findings(path);
        CREATE TABLE IF NOT EXISTS config(checks TEXT, tolerance REAL);
        CREATE TABLE IF NOT EXISTS durations(path TEXT PRIMARY KEY, seconds REAL NOT NULL);
    """)
    config = (','.join(sorted(args.checks)), args.tolerance)
    saved = db.execute('SELECT * FROM config').fetchone()
    if saved is None:
        if args.retest_failures:
            raise ValueError('Retesting requires a previous run')
        db.execute('INSERT INTO config VALUES (?,?)', config)
    elif saved != config:
        raise ValueError('Use a new ledger when changing checks or tolerance')
    if args.durations:
        with open(args.durations, encoding='utf-8', newline='') as stream:
            for path, seconds in csv.reader(stream):
                value = float(seconds)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid reference duration for {path}')
                db.execute('INSERT OR REPLACE INTO durations VALUES (?,?)', (os.path.abspath(path), value))
    db.commit()


def jobs(db, args):
    for name in paths(args):
        path = os.path.abspath(name)
        prev = db.execute('SELECT size,mtime_ns,reference,status FROM results WHERE path=?', (path,)).fetchone()
        if args.retest_failures and (not prev or prev[-1] != 'failed'):
            continue
        stat = os.stat(path)
        ref = db.execute('SELECT seconds FROM durations WHERE path=?', (path,)).fetchone()
        # Older ledgers stored the reference with completed results only.
        reference = ref[0] if ref else (prev[2] if prev else None)
        job = (path, stat.st_size, stat.st_mtime_ns, reference)
        if args.retest_failures or not prev or prev[:3] != job[1:]:
            yield job


def save(db, job, result, elapsed):
    db.execute('INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
               (*job, result.fmt, result.status, elapsed, result.load_ms, result.save_ms,
                result.duration, result.roundtrip, result.matched, result.rss_mib))
    db.execute('DELETE FROM findings WHERE path=?', job[:1])
    db.executemany('INSERT INTO findings VALUES (?,?,?,?,?,?)', ((job[0], *item) for item in result.findings))


def percentiles(db, fmt, column, n):
    """Median and nearest-rank p95/p99, letting SQLite sort on disk."""
    if not n:
        return [None] * 3
    indices = ((n - 1) // 2, n // 2, math.ceil(.95 * n) - 1, math.ceil(.99 * n) - 1)
    rows = db.execute(f'SELECT {column} FROM results WHERE format=? AND {column} IS NOT NULL ORDER BY {column}', (fmt,))
    values = {i: value for i, (value,) in enumerate(rows) if i in indices}
    a, b, p95, p99 = (values[i] for i in indices)
    return [round(x, 3) for x in ((a + b) / 2, p95, p99)]


def summary(db):
    for fmt, n, refused, failed, elapsed, loads, saves, peak, trips, passed, timed, matches in db.execute("""
        SELECT format, count(*), sum(status='refused'), sum(status='failed'), sum(elapsed),
               count(load_ms), count(save_ms), max(rss_mib), count(roundtrip), avg(roundtrip),
               count(matched), avg(matched) FROM results GROUP BY format ORDER BY format
    """):
        yield dict(format=fmt, files=n, refused=refused, failed=failed, refusal_rate=refused / n,
                   files_per_min=round(60 * n / elapsed, 2) if elapsed else None, peak_rss_mib=peak,
                   load_ms=percentiles(db, fmt, 'load_ms', loads), save_ms=percentiles(db, fmt, 'save_ms', saves),
                   roundtrips=trips, roundtrip_pass_rate=passed, comparisons=timed, duration_match_rate=matches)


def report(db, ledger):
    def times(values):
        return ' / '.join(str(v) for v in values) if values[0] is not None else '-'

    def rate(value):
        return f'{value:.2%}' if value is not None else '-'

    formats = list(summary(db))
    with open(ledger + '.json', 'w', encoding='utf-8') as out, open(ledger + '.md', 'w', encoding='utf-8') as md:
        out.write('{"formats": ')
        json.dump(formats, out, indent=2)
        out.write(', "buckets": [')
        md.write('# Corpus checks\n\nRates use worker time. Times are median / p95 / p99 in ms. '
                 'RSS is the worker high-water mark. Pass rates use only attempted checks.\n\n'
                 '| Format | Files | Refused | Failed | Files/min | Load | Save | Peak MiB | Roundtrip | Duration |\n'
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        for row in formats:
            peak = row['peak_rss_mib']
            md.write(f"| {row['format']} | {row['files']} | {rate(row['refusal_rate'])} | {row['failed']} | "
                     f"{row['files_per_min']} | {times(row['load_ms'])} | {times(row['save_ms'])} | "
                     f"{round(peak, 1) if peak else '-'} | {rate(row['roundtrip_pass_rate'])} | "
                     f"{rate(row['duration_match_rate'])} |\n")
        md.write('\n## Findings\n\n| Count | Status | Format | Stage | Type | Frame | Template | Example |\n'
                 '|---:|---|---|---|---|---|---|---|\n')
        buckets = db.execute("""
            SELECT count(*) AS n, status, format, stage, kind, frame, template, min(path) AS example
            FROM findings JOIN results USING(path) GROUP BY status,format,stage,kind,frame,template
            ORDER BY n DESC, example
        """)
        for i, bucket in enumerate(buckets):
            out.write(',\n' if i else '\n')
            json.dump(dict(zip((col[0] for col in buckets.description), bucket)), out)
            md.write('| ' + ' | '.join(str(v).replace('|', r'\|').replace('\n', ' ') for v in bucket) + ' |\n')
        out.write(']}\n')
    return sum(row['failed'] for row in formats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='*')
    parser.add_argument('--manifest')
    parser.add_argument('--resume', required=True, metavar='LEDGER', help='create or resume this SQLite ledger')
    parser.add_argument('--archives', action='store_true', help='include supported single-module containers in folders')
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--timeout', type=float, default=30, help='seconds per file, including worker startup')
    parser.add_argument('--recycle', type=int, default=250, help='maximum files per worker')
    parser.add_argument('--rss-mib', type=int, help='recycle workers after a file exceeds this peak RSS (Unix)')
    parser.add_argument('--checks', default=','.join(CHECKS),
                        help='comma-separated, load always runs: ' + ','.join(CHECKS))
    parser.add_argument('--retest-failures', action='store_true')
    parser.add_argument('--durations', metavar='CSV')
    parser.add_argument('--tolerance', type=float, default=.0015, help='absolute duration tolerance in seconds')
    args = parser.parse_args(argv)
    args.checks = set(args.checks.split(',')) | {'load'}
    if not args.folders and not args.manifest:
        parser.error('specify a directory or --manifest')
    if args.checks.difference(CHECKS) or (args.durations and 'duration' not in args.checks):
        parser.error('invalid --checks selection')
    if args.workers < 1 or args.recycle < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('workers, recycle and timeout must be positive')
    if args.rss_mib is not None and (args.rss_mib <= 0 or not resource):
        parser.error('--rss-mib needs a positive limit and Unix resource accounting')
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error('invalid tolerance')
    with closing(sqlite3.connect(args.resume)) as db:
        try:
            prepare(db, args)
        except ValueError as exc:
            parser.error(str(exc))
        total = 0
        with closing(run(jobs(db, args), args)) as results:
            try:
                for job, result, elapsed in results:
                    save(db, job, result, elapsed)
                    total += 1
                    if total % 100 == 0:
                        db.commit()
                    if total % 1000 == 0:
                        print(f'{total} checked', file=sys.stderr, flush=True)
            except KeyboardInterrupt:
                # A signal could arrive between the result and its findings.
                db.rollback()
                print(f'Interrupted after {total} files. Resume from the last checkpoint.', file=sys.stderr)
                return 130
        db.commit()
        failures = report(db, args.resume)
        print(f'{total} checked this run, {failures} failures in ledger. See {args.resume}.md')
        return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
