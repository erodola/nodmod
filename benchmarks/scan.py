"""Benchmark: how fast nodmod scans a folder of modules.

Usage::

    uv run python benchmarks/scan.py FOLDER [FOLDER ...] [--repeat N] [--profile FORMAT]

For every module found (recursively; every extension nodmod reads, see EXTENSIONS), it times what a
scanner typically does: ``load_song``, ``get_song_duration()`` and
``get_used_samples()``. It prints the median time per file and
format, and the files per minute that gives on one core. Files nodmod
refuses are counted and skipped. ``--profile it`` prints the top functions
of a cProfile run over that format's files instead.

For timings that need no module collection, and before/after comparisons
of two checkouts, see ``benchmarks/micro.py``.
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import statistics
import sys
import time
import warnings

from nodmod import load_song

# The 21 formats nodmod reads, as load_song / detect_format name them.
FORMATS = ('mod', 'xm', 's3m', 'it', 'stm', 'stx', 'mtm', '669', 'digi', 'okt', 'sfx', 'ptm', 'far', 'stp',
           'ult', 'imf', 'mptm', 'dbm', 'mdl', 'ams', 'med')
# Extensions naming another format's files: OKT's .okta, SoundFX's .sfx2 and .mms, OctaMED's .mmd0 to
# .mmd3 and .mmdc, and the untagged 15-sample Soundtracker modules (MOD) that nodmod recognizes by their .stk /
# .m15 name.
_FORMAT_OF = {'.okta': 'okt', '.sfx2': 'sfx', '.mms': 'sfx', '.mmd0': 'med', '.mmd1': 'med',
              '.mmd2': 'med', '.mmd3': 'med', '.mmdc': 'med', '.stk': 'mod', '.m15': 'mod'}
EXTENSIONS = tuple(f'.{fmt}' for fmt in FORMATS) + tuple(_FORMAT_OF)


def find_modules(folders: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for folder in folders:
        for root, _, files in os.walk(folder, followlinks=True):
            for name in files:
                ext = os.path.splitext(name)[1].lower()
                if ext in EXTENSIONS:
                    found.setdefault(_FORMAT_OF.get(ext, ext[1:]), []).append(os.path.join(root, name))
    return {fmt: sorted(paths) for fmt, paths in found.items() if paths}


def scan(path: str) -> tuple[float, float, float]:
    t0 = time.process_time()
    song = load_song(path)
    t1 = time.process_time()
    song.get_song_duration()
    t2 = time.process_time()
    song.get_used_samples()
    t3 = time.process_time()
    return t1 - t0, t2 - t1, t3 - t2


def _at_least_one(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('folders', nargs='+')
    parser.add_argument('--repeat', type=_at_least_one, default=1, help="scan each file N times, keep the fastest")
    parser.add_argument('--profile', metavar='FORMAT', choices=FORMATS,
                        help=f"profile one format ({', '.join(FORMATS)})")
    args = parser.parse_args(argv)
    warnings.simplefilter('ignore')
    modules = find_modules(args.folders)
    if args.profile:
        paths = modules.get(args.profile, [])
        profiler = cProfile.Profile()
        profiler.enable()
        for path in paths:
            try:
                scan(path)
            except Exception:
                pass
        profiler.disable()
        pstats.Stats(profiler).sort_stats('tottime').print_stats(15)
        return 0
    print(f"{'format':6} {'files':>6} {'MB':>6} {'load':>8} {'length':>8} {'samples':>8} {'total':>8} {'files/min':>10}")
    print(f"{'':6} {'':>6} {'':>6} {'(median ms per file)':>35} {'':>8}")
    for fmt, paths in modules.items():
        times, size, refused = [], 0, 0
        for path in paths:
            try:
                best = min((scan(path) for _ in range(args.repeat)), key=sum)
            except Exception:
                refused += 1
                continue
            times.append(best)
            size += os.path.getsize(path)
        if not times:
            continue
        load, length, used = (statistics.median(t[k] for t in times) * 1000 for k in range(3))
        total = sum(sum(t) for t in times)
        print(f"{fmt:6} {len(times):>6} {size / 1e6:>6.0f} {load:>8.1f} {length:>8.1f} {used:>8.1f} "
              f"{statistics.median(sum(t) for t in times) * 1000:>8.1f} "
              f"{f'{60 * len(times) / total:.0f}' if total > 0 else '-':>10}"
              + (f"  ({refused} refused)" if refused else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
