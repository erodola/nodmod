"""Micro-benchmarks for nodmod: reproducible timings and memory use of its core workflows.

Usage::

    uv run python benchmarks/micro.py [--quick] [--filter PATTERN] [--json OUT.json]
    python3 benchmarks/micro.py --src OTHER_CHECKOUT/src --json old.json     # time another checkout
    python3 benchmarks/micro.py --compare old.json new.json [--markdown]
    python3 benchmarks/micro.py --profile syn.s3m.iter_effects
    python3 benchmarks/micro.py --list

No module collection is needed: the cases use the three modules in ``music/`` and
songs built through the public API with fixed seeds. Only the packed-sample cases
(IT compressed, MDL and AMS packed) read three files of a local corpus
(``--corpus``, default ``$NODMOD_CORPUS_DIR`` or ``~/.cache/nodmod-corpus``), and
are skipped when they are not there.

Case groups (``group.subject.operation``):

- ``cold``: import and first MOD load in fresh interpreters. Child timings exclude
  interpreter launch and file I/O. OS caches may be warm. No parent memory figures.
- ``inspect_copy`` reads one stored cell per order and copies the song.
  ``edit_roundtrip`` times a fresh load, inspection, copy, transpose and save.
  ``preserve_after_read`` times a compressed save after decoding generated PCM.
  Waveform-aware diff and byte stability are checked outside the timed interval.
- ``fx``: the bundled modules (``fx.xm`` catch_22.xm, ``fx.s3m`` celestial_lullabye.s3m,
  ``fx.mod`` spice_it_up.mod): probing, loading, scans, views, copies, diffs, edits, saving.
- ``syn``: 32 channels x 32 patterns x 64 rows songs (about a quarter of the cells set,
  fixed seed) in MOD, XM, S3M, IT, MPTM, PTM, ULT, IMF, DBM, MDL, AMS and MED: creation,
  ``set_note`` / ``set_vibrato`` loops, loading, saving, copies, diffs, bulk edits, views.
- ``big``: ``detect_format`` / ``probe_file`` on files holding about 2 MB of sample data.
- ``codec``: one 500 KB 16-bit or 64 KB 8-bit sample per song: lazy load, load and decode,
  untouched save, encode; packed and compressed samples from the corpus.
- ``mem``: ``tracemalloc`` bytes per cell of 32 x 64 x 64 songs (131,072 cells), loaded
  (patterns as stored) and with every pattern grid built.

Method: each case is run ``--warmup`` times (default 1), then ``--repeats`` times
(default 7; ``--quick``: 2), and the median is reported. Every timed run is a single
``time.perf_counter_ns()`` interval with the garbage collector disabled (``gc.collect()``
first); what a case needs (a freshly loaded song, for one that edits) is made before the
interval. Cases with no per-run setup (probing, loading) are run ``number`` times per
interval: after a first call, a second one is timed and ``number`` (1, 2, 5, 10...) is
chosen so that an interval lasts ``--min-time`` (default 20 ms, ``--quick`` 2 ms); the
times reported are per call. Memory is measured with ``tracemalloc`` in separate runs,
never while timing (``mem`` cases; ``--peak`` adds the peak allocation of every timed
case, from one more run). Each case reports a check value (a digest of
what it returned or the song it changed), taken from the first and the last run: it
must not vary, and ``--compare`` flags cases whose check differs between two runs.
``lazy`` counts the song's patterns still held as stored cells after the operation
(and ``pending`` its samples not yet decoded), where the code under test keeps them.
"""

from __future__ import annotations

import argparse
import array
import cProfile
import datetime
import fnmatch
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import pstats
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import warnings
from dataclasses import dataclass
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
MUSIC = os.path.join(os.path.dirname(HERE), 'music')

CHANNELS, ROWS, PATTERNS, MEM_PATTERNS = 32, 64, 32, 64
SEED = 189
SYN_FORMATS = ('mod', 'xm', 's3m', 'it', 'mptm', 'ptm', 'ult', 'imf', 'dbm', 'mdl', 'ams', 'med')
FIXTURES = {'xm': 'catch_22.xm', 's3m': 'celestial_lullabye.s3m', 'mod': 'spice_it_up.mod'}
CODEC_FORMATS = ('xm', 'ptm', 'it', 's3m', 'ult', 'imf', 'dbm', 'mdl', 'ams')
CODEC_SIZES = {'16bit_500k': (2, 250_000), '8bit_64k': (1, 65_536)}
# Packed or compressed sample data, decoded from corpus files (relative to --corpus), tried in order.
PACKED = {
    'it': ('moduli_it/1c96o-KijOGeLIvtAeww3UL2KUPq_wqmW.it',),   # IT compressed, 8- and 16-bit
    'mdl': ('mdl/journey.mdl',),                                  # Digitrakker packed, 8- and 16-bit
    'ams': ('ams/condictate.ams',),                               # Velvet Studio packed, 8- and 16-bit
}
NOTES = ('C-4', 'D-4', 'E-4', 'F-4', 'G-4', 'A-4', 'B-3', 'C-5')
MED_NOTES = NOTES[:6] + ('B-4', 'C-5')        # OctaMED's notes start at C-4
EFFECTS = (('set_vibrato', (4, 8)), ('set_volume_slide', (2,)), ('set_arpeggio', (3, 7)), ('set_portamento', (2,)))
MODES = {  # warmup, repeats, min-time (s), tracemalloc runs per mem case
    'default': (1, 7, 0.02, 3),
    'quick': (1, 2, 0.002, 1),
}

nm: Any = None   # the nodmod package under test, imported by main()


# --------------------------------------------------------------------------------------------
# Setting up the code under test
# --------------------------------------------------------------------------------------------

def _resolve_src(path: str) -> str:
    """The directory holding the ``nodmod`` package: a checkout's root or its ``src``."""
    path = os.path.abspath(os.path.expanduser(path))
    for candidate in (os.path.join(path, 'src'), path):
        if os.path.isfile(os.path.join(candidate, 'nodmod', '__init__.py')):
            return candidate
    raise SystemExit(f"--src: no nodmod package in {path} or {os.path.join(path, 'src')}")


def _import_nodmod(src: str | None) -> Any:
    if src:
        src = _resolve_src(src)
        sys.path.insert(0, src)
        loaded = sys.modules.get('nodmod')
        if loaded is not None and not os.path.abspath(loaded.__file__).startswith(src + os.sep):
            raise SystemExit(f"--src: nodmod was already imported from {os.path.dirname(loaded.__file__)}")
    module = importlib.import_module('nodmod')
    if src and not os.path.abspath(module.__file__).startswith(src + os.sep):
        raise SystemExit(f"--src: nodmod imported from {os.path.dirname(module.__file__)}, not {src}")
    return module


def _git(directory: str, *args: str) -> str:
    try:
        out = subprocess.run(['git', '-C', directory, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ''
    return out.stdout.strip() if out.returncode == 0 else ''


def _environment(mode: str, warmup: int, repeats: int, min_time: float) -> dict:
    package = os.path.dirname(os.path.abspath(nm.__file__))
    commit = _git(package, 'rev-parse', '--short', 'HEAD')
    dirty = bool(_git(package, 'status', '--porcelain', '--untracked-files=no', '--', '.')) if commit else None
    return {
        'nodmod_version': getattr(nm, '__version__', '?'),
        'nodmod_path': package,
        'git_commit': commit or None,
        'git_dirty': dirty,
        'python': sys.version.split()[0],
        'implementation': platform.python_implementation(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'cpu_count': os.cpu_count(),
        'mode': mode,
        'warmup': warmup,
        'repeats': repeats,
        'min_time_s': min_time,
        'timer': 'time.perf_counter_ns',
        'gc': 'disabled while timing (gc.collect() before each timed run)',
        'seed': SEED,
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
    }


# --------------------------------------------------------------------------------------------
# Test data, built through the public API with fixed seeds
# --------------------------------------------------------------------------------------------

def _song_class(fmt: str) -> Any:
    return {'mod': nm.MODSong, 'xm': nm.XMSong, 's3m': nm.S3MSong, 'it': nm.ITSong, 'mptm': nm.MPTMSong,
            'ptm': nm.PTMSong, 'ult': nm.ULTSong, 'imf': nm.IMFSong, 'dbm': nm.DBMSong, 'mdl': nm.MDLSong,
            'ams': nm.AMSSong, 'med': nm.MEDSong}[fmt]


_WAVES: dict = {}


def _wave(frames: int, width: int, seed: int) -> bytes:
    """Signed little-endian PCM: a sine with noise, from a fixed seed."""
    key = (frames, width, seed)
    if key not in _WAVES:
        rng = random.Random(seed)
        amp = 12000 if width == 2 else 90
        noise = amp // 8
        step = 2 * math.pi / (61.7 + seed % 13)
        values = array.array('h' if width == 2 else 'b',
                             (int(amp * math.sin(k * step)) + rng.randint(-noise, noise) for k in range(frames)))
        if sys.byteorder == 'big':
            values.byteswap()
        _WAVES[key] = values.tobytes()
    return _WAVES[key]


def _add_sample(song: Any, fmt: str, raw: bytes, width: int) -> int:
    """Add one sample (and an instrument, where notes name instruments); return the number notes use."""
    if fmt in ('mod', 'med'):
        scale = 1 / 32768 if width == 2 else 1 / 128
        floats = [v * scale for v in array.array('h' if width == 2 else 'b', raw)]
        return song.load_sample_from_raw(floats)[0]
    if fmt in ('xm', 'imf', 'mdl', 'ams'):
        instrument = song.new_instrument()
        song.load_sample_from_raw(instrument, raw, width)
        return instrument
    return song.load_sample_from_raw(raw, width)


def _empty_song(fmt: str, n_patterns: int = PATTERNS, samples: bool = True) -> tuple[Any, list[int]]:
    song = _song_class(fmt)()
    song.add_channel(CHANNELS - song.n_channels)
    instruments = [_add_sample(song, fmt, _wave(1500 + 250 * k, 1, SEED + k), 1) for k in range(4)] if samples else []
    while len(song.patterns) < n_patterns:
        song.add_pattern()
    if len(song.pattern_seq) != n_patterns:
        song.set_sequence(list(range(n_patterns)))
    return song, instruments


def _build_song(fmt: str, n_patterns: int) -> Any:
    """A song of CHANNELS x n_patterns x ROWS: notes in about a quarter of the cells, some effects."""
    song, instruments = _empty_song(fmt, n_patterns)
    notes = MED_NOTES if fmt == 'med' else NOTES
    rng = random.Random(SEED)
    for p in range(n_patterns):
        for row in range(ROWS):
            for ch in range(CHANNELS):
                x = rng.random()
                if x < 0.25:
                    song.set_note(p, ch, row, rng.choice(instruments), rng.choice(notes))
                    if x < 0.08:
                        name, args = rng.choice(EFFECTS)
                        getattr(song, name)(p, ch, row, *args)
    for p in range(0, n_patterns, 8):
        song.set_speed(p, 0, 0, 6)
        song.set_tempo(p, 1, 0, 125 + p)
    return song


def _edit_every_pattern(song: Any) -> Any:
    """Change one cell in every pattern of the sequence (which builds every pattern's grid)."""
    for seq_idx in range(len(song.pattern_seq)):
        song.set_effect(seq_idx, 2, 0, '')
    return song


def _sha(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode('utf-8', 'surrogatepass')
    return hashlib.sha1(data).hexdigest()[:12]


def _samples(song: Any) -> list:
    out, seen = [], set()
    pools = [getattr(song, 'samples', None) or []]
    pools += [getattr(ins, 'samples', None) or [] for ins in getattr(song, 'instruments', None) or []]
    for pool in pools:
        for smp in pool:
            if id(smp) not in seen and getattr(smp, 'length', 0):
                seen.add(id(smp))
                out.append(smp)
    return out


class Data:
    """Test data, built on first use and kept for the run."""

    def __init__(self, tmpdir: str, corpus: str | None) -> None:
        self.tmpdir = tmpdir
        self.corpus = corpus
        self._cache: dict = {}
        self.digests: dict[str, str] = {}

    def _get(self, key: tuple, build: Callable[[], Any]) -> Any:
        if key not in self._cache:
            t0 = time.perf_counter()
            self._cache[key] = build()
            print(f"  (built {'.'.join(map(str, key))} in {time.perf_counter() - t0:.2f} s)", flush=True)
        return self._cache[key]

    def _record(self, name: str, data: bytes) -> bytes:
        self.digests[name] = f"{_sha(data)} {len(data)}"
        return data

    def fixture_path(self, fmt: str) -> str:
        path = os.path.join(MUSIC, FIXTURES[fmt])
        if f'fx.{fmt}' not in self.digests:
            with open(path, 'rb') as handle:
                self._record(f'fx.{fmt}', handle.read())
        return path

    def fixture_bytes(self, fmt: str) -> bytes:
        def read() -> bytes:
            with open(self.fixture_path(fmt), 'rb') as handle:
                return handle.read()
        return self._get(('fx', fmt), read)

    def syn(self, fmt: str, n_patterns: int = PATTERNS) -> bytes:
        return self._get(('syn', fmt, n_patterns),
                         lambda: self._record(f'syn.{fmt}.{n_patterns}', _build_song(fmt, n_patterns).to_bytes()))

    def syn_variant(self, fmt: str) -> bytes:
        """The synthetic song with one note changed in every fourth pattern (for diff)."""
        def build() -> bytes:
            song = nm.load_song_from_bytes(self.syn(fmt))
            for p in range(0, len(song.pattern_seq), 4):
                song.set_note(p, 5, 10, 1, 'D-5')
            return self._record(f'syn.{fmt}.variant', song.to_bytes())
        return self._get(('syn', fmt, 'variant'), build)

    def big_path(self, fmt: str) -> str:
        """A song with about 2 MB of sample data (MOD: 16 samples of 64K frames, 1 MB), on disk."""
        def build() -> str:
            song, _ = _empty_song(fmt, 1, samples=False)
            count, frames, width = (16, 65_535, 1) if fmt == 'mod' else (4, 250_000, 2)
            for k in range(count):
                _add_sample(song, fmt, _wave(frames, width, SEED + 100 + k), width)
            song.set_note(0, 0, 0, 1, 'C-4')
            data = self._record(f'big.{fmt}', song.to_bytes())
            path = os.path.join(self.tmpdir, f'big.{fmt}')
            with open(path, 'wb') as handle:
                handle.write(data)
            return path
        return self._get(('big', fmt), build)

    def codec_song(self, fmt: str, size: str) -> Any:
        """A fresh one-sample song (not saved yet), for encoding."""
        width, frames = CODEC_SIZES[size]
        song, _ = _empty_song(fmt, 1, samples=False)
        instrument = _add_sample(song, fmt, _wave(frames, width, SEED + 7), width)
        song.set_note(0, 0, 0, instrument, 'C-4')
        return song

    def codec_bytes(self, fmt: str, size: str) -> bytes:
        return self._get(('codec', fmt, size),
                         lambda: self._record(f'codec.{fmt}.{size}', self.codec_song(fmt, size).to_bytes()))

    def packed_bytes(self, fmt: str) -> bytes | None:
        def read() -> bytes | None:
            if not self.corpus:
                return None
            for rel in PACKED[fmt]:
                path = os.path.join(self.corpus, rel)
                if os.path.isfile(path):
                    with open(path, 'rb') as handle:
                        return self._record(f'codec.{fmt}.packed ({rel})', handle.read())
            return None
        return self._get(('packed', fmt), read)


# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------

@dataclass
class Case:
    """``fn(arg)`` is timed. ``setup()`` makes ``arg`` before every run; a case without one gets the
    result of ``prepare()`` (run once, untimed) as ``arg`` and may run several times per interval."""
    name: str
    fn: Callable[[Any], Any]
    setup: Callable[[], Any] | None = None
    check: Callable[[Any, Any], str] | None = None
    song_of: Callable[[Any, Any], Any] | None = None   # the song to report lazy patterns / pending samples of
    prepare: Callable[[], Any] | None = None
    kind: str = 'time'                                   # 'time', 'cold' or 'memory'
    skip: Callable[[], str | None] | None = None         # gives the reason to skip the case, if any
    verify: Callable[[Any, Any], dict] | None = None


def _check(result: Any, arg: Any = None) -> str:
    """A short digest of a result, comparable between runs and nodmod versions."""
    if isinstance(result, (bytes, bytearray)):
        return f"{_sha(bytes(result))} {len(result)}B"
    if isinstance(result, str):
        return f"{_sha(result)} {len(result)}ch"
    if isinstance(result, (int, float, type(None), bool)):
        return repr(round(result, 9) if isinstance(result, float) else result)
    if isinstance(result, nm.Song):
        return 'song ' + _sha(result.to_bytes())
    if isinstance(result, list):
        return f"{len(result)} items {_sha(repr(result[::97]))}"
    if isinstance(result, dict):
        return _sha(repr(sorted(result.items(), key=repr)))
    return _sha(repr(result))


def _probe_check(result: Any, arg: Any = None) -> str:
    fields = (result.detected_format, result.supported, result.loader, result.warnings, result.errors,
              sorted(result.metadata.items(), key=repr))
    return f"{result.detected_format} {_sha(repr(fields))}"


def _song_state(song: Any) -> tuple[str | None, str | None]:
    """Patterns still lazy, samples still pending (where the code under test has such states)."""
    lazy = pending = None
    patterns = getattr(song, 'patterns', None) or []
    if patterns and hasattr(patterns[0], '_stored_cells'):
        lazy = f"{sum(1 for pat in patterns if pat._stored_cells() is not None)}/{len(patterns)}"
    samples = _samples(song)
    if samples:
        pending = f"{sum(1 for smp in samples if _is_pending(smp))}/{len(samples)}"
    return lazy, pending


def _is_pending(smp: Any) -> bool:
    try:
        return getattr(smp, '_pending', None) is not None   # without reading (decoding) the waveform
    except Exception:
        return False


def _materialize(song: Any) -> Any:
    for pat in song.patterns:
        pat.data   # noqa: B018 - builds the grid
    return song


def _inspect_copy(song: Any) -> Any:
    for pos in range(len(song.pattern_seq)):
        song.get_cell(pos, row=0, channel=0)
    return song.copy()


def _verify_save(song: Any, raw: bytes, **options: Any) -> dict:
    restored = nm.load_song_from_bytes(raw)
    return {'semantic_match': not song.diff(restored, waveforms=True, max_differences=1),
            'byte_stable': restored.to_bytes(**options) == raw}


def _song_ops(prefix: str, load: Callable[[], Any], variant: Callable[[], Any] | None = None) -> list[Case]:
    """Operations on a loaded song; ``load()`` loads a fresh one."""
    fresh = load

    def checked_song(result: Any, song: Any) -> str:
        return f"{_check(result)} | song {_sha(song.to_bytes())}"

    def decode_prepare() -> Any:
        song = load()
        return song, [e.raw for e in song.iter_effects(decoded=False)]

    def decode_loop(arg: Any) -> int:
        song, effects = arg
        decode = song.decode_effect
        n = 0
        for raw in effects:
            if decode(raw).name:
                n += 1
        return n

    def diff_setup() -> Any:
        return load(), (variant or load)()

    def edit(_: Any) -> tuple[Any, bytes]:
        song = _inspect_copy(load())
        song.transpose(1, out_of_range='clamp')
        return song, song.to_bytes()

    cases = [
        Case(f'{prefix}.inspect_copy', _inspect_copy, fresh, song_of=lambda r, a: r),
        Case(f'{prefix}.edit_roundtrip', edit,
             check=lambda r, a: _check(r[1]), verify=lambda r, a: _verify_save(*r)),
        Case(f'{prefix}.get_song_duration', lambda s: s.get_song_duration(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.get_used_samples', lambda s: s.get_used_samples(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.get_song_info', lambda s: s.get_song_info(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.iter_cells', lambda s: list(s.iter_cells()), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.iter_effects', lambda s: list(s.iter_effects()), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.iter_playback_rows_cells', lambda s: list(s.iter_playback_rows(include_cells=True)), fresh,
             song_of=lambda r, a: a),
        Case(f'{prefix}.get_loop_info', lambda s: s.get_loop_info(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.discover_subsongs', lambda s: s.discover_subsongs(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.extract_subsong', lambda s: s.extract_subsong(s.discover_subsongs()[0].start_order), fresh,
             song_of=lambda r, a: r, check=lambda r, a: _sha(r.to_bytes())),
        Case(f'{prefix}.iter_note_events', lambda s: list(s.iter_note_events()), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.to_dict', lambda s: s.to_dict(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.to_json', lambda s: s.to_json(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.to_midi', lambda s: s.to_midi(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.to_ascii', lambda s: s.to_ascii(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.decode_effect_loop', decode_loop, prepare=decode_prepare,
             check=lambda r, a: f"{len(a[1])} effects, {r} named"),
        Case(f'{prefix}.copy_lazy', lambda s: s.copy(), fresh, song_of=lambda r, a: r),
        Case(f'{prefix}.copy_materialized', lambda s: s.copy(), lambda: _materialize(load())),
        Case(f'{prefix}.diff_lazy', lambda ab: ab[0].diff(ab[1]), diff_setup, song_of=lambda r, a: a[0],
             check=lambda r, a: f"{len(r)} differences {_sha(repr(r))}"),
        Case(f'{prefix}.transpose', lambda s: s.transpose(1, out_of_range='skip'), fresh, check=checked_song,
             song_of=lambda r, a: a),
        Case(f'{prefix}.scale_tempo', lambda s: s.scale_tempo(1.1), fresh, check=checked_song,
             song_of=lambda r, a: a),
        Case(f'{prefix}.scale_volume_ch0', lambda s: s.scale_volume(0.9, channel=0), fresh, check=checked_song,
             song_of=lambda r, a: a),
        Case(f'{prefix}.pattern_repr', lambda s: [repr(pat) for pat in s.patterns], fresh,
             check=lambda r, a: _sha('\n'.join(r)), song_of=lambda r, a: a),
        Case(f'{prefix}.save_untouched', lambda s: s.to_bytes(), fresh, song_of=lambda r, a: a),
        Case(f'{prefix}.save_edited', lambda s: s.to_bytes(), lambda: _edit_every_pattern(load())),
    ]
    return cases


def _bulk_ops(prefix: str, load: Callable[[], Any]) -> list[Case]:
    def shift(song: Any) -> Any:
        for seq_idx in range(16):
            song.shift_pattern(seq_idx, 1)
        return song

    def copy_rows(song: Any) -> Any:
        for row in range(ROWS):
            song.copy_row(0, row, 1, row)
        return song

    def copy_channels(song: Any) -> Any:
        for seq_idx in range(16):
            song.copy_channel_data(seq_idx, 0, seq_idx, 1)
        return song

    return [
        Case(f'{prefix}.shift_pattern_x16', shift, load, song_of=lambda r, a: a),
        Case(f'{prefix}.copy_row_x64', copy_rows, load, song_of=lambda r, a: a),
        Case(f'{prefix}.copy_channel_data_x16', copy_channels, load, song_of=lambda r, a: a),
    ]


def _fixture_cases(data: Data) -> list[Case]:
    cases = []
    for fmt in FIXTURES:
        prefix = f'fx.{fmt}'

        def load(fmt: str = fmt) -> Any:
            return nm.load_song_from_bytes(data.fixture_bytes(fmt), filename=FIXTURES[fmt])

        def path(fmt: str = fmt) -> str:
            return data.fixture_path(fmt)

        cases += [
            Case(f'{prefix}.detect_format', nm.detect_format, prepare=path),
            Case(f'{prefix}.probe_file', nm.probe_file, prepare=path,
                 check=_probe_check),
            Case(f'{prefix}.load_song', nm.load_song, prepare=path, check=lambda r, a: _check(r),
                 song_of=lambda r, a: r),
        ]
        cases += _song_ops(prefix, load)
    return cases


def _synthetic_cases(data: Data) -> list[Case]:
    cases = []
    for fmt in SYN_FORMATS:
        prefix = f'syn.{fmt}'

        def load(fmt: str = fmt) -> Any:
            return nm.load_song_from_bytes(data.syn(fmt))

        def variant(fmt: str = fmt) -> Any:
            return nm.load_song_from_bytes(data.syn_variant(fmt))

        def create(_: Any, fmt: str = fmt) -> Any:
            song = _song_class(fmt)()
            song.add_channel(CHANNELS - song.n_channels)
            while len(song.patterns) < PATTERNS:
                song.add_pattern()
            return song

        def note_loop(arg: Any, fmt: str = fmt) -> Any:
            song, instruments = arg
            set_note = song.set_note
            notes = MED_NOTES if fmt == 'med' else NOTES
            for row in range(ROWS):
                for ch in range(CHANNELS):
                    set_note(0, ch, row, instruments[(row + ch) % 4], notes[(row * 3 + ch) % 8])
            return song

        def vibrato_loop(arg: Any) -> Any:
            song, _ = arg
            set_vibrato = song.set_vibrato
            for row in range(ROWS):
                for ch in range(CHANNELS):
                    set_vibrato(0, ch, row, 1 + (row + ch) % 15, 1 + ch % 15)
            return song

        cases += [
            Case(f'{prefix}.create_empty', create,
                 check=lambda r, a: repr((r.n_channels, len(r.patterns), len(r.pattern_seq)))),
            Case(f'{prefix}.set_note_x2048', note_loop, lambda fmt=fmt: _empty_song(fmt),
                 check=lambda r, a: _check(r), song_of=lambda r, a: r),
            Case(f'{prefix}.set_vibrato_x2048', vibrato_loop, lambda fmt=fmt: _empty_song(fmt),
                 check=lambda r, a: _check(r), song_of=lambda r, a: r),
            Case(f'{prefix}.load_song', nm.load_song_from_bytes, prepare=lambda fmt=fmt: data.syn(fmt),
                 check=lambda r, a: _check(r), song_of=lambda r, a: r),
        ]
        cases += _song_ops(prefix, load, variant)
        cases += _bulk_ops(prefix, load)
    return cases


def _big_cases(data: Data) -> list[Case]:
    cases = []
    for fmt in SYN_FORMATS:
        def path(fmt: str = fmt) -> str:
            return data.big_path(fmt)
        cases += [
            Case(f'big.{fmt}.detect_format', nm.detect_format, prepare=path),
            Case(f'big.{fmt}.probe_file', nm.probe_file, prepare=path,
                 check=_probe_check),
        ]
    return cases


def _decode_all(song: Any) -> tuple[int, int, str]:
    """Read every sample's waveform (decoding what is not decoded yet); return a digest of the PCM."""
    digest, frames = hashlib.sha1(), 0
    samples = _samples(song)
    for smp in samples:
        wave = smp.waveform
        frames += len(wave)
        digest.update(wave.tobytes() if hasattr(wave, 'tobytes') else bytes(wave))
    return len(samples), frames, digest.hexdigest()[:12]


def _codec_cases(data: Data) -> list[Case]:
    cases = []
    for fmt in ('it', 'mptm'):
        for size in CODEC_SIZES:
            prefix = f'codec.{fmt}.{size}'

            def inspected(fmt=fmt, size=size, prefix=prefix):
                def build():
                    raw = data.codec_song(fmt, size).to_bytes(compress_samples='it215')
                    return data._record(prefix + '.compressed', raw)
                raw = data._get(('compressed', fmt, size), build)
                song = nm.load_song_from_bytes(raw)
                _decode_all(song)
                return song, raw

            cases.append(Case(f'{prefix}.preserve_after_read',
                              lambda pair: pair[0].to_bytes(compress_samples='preserve'), inspected,
                              verify=lambda r, a: {**_verify_save(a[0], r, compress_samples='preserve'),
                                                   'matches_source': r == a[1]}))
    for fmt in CODEC_FORMATS:
        for size in CODEC_SIZES:
            prefix = f'codec.{fmt}.{size}'

            def raw(fmt: str = fmt, size: str = size) -> bytes:
                return data.codec_bytes(fmt, size)

            def load(raw: Callable[[], bytes] = raw) -> Any:
                return nm.load_song_from_bytes(raw())

            cases += [
                Case(f'{prefix}.load_song', nm.load_song_from_bytes, prepare=raw, check=lambda r, a: _check(r),
                     song_of=lambda r, a: r),
                Case(f'{prefix}.load_decode', lambda b: _decode_all(nm.load_song_from_bytes(b)), prepare=raw),
                Case(f'{prefix}.save_untouched', lambda s: s.to_bytes(), load, song_of=lambda r, a: a),
                Case(f'{prefix}.encode', lambda s: s.to_bytes(),
                     lambda fmt=fmt, size=size: data.codec_song(fmt, size)),
            ]
    for fmt in PACKED:
        prefix = f'codec.{fmt}.packed'

        def load(fmt: str = fmt) -> Any:
            return nm.load_song_from_bytes(data.packed_bytes(fmt), filename=f'packed.{fmt}')

        def load_packed(raw: bytes, fmt: str = fmt) -> Any:
            return nm.load_song_from_bytes(raw, filename=f'packed.{fmt}')

        def skip(fmt: str = fmt) -> str | None:
            if data.packed_bytes(fmt) is None:
                if not data.corpus:
                    return "--corpus is unset"
                where = '' if os.path.isdir(data.corpus) else ' (no such folder)'
                return f"no {' or '.join(PACKED[fmt])} under --corpus {data.corpus}{where}"
            return None

        cases += [
            Case(f'{prefix}.load_song', load_packed, prepare=lambda fmt=fmt: data.packed_bytes(fmt),
                 check=lambda r, a: _check(r), song_of=lambda r, a: r, skip=skip),
            Case(f'{prefix}.load_decode', lambda raw, load_packed=load_packed: _decode_all(load_packed(raw)),
                 prepare=lambda fmt=fmt: data.packed_bytes(fmt), skip=skip),
            Case(f'{prefix}.save_untouched', lambda s: s.to_bytes(), load, song_of=lambda r, a: a, skip=skip),
        ]
        if fmt == 'it':
            cases.append(Case(f'{prefix}.save_preserve', lambda s: s.to_bytes(compress_samples='preserve'),
                              load, song_of=lambda r, a: a, skip=skip))
    return cases


def _memory_cases(data: Data) -> list[Case]:
    cases = []
    sources: list[tuple[str, Callable[[], bytes], str]] = [
        (fmt, lambda fmt=fmt: data.syn(fmt, MEM_PATTERNS), '') for fmt in SYN_FORMATS]
    sources += [(f'fx_{fmt}', lambda fmt=fmt: data.fixture_bytes(fmt), FIXTURES[fmt]) for fmt in FIXTURES]
    for subject, source, filename in sources:
        def lazy(raw: bytes, filename: str = filename) -> Any:
            return nm.load_song_from_bytes(raw, filename=filename)

        def built(raw: bytes, filename: str = filename) -> Any:
            return _materialize(nm.load_song_from_bytes(raw, filename=filename))

        for label, fn in (('lazy', lazy), ('materialized', built)):
            cases.append(Case(f'mem.{subject}.{label}', fn, setup=source, kind='memory',
                              song_of=lambda r, a: r, check=lambda r, a: _check(r)))
    return cases


_COLD = """
import gc, sys, time
sys.path.insert(0, sys.argv[1])
raw = sys.stdin.buffer.read()
gc.disable()
start = time.perf_counter_ns()
import nodmod
loaded = time.perf_counter_ns()
if raw:
    song = nodmod.load_song_from_bytes(raw)
    elapsed = time.perf_counter_ns() - loaded
    import hashlib
    print(elapsed, hashlib.sha256(song.to_bytes()).hexdigest())
else:
    print(loaded - start, nodmod.__version__)
"""


def _cold(raw: bytes) -> tuple[int, str]:
    src = os.path.dirname(os.path.dirname(os.path.abspath(nm.__file__)))
    output = subprocess.check_output([sys.executable, '-I', '-c', _COLD, src], input=raw, timeout=60)
    elapsed, check = output.decode().split()
    return int(elapsed), check


def all_cases(data: Data) -> list[Case]:
    cold = [Case('cold.import', _cold, lambda: b'', kind='cold'),
            Case('cold.mod.first_load', _cold, lambda: data.fixture_bytes('mod'), kind='cold')]
    return (cold + _fixture_cases(data) + _synthetic_cases(data) + _big_cases(data) + _codec_cases(data)
            + _memory_cases(data))


def _selected(name: str, patterns: list[str]) -> bool:
    """Whether a case name matches any pattern (all do when there is none): a glob (``*``, ``?``, ``[``)
    on the whole name, else a substring."""
    return not patterns or any(fnmatch.fnmatchcase(name, p) if any(c in p for c in '*?[') else p in name
                               for p in patterns)


def select(cases: list[Case], patterns: list[str]) -> list[Case]:
    """Cases matching any pattern (see :func:`_selected`)."""
    return [case for case in cases if _selected(case.name, patterns)]


# --------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------

def _timed(case: Case, arg: Any, number: int) -> tuple[int, Any]:
    fn = case.fn
    if case.kind == 'cold':
        return fn(arg)
    gc.collect()
    gc.disable()
    try:
        if number == 1:
            t0 = time.perf_counter_ns()
            result = fn(arg)
            t1 = time.perf_counter_ns()
        else:
            t0 = time.perf_counter_ns()
            for _ in range(number):
                result = fn(arg)
            t1 = time.perf_counter_ns()
    finally:
        gc.enable()
    return t1 - t0, result


def _number_for(elapsed_ns: int, min_time: float) -> int:
    """The smallest count of calls in 1, 2, 5, 10, 20, 50... that lasts min_time."""
    number, steps = 1, (2, 2.5, 2)
    k = 0
    while elapsed_ns * number < min_time * 1e9 and number < 1_000_000:
        number = int(number * steps[k % 3])
        k += 1
    return number


def run_time_case(case: Case, warmup: int, repeats: int, min_time: float, peak: bool) -> dict:
    out: dict = {'kind': 'time'}
    context = case.prepare() if case.prepare else None
    checks: list[str] = []
    samples: list[int] = []
    number = 1
    if case.setup is None:   # how many calls make an interval of min_time (after a first call)
        _timed(case, context, 1)
        number = _number_for(_timed(case, context, 1)[0], min_time)
    runs = warmup + repeats
    for i in range(runs):
        arg = case.setup() if case.setup else context
        elapsed, result = _timed(case, arg, number)
        if i >= warmup:
            samples.append(elapsed // number)
        if i == runs - 1 and case.song_of:    # before the check, which may build or decode things
            out['lazy'], out['pending'] = _song_state(case.song_of(result, arg))
        if i == 0 or i == runs - 1:
            checks.append((case.check or _check)(result, arg))
            if case.verify:
                verification = case.verify(result, arg)
                out.update(verification)
                if not all(verification.values()):
                    return {**out, 'status': 'error', 'reason': f"save verification failed: {verification}"}
        del arg, result
    samples.sort()
    quartiles = statistics.quantiles(samples, n=4) if len(samples) > 1 else [samples[0]] * 3
    out.update({
        'median_ns': int(statistics.median(samples)),
        'min_ns': samples[0],
        'max_ns': samples[-1],
        'p95_ns': samples[math.ceil(0.95 * repeats) - 1],
        'p99_ns': samples[math.ceil(0.99 * repeats) - 1],
        'q1_ns': int(quartiles[0]),
        'q3_ns': int(quartiles[2]),
        'samples_ns': samples,
        'number': number,
        'repeats': repeats,
        'warmup': warmup,
        'check': checks[-1],
        'deterministic': len(set(checks)) == 1,
    })
    if not out['deterministic']:
        out['checks'] = checks
    if peak and case.kind != 'cold':
        arg = case.setup() if case.setup else context
        gc.collect()
        tracemalloc.start()
        try:
            case.fn(arg)
            out['peak_bytes'] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return out


def run_memory_case(case: Case, runs: int) -> dict:
    retained, peaks, checks = [], [], []
    cells = 0
    for _ in range(runs):
        arg = case.setup()
        gc.collect()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            result = case.fn(arg)
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        retained.append(current - base)
        peaks.append(peak - base)
        cells = sum(pat.n_channels * pat.n_rows for pat in result.patterns)
        lazy, pending = _song_state(result)
        checks.append((case.check or _check)(result, arg))
        del arg, result
    median = int(statistics.median(retained))
    return {'kind': 'memory', 'retained_bytes': median, 'peak_bytes': int(statistics.median(peaks)),
            'retained_runs': retained, 'cells': cells, 'bytes_per_cell': round(median / cells, 1) if cells else None,
            'check': checks[-1], 'deterministic': len(set(checks)) == 1, 'lazy': lazy, 'pending': pending}


def _fmt_ms(ns: float | None) -> str:
    if ns is None:
        return '-'
    ms = ns / 1e6
    return f"{ms:.4f}" if ms < 0.1 else f"{ms:.3f}" if ms < 10 else f"{ms:.1f}"


def _fmt_bytes(n: float | None) -> str:
    if n is None:
        return '-'
    return f"{n / 1e6:.2f} MB" if abs(n) >= 1e6 else f"{n / 1e3:.1f} KB"


def _row(name: str, res: dict) -> str:
    if res.get('status') == 'skipped':
        return f"{name:52} skipped: {res['reason']}"
    if res.get('status') == 'error':
        return f"{name:52} ERROR: {res['reason']}"
    flag = '' if res.get('deterministic', True) else '  VARIES'
    state = ' '.join(f"{k}={res[k]}" for k in ('lazy', 'pending') if res.get(k))
    if res['kind'] == 'memory':
        return (f"{name:52} {_fmt_bytes(res['retained_bytes']):>10} {res['bytes_per_cell'] or 0:>8.1f} B/cell "
                f"peak {_fmt_bytes(res['peak_bytes']):>9}  {state}{flag}")
    spread = (res['q3_ns'] - res['q1_ns']) / res['median_ns'] * 100 if res['median_ns'] else 0
    peak = f" peak {_fmt_bytes(res['peak_bytes'])}" if 'peak_bytes' in res else ''
    return (f"{name:52} {_fmt_ms(res['median_ns']):>10} {_fmt_ms(res['min_ns']):>10} {spread:>5.1f}% "
            f"{res['repeats']:>3}x{res['number']:<5} {res['check'][:24]:24} {state}{peak}{flag}")


def run(args: argparse.Namespace, cases: list[Case], data: Data, env: dict) -> dict:
    warmup, repeats, min_time, mem_runs = args.warmup, args.repeats, args.min_time, args.mem_runs
    print(f"{'case':52} {'median ms':>10} {'min ms':>10} {'IQR':>6} {'runs':>9} {'check':24} state")
    results: dict[str, dict] = {}
    start = time.perf_counter()
    for case in cases:
        t0 = time.perf_counter()
        try:
            reason = case.skip() if case.skip else None
            if reason:
                res = {'status': 'skipped', 'reason': reason, 'kind': case.kind}
            elif case.kind == 'memory':
                res = run_memory_case(case, mem_runs)
            else:
                res = run_time_case(case, warmup, repeats, min_time, args.peak)
            res.setdefault('status', 'ok')
        except Exception as exc:   # report and go on
            res = {'status': 'error', 'reason': f"{type(exc).__name__}: {exc}", 'kind': case.kind}
        res['wall_s'] = round(time.perf_counter() - t0, 3)
        results[case.name] = res
        print(_row(case.name, res), flush=True)
    total = time.perf_counter() - start
    errors = sum(1 for r in results.values() if r['status'] == 'error')
    varies = sum(1 for r in results.values() if r['status'] == 'ok' and not r['deterministic'])
    skipped = sum(1 for r in results.values() if r['status'] == 'skipped')
    print(f"\n{len(results)} cases in {total:.1f} s: {errors} errors, {skipped} skipped, "
          f"{varies} with varying results.")
    return {'meta': {**env, 'wall_s': round(total, 1), 'inputs': data.digests}, 'cases': results}


def profile(args: argparse.Namespace, cases: list[Case]) -> int:
    exact = [case for case in cases if case.name == args.profile]
    found = exact or select(cases, [args.profile])
    if len(found) != 1:
        names = ', '.join(case.name for case in found[:20]) or 'none'
        print(f"--profile {args.profile!r} must name one case (matches: {names})", file=sys.stderr)
        return 2
    case = found[0]
    if case.skip and case.skip():
        print(f"{case.name}: skipped ({case.skip()})", file=sys.stderr)
        return 2
    context = case.prepare() if case.prepare else None
    arg = case.setup() if case.setup else context
    number = 1
    if case.setup is None:       # repeat quick calls so the profile has something to show
        elapsed, _ = _timed(case, arg, 1)
        number = _number_for(elapsed, 0.2)
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(number):
        case.fn(arg)
    profiler.disable()
    print(f"cProfile of {case.name} ({number} call{'s' if number > 1 else ''}), top {args.top} by {args.sort}:")
    pstats.Stats(profiler).strip_dirs().sort_stats(args.sort).print_stats(args.top)
    return 0


# --------------------------------------------------------------------------------------------
# Comparing two runs
# --------------------------------------------------------------------------------------------

def _value(res: dict) -> float | None:
    if res.get('status') != 'ok':
        return None
    return res['retained_bytes'] if res['kind'] == 'memory' else res['median_ns']


def compare(old_path: str, new_path: str, patterns: list[str], markdown: bool) -> int:
    with open(old_path) as handle:
        old = json.load(handle)
    with open(new_path) as handle:
        new = json.load(handle)
    for label, run_ in (('old', old), ('new', new)):
        meta = run_['meta']
        commit = f" @ {meta['git_commit']}{' (dirty)' if meta.get('git_dirty') else ''}" if meta.get('git_commit') else ''
        print(f"{label}: nodmod {meta['nodmod_version']}{commit} from {meta['nodmod_path']}; Python {meta['python']}, "
              f"{meta['platform']}, {meta['cpu_count']} CPUs; {meta['mode']} ({meta['warmup']} warmup, "
              f"{meta['repeats']} repeats)")
    inputs_old, inputs_new = old['meta'].get('inputs', {}), new['meta'].get('inputs', {})
    changed_inputs = sorted(k for k in inputs_old.keys() & inputs_new.keys() if inputs_old[k] != inputs_new[k])
    if changed_inputs:
        print(f"note: test inputs built differently by the two versions: {', '.join(changed_inputs)}")
    names = [n for n in old['cases'] if n in new['cases'] and _selected(n, patterns)]
    head = ('case', 'old', 'new', 'old/new', 'check', 'lazy old -> new')
    rows = []
    ratios: dict[str, list[float]] = {}
    by_kind: dict[str, list[float]] = {}            # time and memory ratios, summed up apart
    for name in names:
        a, b = old['cases'][name], new['cases'][name]
        va, vb = _value(a), _value(b)
        fmt = _fmt_bytes if a.get('kind') == 'memory' else (lambda v: f"{_fmt_ms(v)} ms")
        ratio = va / vb if va and vb else None
        if ratio:
            ratios.setdefault(name.split('.', 1)[0], []).append(ratio)
            by_kind.setdefault('memory' if a.get('kind') == 'memory' else 'time', []).append(ratio)
        same = '' if a.get('status') != 'ok' or b.get('status') != 'ok' else (
            '=' if a.get('check') == b.get('check') else 'DIFFERS')
        lazy = f"{a.get('lazy') or '-'} -> {b.get('lazy') or '-'}" if (a.get('lazy') or b.get('lazy')) else ''
        rows.append((name, fmt(va) if va is not None else a.get('status', '-'),
                     fmt(vb) if vb is not None else b.get('status', '-'),
                     f"{ratio:.2f}x" if ratio else '-', same, lazy))
    _print_table(head, rows, markdown)
    print()
    summary = [(group, str(len(r)), f"{math.exp(statistics.fmean(map(math.log, r))):.2f}x",
                f"{min(r):.2f}x", f"{max(r):.2f}x")
               for group, r in [*ratios.items(), *((f'all {kind}', r) for kind, r in sorted(by_kind.items(),
                                                                                         reverse=True))]]
    _print_table(('group', 'cases', 'geomean old/new', 'min', 'max'), summary, markdown)
    only = sorted(n for n in old['cases'].keys() ^ new['cases'].keys() if _selected(n, patterns))
    if only:
        print(f"\nin one run only: {', '.join(only)}")
    differs = [row[0] for row in rows if row[4] == 'DIFFERS']
    if differs:
        print(f"\n{len(differs)} cases whose results differ between the runs: {', '.join(differs)}")
    print("\nold/new > 1: the new code is faster (time) or smaller (memory).")
    return 0


def _print_table(head: tuple, rows: list[tuple], markdown: bool) -> None:
    if markdown:
        print('| ' + ' | '.join(head) + ' |')
        print('|' + '|'.join('---' if i == 0 else '---:' for i in range(len(head))) + '|')
        for row in rows:
            print('| ' + ' | '.join(f"`{row[0]}`" if i == 0 else str(c) for i, c in enumerate(row)) + ' |')
        return
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    for row in (head, *rows):
        print('  '.join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(row, widths))))


# --------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    global nm
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split('\n\n', 1)[1])
    parser.add_argument('--src', '--pythonpath', dest='src', metavar='DIR',
                        help="time the nodmod package in DIR (a checkout, or its src/) instead of the installed one")
    parser.add_argument('--quick', action='store_true', help="few repeats, for checking that the cases run")
    parser.add_argument('--filter', '-k', action='append', default=[], metavar='PATTERN',
                        help="run cases whose name contains PATTERN, or matches it as a glob (with * ? [); "
                             "repeat or separate with commas for several")
    parser.add_argument('--list', action='store_true', help="list the cases and exit")
    parser.add_argument('--json', metavar='FILE', help="also write the results to FILE")
    parser.add_argument('--compare', nargs=2, metavar=('OLD', 'NEW'), help="compare two --json files and exit")
    parser.add_argument('--markdown', action='store_true', help="--compare: print Markdown tables")
    parser.add_argument('--profile', metavar='CASE', help="print the cProfile top functions of one case and exit")
    parser.add_argument('--top', type=int, default=30, help="--profile: functions to show (default 30)")
    parser.add_argument('--sort', default='tottime', help="--profile: pstats sort key (default tottime)")
    parser.add_argument('--warmup', type=int, help="untimed runs before timing (default 1)")
    parser.add_argument('--repeats', type=int, help="timed runs per case (default 7, --quick 2)")
    parser.add_argument('--min-time', type=float, help="seconds a timed run of a case with nothing to set up "
                                                       "lasts at least (default 0.02, --quick 0.002)")
    parser.add_argument('--mem-runs', type=int, help="tracemalloc runs per memory case (default 3, --quick 1)")
    parser.add_argument('--peak', action='store_true',
                        help="also record each timed case's peak allocation (one more run, under tracemalloc)")
    parser.add_argument('--corpus', default=os.environ.get('NODMOD_CORPUS_DIR') or '~/.cache/nodmod-corpus',
                        help="folder with the packed-sample files (default $NODMOD_CORPUS_DIR or "
                             "~/.cache/nodmod-corpus)")
    parser.add_argument('--tmpdir', help="where to write the large test files (default: the system's)")
    args = parser.parse_args(argv)
    patterns = [p.strip() for arg in args.filter for p in arg.split(',') if p.strip()]

    if args.compare:
        return compare(*args.compare, patterns, args.markdown)

    mode = 'quick' if args.quick else 'default'
    warmup, repeats, min_time, mem_runs = MODES[mode]
    custom = any(x is not None for x in (args.warmup, args.repeats, args.min_time, args.mem_runs))
    args.warmup = warmup if args.warmup is None else args.warmup
    args.repeats = repeats if args.repeats is None else args.repeats
    args.min_time = min_time if args.min_time is None else args.min_time
    args.mem_runs = mem_runs if args.mem_runs is None else args.mem_runs
    if args.repeats < 1 or args.warmup < 0 or args.mem_runs < 1:
        parser.error("--repeats and --mem-runs must be at least 1, --warmup at least 0")
    mode += ' (custom)' if custom else ''

    nm = _import_nodmod(args.src)
    corpus = os.path.expanduser(args.corpus) if args.corpus else None
    tmpdir = tempfile.mkdtemp(prefix='nodmod-micro-', dir=args.tmpdir)
    gc_was_enabled = gc.isenabled()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = Data(tmpdir, corpus)
            cases = select(all_cases(data), patterns)
            if args.list:
                for case in cases:
                    print(case.name)
                print(f"{len(cases)} cases")
                return 0
            if args.profile:
                return profile(args, cases)
            env = _environment(mode, args.warmup, args.repeats, args.min_time)
            print(f"nodmod {env['nodmod_version']} from {env['nodmod_path']}"
                  + (f" (git {env['git_commit']}{', dirty' if env['git_dirty'] else ''})" if env['git_commit'] else ''))
            print(f"Python {env['python']} ({env['implementation']}) on {env['platform']}, {env['cpu_count']} CPUs")
            print(f"{mode}: median of {args.repeats} timed runs after {args.warmup} warmup, "
                  f"perf_counter_ns, gc disabled while timing, min {args.min_time * 1000:g} ms per run of "
                  f"set-up-free cases; memory: tracemalloc, {args.mem_runs} separate runs; seed {SEED}")
            if not cases:
                print("no cases match --filter")
                return 2
            report = run(args, cases, data, env)
        if args.json:
            with open(args.json, 'w') as handle:
                json.dump(report, handle, indent=1)
            print(f"results written to {args.json}")
        bad = any(r['status'] == 'error' or (r['status'] == 'ok' and not r['deterministic'])
                  for r in report['cases'].values())
        return 1 if bad else 0
    finally:
        if gc_was_enabled:
            gc.enable()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
