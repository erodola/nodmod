"""ProTracker Studio and MASI modules with independent song order programs."""
from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TypeVar

from . import _psm_effects as effects
from ._psm_chunks import write_chunks
from ._psm_legacy import read_legacy, write_legacy
from ._psm_patterns import read_pattern
from ._psm_probe import MAX_CELLS, MAX_CHANNELS, MAX_ORDERS, MAX_PATTERNS, MAX_SAMPLES, MAX_SEQUENCES, inspect
from ._psm_samples import read_sample
from ._psm_sequences import PSMSequence, new_sequence, read_sequence
from ._sequences import _MultiSequenceMixin, sequence_attribute
from ._song_util import _index
from .playback import RULES, TimingSetup, row_cells
from .s3msong import S3MSong, _ScreamTrackerSong
from .song import Song
from .types import FileSource, Pattern, S3MNote, S3MSample, Sample

__all__ = ['PSMSong', 'PSMSequence']

_PSM = TypeVar('_PSM', bound='PSMSong')


class PSMSong(_MultiSequenceMixin, _ScreamTrackerSong[S3MNote]):
    """A PSM module. Choose dialect 'file' (default), 'sinaria' or 'old' for PSM16.

    Each native song has its own orders, speed, tempo, restart and channel settings.
    Patterns and 8-bit mono samples are shared. Use select_sequence to choose the
    active song, and detach_pattern to isolate an occurrence before editing.
    Notes use C-4 for the sample's base rate. The effect column uses letter
    commands such as A06 (speed), T7D (tempo), B00 (jump) and C00 (break).
    """

    _FORMAT_NAME = 'PSM'
    _SEQUENCE_CLASS = PSMSequence
    _MAX_SEQUENCE_NAME = 9
    _MAX_SEQUENCES = MAX_SEQUENCES
    MAX_CHANNELS = MAX_CHANNELS
    MAX_SAMPLES = MAX_SAMPLES
    _CELL_INSTRUMENT_MAX = MAX_SAMPLES
    _SAMPLE_WIDTHS = (1,)
    _MAX_SAMPLE_RATE = 65535
    _S3M_LOOP_RULES = False
    _TIMING_RULES = RULES['s3m']
    _EFFECT_LETTERS = 'ABCDEFGHJKLOQRST'
    _UNNAMED_EFFECTS = False
    GLOBAL_EFFECTS = frozenset({'A', 'B', 'C', 'T', 'SB', 'SE'})
    _ORDER_SKIP = 65534
    _ORDER_END = 65535
    sequences: list[PSMSequence]
    initial_speed = sequence_attribute('initial_speed', 'Initial ticks per row in the selected song.')
    initial_tempo = sequence_attribute('initial_tempo', 'Initial tempo in BPM in the selected song.')
    restart_position = sequence_attribute('restart_position', 'Order to restart the selected song from.')
    get_bpm = staticmethod(S3MSong.get_bpm)
    get_ticks_per_row = staticmethod(S3MSong.get_ticks_per_row)

    def __init__(self, *, dialect: str = 'file') -> None:
        super().__init__()
        self._configure(dialect)
        self._n_channels = self._original_channels = 4
        self.songname = ''
        self.sequences = [new_sequence('' if dialect == 'old' else 'MAINSONG', 4, legacy=dialect == 'old')]
        self._current_sequence = 0
        self._pattern_ids: list[bytes] = []
        self._sample_slots: list[int] = []
        self._populated: set[int] = set()
        self._chunks = [(b'SDFT', b'MAINSONG')]
        self._legacy_source = b''
        self.add_pattern()

    def _configure(self, dialect: str) -> None:
        if dialect not in ('old', 'file', 'sinaria'):
            raise ValueError("PSM dialect must be 'file', 'sinaria' or 'old'.")
        self._dialect = dialect
        self._MAX_ORDERS = 256 if dialect == 'old' else MAX_ORDERS
        self._MAX_PATTERNS = 255 if dialect == 'old' else MAX_PATTERNS
        self._MAX_SAMPLE_NAME = 24 if dialect == 'old' else 33
        self._NOTE_SPECIALS = () if dialect == 'old' else ('off',)

    @property
    def dialect(self) -> str:
        """Native layout, retained on save."""
        return self._dialect

    @property
    def file_extension(self) -> str:
        return 'psm'

    def copy(self: _PSM) -> _PSM:
        """An independently editable copy of all sequences and shared resources."""
        return copy.deepcopy(self)

    def _tracker_text(self) -> str:
        return {'old': 'ProTracker Studio 16', 'file': 'MASI', 'sinaria': 'MASI (Sinaria)'}[self.dialect]

    def _new_sequence(self, name: str) -> PSMSequence:
        return new_sequence(name, self.n_channels)

    def _check_can_add_sequence(self) -> None:
        if self.dialect == 'old':
            raise ValueError('PSM16 stores only one sequence.')

    def _check_can_name_sequence(self, name: str) -> None:
        if name and self.dialect == 'old':
            raise ValueError('PSM16 stores no sequence name.')

    def _sequence_orders(self, seq: PSMSequence) -> list[int]:
        return seq.pattern_seq.copy()

    def _sequence_changed(self) -> None:
        self.restart_position = self._view_restart_position() or 0
        self.sequences[self.current_sequence].order_list_raw = self.pattern_seq.copy()

    def _sequence_fields(self, seq: PSMSequence) -> dict[str, object]:
        return {key: value for key, value in vars(seq).items() if not key.startswith('_')} | {
            'order_list_raw': self._sequence_orders(seq)}

    def set_songname(self, song_name: str) -> None:
        """Set the module title (59 bytes in PSM16, up to 256 here in FILE)."""
        limit = 59 if self.dialect == 'old' else 256
        if len(song_name) > limit:
            raise ValueError(f'PSM title exceeds {limit} characters.')
        self.songname = song_name

    @staticmethod
    def _sample_can_be_16bit(sample: Sample) -> bool:
        return False

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        return self._stored_rate(smp, sample_idx) or 8363

    def _check_same_format(self, src: Song, method: str) -> None:
        super()._check_same_format(src, method)
        if (isinstance(src, PSMSong) and src.dialect != self.dialect
                and method in ('copy_pattern_from', 'concatenate_songs')):
            raise TypeError(f"{method} requires the same PSM dialect. The pitch and effect encodings differ.")

    def _stored_sample(self, smp: S3MSample, what: str) -> S3MSample:
        self._check_sample_name(smp.name)
        if len(smp.filename) > (13 if self.dialect == 'old' else 8):
            raise ValueError(f"{what} filename is too long for this PSM dialect.")
        return smp

    def _store_sample(self, sample: S3MSample, sample_idx: int | None) -> int:
        if self.dialect != 'old':
            sample.filename = sample.filename[:8]
        return super()._store_sample(sample, sample_idx)

    def _canonical_effect(self, effect: str) -> str:
        value = super()._canonical_effect(effect)
        if value:
            effects.encode(value, self.dialect)
        return value

    def _note_index_bounds(self) -> tuple[int, int]:
        if self.dialect == 'file':
            return 0, 96
        return 23, 107 if self.dialect == 'sinaria' else 119

    def _canonical_note(self, period: object) -> str:
        value = super()._canonical_note(period)
        low, high = self._note_index_bounds()
        if value and value != 'off' and not low <= self._note_number(value) <= high:
            raise ValueError(f'Invalid PSM {self.dialect} note {period!r}.')
        return value

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int,
                 period: str, effect: str | None = None, volume: int | None = None) -> None:
        """Set a note and optional effect and volume. PSM16 stores the sample only alongside a pitch."""
        if self.dialect == 'old' and instrument_idx and not period:
            raise ValueError('PSM16 stores a sample number only with a note.')
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    def _check_rows(self, n: int) -> None:
        self._check_range('PSM row count', n, 1, 64 if self.dialect == 'old' else 1024)

    def add_pattern(self, n_rows: int = 64) -> int:
        """Append a blank pattern to the pool and selected order list."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        index = len(self.patterns)
        self.patterns.append(Pattern._from_cells(n_rows, self.n_channels, S3MNote, {}))
        self.pattern_seq.append(index)
        self._sequence_changed()
        self._on_mutation()
        return index

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the height of the pattern at an order. All its occurrences change."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return
        for column in pat.data:
            del column[n_rows:]
            column.extend(S3MNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._on_mutation()

    @property
    def n_channels(self) -> int:
        """Number of channels in the pattern pool."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def set_n_channels(self, n: int) -> None:
        """Resize all patterns and every sequence's channel settings."""
        self._check_range('PSM channel count', n, 1, self.MAX_CHANNELS)
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while n < self.n_channels:
            self.remove_channel(self.n_channels - 1)

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to all patterns."""
        self._check_range('PSM added channels', count, 1, self.MAX_CHANNELS - self.n_channels)
        self._n_channels += count
        for seq in self.sequences:
            for _ in range(count):
                seq._append_channel(legacy=self.dialect == 'old')
        for pat in self.patterns:
            self._resize_pattern_channels(pat, self.n_channels)
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove one channel throughout all sequences."""
        self._check_channel(channel)
        if self.n_channels == 1:
            raise ValueError('Cannot remove the last channel.')
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        for seq in self.sequences:
            for settings in (seq.panning, seq.pan_modes, seq.channel_volumes):
                settings.pop(channel)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for seq in self.sequences:
            for settings in (seq.panning, seq.pan_modes, seq.channel_volumes):
                settings[ch1], settings[ch2] = settings[ch2], settings[ch1]

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Initial pan, 0 (left) to 255 (right), quantized to 16 positions in PSM16."""
        self._check_channel(channel)
        pan = self._check_range('PSM panning', panning, 0, 255)
        seq = self.sequences[self.current_sequence]
        seq.panning[channel] = round(pan / 17) * 17 if self.dialect == 'old' else pan
        seq.pan_modes[channel] = 0
        self._on_mutation()

    def get_default_channel_panning(self, channel: int) -> int:
        """Initial pan in the selected song. Center and surround return 128."""
        self._check_channel(channel)
        seq = self.sequences[self.current_sequence]
        return seq.panning[channel] if not seq.pan_modes[channel] else 128

    def set_default_speed(self, speed: int) -> None:
        """Set the selected sequence's ticks per row (1–255)."""
        self.initial_speed = self._check_range('speed', speed, 1, 255)
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the selected sequence's tempo in BPM (32–255)."""
        self.initial_tempo = self._check_range('tempo', bpm, 32, 255)
        self._on_mutation()

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]) -> Callable[[], None] | None:
        """Scale all initial tempos together with the shared pattern commands."""
        from .scaling import scaled

        tempos = [scaled(seq.initial_tempo, factor) for seq in self.sequences]
        for i, tempo in enumerate(tempos):
            if not 32 <= tempo <= 255:
                errors.append(f"sequence {i}'s starting tempo would become {tempo} (expected 32-255)")
                return None

        def apply() -> None:
            for seq, tempo in zip(self.sequences, tempos):
                seq.initial_tempo = tempo
        return apply

    def get_restart_position(self, raw: bool = False) -> int | None:
        """Return the selected sequence's restart order, or None in PSM16."""
        if self.dialect == 'old':
            return None
        return self.restart_position if raw else self._view_restart_position()

    def _view_restart_position(self) -> int | None:
        if self.dialect == 'old':
            return None
        return self.restart_position if 0 <= self.restart_position < len(self.pattern_seq) else 0

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the selected sequence's restart order, with None meaning zero."""
        order = 0 if position is None else _index('restart position', position)
        if not 0 <= order < max(1, len(self.pattern_seq)):
            raise IndexError('Invalid PSM restart position.')
        if order and self.dialect == 'old':
            raise ValueError('PSM16 always restarts at the first order.')
        self.restart_position = order
        self._on_mutation()

    def _timing_setup(self, sequence: PSMSequence | None = None) -> TimingSetup:
        seq = sequence if sequence is not None else self.sequences[self.current_sequence]

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            return [(ch, effect[0], int(effect[1:], 16)) for ch, cell in row_cells(pat, row)
                    if len(effect := cell.effect) == 3 and effect[0] in 'ABCST']

        return TimingSetup(rules=self._timing_rules(), orders=list(seq.pattern_seq),
                           patterns=list(self.patterns), commands=commands, tick_duration=self.get_tick_duration,
                           speed=seq.initial_speed, tempo=seq.initial_tempo, restart=seq.restart_position)

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = '') -> None:
        """Load a native PSM from a path or readable binary stream."""
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        layout = inspect(lambda i, n: data[i:i + n], len(data))
        loaded = type(self)(dialect=layout.dialect)
        loaded._n_channels = loaded._original_channels = layout.channels
        loaded.songname = layout.title
        loaded.patterns = [read_pattern(block.body(data), layout.dialect, layout.channels)
                           for block in layout.patterns.values()]
        loaded._sample_slots = list(layout.samples)
        for slot, block in layout.samples.items():
            smp = read_sample(data, block, layout.dialect)
            loaded.samples[slot - 1] = smp
            if smp.length:
                loaded._populated.add(slot)
        loaded._update_n_actual_samples()
        if layout.dialect == 'old':
            loaded._legacy_source = data
            loaded.sequences = [read_legacy(data, layout)]
        else:
            wide = layout.dialect == 'sinaria'
            indices = {number: i for i, number in enumerate(layout.patterns)}
            loaded._pattern_ids = [data[block.start + 4:block.start + (12 if wide else 8)]
                                   for block in layout.patterns.values()]
            loaded._chunks = [(b.tag, b'' if b.tag in (b'PBOD', b'SONG', b'DSMP') else b.body(data))
                              for b in layout.chunks]
            loaded.sequences = [read_sequence(b.body(data), layout.channels, wide, indices) for b in layout.songs]
        self.__dict__.clear()
        self.__dict__.update(loaded.__dict__)
        self._on_mutation()
        if verbose:
            print('done.')

    def _build_file(self) -> bytes:
        self._refuse_stereo_samples()
        if not self.patterns or not self.sequences:
            raise ValueError('PSM requires a pattern and a sequence.')
        if self.n_channels * sum(p.n_rows for p in self.patterns) > MAX_CELLS:
            raise ValueError('PSM pattern grid exceeds the supported cell count.')
        for i, seq in enumerate(self.sequences):
            if not seq.pattern_seq:
                raise ValueError(f'PSM sequence {i} has no orders.')
            self._check_order_count(len(seq.pattern_seq))
            self._check_saved_orders(len(self.patterns) - 1, orders=seq.pattern_seq, where=f'Sequence {i}, ')
        return write_legacy(self) if self.dialect == 'old' else write_chunks(self)
