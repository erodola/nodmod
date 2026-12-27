"""Editable Graoumf Tracker songs, with table-based GTK and chunk-based GT2 layouts."""
from __future__ import annotations

import copy
import struct
from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

from . import _graoumf_codec as codec
from . import scaling
from ._effect_helpers import _effect_helper, _EffectHelpersMixin
from ._graoumf_instruments import GT2Envelope, GT2Instrument
from ._graoumf_patterns import _LoadedNote, effect_bytes
from ._graoumf_probe import (MAX_CELLS, MAX_ORDERS, MAX_PATTERNS, MAX_ROWS, MAX_SLOTS, check_gt2_timing,
                             inspect_gt2, inspect_gtk)
from ._graoumf_samples import _StereoSample
from ._sample_bank import _LoopTypeSamples
from ._song_util import _decode_padded, _index
from .effects import _unnamed_effect_command
from .playback import RULES, TimingSetup, row_cells
from .s3msong import S3MSong, _ScreamTrackerSong
from .types import FileSource, Pattern, S3MNote, S3MSample, Sample, normalize_loop_type

__all__ = ['GTKSong', 'GT2Song', 'GT2Instrument', 'GT2Envelope']
_SongT = TypeVar('_SongT', bound='_GraoumfSong')


def _commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
    return [(ch, effect[0], int(effect[1:], 16)) for ch, cell in row_cells(pat, row)
            if len(effect := cell.effect) == 3 and effect[0] in 'ABCST']


class _GraoumfSong(_ScreamTrackerSong[S3MNote]):
    """Common order, pattern and PCM editing. C-4 plays at the sample's base frequency."""

    MAX_SAMPLES = MAX_SLOTS
    _CELL_INSTRUMENT_MAX = MAX_SLOTS
    _MAX_SPEED = 255
    _MAX_ORDERS = MAX_ORDERS
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_SAMPLE_RATE = 65535
    _STORES_SAMPLE_FILENAME = False
    _S3M_LOOP_RULES = False
    _NOTE_SPECIALS = ()
    _EFFECT_LETTERS = 'ABCDEFGHJKLORSTVWX'
    _FIRST_EFFECT_COMMAND = 256  # Command bytes have a sparse, nonalphabetic assignment.
    _TIMING_RULES = replace(RULES['s3m'], decimal_break=False, shared_loop=False, break_limit_64=False)
    _SAMPLE_TUNING_FIELDS = ('c2spd', 'finetune')
    _ORDER_SKIP = 65534
    _ORDER_END = 65535
    set_volume = _EffectHelpersMixin.set_volume
    get_bpm = staticmethod(S3MSong.get_bpm)
    get_ticks_per_row = staticmethod(S3MSong.get_ticks_per_row)
    _header: bytes

    def __init__(self) -> None:
        super().__init__()
        self.songname = ''
        self._version = 4
        self.restart_position = 0
        self.initial_speed = 6
        self.initial_tempo = 125
        self._tail = b''
        self._channels(4)
        self.add_pattern()

    def _channels(self, count: int) -> None:
        self._n_channels = self._original_channels = count
        self.channel_panning = [2048] * count
        self.channel_volumes = [4096] * count

    @property
    def version(self) -> int:
        """Binary format version, preserved on save."""
        return self._version

    def copy(self: _SongT) -> _SongT:
        """Return a fully independent copy."""
        return copy.deepcopy(self)

    def set_songname(self, song_name: str) -> None:
        """Set the title (up to 32 bytes)."""
        if len(song_name) > 32:
            raise ValueError('Graoumf titles hold at most 32 characters.')
        self.songname = song_name

    def set_artist(self, artist_name: str) -> None:
        """Set the 160-byte author and short comment field."""
        if len(artist_name) > 160:
            raise ValueError('Graoumf author fields hold at most 160 characters.')
        self.artist = artist_name

    def _canonical_effect(self, effect: str) -> str:
        value = super()._canonical_effect(effect)
        if value:
            effect_bytes(value, self.file_extension == 'gtk')
        return value

    def _global_effect_kind(self, effect: object) -> str:
        # Also protect native master-level changes, pattern loops and sync
        # commands not represented by the playback simulation.
        text = self._effect_text(effect)
        code = _unnamed_effect_command(text[0]) if text else None
        if code is not None and (0x60 <= code <= 0x6F or code in (0xA0, 0xA1, 0xA6, 0xA7, 0xB1, 0xB9, 0xBE)):
            return text[0]
        return super()._global_effect_kind(effect)

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None) -> None:
        """Write pitch and instrument. Omitted effect and volume fields retain their original precision."""
        if self.file_extension == 'gtk' and self.version < 4 and volume not in (None, -1):
            raise ValueError('GTK versions before 4 have no volume column.')
        old = self.get_note_raw(sequence_idx, row, channel)
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)
        if isinstance(old, _LoadedNote):
            cell = self.get_note_raw(sequence_idx, row, channel)
            self._get_sequence_pattern(sequence_idx).data[channel][row] = _LoadedNote(
                cell.instrument_idx, cell.period, cell.effect, cell.volume, old._original)

    def _new_pattern(self) -> Pattern:
        rows = self.patterns[0].n_rows if self.file_extension == 'gtk' and self.patterns else 64
        return Pattern._from_cells(rows, self.n_channels, S3MNote, {})

    def add_pattern(self, n_rows: int = 64) -> int:
        """Append a pattern and order. GTK uses the song's common row count."""
        if self.file_extension == 'gtk' and self.patterns:
            rows = self.patterns[0].n_rows
            if n_rows not in (64, rows):
                raise ValueError('All GTK patterns have the same row count.')
            n_rows = rows
        n_rows = self._check_range('Graoumf rows', n_rows, 1, MAX_ROWS)
        self._check_new_pattern()
        idx = len(self.patterns)
        self.patterns.append(Pattern._from_cells(n_rows, self.n_channels, S3MNote, {}))
        self.pattern_seq.append(idx)
        self._sequence_changed()
        self._on_mutation()
        return idx

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize one GT2 pattern, or the shared GTK height when there is just one pattern."""
        n_rows = self._check_range('Graoumf rows', n_rows, 1, MAX_ROWS)
        pat = self._get_sequence_pattern(sequence_idx)
        if pat.n_rows == n_rows:
            return
        if self.file_extension == 'gtk' and len(self.patterns) > 1:
            raise ValueError('All GTK patterns have the same row count.')
        for column in pat.data:
            del column[n_rows:]
            column.extend(S3MNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._on_mutation()

    @property
    def n_channels(self) -> int:
        """Number of channels across all patterns."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def set_n_channels(self, n: int) -> None:
        """Resize all patterns, dropping or appending channels on the right."""
        n = self._check_range('Graoumf channel count', n, 1, self.MAX_CHANNELS)
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while n < self.n_channels:
            self.remove_channel(self.n_channels - 1)

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels."""
        if self.n_channels == self.MAX_CHANNELS:
            raise ValueError(f"{self._FORMAT_NAME} already has the maximum of {self.MAX_CHANNELS} channels.")
        count = self._check_range('added channels', count, 1, self.MAX_CHANNELS - self.n_channels)
        self._n_channels += count
        self.channel_panning.extend([2048] * count)
        self.channel_volumes.extend([4096] * count)
        for pat in self.patterns:
            self._resize_pattern_channels(pat, self.n_channels)
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from all patterns."""
        self._check_channel(channel)
        if self.n_channels == 1:
            raise ValueError('Cannot remove the last channel.')
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        for settings in (self.channel_panning, self.channel_volumes):
            settings.pop(channel)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for settings in (self.channel_panning, self.channel_volumes):
            settings[ch1], settings[ch2] = settings[ch2], settings[ch1]

    def _legacy_loop_sentinel(self, sample: S3MSample, start: int, length: int) -> bool:
        if not length or start + length > 2:
            return False
        header = vars(sample).get('_graoumf')
        modern = header[0] == 'SAM2' if header else self.version >= 6
        stride = (1 + sample.is_16bit) * (1 + sample.is_stereo)
        return not modern and (start + length) * stride <= 2

    def _check_loop_end(self, sample_idx: int, start: int, length: int) -> None:
        self._check_loop_ints(start, length)
        if self._legacy_loop_sentinel(self.get_sample(sample_idx), start, length):
            raise ValueError('A legacy Graoumf loop must end beyond byte two.')

    def _clear_clipped_loop(self, sample: S3MSample) -> None:
        if self._legacy_loop_sentinel(sample, sample.repeat_point, sample.repeat_len):
            sample.repeat_point = sample.repeat_len = 0
            self._sample_changed(sample)

    def _pcm_set(self, target: S3MSample) -> None:
        super()._pcm_set(target)
        self._clear_clipped_loop(target)

    def _sample_replaced(self, target: S3MSample) -> None:
        super()._sample_replaced(target)
        self._clear_clipped_loop(target)

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        rate = self._stored_rate(smp, sample_idx) or 8363
        return round(rate * 2 ** (max(-8, min(7, smp.finetune)) / 96))

    def _view_restart_position(self) -> int:
        return self.restart_position if 0 <= self.restart_position < len(self.pattern_seq) else 0

    def get_restart_position(self, raw: bool = False) -> int:
        """The order where playback resumes at the end of the sequence."""
        return self.restart_position if raw else self._view_restart_position()

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set a restart order. None restores the first order."""
        order = 0 if position is None else _index('restart position', position)
        if not 0 <= order < max(1, len(self.pattern_seq)):
            raise IndexError('Invalid Graoumf restart order.')
        self.restart_position = order
        self._on_mutation()

    def _sequence_changed(self) -> None:
        self.restart_position = self._view_restart_position()

    def _timing_setup(self) -> TimingSetup:
        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=list(self.patterns),
                           commands=_commands, tick_duration=self.get_tick_duration, speed=self.initial_speed,
                           tempo=self.initial_tempo, restart=self.get_restart_position())

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = '') -> None:
        """Read a path or a binary stream, leaving PCM lazy until a waveform is requested."""
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        inspect = inspect_gtk if self.file_extension == 'gtk' else inspect_gt2
        info = inspect(lambda i, n: data[i:i + n], len(data))
        loaded = type(self)()
        loaded._version = info.version
        loaded._channels(info.channels)
        loaded.pattern_seq = list(info.orders)
        loaded.restart_position = info.restart
        loaded.songname = info.title
        loaded._tail = data[info.end:]
        if isinstance(loaded, GTKSong):
            codec.load_gtk(loaded, data, info)
            if info.version < 4:
                loaded._VOLUMES = scaling._Volumes
            if info.version == 1:
                loaded._FIXED_SAMPLE_RATE = 8363
                loaded._SAMPLE_WIDTHS = (1,)
        elif isinstance(loaded, GT2Song):
            loaded._chunks = []
            codec.load_gt2(loaded, data, info)
        loaded._update_n_actual_samples()
        self.__dict__.clear()
        self.__dict__.update(loaded.__dict__)
        self._on_mutation()
        if verbose:
            print('done.')

    def _build_file(self) -> bytes:
        if not self.pattern_seq or not 1 <= len(self.patterns) <= MAX_PATTERNS:
            raise ValueError('Graoumf requires at least one order and 1–256 patterns.')
        self._check_order_count(len(self.pattern_seq))
        self._check_saved_orders(len(self.patterns) - 1)
        if any(p.n_channels != self.n_channels or not 1 <= p.n_rows <= MAX_ROWS for p in self.patterns):
            raise ValueError('Invalid Graoumf pattern dimensions.')
        if self.n_channels * sum(p.n_rows for p in self.patterns) > MAX_CELLS:
            raise ValueError('Graoumf pattern grid exceeds the supported cell count.')
        if not 0 <= self.restart_position <= 65535:
            raise ValueError('Invalid Graoumf restart position.')
        if isinstance(self, GTKSong):
            return codec.save_gtk(self)
        if not isinstance(self, GT2Song):
            raise TypeError('Expected a GT2 song.')
        check_gt2_timing(self.initial_speed, self.initial_tempo)
        return codec.save_gt2(self)


class GTKSong(_GraoumfSong):
    """Table-based GTK. Four channels, one blank pattern and v4 cells by default."""

    _FORMAT_NAME = 'GTK'
    _VOLUMES: type[scaling._Volumes] = scaling._ColumnAndEffectVolumes
    _NOTE_OCTAVES = (2, 6)
    GLOBAL_EFFECTS = frozenset({'A', 'T', 'B', 'C', 'SE', 'V'})

    def __init__(self) -> None:
        super().__init__()
        self._header = b'GTK\x04' + bytes(202)
        self._orders = bytes(512)
        self._sample_count = 0

    @property
    def file_extension(self) -> str:
        return 'gtk'

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set a forward loop in frames. A nonempty loop must end beyond byte two."""
        self._check_loop_end(sample_idx, start, length)
        super().set_sample_loop(sample_idx, start, length)

    def _first(self, command: str, fallback: int) -> int:
        if self.pattern_seq:
            for _, cell in row_cells(self.patterns[self.pattern_seq[0]], 0):
                if cell.effect.startswith(command):
                    fallback = int(cell.effect[1:], 16) or fallback
        return fallback

    def _sample_from_wav(self, path: str) -> S3MSample:
        scratch = type(self)()
        scratch._SAMPLE_WIDTHS = self._SAMPLE_WIDTHS
        scratch._FIXED_SAMPLE_RATE = self._FIXED_SAMPLE_RATE
        return scratch.get_sample(scratch.load_sample(path, 1))

    @property
    def default_speed(self) -> int:
        """Initial ticks per row including first-row commands."""
        return self._first('A', 6)

    @default_speed.setter
    def default_speed(self, value: int) -> None:
        self.set_default_speed(value)

    @property
    def default_tempo(self) -> int:
        """Initial BPM including first-row commands."""
        return self._first('T', 125)

    @default_tempo.setter
    def default_tempo(self, value: float) -> None:
        self.set_default_tempo(_index('tempo', value))

    def _first_slot(self, command: str) -> int:
        free = None
        for channel in reversed(range(self.n_channels)):
            text = self.get_note_raw(0, 0, channel).effect
            if text.startswith(command):
                return channel
            if not text:
                free = channel
        if free is None:
            raise ValueError('No free first-row effect column for this GTK setting.')
        return free

    def set_default_speed(self, speed: int) -> None:
        """Write a first-row speed command, in ticks per row."""
        self.set_speed(0, self._first_slot('A'), 0, speed)

    def set_default_tempo(self, bpm: int) -> None:
        """Write a first-row tempo command, in BPM."""
        self.set_tempo(0, self._first_slot('T'), 0, bpm)

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]) -> Callable[[], None] | None:
        from .scaling import scaled
        if any(cell.effect.startswith('T') for _, cell in row_cells(self.patterns[self.pattern_seq[0]], 0)):
            return None
        bpm = scaled(125, factor)
        if not 32 <= bpm <= 255:
            errors.append(f'GTK initial tempo would become {bpm} BPM (expected 32–255).')
            return None
        self._first_slot('T')
        return lambda: self.set_default_tempo(bpm)

    @_effect_helper
    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace') -> None:
        """Write or clear the v4 volume column. Use set_volume for the effect column."""
        if self.version < 4 and command is not None:
            raise ValueError('GTK versions before 4 have no volume column.')
        super().set_volume_column(sequence_idx, channel, row, command, value, if_occupied=if_occupied)


class _GT2Volumes(scaling._ColumnAndEffectVolumes):
    """Scale channel levels independently of the global gain stored on each sample."""

    SAMPLE_DEFAULTS = False
    DEFAULT_MAX = 256

    def key(self, instrument: int, period: str | None) -> int | None:
        if not period:
            return None
        slot, _, _ = self.song._resolve_sample(instrument, self.song._note_number(period))
        return slot or None

    def sample_of(self, key: int) -> GT2Instrument:
        # A missing instrument at the mapped sample number gives full gain.
        return self.song.get_instrument(key) if key <= len(self.song.instruments) else GT2Instrument()

    def default_as_cell(self, value: int) -> int:
        return (value + 2) // 4


class GT2Song(_LoopTypeSamples, _GraoumfSong):
    """Chunk-based GT2 with independent instrument and sample numbering."""

    _FORMAT_NAME = 'GT2'
    _VOLUMES = _GT2Volumes
    _STEREO_SAMPLES = True
    _CELL_INSTRUMENT_KIND = 'instrument'
    GLOBAL_EFFECTS = frozenset({'A', 'T', 'B', 'C', 'SE', 'V'})
    MAX_INSTRUMENTS = MAX_SLOTS
    uses_instruments = True

    def __init__(self) -> None:
        super().__init__()
        self.instruments: list[GT2Instrument] = []
        self.volume_envelopes: dict[int, GT2Envelope] = {}
        self.pitch_envelopes: dict[int, GT2Envelope] = {}
        self.panning_envelopes: dict[int, GT2Envelope] = {}
        # A deterministic valid day, month and year for newly authored modules.
        self._header = (b'GT2\x04' + struct.pack('>I', 244) + bytes(192) + struct.pack('>BBH', 1, 1, 2000)
                        + b'nodmod'.ljust(24) + struct.pack('>8H', 6, 125, 1280, 4, *self.channel_panning))
        self._chunks: list[tuple[bytes, int, bytes]] = [(b'SONG', 0, bytes(12)), (b'PATS', 0, bytes(12)),
                                                       (b'ORCH', 0, b'ORCH\0\0\0\x0a\0\0'),
                                                       (b'ENDC', 0, b'ENDC\0\0\0\x0c' + bytes(4))]

    @property
    def file_extension(self) -> str:
        return 'gt2'

    def _tracker_text(self) -> str:
        return _decode_padded(self._header[204:228])

    def _canonical_note(self, period: object) -> str:
        text = super()._canonical_note(period)
        if text == 'C-0':
            raise ValueError('GT2 pitch zero is the empty note. Use C#0 through B-9.')
        return text

    def _note_index_bounds(self) -> tuple[int, int]:
        return 1, 119

    def set_default_speed(self, speed: int) -> None:
        """Set the initial ticks per row (1–255)."""
        self.initial_speed = self._check_range('speed', speed, 1, 255)
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the initial tempo in BPM (32–255)."""
        self.initial_tempo = self._check_range('tempo', bpm, 32, 255)
        self._on_mutation()

    def _envelope_bank(self, tag: bytes) -> dict[int, GT2Envelope]:
        return {b'VENV': self.volume_envelopes, b'TENV': self.pitch_envelopes, b'PENV': self.panning_envelopes}[tag]

    def scale_volume(self, factor: float, *, sample: int | None = None, instrument: int | None = None,
                     channel: int | None = None) -> list[str]:
        """Scale one sample's global gain, or one channel's note volumes and slides."""
        if sample is None or channel is not None or instrument is not None:
            if instrument is not None and channel is None and sample is None:
                raise ValueError('GT2 gains follow mapped sample numbers. Give sample= or channel=.')
            return super().scale_volume(factor, sample=sample, instrument=instrument, channel=channel)
        factor = scaling.check_factor(factor, 'volume', allow_zero=True)
        level = self.get_sample(sample).volume * factor
        self.set_sample_volume(sample, scaling.scaled(min(64, level), 1))
        return ['Sample volume reached the maximum, 64.'] if level >= 64.5 else []

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False, right: bool = False):
        """Return a detached PCM plane. Pass right=True for the right channel of a stereo sample."""
        return self._get_pcm(self.get_sample(sample_idx), normalized, right)

    def get_instrument(self, instrument_idx: int) -> GT2Instrument:
        """Return a 1-based instrument, including any gaps below the last slot."""
        idx = _index('instrument index', instrument_idx)
        if not 1 <= idx <= len(self.instruments):
            raise IndexError('Invalid GT2 instrument number.')
        return self.instruments[idx - 1]

    def new_instrument(self, name: str = '', *, sample_idx: int = 0) -> int:
        """Append an instrument and map every key to one sample. Slot zero is silent."""
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError('GT2 stores at most 255 instruments.')
        if len(name) > 28:
            raise ValueError('GT2 instrument names hold at most 28 characters.')
        slot = self._check_range('sample slot', sample_idx, 0, self.MAX_SAMPLES)
        self.instruments.append(GT2Instrument(name, keyboard=[(0, slot)] * 128))
        self._on_mutation()
        return len(self.instruments)

    def remove_instrument(self, instrument_idx: int) -> None:
        """Clear an instrument while preserving the numbers of all other instruments."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = GT2Instrument()
        self._on_mutation()

    def _resolve_sample(self, instrument_idx: int, note: int) -> tuple[int, int, float]:
        if not 1 <= instrument_idx <= len(self.instruments) or not 0 <= note < 128:
            return 0, note, 0.0
        inst = self.instruments[instrument_idx - 1]
        transpose, slot = inst.keyboard[note]
        return slot, note + transpose, self._gain(slot) / 256

    def set_sample_loop(self, sample_idx: int, start: int, length: int, loop_type: int | str = 'forward') -> None:
        """Set a forward or ping-pong loop in frames. Legacy loops must end beyond byte two."""
        if normalize_loop_type(loop_type) != Sample.LOOP_NONE:
            self._check_loop_end(sample_idx, start, length)
        super().set_sample_loop(sample_idx, start, length, loop_type)

    def _compatible_sample(self, target: Sample, source: object) -> bool:
        # A loaded stereo slot defers decoding both planes. All slots share
        # the same PCM, loop and tuning fields once materialized.
        return type(source) in (S3MSample, _StereoSample)

    def _volume_nodes(self, number: int) -> list[tuple[int, int]]:
        if not 1 <= number <= len(self.instruments):
            return []
        inst = self.instruments[number - 1]
        if not inst.volume_envelope:
            return []
        # Bound the tick expansion used by the event walker independently
        # of the compact native representation.
        if not inst.volume_points or inst.volume_points[-1][0] > 4096:
            return []
        return [(tick, (gain + 32) // 64) for tick, gain in inst.volume_points]

    def _gain(self, slot: int) -> int:
        # The gain belongs to the instrument at the *sample's* number,
        # even when another instrument mapped the key to that sample.
        return self.instruments[slot - 1].volume if 1 <= slot <= len(self.instruments) else 256

    def _note_numbers_used(self, highest: int) -> list[int]:
        direct = super()._note_numbers_used(highest)
        gains = {slot for i in direct for _, slot in self.instruments[i - 1].keyboard if 1 <= slot <= highest}
        return sorted(gains.union(direct))

    def _remove_unused_sounds(self) -> None:
        self.remove_unused_instruments()
        self.remove_unused_samples()

    def _restore_gains(self, gains: dict[int, int]) -> None:
        for slot, gain in gains.items():
            if slot > len(self.instruments):
                if gain == 256:
                    continue
                self.instruments.extend(GT2Instrument() for _ in range(slot - len(self.instruments)))
            self.instruments[slot - 1].volume = gain

    def remove_unused_instruments(self) -> dict[int, int]:
        """Pack named instruments and rewrite notes, preserving gains at mapped sample slots."""
        used = super()._note_numbers_used(len(self.instruments))
        gains = {slot: self._gain(slot) for i in used for _, slot in self.instruments[i - 1].keyboard if slot}
        self.instruments, mapping = self._compact_note_slots(self.instruments, used)
        self._renumber_notes(mapping)
        self._restore_gains(gains)
        self._on_mutation()
        return mapping

    def get_used_instruments(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]:
        """Instrument numbers named by cells, optionally including instrument memory."""
        return super().get_used_samples(scope=scope, order=order, resolved=resolved)

    def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted', resolved: bool = True) -> list[int]:
        """Sample numbers played through the instrument keyboard maps."""
        self._validate_used_resource_args(scope, order)
        used: dict[int, None] = {}
        for inst, period in self._memory_instrument_notes(scope, resolved):
            if period:
                slot, _, _ = self._resolve_sample(inst, self._note_number(period))
                if slot:
                    used[slot] = None
        return self._finalize_used_values(list(used), order)

    def remove_unused_samples(self) -> dict[int, int]:
        """Pack samples used by any keyboard, updating sample numbers without moving instruments."""
        used = sorted({slot for inst in self.instruments for _, slot in inst.keyboard if slot})
        gains = {new: self._gain(slot) for new, slot in enumerate(used, 1)}
        self.samples, mapping = self._compact_note_slots(self.samples, used, self._SAMPLE_CLASS)
        self._restore_gains(gains)
        for inst in self.instruments:
            inst.keyboard = [(transpose, mapping.get(slot, 0)) for transpose, slot in inst.keyboard]
        self._update_n_actual_samples()
        self._on_mutation()
        return mapping
