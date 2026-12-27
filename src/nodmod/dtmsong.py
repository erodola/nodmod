"""Digital Tracker and Digital Home Studio PCM modules (.dtm)."""
from __future__ import annotations

import copy
import struct
from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

from . import _dtm_patterns, _dtm_probe, _dtm_samples, scaling
from ._dtm_samples import DTMSample
from ._effect_helpers import _EffectHelpersMixin, _effect_helper
from ._song_util import _check_field, _index, _stored_text
from .pcm import pcm_to_floats
from .playback import RULES, TimingSetup, is_blank, row_cells
from .s3msong import _channel_pcm, _ScreamTrackerSong
from .song import Song
from .types import FileSource, Pattern, S3MNote, S3MSample, Sample

__all__ = ['DTMSong', 'DTMSample']

_SongT = TypeVar('_SongT', bound='DTMSong')


def _chunk(tag: bytes, body: bytes) -> bytes:
    return tag + struct.pack('>I', len(body)) + body


def _commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
    return [(ch, cell.effect[0], int(cell.effect[1:], 16)) for ch, cell in row_cells(pat, row)
            if len(cell.effect) == 3 and cell.effect[0] in 'BDEF']


class _DTMVolumes(scaling._ColumnAndEffectVolumes):
    """Cxx spans 0–64 in every version. The numeric column has a narrower range."""

    def __init__(self, song: DTMSong) -> None:
        super().__init__(song)
        self.low, self.high = (1, 64) if song.version == '2.06' else (0, 62)
        self.clipped = 0

    def write(self, note: S3MNote, where: str, value: int) -> None:
        if where == 'column' and not self.low <= value <= self.high:
            self.clipped += 1
            value = max(self.low, min(value, self.high))
        super().write(note, where, value)

    def extra_notes(self) -> list[str]:
        if not self.clipped:
            return []
        return [f"Limited {self.clipped} volume column values to {self.low}–{self.high}."]


class DTMSong(_ScreamTrackerSong[S3MNote]):
    """An editable DTM song with 63 sample slots and up to 32 channels.

    The version selects the pattern encoding, '2.04' by default. 'legacy'
    uses periods and '2.06' stores a stream of timed events per channel.
    Loading a file adopts its version. C-4 plays at the sample's base rate.
    F01–F1F set ticks per row and F20–FFF set BPM.
    """

    _FORMAT_NAME = 'DTM'
    MAX_SAMPLES = _dtm_probe.MAX_SLOTS
    MAX_CHANNELS = _dtm_probe.MAX_CHANNELS
    MAX_PATTERNS = _dtm_probe.MAX_PATTERNS
    MAX_ORDERS = _dtm_probe.MAX_ORDERS
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SPEED = 31
    _MAX_SAMPLE_NAME = 22
    _STORES_SAMPLE_FILENAME = False
    _S3M_LOOP_RULES = False
    _SAMPLE_LOOP_ABOVE = 1
    _SAMPLE_CLASS = DTMSample
    _STEREO_SAMPLES = True
    _CELL_INSTRUMENT_MAX = MAX_SAMPLES
    _NOTE_OCTAVES = (0, 8)
    _NOTE_SPECIALS: tuple[str, ...] = ()
    _EFFECT_LETTERS = _dtm_patterns.COMMANDS
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _EFFECT_EXAMPLE = 'F06'
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'E6', 'EE', 'F'})
    _VOLUMES: type[scaling._Volumes] = _DTMVolumes
    _TIMING_RULES = replace(RULES['mtm'], exclusive_loops=False, loop_target_reset=True)
    _DIFF_PRIVATE = {**_ScreamTrackerSong._DIFF_PRIVATE, '_tempo': 'default_tempo'}

    @property
    def initial_tempo(self) -> int:
        """Whole BPM stored in the main header. Assigning resets the fraction."""
        return int(self._tempo)

    @initial_tempo.setter
    def initial_tempo(self, bpm: int) -> None:
        self._tempo = float(self._check_range('tempo', bpm, 32, 255))

    @property
    def default_tempo(self) -> float:
        """Initial BPM, including the fractional field in the SV19 extension."""
        return self._tempo

    @default_tempo.setter
    def default_tempo(self, bpm: float) -> None:
        if not 32 <= bpm < 256:
            raise ValueError("DTM initial tempo must be at least 32 and below 256 BPM.")
        if bpm % 1 and not self._has_fractional_tempo():
            raise ValueError("Fractional BPM requires a DTM SV19 extension.")
        self._tempo = int(bpm * 2**32) / 2**32

    def _has_fractional_tempo(self) -> bool:
        return any(tag == b'SV19' and len(body) >= 6 for tag, _, body in self._chunks)

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]) -> Callable[[], None] | None:
        if not self._has_fractional_tempo():
            return super()._scaled_initial_tempo(factor, errors, notes)
        new = self.default_tempo * factor
        if not 32 <= new < 256:
            errors.append(f"the starting tempo {self.default_tempo:g} would become {new:g} (expected 32 to below 256)")
            return None
        return lambda: setattr(self, 'default_tempo', new)

    def __init__(self, *, version: str = '2.04') -> None:
        if version not in _dtm_probe.VERSIONS.values():
            raise ValueError("DTM version must be 'legacy', '2.04' or '2.06'.")
        super().__init__()
        self._version = version
        if version == 'legacy':
            self._NOTE_OCTAVES = (1, 7)
            self._VOLUMES = scaling._Volumes
        elif version == '2.06':
            self._NOTE_SPECIALS = ('off',)
            self._EFFECT_LETTERS = _dtm_patterns.EXTENDED
            self._EFFECT_COMMANDS_TEXT = '0-F, G, H, P, R, T, Y or an unnamed command'
            self.GLOBAL_EFFECTS = self.GLOBAL_EFFECTS | {'G', 'H'}
        self.songname = ''
        self.initial_speed = 6
        self.initial_tempo = 125
        self.restart_position = 0
        self._common_rate = 0
        self._n_channels = 4
        self.samples = [DTMSample() for _ in range(self.MAX_SAMPLES)]
        self._slots: list[int] = []
        self._chunks: list[tuple[bytes, int, bytes]] = []
        self.add_pattern()

    @property
    def version(self) -> str:
        """Pattern layout, 'legacy', '2.04' or '2.06'."""
        return self._version

    @property
    def file_extension(self) -> str:
        """The module suffix without its leading dot."""
        return 'dtm'

    @property
    def _effect_format(self) -> str:
        return 'dtm206' if self.version == '2.06' else 'dtm'

    def _tracker_text(self) -> str:
        return 'Digital Home Studio' if self.version == '2.06' else 'Digital Tracker'

    def copy(self: _SongT) -> _SongT:
        """Return a fully independent copy."""
        return copy.deepcopy(self)

    def set_songname(self, song_name: str) -> None:
        """Set the title (up to 128 Latin-1 bytes)."""
        if len(song_name) > 128:
            raise ValueError("A DTM title occupies at most 128 bytes.")
        self.songname = song_name

    @property
    def n_channels(self) -> int:
        """Number of channels in each pattern."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def set_n_channels(self, n: int) -> None:
        """Pad or trim all patterns at the right edge."""
        n = self._check_range('channels', n, 1, self.MAX_CHANNELS)
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while n < self.n_channels:
            self.remove_channel(self.n_channels - 1)

    def add_channel(self, count: int = 1) -> None:
        """Add empty channels at the right edge."""
        if self.n_channels == self.MAX_CHANNELS:
            raise ValueError(f"DTM already has the maximum of {self.MAX_CHANNELS} channels.")
        count = self._check_range('new channels', count, 1, self.MAX_CHANNELS - self.n_channels)
        n = self.n_channels + count
        for pat in self.patterns:
            self._resize_pattern_channels(pat, n)
        self._n_channels = n
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Delete a channel in every pattern."""
        self._check_channel(channel)
        if self.n_channels == 1:
            raise ValueError("Cannot remove the last DTM channel.")
        for pat in self.patterns:
            columns = _dtm_patterns.source_columns(pat)
            del columns[channel]
            vars(pat)['_dtm_columns'] = tuple(columns)
            del pat.data[channel]
            pat.n_channels -= 1
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for pat in self.patterns:
            columns = _dtm_patterns.source_columns(pat)
            columns[ch1], columns[ch2] = columns[ch2], columns[ch1]
            vars(pat)['_dtm_columns'] = tuple(columns)

    def copy_channel_data(self, src_sequence_idx: int, src_channel: int, dst_sequence_idx: int,
                          dst_channel: int) -> None:
        """Copy the note grid together with raw pitch and sub-row timing information."""
        super().copy_channel_data(src_sequence_idx, src_channel, dst_sequence_idx, dst_channel)
        src = self._get_sequence_pattern(src_sequence_idx)
        dst = self._get_sequence_pattern(dst_sequence_idx)
        if src is dst and src_channel == dst_channel:
            return
        columns = _dtm_patterns.source_columns(dst)
        columns[dst_channel] = _dtm_patterns.source_columns(src)[src_channel]
        vars(dst)['_dtm_columns'] = tuple(columns)

    def _check_same_format(self, src: Song, method: str) -> None:
        super()._check_same_format(src, method)
        if (isinstance(src, DTMSong) and src.version != self.version
                and method in ('copy_pattern_from', 'concatenate_songs')):
            raise TypeError(f"{method} requires the same DTM pattern layout.")

    def add_pattern(self, n_rows: int = 64) -> int:
        """Append a pattern and add it to the order list."""
        rows = self._check_range('rows', n_rows, 1, _dtm_probe.MAX_ROWS)
        self._check_new_pattern()
        self.patterns.append(Pattern._from_cells(rows, self.n_channels, S3MNote, {}))
        self.pattern_seq.append(len(self.patterns) - 1)
        self._on_mutation()
        return len(self.patterns) - 1

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize the pattern at this order, preserving the rows still in range."""
        rows = self._check_range('rows', n_rows, 1, _dtm_probe.MAX_ROWS)
        pat = self._get_sequence_pattern(sequence_idx)
        if pat.n_rows == rows:
            return
        for column in pat.data:
            del column[rows:]
            column.extend(S3MNote() for _ in range(rows - len(column)))
        pat.n_rows = rows
        self._own_pattern(pat)
        self._on_mutation()

    def _canonical_note(self, period: object) -> str:
        try:
            pitch = super()._canonical_note(period)
        except ValueError:
            if self.version == 'legacy':
                raise
            allowed = "C-0 through D-8" if self.version == '2.04' else "C#0 through B-8 or 'off'"
            raise ValueError(f"Invalid DTM {self.version} note {period!r}. Use {allowed}, or '' for none.") from None
        if self.version == '2.06' and pitch == 'C-0':
            raise ValueError("DTM 2.06 reserves pitch zero. The lowest note is C#0.")
        if self.version == '2.04' and pitch and self._note_number(pitch) > 98:
            raise ValueError("The highest DTM 2.04 note is D-8.")
        return pitch

    def _check_volume(self, value: int) -> int:
        volume = self._cell_volume(value)
        if volume == -1:
            return volume
        if self.version == 'legacy':
            raise ValueError("Legacy DTM has no volume column. Use set_volume for a Cxx effect.")
        lo, hi = (1, 64) if self.version == '2.06' else (0, 62)
        return self._check_range('volume', volume, lo, hi)

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None) -> None:
        """Write a note. Omitted effect and volume keep the existing columns.

        The volume column takes 0–62 in 2.04 and 1–64 in 2.06. Pass -1 to
        clear it. All versions accept C00–C40 in the effect column.
        """
        if volume is not None:
            volume = self._check_volume(volume)
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    set_volume = _EffectHelpersMixin.set_volume

    @_effect_helper
    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace') -> None:
        """Write 'volume' or clear with None. Legacy DTM has no volume column."""
        if command == 'volume':
            self._check_volume(value)
        super().set_volume_column(sequence_idx, channel, row, command, value, if_occupied=if_occupied)

    def _stored_sample(self, smp: S3MSample, what: str) -> DTMSample:
        if not isinstance(smp, S3MSample) or smp.is_adlib:
            raise ValueError(f"{what} must be a PCM instrument.")
        self._check_sample_name(smp.name)
        if isinstance(smp, DTMSample):
            return smp
        sample = DTMSample()
        sample.__dict__.update((k, v) for k, v in vars(smp).items() if k != 'waveform_right')
        sample.waveform_right = smp.waveform_right
        return sample

    def _store_sample(self, sample: S3MSample, sample_idx: int | None) -> int:
        return super()._store_sample(self._stored_sample(sample, 'The sample'), sample_idx)

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        rate = self._stored_rate(smp, sample_idx) or 8363
        eighths = ((smp.finetune + 8) % 16) - 8
        return round(rate * 2 ** (eighths / 96))

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False, right: bool = False):
        """Return a copy of the signed PCM, optionally the right channel or normalized floats."""
        sample = self.get_sample(sample_idx)
        data = sample.waveform_right if right else sample.waveform
        if right and (data is None or not sample.is_stereo):
            raise ValueError("This sample is mono and has no right channel.")
        values = _channel_pcm(data, sample.is_16bit, f"Sample {sample_idx}")
        return pcm_to_floats(values) if normalized else values

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set a forward loop in frames (at least two), or disable it with length zero."""
        self._check_loop_ints(start, length)
        sample = self.get_sample(sample_idx)
        if start < 0 or length < 0 or length == 1 or start + length > sample.length:
            raise ValueError(f"DTM sample {sample_idx} needs a loop of at least two frames inside the sample.")
        sample.repeat_point, sample.repeat_len = (int(start), int(length)) if length else (0, 0)
        self._on_mutation()

    def _sample_changed(self, sample: Sample) -> None:
        if sample.repeat_len < 2:
            sample.repeat_point = sample.repeat_len = 0

    def validate_sample_loop(self, sample_idx: int) -> None:
        """Require at least two frames for an enabled loop."""
        super().validate_sample_loop(sample_idx)
        if self.get_sample(sample_idx).repeat_len == 1:
            raise ValueError("A DTM loop needs at least two frames.")

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Clamp loops to sample bounds and disable loops shorter than two frames."""
        super().sanitize_samples(mode=mode)
        changed = False
        for sample in self.samples:
            if sample.repeat_len < 2 and (sample.repeat_len or sample.repeat_point):
                self._sample_changed(sample)
                changed = True
        if changed:
            self._on_mutation()

    def set_default_speed(self, speed: int) -> None:
        """Set the initial number of ticks per row."""
        self.initial_speed = self._check_range('speed', speed, 1, self._MAX_SPEED)
        self._on_mutation()

    def set_default_tempo(self, bpm: float) -> None:
        """Set the initial tempo in BPM. Files with an SV19 extension support fractional BPM."""
        self.default_tempo = bpm
        self._on_mutation()

    def _sequence_changed(self) -> None:
        if self.restart_position >= len(self.pattern_seq):
            self.restart_position = 0

    def _view_restart_position(self) -> int:
        return self.get_restart_position()

    def get_restart_position(self, raw: bool = False) -> int:
        """Return the restart order. Out-of-range stored values play from order zero."""
        if raw or 0 <= self.restart_position < len(self.pattern_seq):
            return self.restart_position
        return 0

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Choose the order to restart at. None restores zero."""
        order = 0 if position is None else _index('restart position', position)
        if not 0 <= order < (65536 if raw else len(self.pattern_seq)):
            raise IndexError("Invalid DTM restart order.")
        self.restart_position = order
        self._on_mutation()

    def _timing_setup(self) -> TimingSetup:
        return TimingSetup(rules=self._timing_rules(), orders=self.pattern_seq, patterns=self.patterns,
                           commands=_commands, tick_duration=self.get_tick_duration, speed=self.initial_speed,
                           tempo=self.default_tempo, restart=self.get_restart_position())

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = "") -> None:
        """Load a DTM file or binary stream, leaving the current song intact on failure."""
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        info = _dtm_probe.layout(lambda pos, n: data[pos:pos + n], len(data))
        loaded = DTMSong(version=info.version)
        loaded.songname = info.title
        loaded._n_channels = info.channels
        loaded.patterns = [loaded._new_pattern() for _ in range(info.patterns)]
        for pat in loaded.patterns:
            pat._unstored = True
        loaded.pattern_seq = info.orders
        loaded.initial_speed = info.speed
        loaded.restart_position = info.restart
        loaded._slots = info.slots
        audio = {}
        table = b''
        for chunk in info.chunks:
            tag, idx = chunk.tag, chunk.index
            body = bytes(data[chunk.offset:chunk.offset + chunk.size])
            if tag == b'DAPT':
                loaded.patterns[idx] = _dtm_patterns.read_pattern(body, info.channels, info.version, info.speed)
            elif tag == b'DAIT':
                audio[idx] = body[2:]
            elif tag == b'INST':
                table = body
            elif tag == b'D.T.' and info.version == 'legacy':
                loaded._common_rate = int.from_bytes(body[10:14], 'big')
            loaded._chunks.append((tag, idx, body if idx == -1 else b''))
        loaded.default_tempo = info.tempo
        _dtm_samples.read_samples(table, audio, info.slots, loaded.samples, loaded._common_rate)
        loaded._update_n_actual_samples()
        loaded._on_mutation()
        self.__dict__ = loaded.__dict__
        if verbose:
            print('done.')

    def _header(self, raw: bytes, common_rate: int) -> bytes:
        if len(self.songname) > 128:
            raise ValueError("A DTM title occupies at most 128 bytes.")
        header = bytearray(raw[:14] if raw else struct.pack('>HHHII', 0, 8, 0, 0, 0))
        if not raw or (_dtm_probe.u16(raw, 6) or 6) != self.initial_speed:
            struct.pack_into('>H', header, 6, self.initial_speed)
        if not raw or (_dtm_probe.u16(raw, 8) or 125) != self.initial_tempo:
            struct.pack_into('>H', header, 8, self.initial_tempo)
        if self.version == 'legacy':
            struct.pack_into('>I', header, 10, common_rate)
        width = max(len(raw) - 14 if raw else 20, len(self.songname))
        return bytes(header) + _stored_text(raw[14:], self.songname, width)

    def _sequence(self, raw: bytes) -> bytes:
        body = bytearray(raw or bytes(8 + self.MAX_ORDERS))
        struct.pack_into('>HH', body, 0, len(self.pattern_seq), self.restart_position)
        body[8:8 + len(self.pattern_seq)] = bytes(self.pattern_seq)
        return bytes(body)

    def _build_file(self) -> bytes:
        _check_field('DTM initial speed', self.initial_speed, 1, 255)
        _check_field('DTM restart', self.restart_position, 0, 65535)
        _check_field('DTM pattern count', len(self.patterns), 1, self.MAX_PATTERNS)
        _check_field('DTM order count', len(self.pattern_seq), 1, self.MAX_ORDERS)
        self._check_saved_orders(len(self.patterns) - 1)
        if len(self.samples) != self.MAX_SAMPLES:
            raise ValueError("DTM requires 63 sample slots.")
        fields = {tag: body for tag, idx, body in self._chunks if idx == -1}
        table, audio, rate = _dtm_samples.write_samples(self.samples, fields.get(b'INST', b''), self._slots,
                                                       self.version == '2.06', self._common_rate)
        patterns = {i: _dtm_patterns.write_pattern(self, p, i) for i, p in enumerate(self.patterns)
                    if not self._is_placeholder(p) or i in self.pattern_seq or not is_blank(p)}
        code = bytes(4) if self.version == 'legacy' else self.version.encode('ascii')
        updates = {
            b'D.T.': self._header(fields.get(b'D.T.', b''), rate),
            b'S.Q.': self._sequence(fields.get(b'S.Q.', b'')),
            b'PATT': struct.pack('>HH4s', self.n_channels, len(patterns), code),
            b'INST': table,
        }
        fraction = int(self.default_tempo % 1 * 2**32)
        chunks = self._chunks or [(tag, -1, body) for tag, body in updates.items()]
        output = bytearray()
        for tag, idx, body in chunks:
            if tag == b'DAPT':
                if idx not in patterns:
                    continue
                body = patterns.pop(idx)
            elif tag == b'DAIT':
                if idx not in audio:
                    continue
                body = struct.pack('>H', idx) + audio.pop(idx)
            elif tag == b'SV19' and len(body) >= 6:
                body = body[:2] + struct.pack('>I', fraction) + body[6:]
            else:
                body = updates.get(tag, body)
            output += _chunk(tag, body)
        for body in patterns.values():
            output += _chunk(b'DAPT', body)
        for idx, pcm in audio.items():
            if pcm or idx not in self._slots:
                output += _chunk(b'DAIT', struct.pack('>H', idx) + pcm)
        return bytes(output)
