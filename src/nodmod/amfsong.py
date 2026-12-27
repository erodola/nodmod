"""DSMI track-pooled modules and Asylum Music Format, both named .amf.

A DSMI order names one track per channel. Identical sets of references at
the same row count reuse a pattern. A save preserves shared tracks until
their cells diverge. Asylum has a conventional order list and a restart position.
"""
from __future__ import annotations

import copy
import struct
from typing import Protocol, TypeVar, cast

from . import _amf_asylum, _amf_samples, _amf_tracks, scaling
from ._amf_probe import (ASYLUM, ASYLUM_HEADER, ASYLUM_PATTERNS, ASYLUM_PATTERN_SIZE,
                         DSMI_VERSIONS, channel_limit, check_dimensions, header_size, read_header)
from ._effect_helpers import _effect_helper
from ._song_util import _check_field, _index
from .effects import _EFFECT_COMMANDS
from .playback import RULES, TimingRules, TimingSetup, row_cells
from .s3msong import S3MSong, _ScreamTrackerSong
from .song import Song
from .types import FileSource, Pattern, S3MNote, S3MSample, Sample

__all__ = ['AMFSong']

_AMF = TypeVar('_AMF', bound='AMFSong')


class _TimingQuery(Protocol):
    def __call__(self, note_or_effect: object) -> int | None: ...


class _FamilyQuery:
    """Keep class-level calls on the default DSMI layout, with instance dispatch for Asylum."""

    def __init__(self, dsmi: _TimingQuery, asylum: _TimingQuery):
        self.dsmi, self.asylum = dsmi, asylum

    def __get__(self, song: AMFSong | None, owner: type[AMFSong]) -> _TimingQuery:
        return self.asylum if song is not None and song.family == 'asylum' else self.dsmi


class AMFSong(_ScreamTrackerSong[S3MNote]):
    """Create a DSMI module (v14 by default) or an Asylum V1.0 module.

    AMFSong(version=10) chooses an older DSMI layout. Supported version
    bytes are 1 and 8 through 14. AMFSong(family='asylum') selects the
    fixed eight-channel layout with no title. Loading a song replaces both
    the family and the version.

    In both families C-4 plays at the sample's base rate. DSMI uses Axx
    speed, Txx tempo, Cxx break to a hexadecimal row and a volume column.
    Asylum uses Fxx for speed or tempo, Dxx for a decimal break and Cxx
    for volume. Pass 'amf' or 'asylum' respectively to effect decoders.
    """

    _FORMAT_NAME = 'AMF'
    _S3M_LOOP_RULES = False
    MAX_SAMPLES = 255
    MAX_CHANNELS = 32
    MAX_PATTERNS = 255
    MAX_ORDERS = 255
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SAMPLE_NAME = 32
    _MAX_SAMPLE_RATE = 65535
    _CELL_INSTRUMENT_MAX = MAX_SAMPLES
    _SAMPLE_WIDTHS = (1,)
    _UNNAMED_EFFECTS = False
    _EFFECT_LETTERS = _EFFECT_COMMANDS['amf']
    _TIMING_RULES = RULES['it']
    GLOBAL_EFFECTS = frozenset('ABCT')
    initial_speed: int
    initial_tempo: int

    def __init__(self, *, family: str = 'dsmi', version: int | None = None) -> None:
        if family not in ('dsmi', 'asylum'):
            raise ValueError("AMF family must be 'dsmi' or 'asylum'.")
        asylum = family == 'asylum'
        self._family = family
        self._version = (1 if asylum else 14) if version is None else _index('version', version)
        if self.version not in ((1,) if asylum else DSMI_VERSIONS):
            raise ValueError(f"Unsupported {family} AMF version {self.version}.")
        self.MAX_SAMPLES = self._CELL_INSTRUMENT_MAX = 64 if asylum else 255
        self.MAX_CHANNELS = 8 if asylum else channel_limit(self.version)
        if asylum:
            self._MAX_SAMPLE_NAME = 22
            self._STORES_SAMPLE_FILENAME = False
            self._MAX_SPEED = 31
            self._VOLUMES = scaling._Volumes
            self._EFFECT_LETTERS = _EFFECT_COMMANDS['asylum']
            self._EFFECT_EXAMPLE = 'F06'
            self._NOTE_SPECIALS = ()
            self.GLOBAL_EFFECTS = Song.GLOBAL_EFFECTS
        super().__init__()
        self.songname = ''
        self._n_channels = 8 if asylum else 4
        self.channel_panning = [0] * self.MAX_CHANNELS
        self.initial_speed = 6
        self.initial_tempo = 125
        self.restart_position = 0
        self._pool = _amf_tracks.TrackPool()
        self._raw_header = b''
        self._sample_count = 0
        self._tail = b''
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """Both AMF families use this filename suffix."""
        return 'amf'

    @property
    def family(self) -> str:
        """Native layout, 'dsmi' or 'asylum'."""
        return self._family

    @property
    def version(self) -> int:
        """DSMI version byte or 1 for Asylum V1.0."""
        return self._version

    @property
    def _effect_format(self) -> str:
        return 'amf' if self.family == 'dsmi' else 'asylum'

    def _tracker_text(self) -> str:
        return f"DSMI AMF v{self.version}" if self.family == 'dsmi' else "Asylum Music Format V1.0"

    def copy(self: _AMF) -> _AMF:
        """Return an independently editable copy."""
        return copy.deepcopy(self)

    def _check_same_format(self, src: Song, method: str) -> None:
        super()._check_same_format(src, method)
        if (isinstance(src, AMFSong) and src.family != self.family
                and method in ('copy_pattern_from', 'concatenate_songs')):
            raise TypeError(f"{method} requires the same AMF family. DSMI and Asylum use different commands.")

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        self._check_rows(pat.n_rows)

    def set_songname(self, song_name: str) -> None:
        """Set the DSMI title, up to 32 bytes. Asylum has no title field."""
        if song_name and self.family == 'asylum':
            raise ValueError("Asylum has no title field.")
        if len(song_name) > 32:
            raise ValueError("A DSMI title occupies at most 32 bytes.")
        self.songname = song_name

    @property
    def n_channels(self) -> int:
        """The number of editable channels."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, value: int) -> None:
        self.set_n_channels(value)

    def _check_channels(self, n: int) -> None:
        lo = self.MAX_CHANNELS if self.family == 'asylum' or self.version < 9 else 1
        if not lo <= n <= self.MAX_CHANNELS:
            raise ValueError(f"{self._tracker_text()} supports {lo}-{self.MAX_CHANNELS} channels.")

    def set_n_channels(self, n: int) -> None:
        """Resize each pattern at the right edge, within the layout's channel limit."""
        self._check_channels(n)
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while n < self.n_channels:
            self.remove_channel(self.n_channels - 1)

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to a variable-width DSMI song."""
        if count <= 0:
            raise ValueError("The number of new channels must be positive.")
        self._check_channels(self.n_channels + count)
        for pat in self.patterns:
            self._resize_pattern_channels(pat, self.n_channels + count)
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a DSMI channel, its panning and its track references."""
        self._check_channel(channel)
        self._check_channels(self.n_channels - 1)
        for pat in self.patterns:
            del pat.data[channel]
            pat.n_channels -= 1
            if isinstance(pat, _amf_tracks._Order):
                pat.remove_ref(channel)
        self.channel_panning.pop(channel)
        self.channel_panning.append(0)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]
        for pat in self.patterns:
            if isinstance(pat, _amf_tracks._Order):
                pat.swap_refs(ch1, ch2)

    def _patterns_renumbered(self, mapping: dict[int, int]) -> None:
        if self.family == 'dsmi':
            self._pool = _amf_tracks.compact_pool(self.patterns, self._pool)

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set DSMI v11+ starting panning, from 0 (left) to 255 (right), in 129 positions."""
        self._check_channel(channel)
        if self.version < 11:
            raise NotImplementedError("This AMF layout has no signed channel panning table.")
        value = self._check_range('panning', panning, 0, 255)
        self.channel_panning[channel] = (value + 1) // 2 - 64

    def get_default_channel_panning(self, channel: int) -> int:
        """Read DSMI v11+ starting panning on the 0 to 255 scale."""
        self._check_channel(channel)
        if self.version < 11:
            raise NotImplementedError("This AMF layout has no signed channel panning table.")
        return min(255, max(0, (self.channel_panning[channel] + 64) * 2))

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *,
                    if_occupied: str = 'replace') -> int | None:
        """Set panning from 0 (left) to 255 (right). DSMI stores it as X00-X80."""
        value = self._check_range("panning", panning, 0, 255)
        if self.family == 'dsmi':
            value = (value + 1) // 2
        return self._write_named_effect(sequence_idx, channel, row, 'panning', value, if_occupied)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *,
                   if_occupied: str = 'replace') -> int | None:
        """Write volume 0-64 into the DSMI volume column or Asylum's effect column."""
        value = self._check_range("volume", volume, 0, 64)
        if self.family == 'asylum':
            return self._write_named_effect(sequence_idx, channel, row, 'volume', value, if_occupied)
        self.set_volume_column(sequence_idx, channel, row, 'volume', value, if_occupied=if_occupied)
        return None

    def _canonical_effect(self, effect: str) -> str:
        text = super()._canonical_effect(effect)
        if text and self.family == 'dsmi':
            _amf_tracks.effect_bytes(text)
        if text == '000' and self.family == 'asylum':
            return ''
        return text

    def _canonical_note(self, period: object) -> str:
        note = super()._canonical_note(period)
        if note and note != 'off':
            number = self._note_number(note)
            if self.family == 'asylum' and not number:
                raise ValueError("Asylum pitch zero is reserved. The lowest note is C#0.")
            if self.family == 'dsmi' and number > 114:
                raise ValueError("The highest DSMI note is F#9.")
        return note

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None) -> None:
        """Set a cell. DSMI has a volume column and supports 'off' for a cut.

        In Asylum, use set_volume for a volume effect. A missing effect
        preserves the old command, and an empty string preserves global commands.
        """
        if self.family == 'asylum' and volume is not None and volume != -1:
            raise ValueError("Asylum has no volume column. Use set_volume for a Cxx effect.")
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    def _check_rows(self, rows: int) -> None:
        if self.version != 14 and rows != 64:
            raise ValueError("Only DSMI v14 can store patterns of other than 64 rows.")
        _check_field("DSMI pattern rows", rows, 1, 256)

    def add_pattern(self, n_rows: int = 64) -> int:
        """Append a pattern and order. DSMI v14 allows 1 through 256 rows."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(Pattern._from_cells(n_rows, self.n_channels, S3MNote, {}))
        self.pattern_seq.append(len(self.patterns) - 1)
        self._on_mutation()
        return len(self.patterns) - 1

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize a DSMI v14 pattern, preserving the rows still in range."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if pat.n_rows == n_rows:
            return
        for column in pat.data:
            del column[n_rows:]
            column.extend(S3MNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._on_mutation()

    def set_sample_rate(self, sample_idx: int, c2spd: int) -> None:
        """Tune C-4 to a rate in Hz. Asylum rounds to eighths of a semitone."""
        rate = self._check_range("c2spd", c2spd, 1, self._MAX_SAMPLE_RATE)
        super().set_sample_rate(sample_idx, _amf_samples.quantized_rate(rate) if self.family == 'asylum' else rate)

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set a forward loop. Asylum reserves lengths below three frames for no loop."""
        self._check_loop_ints(start, length)
        if self.family == 'asylum' and length in (1, 2):
            raise ValueError("An Asylum loop needs at least three frames.")
        super().set_sample_loop(sample_idx, start, length)

    def _sample_changed(self, sample: Sample) -> None:
        if self.family == 'asylum' and isinstance(sample, S3MSample):
            sample.c2spd = _amf_samples.quantized_rate(sample.c2spd or 8363)
            if sample.repeat_len < 3:
                sample.repeat_point = sample.repeat_len = 0
        super()._sample_changed(sample)

    def _stored_sample(self, smp: S3MSample, what: str) -> S3MSample:
        self._check_sample_name(smp.name)
        if self.family == 'dsmi' and not 0 <= smp.c2spd <= self._MAX_SAMPLE_RATE:
            raise ValueError(f"{what} has a sample rate outside the DSMI range of 0–65535 Hz.")
        if self.family == 'asylum' and smp.repeat_len in (1, 2):
            raise ValueError(f"{what} needs at least three frames for an Asylum loop.")
        if smp.length > self._sample_frame_limit(False):
            raise ValueError(f"{what} exceeds the frame limit for DSMI version {self.version}.")
        sample = copy.copy(smp)
        _amf_samples.discard_incompatible_header(sample, self.version, self.family == 'dsmi')
        self._sample_changed(sample)
        return sample

    def _sample_frame_limit(self, is_16bit: bool) -> int:
        return 65535 if self.family == 'dsmi' and self.version < 10 else 0xFFFFFFFF

    @staticmethod
    def _sample_can_be_16bit(sample: Sample) -> bool:
        return False

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        return self._stored_rate(smp, sample_idx) or 8363

    get_bpm = _FamilyQuery(S3MSong.get_bpm, Song.get_bpm)
    get_ticks_per_row = _FamilyQuery(S3MSong.get_ticks_per_row, Song.get_ticks_per_row)

    def set_default_speed(self, speed: int) -> None:
        """Set ticks per row in the header. DSMI versions before 13 start at six."""
        speed = self._check_range("speed", speed, 1, 255)
        if self.family == 'dsmi' and self.version < 13 and speed != 6:
            raise ValueError("This DSMI version starts at speed 6. Use set_speed on the first row.")
        self.initial_speed = speed
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the header tempo in BPM. DSMI versions before 13 start at 125."""
        bpm = self._check_range("tempo", bpm, 32, 255)
        if self.family == 'dsmi' and self.version < 13 and bpm != 125:
            raise ValueError("This DSMI version starts at 125 BPM. Use set_tempo on the first row.")
        self.initial_tempo = bpm
        self._on_mutation()

    def _sequence_changed(self) -> None:
        if self.restart_position >= len(self.pattern_seq):
            self.restart_position = 0

    def _view_restart_position(self) -> int | None:
        return self.restart_position if self.family == 'asylum' else None

    def get_restart_position(self, raw: bool = False) -> int | None:
        """Return the Asylum restart order, or None for DSMI."""
        return self._view_restart_position()

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the restart order. None restores the default of zero. DSMI always restarts at zero."""
        order = 0 if position is None else _index('restart position', position)
        if not 0 <= order < max(1, len(self.pattern_seq)):
            raise IndexError("Invalid AMF restart position.")
        if order and self.family == 'dsmi':
            raise ValueError("DSMI has no stored restart position.")
        self.restart_position = order
        self._on_mutation()

    def _timing_rules(self) -> TimingRules:
        return RULES['mtm'] if self.family == 'asylum' else super()._timing_rules()

    def _timing_setup(self) -> TimingSetup:
        letters = 'BDEF' if self.family == 'asylum' else 'ABCT'

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            return [(ch, note.effect[0], int(note.effect[1:], 16)) for ch, note in row_cells(pat, row)
                    if len(note.effect) == 3 and note.effect[0] in letters]

        return TimingSetup(rules=self._timing_rules(), orders=self.pattern_seq, patterns=self.patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=self.initial_speed,
                           tempo=self.initial_tempo, restart=self.restart_position)

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = "") -> None:
        """Load an AMF file from a path or readable binary stream."""
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        h = read_header(data, len(data))
        loaded = AMFSong(family=h.family, version=h.version)
        loaded._n_channels = h.channels
        loaded.songname = h.title
        loaded.initial_speed, loaded.initial_tempo = h.speed, h.tempo
        loaded.restart_position = h.restart
        loaded._sample_count = h.samples
        if h.family == 'asylum':
            loaded._raw_header = data[:ASYLUM_PATTERNS]
            loaded.pattern_seq = list(data[38:38 + h.orders])
            loaded.patterns = _amf_asylum.read_patterns(data, h.patterns)
            position = ASYLUM_PATTERNS + h.patterns * ASYLUM_PATTERN_SIZE
        else:
            loaded._raw_header = data[:header_size(h.version)]
            if h.version >= 9:
                loaded.channel_panning = [_amf_tracks.signed(p) for p in data[41:41 + loaded.MAX_CHANNELS]]
            loaded.patterns, loaded.pattern_seq, loaded._pool, position = _amf_tracks.read_tracks(
                data, h, loaded.load_warnings)
        position = _amf_samples.read_samples(data, h, position, loaded.samples)
        loaded._tail = data[position:]
        loaded._update_n_actual_samples()
        loaded._on_mutation()
        self.__dict__ = loaded.__dict__
        if verbose:
            print('done.')

    def _sample_headers(self) -> int:
        count = self._sample_count
        for slot, sample in enumerate(self.samples, 1):
            if (sample.length or sample.name or sample.filename or sample.volume != 64 or sample.c2spd != 8363):
                count = max(count, slot)
        return max(count, 1)

    def _build_file(self) -> bytes:
        self._refuse_stereo_samples()
        self._check_order_count(len(self.pattern_seq))
        self._check_saved_orders(len(self.patterns) - 1)
        if not self.pattern_seq or len(self.patterns) > self.MAX_PATTERNS:
            raise ValueError("AMF requires 1-255 patterns and at least one order.")
        self._check_channels(self.n_channels)
        for pat in self.patterns:
            self._check_rows(pat.n_rows)
            if pat.n_channels != self.n_channels:
                raise ValueError("An AMF pattern has the wrong channel count.")
            for _, _, note in pat._cells_by_channel():
                self._canonical_note(note.period)
                self._check_cell_instrument(note.instrument_idx)
                if note.effect:
                    self._canonical_effect(note.effect)
                _check_field("AMF volume", cast(S3MNote, note).volume, -1, 64)
        ns = self._sample_headers()
        headers, bodies = _amf_samples.write_samples(self.samples[:ns], self.version, self.family == 'dsmi')
        speed = _check_field("AMF speed", self.initial_speed, 1, 255)
        tempo = _check_field("AMF tempo", self.initial_tempo, 32, 255)
        if self.family == 'asylum':
            if self.songname:
                raise ValueError("Asylum has no title field.")
            header = bytearray(self._raw_header or bytes(ASYLUM_PATTERNS))
            header[:len(ASYLUM)] = ASYLUM
            restart = _check_field("Asylum restart", self.restart_position, 0, len(self.pattern_seq) - 1)
            header[32:38] = bytes((speed, tempo, ns, len(self.patterns), len(self.pattern_seq), restart))
            header[38:38 + len(self.pattern_seq)] = bytes(self.pattern_seq)
            header[ASYLUM_HEADER:ASYLUM_HEADER + len(headers)] = headers
            return bytes(header) + _amf_asylum.write_patterns(self.patterns) + bodies + self._tail
        if self.restart_position:
            raise ValueError("DSMI has no stored restart position.")
        if self.version < 13 and (speed != 6 or tempo != 125):
            raise ValueError("DSMI before v13 stores no initial speed or tempo.")
        patterns = [self.patterns[idx] for idx in self.pattern_seq]
        if self.version == 14:
            check_dimensions([self.patterns[idx].n_rows for idx in set(self.pattern_seq)], self.n_channels)
        orders, tracks, count = _amf_tracks.write_tracks(patterns, self._pool, self.version, self.n_channels)
        header = bytearray(self._raw_header or bytes(header_size(self.version)))
        header[:4] = b'AMF' + bytes([self.version])
        header[4:36] = _amf_samples.write_text(self.songname, bytes(header[4:36]), 32, 'AMF title')
        struct.pack_into('<BBH', header, 36, ns, len(patterns), count)
        if self.version >= 9:
            header[40] = self.n_channels
            if len(self.channel_panning) != self.MAX_CHANNELS:
                raise ValueError("AMF channel panning table has the wrong length.")
            header[41:41 + self.MAX_CHANNELS] = bytes(_check_field("AMF pan", p, -128, 127) & 255
                                                     for p in self.channel_panning)
        if self.version >= 13:
            header[73:75] = bytes((tempo, speed))
        return bytes(header) + orders + headers + tracks + bodies + self._tail
