"""Digital Sound Interface Kit RIFF modules with packed 64-row patterns."""
from __future__ import annotations

import copy
import struct
from typing import TypeVar

from . import _dsm_codec as codec
from ._dsm_probe import directory
from ._effect_helpers import _effect_helper
from ._module_io import Peek
from ._song_util import _check_field, _decode_padded, _rebuild_order_list, _stored_text
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup, row_cells
from .scaling import _ColumnAndEffectVolumes
from .s3msong import _ScreamTrackerSong
from .types import FileSource, Pattern, S3MNote, S3MSample

__all__ = ['DSMSong']
_DSM = TypeVar('_DSM', bound='DSMSong')


def _chunk(tag: bytes, body: bytes) -> bytes:
    return tag + struct.pack('<I', len(body)) + body


def _commands(pattern: Pattern, row: int) -> list[tuple[int, str, int]]:
    return [(ch, cell.effect[0], int(cell.effect[1:], 16)) for ch, cell in row_cells(pattern, row)
            if cell.effect and (cell.effect[0] in 'BDF' or cell.effect[:2] in ('E6', 'EE'))]


class DSMSong(_ScreamTrackerSong[S3MNote]):
    """A RIFF/DSMF module with 1–16 channels and mono 8-bit PCM.

    Cells have separate sample, note, volume and effect fields. C-4 plays at
    the sample rate. F01–F1F set ticks per row and F20–FFF set BPM.
    """

    _FORMAT_NAME = 'DSM'
    MAX_CHANNELS = 16
    MAX_SAMPLES = 255
    MAX_PATTERNS = _MAX_PATTERNS = 254
    MAX_ORDERS = _MAX_ORDERS = 128
    _SAMPLE_WIDTHS = (1,)
    _MAX_SAMPLE_RATE = 65535
    _S3M_LOOP_RULES = False
    _VOLUMES = _ColumnAndEffectVolumes
    _NOTE_SPECIALS = ()
    _CELL_INSTRUMENT_MAX = 255
    _EFFECT_LETTERS = '0123456789ABCDEF'
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _EFFECT_EXAMPLE = 'F06'
    _MAX_SPEED = 31
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'E6', 'EE'})
    _TIMING_RULES = RULES['mtm']

    def __init__(self) -> None:
        super().__init__()
        self.songname = ''
        self._n_channels = 4
        self.channel_panning = [0, 128, 128, 0] * 4
        self.initial_speed = 6
        self.initial_tempo = 125
        self.global_volume = 64
        self.master_volume = 192
        self._order_raw = b''
        self._header = b''
        self._trailing = b''
        self._layout: list[tuple[bytes, bytes]] = []
        self._n_sample_headers = 0
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        return 'dsm'

    def _tracker_text(self) -> str:
        return 'Digital Sound Interface Kit'

    def copy(self: _DSM) -> _DSM:
        """Return an independently editable module."""
        return copy.deepcopy(self)

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def set_n_channels(self, n: int) -> None:
        """Resize each pattern at the right edge, keeping channels 0 through n-1."""
        n = self._check_range('channel count', n, 1, self.MAX_CHANNELS)
        while n < self.n_channels:
            self.remove_channel(self.n_channels - 1)
        if n > self.n_channels:
            for pattern in self.patterns:
                for _ in range(n - self.n_channels):
                    pattern.data.append([S3MNote() for _ in range(64)])
                pattern.n_channels = n
            self._n_channels = n
            self._on_mutation()

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels."""
        self.set_n_channels(self.n_channels + self._check_range('channel count', count, 1, 16))

    def remove_channel(self, channel: int) -> None:
        """Remove a channel and its panning setting."""
        if self.n_channels == 1:
            raise ValueError("Cannot remove the last DSM channel.")
        channel = self._check_range('channel', channel, 0, self.n_channels - 1)
        for pattern in self.patterns:
            del pattern.data[channel]
            pattern.n_channels -= 1
        self.channel_panning.pop(channel)
        self.channel_panning.append(64)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set the initial position from 0 (left) to 255 (right), in 129 steps."""
        ch = self._check_range('channel', channel, 0, self.n_channels - 1)
        self.channel_panning[ch] = round(self._check_range('panning', panning, 0, 255) * 128 / 255)

    def get_default_channel_panning(self, channel: int) -> int:
        """Return the starting position from 0 (left) to 255 (right)."""
        ch = self._check_range('channel', channel, 0, self.n_channels - 1)
        return round(min(128, self.channel_panning[ch]) * 255 / 128)

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *,
                    if_occupied: str = 'replace') -> int | None:
        """Set panning from 0 (left) to 255 (right), stored as 800–880."""
        pos = round(self._check_range('panning', panning, 0, 255) * 128 / 255)
        return self._write_named_effect(sequence_idx, channel, row, 'panning', pos, if_occupied)

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        return self._stored_rate(smp, sample_idx) or 8363

    def set_default_speed(self, speed: int) -> None:
        """Set the initial speed in ticks per row."""
        self.initial_speed = self._check_range('speed', speed, 1, 255)
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the initial tempo in BPM."""
        self.initial_tempo = self._check_range('tempo', bpm, 32, 255)
        self._on_mutation()

    def _fixed_order_count(self) -> int:
        return len(self._order_raw)

    def _orders(self) -> list[int]:
        return _rebuild_order_list(list(self._order_raw), self.pattern_seq)

    def _timing_setup(self) -> TimingSetup:
        orders = [ORDER_END if v == 255 else ORDER_SKIP if v == 254 else v for v in self._orders()]
        return TimingSetup(rules=self._timing_rules(), orders=orders, patterns=self.patterns, commands=_commands,
                           tick_duration=self.get_tick_duration, speed=self.initial_speed, tempo=self.initial_tempo,
                           restart=0)

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = '') -> None:
        """Read a DSIK module, deferring sample decoding to first access."""
        data = self._read_module(fname)
        table = directory(Peek.of(data))
        count, samples, npat, channels = table.counts
        header = table.song
        orders = self._normalized_order_list(list(header[64:64 + count]))
        if not orders or max(orders) >= npat:
            raise ValueError("DSM orders must reference stored patterns.")
        patterns: list[Pattern] = []
        bank: list[S3MSample] = []
        layout = []
        for tag, pos, size in table.chunks:
            body = data[pos:pos + size]
            if tag == b'PATT':
                patterns.append(codec.read_pattern(body, channels))
                body = b''
            elif tag == b'INST':
                bank.append(codec.read_sample(body))
                body = b''
            elif tag == b'SONG':
                body = body[192:]
            layout.append((tag, body))
        self.load_warnings = []
        self._header = header
        self._layout = layout
        self._trailing = data[table.end:]
        self._order_raw = header[64:64 + count]
        self.songname = _decode_padded(header[:28])
        self.global_volume, self.master_volume, self.initial_speed, self.initial_tempo = header[44:48]
        self.channel_panning = list(header[48:64])
        self._n_channels = channels
        self.patterns = patterns
        self.pattern_seq = orders
        self._n_sample_headers = samples
        self.samples = bank + [S3MSample() for _ in range(self.MAX_SAMPLES - samples)]
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print(f'Loaded {self._module_label(fname, filename)}.')

    def _build_file(self) -> bytes:
        self._refuse_stereo_samples()
        orders = self._orders()
        _check_field('DSM orders', len(orders), 1, self.MAX_ORDERS)
        _check_field('DSM patterns', len(self.patterns), 1, self.MAX_PATTERNS)
        if any(p.n_channels != self.n_channels for p in self.patterns):
            raise ValueError("DSM patterns must match the song's channel count.")
        self._check_saved_orders(len(self.patterns) - 1)
        used = (i for i, s in enumerate(self.samples, 1) if s.length or s.name or s.filename
                or s.volume != 64 or s.c2spd != 8363)
        count = max(self._n_sample_headers, max(used, default=0))
        header = bytearray(self._header or bytes(192))
        if len(self.songname) > 28:
            raise ValueError("A DSM song title holds at most 28 characters.")
        header[:28] = _stored_text(self._header[:28], self.songname, 28)
        struct.pack_into('<4H', header, 36, len(orders), count, len(self.patterns), self.n_channels)
        header[44:48] = bytes((self.global_volume, self.master_volume,
                               _check_field('DSM speed', self.initial_speed, 1, 255),
                               _check_field('DSM tempo', self.initial_tempo, 32, 255)))
        if len(self.channel_panning) != 16:
            raise ValueError("DSM requires a 16-entry channel panning table.")
        header[48:64] = bytes(self.channel_panning)
        header[64:64 + len(orders)] = bytes(orders)
        # Refill the original chunk positions, preserving unrecognized chunks in place.
        streams = {b'PATT': (codec.pack_pattern(p) for p in self.patterns),
                   b'INST': (codec.pack_sample(s) for s in self.samples[:count])}
        data = bytearray(b'DSMF')
        for tag, saved in self._layout or [(b'SONG', b'')]:
            if tag in streams:
                body = next(streams[tag], None)
                if body is None:
                    continue
            else:
                body = bytes(header) + saved if tag == b'SONG' else saved
            data += _chunk(tag, body)
        for tag, stream in streams.items():
            for payload in stream:
                data += _chunk(tag, payload)
        return _chunk(b'RIFF', bytes(data)) + self._trailing
