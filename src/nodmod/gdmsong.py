"""General DigiMusic modules (.gdm), with up to 32 channels and four effect slots.

Pitch runs from C-0 to B-7. The sample rate is the rate of C-4. Sample lengths
and loop positions in the API are frames. GDM stores unsigned mono PCM.

Effects are three characters, one command (0-V) and a hexadecimal byte.
Fxx sets ticks per row, Vxx sets tempo, Bxx jumps and Dxx breaks to a row
number in hexadecimal. A volume (Cxx) or panning (U8x) command can play
alongside a second command. Other commands compete for one playback slot,
with the later one winning. All four stored slots remain editable.
"""
from __future__ import annotations

import copy
import struct
from dataclasses import replace
from typing import TypeVar, cast

from . import scaling
from ._effect_helpers import _EffectHelpersMixin
from ._gdm_codec import COLUMNS, LETTERS, GDMNote, decode_pattern, decode_sample, encode_pattern, encode_sample
from ._gdm_probe import AUDIO, HEADER, ORDERS, PATTERNS, SAMPLE_HEADER, SAMPLES, layout
from ._song_util import _check_field, _decode_padded, _rebuild_order_list, _stored_text
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup, row_cells
from .s3msong import _ScreamTrackerSong
from .song import Song
from .types import FileSource, Note, Pattern, S3MSample

__all__ = ['GDMSong', 'GDMNote']
_SongT = TypeVar('_SongT', bound='GDMSong')
_TIMING_LETTERS = {'F': 'A', 'V': 'T', 'B': 'B', 'D': 'C'}


def _played_effects(note: GDMNote) -> tuple[str, ...]:
    """Route volume and pan to a separate slot when possible. Last main command wins."""
    main = auxiliary = ''
    effects: tuple[str, ...] = (note.effect, note.effect2, note.effect3, note.effect4)
    if note._chain:
        effects = tuple(effects[slot] for slot in note._effect_slots()[1])
    for text in effects:
        if not text:
            continue
        if text.startswith('C'):
            auxiliary = text
        elif text.startswith('U8') and not auxiliary:
            auxiliary = text
        else:
            main = text
    return (auxiliary, main) if auxiliary else (main,)


def _command(note_or_effect: object) -> str:
    if isinstance(note_or_effect, GDMNote):
        return _played_effects(note_or_effect)[-1]
    return Song._effect_text(note_or_effect)


def _commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
    out = []
    for channel, note in row_cells(pat, row):
        effect = _played_effects(cast(GDMNote, note))[-1]
        if len(effect) == 3:
            command = _TIMING_LETTERS.get(effect[0])
            if command:
                out.append((channel, command, int(effect[1:], 16)))
            elif effect[:2] in ('E6', 'EE'):
                base = 0xB0 if effect[1] == '6' else 0xE0
                out.append((channel, 'S', base | int(effect[2], 16)))
    return out


class GDMSong(_ScreamTrackerSong[GDMNote]):
    """An editable General DigiMusic song. New songs have four channels and one 64-row pattern."""

    _FORMAT_NAME = 'GDM'
    MAX_SAMPLES = 256
    MAX_PATTERNS = 254   # order values FE and FF are reserved
    MAX_ORDERS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SAMPLE_NAME = 32
    _MAX_SAMPLE_RATE = 0xFFFF
    _S3M_LOOP_RULES = False
    _CELL_INSTRUMENT_MAX = 255
    _NOTE_CLASS = GDMNote
    _NOTE_OCTAVES = (0, 7)
    _NOTE_SPECIALS = ()
    _EFFECT_COLUMNS = COLUMNS
    _EFFECT_LETTERS = LETTERS
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _EFFECT_EXAMPLE = 'F06'
    GLOBAL_EFFECTS = frozenset({'F', 'V', 'B', 'D', 'E6', 'EE', 'J'})
    _VOLUMES = scaling._Volumes
    _played_effects = staticmethod(_played_effects)
    _TIMING_RULES = replace(RULES['s3m'], decimal_break=False, shared_loop=False)

    def __init__(self) -> None:
        super().__init__()
        self.songname = ''
        self.initial_speed = 6
        self.initial_tempo = 125
        self.global_volume = 64
        self.channel_panning = [0, 15, 0, 15]
        self._header = b''
        self._order_raw = b''
        self._sample_count = 1
        self._blocks = [(key, b'') for key in (ORDERS, SAMPLES, PATTERNS, AUDIO)]
        self._tail = b''
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """The file extension of a General DigiMusic module."""
        return 'gdm'

    def copy(self: _SongT) -> _SongT:
        """Return a fully independent copy."""
        return copy.deepcopy(self)

    @property
    def n_channels(self) -> int:
        """Number of active channels before the first disabled channel marker."""
        return len(self.channel_panning)

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def set_n_channels(self, n: int) -> None:
        """Set the number of active channels (1-32), padding or truncating on the right."""
        if not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"GDM supports 1-{self.MAX_CHANNELS} channels (got {n}).")
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while n < self.n_channels:
            self.remove_channel(self.n_channels - 1)

    def add_channel(self, count: int = 1) -> None:
        """Activate new, empty channels at the right edge."""
        n = self.n_channels + count
        if count <= 0 or n > self.MAX_CHANNELS:
            raise ValueError(f"Cannot add {count} channels to {self.n_channels} (GDM supports 1-32).")
        for pat in self.patterns:
            self._resize_pattern_channels(pat, n)
        self.channel_panning.extend(15 if ch % 2 else 0 for ch in range(self.n_channels, n))
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove one channel and its panning from every pattern."""
        self._check_channel(channel)
        if self.n_channels == 1:
            raise ValueError("Cannot remove the last channel.")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self.channel_panning.pop(channel)
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set starting pan, 0 (left) to 255 (right), quantized to 16 steps."""
        self._check_channel(channel)
        self.channel_panning[channel] = self._check_range('panning', panning, 0, 255) >> 4
        self._on_mutation()

    def get_default_channel_panning(self, channel: int) -> int:
        """Return the midpoint of the channel's pan step, or 128 for a centered channel."""
        self._check_channel(channel)
        pos = self.channel_panning[channel]
        return pos * 16 + 8 if pos < 16 else 128

    def _new_pattern(self) -> Pattern:
        return Pattern._from_cells(self.ROWS, self.n_channels, GDMNote, {})

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None, *, effect2: str | None = None,
                 effect3: str | None = None, effect4: str | None = None) -> None:
        """Write pitch, sample and optional effect slots. Omitted slots are preserved.

        Use a sample from 1 to 255 (0 for none), a pitch C-0 to B-7 or an empty string.
        A blank effect clears a local command, preserving global ones. Use
        :meth:`set_effect` to explicitly clear a global command. An optional volume
        (0-64) replaces a stored Cxx command or uses a free slot, -1 clears it.
        """
        instrument_idx = self._check_cell_instrument(instrument_idx)
        period = self._canonical_note(period)
        cell = self.get_note_raw(sequence_idx, row, channel)
        effects = []
        for column, value in zip(COLUMNS, (effect, effect2, effect3, effect4)):
            old = getattr(cell, column)
            effects.append(old if value is None else self._canonical_effect(value) or self._preserved_effect(old))
        replacement = GDMNote(instrument_idx, period, *effects)
        replacement._chain = cell._chain
        if volume is not None:
            volume = self._check_range('volume', volume, -1, 64)
            where = [i for i in replacement._effect_slots()[1] if effects[i].startswith('C')]
            if volume < 0:
                for i in where:
                    setattr(replacement, COLUMNS[i], '')
            elif where or '' in effects:
                slot = where[-1] if where else effects.index('')
                setattr(replacement, COLUMNS[slot], f'C{volume:02X}')
            else:
                raise ValueError("All four GDM effect slots are occupied.")
        self._get_sequence_pattern(sequence_idx).data[channel][row] = replacement
        self._on_mutation()

    def set_note_rc(self, sequence_idx: int, row: int, channel: int, instrument_idx: int, period: str,
                    effect: str | None = None, volume: int | None = None, *, effect2: str | None = None,
                    effect3: str | None = None, effect4: str | None = None) -> None:
        """Write a GDM note using (sequence, row, channel) coordinates."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume,
                      effect2=effect2, effect3=effect3, effect4=effect4)

    set_volume = _EffectHelpersMixin.set_volume

    def clear_channel_notes(self, channel: int) -> None:
        """Remove local data from the channel while keeping active global commands in their slots."""
        self._check_channel(channel)
        for pat in self.patterns:
            column = pat.data[channel]
            for row, note in enumerate(column):
                command = _command(note)
                kept = GDMNote()
                if self._global_effect_kind(command):
                    for name in reversed(COLUMNS):
                        if getattr(note, name) == command:
                            setattr(kept, name, command)
                            break
                column[row] = kept
        self._on_mutation()

    def _column_conflict(self, note: Note, channel: int, column: str, new: str) -> str | None:
        problem = super()._column_conflict(note, channel, column, new)
        if problem:
            return problem
        # The timing check above does not see changes to global volume.
        before = _command(note)
        after = copy.copy(note)
        setattr(after, column, new)
        if (new.startswith('J') and _command(after) != new or
                before.startswith('J') and not new.startswith('J') and _command(after) != before):
            return "the GDM cell would suppress a global volume command"
        return None

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        return self._stored_rate(smp, sample_idx) or 8363

    def set_default_speed(self, speed: int) -> None:
        """Set the starting speed (1-255 ticks per row)."""
        self.initial_speed = self._check_range('speed', speed, 1, 255)
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the starting tempo (32-255 BPM)."""
        self.initial_tempo = self._check_range('tempo', bpm, 32, 255)
        self._on_mutation()

    @staticmethod
    def get_bpm(note_or_effect: object) -> int | None:
        """Return the tempo set by Vxx in a GDM cell or command, if any."""
        cmd, value = Song.parse_effect(_command(note_or_effect))
        return value if cmd == 'V' and value is not None and value >= 32 else None

    @staticmethod
    def get_ticks_per_row(note_or_effect: object) -> int | None:
        """Return the ticks per row set by Fxx in a GDM cell or command, if any."""
        cmd, value = Song.parse_effect(_command(note_or_effect))
        return value if cmd == 'F' and value else None

    def _fixed_order_count(self) -> int:
        return len(self._order_raw)

    def _orders(self) -> list[int]:
        return _rebuild_order_list(list(self._order_raw), self.pattern_seq)

    def _timing_setup(self) -> TimingSetup:
        count = self._stored_pattern_count()
        return TimingSetup(
            rules=self._timing_rules(),
            orders=[{0xFE: ORDER_SKIP, 0xFF: ORDER_END}.get(order, order) for order in self._orders()],
            patterns=[p if i < count else None for i, p in enumerate(self.patterns)],
            commands=_commands, tick_duration=self.get_tick_duration, speed=self.initial_speed, tempo=self.initial_tempo,
        )

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = "") -> None:
        """Load a GDM file or binary stream, leaving sample waveforms undecoded."""
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        index = layout(data, lambda offset, length: data[offset:offset + length], len(data))
        patterns = [decode_pattern(bytes(data[start:end]), index.channels) for start, end in index.patterns]
        samples = []
        table = index.blocks[SAMPLES][0]
        pos = index.blocks[AUDIO][0]
        for i in range(index.samples):
            at = table + SAMPLE_HEADER * i
            header = bytes(data[at:at + SAMPLE_HEADER])
            size = struct.unpack_from('<I', header, 45)[0]
            samples.append(decode_sample(header, bytes(data[pos:pos + size])))
            pos += size

        self.load_warnings = []
        self._header = bytes(data[:HEADER])
        self.songname = _decode_padded(self._header[4:36])
        self.artist = _decode_padded(self._header[36:68])
        self.channel_panning = list(data[81:81 + index.channels])
        self.global_volume, self.initial_speed, self.initial_tempo = data[113:116]
        self._sample_count = index.samples
        self.samples = samples + [S3MSample() for _ in range(self.MAX_SAMPLES - index.samples)]
        self._update_n_actual_samples()
        self.patterns = patterns
        start, end = index.blocks[ORDERS]
        self._order_raw = bytes(data[start:end])
        self.pattern_seq = self._normalized_order_list(list(self._order_raw))
        while len(self.patterns) <= max(self.pattern_seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self._blocks = []
        previous = HEADER
        for key in sorted(index.blocks, key=index.blocks.__getitem__):
            start, end = index.blocks[key]
            self._blocks.append((key, bytes(data[previous:start])))
            previous = end
        self._tail = bytes(data[previous:])
        self._on_mutation()
        if verbose:
            print('done.')

    def _build_file(self) -> bytes:
        self._refuse_stereo_samples()
        self._check_saved_orders(self.MAX_PATTERNS - 1)
        orders = self._orders()
        n_patterns = self._stored_pattern_count()
        if not 1 <= len(orders) <= self.MAX_ORDERS or not 1 <= n_patterns <= 256:
            raise ValueError("GDM requires 1-256 orders and 1-256 stored patterns.")
        if not 1 <= self.n_channels <= 32 or any(not 0 <= v < 255 for v in self.channel_panning):
            raise ValueError("Invalid GDM panning table.")
        used = [i for i, s in enumerate(self.samples, 1)
                if s.length or s.name or s.filename or s.volume != 64 or s.c2spd != 8363 or s.is_16bit]
        n_samples = max([self._sample_count, *used])
        header = bytearray(self._header or bytes(HEADER))
        if not self._header:
            header[:4] = b'GDM\xfe'
            header[68:77] = b'\r\n\x1aGMFS\x01\x00'
            header[116] = 3
        if len(self.songname) > 32 or len(self.artist) > 32:
            raise ValueError("GDM titles and artist names are at most 32 characters.")
        header[4:36] = _stored_text(self._header[4:36], self.songname, 32)
        header[36:68] = _stored_text(self._header[36:68], self.artist, 32)
        header[81:81 + self.n_channels] = bytes(self.channel_panning)
        if self.n_channels < 32:
            header[81 + self.n_channels] = 255
            if not self._header:
                header[81 + self.n_channels:113] = bytes([255]) * (32 - self.n_channels)
        header[113] = self._check_range('global volume', self.global_volume, 0, 64)
        header[114] = self._check_range('speed', self.initial_speed, 1, 255)
        header[115] = self._check_range('tempo', self.initial_tempo, 32, 255)
        header[122], header[127], header[136] = len(orders) - 1, n_patterns - 1, n_samples - 1
        samples = [encode_sample(s, idx) for idx, s in enumerate(self.samples[:n_samples], 1)]
        parts = {
            ORDERS: bytes(orders),
            SAMPLES: b''.join(head for head, _ in samples),
            PATTERNS: b''.join(encode_pattern(self, pat) for pat in self.patterns[:n_patterns]),
            AUDIO: b''.join(body for _, body in samples),
        }
        chunks: list[bytes] = []
        pos = HEADER
        for key, gap in self._blocks:
            pos += len(gap)
            struct.pack_into('<I', header, key, _check_field('GDM block offset', pos, 0, 0xFFFFFFFF))
            chunks.extend((gap, parts[key]))
            pos += len(parts[key])
        return b''.join([bytes(header), *chunks, self._tail])
