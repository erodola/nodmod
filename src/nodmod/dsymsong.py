"""Digital Symphony v0 and v1 (Acorn Archimedes).

Each order names one shared track per channel. Editing a cell affects just
that pattern. Saving an edited sequence groups identical tracks again.
Effects use three hexadecimal digits where possible, or the two-digit
command and all three argument digits (e.g. 2F3E8 sets 125 BPM).
"""
from __future__ import annotations

import copy
import struct
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TypeVar

from . import scaling
from ._containers import check_limit
from ._dsym_codec import TrackBank, effect_text, parse_effect, patterns, read_tracks, tempo, write_tracks
from ._dsym_packing import Budget, block
from ._dsym_probe import MAGIC, MAX_ORDERS, SLOTS, header
from ._dsym_samples import is_wide, read_samples, write_samples
from ._song_util import _encode_latin1, _int_in_range
from .modsong import _ProTrackerSong, _first_played_pattern
from .playback import RULES, TimingSetup, row_cells
from .song import Song
from .types import FileSource, Note, Pattern, Sample

__all__ = ['DSymSong']

_T = TypeVar('_T', bound='DSymSong')


def _commands(mask: int, pattern: Pattern, row: int) -> list[tuple[int, str, int]]:
    """Adapt separate speed and tempo commands to the shared timing walk."""
    out = []
    cells = row_cells(pattern, row)
    local_jump = False
    delay = None
    for ch, cell in cells:
        if not cell.effect:
            continue
        code, arg = parse_effect(cell.effect)
        if not (mask >> code) & 1:
            continue
        if code == 0x0F:
            out.append((ch, 'A', min(255, arg)))
        elif code == 0x2F and arg:
            out.append((ch, 'T', tempo(arg)))
        elif code == 0x0B:
            out.append((ch, 'B', min(255, arg)))
        elif code == 0x0D:
            out.append((ch, 'C', arg if arg < 64 else 0))
        elif code == 0x2B:
            local_jump = True
            target = arg & 255
            out.append((ch, 'C', target if target < 64 else 0))
        elif code == 0x16:
            out.append((ch, 'S', 0xB0 | min(15, arg)))
        elif code == 0x1E:
            delay = ch, 'S', 0xE0 | min(15, arg)   # rightmost delay wins
    if delay:
        out.append(delay)
    if local_jump:
        # A local row jump pairs the break with a current-order jump in
        # every free effect column. A jump to its right resets the row.
        used = {ch for ch, cell in cells if cell.effect and (mask >> parse_effect(cell.effect)[0]) & 1}
        out.extend((ch, 'jump_current', 0) for ch in range(pattern.n_channels) if ch not in used)
    if local_jump or delay:
        out.sort()
    return out


class _DSymVolumes(scaling._Volumes):
    """In combined commands, the high nibble scales volume and the low byte controls pitch."""

    def slides(self, note: Note, factor: float) -> list[Callable[[], None]]:
        if len(note.effect) != 5:
            return super().slides(note, factor)
        code, arg = parse_effect(note.effect)
        high, low = divmod(arg, 256)
        if code in (0x00, 0x01, 0x02, 0x11, 0x12, 0x1A, 0x1B, 0x20, 0x21, 0x22):
            high = scaling.scale_rate(high, factor)
        elif code in (0x05, 0x06, 0x0A, 0x2A):
            low = scaling.scale_slide_arg(low, factor, False)
        else:
            return []
        return [partial(setattr, note, 'effect', effect_text(code, high << 8 | low))]


class DSymSong(_ProTrackerSong[Note]):
    """An editable Digital Symphony song with one to eight channels and 63 sample slots.

    Notes span C-4 to B-6. All patterns have 64 rows. Starting speed and tempo
    are set with row-zero commands. The sample bank holds mono PCM, with
    lengths and loop positions stored in pairs of frames.
    """

    _FORMAT_NAME = 'DSym'
    _VOLUMES = _DSymVolumes
    _SAMPLE_FILE_LOOP_WORDS = True
    _DIFF_PRIVATE = {**Song._DIFF_PRIVATE, '_effects': 'effect_mask'}
    _NOTE_OCTAVES = (4, 6)
    _MAX_SPEED = 255
    _MIN_TEMPO_COMMAND = 1
    _TIMING_RULES = replace(RULES['s3m'], min_tempo=1, decimal_break=False, bxx_after_dxx_row0=True, shared_loop=False,
                            loop_target_reset=False, exclusive_loops=False, mod_delayed_break=True,
                            loop_skips_delayed_row=True, ignore_se0=False)
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'E0', 'E6', 'EE', '2B', '2F'})
    SAMPLES = _CELL_INSTRUMENT_MAX = SLOTS
    MAX_CHANNELS = 8
    MAX_SAMPLE_BYTES = 0x1FFFFFE
    MAX_PATTERNS = _MAX_PATTERNS = _MAX_ORDERS = MAX_ORDERS

    def __init__(self) -> None:
        super().__init__()
        self.songname = ''
        self.version = 1
        self.message = ''
        self._effects = (1 << 64) - 1
        self._bank: TrackBank | None = None
        self._message_block: tuple[str, bytes] = ('', b'')
        self._tail = b''

    @property
    def file_extension(self) -> str:
        """The native file extension."""
        return 'dsym'

    def _tracker_text(self) -> str:
        return f"Digital Symphony v{self.version}"

    def copy(self: _T) -> _T:
        """Return an independently editable copy."""
        return copy.deepcopy(self)

    def set_songname(self, song_name: str) -> None:
        """Set the title (up to 255 bytes)."""
        if len(song_name) > 255:
            raise ValueError("A DSym title occupies at most 255 bytes.")
        self.songname = song_name

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Set a sample's name (up to 127 bytes)."""
        if len(name) > 127:
            raise ValueError("DSym sample names occupy at most 127 bytes.")
        super().set_sample_name(sample_idx, name)

    @staticmethod
    def _sample_can_be_16bit(sample: Sample) -> bool:
        return True

    @staticmethod
    def _sample_is_16bit(sample: Sample) -> bool:
        return is_wide(sample)

    def _sample_frame_limit(self, is_16bit: bool) -> int:
        return self.MAX_SAMPLE_BYTES

    def _sample_from_wav(self, fname: FileSource) -> Sample:
        """Pad an odd resampled frame count with one frame of silence."""
        sample = super()._sample_from_wav(fname)
        if sample.length & 1:
            sample.waveform.append(0)
        return sample

    def _check_sample_frames(self, n_frames: int, is_16bit: bool = False) -> None:
        super()._check_sample_frames(n_frames, is_16bit)
        if n_frames % 2:
            raise ValueError("A DSym sample needs an even number of frames.")

    def _check_loop_points(self, start: int, length: int) -> None:
        if start % 2 or length % 2:
            raise ValueError("DSym loop positions and lengths must be even numbers of frames.")
        if length == 2:
            raise ValueError("A DSym loop must span at least four frames.")

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set an even, forward sample loop. Use length zero to disable the loop."""
        self._check_loop_ints(start, length)
        sample = self.get_sample(sample_idx)
        if start < 0 or length < 0 or (length and start + length > sample.length):
            raise ValueError(f"DSym loop {start}+{length} does not fit sample {sample_idx}.")
        super().set_sample_loop(sample_idx, start if length else 0, length)

    def _sample_changed(self, sample: Sample) -> None:
        # A retained loop may have become too short when replacing audio.
        if sample.repeat_len <= 2:
            sample.repeat_point = sample.repeat_len = 0

    def _slot_is_free(self, sample: Sample) -> bool:
        return sample._frame_count() == 0

    def _jump_text(self, effect: str) -> str:
        # The 12-bit operand saturates at order 255 before relocation.
        return effect_text(0x0B, min(255, parse_effect(effect)[1]))

    def _canonical_effect(self, effect: str) -> str:
        return effect_text(*parse_effect(effect))

    def get_effect_enabled(self, command: int) -> bool:
        """Whether the native command number (0–63) plays in this module."""
        command = _int_in_range("DSym effect command", command, 0, 63)
        return bool(self._effects & (1 << command))

    def set_effect_enabled(self, command: int, enabled: bool) -> None:
        """Enable or disable a native command globally, keeping the stored cells intact."""
        command = _int_in_range("DSym effect command", command, 0, 63)
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool.")
        if enabled:
            self._effects |= 1 << command
        else:
            self._effects &= ~(1 << command)
        self._on_mutation()

    def _played_effects(self, cell: Note) -> tuple[str, ...]:
        """Split compound pitch/volume commands for the note-event walk."""
        raw = cell.effect
        if raw and not (self._effects >> parse_effect(raw)[0]) & 1:
            return ('',)
        if raw.startswith(('EA', 'EB')):
            return (('E1' if raw[1] == 'A' else 'E2') + raw[2:],)
        if len(raw) != 5:
            return (raw,)
        code, arg = parse_effect(raw)
        high, low = divmod(arg, 256)
        if code in (0x00, 0x01, 0x02, 0x20, 0x21, 0x22):
            pitch = effect_text(code & 3, low)
            if high:
                slide = high if code & 0x20 else high << 4
                return pitch, effect_text(10, slide)
            return (pitch,)
        if code in (0x11, 0x12, 0x1A, 0x1B):
            pitch = effect_text(0x11 if code in (0x11, 0x1A) else 0x12, low & 15)
            if high:
                volume = effect_text(0x11 if code < 0x1A else 0x1A, high << 8)
                return pitch, volume
            return (pitch,)
        if code in (0x0A, 0x2A):
            return (effect_text(10, low),)
        if code in (0x19, 0x1C, 0x1D):
            return (effect_text(code, min(15, arg)),)
        if code in (3, 4, 5, 6, 7, 12):
            return (effect_text(code, low),)
        if code == 0x32:
            return ('EC0',)
        return (raw,)

    @staticmethod
    def parse_effect(effect_str: object) -> tuple[str, int | None]:
        """Split a short or full DSym command into command text and numeric argument."""
        text = Song._effect_text(effect_str)
        if len(text) == 5:
            return text[:2], parse_effect(text)[1]
        return Song.parse_effect(text)

    def _global_effect_kind(self, effect: object) -> str:
        text = Song._effect_text(effect)
        if not text:
            return ''
        code, _ = parse_effect(text)
        return {0x0B: 'B', 0x0D: 'D', 0x0F: 'F', 0x10: 'E0', 0x16: 'E6', 0x1E: 'EE',
                0x2B: '2B', 0x2F: '2F'}.get(code, '')

    @staticmethod
    def get_ticks_per_row(note_or_effect: object) -> int | None:
        """The speed set by Fxx, including speeds above 31."""
        code, arg = parse_effect(Song._effect_text(note_or_effect))
        return min(255, arg) if code == 0x0F and arg else None

    @staticmethod
    def get_bpm(note_or_effect: object) -> int | None:
        """The whole BPM value set by a 2Fxxx command."""
        code, arg = parse_effect(Song._effect_text(note_or_effect))
        return tempo(arg) if code == 0x2F and arg else None

    def set_default_speed(self, speed: int) -> None:
        """Set the starting speed (1-255 ticks per row) with Fxx."""
        if not self.get_effect_enabled(0x0F):
            raise ValueError("Speed is disabled. Use set_effect_enabled(0x0F, True) first.")
        speed = _int_in_range("speed", speed, 1, 255)
        target = self._initial_cell('speed')
        if target is None:
            raise ValueError("Add a pattern before setting the starting speed.")
        target[0].effect = effect_text(0x0F, speed)
        self._on_mutation()

    def _initial_cell(self, kind: str, allow_later: bool = False) -> tuple[Note, int, int] | None:
        first = _first_played_pattern(self)
        if first is None:
            return None
        read = self.get_bpm if kind == 'tempo' else self.get_ticks_per_row
        for ch in reversed(range(self.n_channels)):
            cell = first.data[ch][0]
            if read(cell):
                return cell, 0, ch
        for row in range(64 if allow_later else 1):
            for ch in range(self.n_channels):
                if not first.data[ch][row].effect:
                    return first.data[ch][row], row, ch
        raise ValueError(f"No free DSym effect column for the starting {kind}.")

    def set_default_tempo(self, bpm: int) -> None:
        """Set the starting tempo (1-255 BPM) with a 2Fxxx command."""
        bpm = _int_in_range("tempo", bpm, 1, 255)
        if not self.get_effect_enabled(0x2F):
            raise ValueError("Tempo is disabled. Use set_effect_enabled(0x2F, True) first.")
        target = self._initial_cell('tempo')
        if target is None:
            raise ValueError("Add a pattern before setting the starting tempo.")
        target[0].effect = effect_text(0x2F, bpm * 8)
        self._on_mutation()

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]) -> Callable[[], None] | None:
        new = scaling.scaled(125, factor)
        if new == 125:
            return None
        if not self.get_effect_enabled(0x2F):
            errors.append("tempo commands are disabled")
            return None
        try:
            target = self._initial_cell('tempo', allow_later=True)
        except ValueError as exc:
            errors.append(str(exc))
            return None
        if target is None or self.get_bpm(target[0]):
            return None
        if not 1 <= new <= 255:
            errors.append(f"the starting tempo would become {new} (expected 1-255)")
            return None
        cell, row, ch = target
        if row:
            notes.append(f"row 0 is full, so the starting tempo is set on row {row} (channel {ch})")
        return lambda: setattr(cell, 'effect', effect_text(0x2F, new * 8))

    def _timing_setup(self) -> TimingSetup:
        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=self.patterns,
                           commands=partial(_commands, self._effects), tick_duration=self.get_tick_duration,
                           speed=6, tempo=125, restart=0)

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = '', max_decompressed_bytes: int = 64 * 1024 * 1024) -> None:
        """Read a module from a path or stream. All packed blocks share one decompression limit."""
        budget = Budget(check_limit(max_decompressed_bytes, 'max_decompressed_bytes'))
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        h = header(data)
        bank, pos = read_tracks(data, h, budget)
        samples, pos = read_samples(data, pos, h, budget)
        start = pos
        message = b''
        if h.message_size:
            message, pos = block(data, pos, h.message_size, budget)
        decoded = patterns(bank, h.channels)
        self.version = h.version
        self.songname = h.title
        self.artist = ''
        self.message = message.decode('latin-1')
        self._message_block = self.message, data[start:pos]
        self._tail = data[pos:]
        self._effects = int.from_bytes(h.effects, 'little')
        self._bank = bank
        self._n_channels = h.channels
        self.patterns = decoded
        self.pattern_seq = list(range(h.orders))
        self.samples = samples
        self.load_warnings = []
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist, self.songname = named
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    def _build_file(self) -> bytes:
        version = _int_in_range("DSym version", self.version, 0, 1)
        channels = _int_in_range("DSym channels", self.n_channels, 1, self.MAX_CHANNELS)
        count = _int_in_range("DSym orders", len(self.pattern_seq), 1, MAX_ORDERS)
        self._check_saved_orders(len(self.patterns) - 1)
        n_tracks, tracks = write_tracks(self.patterns, self.pattern_seq, channels, self._bank)
        if len(self.samples) != SLOTS:
            raise ValueError("DSym songs have 63 sample slots.")
        descriptors, payload = write_samples(self.samples)
        title = _encode_latin1(self.songname, "DSym title")
        _int_in_range("DSym title length", len(title), 0, 255)
        msg = _encode_latin1(self.message, "DSym message")
        _int_in_range("DSym message length", len(msg), 0, 0xFFFFFF)
        message = self._message_block[1] if self.message == self._message_block[0] else (b'\0' + msg if msg else b'')
        return b''.join((MAGIC, struct.pack('<BBHH', version, channels, count, n_tracks),
                         len(msg).to_bytes(3, 'little'), descriptors, bytes([len(title)]), title,
                         self._effects.to_bytes(8, 'little'), tracks, payload, message, self._tail))
