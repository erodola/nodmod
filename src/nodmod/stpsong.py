"""Soundtracker Pro II modules (``.stp``): load, edit, save, and time them.

Soundtracker Pro II (Amiga, 1990s) writes modules signed ``STP3`` in three
versions (0, 1 and 2). ``STPSong`` shares MOD's cells, samples and editing API
(not ``MODSong`` itself). What differs:

- Effects are four hex digits, a command byte and a parameter byte, as
  Soundtracker Pro II shows them (``decode_effect(..., 'stp')`` names them):
  ``4Fxx`` is ProTracker's ``Fxx`` (speed below ``4F20``, tempo from it),
  ``0Fxy`` sets speed ``x`` and a fraction of ``y`` quarter ticks, ``Fxyz``
  sets the tempo from a 12-bit CIA timer value (``443250 / xyz`` BPM, at most
  255), ``12xx`` breaks to row ``xx`` (in hex), ``14xx`` jumps, ``4E6x`` /
  ``4EEx`` are ProTracker's pattern loop and delay, ``0Cxx`` sets the volume.
  Slides store the down step in the high nibble and the up step in the low one.
- The header holds the starting speed (with its fraction) and a CIA timer
  value for the tempo (``443250 / timer`` BPM; 3546 is 125 BPM).
- A fractional speed plays as an extra tick on some rows (every fourth, every
  other or three in four, for 1-3 quarters). The extra tick goes on the first
  channel without a played command, and the fraction is followed through the
  patterns in the order the file stores them, so it carries from one stored
  pattern to the next.
- Version 1 and 2 files store each pattern with its own rows (1-4096) and
  channels; version 0 files give every pattern the header's row count and 4
  channels. Version 2 samples have a finetune (-16 to 15, in 16ths of a
  semitone) and a file path of up to 256 characters (31 in older versions);
  names have up to 30 characters.
- Up to 255 samples (8-bit, loops in bytes). Samples can store several loops
  (loop sequences, played by ``16xx``-``19xx``): they are kept as stored, and
  ``repeat_point`` / ``repeat_len`` are the header's loop. The file stores no
  song title and no restart position.
"""

from __future__ import annotations

import numbers
import array
import copy
import dataclasses
import math
import struct
from typing import Callable, Iterable, TypeVar, cast

from .modsong import _ProTrackerSong, _INV_PERIOD_TABLE, _PAL_CLOCK
from ._effect_helpers import _effect_helper
from .effects import decode_effect
from .playback import RULES, TimingSetup, cell_columns, row_cells
from . import scaling as _scaling
from .song import Song, _InvalidNote, _PlaceholderPatterns, _check_field, _cut_sample_text, _encode_latin1
from ._song_util import _index, _int_in_range, _is_index
from .types import FileSource, FileTarget, Note, Pattern, Sample

__all__ = ['STPNote', 'STPSample', 'STPSong']

_MAGIC = b'STP3'
_HEADER_SIZE = 204
_SAMPLE_HEADER_SIZE = 20
_CIA_FACTOR = 125 * 3546                  # tempo = _CIA_FACTOR / CIA timer value
_DEFAULT_TIMER = 3546                     # 125 BPM
_MAX_SAMPLE_INDEX = 4000                  # sample numbers from here are invalid
_MAX_CHUNK_CHANNELS = 127                 # patterns with more channels are invalid
_MAX_ROWS = 4096                          # patterns play with 1-4096 rows
_PATTERN_CHUNKS = 128                     # versions 1-2: at most 128 patterns are read
_END = 0xFFFF                             # ends the pattern and script lists
_DRUMPAD_SIZE = 34
_DEFAULT_DRUMPAD = bytes(range(1, 18)) + bytes([0x1B]) * 17
_V01_SAMPLE_STRUCT = 82                   # path[31], flags, name[30], header[20]
_NOTE_OFFSET = 24                         # stored note n plays note index n + 24 (n = 24: C-4)
_MAX_NOTE = 95                            # B-9


def stp_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid Soundtracker Pro II module (None if it is)."""
    if len(data) < _HEADER_SIZE:
        return "the file is shorter than the 204-byte header"
    if data[:4] != _MAGIC:
        return "it does not start with 'STP3'"
    version, n_orders = struct.unpack_from('>HB', data, 4)
    if version > 2:
        return f"version {version} (0-2 are known)"
    if n_orders > 128:
        return f"{n_orders} orders (at most 128)"
    timer = struct.unpack_from('>H', data, 140)[0]
    if timer == 0:
        return "the CIA timer value is 0"
    if struct.unpack_from('>H', data, 148)[0] != 50:
        return "the MIDI settings are not 50 bytes long"
    if struct.unpack_from('>H', data, 200)[0] >= _MAX_SAMPLE_INDEX:
        return "too many samples"
    return None


def cia_tempo(timer: int) -> float:
    """The tempo (BPM) of a CIA timer value, rounded to 4 decimals."""
    timer = _index('CIA timer value', timer)   # TypeError for a bool or a non-int
    return math.floor(_CIA_FACTOR / timer * 10000 + 0.5) / 10000


def _note_name(value: int) -> str:
    index = value + _NOTE_OFFSET
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _decode_cell(raw: bytes) -> tuple[str, int, str]:
    """``(note, sample, effect)`` of a stored 4-byte cell (sample, note, command, parameter)."""
    instrument, note, command, param = raw
    period = _note_name(note) if 1 <= note <= _MAX_NOTE else ''
    return period, instrument, f"{command:02X}{param:02X}" if command or param else ''


def _column(pat: Pattern, ch: int) -> Iterable[Note]:
    """The cells of a channel: only those a loaded pattern stores while its grid is not built."""
    stored = pat._stored_cells()
    return stored.get(ch, {}).values() if stored is not None else pat.data[ch]


def _command_plays(command: int, param: int) -> bool:
    """Whether this command plays from the effect column (a fractional speed's extra tick goes elsewhere)."""
    if command & 0xF0 == 0xF0:
        return bool((command & 0x0F) << 8 | param)
    if command in (0x00, 0x01, 0x02):
        return param != 0
    if command in (0x08, 0x1D):
        return param >> 4 != param & 0x0F       # the slide's up and down steps add up
    if command == 0x4E:
        return param >> 4 in (0x6, 0xE)
    return command in (0x03, 0x04, 0x05, 0x06, 0x07, 0x09, 0x0A, 0x0B, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13,
                       0x14, 0x20, 0x21, 0x22, 0x49, 0x4F)


def _timing_command(command: int, param: int) -> tuple[str, int] | None:
    """The played command that matters for timing, in the ProTracker letters the playback rules read, or None."""
    if command & 0xF0 == 0xF0:
        timer = (command & 0x0F) << 8 | param
        return ('F', min(255, math.floor(cia_tempo(timer) + 0.5))) if timer else None
    if command == 0x0F:
        return 'F', param >> 4                  # speed (0 does nothing); the fraction adds extra ticks
    if command == 0x4F:
        return 'F', param                       # speed below 0x20, tempo from it
    if command == 0x12:
        return 'D', param                       # row in hex
    if command == 0x14:
        return 'B', param
    if command == 0x4E and param >> 4 in (0x6, 0xE):
        return 'E', param
    return None


def _effect_bytes(effect: str) -> tuple[int, int]:
    return (int(effect[:2], 16), int(effect[2:], 16)) if effect else (0, 0)


def _read_c_string(chunk: bytes, at: int, limit: int) -> tuple[bytes, int]:
    """A NUL-terminated string of at most ``limit`` bytes (cut there without a NUL) and the position after it."""
    end = chunk.find(b'\x00', at, at + limit)
    if end < 0:
        end = min(at + limit, len(chunk))
        return chunk[at:end], end
    return chunk[at:end], end + 1


def _finetune(byte: int) -> int:
    """The finetune a stored byte plays, in 16ths of a semitone: its low 5 bits, signed."""
    return ((byte & 0x1F) ^ 0x10) - 0x10


class STPNote(Note):
    """A Soundtracker Pro II cell: a note, a sample and a four-digit effect (``C-5 01 4F06``)."""

    __slots__ = ()

    def __repr__(self):
        period = self.period or '---'
        sample = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        return f"{period} {sample} {self.effect or '----'}"


class STPSample(Sample):
    """A Soundtracker Pro II sample: MOD's fields, a ``filename`` (the stored path), and ``finetune``
    in 16ths of a semitone (-16 to 15; version 2 files store it)."""

    def __init__(self):
        super().__init__()
        self.filename = ''


class _STPVolumes(_scaling._Volumes):
    """``scale_volume`` for STP: ``0Cxx`` sets the volume; ``0Dxy`` / ``1Dxy`` slide it (``x`` down, ``y`` up)."""

    SLIDES = frozenset({'volume_slide_down_up', 'fine_volume_slide_down_up'})

    def slides(self, note, factor):
        if not note.effect:
            return []
        info = _scaling._decode(note.effect, self.fmt)
        if info is None or info.name not in self.SLIDES:
            return []
        new = f"{info.command}{_scaling.scale_rate(info.x, factor):X}{_scaling.scale_rate(info.y, factor):X}"
        return [lambda: setattr(note, 'effect', new)] if new != info.raw else [lambda: None]


_STPSongT = TypeVar('_STPSongT', bound='STPSong')   # copy() returns the song's own class


class STPSong(_PlaceholderPatterns, _ProTrackerSong[STPNote]):
    """A Soundtracker Pro II module (``.stp``). See the module docstring for how it differs from MOD."""

    _FORMAT_NAME = 'STP'   # in error messages

    _NOTE_OCTAVES = (2, 9)
    _EFFECT_EXAMPLE = '4F06'
    _CELL_INSTRUMENT_MAX = 255
    _SAMPLE_CLASS = STPSample
    _NOTE_CLASS = STPNote
    SAMPLES = 255
    MAX_SAMPLE_BYTES = 0x0FFFFFFF
    MAX_CHANNELS = 4
    MAX_PATTERNS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = 128
    GLOBAL_EFFECTS = frozenset({'07', '08', '0F', '12', '14', '4E6', '4EE', '4F', 'F'})
    _VOLUMES = _STPVolumes

    def __init__(self) -> None:
        """Create an empty Soundtracker Pro II module (version 2): 4 channels, one 64-row pattern, speed 6, 125 BPM."""
        super().__init__()
        self.patterns = [Pattern(self.ROWS, 4, STPNote)]
        self.samples = [STPSample() for _ in range(self.SAMPLES)]
        self.version = 2
        self.timer = _DEFAULT_TIMER
        self._speed = 6
        self._speed_frac = 0
        self._header_raw = b''
        self._order_raw = bytes(128)
        self._order_count = None
        self._chunks: list = []           # the stored pattern list, in file order
        self._chunks_ended = True         # the list ends with 0xFFFF
        self._scripts_raw = struct.pack('>H', _END) + _DEFAULT_DRUMPAD
        self._sample_order: list[int] = []
        self._extra_samples: dict[int, tuple[bytes, bytes]] = {}   # samples 256-3999: no cell reaches them
        self._tail = b''
        self._stp_ready = True

    _DIFF_PRIVATE = {**_ProTrackerSong._DIFF_PRIVATE, '_speed': 'default_speed', '_speed_frac': 'speed_fraction'}

    @property
    def songname(self) -> str:
        """Soundtracker Pro II files store no title: always empty."""
        return ''

    @songname.setter
    def songname(self, name: str) -> None:
        if name and self.__dict__.get('_stp_ready'):
            raise ValueError("Soundtracker Pro II files store no song title.")

    @property
    def file_extension(self) -> str:
        """File extension used when saving Soundtracker Pro II songs."""
        return 'stp'

    def _tracker_text(self) -> str:
        return f"Soundtracker Pro II v{self.version}"

    def copy(self: _STPSongT) -> _STPSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Speed and tempo ---------------------------------------------------------------

    @property
    def default_speed(self) -> int:
        """Ticks per row the song starts with: the header's speed (0 plays as 6)."""
        return self._speed or 6

    @property
    def speed_fraction(self) -> int:
        """Quarter ticks added to the starting speed (0-3): see :meth:`set_default_speed`."""
        return self._speed_frac & 3

    @property
    def default_tempo(self) -> float:
        """The tempo the header's CIA timer value gives: ``443250 / timer`` BPM (125 for 3546)."""
        return cia_tempo(self.timer)

    @property
    def initial_speed(self) -> int:
        return self.default_speed

    @property
    def initial_tempo(self) -> float:
        return self.default_tempo

    @initial_tempo.setter
    def initial_tempo(self, value: float) -> None:
        self.set_default_tempo(value)

    def set_default_speed(self, speed: int, *, fraction: int | None = None) -> None:
        """Set the speed the song starts with (1-65535 ticks per row) and, optionally, its fraction.

        :param fraction: Quarter ticks to add (0-3): they play as one more
            tick on every fourth row (1), every other row (2) or three rows in four (3).
            ``None`` keeps the current one.
        """
        speed = self._check_range("speed", speed, 1, 0xFFFF)
        if fraction is not None:
            fraction = self._check_range("speed fraction", fraction, 0, 3)
            self._speed_frac = (self._speed_frac & ~3) | fraction
        self._speed = speed
        self._on_mutation()

    def set_default_tempo(self, bpm: float) -> None:
        """Set the starting tempo (about 6.8-443250 BPM): the CIA timer value becomes ``round(443250 / bpm)``."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float, numbers.Real)) or not bpm > 0:
            raise ValueError(f"Invalid tempo {bpm!r} (expected a positive number of BPM).")
        ratio = _CIA_FACTOR / bpm if math.isfinite(bpm) else 0.0
        timer = round(ratio) if ratio < 0x10000 else 0x10000     # a tiny tempo does not overflow round()
        if not 1 <= timer <= 0xFFFF:
            raise ValueError(f"Invalid tempo {bpm} (Soundtracker Pro II plays {_CIA_FACTOR / 0xFFFF:.2f}-"
                             f"{_CIA_FACTOR} BPM).")
        self.timer = timer
        self._on_mutation()

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """``scale_tempo``: the header's timer value and the ``Fxyz`` CIA tempo commands are divided by ``factor``."""
        timer = round(self.timer / factor)
        if not 1 <= timer <= 0xFFFF:
            errors.append(f"the starting tempo {self.default_tempo} would become {_CIA_FACTOR * factor / self.timer:.2f}"
                          " BPM (the CIA timer value takes 1-65535)")
        edits = []
        for p_idx, pat in enumerate(self.patterns):
            for ch, column in enumerate(pat.data):
                for row, cell in enumerate(column):
                    if cell.effect[:1] == 'F':
                        value = int(cell.effect[1:], 16)
                        if not value:
                            continue
                        new = round(value / factor)
                        if not 1 <= new <= 0xFFF:
                            errors.append(f"pattern {p_idx} row {row} channel {ch}: CIA tempo {cell.effect} would "
                                          f"need the timer value {value / factor:.0f} (1-4095)")
                            continue
                        edits.append((cell, f"F{new:03X}"))

        def apply() -> None:
            self.timer = timer
            for cell, effect in edits:
                cell.effect = effect
        return apply

    @staticmethod
    def get_bpm(note_or_effect) -> float | None:
        """The tempo a ``4Fxx`` (from ``4F20``) or ``Fxyz`` (CIA timer value) effect sets, or None."""
        effect = Song._effect_text(note_or_effect).strip()
        if not effect:
            return None
        info = decode_effect(effect, 'stp')
        if info.name == 'tempo':
            return info.value
        if info.name == 'cia_tempo' and info.value:
            return min(255, math.floor(cia_tempo(info.value) + 0.5))
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a ``4F01``-``4F1F`` or ``0Fxy`` (``x`` ticks) effect sets, or None."""
        effect = Song._effect_text(note_or_effect).strip()
        if not effect:
            return None
        info = decode_effect(effect, 'stp')
        if info.name == 'speed' and info.value:
            return info.value
        if info.name == 'fractional_speed' and info.x:
            return info.x
        return None

    def _global_effect_kind(self, effect) -> str:
        effect = self._effect_text(effect).strip().upper()
        if len(effect) != 4:
            return ''
        if effect[0] == 'F':
            return 'F'
        if effect[:3] in ('4E6', '4EE'):
            return effect[:3]
        if effect[:2] == '4F':
            return '4F:speed' if int(effect[2:], 16) < 0x20 else '4F:tempo'
        return effect[:2] if effect[:2] in self.GLOBAL_EFFECTS else ''

    # Volume slides (STP: the down step in the high nibble, the up step in the low one) ------

    @_effect_helper
    def set_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the volume up (positive) or down (negative) on every tick but the first (``0Dxy``: ``x`` down, ``y`` up)."""
        slide = self._check_range("volume slide", slide, -15, 15)
        if not slide:
            raise ValueError("Invalid volume slide 0 (expected -15 to -1 or 1 to 15).")
        value = slide if slide > 0 else -slide << 4
        return self._write_named_effect(sequence_idx, channel, row, 'volume_slide_down_up', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_fine_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                              *, if_occupied: str = 'replace'):
        """Change the volume once, on the first tick, up (positive) or down (negative): ``1Dxy`` (``x`` down, ``y`` up)."""
        slide = self._check_range("fine volume slide", slide, -15, 15)
        if not slide:
            raise ValueError("Invalid fine volume slide 0 (expected -15 to -1 or 1 to 15).")
        value = slide if slide > 0 else -slide << 4
        return self._write_named_effect(sequence_idx, channel, row, 'fine_volume_slide_down_up', value,
                                        if_occupied=if_occupied)

    # Orders, channels and patterns ---------------------------------------------------

    # No restart position is stored (the song restarts at its first order): like MTM, STPSong has no
    # restart-position calls, and view().restart_position is None.

    def add_channel(self, count: int = 1) -> None:
        raise NotImplementedError("Soundtracker Pro II songs keep the channels they have (4 in a new song).")

    def remove_channel(self, channel: int) -> None:
        raise NotImplementedError("Soundtracker Pro II songs keep the channels they have (4 in a new song).")

    def set_n_channels(self, n: int) -> None:
        if n != self.n_channels:
            raise NotImplementedError("Soundtracker Pro II songs keep the channels they have (4 in a new song).")

    def _new_pattern(self, n_rows: int) -> Pattern:
        return Pattern._from_cells(n_rows, self.n_channels, STPNote, {})   # the grid is built when first used

    def _check_rows(self, n_rows: int) -> None:
        if not _is_index(n_rows) or not 1 <= n_rows <= _MAX_ROWS:
            raise ValueError(f"Invalid row count {n_rows!r} (Soundtracker Pro II patterns have 1-{_MAX_ROWS} rows).")
        if self.version == 0 and n_rows != self._v0_rows():
            raise ValueError(f"Version 0 files give every pattern the same row count ({self._v0_rows()}).")

    def _v0_rows(self) -> int:
        return self._header_raw[7] if self._header_raw else self.ROWS

    def add_pattern(self, n_rows: int | None = None) -> int:
        """Append a new empty pattern (1-4096 rows, default 64; version 0: the header's) and add it to the order list."""
        n_rows = (self._v0_rows() if self.version == 0 else self.ROWS) if n_rows is None else n_rows
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        index = len(self.patterns) - 1
        self.pattern_seq.append(index)
        self._sequence_changed()
        self._on_mutation()
        return index

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize the pattern at this order-list position to 1-4096 rows, cutting rows off or adding empty ones
        (version 0 files give every pattern the same row count)."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return
        for column in pat.data:
            del column[n_rows:]
            column.extend(STPNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._own_pattern(pat)                    # a resized placeholder is saved (and played), with its rows
        self._on_mutation()

    def _check_new_pattern(self, new_orders: int = 1) -> None:
        super()._check_new_pattern(new_orders)
        if self.version >= 1 and len(self._save_order()) + 1 > _PATTERN_CHUNKS:
            raise ValueError(f"Soundtracker Pro II files store at most {_PATTERN_CHUNKS} patterns.")

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        try:
            self._check_rows(pat.n_rows)
        except ValueError as exc:
            raise ValueError(f"Source pattern {src_pattern_idx}: {exc}") from None
        super()._check_copied_pattern(pat, src_pattern_idx)    # a copied placeholder is saved

    def _check_detached_pattern(self, clone: Pattern, src_pattern_idx: int) -> None:
        super()._check_detached_pattern(clone, src_pattern_idx)
        delays = self._fine_delays(extra=clone)
        if delays.get(id(self.patterns[src_pattern_idx])) != delays[id(clone)]:
            raise ValueError("Detaching this STP pattern would change its fractional speed in file order.")

    def remove_unused_patterns(self) -> dict[int, int]:
        """See :meth:`Song.remove_unused_patterns`. The patterns keep their order in the file, which
        fractional speeds depend on; a removed pattern that sets the fraction (``0Fxy``,
        ``4F00``-``4F1F``) stays in the file under a number no order can name (256 and up): the
        fraction is still read from it, so the song plays the same."""
        old_patterns, old_order = list(self.patterns), self._save_order()
        mapping = super().remove_unused_patterns()
        if len(mapping) == len(old_patterns):
            return mapping
        spare = iter(idx for idx in range(256, _MAX_SAMPLE_INDEX)
                     if idx not in {entry[1] for entry in old_order if entry[0] == 'raw'})
        chunks: list[tuple] = []
        for entry in old_order:
            if entry[0] == 'pat' and entry[1] in mapping:
                chunks.append(('pat', mapping[entry[1]]))
                continue
            if entry[0] == 'raw' and entry[1] >= 256:
                chunks.append(entry)
                continue
            if entry[0] == 'raw' and entry[1] in mapping:            # a second copy, never played
                chunks.append(('raw', mapping[entry[1]], *entry[2:]))
                continue
            if entry[0] == 'pat':
                pat = old_patterns[entry[1]]
                n_rows, n_ch = pat.n_rows, self._stored_channels(pat)
                body, scanned = self._encode_pattern(pat, entry[1], n_ch), True
            else:
                _, _, n_rows, n_ch, body, scanned = entry
            if scanned and self._sets_fraction(body, n_rows, n_ch):
                chunks.append(('raw', next(spare), n_rows, n_ch, body, True))
        self._chunks = chunks
        return mapping

    @staticmethod
    def _sets_fraction(body: bytes, n_rows: int, n_ch: int) -> bool:
        """Whether stored cells change the speed fraction carried between patterns (``0Fxy``, ``4F00``-``4F1F``)."""
        for at in range(0, n_rows * n_ch * 4, 4):
            command, param = body[at + 2], body[at + 3]
            if command == 0x0F or (command == 0x4F and param < 0x20):
                return True
        return False

    @staticmethod
    def _pattern_is_stored(pat: Pattern) -> bool:
        """Whether the file stores this pattern: loaded or created, or a placeholder written into."""
        return not getattr(pat, '_unstored', False) or any(
            not cell.is_empty() for ch in range(pat.n_channels) for cell in _column(pat, ch))

    def _stored_channels(self, pat: Pattern) -> int:
        """The channels the file stores for a pattern: its own count, more if a cell past it is used."""
        count = getattr(pat, '_stp_channels', None) or self.n_channels
        for ch in range(count, pat.n_channels):
            if any(not cell.is_empty() for cell in _column(pat, ch)):
                count = ch + 1
        return count

    def _save_order(self) -> list:
        """The stored patterns in the order the file holds them: ``('pat', index)`` or a kept chunk.

        Loaded patterns keep their place; new ones follow, by index. Version 0
        files store patterns 0 up to the last one stored.
        """
        if self.version == 0:
            last = max((idx for idx, pat in enumerate(self.patterns) if self._pattern_is_stored(pat)), default=-1)
            return [('pat', idx) for idx in range(last + 1)]
        out, seen = [], set()
        for entry in self._chunks:
            if entry[0] == 'pat':
                if entry[1] >= len(self.patterns) or not self._pattern_is_stored(self.patterns[entry[1]]):
                    continue
                seen.add(entry[1])
            out.append(entry)
        out.extend(('pat', idx) for idx, pat in enumerate(self.patterns)
                   if idx not in seen and self._pattern_is_stored(pat))
        return out

    def set_note(self, sequence_idx: int, channel: int, row: int, sample_idx: int, period: str,
                 effect: str | None = None):
        """Write a note (see :meth:`Song.set_note`): ``C#2`` to ``B-9``, a sample 0-255 and a four-digit effect."""
        super().set_note(sequence_idx, channel, row, sample_idx, period, effect)

    def _canonical_note(self, period: object) -> str:
        note = super()._canonical_note(period)
        if note == 'C-2':                       # stored note 0 is no note: STP's lowest is C#2
            raise ValueError("Invalid STP note 'C-2' (Soundtracker Pro II notes are C#2 to B-9).")
        return note

    def _canonical_effect(self, effect: str) -> str:
        """Return an effect as cells store it (``'4f06'`` -> ``'4F06'``; ``'0000'`` is no effect)."""
        if not isinstance(effect, str):
            raise TypeError(f"An effect must be a string such as {self._EFFECT_EXAMPLE!r} (got {effect!r}).")
        text = effect.strip().upper()
        if text == '':
            return ''
        if len(text) != 4 or any(c not in '0123456789ABCDEF' for c in text):
            raise ValueError(f"Invalid STP effect {effect!r}: expected four hex digits, a command byte and a "
                             f"parameter byte, e.g. {self._EFFECT_EXAMPLE!r}, or '' for none.")
        return '' if text == '0000' else text

    # Samples -------------------------------------------------------------------------

    def _sample_from_wav(self, fname) -> STPSample:
        smp = STPSample()
        source = super()._sample_from_wav(fname)
        smp.waveform = source.waveform
        return smp

    def load_sample_from_raw(self, raw_samples: list[float], sample_idx: int | None = None,
                             input_sr: int | None = None) -> tuple[int, Sample]:
        """See :meth:`MODSong.load_sample_from_raw` (resampled to 8287 Hz, the rate ``C-5`` plays)."""
        idx, smp = super().load_sample_from_raw(raw_samples, sample_idx, input_sr)
        new = STPSample()
        new.waveform = smp.waveform
        self.samples[idx - 1] = new
        return idx, new

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Set a sample's name: at most 30 Latin-1 characters, without NULs (every version stores 30)."""
        smp = self.get_sample(sample_idx)
        if not isinstance(name, str):
            raise TypeError(f"Sample names are strings, not {type(name).__name__}.")
        if len(name) > 30 or '\x00' in name:                 # one byte per character once saved
            raise ValueError(f"Invalid sample name {name!r}: Soundtracker Pro II names have at most 30 characters, "
                             "without NULs.")
        smp.name = name

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        """Set a sample's finetune, -16 to 15 sixteenths of a semitone (version 2 files store it)."""
        finetune = _index('finetune', finetune)   # TypeError for a bool or a non-int
        if self.version < 2 and finetune:
            raise NotImplementedError(f"Version {self.version} files store no finetune (version 2 does).")
        finetune = _int_in_range('finetune', finetune, -16, 15)
        self.get_sample(sample_idx).finetune = finetune

    def _get_effective_sample_rate(self, smp: Sample, period: str = "C-5") -> int:
        """The rate a note plays a sample at: Amiga periods (``C-5`` at 8287 Hz), finetune in 16ths of a semitone."""
        if period is None:
            period = "C-5"
        try:
            note = self._canonical_note(period)
        except (ValueError, TypeError):
            note = ''
        if not note:
            raise _InvalidNote(f"Invalid note {period!r} for an STPSong sample (expected a note of the format, "
                               "e.g. 'C-5').")
        if note in _INV_PERIOD_TABLE:
            base = _PAL_CLOCK / (_INV_PERIOD_TABLE[note] * 2)
        else:
            index = Song.PERIOD_SEQ.index(note[:2]) + 12 * int(note[2])
            base = _PAL_CLOCK / 856 * 2 ** ((index - 60) / 12)
        return int(base * 2 ** (smp.finetune / 192))

    def _check_replacement_sample(self, new, keep_tuning: bool) -> None:
        super()._check_replacement_sample(new, keep_tuning)
        if not isinstance(new, STPSample) and not keep_tuning and bool(getattr(new, 'finetune', 0)):
            raise ValueError("Replace with a Soundtracker Pro II sample, a WAV, or keep_tuning=True: other "
                             "formats' finetune values mean something else.")
        if self.version < 2 and not keep_tuning and bool(getattr(new, 'finetune', 0)):
            raise ValueError(f"The new sample has a finetune; version {self.version} files store none "
                             "(use keep_tuning=True).")

    def copy_sample_from(self, src: Song, src_sample_idx: int, dst_sample_idx: int | None = None) -> int:
        """See :meth:`MODSong.copy_sample_from`. Names and paths the file cannot store are refused (version 0
        and 1 files: names up to 30 characters and paths up to 31, and no finetune; version 2: names up to 30
        and paths up to 256, without NULs)."""
        self._check_same_format(src, 'copy_sample_from')
        src._check_sample_idx(src_sample_idx, 'source ')
        smp = cast(STPSample, src.get_sample(src_sample_idx))   # the same format (checked above)
        if self.version < 2 and smp.finetune:
            raise ValueError(f"Source sample {src_sample_idx} has a finetune; version {self.version} files "
                             "store none.")
        self._check_sample_text(smp)                     # refuse now, not later in save()
        return super().copy_sample_from(src, src_sample_idx, dst_sample_idx)

    # Timing --------------------------------------------------------------------------

    def _fine_delays(self, *, extra: Pattern | None = None) -> dict[int, dict[int, int]]:
        """For each stored pattern (by ``id``), the rows that get an extra tick and the channel it goes on.

        The speed fraction starts at the header's and changes with ``0Fxy`` and
        ``4F00``-``4F1F``, following the patterns in file order.
        """
        frac = self._speed_frac & 0xFF
        out: dict[int, dict[int, int]] = {}
        order = self._save_order()
        patterns = self.patterns
        if extra is not None:
            order.append(('pat', len(patterns)))
            patterns = [*patterns, extra]
        for entry in order:
            cell: Callable[[int, int], tuple[int, int]]   # (row, channel) -> (command, parameter)
            if entry[0] == 'pat':
                pat = patterns[entry[1]]
                n_rows, n_ch = pat.n_rows, self._stored_channels(pat)
                stored = pat._stored_cells()

                def pattern_cell(row: int, ch: int, pat=pat) -> tuple[int, int]:
                    return _effect_bytes(pat.data[ch][row].effect)

                def stored_cell(row: int, ch: int, stored=stored) -> tuple[int, int]:
                    note = stored.get(ch, {}).get(row) if stored is not None else None
                    return _effect_bytes(note.effect) if note is not None else (0, 0)
                cell = pattern_cell if stored is None else stored_cell
            else:
                _, _, n_rows, n_ch, raw, scanned = entry
                if not scanned:
                    continue

                def raw_cell(row: int, ch: int, raw=raw, n_ch=n_ch) -> tuple[int, int]:
                    at = (row * n_ch + ch) * 4
                    return raw[at + 2], raw[at + 3]
                cell = raw_cell
            rows: dict[int, int] = {}
            for row in range(n_rows):
                quarter = frac & 3
                delay = (quarter == 1 and row & 3 == 0) or (quarter == 2 and row & 1 == 0) or \
                    (quarter == 3 and row & 3 != 3)
                for ch in range(n_ch):
                    command, param = cell(row, ch)
                    if command == 0x0F:
                        frac = param & 0x0F
                    elif command == 0x4F and param < 0x20:
                        frac = 0
                    if delay and not _command_plays(command, param):
                        rows[row] = ch
                        delay = False
            if entry[0] == 'pat':
                out[id(pat)] = rows
        return out

    _TIMING_RULES = dataclasses.replace(RULES['mtm'], decimal_break=False, reset_loops_on_jump=True)

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation.

        The generic playback rules, with breaks to a row in hex and the
        extra ticks of fractional speeds (``S61``). Orders naming a pattern
        the file does not store are skipped.
        """
        delays = self._fine_delays()
        channels: dict[int, int] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            n_ch = channels.get(id(pat))
            if n_ch is None:
                n_ch = channels[id(pat)] = self._stored_channels(pat)
            delay = delays.get(id(pat), {}).get(row)
            cells = dict(row_cells(pat, row))
            out = []
            for ch in range(n_ch):
                effect = cells[ch].effect if ch in cells else ''
                if effect:
                    played = _timing_command(*_effect_bytes(effect))
                    if played:
                        out.append((ch, *played))
                if delay == ch:
                    out.append((ch, 'S', 0x61))
            return out

        patterns = [pat if self._pattern_is_stored(pat) else None for pat in self.patterns]
        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.default_speed, tempo=self.default_tempo,
                           restart=0)

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load a Soundtracker Pro II module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded).
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = stp_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a Soundtracker Pro II module: {problem}.")
        self._on_mutation()
        self.load_warnings = []
        self.artist = ''
        self._header_raw = bytes(data[:_HEADER_SIZE])
        self.version, n_orders = struct.unpack_from('>HB', data, 4)
        self._order_raw = bytes(data[8:136])
        self._order_count = n_orders
        self._speed, self._speed_frac, self.timer = struct.unpack_from('>HHH', data, 136)
        n_samples, struct_size = struct.unpack_from('>HH', data, 200)
        pos = _HEADER_SIZE

        def fail(why: str):
            raise NotImplementedError(f"Not a valid Soundtracker Pro II module: {why}.")

        self.samples = [STPSample() for _ in range(self.SAMPLES)]
        self._sample_order = []
        self._extra_samples = {}
        headers: dict[int, tuple[bytes, int]] = {}
        for _ in range(n_samples):
            if pos + 2 > len(data):
                fail("the sample headers are cut short")
            idx = struct.unpack_from('>H', data, pos)[0]
            if idx == 0 or idx >= _MAX_SAMPLE_INDEX:
                fail(f"sample number {idx}")
            start = pos
            pos += 2
            size = struct_size
            if self.version == 2:
                if pos + 4 > len(data):
                    fail("the sample headers are cut short")
                size = (struct.unpack_from('>I', data, pos)[0] - 2) & 0xFFFFFFFF
                pos += 4
            chunk = bytes(data[pos:pos + size])
            pos += len(chunk)
            if self.version >= 1:
                if pos + 2 > len(data):
                    fail("the sample headers are cut short")
                n_loops = struct.unpack_from('>H', data, pos)[0]
                if pos + 2 + 8 * n_loops > len(data):
                    fail(f"sample {idx}'s loop list is cut short")
                pos += 2 + 8 * n_loops
            raw = bytes(data[start:pos])
            length = self._parse_sample_chunk(STPSample(), chunk)[1]
            headers[idx] = (raw, length)
            self._sample_order.append(idx)

        self._chunks = []
        self._chunks_ended = False
        n_channels = 4
        pattern_rows = data[7]
        stored: dict[int, Pattern] = {}
        if self.version == 0:
            if pos + 2 > len(data):
                fail("the pattern count is missing")
            count = struct.unpack_from('>H', data, pos)[0]
            pos += 2
            size = pattern_rows * 16
            for p_idx in range(count):
                if pos + size > len(data):
                    self.load_warnings.append(f"The file ends inside pattern {p_idx}; it and the ones after it "
                                              "are not stored.")
                    break
                if 1 <= pattern_rows:
                    stored[p_idx] = self._read_pattern(bytes(data[pos:pos + size]), pattern_rows, 4)
                pos += size
        else:
            for _ in range(_PATTERN_CHUNKS):
                if pos + 2 > len(data):
                    break
                p_idx = struct.unpack_from('>H', data, pos)[0]
                if p_idx == _END:
                    pos += 2
                    self._chunks_ended = True
                    break
                if pos + 6 > len(data):
                    break
                n_rows, ch = struct.unpack_from('>HH', data, pos + 2)
                if ch > _MAX_CHUNK_CHANNELS:
                    fail(f"pattern {p_idx} has {ch} channels")
                size = n_rows * ch * 4
                if pos + 6 + size > len(data):
                    self.load_warnings.append(f"The file ends inside pattern {p_idx}; it and the ones after it "
                                              "are not loaded.")
                    break
                body = bytes(data[pos + 6:pos + 6 + size])
                pos += 6 + size
                n_channels = max(n_channels, ch)
                if p_idx < self.MAX_PATTERNS and 1 <= n_rows <= _MAX_ROWS and p_idx not in stored:
                    stored[p_idx] = self._read_pattern(body, n_rows, ch)
                    self._chunks.append(('pat', p_idx))
                else:
                    # Never played: a pattern number past 255, an empty or too long pattern, or one stored twice.
                    scanned = p_idx < _MAX_SAMPLE_INDEX and 1 <= n_rows <= _MAX_ROWS
                    self._chunks.append(('raw', p_idx, n_rows, ch, body, scanned))
                    self.load_warnings.append(f"Pattern {p_idx} ({n_rows} rows) cannot be played; it is kept "
                                              "as stored.")
        self._n_channels = n_channels
        for pat in stored.values():
            self._widen(pat)

        seq = list(self._order_raw[:n_orders])
        top = max([*stored, *seq], default=0)
        self.patterns = []
        for p_idx in range(top + 1):
            found = stored.get(p_idx)
            if found is None:
                found = self._new_pattern(self.ROWS)
                found._unstored = True
            self.patterns.append(found)
        self.pattern_seq = seq

        after_patterns = pos
        if self.version > 0:
            while pos + 2 <= len(data):
                number = struct.unpack_from('>H', data, pos)[0]
                pos += 2
                if number == _END:
                    break
                if pos + 6 > len(data):
                    pos = len(data)
                    break
                pos += 6 + struct.unpack_from('>I', data, pos + 2)[0]
            pos = min(pos + _DRUMPAD_SIZE, len(data))
        self._scripts_raw = bytes(data[after_patterns:pos])

        for idx in range(1, max(headers, default=0) + 1):
            if idx not in headers:
                continue
            raw, length = headers[idx]
            body = bytes(data[pos:pos + length]) if length else b''
            pos += len(body)
            if len(body) < length:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx}", length, len(body))
                                          if body else f"Sample {idx} has no data in the file; it is silent.")
            if idx > self.SAMPLES:
                self._extra_samples[idx] = (raw, body)
                continue
            smp = self.samples[idx - 1]
            self._parse_sample_chunk(smp, self._sample_chunk_of(raw))
            smp.waveform = array.array('b', body)
            smp.repeat_point, smp.repeat_len = self._played_loop(len(body), *smp._stp_loop)
            smp._stp_raw = raw
            smp._stp_layout = self._sample_layout()
            smp._stp_body = body
            smp._stp_cut = len(body) < length          # the file ends inside it
            smp._stp_fields = self._sample_fields(smp)
        self._tail = bytes(data[pos:])
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist = named[0]
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    def _read_pattern(self, body: bytes, n_rows: int, n_ch: int) -> Pattern:
        cells: dict[int, dict[int, STPNote]] = {}
        for row in range(n_rows):
            for ch in range(n_ch):
                at = (row * n_ch + ch) * 4
                period, instrument, effect = _decode_cell(body[at:at + 4])
                if period or instrument or effect:
                    cells.setdefault(ch, {})[row] = STPNote(instrument, period, effect)
        # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
        pat = Pattern._from_cells(n_rows, n_ch, STPNote, cells)
        pat._stp_raw = (n_rows, n_ch, body)
        pat._stp_channels = n_ch
        return pat

    def _widen(self, pat: Pattern) -> None:
        """Give a pattern the song's channel count (the file can store fewer for it)."""
        if pat._stored_cells() is None:
            for _ in range(pat.n_channels, self.n_channels):
                pat.data.append([STPNote() for _ in range(pat.n_rows)])
        pat.n_channels = self.n_channels       # (a grid not built yet gets empty channels when it is)

    def _sample_layout(self) -> tuple[int, int | None]:
        """How this song stores a sample header: its version and, before version 2, the header size."""
        if self.version == 2:
            return 2, None
        return self.version, struct.unpack_from('>H', self._header_raw, 202)[0] if self._header_raw else \
            _V01_SAMPLE_STRUCT

    def _stored_entry(self, smp: STPSample, idx: int) -> bytes | None:
        """A sample's loaded header entry, renumbered to ``idx``, or None if this song cannot reuse it
        (a new sample, or one loaded from a file storing headers another way)."""
        raw = getattr(smp, '_stp_raw', None)
        if raw is None or getattr(smp, '_stp_layout', None) != self._sample_layout():
            return None
        return struct.pack('>H', idx) + raw[2:]

    def _sample_chunk_of(self, raw: bytes) -> bytes:
        """The header chunk inside a stored sample entry (after its number, and its size in version 2)."""
        if self.version == 2:
            size = (struct.unpack_from('>I', raw, 2)[0] - 2) & 0xFFFFFFFF
            return raw[6:6 + size]
        size = struct.unpack_from('>H', self._header_raw, 202)[0]
        return raw[2:2 + size]

    def _parse_sample_chunk(self, smp: STPSample, chunk: bytes) -> tuple[STPSample, int]:
        """Read a sample header chunk into ``smp``; return it and the stored length."""
        if self.version < 2:
            path, name, at = chunk[:31], chunk[32:62], 62
            path, name = path.split(b'\x00', 1)[0], name.split(b'\x00', 1)[0]
        else:
            path, at = _read_c_string(chunk, 0, 257)
            at += 1                                    # flags
            name, at = _read_c_string(chunk, at, 31)
            at += at % 2
        header = chunk[at:at + _SAMPLE_HEADER_SIZE].ljust(_SAMPLE_HEADER_SIZE, b'\x00')
        length, volume, _, loop_start, loop_length, _, _, finetune, _ = struct.unpack('>IBBIIHHBB', header)
        smp.filename = path.decode('latin-1')
        smp.name = name.decode('latin-1')
        smp.volume = min(volume, 64)
        smp.finetune = _finetune(finetune) if self.version == 2 else 0
        smp._stp_loop = (loop_start, loop_length)
        smp._stp_header_at = at
        return smp, length

    @staticmethod
    def _played_loop(length: int, loop_start: int, loop_length: int) -> tuple[int, int]:
        """``(repeat_point, repeat_len)`` played from a stored loop (in bytes), ``(0, 0)`` for none."""
        if length <= 0:
            return 0, 0
        start, end = loop_start, loop_start + loop_length
        if start >= length:
            start = length - 1
        end = min(end, length)
        if start > end or end <= start:
            return 0, 0
        return start, end - start

    # Saving --------------------------------------------------------------------------

    @staticmethod
    def _sample_fields(smp: STPSample) -> tuple:
        return (smp.name, smp.filename, smp.volume, smp.finetune, smp.repeat_point, smp.repeat_len,
                bytes(array.array('b', smp.waveform)))

    def _check_sample_text(self, smp: STPSample, idx: int | None = None) -> tuple[bytes, bytes]:
        """The encoded ``(name, path)``, or a ``ValueError`` when the file's version cannot store them."""
        where = '' if idx is None else f"Sample {idx}: "
        name = _encode_latin1(smp.name, 'Sample name')
        path = _encode_latin1(smp.filename, 'Sample path')
        if self.version < 2:
            if len(name) > 30 or len(path) > 31:
                raise ValueError(f"{where}version {self.version} files store names of up to 30 "
                                 "characters and paths of up to 31.")
        # names are read up to 31 bytes and paths up to 257: the closing NUL must fall inside them
        elif b'\x00' in name or b'\x00' in path or len(name) > 30 or len(path) > 256:
            raise ValueError(f"{where}names have at most 30 characters and paths 256, without NULs.")
        return name, path

    def _sample_entry(self, smp: STPSample, idx: int) -> tuple[bytes, bytes]:
        """``(stored header entry, data)`` of one sample: the loaded bytes while nothing changed."""
        raw = self._stored_entry(smp, idx)
        if raw is not None and getattr(smp, '_stp_fields', None) == self._sample_fields(smp) and (
                not getattr(smp, '_stp_cut', False) or self._is_last_data(idx)):
            return raw, smp._stp_body     # a cut sample's stored length holds only while no data follows
        body = bytes(array.array('b', smp.waveform))
        if len(body) > self.MAX_SAMPLE_BYTES:
            raise ValueError(f"Sample {idx} is {len(body)} bytes long (at most {self.MAX_SAMPLE_BYTES}).")
        if smp.finetune and self.version < 2:
            raise ValueError(f"Sample {idx} has a finetune; version {self.version} files store none.")
        if not -16 <= smp.finetune <= 15:
            raise ValueError(f"Sample {idx} finetune {smp.finetune} (expected -16 to 15).")
        self._check_range(f"Sample {idx} volume", smp.volume, 0, 64)
        chunk = self._sample_chunk_of(raw) if raw is not None else b''
        old = STPSample()
        if chunk:
            self._parse_sample_chunk(old, chunk)
        at = getattr(old, '_stp_header_at', None)
        header = bytearray(chunk[at:at + _SAMPLE_HEADER_SIZE].ljust(_SAMPLE_HEADER_SIZE, b'\x00')
                           if at is not None else bytes(_SAMPLE_HEADER_SIZE))
        struct.pack_into('>I', header, 0, len(body))
        if not chunk or min(header[4], 64) != smp.volume:
            header[4] = smp.volume
        if (smp.repeat_point, smp.repeat_len) != self._played_loop(len(body), *getattr(old, '_stp_loop', (0, 0))):
            if smp.repeat_len:
                _check_field(f"Sample {idx} loop start", smp.repeat_point, 0, 0xFFFFFFFF)
            _check_field(f"Sample {idx} loop length", smp.repeat_len, 0, 0xFFFFFFFF)
            struct.pack_into('>II', header, 6, smp.repeat_point if smp.repeat_len else 0, smp.repeat_len)
        if self.version == 2 and (not chunk or _finetune(header[18]) != smp.finetune):
            header[18] = smp.finetune & 0xFF
        name, path = self._check_sample_text(smp, idx)
        if self.version < 2:
            flags = chunk[31:32] if len(chunk) > 31 else b'\x00'
            names_kept = chunk and old.name == smp.name and old.filename == smp.filename
            front = chunk[:62] if names_kept else path.ljust(31, b'\x00') + flags + name.ljust(30, b'\x00')
            size = struct.unpack_from('>H', self._header_raw, 202)[0] if self._header_raw else _V01_SAMPLE_STRUCT
            body_chunk = (front + bytes(header) + chunk[82:]).ljust(size, b'\x00')
            if len(body_chunk) > size:
                raise ValueError(f"Sample {idx}'s header does not fit the file's {size}-byte sample headers.")
            entry = struct.pack('>H', idx) + body_chunk
        else:
            if chunk and old.name == smp.name and old.filename == smp.filename:
                front = chunk[:at]
            else:
                flag_at = _read_c_string(chunk, 0, 257)[1]
                flags = chunk[flag_at:flag_at + 1] or b'\x00'
                front = path + b'\x00' + flags + name + b'\x00'
                front += b'\x00' * (len(front) % 2)
            rest = chunk[at + _SAMPLE_HEADER_SIZE:] if at is not None else b''
            body_chunk = front + bytes(header) + rest
            entry = struct.pack('>HI', idx, len(body_chunk) + 2) + body_chunk
        if self.version >= 1:
            loops = self._kept_loops(raw, smp) if raw is not None else None
            entry += loops if loops is not None else struct.pack('>H', 0)
        return entry, body

    def _kept_loops(self, raw: bytes, smp: STPSample) -> bytes | None:
        """A sample's stored loop list, while its data and loop are unchanged (else None: no list)."""
        chunk = self._sample_chunk_of(raw)
        start = (6 if self.version == 2 else 2) + len(chunk)
        n_loops = struct.unpack_from('>H', raw, start)[0]
        fields = getattr(smp, '_stp_fields', None)
        if fields is not None and fields[4:] == self._sample_fields(smp)[4:]:
            return raw[start:start + 2 + 8 * n_loops]
        return None

    def _encode_cell(self, cell: Note, where: str) -> bytes:
        try:
            effect = self._canonical_effect(cell.effect)
            period = self._canonical_note(cell.period) if cell.period else ''
            self._check_cell_instrument(cell.instrument_idx)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}: {exc}") from None
        note = 0
        if period:
            note = Song.PERIOD_SEQ.index(period[:2]) + 12 * int(period[2]) - _NOTE_OFFSET
            if not 1 <= note <= _MAX_NOTE:
                raise ValueError(f"{where}: note {period} (Soundtracker Pro II: C#2 to B-9).")
        command, param = _effect_bytes(effect)
        return bytes([cell.instrument_idx, note, command, param])

    def _encode_pattern(self, pat: Pattern, p_idx: int, n_ch: int) -> bytes:
        stored = getattr(pat, '_stp_raw', None)
        raw = stored[2] if stored is not None and stored[0] == pat.n_rows and stored[1] == n_ch else None
        out = bytearray()
        data = cell_columns(pat, STPNote())     # (the grid is not built)
        for row in range(pat.n_rows):
            for ch in range(n_ch):
                cell = data[ch][row]
                if raw is not None:
                    at = (row * n_ch + ch) * 4
                    old = raw[at:at + 4]
                    if _decode_cell(old) == (cell.period, cell.instrument_idx, cell.effect):
                        out += old    # unchanged: keep the bytes the player ignores
                        continue
                out += self._encode_cell(cell, f"Pattern {p_idx}, row {row}, channel {ch}")
        return bytes(out)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a Soundtracker Pro II module (unchanged parts keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        seq = list(self.pattern_seq)
        if len(seq) > 128:
            raise ValueError(f"Soundtracker Pro II order lists hold at most 128 orders ({len(seq)} given).")
        self._check_saved_orders(255, "Soundtracker Pro II orders name patterns 0-255")
        if not 0 <= self._speed <= 0xFFFF or not 1 <= self.timer <= 0xFFFF:
            raise ValueError(f"Invalid speed {self._speed} or CIA timer value {self.timer}.")

        header = bytearray(self._header_raw or self._new_header())
        raw_orders = self._order_raw
        if self._order_count is not None and list(raw_orders[:self._order_count]) == seq:
            orders = raw_orders
        else:
            orders = bytes(seq) + raw_orders[len(seq):]
        header[6] = len(seq)
        header[8:136] = orders[:128].ljust(128, b'\x00')
        struct.pack_into('>HHH', header, 136, self._speed, self._speed_frac, self.timer)

        patterns: bytes | bytearray = bytearray()
        order = self._save_order()
        if self.version == 0:
            rows = header[7]
            for _, p_idx in order:
                pat = self.patterns[p_idx]
                if pat.n_rows != rows or self._stored_channels(pat) > 4:
                    raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {self._stored_channels(pat)} channels; "
                                     f"version 0 patterns are {rows} x 4.")
                patterns += self._encode_pattern(pat, p_idx, 4)
            patterns = struct.pack('>H', len(order)) + patterns
        else:
            if len(order) > _PATTERN_CHUNKS:
                raise ValueError(f"Soundtracker Pro II files store at most {_PATTERN_CHUNKS} patterns "
                                 f"({len(order)} to store).")
            for entry in order:
                if entry[0] == 'raw':
                    _, p_idx, n_rows, n_ch, body, _ = entry
                else:
                    p_idx = entry[1]
                    pat = self.patterns[p_idx]
                    n_rows, n_ch = pat.n_rows, self._stored_channels(pat)
                    body = self._encode_pattern(pat, p_idx, n_ch)
                patterns += struct.pack('>HHH', p_idx, n_rows, n_ch) + body
            if len(order) < _PATTERN_CHUNKS:
                patterns += struct.pack('>H', _END)    # none after the 128th: reading stops there

        entries = []
        # Loaded entries keep their place while their slot still holds them (samples moved or emptied
        # by an edit leave it); slots with something to store follow, by number.
        indices = [idx for idx in self._sample_order if idx in self._extra_samples
                   or self._stored_entry(self.samples[idx - 1], idx) is not None
                   or self._sample_has_content(self.samples[idx - 1])]
        indices += [idx for idx in range(1, self.SAMPLES + 1) if idx not in indices
                    and self._sample_has_content(self.samples[idx - 1])]
        bodies = {}
        for idx in indices:
            if idx in self._extra_samples:
                entry, body = self._extra_samples[idx]
            else:
                entry, body = self._sample_entry(self.samples[idx - 1], idx)
            entries.append(entry)
            bodies[idx] = body
        struct.pack_into('>H', header, 200, len(entries))
        data = b''.join(bodies[idx] for idx in sorted(bodies))

        out = bytes(header) + b''.join(entries) + bytes(patterns)
        if self.version > 0:
            out += self._scripts_raw
        out += data + self._tail
        return out

    def _is_last_data(self, idx: int) -> bool:
        """Whether no sample after ``idx`` stores data (the file's data are in sample order)."""
        return not any(len(smp.waveform) for smp in self.samples[idx:]) and \
            not any(body for _, body in self._extra_samples.values())

    @staticmethod
    def _sample_has_content(smp: STPSample) -> bool:
        return bool(len(smp.waveform) or smp.name or smp.filename)

    def _new_header(self) -> bytes:
        header = bytearray(_HEADER_SIZE)
        header[:4] = _MAGIC
        struct.pack_into('>HBB', header, 4, self.version, 0, self.ROWS)
        struct.pack_into('>H', header, 148, 50)
        struct.pack_into('>H', header, 202, 4 if self.version == 2 else _V01_SAMPLE_STRUCT)
        return bytes(header)
