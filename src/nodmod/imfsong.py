"""Imago Orpheus modules (``.imf``): load, edit, save, and time them.

Imago Orpheus (1994-1996, DOS) has 1-32 channels, patterns of 1-256 rows,
up to 256 orders and up to 255 instruments. Like FastTracker 2 (XM), each
instrument holds its own samples (8- or 16-bit, with forward or ping-pong
loops) and a note map that picks one of them for each note, with volume,
panning and filter envelopes. ``IMFSong`` follows ``XMSong``'s instrument API:
samples are numbered within their instrument (``get_sample(instrument, sample)``).
What differs:

- Each cell has two effect columns, ``effect`` and ``effect2``, in Imago
  Orpheus's own letters (``1xx`` speed, ``2xx`` tempo, ``Cxx`` volume,
  ``Txx`` jump, ``Uxx`` break to a hexadecimal row, ``Xxy`` extended commands;
  ``decode_effect(..., 'imf')`` names them). :meth:`IMFSong.set_effect2` and
  ``set_note(..., effect2=...)`` write the second one, and the effect helpers
  write into it with ``if_occupied='second_column'``. Cells have no volume column.
- Notes run from ``C-1`` to ``B-9`` (octave numbers as in IT), or ``'off'``.
  A sample's rate (``c5speed``) is the rate ``C-5`` plays it at.
- A cell plays one of its effects, and the other as a volume command when it
  fits there; when it does not, the lower-ranked one is lost. The
  timing follows: a speed, tempo, jump or break that loses to another command
  does not play. ``Xex`` with ``x`` from 4 plays as a pattern delay of ``x`` rows.
- Each channel has a name, a starting panning (0-255), chorus and reverb
  levels, and a status: enabled, muted, or disabled (its global effects are
  ignored). The file stores no channel count: it ends at the last channel that
  is not disabled.
"""

from __future__ import annotations

import array
import copy
import functools
import struct
import sys
from typing import Any, Iterable, Iterator, TypeVar, cast

from . import _wav
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .effects import _UNNAMED_EFFECT_BASE, _unnamed_effect_command
from .instrument_memory import InstrumentMemoryMixin
from .playback import ORDER_SKIP, TimingSetup, is_blank
from .song import (Song, _Padding, _PlaceholderPatterns, _cut_sample_text, _encode_latin1, _frames_to_load,
                   _rebuild_order_list)
from .types import FileSource, FileTarget, Note, Pattern, Sample, normalize_loop_type
from .views import CellView, SampleView

__all__ = ['IMFEnvelope', 'IMFInstrument', 'IMFNote', 'IMFSample', 'IMFSong']

_SIGNATURE = b'IM10'
_HEADER_SIZE = 576
_CHANNEL_SIZE = 16
_INSTRUMENT_SIZE = 384
_SAMPLE_HEADER_SIZE = 64
_ORDER_SKIP = 0xFF          # "+++": an order entry that is skipped
_NOTE_OFF = 160
_NO_NOTE = 255
_COMMANDS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'   # command byte -> letter (1-0x23)
_LAST_COMMAND = 0x23
_SMP_LOOP = 0x01
_SMP_PINGPONG = 0x02
_SMP_16BIT = 0x04
_SMP_PANNING = 0x08
_ENV_ON = 0x01
_ENV_SUSTAIN = 0x02
_ENV_LOOP = 0x04
_ENV_KINDS = ('volume', 'panning', 'filter')
_STATUS_ENABLED, _STATUS_MUTED, _STATUS_DISABLED = 0, 1, 2
_MAP_NOTES = 120            # note map entries, from C-1
_FIRST_MAP_NOTE = 12        # the map starts at C-1 (note index octave * 12 + semitone)
_PLAYED_MAP_NOTES = 108     # entries C-1 to B-9; the last 12 are not used
_MAX_LOADED_ROWS = 4096     # patterns of 0 rows or more than this are skipped
_EMPTY_CELL = ('', 0, '', '')


def imf_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid Imago Orpheus module (None if it is)."""
    if len(data) < _HEADER_SIZE:
        return f"the file is shorter than the {_HEADER_SIZE}-byte header"
    if data[60:64] != _SIGNATURE:
        return "no IM10 signature at offset 60"
    n_orders, n_patterns, n_instruments = struct.unpack_from('<3H', data, 32)
    if n_orders > 256:
        return f"{n_orders} orders (at most 256)"
    if n_instruments > 255:
        return f"{n_instruments} instruments (at most 255)"
    if data[49] < 32:
        return f"starting tempo {data[49]} (32-255)"
    if data[50] > 64:
        return f"master volume {data[50]} (0-64)"
    if not 4 <= data[51] <= 127:
        return f"amplification {data[51]} (4-127)"
    statuses = [data[64 + _CHANNEL_SIZE * ch + 15] for ch in range(32)]
    if any(status > _STATUS_DISABLED for status in statuses):
        return f"a channel status of {max(statuses)} (0-2)"
    if all(status == _STATUS_DISABLED for status in statuses):
        return "every channel is disabled"
    if len(data) < _HEADER_SIZE + 256 + 4 * n_patterns + _INSTRUMENT_SIZE * n_instruments:
        return "the file ends before its patterns and instruments"
    return None


def _channel_count(statuses) -> int:
    """The channels a file has: up to the last one that is not disabled."""
    return max(ch + 1 for ch, status in enumerate(statuses) if status != _STATUS_DISABLED)


def _decode_text(raw: bytes) -> str:
    """A NUL-terminated text field: its last byte always ends the text."""
    return raw[:-1].split(b'\x00', 1)[0].decode('latin-1')


def _note_name(value: int) -> str:
    """A stored note byte as cells hold it (octave nibble + 1, semitone nibble)."""
    if value == _NOTE_OFF:
        return 'off'
    index = (value >> 4) * 12 + (value & 0x0F) + _FIRST_MAP_NOTE
    if value == _NO_NOTE or index > 119:
        return ''
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _effect_text(command: int, param: int) -> str:
    if command == 0:
        return ''
    letter = _COMMANDS[command] if command <= _LAST_COMMAND else chr(_UNNAMED_EFFECT_BASE + command)
    return f"{letter}{param:02X}"


def _effect_bytes(text: str) -> tuple[int, int]:
    """``(command, parameter)`` of a cell's effect text (``''``: no command)."""
    if not text:
        return 0, 0
    command = _unnamed_effect_command(text[0])
    if command is None:
        command = _COMMANDS.index(text[0])
    return command, int(text[1:], 16)


def _read_pattern(data: bytes, pos: int, n_channels: int):
    """``(stored bytes, rows, {channel: {row: cell key}}, next position)`` of the pattern at ``pos``.

    Bytes past the end of the file read as 0 (so an
    unfinished pattern ends in empty rows), and cells of channels past the
    song's are read and dropped.
    """
    length, n_rows = struct.unpack_from('<2H', data, pos)
    end = pos + length if length >= 4 else len(data)
    chunk = data[pos + 4:end]
    size = len(chunk)

    def get(q: int, n: int) -> bytes:
        part = chunk[q:q + n]
        return part + bytes(n - len(part))

    cells: dict[int, dict[int, list]] = {}
    q = row = 0
    while row < n_rows:
        mask = chunk[q] if q < size else 0
        q += 1
        if mask == 0:
            row += 1
            continue
        channel = mask & 0x1F
        cell = cells.setdefault(channel, {}).setdefault(row, ['', 0, '', ''])
        if mask & 0x20:
            note, inst = get(q, 2)
            q += 2
            cell[0], cell[1] = _note_name(note), inst
        if mask & 0xC0 == 0xC0:
            c1, p1, c2, p2 = get(q, 4)
            q += 4
            cell[2], cell[3] = _effect_text(c1, p1), _effect_text(c2, p2)
        elif mask & 0xC0:
            command, param = get(q, 2)
            q += 2
            cell[2 if mask & 0x40 else 3] = _effect_text(command, param)
    keys = {ch: {r: tuple(cell) for r, cell in rows.items() if tuple(cell) != _EMPTY_CELL}
            for ch, rows in cells.items() if ch < n_channels}
    return bytes(data[pos:end]), n_rows, {ch: rows for ch, rows in keys.items() if rows}, min(end, len(data))


def _decode_pcm(raw: bytes, wide: bool) -> array.array:
    out = array.array('h' if wide else 'b')
    out.frombytes(raw[:len(raw) - len(raw) % 2] if wide else raw)
    if wide and sys.byteorder == 'big':
        out.byteswap()
    return out


def _encode_pcm(waveform, wide: bool) -> bytes:
    data = array.array('h' if wide else 'b', waveform)
    if wide and sys.byteorder == 'big':
        data.byteswap()
    return data.tobytes()


# How a cell's two effects play. The timing plays each cell with one effect column and a
# volume column: both effects become commands (named as below), one stays in the effect
# column and the other moves to the volume column if it fits there; if it does not,
# the lower-ranked one is lost.
_KINDS = ('NONE', 'SPEED', 'TEMPO', 'TONE', 'TONE_VOL', 'VIBRATO', 'VIBRATO_VOL', 'FINEVIBRATO', 'TREMOLO',
          'ARPEGGIO', 'PANNING', 'PANNINGSLIDE', 'VOLUME', 'VOLSLIDE', 'VOLSLIDE', 'FINETUNE', 'NOTESLIDEUP',
          'NOTESLIDEDOWN', 'PORTA_UP', 'PORTA_DOWN', 'PORTA_UP', 'PORTA_DOWN', 'MIDI', 'MIDI', 'OFFSET', 'NONE',
          'KEYOFF', 'RETRIG', 'TREMOR', 'JUMP', 'BREAK', 'GLOBALVOL', 'GLOBALVOLSLIDE', 'CMDEX', 'NONE', 'NONE')
_WEIGHTS = {kind: idx for idx, kind in enumerate((
    'NONE', 'KEYOFF', 'TREMOLO', 'FINEVIBRATO', 'VIBRATO', 'FINETUNE', 'CMDEX', 'MIDI', 'PANNINGSLIDE', 'PANNING',
    'NOTESLIDEUP', 'NOTESLIDEDOWN', 'PORTA_UP', 'PORTA_DOWN', 'VOLSLIDE', 'VIBRATO_VOL', 'VOLUME', 'OFFSET',
    'TREMOR', 'RETRIG', 'ARPEGGIO', 'TONE', 'TONE_VOL', 'GLOBALVOLSLIDE', 'GLOBALVOL', 'TEMPO', 'SPEED',
    'JUMP', 'BREAK'))}
_ABSOLUTE = frozenset({'ARPEGGIO', 'PANNING', 'OFFSET', 'JUMP', 'VOLUME', 'BREAK', 'SPEED', 'TEMPO', 'GLOBALVOL',
                       'KEYOFF', 'MIDI', 'FINETUNE'})
_IT_TONE_PORTAMENTO = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)
_EXTENDED = {0x3: 0x20, 0x5: 0x30, 0x8: 0x40, 0xA: 0xB0, 0xB: 0xE0}   # X3x, X5x, X8x, XAx, XBx as S3M's Sxy


def _translate(command: int, param: int) -> tuple[str, int]:
    """The command one stored IMF effect plays as: ``(kind, param)``, a kind from ``_KINDS``."""
    if command > _LAST_COMMAND:
        return 'NONE', param
    if command == 0x0E:                                  # fine volume slide
        if param == 0xF0:
            param = 0xEF
        elif param == 0x0F:
            param = 0xFE
        elif param & 0xF0:
            param |= 0x0F
        elif param:
            param |= 0xF0
    elif command == 0x0F:
        param ^= 0x80
    elif command in (0x14, 0x15):                        # fine and extra fine portamento
        param = 0xF0 | param >> 4 if param >> 4 else param | 0xE0
    elif command == 0x16:
        param = (0xFF - param) // 2
    elif command == 0x17:
        param = 0x80 | (param & 0x0F)
    elif command == 0x1F:
        param = min(param * 2, 0xFF)
    elif command == 0x21:
        sub = param >> 4
        if sub in _EXTENDED:
            param = _EXTENDED[sub] | (param & 0x0F)
        elif sub == 0xE:                                 # ignore envelope; XE4-XEF stay SE4-SEF (row delays)
            param = {0: 0x77, 1: 0x77, 2: 0x79, 3: 0x7B}.get(param & 0x0F, param)
        elif sub not in (0x0, 0xC, 0xD):
            return 'NONE', param
    return _KINDS[command], param


def _fits_volume_column(kind: str, param: int, force: bool) -> bool:
    """Whether this command can move to the volume column (with ``force``, also at a loss of precision)."""
    if kind in ('VOLUME', 'PANNING'):
        return True
    if kind in ('PORTA_UP', 'PORTA_DOWN'):
        return force or (not param & 3 and param < 0xE0)
    if kind == 'TONE':
        return param >= 0xF0 or force or param in _IT_TONE_PORTAMENTO
    if kind == 'VIBRATO':
        return force or (param & 0x0F <= 9 and not param & 0xF0)
    if kind == 'FINEVIBRATO':
        return force or not param
    if kind == 'VOLSLIDE':
        return bool(param) and (not param & 0x0F or not param & 0xF0 or param & 0x0F == 0x0F
                                or param & 0xF0 == 0xF0)
    if kind == 'CMDEX':
        return param & 0xF0 == 0x80 or (param >= 0x9E and param & 0xF0 == 0x90 and force)
    return False


def _is_global(kind: str, param: int) -> bool:
    """Whether a command acts on the whole song rather than its channel, among those IMF effects play as."""
    return kind in ('SPEED', 'TEMPO', 'JUMP', 'BREAK', 'GLOBALVOL', 'GLOBALVOLSLIDE', 'MIDI') or (
        kind == 'CMDEX' and param & 0xF0 in (0x60, 0x90, 0xB0, 0xE0))


@functools.lru_cache(maxsize=4096)
def _loaded_effect(effect: str, effect2: str) -> tuple[str, int]:
    """The command a cell's two effects leave in the effect column."""
    if not (effect and effect2):
        kind, param = _translate(*_effect_bytes(effect or effect2))
        return ('NONE', 0) if kind == 'VOLUME' else (kind, param)   # a lone volume goes to the volume column
    c1, p1 = _translate(*_effect_bytes(effect))
    c2, p2 = _translate(*_effect_bytes(effect2))
    if c1 == c2 and c1 in _ABSOLUTE:
        c2 = 'NONE'
    for n in range(4):
        if c1 == 'NONE' or _fits_volume_column(c1, p1, n > 1):
            return c2, p2
        c1, p1, c2, p2 = c2, p2, c1, p1
    if _WEIGHTS[c1] > _WEIGHTS[c2]:
        c1, p1, c2, p2 = c2, p2, c1, p1
    if c2 == 'OFFSET':
        return c1, p1          # the offset goes to the volume column
    return c2, p2


@functools.lru_cache(maxsize=4096)
def _timing_command(effect: str, effect2: str, disabled: bool) -> tuple[str, int] | None:
    """The speed, tempo, jump, break, loop or delay a loaded cell plays, in the playback simulation's terms."""
    kind, param = _loaded_effect(effect, effect2)
    if disabled and _is_global(kind, param):
        return None                                      # a disabled channel's global commands are dropped
    if kind == 'SPEED':
        return 'A', param
    if kind == 'TEMPO':
        return ('T', param) if param else None           # no tempo memory: 200 does nothing
    if kind == 'JUMP':
        return 'B', param
    if kind == 'BREAK':
        return 'C', param
    if kind == 'CMDEX' and param & 0xF0 in (0xB0, 0xE0):
        return 'S', param
    return None


class IMFNote(Note):
    """An Imago Orpheus cell: a note, an instrument and two effects (``C-5 01 106 D0F``)."""

    __slots__ = ('effect2',)
    _FIELDS = ('instrument_idx', 'period', 'effect', 'effect2')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', effect2: str = ''):
        # Set directly rather than through Note.__init__: patterns create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.effect = effect
        self.effect2 = effect2

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.effect2)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        effect2=self.effect2)

    def __repr__(self):
        period = self.period or '---'
        inst = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        return f"{period} {inst} {self.effect or '---'} {self.effect2 or '---'}"

    def is_empty(self) -> bool:
        """Return True if the cell holds no note, instrument or effect."""
        return not (self.instrument_idx or self.period or self.effect or self.effect2)


class IMFSample(Sample):
    """An Imago Orpheus sample (it belongs to one instrument).

    ``name`` is the sample's file name (12 characters). ``volume`` is 0-64,
    ``panning`` 0 (left) to 255 (right), applied when ``use_panning`` is set;
    ``c5speed`` is the rate ``C-5`` plays it at. Loops are in frames.
    """

    def __init__(self):
        super().__init__()
        self.volume = 64
        self.panning = 128
        self.use_panning = False
        self.c5speed = 8363
        self.loop_type = Sample.LOOP_NONE
        self.is_16bit = False

    def _fields(self) -> tuple:
        """What the sample header stores, as nodmod models it (compared with the loaded values on save)."""
        return (self.name, self.volume, self.panning, self.use_panning, self.c5speed, self.loop_type,
                self.is_16bit, self._frame_count(), self.repeat_point, self.repeat_len)


class IMFEnvelope:
    """One of an instrument's envelopes: ``nodes`` are ``(tick, value)`` points (at most 16).

    Values are 0-64 for the volume envelope and 0-255 for the panning (128 =
    centre) and filter envelopes. ``sustain_point`` is the point held while the
    note is held (when ``sustain``); ``loop_start``-``loop_end`` the points looped
    (when ``loop``).
    """

    def __init__(self) -> None:
        self.enabled = False
        self.sustain = False
        self.loop = False
        self.nodes: list[tuple[int, int]] = []
        self.sustain_point = 0
        self.loop_start = 0
        self.loop_end = 0

    def __repr__(self) -> str:
        return f"IMFEnvelope({'on' if self.enabled else 'off'}, {len(self.nodes)} nodes)"

    def _fields(self) -> tuple:
        return (self.enabled, self.sustain, self.loop, tuple(self.nodes), self.sustain_point, self.loop_start,
                self.loop_end)


class IMFInstrument:
    """An Imago Orpheus instrument: its samples, a note map and three envelopes.

    ``sample_map[i]`` is the 0-based sample (of this instrument) that note
    ``C-1`` + ``i`` semitones plays; the public API numbers samples from 1.
    ``fadeout`` (0-4095) is how fast a note fades after it is released.
    """

    def __init__(self) -> None:
        self.name = ''
        self.samples: list[IMFSample] = []
        self.sample_map: list[int] = [0] * _MAP_NOTES
        self.volume_envelope = IMFEnvelope()
        self.panning_envelope = IMFEnvelope()
        self.filter_envelope = IMFEnvelope()
        self.fadeout = 0

    def __repr__(self) -> str:
        return f"IMFInstrument({self.name!r}, {len(self.samples)} samples)"

    @property
    def n_samples(self) -> int:
        """Number of samples in this instrument."""
        return len(self.samples)

    def _envelopes(self) -> tuple[IMFEnvelope, IMFEnvelope, IMFEnvelope]:
        return self.volume_envelope, self.panning_envelope, self.filter_envelope

    def _fields(self) -> tuple:
        return (self.name, tuple(self.sample_map), tuple(env._fields() for env in self._envelopes()), self.fadeout,
                len(self.samples))


class _IMFVolumes(_scaling._Volumes):
    """``scale_volume`` for IMF: ``Cxx`` (0-64) and slides in both effect columns; samples by (instrument, sample)."""

    def key(self, instrument, period):
        if instrument < 1 or instrument > len(self.song.instruments):
            return None
        inst = self.song.instruments[instrument - 1]
        if len(inst.samples) == 1:
            return (instrument, 1)
        local = self.song._mapped_sample(inst, period)
        return None if local is None else (instrument, local + 1)

    def sample_of(self, key):
        return self.song.get_sample(*key)

    def explicit(self, note):
        out = []
        for where in IMFSong._EFFECT_COLUMNS:
            text = getattr(note, where)
            info = _scaling._decode(text, self.fmt) if text else None
            if info is not None and info.name == 'volume':
                out.append((where, min(info.value, 64)))
        return out

    def write(self, note, where, value):
        setattr(note, where, f"C{value:02X}")

    def slides(self, note, factor):
        out = []
        for where in IMFSong._EFFECT_COLUMNS:
            text = getattr(note, where)
            info = _scaling._decode(text, self.fmt) if text else None
            if info is None or info.name not in _scaling._VOLUME_SLIDES:
                continue
            arg = _scaling.scale_slide_arg(info.arg, factor, False)
            new = f"{info.raw[0]}{arg:02X}"
            out.append((lambda note=note, where=where, new=new: setattr(note, where, new))
                       if new != info.raw else (lambda: None))
        return out

    def free_place(self, note):
        return 'effect' if not note.effect else 'effect2' if not note.effect2 else None


_IMFSongT = TypeVar('_IMFSongT', bound='IMFSong')   # copy() returns the song's own class


class IMFSong(InstrumentMemoryMixin, _PlaceholderPatterns):
    """An Imago Orpheus module (``.imf``). See the module docstring for the format."""

    ROWS = 64
    MIN_ROWS = 1
    MAX_ROWS = 256
    MAX_CHANNELS = 32
    MAX_INSTRUMENTS = 255
    MAX_SAMPLES_PER_INSTRUMENT = 255
    MAX_PATTERNS = 255       # order entry 255 is "+++"
    MAX_ORDERS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _ORDER_SKIP = 0xFF       # order_list_raw's "+++" entries
    _ORDER_END = 0x100       # IMF order lists have no end marker: a value no entry holds
    _MAX_SPEED = 255
    _NOTE_OCTAVES = (1, 9)
    _NOTE_SPECIALS = ('off',)
    _EFFECT_LETTERS = _COMMANDS[1:]
    _FIRST_EFFECT_COMMAND = 1
    _UNNAMED_EFFECTS = True
    _EFFECT_EXAMPLE = '106'
    _CELL_INSTRUMENT_MAX = 255
    GLOBAL_EFFECTS = frozenset({'1', '2', 'T', 'U', 'V', 'W', 'XA', 'XB'})   # see Song.GLOBAL_EFFECTS
    _EFFECT_COLUMNS = ('effect', 'effect2')
    _VOLUMES = _IMFVolumes
    _SAMPLE_TUNING_FIELDS = ('c5speed',)

    def __init__(self) -> None:
        """Create an empty 8-channel Imago Orpheus module with one 64-row pattern."""
        super().__init__()
        self.songname = ''
        self.flags = 0x01                    # linear slides
        self.initial_speed = 6
        self.initial_tempo = 125
        self.global_volume = 64              # 0-64
        self.amplification = 48              # 4-127
        self.channel_names = [''] * 32
        self.channel_chorus = [0] * 32
        self.channel_reverb = [0] * 32
        self.channel_panning = [128] * 32
        self.channel_status = [_STATUS_ENABLED] * 32
        self.instruments: list[IMFInstrument] = []
        self.load_warnings: list[str] = []
        self._n_channels = 8
        self._header_raw = b''
        self._header_fields: tuple | None = None
        self.order_list_raw: list[int] = []   # the stored order list, with its +++ (255) entries
        self._order_raw = b''
        self._trailer = b''
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving IMF songs."""
        return 'imf'

    def _tracker_text(self) -> str:
        return 'Imago Orpheus'

    def copy(self: _IMFSongT) -> _IMFSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    def _all_samples(self) -> list:
        return [smp for inst in self.instruments for smp in inst.samples]

    # Song settings --------------------------------------------------------------------

    @property
    def default_speed(self) -> int:
        """Ticks per row at the start of the song (stored as ``initial_speed``)."""
        return self.initial_speed

    @default_speed.setter
    def default_speed(self, value: int) -> None:
        self.initial_speed = value

    @property
    def default_tempo(self) -> int:
        """Tempo (BPM) at the start of the song (stored as ``initial_tempo``)."""
        return self.initial_tempo

    @default_tempo.setter
    def default_tempo(self, value: int) -> None:
        self.initial_tempo = value

    @property
    def uses_linear_slides(self) -> bool:
        """True if the song uses linear frequency slides (else Amiga slides)."""
        return bool(self.flags & 0x01)

    def set_linear_slides(self, enabled: bool) -> None:
        """Use linear frequency slides (True) or Amiga (period) slides."""
        self.flags = (self.flags | 0x01) if enabled else (self.flags & ~0x01)

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with."""
        self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed

    def set_default_tempo(self, bpm: int) -> None:
        """Set the tempo (32-255 BPM) the song starts with."""
        self._check_range("tempo", bpm, 32, 255)
        self.initial_tempo = bpm

    @staticmethod
    def _check_text(text: str, limit: int, what: str) -> None:
        """Refuse text longer than its field (one byte per character once saved; ``save`` warns about non-Latin-1)."""
        if not isinstance(text, str):
            raise TypeError(f"{what} must be a string (got {text!r}).")
        if len(text) > limit:
            raise ValueError(f"{what} {text!r} is longer than {limit} characters.")

    def set_songname(self, song_name: str):
        """Set the song's title (at most 31 characters)."""
        self._check_text(song_name, 31, 'Song name')
        self.songname = song_name

    def set_amplification(self, amplification: int) -> None:
        """Set the mixing amplification, 4-127 (Imago Orpheus's default: 48)."""
        self._check_range("amplification", amplification, 4, 127)
        self.amplification = amplification

    # Channels -------------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Number of channels (1-32)."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def _check_channel(self, channel: int) -> None:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")

    def set_n_channels(self, n: int) -> None:
        """Set the number of channels (1-32), adding empty channels or dropping the last ones."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n!r} (expected 1-{self.MAX_CHANNELS}).")
        old = self._n_channels
        if n < old:
            self._check_last_channel(self.channel_status[n - 1], n - 1)
        for pat in self.patterns:
            if pat.n_channels < n:
                pat.data.extend([IMFNote() for _ in range(pat.n_rows)] for _ in range(n - pat.n_channels))
            else:
                del pat.data[n:]
            pat.n_channels = n
        for ch in range(min(old, n), 32):
            self._reset_channel(ch)
        self._n_channels = n
        self._on_mutation()

    def _reset_channel(self, ch: int) -> None:
        self.channel_names[ch] = ''
        self.channel_chorus[ch] = self.channel_reverb[ch] = 0
        self.channel_panning[ch] = 128
        self.channel_status[ch] = _STATUS_ENABLED

    @staticmethod
    def _check_last_channel(status: int, channel: int) -> None:
        """Refuse an edit that would leave a disabled channel last: IMF files end at the last channel that is not."""
        if status == _STATUS_DISABLED:
            raise ValueError(f"Channel {channel} is disabled and would be the last one, but IMF files end at the "
                             "last channel that is not: enable it (set_channel_enabled) or remove it first.")

    def add_channel(self, count: int = 1) -> None:
        """Append ``count`` empty channels."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        self.set_n_channels(self.n_channels + count)

    def remove_channel(self, channel: int) -> None:
        """Delete a channel from every pattern; later channels (and their settings) move one place left."""
        self._check_channel(channel)
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        last = self.n_channels - 1
        if channel == last:
            self._check_last_channel(self.channel_status[last - 1], last - 1)
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        for settings in self._channel_settings_lists():
            settings.append(settings.pop(channel))   # the freed slot goes last, reset below
        self._reset_channel(31)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def swap_channels(self, ch1: int, ch2: int):
        """Swap two channels: their columns in every pattern and their settings (name, panning, status...).

        A disabled channel cannot move to the last place (IMF files end at the
        last channel that is not disabled).
        """
        last = self.n_channels - 1
        for moved, other in ((ch1, ch2), (ch2, ch1)):
            if moved == last and other != last and isinstance(other, int) and 0 <= other < last:
                self._check_last_channel(self.channel_status[other], other)
        super().swap_channels(ch1, ch2)

    def _channel_settings_lists(self) -> tuple[list[Any], ...]:
        """The per-channel settings (names, chorus, reverb, pannings, statuses), 32 entries each."""
        return (self.channel_names, self.channel_chorus, self.channel_reverb, self.channel_panning,
                self.channel_status)

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for settings in self._channel_settings_lists():
            settings[ch1], settings[ch2] = settings[ch2], settings[ch1]

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [IMFNote() for _ in range(pat.n_rows)]
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern (global effects stay)."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [IMFNote(effect=self._preserved_effect(note.effect),
                                         effect2=self._preserved_effect(note.effect2))
                                 for note in pat.data[channel]]
        self._on_mutation()

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Mute (``False``) or unmute a channel; the file stores it.

        Unmuting also enables a disabled channel; muting one leaves it disabled
        (its global effects stay ignored).
        """
        self._check_channel(channel)
        if enabled:
            self.channel_status[channel] = _STATUS_ENABLED
        elif self.channel_status[channel] != _STATUS_DISABLED:
            self.channel_status[channel] = _STATUS_MUTED
        self._on_mutation()

    def is_channel_enabled(self, channel: int) -> bool:
        """Return False if the channel is muted or disabled."""
        self._check_channel(channel)
        return self.channel_status[channel] == _STATUS_ENABLED

    def _channel_plays_effects(self, channel: int) -> bool:
        return self.channel_status[channel] != _STATUS_DISABLED

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's panning at the start of the song: 0 (left) to 255 (right), 128 = centre."""
        self._check_channel(channel)
        self._check_range("channel panning", panning, 0, 255)
        self.channel_panning[channel] = panning

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's panning at the start of the song, 0 (left) to 255 (right)."""
        self._check_channel(channel)
        return self.channel_panning[channel]

    def set_channel_name(self, channel: int, name: str) -> None:
        """Name a channel (at most 11 characters)."""
        self._check_channel(channel)
        self._check_text(name, 11, 'Channel name')
        self.channel_names[channel] = name

    def set_channel_chorus(self, channel: int, level: int) -> None:
        """Set a channel's chorus level, 0-255 (Imago Orpheus's; stored but not played)."""
        self._check_channel(channel)
        self._check_range("chorus level", level, 0, 255)
        self.channel_chorus[channel] = level

    def set_channel_reverb(self, channel: int, level: int) -> None:
        """Set a channel's reverb level, 0-255 (Imago Orpheus's; stored but not played)."""
        self._check_channel(channel)
        self._check_range("reverb level", level, 0, 255)
        self.channel_reverb[channel] = level

    # Patterns and cells ---------------------------------------------------------------

    def _new_pattern(self, n_rows: int = ROWS) -> Pattern:
        return Pattern._from_cells(n_rows, self.n_channels, IMFNote, {})

    def _check_rows(self, n_rows: int) -> None:
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not self.MIN_ROWS <= n_rows <= self.MAX_ROWS:
            raise ValueError(f"Invalid IMF pattern row count {n_rows!r} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new empty pattern (1-256 rows) and add it to the order list; return its index."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        self.pattern_seq.append(len(self.patterns) - 1)
        self._sequence_changed()
        self._on_mutation()
        return len(self.patterns) - 1

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the row count (1-256) of the pattern at a sequence position; rows are cut or added at the end."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows != pat.n_rows:       # (a resize to the rows it has changes nothing)
            for column in pat.data:
                del column[n_rows:]
                column.extend(IMFNote() for _ in range(n_rows - len(column)))
            pat.n_rows = n_rows
            self._own_pattern(pat)     # a resized placeholder is saved (and played), with its rows
        self._on_mutation()

    @staticmethod
    def _is_placeholder(pat: Pattern) -> bool:
        # Also a stored pattern of 0 or more than 4096 rows (see _skipped_bytes).
        return getattr(pat, '_unstored', False) or getattr(pat, '_imf_skipped', None) is not None

    def _own_pattern(self, pat: Pattern) -> None:
        super()._own_pattern(pat)
        pat._imf_skipped = None

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[IMFNote() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    @staticmethod
    def _skipped_bytes(pat: Pattern) -> bytes | None:
        """The stored bytes of a loaded pattern that is skipped (0 rows, or more than 4096) while it is blank, or None.

        Such a pattern loads as a blank 64-row placeholder that is not played,
        and saves back as stored; once written into (or resized) it is an
        ordinary pattern, even when cleared again (see _PlaceholderPatterns).
        """
        raw = getattr(pat, '_imf_skipped', None)
        if raw is None or not is_blank(pat):
            return None
        return raw

    def _stored_pattern_count(self) -> int:
        """Patterns to store: all but trailing placeholders (orders naming patterns the file lacks) still blank."""
        count = len(self.patterns)
        while count and getattr(self.patterns[count - 1], '_unstored', False) and all(
                cell.is_empty() for column in self.patterns[count - 1].data for cell in column):
            count -= 1
        return count

    def _cell(self, sequence_idx: int, channel: int, row: int) -> IMFNote:
        pat = self._get_sequence_pattern(sequence_idx)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels - 1}).")
        return pat.data[channel][row]

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> IMFNote:
        """Return the stored cell at a sequence position, row and channel (instrument as stored, 0 = none)."""
        return self._cell(sequence_idx, channel, row)

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, effect2: str | None = None) -> None:
        """Write a note into a pattern slot.

        ``period`` is a note from ``C-1`` to ``B-9``, ``'off'`` or ``''``;
        ``instrument_idx`` an instrument 1-255 (0: none). Without ``effect`` /
        ``effect2`` the cell keeps its current one; ``''`` clears it unless it is
        a global effect (speed, tempo, jump, break, pattern loop or delay, global
        volume), which is kept.
        """
        period = self._canonical_note(period)
        self._check_cell_instrument(instrument_idx)
        effects = [None if text is None else self._canonical_effect(text) for text in (effect, effect2)]
        cur = self._cell(sequence_idx, channel, row)
        for idx, current in enumerate((cur.effect, cur.effect2)):
            if effects[idx] is None:
                effects[idx] = current
            elif effects[idx] == '':
                effects[idx] = self._preserved_effect(current)
        self._get_sequence_pattern(sequence_idx).data[channel][row] = IMFNote(
            instrument_idx, period, *cast('list[str]', effects))   # each one set above
        self._on_mutation()

    def set_note_rc(self, sequence_idx: int, row: int, channel: int, instrument_idx: int, period: str,
                    effect: str | None = None, effect2: str | None = None) -> None:
        """Write an IMF note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, effect2)

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """The tempo a cell (either column) or an effect sets (``220``-``2FF``), or None."""
        for text in IMFSong._cell_effects(note_or_effect):
            if text[:1] == '2' and len(text) == 3 and int(text[1:], 16) >= 0x20:
                return int(text[1:], 16)
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a cell (either column) or an effect sets (``101``-``1FF``), or None."""
        for text in IMFSong._cell_effects(note_or_effect):
            if text[:1] == '1' and len(text) == 3 and int(text[1:], 16):
                return int(text[1:], 16)
        return None

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64, with ``Cxx``."""
        self._check_range("volume", volume, 0, 64)
        return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_key_off(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Release the note (like a key-off note) after ``ticks`` ticks (``Qxx``)."""
        self._check_range("key-off tick", ticks, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'key_off', ticks, if_occupied=if_occupied)

    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace'):
        """IMF cells have no volume column."""
        raise NotImplementedError("IMF cells have no volume column; use set_volume (Cxx) or the second effect column.")

    # Instruments ----------------------------------------------------------------------

    def get_instrument(self, instrument_idx: int) -> IMFInstrument:
        """Return the instrument at a 1-based index."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if not 1 <= instrument_idx <= len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} (expected 1-{len(self.instruments)}).")
        return self.instruments[instrument_idx - 1]

    def list_instruments(self) -> list[IMFInstrument]:
        """Return the instruments in order."""
        return self.instruments

    def new_instrument(self, name: str = '') -> int:
        """Append an empty instrument (no samples) and return its 1-based index."""
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"IMF files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = IMFInstrument()
        inst.name = name
        self._check_instrument_name(name)
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def remove_instrument(self, instrument_idx: int) -> None:
        """Empty an instrument (name, samples, map and envelopes) without renumbering the others."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = IMFInstrument()
        self._on_mutation()

    def remove_unused_instruments(self) -> dict[int, int]:
        """Remove the instruments no note names and renumber the rest; return ``{old: new}``.

        Notes are renumbered to match. An instrument counts as used when a note in
        any stored pattern names it.
        """
        used = self._note_numbers_used(len(self.instruments))
        self.instruments, mapping = self._compact_note_slots(self.instruments, used)
        self._renumber_notes(mapping)
        self._on_mutation()
        return mapping

    def remove_unused_samples(self) -> dict[tuple[int, int], int]:
        """Remove each instrument's samples its note map never plays; return ``{(instrument, old): new}``."""
        mapping: dict[tuple[int, int], int] = {}
        for inst_idx, inst in enumerate(self.instruments, start=1):
            used = sorted({v for v in inst.sample_map[:_PLAYED_MAP_NOTES] if v < len(inst.samples)})
            renumber = {old: new for new, old in enumerate(used)}
            if len(used) < len(inst.samples):
                inst.samples = [inst.samples[old] for old in used]
                inst.sample_map = [renumber.get(v, 0) for v in inst.sample_map]
            mapping.update({(inst_idx, old + 1): new + 1 for old, new in renumber.items()})
        self._on_mutation()
        return mapping

    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument, samples included, and return the copy's number."""
        return self.copy_instrument_from(self, instrument_idx)

    def copy_instrument_from(self, src: 'IMFSong', instrument_idx: int) -> int:
        """Append a copy of another IMF song's instrument (samples included); return its number here."""
        self._check_same_format(src, 'copy_instrument_from')
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"IMF files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = copy.deepcopy(src.get_instrument(instrument_idx))
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def copy_instruments_from(self, src: 'IMFSong', instrument_indices: list[int]) -> dict[int, int]:
        """Append copies of several of another IMF song's instruments; return ``{source number: new number}``."""
        mapping: dict[int, int] = {}
        for idx in instrument_indices:
            mapping[idx] = self.copy_instrument_from(src, idx)
        return mapping

    @classmethod
    def _check_instrument_name(cls, name: str) -> None:
        cls._check_text(name, 31, 'Instrument name')

    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Set an instrument's name (at most 31 characters)."""
        self._check_instrument_name(name)
        self.get_instrument(instrument_idx).name = name

    def set_instrument_fadeout(self, instrument_idx: int, fadeout: int) -> None:
        """Set how fast a released note fades out, 0-4095 (0: no fade)."""
        self._check_range("fadeout", fadeout, 0, 0xFFF)
        self.get_instrument(instrument_idx).fadeout = fadeout

    def _local_sample(self, inst: IMFInstrument, sample_idx: int) -> int:
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise TypeError(f"Invalid sample index {sample_idx!r} (expected an int).")
        if not 1 <= sample_idx <= len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{len(inst.samples)}).")
        return sample_idx - 1

    def _map_index(self, note: str | int) -> int:
        """The note map entry of a note (``'C-1'`` is 0) or of a 0-based map index (0-119)."""
        if isinstance(note, int) and not isinstance(note, bool):
            if not 0 <= note < _MAP_NOTES:
                raise ValueError(f"Invalid note map index {note} (expected 0-{_MAP_NOTES - 1}).")
            return note
        text = self._canonical_note(note)
        if text in ('', 'off'):
            raise ValueError(f"Invalid note {note!r} for the note map (expected C-1 to B-9).")
        return Song._note_number(text) - _FIRST_MAP_NOTE

    def set_sample_for_note(self, instrument_idx: int, note: str | int, sample_idx: int) -> None:
        """Make ``note`` (``'C-5'``, or a map index 0-119 from ``C-1``) play sample ``sample_idx`` of the instrument."""
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        inst.sample_map[self._map_index(note)] = local
        self._on_mutation()

    def set_sample_map_range(self, instrument_idx: int, sample_idx: int, note_low: str | int,
                             note_high: str | int) -> None:
        """Make the notes ``note_low``-``note_high`` (inclusive) play sample ``sample_idx`` of the instrument."""
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        low, high = self._map_index(note_low), self._map_index(note_high)
        if low > high:
            raise ValueError(f"Invalid note range {note_low}-{note_high} (low above high).")
        inst.sample_map[low:high + 1] = [local] * (high - low + 1)
        self._on_mutation()

    def set_sample_map_all(self, instrument_idx: int, sample_idx: int) -> None:
        """Make every note play sample ``sample_idx`` of the instrument."""
        self.set_sample_map_range(instrument_idx, sample_idx, 0, _MAP_NOTES - 1)

    def _mapped_sample(self, inst: IMFInstrument, period: str) -> int | None:
        """The 0-based sample of ``inst`` a note plays, or None (no note, or a map entry past its samples)."""
        if not period or period == 'off':
            return None
        try:
            index = Song._note_number(period) - _FIRST_MAP_NOTE
        except ValueError:
            return None
        local = inst.sample_map[index] if 0 <= index < _MAP_NOTES else None
        return local if local is not None and local < len(inst.samples) else None

    _ENVELOPE_TOP = {'volume': 64, 'panning': 255, 'filter': 255}

    def _set_envelope(self, instrument_idx: int, kind: str, points, sustain, loop, enabled: bool) -> None:
        inst = self.get_instrument(instrument_idx)
        top = self._ENVELOPE_TOP[kind]
        nodes: list[tuple[int, int]] = []
        for point in points:
            tick, value = (point.frame, point.value) if hasattr(point, 'frame') else point
            self._check_range("envelope tick", tick, 0, 0xFFFF)
            self._check_range(f"{kind} envelope value", value, 0, top)
            if nodes and tick <= nodes[-1][0]:
                raise ValueError("Envelope ticks must increase from one point to the next.")
            nodes.append((tick, value))
        if len(nodes) > 16:
            raise ValueError(f"An IMF envelope has at most 16 points (got {len(nodes)}).")
        if enabled and len(nodes) < 2:
            raise ValueError("An enabled envelope needs at least 2 points.")
        if not nodes and (sustain is not None or loop is not None):
            raise ValueError("An envelope without points has no sustain or loop point.")
        env = IMFEnvelope()
        env.enabled, env.nodes = bool(enabled), nodes
        if sustain is not None:
            self._check_range("sustain point", sustain, 0, len(nodes) - 1)
            env.sustain, env.sustain_point = True, sustain
        if loop is not None:
            first, last = loop
            self._check_range("loop start point", first, 0, len(nodes) - 1)
            self._check_range("loop end point", last, first, len(nodes) - 1)
            env.loop, env.loop_start, env.loop_end = True, first, last
        setattr(inst, f"{kind}_envelope", env)
        self._on_mutation()

    def set_volume_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                            loop: tuple[int, int] | None = None, enabled: bool = True) -> None:
        """Shape each note's volume over time: up to 16 ``(tick, volume)`` points, volume 0-64.

        :param sustain: Index of the point held while the note is held, or None.
        :param loop: ``(first, last)`` point indices looped while the note plays, or None.
        """
        self._set_envelope(instrument_idx, 'volume', points, sustain, loop, enabled)

    def set_panning_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                             loop: tuple[int, int] | None = None, enabled: bool = True) -> None:
        """Move each note's panning over time: ``(tick, panning)`` points, 0 (left) to 255 (right), 128 = centre."""
        self._set_envelope(instrument_idx, 'panning', points, sustain, loop, enabled)

    def set_filter_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                            loop: tuple[int, int] | None = None, enabled: bool = True) -> None:
        """Move each note's filter cutoff over time: ``(tick, cutoff)`` points, 0-255."""
        self._set_envelope(instrument_idx, 'filter', points, sustain, loop, enabled)

    def clear_envelope(self, instrument_idx: int, kind: str) -> None:
        """Remove an instrument's ``'volume'``, ``'panning'`` or ``'filter'`` envelope."""
        if kind not in _ENV_KINDS:
            raise ValueError(f"Invalid envelope {kind!r} (expected 'volume', 'panning' or 'filter').")
        setattr(self.get_instrument(instrument_idx), f"{kind}_envelope", IMFEnvelope())
        self._on_mutation()

    # Samples --------------------------------------------------------------------------

    def get_sample(self, instrument_idx: int, sample_idx: int) -> IMFSample:
        """Return sample ``sample_idx`` (1-based) of an instrument."""
        inst = self.get_instrument(instrument_idx)
        return inst.samples[self._local_sample(inst, sample_idx)]

    def iter_samples(self, *, include_empty: bool = True) -> Iterator[SampleView]:
        """Yield a snapshot of every sample, numbered across instruments (``instrument_idx`` and
        ``instrument_sample_idx`` are the pair ``get_sample`` takes)."""
        flat = 1
        for inst_idx, inst in enumerate(self.instruments, start=1):
            for local, smp in enumerate(inst.samples, start=1):
                length = smp._frame_count()
                if include_empty or length:
                    yield SampleView(sample_idx=flat, name=smp.name, length=length, finetune=0,
                                     volume=smp.volume, loop_start=smp.repeat_point, loop_length=smp.repeat_len,
                                     instrument_idx=inst_idx, instrument_sample_idx=local)
                flat += 1

    def add_sample(self, instrument_idx: int, sample: IMFSample) -> int:
        """Append a sample object to an instrument and return its number within it."""
        if not isinstance(sample, IMFSample):
            raise TypeError(f"Expected an IMFSample, got {type(sample).__name__}.")
        inst = self.get_instrument(instrument_idx)
        if len(inst.samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An IMF instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")
        inst.samples.append(sample)
        self._on_mutation()
        return len(inst.samples)

    def remove_sample(self, instrument_idx: int, sample_idx: int) -> None:
        """Remove a sample from its instrument; the note map plays the first sample where it played this one."""
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        inst.samples.pop(local)
        inst.sample_map = [0 if v == local else v - 1 if v > local else v for v in inst.sample_map]
        self._on_mutation()

    def duplicate_sample(self, instrument_idx: int, sample_idx: int) -> int:
        """Append a copy of a sample to the same instrument and return the copy's number."""
        return self.add_sample(instrument_idx, copy.deepcopy(self.get_sample(instrument_idx, sample_idx)))

    def copy_sample_from(self, src: 'IMFSong', src_instrument_idx: int, src_sample_idx: int,
                         instrument_idx: int) -> int:
        """Append a copy of another IMF song's sample to an instrument here; return its number there."""
        self._check_same_format(src, 'copy_sample_from')
        return self.add_sample(instrument_idx, copy.deepcopy(src.get_sample(src_instrument_idx, src_sample_idx)))

    def copy_samples_from(self, src: 'IMFSong', src_instrument_idx: int, src_sample_indices: list[int],
                          instrument_idx: int) -> list[int]:
        """Append copies of several of another IMF song's samples to an instrument here; return their numbers."""
        return [self.copy_sample_from(src, src_instrument_idx, idx, instrument_idx) for idx in src_sample_indices]

    def load_sample(self, instrument_idx: int, fname: FileSource, name: str | None = None) -> int:
        """Load a WAV file as a new sample of an instrument and return its number within it.

        Stereo audio is mixed to mono, and 24- or 32-bit audio is reduced to 16
        bits. The rate (``c5speed``) is the WAV's, so ``C-5`` plays it at its pitch.
        The name defaults to the file's name (12 characters are kept); a ``name``
        given has at most 12.
        """
        if name is not None:
            self._check_text(name, 12, 'Sample name')
        inst = self.get_instrument(instrument_idx)
        audio = _wav.to_mono(_wav.read_wav(fname))
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        smp = IMFSample()
        smp.waveform = _wav.to_array(audio)
        smp.is_16bit = audio.width == 2
        smp.c5speed = audio.rate
        smp.name = _wav.source_name(fname)[:12] if name is None else name
        if len(inst.samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An IMF instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")
        return self.add_sample(instrument_idx, smp)

    def load_sample_from_raw(self, instrument_idx: int, raw, sample_width: int, c5speed: int = 8363,
                             name: str = '') -> int:
        """Add raw signed little-endian PCM (or floats in [-1.0, 1.0]) as a new sample of an instrument.

        :param sample_width: 1 (8-bit) or 2 (16-bit).
        :param c5speed: The rate ``C-5`` plays it at.
        :param name: The sample's name (at most 12 characters).
        :return: The sample's number within the instrument.
        """
        if isinstance(sample_width, bool) or not isinstance(sample_width, int):
            raise TypeError(f"Invalid sample_width {sample_width!r} (expected an int).")
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (IMF: 1 or 2).")
        self._check_range("sample rate", c5speed, 1, 0xFFFFFFFF)
        self._check_text(name, 12, 'Sample name')
        smp = IMFSample()
        smp.name = name
        self._set_pcm(smp, raw, sample_width)
        smp.c5speed = c5speed
        return self.add_sample(instrument_idx, smp)

    def save_sample(self, instrument_idx: int, sample_idx: int, fname: FileTarget, sample_rate: int | None = None,
                    force_sample_rate: int | None = None) -> None:
        """Save a sample as a WAV file (at its ``c5speed`` unless ``sample_rate`` is given)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if not len(smp.waveform):
            raise ValueError(f"Instrument {instrument_idx} sample {sample_idx} has no waveform data")
        audio = _wav.WavAudio(list(smp.waveform), 2 if smp.is_16bit else 1, 1, sample_rate or smp.c5speed or 8363)
        if force_sample_rate is not None:
            audio = _wav.resample(audio, force_sample_rate)
        _wav.write_wav(fname, audio)

    def get_sample_pcm(self, instrument_idx: int, sample_idx: int, *, normalized: bool = False):
        """Return a copy of a sample's data (``array('b')`` / ``array('h')``, or floats with ``normalized``)."""
        return self._get_pcm(self.get_sample(instrument_idx, sample_idx), normalized)

    def set_sample_pcm(self, instrument_idx: int, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data, keeping its settings (the loop is cut to the new length)."""
        self._set_pcm(self.get_sample(instrument_idx, sample_idx), pcm, sample_width)

    def replace_sample(self, instrument_idx: int, sample_idx: int, source, *, keep_loop: bool = True,
                       keep_tuning: bool = False) -> None:
        """Replace a sample's audio from a WAV path or an ``IMFSample``, keeping its slot and settings.

        :param keep_tuning: Keep ``c5speed``; ``False`` (default) takes the new audio's rate.
        """
        target = self.get_sample(instrument_idx, sample_idx)

        def load(path: str) -> IMFSample:
            scratch = IMFSong()
            inst = scratch.new_instrument()
            return scratch.get_sample(inst, scratch.load_sample(inst, path))

        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)

    def set_sample_name(self, instrument_idx: int, sample_idx: int, name: str) -> None:
        """Set a sample's name, its file name in IMF (at most 12 characters)."""
        self._check_text(name, 12, 'Sample name')
        self.get_sample(instrument_idx, sample_idx).name = name

    def set_sample_volume(self, instrument_idx: int, sample_idx: int, volume: int) -> None:
        """Set a sample's default volume, 0-64."""
        self._check_range("volume", volume, 0, 64)
        self.get_sample(instrument_idx, sample_idx).volume = volume

    def set_sample_panning(self, instrument_idx: int, sample_idx: int, panning: int | None) -> None:
        """Give a sample a default panning, 0 (left) to 255 (right), or None for the channel's."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if panning is None:
            smp.use_panning = False
            return
        self._check_range("panning", panning, 0, 255)
        smp.panning, smp.use_panning = panning, True

    def set_sample_rate(self, instrument_idx: int, sample_idx: int, c5speed: int) -> None:
        """Set the rate (Hz) at which ``C-5`` plays a sample."""
        self._check_range("sample rate", c5speed, 1, 0xFFFFFFFF)
        self.get_sample(instrument_idx, sample_idx).c5speed = c5speed

    def get_sample_rate(self, instrument_idx: int, sample_idx: int) -> int:
        """Return the rate (Hz) at which ``C-5`` plays a sample."""
        return self.get_sample(instrument_idx, sample_idx).c5speed

    def get_sample_duration(self, instrument_idx: int, sample_idx: int, period: str | None = 'C-5') -> float:
        """Return how long a sample plays, in seconds, at the note ``period`` (loops not counted)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.c5speed <= 0:
            raise ValueError(f"Instrument {instrument_idx} sample {sample_idx} has no rate")
        return self._sample_seconds(smp, f"Instrument {instrument_idx} sample {sample_idx}", smp.c5speed,
                                    period, 'C-5')

    def set_sample_loop(self, instrument_idx: int, sample_idx: int, start: int, length: int,
                        loop_type: int | str = 'forward') -> None:
        """Set a sample's loop: ``start`` and ``length`` in frames; ``loop_type`` 'forward', 'pingpong' or 'none'.

        ``length`` 0 (or ``loop_type='none'``) turns the loop off.
        """
        self._check_loop_ints(start, length)
        kind = normalize_loop_type(loop_type)
        smp = self.get_sample(instrument_idx, sample_idx)
        if kind == Sample.LOOP_NONE or length <= 0:
            kind = Sample.LOOP_NONE
            smp.repeat_point = smp.repeat_len = 0
        else:
            smp.repeat_point, smp.repeat_len = max(0, start), max(0, length)
        smp.loop_type = kind
        self._on_mutation()

    def get_sample_loop_type(self, instrument_idx: int, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how a sample's loop plays."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.loop_type == Sample.LOOP_NONE or smp.repeat_len <= 0:
            return 'none'
        return 'pingpong' if smp.loop_type == Sample.LOOP_PINGPONG else 'forward'

    def validate_sample_loop(self, instrument_idx: int, sample_idx: int) -> None:
        """Raise ValueError if a sample's loop is enabled but empty or reaches past the end of the sample."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.loop_type == Sample.LOOP_NONE:
            return
        if smp.repeat_len <= 0:
            raise ValueError("Loop length must be >0 when the loop is enabled.")
        if smp.repeat_point < 0 or smp.repeat_point + smp.repeat_len > len(smp.waveform):
            raise ValueError(f"Loop end {smp.repeat_point + smp.repeat_len} exceeds sample length "
                             f"{len(smp.waveform)}.")

    def validate_samples(self) -> None:
        """Raise ValueError naming the first sample whose loop :meth:`validate_sample_loop` refuses."""
        for inst_idx, inst in enumerate(self.instruments, start=1):
            for sample_idx in range(1, len(inst.samples) + 1):
                try:
                    self.validate_sample_loop(inst_idx, sample_idx)
                except ValueError as exc:
                    raise ValueError(f"Instrument {inst_idx} sample {sample_idx}: {exc}") from exc

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Make every sample's loop one :meth:`validate_sample_loop` accepts, keeping how it plays.

        Negative values become 0 and a loop running past the end is shortened to
        end there; an empty loop, or one starting past the end, is turned off
        (it would not play).
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")
        changed = False
        for smp in self._all_samples():
            if smp.loop_type == Sample.LOOP_NONE:
                continue
            frames = len(smp.waveform)
            start, length = max(0, smp.repeat_point), max(0, smp.repeat_len)
            length = min(length, frames - start) if start < frames else 0
            kind = smp.loop_type if length > 0 else Sample.LOOP_NONE
            if length <= 0:
                start = length = 0
            if (start, length, kind) != (smp.repeat_point, smp.repeat_len, smp.loop_type):
                smp.repeat_point, smp.repeat_len, smp.loop_type = start, length, kind
                changed = True
        if changed:
            self._on_mutation()

    def _volume_targets(self, sample, instrument) -> set:
        if instrument is not None:
            inst = self.get_instrument(instrument)
            return {(instrument, s + 1) for s in range(len(inst.samples))}
        if not (isinstance(sample, tuple) and len(sample) == 2):
            raise TypeError("IMF samples are (instrument, sample) pairs: give sample=(instrument, sample).")
        self.get_sample(*sample)
        return {tuple(sample)}

    def get_used_instruments(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]:
        """Return the instruments the song's notes use (see ``XMSong.get_used_instruments``)."""
        self._validate_used_resource_args(scope, order)
        return self._finalize_used_values(self._memory_used_instruments(scope, resolved), order)

    def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                         resolved: bool = True) -> list[int]:
        """Return the samples the song's notes play, numbered across instruments as :meth:`iter_samples` does.

        A note plays the sample its instrument's note map picks; an instrument
        number without a note counts every sample of the instrument.
        """
        self._validate_used_resource_args(scope, order)
        first: dict[int, int] = {}
        flat = 1
        for idx, inst in enumerate(self.instruments, start=1):
            first[idx] = flat
            flat += len(inst.samples)
        seen: set[int] = set()
        found: list[int] = []
        for inst_idx, period in self._memory_instrument_notes(scope, resolved):
            if not 1 <= inst_idx <= len(self.instruments):
                continue
            inst = self.instruments[inst_idx - 1]
            local = self._mapped_sample(inst, period)
            candidates = [local] if local is not None else (range(len(inst.samples)) if not period else [])
            for value in candidates:
                number = first[inst_idx] + value
                if number not in seen:
                    seen.add(number)
                    found.append(number)
        return self._finalize_used_values(found, order)

    def _sample_changed(self, sample) -> None:
        if sample.loop_type == Sample.LOOP_NONE:
            sample.repeat_point = sample.repeat_len = 0

    # Timing ---------------------------------------------------------------------------

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation.

        Both effect columns count, as the module docstring describes: ``1xx``
        speed, ``2xx`` tempo (``20x`` / ``21x`` slide it; ``200`` does nothing),
        ``Txx`` jumps, ``Uxx`` breaks (hexadecimal row), ``XAx`` loops and
        ``XBx`` (and ``XE4``-``XEF``) row delays. Disabled channels' global
        effects are ignored. A loop jumping back from a row with a row delay
        continues one row after its start, as in every format but IT and S3M.
        ``+++`` (255) orders and orders naming a
        pattern the file does not store (or one of 0 or more than 4096 rows) are skipped.
        """
        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored and self._skipped_bytes(pat) is None else None
                    for idx, pat in enumerate(self.patterns)]
        disabled = [status == _STATUS_DISABLED for status in self.channel_status]

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            stored = pat._rows_of_cells()
            cells = stored[row] if stored is not None else [(ch, pat.data[ch][row]) for ch in range(pat.n_channels)]
            for channel, cell in cells:
                if cell.effect or cell.effect2:
                    found = _timing_command(cell.effect, cell.effect2, disabled[channel])
                    if found is not None:
                        out.append((channel, *found))
            return out

        orders = [ORDER_SKIP if order == _ORDER_SKIP else order for order in self._orders_for_save()]
        return TimingSetup(family='it', orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.initial_speed or 6,
                           tempo=self.initial_tempo, restart=0, tempo_slide_per_tick=self._SLIDE_TEMPO_PER_TICK,
                           loop_skips_delayed_row=True)

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load an Imago Orpheus module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = imf_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not an IMF module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self._header_raw = bytes(data[:_HEADER_SIZE])
        self.songname = _decode_text(data[:32])
        n_orders, n_patterns, n_instruments, self.flags = struct.unpack_from('<4H', data, 32)
        self.initial_speed, self.initial_tempo, self.global_volume, self.amplification = data[48:52]
        for ch in range(32):
            raw = data[64 + _CHANNEL_SIZE * ch:64 + _CHANNEL_SIZE * (ch + 1)]
            self.channel_names[ch] = _decode_text(raw[:12])
            self.channel_chorus[ch], self.channel_reverb[ch], self.channel_panning[ch], self.channel_status[ch] = raw[12:]
        self._n_channels = n_channels = _channel_count(self.channel_status)
        for ch in range(n_channels, 32):
            self._reset_channel(ch)    # past the song's channels (the stored bytes are kept while unchanged)
        self._header_fields = self._song_fields()
        self._order_raw = bytes(data[_HEADER_SIZE:_HEADER_SIZE + 256])
        self.order_list_raw = list(self._order_raw[:n_orders])

        pos = _HEADER_SIZE + 256
        self.patterns = []
        for p_idx in range(n_patterns):
            if pos + 4 > len(data):
                self.load_warnings.append(f"The file ends before pattern {p_idx}; it is not played.")
                placeholder = self._new_pattern()
                placeholder._unstored = True       # read as a pattern of 0 rows, which is skipped
                self.patterns.append(placeholder)
                continue
            length, n_rows = struct.unpack_from('<2H', data, pos)
            whole = length >= 4 and pos + length <= len(data)   # its stored length matches the bytes there
            if not 1 <= n_rows <= _MAX_LOADED_ROWS:
                end = pos + length if length >= 4 else len(data)
                self.load_warnings.append(f"Pattern {p_idx} has {n_rows} rows (1-4096 play); it is not played.")
                placeholder = self._new_pattern()
                placeholder._imf_skipped = bytes(data[pos:end]) if whole else struct.pack('<2H', 4, 0)
                self.patterns.append(placeholder)
                pos = min(end, len(data))
                continue
            raw, n_rows, cells, pos = _read_pattern(data, pos, n_channels)
            grid = {ch: {row: IMFNote(inst, period, effect, effect2)
                         for row, (period, inst, effect, effect2) in rows.items()} for ch, rows in cells.items()}
            pat = Pattern._from_cells(n_rows, n_channels, IMFNote, grid)
            if whole:
                pat._imf_raw = (raw, n_channels, n_rows, cells)
            self.patterns.append(pat)
        seq = [order for order in self.order_list_raw if order != _ORDER_SKIP]
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        self.instruments = []
        padding = _Padding(len(data))
        for i_idx in range(n_instruments):
            if pos + _INSTRUMENT_SIZE > len(data):
                # The instrument is kept but nothing is read into it: it stays empty.
                self.load_warnings.append(f"The file ends before instrument {i_idx + 1}; it is empty.")
                self.instruments.append(IMFInstrument())
                pos = len(data)
                continue
            header = bytes(data[pos:pos + _INSTRUMENT_SIZE])
            pos += _INSTRUMENT_SIZE
            inst = self._decode_instrument(header)
            n_samples = struct.unpack_from('<H', header, 378)[0]
            for s_idx in range(n_samples):
                if pos + _SAMPLE_HEADER_SIZE > len(data):
                    self.load_warnings.append(f"The file ends before sample {s_idx + 1} of instrument "
                                              f"{i_idx + 1}; it and later ones are left out.")
                    break
                smp, pos = self._decode_sample(data, pos, f"Instrument {i_idx + 1} sample {s_idx + 1}", padding)
                inst.samples.append(smp)
            # The stored header is reused as it is only while its sample count matches the samples loaded;
            # otherwise saving rewrites the count (and keeps its other bytes).
            inst._imf_raw = (header, inst._fields() if len(inst.samples) == n_samples else None)
            self.instruments.append(inst)
        self._trailer = bytes(data[pos:])
        self._on_mutation()
        if verbose:
            print('done.')

    @staticmethod
    def _decode_instrument(header: bytes) -> IMFInstrument:
        inst = IMFInstrument()
        inst.name = _decode_text(header[:32])
        inst.sample_map = list(header[32:152])
        for kind_idx, env in enumerate(inst._envelopes()):
            points, sustain, loop_start, loop_end, flags = header[352 + 8 * kind_idx:357 + 8 * kind_idx]
            env.enabled, env.sustain, env.loop = bool(flags & _ENV_ON), bool(flags & _ENV_SUSTAIN), bool(flags & _ENV_LOOP)
            env.sustain_point, env.loop_start, env.loop_end = sustain, loop_start, loop_end
            env.nodes = [struct.unpack_from('<2H', header, 160 + 64 * kind_idx + 4 * n) for n in range(min(points, 16))]
        inst.fadeout = struct.unpack_from('<H', header, 376)[0]
        return inst

    def _decode_sample(self, data: bytes, pos: int, what: str, padding: _Padding) -> tuple[IMFSample, int]:
        header = bytes(data[pos:pos + _SAMPLE_HEADER_SIZE])
        pos += _SAMPLE_HEADER_SIZE
        smp = IMFSample()
        smp.name = _decode_text(header[:13])
        length, loop_start, loop_end, smp.c5speed = struct.unpack_from('<4I', header, 16)
        smp.volume, smp.panning, flags = header[32], header[33], header[48]
        smp.use_panning = bool(flags & _SMP_PANNING)
        wide = smp.is_16bit = bool(flags & _SMP_16BIT)
        width = 2 if wide else 1
        frames = length // width
        kept = _frames_to_load(frames, len(data) - pos, width, padding)
        if kept < frames:
            self.load_warnings.append(_cut_sample_text(what, frames, kept))
        body = bytes(data[pos:pos + kept * width])
        if len(body) < kept * width:
            self.load_warnings.append(f"{what} is cut short by the end of the file; the missing part is silent.")
            body += bytes(kept * width - len(body))
        smp.waveform = _decode_pcm(body, wide)
        extra = bytes(data[pos + frames * width:pos + length]) if kept == frames else b''
        whole = kept == frames and pos + length <= len(data)   # the file holds every byte the header claims
        pos += length
        if wide:
            loop_start, loop_end = loop_start // 2, loop_end // 2
        loop_end = min(loop_end, kept)
        if flags & _SMP_LOOP and loop_start < loop_end:
            smp.repeat_point, smp.repeat_len = loop_start, loop_end - loop_start
            smp.loop_type = Sample.LOOP_PINGPONG if flags & _SMP_PINGPONG else Sample.LOOP_FORWARD
        # Otherwise saving rewrites the length (and keeps the header's other bytes).
        smp._imf_raw = (header, smp._fields(), extra) if whole else (header, None, b'')
        return smp, pos

    # Saving ---------------------------------------------------------------------------

    def _song_fields(self) -> tuple:
        return (self.songname, self.flags, self.initial_speed, self.initial_tempo, self.global_volume,
                self.amplification, tuple(self.channel_names), tuple(self.channel_chorus), tuple(self.channel_reverb),
                tuple(self.channel_panning), tuple(self.channel_status[:self.n_channels]), self.n_channels)

    def _orders_for_save(self) -> list[int]:
        """The stored order list (``ordNum`` entries): ``order_list_raw`` with ``pattern_seq``'s edits applied.

        ``+++`` entries stay before the order they preceded, so ``Txx`` jumps
        (which count them) keep their targets.
        """
        return _rebuild_order_list(self.order_list_raw, self.pattern_seq, _ORDER_SKIP, self._ORDER_END)

    @staticmethod
    def _put_text(header: bytearray, offset: int, size: int, text: str, what: str) -> None:
        if _decode_text(bytes(header[offset:offset + size])) == text:
            return       # unchanged: keep the stored bytes, padding included
        encoded = _encode_latin1(text, what)
        if len(encoded) >= size:
            raise ValueError(f"{what} {text!r} is longer than {size - 1} characters.")
        header[offset:offset + size] = encoded.ljust(size, b'\x00')

    def _encode_header(self, n_orders: int, n_patterns: int) -> bytes:
        n_channels = self.n_channels
        if self.channel_status[n_channels - 1] == _STATUS_DISABLED:
            raise ValueError(f"Channel {n_channels - 1} is disabled, and IMF files end at the last channel that is "
                             "not: enable it (set_channel_enabled) or remove it.")
        unchanged = self._header_raw and self._header_fields == self._song_fields()
        header = bytearray(self._header_raw or bytes(_HEADER_SIZE))
        if not unchanged:
            self._put_text(header, 0, 32, self.songname, 'Song name')
            self._check_range("speed", self.initial_speed, 0, 255)       # set_default_speed takes 1-255
            self._check_range("tempo", self.initial_tempo, 32, 255)
            self._check_range("global volume", self.global_volume, 0, 64)
            self._check_range("amplification", self.amplification, 4, 127)
            header[48:52] = bytes([self.initial_speed, self.initial_tempo, self.global_volume, self.amplification])
            header[60:64] = _SIGNATURE
            for ch in range(32):
                at = 64 + _CHANNEL_SIZE * ch
                self._put_text(header, at, 12, self.channel_names[ch] if ch < n_channels else '', 'Channel name')
                status = self.channel_status[ch] if ch < n_channels else _STATUS_DISABLED
                values = (self.channel_chorus[ch], self.channel_reverb[ch], self.channel_panning[ch], status)
                if any(not 0 <= v <= 255 for v in values):
                    raise ValueError(f"Channel {ch} chorus, reverb and panning are 0-255.")
                if status not in (_STATUS_ENABLED, _STATUS_MUTED, _STATUS_DISABLED):
                    raise ValueError(f"Channel {ch} status {status!r} (0 enabled, 1 muted, 2 disabled).")
                header[at + 12:at + 16] = bytes(values)
        struct.pack_into('<4H', header, 32, n_orders, n_patterns, len(self.instruments), self.flags & 0xFFFF)
        return bytes(header)

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        skipped = self._skipped_bytes(pat)
        if skipped is not None:
            return skipped
        stored = getattr(pat, '_imf_raw', None)
        n_channels = self.n_channels
        notes = pat._stored_cells()     # while the grid is not built, only the stored cells can hold anything
        columns = cast('dict[int, Iterable[tuple[int, IMFNote]]]',     # IMF cells
                       {ch: rows.items() for ch, rows in notes.items() if ch < pat.n_channels} if notes is not None
                       else {ch: enumerate(column) for ch, column in enumerate(pat.data)})
        cells = {}
        for ch in sorted(columns):
            rows = {row: key for row, cell in columns[ch]
                    if row < pat.n_rows and (key := self._cell_key(cell)) != _EMPTY_CELL}
            if rows:
                cells[ch] = rows
        if stored is not None and stored[1:] == (n_channels, pat.n_rows, cells):
            return stored[0]   # unchanged: the stored bytes
        data = cast('list[list[IMFNote]]', pat.data)   # IMF cells
        self._check_rows(pat.n_rows)
        out = bytearray()
        for row in range(pat.n_rows):
            for ch in range(pat.n_channels):
                cell = data[ch][row]
                key = self._cell_key(cell)
                if key == _EMPTY_CELL:
                    continue
                where = f"Pattern {p_idx}, row {row}, channel {ch}"
                mask, body = ch, bytearray()
                if cell.period or cell.instrument_idx:
                    mask |= 0x20
                    body += bytes([self._encode_note(cell.period, where), self._encode_instrument(cell, where)])
                effects = [self._encode_effect(text, where) for text in (cell.effect, cell.effect2)]
                if cell.effect and cell.effect2:
                    mask |= 0xC0
                    body += bytes(effects[0] + effects[1])
                elif cell.effect:
                    mask |= 0x40
                    body += bytes(effects[0])
                elif cell.effect2:
                    mask |= 0x80
                    body += bytes(effects[1])
                out.append(mask)
                out += body
            out.append(0)
        if len(out) + 4 > 0xFFFF:
            raise ValueError(f"Pattern {p_idx} takes {len(out) + 4} bytes; an IMF pattern holds at most 65535.")
        return struct.pack('<2H', len(out) + 4, pat.n_rows) + bytes(out)

    @staticmethod
    def _cell_key(cell: IMFNote) -> tuple[str, int, str, str]:
        return cell.period or '', cell.instrument_idx, cell.effect or '', cell.effect2 or ''

    def _encode_note(self, period: str, where: str) -> int:
        if not period:
            return _NO_NOTE
        text = self._canonical_note(period)
        if text == 'off':
            return _NOTE_OFF
        index = Song._note_number(text) - _FIRST_MAP_NOTE
        return (index // 12) << 4 | index % 12

    @staticmethod
    def _encode_instrument(cell: IMFNote, where: str) -> int:
        if not 0 <= cell.instrument_idx <= 255:
            raise ValueError(f"{where}: instrument {cell.instrument_idx} (IMF: 1-255).")
        return cell.instrument_idx

    def _encode_effect(self, text: str, where: str) -> tuple[int, int]:
        if not text:
            return 0, 0
        try:
            canonical = self._canonical_effect(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: {exc}") from None
        return _effect_bytes(canonical)

    def _encode_instrument_header(self, inst: IMFInstrument, idx: int) -> bytes:
        stored = getattr(inst, '_imf_raw', None)
        if stored is not None and stored[1] == inst._fields():
            return stored[0]
        header = bytearray(stored[0] if stored is not None else bytes(_INSTRUMENT_SIZE))
        if stored is None:
            header[380:384] = b'II10'
        self._put_text(header, 0, 32, inst.name, 'Instrument name')
        if len(inst.sample_map) != _MAP_NOTES or any(not 0 <= v <= 255 for v in inst.sample_map):
            raise ValueError(f"Instrument {idx}: the note map holds {_MAP_NOTES} sample numbers 0-255.")
        header[32:152] = bytes(inst.sample_map)
        for kind_idx, env in enumerate(inst._envelopes()):
            if len(env.nodes) > 16:
                raise ValueError(f"Instrument {idx}: an envelope has at most 16 points.")
            for n, (tick, value) in enumerate(env.nodes):
                struct.pack_into('<2H', header, 160 + 64 * kind_idx + 4 * n, tick, value)
            at = 352 + 8 * kind_idx
            flags = header[at + 4] & ~(_ENV_ON | _ENV_SUSTAIN | _ENV_LOOP) & 0xFF
            flags |= (_ENV_ON if env.enabled else 0) | (_ENV_SUSTAIN if env.sustain else 0) | (_ENV_LOOP if env.loop else 0)
            header[at:at + 5] = bytes([len(env.nodes), env.sustain_point, env.loop_start, env.loop_end, flags])
        self._check_range(f"Instrument {idx} fadeout", inst.fadeout, 0, 0xFFFF)
        struct.pack_into('<2H', header, 376, inst.fadeout, len(inst.samples))
        return bytes(header)

    def _encode_sample(self, smp: IMFSample, where: str) -> bytes:
        has_data = len(smp.waveform) > 0
        if has_data and smp.is_16bit != (smp.waveform.typecode == 'h'):
            raise ValueError(f"{where}: is_16bit does not match its waveform's sample width.")
        body = _encode_pcm(smp.waveform, smp.is_16bit) if has_data else b''
        stored = getattr(smp, '_imf_raw', None)
        if stored is not None and stored[1] == smp._fields():
            return stored[0] + body + stored[2]
        header = bytearray(stored[0] if stored is not None else bytes(_SAMPLE_HEADER_SIZE))
        if stored is None:
            header[60:64] = b'IS10'
        self._put_text(header, 0, 13, smp.name, f"{where} name")
        width = 2 if smp.is_16bit else 1
        flags = header[48] & ~(_SMP_LOOP | _SMP_PINGPONG | _SMP_16BIT | _SMP_PANNING) & 0xFF
        flags |= (_SMP_16BIT if smp.is_16bit else 0) | (_SMP_PANNING if smp.use_panning else 0)
        loop_start = loop_end = 0
        if smp.loop_type != Sample.LOOP_NONE and smp.repeat_len > 0:
            flags |= _SMP_LOOP | (_SMP_PINGPONG if smp.loop_type == Sample.LOOP_PINGPONG else 0)
            loop_start, loop_end = smp.repeat_point * width, (smp.repeat_point + smp.repeat_len) * width
        self._check_range(f"{where} volume", smp.volume, 0, 255)      # set_sample_volume takes 0-64
        self._check_range(f"{where} panning", smp.panning, 0, 255)
        self._check_range(f"{where} rate", smp.c5speed, 0, 0xFFFFFFFF)
        struct.pack_into('<4I', header, 16, len(body), loop_start, loop_end, smp.c5speed)
        header[32], header[33], header[48] = smp.volume, smp.panning, flags
        return bytes(header) + body

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as an Imago Orpheus module (unchanged parts keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        """
        if verbose:
            print(f'Saving to {self._module_label(fname)}... ', end='', flush=True)
        if validate_samples:
            self.validate_samples()
        orders = self._orders_for_save()
        if len(orders) > self.MAX_ORDERS:
            raise ValueError(f"An IMF order list holds at most {self.MAX_ORDERS} orders (got {len(orders)}).")
        if any(not 0 <= order <= 255 for order in orders):
            raise ValueError("IMF orders name patterns 0-254.")
        n_patterns = self._stored_pattern_count()
        if n_patterns > self.MAX_PATTERNS:
            raise ValueError(f"IMF files hold at most {self.MAX_PATTERNS} patterns ({n_patterns} stored).")
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"IMF files hold at most {self.MAX_INSTRUMENTS} instruments.")
        out = bytearray(self._encode_header(len(orders), n_patterns))
        if self._order_raw and list(self._order_raw[:len(orders)]) == orders:
            out += self._order_raw
        else:
            out += bytes(orders).ljust(256, bytes([_ORDER_SKIP]))
        for p_idx in range(n_patterns):
            out += self._encode_pattern(self.patterns[p_idx], p_idx)
        for i_idx, inst in enumerate(self.instruments, start=1):
            out += self._encode_instrument_header(inst, i_idx)
            for s_idx, smp in enumerate(inst.samples, start=1):
                out += self._encode_sample(smp, f"Instrument {i_idx} sample {s_idx}")
        out += self._trailer
        self._write_module(fname, out)
        if verbose:
            print('done.')
