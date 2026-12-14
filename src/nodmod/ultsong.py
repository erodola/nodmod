"""UltraTracker modules (``.ult``): load, edit, save, and time them.

UltraTracker (1993-1995, PC, for the Gravis UltraSound) has 1-32 channels, up
to 255 samples (8- or 16-bit, with forward or ping-pong loops) and up to 256
patterns of 64 rows (orders name patterns 0-253). ``ULTSong`` shares S3M's
samples (with rates) and its editing API; what differs:

- Each cell has two effect columns: ``effect`` and ``effect2``, both in
  ProTracker's letters (``F06``, ``A0F``). :meth:`ULTSong.set_effect2` and
  ``set_note(..., effect2=...)`` write the second one, and the effect helpers
  write into it with ``if_occupied='second_column'``. ``effect`` is the
  command in the stored command byte's low nibble, with the first parameter
  byte; ``effect2`` the high nibble, with the second.
- Cells have no volume column; ``Cxx`` sets a volume of 0-255 (``set_volume``
  takes 0-255), and sample volumes are 0-255 too.
- ``Fxx`` sets the speed up to ``F2F`` and the tempo from ``F30`` (``F00``:
  speed 6 and tempo 125); ``Bxx`` sets the panning (``B0x``), ``9xx`` starts the
  sample at ``xx * 1024``, ``E8x`` (version 4) adds ``x`` ticks to the row.
  Version 1-2 files do not play ``0xy``, version 1-3 files ``7xy`` and ``E8x``.
- Notes run from ``C-2`` to ``B-9`` (octave numbers as in S3M). A sample's rate
  (``c2spd``, UltraTracker's "C-4 speed") is the rate ``C-4`` plays it at; version 4
  files store it (older ones play every sample at 8363 Hz) and a ``finetune`` in
  32768ths of a semitone.
- A sample loop plays until the note is released: it is a sustain loop.
- The song starts at speed 6 and tempo 125 (the file stores no others), with
  each channel's panning from the header (version 3 and later; older files pan
  channels left and right in turn). There is no restart position.
- The song message (``message``) is kept, in lines of 32 characters.
"""

from __future__ import annotations

import array
import copy
import functools
import numbers
import struct
import sys
from typing import TypeVar, cast

from . import _wav
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .modsong import _ProTrackerSong, _first_played_pattern
from .playback import ORDER_SKIP, TimingSetup, cell_columns
from .s3msong import _ScreamTrackerSong
from .song import Song, _Padding, _cut_sample_text, _encode_latin1, _frames_to_load
from .types import FileSource, FileTarget, Note, Pattern, S3MSample, Sample, normalize_loop_type
from .views import CellView

__all__ = ['ULTNote', 'ULTSong']

_SIGNATURE = b'MAS_UTrack_V00'
_HEADER_SIZE = 48
_LINE = 32                 # song message: lines of 32 characters
_REPEAT = 0xFC             # an event repeated over several rows
_ORDER_END = 0xFF
_ORDER_SKIP = 0xFE
_SMP_16BIT = 0x04
_SMP_LOOP = 0x08
_SMP_PINGPONG = 0x10
_FIRST_NOTE = 24           # note byte 1 is C-2
_EMPTY_CELL = ('', 0, '', '')
_HEX = '0123456789ABCDEF'


def _sample_header_size(version: int) -> int:
    return 66 if version >= 4 else 64


def ult_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid ULT module (None if it is)."""
    if len(data) < _HEADER_SIZE or data[:14] != _SIGNATURE:
        return "no 'MAS_UTrack_V00' signature"
    if not 0x31 <= data[14] <= 0x34:
        return f"version byte {data[14]:#04x} (expected '1'-'4')"
    version = data[14] - 0x30
    pos = _HEADER_SIZE + data[47] * _LINE
    if len(data) < pos + 3 + 256:
        return "the file ends inside its header"
    n_samples = data[pos]
    pos += 1 + n_samples * _sample_header_size(version)
    if len(data) < pos + 258:
        return "the file ends inside the sample headers"
    n_channels = data[pos + 256] + 1
    if n_channels > 32:
        return f"{n_channels} channels (nodmod: 1-32)"
    return None


def _f_value(text: str) -> int | None:
    """The parameter of an ``Fxx`` effect, or None for another effect."""
    if len(text) == 3 and text[0] == 'F' and all(c in _HEX for c in text[1:]):
        return int(text[1:], 16)
    return None


def _f_kind(text: str) -> str | None:
    """``'speed'`` for ``F00``-``F2F`` (``F00``: speed 6 and tempo 125), ``'tempo'`` for ``F30``-``FFF``, else None."""
    value = _f_value(text)
    if value is None:
        return None
    return 'speed' if value < 0x30 else 'tempo'


def _note_name(value: int) -> str:
    """The note of a stored note byte 1-96 (1 = ``C-2``)."""
    index = value + _FIRST_NOTE - 1
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _effect_text(command: int, param: int) -> str:
    return f"{_HEX[command]}{param:02X}" if command or param else ''


def _read_track(data: bytes, pos: int):
    """Read one channel's 64 rows of a pattern at ``pos``: ``(cells, starts, end)``.

    ``cells`` maps a row to ``(note, sample, effect, effect2)``; ``starts`` holds
    the rows where an event starts. A repeat count of 0 ends the track there; a
    run past row 63 is cut.
    """
    cells: dict[int, tuple[str, int, str, str]] = {}
    starts = set()
    row = 0
    end = len(data)
    while row < 64:
        repeat = 1
        if pos < end and data[pos] == _REPEAT:
            repeat = data[pos + 1] if pos + 1 < end else 0
            pos += 2
        event = bytes(data[pos:pos + 5]).ljust(5, b'\x00')   # bytes past the end read as zeros
        pos += 5
        if repeat == 0:
            break
        note, sample, command, param1, param2 = event
        cell = (_note_name(note) if 1 <= note <= 96 else '', sample,
                _effect_text(command & 0x0F, param1), _effect_text(command >> 4, param2))
        starts.add(row)
        for _ in range(min(repeat, 64 - row)):
            if cell != _EMPTY_CELL:
                cells[row] = cell
            row += 1
    return cells, frozenset(starts), min(pos, end)


def _decode_pcm(raw: bytes, wide: bool) -> array.array:
    """Signed 8-bit, or signed 16-bit little-endian, sample data."""
    if not wide:
        return array.array('b', raw)
    pcm = array.array('h', raw[:len(raw) & ~1])
    if sys.byteorder == 'big':
        pcm.byteswap()
    return pcm


def _encode_pcm(waveform, wide: bool) -> bytes:
    pcm = array.array('h' if wide else 'b', waveform)
    if wide and sys.byteorder == 'big':
        pcm.byteswap()
    return pcm.tobytes()


# How a cell's two effects play. The timing follows OpenMPT's playback, which has one effect
# column and a volume column: both effects become commands (named as below), one stays in the
# effect column and the other moves to the volume column if it fits there. A global command
# that fits nowhere goes to the first channel of the row whose effect column is free, which is
# often the cell being loaded (it is then overwritten): what the timing plays depends on it.
_WEIGHTS = {kind: idx for idx, kind in enumerate((
    'NONE', 'KEYOFF', 'TREMOLO', 'VIBRATO', 'CMDEX', 'PANNING', 'PORTA_UP', 'PORTA_DOWN', 'VOLSLIDE',
    'VIBRATO_VOL', 'VOLUME', 'REVERSE_OFFSET', 'OFFSET', 'RETRIG', 'ARPEGGIO', 'TONE', 'TONE_VOL',
    'TEMPO', 'SPEED', 'BREAK'))}
_ABSOLUTE = frozenset({'ARPEGGIO', 'PANNING', 'OFFSET', 'BREAK', 'SPEED', 'TEMPO', 'KEYOFF', 'REVERSE_OFFSET',
                       'VOLUME'})
_IT_TONE_PORTAMENTO = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)


def _translate(command: int, param: int, version: int) -> tuple[str, int]:
    """The command one stored ULT effect plays as: ``(kind, param)``, a kind named in ``_WEIGHTS``."""
    if command == 0x0:
        return ('ARPEGGIO' if param and version >= 3 else 'NONE'), param
    if command == 0x5:
        kind = 'NONE'
        if param & 0x0F == 0x02 or param & 0xF0 == 0x20:
            kind, param = 'CMDEX', 0x9F                   # play backwards
        if (param & 0x0F == 0x0C or param & 0xF0 == 0xC0) and version >= 3:
            kind, param = 'KEYOFF', 0
        return kind, param
    if command == 0x7:
        return ('TREMOLO' if version >= 4 else 'NONE'), param
    if command == 0xA:
        return 'VOLSLIDE', (param & 0xF0 if param & 0xF0 else param)
    if command == 0xB:
        return 'PANNING', (param & 0x0F) * 0x11
    if command == 0xD:
        return 'BREAK', 10 * (param >> 4) + (param & 0x0F)
    if command == 0xE:
        sub, low = param >> 4, param & 0x0F
        if sub == 0x1:
            return 'PORTA_UP', 0xF0 | low
        if sub == 0x2:
            return 'PORTA_DOWN', 0xF0 | low
        if sub == 0x8:
            return ('CMDEX', 0x60 | low) if version >= 4 else ('NONE', param)
        if sub == 0x9:
            return 'RETRIG', low
        if sub == 0xA:
            return 'VOLSLIDE', low << 4 | 0x0F
        if sub == 0xB:
            return 'VOLSLIDE', 0xF0 | low
        if sub in (0xC, 0xD):
            return 'CMDEX', param
        return 'NONE', param
    if command == 0xF:
        return ('SPEED' if param <= 0x2F else 'TEMPO'), param
    return {0x1: 'PORTA_UP', 0x2: 'PORTA_DOWN', 0x3: 'TONE', 0x4: 'VIBRATO', 0x9: 'OFFSET',
            0xC: 'VOLUME'}.get(command, 'NONE'), param


def _fits_volume_column(kind: str, param: int, force: bool) -> bool:
    """Whether this command can move to the volume column (with ``force``, also at a loss of precision)."""
    if kind == 'VOLUME':
        return force or not param & 3
    if kind in ('PORTA_UP', 'PORTA_DOWN'):
        return force or (not param & 3 and param < 0xE0)
    if kind == 'TONE':
        return param >= 0xF0 or force or param in _IT_TONE_PORTAMENTO
    if kind == 'VIBRATO':
        return force or (param & 0x0F <= 9 and not param & 0xF0)
    if kind == 'PANNING':
        return True
    if kind == 'VOLSLIDE':
        return bool(param) and (not param & 0x0F or not param & 0xF0 or param & 0x0F == 0x0F or param & 0xF0 == 0xF0)
    if kind == 'CMDEX':
        return param & 0xF0 == 0x80 or (param >= 0x9E and param & 0xF0 == 0x90 and force)
    return False


def _is_global(kind: str, param: int) -> bool:
    return kind in ('SPEED', 'TEMPO', 'BREAK') or (kind == 'CMDEX' and param & 0xF0 in (0x60, 0x90, 0xB0, 0xE0))


@functools.lru_cache(maxsize=4096)
def _loaded_event(effect: str, effect2: str, version: int) -> tuple[tuple[str, int], tuple[str, int] | None]:
    """``(effect column, lost command)`` that a cell's two effects play as.

    The lost command is one that fitted neither column, or None.
    """
    c1, p1 = _translate(int(effect[0], 16), int(effect[1:], 16), version) if effect else ('NONE', 0)
    c2, p2 = _translate(int(effect2[0], 16), int(effect2[1:], 16), version) if effect2 else ('NONE', 0)
    if c1 == 'OFFSET' and c2 == 'OFFSET':
        return ('OFFSET', ((p2 << 8 | p1) >> 6) & 0xFF), None
    if c1 == 'OFFSET':
        offset, p1 = p1 * 4, min(p1 * 4, 0xFF)
        if offset > 0xFF and _WEIGHTS[c2] < _WEIGHTS['OFFSET']:
            return ('OFFSET', offset & 0xFF), None
    elif c2 == 'OFFSET':
        offset, p2 = p2 * 4, min(p2 * 4, 0xFF)
        if offset > 0xFF and _WEIGHTS[c1] < _WEIGHTS['OFFSET']:
            return ('OFFSET', offset & 0xFF), None
    elif c1 == c2:
        c2 = 'NONE'
    if c2 == 'NONE':
        c1, p1, c2, p2 = c2, p2, c1, p1
    # Pairs that merge into one command: a volume slide and a vibrato of speed 0, an offset and "backwards".
    if c2 == 'VOLSLIDE' and c1 == 'VIBRATO' and p1 == 0:
        c2, c1 = 'VIBRATO_VOL', 'NONE'
    elif c1 == 'VOLSLIDE' and c2 == 'VIBRATO' and p2 == 0:
        c2, p2, c1 = 'VIBRATO_VOL', p1, 'NONE'
    elif c2 == 'OFFSET' and c1 == 'CMDEX' and p1 == 0x9F:
        c2, c1 = 'REVERSE_OFFSET', 'NONE'
    elif c2 == 'CMDEX' and p2 == 0x9F and c1 == 'OFFSET':
        c2, p2, c1 = 'REVERSE_OFFSET', p1, 'NONE'
    # Place the pair: one command moves to the volume column if it fits (exactly, then at a loss of
    # precision) and the other keeps the effect column; when neither fits, the lower-ranked one is lost.
    if c1 == c2 and c1 in _ABSOLUTE:
        c2 = 'NONE'
    for n in range(4):
        if c1 == 'NONE' or _fits_volume_column(c1, p1, n > 1):
            return (c2, p2), None
        c1, p1, c2, p2 = c2, p2, c1, p1
    if _WEIGHTS[c1] > _WEIGHTS[c2]:
        c1, p1, c2, p2 = c2, p2, c1, p1
    if c2 == 'OFFSET' and p2 == 0:
        return (c1, p1), None
    return (c2, p2), (c1, p1)


def _loaded_pattern(columns: list[list[tuple[str, str]]], starts: list[frozenset[int]], version: int,
                    fix_speed_zero: bool) -> list[list[tuple[str, int]]]:
    """The effect column each cell of a pattern plays once loaded: ``grid[channel][row]``.

    ``columns[channel][row]`` are the cell's ``(effect, effect2)``; ``starts[channel]``
    the rows where an event of the track starts (a repeated event moves its lost
    command once). Channels load one after another: a lost global command goes to
    the first channel of its row whose effect column is free, unless the row has the
    same command; when that is the channel being loaded, its own cell overwrites it.
    With ``fix_speed_zero``, ``F00`` becomes speed 6 and tempo 125 (see :func:`_write_tempo_125`).
    """
    n_channels = len(columns)
    grid = [[('NONE', 0)] * 64 for _ in range(n_channels)]
    for ch in range(n_channels):
        column, first_rows = columns[ch], starts[ch]
        for row in range(64):
            effect, effect2 = column[row]
            main, lost = _loaded_event(effect, effect2, version) if effect or effect2 else (('NONE', 0), None)
            if lost is not None and row in first_rows and _is_global(*lost):
                if all(grid[other][row][0] != lost[0] for other in range(ch)):
                    for other in range(ch):
                        if grid[other][row][0] == 'NONE':
                            grid[other][row] = lost
                            break
            grid[ch][row] = main
    if fix_speed_zero:
        for row in range(64):
            for ch in range(n_channels):
                if grid[ch][row] == ('SPEED', 0):
                    grid[ch][row] = ('SPEED', 6)
                    _write_tempo_125(grid, row)
    return grid


def _write_tempo_125(grid: list[list[tuple[str, int]]], row: int) -> None:
    """Write tempo 125 on ``row`` of a loaded pattern, or the first row after it with room.

    Nothing is written when the row already has a tempo. The tempo goes on the
    first channel with no effect, else on one with a panning command (which
    moves to the volume column); with neither, the next row is tried.
    """
    while row < 64:
        cells = [grid[ch][row] for ch in range(len(grid))]
        if any(kind == 'TEMPO' for kind, _ in cells):
            return
        for ch, (kind, _) in enumerate(cells):
            if kind == 'NONE':
                grid[ch][row] = ('TEMPO', 125)
                return
        for ch, (kind, _) in enumerate(cells):
            if kind == 'PANNING':            # moved to the volume column to make room
                grid[ch][row] = ('TEMPO', 125)
                return
        row += 1


def _timing_commands(grid: list[list[tuple[str, int]]], row: int) -> list[tuple[int, str, int]]:
    """A loaded row's speed, tempo, break and tick-delay commands, in the playback simulation's terms."""
    out = []
    for ch, column in enumerate(grid):
        kind, param = column[row]
        if kind == 'SPEED':
            out.append((ch, 'A', param))
        elif kind == 'TEMPO':
            out.append((ch, 'T', param))
        elif kind == 'BREAK':
            out.append((ch, 'C', param))
        elif kind == 'CMDEX' and param & 0xF0 == 0x60:
            out.append((ch, 'S', param))
    return out


class ULTNote(Note):
    """An UltraTracker cell: a note, a sample and two effects (``C-5 01 F06 A0F``)."""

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
        sample = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        return f"{period} {sample} {self.effect or '---'} {self.effect2 or '---'}"

    def is_empty(self) -> bool:
        """Return True if the cell holds no note, sample or effect."""
        return not (self.instrument_idx or self.period or self.effect or self.effect2)


def _new_sample() -> S3MSample:
    """An empty ULT sample slot: an S3M sample with a loop type, a file name and a finetune."""
    smp = S3MSample()
    smp.loop_type = Sample.LOOP_NONE
    smp.finetune = 0
    smp.volume = 0
    return smp


class _ULTVolumes(_scaling._Volumes):
    """``scale_volume`` for ULT: ``Cxx`` (0-255) and slides in both effect columns; sample volumes 0-255."""

    MAX = 255
    DEFAULT_MAX = 255

    def explicit(self, note):
        out = []
        for where in ('effect', 'effect2'):
            info = _scaling._decode(getattr(note, where), self.fmt) if getattr(note, where) else None
            if info is not None and info.name == 'volume':
                out.append((where, info.value))
        return out

    def write(self, note, where, value):
        setattr(note, where, f"C{value:02X}")

    def slides(self, note, factor):
        out = []
        for where in ('effect', 'effect2'):
            text = getattr(note, where)
            info = _scaling._decode(text, self.fmt) if text else None
            if info is None or info.name not in _scaling._VOLUME_SLIDES:
                continue
            arg = _scaling.scale_slide_arg(info.arg, factor, False, info.is_extended)
            new = f"{info.raw[0]}{arg:02X}"
            out.append((lambda note=note, where=where, new=new: setattr(note, where, new))
                       if new != info.raw else (lambda: None))
        return out

    def free_place(self, note):
        return 'effect' if not note.effect else 'effect2' if not note.effect2 else None


_ULTSongT = TypeVar('_ULTSongT', bound='ULTSong')   # copy() returns the song's own class


class ULTSong(_ScreamTrackerSong):
    """An UltraTracker module (``.ult``). See the module docstring for how it differs from S3M."""

    _FORMAT_NAME = 'ULT'   # in error messages

    ROWS = 64
    MAX_CHANNELS = 32
    MAX_SAMPLES = 255
    MAX_PATTERNS = 256
    MAX_ORDERS = 256
    _MAX_PATTERNS = 0xFE    # patterns orders can name (0-253; 254 skips an order, 255 ends the list)
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SAMPLE_NAME = 32
    _MAX_SAMPLE_RATE = 0xFFFF
    _RATE_NOTE = 'C-4'
    _S3M_LOOP_RULES = False
    _NOTE_OCTAVES = (2, 9)
    _NOTE_SPECIALS = ()
    _EFFECT_LETTERS = _HEX
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _CELL_INSTRUMENT_MAX = 255
    _EFFECT_EXAMPLE = 'F06'
    _MAX_SPEED = 0x2F
    _MIN_TEMPO_COMMAND = 0x30
    GLOBAL_EFFECTS = frozenset({'D', 'F', 'E8'})
    _EFFECT_COLUMNS = ('effect', 'effect2')
    _VOLUMES = _ULTVolumes
    _SAMPLE_CLASS = staticmethod(_new_sample)
    _NOTE_CLASS = ULTNote

    def __init__(self):
        """Create an empty 4-channel UltraTracker module (version 4: UltraTracker 1.6) with one pattern."""
        super().__init__()
        self.samples = [_new_sample() for _ in range(self.MAX_SAMPLES)]
        self.songname = ''
        self.version = 4
        self.message = ''
        self._n_channels = 4
        self.channel_panning = [0x03 if ch & 1 == 0 else 0x0C for ch in range(32)]
        self._name_raw = b''
        self._message_raw = b''
        self._order_raw = b''
        self._panning_raw = b''
        self._n_sample_headers = 0
        self._trailer = b''
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving ULT songs."""
        return 'ult'

    def _tracker_text(self) -> str:
        return f"UltraTracker {('<1.4', '1.4', '1.5', '1.6')[self.version - 1]}"

    def copy(self: _ULTSongT) -> _ULTSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Channels --------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Number of channels (1-32)."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every pattern (up to 32)."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} (ULT supports 1-{self.MAX_CHANNELS}).")
        for pat in self.patterns:
            for _ in range(count):
                pat.data.append([ULTNote() for _ in range(pat.n_rows)])
            pat.n_channels += count
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from every pattern (its panning goes with it)."""
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise TypeError(f"Invalid channel index {channel!r} (expected an int).")
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
            tracks = getattr(pat, '_ult_tracks', None)
            if tracks is not None and channel < len(tracks):
                del tracks[channel]   # the stored tracks follow their channels
        self._n_channels -= 1
        del self.channel_panning[channel]
        self.channel_panning.append(0)
        # Channels past the last (and all of them in version 1-2 files, which pan channels by
        # position) are not stored: give them the values a loaded file has.
        for idx in range(0 if self.version < 3 else self._n_channels, 32):
            self.channel_panning[idx] = 0x03 if idx & 1 == 0 else 0x0C
        self._channel_removed(channel)
        self._on_mutation()

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (1-32)."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n!r} (ULT supports 1-{self.MAX_CHANNELS}).")
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while self.n_channels > n:
            self.remove_channel(self.n_channels - 1)

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for pat in self.patterns:     # the stored tracks follow their channels
            tracks = getattr(pat, '_ult_tracks', None)
            if tracks is not None:
                tracks.extend([None] * (max(ch1, ch2) + 1 - len(tracks)))
                tracks[ch1], tracks[ch2] = tracks[ch2], tracks[ch1]
        if self.version < 3:
            return   # these files pan channels by position
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's starting panning, 0 (left) to 255 (right), stored in 16 steps (``channel_panning``).

        Version 1 and 2 files store no panning (channels pan left and right in turn).
        """
        self._check_int_index("channel", channel)
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        self._check_range("panning", panning, 0, 255)
        if self.version < 3:
            raise ValueError(f"Version {self.version} ULT files store no channel panning (version 3 and later do).")
        self.channel_panning[channel] = panning >> 4

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's starting panning, 0-255."""
        self._check_int_index("channel", channel)
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        if self.version < 3:
            return 192 if channel & 1 else 64
        return (self.channel_panning[channel] & 0x0F) * 16 + 8

    # Cells -----------------------------------------------------------------------

    def _new_pattern(self) -> Pattern:
        return Pattern._from_cells(self.ROWS, self.n_channels, ULTNote, {})

    @staticmethod
    def _check_int_index(what: str, value) -> None:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"Invalid {what} index {value!r} (expected an int).")

    def _cell(self, sequence_idx: int, channel: int, row: int) -> ULTNote:
        self._check_int_index("channel", channel)
        self._check_int_index("row", row)
        pat = self._get_sequence_pattern(sequence_idx)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels - 1}).")
        return pat.data[channel][row]

    def _canonical_effect(self, effect: str) -> str:
        text = super()._canonical_effect(effect)
        return '' if text == '000' else text   # stored as two zero bytes: no effect

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, effect2: str | None = None) -> None:
        """Write a note into a pattern slot.

        ``period`` is a note from ``C-2`` to ``B-9``, or ``''``; ``instrument_idx``
        a sample 1-255 (0: none). Without ``effect`` / ``effect2`` the cell keeps
        its current one; ``''`` clears it unless it is a global effect (speed,
        tempo, pattern break, ``E8x``), which is kept.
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
        self._get_sequence_pattern(sequence_idx).data[channel][row] = ULTNote(
            instrument_idx, period, *cast('list[str]', effects))   # each one set above
        self._on_mutation()

    def set_note_rc(self, sequence_idx: int, row: int, channel: int, instrument_idx: int, period: str,
                    effect: str | None = None, effect2: str | None = None) -> None:
        """Write a ULT note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, effect2)

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, samples and channel effects in every pattern (global effects stay)."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [ULTNote(effect=self._preserved_effect(note.effect),
                                         effect2=self._preserved_effect(note.effect2))
                                 for note in pat.data[channel]]
        self._on_mutation()

    def _global_effect_kind(self, effect) -> str:
        """``Fxx`` is ``'F:speed'`` up to ``F2F`` and ``'F:tempo'`` from ``F30``; ``F00`` (both) is ``'F'``."""
        value = _f_value(self._effect_text(effect).strip().upper())
        if value is not None:
            return 'F' if value == 0 else 'F:speed' if value < 0x30 else 'F:tempo'
        return super()._global_effect_kind(effect)

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """The tempo a cell (either column) or an effect sets (``F30``-``FFF``; ``F00``: 125), or None."""
        for text in ULTSong._cell_effects(note_or_effect):
            if text[:1] == 'F' and len(text) == 3:
                value = int(text[1:], 16)
                if value >= 0x30 or value == 0:
                    return value or 125
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a cell (either column) or an effect sets (``F01``-``F2F``; ``F00``: 6), or None."""
        for text in ULTSong._cell_effects(note_or_effect):
            if text[:1] == 'F' and len(text) == 3:
                value = int(text[1:], 16)
                if value < 0x30:
                    return value or 6
        return None

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-255, with ``Cxx``."""
        self._check_range("volume", volume, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_sample_offset(self, sequence_idx: int, channel: int, row: int, offset: int,
                          *, if_occupied: str = 'replace'):
        """Start the note's sample at ``offset * 1024`` samples (``9xx``; 0-255)."""
        self._check_range("sample offset", offset, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'sample_offset', offset, if_occupied=if_occupied)

    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace'):
        """ULT cells have no volume column."""
        raise NotImplementedError("ULT cells have no volume column; use set_volume (Cxx) or the second effect column.")

    # Speed and tempo ---------------------------------------------------------------
    # ULT files store no starting speed or tempo: a song starts at speed 6, tempo 125,
    # and ``Fxx`` effects on its first row set others (as in MOD, but ``F20``-``F2F``
    # set the speed too, and a cell has two effect columns).

    default_speed = _ProTrackerSong.default_speed
    default_tempo = _ProTrackerSong.default_tempo

    def set_default_speed(self, speed: int) -> None:
        """Make the song start at ``speed`` ticks per row (1-47) with an ``Fxx`` on its first row.

        See :meth:`set_default_tempo`; an ``F00`` there (speed 6 and tempo 125) counts as a speed.
        """
        self._set_first_row_f(speed, 1, self._MAX_SPEED, "speed")

    def set_default_tempo(self, bpm: int) -> None:
        """Make the song start at ``bpm`` (48-255) with an ``Fxx`` on its first row.

        The file stores no starting speed or tempo, so this writes the effect on
        row 0 of the first pattern played (orders before it that are skipped, such
        as those naming a pattern the file does not store, are passed over): it
        updates the ``Fxx`` already setting the tempo there (in either effect
        column), or uses the first channel whose two effect columns are empty.
        That pattern sets the tempo again each time it is played.

        :raises ValueError: ``bpm`` is out of range, the song plays no pattern, or every channel on that
            row holds an effect.
        """
        self._set_first_row_f(bpm, self._MIN_TEMPO_COMMAND, 255, "tempo")

    def _set_first_row_f(self, value: int, lo: int, hi: int, what: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise ValueError(f"Invalid ULT {what} {value!r} (expected {lo}-{hi}).")
        pat = _first_played_pattern(self)
        if pat is None:
            raise ValueError(f"The song plays no pattern; add one before setting its starting {what}.")
        cells = [pat.data[ch][0] for ch in range(pat.n_channels)]
        same_kind = [(cell, where) for cell in cells for where in self._EFFECT_COLUMNS
                     if _f_kind(getattr(cell, where)) == what]
        free = [(cell, 'effect') for cell in cells if not cell.effect and not cell.effect2]
        if not same_kind and not free:
            raise ValueError(f"Row 0 of the first pattern has an effect on every channel; "
                             f"free one to set the starting {what}.")
        cell, where = same_kind[-1] if same_kind else free[0]  # with several, the rightmost acts last
        setattr(cell, where, f"F{value:02X}")
        self._on_mutation()

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """The starting tempo for ``scale_tempo``: as in MOD, with ULT's ``F30``-``FFF`` in either column.

        An ``F00`` played on a row without a tempo sets the tempo back to 125,
        which does not scale: it is reported in ``errors`` (except on the first
        row, where the scaled starting tempo is written).
        """
        new = _scaling.scaled(125, factor)
        first = _first_played_pattern(self) if new != 125 else None
        if first is None:
            return None
        n_stored = self._stored_pattern_count()
        for p_idx in sorted(set(self.pattern_seq)):
            if p_idx >= n_stored:
                continue   # not stored: played as nothing
            pat = self.patterns[p_idx]
            grid =_loaded_pattern(*self._track_layout(pat), self.version, False)
            for row in range(1 if pat is first else 0, 64):
                kinds = [grid[ch][row] for ch in range(len(grid))]
                if ('SPEED', 0) in kinds and all(kind != 'TEMPO' for kind, _ in kinds):
                    errors.append(f"pattern {p_idx} row {row} channel {kinds.index(('SPEED', 0))}: F00 sets the "
                                  "tempo back to 125, which does not scale (write F06 and a tempo instead)")
        row0 = [first.data[ch][0] for ch in range(first.n_channels)]
        if any(_f_kind(getattr(cell, where)) == 'tempo' for cell in row0 for where in self._EFFECT_COLUMNS):
            return None  # the first row sets the tempo: scaled with the other commands
        lo = self._MIN_TEMPO_COMMAND
        if not lo <= new <= 255:
            errors.append(f"the starting tempo 125 would become {new} (expected {lo}-255)")
            return None
        if any(not cell.effect and not cell.effect2 for cell in row0):
            return lambda: self._set_first_row_f(new, lo, 255, "tempo")
        free = next(((row, ch) for row in range(1, first.n_rows) for ch in range(first.n_channels)
                     if not first.data[ch][row].effect and not first.data[ch][row].effect2), None)
        if free is None:
            errors.append("the first pattern has no free effect column for the starting tempo")
            return None
        row, ch = free
        notes.append(f"row 0 of the first pattern has an effect on every channel: the starting tempo ({new}) "
                     f"is set on row {row} (channel {ch}), so the rows before it keep tempo 125")

        def write() -> None:
            first.data[ch][row].effect = f"F{new:02X}"
        return write

    @property
    def initial_speed(self) -> int:
        """6: the speed every ULT song starts with, before its first row's ``Fxx``."""
        return 6

    @initial_speed.setter
    def initial_speed(self, value: int) -> None:
        if value != 6:
            raise NotImplementedError("ULT files store no song speed; set_default_speed writes Fxx on the first row.")

    @property
    def initial_tempo(self) -> int:
        """125: the tempo every ULT song starts with, before its first row's ``Fxx``."""
        return 125

    @initial_tempo.setter
    def initial_tempo(self, value: int) -> None:
        if value != 125:
            raise NotImplementedError("ULT files store no song tempo; set_default_tempo writes Fxx on the first row.")

    # Samples -----------------------------------------------------------------------

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        """The rate ``C-4`` plays a sample at: its rate, transposed by its finetune."""
        rate = 8363 if self.version < 4 else self._stored_rate(smp, sample_idx)
        if rate == 0:
            return 8363   # a rate of 0 plays at 8363 Hz (the finetune transposes nothing)
        finetune = getattr(smp, 'finetune', 0)
        return round(rate * 2 * 2 ** (finetune / (12 * 32768))) // 2 if finetune else rate

    def set_sample_rate(self, sample_idx: int, c2spd: int) -> None:
        """Set the rate in Hz the note ``C-4`` plays the sample at (1-65535; version 4 files store it)."""
        self._check_range("c2spd", c2spd, 1, self._MAX_SAMPLE_RATE)
        if self.version < 4 and c2spd != 8363:
            raise ValueError(f"Version {self.version} ULT files play every sample at 8363 Hz (version 4 stores rates).")
        super().set_sample_rate(sample_idx, c2spd)

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        """Set the sample's finetune, in 32768ths of a semitone (-32768 to 32767)."""
        self._check_range("finetune", finetune, -32768, 32767)
        self.get_sample(sample_idx).finetune = finetune
        self._on_mutation()

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume notes start with when they use this sample, 0-255."""
        self._check_range("sample volume", volume, 0, 255)
        self.get_sample(sample_idx).volume = volume

    def load_sample_from_raw(self, raw, sample_width: int, c2spd: int = 8363, name: str = "",
                             sample_idx: int | None = None) -> int:
        """Create a sample from raw mono PCM and return its 1-based index (see :meth:`S3MSong.load_sample_from_raw`).

        The sample plays at full volume (255); its name has at most 32 characters.
        """
        if isinstance(sample_width, bool):
            raise TypeError(f"Invalid sample width {sample_width!r} (expected 1 or 2).")
        if self.version < 4 and c2spd != 8363:
            raise ValueError(f"Version {self.version} ULT files play every sample at 8363 Hz (version 4 stores rates).")
        idx = super().load_sample_from_raw(raw, sample_width, c2spd, name, sample_idx)
        self._as_ult_sample(self.get_sample(idx))
        return idx

    def load_sample(self, fname: FileSource, sample_idx: int | None = None, name: str | None = None) -> int:
        """Load a WAV file into a sample slot (see :meth:`S3MSong.load_sample`); it plays at full volume (255).

        In version 1-3 files, which play every sample at 8363 Hz, the audio is resampled to 8363 Hz.
        """
        idx = super().load_sample(fname, sample_idx, name)
        self._as_ult_sample(self.get_sample(idx))
        return idx

    @property
    def _FIXED_SAMPLE_RATE(self) -> int | None:   # noqa: N802 (the base class's constant)
        """8363 in version 1-3 files, which play every sample at that rate (``load_sample`` resamples to it)."""
        return 8363 if self.version < 4 else None

    def _as_ult_sample(self, smp: S3MSample) -> None:
        smp.volume = 255
        smp.finetune = getattr(smp, 'finetune', 0)
        self._sample_changed(smp)

    _SAMPLE_TUNING_FIELDS = ('c2spd', 'finetune')

    def _sample_from_wav(self, path: str) -> S3MSample:
        scratch = ULTSong()
        scratch.version = self.version   # version 1-3 songs resample the WAV to 8363 Hz
        return scratch.get_sample(scratch.load_sample(path, 1))

    def _check_replacement_sample(self, new: S3MSample, keep_tuning: bool) -> None:
        if getattr(new, 'is_stereo', False):
            raise ValueError("ULT samples are mono; mix the sample down first.")
        super()._check_replacement_sample(new, keep_tuning)
        if not keep_tuning and self.version < 4 and new.c2spd not in (0, 8363):   # resampled to 8363 Hz
            self._check_sample_frames(-(-len(new.waveform) * 8363 // new.c2spd), new.is_16bit)

    def _replace_sample_data(self, target, source, keep_loop, keep_tuning, load_wav) -> None:
        if isinstance(source, S3MSample) and not keep_tuning and (
                not hasattr(source, 'finetune') or (self.version < 4 and source.c2spd != 8363)):
            self._check_replacement_sample(source, keep_tuning)
            source = copy.deepcopy(source)
            source.finetune = getattr(source, 'finetune', 0)   # S3M samples have none
            self._play_at_8363(source)
        super()._replace_sample_data(target, source, keep_loop, keep_tuning, load_wav)

    def copy_sample_from(self, src: Song, src_sample_idx: int, dst_sample_idx: int | None = None) -> int:
        """Copy a sample from another ULT song (see :meth:`Song.copy_sample_from`).

        Version 1-3 songs play every sample at 8363 Hz: a sample at another rate is
        resampled to 8363 Hz, so it keeps its pitch.
        """
        self._check_same_format(src, 'copy_sample_from')
        src._check_sample_idx(src_sample_idx, 'source ')
        smp = src.get_sample(src_sample_idx)
        if self.version < 4 and smp.c2spd not in (0, 8363):
            self._check_sample_frames(-(-len(smp.waveform) * 8363 // smp.c2spd), smp.is_16bit)
        idx = super().copy_sample_from(src, src_sample_idx, dst_sample_idx)
        self._play_at_8363(self.get_sample(idx))
        return idx

    def _play_at_8363(self, smp: S3MSample) -> None:
        """In a version 1-3 song, which plays every sample at 8363 Hz, resample a sample at another rate to it."""
        rate = smp.c2spd
        if self.version >= 4 or rate == 8363:
            return
        if rate > 0 and len(smp.waveform):
            audio = _wav.resample(_wav.WavAudio(list(smp.waveform), 2 if smp.is_16bit else 1, 1, rate), 8363)
            smp.waveform = array.array('h' if smp.is_16bit else 'b', audio.samples)
            n = len(smp.waveform)
            if smp.repeat_len:
                start = min(n, round(smp.repeat_point * 8363 / rate))
                length = min(n - start, round(smp.repeat_len * 8363 / rate))
                smp.repeat_point, smp.repeat_len = (start, length) if length else (0, 0)
        smp.c2spd = 8363   # a rate of 0 plays at 8363 Hz
        self._sample_changed(smp)

    def _pcm_set(self, target: S3MSample) -> None:
        was_empty = target.instrument_type == 0
        super()._pcm_set(target)
        if was_empty:
            target.volume = 255

    def set_sample_loop(self, sample_idx: int, start: int, length: int, loop_type: int | str = 'forward') -> None:
        """Loop the sample from ``start`` for ``length`` samples. ``loop_type``: ``'forward'`` or ``'pingpong'``.

        ``length`` 0 (or ``loop_type='none'``) turns the loop off. The loop plays
        until the note is released (a sustain loop).
        """
        kind = normalize_loop_type(loop_type)
        smp = self.get_sample(sample_idx)
        self._check_loop_ints(start, length)
        if start < 0 or length < 0 or start + length > len(smp.waveform):
            raise ValueError(f"Loop {start}+{length} does not fit sample {sample_idx} ({len(smp.waveform)} samples).")
        if kind == Sample.LOOP_NONE or length == 0:
            smp.repeat_point, smp.repeat_len, smp.loop_type = 0, 0, Sample.LOOP_NONE
        else:
            smp.repeat_point, smp.repeat_len, smp.loop_type = start, length, kind
        self._sample_changed(smp)

    def get_sample_loop_type(self, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how the sample's loop plays."""
        smp = self.get_sample(sample_idx)
        if smp.repeat_len <= 0:
            return 'none'
        return 'pingpong' if self._loop_type(smp) == Sample.LOOP_PINGPONG else 'forward'

    @staticmethod
    def _loop_type(smp) -> int:
        if smp.repeat_len <= 0:
            return Sample.LOOP_NONE
        kind = getattr(smp, 'loop_type', Sample.LOOP_FORWARD)
        return Sample.LOOP_PINGPONG if kind == Sample.LOOP_PINGPONG else Sample.LOOP_FORWARD

    def _sample_changed(self, sample) -> None:
        if sample.repeat_len <= 0:
            sample.loop_type = Sample.LOOP_NONE
        elif getattr(sample, 'loop_type', Sample.LOOP_NONE) == Sample.LOOP_NONE:
            sample.loop_type = Sample.LOOP_FORWARD

    # Timing --------------------------------------------------------------------------

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation.

        Both effect columns count: ``Fxx`` speed and tempo, ``Dxx`` breaks (a
        decimal row) and ``E8x`` (version 4) extra ticks. The song ends at the
        order list's first 255; 254 entries and orders naming a pattern the file
        does not store are skipped.
        """
        version = self.version
        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        layouts = {id(pat): self._track_layout(pat) for pat in patterns if pat is not None}
        fix_speed_zero = any(_loaded_event(effect, effect2, version)[0] == ('SPEED', 0)
                             for columns, _ in layouts.values() for column in columns
                             for effect, effect2 in column if effect or effect2)
        grids: dict[int, list] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            grid = grids.get(id(pat))
            if grid is None:
                layout = layouts.get(id(pat))
                if layout is None:
                    return []   # a placeholder for a pattern the file does not store: nothing to play
                grid = grids[id(pat)] = _loaded_pattern(*layout, version, fix_speed_zero)
            return _timing_commands(grid, row)

        orders = []
        for order in self._orders_for_save() if self.pattern_seq else []:
            if order == _ORDER_END:
                break
            orders.append(ORDER_SKIP if order == _ORDER_SKIP else order)
        return TimingSetup(family='it', orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=6, tempo=125, restart=0)

    def _track_layout(self, pat: Pattern) -> tuple[list[list[tuple[str, str]]], list[frozenset[int]]]:
        """Each channel's ``(effect, effect2)`` by row, and the rows where the saved track starts an event.

        An unchanged track keeps its stored events; others are saved with one event
        per run of equal cells (see :meth:`_encode_track`).
        """
        columns, starts = [], []
        stored = getattr(pat, '_ult_tracks', None) or []
        data = cast('list[list[ULTNote]]', cell_columns(pat, ULTNote()))   # ULT cells (the grid is not built)
        for ch in range(pat.n_channels):
            keys = [self._cell_key(cell) for cell in data[ch]]
            track = stored[ch] if ch < len(stored) else None
            if track is not None and track[1] == {row: key for row, key in enumerate(keys) if key != _EMPTY_CELL}:
                first_rows = track[2]
            else:
                first_rows = frozenset(row for row in range(64) if row == 0 or keys[row] != keys[row - 1])
            columns.append([(key[2], key[3]) for key in keys])
            starts.append(first_rows)
        return columns, starts

    # Loading -------------------------------------------------------------------------

    @staticmethod
    def _decode_text(raw: bytes) -> str:
        return raw.split(b'\x00', 1)[0].decode('latin-1').rstrip(' ')

    @staticmethod
    def _decode_message(raw: bytes) -> str:
        lines = [ULTSong._decode_text(raw[at:at + _LINE]) for at in range(0, len(raw), _LINE)]
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(lines)

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load an UltraTracker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = ult_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a ULT module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self.version = version = data[14] - 0x30
        self._name_raw = bytes(data[15:47])
        self.songname = self._decode_text(self._name_raw)
        pos = _HEADER_SIZE + data[47] * _LINE
        self._message_raw = bytes(data[_HEADER_SIZE:pos])
        self.message = self._decode_message(self._message_raw)

        n_samples = data[pos]
        pos += 1
        size = _sample_header_size(version)
        headers = [bytes(data[pos + idx * size:pos + (idx + 1) * size]) for idx in range(n_samples)]
        pos += n_samples * size
        self._order_raw = bytes(data[pos:pos + 256])
        n_channels, n_patterns = data[pos + 256] + 1, data[pos + 257] + 1
        pos += 258
        self._n_channels = n_channels
        self.channel_panning = [0x03 if ch & 1 == 0 else 0x0C for ch in range(32)]
        self._panning_raw = b''
        if version >= 3:
            self._panning_raw = bytes(data[pos:pos + n_channels])
            # A table cut by the end of the file reads as zeros.
            self.channel_panning[:n_channels] = list(self._panning_raw.ljust(n_channels, b'\x00'))
            pos += n_channels

        # Tracks: each channel's rows in every pattern, channel by channel.
        grids: list[dict[int, dict[int, ULTNote]]] = [{} for _ in range(n_patterns)]
        tracks: list[list] = [[None] * n_channels for _ in range(n_patterns)]
        for ch in range(n_channels):
            for p_idx in range(n_patterns):
                if pos + 5 > len(data):
                    break         # no more tracks are read
                cells, starts, end = _read_track(data, pos)
                tracks[p_idx][ch] = (bytes(data[pos:end]), cells, starts)
                if cells:
                    grids[p_idx][ch] = {row: ULTNote(smp, period, effect, effect2)
                                        for row, (period, smp, effect, effect2) in cells.items()}
                pos = end
        if any(track is None for pattern_tracks in tracks for track in pattern_tracks):
            self.load_warnings.append("The file ends inside the patterns; the missing rows are empty.")
        self.patterns = []
        for p_idx in range(n_patterns):
            pat = Pattern._from_cells(self.ROWS, n_channels, ULTNote, grids[p_idx])
            pat._ult_tracks = tracks[p_idx]
            self.patterns.append(pat)

        seq = self._normalized_order_list(list(self._order_raw))
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        self.samples = [_new_sample() for _ in range(self.MAX_SAMPLES)]
        self._n_sample_headers = n_samples
        padding = _Padding(len(data))
        for idx, header in enumerate(headers):
            smp = self.samples[idx]
            smp._ult_header = header
            smp.name = self._decode_text(header[:32])
            smp.filename = self._decode_text(header[32:44])
            loop_start, loop_end, size_start, size_end = struct.unpack_from('<4I', header, 44)
            smp.volume, flags = header[60], header[61]
            if version >= 4:
                smp.c2spd, smp.finetune = struct.unpack_from('<Hh', header, 62)
            else:
                smp.c2spd, smp.finetune = 8363, struct.unpack_from('<h', header, 62)[0]
            frames = max(0, size_end - size_start)
            wide = bool(flags & _SMP_16BIT)
            smp.is_16bit = wide
            smp.instrument_type = 1 if frames else 0
            width = 2 if wide else 1
            kept = _frames_to_load(frames, len(data) - pos, width, padding)
            cut = kept < frames
            if cut:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx + 1}", frames, kept))
            body = bytes(data[pos:pos + kept * width])
            pos += frames * width
            if len(body) < kept * width:
                cut = True
                self.load_warnings.append(f"Sample {idx + 1} is cut short by the end of the file; "
                                          "the missing part is silent.")
                body += bytes(kept * width - len(body))
            smp.waveform = _decode_pcm(body, wide)
            if wide:
                loop_start, loop_end = loop_start // 2, loop_end // 2
            loop_end = min(loop_end, kept)
            if flags & _SMP_LOOP and loop_start < loop_end:
                smp.repeat_point, smp.repeat_len = loop_start, loop_end - loop_start
                smp.loop_type = Sample.LOOP_PINGPONG if flags & _SMP_PINGPONG else Sample.LOOP_FORWARD
            else:
                smp.repeat_point, smp.repeat_len, smp.loop_type = 0, 0, Sample.LOOP_NONE
            # A cut sample's header is written anew: the stored one claims the frames that were lost.
            smp._ult_fields = None if cut else self._sample_fields(smp)
        self._trailer = bytes(data[pos:])
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    # Saving --------------------------------------------------------------------------

    @staticmethod
    def _sample_fields(smp: S3MSample) -> tuple:
        """What a sample header stores, as nodmod models it (compared with the loaded values on save)."""
        return (smp.name, smp.filename, smp.volume, smp.c2spd, getattr(smp, 'finetune', 0), smp.is_16bit,
                len(smp.waveform), smp.repeat_point, smp.repeat_len, ULTSong._loop_type(smp))

    def _orders_for_save(self) -> list[int]:
        """The 256 stored order entries: the loaded ones while the sequence is unchanged.

        An empty order list is stored as 256 end markers (the song then plays nothing).
        """
        seq = list(self.pattern_seq)
        if len(seq) > self.MAX_ORDERS:
            raise ValueError(f"A ULT order list holds at most {self.MAX_ORDERS} orders (got {len(seq)}).")
        if any(not 0 <= p < self._MAX_PATTERNS for p in seq):
            raise ValueError(f"ULT orders name patterns 0-{self._MAX_PATTERNS - 1} (254 and 255 skip an order and "
                             "end the list).")
        raw = list(self._order_raw)
        if len(raw) == 256 and self._normalized_order_list(raw) == seq:
            return raw   # unchanged: keep skip markers and the entries past the end
        return seq + [_ORDER_END] * (256 - len(seq))

    def _encode_cell(self, cell: ULTNote, where: str) -> bytes:
        note = 0
        if cell.period:
            text = self._canonical_note(cell.period)
            note = Song.PERIOD_SEQ.index(text[:2]) + 12 * int(text[2]) - _FIRST_NOTE + 1
        if not 0 <= cell.instrument_idx <= 255:
            raise ValueError(f"{where}: sample {cell.instrument_idx} (ULT: 1-255).")
        commands, params = [], []
        for text in (cell.effect, cell.effect2):
            if not text:
                commands.append(0)
                params.append(0)
                continue
            if len(text) != 3 or any(c not in _HEX for c in text):
                raise ValueError(f"{where}: effect {text!r} (ULT: a command 0-F and two hex digits, e.g. 'F06').")
            commands.append(_HEX.index(text[0]))
            params.append(int(text[1:], 16))
        return bytes([note, cell.instrument_idx, commands[1] << 4 | commands[0], params[0], params[1]])

    def _encode_track(self, pat: Pattern, p_idx: int, ch: int) -> bytes:
        stored = pat._ult_tracks[ch] if getattr(pat, '_ult_tracks', None) and ch < len(pat._ult_tracks) else None
        notes = pat._stored_cells()
        if notes is not None:     # the grid is not built: only the stored cells can hold anything
            rows = cast('dict[int, ULTNote]', notes.get(ch, {}))   # ULT cells
            current = {row: key for row, cell in rows.items() if row < 64 and (key := self._cell_key(cell)) != _EMPTY_CELL}
        else:
            column = cast('list[ULTNote]', pat.data[ch])   # ULT cells
            current = {row: key for row in range(64) if (key := self._cell_key(column[row])) != _EMPTY_CELL}
        if stored is not None and stored[1] == current:
            return stored[0]   # unchanged: the stored bytes, runs and ignored values included
        column = cast('list[ULTNote]', pat.data[ch])
        events = [self._encode_cell(column[row], f"Pattern {p_idx}, row {row}, channel {ch}") for row in range(64)]
        out = bytearray()
        row = 0
        while row < 64:
            run = 1
            while row + run < 64 and run < 255 and events[row + run] == events[row]:
                run += 1
            if run > 1:
                out += bytes([_REPEAT, run])
            out += events[row]
            row += run
        return bytes(out)

    @staticmethod
    def _cell_key(cell: ULTNote) -> tuple[str, int, str, str]:
        return cell.period or '', cell.instrument_idx, cell.effect or '', cell.effect2 or ''

    def _sample_header(self, smp: S3MSample, idx: int, address: int) -> tuple[bytes, bytes]:
        """``(header, data)`` of a sample; ``address`` is where a new one starts in the sound card's memory."""
        raw = getattr(smp, '_ult_header', None)
        size = _sample_header_size(self.version)
        has_data = len(smp.waveform) > 0
        if has_data and smp.is_16bit != (getattr(smp.waveform, 'typecode', 'b') == 'h'):
            raise ValueError(f"Sample {idx}: is_16bit does not match its waveform's sample width.")
        body = _encode_pcm(smp.waveform, smp.is_16bit) if has_data else b''   # plain PCM: the stored bytes
        if raw is not None and len(raw) == size and getattr(smp, '_ult_fields', None) == self._sample_fields(smp):
            return raw, body
        header = bytearray(raw[:size] if raw is not None else bytes(size)).ljust(size, b'\x00')
        name = _encode_latin1(smp.name, 'Sample name')
        if len(name) > 32:
            raise ValueError(f"Sample {idx} name {smp.name!r} is longer than 32 characters.")
        if raw is None or self._decode_text(raw[:32]) != smp.name:
            header[:32] = name.ljust(32, b' ')
        if raw is None or self._decode_text(raw[32:44]) != smp.filename:
            filename = _encode_latin1(smp.filename, 'Sample file name')
            if len(filename) > 12:
                raise ValueError(f"Sample {idx} file name {smp.filename!r} is longer than 12 characters.")
            header[32:44] = filename.ljust(12, b' ')
        width = 2 if smp.is_16bit else 1
        frames = len(smp.waveform)
        size_start = struct.unpack_from('<I', header, 52)[0] if raw is not None else address
        flags = header[61] & ~(_SMP_16BIT | _SMP_LOOP | _SMP_PINGPONG) & 0xFF
        loop_start = loop_end = 0
        if smp.is_16bit:
            flags |= _SMP_16BIT
        kind = self._loop_type(smp)
        if kind != Sample.LOOP_NONE:
            flags |= _SMP_LOOP | (_SMP_PINGPONG if kind == Sample.LOOP_PINGPONG else 0)
            loop_start, loop_end = smp.repeat_point * width, (smp.repeat_point + smp.repeat_len) * width
        if size_start + frames > 0xFFFFFFFF:
            size_start = 0   # past the 32-bit addresses (loading uses only the end minus the start)
        struct.pack_into('<4I', header, 44, loop_start, loop_end, size_start, size_start + frames)
        self._check_range(f"Sample {idx} volume", smp.volume, 0, 255)
        header[60], header[61] = smp.volume, flags
        finetune = getattr(smp, 'finetune', 0)
        self._check_range(f"Sample {idx} finetune", finetune, -32768, 32767)
        if self.version >= 4:
            if not 0 <= smp.c2spd <= 0xFFFF:
                raise ValueError(f"Sample {idx}: rate {smp.c2spd} Hz (ULT stores 0-65535).")
            struct.pack_into('<Hh', header, 62, smp.c2spd, finetune)
        else:
            if has_data and smp.c2spd != 8363:
                raise ValueError(f"Sample {idx}: rate {smp.c2spd} Hz; version {self.version} ULT files play every "
                                 "sample at 8363 Hz (version 4 stores rates).")
            struct.pack_into('<h', header, 62, finetune)
        return bytes(header), body

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as an UltraTracker module (unchanged parts keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        if verbose:
            print(f'Saving to {self._module_label(fname)}... ', end='', flush=True)
        if validate_samples:
            self.validate_samples()
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise TypeError(f"Invalid ULT version {self.version!r} (expected an int, 1-4).")
        if not 1 <= self.version <= 4:
            raise ValueError(f"Invalid ULT version {self.version} (1-4).")
        orders = self._orders_for_save()
        n_patterns = max(1, self._stored_pattern_count())
        if n_patterns > self.MAX_PATTERNS:
            raise ValueError(f"ULT files hold at most {self.MAX_PATTERNS} patterns ({n_patterns} stored).")
        n_channels = self.n_channels
        while len(self.patterns) < n_patterns:
            self.patterns.append(self._new_pattern())
        for p_idx in range(n_patterns):
            if self.patterns[p_idx].n_rows != 64:
                raise ValueError(f"Pattern {p_idx} has {self.patterns[p_idx].n_rows} rows; ULT patterns have 64.")

        out = bytearray(_SIGNATURE)
        out.append(0x30 + self.version)
        if self._name_raw and self._decode_text(self._name_raw) == self.songname:
            out += self._name_raw
        else:
            name = _encode_latin1(self.songname, 'Song name')
            if len(name) > 32:
                raise ValueError(f"Song name {self.songname!r} is longer than 32 characters.")
            out += name.ljust(32, b' ')
        if self._decode_message(self._message_raw) == self.message:
            message = self._message_raw
        else:
            message = bytearray()
            for line in self.message.split('\n') if self.message else []:
                encoded = _encode_latin1(line, 'Message line')
                for start in range(0, max(len(encoded), 1), _LINE):
                    message += encoded[start:start + _LINE].ljust(_LINE, b' ')
            if len(message) > 255 * _LINE:
                raise ValueError("The song message is too long for a ULT file (at most 255 lines of 32 characters).")
        out.append(len(message) // _LINE)
        out += message

        empty = self._sample_fields(_new_sample())
        used = [idx for idx, smp in enumerate(self.samples, start=1) if self._sample_fields(smp) != empty]
        n_samples = max([self._n_sample_headers] + used)
        out.append(n_samples)
        bodies = []
        address = 0
        for idx, smp in enumerate(self.samples[:n_samples], start=1):
            header, body = self._sample_header(smp, idx, address)
            out += header
            bodies.append(body)
            size_start, size_end = struct.unpack_from('<2I', header, 52)
            address = max(address, size_end)
        out += bytes(orders)
        out += bytes([n_channels - 1, n_patterns - 1])
        if self.version >= 3:
            panning = self.channel_panning[:n_channels]
            if any(not 0 <= p <= 255 for p in panning):
                raise ValueError("Channel panning values are bytes (0-15 used).")
            out += bytes(panning)
        for ch in range(n_channels):
            for p_idx in range(n_patterns):
                out += self._encode_track(self.patterns[p_idx], p_idx, ch)
        out += b''.join(bodies)
        out += self._trailer
        self._write_module(fname, out)
        if verbose:
            print('done.')
