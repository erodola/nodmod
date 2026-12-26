"""Velvet Studio and Extreme's Tracker modules (``.ams``): load, edit, save, and time them.

Two trackers wrote ``.ams`` files with different layouts: Extreme's Tracker 1.x
(``"Extreme"`` at the start) and Velvet Studio 2.x (``"AMShdr"``; format
versions 2.00, 2.01 and 2.02). ``AMSSong`` reads both; ``version`` tells them
apart (``0x202`` for Velvet Studio 2.02, the default; ``0x1xx`` for Extreme's
Tracker 1.xx). ``AMSSong`` follows ``IMFSong``'s instrument API: samples are
numbered within their instrument (``get_sample(instrument, sample)``).

- Velvet Studio instruments hold up to 16 samples; a note map (120 notes,
  ``C-0`` to ``B-9``) says which sample each note plays. An instrument has a
  volume, a panning and a vibrato envelope (up to 63 points each, with a speed,
  a sustain point, a loop and a "break loop" switch), a fade-out (0-4095) and a
  vibrato amplification (0-3). Its samples have a name (22 characters), a
  volume (0-127), a panning (1-15, 0 for the channel's), a finetune (0-15, as
  ProTracker's), the rate ``C-4`` plays them at (0 means 8363 Hz), a relative
  note (-128..127), the rate they were sampled at (informational), a forward or
  ping-pong loop, and a "play backwards" switch. Samples are 8- or 16-bit.
- A Velvet Studio "shadow" instrument plays another instrument's sample data
  with its own settings. Here each sample has its own data; on save, an
  instrument loaded as a shadow stays one while its data and its source's are
  unchanged (and saves its own data once either changes).
- Extreme's Tracker 1.x files have no instruments: notes name samples (up to
  255). They load as instrument ``n`` holding sample ``n``, playing every note,
  and save back as 1.x files. What 1.x cannot store is refused when edited:
  instrument names, more than one sample per instrument, note maps, envelopes,
  fade-outs, ping-pong loops, reversed samples, relative notes.
- Each cell has a note, an instrument, a volume (``volume``: 0-63, -1 for none;
  it plays as Velvet Studio's volume ``2 * volume``, of 127) and four effect
  columns (``effect`` to ``effect4``) in Velvet Studio's notation: four hex
  digits, a command byte (``00``-``3F``) and a parameter byte. ``00``-``0F``
  are ProTracker's commands (``0Cxx`` sets a volume of 0-127, ``0Dxx`` breaks to
  a row written as two decimal digits, ``0Fxx`` sets the speed below ``0F20``
  and the tempo from there); ``10``-``2C`` Velvet Studio's own (``1Dxx`` breaks
  to a row written in hex, ``2Cxx`` sets the global volume, 0-127; see
  ``nodmod.EFFECT_CODES['ams']``). ``set_effect(..., column='effect3')`` writes
  a column, and the effect helpers write into the next free one with
  ``if_occupied='second_column'``. A cell's second volume command (files can
  hold two) shows as a ``0Cxx`` effect.
- Notes run from ``C-0`` to ``B-9`` (Extreme's Tracker: ``C-2`` to ``B-9``), or ``'off'``.
- How a cell plays: its commands play in the order stored (the columns' order
  for a cell nodmod writes: volume first, then ``effect`` to ``effect4``). When
  several commands of a cell set the effect, a command ranked lower than the
  one before it is dropped: speed, tempo, jumps and breaks rank highest (a
  break above a jump above a speed above a tempo), pattern loops and row delays
  low. So ``0F87`` then ``0F06`` in one cell sets the speed and drops the tempo,
  and a volume slide after ``0EE2`` drops the row delay. Commands from ``2D``
  up change the parameter of the command before them. ``0EEx``: the leftmost
  of a row counts. Edits that keep or clear a cell's columns
  (``set_note``, ``clear_channel_notes``) change the speed, tempo, jump,
  break, loop or row delay it plays only through the effects they write: one
  the cell did not play is dropped where it would start playing, and one it
  played stays. Pattern loops follow Impulse Tracker's rules (a finished
  loop's next start is the row after it; a break on a row whose loop jumps back
  is not taken, a jump is), except that a loop jumping back from a row with a
  row delay continues one row after its start.
- The song has a title (30 characters), a composer (``artist``, 30; Velvet
  Studio only), a message, a starting speed (1-255) and tempo (32-255; Velvet
  Studio 2.02 stores it with a fraction, so ``initial_tempo`` can be a float
  such as ``128.7``, up to 255.996; Extreme's Tracker files have none: 6 and
  125, and ``scale_tempo`` writes a tempo command on their first row), and channel
  names (11 characters). Patterns have 1-256 rows (64 in Extreme's Tracker
  files) and names (10 characters, :attr:`AMSSong.pattern_names`).
- Packed samples (Velvet Studio's run-length and bit-plane packing, 8- and
  16-bit) are unpacked when read and saved back as stored while unchanged
  (changed ones are saved unpacked).
- Limits checked when editing: 1-32 channels, 1024 patterns, 65535 orders, 255
  instruments of up to 16 samples. Text is stored one byte per character; the
  trackers show it in code page 437, so ``save`` warns when it writes characters
  outside ASCII.

An unchanged file saves back byte for byte. A Velvet Studio file that ends
before patterns its orders name plays without them (players skip orders naming
a pattern the file does not store); they load as empty patterns, played once
written into. While they stay empty, saving leaves them out of the file, or,
when a stored pattern comes after them, stores them empty and writes the
orders naming them as patterns past those stored, so they stay unplayed.
"""

from __future__ import annotations

import numbers
import dataclasses

import array
import copy
import functools
import operator
import struct
import sys
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, TypeVar, cast

from . import _envelope, _samplefile, _wav
from ._song_util import _is_index
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from ._instrument_bank import _InstrumentBankMixin, _NestedSamplesMixin
from .instrument_memory import InstrumentMemoryMixin
from .playback import RULES, TimingSetup, is_blank
from .song import _check_cell_index, Song, _Padding, _PlaceholderPatterns, _index
from .types import FileSource, Note, Pattern, Sample, normalize_loop_type
from .views import CellView
from ._ams_codec import (
    _ROTATE_LEFT as _ROTATE_LEFT, _BIT_SPREAD as _BIT_SPREAD, _DELTA_STEP as _DELTA_STEP, _LOW_BYTES as _LOW_BYTES,
    _unrun as _unrun, _unpack as _unpack,
)

# Imported here before the loader and writer moved into their mixin modules; still importable from here.
from ._pcm_codec import le_pcm_bytes  # noqa: F401
from .song import _frames_to_load, _user_stacklevel  # noqa: F401
from .types import FileTarget  # noqa: F401

__all__ = ['AMSEnvelope', 'AMSInstrument', 'AMSNote', 'AMSSample', 'AMSSong']

_V1_MAGIC = b'Extreme'
_V2_MAGIC = b'AMShdr\x1a'
_DEFAULT_VERSION = 0x202
_HEX = '0123456789ABCDEF'
_MAP_NOTES = 120
_EMPTY_CELL = ('', 0, -1, '', '', '', '')
_EFFECTS = ('effect', 'effect2', 'effect3', 'effect4')
_ENV_KINDS = ('volume', 'panning', 'vibrato')
_ENV_TOP = {'volume': 127, 'panning': 255, 'vibrato': 255}
_V1_SAMPLE_HEADER = 17
_V2_SAMPLE_HEADER = 20
_DESCRIPTION_WIDTH = {1: 76, 2: 74}
_VOLUME_COMMAND = -1           # a compressed volume command in a cell's command list


class _Token:
    """Names the file a song loaded; copies of a song (or of its parts) keep naming the same file."""

    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _same_curves(curves: object, stored: list[int], n_points: int) -> bool:
    """Whether a ``curves`` argument (None: all lines) names the curves of an envelope of ``n_points`` points."""
    expected = (list(stored) + [0] * n_points)[:n_points]
    if curves is None:
        return expected == [0] * n_points
    return (isinstance(curves, (list, tuple)) and all(_envelope._is_int(c) for c in curves)
            and list(curves) == expected)


def _version_text(version: int) -> str:
    return f"{version >> 8}.{version & 0xFF:02d}"


# Reading ---------------------------------------------------------------------------------------

class _Reader:
    """A cursor over the file; reading past its end raises IndexError (a damaged file). ``padding``: the zeros
    the load may add for samples the end of the file cuts short."""

    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos
        self.padding = _Padding(len(data))

    def left(self) -> int:
        return len(self.data) - self.pos

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise IndexError(f"the file ends at byte {len(self.data)}, inside a field at byte {self.pos}")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return struct.unpack('<H', self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack('<I', self.take(4))[0]

    def pascal(self) -> bytes:
        """A string stored as a length byte and that many bytes (the length byte included)."""
        n = self.u8()
        return bytes([n]) + self.take(n)


def _message_lines(message: str, width: int) -> list[str]:
    """A song message as the file's fixed-width lines: long lines wrapped, trailing spaces and empty lines dropped."""
    lines: list[str] = []
    for line in message.replace('\r\n', '\n').split('\n'):
        line = line.rstrip(' ')
        lines.extend(line[i:i + width].rstrip(' ') for i in range(0, max(len(line), 1), width))
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _decode_text(raw: bytes) -> str:
    return raw.decode('latin-1').rstrip(' \x00')


def _v1_header_problem(data: bytes, size: int) -> str | None:
    if len(data) < 18:
        return "the file is too short for an Extreme's Tracker header"
    if data[8] != 1:
        return f"format version {data[8]}.{data[7]:02d} (Extreme's Tracker files are 1.x)"
    n_samples, n_patterns, n_orders, extra = data[10], *struct.unpack_from('<HH', data, 11), \
        struct.unpack_from('<H', data, 16)[0]
    need = 18 + extra + 3 + n_samples * (1 + _V1_SAMPLE_HEADER) + n_orders * 2 + n_patterns * 4
    if size < need:
        return f"the file ends after {size} bytes; its header needs at least {need}"
    return None


def _v2_header_problem(data: bytes, size: int) -> str | None:
    if len(data) < 8:
        return "the file is too short for a Velvet Studio header"
    at = 8 + data[7]
    if len(data) < at + 7:
        return "the file is too short for a Velvet Studio header"
    low, high = data[at], data[at + 1]
    if high != 2 or low > 2:
        return f"format version {high}.{low:02d} (Velvet Studio files are 2.00 to 2.02)"
    n_instruments = data[at + 2]
    n_patterns, n_orders = struct.unpack_from('<HH', data, at + 3)
    need = at + 7 + 36 + 11 + n_instruments * 2 + n_orders * 2 + n_patterns * 4
    if size < need:
        return f"the file ends after {size} bytes; its header needs at least {need}"
    return None


def ams_header_problem(data: bytes, size: int | None = None) -> str | None:
    """Why ``data`` is not an AMS module (Extreme's Tracker 1.x or Velvet Studio 2.x), or None if its header is valid.

    ``data`` may be only the start of a module of ``size`` bytes (default: all of it), holding its first
    263 bytes.
    """
    size = len(data) if size is None else size
    if data[:7] == _V1_MAGIC:
        return _v1_header_problem(data, size)
    if data[:7] == _V2_MAGIC:
        return _v2_header_problem(data, size)
    return "no 'Extreme' or 'AMShdr' signature"


# Packed samples (unpacked by _ams_codec._unpack) -----------------------------------------------

class _Stored(NamedTuple):
    """A sample's data as the file stores it."""

    data: bytes        # as stored (packed: the 9-byte header and the packed bytes)
    frames: int        # frames it decodes to
    wide: bool
    packed: bool
    length: int        # the sample header's length field
    pack_bits: int     # the sample header's pack method
    whole: bool = True  # False: the file ends inside the data, or the length claims more than was read


def _decode_stored(stored: _Stored) -> list[array.array]:
    width = 2 if stored.wide else 1
    if stored.packed:
        raw = _unpack(stored.data[9:], stored.frames * width, stored.data[8]) if len(stored.data) > 9 \
            else bytes(stored.frames * width)
    else:
        raw = stored.data[:stored.frames * width]
        raw += bytes(stored.frames * width - len(raw))
    out = array.array('h' if stored.wide else 'b')
    out.frombytes(raw)
    if stored.wide and sys.byteorder == 'big':
        out.byteswap()
    return [out]


# How a cell plays ------------------------------------------------------------------------------------
# A cell's commands are applied in stored order to one effect slot. Each becomes one of the kinds
# below; a kind ranked lower (_WEIGHTS) than the one already in the slot is dropped. Commands 2D-3F
# keep the slot's kind and replace its parameter. A volume slide joins a vibrato or a tone portamento
# with volume slide of parameter 0 (and a reverse switch joins a sample offset).

_WEIGHTS = {kind: rank for rank, kind in enumerate((
    'none', 'key_off', 'tremolo', 'vibrato', 'extended', 'panning_slide', 'panning', 'porta_up', 'porta_down',
    'volume_slide', 'vibrato_volume', 'reverse_offset', 'offset', 'retrigger', 'arpeggio', 'tone_porta',
    'tone_porta_volume', 'channel_volume', 'global_volume_slide', 'global_volume', 'tempo', 'speed', 'jump',
    'break'))}
_PT_KINDS = ('arpeggio', 'porta_up', 'porta_down', 'tone_porta', 'vibrato', 'tone_porta_volume', 'vibrato_volume',
             'tremolo', 'panning', 'offset', 'volume_slide', 'jump', 'none', 'break', 'extended', 'speed')
_EXT_KINDS = ('extended', 'porta_up', 'porta_down', 'retrigger', 'none', 'tone_porta_volume', 'vibrato_volume',
              'none', 'panning_slide', 'none', 'volume_slide', 'none', 'channel_volume', 'break', 'extended',
              'none', 'key_off', 'porta_up', 'porta_down', 'none', 'none', 'none', 'none', 'none', 'none', 'none',
              'global_volume_slide', 'none', 'global_volume')


def _extended_kind(param: int) -> tuple[str, int]:
    """What a ``0Exy`` command plays as."""
    sub = param >> 4
    if param == 0x80 or sub == 0:
        return 'none', param
    if sub in (1, 2):
        return ('porta_up' if sub == 1 else 'porta_down'), param | 0xF0
    if sub == 3:
        return 'extended', (param & 0x0F) | 0x10
    if sub == 4:
        return 'extended', (param & 0x03) | 0x30
    if sub == 5:
        return 'extended', (param ^ 0x58) | 0x20
    if sub == 6:
        return 'extended', (param & 0x0F) | 0xB0
    if sub == 7:
        return 'extended', (param & 0x03) | 0x40
    if sub == 9:
        return 'retrigger', param & 0x0F
    if sub in (0xA, 0xB):
        return ('volume_slide' if param & 0x0F else 'none'), param
    if param in (0xC0, 0xD0):
        return 'none', param
    return 'extended', param


def _command_kind(code: int, param: int, kind: str) -> tuple[str, int]:
    """The kind and parameter command ``code`` plays as (``kind``: the slot's kind so far)."""
    if code < 0x10:
        if code == 0x0F:
            return ('speed' if param < 0x20 else 'tempo'), param
        if code == 0x0E:
            return _extended_kind(param)
        if code == 0x0D:
            return 'break', (param >> 4) * 10 + (param & 0x0F)
        if code == 0 and param == 0:
            return 'none', 0
        return _PT_KINDS[code], param
    if code <= 0x2C:
        found = _EXT_KINDS[code - 0x10]
        if code == 0x10:
            return ('extended', param | 0x9E) if param <= 1 else ('none', param)
        if code == 0x1E:
            sub = param >> 4
            if sub in (1, 2):
                return ('porta_up' if sub == 1 else 'porta_down'), param | 0xF0
            return ('volume_slide' if sub in (0xA, 0xB) else 'none'), param
        return found, param
    return kind, param


def _slot_step(kind: str, param: int, code: int, value: int) -> tuple[str, int, bool]:
    """The effect slot ``(kind, param)`` after command ``(code, value)``, and whether the command set it (a
    command ranked lower than the slot's is dropped)."""
    new, new_param = _command_kind(code, value, kind)
    old, old_param = kind, param
    if new == 'volume_slide' and old in ('vibrato', 'tone_porta_volume') and old_param == 0:
        new, old = ('vibrato_volume' if old == 'vibrato' else 'tone_porta_volume'), 'none'
    elif old == 'volume_slide' and new in ('vibrato', 'tone_porta_volume') and new_param == 0:
        new, new_param, old = ('vibrato_volume' if new == 'vibrato' else 'tone_porta_volume'), old_param, 'none'
    elif new == 'offset' and old == 'extended' and old_param == 0x9F:
        new, old = 'reverse_offset', 'none'
    elif new == 'extended' and new_param == 0x9F and old == 'offset':
        new, new_param, old = 'reverse_offset', old_param, 'none'
    if _WEIGHTS[old] > _WEIGHTS[new]:
        return kind, param, False             # the command ranked lower is dropped
    return new, new_param, True


def _played_effect(commands) -> tuple[str, int]:
    """The kind and parameter a cell's ``(code, param)`` commands leave in its effect slot."""
    kind, param = 'none', 0
    for code, value in commands:
        if code < 0:
            continue                          # a volume: the volume column
        kind, param, _ = _slot_step(kind, param, code, value)
    return kind, param


def _timing_command(kind: str, param: int) -> tuple[str, int] | None:
    """The playback simulation's ``(letter, param)`` for what a cell plays, or None if it is not a timing command."""
    if kind == 'speed':
        return 'A', param
    if kind == 'tempo':
        return 'T', param
    if kind == 'jump':
        return 'B', param
    if kind == 'break':
        return 'C', param
    if kind == 'extended' and param >> 4 in (0x6, 0xB, 0xE):
        return 'S', param                     # fine row delay, pattern loop, row delay
    return None


def _tempo_command(param: int) -> tuple[str, int]:
    """A tempo command sets 32-255; a lower one (only reachable through commands 2D-3F) slides the tempo."""
    return ('set', param) if param >= 0x20 else ('slide', param)


# Cells ---------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=120)
def _note_name(index: int) -> str:
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _effect_text(code: int, param: int) -> str:
    return f"{code:02X}{param:02X}"


_MODIFIERS = frozenset(f"{code:02X}" for code in range(0x2D, 0x40))   # 2D-3F: change the slot's parameter


def _text_command(text: str) -> tuple[int, int]:
    """A cell effect's ``(code, param)``; ``(0, 0)`` (no effect) for ``''`` or text that is not an AMS effect."""
    if len(text) == 4 and all(c in _HEX for c in text.upper()) and int(text[:2], 16) <= 0x3F:
        return int(text[:2], 16), int(text[2:], 16)
    return 0, 0


@functools.lru_cache(maxsize=4096)
def _slot_columns(texts: tuple[str, ...]) -> tuple[tuple[str, int] | None, tuple[int, ...]]:
    """The timing command a cell's effect columns play (see :func:`_timing_command`), and the columns setting
    its effect slot: the command holding it, then the ``2D``-``3F`` commands after it."""
    kind, param = 'none', 0
    columns: tuple[int, ...] = ()
    for idx, text in enumerate(texts):
        if not text:
            continue                              # no command: it never takes the slot from one
        code, value = _text_command(text)
        kind, param, took = _slot_step(kind, param, code, value)
        if took:
            columns = columns + (idx,) if code >= 0x2D else (idx,)
    return _timing_command(kind, param), columns


def _keep_timing(currents: list[str], given: list, texts: list[str]) -> list[str]:
    """``texts``, a cell's new effect columns (``given``: those an edit writes, non-empty; the others kept or
    cleared from ``currents``), changed so that the cell plays the timing command it played unless a command
    written changes it. One it did not play is dropped (with the ``2D``-``3F`` after it) when it would start
    playing; one it played that a cleared column made it play keeps that column."""
    old, old_columns = _slot_columns(tuple(currents))
    for _ in range(8):
        new, columns = _slot_columns(tuple(texts))
        if new == old or any(given[idx] for idx in columns):
            break                                 # the same, or what the call writes plays
        if new is not None and (not old_columns or not columns or columns[0] != old_columns[0]):
            for idx in columns:                   # a command that did not play would start: none written
                texts[idx] = ''
            continue
        if any(given[idx] for idx in old_columns):
            break                                 # what it played was overwritten
        cleared = [idx for idx in old_columns if texts[idx] != currents[idx]]
        if not cleared:
            break
        for idx in cleared:                       # what it played stops for a cleared column: that one stays
            texts[idx] = currents[idx]
    return texts


def _parse_body(body: bytes, has_note: bool) -> tuple[int, int, list[tuple[int, int]]]:
    """``(note, instrument, commands)`` of a cell's stored bytes (after its flags byte)."""
    pos = 0
    more = True
    note = instrument = 0
    if has_note:
        note, instrument = body[0], body[1]
        more = bool(note & 0x80)
        note &= 0x7F
        pos = 2
    commands = []
    while more:
        byte = body[pos]
        more = bool(byte & 0x80)
        if byte & 0x40:
            commands.append((_VOLUME_COMMAND, byte & 0x3F))
            pos += 1
        else:
            commands.append((byte & 0x3F, body[pos + 1]))
            pos += 2
    return note, instrument, commands


class AMSNote(Note):
    """An AMS cell: a note, an instrument, a volume (0-63, -1 for none) and four effect columns."""

    __slots__ = ('volume', 'effect2', 'effect3', 'effect4')
    _FIELDS = ('instrument_idx', 'period', 'volume', 'effect', 'effect2', 'effect3', 'effect4')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', effect2: str = '',
                 volume: int = -1, effect3: str = '', effect4: str = ''):
        # Set directly rather than through Note.__init__: patterns create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.volume = volume
        self.effect = effect
        self.effect2 = effect2
        self.effect3 = effect3
        self.effect4 = effect4

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.effect2, self.volume, self.effect3,
                          self.effect4)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        volume=self.volume if self.volume >= 0 else None, effect2=self.effect2,
                        effect3=self.effect3, effect4=self.effect4)

    def __repr__(self):
        period = self.period or '---'
        inst = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        volume = f"{self.volume:02X}" if self.volume >= 0 else '--'
        effects = ' '.join(getattr(self, column) or '----' for column in _EFFECTS)
        return f"{period} {inst} {volume} {effects}"

    def is_empty(self) -> bool:
        """Return True if the cell holds no note, instrument, volume or effect."""
        return not (self.instrument_idx or self.period or self.volume >= 0 or self.effect or self.effect2
                    or self.effect3 or self.effect4)


def _cell_key(note: AMSNote) -> tuple:
    return (note.period, note.instrument_idx, note.volume, note.effect, note.effect2, note.effect3, note.effect4)


class _StoredPattern(NamedTuple):
    """Original pattern bytes and the cells whose encoding the visible notes cannot reproduce."""

    token: object
    data: bytes            # the rows as stored
    n_rows: int
    n_channels: int
    keys: dict             # {channel: {row: cell key}} for these cells
    cells: dict            # {(channel, row): (cell key, note byte, instrument, commands, chunks)}
    commands: dict         # {(channel, row): stored commands} for timing
    header: int            # Velvet Studio: the pattern's channels / commands byte
    name: bytes            # Velvet Studio: the stored name (with its length byte)
    most: int = 0          # maximum commands per cell, including cells with a regular encoding


# Samples and instruments ---------------------------------------------------------------------------

class AMSSample(Sample):
    """A sample of an AMS instrument.

    ``volume`` is 0-127; ``panning`` 1-15 (0: the channel's); ``finetune`` 0-15
    (ProTracker's: 8-15 are -8..-1); ``rate`` the rate ``C-4`` plays it at (0:
    8363 Hz); ``relative_note`` shifts it by semitones; ``sampled_rate`` is the
    rate it was recorded at (Velvet Studio shows it; it does not change playback);
    ``reverse`` plays the loop backwards. The loop is in frames.
    """

    def __init__(self):
        super().__init__()
        self.finetune = 0
        self.volume = 127
        self.panning = 0
        self.rate = 8363
        self.sampled_rate = 8363
        self.relative_note = 0
        self.loop_type = Sample.LOOP_NONE
        self.is_16bit = False
        self.reverse = False

    def _header_fields(self) -> tuple:
        """What the sample header stores (the data and its length aside)."""
        looped = self.loop_type != Sample.LOOP_NONE and self.repeat_len > 0
        return (self.name, self.volume, self.panning, self.finetune, self.rate, self.sampled_rate,
                self.relative_note, self.is_16bit, self.reverse,
                self.loop_type if looped else Sample.LOOP_NONE,
                self.repeat_point if looped else 0, self.repeat_len if looped else 0)


class AMSEnvelope:
    """An instrument envelope: ``(tick, value)`` points, the first usually at tick 0.

    Points are at most 511 ticks apart; values are 0-127 (volume) or 0-255
    (panning, 128 = centre; vibrato depth). ``curves`` holds each point's curve
    to the next one (0 line, 1 and 2 sine curves). ``sustain_point``,
    ``loop_start`` and ``loop_end`` are point indices, used when ``sustain`` /
    ``loop`` are set; ``break_loop`` leaves the loop when the note is released.
    ``speed`` is stored but Velvet Studio does not use it.
    """

    def __init__(self) -> None:
        self.nodes: list[tuple[int, int]] = []
        self.curves: list[int] = []
        self.enabled = False
        self.sustain = False
        self.sustain_point = 0
        self.loop = False
        self.loop_start = 0
        self.loop_end = 0
        self.break_loop = False
        self.speed = 0

    def __repr__(self) -> str:
        return f"AMSEnvelope({len(self.nodes)} nodes{', on' if self.enabled else ''})"

    def _fields(self) -> tuple:
        curves = tuple(self.curves) + (0,) * (len(self.nodes) - len(self.curves))
        return (tuple(self.nodes), curves[:len(self.nodes)], self.enabled, self.sustain, self.sustain_point,
                self.loop, self.loop_start, self.loop_end, self.break_loop, self.speed)

    def __eq__(self, other) -> bool:
        return isinstance(other, AMSEnvelope) and self._fields() == other._fields()

    # Unhashable: defining __eq__ without __hash__ sets __hash__ to None.


class AMSInstrument:
    """An AMS instrument: a name (30 characters), up to 16 samples, a note map and three envelopes.

    ``sample_map[i]`` is the 0-based sample note ``i`` (0 = ``C-0``) plays; a
    value past the instrument's samples plays nothing here. ``fadeout`` is
    0-4095, ``vibrato_amplify`` 0-3 (the vibrato envelope's depth, times 1, 2, 4 or 8).
    """

    def __init__(self) -> None:
        self.name = ''
        self.samples: list[AMSSample] = []
        self.sample_map = [0] * _MAP_NOTES
        self.volume_envelope = AMSEnvelope()
        self.panning_envelope = AMSEnvelope()
        self.vibrato_envelope = AMSEnvelope()
        self.fadeout = 0
        self.vibrato_amplify = 0

    def __repr__(self) -> str:
        return f"AMSInstrument({self.name!r}, {len(self.samples)} samples)"

    @property
    def n_samples(self) -> int:
        """Number of samples in this instrument."""
        return len(self.samples)

    def _record_fields(self) -> tuple:
        """What the instrument record stores (its samples aside)."""
        return (self.name, len(self.samples), tuple(self.sample_map), self.volume_envelope._fields(),
                self.panning_envelope._fields(), self.vibrato_envelope._fields(), self.fadeout,
                self.vibrato_amplify)

    def _is_plain(self) -> bool:
        """Whether the instrument has nothing an Extreme's Tracker 1.x file cannot store."""
        blank = AMSEnvelope()._fields()
        return (not self.name and len(self.samples) <= 1 and not any(self.sample_map) and not self.fadeout
                and not self.vibrato_amplify
                and all(getattr(self, f"{kind}_envelope")._fields() == blank for kind in _ENV_KINDS))


def _scaled_slide(text: str, factor: float) -> str | None:
    """A volume slide command scaled, or None if ``text`` is not one.

    ``05xy``, ``06xy``, ``0Axy`` and ``1Axy`` slide up by x or down by y; ``0EAx`` /
    ``0EBx`` and ``1EAx`` / ``1EBx`` (finer) by x, once. ``15xx`` and ``16xx`` (tone
    portamento or vibrato with a fine slide down) slide by ``(xx + 1) // 2``, at most 8.
    """
    code, arg = text[:2], int(text[2:], 16)
    if code in ('05', '06', '0A', '1A'):
        new = _scaling.scale_slide_arg(arg, factor, False)
    elif code in ('0E', '1E') and arg >> 4 in (0xA, 0xB):
        new = _scaling.scale_slide_arg(arg, factor, False, True)
    elif code in ('15', '16'):
        step = min(16, arg + 1) // 2
        scaled = _scaling.scale_rate(step, factor, 8)
        new = arg if scaled == step else 2 * scaled - 1
    else:
        return None
    return f"{code}{new:02X}"


class _AMSVolumes(_scaling._Volumes):
    """``scale_volume`` for AMS, in Velvet Studio's volume scale (0-127): the cells' volume
    (stored halved), ``0Cxx`` effects in any column and the volume slides (see ``_scaled_slide``);
    samples by (instrument, sample)."""

    MAX = 127
    DEFAULT_MAX = 127

    def key(self, instrument, period):
        if instrument < 1 or instrument > len(self.song.instruments):
            return None
        inst = self.song.instruments[instrument - 1]
        if len(inst.samples) == 1 and not any(inst.sample_map):
            return (instrument, 1)
        local = self.song._mapped_sample(inst, period)
        return None if local is None else (instrument, local + 1)

    def sample_of(self, key):
        return self.song.get_sample(*key)

    def explicit(self, note):
        out = [('volume', note.volume * 2)] if note.volume >= 0 else []
        for column in _EFFECTS:
            text = getattr(note, column)
            if text[:2] == '0C':
                out.append((column, min(int(text[2:], 16), 127)))
        return out

    def write(self, note, where, value):
        if where == 'volume':
            note.volume = min(63, (value + 1) // 2)
        else:
            setattr(note, where, f"0C{min(value, 127):02X}")

    def slides(self, note, factor):
        out = []
        for column in _EFFECTS:
            text = getattr(note, column)
            new_text = _scaled_slide(text, factor) if text else None
            if new_text is None:
                continue
            if new_text != text:
                out.append(lambda note=note, column=column, new_text=new_text: setattr(note, column, new_text))
            else:
                out.append(lambda: None)
        return out

    def free_place(self, note):
        if note.volume < 0:
            return 'volume'
        return next((column for column in _EFFECTS if not getattr(note, column)), None)


# The song -------------------------------------------------------------------------------------

_AMSSongT = TypeVar('_AMSSongT', bound='AMSSong')   # copy() returns the song's own class


if TYPE_CHECKING:
    class _AMSSongBase(_NestedSamplesMixin, _InstrumentBankMixin, InstrumentMemoryMixin[AMSNote], _PlaceholderPatterns):
        """What the mixins of :class:`AMSSong` see of it when type checked: its other bases, and the types of
        the attributes ``__init__`` declares."""
        initial_tempo: int | float
        pattern_names: list[str]
        instruments: list[AMSInstrument]
        load_warnings: list[str]
        _loaded_version: int | None
        _stored: dict
else:
    _AMSSongBase = object


from ._ams_load import _AMSLoaderMixin  # noqa: E402  (the mixins import the names above)
from ._ams_save import _AMSWriterMixin  # noqa: E402  (the mixins import the names above)


class AMSSong(_AMSLoaderMixin, _AMSWriterMixin, _NestedSamplesMixin, _InstrumentBankMixin, InstrumentMemoryMixin[AMSNote], _PlaceholderPatterns):
    """A Velvet Studio (2.x) or Extreme's Tracker (1.x) module (``.ams``). See the module docstring."""

    _NOTE_CLASS = AMSNote                  # (_InstrumentBankMixin)
    _SAMPLE_FILE_VOLUME_MAX = 127
    _INSTRUMENT_CLASS = AMSInstrument
    _SAVE_MESSAGE, _SAVE_MESSAGE_AFTER_BUILD = 'Saving', True   # (Song.save)
    _CHANNEL_DEFAULTS = ('',)               # names

    ROWS = 64
    MIN_ROWS = 1
    MAX_ROWS = 256
    MAX_CHANNELS = 32
    MAX_INSTRUMENTS = 255
    MAX_SAMPLES_PER_INSTRUMENT = 16
    MAX_PATTERNS = 1024
    MAX_ORDERS = 65535
    MAX_ENVELOPE_POINTS = 63
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SPEED = 31
    _MIN_TEMPO_COMMAND = 32
    _NOTE_SPECIALS = ('off',)
    _EFFECT_LETTERS = _HEX
    _EFFECT_EXAMPLE = '0F06'
    _CELL_INSTRUMENT_MAX = 255
    GLOBAL_EFFECTS = frozenset({'0B', '0D', '0F', '0E6', '0EE', '1D', '2A', '2C'})   # see Song.GLOBAL_EFFECTS
    _EFFECT_COLUMNS = _EFFECTS
    _VOLUMES = _AMSVolumes
    _SAMPLE_TUNING_FIELDS = ('rate', 'finetune', 'relative_note')

    def __init__(self) -> None:
        """Create an empty 4-channel Velvet Studio 2.02 module with one 64-row pattern."""
        super().__init__()
        self.songname = ''
        self.message = ''
        self.version = _DEFAULT_VERSION
        self.initial_speed = 6
        self.initial_tempo: int | float = 125    # Velvet Studio 2.02: may be fractional
        self.linear_slides = False
        self.channel_names = [''] * 32
        self.pattern_names: list[str] = []
        self.instruments: list[AMSInstrument] = []
        self.load_warnings: list[str] = []
        self._n_channels = 4
        self._token = _Token()
        self._loaded_version: int | None = None   # None: nothing loaded, nothing kept as stored
        self._stored: dict = {}              # the loaded file's parts, to save unchanged ones as they were
        self._non_ascii = False
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving AMS songs."""
        return 'ams'

    def _tracker_text(self) -> str:
        if self._v1:
            return f"Extreme's Tracker {_version_text(self.version)}"
        return f"Velvet Studio {_version_text(self.version)}"

    def copy(self: _AMSSongT) -> _AMSSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    def __setstate__(self, state: dict) -> None:
        # Songs pickled by nodmod 1.2.x listed the patterns standing for those the file lacks in
        # ``_placeholders``; the ones still blank with 64 rows are flagged placeholders (_PlaceholderPatterns).
        for pat in state.pop('_placeholders', None) or ():
            if pat.n_rows == 64 and is_blank(pat):
                pat._unstored = True
        self.__dict__.update(state)

    @property
    def _v1(self) -> bool:
        """Whether the song is an Extreme's Tracker 1.x file (no instruments, 64-row patterns)."""
        return self.version >> 8 == 1

    @property
    def _NOTE_OCTAVES(self) -> tuple[int, int]:
        return (2, 9) if self._v1 else (0, 9)

    def _refuse_v1(self, what: str) -> None:
        if self._v1:
            raise ValueError(f"Extreme's Tracker 1.x files cannot store {what} (set version to 0x202 to save a "
                             "Velvet Studio file).")

    # Song settings --------------------------------------------------------------------

    @property
    def default_speed(self) -> int:
        """Ticks per row at the start of the song (stored as ``initial_speed``)."""
        return self.initial_speed

    @default_speed.setter
    def default_speed(self, value: int) -> None:
        self.initial_speed = value

    @property
    def default_tempo(self) -> int | float:
        """Tempo (BPM) at the start of the song (stored as ``initial_tempo``; Velvet Studio 2.02: may be fractional)."""
        return self.initial_tempo

    @default_tempo.setter
    def default_tempo(self, value: int | float) -> None:
        self.initial_tempo = value

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with (Extreme's Tracker files: 6 only)."""
        speed = self._check_range("speed", speed, 1, 255)
        if self._v1 and speed != 6:
            self._refuse_v1("a starting speed (they start at speed 6)")
        self.initial_speed = speed

    def set_default_tempo(self, bpm: int | float) -> None:
        """Set the tempo (32-255 BPM) the song starts with.

        Velvet Studio 2.02 stores it in 1/256 BPM steps, so it can have a fraction
        (``128.7``; saved as the nearest step, at most ``65535 / 256``, 255.996);
        2.00 and 2.01 store whole BPM, and Extreme's Tracker files start at 125.
        """
        self._check_tempo(bpm)
        if self._v1 and bpm != 125:
            self._refuse_v1("a starting tempo (they start at 125 BPM)")
        self.initial_tempo = self._tempo_steps(bpm)

    @staticmethod
    def _tempo_steps(bpm: int | float) -> int | float:
        """A tempo as Velvet Studio 2.02 stores it, in 1/256 BPM steps (an int when whole)."""
        steps = round(bpm * 256)
        return steps // 256 if steps % 256 == 0 else steps / 256

    def _check_tempo(self, bpm) -> None:
        """Raise ValueError unless the song's version can store ``bpm`` as its starting tempo."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float, numbers.Real)) or not 32 <= float(bpm) < 256:
            raise ValueError(f"Invalid tempo {bpm!r} (expected 32-255).")
        if self.version >= 0x202:
            if round(float(bpm) * 256) > 0xFFFF:
                raise ValueError(f"Invalid tempo {bpm!r} (expected 32 to 255.996, in 1/256 BPM steps).")
        elif float(bpm) != int(float(bpm)) and not self._v1:
            raise ValueError(f"Velvet Studio {_version_text(self.version)} files store whole tempos (2.02 has "
                             f"fractions); got {bpm}.")

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """The starting tempo for ``scale_tempo``.

        Velvet Studio 2.02 keeps the scaled tempo's fraction (in 1/256 BPM steps);
        2.00 and 2.01 round it to the nearest BPM. Extreme's Tracker files store no
        starting tempo (they start at 125): when row 0 of the first pattern played
        sets none, ``0Fxx`` for ``125 * factor`` is written there, on a channel
        whose effect columns are all free: left of the cells that slide the tempo
        there, if any (a tempo set on a later channel of the row stops the slide).
        """
        if not self._v1:
            tempo = self.initial_tempo
            new = self._tempo_steps(tempo * factor) if self.version >= 0x202 else _scaling.scaled(tempo, factor)
            try:
                self._check_tempo(new)
            except ValueError:
                top = '255.996' if self.version >= 0x202 else '255'
                errors.append(f"the starting tempo {tempo} would become {new} (expected 32-{top})")
                return None
            return lambda: setattr(self, 'initial_tempo', new)
        new = _scaling.scaled(125, factor)
        missing = self._missing_patterns       # skipped by playback (a Velvet Studio file saved as 1.x keeps them)
        first = next((p for p in self.pattern_seq if 0 <= p < len(self.patterns) and p not in missing), None)
        if new == 125 or first is None:
            return None
        pat = self.patterns[first]
        played = [(ch, _played_effect(cmds)) for ch, at, cmds in self._played_cells(pat) if at == 0]
        if any(kind == 'tempo' and param >= 0x20 for _, (kind, param) in played):
            return None             # the first row sets the tempo: scaled with the other commands
        if not self._MIN_TEMPO_COMMAND <= new <= 255:
            errors.append(f"the starting tempo 125 would become {new} (expected {self._MIN_TEMPO_COMMAND}-255)")
            return None
        # A tempo slide (a tempo below 0x20, through 2D-3F) slides from the starting tempo, which must be set
        # on a channel before it: one set after it on the row stops the slide.
        sliding = min((ch for ch, (kind, _) in played if kind == 'tempo'), default=pat.n_channels)
        free = next((cell for cell in (pat.data[ch][0] for ch in range(sliding))
                     if not any(getattr(cell, column) for column in _EFFECTS)), None)
        if free is None:
            if sliding < pat.n_channels:
                errors.append(f"row 0 of pattern {first} (the first played) slides the tempo on channel {sliding}: "
                              "free a channel left of it for the starting tempo (Extreme's Tracker files store "
                              "none, and a tempo set after the slide on the row would stop it)")
            else:
                errors.append(f"row 0 of pattern {first} (the first played) has effects on every channel: free one "
                              "for the starting tempo (Extreme's Tracker files store none)")
            return None

        def write() -> None:
            free.effect = _effect_text(0x0F, new)
        return write

    def set_linear_slides(self, on: bool) -> None:
        """Choose linear (True) or Amiga (False) frequency slides (Velvet Studio only)."""
        if on:
            self._refuse_v1("linear slides")
        self.linear_slides = bool(on)

    @staticmethod
    def _check_text(text: str, limit: int, what: str) -> str:
        """``text`` without trailing spaces, refused if longer than its field."""
        if not isinstance(text, str):
            raise TypeError(f"{what} must be a string (got {text!r}).")
        text = text.rstrip(' ')
        if len(text) > limit:
            raise ValueError(f"{what} {text!r} is longer than {limit} characters.")
        return text

    def set_songname(self, song_name: str):
        """Set the song's title (at most 30 characters)."""
        self.songname = self._check_text(song_name, 30, 'Song name')

    def set_artist(self, artist_name: str):
        """Set the composer's name (at most 30 characters; Velvet Studio files only)."""
        artist_name = self._check_text(artist_name, 30, 'Composer name')
        if artist_name:
            self._refuse_v1("a composer name")
        self.artist = artist_name

    def set_message(self, message: str) -> None:
        """Set the song message (lines separated by ``'\\n'``).

        The file stores lines of 74 characters (76 in Extreme's Tracker files)
        without line ends: longer lines are wrapped, and trailing spaces and
        empty lines at the end are dropped.
        """
        if not isinstance(message, str):
            raise TypeError(f"The message must be a string (got {message!r}).")
        if self._v1 and any(ord(c) >= 0x80 for c in message):
            raise ValueError("Extreme's Tracker 1.x messages hold ASCII characters only (bytes from 0x80 stand "
                             "for runs of spaces).")
        self.message = '\n'.join(_message_lines(message, _DESCRIPTION_WIDTH[1 if self._v1 else 2]))

    # Channels -------------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Number of channels (1-32)."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def _channel_settings_lists(self) -> tuple[list[Any], ...]:
        """The per-channel settings (names), 32 entries."""
        return (self.channel_names,)

    @staticmethod
    def _sample_view_finetune(sample: Any) -> int:
        return sample.finetune

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, volumes and channel effects in every pattern (global effects stay, with the
        ``2D``-``3F`` commands that change their parameter: those after them in the cell while they hold its
        effect slot, across empty columns and dropped channel effects). A cell whose effect slot a channel
        effect holds plays none of its global effects, so they go too: kept alone, they would start playing
        (``('0E62', '0110')``: the portamento drops the loop, and the cell becomes empty). A channel effect
        that ``2D``-``3F`` commands make a speed, tempo, jump, break, loop or row delay stays with them
        (``('0E31', '3FEE')`` plays a row delay)."""
        self._check_channel(channel)
        for pat in self.patterns:
            new_column: list[Note] = []
            for note in pat.data[channel]:
                kept: list[str] = []
                texts = [getattr(note, column) for column in _EFFECTS]
                kind, param, slot_kept = 'none', 0, False     # the cell's effect slot so far, and if it stays
                holder = 0                                    # the column of the command holding the slot
                for idx, text in enumerate(texts):
                    code, value = _text_command(text)
                    modifier = code >= 0x2D
                    keep = slot_kept if modifier else bool(self._preserved_effect(text))
                    kind, param, took = _slot_step(kind, param, code, value)
                    if took and not modifier:
                        slot_kept, holder = keep, idx
                    kept.append(text if keep else '')
                if not slot_kept:
                    # None of the cell's global effects played: they go. What it played stays if it is a timing
                    # command: its command and the 2D-3F after it (all of which change its parameter).
                    timing = _timing_command(kind, param) is not None
                    kept = [text if timing and (idx == holder or (idx > holder and text[:2].upper() in _MODIFIERS))
                            else '' for idx, text in enumerate(texts)]
                new_column.append(AMSNote(0, '', kept[0], kept[1], -1, kept[2], kept[3]))
            pat.data[channel] = new_column
        self._on_mutation()

    def set_channel_name(self, channel: int, name: str) -> None:
        """Name a channel (at most 11 characters)."""
        self._check_channel(channel)
        self.channel_names[channel] = self._check_text(name, 11, 'Channel name')

    # Patterns and cells ---------------------------------------------------------------

    def _new_pattern(self, n_rows: int = ROWS) -> Pattern:
        return Pattern._from_cells(n_rows, self.n_channels, AMSNote, {})

    def _check_rows(self, n_rows: int) -> None:
        if self._v1:
            if not _is_index(n_rows) or n_rows != 64:
                raise ValueError(f"Invalid AMS pattern row count {n_rows!r} (Extreme's Tracker patterns have 64 "
                                 "rows).")
            return
        if not _is_index(n_rows) or not self.MIN_ROWS <= n_rows <= self.MAX_ROWS:
            raise ValueError(f"Invalid AMS pattern row count {n_rows!r} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")

    def _check_copied_pattern(self, pat, src_pattern_idx: int) -> None:
        super()._check_copied_pattern(pat, src_pattern_idx)   # a copy of a placeholder is a pattern of the song's own
        if not self._v1:
            return
        if pat.n_rows != 64:
            raise ValueError(f"Source pattern {src_pattern_idx} has {pat.n_rows} rows; Extreme's Tracker patterns "
                             "have 64.")
        low = self._NOTE_OCTAVES[0] * 12
        for column in pat.data:
            for note in column:
                if note.period not in ('', 'off') and Song._note_number(note.period) < low:
                    raise ValueError(f"Source pattern {src_pattern_idx} has the note {note.period}; Extreme's "
                                     "Tracker notes run from C-2 to B-9.")

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new empty pattern (1-256 rows; 64 in Extreme's Tracker files) to the song and the order list;
        return its index."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        self.pattern_seq.append(len(self.patterns) - 1)
        self._sequence_changed()
        self._on_mutation()
        return len(self.patterns) - 1

    @property
    def _missing_patterns(self) -> frozenset[int]:
        """The placeholders still blank: the patterns standing for those the file lacks (not played; see
        _PlaceholderPatterns). They are the 64-row ones the loader adds."""
        return frozenset(idx for idx, pat in enumerate(self.patterns) if self._is_placeholder(pat) and is_blank(pat))

    def remove_all_patterns(self, sequence_only: bool) -> None:
        """Clear the order list; with ``sequence_only=False`` remove the patterns (and their names) too."""
        super().remove_all_patterns(sequence_only)
        if not sequence_only:
            self.pattern_names = []

    def _check_pattern_idx(self, pattern_idx: int) -> int:
        """``pattern_idx`` as an ``int``: TypeError for a bool or a non-int, IndexError past the patterns."""
        pattern_idx = _index('pattern index', pattern_idx)
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Invalid pattern index {pattern_idx} ({self._patterns_text('expected')}).")
        return pattern_idx

    def get_pattern_name(self, pattern_idx: int) -> str:
        """A pattern's name ('' if it has none)."""
        pattern_idx = self._check_pattern_idx(pattern_idx)
        return self.pattern_names[pattern_idx] if pattern_idx < len(self.pattern_names) else ''

    def set_pattern_name(self, pattern_idx: int, name: str) -> None:
        """Name a pattern (at most 10 characters).

        A pattern standing for one a Velvet Studio file lacks (empty and not
        played) cannot be named: the file stores a name with its pattern, and
        orders naming a stored pattern play it. Written into, it is a pattern of
        the song's own, played, and can be named.
        """
        pattern_idx = self._check_pattern_idx(pattern_idx)
        name = self._check_text(name, 10, 'Pattern name')
        if name and pattern_idx in self._missing_patterns:
            raise ValueError(f"Pattern {pattern_idx} stands for one the file lacks (not played): its name would be "
                             "stored with it, and the pattern played. Write into it first.")
        self.pattern_names.extend([''] * (pattern_idx + 1 - len(self.pattern_names)))
        self.pattern_names[pattern_idx] = name

    def _cell(self, sequence_idx: int, channel: int, row: int) -> AMSNote:
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels - 1}).")
        return pat.data[channel][row]

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> AMSNote:
        """Return the stored cell at a sequence position, row and channel (instrument as stored, 0 = none)."""
        return self._cell(sequence_idx, channel, row)

    def _canonical_effect(self, effect: str) -> str:
        """Return an effect as cells store it (``'0f06'`` -> ``'0F06'``; ``'0000'`` is no effect)."""
        if not isinstance(effect, str):
            raise TypeError(f"An effect must be a string such as {self._EFFECT_EXAMPLE!r} (got {effect!r}).")
        text = effect.strip().upper()
        if text == '':
            return ''
        if len(text) != 4 or any(c not in _HEX for c in text) or int(text[:2], 16) > 0x3F:
            raise ValueError(f"Invalid AMS effect {effect!r}: expected four hex digits, a command byte (00-3F) and "
                             f"a parameter byte, e.g. {self._EFFECT_EXAMPLE!r}, or '' for none.")
        return '' if text == '0000' else text

    def _global_effect_kind(self, effect) -> str:
        effect = self._effect_text(effect).strip().upper()
        if len(effect) != 4:
            return ''
        if effect[:3] in ('0E6', '0EE'):
            return effect[:3]
        if effect[:2] == '0F':
            return '0F:speed' if int(effect[2:], 16) < 0x20 else '0F:tempo'
        if effect[:2] in ('0D', '1D'):
            return 'break'
        return effect[:2] if effect[:2] in self.GLOBAL_EFFECTS else ''

    def set_effect(self, sequence_idx: int, channel: int, row: int, effect: str = "", *, column: str = 'effect'):
        """Write one of the cell's four effect columns (``column``: ``'effect'``, the default, to
        ``'effect4'``); ``''`` clears it. Does not touch anything else."""
        self._check_effect_column(column)
        effect = self._canonical_effect(effect)
        setattr(self._cell(sequence_idx, channel, row), column, effect)
        self._on_mutation()

    def set_effect2(self, sequence_idx: int, channel: int, row: int, effect: str = '') -> None:
        """Write the cell's second effect column (``''`` clears it); see :meth:`set_effect`."""
        self.set_effect(sequence_idx, channel, row, effect, column='effect2')

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, effect2: str | None = None, volume: int | None = None, *,
                 effect3: str | None = None, effect4: str | None = None) -> None:
        """Write a note into a pattern slot.

        ``period`` is a note from ``C-0`` to ``B-9`` (Extreme's Tracker: ``C-2``
        to ``B-9``), ``'off'`` or ``''``; ``instrument_idx`` an instrument 1-255
        (0: none); ``volume`` 0-63 (-1: none). Without an effect or the volume the
        cell keeps its current one; an effect of ``''`` clears it unless it is a
        global effect (speed, tempo, jump, break, pattern loop or delay, global
        volume), which is kept, or a ``2D``-``3F`` command changing the parameter
        of a global effect the cell keeps (one before it that holds the cell's
        effect slot, as in :meth:`clear_channel_notes`), which is kept with it:
        ``('0F60', '2D80')`` plays 128 BPM, and stays.

        The speed, tempo, jump, break, loop or row delay the cell plays changes
        only through the effects the call writes. One the cell did not play (a
        command ranked higher dropped it), in a column the call keeps or clears,
        is dropped with the ``2D``-``3F`` commands after it when the call would
        make it start playing: ``effect2=''`` on ``('0E62', '0110')`` leaves the
        cell empty, since the loop would play. One the cell played stays:
        ``('0E31', '3FEE')`` plays a row delay, and ``''`` keeps both.
        """
        period = self._canonical_note(period)
        instrument_idx = self._check_cell_instrument(instrument_idx)
        given = [None if text is None else self._canonical_effect(text) for text in (effect, effect2, effect3, effect4)]
        if volume is not None:
            volume = self._check_range("volume", volume, -1, 63)
        cur = self._cell(sequence_idx, channel, row)
        currents = [getattr(cur, column) for column in _EFFECTS]
        if not any(text == '' and current[:2].upper() in _MODIFIERS for text, current in zip(given, currents)):
            texts = [current if text is None else (self._preserved_effect(current) if text == '' else text)
                     for text, current in zip(given, currents)]
        else:
            # A cleared 2D-3F stays if it changes a global effect the cell keeps: one holding the effect slot.
            texts = []
            kind, param, slot_kept = 'none', 0, False   # the new cell's effect slot so far, and if a kept global holds it
            for text, current in zip(given, currents):
                if text is None:
                    new, kept_global = current, bool(self._preserved_effect(current))
                elif text == '':
                    modifier = current[:2].upper() in _MODIFIERS
                    new = (current if slot_kept else '') if modifier else self._preserved_effect(current)
                    kept_global = bool(new)
                else:
                    new, kept_global = text, False
                code, value = _text_command(new)
                kind, param, took = _slot_step(kind, param, code, value)
                if took and code < 0x2D:
                    slot_kept = kept_global
                texts.append(new)
        if any([current for text, current in zip(given, currents) if not text]):
            texts = _keep_timing(currents, given, texts)      # a column kept or cleared may change what plays
        self._get_sequence_pattern(sequence_idx).data[channel][row] = AMSNote(
            instrument_idx, period, texts[0], texts[1], cur.volume if volume is None else volume, texts[2], texts[3])
        self._on_mutation()

    def set_note_rc(self, sequence_idx: int, row: int, channel: int, instrument_idx: int, period: str,
                    effect: str | None = None, effect2: str | None = None, volume: int | None = None, *,
                    effect3: str | None = None, effect4: str | None = None) -> None:
        """Write an AMS note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, effect2, volume,
                      effect3=effect3, effect4=effect4)

    @staticmethod
    def _played_text_effect(note_or_effect) -> tuple[str, int]:
        """The kind and parameter a cell's effect columns (in order), or one effect, play as (see the module
        docstring: a command ranked lower than the one before it is dropped). Text that is not an AMS effect
        plays as nothing."""
        commands = []
        for text in AMSSong._cell_effects(note_or_effect):
            if not text:
                commands.append((0, 0))
            elif len(text) == 4 and all(c in _HEX for c in text) and int(text[:2], 16) <= 0x3F:
                commands.append((int(text[:2], 16), int(text[2:], 16)))
        return _played_effect(commands)

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """The tempo a cell (any column) or an effect sets (``0F20``-``0FFF``), or None.

        Of a cell's commands, the one that plays counts: in ``('0F80', '0F03')`` the
        speed drops the tempo, and of two tempos the later one wins.
        """
        kind, param = AMSSong._played_text_effect(note_or_effect)
        return param if kind == 'tempo' and param >= 0x20 else None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a cell (any column) or an effect sets (``0F01``-``0F1F``), or None (see :meth:`get_bpm`)."""
        kind, param = AMSSong._played_text_effect(note_or_effect)
        return param if kind == 'speed' and param else None

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-127 (Velvet Studio's scale): ``0Cxx``.

        With ``if_occupied='volume_column'`` an even volume goes into the cell's
        volume (``volume // 2``) when the effect column is taken.
        """
        volume = self._check_range("volume", volume, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)

    def _write_in_volume_column(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                                new: str, occupant: str) -> None:
        note = self.get_note_raw(sequence_idx, row, channel)
        where = f"Sequence position {sequence_idx}, channel {channel}, row {row}"
        if name != 'volume' or value % 2:
            raise ValueError(f"{where} already holds {occupant}, and the AMS volume column holds even volumes "
                             f"(0-126) only; not writing {new}.")
        if note.volume >= 0:
            raise ValueError(f"{where} already holds {occupant} and a volume; not writing {new}.")
        note.volume = value // 2
        self._on_mutation()

    @_effect_helper
    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace'):
        """Set the cell's volume: ``command`` ``'volume'`` with 0-63 (it plays as Velvet Studio's ``2 * value``),
        or None to remove it. With ``if_occupied='raise'``, a cell holding another volume raises ``ValueError``;
        the other choices replace it."""
        cell = self.get_note_raw(sequence_idx, row, channel)
        if command is None:
            cell.volume = -1
        elif command == 'volume':
            value = self._check_range("volume", value, 0, 63)
            if if_occupied == 'raise' and cell.volume >= 0 and cell.volume != value:
                raise ValueError(f"Sequence position {sequence_idx}, channel {channel}, row {row} already holds the "
                                 f"volume {cell.volume}; not writing {value}.")
            cell.volume = value
        else:
            raise NotImplementedError(f"The AMS volume column holds a volume only (not {command!r}).")
        self._on_mutation()

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """Break to row ``row_target`` (0-255) of the next order: ``0Dxx`` (two decimal digits) up to row 63,
        ``1Dxx`` (Velvet Studio's long break, in hex) from row 64."""
        row_target = self._check_range("pattern break row", row_target, 0, 255)
        if row_target < 64:
            return self._write_named_effect(sequence_idx, channel, row, 'pattern_break', row_target, if_occupied)
        self._refuse_v1("breaks to rows past 63")
        return self._write_named_effect(sequence_idx, channel, row, 'long_pattern_break', row_target, if_occupied)

    @_effect_helper
    def set_global_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                          *, if_occupied: str = 'replace'):
        """Set the global volume, 0-127 (``2Cxx``)."""
        volume = self._check_range("global volume", volume, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume', volume, if_occupied)

    @_effect_helper
    def set_channel_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                           *, if_occupied: str = 'replace'):
        """Set the channel volume, 0-127 (``1Cxx``)."""
        volume = self._check_range("channel volume", volume, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'channel_volume', volume, if_occupied)

    # Instruments ----------------------------------------------------------------------

    def get_instrument(self, instrument_idx: int) -> AMSInstrument:
        """Return the instrument at a 1-based index."""
        return super().get_instrument(instrument_idx)

    def list_instruments(self) -> list[AMSInstrument]:
        """Return the instruments in order."""
        return self.instruments

    def new_instrument(self, name: str = '') -> int:
        """Append an empty instrument (no samples) and return its 1-based index."""
        name = self._check_text(name, 30, 'Instrument name')
        if name:
            self._refuse_v1("instrument names (name the sample instead)")
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"AMS files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = AMSInstrument()
        inst.name = name
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def remove_unused_instruments(self) -> dict[int, int]:
        """Remove the instruments no note names and renumber the rest; return ``{old: new}``."""
        used = self._note_numbers_used(len(self.instruments))
        self.instruments, mapping = self._compact_note_slots(self.instruments, used)
        self._renumber_notes(mapping)
        self._on_mutation()
        return mapping

    def remove_unused_samples(self) -> dict[tuple[int, int], int]:
        """Remove each instrument's samples its note map does not name; return ``{(instrument, old): new}``.

        The note map is renumbered to match.
        """
        mapping: dict[tuple[int, int], int] = {}
        for inst_idx, inst in enumerate(self.instruments, start=1):
            named = set(inst.sample_map)
            kept = [local for local in range(len(inst.samples)) if local in named]
            renumber = {old: new for new, old in enumerate(kept)}
            inst.samples = [inst.samples[local] for local in kept]
            inst.sample_map = [renumber.get(value, value if value >= len(renumber) else 0) for value in inst.sample_map]
            mapping.update({(inst_idx, old + 1): new + 1 for old, new in renumber.items()})
        self._on_mutation()
        return mapping

    @staticmethod
    def _copied(src: 'AMSSong', item):
        """A deep copy of ``src``'s instrument or sample (it keeps naming the stored data it came from)."""
        return copy.deepcopy(item)

    def copy_instrument_from(self, src: 'AMSSong', instrument_idx: int) -> int:
        """Append a copy of another AMS song's instrument (samples included); return its number here."""
        self._check_same_format(src, 'copy_instrument_from')
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"AMS files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = self._copied(src, src.get_instrument(instrument_idx))
        if self._v1 and not inst._is_plain():
            raise ValueError(f"Instrument {instrument_idx} has settings Extreme's Tracker 1.x files cannot store "
                             "(a name, several samples, a note map, envelopes or a fade-out).")
        for smp in inst.samples:
            self._check_v1_sample(smp, f"Instrument {instrument_idx}'s sample")
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def copy_instruments_from(self, src: 'AMSSong', instrument_indices: list[int]) -> dict[int, int]:
        """Append copies of several of another AMS song's instruments; return ``{source number: new number}``.

        Nothing is copied unless every one can be.
        """
        with self._all_or_nothing():
            return {idx: self.copy_instrument_from(src, idx) for idx in instrument_indices}

    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Set an instrument's name (at most 30 characters; Extreme's Tracker files have none)."""
        name = self._check_text(name, 30, 'Instrument name')
        inst = self.get_instrument(instrument_idx)
        if name:
            self._refuse_v1("instrument names (name the sample instead)")
        inst.name = name
        self._on_mutation()

    def set_instrument_fadeout(self, instrument_idx: int, fadeout: int) -> None:
        """Set how fast a released note fades out, 0-4095 (0: no fade)."""
        fadeout = self._check_range("fadeout", fadeout, 0, 0xFFF)
        inst = self.get_instrument(instrument_idx)
        if fadeout:
            self._refuse_v1("fade-outs")
        inst.fadeout = fadeout
        self._on_mutation()

    def set_instrument_vibrato_amplify(self, instrument_idx: int, amplify: int) -> None:
        """Scale the vibrato envelope's depth by 1, 2, 4 or 8 (``amplify`` 0-3)."""
        amplify = self._check_range("vibrato amplification", amplify, 0, 3)
        inst = self.get_instrument(instrument_idx)
        if amplify:
            self._refuse_v1("vibrato envelopes")
        inst.vibrato_amplify = amplify
        self._on_mutation()

    def _map_index(self, note: str | int) -> int:
        """The note map entry of a note (``'C-0'`` is 0) or of a 0-based map index (0-119)."""
        if not isinstance(note, str) and _is_index(note):   # a numpy int or 0-d array too, as its int
            note = operator.index(note)
            if not 0 <= note < _MAP_NOTES:
                raise ValueError(f"Invalid note map index {note} (expected 0-{_MAP_NOTES - 1}).")
            return note
        text = Song._canonical_note(self, note) if isinstance(note, str) else note
        if text in ('', 'off'):
            raise ValueError(f"Invalid note {note!r} for the note map (expected C-0 to B-9).")
        return Song._note_number(text)

    def set_sample_for_note(self, instrument_idx: int, note: str | int, sample_idx: int) -> None:
        """Make ``note`` (``'C-5'``, or a map index 0-119 from ``C-0``) play sample ``sample_idx`` of the instrument."""
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        index = self._map_index(note)
        if local:
            self._refuse_v1("note maps (each sample plays every note)")
        inst.sample_map[index] = local
        self._on_mutation()

    def set_sample_map_range(self, instrument_idx: int, sample_idx: int, note_low: str | int,
                             note_high: str | int) -> None:
        """Make the notes ``note_low``-``note_high`` (inclusive) play sample ``sample_idx`` of the instrument."""
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        low, high = self._map_index(note_low), self._map_index(note_high)
        if low > high:
            raise ValueError(f"Invalid note range {note_low}-{note_high} (low above high).")
        if local:
            self._refuse_v1("note maps (each sample plays every note)")
        inst.sample_map[low:high + 1] = [local] * (high - low + 1)
        self._on_mutation()

    def set_sample_map_all(self, instrument_idx: int, sample_idx: int) -> None:
        """Make every note play sample ``sample_idx`` of the instrument."""
        self.set_sample_map_range(instrument_idx, sample_idx, 0, _MAP_NOTES - 1)

    def _mapped_sample(self, inst: AMSInstrument, period: str) -> int | None:
        """The 0-based sample of ``inst`` a note plays, or None (no note, or a map entry past its samples)."""
        if not period or period == 'off':
            return None
        try:
            index = Song._note_number(period)
        except ValueError:
            return None
        local = inst.sample_map[index] if 0 <= index < _MAP_NOTES else None
        return local if local is not None and local < len(inst.samples) else None

    # Envelopes ------------------------------------------------------------------------

    def _set_envelope(self, instrument_idx: int, kind: str, points, sustain, loop, enabled: bool,
                      break_loop: bool, curves) -> None:
        inst = self.get_instrument(instrument_idx)
        self._refuse_v1("envelopes")
        points = list(points)
        old = getattr(inst, f"{kind}_envelope")
        if (_envelope.same_points(points, old.nodes) and bool(enabled) == old.enabled
                and bool(break_loop) == old.break_loop and _same_curves(curves, old.curves, len(old.nodes))
                and _envelope.same_mark(sustain, old.sustain, old.sustain_point)
                and _envelope.same_mark(loop, old.loop, (old.loop_start, old.loop_end))):
            return  # the values it has: keep the envelope as it is
        nodes = _envelope.validate_nodes(points, fmt='AMS', kind=kind, values=(0, _ENV_TOP[kind]),
                                         max_points=self.MAX_ENVELOPE_POINTS, min_enabled=2, enabled=enabled,
                                         first_tick=(0, 511), max_step=511, equal_ticks=True)
        _envelope.refuse_marks_without_points(nodes, sustain, loop)
        if curves is None:
            curves = [0] * len(nodes)
        curves = list(curves)
        if len(curves) != len(nodes):
            raise ValueError(f"Give one curve per point ({len(nodes)}), not {len(curves)}.")
        for curve in curves:
            curve = self._check_range("envelope curve", curve, 0, 2)
        env = AMSEnvelope()
        env.nodes, env.curves, env.enabled = nodes, curves, bool(enabled)
        if sustain is not None:
            env.sustain, env.sustain_point = True, _envelope.point_index(sustain, len(nodes), "sustain")
        if loop is not None:
            first, last = _envelope.point_range(loop, len(nodes), "loop")
            env.loop, env.loop_start, env.loop_end = True, first, last
        env.break_loop = bool(break_loop)
        old = getattr(inst, f"{kind}_envelope")
        env.speed = old.speed
        setattr(inst, f"{kind}_envelope", env)
        self._on_mutation()

    def set_volume_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                            loop: tuple[int, int] | None = None, enabled: bool = True, break_loop: bool = False,
                            curves: list[int] | None = None) -> None:
        """Shape each note's volume over time: up to 63 ``(tick, volume)`` points, volume 0-127.

        Given the values the envelope already has (none or more points), it is kept as loaded, with
        what the file stores beyond them, even values these checks refuse; other values are checked
        and stored clean.

        :param sustain: Index of the point held while the note is held, or None.
        :param loop: ``(first, last)`` point indices looped while the note plays, or None.
        :param break_loop: Leave the loop when the note is released.
        :param curves: Each point's curve to the next: 0 line (default), 1 or 2 sine curves.
        """
        self._set_envelope(instrument_idx, 'volume', points, sustain, loop, enabled, break_loop, curves)

    def set_panning_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                             loop: tuple[int, int] | None = None, enabled: bool = True, break_loop: bool = False,
                             curves: list[int] | None = None) -> None:
        """Move each note's panning over time: ``(tick, panning)`` points, 0 (left) to 255 (right), 128 = centre."""
        self._set_envelope(instrument_idx, 'panning', points, sustain, loop, enabled, break_loop, curves)

    def set_vibrato_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                             loop: tuple[int, int] | None = None, enabled: bool = True, break_loop: bool = False,
                             curves: list[int] | None = None) -> None:
        """Bend each note's pitch over time: ``(tick, value)`` points, 0-255 (128: none), scaled by the
        instrument's ``vibrato_amplify``."""
        self._set_envelope(instrument_idx, 'vibrato', points, sustain, loop, enabled, break_loop, curves)

    def clear_envelope(self, instrument_idx: int, kind: str) -> None:
        """Remove an instrument's ``'volume'``, ``'panning'`` or ``'vibrato'`` envelope."""
        _envelope.check_kind(kind, _ENV_KINDS)
        setattr(self.get_instrument(instrument_idx), f"{kind}_envelope", AMSEnvelope())
        self._on_mutation()

    # Samples --------------------------------------------------------------------------

    def list_samples(self) -> list[AMSSample]:
        """Return every instrument's samples as one flat list, in :meth:`iter_samples` order (a new list:
        changing it changes no instrument)."""
        return self._all_samples()

    def get_sample(self, instrument_idx: int, sample_idx: int) -> AMSSample:
        """Return sample ``sample_idx`` (1-based) of an instrument."""
        inst = self.get_instrument(instrument_idx)
        return inst.samples[self._local_sample(inst, sample_idx)]

    def add_sample(self, instrument_idx: int, sample: AMSSample) -> int:
        """Append a sample object to an instrument and return its number within it."""
        if not isinstance(sample, AMSSample):
            raise TypeError(f"Expected an AMSSample, got {type(sample).__name__}.")
        inst = self.get_instrument(instrument_idx)
        self._check_room(inst)
        self._check_v1_sample(sample, "The sample")
        inst.samples.append(sample)
        self._on_mutation()
        return len(inst.samples)

    def _check_room(self, inst: AMSInstrument) -> None:
        if self._v1 and inst.samples:
            raise ValueError("Extreme's Tracker 1.x instruments hold one sample (each note names a sample); "
                             "add a new instrument instead.")
        if len(inst.samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An AMS instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")

    def remove_sample(self, instrument_idx: int, sample_idx: int) -> None:
        """Remove a sample from its instrument; the note map plays the first sample where it played this one."""
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        inst.samples.pop(local)
        inst.sample_map = [0 if v == local else v - 1 if v > local else v for v in inst.sample_map]
        self._on_mutation()

    def duplicate_sample(self, instrument_idx: int, sample_idx: int) -> int:
        """Append a copy of a sample to the same instrument and return the copy's number."""
        return self.add_sample(instrument_idx, self._copied(self, self.get_sample(instrument_idx, sample_idx)))

    def copy_sample_from(self, src: 'AMSSong', src_instrument_idx: int, src_sample_idx: int,
                         instrument_idx: int) -> int:
        """Append a copy of another AMS song's sample to an instrument here; return its number there."""
        self._check_same_format(src, 'copy_sample_from')
        smp = self._copied(src, src.get_sample(src_instrument_idx, src_sample_idx))
        self._check_v1_sample(smp, f"Instrument {src_instrument_idx} sample {src_sample_idx}")
        return self.add_sample(instrument_idx, smp)

    def copy_samples_from(self, src: 'AMSSong', src_instrument_idx: int, src_sample_indices: list[int],
                          instrument_idx: int) -> list[int]:
        """Append copies of several of another AMS song's samples to an instrument here; return their numbers.

        Nothing is copied unless every one can be.
        """
        with self._all_or_nothing():
            return [self.copy_sample_from(src, src_instrument_idx, idx, instrument_idx) for idx in src_sample_indices]

    def _check_v1_sample(self, smp: AMSSample, what: str) -> None:
        if not self._v1:
            return
        if smp.relative_note or smp.reverse or (smp.loop_type == Sample.LOOP_PINGPONG and smp.repeat_len > 0):
            raise ValueError(f"{what} has settings Extreme's Tracker 1.x files cannot store (a relative note, a "
                             "ping-pong loop or reversed playback).")

    @_samplefile.loads_sample_files(lambda result, args: (args['instrument_idx'], result))
    def load_sample(self, instrument_idx: int, fname: FileSource, name: str | None = None) -> int:
        """Load a WAV or 8SVX file (told apart by their header bytes) as a new sample of an instrument and
        return its number within it. An 8SVX file's name, volume and loop are kept.

        Stereo audio is mixed to mono, and 24- or 32-bit audio is reduced to 16
        bits. The rate is the file's (at most 65535 Hz), so ``C-4`` plays it at its
        pitch. The name defaults to the file's name (22 characters are kept).
        """
        if name is not None:
            name = self._check_text(name, 22, 'Sample name')
        inst = self.get_instrument(instrument_idx)
        self._check_room(inst)
        audio = _wav.to_mono(_wav.read_wav(fname))
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        if audio.rate > 0xFFFF:
            audio = _wav.resample(audio, 0xFFFF)
        smp = AMSSample()
        smp.waveform = _wav.to_array(audio)
        smp.is_16bit = audio.width == 2
        smp.rate = smp.sampled_rate = audio.rate
        smp.name = _wav.source_name(fname)[:22].rstrip(' ') if name is None else name
        return self.add_sample(instrument_idx, smp)

    def load_sample_from_raw(self, instrument_idx: int, raw, sample_width: int, rate: int = 8363,
                             name: str = '') -> int:
        """Add raw signed little-endian PCM (or floats in [-1.0, 1.0]) as a new sample of an instrument.

        :param sample_width: 1 (8-bit) or 2 (16-bit).
        :param rate: The rate ``C-4`` plays it at (1-65535).
        :param name: The sample's name (at most 22 characters).
        :return: The sample's number within the instrument.
        """
        sample_width = _index('sample_width', sample_width)   # TypeError for a bool or a non-int
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (AMS: 1 or 2).")
        rate = self._check_range("sample rate", rate, 1, 0xFFFF)
        name = self._check_text(name, 22, 'Sample name')
        self._check_room(self.get_instrument(instrument_idx))
        smp = AMSSample()
        smp.name = name
        self._set_pcm(smp, raw, sample_width)
        smp.rate = smp.sampled_rate = rate
        return self.add_sample(instrument_idx, smp)

    def replace_sample(self, instrument_idx: int, sample_idx: int, source, *, keep_loop: bool = True,
                       keep_tuning: bool = False) -> None:
        """Replace a sample's audio from a WAV or 8SVX file path or an ``AMSSample``, keeping its slot and settings.

        :param keep_tuning: Keep ``rate``, ``finetune`` and ``relative_note``; ``False`` (default) takes the new
            audio's.
        """
        target = self.get_sample(instrument_idx, sample_idx)

        def load(path: str) -> AMSSample:
            scratch = AMSSong()
            inst = scratch.new_instrument()
            return scratch.get_sample(inst, scratch.load_sample(inst, path))

        if self._v1 and isinstance(source, AMSSample):
            # What replace_sample takes from the new sample: its tuning unless keep_tuning, its loop unless keep_loop
            # (its reverse switch never).
            if not keep_tuning and source.relative_note or not keep_loop and (
                    source.loop_type == Sample.LOOP_PINGPONG and source.repeat_len > 0):
                self._check_v1_sample(source, "The new sample")
        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)

    def _sample_frame_limit(self, is_16bit: bool) -> int | None:
        return 0xFFFFFFFF

    def set_sample_name(self, instrument_idx: int, sample_idx: int, name: str) -> None:
        """Set a sample's name (at most 22 characters)."""
        name = self._check_text(name, 22, 'Sample name')
        self.get_sample(instrument_idx, sample_idx).name = name
        self._on_mutation()

    def set_sample_volume(self, instrument_idx: int, sample_idx: int, volume: int) -> None:
        """Set a sample's volume, 0-127."""
        volume = self._check_range("volume", volume, 0, 127)
        self.get_sample(instrument_idx, sample_idx).volume = volume
        self._on_mutation()

    def set_sample_panning(self, instrument_idx: int, sample_idx: int, panning: int | None) -> None:
        """Give a sample a panning, 1 (left) to 15 (right; 8 is the centre), or None (0) for the channel's."""
        if panning is None:
            panning = 0
        panning = self._check_range("panning", panning, 0, 15)
        self.get_sample(instrument_idx, sample_idx).panning = panning
        self._on_mutation()

    def set_sample_finetune(self, instrument_idx: int, sample_idx: int, finetune: int) -> None:
        """Set a sample's finetune, -8..7 (eighths of a semitone; stored as ProTracker's 0-15)."""
        finetune = self._check_range("finetune", finetune, -8, 7)
        self.get_sample(instrument_idx, sample_idx).finetune = finetune & 0x0F
        self._on_mutation()

    def set_sample_relative_note(self, instrument_idx: int, sample_idx: int, semitones: int) -> None:
        """Transpose a sample by ``semitones`` (-128..127; Velvet Studio only)."""
        semitones = self._check_range("relative note", semitones, -128, 127)
        smp = self.get_sample(instrument_idx, sample_idx)
        if semitones:
            self._refuse_v1("relative notes")
        smp.relative_note = semitones
        self._on_mutation()

    def set_sample_rate(self, instrument_idx: int, sample_idx: int, rate: int) -> None:
        """Set the rate (Hz, 1-65535) at which ``C-4`` plays a sample."""
        rate = self._check_range("sample rate", rate, 1, 0xFFFF)
        self.get_sample(instrument_idx, sample_idx).rate = rate
        self._on_mutation()

    def get_sample_rate(self, instrument_idx: int, sample_idx: int) -> int:
        """Return the rate (Hz) at which ``C-4`` plays a sample (finetune and relative note aside)."""
        return self.get_sample(instrument_idx, sample_idx).rate or 8363

    def get_sample_duration(self, instrument_idx: int, sample_idx: int, period: str | None = 'C-4') -> float:
        """Return how long a sample plays, in seconds, at the note ``period`` (loops not counted).

        ``C-4`` plays it at its rate, moved by its relative note and finetune (eighths of a semitone).
        """
        smp = self.get_sample(instrument_idx, sample_idx)
        finetune = (smp.finetune & 0x0F) - 16 if smp.finetune & 0x08 else smp.finetune & 0x0F
        rate = (smp.rate or 8363) * 2 ** ((smp.relative_note + finetune / 8) / 12)
        return self._sample_seconds(smp, f"Instrument {instrument_idx} sample {sample_idx}", rate, period, 'C-4')

    def set_sample_loop(self, instrument_idx: int, sample_idx: int, start: int, length: int,
                        loop_type: int | str = 'forward') -> None:
        """Set a sample's loop: ``start`` and ``length`` in frames; ``loop_type`` 'forward', 'pingpong' or 'none'.

        ``length`` 0 (or ``loop_type='none'``) turns the loop off. Extreme's Tracker files loop forward only.
        """
        self._check_loop_ints(start, length)
        kind = normalize_loop_type(loop_type)
        smp = self.get_sample(instrument_idx, sample_idx)
        if kind == Sample.LOOP_PINGPONG and length > 0:
            self._refuse_v1("ping-pong loops")
        if kind == Sample.LOOP_NONE or length <= 0:
            kind = Sample.LOOP_NONE
            smp.repeat_point = smp.repeat_len = 0
        else:
            smp.repeat_point, smp.repeat_len = max(0, start), max(0, length)
        smp.loop_type = kind
        self._on_mutation()

    def set_sample_reverse(self, instrument_idx: int, sample_idx: int, reverse: bool) -> None:
        """Play a sample's loop backwards (Velvet Studio only)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if reverse:
            self._refuse_v1("reversed samples")
        smp.reverse = bool(reverse)
        self._on_mutation()

    def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                         resolved: bool = True) -> list[int]:
        """Return the samples the song's notes play, numbered across instruments as :meth:`iter_samples` does.

        A note plays the sample its instrument's note map names; an instrument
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

    # Timing ---------------------------------------------------------------------------

    _TIMING_RULES = dataclasses.replace(RULES['it'], loop_skips_delayed_row=True)

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation.

        Each cell plays the effect its commands leave (see the module docstring):
        ``0Fxx`` speed or tempo, ``0Bxx`` jumps, ``0Dxx`` (decimal) and ``1Dxx``
        (hex) breaks, ``0E6x`` loops and ``0EEx`` row delays (the leftmost of a
        row counts). Pattern loops play with Impulse Tracker's rules, except that
        a loop jumping back from a row with a row delay continues one row after
        its start. Orders naming a pattern the file does not have are skipped.
        """
        played: dict[int, list] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            rows = played.get(id(pat))
            if rows is None:
                rows = played[id(pat)] = self._played_rows(pat)
            return rows[row]

        patterns = [None if idx in self._missing_patterns else pat for idx, pat in enumerate(self.patterns)]
        tempo = min(0xFFFF / 256, max(32, self.initial_tempo))     # Velvet Studio 2.02: up to 255.996
        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=patterns,
                           commands=commands, tick_duration=self.get_tick_duration,
                           speed=min(255, max(1, self.initial_speed)), tempo=tempo,
                           tempo_command=_tempo_command)

    def _played_rows(self, pat: Pattern) -> list[list[tuple[int, str, int]]]:
        rows: list[list[tuple[int, str, int]]] = [[] for _ in range(pat.n_rows)]
        for ch, row, cmds in self._played_cells(pat):
            found_cmd = _timing_command(*_played_effect(cmds))
            if found_cmd is not None:
                rows[row].append((ch, *found_cmd))
        for row in rows:
            row.sort(key=lambda item: item[0])
        return rows

    def _played_cells(self, pat: Pattern):
        """Yield ``(channel, row, commands)`` for each cell with commands: an unchanged loaded cell's as stored,
        another's as nodmod writes them."""
        stored = self._valid_stored(pat)
        keys = stored.keys if stored is not None else {}
        kept = stored.commands if stored is not None else {}
        cells = cast('Mapping[int, Mapping[int, AMSNote]] | None', pat._stored_cells())   # AMS cells
        if cells is not None:
            found = ((ch, row, note) for ch, column in cells.items() for row, note in column.items())
        else:
            data = cast('list[list[AMSNote]]', pat.data)
            found = ((ch, row, note) for ch, column in enumerate(data) for row, note in enumerate(column))
        for ch, row, note in found:
            if ch >= pat.n_channels or row >= pat.n_rows:
                continue
            if keys and keys.get(ch, {}).get(row) == _cell_key(note):
                cmds = kept.get((ch, row))
                if cmds is None:
                    continue
            elif note.effect or note.effect2 or note.effect3 or note.effect4:
                cmds = self._note_commands(note)
            else:
                continue
            yield ch, row, cmds

    @staticmethod
    def _note_commands(note: AMSNote) -> list[tuple[int, int]]:
        """A cell's commands as nodmod stores them: the volume first, then the effect columns in order (an empty
        column before a used one as ``0000``, which does nothing)."""
        out = [(_VOLUME_COMMAND, note.volume)] if note.volume >= 0 else []
        texts = [note.effect, note.effect2, note.effect3, note.effect4]
        while texts and not texts[-1]:
            texts.pop()
        out.extend((int(text[:2], 16), int(text[2:], 16)) if text else (0, 0) for text in texts)
        return out
