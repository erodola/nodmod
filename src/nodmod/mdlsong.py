"""Digitrakker modules (``.mdl``): load, edit, save, and time them.

Digitrakker (1994-1996, DOS) has 1-32 channels, up to 255 patterns of 1-256
rows (64 in version 0 files), up to 255 orders and up to 255 instruments. The
file is a series of chunks (``IN``, ``ME``, ``PA``, ``TR``, ``II``, ``VE``,
``PE``, ``FE``, ``IS``, ``SA``). ``MDLSong`` follows ``IMFSong``'s instrument
API: samples are numbered within their instrument (``get_sample(instrument, sample)``).

- An instrument holds up to 16 samples, each playing a range of notes: sample 1
  plays the notes up to its ``last_note``, sample 2 the notes after that up to its
  own, and so on. Each sample has its own volume (0-255, used when
  ``use_volume``), panning (0-127, used when ``use_panning``), fade-out speed
  (0-65535), vibrato and envelope choice. Notes past the last sample's range play
  nothing.
- The sample data, name (32 characters), file name (8), rate, loop and width
  live in the file's sample bank, which samples of several instruments can share.
  Each sample here gets its own copy; on save, a sample whose bank part is
  unchanged keeps sharing it, a changed one is stored again (in its old place if
  no other sample uses it), and stored samples no sample uses any more are
  dropped (those no instrument used in the loaded file are kept). A sample's rate
  is the rate ``C-4`` plays it at. Samples are 8- or 16-bit, with forward or
  ping-pong loops; Digitrakker's packed samples (pack types 1 and 2) are
  unpacked when read and saved back as stored while unchanged (changed ones are
  saved unpacked).
- Envelopes are numbered tables shared by all instruments, up to 64 of each kind
  (:attr:`MDLSong.volume_envelopes`, :attr:`MDLSong.panning_envelopes`,
  :attr:`MDLSong.pitch_envelopes`): up to 15 ``(tick, value)`` points (values
  0-63), a sustain point and a loop. A sample names one table of each kind and
  turns it on or off (:meth:`MDLSong.set_volume_envelope` and friends).
- Each cell has a volume (``volume``: 1-255, 0 for none) and two effect columns,
  ``effect`` and ``effect2``, in Digitrakker's notation: the first column holds
  commands ``1``-``F``, the second ``G``-``L`` and ``7``-``F`` (``1``-``6`` are
  first-column commands, ``G``-``L`` second-column ones; both columns refuse the
  others'). ``1xx``/``2xx`` portamento, ``3xx`` tone portamento, ``4xy``
  vibrato, ``5xy`` arpeggio, ``7xx`` tempo (any value from 1), ``8xx``
  panning (0-127), ``9xx`` envelope switch, ``Bxx`` position jump, ``Cxx``
  global volume (0-255), ``Dxx`` break to a row written as two decimal digits,
  ``Exy`` extended commands (``E6x`` loop, ``EEx`` row delay, ``EFx`` sample
  offset...), ``Fxx`` speed; ``Gxx``/``Hxx`` volume slides, ``Ixy`` retrigger,
  ``Jxy`` tremolo, ``Kxy`` tremor. ``0xx`` is no command with a parameter: after
  ``EFx`` in the first column, the second column's parameter is the offset's low
  byte (``EF1`` with ``023`` starts the sample at 0x12300), even when the second
  column also holds a command. :meth:`MDLSong.set_effect2` and
  ``set_note(..., effect2=..., volume=...)`` write the second column and the
  volume, and the effect helpers write into the second column with
  ``if_occupied='second_column'``.
- Notes run from ``C-0`` to ``B-9``, or ``'off'``.
- A cell plays one of its effects, and the other as a volume command when it
  fits there (and the cell has no volume); when it does not, the lower-ranked
  one is lost. The timing follows: a speed, tempo, jump or break that loses does
  not play. ``EEx``: the leftmost of a row counts. Edits that keep or clear a
  cell's columns (``set_note``, ``clear_channel_notes``) do not make a speed,
  tempo, jump, break, loop or row delay the cell did not play start playing: it
  is dropped instead.
- The song has a title (32 characters), a composer (``artist``, 20), a message,
  a starting speed (1-255), tempo (4-255) and global volume (0-255), a restart
  position, and for each channel a name (8 characters), a panning (0-127) and an
  on/off switch (a channel that is off is muted; its effects still play). The
  song's channels end at the last one that is on, or that a pattern stores notes
  for.
- Patterns are stored as shared tracks: each channel of a pattern names a track,
  and patterns with equal channels name the same one. Cells are edited per
  pattern, channel and row as usual; saving stores each distinct track once.
  Patterns have names (16 characters, :attr:`MDLSong.pattern_names`).
- ``version`` is the file's format version (``0x11`` for 1.1, the default).
  Version 0 files have no instruments: each sample is played by its number. They
  load as instrument ``n`` holding sample ``n``, one sample covering every note,
  and save back as version 0 files; an instrument that does not fit there (a
  name, more than one sample, a panning..., or no sample when no instrument
  after it has one) is refused on save, and, but for the missing sample, when set
  or copied into a version 0 song. Setting
  ``version`` to another major version converts the song when saved.
- Limits checked when editing: 1-32 channels, 255 patterns of 1-256 rows (64 in
  version 0), 255 orders, 255 instruments of up to 16 samples, 255 stored samples
  in all, 64 envelopes of each kind. Text is stored one byte per character;
  Digitrakker shows it in code page 437, so ``save`` warns when it writes
  characters outside ASCII.

Chunks nodmod does not model, and repeated chunks (Digitrakker reads the first
of each kind), are kept and saved back in their place. An unchanged file saves
back byte for byte.
"""

from __future__ import annotations

import dataclasses

import array
import copy
import functools
import operator
import struct
import sys
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

from . import _envelope, _samplefile, _wav
from ._song_util import _is_index
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .effects import format_named_effect
from ._instrument_bank import _InstrumentBankMixin, _NestedSamplesMixin
from .instrument_memory import InstrumentMemoryMixin
from .playback import RULES, TimingSetup
from .song import (_check_cell_index, Song, _index)
from .types import FileSource, Note, Pattern, Sample, normalize_loop_type
from .views import CellView
from ._mdl_codec import (
    _code_table as _code_table, _long_code as _long_code, _unpack_sample as _unpack_sample,
)

# Imported here before the loader and writer moved into their mixin modules; still importable from here.
from ._pcm_codec import le_pcm_bytes  # noqa: F401
from .song import _decode_padded as _decode_text, _frames_to_load, _Padding, _PATTERN_REPEAT_SLACK  # noqa: F401
from .song import _REPEAT_FACTOR, _user_stacklevel  # noqa: F401
from .types import FileTarget  # noqa: F401

__all__ = ['MDLEnvelope', 'MDLInstrument', 'MDLNote', 'MDLSample', 'MDLSong']

_MAGIC = b'DMDL'
_DEFAULT_VERSION = 0x11
_V0_SETTINGS = ("has settings version 0 MDL files cannot store (note range, panning, fade-out, vibrato or "
                "envelopes); only its volume.")
_INFO_SIZE = 91
_RANGE_SIZE = 14
_ENV_SIZE = 33
_ENV_POINTS = 15
_MAX_ENVELOPES = 64
_MAX_TRACKS = 0xFFFF           # the TR chunk's track count is a 16-bit word
_NOTE_OFF = 255
_ALL_NOTES = 120               # C-0 .. B-9
_HEX = '0123456789ABCDEF'
_COLUMN2_LETTERS = 'GHIJKL'    # second-column commands 1-6
_FIRST_ONLY = '123456'
_EMPTY_CELL = ('', 0, 0, '', '')
_ORDER_V1 = (b'IN', b'ME', b'PA', b'TR', b'II', b'VE', b'PE', b'FE', b'IS', b'SA')
_ORDER_V0 = (b'IN', b'PN', b'ME', b'PA', b'TR', b'IS', b'SA')
_MODELLED = frozenset(_ORDER_V1 + _ORDER_V0)
_ENV_TAGS = {'volume': b'VE', 'panning': b'PE', 'pitch': b'FE'}
_ENV_KINDS = ('volume', 'panning', 'pitch')


# The file's chunks ----------------------------------------------------------------------------

# The most chunks a module nodmod loads holds (corpus files: at most 10). Each chunk is kept to save back,
# so a file of many empty chunks would take far more memory and time than its size.
MAX_CHUNKS = 1024


def _read_chunks(data: bytes) -> tuple[list[tuple[bytes, int, bytes]], bytes]:
    """``[(tag, stored length, payload)]`` and the bytes after the last chunk header (fewer than 6).

    A chunk that claims more bytes than the file holds gets the rest of the file.
    """
    chunks = []
    pos = 5
    size = len(data)
    while pos + 6 <= size:
        tag = bytes(data[pos:pos + 2])
        length = struct.unpack_from('<I', data, pos + 2)[0]
        chunks.append((tag, length, bytes(data[pos + 6:pos + 6 + length])))
        pos += 6 + length
    return chunks, bytes(data[pos:]) if pos < size else b''


def mdl_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a Digitrakker module (None if it is)."""
    if len(data) < 5 or data[:4] != _MAGIC:
        return "no 'DMDL' signature"
    if data[4] >= 0x20:
        return f"version byte {data[4]:#04x} (Digitrakker files are 0x00-0x1F)"
    info, pos, count = None, 5, 0
    while pos + 6 <= len(data):                 # (the chunks as _read_chunks reads them; no payload copied)
        count += 1
        if count > MAX_CHUNKS:
            return f"more than {MAX_CHUNKS} chunks"
        length = struct.unpack_from('<I', data, pos + 2)[0]
        if info is None and data[pos:pos + 2] == b'IN':
            info = bytes(data[pos + 6:pos + 6 + length])
        pos += 6 + length
    if info is None:
        return "no IN (song information) chunk"
    if len(info) < _INFO_SIZE:
        return "the IN chunk is cut short"
    return None


def _padded(raw: bytes, size: int) -> bytes:
    """``raw`` cut or padded with zeros to ``size`` bytes (reads past the end give 0)."""
    return raw[:size].ljust(size, b'\x00')


def _info_channels(setup: bytes) -> int:
    """The channel count the IN chunk gives: the last channel that is not off."""
    count = 0
    for ch, value in enumerate(setup[:32]):
        if not value & 0x80:
            count = ch + 1
    return count


# Packed samples (pack types 1 and 2) ----------------------------------------------------------

def _decode_bank_data(data: bytes, frames: int, wide: bool, packed: bool) -> list[array.array]:
    """A stored sample's PCM (``[array]``) from the bytes it takes in the SA chunk."""
    if packed:
        return [_unpack_sample(data[4:], frames, wide)]
    if wide:
        out = array.array('h')
        out.frombytes(data[:min(frames * 2, len(data) // 2 * 2)])
        if sys.byteorder == 'big':
            out.byteswap()
        out.extend([0] * (frames - len(out)))
        return [out]
    out = array.array('b', data[:frames])
    out.extend(bytes(frames - len(out)))
    return [out]


class _BankEntry(NamedTuple):
    """One stored sample (an IS record and its SA data)."""

    header: bytes     # the IS record as stored
    number: int       # its sample number (1-255)
    fields: tuple     # (name, filename, rate, is_16bit, loop_type, repeat_point, repeat_len): as nodmod models it
    volume: int       # the record's volume byte (played in version 0 files only)
    data: bytes       # the SA bytes it takes
    frames: int
    wide: bool
    packed: bool


# How a cell's two effects play ----------------------------------------------------------------
# Each stored command plays as one of the kinds below. One stays in the cell's effect column and, when
# the cell has no volume, the other moves to its volume column if it fits there; otherwise the
# lower-ranked one is lost (ranks: _WEIGHTS, lowest first).

_KINDS = ('none', 'porta_up', 'porta_down', 'tone_porta', 'vibrato', 'arpeggio', 'none', 'tempo', 'panning',
          'extended', 'none', 'jump', 'global_volume', 'break', 'extended', 'speed',
          'volume_slide', 'volume_slide', 'retrigger', 'tremolo', 'tremor', 'none')
_WEIGHTS = {kind: idx for idx, kind in enumerate((
    'none', 'tremolo', 'vibrato', 'finetune', 'extended', 'panning_slide', 'panning', 'porta_up', 'porta_down',
    'volume_slide', 'vibrato_volume', 'volume', 'offset', 'tremor', 'retrigger', 'arpeggio', 'tone_porta',
    'tone_porta_volume', 'global_volume_slide', 'global_volume', 'tempo', 'speed', 'jump', 'break'))}
_TONE_PORTAMENTO_STEPS = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)


def _convert(command: int, param: int) -> tuple[str, int]:
    """The command a stored command number (0-15, second-column ``G``-``L`` as 16-21) plays as."""
    if command >= len(_KINDS):
        return 'none', 0
    kind = _KINDS[command]
    if command == 0x08:
        param = (param & 0x7F) * 2
    elif command == 0x09:
        if param < 0x40:
            param = 0x78
        elif param < 0x80:
            param = 0x7A
        elif param < 0xC0:
            param = 0x7C
        else:
            kind = 'none'
    elif command == 0x0C:
        param = (param + 1) // 2
    elif command == 0x0D:
        param = 10 * (param >> 4) + (param & 0x0F)
    elif command == 0x0E:
        sub, low = param >> 4, param & 0x0F
        if sub in (0x0, 0x3, 0x8):
            kind = 'none'
        elif sub == 0x1:
            kind, param = 'panning_slide', min(low, 0x0E) << 4 | 0x0F
        elif sub == 0x2:
            kind, param = 'panning_slide', 0xF0 | min(low, 0x0E)
        elif sub == 0x4:
            param = 0x30 | low
        elif sub == 0x5:
            kind, param = 'finetune', ((param << 4) ^ 0x80) & 0xFF
        elif sub == 0x6:
            param = 0xB0 | low
        elif sub == 0x7:
            param = 0x40 | low
        elif sub == 0x9:
            kind, param = 'retrigger', low
        elif sub == 0xA:
            kind, param = 'global_volume_slide', 0xF0 & ((low + 1) << 3)
        elif sub == 0xB:
            kind, param = 'global_volume_slide', (low + 1) >> 1
        elif sub == 0xF:
            kind = 'offset'
    elif command == 0x10:
        if param < 0xE0:
            param = min(param >> 2, 0x0F) << 4
        elif param < 0xF0:
            param = (param & 0x0F) << 2 | 0x0F
        else:
            param = (param << 4 | 0x0F) & 0xFF
    elif command == 0x11:
        if param < 0xE0:
            param = min(param >> 2, 0x0F)
        elif param < 0xF0:
            param = (param & 0x0F) >> 2 | 0xF0
    return kind, param


def _fits_volume_column(kind: str, param: int, force: bool) -> bool:
    """Whether a command can move to the volume column (with ``force``, also at a loss of precision)."""
    if kind in ('volume', 'panning'):
        return True
    if kind in ('porta_up', 'porta_down'):
        return force or (not param & 3 and param < 0xE0)
    if kind == 'tone_porta':
        return param >= 0xF0 or force or param in _TONE_PORTAMENTO_STEPS
    if kind == 'vibrato':
        return force or (param & 0x0F <= 9 and not param & 0xF0)
    if kind == 'volume_slide':
        lo, hi = param & 0x0F, param & 0xF0
        return bool(param) and (lo == 0 or hi == 0 or lo == 0x0F or hi == 0xF0)
    return False             # extended commands too: none of those Digitrakker has plays from the volume column


def _effect_numbers(text: str, second: bool) -> tuple[int, int]:
    """A cell effect's stored command number (second column: ``G``-``L`` are 1-6) and parameter."""
    if not text:
        return 0, 0
    letter = text[0]
    command = 1 + _COLUMN2_LETTERS.index(letter) if letter in _COLUMN2_LETTERS else _HEX.index(letter)
    return command, int(text[1:], 16)


@functools.lru_cache(maxsize=8192)
def _played(has_volume: bool, effect: str, effect2: str) -> tuple[str, int]:
    """The command a cell's effect column plays once loaded (its two effects and volume merged)."""
    c1, p1 = _effect_numbers(effect, False)
    c2, p2 = _effect_numbers(effect2, True)
    if 1 <= c2 <= 6:
        c2 += 15
    e1, p1 = _convert(c1, p1)
    e2, p2 = _convert(c2, p2)
    offset = None
    other = 'none'
    if e1 == 'offset':
        offset = (p1 & 0x0F) << 8 | p2
        p1 = 0xFF if p1 & 0x0F else p2
        if e2 == 'offset':
            e2 = 'none'
        else:
            other = e2
    elif e2 == 'offset':
        offset = (p2 & 0x0F) << 8
        p2 = 0xFF if p2 & 0x0F else 0
        other = e1
    if offset is not None and offset > 0xFF and _WEIGHTS[other] < _WEIGHTS['offset']:
        return 'offset', offset & 0xFF
    # A volume slide next to a vibrato (or tone portamento) of parameter 0 merges into one command.
    if e1 == 'volume_slide' and e2 == 'vibrato' and p2 == 0:
        e1, e2 = 'vibrato_volume', 'none'
    elif e2 == 'volume_slide' and e1 == 'vibrato' and p1 == 0:
        e1, p1, e2 = 'vibrato_volume', p2, 'none'
    if e1 == 'none' or (e1 == e2 and e1 != 'extended'):
        return e2, p2                       # Digitrakker plays the columns left to right: the second wins
    if e2 == 'none':
        return e1, p1
    if has_volume:
        return (e1, p1) if _WEIGHTS[e1] > _WEIGHTS[e2] else (e2, p2)
    k1, q1, k2, q2 = e1, p1, e2, p2
    for n in range(4):
        if k1 == 'none' or _fits_volume_column(k1, q1, n > 1):
            return k2, q2
        k1, q1, k2, q2 = k2, q2, k1, q1
    if _WEIGHTS[k1] > _WEIGHTS[k2]:
        k1, q1, k2, q2 = k2, q2, k1, q1
    if k2 == 'offset' and q2 == 0:
        return k1, q1
    return k2, q2


def _timing_command(kind: str, param: int) -> tuple[str, int] | None:
    """A played command in the playback simulation's terms (IT letters), or None."""
    if kind == 'speed':
        return 'A', param
    if kind == 'tempo':
        return 'T', param
    if kind == 'jump':
        return 'B', param
    if kind == 'break':
        return 'C', param
    if kind == 'extended' and param & 0xF0 in (0xB0, 0xE0):
        return 'S', param
    return None


def _tempo_command(param: int) -> tuple[str, int]:
    """``7xx`` sets any tempo from 1; ``700`` slides it by 0, which raises a tempo below 32 to 32 on rows of
    more than one tick (there is no tempo memory)."""
    return ('set', param) if param else ('slide', 0)


# Tracks ---------------------------------------------------------------------------------------

def _note_name(value: int) -> str:
    if not value:
        return ''
    if value > _ALL_NOTES:
        return 'off'
    index = value - 1
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _effect_text(command: int, param: int, second: bool) -> str:
    if not command:
        return f"0{param:02X}" if param else ''
    letter = _COLUMN2_LETTERS[command - 1] if second and command <= 6 else _HEX[command]
    return f"{letter}{param:02X}"


def _decode_track(raw: bytes, n_rows: int) -> dict[int, tuple]:
    """The cells (``{row: (note, instrument, volume, effect, effect2)}``) a packed track gives a pattern of ``n_rows``.

    Reads past the track's end give 0, as in Digitrakker's players.
    """
    cells: dict[int, tuple] = {}
    size = len(raw)
    pos = row = 0
    while row < n_rows and pos < size:
        byte = raw[pos]
        pos += 1
        x, y = byte >> 2, byte & 3
        if y == 0:
            row += x + 1
        elif y == 1:
            if row > 0:
                previous = cells.get(row - 1)
                count = x
                while True:
                    if previous is None:
                        cells.pop(row, None)
                    else:
                        cells[row] = previous
                    row += 1
                    if row >= n_rows or not count:
                        break
                    count -= 1
        elif y == 2:
            if row > x:
                source = cells.get(x)
                if source is None:
                    cells.pop(row, None)
                else:
                    cells[row] = source
            row += 1
        else:
            values = []
            for bit in (1, 2, 4, 8, 16, 32):
                if x & bit:
                    values.append(raw[pos] if pos < size else 0)
                    pos += 1
                else:
                    values.append(0)
            note, inst, volume, effects, p1, p2 = values
            key = (_note_name(note), inst, volume, _effect_text(effects & 0x0F, p1, False),
                   _effect_text(effects >> 4, p2, True))
            if key == _EMPTY_CELL:
                cells.pop(row, None)
            else:
                cells[row] = key
            row += 1
    return cells


def _encode_cell(key: tuple) -> bytes:
    period, inst, volume, effect, effect2 = key
    flags = 0
    body = bytearray()
    if period:
        flags |= 1
        body.append(_NOTE_OFF if period == 'off' else Song._note_number(period) + 1)
    if inst:
        flags |= 2
        body.append(inst)
    if volume:
        flags |= 4
        body.append(volume)
    c1, p1 = _effect_numbers(effect, False)
    c2, p2 = _effect_numbers(effect2, True)
    if c1 or c2:
        flags |= 8
        body.append(c1 | c2 << 4)
    if p1:
        flags |= 16
        body.append(p1)
    if p2:
        flags |= 32
        body.append(p2)
    return bytes([flags << 2 | 3]) + body


def _encode_track(cells: dict[int, tuple]) -> bytes:
    """Pack one channel's cells (``{row: key}``, empty cells left out) as a track."""
    out = bytearray()
    row = 0
    last = max(cells) if cells else -1
    while row <= last:
        key = cells.get(row)
        if key is None:
            run = 1
            while row + run <= last and row + run not in cells:
                run += 1
            row += run
            while run:
                step = min(run, 64)
                out.append((step - 1) << 2)
                run -= step
            continue
        out += _encode_cell(key)
        row += 1
        run = 0
        while row + run <= last and cells.get(row + run) == key:
            run += 1
        row += run
        while run:
            step = min(run, 64)
            out.append((step - 1) << 2 | 1)
            run -= step
    return bytes(out)


# The song's parts -----------------------------------------------------------------------------

class MDLNote(Note):
    """A Digitrakker cell: a note, an instrument, a volume (1-255, 0 for none) and two effects."""

    __slots__ = ('volume', 'effect2')
    _FIELDS = ('instrument_idx', 'period', 'volume', 'effect', 'effect2')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', effect2: str = '',
                 volume: int = 0):
        # Set directly rather than through Note.__init__: patterns create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.volume = volume
        self.effect = effect
        self.effect2 = effect2

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.effect2, self.volume)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        volume=self.volume or None, effect2=self.effect2)

    def __repr__(self):
        period = self.period or '---'
        inst = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        volume = f"{self.volume:02X}" if self.volume else '--'
        return f"{period} {inst} {volume} {self.effect or '---'} {self.effect2 or '---'}"

    def is_empty(self) -> bool:
        """Return True if the cell holds no note, instrument, volume or effect."""
        return not (self.instrument_idx or self.period or self.volume or self.effect or self.effect2)


def _cell_key(note: MDLNote) -> tuple:
    return (note.period, note.instrument_idx, note.volume, note.effect, note.effect2)


class MDLSample(Sample):
    """A sample of a Digitrakker instrument: the notes it plays, its settings and its data.

    It plays the notes after the previous sample's ``last_note`` up to its own
    (0-119; 0 is ``C-0``). ``volume`` (0-255) and ``panning`` (0 left to 127
    right) are used when ``use_volume`` / ``use_panning`` are set; ``fadeout`` is
    0-65535; ``vibrato_speed``, ``vibrato_depth`` and ``vibrato_sweep`` are 0-255,
    ``vibrato_type`` 0 (sine), 1 (ramp down) or 2 (square). The envelopes are
    table numbers (0-63) with an on switch each. ``name`` (32 characters),
    ``filename`` (8), ``rate`` (the rate ``C-4`` plays it at), the loop (in
    frames) and the data are the sample bank's part.
    """

    def __init__(self):
        super().__init__()
        self.filename = ''
        self.rate = 8363
        self.loop_type = Sample.LOOP_NONE
        self.is_16bit = False
        self.last_note = _ALL_NOTES - 1
        self.volume = 255
        self.use_volume = True
        self.panning = 64
        self.use_panning = False
        self.fadeout = 0
        self.vibrato_speed = 0
        self.vibrato_depth = 0
        self.vibrato_sweep = 0
        self.vibrato_type = 0
        self.volume_envelope = 0
        self.volume_envelope_enabled = False
        self.panning_envelope = 0
        self.panning_envelope_enabled = False
        self.pitch_envelope = 0
        self.pitch_envelope_enabled = False

    def _range_fields(self) -> tuple:
        """What the instrument's record stores for this sample."""
        return (self.last_note, self.volume, self.use_volume, self.panning, self.use_panning, self.fadeout,
                self.vibrato_speed, self.vibrato_depth, self.vibrato_sweep, self.vibrato_type,
                self.volume_envelope, self.volume_envelope_enabled, self.panning_envelope,
                self.panning_envelope_enabled, self.pitch_envelope, self.pitch_envelope_enabled)

    def _bank_fields(self) -> tuple:
        """What the sample bank stores for this sample (the data aside)."""
        looped = self.loop_type != Sample.LOOP_NONE and self.repeat_len > 0
        return (self.name, self.filename, self.rate, self.is_16bit,
                self.loop_type if looped else Sample.LOOP_NONE,
                self.repeat_point if looped else 0, self.repeat_len if looped else 0)


class MDLEnvelope:
    """One of the song's envelope tables: up to 15 ``(tick, value)`` points (values 0-63), the first at tick 0.

    ``sustain_point`` is the point held while the note is held (when
    ``sustain``); ``loop_start``-``loop_end`` the points looped (when ``loop``).
    Points are 1-255 ticks apart.
    """

    def __init__(self) -> None:
        self.nodes: list[tuple[int, int]] = []
        self.sustain = False
        self.sustain_point = 0
        self.loop = False
        self.loop_start = 0
        self.loop_end = 0

    def __repr__(self) -> str:
        return f"MDLEnvelope({len(self.nodes)} nodes)"

    def _fields(self) -> tuple:
        return (tuple(self.nodes), self.sustain, self.sustain_point, self.loop, self.loop_start, self.loop_end)

    def _plays(self) -> tuple:
        """What playback uses: the points, and the sustain point and loop when they are on."""
        return (tuple(self.nodes), self.sustain_point if self.sustain else None,
                (self.loop_start, self.loop_end) if self.loop else None)

    def __eq__(self, other) -> bool:
        return isinstance(other, MDLEnvelope) and self._fields() == other._fields()

    # Unhashable: defining __eq__ without __hash__ sets __hash__ to None.


class MDLInstrument:
    """A Digitrakker instrument: a name (32 characters) and up to 16 samples, each playing a range of notes."""

    def __init__(self) -> None:
        self.name = ''
        self.samples: list[MDLSample] = []

    def __repr__(self) -> str:
        return f"MDLInstrument({self.name!r}, {len(self.samples)} samples)"

    @property
    def n_samples(self) -> int:
        """Number of samples in this instrument."""
        return len(self.samples)

    def _is_blank(self) -> bool:
        return not self.name and not self.samples


def _played_timing(volume: int, effect: str, effect2: str) -> tuple[str, int] | None:
    """The timing command (speed, tempo, jump, break, loop or row delay) a cell plays, or None."""
    return _timing_command(*_played(bool(volume), effect, effect2)) if effect or effect2 else None


def _keep_timing(old: tuple[str, int] | None, volume: int, effects: list[str], written) -> list[str]:
    """``effects``, a cell's new columns (``written``: the effects an edit writes, non-empty), without a command
    that would start playing: a speed, tempo, jump, break, loop or row delay the cell did not play (``old``:
    the one it played) is dropped when no column the edit writes holds it."""
    for _ in range(2):
        new = _played_timing(volume, *effects)
        if new is None or new == old:
            break
        sources = [idx for idx in (0, 1) if effects[idx] and _played_timing(
            0, *(text if other == idx else '' for other, text in enumerate(effects))) == new]
        if not sources or any(written[idx] for idx in sources):
            break
        for idx in sources:
            effects[idx] = ''
    return effects


class _MDLVolumes(_scaling._Volumes):
    """``scale_volume`` for MDL: the cells' volumes (1-255) and ``Gxx``/``Hxx`` slides; samples by (instrument, sample).

    A cell's two effects play depending on its volume and on the slide's size (one
    that fits the volume column moves there), so neither a scaled slide nor a
    volume written into the cell may change the timing command the cell plays
    (``E61`` next to ``G08``, scaled by 0.1: ``G01`` would keep the loop from
    playing). Such a slide stops at the value nearest the scaled one that keeps it
    (``G04``), with a note; such a volume is not written (a note with no free column).
    """

    MAX = 255
    DEFAULT_MAX = 255

    def __init__(self, song):
        super().__init__(song)
        self.held_back = 0            # slides written short of their scaled value, to keep the cell's timing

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
        return [('volume', note.volume)] if note.volume else []

    def write(self, note, where, value):
        note.volume = max(1, value)        # 0 is "no volume": 1 plays as silence

    def slides(self, note, factor):
        text = note.effect2
        if not text or text[0] not in 'GH':
            return []
        param = int(text[1:], 16)
        if param < 0xE0:
            new = min(0xDF, max(1, round(param * factor))) if param else 0
        else:
            low = param & 0x0F
            new = (param & 0xF0) | (min(15, max(1, round(low * factor))) if low else 0)
        if new == param:
            return [lambda: None]
        timing = _played_timing(note.volume, note.effect, text)
        held_back = _played_timing(note.volume, note.effect, f"{text[0]}{new:02X}") != timing
        if held_back:
            step = 1 if new < param else -1           # back toward the slide as it is, which keeps the timing
            new = next(value for value in range(new + step, param + step, step)
                       if _played_timing(note.volume, note.effect, f"{text[0]}{value:02X}") == timing)
        new_text = f"{text[0]}{new:02X}"

        def edit() -> None:
            self.held_back += held_back
            note.effect2 = new_text
        return [edit]

    def free_place(self, note):
        if note.volume or _played_timing(1, note.effect, note.effect2) != _played_timing(0, note.effect, note.effect2):
            return None              # with a volume, the cell would play the other of its two effects
        return 'volume'

    def extra_notes(self) -> list[str]:
        if not self.held_back:
            return []
        many = self.held_back > 1
        whose = "their cells'" if many else "its cell's"
        return [f"{self.held_back} volume slide{'s' if many else ''} next to a speed, tempo, jump, break, loop or "
                f"row delay {'were' if many else 'was'} scaled less than asked: the scaled value would have changed "
                f"which of {whose} two effects plays"]


# The song -------------------------------------------------------------------------------------

_MDLSongT = TypeVar('_MDLSongT', bound='MDLSong')   # copy() returns the song's own class


if TYPE_CHECKING:
    class _MDLSongBase(_NestedSamplesMixin, _InstrumentBankMixin, InstrumentMemoryMixin[MDLNote], Song):
        """What the mixins of :class:`MDLSong` see of it when type checked: its other bases, and the types of
        the attributes ``__init__`` declares."""
        pattern_names: list[str]
        instruments: list[MDLInstrument]
        volume_envelopes: dict[int, MDLEnvelope]
        panning_envelopes: dict[int, MDLEnvelope]
        pitch_envelopes: dict[int, MDLEnvelope]
        load_warnings: list[str]
        _layout: list
        _raw: dict
        _loaded_states: dict | None
        _tracks: list[bytes]
        _bank: list[_BankEntry]
        _bank_unused: frozenset[int]
        _loaded_pattern_names: tuple
else:
    _MDLSongBase = object


from ._mdl_load import _MDLLoaderMixin  # noqa: E402  (the mixins import the names above)
from ._mdl_save import _MDLWriterMixin  # noqa: E402  (the mixins import the names above)


class MDLSong(_MDLLoaderMixin, _MDLWriterMixin, _NestedSamplesMixin, _InstrumentBankMixin, InstrumentMemoryMixin[MDLNote], Song):
    """A Digitrakker module (``.mdl``). See the module docstring for the format."""

    _NOTE_CLASS = MDLNote                  # (_InstrumentBankMixin)
    _SAMPLE_FILE_VOLUME_MAX = 255
    _INSTRUMENT_CLASS = MDLInstrument
    _SAVE_MESSAGE, _SAVE_MESSAGE_AFTER_BUILD = 'Saving', True   # (Song.save)
    _CHANNEL_DEFAULTS = ('', 64, True)     # names, pannings, switches

    ROWS = 64
    MIN_ROWS = 1
    MAX_ROWS = 256
    MAX_CHANNELS = 32
    MAX_INSTRUMENTS = 255
    MAX_SAMPLES_PER_INSTRUMENT = 16
    MAX_STORED_SAMPLES = 255
    MAX_PATTERNS = 255
    MAX_ORDERS = 255
    MAX_ENVELOPES = _MAX_ENVELOPES
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SPEED = 255
    _MIN_TEMPO_COMMAND = 1
    _INITIAL_TEMPO_MIN = 4
    _NOTE_OCTAVES = (0, 9)
    _NOTE_SPECIALS = ('off',)
    _EFFECT_LETTERS = '0123456789ABCDEFGHIJKL'
    _EFFECT_COMMANDS_TEXT = "0-F in the first column, 0, 7-F or G-L in the second"
    _EFFECT_EXAMPLE = 'F06'
    _CELL_INSTRUMENT_MAX = 255
    GLOBAL_EFFECTS = frozenset({'7', 'B', 'C', 'D', 'F', 'E6', 'EA', 'EB', 'EE'})   # see Song.GLOBAL_EFFECTS
    _EFFECT_COLUMNS = ('effect', 'effect2')
    _VOLUMES = _MDLVolumes
    _SAMPLE_TUNING_FIELDS = ('rate',)

    def __init__(self) -> None:
        """Create an empty 4-channel Digitrakker module (version 1.1) with one 64-row pattern."""
        super().__init__()
        self.songname = ''
        self.message = ''
        self.version = _DEFAULT_VERSION
        self.initial_speed = 6
        self.initial_tempo = 125
        self.global_volume = 255
        self.restart_position = 0
        self.channel_names = [''] * 32
        self.channel_panning = [64] * 32
        self.channel_enabled = [True] * 32
        self.pattern_names: list[str] = []
        self.instruments: list[MDLInstrument] = []
        self.volume_envelopes: dict[int, MDLEnvelope] = {}
        self.panning_envelopes: dict[int, MDLEnvelope] = {}
        self.pitch_envelopes: dict[int, MDLEnvelope] = {}
        self.load_warnings: list[str] = []
        self._n_channels = 4
        self._layout: list = []
        self._raw: dict = {}
        self._loaded_states: dict | None = None
        self._trailer = b''
        self._tracks: list[bytes] = [b'']
        self._track_token = object()
        self._bank: list[_BankEntry] = []
        self._bank_token = object()
        self._bank_unused: frozenset[int] = frozenset()
        self._setup_raw = bytes([0x80 | 0x40] * 32)
        self._names_at = _INFO_SIZE
        self._mdl_loaded_patterns = -1
        self._mdl_loaded_channels = -1
        self._loaded_pattern_names: tuple = ()
        self._loaded_version = _DEFAULT_VERSION
        self._non_ascii = False
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving MDL songs."""
        return 'mdl'

    def _tracker_text(self) -> str:
        return f"Digitrakker (format {self.version >> 4}.{self.version & 0x0F})"

    def copy(self: _MDLSongT) -> _MDLSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    @property
    def _v0(self) -> bool:
        return self.version < 0x10

    def _check_v0_sample(self, instrument_idx: int, **fields: Any) -> None:
        """In a version 0 song, refuse sample settings other than the defaults, which its files cannot
        store (as save would), before anything changes."""
        if self._v0:
            default = MDLSample()
            if any(getattr(default, name) != value for name, value in fields.items()):
                raise ValueError(f"Instrument {instrument_idx}'s sample {_V0_SETTINGS}")

    def _check_v0_name(self, instrument_idx: int, name: str) -> None:
        if self._v0 and name:
            raise ValueError(f"Instrument {instrument_idx} has a name; version 0 MDL files have no instruments.")

    def _check_v0_new_sample(self, instrument_idx: int, smp: MDLSample) -> None:
        """In a version 0 song, refuse a whole sample its files cannot store (as save would)."""
        if not self._v0:
            return
        fields, expected = list(smp._range_fields()), list(MDLSample()._range_fields())
        fields[1] = expected[1]                          # the volume: stored with the sample
        if fields != expected:
            raise ValueError(f"Instrument {instrument_idx}'s sample {_V0_SETTINGS}")
        if smp.rate > 0xFFFF:
            self._check_rate(smp.rate)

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

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with."""
        speed = self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the tempo (4-255 BPM) the song starts with."""
        bpm = self._check_range("tempo", bpm, 4, 255)
        self.initial_tempo = bpm
        self._on_mutation()

    def set_default_global_volume(self, volume: int) -> None:
        """Set the global volume (0-255) the song starts with."""
        volume = self._check_range("global volume", volume, 0, 255)
        self.global_volume = volume

    @staticmethod
    def _check_text(text: str, limit: int, what: str) -> str:
        """``text`` without trailing spaces (the file pads text with spaces), refused if longer than its field."""
        if not isinstance(text, str):
            raise TypeError(f"{what} must be a string (got {text!r}).")
        if '\x00' in text:
            raise ValueError(f"{what} {text!r} holds a 0 character, which ends the stored text.")
        text = text.rstrip(' ')
        if len(text) > limit:
            raise ValueError(f"{what} {text!r} is longer than {limit} characters.")
        return text

    def set_songname(self, song_name: str):
        """Set the song's title (at most 32 characters)."""
        self.songname = self._check_text(song_name, 32, 'Song name')

    def set_artist(self, artist_name: str):
        """Set the composer's name (at most 20 characters)."""
        self.artist = self._check_text(artist_name, 20, 'Composer name')

    def set_message(self, message: str) -> None:
        """Set the song message (lines separated by ``'\\n'``)."""
        if not isinstance(message, str):
            raise TypeError(f"The message must be a string (got {message!r}).")
        if '\x00' in message:
            raise ValueError("The message cannot hold a 0 character (it ends the stored text).")
        self.message = message

    # Restart position ----------------------------------------------------------------

    def get_restart_position(self, raw: bool = False) -> int | None:
        """The order-list position the song restarts at after its last order.

        A stored position past the end of the order list restarts at 0, which
        this returns; ``raw=True`` returns the stored ``restart_position``.
        """
        return self.restart_position if raw else self._view_restart_position()

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the order-list position the song restarts at (0-254; None: 0)."""
        position = 0 if position is None else position
        position = self._check_range("restart position", position, 0, self.MAX_ORDERS - 1)
        self.restart_position = position
        self._on_mutation()

    def _view_restart_position(self) -> int | None:
        return self.restart_position if 0 <= self.restart_position < len(self.pattern_seq) else 0

    # Channels -------------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Number of channels (1-32)."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def _channel_settings_lists(self) -> tuple[list[Any], ...]:
        """The per-channel settings (names, pannings, switches), 32 entries each."""
        return (self.channel_names, self.channel_panning, self.channel_enabled)

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, volumes and channel effects in every pattern (global effects stay).

        A speed, tempo, jump, break, loop or row delay a cell did not play (its other effect, or its volume,
        kept it from playing) goes too: kept alone, it would start playing. ``('E61', 'G01')`` plays the volume
        slide, and becomes empty."""
        self._check_channel(channel)
        for pat in self.patterns:
            new_column: list[Note] = []
            for note in pat.data[channel]:
                effects = [self._preserved_effect(note.effect), self._preserved_effect(note.effect2)]
                if (effects[0] or effects[1]) and (note.volume or effects != [note.effect, note.effect2]):
                    effects = _keep_timing(_played_timing(note.volume, note.effect, note.effect2), 0, effects,
                                           [False, False])
                new_column.append(MDLNote(effect=effects[0], effect2=effects[1]))
            pat.data[channel] = new_column
        self._on_mutation()

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Turn a channel on or off (muted); the file stores it. A channel that is off still plays its effects."""
        self._check_channel(channel)
        self.channel_enabled[channel] = bool(enabled)
        self._on_mutation()

    def is_channel_enabled(self, channel: int) -> bool:
        """Return False if the channel is off (muted)."""
        self._check_channel(channel)
        return self.channel_enabled[channel]

    def _render_source(self) -> 'MDLSong':
        muted = [ch for ch in range(self.n_channels) if not self.channel_enabled[ch]]
        if not muted:
            return self
        song = self.copy()
        for channel in muted:
            song.clear_channel_notes(channel)
        return song

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's panning at the start of the song: 0 (left) to 127 (right), 64 = centre."""
        self._check_channel(channel)
        panning = self._check_range("channel panning", panning, 0, 127)
        self.channel_panning[channel] = panning

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's panning at the start of the song, 0 (left) to 127 (right)."""
        self._check_channel(channel)
        return self.channel_panning[channel]

    def set_channel_name(self, channel: int, name: str) -> None:
        """Name a channel (at most 8 characters)."""
        self._check_channel(channel)
        self.channel_names[channel] = self._check_text(name, 8, 'Channel name')

    # Patterns and cells ---------------------------------------------------------------

    def _new_pattern(self, n_rows: int = ROWS) -> Pattern:
        return Pattern._from_cells(n_rows, self.n_channels, MDLNote, {})

    def _check_rows(self, n_rows: int) -> None:
        if self._v0:
            if not _is_index(n_rows) or n_rows != 64:
                raise ValueError(f"Invalid MDL pattern row count {n_rows!r} (version 0 patterns have 64 rows).")
            return
        if not _is_index(n_rows) or not self.MIN_ROWS <= n_rows <= self.MAX_ROWS:
            raise ValueError(f"Invalid MDL pattern row count {n_rows!r} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new empty pattern (1-256 rows; 64 in version 0 files) to the song and the order list; return its index."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        self.pattern_seq.append(len(self.patterns) - 1)
        self._sequence_changed()
        self._on_mutation()
        return len(self.patterns) - 1

    def _check_pattern_index(self, pattern_idx: int) -> int:
        """``pattern_idx`` as an ``int``: TypeError for a bool or a non-int, IndexError past the patterns."""
        pattern_idx = _index('pattern index', pattern_idx)
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Invalid pattern index {pattern_idx} ({self._patterns_text('expected')}).")
        return pattern_idx

    def get_pattern_name(self, pattern_idx: int) -> str:
        """A pattern's name ('' if it has none)."""
        pattern_idx = self._check_pattern_index(pattern_idx)
        return self.pattern_names[pattern_idx] if pattern_idx < len(self.pattern_names) else ''

    def set_pattern_name(self, pattern_idx: int, name: str) -> None:
        """Name a pattern (at most 16 characters)."""
        pattern_idx = self._check_pattern_index(pattern_idx)
        name = self._check_text(name, 16, 'Pattern name')
        self.pattern_names.extend([''] * (pattern_idx + 1 - len(self.pattern_names)))
        self.pattern_names[pattern_idx] = name
        while self.pattern_names and not self.pattern_names[-1]:
            self.pattern_names.pop()             # names past the last one given are empty anyway

    def remove_all_patterns(self, sequence_only: bool) -> None:
        """Remove every order, and with ``sequence_only=False`` every pattern (and its name) too."""
        super().remove_all_patterns(sequence_only)
        if not sequence_only:
            self.pattern_names = []

    def _check_copied_pattern(self, pat, src_pattern_idx: int) -> None:
        self._check_rows(pat.n_rows)

    def _cell(self, sequence_idx: int, channel: int, row: int) -> MDLNote:
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
        if not 0 <= row < pat.n_rows:
            raise IndexError(f"Invalid row index {row!r} (expected 0-{pat.n_rows - 1}).")
        if not 0 <= channel < pat.n_channels:
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{pat.n_channels - 1}).")
        return pat.data[channel][row]

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> MDLNote:
        """Return the stored cell at a sequence position, row and channel (instrument as stored, 0 = none)."""
        return self._cell(sequence_idx, channel, row)

    def _canonical_effect(self, effect: str) -> str:
        text = super()._canonical_effect(effect)
        return '' if text == '000' else text

    def _column_effect(self, effect: str, second: bool) -> str:
        """``effect`` as a column stores it, refused if the column cannot hold its command."""
        text = self._canonical_effect(effect)
        if text and second and text[0] in _FIRST_ONLY:
            raise ValueError(f"MDL command {text[0]} ({text}) is a first-column command; the second column holds "
                             "0, 7-F and G-L.")
        if text and not second and text[0] in _COLUMN2_LETTERS:
            raise ValueError(f"MDL command {text[0]} ({text}) is a second-column command; write it with "
                             "set_effect2 (the first column holds 0-F).")
        return text

    def set_effect(self, sequence_idx: int, channel: int, row: int, effect: str = "", *, column: str = 'effect'):
        """Write the cell's first effect column (commands ``0``-``F``; ``''`` clears it), or with
        ``column='effect2'`` its second (see :meth:`set_effect2`)."""
        if column != 'effect':
            super().set_effect(sequence_idx, channel, row, effect, column=column)
            return
        effect = self._column_effect(effect, False)
        self._cell(sequence_idx, channel, row).effect = effect
        self._on_mutation()

    def set_effect2(self, sequence_idx: int, channel: int, row: int, effect: str = '') -> None:
        """Write the cell's second effect column (commands ``0``, ``7``-``F`` and ``G``-``L``; ``''`` clears it)."""
        effect = self._column_effect(effect, True)
        self._cell(sequence_idx, channel, row).effect2 = effect
        self._on_mutation()

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, effect2: str | None = None, volume: int | None = None) -> None:
        """Write a note into a pattern slot.

        ``period`` is a note from ``C-0`` to ``B-9``, ``'off'`` or ``''``;
        ``instrument_idx`` an instrument 1-255 (0: none); ``volume`` 1-255 (0:
        none). Without ``effect`` / ``effect2`` / ``volume`` the cell keeps its
        current one; an effect of ``''`` clears it unless it is a global effect
        (speed, tempo, jump, break, pattern loop or delay, global volume), which is kept.

        A speed, tempo, jump, break, loop or row delay the cell did not play, in
        a column the call keeps or clears, is dropped when the call would make it
        start playing (by clearing the other column or the volume):
        ``set_note(..., '', '')`` on ``('E61', 'G01')``, whose volume slide keeps
        the loop from playing, leaves the cell empty. So the cell starts playing
        one of these commands only through the effects the call writes.

        Apart from these two rules, the effects and the volume given are written
        as they are, whatever the cell then plays: a cell with a volume plays
        only one of its two effects, so a volume given here can stop a speed,
        tempo, jump, break, loop or row delay the cell played (``volume=40`` on ``('E61', 'G08')`` stops the
        loop). :meth:`set_volume` checks the volume it writes, and refuses one
        that would stop such a command.
        """
        period = self._canonical_note(period)
        instrument_idx = self._check_cell_instrument(instrument_idx)
        effects = [None if text is None else self._column_effect(text, second)
                   for second, text in ((False, effect), (True, effect2))]
        if volume is not None:
            volume = self._check_range("volume", volume, 0, 255)
        cur = self._cell(sequence_idx, channel, row)
        given = (effects[0], effects[1])
        for idx, current in enumerate((cur.effect, cur.effect2)):
            if effects[idx] is None:
                effects[idx] = current
            elif effects[idx] == '':
                effects[idx] = self._preserved_effect(current)
        texts = cast('list[str]', effects)                     # each one set above
        new_volume = cur.volume if volume is None else volume
        if (cur.effect or cur.effect2) and not (given[0] and given[1]):   # a column kept or cleared may start playing
            texts = _keep_timing(_played_timing(cur.volume, cur.effect, cur.effect2), new_volume, texts, given)
        self._get_sequence_pattern(sequence_idx).data[channel][row] = MDLNote(
            instrument_idx, period, texts[0], texts[1], new_volume)
        self._on_mutation()

    def set_note_rc(self, sequence_idx: int, row: int, channel: int, instrument_idx: int, period: str,
                    effect: str | None = None, effect2: str | None = None, volume: int | None = None) -> None:
        """Write an MDL note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, effect2, volume)

    @staticmethod
    def _played_command(note_or_effect, kind: str) -> int | None:
        """The parameter of the ``kind`` command (``'tempo'``, ``'speed'``) a cell plays or an effect is, or None.

        A cell plays one command of its two columns (see the module docstring): when both set the speed, the
        second column's plays; a speed or tempo that loses to the other column's command does not play.
        """
        if hasattr(note_or_effect, 'effect2'):
            effects = MDLSong._cell_effects(note_or_effect)[:2]
            has_volume = bool(getattr(note_or_effect, 'volume', 0))
        else:
            effects = [MDLSong._effect_text(note_or_effect), '']
            has_volume = False
        for text in effects:
            if text and (len(text) != 3 or text[0] not in _HEX + _COLUMN2_LETTERS
                         or any(c not in _HEX for c in text[1:])):
                raise ValueError(f"Invalid MDL effect {text!r} (expected a command and two hex digits).")
        played, param = _played(has_volume, *effects)
        return param if played == kind and param else None

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """The tempo a cell or an effect sets (``701``-``7FF``), or None.

        For a cell, the tempo it plays: when both columns set one, the second column's.
        """
        return MDLSong._played_command(note_or_effect, 'tempo')

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a cell or an effect sets (``F01``-``FFF``), or None.

        For a cell, the speed it plays: when both columns set one, the second column's.
        """
        return MDLSong._played_command(note_or_effect, 'speed')

    def _write_named_effect(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                            if_occupied: str = 'replace') -> int | None:
        """Second-column commands (``G``-``L``) go to the second column; the rest as in every format.

        Nothing changes the second column's parameter while the first holds ``EFx``: it is the offset's low byte.
        """
        new = format_named_effect('mdl', name, value)
        note = self.get_note_raw(sequence_idx, row, channel)
        if channel.__class__ is not int:
            channel = _index('channel index', channel)   # returned below: a numpy int as its int
        where = f"Sequence position {sequence_idx}, channel {channel}, row {row}"
        if new[0] not in _COLUMN2_LETTERS:
            kind = self._global_effect_kind(new)
            if (kind and if_occupied in ('replace', 'free_channel') and self._global_effect_kind(note.effect) != kind
                    and self._global_effect_kind(note.effect2) == kind):
                self._check_offset_low_byte(note, new, where)     # replaced where it is: in the second column
            return super()._write_named_effect(sequence_idx, channel, row, name, value, if_occupied)
        current = note.effect2
        if current == new:
            return channel
        if if_occupied == 'replace':
            if current and self._global_effect_kind(current):
                raise ValueError(f"{where} holds {current}, which affects the whole song; writing {new} there "
                                 "would remove it. Clear it with set_effect2(..., '') first.")
        elif if_occupied == 'second_column':
            if current:
                raise ValueError(f"{where} already holds {current} in its second effect column, the only one "
                                 f"{new} can go in; not writing it (if_occupied={if_occupied!r}).")
        elif note.effect or current:
            raise ValueError(f"{where} already holds {note.effect or current}; not writing {new} "
                             f"(if_occupied={if_occupied!r}).")
        self._check_offset_low_byte(note, new, where)
        self._check_cell_timing(note, channel, 'effect2', new, where)
        self.set_effect2(sequence_idx, channel, row, new)
        return channel

    def _check_cell_timing(self, note: MDLNote, channel: int, column: str, new: str, where: str) -> None:
        """Refuse to write ``new`` into ``note``'s ``column`` when the cell would then stop playing a speed, tempo,
        jump, break, loop or row delay (see :meth:`_column_conflict`); for writes that cannot move elsewhere."""
        problem = self._column_conflict(note, channel, column, new)
        if problem is not None:
            setter = 'set_effect' if column == 'effect2' else 'set_effect2'
            raise ValueError(f"{where}: {problem}; not writing {new}. Clear the other column with "
                             f"{setter}(..., '') first.")

    def _check_volume_keeps_timing(self, note: MDLNote, channel: int, volume: int, where: str) -> None:
        """Refuse to give ``note`` a volume when the cell would then stop playing a speed, tempo, jump, break,
        loop or row delay: with a volume, a cell plays only one of its two effects (taking a volume away never
        stops one)."""
        if note.volume or not (note.effect and note.effect2):
            return                           # what the cell plays depends only on whether it has a volume
        probe = copy.copy(note)
        probe.volume = volume
        if self._cell_timing(note, channel) - self._cell_timing(probe, channel):
            raise ValueError(f"{where}: volume {volume} would keep a command of the cell's {note.effect} and "
                             f"{note.effect2} from playing (a cell with a volume plays only one of its two "
                             "effects); not changing it.")

    def _write_in_second_column(self, sequence_idx: int, channel: int, row: int, new: str) -> None:
        note = self.get_note_raw(sequence_idx, row, channel)
        if not note.effect2:
            self._check_offset_low_byte(note, new, f"Sequence position {sequence_idx}, channel {channel}, row {row}")
        super()._write_in_second_column(sequence_idx, channel, row, new)

    @staticmethod
    def _check_offset_low_byte(note: MDLNote, new: str, where: str) -> None:
        """Refuse to write ``new`` into the second column when that changes the low byte of an ``EFx`` offset."""
        low = int(note.effect2[1:], 16) if note.effect2 else 0
        if note.effect[:2] == 'EF' and int(new[1:], 16) != low:
            raise ValueError(f"{where} holds {note.effect}, a sample offset whose low byte is the second column's "
                             f"parameter ({low:02X}); writing {new} there would change it.")

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 1-255: the cell's volume (Digitrakker has no volume command).

        ``if_occupied`` applies to the cell's volume: ``'raise'`` refuses to replace another one. A cell with
        a volume plays only one of its two effects: a volume that would keep the cell's speed, tempo, jump,
        break, loop or row delay from playing raises ``ValueError``.
        """
        volume = self._check_range("volume", volume, 1, 255)
        cell = self.get_note_raw(sequence_idx, row, channel)
        where = f"Sequence position {sequence_idx}, channel {channel}, row {row}"
        if cell.volume and cell.volume != volume and if_occupied not in ('replace',):
            raise ValueError(f"{where} already has volume {cell.volume}; not writing {volume} "
                             f"(if_occupied={if_occupied!r}).")
        self._check_volume_keeps_timing(cell, channel, volume, where)
        cell.volume = volume
        self._on_mutation()
        return None

    @_effect_helper
    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace'):
        """Set the cell's volume: ``command`` ``'volume'`` with 1-255, or None to remove it.

        ``if_occupied`` applies to the cell's volume, as in :meth:`set_volume`. Removing the volume does
        not make a speed, tempo, jump, break, loop or row delay the cell did not play start playing (a cell
        with a volume plays only one of its two effects): it is dropped, as ``set_note(..., volume=0)``
        drops it.
        """
        cell = self.get_note_raw(sequence_idx, row, channel)
        if command is None:
            if cell.volume and cell.effect and cell.effect2:
                cell.effect, cell.effect2 = _keep_timing(_played_timing(cell.volume, cell.effect, cell.effect2), 0,
                                                         [cell.effect, cell.effect2], (None, None))
            cell.volume = 0
        elif command not in self.VOLUME_COLUMN_COMMANDS:
            raise ValueError(f"Unknown volume-column command {command!r} "
                             f"(expected one of {sorted(self.VOLUME_COLUMN_COMMANDS)}).")
        elif command == 'volume':
            return self.set_volume(sequence_idx, channel, row, value, if_occupied=if_occupied)
        else:
            raise NotImplementedError(f"The MDL volume column holds a volume only (not {command!r}).")
        self._on_mutation()
        return None

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *, if_occupied: str = 'replace'):
        """Set the channel panning, 0 (left) to 255 (right): ``8xx`` with 0-127 (the value halved)."""
        panning = self._check_range("panning", panning, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'panning', panning >> 1, if_occupied)

    @_effect_helper
    def set_global_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                          *, if_occupied: str = 'replace'):
        """Set the global volume, 0-255 (``Cxx``)."""
        volume = self._check_range("global volume", volume, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume', volume, if_occupied)

    @_effect_helper
    def set_global_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                *, if_occupied: str = 'replace'):
        """Slide the global volume up (positive, ``EAx``) or down (negative, ``EBx``), -15..15."""
        slide = self._check_range("global volume slide", slide, -15, 15)
        name = 'global_volume_slide_up' if slide >= 0 else 'global_volume_slide_down'
        return self._write_named_effect(sequence_idx, channel, row, name, abs(slide), if_occupied)

    @_effect_helper
    def set_panning_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the panning right (positive, ``E2x``) or left (negative, ``E1x``), -15..15."""
        slide = self._check_range("panning slide", slide, -15, 15)
        name = 'panning_slide_right' if slide >= 0 else 'panning_slide_left'
        return self._write_named_effect(sequence_idx, channel, row, name, abs(slide), if_occupied)

    @_effect_helper
    def set_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the volume up (positive, ``Gxx``) or down (negative, ``Hxx``) by ``slide`` (-15..15) per tick.

        Digitrakker's slides are four times finer: ``slide`` is written times 4.
        """
        slide = self._check_range("volume slide", slide, -15, 15)
        name = 'volume_slide_up' if slide >= 0 else 'volume_slide_down'
        return self._write_named_effect(sequence_idx, channel, row, name, abs(slide) * 4, if_occupied)

    @_effect_helper
    def set_sample_offset(self, sequence_idx: int, channel: int, row: int, offset: int,
                          *, if_occupied: str = 'replace'):
        """Start the note's sample at ``offset * 256`` frames (0-4095): ``EFx`` in the first column with the low
        byte as the second column's parameter (``0xx``, or the parameter of the command there).

        The offset takes both columns: a command in the second column stays when its parameter is the low
        byte, and is never replaced (``ValueError``) otherwise; a ``0xx`` there is replaced under
        ``if_occupied='replace'``. With ``if_occupied='second_column'`` and the first column taken, ``EFx``
        goes into the second column, which plays offsets whose low byte is 0 only (others raise ``ValueError``).
        An offset that would keep the second column's speed, tempo, jump, break, loop or row delay from playing
        raises ``ValueError``.
        """
        offset = self._check_range("sample offset", offset, 0, 0xFFF)
        cell = self.get_note_raw(sequence_idx, row, channel)
        if channel.__class__ is not int:
            channel = _index('channel index', channel)   # returned below: a numpy int as its int
        where = f"Sequence position {sequence_idx}, channel {channel}, row {row}"
        low = offset & 0xFF
        new = format_named_effect('mdl', 'high_sample_offset', offset >> 8)
        first, second = cell.effect, cell.effect2
        if if_occupied == 'second_column' and first and first != new:
            if low:
                raise ValueError(f"{where} already holds {first}; the offset {offset:#x} needs both effect columns "
                                 f"({new}, and {low:02X} as the second column's parameter).")
            return self._write_named_effect(sequence_idx, channel, row, 'high_sample_offset', offset >> 8,
                                            if_occupied)
        low_text = f"0{low:02X}" if low else ''
        command2 = bool(second) and second[0] != '0'      # a command (not a bare 0xx parameter)
        if command2 and int(second[1:], 16) != low:
            raise ValueError(f"{where}: the offset's low byte is the second column's parameter, and {second} "
                             "holds another one.")
        wanted = second if command2 else low_text
        if if_occupied == 'replace':
            if first and first != new and self._global_effect_kind(first):
                raise ValueError(f"{where} holds {first}, which affects the whole song; writing {new} there "
                                 "would remove it. Clear it with set_effect(..., '') first.")
        elif if_occupied == 'second_column':
            if second and second != wanted:
                raise ValueError(f"{where} already holds {second} in its second effect column; not writing "
                                 f"{low_text} there (if_occupied={if_occupied!r}).")
        else:
            occupant = first if first not in ('', new) else (second if second not in ('', low_text) else '')
            if occupant:
                raise ValueError(f"{where} already holds {occupant}; not writing {new} "
                                 f"{'with ' + low_text + ' ' if low_text else ''}(if_occupied={if_occupied!r}).")
        if (first, second) == (new, wanted):
            return channel
        probe = copy.copy(cell)
        probe.effect2 = wanted
        self._check_cell_timing(probe, channel, 'effect', new, where)
        cell.effect, cell.effect2 = new, wanted
        self._on_mutation()
        return channel

    # Instruments ----------------------------------------------------------------------

    def get_instrument(self, instrument_idx: int) -> MDLInstrument:
        """Return the instrument at a 1-based index."""
        return super().get_instrument(instrument_idx)

    def list_instruments(self) -> list[MDLInstrument]:
        """Return the instruments in order."""
        return self.instruments

    def new_instrument(self, name: str = '') -> int:
        """Append an empty instrument (no samples) and return its 1-based index."""
        name = self._check_text(name, 32, 'Instrument name')
        self._check_v0_name(len(self.instruments) + 1, name)
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"MDL files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = MDLInstrument()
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
        """Remove each instrument's samples that play no note; return ``{(instrument, old): new}``."""
        mapping: dict[tuple[int, int], int] = {}
        for inst_idx, inst in enumerate(self.instruments, start=1):
            spans = self._note_spans(inst)
            kept = [local for local in range(len(inst.samples)) if spans[local] is not None]
            inst.samples = [inst.samples[local] for local in kept]
            mapping.update({(inst_idx, old + 1): new + 1 for new, old in enumerate(kept)})
        self._on_mutation()
        return mapping

    def _copied(self, src: 'MDLSong', item):
        """A deep copy of ``src``'s instrument or sample; one of this song keeps naming the same stored samples."""
        memo = {id(src._bank_token): src._bank_token} if src is self else {}
        return copy.deepcopy(item, memo)

    def copy_instrument_from(self, src: 'MDLSong', instrument_idx: int) -> int:
        """Append a copy of another MDL song's instrument (samples included); return its number here.

        The envelope tables its samples name are copied too, to free numbers when
        this song's tables differ. A version 0 song refuses an instrument its files
        cannot store (``ValueError``, as ``save`` would): one with a name, more than
        one sample, or sample settings other than a volume.
        """
        self._check_same_format(src, 'copy_instrument_from')
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"MDL files hold at most {self.MAX_INSTRUMENTS} instruments.")
        stored = src.get_instrument(instrument_idx)
        self._check_v0_name(instrument_idx, stored.name)
        if self._v0 and len(stored.samples) > 1:
            raise ValueError(f"Instrument {instrument_idx} has {len(stored.samples)} samples; version 0 MDL files "
                             "play one sample per number.")
        for smp in stored.samples:
            self._check_v0_new_sample(instrument_idx, smp)
        inst = self._copied(src, stored)
        if src is not self and not self._v0:       # (version 0 files have no envelopes, and these name none)
            self._adopt_envelopes(src, inst.samples)
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def copy_instruments_from(self, src: 'MDLSong', instrument_indices: list[int]) -> dict[int, int]:
        """Append copies of several of another MDL song's instruments; return ``{source number: new number}``.

        Nothing is copied unless every one can be.
        """
        with self._all_or_nothing():
            return {idx: self.copy_instrument_from(src, idx) for idx in instrument_indices}

    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Set an instrument's name (at most 32 characters)."""
        name = self._check_text(name, 32, 'Instrument name')
        self.get_instrument(instrument_idx)
        self._check_v0_name(instrument_idx, name)
        self.get_instrument(instrument_idx).name = name
        self._on_mutation()

    def _plays(self, smp: MDLSample) -> bool:
        """Whether a sample takes part in its instrument's note ranges.

        A loaded one naming sample 0, or a number past the last stored sample, does
        not (until it gets data or a name, which store it).
        """
        token, ref, number = getattr(smp, '_mdl_ref', (None, None, 0))
        if token is self._bank_token and ref is None and not 1 <= number <= self._bank_top:
            return not self._is_unstored(smp)
        return True

    @staticmethod
    def _is_unstored(smp: MDLSample) -> bool:
        """Whether a sample has nothing the sample bank would store (no data, default name, rate and loop)."""
        return smp._frame_count() == 0 and smp._bank_fields() == MDLSample()._bank_fields()

    @property
    def _bank_top(self) -> int:
        return max((entry.number for entry in self._bank), default=0)

    def _note_spans(self, inst: MDLInstrument) -> list[tuple[int, int] | None]:
        """Each sample's ``(first, last)`` note (0 = ``C-0``), or None when it plays none."""
        spans: list[tuple[int, int] | None] = []
        first = 0
        for smp in inst.samples:
            if not self._plays(smp):
                spans.append(None)
                continue
            last = min(smp.last_note, _ALL_NOTES - 1)
            spans.append((first, last) if first <= last else None)
            first = max(first, last + 1)
        return spans

    def _mapped_sample(self, inst: MDLInstrument, period: str) -> int | None:
        """The 0-based sample of ``inst`` a note plays, or None."""
        if not period or period == 'off':
            return None
        try:
            index = Song._note_number(period)
        except ValueError:
            return None
        for local, span in enumerate(self._note_spans(inst)):
            if span is not None and span[0] <= index <= span[1]:
                return local
        return None

    def _note_index(self, note: str | int) -> int:
        if not isinstance(note, str) and _is_index(note):   # a numpy int or 0-d array too, as its int
            note = operator.index(note)
            if not 0 <= note < _ALL_NOTES:
                raise ValueError(f"Invalid note number {note} (expected 0-{_ALL_NOTES - 1}, 0 = C-0).")
            return note
        text = self._canonical_note(note)
        if text in ('', 'off'):
            raise ValueError(f"Invalid note {note!r} (expected C-0 to B-9).")
        return Song._note_number(text)

    def set_sample_last_note(self, instrument_idx: int, sample_idx: int, note: str | int) -> None:
        """Set the last note (``'C-5'``, or 0-119 from ``C-0``) a sample plays; it starts after the previous
        sample's last note."""
        smp = self.get_sample(instrument_idx, sample_idx)
        last_note = self._note_index(note)
        self._check_v0_sample(instrument_idx, last_note=last_note)
        smp.last_note = last_note
        self._on_mutation()

    def get_sample_note_range(self, instrument_idx: int, sample_idx: int) -> tuple[str, str] | None:
        """The first and last note a sample plays (``('C-0', 'B-4')``), or None if it plays none."""
        inst = self.get_instrument(instrument_idx)
        span = self._note_spans(inst)[self._local_sample(inst, sample_idx)]
        if span is None:
            return None
        first, last = (f"{Song.PERIOD_SEQ[n % 12]}{n // 12}" for n in span)
        return first, last

    def set_sample_map_range(self, instrument_idx: int, sample_idx: int, note_low: str | int,
                             note_high: str | int) -> None:
        """Make sample ``sample_idx`` play the notes ``note_low``-``note_high``.

        Digitrakker's samples play consecutive ranges: ``note_low`` must be the
        note after the previous sample's last note (``C-0`` for the first sample);
        this sets the sample's last note to ``note_high``.
        """
        inst = self.get_instrument(instrument_idx)
        local = self._local_sample(inst, sample_idx)
        low, high = self._note_index(note_low), self._note_index(note_high)
        if low > high:
            raise ValueError(f"Invalid note range {note_low}-{note_high} (low above high).")
        spans = self._note_spans(inst)
        first = 0
        for span, smp in zip(spans[:local], inst.samples[:local]):
            if span is not None or self._plays(smp):
                first = max(first, min(smp.last_note, _ALL_NOTES - 1) + 1)
        if low != first:
            raise ValueError(f"Sample {sample_idx} starts at note {first} (after the previous sample's range); "
                             f"MDL samples play consecutive note ranges, so it cannot start at {low}.")
        self._check_v0_sample(instrument_idx, last_note=high)
        inst.samples[local].last_note = high
        self._on_mutation()

    # Envelopes ------------------------------------------------------------------------

    def _edit_state(self) -> Any:
        return super()._edit_state(), {kind: dict(self._envelope_table(kind)) for kind in _ENV_KINDS}

    def _restore_edit_state(self, state: Any) -> None:
        bank, tables = state
        super()._restore_edit_state(bank)
        for kind, table in tables.items():
            self._envelope_table(kind).clear()
            self._envelope_table(kind).update(table)

    def _envelope_table(self, kind: str) -> dict[int, MDLEnvelope]:
        _envelope.check_kind(kind, _ENV_KINDS)
        return getattr(self, f"{kind}_envelopes")

    def _adopt_envelopes(self, src: 'MDLSong', samples: list[MDLSample]) -> None:
        """Give ``samples`` (copied from ``src``) envelope numbers of this song naming the tables they named there.

        A number naming no table in ``src`` keeps naming none here (a free number, or with none free the
        envelope is turned off, which plays the same). Nothing changes when the tables run out of room.
        """
        before = {kind: dict(self._envelope_table(kind)) for kind in _ENV_KINDS}
        settings = []
        try:
            for smp in samples:
                for kind in _ENV_KINDS:
                    number = getattr(smp, f"{kind}_envelope")
                    env = src._envelope_table(kind).get(number)
                    if env is not None:
                        number = self._store_envelope(kind, copy.deepcopy(env), None)
                    settings.append((smp, kind, number, env is None))
        except ValueError:
            for kind, table in before.items():
                self._envelope_table(kind).clear()
                self._envelope_table(kind).update(table)
            raise
        for smp, kind, number, missing in settings:
            table = self._envelope_table(kind)
            if missing and number in table:
                number = next((n for n in range(_MAX_ENVELOPES) if n not in table), None)
                if number is None:
                    number = 0
                    setattr(smp, f"{kind}_envelope_enabled", False)
            setattr(smp, f"{kind}_envelope", number)

    def _store_envelope(self, kind: str, env: MDLEnvelope, number: int | None) -> int:
        table = self._envelope_table(kind)
        if number is not None:
            number = self._check_range("envelope number", number, 0, _MAX_ENVELOPES - 1)
            table[number] = env
            return number
        for existing, other in sorted(table.items()):
            if other._plays() == env._plays():
                return existing     # (kept as it is, with the points of a sustain or loop that is off)
        free = next((n for n in range(_MAX_ENVELOPES) if n not in table), None)
        if free is None:
            raise ValueError(f"The song has {_MAX_ENVELOPES} {kind} envelopes, the most an MDL file holds; "
                             "give number= to replace one.")
        table[free] = env
        return free

    def _set_envelope(self, instrument_idx: int, kind: str, points, sustain, loop, enabled: bool,
                      sample_idx: int | None, number: int | None) -> int:
        inst = self.get_instrument(instrument_idx)
        targets = inst.samples if sample_idx is None else [inst.samples[self._local_sample(inst, sample_idx)]]
        if self._v0:
            raise ValueError(f"Instrument {instrument_idx}'s sample {_V0_SETTINGS}")
        points = list(points)
        table = self._envelope_table(kind)
        named = {getattr(smp, f"{kind}_envelope") for smp in targets} if number is None else {number}
        old = table.get(next(iter(named))) if len(named) == 1 and _envelope._is_int(next(iter(named))) else None
        if (old is not None and _envelope.same_points(points, old.nodes)
                and _envelope.same_mark(sustain, old.sustain, old.sustain_point)
                and _envelope.same_mark(loop, old.loop, (old.loop_start, old.loop_end))):
            stored = next(iter(named))  # the values the table has: keep it as it is
        else:
            stored = self._store_envelope(kind, self._new_envelope(kind, points, sustain, loop), number)
        for smp in targets:
            setattr(smp, f"{kind}_envelope", stored)
            setattr(smp, f"{kind}_envelope_enabled", bool(enabled))
        self._on_mutation()
        return stored

    @staticmethod
    def _new_envelope(kind: str, points: list, sustain, loop) -> MDLEnvelope:
        nodes = _envelope.validate_nodes(points, fmt='MDL', kind=kind, values=(0, 63), max_points=_ENV_POINTS,
                                         first_tick=(0, 0), max_step=255)
        _envelope.refuse_marks_without_points(nodes, sustain, loop)
        env = MDLEnvelope()
        env.nodes = nodes
        n = len(nodes)
        if sustain is not None:
            env.sustain, env.sustain_point = True, _envelope.point_index(sustain, n, "sustain")
        if loop is not None:
            first, last = _envelope.point_range(loop, n, "loop")
            env.loop, env.loop_start, env.loop_end = True, first, last
        return env

    def set_volume_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                            loop: tuple[int, int] | None = None, enabled: bool = True,
                            sample_idx: int | None = None, number: int | None = None) -> int:
        """Shape the volume of the instrument's notes: up to 15 ``(tick, volume)`` points, volume 0-63.

        The envelope is a table of the song: one that plays the same (the same points, and the same
        sustain point and loop where they are on) is reused as it is, else it is stored as the lowest free
        number (or as ``number``, replacing that table for every sample naming it). Every sample of the
        instrument names it, or sample ``sample_idx`` only. Returns the table number. Given the values the
        table its samples name (or ``number``) already has, that table is kept as loaded, even with values
        these checks refuse.

        :param sustain: Index of the point held while the note is held, or None.
        :param loop: ``(first, last)`` point indices looped while the note plays, or None.
        """
        return self._set_envelope(instrument_idx, 'volume', points, sustain, loop, enabled, sample_idx, number)

    def set_panning_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                             loop: tuple[int, int] | None = None, enabled: bool = True,
                             sample_idx: int | None = None, number: int | None = None) -> int:
        """Move the panning of the instrument's notes: ``(tick, panning)`` points, 0 (left) to 63 (right)."""
        return self._set_envelope(instrument_idx, 'panning', points, sustain, loop, enabled, sample_idx, number)

    def set_pitch_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                           loop: tuple[int, int] | None = None, enabled: bool = True,
                           sample_idx: int | None = None, number: int | None = None) -> int:
        """Bend the pitch of the instrument's notes: ``(tick, value)`` points, 0-63 (32 = no change)."""
        return self._set_envelope(instrument_idx, 'pitch', points, sustain, loop, enabled, sample_idx, number)

    def clear_envelope(self, instrument_idx: int, kind: str, *, sample_idx: int | None = None) -> None:
        """Turn off an instrument's ``'volume'``, ``'panning'`` or ``'pitch'`` envelope (every sample's, or
        sample ``sample_idx``'s); the table stays in the song."""
        self._envelope_table(kind)
        inst = self.get_instrument(instrument_idx)
        targets = inst.samples if sample_idx is None else [inst.samples[self._local_sample(inst, sample_idx)]]
        for smp in targets:
            setattr(smp, f"{kind}_envelope_enabled", False)
        self._on_mutation()

    def get_envelope(self, instrument_idx: int, sample_idx: int, kind: str) -> MDLEnvelope | None:
        """The envelope table a sample names for ``kind``, or None (none stored under its number)."""
        table = self._envelope_table(kind)
        return table.get(getattr(self.get_sample(instrument_idx, sample_idx), f"{kind}_envelope"))

    # Samples --------------------------------------------------------------------------

    def list_samples(self) -> list[MDLSample]:
        """Return every instrument's samples as one flat list, in :meth:`iter_samples` order (a new list:
        changing it changes no instrument)."""
        return self._all_samples()

    def get_sample(self, instrument_idx: int, sample_idx: int) -> MDLSample:
        """Return sample ``sample_idx`` (1-based) of an instrument."""
        inst = self.get_instrument(instrument_idx)
        return inst.samples[self._local_sample(inst, sample_idx)]

    def add_sample(self, instrument_idx: int, sample: MDLSample) -> int:
        """Append a sample object to an instrument and return its number within it."""
        if not isinstance(sample, MDLSample):
            raise TypeError(f"Expected an MDLSample, got {type(sample).__name__}.")
        inst = self.get_instrument(instrument_idx)
        if len(inst.samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An MDL instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")
        if self._v0 and inst.samples:
            raise ValueError(f"Instrument {instrument_idx} has {len(inst.samples) + 1} samples; version 0 MDL files "
                             "play one sample per number.")
        self._check_v0_new_sample(instrument_idx, sample)
        inst.samples.append(sample)
        self._on_mutation()
        return len(inst.samples)

    def remove_sample(self, instrument_idx: int, sample_idx: int) -> None:
        """Remove a sample from its instrument; the next sample's range starts where this one's did."""
        inst = self.get_instrument(instrument_idx)
        inst.samples.pop(self._local_sample(inst, sample_idx))
        self._on_mutation()

    def duplicate_sample(self, instrument_idx: int, sample_idx: int) -> int:
        """Append a copy of a sample to the same instrument and return the copy's number."""
        return self.add_sample(instrument_idx, self._copied(self, self.get_sample(instrument_idx, sample_idx)))

    def copy_sample_from(self, src: 'MDLSong', src_instrument_idx: int, src_sample_idx: int,
                         instrument_idx: int) -> int:
        """Append a copy of another MDL song's sample to an instrument here; return its number there."""
        self._check_same_format(src, 'copy_sample_from')
        smp = self._copied(src, src.get_sample(src_instrument_idx, src_sample_idx))
        if len(self.get_instrument(instrument_idx).samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An MDL instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")
        if src is not self and not self._v0:       # (version 0 files have no envelopes: add_sample refuses any)
            self._adopt_envelopes(src, [smp])
        return self.add_sample(instrument_idx, smp)

    def copy_samples_from(self, src: 'MDLSong', src_instrument_idx: int, src_sample_indices: list[int],
                          instrument_idx: int) -> list[int]:
        """Append copies of several of another MDL song's samples to an instrument here; return their numbers.

        Nothing is copied unless every one can be.
        """
        with self._all_or_nothing():
            return [self.copy_sample_from(src, src_instrument_idx, idx, instrument_idx) for idx in src_sample_indices]

    @_samplefile.loads_sample_files(lambda result, args: (args['instrument_idx'], result))
    def load_sample(self, instrument_idx: int, fname: FileSource, name: str | None = None) -> int:
        """Load a WAV or 8SVX file (told apart by their header bytes) as a new sample of an instrument and
        return its number within it. An 8SVX file's name, volume and loop are kept.

        Stereo audio is mixed to mono, and 24- or 32-bit audio is reduced to 16
        bits. The rate is the file's, so ``C-4`` plays it at its pitch. The name
        defaults to the file's name (32 characters are kept).
        """
        if name is not None:
            name = self._check_text(name, 32, 'Sample name')
        inst = self.get_instrument(instrument_idx)
        if len(inst.samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An MDL instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")
        audio = _wav.to_mono(_wav.read_wav(fname))
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        self._check_rate(audio.rate)
        smp = MDLSample()
        smp.waveform = _wav.to_array(audio)
        smp.is_16bit = audio.width == 2
        smp.rate = audio.rate
        smp.name = _wav.source_name(fname)[:32].rstrip(' ') if name is None else name
        return self.add_sample(instrument_idx, smp)

    def load_sample_from_raw(self, instrument_idx: int, raw, sample_width: int, rate: int = 8363,
                             name: str = '') -> int:
        """Add raw signed little-endian PCM (or floats in [-1.0, 1.0]) as a new sample of an instrument.

        :param sample_width: 1 (8-bit) or 2 (16-bit).
        :param rate: The rate ``C-4`` plays it at.
        :param name: The sample's name (at most 32 characters).
        :return: The sample's number within the instrument.
        """
        sample_width = _index('sample_width', sample_width)   # TypeError for a bool or a non-int
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (MDL: 1 or 2).")
        self._check_rate(rate)
        name = self._check_text(name, 32, 'Sample name')
        smp = MDLSample()
        smp.name = name
        self._set_pcm(smp, raw, sample_width)
        smp.rate = rate
        return self.add_sample(instrument_idx, smp)

    def replace_sample(self, instrument_idx: int, sample_idx: int, source, *, keep_loop: bool = True,
                       keep_tuning: bool = False) -> None:
        """Replace a sample's audio from a WAV or 8SVX file path or an ``MDLSample``, keeping its slot and settings.

        :param keep_tuning: Keep ``rate``; ``False`` (default) takes the new audio's rate.
        """
        target = self.get_sample(instrument_idx, sample_idx)

        def load(path: str) -> MDLSample:
            scratch = MDLSong()
            inst = scratch.new_instrument()
            new = scratch.get_sample(inst, scratch.load_sample(inst, path))
            self._check_replacement_sample(new, keep_tuning)
            return new

        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)

    def _check_replacement_sample(self, new: MDLSample, keep_tuning: bool) -> None:
        if not keep_tuning:
            self._check_rate(new.rate)

    def set_sample_name(self, instrument_idx: int, sample_idx: int, name: str) -> None:
        """Set a sample's name (at most 32 characters)."""
        name = self._check_text(name, 32, 'Sample name')
        self.get_sample(instrument_idx, sample_idx).name = name
        self._on_mutation()

    def set_sample_filename(self, instrument_idx: int, sample_idx: int, filename: str) -> None:
        """Set a sample's file name (at most 8 characters)."""
        filename = self._check_text(filename, 8, 'Sample file name')
        self.get_sample(instrument_idx, sample_idx).filename = filename
        self._on_mutation()

    def set_sample_volume(self, instrument_idx: int, sample_idx: int, volume: int | None) -> None:
        """Set a sample's volume, 0-255, or None to keep the channel's volume (Digitrakker's "volume used" off)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if volume is None:
            self._check_v0_sample(instrument_idx, use_volume=False)
            smp.use_volume = False
        else:
            volume = self._check_range("volume", volume, 0, 255)
            smp.volume, smp.use_volume = volume, True
        self._on_mutation()

    def set_sample_panning(self, instrument_idx: int, sample_idx: int, panning: int | None) -> None:
        """Give a sample a panning, 0 (left) to 127 (right), or None for the channel's."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if panning is None:
            smp.use_panning = False
        else:
            panning = self._check_range("panning", panning, 0, 127)
            self._check_v0_sample(instrument_idx, panning=panning, use_panning=True)
            smp.panning, smp.use_panning = panning, True
        self._on_mutation()

    def set_sample_fadeout(self, instrument_idx: int, sample_idx: int, fadeout: int) -> None:
        """Set how fast a released note of the sample fades out, 0-65535 (0: no fade)."""
        fadeout = self._check_range("fadeout", fadeout, 0, 0xFFFF)
        smp = self.get_sample(instrument_idx, sample_idx)
        self._check_v0_sample(instrument_idx, fadeout=fadeout)
        smp.fadeout = fadeout
        self._on_mutation()

    def set_sample_vibrato(self, instrument_idx: int, sample_idx: int, speed: int, depth: int, sweep: int = 0,
                           waveform: int = 0) -> None:
        """Set a sample's automatic vibrato: speed, depth and sweep 0-255, waveform 0 (sine), 1 (ramp down) or 2 (square)."""
        for what, value in (("vibrato speed", speed), ("vibrato depth", depth), ("vibrato sweep", sweep)):
            value = self._check_range(what, value, 0, 255)
        waveform = self._check_range("vibrato waveform", waveform, 0, 2)
        smp = self.get_sample(instrument_idx, sample_idx)
        self._check_v0_sample(instrument_idx, vibrato_speed=speed, vibrato_depth=depth, vibrato_sweep=sweep,
                              vibrato_type=waveform)
        smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_sweep, smp.vibrato_type = speed, depth, sweep, waveform
        self._on_mutation()

    def set_sample_rate(self, instrument_idx: int, sample_idx: int, rate: int) -> None:
        """Set the rate (Hz) at which ``C-4`` plays a sample (version 0 files: at most 65535)."""
        self._check_rate(rate)
        self.get_sample(instrument_idx, sample_idx).rate = rate
        self._on_mutation()

    def _check_rate(self, rate: int) -> None:
        self._check_range("sample rate (version 0 files: at most 65535)" if self._v0 else "sample rate", rate, 1,
                          0xFFFF if self._v0 else 0xFFFFFFFF)

    def get_sample_rate(self, instrument_idx: int, sample_idx: int) -> int:
        """Return the rate (Hz) at which ``C-4`` plays a sample."""
        return self.get_sample(instrument_idx, sample_idx).rate

    def get_sample_duration(self, instrument_idx: int, sample_idx: int, period: str | None = 'C-4') -> float:
        """Return how long a sample plays, in seconds, at the note ``period`` (loops not counted)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.rate <= 0:
            raise ValueError(f"Instrument {instrument_idx} sample {sample_idx} has no rate")
        return self._sample_seconds(smp, f"Instrument {instrument_idx} sample {sample_idx}", smp.rate, period, 'C-4')

    def set_sample_loop(self, instrument_idx: int, sample_idx: int, start: int, length: int,
                        loop_type: int | str = 'forward') -> None:
        """Set a sample's loop: ``start`` and ``length`` in frames; ``loop_type`` 'forward', 'pingpong' or 'none'.

        ``length`` 0 (or ``loop_type='none'``) turns the loop off.
        """
        self._check_loop_ints(start, length)
        kind = normalize_loop_type(loop_type)
        smp = self.get_sample(instrument_idx, sample_idx)
        if kind != Sample.LOOP_NONE and length > 0:
            limit = 0xFFFFFFFF // (2 if smp.is_16bit else 1)       # the file stores them in bytes
            if start > limit or length > limit:
                raise ValueError(f"Invalid loop ({start}, {length}): this sample's loop start and length are at "
                                 f"most {limit} frames.")
        if kind == Sample.LOOP_NONE or length <= 0:
            kind = Sample.LOOP_NONE
            smp.repeat_point = smp.repeat_len = 0
        else:
            smp.repeat_point, smp.repeat_len = max(0, start), max(0, length)
        smp.loop_type = kind
        self._on_mutation()

    def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                         resolved: bool = True) -> list[int]:
        """Return the samples the song's notes play, numbered across instruments as :meth:`iter_samples` does.

        A note plays the sample whose range holds it; an instrument number
        without a note counts every sample of the instrument.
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

        Each cell plays the effect its two columns and volume leave (see the
        module docstring): ``Fxx`` speed, ``7xx`` tempo (``700`` keeps it, but
        raises one below 32 to 32), ``Bxx`` jumps, ``Dxx`` breaks, ``E6x`` loops
        and ``EEx`` row delays (the leftmost of a row counts). Channels that are
        off still play their effects. A loop jumping back from a row with a row
        delay continues one row after its start. Orders naming a pattern the file
        does not have are skipped.
        """
        played: dict[int, list] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            rows = played.get(id(pat))
            if rows is None:
                rows = played[id(pat)] = self._played_rows(pat)
            return rows[row]

        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=list(self.patterns),
                           commands=commands, tick_duration=self.get_tick_duration,
                           speed=min(255, max(1, self.initial_speed)), tempo=min(255, max(4, self.initial_tempo)),
                           restart=self.restart_position, tempo_command=_tempo_command)

    @staticmethod
    def _played_rows(pat: Pattern) -> list[list[tuple[int, str, int]]]:
        rows: list[list[tuple[int, str, int]]] = [[] for _ in range(pat.n_rows)]
        stored = pat._stored_cells()
        if stored is not None:
            cells = ((ch, row, note) for ch, column in sorted(stored.items()) for row, note in column.items())
        else:
            cells = ((ch, row, note) for ch, column in enumerate(pat.data) for row, note in enumerate(column))
        for ch, row, note in cells:
            if note.effect or note.effect2:
                found = _timing_command(*_played(bool(note.volume), note.effect, note.effect2))
                if found is not None:
                    rows[row].append((ch, *found))
        for commands in rows:
            commands.sort(key=lambda item: item[0])
        return rows

    def _track_plan(self) -> tuple[list[bytes], list[tuple[int, list[int], bytes | None]], bool]:
        """The tracks to store, each pattern's ``(rows, track numbers, stored header)``, and whether every
        pattern still names its stored tracks."""
        tracks = self._tracks
        token = self._track_token
        n_channels = self.n_channels
        # Stored tracks by the cells they give, to store edited channels equal to one as it is.
        stored_tracks: dict[tuple, int] = {}
        for pat in self.patterns:
            stored: Any = getattr(pat, '_mdl_stored', None)   # the pattern as loaded
            if stored is None or stored[0] is not token:
                continue
            for ch, cells in stored[5].items():
                stored_tracks.setdefault(tuple(sorted(cells.items())), stored[3][ch])
        unchanged = len(self.patterns) == self._loaded_pattern_count() and n_channels == self._loaded_channels()
        numbering: dict[bytes, int] = {}
        new_tracks: list[bytes] = []
        layout = []
        for p_idx, pat in enumerate(self.patterns):
            self._check_rows(pat.n_rows)
            stored = getattr(pat, '_mdl_stored', None)
            own = stored is not None and stored[0] is token and stored[1] == pat.n_rows and stored[2] == n_channels
            unchanged = unchanged and own
            columns = self._column_keys(pat)
            refs: list[int] = []
            for ch in range(n_channels):
                cells = columns[ch]
                raw = None
                if own and stored[5].get(ch, {}) == cells:
                    ref = stored[3][ch] if ch < len(stored[3]) else 0
                    if ref and ref < len(tracks):
                        raw = tracks[ref]
                    elif ref:
                        unchanged = False                  # it named no stored track: now none
                elif cells:
                    unchanged = False
                    found = stored_tracks.get(tuple(sorted(cells.items())))
                    if found and _decode_track(tracks[found], pat.n_rows) == cells:
                        raw = tracks[found]
                    else:
                        raw = _encode_track(cells)
                    if len(raw) > 0xFFFF:
                        raise ValueError(f"Pattern {p_idx}, channel {ch}: the track takes {len(raw)} bytes "
                                         "(at most 65535).")
                else:
                    unchanged = unchanged and own and not (ch < len(stored[3]) and stored[3][ch])
                if raw is None:
                    refs.append(0)
                    continue
                number = numbering.get(raw)
                if number is None:
                    new_tracks.append(raw)
                    number = numbering[raw] = len(new_tracks)
                refs.append(number)
            if own and any(stored[3][n_channels:]):
                unchanged = False
            layout.append((pat.n_rows, refs, stored[4] if own else None))
        if len(new_tracks) > _MAX_TRACKS:
            raise ValueError(f"The patterns need {len(new_tracks)} distinct tracks; MDL files hold at most "
                             f"{_MAX_TRACKS}.")
        return new_tracks, layout, unchanged

    def _loaded_pattern_count(self) -> int:
        return self._mdl_loaded_patterns

    def _loaded_channels(self) -> int:
        return self._mdl_loaded_channels

    def _padded_pattern_names(self) -> tuple[str, ...]:
        """Each pattern's name ('' past the end of ``pattern_names``)."""
        return tuple(self.pattern_names[i] if i < len(self.pattern_names) else '' for i in range(len(self.patterns)))

    def _encode_patterns(self, plan) -> tuple[bytes, bytes, bytes | None]:
        """The PA and TR chunks (and PN for version 0 files)."""
        new_tracks, layout, unchanged = plan
        names = self._padded_pattern_names()
        n_channels = self.n_channels
        # A song whose last channels are off and empty would load with fewer: an empty track keeps them.
        keep_channels = _info_channels(self._channel_setup()) < n_channels and not any(
            len(refs) >= n_channels and refs[n_channels - 1] for _, refs, _ in layout)
        if (unchanged and not keep_channels and 'PA' in self._raw_tags() and 'TR' in self._raw_tags()
                and (self._v0 or tuple(names) == self._loaded_pattern_names)):
            return self._raw['PA'], self._raw['TR'], self._encode_pattern_names(names)
        if len(self.patterns) > self.MAX_PATTERNS:
            raise ValueError(f"MDL files hold at most {self.MAX_PATTERNS} patterns ({len(self.patterns)}).")
        if keep_channels:
            if not layout:
                raise ValueError(f"Channel {n_channels - 1} is off and the song has no patterns: an MDL file "
                                 "ends at the last channel that is on or holds notes.")
            new_tracks.append(b'')
            layout[0][1][n_channels - 1] = len(new_tracks)
        if len(new_tracks) > _MAX_TRACKS:
            raise ValueError(f"The patterns need {len(new_tracks)} distinct tracks (one of them the empty track "
                             f"that keeps the last channel); MDL files hold at most {_MAX_TRACKS}.")
        tr = bytearray(struct.pack('<H', len(new_tracks)))
        for raw in new_tracks:
            tr += struct.pack('<H', len(raw)) + raw
        pa = bytearray([len(self.patterns)])
        for p_idx, (n_rows, refs, header) in enumerate(layout):
            if self._v0:
                pa += struct.pack('<32H', *(refs + [0] * (32 - len(refs))))
                continue
            stored_name = header[2:18] if header is not None else None
            last = max((ch + 1 for ch, ref in enumerate(refs) if ref), default=0)
            pa += bytes([last, n_rows - 1]) + self._put_text(stored_name, names[p_idx], 16, 'Pattern name')
            pa += struct.pack(f'<{last}H', *refs[:last])
        return bytes(pa), bytes(tr), self._encode_pattern_names(names)
