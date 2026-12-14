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
  after it has one) is refused on save. Setting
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

import array
import copy
import functools
import struct
import sys
import warnings
from typing import Any, Iterator, Mapping, NamedTuple, TypeVar, cast

from . import _wav
from ._pcm_codec import le_pcm_bytes
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .effects import format_named_effect
from .instrument_memory import InstrumentMemoryMixin
from .playback import TimingSetup
from .song import Song, _Padding, _frames_to_load, _user_stacklevel
from .song import _decode_padded as _decode_text   # a space-padded text field
from .types import FileSource, FileTarget, Note, Pattern, Sample, normalize_loop_type
from .views import CellView, SampleView

__all__ = ['MDLEnvelope', 'MDLInstrument', 'MDLNote', 'MDLSample', 'MDLSong']

_MAGIC = b'DMDL'
_DEFAULT_VERSION = 0x11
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


def _first_chunk(data: bytes, tag: bytes) -> bytes | None:
    for chunk_tag, _, payload in _read_chunks(data)[0]:
        if chunk_tag == tag:
            return payload
    return None


def mdl_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a Digitrakker module (None if it is)."""
    if len(data) < 5 or data[:4] != _MAGIC:
        return "no 'DMDL' signature"
    if data[4] >= 0x20:
        return f"version byte {data[4]:#04x} (Digitrakker files are 0x00-0x1F)"
    info = _first_chunk(data, b'IN')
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

@functools.lru_cache(maxsize=1)
def _code_table() -> list[int]:
    """For every 16 bits ahead in the stream (the next bit lowest): ``bits << 8 | delta``, or 0 when the code
    is longer than 16 bits."""
    table = [0] * 65536
    for window in range(65536):
        if window & 2:
            value, bits = (window >> 2) & 7, 5
        else:
            pos = 2
            while pos < 16 and not (window >> pos) & 1:
                pos += 1
            if pos + 5 > 16:
                continue
            value, bits = (8 + 16 * (pos - 2) + ((window >> (pos + 1)) & 15)) & 0xFF, pos + 5
        if window & 1:
            value ^= 0xFF
        table[window] = bits << 8 | value
    return table


def _long_code(data: bytes, bitpos: int, total: int) -> tuple[int, int] | None:
    """``(bits, delta)`` of a code longer than 16 bits at ``bitpos``, or None if the data ends inside it."""
    if bitpos + 2 > total:
        return None
    sign = data[bitpos >> 3] >> (bitpos & 7) & 1
    pos = bitpos + 2                       # the second bit is 0: a long code
    zeros = 0
    while True:
        if pos >= total:
            return None
        byte = data[pos >> 3] >> (pos & 7)
        if byte:
            run = (byte & -byte).bit_length() - 1
            zeros += run
            pos += run
            break
        skipped = 8 - (pos & 7)
        zeros += skipped
        pos += skipped
        if not pos & 7:                    # whole zero bytes: skip them at once
            index = pos >> 3
            rest = data[index:total >> 3]
            nonzero = len(rest) - len(rest.lstrip(b'\x00'))
            zeros += 8 * nonzero
            pos += 8 * nonzero
    if pos + 5 > total:
        return None
    nibble = (data[(pos + 1) >> 3] | data[min((pos + 1 >> 3) + 1, len(data) - 1)] << 8) >> ((pos + 1) & 7) & 15
    value = (8 + 16 * zeros + nibble) & 0xFF
    if sign:
        value ^= 0xFF
    return pos + 5 - bitpos, value


def _unpack_sample(packed: bytes, frames: int, wide: bool) -> array.array:
    """Digitrakker's packed sample data: Huffman-coded byte deltas (16-bit: a raw low byte before each).

    The sample is ``frames`` long; when the data ends, the rest is silent.
    """
    out = array.array('h' if wide else 'b', bytes(frames * (2 if wide else 1)))
    if not frames:
        return out
    total = len(packed) * 8
    data = packed + bytes(8)
    words = array.array('I')
    if words.itemsize != 4:                # pragma: no cover - every platform nodmod runs on
        words = array.array('L')
    words.frombytes(data[:len(data) // 4 * 4])
    if sys.byteorder == 'big':
        words.byteswap()
    table = _code_table()
    bitpos = 0
    delta = 0
    lead = 8 if wide else 0
    for j in range(frames):
        k = bitpos >> 5
        window = (words[k] | words[k + 1] << 32) >> (bitpos & 31)
        entry = table[(window >> lead) & 0xFFFF]
        if entry:
            bits = lead + (entry >> 8)
            value = entry & 0xFF
        else:
            found = _long_code(data, bitpos + lead, total)
            if found is None:
                break
            bits, value = lead + found[0], found[1]
        if bitpos + bits > total:
            break
        bitpos += bits
        delta = (delta + value) & 0xFF
        if wide:
            word = (window & 0xFF) | delta << 8
            out[j] = word - 0x10000 if word & 0x8000 else word
        else:
            out[j] = delta - 0x100 if delta & 0x80 else delta
    return out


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


class MDLSong(InstrumentMemoryMixin, Song):
    """A Digitrakker module (``.mdl``). See the module docstring for the format."""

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

    def _all_samples(self) -> list:
        return [smp for inst in self.instruments for smp in inst.samples]

    @property
    def _v0(self) -> bool:
        return self.version < 0x10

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
        self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed
        self._on_mutation()

    def set_default_tempo(self, bpm: int) -> None:
        """Set the tempo (4-255 BPM) the song starts with."""
        self._check_range("tempo", bpm, 4, 255)
        self.initial_tempo = bpm
        self._on_mutation()

    def set_default_global_volume(self, volume: int) -> None:
        """Set the global volume (0-255) the song starts with."""
        self._check_range("global volume", volume, 0, 255)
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
        self._check_range("restart position", position, 0, self.MAX_ORDERS - 1)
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

    def _check_channel(self, channel: int) -> None:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")

    def set_n_channels(self, n: int) -> None:
        """Set the number of channels (1-32), adding empty channels or dropping the last ones."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n!r} (expected 1-{self.MAX_CHANNELS}).")
        old = self._n_channels
        for pat in self.patterns:
            if pat.n_channels < n:
                pat.data.extend([MDLNote() for _ in range(pat.n_rows)] for _ in range(n - pat.n_channels))
            else:
                del pat.data[n:]
            pat.n_channels = n
        for ch in range(min(old, n), 32):
            self._reset_channel(ch)
        self._n_channels = n
        self._on_mutation()

    def _reset_channel(self, ch: int) -> None:
        self.channel_names[ch] = ''
        self.channel_panning[ch] = 64
        self.channel_enabled[ch] = True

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
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        for settings in self._channel_settings_lists():
            settings.append(settings.pop(channel))   # the freed slot goes last, reset below
        self._reset_channel(31)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _channel_settings_lists(self) -> tuple[list[Any], ...]:
        """The per-channel settings (names, pannings, switches), 32 entries each."""
        return (self.channel_names, self.channel_panning, self.channel_enabled)

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for settings in self._channel_settings_lists():
            settings[ch1], settings[ch2] = settings[ch2], settings[ch1]

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [MDLNote() for _ in range(pat.n_rows)]
        self._on_mutation()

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
        self._check_range("channel panning", panning, 0, 127)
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
            if n_rows != 64:
                raise ValueError(f"Invalid MDL pattern row count {n_rows!r} (version 0 patterns have 64 rows).")
            return
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not self.MIN_ROWS <= n_rows <= self.MAX_ROWS:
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

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the row count (1-256) of the pattern at a sequence position; rows are cut or added at the end."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return                      # the rows it has: nothing changes, and a loaded pattern stays as stored
        for column in pat.data:
            del column[n_rows:]
            column.extend(MDLNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._on_mutation()

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[MDLNote() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    def _check_pattern_index(self, pattern_idx: int) -> None:
        if isinstance(pattern_idx, bool) or not isinstance(pattern_idx, int):
            raise TypeError(f"Invalid pattern index {pattern_idx!r} (expected an int).")
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Invalid pattern index {pattern_idx} ({self._patterns_text('expected')}).")

    def get_pattern_name(self, pattern_idx: int) -> str:
        """A pattern's name ('' if it has none)."""
        self._check_pattern_index(pattern_idx)
        return self.pattern_names[pattern_idx] if pattern_idx < len(self.pattern_names) else ''

    def set_pattern_name(self, pattern_idx: int, name: str) -> None:
        """Name a pattern (at most 16 characters)."""
        self._check_pattern_index(pattern_idx)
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
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < pat.n_rows:
            raise IndexError(f"Invalid row index {row!r} (expected 0-{pat.n_rows - 1}).")
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < pat.n_channels:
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
        self._check_cell_instrument(instrument_idx)
        effects = [None if text is None else self._column_effect(text, second)
                   for second, text in ((False, effect), (True, effect2))]
        if volume is not None:
            self._check_range("volume", volume, 0, 255)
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
        self._check_range("volume", volume, 1, 255)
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
        self._check_range("panning", panning, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'panning', panning >> 1, if_occupied)

    @_effect_helper
    def set_global_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                          *, if_occupied: str = 'replace'):
        """Set the global volume, 0-255 (``Cxx``)."""
        self._check_range("global volume", volume, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume', volume, if_occupied)

    @_effect_helper
    def set_global_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                *, if_occupied: str = 'replace'):
        """Slide the global volume up (positive, ``EAx``) or down (negative, ``EBx``), -15..15."""
        self._check_range("global volume slide", slide, -15, 15)
        name = 'global_volume_slide_up' if slide >= 0 else 'global_volume_slide_down'
        return self._write_named_effect(sequence_idx, channel, row, name, abs(slide), if_occupied)

    @_effect_helper
    def set_panning_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the panning right (positive, ``E2x``) or left (negative, ``E1x``), -15..15."""
        self._check_range("panning slide", slide, -15, 15)
        name = 'panning_slide_right' if slide >= 0 else 'panning_slide_left'
        return self._write_named_effect(sequence_idx, channel, row, name, abs(slide), if_occupied)

    @_effect_helper
    def set_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the volume up (positive, ``Gxx``) or down (negative, ``Hxx``) by ``slide`` (-15..15) per tick.

        Digitrakker's slides are four times finer: ``slide`` is written times 4.
        """
        self._check_range("volume slide", slide, -15, 15)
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
        self._check_range("sample offset", offset, 0, 0xFFF)
        cell = self.get_note_raw(sequence_idx, row, channel)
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
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if not 1 <= instrument_idx <= len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} (expected 1-{len(self.instruments)}).")
        return self.instruments[instrument_idx - 1]

    def list_instruments(self) -> list[MDLInstrument]:
        """Return the instruments in order."""
        return self.instruments

    def new_instrument(self, name: str = '') -> int:
        """Append an empty instrument (no samples) and return its 1-based index."""
        name = self._check_text(name, 32, 'Instrument name')
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"MDL files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = MDLInstrument()
        inst.name = name
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def remove_instrument(self, instrument_idx: int) -> None:
        """Empty an instrument (name and samples) without renumbering the others."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = MDLInstrument()
        self._on_mutation()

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

    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument, samples included, and return the copy's number."""
        return self.copy_instrument_from(self, instrument_idx)

    def copy_instrument_from(self, src: 'MDLSong', instrument_idx: int) -> int:
        """Append a copy of another MDL song's instrument (samples included); return its number here.

        The envelope tables its samples name are copied too, to free numbers when
        this song's tables differ.
        """
        self._check_same_format(src, 'copy_instrument_from')
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"MDL files hold at most {self.MAX_INSTRUMENTS} instruments.")
        inst = self._copied(src, src.get_instrument(instrument_idx))
        if src is not self:
            self._adopt_envelopes(src, inst.samples)
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def copy_instruments_from(self, src: 'MDLSong', instrument_indices: list[int]) -> dict[int, int]:
        """Append copies of several of another MDL song's instruments; return ``{source number: new number}``."""
        return {idx: self.copy_instrument_from(src, idx) for idx in instrument_indices}

    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Set an instrument's name (at most 32 characters)."""
        name = self._check_text(name, 32, 'Instrument name')
        self.get_instrument(instrument_idx).name = name
        self._on_mutation()

    def _local_sample(self, inst: MDLInstrument, sample_idx: int) -> int:
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise TypeError(f"Invalid sample index {sample_idx!r} (expected an int).")
        if not 1 <= sample_idx <= len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{len(inst.samples)}).")
        return sample_idx - 1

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
        if isinstance(note, int) and not isinstance(note, bool):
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
        smp.last_note = self._note_index(note)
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
        inst.samples[local].last_note = high
        self._on_mutation()

    # Envelopes ------------------------------------------------------------------------

    def _envelope_table(self, kind: str) -> dict[int, MDLEnvelope]:
        if kind not in _ENV_KINDS:
            raise ValueError(f"Invalid envelope {kind!r} (expected 'volume', 'panning' or 'pitch').")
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
            self._check_range("envelope number", number, 0, _MAX_ENVELOPES - 1)
            table[number] = env
            return number
        for existing, other in sorted(table.items()):
            if other == env:
                return existing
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
        nodes: list[tuple[int, int]] = []
        for point in points:
            tick, value = (point.frame, point.value) if hasattr(point, 'frame') else point
            self._check_range(f"{kind} envelope value", value, 0, 63)
            if isinstance(tick, bool) or not isinstance(tick, int):
                raise ValueError(f"Invalid {kind} envelope tick {tick!r} (expected an int).")
            if not nodes:
                if tick != 0:
                    raise ValueError("An MDL envelope starts at tick 0.")
            else:
                self._check_range("envelope tick step", tick - nodes[-1][0], 1, 255)
            nodes.append((tick, value))
        if len(nodes) > _ENV_POINTS:
            raise ValueError(f"An MDL envelope has at most {_ENV_POINTS} points (got {len(nodes)}).")
        env = MDLEnvelope()
        env.nodes = nodes
        if sustain is not None:
            self._check_range("sustain point", sustain, 0, max(0, len(nodes) - 1))
            env.sustain, env.sustain_point = True, sustain
        if loop is not None:
            first, last = loop
            self._check_range("loop start point", first, 0, max(0, len(nodes) - 1))
            self._check_range("loop end point", last, first, max(0, len(nodes) - 1))
            env.loop, env.loop_start, env.loop_end = True, first, last
        stored = self._store_envelope(kind, env, number)
        for smp in targets:
            setattr(smp, f"{kind}_envelope", stored)
            setattr(smp, f"{kind}_envelope_enabled", bool(enabled))
        self._on_mutation()
        return stored

    def set_volume_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                            loop: tuple[int, int] | None = None, enabled: bool = True,
                            sample_idx: int | None = None, number: int | None = None) -> int:
        """Shape the volume of the instrument's notes: up to 15 ``(tick, volume)`` points, volume 0-63.

        The envelope is a table of the song: an equal one is reused, else it is
        stored as the lowest free number (or as ``number``, replacing that table
        for every sample naming it). Every sample of the instrument names it, or
        sample ``sample_idx`` only. Returns the table number.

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

    def get_sample(self, instrument_idx: int, sample_idx: int) -> MDLSample:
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

    def add_sample(self, instrument_idx: int, sample: MDLSample) -> int:
        """Append a sample object to an instrument and return its number within it."""
        if not isinstance(sample, MDLSample):
            raise TypeError(f"Expected an MDLSample, got {type(sample).__name__}.")
        inst = self.get_instrument(instrument_idx)
        if len(inst.samples) >= self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"An MDL instrument holds at most {self.MAX_SAMPLES_PER_INSTRUMENT} samples.")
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
        if src is not self:
            self._adopt_envelopes(src, [smp])
        return self.add_sample(instrument_idx, smp)

    def copy_samples_from(self, src: 'MDLSong', src_instrument_idx: int, src_sample_indices: list[int],
                          instrument_idx: int) -> list[int]:
        """Append copies of several of another MDL song's samples to an instrument here; return their numbers."""
        return [self.copy_sample_from(src, src_instrument_idx, idx, instrument_idx) for idx in src_sample_indices]

    def load_sample(self, instrument_idx: int, fname: FileSource, name: str | None = None) -> int:
        """Load a WAV file as a new sample of an instrument and return its number within it.

        Stereo audio is mixed to mono, and 24- or 32-bit audio is reduced to 16
        bits. The rate is the WAV's, so ``C-4`` plays it at its pitch. The name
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
        if isinstance(sample_width, bool) or not isinstance(sample_width, int):
            raise TypeError(f"Invalid sample_width {sample_width!r} (expected an int).")
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (MDL: 1 or 2).")
        self._check_rate(rate)
        name = self._check_text(name, 32, 'Sample name')
        smp = MDLSample()
        smp.name = name
        self._set_pcm(smp, raw, sample_width)
        smp.rate = rate
        return self.add_sample(instrument_idx, smp)

    def save_sample(self, instrument_idx: int, sample_idx: int, fname: FileTarget, sample_rate: int | None = None,
                    force_sample_rate: int | None = None) -> None:
        """Save a sample as a WAV file (at its rate unless ``sample_rate`` is given)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if not len(smp.waveform):
            raise ValueError(f"Instrument {instrument_idx} sample {sample_idx} has no waveform data")
        audio = _wav.WavAudio(list(smp.waveform), 2 if smp.is_16bit else 1, 1, sample_rate or smp.rate or 8363)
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
        """Replace a sample's audio from a WAV path or an ``MDLSample``, keeping its slot and settings.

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
            smp.use_volume = False
        else:
            self._check_range("volume", volume, 0, 255)
            smp.volume, smp.use_volume = volume, True
        self._on_mutation()

    def set_sample_panning(self, instrument_idx: int, sample_idx: int, panning: int | None) -> None:
        """Give a sample a panning, 0 (left) to 127 (right), or None for the channel's."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if panning is None:
            smp.use_panning = False
        else:
            self._check_range("panning", panning, 0, 127)
            smp.panning, smp.use_panning = panning, True
        self._on_mutation()

    def set_sample_fadeout(self, instrument_idx: int, sample_idx: int, fadeout: int) -> None:
        """Set how fast a released note of the sample fades out, 0-65535 (0: no fade)."""
        self._check_range("fadeout", fadeout, 0, 0xFFFF)
        self.get_sample(instrument_idx, sample_idx).fadeout = fadeout
        self._on_mutation()

    def set_sample_vibrato(self, instrument_idx: int, sample_idx: int, speed: int, depth: int, sweep: int = 0,
                           waveform: int = 0) -> None:
        """Set a sample's automatic vibrato: speed, depth and sweep 0-255, waveform 0 (sine), 1 (ramp down) or 2 (square)."""
        for what, value in (("vibrato speed", speed), ("vibrato depth", depth), ("vibrato sweep", sweep)):
            self._check_range(what, value, 0, 255)
        self._check_range("vibrato waveform", waveform, 0, 2)
        smp = self.get_sample(instrument_idx, sample_idx)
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
        if smp.repeat_point < 0 or smp.repeat_point + smp.repeat_len > smp._frame_count():
            raise ValueError(f"Loop end {smp.repeat_point + smp.repeat_len} exceeds sample length "
                             f"{smp._frame_count()}.")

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
        end there; an empty loop, or one starting past the end, is turned off.
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")
        changed = False
        for smp in self._all_samples():
            if smp.loop_type == Sample.LOOP_NONE:
                continue
            frames = smp._frame_count()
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

    def _sample_changed(self, sample) -> None:
        if sample.loop_type == Sample.LOOP_NONE:
            sample.repeat_point = sample.repeat_len = 0

    def _volume_targets(self, sample, instrument) -> set:
        if instrument is not None:
            inst = self.get_instrument(instrument)
            return {(instrument, s + 1) for s in range(len(inst.samples))}
        if not (isinstance(sample, tuple) and len(sample) == 2):
            raise TypeError("MDL samples are (instrument, sample) pairs: give sample=(instrument, sample).")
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

        return TimingSetup(family='it', orders=list(self.pattern_seq), patterns=list(self.patterns),
                           commands=commands, tick_duration=self.get_tick_duration,
                           speed=min(255, max(1, self.initial_speed)), tempo=min(255, max(4, self.initial_tempo)),
                           restart=self.restart_position, tempo_slide_per_tick=self._SLIDE_TEMPO_PER_TICK,
                           loop_skips_delayed_row=True, tempo_command=_tempo_command)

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

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Digitrakker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = mdl_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a Digitrakker module: {problem}.")
        try:
            self._load_data(data)
        except (IndexError, struct.error, KeyError) as exc:      # a damaged file nodmod's checks missed
            raise NotImplementedError(f"Damaged Digitrakker module: {exc!r}.") from None
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        self.load_warnings = []
        self.version = self._loaded_version = data[4]
        chunks, self._trailer = _read_chunks(data)
        first: dict[bytes, bytes] = {}
        self._layout = []
        complete: set[bytes] = set()
        for tag, length, payload in chunks:
            if tag in _MODELLED and tag not in first:
                first[tag] = payload
                self._layout.append(tag)
                if len(payload) < length:
                    self.load_warnings.append(f"The {tag.decode('latin-1')} chunk is cut short by the end of the file.")
                else:
                    complete.add(tag)
            else:
                self._layout.append((tag, length, payload))
        if self._v0:          # chunks version 0 files do not have: kept as stored, not read
            self._layout = [(tag, len(first[tag]), first.pop(tag)) if tag in (b'II', b'VE', b'PE', b'FE') else tag
                            for tag in self._layout]
        else:
            self._layout = [(tag, len(first[tag]), first.pop(tag)) if tag == b'PN' else tag for tag in self._layout]
        self._raw = {tag.decode(): payload for tag, payload in first.items() if tag in complete}
        self._track_token = object()
        self._bank_token = object()
        self.artist = ''

        info = first[b'IN']
        self._read_info(info)
        message = first.get(b'ME')
        self.message = (message.split(b'\x00', 1)[0].decode('latin-1').replace('\r', '\n')
                        if message is not None else '')
        self._read_patterns(first.get(b'PA'), first.get(b'TR'), first.get(b'PN'))
        self._read_info_channels(info)
        for kind in _ENV_KINDS:
            self._read_envelopes(kind, first.get(_ENV_TAGS[kind]))
        padding = self._read_bank(first.get(b'IS'), first.get(b'SA'))
        if self._v0:
            self._instruments_from_bank(padding)
        else:
            self._read_instruments(first.get(b'II'), padding)
        self._loaded_pattern_names = self._padded_pattern_names()
        while self.pattern_names and not self.pattern_names[-1]:
            self.pattern_names.pop()
        self._loaded_states = {tag: self._chunk_state(tag) for tag in _MODELLED}
        self._mdl_loaded_patterns = len(self.patterns)
        self._mdl_loaded_channels = self._n_channels
        self._on_mutation()

    def _read_info(self, info: bytes) -> None:
        self.songname = _decode_text(info[:32])
        self.artist = _decode_text(info[32:52])
        n_orders, self.restart_position = struct.unpack_from('<2H', info, 52)
        self.global_volume, self.initial_speed, self.initial_tempo = info[56:59]
        self._setup_raw = bytes(info[59:91])
        if len(info) >= _INFO_SIZE + n_orders:
            self.pattern_seq = list(info[_INFO_SIZE:_INFO_SIZE + n_orders])
            self._names_at = _INFO_SIZE + n_orders
        else:
            self.load_warnings.append(f"The IN chunk is too short for its {n_orders} orders; the song has none.")
            self.pattern_seq = []
            self._names_at = _INFO_SIZE

    def _read_info_channels(self, info: bytes) -> None:
        """Channel settings and names (once the channel count is known)."""
        n_channels = self._n_channels
        at = self._names_at
        for ch in range(32):
            value = self._setup_raw[ch]
            self.channel_panning[ch] = value & 0x7F
            self.channel_enabled[ch] = not value & 0x80
            self.channel_names[ch] = _decode_text(info[at + 8 * ch:at + 8 * ch + 8])
            if ch >= n_channels:
                self._reset_channel(ch)        # past the song's channels: kept as stored, not modelled
        written = max(_info_channels(self._setup_raw), 0)
        self._raw['IN names'] = written
        self._raw['IN tail'] = bytes(info[at + 8 * written:])

    def _read_patterns(self, pa: bytes | None, tr: bytes | None, pn: bytes | None) -> None:
        tracks = [b'']
        if tr is not None and len(tr) >= 2:
            count = struct.unpack_from('<H', tr)[0]
            pos = 2
            for idx in range(count):
                length = struct.unpack_from('<H', _padded(tr[pos:pos + 2], 2))[0]
                tracks.append(tr[pos + 2:pos + 2 + length])
                pos += 2 + length
            self._raw['TR tail'] = tr[pos:]
        self._tracks = tracks
        records = []
        n_channels = _info_channels(self._setup_raw)
        if pa is not None and len(pa) >= 1:
            pos = 1
            for p_idx in range(pa[0]):
                if self._v0:
                    stored, n_rows, header = 32, 64, None
                else:
                    header = _padded(pa[pos:pos + 18], 18)
                    stored, n_rows = header[0], header[1] + 1
                    pos += 18
                refs = struct.unpack(f'<{stored}H', _padded(pa[pos:pos + 2 * stored], 2 * stored))
                pos += 2 * stored
                records.append((n_rows, refs, header))
                for ch, ref in enumerate(refs[:32]):
                    if ref:
                        n_channels = max(n_channels, ch + 1)
            self._raw['PA tail'] = pa[pos:]
        self._n_channels = n_channels = max(1, n_channels)
        decoded: dict[tuple[int, int], dict] = {}
        self.patterns = []
        self.pattern_names = []
        for p_idx, (n_rows, refs, header) in enumerate(records):
            keys: dict[int, dict] = {}
            for ch, ref in enumerate(refs[:n_channels]):
                if not ref or ref >= len(tracks):
                    continue
                cells = decoded.get((ref, n_rows))
                if cells is None:
                    cells = decoded[(ref, n_rows)] = _decode_track(tracks[ref], n_rows)
                if cells:
                    keys[ch] = cells
            grid = {ch: {row: MDLNote(key[1], key[0], key[3], key[4], key[2]) for row, key in cells.items()}
                    for ch, cells in keys.items()}
            pat = Pattern._from_cells(n_rows, n_channels, MDLNote, grid)
            pat._mdl_stored = (self._track_token, n_rows, n_channels, refs, header, keys)
            self.patterns.append(pat)
            if header is not None:
                self.pattern_names.append(_decode_text(header[2:18]))
        if self._v0 and pn is not None:
            self.pattern_names = [_decode_text(pn[16 * i:16 * i + 16]) for i in range(len(self.patterns))]
        if not self.patterns:
            self.load_warnings.append("The file stores no patterns.")

    def _read_envelopes(self, kind: str, raw: bytes | None) -> None:
        table: dict[int, MDLEnvelope] = {}
        records: dict[int, bytes] = {}
        if raw is not None and len(raw) >= 1:
            for idx in range(raw[0]):
                record = raw[1 + _ENV_SIZE * idx:1 + _ENV_SIZE * (idx + 1)]
                if len(record) < _ENV_SIZE or record[0] > 63:
                    continue
                env = MDLEnvelope()
                tick = -record[1]
                for n in range(_ENV_POINTS):
                    x, y = record[1 + 2 * n], record[2 + 2 * n]
                    if not x:
                        break
                    tick += x
                    env.nodes.append((tick, y))
                flags, loop = record[31], record[32]
                env.sustain_point, env.sustain, env.loop = flags & 0x0F, bool(flags & 0x10), bool(flags & 0x20)
                env.loop_start, env.loop_end = loop & 0x0F, loop >> 4
                table[record[0]] = env
                records[record[0]] = bytes(record)
        setattr(self, f"{kind}_envelopes", table)
        self._raw[f'{kind} records'] = {number: (records[number], env._fields()) for number, env in table.items()}

    def _read_bank(self, info: bytes | None, data: bytes | None) -> _Padding:
        """The IS records and their data, in file order (the data follows in the same order). Returns the
        load's budget (see ``_Padding``), for the samples the instruments make of them."""
        self._bank = []
        width = 57 if self._v0 else 59
        pos = 1
        sa = data or b''
        padding = _Padding(len(info or b'') + len(sa))     # (silent frames, cut short or not stored, count too)
        cursor = 0
        if info is not None and len(info) >= 1:
            for idx in range(info[0]):
                if pos >= len(info) or info[pos] == 0 or pos + 57 > len(info):
                    break
                header = info[pos:pos + width]
                record = _padded(header, width)
                number = record[0]
                if self._v0:
                    rate = struct.unpack_from('<H', record, 41)[0]
                    at = 43
                else:
                    rate = struct.unpack_from('<I', record, 41)[0]
                    at = 45
                length, loop_start, loop_length = struct.unpack_from('<3I', record, at)
                volume, flags = record[at + 12], record[at + 13]
                pos += width
                wide = bool(flags & 1)
                packed = bool(flags & 0x0C)
                frames = min(length // 2 if wide else length, 0x10000000)
                left = len(sa) - cursor
                taken = b''
                what = f"Sample {number}"
                if data is None:
                    if frames:
                        self.load_warnings.append(f"{what} has no data (the file has no SA chunk); it is silent.")
                        frames = _frames_to_load(frames, 0, 2 if wide else 1, padding)
                elif packed:
                    frames = min(frames, left * 8)
                    if frames and left >= 8:
                        size = struct.unpack_from('<I', sa, cursor)[0]
                        if size >= 4:
                            taken = sa[cursor:cursor + 4 + size]
                            if len(taken) < 4 + size:
                                self.load_warnings.append(f"{what} is cut short by the end of the file; the rest "
                                                          "is silent.")
                            # A frame takes at least 5 bits (16-bit data: 13); a longer sample than its data
                            # can hold keeps only those frames.
                            held = -(-(len(taken) - 4) * 8 // (13 if wide else 5))
                            kept = _frames_to_load(frames, held * (2 if wide else 1), 2 if wide else 1, padding)
                            if kept < frames:
                                self.load_warnings.append(f"{what} claims {frames} frames, more than its packed "
                                                          f"data can hold; {kept} are loaded.")
                                frames = kept
                        else:
                            # Digitrakker stores packed data in whole 4-byte words: a smaller size is read as
                            # no data, and the next sample's data starts where this one's would.
                            self.load_warnings.append(f"{what}'s packed data claims {size} bytes (less than 4); "
                                                      "it is silent, and the next sample's data starts at its "
                                                      "size field.")
                            frames = _frames_to_load(frames, 0, 2 if wide else 1, padding)
                    elif frames:
                        self.load_warnings.append(f"{what} has no packed data; it is silent.")
                elif frames:
                    step = 2 if wide else 1
                    kept = _frames_to_load(frames, left, step, padding)
                    if kept < frames:
                        self.load_warnings.append(f"{what} claims {frames} frames, but the file ends after {kept}; "
                                                  "only those are loaded.")
                        frames = kept
                    taken = sa[cursor:cursor + frames * step]
                    if len(taken) < frames * step:
                        self.load_warnings.append(f"{what} is cut short by the end of the file; the rest is silent.")
                cursor += len(taken)
                looped = loop_length != 0
                if looped:
                    first = loop_start // 2 if wide else loop_start
                    end = (loop_start + loop_length) // 2 if wide else loop_start + loop_length
                    loop = (Sample.LOOP_PINGPONG if flags & 2 else Sample.LOOP_FORWARD, first, end - first)
                    if loop[2] <= 0:
                        loop = (Sample.LOOP_NONE, 0, 0)
                else:
                    loop = (Sample.LOOP_NONE, 0, 0)
                fields = (_decode_text(record[1:33]), _decode_text(record[33:41]), rate, wide) + loop
                self._bank.append(_BankEntry(bytes(header), number, fields, volume, bytes(taken), frames, wide,
                                             packed and bool(taken)))
        self._raw['IS tail'] = info[pos:] if info is not None else b''
        self._raw['SA tail'] = sa[cursor:]
        self._raw['IS complete'] = all(len(entry.header) == width for entry in self._bank)
        return padding

    def _sample_from_bank(self, ref: int | None, number: int, padding: _Padding | None = None) -> MDLSample:
        """A sample holding stored sample ``ref``'s bank part (None: none). With ``padding``, a stored sample
        that other samples hold too counts against the load's budget (see ``_Padding``): each decodes a
        waveform of its own."""
        smp = MDLSample()
        smp._mdl_ref = (self._bank_token, ref, number)
        if ref is None:
            return smp
        entry = self._bank[ref]
        (smp.name, smp.filename, smp.rate, smp.is_16bit, smp.loop_type, smp.repeat_point,
         smp.repeat_len) = entry.fields
        if entry.frames and padding is not None:
            padding.claim_stored(ref, entry.frames * (2 if entry.wide else 1))
        if entry.frames:
            smp._pending = (_decode_bank_data, (entry.data, entry.frames, entry.wide, entry.packed), entry.frames)
        else:
            smp.waveform = array.array('h' if entry.wide else 'b')
        return smp

    def _bank_numbers(self) -> dict[int, int]:
        """Each stored sample number's entry (the last one with that number)."""
        return {entry.number: idx for idx, entry in enumerate(self._bank)}

    def _instruments_from_bank(self, padding: _Padding | None = None) -> None:
        """Version 0: each stored sample ``n`` is instrument ``n``, one sample covering every note."""
        numbers = self._bank_numbers()
        self.instruments = [MDLInstrument() for _ in range(max(numbers, default=0))]
        for number, ref in numbers.items():
            smp = self._sample_from_bank(ref, number, padding)
            smp.volume = self._bank[ref].volume
            self.instruments[number - 1].samples.append(smp)
        self._bank_unused = frozenset(set(range(len(self._bank))) - set(numbers.values()))
        self._raw['II records'] = {}

    def _read_instruments(self, raw: bytes | None, padding: _Padding | None = None) -> None:
        numbers = self._bank_numbers()
        top = max(numbers, default=0)
        self.instruments = []
        records: dict[int, tuple] = {}
        used: set[int] = set()
        pos = 1
        if raw is not None and len(raw) >= 1:
            for _ in range(raw[0]):
                if pos + 2 > len(raw):
                    break
                number, n_samples = raw[pos], raw[pos + 1]
                size = 34 + _RANGE_SIZE * n_samples
                if number == 0 or pos + size > len(raw):
                    pos += size
                    continue
                record = bytes(raw[pos:pos + size])
                pos += size
                inst = MDLInstrument()
                inst.name = _decode_text(record[2:34])
                for k in range(n_samples):
                    rng = record[34 + _RANGE_SIZE * k:34 + _RANGE_SIZE * (k + 1)]
                    ref = numbers.get(rng[0]) if 1 <= rng[0] <= top else None
                    smp = self._sample_from_bank(ref, rng[0], padding)
                    self._apply_range(smp, rng)
                    inst.samples.append(smp)
                while len(self.instruments) < number:
                    self.instruments.append(MDLInstrument())
                self.instruments[number - 1] = inst
                records[number] = (record, self._instrument_state(inst))
        for inst in self.instruments:
            for smp in inst.samples:
                if smp._mdl_ref[1] is not None:
                    used.add(smp._mdl_ref[1])
        self._bank_unused = frozenset(set(range(len(self._bank))) - used)
        self._raw['II records'] = records
        self._raw['II tail'] = raw[pos:] if raw is not None else b''

    @staticmethod
    def _apply_range(smp: MDLSample, rng: bytes) -> None:
        smp.last_note, smp.volume = rng[1], rng[2]
        flags = rng[3]
        smp.volume_envelope, smp.use_volume, smp.volume_envelope_enabled = flags & 0x3F, bool(flags & 0x40), bool(flags & 0x80)
        smp.panning = rng[4]
        flags = rng[5]
        smp.panning_envelope, smp.use_panning, smp.panning_envelope_enabled = flags & 0x3F, bool(flags & 0x40), bool(flags & 0x80)
        smp.fadeout = struct.unpack_from('<H', rng, 6)[0]
        smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_sweep, smp.vibrato_type = rng[8:12]
        flags = rng[13]
        smp.pitch_envelope, smp.pitch_envelope_enabled = flags & 0x3F, bool(flags & 0x80)
        smp._mdl_range = bytes(rng)

    # Saving ---------------------------------------------------------------------------

    def _instrument_state(self, inst: MDLInstrument) -> tuple:
        return (inst.name, tuple((smp._range_fields(), getattr(smp, '_mdl_ref', (None, None, 0))[2])
                                 for smp in inst.samples))

    def _channel_setup(self) -> bytes:
        """The IN chunk's 32 channel bytes: panning, and bit 7 for a channel that is off (or past the song's)."""
        out = bytearray(self._setup_raw)
        for ch in range(32):
            if ch < self.n_channels:
                self._check_range(f"Channel {ch} panning", self.channel_panning[ch], 0, 127)
                out[ch] = self.channel_panning[ch] | (0 if self.channel_enabled[ch] else 0x80)
            else:
                out[ch] |= 0x80
        return bytes(out)

    def _chunk_state(self, tag: bytes):
        """What a modelled chunk holds, compared with its state when loaded (to keep its stored bytes)."""
        if tag == b'IN':
            return (self.songname, self.artist, tuple(self.pattern_seq), self.restart_position, self.global_volume,
                    self.initial_speed, self.initial_tempo, self._channel_setup(), self.n_channels,
                    tuple(self.channel_names[:self.n_channels]))
        if tag == b'ME':
            return self.message
        if tag == b'PN':
            return self._padded_pattern_names()
        if tag in (b'VE', b'PE', b'FE'):
            kind = next(k for k, t in _ENV_TAGS.items() if t == tag)
            return tuple(sorted((n, env._fields()) for n, env in self._envelope_table(kind).items()))
        if tag == b'II':
            return tuple(self._instrument_state(inst) for inst in self.instruments)
        return None

    def _put_text(self, stored: bytes | None, text: str, size: int, what: str) -> bytes:
        """A text field: its stored bytes while they still read as ``text``, else ``text`` padded with spaces."""
        if stored is not None and len(stored) == size and _decode_text(stored) == text:
            return stored
        raw = text.encode('latin-1', errors='replace')
        if raw.count(b'?') > text.count('?'):
            warnings.warn(f"{what} {text!r} has characters MDL files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if len(raw) > size:
            raise ValueError(f"{what} {text!r} is longer than {size} characters.")
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        return raw.ljust(size, b' ')

    def _encode_info(self, n_orders: int) -> bytes:
        stored = self._raw.get('IN')
        if stored is not None and self._loaded_states and self._chunk_state(b'IN') == self._loaded_states[b'IN']:
            return stored
        for what, value, lo, hi in (("global volume", self.global_volume, 0, 255),
                                    ("speed", self.initial_speed, 0, 255),
                                    ("tempo", self.initial_tempo, 0, 255),
                                    ("restart position", self.restart_position, 0, 0xFFFF)):
            self._check_range(what, value, lo, hi)
        base = _padded(stored or b'', _INFO_SIZE)
        out = bytearray()
        out += self._put_text(base[:32] if stored else None, self.songname, 32, 'Song name')
        out += self._put_text(base[32:52] if stored else None, self.artist, 20, 'Composer name')
        setup = self._channel_setup()
        out += struct.pack('<2H', n_orders, self.restart_position)
        out += bytes([self.global_volume, self.initial_speed, self.initial_tempo]) + setup
        out += bytes(self.pattern_seq)
        written = max(_info_channels(setup),
                      max((ch + 1 for ch in range(self.n_channels) if self.channel_names[ch]), default=0))
        at = self._names_at
        for ch in range(written):
            old = stored[at + 8 * ch:at + 8 * ch + 8] if stored is not None else None
            name = self.channel_names[ch] if ch < self.n_channels else ''
            out += self._put_text(old, name, 8, 'Channel name')
        return bytes(out)

    def _encode_message(self) -> bytes:
        stored = self._raw.get('ME')
        if stored is not None and self._loaded_states and self.message == self._loaded_states[b'ME']:
            return stored
        raw = self.message.replace('\r\n', '\n').replace('\n', '\r').encode('latin-1', errors='replace')
        if raw.count(b'?') > self.message.count('?'):
            warnings.warn("The song message has characters MDL files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        return raw + b'\x00'

    @staticmethod
    def _column_keys(pat: Pattern) -> list[dict[int, tuple]]:
        """Each channel's non-empty cells as ``{row: key}``."""
        stored = cast('Mapping[int, Mapping[int, MDLNote]] | None', pat._stored_cells())   # MDL cells
        columns: list[dict[int, tuple]] = [{} for _ in range(pat.n_channels)]
        if stored is not None:
            for ch, rows in stored.items():
                if ch < pat.n_channels:
                    columns[ch] = {row: key for row, note in rows.items() if (key := _cell_key(note)) != _EMPTY_CELL}
            return columns
        for ch, column in enumerate(cast('list[list[MDLNote]]', pat.data)):
            columns[ch] = {row: key for row, note in enumerate(column) if (key := _cell_key(note)) != _EMPTY_CELL}
        return columns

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

    def _encode_pattern_names(self, names: tuple[str, ...]) -> bytes | None:
        """The PN chunk of a version 0 file (its stored bytes while the names are unchanged); None for 1.x."""
        if not self._v0:
            return None
        stored = self._raw.get('PN')
        if (self._loaded_states and self._chunk_state(b'PN') == self._loaded_states.get(b'PN')
                and (stored is not None or b'PN' not in self._layout)):
            return stored                    # None: the file had no PN chunk, and still needs none
        return b''.join(self._put_text(stored[16 * i:16 * i + 16] if stored else None, name, 16, 'Pattern name')
                        for i, name in enumerate(names))

    def _raw_tags(self) -> set[str]:
        return {key for key in self._raw if isinstance(key, str) and len(key) == 2}

    @staticmethod
    def _encode_envelope(number: int, env: MDLEnvelope, stored: bytes | None) -> bytes:
        nodes = env.nodes
        if len(nodes) > _ENV_POINTS:
            raise ValueError(f"Envelope {number} has {len(nodes)} points (at most {_ENV_POINTS}).")
        out = bytearray([number])
        previous = None
        for tick, value in nodes:
            if previous is None:
                step = stored[1] if stored is not None and stored[1] else 1
            else:
                step = tick - previous
                if not 1 <= step <= 255:
                    raise ValueError(f"Envelope {number}: points are 1-255 ticks apart.")
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
                raise ValueError(f"Envelope {number}: a point's value is stored in a byte, 0-255 (Digitrakker's "
                                 "values are 0-63).")
            out += bytes([step, value])
            previous = tick
        out += bytes(2 * (_ENV_POINTS - len(nodes)))
        reserved = stored[31] & 0xC0 if stored is not None else 0
        for what, value in (("sustain point", env.sustain_point), ("loop start", env.loop_start),
                            ("loop end", env.loop_end)):
            if not 0 <= value <= 14:
                raise ValueError(f"Envelope {number}: the {what} is 0-14.")
        out.append(reserved | env.sustain_point | (0x10 if env.sustain else 0) | (0x20 if env.loop else 0))
        out.append(env.loop_start | env.loop_end << 4)
        return bytes(out)

    def _encode_envelopes(self, kind: str) -> bytes:
        tag = _ENV_TAGS[kind]
        stored = self._raw.get(tag.decode())
        if stored is not None and self._loaded_states and self._chunk_state(tag) == self._loaded_states[tag]:
            return stored
        table = self._envelope_table(kind)
        records = self._raw.get(f'{kind} records', {})
        out = bytearray([len(table)])
        for number, env in sorted(table.items()):
            if not 0 <= number < _MAX_ENVELOPES:
                raise ValueError(f"Invalid {kind} envelope number {number} (0-63).")
            old = records.get(number)
            if old is not None and old[1] == env._fields():
                out += old[0]
            else:
                out += self._encode_envelope(number, env, old[0] if old is not None else None)
        return bytes(out)

    def _bank_unchanged(self, smp: MDLSample, entry: _BankEntry) -> bool:
        if smp._bank_fields() != entry.fields:
            return False
        if self._v0 and smp.volume != entry.volume:
            return False
        pending = smp.__dict__.get('_pending')
        if pending is not None:
            return pending[1][0] is entry.data and pending[2] == entry.frames
        wave = smp.waveform
        return (wave.typecode == ('h' if entry.wide else 'b') and len(wave) == entry.frames
                and wave == _decode_bank_data(entry.data, entry.frames, entry.wide, entry.packed)[0])

    def _bank_plan(self) -> tuple[list[tuple[bytes, bytes]], dict[int, int], bool]:
        """The stored samples to save (IS record, SA data), each sample's stored number (by ``id``), and whether
        the stored samples are unchanged.

        A sample whose bank part is unchanged keeps naming its stored sample; a
        changed one rewrites it if no other sample uses it, else adds one (in
        version 0 files the stored number is the instrument's); stored samples
        no sample uses any more are dropped (those unused when loaded are kept).
        """
        bank = self._bank
        v0 = self._v0
        plan = []
        for inst_idx, inst in enumerate(self.instruments, start=1):
            if v0 and len(inst.samples) > 1:
                raise ValueError(f"Instrument {inst_idx} has {len(inst.samples)} samples; version 0 MDL files "
                                 "play one sample per number.")
            for smp in inst.samples:
                token, ref, number = getattr(smp, '_mdl_ref', (None, None, 0))
                mine = token is self._bank_token
                if mine and ref is not None and (not v0 or bank[ref].number == inst_idx) \
                        and self._bank_unchanged(smp, bank[ref]):
                    plan.append((smp, inst_idx, 'kept', ref))
                elif mine and ref is None and not v0 and self._is_unstored(smp):
                    plan.append((smp, inst_idx, 'none', number))
                else:
                    plan.append((smp, inst_idx, 'changed', ref if mine else None))
        kept = {ref for _, _, kind, ref in plan if kind == 'kept'}
        rewritten: dict[int, MDLSample] = {}
        added: list[tuple[MDLSample, int]] = []
        for smp, inst_idx, kind, ref in plan:
            if kind != 'changed':
                continue
            if ref is not None and ref not in kept and ref not in rewritten and (not v0 or bank[ref].number == inst_idx):
                rewritten[ref] = smp
            else:
                added.append((smp, inst_idx))
        survivors = [j for j in range(len(bank)) if j in self._bank_unused or j in kept or j in rewritten]
        taken = {bank[j].number for j in survivors}
        top = self._bank_top
        taken |= {number for _, _, kind, number in plan if kind == 'none' and 1 <= number <= top}
        numbers: dict[int, int] = {}
        entries: list[tuple[bytes, bytes]] = []
        for j in survivors:
            if j in rewritten:
                smp = rewritten[j]
                entries.append(self._encode_bank_entry(smp, bank[j].number, bank[j]))
                numbers[id(smp)] = bank[j].number
            else:
                entries.append((bank[j].header, bank[j].data))
        free = (n for n in range(1, 256) if n not in taken)
        for smp, inst_idx in added:
            number = inst_idx if v0 else next(free, None)
            if number is None or number > 255:
                raise ValueError(f"The samples need more than {self.MAX_STORED_SAMPLES} stored samples, the most an "
                                 "MDL file holds.")
            entries.append(self._encode_bank_entry(smp, number, None))
            numbers[id(smp)] = number
        new_top = max([bank[j].number for j in survivors] + list(numbers.values()), default=0)
        for smp, inst_idx, kind, ref in plan:
            if kind == 'kept':
                numbers[id(smp)] = bank[ref].number
            elif kind == 'none':
                # A sample naming no stored sample keeps its number while that still names none.
                numbers[id(smp)] = ref if 1 <= ref <= top or ref > new_top else 0
        if len(entries) > self.MAX_STORED_SAMPLES:
            raise ValueError(f"The samples need {len(entries)} stored samples; MDL files hold at most "
                             f"{self.MAX_STORED_SAMPLES}.")
        unchanged = not rewritten and not added and len(survivors) == len(bank)
        return entries, numbers, unchanged

    def _encode_bank_entry(self, smp: MDLSample, number: int, old: _BankEntry | None) -> tuple[bytes, bytes]:
        where = f"Sample {smp.name!r}" if smp.name else f"Stored sample {number}"
        wave = smp.waveform
        if len(wave) and smp.is_16bit != (wave.typecode == 'h'):
            raise ValueError(f"{where}: is_16bit does not match its waveform's sample width.")
        width = 2 if smp.is_16bit else 1
        data = le_pcm_bytes(wave) if len(wave) else b''
        name, filename, rate, wide, loop_type, start, length = smp._bank_fields()
        if self._v0:
            self._check_range(f"{where} rate", rate, 0, 0xFFFF)
        else:
            self._check_range(f"{where} rate", rate, 0, 0xFFFFFFFF)
        if loop_type == Sample.LOOP_NONE:
            loop = (0, 0)
        else:
            loop = (start * width, length * width)
            self._check_range(f"{where} loop start", start, 0, 0xFFFFFFFF // width)
            self._check_range(f"{where} loop length", length, 0, 0xFFFFFFFF // width)
        base = old.header if old is not None else None
        header_size = 57 if self._v0 else 59
        record = bytearray([number])
        record += self._put_text(base[1:33] if base else None, name, 32, 'Sample name')
        record += self._put_text(base[33:41] if base else None, filename, 8, 'Sample file name')
        record += struct.pack('<H' if self._v0 else '<I', rate)
        record += struct.pack('<3I', len(data), *loop)
        volume = smp.volume if self._v0 else (old.volume if old is not None else 0)
        self._check_range(f"{where} volume", volume, 0, 255)
        flags = (base[header_size - 1] & 0xF0) if base and len(base) == header_size else 0
        flags |= (1 if smp.is_16bit else 0) | (2 if loop_type == Sample.LOOP_PINGPONG else 0)
        record += bytes([volume, flags])
        return bytes(record), data

    def _encode_instruments(self, numbers: dict[int, int]) -> bytes:
        stored = self._raw.get('II')
        records = self._raw.get('II records', {})
        state = self._chunk_state(b'II')
        refs_same = all(numbers.get(id(smp), 0) == getattr(smp, '_mdl_ref', (None, None, 0))[2]
                        and getattr(smp, '_mdl_ref', (None,))[0] is self._bank_token
                        for inst in self.instruments for smp in inst.samples)
        if stored is not None and refs_same and self._loaded_states and state == self._loaded_states[b'II']:
            return stored
        out = bytearray()
        count = 0
        for number, inst in enumerate(self.instruments, start=1):
            if inst._is_blank() and number not in records and number < len(self.instruments):
                continue                 # a gap: it loads as a blank instrument (the last one is stored)
            if len(inst.samples) > self.MAX_SAMPLES_PER_INSTRUMENT:
                raise ValueError(f"Instrument {number} has {len(inst.samples)} samples (at most "
                                 f"{self.MAX_SAMPLES_PER_INSTRUMENT}).")
            old = records.get(number)
            same_refs = all(numbers.get(id(smp), 0) == getattr(smp, '_mdl_ref', (None, None, 0))[2]
                            and getattr(smp, '_mdl_ref', (None,))[0] is self._bank_token for smp in inst.samples)
            if old is not None and same_refs and old[1] == self._instrument_state(inst):
                out += old[0]
            else:
                out += bytes([number, len(inst.samples)])
                out += self._put_text(old[0][2:34] if old else None, inst.name, 32, 'Instrument name')
                for smp in inst.samples:
                    out += self._encode_range(smp, numbers.get(id(smp), 0), number)
            count += 1
        return bytes([count]) + bytes(out)

    def _encode_range(self, smp: MDLSample, number: int, inst_idx: int) -> bytes:
        where = f"Instrument {inst_idx} sample"
        for what, value, hi in (("last note", smp.last_note, 255), ("volume", smp.volume, 255),
                                ("panning", smp.panning, 255), ("fadeout", smp.fadeout, 0xFFFF),
                                ("vibrato speed", smp.vibrato_speed, 255), ("vibrato depth", smp.vibrato_depth, 255),
                                ("vibrato sweep", smp.vibrato_sweep, 255), ("vibrato type", smp.vibrato_type, 255),
                                ("volume envelope", smp.volume_envelope, 63),
                                ("panning envelope", smp.panning_envelope, 63),
                                ("pitch envelope", smp.pitch_envelope, 63)):
            self._check_range(f"{where} {what}", value, 0, hi)
        stored = getattr(smp, '_mdl_range', None) or bytes(_RANGE_SIZE)
        out = bytearray(stored)
        out[0], out[1], out[2] = number, smp.last_note, smp.volume
        out[3] = smp.volume_envelope | (0x40 if smp.use_volume else 0) | (0x80 if smp.volume_envelope_enabled else 0)
        out[4] = smp.panning
        out[5] = smp.panning_envelope | (0x40 if smp.use_panning else 0) | (0x80 if smp.panning_envelope_enabled else 0)
        struct.pack_into('<H', out, 6, smp.fadeout)
        out[8:12] = bytes([smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_sweep, smp.vibrato_type])
        out[13] = smp.pitch_envelope | (stored[13] & 0x40) | (0x80 if smp.pitch_envelope_enabled else 0)
        return bytes(out)

    def _check_v0(self) -> None:
        """Refuse what a version 0 file cannot hold."""
        default = MDLSample()
        if self.instruments and not self.instruments[-1].samples:
            # Instrument n is stored sample n: the file holds no trace of empty instruments past the last sample.
            first = len(self.instruments)
            while first > 1 and not self.instruments[first - 2].samples:
                first -= 1
            which = f"Instrument {first} has" if first == len(self.instruments) else \
                f"Instruments {first}-{len(self.instruments)} have"
            raise ValueError(f"{which} no sample; version 0 MDL files store only samples (instrument n is sample "
                             "n), so empty instruments after the last sample would be lost. Give them a sample, "
                             "or remove them (remove_unused_instruments removes those no note names).")
        for number, inst in enumerate(self.instruments, start=1):
            if inst.name:
                raise ValueError(f"Instrument {number} has a name; version 0 MDL files have no instruments.")
            for smp in inst.samples:
                fields, expected = list(smp._range_fields()), list(default._range_fields())
                fields[1] = expected[1]                      # the volume: stored with the sample
                if fields != expected:
                    raise ValueError(f"Instrument {number}'s sample has settings version 0 MDL files cannot store "
                                     "(note range, panning, fade-out, vibrato or envelopes); only its volume.")
        if any(self._envelope_table(kind) for kind in _ENV_KINDS):
            raise ValueError("Version 0 MDL files have no envelopes.")

    def _converted(self) -> 'MDLSong':
        """A copy that keeps nothing as stored, to save as another format version (0.x / 1.x) than loaded."""
        song = self.copy()
        song._raw = {}
        song._loaded_states = None
        song._loaded_version = song.version
        song._track_token = object()
        song._bank_token = object()
        song._bank, song._bank_unused = [], frozenset()
        song._layout = [entry for entry in song._layout if isinstance(entry, tuple) and entry[0] not in _MODELLED]
        for pat in song.patterns:
            pat._mdl_stored = None
        return song

    def _build_file(self) -> bytes:
        if not 1 <= self.n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {self.n_channels} (MDL supports 1-{self.MAX_CHANNELS}).")
        self._check_range("format version", self.version, 0, 0x1F)
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"MDL files hold at most {self.MAX_INSTRUMENTS} instruments.")
        if len(self.pattern_seq) > 0xFFFF:
            raise ValueError(f"MDL order lists hold at most 65535 orders ({len(self.pattern_seq)} given).")
        self._check_saved_orders(255)
        if self._v0:
            self._check_v0()
        if self._loaded_states is not None and self.version >> 4 != self._loaded_version >> 4:
            return self._converted()._build_file()
        self._non_ascii = False
        track_plan = self._track_plan()
        bank, numbers, bank_unchanged = self._bank_plan()
        payloads: dict[bytes, bytes | None] = {}
        payloads[b'IN'] = self._encode_info(len(self.pattern_seq))
        payloads[b'ME'] = self._encode_message() if self.message or 'ME' in self._raw or b'ME' in self._layout else None
        pa, tr, pn = self._encode_patterns(track_plan)
        payloads[b'PA'], payloads[b'TR'], payloads[b'PN'] = pa, tr, pn
        if not self._v0:
            payloads[b'II'] = self._encode_instruments(numbers)
            for kind in _ENV_KINDS:
                tag = _ENV_TAGS[kind]
                wanted = self._envelope_table(kind) or tag in self._layout
                payloads[tag] = self._encode_envelopes(kind) if wanted else None
        no_sa = b'SA' not in self._layout and not any(data for _, data in bank)     # (a damaged file)
        if bank_unchanged and 'IS' in self._raw and ('SA' in self._raw or no_sa) and self._raw.get('IS complete'):
            payloads[b'IS'], payloads[b'SA'] = self._raw['IS'], self._raw.get('SA')
        else:
            payloads[b'IS'] = (bytes([len(bank)]) + b''.join(header for header, _ in bank)
                               + self._raw.get('IS tail', b''))
            payloads[b'SA'] = b''.join(data for _, data in bank) + self._raw.get('SA tail', b'')
        if not bank and b'IS' not in self._layout:
            payloads[b'IS'] = payloads[b'SA'] = None
        order = _ORDER_V0 if self._v0 else _ORDER_V1
        layout = [entry for entry in self._layout if not isinstance(entry, bytes) or entry in order]
        present = {entry for entry in layout if isinstance(entry, bytes)}
        for tag in order:
            if tag in present or payloads.get(tag) is None:
                continue
            later = [i for i, entry in enumerate(layout) if isinstance(entry, bytes) and order.index(entry) > order.index(tag)]
            layout.insert(later[0] if later else len(layout), tag)
        out = bytearray(_MAGIC + bytes([self.version]))
        for idx, entry in enumerate(layout):
            if isinstance(entry, tuple):
                tag, length, payload = entry
                if idx < len(layout) - 1 or self._trailer:
                    length = len(payload)    # a chunk cut short by the end of the file: no longer last
                out += tag + struct.pack('<I', length) + payload
                continue
            payload = payloads.get(entry)
            if payload is None:
                payload = b'\x00' if entry in (b'VE', b'PE', b'FE', b'II', b'IS') else b''
            out += entry + struct.pack('<I', len(payload)) + payload
        if self._non_ascii:
            warnings.warn("Digitrakker shows text in code page 437: characters outside ASCII are saved as their "
                          "Latin-1 bytes and may look different there.", UserWarning, stacklevel=_user_stacklevel())
        return bytes(out + self._trailer)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as a Digitrakker module (unchanged parts keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        """
        if validate_samples:
            self.validate_samples()
        data = self._build_file()
        if verbose:
            print(f'Saving {self._module_label(fname)}... ', end='', flush=True)
        self._write_module(fname, data)
        if verbose:
            print('done.')
