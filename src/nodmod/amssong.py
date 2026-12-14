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

import array
import copy
import functools
import itertools
import struct
import sys
import warnings
from typing import Any, Iterator, Mapping, NamedTuple, TypeVar, cast

from . import _wav
from ._pcm_codec import le_pcm_bytes
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .instrument_memory import InstrumentMemoryMixin
from .playback import TimingSetup
from .song import Song, _Padding, _frames_to_load, _user_stacklevel
from .types import FileSource, FileTarget, Note, Pattern, Sample, normalize_loop_type
from .views import CellView, SampleView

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


def _v1_header_problem(data: bytes) -> str | None:
    if len(data) < 18:
        return "the file is too short for an Extreme's Tracker header"
    if data[8] != 1:
        return f"format version {data[8]}.{data[7]:02d} (Extreme's Tracker files are 1.x)"
    n_samples, n_patterns, n_orders, extra = data[10], *struct.unpack_from('<HH', data, 11), \
        struct.unpack_from('<H', data, 16)[0]
    need = 18 + extra + 3 + n_samples * (1 + _V1_SAMPLE_HEADER) + n_orders * 2 + n_patterns * 4
    if len(data) < need:
        return f"the file ends after {len(data)} bytes; its header needs at least {need}"
    return None


def _v2_header_problem(data: bytes) -> str | None:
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
    if len(data) < need:
        return f"the file ends after {len(data)} bytes; its header needs at least {need}"
    return None


def ams_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not an AMS module (Extreme's Tracker 1.x or Velvet Studio 2.x), or None if its header is valid."""
    if data[:7] == _V1_MAGIC:
        return _v1_header_problem(data)
    if data[:7] == _V2_MAGIC:
        return _v2_header_problem(data)
    return "no 'Extreme' or 'AMShdr' signature"


# Packed samples ------------------------------------------------------------------------------------
# Velvet Studio packs sample data in three steps, undone here in reverse: byte deltas, then the bits
# spread over bit planes (the first plane holds every byte's top bit, and so on), then runs of a byte
# written as the pack character, a count and the byte.

_ROTATE_LEFT = [bytes(((b << s) | (b >> (8 - s))) & 0xFF for b in range(256)) for s in range(8)]
_BIT_SPREAD = [bytes((b >> (7 - i)) & 1 for i in range(8)) for b in range(256)]
_DELTA_STEP = bytes(((-b) & 0xFF) if b <= 0x80 else b & 0x7F for b in range(256))
_LOW_BYTES = slice(0, None, 8) if sys.byteorder == 'little' else slice(7, None, 8)


def _unrun(src: bytes, n: int, mark: int) -> bytes:
    """Expand the runs: ``mark, count, byte`` is ``count`` bytes (``mark, 0`` and a last ``mark`` are the mark)."""
    out = bytearray()
    i, size = 0, len(src)
    needle = bytes([mark])
    while i < size and len(out) < n:
        at = src.find(needle, i)
        if at < 0:
            out += src[i:i + n - len(out)]
            break
        out += src[i:min(at, i + n - len(out))]
        if len(out) >= n:
            break
        i = at + 1
        if i >= size:
            out.append(mark)
            break
        count = min(src[i], n - len(out))
        i += 1
        if i < size and count:
            out += src[i:i + 1] * count
            i += 1
        else:
            out.append(mark)
    return bytes(out)


def _unpack(src: bytes, n: int, mark: int) -> bytes:
    """``n`` bytes of sample data from Velvet Studio's packed form (silent where the packed data ends)."""
    temp = _unrun(src, n, mark)
    used = len(temp)
    if not used:
        return bytes(n)
    # Byte i starts at plane (8 * i) // n; its bits are read starting that many places further on.
    rotated = bytearray(temp)
    for shift in range(1, 8):
        start, end = -(-shift * n // 8), min(used, -(-(shift + 1) * n // 8))
        if start >= used:
            break
        if start < end:
            rotated[start:end] = temp[start:end].translate(_ROTATE_LEFT[shift])
    bits = int.from_bytes(rotated, 'big')
    total = used * 8
    planes = 0
    for plane in range(-(-total // n)):
        lo = plane * n
        width = min(total, lo + n) - lo
        chunk = (bits >> (total - lo - width)) & ((1 << width) - 1)
        size = -(-width // 8)
        spread = b''.join(map(_BIT_SPREAD.__getitem__, (chunk << (size * 8 - width)).to_bytes(size, 'big')))
        planes |= int.from_bytes(spread[:width], 'big') << (8 * (n - width) + 7 - plane)
    data = planes.to_bytes(n, 'big')
    sums = array.array('q', itertools.accumulate(data[:used].translate(_DELTA_STEP)))
    return sums.tobytes()[_LOW_BYTES] + data[used:]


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
    """A pattern as loaded: its bytes, and each cell's, to save unchanged parts as they were."""

    token: object
    data: bytes            # the rows as stored
    n_rows: int
    n_channels: int
    keys: dict             # {channel: {row: cell key}} of the cells shown
    cells: dict            # {(channel, row): (cell key, flags bits, stored bytes after the flags byte)}
    commands: dict         # {(channel, row): every stored command of the cell, for the timing}
    header: int            # Velvet Studio: the pattern's channels / commands byte
    name: bytes            # Velvet Studio: the stored name (with its length byte)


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


class AMSSong(InstrumentMemoryMixin, Song):
    """A Velvet Studio (2.x) or Extreme's Tracker (1.x) module (``.ams``). See the module docstring."""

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
        self._placeholders: list[Pattern] = []   # the empty patterns standing for those the file lacks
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

    def _all_samples(self) -> list:
        return [smp for inst in self.instruments for smp in inst.samples]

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
        self._check_range("speed", speed, 1, 255)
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
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not 32 <= bpm < 256:
            raise ValueError(f"Invalid tempo {bpm!r} (expected 32-255).")
        if self.version >= 0x202:
            if round(bpm * 256) > 0xFFFF:
                raise ValueError(f"Invalid tempo {bpm!r} (expected 32 to 255.996, in 1/256 BPM steps).")
        elif bpm != int(bpm) and not self._v1:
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
                pat.data.extend([AMSNote() for _ in range(pat.n_rows)] for _ in range(n - pat.n_channels))
            else:
                del pat.data[n:]
            pat.n_channels = n
        for ch in range(min(old, n), 32):
            self.channel_names[ch] = ''
        self._n_channels = n
        self._on_mutation()

    def add_channel(self, count: int = 1) -> None:
        """Append ``count`` empty channels."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        self.set_n_channels(self.n_channels + count)

    def remove_channel(self, channel: int) -> None:
        """Delete a channel from every pattern; later channels (and their names) move one place left."""
        self._check_channel(channel)
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self.channel_names.pop(channel)
        self.channel_names.append('')
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        self.channel_names[ch1], self.channel_names[ch2] = self.channel_names[ch2], self.channel_names[ch1]

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [AMSNote() for _ in range(pat.n_rows)]
        self._on_mutation()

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
            if n_rows != 64:
                raise ValueError(f"Invalid AMS pattern row count {n_rows!r} (Extreme's Tracker patterns have 64 "
                                 "rows).")
            return
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not self.MIN_ROWS <= n_rows <= self.MAX_ROWS:
            raise ValueError(f"Invalid AMS pattern row count {n_rows!r} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")

    def _check_copied_pattern(self, pat, src_pattern_idx: int) -> None:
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

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the row count (1-256) of the pattern at a sequence position; rows are cut or added at the end."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return                      # the rows it has: nothing changes, and a loaded pattern stays as stored
        for column in pat.data:
            del column[n_rows:]
            column.extend(AMSNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._on_mutation()

    def _on_mutation(self) -> None:
        # A placeholder for a missing pattern that was written into is a pattern of the song's own from then
        # on, played even once cleared again.
        if getattr(self, '_placeholders', None):
            self._placeholders = [pat for pat in self._placeholders if self._still_empty(pat)]
        super()._on_mutation()

    @property
    def _missing_patterns(self) -> frozenset[int]:
        """The patterns standing for those the file lacks (not played) while they are still empty 64-row ones."""
        if not self._placeholders:
            return frozenset()
        ids = {id(pat) for pat in self._placeholders}
        return frozenset(idx for idx, pat in enumerate(self.patterns) if id(pat) in ids and self._still_empty(pat))

    @staticmethod
    def _still_empty(pat: Pattern) -> bool:
        if pat.n_rows != 64:
            return False
        cells = pat._stored_cells()
        if cells is not None:
            return not any(note for column in cells.values() for note in column.values() if not note.is_empty())
        return all(note.is_empty() for column in pat.data for note in column)

    def remove_all_patterns(self, sequence_only: bool) -> None:
        """Clear the order list; with ``sequence_only=False`` remove the patterns (and their names) too."""
        super().remove_all_patterns(sequence_only)
        if not sequence_only:
            self.pattern_names = []

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[AMSNote() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    def _check_pattern_idx(self, pattern_idx: int) -> None:
        if isinstance(pattern_idx, bool) or not isinstance(pattern_idx, int):
            raise TypeError(f"Invalid pattern index {pattern_idx!r} (expected an int).")
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Invalid pattern index {pattern_idx} ({self._patterns_text('expected')}).")

    def get_pattern_name(self, pattern_idx: int) -> str:
        """A pattern's name ('' if it has none)."""
        self._check_pattern_idx(pattern_idx)
        return self.pattern_names[pattern_idx] if pattern_idx < len(self.pattern_names) else ''

    def set_pattern_name(self, pattern_idx: int, name: str) -> None:
        """Name a pattern (at most 10 characters).

        A pattern standing for one a Velvet Studio file lacks (empty and not
        played) cannot be named: the file stores a name with its pattern, and
        orders naming a stored pattern play it. Written into, it is a pattern of
        the song's own, played, and can be named.
        """
        self._check_pattern_idx(pattern_idx)
        name = self._check_text(name, 10, 'Pattern name')
        if name and pattern_idx in self._missing_patterns:
            raise ValueError(f"Pattern {pattern_idx} stands for one the file lacks (not played): its name would be "
                             "stored with it, and the pattern played. Write into it first.")
        self.pattern_names.extend([''] * (pattern_idx + 1 - len(self.pattern_names)))
        self.pattern_names[pattern_idx] = name

    def _cell(self, sequence_idx: int, channel: int, row: int) -> AMSNote:
        pat = self._get_sequence_pattern(sequence_idx)
        for what, value in (("channel", channel), ("row", row)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Invalid {what} index {value!r} (expected an int).")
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
        self._check_cell_instrument(instrument_idx)
        given = [None if text is None else self._canonical_effect(text) for text in (effect, effect2, effect3, effect4)]
        if volume is not None:
            self._check_range("volume", volume, -1, 63)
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
        self._check_range("volume", volume, 0, 127)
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
            self._check_range("volume", value, 0, 63)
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
        self._check_range("pattern break row", row_target, 0, 255)
        if row_target < 64:
            return self._write_named_effect(sequence_idx, channel, row, 'pattern_break', row_target, if_occupied)
        self._refuse_v1("breaks to rows past 63")
        return self._write_named_effect(sequence_idx, channel, row, 'long_pattern_break', row_target, if_occupied)

    @_effect_helper
    def set_global_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                          *, if_occupied: str = 'replace'):
        """Set the global volume, 0-127 (``2Cxx``)."""
        self._check_range("global volume", volume, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume', volume, if_occupied)

    @_effect_helper
    def set_channel_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                           *, if_occupied: str = 'replace'):
        """Set the channel volume, 0-127 (``1Cxx``)."""
        self._check_range("channel volume", volume, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'channel_volume', volume, if_occupied)

    # Instruments ----------------------------------------------------------------------

    def get_instrument(self, instrument_idx: int) -> AMSInstrument:
        """Return the instrument at a 1-based index."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if not 1 <= instrument_idx <= len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} (expected 1-{len(self.instruments)}).")
        return self.instruments[instrument_idx - 1]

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

    def remove_instrument(self, instrument_idx: int) -> None:
        """Empty an instrument (name and samples) without renumbering the others."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = AMSInstrument()
        self._on_mutation()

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

    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument, samples included, and return the copy's number."""
        return self.copy_instrument_from(self, instrument_idx)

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
        """Append copies of several of another AMS song's instruments; return ``{source number: new number}``."""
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
        self._check_range("fadeout", fadeout, 0, 0xFFF)
        inst = self.get_instrument(instrument_idx)
        if fadeout:
            self._refuse_v1("fade-outs")
        inst.fadeout = fadeout
        self._on_mutation()

    def set_instrument_vibrato_amplify(self, instrument_idx: int, amplify: int) -> None:
        """Scale the vibrato envelope's depth by 1, 2, 4 or 8 (``amplify`` 0-3)."""
        self._check_range("vibrato amplification", amplify, 0, 3)
        inst = self.get_instrument(instrument_idx)
        if amplify:
            self._refuse_v1("vibrato envelopes")
        inst.vibrato_amplify = amplify
        self._on_mutation()

    def _local_sample(self, inst: AMSInstrument, sample_idx: int) -> int:
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise TypeError(f"Invalid sample index {sample_idx!r} (expected an int).")
        if not 1 <= sample_idx <= len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{len(inst.samples)}).")
        return sample_idx - 1

    def _map_index(self, note: str | int) -> int:
        """The note map entry of a note (``'C-0'`` is 0) or of a 0-based map index (0-119)."""
        if isinstance(note, int) and not isinstance(note, bool):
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
        top = _ENV_TOP[kind]
        nodes: list[tuple[int, int]] = []
        for point in points:
            tick, value = (point.frame, point.value) if hasattr(point, 'frame') else point
            self._check_range(f"{kind} envelope value", value, 0, top)
            if isinstance(tick, bool) or not isinstance(tick, int):
                raise ValueError(f"Invalid envelope tick {tick!r} (expected an int).")
            if nodes:
                self._check_range("envelope tick step", tick - nodes[-1][0], 1, 511)
            else:
                self._check_range("first envelope tick", tick, 0, 511)
            nodes.append((tick, value))
        if len(nodes) > self.MAX_ENVELOPE_POINTS:
            raise ValueError(f"An AMS envelope has at most {self.MAX_ENVELOPE_POINTS} points (got {len(nodes)}).")
        if enabled and len(nodes) < 2:
            raise ValueError("An enabled envelope needs at least 2 points.")
        if not nodes and (sustain is not None or loop is not None):
            raise ValueError("An envelope without points has no sustain or loop point.")
        if curves is None:
            curves = [0] * len(nodes)
        curves = list(curves)
        if len(curves) != len(nodes):
            raise ValueError(f"Give one curve per point ({len(nodes)}), not {len(curves)}.")
        for curve in curves:
            self._check_range("envelope curve", curve, 0, 2)
        env = AMSEnvelope()
        env.nodes, env.curves, env.enabled = nodes, curves, bool(enabled)
        if sustain is not None:
            self._check_range("sustain point", sustain, 0, len(nodes) - 1)
            env.sustain, env.sustain_point = True, sustain
        if loop is not None:
            first, last = loop
            self._check_range("loop start point", first, 0, len(nodes) - 1)
            self._check_range("loop end point", last, first, len(nodes) - 1)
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
        if kind not in _ENV_KINDS:
            raise ValueError(f"Invalid envelope {kind!r} (expected 'volume', 'panning' or 'vibrato').")
        setattr(self.get_instrument(instrument_idx), f"{kind}_envelope", AMSEnvelope())
        self._on_mutation()

    # Samples --------------------------------------------------------------------------

    def get_sample(self, instrument_idx: int, sample_idx: int) -> AMSSample:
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
                    yield SampleView(sample_idx=flat, name=smp.name, length=length, finetune=smp.finetune,
                                     volume=smp.volume, loop_start=smp.repeat_point, loop_length=smp.repeat_len,
                                     instrument_idx=inst_idx, instrument_sample_idx=local)
                flat += 1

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
        """Append copies of several of another AMS song's samples to an instrument here; return their numbers."""
        return [self.copy_sample_from(src, src_instrument_idx, idx, instrument_idx) for idx in src_sample_indices]

    def _check_v1_sample(self, smp: AMSSample, what: str) -> None:
        if not self._v1:
            return
        if smp.relative_note or smp.reverse or (smp.loop_type == Sample.LOOP_PINGPONG and smp.repeat_len > 0):
            raise ValueError(f"{what} has settings Extreme's Tracker 1.x files cannot store (a relative note, a "
                             "ping-pong loop or reversed playback).")

    def load_sample(self, instrument_idx: int, fname: FileSource, name: str | None = None) -> int:
        """Load a WAV file as a new sample of an instrument and return its number within it.

        Stereo audio is mixed to mono, and 24- or 32-bit audio is reduced to 16
        bits. The rate is the WAV's (at most 65535 Hz), so ``C-4`` plays it at its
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
        if isinstance(sample_width, bool) or not isinstance(sample_width, int):
            raise TypeError(f"Invalid sample_width {sample_width!r} (expected an int).")
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (AMS: 1 or 2).")
        self._check_range("sample rate", rate, 1, 0xFFFF)
        name = self._check_text(name, 22, 'Sample name')
        self._check_room(self.get_instrument(instrument_idx))
        smp = AMSSample()
        smp.name = name
        self._set_pcm(smp, raw, sample_width)
        smp.rate = smp.sampled_rate = rate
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
        """Replace a sample's audio from a WAV path or an ``AMSSample``, keeping its slot and settings.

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
        self._check_range("volume", volume, 0, 127)
        self.get_sample(instrument_idx, sample_idx).volume = volume
        self._on_mutation()

    def set_sample_panning(self, instrument_idx: int, sample_idx: int, panning: int | None) -> None:
        """Give a sample a panning, 1 (left) to 15 (right; 8 is the centre), or None (0) for the channel's."""
        if panning is None:
            panning = 0
        self._check_range("panning", panning, 0, 15)
        self.get_sample(instrument_idx, sample_idx).panning = panning
        self._on_mutation()

    def set_sample_finetune(self, instrument_idx: int, sample_idx: int, finetune: int) -> None:
        """Set a sample's finetune, -8..7 (eighths of a semitone; stored as ProTracker's 0-15)."""
        self._check_range("finetune", finetune, -8, 7)
        self.get_sample(instrument_idx, sample_idx).finetune = finetune & 0x0F
        self._on_mutation()

    def set_sample_relative_note(self, instrument_idx: int, sample_idx: int, semitones: int) -> None:
        """Transpose a sample by ``semitones`` (-128..127; Velvet Studio only)."""
        self._check_range("relative note", semitones, -128, 127)
        smp = self.get_sample(instrument_idx, sample_idx)
        if semitones:
            self._refuse_v1("relative notes")
        smp.relative_note = semitones
        self._on_mutation()

    def set_sample_rate(self, instrument_idx: int, sample_idx: int, rate: int) -> None:
        """Set the rate (Hz, 1-65535) at which ``C-4`` plays a sample."""
        self._check_range("sample rate", rate, 1, 0xFFFF)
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
            raise TypeError("AMS samples are (instrument, sample) pairs: give sample=(instrument, sample).")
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
        return TimingSetup(family='it', orders=list(self.pattern_seq), patterns=patterns,
                           commands=commands, tick_duration=self.get_tick_duration,
                           speed=min(255, max(1, self.initial_speed)), tempo=tempo,
                           tempo_slide_per_tick=self._SLIDE_TEMPO_PER_TICK, loop_skips_delayed_row=True,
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
            key = _cell_key(note)
            if keys.get(ch, {}).get(row) == key:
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
        texts = [getattr(note, column) for column in _EFFECTS]
        while texts and not texts[-1]:
            texts.pop()
        out.extend((int(text[:2], 16), int(text[2:], 16)) if text else (0, 0) for text in texts)
        return out

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Velvet Studio or Extreme's Tracker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = ams_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not an AMS module: {problem}.")
        try:
            self._load_data(data)
        except (IndexError, struct.error, KeyError, ValueError) as exc:     # a damaged file nodmod's checks missed
            raise NotImplementedError(f"Damaged AMS module: {exc}.") from None
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        self.load_warnings = []
        self._token = _Token()
        self._stored = {}
        self._placeholders = []
        self.artist = ''
        self.message = ''
        self.linear_slides = False
        self.channel_names = [''] * 32
        self.instruments = []
        self.initial_speed, self.initial_tempo = 6, 125
        self._hidden: list[str] = []
        if data[:7] == _V1_MAGIC:
            self._load_v1(data)
        else:
            self._load_v2(data)
        self._loaded_version = self.version
        while self.pattern_names and not self.pattern_names[-1]:
            self.pattern_names.pop()             # names past the last one given are empty anyway
        if self._hidden:
            self.load_warnings.append(
                "Some cells hold more than nodmod shows (" + ', '.join(sorted(set(self._hidden)))
                + "); they are saved as stored while their pattern is unchanged.")
        del self._hidden
        self._on_mutation()

    def _load_v1(self, data: bytes) -> None:
        r = _Reader(data, 7)
        low, high, config, n_samples = r.take(4)
        n_patterns, n_orders = r.u16(), r.u16()
        midi = r.u8()
        extra = r.take(r.u16())
        self.version = high << 8 | low
        headers = [r.take(_V1_SAMPLE_HEADER) for _ in range(n_samples)]
        name_raw = r.pascal()
        self.songname = _decode_text(name_raw[1:])
        sample_names = [r.pascal() for _ in range(n_samples)]
        n_channels = (config & 0x1F) + 1
        channel_raw = [r.pascal() for _ in range(n_channels)]
        pattern_raw = [r.pascal() for _ in range(n_patterns)]
        description = r.take(r.u16())
        self.pattern_seq = [r.u16() for _ in range(n_orders)]
        self._n_channels = n_channels
        for ch, raw in enumerate(channel_raw):
            self.channel_names[ch] = _decode_text(raw[1:])
        self.pattern_names = [_decode_text(raw[1:]) for raw in pattern_raw]
        self.message = self._decode_message(description, 1)
        self._stored.update(v1_head=(config, midi, extra), name=name_raw, channels=channel_raw,
                            pattern_names=pattern_raw, description=(description, self.message))
        self.patterns = []
        for p_idx in range(n_patterns):
            if r.left() < 4:
                self.load_warnings.append(f"The file ends before pattern {p_idx}; the missing patterns are empty.")
                self.patterns.append(self._new_pattern(64))
                continue
            size = r.u32()
            chunk = data[r.pos:r.pos + size]
            r.pos += len(chunk)
            if len(chunk) < size:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the file.")
            self.patterns.append(self._read_pattern(chunk, 64, 0, b'', p_idx))
        for idx, header in enumerate(headers):
            length, loop_start, loop_end = struct.unpack_from('<3I', header)
            pan_finetune, rate, volume, flags = header[12], struct.unpack_from('<H', header, 13)[0], header[15], header[16]
            smp = AMSSample()
            smp.name = _decode_text(sample_names[idx][1:])
            smp.panning, smp.finetune = pan_finetune >> 4, pan_finetune & 0x0F
            smp.rate = smp.sampled_rate = rate
            smp.volume = volume
            smp.is_16bit = bool(flags & 0x84)
            stored = self._read_sample_data(r, length, smp.is_16bit, flags & 3, f"Sample {idx + 1}")
            self._attach(smp, stored, smp.is_16bit, r.padding)
            looped = min(loop_start, length) < min(loop_end, length)
            if looped:
                smp.loop_type = Sample.LOOP_FORWARD
                smp.repeat_point = min(loop_start, length)
                smp.repeat_len = min(loop_end, length) - smp.repeat_point
            smp._ams_header = (self._token, sample_names[idx] + header, smp._header_fields(), length, flags & 3)
            inst = AMSInstrument()
            inst.samples.append(smp)
            self.instruments.append(inst)
        self._stored['trailer'] = data[r.pos:]

    def _load_v2(self, data: bytes) -> None:
        r = _Reader(data, 7)
        name_raw = r.pascal()
        self.songname = _decode_text(name_raw[1:])
        low, high, n_instruments = r.take(3)
        n_patterns, n_orders = r.u16(), r.u16()
        self.version = high << 8 | low
        if low >= 2:
            tempo, speed = r.u16(), r.u8()
            defaults = r.take(3)
            flags = r.u16()
            value = max(tempo, 32 << 8)
            self.initial_tempo = value >> 8 if not value & 0xFF else value / 256
        else:
            tempo, speed, flags = r.take(3)
            defaults = b''
            self.initial_tempo = max(tempo, 32)
        self.initial_speed = max(speed, 1)
        self.linear_slides = bool(flags & 0x40)
        self._stored.update(name=name_raw, tempo=(tempo, self.initial_tempo), speed=(speed, self.initial_speed),
                            defaults=defaults, flags=flags)
        shadows = []
        for idx in range(n_instruments):
            inst, shadow = self._read_instrument(r, low, idx + 1)
            self.instruments.append(inst)
            shadows.append(shadow)
        composer_raw = r.pascal()
        self.artist = _decode_text(composer_raw[1:])
        channel_raw = [r.pascal() for _ in range(32)]
        for ch, raw in enumerate(channel_raw):
            self.channel_names[ch] = _decode_text(raw[1:])
        head = r.take(11)
        packed_len, unpacked_len = struct.unpack_from('<II', head)
        text = r.take(packed_len - 11) if packed_len > 11 else b''
        self.message = self._decode_message(text, 2)
        self._stored.update(composer=composer_raw, channels=channel_raw, description=(head + text, self.message))
        self.pattern_seq = [r.u16() for _ in range(n_orders)]
        self.patterns, self.pattern_names = [], []
        missing: list[Pattern] = []
        used_channels = 1
        for p_idx in range(n_patterns):
            if r.left() < 4:
                if not missing:
                    self.load_warnings.append(f"The file ends before pattern {p_idx}; the orders naming the "
                                              "missing patterns are skipped, and saving keeps them skipped while "
                                              "those patterns stay empty.")
                missing.append(self._new_pattern(64))
                self.patterns.append(missing[-1])
                self.pattern_names.append('')
                continue
            size = r.u32()
            chunk = data[r.pos:r.pos + size]
            r.pos += len(chunk)
            if len(chunk) < size:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the file.")
            n_rows = (chunk[0] + 1) if chunk else 1
            header = chunk[1] if len(chunk) > 1 else 0
            name_len = chunk[2] if len(chunk) > 2 else 0
            name = chunk[2:3 + name_len]
            self.pattern_names.append(_decode_text(name[1:]))
            if len(name) != 1 + name_len:
                name = b''                        # cut short: its length byte would claim the rows saved after it
            pat = self._read_pattern(chunk[3 + name_len:], n_rows, header, name, p_idx)
            self.patterns.append(pat)
            used_channels = max(used_channels, (header & 0x1F) + 1, pat.n_channels)
        self._placeholders = missing
        self._n_channels = used_channels
        for pat in self.patterns:
            pat.n_channels = used_channels
        for idx, inst in enumerate(self.instruments):
            if shadows[idx]:
                continue
            for local, smp in enumerate(inst.samples):
                length, flags = smp.__dict__.pop('_ams_length'), smp.__dict__.pop('_ams_flags')
                stored = self._read_sample_data(r, length, bool(flags & 4), flags & 3,
                                                f"Instrument {idx + 1} sample {local + 1}")
                self._attach(smp, stored, bool(flags & 4), r.padding)
                self._finish_sample(smp, length, flags)
        for idx, inst in enumerate(self.instruments):
            if not shadows[idx]:
                continue
            inst._ams_shadow = (self._token, shadows[idx])
            source = self.instruments[shadows[idx] - 1] if shadows[idx] <= len(self.instruments) else None
            for local, smp in enumerate(inst.samples):
                length, flags = smp.__dict__.pop('_ams_length'), smp.__dict__.pop('_ams_flags')
                ref = None
                if source is not None and not shadows[shadows[idx] - 1] and local < len(source.samples):
                    ref = source.samples[local].__dict__.get('_ams_ref', (None, None))[1]
                self._attach(smp, ref, bool(ref.wide) if ref is not None else bool(flags & 4), r.padding)
                self._finish_sample(smp, length, flags)
        self._stored['trailer'] = data[r.pos:]

    def _read_instrument(self, r: _Reader, low: int, number: int) -> tuple[AMSInstrument, int]:
        start = r.pos
        inst = AMSInstrument()
        name_raw = r.pascal()
        inst.name = _decode_text(name_raw[1:])
        n_samples = r.u8()
        if not n_samples:
            inst._ams_raw = (self._token, r.data[start:r.pos], inst._record_fields(), None, (0, 0))
            return inst, 0
        if low > 0:
            inst.sample_map = list(r.take(_MAP_NOTES))
        else:
            inst.sample_map = [0] * 12 + list(r.take(96)) + [0] * 12
        envelopes = []
        for kind in _ENV_KINDS:
            head = r.take(5)
            points = r.take(head[4] * 3)
            env = AMSEnvelope()
            env.speed, env.sustain_point, env.loop_start, env.loop_end = head[:4]
            tick = 0
            for i in range(head[4]):
                delta = points[3 * i] | (points[3 * i + 1] & 1) << 8
                tick = delta if i == 0 else tick + delta
                env.nodes.append((tick, points[3 * i + 2]))
                env.curves.append((points[3 * i + 1] >> 1) & 3)
            envelopes.append(env)
            setattr(inst, f"{kind}_envelope", env)
        shadow_at = r.pos - start
        shadow = r.u8()
        vibrato_fadeout, env_flags = r.u16(), r.u16()
        inst.fadeout = vibrato_fadeout & 0xFFF
        inst.vibrato_amplify = (vibrato_fadeout >> 12) & 3
        for k, env in enumerate(envelopes):
            bits = env_flags >> (3 * k)
            env.loop, env.sustain, env.enabled = bool(bits & 1), bool(bits & 2), bool(bits & 4)
            env.break_loop = bool(env_flags & (1 << (9 + k)))
        record = r.data[start:r.pos]
        for local in range(n_samples):
            name = r.pascal()
            header = r.take(_V2_SAMPLE_HEADER)
            length, loop_start, loop_end, sampled_rate = struct.unpack_from('<3IH', header)
            pan_finetune, rate, relative, volume, flags = header[14], struct.unpack_from('<H', header, 15)[0], \
                struct.unpack_from('<b', header, 17)[0], header[18], header[19]
            smp = AMSSample()
            smp.name = _decode_text(name[1:])
            smp.sampled_rate, smp.rate, smp.relative_note, smp.volume = sampled_rate, rate, relative, volume
            smp.panning, smp.finetune = pan_finetune >> 4, pan_finetune & 0x0F
            smp.reverse = bool(flags & 0x40)
            smp._ams_length, smp._ams_flags = length, flags
            smp._ams_raw_header = (name + header, loop_start, loop_end)
            inst.samples.append(smp)
        # The record as stored, compared on save with what the instrument holds once its samples are in.
        inst._ams_raw = (self._token, record, inst._record_fields(), shadow_at,
                         (vibrato_fadeout & 0xC000, env_flags & 0xF000))
        return inst, shadow

    def _finish_sample(self, smp: AMSSample, length: int, flags: int) -> None:
        """Set a Velvet Studio sample's loop (once its data is read) and remember its stored header."""
        raw, loop_start, loop_end = smp.__dict__.pop('_ams_raw_header')
        start, end = min(loop_start, length), min(loop_end, length)
        if flags & 0x08 and start < end:
            smp.loop_type = Sample.LOOP_PINGPONG if flags & 0x10 else Sample.LOOP_FORWARD
            smp.repeat_point, smp.repeat_len = start, end - start
        smp._ams_header = (self._token, raw, smp._header_fields(), length, flags & 3)

    def _attach(self, smp: AMSSample, stored: _Stored | None, wide: bool, padding: _Padding | None = None) -> None:
        """Give a sample its stored data (decoded when first read). With ``padding``, stored data that other
        samples hold too (a shadow instrument's) counts against the load's budget (see ``_Padding``): each
        decodes a waveform of its own."""
        smp._ams_ref = (self._token, stored)
        smp.is_16bit = wide
        if stored is not None and stored.frames and padding is not None:
            padding.claim_stored(id(stored), stored.frames * (2 if stored.wide else 1))
        if stored is not None and stored.frames:
            smp._pending = (_decode_stored, (stored,), stored.frames)
        else:
            smp.waveform = array.array('h' if wide else 'b')

    def _read_sample_data(self, r: _Reader, length: int, wide: bool, pack_bits: int, what: str) -> _Stored | None:
        """Read one sample's data as the trackers do: a damaged length is cut to what the file can hold."""
        if not length:
            return None
        width = 2 if wide else 1
        left = r.left()
        if pack_bits:
            if left <= 9:
                self.load_warnings.append(f"{what} has no packed data; it is silent.")
                return None
            packed_size = struct.unpack_from('<I', r.data, r.pos + 4)[0]
            # Each 3 packed bytes (a run) give at most 255 bytes: 85 per packed byte after the 9-byte header.
            frames = min(length, min(packed_size, left - 9) * 85 // width)
            take = min(9 + packed_size, left)
            data = r.take(take)
            if take < 9 + packed_size:
                self.load_warnings.append(f"{what} is cut short by the end of the file; the rest is silent.")
            elif frames < length:
                self.load_warnings.append(f"{what} claims {length} frames, more than its packed data can hold; "
                                          f"{frames} are loaded.")
            # Packed data read whole is saved as stored (its header says how many bytes it has); cut short, it
            # would claim the bytes saved after it.
            return _Stored(data, frames, wide, True, length, pack_bits, take == 9 + packed_size)
        frames = _frames_to_load(length, left, width, r.padding)
        if frames < length:
            self.load_warnings.append(f"{what} claims {length} frames, but the file ends after {frames}; "
                                      "only those are loaded.")
        data = r.take(min(frames * width, left))
        if len(data) < frames * width:
            self.load_warnings.append(f"{what} is cut short by the end of the file; the rest is silent.")
        return _Stored(data, frames, wide, False, length, pack_bits, frames == length and len(data) == length * width)

    def _read_pattern(self, data: bytes, n_rows: int, header: int, name: bytes, p_idx: int) -> Pattern:
        """A pattern's cells from its stored rows (Extreme's Tracker: channels past the song's are not shown)."""
        v1 = self._v1
        visible = self._n_channels if v1 else 32
        merged: dict[tuple[int, int], list] = {}       # (channel, row) -> [note byte, instrument, commands, chunks]
        pos = 0
        size = len(data)
        cut = False
        for row in range(n_rows):
            while pos < size:
                flags = data[pos]
                pos += 1
                if flags == 0xFF:
                    break
                start = pos
                try:
                    has_note = not flags & 0x40
                    more = True
                    if has_note:
                        more = bool(data[pos] & 0x80)
                        data[pos + 1]
                        pos += 2
                    while more:
                        byte = data[pos]
                        more = bool(byte & 0x80)
                        if not byte & 0x40:
                            data[pos + 1]
                            pos += 1
                        pos += 1
                except IndexError:
                    cut = True
                    pos = size
                    break
                body = data[start:pos]
                note_byte, instrument, commands = _parse_body(body, has_note)
                ch = flags & 0x1F
                entry = merged.get((ch, row))
                if entry is None:
                    merged[(ch, row)] = [note_byte if has_note else None, instrument, commands, [(flags & 0x60, body)]]
                else:
                    if has_note:
                        entry[0], entry[1] = note_byte, instrument
                    entry[2] = entry[2] + commands
                    entry[3].append((flags & 0x60, body))
                if flags & 0x80:
                    break
        if cut:
            self.load_warnings.append(f"Pattern {p_idx}'s last cell is cut short by the end of its data.")
        cells: dict[int, dict[int, AMSNote]] = {}
        keys: dict[int, dict[int, tuple]] = {}
        stored_cells: dict = {}
        stored_commands: dict = {}
        used = 0
        for (ch, row), (note_byte, instrument, commands, chunks) in sorted(merged.items()):
            if ch >= visible:
                self._hidden.append("cells on channels past the song's")
                continue
            note = AMSNote(instrument_idx=instrument)
            if note_byte:
                if note_byte == 1:
                    note.period = 'off'
                elif not v1 and 2 <= note_byte <= 121:
                    note.period = _note_name(note_byte - 2)
                elif v1 and 12 <= note_byte <= 107:
                    note.period = _note_name(note_byte + 12)
                else:
                    self._hidden.append("notes the tracker does not play")
            effects = []
            for code, param in commands:
                if code == _VOLUME_COMMAND:
                    if note.volume < 0:
                        note.volume = param
                    else:
                        effects.append(f"0C{param * 2:02X}")
                else:
                    effects.append(_effect_text(code, param) if code or param else '')   # '0000' keeps its column
            while effects and not effects[-1]:
                effects.pop()
            if len(effects) > 4:
                effects = [text for text in effects if text]
                if len(effects) > 4:
                    self._hidden.append("more than four effects")
            for column, text in zip(_EFFECTS, effects):
                setattr(note, column, text)
            if len(chunks) > 1:
                self._hidden.append("a channel stored twice on a row")
            key = _cell_key(note)
            if note.is_empty() and not commands and note_byte is None:
                continue
            cells.setdefault(ch, {})[row] = note
            keys.setdefault(ch, {})[row] = key
            stored_cells[(ch, row)] = (key, note_byte, instrument, commands, chunks)
            if commands:
                stored_commands[(ch, row)] = commands
            used = max(used, ch + 1)
        n_channels = self._n_channels if v1 else max(used, 1)
        pat = Pattern._from_cells(n_rows, n_channels, AMSNote, cells)
        pat._ams_stored = _StoredPattern(self._token, data, n_rows, self._n_channels if v1 else 0, keys,
                                         stored_cells, stored_commands, header, name)
        return pat

    @staticmethod
    def _decode_message(raw: bytes, major: int) -> str:
        """The song message: Extreme's Tracker stores bytes from 0x80 for runs of spaces; Velvet Studio packs runs
        of a byte as 0xFF, the byte and a count. Both store lines of a fixed width, without line breaks."""
        if major == 1:
            text = ''.join(' ' * (b & 0x7F) if b & 0x80 else chr(b) for b in raw)
        else:
            out = bytearray()
            i = 0
            while i < len(raw):
                byte = raw[i]
                i += 1
                if byte == 0xFF and len(raw) - i >= 2:
                    out += bytes([raw[i]]) * raw[i + 1]
                    i += 2
                else:
                    out.append(byte)
            text = out.decode('latin-1')
        width = _DESCRIPTION_WIDTH[major]
        lines = [text[i:i + width].rstrip(' \x00') for i in range(0, len(text), width)]
        return '\n'.join(lines).rstrip('\n')

    # Saving ---------------------------------------------------------------------------

    def _valid_stored(self, pat: Pattern) -> _StoredPattern | None:
        """The pattern's stored form, if it came from this song's file and still has its shape."""
        stored = getattr(pat, '_ams_stored', None)
        if stored is None or stored.token is not self._token or stored.n_rows != pat.n_rows:
            return None
        if self._v1 and stored.n_channels != self.n_channels:
            return None
        return stored

    def _put_text(self, stored: bytes | None, text: str, what: str) -> bytes:
        """A length-prefixed text field: the stored one while it still reads as ``text``.

        Editing keeps each text within its tracker's limit; a longer one loaded from a
        file is saved as it is (the field holds up to 255 characters).
        """
        if stored is not None and _decode_text(stored[1:]) == text:
            return stored
        raw = text.encode('latin-1', errors='replace')
        if raw.count(b'?') > text.count('?'):
            warnings.warn(f"{what} {text!r} has characters AMS files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if len(raw) > 255:
            raise ValueError(f"{what} {text!r} is longer than 255 characters.")
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        return bytes([len(raw)]) + raw

    def _encode_message(self, major: int) -> bytes:
        """The song message as stored: Extreme's Tracker's runs of spaces, or Velvet Studio's header and RLE."""
        stored = self._stored.get('description')
        if stored is not None and stored[1] == self.message:
            return stored[0]
        width = _DESCRIPTION_WIDTH[major]
        text = ''.join(line.ljust(width) for line in _message_lines(self.message, width))
        raw = text.encode('latin-1', errors='replace')
        if raw.count(b'?') > text.count('?'):
            warnings.warn("The song message has characters AMS files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        out = bytearray()
        i = 0
        while i < len(raw):
            byte = raw[i]
            run = 1
            limit = 0x7F if major == 1 else 0xFF
            while i + run < len(raw) and raw[i + run] == byte and run < limit:
                run += 1
            if major == 1:
                if byte == 0x20 and run >= 2:
                    out.append(0x80 | run)
                else:
                    out += bytes([byte]) * run
            elif run >= 4 or byte == 0xFF:
                out += bytes([0xFF, byte, run])
            else:
                out += bytes([byte]) * run
            i += run
        if major == 1:
            return bytes(out)
        if not out:
            out, raw = bytearray(b'\xff\x20\x4a'), b' ' * 74
        head = stored[0][8:11] if stored is not None and len(stored[0]) >= 11 else b'\x01\x00\x01'
        return struct.pack('<II', 11 + len(out), len(raw)) + head + bytes(out)

    @staticmethod
    def _note_byte(period: str, v1: bool) -> int:
        if not period:
            return 0
        if period == 'off':
            return 1
        index = Song._note_number(period)
        return index - 12 if v1 else index + 2

    def _encode_cell(self, note: AMSNote, v1: bool) -> tuple[int, bytes, int] | None:
        """A cell's ``(flags bits, stored bytes, commands)`` as nodmod writes it, or None if it is empty."""
        commands = self._note_commands(note)
        has_note = bool(note.period or note.instrument_idx)
        if not has_note and not commands:
            return None
        return self._cell_bytes(self._note_byte(note.period, v1) if has_note else None, note.instrument_idx,
                                commands)

    @staticmethod
    def _cell_bytes(note_byte: int | None, instrument: int, commands) -> tuple[int, bytes, int]:
        body = bytearray()
        if note_byte is not None:
            body += bytes([note_byte | (0x80 if commands else 0), instrument])
        last = len(commands) - 1
        for i, (code, param) in enumerate(commands):
            more = 0x80 if i < last else 0
            if code == _VOLUME_COMMAND:
                body.append(0x40 | param | more)
            else:
                body += bytes([code | more, param])
        return (0 if note_byte is not None else 0x40), bytes(body), len(commands)

    def _pattern_rows(self, pat: Pattern) -> tuple[bytes, int, int]:
        """A pattern's stored rows, the channels its cells use and the most commands a cell has."""
        v1 = self._v1
        stored = self._valid_stored(pat)
        if stored is not None and pat._stored_cells() is not None:
            used = max((ch + 1 for ch, rows in stored.keys.items() if rows), default=0)
            most = max((len(cmds) for cmds in stored.commands.values()), default=0)
            return stored.data, used, most
        rows: list[list[tuple[int, int, bytes]]] = [[] for _ in range(pat.n_rows)]
        used = most = 0
        for ch, column in enumerate(cast('list[list[AMSNote]]', pat.data)):   # AMS cells
            for row, note in enumerate(column):
                key = _cell_key(note)
                entry = stored.cells.get((ch, row)) if stored is not None else None
                if entry is not None and entry[0] == key:
                    _, note_byte, instrument, commands, chunks = entry
                    if len(chunks) == 1:
                        bits, body = chunks[0]
                    else:
                        bits, body, _ = self._cell_bytes(note_byte, instrument, commands)
                    count = len(commands)
                else:
                    if key == _EMPTY_CELL:
                        continue
                    if v1 and note.period not in ('', 'off') and not 24 <= Song._note_number(note.period) < 120:
                        raise ValueError(f"Note {note.period} is outside Extreme's Tracker's range (C-2 to B-9).")
                    encoded = self._encode_cell(note, v1)
                    if encoded is None:
                        continue
                    bits, body, count = encoded
                rows[row].append((ch, bits, body))
                used = max(used, ch + 1)
                most = max(most, count)
        out = bytearray()
        for cells in rows:
            if not cells:
                out.append(0xFF)
                continue
            cells.sort(key=lambda item: item[0])
            last = len(cells) - 1
            for i, (ch, bits, body) in enumerate(cells):
                out.append(ch | bits | (0x80 if i == last else 0))
                out += body
        return bytes(out), used, most

    def _kept_data(self, smp: AMSSample) -> _Stored | None:
        """The sample's stored data, if it is still the sample's data."""
        token, ref = getattr(smp, '_ams_ref', (None, None))
        if token is not self._token or ref is None:
            return None
        pending = smp.__dict__.get('_pending')
        if pending is not None:
            return ref if pending[1][0] is ref else None
        wave = smp.waveform
        if wave.typecode != ('h' if ref.wide else 'b') or len(wave) != ref.frames:
            return None
        return ref if wave == _decode_stored(ref)[0] else None

    def _sample_plan(self) -> tuple[dict[int, tuple], list[int]]:
        """Each sample's ``(data or None, length field, pack bits, 16-bit)`` by ``id``, and each instrument's shadow
        number (0: it stores its own data)."""
        plan: dict[int, tuple] = {}
        kept: dict[int, _Stored | None] = {}
        shadows = [0] * len(self.instruments)
        loaded_shadow = [getattr(inst, '_ams_shadow', (None, 0))[0] is self._token and bool(inst.samples)
                         for inst in self.instruments]

        def own(smp: AMSSample) -> tuple:
            return self._own_data(smp, kept[id(smp)])

        for smp in self._all_samples():
            kept[id(smp)] = self._kept_data(smp)
        for idx, inst in enumerate(self.instruments):
            if not loaded_shadow[idx]:
                for smp in inst.samples:
                    plan[id(smp)] = own(smp)
        for idx, inst in enumerate(self.instruments):
            if not loaded_shadow[idx]:
                continue
            original = inst._ams_shadow[1]
            order = ([original - 1] if 0 < original <= len(self.instruments) else []) + \
                [i for i in range(len(self.instruments)) if i != original - 1]
            for src in order:
                if loaded_shadow[src] or src == idx:
                    continue
                source = self.instruments[src]
                if len(source.samples) < len(inst.samples):
                    continue
                if all(self._shares_data(smp, source.samples[k], kept) for k, smp in enumerate(inst.samples)):
                    shadows[idx] = src + 1
                    break
            for smp in inst.samples:
                if shadows[idx]:
                    header = getattr(smp, '_ams_header', None)
                    ref = kept[id(smp)]
                    if header is not None and header[0] is self._token:
                        length, pack = header[3], header[4]
                    else:
                        length, pack = (ref.length, ref.pack_bits) if ref is not None else (0, 0)
                    plan[id(smp)] = (None, length, pack, ref.wide if ref is not None else bool(smp.is_16bit))
                else:
                    plan[id(smp)] = own(smp)
        return plan, shadows

    def _own_data(self, smp: AMSSample, ref: _Stored | None) -> tuple:
        """``(data, length field, pack bits, 16-bit)`` a sample stores (an empty one keeps its stored pack bits).

        Data the file cut short is saved whole (unpacked, as loaded), so that it does not claim the bytes after it.
        """
        if ref is not None and ref.whole:
            return ref.data, ref.length, ref.pack_bits, ref.wide
        wave = smp.waveform
        wide = wave.typecode == 'h' if len(wave) else bool(smp.is_16bit)
        header = getattr(smp, '_ams_header', None)
        pack = header[4] if not len(wave) and header is not None and header[0] is self._token and not header[3] else 0
        return le_pcm_bytes(wave), len(wave), pack, wide

    def _shares_data(self, smp: AMSSample, source: AMSSample, kept: dict) -> bool:
        mine, theirs = kept[id(smp)], kept[id(source)]
        if mine is not None:
            return mine is theirs
        return (theirs is None and getattr(smp, '_ams_ref', (None,))[0] is self._token
                and not smp._frame_count() and not source._frame_count())

    def _encode_envelope(self, env: AMSEnvelope) -> bytes:
        nodes = env.nodes[:self.MAX_ENVELOPE_POINTS]
        curves = list(env.curves) + [0] * (len(nodes) - len(env.curves))
        out = bytearray([env.speed & 0xFF, env.sustain_point & 0xFF, env.loop_start & 0xFF, env.loop_end & 0xFF,
                         len(nodes)])
        previous = 0
        for i, (tick, value) in enumerate(nodes):
            delta = tick if i == 0 else tick - previous
            previous = tick
            if not 0 <= delta <= 511:
                raise ValueError(f"Envelope points are at most 511 ticks apart (got {delta}).")
            out += bytes([delta & 0xFF, (delta >> 8) | (curves[i] & 3) << 1, value & 0xFF])
        return bytes(out)

    def _encode_instrument(self, inst: AMSInstrument, shadow: int, number: int) -> bytes:
        """An instrument record, from its name to its envelope flags (its samples' headers follow)."""
        raw: Any = getattr(inst, '_ams_raw', None)   # (token, record, fields, shadow at, high bytes) as loaded
        mine = raw is not None and raw[0] is self._token
        if mine and raw[2] == inst._record_fields():
            record = bytearray(raw[1])
            if raw[3] is not None:
                record[raw[3]] = shadow
            return bytes(record)
        old_name = raw[1][:1 + raw[1][0]] if mine else None
        out = bytearray(self._put_text(old_name, inst.name, 'Instrument name'))
        if len(inst.samples) > self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"Instrument {number} has {len(inst.samples)} samples (AMS: at most 16).")
        out.append(len(inst.samples))
        if not inst.samples:
            return bytes(out)
        sample_map = list(inst.sample_map) + [0] * (_MAP_NOTES - len(inst.sample_map))
        if any(not 0 <= value <= 255 for value in sample_map):
            raise ValueError(f"Instrument {number}'s note map has values outside 0-255.")
        if self.version & 0xFF == 0:
            if any(sample_map[:12]) or any(sample_map[108:]):
                raise ValueError(f"Instrument {number}'s note map names samples below C-1 or above B-8; Velvet "
                                 "Studio 2.00 files map C-1 to B-8 only.")
            out += bytes(sample_map[12:108])
        else:
            out += bytes(sample_map[:_MAP_NOTES])
        flags = 0
        for k, kind in enumerate(_ENV_KINDS):
            env = getattr(inst, f"{kind}_envelope")
            out += self._encode_envelope(env)
            flags |= ((1 if env.loop else 0) | (2 if env.sustain else 0) | (4 if env.enabled else 0)) << (3 * k)
            flags |= (1 << (9 + k)) if env.break_loop else 0
        high_vib, high_flags = raw[4] if mine else (0, 0)
        out.append(shadow)
        out += struct.pack('<HH', (inst.fadeout & 0xFFF) | (inst.vibrato_amplify & 3) << 12 | high_vib,
                           flags | high_flags)
        return bytes(out)

    def _encode_sample_header(self, smp: AMSSample, length: int, pack: int, wide: bool, v1: bool) -> bytes:
        """A sample's name and header (Extreme's Tracker: the header, then the name, stored apart)."""
        size = _V1_SAMPLE_HEADER if v1 else _V2_SAMPLE_HEADER
        header: Any = getattr(smp, '_ams_header', None)   # (token, header, fields, length, pack) as loaded
        mine = header is not None and header[0] is self._token
        if mine and header[2] == smp._header_fields() and header[3] == length and header[4] == pack:
            return header[1]
        old_name = header[1][:1 + header[1][0]] if mine else None
        base = bytearray(header[1][1 + header[1][0]:] if mine else bytes(size))
        name = self._put_text(old_name, smp.name, 'Sample name')
        looped = smp.loop_type != Sample.LOOP_NONE and smp.repeat_len > 0
        if looped:
            start, end = smp.repeat_point, smp.repeat_point + smp.repeat_len
        elif mine and (v1 and not struct.unpack_from('<I', base, 4)[0] < struct.unpack_from('<I', base, 8)[0]
                       or not v1 and not base[19] & 0x08):
            start, end = struct.unpack_from('<II', base, 4)
        else:
            start = end = 0
        for what, value, hi in (("volume", smp.volume, 127), ("panning", smp.panning, 15),
                                ("finetune", smp.finetune, 15), ("rate", smp.rate, 0xFFFF)):
            if not 0 <= value <= hi:
                raise ValueError(f"Sample {smp.name!r}: invalid {what} {value} (expected 0-{hi}).")
        struct.pack_into('<III', base, 0, length, start, end)
        if v1:
            base[12] = smp.panning << 4 | smp.finetune
            struct.pack_into('<H', base, 13, smp.rate)
            base[15] = smp.volume
            wide_bits = base[16] & 0x84 if base[16] & 0x84 and wide else (0x04 if wide else 0)
            base[16] = (base[16] & ~0x87 & 0xFF) | wide_bits | pack
        else:
            self._check_range("sampled rate", smp.sampled_rate, 0, 0xFFFF)
            self._check_range("relative note", smp.relative_note, -128, 127)
            struct.pack_into('<HBHbB', base, 12, smp.sampled_rate, smp.panning << 4 | smp.finetune, smp.rate,
                             smp.relative_note, smp.volume)
            flags = base[19] & ~0x5F & 0xFF
            flags |= pack | (0x04 if wide else 0) | (0x40 if smp.reverse else 0)
            if looped:
                flags |= 0x08 | (0x10 if smp.loop_type == Sample.LOOP_PINGPONG else 0)
            base[19] = flags
        return name + bytes(base)

    def _check_v1(self) -> None:
        """Refuse what an Extreme's Tracker 1.x file cannot hold."""
        if len(self.instruments) > 255:
            raise ValueError("Extreme's Tracker files hold at most 255 samples.")
        for number, inst in enumerate(self.instruments, start=1):
            if not inst._is_plain():
                raise ValueError(f"Instrument {number} has settings Extreme's Tracker 1.x files cannot store (a "
                                 "name, several samples, a note map, envelopes, a fade-out or a vibrato "
                                 "amplification); they have one sample per number.")
            for smp in inst.samples:
                self._check_v1_sample(smp, f"Instrument {number}'s sample")
        if self.artist:
            raise ValueError("Extreme's Tracker 1.x files have no composer name.")
        if self.initial_speed != 6 or self.initial_tempo != 125:
            raise ValueError("Extreme's Tracker 1.x files start at speed 6 and 125 BPM.")
        if self.linear_slides:
            raise ValueError("Extreme's Tracker 1.x files have no linear slides.")
        if any(pat.n_rows != 64 for pat in self.patterns):
            raise ValueError("Extreme's Tracker 1.x patterns have 64 rows.")
        if any(ord(c) >= 0x80 for c in self.message):
            raise ValueError("Extreme's Tracker 1.x messages hold ASCII characters only.")

    def _converted(self) -> 'AMSSong':
        """A copy that keeps no stored headers or rows (it keeps stored sample data), to save as another version."""
        song = self.copy()
        song._stored = {}
        song._loaded_version = song.version
        for pat in song.patterns:
            pat.__dict__.pop('_ams_stored', None)
        for inst in song.instruments:
            inst.__dict__.pop('_ams_raw', None)
            for smp in inst.samples:
                smp.__dict__.pop('_ams_header', None)
        return song

    def _build_file(self) -> bytes:
        if not 1 <= self.n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {self.n_channels} (AMS supports 1-{self.MAX_CHANNELS}).")
        if self.version >> 8 not in (1, 2) or (self.version >> 8 == 2 and self.version & 0xFF > 2):
            raise ValueError(f"Invalid AMS format version {self.version:#x} (expected 0x1xx for Extreme's Tracker, "
                             "0x200-0x202 for Velvet Studio).")
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"AMS files hold at most {self.MAX_INSTRUMENTS} instruments.")
        if not self.patterns or len(self.patterns) > 0xFFFF:
            raise ValueError("AMS files hold 1 to 65535 patterns.")
        if len(self.pattern_seq) > 0xFFFF:
            raise ValueError(f"AMS order lists hold at most 65535 orders ({len(self.pattern_seq)} given).")
        self._check_saved_orders(0xFFFF)
        if self._v1:
            self._check_v1()
        else:
            self._check_range("speed", self.initial_speed, 1, 255)
            self._check_tempo(self.initial_tempo)
        if self._loaded_version is not None and self.version != self._loaded_version:
            return self._converted()._build_file()
        self._non_ascii = False
        data = self._build_v1() if self._v1 else self._build_v2()
        if self._non_ascii:
            warnings.warn("Velvet Studio and Extreme's Tracker show text in code page 437: characters outside "
                          "ASCII are saved as their Latin-1 bytes and may look different there.", UserWarning,
                          stacklevel=_user_stacklevel())
        return data + self._stored.get('trailer', b'')

    def _saved_patterns(self) -> tuple[list[Pattern], list[int]]:
        """The patterns a file stores, and its orders. Patterns standing for those the loaded file lacks (still
        empty, so not played) are left out when no stored pattern comes after them: the orders naming them then
        name patterns past those stored, which players skip, as in the file loaded. One before a stored pattern
        is stored (empty), and the orders naming it name a pattern past those stored instead."""
        missing = self._missing_patterns
        if not missing:
            return self.patterns, self.pattern_seq
        count = len(self.patterns)
        while count > 1 and count - 1 in missing:
            count -= 1                        # the file stores one pattern at least
        past = {idx: len(self.patterns) + rank for rank, idx in enumerate(sorted(i for i in missing if i < count))}
        return self.patterns[:count], [past.get(order, order) for order in self.pattern_seq]

    def _patterns_out(self, v1: bool, patterns: list[Pattern], rows: list | None = None) -> bytes:
        """``patterns`` as stored; ``rows``: each one's ``_pattern_rows`` if already made."""
        out = bytearray()
        if rows is None:
            rows = [self._pattern_rows(pat) for pat in patterns]
        if v1:
            for data, _, _ in rows:
                out += struct.pack('<I', len(data)) + data
            return bytes(out)
        n_channels = self.n_channels
        headers = []
        for pat, (data, used, most) in zip(patterns, rows):
            stored = self._valid_stored(pat)
            if stored is not None:
                channels, commands = stored.header & 0x1F, stored.header >> 5
            else:
                channels, commands = n_channels - 1, max(1, min(7, most))
            channels = min(n_channels - 1, max(channels, used - 1))
            if stored is None or data != stored.data:
                commands = max(commands, min(7, most))       # rewritten rows: room for their commands
            headers.append(commands << 5 | channels)
        if max(header & 0x1F for header in headers) + 1 < n_channels:
            headers[0] = (headers[0] & 0xE0) | (n_channels - 1)
        names = self.pattern_names
        for idx, (pat, (data, _, _)) in enumerate(zip(patterns, rows)):
            stored = self._valid_stored(pat)
            name = names[idx] if idx < len(names) else ''
            raw_name = self._put_text(stored.name if stored is not None and stored.name else None, name,
                                      'Pattern name')
            body = bytes([pat.n_rows - 1, headers[idx]]) + raw_name + data
            out += struct.pack('<I', len(body)) + body
        return bytes(out)

    def _build_v2(self) -> bytes:
        stored = self._stored
        out = bytearray(_V2_MAGIC)
        out += self._put_text(stored.get('name'), self.songname, 'Song name')
        low = self.version & 0xFF
        patterns, orders = self._saved_patterns()
        out += bytes([low, 2, len(self.instruments)]) + struct.pack('<HH', len(patterns), len(orders))
        tempo_raw, tempo_model = stored.get('tempo', (None, None))
        speed_raw, speed_model = stored.get('speed', (None, None))
        speed = speed_raw if speed_model == self.initial_speed and speed_raw is not None else self.initial_speed
        flags = stored.get('flags', 0)
        flags = (flags | 0x40) if self.linear_slides else (flags & ~0x40)
        if low >= 2:
            tempo = tempo_raw if tempo_model == self.initial_tempo and tempo_raw is not None \
                else round(self.initial_tempo * 256)
            out += struct.pack('<HB', tempo, speed) + stored.get('defaults', bytes(3)) + struct.pack('<H', flags)
        else:
            tempo = tempo_raw if tempo_model == self.initial_tempo and tempo_raw is not None \
                else int(self.initial_tempo)
            out += bytes([tempo, speed, flags & 0xFF])
        plan, shadows = self._sample_plan()
        for number, inst in enumerate(self.instruments, start=1):
            out += self._encode_instrument(inst, shadows[number - 1], number)
            for smp in inst.samples:
                _, length, pack, wide = plan[id(smp)]
                out += self._encode_sample_header(smp, length, pack, wide, False)
        out += self._put_text(stored.get('composer'), self.artist, 'Composer name')
        channel_raw = stored.get('channels') or [None] * 32
        for ch in range(32):          # all 32 names: set_n_channels clears those of the channels it drops
            out += self._put_text(channel_raw[ch], self.channel_names[ch], 'Channel name')
        out += self._encode_message(2)
        out += struct.pack(f'<{len(orders)}H', *orders)
        out += self._patterns_out(False, patterns)
        for idx, inst in enumerate(self.instruments):
            if shadows[idx]:
                continue
            for smp in inst.samples:
                out += plan[id(smp)][0]
        return bytes(out)

    def _build_v1(self) -> bytes:
        stored = self._stored
        config, midi, extra = stored.get('v1_head', (None, 0, b''))
        patterns, orders = self._saved_patterns()
        rows = [self._pattern_rows(pat) for pat in patterns]
        # The most commands a cell has: kept as stored unless rewritten patterns have more.
        most = max((m for pat, (data, _, m) in zip(patterns, rows)
                    if (kept := self._valid_stored(pat)) is None or data != kept.data), default=0)
        commands = max(config >> 5, min(7, most)) if config is not None else min(7, max(1, most))
        config = commands << 5 | (self.n_channels - 1)
        samples = [inst.samples[0] if inst.samples else None for inst in self.instruments]
        out = bytearray(_V1_MAGIC)
        out += bytes([self.version & 0xFF, 1, config, len(samples)])
        out += struct.pack('<HHBH', len(patterns), len(orders), midi, len(extra)) + extra
        plan = []
        for smp in samples:
            if smp is None:
                plan.append((b'', 0, 0, False))
                continue
            plan.append(self._own_data(smp, self._kept_data(smp)))
        names = []
        for smp, (_, length, pack, wide) in zip(samples, plan):
            if smp is None:
                names.append(b'\x00')
                out += bytes(_V1_SAMPLE_HEADER)
                continue
            raw = self._encode_sample_header(smp, length, pack, wide, True)
            names.append(raw[:1 + raw[0]])
            out += raw[1 + raw[0]:]
        out += self._put_text(stored.get('name'), self.songname, 'Song name')
        out += b''.join(names)
        channel_raw = stored.get('channels') or []
        for ch in range(self.n_channels):
            old = channel_raw[ch] if ch < len(channel_raw) else None
            out += self._put_text(old, self.channel_names[ch], 'Channel name')
        pattern_raw = stored.get('pattern_names') or []
        for idx in range(len(patterns)):
            old = pattern_raw[idx] if idx < len(pattern_raw) else None
            name = self.pattern_names[idx] if idx < len(self.pattern_names) else ''
            out += self._put_text(old, name, 'Pattern name')
        message = self._encode_message(1)
        if len(message) > 0xFFFF:
            raise ValueError(f"The song message takes {len(message)} bytes; Extreme's Tracker files hold at most "
                             "65535.")
        out += struct.pack('<H', len(message)) + message
        out += struct.pack(f'<{len(orders)}H', *orders)
        out += self._patterns_out(True, patterns, rows)
        for data, _, _, _ in plan:
            out += data
        return bytes(out)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as a Velvet Studio or Extreme's Tracker module, as ``version`` says (unchanged parts
        keep their stored bytes).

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
