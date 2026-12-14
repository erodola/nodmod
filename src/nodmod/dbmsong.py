"""DigiBooster Pro modules (``.dbm``): load, edit, save, and time them.

DigiBooster Pro (1997-2001, Amiga) has 1-128 channels, patterns of 1-1024 rows,
several songs (order lists) in one module, and up to 255 instruments. Each
instrument plays one sample (8- or 16-bit, with forward or ping-pong loops) with
a volume and a panning envelope; nodmod calls DigiBooster's instruments
"samples" too, so every sample call takes the instrument's number, the one
notes use: ``set_sample_loop(3, ...)`` sets the loop of instrument 3's sample.
The file is a series of IFF chunks (``NAME``, ``INFO``, ``SONG``, ``INST``,
``VENV``, ``PENV``, ``PATT``, ``SMPL``, ...).

- Each cell has two effect columns, ``effect`` and ``effect2``, with commands
  ``0``-``9`` and ``A``-``Z`` (command bytes 0-35): ProTracker's ``0``-``F``,
  then ``Gxx`` global volume (0-64), ``Hxy`` global volume slide, ``Kxx`` key off
  after ``xx`` ticks, ``Lxx`` envelope position, ``Pxy`` panning slide, ``Vxx``
  echo on/off and ``W``-``Z`` echo delay, feedback, mix and cross. Commands past
  ``Z`` are kept as stored (they play as nothing). :meth:`DBMSong.set_effect2`
  and ``set_note(..., effect2=...)`` write the second column, and the effect
  helpers write into it with ``if_occupied='second_column'``. ``Fxx`` sets the
  speed below ``F20`` and the tempo from ``F20``; ``Dxx`` breaks to a row
  written as two decimal digits. ``EAx`` / ``EBx`` are fine volume slides,
  and so are ``AxF`` / ``AFx``; ``E1x`` / ``E2x`` are fine portamentos, and
  so are ``1Fx`` / ``2Fx`` (``1Ex`` / ``2Ex``: extra fine ones), so slides of
  ``1xx`` / ``2xx`` go up to ``DF``. ``E3x`` plays the sample backwards, ``E4x``
  stops it, ``E50`` / ``E51`` turn the channel off / on and ``E7x`` starts the
  sample at ``x * 65536``.
- A cell plays one of its effects, and the other as a volume command when it
  fits there; when it does not, the lower-ranked one is lost. A lost speed,
  tempo, jump, break, pattern loop or row delay moves to the first channel of
  its row whose effect is free (unless the row already has that command; a
  ``Cxx`` or ``8xx`` there makes room), and if none is free it does not play.
  ``EEx`` (row delay): the rightmost one of a row counts. The effect helpers
  do not write where a timing command of the row they do not set would stop
  playing or a loop move to another channel (a loop uses its channel's loop
  start), nor where their own command would not play:
  ``if_occupied='free_channel'`` picks a channel where all of them play, and
  the other policies raise ``ValueError``. A command already in the cell
  counts as written only where it plays on its row.
- Notes run from ``C#1`` to ``B-9`` (the stored octave nibble plus 1), or ``'off'``.
  A sample's ``rate`` is DigiBooster's: the note ``C-5`` plays the sample at
  ``rate * 8303 / 8363`` Hz.
- Instruments have a name (30 characters), a panning (-128 left to 128 right),
  and envelopes of up to 32 points with two sustain points and a loop
  (:class:`DBMEnvelope`); panning envelope values are -128..128 in files of
  version 3 and later, 0-64 before (:meth:`DBMSong.copy_instrument_from`
  converts them between the two where that is exact). Sample volumes are 0-64.
- The song starts at speed 6 and tempo 125 (the file stores no others). There
  is no restart position. A module holds several songs, :attr:`DBMSong.sequences`
  (see :class:`DBMSequence`); :attr:`DBMSong.current_sequence` selects the one
  ``pattern_seq`` (and with it editing, timing and playback) refers to, and
  :meth:`DBMSong.add_sequence`, :meth:`DBMSong.remove_sequence` and
  :meth:`DBMSong.set_sequence_name` manage them. Orders naming a pattern the file
  does not have, or one of 0 or more than 4096 rows, are skipped.
- Rows: a pattern stores its row count in 16 bits. DigiBooster Pro makes
  patterns of 1-1024 rows, and new or resized patterns are held to that;
  patterns of 1-4096 rows play, so a loaded one of 1025-4096 rows is played,
  edited and saved with its rows. A pattern of 0 or more than 4096 rows is not
  played: it loads as a blank 64-row placeholder and saves back as stored.
  Once written into (or resized) it is an ordinary pattern, saved and played
  even when cleared again; a copy of one (duplicate_pattern, insert_pattern,
  copy_pattern_from) is an ordinary pattern too.
- Several instruments can share one stored sample. Each instrument gets its
  own copy of the data; on save, an instrument whose sample data is unchanged
  keeps sharing it, a changed one is stored again (in its old place if no other
  instrument uses it), and stored samples no instrument uses any more are
  dropped (those no instrument used in the loaded file are kept). 32-bit
  samples are read as 16-bit (their top 16 bits); they are saved back as stored
  while their data is unchanged.
- Limits checked when editing: 1-128 channels, 1024 patterns of 1-1024 rows,
  1024 orders per song, 50 songs, 255 instruments; names are Latin-1 (song and
  song-list names 44 characters, instrument names 30).

Chunks nodmod does not model (``DSPE`` echo settings, ``PNAM`` pattern names,
``MPEG``, unknown ones) are kept and saved back in their place. Pattern names
are stored for the patterns played, in order (a pattern of 0 or more than 4096
rows, not played, takes none): such a pattern written into gets an empty name,
and the names are dropped once patterns are added, removed or reordered. An
unchanged file saves back byte for byte.
"""

from __future__ import annotations

import array
import copy
import collections
import contextvars
import functools
import struct
import sys
from dataclasses import dataclass, field
from typing import Iterator, Mapping, NamedTuple, TypeVar, cast

from . import _wav
from . import scaling as _scaling
from ._effect_helpers import _cell_place, _effect_helper, _timing_kind
from ._sequences import _MultiSequenceMixin
from .effects import _UNNAMED_EFFECT_BASE, _unnamed_effect_command
from .instrument_memory import InstrumentMemoryMixin
from .playback import ORDER_END, ORDER_SKIP, TimingSetup
from .song import (Song, _Padding, _PlaceholderPatterns, _cut_sample_text, _encode_latin1, _frames_to_load,
                   _rebuild_order_list)
from .types import FileSource, FileTarget, Note, Pattern, Sample, normalize_loop_type
from .views import CellView, SampleView

__all__ = ['DBMEnvelope', 'DBMInstrument', 'DBMNote', 'DBMSample', 'DBMSequence', 'DBMSong']

_MAGIC = b'DBM0'
_COMMANDS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'   # command byte -> letter (0-35)
_LAST_COMMAND = 35
_NOTE_OFF = 0x1F
_ORDER_SKIP = 0xFFFE
_ORDER_END = 0xFFFF
_SONG_NAME = 44            # NAME and each song's name
_INST_NAME = 30
_INST_SIZE = 50
_ENV_SIZE = 136
_ENV_POINTS = 32
_ENV_ON, _ENV_SUSTAIN, _ENV_LOOP, _ENV_SUSTAIN2 = 0x01, 0x02, 0x04, 0x08
_LOOP_FORWARD, _LOOP_PINGPONG = 0x01, 0x02
_MAX_LOADED_ROWS = 4096    # patterns of 0 rows or more than this are not played; 1-4096 rows play and save
_DEFAULT_VERSION = 0x0221  # DigiBooster Pro 2.21
_ORDER = (b'NAME', b'INFO', b'SONG', b'INST', b'VENV', b'PENV', b'PATT', b'PNAM', b'SMPL', b'DSPE')
_MODELLED = (b'NAME', b'INFO', b'SONG', b'INST', b'VENV', b'PENV', b'PATT', b'PNAM', b'SMPL', b'DSPE')
_EMPTY_CELL = ('', 0, '', '')
_C5_NUMERATOR, _C5_DENOMINATOR = 8303, 8363   # C-5 plays a sample at rate * 8303 / 8363 Hz
_EMPTY_BANK_ENTRY = struct.pack('>2I', 0, 0)     # a stored sample with no data


def _read_chunks(data: bytes) -> tuple[list[tuple[bytes, int, bytes]], bytes]:
    """The file's chunks after the 8-byte header, ``(tag, stored length, bytes)``, and the bytes after them.

    A chunk whose stored length runs past the end of the file holds the bytes there.
    """
    chunks = []
    pos = 8
    while pos + 8 <= len(data):
        tag = bytes(data[pos:pos + 4])
        length = struct.unpack_from('>I', data, pos + 4)[0]
        chunks.append((tag, length, bytes(data[pos + 8:pos + 8 + length])))
        pos += 8 + length
    return chunks, bytes(data[pos:]) if pos < len(data) else b''


def dbm_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a DigiBooster Pro module nodmod loads (None if it is)."""
    if len(data) < 8 or data[:4] != _MAGIC:
        return "no 'DBM0' signature"
    if data[4] > 3:
        return f"tracker version {data[4]} (expected 0-3)"
    info = next((payload for tag, _, payload in _read_chunks(data)[0] if tag == b'INFO'), None)
    if info is None or len(info) < 10:
        return "no INFO chunk"
    n_instruments, _, _, _, n_channels = struct.unpack_from('>5H', info)
    if n_channels > DBMSong.MAX_CHANNELS:
        return f"{n_channels} channels (nodmod: 1-{DBMSong.MAX_CHANNELS})"
    if n_instruments > DBMSong.MAX_INSTRUMENTS:
        return f"{n_instruments} instruments (nodmod: up to {DBMSong.MAX_INSTRUMENTS})"
    return None


def _decode_text(raw: bytes) -> str:
    return raw.split(b'\x00', 1)[0].decode('latin-1')


def _note_name(value: int) -> str | None:
    """The note a stored note byte plays (``'off'`` for 0x1F), or None if it sets no note."""
    if value == _NOTE_OFF:
        return 'off'
    if value == 0 or value >= 0xFE:
        return None
    index = (value >> 4) * 12 + (value & 0x0F) + 12   # nibbles: octave - 1, semitone (12-15 run into the next octave)
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}" if index < 120 else None


def _effect_text(command: int, param: int) -> str:
    if command == 0 and param == 0:
        return ''
    letter = _COMMANDS[command] if command <= _LAST_COMMAND else chr(_UNNAMED_EFFECT_BASE + command)
    return f"{letter}{param:02X}"


def _effect_bytes(text: str) -> tuple[int, int]:
    """``(command, parameter)`` of a cell's effect text (``''``: none)."""
    if not text:
        return 0, 0
    command = _unnamed_effect_command(text[0])
    if command is None:
        command = _COMMANDS.index(text[0])
    return command, int(text[1:], 16)


def _read_pattern_cells(stream: bytes, n_rows: int, n_channels: int) -> dict[int, dict[int, list]]:
    """The cells of a packed pattern: ``{channel: {row: [note, instrument, effect, effect2]}}``.

    A row ends at a 0 byte; the rows after the stream ends are empty. A channel
    named twice in a row: the later entry sets what it holds. Bytes past the end
    read as 0, and channels past ``n_channels`` are dropped.
    """
    cells: dict[int, dict[int, list]] = {}
    size = len(stream)
    pos = row = 0
    while pos < size:
        ch = stream[pos]
        pos += 1
        if ch == 0:
            row += 1
            if row >= n_rows:
                break
            continue
        flags = stream[pos] if pos < size else 0
        pos += 1
        values = []
        for bit in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20):
            if flags & bit:
                values.append(stream[pos] if pos < size else 0)
                pos += 1
            else:
                values.append(0)
        if ch > n_channels:
            continue
        cell = cells.setdefault(ch - 1, {}).setdefault(row, ['', 0, '', ''])
        if flags & 0x01:
            note = _note_name(values[0])
            if note is not None:
                cell[0] = note
        if flags & 0x02:
            cell[1] = values[1]
        if flags & 0x3C:
            cell[2] = _effect_text(values[2], values[3])
            cell[3] = _effect_text(values[4], values[5])
    return cells


# The PCM data of the SMPL chunk ------------------------------------------------------------

class _BankEntry(NamedTuple):
    """One stored sample: the bytes saved while unchanged, and its decoded form."""

    raw: bytes        # flags, length and data, as saved
    width: int        # bytes per frame: 0 (no data), 1, 2 or 4
    frames: int
    data: bytes       # the PCM bytes read (may be short of frames * width)


def _decode_bank_pcm(data: bytes, width: int, frames: int) -> list[array.array]:
    """Signed big-endian PCM as ``[array]``: 8-bit as 'b', 16- and 32-bit as 'h' (32-bit: the top 16 bits)."""
    if width == 0:
        return [array.array('b')]
    if width == 1:
        out = array.array('b', data[:frames])
        out.extend(bytes(frames - len(out)))
        return [out]
    if width == 4:
        whole = len(data) // 4 * 4
        pairs = bytearray(whole // 2)
        pairs[0::2] = data[0:whole:4]
        pairs[1::2] = data[1:whole:4]
        data = bytes(pairs)
    out = array.array('h')
    out.frombytes(data[:min(frames * 2, len(data) // 2 * 2)])
    if sys.byteorder == 'little':
        out.byteswap()
    out.extend([0] * (frames - len(out)))
    return [out]


def _encode_bank_entry(waveform: array.array, wide: bool) -> bytes:
    pcm = array.array('h' if wide else 'b', waveform)
    if wide and sys.byteorder == 'little':
        pcm.byteswap()
    return struct.pack('>2I', 2 if wide else 1, len(waveform)) + pcm.tobytes()


# How a cell's two effects play -------------------------------------------------------------
# Each effect becomes a command (named below); one stays in the cell's effect column and the
# other moves to its volume column when it fits there. A global command that fits nowhere is
# written at the end of its row, on the first channel with room.

_KINDS = ('ARPEGGIO', 'PORTAUP', 'PORTADOWN', 'TONEPORTA', 'VIBRATO', 'TONEPORTAVOL', 'VIBRATOVOL', 'TREMOLO',
          'PANNING8', 'OFFSET', 'VOLUMESLIDE', 'POSITIONJUMP', 'VOLUME', 'PATTERNBREAK', 'MODCMDEX', 'TEMPO',
          'GLOBALVOLUME', 'GLOBALVOLSLIDE', 'NONE', 'NONE', 'KEYOFF', 'SETENVPOSITION', 'NONE', 'NONE',
          'NONE', 'PANNINGSLIDE', 'NONE', 'NONE', 'NONE', 'NONE', 'NONE', 'ECHO', 'MIDI', 'MIDI', 'MIDI', 'MIDI')
_WEIGHTS = {kind: idx for idx, kind in enumerate((
    'NONE', 'SETENVPOSITION', 'KEYOFF', 'TREMOLO', 'VIBRATO', 'S3MCMDEX', 'MODCMDEX', 'MIDI', 'PANNINGSLIDE',
    'PANNING8', 'PORTAUP', 'PORTADOWN', 'VOLUMESLIDE', 'VIBRATOVOL', 'VOLUME', 'OFFSET', 'ARPEGGIO', 'TONEPORTA',
    'TONEPORTAVOL', 'ECHO', 'CHANNELVOLUME', 'GLOBALVOLSLIDE', 'GLOBALVOLUME', 'TEMPO', 'SPEED', 'POSITIONJUMP',
    'PATTERNBREAK'))}
_ABSOLUTE = frozenset({'ARPEGGIO', 'PANNING8', 'OFFSET', 'POSITIONJUMP', 'VOLUME', 'PATTERNBREAK', 'SPEED', 'TEMPO',
                       'CHANNELVOLUME', 'GLOBALVOLUME', 'KEYOFF', 'SETENVPOSITION', 'MIDI', 'ECHO'})
_TONE_PORTAMENTO_STEPS = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)


def _translate(command: int, param: int) -> tuple[str, int]:
    """The command one stored effect plays as: ``(kind, param)``."""
    kind = _KINDS[command] if command <= _LAST_COMMAND else 'NONE'
    if kind == 'ARPEGGIO' and param == 0:
        kind = 'NONE'
    elif kind == 'PATTERNBREAK':
        param = (param >> 4) * 10 + (param & 0x0F)
    elif kind in ('VOLUMESLIDE', 'TONEPORTAVOL', 'VIBRATOVOL'):
        if param & 0xF0 not in (0x00, 0xF0) and param & 0x0F != 0x0F:
            param &= 0xF0                                  # both nibbles: the slide up wins
    elif kind == 'GLOBALVOLUME':
        param = param * 2 if param <= 64 else 128
    elif kind == 'MODCMDEX':
        sub = param & 0xF0
        if sub == 0x30:
            kind, param = 'S3MCMDEX', 0x9F                 # play backwards
        elif sub == 0x40:
            kind, param = 'S3MCMDEX', 0xC0                 # sound off
        elif sub == 0x50 and param & 0x0F <= 1:
            kind, param = 'CHANNELVOLUME', 0x00 if param == 0x50 else 0x40
        elif sub == 0x70:
            kind, param = 'S3MCMDEX', 0xA0 | (param & 0x0F)
    elif kind == 'TEMPO' and param <= 0x1F:
        kind = 'SPEED'
    elif kind == 'MIDI':
        param = 128 + (command - 32) * 32 + param // 8
    return kind, param


def _fits_volume_column(kind: str, param: int, force: bool) -> bool:
    """Whether a command can move to the volume column (with ``force``, also at a loss of precision)."""
    if kind in ('VOLUME', 'PANNING8'):
        return True
    if kind in ('PORTAUP', 'PORTADOWN'):
        return force or (not param & 3 and param < 0xE0)
    if kind == 'TONEPORTA':
        return param >= 0xF0 or force or param in _TONE_PORTAMENTO_STEPS
    if kind == 'VIBRATO':
        return force or (param & 0x0F <= 9 and not param & 0xF0)
    if kind == 'VOLUMESLIDE':
        lo, hi = param & 0x0F, param & 0xF0
        return bool(param) and (lo == 0 or hi == 0 or lo == 0x0F or hi == 0xF0)
    if kind == 'S3MCMDEX':
        return param & 0xF0 == 0x80 or (param & 0xF0 == 0x90 and param >= 0x9E and force)
    if kind == 'MODCMDEX':
        return param & 0xF0 in (0x80, 0xA0, 0xB0)
    return False


def _is_global(kind: str, param: int) -> bool:
    if kind in ('POSITIONJUMP', 'PATTERNBREAK', 'SPEED', 'TEMPO', 'GLOBALVOLUME', 'GLOBALVOLSLIDE', 'MIDI', 'ECHO'):
        return True
    if kind == 'MODCMDEX':
        return param & 0xF0 in (0x00, 0x60, 0xE0)
    if kind == 'S3MCMDEX':
        return param & 0xF0 in (0x60, 0x90, 0xB0, 0xE0)
    return False


@functools.lru_cache(maxsize=8192)
def _played_cell(c1: int, p1: int, c2: int, p2: int) -> tuple[tuple[str, int], tuple[str, int] | None]:
    """``(effect column, lost global command or None)`` a cell plays.

    ``c1``/``p1`` are the stored second pair (``effect2``), ``c2``/``p2`` the first (``effect``).
    """
    k1, q1 = _translate(c1, p1)
    k2, q2 = _translate(c2, p2)
    if k2 == 'VOLUME' or (k2 == 'NONE' and k1 != 'VOLUME'):
        k1, q1, k2, q2 = k2, q2, k1, q1
    elif k1 == 'TONEPORTA' and k2 == 'OFFSET' and q2 == 0:
        k2 = 'NONE'
    elif k2 == 'TONEPORTA' and k1 == 'OFFSET' and q1 == 0:
        k1 = 'NONE'
    if k1 == k2 and k1 in _ABSOLUTE:
        k2 = 'NONE'
    for n in range(4):
        if k1 == 'NONE' or _fits_volume_column(k1, q1, n > 1):
            return (k2, q2), None
        k1, q1, k2, q2 = k2, q2, k1, q1
    if _WEIGHTS[k1] > _WEIGHTS[k2]:
        k1, q1, k2, q2 = k2, q2, k1, q1
    if k2 == 'OFFSET':
        return (k1, q1), None                       # the offset moves to the volume column
    lost = (k1, q1)
    return (k2, q2), lost if _is_global(*lost) else None


def _write_lost(row: dict[int, tuple[str, int]], command: tuple[str, int], n_channels: int) -> None:
    """Place a lost global command on a loaded row: nothing if the row has the command; else the first free
    channel, else the first one whose volume or panning command can move to the volume column."""
    kind = command[0]
    if any(value[0] == kind for value in row.values()):
        return
    for ch in range(n_channels):
        if ch not in row:
            row[ch] = command
            return
    for ch in range(n_channels):
        if row[ch][0] in ('VOLUME', 'PANNING8'):
            row[ch] = command
            return


def _loaded_rows(stream: bytes, n_rows: int, n_channels: int) -> list[dict[int, tuple[str, int]]]:
    """The effect column of each row of a packed pattern once loaded: ``rows[row] = {channel: (kind, param)}``."""
    rows: list[dict[int, tuple[str, int]]] = [{} for _ in range(n_rows)]
    size = len(stream)
    pos = row = 0
    current = rows[0] if rows else {}
    lost: list[tuple[str, int]] = []
    while pos < size:
        ch = stream[pos]
        pos += 1
        if ch == 0:
            for command in lost:
                _write_lost(current, command, n_channels)
            lost = []
            row += 1
            if row >= n_rows:
                break
            current = rows[row]
            continue
        flags = stream[pos] if pos < size else 0
        pos += 1
        pos += (flags & 1) + ((flags >> 1) & 1)
        if not flags & 0x3C:
            continue
        values = []
        for bit in (0x04, 0x08, 0x10, 0x20):
            if flags & bit:
                values.append(stream[pos] if pos < size else 0)
                pos += 1
            else:
                values.append(0)
        c2, p2, c1, p1 = values
        main, lost_command = _played_cell(c1, p1, c2, p2)
        if ch <= n_channels:
            if main[0] == 'NONE':
                current.pop(ch - 1, None)
            else:
                current[ch - 1] = main
        if lost_command is not None:
            lost.insert(0, lost_command)          # the last one of a kind wins
    return rows


def _timing_commands(row: dict[int, tuple[str, int]]) -> list[tuple[int, str, int]]:
    """A loaded row's speed, tempo, jump, break, loop and row-delay commands, for the playback simulation."""
    out = []
    delay = None
    for ch in sorted(row):
        kind, param = row[ch]
        if kind == 'SPEED':
            out.append((ch, 'A', param))
        elif kind == 'TEMPO':
            out.append((ch, 'T', param))
        elif kind == 'POSITIONJUMP':
            out.append((ch, 'B', param))
        elif kind == 'PATTERNBREAK':
            out.append((ch, 'C', param))
        elif kind == 'MODCMDEX' and param & 0xF0 == 0x60:
            out.append((ch, 'S', 0xB0 | (param & 0x0F)))
        elif kind == 'MODCMDEX' and param & 0xF0 == 0xE0:
            delay = (ch, 'S', param)              # the rightmost row delay counts
    if delay is not None:
        out.append(delay)
        out.sort(key=lambda item: item[0])
    return out


_ROW_RULES = ("DBM moves a global command a cell cannot play to the first channel of its row whose effect is free, "
              "and drops it when the row already has that command (any Exx for an Exx); only the rightmost EEx of "
              "a row counts.")

# The song and (sequence position, row) an effect helper is writing into, while it runs (see DBMSong._column_plays).
_HELPER_ROW: contextvars.ContextVar[tuple[object, int, int] | None] = contextvars.ContextVar('_HELPER_ROW',
                                                                                             default=None)


@functools.lru_cache(maxsize=4096)
def _stored_bytes(text: str) -> tuple[int, int] | None:
    """``(command, parameter)`` of an effect text as cells store it (``F03``), or None for any other text."""
    try:
        command, param = _effect_bytes(text)
    except ValueError:
        return None
    return (command, param) if len(text) == 3 and param <= 0xFF and _effect_text(command, param) == text else None


def _row_timing(cells: list[tuple[int, int, int, int]], n_channels: int) -> collections.Counter:
    """The timing commands a row plays, from each cell's effect bytes ``(c1, p1, c2, p2)`` (see :func:`_played_cell`),
    as :func:`_loaded_rows` reads them: ``(channel, letter, param)``, the channel only for a loop (the other
    commands act on the whole song from any channel; ``-1``)."""
    played: dict[int, tuple[str, int]] = {}
    lost: list[tuple[str, int]] = []
    for ch, cell in enumerate(cells):
        if any(cell):
            main, lost_command = _played_cell(*cell)
            if main[0] != 'NONE':
                played[ch] = main
            if lost_command is not None:
                lost.insert(0, lost_command)          # the last one of a kind wins
    for command in lost:
        _write_lost(played, command, n_channels)
    return collections.Counter((ch if letter == 'S' and param >> 4 == 0xB else -1, letter, param)
                               for ch, letter, param in _timing_commands(played))


def _timing_text(command: tuple[int, str, int]) -> str:
    """A timing command of :func:`_row_timing`, in words."""
    ch, letter, param = command
    if letter == 'S':
        return f"loop E6{param & 0x0F:X} on channel {ch}" if param >> 4 == 0xB else f"row delay EE{param & 0x0F:X}"
    return {'A': f"speed F{param:02X}", 'T': f"tempo F{param:02X}", 'B': f"jump B{param:02X}",
            'C': f"break to row {param}"}[letter]


# The song's parts ---------------------------------------------------------------------------

class DBMNote(Note):
    """A DigiBooster Pro cell: a note, an instrument and two effects (``C-5 01 F06 A0F``)."""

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


class DBMSample(Sample):
    """The sample of a DigiBooster Pro instrument: its data, volume, rate and loop.

    ``volume`` is 0-64; ``rate`` (Hz) is DigiBooster's: ``C-5`` plays the
    sample at ``rate * 8303 / 8363``. Loops are in frames. The name is the
    instrument's (``name`` here is not stored).
    """

    def __init__(self):
        super().__init__()
        self.volume = 64
        self.rate = 8363
        self.loop_type = Sample.LOOP_NONE
        self.is_16bit = False


class DBMEnvelope:
    """An instrument's volume or panning envelope: ``nodes`` are up to 32 ``(tick, value)`` points.

    Volume values are 0-64; panning values -128 (left) to 128 (right) in files
    of version 3 and later, 0-64 (32 = centre) before. ``sustain_point`` and
    ``sustain2_point`` are points held while the note is held (when ``sustain``
    / ``sustain2``); ``loop_start``-``loop_end`` the points looped (when ``loop``).
    """

    def __init__(self) -> None:
        self.enabled = True
        self.nodes: list[tuple[int, int]] = []
        self.sustain = False
        self.sustain_point = 0
        self.sustain2 = False
        self.sustain2_point = 0
        self.loop = False
        self.loop_start = 0
        self.loop_end = 0

    def __repr__(self) -> str:
        return f"DBMEnvelope({'on' if self.enabled else 'off'}, {len(self.nodes)} nodes)"

    def _fields(self) -> tuple:
        return (self.enabled, tuple(self.nodes), self.sustain, self.sustain_point, self.sustain2,
                self.sustain2_point, self.loop, self.loop_start, self.loop_end)


class DBMInstrument:
    """A DigiBooster Pro instrument: a name, a panning, envelopes and one sample (:class:`DBMSample`).

    ``panning`` is -128 (left) to 128 (right); every note of the instrument
    starts there. ``volume_envelope`` / ``panning_envelope`` are
    :class:`DBMEnvelope` objects, or None.
    """

    def __init__(self) -> None:
        self.name = ''
        self.panning = 0
        self.sample = DBMSample()
        self.volume_envelope: DBMEnvelope | None = None
        self.panning_envelope: DBMEnvelope | None = None

    def __repr__(self) -> str:
        return f"DBMInstrument({self.name!r}, {self.sample._frame_count()} frames)"

    def _record_fields(self) -> tuple:
        smp = self.sample
        return (self.name, self.panning, smp.volume, smp.rate, smp.loop_type, smp.repeat_point, smp.repeat_len)


@dataclass
class DBMSequence:
    """One of a DigiBooster Pro module's songs: a name (44 characters) and an order list.

    ``order_list_raw`` holds the stored entries, pattern numbers with ``0xFFFE``
    (skip this entry) and ``0xFFFF`` (end of the song); ``pattern_seq`` the
    orders played (up to the first ``0xFFFF``, without ``0xFFFE``). Edit the
    selected sequence through the song (``pattern_seq``, ``add_to_sequence``,
    ...), which keeps both in step.
    """

    name: str = ''
    order_list_raw: list[int] = field(default_factory=list)
    pattern_seq: list[int] = field(default_factory=list)


class _DBMVolumes(_scaling._Volumes):
    """``scale_volume`` for DBM: ``Cxx`` (0-64) and slides in both effect columns; samples by instrument number."""

    def key(self, instrument, period):
        return instrument if 1 <= instrument <= len(self.song.instruments) else None

    def explicit(self, note):
        out = []
        for where in DBMSong._EFFECT_COLUMNS:
            text = getattr(note, where)
            info = _scaling._decode(text, self.fmt) if text else None
            if info is not None and info.name == 'volume':
                out.append((where, min(info.value, 64)))
        return out

    def write(self, note, where, value):
        setattr(note, where, f"C{value:02X}")

    def slides(self, note, factor):
        out = []
        for where in DBMSong._EFFECT_COLUMNS:
            text = getattr(note, where)
            info = _scaling._decode(text, self.fmt) if text else None
            if info is None or info.name not in _scaling._VOLUME_SLIDES:
                continue
            arg = _scaling.scale_slide_arg(info.arg, factor, True, info.is_extended)
            new = f"{info.raw[0]}{arg:02X}"
            out.append((lambda note=note, where=where, new=new: setattr(note, where, new))
                       if new != info.raw else (lambda: None))
        return out

    def free_place(self, note):
        return 'effect' if not note.effect else 'effect2' if not note.effect2 else None


_DBMSongT = TypeVar('_DBMSongT', bound='DBMSong')   # copy() returns the song's own class


class DBMSong(_MultiSequenceMixin, InstrumentMemoryMixin, _PlaceholderPatterns):
    """A DigiBooster Pro module (``.dbm``). See the module docstring for the format."""

    ROWS = 64
    MIN_ROWS = 1
    MAX_ROWS = 1024
    MAX_CHANNELS = 128
    MAX_INSTRUMENTS = 255
    MAX_PATTERNS = 1024
    MAX_ORDERS = 1024
    MAX_SEQUENCES = 50
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SEQUENCES = MAX_SEQUENCES
    _MAX_SEQUENCE_NAME = _SONG_NAME
    _SEQUENCE_CLASS = DBMSequence
    _ORDER_SKIP = _ORDER_SKIP
    _ORDER_END = _ORDER_END
    _FORMAT_NAME = 'DBM'
    _NOTE_OCTAVES = (1, 9)
    _NOTE_SPECIALS = ('off',)
    _EFFECT_LETTERS = _COMMANDS
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = True
    _EFFECT_EXAMPLE = 'F06'
    _CELL_INSTRUMENT_MAX = 255
    _MAX_SPEED = 31
    _MIN_TEMPO_COMMAND = 0x20
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'G', 'H', 'E0', 'E6', 'EE', 'V', 'W', 'X', 'Y', 'Z'})
    _EFFECT_COLUMNS = ('effect', 'effect2')
    _VOLUMES = _DBMVolumes
    _SAMPLE_TUNING_FIELDS = ('rate',)
    _DIFF_SKIP_ITEM = Song._DIFF_SKIP_ITEM | {'sample'}

    def __init__(self) -> None:
        """Create an empty 4-channel DigiBooster Pro module with one 64-row pattern and no instruments."""
        super().__init__()
        self.songname = ''
        self.version = _DEFAULT_VERSION
        self.instruments: list[DBMInstrument] = []
        self.load_warnings: list[str] = []
        self._n_channels = 4
        self._reserved = b'\x00\x00'
        self._layout: list = [tag for tag in _ORDER if tag not in (b'VENV', b'PENV', b'PNAM', b'DSPE')]
        self._loaded_states: dict | None = None
        self._raw: dict = {}
        self._bank: list[_BankEntry] = []
        self._bank_free: frozenset[int] = frozenset()   # stored samples no instrument used when loaded
        self._bank_token = object()
        self._dspe: list | None = None
        self._pnam_key: tuple | None = None
        self._trailer = b''
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving DBM songs."""
        return 'dbm'

    def _tracker_text(self) -> str:
        return f"DigiBooster Pro {self.version >> 8:x}.{self.version & 0xFF:02x}"

    def copy(self: _DBMSongT) -> _DBMSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    @property
    def samples(self) -> list[DBMSample]:
        """Every instrument's sample, in instrument order (sample ``n`` is instrument ``n``'s)."""
        return [inst.sample for inst in self.instruments]

    def _all_samples(self) -> list:
        return self.samples

    # Song settings --------------------------------------------------------------------

    initial_speed = property(lambda self: 6, doc="Ticks per row at the start of the song (always 6).")
    initial_tempo = property(lambda self: 125, doc="Tempo (BPM) at the start of the song (always 125).")

    @property
    def default_speed(self) -> int:
        """Ticks per row the song starts with (6 unless the first row sets another with ``Fxx``)."""
        first = next(self.iter_playback_rows(), None)
        return first.speed if first is not None else 6

    @property
    def default_tempo(self) -> int:
        """Tempo (BPM) the song starts with (125 unless the first row sets another with ``Fxx``)."""
        first = next(self.iter_playback_rows(), None)
        return round(first.tempo) if first is not None else 125

    def set_default_speed(self, speed: int) -> None:
        """Make the selected song start at ``speed`` ticks per row (1-31) with an ``F01``-``F1F`` on its first row.

        See :meth:`set_default_tempo`.
        """
        self._set_first_row_f(speed, 1, 31, 'speed')

    def set_default_tempo(self, bpm: int) -> None:
        """Make the selected song start at ``bpm`` (32-255) with an ``Fxx`` on its first row.

        The file stores no starting speed or tempo, so this writes the effect on
        row 0 of the first pattern the song plays (orders naming a missing or
        unplayed pattern are skipped): it updates the ``Fxx`` already setting
        the tempo there, or uses the first channel with both effect columns
        empty. That pattern sets the tempo again each time it is played.

        :raises ValueError: ``bpm`` is out of range, the song plays no pattern, or no channel on that row is free.
        """
        self._set_first_row_f(bpm, 32, 255, 'tempo')

    def _first_played_pattern(self, seq: DBMSequence) -> int | None:
        """The pattern a song starts with: its first order naming a pattern that plays (None if none does)."""
        return next((p for p in seq.pattern_seq if isinstance(p, int) and 0 <= p < len(self.patterns)
                     and self._skipped_bytes(self.patterns[p]) is None), None)

    def _first_row_cells(self) -> list[DBMNote]:
        first = self._first_played_pattern(self._seq())
        if first is None:
            raise ValueError("The selected song plays no pattern; add one before setting its starting speed or tempo.")
        pat = self.patterns[first]
        return cast('list[DBMNote]', [pat.data[ch][0] for ch in range(pat.n_channels)])

    def _set_first_row_f(self, value: int, lo: int, hi: int, what: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise ValueError(f"Invalid DBM {what} {value!r} (expected {lo}-{hi}).")
        cells = self._first_row_cells()
        same = [(cell, where) for cell in cells for where in self._EFFECT_COLUMNS
                if _f_kind(getattr(cell, where)) == what]
        free = [(cell, 'effect') for cell in cells if not cell.effect and not cell.effect2]
        if not same and not free:
            raise ValueError(f"Row 0 of the first pattern has an effect on every channel; "
                             f"free one to set the starting {what}.")
        cell, where = same[-1] if same else free[0]
        setattr(cell, where, f"F{value:02X}")
        self._on_mutation()

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """The starting tempo of every song for ``scale_tempo``: 125, unless the first row sets one.

        Where a song's first row sets no tempo, ``Fxx`` for the scaled tempo is
        written there (on a channel whose effect columns are both free).
        """
        new = _scaling.scaled(125, factor)
        if new == 125:
            return None
        targets: list[tuple[Note, int]] = []
        for idx, seq in enumerate(self.sequences):
            first = self._first_played_pattern(seq)
            if first is None:
                continue
            pat = self.patterns[first]
            cells = [pat.data[ch][0] for ch in range(pat.n_channels)]
            if any(_f_kind(getattr(cell, where)) == 'tempo' for cell in cells for where in self._EFFECT_COLUMNS):
                continue
            if not 32 <= new <= 255:
                errors.append(f"the starting tempo 125 would become {new} (expected 32-255)")
                return None
            free = next((cell for cell in cells if not cell.effect and not cell.effect2), None)
            if free is None:
                errors.append(f"song {idx}: row 0 of pattern {first} has no free channel for the starting tempo")
                return None
            if all(cell is not free for cell, _ in targets):
                targets.append((free, idx))
        if not targets:
            return None

        def apply() -> None:
            for cell, _ in targets:
                cell.effect = f"F{new:02X}"
        return apply

    @staticmethod
    def _check_text(text: str, limit: int, what: str) -> None:
        """Refuse text longer than its field (one byte per character once saved; ``save`` warns about non-Latin-1)."""
        if not isinstance(text, str):
            raise TypeError(f"{what} must be a string (got {text!r}).")
        if len(text) > limit:
            raise ValueError(f"{what} {text!r} is longer than {limit} characters.")

    def set_songname(self, song_name: str):
        """Set the module's title (at most 44 characters)."""
        self._check_text(song_name, _SONG_NAME, 'Song name')
        self.songname = song_name

    # Channels -------------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Number of channels (1-128)."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def _check_channel(self, channel: int) -> None:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (1-128)."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n!r} (DBM supports 1-{self.MAX_CHANNELS}).")
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while self.n_channels > n:
            self.remove_channel(self.n_channels - 1)

    def add_channel(self, count: int = 1) -> None:
        """Append ``count`` empty channels to every pattern (up to 128)."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} (DBM supports 1-{self.MAX_CHANNELS}).")
        for pat in self.patterns:
            for _ in range(count):
                pat.data.append([DBMNote() for _ in range(pat.n_rows)])
            pat.n_channels += count
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Delete a channel from every pattern; later channels move one place left (with their echo setting)."""
        self._check_channel(channel)
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        if self._dspe is not None and channel < len(self._dspe[0]):
            del self._dspe[0][channel]
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        if self._dspe is not None:
            mask = self._dspe[0]
            if max(ch1, ch2) < len(mask) or min(ch1, ch2) < len(mask):
                mask.extend([1] * (max(ch1, ch2) + 1 - len(mask)))   # channels past the mask have no echo
                mask[ch1], mask[ch2] = mask[ch2], mask[ch1]

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [DBMNote() for _ in range(pat.n_rows)]
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern (global effects stay)."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [DBMNote(effect=self._preserved_effect(note.effect),
                                         effect2=self._preserved_effect(note.effect2))
                                 for note in pat.data[channel]]
        self._on_mutation()

    # Patterns and cells ---------------------------------------------------------------

    def _new_pattern(self, n_rows: int = ROWS) -> Pattern:
        return Pattern._from_cells(n_rows, self.n_channels, DBMNote, {})

    def _check_rows(self, n_rows: int) -> None:
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not self.MIN_ROWS <= n_rows <= self.MAX_ROWS:
            raise ValueError(f"Invalid DBM pattern row count {n_rows!r} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new empty pattern (1-1024 rows) and add it to the selected song's orders; return its index."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        self.pattern_seq.append(len(self.patterns) - 1)
        self._sequence_changed()
        self._on_mutation()
        return len(self.patterns) - 1

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the row count (1-1024) of the pattern at a sequence position; rows are cut or added at the end."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows != pat.n_rows:       # (a resize to the rows it has changes nothing)
            for column in pat.data:
                del column[n_rows:]
                column.extend(DBMNote() for _ in range(n_rows - len(column)))
            pat.n_rows = n_rows
            self._own_pattern(pat)     # a resized placeholder is saved (and played), with its rows
        self._on_mutation()

    @staticmethod
    def _is_placeholder(pat: Pattern) -> bool:
        # A stored pattern of 0 or more than 4096 rows (see _skipped_bytes).
        return getattr(pat, '_dbm_skipped', None) is not None

    def _own_pattern(self, pat: Pattern) -> None:
        pat._dbm_skipped = None        # an ordinary pattern from now on: saved and played even when blank

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        super()._check_copied_pattern(pat, src_pattern_idx)   # the copy of a placeholder is saved (and played)
        pat.__dict__.pop('_dbm_index', None)

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[DBMNote() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    @staticmethod
    def _skipped_bytes(pat: Pattern) -> bytes | None:
        """The stored bytes of a loaded pattern that is not played (0 rows, or more than 4096) while it is blank.

        Such a pattern loads as a blank 64-row placeholder and saves back as
        stored (one cut short by the end of the file: with the size of what is
        left, or as an empty pattern of 0 rows if its header is cut); once
        written into (or resized) it is an ordinary pattern, even when cleared
        again, and so is a copy of one.
        """
        raw = getattr(pat, '_dbm_skipped', None)
        if raw is None:
            return None
        cells = pat._stored_cells()
        if cells is not None:
            return raw if not cells else None
        return raw if all(cell.is_empty() for column in pat.data for cell in column) else None

    def _cell(self, sequence_idx: int, channel: int, row: int) -> DBMNote:
        pat = self._get_sequence_pattern(sequence_idx)
        for what, value in (("channel", channel), ("row", row)):
            if not _is_int(value):
                raise TypeError(f"Invalid {what} index {value!r} (expected an int).")
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels - 1}).")
        return pat.data[channel][row]

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> DBMNote:
        """Return the stored cell at a sequence position, row and channel (instrument as stored, 0 = none)."""
        return self._cell(sequence_idx, channel, row)

    def _canonical_note(self, period: object) -> str:
        text = super()._canonical_note(period)
        if text == 'C-1':
            raise ValueError("Invalid DBM note 'C-1': DigiBooster's lowest note is 'C#1' (its C-1 byte means "
                             "'no note').")
        return text

    def _canonical_effect(self, effect: str) -> str:
        text = super()._canonical_effect(effect)
        return '' if text == '000' else text   # 000 is stored as no effect

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, effect2: str | None = None) -> None:
        """Write a note into a pattern slot.

        ``period`` is a note from ``C#1`` to ``B-9``, ``'off'`` or ``''``;
        ``instrument_idx`` an instrument 1-255 (0: none). Without ``effect`` /
        ``effect2`` the cell keeps its current one; ``''`` clears it unless it is
        a global effect (speed, tempo, jump, break, pattern loop or delay, global
        volume, echo), which is kept.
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
        self._get_sequence_pattern(sequence_idx).data[channel][row] = DBMNote(
            instrument_idx, period, *cast('list[str]', effects))   # each one set above
        self._on_mutation()

    def set_note_rc(self, sequence_idx: int, row: int, channel: int, instrument_idx: int, period: str,
                    effect: str | None = None, effect2: str | None = None) -> None:
        """Write a DBM note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, effect2)

    @staticmethod
    def _played_f(note_or_effect, kind: str) -> int | None:
        """The parameter of the ``Fxx`` of ``kind`` a cell plays: when both columns hold one, ``effect2``'s."""
        for text in reversed(DBMSong._cell_effects(note_or_effect)):
            if _f_kind(text) == kind:
                return int(text[1:], 16)
        return None

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """The tempo a cell (either column) or an effect sets (``F20``-``FFF``), or None.

        When both columns of a cell set the tempo, the second (``effect2``) plays.
        """
        return DBMSong._played_f(note_or_effect, 'tempo')

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a cell (either column) or an effect sets (``F01``-``F1F``), or None.

        When both columns of a cell set the speed, the second (``effect2``) plays;
        ``F00`` there sets nothing, and the first column's speed is lost.
        """
        return DBMSong._played_f(note_or_effect, 'speed') or None

    # Where the effect helpers write: the row as playback reads it (see the module docstring)

    def _write_named_effect(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                            if_occupied: str = 'replace') -> int | None:
        """Write the named effect as the base method does; a command already in the cell counts as written only
        where it plays on its row (see :meth:`_column_plays`)."""
        token = _HELPER_ROW.set((self, sequence_idx, row))
        try:
            return super()._write_named_effect(sequence_idx, channel, row, name, value, if_occupied=if_occupied)
        finally:
            _HELPER_ROW.reset(token)

    def _column_plays(self, note, channel: int, column: str) -> bool:
        """Whether ``note`` plays the timing commands its ``column`` plays on its own (see the base method); in
        the cell an effect helper writes into, also on its row: a command the cell loses moves to another
        channel or does not play, and of two row delays the rightmost counts (see :meth:`_row_conflict`)."""
        plays = super()._column_plays(note, channel, column)
        writing = _HELPER_ROW.get()
        if plays and writing is not None and writing[0] is self:
            _, sequence_idx, row = writing
            if self._get_sequence_pattern(sequence_idx).data[channel][row] is note:
                return self._row_conflict(sequence_idx, channel, row, column, getattr(note, column)) is None
        return plays

    def _cell_bytes(self, effect: str, effect2: str, channel: int, row: int) -> tuple[int, int, int, int]:
        """A cell's effect bytes as :func:`_played_cell` takes them: ``(c1, p1, c2, p2)``, ``effect2`` first."""
        first = _stored_bytes(effect) if effect else (0, 0)
        second = _stored_bytes(effect2) if effect2 else (0, 0)
        if first is None or second is None:             # not as stored: as saving reads it
            where = f"Channel {channel}, row {row}"
            first, second = self._encode_effect(effect, where), self._encode_effect(effect2, where)
        return (*second, *first)

    def _row_conflict(self, sequence_idx: int, channel: int, row: int, column: str, new: str) -> str | None:
        """Why ``new`` written into a cell's ``column`` would change what the rest of its row plays, or not play
        itself; or None.

        A global command a cell loses moves to the first channel of its row whose effect is free, unless the row
        has that command (any ``Exx`` for an ``Exx``), and only the rightmost ``EEx`` of a row counts, so a
        write can stop a command of another cell, or move a loop to another channel (which loops from that
        channel's loop start). ``new`` must play (a loop on its own channel), and the row's other timing
        commands must keep playing (a loop on its channel), unless ``new`` sets what they set.
        """
        data = self._get_sequence_pattern(sequence_idx).data
        n_channels = len(data)
        target = data[channel][row]
        effect, effect2 = (new, target.effect2) if column == 'effect' else (target.effect, new)
        if not (effect and effect2) and new[:2] != 'EE':
            for ch in range(n_channels):
                cell = data[ch][row]
                if cell.effect and cell.effect2:
                    break
            else:
                return None             # no cell loses a command and no row delay competes: each plays its own
        before = []
        for ch in range(n_channels):
            cell = data[ch][row]
            before.append(self._cell_bytes(cell.effect, cell.effect2, ch, row)
                          if cell.effect or cell.effect2 else (0, 0, 0, 0))
        after = list(before)
        after[channel] = self._cell_bytes(effect, effect2, channel, row)
        alone = [(0, 0, 0, 0)] * n_channels
        alone[channel] = self._cell_bytes(new, '', channel, row)
        played, plays = _row_timing(after, n_channels), _row_timing(alone, n_channels)
        if plays - played:
            loop = any(command[0] >= 0 for command in plays)
            return f"{new} would not play" + (f" on channel {channel}" if loop else "")
        sets = {_timing_kind(command[1:]) for command in plays}
        stopped = [command for command in sorted((_row_timing(before, n_channels) - played).elements())
                   if _timing_kind(command[1:]) not in sets]
        if stopped:
            return f"{new} would stop or move the row's {', '.join(map(_timing_text, stopped))}"
        return None

    def _playing_place(self, sequence_idx: int, channel: int, row: int, column: str, new: str,
                       policy: str) -> tuple[int, str]:
        """``(channel, column)`` to write ``new`` into instead of the cell's ``column``, so that the cell's effect
        columns (see :meth:`_column_conflict`) and its row (see :meth:`_row_conflict`) keep playing what they play.

        A command that loses to the same kind of command in the other column goes there (``'replace'``,
        ``'free_channel'``); with ``'free_channel'`` a global effect moves to a free channel; otherwise
        ``ValueError``.
        """
        note = self.get_note_raw(sequence_idx, row, channel)

        def conflict(cell_column: str) -> tuple[str, str] | None:
            problem = self._column_conflict(note, channel, cell_column, new)
            if problem is not None:
                return f"{problem}.", "the other column with set_effect"
            problem = self._row_conflict(sequence_idx, channel, row, cell_column, new)
            return None if problem is None else (f"{problem}. {_ROW_RULES}", "one of the cells involved")

        found = conflict(column)
        if found is None:
            return channel, column
        kind = self._global_effect_kind(new)
        if kind and policy in ('replace', 'free_channel'):
            for other in self._EFFECT_COLUMNS:
                held = getattr(note, other)
                if other != column and held and self._global_effect_kind(held) == kind and conflict(other) is None:
                    return channel, other
        if kind and policy == 'free_channel':
            return self._free_effect_channel(sequence_idx, channel, row, new), 'effect'
        problem, what = found
        hint = "Use a free channel (if_occupied='free_channel'), or clear" if kind else "Clear"
        raise ValueError(f"{_cell_place(sequence_idx, channel, row)}: {problem} {hint} {what} first.")

    def _write_in_second_column(self, sequence_idx: int, channel: int, row: int, new: str) -> None:
        """Write ``new`` into the cell's free second column (``if_occupied='second_column'``) where its row keeps
        playing what it plays (see :meth:`_row_conflict`)."""
        if not self.get_note_raw(sequence_idx, row, channel).effect2:
            problem = self._row_conflict(sequence_idx, channel, row, 'effect2', new)
            if problem is not None:
                raise ValueError(f"{_cell_place(sequence_idx, channel, row)}: {problem}; not writing {new} "
                                 f"(if_occupied='second_column'). {_ROW_RULES}")
        super()._write_in_second_column(sequence_idx, channel, row, new)

    def _free_effect_channel(self, sequence_idx: int, channel: int, row: int, new: str) -> int:
        """The nearest channel (right first) whose effect columns are free on this row, for a global effect, where
        ``new`` plays and the row keeps playing what it plays (see :meth:`_row_conflict`): a command the row
        moves to a free channel keeps playing (a loop on its channel, with its loop start) unless ``new`` sets
        what it sets.
        """
        super()._free_effect_channel(sequence_idx, channel, row, new)   # checks new, and that a channel is free
        problems = []
        for other in list(range(channel + 1, self.n_channels)) + list(range(channel - 1, -1, -1)):
            note = self.get_note_raw(sequence_idx, row, other)
            if note.effect or note.effect2 or not self._channel_plays_effects(other):
                continue
            problem = self._row_conflict(sequence_idx, other, row, 'effect', new)
            if problem is None:
                return other
            problems.append(f"channel {other}: {problem}")
        for ch in range(self.n_channels):
            note = self.get_note_raw(sequence_idx, row, ch)
            if note.effect and note.effect2 and _played_cell(*self._cell_bytes(note.effect, note.effect2, ch, row))[1]:
                problems.append(f"channel {ch} holds {note.effect} and {note.effect2}")
        raise ValueError(f"Sequence position {sequence_idx}, row {row}: {new} on any free channel would stop or move "
                         f"a global command the row plays, or not play itself ({'; '.join(problems)}). {_ROW_RULES} "
                         "Clear one of the cells involved first.")

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64, with ``Cxx``."""
        self._check_range("volume", volume, 0, 64)
        return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_key_off(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Release the note (like a key-off note) after ``ticks`` ticks (``Kxx``)."""
        self._check_range("key-off tick", ticks, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'key_off', ticks, if_occupied=if_occupied)

    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace'):
        """DBM cells have no volume column."""
        raise NotImplementedError("DBM cells have no volume column; use set_volume (Cxx) or the second effect column.")

    # Instruments ----------------------------------------------------------------------

    def get_instrument(self, instrument_idx: int) -> DBMInstrument:
        """Return the instrument at a 1-based index."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if not 1 <= instrument_idx <= len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} (expected 1-{len(self.instruments)}).")
        return self.instruments[instrument_idx - 1]

    def list_instruments(self) -> list[DBMInstrument]:
        """Return the instruments in order."""
        return self.instruments

    def _check_instrument_room(self) -> None:
        if len(self.instruments) >= self.MAX_INSTRUMENTS:
            raise ValueError(f"DBM files hold at most {self.MAX_INSTRUMENTS} instruments.")

    def new_instrument(self, name: str = '') -> int:
        """Append an instrument with an empty sample and return its 1-based index."""
        self._check_instrument_room()
        self._check_text(name, _INST_NAME, 'Instrument name')
        inst = DBMInstrument()
        inst.name = name
        self.instruments.append(inst)
        self._on_mutation()
        return len(self.instruments)

    def remove_instrument(self, instrument_idx: int) -> None:
        """Empty an instrument (name, sample, panning and envelopes) without renumbering the others."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = DBMInstrument()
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

    def _copied_instrument(self, src: 'DBMSong', inst: DBMInstrument, instrument_idx: int) -> DBMInstrument:
        """A copy of ``inst`` (of ``src``): within one song the copy keeps sharing the stored sample data.

        A panning envelope copied between a file of version 3 or later (-128..128)
        and an older one (0-64, 32 = centre) is converted: ``old = (new + 128) / 4``.

        :raises ValueError: A panning envelope value has no exact equivalent in this song's range.
        """
        memo = {id(src._bank_token): src._bank_token} if src is self else {}
        env = inst.panning_envelope
        nodes = None
        if env is not None and src._signed_panning() != self._signed_panning():
            to_signed = self._signed_panning()
            nodes = []
            for tick, value in env.nodes:
                if to_signed:
                    exact = _is_int(value) and 0 <= value <= 64
                else:
                    exact = _is_int(value) and -128 <= value <= 128 and value % 4 == 0
                if not exact:
                    expected = "0-64" if to_signed else "a multiple of 4 from -128 to 128"
                    raise ValueError(
                        f"Instrument {instrument_idx}'s panning envelope point ({tick}, {value!r}) has no exact "
                        f"equivalent in this song: panning envelopes are -128..128 in DBM files of version 3 and "
                        f"later and 0-64 before (the source is version {src.version >> 8:x}, this song "
                        f"{self.version >> 8:x}); only {expected} converts.")
                nodes.append((tick, value * 4 - 128 if to_signed else (value + 128) // 4))
        copied = copy.deepcopy(inst, memo)
        if nodes is not None:
            assert copied.panning_envelope is not None   # nodes come from it
            copied.panning_envelope.nodes = nodes
            copied.panning_envelope.__dict__.pop('_dbm_raw', None)
        return copied

    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument, its sample included, and return the copy's number."""
        return self.copy_instrument_from(self, instrument_idx)

    def copy_instrument_from(self, src: 'DBMSong', instrument_idx: int) -> int:
        """Append a copy of another DBM song's instrument (its sample included); return its number here.

        A panning envelope copied between versions is converted (see ``version``):
        an older file's 0-64 becomes ``value * 4 - 128``, and a version 3 file's
        -128..128 becomes ``(value + 128) / 4``.

        :raises ValueError: A panning envelope value has no exact equivalent here
            (version 3 into an older file: values that are not multiples of 4).
        """
        self._check_same_format(src, 'copy_instrument_from')
        self._check_instrument_room()
        self.instruments.append(self._copied_instrument(src, src.get_instrument(instrument_idx), instrument_idx))
        self._on_mutation()
        return len(self.instruments)

    def copy_instruments_from(self, src: 'DBMSong', instrument_indices: list[int]) -> dict[int, int]:
        """Append copies of several of another DBM song's instruments; return ``{source number: new number}``."""
        return {idx: self.copy_instrument_from(src, idx) for idx in instrument_indices}

    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Set an instrument's name (at most 30 characters)."""
        self._check_text(name, _INST_NAME, 'Instrument name')
        self.get_instrument(instrument_idx).name = name

    def set_instrument_panning(self, instrument_idx: int, panning: int) -> None:
        """Set the panning every note of an instrument starts at: -128 (left) to 128 (right), 0 = centre."""
        self._check_range("instrument panning", panning, -128, 128)
        self.get_instrument(instrument_idx).panning = panning

    def _signed_panning(self) -> bool:
        """Whether panning envelope values are -128..128 (files of version 3 and later) rather than 0-64."""
        return self.version >= 0x300

    def _envelope_range(self, kind: str) -> tuple[int, int]:
        return (-128, 128) if kind == 'panning' and self._signed_panning() else (0, 64)

    def _set_envelope(self, instrument_idx: int, kind: str, points, sustain, sustain2, loop, enabled: bool) -> None:
        inst = self.get_instrument(instrument_idx)
        lo, hi = self._envelope_range(kind)
        nodes: list[tuple[int, int]] = []
        for point in points:
            tick, value = (point.frame, point.value) if hasattr(point, 'frame') else point
            self._check_range("envelope tick", tick, 0, 0xFFFF)
            self._check_range(f"{kind} envelope value", value, lo, hi)
            if nodes and tick <= nodes[-1][0]:
                raise ValueError("Envelope ticks must increase from one point to the next.")
            nodes.append((tick, value))
        if not 1 <= len(nodes) <= _ENV_POINTS:
            raise ValueError(f"A DBM envelope has 1-{_ENV_POINTS} points (got {len(nodes)}).")
        env = DBMEnvelope()
        env.enabled, env.nodes = bool(enabled), nodes
        last = len(nodes) - 1
        if sustain is not None:
            self._check_range("sustain point", sustain, 0, last)
            env.sustain, env.sustain_point = True, sustain
        if sustain2 is not None:
            self._check_range("second sustain point", sustain2, 0, last)
            env.sustain2, env.sustain2_point = True, sustain2
        if loop is not None:
            first, end = loop
            self._check_range("loop start point", first, 0, last)
            self._check_range("loop end point", end, first, last)
            env.loop, env.loop_start, env.loop_end = True, first, end
        setattr(inst, f"{kind}_envelope", env)
        self._on_mutation()

    def set_volume_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                            sustain2: int | None = None, loop: tuple[int, int] | None = None,
                            enabled: bool = True) -> None:
        """Shape each note's volume over time: 1-32 ``(tick, volume)`` points, volume 0-64.

        :param sustain: Index of a point held while the note is held, or None.
        :param sustain2: Index of a second such point, or None.
        :param loop: ``(first, last)`` point indices looped while the note plays, or None.
        """
        self._set_envelope(instrument_idx, 'volume', points, sustain, sustain2, loop, enabled)

    def set_panning_envelope(self, instrument_idx: int, points, *, sustain: int | None = None,
                             sustain2: int | None = None, loop: tuple[int, int] | None = None,
                             enabled: bool = True) -> None:
        """Move each note's panning over time: ``(tick, panning)`` points, -128 (left) to 128 (right) in
        files of version 3 and later, 0-64 (32 = centre) before (see ``version``)."""
        self._set_envelope(instrument_idx, 'panning', points, sustain, sustain2, loop, enabled)

    def clear_envelope(self, instrument_idx: int, kind: str) -> None:
        """Remove an instrument's ``'volume'`` or ``'panning'`` envelope."""
        if kind not in ('volume', 'panning'):
            raise ValueError(f"Invalid envelope {kind!r} (expected 'volume' or 'panning').")
        setattr(self.get_instrument(instrument_idx), f"{kind}_envelope", None)
        self._on_mutation()

    # Samples (numbered as their instruments) -------------------------------------------

    def get_sample(self, sample_idx: int) -> DBMSample:
        """Return the sample of instrument ``sample_idx`` (1-based)."""
        return self.get_instrument(sample_idx).sample

    def list_samples(self) -> list[DBMSample]:
        """Return every instrument's sample, in instrument order."""
        return self.samples

    def iter_samples(self, *, include_empty: bool = True) -> Iterator[SampleView]:
        """Yield a snapshot of every instrument's sample (``sample_idx`` is the instrument's number)."""
        for idx, inst in enumerate(self.instruments, start=1):
            smp = inst.sample
            length = smp._frame_count()
            if include_empty or length:
                yield SampleView(sample_idx=idx, name=inst.name, length=length, finetune=0, volume=smp.volume,
                                 loop_start=smp.repeat_point, loop_length=smp.repeat_len, instrument_idx=idx,
                                 instrument_sample_idx=1)

    def _target_instrument(self, instrument_idx: int | None, name: str | None) -> int:
        """The instrument a new sample goes to: ``instrument_idx``, or a new one (named ``name``)."""
        if instrument_idx is None:
            return self.new_instrument(name or '')
        self.get_instrument(instrument_idx)
        if name is not None:
            self.get_instrument(instrument_idx).name = name
        return instrument_idx

    def _store_sample(self, smp: DBMSample, instrument_idx: int | None, name: str | None) -> int:
        if instrument_idx is None:
            self._check_instrument_room()
        else:
            self.get_instrument(instrument_idx)
        idx = self._target_instrument(instrument_idx, name)
        inst = self.get_instrument(idx)
        own = getattr(smp, '_dbm_ref', (None, 0))[0] is self._bank_token
        if not own and hasattr(inst.sample, '_dbm_ref'):
            smp._dbm_ref = inst.sample._dbm_ref   # its stored data is rewritten in place if no other uses it
        inst.sample = smp
        self._on_mutation()
        return idx

    def load_sample(self, fname: FileSource, name: str | None = None, *, instrument_idx: int | None = None) -> int:
        """Load a WAV file as the sample of an instrument and return the instrument's number.

        The sample goes to ``instrument_idx`` (replacing its sample), or to a new
        instrument. Stereo audio is mixed to mono, and 24- or 32-bit audio is
        reduced to 16 bits. The rate is set so that ``C-5`` plays the WAV at its
        own rate. The instrument is named after the file (30 characters are
        kept) unless ``name`` is given (at most 30).
        """
        if name is not None:
            self._check_text(name, _INST_NAME, 'Sample name')
        audio = _wav.to_mono(_wav.read_wav(fname))
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        smp = DBMSample()
        smp.waveform = _wav.to_array(audio)
        smp.is_16bit = audio.width == 2
        smp.rate = min(0xFFFFFFFF, max(1, round(audio.rate * _C5_DENOMINATOR / _C5_NUMERATOR)))
        return self._store_sample(smp, instrument_idx, _wav.source_name(fname)[:_INST_NAME] if name is None else name)

    def load_sample_from_raw(self, raw, sample_width: int, rate: int = 8363, name: str = '',
                             instrument_idx: int | None = None) -> int:
        """Store raw signed PCM (or floats in [-1.0, 1.0]) as the sample of an instrument; return its number.

        :param sample_width: 1 (8-bit) or 2 (16-bit).
        :param rate: The sample's rate (Hz; ``C-5`` plays it at ``rate * 8303 / 8363``).
        :param name: The instrument's name (at most 30 characters); ``''`` (the default) leaves the name of
            the instrument ``instrument_idx`` as it is.
        :param instrument_idx: The instrument whose sample is replaced, or None for a new instrument.
        """
        if isinstance(sample_width, bool) or not isinstance(sample_width, int):
            raise TypeError(f"Invalid sample_width {sample_width!r} (expected an int).")
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (DBM: 1 or 2).")
        self._check_range("sample rate", rate, 1, 0xFFFFFFFF)
        self._check_text(name, _INST_NAME, 'Sample name')
        smp = DBMSample()
        self._set_pcm(smp, raw, sample_width)
        smp.rate = rate
        return self._store_sample(smp, instrument_idx, name if instrument_idx is None or name else None)

    def save_sample(self, sample_idx: int, fname: FileTarget, sample_rate: int | None = None,
                    force_sample_rate: int | None = None) -> None:
        """Save a sample as a WAV file (at the rate ``C-5`` plays it unless ``sample_rate`` is given)."""
        smp = self.get_sample(sample_idx)
        if not len(smp.waveform):
            raise ValueError(f"Sample {sample_idx} has no waveform data")
        rate = sample_rate or max(1, round(self._played_rate(smp)))
        audio = _wav.WavAudio(list(smp.waveform), 2 if smp.is_16bit else 1, 1, rate)
        if force_sample_rate is not None:
            audio = _wav.resample(audio, force_sample_rate)
        _wav.write_wav(fname, audio)

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False):
        """Return a copy of a sample's data (``array('b')`` / ``array('h')``, or floats with ``normalized``)."""
        return self._get_pcm(self.get_sample(sample_idx), normalized)

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data, keeping its settings (the loop is cut to the new length)."""
        self._set_pcm(self.get_sample(sample_idx), pcm, sample_width)

    def replace_sample(self, sample_idx: int, source, *, keep_loop: bool = True, keep_tuning: bool = False) -> None:
        """Replace a sample's audio from a WAV path or a ``DBMSample``, keeping its instrument and settings.

        :param keep_tuning: Keep ``rate``; ``False`` (default) takes the new audio's rate.
        """
        target = self.get_sample(sample_idx)

        def load(path: str) -> DBMSample:
            scratch = DBMSong()
            return scratch.get_sample(scratch.load_sample(path))

        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)

    def copy_sample_from(self, src: 'DBMSong', src_sample_idx: int, instrument_idx: int | None = None) -> int:
        """Copy another DBM song's sample (data, volume, rate, loop) to an instrument here, or a new one;
        return that instrument's number."""
        self._check_same_format(src, 'copy_sample_from')
        smp = src.get_sample(src_sample_idx)
        memo = {id(src._bank_token): src._bank_token} if src is self else {}
        return self._store_sample(copy.deepcopy(smp, memo), instrument_idx, None)

    def copy_samples_from(self, src: 'DBMSong', src_sample_indices: list[int]) -> dict[int, int]:
        """Copy several of another DBM song's samples to new instruments; return ``{source number: new number}``."""
        return {idx: self.copy_sample_from(src, idx) for idx in src_sample_indices}

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Set a sample's name: its instrument's (at most 30 characters)."""
        self.set_instrument_name(sample_idx, name)

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set a sample's default volume, 0-64."""
        self._check_range("volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = volume

    def set_sample_rate(self, sample_idx: int, rate: int) -> None:
        """Set a sample's rate (Hz): ``C-5`` plays it at ``rate * 8303 / 8363``."""
        self._check_range("sample rate", rate, 1, 0xFFFFFFFF)
        self.get_sample(sample_idx).rate = rate

    def get_sample_rate(self, sample_idx: int) -> int:
        """Return a sample's stored rate (Hz)."""
        return self.get_sample(sample_idx).rate

    @staticmethod
    def _played_rate(smp: DBMSample) -> float:
        return smp.rate * _C5_NUMERATOR / _C5_DENOMINATOR

    def get_sample_duration(self, sample_idx: int, period: str | None = 'C-5') -> float:
        """Return how long a sample plays, in seconds, at the note ``period`` (loops not counted)."""
        smp = self.get_sample(sample_idx)
        if smp.rate <= 0:
            raise ValueError(f"Sample {sample_idx} has no rate")
        return self._sample_seconds(smp, f"Sample {sample_idx}", self._played_rate(smp), period, 'C-5')

    def set_sample_loop(self, sample_idx: int, start: int, length: int, loop_type: int | str = 'forward') -> None:
        """Set a sample's loop: ``start`` and ``length`` in frames; ``loop_type`` 'forward', 'pingpong' or 'none'.

        ``length`` 0 (or ``loop_type='none'``) turns the loop off.
        """
        self._check_loop_ints(start, length)
        kind = normalize_loop_type(loop_type)
        smp = self.get_sample(sample_idx)
        if kind == Sample.LOOP_NONE or length <= 0:
            kind = Sample.LOOP_NONE
            smp.repeat_point = smp.repeat_len = 0
        else:
            smp.repeat_point, smp.repeat_len = max(0, start), max(0, length)
        smp.loop_type = kind
        self._on_mutation()

    def get_sample_loop_type(self, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how a sample's loop plays."""
        smp = self.get_sample(sample_idx)
        if smp.loop_type == Sample.LOOP_NONE or smp.repeat_len <= 0:
            return 'none'
        return 'pingpong' if smp.loop_type == Sample.LOOP_PINGPONG else 'forward'

    def validate_sample_loop(self, sample_idx: int) -> None:
        """Raise ValueError if a sample's loop is enabled but empty or reaches past the end of the sample."""
        smp = self.get_sample(sample_idx)
        if smp.loop_type == Sample.LOOP_NONE:
            return
        if smp.repeat_len <= 0:
            raise ValueError("Loop length must be >0 when the loop is enabled.")
        if smp.repeat_point < 0 or smp.repeat_point + smp.repeat_len > len(smp.waveform):
            raise ValueError(f"Loop end {smp.repeat_point + smp.repeat_len} exceeds sample length "
                             f"{len(smp.waveform)}.")

    def validate_samples(self) -> None:
        """Raise ValueError naming the first sample whose loop :meth:`validate_sample_loop` refuses."""
        for idx in range(1, len(self.instruments) + 1):
            try:
                self.validate_sample_loop(idx)
            except ValueError as exc:
                raise ValueError(f"Sample {idx}: {exc}") from exc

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

    def _sample_changed(self, sample) -> None:
        if sample.loop_type == Sample.LOOP_NONE:
            sample.repeat_point = sample.repeat_len = 0

    def _volume_targets(self, sample, instrument) -> set:
        number = instrument if instrument is not None else sample
        self.get_instrument(number)
        return {number}

    def get_used_instruments(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]:
        """Return the instruments the song's notes use (see ``XMSong.get_used_instruments``)."""
        self._validate_used_resource_args(scope, order)
        return self._finalize_used_values(self._memory_used_instruments(scope, resolved), order)

    def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                         resolved: bool = True) -> list[int]:
        """Return the samples the song's notes play: those of the instruments they use that exist."""
        used = self.get_used_instruments(scope=scope, order=order, resolved=resolved)
        return [idx for idx in used if 1 <= idx <= len(self.instruments)]

    # Timing ---------------------------------------------------------------------------

    def _pattern_stream(self, pat: Pattern) -> bytes:
        """The packed rows of a pattern as saved (its stored bytes while unchanged)."""
        stored = self._stored_pattern(pat)
        return stored[6:] if stored is not None else self._encode_rows(pat, None)

    def _timing_setup(self) -> TimingSetup:
        """Describe the selected song for the playback simulation.

        Rows play as loaded, both effect columns merged into one (see the module
        docstring): ``Fxx`` speed or tempo, ``Bxx`` jumps, ``Dxx`` breaks,
        ``E6x`` loops and ``EEx`` row delays (the rightmost of a row counts). A
        pattern loop jumping back from a row with a row delay continues one row
        after its start. ``0xFFFE`` orders, orders naming a pattern the file does
        not have and those naming one of 0 or more than 4096 rows are skipped.
        """
        patterns = [None if self._skipped_bytes(pat) is not None else pat for pat in self.patterns]
        loaded: dict[int, list] = {}
        n_channels = self.n_channels

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            rows = loaded.get(id(pat))
            if rows is None:
                rows = loaded[id(pat)] = _loaded_rows(self._pattern_stream(pat), pat.n_rows, n_channels)
            return _timing_commands(rows[row])

        orders = [ORDER_SKIP if o == _ORDER_SKIP else ORDER_END if o == _ORDER_END else o
                  for o in self._sequence_orders(self._seq())]
        return TimingSetup(family='it', orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=6, tempo=125, restart=0,
                           loop_skips_delayed_row=True)

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a DigiBooster Pro module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = dbm_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a DigiBooster Pro module: {problem}.")
        self.load_warnings = []
        self.version = data[4] << 8 | data[5]
        self._reserved = bytes(data[6:8])
        chunks, self._trailer = _read_chunks(data)
        first: dict[bytes, bytes] = {}
        self._layout = []
        self._raw = {}
        for tag, length, payload in chunks:
            if tag in _MODELLED and tag not in first:
                first[tag] = payload
                self._layout.append(tag)
                if len(payload) < length:
                    self.load_warnings.append(f"The {tag.decode('latin-1')} chunk is cut short by the end of "
                                              "the file.")
            else:
                self._layout.append((tag, len(payload), payload))   # a chunk cut short saves with what it holds
        self._raw['complete'] = {tag for tag, length, payload in chunks if tag in first and len(payload) == length}
        n_instruments, n_samples, n_songs, n_patterns, n_channels = struct.unpack_from('>5H', first[b'INFO'])
        self._n_channels = max(1, n_channels)
        self._bank_token = object()

        name = first.get(b'NAME')
        self.songname = _decode_text(name) if name is not None else ''
        self.artist = ''
        clean = {b'NAME'}                           # chunks whose stored bytes hold just what was read from them
        if self._read_songs(first.get(b'SONG'), n_songs):
            clean.add(b'SONG')
        self._read_instruments(first.get(b'INST'), n_instruments)
        for kind, tag in (('volume', b'VENV'), ('panning', b'PENV')):
            if self._read_envelopes(first.get(tag), kind):
                clean.add(tag)
        self._read_patterns(first.get(b'PATT'), n_patterns)
        self._read_bank(first.get(b'SMPL'), n_samples)
        dspe = first.get(b'DSPE')
        self._dspe = None
        if dspe is not None and len(dspe) >= 2 and 2 + struct.unpack_from('>H', dspe)[0] <= len(dspe):
            mask_len = struct.unpack_from('>H', dspe)[0]
            self._dspe = [list(dspe[2:2 + mask_len]), dspe[2 + mask_len:]]
        elif dspe is not None:
            self._layout[self._layout.index(b'DSPE')] = (b'DSPE', len(dspe), dspe)   # kept as stored
        pnam = first.get(b'PNAM')
        if pnam is not None:
            self._layout[self._layout.index(b'PNAM')] = (b'PNAM', len(pnam), pnam)
            self._pnam_key = self._pattern_names_key()
        else:
            self._pnam_key = None
        plan = self._bank_plan()
        self._loaded_states = {tag: self._chunk_state(tag, plan) for tag in _MODELLED}
        for tag, payload in first.items():
            if tag in (b'NAME', b'SONG', b'VENV', b'PENV') and tag in self._raw['complete'] and tag in clean:
                self._raw[tag] = (payload, self._loaded_states[tag])
        if self._raw['no songs'] and b'SONG' in first:
            # The SONG chunk holds no song read (INFO counts none, or it holds less than one): kept as stored
            # while the made-up empty song is unchanged.
            self._raw[b'SONG'] = (first[b'SONG'], self._loaded_states[b'SONG'])
        if b'INFO' in self._raw['complete']:
            self._raw[b'INFO'] = (first[b'INFO'], struct.unpack_from('>5H', first[b'INFO']))   # the stored counts
        self._raw['signed panning'] = self._signed_panning()
        if verbose:
            print('done.')

    def _read_songs(self, raw: bytes | None, n_songs: int) -> bool:
        """Read the songs; return whether all ``n_songs`` (at least one) were read whole."""
        sequences = []
        whole = True
        pos = 0
        size = len(raw) if raw is not None else 0
        for idx in range(n_songs):
            if pos + 46 > size:
                if raw is not None:
                    self.load_warnings.append(f"The SONG chunk ends before song {idx}; songs {idx}-{n_songs - 1} "
                                              "are not loaded.")
                whole = False
                break
            assert raw is not None   # size is 0 without it
            name_raw = raw[pos:pos + _SONG_NAME]
            count = struct.unpack_from('>H', raw, pos + _SONG_NAME)[0]
            pos += 46
            seq = DBMSequence(name=_decode_text(name_raw))
            seq._dbm_name = (name_raw, seq.name)
            if pos + 2 * count <= size:
                seq.order_list_raw = list(struct.unpack_from(f'>{count}H', raw, pos))
                pos += 2 * count
            else:
                self.load_warnings.append(f"Song {idx}'s orders run past the end of the SONG chunk; it has none.")
                whole = False
            end = seq.order_list_raw.index(_ORDER_END) if _ORDER_END in seq.order_list_raw else None
            seq.pattern_seq = [o for o in seq.order_list_raw[:end] if o != _ORDER_SKIP]
            sequences.append(seq)
        self._raw['no songs'] = not sequences       # the file stores none: an empty one is made up
        self.__dict__['sequences'] = sequences or [DBMSequence()]
        self.__dict__['_current_sequence'] = 0
        return whole and bool(sequences)

    def _read_instruments(self, raw: bytes | None, n_instruments: int) -> None:
        self.instruments = []
        if raw is None and n_instruments:
            self.load_warnings.append(f"The file has no INST chunk: its {n_instruments} instruments are empty.")
        for idx in range(n_instruments):
            record = raw[idx * _INST_SIZE:(idx + 1) * _INST_SIZE] if raw is not None else b''
            whole = len(record) == _INST_SIZE
            if raw is not None and not whole:
                self.load_warnings.append(f"Instrument {idx + 1} is cut short by the end of the INST chunk; "
                                          "it is empty.")
            inst = DBMInstrument()
            ref = 0
            if whole:
                ref, volume, rate, loop_start, loop_len, panning, flags = struct.unpack_from('>HHIIIhH', record, 30)
                inst.name = _decode_text(record[:_INST_NAME])
                inst.panning = panning
                smp = inst.sample
                smp.volume, smp.rate = volume, rate
                if loop_len and flags & (_LOOP_FORWARD | _LOOP_PINGPONG):
                    smp.loop_type = Sample.LOOP_PINGPONG if flags & _LOOP_PINGPONG else Sample.LOOP_FORWARD
                    smp.repeat_point, smp.repeat_len = loop_start, loop_len
                inst._dbm_raw = (record, inst._record_fields())
            inst.sample._dbm_ref = (self._bank_token, ref)
            self.instruments.append(inst)
        if raw is not None:
            self._raw['INST tail'] = raw[n_instruments * _INST_SIZE:]

    def _read_envelopes(self, raw: bytes | None, kind: str) -> bool:
        """Read a VENV or PENV chunk; return whether each of its records set an envelope (none was dropped)."""
        if raw is None:
            return False
        count = struct.unpack_from('>H', raw)[0] if len(raw) >= 2 else 0
        signed = kind == 'panning' and self._signed_panning()
        clean = len(raw) >= 2
        numbers = set()
        for idx in range(count):
            record = raw[2 + idx * _ENV_SIZE:2 + (idx + 1) * _ENV_SIZE]
            if len(record) < _ENV_SIZE:
                self.load_warnings.append(f"{kind.capitalize()} envelope {idx} is cut short by the end of its "
                                          "chunk; it is not loaded.")
                return False
            number, flags, segments, sustain, loop_start, loop_end, sustain2 = struct.unpack_from('>HBBBBBB', record)
            if not 1 <= number <= len(self.instruments) or number in numbers:
                clean = False                   # names no instrument, or one an earlier record set
            numbers.add(number)
            if not 1 <= number <= len(self.instruments):
                continue
            values = struct.unpack_from('>64h' if signed else '>64H', record, 8)
            ticks = struct.unpack_from('>64H', record, 8)
            env = DBMEnvelope()
            env.enabled = bool(flags & _ENV_ON)
            env.nodes = [(ticks[2 * i], values[2 * i + 1]) for i in range(min(segments, _ENV_POINTS - 1) + 1)]
            env.sustain, env.sustain_point = bool(flags & _ENV_SUSTAIN), sustain
            env.sustain2, env.sustain2_point = bool(flags & _ENV_SUSTAIN2), sustain2
            env.loop, env.loop_start, env.loop_end = bool(flags & _ENV_LOOP), loop_start, loop_end
            env._dbm_raw = (record, env._fields(), signed)
            setattr(self.instruments[number - 1], f"{kind}_envelope", env)
        return clean

    def _read_patterns(self, raw: bytes | None, n_patterns: int) -> None:
        self.patterns = []
        if raw is None:
            if n_patterns:
                self.load_warnings.append(f"The file has no PATT chunk: its {n_patterns} patterns are not loaded.")
            return
        pos = 0
        n_channels = self.n_channels
        for p_idx in range(n_patterns):
            header = raw[pos:pos + 6]
            if len(header) < 6:
                n_rows, size = 0, 0
            else:
                n_rows, size = struct.unpack('>HI', header)
            end = min(pos + 6 + size, len(raw))
            stored = raw[pos:end]
            whole = len(header) == 6 and pos + 6 + size <= len(raw)
            pos = end
            if not 1 <= n_rows <= _MAX_LOADED_ROWS:
                if len(header) < 6:
                    self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the PATT chunk; "
                                              "it is not played.")
                    stored = struct.pack('>HI', 0, 0)            # saved as an empty pattern of 0 rows
                else:
                    self.load_warnings.append(f"Pattern {p_idx} has {n_rows} rows (1-4096 play); it is not played.")
                    if not whole:
                        self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the PATT chunk.")
                        stored = struct.pack('>HI', n_rows, len(stored) - 6) + stored[6:]   # the size of what is left
                pat = self._new_pattern()
                pat._dbm_skipped = stored
                pat._dbm_index = p_idx
                self.patterns.append(pat)
                continue
            if not whole:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the PATT chunk.")
            cells = _read_pattern_cells(stored[6:], n_rows, n_channels)
            grid = {ch: {row: DBMNote(inst, period, effect, effect2)
                         for row, (period, inst, effect, effect2) in sorted(rows.items())
                         if (period, inst, effect, effect2) != _EMPTY_CELL}
                    for ch, rows in cells.items()}
            grid = {ch: rows for ch, rows in grid.items() if rows}
            pat = Pattern._from_cells(n_rows, n_channels, DBMNote, grid)
            if whole:
                keys = {ch: {row: _cell_key(note) for row, note in rows.items()} for ch, rows in grid.items()}
                pat._dbm_raw = (stored, n_rows, n_channels, keys)
            pat._dbm_index = p_idx
            self.patterns.append(pat)
        self._raw['PATT tail'] = raw[pos:] if pos <= len(raw) else b''

    def _read_bank(self, raw: bytes | None, n_samples: int) -> None:
        self._bank = []
        pos = 0
        size = len(raw) if raw is not None else 0
        padding = _Padding(size)
        missing = None
        for idx in range(n_samples):
            if pos + 8 > size:
                if missing is None:
                    missing = idx
                self._bank.append(_BankEntry(_EMPTY_BANK_ENTRY, 0, 0, b''))   # read as no data, saved as such
                pos = size
                continue
            assert raw is not None   # size is 0 without it
            flags, length = struct.unpack_from('>2I', raw, pos)
            width = 0 if not flags & 7 else 4 if flags & 4 else 2 if flags & 2 else 1
            start = pos + 8
            frames = _frames_to_load(length, size - start, width, padding) if width else 0
            data = raw[start:start + frames * width]
            end = start + length * width
            if width and end > size:
                if frames < length:
                    self.load_warnings.append(_cut_sample_text(f"Stored sample {idx + 1}", length, frames))
                else:
                    self.load_warnings.append(f"Stored sample {idx + 1} is cut short by the end of the file; "
                                              "the rest is silent.")
                pcm = _decode_bank_pcm(data, width, frames)[0]
                entry_raw = _encode_bank_entry(pcm, width != 1)      # saved as read
                self._bank.append(_BankEntry(entry_raw, 2 if width == 4 else width, frames, entry_raw[8:]))
                pos = size
                continue
            self._bank.append(_BankEntry(raw[pos:end], width, length if width else 0, data))
            pos = end
        if raw is not None:
            self._raw['SMPL tail'] = raw[pos:]
        if missing is not None:
            where = ("The file has no SMPL chunk" if raw is None
                     else f"The SMPL chunk ends before stored sample {missing + 1}")
            self.load_warnings.append(f"{where}: stored samples {missing + 1}-{n_samples} are empty.")
        used = set()
        for inst in self.instruments:
            ref = inst.sample._dbm_ref[1]
            used.add(ref)
            if 1 <= ref <= len(self._bank):
                entry = self._bank[ref - 1]
                smp = inst.sample
                smp.is_16bit = entry.width in (2, 4)
                if entry.width:
                    # Instruments naming one stored sample share its bytes; each decodes a waveform of its own,
                    # which counts against the load's budget (see _Padding).
                    padding.claim_stored(ref, entry.frames * (1 if entry.width == 1 else 2))
                    smp._pending = (_decode_bank_pcm, (entry.data, entry.width, entry.frames), entry.frames)
                else:
                    smp.waveform = array.array('b')
        self._bank_free = frozenset(idx for idx in range(len(self._bank)) if idx + 1 not in used)

    # Saving ---------------------------------------------------------------------------

    def _chunk_state(self, tag: bytes, plan: tuple[list[bytes], list[int]] | None = None):
        """What a modelled chunk holds, compared with its state when loaded (to keep its stored bytes).

        ``plan`` is :meth:`_bank_plan`'s (worked out here if not given).
        """
        if tag == b'NAME':
            return self.songname
        if tag == b'SONG':
            return tuple((seq.name, tuple(self._sequence_orders(seq))) for seq in self.sequences)
        if tag in (b'VENV', b'PENV'):
            kind = 'volume_envelope' if tag == b'VENV' else 'panning_envelope'
            return tuple((idx, env._fields()) for idx, inst in enumerate(self.instruments, start=1)
                         if (env := getattr(inst, kind)) is not None)
        if tag == b'PATT':
            return len(self.patterns)
        if tag not in (b'INFO', b'INST', b'SMPL'):
            return None
        entries, refs = plan if plan is not None else self._bank_plan()
        if tag == b'INFO':
            return (len(self.instruments), len(entries), len(self.sequences), len(self.patterns), self.n_channels)
        if tag == b'INST':                      # each record names its stored sample
            return tuple((inst._record_fields(), ref) for inst, ref in zip(self.instruments, refs))
        return tuple(entries)                   # SMPL: each stored sample (data, or none), not just their count

    def _stores_no_songs(self) -> bool:
        """Whether the file read no song (an empty one was made up) and the songs are still just that one."""
        return bool(self._raw.get('no songs') and self._loaded_states is not None
                    and self._chunk_state(b'SONG') == self._loaded_states[b'SONG'])

    def _sequence_orders(self, seq: DBMSequence) -> list[int]:
        """The stored orders of ``seq`` for its ``pattern_seq``."""
        for pat_idx in seq.pattern_seq:
            if isinstance(pat_idx, bool) or not isinstance(pat_idx, int):
                raise ValueError(f"Invalid DBM order entry {pat_idx!r} (expected an int, 0-{_ORDER_SKIP - 1}).")
        k = next((k for k, s in enumerate(self.sequences) if s is seq), None)
        self._check_saved_orders(_ORDER_SKIP - 1, orders=seq.pattern_seq, where='' if k is None else f"Song {k}: ")
        return _rebuild_order_list(seq.order_list_raw, seq.pattern_seq, _ORDER_SKIP, _ORDER_END)

    def _pattern_names_key(self) -> tuple:
        """Which loaded patterns are where, and whether each is skipped (see :meth:`_pattern_names`)."""
        return tuple((getattr(pat, '_dbm_index', None), self._skipped_bytes(pat) is not None)
                     for pat in self.patterns)

    def _pattern_names(self, payload: bytes) -> bytes | None:
        """The ``PNAM`` chunk to save (``payload``: as loaded), or None to drop it.

        ``PNAM`` holds an encoding byte, then one name (a length byte and its
        characters) for each pattern that is played (1-4096 rows), in pattern
        order: a pattern of 0 or more than 4096 rows takes none. The names are
        kept while the loaded patterns are where they were. A skipped pattern
        written into (so played) gets an empty name, so that the others keep
        theirs; bytes after the names are kept. Once patterns are added, removed
        or reordered, the names are dropped.
        """
        key, loaded = self._pattern_names_key(), self._pnam_key
        if key == loaded:
            return payload
        if loaded is None or not payload or [idx for idx, _ in key] != [idx for idx, _ in loaded]:
            return None
        names, pos = [], 1
        for _, skipped in loaded:
            if skipped or pos == len(payload):
                continue                        # no name; or none left (players read an empty one)
            end = pos + 1 + payload[pos]
            if end > len(payload):
                return None                     # a name cut short
            names.append(payload[pos:end])
            pos = end
        found = iter(names)
        out = bytearray(payload[:1])
        for (_, was), (_, now) in zip(loaded, key):
            name = b'\x00' if was else next(found, b'')
            if not now:                         # a skipped pattern takes no name
                out += name
        return bytes(out + payload[pos:])

    def _bank_plan(self) -> tuple[list[bytes], list[int]]:
        """The stored samples to save and each instrument's reference to them (1-based; 0: none).

        An instrument whose data is unchanged keeps its reference; a changed one
        rewrites its stored sample if no other instrument uses it, else adds one;
        stored samples no instrument uses any more are dropped (those unused when
        loaded are kept), and the references renumbered.
        """
        bank = self._bank
        n = len(bank)
        plan: list[tuple[str, int]] = []
        for inst in self.instruments:
            smp = inst.sample
            token, ref = getattr(smp, '_dbm_ref', (None, 0))
            if token is self._bank_token and self._pcm_unchanged(smp, ref):
                plan.append(('kept', ref))
            else:
                plan.append(('changed', ref if token is self._bank_token else 0))
        kept = {ref for kind, ref in plan if kind == 'kept' and 1 <= ref <= n}
        rewritten: dict[int, bytes] = {}
        added: list[bytes] = []
        for idx, (kind, ref) in enumerate(plan):
            if kind == 'kept':
                continue
            smp = self.instruments[idx].sample
            if not len(smp.waveform):
                plan[idx] = ('none', 0)
                continue
            entry = _encode_bank_entry(smp.waveform, smp.waveform.typecode == 'h')
            if 1 <= ref <= n and ref not in kept and ref - 1 not in rewritten:
                rewritten[ref - 1] = entry
                plan[idx] = ('kept', ref)
            else:
                added.append(entry)
                plan[idx] = ('added', len(added))
        survivors = [j for j in range(n) if j in self._bank_free or j + 1 in kept or j in rewritten]
        renumber = {j + 1: k + 1 for k, j in enumerate(survivors)}
        entries = [rewritten.get(j, bank[j].raw) for j in survivors] + added
        refs = []
        for kind, ref in plan:
            if kind == 'added':
                refs.append(len(survivors) + ref)
            elif kind == 'none':
                refs.append(0)
            elif 1 <= ref <= n:
                refs.append(renumber[ref])
            else:
                refs.append(ref if ref > len(entries) else 0)   # no data: kept while it names nothing
        return entries, refs

    def _pcm_unchanged(self, smp: DBMSample, ref: int) -> bool:
        """Whether ``smp`` still holds the data of stored sample ``ref`` (none if ``ref`` names none)."""
        if not 1 <= ref <= len(self._bank):
            return smp._frame_count() == 0
        entry = self._bank[ref - 1]
        pending = smp.__dict__.get('_pending')
        if pending is not None:
            return pending[1][0] is entry.data and pending[1][1:] == (entry.width, entry.frames)
        wave = smp.waveform
        if entry.width == 0:
            return len(wave) == 0
        wide = entry.width in (2, 4)
        return (wave.typecode == ('h' if wide else 'b') and len(wave) == entry.frames
                and wave == _decode_bank_pcm(entry.data, entry.width, entry.frames)[0])

    def _stored_pattern(self, pat: Pattern) -> bytes | None:
        """A pattern's stored bytes (rows, size and data) while its cells are unchanged, else None."""
        stored = getattr(pat, '_dbm_raw', None)
        if stored is None:
            return None
        raw, n_rows, n_channels, keys = stored
        if not _is_int(pat.n_rows) or (pat.n_rows, pat.n_channels, self.n_channels) != (n_rows, n_channels, n_channels):
            return None
        cells = cast('Mapping[int, Mapping[int, DBMNote]] | None', pat._stored_cells())   # DBM cells
        if cells is not None:
            current = {ch: {row: _cell_key(note) for row, note in rows.items()} for ch, rows in cells.items()}
        else:
            current = {}
            for ch, column in enumerate(cast('list[list[DBMNote]]', pat.data)):
                rows = {row: key for row, note in enumerate(column) if (key := _cell_key(note)) != _EMPTY_CELL}
                if rows:
                    current[ch] = rows
        return raw if current == keys else None

    def _encode_rows(self, pat: Pattern, p_idx: int | None) -> bytes:
        out = bytearray()
        for row in range(pat.n_rows):
            for ch in range(pat.n_channels):
                cell = pat.data[ch][row]
                inst = cell.instrument_idx
                if inst or type(inst) is not int:
                    self._check_cell_instrument(inst)    # an int: False or 0.0 is refused as True is, on an empty cell too
                if cell.is_empty():
                    continue
                where = f"Pattern {p_idx}, row {row}, channel {ch}"
                flags, body = 0, bytearray()
                if cell.period:
                    flags |= 0x01
                    body.append(self._encode_note(cell.period, where))
                if inst:
                    flags |= 0x02
                    body.append(inst)
                for text, bits in ((cell.effect, (0x04, 0x08)), (cell.effect2, (0x10, 0x20))):
                    command, param = self._encode_effect(text, where)
                    if command:
                        flags |= bits[0]
                        body.append(command)
                    if param:
                        flags |= bits[1]
                        body.append(param)
                if flags:
                    out += bytes([ch + 1, flags]) + body
            out.append(0)
        return bytes(out)

    def _encode_note(self, period: str, where: str) -> int:
        if period == 'off':
            return _NOTE_OFF
        try:
            number = Song._note_number(self._canonical_note(period))
        except ValueError:
            raise ValueError(f"{where}: invalid DBM note {period!r} (expected C#1 to B-9 or 'off').") from None
        octave, semitone = divmod(number, 12)
        return (octave - 1) << 4 | semitone

    def _encode_effect(self, text: str, where: str) -> tuple[int, int]:
        if not text:
            return 0, 0
        try:
            return _effect_bytes(self._canonical_effect(text))
        except ValueError:
            raise ValueError(f"{where}: invalid DBM effect {text!r}.") from None

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        skipped = self._skipped_bytes(pat)
        if skipped is not None:
            return skipped
        stored = self._stored_pattern(pat)
        if stored is not None:
            return stored
        n_rows = pat.n_rows
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not self.MIN_ROWS <= n_rows <= _MAX_LOADED_ROWS:
            # New patterns have up to 1024 rows; loaded ones of up to 4096 play, and are saved with their rows.
            raise ValueError(f"Pattern {p_idx} has {n_rows!r} rows (DBM: {self.MIN_ROWS}-{_MAX_LOADED_ROWS}).")
        rows = self._encode_rows(pat, p_idx)
        return struct.pack('>HI', pat.n_rows, len(rows)) + rows

    def _check_instruments(self) -> None:
        """Raise ValueError for an instrument value or envelope point the file cannot store.

        Checked before any stored bytes are reused, as those are kept while the
        values compare equal, and ``True == 1``, ``1.0 == 1``.
        """
        for idx, inst in enumerate(self.instruments, start=1):
            smp = inst.sample
            for what, value, lo, hi in (("volume", smp.volume, 0, 0xFFFF), ("rate", smp.rate, 0, 0xFFFFFFFF),
                                        ("panning", inst.panning, -0x8000, 0x7FFF),
                                        ("loop start", smp.repeat_point, 0, 0xFFFFFFFF),
                                        ("loop length", smp.repeat_len, 0, 0xFFFFFFFF)):
                if not _is_int(value) or not lo <= value <= hi:
                    raise ValueError(f"Instrument {idx}: invalid {what} {value!r}.")
            for kind in ('volume', 'panning'):
                env = getattr(inst, f"{kind}_envelope")
                if env is None:
                    continue
                if not 1 <= len(env.nodes) <= _ENV_POINTS:
                    raise ValueError(f"Instrument {idx}'s {kind} envelope has {len(env.nodes)} points (DBM: 1-32).")
                signed = kind == 'panning' and self._signed_panning()
                low, high = (-0x8000, 0x7FFF) if signed else (0, 0xFFFF)   # the stored range
                for tick, value in env.nodes:
                    if not _is_int(tick) or not _is_int(value) or not 0 <= tick <= 0xFFFF or not low <= value <= high:
                        raise ValueError(f"Instrument {idx}'s {kind} envelope point ({tick!r}, {value!r}) is out "
                                         "of range.")
                for what, value in (("sustain point", env.sustain_point), ("second sustain point", env.sustain2_point),
                                    ("loop start", env.loop_start), ("loop end", env.loop_end)):
                    if not _is_int(value) or not 0 <= value <= 255:
                        raise ValueError(f"Instrument {idx}'s {kind} envelope {what} {value!r} is out of range.")

    def _encode_instrument(self, inst: DBMInstrument, ref: int, idx: int) -> bytes:
        """An instrument's record (its values checked by :meth:`_check_instruments`)."""
        stored = getattr(inst, '_dbm_raw', None)
        if stored is not None and stored[1] == inst._record_fields():
            return stored[0][:30] + struct.pack('>H', ref) + stored[0][32:]
        smp = inst.sample
        flags = 0
        if smp.loop_type != Sample.LOOP_NONE and smp.repeat_len > 0:
            flags = _LOOP_PINGPONG if smp.loop_type == Sample.LOOP_PINGPONG else _LOOP_FORWARD
        loop = (smp.repeat_point, smp.repeat_len) if flags else (0, 0)
        self._check_text(inst.name, _INST_NAME, f"Instrument {idx}: name")
        name = _encode_latin1(inst.name, 'Instrument name').ljust(_INST_NAME, b'\x00')
        return name + struct.pack('>HHIIIhH', ref, smp.volume, smp.rate, *loop, inst.panning, flags)

    def _encode_envelopes(self, kind: str) -> bytes:
        """The VENV or PENV chunk (its values checked by :meth:`_check_instruments`)."""
        tag = b'VENV' if kind == 'volume' else b'PENV'
        stored = self._raw.get(tag)
        state = self._chunk_state(tag)
        signed = kind == 'panning' and self._signed_panning()
        if stored is not None and stored[1] == state and (kind == 'volume' or signed == self._raw['signed panning']):
            return stored[0]                    # (panning values: while they read the same way as when loaded)
        records = []
        for idx, inst in enumerate(self.instruments, start=1):
            env = getattr(inst, f"{kind}_envelope")
            if env is None:
                continue
            raw = getattr(env, '_dbm_raw', None)
            if raw is not None and raw[1:] == (env._fields(), signed):   # stored values read the same way
                records.append(struct.pack('>H', idx) + raw[0][2:])
                continue
            flags = ((_ENV_ON if env.enabled else 0) | (_ENV_SUSTAIN if env.sustain else 0)
                     | (_ENV_LOOP if env.loop else 0) | (_ENV_SUSTAIN2 if env.sustain2 else 0))
            points = []
            for tick, value in env.nodes:
                points += [tick, value & 0xFFFF]
            points += [0] * (2 * _ENV_POINTS - len(points))
            records.append(struct.pack('>HBBBBBB64H', idx, flags, len(env.nodes) - 1, env.sustain_point,
                                       env.loop_start, env.loop_end, env.sustain2_point, *points))
        return struct.pack('>H', len(records)) + b''.join(records)

    def _encode_songs(self) -> bytes:
        stored = self._raw.get(b'SONG')
        if stored is not None and stored[1] == self._chunk_state(b'SONG'):
            return stored[0]
        out = bytearray()
        for idx, seq in enumerate(self.sequences):
            orders = self._sequence_orders(seq)
            if len(orders) > 0xFFFF:
                raise ValueError(f"Song {idx} has {len(orders)} orders (DBM: at most 65535).")
            name = getattr(seq, '_dbm_name', None)
            if name is not None and name[1] == seq.name:
                out += name[0]
            else:
                self._check_sequence_name(seq.name)
                out += _encode_latin1(seq.name, 'Sequence name')[:_SONG_NAME].ljust(_SONG_NAME, b'\x00')
            out += struct.pack(f'>H{len(orders)}H', len(orders), *orders)
        return bytes(out)

    def _encode_chunk(self, tag: bytes, plan: tuple[list[bytes], list[int]]) -> bytes | None:
        """A modelled chunk's bytes, or None to leave it out."""
        stored = self._raw.get(tag)
        if tag == b'NAME':
            if stored is not None and stored[1] == self.songname:
                return stored[0]
            self._check_text(self.songname, _SONG_NAME, 'Song name')
            return _encode_latin1(self.songname, 'Song name')[:_SONG_NAME].ljust(_SONG_NAME, b'\x00')
        if tag == b'INFO':
            # A file that read no song stores none while the empty one made up for it is unchanged (its SONG
            # chunk, if any, is kept as stored), and a file without a PATT chunk none while no pattern is added:
            # a new INFO counts none, and the stored counts are kept, those that read as none included.
            no_songs = self._stores_no_songs()
            no_patterns = not self.patterns and b'PATT' not in self._layout
            values = (len(self.instruments), len(plan[0]), 0 if no_songs else len(self.sequences),
                      len(self.patterns), self.n_channels)
            if stored is not None and all(old == new or (idx == 2 and no_songs) or (idx == 3 and no_patterns)
                                          for idx, (old, new) in enumerate(zip(stored[1], values))):
                return stored[0]
            return struct.pack('>5H', *values)
        if tag == b'SONG':
            return self._encode_songs()
        if tag == b'INST':
            body = b''.join(self._encode_instrument(inst, ref, idx)
                            for idx, (inst, ref) in enumerate(zip(self.instruments, plan[1]), start=1))
            return body + self._raw.get('INST tail', b'')
        if tag in (b'VENV', b'PENV'):
            return self._encode_envelopes('volume' if tag == b'VENV' else 'panning')
        if tag == b'PATT':
            return (b''.join(self._encode_pattern(pat, idx) for idx, pat in enumerate(self.patterns))
                    + self._raw.get('PATT tail', b''))
        if tag == b'SMPL':
            return b''.join(plan[0]) + self._raw.get('SMPL tail', b'')
        if tag == b'DSPE':
            if self._dspe is None:
                return None
            mask, rest = self._dspe
            out = struct.pack('>H', len(mask)) + bytes(mask) + rest
            return out
        return None

    def _wanted(self, tag: bytes, plan: tuple[list[bytes], list[int]]) -> bool:
        """Whether a modelled chunk the layout lacks is added on save (``plan``: :meth:`_bank_plan`'s)."""
        if tag in (b'PNAM', b'DSPE'):
            return False
        if self._loaded_states is None:     # a new song
            if tag in (b'VENV', b'PENV'):
                return bool(self._chunk_state(tag))
            return True
        return self._chunk_state(tag, plan) != self._loaded_states.get(tag)

    def _build_file(self) -> bytes:
        version = self.version
        if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version <= 0x3FF:
            raise ValueError(f"Invalid DBM version {version!r} (expected 0x0000-0x03FF: DigiBooster Pro 0-3).")
        if not 1 <= self.n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {self.n_channels} (DBM supports 1-{self.MAX_CHANNELS}).")
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"DBM files hold at most {self.MAX_INSTRUMENTS} instruments.")
        if len(self.patterns) > 0xFFFF:
            raise ValueError(f"DBM files hold at most 65535 patterns (got {len(self.patterns)}).")
        plan = self._bank_plan()
        if len(plan[0]) > 0xFFFF:
            raise ValueError(f"DBM files hold at most 65535 stored samples (this song would store {len(plan[0])}).")
        if len(self.sequences) > 0xFFFF:
            raise ValueError(f"DBM files hold at most 65535 songs (got {len(self.sequences)}).")
        self._check_instruments()
        layout = list(self._layout)
        present = {entry for entry in layout if isinstance(entry, bytes)}
        for tag in _ORDER:
            if tag in present or not self._wanted(tag, plan):
                continue
            later = [i for i, entry in enumerate(layout) if isinstance(entry, bytes)
                     and _ORDER.index(entry) > _ORDER.index(tag)]
            layout.insert(later[0] if later else len(layout), tag)
        out = bytearray(_MAGIC + bytes([self.version >> 8 & 0xFF, self.version & 0xFF]) + self._reserved)
        for entry in layout:
            if isinstance(entry, tuple):
                tag, length, payload = entry
                if tag == b'PNAM':
                    names = self._pattern_names(payload)
                    if names is None:
                        continue                # the names no longer match the patterns
                    payload, length = names, len(names)
                out += tag + struct.pack('>I', length) + payload
                continue
            payload = self._encode_chunk(entry, plan)
            if payload is None:
                continue
            out += entry + struct.pack('>I', len(payload)) + payload
        return bytes(out + self._trailer)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as a DigiBooster Pro module.

        :param validate_samples: Refuse (ValueError) a sample whose loop runs past its end.

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        if validate_samples:
            self.validate_samples()
        data = self._build_file()
        if verbose:
            print(f'Saving {self._module_label(fname)}... ', end='', flush=True)
        self._write_module(fname, data)
        if verbose:
            print('done.')


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _cell_key(note: DBMNote) -> tuple[str, object, str, str]:
    """What a cell holds, compared with what it held when loaded (an instrument that is not an int, such as
    ``True``, matches none, so the cell is encoded and checked)."""
    inst = note.instrument_idx
    return (note.period, inst if type(inst) is int else (inst,), note.effect, note.effect2)


def _f_kind(text: str) -> str | None:
    """``'speed'`` for ``F00``-``F1F``, ``'tempo'`` for ``F20``-``FFF``, else None."""
    if len(text) != 3 or text[0] != 'F' or any(c not in '0123456789ABCDEF' for c in text[1:]):
        return None
    return 'speed' if int(text[1:], 16) < 0x20 else 'tempo'

