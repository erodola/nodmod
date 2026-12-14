"""OctaMED modules, MMD0 to MMD3 and MMDC (``.med``, ``.mmd0``-``.mmd3``, ``.mmdc``): load, edit, save, time.

MED and OctaMED (Amiga, 1989-1996; OctaMED SoundStudio, 1996-) write modules
signed ``MMD0`` (MED 3, OctaMED 1-4), ``MMD1`` (OctaMED Professional 3-4),
``MMD2`` (OctaMED Professional 5-6) and ``MMD3`` (OctaMED SoundStudio): a
header of pointers to a song structure, an array of blocks (patterns), an
array of instruments and an optional expansion structure (instrument names and
extra settings, the song name, an annotation). ``MMDC`` files are ``MMD0``
modules whose blocks are packed (cells stored as runs of zeros and runs of bytes
as they are): they load as the ``MMD0`` module they pack
(:attr:`~nodmod.MEDSong.was_packed`) and save unpacked, as ``MMD0``. ``MEDSong`` shares
MOD's cells, samples and editing API (not ``MODSong`` itself). What differs:

- Blocks have their own row count (``MMD0``: 1-256; later: 1-3200) and track
  count (``MMD0``: up to 16; later: up to 64). The song has as many channels
  as its widest block; narrower blocks keep their own count while their extra
  channels stay empty.
- Notes run from ``C-4`` (MED's 1, the lowest note of its first octave) to
  ``D-9`` in ``MMD0`` (63) and ``B-9`` in ``MMD1`` and ``MMD2`` (72).
  ``MMD3`` plays the same values two octaves lower: ``C-2`` to ``B-7``. Cells
  name instruments 1-63.
- Effects are four hex digits, a command byte and a parameter byte
  (``decode_effect(..., 'med')`` names them). ``MMD0`` cells store commands
  ``00``-``0F``; later cells a whole byte. ``09xx`` sets the speed (1-32
  ticks per row), ``0Fxx`` the tempo (``0F01``-``0FF0``; ``0F00`` breaks to the
  next block, ``0FF1``-``0FFF`` are note commands), ``0Bxx`` jumps, ``1Dxx``
  breaks to a row (in hex), ``16xx`` loops, ``1Exx`` repeats the row.
  ``0Cxx`` sets the volume in decimal digits (``0C64`` is 64) unless the
  song's hexadecimal-volume flag is set; then in hex, and in a block that
  stores command data (``MMD3``; not saved as ``MMD0``) as a 7-bit volume
  (``0C7F`` the loudest).
- Blocks of ``MMD1`` and later can have command pages: more commands for every
  cell, played over the block's own. The first three are the cells'
  ``effect2``-``effect4`` columns (``set_effect2``, ``set_effect(...,
  column='effect3')``); later ones are kept as stored while the block keeps its
  size (also from one of ``MMD1`` to ``MMD3`` to another). A cell plays one command and keeps a second one in a volume column: of
  two commands, the page's takes the cell's place, and the cell keeps the one
  it had too when one of the two can play from a volume column (a volume, most
  slides, portamentos and vibratos, panning); otherwise the one of more weight
  stays (a break, then a jump, a speed, a tempo, then the channel commands; a
  loop or a row repeat weighs little). Two commands of one kind: the page's.
  Extra command bytes (``MMD3`` command data) are kept for the cells that keep
  their command, also when channels are swapped, added or removed, rows are
  shifted and the block is resized; the pages past the third move with swapped
  channels and shifted rows too.
- ``MMD2`` and ``MMD3`` songs have play sequences (``sequences``,
  :class:`MEDSequence`: a name, the blocks played, and commands that stop the
  song or jump at a position) and sections (``sections``): the play sequences
  the song plays, in turn. ``MMD0`` and ``MMD1`` songs have one play sequence
  and ``sections == [0]``. ``MMD2`` and ``MMD3`` store each track's volume and
  panning.
- Tempos are not BPM. The header's tempo and ``0Fxx`` follow the song's
  tempo mode: by default a value above 10 plays at ``value / 0.264`` BPM and
  1-10 are SoundTracker-compatible speeds (``733.8 / value`` BPM); in BPM mode
  (``flags2 & 0x20``) a value plays at ``value * rows_per_beat / 4`` BPM (values
  below 7: 111.5); in 8-channel mode (``flags & 0x40``) 1-10 pick a tempo from
  179 down to 99 BPM. A ``0Fxx`` command plays its tempo rounded to the whole
  BPM (``0F01`` and ``0F02`` play at 112). See :meth:`~nodmod.MEDSong.tempo_to_bpm`.
- Up to 63 instruments (``MEDSample``): 8-bit or 16-bit samples, mono or
  stereo (``waveform_right``), with a volume (0-64), a transpose, a finetune,
  loops in words (or in bytes, when the file's instrument extension holds
  them). Delta-coded samples are decoded, and saved delta-coded while their
  type keeps the flag (new data drops it). Multi-octave IFF instruments keep
  all their octaves in ``waveform``. Synthetic and hybrid instruments have
  their sound in :attr:`~nodmod.MEDSample.synth` (:class:`~nodmod.MEDSynth`: a volume
  and a waveform program, short waveforms, and a hybrid's sample); their
  ``waveform`` is empty and :attr:`~nodmod.MEDSample.is_opaque` is True. Packed
  samples (and synthetic instruments that do not read as such, among them
  those whose waveforms repeat, taking more bytes than the instrument stores)
  are kept as stored. MIDI instruments are slots with a ``midi_channel``.

A file whose blocks (an MMDC file's: their packed bytes), command pages, play
sequences and MMDInfo entries claim more than 4 times its size and 64 KiB
(pointers that repeat), or past that and 256 KiB more for what its end cuts
off, is refused with ``NotImplementedError``. Slots that name one instrument
share its stored bytes as loaded (each decodes its own waveform when first
read). Instruments cut short by the end of the file are padded with zeros, at
most the file's size and 1 MiB in all; past that they keep only what the file
holds.

Unchanged files save back byte for byte (MMDC files: as the ``MMD0`` module
they pack, stored anew). Edits that keep the size of every stored structure
are written in place, keeping everything nodmod does not read
(gaps, MIDI data, other songs of a multi-song file); other edits store the
file anew, without what nodmod cannot place again (with a warning).
"""

from __future__ import annotations

import array
import collections
import collections.abc
import contextvars
import copy
import dataclasses
import itertools
import math
import numbers
import struct
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence, TypeVar, cast

from .modsong import _ProTrackerSong, _PAL_CLOCK
from ._effect_helpers import _effect_helper, _timing_kind
from ._sequences import _MultiSequenceMixin
from .playback import ORDER_END, ORDER_SKIP, TimingSetup, cell_columns, simulate as _playback_simulate
from . import _samplefile, _wav
from . import scaling as _scaling
from . import _mmdc, medsynth as _medsynth
from .medsynth import MEDSynth
from .effects import EffectInfo, decode_effect
from .song import (Song, _InvalidNote, _Padding, _PlaceholderPatterns, _encode_latin1, _frames_to_load, _cut_sample_text,
                   _planar_frames_to_load, _user_stacklevel)
from .types import FileSource, FileTarget, Note, Pattern, Sample
from .views import CellView, EffectView, SampleView

__all__ = ['MEDNote', 'MEDSample', 'MEDSequence', 'MEDSong', 'MEDSynth', 'med_header_problem']

_HEADER_SIZE = 52
_SONG_SIZE = 788                    # 63 sample entries of 8 bytes, then the song's own fields
_ENTRY_SIZE = 8
_EXP_SIZE = 80
_BLOCK_INFO_SIZE = 36
_INSTR_HEADER_SIZE = 6
_SYNTH_HEADER_SIZE = 278            # the instrument header and the synth tables, before the waveform pointers
_SLOTS = 63
_NOTE_BASE = 47                     # stored note n is note index n + 47: 1 is C-4
_MAX_NOTE = (63, 72, 72, 72)        # MMD0: D-9 (6 bits); later: B-9 (MMD3: B-7)
_MAX_TRACKS = (16, 64, 64, 64)
_MAX_ROWS = (256, 3200, 3200, 3200)
_PSEQ_HEAD = 42                     # a play sequence: a 32-byte name, a command table pointer, 4 bytes, a length
_SEQ_SKIP = 0x8000                  # play sequence entries from 0x8000 are skipped
_SECTIONS_MAX = 0xFFFF
_PAGE_COLUMNS = ('effect2', 'effect3', 'effect4')
_ALL_COLUMNS = ('effect',) + _PAGE_COLUMNS   # the first three command pages
_CMD_STOP, _CMD_JUMP = 1, 2         # play sequence commands
_MAX_LOADED_TRACKS = 64             # blocks with more tracks cannot be played: kept as stored
_MAX_LOADED_ROWS = 4096
_NO_BLOCK = 0xFFFFFFFF              # a block pointer new files store for a block they lack (past every file's end)
_NEW_FILE_ONLY = -1                 # the in-place size of a structure a new file stores but the loaded one lacks
_MAX_ORDERS = 256
_RGB_SIZE = 16                      # 8 colours
_NOTATION_SIZE = 108
_DEFAULT_TEMPO = 33                 # 125 BPM
_DEFAULT_SPEED = 6
_NEW_EXT_SIZE = 18                  # instrument extension entries new files store (with loops in bytes)
_NEW_INFO_SIZE = 42                 # instrument info entries: a 40-character name (and 2 bytes)
_MAX_ENTRY_SIZE = 64                # extension and info entry bytes a new file keeps
_EIGHT_CHANNEL_TEMPOS = (179, 164, 152, 141, 131, 123, 116, 110, 104, 99)
# Loading: the blocks (an MMDC file's: their packed bytes), their command pages and data, the play sequences
# and the MMDInfo entries may claim at most 4 times the file's bytes and 64 KiB (pointers that repeat claim the
# same bytes again), and 4 times plus 256 KiB of zeros for the structures the end of the file cuts off. The
# instruments count apart (see song._Padding): the zeros of instruments cut short, and the slots whose stored bytes
# overlap those of another slot (each decodes its own waveform or sound, and is stored whole in a file stored
# anew), have their own budgets. Each block and play sequence listed loads into an object of a few hundred bytes,
# however little the file stores for it: at most _LOAD_CUT_ENTRIES of them, blocks and play sequences together,
# may load nothing from the file (a pointer of 0, past the end of the file or cut off by it, an array pointer of
# 0, or a block whose header holds no playable size), so that a small file listing tens of thousands of them is
# refused. A block, play sequence or play sequence command table whose stored bytes overlap those of one loaded
# before (pointers that repeat, or point into another's bytes) loads into objects of its own all the same: on
# top of its bytes, it claims the memory they take: _LOAD_OBJECT bytes for the block or play sequence,
# _LOAD_CELL for each cell of the block (its notes, once its grid is built) and _LOAD_COMMAND for each command
# of the table, so that a small file naming one block or play sequence many times is refused.
# Every block, and every placeholder standing for one the file lacks (see _PlaceholderPatterns), loads into a
# pattern whose grid is as wide as the song's widest block once built: each claims _GRID_OBJECT bytes, and for
# each of the song's channels _GRID_COLUMN bytes and _GRID_CELL for each of its rows, at most 4 times the file's
# bytes and _LOAD_GRID_SLACK (96 MiB) in all, so that a small file of tens of thousands of distinct tiny blocks
# next to one wide block, or of a thousand placeholders next to one, is refused (see _grids_claim). The
# slack lets a file of 2,000 small blocks load, at 4 channels and 64 rows each (67 MB claimed).
_LOAD_FACTOR = 4
_LOAD_STORED_SLACK = 1 << 16
_LOAD_CUT_SLACK = 1 << 18
_LOAD_CUT_ENTRIES = 1024
_LOAD_OBJECT = 512
_LOAD_CELL = 128
_LOAD_COMMAND = 64
_LOAD_GRID_SLACK = 96 << 20
_GRID_OBJECT = 1536                 # a pattern and the cells stored for it, before its grid is built
_GRID_COLUMN = 64                   # a channel's list of cells
_GRID_CELL = 128                    # a cell's note
_DEFAULT_CHANNELS = 4               # a song's channels when it has no block
_DEFAULT_ROWS = 64                  # a placeholder block's rows
_UINT32 = 'I' if array.array('I').itemsize == 4 else 'L'
_CLAIMED = frozenset({'blockarr', 'block', 'binfo', 'hlmask', 'bname', 'ptable', 'page', 'cxtable', 'cx', 'pseqarr',
                      'pseq', 'pcmd', 'sections', 'trackvols', 'trackpans', 'mmdinfo'})

# Song flags (``flags``) and ``flags2``.
FLAG_VOLHEX = 0x10
FLAG_8CHANNEL = 0x40
FLAG2_BEAT_MASK = 0x1F
FLAG2_BPM = 0x20
FLAG2_MIX = 0x80

# Instrument types (the instrument header's ``type``): the low 4 bits, and from MMD2 flags.
TYPE_HYBRID = -2
TYPE_SYNTH = -1
TYPE_SAMPLE = 0
TYPE_16BIT = 0x10
TYPE_STEREO = 0x20                  # the left channel, then the right one (the length is one channel's)
TYPE_DELTA = 0x40                   # each value is the difference from the one before
TYPE_PACKED = 0x80
_OCTAVE_PARTS = {1: 5, 2: 3, 3: 2, 4: 4, 5: 6, 6: 7}   # IFF multi-octave instruments: parts per type
_PLAIN_TYPES = frozenset({0, 1, 2, 3, 4, 5, 6, 7})     # 7: an external sample stored as a plain one

# Instrument extension flags.
_EXT_LOOP = 0x01

# Expansion structure: pointers (offset -> name).
_EXP_POINTERS = {0: 'nextmod', 4: 'iext', 12: 'anno', 20: 'iinfo', 32: 'rgb', 40: 'ninfo', 44: 'songname',
                 52: 'dumps', 56: 'mmdinfo', 60: 'rexx', 64: 'cmd3x', 68: 'trackinfo', 72: 'effectinfo'}
_EXP_DROPPED = {'nextmod': "the file's other songs", 'dumps': "MIDI dumps", 'rexx': "ARexx commands",
                'cmd3x': "MIDI command 3x settings", 'trackinfo': "track names", 'effectinfo': "effect groups"}


def _entries_held(at: int, count: int, size: int) -> int:
    """How many of the ``count`` pointers of an array at ``at`` a file of ``size`` bytes holds (none when ``at``
    is 0)."""
    return max(0, min(count, (size - at) // 4)) if at else 0


def _entries_empty(pointers: Iterable[int], size: int, head: int) -> int:
    """How many ``pointers`` (blocks or play sequences) name nothing a file of ``size`` bytes holds: 0, or
    a structure of ``head`` bytes past its end (see ``_LOAD_CUT_ENTRIES``)."""
    return sum(1 for at in pointers if not _HEADER_SIZE <= at <= size - head)


def _patterns_loaded(n_blocks: int, orders: Iterable[int]) -> int:
    """How many patterns loading a file of ``n_blocks`` listed blocks makes, its play sequences naming the
    blocks ``orders`` (entries from 0x8000 left out): one for each block listed or named, up to the 256th
    past those listed (see ``MEDSong._load_blocks``)."""
    top = max([n_blocks - 1, *orders])
    return min(top, max(n_blocks, MEDSong.MAX_PATTERNS) - 1) + 1


def _grids_claim(blocks: list[tuple[int, int]], n_patterns: int) -> int:
    """The memory the ``n_patterns`` patterns of a load claim (see ``_LOAD_GRID_SLACK``): ``blocks``, the tracks
    and rows of each block loaded from the file; the others placeholders, of 64 rows. Each grid is as wide as
    the widest block."""
    width = max((tracks for tracks, _ in blocks), default=_DEFAULT_CHANNELS)
    rows = sum(rows for _, rows in blocks) + _DEFAULT_ROWS * (n_patterns - len(blocks))
    return (_GRID_OBJECT + _GRID_COLUMN * width) * n_patterns + _GRID_CELL * width * rows


def _grids_too_large(size: int, claimed: int) -> bool:
    return claimed > _LOAD_FACTOR * size + _LOAD_GRID_SLACK


def _grids_too_large_text(size: int) -> str:
    return (f"Not a valid OctaMED module: its blocks claim far more memory than the file's {size} bytes allow once "
            f"loaded (each block's grid as wide as the song's widest block, and placeholders for the blocks the "
            f"file lacks): more than {_LOAD_FACTOR} times its size plus {_LOAD_GRID_SLACK >> 20} MiB.")


def _instrument_extent(read: Callable[[int, int], bytes], size: int, at: int, length: int,
                       kind: int) -> tuple[int, bool]:
    """How many bytes an instrument nodmod keeps as stored takes (its header, tables and waveforms), and
    whether a synthetic or hybrid one names data past the end of the file: its waveform offsets, cut short
    (stored anew, the zeros standing for them would be read as offsets), or a waveform. ``read(at, n)``: the
    file's bytes; ``size``: its size."""
    def pointer_ok(where: int, n: int) -> bool:
        return _HEADER_SIZE <= where and where + n <= size
    if kind >= 0:
        return _INSTR_HEADER_SIZE + length * (2 if kind & 0x20 else 1), False
    if not pointer_ok(at, _SYNTH_HEADER_SIZE):
        count_bytes = read(at + 20, 2)
        return _SYNTH_HEADER_SIZE, len(count_bytes) < 2 or 0 < struct.unpack('>H', count_bytes)[0] <= 64
    count = struct.unpack('>H', read(at + 20, 2))[0]
    count = count if count <= 64 else 0
    end = _SYNTH_HEADER_SIZE + 4 * count
    if not pointer_ok(at, end):
        return end, True
    outside = False
    for k, offset in enumerate(struct.unpack(f'>{count}I', read(at + _SYNTH_HEADER_SIZE, 4 * count))):
        where = at + offset
        hybrid_sample = kind == TYPE_HYBRID and k == 0       # an instrument header; else a waveform's length
        if offset < _SYNTH_HEADER_SIZE:
            continue
        if not pointer_ok(where, 6 if hybrid_sample else 2):
            outside = True
            continue
        if hybrid_sample:
            end = max(end, offset + _INSTR_HEADER_SIZE + struct.unpack('>I', read(where, 4))[0])
        else:
            end = max(end, offset + 2 + 2 * struct.unpack('>H', read(where, 2))[0])
    return end, outside


def _is_pcm_type(kind: int) -> bool:
    """Whether an instrument type is a sample nodmod decodes: 8-bit mono (a plain type), or 16-bit, stereo or
    delta-coded."""
    return kind in _PLAIN_TYPES or (kind > 0 and not kind & TYPE_PACKED and kind & 0x0F in _PLAIN_TYPES)


def _instruments_problem(read: Callable[[int, int], bytes], size: int, array_at: int, n_slots: int) -> str | None:
    """Why loading the instruments of a file of ``size`` bytes (``read(at, n)``: its bytes) is refused, or
    None: slots whose stored bytes overlap those of another slot, past their budget (see
    ``MEDSong._load_instrument``). For the probe; the load counts them as it reads them."""
    padding = _Padding(size)
    raw = read(array_at, 4 * n_slots) if array_at else b''
    for at in struct.unpack(f'>{n_slots}I', raw.ljust(4 * n_slots, b'\x00')):
        if not (at and _HEADER_SIZE <= at and at + _INSTR_HEADER_SIZE <= size):
            continue
        length, kind = struct.unpack('>Ih', read(at, _INSTR_HEADER_SIZE))
        if _is_pcm_type(kind):
            width, channels = (2 if kind & TYPE_16BIT else 1), (2 if kind & TYPE_STEREO else 1)
            frames = _planar_frames_to_load(length // width, size - at - _INSTR_HEADER_SIZE, width, channels,
                                            padding)
            span = _INSTR_HEADER_SIZE + length * channels
            # (the waveform the slot decodes, or the stored bytes it keeps, if more: see MEDSong._load_instrument)
            decoded = max(frames * width * channels, min(span, size - at))
        else:
            decoded = span = _frames_to_load(_instrument_extent(read, size, at, length, kind)[0], size - at, 1,
                                             padding)
        try:
            padding.claim(at, at + span, decoded)
        except NotImplementedError as error:
            return str(error)
    return None


def _load_too_large(size: int) -> str:
    return (f"Not a valid OctaMED module: its blocks, command pages, play sequences and MMDInfo entries claim far "
            f"more than the file's {size} bytes (pointers that repeat, sizes past the end of the file, or far more "
            f"blocks and play sequences than it can hold).")


def _note_name(value: int, base: int = _NOTE_BASE) -> str:
    index = value + base
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


_NOTE_NAMES = [''] + [_note_name(value) for value in range(1, 73)]
_NOTE_VALUES = {name: value for value, name in enumerate(_NOTE_NAMES) if name}
# MMD3 notes sound two octaves lower: 1 is C-2.
_NOTE_NAMES3 = [''] + [_note_name(value, _NOTE_BASE - 24) for value in range(1, 73)]
_NOTE_VALUES3 = {name: value for value, name in enumerate(_NOTE_NAMES3) if name}


def _note_tables(version: int) -> tuple[list[str], dict[str, int]]:
    return (_NOTE_NAMES3, _NOTE_VALUES3) if version >= 3 else (_NOTE_NAMES, _NOTE_VALUES)


def tempo_to_bpm(value: int, flags: int = 0, flags2: int = 0) -> float:
    """The tempo (BPM) a MED tempo value plays at, in a song with these ``flags`` and ``flags2``.

    By default a value above 10 plays at ``value / 0.264`` BPM and 1-10 are
    SoundTracker-compatible (``6 * 1773447 / 14500 / value`` BPM). In BPM mode
    (``flags2 & 0x20``) a value plays at ``value * rows_per_beat / 4`` BPM
    (``rows_per_beat`` is ``(flags2 & 0x1F) + 1``; values below 7: 111.5).
    In 8-channel mode (``flags & 0x40``) 1-10 play at 179, 164, 152, 141, 131,
    123, 116, 110, 104 and 99 BPM (higher values as 10). With software
    mixing (``flags2 & 0x80``) values below 8 play at 157.86 BPM.
    """
    eight = bool(flags & FLAG_8CHANNEL)
    if flags2 & FLAG2_BPM and not eight:
        return 111.5 if value < 7 else value * ((flags2 & FLAG2_BEAT_MASK) + 1) / 4
    if eight and value > 0:
        return float(_EIGHT_CHANNEL_TEMPOS[min(value, 10) - 1])
    mix = bool(flags2 & FLAG2_MIX)
    if not mix and 0 < value <= 10:
        return 6 * 1773447 / 14500 / value
    if mix and value < 8:
        return 157.86
    return value / 0.264


def _is_hex(text: str) -> bool:
    return all(c in '0123456789abcdefABCDEF' for c in text)


def _command_bpm(param: int, flags: int, flags2: int) -> int:
    """The whole BPM a ``0Fxx`` command (``0F01``-``0FF0``) plays: 112 for ``0F01`` / ``0F02``."""
    if param < 3:
        return 112
    return math.floor(tempo_to_bpm(param, flags, flags2) + 0.5)


def med_header_problem(data: bytes, size: int | None = None) -> str | None:
    """Why ``data`` (the start of a file of ``size`` bytes; default: all of it) is not an
    MMD0-MMD3 module, or None.

    The header must name a version (``MMD0``-``MMD3``), and its pointers must
    lie in the file, past the header: the song structure (788 bytes), the block
    array, the instrument array (or none) and the expansion structure (or none;
    older files can end within its 80 bytes).
    """
    if len(data) < _HEADER_SIZE:
        return f"the header is cut short ({len(data)} bytes, expected {_HEADER_SIZE})"
    if data[:3] != b'MMD' or data[3:4] not in (b'0', b'1', b'2', b'3'):
        return f"no MMD0-MMD3 signature (found {bytes(data[:4])!r})"
    size = len(data) if size is None else size
    song, blocks, samples, exp = (struct.unpack_from('>I', data, at)[0] for at in (8, 16, 24, 32))
    if song < _HEADER_SIZE or song + _SONG_SIZE > size:
        return f"the song structure (at {song}) is not in the file"
    if blocks < _HEADER_SIZE or blocks > size:
        return f"the block array (at {blocks}) is not in the file"
    if samples and (samples < _HEADER_SIZE or samples > size):
        return f"the instrument array (at {samples}) is not in the file"
    if exp and (exp < _HEADER_SIZE or exp >= size):
        return f"the expansion structure (at {exp}) is not in the file"
    return None


def _decode_cell(raw: bytes | bytearray, at: int, version: int) -> tuple[int, int, int, int]:
    """``(note, instrument, command, parameter)`` of the stored cell at ``at``."""
    if version == 0:
        b0, b1, param = raw[at], raw[at + 1], raw[at + 2]
        return b0 & 0x3F, (b1 >> 4) | ((b0 & 0x80) >> 3) | ((b0 & 0x40) >> 1), b1 & 0x0F, param
    return raw[at] & 0x7F, raw[at + 1] & 0x3F, raw[at + 2], raw[at + 3]


def _cell_model(note: int, instrument: int, command: int, param: int,
                names: list[str] = _NOTE_NAMES) -> tuple[str, int, str]:
    """``(period, instrument, effect)`` as nodmod models a stored cell."""
    return (names[note] if note <= 72 else '', instrument,
            f"{command:02X}{param:02X}" if command or param else '')


def _effect_bytes(effect: str) -> tuple[int, int]:
    return (int(effect[:2], 16), int(effect[2:], 16)) if effect else (0, 0)


def _converts(command: int, param: int, volhex: bool) -> bool:
    """Whether a stored command plays as an effect of its own (one that takes a cell's effect slot)."""
    if command in (0x01, 0x02, 0x0D):
        return param != 0
    if command == 0x08:
        return False
    if command == 0x09:
        return 0 < param <= 0x20
    if command == 0x0C:
        return volhex or param < 0x99
    if command == 0x0F:
        return param <= 0xF3 or param in (0xF8, 0xF9, 0xFD)    # FA, FB, FE: nothing; FFF: a note off
    if command == 0x1C:
        return 0 < param <= 128
    if command == 0x1F:
        return param != 0
    if command in (0x10, 0x11, 0x12, 0x14, 0x15, 0x16, 0x18, 0x19, 0x1A, 0x1B, 0x1D, 0x1E, 0x0E):
        return True
    if command == 0x2E:
        return param <= 0x10 or param >= 0xF0
    return command < 0x10 and bool(command or param)


def _keeps_tempo_byte(command: int, param: int, volhex: bool) -> bool:
    """Whether a cell lets a tempo past 255 BPM on the row above it play whole.

    Such a tempo takes the next row of its track for its low byte. A cell whose
    command plays as an effect of its own takes that place, and the tempo plays
    at 255 BPM; unless the command can play from a volume column instead (a
    volume, a portamento, a vibrato, some volume slides, a sample offset).
    """
    if not _converts(command, param, volhex):
        return True
    if command in (0x01, 0x02, 0x03, 0x04, 0x0C, 0x14, 0x19, 0x1A, 0x1B, 0x2E):
        return True
    if command in (0x05, 0x06):
        return param == 0
    if command in (0x0A, 0x0D):      # a slide with a speed; 0A00 repeats the last one and cannot move
        return param != 0 and (param & 0x0F in (0, 0x0F) or param >> 4 in (0, 0x0F))
    return False


# Command pages ----------------------------------------------------------------------------------------------
# A cell plays one command and keeps a second one in a volume column. The command pages of a block play
# over its cells, one page after the other (each over every row): a page's command takes the cell's place,
# and the cell keeps the one it had too when one of the two can play from a volume column (some volumes,
# slides, portamentos, vibratos, panning); else the one of more weight (below) stays. Two commands of one
# kind: the later one. A tempo past 255 BPM takes the next row of its track for its low byte.
# Kinds of command, by weight (a heavier one stays when only one can):
(_K_NONE, _K_XPARAM, _K_SYNTH_JUMP, _K_TREMOLO, _K_VIBRATO, _K_FINE_PORTA, _K_EXTENDED, _K_MIDI, _K_PANNING,
 _K_PORTA_UP, _K_PORTA_DOWN, _K_VOLUME_SLIDE, _K_VIBRATO_VOLUME, _K_VOLUME, _K_OFFSET_PERCENT, _K_OFFSET,
 _K_ARPEGGIO, _K_PORTA_DURATION, _K_TONE_PORTA, _K_TONE_PORTA_VOLUME, _K_TEMPO, _K_SPEED, _K_JUMP,
 _K_BREAK) = (0, 2, 4, 6, 8, 9, 14, 16, 19, 24, 28, 31, 33, 34, 38, 39, 43, 44, 45, 46, 54, 55, 56, 57)
_IT_PORTA_STEPS = (0x00, 0x01, 0x04, 0x08, 0x10, 0x20, 0x40, 0x60, 0x80, 0xFF)
_EXTENDED = {0x11: 0x10, 0x12: 0x20, 0x15: 0x50, 0x16: 0x60, 0x18: 0xC0, 0x1A: 0xA0, 0x1B: 0xB0}
_NOTE_EXTENDED = {0xF1: 0x93, 0xF2: 0xD3, 0xF3: 0x92, 0xF8: 0x01, 0xF9: 0x00}


def _command_kind(command: int, param: int, param2: int, has_note: bool, volhex: bool, flags: int,
                  flags2: int) -> tuple[int, int, int | None] | None:
    """``(kind, parameter, low tempo byte)`` a cell's command plays as, or None for one that plays nothing
    (the cell keeps what it had)."""
    low = min(param, 0x0F)
    if command == 0x00:
        return (_K_ARPEGGIO, param, None) if param else None
    if command in (0x01, 0x02):
        return ((_K_PORTA_UP if command == 1 else _K_PORTA_DOWN), param, None) if param else None
    if command == 0x03:
        return _K_TONE_PORTA, param, None
    if command == 0x04:                    # (twice as deep as ProTracker's)
        return _K_VIBRATO, (param & 0xF0) | min((param & 0x0F) * 2, 0x0F), None
    if command == 0x05:
        return (_K_TONE_PORTA_VOLUME, param, None) if param else (_K_TONE_PORTA, 0, None)
    if command == 0x06:
        return (_K_VIBRATO_VOLUME, param, None) if param else (_K_VIBRATO, 0, None)
    if command == 0x07:
        return _K_TREMOLO, param, None
    if command == 0x09:
        return (_K_SPEED, param, None) if 0 < param <= 0x20 else None
    if command == 0x0A:
        return _K_VOLUME_SLIDE, param, None
    if command == 0x0B:
        return _K_JUMP, param, None
    if command == 0x0C:
        return (_K_VOLUME, param, None) if volhex or param < 0x99 else None
    if command == 0x0D:
        return (_K_VOLUME_SLIDE, param, None) if param else None
    if command == 0x0E:
        return _K_SYNTH_JUMP, param, None
    if command == 0x0F:
        if param == 0:
            return _K_BREAK, 0, None
        if param <= 0xF0:
            bpm = _command_bpm(param, flags, flags2)
            return (_K_TEMPO, bpm, None) if bpm <= 255 else (_K_TEMPO, bpm >> 8, bpm & 0xFF)
        if param in _NOTE_EXTENDED:
            return _K_EXTENDED, _NOTE_EXTENDED[param], None
        return (_K_PORTA_DURATION, 0, None) if param == 0xFD else None
    if command in (0x10, 0x1C):
        return (_K_MIDI, param, None) if command == 0x10 or 0 < param <= 128 else None
    if command in _EXTENDED:
        return _K_EXTENDED, _EXTENDED[command] | (param & 0x0F if command == 0x15 else low), None
    if command == 0x14:
        return _K_VIBRATO, param, None
    if command == 0x19:
        return _K_OFFSET, param, None
    if command == 0x1D:
        return _K_BREAK, param, None
    if command == 0x1E:
        return _K_EXTENDED, 0xE0 | low, None
    if command == 0x1F:
        if param & 0xF0:
            return _K_EXTENDED, 0xD0 | param >> 4, None
        return (_K_EXTENDED, 0x90 | param, None) if param else None
    if command == 0x20:
        return (_K_FINE_PORTA, 0x9F, None) if not param and not param2 and has_note else None
    if command == 0x29:
        return (_K_OFFSET_PERCENT, param, None) if param2 else None
    if command == 0x2E:
        return (_K_PANNING, param, None) if param <= 0x10 or param >= 0xF0 else None
    return None


def _fits_volume_column(kind: int, param: int, force: bool) -> bool:
    """Whether a command can play from a volume column (``force``: losing precision)."""
    if kind in (_K_VOLUME, _K_PANNING):
        return True
    if kind in (_K_PORTA_UP, _K_PORTA_DOWN):
        return force or (not param & 3 and param < 0xE0)
    if kind == _K_TONE_PORTA:
        return force or param >= 0xF0 or param in _IT_PORTA_STEPS
    if kind == _K_VIBRATO:
        return force or ((param & 0x0F) <= 9 and not param & 0xF0)
    if kind == _K_VOLUME_SLIDE:
        return bool(param) and (not param & 0x0F or not param & 0xF0 or param & 0x0F == 0x0F
                                or param & 0xF0 == 0xF0)
    if kind == _K_EXTENDED:
        return param & 0xF0 in (0x80, 0xA0, 0xB0)
    return False


def _two_commands(new: tuple[int, int], old: tuple[int, int]) -> tuple[int, int, tuple[int, int] | None]:
    """``(kind, parameter, volume column)`` of a cell given ``new`` over ``old`` (see above): the volume
    column holds ``(kind, parameter)`` of the other command, or None."""
    first, second = new, old
    for attempt in range(4):              # the new one, the old one; then each losing precision
        if first[0] == _K_NONE or _fits_volume_column(first[0], first[1], attempt > 1):
            return second[0], second[1], (first[0], first[1]) if first[0] != _K_NONE else None
        first, second = second, first
    if first[0] > second[0]:
        first, second = second, first
    if second[0] == _K_OFFSET:
        return first[0], first[1], (second[0], second[1])
    return second[0], second[1], None


def _paged_track(pages: list[dict[int, tuple[int, int, int]]], notes: set[int], n_rows: int, volhex: bool,
                 flags: int, flags2: int) -> dict[int, tuple[int, int]]:
    """What each row of a track plays, ``row -> (kind, parameter)``, from its pages' ``row -> (command,
    parameter, extra byte)``, the main page first."""
    return {row: (cell[0], cell[1]) for row, cell in _paged_cells(pages, notes, n_rows, volhex, flags, flags2).items()}


def _paged_cells(pages: list[dict[int, tuple[int, int, int]]], notes: set[int], n_rows: int, volhex: bool,
                 flags: int, flags2: int) -> dict[int, list]:
    """:func:`_paged_track`, each row as ``[kind, parameter, volume column]`` (see ``_two_commands``)."""
    state: dict[int, list] = {}
    for page in pages:
        for row in sorted(page):
            command, param, param2 = page[row]
            if row >= n_rows or (not command and not param):
                continue
            played = _command_kind(command, param, param2, row in notes, volhex, flags, flags2)
            if played is None:
                continue
            kind, value, low = played
            old = state.get(row) or [_K_NONE, 0, None]
            cell = [kind, value, old[2]]
            if old[0] != _K_NONE and kind != old[0]:
                combined = False
                if kind == _K_VOLUME_SLIDE and old[0] in (_K_VIBRATO, _K_TONE_PORTA_VOLUME) and not old[1]:
                    cell[0] = _K_VIBRATO_VOLUME if old[0] == _K_VIBRATO else _K_TONE_PORTA_VOLUME
                    combined = True
                elif old[0] == _K_VOLUME_SLIDE and kind in (_K_VIBRATO, _K_TONE_PORTA_VOLUME) and not value:
                    cell[0] = _K_VIBRATO_VOLUME if kind == _K_VIBRATO else _K_TONE_PORTA_VOLUME
                    cell[1] = old[1]
                    combined = True
                if not combined and not old[2]:
                    cell = list(_two_commands((kind, value), (old[0], old[1])))
                if row > 0 and old[0] == _K_XPARAM and cell[0] != _K_XPARAM and row - 1 in state:
                    state[row - 1][1] = 255           # the tempo above lost its low byte: 255 BPM
            state[row] = cell
            if low is not None:
                if row < n_rows - 1:
                    below = state.get(row + 1)
                    state[row + 1] = [_K_XPARAM, low, below[2] if below else None]
                else:
                    cell[1] = 255                     # no row for the low byte
    return state


class MEDNote(Note):
    """An OctaMED cell: a note, an instrument and a four-digit effect (``C-5 01 0906``), and the
    cell's command on the block's first three command pages (``effect2`` to ``effect4``; MMD1 and later)."""

    __slots__ = _PAGE_COLUMNS
    _FIELDS = ('instrument_idx', 'period', 'effect') + _PAGE_COLUMNS

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', effect2: str = '',
                 effect3: str = '', effect4: str = ''):
        # Set directly rather than through Note.__init__: blocks create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.effect = effect
        self.effect2 = effect2
        self.effect3 = effect3
        self.effect4 = effect4

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.effect2, self.effect3, self.effect4)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        effect2=self.effect2, effect3=self.effect3, effect4=self.effect4)

    def is_empty(self) -> bool:
        return not (self.instrument_idx or self.period or self.effect or self.effect2 or self.effect3
                    or self.effect4)

    def __repr__(self):
        period = self.period or '---'
        sample = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        text = f"{period} {sample} {self.effect or '----'}"
        if self.effect2 or self.effect3 or self.effect4:     # (the command pages, when the cell has any)
            text += ' ' + ' '.join(getattr(self, column) or '----' for column in _PAGE_COLUMNS)
        return text


@dataclass
class MEDSequence:
    """One of an OctaMED song's play sequences (MMD2, MMD3; MMD0 and MMD1 songs have one): a name (32
    characters) and an order list.

    ``order_list_raw`` holds the stored entries (block numbers; entries from ``0x8000`` are skipped);
    ``pattern_seq`` the blocks played. ``commands`` are the play sequence's commands, as stored:
    ``(position, command, extra bytes)``, where command 1 stops the song at that position of
    ``pattern_seq`` and command 2 jumps from there to the song position its first two extra bytes name.
    Edit the selected sequence through the song (``pattern_seq``, ``add_to_sequence``, ...). Commands
    keep their positions when orders are added or removed: edit ``commands`` to move them along.
    """

    name: str = ''
    order_list_raw: list[int] = field(default_factory=list)
    pattern_seq: list[int] = field(default_factory=list)
    commands: list[tuple[int, int, bytes]] = field(default_factory=list)


class MEDSample(Sample):
    """An OctaMED instrument (sample): MOD's fields and MED's own.

    - ``volume``: 0-64. ``finetune``: 0-15 as in MOD (8-15 are -8 to -1; the
      instrument extension stores it).
    - ``transpose``: semitones added to every note played with it (-128 to 127).
    - ``hold``, ``decay``: MED's hold and decay (0-255; the instrument extension stores them).
    - ``default_pitch``: the note the instrument plays without one (0: none).
    - ``midi_channel``, ``midi_preset``: MIDI settings (0: none).
    - ``instrument_type``: as stored: 0 a sample, 1-6 an IFF instrument of
      5, 3, 2, 4, 6 or 7 octaves (``waveform`` holds them all, the lowest
      first), 7 an external sample, -1 a synthetic and -2 a hybrid
      instrument. Samples may add flags: ``0x10`` 16-bit, ``0x20`` stereo,
      ``0x40`` delta-coded, ``0x80`` packed (kept as stored). New data sets the
      type from its width and channels (and drops the delta coding); data
      changed in place keeps it (a delta-coded type saves the data delta-coded).
    - ``is_16bit``, ``is_stereo``: the sample's width and channels;
      ``waveform_right`` is the right channel of a stereo sample (else None).
    - ``synth``: the sound of a synthetic or hybrid instrument
      (:class:`~nodmod.MEDSynth`: its programs, its waveforms and a
      hybrid's sample), or ``None``. Setting one makes the slot such an
      instrument (``instrument_type`` -1, or -2 with a sample) and empties
      ``waveform``; setting ``None`` on such an instrument empties the slot. A
      hybrid instrument's ``repeat_point`` and ``repeat_len`` are its sample's
      loop.
    - ``is_opaque``: an instrument whose sound is not in ``waveform``, which
      is empty: synthetic and hybrid instruments, and samples stored in a way
      nodmod does not decode (kept as stored; so are synthetic and hybrid
      instruments whose ``synth`` cannot be read, which is then ``None``).
      Giving it a waveform makes it a plain sample.
    - MIDI instruments are slots with a ``midi_channel`` (1-16): ``midi_preset``
      and ``transpose`` are their settings, and they need no sample data.
    """

    def __init__(self) -> None:
        super().__init__()
        self.transpose = 0
        self.hold = 0
        self.decay = 0
        self.default_pitch = 0
        self.midi_channel = 0
        self.midi_preset = 0
        self.instrument_type = TYPE_SAMPLE
        self.is_16bit = False
        self.is_stereo = False
        self._waveform_right: array.array | None = None

    @property
    def waveform_right(self) -> 'array.array | None':
        """The right channel of a stereo sample, or ``None``."""
        if '_pending' in self.__dict__:
            self._decode_pending()
        return self.__dict__.get('_waveform_right')

    @waveform_right.setter
    def waveform_right(self, value) -> None:
        if '_pending' in self.__dict__:
            self._decode_pending()
        self._waveform_right = value
        if len(self.waveform):
            self._data_given()

    def _decode_pending(self) -> None:
        decode, args, _ = self.__dict__.pop('_pending')
        channels = decode(*args)
        self._waveform = channels[0]
        self._waveform_right = channels[1] if len(channels) > 1 else None

    @property
    def is_opaque(self) -> bool:
        """Whether the instrument's sound is not in ``waveform`` (synthetic, hybrid, or a sample stored in a way
        nodmod does not decode): see the class docstring."""
        return (self.__dict__.get('_med_opaque') is not None or self.__dict__.get('_synth') is not None) \
            and self._frame_count() == 0

    @property
    def synth(self) -> 'MEDSynth | None':
        """A synthetic or hybrid instrument's sound, or ``None``: see the class docstring."""
        if self._frame_count():
            return None                      # sample data (also given in place): a sample, as is_opaque says
        if '_synth' in self.__dict__:
            return self.__dict__['_synth']
        synth = _medsynth.loaded_synth(self)              # read when first asked for
        if synth is not None:
            self.__dict__['_synth'] = synth
        return synth

    @synth.setter
    def synth(self, value: 'MEDSynth | None') -> None:
        if value is None:
            if self.__dict__.get('_synth') is None and self.instrument_type not in (TYPE_SYNTH, TYPE_HYBRID):
                return                       # not such an instrument: nothing to empty
            self.__dict__.pop('_med_opaque', None)
            self.instrument_type = TYPE_SAMPLE
            self.repeat_point = self.repeat_len = 0
        else:
            if not isinstance(value, MEDSynth):
                raise TypeError(f"synth is a MEDSynth or None, not {type(value).__name__}.")
            value._check()
            self.instrument_type = TYPE_HYBRID if value.sample is not None else TYPE_SYNTH
            if value.sample is None:
                self.repeat_point = self.repeat_len = 0
            if value is not self.__dict__.get('_synth'):
                # Another sound: its copy of the loop (see medsynth) is written from the instrument's loop.
                self.__dict__.pop('_med_loop', None)
        self.__dict__.pop('_pending', None)
        self.__dict__.pop('_med_kind', None)
        self._waveform = array.array('b')
        self._waveform_right = None
        self.is_16bit = self.is_stereo = False
        self.__dict__['_synth'] = value

    def _loop_frames(self) -> int:
        """The frames the loop plays in: the sample's, or a hybrid instrument's sample's."""
        return self._frame_count() or _medsynth.hybrid_frames(self)

    def _hybrid_stand_in(self) -> Sample | None:
        """A hybrid instrument's sample and loop as a plain sample (for the loop checks), else None."""
        synth = self.synth if self.instrument_type == TYPE_HYBRID and not self._frame_count() else None
        if synth is None or synth.sample is None:
            return None
        _medsynth.check_sequence(synth.sample, "hybrid sample")
        stand_in = Sample()
        stand_in.waveform = synth.sample
        stand_in.repeat_point, stand_in.repeat_len = self.repeat_point, self.repeat_len
        return stand_in

    def validate_loop(self) -> None:
        """See :meth:`Sample.validate_loop` (a hybrid instrument's loop is checked against its sample)."""
        stand_in = self._hybrid_stand_in()
        if stand_in is None:
            return super().validate_loop()
        stand_in.validate_loop()

    def sanitize_loop(self, *, mode: str = "coerce") -> None:
        """See :meth:`Sample.sanitize_loop` (a hybrid instrument's loop is kept within its sample)."""
        stand_in = self._hybrid_stand_in()
        if stand_in is None:
            return super().sanitize_loop(mode=mode)
        stand_in.sanitize_loop(mode=mode)
        self.repeat_point, self.repeat_len = stand_in.repeat_point, stand_in.repeat_len

    def _set_waveform(self, value) -> None:
        Sample.waveform.fset(self, value)
        if len(value):
            self._data_given()
        elif self.__dict__.get('_med_opaque') is None and self.__dict__.get('_synth') is None:
            # No data: no right channel, and a type without the stereo and delta flags. (An instrument kept as
            # stored, or with a synthetic or hybrid sound, has no waveform: it keeps its type.)
            self._waveform_right = None
            self.is_stereo = False
            self.is_16bit = getattr(value, 'typecode', 'b') == 'h'
            kind = getattr(self, 'instrument_type', TYPE_SAMPLE)
            if isinstance(kind, int) and not isinstance(kind, bool) and 0 <= kind and not kind & TYPE_PACKED:
                self.instrument_type = kind & 0x0F | (TYPE_16BIT if self.is_16bit else 0)

    waveform = property(Sample.waveform.fget, _set_waveform, doc=Sample.waveform.__doc__)

    def _data_given(self) -> None:
        """The instrument got sample data: one kept as stored becomes a plain sample, a multi-octave one
        whose data no longer splits into its octaves a one-octave sample, and the type's flags follow the
        data (16-bit, stereo; not delta-coded)."""
        kind = self.instrument_type
        self.__dict__.pop('_synth', None)
        if self.__dict__.pop('_med_opaque', None) is not None or not isinstance(kind, int) or kind < 0 \
                or kind & TYPE_PACKED or kind & 0x0F not in _PLAIN_TYPES:
            kind = TYPE_SAMPLE
        kind &= 0x0F
        parts = _OCTAVE_PARTS.get(kind)
        if parts and self._frame_count() % ((1 << parts) - 1):
            kind = TYPE_SAMPLE
        right = self.waveform_right
        self.is_16bit = getattr(self.waveform, 'typecode', 'b') == 'h'
        self.is_stereo = right is not None and len(right) > 0
        self.instrument_type = kind | (TYPE_16BIT if self.is_16bit else 0) | (TYPE_STEREO if self.is_stereo else 0)


class _MEDVolumes(_scaling._Volumes):
    """``scale_volume`` for MED: ``0Cxx`` sets the volume (in decimal digits unless the song's
    hexadecimal-volume flag is set); ``0Axy`` / ``0Dxy`` slide it, and so do ``05xy`` / ``06xy`` (with a
    tone portamento or a vibrato); ``1Axx`` / ``1Bxx`` slide it once per row (by at most 15). Commands on
    command pages count too."""

    def __init__(self, song) -> None:
        super().__init__(song)
        # Cells of blocks storing 7-bit volumes (see MEDSong._is_vol7bit).
        self.wide = {id(cell) for pat in song.patterns if song._is_vol7bit(pat) for column in pat.data
                     for cell in column}

    def explicit(self, note) -> list[tuple[str, int]]:
        out = []
        for column in _ALL_COLUMNS:
            effect = getattr(note, column).upper()           # (cells set directly may hold lowercase digits)
            if len(effect) == 4 and effect[:2] == '0C' and _is_hex(effect):
                value = cast(MEDSong, self.song)._volume_of(int(effect[2:], 16), id(note) in self.wide)
                if value is not None:
                    out.append((column, value))
        return out

    def write(self, note, where: str, value: int) -> None:
        setattr(note, where, cast(MEDSong, self.song)._volume_effect(value, id(note) in self.wide))

    def free_place(self, note) -> str | None:
        """The cell's first free column (a command page past the main one: MMD1 and later) where a volume plays
        and the cell keeps playing what it plays, or None. Near a tempo past 255 BPM (or in a block with more
        command pages) the rows next to it must keep playing what they play too (see ``_TEMPO_RULE``)."""
        song = cast(MEDSong, self.song)
        columns = song._EFFECT_COLUMNS
        free = [column for column in columns if not getattr(note, column)]
        if not free:
            return None
        volume = song._volume_effect(64, id(note) in self.wide)
        where = self._place_of(note)
        if where is not None:
            pat, channel, row = where
            blocks = self.__dict__.setdefault('_blocks', {})
            if id(pat) not in blocks:            # (read once per block: scale_volume does not change them)
                n_ch = song._stored_tracks(pat)
                blocks[id(pat)] = (song._more_pages(pat, n_ch), song._extra_now(pat, n_ch))
            more, extra = blocks[id(pat)]
            if song._fast_tempo_near(pat, channel, row, volume, more):
                return next((column for column in free
                             if song._volume_fits(pat, channel, row, column, volume, more, extra)), None)
        if len(columns) - len(free) < 2:
            return free[0]                       # a volume plays next to any one command (in the volume column)
        before = song._cell_plays(note)
        for column in free:
            trial = copy.copy(note)
            setattr(trial, column, volume)
            after = song._cell_plays(trial)
            if _K_VOLUME in {kind for kind, _ in after} and before <= after:
                return column
        return None

    def _place_of(self, note) -> tuple[Pattern, int, int] | None:
        """``(block, channel, row)`` of a cell."""
        places = self.__dict__.get('_places')
        if places is None:
            places = self._places = {id(cell): (pat, ch, row) for pat in self.song.patterns
                                     for ch, column in enumerate(pat.data) for row, cell in enumerate(column)}
        return places.get(id(note))

    def slides(self, note, factor):
        out = []
        for column in _ALL_COLUMNS:
            given = getattr(note, column)
            effect = given.upper()
            if len(effect) != 4 or effect[:2] not in ('05', '06', '0A', '0D', '1A', '1B') or not _is_hex(effect):
                continue
            command, param = effect[:2], int(effect[2:], 16)
            if factor == 1:
                new = effect
            elif command in ('05', '06', '0A', '0D'):
                new = f"{command}{_scaling.scale_slide_arg(param, factor, False):02X}"
            else:
                new = f"{command}{_scaling.scale_rate(min(param, 15), factor):02X}" if param else effect
            out.append((lambda column=column, new=new: setattr(note, column, new)) if new != given
                       else (lambda: None))
        return out


_TEMPO_RULE = ("A tempo past 255 BPM takes the next row of its track for its low byte: it plays at 255 BPM on a "
               "block's last row or when that row's command takes the place (one that cannot play from a volume "
               "column), and a command it overwrites there does not play.")

# The song and (sequence position, row) an effect helper is writing into, while it runs (see
# MEDSong._column_conflict).
_HELPER_ROW: contextvars.ContextVar[tuple[object, int, int] | None] = contextvars.ContextVar('_MED_HELPER_ROW',
                                                                                             default=None)


def _timing_words(command: tuple[str, int]) -> str:
    """A timing command ``(letter, parameter)`` of :meth:`MEDSong._played_rows`, in words."""
    letter, param = command
    if letter == 'S':
        return f"loop 16{param & 0x0F:02X}" if param >> 4 == 0xB else f"row repeat 1E{param & 0x0F:02X}"
    return {'A': f"speed {param}", 'T': f"tempo {param} BPM", 'B': f"jump to position {param}",
            'C': f"break to row {param}"}.get(letter, f"{letter}{param:02X}")


def _is_sequence(values: Any) -> bool:
    """Whether ``values`` is a sequence (a list, a tuple, ...; not text or bytes)."""
    return isinstance(values, collections.abc.Sequence) and not isinstance(values, (str, bytes, bytearray))


def _is_int(value: Any) -> bool:
    """Whether ``value`` is an int (a NumPy int too; not a bool)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _ints_within(values: Any, lo: int, hi: int) -> bool:
    """Whether ``values`` is a sequence of ints (not bools) from ``lo`` to ``hi``."""
    return _is_sequence(values) and all(_is_int(v) and lo <= v <= hi for v in values)


def _without_tempos(commands: list[tuple[int, str, Any]]) -> list[tuple]:
    """A row's timing commands (see :meth:`MEDSong._played_rows`) but the tempos' values."""
    return sorted((ch, letter, None if letter == 'T' else param) for ch, letter, param in commands)


def _set_tempo(bpm: int) -> tuple[str, int]:
    """MED's tempo commands set the tempo they name (see :meth:`MEDSong._played_rows`)."""
    return 'set', bpm


_MEDSongT = TypeVar('_MEDSongT', bound='MEDSong')   # copy() returns the song's own class


class MEDSong(_MultiSequenceMixin, _ProTrackerSong, _PlaceholderPatterns):
    """An OctaMED module, MMD0 to MMD3 (``.med``). See the module docstring for how it differs from MOD.

    ``version`` is 0 (``MMD0``) to 3 (``MMD3``); new songs are MMD1. ``flags`` and
    ``flags2`` are the song's flags (the tempo mode among them, see
    :meth:`tempo_to_bpm`); ``med_tempo`` is the header's tempo value; ``play_transpose`` the
    semitones every note is moved by (-128 to 127).

    ``sequences`` are the song's play sequences (:class:`MEDSequence`; MMD0 and MMD1 songs
    have one) and ``sections`` the play sequences the song plays, in turn, by index (MMD0 and
    MMD1: ``[0]``). ``pattern_seq`` is the selected play sequence's (see :meth:`select_sequence`);
    timing plays the sections, whichever is selected.
    """

    _FORMAT_NAME = 'MED'   # in error messages
    _SEQUENCE_CLASS = MEDSequence
    _MAX_SEQUENCES = 0xFFFF
    _MAX_SEQUENCE_NAME = 32               # (the stored field: a NUL ends a shorter one)
    _ORDER_SKIP = _SEQ_SKIP
    _EFFECT_EXAMPLE = '0906'
    _CELL_INSTRUMENT_MAX = _SLOTS
    _SAMPLE_CLASS = MEDSample
    _NOTE_CLASS = MEDNote
    SAMPLES = _SLOTS
    MAX_SAMPLE_BYTES = 0x7FFFFFFF
    MAX_CHANNELS = 64
    MAX_PATTERNS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_SPEED = 32
    _MIN_TEMPO_COMMAND = 1
    MAX_TEMPO = 1000
    GLOBAL_EFFECTS = frozenset({'09', '0B', '0F', '16', '1D', '1E'})
    _VOLUMES = _MEDVolumes
    _SAMPLE_TUNING_FIELDS = ('finetune', 'transpose')    # type: ignore[assignment]  # (MOD's has one field)

    def __init__(self) -> None:
        """Create an empty OctaMED module (MMD1): 4 channels, one 64-row block, speed 6, 125 BPM."""
        super().__init__()
        self.version = 1
        self.patterns = [self._new_pattern(self.ROWS)]
        self.samples = [MEDSample() for _ in range(self.SAMPLES)]
        self.flags = 0
        self.flags2 = 0
        self.med_tempo = _DEFAULT_TEMPO
        self._speed = _DEFAULT_SPEED
        self._songname = ''
        self._image = b''
        self._regions: dict[tuple, tuple[int, int]] = {}
        self._hdr_raw = b''
        self._song_raw = b''
        self._exp_raw = b''
        self._order_count: int | None = None
        self._loaded_version: int | None = None
        self._pseq_raw: dict[int, bytes] = {}             # MMD2/MMD3: the play sequences, as stored
        self._pcmd_raw: dict[int, tuple[list, bytes]] = {}  # and their command tables (with their end mark)
        self._pseq_ptrs: Sequence[int] = []
        self._loaded_play: tuple = ()     # MMD2/MMD3: the sections, play sequence count and track volumes loaded
        self._n_slots = 0                 # the song's instrument count, as stored
        self._ext_size = _NEW_EXT_SIZE
        self._info_size = _NEW_INFO_SIZE
        self._ext_count = 0
        self._info_count = 0
        self._exp_extra: dict[str, bytes] = {}    # rgb, ninfo: kept as stored
        self._mmdinfo: list[bytes] = []          # the MMDInfo chain, as stored
        self._track_vols = [64] * 16             # the tracks' volumes (MMD0/MMD1: the first 16), as stored
        self._track_pans: list[int] = []         # MMD2/MMD3: the tracks' panning (-16 to 16), as stored
        self.sections = [0]
        self._vol7bit = False                    # blocks store volumes of 0-127 (MMD3: blocks with command data)
        self._unplayable: list[int] = []         # blocks loaded that cannot be played (skipped)
        self._mmdc = False                       # loaded from an MMDC file (saved unpacked, as MMD0)
        self.play_transpose = 0
        self._med_ready = True

    _DIFF_PRIVATE = {**_ProTrackerSong._DIFF_PRIVATE, '_speed': 'default_speed', '_songname': 'songname'}

    @property
    def songname(self) -> str:
        """The song's name (the expansion structure stores it)."""
        return self.__dict__.get('_songname', '')

    @songname.setter
    def songname(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"Song names are strings, not {type(name).__name__}.")
        if '\x00' in name:
            raise ValueError(f"Invalid song name {name!r}: OctaMED names hold no NULs.")
        self._songname = name

    @property
    def file_extension(self) -> str:
        """File extension used when saving OctaMED songs."""
        return 'med'

    @property
    def was_packed(self) -> bool:
        """Whether the file loaded was packed with MMDC (an ``MMD0`` module with packed blocks). Such a song
        saves unpacked, as ``MMD0`` (``version`` 0), stored anew."""
        return self.__dict__.get('_mmdc', False)

    def _tracker_text(self) -> str:
        return f"MMD{self.version}"

    def copy(self: _MEDSongT) -> _MEDSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Speed and tempo ---------------------------------------------------------------

    def tempo_to_bpm(self, value: int) -> float:
        """The tempo (BPM) a tempo value (the header's, or a ``0Fxx`` parameter) plays at in this song's
        tempo mode (see :func:`nodmod.medsong.tempo_to_bpm`). ``0Fxx`` commands play it rounded to the
        whole BPM."""
        return tempo_to_bpm(value, self.flags, self.flags2)

    @property
    def default_speed(self) -> int:
        """Ticks per row the song starts with: the header's secondary tempo (1-32)."""
        return min(32, max(1, self._speed))

    @property
    def default_tempo(self) -> float:
        """The tempo (BPM) the header's tempo value plays at (see :meth:`tempo_to_bpm`; a value that
        plays at 0 BPM plays at 125)."""
        return self.tempo_to_bpm(self.med_tempo) or 125.0

    @property
    def initial_speed(self) -> int:
        return self.default_speed

    @property
    def initial_tempo(self) -> float:
        return self.default_tempo

    @initial_tempo.setter
    def initial_tempo(self, value: float) -> None:
        self.set_default_tempo(value)

    def set_default_speed(self, speed: int) -> None:
        """Set the speed the song starts with (1-32 ticks per row)."""
        self._check_range("speed", speed, 1, 32)
        self._speed = speed
        self._on_mutation()

    def _tempo_value(self, bpm: float, lowest: int = 1) -> int:
        """The tempo value (``lowest``-240) whose tempo is the nearest to ``bpm`` in this song's mode."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not bpm > 0 or not math.isfinite(bpm):
            raise ValueError(f"Invalid tempo {bpm!r} (expected a positive number of BPM).")
        return min(range(lowest, 241), key=lambda value: abs(self.tempo_to_bpm(value) - bpm))

    def set_default_tempo(self, bpm: float) -> None:
        """Set the starting tempo: the header gets the tempo value (1-240) that plays nearest to ``bpm``
        in the song's tempo mode (see :meth:`tempo_to_bpm`)."""
        self.med_tempo = self._tempo_value(bpm)
        self._on_mutation()

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """Set the tempo: ``0Fxx`` with the tempo value (3-240) that plays nearest to ``bpm`` in the song's
        tempo mode (see :meth:`tempo_to_bpm`; the command plays it rounded to the whole BPM).

        A tempo past 255 BPM takes the next row of its track for its low byte (see ``_played_rows``):
        the effect helpers raise ``ValueError`` rather than write one where it would play at 255 BPM (on a
        block's last row, or above a command that takes that place), or write a command that would make one
        play at 255 BPM or that it would keep from playing."""
        self._check_range("tempo", bpm, 1, self.MAX_TEMPO)
        value = self._tempo_value(bpm, 3)
        return self._write_named_effect(sequence_idx, channel, row, 'tempo', value, if_occupied=if_occupied)

    set_bpm = set_tempo

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """After this row, continue at row ``row_target`` of the next block: ``1Dxx`` (the row in hex, 0-255).
        MMD0 cells store only ``0F00`` (row 0)."""
        self._check_range("pattern break row", row_target, 0, 255)
        if self.version == 0:
            if row_target:
                raise ValueError("MMD0 files break to row 0 only (0F00); MMD1 files store 1Dxx.")
            return self._write_named_effect(sequence_idx, channel, row, 'next_pattern', 0, if_occupied=if_occupied)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_break', row_target,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64: ``0Cxx``, in decimal digits (``0C64``) unless the song's
        hexadecimal-volume flag (``flags & 0x10``) is set; then in hex, and in a block with command data
        (MMD3; not in a song saved as MMD0, whose blocks store none) as a 7-bit volume, twice the value
        (``0C7F`` for 64)."""
        self._check_range("volume", volume, 0, 64)
        if not self.flags & FLAG_VOLHEX:
            return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)
        value = int(self._volume_effect(volume, self._is_vol7bit(self._get_sequence_pattern(sequence_idx)))[2:], 16)
        return self._write_named_effect(sequence_idx, channel, row, 'hex_volume', value, if_occupied=if_occupied)

    def _is_vol7bit(self, pat: Pattern) -> bool:
        """Whether a block stores hex volumes of 0-127 (``0C7F`` the loudest): one with command data, as the
        song's version saves it (``MMD0`` blocks have none)."""
        return self.version > 0 and self._has_cmdext(pat)

    def _has_cmdext(self, pat: Pattern) -> bool:
        """Whether a block holds command data (saved in ``MMD1`` to ``MMD3`` files): its block information
        points to a table of command data arrays (also when the table's pointers are 0)."""
        data = getattr(pat, '_med_cmdext', None)
        if data is None:
            return self._vol7bit and getattr(pat, '_med_raw', None) is None    # (new blocks of such songs get it)
        return True

    def _volume_of(self, param: int, wide: bool = False) -> int | None:
        """The volume a ``0Cxx`` parameter sets, or None. In decimal digits a digit past 9 counts as
        its value (``0C4A``: 50), and ``0C99`` and above set none. In hex, a block storing 7-bit
        volumes (``wide``) sets half of ``xx & 0x7F``, rounded up."""
        if self.flags & FLAG_VOLHEX:
            return ((param & 0x7F) + 1) // 2 if wide else min(param & 0x7F, 64)
        if param >= 0x99:
            return None
        return min((param >> 4) * 10 + (param & 0x0F), 64)

    def decode_effect(self, effect: str) -> EffectInfo:
        """See :meth:`Song.decode_effect`. In a song that stores volumes in hex (``flags & 0x10``),
        ``0Cxx`` decodes as ``hex_volume`` with its hex parameter."""
        return self._hex_volume(decode_effect(effect, self._effect_format))

    def _hex_volume(self, info: Any) -> Any:
        """A decoded ``0Cxx`` (an EffectInfo or EffectView) as this song plays it."""
        if info.command == '0C' and self.flags & FLAG_VOLHEX:
            return dataclasses.replace(info, name='hex_volume', value=info.arg)
        return info

    def iter_effects(self, *, sequence_only: bool = True, include_empty: bool = False,
                     decoded: bool = True) -> Iterator[EffectView]:
        """See :meth:`Song.iter_effects`; ``0Cxx`` decodes as :meth:`decode_effect` does."""
        for view in super().iter_effects(sequence_only=sequence_only, include_empty=include_empty, decoded=decoded):
            yield self._hex_volume(view) if view.command == '0C' else view

    def _volume_effect(self, volume: int, wide: bool = False) -> str:
        if self.flags & FLAG_VOLHEX:
            return f"0C{min(2 * volume, 0x7F) if wide else volume:02X}"
        return f"0C{volume:02d}"

    def scale_tempo(self, factor: float) -> list[str]:
        """Play the whole song ``factor`` times as fast: the header's tempo value and every ``0Fxx`` tempo
        become the values that play nearest to their tempo times ``factor`` (see :meth:`tempo_to_bpm`).
        Speeds are not changed. Tempos on the first three command pages (``effect2``-``effect4``) are scaled too;
        those on the pages past the third are kept as stored (a note says so).

        A tempo is scaled from the tempo it plays at (a ``0Fxx`` past 255 BPM that plays at 255, see
        ``_played_rows``, from 255). A tempo that does not play (another command of its cell takes its
        place, such as a break on a command page or a later tempo of the cell) is left as it is. ``factor`` 1
        changes nothing.

        :return: Notes on what did not scale exactly (MED tempo values are steps).
        :raises ValueError: The song is not changed when a tempo would leave the tempos the song's tempo mode
            plays (for ``0Fxx``, at most 1000 BPM), or when a tempo scaled past 255 BPM, which takes the next
            row of its track for its low byte, would take the place of a command there (any command, a volume
            or a slide too) or could not take its low byte (it would play at 255 BPM).
        """
        factor = _scaling.check_factor(factor, "tempo", allow_zero=False)
        if factor == 1:
            return []
        before = self.get_song_duration()
        errors: list[str] = []
        edits: list[tuple[Pattern, int, int, str, str]] = []
        kept = 0                    # tempos that play from command pages past the third (not scaled)
        commands = [min(_command_bpm(value, self.flags, self.flags2), self.MAX_TEMPO) for value in range(3, 241)]
        low, high = min(commands), max(commands)
        for p_idx, pat in enumerate(self.patterns):
            columns: dict[int, dict[int, Note]] = {}
            for ch, row, note in pat._cells_by_channel():
                columns.setdefault(ch, {})[row] = note
            n_ch = self._stored_tracks(pat)
            more = self._more_pages(pat, n_ch)
            extra = self._extra_now(pat, n_ch)
            for ch in sorted(set(columns) | set(range(n_ch) if more else ())):
                column = columns.get(ch, {})
                # Rows with a tempo on a page past the third: that one plays (two of a kind: the later page's),
                # kept as stored; the tempos of the cell's own columns do not play.
                later = {row for row in range(pat.n_rows) for _, data in more if ch < n_ch
                         and data[2 * (row * n_ch + ch)] == 0x0F and 0 < data[2 * (row * n_ch + ch) + 1] <= 0xF0}
                if not column and not later:
                    continue
                paged = self._paged_timing(pat, column, ch, n_ch, more, extra) \
                    if more or self._has_pages(column.values()) else None
                kept += sum(1 for row in later if paged is not None and any(letter == 'T' for letter, _ in
                                                                            paged.get(row, [])))
                for row, note in column.items():
                    names = [name for name in self._EFFECT_COLUMNS if self.get_bpm(getattr(note, name))]
                    if row in later:
                        continue
                    for name in names:
                        effect = getattr(note, name)
                        if paged is None:
                            played = self._command_tempo(pat, column, row, effect)
                        else:
                            # With command pages: the last tempo of the cell plays, unless a command of more
                            # weight takes its place; the others do not play, and are left as they are.
                            playing = [value for letter, value in paged.get(row, []) if letter == 'T']
                            played = playing[0] if playing and name == names[-1] else None
                        if played is None:
                            continue
                        bpm = played * factor
                        if not low - 0.5 <= bpm <= high + 0.5:
                            errors.append(f"pattern {p_idx} row {row} channel {ch}: tempo {effect.upper()} "
                                          f"would play at {bpm:.1f} BPM (tempo commands play {low}-{high})")
                            continue
                        edits.append((pat, ch, row, name, f"0F{self._tempo_value(bpm, 3):02X}"))
        header = self.default_tempo * factor
        tempos = [self.tempo_to_bpm(value) for value in range(1, 241)]
        if not min(tempos) * 0.99 <= header <= max(tempos) * 1.01:
            errors.append(f"the starting tempo would be {header:.1f} BPM (this tempo mode plays "
                          f"{min(tempos):.1f}-{max(tempos):.1f})")
        if errors:
            rest = f"; and {len(errors) - 5} more" if len(errors) > 5 else ""
            raise ValueError(f"Cannot scale the tempo by {factor:g}: " + "; ".join(errors[:5]) + rest + ".")
        numbers = {id(pat): p_idx for p_idx, pat in enumerate(self.patterns)}
        edited = {id(pat): pat for pat, _, _, _, _ in edits}
        timing = {key: self._played_rows(pat) for key, pat in edited.items()}
        held = []
        for pat in edited.values():
            pat._build_grid_for_edit()
        tracks = {(id(pat), ch): pat for pat, ch, _, _, _ in edits}
        cells_before = {key: self._track_state(pat, key[1]) for key, pat in tracks.items()}
        for pat, ch, row, name, effect in edits:
            held.append((pat.data[ch][row], name, getattr(pat.data[ch][row], name)))
            setattr(pat.data[ch][row], name, effect)
        # A tempo scaled past 255 BPM takes the next row of its track for its low byte (see _TEMPO_RULE): every
        # command of the track must keep playing (a low byte the tempo no longer needs gives the row its
        # command back), and every timing command of the block, tempos too.
        for (pat_id, ch), pat in tracks.items():
            state = self._track_state(pat, ch)
            for at, was in sorted(cells_before[(pat_id, ch)].items()):
                lost = {command for command in was if command[0] != _K_XPARAM} - state.get(at, set())
                if lost and (_K_XPARAM, None) in state.get(at, set()):
                    effects = ', '.join(effect.upper() for name in self._EFFECT_COLUMNS
                                        if (effect := getattr(pat.data[ch][at], name))) or 'nothing'
                    errors.append(f"pattern {numbers[pat_id]} channel {ch}: the tempo on row {at - 1} would take "
                                  f"the place of row {at}'s {effects}")
        for pat, ch, row, name, effect in edits:
            # The scaled tempo plays as written (not at 255 BPM for want of its low byte).
            alone = MEDNote(effect=effect)
            wanted = [param for letter, param in self._cell_timing(alone, ch) if letter == 'T']
            playing = [param for track, letter, param in self._played_rows(pat)[row] if track == ch and letter == 'T']
            if wanted and wanted[0] not in playing:
                errors.append(f"pattern {numbers[id(pat)]} row {row} channel {ch}: tempo {effect} would play at "
                              f"{', '.join(map(str, playing)) or 'no tempo'} BPM, not {wanted[0]}")
        for key, pat in edited.items():
            for at, (old, new) in enumerate(zip(timing[key], self._played_rows(pat))):
                if _without_tempos(old) != _without_tempos(new):
                    now = ', '.join(_timing_words(command[1:]) for command in sorted(new)) or 'nothing'
                    errors.append(f"pattern {numbers[key]} row {at} would play {now} (it plays "
                                  f"{', '.join(_timing_words(command[1:]) for command in sorted(old))})")
        if errors:
            for cell, name, effect in reversed(held):
                setattr(cell, name, effect)
            rest = f"; and {len(errors) - 5} more" if len(errors) > 5 else ""
            raise ValueError(f"Cannot scale the tempo by {factor:g}: " + "; ".join(errors[:5]) + rest
                             + f". {_TEMPO_RULE}")
        self.med_tempo = self._tempo_value(header)
        self._on_mutation()
        after = self.get_song_duration()
        notes = []
        if kept:
            notes.append(f"{kept} tempo(s) on command pages past the third are kept as stored (not scaled)")
        if before and after and abs(before / after / factor - 1) > 0.01:
            notes.append(f"the song now lasts {after:.1f} s (it lasted {before:.1f} s): {before / after:.3g} times "
                         f"as fast, not {factor:g}; MED tempo values are steps")
        return notes

    def _command_tempo(self, pat: Pattern, column: dict, row: int, effect: str) -> int | None:
        """The tempo (whole BPM) a ``0F01``-``0FF0`` cell of a track (``column``: its cells by row)
        plays at, or None. A tempo past 255 BPM needs the next row of its track for its low byte: on a
        block's last row, or when that cell's command takes its place (see ``_keeps_tempo_byte``), it
        plays at 255 BPM."""
        effect = effect.upper()
        if len(effect) != 4 or effect[:2] != '0F' or not _is_hex(effect) or not 0 < int(effect[2:], 16) <= 0xF0:
            return None
        bpm = _command_bpm(int(effect[2:], 16), self.flags, self.flags2)
        if bpm > 255:
            after = column.get(row + 1)
            nxt = _effect_bytes(after.effect) if after is not None and len(after.effect) == 4 \
                and _is_hex(after.effect) else (0, 0)
            if row + 1 >= pat.n_rows or not _keeps_tempo_byte(*nxt, bool(self.flags & FLAG_VOLHEX)):
                bpm = 255
        return min(bpm, self.MAX_TEMPO)

    def get_bpm(self, note_or_effect) -> float | None:
        """The tempo a ``0F01``-``0FF0`` effect plays at in this song (whole BPM), or None."""
        effect = Song._effect_text(note_or_effect).strip().upper()
        if len(effect) == 4 and effect[:2] == '0F' and _is_hex(effect) and 0 < int(effect[2:], 16) <= 0xF0:
            return _command_bpm(int(effect[2:], 16), self.flags, self.flags2)
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed a ``0901``-``0920`` effect sets, or None."""
        effect = Song._effect_text(note_or_effect).strip().upper()
        if len(effect) == 4 and effect[:2] == '09' and _is_hex(effect) and 0 < int(effect[2:], 16) <= 0x20:
            return int(effect[2:], 16)
        return None

    def _global_effect_kind(self, effect) -> str:
        effect = self._effect_text(effect).strip().upper()
        if len(effect) != 4 or not _is_hex(effect):
            return ''
        if effect[:2] == '0F':
            param = int(effect[2:], 16)
            return '1D' if param == 0 else ('0F:tempo' if param <= 0xF0 else '')   # 0F00 breaks, as 1D00
        return effect[:2] if effect[:2] in self.GLOBAL_EFFECTS else ''

    # Cells -------------------------------------------------------------------------

    @property
    def _MAX_ORDERS(self) -> int:
        """Orders a play sequence holds: 256 in MMD0 and MMD1, 65535 in MMD2 and MMD3."""
        return _MAX_ORDERS if self.version < 2 else 0xFFFF

    @property
    def _EFFECT_COLUMNS(self) -> tuple[str, ...]:
        """The main column, and the command pages of MMD1 and later."""
        return ('effect',) if self.version == 0 else _ALL_COLUMNS

    @property
    def _NOTE_OCTAVES(self) -> tuple[int, int]:
        return (2, 7) if self.version == 3 else (4, 9)

    def _canonical_note(self, period: object) -> str:
        note = super()._canonical_note(period)
        values = _note_tables(self.version)[1]
        if note and note not in values:
            raise ValueError(f"Invalid MED note {period!r} (OctaMED notes are C-4 to B-9; MMD3: C-2 to B-7).")
        if note and values[note] > _MAX_NOTE[self.version]:
            raise ValueError(f"Invalid MMD0 note {period!r} (MMD0 notes are C-4 to D-9).")
        return note

    def _layout(self) -> tuple[int, int]:
        """How this version's blocks store cells: ``(bytes per cell, first note)``."""
        return (3 if self.version == 0 else 4), (_NOTE_BASE - 24 if self.version == 3 else _NOTE_BASE)

    # Play sequences and sections -------------------------------------------------------

    def _sequence_changed(self) -> None:
        seq = self._seq()
        if [order for order in seq.order_list_raw if order < _SEQ_SKIP] != list(seq.pattern_seq):
            seq.order_list_raw = list(seq.pattern_seq)     # (an edited one stores no skipped entries)

    def _sequence_orders(self, seq: MEDSequence) -> list[int]:
        """The entries to store for a play sequence: as stored while they give the blocks it plays (entries from
        ``0x8000`` on are skipped, and so are those naming blocks far past the song's, see ``_load_blocks``)."""
        limit = max(len(self.patterns), self.MAX_PATTERNS)
        if [order for order in seq.order_list_raw if order < min(_SEQ_SKIP, limit)] == list(seq.pattern_seq):
            return list(seq.order_list_raw)
        return list(seq.pattern_seq)

    def _sequence_fields(self, seq) -> dict:
        return {'name': seq.name, 'pattern_seq': list(seq.pattern_seq), 'order_list_raw': self._sequence_orders(seq),
                'commands': list(seq.commands)}

    def _new_sequence(self, name: str) -> MEDSequence:
        return MEDSequence(name=name)

    def remove_unused_patterns(self) -> dict[int, int]:
        """See :meth:`Song.remove_unused_patterns`: blocks no play sequence names are removed."""
        for seq in self.sequences:
            seq.order_list_raw = self._sequence_orders(seq)
        return super().remove_unused_patterns()

    def add_sequence(self, name: str = '', *, copy_of: int | None = None) -> int:
        """See :meth:`MPTMSong.add_sequence`: a new play sequence (MMD2 and MMD3; ``copy_of`` copies its
        orders and commands). It plays once a section names it (see ``sections``).

        :raises ValueError: An MMD0 or MMD1 song (they have one play sequence).
        """
        if self.version < 2:
            raise ValueError(f"MMD{self.version} songs have one play sequence; set version = 2 (MMD2) or 3 "
                             "for more.")
        idx = super().add_sequence(name, copy_of=copy_of)
        self.sequences[idx].commands = list(self.sequences[idx].commands)
        return idx

    def set_sequence_name(self, index: int, name: str) -> None:
        """Name a play sequence (MMD2 and MMD3; at most 32 Latin-1 characters).

        :raises ValueError: A name other than ``''`` in an MMD0 or MMD1 song (their play sequence has no name).
        """
        if self.version < 2 and name:
            raise ValueError(f"MMD{self.version} play sequences have no name; set version = 2 (MMD2) or 3 to "
                             "name them.")
        super().set_sequence_name(index, name)

    def _check_sequence_name(self, name: str) -> None:
        super()._check_sequence_name(name)
        if '\x00' in name:
            raise ValueError(f"Invalid play sequence name {name!r}: OctaMED names hold no NULs.")

    def remove_sequence(self, index: int) -> None:
        """Delete a play sequence (not the last one); later ones move down by one, and so do the sections
        naming them. Sections naming it are removed."""
        super().remove_sequence(index)
        self.sections = [section if section < index else section - 1 for section in self.sections
                         if section != index] if isinstance(self.sections, list) else self.sections

    def _canonical_effect(self, effect: str) -> str:
        """Return an effect as cells store it (``'0f7d'`` -> ``'0F7D'``; ``'0000'`` is no effect)."""
        if not isinstance(effect, str):
            raise TypeError(f"An effect must be a string such as {self._EFFECT_EXAMPLE!r} (got {effect!r}).")
        text = effect.strip().upper()
        if text == '':
            return ''
        if len(text) != 4 or any(c not in '0123456789ABCDEF' for c in text):
            raise ValueError(f"Invalid MED effect {effect!r}: expected four hex digits, a command byte and a "
                             f"parameter byte, e.g. {self._EFFECT_EXAMPLE!r}, or '' for none.")
        if self.version == 0 and text[0] != '0':
            raise ValueError(f"Invalid MMD0 effect {effect!r}: MMD0 cells store commands 00-0F.")
        return '' if text == '0000' else text

    # Channels and patterns -----------------------------------------------------------

    # No restart position is stored (the song restarts at its first order): like STP, MEDSong has no
    # restart-position calls, and view().restart_position is None.

    def _new_pattern(self, n_rows: int) -> Pattern:
        return Pattern._from_cells(n_rows, self.n_channels, MEDNote, {})   # the grid is built when first used

    def _check_tracks(self, n: int) -> None:
        top = _MAX_TRACKS[self.version]
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= top:
            raise ValueError(f"Invalid channel count {n!r} (MMD{self.version} blocks have 1-{top} tracks).")

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every block (MMD0: up to 16 in all; MMD1: 64)."""
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"Invalid channel count {count!r} (expected >=1).")
        self._check_tracks(self.n_channels + count)
        for values, empty in ((self._track_vols, 64), (self._track_pans, 0)):
            if self.version >= 2 and self.n_channels <= len(values) < self.n_channels + count:
                values.extend([empty] * (self.n_channels + count - len(values)))   # (MMD2/MMD3: one per track)
        for pat in self.patterns:
            self._map_tracks(pat, lambda tracks: tracks + [None] * count)
            if pat._stored_cells() is None:
                for _ in range(count):
                    pat.data.append([MEDNote() for _ in range(pat.n_rows)])
            if getattr(pat, '_med_tracks', None) == self.n_channels:
                pat._med_tracks += count          # the widest blocks store the new tracks (the song keeps them)
            pat.n_channels += count
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from every block (blocks storing it store one track fewer)."""
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise TypeError(f"Invalid channel index {channel!r} (expected an int).")
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for values, empty in ((self._track_vols, 64), (self._track_pans, 0)):
            if channel < len(values):                # the tracks after it move down, with their settings
                del values[channel]
                if self.version < 2 or len(values) + 1 != self.n_channels:
                    values.append(empty)             # (MMD2/MMD3 settings of one per channel stay so)
        for pat in self.patterns:
            self._map_tracks(pat, lambda tracks: tracks[:channel] + tracks[channel + 1:])
            pat.data.pop(channel)
            pat.n_channels -= 1
            tracks = getattr(pat, '_med_tracks', None)
            if tracks is not None and tracks > channel:
                pat._med_tracks = max(1, tracks - 1)    # (a block stores one track at least)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """See :meth:`Song.clear_channel_notes`. A cell's command that takes the low byte's place of a
        tempo past 255 BPM on the row above stays too (see ``_played_rows``): without it, that tempo
        would play whole."""
        self._check_channel(channel)
        volhex = bool(self.flags & FLAG_VOLHEX)
        for pat in self.patterns:
            column, kept = pat.data[channel], cast(list[Note], [])
            for row, note in enumerate(column):
                effect = self._preserved_effect(note.effect)
                if not effect and row and len(note.effect) == 4 and _is_hex(note.effect) and \
                        (self.get_bpm(column[row - 1].effect) or 0) > 255 and \
                        not _keeps_tempo_byte(*_effect_bytes(note.effect), volhex):
                    effect = note.effect
                kept.append(MEDNote(effect=effect, effect2=self._preserved_effect(note.effect2),
                                    effect3=self._preserved_effect(note.effect3),
                                    effect4=self._preserved_effect(note.effect4)))
            pat.data[channel] = kept
            self._settle_track(pat, channel, column, set())
        self._on_mutation()

    @staticmethod
    def _map_tracks(pat: Pattern, move: Callable[[list], list]) -> None:
        """Follow a block's channels as they move (``move`` takes and returns the list of the stored track each
        channel was loaded as, or None): its command data stays with its cells (see :meth:`_current_cmdext`)."""
        if MEDSong._follows_moves(pat):
            pat._med_chmap = move(list(getattr(pat, '_med_chmap', None) or range(pat.n_channels)))

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        def swap(tracks: list) -> list:
            tracks[ch1], tracks[ch2] = tracks[ch2], tracks[ch1]
            return tracks
        for pat in self.patterns:
            self._map_tracks(pat, swap)
        for values, empty in ((self._track_vols, 64), (self._track_pans, 0)):
            a = values[ch1] if ch1 < len(values) else empty
            b = values[ch2] if ch2 < len(values) else empty
            if ch1 < len(values):
                values[ch1] = b
            if ch2 < len(values):
                values[ch2] = a

    def _patterns_renumbered(self, mapping: dict[int, int]) -> None:
        super()._patterns_renumbered(mapping)
        self._unplayable = [mapping[idx] for idx in getattr(self, '_unplayable', ()) if idx in mapping]
        # A file has as many tracks as its widest block: with the widest blocks gone, the first block left
        # stores the song's channels.
        stored = [pat for pat in self.patterns if self._pattern_is_stored(pat)]
        if stored and max(self._stored_tracks(pat) for pat in stored) < self.n_channels:
            stored[0]._med_tracks = self.n_channels

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (MMD0: 1-16; later: 1-64)."""
        self._check_tracks(n)
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while self.n_channels > n:
            self.remove_channel(self.n_channels - 1)

    def _check_rows(self, n_rows: int) -> None:
        top = _MAX_ROWS[self.version]
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not 1 <= n_rows <= top:
            raise ValueError(f"Invalid row count {n_rows!r} (MMD{self.version} blocks have 1-{top} rows).")

    def add_pattern(self, n_rows: int | None = None) -> int:
        """Append a new empty block (MMD0: 1-256 rows; MMD1: 1-3200; default 64) and add it to the order list."""
        n_rows = self.ROWS if n_rows is None else n_rows
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        index = len(self.patterns) - 1
        self.pattern_seq.append(index)
        self._sequence_changed()
        self._on_mutation()
        return index

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize the block at this order-list position (MMD0: 1-256 rows; MMD1: 1-3200), cutting rows
        off or adding empty ones."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return
        for column in pat.data:
            del column[n_rows:]
            column.extend(MEDNote() for _ in range(n_rows - len(column)))
        rowmap = getattr(pat, '_med_rowmap', None)
        if rowmap is not None:
            pat._med_rowmap = rowmap[:n_rows] + [None] * (n_rows - len(rowmap))
        pat.n_rows = n_rows
        self._own_pattern(pat)                    # a resized placeholder is saved, with its rows
        self._on_mutation()

    def shift_pattern(self, sequence_idx: int, delta_rows: int):
        """See :meth:`Song.shift_pattern`: the cells' command data, and the command pages past the third,
        move with them."""
        pat = self._get_sequence_pattern(sequence_idx)
        super().shift_pattern(sequence_idx, delta_rows)
        if self._follows_moves(pat):
            rows = list(getattr(pat, '_med_rowmap', None) or range(pat.n_rows))
            pat._med_rowmap = [rows[row - delta_rows] if 0 <= row - delta_rows < len(rows) else None
                               for row in range(pat.n_rows)]

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        try:
            self._check_rows(pat.n_rows)
        except ValueError as exc:
            raise ValueError(f"Source pattern {src_pattern_idx}: {exc}") from None
        # A block of another version's song: its notes and effects must be ones this version stores.
        for ch, row, note in pat._cells_by_channel():
            try:
                if note.period:
                    self._canonical_note(note.period)
                for column in _ALL_COLUMNS:
                    if getattr(note, column, '') and self._canonical_effect(getattr(note, column)) \
                            and column not in self._EFFECT_COLUMNS:
                        raise ValueError("MMD0 blocks have no command pages (effect2-effect4).")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Source pattern {src_pattern_idx}, row {row}, channel {ch}: {exc}") from None
        self._own_pattern(pat)
        tracks = getattr(pat, '_med_tracks', None)
        if tracks is not None and tracks > self.n_channels:
            pat._med_tracks = self.n_channels       # its channels past this song's are empty (else refused)

    # A placeholder block stands for one the file lacks (see _PlaceholderPatterns): written into, resized
    # or copied, it is a block of the song's own from then on, saved and played even once cleared again.
    @staticmethod
    def _is_placeholder(pat: Pattern) -> bool:
        return getattr(pat, '_med_missing', False)

    def _own_pattern(self, pat: Pattern) -> None:
        pat._med_missing = False

    @staticmethod
    def _pattern_is_stored(pat: Pattern) -> bool:
        """Whether the file stores this block: loaded or created, or a placeholder written into."""
        if not getattr(pat, '_med_missing', False):
            return True
        return any(not note.is_empty() for _, _, note in pat._cells_by_channel())

    def _stored_tracks(self, pat: Pattern) -> int:
        """The tracks the file stores for a block: its own count, more if a cell past it is used."""
        count = getattr(pat, '_med_tracks', None)
        if count is None:
            return pat.n_channels
        stored = pat._stored_cells()
        for ch in range(pat.n_channels - 1, count - 1, -1):
            column: Iterable[Note] = stored.get(ch, {}).values() if stored is not None else pat.data[ch]
            if any(not cell.is_empty() for cell in column):
                return ch + 1
        return count

    def set_note(self, sequence_idx: int, channel: int, row: int, sample_idx: int, period: str,
                 effect: str | None = None, *, effect2: str | None = None, effect3: str | None = None,
                 effect4: str | None = None):
        """Write a note (see :meth:`Song.set_note`): ``C-4`` to ``B-9`` (MMD0: ``D-9``; MMD3: ``C-2`` to
        ``B-7``), an instrument 0-63 and four-digit effects, in the cell's main column and on its
        command pages (``effect2``-``effect4``, MMD1 and later). An effect not given stays; ``''``
        clears it unless it is a speed, tempo, jump, break, loop or row delay. Such a command that did
        not play (a command of another column kept it from playing) is cleared when the call would
        make it start playing. The effects given are written as they are: one below a tempo past 255 BPM
        can make that tempo play at 255 BPM (see ``_played_rows``; the effect helpers refuse such a
        write)."""
        given = {'effect': effect, 'effect2': effect2, 'effect3': effect3, 'effect4': effect4}
        values = {column: None if value is None else self._canonical_effect(value) for column, value in given.items()}
        if self.version == 0 and any(values[column] for column in _PAGE_COLUMNS):
            raise ValueError("MMD0 blocks have no command pages (effect2-effect4).")
        pat = self._get_sequence_pattern(sequence_idx)
        old = pat.data[channel][row] if 0 <= channel < pat.n_channels and 0 <= row < pat.n_rows else None
        before = list(pat.data[channel]) if old is not None else []
        super().set_note(sequence_idx, channel, row, sample_idx, period, effect)
        cell = pat.data[channel][row]
        for column in _PAGE_COLUMNS:
            value = values[column]
            held = getattr(old, column, '')
            setattr(cell, column, held if value is None else value or self._preserved_effect(held))
        # Effects given are written as given: a column cleared with '' stays clear (the base call keeps a timing
        # command '' does not clear).
        written = {(row, column) for column, value in values.items()
                   if value or (value == '' and not getattr(cell, column))}
        self._settle_track(pat, channel, before, written)
        self._on_mutation()

    # Samples -------------------------------------------------------------------------

    def _slot_is_free(self, sample) -> bool:
        return len(sample.waveform) == 0 and not getattr(sample, 'is_opaque', False)

    def _free_slot(self) -> int:
        for idx, smp in enumerate(self.samples, start=1):
            if self._slot_is_free(smp):
                return idx
        raise ValueError(f"No empty sample slots available (1-{self.SAMPLES} are full).")

    def load_sample(self, fname: FileSource, sample_idx: int | None = None) -> tuple[int, Sample]:
        """See :meth:`MODSong.load_sample` (resampled to 8287 Hz, the rate ``C-5`` plays). Slots holding
        a synthetic or hybrid instrument count as full."""
        return super().load_sample(fname, self._free_slot() if sample_idx is None else sample_idx)

    def _sample_from_wav(self, fname) -> MEDSample:
        smp = MEDSample()
        smp.waveform = super()._sample_from_wav(fname).waveform
        return smp

    def load_sample_from_raw(self, raw_samples: list[float], sample_idx: int | None = None,
                             input_sr: int | None = None) -> tuple[int, Sample]:
        """See :meth:`MODSong.load_sample_from_raw` (resampled to 8287 Hz, the rate ``C-5`` plays)."""
        idx, smp = super().load_sample_from_raw(raw_samples, self._free_slot() if sample_idx is None
                                                else sample_idx, input_sr)
        new = MEDSample()
        new.waveform = smp.waveform
        self.samples[idx - 1] = new
        return idx, new

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Set a sample's name: at most 40 Latin-1 characters, without NULs."""
        smp = self.get_sample(sample_idx)
        self._check_name(name)
        smp.name = name

    @staticmethod
    def _check_name(name: object, where: str = '') -> None:
        if not isinstance(name, str):
            raise TypeError(f"{where}Sample names are strings, not {type(name).__name__}.")
        if len(name) > 40 or '\x00' in name:
            raise ValueError(f"{where}Invalid sample name {name!r}: OctaMED names have at most 40 characters, "
                             "without NULs.")

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set a sample's volume (0-64)."""
        self._check_range("volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = volume

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        """Set a sample's finetune: 0-15, as in MOD (8-15 are -8 to -1)."""
        self._check_range("finetune", finetune, 0, 15)
        self.get_sample(sample_idx).finetune = finetune

    def iter_samples(self, *, include_empty: bool = True) -> Iterator[SampleView]:
        """See :meth:`Song.iter_samples`; an instrument kept as stored (``is_opaque``) is not empty."""
        for view in super().iter_samples(include_empty=True):
            if include_empty or view.length or self.samples[view.sample_idx - 1].is_opaque:
                yield view

    def view(self):
        """See :meth:`Song.view`; instruments kept as stored (``is_opaque``) count in ``n_samples``."""
        out = super().view()
        return dataclasses.replace(out, n_samples=sum(1 for smp in self.samples
                                                      if smp._frame_count() or smp.is_opaque))

    def _diff_fields(self) -> dict:
        fields = super()._diff_fields()
        # Instruments kept as stored differ by their stored bytes (the part the end of the file cut off as the
        # zeros a new file stores); synthetic and hybrid ones by their sound. A sound not read yet is read once
        # for all the slots sharing its stored bytes, and not kept (see MEDSample.synth).
        read: dict[tuple, Any] = {}

        def key(smp: MEDSample) -> tuple:
            raw = smp.__dict__['_med_opaque']
            return id(raw), getattr(smp, '_med_capped', False), getattr(smp, '_med_extent', 0)

        def sound(smp: MEDSample) -> MEDSynth | None:
            if smp._frame_count() or '_synth' in smp.__dict__ or smp.__dict__.get('_med_opaque') is None:
                return smp.synth
            at = ('synth',) + key(smp)
            if at not in read:
                read[at] = _medsynth.loaded_synth(smp)
            return read[at]

        def stored(smp: MEDSample) -> bytes:
            at = ('stored',) + key(smp)
            if at not in read:
                raw = smp.__dict__['_med_opaque']
                read[at] = raw if getattr(smp, '_med_capped', False) else raw.ljust(getattr(smp, '_med_extent', 0),
                                                                                   b'\x00')
            return read[at]

        synths = [sound(smp) for smp in self.samples]

        fields['opaque_instruments'] = [stored(smp) if smp.is_opaque and synth is None else None
                                        for smp, synth in zip(self.samples, synths)]
        fields['synths'] = [synth._diff_view() if isinstance(synth, MEDSynth) else synth for synth in synths]

        def tracks(values: list[int], default: int) -> list[int]:     # (the song's channels)
            return (list(values) + [default] * self.n_channels)[:self.n_channels]
        fields['track_volumes'] = tracks(self._track_vols, 64)
        fields['track_panning'] = tracks(self._track_pans, 0)
        return fields

    def set_sample_transpose(self, sample_idx: int, transpose: int) -> None:
        """Set the semitones a sample's notes are moved by (-128 to 127)."""
        self._check_range("transpose", transpose, -128, 127)
        self.get_sample(sample_idx).transpose = transpose

    def _get_effective_sample_rate(self, smp: Sample, period: str | None = "C-5") -> int:
        """The rate a note plays a sample at: Amiga periods (``C-5`` at 8287 Hz), with the song's and the
        sample's transpose and the sample's finetune (eighths of a semitone)."""
        if period is None:
            period = "C-5"
        try:
            note = self._canonical_note(period)
        except (ValueError, TypeError):
            note = ''
        if not note:
            raise _InvalidNote(f"Invalid note {period!r} for a MEDSong sample (expected a note of the format, "
                               "e.g. 'C-5').")
        index = Song.PERIOD_SEQ.index(note[:2]) + 12 * int(note[2]) + getattr(smp, 'transpose', 0) \
            + self.play_transpose
        finetune = smp.finetune - 16 if smp.finetune > 7 else smp.finetune
        return int(_PAL_CLOCK / 856 * 2 ** ((index - 60) / 12 + finetune / 96))

    def _check_replacement_sample(self, new, keep_tuning: bool) -> None:
        super()._check_replacement_sample(new, keep_tuning)
        if not isinstance(new, MEDSample) and not keep_tuning and bool(getattr(new, 'finetune', 0)):
            raise ValueError("Replace with an OctaMED sample, a WAV, or keep_tuning=True: other formats' "
                             "finetune values mean something else.")

    def copy_sample_from(self, src: Song, src_sample_idx: int, dst_sample_idx: int | None = None) -> int:
        """See :meth:`MODSong.copy_sample_from` (synthetic and hybrid instruments are copied with their sound)."""
        self._check_same_format(src, 'copy_sample_from')
        src._check_sample_idx(src_sample_idx, 'source ')
        idx = super().copy_sample_from(src, src_sample_idx, self._free_slot() if dst_sample_idx is None
                                       else dst_sample_idx)
        return idx

    def save_sample(self, sample_idx: int, fname: FileTarget, period: str | None = "C-5",
                    force_sample_rate: int | None = None, *, file_format: str | None = None) -> None:
        """See :meth:`MODSong.save_sample`: a stereo sample is saved as a two-channel WAV (8-bit or 16-bit, as
        the sample is). 8SVX files (``file_format``) hold 8-bit mono samples only."""
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")
        smp = self.samples[sample_idx - 1]
        right = smp.waveform_right
        if right is None or not len(right) or not len(smp.waveform):
            return super().save_sample(sample_idx, fname, period, force_sample_rate, file_format=file_format)
        _samplefile.resolve(fname, file_format, ('wav',), 'save_sample (a stereo MED sample)')
        left = smp.waveform
        if len(right) != len(left) or getattr(right, 'typecode', 'b') != getattr(left, 'typecode', 'b'):
            raise ValueError(f"Sample {sample_idx}: the right channel must have the left one's length and width.")
        rate = self._get_effective_sample_rate(smp, period)
        width = 2 if getattr(left, 'typecode', 'b') == 'h' else 1
        channels = [_wav.WavAudio(list(data), width, 1, rate) for data in (left, right)]
        if force_sample_rate is not None:
            channels = [_wav.resample(audio, force_sample_rate) for audio in channels]
        frames = zip(channels[0].samples, channels[1].samples)
        _wav.write_wav(fname, _wav.WavAudio([value for frame in frames for value in frame], width, 2,
                                            channels[0].rate))

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False, right: bool = False):
        """Return a sample's data (8- or 16-bit); ``right=True``: a stereo sample's right channel.

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized, right)

    def _pcm_set(self, target) -> None:
        if target._frame_count():
            target._data_given()

    _sample_replaced = _pcm_set

    def _sample_frame_limit(self, is_16bit: bool) -> int | None:
        return self.MAX_SAMPLE_BYTES

    # Timing --------------------------------------------------------------------------

    def _played_rows(self, pat: Pattern) -> list[list[tuple[int, str, Any]]]:
        """The timing commands of each row of a block, as the ``'it'`` family reads them.

        ``09xx`` (1-32) sets the speed; ``0F01``-``0FF0`` the tempo, rounded to the whole BPM. A tempo
        past 255 BPM needs the next row of its track for its low byte: on a block's last row, or when
        that cell's command takes its place (see ``_keeps_tempo_byte``), it plays at 255 BPM. ``0F00``
        breaks to row 0 of the next block, ``1Dxx`` to row ``xx``; ``0Bxx`` jumps; ``16xx`` loops (``x``
        from 0 to 15); the rightmost ``1Exx`` repeats the row ``xx`` times (at most 15).
        """
        n_rows, n_ch = pat.n_rows, self._stored_tracks(pat)
        columns: dict[int, dict[int, Note]] = {}
        stored = pat._stored_cells()
        if stored is not None:
            columns = {ch: dict(rows) for ch, rows in stored.items() if ch < n_ch}
        else:
            for ch in range(min(n_ch, len(pat.data))):
                columns[ch] = {row: note for row, note in enumerate(pat.data[ch])
                               if note.effect or getattr(note, 'effect2', '') or getattr(note, 'effect3', '')
                               or getattr(note, 'effect4', '')}
        more = self._more_pages(pat, n_ch)
        if more or any(getattr(note, 'effect2', '') or getattr(note, 'effect3', '') or getattr(note, 'effect4', '')
                       for column in columns.values() for note in column.values()):
            return self._played_paged_rows(pat, columns, more, n_ch)
        out: list[list[tuple[int, str, Any]]] = [[] for _ in range(n_rows)]
        delays: dict[int, int] = {}
        for ch in sorted(columns):
            column = columns[ch]
            for row, note in column.items():
                effect = note.effect
                if row >= n_rows or len(effect) != 4:
                    continue
                command, param = int(effect[:2], 16), int(effect[2:], 16)
                if command == 0x09 and 0 < param <= 0x20:
                    out[row].append((ch, 'A', param))
                elif command == 0x0F and param == 0:
                    out[row].append((ch, 'C', 0))
                elif command == 0x0F and param <= 0xF0:
                    out[row].append((ch, 'T', self._command_tempo(pat, column, row, effect)))
                elif command == 0x0B:
                    out[row].append((ch, 'B', param))
                elif command == 0x1D:
                    out[row].append((ch, 'C', param))
                elif command == 0x16:
                    out[row].append((ch, 'S', 0xB0 | min(param, 15)))
                elif command == 0x1E:
                    delays[row] = 0xE0 | min(param, 15)      # the rightmost one counts
        for row, param in delays.items():
            out[row].append((n_ch, 'S', param))
        for commands in out:
            commands.sort(key=lambda command: command[0])
        return out

    def _more_pages(self, pat: Pattern, n_ch: int) -> list[tuple[int, bytes]]:
        """The command pages past the first three a block stores, while it keeps its size: ``(index of the page's
        command data, its cells)`` for each page that holds a command, its cells in the block's channels and
        rows as they are now (see :meth:`_moved`)."""
        pages = getattr(pat, '_med_pages', None)
        raw = getattr(pat, '_med_raw', None)
        if not pages or len(pages) <= len(_PAGE_COLUMNS) or raw is None or (pat.n_rows, n_ch) != raw[:2]:
            return []
        return [(1 + k, self._moved(pat, page, 2)) for k, page in enumerate(pages) if k >= len(_PAGE_COLUMNS)
                and page is not None and any(page)]

    @staticmethod
    def _follows_moves(pat: Pattern) -> bool:
        """Whether a block keeps data of its cells nodmod does not model (command data, the command pages past
        the third), which follows them as channels and rows move (see :meth:`_moved`)."""
        return getattr(pat, '_med_cmdext', None) is not None or len(getattr(pat, '_med_pages', None) or ()) > \
            len(_PAGE_COLUMNS)

    @staticmethod
    def _moved(pat: Pattern, data: bytes, width: int) -> bytes:
        """Data a block stores per cell (``width`` bytes each, row by row) in its channels and rows as they are
        now, as they moved since loaded (``swap_channels``, ``shift_pattern``, ...); a cell that moved in from
        none loaded gets zeros."""
        chmap = getattr(pat, '_med_chmap', None)
        rowmap = getattr(pat, '_med_rowmap', None)
        raw = getattr(pat, '_med_raw', None)
        if (chmap is None and rowmap is None) or raw is None:
            return data
        old_rows, tracks = raw[:2]
        out = bytearray(len(data))
        for row in range(min(pat.n_rows, len(data) // (width * tracks))):
            origin = rowmap[row] if rowmap is not None and row < len(rowmap) else (row if rowmap is None else None)
            if origin is None or origin >= old_rows:
                continue
            for ch in range(tracks):
                source = chmap[ch] if chmap is not None and ch < len(chmap) else (ch if chmap is None else None)
                if source is None or source >= tracks:
                    continue
                at, was = (row * tracks + ch) * width, (origin * tracks + source) * width
                out[at:at + width] = data[was:was + width]
        return bytes(out)

    def _played_paged_rows(self, pat: Pattern, columns: dict[int, dict[int, Note]], more: list[tuple[int, bytes]],
                           n_ch: int) -> list[list[tuple[int, str, Any]]]:
        """``_played_rows`` for a block with command pages (see ``_paged_track``)."""
        out: list[list[tuple[int, str, Any]]] = [[] for _ in range(pat.n_rows)]
        delays: dict[int, int] = {}
        extra = self._extra_now(pat, n_ch)
        for ch in range(n_ch):
            for row, commands in self._paged_timing(pat, columns.get(ch, {}), ch, n_ch, more, extra).items():
                for letter, param in commands:
                    if letter == 'S' and param >> 4 == 0xE:
                        delays[row] = param              # the rightmost one counts
                    else:
                        out[row].append((ch, letter, param))
        for row, param in delays.items():
            out[row].append((n_ch, 'S', param))
        return out

    def _paged_timing(self, pat: Pattern, column: dict[int, Note], ch: int, n_ch: int, more: list[tuple[int, bytes]],
                      extra: list[bytes | None] | None) -> dict[int, list[tuple[str, int]]]:
        """The timing commands ``(letter, parameter)`` each row of a track of a block with command pages
        plays (``column``: its cells by row; ``more``: the block's pages past the third; ``extra``: its
        command data, see :meth:`_extra_now`)."""
        played = self._track_played(pat, column, ch, n_ch, more, extra)
        out: dict[int, list[tuple[str, int]]] = {}
        for row, (kind, param) in played.items():
            if kind in (_K_TEMPO, _K_BREAK, _K_JUMP):
                below = played.get(row + 1)
                if below is not None and below[0] == _K_XPARAM:
                    param = param << 8 | below[1]    # the low byte the row below holds
            if kind == _K_SPEED:
                out.setdefault(row, []).append(('A', param))
            elif kind == _K_TEMPO:
                if param:
                    out.setdefault(row, []).append(('T', min(param, self.MAX_TEMPO)))
            elif kind == _K_BREAK:
                out.setdefault(row, []).append(('C', param))
            elif kind == _K_JUMP:
                out.setdefault(row, []).append(('B', param))
            elif kind == _K_EXTENDED and param >> 4 == 0x6:
                out.setdefault(row, []).append(('S', 0xB0 | param & 0x0F))
            elif kind == _K_EXTENDED and param >> 4 == 0xE:
                out.setdefault(row, []).append(('S', param))
        return out

    def _jump_place(self, pat: Pattern) -> tuple[int, int] | None:
        """``(row, channel)`` where a play sequence's jump command goes in the block played before it, or None.

        The jump goes on the block's last row, into the first channel whose command slot is free (channels
        past the block's tracks, up to the song's width and at least 4, are), else into the first one
        holding a panning command (which then plays from the volume column); on a row with neither, on the
        row before. A row that already has a jump keeps its own, and the command is not written.
        """
        n_ch = self._stored_tracks(pat)
        more = self._more_pages(pat, n_ch)
        columns = self._block_columns(pat, n_ch)
        extra = self._extra_now(pat, n_ch)
        tracks = [self._track_played(pat, columns[ch], ch, n_ch, more, extra) for ch in range(n_ch)]
        width = max(4, self.n_channels, n_ch)
        for row in range(pat.n_rows - 1, -1, -1):
            kinds = [track.get(row, (_K_NONE, 0))[0] for track in tracks]
            if _K_JUMP in kinds:
                return None
            free = [ch for ch, kind in enumerate(kinds) if kind == _K_NONE] + list(range(n_ch, width))
            free += [ch for ch, kind in enumerate(kinds) if kind == _K_PANNING]   # (moves to the volume column)
            if free:
                return row, free[0]
        return None

    def _extra_now(self, pat: Pattern, n_ch: int) -> list[bytes | None] | None:
        """A block's command data as it plays: the block's array first, then the array of each command page
        (None: none, as zeros), or None for a block without command data (see :meth:`_current_cmdext`)."""
        if getattr(pat, '_med_cmdext', None) is None:
            return None
        return self._current_cmdext(pat, n_ch)

    def _same_pages(self, pat: Pattern, tracks: int) -> bool:
        """Whether a block keeps its command pages and command data as loaded (its rows and tracks as loaded;
        MMD1 to MMD3 store the same bytes)."""
        stored = getattr(pat, '_med_raw', None)
        return stored is not None and stored[0] == pat.n_rows and stored[1] == tracks \
            and getattr(pat, '_med_width', (0,))[0] == self._layout()[0]

    def _track_played(self, pat: Pattern, column: dict[int, Note], ch: int, n_ch: int, more: list[tuple[int, bytes]],
                      extra: list[bytes | None] | None) -> dict[int, tuple[int, int]]:
        """What each row of a track holds in its command slot, ``row -> (kind, parameter byte)`` (see
        ``_paged_track``), from its cells (``column``, by row), the block's pages past the third (``more``)
        and its command data (``extra``)."""
        return {row: (cell[0], cell[1]) for row, cell in self._track_cells(pat, column, ch, n_ch, more, extra).items()}

    def _track_state(self, pat: Pattern, ch: int) -> dict[int, set[tuple[int, int | None]]]:
        """What each row of a track of a block plays, to compare before and after an edit: ``row -> {(kind,
        parameter)}``, from its command slot and its volume column (see ``_paged_cells``), without the values of
        tempos and their low bytes."""
        n_ch = self._stored_tracks(pat)
        if ch >= n_ch:
            return {}
        cells = self._track_cells(pat, dict(enumerate(pat.data[ch])), ch, n_ch, self._more_pages(pat, n_ch),
                                  self._extra_now(pat, n_ch))
        out: dict[int, set[tuple[int, int | None]]] = {}
        for row, (kind, param, volume) in cells.items():
            for kind, param in [(kind, param)] + ([volume] if volume else []):
                if kind != _K_NONE:
                    out.setdefault(row, set()).add((kind, None if kind in (_K_TEMPO, _K_XPARAM) else param))
        return out

    def _track_cells(self, pat: Pattern, column: dict[int, Note], ch: int, n_ch: int, more: list[tuple[int, bytes]],
                     extra: list[bytes | None] | None, rows: range | None = None) -> dict[int, list]:
        """:meth:`_track_played`, each row as ``[kind, parameter, volume column]`` (see ``_paged_cells``); ``rows``:
        only the cells of these rows (``column`` holding no others)."""
        n_rows = pat.n_rows
        pages: list[dict[int, tuple[int, int, int]]] = []
        for k, name in enumerate(('effect',) + _PAGE_COLUMNS):
            bytes_k = extra[k] if extra is not None and k < len(extra) else None
            page = {}
            for row, note in column.items():
                effect = getattr(note, name, '')
                if len(effect) == 4 and _is_hex(effect) and row < n_rows:
                    command, param = _effect_bytes(effect)
                    page[row] = (command, param, bytes_k[row * n_ch + ch] if bytes_k else 0)
            pages.append(page)
        for k, data in more:
            bytes_k = extra[k] if extra is not None and k < len(extra) else None
            page = {}
            for row in range(n_rows) if rows is None else rows:
                at = row * n_ch + ch
                if data[2 * at] or data[2 * at + 1]:
                    page[row] = (data[2 * at], data[2 * at + 1], bytes_k[at] if bytes_k else 0)
            pages.append(page)
        notes = {row for row, note in column.items() if note.period}
        return _paged_cells(pages, notes, n_rows, bool(self.flags & FLAG_VOLHEX), self.flags, self.flags2)

    def _cell_plays(self, note) -> set[tuple[int, int]]:
        """The commands ``(kind, parameter)`` a cell plays on its own, in its command slot and its volume
        column (see ``_paged_track``)."""
        pages = []
        for column in self._EFFECT_COLUMNS:
            effect = getattr(note, column)
            pages.append({0: (*_effect_bytes(effect), 0)} if len(effect) == 4 and _is_hex(effect) else {})
        cell = _paged_cells(pages, {0} if note.period else set(), 2, bool(self.flags & FLAG_VOLHEX), self.flags,
                            self.flags2).get(0)
        if cell is None:
            return set()
        return {(cell[0], cell[1])} | ({cell[2]} if cell[2] else set())

    @staticmethod
    def _has_pages(cells) -> bool:
        return any(note.effect2 or note.effect3 or note.effect4 for note in cells)

    def _settle_track(self, pat: Pattern, ch: int, before: list, kept: set[tuple[int, str]]) -> None:
        """After an edit of a track of a block with command pages (``before``: its cells before), drop the
        speed, tempo, jump, break, loop and row delay commands the edit would make start playing (a
        command of another column kept one from playing), except those in ``kept`` (``(row, column)``:
        written by the edit). A row that still plays other timing commands gets its cells back."""
        after = pat.data[ch]
        if not (self._has_pages(before) or self._has_pages(after)):
            return
        n_ch = self._stored_tracks(pat)
        more = self._more_pages(pat, n_ch)
        extra = self._extra_now(pat, n_ch)
        old = self._paged_timing(pat, dict(enumerate(before)), ch, n_ch, more, extra)

        def changed() -> list[int]:
            new = self._paged_timing(pat, dict(enumerate(after)), ch, n_ch, more, self._extra_now(pat, n_ch))
            return [row for row in range(len(after)) if sorted(old.get(row, [])) != sorted(new.get(row, []))]
        for row in changed():
            cell = after[row]
            if cell is before[row]:
                continue
            for column in self._EFFECT_COLUMNS:
                if (row, column) not in kept and self._global_effect_kind(getattr(cell, column)):
                    alone = MEDNote(effect=getattr(cell, column))
                    if not set(self._paged_timing(pat, {row: alone}, ch, n_ch, [], extra).get(row, [])) \
                            <= set(old.get(row, [])):
                        setattr(cell, column, '')
        rows = changed()
        written = {row for row, _ in kept}
        restored: set[int] = set()
        while rows:
            # A tempo past 255 BPM plays with the next row (see _paged_track): the rows next to it count.
            near = {near for row in rows for near in (row - 1, row, row + 1) if 0 <= near < len(after)}
            progress = False
            for row in sorted(near):
                if after[row] is before[row]:
                    continue
                if row not in restored:
                    # First the effects the edit did not write, then (but on a row written) the whole cell.
                    cell = copy.copy(after[row])
                    for column in self._EFFECT_COLUMNS:
                        if (row, column) not in kept:
                            setattr(cell, column, getattr(before[row], column))
                    after[row] = cell
                    restored.add(row)
                    progress = True
                elif row not in written:
                    after[row] = before[row]
                    progress = True
            if not progress:
                return
            rows = changed()

    # Where the effect helpers write: a tempo past 255 BPM takes the row below it (see _TEMPO_RULE)

    def _write_named_effect(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                            if_occupied: str = 'replace') -> int | None:
        """Write the named effect as the base method does, also checking the rows next to the cell: see
        :meth:`_track_conflict`."""
        token = _HELPER_ROW.set((self, sequence_idx, row))
        try:
            return super()._write_named_effect(sequence_idx, channel, row, name, value, if_occupied=if_occupied)
        finally:
            _HELPER_ROW.reset(token)

    def _helper_row(self, note, channel: int) -> tuple[int, int] | None:
        """``(sequence position, row)`` of ``note`` when it is the cell an effect helper writes into, else None."""
        writing = _HELPER_ROW.get()
        if writing is None or writing[0] is not self:
            return None
        _, sequence_idx, row = writing
        data = self._get_sequence_pattern(sequence_idx).data
        return (sequence_idx, row) if channel < len(data) and row < len(data[channel]) \
            and data[channel][row] is note else None

    def _column_conflict(self, note, channel: int, column: str, new: str) -> str | None:
        """See the base method; in the cell an effect helper writes into, the rows next to it count too (see
        :meth:`_track_conflict`)."""
        problem = super()._column_conflict(note, channel, column, new)
        where = self._helper_row(note, channel) if problem is None else None
        if where is not None:
            problem = self._track_conflict(where[0], channel, where[1], column, new)
        return problem

    def _column_plays(self, note, channel: int, column: str) -> bool:
        """See the base method; in the cell an effect helper writes into, also with the rows next to it."""
        plays = super()._column_plays(note, channel, column)
        where = self._helper_row(note, channel) if plays else None
        if where is not None:
            return self._track_conflict(where[0], channel, where[1], column, getattr(note, column)) is None
        return plays

    def _playing_place(self, sequence_idx: int, channel: int, row: int, column: str, new: str,
                       policy: str) -> tuple[int, str]:
        """See the base method. A cell whose other effect columns are free cannot clear one to make room: what
        keeps ``new`` from playing there is a row next to it (see :meth:`_track_conflict`)."""
        note = self.get_note_raw(sequence_idx, row, channel)
        kind = self._global_effect_kind(new)
        if not (kind and policy == 'free_channel') and not any(
                getattr(note, other) for other in self._EFFECT_COLUMNS if other != column):
            problem = self._column_conflict(note, channel, column, new)
            if problem is not None:
                hint = ""
                if kind:
                    try:
                        self._free_effect_channel(sequence_idx, channel, row, new)
                        hint = " Use a free channel (if_occupied='free_channel')."
                    except ValueError:
                        pass                     # (no channel of the row plays it)
                raise ValueError(f"Sequence position {sequence_idx}, channel {channel}, row {row}: {problem}.{hint}")
            return channel, column
        return super()._playing_place(sequence_idx, channel, row, column, new, policy)

    def _free_effect_channel(self, sequence_idx: int, channel: int, row: int, new: str) -> int:
        """The nearest channel (right first) whose effect columns are free on this row, for a global effect, where
        ``new`` plays and the rows next to it keep playing what they play (see :meth:`_track_conflict`)."""
        super()._free_effect_channel(sequence_idx, channel, row, new)   # checks new, and that a channel is free
        problems = []
        for other in list(range(channel + 1, self.n_channels)) + list(range(channel - 1, -1, -1)):
            note = self.get_note_raw(sequence_idx, row, other)
            if any(getattr(note, column) for column in self._EFFECT_COLUMNS):
                continue
            problem = self._track_conflict(sequence_idx, other, row, 'effect', new)
            if problem is None:
                return other
            problems.append(f"channel {other}: {problem}")
        raise ValueError(f"Sequence position {sequence_idx}, row {row} has no channel with a free effect column "
                         f"where {new} plays ({'; '.join(problems)}).")

    def _cell_timing(self, note, channel: int) -> collections.Counter:
        """See the base method: the cell alone on the first row of an empty block, in this song's tempo mode."""
        scratch = type(self)()
        scratch.version, scratch.flags, scratch.flags2 = self.version, self.flags, self.flags2
        pat = Pattern._from_cells(self.ROWS, channel + 1, MEDNote, {channel: {0: note}})
        return collections.Counter((letter, param) for _, letter, param in scratch._played_rows(pat)[0])

    def _fast_tempo_near(self, pat: Pattern, channel: int, row: int, new: str,
                         more: list[tuple[int, bytes]] | None = None) -> bool:
        """Whether ``new`` or a cell of the track on this row or the one above holds a tempo past 255 BPM (on any
        command page), so that a write there can change what the rows next to it play; or the block has command
        pages past the third (``more``: see :meth:`_more_pages`)."""
        if more is None:
            more = self._more_pages(pat, self._stored_tracks(pat))
        if (self.get_bpm(new) or 0) > 255 or more:
            return True
        column = pat.data[channel]
        return any((self.get_bpm(getattr(column[near], name)) or 0) > 255 for near in (row - 1, row)
                   if 0 <= near < len(column) for name in self._EFFECT_COLUMNS)

    def _volume_fits(self, pat: Pattern, channel: int, row: int, column: str, volume: str,
                     more: list[tuple[int, bytes]], extra: list[bytes | None] | None) -> bool:
        """Whether a volume written into a free column of a cell plays there, with the cell playing what it plays,
        and leaves every other row of its track playing what it plays (see ``_paged_cells``; ``more`` and
        ``extra``: the block's pages past the third and its command data, see :meth:`_track_cells`).

        A cell's commands change what its own row and the rows next to it play, and what a row plays depends on
        the cells two rows around it at most: the rows around the cell are enough to tell (so the rows playing
        the same, the timing commands do too)."""
        n_ch = self._stored_tracks(pat)
        if channel >= n_ch:
            return True
        cells = pat.data[channel]
        near = range(max(0, row - 3), min(pat.n_rows, row + 4))
        before = self._track_cells(pat, {at: cells[at] for at in near}, channel, n_ch, more, extra, near)
        cell = cells[row]
        setattr(cell, column, volume)
        try:
            after = self._track_cells(pat, {at: cells[at] for at in near}, channel, n_ch, more, extra, near)
        finally:
            setattr(cell, column, '')

        def plays(state: list | None) -> set:
            return set() if state is None else {(state[0], state[1])} | ({state[2]} if state[2] else set())
        here = plays(after.get(row))
        return _K_VOLUME in {kind for kind, _ in here} and plays(before.get(row)) <= here and all(
            plays(before.get(at)) == plays(after.get(at)) for at in (row - 1, row + 1))

    def _track_conflict(self, sequence_idx: int, channel: int, row: int, column: str, new: str) -> str | None:
        """Why ``new`` written into a cell's ``column`` would not play as it does alone, would stop a command of
        its row (other than one setting what ``new`` sets) or would change what another row plays; or None.

        A tempo past 255 BPM takes the next row of its track for its low byte (see ``_TEMPO_RULE``), and only the
        rightmost row repeat of a row plays.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        fast = self._fast_tempo_near(pat, channel, row, new)
        if not (fast or self._global_effect_kind(new)):
            return None
        # (no final period: the helpers' messages go on)
        rule = f" {_TEMPO_RULE[:-1]}" if fast else " Of a row's row repeats, the rightmost plays"
        cell = pat.data[channel][row]
        before = self._played_rows(pat)
        held = getattr(cell, column)
        setattr(cell, column, new)
        try:
            after = self._played_rows(pat)
        finally:
            setattr(cell, column, held)
        alone = copy.copy(cell)
        for other in self._EFFECT_COLUMNS:
            setattr(alone, other, new if other == column else '')
        plays = self._cell_timing(alone, channel)
        here = collections.Counter((letter, param) for _, letter, param in after[row])
        missing = plays - here
        if missing:
            return f"{new} would not play its {', '.join(map(_timing_words, sorted(missing)))}.{rule}"
        sets = {_timing_kind(command) for command in plays}
        was = collections.Counter((letter, param) for _, letter, param in before[row])
        stopped = [command for command in sorted((was - here).elements()) if _timing_kind(command) not in sets]
        if stopped:
            return f"{new} would stop the row's {', '.join(map(_timing_words, stopped))}.{rule}"
        for at in range(len(before)):
            if at != row and sorted(before[at]) != sorted(after[at]):
                old = ', '.join(_timing_words(command[1:]) for command in sorted(before[at])) or 'nothing'
                now = ', '.join(_timing_words(command[1:]) for command in sorted(after[at])) or 'nothing'
                return f"{new} would change what row {at} plays ({old}; it would play {now}).{rule}"
        return None

    def _timing_setup(self) -> TimingSetup:
        return self._timing()[0]

    def _simulate(self, max_steps: int = 250_000):
        """The rows played (see :meth:`_timing`): a row of a block played before a play sequence's jump is
        that block's; a jump that no block holds (from a first position) plays a row of its own, which is
        left out (the rows after it start later)."""
        setup, stand_ins = self._timing()
        rows = _playback_simulate(setup, max_steps)
        if not stand_ins:
            return rows
        return (played if played.pattern_idx not in stand_ins else played._replace(
            pattern_idx=cast(int, stand_ins[played.pattern_idx])) for played in rows
            if stand_ins.get(played.pattern_idx, played.pattern_idx) is not None)

    def get_song_duration(self) -> float:
        """See :meth:`Song.get_song_duration` (a row of a play sequence's jump that no block holds counts too)."""
        end = 0.0
        for played in _playback_simulate(self._timing_setup()):
            end = played.end
        return end

    def timestamp(self) -> list[list[tuple[float, int, int]]]:
        """See :meth:`Song.timestamp`. A row of a play sequence's jump that no block holds (left out of
        :meth:`~nodmod.Song.iter_playback_rows`) is a stretch of its own here, so that the last row ends with the song
        (:meth:`get_song_duration`, ``get_song_info()['duration_seconds']``)."""
        timestamps: list[list[tuple[float, int, int]]] = []
        last_order = None
        rows: Any = _playback_simulate(self._timing_setup())     # (tempos as Song.timestamp gives them)
        for played in rows:
            if played.jumped or played.order_idx != last_order or not timestamps:
                timestamps.append([])
                last_order = played.order_idx
            timestamps[-1].append((played.end, played.speed, played.tempo))
        return timestamps

    def _timing(self) -> tuple[TimingSetup, dict[int, int | None]]:
        """Describe the song for the playback simulation (see ``_played_rows`` for the commands).

        Loops are per channel; a loop does not start while another channel's loop runs; a jump
        or break is not taken on a row whose loop jumps back; jumping to another order ends the
        running loops; a loop jumping back from a repeated row continues one row after its start.
        Orders naming a block the file does not store are skipped; the song restarts at its first order.

        MMD2 and MMD3 songs play their sections: each section's play sequence in turn, as one order list
        with a skipped entry between two sections (``0Bxx`` jumps count its entries). A play sequence's
        stop command ends the song at its position; a jump command jumps from there, as a ``0Bxx`` on the
        last row of the block before it would (from a first position, a row of its own). That row keeps a
        jump of its own instead; with every command slot of the row taken, the jump goes on the row before
        (see :meth:`_jump_place`).

        Such a jump plays from a stand-in block: the second value maps its index to the block it stands in
        for (None: a jump's row of its own).
        """
        played: dict[int, list] = {}
        stand_ins: dict[int, int | None] = {}
        # id(stand-in block) -> (block, jump target, (row, channel) of the jump)
        jumps: dict[int, tuple[Pattern | None, int, tuple[int, int]]] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, Any]]:
            source, target, (at_row, channel) = jumps.get(id(pat), (pat, -1, (-1, 0)))
            if source is None:
                return [(0, 'B', target)]
            rows = played.get(id(source))
            if rows is None:
                rows = played[id(source)] = self._played_rows(source)
            if row == at_row:
                return sorted(rows[row] + [(channel, 'B', target)], key=lambda command: command[0])
            return rows[row]

        patterns: list[Pattern | None] = [pat if self._pattern_is_stored(pat) else None for pat in self.patterns]
        orders, positions = list(self.pattern_seq), None
        if self.version >= 2:
            orders, positions, seq_jumps = self._section_orders()
            # Of two jumps at one position the later one counts; they are written in the order of their positions.
            for at, target in sorted(dict(seq_jumps).items()):
                before = orders[at - 1] if at > 0 else ORDER_SKIP
                base = patterns[before] if 0 <= before < len(patterns) else None
                if base is not None and id(base) in jumps and jumps[id(base)][0] is None:
                    continue                     # a jump's own row before it: that jump plays
                source: Pattern | None
                place = (0, 0)
                if base is not None:
                    found = self._jump_place(base)
                    if found is None:
                        continue                 # the row has a jump of its own: that one plays
                    place = found
                    source = base
                    stand_in = Pattern._from_cells(base.n_rows, 1, MEDNote, {})
                    stand_ins[len(patterns)] = stand_ins.get(before, before)
                    orders[at - 1] = len(patterns)
                elif target == at + 1:
                    continue
                else:
                    source, stand_in = None, Pattern._from_cells(1, 1, MEDNote, {})
                    stand_ins[len(patterns)] = None
                    orders[at] = len(patterns)
                jumps[id(stand_in)] = (source, min(target, 255), place)
                patterns.append(stand_in)
        return TimingSetup(family='it', orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.default_speed,
                           tempo=self.default_tempo, restart=0,
                           reset_loops_on_jump=True, loop_skips_delayed_row=True, max_tempo=self.MAX_TEMPO,
                           loop_rules=(False, True, False, False), tempo_command=_set_tempo,
                           sequence_positions=positions), stand_ins

    def _section_orders(self) -> tuple[list[int], list[int | None], list[tuple[int, int]]]:
        """MMD2/MMD3: ``(orders, positions in pattern_seq, play sequence jumps (at, target))`` the sections
        play (see :meth:`_timing_setup`). The selected play sequence's first section gives the positions.
        The song plays at most 65535 entries (sections past them are not played)."""
        orders: list[int] = []
        positions: list[int | None] = []
        jumps: list[tuple[int, int]] = []
        selected = self.current_sequence
        for section in self.sections:
            if not 0 <= section < len(self.sequences):
                continue
            seq = self.sequences[section]
            if len(orders) >= _SECTIONS_MAX:
                break
            if orders:
                orders.append(ORDER_SKIP)
                positions.append(None)
            start = len(orders)
            entries = seq.pattern_seq[:_SECTIONS_MAX - start]
            orders.extend(entries)
            positions.extend(range(len(entries)) if section == selected else [None] * len(entries))
            selected = -1 if section == selected else selected
            for offset, command, extra in seq.commands:
                at = start + offset
                if at >= len(orders):
                    break
                if command == _CMD_STOP:
                    orders[at], positions[at] = ORDER_END, None
                elif command == _CMD_JUMP:
                    jumps.append((at, struct.unpack_from('>H', bytes(extra).ljust(2, b'\x00'))[0]))
                    orders[at], positions[at] = ORDER_SKIP, None
        return orders, positions, jumps

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load an OctaMED module (MMD0 to MMD3, or MMDC: an MMD0 module with packed blocks).

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded). An MMDC file's
        blocks are unpacked (see :attr:`was_packed`).

        :raises NotImplementedError: Not an OctaMED module, or one too damaged to read: blocks,
            command pages, play sequences and MMDInfo entries claiming more than 4 times the file's
            size (pointers that repeat; see the module docstring), and for an MMDC file also
            packed blocks cut short by the end of the file, or blocks that would unpack to more
            than 128 times the file's size.
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        self._load_data(self._read_module(fname))
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist = named[0]
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        packed = data[:4] == b'MMDC'          # an MMD0 module whose blocks are packed (see _mmdc)
        problem = med_header_problem(b'MMD0' + data[4:] if packed else data)
        if problem:
            raise NotImplementedError(f"Not an OctaMED module: {problem}.")
        version = 0 if packed else data[3] - 0x30
        song_at = struct.unpack_from('>I', data, 8)[0]
        n_blocks, n_orders = struct.unpack_from('>HH', data, song_at + 504)   # (MMD2, MMD3: sections)
        n_slots = data[song_at + 787]
        if n_slots > _SLOTS:
            raise NotImplementedError(f"Not a valid OctaMED module: {n_slots} instruments (at most {_SLOTS}).")
        if n_blocks > 0x7FFF or (version < 2 and n_orders > _MAX_ORDERS):
            raise NotImplementedError(f"Not a valid OctaMED module: {n_blocks} blocks and {n_orders} orders.")
        self._on_mutation()
        self._mmdc = packed
        self._claimed: list[int] | None = [0, 0, 0]   # (see _claim and _claim_entries)
        # The stored bytes the blocks, play sequences and command tables loaded so far read (see _claim_repeat).
        self._repeats: dict[str, _Padding] | None = {kind: _Padding(len(data)) for kind in ('block', 'pseq', 'pcmd')}
        try:
            self._load_parts(data, version, song_at, n_blocks, n_orders, n_slots)
        finally:
            self._claimed = self._repeats = None
        self._update_n_actual_samples()
        self._on_mutation()

    def _load_parts(self, data: bytes, version: int, song_at: int, n_blocks: int, n_orders: int,
                    n_slots: int) -> None:
        self.load_warnings = []
        self.artist = ''
        self.version = self._loaded_version = version
        self._pseq_raw, self._pcmd_raw, self._pseq_ptrs, self._loaded_play = {}, {}, [], ()
        self._image = bytes(data)
        self._regions = {}
        self._hdr_raw = bytes(data[:_HEADER_SIZE])
        self._region(('header',), 0, _HEADER_SIZE)
        self._song_raw = bytes(data[song_at:song_at + _SONG_SIZE])
        self._region(('song',), song_at, _SONG_SIZE)
        song = self._song_raw
        self.med_tempo = struct.unpack_from('>H', song, 764)[0]
        self.flags, self.flags2, self._speed = song[767], song[768], song[769]
        self.play_transpose = struct.unpack_from('>b', song, 766)[0]
        self._n_slots = n_slots
        self._order_count = n_orders
        self._vol7bit = False
        if version < 2:
            self._track_vols, self._track_pans = list(song[770:786]), []
            orders = list(song[508:508 + n_orders])
            self.__dict__['sequences'] = [MEDSequence('', orders, list(orders))]
            self.__dict__['_current_sequence'] = 0
            self.sections = [0]
        else:
            self._load_play_sequences(n_orders)
        self._load_exp(data)
        self._load_blocks(data, struct.unpack_from('>I', data, 16)[0], n_blocks)
        self._load_samples(data, struct.unpack_from('>I', data, 24)[0])
        extra = data[51] if struct.unpack_from('>I', data, 32)[0] else 0
        if extra or self._exp_pointer('nextmod'):
            kept = "Saving drops them (an MMDC file is saved anew, unpacked)" if self._mmdc else \
                "The others are kept while the file is saved in place"
            self.load_warnings.append(f"The file holds {max(extra, 1)} more song(s); nodmod loads the first. {kept}.")

    def _load_play_sequences(self, n_sections: int) -> None:
        """MMD2/MMD3: the play sequences, the sections and the tracks' volumes and panning."""
        song = self._song_raw
        table, sections_at, vols_at, n_tracks, n_seqs, pans_at = struct.unpack_from('>IIIHHI', song, 508)
        sequences = []
        self._claim_entries(table, n_seqs)
        self._pseq_ptrs = self._read_pointers(('pseqarr',), table, n_seqs)
        self._claim_empty(self._pseq_ptrs[:_entries_held(table, n_seqs, len(self._image))], _PSEQ_HEAD)
        for k, at in enumerate(self._pseq_ptrs):
            seq = MEDSequence()
            sequences.append(seq)
            if not self._pointer_ok(at, _PSEQ_HEAD):
                if at:
                    self.load_warnings.append(f"Play sequence {k} is not in the file (at {at}); it is empty.")
                continue
            length = struct.unpack_from('>H', self._image, at + 40)[0]
            raw = self._region(('pseq', k), at, _PSEQ_HEAD + 2 * length)
            self._pseq_raw[k] = raw
            seq.name = raw[:32].split(b'\x00', 1)[0].decode('latin-1')
            count = (len(raw) - _PSEQ_HEAD) // 2
            self._claim_repeat('pseq', at, len(raw), _LOAD_OBJECT)
            if count < length:
                self.load_warnings.append(f"Play sequence {k} is cut short by the end of the file.")
            seq.order_list_raw = list(struct.unpack_from(f'>{count}H', raw, _PSEQ_HEAD))
            seq.pattern_seq = [order for order in seq.order_list_raw if order < _SEQ_SKIP]
            commands_at = struct.unpack_from('>I', raw, 32)[0]
            if commands_at and self._pointer_ok(commands_at, 4):
                seq.commands = self._load_sequence_commands(k, commands_at)
        if not sequences:
            sequences.append(MEDSequence())
        self.__dict__['sequences'] = sequences
        self.__dict__['_current_sequence'] = 0
        raw = self._region(('sections',), sections_at, 2 * n_sections) if sections_at and n_sections else b''
        self.sections = list(struct.unpack(f'>{len(raw) // 2}H', raw[:len(raw) // 2 * 2]))
        if len(self.sections) < n_sections:
            self.load_warnings.append(f"The song's sections are cut short by the end of the file ({len(self.sections)} "
                                      f"of {n_sections}).")
        self._track_vols = list(self._region(('trackvols',), vols_at, n_tracks)) if vols_at and n_tracks else []
        self._track_pans = [b - 256 if b > 127 else b for b in self._region(('trackpans',), pans_at, n_tracks)] \
            if pans_at and n_tracks else []
        self._loaded_play = (list(self.sections), len(sequences), list(self._track_vols))

    def _load_sequence_commands(self, k: int, at: int) -> list[tuple[int, int, bytes]]:
        """A play sequence's command table, up to its end mark (position 0xFFFF)."""
        data, pos = self._image, at
        commands: list[tuple[int, int, bytes]] = []
        ended = False
        while pos + 4 <= len(data) and len(commands) < 0x10000:
            offset, command, size = struct.unpack_from('>HBB', data, pos)
            pos += 4
            if offset == 0xFFFF:
                ended = True
                break
            commands.append((offset, command, bytes(data[pos:pos + size])))
            pos += size
        raw = self._region(('pcmd', k), at, pos - at)
        self._claim_repeat('pcmd', at, len(raw), _LOAD_COMMAND * len(commands))
        # A table the end of the file (or the count) cuts short is stored anew whole, with its end mark.
        self._pcmd_raw[k] = (list(commands), raw if ended else _command_table(commands))
        return commands

    def _region(self, key: tuple, at: int, length: int) -> bytes:
        """Record where a structure lies (cut at the end of the file) and return its bytes."""
        data = self._image
        kept = max(0, min(length, len(data) - at))
        if key[0] in _CLAIMED:
            self._claim(kept, 0)
        self._regions[key] = (at, kept)
        return data[at:at + kept]

    def _padded(self, blob: bytes, size: int) -> bytes:
        """A structure the end of the file cut short, with zeros for what it lacks."""
        if len(blob) >= size:
            return blob
        self._claim(0, size - len(blob))
        return blob + bytes(size - len(blob))

    def _claim(self, stored: int, cut: int) -> None:
        """Count the bytes a structure being loaded takes (``stored``: read from the file; ``cut``: zeros for what
        the end of the file cuts off). A damaged or crafted file whose pointers repeat, or whose sizes run far
        past its end, cannot make loading take much more memory than its size: see ``_LOAD_FACTOR``."""
        claimed = getattr(self, '_claimed', None)
        if claimed is None:
            return
        claimed[0] += stored
        claimed[1] += cut
        size = len(self._image)
        if claimed[0] > _LOAD_FACTOR * size + _LOAD_STORED_SLACK or claimed[1] > _LOAD_FACTOR * size + _LOAD_CUT_SLACK:
            raise NotImplementedError(_load_too_large(size))

    def _claim_repeat(self, kind: str, at: int, length: int, memory: int) -> None:
        """Count ``memory`` bytes more if the ``length`` stored bytes at ``at`` of a structure being loaded (a
        ``'block'``, ``'pseq'`` or ``'pcmd'`` table) overlap those of one of its kind loaded before: see
        ``_LOAD_OBJECT``."""
        repeats = getattr(self, '_repeats', None)
        if repeats is not None and repeats[kind].claim(at, at + length, 0):
            self._claim(memory, 0)

    def _claim_entries(self, at: int, count: int) -> None:
        """Count the entries of a pointer array at ``at`` (blocks or play sequences) past the pointers the file
        holds: see ``_LOAD_CUT_ENTRIES``."""
        claimed = getattr(self, '_claimed', None)
        if claimed is None:
            return
        size = len(self._image)
        claimed[2] += count - _entries_held(at, count, size)
        if claimed[2] > _LOAD_CUT_ENTRIES:
            raise NotImplementedError(_load_too_large(size))

    def _claim_empty(self, pointers: Iterable[int], head: int) -> None:
        """Count the entries of a pointer array the file holds (blocks or play sequences) that load nothing
        from it: see ``_LOAD_CUT_ENTRIES``."""
        claimed = getattr(self, '_claimed', None)
        if claimed is None:
            return
        claimed[2] += _entries_empty(pointers, len(self._image), head)
        if claimed[2] > _LOAD_CUT_ENTRIES:
            raise NotImplementedError(_load_too_large(len(self._image)))

    def _exp_pointer(self, name: str) -> int:
        offset = next(at for at, field in _EXP_POINTERS.items() if field == name)
        return struct.unpack_from('>I', self._exp_raw.ljust(_EXP_SIZE, b'\x00'), offset)[0] if self._exp_raw else 0

    def _pointer_ok(self, at: int, size: int = 1) -> bool:
        return _HEADER_SIZE <= at and at + size <= len(self._image)

    def _load_exp(self, data: bytes) -> None:
        exp_at = struct.unpack_from('>I', data, 32)[0]
        self._exp_raw = self._region(('exp',), exp_at, _EXP_SIZE) if exp_at else b''
        self._songname = ''
        self._ext_size, self._ext_count, self._info_size, self._info_count = 0, 0, 0, 0
        self._ext_raw = self._info_raw = b''
        self._exp_extra = {}
        self._mmdinfo = []
        if not self._exp_raw:
            return
        exp = self._exp_raw.ljust(_EXP_SIZE, b'\x00')     # (one the end of the file cuts short: zeros)
        ext_at, ext_count, ext_size = struct.unpack_from('>IHH', exp, 4)
        if ext_at and ext_count and ext_size and self._pointer_ok(ext_at):
            self._ext_raw = self._region(('iext',), ext_at, ext_count * ext_size)
            self._ext_count, self._ext_size = ext_count, ext_size
        info_at, info_count, info_size = struct.unpack_from('>IHH', exp, 20)
        if info_at and info_count and info_size and self._pointer_ok(info_at):
            self._info_raw = self._region(('iinfo',), info_at, info_count * info_size)
            self._info_count, self._info_size = info_count, info_size
        anno_at, anno_len = struct.unpack_from('>II', exp, 12)
        if anno_at and anno_len and self._pointer_ok(anno_at):
            self._exp_extra['anno'] = self._region(('anno',), anno_at, anno_len)
        name_at, name_len = struct.unpack_from('>I', exp, 44)[0], struct.unpack_from('>I', exp, 48)[0]
        if name_at and name_len and self._pointer_ok(name_at):
            raw = self._region(('songname',), name_at, name_len)
            self._exp_extra['songname'] = raw
            self._songname = raw.split(b'\x00', 1)[0].decode('latin-1')
        for name, size in (('rgb', _RGB_SIZE), ('ninfo', _NOTATION_SIZE)):
            at = self._exp_pointer(name)
            if at and self._pointer_ok(at, size):
                self._exp_extra[name] = self._region((name,), at, size)
        at, seen = self._exp_pointer('mmdinfo'), set()
        while at and self._pointer_ok(at, 12) and at not in seen and len(self._mmdinfo) < 64:
            seen.add(at)
            length = struct.unpack_from('>I', data, at + 8)[0]
            self._mmdinfo.append(self._region(('mmdinfo', len(self._mmdinfo)), at, 12 + length))
            at = struct.unpack_from('>I', data, at)[0]

    def _load_blocks(self, data: bytes, array_at: int, n_blocks: int) -> None:
        version = self.version
        layout = self._layout()
        names = _note_tables(version)[0]
        width, head = (3, 2) if version == 0 else (4, 8)
        self._block_ptrs = self._read_pointers(('blockarr',), array_at, n_blocks)
        if self._mmdc:
            _mmdc.check_size(data, self._block_ptrs)
        self._claim_entries(array_at, n_blocks)
        self._claim_empty(self._block_ptrs[:_entries_held(array_at, n_blocks, len(data))], head)
        self._claim_grids(data, head)
        self._unplayable = []
        stored: dict[int, Pattern] = {}
        high_notes = 0
        for idx, at in enumerate(self._block_ptrs):
            if not at or at == _NO_BLOCK:
                continue
            if not self._pointer_ok(at, head):
                self.load_warnings.append(f"Block {idx} is not in the file (at {at}); orders naming it are skipped.")
                continue
            if version == 0:
                tracks, lines, info = data[at], data[at + 1], 0
            else:
                tracks, lines, info = struct.unpack_from('>HHI', data, at)
            rows = lines + 1
            if not 1 <= tracks <= _MAX_LOADED_TRACKS or rows > _MAX_LOADED_ROWS:
                kept = "saving drops it (an MMDC file is saved anew, unpacked)" if self._mmdc else \
                    "it is kept as stored while the file is saved in place"
                self.load_warnings.append(f"Block {idx} ({tracks} tracks, {rows} rows) cannot be played; {kept}.")
                self._unplayable.append(idx)
                self._claim_empty((0,), head)         # (loads as an empty block, as one the file lacks)
                continue
            size = tracks * rows * width
            if self._mmdc:
                body = self._unpack_block(data, idx, at, size)
            else:
                body = self._region(('block', idx), at, head + size)[head:]
            self._claim_repeat('block', *self._regions[('block', idx)], _LOAD_OBJECT + _LOAD_CELL * tracks * rows)
            cut = len(body) < size
            if cut:
                self.load_warnings.append(f"Block {idx} is cut short by the end of the file; its missing rows are "
                                          "empty.")
                body = self._padded(body, size)
            cells: dict[int, dict[int, MEDNote]] = {}
            for row in range(rows):
                base = row * tracks * width
                for ch in range(tracks):
                    at_cell = base + ch * width
                    if not any(body[at_cell:at_cell + width]):
                        continue
                    note, instrument, command, param = _decode_cell(body, at_cell, version)
                    if note > 72:
                        high_notes += 1
                    period, instrument, effect = _cell_model(note, instrument, command, param, names)
                    if period or instrument or effect:
                        cells.setdefault(ch, {})[row] = MEDNote(instrument, period, effect)
            block_info = self._load_block_info(idx, info, rows, tracks) if version >= 1 else {}
            for k, page in enumerate(block_info.get('pages', ())[:len(_PAGE_COLUMNS)]):
                if page is None:
                    continue
                column = _PAGE_COLUMNS[k]
                for cell in range(len(page) // 2):
                    if page[2 * cell] or page[2 * cell + 1]:
                        row, ch = divmod(cell, tracks)
                        held = cells.setdefault(ch, {}).get(row)
                        if held is None:
                            held = cells[ch][row] = MEDNote()
                        setattr(held, column, f"{page[2 * cell]:02X}{page[2 * cell + 1]:02X}")
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            pat = Pattern._from_cells(rows, tracks, MEDNote, cells)
            pat._med_raw = (rows, tracks, body)
            pat._med_width = layout
            pat._med_tracks = tracks
            pat._med_cut = cut
            if version >= 1:
                pat._med_info = block_info.get('info')
                for name in ('hlmask', 'name'):
                    if name in block_info:
                        setattr(pat, f'_med_{name}', block_info[name])
                pat._med_pages = block_info.get('pages', [])
                pat._med_page_ptrs = block_info.get('page_ptrs', [])
                pat._med_cmdext = block_info.get('cmdext')
                pat._med_cx_ptrs = block_info.get('cx_ptrs', [])
                pat._med_ptable_head = block_info.get('ptable_head', b'')
                if pat._med_cmdext is not None:
                    self._vol7bit = True
            stored[idx] = pat
        if high_notes:
            self.load_warnings.append(f"{high_notes} cell(s) hold notes past B-9 (MED notes 73-127): they load "
                                      "without a note, and are saved as stored while unchanged.")
        self._n_channels = max([pat.n_channels for pat in stored.values()] or [self.CHANNELS])
        orders = [order for seq in self.sequences for order in seq.pattern_seq]
        top = max([len(self._block_ptrs) - 1, *orders], default=0)
        if top >= max(len(self._block_ptrs), self.MAX_PATTERNS):
            # Orders naming blocks far past the file's: kept in the play sequences as stored, but not played.
            top = max(len(self._block_ptrs), self.MAX_PATTERNS) - 1
            for seq in self.sequences:
                seq.pattern_seq = [order for order in seq.pattern_seq if order <= top]
            self.load_warnings.append("Orders naming blocks past the file's are skipped.")
        self.patterns = []
        for idx in range(top + 1):
            pat = stored.get(idx) or self._new_pattern(self.ROWS)
            if idx not in stored:
                pat._med_missing = True
            pat.n_channels = self._n_channels    # (a grid not built yet gets empty channels when it is)
            self.patterns.append(pat)

    def _claim_grids(self, data: bytes, head: int) -> None:
        """Count the memory the patterns being loaded take, from the blocks' headers, before any is read: see
        ``_LOAD_GRID_SLACK``."""
        if getattr(self, '_claimed', None) is None:
            return
        blocks = []
        for at in self._block_ptrs:          # (the blocks _load_blocks loads)
            if not at or not self._pointer_ok(at, head):
                continue
            tracks, lines = (data[at], data[at + 1]) if self.version == 0 else struct.unpack_from('>HH', data, at)
            if 1 <= tracks <= _MAX_LOADED_TRACKS and lines < _MAX_LOADED_ROWS:
                blocks.append((tracks, lines + 1))
        n_patterns = _patterns_loaded(len(self._block_ptrs),
                                      (order for seq in self.sequences for order in seq.pattern_seq))
        if _grids_too_large(len(data), _grids_claim(blocks, n_patterns)):
            raise NotImplementedError(_grids_too_large_text(len(data)))

    def _unpack_block(self, data: bytes, idx: int, at: int, size: int) -> bytes:
        """MMDC: a block's cells, unpacked (see ``_mmdc.check_size`` for how much a file's blocks may unpack to).
        Its packed bytes count as claimed (see ``_claim``): each cell stored takes at least one, so blocks that
        repeat cannot make loading take much more memory than the file's size."""
        body, end = _mmdc.unpack_block(data, at + 2, size, idx)
        self._regions[('block', idx)] = (at, end - at)
        self._claim(end - at, 0)
        return body

    def _read_pointers(self, key: tuple, at: int, count: int) -> array.array:
        """``count`` pointers of an array at ``at`` (0 for those past the end of the file), 4 bytes each."""
        out = array.array(_UINT32)
        if not at or not count:
            out.frombytes(bytes(4 * count))
            return out
        out.frombytes(self._padded(self._region(key, at, 4 * count), 4 * count))
        if sys.byteorder == 'little':
            out.byteswap()
        return out

    def _load_block_info(self, idx: int, info: int, rows: int, tracks: int) -> dict[str, Any]:
        """A block's extra information (MMD1 and later): highlighted rows and name (kept as stored), and
        its command pages (``pages``: each page's cells, 2 bytes each, or None for one not in the file)
        and command data (``cmdext``: a byte per cell of the block and of each page, or None)."""
        out: dict[str, Any] = {}
        if not info:
            return out
        if not self._pointer_ok(info, _BLOCK_INFO_SIZE):
            self.load_warnings.append(f"Block {idx}'s information (at {info}) is not in the file; it is ignored.")
            return out
        raw = self._region(('binfo', idx), info, _BLOCK_INFO_SIZE)
        out['info'] = raw
        mask, name, name_len, table, ext_table = struct.unpack_from('>IIIII', raw.ljust(20, b'\x00'))
        if mask and self._pointer_ok(mask):
            out['hlmask'] = self._region(('hlmask', idx), mask, (rows + 31) // 32 * 4)
        if name and name_len and self._pointer_ok(name):
            out['name'] = self._region(('bname', idx), name, name_len)
        size = rows * tracks
        if table and self._pointer_ok(table, 4):
            count = min(struct.unpack_from('>H', self._image, table)[0], 256)
            head = self._region(('ptable', idx), table, 4 + 4 * count)
            out['ptable_head'] = head[:4]
            ptrs = list(struct.unpack(f'>{count}I', self._padded(head[4:], 4 * count)))
            out['page_ptrs'] = ptrs
            pages: list[bytes | None] = []
            for k, at in enumerate(ptrs):
                if at and self._pointer_ok(at):
                    pages.append(self._padded(self._region(('page', idx, k), at, 2 * size), 2 * size))
                else:
                    pages.append(None)
            out['pages'] = pages
            if count > len(_PAGE_COLUMNS) and any(page is not None and any(page) for page in pages[3:]):
                self.load_warnings.append(f"Block {idx} has {count} command pages; nodmod edits the first "
                                          f"{len(_PAGE_COLUMNS)} (effect2-effect4) and keeps the others as stored "
                                          "while the block keeps its size.")
        if ext_table and self._pointer_ok(ext_table, 4):
            count = 1 + len(out.get('page_ptrs', ()))
            ptrs = list(struct.unpack(f'>{count}I', self._padded(self._region(('cxtable', idx), ext_table, 4 * count),
                                                                 4 * count)))
            out['cx_ptrs'] = ptrs
            out['cmdext'] = [self._padded(self._region(('cx', idx, k), at, size), size)
                             if at and self._pointer_ok(at) else None for k, at in enumerate(ptrs)]
        return out

    def _load_samples(self, data: bytes, array_at: int) -> None:
        song = self._song_raw
        ptrs = self._read_pointers(('smplarr',), array_at, self._n_slots)
        self._sample_ptrs = ptrs
        padding = _Padding(len(data))
        shared: dict = {}                  # what the instruments read so far keep (see _load_instrument)
        self.samples = [MEDSample() for _ in range(self.SAMPLES)]
        for slot in range(self.SAMPLES):
            smp = self.samples[slot]
            entry = song[slot * _ENTRY_SIZE:(slot + 1) * _ENTRY_SIZE]
            ext = self._ext_raw[slot * self._ext_size:(slot + 1) * self._ext_size] if slot < self._ext_count else b''
            info = self._info_raw[slot * self._info_size:(slot + 1) * self._info_size] \
                if slot < self._info_count else b''
            smp._med_entry, smp._med_ext, smp._med_info = entry, ext, info
            if slot >= self._n_slots:      # not an instrument of the song: its stored bytes are kept
                ext = info = b''
            _, _, smp.midi_channel, smp.midi_preset, volume, smp.transpose = struct.unpack('>HHBBBb', entry)
            smp.volume = min(volume, 64)
            ext_full = ext.ljust(6, b'\x00')
            smp.hold, smp.decay = ext_full[0], ext_full[1]
            finetune = ext_full[3] - 256 if ext_full[3] > 127 else ext_full[3]
            smp.finetune = max(-8, min(7, finetune)) & 0x0F
            smp.default_pitch = ext_full[4]
            smp.name = info[:40].split(b'\x00', 1)[0].decode('latin-1')
            at = ptrs[slot] if slot < len(ptrs) else 0
            length = 0
            if at:
                length = self._load_instrument(smp, slot, at, padding, shared)
            loop = self._stored_loop(entry, ext, length or smp._loop_frames())
            smp.repeat_point, smp.repeat_len = loop
            smp._med_loop = loop
            smp._med_fields = self._sample_fields(smp)
            smp._med_slot, smp._med_image = slot, self._image

    def _load_instrument(self, smp: MEDSample, slot: int, at: int, padding: _Padding,
                         shared: dict | None = None) -> int:
        """Read one instrument into ``smp``; return its sample length (0 for one kept as stored). ``padding``:
        the zeros the load may still add for the parts of instruments the end of the file cuts off, and the
        budget of the slots whose stored bytes overlap those of another slot. ``shared``: what the instruments read
        so far keep: slots that name one instrument share its stored bytes (immutable), but each decodes its
        own waveform or sound when first read, and is stored whole once the file is stored anew: each slot whose
        stored bytes (its header, and its data or tables) overlap those of a slot read before, the same
        instrument or not, counts its bytes against ``padding`` (see ``_Padding.claim``), so that a small file
        whose slots all name one large instrument, or instruments that overlap, is refused."""
        data = self._image
        if not self._pointer_ok(at, _INSTR_HEADER_SIZE):
            self.load_warnings.append(f"Instrument {slot + 1} is not in the file (at {at}); it is empty.")
            return 0
        length, kind = struct.unpack_from('>Ih', data, at)
        smp.instrument_type = smp._med_kind = kind
        shared = {} if shared is None else shared
        if _is_pcm_type(kind):
            # 8-bit mono (a plain type), or 16-bit, stereo or delta-coded: the length is one channel's bytes;
            # a stereo sample stores its left channel, then its right one.
            width, channels = (2 if kind & TYPE_16BIT else 1), (2 if kind & TYPE_STEREO else 1)
            if at not in shared:
                shared[at] = (self._region(('instr', slot), at, _INSTR_HEADER_SIZE + length * channels),
                              self._regions[('instr', slot)])
            raw, self._regions[('instr', slot)] = shared[at]
            stored = length // width
            cut = len(raw) < _INSTR_HEADER_SIZE + length * channels
            # (each slot's zeros count against the padding, so a slot past it keeps what the file holds)
            frames = _planar_frames_to_load(stored, len(data) - at - _INSTR_HEADER_SIZE, width, channels, padding)
            if (at, frames) not in shared:
                size = frames * width          # (of each channel, read where the file stores it)
                shared[at, frames] = b''.join(_silent_tail(raw[_INSTR_HEADER_SIZE + ch * length:
                                                               _INSTR_HEADER_SIZE + ch * length + size],
                                                           size, width, bool(kind & TYPE_DELTA))
                                              for ch in range(channels))
            body = shared[at, frames]
            # (the slot keeps its stored bytes, for an in-place save, and its own waveform once read: a slot
            # whose waveform the end of the file cuts to nothing still keeps the stored bytes it names)
            padding.claim(at, at + _INSTR_HEADER_SIZE + length * channels, max(len(body), len(raw)))
            if frames < stored:
                self.load_warnings.append(_cut_sample_text(f"Instrument {slot + 1}", stored, frames))
            elif cut:
                self.load_warnings.append(f"Instrument {slot + 1} is cut short by the end of the file; the missing "
                                          "part is silent.")
            # Decoded when first read (see Sample.waveform): scans and saves do not read it.
            smp._pending = (_decode_pcm, (body,) if kind in _PLAIN_TYPES else
                            (body, kind & (TYPE_16BIT | TYPE_STEREO | TYPE_DELTA)), frames)
            smp._med_body = body
            smp._med_instr = raw
            if kind not in _PLAIN_TYPES:
                smp.is_16bit, smp.is_stereo = width == 2, channels == 2
            return frames
        # The part the end of the file cuts off is kept as zeros; but a damaged length cannot claim
        # gigabytes: past 256 KiB, only what the file holds is kept, and the instrument is kept only
        # while the file is saved in place (its stored length claims more). So is a synthetic or hybrid
        # instrument with a waveform past the end of the file: stored anew elsewhere, its offset would
        # name other bytes.
        full, outside = self._instrument_extent(at, length, kind)
        extent = _frames_to_load(full, len(data) - at, 1, padding)
        if at not in shared:                 # (the bytes the file holds: those of every slot naming it)
            shared[at] = (self._region(('instr', slot), at, extent), self._regions[('instr', slot)])
        smp._med_opaque, self._regions[('instr', slot)] = shared[at]
        padding.claim(at, at + extent, extent)
        smp._med_extent = extent
        smp._med_capped = extent < full or outside
        smp._med_instr = smp._med_opaque
        if kind in (TYPE_SYNTH, TYPE_HYBRID) and _medsynth.readable(smp):
            if len(smp._med_opaque) < smp._med_extent:
                self.load_warnings.append(f"Instrument {slot + 1} is cut short by the end of the file; the missing "
                                          "part is silent.")
            return 0                         # its sound: smp.synth, read when first asked for
        what = {TYPE_SYNTH: 'a synthetic instrument', TYPE_HYBRID: 'a hybrid instrument'}.get(
            kind, f"stored as type {kind:#x} ({'packed' if kind > 0 and kind & TYPE_PACKED else 'unknown'})")
        self.load_warnings.append(f"Instrument {slot + 1} is {what}: it is kept as stored (no waveform).")
        return 0

    def _instrument_extent(self, at: int, length: int, kind: int) -> tuple[int, bool]:
        data = self._image
        return _instrument_extent(lambda where, size: data[where:where + size], len(data), at, length, kind)

    def _stored_loop(self, entry: bytes, ext: bytes, length: int) -> tuple[int, int]:
        """``(repeat_point, repeat_len)`` a sample plays from its stored entry and extension (``(0, 0)``: none).

        Loops are in words in the song's sample entry, or in bytes in an
        instrument extension of 18 bytes or more; with 6 bytes or more, the
        extension's loop flag says whether the sample loops (else a loop of more
        than one word does).
        """
        start, words = struct.unpack_from('>HH', entry)
        looping = words > 1
        begin, size = 2 * start, 2 * words
        if len(ext) >= 6:
            looping = bool(ext[5] & _EXT_LOOP) and (words > 1 or len(ext) >= 18)
        if len(ext) >= 18:
            begin, size = struct.unpack_from('>II', ext, 10)
        if not looping or length <= 0:
            return 0, 0
        begin = min(begin, length)
        end = min(begin + size, length)
        return (begin, end - begin) if end - begin > 1 else (0, 0)

    @staticmethod
    def _sample_fields(smp: MEDSample) -> tuple:
        """What a sample's entry, extension and name store, as nodmod models them (compared on save)."""
        return (smp.volume, smp.transpose, smp.midi_channel, smp.midi_preset, smp.hold, smp.decay, smp.finetune,
                smp.default_pitch, smp.repeat_point, smp.repeat_len, smp.name)

    # Saving --------------------------------------------------------------------------

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as an OctaMED module (MMD0 to MMD3, as ``version`` says).

        Unchanged parts keep their stored bytes. While every structure keeps its
        size, the edits are written in place and the rest of the file is kept as
        it is; otherwise the file is stored anew, without the parts nodmod cannot
        place again (other songs of a multi-song file, MIDI dumps, ARexx and
        MIDI command settings, track names, effect groups, the command pages past
        the third of a resized block), with a warning for each.

        MMD0 and MMD1 files hold one play sequence, without a name or commands:
        a song with more play sequences, or with play sequence commands (which
        change how it plays), raises ``ValueError``; its play sequence's name,
        the tracks' panning and the volumes of tracks past 16 are dropped with a
        warning.

        :param fname: Complete file path, or a writable binary file object (see also :meth:`~nodmod.Song.to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        if verbose:
            print(f'Saving to {self._module_label(fname)}... ', end='', flush=True)
        if validate_samples:
            self.validate_samples()
        self._write_module(fname, self._build())
        if verbose:
            print('done.')

    def _check_save(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version not in (0, 1, 2, 3):
            raise ValueError(f"Invalid version {self.version!r} (0-3 for MMD0-MMD3).")
        self._check_sequences()
        self._check_range("tempo value", self.med_tempo, 0, 0xFFFF)     # (0 plays as the lowest tempo)
        self._check_range("speed", self._speed, 0, 255)                 # (0 plays as 1)
        self._check_range("flags", self.flags, 0, 255)
        self._check_range("flags2", self.flags2, 0, 255)
        self._check_range("play transpose", self.play_transpose, -128, 127)
        layout = self._layout()
        if self.n_channels > _MAX_TRACKS[self.version] and any(
                self._stored_tracks(pat) > max(_MAX_TRACKS[self.version], getattr(pat, '_med_tracks', 0)
                                               if getattr(pat, '_med_width', 0) == layout else 0)
                for pat in self.patterns if self._pattern_is_stored(pat)):    # (blocks loaded so keep theirs)
            raise ValueError(f"MMD{self.version} blocks have at most {_MAX_TRACKS[self.version]} tracks.")
        for idx, pat in enumerate(self.patterns):
            loaded = getattr(pat, '_med_raw', None)
            if loaded is not None and loaded[0] == pat.n_rows and getattr(pat, '_med_width', 0) == layout:
                continue                       # loaded so (up to 4096 rows): kept
            if pat.n_rows > _MAX_ROWS[self.version] and self._pattern_is_stored(pat):
                raise ValueError(f"Pattern {idx}: MMD{self.version} blocks have at most {_MAX_ROWS[self.version]} "
                                 f"rows ({pat.n_rows}).")
        if self.version == 0:
            for idx, pat in enumerate(self.patterns):
                if self._pattern_is_stored(pat) and self._has_pages(note for _, _, note in pat._cells_by_channel()):
                    raise ValueError(f"Pattern {idx}: MMD0 blocks have no command pages (effect2-effect4); clear "
                                     "them or save as MMD1 or later.")
        for idx, smp in enumerate(self.samples, start=1):
            where = f"Sample {idx}: "
            self._check_name(smp.name, where)
            for what, value, lo, hi in (("volume", smp.volume, 0, 64), ("transpose", smp.transpose, -128, 127),
                                        ("finetune", smp.finetune, 0, 15), ("hold", smp.hold, 0, 255),
                                        ("decay", smp.decay, 0, 255), ("default pitch", smp.default_pitch, 0, 255),
                                        ("MIDI channel", smp.midi_channel, 0, 255),
                                        ("MIDI preset", smp.midi_preset, 0, 255)):
                self._check_range(f"{where}{what}", value, lo, hi)
            self._check_loop_ints(smp.repeat_point, smp.repeat_len)
            if not (0 <= smp.repeat_point <= 0xFFFFFFFF and 0 <= smp.repeat_len <= 0xFFFFFFFF):
                raise ValueError(f"{where}invalid loop ({smp.repeat_point}, {smp.repeat_len}).")
            kind = smp.instrument_type
            if isinstance(kind, bool) or not isinstance(kind, int):
                raise TypeError(f"{where}instrument_type is an int, not {type(kind).__name__}.")
            self._check_range(f"{where}instrument type", kind, -0x8000, 0x7FFF)
            frames = smp._frame_count()
            right = smp.waveform_right if '_pending' not in smp.__dict__ else None
            if not frames and right is not None and len(right):
                raise ValueError(f"{where}a right channel without a left one (set waveform first).")
            if frames and kind >= 0 and (bool(smp.is_16bit) != bool(kind & TYPE_16BIT)
                                         or bool(smp.is_stereo) != bool(kind & TYPE_STEREO)):
                raise ValueError(f"{where}is_16bit ({smp.is_16bit!r}) and is_stereo ({smp.is_stereo!r}) must match "
                                 f"instrument type {kind:#x} (flag 0x10 16-bit, 0x20 stereo).")
            synth = smp.__dict__.get('_synth') if not frames else None
            if synth is not None:            # (a sound set or read; stored as checked here, see medsynth)
                if not isinstance(synth, MEDSynth):
                    raise TypeError(f"{where}synth is a MEDSynth or None, not {type(synth).__name__}.")
                synth._check(where)
            if not frames and kind in (TYPE_SYNTH, TYPE_HYBRID) and (smp.is_16bit or smp.is_stereo):
                raise ValueError(f"{where}a synthetic or hybrid instrument is 8-bit and mono (its sample too): "
                                 f"is_16bit ({smp.is_16bit!r}) and is_stereo ({smp.is_stereo!r}) must be False.")
            if smp.is_opaque and smp.__dict__.get('_synth') is None and kind != getattr(smp, '_med_kind', kind):
                # (a synthetic or hybrid sound read or set is checked against its type when stored: see medsynth)
                raise ValueError(f"{where}the type of an instrument kept as stored cannot change (it is "
                                 f"{smp._med_kind}); give it a waveform to make it a sample.")
            if getattr(smp, '_med_instr', None) is not None and self._data_unchanged(smp):
                continue                     # the data and type as loaded: saved as stored
            parts = _OCTAVE_PARTS.get(kind & 0x0F) if kind >= 0 else None
            if frames and (kind < 0 or kind & TYPE_PACKED or kind & 0x0F not in _PLAIN_TYPES
                           or (parts and frames % ((1 << parts) - 1))):
                raise ValueError(f"{where}instrument type {kind} does not hold a sample of {frames} frames (0 holds "
                                 "any; 1-6 multi-octave data that splits into its octaves; flags 0x10 16-bit, "
                                 "0x20 stereo).")
            if frames > self.MAX_SAMPLE_BYTES:
                raise ValueError(f"{where}{frames} bytes long (at most {self.MAX_SAMPLE_BYTES}).")
            if not frames or _loaded_body(smp) is not None:
                continue                     # (data as loaded, not decoded yet: nothing to check)
            channels = [smp.waveform] + ([smp.waveform_right] if smp.waveform_right is not None else [])
            for data in channels:
                code = getattr(data, 'typecode', 'b')
                if code not in ('b', 'h'):
                    raise ValueError(f"{where}OctaMED samples are 8-bit or 16-bit (array('b') or array('h')).")
                if not isinstance(data, array.array):
                    try:
                        array.array('b', data)
                    except (OverflowError, TypeError) as exc:
                        raise ValueError(f"{where}8-bit sample values are integers from -128 to 127 "
                                         f"({exc}).") from None
            if len(channels) > 1 and (len(channels[1]) != frames or getattr(channels[1], 'typecode', 'b')
                                      != getattr(channels[0], 'typecode', 'b')):
                raise ValueError(f"{where}the right channel must have the left one's length and width.")
            wide = getattr(smp.waveform, 'typecode', 'b') == 'h'
            stereo = len(channels) > 1 and frames > 0
            if bool(kind & TYPE_16BIT) != wide or bool(kind & TYPE_STEREO) != stereo:
                raise ValueError(f"{where}instrument type {kind:#x} does not match its data ({'16' if wide else '8'}-bit "
                                 f"{'stereo' if stereo else 'mono'}): flag 0x10 is 16-bit, 0x20 stereo.")

    def _check_sequences(self) -> None:
        """The play sequences and sections this version can store, and the tracks' volumes and panning."""
        version = self.version
        sequences = self.sequences
        if not isinstance(sequences, list) or not 1 <= len(sequences) <= self._MAX_SEQUENCES:
            raise ValueError(f"Invalid play sequences: a list of 1-{self._MAX_SEQUENCES} MEDSequence.")
        blocks = 255 if version < 2 else _SEQ_SKIP - 1          # the blocks an order can name
        for k, seq in enumerate(sequences):
            if not isinstance(seq, MEDSequence):
                raise TypeError(f"Play sequence {k} is a {type(seq).__name__}, not a MEDSequence.")
            for what, values, top in (('order_list_raw', seq.order_list_raw, 0xFFFF),
                                      ('pattern_seq', seq.pattern_seq, blocks)):
                if not _ints_within(values, 0, top):
                    if _is_sequence(values):
                        bad = next(((i, v) for i, v in enumerate(values) if not _is_int(v)), None)
                        if bad is not None and what == 'pattern_seq':           # (#314)
                            raise TypeError(f"Play sequence {k}: order {bad[0]} is {bad[1]!r}, which cannot be saved: "
                                            f"an order names a block by its index, an int.")
                        if bad is not None:                                     # (#321)
                            raise TypeError(f"Play sequence {k}: order_list_raw entry {bad[0]} is {bad[1]!r}, which "
                                            f"cannot be saved: a stored entry is an int from 0 to {top}.")
                    if what == 'pattern_seq' and _is_sequence(values) and all(   # ints, one out of range (#291)
                            _is_int(v) for v in values):
                        i, block = next((i, v) for i, v in enumerate(values) if not 0 <= v <= top)
                        raise ValueError(f"Play sequence {k}: order {i} names block {block}, which cannot be saved: "
                                         f"MMD{version} orders name blocks 0-{top}.")
                    raise ValueError(f"Play sequence {k}: {what} is a list of ints from 0 to {top}"
                                     f"{f' (MMD{version} orders name blocks 0-255)' if top == 255 else ''}.")
            if not _is_sequence(seq.commands):
                raise ValueError(f"Play sequence {k}: commands is a list of (position, command, extra bytes).")
            for entry in seq.commands:
                if not _is_sequence(entry) or len(entry) != 3 or not all(
                        isinstance(v, int) and not isinstance(v, bool) for v in entry[:2]) \
                        or not 0 <= entry[0] < 0xFFFF or not 0 <= entry[1] <= 255 \
                        or not isinstance(entry[2], (bytes, bytearray)) or len(entry[2]) > 255:
                    raise ValueError(f"Play sequence {k}: invalid command {entry!r} (position 0-65534, command "
                                     "0-255, up to 255 extra bytes).")
        for what, values, lo, hi in (('track volumes', self._track_vols, 0, 255),
                                     ('track panning', self._track_pans, -128, 127)):
            if not _ints_within(values, lo, hi):
                raise ValueError(f"Invalid {what} {values!r}: ints from {lo} to {hi}.")
        if not _ints_within(self.sections, 0, 0xFFFF):
            raise ValueError(f"Invalid sections {self.sections!r}: a list of play sequence indices (0-65535).")
        if version < 2:
            if len(self.sequences) != 1 or list(self.sections) != [0]:
                raise ValueError(f"MMD{version} files hold one play sequence (the song has {len(self.sequences)}, "
                                 f"sections {list(self.sections)!r}); save as MMD2 or MMD3 (version = 2).")
            seq = list(self.pattern_seq)
            if len(seq) > _MAX_ORDERS:
                raise ValueError(f"OctaMED order lists hold at most {_MAX_ORDERS} orders ({len(seq)} given).")
            if self.sequences[0].commands:
                raise ValueError(f"MMD{version} files store no play sequence commands (stop, jump), which change how "
                                 "the song plays; clear them (sequences[0].commands = []) or save as MMD2 or MMD3 "
                                 "(version = 2).")
            return
        if len(self.sections) > _SECTIONS_MAX:
            raise ValueError(f"Invalid sections: at most {_SECTIONS_MAX} play sequence indices "
                             f"({len(self.sections)} given).")
        for k, seq in enumerate(self.sequences):
            try:
                self._check_sequence_name(seq.name)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"Play sequence {k}: {exc}") from None
            _encode_latin1(seq.name, f"Play sequence {k}'s name")
            if len(self._sequence_orders(seq)) > 0xFFFF:
                raise ValueError(f"Play sequence {k}: OctaMED play sequences hold at most 65535 entries, naming "
                                 f"blocks 0-32767.")

    # A save plan: every structure to store, in the order a new file holds them, as
    # ``key -> (size, build(place, inplace), size in place)``. ``place`` maps keys to offsets;
    # ``inplace`` is True when the structures go where the loaded file has them (the size in
    # place differs only for a structure the end of the file cuts short, kept as it is).

    def _build(self) -> bytes:
        """The module's bytes: the loaded file with the changed structures written in place when they all
        keep their size, else a new file."""
        self._check_save()
        if self.version < 2:
            dropped = ["the play sequence's name"] if self.sequences[0].name else []
            if any(self._track_pans):
                dropped.append("the tracks' panning")
            if any(volume != 64 for volume in self._track_vols[16:]):
                dropped.append("the volumes of tracks past 16")
            if dropped:
                warnings.warn(f"MMD{self.version} files do not store {' or '.join(dropped)}: saving drops "
                              f"{'it' if len(dropped) == 1 else 'them'} (MMD2 and MMD3 files store "
                              f"{'it' if len(dropped) == 1 else 'them'}).", UserWarning, stacklevel=_user_stacklevel())
        if self.version == 0:
            self._warn_mmd0_drops()
        plan = self._plan()
        regions = self._regions
        kept = {key for key, entry in plan.items() if entry[2] != _NEW_FILE_ONLY or key in regions}
        if self._image and not self.was_packed and kept == set(regions) \
                and all(plan[key][2] == regions[key][1] for key in kept):
            out = bytearray(self._image)
            place = {key: at for key, (at, _) in regions.items()}
            blobs = {key: plan[key][1](place, True) for key in kept}
            for key, blob in blobs.items():
                at = place[key]
                if out[at:at + len(blob)] != blob:
                    out[at:at + len(blob)] = blob
            # Structures that overlap in the file must agree; else the file is stored anew.
            if all(out[place[key]:place[key] + len(blob)] == blob for key, blob in blobs.items()):
                return bytes(out)
        return self._rebuild(plan)

    def _warn_mmd0_drops(self) -> None:
        """MMD0 blocks have no block information: warn of what saving drops of a block loaded or made with one."""
        dropped: dict[str, list[str]] = {}
        for idx, pat in enumerate(self.patterns):
            if not self._pattern_is_stored(pat):
                continue
            pages = getattr(pat, '_med_pages', None) or ()
            if any(page is not None and any(page) for page in pages[len(_PAGE_COLUMNS):]):
                dropped.setdefault(f"the command pages past the first {len(_PAGE_COLUMNS)}", []).append(str(idx))
            if self._has_cmdext(pat):
                dropped.setdefault("the command data (with it, hexadecimal volumes of 0-127 become volumes of "
                                   "0-64)" if self.flags & FLAG_VOLHEX else "the command data", []).append(str(idx))
            if any(getattr(pat, '_med_name', None) or b'') or any(getattr(pat, '_med_hlmask', None) or b''):
                dropped.setdefault("the names and highlighted rows", []).append(str(idx))
        if dropped:
            what = '; '.join(f"{name} of block(s) {', '.join(blocks)}" for name, blocks in dropped.items())
            warnings.warn(f"MMD0 blocks store no block information: saving drops {what} (MMD1 to MMD3 files "
                          "store it).", UserWarning, stacklevel=_user_stacklevel())

    def _rebuild(self, plan: dict) -> bytes:
        """A new file: the structures one after the other, at even offsets."""
        dropped = [what for name, what in _EXP_DROPPED.items() if self._exp_pointer(name)]
        if self._image and self._hdr_raw[51] and self._exp_raw and "the file's other songs" not in dropped:
            dropped.insert(0, "the file's other songs")
        if any(len(getattr(pat, '_med_pages', ()) or ()) > len(_PAGE_COLUMNS) and getattr(pat, '_med_raw', None)
               and (pat.n_rows, self._stored_tracks(pat)) != pat._med_raw[:2]
               for pat in self.patterns if self._pattern_is_stored(pat)):
            dropped.append(f"the command pages past the first {len(_PAGE_COLUMNS)} of resized blocks")
        capped = [str(slot + 1) for slot in range(self.SAMPLES) if ('instr', slot) in plan
                  and getattr(self.samples[slot], '_med_capped', False) and plan[('instr', slot)][0] == 0]
        unplayable = [str(idx) for idx in getattr(self, '_unplayable', ())
                      if idx < len(self.patterns) and not self._pattern_is_stored(self.patterns[idx])]
        if unplayable:
            dropped.append(f"block(s) {', '.join(unplayable)} (too large to play)")
        if capped:
            dropped.append(f"instrument(s) {', '.join(capped)} (cut short by the end of the file, or naming data "
                           "past it)")
        if (self._ext_count and self._ext_size > _MAX_ENTRY_SIZE) or (
                self._info_count and self._info_size > _MAX_ENTRY_SIZE):
            dropped.append(f"the instrument extension bytes past {_MAX_ENTRY_SIZE} per instrument")
        if dropped:
            warnings.warn(f"Saving this OctaMED file anew drops {', '.join(dropped)} (nodmod keeps them only "
                          "while every structure keeps its size).", UserWarning, stacklevel=_user_stacklevel())
        place: dict[tuple, int] = {}
        pos = 0
        keys = list(plan)
        for n, (key, (length, _, _)) in enumerate(plan.items()):
            if length:                      # (an empty structure is not stored: pointers to it are 0)
                place[key] = pos
                # A block's command data arrays lie one after the other (see _plan_block); what follows them
                # starts at an even offset again.
                pos += length
                after = keys[n + 1] if n + 1 < len(keys) else ()
                if key[0] != 'cx' or after[:2] != ('cx', key[1]):
                    pos += pos & 1
        out = bytearray(pos)
        for key, (length, build, _) in plan.items():
            if not length:
                continue
            blob = build(place, False)
            assert len(blob) == length, key
            out[place[key]:place[key] + length] = blob
        struct.pack_into('>I', out, 4, len(out))
        return bytes(out)

    @staticmethod
    def _pointer(place: dict, inplace: bool, key: tuple, raw: int) -> int:
        """A pointer to a structure: where it is placed, else the stored value in place (0 in a new file)."""
        if key in place:
            return place[key]
        return raw if inplace else 0

    def _plan(self) -> dict[tuple, tuple[int, Callable[[dict, bool], bytes], int]]:
        plan: dict[tuple, tuple[int, Callable[[dict, bool], bytes], int]] = {}

        def add(key: tuple, size: int, build: Callable[[dict, bool], bytes], inplace_size: int | None = None) -> None:
            plan[key] = (size, build, size if inplace_size is None else inplace_size)

        def fixed(blob: bytes) -> Callable[[dict, bool], bytes]:
            return lambda place, inplace: blob

        version = self.version
        stored = [idx for idx, pat in enumerate(self.patterns) if self._pattern_is_stored(pat)]
        loaded_blocks = len(getattr(self, '_block_ptrs', ()))
        n_blocks = max(stored[-1] + 1 if stored else 0, min(loaded_blocks, len(self.patterns)))
        slots = self._slot_count()
        changes = [self._sample_changes(slot) for slot in range(self.SAMPLES)]
        ext_size, ext_count, info_size, info_count = self._extension_layout(slots)
        names = self._songname_bytes()
        anno = self._exp_extra.get('anno', b'')
        need_exp = bool(self._exp_raw or not self._image or ext_count or info_count or names or anno)

        def header(place: dict, inplace: bool) -> bytes:
            out = bytearray(self._hdr_raw or bytes(_HEADER_SIZE))
            out[:4] = f"MMD{version}".encode('ascii')
            for at, key in ((8, ('song',)), (16, ('blockarr',)), (24, ('smplarr',)), (32, ('exp',))):
                stored_at = struct.unpack_from('>I', out, at)[0]
                pointer = self._pointer(place, inplace, key, stored_at)
                if key == ('blockarr',) and not pointer and not inplace:
                    pointer = place[('song',)]     # no blocks: an empty array, which must still lie in the file
                struct.pack_into('>I', out, at, pointer)
            if not inplace:
                out[51] = 0                  # no other songs
            return bytes(out)
        add(('header',), _HEADER_SIZE, header)
        add(('song',), _SONG_SIZE, lambda place, inplace: self._song_bytes(changes, n_blocks, slots, ext_size,
                                                                           ext_count, place, inplace))
        if version >= 2:
            self._plan_play_sequences(add)
        if need_exp:
            layout = (ext_size, ext_count, info_size, info_count)
            # A new file stores entries of at most 64 bytes (a damaged size can claim 65535 per entry).
            new_layout = (min(ext_size, _MAX_ENTRY_SIZE), ext_count, min(info_size, _MAX_ENTRY_SIZE), info_count)
            kept = len(self._exp_raw) if self._exp_raw else _EXP_SIZE
            if kept < _EXP_SIZE:
                # The end of the file cuts the expansion structure short: kept so while what it lacks is zeros.
                blob = self._exp_bytes({key: at for key, (at, _) in self._regions.items()}, True, layout, names, anno)
                kept = _EXP_SIZE if any(blob[kept:]) else kept
            add(('exp',), _EXP_SIZE, lambda place, inplace: self._exp_bytes(
                place, inplace, layout if inplace else new_layout, names, anno)[:kept if inplace else _EXP_SIZE], kept)
            for key, size, count, new_size, entries in (
                    (('iext',), ext_size, ext_count, new_layout[0], self._ext_bytes(changes, ext_size, ext_count)),
                    (('iinfo',), info_size, info_count, new_layout[2],
                     self._info_bytes(changes, info_size, info_count))):
                if count:
                    cut = b''.join(entries[k:k + new_size] for k in range(0, len(entries), size)) \
                        if new_size < size else entries
                    loaded = self._regions.get(key)
                    if loaded is not None and loaded[1] < len(entries) and not any(entries[loaded[1]:]):
                        entries = entries[:loaded[1]]     # cut short by the end of the file: kept so in place
                    def entry_bytes(place: dict, inplace: bool, entries: bytes = entries, cut: bytes = cut) -> bytes:
                        return entries if inplace else cut
                    add(key, len(cut), entry_bytes, len(entries))
            if names:
                add(('songname',), len(names), fixed(names))
            if anno:
                add(('anno',), len(anno), fixed(anno))
            for name in ('rgb', 'ninfo'):
                raw = self._exp_extra.get(name)
                if raw is not None:
                    add((name,), len(raw), fixed(raw))
            for k, raw in enumerate(self._mmdinfo):
                def mmdinfo(place: dict, inplace: bool, k: int = k, raw: bytes = raw) -> bytes:
                    if len(raw) < 4:
                        return raw
                    nxt = self._pointer(place, inplace, ('mmdinfo', k + 1), struct.unpack_from('>I', raw)[0])
                    if inplace or len(raw) < 12:
                        return struct.pack('>I', nxt) + raw[4:]
                    # A new file stores the length kept (less than the stored one when the file was cut short).
                    return struct.pack('>I', nxt) + raw[4:8] + struct.pack('>I', len(raw) - 12) + raw[12:]
                add(('mmdinfo', k), len(raw), mmdinfo)
        if n_blocks:
            # A block the file does not store, before one it stores, points past the end of the file: players
            # read a block at a pointer of 0 (the file's header) and skip one they cannot reach.
            add(('blockarr',), 4 * n_blocks, lambda place, inplace: b''.join(
                struct.pack('>I', self._pointer(place, inplace, ('block', idx),
                                                self._loaded_pointer('_block_ptrs', idx)) or (0 if inplace else _NO_BLOCK))
                for idx in range(n_blocks)))
        for idx in stored:
            self._plan_block(add, idx, self.patterns[idx])
        if slots:
            add(('smplarr',), 4 * slots, lambda place, inplace: b''.join(
                struct.pack('>I', self._pointer(place, inplace, ('instr', slot),
                                                self._loaded_pointer('_sample_ptrs', slot)))
                for slot in range(slots)))
        for slot in range(slots):
            self._plan_instrument(add, slot)
        return plan

    def _kept_size(self, key: tuple, blob: bytes, fill: int = 0) -> int | None:
        """The size in place of a structure the end of the file cut short, while what it lacks is ``fill`` bytes
        (zeros, by default)."""
        loaded = self._regions.get(key)
        if loaded is not None and loaded[1] < len(blob) and all(value == fill for value in blob[loaded[1]:]):
            return loaded[1]
        return None

    def _add_blob(self, add: Callable, key: tuple, blob: bytes, fill: int = 0) -> None:
        kept = self._kept_size(key, blob, fill)
        add(key, len(blob), lambda place, inplace: blob[:kept] if inplace and kept is not None else blob, kept)

    def _track_settings(self) -> tuple[list[int], list[int] | None]:
        """MMD2/MMD3: the tracks' volumes and panning to store (None: no panning, as loaded)."""
        n = self.n_channels
        vols = list(self._track_vols) if ('trackvols',) in self._regions and self._track_vols \
            else (list(self._track_vols) + [64] * n)[:n]
        pans: list[int] | None = list(self._track_pans)
        if ('trackpans',) not in self._regions:
            pans = None if self._image and not any(self._track_pans) else (list(self._track_pans) + [0] * n)[:n]
        # One count gives both lists' length: one the end of the file cut short is stored whole (full volume,
        # centred), so that no other structure's bytes are read as its own.
        count = max(len(vols), len(pans) if pans is not None else 0)
        vols += [64] * (count - len(vols))
        if pans is not None:
            pans += [0] * (count - len(pans))
        return vols, pans

    def _plan_play_sequences(self, add: Callable) -> None:
        """MMD2/MMD3: the play sequence table, the play sequences and their commands, the sections, and the
        tracks' volumes and panning."""
        sequences = self.sequences
        regions = self._regions
        as_loaded = self._loaded_play
        # A play sequence the file lacks (a pointer of 0, or past its end), still empty, stays so in place.
        absent = [('pseq', k) not in regions and not seq.name and not seq.pattern_seq and not seq.order_list_raw
                  and not seq.commands and bool(as_loaded) and len(sequences) == as_loaded[1] for k, seq in
                  enumerate(sequences)]
        table_region = regions.get(('pseqarr',))
        size = 4 * len(sequences)
        if table_region is None:
            table_kept = _NEW_FILE_ONLY if all(absent) and self._image else None
        else:
            table_kept = table_region[1] if table_region[1] < size and all(absent[table_region[1] // 4:]) else None
        add(('pseqarr',), size, lambda place, inplace: b''.join(
            struct.pack('>I', self._pointer(place, inplace, ('pseq', k), self._loaded_pointer('_pseq_ptrs', k)))
            for k in range(len(sequences)))[:table_kept if inplace and table_kept is not None else None], table_kept)
        for k, seq in enumerate(sequences):
            stored = self._pseq_raw.get(k, b'')
            orders = self._sequence_orders(seq)
            head = bytearray(stored[:_PSEQ_HEAD].ljust(_PSEQ_HEAD, b'\x00'))
            if stored[:32].split(b'\x00', 1)[0].decode('latin-1') != seq.name:
                head[:32] = _encode_latin1(seq.name, 'Play sequence name').ljust(32, b'\x00')
            struct.pack_into('>H', head, 40, len(orders))
            entries = struct.pack(f'>{len(orders)}H', *orders)
            commands_at = struct.unpack_from('>I', head, 32)[0]
            loaded = self._pcmd_raw.get(k)
            if loaded is not None and loaded[0] == seq.commands:
                table = loaded[1]
            elif seq.commands:
                table = _command_table(seq.commands)
            else:
                table = b''

            def build(place: dict, inplace: bool, head: bytearray = head, entries: bytes = entries, k: int = k,
                      commands_at: int = commands_at) -> bytes:
                out = bytearray(head)
                struct.pack_into('>I', out, 32, self._pointer(place, inplace, ('pcmd', k), commands_at))
                return bytes(out) + entries
            blob = bytes(head) + entries
            kept = _NEW_FILE_ONLY if absent[k] else self._kept_size(('pseq', k), blob)
            add(('pseq', k), len(blob), (lambda place, inplace, build=build, kept=kept:
                                         build(place, inplace)[:kept] if inplace and kept is not None
                                         else build(place, inplace)), kept)
            if table:
                region = self._regions.get(('pcmd', k))
                stored = self._image[region[0]:region[0] + region[1]] if region is not None else b''
                kept = len(stored) if loaded is not None and table is loaded[1] and stored != table else None
                add(('pcmd', k), len(table), (lambda place, inplace, table=table, stored=stored, kept=kept:
                                              stored if inplace and kept is not None else table), kept)
        if self.sections or ('sections',) in regions:
            self._add_blob(add, ('sections',), struct.pack(f'>{len(self.sections)}H', *self.sections))
        vols, pans = self._track_settings()
        region = regions.get(('trackvols',))
        if region is not None and not region[1] and as_loaded and self._track_vols == as_loaded[2]:
            # A table past the end of the file stays so in place; a new file stores the volumes played.
            add(('trackvols',), len(vols), lambda place, inplace, blob=bytes(vols): b'' if inplace else blob, 0)
        elif vols:
            self._add_blob(add, ('trackvols',), bytes(vols), 64)
        if pans or ('trackpans',) in regions:
            self._add_blob(add, ('trackpans',), bytes(value & 0xFF for value in pans or ()))

    def _loaded_pointer(self, name: str, idx: int) -> int:
        ptrs = getattr(self, name, ())
        return ptrs[idx] if idx < len(ptrs) else 0

    def _plan_block(self, add: Callable, idx: int, pat: Pattern) -> None:
        version = self.version
        tracks = self._stored_tracks(pat)
        body = self._encode_block(pat, idx, tracks)
        head = 2 if version == 0 else 8
        stored = getattr(pat, '_med_raw', None)
        loaded = self._regions.get(('block', idx))
        raw_info = 0
        if loaded is not None and version >= 1 and getattr(pat, '_med_width', (3,))[0] == 4 and loaded[1] >= 8:
            raw_info = struct.unpack_from('>I', self._image, loaded[0] + 4)[0]
        kept = None              # the size of a block the end of the file cut short, while unchanged
        if stored is not None and loaded is not None and getattr(pat, '_med_cut', False) and body is stored[2] \
                and pat.n_rows == stored[0] and tracks == stored[1]:
            kept = loaded[1]

        def block(place: dict, inplace: bool) -> bytes:
            if version == 0:
                out = bytes([tracks, pat.n_rows - 1]) + body
            else:
                out = struct.pack('>HHI', tracks, pat.n_rows - 1,
                                  self._pointer(place, inplace, ('binfo', idx), raw_info)) + body
            return out[:kept] if inplace and kept is not None else out
        add(('block', idx), head + len(body), block, kept)
        if version == 0:
            return
        info_raw = getattr(pat, '_med_info', None)
        mask = getattr(pat, '_med_hlmask', None)
        name = getattr(pat, '_med_name', None)
        # Command pages and command data store the same bytes in MMD1 to MMD3: kept across those versions.
        pages, cmdext = self._encode_pages(pat, idx, tracks, self._same_pages(pat, tracks))
        if info_raw is None and not pages and cmdext is None:
            return
        page_ptrs = list(getattr(pat, '_med_page_ptrs', ()) or ())
        cx_ptrs = list(getattr(pat, '_med_cx_ptrs', ()) or ())
        info_fields = struct.unpack_from('>IIIII', (info_raw or b'').ljust(20, b'\x00'))

        def info(place: dict, inplace: bool) -> bytes:
            out = bytearray((info_raw or b'').ljust(_BLOCK_INFO_SIZE, b'\x00'))
            struct.pack_into('>II', out, 0, self._pointer(place, inplace, ('hlmask', idx), info_fields[0]),
                             self._pointer(place, inplace, ('bname', idx), info_fields[1]))
            if not inplace:
                struct.pack_into('>I', out, 8, len(name) if name else 0)
            struct.pack_into('>II', out, 12, self._pointer(place, inplace, ('ptable', idx), info_fields[3]),
                             self._pointer(place, inplace, ('cxtable', idx), info_fields[4]))
            return bytes(out)
        add(('binfo', idx), _BLOCK_INFO_SIZE, info)
        if mask is not None:
            size = (pat.n_rows + 31) // 32 * 4
            loaded_mask = self._regions.get(('hlmask', idx))
            blob = mask[:size].ljust(size, b'\x00')
            add(('hlmask', idx), size, lambda place, inplace: blob[:len(mask)] if inplace else blob,
                len(mask) if loaded_mask is not None and stored is not None and pat.n_rows == stored[0] else None)
        if name:
            add(('bname', idx), len(name), lambda place, inplace: name)
        if pages or ('ptable', idx) in self._regions:
            table_head = getattr(pat, '_med_ptable_head', b'') or bytes(4)

            size = 4 + 4 * len(pages)
            loaded_table = self._regions.get(('ptable', idx))
            table_kept = loaded_table[1] if loaded_table and loaded_table[1] < size \
                and len(pages) == len(page_ptrs) else None

            def table(place: dict, inplace: bool) -> bytes:
                # (in place, the count stays as stored: past 256, nodmod loads the first 256 pages)
                count = table_head[:2] if inplace and len(pages) == len(page_ptrs) and len(table_head) == 4 \
                    else struct.pack('>H', len(pages))
                out = bytearray(count + table_head[2:4])
                for k in range(len(pages)):
                    stored_at = page_ptrs[k] if k < len(page_ptrs) else 0
                    out += struct.pack('>I', self._pointer(place, inplace, ('page', idx, k), stored_at))
                return bytes(out[:table_kept] if inplace and table_kept is not None else out)
            add(('ptable', idx), size, table, table_kept)
            for k, page in enumerate(pages):
                if page is not None:
                    self._add_blob(add, ('page', idx, k), page)
        if cmdext is not None:
            size = 4 * len(cmdext)
            loaded_table = self._regions.get(('cxtable', idx))
            ext_kept = loaded_table[1] if loaded_table and loaded_table[1] < size \
                and len(cmdext) == len(cx_ptrs) else None

            def ext_table(place: dict, inplace: bool) -> bytes:
                out = b''.join(struct.pack('>I', self._pointer(place, inplace, ('cx', idx, k),
                                                               cx_ptrs[k] if k < len(cx_ptrs) else 0))
                               for k in range(len(cmdext)))
                return out[:ext_kept] if inplace and ext_kept is not None else out
            add(('cxtable', idx), size, ext_table, ext_kept)
            # A new file stores the arrays one after the other (see _rebuild): the block's, then those of the
            # pages it stores (one it lacked as zeros), so that reading them from the first, one for each page
            # stored, finds each page's own; then those of the pages it does not store.
            run = [0] + [k + 1 for k, page in enumerate(pages) if page is not None]
            zeros = bytes(pat.n_rows * tracks)
            for k in run + [k for k in range(1, len(cmdext)) if k not in run]:
                array_bytes = cmdext[k]
                if array_bytes is not None:
                    self._add_blob(add, ('cx', idx, k), array_bytes)
                elif k in run:
                    add(('cx', idx, k), len(zeros), lambda place, inplace: zeros, _NEW_FILE_ONLY)

    def _block_columns(self, pat: Pattern, tracks: int) -> list[dict[int, Note]]:
        """Each stored track's cells by row (only the cells a block not built yet stores)."""
        stored = pat._stored_cells()
        if stored is not None:
            return [dict(stored.get(ch, {})) for ch in range(tracks)]
        return [{row: cell for row, cell in enumerate(pat.data[ch])} if ch < len(pat.data) else {}
                for ch in range(tracks)]

    def _encode_pages(self, pat: Pattern, idx: int, tracks: int,
                      same_shape: bool) -> tuple[list[bytes | None], list[bytes | None] | None]:
        """A block's command pages (each page's cells, 2 bytes each; None: not stored) and command data
        (a byte per cell of the block and of each page; None: none), as stored: pages and data the block
        keeps unchanged keep their bytes."""
        rows = pat.n_rows
        size = rows * tracks
        loaded_pages = list(getattr(pat, '_med_pages', ()) or ()) if same_shape else []
        built = pat._stored_cells() is None
        columns = self._block_columns(pat, tracks) if built or not same_shape else None
        used = 0
        if columns is not None:
            for column in columns:
                for cell in column.values():
                    for k, name in enumerate(_PAGE_COLUMNS):
                        if getattr(cell, name):
                            used = max(used, k + 1)
        count = max(used, len(loaded_pages) if same_shape else min(len(loaded_pages), used),
                    len(getattr(pat, '_med_page_ptrs', ()) or ()) if same_shape else 0)
        pages: list[bytes | None] = []
        for k in range(count):
            stored = loaded_pages[k] if k < len(loaded_pages) else None
            if k >= len(_PAGE_COLUMNS):
                pages.append(self._moved(pat, stored, 2) if stored is not None else None)
                continue
            if columns is None:
                pages.append(stored if stored is not None or not same_shape else None)
                continue
            name = _PAGE_COLUMNS[k]
            out = bytearray(2 * size)
            for ch, column in enumerate(columns):
                for row, cell in column.items():
                    effect = getattr(cell, name)
                    if effect and row < rows:
                        try:
                            command, param = _effect_bytes(self._canonical_effect(effect))
                        except ValueError as exc:
                            raise ValueError(f"Pattern {idx}, row {row}, channel {ch}: {exc}") from None
                        out[2 * (row * tracks + ch):2 * (row * tracks + ch) + 2] = bytes([command, param])
            blob = bytes(out)
            # A page loaded without (a pointer of 0) stays so while empty.
            pages.append(None if stored is None and not any(blob) and (k >= used or k < len(loaded_pages)) else blob)
        while pages and pages[-1] is None and len(pages) > len(getattr(pat, '_med_page_ptrs', ()) or ()):
            pages.pop()
        if getattr(pat, '_med_cmdext', None) is None:
            if self._vol7bit and getattr(pat, '_med_raw', None) is None:
                return pages, [bytes(size) for _ in range(1 + len(pages))]     # (a new block of such a song)
            return pages, None
        current = self._current_cmdext(pat, tracks)
        return pages, [current[k] if k < len(current) else bytes(size) for k in range(1 + len(pages))]

    def _current_cmdext(self, pat: Pattern, tracks: int) -> list[bytes | None]:
        """A block's command data as saved, for its cells as they are now: an array for the block's own cells,
        then one for each command page, in the order of the page table (see ``_load_block_info``; None: an array
        the file lacks, as zeros). A cell keeps its extra byte while it keeps its command on its page, also once
        moved to another channel (``swap_channels``, ``remove_channel``) or its block resized; other cells'
        bytes are 0 (those of a page the block did not store, given commands, too). The data of pages past the
        third stays as stored while the block keeps its size, as those pages do."""
        loaded: list[bytes | None] = list(getattr(pat, '_med_cmdext', None) or ())
        raw = getattr(pat, '_med_raw', None)
        chmap = getattr(pat, '_med_chmap', None)
        rowmap = getattr(pat, '_med_rowmap', None)
        rows = pat.n_rows
        same_size = raw is not None and (rows, tracks) == raw[:2]
        if same_size and chmap is None and rowmap is None and pat._stored_cells() is not None:
            return loaded                       # nothing changed
        size = rows * tracks
        old_rows, old_tracks = raw[:2] if raw is not None else (0, 0)
        if chmap is None:
            chmap = list(range(tracks))
        if rowmap is None:
            rowmap = list(range(min(rows, old_rows)))
        columns = self._block_columns(pat, tracks)
        pages: list = list(getattr(pat, '_med_pages', ()) or ())
        out: list[bytes | None] = []
        for k, data in enumerate(loaded):
            owner = k - 1                                         # (-1: the block's own cells)
            if data is None:
                out.append(None if same_size else bytes(size))
                continue
            if owner >= len(_PAGE_COLUMNS):                       # (a page past the third)
                out.append(self._moved(pat, data, 1) if same_size else bytes(size))
                continue
            page = pages[owner] if owner >= 0 else None
            name = _ALL_COLUMNS[owner + 1]
            new = bytearray(size)
            for ch in range(tracks):
                origin = chmap[ch] if ch < len(chmap) else None
                if origin is None or origin >= old_tracks:
                    continue
                for row in range(min(rows, len(rowmap))):
                    source = rowmap[row]
                    if source is None or source >= old_rows:
                        continue
                    at = source * old_tracks + origin
                    if not data[at]:
                        continue
                    if owner < 0:
                        was = _cell_model(*_decode_cell(raw[2], at * 4, 1))[2] if raw is not None else ''
                    else:
                        was = f"{page[2 * at]:02X}{page[2 * at + 1]:02X}" if page else ''
                        was = '' if was == '0000' else was
                    cell = columns[ch].get(row)
                    if (getattr(cell, name, '') if cell is not None else '').upper() == was:
                        new[row * tracks + ch] = data[at]
            out.append(bytes(new))
        return out

    def _encode_block(self, pat: Pattern, p_idx: int, tracks: int) -> bytes:
        """A block's cells, as stored: unchanged cells keep their bytes."""
        version = self.version
        width = 3 if version == 0 else 4
        names = _note_tables(version)[0]
        stored = getattr(pat, '_med_raw', None)
        if getattr(pat, '_med_width', self._layout()) != self._layout():
            stored = None                   # loaded from another version: its cells are stored differently
        raw = stored[2] if stored is not None and stored[0] == pat.n_rows and stored[1] == tracks else None
        if raw is not None and pat._stored_cells() is not None:
            return raw                      # the grid was never built: nothing changed
        out = bytearray()
        data = cell_columns(pat, MEDNote())
        empty = bytes(width)
        for row in range(pat.n_rows):
            for ch in range(tracks):
                cell = data[ch][row] if ch < len(data) else None
                if raw is not None:
                    at = (row * tracks + ch) * width
                    old = raw[at:at + width]
                    model = ('', 0, '') if cell is None else (cell.period, cell.instrument_idx, cell.effect)
                    if _cell_model(*_decode_cell(old, 0, version), names) == model:
                        out += old      # unchanged: keep the bytes nodmod does not model
                        continue
                if cell is None or cell.is_empty():
                    out += empty
                    continue
                out += self._encode_cell(cell, version, f"Pattern {p_idx}, row {row}, channel {ch}")
        return bytes(out)

    def _encode_cell(self, cell: Note, version: int, where: str) -> bytes:
        try:
            effect = self._canonical_effect(cell.effect)
            period = self._canonical_note(cell.period) if cell.period else ''
            self._check_cell_instrument(cell.instrument_idx)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}: {exc}") from None
        note = _note_tables(version)[1][period] if period else 0
        instrument = cell.instrument_idx
        command, param = _effect_bytes(effect)
        if version == 0:
            return bytes([note | (instrument & 0x10) << 3 | (instrument & 0x20) << 1,
                          (instrument & 0x0F) << 4 | command, param])
        return bytes([note, instrument, command, param])

    def _slot_count(self) -> int:
        """The instrument count the song stores: the loaded one, more for a slot used past it."""
        count = self._n_slots
        for slot in range(self.SAMPLES - 1, count - 1, -1):
            smp = self.samples[slot]
            if smp._frame_count() or smp.is_opaque or smp.name or self._fields_set(smp, slot):
                return slot + 1
        return count

    def _owns(self, smp: MEDSample, slot: int) -> bool:
        """Whether ``smp`` is the sample this song's file stores in ``slot``: loaded there from the bytes the song
        holds (by this song or a copy of it). Its stored bytes and fields then are the slot's; any other sample
        (moved to another slot, put there with ``set_sample`` or ``samples[i] = ...``, or loaded by another
        song) is written whole."""
        stored = smp.__dict__
        return stored.get('_med_slot') == slot and stored.get('_med_image', self._image) is self._image

    def _fields_set(self, smp: MEDSample, slot: int) -> bool:
        """Whether a sample without data has settings of its own to store (MIDI, hold, decay, ...): edited
        since loaded, or set in a new one."""
        if self._owns(smp, slot):
            return self._sample_changes(slot) != {}
        return any((smp.midi_channel, smp.midi_preset, smp.hold, smp.decay, smp.finetune, smp.default_pitch,
                    smp.transpose))

    def _plan_instrument(self, add: Callable, slot: int) -> None:
        smp = self.samples[slot]
        synth = _medsynth.stored_bytes(smp, f"Sample {slot + 1}: ")     # a synthetic or hybrid sound changed
        if synth is not None:
            add(('instr', slot), len(synth), lambda place, inplace: synth)
            return
        raw = getattr(smp, '_med_instr', None)
        loaded = self._regions.get(('instr', slot))
        frames = smp._frame_count()
        opaque = smp.__dict__.get('_med_opaque')
        if raw is not None and self._data_unchanged(smp):
            # The data as loaded keeps its stored bytes (a delta-coded sample stays so), also once copied or
            # moved to another slot.
            if opaque is not None and getattr(smp, '_med_capped', False):
                full = b''                   # dropped from a new file (see _rebuild)
            elif opaque is not None:
                full = opaque.ljust(smp._med_extent, b'\x00')
            else:
                full = struct.pack('>Ih', len(smp._med_body) // (2 if smp.instrument_type & TYPE_STEREO else 1),
                                   smp.instrument_type) + smp._med_body
            # In place, the bytes as loaded go where the slot's were: its own, or the bytes of another whole
            # instrument, or cut short by the end of the file there too (else what follows would be read as
            # theirs). Copied or moved to a slot the file did not store: a new file (an instrument capped at
            # load is dropped from it, with a warning: see _rebuild).
            if loaded is None or not (self._owns(smp, slot) or loaded[0] + loaded[1] == len(self._image)
                                      or raw == full):
                add(('instr', slot), len(full), lambda place, inplace: full)
                return
            add(('instr', slot), len(full), lambda place, inplace: raw if inplace else full, len(raw))
            return
        if not frames:
            return
        kind = smp.instrument_type
        # A delta-coded type stores each value as the difference from the one before (see _decode_pcm).
        channels = [smp.waveform] + ([smp.waveform_right] if smp.waveform_right is not None
                                     and len(smp.waveform_right) else [])
        data = [_pcm_bytes(_delta_coded(channel) if kind & TYPE_DELTA else channel) for channel in channels]
        body = struct.pack('>Ih', len(data[0]), kind) + b''.join(data)
        add(('instr', slot), len(body), lambda place, inplace: body)

    @staticmethod
    def _data_unchanged(smp: MEDSample) -> bool:
        """Whether a loaded instrument still holds the data it was loaded with (none for one kept as stored)."""
        if smp.__dict__.get('_med_opaque') is not None:
            return smp._frame_count() == 0
        body = getattr(smp, '_med_body', None)
        if body is None or smp.instrument_type != getattr(smp, '_med_kind', None):
            return False
        if smp.__dict__.get('_pending') is not None:
            return _loaded_body(smp) is body
        kind = smp.instrument_type
        if kind in _PLAIN_TYPES:
            return getattr(smp.waveform, 'typecode', '') == 'b' and smp.waveform.tobytes() == body \
                and not smp.waveform_right
        channels = _decode_pcm(body, kind & (TYPE_16BIT | TYPE_STEREO | TYPE_DELTA))
        right = smp.waveform_right
        return smp.waveform == channels[0] and (right if right else None) == (channels[1] if len(channels) > 1 else None)

    _FIELD_NAMES = ('volume', 'transpose', 'midi_channel', 'midi_preset', 'hold', 'decay', 'finetune',
                    'default_pitch', 'repeat_point', 'repeat_len', 'name')

    def _sample_changes(self, slot: int) -> dict[str, Any]:
        """The fields of a slot that differ from what the file stores (all of them for a new sample)."""
        smp = self.samples[slot]
        # (a sample moved to another slot, e.g. by remove_unused_samples, or from another song, is written whole)
        loaded = getattr(smp, '_med_fields', None) if self._owns(smp, slot) else None
        now = self._sample_fields(smp)
        if loaded == now:
            return {}
        return {name: value for idx, (name, value) in enumerate(zip(self._FIELD_NAMES, now))
                if loaded is None or loaded[idx] != value}

    def _needed_ext_size(self, smp: MEDSample, slot: int) -> int:
        """The instrument extension entry size a sample's fields need in ``slot`` (0: none). A loop of odd
        bytes, of 2 bytes (a loop of one word plays as none) or past 131070 bytes needs loops in bytes, but
        for the loop a sample was loaded with (cut to its sample) in its own slot (see :meth:`_owns`), or
        from loops in words (an odd length ending at the sample's end) in any slot or song: while the loop
        still reads back so (in its own slot, its stored loop cut to the sample's length now; from loops in
        words, it still ends at the sample's end), else a new waveform's length would change it."""
        loop = (smp.repeat_point, smp.repeat_len)
        as_loaded = False
        if loop == getattr(smp, '_med_loop', None):
            if self._owns(smp, slot):
                ext = smp._med_ext if slot < self._n_slots else b''
                as_loaded = self._stored_loop(smp._med_entry, ext, smp._loop_frames()) == loop
            else:
                as_loaded = len(getattr(smp, '_med_ext', b'')) < 18 and smp.repeat_len != 2 \
                    and sum(loop) == smp._loop_frames()
        if smp.repeat_len > 1 and not as_loaded and (
                smp.repeat_point % 2 or smp.repeat_len % 2 or smp.repeat_len == 2 or max(loop) > 0x1FFFE):
            return 18
        for size, value in ((5, smp.default_pitch), (4, smp.finetune), (2, smp.decay), (1, smp.hold)):
            if value:
                return size
        return 0

    def _extension_layout(self, slots: int) -> tuple[int, int, int, int]:
        """``(extension entry size, count, info entry size, count)`` to store."""
        ext_size = self._ext_size if self._ext_count else _NEW_EXT_SIZE
        info_size = self._info_size or _NEW_INFO_SIZE
        # Entries past the 63 instruments hold nothing (a damaged count can claim 65535 of them).
        ext_count, info_count = min(self._ext_count, self.SAMPLES), min(self._info_count, self.SAMPLES)
        if not self._image:
            ext_count = info_count = slots
        need_ext = need_info = needed = 0
        for slot in range(slots):
            smp = self.samples[slot]
            if smp.name:
                need_info = slot + 1
                if len(smp.name) > min(info_size, 40):
                    info_size = max(info_size, _NEW_INFO_SIZE)      # a longer name than the entries hold
                    info_count = max(info_count, slots)
            size = self._needed_ext_size(smp, slot)
            if size:
                need_ext, needed = slot + 1, max(needed, size)
        if needed > ext_size:
            ext_size = max(needed, _NEW_EXT_SIZE)
            ext_count = max(ext_count, slots)
        if need_ext > ext_count:
            ext_count = max(slots, need_ext)
        if need_info > info_count:
            info_count = max(slots, need_info)
        return ext_size, ext_count, info_size, info_count

    def _ext_bytes(self, changes: list, size: int, count: int) -> bytes:
        out = bytearray()
        for slot in range(count):
            smp = self.samples[slot] if slot < self.SAMPLES else None
            stored = getattr(smp, '_med_ext', b'') or b''
            raw = bytearray(stored.ljust(size, b'\x00')[:size])
            changed = dict(changes[slot]) if slot < self.SAMPLES else {}
            if smp is not None and len(stored) < min(size, 18) and slot < self._slot_count():
                # The entry grows: what it did not store is taken from the sample (its loop above all).
                changed.update(hold=1, decay=1, finetune=1, default_pitch=1, repeat_len=1)
            if smp is not None and changed:
                for at, name, value in ((0, 'hold', smp.hold), (1, 'decay', smp.decay),
                                        (3, 'finetune', ((smp.finetune ^ 8) - 8) & 0xFF),
                                        (4, 'default_pitch', smp.default_pitch)):
                    if at < size and name in changed:
                        raw[at] = value
                if 'repeat_point' in changed or 'repeat_len' in changed:
                    looping = smp._loop_frames() > 0 and smp.repeat_len > 1
                    if size >= 6:
                        raw[5] = raw[5] | _EXT_LOOP if looping else raw[5] & ~_EXT_LOOP & 0xFF
                    if size >= 18:
                        struct.pack_into('>II', raw, 10, *((smp.repeat_point, smp.repeat_len) if looping else (0, 0)))
            out += raw
        return bytes(out)

    def _info_bytes(self, changes: list, size: int, count: int) -> bytes:
        out = bytearray()
        for slot in range(count):
            smp = self.samples[slot] if slot < self.SAMPLES else None
            raw = bytearray((getattr(smp, '_med_info', b'') or b'').ljust(size, b'\x00')[:size])
            if smp is not None and 'name' in changes[slot]:
                width = min(40, size)
                raw[:width] = _encode_latin1(smp.name, 'Sample name').ljust(40, b'\x00')[:width]
            out += raw
        return bytes(out)

    def _songname_bytes(self) -> bytes:
        raw = self._exp_extra.get('songname', b'')
        if raw.split(b'\x00', 1)[0].decode('latin-1') == self.songname:
            return raw
        return _encode_latin1(self.songname, 'Song name') + b'\x00' if self.songname else b''

    def _exp_bytes(self, place: dict, inplace: bool, layout: tuple[int, int, int, int], names: bytes,
                   anno: bytes) -> bytes:
        out = bytearray(self._exp_raw.ljust(_EXP_SIZE, b'\x00') if self._exp_raw else bytes(_EXP_SIZE))
        for at, name in _EXP_POINTERS.items():
            key = ('mmdinfo', 0) if name == 'mmdinfo' else (name,)
            struct.pack_into('>I', out, at, self._pointer(place, inplace, key, struct.unpack_from('>I', out, at)[0]))
        ext_size, ext_count, info_size, info_count = layout
        # The counts and sizes as loaded stay (also those of a list whose pointer is not in the file).
        if ext_count != self._ext_count or (ext_count and ext_size != self._ext_size):
            struct.pack_into('>HH', out, 8, ext_count, ext_size if ext_count else 0)
        if info_count != self._info_count or (info_count and info_size != self._info_size):
            struct.pack_into('>HH', out, 24, info_count, info_size if info_count else 0)
        if not inplace or anno != self._exp_extra.get('anno', b''):
            struct.pack_into('>I', out, 16, len(anno))
        if not inplace or names != self._exp_extra.get('songname', b''):
            struct.pack_into('>I', out, 48, len(names))
        return bytes(out)

    def _song_bytes(self, changes: list, n_blocks: int, slots: int, ext_size: int, ext_count: int,
                    place: dict | None = None, inplace: bool = False) -> bytes:
        out = bytearray(self._song_raw or bytes(_SONG_SIZE))
        loaded = getattr(self, "_loaded_version", self.version if self._song_raw else None)
        if loaded is not None and (loaded >= 2) != (self.version >= 2):
            out[508:764] = bytes(256)          # another version's fields: MMD0/MMD1 orders or MMD2 pointers
            out[770:786] = bytes(16)
        for slot in range(self.SAMPLES):
            changed = changes[slot]
            if not changed:
                continue
            smp = self.samples[slot]
            at = slot * _ENTRY_SIZE
            if 'repeat_point' in changed or 'repeat_len' in changed:
                frames = smp._loop_frames()
                looping = frames and smp.repeat_len > 1
                # A loop ending at the sample's end plays up to it, also when its words reach one byte past.
                end_words = (smp.repeat_point + smp.repeat_len + 1) // 2 * 2 \
                    if smp.repeat_point + smp.repeat_len == frames else smp.repeat_point + smp.repeat_len
                words = (smp.repeat_point // 2, (end_words - smp.repeat_point) // 2) if looping else (0, 0)
                if max(words) > 0xFFFF and (ext_size < 18 or slot >= ext_count):   # (no entry holds it in bytes)
                    raise ValueError(f"Sample {slot + 1}: loop ({smp.repeat_point}, {smp.repeat_len}) is too long "
                                     "for this file (loops in words, at most 131070 bytes).")
                struct.pack_into('>HH', out, at, min(words[0], 0xFFFF), min(words[1], 0xFFFF))
            for offset, name, fmt in ((4, 'midi_channel', 'B'), (5, 'midi_preset', 'B'), (6, 'volume', 'B'),
                                      (7, 'transpose', 'b')):
                if name in changed:
                    struct.pack_into(f'>{fmt}', out, at + offset, getattr(smp, name))
        if self.version >= 2:
            place = place or {}
            raw = struct.unpack_from('>IIIHHI', out, 508)
            vols, pans = self._track_settings()
            # In place, a count stays as stored while what it counts is as loaded (also when the file holds
            # less of it than it says).
            loaded = self._loaded_play if inplace and self._loaded_play else None
            n_sections = struct.unpack_from('>H', out, 506)[0] if loaded and self.sections == loaded[0] \
                else len(self.sections)
            n_seqs = raw[4] if loaded and len(self.sequences) == loaded[1] else len(self.sequences)
            n_tracks = raw[3] if loaded and self._track_vols == loaded[2] else len(vols)
            struct.pack_into('>HH', out, 504, n_blocks, n_sections)
            struct.pack_into('>IIIHHI', out, 508, self._pointer(place, inplace, ('pseqarr',), raw[0]),
                             self._pointer(place, inplace, ('sections',), raw[1]),
                             self._pointer(place, inplace, ('trackvols',), raw[2]), n_tracks, n_seqs,
                             self._pointer(place, inplace, ('trackpans',), raw[5]))
        else:
            seq = list(self.pattern_seq)
            struct.pack_into('>HH', out, 504, n_blocks, len(seq))
            if self._order_count is None or list(out[508:508 + self._order_count]) != seq:
                out[508:508 + len(seq)] = bytes(seq)
            out[770:786] = bytes((list(self._track_vols) + [64] * 16)[:16])
        struct.pack_into('>Hb', out, 764, self.med_tempo, self.play_transpose)
        out[767], out[768], out[769] = self.flags, self.flags2, self._speed
        if not self._song_raw:
            out[786] = 64                         # the master volume
        out[787] = slots
        return bytes(out)


def _silent_tail(stored: bytes, size: int, width: int, delta: bool) -> bytes:
    """A channel's data the end of the file cuts short, made ``size`` bytes long so that its missing part is
    silent: zeros, or for delta-coded data (each value added to the one before) a frame cut in two completed
    with zeros, then the value bringing the sum back to 0, then zeros (zeros alone would hold the last value)."""
    if len(stored) >= size:
        return stored
    if not delta:
        return stored.ljust(size, b'\x00')
    head = stored + bytes(-len(stored) % width)
    if len(head) >= size:
        return head[:size]
    total = sum(head) if width == 1 else sum(struct.unpack(f'>{len(head) // 2}H', head))
    return head + (-total & (1 << 8 * width) - 1).to_bytes(width, 'big') + bytes(size - len(head) - width)


def _decode_pcm(body: bytes, flags: int = 0) -> tuple[array.array, ...]:
    """A sample's channels from its stored data: 8-bit, or with ``flags`` 16-bit (big-endian), stereo (the left
    channel, then the right one) and delta-coded (each value the difference from the one before)."""
    if flags & TYPE_16BIT:
        data = array.array('h')
        data.frombytes(body[:len(body) // 2 * 2])
        if sys.byteorder == 'little':
            data.byteswap()
    else:
        data = array.array('b', body)
    half = len(data) // 2
    channels: tuple[array.array, ...] = (data[:half], data[half:]) if flags & TYPE_STEREO else (data,)
    if flags & TYPE_DELTA:
        bits = 16 if flags & TYPE_16BIT else 8
        mask, sign = (1 << bits) - 1, 1 << (bits - 1)
        out = []
        for channel in channels:
            values = [((v & mask) ^ sign) - sign for v in itertools.accumulate(channel)]
            out.append(array.array(channel.typecode, values))
        channels = tuple(out)
    return channels


def _delta_coded(data) -> array.array:
    """Sample values as a delta-coded sample stores them: each one the difference from the one before (wrapping
    around at the sample's width), as :func:`_decode_pcm` reads them."""
    code = getattr(data, 'typecode', 'b')
    bits = 16 if code == 'h' else 8
    mask, sign = (1 << bits) - 1, 1 << (bits - 1)
    values = list(data)
    return array.array(code, [(((value - before) & mask) ^ sign) - sign
                              for before, value in zip([0] + values, values)])


def _command_table(commands: list[tuple[int, int, bytes]]) -> bytes:
    """A play sequence's command table: ``(position, command, extra bytes)`` each, then the end mark."""
    return b''.join(struct.pack('>HBB', offset, command, len(extra)) + bytes(extra)
                    for offset, command, extra in commands) + b'\xff\xff\x00\x00'


def _pcm_bytes(data) -> bytes:
    """Sample data as stored: 8-bit values, or 16-bit big-endian ones."""
    if getattr(data, 'typecode', 'b') == 'h':
        wide = array.array('h', data)
        if sys.byteorder == 'little':
            wide.byteswap()
        return wide.tobytes()
    return array.array('b', data).tobytes()


def _loaded_body(smp: Sample) -> bytes | None:
    """The stored 8-bit data of a sample whose data is not decoded yet (a MED sample's: one copied
    from another format decodes its own way), or None."""
    pending = smp.__dict__.get('_pending')
    return pending[1][0] if pending is not None and pending[0] is _decode_pcm else None
