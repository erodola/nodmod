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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Sequence, TypeVar, cast

from .modsong import _ProTrackerSong, _PAL_CLOCK
from ._effect_helpers import _effect_helper
from ._sequences import _MultiSequenceMixin
from .playback import RULES
from . import _samplefile, _wav
from . import scaling as _scaling
from . import medsynth as _medsynth
from .medsynth import MEDSynth
from .effects import EffectInfo, decode_effect
from .song import (_check_cell_index, Song, _InvalidNote, _Padding, _PlaceholderPatterns, _frames_to_load, _planar_frames_to_load)
from .types import FileSource, FileTarget, Note, Pattern, Sample
from .views import CellView, EffectView, SampleView

# Imported here before the loader and writer moved into their mixin modules; still importable from here.
from . import _mmdc  # noqa: F401
from ._effect_helpers import _timing_kind  # noqa: F401
from .playback import cell_columns, ORDER_END, ORDER_SKIP, simulate as _playback_simulate, TimingSetup  # noqa: F401
from .song import _cut_sample_text, _encode_latin1, _user_stacklevel  # noqa: F401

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
# top of its bytes, it claims the memory they take: the most a block takes before its grid is built (see below;
# an MMDC block: at most as many notes as the bytes it stores as they are), _LOAD_SEQUENCE bytes for the play
# sequence and _LOAD_ORDER for each of its orders, and _LOAD_COMMAND for each command of the table, so that a
# small file naming one block or play sequence many times is refused.
# Every block, and every placeholder standing for one the file lacks (see _PlaceholderPatterns), loads into a
# pattern, and claims the most it takes (see _grids_claim): before its grid is built, at the block's own width,
# _LAZY_OBJECT bytes, _LAZY_ROW for each row, _LAZY_COLUMN for each channel holding notes and _LAZY_CELL for
# each note (measured: its object, about 600 to 2,000 bytes with a note, a table of about 240 bytes for each
# channel holding notes, and 120 to 150 bytes for each note, the cells sharing one string for each effect: see
# _cell_model; and once its cells are read row by row, as iter_cells, iter_effects and timing do, a list for
# each row, 56 to 120 bytes, with an entry of 64 for each note: see Pattern._rows_of_cells), at most as many
# notes as its cells, and for an MMDC block as the bytes it stores as they are (the others are zeros); or once
# its grid is built, as wide as the song's widest block, _GRID_OBJECT bytes, and _GRID_COLUMN for each of the
# song's channels and _GRID_CELL for each of its cells (measured: 90 to 115 bytes a cell). The patterns may claim
# at most 4 times the file's bytes and _LOAD_GRID_SLACK (96 MiB), and on top of that what the blocks' stored
# bytes earn: _GRID_EARN (73) bytes for each byte a block stores that no block before it does (its header and
# cells; an MMDC block's packed bytes), up to its own claim (see _grids_too_large). A full-width row claims
# 14,464 bytes (224 a cell) and stores 192 (MMD0) or 256, about 75 or 57 times as many: with the 4 times the
# file's bytes, 73 lets a block of 64 rows or more that stores every cell pay for its own grid, however large the
# file (such files take about 41 times their size in MMD0 and 31 from MMD1 on, 62 and 47 once read row by row),
# while the slack covers sparse and narrow blocks and placeholders: a small file of thousands of distinct tiny
# blocks next to one wide block, or of 250 placeholders next to one, is refused, and a file of 2,000 small blocks
# loads (2,000 4-track, 64-row MMDC blocks, packed empty, claim 67 MB).
_LOAD_FACTOR = 4
_LOAD_STORED_SLACK = 1 << 16
_LOAD_CUT_SLACK = 1 << 18
_LOAD_CUT_ENTRIES = 1024
_LOAD_SEQUENCE = 768                # a play sequence (about 700 bytes)
_LOAD_ORDER = 48                    # each of its orders (up to 46 bytes)
_LOAD_COMMAND = 64
_LOAD_GRID_SLACK = 96 << 20
_LAZY_OBJECT = 2048                 # a block loaded, before its grid is built (and its stored data)
_LAZY_ROW = 128                     # a row: its list of notes, once read row by row
_LAZY_COLUMN = 256                  # a channel holding notes: their table
_LAZY_CELL = 224                    # a note, and its entry in its row's list
_GRID_OBJECT = 2048                 # a pattern whose grid is built
_GRID_COLUMN = 160                  # a channel: its list of cells
_GRID_CELL = 120                    # a cell: its note
_GRID_EARN = 73                     # what each byte a block stores earns for the grids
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


def _lazy_memory(tracks: int, rows: int, cells: int | None = None) -> int:
    """The memory a block of ``tracks`` channels and ``rows`` rows claims before its grid is built (see
    ``_LOAD_GRID_SLACK``), holding at most ``cells`` cells that are not empty (None: all of them)."""
    cells = tracks * rows if cells is None else min(cells, tracks * rows)
    return _LAZY_OBJECT + _LAZY_ROW * rows + _LAZY_COLUMN * min(tracks, cells) + _LAZY_CELL * cells


def _built_memory(width: int, rows: int) -> int:
    """The memory a pattern of ``rows`` rows claims once its grid is built, ``width`` channels wide."""
    return _GRID_OBJECT + (_GRID_COLUMN + _GRID_CELL * rows) * width


def _block_memory(tracks: int, rows: int, cells: int | None = None) -> int:
    """The memory a block of ``tracks`` channels and ``rows`` rows read again claims (see ``_LOAD_SEQUENCE``),
    holding at most ``cells`` cells that are not empty (None: all of them): the most it takes before its grid is
    built."""
    return _lazy_memory(tracks, rows, cells)


def _grids_claim(blocks: list[tuple[int, int]], n_patterns: int, cells: Iterable[int | None] | None = None) -> int:
    """The memory the ``n_patterns`` patterns of a load claim (see ``_LOAD_GRID_SLACK``): ``blocks``, the tracks
    and rows of each block loaded from the file, holding at most ``cells`` cells that are not empty (None: all of
    them), each the most it takes before or once its grid is built; the others, placeholders of 64 rows, their
    grids. Each grid is as wide as the widest block."""
    width = max((tracks for tracks, _ in blocks), default=_DEFAULT_CHANNELS)
    return (sum(max(_lazy_memory(tracks, rows, held), _built_memory(width, rows))
                for (tracks, rows), held in zip(blocks, cells or itertools.repeat(None)))
            + _built_memory(width, _DEFAULT_ROWS) * (n_patterns - len(blocks)))


def _grids_too_large(size: int, blocks: list[tuple[int, int]], n_patterns: int,
                     stored: Callable[[], Iterable[tuple[int, int | None]]]) -> bool:
    """Whether the ``n_patterns`` patterns of a load of a file of ``size`` bytes claim more memory than it
    allows (see ``_LOAD_GRID_SLACK``). ``blocks`` as for ``_grids_claim``; ``stored()``: for each of them, the
    bytes it stores that no block before it does (0 for one whose bytes overlap those of a block before it),
    and how many of its cells may not be empty (None: all of them; an MMDC block: the bytes it stores as they
    are), asked for only when the patterns could claim more than the slack allows."""
    budget = _LOAD_FACTOR * size + _LOAD_GRID_SLACK
    if _grids_claim(blocks, n_patterns) <= budget:
        return False
    width = max((tracks for tracks, _ in blocks), default=_DEFAULT_CHANNELS)
    claimed = _built_memory(width, _DEFAULT_ROWS) * (n_patterns - len(blocks))
    earned = 0
    for (tracks, rows), (kept, cells) in zip(blocks, stored()):
        claim = max(_lazy_memory(tracks, rows, cells), _built_memory(width, rows))
        claimed += claim
        earned += min(_GRID_EARN * kept, claim)
    return claimed > budget + earned


def _grids_too_large_text(size: int) -> str:
    return (f"Not a valid OctaMED module: its blocks claim far more memory than the file's {size} bytes allow once "
            f"loaded (each block's grid as wide as the song's widest block, and placeholders for the blocks the "
            f"file lacks): more than {_LOAD_FACTOR} times its size plus {_LOAD_GRID_SLACK >> 20} MiB, and "
            f"{_GRID_EARN} bytes for each byte its blocks store.")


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
    """``(period, instrument, effect)`` as nodmod models a stored cell. The effect is interned: the cells of a
    loaded song share one string for each effect they hold (see ``_LOAD_GRID_SLACK``)."""
    return (names[note] if note <= 72 else '', instrument,
            sys.intern(f"{command:02X}{param:02X}") if command or param else '')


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


if TYPE_CHECKING:
    class _MEDSongBase(_MultiSequenceMixin, _ProTrackerSong, _PlaceholderPatterns):
        """What the mixins of :class:`MEDSong` see of it when type checked: its other bases, and the types of
        the attributes ``__init__`` declares."""
        _regions: dict[tuple, tuple[int, int]]
        _order_count: int | None
        _loaded_version: int | None
        _pseq_raw: dict[int, bytes]
        _pcmd_raw: dict[int, tuple[list, bytes]]
        _pseq_ptrs: Sequence[int]
        _loaded_play: tuple
        _exp_extra: dict[str, bytes]
        _mmdinfo: list[bytes]
        _track_pans: list[int]
        _unplayable: list[int]
else:
    _MEDSongBase = object


from ._med_timing import _MEDTimingMixin  # noqa: E402  (the mixins import the names above)
from ._med_load import _MEDLoaderMixin  # noqa: E402  (the mixins import the names above)
from ._med_save import _MEDWriterMixin  # noqa: E402  (the mixins import the names above)


class MEDSong(_MEDTimingMixin, _MEDLoaderMixin, _MEDWriterMixin, _MultiSequenceMixin, _ProTrackerSong,
              _PlaceholderPatterns):
    """An OctaMED module, MMD0 to MMD3 (``.med``). See the module docstring for how it differs from MOD.

    ``version`` is 0 (``MMD0``) to 3 (``MMD3``); new songs are MMD1. ``flags`` and
    ``flags2`` are the song's flags (the tempo mode among them, see
    :meth:`tempo_to_bpm`); ``med_tempo`` is the header's tempo value; ``play_transpose`` the
    semitones every note is moved by (-128 to 127).

    ``sequences`` are the song's play sequences (:class:`MEDSequence`; MMD0 and MMD1 songs
    have one) and ``sections`` the play sequences the song plays, in turn, by index (MMD0 and
    MMD1: ``[0]``). ``pattern_seq`` is the selected play sequence's (see :meth:`select_sequence`);
    timing plays the sections, whichever is selected. :meth:`add_sequence` (MMD2 and MMD3; ``copy_of``
    copies the orders and commands) adds a play sequence that plays once a section names it, and
    :meth:`remove_sequence` renumbers the sections. Play sequence names (MMD2 and MMD3) hold at most 32
    Latin-1 characters.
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
        speed = self._check_range("speed", speed, 1, 32)
        self._speed = speed
        self._on_mutation()

    def _tempo_value(self, bpm: float, lowest: int = 1) -> int:
        """The tempo value (``lowest``-240) whose tempo is the nearest to ``bpm`` in this song's mode."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float, numbers.Real)) or not bpm > 0 or not math.isfinite(bpm):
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
        bpm = self._check_range("tempo", bpm, 1, self.MAX_TEMPO)
        value = self._tempo_value(bpm, 3)
        return self._write_named_effect(sequence_idx, channel, row, 'tempo', value, if_occupied=if_occupied)

    set_bpm = set_tempo

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """After this row, continue at row ``row_target`` of the next block: ``1Dxx`` (the row in hex, 0-255).
        MMD0 cells store only ``0F00`` (row 0)."""
        row_target = self._check_range("pattern break row", row_target, 0, 255)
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
        volume = self._check_range("volume", volume, 0, 64)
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

    def _check_can_add_sequence(self) -> None:
        if self.version < 2:
            raise ValueError(f"MMD{self.version} songs have one play sequence; set version = 2 (MMD2) or 3 "
                             "for more.")

    def _check_can_name_sequence(self, name: str) -> None:
        if self.version < 2 and name:
            raise ValueError(f"MMD{self.version} play sequences have no name; set version = 2 (MMD2) or 3 to "
                             "name them.")

    def _check_sequence_name(self, name: str) -> None:
        super()._check_sequence_name(name)
        if '\x00' in name:
            raise ValueError(f"Invalid play sequence name {name!r}: OctaMED names hold no NULs.")

    def _sequence_removed(self, index: int) -> None:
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
        if isinstance(n, bool) or not isinstance(n, (int, numbers.Integral)) or not 1 <= n <= top:
            raise ValueError(f"Invalid channel count {n!r} (MMD{self.version} blocks have 1-{top} tracks).")

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every block (MMD0: up to 16 in all; MMD1: 64)."""
        if isinstance(count, bool) or not isinstance(count, (int, numbers.Integral)) or count <= 0:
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
        if isinstance(channel, bool) or not isinstance(channel, (int, numbers.Integral)):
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
        if isinstance(n_rows, bool) or not isinstance(n_rows, (int, numbers.Integral)) or not 1 <= n_rows <= top:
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
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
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
        volume = self._check_range("volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = volume

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        """Set a sample's finetune: 0-15, as in MOD (8-15 are -8 to -1)."""
        finetune = self._check_range("finetune", finetune, 0, 15)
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
        transpose = self._check_range("transpose", transpose, -128, 127)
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

    _TIMING_RULES = dataclasses.replace(RULES['it'], loop_target_reset=False, exclusive_loops=True, jump_during_loop=False,
                                        loop_cancels_jump=False, reset_loops_on_jump=True,
                                        loop_skips_delayed_row=True, max_tempo=MAX_TEMPO)
