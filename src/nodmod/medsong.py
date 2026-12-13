"""OctaMED modules, MMD0 and MMD1 (``.med``, ``.mmd0``, ``.mmd1``): load, edit, save, and time them.

MED and OctaMED (Amiga, 1989-1996) write modules signed ``MMD0`` (MED 3,
OctaMED 1-4) and ``MMD1`` (OctaMED Professional 3-4): a header of pointers to
a song structure, an array of blocks (patterns), an array of instruments and an
optional expansion structure (instrument names and extra settings, the song
name, an annotation). ``MEDSong`` shares MOD's cells, samples and editing API
(not ``MODSong`` itself). What differs:

- Blocks have their own row count (``MMD0``: 1-256; ``MMD1``: 1-3200) and track
  count (``MMD0``: up to 16; ``MMD1``: up to 64). The song has as many channels
  as its widest block; narrower blocks keep their own count while their extra
  channels stay empty.
- Notes run from ``C-4`` (MED's 1, the lowest note of its first octave) to
  ``D-9`` in ``MMD0`` (63) and ``B-9`` in ``MMD1`` (72). Cells name instruments
  1-63.
- Effects are four hex digits, a command byte and a parameter byte
  (``decode_effect(..., 'med')`` names them). ``MMD0`` cells store commands
  ``00``-``0F``; ``MMD1`` cells a whole byte. ``09xx`` sets the speed (1-32
  ticks per row), ``0Fxx`` the tempo (``0F01``-``0FF0``; ``0F00`` breaks to the
  next block, ``0FF1``-``0FFF`` are note commands), ``0Bxx`` jumps, ``1Dxx``
  breaks to a row (in hex), ``16xx`` loops, ``1Exx`` repeats the row.
  ``0Cxx`` sets the volume in decimal digits (``0C64`` is 64) unless the
  song's hexadecimal-volume flag is set.
- Tempos are not BPM. The header's tempo and ``0Fxx`` follow the song's
  tempo mode: by default a value above 10 plays at ``value / 0.264`` BPM and
  1-10 are SoundTracker-compatible speeds (``733.8 / value`` BPM); in BPM mode
  (``flags2 & 0x20``) a value plays at ``value * rows_per_beat / 4`` BPM (values
  below 7: 111.5); in 8-channel mode (``flags & 0x40``) 1-10 pick a tempo from
  179 down to 99 BPM. A ``0Fxx`` command plays its tempo rounded to the whole
  BPM (``0F01`` and ``0F02`` play at 112). See :meth:`MEDSong.tempo_to_bpm`.
- Up to 63 instruments, 8-bit samples (``MEDSample``): a volume (0-64), a
  transpose, a finetune, loops in words (or in bytes, when the file's
  instrument extension holds them). Multi-octave IFF instruments keep all their
  octaves in ``waveform``. Synthetic and hybrid instruments, and samples stored
  in other ways (16-bit, stereo, packed), are kept as stored: ``waveform`` is
  empty and :attr:`MEDSample.is_opaque` is True.

Unchanged files save back byte for byte. Edits that keep the size of every
stored structure are written in place, keeping everything nodmod does not read
(gaps, MIDI data, other songs of a multi-song file); other edits store the
file anew, without what nodmod cannot place again (with a warning).
"""

from __future__ import annotations

import array
import copy
import dataclasses
import math
import struct
import warnings
from typing import Any, Callable, Iterable, cast

from .modsong import _ProTrackerSong, _PAL_CLOCK
from ._effect_helpers import _effect_helper
from .playback import TimingSetup, cell_columns
from . import scaling as _scaling
from .effects import EffectInfo, decode_effect
from .song import Song, _InvalidNote, _PlaceholderPatterns, _encode_latin1, _frames_to_load, _cut_sample_text, _user_stacklevel
from .types import FileSource, FileTarget, Note, Pattern, Sample

__all__ = ['MEDNote', 'MEDSample', 'MEDSong', 'med_header_problem']

_HEADER_SIZE = 52
_SONG_SIZE = 788                    # 63 sample entries of 8 bytes, then the song's own fields
_ENTRY_SIZE = 8
_EXP_SIZE = 80
_BLOCK_INFO_SIZE = 36
_INSTR_HEADER_SIZE = 6
_SYNTH_HEADER_SIZE = 278            # the instrument header and the synth tables, before the waveform pointers
_SLOTS = 63
_NOTE_BASE = 47                     # stored note n is note index n + 47: 1 is C-4
_MAX_NOTE = (63, 72)                # MMD0: D-9 (6 bits); MMD1: B-9
_MAX_TRACKS = (16, 64)
_MAX_ROWS = (256, 3200)
_MAX_LOADED_TRACKS = 64             # blocks with more tracks cannot be played: kept as stored
_MAX_LOADED_ROWS = 4096
_MAX_ORDERS = 256
_RGB_SIZE = 16                      # 8 colours
_NOTATION_SIZE = 108
_DEFAULT_TEMPO = 33                 # 125 BPM
_DEFAULT_SPEED = 6
_NEW_EXT_SIZE = 18                  # instrument extension entries new files store (with loops in bytes)
_NEW_INFO_SIZE = 42                 # instrument info entries: a 40-character name (and 2 bytes)
_MAX_ENTRY_SIZE = 64                # extension and info entry bytes a new file keeps
_EIGHT_CHANNEL_TEMPOS = (179, 164, 152, 141, 131, 123, 116, 110, 104, 99)

# Song flags (``flags``) and ``flags2``.
FLAG_VOLHEX = 0x10
FLAG_8CHANNEL = 0x40
FLAG2_BEAT_MASK = 0x1F
FLAG2_BPM = 0x20
FLAG2_MIX = 0x80

# Instrument types (the instrument header's ``type``).
TYPE_HYBRID = -2
TYPE_SYNTH = -1
TYPE_SAMPLE = 0
_OCTAVE_PARTS = {1: 5, 2: 3, 3: 2, 4: 4, 5: 6, 6: 7}   # IFF multi-octave instruments: parts per type
_PLAIN_TYPES = frozenset({0, 1, 2, 3, 4, 5, 6, 7})     # 7: an external sample stored as a plain one

# Instrument extension flags.
_EXT_LOOP = 0x01

# Expansion structure: pointers (offset -> name).
_EXP_POINTERS = {0: 'nextmod', 4: 'iext', 12: 'anno', 20: 'iinfo', 32: 'rgb', 40: 'ninfo', 44: 'songname',
                 52: 'dumps', 56: 'mmdinfo', 60: 'rexx', 64: 'cmd3x', 68: 'trackinfo', 72: 'effectinfo'}
_EXP_DROPPED = {'nextmod': "the file's other songs", 'dumps': "MIDI dumps", 'rexx': "ARexx commands",
                'cmd3x': "MIDI command 3x settings", 'trackinfo': "track names", 'effectinfo': "effect groups"}


def _note_name(value: int) -> str:
    index = value + _NOTE_BASE
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


_NOTE_NAMES = [''] + [_note_name(value) for value in range(1, 73)]
_NOTE_VALUES = {name: value for value, name in enumerate(_NOTE_NAMES) if name}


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


def _cell_model(note: int, instrument: int, command: int, param: int) -> tuple[str, int, str]:
    """``(period, instrument, effect)`` as nodmod models a stored cell."""
    return (_NOTE_NAMES[note] if note <= 72 else '', instrument,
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


class MEDNote(Note):
    """An OctaMED cell: a note, an instrument and a four-digit effect (``C-5 01 0906``)."""

    __slots__ = ()

    def __repr__(self):
        period = self.period or '---'
        sample = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        return f"{period} {sample} {self.effect or '----'}"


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
      instrument.
    - ``is_opaque``: an instrument kept as stored (synthetic, hybrid, or a
      sample stored in a way nodmod does not decode); its ``waveform`` is
      empty. Giving it a waveform makes it a plain sample.
    """

    def __init__(self):
        super().__init__()
        self.transpose = 0
        self.hold = 0
        self.decay = 0
        self.default_pitch = 0
        self.midi_channel = 0
        self.midi_preset = 0
        self.instrument_type = TYPE_SAMPLE

    @property
    def is_opaque(self) -> bool:
        """Whether the instrument is kept as stored (synthetic, hybrid, or not decoded): see the class docstring."""
        return self.__dict__.get('_med_opaque') is not None and self._frame_count() == 0

    def _set_waveform(self, value) -> None:
        Sample.waveform.fset(self, value)
        if len(value):
            self._data_given()

    waveform = property(Sample.waveform.fget, _set_waveform, doc=Sample.waveform.__doc__)

    def _data_given(self) -> None:
        """The instrument got sample data: one kept as stored becomes a plain sample, and a multi-octave one
        whose data no longer splits into its octaves a one-octave sample."""
        if self.__dict__.pop('_med_opaque', None) is not None or self.instrument_type not in _PLAIN_TYPES:
            self.instrument_type = TYPE_SAMPLE
        parts = _OCTAVE_PARTS.get(self.instrument_type)
        if parts and self._frame_count() % ((1 << parts) - 1):
            self.instrument_type = TYPE_SAMPLE


class _MEDVolumes(_scaling._Volumes):
    """``scale_volume`` for MED: ``0Cxx`` sets the volume (in decimal digits unless the song's
    hexadecimal-volume flag is set); ``0Axy`` / ``0Dxy`` slide it, and so do ``05xy`` / ``06xy`` (with a
    tone portamento or a vibrato); ``1Axx`` / ``1Bxx`` slide it once per row (by at most 15)."""

    def explicit(self, note) -> list[tuple[str, int]]:
        effect = note.effect
        if len(effect) == 4 and effect[:2] == '0C' and _is_hex(effect):
            value = cast(MEDSong, self.song)._volume_of(int(effect[2:], 16))
            return [('effect', value)] if value is not None else []
        return []

    def write(self, note, where: str, value: int) -> None:
        note.effect = cast(MEDSong, self.song)._volume_effect(value)

    def slides(self, note, factor):
        effect = note.effect
        if len(effect) != 4 or effect[:2] not in ('05', '06', '0A', '0D', '1A', '1B') or not _is_hex(effect):
            return []
        command, param = effect[:2], int(effect[2:], 16)
        if factor == 1:
            new = effect
        elif command in ('05', '06', '0A', '0D'):
            new = f"{command}{_scaling.scale_slide_arg(param, factor, False):02X}"
        else:
            new = f"{command}{_scaling.scale_rate(min(param, 15), factor):02X}" if param else effect
        return [lambda: setattr(note, 'effect', new)] if new != effect else [lambda: None]


def _set_tempo(bpm: int) -> tuple[str, int]:
    """MED's tempo commands set the tempo they name (see :meth:`MEDSong._played_rows`)."""
    return 'set', bpm


class MEDSong(_ProTrackerSong, _PlaceholderPatterns):
    """An OctaMED module, MMD0 or MMD1 (``.med``). See the module docstring for how it differs from MOD.

    ``version`` is 0 (``MMD0``) or 1 (``MMD1``); new songs are MMD1. ``flags`` and
    ``flags2`` are the song's flags (the tempo mode among them, see
    :meth:`tempo_to_bpm`); ``med_tempo`` is the header's tempo value; ``play_transpose`` the
    semitones every note is moved by (-128 to 127).
    """

    _FORMAT_NAME = 'MED'   # in error messages
    _NOTE_OCTAVES = (4, 9)
    _EFFECT_EXAMPLE = '0906'
    _CELL_INSTRUMENT_MAX = _SLOTS
    _SAMPLE_CLASS = MEDSample
    _NOTE_CLASS = MEDNote
    SAMPLES = _SLOTS
    MAX_SAMPLE_BYTES = 0x7FFFFFFF
    MAX_CHANNELS = 64
    MAX_PATTERNS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = _MAX_ORDERS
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
        self._n_slots = 0                 # the song's instrument count, as stored
        self._ext_size = _NEW_EXT_SIZE
        self._info_size = _NEW_INFO_SIZE
        self._ext_count = 0
        self._info_count = 0
        self._exp_extra: dict[str, bytes] = {}    # rgb, ninfo: kept as stored
        self._mmdinfo: list[bytes] = []          # the MMDInfo chain, as stored
        self._track_vols = [64] * 16             # MMD0/MMD1: the first 16 tracks' volumes (1-64), as stored
        self._unplayable: list[int] = []         # blocks loaded that cannot be played (skipped)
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

    def _tracker_text(self) -> str:
        return f"MMD{self.version}"

    def copy(self) -> 'MEDSong':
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
        tempo mode (see :meth:`tempo_to_bpm`; the command plays it rounded to the whole BPM)."""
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
        hexadecimal-volume flag (``flags & 0x10``) is set."""
        self._check_range("volume", volume, 0, 64)
        name = 'hex_volume' if self.flags & FLAG_VOLHEX else 'volume'
        return self._write_named_effect(sequence_idx, channel, row, name, volume, if_occupied=if_occupied)

    def _volume_of(self, param: int) -> int | None:
        """The volume a ``0Cxx`` parameter sets, or None. In decimal digits a digit past 9 counts as
        its value (``0C4A``: 50), and ``0C99`` and above set none."""
        if self.flags & FLAG_VOLHEX:
            return min(param & 0x7F, 64)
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

    def iter_effects(self, *args, **kwargs):
        """See :meth:`Song.iter_effects`; ``0Cxx`` decodes as :meth:`decode_effect` does."""
        for view in super().iter_effects(*args, **kwargs):
            yield self._hex_volume(view) if view.command == '0C' else view

    def _volume_effect(self, volume: int) -> str:
        return f"0C{volume:02X}" if self.flags & FLAG_VOLHEX else f"0C{volume:02d}"

    def scale_tempo(self, factor: float) -> list[str]:
        """Play the whole song ``factor`` times as fast: the header's tempo value and every ``0Fxx`` tempo
        become the values that play nearest to their tempo times ``factor`` (see :meth:`tempo_to_bpm`).
        Speeds are not changed.

        A tempo is scaled from the tempo it plays at (a ``0Fxx`` past 255 BPM that plays at 255, see
        :meth:`_played_rows`, from 255). ``factor`` 1 changes nothing.

        :return: Notes on what did not scale exactly (MED tempo values are steps).
        :raises ValueError: A tempo would leave the tempos the song's tempo mode plays (for ``0Fxx``, at
            most 1000 BPM; the song is not changed).
        """
        factor = _scaling.check_factor(factor, "tempo", allow_zero=False)
        if factor == 1:
            return []
        before = self.get_song_duration()
        errors: list[str] = []
        edits: list[tuple[Pattern, int, int, str]] = []
        commands = [min(_command_bpm(value, self.flags, self.flags2), self.MAX_TEMPO) for value in range(3, 241)]
        low, high = min(commands), max(commands)
        for p_idx, pat in enumerate(self.patterns):
            columns: dict[int, dict[int, Note]] = {}
            for ch, row, note in pat._cells_by_channel():
                columns.setdefault(ch, {})[row] = note
            for ch, column in columns.items():
                for row, note in column.items():
                    played = self._command_tempo(pat, column, row, note.effect)
                    if played is None:
                        continue
                    bpm = played * factor
                    if not low - 0.5 <= bpm <= high + 0.5:
                        errors.append(f"pattern {p_idx} row {row} channel {ch}: tempo {note.effect.upper()} "
                                      f"would play at {bpm:.1f} BPM (tempo commands play {low}-{high})")
                        continue
                    edits.append((pat, ch, row, f"0F{self._tempo_value(bpm, 3):02X}"))
        header = self.default_tempo * factor
        tempos = [self.tempo_to_bpm(value) for value in range(1, 241)]
        if not min(tempos) * 0.99 <= header <= max(tempos) * 1.01:
            errors.append(f"the starting tempo would be {header:.1f} BPM (this tempo mode plays "
                          f"{min(tempos):.1f}-{max(tempos):.1f})")
        if errors:
            more = f"; and {len(errors) - 5} more" if len(errors) > 5 else ""
            raise ValueError(f"Cannot scale the tempo by {factor:g}: " + "; ".join(errors[:5]) + more + ".")
        for pat in {id(pat): pat for pat, _, _, _ in edits}.values():
            pat._build_grid_for_edit()
        for pat, ch, row, effect in edits:
            pat.data[ch][row].effect = effect
        self.med_tempo = self._tempo_value(header)
        self._on_mutation()
        after = self.get_song_duration()
        notes = []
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

    def _canonical_note(self, period: object) -> str:
        note = super()._canonical_note(period)
        if note and note not in _NOTE_VALUES:
            raise ValueError(f"Invalid MED note {period!r} (OctaMED notes are C-4 to B-9).")
        if note and _NOTE_VALUES[note] > _MAX_NOTE[self.version]:
            raise ValueError(f"Invalid MMD0 note {period!r} (MMD0 notes are C-4 to D-9).")
        return note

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
        for pat in self.patterns:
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
        if channel < len(self._track_vols):          # the tracks after it move down, with their volumes
            del self._track_vols[channel]
            self._track_vols.append(64)
        for pat in self.patterns:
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
        tempo past 255 BPM on the row above stays too (see :meth:`_played_rows`): without it, that tempo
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
                kept.append(MEDNote(effect=effect))
            pat.data[channel] = kept
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        vols = self._track_vols
        a = vols[ch1] if ch1 < len(vols) else 64
        b = vols[ch2] if ch2 < len(vols) else 64
        if ch1 < len(vols):
            vols[ch1] = b
        if ch2 < len(vols):
            vols[ch2] = a

    def _patterns_renumbered(self, mapping: dict[int, int]) -> None:
        super()._patterns_renumbered(mapping)
        self._unplayable = [mapping[idx] for idx in getattr(self, '_unplayable', ()) if idx in mapping]

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (MMD0: 1-16; MMD1: 1-64)."""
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
        pat.n_rows = n_rows
        self._own_pattern(pat)                    # a resized placeholder is saved, with its rows
        self._on_mutation()

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        try:
            self._check_rows(pat.n_rows)
        except ValueError as exc:
            raise ValueError(f"Source pattern {src_pattern_idx}: {exc}") from None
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
                 effect: str | None = None):
        """Write a note (see :meth:`Song.set_note`): ``C-4`` to ``B-9`` (MMD0: ``D-9``), an instrument
        0-63 and a four-digit effect."""
        super().set_note(sequence_idx, channel, row, sample_idx, period, effect)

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

    def iter_samples(self, *, include_empty: bool = True):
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
        # Instruments kept as stored differ by their stored bytes.
        fields['opaque_instruments'] = [smp._med_opaque if smp.is_opaque else None for smp in self.samples]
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
        """See :meth:`MODSong.copy_sample_from` (synthetic and hybrid instruments are copied as stored)."""
        self._check_same_format(src, 'copy_sample_from')
        src._check_sample_idx(src_sample_idx, 'source ')
        idx = super().copy_sample_from(src, src_sample_idx, self._free_slot() if dst_sample_idx is None
                                       else dst_sample_idx)
        if src is not self:              # what the other file stores says nothing of this one's slot
            for name in ('_med_fields', '_med_slot'):
                self.samples[idx - 1].__dict__.pop(name, None)
        return idx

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
                columns[ch] = {row: note for row, note in enumerate(pat.data[ch]) if note.effect}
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

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (see :meth:`_played_rows` for the commands).

        Loops are per channel; a loop does not start while another channel's loop runs; a jump
        or break is not taken on a row whose loop jumps back; jumping to another order ends the
        running loops; a loop jumping back from a repeated row continues one row after its start.
        Orders naming a block the file does not store are skipped; the song restarts at its first order.
        """
        played: dict[int, list] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, Any]]:
            rows = played.get(id(pat))
            if rows is None:
                rows = played[id(pat)] = self._played_rows(pat)
            return rows[row]

        patterns = [pat if self._pattern_is_stored(pat) else None for pat in self.patterns]
        return TimingSetup(family='it', orders=list(self.pattern_seq), patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.default_speed,
                           tempo=self.default_tempo, restart=0,
                           reset_loops_on_jump=True, loop_skips_delayed_row=True, max_tempo=self.MAX_TEMPO,
                           loop_rules=(False, True, False, False), tempo_command=_set_tempo)

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load an OctaMED module (MMD0 or MMD1).

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded).

        :raises NotImplementedError: Not an MMD0 or MMD1 module (MMD2 and MMD3 files are recognized
            and refused), or one too damaged to read.
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        self._load_data(self._read_module(fname))
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist = named[0]
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        if data[:4] == b'MMDC':
            raise NotImplementedError("OctaMED modules packed with MMDC are not supported; nodmod loads MMD0 and "
                                      "MMD1.")
        problem = med_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not an OctaMED module: {problem}.")
        version = data[3] - 0x30
        if version > 1:
            raise NotImplementedError(f"MMD{version} modules (OctaMED Professional 5 and later, OctaMED "
                                      "SoundStudio) are not supported yet; nodmod loads MMD0 and MMD1.")
        song_at = struct.unpack_from('>I', data, 8)[0]
        n_blocks, n_orders = struct.unpack_from('>HH', data, song_at + 504)
        n_slots = data[song_at + 787]
        if n_slots > _SLOTS:
            raise NotImplementedError(f"Not a valid OctaMED module: {n_slots} instruments (at most {_SLOTS}).")
        if n_blocks > 0x7FFF or n_orders > _MAX_ORDERS:
            raise NotImplementedError(f"Not a valid OctaMED module: {n_blocks} blocks and {n_orders} orders.")
        self._on_mutation()
        self.load_warnings = []
        self.artist = ''
        self.version = version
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
        self._track_vols = list(song[770:786])
        self._n_slots = n_slots
        self._order_count = n_orders
        self.pattern_seq = list(song[508:508 + n_orders])
        self._load_exp(data)
        self._load_blocks(data, struct.unpack_from('>I', data, 16)[0], n_blocks)
        self._load_samples(data, struct.unpack_from('>I', data, 24)[0])
        extra = data[51] if struct.unpack_from('>I', data, 32)[0] else 0
        if extra or self._exp_pointer('nextmod'):
            self.load_warnings.append(f"The file holds {max(extra, 1)} more song(s); nodmod loads the first. The "
                                      "others are kept while the file is saved in place.")
        self._update_n_actual_samples()
        self._on_mutation()

    def _region(self, key: tuple, at: int, length: int) -> bytes:
        """Record where a structure lies (cut at the end of the file) and return its bytes."""
        data = self._image
        kept = max(0, min(length, len(data) - at))
        self._regions[key] = (at, kept)
        return data[at:at + kept]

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
        width, head = (3, 2) if version == 0 else (4, 8)
        self._block_ptrs = self._read_pointers(('blockarr',), array_at, n_blocks)
        self._unplayable = []
        stored: dict[int, Pattern] = {}
        high_notes = 0
        for idx, at in enumerate(self._block_ptrs):
            if not at:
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
                self.load_warnings.append(f"Block {idx} ({tracks} tracks, {rows} rows) cannot be played; it is kept "
                                          "as stored while the file is saved in place.")
                self._unplayable.append(idx)
                continue
            size = tracks * rows * width
            body = self._region(('block', idx), at, head + size)[head:]
            cut = len(body) < size
            if cut:
                self.load_warnings.append(f"Block {idx} is cut short by the end of the file; its missing rows are "
                                          "empty.")
                body += bytes(size - len(body))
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
                    period, instrument, effect = _cell_model(note, instrument, command, param)
                    if period or instrument or effect:
                        cells.setdefault(ch, {})[row] = MEDNote(instrument, period, effect)
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            pat = Pattern._from_cells(rows, tracks, MEDNote, cells)
            pat._med_raw = (rows, tracks, body)
            pat._med_width = width
            pat._med_tracks = tracks
            pat._med_cut = cut
            if version == 1:
                self._load_block_info(pat, idx, info, rows)
            stored[idx] = pat
        if high_notes:
            self.load_warnings.append(f"{high_notes} cell(s) hold notes past B-9 (MED notes 73-127): they load "
                                      "without a note, and are saved as stored while unchanged.")
        self._n_channels = max([pat.n_channels for pat in stored.values()] or [self.CHANNELS])
        top = max([len(self._block_ptrs) - 1, *self.pattern_seq], default=0)
        self.patterns = []
        for idx in range(top + 1):
            pat = stored.get(idx) or self._new_pattern(self.ROWS)
            if idx not in stored:
                pat._med_missing = True
            pat.n_channels = self._n_channels    # (a grid not built yet gets empty channels when it is)
            self.patterns.append(pat)

    def _read_pointers(self, key: tuple, at: int, count: int) -> list[int]:
        """``count`` pointers of an array at ``at`` (0 for those past the end of the file)."""
        if not at or not count:
            return [0] * count
        raw = self._region(key, at, 4 * count).ljust(4 * count, b'\x00')
        return list(struct.unpack(f'>{count}I', raw))

    def _load_block_info(self, pat: Pattern, idx: int, info: int, rows: int) -> None:
        """An MMD1 block's extra information (highlighted rows, name), kept as stored."""
        pat._med_info = None
        if not info:
            return
        if not self._pointer_ok(info, _BLOCK_INFO_SIZE):
            self.load_warnings.append(f"Block {idx}'s information (at {info}) is not in the file; it is ignored.")
            return
        raw = self._region(('binfo', idx), info, _BLOCK_INFO_SIZE)
        pat._med_info = raw
        mask, name, name_len = struct.unpack_from('>III', raw)
        if mask and self._pointer_ok(mask):
            pat._med_hlmask = self._region(('hlmask', idx), mask, (rows + 31) // 32 * 4)
        if name and name_len and self._pointer_ok(name):
            pat._med_name = self._region(('bname', idx), name, name_len)

    def _load_samples(self, data: bytes, array_at: int) -> None:
        song = self._song_raw
        ptrs = self._read_pointers(('smplarr',), array_at, self._n_slots)
        self._sample_ptrs = ptrs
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
                length = self._load_instrument(smp, slot, at)
            loop = self._stored_loop(entry, ext, length)
            smp.repeat_point, smp.repeat_len = loop
            smp._med_loop = loop
            smp._med_fields = self._sample_fields(smp)
            smp._med_slot = slot

    def _load_instrument(self, smp: MEDSample, slot: int, at: int) -> int:
        """Read one instrument into ``smp``; return its sample length (0 for one kept as stored)."""
        data = self._image
        if not self._pointer_ok(at, _INSTR_HEADER_SIZE):
            self.load_warnings.append(f"Instrument {slot + 1} is not in the file (at {at}); it is empty.")
            return 0
        length, kind = struct.unpack_from('>Ih', data, at)
        smp.instrument_type = smp._med_kind = kind
        if kind in _PLAIN_TYPES:
            frames = _frames_to_load(length, len(data) - at - _INSTR_HEADER_SIZE, 1)
            raw = self._region(('instr', slot), at, _INSTR_HEADER_SIZE + length)
            body = raw[_INSTR_HEADER_SIZE:_INSTR_HEADER_SIZE + frames]
            if frames < length:
                self.load_warnings.append(_cut_sample_text(f"Instrument {slot + 1}", length, frames))
            elif len(body) < length:
                self.load_warnings.append(f"Instrument {slot + 1} is cut short by the end of the file; the missing "
                                          "part is silent.")
            body = body.ljust(frames, b'\x00')
            # Decoded when first read (see Sample.waveform): scans and saves do not read it.
            smp._pending = (_decode_pcm, (body,), len(body))
            smp._med_body = body
            smp._med_instr = raw
            return len(body)
        # The part the end of the file cuts off is kept as zeros; but a damaged length cannot claim
        # gigabytes: past 256 KiB, only what the file holds is kept, and the instrument is kept only
        # while the file is saved in place (its stored length claims more).
        full = self._instrument_extent(at, length, kind)
        extent = _frames_to_load(full, len(data) - at, 1)
        smp._med_opaque = self._region(('instr', slot), at, extent)
        smp._med_extent = extent
        smp._med_capped = extent < full
        smp._med_instr = smp._med_opaque
        what = {TYPE_SYNTH: 'a synthetic instrument', TYPE_HYBRID: 'a hybrid instrument'}.get(
            kind, f"stored as type {kind:#x} (16-bit, stereo or packed)")
        self.load_warnings.append(f"Instrument {slot + 1} is {what}: it is kept as stored (no waveform).")
        return 0

    def _instrument_extent(self, at: int, length: int, kind: int) -> int:
        """How many bytes an instrument nodmod keeps as stored takes (its header, tables and waveforms)."""
        data = self._image
        if kind >= 0:
            return _INSTR_HEADER_SIZE + length * (2 if kind & 0x20 else 1)
        if not self._pointer_ok(at, _SYNTH_HEADER_SIZE):
            return _SYNTH_HEADER_SIZE
        count = struct.unpack_from('>H', data, at + 20)[0]
        count = count if count <= 64 else 0
        end = _SYNTH_HEADER_SIZE + 4 * count
        if not self._pointer_ok(at, end):
            return end
        for k, offset in enumerate(struct.unpack_from(f'>{count}I', data, at + _SYNTH_HEADER_SIZE)):
            where = at + offset
            hybrid_sample = kind == TYPE_HYBRID and k == 0       # an instrument header; else a waveform's length
            if offset < _SYNTH_HEADER_SIZE or not self._pointer_ok(where, 6 if hybrid_sample else 2):
                continue
            if hybrid_sample:
                end = max(end, offset + _INSTR_HEADER_SIZE + struct.unpack_from('>I', data, where)[0])
            else:
                end = max(end, offset + 2 + 2 * struct.unpack_from('>H', data, where)[0])
        return end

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
        """Save the song as an OctaMED module (MMD0 or MMD1, as ``version`` says).

        Unchanged parts keep their stored bytes. While every structure keeps its
        size, the edits are written in place and the rest of the file is kept as
        it is; otherwise the file is stored anew, without the parts nodmod cannot
        place again (other songs of a multi-song file, MIDI dumps, ARexx and
        MIDI command settings, command pages), with a warning for each.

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
        self._write_module(fname, self._build())
        if verbose:
            print('done.')

    def _check_save(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version not in (0, 1):
            raise ValueError(f"Invalid version {self.version!r} (0 for MMD0, 1 for MMD1).")
        seq = list(self.pattern_seq)
        if len(seq) > _MAX_ORDERS:
            raise ValueError(f"OctaMED order lists hold at most {_MAX_ORDERS} orders ({len(seq)} given).")
        if any(isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= 255 for p in seq):
            raise ValueError("OctaMED orders name blocks 0-255.")
        self._check_range("tempo value", self.med_tempo, 0, 0xFFFF)     # (0 plays as the lowest tempo)
        self._check_range("speed", self._speed, 0, 255)                 # (0 plays as 1)
        self._check_range("flags", self.flags, 0, 255)
        self._check_range("flags2", self.flags2, 0, 255)
        self._check_range("play transpose", self.play_transpose, -128, 127)
        width = 3 if self.version == 0 else 4
        if self.n_channels > _MAX_TRACKS[self.version] and any(
                self._stored_tracks(pat) > max(_MAX_TRACKS[self.version], getattr(pat, '_med_tracks', 0)
                                               if getattr(pat, '_med_width', 0) == width else 0)
                for pat in self.patterns if self._pattern_is_stored(pat)):    # (blocks loaded so keep theirs)
            raise ValueError(f"MMD{self.version} blocks have at most {_MAX_TRACKS[self.version]} tracks.")
        for idx, pat in enumerate(self.patterns):
            loaded = getattr(pat, '_med_raw', None)
            if loaded is not None and loaded[0] == pat.n_rows and getattr(pat, '_med_width', 0) == width:
                continue                       # loaded so (up to 4096 rows): kept
            if pat.n_rows > _MAX_ROWS[self.version] and self._pattern_is_stored(pat):
                raise ValueError(f"Pattern {idx}: MMD{self.version} blocks have at most {_MAX_ROWS[self.version]} "
                                 f"rows ({pat.n_rows}).")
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
            if smp.is_opaque and kind != getattr(smp, '_med_kind', kind):
                raise ValueError(f"{where}the type of an instrument kept as stored cannot change (it is "
                                 f"{smp._med_kind}); give it a waveform to make it a sample.")
            parts = _OCTAVE_PARTS.get(kind)
            if frames and (kind not in _PLAIN_TYPES or (parts and frames % ((1 << parts) - 1))):
                raise ValueError(f"{where}instrument type {kind} does not hold a sample of {frames} bytes (0 holds "
                                 "any; 1-6 multi-octave data that splits into its octaves).")
            if frames > self.MAX_SAMPLE_BYTES:
                raise ValueError(f"{where}{frames} bytes long (at most {self.MAX_SAMPLE_BYTES}).")
            if not frames or _loaded_body(smp) is not None:
                continue                     # (8-bit data as loaded, not decoded yet: nothing to check)
            if getattr(smp.waveform, 'typecode', 'b') != 'b':
                raise ValueError(f"{where}OctaMED samples are 8-bit.")
            if not isinstance(smp.waveform, array.array):
                try:
                    array.array('b', smp.waveform)
                except (OverflowError, TypeError) as exc:
                    raise ValueError(f"{where}8-bit sample values are integers from -128 to 127 ({exc}).") from None

    # A save plan: every structure to store, in the order a new file holds them, as
    # ``key -> (size, build(place, inplace), size in place)``. ``place`` maps keys to offsets;
    # ``inplace`` is True when the structures go where the loaded file has them (the size in
    # place differs only for a structure the end of the file cuts short, kept as it is).

    def _build(self) -> bytes:
        """The module's bytes: the loaded file with the changed structures written in place when they all
        keep their size, else a new file."""
        self._check_save()
        plan = self._plan()
        regions = self._regions
        if self._image and set(plan) == set(regions) and all(plan[key][2] == regions[key][1] for key in plan):
            out = bytearray(self._image)
            place = {key: at for key, (at, _) in regions.items()}
            blobs = {key: build(place, True) for key, (_, build, _) in plan.items()}
            for key, blob in blobs.items():
                at = place[key]
                if out[at:at + len(blob)] != blob:
                    out[at:at + len(blob)] = blob
            # Structures that overlap in the file must agree; else the file is stored anew.
            if all(out[place[key]:place[key] + len(blob)] == blob for key, blob in blobs.items()):
                return bytes(out)
        return self._rebuild(plan)

    def _rebuild(self, plan: dict) -> bytes:
        """A new file: the structures one after the other, at even offsets."""
        dropped = [what for name, what in _EXP_DROPPED.items() if self._exp_pointer(name)]
        if self._image and self._hdr_raw[51] and self._exp_raw and "the file's other songs" not in dropped:
            dropped.insert(0, "the file's other songs")
        if any(getattr(pat, '_med_info', None) and struct.unpack_from('>II', pat._med_info, 12) != (0, 0)
               for pat in self.patterns if self._pattern_is_stored(pat)):
            dropped.append("command pages")
        capped = [str(slot + 1) for slot in range(self.SAMPLES) if ('instr', slot) in plan
                  and getattr(self.samples[slot], '_med_capped', False) and plan[('instr', slot)][0] == 0]
        unplayable = [str(idx) for idx in getattr(self, '_unplayable', ())
                      if idx < len(self.patterns) and not self._pattern_is_stored(self.patterns[idx])]
        if unplayable:
            dropped.append(f"block(s) {', '.join(unplayable)} (too large to play)")
        if capped:
            dropped.append(f"instrument(s) {', '.join(capped)} (cut short by the end of the file)")
        if (self._ext_count and self._ext_size > _MAX_ENTRY_SIZE) or (
                self._info_count and self._info_size > _MAX_ENTRY_SIZE):
            dropped.append(f"the instrument extension bytes past {_MAX_ENTRY_SIZE} per instrument")
        if dropped:
            warnings.warn(f"Saving this OctaMED file anew drops {', '.join(dropped)} (nodmod keeps them only "
                          "while every structure keeps its size).", UserWarning, stacklevel=_user_stacklevel())
        place: dict[tuple, int] = {}
        pos = 0
        for key, (length, _, _) in plan.items():
            if length:                      # (an empty structure is not stored: pointers to it are 0)
                place[key] = pos
                pos += length + (length & 1)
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
        add(('song',), _SONG_SIZE, lambda place, inplace: self._song_bytes(changes, n_blocks, slots, ext_size))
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
            add(('blockarr',), 4 * n_blocks, lambda place, inplace: b''.join(
                struct.pack('>I', self._pointer(place, inplace, ('block', idx),
                                                self._loaded_pointer('_block_ptrs', idx)))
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
        if loaded is not None and version == 1 and loaded[1] >= 8:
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
        info_raw = getattr(pat, '_med_info', None) if version == 1 else None
        if info_raw is None:
            return
        mask = getattr(pat, '_med_hlmask', None)
        name = getattr(pat, '_med_name', None)

        def info(place: dict, inplace: bool) -> bytes:
            out = bytearray(info_raw.ljust(_BLOCK_INFO_SIZE, b'\x00'))
            raw = struct.unpack_from('>II', out)
            struct.pack_into('>II', out, 0, self._pointer(place, inplace, ('hlmask', idx), raw[0]),
                             self._pointer(place, inplace, ('bname', idx), raw[1]))
            if not inplace:
                struct.pack_into('>III', out, 8, len(name) if name else 0, 0, 0)   # no command pages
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

    def _encode_block(self, pat: Pattern, p_idx: int, tracks: int) -> bytes:
        """A block's cells, as stored: unchanged cells keep their bytes."""
        version = self.version
        width = 3 if version == 0 else 4
        stored = getattr(pat, '_med_raw', None)
        if getattr(pat, '_med_width', width) != width:
            stored = None                   # loaded from MMD0 into MMD1 or back: its cells are laid out differently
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
                    if _cell_model(*_decode_cell(old, 0, version)) == model:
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
        note = _NOTE_VALUES[period] if period else 0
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

    def _fields_set(self, smp: MEDSample, slot: int) -> bool:
        """Whether a sample without data has settings of its own to store (MIDI, hold, decay, ...): edited
        since loaded, or set in a new one."""
        if getattr(smp, '_med_slot', None) == slot:
            return self._sample_changes(slot) != {}
        return any((smp.midi_channel, smp.midi_preset, smp.hold, smp.decay, smp.finetune, smp.default_pitch,
                    smp.transpose))

    def _plan_instrument(self, add: Callable, slot: int) -> None:
        smp = self.samples[slot]
        raw = getattr(smp, '_med_instr', None)
        loaded = self._regions.get(('instr', slot))
        frames = smp._frame_count()
        opaque = smp.__dict__.get('_med_opaque')
        if raw is not None and self._data_unchanged(smp) and (loaded is not None or opaque is not None):
            if opaque is not None and getattr(smp, '_med_capped', False):
                full = b''                   # dropped from a new file (see _rebuild)
            elif opaque is not None:
                full = opaque.ljust(smp._med_extent, b'\x00')
            else:
                full = struct.pack('>Ih', frames, smp.instrument_type) + smp._med_body
            if loaded is None:               # copied or moved to a slot the file did not store: a new file
                if full:
                    add(('instr', slot), len(full), lambda place, inplace: full)
                return
            add(('instr', slot), len(full), lambda place, inplace: raw if inplace else full, len(raw))
            return
        if not frames:
            return
        body = struct.pack('>Ih', frames, smp.instrument_type) + array.array('b', smp.waveform).tobytes()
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
        return getattr(smp.waveform, 'typecode', '') == 'b' and smp.waveform.tobytes() == body

    _FIELD_NAMES = ('volume', 'transpose', 'midi_channel', 'midi_preset', 'hold', 'decay', 'finetune',
                    'default_pitch', 'repeat_point', 'repeat_len', 'name')

    def _sample_changes(self, slot: int) -> dict[str, Any]:
        """The fields of a slot that differ from what the file stores (all of them for a new sample)."""
        smp = self.samples[slot]
        # (a sample moved to another slot, e.g. by remove_unused_samples, is written whole)
        loaded = getattr(smp, '_med_fields', None) if getattr(smp, '_med_slot', None) == slot else None
        now = self._sample_fields(smp)
        if loaded == now:
            return {}
        return {name: value for idx, (name, value) in enumerate(zip(self._FIELD_NAMES, now))
                if loaded is None or loaded[idx] != value}

    @staticmethod
    def _needed_ext_size(smp: MEDSample) -> int:
        """The instrument extension entry size a sample's fields need (0: none). A loop of odd bytes,
        of 2 bytes (a loop of one word plays as none) or past 131070 bytes needs loops in bytes (a loaded
        one, cut to its sample, does not)."""
        loop = (smp.repeat_point, smp.repeat_len)
        if smp.repeat_len > 1 and loop != getattr(smp, '_med_loop', None) and (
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
            size = self._needed_ext_size(smp)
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
                    looping = smp._frame_count() > 0 and smp.repeat_len > 1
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

    def _song_bytes(self, changes: list, n_blocks: int, slots: int, ext_size: int) -> bytes:
        out = bytearray(self._song_raw or bytes(_SONG_SIZE))
        for slot in range(self.SAMPLES):
            changed = changes[slot]
            if not changed:
                continue
            smp = self.samples[slot]
            at = slot * _ENTRY_SIZE
            if 'repeat_point' in changed or 'repeat_len' in changed:
                looping = smp._frame_count() and smp.repeat_len > 1
                words = (smp.repeat_point // 2, smp.repeat_len // 2) if looping else (0, 0)
                if max(words) > 0xFFFF and ext_size < 18:
                    raise ValueError(f"Sample {slot + 1}: loop ({smp.repeat_point}, {smp.repeat_len}) is too long "
                                     "for this file (loops in words, at most 131070 bytes).")
                struct.pack_into('>HH', out, at, min(words[0], 0xFFFF), min(words[1], 0xFFFF))
            for offset, name, fmt in ((4, 'midi_channel', 'B'), (5, 'midi_preset', 'B'), (6, 'volume', 'B'),
                                      (7, 'transpose', 'b')):
                if name in changed:
                    struct.pack_into(f'>{fmt}', out, at + offset, getattr(smp, name))
        seq = list(self.pattern_seq)
        struct.pack_into('>HH', out, 504, n_blocks, len(seq))
        if self._order_count is None or list(out[508:508 + self._order_count]) != seq:
            out[508:508 + len(seq)] = bytes(seq)
        struct.pack_into('>Hb', out, 764, self.med_tempo, self.play_transpose)
        out[767], out[768], out[769] = self.flags, self.flags2, self._speed
        out[770:786] = bytes(self._track_vols)
        if not self._song_raw:
            out[786] = 64                         # the master volume
        out[787] = slots
        return bytes(out)


def _decode_pcm(body: bytes) -> tuple[array.array]:
    return (array.array('b', body),)


def _loaded_body(smp: Sample) -> bytes | None:
    """The stored 8-bit data of a sample whose data is not decoded yet (a MED sample's: one copied
    from another format decodes its own way), or None."""
    pending = smp.__dict__.get('_pending')
    return pending[1][0] if pending is not None and pending[0] is _decode_pcm else None
