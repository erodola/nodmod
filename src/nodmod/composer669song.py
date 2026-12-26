"""Composer 669 and UNIS 669 modules (``.669``): load, edit, save, and time them.

Composer 669 (1992, PC) has 8 channels, up to 64 unsigned 8-bit samples and up to
128 patterns of 64 rows, played at a fixed 31.2 ticks a second (78 BPM).
UNIS 669 files (``JN`` instead of ``if``) add two commands. ``Composer669Song``
shares S3M's cells, samples and editing API (it is not an :class:`S3MSong`: S3M's
channel table, header fields and file layout are S3M's own). What differs:

- Each pattern starts at its own speed and ends after its break row; both are
  kept in the header, not in the cells. See :meth:`Composer669Song.set_pattern_speed`
  and :meth:`Composer669Song.set_break_row` (row 63 plays the whole pattern).
  The timing plays them as a speed command on row 0 (unless that row sets the
  speed itself) and a break on the break row, each on the first channel without
  an effect (or the next row that has one).
- A note always has a sample (1-64) and a volume; a cell can also hold a volume
  alone. ``volume`` is the stored value, 0-15. Notes run from ``C-3`` to ``D#8``.
- An effect is a letter and one hex digit, written ``A00``-``A0F``: ``A``
  portamento up, ``B`` portamento down, ``C`` tone portamento, ``D`` frequency
  adjust, ``E`` vibrato and ``F`` speed (ticks per row, ``F00`` does nothing).
  UNIS 669 adds ``G00`` / ``G01`` (balance slide left / right, repeated on the
  following rows until the next note) and ``H`` (retrigger, on a note). ``I``-``P``
  are kept but do nothing. There is no tempo, jump or break command.
- The song message is three lines of 36 characters (a NUL inside a line shows as a space); the first is the
  title (``songname``).
- Samples have no volume, finetune or rate of their own (8363 Hz at ``C-5``).
"""

from __future__ import annotations

import array
import copy
import struct
from typing import TypeVar, cast

from . import _wav
from . import scaling as _scaling
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup, cell_columns, row_cells
from .s3msong import _ScreamTrackerSong
from ._effect_helpers import _effect_helper
from .song import Song, _Padding, _check_field, _check_loop_end, _cut_sample_text, _encode_latin1, _frames_to_load, _index
from .types import FileSource, FileTarget, Pattern, S3MNote, S3MSample

__all__ = ['Composer669Song']

_HEADER_SIZE = 497
_SAMPLE_HEADER_SIZE = 25
_PATTERN_BYTES = 64 * 8 * 3
_ORDER_END = 0xFF
_ORDER_SKIP = 0xFE
_TEMPO = 78               # the fixed 31.2 ticks a second, in BPM
_DEFAULT_SPEED = 4
_LAST_ROW = 63
_MAX_SAMPLE_LENGTH = 0x4000000   # longer samples are invalid
_LINE = 36                # characters per song-message line
_NO_LOOP = (0, 0xFFFFF)   # loop points Composer 669 writes for a sample without a loop
_EFFECT_LETTERS = 'ABCDEFGHIJKLMNOP'


def c669_header_problem(data: bytes, size: int | None = None) -> str | None:
    """Why ``data`` is not a valid 669 module (None if it is).

    ``if`` is a weak signature, so every header table is checked. ``data`` may be only the start of a
    module of ``size`` bytes (default: all of it), holding its header and sample headers (2,097 bytes
    at most).
    """
    if len(data) < _HEADER_SIZE:
        return "the file is shorter than the 497-byte header"
    if data[:2] not in (b'if', b'JN'):
        return "it does not start with 'if' (Composer 669) or 'JN' (UNIS 669)"
    n_samples, n_patterns, restart = data[110], data[111], data[112]
    if n_samples > 64:
        return f"{n_samples} samples (at most 64)"
    if n_patterns > 128:
        return f"{n_patterns} patterns (at most 128)"
    if restart >= 128:
        return f"restart position {restart} (at most 127)"
    if sum(1 for c in data[2:110] if 1 <= c <= 31) > 40:
        return "the song message is not text"
    orders, speeds, breaks = data[113:241], data[241:369], data[369:497]
    for idx in range(128):
        if 128 <= orders[idx] < _ORDER_SKIP:
            return f"order {idx} names pattern {orders[idx]} (at most 127)"
        if orders[idx] < 128 and speeds[idx] == 0:
            return f"entry {idx} of the pattern speeds is 0 (order {idx} is used)"
        if speeds[idx] > 15:
            return f"entry {idx} of the pattern speeds is {speeds[idx]} (at most 15)"
        if breaks[idx] >= 64:
            return f"entry {idx} of the break rows is {breaks[idx]} (at most 63)"
    if (len(data) if size is None else size) < _HEADER_SIZE + n_samples * _SAMPLE_HEADER_SIZE + n_patterns * _PATTERN_BYTES:
        return "the file ends inside the sample headers or the patterns"
    for idx in range(n_samples):
        length = struct.unpack_from('<I', data, _HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE + 13)[0]
        if length >= _MAX_SAMPLE_LENGTH:
            return f"sample {idx + 1} is {length} bytes long"
    return None


def _note_name(index: int) -> str:
    """The name of 669 note ``index`` (0 = ``C-3``)."""
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12 + 3}"


def _note_index(note: str) -> int:
    """The stored value of a note name (``C-3`` = 0), which may be out of range."""
    return Song.PERIOD_SEQ.index(note[:2]) + 12 * (int(note[2]) - 3)


def _loop_of(length: int, loop_start: int, loop_end: int) -> tuple[int, int]:
    """``(repeat_point, repeat_len)`` played for stored loop points (``(0, 0)``: no loop)."""
    if loop_end == 0 or (loop_end > length and loop_start == 0):
        return 0, 0
    loop_end = min(loop_end, length)
    if loop_start >= loop_end:
        return 0, 0
    return loop_start, loop_end - loop_start


def _decode_cell(raw: bytes | bytearray) -> tuple[str, int, int, str]:
    """``(note, sample, volume, effect)`` of a stored 3-byte cell."""
    note_instr, instr_vol, effect = raw
    if note_instr < 0xFE:
        cell = (_note_name(note_instr >> 2), ((note_instr & 0x03) << 4 | instr_vol >> 4) + 1, instr_vol & 0x0F)
    elif note_instr == 0xFE:
        cell = ('', 0, instr_vol & 0x0F)
    else:
        cell = ('', 0, -1)
    return cell + ('' if effect == 0xFF else f"{_EFFECT_LETTERS[effect >> 4]}{effect & 0x0F:02X}",)


class _669Volumes(_scaling._S3MVolumes):
    """``scale_volume`` for 669: every note carries its volume (0-15); samples have none."""

    MAX = 15
    SAMPLE_DEFAULTS = False


_Composer669SongT = TypeVar('_Composer669SongT', bound='Composer669Song')   # copy() returns the song's own class


class Composer669Song(_ScreamTrackerSong[S3MNote]):
    """A Composer 669 or UNIS 669 module (``.669``). See the module docstring for how it differs from S3M."""

    _FORMAT_NAME = '669'   # in error messages
    _SAMPLE_FILE_VOLUME_MAX = None   # (every note sets the volume)

    ROWS = 64
    MAX_CHANNELS = 8
    MAX_SAMPLES = 64
    MAX_PATTERNS = 128
    MAX_ORDERS = 128
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _SAMPLE_WIDTHS = (1,)
    _MAX_SAMPLE_NAME = 12
    _FIXED_SAMPLE_RATE = 8363
    _RATE_NOTE = 'C-5'    # 669 plays C-5 at the sample's 8363 Hz
    _S3M_LOOP_RULES = False   # see _ScreamTrackerSong.validate_sample_loop

    def _played_rate(self, smp, sample_idx: int) -> int:
        """669 files store no sample rate: every sample plays C-5 at 8363 Hz."""
        return 8363
    _NOTE_OCTAVES = (3, 8)
    _NOTE_SPECIALS = ()
    _EFFECT_LETTERS = _EFFECT_LETTERS
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _CELL_INSTRUMENT_MAX = 64
    _STORES_SAMPLE_FILENAME = False
    _EFFECT_EXAMPLE = 'F04'
    GLOBAL_EFFECTS = frozenset({'F'})
    _INITIAL_TEMPO_MIN = _TEMPO
    _VOLUMES = _669Volumes

    def __init__(self) -> None:
        """Create an empty Composer 669 module: 8 channels and one pattern at speed 4."""
        self.__dict__['message'] = ''
        super().__init__()
        self.signature = 'if'
        self.songname = ''
        self._message_raw = b''
        self.restart_position = 0
        self.order_list_raw: list[int] = []
        self._speeds_raw = bytes(128)
        self._breaks_raw = bytes(128)
        self._n_sample_headers = 0
        self._n_channels = 8
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving 669 songs."""
        return '669'

    def _tracker_text(self) -> str:
        return 'UNIS 669' if self.signature == 'JN' else 'Composer 669'

    @property
    def is_unis(self) -> bool:
        """True for a UNIS 669 file (signature ``JN``), which plays the ``G`` and ``H`` commands."""
        return self.signature == 'JN'

    # Title and message -------------------------------------------------------

    @property
    def songname(self) -> str:
        """The song title: the first line of the song message (at most 36 characters)."""
        return self.message.split('\n', 1)[0]

    @songname.setter
    def songname(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"A song name must be a string (got {name!r}).")
        if '\n' in name or len(name) > _LINE:
            raise ValueError(f"A 669 song name is one line of at most {_LINE} characters (got {len(name)}).")
        rest = self.message.split('\n', 1)[1:]
        self.__dict__['message'] = '\n'.join([name] + rest)

    @staticmethod
    def _decode_message(raw: bytes) -> str:
        # (a NUL inside a line shows as a space: the line goes on after it)
        lines = [raw[i:i + _LINE].replace(b'\x00', b' ').decode('latin-1').rstrip() for i in range(0, 108, _LINE)]
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(lines)

    def _message_for_save(self) -> bytes:
        if self._message_raw and self._decode_message(self._message_raw) == self.message:
            return self._message_raw
        lines = self.message.split('\n')
        if len(lines) > 3 or any(len(line) > _LINE for line in lines):
            raise ValueError(f"A 669 song message is at most 3 lines of {_LINE} characters.")
        out = b''.join(_encode_latin1(line, 'Message line').ljust(_LINE, b' ') for line in lines)
        return out.ljust(108, b' ')

    # Fixed layout ------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Always 8: 669 files have eight channels."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        if n != 8:
            raise NotImplementedError("669 files have 8 channels.")

    def set_n_channels(self, n: int) -> None:
        self.n_channels = n

    def add_channel(self, count: int = 1) -> None:
        raise NotImplementedError("669 files have 8 channels.")

    def remove_channel(self, channel: int) -> None:
        raise NotImplementedError("669 files have 8 channels.")

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's starting panning: 0x30 (even channels) or 0xD0 (odd)."""
        if not 0 <= channel < 8:
            raise IndexError(f"Invalid channel index {channel} (expected 0-7).")
        return 0xD0 if channel & 1 else 0x30

    def _new_pattern(self) -> Pattern:
        pat = Pattern._from_cells(self.ROWS, 8, S3MNote, {})   # the grid is built when first used
        pat._c669_speed = _DEFAULT_SPEED
        pat._c669_break = _LAST_ROW
        return pat

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new 64-row pattern (speed 4, no break) and add it to the order list."""
        if n_rows != self.ROWS:
            raise ValueError("669 patterns have 64 rows.")
        return super().add_pattern(n_rows)

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        if n_rows != self.ROWS:
            raise ValueError("669 patterns have 64 rows; set_break_row ends one early.")
        self._get_sequence_pattern(sequence_idx)

    # The raw order list and tables are kept for saving; the patterns' own values are compared instead.
    _DIFF_SKIP = _ScreamTrackerSong._DIFF_SKIP | {'order_list_raw'}

    def _diff_fields(self) -> dict:
        out = super()._diff_fields()
        out['pattern_speeds'] = [getattr(p, '_c669_speed', _DEFAULT_SPEED) for p in self.patterns]
        out['break_rows'] = [getattr(p, '_c669_break', _LAST_ROW) for p in self.patterns]
        return out

    def copy(self: _Composer669SongT) -> _Composer669SongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Pattern speed and break row ---------------------------------------------

    def get_pattern_speed(self, sequence_idx: int) -> int:
        """The speed (ticks per row, 1-15) the pattern at this order-list position starts with."""
        return getattr(self._get_sequence_pattern(sequence_idx), '_c669_speed', _DEFAULT_SPEED)

    def set_pattern_speed(self, sequence_idx: int, speed: int) -> None:
        """Set the speed (ticks per row, 1-15) the pattern at this order-list position starts with."""
        speed = self._check_range("speed", speed, 1, 15)
        pat = self._get_sequence_pattern(sequence_idx)
        if speed != getattr(pat, '_c669_speed', _DEFAULT_SPEED):
            pat._c669_speed = speed
            self._own_pattern(pat)     # a placeholder given a speed is saved (and played)
        self._on_mutation()

    def get_break_row(self, sequence_idx: int) -> int:
        """The last row the pattern at this order-list position plays (63: all of it)."""
        return getattr(self._get_sequence_pattern(sequence_idx), '_c669_break', _LAST_ROW)

    def set_break_row(self, sequence_idx: int, row: int) -> None:
        """Make the pattern at this order-list position end after ``row`` (0-63; 63 plays all of it)."""
        row = self._check_range("break row", row, 0, _LAST_ROW)
        pat = self._get_sequence_pattern(sequence_idx)
        if row != getattr(pat, '_c669_break', _LAST_ROW):
            pat._c669_break = row
            self._own_pattern(pat)     # a placeholder given a break row is saved (and played), with it
        self._on_mutation()

    # Cells ---------------------------------------------------------------------

    def _canonical_note(self, period: object) -> str:
        text = super()._canonical_note(period)
        if text and _note_index(text) > 63:
            raise ValueError(f"Invalid 669 note {period!r}: expected a note from C-3 to D#8, or '' for none.")
        return text

    def _canonical_effect(self, effect: str) -> str:
        text = super()._canonical_effect(effect)
        if text and (text[1] != '0' or text == 'P0F'):
            raise ValueError(f"Invalid 669 effect {effect!r}: expected a command A-P and one hex digit, "
                             f"e.g. {self._EFFECT_EXAMPLE!r} (P0F cannot be stored), or '' for none.")
        return text

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None) -> None:
        """Write a note into a pattern slot.

        A 669 note always has a sample (1-64) and a volume (0-15): without
        ``volume``, the cell keeps its volume, and a cell without one gets 15.
        ``period=''`` with ``instrument_idx=0`` writes a cell without a note,
        which can still hold a volume. See :meth:`S3MSong.set_note`, whose cells 669 shares.
        """
        period = self._canonical_note(period)
        if volume is not None and volume.__class__ is not int:
            volume = self._cell_volume(volume)   # TypeError for a bool or a non-int
        if volume is not None and not -1 <= volume <= 15:
            raise ValueError(f"Invalid 669 volume {volume} (expected 0-15, or -1 for none).")
        if period and not instrument_idx:
            raise ValueError("A 669 note needs a sample number (1-64).")
        if instrument_idx and not period:
            raise ValueError("A 669 cell holds a sample number only with a note.")
        if period and volume == -1:
            raise ValueError("A 669 note always has a volume (0-15).")
        if period == 'D#8' and isinstance(instrument_idx, int) and instrument_idx > 32:
            raise ValueError(f"669 stores the note D#8 only with samples 1-32 (got sample {instrument_idx}).")
        if period and volume is None and self.get_note_raw(sequence_idx, row, channel).volume < 0:
            volume = 15
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    def _check_volume_can_be_emptied(self, note) -> None:
        if note.period:
            raise ValueError("A 669 note always has a volume (0-15); set another one, or clear the note.")

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the volume, 0-15, of the cell (with its note, or alone)."""
        volume = self._check_range("volume", volume, 0, 15)
        self.get_note_raw(sequence_idx, row, channel).volume = volume
        self._on_mutation()

    @_effect_helper
    def set_vibrato(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                    *, if_occupied: str = 'replace'):
        """Vibrato (``Ex``). A 669 vibrato has one digit, played as both speed and depth, so give them equal (0-15)."""
        depth = self._check_range("vibrato depth", depth, 0, 15)
        speed = self._check_range("vibrato speed", speed, 0, 15)
        if speed != depth:
            raise ValueError(f"A 669 vibrato plays at the same speed as its depth: give speed={depth} (got {speed}).")
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato', depth, if_occupied=if_occupied)

    # Speed and tempo -----------------------------------------------------------

    @property
    def initial_speed(self) -> int:
        """Ticks per row before the first pattern sets its own: 4."""
        return _DEFAULT_SPEED

    @initial_speed.setter
    def initial_speed(self, value: int) -> None:
        self.set_default_speed(value)

    @property
    def initial_tempo(self) -> int:
        """The fixed tempo 669 files play at: 78 BPM, or 31.2 ticks a second."""
        return _TEMPO

    @initial_tempo.setter
    def initial_tempo(self, value) -> None:
        self.set_default_tempo(value)

    def set_default_speed(self, speed: int) -> None:
        raise NotImplementedError("669 files have no song speed: each pattern starts at its own; "
                                  "use set_pattern_speed.")

    def set_default_tempo(self, bpm) -> None:
        raise NotImplementedError("669 files play at a fixed tempo of 31.2 ticks a second (78 BPM).")

    @_effect_helper
    def set_speed(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Set the speed in ticks per row (1-15) with ``F0x``."""
        ticks = self._check_range("ticks per row", ticks, 1, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'speed', ticks, if_occupied=if_occupied)

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """669 has no tempo command: refused."""
        raise NotImplementedError("669 files play at a fixed tempo; F0x sets the speed (set_speed).")

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """669 has no pattern-break command: refused (see :meth:`set_break_row`)."""
        raise NotImplementedError("669 files have no pattern-break command: each pattern ends after its "
                                  "break row (set_break_row).")

    set_bpm = set_tempo
    set_ticks_per_row = set_speed

    def scale_tempo(self, factor: float) -> list[str]:
        raise NotImplementedError("669 files play at a fixed tempo, and speeds are whole ticks per row (1-15): "
                                  "they cannot be multiplied by a factor.")

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """669 has no tempo command: always None."""
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed an ``F0x`` effect sets (``F00`` does nothing), or ``None``."""
        command, value = Song._letter_effect(note_or_effect)
        return value if command == 'F' and value else None

    # Restart position ------------------------------------------------------------

    def get_restart_position(self, raw: bool = False) -> int | None:
        """The order-list position the song restarts at (the header byte, 0-127)."""
        return self.restart_position

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the order-list position the song restarts at (0-127; None: 0)."""
        position = 0 if position is None else position
        position = self._check_range("restart position", position, 0, 127)
        self.restart_position = position

    def _view_restart_position(self) -> int | None:
        return self._played_restart()

    def _played_restart(self) -> int:
        """The restart position played: the header's, if that order names a stored pattern (else 0)."""
        orders = self._orders_for_save()
        restart = self.restart_position
        if restart < len(orders) and orders[restart] < self._stored_pattern_count():
            return restart
        return 0

    # Samples -------------------------------------------------------------------

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        raise NotImplementedError("669 samples have no volume of their own: every note sets one (0-15).")

    def set_sample_rate(self, sample_idx: int, c2spd: int) -> None:
        raise NotImplementedError("669 samples all play at 8363 Hz at C-5.")

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data (8-bit: 669 stores no 16-bit samples). See :meth:`S3MSong.set_sample_pcm`."""
        from .pcm import _integer_width
        if sample_width == 2 or _integer_width(pcm) == 2:
            raise ValueError("669 samples are 8-bit; give 8-bit data (sample_width=1).")
        super().set_sample_pcm(sample_idx, pcm, sample_width=1 if sample_width is None and
                               _integer_width(pcm) is None else sample_width)
        self._fix_sample(self.get_sample(sample_idx))

    def load_sample_from_raw(self, raw, sample_width: int, c2spd: int = 8363, name: str = "",
                             sample_idx: int | None = None) -> int:
        """Create a sample from raw signed 8-bit PCM and return its 1-based index (669 samples are 8-bit).

        ``c2spd`` is accepted for the S3M signature; 669 samples all play at 8363 Hz.
        """
        if _index('sample_width', sample_width) != 1:   # TypeError for a bool or a non-int
            raise ValueError("669 samples are 8-bit (sample_width=1).")
        idx = super().load_sample_from_raw(raw, 1, c2spd, name, sample_idx)
        self._fix_sample(self.get_sample(idx))
        return idx

    def load_sample(self, fname: FileSource, sample_idx: int | None = None, name: str | None = None) -> int:
        """Load a WAV or 8SVX file (told apart by their header bytes) into a sample slot, resampled to
        8363 Hz and reduced to 8 bits. An 8SVX file's name and loop are kept (669 samples have no volume)."""
        idx = super().load_sample(fname, sample_idx, name)
        self._fix_sample(self.get_sample(idx))
        return idx

    def _check_replacement_sample(self, new: S3MSample, keep_tuning: bool) -> None:
        if new.c2spd < 0:
            raise ValueError(f"Invalid sample rate {new.c2spd} Hz (expected a positive number).")
        super()._check_replacement_sample(new, keep_tuning)
        if not keep_tuning and new.c2spd not in (0, 8363):     # resampled to 8363 Hz (_replace_sample_data)
            self._check_sample_frames(-(-len(new.waveform) * 8363 // new.c2spd), False)

    def _replace_sample_data(self, target, source, keep_loop, keep_tuning, load_wav) -> None:
        rate = getattr(source, 'c2spd', 0)
        if isinstance(source, S3MSample) and not keep_tuning and rate not in (0, 8363) and len(source.waveform):
            self._check_replacement_sample(source, keep_tuning)
            # A sample from another song at another rate: resampled to 8363 Hz, so it keeps its pitch.
            # Its own loop is moved with it; a kept loop (keep_loop) is already at 8363 Hz.
            new = copy.deepcopy(source)
            audio = _wav.resample(_wav.WavAudio(list(source.waveform), 1, 1, rate), 8363)
            new.waveform = array.array('b', audio.samples)
            n = len(new.waveform)
            if new.repeat_len:
                start = min(n, round(new.repeat_point * 8363 / rate))
                length = min(n - start, round(new.repeat_len * 8363 / rate))
                new.repeat_point, new.repeat_len = (start, length) if length else (0, 0)
            new.c2spd = 8363
            source = new
        super()._replace_sample_data(target, source, keep_loop, keep_tuning, load_wav)

    def _sample_replaced(self, target: S3MSample) -> None:
        super()._sample_replaced(target)
        self._fix_sample(target)   # 669's fixed volume and rate

    def _note_bounds_for(self, note, lowest: int, highest: int) -> tuple[int, int]:
        if note.instrument_idx > 32:      # D#8 is stored only with samples 1-32
            highest = min(highest, 8 * 12 + 2)
        return lowest, highest

    @staticmethod
    def _fix_sample(smp: S3MSample) -> None:
        smp.volume, smp.c2spd = 64, 8363

    # Timing --------------------------------------------------------------------

    def _played_commands(self, pat: Pattern) -> list[list[tuple[int, str, int]]]:
        """The speed (``A``) and break (``C``) commands played in a pattern, row by row.

        A ``G00``/``G01`` repeats on the rows after it until the channel's next
        note; the pattern's break (on its break row) and speed (on row 0, unless
        a row-0 cell has ``F``) go on the first channel without an effect,
        moving on to the next row when every channel has one.
        """
        unis = self.is_unis
        rows: list[list[tuple[int, str, int]]] = [[] for _ in range(pat.n_rows)]
        taken = [[False] * pat.n_channels for _ in range(pat.n_rows)]
        has_speed = [False] * pat.n_rows
        held: list[tuple[int, int] | None] = [None] * pat.n_channels   # the effect carried to the next rows (G only)
        empty = S3MNote()
        for row in range(pat.n_rows):
            cells = dict(row_cells(pat, row))
            for ch in range(pat.n_channels):
                cell = cells.get(ch, empty)
                if cell.period:
                    held[ch] = None
                effect = cell.effect
                if len(effect) == 3 and effect[0] in _EFFECT_LETTERS:
                    command, param = _EFFECT_LETTERS.index(effect[0]), int(effect[2], 16)
                    held[ch] = None
                elif (carried := held[ch]) is not None:
                    command, param = carried
                else:
                    continue
                if command >= 8:
                    held[ch] = (command, param)   # kept, and does nothing
                    continue
                if command == 6:
                    held[ch] = (command, param)
                    if param > 1:
                        continue
                elif command == 7 and (not cell.period or not unis):
                    continue
                taken[row][ch] = True
                if command == 5:
                    has_speed[row] = True
                    rows[row].append((ch, 'A', param))

        def write(row: int, letter: str, param: int) -> None:
            while row < pat.n_rows:
                if letter == 'A' and has_speed[row]:
                    return
                if not all(taken[row]):
                    ch = taken[row].index(False)
                    taken[row][ch] = True
                    rows[row].append((ch, letter, param))
                    rows[row].sort()
                    if letter == 'A':
                        has_speed[row] = True
                    return
                row += 1

        break_row = getattr(pat, '_c669_break', _LAST_ROW)
        if break_row < _LAST_ROW:
            write(break_row, 'C', 0)
        write(0, 'A', getattr(pat, '_c669_speed', _DEFAULT_SPEED))
        return rows

    _TIMING_RULES = RULES['s3m']

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation.

        The song ends at the order list's first 255 (669 has no jump to the orders after it, which only a
        subsong plays); 254 entries and orders naming a pattern the file does not store are skipped. Every tick lasts 2.5 / 78 seconds.
        """
        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        converted: dict[int, list[list[tuple[int, str, int]]]] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            rows = converted.get(id(pat))
            if rows is None:
                rows = converted[id(pat)] = self._played_commands(pat)
            return rows[row]

        orders = [ORDER_END if order == _ORDER_END else ORDER_SKIP if order == _ORDER_SKIP else order
                  for order in self._orders_for_save()]
        restart = self._played_restart()
        return TimingSetup(
            rules=self._timing_rules(),
            orders=orders,
            patterns=patterns,
            commands=commands,
            tick_duration=self.get_tick_duration,
            speed=_DEFAULT_SPEED,
            tempo=_TEMPO,
            restart=restart if ORDER_END not in orders[:restart] else 0,
        )

    # Loading -------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Composer 669 or UNIS 669 module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = c669_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a 669 module: {problem}.")
        self.load_warnings = []
        self.artist = ""
        self.signature = data[:2].decode('latin-1')
        self._message_raw = bytes(data[2:110])
        self.__dict__['message'] = self._decode_message(self._message_raw)
        n_samples, n_patterns, self.restart_position = data[110:113]
        self.order_list_raw = list(data[113:241])
        self._speeds_raw, self._breaks_raw = bytes(data[241:369]), bytes(data[369:497])

        pos = _HEADER_SIZE
        headers = []
        for _ in range(n_samples):
            headers.append(data[pos:pos + _SAMPLE_HEADER_SIZE])
            pos += _SAMPLE_HEADER_SIZE
        self._n_sample_headers = n_samples

        self.patterns = []
        for p_idx in range(n_patterns):
            block = data[pos:pos + _PATTERN_BYTES]
            cells: dict[int, dict[int, S3MNote]] = {}
            for row in range(64):
                for ch in range(8):
                    at = (row * 8 + ch) * 3
                    if block[at] == 0xFF and block[at + 2] == 0xFF:
                        continue                 # no note, volume or effect: an empty cell
                    period, instrument, volume, effect = _decode_cell(block[at:at + 3])
                    cells.setdefault(ch, {})[row] = S3MNote(instrument, period, effect, volume)
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            pat = Pattern._from_cells(self.ROWS, 8, S3MNote, cells)
            pat._c669_speed, pat._c669_break = self._speeds_raw[p_idx], self._breaks_raw[p_idx]
            pat._c669_raw = block
            pos += _PATTERN_BYTES
            self.patterns.append(pat)

        seq = []
        for order in self.order_list_raw:
            if order == _ORDER_END:
                break
            if order != _ORDER_SKIP:
                seq.append(order)
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        self.samples = [S3MSample() for _ in range(self.MAX_SAMPLES)]
        padding = _Padding(len(data))
        for idx, header in enumerate(headers, start=1):
            smp = self.samples[idx - 1]
            smp._c669_name_raw = bytes(header[:13])
            smp.name = header[:13].split(b'\x00', 1)[0].decode('latin-1')
            smp.filename = ''
            length, loop_start, loop_end = struct.unpack_from('<3I', header, 13)
            smp._c669_loop = (loop_start, loop_end)
            kept = _frames_to_load(length, len(data) - pos, 1, padding)
            raw = data[pos:pos + kept]
            pos += length
            if kept < length:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx}", length, kept))
                length = kept
            if len(raw) < length:
                if raw or length:
                    self.load_warnings.append(f"Sample {idx} is cut short by the end of the file; "
                                              "the missing part is silent.")
                raw += bytes([0x80]) * (length - len(raw))
            smp.waveform = array.array('b', bytes(b ^ 0x80 for b in raw))
            smp.repeat_point, smp.repeat_len = _loop_of(length, loop_start, loop_end)
            smp.instrument_type = 1 if length else 0
            self._fix_sample(smp)
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    # Saving --------------------------------------------------------------------

    def _orders_for_save(self) -> list[int]:
        """The 128-entry order list to store: the loaded one when the sequence is unchanged."""
        seq = list(self.pattern_seq)
        if len(seq) > self._MAX_ORDERS:
            raise ValueError(f"Pattern sequence too long ({len(seq)}): 669 files hold {self._MAX_ORDERS} orders.")
        self._check_saved_orders(self.MAX_PATTERNS - 1)
        raw = list(self.order_list_raw[:128])
        if len(raw) == 128 and self._normalized_order_list(raw) == seq:
            return raw  # unchanged: keep skip markers and the entries after the end marker
        return seq + [_ORDER_END] * (128 - len(seq))

    def _encode_cell(self, cell: S3MNote, p_idx: int, row: int, ch: int) -> bytes:
        where = f"Pattern {p_idx}, row {row}, channel {ch}"
        effect = 0xFF
        if cell.effect:
            text = cell.effect
            if len(text) != 3 or text[0] not in _EFFECT_LETTERS or text[1] != '0' or text == 'P0F' \
                    or text[2] not in '0123456789ABCDEF':
                raise ValueError(f"{where}: effect {text!r} (669: a letter A-P and one hex digit, e.g. 'F04').")
            effect = _EFFECT_LETTERS.index(text[0]) << 4 | int(text[2], 16)
        volume = cell.volume
        if cell.period in ('', None):
            if cell.instrument_idx:
                raise ValueError(f"{where}: sample {cell.instrument_idx} without a note (669 stores a sample "
                                 "number only with a note).")
            if volume is None or volume < 0:
                return bytes([0xFF, 0x00, effect])
            if volume > 15:
                raise ValueError(f"{where}: volume {volume} (669: 0-15).")
            return bytes([0xFE, volume, effect])
        if cell.period == 'off' or len(cell.period) != 3:
            raise ValueError(f"{where}: note {cell.period!r} (669 has no note-off; notes C-3 to D#8).")
        note = _note_index(cell.period)
        sample = cell.instrument_idx - 1
        if not 0 <= note <= 63:
            raise ValueError(f"{where}: note {cell.period} is outside the 669 range C-3 to D#8.")
        if not 0 <= sample < 64:
            raise ValueError(f"{where}: a 669 note needs a sample number 1-64 (got {cell.instrument_idx}).")
        if volume is None or not 0 <= volume <= 15:
            raise ValueError(f"{where}: a 669 note needs a volume 0-15 (got {volume}).")
        first = note << 2 | sample >> 4
        if first >= 0xFE:
            raise ValueError(f"{where}: note D#8 with sample {cell.instrument_idx} cannot be stored "
                             "(669 stores D#8 only with samples 1-32).")
        return bytes([first, (sample & 0x0F) << 4 | volume, effect])

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        if pat.n_rows != 64 or pat.n_channels != 8:
            raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; "
                             "669 patterns are 64 x 8.")
        raw = getattr(pat, '_c669_raw', None)
        data = cast('list[list[S3MNote]]', cell_columns(pat, S3MNote()))   # 669 cells (the grid is not built)
        out = bytearray()
        for row in range(64):
            for ch in range(8):
                cell = data[ch][row]
                if raw is not None:
                    at = (row * 8 + ch) * 3
                    stored = raw[at:at + 3]
                    if _decode_cell(stored) == (cell.period, cell.instrument_idx, cell.volume, cell.effect):
                        out += stored    # unchanged: keep the bytes the player ignores
                        continue
                out += self._encode_cell(cell, p_idx, row, ch)
        return bytes(out)

    def _sample_header(self, smp: S3MSample, idx: int) -> bytes:
        length = len(smp.waveform)
        if length >= _MAX_SAMPLE_LENGTH:
            raise ValueError(f"Sample {idx} has {length} frames; 669 samples hold under 64 MiB.")
        name_raw = getattr(smp, '_c669_name_raw', None)
        if name_raw is None or name_raw.split(b'\x00', 1)[0].decode('latin-1') != smp.name:
            name = _encode_latin1(smp.name)
            if len(name) > 12:
                raise ValueError(f"Sample {idx} name {smp.name!r} is longer than 12 characters.")
            name_raw = name.ljust(13, b'\x00')
        loop = getattr(smp, '_c669_loop', None)
        if loop is None or _loop_of(length, *loop) != (smp.repeat_point, smp.repeat_len):
            if smp.repeat_len > 0 and smp.repeat_point < length:
                _check_field(f"Sample {idx} loop start", smp.repeat_point, 0, length)
                _check_loop_end(f"Sample {idx}", smp.repeat_point, smp.repeat_len, length)
                loop = (smp.repeat_point, smp.repeat_point + smp.repeat_len)
            else:
                loop = _NO_LOOP
        return name_raw + struct.pack('<3I', length, *loop)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a 669 module (the signature, message and unused table entries are kept).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        self._refuse_stereo_samples()   # (#304)
        orders = self._orders_for_save()
        n_patterns = self._stored_pattern_count()
        if n_patterns > self.MAX_PATTERNS:
            raise ValueError(f"669 files hold at most {self.MAX_PATTERNS} patterns ({n_patterns} stored).")
        used = [idx for idx, smp in enumerate(self.samples, start=1) if len(smp.waveform) or smp.name]
        n_samples = max([self._n_sample_headers] + used)
        if n_samples > 64:
            raise ValueError("669 files hold at most 64 samples.")
        for idx, smp in enumerate(self.samples[:n_samples], start=1):
            if len(smp.waveform) and (smp.is_16bit or getattr(smp.waveform, 'typecode', 'b') != 'b'):
                raise ValueError(f"Sample {idx} is 16-bit; 669 samples are 8-bit "
                                 "(convert it, for example with set_sample_pcm(..., sample_width=1)).")
        if self.signature not in ('if', 'JN'):
            raise ValueError(f"Invalid 669 signature {self.signature!r} (expected 'if' or 'JN').")

        speeds, breaks = bytearray(self._speeds_raw.ljust(128, b'\x00')), bytearray(self._breaks_raw.ljust(128, b'\x00'))
        for p_idx in range(n_patterns):
            pat = self.patterns[p_idx]
            speeds[p_idx] = getattr(pat, '_c669_speed', _DEFAULT_SPEED)
            breaks[p_idx] = getattr(pat, '_c669_break', _LAST_ROW)
        for idx in range(n_patterns, 128):
            # Readers may pair each order with the speed entry of the same index: keep it valid.
            if speeds[idx] > 15 or (orders[idx] < 128 and speeds[idx] == 0):
                speeds[idx] = _DEFAULT_SPEED
            if breaks[idx] > _LAST_ROW:
                breaks[idx] = _LAST_ROW
        for idx in range(128):
            if orders[idx] < 128 and speeds[idx] == 0:
                raise ValueError(f"Pattern {idx} has speed 0 (669: 1-15).")
        if not 0 <= self.restart_position < 128:
            raise ValueError(f"Invalid restart position {self.restart_position} (669: 0-127).")

        out = bytearray(self.signature.encode('latin-1'))
        out += self._message_for_save()
        out += bytes([n_samples, n_patterns, self.restart_position])
        out += bytes(orders) + bytes(speeds) + bytes(breaks)
        for idx, smp in enumerate(self.samples[:n_samples], start=1):
            out += self._sample_header(smp, idx)
        for p_idx in range(n_patterns):
            out += self._encode_pattern(self.patterns[p_idx], p_idx)
        for smp in self.samples[:n_samples]:
            out += bytes(b ^ 0x80 for b in bytes(array.array('b', smp.waveform)))
        return out
