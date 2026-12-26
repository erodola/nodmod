"""Scream Tracker 2 (STM) modules: load, edit, save, and time them.

STM is Scream Tracker 3's predecessor: 4 channels, 31 8-bit samples, up to 64
patterns of 64 rows, and S3M's effect letters ``A`` to ``J``. ``STMSong`` shares
S3M's cells, samples and editing API (it is not an :class:`S3MSong`: S3M's channel
table, header fields and file layout are S3M's own). What differs:

- ``Axy`` sets the speed (``x`` ticks per row) and the tick length, which
  Scream Tracker 2 works out from both digits (``A60`` plays at about 125 BPM;
  see :func:`nodmod.playback.st2_tempo`). There is no tempo command, so
  ``set_tempo`` is refused; the song starts with the header's ``tempo_byte``.
- Files from Scream Tracker 2.0-2.1 (``version_minor`` below 21) store that
  byte, and ``Axy``, as two decimal digits: cells keep the stored byte, and
  ``set_speed`` / ``set_default_speed`` write it the way the file's version reads it.
- ``Bxx`` does not jump at once: it sets the order that follows when the
  pattern ends (at the first ``Cxx`` break, or after row 63).
- No effect memory and no fine slides.
"""

from __future__ import annotations

import array
import copy
import struct
from typing import TypeVar, cast

from .playback import ORDER_END, RULES, TimingSetup, cell_columns, row_cells, st2_tempo
from .s3msong import _ScreamTrackerSong
from ._effect_helpers import _effect_helper
from .song import Song, _Padding, _check_fields, _check_loop_end, _cut_sample_text, _saved_volume, _frames_to_load
from ._song_util import _stored_text
from .types import FileSource, FileTarget, Pattern, S3MNote, S3MSample

__all__ = ['STMSong']

_HEADER_SIZE = 48
_SAMPLE_HEADER_SIZE = 32
_ORDER_END = 99          # order-list entry that ends the song (255 too)
_VERSIONS = (0, 10, 20, 21)
_NO_LOOP_END = 0xFFFF


def stm_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid Scream Tracker 2 module, or None if it is one.

    STM has no signature and few fixed bytes, so all of them are checked.
    """
    if len(data) < _HEADER_SIZE:
        return "the file is shorter than the 48-byte header"
    if len(data) >= 64 and data[60:64] == b'SCRM':
        return "it is a Scream Tracker Music Interface Kit (STX) file: load it with STXSong or load_song"
    if data[29] != 2:
        return f"file type {data[29]} (expected 2, a module)"
    if data[28] not in (0x1A, 2):
        return f"byte 28 is {data[28]:#04x} (expected 0x1A)"
    if data[30] != 2 or data[31] not in _VERSIONS:
        return f"version {data[30]}.{data[31]:02d} (expected 2.00, 2.10, 2.20 or 2.21)"
    if data[33] > 64:
        return f"{data[33]} patterns (at most 64)"
    if data[34] > 64 and data[34] != 0x58:
        return f"global volume {data[34]} (at most 64)"
    if any(c < 0x20 or c >= 0x7F for c in data[20:28]):
        return "the tracker name (bytes 20-27) is not printable text"
    orders = 64 if data[31] == 0 else 128
    if len(data) < _HEADER_SIZE + 31 * _SAMPLE_HEADER_SIZE + orders:
        return "the file ends inside the sample headers or the order list"
    for idx in range(31):
        if data[_HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE + 12] not in (0, 46):
            return f"sample {idx + 1} header is invalid"
    at = _HEADER_SIZE + 31 * _SAMPLE_HEADER_SIZE
    if any(order > 63 and order not in (_ORDER_END, 255) for order in data[at:at + orders]):
        return "the order list names patterns past 63"
    return None


def _hex_digits(byte: int) -> int:
    """A byte Scream Tracker 2.0-2.1 stores as two decimal digits (60 for 0x60), as later versions read it."""
    return (((byte // 10) << 4) + byte % 10) & 0xFF


class _ScreamTracker2Song(_ScreamTrackerSong[S3MNote]):
    """What STM and STX share (internal): Scream Tracker 2's 4 channels, speed byte and timing."""

    _FORMAT_NAME = 'STM'   # in error messages
    _MAX_ORDERS = 128       # STM 2.10-2.21 and STX (STM 2.00 files hold 64: checked on save)

    ROWS = 64
    MAX_CHANNELS = 4
    MAX_SAMPLES = 31
    MAX_PATTERNS = 64
    _MAX_PATTERNS = MAX_PATTERNS
    _SAMPLE_WIDTHS = (1,)   # STM and STX samples are 8-bit
    _NOTE_OCTAVES = (0, 5)
    _RATE_NOTE = 'C-2'    # c2spd is the rate of C-2 (S3M's C-4)
    _S3M_LOOP_RULES = False   # see _ScreamTrackerSong.validate_sample_loop

    def _played_rate(self, smp, sample_idx: int) -> int:
        """An STM rate plays as stored (0 as 8363 Hz), without S3M's 1024 Hz floor."""
        return self._stored_rate(smp, sample_idx) or 8363
    _EFFECT_LETTERS = 'ABCDEFGHIJKLMNO'   # K-O can be entered in Scream Tracker 2 but do nothing
    _UNNAMED_EFFECTS = False
    _CELL_INSTRUMENT_MAX = 31
    _STORES_SAMPLE_FILENAME = False
    _EFFECT_EXAMPLE = 'A60'
    GLOBAL_EFFECTS = frozenset({'A', 'B', 'C'})
    _INITIAL_TEMPO_MIN = 0

    def __init__(self) -> None:
        super().__init__()
        self.tracker_name = '!Scream!'
        self.tempo_byte = 0x60
        self.global_volume = 64
        self.order_list_raw: list[int] = []
        self._n_channels = 4
        self.add_pattern()

    # Fixed layout ------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Always 4: Scream Tracker 2 has four channels."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        if n != 4:
            raise NotImplementedError(f"{self._FORMAT_NAME} files have 4 channels.")

    def set_n_channels(self, n: int) -> None:
        self.n_channels = n

    def add_channel(self, count: int = 1) -> None:
        raise NotImplementedError(f"{self._FORMAT_NAME} files have 4 channels.")

    def remove_channel(self, channel: int) -> None:
        raise NotImplementedError(f"{self._FORMAT_NAME} files have 4 channels.")

    def add_pattern(self, n_rows: int = ROWS) -> int:
        if n_rows != self.ROWS:
            raise ValueError(f"{self._FORMAT_NAME} patterns have 64 rows.")
        return super().add_pattern(n_rows)

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        self._get_sequence_pattern(sequence_idx)    # raises IndexError for a bad position
        if n_rows != self.ROWS:
            raise ValueError(f"{self._FORMAT_NAME} patterns have 64 rows.")

    # The raw order list is padding around pattern_seq.
    _DIFF_SKIP = _ScreamTrackerSong._DIFF_SKIP | {'order_list_raw'}

    # Speed and tempo ---------------------------------------------------------

    def _speed_byte(self, raw: int) -> int:
        """A stored ``Axy`` / tempo byte as Scream Tracker 2.21 reads it (STM files before 2.21 differ)."""
        return raw

    def _stored_speed_byte(self, value: int) -> int:
        """The byte to store for ``Axy`` value ``value``."""
        return value

    def _initial_speed_byte(self) -> int:
        return self._speed_byte(self.tempo_byte) or 0x60

    @property
    def initial_speed(self) -> int:
        """Ticks per row at the start of the song (the high digit of ``tempo_byte``)."""
        return max(self._initial_speed_byte() >> 4, 1)

    @initial_speed.setter
    def initial_speed(self, value: int) -> None:
        self.set_default_speed(value)

    @property
    def initial_tempo(self) -> float:
        """Tempo (BPM) at the start of the song, as Scream Tracker 2 times ``tempo_byte``."""
        return st2_tempo(self._initial_speed_byte())

    @initial_tempo.setter
    def initial_tempo(self, value) -> None:
        self.set_default_tempo(value)

    def set_default_speed(self, speed: int) -> None:
        """Set the ticks per row the song starts with (1-15), keeping the tick-length digit."""
        speed = self._check_range("speed", speed, 1, 15)
        self.tempo_byte = self._stored_speed_byte(speed << 4 | (self._initial_speed_byte() & 0x0F))

    def set_default_tempo(self, bpm) -> None:
        raise NotImplementedError(f"{self._FORMAT_NAME} files have no tempo setting: tempo_byte (xy) sets the speed (x) and "
                                  "a tick length worked out from x and y; set tempo_byte or use set_default_speed.")

    @_effect_helper
    def set_speed(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Set the speed in ticks per row (1-15) with ``Ax0``, which plays at about 125 BPM."""
        ticks = self._check_range("ticks per row", ticks, 1, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'speed', self._stored_speed_byte(ticks << 4),
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """STM has no tempo command (``Axy`` sets the speed and the tick length): refused."""
        raise NotImplementedError(f"{self._FORMAT_NAME} files have no tempo command: Axy sets the speed (x) and a tick length "
                                  "worked out from x and y; write it with set_effect(..., 'Axy').")

    set_bpm = set_tempo
    set_ticks_per_row = set_speed

    def scale_tempo(self, factor: float) -> list[str]:
        raise NotImplementedError(f"{self._FORMAT_NAME} tempos come from each Axy's speed and tick-length digits; "
                                  "they cannot be multiplied by a factor.")

    @staticmethod
    def get_bpm(note_or_effect) -> float | None:
        """The tempo an ``Axy`` effect sets (Scream Tracker 2.21 reading), or ``None``."""
        command, value = Song._letter_effect(note_or_effect)
        return st2_tempo(value) if command == 'A' and value else None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed an ``Axy`` effect sets (``x``, Scream Tracker 2.21 reading), or ``None``."""
        command, value = Song._letter_effect(note_or_effect)
        return max(value >> 4, 1) if command == 'A' and value else None

    # Samples -------------------------------------------------------------------

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data (8-bit: STM stores no 16-bit samples). See :meth:`S3MSong.set_sample_pcm`."""
        from .pcm import _integer_width
        if sample_width == 2 or _integer_width(pcm) == 2:
            raise ValueError(f"{self._FORMAT_NAME} samples are 8-bit; give 8-bit data (sample_width=1).")
        super().set_sample_pcm(sample_idx, pcm, sample_width=1 if sample_width is None and
                               _integer_width(pcm) is None else sample_width)

    # Timing --------------------------------------------------------------------

    _TIMING_RULES = RULES['stm']

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (Scream Tracker 2 rules).

        ``Bxx`` becomes a jump on the pattern's first ``Cxx`` row (or
        row 63, on a channel with no effect there, else on an earlier row), merges
        ``Bxx`` + ``C00`` into the jump, reads ``Cxx`` rows as ``(x * 16) * 10 + y``
        (wrapping at 256) and drops ``A00``. The song ends at the first end
        marker (99 or 255) reached in order; a ``Bxx`` can jump past it, to the
        orders stored there.
        """
        seq = list(self.pattern_seq)
        raw = list(self.order_list_raw)
        stop = next((i for i, order in enumerate(raw) if order in (_ORDER_END, 255)), len(raw))
        orders = [ORDER_END if order in (_ORDER_END, 255) else order for order in raw] if raw[:stop] == seq else seq
        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        converted: dict[int, list[list[tuple[int, str, int]]]] = {}

        def convert(pat: Pattern) -> list[list[tuple[int, str, int]]]:
            rows: list[list[tuple[int, str, int]]] = [[] for _ in range(pat.n_rows)]
            free = [[True] * pat.n_channels for _ in range(pat.n_rows)]
            break_pos, break_row = None, 63
            for row in range(pat.n_rows):
                for ch, cell in row_cells(pat, row):
                    effect = cell.effect
                    if len(effect) != 3:
                        continue
                    letter, param = effect[0], int(effect[1:], 16)
                    if letter == 'A':
                        param = self._speed_byte(param)
                        if param:
                            rows[row].append((ch, 'A', param))
                            free[row][ch] = False
                    elif letter == 'B':
                        break_pos, break_row = param, 63
                    elif letter == 'C':
                        param = ((param & 0xF0) * 10 + (param & 0x0F)) & 0xFF
                        if break_pos is not None and param == 0:
                            rows[row].append((ch, 'B', break_pos))
                            break_pos = None
                        else:
                            rows[row].append((ch, 'C', param))
                        free[row][ch] = False
                        break_row = min(break_row, row)
                    elif letter in 'DI' or (letter in 'EFGHJ' and param):
                        free[row][ch] = False  # other commands (and K-O) leave the effect slot free
            if break_pos is not None:
                row = min(break_row, pat.n_rows - 1)
                while row >= 0 and not any(free[row]):
                    row -= 1
                if row >= 0:
                    rows[row].append((free[row].index(True), 'B', break_pos))
                    rows[row].sort()
            return rows

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            rows = converted.get(id(pat))
            if rows is None:
                rows = converted[id(pat)] = convert(pat)
            return rows[row]

        return TimingSetup(
            rules=self._timing_rules(),
            orders=orders,
            patterns=patterns,
            commands=commands,
            tick_duration=self.get_tick_duration,
            speed=self.initial_speed,
            tempo=self.initial_tempo,
        )

    # Loading -------------------------------------------------------------------

    # Saving --------------------------------------------------------------------

    _STORES_END_MARKERS = True

    def _sequence_changed(self) -> None:
        """Apply an edit of ``pattern_seq`` to the stored order list, keeping the entries after its end marker.

        A ``Bxx`` can jump past the end marker (99 or 255) to the orders stored there, so they stay.
        """
        raw = list(self.order_list_raw)
        stop = next((i for i, order in enumerate(raw) if order in (_ORDER_END, 255)), len(raw))
        self.order_list_raw = list(self.pattern_seq) + raw[stop:]


_STMSongT = TypeVar('_STMSongT', bound='STMSong')   # copy() returns the song's own class


def _sample_span(header: bytes, size: int, padding: _Padding | None) -> tuple[int, int, int, tuple[int, int] | None]:
    """``(offset, length, frames kept, loop)`` of a sample header in a file of ``size`` bytes, as
    :meth:`STMSong.load` reads it (the probe too): the length covers a loop running past it, and the zeros
    for a part past the end of the file count against ``padding`` (see ``_Padding``); ``loop`` is
    ``(start, length)``, or None for none."""
    offset_para, length, loop_start, loop_end = struct.unpack_from('<4H', header, 14)
    if length < 2:
        length = 0
    loop = None
    if loop_start < length and loop_end > loop_start and loop_end != _NO_LOOP_END:
        length = max(length, loop_end)   # ST2 lets a loop run past the sample into the next one's data
        loop = (loop_start, loop_end - loop_start)
    offset = offset_para << 4
    kept = _frames_to_load(length, size - offset, 1, padding) if length and _HEADER_SIZE < offset < size else length
    return offset, length, kept, loop


class STMSong(_ScreamTracker2Song):
    """A Scream Tracker 2 module (``.stm``). See the module docstring for how it differs from S3M."""

    def __init__(self) -> None:
        """Create an empty Scream Tracker 2.21 module: 4 channels, one pattern, speed 6 at 125 BPM."""
        super().__init__()
        self.dos_eof = 0x1A
        self.file_type = 2
        self.version_major = 2
        self.version_minor = 21
        self._header_reserved = bytes(13)

    _MAX_SAMPLE_NAME = 12        # the sample header's name field
    _MAX_SAMPLE_RATE = 0xFFFF    # a 16-bit rate field

    def copy(self: _STMSongT) -> _STMSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    @property
    def file_extension(self) -> str:
        """File extension used when saving STM songs."""
        return 'stm'

    def _tracker_text(self) -> str:
        return self.tracker_name.strip()

    def _speed_byte(self, raw: int) -> int:
        """A stored ``Axy`` / tempo byte as Scream Tracker 2.21 reads it (hex digits)."""
        return raw if self.version_minor >= 21 else _hex_digits(raw)

    def _stored_speed_byte(self, value: int) -> int:
        """The byte to store for ``Axy`` value ``value`` (decimal digits before version 2.21)."""
        if self.version_minor >= 21:
            return value
        x, y = value >> 4, value & 0x0F
        if x > 9 or y > 9:
            raise ValueError(f"Scream Tracker 2.{self.version_minor:02d} files store Axy as two decimal "
                             f"digits: {value:02X} cannot be stored (x and y must be 0-9).")
        return x * 10 + y

    def _sample_frame_limit(self, is_16bit: bool) -> int | None:
        return 0xFFFF

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Scream Tracker 2 module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = stm_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a Scream Tracker 2 module: {problem}.")
        self.load_warnings = []
        self.artist = ""
        self._songname_raw = bytes(data[:20])     # saved as loaded while it reads as the name
        self.songname = self._decode_text(self._songname_raw)
        self.tracker_name = data[20:28].decode('latin-1')
        (self.dos_eof, self.file_type, self.version_major, self.version_minor,
         self.tempo_byte, n_patterns, self.global_volume) = data[28:35]
        self._header_reserved = bytes(data[35:48])

        pos = _HEADER_SIZE
        headers = []
        for _ in range(31):
            header = data[pos:pos + _SAMPLE_HEADER_SIZE]
            pos += _SAMPLE_HEADER_SIZE
            headers.append(header)          # (byte 12: checked by stm_header_problem)

        n_orders = 64 if self.version_minor == 0 else 128
        self.order_list_raw = list(data[pos:pos + n_orders])
        pos += n_orders                     # (orders past 63: refused by stm_header_problem)
        seq = []
        for order in self.order_list_raw:
            if order in (_ORDER_END, 255):
                break
            seq.append(order)

        self.patterns = []
        for p_idx in range(n_patterns):
            cells: dict[int, dict[int, S3MNote]] = {}
            pos = self._read_pattern(data, pos, cells, p_idx)
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            self.patterns.append(Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, cells))
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        padding = _Padding(len(data))
        self.samples = [self._read_sample(data, header, idx, padding) for idx, header in enumerate(headers, start=1)]
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    def _read_pattern(self, data: bytes, pos: int, cells: dict[int, dict[int, S3MNote]], p_idx: int) -> int:
        """Read one pattern (64 rows of 4 cells) starting at ``pos`` into ``cells`` (by channel, then row);
        return the position after it."""
        end = len(data)
        for row in range(64):
            for ch in range(4):
                if pos >= end:
                    self.load_warnings.append(f"The file ends inside pattern {p_idx}; the rest of it is empty.")
                    return pos
                note = data[pos]
                pos += 1
                if note == 0xFC:
                    continue                     # one byte: an empty cell
                cell = cells.setdefault(ch, {})[row] = S3MNote()
                if note == 0xFD:
                    cell.period = 'off'          # one byte: a note cut
                    continue
                if note == 0xFB:
                    ins_vol = vol_cmd = param = 0  # one byte: note 0, volume 0
                    note = 0
                else:
                    if pos + 3 > end:
                        self.load_warnings.append(f"The file ends inside pattern {p_idx}; the rest of it is empty.")
                        return end
                    ins_vol, vol_cmd, param = data[pos:pos + 3]
                    pos += 3
                if note == 0xFE:
                    cell.period = 'off'
                elif note < 0x60:
                    cell.period = self._decode_note_value(note)
                cell.instrument_idx = ins_vol >> 3
                volume = (ins_vol & 0x07) | ((vol_cmd & 0xF0) >> 1)
                cell.volume = volume if volume <= 64 else -1
                command = vol_cmd & 0x0F
                cell.effect = f"{self._EFFECT_LETTERS[command - 1]}{param:02X}" if command else ''
        return pos

    def _read_sample(self, data: bytes, header: bytes, idx: int, padding: _Padding | None = None) -> S3MSample:
        smp = S3MSample()
        smp._stm_name_raw = bytes(header[:12])
        smp.name = self._decode_text(smp._stm_name_raw)
        smp.filename = ''
        smp._stm_zero, smp._stm_disk = header[12], header[13]
        smp.volume = min(header[22], 64)
        smp._stm_reserved = header[23]
        smp.c2spd = struct.unpack_from('<H', header, 24)[0]
        smp._stm_reserved3 = bytes(header[26:32])
        offset, length, kept, loop = _sample_span(header, len(data), padding)
        if loop is not None:
            smp.repeat_point, smp.repeat_len = loop
        if length and offset > _HEADER_SIZE and offset < len(data):
            if kept < length:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx}", length, kept))
                length = kept
                if smp.repeat_point + smp.repeat_len > length:
                    smp.repeat_len = max(0, length - smp.repeat_point)
                    if smp.repeat_len < 2:
                        smp.repeat_point = smp.repeat_len = 0
            raw = data[offset:offset + length]
            if len(raw) < length:
                self.load_warnings.append(f"Sample {idx} is cut short by the end of the file; the missing part is silent.")
                raw += bytes(length - len(raw))
            smp.waveform = array.array('b', raw)
            if padding is not None:            # data other samples read too counts (see _Padding)
                padding.claim(offset, offset + length, length)
        elif length:
            self.load_warnings.append(f"Sample {idx} points past the end of the file; it is empty.")
            smp.repeat_point = smp.repeat_len = 0
        smp.instrument_type = 1 if len(smp.waveform) else 0
        return smp

    def _decode_note_value(self, note_value: int) -> str:
        if note_value >= 0x60:
            return ''
        return super()._decode_note_value(note_value)

    def _encode_note_value(self, period: str) -> int:
        if period == '':
            return 0xFF
        if period == 'off':
            return 0xFE
        index = Song.PERIOD_SEQ.index(period[:2]) + 12 * int(period[2])
        if index >= 72:  # a loaded note whose semitone digit carried into octave 6
            if index > 75:
                raise ValueError(f"Note {period} is above the STM range (C-0 to B-5).")
            return 0x50 | (index - 60)
        return (index // 12) << 4 | index % 12

    def _orders_for_save(self) -> list[int]:
        n_orders = 64 if self.version_minor == 0 else 128
        seq = list(self.pattern_seq)
        if len(seq) > n_orders:
            raise ValueError(f"Pattern sequence too long ({len(seq)}): this STM version holds {n_orders} orders.")
        self._check_saved_orders(self.MAX_PATTERNS - 1)
        raw = list(self.order_list_raw)
        stop = next((i for i, order in enumerate(raw) if order in (_ORDER_END, 255)), len(raw))
        if raw[:stop] != seq:
            raw = seq
        # the entries after the end marker are kept (a Bxx may jump there), as many as the file holds
        return (raw + [_ORDER_END] * n_orders)[:n_orders]

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a Scream Tracker 2 module (the file's version and header bytes are kept).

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
            raise ValueError(f"STM files hold at most {self.MAX_PATTERNS} patterns ({n_patterns} stored).")
        for idx, smp in enumerate(self.samples, start=1):
            if len(smp.waveform) and (smp.is_16bit or getattr(smp.waveform, 'typecode', 'b') != 'b'):
                raise ValueError(f"Sample {idx} is 16-bit; STM samples are 8-bit "
                                 "(convert it, for example with set_sample_pcm(..., sample_width=1)).")
            if len(smp.waveform) > 0xFFFF:
                raise ValueError(f"Sample {idx} has {len(smp.waveform)} frames; STM samples hold at most 65535.")
            if not 0 <= smp.c2spd <= 0xFFFF:
                raise ValueError(f"Sample {idx} rate {smp.c2spd} does not fit an STM header (at most 65535 Hz).")

        _check_fields(lambda: "Song", ((name.replace('_', ' '), getattr(self, name), 0, 0xFF)
                                       for name in ('dos_eof', 'file_type', 'version_major', 'version_minor')))
        out = bytearray()
        out += _stored_text(getattr(self, '_songname_raw', None), self.songname, 20)
        out += self.tracker_name.encode('latin-1', errors='replace')[:8].ljust(8, b' ')
        out += bytes([self.dos_eof, self.file_type, self.version_major, self.version_minor,
                      self.tempo_byte & 0xFF, n_patterns, self.global_volume & 0xFF])
        out += self._header_reserved[:13].ljust(13, b'\x00')
        sample_headers_at = len(out)
        out += bytes(31 * _SAMPLE_HEADER_SIZE)
        out += bytes(orders)
        for p_idx in range(n_patterns):
            pat = self.patterns[p_idx]
            if pat.n_rows != 64 or pat.n_channels != 4:
                raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; "
                                 "STM patterns are 64 x 4.")
            cells = cast('list[list[S3MNote]]', cell_columns(pat, S3MNote()))   # STM cells (the grid is not built)
            for row in range(64):
                for ch in range(4):
                    out += self._encode_cell(cells[ch][row], p_idx, row, ch)

        for idx, smp in enumerate(self.samples, start=1):
            data = bytes(array.array('b', smp.waveform)) if len(smp.waveform) else b''
            offset = 0
            if data:
                out += bytes(-len(out) % 16)
                offset = len(out)
                if offset >> 4 > 0xFFFF:
                    raise ValueError("The STM file would be over 1 MB: sample data must start below 1 MB.")
                out += data
            struct.pack_into('32s', out, sample_headers_at + (idx - 1) * _SAMPLE_HEADER_SIZE,
                             self._encode_sample_header(smp, offset >> 4))
        return out

    def _encode_cell(self, cell: S3MNote, p_idx: int, row: int, ch: int) -> bytes:
        try:
            note = self._encode_note_value(cell.period)
        except ValueError as exc:
            raise ValueError(f"Pattern {p_idx}, row {row}, channel {ch}: {exc}") from None
        instrument = cell.instrument_idx
        if not 0 <= instrument <= 31:
            raise ValueError(f"Pattern {p_idx}, row {row}, channel {ch}: sample {instrument} (STM: 1-31).")
        volume = cell.volume if 0 <= cell.volume <= 64 else 65
        command, param = 0, 0
        if cell.effect:
            command = self._EFFECT_LETTERS.find(cell.effect[0]) + 1
            if command == 0 or len(cell.effect) != 3:
                raise ValueError(f"Pattern {p_idx}, row {row}, channel {ch}: effect {cell.effect!r} (STM: A-O).")
            param = int(cell.effect[1:], 16)
        return bytes([note, instrument << 3 | (volume & 0x07), (volume & 0x78) << 1 | command, param])

    def _encode_sample_header(self, smp: S3MSample, offset_para: int) -> bytes:
        length = len(smp.waveform)
        if smp.repeat_len > 0 and smp.repeat_point < length:
            _check_fields(lambda: self._sample_label(smp), (('loop start', smp.repeat_point, 0, length),))
            _check_loop_end(self._sample_label(smp), smp.repeat_point, smp.repeat_len, length)
            loop_start, loop_end = smp.repeat_point, smp.repeat_point + smp.repeat_len
            if loop_end == _NO_LOOP_END:   # the field's no-loop mark: a loop ends at frame 65534 at most
                raise ValueError(f"{self._sample_label(smp)} loop ({smp.repeat_point}, {smp.repeat_len}) ends at "
                                 f"frame {_NO_LOOP_END}, which STM files store as no loop (at most 65534).")
        else:
            loop_start, loop_end = 0, _NO_LOOP_END
        return (_stored_text(getattr(smp, '_stm_name_raw', None), smp.name, 12)
                + bytes([getattr(smp, '_stm_zero', 0), getattr(smp, '_stm_disk', 0)])
                + struct.pack('<4H', offset_para, length, loop_start, loop_end)
                + bytes([_saved_volume(self._sample_label(smp), smp.volume), getattr(smp, '_stm_reserved', 0)])
                + struct.pack('<H', smp.c2spd)
                + getattr(smp, '_stm_reserved3', bytes(6))[:6].ljust(6, b'\x00'))
