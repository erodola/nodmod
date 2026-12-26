"""MultiTracker (MTM) modules: load, edit, save, and time them.

MTM is a multi-channel ProTracker variant: up to 32 channels, 63 samples (8- or
16-bit), patterns of 1-64 rows and ProTracker's effects (``0xy``-``Fxx``). ``MTMSong``
shares MOD's cells, samples and editing API (not ``MODSong`` itself: MOD's format
tag, Soundtracker support, restart position and period tables are MOD's own).
What differs:

- Notes are numbered from ``C#3`` to ``D#8`` (octave numbers as in MOD).
- MultiTracker does not play ``8xx`` panning (it has ``E8x``), ``E0x``, ``E3x``,
  ``E4x``, ``E6x`` pattern loops, ``E7x`` or ``EFx``: they load and save, and the
  timing ignores them.
- Each channel has a default panning (``channel_panning``, 0-15).
- In MultiTracker, ``Fxx`` speed commands reset the tempo to 125 and tempo
  commands reset the speed to 6. The timing plays a file that way when it has
  both kinds and never on the same row (other players of the time did not reset).
- The song message (``message``) is kept, in lines of up to 39 characters (a NUL inside a line shows as a
  space).
- Patterns are stored as shared tracks; saving stores each distinct track once.
  Every pattern has the same number of rows (``rows_per_pattern``, 64 in files
  MultiTracker writes; :meth:`MTMSong.set_rows_per_pattern` changes it).
- Samples are 8-bit, or 16-bit (``array('h')`` waveforms), as bit 0 of
  the sample attribute says. Cells name samples 1-63; sample headers past
  the 63rd (which no cell can play) are kept as they are.
"""

from __future__ import annotations

import array
import copy
import dataclasses
import functools
import struct
import sys
from typing import Any, Iterable, TypeVar

from ._effect_helpers import _old_pattern_keyword
from .modsong import _ProTrackerSong, _first_played_pattern, _is_blank
from .playback import RULES, TimingSetup, row_cells
from .song import Song, _Padding, _check_field, _check_fields, _check_loop_end, _cut_sample_text, _saved_volume, _encode_latin1, _encode_name, _frames_to_load
from .types import FileSource, FileTarget, Note, Pattern, Sample

__all__ = ['MTMSong']

_HEADER_SIZE = 66
_SAMPLE_HEADER_SIZE = 37
_TRACK_SIZE = 192          # 64 rows of 3 bytes (shorter patterns read the first rows)
_LINE = 40                 # song message: 39 characters and a NUL per line
_FIRST_NOTE = 37           # note 1 is C#3 (note index 37)
_LAST_NOTE = 99            # note 63 is D#8
_SIGN_FLIP = bytes(b ^ 0x80 for b in range(256))
_UNPLAYED_EXTENDED = frozenset({0x0, 0x3, 0x4, 0x6, 0x7, 0xF})  # Exy MultiTracker ignores


def mtm_header_problem(data: bytes, size: int | None = None) -> str | None:
    """Why ``data`` is not an MTM module nodmod loads, or None if it is one. ``data`` may be only the
    start of a module of ``size`` bytes (default: all of it), holding its 66-byte header."""
    if len(data) < _HEADER_SIZE or data[:3] != b'MTM':
        return "no MTM signature"
    if data[3] >= 0x20:
        return f"version {data[3] >> 4}.{data[3] & 0x0F} (expected 1.x)"
    n_tracks, last_pattern, last_order, comment_size, n_samples, _, rows, n_channels = \
        struct.unpack_from('<HBBHBBBB', data, 24)
    if last_order > 127:
        return f"{last_order + 1} orders (at most 128)"
    if not 1 <= n_channels <= 32:
        return f"{n_channels} channels (expected 1-32)"
    if rows > 64:
        return f"patterns of {rows} rows (at most 64)"
    needed = (_HEADER_SIZE + _SAMPLE_HEADER_SIZE * n_samples + 128 + _TRACK_SIZE * n_tracks
              + 64 * (last_pattern + 1) + comment_size)
    if (len(data) if size is None else size) < needed:
        return "the file ends before its sample data"
    return None


@functools.lru_cache(maxsize=4096)
def _played_command(effect: str) -> tuple[str, int] | None:
    """The command played for an MTM effect text, as ``('F', 6)`` (None: no command)."""
    parsed = Song._timing_effect(effect) if effect else None
    if parsed:
        command, param = parsed
        if command == '8' or (command == 'E' and param >> 4 in _UNPLAYED_EXTENDED) or (command == '0' and param == 0):
            return None
    return parsed


def _note_name(index: int) -> str:
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _note_index(note: str) -> int:
    """``'C-0'`` -> 0, ``'C#3'`` -> 37 (-1 for text that is not a note)."""
    if len(note) != 3 or note[:2] not in Song.PERIOD_SEQ or not note[2].isdigit():
        return -1
    return Song.PERIOD_SEQ.index(note[:2]) + 12 * int(note[2])


def _signed_finetune(nibble: int) -> int:
    return nibble - 16 if nibble >= 8 else nibble


def _decode_pcm(raw: bytes, wide: bool) -> array.array:
    """Unsigned 8-bit, or unsigned 16-bit little-endian, sample data as signed values (a last odd byte of
    16-bit data is dropped)."""
    if not wide:
        return array.array('b', raw.translate(_SIGN_FLIP))
    data = bytearray(raw[:len(raw) & ~1])          # (a file cut inside a frame: its odd byte is dropped)
    data[1::2] = data[1::2].translate(_SIGN_FLIP)
    pcm = array.array('h')
    pcm.frombytes(bytes(data))
    if sys.byteorder == 'big':
        pcm.byteswap()
    return pcm


def _encode_pcm(waveform: array.array) -> bytes:
    """Signed sample values as MTM stores them (unsigned; 16-bit little-endian)."""
    if waveform.typecode != 'h':
        return bytes(array.array('b', waveform)).translate(_SIGN_FLIP)
    pcm = array.array('h', waveform)
    if sys.byteorder == 'big':
        pcm.byteswap()
    data = bytearray(pcm.tobytes())
    data[1::2] = data[1::2].translate(_SIGN_FLIP)
    return bytes(data)


_MTMSongT = TypeVar('_MTMSongT', bound='MTMSong')   # copy() returns the song's own class


class MTMSong(_ProTrackerSong[Note]):
    """A MultiTracker module (``.mtm``). See the module docstring for how it differs from MOD."""

    _FORMAT_NAME = 'MTM'   # in error messages

    # MTM notes play from MOD's period table with the NTSC clock: C-5 at 8363 Hz,
    # not MOD's 8287 (sample rates, WAV import/export and durations use these).
    _PERIOD_CLOCK = 7159090.5
    _C5_RATE = 8363

    @staticmethod
    def _sample_can_be_16bit(sample: Sample) -> bool:
        return True   # MTM samples are 8- or 16-bit (the waveform's type says which)

    def _sample_loop_above(self, smp: Any) -> int:
        """A loop is on when it is above 4 bytes: 4 frames of an 8-bit sample, 2 of a 16-bit one."""
        return 2 if smp.waveform.typecode == 'h' else 4

    @staticmethod
    def _sample_is_16bit(sample: Sample) -> bool:
        return sample.waveform.typecode == 'h'

    _NOTE_OCTAVES = (3, 8)
    _CELL_INSTRUMENT_MAX = 63
    SAMPLES = 63
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'EE'})
    MAX_SAMPLE_BYTES = 0xFFFFFFFF
    MAX_PATTERNS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _DEFAULT_PANNING = (0x04, 0x0C)

    def __init__(self) -> None:
        """Create an empty 4-channel MultiTracker module with one pattern."""
        super().__init__()
        self.version = 0x10
        self.message = ''
        self.channel_panning = [self._DEFAULT_PANNING[ch % 2] for ch in range(32)]
        self._attribute = 0
        self._rows_byte = 64
        self._order_raw = b''
        self._message_raw = b''
        self._n_sample_headers = 31
        self._extra_samples: list[tuple[bytes, bytes]] = []   # headers past the 63rd, and their data
        self.samples = [Sample() for _ in range(self.SAMPLES)]

    @property
    def file_extension(self) -> str:
        """File extension used when saving MTM songs."""
        return 'mtm'

    def _tracker_text(self) -> str:
        return f"MultiTracker {self.version >> 4}.{self.version & 0x0F}"

    def copy(self: _MTMSongT) -> _MTMSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Notes ---------------------------------------------------------------------

    def _canonical_note(self, period: object) -> str:
        note = super()._canonical_note(period)
        if note and not _FIRST_NOTE <= _note_index(note) <= _LAST_NOTE:
            raise ValueError(f"Invalid MTM note {period!r}: expected a note from C#3 to D#8, or '' for none.")
        return note

    # Song settings (MTM files store no restart position: the song restarts at order 0) ---

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's starting panning, 0 (left) to 255 (right), stored in 16 steps (``channel_panning``)."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        panning = self._check_range("panning", panning, 0, 255)
        self.channel_panning[channel] = panning >> 4

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's starting panning, 0-255."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        return (self.channel_panning[channel] & 0x0F) * 16 + 8

    def remove_channel(self, channel: int) -> None:
        super().remove_channel(channel)
        del self.channel_panning[channel]
        self.channel_panning.append(self._DEFAULT_PANNING[len(self.channel_panning) % 2])

    def add_pattern(self) -> int:
        rows = self.rows_per_pattern
        index = super().add_pattern()
        if rows != 64:
            self.patterns[index] = Pattern._from_cells(rows, self.n_channels, Note, {})
        return index

    @property
    def rows_per_pattern(self) -> int:
        """The number of rows of every pattern (1-64; MultiTracker writes 64)."""
        return self.patterns[0].n_rows if self.patterns else 64

    def set_rows_per_pattern(self, n_rows: int) -> None:
        """Give every pattern ``n_rows`` rows (1-64), cutting rows off the end or adding empty ones.

        MTM files store one row count for all patterns; MultiTracker itself
        writes 64, but other counts play as stored.
        """
        n_rows = self._check_range("rows per pattern", n_rows, 1, 64)
        for pat in self.patterns:
            for column in pat.data:
                del column[n_rows:]
                column.extend(Note() for _ in range(n_rows - len(column)))
            pat.n_rows = n_rows
        self._on_mutation()

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        if self.patterns and pat.n_rows != self.rows_per_pattern:
            raise ValueError(f"Source pattern {src_pattern_idx} has {pat.n_rows} rows; MTM patterns all have "
                             f"{self.rows_per_pattern} here (see set_rows_per_pattern).")

    @_old_pattern_keyword    # called ``pattern`` before 1.1.8
    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """MTM patterns all have the same length: refused unless ``n_rows`` is it (see :meth:`set_rows_per_pattern`).

        The sequence position is checked even when the row count matches, as in every other format.
        """
        if n_rows != self.rows_per_pattern:
            raise ValueError(f"MTM patterns all have {self.rows_per_pattern} rows; "
                             "use set_rows_per_pattern to change them all.")
        self._get_sequence_pattern(sequence_idx)

    # Timing --------------------------------------------------------------------

    def _multitracker_reset(self) -> bool:
        """Whether speed commands also set tempo 125 and tempo commands speed 6 (see the module docstring).

        A file plays that way when it has speed and tempo commands but never
        both on one row.
        """
        has_speed = has_tempo = same_row = False
        for pat in self.patterns:
            for row in range(pat.n_rows):
                speed = tempo = False
                for _, cell in row_cells(pat, row):
                    command = _played_command(cell.effect)
                    if command and command[0] == 'F':
                        if command[1] < 0x20:
                            speed = True
                        else:
                            tempo = True
                has_speed |= speed
                has_tempo |= tempo
                same_row |= speed and tempo
        return has_speed and has_tempo and not same_row

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        write = super()._scaled_initial_tempo(factor, errors, notes)
        if write is None:
            return None

        def write_keeping_the_rule_off() -> None:
            pat = _first_played_pattern(self)            # where write() puts the tempo (not None: it has one)
            assert pat is not None
            row0 = [pat.data[ch][0].effect for ch in range(pat.n_channels)]
            write()
            if not self._multitracker_reset():
                return
            # A song with speed commands only, none on its first row: the new tempo would turn
            # MultiTracker's rule on. Speed 6 (the starting speed) on the same row keeps it off.
            free = [ch for ch in range(pat.n_channels) if not pat.data[ch][0].effect]
            if free and any(pat.data[ch][0].effect != row0[ch] for ch in range(pat.n_channels)):
                pat.data[free[0]][0].effect = 'F06'
                self._on_mutation()
                notes.append(f"F06 (the starting speed) was written on row 0 (channel {free[0]}) next to the "
                             "starting tempo, so MultiTracker's speed/tempo rule stays off")
        return write_keeping_the_rule_off

    def _check_tempo_scalable(self) -> None:
        self._reset_before_scaling = self._multitracker_reset()

    def _check_tempo_scaled(self) -> None:
        if self._multitracker_reset() != self.__dict__.pop('_reset_before_scaling', None):
            raise ValueError("The scaled song would play by MultiTracker's speed/tempo rules (speed commands "
                             "setting tempo 125), as the original does not: the tempo written on its first row "
                             "is never on a row with a speed command. Set the tempo on such a row first.")

    def _implied_speed_and_tempo(self, pat: Pattern, row: int) -> tuple[int, str] | None:
        """``(channel, effect)`` that MultiTracker's speed/tempo rule adds on this row, or None.

        The rule is on when :meth:`_multitracker_reset` is True: the row's first
        ``Fxx`` decides (a speed adds ``F7D``, tempo 125; a tempo adds ``F06``),
        on the row's first channel without a played effect. None when the row
        has no ``Fxx`` or no such channel.
        """
        first_kind = free = None
        played = {channel: _played_command(cell.effect) for channel, cell in row_cells(pat, row)}
        for channel in range(pat.n_channels):
            command = played.get(channel)
            if command is None:
                if free is None:
                    free = channel
            elif command[0] == 'F' and first_kind is None:
                first_kind = 'speed' if command[1] < 0x20 else 'tempo'
        if first_kind is None or free is None:
            return None
        return free, 'F7D' if first_kind == 'speed' else 'F06'

    def scale_tempo(self, factor: float) -> list[str]:
        """See :meth:`Song.scale_tempo`.

        When MultiTracker's speed/tempo rule is on (see the module docstring),
        the tempo 125 and speed 6 it implies are first written out as ``Fxx``
        commands (which plays the same), so they scale too. Refused
        (``ValueError``, song unchanged) when the scaled song would turn the
        rule on: a song with speed commands only, whose first row has none.
        """
        if not self._multitracker_reset():
            return super().scale_tempo(factor)
        undo = [(note, note.effect) for pat in self.patterns for column in pat.data for note in column]
        written = 0
        for pat in self.patterns:
            for row in range(pat.n_rows):
                implied = self._implied_speed_and_tempo(pat, row)
                if implied:
                    pat.data[implied[0]][row].effect = implied[1]
                    written += 1
        self._on_mutation()
        try:
            notes = super().scale_tempo(factor)
        except Exception:
            for note, effect in undo:
                note.effect = effect
            self._on_mutation()
            raise
        notes.append(f"MultiTracker's rule (speed commands set tempo 125, tempo commands speed 6) was written "
                     f"out as {written} Fxx commands, so those tempos scaled too")
        return notes

    _TIMING_RULES = dataclasses.replace(RULES['mtm'], reset_loops_on_jump=True)

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation.

        ProTracker's rules without its break-on-delayed-row and ``Bxx``-after-``Dxx``
        quirks; the commands MultiTracker does not play are ignored. When the
        song has speed and tempo commands but never both on one row, a speed
        command also sets tempo 125 and a tempo command speed 6 (written on the
        row's first channel without an effect).
        """
        multitracker_reset = self._multitracker_reset()

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            for channel, cell in row_cells(pat, row):
                command = _played_command(cell.effect)
                if command and command[0] in 'BDEF':
                    out.append((channel, *command))
            if multitracker_reset:
                implied = self._implied_speed_and_tempo(pat, row)
                if implied:
                    out.append((implied[0], 'F', int(implied[1][1:], 16)))
                    out.sort()
            return out

        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=self.patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=6, tempo=125, restart=0)

    # Loading -------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load a MultiTracker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded).
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = mtm_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a supported MTM module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self.version = data[3]
        self.songname = data[4:24].split(b'\x00', 1)[0].decode('latin-1')
        (n_tracks, last_pattern, last_order, comment_size, n_samples, self._attribute,
         self._rows_byte, n_channels) = struct.unpack_from('<HBBHBBBB', data, 24)
        self._n_channels = n_channels
        self.channel_panning = list(data[34:66])

        pos = _HEADER_SIZE
        self.samples = [Sample() for _ in range(self.SAMPLES)]
        lengths = []
        extra_headers = []
        for idx in range(n_samples):
            if idx < self.SAMPLES:
                lengths.append(self._read_sample_header(data, pos, self.samples[idx]))
            else:   # no cell can name it: kept as stored
                extra_headers.append(bytes(data[pos:pos + _SAMPLE_HEADER_SIZE]))
                lengths.append(self._read_sample_header(data, pos, Sample()))
            pos += _SAMPLE_HEADER_SIZE
        self._n_sample_headers = min(n_samples, self.SAMPLES)
        if extra_headers:
            self.load_warnings.append(f"Samples {self.SAMPLES + 1}-{n_samples} cannot be played (cells name samples "
                                      f"1-{self.SAMPLES}); they are kept as stored.")

        self._order_raw = bytes(data[pos:pos + 128])
        pos += 128
        seq = []
        for order in self._order_raw[:last_order + 1]:
            if order == 0xFF:
                break
            if order == 0xFE:
                self.load_warnings.append("A skipped (+++) order entry was removed from the order list.")
                continue
            seq.append(order)

        n_rows = self._rows_byte or 64
        tracks_at = pos
        pos += _TRACK_SIZE * n_tracks
        decoded: dict[int, list[tuple[str, int, str]]] = {}
        self.patterns = []
        for p_idx in range(last_pattern + 1):
            table = struct.unpack_from('<32H', data, pos)
            pos += 64
            cells: dict[int, dict[int, Note]] = {}
            for ch in range(n_channels):
                track = table[ch]
                if not 1 <= track <= n_tracks:
                    continue
                rows = decoded.get(track)
                if rows is None:
                    rows = decoded[track] = self._decode_track(data, tracks_at + _TRACK_SIZE * (track - 1), n_rows)
                column = {row: Note(instrument, period, effect)
                          for row, (period, instrument, effect) in enumerate(rows) if period or instrument or effect}
                if column:
                    cells[ch] = column
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            self.patterns.append(Pattern._from_cells(n_rows, n_channels, Note, cells))
        if any(order >= len(self.patterns) for order in seq):
            self.load_warnings.append("The order list names patterns the file does not store; they play as empty.")
            while len(self.patterns) <= max(seq):
                self.patterns.append(Pattern._from_cells(n_rows, n_channels, Note, {}))
        self.pattern_seq = seq

        self._message_raw = bytes(data[pos:pos + comment_size])
        self.message = self._decode_message(self._message_raw)
        pos += comment_size

        self._extra_samples = []
        padding = _Padding(len(data))
        for idx, (length, wide) in enumerate(lengths):
            # The samples follow one another; none of a sample of 2 bytes or less is read.
            width = 2 if wide else 1
            kept = _frames_to_load(length // width, len(data) - pos, width, padding)
            if kept < length // width:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx + 1}", length // width, kept))
            raw = bytes(data[pos:pos + min(length, kept * width)])
            pos += length
            length = min(length, kept * width)
            if len(raw) < length:
                self.load_warnings.append(f"Sample {idx + 1} is cut short by the end of the file; the missing part is silent.")
                raw += (b'\x00\x80' if wide else b'\x80') * ((length - len(raw)) // (2 if wide else 1))
            if idx >= self.SAMPLES:
                self._extra_samples.append((extra_headers[idx - self.SAMPLES], raw))
            elif length:
                self.samples[idx].waveform = _decode_pcm(raw, wide)
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist, self.songname = named
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    def _read_sample_header(self, data: bytes, pos: int, smp: Sample) -> tuple[int, bool]:
        """Read one sample header into ``smp``; return the bytes of data read for it, and if it is 16-bit."""
        name, length, loop_start, loop_end, finetune, volume, attribute = \
            struct.unpack_from('<22sIIIbBB', data, pos)
        smp.name = name.split(b'\x00', 1)[0].decode('latin-1')
        smp.finetune = finetune & 0x0F
        smp._mtm_finetune = finetune     # MultiTracker stores -128..127; MOD's 0-15 nibble is the low bits
        smp.volume = min(volume, 64)
        smp._mtm_attribute = attribute
        smp._mtm_length = length
        wide = bool(attribute & 0x01)
        if length <= 2:
            return 0, wide
        end = min(max(loop_end, 1) - 1, length)    # the loop plays one byte short of loop_end
        start = loop_start
        if start + 4 >= end:
            start = end = 0
        if end > 2:
            if wide:   # 16-bit: lengths and loop points are in bytes
                start, end = start // 2, end // 2
            smp.repeat_point, smp.repeat_len = start, end - start
        smp._mtm_loop = (loop_start, loop_end, smp.repeat_point, smp.repeat_len)
        return (length & ~1 if wide else length), wide

    def _decode_track(self, data: bytes, pos: int, n_rows: int = 64) -> list[tuple[str, int, str]]:
        rows = []
        for row in range(n_rows):
            b0, b1, param = data[pos + 3 * row:pos + 3 * row + 3]
            note = b0 >> 2
            instrument = ((b0 & 0x03) << 4) | (b1 >> 4)
            command = b1 & 0x0F
            effect = f"{command:X}{param:02X}" if command or param else ''
            rows.append((_note_name(note + 36) if note else '', instrument, effect))
        return rows

    @staticmethod
    def _decode_message(raw: bytes) -> str:
        lines = []
        for start in range(0, len(raw), _LINE):
            # (a NUL inside a line shows as a space: the line goes on after it)
            lines.append(raw[start:start + _LINE - 1].replace(b'\x00', b' ').decode('latin-1').rstrip(' '))
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(lines)

    @staticmethod
    def _encode_message(text: str) -> bytes:
        if not text:
            return b''
        out = bytearray()
        for line in text.split('\n'):
            encoded = _encode_latin1(line, 'Message line')
            for start in range(0, max(len(encoded), 1), _LINE - 1):
                out += encoded[start:start + _LINE - 1].ljust(_LINE, b'\x00')
        if len(out) > 0xFFFF:
            raise ValueError("The song message is too long for an MTM file (at most 1638 lines).")
        return bytes(out)

    # Saving --------------------------------------------------------------------

    def _encode_track(self, pat: Pattern, ch: int, p_idx: int) -> bytes:
        stored = pat._stored_cells()     # while the grid is not built: only the stored cells are encoded
        cells: Iterable[tuple[int, Note]]
        if stored is not None:
            n_rows = pat.n_rows
            cells = [(row, note) for row, note in stored.get(ch, {}).items() if row < n_rows]
        else:
            n_rows, cells = len(pat.data[ch]), enumerate(pat.data[ch])
        out = bytearray(3 * n_rows)      # empty cells: 3 zero bytes
        for row, cell in cells:
            if _is_blank(cell):
                continue
            where = f"Pattern {p_idx}, row {row}, channel {ch}"
            note = 0
            if cell.period:
                index = _note_index(cell.period)
                if not _FIRST_NOTE <= index <= _LAST_NOTE:
                    raise ValueError(f"{where}: note {cell.period!r} (MTM: C#3 to D#8).")
                note = index - 36
            instrument = cell.instrument_idx
            if not 0 <= instrument <= 63:
                raise ValueError(f"{where}: sample {instrument} (MTM: 1-63).")
            command = param = 0
            if cell.effect:
                parsed = self._timing_effect(cell.effect)
                if parsed is None or parsed[0] not in '0123456789ABCDEF':
                    raise ValueError(f"{where}: effect {cell.effect!r}.")
                command, param = int(parsed[0], 16), parsed[1]
            out[3 * row:3 * row + 3] = bytes([note << 2 | instrument >> 4, (instrument & 0x0F) << 4 | command, param])
        return bytes(out).ljust(_TRACK_SIZE, b'\x00')

    def _orders_for_save(self) -> bytes:
        seq = list(self.pattern_seq)
        if not 1 <= len(seq) <= 128:
            raise ValueError(f"MTM order lists hold 1-128 entries ({len(seq)} given).")
        # An MTM file stores every pattern its orders name (#291).
        self._check_saved_orders(len(self.patterns) - 1, f"MTM orders name the song's patterns ({self._patterns_text()})")
        raw = self._order_raw
        if len(raw) == 128 and list(raw[:len(seq)]) == seq:
            return raw  # unchanged: keep the entries after the song's end too
        return bytes(seq) + bytes(128 - len(seq))

    def _encode_sample_header(self, smp: Sample, length: int) -> bytes:
        """The header of a sample whose stored data is ``length`` bytes."""
        wide = smp.waveform.typecode == 'h'
        width = 2 if wide else 1
        frames = length // width
        loop = getattr(smp, '_mtm_loop', None)
        stored: Any = getattr(smp, '_mtm_length', None)   # the length as loaded
        unchanged = (stored is not None and (stored & ~1 if wide else stored) == length
                     and bool(getattr(smp, '_mtm_attribute', 0) & 0x01) == wide)
        if loop is not None and loop[2:] == (smp.repeat_point, smp.repeat_len) and unchanged:
            loop_start, loop_end = loop[:2]
            length = stored         # a 16-bit sample of odd length: one byte less is read
        elif smp.repeat_len > self._sample_loop_above(smp) and smp.repeat_point < frames:   # (one starting at or past the end is none)
            _check_fields(lambda: self._sample_label(smp), (('loop start', smp.repeat_point, 0, frames),))
            _check_loop_end(self._sample_label(smp), smp.repeat_point, smp.repeat_len, frames)
            loop_start, loop_end = smp.repeat_point * width, (smp.repeat_point + smp.repeat_len) * width + 1
        else:
            loop_start = loop_end = 0
        finetune = getattr(smp, '_mtm_finetune', None)
        if finetune is None or finetune & 0x0F != smp.finetune:   # the low nibble: -8..-1 are 8-15
            finetune = _signed_finetune(_check_field(f"{self._sample_label(smp)} finetune", smp.finetune, 0, 15))
        attribute = getattr(smp, '_mtm_attribute', 0) & ~0x01 | int(wide)
        return (_encode_name(smp.name, 22)
                + struct.pack('<IIIbBB', length, loop_start, loop_end, finetune, _saved_volume(self._sample_label(smp), smp.volume), attribute))

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a MultiTracker module.

        Each distinct track is stored once. Samples of 2 bytes or less are saved
        empty (players read no data for them).

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        n_channels = self.n_channels
        if not 1 <= n_channels <= 32:
            raise ValueError(f"MTM files have 1-32 channels ({n_channels}).")
        if not 1 <= len(self.patterns) <= self.MAX_PATTERNS:
            raise ValueError(f"MTM files hold 1-{self.MAX_PATTERNS} patterns ({len(self.patterns)}).")
        orders = self._orders_for_save()

        track_numbers: dict[bytes, int] = {}
        tracks = bytearray()
        tables = bytearray()
        empty = bytes(_TRACK_SIZE)
        n_rows = self.rows_per_pattern
        if not 1 <= n_rows <= 64:
            raise ValueError(f"MTM patterns have 1-64 rows ({n_rows}).")
        for p_idx, pat in enumerate(self.patterns):
            if pat.n_rows != n_rows or pat.n_channels != n_channels:
                raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; "
                                 f"MTM patterns all have the same size ({n_rows} x {n_channels}).")
            numbers = []
            for ch in range(n_channels):
                track = self._encode_track(pat, ch, p_idx)
                if track == empty:
                    numbers.append(0)
                    continue
                number = track_numbers.get(track)
                if number is None:
                    number = track_numbers[track] = len(track_numbers) + 1
                    tracks += track
                numbers.append(number)
            tables += struct.pack('<32H', *(numbers + [0] * (32 - n_channels)))
        if len(track_numbers) > 0xFFFF:
            raise ValueError(f"The song has {len(track_numbers)} distinct tracks; MTM files hold at most 65535.")

        message = self._message_raw if self.message == self._decode_message(self._message_raw) \
            else self._encode_message(self.message)
        extra = self._extra_samples
        n_headers = self.SAMPLES if extra else max(
            [self._n_sample_headers] + [idx + 1 for idx, smp in enumerate(self.samples) if len(smp.waveform)])
        sample_headers = bytearray()
        sample_data = bytearray()
        for smp in self.samples[:n_headers]:
            data = _encode_pcm(smp.waveform)
            if len(data) <= 2:
                data = b''      # players read no data for a sample of 2 bytes or less
            sample_headers += self._encode_sample_header(smp, len(data))
            sample_data += data
        for header, data in extra:
            sample_headers += header
            sample_data += data
        n_headers += len(extra)
        if n_headers > 255:
            raise ValueError(f"MTM files hold at most 255 sample headers ({n_headers}).")
        rows_byte = self._rows_byte if (self._rows_byte or 64) == n_rows else n_rows

        out = bytearray(b'MTM')
        out.append(self.version & 0xFF)
        out += _encode_name(self.songname, 20)
        out += struct.pack('<HBBHBBBB', len(track_numbers), len(self.patterns) - 1, len(self.pattern_seq) - 1,
                           len(message), n_headers, self._attribute, rows_byte, n_channels)
        out += bytes(p & 0xFF for p in self.channel_panning[:32])
        out += sample_headers + orders + tracks + tables + message + sample_data
        return out
