"""Farandole Composer modules (``.far``): load, edit, save, and time them.

Farandole Composer (1994, PC) has 16 channels, up to 64 samples (8- or 16-bit)
and up to 256 patterns of 2-256 rows. ``FARSong`` shares S3M's cells, samples and
editing API; what differs:

- Ticks run at a fixed 32 a second, or 80 BPM (FAR's tempo commands are not
  played); the song starts at the header's speed (``set_default_speed``).
- A note (``C-3`` to ``B-8``) always has a sample (1-64); a cell's volume is 0-15
  (``volume``, stored 1-16) and can stand alone. Samples have no rate of their own:
  ``C-4`` plays them at 8363 Hz. A sample's volume (0-64) is stored in steps of 4.
- An effect is a command and one hex digit, written ``X0Y`` like 669's: ``1``/``2``
  fine pitch slides up / down, ``3`` portamento to the note in ``y`` rows, ``4``
  retrigger ``y`` times, ``5``/``6`` vibrato depth / speed, ``7``/``8`` volume slide
  up / down, ``9`` sustained vibrato, ``A`` volume portamento, ``B`` panning (16
  positions), ``C`` note offset, ``D``/``E`` fine tempo down / up (not played) and
  ``F`` speed (``F00`` does nothing).
- Each channel has a starting panning and an on/off switch, stored in the header:
  a channel switched off is muted, effects included (:meth:`FARSong.set_channel_enabled`).
- The song message is kept in lines of 132 characters (a NUL inside a line shows as a space); there is a
  restart position.
"""

from __future__ import annotations

import array
import copy
import struct
import sys
from typing import TypeVar, cast

from . import _wav
from ._song_util import _is_index
from . import scaling as _scaling
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup, cell_columns, is_blank, row_cells
from .s3msong import _ScreamTrackerSong
from ._effect_helpers import _effect_helper
from .song import Song, _Padding, _check_field, _cut_sample_text, _encode_latin1, _frames_to_load
from .types import FileSource, FileTarget, Pattern, S3MNote, S3MSample

__all__ = ['FARSong']

_MAGIC = b'FAR\xfe'
_EOF = b'\r\n\x1a'
_HEADER_SIZE = 98
_ORDER_HEADER_SIZE = 771
_SAMPLE_HEADER_SIZE = 48
_ORDER_END = 0xFF
_ORDER_SKIP = 0xFE
_TEMPO = 80               # every FAR file plays at a fixed tempo 80 (32 ticks a second), not Farandole's own timer
_LINE = 132               # song message characters per line
_MAX_SAMPLES = 64
_MAX_ROWS = 256
_EFFECT_LETTERS = '0123456789ABCDEF'
_UNPLAYED = frozenset('0ADE')   # commands that play no effect (a break can go there)
_EMPTY_CELL = ('', 0, -1, '')


def far_header_problem(data: bytes, *, partial: bool = False, size: int | None = None) -> str | None:
    """Why ``data`` is not a valid FAR module (None if it is).

    ``size``: the file's size, when ``data`` is its start only (format detection reads the first 64 KiB
    of a file): the header and order list lengths are checked against it. ``partial``: ``data`` is the
    start of a longer file whose size is not known, so a header or order list running past its end is
    not a problem.
    """
    if len(data) < _HEADER_SIZE:
        return "the file is shorter than the 98-byte header"
    if data[:4] != _MAGIC:
        return "it does not start with 'FAR\\xfe'"
    if data[44:47] != _EOF:
        return "bytes 44-46 are not CR LF EOF"
    header_length = struct.unpack_from('<H', data, 47)[0]
    if header_length < _HEADER_SIZE:
        return f"the header length is {header_length} (at least 98)"
    length = len(data) if size is None else size
    partial = partial and size is None
    if length < header_length and not partial:
        return "the file ends inside the header"
    message_length = struct.unpack_from('<H', data, 96)[0]
    if length < _HEADER_SIZE + message_length + _ORDER_HEADER_SIZE and not partial:
        return "the file ends inside the order list"
    return None


def _note_name(value: int) -> str:
    """The note of a stored note byte 1-72 (1 = ``C-3``)."""
    index = value + 35
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _decode_cell(raw: bytes) -> tuple[str, int, int, str]:
    """``(note, sample, volume, effect)`` of a stored 4-byte cell."""
    note, instrument, volume, effect = raw
    period, sample = ('', 0) if not 1 <= note <= 72 else (_note_name(note), instrument + 1)
    return (period, sample, volume - 1 if 1 <= volume <= 16 else -1,
            f"{_EFFECT_LETTERS[effect >> 4]}0{effect & 0x0F:X}" if effect else '')


def _played_loop(length: int, loop_start: int, loop_end: int, on: bool) -> tuple[int, int]:
    """``(repeat_point, repeat_len)`` played (in frames), from frame counts."""
    end = min(loop_end, length)
    if not on or loop_start >= end:
        return 0, 0
    return loop_start, end - loop_start


class _FARVolumes(_scaling._S3MVolumes):
    """``scale_volume`` for FAR: cell volumes are 0-15 (played as ``v * 64 / 15``); sample volumes 0-64,
    stored in steps of 4. ``70y`` / ``80y`` slide the volume by ``y``."""

    MAX = 15

    def stored_default(self, value):
        return min(64, _scaling.scaled(value / 4, 1) * 4)     # stored in steps of 4

    def default_as_cell(self, value):
        return min(15, _scaling.scaled(value * 15 / 64, 1))

    def slides(self, note, factor):
        if note.effect[:1] not in ('7', '8') or len(note.effect) != 3:
            return []
        new = f"{note.effect[:2]}{_scaling.scale_rate(int(note.effect[2], 16), factor):X}"
        return [lambda: setattr(note, 'effect', new)] if new != note.effect else [lambda: None]


_FARSongT = TypeVar('_FARSongT', bound='FARSong')   # copy() returns the song's own class


class FARSong(_ScreamTrackerSong[S3MNote]):
    """A Farandole Composer module (``.far``). See the module docstring for how it differs from S3M."""

    _FORMAT_NAME = 'FAR'   # in error messages

    ROWS = 64
    MAX_CHANNELS = 16
    MAX_SAMPLES = _MAX_SAMPLES
    MAX_PATTERNS = 254       # orders name 0-253 (254 skips an order, 255 ends the list); a file has 256 slots
    MAX_ORDERS = 255         # the order count is a byte
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SPEED = 15
    _MAX_SAMPLE_NAME = 31
    _FIXED_SAMPLE_RATE = 8363
    _RATE_NOTE = 'C-4'    # FAR plays C-4 at 8363 Hz (the pitch of C-5 at 16726 Hz)
    _S3M_LOOP_RULES = False
    _NOTE_OCTAVES = (3, 8)
    _NOTE_SPECIALS = ()
    _EFFECT_LETTERS = _EFFECT_LETTERS
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _CELL_INSTRUMENT_MAX = 64
    _STORES_SAMPLE_FILENAME = False
    _EFFECT_EXAMPLE = 'F04'
    GLOBAL_EFFECTS = frozenset({'F'})
    _VOLUMES = _FARVolumes

    def __init__(self) -> None:
        """Create an empty Farandole module: 16 channels, speed 4 and one 64-row pattern."""
        super().__init__()
        self.songname = ''
        self.message = ''
        self.restart_position = 0
        self._speed = 4
        self.channel_panning = [3, 12] * 8
        self.version = 0x10
        self._header_raw = b''
        self._name_raw = b''
        self._message_raw = b''
        self._order_raw = b''
        self._order_counts = (0, 0)
        self._far_stored = 0
        self._sample_map_raw = b''
        self._tail = b''
        self._n_channels = 16
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving FAR songs."""
        return 'far'

    def _tracker_text(self) -> str:
        return 'Farandole Composer'

    def copy(self: _FARSongT) -> _FARSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    _DIFF_PRIVATE = {**_ScreamTrackerSong._DIFF_PRIVATE, '_speed': 'initial_speed'}

    # Channels (16, each with a panning and an on/off switch) ----------------------

    @property
    def n_channels(self) -> int:
        """Always 16: FAR files have sixteen channels."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        if n != 16:
            raise NotImplementedError("FAR files have 16 channels.")

    def set_n_channels(self, n: int) -> None:
        self.n_channels = n

    def add_channel(self, count: int = 1) -> None:
        raise NotImplementedError("FAR files have 16 channels.")

    def remove_channel(self, channel: int) -> None:
        raise NotImplementedError("FAR files have 16 channels.")

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Switch a channel on or off, stored in the file. A channel switched off plays nothing,
        not even its effects, so switching off a channel with a speed change changes the song's timing."""
        super().set_channel_enabled(channel, enabled)
        self._on_mutation()

    def _channel_plays_effects(self, channel: int) -> bool:
        return self.is_channel_enabled(channel)   # a muted FAR channel plays no effects

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's starting panning, 0 (left) to 255 (right), stored in 16 steps (``channel_panning``)."""
        if not 0 <= channel < 16:
            raise IndexError(f"Invalid channel index {channel} (expected 0-15).")
        panning = self._check_range("panning", panning, 0, 255)
        self.channel_panning[channel] = panning >> 4

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's starting panning, 0-255."""
        if not 0 <= channel < 16:
            raise IndexError(f"Invalid channel index {channel} (expected 0-15).")
        return (self.channel_panning[channel] & 0x0F) * 16 + 8

    # Patterns (2-256 rows) -----------------------------------------------------------

    def _new_pattern(self, n_rows: int = ROWS) -> Pattern:
        return Pattern._from_cells(n_rows, 16, S3MNote, {})   # the grid is built when first used

    @staticmethod
    def _check_rows(n_rows: int) -> None:
        if not _is_index(n_rows) or not 2 <= n_rows <= _MAX_ROWS:
            raise ValueError(f"Invalid row count {n_rows!r} (FAR patterns have 2-{_MAX_ROWS} rows).")

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new empty pattern (2-256 rows, default 64) and add it to the order list."""
        self._check_rows(n_rows)
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        index = len(self.patterns) - 1
        self.pattern_seq.append(index)
        self._sequence_changed()
        self._on_mutation()
        return index

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize the pattern at this order-list position to 2-256 rows, cutting rows off or adding empty ones."""
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return
        for column in pat.data:
            del column[n_rows:]
            column.extend(S3MNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._own_pattern(pat)         # a resized placeholder is saved (and played), with its rows
        self._on_mutation()

    def _pattern_is_stored(self, pat: Pattern) -> bool:
        """Whether the file stores this pattern: loaded or created, or a placeholder written into."""
        return not getattr(pat, '_unstored', False) or not is_blank(pat)

    def _stored_pattern_count(self) -> int:
        count = len(self.patterns)
        while count and not self._pattern_is_stored(self.patterns[count - 1]):
            count -= 1
        return count

    # Cells -------------------------------------------------------------------------

    def _canonical_effect(self, effect: str) -> str:
        text = super()._canonical_effect(effect)
        if text and (text[1] != '0' or text == '000'):
            raise ValueError(f"Invalid FAR effect {effect!r}: expected a command 0-F, '0' and one hex digit, "
                             f"e.g. {self._EFFECT_EXAMPLE!r} ('000' is no effect: use ''), or '' for none.")
        return text

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None) -> None:
        """Write a note into a pattern slot. See :meth:`S3MSong.set_note`, whose cells FAR shares.

        A FAR note (``C-3`` to ``B-8``) always has a sample (1-64); a cell without
        a note has none. ``volume`` is 0-15 (-1: none).
        """
        period = self._canonical_note(period)
        if volume is not None and volume.__class__ is not int:
            volume = self._cell_volume(volume)   # TypeError for a bool or a non-int
        if volume is not None and not -1 <= volume <= 15:
            raise ValueError(f"Invalid FAR volume {volume} (expected 0-15, or -1 for none).")
        if period and not instrument_idx:
            raise ValueError("A FAR note needs a sample number (1-64).")
        if instrument_idx and not period:
            raise ValueError("A FAR cell holds a sample number only with a note.")
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the volume, 0-15, of the cell (with its note, or alone)."""
        volume = self._check_range("volume", volume, 0, 15)
        self.get_note_raw(sequence_idx, row, channel).volume = volume
        self._on_mutation()

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *, if_occupied: str = 'replace'):
        """Set the channel's panning, 0 (left) to 255 (right), with ``B0x`` (16 positions: ``panning >> 4``)."""
        panning = self._check_range("panning", panning, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'panning', panning >> 4, if_occupied=if_occupied)

    # Speed and tempo -----------------------------------------------------------------

    @property
    def initial_speed(self) -> int:
        """Ticks per row the song starts with: the header's default speed (0 plays as 6)."""
        return self._speed or 6

    @initial_speed.setter
    def initial_speed(self, value: int) -> None:
        self.set_default_speed(value)

    @property
    def initial_tempo(self) -> int:
        """80: the fixed tempo FAR files play at (32 ticks a second)."""
        return _TEMPO

    @initial_tempo.setter
    def initial_tempo(self, value) -> None:
        self.set_default_tempo(value)

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with."""
        speed = self._check_range("speed", speed, 1, 255)
        self._speed = speed
        self._on_mutation()

    def set_default_tempo(self, bpm) -> None:
        raise NotImplementedError("FAR files play at a fixed tempo of 32 ticks a second (80 BPM).")

    @_effect_helper
    def set_speed(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Set the speed in ticks per row (1-15) with ``F0x``."""
        ticks = self._check_range("ticks per row", ticks, 1, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'speed', ticks, if_occupied=if_occupied)

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """FAR's tempo commands are not played: refused."""
        raise NotImplementedError("FAR files play at a fixed tempo; F0x sets the speed (set_speed).")

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """FAR has no pattern-break command: refused (resize_pattern sets where a pattern ends)."""
        raise NotImplementedError("FAR files have no pattern-break command: a pattern ends after its last row "
                                  "(resize_pattern).")

    set_bpm = set_tempo
    set_ticks_per_row = set_speed

    def scale_tempo(self, factor: float) -> list[str]:
        raise NotImplementedError("FAR files play at a fixed tempo, and speeds are whole ticks per row: "
                                  "they cannot be multiplied by a factor.")

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """FAR has no tempo command that plays: always None."""
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed an ``F0x`` effect sets (``F00`` does nothing), or ``None``."""
        command, value = Song._letter_effect(note_or_effect)
        return value if command == 'F' and value else None

    # Restart position ----------------------------------------------------------------

    def get_restart_position(self, raw: bool = False) -> int | None:
        """The order-list position the song restarts at (the header byte)."""
        return self.restart_position

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the order-list position the song restarts at (0-255; None: 0)."""
        position = 0 if position is None else position
        position = self._check_range("restart position", position, 0, 255)
        self.restart_position = position

    def _view_restart_position(self) -> int | None:
        return self._played_restart()

    def _played_restart(self) -> int:
        n_orders, orders = self._orders_for_save()
        if self.restart_position < n_orders:
            return self.restart_position
        return 0

    # Samples -------------------------------------------------------------------------

    def _played_rate(self, smp, sample_idx: int) -> int:
        """FAR files store no sample rate: every sample plays C-4 at 8363 Hz."""
        return 8363

    def set_sample_rate(self, sample_idx: int, c2spd: int) -> None:
        raise NotImplementedError("FAR samples all play C-4 at 8363 Hz.")

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume notes start with when they use this sample, 0-64 (stored in steps of 4)."""
        volume = self._check_range("sample volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = round(volume / 4) * 4

    def load_sample_from_raw(self, raw, sample_width: int, c2spd: int = 8363, name: str = "",
                             sample_idx: int | None = None) -> int:
        """Create a sample from raw mono PCM and return its 1-based index.

        ``c2spd`` is accepted for the S3M signature; FAR samples all play ``C-4`` at 8363 Hz.
        """
        idx = super().load_sample_from_raw(raw, sample_width, 8363, name, sample_idx)
        self._fix_sample(self.get_sample(idx))
        return idx

    def load_sample(self, fname: FileSource, sample_idx: int | None = None, name: str | None = None) -> int:
        """Load a WAV or 8SVX file (told apart by their header bytes) into a sample slot, resampled to
        8363 Hz (so ``C-4`` plays it at its pitch). An 8SVX file's name, volume and loop are kept."""
        idx = super().load_sample(fname, sample_idx, name)
        self._fix_sample(self.get_sample(idx))
        return idx

    def _check_replacement_sample(self, new: S3MSample, keep_tuning: bool) -> None:
        super()._check_replacement_sample(new, keep_tuning)
        if not keep_tuning and new.c2spd not in (0, 8363):     # resampled to 8363 Hz (_sample_replaced)
            self._check_sample_frames(-(-len(new.waveform) * 8363 // new.c2spd), new.is_16bit)

    def _sample_replaced(self, target: S3MSample) -> None:
        super()._sample_replaced(target)
        rate = target.c2spd
        if rate and rate != 8363:
            # A sample from another song at another rate: resampled to 8363 Hz, so it keeps its pitch.
            width = 2 if target.is_16bit else 1
            audio = _wav.resample(_wav.WavAudio(list(target.waveform), width, 1, rate), 8363)
            target.waveform = array.array('h' if target.is_16bit else 'b', audio.samples)
            n = len(target.waveform)
            if target.repeat_len:
                start = min(n, round(target.repeat_point * 8363 / rate))
                length = min(n - start, round(target.repeat_len * 8363 / rate))
                target.repeat_point, target.repeat_len = (start, length) if length else (0, 0)
        self._fix_sample(target)

    @staticmethod
    def _fix_sample(smp: S3MSample) -> None:
        smp.c2spd = 8363
        smp.volume = round(smp.volume / 4) * 4

    # Timing --------------------------------------------------------------------------

    def _played_commands(self, pat: Pattern) -> list[list[tuple[int, str, int]]]:
        """The speed (``A``) and break (``C``) commands played in a pattern, row by row.

        A stored break row that ends the pattern early plays as a pattern break
        on the row after it, on the first channel whose effect does not play,
        or on the next row when every channel has one.
        """
        rows: list[list[tuple[int, str, int]]] = [[] for _ in range(pat.n_rows)]
        taken = [[False] * 16 for _ in range(pat.n_rows)]
        for row in range(pat.n_rows):
            for ch, cell in row_cells(pat, row):
                effect = cell.effect
                if len(effect) == 3 and effect[0] not in _UNPLAYED:
                    taken[row][ch] = True
                    if effect[0] == 'F':
                        rows[row].append((ch, 'A', int(effect[2], 16)))
        stored = getattr(pat, '_far_break', None)
        if stored is not None and stored[0] == pat.n_rows and 0 < stored[1] < pat.n_rows - 2:
            row = stored[1] + 1
            while row < pat.n_rows:
                if not all(taken[row]):
                    rows[row].append((taken[row].index(False), 'C', 0))
                    rows[row].sort()
                    break
                row += 1
        return rows

    _TIMING_RULES = RULES['s3m']

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation.

        The order list ends at its first 255; 254 entries and orders naming a
        pattern the file does not store are skipped. Every tick lasts 2.5 / 80 seconds.
        Channels switched off play no effect, a break placed there included.
        """
        muted = self._muted_channels
        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored and self._pattern_is_stored(pat) else None
                    for idx, pat in enumerate(self.patterns)]
        converted: dict[int, list[list[tuple[int, str, int]]]] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            rows = converted.get(id(pat))
            if rows is None:
                rows = converted[id(pat)] = [[c for c in cmds if c[0] not in muted]
                                             for cmds in self._played_commands(pat)]
            return rows[row]

        n_orders, stored_orders = self._orders_for_save()
        orders = []
        for order in stored_orders[:n_orders]:     # 255 ends the song; a jump can still go past it
            orders.append(ORDER_END if order == _ORDER_END else ORDER_SKIP if order == _ORDER_SKIP else order)
        return TimingSetup(rules=self._timing_rules(), orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.initial_speed,
                           tempo=_TEMPO, restart=self._played_restart())

    # Message -------------------------------------------------------------------------

    @staticmethod
    def _decode_message(raw: bytes) -> str:
        # (a NUL inside a line shows as a space: the line goes on after it)
        lines = [raw[i:i + _LINE].replace(b'\x00', b' ').decode('latin-1').rstrip() for i in range(0, len(raw), _LINE)]
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(lines)

    def _message_for_save(self) -> bytes:
        if self._decode_message(self._message_raw) == self.message:
            return self._message_raw
        lines = self.message.split('\n') if self.message else []
        if any(len(line) > _LINE for line in lines):
            raise ValueError(f"A FAR song message has lines of at most {_LINE} characters.")
        out = b''.join(_encode_latin1(line, 'Message line').ljust(_LINE, b' ') for line in lines)
        if len(out) > 0xFFFF - _HEADER_SIZE - _ORDER_HEADER_SIZE:
            raise ValueError("The song message is too long for a FAR file.")
        return out

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Farandole Composer module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = far_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a FAR module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        header_length = struct.unpack_from('<H', data, 47)[0]
        message_length = struct.unpack_from('<H', data, 96)[0]
        self._header_raw = bytes(data[:_HEADER_SIZE])
        self._name_raw = bytes(data[4:44])
        self.songname = self._decode_text(self._name_raw)
        self.version = data[49]
        self._muted_channels = frozenset(ch for ch in range(16) if not data[50 + ch])
        self._speed = data[75]
        self.channel_panning = list(data[76:92])
        self._message_raw = bytes(data[_HEADER_SIZE:_HEADER_SIZE + message_length])
        self.message = self._decode_message(self._message_raw)
        at = _HEADER_SIZE + message_length
        self._order_raw = bytes(data[at:at + 256])
        n_patterns_byte, n_orders, self.restart_position = data[at + 256:at + 259]
        self._order_counts = (n_patterns_byte, n_orders)
        sizes = struct.unpack_from('<256H', data, at + 259)
        self._far_stored = sum(1 for size in sizes if size)
        self._header_extra = bytes(data[at + _ORDER_HEADER_SIZE:header_length])

        pos = header_length
        self.patterns = []
        for p_idx in range(256):
            size = sizes[p_idx]
            if not size:
                continue
            chunk = bytes(data[pos:pos + size])
            pos += size
            n_rows = (size - 2) // 64
            if len(chunk) < size:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the file.")
                chunk += bytes(size - len(chunk))
            if not 1 <= n_rows <= 1024:
                self.load_warnings.append(f"Pattern {p_idx} has {n_rows} rows; it is not played.")
                continue
            while len(self.patterns) < p_idx:
                placeholder = self._new_pattern()
                placeholder._unstored = True
                self.patterns.append(placeholder)
            cells: dict[int, dict[int, S3MNote]] = {}
            for row in range(n_rows):
                for ch in range(16):
                    at_cell = 2 + (row * 16 + ch) * 4
                    period, instrument, volume, effect = _decode_cell(chunk[at_cell:at_cell + 4])
                    if period or volume >= 0 or effect:
                        cells.setdefault(ch, {})[row] = S3MNote(instrument, period, effect, volume)
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            pat = Pattern._from_cells(n_rows, 16, S3MNote, cells)
            pat._far_raw = chunk
            pat._far_break = (n_rows, chunk[0])
            self.patterns.append(pat)

        seq = self._normalized_order_list(list(self._order_raw[:n_orders]))
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        self.samples = [S3MSample() for _ in range(self.MAX_SAMPLES)]
        self._sample_map_raw = bytes(data[pos:pos + 8]).ljust(8, b'\x00')
        pos += 8
        padding = _Padding(len(data))
        for idx in range(_MAX_SAMPLES):
            if not self._sample_map_raw[idx >> 3] & (1 << (idx & 7)):
                continue
            header = bytes(data[pos:pos + _SAMPLE_HEADER_SIZE])
            if len(header) < _SAMPLE_HEADER_SIZE:
                self.load_warnings.append(f"Sample {idx + 1}'s header is cut short by the end of the file.")
                break
            pos += _SAMPLE_HEADER_SIZE
            length, _, volume, loop_start, loop_end, kind, loop = struct.unpack_from('<IBBIIBB', header, 32)
            width = 2 if kind & 0x01 else 1
            kept = _frames_to_load(length // width, len(data) - pos, width, padding) * width
            body = bytes(data[pos:pos + min(length, kept)])
            pos += length
            cut = kept < length - length % width        # a damaged length: only what the file holds
            if cut:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx + 1}", length // width, kept // width))
            elif len(body) < length:
                self.load_warnings.append(f"Sample {idx + 1} is cut short by the end of the file; "
                                          "the missing part is silent.")
                body += bytes(length - len(body))
            smp = self.samples[idx]
            smp._far_header = header
            smp._far_body = body
            smp.name = header[:31].split(b'\x00', 1)[0].decode('latin-1')    # 31 characters and a NUL
            smp.filename = ''
            smp.is_16bit = bool(kind & 0x01)
            width = 2 if smp.is_16bit else 1
            if smp.is_16bit:
                pcm = array.array('h', body[:len(body) & ~1])
                if sys.byteorder == 'big':
                    pcm.byteswap()
            else:
                pcm = array.array('b', body)
            smp.waveform = pcm
            smp.instrument_type = 1 if length else 0
            smp.volume = min(volume * 4, 64)
            smp.c2spd = 8363
            smp.repeat_point, smp.repeat_len = _played_loop(
                len(pcm), loop_start // width, loop_end // width, bool(loop & 0x08))
            smp._far_fields = None if cut else self._sample_fields(smp)   # a cut sample is saved anew
        self._tail = bytes(data[pos:])
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    # Saving --------------------------------------------------------------------------

    @staticmethod
    def _sample_fields(smp: S3MSample) -> tuple:
        return (smp.name, smp.volume, smp.is_16bit, smp.repeat_point, smp.repeat_len, smp.waveform.tobytes())

    def _fixed_order_count(self) -> int:
        return self._order_counts[1]

    def _orders_for_save(self) -> tuple[int, list[int]]:
        """``(number of orders, the 256 stored entries)``: the loaded ones while the sequence is unchanged."""
        seq = list(self.pattern_seq)
        if len(seq) > self.MAX_ORDERS:
            raise ValueError(f"A FAR order list holds at most {self.MAX_ORDERS} orders (got {len(seq)}).")
        self._check_saved_orders(self.MAX_PATTERNS - 1)
        raw = list(self._order_raw)
        n = self._order_counts[1]
        if len(raw) == 256 and self._normalized_order_list(raw[:n]) == seq:
            return n, raw
        return len(seq), seq + [_ORDER_END] * (256 - len(seq))

    def _encode_cell(self, cell: S3MNote, where: str) -> bytes:
        note = instrument = volume = effect = 0
        if cell.period:
            if len(cell.period) != 3 or cell.period == 'off':
                raise ValueError(f"{where}: note {cell.period!r} (FAR: C-3 to B-8).")
            note = self._note_number(cell.period) - 35
            if not 1 <= note <= 72:
                raise ValueError(f"{where}: note {cell.period} is outside the FAR range C-3 to B-8.")
            if not 1 <= cell.instrument_idx <= self._CELL_INSTRUMENT_MAX:
                raise ValueError(f"{where}: a FAR note needs a sample number 1-64 (got {cell.instrument_idx}).")
            instrument = cell.instrument_idx - 1
        elif cell.instrument_idx:
            raise ValueError(f"{where}: sample {cell.instrument_idx} without a note (FAR stores a sample "
                             "number only with a note).")
        if cell.volume is not None and cell.volume >= 0:
            if cell.volume > 15:
                raise ValueError(f"{where}: volume {cell.volume} (FAR: 0-15).")
            volume = cell.volume + 1
        if cell.effect:
            text = cell.effect
            if len(text) != 3 or text[0] not in _EFFECT_LETTERS or text[1] != '0' \
                    or text[2] not in '0123456789ABCDEF' or text == '000':
                raise ValueError(f"{where}: effect {text!r} (FAR: a command 0-F, '0' and one hex digit, e.g. 'F04').")
            effect = _EFFECT_LETTERS.index(text[0]) << 4 | int(text[2], 16)
        return bytes([note, instrument, volume, effect])

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        raw = getattr(pat, '_far_raw', None)
        if raw is None:
            self._check_rows(pat.n_rows)
        n_rows = pat.n_rows
        stored = getattr(pat, '_far_break', None)
        if raw is not None and stored is not None and stored[0] == n_rows:
            out = bytearray(raw[:2])
        else:
            out = bytearray([n_rows - 2, 0])
        if stored is not None and stored[0] != n_rows:
            raw = None     # resized: the rows are written anew
        data = cast('list[list[S3MNote]]', cell_columns(pat, S3MNote()))   # FAR cells (the grid is not built)
        for row in range(n_rows):
            for ch in range(16):
                cell = data[ch][row]
                if raw is not None:
                    at = 2 + (row * 16 + ch) * 4
                    old = raw[at:at + 4]
                    if _decode_cell(old) == self._cell_key(cell):
                        out += old    # unchanged: keep the bytes the player ignores
                        continue
                out += self._encode_cell(cell, f"Pattern {p_idx}, row {row}, channel {ch}")
        if raw is not None:
            out += raw[2 + n_rows * 64:]   # bytes past the last full row
        if len(out) > 0xFFFF:
            raise ValueError(f"Pattern {p_idx} is too long for a FAR file.")
        return bytes(out)

    @staticmethod
    def _cell_key(cell: S3MNote) -> tuple[str, int, int, str]:
        volume = -1 if cell.volume is None or cell.volume < 0 else cell.volume
        return cell.period or '', cell.instrument_idx if cell.period else 0, volume, cell.effect or ''

    def _sample_block(self, smp: S3MSample, idx: int) -> bytes:
        raw = getattr(smp, '_far_header', None)
        if raw is not None and getattr(smp, '_far_fields', None) == self._sample_fields(smp):
            return raw + smp._far_body
        if len(smp.waveform) and smp.is_16bit != (getattr(smp.waveform, 'typecode', 'b') == 'h'):
            raise ValueError(f"Sample {idx}: is_16bit does not match its waveform's sample width.")
        pcm = array.array('h' if smp.is_16bit else 'b', smp.waveform)
        if smp.is_16bit and sys.byteorder == 'big':
            pcm.byteswap()
        body = pcm.tobytes()
        width = 2 if smp.is_16bit else 1
        header = bytearray(raw if raw is not None else bytes(_SAMPLE_HEADER_SIZE))
        name = _encode_latin1(smp.name, 'Sample name')
        if len(name) > 31:
            raise ValueError(f"Sample {idx} name {smp.name!r} is longer than 31 characters.")
        if raw is None or header[:31].split(b'\x00', 1)[0].decode('latin-1') != smp.name:
            header[:32] = name.ljust(32, b'\x00')
        self._check_range(f"Sample {idx} volume", smp.volume, 0, 64)
        volume = round(smp.volume / 4)
        if raw is None or min(header[37] * 4, 64) != volume * 4:
            header[37] = volume
        loop_start, loop_end = smp.repeat_point * width, (smp.repeat_point + smp.repeat_len) * width
        looped = smp.repeat_len > 0
        if looped:
            _check_field(f"Sample {idx} loop start", smp.repeat_point, 0, 0xFFFFFFFF // width)
            _check_field(f"Sample {idx} loop end", smp.repeat_point + smp.repeat_len, 0, 0xFFFFFFFF // width)
        struct.pack_into('<I', header, 32, len(body))
        struct.pack_into('<II', header, 38, loop_start if looped else 0, loop_end if looped else 0)
        header[46] = (header[46] & ~0x01) | (0x01 if smp.is_16bit else 0)
        header[47] = (header[47] & ~0x08) | (0x08 if looped else 0)
        return bytes(header) + body

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a FAR module (unchanged parts keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes:
        """The bytes :meth:`save` writes."""
        self._refuse_stereo_samples()   # (#304)
        n_orders, orders = self._orders_for_save()
        if not 0 <= self._speed <= 255:
            raise ValueError(f"Invalid FAR speed {self._speed} (1-255).")
        if not 0 <= self.restart_position <= 255:
            raise ValueError(f"Invalid restart position {self.restart_position} (FAR: 0-255).")
        n_patterns = self._stored_pattern_count()
        if n_patterns > 256:          # 256 slots; orders reach the first 254 (MAX_PATTERNS)
            raise ValueError(f"FAR files hold at most 256 patterns ({n_patterns} stored).")
        sizes = [0] * 256
        blocks = []
        for p_idx in range(n_patterns):
            pat = self.patterns[p_idx]
            if not self._pattern_is_stored(pat):
                continue
            block = self._encode_pattern(pat, p_idx)
            sizes[p_idx] = len(block)
            blocks.append(block)

        header = bytearray(self._header_raw or bytes(_HEADER_SIZE))
        if not self._header_raw:
            header[:4], header[44:47], header[49] = _MAGIC, _EOF, self.version
            header[50:66] = b'\x01' * 16
        if self._decode_text(self._name_raw) != self.songname or not self._name_raw:
            name = _encode_latin1(self.songname, 'Song name')
            if len(name) > 40:
                raise ValueError(f"Song name {self.songname!r} is longer than 40 characters.")
            header[4:44] = name.ljust(40, b'\x00')
        else:
            header[4:44] = self._name_raw
        for ch in range(16):
            on = ch not in self._muted_channels
            if bool(header[50 + ch]) != on:
                header[50 + ch] = 1 if on else 0
        header[75] = self._speed
        if any(not 0 <= p <= 255 for p in self.channel_panning[:16]):
            raise ValueError("Channel panning values are bytes (0-15 used).")
        header[76:92] = bytes(self.channel_panning[:16]).ljust(16, b'\x00')
        message = self._message_for_save()
        extra = getattr(self, '_header_extra', b'')
        header_length = _HEADER_SIZE + len(message) + _ORDER_HEADER_SIZE + len(extra)
        struct.pack_into('<H', header, 47, header_length)
        struct.pack_into('<H', header, 96, len(message))

        stored = sum(1 for s in sizes if s)
        # A byte loading ignores: kept while the patterns stored are the loaded ones, else their count.
        n_patterns_byte = self._order_counts[0] if self._order_raw and stored == self._far_stored else stored
        order_header = bytes(orders) + bytes([n_patterns_byte, n_orders, self.restart_position])
        order_header += struct.pack('<256H', *sizes)

        used = [idx for idx, smp in enumerate(self.samples) if len(smp.waveform) or smp.name]
        sample_map = bytearray(self._sample_map_raw or bytes(8))
        for idx in used:
            sample_map[idx >> 3] |= 1 << (idx & 7)
        samples = b''.join(self._sample_block(self.samples[idx], idx + 1) for idx in range(_MAX_SAMPLES)
                           if sample_map[idx >> 3] & (1 << (idx & 7)))
        return (bytes(header) + message + order_header + extra + b''.join(blocks)
                + bytes(sample_map) + samples + self._tail)
