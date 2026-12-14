"""PolyTracker modules (``.ptm``): load, edit, save, and time them.

PolyTracker (1994, PC) has 1-32 channels, up to 255 samples (8- or 16-bit, with
forward or ping-pong loops) and up to 128 patterns of 64 rows. ``PTMSong``
shares S3M's cells and samples (a volume column, sample rates) and its editing
API; what differs:

- Effects use ProTracker's letters ``0``-``F``, but portamento and volume
  slides work as in S3M: ``1Fx`` / ``2Fx`` are fine portamentos, ``1Ex`` / ``2Ex``
  extra fine ones, ``AxF`` / ``AFx`` fine volume slides. ``F01``-``F1F`` set the
  speed, ``F20``-``FFF`` the tempo; ``Dxx`` breaks to a row written in decimal.
  PolyTracker adds ``Gxx`` (global volume, 0-64), ``Hxy`` (retrigger with volume
  change), ``Ixy`` (fine vibrato), ``Jxy`` / ``Kxy`` (note slide up / down: ``x`` speed,
  ``y`` semitones), ``Lxy`` / ``Mxy`` (the same, retriggering the note) and ``Nxx``
  (sample offset from the end, played backwards).
- Notes run from ``C-0`` to ``B-9``; ``off`` is a note cut. A sample's rate
  (``c2spd``, PolyTracker's "C4 speed") is the rate ``C-4`` plays it at.
- Loops are forward or ping-pong (:meth:`PTMSong.set_sample_loop`). A loop
  plays one frame shorter than the end PolyTracker stores; ``repeat_len`` is the
  loop that plays, and nodmod stores a new loop's end one frame later to match.
- The song starts at speed 6 and tempo 125 (the file stores no others: see
  :meth:`PTMSong.set_default_speed`), with each channel's panning from the header.
- There is no restart position: the song restarts at the first order.
"""

from __future__ import annotations

import array
import copy
import itertools
import operator
import struct
import sys
from typing import Any, TypeVar, cast

from . import scaling as _scaling
from .modsong import _ProTrackerSong
from .playback import ORDER_END, ORDER_SKIP, TimingSetup, row_cells
from .s3msong import _ScreamTrackerSong
from ._effect_helpers import _effect_helper
from .song import Song, _Padding, _cut_sample_text, _encode_latin1, _frames_to_load
from .types import FileSource, FileTarget, Pattern, S3MNote, S3MSample, Sample, normalize_loop_type

__all__ = ['PTMSong']

_HEADER_SIZE = 608
_SAMPLE_HEADER_SIZE = 80
_ORDER_END = 0xFF
_ORDER_SKIP = 0xFE
_NOTE_CUT = 254
_EFFECT_LETTERS = '0123456789ABCDEFGHIJKLMN'   # PolyTracker's command bytes 0x00-0x17
_SMP_PCM = 0x01
_SMP_LOOP = 0x04
_SMP_PINGPONG = 0x08
_SMP_16BIT = 0x10
_EMPTY_CELL = ('', 0, -1, '')
_LOW_BYTES = slice(0, None, 8) if sys.byteorder == 'little' else slice(7, None, 8)   # of 64-bit integers


def ptm_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid PTM module (None if it is)."""
    if len(data) < _HEADER_SIZE:
        return "the file is shorter than the 608-byte header"
    if data[44:48] != b'PTMF':
        return "it has no 'PTMF' signature at byte 44"
    if data[28] != 26:
        return f"byte 28 is {data[28]} (PolyTracker writes 26)"
    if data[30] > 2:
        return f"version {data[30]}.{data[29]:02x} (at most 2.xx)"
    n_orders, n_samples, n_patterns, n_channels, flags = struct.unpack_from('<5H', data, 32)
    if flags:
        return f"the header flags are {flags:#x} (PolyTracker writes 0)"
    if not 1 <= n_channels <= 32:
        return f"{n_channels} channels (1-32)"
    if not 1 <= n_orders <= 256:
        return f"{n_orders} orders (1-256)"
    if not 1 <= n_samples <= 255:
        return f"{n_samples} samples (1-255)"
    if not 1 <= n_patterns <= 128:
        return f"{n_patterns} patterns (1-128)"
    if len(data) < _HEADER_SIZE + n_samples * _SAMPLE_HEADER_SIZE:
        return "the file ends inside the sample headers"
    return None


def _note_name(value: int) -> str:
    """The note of a stored note byte 1-120 (1 = ``C-0``)."""
    return f"{Song.PERIOD_SEQ[(value - 1) % 12]}{(value - 1) // 12}"


def _decode_entry(flags: int, fields: bytes) -> tuple[str, int, int, str]:
    """``(note, sample, volume, effect)`` of one stored cell."""
    pos = 0
    period, instrument, volume, effect = '', 0, -1, ''
    if flags & 0x20:
        note, instrument = fields[0], fields[1]
        pos = 2
        if note == _NOTE_CUT:
            period = 'off'
        elif 1 <= note <= 120:
            period = _note_name(note)
    if flags & 0x40:
        command, param = fields[pos], fields[pos + 1]
        pos += 2
        if command < len(_EFFECT_LETTERS):
            effect = f"{_EFFECT_LETTERS[command]}{param:02X}"
    if flags & 0x80:
        volume = min(fields[pos], 64)
    return period, instrument, volume, effect


def _entry_size(flags: int) -> int:
    return 2 * bool(flags & 0x20) + 2 * bool(flags & 0x40) + bool(flags & 0x80)


def _read_pattern(data: bytes, pos: int, n_channels: int):
    """Read a packed pattern at ``pos``: ``(cells, entries, end)``.

    ``cells`` maps ``(row, channel)`` to the decoded cell, ``entries`` to the
    stored bytes of that cell (a later entry for the same cell wins).
    """
    cells: dict[tuple[int, int], tuple[str, int, int, str]] = {}
    entries: dict[tuple[int, int], bytes] = {}
    row = 0
    while row < 64 and pos < len(data):
        flags = data[pos]
        if flags == 0:
            row += 1
            pos += 1
            continue
        size = _entry_size(flags)
        fields = data[pos + 1:pos + 1 + size]
        if len(fields) < size:
            break   # cut short by the end of the file
        channel = flags & 0x1F
        if channel < n_channels:
            cells[row, channel] = _decode_entry(flags, fields)
            entries[row, channel] = bytes(data[pos:pos + 1 + size])
        pos += 1 + size
    return cells, entries, pos


def _decode_pcm(raw: bytes, wide: bool) -> array.array:
    """PolyTracker's delta-coded sample data: each byte adds to the last (16-bit data byte by byte)."""
    # The running sums, as 64-bit integers: the low byte of each is a byte of the data.
    out = array.array('q', itertools.accumulate(raw)).tobytes()[_LOW_BYTES]
    if not wide:
        return array.array('b', out)
    pcm = array.array('h', out[:len(out) & ~1])
    if sys.byteorder == 'big':
        pcm.byteswap()
    return pcm


def _loaded_length(offset: int, length: int, width: int, size: int, padding: _Padding) -> tuple[int, int]:
    """``(the bytes of a sample's length that load, the frames kept)``, its data at ``offset`` in a file of
    ``size`` bytes: fewer frames than the length holds when a damaged length is cut to what the file holds (see
    ``_frames_to_load``)."""
    kept = _frames_to_load(length // width, size - offset, width, padding)
    if kept * width < length - length % width:
        return min(kept * width, max(0, size - offset)), kept
    return length, length // width


def _silent_tail(stored: bytes, length: int, width: int) -> bytes:
    """Sample data the end of the file cuts short, made ``length`` bytes long so that its missing part is
    silent: a frame cut in two keeps its stored byte (its missing one adds nothing), and the next byte brings
    the running sum back to 0 (zeros added to the data itself would hold its last value instead)."""
    if len(stored) >= length:
        return stored
    head = stored + bytes(-len(stored) % width)
    if len(head) >= length:
        return head[:length]
    return head + bytes([-sum(head) & 0xFF]) + bytes(length - len(head) - 1)


def _decode_sample(raw: bytes, wide: bool) -> list[array.array]:
    """Decode a loaded sample's data (when it is first read: see ``Sample.waveform``)."""
    return [_decode_pcm(raw, wide)]


def _encode_pcm(waveform, wide: bool) -> bytes:
    pcm = array.array('h' if wide else 'b', waveform)
    if wide and sys.byteorder == 'big':
        pcm.byteswap()
    raw = pcm.tobytes()
    # Each byte minus the one before, as 64-bit integers: the low byte of each is the stored byte.
    return array.array('q', map(operator.sub, raw, b'\x00' + raw[:-1])).tobytes()[_LOW_BYTES]


def _played_loop(flags: int, length: int, loop_start: int, loop_end: int) -> tuple[int, int, int]:
    """``(repeat_point, repeat_len, loop_type)`` played for a sample header's values (in bytes)."""
    if not flags & _SMP_LOOP:
        return 0, 0, Sample.LOOP_NONE
    if loop_end > loop_start:
        loop_end -= 1
    width = 2 if flags & _SMP_16BIT else 1
    frames, start, end = length // width, loop_start // width, loop_end // width
    end = min(end, frames)
    if start >= end:
        return 0, 0, Sample.LOOP_NONE
    return start, end - start, Sample.LOOP_PINGPONG if flags & _SMP_PINGPONG else Sample.LOOP_FORWARD


def _new_sample() -> S3MSample:
    """An empty PTM sample slot: an S3M sample with a loop type (PTM loops can be ping-pong)."""
    smp = S3MSample()
    smp.loop_type = Sample.LOOP_NONE
    return smp


class _PTMVolumes(_scaling._S3MVolumes):
    """``scale_volume`` for PTM: the volume column, and ``Cxx`` in the effect column."""

    def explicit(self, note):
        return super().explicit(note) + _scaling._Volumes.explicit(self, note)

    def write(self, note, where, value):
        if where == 'effect':
            _scaling._Volumes.write(self, note, where, value)
        else:
            super().write(note, where, value)


_PTMSongT = TypeVar('_PTMSongT', bound='PTMSong')   # copy() returns the song's own class


class PTMSong(_ScreamTrackerSong):
    """A PolyTracker module (``.ptm``). See the module docstring for how it differs from S3M."""

    _FORMAT_NAME = 'PTM'   # in error messages

    ROWS = 64
    MAX_CHANNELS = 32
    MAX_SAMPLES = 255
    MAX_PATTERNS = 128
    MAX_ORDERS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    _MAX_ORDERS = MAX_ORDERS
    _MAX_SAMPLE_NAME = 28
    _MAX_SAMPLE_RATE = 0xFFFF
    _RATE_NOTE = 'C-4'
    _S3M_LOOP_RULES = False
    _EFFECT_LETTERS = _EFFECT_LETTERS
    _FIRST_EFFECT_COMMAND = 0
    _UNNAMED_EFFECTS = False
    _CELL_INSTRUMENT_MAX = 255
    _EFFECT_EXAMPLE = 'F06'
    _MAX_SPEED = 31
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'G', 'E6', 'EE'})
    _VOLUMES = _PTMVolumes
    _SAMPLE_CLASS = staticmethod(_new_sample)

    def __init__(self):
        """Create an empty 4-channel PolyTracker module with one pattern."""
        super().__init__()
        self.samples = [_new_sample() for _ in range(self.MAX_SAMPLES)]
        self.songname = ''
        self.version = 0x0203
        self._n_channels = 4
        self.channel_panning = [0x03 if ch & 1 == 0 else 0x0C for ch in range(32)]
        self._header_raw = b''
        self._name_raw = b''
        self._order_raw = b''
        self._n_sample_headers = 0
        self.add_pattern()

    @property
    def file_extension(self) -> str:
        """File extension used when saving PTM songs."""
        return 'ptm'

    def _tracker_text(self) -> str:
        return f"PolyTracker {self.version >> 8}.{self.version & 0xFF:02x}"

    def copy(self: _PTMSongT) -> _PTMSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Channels --------------------------------------------------------------------

    @property
    def n_channels(self) -> int:
        """Number of channels (1-32)."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        self.set_n_channels(n)

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every pattern (up to 32)."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} (PTM supports 1-{self.MAX_CHANNELS}).")
        for pat in self.patterns:
            for _ in range(count):
                pat.data.append([S3MNote() for _ in range(pat.n_rows)])
            pat.n_channels += count
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from every pattern (its panning goes with it)."""
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise TypeError(f"Invalid channel index {channel!r} (expected an int).")
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self._n_channels -= 1
        del self.channel_panning[channel]
        self.channel_panning.append(0x03 if len(self.channel_panning) & 1 == 0 else 0x0C)
        self._channel_removed(channel)
        self._on_mutation()

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (1-32)."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n!r} (PTM supports 1-{self.MAX_CHANNELS}).")
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while self.n_channels > n:
            self.remove_channel(self.n_channels - 1)

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        pan = self.channel_panning
        pan[ch1], pan[ch2] = pan[ch2], pan[ch1]

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's starting panning, 0 (left) to 255 (right), stored in 16 steps (``channel_panning``)."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        self._check_range("panning", panning, 0, 255)
        self.channel_panning[channel] = panning >> 4

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's starting panning, 0-255."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        return (self.channel_panning[channel] & 0x0F) * 16 + 4

    # Cells -----------------------------------------------------------------------

    def _new_pattern(self) -> Pattern:
        return Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, {})   # the grid is built when first used

    def set_note(self, sequence_idx: int, channel: int, row: int, instrument_idx: int, period: str,
                 effect: str | None = None, volume: int | None = None) -> None:
        """Write a note into a pattern slot. See :meth:`S3MSong.set_note`, whose cells PTM shares.

        ``period`` is a note from ``C-0`` to ``B-9``, ``'off'`` (a note cut) or
        ``''``; ``instrument_idx`` a sample 1-255 (0: none); ``volume`` 0-64 (-1: none).
        """
        super().set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *, if_occupied: str = 'replace'):
        """Set the channel's panning, 0 (left) to 255 (right), with ``E8x`` (16 positions: ``panning >> 4``)."""
        self._check_range("panning", panning, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'panning', panning >> 4, if_occupied=if_occupied)

    # Speed and tempo ---------------------------------------------------------------
    # PTM files store no starting speed or tempo: a song starts at speed 6, tempo 125,
    # and ``Fxx`` effects on its first row set others (as in MOD).

    default_speed = _ProTrackerSong.default_speed
    default_tempo = _ProTrackerSong.default_tempo
    set_default_speed = _ProTrackerSong.set_default_speed
    set_default_tempo = _ProTrackerSong.set_default_tempo
    _set_first_row_f = _ProTrackerSong._set_first_row_f
    _scaled_initial_tempo = _ProTrackerSong._scaled_initial_tempo

    @property
    def initial_speed(self) -> int:
        """6: the speed every PTM song starts with, before its first row's ``Fxx``."""
        return 6

    @initial_speed.setter
    def initial_speed(self, value: int) -> None:
        if value != 6:
            raise NotImplementedError("PTM files store no song speed; set_default_speed writes Fxx on the first row.")

    @property
    def initial_tempo(self) -> int:
        """125: the tempo every PTM song starts with, before its first row's ``Fxx``."""
        return 125

    @initial_tempo.setter
    def initial_tempo(self, value: int) -> None:
        if value != 125:
            raise NotImplementedError("PTM files store no song tempo; set_default_tempo writes Fxx on the first row.")

    get_bpm = staticmethod(Song.get_bpm)
    get_ticks_per_row = staticmethod(Song.get_ticks_per_row)

    # PTM files store no restart position (the song restarts at its first order): like S3M,
    # PTMSong has no restart-position calls, and view().restart_position is None.

    # Samples -----------------------------------------------------------------------

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        """The rate ``C-4`` plays a sample at (a rate of 0 as 8363 Hz)."""
        return self._stored_rate(smp, sample_idx) or 8363

    def set_sample_loop(self, sample_idx: int, start: int, length: int, loop_type: int | str = 'forward') -> None:
        """Loop the sample from ``start`` for ``length`` samples. ``loop_type``: ``'forward'`` or ``'pingpong'``.

        ``length`` 0 (or ``loop_type='none'``) turns the loop off.
        """
        kind = normalize_loop_type(loop_type)
        smp = self.get_sample(sample_idx)
        self._check_loop_ints(start, length)
        if start < 0 or length < 0 or start + length > len(smp.waveform):
            raise ValueError(f"Loop {start}+{length} does not fit sample {sample_idx} ({len(smp.waveform)} samples).")
        if kind == Sample.LOOP_NONE or length == 0:
            smp.repeat_point, smp.repeat_len, smp.loop_type = 0, 0, Sample.LOOP_NONE
        else:
            smp.repeat_point, smp.repeat_len, smp.loop_type = start, length, kind
        self._sample_changed(smp)

    def get_sample_loop_type(self, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how the sample's loop plays."""
        smp = self.get_sample(sample_idx)
        if smp.repeat_len <= 0:
            return 'none'
        return 'pingpong' if self._loop_type(smp) == Sample.LOOP_PINGPONG else 'forward'

    @staticmethod
    def _loop_type(smp) -> int:
        """The loop type a sample plays with: forward for samples from formats without one."""
        if smp.repeat_len <= 0:
            return Sample.LOOP_NONE
        kind = getattr(smp, 'loop_type', Sample.LOOP_FORWARD)
        return Sample.LOOP_PINGPONG if kind == Sample.LOOP_PINGPONG else Sample.LOOP_FORWARD

    def _sample_changed(self, sample) -> None:
        if sample.repeat_len <= 0:
            sample.loop_type = Sample.LOOP_NONE
        elif getattr(sample, 'loop_type', Sample.LOOP_NONE) == Sample.LOOP_NONE:
            sample.loop_type = Sample.LOOP_FORWARD

    # Timing --------------------------------------------------------------------------

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation.

        The generic playback rules (``'mtm'``, as for OKT and SoundFX: unlike MTM and DigiBooster, a
        jump or break does not end running pattern loops): ``Bxx``, ``Dxx``
        (a decimal row), ``E6x`` loops, ``EEx`` delays, and ``Fxx`` speed / tempo.
        The song ends at the order list's first 255 (a jump can go past it); 254
        entries and orders naming a pattern the file does not store are skipped.
        """
        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            for channel, cell in row_cells(pat, row):
                effect = cell.effect
                if len(effect) == 3 and effect[0] in 'BDEF':
                    param = int(effect[1:], 16)
                    if effect[0] != 'E' or param >> 4 in (0x6, 0xE):
                        out.append((channel, effect[0], param))
            return out

        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        n_orders, stored = self._orders_for_save() if self.pattern_seq else (0, [])
        orders = []
        for order in stored[:n_orders]:     # 255 ends the song; a jump can still go past it
            orders.append(ORDER_END if order == _ORDER_END else ORDER_SKIP if order == _ORDER_SKIP else order)
        return TimingSetup(family='mtm', orders=orders, patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=6, tempo=125, restart=0)

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a PolyTracker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = ptm_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a PTM module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self._header_raw = bytes(data[:_HEADER_SIZE])
        self._name_raw = bytes(data[:28])
        self.songname = self._decode_text(self._name_raw)
        self.version = data[30] << 8 | data[29]
        n_orders, n_samples, n_patterns, n_channels = struct.unpack_from('<4H', data, 32)
        self._n_channels = n_channels
        self.channel_panning = list(data[64:96])
        self._order_raw = bytes(data[96:352])
        self._n_orders = n_orders
        offsets = struct.unpack_from('<128H', data, 352)

        self.patterns = []
        for p_idx in range(n_patterns):
            pat = self._new_pattern()
            pos = offsets[p_idx] << 4
            if offsets[p_idx] and pos < len(data):
                cells, entries, end = _read_pattern(data, pos, n_channels)
                notes: dict[int, dict[int, S3MNote]] = {}     # rows in increasing order, as read
                for (row, ch), (period, instrument, volume, effect) in cells.items():
                    notes.setdefault(ch, {})[row] = S3MNote(instrument, period, effect, volume)
                # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
                pat = Pattern._from_cells(self.ROWS, n_channels, S3MNote, notes)
                pat._ptm_raw = bytes(data[pos:end])
                pat._ptm_channels = n_channels
                pat._ptm_cells = cells
                pat._ptm_entries = entries
            elif offsets[p_idx]:
                self.load_warnings.append(f"Pattern {p_idx} starts past the end of the file; it is empty.")
            self.patterns.append(pat)

        seq = self._normalized_order_list(list(self._order_raw[:n_orders]))
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        self.samples = [_new_sample() for _ in range(self.MAX_SAMPLES)]
        self._n_sample_headers = n_samples
        padding = _Padding(len(data))
        bodies: dict[tuple[int, int], bytes] = {}
        for idx in range(n_samples):
            at = _HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE
            header = bytes(data[at:at + _SAMPLE_HEADER_SIZE])
            smp = self.samples[idx]
            flags = header[0]
            smp._ptm_header = header
            smp.filename = self._decode_text(header[1:13])
            smp.name = self._decode_text(header[48:76])
            smp.volume = min(header[13], 64)
            smp.c2spd = struct.unpack_from('<H', header, 14)[0]
            offset, length, loop_start, loop_end = struct.unpack_from('<4I', header, 18)
            if flags & 0x03 == _SMP_PCM and length:
                smp.instrument_type = 1
                smp.is_16bit = bool(flags & _SMP_16BIT)
                width = 2 if smp.is_16bit else 1
                loaded, kept = _loaded_length(offset, length, width, len(data), padding)
                cut = kept < length // width             # a damaged length: only what the file holds
                if cut:
                    self.load_warnings.append(_cut_sample_text(f"Sample {idx + 1}", length // width, kept))
                    length = loaded
                if offset + length > len(data):
                    self.load_warnings.append(f"Sample {idx + 1} is cut short by the end of the file; "
                                              "the missing part is silent.")
                # Headers naming the same data share its bytes (each sample decodes its own waveform), within
                # the load's budget for data read again (see _Padding).
                body = bodies.get((offset, length))
                if body is None:
                    body = bodies[offset, length] = _silent_tail(bytes(data[offset:offset + length]), length, width)
                padding.claim(offset, offset + length, len(body))
                # Decoded when first read (see Sample.waveform): scans and saves do not read it.
                smp._pending = (_decode_sample, (body, smp.is_16bit), len(body) // width)
                smp._ptm_body = body
                smp._ptm_cut = cut          # a cut sample is saved anew
                loop = _played_loop(flags, length, loop_start, loop_end)
                smp.repeat_point, smp.repeat_len, smp.loop_type = loop
                smp._ptm_loop = loop
            else:
                smp.instrument_type = 0
                smp.loop_type = Sample.LOOP_NONE
            smp._ptm_fields = self._sample_fields(smp)
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    # Saving --------------------------------------------------------------------------

    @staticmethod
    def _sample_fields(smp: S3MSample) -> tuple:
        """What a sample header stores, as nodmod models it (compared with the loaded values on save)."""
        return (smp.name, smp.filename, smp.volume, smp.c2spd, smp.is_16bit, smp.length > 0,
                smp.repeat_point, smp.repeat_len, PTMSong._loop_type(smp))

    def _orders_for_save(self) -> tuple[int, list[int]]:
        """``(number of orders, the 256 stored entries)``: the loaded ones while the sequence is unchanged."""
        seq = list(self.pattern_seq)
        if not 1 <= len(seq) <= self.MAX_ORDERS:
            raise ValueError(f"A PTM order list holds 1-{self.MAX_ORDERS} orders (got {len(seq)}).")
        self._check_saved_orders(self.MAX_PATTERNS - 1)
        raw = list(self._order_raw)
        n = getattr(self, '_n_orders', 0)
        if len(raw) == 256 and n and self._normalized_order_list(raw[:n]) == seq:
            return n, raw   # unchanged: keep skip markers and the entries past the end
        return len(seq), seq + [0] * (256 - len(seq))

    def _encode_cell(self, ch: int, cell: S3MNote, where: str) -> bytes:
        flags, out = ch, bytearray()
        if cell.period or cell.instrument_idx:
            flags |= 0x20
            if cell.period == 'off':
                note = _NOTE_CUT
            elif cell.period:
                note = self._note_number(cell.period) + 1
            else:
                note = 0
            if not 0 <= cell.instrument_idx <= 255:
                raise ValueError(f"{where}: sample {cell.instrument_idx} (PTM: 1-255).")
            out += bytes([note, cell.instrument_idx])
        if cell.effect:
            text = cell.effect
            if len(text) != 3 or text[0] not in _EFFECT_LETTERS or any(c not in '0123456789ABCDEF' for c in text[1:]):
                raise ValueError(f"{where}: effect {text!r} (PTM: a command 0-N and two hex digits, e.g. 'F06').")
            flags |= 0x40
            out += bytes([_EFFECT_LETTERS.index(text[0]), int(text[1:], 16)])
        if cell.volume is not None and cell.volume >= 0:
            if cell.volume > 64:
                raise ValueError(f"{where}: volume {cell.volume} (PTM: 0-64).")
            flags |= 0x80
            out.append(cell.volume)
        return bytes([flags]) + bytes(out)

    def _encode_pattern(self, pat: Pattern, p_idx: int, n_channels: int) -> bytes:
        if pat.n_rows != 64:
            raise ValueError(f"Pattern {p_idx} has {pat.n_rows} rows; PTM patterns have 64.")
        stored = getattr(pat, '_ptm_cells', None)
        notes = cast('dict[int, dict[int, S3MNote]] | None', pat._stored_cells())   # PTM cells
        if notes is not None:     # the grid is not built: only the stored cells can hold anything
            current = {(row, ch): key for ch, rows in notes.items() if ch < n_channels for row, note in rows.items()
                       if row < 64 and (key := self._cell_key(note)) != _EMPTY_CELL}
        else:
            grid = cast('list[list[S3MNote]]', pat.data)   # PTM cells
            current = {(row, ch): key for ch in range(n_channels) for row in range(64)
                       if (key := self._cell_key(grid[ch][row])) != _EMPTY_CELL}
        if stored is not None and getattr(pat, '_ptm_channels', None) == n_channels and \
                {k: v for k, v in stored.items() if v != _EMPTY_CELL} == current:
            return pat._ptm_raw    # unchanged: the stored bytes, entry order and ignored values included
        data = cast('list[list[S3MNote]]', pat.data)   # PTM cells
        entries = getattr(pat, '_ptm_entries', {})
        out = bytearray()
        for row in range(64):
            for ch in range(n_channels):
                key = self._cell_key(data[ch][row])
                if stored is not None and stored.get((row, ch)) == key:
                    out += entries[row, ch]   # this cell is unchanged: keep its bytes
                elif key != _EMPTY_CELL:
                    out += self._encode_cell(ch, data[ch][row], f"Pattern {p_idx}, row {row}, channel {ch}")
            out.append(0)
        return bytes(out)

    @staticmethod
    def _cell_key(cell: S3MNote) -> tuple[str, int, int, str]:
        volume = -1 if cell.volume is None or cell.volume < 0 else cell.volume
        return cell.period or '', cell.instrument_idx, volume, cell.effect or ''

    def _sample_header(self, smp: S3MSample, idx: int, offset: int) -> tuple[bytes, bytes]:
        """``(header, data)`` of a sample stored with its data at ``offset``."""
        raw: Any = getattr(smp, '_ptm_header', None)   # the header as loaded
        unchanged = raw is not None and getattr(smp, '_ptm_fields', None) == self._sample_fields(smp)
        has_data = smp.length > 0
        pending = smp.__dict__.get('_pending')          # loaded data not decoded yet: unchanged
        if pending is not None and pending[0] is _decode_sample:
            wide = pending[1][1]
        else:                                           # (data pending from another decoder is decoded, #255)
            wide = getattr(smp.waveform, 'typecode', 'b') == 'h'
        if has_data and smp.is_16bit != wide:
            raise ValueError(f"Sample {idx}: is_16bit does not match its waveform's sample width.")
        if unchanged and has_data and self._data_unchanged(smp):
            body = smp._ptm_body
        else:
            unchanged = unchanged and not has_data
            body = _encode_pcm(smp.waveform, smp.is_16bit) if has_data else b''
        if unchanged:
            return raw[:18] + struct.pack('<I', offset) + raw[22:], body
        header = bytearray(raw if raw is not None else bytes(_SAMPLE_HEADER_SIZE))
        if raw is None:
            header[76:80] = b'PTMS'
        width = 2 if smp.is_16bit else 1
        flags = header[0] & ~0x1F & 0xFF
        loop_start = loop_end = 0
        if has_data:
            flags |= _SMP_PCM | (_SMP_16BIT if smp.is_16bit else 0)
            kind = self._loop_type(smp)
            if kind != Sample.LOOP_NONE:
                flags |= _SMP_LOOP | (_SMP_PINGPONG if kind == Sample.LOOP_PINGPONG else 0)
                loop_start = smp.repeat_point * width
                loop_end = (smp.repeat_point + smp.repeat_len) * width + 1
        else:
            flags |= header[0] & 0x03 if header[0] & 0x03 != _SMP_PCM else 0
        header[0] = flags
        if self._decode_text(header[1:13]) != smp.filename:
            header[1:13] = self._encode_text(smp.filename, 12)
        if raw is None or min(header[13], 64) != smp.volume:
            self._check_range(f"Sample {idx} volume", smp.volume, 0, 64)
            header[13] = smp.volume
        if not 0 <= smp.c2spd <= 0xFFFF:
            raise ValueError(f"Sample {idx}: rate {smp.c2spd} Hz (PTM stores 0-65535).")
        struct.pack_into('<H', header, 14, smp.c2spd)
        struct.pack_into('<4I', header, 18, offset, len(body), loop_start, loop_end)
        if self._decode_text(header[48:76]) != smp.name:
            name = _encode_latin1(smp.name, 'Sample name')
            if len(name) > 28:
                raise ValueError(f"Sample {idx} name {smp.name!r} is longer than 28 characters.")
            header[48:76] = name.ljust(28, b'\x00')
        return bytes(header), body

    @staticmethod
    def _data_unchanged(smp: S3MSample) -> bool:
        """Whether a loaded sample still holds the data it was loaded with (all of it: not cut short)."""
        body = getattr(smp, '_ptm_body', None)
        if body is None or getattr(smp, '_ptm_cut', True):     # (unknown in songs pickled before 1.2.2)
            return False
        pending = smp.__dict__.get('_pending')
        if pending is not None and pending[0] is _decode_sample:
            return pending[1][0] is body
        return smp.waveform.tobytes() == _decode_pcm(body, bool(smp._ptm_header[0] & _SMP_16BIT)).tobytes()

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False):
        """Save the song as a PTM module (unchanged parts keep their stored bytes).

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
        n_orders, orders = self._orders_for_save()
        n_patterns = max(1, self._stored_pattern_count())
        if n_patterns > self.MAX_PATTERNS:
            raise ValueError(f"PTM files hold at most {self.MAX_PATTERNS} patterns ({n_patterns} stored).")
        used = [idx for idx, smp in enumerate(self.samples, start=1) if smp.length or smp.name]
        n_samples = max([self._n_sample_headers, 1] + used)
        n_channels = self.n_channels
        while len(self.patterns) < n_patterns:
            self.patterns.append(self._new_pattern())

        header = bytearray(self._header_raw or bytes(_HEADER_SIZE))
        if not self._header_raw:
            header[28], header[44:48] = 26, b'PTMF'
        if self._decode_text(self._name_raw) != self.songname or not self._name_raw:
            name = _encode_latin1(self.songname, 'Song name')
            if len(name) > 28:
                raise ValueError(f"Song name {self.songname!r} is longer than 28 characters.")
            header[:28] = name.ljust(28, b'\x00')
        else:
            header[:28] = self._name_raw
        header[29], header[30] = self.version & 0xFF, self.version >> 8
        struct.pack_into('<5H', header, 32, n_orders, n_samples, n_patterns, n_channels, 0)
        if any(not 0 <= p <= 255 for p in self.channel_panning[:32]):
            raise ValueError("Channel panning values are bytes (0-15 used).")
        header[64:96] = bytes(self.channel_panning[:32]).ljust(32, b'\x00')
        header[96:352] = bytes(orders)

        pos = _HEADER_SIZE + n_samples * _SAMPLE_HEADER_SIZE
        blocks = []
        offsets = [0] * 128
        for p_idx in range(n_patterns):
            start = -(-pos // 16) * 16
            if start >> 4 > 0xFFFF:
                raise ValueError("The patterns do not fit: PTM stores pattern offsets up to 1 MiB.")
            block = self._encode_pattern(self.patterns[p_idx], p_idx, n_channels)
            blocks.append(bytes(start - pos) + block)
            offsets[p_idx] = start >> 4
            pos = start + len(block)
        struct.pack_into('<128H', header, 352, *offsets)

        start = -(-pos // 16) * 16
        blocks.append(bytes(start - pos))
        sample_headers, bodies = [], []
        for idx, smp in enumerate(self.samples[:n_samples], start=1):
            sample_header, body = self._sample_header(smp, idx, start)
            sample_headers.append(sample_header)
            bodies.append(body)
            start += len(body)

        self._write_module(fname, bytes(header) + b''.join(sample_headers) + b''.join(blocks) + b''.join(bodies))
        if verbose:
            print('done.')
