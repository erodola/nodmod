"""Impulse Tracker (IT) modules: loading, editing, saving and playback timing."""

from __future__ import annotations

import array
import copy
import os
import operator
import struct
import sys
import warnings
from typing import Any, Callable, Literal, TypeVar

from . import _envelope, _module_io, _samplefile, _wav
from .types import ITEnvelope, ITInstrument, ITNote, ITSample, Pattern, Sample, normalize_loop_type
from .types import FileSource, FileTarget
from .effects import _UNNAMED_EFFECT_BASE, _played_effect_letter
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .song import (_check_cell_index, ORDER_END_MARKER, Song, _Padding, _check_pattern_repeats, _cut_sample_text, _decode_padded,
                   _encode_latin1, _encode_name, _planar_frames_to_load, _rebuild_order_list, _user_stacklevel)
from . import _openmpt_ext as _ext
from ._openmpt_ext import OpenMPTExtensions, instrument_block
from ._song_util import _check_field, _check_fields, _index, _is_index, _one_based_text, _stored_text
from .instrument_memory import InstrumentMemoryMixin
from ._instrument_bank import _InstrumentListMixin
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup, row_cells
from ._it_codec import (
    _WORD32 as _WORD32, _BIT_MASKS as _BIT_MASKS, _compressed_channel_end as _compressed_channel_end,
    _compressed_channel_scan as _compressed_channel_scan, _decompress_it_channel as _decompress_it_channel,
    _compress_it_channel as _compress_it_channel, _compressed_extent as _compressed_extent,
)

__all__ = ['ITSong']

_HEADER_SIZE = 0xC0
_INSTRUMENT_SIZE = 554
_SAMPLE_HEADER_SIZE = 80
_MIDI_CONFIG_SIZE = 4896
_HISTORY_ENTRY_SIZE = 8
_PATTERN_NAME_SIZE = 32
_CHANNEL_NAME_SIZE = 20
_NOTE_FADE_BYTE = 0xF6  # any value 120-252 means note fade; saving writes this one
# Longest sample loaded (in sample frames); longer lengths are cut to it. Protects
# against corrupt headers claiming gigabytes of (silent, missing) data.
_MAX_SAMPLE_LENGTH = 0x10000000



# IT sample flags
_SMP_DATA = 0x01
_SMP_16BIT = 0x02
_SMP_STEREO = 0x04
_SMP_COMPRESSED = 0x08
_SMP_LOOP = 0x10
_SMP_SUSTAIN = 0x20
_SMP_BIDI_LOOP = 0x40
_SMP_BIDI_SUSTAIN = 0x80

# IT sample convert flags
_CVT_SIGNED = 0x01
_CVT_BIG_ENDIAN = 0x02
_CVT_DELTA = 0x04
_CVT_PTM8TO16 = 0x08
_CVT_ADPCM = 0xFF
_CVT_OPL = 0x40          # OpenMPT extension: the sample is an OPL (FM synth) patch of 12 bytes
_OPL_PATCH_SIZE = 12

# (command letter, first raw value, last raw value, value offset) for the volume column.
_VOLUME_COLUMN = (
    ('v', 0, 64, 0),
    ('a', 65, 74, 65),
    ('b', 75, 84, 75),
    ('c', 85, 94, 85),
    ('d', 95, 104, 95),
    ('e', 105, 114, 105),
    ('f', 115, 124, 115),
    ('p', 128, 192, 128),
    ('g', 193, 202, 193),
    ('h', 203, 212, 203),
    ('o', 223, 232, 223),  # extended sample offsets
)


def _decode_volume_column(raw: int, table=_VOLUME_COLUMN) -> tuple[str, int]:
    """Convert an IT volume-column byte into ``(vol_cmd, vol_val)``."""
    for cmd, lo, hi, base in table:
        if lo <= raw <= hi:
            return cmd, raw - base
    return '', -1


def _encode_volume_column(cmd: str, value: int, table=_VOLUME_COLUMN) -> int:
    """Convert ``(vol_cmd, vol_val)`` into an IT volume-column byte."""
    for letter, lo, hi, base in table:
        if letter == cmd:
            if not 0 <= value <= hi - base:
                raise ValueError(f"Invalid volume-column value {cmd}{value} (expected 0-{hi - base}).")
            return base + value
    raise ValueError(f"Invalid volume-column command {cmd!r}.")


def _pattern_spans(read: Callable[[int, int], bytes], size: int, pointers: list[int]) -> list[tuple[int, int]]:
    """The packed bytes of each pattern the pattern ``pointers`` name that loads its cells (``read(at, n)``:
    the file's bytes, ``size`` long), as ``(start, end)`` with ``end`` cut at the end of the file. The loader
    and the probe both use it (see ``_check_pattern_repeats``)."""
    spans = []
    for ptr in pointers:
        if ptr == 0 or ptr + 8 > size:
            continue
        packed_len, n_rows = struct.unpack('<HH', read(ptr, 4))
        if ITSong.MIN_ROWS <= n_rows <= ITSong.MAX_ROWS:
            spans.append((ptr + 8, min(ptr + 8 + packed_len, size)))
    return spans


def _sample_frames(read: Callable[[int, int], bytes], size: int, data_ptr: int, length: int, width: int,
                   n_channels: int, compressed: bool, padding: _Padding) -> tuple[int, int, bool]:
    """How many frames of an IT sample's ``length`` load, its channels stored one after the other from
    ``data_ptr`` (``read(at, n)``: the file's bytes, ``size`` long), with ``padding`` counting the zeros
    for the frames the file lacks (see ``_Padding``). The loader and the probe both use it.

    An uncompressed sample keeps its frames as in ``_planar_frames_to_load``. A compressed one keeps at most
    8 frames per byte of the file from ``data_ptr`` on (4 when stereo: a frame takes at least one bit per
    channel); of those, all while the zeros for its silent frames (see :func:`_compressed_channel_scan`) fit
    the padding, otherwise the frames its first channel holds while the zeros for the other channels' silent
    ones fit, and past that the frames every channel holds.

    :return: ``(frames kept, where the stored bytes the sample spans end (past the end of the file when it
        is cut short), whether some frames kept are silent or the end of the file cuts a block short)``.
    """
    if not compressed:
        kept = _planar_frames_to_load(length, size - data_ptr, width, n_channels, padding)
        end = data_ptr + (n_channels - 1) * length * width + kept * width
        return kept, end, end > size

    def scan(frames: int) -> tuple[int, list[int], int]:
        # (each channel stored ``stored`` frames long, ``frames`` of them decoded)
        pos, prefixes, silent = data_ptr, [], 0
        for _ in range(n_channels):
            end, prefix, quiet = _compressed_channel_scan(read, size, pos, frames, width == 2)
            prefixes.append(prefix)
            silent += quiet
            pos = end if frames == stored else _compressed_channel_scan(read, size, pos, stored, width == 2)[0]
        return pos, prefixes, silent

    stored, length = length, min(length, max(size - data_ptr, 0) * (8 // n_channels))
    end, prefixes, silent = scan(length)
    if not silent or padding.take(silent * width):
        return length, end, silent > 0 or end > size     # (a last block the end of the file cuts short)
    kept = prefixes[0]
    silent = scan(kept)[2] if n_channels > 1 else 0
    if silent and not padding.take(silent * width):
        kept, silent = min(prefixes), 0
    return kept, end, silent > 0


def _compress_mode(value: object) -> str | None:
    """The sample compression ``save(compress_samples=value)`` asks for: None (uncompressed), ``'it214'``,
    ``'it215'`` or ``'preserve'``."""
    if value is False:
        return None
    if value is True:
        return 'it215'
    if isinstance(value, str) and value in ('it214', 'it215', 'preserve'):
        return value
    raise ValueError(f"Invalid compress_samples {value!r} (expected False, True, 'it214', 'it215' or 'preserve').")


def _decode_uncompressed(data: bytes, data_ptr: int, stored: int, length: int, is_16bit: bool, n_channels: int,
                         cvt: int) -> list[array.array]:
    """Decode ``length`` frames of each channel of an uncompressed IT sample, the channels stored one after
    the other from ``data_ptr``, each ``stored`` frames long. Frames past the end of the file are silent
    (zeros added once decoded, so that unsigned and delta-coded data end in silence too)."""
    width = 2 if is_16bit else 1
    channels = []
    for ch in range(n_channels):
        start = data_ptr + ch * stored * width
        chunk = bytes(data[start:start + length * width])
        if len(chunk) % width:
            # A frame the end of the file cuts in two: plain signed little-endian data keeps its low byte (its
            # high byte read as 0); otherwise it is silent too (a 0 byte would not decode to silence).
            plain = cvt & (_CVT_SIGNED | _CVT_BIG_ENDIAN | _CVT_DELTA) == _CVT_SIGNED
            chunk = chunk + bytes(width - len(chunk) % width) if plain else chunk[:len(chunk) - len(chunk) % width]
        wave = ITSong._decode_pcm(chunk, is_16bit, cvt)
        if len(wave) < length:
            wave.frombytes(bytes((length - len(wave)) * width))
        channels.append(wave)
    return channels


def _decompress_it_sample(data: bytes, pos: int, length: int, is_16bit: bool, it215: bool,
                          n_channels: int, stored: int | None = None) -> list[array.array]:
    """Decode ``length`` frames of each channel of a compressed IT sample, the channels stored one after the
    other, each ``stored`` frames long (by default ``length``; a sample cut short loads fewer)."""
    channels = []
    for _ in range(n_channels):
        values, end = _decompress_it_channel(data, pos, length, is_16bit, it215)
        channels.append(values)
        pos = end if stored is None or stored == length else _compressed_channel_end(data, pos, stored, is_16bit)
    return channels


_UNPARSED: Any = object()  # cache-miss marker (it stands in for a cached value)
_NOTE_STOPS = frozenset({'off', 'cut', 'fade'})
# Note text -> IT note number (C-0 = 0), as ITSong.note_index gives it for well-formed notes.
_NOTE_INDEX = {f"{name}{octave}": index * 1 + 12 * octave
               for index, name in enumerate(('C-', 'C#', 'D-', 'D#', 'E-', 'F-', 'F#', 'G-', 'G#', 'A-', 'A#', 'B-'))
               for octave in range(10)}

def _without_opl(smp: ITSample) -> ITSample:
    """A shallow copy of ``smp`` without its OPL patch (to encode the rest of its header)."""
    plain = copy.copy(smp)
    plain.opl_patch = None
    return plain


_ITSongT = TypeVar('_ITSongT', bound='ITSong')   # copy() returns the song's own class (MPTMSong)


def _version_raise_text(created_with: int, compatible_with: int, reserved: bytes) -> str | None:
    """How raising ``compatible_with`` to 0x0215 changes the way players treat the file, or None if it does not."""
    if created_with < 0x214 and compatible_with < 0x214:
        effect = "its Zxx filter macros, ignored in files made with and compatible with versions below 0x0214, now play"
    elif (compatible_with, created_with) in ((0x200, 0x202), (0x200, 0x214), (0x200, 0x217), (0x202, 0x214)):
        effect = "it is no longer played as a ModPlug Tracker file"
    elif created_with == compatible_with == 0x214 and reserved == b'CHBI':
        effect = "it is no longer played as a ChibiTracker file"
    else:
        return None
    return (f"IT 2.15 compressed samples need a file compatible with IT 2.15: compatible_with is raised from "
            f"0x{compatible_with:04X} to 0x0215, and {effect}. Save with compress_samples='it214' (or False) "
            "to keep the versions.")


class ITSong(_InstrumentListMixin, InstrumentMemoryMixin, Song):
    """Impulse Tracker song.

    Notes reference instruments when :attr:`uses_instruments` is True
    (instrument mode, which most IT files use) and samples directly otherwise
    (sample mode). Instruments map each note to a sample through their keyboard
    table (:attr:`ITInstrument.keyboard`).

    Patterns have a variable row count. IT files always have 64 channel slots;
    ``n_channels`` is the number of channels the patterns use. Order entries
    that refer to a pattern that is not stored are kept in ``pattern_seq`` and
    skipped during traversal, as they are when playing.

    Loading and saving are supported, including IT 2.14/2.15 compressed and
    stereo samples. Samples are saved uncompressed unless ``save()`` is given
    ``compress_samples`` (IT214, IT215, or each sample as loaded). Playback timing
    follows Impulse Tracker's rules (see :mod:`nodmod.playback` and
    :meth:`_timing_setup`).
    """

    _MAX_PATTERNS = 0xFE   # order values 254 and 255 are +++ and ---
    _INSTRUMENT_CLASS = ITInstrument       # (_InstrumentListMixin)
    _SAVE_MESSAGE = 'Saving'   # (Song.save)
    _MAX_SPEED = 255       # Axx

    # What a cell can hold (see Song._canonical_note / _canonical_effect).
    _NOTE_SPECIALS = ('off', 'cut', 'fade')
    _EFFECT_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    _FIRST_EFFECT_COMMAND = 1  # A = 1
    _EFFECT_EXAMPLE = 'A06'
    _UNNAMED_EFFECTS = True

    ROWS = 64
    MIN_ROWS = 1
    MAX_ROWS = 1024
    MAX_CHANNELS = 64

    # What the file layout stores (MPTMSong extends them).
    _VOLUME_COLUMN: tuple[tuple[str, int, int, int], ...] = _VOLUME_COLUMN
    # Pattern channel byte -> channel: 7 bits, for files OpenMPT saved with more than 64 channels (Impulse
    # Tracker writes channels 1-64 only).
    _CHANNEL_OF_BYTE = tuple((value & 0x7F) - 1 if value & 0x7F else 0 for value in range(256))
    _EXTENDED_CHANNELS = 127   # the most channels of a file OpenMPT saved with more than 64
    GLOBAL_EFFECTS = frozenset({'A', 'B', 'C', 'T', 'SB', 'SE', 'S6', 'V', 'W'})  # see Song.GLOBAL_EFFECTS
    _n_channels: int

    @property
    def default_speed(self) -> int:
        """Ticks per row at the start of the song (stored as ``initial_speed``; XM's name)."""
        return self.initial_speed

    @default_speed.setter
    def default_speed(self, value: int) -> None:
        self.initial_speed = value

    @property
    def default_tempo(self) -> int:
        """Tempo (BPM) at the start of the song (stored as ``initial_tempo``; XM's name)."""
        return self.initial_tempo

    @default_tempo.setter
    def default_tempo(self, value: int) -> None:
        self.initial_tempo = value

    @property
    def file_extension(self) -> str:
        """File extension used when saving IT songs."""
        return 'it'

    @property
    def n_channels(self) -> int:
        """Number of channels exposed by the pattern editing API."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        """Resize all patterns to ``n`` channels (1-64; MPTM: 1-127)."""
        if n < 1 or n > self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n} (expected 1-{self.MAX_CHANNELS}).")
        old = self._n_channels
        if self._plugin_data and n != old:
            def reset(values: list[int]) -> None:     # dropped and new channels play through no plugin
                values[min(old, n):max(old, n)] = [0] * len(values[min(old, n):max(old, n)])
            self._remap_plugin_channels(reset)
        self._n_channels = n
        for pat in self.patterns:
            self._resize_pattern_channels(pat, n)
        if len(self.channel_names) > n:      # names count as channels when the file is read
            del self.channel_names[n:]
            while self.channel_names and not self.channel_names[-1]:
                self.channel_names.pop()     # as a reload gives them
        self._on_mutation()

    @property
    def uses_instruments(self) -> bool:
        """True in instrument mode (notes reference instruments), False in sample mode."""
        return bool(self.flags & 0x04)

    @property
    def uses_linear_slides(self) -> bool:
        """True if the song uses linear frequency slides."""
        return bool(self.flags & 0x08)

    @property
    def uses_old_effects(self) -> bool:
        """True if the song uses IT's "old effects" (S3M-compatible) mode."""
        return bool(self.flags & 0x10)

    @property
    def uses_compatible_gxx(self) -> bool:
        """True if tone portamento (Gxx) uses IT's "compatible Gxx" mode."""
        return bool(self.flags & 0x20)

    def __init__(self) -> None:
        """Create an empty IT song (sample mode, 16 channels, one 64-row pattern)."""
        super().__init__()
        self.highlight_minor = 4
        self.highlight_major = 16
        self.created_with = 0x0214
        self.compatible_with = 0x0214
        self.flags = 0x09          # stereo + linear slides, sample mode
        self.special = 0x06        # edit history + pattern highlights
        self.global_volume = 128   # 0-128
        self.mix_volume = 48       # 0-128
        self.initial_speed = 6
        self.initial_tempo = 125
        self.panning_separation = 128
        self.pitch_wheel_depth = 0
        self.message = ""
        self.channel_panning: list[int] = [32] * self.MAX_CHANNELS
        self.channel_volume: list[int] = [64] * self.MAX_CHANNELS
        self.order_list_raw: list[int] = []
        self.edit_history: list[bytes] = []
        self.midi_config: bytes | None = None
        self.pattern_names: list[str] = []
        self.channel_names: list[str] = []
        self.instruments: list[ITInstrument] = []
        self.samples: list[ITSample] = []
        self.load_warnings: list[str] = []
        self._reserved = b'\x00' * 4
        self._plugin_data = b''   # the header data after the channel names (OpenMPT's mix-plugin chunks)

        self._n_channels = 16
        self.add_pattern()

    # ------------------------------------------------------------------
    # patterns and notes

    def _new_pattern(self, n_rows: int = ROWS, n_channels: int | None = None) -> Pattern:
        """Create an empty pattern filled with IT notes."""
        if n_channels is None:
            n_channels = self.n_channels
        return Pattern._from_cells(n_rows, n_channels, ITNote, {})   # the grid is built when first used

    @staticmethod
    def _resize_pattern_channels(pat: Pattern, n_channels: int) -> None:
        """Resize a pattern to ``n_channels`` channels using blank IT notes."""
        if pat.n_channels < n_channels:
            for _ in range(n_channels - pat.n_channels):
                pat.data.append([ITNote() for _ in range(pat.n_rows)])
        elif pat.n_channels > n_channels:
            pat.data = pat.data[:n_channels]
        pat.n_channels = n_channels

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for values in (self.channel_panning, self.channel_volume):
            values[ch1], values[ch2] = values[ch2], values[ch1]
        if self._plugin_data:
            def swap(plugins: list[int]) -> None:
                n = len(plugins)
                plugins += [0] * (max(ch1, ch2) + 1 - n)
                plugins[ch1], plugins[ch2] = plugins[ch2], plugins[ch1]
                del plugins[n:]
            self._remap_plugin_channels(swap)
        names = self.channel_names + [''] * (max(ch1, ch2) + 1 - len(self.channel_names))
        names[ch1], names[ch2] = names[ch2], names[ch1]
        while names and not names[-1]:
            names.pop()
        self.channel_names = names

    def _tracker_text(self) -> str:
        version = self.created_with
        if version >> 12 == 0:
            return f"Impulse Tracker {(version >> 8) & 0x0F}.{version & 0xFF:02X}"
        return {1: "Schism Tracker", 5: "OpenMPT"}.get(version >> 12, f"unknown tracker 0x{version:04X}")

    def copy(self: _ITSongT) -> _ITSongT:
        """Return a deep copy of the song, of the song's own class (an ``MPTMSong`` for an ``MPTMSong``)."""
        return copy.deepcopy(self)

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new empty pattern and add it to the order list.

        :param n_rows: Row count (1-1024; Impulse Tracker itself edits 32-200).
        :return: The new pattern index.
        """
        if n_rows < self.MIN_ROWS or n_rows > self.MAX_ROWS:
            raise ValueError(f"Invalid {self.file_extension.upper()} pattern row count {n_rows} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")
        if self._MAX_PATTERNS == 0xFE and len(self.patterns) >= 0xFE:
            raise ValueError("IT songs can play patterns 0-253 (order values 254 and 255 are +++ and ---).")
        self._check_new_pattern()
        self.patterns.append(self._new_pattern(n_rows))
        pat_idx = len(self.patterns) - 1
        self.pattern_seq.append(pat_idx)
        self._sequence_changed()
        self._on_mutation()
        return pat_idx

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> ITNote:
        """Return the stored note at a sequence position, row, and channel.

        The instrument is exactly what the cell stores (``0`` = none).
        ``get_note()`` (default ``resolved=True``) instead reports the
        instrument recalled from channel memory for note cells without one.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels-1}).")
        return pat.data[channel][row]

    def set_note(
        self,
        sequence_idx: int,
        channel: int,
        row: int,
        instrument_idx: int,
        period: str,
        effect: str | None = None,
        vol_cmd: str | None = None,
        vol_val: int | None = None,
    ):
        """Write an IT note in the given sequence pattern, channel, and row.

        Without ``effect`` the cell keeps its current effect. If ``vol_cmd``
        and ``vol_val`` are both omitted, the existing volume column is kept.

        :param instrument_idx: 1-based instrument (sample in sample mode) index, or 0.
        :param period: Note such as ``C-5``, or ``'off'``, ``'cut'``, ``'fade'``, ``''``.
        :param effect: Effect text. Omitted (``None``): the cell keeps its current effect. ``''``: the effect is cleared unless it is a global one (speed, tempo, jump, break, pattern loop or delay, global volume), which is kept.
        :param vol_cmd: Volume-column command letter (see :class:`ITNote`), or None to keep.
        :param vol_val: Volume-column value, or None to keep.
        :raises ValueError: IT cannot store the note, effect, instrument number or volume column.
        """
        period = self._canonical_note(period)
        instrument_idx = self._check_cell_instrument(instrument_idx)
        if effect is not None:
            effect = self._canonical_effect(effect)
        if vol_val is not None and vol_val.__class__ is not int:
            vol_val = _index('volume-column value', vol_val)   # TypeError for a bool or a non-int
        if vol_cmd is not None and vol_val is not None and vol_cmd != '' and vol_val >= 0:
            _encode_volume_column(vol_cmd, vol_val, self._VOLUME_COLUMN)  # raises ValueError if not stored
        cur_note = self.get_note_raw(sequence_idx, row, channel)
        if effect is None:
            effect = cur_note.effect  # not given: the cell keeps its effect
        elif effect == '':
            effect = self._preserved_effect(cur_note.effect)  # keep only global effects
        new_note = ITNote(instrument_idx, period, effect)
        if vol_cmd is None and vol_val is None:
            new_note.vol_cmd = cur_note.vol_cmd
            new_note.vol_val = cur_note.vol_val
        else:
            new_note.vol_cmd = vol_cmd if vol_cmd is not None else ''
            new_note.vol_val = vol_val if vol_val is not None else -1
        self._get_sequence_pattern(sequence_idx).data[channel][row] = new_note
        self._on_mutation()

    def set_note_rc(
        self,
        sequence_idx: int,
        row: int,
        channel: int,
        instrument_idx: int,
        period: str,
        effect: str | None = None,
        vol_cmd: str | None = None,
        vol_val: int | None = None,
    ):
        """Write a note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, vol_cmd, vol_val)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64, in the cell's volume column (IT has no set-volume effect)."""
        volume = self._check_range("volume", volume, 0, 64)
        note = self.get_note_raw(sequence_idx, row, channel)
        note.vol_cmd, note.vol_val = 'v', volume
        self._on_mutation()


    # ------------------------------------------------------------------
    # instruments and samples

    def get_instrument(self, instrument_idx: int) -> ITInstrument:
        """Return an instrument by 1-based index."""
        instrument_idx = _index('instrument index', instrument_idx)   # TypeError for a bool or a non-int
        if instrument_idx < 1 or instrument_idx > len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} ({_one_based_text(len(self.instruments), 'the song has no instruments')}).")
        return self.instruments[instrument_idx - 1]

    def list_instruments(self) -> list[ITInstrument]:
        """Return the instrument list (index 0 is instrument 1)."""
        return list(self.instruments)

    def get_sample(self, sample_idx: int) -> ITSample:
        """Return a sample by 1-based index."""
        sample_idx = _index('sample index', sample_idx)   # TypeError for a bool or a non-int
        if sample_idx < 1 or sample_idx > len(self.samples):
            raise IndexError(f"Invalid sample index {sample_idx} ({_one_based_text(len(self.samples), 'the song has no samples')}).")
        return self.samples[sample_idx - 1]

    def list_samples(self) -> list[ITSample]:
        """Return the sample list (index 0 is sample 1)."""
        return list(self.samples)

    def get_used_instruments(
        self,
        *,
        scope: str = "sequence",
        order: str = "sorted",
        resolved: bool = True,
    ) -> list[int]:
        """Return instrument indices used under sequence or reachable scope.

        In sample mode notes reference samples, so this returns an empty list.
        With ``resolved=True`` (default), note cells without an instrument
        count the instrument recalled from channel memory. Numbers of
        instruments that are not stored (they play nothing) are left out.
        """
        self._validate_used_resource_args(scope, order)
        if not self.uses_instruments:
            return []
        used = [i for i in self._memory_used_instruments(scope, resolved) if i <= len(self.instruments)]
        return self._finalize_used_values(used, order)

    def get_used_samples(
        self,
        *,
        scope: str = "sequence",
        order: str = "sorted",
        resolved: bool = True,
    ) -> list[int]:
        """Return sample indices used under sequence or reachable scope.

        In sample mode these are the sample numbers in note cells. In
        instrument mode each played note is mapped through its instrument's
        keyboard table. With ``resolved=True`` (default), note cells without an
        instrument use the instrument recalled from channel memory. Numbers of
        samples that are not stored (they play nothing) are left out.
        """
        self._validate_used_resource_args(scope, order)
        if not self.uses_instruments:
            used = [i for i in self._memory_used_instruments(scope, resolved) if i <= len(self.samples)]
            return self._finalize_used_values(used, order)

        seen: set[int] = set()
        first_use: list[int] = []
        for inst_idx, period in self._memory_instrument_notes(scope, resolved):
            if inst_idx > len(self.instruments) or period in ('', 'off', 'cut', 'fade'):
                continue
            sample_idx = self.instruments[inst_idx - 1].keyboard[self.note_index(period)][1]
            if 0 < sample_idx <= len(self.samples) and sample_idx not in seen:
                seen.add(sample_idx)
                first_use.append(sample_idx)
        return self._finalize_used_values(first_use, order)

    # ------------------------------------------------------------------
    # patterns and channels

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[ITNote() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the row count of the pattern at a sequence position (1-1024).

        Rows are cut from, or empty rows added to, the end of the pattern.
        """
        if n_rows < self.MIN_ROWS or n_rows > self.MAX_ROWS:
            raise ValueError(f"Invalid {self.file_extension.upper()} pattern row count {n_rows} (expected {self.MIN_ROWS}-{self.MAX_ROWS}).")
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return                      # the rows it has: nothing changes, and a loaded pattern stays as stored
        for column in pat.data:
            del column[n_rows:]
            column.extend(ITNote() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        self._on_mutation()

    def _check_channel(self, channel: int) -> None:
        """Raise IndexError unless ``channel`` is a valid 0-based channel."""
        if not _is_index(channel) or not 0 <= channel < self.n_channels:   # (a bool is not an index)
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")

    def _highest_used_channel(self) -> int:
        """Return the highest 0-based channel with a non-empty cell in any pattern (-1 if none)."""
        highest = -1
        for pat in self.patterns:
            stored = pat._stored_cells()     # while the grid is not built, only the stored cells can be used
            for channel in range(pat.n_channels - 1, highest, -1):
                column = stored.get(channel, {}).values() if stored is not None else pat.data[channel]
                if any(not note.is_empty() for note in column):
                    highest = channel
                    break
        return highest

    def set_n_channels(self, n: int) -> None:
        """Set the number of channels (1-64; MPTM: 1-127), adding empty channels or dropping the last ones."""
        self.n_channels = n

    def add_channel(self, count: int = 1) -> None:
        """Append ``count`` empty channels to every pattern."""
        self.n_channels = self.n_channels + count

    def remove_channel(self, channel: int) -> None:
        """Delete a channel from every pattern; later channels move one place left.

        Their default panning, volume and name move with them.
        """
        self._check_channel(channel)
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        for pat in self.patterns:
            if channel < pat.n_channels:
                pat.data.pop(channel)
                pat.n_channels -= 1
        for settings, default in ((self.channel_panning, 32), (self.channel_volume, 64)):
            settings.pop(channel)
            settings.append(default)
        if channel < len(self.channel_names):
            self.channel_names.pop(channel)
        if self._plugin_data:
            def remove(values: list[int]) -> None:
                if channel < len(values):
                    values[channel:channel + 1] = []
                    values.append(0)
            self._remap_plugin_channels(remove)
        self._n_channels -= 1
        self._on_mutation()

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [ITNote() for _ in range(pat.n_rows)]
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern.

        Global effects (speed, tempo, jumps, breaks, pattern loops and delays,
        global volume; see ``GLOBAL_EFFECTS``) stay, so the song's timing is
        unchanged. This edits the patterns; it is not a reversible mute. To silence a channel without editing
        patterns, use :meth:`set_channel_enabled`.

        :param channel: 0-based channel index.
        """
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [ITNote(effect=self._preserved_effect(note.effect)) for note in pat.data[channel]]
        self._on_mutation()

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Enable or disable (mute) a channel at playback, keeping its notes."""
        self._check_channel(channel)
        pan = self.channel_panning[channel]
        self.channel_panning[channel] = (pan & 0x7F) if enabled else (pan | 0x80)

    def is_channel_enabled(self, channel: int) -> bool:
        """Return False if the channel is disabled (muted) in the header."""
        self._check_channel(channel)
        return not self.channel_panning[channel] & 0x80

    def set_default_channel_panning(self, channel: int, panning: int | str) -> None:
        """Set a channel's panning at the start of the song: 0 (left) to 64 (right), or ``'surround'``."""
        self._check_channel(channel)
        if panning == 'surround':
            value = 100
        else:
            panning = self._check_range("channel panning", panning, 0, 64)
            assert isinstance(panning, int)        # _check_range checked it
            value = panning
        self.channel_panning[channel] = (self.channel_panning[channel] & 0x80) | value

    def set_default_channel_volume(self, channel: int, volume: int) -> None:
        """Set a channel's volume at the start of the song, 0-64."""
        self._check_channel(channel)
        volume = self._check_range("channel volume", volume, 0, 64)
        self.channel_volume[channel] = volume

    def set_channel_name(self, channel: int, name: str) -> None:
        """Name a channel (at most 20 characters; stored in the file's ``CNAM`` block)."""
        self._check_channel(channel)
        if len(name) > 20:
            raise ValueError(f"Channel name {name!r} is longer than 20 characters.")
        while len(self.channel_names) <= channel:
            self.channel_names.append('')
        self.channel_names[channel] = name

    # ------------------------------------------------------------------
    # song settings

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with."""
        speed = self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed

    def scale_volume(self, factor: float, *, sample=None, instrument=None, channel: int | None = None) -> list[str]:
        """Make one sample, instrument or channel louder or quieter by ``factor``.

        IT scales its own volume controls, which multiply everything the
        sample, instrument or channel plays: the sample's global volume
        (0-64), the instrument's (0-128, instrument mode), or the channel's
        starting volume and every ``Mxx`` in it (0-64; ``Nxy`` slides are
        scaled with them). See
        :meth:`Song.scale_volume` for the arguments and the notes returned.
        """
        factor = _scaling.check_factor(factor, "volume", allow_zero=True)
        given = [v for v in (sample, instrument, channel) if v is not None]
        if len(given) != 1:
            raise TypeError("Give one of sample=, instrument= or channel=.")
        capped = []

        def scale(value: int, top: int) -> int:
            new = _scaling.scaled(value, factor)
            if new > top:
                capped.append(top)
                new = top
            return new

        if sample is not None:
            smp = self.get_sample(sample)
            smp.global_volume = scale(smp.global_volume, 64)
        elif instrument is not None:
            if not self.uses_instruments:
                raise ValueError("This song does not use instruments; give sample=.")
            inst = self.get_instrument(instrument)
            inst.global_volume = scale(inst.global_volume, 128)
        else:
            if channel is None or not _is_index(channel) or not 0 <= channel < self.n_channels:
                raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")
            self.channel_volume[channel] = scale(self.channel_volume[channel], 64)
            for pat in self.patterns:
                if channel >= pat.n_channels:
                    continue
                for note in pat.data[channel]:
                    if note.effect[:1] not in ('M', 'N') or len(note.effect) != 3:
                        continue
                    try:
                        arg = int(note.effect[1:], 16)
                    except ValueError:
                        continue
                    if note.effect[0] == 'M':
                        note.effect = f"M{scale(min(arg, 64), 64):02X}"
                    else:  # channel volume slide: its speed, as the volumes it slides
                        note.effect = f"N{_scaling.scale_slide_arg(arg, factor, True):02X}"
        self._on_mutation()
        if not capped:
            return []
        n, top = len(capped), capped[0]
        return [f"{n} volume{'s' if n > 1 else ''} reached the maximum, {top}, and "
                f"{'are' if n > 1 else 'is'} louder by less than {factor:g}x"]

    def set_default_tempo(self, bpm: int) -> None:
        """Set the tempo in BPM (32-255) the song starts with."""
        bpm = self._check_range("tempo", bpm, 32, 255)
        self.initial_tempo = bpm

    def set_linear_slides(self, enabled: bool) -> None:
        """Use linear (True, the default) or Amiga-style (False) frequency slides."""
        self.flags = (self.flags | 0x08) if enabled else (self.flags & ~0x08)

    def set_instrument_mode(self, enabled: bool, *, create_instruments: bool | None = None) -> None:
        """Switch between instrument mode (notes play instruments) and sample mode.

        In instrument mode, note cells reference instruments, which map notes to
        samples, so notes written in sample mode would point at instruments that
        do not exist. When switching on in a song without instruments, one
        instrument per sample can be created first (instrument N plays sample N
        on every note), so the song sounds the same.

        :param create_instruments: ``None`` (default) creates them only if some
            note cell references a sample; ``True`` / ``False`` force the choice.
        """
        if enabled and not self.instruments:
            if create_instruments is None:
                create_instruments = self._notes_name_samples()
            if create_instruments:
                if len(self.samples) > 255:
                    raise ValueError("Cannot create one instrument per sample: an instrument's note map "
                                     f"can name samples 1-255 (the song has {len(self.samples)}).")
                for sample_idx, sample in enumerate(self.samples, start=1):
                    inst = ITInstrument()
                    inst.name = sample.name
                    inst.keyboard = [(note, sample_idx) for note in range(120)]
                    self.instruments.append(inst)
        self.flags = (self.flags | 0x04) if enabled else (self.flags & ~0x04)
        self._on_mutation()

    def _notes_name_samples(self) -> bool:
        """Whether a note cell names a sample (or instrument) number."""
        return any(note.instrument_idx for pat in self.patterns for column in pat.data for note in column)

    def _instruments_created_on_adding(self) -> int:
        """How many instruments adding one creates first: switching a song in sample mode, without
        instruments, to instrument mode creates one per sample when a note names one (see
        :meth:`set_instrument_mode`)."""
        if self.uses_instruments or self.instruments or not self._notes_name_samples():
            return 0
        return len(self.samples)

    # ------------------------------------------------------------------
    # samples

    def add_sample(self, sample: ITSample) -> int:
        """Append a sample and return its 1-based index."""
        if not isinstance(sample, ITSample):
            raise TypeError(f"Expected an ITSample, got {type(sample).__name__}.")
        self.samples.append(sample)
        return len(self.samples)

    def new_sample(self, name: str = "") -> int:
        """Append an empty sample and return its 1-based index."""
        sample = ITSample()
        sample.name = name
        return self.add_sample(sample)

    @_samplefile.loads_sample_files(lambda result, args: (result,), stereo=True, its='_load_its')
    def load_sample(self, fname: FileSource, name: str | None = None) -> int:
        """Load a WAV, 8SVX or ``.its`` file (told apart by their header bytes) as a new sample and return
        its 1-based index.

        An ``.its`` file keeps every field of its sample header. An 8SVX file gives an 8-bit sample with its
        name, volume and loop. Otherwise ``fname`` is a path, an ``os.PathLike`` or a binary file object holding
        8/16/24/32-bit PCM or 32/64-bit floating-point audio. The WAV's sample rate
        becomes the sample's C-5 playback rate, so a note ``C-5`` plays it at its
        original pitch. Stereo audio stays stereo; more channels are mixed down to
        mono. 24-bit, 32-bit and floating-point audio is reduced to 16 bits.
        """
        if name is not None and len(name) > 25:
            raise ValueError(f"Sample name {name!r} is longer than 25 characters.")
        audio = _wav.read_wav(fname)
        if audio.channels > 2:
            audio = _wav.to_mono(audio)
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        pcm = _wav.to_array(audio)
        n_channels = audio.channels
        file_name = _wav.source_name(fname)
        sample = ITSample()
        sample.name = os.path.splitext(file_name)[0][:25] if name is None else name
        sample.filename = file_name[:12]
        sample.is_16bit = audio.width == 2
        sample.c5speed = audio.rate
        if n_channels == 2:
            sample.is_stereo = True
            sample.waveform, sample.waveform_right = pcm[0::2], pcm[1::2]
        else:
            sample.waveform = pcm
        return self.add_sample(sample)

    def load_sample_from_raw(
        self,
        raw: bytes | bytearray | list[float] | tuple[float, ...],
        sample_width: int,
        c5speed: int = 8363,
        name: str = "",
    ) -> int:
        """Create a mono sample from raw PCM and return its 1-based index.

        :param raw: Signed little-endian PCM bytes, or floats in ``[-1.0, 1.0]``.
        :param sample_width: 1 (8-bit) or 2 (16-bit).
        :param c5speed: Playback rate of the note ``C-5``, in Hz.
        :param name: Sample name.
        """
        sample_width = _index('sample_width', sample_width)   # TypeError for a bool or a non-int
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (expected 1 or 2).")
        c5speed = self._check_range("C-5 speed", c5speed, 1, 9_999_999)
        typecode, peak = ('b', 127) if sample_width == 1 else ('h', 32767)
        if isinstance(raw, (list, tuple)):
            pcm = array.array(typecode, (int(max(-1.0, min(1.0, v)) * peak) for v in raw))
        else:
            pcm = array.array(typecode)
            pcm.frombytes(bytes(raw))
            if sample_width == 2 and sys.byteorder == 'big':
                pcm.byteswap()
        sample = ITSample()
        sample.name = name
        sample.waveform = pcm
        sample.is_16bit = sample_width == 2
        sample.c5speed = c5speed
        return self.add_sample(sample)

    def save_sample(self, sample_idx: int, fname: FileTarget, *, file_format: str | None = None) -> None:
        """Write a sample to a WAV file at its C-5 playback rate (stereo samples stay stereo).

        ``fname`` is a path, an ``os.PathLike`` or a binary file object. ``file_format`` (keyword):
        ``'wav'``, ``'its'`` (an Impulse Tracker sample: its header and data, uncompressed) or
        ``'8svx'`` (8-bit mono samples); ``None`` picks it from ``fname``'s extension (``.its`` gives
        ITS; ``.8svx``, ``.iff`` and ``.svx`` 8SVX; any other, a type the sample cannot take, or a file
        object without a name, WAV). An explicit ``file_format`` the sample cannot take raises ``ValueError``.
        """
        kind = _samplefile.resolve(fname, file_format, ('wav', 'its', '8svx'), 'save_sample')
        if kind == 'its':
            return self._save_its(sample_idx, fname)
        smp = self.get_sample(sample_idx)
        if not len(smp.waveform):
            raise ValueError(f"Sample {sample_idx} has no waveform data"
                             + (" (it is an FM instrument)." if smp.opl_patch is not None else "."))
        channels = [smp.waveform]
        if smp.is_stereo:       # its channels as save() checks them
            right = smp.waveform_right
            if right is None or len(right) != len(smp.waveform):
                found = 'none' if right is None else f"{len(right)} frames"
                raise ValueError(f"Sample {sample_idx} is stereo: waveform_right needs the same length as "
                                 f"waveform ({len(smp.waveform)} frames; found {found}).")
            channels.append(right)
        pcm = array.array(smp.waveform.typecode, [0] * (len(smp.waveform) * len(channels)))
        for offset, channel in enumerate(channels):
            pcm[offset::len(channels)] = channel
        rate = min(smp.c5speed, 0xFFFFFFFF) if smp.c5speed > 0 else 8363   # 0 plays at 8363 Hz
        audio = _wav.WavAudio(list(pcm), 2 if smp.is_16bit else 1, len(channels), rate)
        _samplefile.write(fname, audio, smp, kind, volume_max=self._SAMPLE_FILE_VOLUME_MAX)

    def remove_sample(self, sample_idx: int) -> None:
        """Empty a sample slot. Indices are kept, so notes and instruments still refer to the same slots."""
        self.get_sample(sample_idx)
        self.samples[sample_idx - 1] = ITSample()
        self._on_mutation()

    _SAMPLE_TUNING_FIELDS: tuple[str, ...] = ('c5speed',)

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False, right: bool = False):
        """Return a sample's data (8- or 16-bit); ``right=True``: a stereo sample's right channel.

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized, right)

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data with mono data (a stereo sample becomes mono).

        ``pcm`` is ``array('b')`` / ``array('h')``, raw signed little-endian bytes,
        or floats in ``[-1.0, 1.0]`` (multiplied by 128 or 32768, rounded, clipped;
        see :mod:`nodmod.pcm`). ``sample_width`` (1 or 2) is the width of raw bytes
        and of the stored result for floats; it defaults to the sample's own.
        Name, volume, tuning and everything that uses the sample stay; the loop
        stays too, cut to the new length.
        """
        smp = self.get_sample(sample_idx)
        self._set_pcm(smp, pcm, sample_width)
        smp.opl_patch = None                 # PCM now: no longer an FM instrument

    def replace_sample(self, sample_idx: int, source, *, keep_loop: bool = True, keep_tuning: bool = False) -> None:
        """Replace a sample's audio, keeping its slot, name, volume and everything that uses it.

        :param source: A WAV, 8SVX or ``.its`` file (a path or a readable binary file object), or a sample
            object of this format (e.g. from another song). An FM (OPL) instrument, from an ``.its`` file or
            a sample object, gives its patch.
        :param keep_loop: Keep the loop points (cut to the new length); ``False`` takes the
            new sample's (none, for a WAV).
        :param keep_tuning: Keep the tuning (``c5speed``); ``False`` (default) tunes it to the
            new audio's rate, so it plays at its own pitch.
        """
        target = self.get_sample(sample_idx)
        loaded = None
        if isinstance(source, (str, os.PathLike)) or _module_io.is_reader(source):
            # Read once here: an .its file may hold an FM (OPL) instrument, which keeps its patch (#324).
            scratch = ITSong()
            loaded = scratch.get_sample(scratch.load_sample(source))
            if _module_io.is_reader(source) or (loaded.opl_patch is not None and not len(loaded.waveform)):
                source = loaded
        if isinstance(source, ITSample) and source.opl_patch is not None and not len(source.waveform):
            # An FM (OPL) instrument: it takes the patch instead of audio.
            if type(source) is not type(target):
                raise TypeError(f"Expected a {type(target).__name__} or a WAV path, got {type(source).__name__}.")
            target.__dict__.pop('_pending', None)     # (its old data is not decoded)
            target.waveform = array.array('b')
            target.waveform_right, target.is_stereo, target.is_16bit = None, False, source.is_16bit
            # The data flags its header stores are the OPL sample's own, none of the old data's (#318).
            target.was_compressed = False
            data_flags = _SMP_16BIT | _SMP_STEREO | _SMP_COMPRESSED
            target._flags = target._flags & ~data_flags | source._flags & data_flags
            target.opl_patch = source.opl_patch
            if not keep_tuning:
                for field in self._SAMPLE_TUNING_FIELDS:
                    setattr(target, field, getattr(source, field))
            if not keep_loop:
                for field in ('repeat_point', 'repeat_len', 'sustain_loop_start', 'sustain_loop_len'):
                    setattr(target, field, getattr(source, field))
                target.loop_type, target.sustain_loop_type = source.loop_type, source.sustain_loop_type
            self._on_mutation()
            return

        def load(path: str) -> ITSample:
            if loaded is not None:
                return loaded
            scratch = ITSong()
            return scratch.get_sample(scratch.load_sample(path))

        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)
        target.opl_patch = None              # audio now: no longer an FM instrument

    def duplicate_sample(self, sample_idx: int) -> int:
        """Append a copy of a sample and return the copy's 1-based index."""
        return self.add_sample(copy.deepcopy(self.get_sample(sample_idx)))

    def copy_sample_from(self, src: 'ITSong', sample_idx: int) -> int:
        """Append a copy of another IT song's sample and return its 1-based index here."""
        self._check_same_format(src, 'copy_sample_from')
        return self.add_sample(copy.deepcopy(src.get_sample(sample_idx)))

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Rename a sample (at most 25 characters)."""
        if len(name) > 25:
            raise ValueError(f"Sample name {name!r} is longer than 25 characters.")
        self.get_sample(sample_idx).name = name

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume notes start with when they use this sample, 0-64."""
        volume = self._check_range("sample volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = volume

    def set_sample_global_volume(self, sample_idx: int, volume: int) -> None:
        """Set the sample's global volume, 0-64, which scales every note played with it."""
        volume = self._check_range("sample global volume", volume, 0, 64)
        self.get_sample(sample_idx).global_volume = volume

    def set_sample_panning(self, sample_idx: int, panning: int | None) -> None:
        """Make notes using this sample start at a panning of 0 (left) to 64 (right); None turns it off."""
        smp = self.get_sample(sample_idx)
        if panning is None:
            smp.use_panning = False
            return
        panning = self._check_range("sample panning", panning, 0, 64)
        smp.panning, smp.use_panning = panning, True

    def set_sample_rate(self, sample_idx: int, c5speed: int) -> None:
        """Set the playback rate in Hz of the note ``C-5`` (IT's "C5 speed"); it tunes the sample."""
        c5speed = self._check_range("C-5 speed", c5speed, 1, 9_999_999)
        self.get_sample(sample_idx).c5speed = c5speed

    def get_sample_rate(self, sample_idx: int) -> int:
        """Return the playback rate in Hz of the note ``C-5`` for a sample (its C5 speed)."""
        return self.get_sample(sample_idx).c5speed

    def get_sample_duration(self, sample_idx: int, period: str | None = "C-5") -> float:
        """Return how long a sample plays, in seconds, at the note ``period``.

        ``C-5`` (also ``None``) plays it at its C5 speed (:meth:`get_sample_rate`):
        a speed of 0 plays as 8363 Hz, and speeds under 256 Hz at 256 Hz.
        Other notes are scaled by equal temperament. Loops are not counted.
        Players cap very high pitches, so extreme notes play longer than this.

        :raises ValueError: The sample has no data, its C5 speed is negative, or
            ``period`` is not an IT note.
        """
        smp = self.get_sample(sample_idx)
        rate = smp.c5speed
        if rate < 0:
            raise ValueError(f"Sample {sample_idx} has a negative C5 speed ({rate}).")
        rate = 8363 if rate == 0 else max(rate, 256)
        return self._sample_seconds(smp, f"Sample {sample_idx}", rate, period, "C-5")

    @staticmethod
    def _loop_type(loop_type: int | str) -> int:
        """Accept ``Sample.LOOP_*`` constants or loop type names."""
        return normalize_loop_type(loop_type)

    def _check_loop(self, sample_idx: int, start: int, length: int) -> ITSample:
        """Return the sample after checking that a loop fits inside it."""
        self._check_loop_ints(start, length)
        smp = self.get_sample(sample_idx)
        if start < 0 or length < 0 or start + length > len(smp.waveform):
            raise ValueError(f"Loop {start}+{length} does not fit sample {sample_idx} ({len(smp.waveform)} samples).")
        return smp

    def set_sample_loop(self, sample_idx: int, start: int, length: int, loop_type: int | str = 'forward') -> None:
        """Set the sample's loop, in samples. ``loop_type``: ``'none'``, ``'forward'`` or ``'pingpong'``."""
        smp = self._check_loop(sample_idx, start, length)
        smp.repeat_point, smp.repeat_len, smp.loop_type = start, length, self._loop_type(loop_type)

    def set_sample_sustain_loop(self, sample_idx: int, start: int, length: int,
                                loop_type: int | str = 'forward') -> None:
        """Set the sustain loop: it plays while the note is held, then the regular loop takes over."""
        smp = self._check_loop(sample_idx, start, length)
        smp.sustain_loop_start, smp.sustain_loop_len = start, length
        smp.sustain_loop_type = self._loop_type(loop_type)

    def set_sample_vibrato(self, sample_idx: int, waveform: int | str, speed: int, depth: int, rate: int) -> None:
        """Set the sample's automatic vibrato.

        :param waveform: ``'sine'``, ``'ramp'`` (ramp down), ``'square'``, ``'random'`` or 0-3.
        :param speed: 0-64. :param depth: 0-64. :param rate: sweep, 0-64 (how fast it builds up).
        """
        shapes = {'sine': 0, 'ramp': 1, 'square': 2, 'random': 3}
        wave_id = shapes.get(waveform, waveform) if isinstance(waveform, str) else waveform
        wave_id = self._check_range("vibrato waveform", wave_id, 0, 3)
        for what, value in (("vibrato speed", speed), ("vibrato depth", depth), ("vibrato rate", rate)):
            value = self._check_range(what, value, 0, 64)
        smp = self.get_sample(sample_idx)
        smp.vibrato_type = wave_id
        smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_rate = speed, depth, rate

    # ------------------------------------------------------------------
    # instruments

    def add_instrument(self, instrument: ITInstrument) -> int:
        """Append an instrument and return its 1-based index (see :meth:`new_instrument`)."""
        if not isinstance(instrument, ITInstrument):
            raise TypeError(f"Expected an ITInstrument, got {type(instrument).__name__}.")
        if not self.uses_instruments:
            self.set_instrument_mode(True)
        self.instruments.append(instrument)
        self._on_mutation()
        return len(self.instruments)

    def new_instrument(self, name: str = "", sample_idx: int | None = None) -> int:
        """Create an instrument and return its 1-based index.

        With ``sample_idx`` every note plays that sample. A song in sample mode
        is switched to instrument mode first (see :meth:`set_instrument_mode`),
        so its existing notes keep playing the same samples.
        """
        inst = ITInstrument()
        inst.name = name
        if sample_idx is not None:
            self.get_sample(sample_idx)
            self._check_keyboard_sample(sample_idx)
            inst.keyboard = [(note, sample_idx) for note in range(120)]
        return self.add_instrument(inst)

    def _remove_unused_sounds(self) -> None:
        if self.uses_instruments:
            self.remove_unused_instruments()
        self.remove_unused_samples()

    def remove_unused_instruments(self) -> dict[int, int]:
        """Remove the instruments no note names and renumber the rest; return ``{old: new}``.

        Notes are renumbered to match. An instrument counts as used when a note in
        any stored pattern names it (call ``remove_unused_patterns()`` first to
        count only the patterns the song plays).

        :raises ValueError: The song is in sample mode, where notes play samples.
        """
        if not self.uses_instruments:
            raise ValueError("This IT song is in sample mode: notes play samples, not instruments.")
        return super().remove_unused_instruments()

    def remove_unused_samples(self) -> dict[int, int]:
        """Remove the samples nothing plays and renumber the rest; return ``{old: new}``.

        In instrument mode a sample is used when an instrument's keyboard maps a
        note to it (call ``remove_unused_instruments()`` first), and keyboards are
        renumbered; in sample mode, when a note names it, and notes are renumbered.
        """
        if self.uses_instruments:
            used = sorted({smp for inst in self.instruments for _, smp in inst.keyboard
                           if 1 <= smp <= len(self.samples)})
            self.samples, mapping = self._compact_note_slots(self.samples, used)
            for inst in self.instruments:
                inst.keyboard = [(note, mapping.get(smp, smp)) for note, smp in inst.keyboard]
        else:
            used = self._note_numbers_used(len(self.samples))
            self.samples, mapping = self._compact_note_slots(self.samples, used)
            self._renumber_notes(mapping)
        self._on_mutation()
        return mapping

    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument (sharing its samples) and return the copy's index."""
        return self.add_instrument(copy.deepcopy(self.get_instrument(instrument_idx)))

    def copy_instrument_from(self, src: 'ITSong', instrument_idx: int) -> int:
        """Copy an instrument and the samples it plays from another IT song; return its index here.

        Instrument mode is turned on first (see :meth:`set_instrument_mode`), so a song in sample mode
        gets one instrument per sample it had before, none for the copied samples. On an error the
        song is left unchanged.
        """
        self._check_same_format(src, 'copy_instrument_from')
        inst = copy.deepcopy(src.get_instrument(instrument_idx))
        used = {smp for _, smp in inst.keyboard if smp and smp <= len(src.samples)}
        if used:                             # checked before the song changes
            self._check_keyboard_sample(len(self.samples) + len(used))
        saved = (list(self.samples), list(self.instruments), self.flags)
        try:
            # Instrument mode first: the song's own samples get their instruments, the copied ones none (#337).
            if not self.uses_instruments:
                self.set_instrument_mode(True)
            new_index: dict[int, int] = {}
            for note, (play_note, smp) in enumerate(inst.keyboard):
                if smp and smp <= len(src.samples):
                    if smp not in new_index:
                        new_index[smp] = self.copy_sample_from(src, smp)
                    inst.keyboard[note] = (play_note, new_index[smp])
            return self.add_instrument(inst)
        except BaseException:                # (a limit of the format: the song is left as it was)
            self.samples[:], self.instruments[:], self.flags = saved
            self._on_mutation()
            raise

    # ---- .its sample and .iti instrument files (#236) ------------------------------------------------

    def _read_file_blocks(self, data: bytes, instrument: bool, n_samples: int, label: str
                          ) -> tuple[ITInstrument | None, list[ITSample]]:
        """Decode an ``.iti`` file (``instrument``: an IMPI block, then ``n_samples`` IMPS headers) or an
        ``.its`` file (one IMPS header) with the module loader's own readers. Raises ValueError when a
        header is missing or the data is cut short."""
        # The readers take a block at offset 0 as none: the file is read 4 bytes in, its data offsets moved with it.
        shift = 4
        buf = bytearray(shift) + data
        first = _INSTRUMENT_SIZE if instrument else 0
        headers = [first + _SAMPLE_HEADER_SIZE * i for i in range(n_samples)]
        data_start = first + _SAMPLE_HEADER_SIZE * n_samples     # the sample data follows the headers
        for number, at in enumerate(headers, start=1):
            if data[at:at + 4] != b'IMPS' or at + _SAMPLE_HEADER_SIZE > len(data):
                raise ValueError(f"{label} is truncated or damaged: sample header {number} is missing.")
            ptr = struct.unpack_from('<I', data, at + 0x48)[0]
            length = struct.unpack_from('<I', data, at + 0x30)[0]
            if data[at + 0x12] & _SMP_DATA and length and ptr < data_start:
                raise ValueError(f"{label} is damaged: sample {number}'s data offset ({ptr}) is inside the "
                                 f"headers (its data starts at {data_start} or later).")
            struct.pack_into('<I', buf, shift + at + 0x48, min(0xFFFFFFFF, ptr + shift))
        blob = bytes(buf)
        saved = (self.__dict__.get('_blocks'), self.load_warnings, self.created_with)
        self.__dict__['_blocks'], self.load_warnings = [], []
        self.created_with = max(self.created_with, 0x214)     # (the stereo flag counts from IT 2.14)
        try:
            inst = self._load_instrument(blob, shift, False) if instrument else None
            # One padding for the file, as for a module: data offsets that repeat or overlap are charged (#323).
            padding = _Padding(len(blob))
            samples = [self._load_sample(blob, shift + at, i + 1, label, padding) for i, at in enumerate(headers)]
            problems = self.load_warnings
        finally:
            blocks, self.load_warnings, self.created_with = saved
            if blocks is None:
                self.__dict__.pop('_blocks', None)
            else:
                self.__dict__['_blocks'] = blocks
        if problems:
            raise ValueError(f"{label}: {problems[0]}")
        return inst, samples

    def _load_its(self, data: bytes, name: str | None) -> int:
        """Load an ``.its`` file's bytes (see :meth:`load_sample`) as a new sample."""
        if name is not None and len(name) > 25:
            raise ValueError(f"Sample name {name!r} is longer than 25 characters.")
        if len(data) < _SAMPLE_HEADER_SIZE:
            raise ValueError(f"The .its file is truncated: {len(data)} bytes, its header takes {_SAMPLE_HEADER_SIZE}.")
        _, (sample,) = self._read_file_blocks(data, False, 1, 'The .its file')
        if name is not None:
            sample.name = name
        return self.add_sample(sample)

    def _save_its(self, sample_idx: int, target: FileTarget) -> None:
        """Write a sample as an ``.its`` file: its 80-byte header, then its data, uncompressed."""
        smp = self.get_sample(sample_idx)
        if not smp.has_data:
            raise ValueError(f"Sample {sample_idx} has no waveform data.")
        _module_io.write(target, self._encode_sample_header(smp, _SAMPLE_HEADER_SIZE) + self._encode_sample_data(smp))

    def save_instrument(self, instrument_idx: int, target: FileTarget, *, file_format: str | None = None) -> None:
        """Save an instrument as an Impulse Tracker ``.iti`` file: its header (envelopes, note map, NNA and
        so on), then the samples its note map names, uncompressed.

        The file numbers those samples 1, 2, ... in the song's order, and its note map follows.

        :param instrument_idx: The instrument, 1-based.
        :param target: A path, an ``os.PathLike`` or a writable binary file object.
        :param file_format: ``'iti'`` (the only type, and what ``None`` gives).
        """
        _samplefile.resolve(target, file_format, ('iti',), 'save_instrument')
        inst = self.get_instrument(instrument_idx)
        used = sorted({s for _, s in inst.keyboard if 0 < s <= len(self.samples)})
        new_index = {old: new for new, old in enumerate(used, start=1)}
        stored = copy.copy(inst)
        stored.keyboard = [(note, new_index.get(s, 0)) for note, s in inst.keyboard]
        stored._num_samples = len(used)
        headers, blobs = [], []
        ptr = _INSTRUMENT_SIZE + _SAMPLE_HEADER_SIZE * len(used)
        for idx in used:
            smp = self.samples[idx - 1]
            blob = self._encode_sample_data(smp)
            headers.append(self._encode_sample_header(smp, ptr))
            blobs.append(blob)
            ptr += len(blob)
        _module_io.write(target, self._encode_instrument(stored) + b''.join(headers) + b''.join(blobs))

    def load_instrument(self, source: FileSource) -> int:
        """Load an Impulse Tracker ``.iti`` instrument file (known by its header bytes) as a new instrument
        and return its 1-based index.

        Its samples become new samples of the song, and its note map is changed to name them.
        Instrument mode is turned on first (see :meth:`set_instrument_mode`), so a song in sample mode
        gets one instrument per sample it had before. On an error the song is left unchanged.

        :param source: A path, an ``os.PathLike`` or a readable binary file object.
        :raises ValueError: The file is not an ``.iti`` file, is cut short or damaged (a sample's data
            offset inside the headers, a truncated OPL patch), or its samples would take numbers past
            255, which a note map cannot name.
        :raises NotImplementedError: The samples read the same stored data again, past the budget
            module loading allows (see :meth:`load`).
        """
        data = _module_io.read(source)
        file_name = _wav.source_name(source)
        label = repr(file_name) if file_name else 'The .iti data'
        if data[:4] != b'IMPI':
            raise ValueError(f"{label} is not an .iti instrument file.")
        if len(data) < _INSTRUMENT_SIZE:
            raise ValueError(f"{label} is truncated: {len(data)} bytes, its header takes {_INSTRUMENT_SIZE}.")
        inst, samples = self._read_file_blocks(data, True, data[0x1E], label)
        assert inst is not None
        if samples:                          # checked before the song changes
            self._check_keyboard_sample(len(self.samples) + len(samples))
        saved = (list(self.samples), list(self.instruments), self.flags)
        try:
            # Instrument mode first: a song in sample mode gets one instrument per sample it has already,
            # none for the file's samples (#324).
            if not self.uses_instruments:
                self.set_instrument_mode(True)
            new_index = {i: self.add_sample(smp) for i, smp in enumerate(samples, start=1)}
            inst.keyboard = [(note, new_index.get(s, 0)) for note, s in inst.keyboard]
            return self.add_instrument(inst)
        except BaseException:                # (a limit of the format: the song is left as it was)
            self.samples[:], self.instruments[:], self.flags = saved
            self._on_mutation()
            raise

    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Rename an instrument (at most 25 characters)."""
        if len(name) > 25:
            raise ValueError(f"Instrument name {name!r} is longer than 25 characters.")
        self.get_instrument(instrument_idx).name = name

    def set_instrument_volume(self, instrument_idx: int, volume: int) -> None:
        """Set the instrument's global volume, 0-128, which scales every note it plays."""
        volume = self._check_range("instrument volume", volume, 0, 128)
        self.get_instrument(instrument_idx).global_volume = volume

    def set_instrument_panning(self, instrument_idx: int, panning: int | None) -> None:
        """Make the instrument's notes start at a panning of 0 (left) to 64 (right); None turns it off."""
        inst = self.get_instrument(instrument_idx)
        if panning is None:
            inst.use_panning = False
            return
        panning = self._check_range("instrument panning", panning, 0, 64)
        inst.panning, inst.use_panning = panning, True

    def set_instrument_fadeout(self, instrument_idx: int, fadeout: int) -> None:
        """Set how fast notes fade after release, 0 (never) to 1024 (fastest)."""
        fadeout = self._check_range("fadeout", fadeout, 0, 1024)
        self.get_instrument(instrument_idx).fadeout = fadeout

    def set_instrument_new_note_action(self, instrument_idx: int, action: str) -> None:
        """Choose what a playing note does when the channel starts a new one.

        :param action: ``'cut'`` (stop it, the default), ``'continue'``, ``'off'``
            (release it) or ``'fade'`` (fade it out). Anything but ``'cut'`` lets
            notes overlap, which is how IT plays chords and reverb tails on one channel.
        """
        codes = {'cut': 0, 'continue': 1, 'off': 2, 'fade': 3}
        if action not in codes:
            raise ValueError(f"Invalid new note action {action!r} (expected one of {list(codes)}).")
        self.get_instrument(instrument_idx).new_note_action = codes[action]

    def set_instrument_filter(self, instrument_idx: int, cutoff: int | None = None,
                              resonance: int | None = None) -> None:
        """Give the instrument's notes a resonant low-pass filter.

        :param cutoff: 0-127 (127 = open), or None to leave the cutoff unset.
        :param resonance: 0-127, or None to leave the resonance unset.
        """
        inst = self.get_instrument(instrument_idx)
        for what, value in (("filter cutoff", cutoff), ("filter resonance", resonance)):
            if value is not None:
                value = self._check_range(what, value, 0, 127)
        inst.filter_cutoff, inst.use_filter_cutoff = (cutoff or 0), cutoff is not None
        inst.filter_resonance, inst.use_filter_resonance = (resonance or 0), resonance is not None

    def set_instrument_random_variation(self, instrument_idx: int, volume: int = 0, panning: int = 0) -> None:
        """Randomly vary each note's volume (0-100 %) and panning (0-64) for a livelier sound."""
        volume = self._check_range("random volume", volume, 0, 100)
        panning = self._check_range("random panning", panning, 0, 64)
        inst = self.get_instrument(instrument_idx)
        inst.random_volume, inst.random_panning = volume, panning

    @staticmethod
    def _check_keyboard_sample(sample_idx: int) -> None:
        """An instrument's note map stores one byte per note: it can name samples 1-255."""
        if sample_idx > 255:
            raise ValueError(f"An instrument's note map can name samples 1-255 (got {sample_idx}).")

    @staticmethod
    def _note_arg(note: str | int) -> int:
        """Return an IT note number (0-119) from ``'C-5'``-style text or a number."""
        if not isinstance(note, str) and _is_index(note):   # a numpy int or 0-d array too, as its int
            note = operator.index(note)
            if not 0 <= note < 120:
                raise ValueError(f"Invalid IT note number {note} (expected 0-119).")
            return note
        if not isinstance(note, str):
            raise TypeError(f"A note must be a string such as 'C-5' (got {note!r}).")
        return ITSong.note_index(note)

    def set_sample_for_note(self, instrument_idx: int, note: str | int, sample_idx: int,
                            play_note: str | int | None = None) -> None:
        """Make an instrument play ``sample_idx`` (0 = nothing) for ``note``.

        ``play_note`` is the pitch actually played (default: the note itself),
        which lets one key trigger a transposed sample.
        """
        inst = self.get_instrument(instrument_idx)
        note_number = self._note_arg(note)
        if sample_idx:
            self.get_sample(sample_idx)
            self._check_keyboard_sample(sample_idx)
        played = note_number if play_note is None else self._note_arg(play_note)
        inst.keyboard[note_number] = (played, sample_idx)
        self._on_mutation()

    def set_sample_map_range(self, instrument_idx: int, sample_idx: int, note_low: str | int,
                             note_high: str | int) -> None:
        """Make an instrument play ``sample_idx`` for every note from ``note_low`` to ``note_high``."""
        low, high = self._note_arg(note_low), self._note_arg(note_high)
        if low > high:
            raise ValueError(f"Note range {note_low}..{note_high} is empty.")
        for note in range(low, high + 1):
            self.set_sample_for_note(instrument_idx, note, sample_idx)

    def set_sample_map_all(self, instrument_idx: int, sample_idx: int) -> None:
        """Make an instrument play ``sample_idx`` for every note."""
        self.set_sample_map_range(instrument_idx, sample_idx, 0, 119)

    _ENVELOPE_RANGES = {'volume': (0, 64), 'panning': (-32, 32), 'pitch': (-32, 32)}

    def _set_envelope(self, instrument_idx: int, kind: str, points, sustain, loop, enabled: bool,
                      carry: bool, filter_mode: bool = False) -> None:
        """Validate and store one instrument envelope (see :meth:`set_volume_envelope`)."""
        points = list(points)
        try:
            old: ITEnvelope | None = getattr(self.get_instrument(instrument_idx), f"{kind}_envelope")
        except (TypeError, IndexError):
            old = None  # refused below, after the points are checked
        if (old is not None and _envelope.same_points(points, old.nodes)
                and (bool(enabled), bool(carry), bool(filter_mode)) == (old.enabled, old.carry, old.filter)
                and _envelope.same_mark(sustain, old.sustain_loop, (old.sustain_start, old.sustain_end), single=True)
                and _envelope.same_mark(loop, old.loop, (old.loop_start, old.loop_end), single=True)):
            return  # the values it has: keep the envelope as it is, with the flag bits and bytes it was loaded with
        nodes = _envelope.validate_nodes(points, fmt='IT', kind=kind, values=self._ENVELOPE_RANGES[kind],
                                         min_points=1, max_points=ITEnvelope.MAX_NODES, first_tick=(0, 0),
                                         max_tick=0xFFFF, equal_ticks=True)
        n = len(nodes)
        env = ITEnvelope()
        env.nodes, env.enabled, env.carry, env.filter = nodes, enabled, carry, filter_mode
        sustain_range = None if sustain is None else _envelope.point_range(sustain, n, "sustain", single=True)
        loop_range = None if loop is None else _envelope.point_range(loop, n, "loop", single=True)
        if sustain_range:
            env.sustain_loop = True
            env.sustain_start, env.sustain_end = sustain_range
        if loop_range:
            env.loop = True
            env.loop_start, env.loop_end = loop_range
        setattr(self.get_instrument(instrument_idx), f"{kind}_envelope", env)
        self._on_mutation()

    def set_volume_envelope(self, instrument_idx: int, points: list[tuple[int, int]], *,
                            sustain: int | tuple[int, int] | None = None,
                            loop: tuple[int, int] | None = None, enabled: bool = True,
                            carry: bool = False) -> None:
        """Shape each note's volume over time.

        Given the values the envelope already has (none or more points), it is kept as loaded, with
        what the file stores beyond them, even values these checks refuse; other values are checked
        and stored clean.

        :param points: ``(tick, volume)`` pairs, volume 0-64, first tick 0, at most 25 points; each tick is
            at or after the one before.
        :param sustain: Point index (or ``(first, last)`` range) held while the note is held.
        :param loop: ``(first, last)`` point indices looped while the note plays.
        :param enabled: Whether the envelope is active.
        :param carry: Continue the envelope from the previous note instead of restarting it.
        """
        self._set_envelope(instrument_idx, 'volume', points, sustain, loop, enabled, carry)

    def set_panning_envelope(self, instrument_idx: int, points: list[tuple[int, int]], *,
                             sustain: int | tuple[int, int] | None = None,
                             loop: tuple[int, int] | None = None, enabled: bool = True,
                             carry: bool = False) -> None:
        """Move each note's panning over time; values -32 (left) to 32 (right). See :meth:`set_volume_envelope`."""
        self._set_envelope(instrument_idx, 'panning', points, sustain, loop, enabled, carry)

    def set_pitch_envelope(self, instrument_idx: int, points: list[tuple[int, int]], *,
                           sustain: int | tuple[int, int] | None = None,
                           loop: tuple[int, int] | None = None, enabled: bool = True,
                           carry: bool = False, filter: bool = False) -> None:
        """Bend each note's pitch over time (-32..32 half-semitone steps), or its filter cutoff with ``filter=True``.

        See :meth:`set_volume_envelope` for the other arguments.
        """
        self._set_envelope(instrument_idx, 'pitch', points, sustain, loop, enabled, carry, filter)

    def clear_envelope(self, instrument_idx: int, kind: str) -> None:
        """Remove an instrument envelope: ``kind`` is ``'volume'``, ``'panning'`` or ``'pitch'``."""
        _envelope.check_kind(kind, self._ENVELOPE_RANGES)
        setattr(self.get_instrument(instrument_idx), f"{kind}_envelope", ITEnvelope())
        self._on_mutation()

    # ------------------------------------------------------------------
    # saving

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False,
             compress_samples: bool | Literal['it214', 'it215', 'preserve'] = False) -> None:
        """Save the song as an IT file.

        ``validate_samples=True`` refuses (ValueError) a sample whose loop or sustain loop is on and does
        not fit inside it, before anything is written (see :meth:`validate_samples`).

        ``compress_samples`` chooses how sample data is stored:

        - ``False`` (the default): uncompressed signed PCM.
        - ``True`` or ``'it215'``: every sample with PCM data compressed as IT 2.15 (double delta, the
          smaller files).
        - ``'it214'``: every sample with PCM data compressed as IT 2.14 (single delta).
        - ``'preserve'``: each sample compressed as loaded (:attr:`ITSample.was_compressed`, IT 2.14 or
          2.15); new samples and those loaded uncompressed stay uncompressed.

        Empty samples and OPL patches are never compressed. A compressed sample whose data has not been
        read since loading, stored whole, is written as loaded when its compression is kept (``'preserve'``,
        or the same IT version), without decoding it. Writing compressed samples raises the header's
        ``compatible_with`` to 0x0215 if it is lower and a sample is written IT 2.15 compressed: readers
        take a sample's IT 2.15 flag only from a file compatible with IT 2.15. ``created_with`` is kept,
        and so are both versions for IT 2.14 samples, which readers decode by their flag alone. Players
        tell trackers apart by these versions, so raising ``compatible_with`` can change how a file plays
        (a file made with and compatible with versions below 0x0214 has its ``Zxx`` filter macros ignored;
        one compatible with 0x0200 and made with 0x0202, 0x0214 or 0x0217, or compatible with 0x0202 and
        made with 0x0214, is played as a ModPlug Tracker file, and one made with and compatible with 0x0214 and marked ``CHBI`` as a ChibiTracker file): the
        save warns when it does. Any other ``compress_samples`` raises ``ValueError``.

        The order list is written as loaded (keeping ``+++`` markers) when
        ``pattern_seq`` is unchanged, and rebuilt from ``pattern_seq``
        otherwise. OpenMPT's extension data after the samples, and the header data
        after the channel names (OpenMPT's mix-plugin settings), are saved back as
        loaded; the channels' plugin assignments follow ``remove_channel``,
        ``swap_channels`` and channel count changes (dropped and new channels get none).

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        compress = _compress_mode(compress_samples)
        self._save(fname, verbose, validate_samples, compress=compress)

    def validate_samples(self) -> None:
        """Raise ValueError naming the first sample whose loop or sustain loop is on and empty, or does not
        fit inside the sample (OPL instruments have no loops to check)."""
        for idx, smp in enumerate(self.samples, start=1):
            if self._stored_opl_patch(smp) is not None:
                continue
            frames = smp._frame_count()          # (data not decoded yet stays so)
            for what, kind, start, length in (('Loop', smp.loop_type, smp.repeat_point, smp.repeat_len),
                                              ('Sustain loop', smp.sustain_loop_type, smp.sustain_loop_start,
                                               smp.sustain_loop_len)):
                if kind == Sample.LOOP_NONE:
                    continue
                if length <= 0:
                    raise ValueError(f"Sample {idx}: {what} length must be >0 when the loop is on.")
                if start < 0 or start + length > frames:
                    raise ValueError(f"Sample {idx}: {what} {start}+{length} does not fit the sample "
                                     f"({frames} frames).")

    _LOOP_FIELDS = (('repeat_point', 'repeat_len', 'loop_type'),
                    ('sustain_loop_start', 'sustain_loop_len', 'sustain_loop_type'))

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Make every sample's loop and sustain loop ones :meth:`validate_samples` accepts, keeping how they
        play.

        Negative values become 0 and a loop running past the end is shortened to
        end there; an empty loop, or one starting past the end, is turned off
        (it would not play). Loops already off, and OPL instruments, are left as they are.
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")
        changed = False
        for smp in self.samples:
            if self._stored_opl_patch(smp) is not None:
                continue
            frames = smp._frame_count()          # (data not decoded yet stays so)
            for start_field, len_field, type_field in self._LOOP_FIELDS:
                kind = getattr(smp, type_field)
                if kind == Sample.LOOP_NONE:
                    continue
                old = (getattr(smp, start_field), getattr(smp, len_field), kind)
                start, length = max(0, old[0]), max(0, old[1])
                length = min(length, frames - start) if start < frames else 0
                if length <= 0:
                    start, length, kind = 0, 0, Sample.LOOP_NONE
                if (start, length, kind) != old:
                    setattr(smp, start_field, start)
                    setattr(smp, len_field, length)
                    setattr(smp, type_field, kind)
                    changed = True
        if changed:
            self._on_mutation()

    def get_sample_loop_type(self, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how a sample's loop plays (its sustain loop aside)."""
        smp = self.get_sample(sample_idx)
        if smp.loop_type == Sample.LOOP_NONE or smp.repeat_len <= 0 or not _samplefile.loop_starts_inside(smp):
            return 'none'
        return 'pingpong' if smp.loop_type == Sample.LOOP_PINGPONG else 'forward'

    _STORES_END_MARKERS = True

    def _build_order_list_for_save(self) -> list[int]:
        """Return the raw order list to write, ending with the 0xFF terminator."""
        self._check_saved_orders(0xFD, "IT orders name patterns 0-253 (254 and 255 are +++ and ---)")
        orders = _rebuild_order_list(self.order_list_raw, self.pattern_seq)
        if ORDER_END_MARKER not in orders:
            orders.append(ORDER_END_MARKER)
        return orders

    @staticmethod
    def _encode_text(text: str, length: int) -> bytes:
        """Encode text into a fixed-width, NUL-padded latin-1 field."""
        return _encode_name(text, length)

    @staticmethod
    def _encode_note(period: str) -> int:
        """Convert note text into an IT note byte."""
        if period == 'off':
            return 255
        if period == 'cut':
            return 254
        if period == 'fade':
            return _NOTE_FADE_BYTE
        return ITSong.note_index(period)

    @staticmethod
    def _encode_effect(effect: str) -> tuple[int, int]:
        """Convert effect text such as ``A06`` into ``(command, parameter)`` bytes."""
        text = effect.strip().upper()
        if len(text) != 3:
            raise ValueError(f"Invalid effect {effect!r} (expected a letter and two hex digits, e.g. 'A06').")
        if ord(text[0]) > _UNNAMED_EFFECT_BASE:
            command = ord(text[0]) - _UNNAMED_EFFECT_BASE  # a command past Z, kept from the file
        else:
            command = ord(text[0]) - ord('A') + 1
        if not 1 <= command <= 255:
            raise ValueError(f"Invalid effect command in {effect!r}.")
        try:
            param = int(text[1:], 16)
        except ValueError:
            raise ValueError(f"Invalid effect parameter in {effect!r}.") from None
        return command, param

    def _encode_pattern(self, pat: Pattern) -> bytes:
        """Pack one pattern using IT's mask and last-value compression."""
        if pat.n_channels > self.MAX_CHANNELS:
            raise ValueError(f"IT patterns support at most {self.MAX_CHANNELS} channels (got {pat.n_channels}).")
        out = bytearray()
        last_mask = [-1] * self.MAX_CHANNELS
        last: list[list] = [[None, None, None, None] for _ in range(self.MAX_CHANNELS)]
        volume_column = self._VOLUME_COLUMN
        for row in range(pat.n_rows):
            for channel, note in row_cells(pat, row):     # (only the stored cells while the grid is not built)
                fields: list[tuple[int, ...] | None] = [None, None, None, None]  # note, instrument, volume column, effect
                try:
                    if note.period != '':
                        fields[0] = (self._encode_note(note.period),)
                    if note.instrument_idx:
                        if not 0 < note.instrument_idx <= 255:
                            raise ValueError(f"Invalid IT instrument index {note.instrument_idx} (expected 1-255).")
                        fields[1] = (note.instrument_idx,)
                    vol_cmd = getattr(note, 'vol_cmd', '')
                    vol_val = getattr(note, 'vol_val', -1)
                    if vol_cmd != '' and vol_val >= 0:
                        fields[2] = (_encode_volume_column(vol_cmd, vol_val, volume_column),)
                    if note.effect != '':
                        fields[3] = self._encode_effect(note.effect)
                except ValueError as exc:
                    raise ValueError(f"row {row}, channel {channel}: {exc}") from None
                if all(f is None for f in fields):
                    continue
                mask = 0
                values = bytearray()
                for bit, value in enumerate(fields):
                    if value is None:
                        continue
                    if last[channel][bit] == value:
                        mask |= 0x10 << bit
                    else:
                        mask |= 0x01 << bit
                        last[channel][bit] = value
                        values.extend(value)
                if mask == last_mask[channel]:
                    out.append(channel + 1)
                else:
                    out.append((channel + 1) | 0x80)
                    out.append(mask)
                    last_mask[channel] = mask
                out.extend(values)
            out.append(0)
        if len(out) > 0xFFFF:
            raise ValueError(f"IT pattern data too large ({len(out)} bytes packed, limit 65535).")
        return bytes(out)

    @staticmethod
    def _encode_envelope(env: ITEnvelope, where: Callable[[], str] = lambda: 'Envelope') -> bytes:
        """Encode an envelope into its 82-byte IT block (ValueError naming ``where`` for a point index its
        bytes cannot hold)."""
        if len(env.nodes) > ITEnvelope.MAX_NODES:
            raise ValueError(f"IT envelopes support at most {ITEnvelope.MAX_NODES} nodes (got {len(env.nodes)}).")
        _check_fields(where, ((name.replace('_', ' '), getattr(env, name), 0, 0xFF)
                                      for name in ('loop_start', 'loop_end', 'sustain_start', 'sustain_end')))
        flags = (
            (0x01 if env.enabled else 0) | (0x02 if env.loop else 0) | (0x04 if env.sustain_loop else 0)
            | (0x08 if env.carry else 0) | (0x80 if env.filter else 0) | (env._flags_extra & 0x70)
        )
        out = bytearray(82)
        out[0:6] = bytes([flags, len(env.nodes), env.loop_start, env.loop_end, env.sustain_start, env.sustain_end])
        for i, (tick, value) in enumerate(env.nodes):
            struct.pack_into('<bH', out, 6 + 3 * i, value, tick)
        out[81] = env._reserved
        return bytes(out)

    def _encode_instrument(self, inst: ITInstrument) -> bytes:
        """Encode an instrument into its 554-byte IT 2.x block."""
        out = bytearray(_INSTRUMENT_SIZE)
        out[0:4] = b'IMPI'
        out[4:16] = _stored_text(getattr(inst, '_it_filename_raw', None), inst.filename, 12)
        def label() -> str:   # (only for an error)
            return f"Instrument {next((i for i, x in enumerate(self.instruments, start=1) if x is inst), 0)}"
        if not 0 <= inst.panning <= 64 and inst.panning != getattr(inst, '_stored_panning', None):
            _check_field(f"{label()} panning", inst.panning, 0, 64)
        dfp = (inst.panning & 0x7F) | (0 if inst.use_panning else 0x80)
        _check_fields(label, [
            *((name.replace('_', ' '), getattr(inst, name), 0, 0xFF) for name in (
                'new_note_action', 'duplicate_check_type', 'duplicate_check_action', 'pitch_pan_center',
                'global_volume', 'random_volume', 'random_panning', 'midi_channel', 'midi_program')),
            ('pitch pan separation', inst.pitch_pan_separation, -0x80, 0x7F),
            ('fadeout', inst.fadeout, 0, 0xFFFF), ('midi bank', inst.midi_bank, 0, 0xFFFF)])
        struct.pack_into(
            '<BBBHbBBBBBHB', out, 0x11,
            inst.new_note_action, inst.duplicate_check_type, inst.duplicate_check_action, inst.fadeout,
            inst.pitch_pan_separation, inst.pitch_pan_center, inst.global_volume, dfp,
            inst.random_volume, inst.random_panning, inst._tracker_version, inst._num_samples,
        )
        out[0x20:0x3A] = _stored_text(getattr(inst, '_it_name_raw', None), inst.name, 26)
        out[0x3A] = (inst.filter_cutoff & 0x7F) | (0x80 if inst.use_filter_cutoff else 0)
        out[0x3B] = (inst.filter_resonance & 0x7F) | (0x80 if inst.use_filter_resonance else 0)
        out[0x3C], out[0x3D] = inst.midi_channel, inst.midi_program
        struct.pack_into('<H', out, 0x3E, inst.midi_bank)
        if len(inst.keyboard) != 120:
            raise ValueError(f"IT keyboard maps must have 120 entries (got {len(inst.keyboard)}).")
        if any(not 0 <= sample_idx <= 255 for _, sample_idx in inst.keyboard):
            raise ValueError(f"Instrument {inst.name!r}: a note map can name samples 1-255.")
        for i, (note, sample_idx) in enumerate(inst.keyboard):
            out[0x40 + 2 * i], out[0x41 + 2 * i] = note, sample_idx
        out[0x130:0x182] = self._encode_envelope(inst.volume_envelope, lambda: f"{label()} volume envelope")
        out[0x182:0x1D4] = self._encode_envelope(inst.panning_envelope, lambda: f"{label()} panning envelope")
        out[0x1D4:0x226] = self._encode_envelope(inst.pitch_envelope, lambda: f"{label()} pitch envelope")
        out[0x226:_INSTRUMENT_SIZE] = bytes(inst._padding).ljust(4, b'\x00')[:4]
        return bytes(out)

    def _encode_sample_header(self, smp: ITSample, data_ptr: int, codec: str | None = None) -> bytes:
        """Encode a sample header: signed PCM, uncompressed or (``codec`` ``'it214'`` / ``'it215'``)
        compressed, or an OpenMPT OPL patch."""
        _check_fields(lambda: next((f"Sample {i}" for i, s in enumerate(self.samples, start=1) if s is smp), "Sample"), (
            ('loop start', smp.repeat_point, 0, 0xFFFFFFFF),
            ('loop end', smp.repeat_point + smp.repeat_len, 0, 0xFFFFFFFF),
            ('sustain loop start', smp.sustain_loop_start, 0, 0xFFFFFFFF),
            ('sustain loop end', smp.sustain_loop_start + smp.sustain_loop_len, 0, 0xFFFFFFFF),
            ('C5 speed', smp.c5speed, 0, 0xFFFFFFFF),
            ('global volume', smp.global_volume, 0, 0xFF), ('volume', smp.volume, 0, 0xFF), ('panning', smp.panning, 0, 127 if smp.panning == getattr(smp, '_stored_panning', None) else 64),
            ('vibrato speed', smp.vibrato_speed, 0, 0xFF), ('vibrato depth', smp.vibrato_depth, 0, 0xFF),
            ('vibrato rate', smp.vibrato_rate, 0, 0xFF), ('vibrato type', smp.vibrato_type, 0, 0xFF)))
        if self._stored_opl_patch(smp) is not None:
            out = bytearray(self._encode_sample_header(_without_opl(smp), 0))
            # The loop bits as for PCM samples (from loop_type and sustain_loop_type); the data bits as stored.
            loop_bits = _SMP_LOOP | _SMP_SUSTAIN | _SMP_BIDI_LOOP | _SMP_BIDI_SUSTAIN
            out[0x12] = smp._flags & ~loop_bits | out[0x12] & loop_bits | _SMP_DATA
            out[0x2E] = _CVT_OPL
            struct.pack_into('<I', out, 0x30, _OPL_PATCH_SIZE)
            struct.pack_into('<I', out, 0x48, data_ptr)
            return bytes(out)
        frames = smp._frame_count()          # (data not decoded yet stays so)
        flags = 0
        if frames:
            flags |= _SMP_DATA
            if codec is not None:
                flags |= _SMP_COMPRESSED
        if smp.is_16bit:
            flags |= _SMP_16BIT
        if smp.is_stereo:
            flags |= _SMP_STEREO  # kept on empty samples too, as loaded
        if smp.loop_type != Sample.LOOP_NONE:
            flags |= _SMP_LOOP | (_SMP_BIDI_LOOP if smp.loop_type == Sample.LOOP_PINGPONG else 0)
        else:
            flags |= smp._flags & _SMP_BIDI_LOOP  # dormant ping-pong bit, kept as loaded
        if smp.sustain_loop_type != Sample.LOOP_NONE:
            flags |= _SMP_SUSTAIN | (_SMP_BIDI_SUSTAIN if smp.sustain_loop_type == Sample.LOOP_PINGPONG else 0)
        else:
            flags |= smp._flags & _SMP_BIDI_SUSTAIN
        out = bytearray(_SAMPLE_HEADER_SIZE)
        out[0:4] = b'IMPS'
        out[4:16] = _stored_text(getattr(smp, '_it_filename_raw', None), smp.filename, 12)
        out[0x11], out[0x12], out[0x13] = smp.global_volume, flags, smp.volume
        out[0x14:0x2E] = _stored_text(getattr(smp, '_it_name_raw', None), smp.name, 26)
        out[0x2E] = _CVT_SIGNED | (_CVT_DELTA if frames and codec == 'it215' else 0)
        out[0x2F] = (smp.panning & 0x7F) | (0x80 if smp.use_panning else 0)
        struct.pack_into(
            '<7I', out, 0x30, frames,
            smp.repeat_point, smp.repeat_point + smp.repeat_len, smp.c5speed,
            smp.sustain_loop_start, smp.sustain_loop_start + smp.sustain_loop_len,
            data_ptr if frames else 0,
        )
        out[0x4C:0x50] = bytes([smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_rate, smp.vibrato_type])
        return bytes(out)

    @staticmethod
    def _stored_opl_patch(smp: ITSample) -> bytes | None:
        """The OPL patch of a sample, while it has no PCM, else None."""
        patch = getattr(smp, 'opl_patch', None)
        return patch if patch is not None and not smp._frame_count() else None

    @staticmethod
    def _encode_sample_blob(smp: ITSample, compress: str | None) -> tuple[bytes | memoryview, str | None]:
        """Encode a sample's data for the ``compress`` mode of :meth:`save` (None: uncompressed).

        :return: ``(the bytes, 'it214' / 'it215' when they are compressed, else None)``.
        """
        if compress is None or ITSong._stored_opl_patch(smp) is not None or not smp._frame_count():
            return ITSong._encode_sample_data(smp), None
        pending = smp.__dict__.get('_pending')
        if pending is not None and pending[0] is _decompress_it_sample:
            # Loaded compressed and not read since: its stored blocks are copied when they decode to it whole.
            data, data_ptr, length, is_16bit, it215, n_channels, stored = pending[1]
            loaded = 'it215' if it215 else 'it214'
            # 'preserve' follows was_compressed and the delta bit of _cvt as they are now (#318).
            preserved = (compress == 'preserve' and smp.was_compressed
                         and bool(smp._cvt & _CVT_DELTA) == it215)
            if ((compress == loaded or preserved) and length == stored and is_16bit == smp.is_16bit
                    and n_channels == (2 if smp.is_stereo else 1)):
                end = _compressed_extent(data, data_ptr, length, is_16bit, n_channels)
                if end is not None:
                    return memoryview(data)[data_ptr:end], loaded
        if compress == 'preserve':
            if not smp.was_compressed:
                return ITSong._encode_sample_data(smp), None
            compress = 'it215' if smp._cvt & _CVT_DELTA else 'it214'
        channels = ITSong._sample_channels(smp)
        it215 = compress == 'it215'
        return b''.join(_compress_it_channel(pcm, smp.is_16bit, it215) for pcm in channels), compress

    @staticmethod
    def _sample_channels(smp: ITSample) -> list[array.array]:
        """The channels of a sample's PCM (left then right for stereo), checked for saving."""
        expected = 'h' if smp.is_16bit else 'b'
        channels = [smp.waveform]
        if smp.is_stereo and (len(smp.waveform) or (smp.waveform_right is not None and len(smp.waveform_right))):
            # (an empty stereo sample stores no data; a right channel without a left one is refused)
            if smp.waveform_right is None or len(smp.waveform_right) != len(smp.waveform):
                raise ValueError("Stereo IT samples need waveform_right with the same length as waveform.")
            channels.append(smp.waveform_right)
        for pcm in channels:
            if pcm.typecode != expected:
                raise ValueError(f"IT {'16' if smp.is_16bit else '8'}-bit samples need array('{expected}') data.")
        return channels

    @staticmethod
    def _encode_sample_data(smp: ITSample) -> bytes:
        """Encode sample PCM as little-endian signed data (left then right for stereo)."""
        patch = ITSong._stored_opl_patch(smp)
        if patch is not None:
            return patch
        expected = 'h' if smp.is_16bit else 'b'
        out = bytearray()
        for pcm in ITSong._sample_channels(smp):
            if sys.byteorder == 'little':
                out += pcm.tobytes()          # already in the stored byte order
            else:
                chunk = array.array(expected, pcm)
                chunk.byteswap()
                out += chunk.tobytes()
        return bytes(out)

    def _build_file(self, compress: str | None = None) -> bytes:
        """Serialize the whole song into IT file bytes (``compress``: see :func:`_compress_mode`)."""
        orders = self._build_order_list_for_save()
        n_ins, n_smp, n_pat = len(self.instruments), len(self.samples), len(self.patterns)
        # Readers find OpenMPT's extension data after the last sample or pattern data: a song with neither
        # stores an empty pattern to mark where it is (it loads back as an unused empty pattern).
        anchor_pattern = not self.patterns and not self.samples and self._has_extension_tail()
        n_pat += anchor_pattern
        if n_pat > 0xFFFF or n_ins > 0xFFFF or n_smp > 0xFFFF:
            raise ValueError("Too many IT patterns, instruments, or samples.")

        special = self.special & ~0x0B  # message / history / MIDI bits are recomputed below
        flags = self.flags & ~0x80
        if self.message:
            special |= 0x01
        if self.edit_history or self.special & 0x02:
            special |= 0x02
        if self.midi_config is not None:
            if len(self.midi_config) != _MIDI_CONFIG_SIZE:
                raise ValueError(f"IT MIDI configuration must be {_MIDI_CONFIG_SIZE} bytes.")
            special |= 0x08
            flags |= self.flags & 0x80
        created_with = self.created_with
        if created_with < 0x214 and any(s.is_stereo for s in self.samples):
            created_with = 0x214  # older versions' stereo flag is ignored on load
        compatible_with = self.compatible_with
        if self.instruments:                 # written in the IT 2.x layout, which needs 0x200
            compatible_with = max(compatible_with, 0x200)
        blobs = [self._encode_sample_blob(smp, compress) for smp in self.samples]
        if compatible_with < 0x215 and any(codec == 'it215' for _, codec in blobs):
            # Readers take a sample's IT 2.15 flag only from a file compatible with IT 2.15 (IT 2.14 samples
            # are read by their flag alone, whatever the versions).
            changed = _version_raise_text(created_with, compatible_with, bytes(self._reserved))
            if changed:
                warnings.warn(changed, stacklevel=_user_stacklevel())
            compatible_with = 0x215

        extras = bytearray()
        if special & 0x02:
            extras += struct.pack('<H', len(self.edit_history))
            for entry in self.edit_history:
                if len(entry) != _HISTORY_ENTRY_SIZE:
                    raise ValueError(f"IT edit history entries must be {_HISTORY_ENTRY_SIZE} bytes.")
                extras += entry
        if self.midi_config is not None:
            extras += self.midi_config
        # IT has no channel count field: readers use the highest channel with notes,
        # or the number of channel names if that is larger. Empty trailing
        # channels are kept by writing a name (possibly empty) for every channel.
        channel_names = list(self.channel_names)
        # OpenMPT's channel count, when the extension data stores one, is written back following the song's
        # (see OpenMPTExtensions.for_save): then the names are written as many as the file had.
        keep_channel_count = self.n_channels > self._highest_used_channel() + 1
        named = self.n_channels
        ext = getattr(self, '_openmpt_ext', None)
        if ext is not None and ext.stored_channels() is not None:
            named = min(named, len(getattr(self, '_channel_names_raw', [])))
            keep_channel_count = keep_channel_count and named > 0
        if keep_channel_count and len(channel_names) < named:
            channel_names += [''] * (named - len(channel_names))
        for tag, names, size, force, raws in (
                (b'PNAM', self.pattern_names, _PATTERN_NAME_SIZE, False, getattr(self, '_pattern_names_raw', [])),
                (b'CNAM', channel_names, _CHANNEL_NAME_SIZE, keep_channel_count, getattr(self, '_channel_names_raw', []))):
            if any(names) or (force and names):
                chunk = b''.join(_stored_text(raws[i] if i < len(raws) else None, name, size)
                                 for i, name in enumerate(names))
                extras += tag + struct.pack('<I', len(chunk)) + chunk
        extras += self._header_extra_bytes() + bytes(self._save_padding)

        tables_pos = _HEADER_SIZE + len(orders)
        pos = tables_pos + 4 * (n_ins + n_smp + n_pat) + len(extras)
        # Keep the original compressed blocks as views until the final join copies them into the file.
        body: list[bytes | memoryview] = []

        message_bytes = b''
        message_offset = 0
        if self.message:
            message_bytes = _encode_latin1(self.message.replace('\n', '\r'), 'Message') + b'\x00'
            if len(message_bytes) > 0xFFFF:
                raise ValueError("IT song message is too long.")
            message_offset = pos
            body.append(message_bytes)
            pos += len(message_bytes)

        instrument_ptrs = []
        for inst in self.instruments:
            instrument_ptrs.append(pos)
            body.append(self._encode_instrument(inst))
            pos += _INSTRUMENT_SIZE

        sample_ptrs = []
        data_pos = pos + _SAMPLE_HEADER_SIZE * n_smp
        for smp, (blob, codec) in zip(self.samples, blobs):
            sample_ptrs.append(pos)
            body.append(self._encode_sample_header(smp, data_pos, codec))
            pos += _SAMPLE_HEADER_SIZE
            data_pos += len(blob)
        body.extend(blob for blob, _ in blobs)
        pos = data_pos

        pattern_ptrs = []
        for pat_idx, pat in enumerate(self.patterns):
            if pat.n_rows < self.MIN_ROWS or pat.n_rows > self.MAX_ROWS:
                raise ValueError(f"Invalid {self.file_extension.upper()} pattern row count {pat.n_rows} in pattern {pat_idx}.")
            try:
                packed = self._encode_pattern(pat)
            except ValueError as exc:
                raise ValueError(f"Pattern {pat_idx}, {exc}") from None
            if pat.n_rows == self.ROWS and len(packed) == pat.n_rows:
                pattern_ptrs.append(0)  # empty 64-row pattern
                continue
            pattern_ptrs.append(pos)
            block = struct.pack('<HH4x', len(packed), pat.n_rows) + packed
            body.append(block)
            pos += len(block)
        if pattern_ptrs and not any(pattern_ptrs) and not self.samples and self._has_extension_tail():
            # Readers find OpenMPT's extension data after the last sample or pattern data: with none
            # (no samples, only empty 64-row patterns), store the first pattern to mark where it is.
            packed = self._encode_pattern(self.patterns[0])
            pattern_ptrs[0] = pos
            block = struct.pack('<HH4x', len(packed), self.patterns[0].n_rows) + packed
            body.append(block)
            pos += len(block)
        if anchor_pattern:
            pattern_ptrs.append(pos)
            block = struct.pack('<HH4x', self.ROWS, self.ROWS) + bytes(self.ROWS)
            body.append(block)
            pos += len(block)

        header = bytearray(_HEADER_SIZE)
        header[0:4] = b'IMPM'
        header[4:30] = _stored_text(getattr(self, '_songname_raw', None), self.songname, 26)
        speed, tempo = self._header_speed_tempo()
        _check_fields(lambda: "Song", [
            *((name, value, 0, 0xFF) for name, value in (
                ('highlight minor', self.highlight_minor), ('highlight major', self.highlight_major),
                ('global volume', self.global_volume), ('mix volume', self.mix_volume), ('initial speed', speed),
                ('initial tempo', tempo), ('panning separation', self.panning_separation),
                ('pitch wheel depth', self.pitch_wheel_depth))),
            *((name, value, 0, 0xFFFF) for name, value in (
                ('created with', created_with), ('compatible with', compatible_with), ('flags', flags),
                ('special', special))),
            *((f"channel {ch} panning", value, 0, 0xFF) for ch, value in enumerate(self.channel_panning[:max(64, self.n_channels)], start=1)),
            *((f"channel {ch} volume", value, 0, 0xFF) for ch, value in enumerate(self.channel_volume[:max(64, self.n_channels)], start=1))])
        header[30], header[31] = self.highlight_minor, self.highlight_major
        struct.pack_into('<8H', header, 0x20, len(orders), n_ins, n_smp, n_pat,
                         created_with, compatible_with, flags, special)
        struct.pack_into('<6B', header, 0x30, self.global_volume, self.mix_volume, speed,
                         tempo, self.panning_separation, self.pitch_wheel_depth)
        struct.pack_into('<HI', header, 0x36, len(message_bytes), message_offset)
        header[0x3C:0x40] = self._reserved
        if len(self.channel_panning) != self.MAX_CHANNELS or len(self.channel_volume) != self.MAX_CHANNELS:
            raise ValueError(f"Channel panning and volume tables must have {self.MAX_CHANNELS} entries.")
        header[0x40:0x80] = bytes(self.channel_panning[:64])   # the header holds 64 channels
        header[0x80:0xC0] = bytes(self.channel_volume[:64])

        body.append(self._extension_tail(pos))   # after the last sample and pattern data, where readers look for it

        tables = struct.pack(f'<{n_ins + n_smp + n_pat}I', *instrument_ptrs, *sample_ptrs, *pattern_ptrs)
        return b''.join((header, bytes(orders), tables, extras, *body))

    _TIMING_RULES = RULES['it']

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (Impulse Tracker rules).

        The song ends at the first ``---`` (0xFF) reached in order (a ``Bxx``
        can jump past it, to the orders stored there); ``+++`` entries and
        orders without a stored pattern are skipped. In instrument mode, cells
        whose instrument maps the note to no sample are ignored, effects
        included (see :meth:`_cell_is_ignored`). Commands past ``Z`` stored by
        newer trackers act as the letter Impulse Tracker reads them as.
        """
        orders = self._build_order_list_for_save()
        last_note: list[int | None] = [0] * self.MAX_CHANNELS  # note memory starts at C-0
        parsed_effects: dict[str, tuple[str, int] | None] = {}
        instruments = self.instruments if self.uses_instruments and self._ignores_unmapped_cells() else []

        def parse(effect: str) -> tuple[str, int] | None:
            # The letter the command plays as (lowercase: none).
            parsed = self._timing_effect(_played_effect_letter(effect) + effect[1:], upper=False)
            return parsed if parsed and parsed[0] in 'ABCST' else None  # the letters that affect timing

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            # Inlines _cell_is_ignored: note memory follows every cell, the
            # no-sample check only matters for cells with a timing command.
            out = []
            stored = pat._rows_of_cells()
            if stored is not None:
                cells = stored[row]                 # only the stored cells: the grid is not built
            else:
                data = pat.data
                cells = [(channel, data[channel][row]) for channel in range(pat.n_channels)]
            for channel, cell in cells:
                period = cell.period
                if period:
                    if period in _NOTE_STOPS:
                        last_note[channel] = None
                        continue_check = False
                    else:
                        index = _NOTE_INDEX.get(period)
                        last_note[channel] = index if index is not None else self.note_index(period)
                        continue_check = True
                else:
                    continue_check = True
                effect = cell.effect
                if len(effect) != 3:
                    continue
                parsed = parsed_effects.get(effect, _UNPARSED)
                if parsed is _UNPARSED:
                    parsed = parsed_effects[effect] = parse(effect)
                if not parsed:
                    continue
                if continue_check and 1 <= cell.instrument_idx <= len(instruments):
                    inst = instruments[cell.instrument_idx - 1]
                    note = last_note[channel]
                    if note is not None and not 1 <= inst.midi_channel <= 17 and inst.keyboard[note][1] == 0:
                        continue  # Impulse Tracker skips the cell, effects included
                out.append((channel, *parsed))
            return out

        return TimingSetup(
            rules=self._timing_rules(),
            orders=[{0xFE: ORDER_SKIP, 0xFF: ORDER_END}.get(order, order) for order in orders],
            patterns=self.patterns,
            commands=commands, tick_duration=self.get_tick_duration,
            speed=self.initial_speed,
            tempo=self.initial_tempo,
        )

    def _cell_is_ignored(self, cell: ITNote, channel: int, last_note: list[int | None]) -> bool:
        """Track the channel's last note and tell whether Impulse Tracker ignores ``cell``.

        In instrument mode a cell whose instrument maps its note (or, without a
        note, the channel's last note) to no sample is skipped entirely,
        effects included, unless the instrument sends to a MIDI channel. The
        note memory starts at C-0; note off, cut and fade clear it.
        """
        if cell.period in ('off', 'cut', 'fade'):
            last_note[channel] = None
            return False
        if cell.period:
            last_note[channel] = self.note_index(cell.period)
        if not self.uses_instruments or not 1 <= cell.instrument_idx <= len(self.instruments):
            return False
        inst = self.instruments[cell.instrument_idx - 1]
        note = last_note[channel]
        return note is not None and not 1 <= inst.midi_channel <= 17 and inst.keyboard[note][1] == 0

    # ------------------------------------------------------------------
    # loading

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load an IT file.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()  # loading replaces all song data
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)

        data = self._read_module(fname)
        name = os.path.basename(self._module_label(fname, filename))

        if len(data) < _HEADER_SIZE or data[:4] != b'IMPM':
            raise NotImplementedError(f"Not an IT module (missing IMPM header): {name}.")

        self.load_warnings = []
        self.__dict__.pop('MAX_CHANNELS', None)      # (up to 127 again only if this file has more than 64)
        self._loaded_channel_settings: tuple[bytes, list[tuple[int, int]]] | None = None
        self.artist = ""  # IT files store no artist
        self._songname_raw = bytes(data[4:30])     # saved as loaded while it reads as the name
        self.songname = self._decode_text(self._songname_raw)
        self.highlight_minor = data[30]
        self.highlight_major = data[31]
        (order_count, instrument_count, sample_count, pattern_count,
         self.created_with, self.compatible_with, self.flags, self.special) = struct.unpack_from('<8H', data, 0x20)
        (self.global_volume, self.mix_volume, speed, tempo,
         self.panning_separation, self.pitch_wheel_depth) = struct.unpack_from('<6B', data, 0x30)
        self.initial_speed = speed or 6
        self.initial_tempo = tempo if tempo >= 31 else 125
        message_length, message_offset = struct.unpack_from('<HI', data, 0x36)
        self._reserved = bytes(data[0x3C:0x40])
        self.channel_panning = list(data[0x40:0x80])
        self.channel_volume = list(data[0x80:0xC0])

        offset = _HEADER_SIZE
        tables_size = order_count + 4 * (instrument_count + sample_count + pattern_count)
        if len(data) < offset + tables_size:
            raise NotImplementedError(f"Invalid IT file (truncated order/offset tables): {name}.")
        self.order_list_raw = list(data[offset:offset + order_count])
        offset += order_count
        instrument_offsets = list(struct.unpack_from(f'<{instrument_count}I', data, offset))
        offset += 4 * instrument_count
        sample_offsets = list(struct.unpack_from(f'<{sample_count}I', data, offset))
        offset += 4 * sample_count
        pattern_offsets = list(struct.unpack_from(f'<{pattern_count}I', data, offset))
        offset += 4 * pattern_count
        # (start, end) of every block read, to detect data nodmod does not understand.
        self._blocks: list[tuple[int, int]] = [(0, offset)]

        # Edit history: only trusted if it ends before the first data block (else its count is bogus).
        pointers = [p for p in instrument_offsets + sample_offsets + pattern_offsets if p]
        if self.special & 0x01 and message_offset:
            pointers.append(message_offset)
        min_ptr = min(pointers, default=len(data))
        self.edit_history = []
        if self.special & 0x02 and offset + 2 <= len(data):
            n_entries = struct.unpack_from('<H', data, offset)[0]
            history_end = offset + 2 + n_entries * _HISTORY_ENTRY_SIZE
            if history_end <= len(data) and history_end <= min_ptr:
                self.edit_history = [
                    bytes(data[offset + 2 + i * _HISTORY_ENTRY_SIZE:offset + 2 + (i + 1) * _HISTORY_ENTRY_SIZE])
                    for i in range(n_entries)
                ]
                self._blocks.append((offset, history_end))
                offset = history_end

        self.midi_config = None
        if self.flags & 0x80 or self.special & 0x08:
            if offset + _MIDI_CONFIG_SIZE <= min(len(data), min_ptr):
                self.midi_config = bytes(data[offset:offset + _MIDI_CONFIG_SIZE])
                self._blocks.append((offset, offset + _MIDI_CONFIG_SIZE))
                offset += _MIDI_CONFIG_SIZE      # pattern and channel names follow it
            else:
                self.load_warnings.append("The header announces a MIDI configuration, but the file has no room "
                                          "for one before its data; it is ignored and not saved.")

        self.pattern_names = []
        self.channel_names = []
        self._pattern_names_raw: list[bytes] = []   # the stored names, saved as loaded while they read as the names
        self._channel_names_raw: list[bytes] = []
        for tag, size, target, raws in ((b'PNAM', _PATTERN_NAME_SIZE, self.pattern_names, self._pattern_names_raw),
                                        (b'CNAM', _CHANNEL_NAME_SIZE, self.channel_names, self._channel_names_raw)):
            if data[offset:offset + 4] == tag and offset + 8 <= len(data):
                chunk_len = struct.unpack_from('<I', data, offset + 4)[0]
                chunk = data[offset + 8:offset + 8 + chunk_len]
                raws.extend(bytes(chunk[i:i + size]) for i in range(0, len(chunk) - size + 1, size))
                target.extend(self._decode_text(raw) for raw in raws)
                self._blocks.append((offset, offset + 8 + chunk_len))
                offset += 8 + chunk_len
        # The number of channel names counts towards the channel count (see below);
        # trailing empty names carry no other information.
        named_channels = len(self.channel_names)
        while self.channel_names and not self.channel_names[-1]:
            self.channel_names.pop()
        self._read_header_extra(data, offset, min_ptr)

        self.message = ""
        if self.special & 0x01 and message_length and message_offset < len(data):
            raw = data[message_offset:message_offset + message_length].split(b'\x00', 1)[0]
            self._blocks.append((message_offset, min(len(data), message_offset + message_length)))
            self.message = raw.decode('latin-1').replace('\r\n', '\n').replace('\r', '\n')

        old_instruments = self.compatible_with < 0x200
        self.instruments = [self._load_instrument(data, ptr, old_instruments) for ptr in instrument_offsets]
        first_data_block = len(self._blocks)
        padding = _Padding(len(data))
        self.samples = [self._load_sample(data, ptr, idx, name, padding)
                        for idx, ptr in enumerate(sample_offsets, start=1)]

        # Order entries may refer to patterns that are not stored. They stay in pattern_seq
        # and are skipped during traversal, as they are when playing.
        _check_pattern_repeats(_pattern_spans(lambda at, n: data[at:at + n], len(data), pattern_offsets), len(data))
        decoded = [self._load_pattern_cells(data, ptr, idx) for idx, ptr in enumerate(pattern_offsets)]
        # The channel count is not stored: use the highest channel with notes, or the
        # number of channel names if that is larger.
        used_channels = max((max(cells, default=-1) + 1 for _, cells in decoded), default=0)
        if used_channels > self.MAX_CHANNELS:
            self._allow_extended_channels()
        self._n_channels = max(1, used_channels, min(named_channels, self.MAX_CHANNELS))
        # The grid of each pattern is built when it is first used (see Pattern._from_cells).
        self.patterns = [Pattern._from_cells(n_rows, self._n_channels, ITNote, cells) for n_rows, cells in decoded]
        self._read_openmpt_extensions(data, self._blocks[first_data_block:])

        self.pattern_seq = []
        for order in self.order_list_raw:
            if order == 0xFF:
                break
            if order == 0xFE:
                continue
            self.pattern_seq.append(order)

        if verbose:
            print('done.')

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """Return the tempo set by a ``Txx`` effect (``xx`` >= 0x20), or ``None``.

        ``T0x`` / ``T1x`` are tempo slides, not tempo settings, so they return ``None``.
        """
        command, value = Song._letter_effect(note_or_effect)
        return value if command == 'T' and value is not None and value >= 0x20 else None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """Return the speed (ticks per row) set by an ``Axx`` effect, or ``None`` (``A00`` does nothing)."""
        command, value = Song._letter_effect(note_or_effect)
        return value if command == 'A' and value else None

    @staticmethod
    def transpose_note(note_str: str, semitones: int) -> str:
        """Transpose a note such as ``C-5`` by ``semitones`` within IT's range C-0 to B-9.

        Empty cells and ``off`` / ``cut`` / ``fade`` are returned unchanged.
        """
        if note_str in ('', 'off', 'cut', 'fade'):
            return note_str
        new_index = ITSong.note_index(note_str) + semitones
        if not 0 <= new_index < 120:
            raise ValueError(f"Transposing {note_str} by {semitones} semitones leaves IT's range C-0 to B-9.")
        return f"{Song.PERIOD_SEQ[new_index % 12]}{new_index // 12}"

    @staticmethod
    def note_index(note: str) -> int:
        """Return the IT note number (0-119, ``C-0`` = 0) of a note such as ``C-5``."""
        text = note.strip().upper()
        if len(text) != 3 or text[:2] not in Song.PERIOD_SEQ or not text[2].isdigit():
            raise ValueError(f"Invalid IT note {note!r} (expected C-0 to B-9, e.g. 'C-5' or 'F#3').")
        return Song.PERIOD_SEQ.index(text[:2]) + 12 * int(text[2])

    _decode_text = staticmethod(_decode_padded)     # a fixed-width IT text field

    @staticmethod
    def _decode_note(value: int) -> str:
        """Convert an IT note byte into note text."""
        if value < 120:
            return f"{Song.PERIOD_SEQ[value % 12]}{value // 12}"
        if value == 255:
            return 'off'
        if value == 254:
            return 'cut'
        if value == 253:
            return ''  # 253 means "no note" in IT files
        return 'fade'

    @staticmethod
    def _decode_envelope(raw: bytes) -> ITEnvelope:
        """Decode an 82-byte IT envelope block."""
        env = ITEnvelope()
        flags, num, env.loop_start, env.loop_end, env.sustain_start, env.sustain_end = raw[:6]
        env.enabled = bool(flags & 0x01)
        env.loop = bool(flags & 0x02)
        env.sustain_loop = bool(flags & 0x04)
        env.carry = bool(flags & 0x08)
        env.filter = bool(flags & 0x80)
        env._flags_extra = flags & 0x70
        env._reserved = raw[81]
        for i in range(min(num, ITEnvelope.MAX_NODES)):
            value, tick = struct.unpack_from('<bH', raw, 6 + 3 * i)
            env.nodes.append((tick, value))
        return env

    def _load_instrument(self, data: bytes, ptr: int, old_format: bool) -> ITInstrument:
        """Load one instrument (IT 2.x, or IT 1.x when ``old_format``)."""
        inst = ITInstrument()
        if ptr == 0 or ptr + 4 > len(data) or data[ptr:ptr + 4] != b'IMPI':
            return inst
        raw = bytes(data[ptr:ptr + _INSTRUMENT_SIZE]).ljust(_INSTRUMENT_SIZE, b'\x00')
        self._blocks.append((ptr, ptr + _INSTRUMENT_SIZE))
        inst._it_filename_raw, inst._it_name_raw = raw[4:16], raw[0x20:0x3A]   # saved as loaded
        inst.filename = self._decode_text(inst._it_filename_raw)
        inst.name = self._decode_text(inst._it_name_raw)
        keyboard = []
        for i in range(120):
            note, sample_idx = raw[0x40 + 2 * i], raw[0x41 + 2 * i]
            keyboard.append((note if note < 120 else i, sample_idx))
        inst.keyboard = keyboard

        if old_format:
            # IT 1.x layout, converted to the IT 2.x fields (volume envelope only, coarser fadeout).
            flags, vls, vle, sls, sle = raw[0x11:0x16]
            fadeout, inst.new_note_action, dnc, inst._tracker_version, inst._num_samples = struct.unpack_from(
                '<HBBHB', raw, 0x18
            )
            inst.fadeout = fadeout * 2  # IT 1.x fadeout units are twice as coarse
            inst.duplicate_check_type = dnc
            inst._old_format = True
            env = inst.volume_envelope
            env.enabled = bool(flags & 0x01)
            env.loop = bool(flags & 0x02)
            env.sustain_loop = bool(flags & 0x04)
            env.loop_start, env.loop_end, env.sustain_start, env.sustain_end = vls, vle, sls, sle
            for i in range(ITEnvelope.MAX_NODES):
                tick, value = raw[0x1F8 + 2 * i], raw[0x1F9 + 2 * i]
                if tick == 0xFF:
                    break
                env.nodes.append((tick, value))
            if max(vls, vle) >= len(env.nodes):
                env.loop = False
            if max(sls, sle) >= len(env.nodes):
                env.sustain_loop = False
            return inst

        (inst.new_note_action, inst.duplicate_check_type, inst.duplicate_check_action, inst.fadeout,
         inst.pitch_pan_separation, inst.pitch_pan_center, inst.global_volume, dfp,
         inst.random_volume, inst.random_panning, inst._tracker_version,
         inst._num_samples) = struct.unpack_from('<BBBHbBBBBBHB', raw, 0x11)
        inst.panning = dfp & 0x7F
        if inst.panning > 64:
            inst._stored_panning = inst.panning   # past 64: saved again as stored while unchanged
        inst.use_panning = not (dfp & 0x80)
        ifc, ifr, inst.midi_channel, inst.midi_program = raw[0x3A:0x3E]
        inst.filter_cutoff = ifc & 0x7F
        inst.use_filter_cutoff = bool(ifc & 0x80)
        inst.filter_resonance = ifr & 0x7F
        inst.use_filter_resonance = bool(ifr & 0x80)
        inst.midi_bank = struct.unpack_from('<H', raw, 0x3E)[0]
        inst.volume_envelope = self._decode_envelope(raw[0x130:0x182])
        inst.panning_envelope = self._decode_envelope(raw[0x182:0x1D4])
        inst.pitch_envelope = self._decode_envelope(raw[0x1D4:0x226])
        inst._padding = raw[0x226:_INSTRUMENT_SIZE]
        return inst

    def _load_sample(self, data: bytes, ptr: int, sample_idx: int, name: str,
                     padding: _Padding | None = None) -> ITSample:
        """Load one sample header and its PCM data."""
        smp = ITSample()
        if ptr == 0 or ptr + 4 > len(data) or data[ptr:ptr + 4] != b'IMPS':
            return smp
        raw = bytes(data[ptr:ptr + _SAMPLE_HEADER_SIZE]).ljust(_SAMPLE_HEADER_SIZE, b'\x00')
        self._blocks.append((ptr, ptr + _SAMPLE_HEADER_SIZE))
        smp._it_filename_raw, smp._it_name_raw = raw[4:16], raw[0x14:0x2E]   # saved as loaded
        smp.filename = self._decode_text(smp._it_filename_raw)
        smp.global_volume, flags, smp.volume = raw[0x11:0x14]
        smp.name = self._decode_text(smp._it_name_raw)
        cvt, dfp = raw[0x2E], raw[0x2F]
        (length, loop_begin, loop_end, smp.c5speed, sus_begin, sus_end,
         data_ptr) = struct.unpack_from('<7I', raw, 0x30)
        smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_rate, smp.vibrato_type = raw[0x4C:0x50]
        if length > _MAX_SAMPLE_LENGTH:
            self.load_warnings.append(
                f"Sample {sample_idx} claims {length} frames; cut to the maximum of {_MAX_SAMPLE_LENGTH}."
            )
            length = _MAX_SAMPLE_LENGTH
        smp.panning = dfp & 0x7F
        if smp.panning > 64:
            smp._stored_panning = smp.panning     # past 64: saved again as stored while unchanged
        smp.use_panning = bool(dfp & 0x80)
        smp._flags = flags
        smp._cvt = cvt

        smp.repeat_point = loop_begin
        smp.repeat_len = max(0, loop_end - loop_begin)
        if flags & _SMP_LOOP:
            smp.loop_type = Sample.LOOP_PINGPONG if flags & _SMP_BIDI_LOOP else Sample.LOOP_FORWARD
        smp.sustain_loop_start = sus_begin
        smp.sustain_loop_len = max(0, sus_end - sus_begin)
        if flags & _SMP_SUSTAIN:
            smp.sustain_loop_type = Sample.LOOP_PINGPONG if flags & _SMP_BIDI_SUSTAIN else Sample.LOOP_FORWARD

        smp.is_16bit = bool(flags & _SMP_16BIT)
        # Old IT versions left the stereo flag set on mono samples: it counts only from IT 2.14.
        smp.is_stereo = bool(flags & _SMP_STEREO) and self.created_with >= 0x214
        typecode = 'h' if smp.is_16bit else 'b'
        smp.waveform = array.array(typecode)
        if smp.is_stereo:       # (an empty stereo sample too: an empty right channel, as load_sample gives)
            smp.waveform_right = array.array(typecode)
        if not (flags & _SMP_DATA) or length == 0:
            return smp
        if cvt == _CVT_OPL:
            # An OPL (FM synth) instrument, an OpenMPT extension: kept as stored, it has no PCM.
            patch = bytes(data[data_ptr:data_ptr + _OPL_PATCH_SIZE])
            if len(patch) < _OPL_PATCH_SIZE:
                self.load_warnings.append(f"Sample {sample_idx}'s OPL patch is truncated ({len(patch)} of "
                                          f"{_OPL_PATCH_SIZE} bytes); the missing part is zeros.")
            smp.opl_patch = patch.ljust(_OPL_PATCH_SIZE, b'\x00')
            self._blocks.append((data_ptr, min(len(data), data_ptr + _OPL_PATCH_SIZE)))
            return smp

        # A stereo sample stores its left channel, then its right one (each ``stored`` frames).
        n_channels = 2 if smp.is_stereo else 1
        width = 2 if smp.is_16bit else 1
        compressed = bool(flags & _SMP_COMPRESSED)
        stored = length
        if padding is None:
            padding = _Padding(len(data))
        kept, end, silent = _sample_frames(lambda at, n: data[at:at + n], len(data), data_ptr, length, width,
                                           n_channels, compressed, padding)
        if compressed and min(end, len(data)) > data_ptr:
            # The stored bytes the blocks span count when they repeat, even where they decode to fewer frames
            # or to none (a run of empty blocks is read through too).
            padding.claim(data_ptr, end, max(n_channels * kept * width, min(end, len(data)) - data_ptr))
        if kept < length:
            self.load_warnings.append(_cut_sample_text(f"Sample {sample_idx}", length, kept))
            length = kept
            if length == 0:
                return smp
        elif silent:                           # (one warning a sample)
            self.load_warnings.append(f"Sample {sample_idx} data is truncated; the missing part is silent.")
        if compressed:
            # Decoded when the sample data is first read (see ITSample.waveform).
            smp.was_compressed = True
            self._blocks.append((data_ptr, end))
            smp._pending = (_decompress_it_sample, (data, data_ptr, length, smp.is_16bit, bool(cvt & _CVT_DELTA),
                                                    n_channels, stored), length)
            return smp
        if not smp.is_16bit and cvt == _CVT_ADPCM:
            raise NotImplementedError(f"ADPCM-compressed IT samples are not supported (sample {sample_idx} in {name}).")
        if smp.is_16bit and cvt & _CVT_PTM8TO16:
            raise NotImplementedError(f"PTM 8-to-16-bit IT samples are not supported (sample {sample_idx} in {name}).")
        self._blocks.append((data_ptr, data_ptr + (n_channels - 1) * stored * width + length * width))
        args = (data, data_ptr, stored, length, smp.is_16bit, n_channels, cvt)
        if padding.claim(data_ptr, end, n_channels * length * width):
            # Data another sample reads too: shared, each sample decoding its own waveform when first read.
            smp._pending = (_decode_uncompressed, args, length)
            return smp
        channels = _decode_uncompressed(*args)
        smp.waveform = channels[0]
        if smp.is_stereo:
            smp.waveform_right = channels[1]
        return smp

    @staticmethod
    def _decode_pcm(chunk: bytes, is_16bit: bool, cvt: int) -> array.array:
        """Decode uncompressed IT PCM data into a signed array."""
        if cvt & (_CVT_SIGNED | _CVT_BIG_ENDIAN | _CVT_DELTA) == _CVT_SIGNED:
            # Fast path: plain signed little-endian PCM (the common case).
            wave = array.array('h' if is_16bit else 'b')
            wave.frombytes(chunk)
            if is_16bit and sys.byteorder != 'little':
                wave.byteswap()
            return wave
        if is_16bit:
            wave = array.array('H')
            wave.frombytes(chunk)
            if (sys.byteorder == 'little') == bool(cvt & _CVT_BIG_ENDIAN):
                wave.byteswap()
            mask, sign = 0xFFFF, 0x8000
        else:
            wave = array.array('B', chunk)
            mask, sign = 0xFF, 0x80
        values = list(wave)
        if not cvt & _CVT_SIGNED:
            values = [v ^ sign for v in values]  # unsigned -> signed representation
        if cvt & _CVT_DELTA:
            acc = 0
            for i, v in enumerate(values):
                acc = (acc + v) & mask
                values[i] = acc
        return array.array('h' if is_16bit else 'b', ((v ^ sign) - sign for v in values))

    def _allow_extended_channels(self) -> None:
        """Let the song have up to 127 channels, as a file OpenMPT saved with more than 64 does."""
        if self.MAX_CHANNELS < self._EXTENDED_CHANNELS:
            self.MAX_CHANNELS = self._EXTENDED_CHANNELS
        self.channel_panning = self.channel_panning + [32] * (self.MAX_CHANNELS - len(self.channel_panning))
        self.channel_volume = self.channel_volume + [64] * (self.MAX_CHANNELS - len(self.channel_volume))

    def _channel_settings_for_save(self) -> bytes | None:
        """The panning and volume of channels 65 and up (OpenMPT's ``ChnS`` entry), or None if unchanged."""
        n = self.n_channels
        loaded = getattr(self, '_loaded_channel_settings', None)
        if n <= 64 and loaded is None:
            return None
        current = [(self.channel_panning[ch], self.channel_volume[ch]) for ch in range(64, n)]
        if current == (loaded[1] if loaded is not None else [(32, 64)] * len(current)):
            return None                  # (a file without the entry gets one only for settings other than the defaults)
        return bytes(b for pair in current for b in pair)

    def _read_header_extra(self, data: bytes, offset: int, min_ptr: int) -> None:
        """Keep the bytes between the header blocks and the first data block (OpenMPT's mix-plugin chunks)."""
        self._plugin_data = b''
        if offset < min_ptr <= len(data) and data[offset:min_ptr].strip(b'\x00'):
            self._plugin_data = bytes(data[offset:min_ptr])

    def _header_extra_bytes(self) -> bytes:
        """Bytes to store after the channel names: the header data kept as loaded."""
        return self._plugin_data

    def _remap_plugin_channels(self, edit: Callable[[list[int]], None]) -> None:
        """Make the channels' mix plugins (the ``CHFX`` chunk of the kept header data) follow a channel edit.

        ``edit`` changes the list of the channels' plugin numbers in place, keeping its length.
        """
        data = self._plugin_data
        pos = 0
        while pos + 9 <= len(data):       # the chunks are read while 9 bytes are left
            code = data[pos:pos + 4]
            size = struct.unpack_from('<I', data, pos + 4)[0]
            if code in (b'IMPI', b'IMPS', b'XTPM', b'STPM') or pos + 8 + size > len(data):
                return                    # not a chunk: readers stop here
            if code == b'CHFX' and size >= 4:
                values = list(struct.unpack_from(f'<{size // 4}I', data, pos + 8))
                edit(values)
                out = bytearray(data)
                struct.pack_into(f'<{size // 4}I', out, pos + 8, *values)
                data = self._plugin_data = bytes(out)
            pos += 8 + size

    def _header_speed_tempo(self) -> tuple[int, int]:
        """The speed and tempo bytes of the file header."""
        return self.initial_speed, self.initial_tempo

    def _ignores_unmapped_cells(self) -> bool:
        """True if a cell whose instrument maps its note to no sample is skipped (see :meth:`_cell_is_ignored`)."""
        return True

    _save_padding = 0   # zero bytes after the header's extra data (MPTM: so its block starts at 0x100 or later)

    @staticmethod
    def _openmpt_settings(inst: ITInstrument) -> dict[bytes, _ext.Field]:
        """What an instrument's own fields give OpenMPT's instrument properties (see ``_openmpt_ext``): the
        properties players read in their place, in the units the properties store."""
        channel, program, bank = inst.midi_channel, inst.midi_program, inst.midi_bank
        to_plugin = channel >= 0x80                             # (a plugin, in the low bits)
        flags = (inst.use_panning, *((env.enabled, env.loop, env.sustain_loop, env.carry, env.filter)
                                     for env in (inst.volume_envelope, inst.panning_envelope, inst.pitch_envelope)))
        fields = {
            _ext.code('FO..'): _ext.number(inst.fadeout << 5, inst.fadeout),
            _ext.code('GV..'): _ext.number(inst.global_volume // 2, inst.global_volume),
            _ext.code('P...'): _ext.number(min(4 * inst.panning, 256), inst.panning),
            _ext.code('MC..'): _ext.number(0 if to_plugin else channel, channel),
            _ext.code('MiP.'): _ext.number(channel & 0x7F if to_plugin else 0, channel),
            _ext.code('MP..'): _ext.number(0 if program == 0xFF else program, program),
            _ext.code('MB..'): _ext.number(0 if bank == 0xFFFF else bank, bank),
            _ext.code('NNA.'): _ext.number(inst.new_note_action),
            _ext.code('DCT.'): _ext.number(inst.duplicate_check_type),
            _ext.code('DNA.'): _ext.number(inst.duplicate_check_action),
            _ext.code('VS..'): _ext.number(inst.random_volume),
            _ext.code('PS..'): _ext.number(inst.random_panning),
            _ext.code('PPS.'): _ext.number(inst.pitch_pan_separation),
            _ext.code('PPC.'): _ext.number(inst.pitch_pan_center),
            _ext.code('IFC.'): _ext.number(inst.filter_cutoff | (0x80 if inst.use_filter_cutoff else 0)),
            _ext.code('IFR.'): _ext.number(inst.filter_resonance | (0x80 if inst.use_filter_resonance else 0)),
            _ext.code('n[..'): _ext.text(inst.name),
            _ext.code('fn[.'): _ext.text(inst.filename),
            _ext.code('NM[.'): _ext.Field(tuple(note for note, _ in inst.keyboard),
                                          lambda size: bytes(note + 1 for note, _ in inst.keyboard) if size == 120 else None),
            _ext.code('dF..'): _ext.opaque(flags),
        }
        for kind, env, offset in (('V', inst.volume_envelope, 0), ('P', inst.panning_envelope, 32),
                                  ('Pi', inst.pitch_envelope, 32)):
            key = (tuple(env.nodes), env.loop_start, env.loop_end, env.sustain_start, env.sustain_end,
                   env.enabled, env.loop, env.sustain_loop, env.carry, env.filter)
            fields.update(_ext.envelope_fields(kind, env.nodes, offset, (env.loop_start, env.loop_end),
                                               (env.sustain_start, env.sustain_end), key))
        return fields

    def _has_extension_tail(self) -> bool:
        """True if :meth:`_extension_tail` writes something."""
        return getattr(self, '_openmpt_ext', None) is not None

    def _extension_tail(self, position: int) -> bytes:
        """OpenMPT's extension data to store after the sample and pattern data, which ends at ``position``."""
        ext = getattr(self, '_openmpt_ext', None)
        settings = self._channel_settings_for_save()
        if settings and (ext is None or ext.stpm is None):
            # Only the extension data's song properties (STPM) hold channels 65 and up; adding them to a
            # file that has none would change how players treat the whole file.
            dropped = [str(ch + 1) for ch in range(64, self.n_channels)
                       if (self.channel_panning[ch], self.channel_volume[ch]) != (32, 64)]
            warnings.warn(f"Channel{'s' if len(dropped) > 1 else ''} {', '.join(dropped)} panning and volume "
                          "are not saved: an IT file without OpenMPT's song properties (STPM) stores those of "
                          "channels 1-64 only.", stacklevel=_user_stacklevel())
        if ext is None:
            warning = instrument_block(self.instruments, None, self._openmpt_settings, can_add=False)[1]
            if warning:                      # (instruments copied from a song that has the properties)
                warnings.warn(warning, stacklevel=_user_stacklevel())
            return b''
        tail, warning = ext.for_save(self.instruments, self.n_channels, self._openmpt_settings, settings)
        if warning:
            warnings.warn(warning, stacklevel=_user_stacklevel())
        return tail

    def _read_openmpt_extensions(self, data: bytes, data_blocks: list[tuple[int, int]]) -> None:
        """Keep OpenMPT's extension data (``XTPM`` / ``STPM``), which follows the sample and pattern data.

        It starts at the end of the last sample header, sample data or pattern
        (see ``_openmpt_ext``); nodmod writes it back after the saved
        file's data. Other bytes there are reported in ``load_warnings``.
        """
        self._openmpt_ext = None
        if not data_blocks:
            return
        start = max(end for _, end in data_blocks)
        end = min((begin for begin, _ in self._blocks if begin >= start), default=len(data))
        tail = bytes(data[start:end])
        if tail[:4] in (b'XTPM', b'STPM'):
            ext = OpenMPTExtensions(tail, len(self.instruments), self._n_channels)
            if ext.found:
                self._openmpt_ext = ext
                if ext.properties is not None:
                    ext.properties.attach(self.instruments, self._openmpt_settings)
                stored = ext.stored_channels()
                settings = ext.channel_settings()
                if (stored or 0) > 64 or settings:
                    self._allow_extended_channels()
                if settings:
                    # Channels 65 and up: (panning, volume) pairs; a panning of 0xFF leaves the defaults.
                    stored = max(stored or 0, 64 + len(settings) // 2)
                    for i in range(min(len(settings) // 2, self.MAX_CHANNELS - 64)):
                        if settings[2 * i] != 0xFF:
                            self.channel_panning[64 + i], self.channel_volume[64 + i] = settings[2 * i], settings[2 * i + 1]
                if stored is not None and stored > self._n_channels:
                    # The song's channel count, empty channels at the end included.
                    self._n_channels = ext.n_channels = min(stored, self.MAX_CHANNELS)
                    for pat in self.patterns:
                        if pat._stored_cells() is not None:
                            pat.n_channels = self._n_channels
                        else:
                            self._resize_pattern_channels(pat, self._n_channels)
                if settings:
                    self._loaded_channel_settings = (
                        settings, [(self.channel_panning[ch], self.channel_volume[ch]) for ch in range(64, self._n_channels)])
                return
        if tail.strip(b'\x00'):
            self.load_warnings.append(f"{len(tail)} bytes after the sample and pattern data are not kept.")

    def _load_pattern_cells(self, data: bytes, ptr: int, pat_idx: int) -> tuple[int, dict[int, dict[int, ITNote]]]:
        """Decode one packed pattern into ``(n_rows, {channel: {row: note}})``."""
        if ptr == 0:
            return self.ROWS, {}
        if ptr + 8 > len(data):
            self.load_warnings.append(f"Pattern {pat_idx} offset is outside the file; loaded as empty.")
            return self.ROWS, {}
        packed_len, n_rows = struct.unpack_from('<HH', data, ptr)
        if n_rows < self.MIN_ROWS or n_rows > self.MAX_ROWS:
            self.load_warnings.append(f"Pattern {pat_idx} has an invalid row count {n_rows}; loaded as empty.")
            return self.ROWS, {}
        packed = data[ptr + 8:ptr + 8 + packed_len]
        self._blocks.append((ptr, ptr + 8 + packed_len))
        cells: dict[int, dict[int, ITNote]] = {}
        # "Last value" memory starts empty: reusing it before a value was stored yields nothing.
        slots = max(self._CHANNEL_OF_BYTE) + 1
        last_mask = [0] * slots
        last_note: list[int | None] = [None] * slots
        last_inst: list[int | None] = [None] * slots
        last_vol: list[int | None] = [None] * slots
        last_cmd: list[tuple[int, int] | None] = [None] * slots
        channel_of = self._CHANNEL_OF_BYTE
        volume_column = self._VOLUME_COLUMN
        letters = self._EFFECT_LETTERS
        pos = 0
        row = 0
        end = len(packed)
        while row < n_rows and pos < end:
            channel_var = packed[pos]
            pos += 1
            if channel_var == 0:
                row += 1
                continue
            channel = channel_of[channel_var]
            if channel_var & 0x80:
                if pos >= end:
                    break
                last_mask[channel] = packed[pos]
                pos += 1
            mask = last_mask[channel]
            note_val = inst_val = vol_val = cmd = None
            if mask & 0x01:
                if pos >= end:
                    break
                note_val = last_note[channel] = packed[pos]
                pos += 1
            if mask & 0x02:
                if pos >= end:
                    break
                inst_val = last_inst[channel] = packed[pos]
                pos += 1
            if mask & 0x04:
                if pos >= end:
                    break
                vol_val = last_vol[channel] = packed[pos]
                pos += 1
            if mask & 0x08:
                if pos + 2 > end:
                    break
                cmd = last_cmd[channel] = (packed[pos], packed[pos + 1])
                pos += 2
            if mask & 0x10:
                note_val = last_note[channel]
            if mask & 0x20:
                inst_val = last_inst[channel]
            if mask & 0x40:
                vol_val = last_vol[channel]
            if mask & 0x80:
                cmd = last_cmd[channel]

            note = ITNote()
            if note_val is not None:
                note.period = self._decode_note(note_val)
            if inst_val is not None:
                note.instrument_idx = inst_val
            if vol_val is not None:
                note.vol_cmd, note.vol_val = _decode_volume_column(vol_val, volume_column)
            if cmd is not None and cmd[0] != 0:
                letter = letters[cmd[0] - 1] if cmd[0] <= len(letters) else chr(_UNNAMED_EFFECT_BASE + cmd[0])
                note.effect = f"{letter}{cmd[1]:02X}"
            if not note.is_empty():
                cells.setdefault(channel, {})[row] = note
        return n_rows, cells
