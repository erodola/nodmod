"""Impulse Tracker (IT) modules: loading, editing, saving and playback timing."""

from __future__ import annotations

import array
import copy
import os
import operator
import struct
import sys
import warnings
from typing import Any, Callable, Iterable, Literal, TypeVar, overload

from . import _envelope, _it_envelope, _it_layout as it, _it_load, _it_save, _module_io, _samplefile, _wav
from .types import ITEnvelope, ITInstrument, ITNote, ITSample, Pattern, Sample, normalize_loop_type
from .types import BinaryReader, FileSource, FileTarget
from .effects import _UNNAMED_EFFECT_BASE, _played_effect_letter
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .song import (_check_cell_index, ORDER_END_MARKER, Song, _Padding, _decode_padded,
                   _encode_name, _rebuild_order_list, _user_stacklevel)
from . import _openmpt_ext as _ext
from ._openmpt_ext import OpenMPTExtensions, instrument_block
from ._song_util import _index, _is_index, _one_based_text
from .instrument_memory import InstrumentMemoryMixin
from ._instrument_bank import _InstrumentListMixin
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup
from ._it_codec import (
    _WORD32 as _WORD32, _BIT_MASKS as _BIT_MASKS, _compressed_channel_end as _compressed_channel_end,
    _compressed_channel_scan as _compressed_channel_scan, _decompress_it_channel as _decompress_it_channel,
    _compress_it_channel as _compress_it_channel, _compressed_extent as _compressed_extent,
)

__all__ = ['ITSong']

# The probe and pickles made before the loader split refer to these names.
_MAX_SAMPLE_LENGTH = it.MAX_SAMPLE_LENGTH
_pattern_spans = _it_load._pattern_spans
_sample_frames = _it_load._sample_frames
_decode_uncompressed = _it_load._decode_uncompressed
_decompress_it_sample = _it_load._decompress_it_sample

_NOTE_FADE_BYTE = 0xF6  # any value 120-252 means note fade; saving writes this one
_UNPARSED: Any = object()  # cache-miss marker (it stands in for a cached value)
_NOTE_STOPS = frozenset({'off', 'cut', 'fade'})
# Note text -> IT note number (C-0 = 0), as ITSong.note_index gives it for well-formed notes.
_NOTE_INDEX = {f"{name}{octave}": index * 1 + 12 * octave
               for index, name in enumerate(('C-', 'C#', 'D-', 'D#', 'E-', 'F-', 'F#', 'G-', 'G#', 'A-', 'A#', 'B-'))
               for octave in range(10)}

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
    MIN_ROWS = it.MIN_ROWS
    MAX_ROWS = it.MAX_ROWS
    MAX_CHANNELS = 64

    # What the file layout stores (MPTMSong extends them).
    _VOLUME_COLUMN: it.VolumeColumn = it.VOLUME_COLUMN
    # Pattern channel byte -> channel: 7 bits, for files OpenMPT saved with more than 64 channels (Impulse
    # Tracker writes channels 1-64 only).
    _CHANNEL_OF_BYTE = tuple((value & 0x7F) - 1 if value & 0x7F else 0 for value in range(256))
    _EXTENDED_CHANNELS = 127   # the most channels of a file OpenMPT saved with more than 64
    GLOBAL_EFFECTS = frozenset({'A', 'B', 'C', 'T', 'SB', 'SE', 'S6', 'V', 'W'})  # see Song.GLOBAL_EFFECTS
    # Populated on load, kept for unchanged names and for extension data.
    _blocks: list[tuple[int, int]]
    _songname_raw: bytes
    _channel_names_raw: list[bytes]
    _pattern_names_raw: list[bytes]
    _loaded_channel_settings: tuple[bytes, list[tuple[int, int]]] | None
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
    ) -> None:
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
            it._encode_volume_column(vol_cmd, vol_val, self._VOLUME_COLUMN)  # raises ValueError if not stored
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
    ) -> None:
        """Write a note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, vol_cmd, vol_val)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace') -> None:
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

    def scale_volume(self, factor: float, *, sample: int | None = None, instrument: int | None = None,
                     channel: int | None = None) -> list[str]:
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

    @overload
    def get_sample_pcm(self, sample_idx: int, *, normalized: Literal[False] = False,
                       right: bool = False) -> array.array[int]: ...

    @overload
    def get_sample_pcm(self, sample_idx: int, *, normalized: Literal[True],
                       right: bool = False) -> list[float]: ...

    @overload
    def get_sample_pcm(self, sample_idx: int, *, normalized: bool,
                       right: bool = False) -> array.array[int] | list[float]: ...

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False,
                       right: bool = False) -> array.array[int] | list[float]:
        """Return a sample's data (8- or 16-bit); ``right=True``: a stereo sample's right channel.

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized, right)

    def set_sample_pcm(self, sample_idx: int, pcm: array.array[int] | bytes | bytearray | Iterable[float],
                       *, sample_width: int | None = None) -> None:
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
        smp._compressed_source = None
        smp.opl_patch = None                 # PCM now: no longer an FM instrument

    def replace_sample(self, sample_idx: int,
                       source: str | os.PathLike[str] | os.PathLike[bytes] | BinaryReader | ITSample, *,
                       keep_loop: bool = True, keep_tuning: bool = False) -> None:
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
            target._compressed_source = None
            target.waveform = array.array('b')
            target.waveform_right, target.is_stereo, target.is_16bit = None, False, source.is_16bit
            # The data flags its header stores are the OPL sample's own, none of the old data's (#318).
            target.was_compressed = False
            data_flags = it.SMP_16BIT | it.SMP_STEREO | it.SMP_COMPRESSED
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
        target._compressed_source = None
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
        first = it.INSTRUMENT_SIZE if instrument else 0
        headers = [first + it.SAMPLE_HEADER_SIZE * i for i in range(n_samples)]
        data_start = first + it.SAMPLE_HEADER_SIZE * n_samples     # the sample data follows the headers
        for number, at in enumerate(headers, start=1):
            if data[at:at + 4] != b'IMPS' or at + it.SAMPLE_HEADER_SIZE > len(data):
                raise ValueError(f"{label} is truncated or damaged: sample header {number} is missing.")
            ptr = struct.unpack_from('<I', data, at + 0x48)[0]
            length = struct.unpack_from('<I', data, at + 0x30)[0]
            if data[at + 0x12] & it.SMP_DATA and length and ptr < data_start:
                raise ValueError(f"{label} is damaged: sample {number}'s data offset ({ptr}) is inside the "
                                 f"headers (its data starts at {data_start} or later).")
            struct.pack_into('<I', buf, shift + at + 0x48, min(0xFFFFFFFF, ptr + shift))
        blob = bytes(buf)
        saved = (self.__dict__.get('_blocks'), self.load_warnings, self.created_with)
        self.__dict__['_blocks'], self.load_warnings = [], []
        self.created_with = max(self.created_with, 0x214)     # (the stereo flag counts from IT 2.14)
        try:
            inst = _it_load.load_instrument(self, blob, shift, False) if instrument else None
            # One padding for the file, as for a module: data offsets that repeat or overlap are charged (#323).
            padding = _Padding(len(blob))
            samples = [_it_load.load_sample(self, blob, shift + at, i + 1, label, padding) for i, at in enumerate(headers)]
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
        if len(data) < it.SAMPLE_HEADER_SIZE:
            raise ValueError(f"The .its file is truncated: {len(data)} bytes, its header takes {it.SAMPLE_HEADER_SIZE}.")
        _, (sample,) = self._read_file_blocks(data, False, 1, 'The .its file')
        if name is not None:
            sample.name = name
        return self.add_sample(sample)

    def _save_its(self, sample_idx: int, target: FileTarget) -> None:
        """Write a sample as an ``.its`` file: its 80-byte header, then its data, uncompressed."""
        smp = self.get_sample(sample_idx)
        if not smp.has_data:
            raise ValueError(f"Sample {sample_idx} has no waveform data.")
        _module_io.write(target, self._encode_sample_header(smp, it.SAMPLE_HEADER_SIZE) + self._encode_sample_data(smp))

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
        ptr = it.INSTRUMENT_SIZE + it.SAMPLE_HEADER_SIZE * len(used)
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
        if len(data) < it.INSTRUMENT_SIZE:
            raise ValueError(f"{label} is truncated: {len(data)} bytes, its header takes {it.INSTRUMENT_SIZE}.")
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
        _it_envelope.set_envelope(self, instrument_idx, 'volume', points, sustain, loop, enabled, carry)

    def set_panning_envelope(self, instrument_idx: int, points: list[tuple[int, int]], *,
                             sustain: int | tuple[int, int] | None = None,
                             loop: tuple[int, int] | None = None, enabled: bool = True,
                             carry: bool = False) -> None:
        """Move each note's panning over time; values -32 (left) to 32 (right). See :meth:`set_volume_envelope`."""
        _it_envelope.set_envelope(self, instrument_idx, 'panning', points, sustain, loop, enabled, carry)

    def set_pitch_envelope(self, instrument_idx: int, points: list[tuple[int, int]], *,
                           sustain: int | tuple[int, int] | None = None,
                           loop: tuple[int, int] | None = None, enabled: bool = True,
                           carry: bool = False, filter: bool = False) -> None:
        """Bend each note's pitch over time (-32..32 half-semitone steps), or its filter cutoff with ``filter=True``.

        See :meth:`set_volume_envelope` for the other arguments.
        """
        _it_envelope.set_envelope(self, instrument_idx, 'pitch', points, sustain, loop, enabled, carry, filter)

    def clear_envelope(self, instrument_idx: int, kind: str) -> None:
        """Remove an instrument envelope: ``kind`` is ``'volume'``, ``'panning'`` or ``'pitch'``."""
        _envelope.check_kind(kind, _it_envelope.RANGES)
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
        compress = _it_save._compress_mode(compress_samples)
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

    _version_raise_text = staticmethod(_version_raise_text)
    _stored_opl_patch = staticmethod(_it_save._stored_opl_patch)
    _encode_sample_blob = staticmethod(_it_save._encode_sample_blob)
    _encode_sample_data = staticmethod(_it_save._encode_sample_data)

    def _encode_sample_header(self, smp: ITSample, data_ptr: int, codec: str | None = None) -> bytes:
        return _it_save.encode_sample_header(self, smp, data_ptr, codec)

    def _encode_instrument(self, inst: ITInstrument) -> bytes:
        return _it_save.encode_instrument(self, inst)

    def _channel_names_for_save(self) -> tuple[list[str], bool]:
        # IT has no channel count field: readers use the highest channel with notes,
        # or the number of channel names if that is larger. Empty trailing
        # channels are kept by writing a name (possibly empty) for every channel.
        channel_names = list(self.channel_names)
        # An explicit extended channel count lets us keep the original number of channel names.
        keep_channel_count = self.n_channels > self._highest_used_channel() + 1
        named = self.n_channels
        ext = getattr(self, '_openmpt_ext', None)
        if ext is not None and ext.stored_channels() is not None:
            named = min(named, len(getattr(self, '_channel_names_raw', [])))
            keep_channel_count = keep_channel_count and named > 0
        if keep_channel_count and len(channel_names) < named:
            channel_names += [''] * (named - len(channel_names))
        return channel_names, keep_channel_count

    def _build_file(self, compress: str | None = None) -> bytes:
        return _it_save.build_file(self, compress)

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

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = "") -> None:
        """Load an IT file.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()  # loading replaces all song data
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)

        data = self._read_module(fname)
        name = os.path.basename(self._module_label(fname, filename))

        first_data_block = _it_load.read(self, data, name)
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
    def get_bpm(note_or_effect: object) -> int | None:
        """Return the tempo set by a ``Txx`` effect (``xx`` >= 0x20), or ``None``.

        ``T0x`` / ``T1x`` are tempo slides, not tempo settings, so they return ``None``.
        """
        command, value = Song._letter_effect(note_or_effect)
        return value if command == 'T' and value is not None and value >= 0x20 else None

    @staticmethod
    def get_ticks_per_row(note_or_effect: object) -> int | None:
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
