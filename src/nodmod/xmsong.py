"""Support for loading, editing, and saving FastTracker 2 XM modules."""

import array
import contextlib
import copy
import itertools
import math
import operator
import sys
import warnings
from typing import TYPE_CHECKING, Any, TypeVar, cast

from .effects import _UNNAMED_EFFECT_BASE, _unnamed_effect_command
from ._effect_helpers import _effect_helper, _renamed_keywords
from .song import Song, _Padding, _cut_sample_text, _encode_name, _frames_to_load, _user_stacklevel
from ._song_util import _one_based_text
from ._openmpt_ext import OpenMPTExtensions
from .types import XMSample, Sample, Instrument, EnvelopePoint, Note, Pattern, XMNote, normalize_loop_type
from .types import FileSource, FileTarget   # quoted below, so the docs show their names
from .instrument_memory import InstrumentMemoryMixin
from ._instrument_bank import _InstrumentBankMixin
from . import _module_io, _samplefile, _wav
from . import scaling as _scaling
from .playback import RULES, TimingSetup, cell_columns

__all__ = ['XMSong']




# Number of fields a packed XM cell's flag byte announces (bits 0-4).
_FIELD_COUNT = [bin(flags).count('1') for flags in range(32)]

# Effect letters the playback simulation acts on (speed/tempo, jumps, breaks, E6x / EEx).
_TIMING_LETTERS = frozenset('BDEF')

_XMSongT = TypeVar('_XMSongT', bound='XMSong')   # copy() returns the song's own class

# Keywords renamed in 1.3.0 to the names the other instrument formats use; the old ones still work, with a
# DeprecationWarning.
_inst_idx_keyword = _renamed_keywords(inst_idx='instrument_idx')
_inst_indices_keyword = _renamed_keywords(inst_indices='instrument_indices')
_copy_sample_keywords = _renamed_keywords(src_inst_idx='src_instrument_idx', dst_inst_idx='instrument_idx')


class XMSong(_InstrumentBankMixin, InstrumentMemoryMixin, Song):
    """
    XM (FastTracker 2 Extended Module) song format.
    
    Unlike MOD files where notes reference samples directly, XM files use instruments.
    Each instrument can contain 0, 1, or many samples. Notes in XM files reference
    instruments by index, and the instrument determines which sample(s) to play.

    Instrument arguments are called ``instrument_idx`` (``src_instrument_idx`` and ``instrument_indices`` in
    the copy calls), as in the other instrument formats. Before 1.3.0 they were called ``inst_idx``
    (``src_inst_idx``, ``dst_inst_idx`` and ``inst_indices``): the old keywords still work, with a
    ``DeprecationWarning``.
    """

    # Channels: FastTracker 2 plays up to 32; newer trackers write and play XM files with up to 127.
    MAX_CHANNELS = 127
    _NOTE_CLASS = XMNote                   # (_InstrumentBankMixin)
    _INSTRUMENT_CLASS = Instrument
    FT2_CHANNELS = 32
    _MAX_ORDERS = 256
    _MAX_PATTERNS = 256     # orders are bytes
    _VOLUMES = _scaling._XMVolumes

    if TYPE_CHECKING:
        default_tempo: int   # for type checkers only: XM's tempo is a whole BPM

    # What a cell can hold (see Song._canonical_note / _canonical_effect).
    _NOTE_OCTAVES = (1, 8)
    _NOTE_SPECIALS = ('off',)
    _EFFECT_LETTERS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'  # effect types 0-35
    _EFFECT_EXAMPLE = 'F06'
    _UNNAMED_EFFECTS = True
    _CELL_INSTRUMENT_MAX = 128

    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'E6', 'EE', 'G', 'H'})  # see Song.GLOBAL_EFFECTS
    
    @property
    def file_extension(self) -> str:
        """File extension used when saving XM songs."""
        return 'xm'
    
    @property
    def uses_linear_frequency(self) -> bool:
        """True if using linear frequency table, False for Amiga frequency table."""
        return (self.flags & 0x01) == 1

    @property
    def n_channels(self) -> int:
        """Number of channels exposed by the song."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        """Resize all patterns to the requested XM channel count."""
        if n < 1 or n > self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n} (expected 1-{self.MAX_CHANNELS}).")
        self._n_channels = n
        for pat in self.patterns:
            if pat.n_channels < n:
                for _ in range(n - pat.n_channels):
                    pat.data.append([XMNote() for _ in range(pat.n_rows)])
            elif pat.n_channels > n:
                pat.data = pat.data[:n]
            pat.n_channels = n
        self._muted_channels = frozenset(c for c in self._muted_channels if c < n)
        self._on_mutation()
    
    def _note_str_to_idx(self, note: str | int) -> int:
        """Convert a note string or index into a normalized numeric note index."""
        return Song.note_to_index(note)

    def __init__(self) -> None:
        """Create an empty XM song with one default pattern and XM header defaults."""
        super().__init__()
        
        # XM-specific: instruments list (notes reference instruments, not samples directly)
        # Each Instrument can contain multiple Sample objects
        self.instruments: list[Instrument] = []
        self.n_instruments = 0  # Number from header (includes empty instruments)
        # Problems found while loading a damaged file (parts that are missing or cut short).
        self.load_warnings: list[str] = []
        
        # XM header fields (needed for file re-saving)
        self.tracker_name = ""     # Name of tracker that created the file
        # Padding byte after the song and tracker names: FT2 pads with spaces, some
        # trackers with zeros. Players identify trackers by this field (and switch
        # playback quirks for e.g. Skale Tracker), so loaded files keep theirs.
        self._name_padding = {'songname': 0x20, 'tracker_name': 0x20}
        self._name_fields: dict[str, bytes] = {}   # the header's name fields as loaded (see _name_field)
        self.song_restart = 0      # Pattern position to restart from when song loops
        self.flags = 0             # bit 0: 0 = Amiga frequency table, 1 = Linear frequency table
        self.default_speed = 6     # Default ticks per row
        self.default_tempo = 125   # Default BPM
        self.n_channels = 8        # Number of channels (1-MAX_CHANNELS)
        self.add_pattern()

    def _all_samples(self) -> list:
        return [smp for inst in self.instruments for smp in inst.samples]

    def _view_restart_position(self) -> int | None:
        return self._played_restart()

    def _played_restart(self) -> int:
        """The order playback restarts at: ``song_restart``, or 0 when that is past the order list."""
        return self.song_restart if 0 <= self.song_restart < len(self.pattern_seq) else 0

    def _tracker_text(self) -> str:
        return self.tracker_name.rstrip(' \x00')

    def set_default_speed(self, speed: int) -> None:
        """Set the XM default speed in ticks per row.

        This is the value used at song start until a later ``Fxx`` effect changes it.

        :param speed: Default ticks-per-row value in ``1..31``.
        """
        if speed < 1 or speed > 31:
            raise ValueError(f"Invalid default speed {speed} (expected 1-31).")
        self.default_speed = speed

    @property
    def initial_tempo(self) -> int:
        """The starting tempo (``default_tempo``; the name S3M and IT use)."""
        return self.default_tempo

    @initial_tempo.setter
    def initial_tempo(self, value: int) -> None:
        self.default_tempo = value

    def set_default_tempo(self, bpm: int) -> None:
        """Set the XM default tempo in BPM.

        This is the starting BPM used until a later ``Fxx`` effect changes it.

        :param bpm: Default BPM value in ``32..255``.
        """
        if bpm < 32 or bpm > 255:
            raise ValueError(f"Invalid default tempo {bpm} (expected 32-255).")
        self.default_tempo = bpm

    @property
    def restart_position(self) -> int:
        """Order position the song restarts from when it loops (0 when the stored one is past the order list)."""
        return self._played_restart()

    @restart_position.setter
    def restart_position(self, value: int | None) -> None:
        self.set_restart_position(value)

    def get_restart_position(self, raw: bool = False) -> int:
        """Return the order position the song restarts from when it loops.

        A stored position past the end of the order list (after orders were
        removed, or as a file stores it) restarts at 0, which this returns;
        ``raw=True`` returns the stored ``song_restart`` instead, as
        ``MODSong.get_restart_position(raw=True)`` returns the stored byte.
        """
        return self.song_restart if raw else self._played_restart()

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the XM restart position used when the order list loops.

        :param position: 0-based sequence position used as the restart point;
            ``None`` restarts at order 0 (an XM always stores a position).
        :param raw: Accepted for the same call as ``MODSong.set_restart_position``;
            XM stores the position itself.
        :raises TypeError: The position is not an int (or None).
        :raises IndexError: The position is outside the order list.
        """
        if position is None:
            position = 0
        if not isinstance(position, int) or isinstance(position, bool):
            raise TypeError(f"Invalid restart position type {type(position).__name__} (expected int or None).")
        if position < 0 or position >= len(self.pattern_seq):
            raise IndexError(
                f"Invalid song restart position {position} ({self._orders_text()})."
            )
        self.song_restart = position

    def set_song_restart(self, song_restart_position: int | None) -> None:
        """Set the XM restart position used when the order list loops (as :meth:`set_restart_position`).

        :param song_restart_position: 0-based sequence position used as the restart point.
        """
        self.set_restart_position(song_restart_position)

    def set_linear_frequency(self, on: bool) -> None:
        """Enable or disable XM linear-frequency mode.

        XM supports two pitch models: Amiga periods and FastTracker 2 linear
        frequencies. This flag only affects XM playback and serialization.

        :param on: True for linear-frequency mode, False for Amiga mode.
        """
        if on:
            self.flags |= 0x01
        else:
            self.flags &= ~0x01

    def set_n_channels(self, n: int) -> None:
        """Convenience wrapper around the XM channel-count property.

        Resizing the channel count also resizes every pattern in the song.

        :param n: New XM channel count, 1-127 (FastTracker 2 plays up to 32; see ``MAX_CHANNELS``).
        """
        self.n_channels = n
        
    _DIFF_SKIP = Song._DIFF_SKIP | {'n_instruments'}

    def copy(self: _XMSongT) -> _XMSongT:
        """Return a deep copy of the song, of the song's own class (a subclass's copy is of that subclass)."""
        return copy.deepcopy(self)

    '''
    -------------------------------------
    IMPORT AND EXPORT
    -------------------------------------
    '''

    def save_ascii(self, fname: str, verbose: bool = False):
        """
        Writes the song as readable text with ASCII encoding.
        
        Format per note: | period instrument volume effect |
        Example: | C-5 01 v64 A00 | --- -- -- --- |
        
        :param fname: Complete file path.
        :param verbose: True to print progress messages (default: quiet).
        :return: None.
        """
        if verbose:
            print(f'Saving to {fname}... ', end='', flush=True)

        with open(fname, 'w', encoding='ascii') as file:
            file.write(self.to_ascii(sequence_only=True, include_headers=True))

        if verbose:
            print('done.')

    def save(self, fname: 'FileTarget', verbose: bool = False, *, validate_samples: bool = False):
        """
        Saves the song as a standard XM file.

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        # The order table holds 256 bytes (#291).
        self._check_order_count(len(self.pattern_seq))
        self._check_saved_orders(255)

        data = bytearray()

        def str_to_bytes_padded(s: str, max_len: int, pad: int = 0x00) -> bytes:
            """Convert string to bytes, truncating or padding as needed."""
            return _encode_name(s, max_len, pad)

        def volume_to_byte(vol_cmd: str, vol_val: int) -> int:
            """Convert volume command and value to XM volume byte."""
            if vol_cmd == '':
                return 0
            if vol_cmd == 'v':
                # XM set-volume bytes are a contiguous 0x10-0x50 range for values 0-64.
                return 0x10 + max(0, min(vol_val, 64))
            elif vol_cmd == 'd':  # volume slide down
                return 0x60 + vol_val
            elif vol_cmd == 'c':  # volume slide up
                return 0x70 + vol_val
            elif vol_cmd == 'b':  # fine volume slide down
                return 0x80 + vol_val
            elif vol_cmd == 'a':  # fine volume slide up
                return 0x90 + vol_val
            elif vol_cmd == 'u':  # vibrato speed
                return 0xA0 + vol_val
            elif vol_cmd == 'h':  # vibrato depth
                return 0xB0 + vol_val
            elif vol_cmd == 'p':  # set panning
                return 0xC0 + min(15, vol_val // 4)
            elif vol_cmd == 'l':  # panning slide left
                return 0xD0 + vol_val
            elif vol_cmd == 'r':  # panning slide right
                return 0xE0 + vol_val
            elif vol_cmd == 'g':  # tone portamento
                return 0xF0 + vol_val
            return 0

        # ----------------------------
        # Write XM header (60 bytes fixed + variable part)
        # ----------------------------

        # ID text (17 bytes)
        data += b'Extended Module: '
        
        # Module name (20 bytes, space-padded)
        data += self._name_field('songname')
        
        # Always 0x1A
        data += bytes([0x1A])
        
        # Tracker name (20 bytes, padded like the loaded file, else with spaces)
        data += self._name_field('tracker_name')
        
        # Version (2 bytes, little-endian: 0x0104 stored as 04 01)
        data += bytes([0x04, 0x01])
        
        # --- Variable header starts here (offset 60) ---
        
        # Header size (4 bytes) - size from this offset, which is 20 + 256 = 276
        header_size = 276
        data += header_size.to_bytes(4, byteorder='little')
        
        # Song length in pattern order table (2 bytes)
        data += len(self.pattern_seq).to_bytes(2, byteorder='little')
        
        # Restart position (2 bytes)
        data += self.song_restart.to_bytes(2, byteorder='little')
        
        # Number of channels (2 bytes)
        if self.n_channels > self.FT2_CHANNELS:
            warnings.warn(f"This XM has {self.n_channels} channels: FastTracker 2 plays only {self.FT2_CHANNELS} "
                          "(most modern players play them all).", UserWarning, stacklevel=_user_stacklevel())
        data += self.n_channels.to_bytes(2, byteorder='little')
        
        # Number of patterns (2 bytes)
        data += len(self.patterns).to_bytes(2, byteorder='little')
        
        # Number of instruments (2 bytes)
        data += len(self.instruments).to_bytes(2, byteorder='little')
        
        # Flags (2 bytes)
        data += self.flags.to_bytes(2, byteorder='little')
        
        # Default speed (2 bytes)
        data += self.default_speed.to_bytes(2, byteorder='little')
        
        # Default tempo (2 bytes)
        data += self.default_tempo.to_bytes(2, byteorder='little')
        
        # Pattern order table (256 bytes)
        pattern_order = bytearray(256)
        for i, p in enumerate(self.pattern_seq):
            if i < 256:
                pattern_order[i] = p
        data += pattern_order
        
        # ----------------------------
        # Write pattern data
        # ----------------------------
        
        empty_note = XMNote()
        for pat_idx, pat in enumerate(self.patterns):
            # Pack pattern data first to know the size
            packed_pattern = bytearray()
            # A loaded pattern whose grid is not built gives its stored cells and empty_note for the others.
            columns = cell_columns(pat, empty_note)

            for r in range(pat.n_rows):
                for c in range(pat.n_channels):
                    note = columns[c][r]
                    if note is empty_note or _is_empty_cell(note):
                        packed_pattern.append(0x80)   # an empty cell: a pack byte with no fields
                        continue
                    try:
                        note_byte = self._encode_note(note.period)
                        efx_type, efx_param = self._encode_effect(note.effect)
                    except ValueError as exc:
                        raise ValueError(f"Pattern {pat_idx}, row {r}, channel {c}: {exc}") from None
                    inst_byte = note.instrument_idx
                    vol_cmd = getattr(note, 'vol_cmd', '')
                    vol_val = getattr(note, 'vol_val', -1)
                    vol_byte = volume_to_byte(vol_cmd, vol_val)
                    
                    # Determine which fields are present (for packing)
                    has_note = note_byte != 0
                    has_inst = inst_byte != 0
                    has_vol = vol_byte != 0
                    has_efx = efx_type != 0
                    has_param = efx_param != 0
                    
                    # Decide whether to use packed or unpacked format
                    # Unpacked (5 bytes): write note, inst, vol, efx, param directly
                    # - Only valid when note_byte < 0x80 (otherwise conflicts with packed marker)
                    # - Makes sense when all 5 fields are non-zero
                    # Packed (1 + N bytes): write pack_byte followed by present fields
                    # - Saves space when some fields are zero
                    
                    all_fields_present = has_note and has_inst and has_vol and has_efx and has_param
                    can_use_unpacked = note_byte > 0 and note_byte < 0x80
                    
                    if all_fields_present and can_use_unpacked:
                        # Use unpacked format (5 bytes)
                        packed_pattern.append(note_byte)
                        packed_pattern.append(inst_byte)
                        packed_pattern.append(vol_byte)
                        packed_pattern.append(efx_type)
                        packed_pattern.append(efx_param)
                    else:
                        # Use packed format
                        pack_byte = 0x80
                        if has_note:
                            pack_byte |= 0x01
                        if has_inst:
                            pack_byte |= 0x02
                        if has_vol:
                            pack_byte |= 0x04
                        if has_efx:
                            pack_byte |= 0x08
                        if has_param:
                            pack_byte |= 0x10
                        
                        packed_pattern.append(pack_byte)
                        if has_note:
                            packed_pattern.append(note_byte)
                        if has_inst:
                            packed_pattern.append(inst_byte)
                        if has_vol:
                            packed_pattern.append(vol_byte)
                        if has_efx:
                            packed_pattern.append(efx_type)
                        if has_param:
                            packed_pattern.append(efx_param)
            
            # Pattern header (9 bytes)
            data += (9).to_bytes(4, byteorder='little')  # Pattern header length
            data += bytes([0])  # Packing type (always 0)
            data += pat.n_rows.to_bytes(2, byteorder='little')  # Number of rows
            data += len(packed_pattern).to_bytes(2, byteorder='little')  # Packed data size
            
            # Pattern data
            data += packed_pattern
        
        # ----------------------------
        # Write instrument data
        # ----------------------------
        
        for inst in self.instruments:
            n_samples = len(inst.samples)
            
            if n_samples == 0:
                # Empty instrument: use stored header size for round-trip, default 29
                inst_header_size = inst._header_size if inst._header_size > 0 else 29
                data += inst_header_size.to_bytes(4, byteorder='little')
                data += str_to_bytes_padded(inst.name, 22)
                data += bytes([inst._type])  # Instrument type
                data += (0).to_bytes(2, byteorder='little')  # Number of samples
                # If original header was larger than 29, pad with zeros (or the sample header size)
                extra_bytes = inst_header_size - 29
                if extra_bytes > 0:
                    # Usually this is the sample header size field (4 bytes = 0x28000000 = 40)
                    data += (40).to_bytes(4, byteorder='little')
                    extra_bytes -= 4
                    if extra_bytes > 0:
                        data += bytes(extra_bytes)
            else:
                # Full instrument header (263 bytes typical)
                # Header size covers up to (but not including) sample headers
                inst_header_size = 263
                data += inst_header_size.to_bytes(4, byteorder='little')
                data += str_to_bytes_padded(inst.name, 22)
                data += bytes([inst._type])  # Instrument type
                data += n_samples.to_bytes(2, byteorder='little')
                
                # Extended header (234 bytes)
                sample_header_size = 40
                data += sample_header_size.to_bytes(4, byteorder='little')
                
                data += self._encode_instrument_body(inst)
                
                # --- Sample headers (40 bytes each) ---
                for sample in inst.samples:
                    data += self._encode_sample_header(sample)
                
                # --- Sample data (delta-encoded) ---
                for sample in inst.samples:
                    if sample.length == 0:
                        continue
                    data += self._sample_data_bytes(sample)

        ext = getattr(self, '_openmpt_ext', None)
        if ext is not None:   # after the last sample, where it was (see load)
            tail, warning = ext.for_save(len(self.instruments), self.n_channels)
            if warning:
                warnings.warn(warning, stacklevel=_user_stacklevel())
            data += tail

        return data

    def _encode_note(self, period: str) -> int:
        """Return the XM note byte of a cell's note: 0 none, 1-96 ``C-1``-``B-8``, 97 note off."""
        text = self._canonical_note(period)
        if text == '':
            return 0
        if text == 'off':
            return 97
        return Song.PERIOD_SEQ.index(text[:2]) + (int(text[2]) - 1) * 12 + 1

    def _encode_effect(self, effect: str) -> tuple[int, int]:
        """Return the XM ``(effect type, parameter)`` bytes of a cell's effect."""
        text = self._canonical_effect(effect)
        if text == '':
            return 0, 0
        command = _unnamed_effect_command(text[0])
        if command is None:
            command = self._EFFECT_LETTERS.index(text[0])
        return command, int(text[1:], 16)

    @staticmethod
    def _range_text(kind: str, first: int, last: int) -> str:
        """Return e.g. ``'pattern 3 is'`` or ``'patterns 3-7 are'`` for load warnings."""
        return f"{kind} {first} is" if first == last else f"{kind}s {first}-{last} are"

    @staticmethod
    def _encode_instrument_body(inst: Instrument) -> bytes:
        """The 230 bytes of an instrument header from its sample map to its reserved bytes
        (in XM files after the sample header size; in .xi files after the version)."""
        data = bytearray()
        # Internal 0-based sample_map as stored in XM instrument headers (96 bytes)
        sample_map = bytearray(96)
        for i, s in enumerate(inst.sample_map[:96]):
            sample_map[i] = s
        data += sample_map

        # Volume envelope (48 bytes = 12 points * 4 bytes each)
        vol_env_data = bytearray(48)
        for i, point in enumerate(inst.volume_envelope[:12]):
            vol_env_data[i * 4:i * 4 + 2] = point.frame.to_bytes(2, byteorder='little')
            vol_env_data[i * 4 + 2:i * 4 + 4] = point.value.to_bytes(2, byteorder='little')
        data += vol_env_data

        # Panning envelope (48 bytes)
        pan_env_data = bytearray(48)
        for i, point in enumerate(inst.panning_envelope[:12]):
            pan_env_data[i * 4:i * 4 + 2] = point.frame.to_bytes(2, byteorder='little')
            pan_env_data[i * 4 + 2:i * 4 + 4] = point.value.to_bytes(2, byteorder='little')
        data += pan_env_data

        # Envelope point counts: at most 12, or the count stored past 12 while the points are as loaded
        stored = getattr(inst, '_envelope_counts', None)
        for i, envelope in enumerate((inst.volume_envelope, inst.panning_envelope)):
            count = min(len(envelope), 12)
            if stored is not None and stored[2 * i + 1] == tuple((p.frame, p.value) for p in envelope):
                count = stored[2 * i]
            data += bytes([count])

        # Envelope control points
        data += bytes([inst.volume_sustain_point])
        data += bytes([inst.volume_loop_start])
        data += bytes([inst.volume_loop_end])
        data += bytes([inst.panning_sustain_point])
        data += bytes([inst.panning_loop_start])
        data += bytes([inst.panning_loop_end])

        # Envelope types
        data += bytes([inst.volume_type])
        data += bytes([inst.panning_type])

        # Vibrato settings
        data += bytes([inst.vibrato_type])
        data += bytes([inst.vibrato_sweep])
        data += bytes([inst.vibrato_depth])
        data += bytes([inst.vibrato_rate])

        # Volume fadeout
        data += inst.volume_fadeout.to_bytes(2, byteorder='little')

        # Reserved (22 bytes)
        data += bytes(22)
        return bytes(data)

    @staticmethod
    def _encode_sample_header(sample: Any) -> bytes:
        """A sample's 40-byte header."""
        data = bytearray()
        # Calculate sample length in bytes (data not decoded yet stays so)
        sample_len_bytes = sample.length * (2 if sample.is_16bit else 1)

        # Loop values in bytes
        if sample.is_16bit:
            loop_start_bytes = sample.repeat_point * 2
            loop_len_bytes = sample.repeat_len * 2
        else:
            loop_start_bytes = sample.repeat_point
            loop_len_bytes = sample.repeat_len

        data += sample_len_bytes.to_bytes(4, byteorder='little')
        data += loop_start_bytes.to_bytes(4, byteorder='little')
        data += loop_len_bytes.to_bytes(4, byteorder='little')
        data += bytes([sample.volume])

        # Finetune (signed byte)
        finetune = sample.finetune
        if finetune < 0:
            finetune += 256
        data += bytes([finetune])

        # Sample type byte
        sample_type = sample.loop_type & 0x03
        if sample.is_16bit:
            sample_type |= 0x10
        data += bytes([sample_type])

        data += bytes([sample.panning])

        # Relative note (signed byte)
        rel_note = sample.relative_note
        if rel_note < 0:
            rel_note += 256
        data += bytes([rel_note])

        # Reserved byte (internal, for round-trip)
        data += bytes([sample._reserved])

        # Sample name
        data += _encode_name(sample.name, 22)
        return bytes(data)

    @staticmethod
    def _decode_instrument_body(inst: Instrument, body: bytes | bytearray) -> None:
        """Read the 230 bytes :meth:`_encode_instrument_body` writes into ``inst``
        (IndexError when they are cut short before the fadeout)."""
        # Internal 0-based sample_map for note indices 0-95
        inst.sample_map = list(body[0:96])
        # Envelope points: 12 a envelope, each 2 words (4 bytes): frame (X), value (Y)
        vol_env_bytes, pan_env_bytes = body[96:144], body[144:192]
        # An envelope holds at most 12 points: a larger count stored is read as 12 (and kept for saving
        # while the points are unchanged).
        stored_counts = body[192], body[193]
        n_vol_points, n_pan_points = min(12, stored_counts[0]), min(12, stored_counts[1])
        for p in range(n_vol_points):
            frame = int.from_bytes(vol_env_bytes[p * 4:p * 4 + 2], byteorder='little', signed=False)
            value = int.from_bytes(vol_env_bytes[p * 4 + 2:p * 4 + 4], byteorder='little', signed=False)
            inst.volume_envelope.append(EnvelopePoint(frame, value))
        for p in range(n_pan_points):
            frame = int.from_bytes(pan_env_bytes[p * 4:p * 4 + 2], byteorder='little', signed=False)
            value = int.from_bytes(pan_env_bytes[p * 4 + 2:p * 4 + 4], byteorder='little', signed=False)
            inst.panning_envelope.append(EnvelopePoint(frame, value))
        if max(stored_counts) > 12:
            inst._envelope_counts = (stored_counts[0], tuple((p.frame, p.value) for p in inst.volume_envelope),
                                     stored_counts[1], tuple((p.frame, p.value) for p in inst.panning_envelope))
        (inst.volume_sustain_point, inst.volume_loop_start, inst.volume_loop_end,
         inst.panning_sustain_point, inst.panning_loop_start, inst.panning_loop_end) = (
            body[194], body[195], body[196], body[197], body[198], body[199])
        # Envelope types (bit 0: on, bit 1: sustain, bit 2: loop)
        inst.volume_type, inst.panning_type = body[200], body[201]
        inst.vibrato_type, inst.vibrato_sweep, inst.vibrato_depth, inst.vibrato_rate = (
            body[202], body[203], body[204], body[205])
        inst.volume_fadeout = int.from_bytes(body[206:208], byteorder='little', signed=False)

    @staticmethod
    def _decode_sample_header(hdr: bytes | bytearray) -> tuple[XMSample, int, bool]:
        """A sample from its 40-byte header, its data's length in bytes and whether it is 16-bit
        (IndexError when the header is cut short before its name)."""
        sample_length = int.from_bytes(hdr[0:4], byteorder='little', signed=False)
        loop_start = int.from_bytes(hdr[4:8], byteorder='little', signed=False)       # in bytes
        loop_length = int.from_bytes(hdr[8:12], byteorder='little', signed=False)     # in bytes
        volume = hdr[12]
        finetune = hdr[13]
        if finetune > 127:
            finetune -= 256  # signed, -128 to +127
        # Bits 0-1: loop type (0=none, 1=forward, 2=ping-pong); bit 4: 16-bit sample
        sample_type = hdr[14]
        loop_type = sample_type & 0x03
        is_16bit = bool(sample_type & 0x10)
        panning = hdr[15]
        relative_note = hdr[16]
        if relative_note > 127:
            relative_note -= 256  # signed, -96 to +95
        # Reserved byte (ModPlug's ADPCM indicator), kept for byte-perfect round trips
        reserved = hdr[17]
        sample = XMSample()
        sample.name = hdr[18:40].decode('latin-1').rstrip('\x00')
        sample.volume = volume
        sample.finetune = finetune
        sample.panning = panning
        sample.relative_note = relative_note
        sample._reserved = reserved
        sample.loop_type = loop_type
        sample.is_16bit = is_16bit
        # Loop values from bytes to samples
        if is_16bit:
            sample.repeat_point = loop_start // 2
            sample.repeat_len = loop_length // 2
        else:
            sample.repeat_point = loop_start
            sample.repeat_len = loop_length
        return sample, sample_length, is_16bit

    @staticmethod
    def _sample_data_bytes(sample: Sample) -> bytes:
        """A sample's stored data: the loaded bytes while it is not decoded yet (and was loaded whole),
        else its waveform delta-encoded."""
        pending = sample.__dict__.get('_pending')
        if pending is not None and pending[0] is _decode_xm_sample:
            raw, length, is_16bit = pending[1]
            if is_16bit == bool(sample.is_16bit) and len(raw) == length and length % (2 if is_16bit else 1) == 0:
                return raw    # decoding and encoding again gives these bytes back
        return XMSong._encode_delta_samples(sample.waveform, sample.is_16bit)

    @staticmethod
    def _encode_delta_samples(values, is_16bit: bool) -> bytes:
        """Encode XM sample data: each value stored as the difference from the previous one, wrapping
        around (8 bits, or 16 bits little-endian)."""
        # The differences as 64-bit integers; the low byte(s) of each are the stored value.
        if iter(values) is values:                 # an iterator: read once, it is read twice below (#255)
            values = list(values)
        deltas = array.array('q', map(operator.sub, values, itertools.chain((0,), values)))
        if sys.byteorder == 'big':
            deltas.byteswap()  # so each value's low bytes come first
        width = 2 if is_16bit else 1
        wide = deltas.tobytes()
        out = bytearray(len(deltas) * width)
        for i in range(width):
            out[i::width] = wide[i::8]
        return bytes(out)

    @staticmethod
    def _decode_delta_samples(raw: bytes, length: int, is_16bit: bool) -> array.array:
        """Decode XM sample data: each value is stored as the difference from the previous one.

        ``length`` is the size in bytes the header gives; bytes missing from
        ``raw`` (a file cut short) decode as silence.
        """
        # The running sum wraps around (8 or 16 bits). Summing into 64-bit integers
        # and keeping the low bytes of each does that without a Python-level loop.
        width = 2 if is_16bit else 1
        deltas = array.array('h' if is_16bit else 'b')
        deltas.frombytes(raw[:len(raw) // width * width])
        if is_16bit and sys.byteorder == 'big':
            deltas.byteswap()  # stored little-endian
        sums = array.array('q', itertools.accumulate(deltas))
        if sys.byteorder == 'big':
            sums.byteswap()  # so each value's low bytes come first
        wide = sums.tobytes()
        low = bytearray(len(sums) * width)
        for i in range(width):
            low[i::width] = wide[i::8]
        out = array.array('h' if is_16bit else 'b')
        out.frombytes(bytes(low))
        if is_16bit and sys.byteorder == 'big':
            out.byteswap()
        out.extend([0] * (length // width - len(out)))
        return out

    def _empty_pattern(self, n_rows: int) -> Pattern:
        """Return a pattern of empty XM cells with the song's channel count."""
        return Pattern._from_cells(n_rows, self.n_channels, XMNote, {})   # the grid is built when first used

    def _name_field(self, kind: str) -> bytes:
        """The 20 header bytes of ``songname`` or ``tracker_name``: as loaded while the text is the same.

        Players read the exact bytes (zero bytes inside the song name, say) to
        tell which tracker made a file, which decides some playback rules.
        """
        text = getattr(self, kind)
        stored = getattr(self, '_name_fields', {}).get(kind)
        if stored is not None and stored.decode('latin-1').rstrip(' \x00') == text:
            return stored
        return _encode_name(text, 20, pad=self._name_padding[kind])

    @staticmethod
    def _padding_byte(field: bytes | bytearray) -> int:
        """Return the byte that pads a fixed-width text field: 0x00 if it ends in zeros, else a space."""
        return 0x00 if field.endswith(b'\x00') else 0x20

    def load(self, fname: 'FileSource', verbose: bool = False, *, filename: str | None = ""):
        """
        Loads a song from a standard XM file.

        :param fname: The module: a path, or a readable binary file object (read from its
            current position to the end).
        :param verbose: True to print progress messages (default: quiet).
        :param filename: For a file object, the name messages use (default: its ``name``).
        :return: None.
        """
        self._on_mutation()  # loading replaces all pattern data
        self.load_warnings = []
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)

        with contextlib.nullcontext(bytearray(self._read_module(fname))) as data:
            if len(data) < 80:
                raise NotImplementedError(f"Invalid XM file (truncated header, {len(data)} bytes).")

            # ----------------------------
            # Load fixed-size header data
            # ----------------------------

            header = data[:60]
            magic_string = header[:17].decode('latin-1')

            if magic_string != "Extended Module: ":  # non-standard xm file
                raise NotImplementedError(f"Not an XM module. Magic string: {magic_string}.")
            
            self.songname = header[17:37].decode('latin-1').rstrip(' \x00')
            self._name_padding = {
                'songname': self._padding_byte(header[17:37]),
                'tracker_name': self._padding_byte(header[38:58]),
            }
            self._name_fields = {'songname': bytes(header[17:37]), 'tracker_name': bytes(header[38:58])}

            if header[37] != 0x1A:
                raise NotImplementedError("Invalid XM file format (header mismatch).")
            
            self.tracker_name = header[38:58].decode('latin-1').rstrip(' \x00')
            
            version = int.from_bytes(header[58:60], byteorder='little', signed=False)
            if version < 0x0104:
                raise NotImplementedError(f"Unsupported XM version {version} (expected 0x0104).")
            
            # ----------------------------
            # Load variable-size header data
            # ----------------------------

            # Header size (4 bytes at offset 60) - relative to offset 60, not file start
            header_size = int.from_bytes(data[60:64], byteorder='little', signed=False)
            if len(data) < 60 + header_size:
                raise NotImplementedError("Invalid XM file (truncated header).")

            # song restart position (where to loop back to)
            self.song_restart = int.from_bytes(data[66:68], byteorder='little', signed=False)

            # number of channels
            n_channels = int.from_bytes(data[68:70], byteorder='little', signed=False)
            if not 1 <= n_channels <= self.MAX_CHANNELS:
                raise NotImplementedError(
                    f"Invalid XM channel count {n_channels} (expected 1-{self.MAX_CHANNELS}).")
            self.n_channels = n_channels

            # number of instruments (note : some instruments may be empty)
            self.n_instruments = int.from_bytes(data[72:74], byteorder='little', signed=False)
            if self.n_instruments > 256:
                raise NotImplementedError(f"Too many instruments: {self.n_instruments} (expected 1-256).")
            self.instruments = [Instrument() for _ in range(self.n_instruments)]

            # 0 = Amiga frequency table; 1 = Linear frequency table
            self.flags = int.from_bytes(data[74:76], byteorder='little', signed=False)
            
            # speed / ticks per row
            self.default_speed = int.from_bytes(data[76:78], byteorder='little', signed=False)

            # tempo / BPM
            self.default_tempo = int.from_bytes(data[78:80], byteorder='little', signed=False)

            # ----------------------------
            # Load pattern preamble data
            # ----------------------------

            # song length in patterns
            song_length = int.from_bytes(data[64:66], byteorder='little', signed=False)
            if song_length > 256 or 80 + song_length > len(data):
                raise NotImplementedError(f"Invalid XM order list length {song_length}.")

            self.pattern_seq = [0] * song_length
            for p in range(song_length):
                self.pattern_seq[p] = data[80 + p]

            n_unique_patterns = int.from_bytes(data[70:72], byteorder='little', signed=False)
            if n_unique_patterns > 256:
                raise NotImplementedError(f"Too many patterns: {n_unique_patterns} (XM supports 1-256).")
            
            # ----------------------------
            # Load pattern data
            # ----------------------------

            def get_period(note_byte, pat_num, row, chan) -> str:

                note_val = note_byte & 0x7F

                if note_val == 0:
                    period_ = ''  # no note
                elif note_val <= 96:
                    # XM notes: 1=C-1, 2=C#1, ..., 12=B-1, 13=C-2, ...
                    note_idx = (note_val - 1) % 12
                    octave = (note_val - 1) // 12 + 1
                    period_ = f"{self.PERIOD_SEQ[note_idx]}{octave}"
                elif note_val == 97:
                    period_ = 'off'  # note off (key off)
                else:
                    # Invalid note values (98-127) - warn and ignore
                    if verbose:
                        warnings.warn(f"Non-standard note value {note_val} at pattern {pat_num}, row {row}, channel {chan}. Ignoring.")
                    period_ = ''

                return period_

            def get_instrument(instrument_byte, pat_num, row, chan) -> int:

                if instrument_byte > 256:
                    return 0  # Treat as "no instrument change"
                            
                return instrument_byte

            def get_volume(volume_byte) -> tuple[str, int]:

                volume_cmd = ''
                volume_val = 0
                cmd_nibble = volume_byte & 0xF0
                val_nibble = volume_byte & 0x0F

                # FastTracker 2 leaves 0x01-0x0F and 0x51-0x5F undefined in the
                # volume column, so non-standard bytes are treated as "no volume
                # data" rather than assigned guessed semantics.

                if volume_byte == 0:
                    pass  # Empty volume column, keep defaults
                elif volume_byte < 0x10:
                    pass  # Values 0x01-0x0F are undefined in XM, ignore them
                elif cmd_nibble >= 0x10 and cmd_nibble <= 0x40:  # set volume 0-64
                    volume_cmd = 'v'
                    volume_val = volume_byte - 0x10
                elif volume_byte == 0x50:
                    volume_cmd = 'v'
                    volume_val = 64
                elif volume_byte > 0x50 and volume_byte < 0x60:
                    pass  # Values 0x51-0x5F are undefined in XM, ignore them

                elif cmd_nibble == 0x60:  # volume slide down
                    volume_cmd = 'd'
                    volume_val = val_nibble

                elif cmd_nibble == 0x70:  # volume slide up
                    volume_cmd = 'c'
                    volume_val = val_nibble

                elif cmd_nibble == 0x80:  # fine volume slide down
                    volume_cmd = 'b'
                    volume_val = val_nibble

                elif cmd_nibble == 0x90:  # fine volume slide up
                    volume_cmd = 'a'
                    volume_val = val_nibble

                elif cmd_nibble == 0xA0:  # vibrato speed
                    volume_cmd = 'u'
                    volume_val = val_nibble

                elif cmd_nibble == 0xB0:  # vibrato depth
                    volume_cmd = 'h'
                    volume_val = val_nibble

                elif cmd_nibble == 0xC0:  # set panning position
                    volume_cmd = 'p'
                    volume_val = val_nibble * 4

                elif cmd_nibble == 0xD0:  # panning slide left
                    volume_cmd = 'l'
                    volume_val = val_nibble

                elif cmd_nibble == 0xE0:  # panning slide right
                    volume_cmd = 'r'
                    volume_val = val_nibble

                elif cmd_nibble == 0xF0:  # tone portamento
                    volume_cmd = 'g'
                    volume_val = val_nibble

                return volume_cmd, volume_val

            def get_efx_type(effect_byte, pat_num, row, chan) -> str:
                # Types 0-35 are written 0-9 and A-Z (FT2 uses 0-F, G, H, K, L, P, R, T
                # and X; other trackers some of the rest); later types have no letter.
                if effect_byte < len(self._EFFECT_LETTERS):
                    return self._EFFECT_LETTERS[effect_byte]
                return chr(_UNNAMED_EFFECT_BASE + effect_byte)

            def get_efx_param(effect_type, effect_param_byte):
                # For most effects, the parameter is the full byte (00-FF), e.g. B1A
                #
                # For effects E and X, the parameter byte is split into two nibbles:
                #   - High nibble: sub-effect type
                #   - Low nibble: actual parameter (0-F)
                #
                # Effect E sub-effects (from xm.txt):
                #   E1x - Fine porta up
                #   E2x - Fine porta down
                #   E3x - Set gliss control
                #   E4x - Set vibrato control
                #   E5x - Set finetune
                #   E6x - Set loop begin/loop
                #   E7x - Set tremolo control
                #   E9x - Retrig note
                #   EAx - Fine volume slide up
                #   EBx - Fine volume slide down
                #   ECx - Note cut
                #   EDx - Note delay
                #   EEx - Pattern delay
                #
                # Effect X sub-effects:
                #   X1x - Extra fine porta up
                #   X2x - Extra fine porta down
                #
                if effect_type == "E" or effect_type == "X":
                    sub_effect = (effect_param_byte >> 4) & 0x0F
                    param = effect_param_byte & 0x0F
                    return f"{sub_effect:01X}{param:01X}"
                else:
                    return f"{effect_param_byte:02X}"

            self.patterns = []

            # Pattern data starts at offset 60 + header_size
            pattern_data = data[60 + header_size:]
            cur_pat_idx = 0

            for p in range(n_unique_patterns):
                if cur_pat_idx + 9 > len(pattern_data):
                    # The file ends before this pattern: it and the rest are empty.
                    self.load_warnings.append(
                        f"The file ends before pattern {p}; {self._range_text('pattern', p, n_unique_patterns - 1)} empty.")
                    for _ in range(p, n_unique_patterns):
                        self.patterns.append(self._empty_pattern(64))
                    break

                # Header: length (4 bytes, normally 9), packing type, row count, packed size.
                header_len = int.from_bytes(pattern_data[cur_pat_idx:cur_pat_idx + 4], byteorder='little', signed=False)
                if not 9 <= header_len <= len(pattern_data) - cur_pat_idx:
                    raise NotImplementedError(f"Invalid XM pattern header length {header_len} in pattern {p}.")
                if pattern_data[cur_pat_idx + 4] != 0:
                    raise NotImplementedError("Unsupported packing type (expected 0).")

                # A row count of 0 means 64 (FT2 reads it so).
                n_rows = int.from_bytes(pattern_data[cur_pat_idx+5:cur_pat_idx+7], byteorder='little', signed=False) or 64
                # each pattern has a different size in bytes due to packing
                pattern_data_size = int.from_bytes(pattern_data[cur_pat_idx+7:cur_pat_idx+9], byteorder='little', signed=False)

                # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
                cells: dict[int, dict[int, XMNote]] = {}
                chunk_start = cur_pat_idx + header_len  # longer headers: skip the extra bytes (the header stores its own length)
                chunk_end = chunk_start + pattern_data_size
                if chunk_end > len(pattern_data):
                    self.load_warnings.append(f"The file ends inside pattern {p}; the rest of it is empty.")
                chunk = pattern_data[chunk_start:chunk_end]
                chunk_len = len(chunk)
                pos = 0  # where the next cell starts
                # A cell is at most 5 bytes; bytes past the packed size read as 0, as in FT2.
                next_byte = iter(bytes(chunk) + bytes(5)).__next__

                # Cells are stored row by row: every channel of row 0, then row 1, ...
                # Each starts with a byte: with bit 7 set, it says which fields follow
                # (bit 0 note, 1 instrument, 2 volume, 3 effect, 4 parameter); otherwise
                # it is the note and all four other fields follow.
                for r in range(n_rows):
                    for c in range(self.n_channels):
                        if pos >= chunk_len:
                            break
                        packed_byte = next_byte()
                        if packed_byte & 0x80:
                            flags = packed_byte
                            if not flags & 0x1F:
                                pos += 1
                                continue                  # an empty cell
                            pos += 1 + _FIELD_COUNT[flags & 0x1F]
                            note_byte = next_byte() if flags & 0x01 else None
                        else:
                            flags = 0x1E
                            pos += 5
                            note_byte = packed_byte
                        period = get_period(note_byte, p, r, c) if note_byte is not None else ''
                        instrument = get_instrument(next_byte(), p, r, c) if flags & 0x02 else 0
                        volume_cmd, volume_val = get_volume(next_byte()) if flags & 0x04 else ('', -1)
                        effect = get_efx_type(next_byte(), p, r, c) if flags & 0x08 else ''
                        if flags & 0x10:
                            param_byte = next_byte()
                            if effect == '' and not flags & 0x08:
                                effect = '0'  # a parameter without an effect byte is arpeggio
                            if effect != '':
                                effect = f"{effect}{get_efx_param(effect, param_byte)}"
                        elif effect != '':
                            # Packed cells may omit a zero parameter byte (FT2 and nodmod's
                            # own writer do). Normalize to the canonical 3-char form, e.g. 'C00'.
                            effect = f"{effect}{get_efx_param(effect, 0)}"

                        if instrument or period or effect or volume_cmd:
                            cells.setdefault(c, {})[r] = XMNote(instrument, period, effect, volume_cmd, volume_val)

                self.patterns.append(Pattern._from_cells(n_rows, self.n_channels, XMNote, cells))
                cur_pat_idx += header_len + pattern_data_size

            # ----------------------------
            # Load instrument data
            # ----------------------------

            # Each instrument has a variable-size header. If n_samples > 0,
            # an extended header with sample mapping and envelopes follows.
            
            instrument_data = pattern_data[cur_pat_idx:]
            padding = _Padding(len(instrument_data))
            cur_inst_idx = 0
            instruments_complete = True

            for i in range(self.n_instruments):
                if cur_inst_idx + 29 > len(instrument_data):
                    self.load_warnings.append(
                        f"The file ends before instrument {i + 1}; {self._range_text('instrument', i + 1, self.n_instruments)} empty.")
                    instruments_complete = False
                    break
                try:
                    # Read instrument header size (4 bytes)
                    inst_header_size = int.from_bytes(
                        instrument_data[cur_inst_idx:cur_inst_idx + 4], 
                        byteorder='little', signed=False
                    )
                
                    # Store original header size for round-trip saving
                    self.instruments[i]._header_size = inst_header_size
                
                    # Instrument name (22 bytes at offset +4)
                    name_bytes = instrument_data[cur_inst_idx + 4:cur_inst_idx + 26]
                    self.instruments[i].name = name_bytes.decode('latin-1').rstrip('\x00')
                
                    # Instrument type at offset +26 (officially "always 0", but often random)
                    self.instruments[i]._type = instrument_data[cur_inst_idx + 26]
                
                    # Number of samples in this instrument (2 bytes at offset +27)
                    n_samples = int.from_bytes(
                        instrument_data[cur_inst_idx + 27:cur_inst_idx + 29], 
                        byteorder='little', signed=False
                    )
                
                    if verbose:
                        print(f"Instrument {i + 1}: '{self.instruments[i].name}' ({n_samples} samples)")
                
                    # Total bytes to skip for this instrument (header + sample headers + sample data)
                    total_inst_size = inst_header_size
                
                    if n_samples > 0:
                        # Extended header follows (starting at offset +29)
                        ext_offset = cur_inst_idx + 29
                    
                        # Sample header size (4 bytes) - size of each sample header that follows
                        sample_header_size = int.from_bytes(
                            instrument_data[ext_offset:ext_offset + 4], 
                            byteorder='little', signed=False
                        )
                    
                        self._decode_instrument_body(self.instruments[i], instrument_data[ext_offset + 4:ext_offset + 234])

                        # ----------------------------
                        # Load sample data
                        # ----------------------------
                    
                        # Pre-allocate sample slots for this instrument
                        self.instruments[i].samples = [XMSample() for _ in range(n_samples)]
                    
                        # Calculate total size: instrument header + all sample headers + all sample data
                        # Sample headers follow the instrument header
                        # Sample data follows all sample headers
                        sample_headers_start = cur_inst_idx + inst_header_size
                        total_sample_data_size = 0
                    
                        # First pass: read all sample headers and calculate total data size
                        sample_lengths = []  # Store lengths for second pass
                        sample_is_16bit = []  # Store bit depth for second pass
                    
                        for s in range(n_samples):
                            sample_hdr_offset = sample_headers_start + s * sample_header_size
                        
                            header_sample, sample_length, is_16bit = self._decode_sample_header(
                                instrument_data[sample_hdr_offset:sample_hdr_offset + 40])
                            self.instruments[i].samples[s] = header_sample

                            sample_lengths.append(sample_length)
                            sample_is_16bit.append(is_16bit)
                            total_sample_data_size += sample_length
                    
                        # Second pass: read sample data (comes after all sample headers)
                        sample_data_start = sample_headers_start + n_samples * sample_header_size
                        sample_data_offset = 0
                    
                        for s in range(n_samples):
                            sample = self.instruments[i].samples[s]
                            sample_length = sample_lengths[s]
                            is_16bit = sample_is_16bit[s]
                        
                            if sample_length == 0:
                                continue
                        
                            data_start = sample_data_start + sample_data_offset
                            sample_data_offset += sample_length
                            width = 2 if is_16bit else 1
                            frames = sample_length // width
                            kept = _frames_to_load(frames, len(instrument_data) - data_start, width, padding)
                            if kept < frames:
                                self.load_warnings.append(
                                    _cut_sample_text(f"Sample {s + 1} of instrument {i + 1}", frames, kept))
                                sample_length = kept * width
                            raw_data = bytes(instrument_data[data_start:data_start + sample_length])
                            if len(raw_data) < sample_length:
                                self.load_warnings.append(
                                    f"Sample {s + 1} of instrument {i + 1} is cut short by the end of the file; "
                                    "the missing part is silent.")
                            # Decoded when the sample data is first read (see Sample.waveform).
                            sample._pending = (_decode_xm_sample, (raw_data, sample_length, is_16bit),
                                               sample_length // width)
                    
                        total_inst_size = inst_header_size + n_samples * sample_header_size + total_sample_data_size
                
                    # Move to next instrument
                    cur_inst_idx += total_inst_size
                except IndexError:
                    self.instruments[i] = Instrument()
                    self.load_warnings.append(
                        f"The file ends inside instrument {i + 1}; {self._range_text('instrument', i + 1, self.n_instruments)} empty.")
                    instruments_complete = False
                    break

            # What follows the last sample is kept as stored and written back after the saved
            # file's samples: OpenMPT stores its song text, MIDI configuration, pattern and channel
            # names, plugins and extension blocks there (see _openmpt_ext).
            tail = bytes(instrument_data[cur_inst_idx:]) if instruments_complete else b''
            self._openmpt_ext = OpenMPTExtensions(tail, self.n_instruments, self.n_channels) if tail else None

        if verbose:
            print('done.')

    '''
    -------------------------------------
    SONG
    -------------------------------------
    '''

    '''
    -------------------------------------
    NOTES
    -------------------------------------
    '''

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
        """
        Writes an XM note in the given sequence pattern, channel, and row.
        Without ``effect`` the cell keeps its current effect.
        If ``vol_cmd`` and ``vol_val`` are both omitted, the existing volume column is preserved.
        XM volume-column commands are format-specific shorthands such as ``'v'``
        (set volume), ``'d'``/``'c'`` (slides), ``'p'`` (set panning), and ``'g'``
        (tone portamento).

        :param sequence_idx: The 0-based sequence index to write to.
        :param channel: The channel index to write to, 0-based.
        :param row: The row index to write to, 0-based.
        :param instrument_idx: The 1-based instrument index to write.
        :param period: The note period (pitch) to write, e.g. "C-4".
        :param effect: Effect text. Omitted (``None``): the cell keeps its current effect. ``''``: the effect is cleared unless it is a global one (speed, tempo, jump, break, pattern loop or delay, global volume), which is kept.
        :param vol_cmd: Volume-column command, or ``None`` to keep the existing command.
        :param vol_val: Volume-column parameter, or ``None`` to keep the existing value.
        :return: None.
        :raises ValueError: XM cannot store the note, effect or instrument number.
        """
        period = self._canonical_note(period)
        self._check_cell_instrument(instrument_idx)
        if effect is not None:
            effect = self._canonical_effect(effect)

        pat = self._get_sequence_pattern(sequence_idx)

        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")

        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")

        cur_note = pat.data[channel][row]

        cur_efx = cur_note.effect
        if effect is None:
            effect = cur_efx  # not given: the cell keeps its effect
        elif effect == '':
            effect = self._preserved_effect(cur_efx)  # keep only global effects

        new_note = XMNote()
        new_note.instrument_idx = instrument_idx
        new_note.period = period
        new_note.effect = effect

        if vol_cmd is None and vol_val is None:
            new_note.vol_cmd = getattr(cur_note, 'vol_cmd', '')
            new_note.vol_val = getattr(cur_note, 'vol_val', -1)
        else:
            new_note.vol_cmd = vol_cmd if vol_cmd is not None else ''
            new_note.vol_val = vol_val if vol_val is not None else -1

        pat.data[channel][row] = new_note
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
        """Write an XM note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, vol_cmd, vol_val)

    def add_channel(self, count: int = 1) -> None:
        """Append one or more channels to every XM pattern.

        New channels are filled with empty ``XMNote`` rows in every existing pattern.

        :param count: Number of channels to add.
        """
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} (XM supports 1-{self.MAX_CHANNELS}).")
        for pat in self.patterns:
            for _ in range(count):
                pat.data.append([XMNote() for _ in range(pat.n_rows)])
            pat.n_channels += count
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove one channel from every XM pattern.

        :param channel: 0-based channel index to remove.
        """
        if self.n_channels <= 1:
            raise ValueError("Cannot remove last channel (XM requires at least 1).")
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern.

        Global effects (speed, tempo, jumps, breaks, pattern loops and delays,
        global volume; see ``GLOBAL_EFFECTS``) stay, so the song's timing is
        unchanged. This edits the patterns; it is not a reversible mute. XM has no channel mute flag, so this
        is the way to silence a channel in a saved file.

        :param channel: 0-based channel index.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        for pat in self.patterns:
            pat.data[channel] = [XMNote(effect=self._preserved_effect(note.effect)) for note in pat.data[channel]]
        self._on_mutation()

    def clear_channel(self, channel: int) -> None:
        """Clear one channel across all patterns.

        Unlike ``mute_channel()``, this also removes structural effects on that channel.

        :param channel: The 0-based channel index to clear.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        for pat in self.patterns:
            for r in range(pat.n_rows):
                pat.data[channel][r] = XMNote()
        self._on_mutation()

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> XMNote:
        """
        Returns the stored XMNote object at the given sequence pattern, row, and channel.

        The instrument is exactly what the cell stores (``0`` = no instrument in
        this cell). ``get_note()`` (default ``resolved=True``) instead reports
        the instrument recalled from channel memory for note cells without one.

        :param sequence_idx: The 0-based sequence index to read from.
        :param row: The row index to read from, 0-based.
        :param channel: The channel index to read from, 0-based.
        :return: The ``XMNote`` object stored at that location.
        """
        pat = self._get_sequence_pattern(sequence_idx)

        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")

        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")

        return cast(XMNote, pat.data[channel][row])   # an XM cell

    @staticmethod
    def _sample_view_finetune(sample: Any) -> int:
        return sample.finetune

    def _sample_changed(self, sample: Sample) -> None:
        """An XM sample keeps its loop points while its loop is off (the file stores them)."""

    '''
    -------------------------------------
    EFFECTS
    -------------------------------------
    '''

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64, in the cell's volume column (leaving the effect column free).

        To write the ``Cxx`` effect instead, use ``set_effect(..., 'C20')``.
        """
        self._check_range("volume", volume, 0, 64)
        note = self.get_note_raw(sequence_idx, row, channel)
        note.vol_cmd, note.vol_val = 'v', volume
        self._on_mutation()

    @_effect_helper
    def set_key_off(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Release the note (like a key-off note) after ``ticks`` ticks (XM ``Kxx``)."""
        self._check_range("key-off tick", ticks, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'key_off', ticks, if_occupied=if_occupied)

    @_effect_helper
    def set_envelope_position(self, sequence_idx: int, channel: int, row: int, pos: int,
                              *, if_occupied: str = 'replace'):
        """Jump the instrument's envelopes to tick ``pos`` (XM ``Lxx``)."""
        self._check_range("envelope position", pos, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'envelope_position', pos, if_occupied=if_occupied)

    '''
    -------------------------------------
    INSTRUMENTS AND SAMPLES
    -------------------------------------
    '''

    def new_instrument(self, name: str = "") -> int:
        """
        Creates a new empty instrument and returns its 1-based instrument index.
        """
        inst = Instrument()
        inst.name = name
        self.instruments.append(inst)
        self.n_instruments = len(self.instruments)
        return self.n_instruments

    def list_instruments(self) -> list[Instrument]:
        """Return the list of instruments in order."""
        return self.instruments

    def list_samples(self) -> list[XMSample]:
        """Return every instrument's samples as one flat list, in :meth:`iter_samples` order (a new list:
        changing it changes no instrument)."""
        return self._all_samples()

    @_inst_idx_keyword
    def get_instrument(self, instrument_idx: int) -> Instrument:
        """Return the instrument at the given 1-based index."""
        if isinstance(instrument_idx, bool):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if instrument_idx <= 0 or instrument_idx > len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} ({_one_based_text(len(self.instruments), 'the song has no instruments')}).")
        return self.instruments[instrument_idx - 1]
    @_inst_idx_keyword
    def set_volume_envelope(
        self,
        instrument_idx: int,
        points: list[EnvelopePoint | tuple[int, int]],
        sustain: int | None = None,
        loop: tuple[int, int] | None = None,
        enabled: bool = True,
        sustain_enabled: bool | None = None,
        loop_enabled: bool | None = None,
        raw_type: int | None = None,
    ) -> None:
        """Shape each note's volume over time with the instrument's volume envelope.

        :param instrument_idx: Instrument number (1-based).
        :param points: Up to 12 ``(tick, volume)`` points (or ``EnvelopePoint``), volume 0-64, ticks increasing from 0.
        :param sustain: Index of the point held while the note is held (until note off), or ``None``.
        :param loop: ``(first, last)`` point indices looped while the note plays, or ``None``.
        :param enabled: Whether the envelope is active.
        :param sustain_enabled: Override the sustain flag (default: on when ``sustain`` is given).
        :param loop_enabled: Override the loop flag (default: on when ``loop`` is given).
        :param raw_type: Raw envelope type byte, for exact round trips (overrides the three flags)."""
        inst = self.get_instrument(instrument_idx)
        inst.set_volume_envelope(
            points,
            sustain=sustain,
            loop=loop,
            enabled=enabled,
            sustain_enabled=sustain_enabled,
            loop_enabled=loop_enabled,
            raw_type=raw_type,
        )

    @_inst_idx_keyword
    def set_panning_envelope(
        self,
        instrument_idx: int,
        points: list[EnvelopePoint | tuple[int, int]],
        sustain: int | None = None,
        loop: tuple[int, int] | None = None,
        enabled: bool = True,
        sustain_enabled: bool | None = None,
        loop_enabled: bool | None = None,
        raw_type: int | None = None,
    ) -> None:
        """Move each note's panning over time; values 0 (left) to 64 (right), 32 = centre. See :meth:`set_volume_envelope`."""
        inst = self.get_instrument(instrument_idx)
        inst.set_panning_envelope(
            points,
            sustain=sustain,
            loop=loop,
            enabled=enabled,
            sustain_enabled=sustain_enabled,
            loop_enabled=loop_enabled,
            raw_type=raw_type,
        )

    @_inst_idx_keyword
    def clear_volume_envelope(self, instrument_idx: int) -> None:
        """Remove the instrument's volume envelope (no points, disabled)."""
        inst = self.get_instrument(instrument_idx)
        inst.set_volume_envelope([], enabled=False, sustain_enabled=False, loop_enabled=False)

    @_inst_idx_keyword
    def clear_panning_envelope(self, instrument_idx: int) -> None:
        """Remove the instrument's panning envelope (no points, disabled)."""
        inst = self.get_instrument(instrument_idx)
        inst.set_panning_envelope([], enabled=False, sustain_enabled=False, loop_enabled=False)

    def clear_envelope(self, instrument_idx: int, kind: str) -> None:
        """Remove an instrument envelope (no points, disabled): ``kind`` is ``'volume'`` or ``'panning'``."""
        if kind == 'volume':
            self.clear_volume_envelope(instrument_idx)
        elif kind == 'panning':
            self.clear_panning_envelope(instrument_idx)
        else:
            raise ValueError(f"Invalid envelope kind {kind!r} (expected 'volume' or 'panning').")

    @_inst_idx_keyword
    def set_sample_for_note(self, instrument_idx: int, note: str | int, sample_idx: int) -> None:
        """Make ``note`` (``'C-5'`` or a 0-based note index 0-95) play sample ``sample_idx`` of the instrument.

        For a range of notes use :meth:`set_sample_map_range`."""
        inst = self.get_instrument(instrument_idx)
        inst.set_sample_for_note(note, sample_idx)

    @_inst_idx_keyword
    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument, samples included, and return the copy's number."""
        return self.copy_instrument_from(self, instrument_idx)

    @_inst_idx_keyword
    def duplicate_sample(self, instrument_idx: int, sample_idx: int) -> int:
        """Append a copy of a sample to the same instrument and return the copy's number within it."""
        return self.copy_sample_from(self, instrument_idx, sample_idx, instrument_idx)

    @_inst_idx_keyword
    def set_sample_name(self, instrument_idx: int, sample_idx: int, name: str) -> None:
        """Set a sample's name (22 characters are saved)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.name = name

    @_inst_idx_keyword
    def set_sample_volume(self, instrument_idx: int, sample_idx: int, volume: int) -> None:
        """Set a sample's default volume, 0-64."""
        if volume < 0 or volume > 64:
            raise ValueError(f"Invalid volume {volume} (expected 0-64).")
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.volume = volume

    @_inst_idx_keyword
    def set_sample_finetune(self, instrument_idx: int, sample_idx: int, finetune: int) -> None:
        """
        Sets the XM sample finetune value as a signed byte in the range -128 to 127.
        """
        if finetune < -128 or finetune > 127:
            raise ValueError(f"Invalid finetune {finetune} (expected -128 to 127).")
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.finetune = finetune

    @_inst_idx_keyword
    def set_sample_panning(self, instrument_idx: int, sample_idx: int, panning: int) -> None:
        """Set a sample's default panning, 0 (left) to 255 (right), 128 = centre."""
        if panning < 0 or panning > 255:
            raise ValueError(f"Invalid panning {panning} (expected 0-255).")
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.panning = panning

    @_inst_idx_keyword
    def set_sample_relative_note(self, instrument_idx: int, sample_idx: int, rel: int) -> None:
        """Transpose a sample by ``rel`` semitones (-96 to 95): with 0, the note ``C-5`` plays it at 8363 Hz (see ``finetune``)."""
        if rel < -96 or rel > 95:
            raise ValueError(f"Invalid relative note {rel} (expected -96 to 95).")
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.relative_note = rel

    @_inst_idx_keyword
    def set_instrument_name(self, instrument_idx: int, name: str) -> None:
        """Set an instrument's name (22 characters are saved)."""
        inst = self.get_instrument(instrument_idx)
        inst.name = name

    @_inst_idx_keyword
    def set_instrument_fadeout(self, instrument_idx: int, fadeout: int) -> None:
        """Set how fast a note fades out after note off, 0-65535: larger values fade faster (0 = no fade)."""
        if fadeout < 0 or fadeout > 65535:
            raise ValueError(f"Invalid fadeout {fadeout} (expected 0-65535).")
        inst = self.get_instrument(instrument_idx)
        inst.volume_fadeout = fadeout

    @_inst_idx_keyword
    def set_instrument_vibrato(self, instrument_idx: int, vib_type: int, sweep: int, depth: int, rate: int) -> None:
        """Set the instrument's automatic vibrato.

        :param vib_type: Waveform: 0 sine, 1 square, 2 ramp down, 3 ramp up.
        :param sweep: Ticks to reach full depth (0 = at once), 0-255.
        :param depth: Vibrato depth, 0-255 (FastTracker 2 uses 0-15).
        :param rate: Vibrato speed, 0-255 (FastTracker 2 uses 0-63)."""
        if vib_type < 0 or vib_type > 3:
            raise ValueError(f"Invalid vibrato type {vib_type} (expected 0-3).")
        if sweep < 0 or sweep > 255 or depth < 0 or depth > 255 or rate < 0 or rate > 255:
            raise ValueError("Invalid vibrato parameters (expected 0-255).")
        inst = self.get_instrument(instrument_idx)
        inst.vibrato_type = vib_type
        inst.vibrato_sweep = sweep
        inst.vibrato_depth = depth
        inst.vibrato_rate = rate


    @_inst_idx_keyword
    def set_sample_loop(
        self,
        instrument_idx: int,
        sample_idx: int,
        start: int,
        length: int,
        loop_type: int | str = Sample.LOOP_FORWARD,
    ) -> None:
        """Set a sample's loop.

        :param start: First looped sample frame.
        :param length: Number of looped frames (negative values become 0).
        :param loop_type: 0 no loop, 1 forward, 2 ping-pong, or a name like 'forward'/'pingpong'/'bidi'/'none'."""
        self._check_loop_ints(start, length)
        loop_type = normalize_loop_type(loop_type)
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.repeat_point = max(0, start)
        smp.repeat_len = max(0, length)
        smp.loop_type = loop_type

    @_inst_idx_keyword
    def validate_sample_loop(self, instrument_idx: int, sample_idx: int) -> None:
        """Raise ValueError if a sample's loop is enabled but empty or reaches past the end of the sample."""
        smp = self.get_sample(instrument_idx, sample_idx)
        n = len(smp.waveform)
        if smp.loop_type == Sample.LOOP_NONE:
            return
        if smp.repeat_len <= 0:
            raise ValueError("Loop length must be >0 when loop_type is enabled.")
        if smp.repeat_point < 0:
            raise ValueError("Loop start cannot be negative.")
        if smp.repeat_point + smp.repeat_len > n:
            raise ValueError(f"Loop end {smp.repeat_point + smp.repeat_len} exceeds sample length {n}.")

    def validate_samples(self) -> None:
        """Raise ValueError naming the first sample whose loop :meth:`validate_sample_loop` refuses."""
        for instrument_idx, inst in enumerate(self.instruments, start=1):
            for sample_idx in range(1, len(inst.samples) + 1):
                try:
                    self.validate_sample_loop(instrument_idx, sample_idx)
                except ValueError as exc:
                    raise ValueError(f"Instrument {instrument_idx} sample {sample_idx}: {exc}") from exc

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Make every sample's loop one :meth:`validate_sample_loop` accepts, keeping how it plays.

        Negative values become 0 and a loop running past the end is shortened to
        end there; an empty loop, or one starting past the end, is turned off
        (it would not play). Loops already off are left as they are.
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")
        changed = False
        for smp in self._all_samples():
            if smp.loop_type == Sample.LOOP_NONE:
                continue
            frames = smp._frame_count()          # (data not decoded yet stays so)
            start, length = max(0, smp.repeat_point), max(0, smp.repeat_len)
            length = min(length, frames - start) if start < frames else 0
            kind = smp.loop_type if length > 0 else Sample.LOOP_NONE
            if length <= 0:
                start = length = 0
            if (start, length, kind) != (smp.repeat_point, smp.repeat_len, smp.loop_type):
                smp.repeat_point, smp.repeat_len, smp.loop_type = start, length, kind
                changed = True
        if changed:
            self._on_mutation()

    def get_sample_loop_type(self, instrument_idx: int, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how a sample's loop plays."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.loop_type == Sample.LOOP_NONE or smp.repeat_len <= 0:
            return 'none'
        return 'pingpong' if smp.loop_type == Sample.LOOP_PINGPONG else 'forward'

    @_inst_idx_keyword
    def validate_instrument(self, instrument_idx: int) -> None:
        """Raise ValueError if an instrument's envelopes or any of its sample loops are invalid."""
        inst = self.get_instrument(instrument_idx)
        inst.validate_envelopes()
        for sidx in range(1, len(inst.samples) + 1):
            self.validate_sample_loop(instrument_idx, sidx)


    @_inst_idx_keyword
    def remove_instrument(self, instrument_idx: int) -> None:
        """
        Clears the instrument at the given 1-based index without changing indices.
        """
        if instrument_idx <= 0 or instrument_idx > len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} ({_one_based_text(len(self.instruments), 'the song has no instruments')}).")
        self.instruments[instrument_idx - 1] = Instrument()
        # Keep public header-style count synchronized with the live instrument list.
        self.n_instruments = len(self.instruments)

    def remove_unused_samples(self) -> dict[tuple[int, int], int]:
        """Remove the samples of each instrument that its sample map never plays.

        Returns ``{(instrument_idx, old_sample_idx): new_sample_idx}`` (1-based) for
        the samples kept; sample maps are renumbered to match.
        """
        mapping: dict[tuple[int, int], int] = {}
        for instrument_idx, inst in enumerate(self.instruments, start=1):
            if not inst.samples:
                continue
            sample_map = inst.sample_map or [0] * 96
            used = sorted({v for v in sample_map if 0 <= v < len(inst.samples)})
            renumber = {old: new for new, old in enumerate(used)}
            inst.samples = [inst.samples[old] for old in used]
            if inst.sample_map:
                inst.sample_map = [renumber.get(v, v) for v in inst.sample_map]
            mapping.update({(instrument_idx, old + 1): new + 1 for old, new in renumber.items()})
        self._on_mutation()
        return mapping

    @_inst_idx_keyword
    def add_sample(self, instrument_idx: int, sample: XMSample) -> int:
        """
        Adds a sample to an instrument and returns its 1-based sample index within that instrument.
        """
        inst = self.get_instrument(instrument_idx)
        inst.samples.append(sample)
        if not inst.sample_map:
            inst.sample_map = [0] * 96
        return len(inst.samples)

    @_inst_idx_keyword
    def get_sample(self, instrument_idx: int, sample_idx: int) -> XMSample:
        """Return the sample at the given 1-based index within the instrument."""
        inst = self.get_instrument(instrument_idx)
        if sample_idx <= 0 or sample_idx > len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} ({_one_based_text(len(inst.samples), 'the instrument has no samples')}).")
        return cast(XMSample, inst.samples[sample_idx - 1])   # an XM sample

    @_inst_idx_keyword
    def remove_sample(self, instrument_idx: int, sample_idx: int) -> None:
        """Remove a sample and update the sample map accordingly."""
        inst = self.get_instrument(instrument_idx)
        if sample_idx <= 0 or sample_idx > len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} ({_one_based_text(len(inst.samples), 'the instrument has no samples')}).")
        removed_idx = sample_idx - 1
        inst.samples.pop(removed_idx)
        if inst.sample_map:
            new_map: list[int] = []
            for v in inst.sample_map:
                if v == removed_idx:
                    new_map.append(0)
                elif v > removed_idx:
                    new_map.append(v - 1)
                else:
                    new_map.append(v)
            inst.sample_map = new_map

    @_inst_idx_keyword
    def set_instrument_sample(self, instrument_idx: int, sample: XMSample) -> None:
        """
        Replaces the instrument's samples with a single sample.
        """
        inst = self.get_instrument(instrument_idx)
        inst.samples = [sample]
        inst.sample_map = [0] * 96

    @_inst_idx_keyword
    def get_instrument_sample(self, instrument_idx: int) -> XMSample | None:
        """
        Returns the single sample if the instrument has exactly one sample, otherwise None.
        """
        inst = self.get_instrument(instrument_idx)
        if len(inst.samples) != 1:
            return None
        return cast(XMSample, inst.samples[0])   # an XM sample

    # XM has no sample rate: a sample with relative note 0 and finetune 0 plays
    # the note C-5 (FT2 calls it C-4) at 8363 Hz.
    BASE_RATE = 8363

    @staticmethod
    def _tuning_for_rate(rate: float) -> tuple[int, int]:
        """Return the ``(relative_note, finetune)`` that plays C-5 at ``rate`` Hz (finetune: 1/128 semitone)."""
        units = round(12 * 128 * math.log2(rate / XMSong.BASE_RATE))  # in 1/128 semitones
        units = max(-96 * 128 - 64, min(95 * 128 + 63, units))  # the range XM can store
        relative_note, finetune = divmod(units + 64, 128)  # finetune -64..63 around the note
        return relative_note, finetune - 64

    @staticmethod
    def _rate_for_tuning(relative_note: int, finetune: int) -> int:
        """Return the rate in Hz at which a note C-5 plays a sample with this tuning."""
        return round(XMSong.BASE_RATE * 2 ** ((relative_note + finetune / 128) / 12))

    @_inst_idx_keyword
    def set_sample_rate(self, instrument_idx: int, sample_idx: int, hz: float) -> None:
        """Tune a sample so the note ``C-5`` plays it at ``hz`` (sets its relative note and finetune).

        XM stores no sample rate: pitch is a transpose (``relative_note``) plus a
        finetune in 1/128 semitone, relative to 8363 Hz. The nearest tuning is
        used, so :meth:`get_sample_rate` can differ from ``hz`` by up to 1/256 semitone.

        :raises ValueError: ``hz`` is outside what XM can express (about 33 Hz to 2 MHz).
        """
        if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not hz > 0:
            raise ValueError(f"Invalid sample rate {hz!r} (expected a positive number of Hz).")
        semitones = 12 * math.log2(hz / self.BASE_RATE)
        if not -96.5 <= semitones < 95.5:
            raise ValueError(f"Sample rate {hz} Hz is outside the XM range "
                             f"({self._rate_for_tuning(-96, -64)}-{self._rate_for_tuning(95, 63)} Hz).")
        smp = self.get_sample(instrument_idx, sample_idx)
        smp.relative_note, smp.finetune = self._tuning_for_rate(hz)

    @_inst_idx_keyword
    def get_sample_rate(self, instrument_idx: int, sample_idx: int) -> int:
        """Return the rate in Hz at which the note ``C-5`` plays a sample (from its relative note and finetune)."""
        smp = self.get_sample(instrument_idx, sample_idx)
        return self._rate_for_tuning(smp.relative_note, smp.finetune)

    @_inst_idx_keyword
    def get_sample_duration(self, instrument_idx: int, sample_idx: int, period: str | None = "C-5") -> float:
        """Return how long an instrument's sample plays, in seconds, at the note ``period``.

        ``C-5`` (also ``None``) plays it at the rate its relative note and finetune
        give (what :meth:`get_sample_rate` reports, there rounded to whole Hz);
        other notes are scaled by equal temperament. Loops are not counted.
        Players cap very high pitches, so extreme notes play longer than this.

        :raises ValueError: The sample has no data, or ``period`` is not an XM note (``C-1`` to ``B-8``).
        """
        smp = self.get_sample(instrument_idx, sample_idx)
        rate = self.BASE_RATE * 2 ** ((smp.relative_note + smp.finetune / 128) / 12)
        return self._sample_seconds(smp, f"Instrument {instrument_idx} sample {sample_idx}", rate, period, "C-5")

    _SAMPLE_TUNING_FIELDS = ('relative_note', 'finetune')

    @_inst_idx_keyword
    def get_sample_pcm(self, instrument_idx: int, sample_idx: int, *, normalized: bool = False):
        """Return the data of an instrument's sample (8- or 16-bit).

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(instrument_idx, sample_idx), normalized)

    @_inst_idx_keyword
    def set_sample_pcm(self, instrument_idx: int, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace the data of an instrument's sample.

        ``pcm`` is ``array('b')`` / ``array('h')``, raw signed little-endian bytes,
        or floats in ``[-1.0, 1.0]`` (multiplied by 128 or 32768, rounded, clipped;
        see :mod:`nodmod.pcm`). ``sample_width`` (1 or 2) is the width of raw bytes
        and of the stored result for floats; it defaults to the sample's own.
        Name, volume, tuning and everything that uses the sample stay; the loop
        stays too, cut to the new length.
        """
        self._set_pcm(self.get_sample(instrument_idx, sample_idx), pcm, sample_width)

    @_inst_idx_keyword
    def replace_sample(self, instrument_idx: int, sample_idx: int, source, *, keep_loop: bool = True,
                       keep_tuning: bool = False) -> None:
        """Replace a sample's audio, keeping its slot, name, volume and everything that uses it.

        :param source: A WAV file path, or a sample object of this format (e.g. from another song).
        :param keep_loop: Keep the loop points (cut to the new length); ``False`` takes the
            new sample's (none, for a WAV).
        :param keep_tuning: Keep the tuning (``relative_note`` and ``finetune``); ``False`` (default) tunes it to the
            WAV's rate, so the new audio plays at its own pitch.
        """
        target = self.get_sample(instrument_idx, sample_idx)

        def load(path: str) -> XMSample:
            scratch = XMSong()
            inst = scratch.new_instrument("")
            return scratch.get_sample(inst, scratch.load_sample(inst, path))

        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)

    @_inst_idx_keyword
    @_samplefile.loads_sample_files(lambda result, args: (args['instrument_idx'], result))
    def load_sample(self, instrument_idx: int, fname: 'FileSource') -> int:
        """
        Load a WAV or 8SVX file (told apart by their header bytes) as a new sample of an instrument and
        return its 1-based index. An 8SVX file gives an 8-bit sample with its name, volume and loop.

        Stereo audio is mixed to mono, and 24- or 32-bit audio is reduced to 16 bits.
        The sample's relative note and finetune are set from the WAV's sample rate,
        so the note ``C-5`` plays it at its original pitch.
        """
        inst = self.get_instrument(instrument_idx)
        audio = _wav.to_mono(_wav.read_wav(fname))
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        sample = XMSample()
        sample.waveform = _wav.to_array(audio)
        sample.is_16bit = audio.width == 2
        sample.relative_note, sample.finetune = self._tuning_for_rate(audio.rate)
        inst.samples.append(sample)
        if not inst.sample_map:
            inst.sample_map = [0] * 96
        return len(inst.samples)

    @_inst_idx_keyword
    def load_sample_from_raw(
        self,
        instrument_idx: int,
        raw_bytes: bytes | bytearray | list[float] | tuple[float, ...],
        sample_width: int,
    ) -> int:
        """
        Loads a raw PCM sample and stores it in the given instrument.

        :param instrument_idx: The instrument index (1-based).
        :param raw_bytes: Raw mono PCM bytes, or normalized float samples in the range [-1.0, 1.0].
        :param sample_width: Sample width in bytes (1 for 8-bit, 2 for 16-bit).
        :return: The 1-based sample index.
        """
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width}. XM supports 1 (8-bit) or 2 (16-bit).")
        inst = self.get_instrument(instrument_idx)
        sample = XMSample()

        if isinstance(raw_bytes, (list, tuple)):
            if sample_width == 1:
                sample.waveform = array.array('b')
                for s in raw_bytes:
                    if s > 1.0:
                        s = 1.0
                    elif s < -1.0:
                        s = -1.0
                    sample.waveform.append(int(s * 127))
                sample.is_16bit = False
            else:
                sample.waveform = array.array('h')
                for s in raw_bytes:
                    if s > 1.0:
                        s = 1.0
                    elif s < -1.0:
                        s = -1.0
                    sample.waveform.append(int(s * 32767))
                sample.is_16bit = True
        else:
            if sample_width == 1:
                sample.waveform = array.array('b')
                sample.waveform.frombytes(raw_bytes)
                sample.is_16bit = False
            else:
                sample.waveform = array.array('h')
                sample.waveform.frombytes(raw_bytes)
                sample.is_16bit = True

        inst.samples.append(sample)
        if not inst.sample_map:
            inst.sample_map = [0] * 96
        return len(inst.samples)

    @_inst_idx_keyword
    def set_sample_map_range(
        self,
        instrument_idx: int,
        sample_idx: int,
        note_low: str | int,
        note_high: str | int,
    ) -> None:
        """
        Maps a public 1-based sample index to an inclusive note range.
        Notes can be given as strings (e.g. 'C-4') or as 0-based note indices (0-95).
        """
        low_idx = self._note_str_to_idx(note_low)
        high_idx = self._note_str_to_idx(note_high)
        if low_idx < 0 or high_idx > 95 or low_idx > high_idx:
            raise ValueError(f"Invalid note range {note_low}-{note_high} (expected 0-95 and low<=high).")
        inst = self.get_instrument(instrument_idx)
        if sample_idx < 1 or sample_idx > len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} ({_one_based_text(len(inst.samples), 'the instrument has no samples')}).")
        if not inst.sample_map or len(inst.sample_map) != 96:
            inst.sample_map = [0] * 96
        for note in range(low_idx, high_idx + 1):
            inst.sample_map[note] = sample_idx - 1

    @_inst_idx_keyword
    def set_sample_map_all(self, instrument_idx: int, sample_idx: int) -> None:
        """
        Maps a public 1-based sample index to all note indices 0-95.
        """
        self.set_sample_map_range(instrument_idx, sample_idx, 0, 95)

    @_copy_sample_keywords
    def copy_sample_from(
        self,
        src: 'XMSong',
        src_instrument_idx: int,
        src_sample_idx: int,
        instrument_idx: int,
    ) -> int:
        """
        Copies a single sample from another song into a destination instrument.
        Returns the new 1-based sample index in the destination instrument.
        """
        self._check_same_format(src, 'copy_sample_from')
        src_inst = src.get_instrument(src_instrument_idx)
        if src_sample_idx < 1 or src_sample_idx > len(src_inst.samples):
            raise IndexError(f"Invalid sample index {src_sample_idx} ({_one_based_text(len(src_inst.samples), 'the instrument has no samples')}).")
        smp = src_inst.samples[src_sample_idx - 1]
        new_smp = XMSample()
        new_smp.name = smp.name
        new_smp.volume = smp.volume
        new_smp.finetune = smp.finetune
        new_smp.panning = smp.panning
        new_smp.relative_note = smp.relative_note
        new_smp._reserved = smp._reserved
        new_smp.loop_type = smp.loop_type
        new_smp.is_16bit = smp.is_16bit
        new_smp.repeat_point = smp.repeat_point
        new_smp.repeat_len = smp.repeat_len
        new_smp.waveform = smp.waveform.__class__(smp.waveform.typecode, smp.waveform)
        return self.add_sample(instrument_idx, new_smp)

    @_copy_sample_keywords
    def copy_samples_from(
        self,
        src: 'XMSong',
        src_instrument_idx: int,
        src_sample_indices: list[int],
        instrument_idx: int,
    ) -> list[int]:
        """
        Copies multiple samples from another song into a destination instrument.
        Returns the list of new 1-based sample indices.
        """
        new_indices: list[int] = []
        for s_idx in src_sample_indices:
            new_indices.append(self.copy_sample_from(src, src_instrument_idx, s_idx, instrument_idx))
        return new_indices

    @_inst_idx_keyword
    def copy_instrument_from(self, src: 'XMSong', instrument_idx: int) -> int:
        """
        Copies a single instrument from another XMSong and returns the new index.
        """
        self._check_same_format(src, 'copy_instrument_from')
        inst = src.get_instrument(instrument_idx)
        new_idx = self.new_instrument(inst.name)
        new_inst = self.get_instrument(new_idx)

        # Preserve internal header metadata
        new_inst._type = inst._type
        new_inst._header_size = inst._header_size

        # Envelopes (preserve raw flags for fidelity)
        new_inst.set_volume_envelope(
            [(p.frame, p.value) for p in inst.volume_envelope],
            sustain=inst.volume_sustain_point,
            loop=(inst.volume_loop_start, inst.volume_loop_end),
            enabled=(inst.volume_type & 0x01) != 0,
            sustain_enabled=(inst.volume_type & 0x02) != 0,
            loop_enabled=(inst.volume_type & 0x04) != 0,
            raw_type=inst.volume_type,
        )
        new_inst.set_panning_envelope(
            [(p.frame, p.value) for p in inst.panning_envelope],
            sustain=inst.panning_sustain_point,
            loop=(inst.panning_loop_start, inst.panning_loop_end),
            enabled=(inst.panning_type & 0x01) != 0,
            sustain_enabled=(inst.panning_type & 0x02) != 0,
            loop_enabled=(inst.panning_type & 0x04) != 0,
            raw_type=inst.panning_type,
        )

        new_inst.vibrato_type = inst.vibrato_type
        new_inst.vibrato_sweep = inst.vibrato_sweep
        new_inst.vibrato_depth = inst.vibrato_depth
        new_inst.vibrato_rate = inst.vibrato_rate
        new_inst.volume_fadeout = inst.volume_fadeout

        # Samples
        for smp in inst.samples:
            new_smp = XMSample()
            new_smp.name = smp.name
            new_smp.volume = smp.volume
            new_smp.finetune = smp.finetune
            new_smp.panning = smp.panning
            new_smp.relative_note = smp.relative_note
            new_smp._reserved = smp._reserved
            new_smp.loop_type = smp.loop_type
            new_smp.is_16bit = smp.is_16bit
            new_smp.repeat_point = smp.repeat_point
            new_smp.repeat_len = smp.repeat_len
            new_smp.waveform = smp.waveform.__class__(smp.waveform.typecode, smp.waveform)
            self.add_sample(new_idx, new_smp)

        # Public 1-based sample map converted from the internal 0-based sample_map.
        if inst.samples:
            map_1based = [v + 1 for v in inst.sample_map[:96]]
            new_inst.set_sample_map(map_1based)

        return new_idx

    @_inst_indices_keyword
    def copy_instruments_from(self, src: 'XMSong', instrument_indices: list[int]) -> dict[int, int]:
        """
        Copies multiple instruments from another XMSong.
        Returns a mapping from source index to new destination index.
        """
        mapping: dict[int, int] = {}
        for idx in instrument_indices:
            mapping[idx] = self.copy_instrument_from(src, idx)
        return mapping

    # ---- .xi instrument files (#236) ----------------------------------------------------------------

    _XI_MAGIC = b'Extended Instrument: '
    _XI_HEADER = 298          # magic, name, 0x1A, tracker name, version, instrument body, sample count
    _XI_MAX_SAMPLES = 16

    @_inst_idx_keyword
    def save_instrument(self, instrument_idx: int, target: 'FileTarget', *, file_format: str | None = None) -> None:
        """Save an instrument, with its envelopes, sample map, vibrato and samples, as a FastTracker II
        ``.xi`` file (samples delta-coded, as in XM files).

        :param instrument_idx: The instrument, 1-based.
        :param target: A path, an ``os.PathLike`` or a writable binary file object.
        :param file_format: ``'xi'`` (the only type, and what ``None`` gives).
        """
        _samplefile.resolve(target, file_format, ('xi',), 'save_instrument')
        inst = self.get_instrument(instrument_idx)
        if len(inst.samples) > self._XI_MAX_SAMPLES:
            raise ValueError(f"Instrument {instrument_idx} has {len(inst.samples)} samples; "
                             f".xi files hold at most {self._XI_MAX_SAMPLES}.")
        data = bytearray(self._XI_MAGIC)
        data += _encode_name(inst.name, 22)
        data += b'\x1a' + _encode_name('FastTracker v2.00', 20, 0x20) + (0x0102).to_bytes(2, 'little')
        data += self._encode_instrument_body(inst)
        data += len(inst.samples).to_bytes(2, 'little')
        for sample in inst.samples:
            data += self._encode_sample_header(sample)
        for sample in inst.samples:
            if sample.length:
                data += self._sample_data_bytes(sample)
        _module_io.write(target, data)

    def load_instrument(self, source: 'FileSource') -> int:
        """Load a FastTracker II ``.xi`` instrument file (known by its header bytes) as a new
        instrument, with its samples, and return its 1-based index.

        :param source: A path, an ``os.PathLike`` or a readable binary file object.
        :raises ValueError: The file is not an ``.xi`` file, or is cut short.
        :raises NotImplementedError: An ``.xi`` version other than 1.02.
        """
        data = _module_io.read(source)
        file_name = _wav.source_name(source)
        label = repr(file_name) if file_name else 'The .xi data'
        if data[:len(self._XI_MAGIC)] != self._XI_MAGIC:
            raise ValueError(f"{label} is not an .xi instrument file.")
        if len(data) < self._XI_HEADER:
            raise ValueError(f"{label} is truncated: {len(data)} bytes, its header takes {self._XI_HEADER}.")
        version = int.from_bytes(data[64:66], 'little')
        if version != 0x0102:
            raise NotImplementedError(f"{label} is an .xi file of version {version >> 8}.{version & 0xFF:02d}; "
                                      "only version 1.02 can be loaded.")
        if len(self.instruments) >= 128:
            raise ValueError("XM songs hold at most 128 instruments.")
        inst = Instrument()
        inst.name = data[21:43].decode('latin-1').rstrip('\x00')
        self._decode_instrument_body(inst, data[66:296])
        n_samples = int.from_bytes(data[296:298], 'little')
        if not n_samples:
            inst.sample_map = []             # (no samples: no sample map, as in XM modules; #321)
        if n_samples > self._XI_MAX_SAMPLES:
            raise ValueError(f"{label} claims {n_samples} samples; .xi files hold at most {self._XI_MAX_SAMPLES}.")
        pos = self._XI_HEADER + 40 * n_samples
        if len(data) < pos:
            raise ValueError(f"{label} is truncated inside its sample headers.")
        for s in range(n_samples):
            at = self._XI_HEADER + 40 * s
            sample, length, is_16bit = self._decode_sample_header(data[at:at + 40])
            if pos + length > len(data):
                raise ValueError(f"{label} is truncated: sample {s + 1} needs {length} bytes, "
                                 f"{max(0, len(data) - pos)} are left.")
            if length:
                sample.waveform = self._decode_delta_samples(data[pos:pos + length], length, is_16bit)
            pos += length
            inst.samples.append(sample)
        self.instruments.append(inst)
        self.n_instruments = len(self.instruments)
        return self.n_instruments

    @_inst_idx_keyword
    def save_sample(
        self,
        instrument_idx: int,
        sample_idx: int,
        fname: 'FileTarget',
        sample_rate: int | None = None,
        force_sample_rate: int | None = None,
        *,
        file_format: str | None = None,
    ) -> None:
        """
        Save a sample as a WAV file (or an 8SVX file).

        :param sample_rate: Rate written in the WAV header. Default: the rate at which
            the note ``C-5`` plays the sample (from its relative note and finetune).
        :param force_sample_rate: Optional rate to resample the audio to.
        :param file_format: ``'wav'`` or ``'8svx'`` (8-bit samples); ``None`` picks it from
            ``fname``'s extension (``.8svx``, ``.iff`` and ``.svx`` give 8SVX; any other, a type the sample cannot take, or a file
            object without a name, WAV). Instruments go to ``.xi`` files with :meth:`save_instrument`.
        """
        kind = _samplefile.resolve(fname, file_format, ('wav', '8svx'), 'save_sample')
        smp = self.get_sample(instrument_idx, sample_idx)
        if sample_rate is None:
            sample_rate = self._rate_for_tuning(smp.relative_note, smp.finetune)

        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data")

        audio = _wav.WavAudio(list(smp.waveform), 2 if smp.is_16bit else 1, 1, sample_rate)
        if force_sample_rate is not None:
            audio = _wav.resample(audio, force_sample_rate)
        _samplefile.write(fname, audio, smp, kind, volume_max=self._SAMPLE_FILE_VOLUME_MAX)

    '''
    -------------------------------------
    PATTERNS
    -------------------------------------
    '''

    def _check_rows(self, n_rows: int) -> None:
        """The row counts ``resize_pattern`` takes (1-256)."""
        if n_rows < 1 or n_rows > 256:
            raise ValueError(f"Invalid row count {n_rows} (expected 1-256).")

    def add_pattern(self, n_rows: int = 64) -> int:
        """
        Creates a brand new pattern, appends it to the pattern pool, and adds that pool index to the song sequence.

        :param n_rows: Number of rows in the new pattern (default 64, XM supports 1-256).
        :return: The new pattern pool index.
        """
        if n_rows < 1 or n_rows > 256:
            raise ValueError(f"Invalid row count {n_rows}. XM supports 1-256 rows.")
        self._check_new_pattern()

        pat = self._empty_pattern(n_rows)
        
        self.patterns.append(pat)
        n = len(self.patterns) - 1
        self.pattern_seq.append(n)

        self._on_mutation()
        return n

    def get_used_samples(
        self,
        *,
        scope: str = "sequence",
        order: str = "sorted",
        resolved: bool = True,
    ) -> list[int]:
        """Return flattened XM sample indices used under sequence/reachable scope.

        With ``resolved=True`` (default), note cells without an instrument use
        the instrument recalled from channel memory, mapped through its
        keymap. ``resolved=False`` only considers instrument numbers stored in cells.
        """
        self._validate_used_resource_args(scope, order)

        # Flatten sample numbering to match iter_samples() stable ordering.
        flat_by_instrument: dict[int, list[int]] = {}
        flat_idx = 1
        for instrument_idx, inst in enumerate(self.instruments, start=1):
            inst_flat = list(range(flat_idx, flat_idx + len(inst.samples)))
            flat_by_instrument[instrument_idx] = inst_flat
            flat_idx += len(inst.samples)

        seen: set[int] = set()
        first_use: list[int] = []

        def _record(flat_sample_idx: int) -> None:
            if flat_sample_idx not in seen:
                seen.add(flat_sample_idx)
                first_use.append(flat_sample_idx)

        for instrument_idx, period in self._memory_instrument_notes(scope, resolved):
            if instrument_idx <= 0 or instrument_idx > len(self.instruments):
                continue
            inst = self.instruments[instrument_idx - 1]
            inst_flat = flat_by_instrument.get(instrument_idx, [])
            if not inst_flat:
                continue
            if len(inst_flat) == 1:
                _record(inst_flat[0])
                continue

            mapped_flat = None
            if period not in {'', 'off'} and len(inst.sample_map) == 96:
                try:
                    note_idx = Song.note_to_index(period)
                except (TypeError, ValueError):
                    note_idx = None
                if note_idx is not None:
                    mapped_local = inst.sample_map[note_idx]
                    if 0 <= mapped_local < len(inst_flat):
                        mapped_flat = inst_flat[mapped_local]

            if mapped_flat is not None:
                _record(mapped_flat)
                continue

            # Ambiguous sample selection (no note or no mapping): include all samples of the instrument.
            for candidate in inst_flat:
                _record(candidate)

        return self._finalize_used_values(first_use, order)

    _TIMING_RULES = RULES['xm']

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (FastTracker 2 rules).

        Orders naming a pattern the file does not store are skipped; an empty
        order list plays pattern 0, as in FT2, unless the file comes from a
        tracker that allows an empty song (see :meth:`_empty_order_list_is_empty`).
        After the last order, playback continues at ``song_restart``. A default
        speed or tempo of 0 means 6 / 125.
        """
        parse = self._timing_effect

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            stored = pat._rows_of_cells()
            if stored is not None:
                cells = stored[row]                 # only the stored cells: the grid is not built
            else:
                data = pat.data
                cells = [(channel, data[channel][row]) for channel in range(pat.n_channels)]
            for channel, cell in cells:
                effect = cell.effect
                if effect:
                    parsed = parse(effect)
                    if parsed and parsed[0] in _TIMING_LETTERS:  # the only ones that affect timing
                        out.append((channel, *parsed))
            return out

        tempo = min(max(self.default_tempo, 32), 1000) if self.default_tempo else 125
        orders = list(self.pattern_seq) or ([] if self._empty_order_list_is_empty() else [0])
        return TimingSetup(rules=self._timing_rules(), orders=orders, patterns=self.patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=self.default_speed or 6, tempo=tempo,
                           restart=self.song_restart)

    def _empty_order_list_is_empty(self) -> bool:
        """Whether an empty order list plays nothing, decided from the saved header.

        FastTracker 2 plays pattern 0 when the order list is empty, and so do
        other players, except for files from a tracker that allows an empty
        song: OpenMPT (by its tracker name), and FT2 clones or newer ModPlug versions
        recognised by their FT2 header (a song name padded with zero bytes
        unlike PlayerPRO's, a restart position, or the extended filter range
        flag). nodmod always saves an XM 1.04 header of 276 bytes.
        """
        tracker = self._name_field('tracker_name')
        if tracker.startswith(b'OpenMPT '):
            return True
        if tracker != b'FastTracker v2.00   ':
            return False
        name = self._name_field('songname')
        null = name.find(b'\x00')
        if null < 0:
            return bool(self.flags & 0x1000)           # FT2 or new ModPlug: the filter flag decides
        if self.song_restart or null == len(name) - 1:
            return True
        return bool(name[null + 1:].strip(b' '))      # PlayerPRO pads with spaces after the zero

    def get_pattern_duration(self, pattern: int) -> float:
        """Deprecated, never implemented: always raises ``NotImplementedError``.

        Will be removed in 2.0. The time an order position plays is::

            sum(r.end_sec - r.start_sec for r in song.iter_playback_rows() if r.sequence_idx == i)

        and :meth:`timestamp` / :meth:`get_song_duration` give the song's timing.
        """
        hint = ("use iter_playback_rows(): sum(r.end_sec - r.start_sec for r in song.iter_playback_rows() "
                "if r.sequence_idx == i).")
        warnings.warn("XMSong.get_pattern_duration() was never implemented and is deprecated (removal in 2.0); "
                      + hint, DeprecationWarning, stacklevel=2)
        raise NotImplementedError("XMSong.get_pattern_duration() is not implemented; " + hint)


def _is_empty_cell(note: Note) -> bool:
    """Whether a cell saves as an empty one (no note, instrument, volume or effect), without checking it."""
    return note.period == '' and note.effect == '' and note.instrument_idx == 0 and getattr(note, 'vol_cmd', '') == ''


def _decode_xm_sample(raw: bytes, length: int, is_16bit: bool) -> list[array.array]:
    """Decode one stored XM sample (for Sample's deferred decoding)."""
    return [XMSong._decode_delta_samples(raw, length, is_16bit)]
