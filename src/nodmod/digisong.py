"""DigiBooster 1.x modules (``.digi``): load, edit, save, and time them.

DigiBooster (Amiga, 1995) writes ProTracker-style modules with 1-8 channels, 31
8-bit samples of up to 4 GB and up to 256 patterns of 64 rows, optionally packed.
``DIGISong`` shares MOD's cells, samples and editing API (not ``MODSong`` itself:
MOD's format tag, Soundtracker support and restart position are MOD's own). What differs:

- ``E3x`` plays the sample backwards (``E30`` stops at its start), ``E40`` stops
  the sample, ``E8x`` sets the high byte of the next ``9xx`` sample offset, and
  ``8xx`` (DigiBooster's "robot" effect) is not played.
- ProTracker's break-on-delayed-row and ``Bxx``-after-``Dxx`` quirks do not
  apply: they belong to MOD files only.
- There is no restart position; the song restarts at order 0.
- ``pack_patterns`` decides whether saving packs patterns (DigiBooster's own choice is kept).
"""

from __future__ import annotations

import array
import copy
import dataclasses
import struct
from typing import Any, TypeVar

from .modsong import MODSong, _ProTrackerSong, _encode_name   # MODSong: its cell codec
from .song import _Padding, _PlaceholderPatterns, _check_field, _check_loop_end, _cut_sample_text, _saved_volume, _frames_to_load
from .playback import RULES, TimingSetup, cell_columns, row_cells
from .types import FileSource, FileTarget, Note, Pattern, Sample

__all__ = ['DIGISong']

_SIGNATURE = b'DIGI Booster module\x00'
_HEADER_SIZE = 610
_NAMES_SIZE = 32 + 31 * 30
_ROWS = 64


def digi_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid DigiBooster 1.x module, or None if it is one."""
    if data[:4] == b'DBM0':
        return "it is a DigiBooster Pro (DBM) module (load it with DBMSong or load_song)"
    if len(data) < _HEADER_SIZE:
        return "the file is shorter than the 610-byte header"
    if data[:20] != _SIGNATURE:
        return "it does not start with 'DIGI Booster module'"
    if not 1 <= data[25] <= 8:
        return f"{data[25]} channels (expected 1-8)"
    if data[47] > 127:
        return f"{data[47] + 1} orders (at most 128)"
    return None


def _loop_played(loop_start: int, loop_length: int, length: int) -> tuple[int, int]:
    """``(repeat_point, repeat_len)`` played for stored loop fields in a sample of ``length`` bytes: a loop
    of any length above 0, cut at the sample's end; ``(0, 0)`` for none, or one starting at or past the end."""
    end = min(loop_start + loop_length, length)
    if loop_length and loop_start < end:
        return loop_start, end - loop_start
    return 0, 0


def _cell_key(note: Note) -> tuple[str, int, str]:
    return note.period, note.instrument_idx, note.effect


def _grid_keys(pat: Pattern) -> list[list[tuple[str, int, str]]]:
    """Every cell's key, by channel then row (from the stored cells while the grid is not built)."""
    return [[_cell_key(c) for c in col] for col in cell_columns(pat, Note())]


_DIGISongT = TypeVar('_DIGISongT', bound='DIGISong')   # copy() returns the song's own class


class DIGISong(_PlaceholderPatterns, _ProTrackerSong[Note]):
    """A DigiBooster 1.x module (``.digi``). See the module docstring for how it differs from MOD."""

    _FORMAT_NAME = 'DigiBooster'   # in error messages
    _SAMPLE_LOOP_ABOVE = 0         # a loop of any length above 0 bytes is on (no loop stores length 0)

    MAX_CHANNELS = 8
    MAX_PATTERNS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    MAX_SAMPLE_BYTES = 0xFFFFFFFF
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'E6', 'EE'})

    def __init__(self) -> None:
        """Create an empty DigiBooster 1.7 module: 4 channels, one pattern, packed patterns."""
        super().__init__()
        self.version_text = 'V1.7'
        self.version = 0x17
        self.pack_patterns = True
        self._pack_raw = 1
        self._header_unknown = bytes(19)
        self._order_raw = bytes(128)
        self._songname_raw = b''

    @property
    def file_extension(self) -> str:
        """File extension used when saving DigiBooster songs."""
        return 'digi'

    def _tracker_text(self) -> str:
        return f"Digi Booster {self.version >> 4}.{self.version & 0x0F}"

    _DIFF_SKIP = _ProTrackerSong._DIFF_SKIP | {'pack_patterns'}   # file layout

    def copy(self: _DIGISongT) -> _DIGISongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Channels and patterns (DigiBooster files store no restart position: the song restarts at order 0) ---

    def add_channel(self, count: int = 1) -> None:
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"DigiBooster files have at most {self.MAX_CHANNELS} channels.")
        super().add_channel(count)

    def set_n_channels(self, n: int) -> None:
        if not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"DigiBooster files have 1-{self.MAX_CHANNELS} channels (got {n}).")
        super().set_n_channels(n)

    # Patterns the file stores ----------------------------------------------------

    def _stored_patterns(self) -> list[Pattern]:
        """The patterns to store: all but trailing placeholders still blank (see
        _PlaceholderPatterns._stored_pattern_count)."""
        return self.patterns[:self._stored_pattern_count()]

    # Timing --------------------------------------------------------------------

    _TIMING_RULES = dataclasses.replace(RULES['mtm'], reset_loops_on_jump=True)

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation (DigiBooster rules).

        ProTracker's rules without its MOD-only quirks (break on a delayed row,
        ``Bxx`` after ``Dxx``); orders naming a pattern the file does not store are skipped.
        """
        n_stored = len(self._stored_patterns())
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        parsed_effects: dict[str, tuple[str, int] | None] = {}

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            for channel, cell in row_cells(pat, row):
                effect = cell.effect
                if not effect:
                    continue
                parsed: Any = parsed_effects.get(effect, False)   # False: not parsed yet
                if parsed is False:
                    parsed = self._timing_effect(effect)
                    parsed = parsed_effects[effect] = parsed if parsed and parsed[0] in 'BDEF' else None
                if parsed:
                    out.append((channel, *parsed))
            return out

        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=6, tempo=125, restart=0)

    # Loading -------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load a DigiBooster 1.x module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded).
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = digi_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a DigiBooster module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self.version_text = data[20:24].decode('latin-1')
        self.version, n_channels, self._pack_raw = data[24:27]
        self.pack_patterns = bool(self._pack_raw)
        self._header_unknown = bytes(data[27:46])
        last_pattern, last_order = data[46], data[47]
        self._order_raw = bytes(data[48:176])
        lengths = struct.unpack_from('>31I', data, 176)
        loop_starts = struct.unpack_from('>31I', data, 300)
        loop_lengths = struct.unpack_from('>31I', data, 424)
        volumes, finetunes = data[548:579], data[579:610]
        self._n_channels = n_channels

        names = data[_HEADER_SIZE:_HEADER_SIZE + _NAMES_SIZE].ljust(_NAMES_SIZE, b'\x00')
        if len(data) < _HEADER_SIZE + _NAMES_SIZE:
            self.load_warnings.append("The file ends inside the song and sample names.")
        self._songname_raw = bytes(names[:32])
        self.songname = names[:32].split(b'\x00', 1)[0].decode('latin-1')

        pos = _HEADER_SIZE + _NAMES_SIZE
        self.patterns = []
        cut = False
        for p_idx in range(last_pattern + 1):
            if self.pack_patterns:
                size = int.from_bytes(data[pos:pos + 2].ljust(2, b'\x00'), 'big')
                pos += 2
            else:
                size = 4 * _ROWS * n_channels
            chunk = data[pos:pos + size]
            pos += size
            if len(chunk) < size:
                cut = True
            pat = self._decode_pattern(n_channels, chunk)
            pat._digi_raw = bytes(chunk), self._pack_raw, _grid_keys(pat)
            self.patterns.append(pat)
        if cut:
            self.load_warnings.append("The file ends inside the patterns; the rest of them is empty.")

        seq = list(self._order_raw[:last_order + 1])
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = Pattern._from_cells(_ROWS, n_channels, Note, {})
            placeholder._unstored = True
            self.patterns.append(placeholder)
        self.pattern_seq = seq

        self.samples = [Sample() for _ in range(self.SAMPLES)]
        padding = _Padding(len(data))
        for idx, smp in enumerate(self.samples):
            name_raw = bytes(names[32 + 30 * idx:62 + 30 * idx])
            smp._digi_name_raw = name_raw
            smp.name = name_raw.split(b'\x00', 1)[0].decode('latin-1')
            smp._digi_volume, smp._digi_finetune = volumes[idx], finetunes[idx]
            smp.volume = min(volumes[idx], 64)
            smp.finetune = finetunes[idx] & 0x0F
            length = lengths[idx]
            kept = _frames_to_load(length, len(data) - pos, 1, padding)
            if kept < length:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx + 1}", length, kept))
            raw = data[pos:pos + kept]
            pos += length
            length = kept
            if len(raw) < length:
                if length:
                    self.load_warnings.append(f"Sample {idx + 1} is cut short by the end of the file; "
                                              "the missing part is silent.")
                raw += bytes(length - len(raw))
            smp.waveform = array.array('b', raw)
            smp.repeat_point, smp.repeat_len = _loop_played(loop_starts[idx], loop_lengths[idx], length)
            smp._digi_loop = (loop_starts[idx], loop_lengths[idx], smp.repeat_point, smp.repeat_len)
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist, self.songname = named
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    def _decode_pattern(self, n_ch: int, chunk: bytes) -> Pattern:
        cells: dict[int, dict[int, Note]] = {}
        if self.pack_patterns:
            mask = chunk[:64].ljust(64, b'\x00')
            pos = 64
            for row in range(_ROWS):
                bit = 0x80
                for ch in range(n_ch):
                    if mask[row] & bit:
                        cell = chunk[pos:pos + 4]
                        pos += 4
                        if len(cell) == 4:
                            cells.setdefault(ch, {})[row] = MODSong._decode_cell(cell)
                    bit >>= 1
        else:
            for ch in range(n_ch):
                for row in range(_ROWS):
                    at = 4 * (ch * _ROWS + row)
                    cell = chunk[at:at + 4]
                    if len(cell) == 4:
                        cells.setdefault(ch, {})[row] = MODSong._decode_cell(cell)
        # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
        return Pattern._from_cells(_ROWS, n_ch, Note, cells)

    # Saving --------------------------------------------------------------------

    def _encode_cell(self, note: Note, p_idx: int, row: int, ch: int) -> bytes:
        try:
            effect = self._canonical_effect(note.effect)
            period = self._canonical_note(note.period)
            self._check_cell_instrument(note.instrument_idx)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Pattern {p_idx}, row {row}, channel {ch}: {exc}") from None
        pd = MODSong.INV_PERIOD_TABLE[period] if period else 0
        command = int(effect[0], 16) if effect else 0
        param = int(effect[1:], 16) if effect else 0
        instrument = note.instrument_idx
        return bytes([(instrument & 0xF0) | (pd >> 8), pd & 0xFF, (instrument & 0x0F) << 4 | command, param])

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        n_ch = self.n_channels
        if pat.n_rows != _ROWS or pat.n_channels != n_ch:
            raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; "
                             f"DigiBooster patterns are 64 x {n_ch}.")
        raw = getattr(pat, '_digi_raw', None)
        if raw is not None and bool(raw[1]) == self.pack_patterns and \
                raw[2] == _grid_keys(pat):
            chunk = raw[0]   # unchanged: the stored bytes (periods and empty packed cells as written)
        elif self.pack_patterns:
            mask = bytearray(64)
            cells = bytearray()
            for row in range(_ROWS):
                for ch in range(n_ch):
                    encoded = self._encode_cell(pat.data[ch][row], p_idx, row, ch)
                    if any(encoded):
                        mask[row] |= 0x80 >> ch
                        cells += encoded
            chunk = bytes(mask + cells)
        else:
            chunk = b''.join(self._encode_cell(pat.data[ch][row], p_idx, row, ch)
                             for ch in range(n_ch) for row in range(_ROWS))
        if self.pack_patterns:
            if len(chunk) > 0xFFFF:
                raise ValueError(f"Pattern {p_idx} packs to {len(chunk)} bytes (at most 65535).")
            return len(chunk).to_bytes(2, 'big') + chunk
        return chunk

    def _sample_fields(self, smp: Sample, idx: int) -> tuple[int, int, int, int, int]:
        """``(length, loop_start, loop_length, volume, finetune)`` to store for one sample."""
        length = len(smp.waveform)
        if length > self.MAX_SAMPLE_BYTES:
            raise ValueError(f"Sample {idx} is {length} bytes long; DigiBooster samples hold at most 4 GB.")
        loop = getattr(smp, '_digi_loop', None)
        # The loop as loaded keeps its stored fields while they play as the sample's loop at its length
        # (one the loader dropped or cut stays so when the sample is lengthened).
        if loop is not None and _loop_played(loop[0], loop[1], length) == (smp.repeat_point, smp.repeat_len):
            loop_start, loop_length = loop[:2]
        elif smp.repeat_len > self._SAMPLE_LOOP_ABOVE and smp.repeat_point < length:
            _check_field(f"Sample {idx} loop start", smp.repeat_point, 0, length)
            _check_loop_end(f"Sample {idx}", smp.repeat_point, smp.repeat_len, length)
            loop_start, loop_length = smp.repeat_point, smp.repeat_len
        else:
            loop_start = loop_length = 0
        volume = getattr(smp, '_digi_volume', None)
        if volume is None or min(volume, 64) != smp.volume:
            volume = _saved_volume(f"Sample {idx}", smp.volume)
        finetune = getattr(smp, '_digi_finetune', None)
        if finetune is None or finetune & 0x0F != smp.finetune:   # the low nibble: -8..-1 are 8-15
            finetune = _check_field(f"Sample {idx} finetune", smp.finetune, 0, 15)
        return length, loop_start, loop_length, volume, finetune

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a DigiBooster 1.x module (patterns packed when ``pack_patterns``).

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        n_channels = self.n_channels
        if not 1 <= n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"DigiBooster files have 1-{self.MAX_CHANNELS} channels ({n_channels}).")
        seq = list(self.pattern_seq)
        if not 1 <= len(seq) <= 128:
            raise ValueError(f"DigiBooster order lists hold 1-128 entries ({len(seq)} given).")
        self._check_saved_orders(255)
        stored = self._stored_patterns()
        if not 1 <= len(stored) <= self.MAX_PATTERNS:
            raise ValueError(f"DigiBooster files hold 1-{self.MAX_PATTERNS} patterns ({len(stored)}).")
        raw_orders = self._order_raw
        orders = raw_orders if list(raw_orders[:len(seq)]) == seq else bytes(seq) + raw_orders[len(seq):]
        fields = [self._sample_fields(smp, idx) for idx, smp in enumerate(self.samples, start=1)]

        out = bytearray(_SIGNATURE)
        out += self.version_text.encode('latin-1', errors='replace')[:4].ljust(4, b' ')
        pack = (self._pack_raw or 1) if self.pack_patterns else 0
        out += bytes([self.version & 0xFF, n_channels, pack])
        out += self._header_unknown[:19].ljust(19, b'\x00')
        out += bytes([len(stored) - 1, len(seq) - 1])
        out += bytes(orders[:128]).ljust(128, b'\x00')
        for column in range(3):
            out += struct.pack('>31I', *(f[column] for f in fields))
        out += bytes(f[3] for f in fields) + bytes(f[4] for f in fields)

        song_name_raw = self._songname_raw
        if song_name_raw.split(b'\x00', 1)[0].decode('latin-1') != self.songname:
            song_name_raw = _encode_name(self.songname, 32)
        out += song_name_raw[:32].ljust(32, b'\x00')
        for smp in self.samples:
            name_raw = getattr(smp, '_digi_name_raw', None)
            if name_raw is None or name_raw.split(b'\x00', 1)[0].decode('latin-1') != smp.name:
                name_raw = _encode_name(smp.name, 30)
            out += name_raw[:30].ljust(30, b'\x00')

        for p_idx, pat in enumerate(stored):
            out += self._encode_pattern(pat, p_idx)
        for smp in self.samples:
            out += bytes(array.array('b', smp.waveform))
        return out
