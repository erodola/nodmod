"""Scream Tracker Music Interface Kit (STX) modules: load, edit, save, and time them.

STX is Scream Tracker 2 music in Scream Tracker 3's file layout, written by
STM2STX for the Music Interface Kit: 4 channels, up to 64 patterns of 64 rows,
S3M's packed patterns and sample headers, and Scream Tracker 2's commands and
timing. ``STXSong`` shares STM's cells, samples, editing API and timing (it is
not an :class:`STMSong`, nor an :class:`S3MSong`). What differs:

- ``Axy`` is always read as hex digits (as in Scream Tracker 2.21).
- Notes run from ``C-0`` to ``B-9``, volumes are stored only when set, and cells
  name samples 1-255 (files hold up to 96).
- Samples are S3M samples (8-bit; signed, as STX stores them). They are mono:
  STM2STX converts Scream Tracker 2 modules, whose samples are 8-bit mono, so a
  sample header marked stereo (S3M's flag 0x02) is refused on load, and a stereo
  sample on save (``load_sample`` mixes a stereo WAV down).
- Many STX files are named ``.stm``; ``load_song`` tells them apart by content.
"""

from __future__ import annotations

import copy
import struct
from typing import TypeVar, cast

from .s3msong import _S3MSampleHeaders, _ScreamTrackerSong
from .playback import RULES, cell_columns
from .stmsong import _ORDER_END, _ScreamTracker2Song
from ._song_util import _stored_text
from .types import FileSource, FileTarget, Pattern, S3MNote

__all__ = ['STXSong']

_HEADER_SIZE = 64
_SAMPLE_HEADER_SIZE = 80
_NEW_PATTERN_SIZE = 0x1A      # STM2STX 1.1 writes 0x1A where 1.0 wrote the first pattern's size
_MAX_PATTERN_BYTES = 0x840


def stx_header_problem(data: bytes, size: int | None = None) -> str | None:
    """Why ``data`` is not a valid STX module, or None if it is one.

    Checks the ``SCRM`` signature, the pattern size, the global volume, the
    pattern, sample and order counts, the header's fixed fields, the tracker
    name and that the file holds its tables. ``data`` may be only the start of
    a module of ``size`` bytes (default: all of it), holding its header.
    """
    if len(data) < _HEADER_SIZE or data[60:64] != b'SCRM':
        return "it has no SCRM signature at byte 60"
    (pattern_size, unknown1, pat_table, smp_table, chn_table, unknown2, global_volume, _, unknown3,
     n_patterns, n_samples, n_orders) = struct.unpack_from('<HHHHHIBBIHHH', data, 28)
    if (pattern_size < 64 and pattern_size != 0x1A) or pattern_size > _MAX_PATTERN_BYTES:
        return f"pattern size {pattern_size}"
    if global_volume > 64 and global_volume != 0x58:
        return f"global volume {global_volume} (at most 64)"
    if n_patterns > 64 or n_samples > 96 or (n_orders > 0x81 and n_orders != 0x101):
        return f"{n_patterns} patterns, {n_samples} samples, {n_orders} orders (at most 64, 96 and 129)"
    if unknown1 != 0 or unknown2 != 0 or unknown3 != 1:
        return "the header's fixed fields are not STX's (it may be an S3M file)"
    if any(c < 0x20 or c >= 0x7F for c in data[20:28]):
        return "the tracker name (bytes 20-27) is not printable text"
    needed = max((pat_table << 4) + 2 * n_patterns, (smp_table << 4) + 2 * n_samples,
                 (chn_table << 4) + 32 + 5 * n_orders)
    if (len(data) if size is None else size) < needed:
        return "the file ends inside its tables"
    return None


def _paragraphs(n_bytes: int) -> int:
    return -(-n_bytes // 16)



def _read_u16(data: bytes, pos: int) -> int:
    """A little-endian word, or 0 past the end of the data (a cut file reads as zeros)."""
    return struct.unpack_from('<H', data, pos)[0] if pos + 2 <= len(data) else 0

_STXSongT = TypeVar('_STXSongT', bound='STXSong')   # copy() returns the song's own class


class STXSong(_S3MSampleHeaders, _ScreamTracker2Song):
    """A Scream Tracker Music Interface Kit module (``.stx``). See the module docstring."""

    _FORMAT_NAME = 'STX'   # in error messages
    _TIMING_RULES = RULES['stm']   # Scream Tracker 2's rules (see STMSong._timing_setup)
    _played_rate = _ScreamTrackerSong._played_rate   # STX rates play as S3M ones (1024 Hz floor)
    _S3M_LOOP_RULES = True                 # and STX loops as S3M ones

    MAX_SAMPLES = 96
    _MONO_SAMPLES_REASON = "STM2STX converts Scream Tracker 2 modules, whose samples are 8-bit mono."
    _CELL_INSTRUMENT_MAX = 255
    _STORES_SAMPLE_FILENAME = True   # S3M's sample headers
    _NOTE_OCTAVES = (0, 9)

    def __init__(self) -> None:
        """Create an empty STX module: 4 channels, one pattern, speed 6 at 125 BPM."""
        super().__init__()
        self.sample_type = 1                  # STX sample data is signed (read by _S3MSampleHeaders)
        self.instrument_offsets: list[int] = []
        self._pattern_format = 1              # 0: each pattern starts with its size (STM2STX 1.0)
        self._pattern_size_raw = _NEW_PATTERN_SIZE
        self._header_unknown = bytes(6)
        self._channel_table = bytes(32)
        self._order_extra: list[bytes] = []   # the 4 bytes after each order, which players ignore
        self._n_sample_headers = 0

    def copy(self: _STXSongT) -> _STXSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    @property
    def file_extension(self) -> str:
        """File extension used when saving STX songs."""
        return 'stx'

    def _tracker_text(self) -> str:
        return f"STM2STX 1.{self._pattern_format}"

    _DIFF_SKIP = _ScreamTracker2Song._DIFF_SKIP | {'sample_type', 'instrument_offsets'}

    # Loading -------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load an STX module (whatever its file extension).

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = stx_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not an STX module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self._songname_raw = bytes(data[:20])     # saved as loaded while it reads as the name
        self.songname = self._decode_text(self._songname_raw)
        self.tracker_name = data[20:28].decode('latin-1')
        (self._pattern_size_raw, _, pat_table, smp_table, chn_table, _, self.global_volume, self.tempo_byte, _,
         n_patterns, n_samples, n_orders) = struct.unpack_from('<HHHHHIBBIHHH', data, 28)
        self._header_unknown = bytes(data[54:60])
        pattern_ptrs = struct.unpack_from(f'<{n_patterns}H', data, pat_table << 4)
        sample_ptrs = struct.unpack_from(f'<{n_samples}H', data, smp_table << 4)
        at = chn_table << 4
        self._channel_table = bytes(data[at:at + 32])
        entries = [bytes(data[at + 32 + 5 * i:at + 37 + 5 * i]) for i in range(n_orders)]
        self.order_list_raw = [entry[0] for entry in entries]
        self._order_extra = [entry[1:] for entry in entries]
        if any(order > 63 and order not in (_ORDER_END, 255) for order in self.order_list_raw):
            raise NotImplementedError("Not an STX module: the order list names patterns past 63.")
        seq = []
        for order in self.order_list_raw:
            if order in (_ORDER_END, 255):
                break
            seq.append(order)

        self.instrument_offsets = [ptr << 4 for ptr in sample_ptrs]
        self._load_pcm_instruments(data, self._module_label(fname, filename))
        self._n_sample_headers = n_samples
        for smp, offset in zip(self.samples, self.instrument_offsets):
            header = bytes(data[offset:offset + _SAMPLE_HEADER_SIZE])
            if smp.instrument_type == 1 and smp.sample_offset and struct.unpack_from('<I', header, 16)[0] != len(smp.waveform):
                continue    # loaded with fewer frames than its header claims (#305): its header is built anew
            smp._stx_header = (header, self._sample_key(smp))

        self._pattern_format = 1
        for p_idx, ptr in enumerate(pattern_ptrs):
            if ptr << 4 > len(data):      # a pattern past the end: not a usable file
                raise NotImplementedError(f"Not an STX module: pattern {p_idx} starts past the end of the file.")
        if pattern_ptrs and self._pattern_size_raw != _NEW_PATTERN_SIZE:
            if _read_u16(data, pattern_ptrs[0] << 4) == self._pattern_size_raw:
                self._pattern_format = 0
        self.patterns = []
        for p_idx, ptr in enumerate(pattern_ptrs):
            self.patterns.append(self._read_stx_pattern(data, ptr << 4, p_idx))
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = self._new_pattern()
            placeholder._unstored = True
            self.patterns.append(placeholder)
        if not self.patterns:
            self.patterns.append(self._new_pattern())
        self.pattern_seq = seq
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    @staticmethod
    def _sample_key(smp) -> tuple:
        """What a sample header holds, as nodmod reads it (a stored header is kept while this stays the same)."""
        return (smp.name, smp.filename, smp.volume, smp.c2spd, smp.repeat_point, smp.repeat_len, len(smp.waveform),
                smp.instrument_type, smp.flags, smp.is_16bit, smp.is_stereo)

    def _sample_header(self, smp, para: int) -> bytes:
        stored = getattr(smp, '_stx_header', None)
        if stored is None or stored[1] != self._sample_key(smp):
            return self._build_instrument_header(smp, para)
        header = bytearray(stored[0])
        if smp.instrument_type == 1:
            header[13] = (para >> 16) & 0xFF
            struct.pack_into('<H', header, 14, para & 0xFFFF)
        return bytes(header)

    @staticmethod
    def _cell_key(cell: S3MNote) -> tuple:
        return cell.period, cell.instrument_idx, cell.volume, cell.effect

    def _grid_keys(self, pat: Pattern) -> tuple:
        """Every cell's key, channel by channel (from the stored cells while the grid is not built)."""
        columns = cast('list[list[S3MNote]]', cell_columns(pat, S3MNote()))
        return tuple(self._cell_key(c) for column in columns for c in column)

    def _read_stx_pattern(self, data: bytes, start: int, p_idx: int) -> Pattern:
        """Decode one packed pattern (channels past 3 are ignored)."""
        cells: dict[int, dict[int, S3MNote]] = {}
        # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
        pat = Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, cells)
        pos = start
        if self._pattern_format == 0:
            if _read_u16(data, pos) > _MAX_PATTERN_BYTES:
                raise NotImplementedError(f"Not an STX module: pattern {p_idx} is too large.")
            pos += 2
        row = 0
        end = len(data)
        while row < 64:
            if pos >= end:
                self.load_warnings.append(f"The file ends inside pattern {p_idx}; the rest of it is empty.")
                pat._stx_raw = None           # incomplete: saved packed again, with its 64 rows
                return pat
            info = data[pos]
            pos += 1
            if info == 0:
                row += 1
                continue
            if pos + 2 * bool(info & 0x20) + bool(info & 0x40) + 2 * bool(info & 0x80) > end:
                self.load_warnings.append(f"The file ends inside pattern {p_idx}; the rest of it is empty.")
                pat._stx_raw = None
                return pat
            channel = info & 0x1F
            cell = cells.setdefault(channel, {}).setdefault(row, S3MNote()) if channel < 4 else S3MNote()
            if info & 0x20:
                note, instrument = data[pos:pos + 2]
                pos += 2
                if note < 0xF0 or note == 0xFE:
                    cell.period = self._decode_note_value(note)
                elif note == 0xFF:
                    cell.period = ''
                cell.instrument_idx = instrument
            if info & 0x40:
                cell.volume = min(data[pos], 64)
                pos += 1
            if info & 0x80:
                command, param = data[pos:pos + 2]
                pos += 2
                command &= 0x0F                   # only the low four bits name the command
                cell.effect = f"{self._EFFECT_LETTERS[command - 1]}{param:02X}" if command else ''
        pat._stx_raw = (bytes(data[start:pos]), self._grid_keys(pat))
        return pat

    # Saving --------------------------------------------------------------------

    def _encode_stx_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        if pat.n_rows != 64 or pat.n_channels != 4:
            raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; STX patterns are 64 x 4.")
        raw = getattr(pat, '_stx_raw', None)
        if raw is not None and raw[1] == self._grid_keys(pat):
            return raw[0]   # unchanged: the stored bytes (cells on channels past 3 included)
        out = bytearray()
        for row in range(64):
            for ch in range(4):
                cell = pat.data[ch][row]
                where = f"Pattern {p_idx}, row {row}, channel {ch}"
                what = ch
                has_note = cell.period != '' or cell.instrument_idx != 0
                has_volume = 0 <= cell.volume <= 64
                if has_note:
                    what |= 0x20
                if has_volume:
                    what |= 0x40
                if cell.effect:
                    what |= 0x80
                if what == ch:
                    continue
                out.append(what)
                if has_note:
                    try:
                        note = self._encode_note_value(cell.period)
                    except ValueError as exc:
                        raise ValueError(f"{where}: {exc}") from None
                    if not 0 <= cell.instrument_idx <= 255:
                        raise ValueError(f"{where}: sample {cell.instrument_idx} (STX: 1-255).")
                    out += bytes([note, cell.instrument_idx])
                if has_volume:
                    out.append(cell.volume)
                if cell.effect:
                    command = self._EFFECT_LETTERS.find(cell.effect[0]) + 1
                    if command == 0 or len(cell.effect) != 3:
                        raise ValueError(f"{where}: effect {cell.effect!r} (STX: A-O).")
                    out += bytes([command, int(cell.effect[1:], 16)])
            out.append(0)
        if self._pattern_format == 0:
            return struct.pack('<H', len(out) + 2) + bytes(out)
        return bytes(out)

    def _orders_for_save(self) -> list[int]:
        seq = list(self.pattern_seq)
        self._check_saved_orders(self.MAX_PATTERNS - 1)
        if len(seq) + 1 > 0x81:
            raise ValueError(f"Pattern sequence too long ({len(seq)}): STX files hold at most 128 orders.")
        raw = list(self.order_list_raw)
        stop = next((i for i, order in enumerate(raw) if order in (_ORDER_END, 255)), len(raw))
        if raw[:stop] != seq or stop == len(raw):
            raw = seq + [255] + raw[stop + 1:] if raw[:stop] == seq else seq + [255]
        return raw[:0x81]   # the entries after the end marker are kept (a Bxx may jump there)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as an STX module (in STM2STX's layout: tables, sample headers, patterns, sample data).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        orders = self._orders_for_save()
        n_patterns = self._stored_pattern_count()
        if n_patterns > self.MAX_PATTERNS:
            raise ValueError(f"STX files hold at most {self.MAX_PATTERNS} patterns ({n_patterns} stored).")
        n_samples = max([self._n_sample_headers] + [idx + 1 for idx, smp in enumerate(self.samples)
                                                    if self._sample_slot_used(smp)])
        for idx, smp in enumerate(self.samples[:n_samples], start=1):
            if len(smp.waveform) and (smp.is_16bit or getattr(smp.waveform, 'typecode', 'b') != 'b'):
                raise ValueError(f"Sample {idx} is 16-bit; STX samples are 8-bit "
                                 "(convert it, for example with set_sample_pcm(..., sample_width=1)).")
            self._check_stereo_for_save(smp, idx)
        patterns = [self._encode_stx_pattern(self.patterns[p], p) for p in range(n_patterns)]
        if self._pattern_format == 0 and patterns:
            pattern_size = struct.unpack_from('<H', patterns[0])[0]
        else:
            pattern_size = self._pattern_size_raw
            if pattern_size != _NEW_PATTERN_SIZE and patterns and patterns[0][:2] == struct.pack('<H', pattern_size):
                pattern_size = _NEW_PATTERN_SIZE   # would be read as an old-format file
        extra = list(self._order_extra[:len(orders)])
        extra += [extra[-1] if extra else bytes(4)] * (len(orders) - len(extra))

        pat_table = _HEADER_SIZE >> 4
        smp_table = pat_table + _paragraphs(2 * n_patterns)
        chn_table = smp_table + _paragraphs(2 * n_samples)
        out = bytearray(chn_table << 4)
        out += self._channel_table[:32].ljust(32, b'\x00')
        for order, tail in zip(orders, extra):
            out += bytes([order]) + tail
        out += bytes(-len(out) % 16)

        headers_at = len(out)
        out += bytes(_SAMPLE_HEADER_SIZE * n_samples)
        end = len(out)
        pattern_ptrs = []
        for block in patterns:
            pattern_ptrs.append(len(out) >> 4)
            out += block
            end = len(out)
            out += bytes(-len(out) % 16)
        if pattern_ptrs and pattern_ptrs[-1] > 0xFFFF:
            raise ValueError("The patterns end past 1 MB: STX pattern pointers cannot reach them.")
        for idx, smp in enumerate(self.samples[:n_samples]):
            data = self._encode_sample_data(smp, idx + 1) if len(smp.waveform) else b''
            para = 0
            if data:
                para = len(out) >> 4
                out += data
                end = len(out)
                out += bytes(-len(out) % 16)
            header = self._sample_header(smp, para)
            out[headers_at + idx * _SAMPLE_HEADER_SIZE:headers_at + (idx + 1) * _SAMPLE_HEADER_SIZE] = header

        out[:20] = _stored_text(getattr(self, '_songname_raw', None), self.songname, 20)
        out[20:28] = self.tracker_name.encode('latin-1', errors='replace')[:8].ljust(8, b' ')
        struct.pack_into('<HHHHHIBBIHHH', out, 28, pattern_size, 0, pat_table, smp_table, chn_table, 0,
                         self.global_volume & 0xFF, self.tempo_byte & 0xFF, 1, n_patterns, n_samples, len(orders))
        out[54:60] = self._header_unknown[:6].ljust(6, b'\x00')
        out[60:64] = b'SCRM'
        del out[max(end, _HEADER_SIZE):]   # no padding after the last block
        struct.pack_into(f'<{n_patterns}H', out, pat_table << 4, *pattern_ptrs)
        struct.pack_into(f'<{n_samples}H', out, smp_table << 4,
                         *[(headers_at >> 4) + 5 * idx for idx in range(n_samples)])
        return out
