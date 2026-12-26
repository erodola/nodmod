"""Oktalyzer modules (``.okt``, ``.okta``): load, edit, save, and time them.

Oktalyzer (Amiga, 1990) plays 4 hardware channels, each of which can be split
into two mixed channels (4-8 channels in all), with 36 8-bit samples, patterns
of 1-128 rows and a fixed tempo (125 BPM; ``S`` sets the speed). ``OKTSong``
shares MOD's cells, samples and editing API (not ``MODSong`` itself: MOD's format
tag, Soundtracker support and restart position are MOD's own). What differs:

- Notes run from ``C-4`` to ``B-6`` (Oktalyzer's 1-36), with a sample (1-36);
  there are no notes without a sample.
- Effects are a character ``0``-``V`` (Oktalyzer's command numbers 0-31 in base
  32) and a byte: ``1`` / ``2`` portamento (pitch up / down), ``A`` / ``B`` / ``C``
  arpeggios, ``D`` / ``U`` note slides down / up and ``L`` / ``H`` their
  once-per-row versions, ``F`` Amiga filter, ``P`` position jump, ``R`` release,
  ``S`` speed (``S01``-``S1F``) and ``V`` volume (``V00``-``V40``; ``V4x`` /
  ``V5x`` slide down / up, ``V6x`` / ``V7x`` fine slides). There is no tempo,
  pattern-break, loop or delay command.
- ``channel_split`` (4 values) says which hardware channels are split; see
  :meth:`OKTSong.set_channel_split`. Samples have a ``sample_type``: 0 for split
  channels, 1 for unsplit ones, 2 for both (a note whose sample does
  not suit its channel is silent).
"""

from __future__ import annotations

import array
import copy
import struct
from typing import Any, Iterator, TypeVar

from .modsong import _ProTrackerSong, _encode_name
from .playback import ORDER_SKIP, RULES, TimingSetup, cell_columns, row_cells
from . import scaling as _scaling
from ._effect_helpers import _effect_helper
from .song import Song, _PlaceholderPatterns, _check_field, _check_loop_end, _index, _saved_volume
from .types import FileSource, FileTarget, Note, Pattern, Sample

__all__ = ['OKTSong']

_MAGIC = b'OKTASONG'
_COMMANDS = '0123456789ABCDEFGHIJKLMNOPQRSTUV'
_MAX_ROWS = 1024           # patterns are read with up to 1024 rows; Oktalyzer writes at most 128
_DEFAULT_SPEED = 6
_TEMPO = 125


# The chunks of an Oktalyzer module. The chunks are read up to the first header holding another ID (or the end
# of the file): what follows is not part of the module (#345), and a file of trailing bytes (zeros, say) is not
# read as countless chunks.
CHUNK_IDS = frozenset({b'CMOD', b'SAMP', b'SPEE', b'SLEN', b'PLEN', b'PATT', b'PBOD', b'SBOD'})


def _chunk_headers(data: bytes) -> Iterator[tuple[bytes, int, int]]:
    """``(id, offset of the payload, stored length)`` of each chunk of ``data`` (see ``CHUNK_IDS``)."""
    pos = 8
    while pos + 8 <= len(data):
        cid = bytes(data[pos:pos + 4])
        if cid not in CHUNK_IDS:
            return
        size = struct.unpack_from('>I', data, pos + 4)[0]
        yield cid, pos + 8, size
        pos += 8 + size


def okt_channel_split(data: bytes) -> tuple[int, ...] | None:
    """The 4 split flags of the file's ``CMOD`` chunk, or None if it has none."""
    for cid, at, size in _chunk_headers(data):
        if cid == b'CMOD' and size >= 8 and at + 8 <= len(data):
            return struct.unpack_from('>4H', data, at)
    return None


def okt_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid Oktalyzer module (None if it is)."""
    if data[:8] != _MAGIC:
        return "it does not start with 'OKTASONG'"
    if okt_channel_split(data) is None:
        return "it has no channel setup (CMOD chunk)"
    return None


def _note_name(note: int) -> str:
    """The name of Oktalyzer note 1-36 (1 = ``C-4``)."""
    return f"{Song.PERIOD_SEQ[(note - 1) % 12]}{(note - 1) // 12 + 4}"


def _note_number(name: str) -> int:
    return Song.PERIOD_SEQ.index(name[:2]) + 12 * (int(name[2]) - 4) + 1


def _decode_cell(raw: bytes | bytearray) -> tuple[str, int, str]:
    """``(note, sample, effect)`` of a stored 4-byte cell."""
    note, instrument, command, param = raw
    if 1 <= note <= 36:
        period, sample = _note_name(note), instrument + 1
        if sample > 36:
            sample = 0
    else:
        period, sample = '', 0
    effect = '' if command == 0 and param == 0 else (f"{_COMMANDS[command]}{param:02X}" if command < 32 else '')
    return period, sample, effect


_OKTSongT = TypeVar('_OKTSongT', bound='OKTSong')   # copy() returns the song's own class


class OKTSong(_PlaceholderPatterns, _ProTrackerSong[Note]):
    """An Oktalyzer module (``.okt``). See the module docstring for how it differs from MOD."""

    _FORMAT_NAME = 'Oktalyzer'   # in error messages
    _SAMPLE_FILE_LOOP_WORDS = True

    _NOTE_OCTAVES = (4, 6)
    _EFFECT_LETTERS = _COMMANDS
    _EFFECT_EXAMPLE = 'S06'
    _CELL_INSTRUMENT_MAX = 36
    SAMPLES = 36
    MAX_CHANNELS = 8
    MAX_PATTERNS = 256
    _VOLUMES = _scaling._OKTVolumes
    _MAX_PATTERNS = 0xFE    # patterns orders can name (0-253); a file can store more
    MAX_SAMPLE_BYTES = 0xFFFFFFFE
    GLOBAL_EFFECTS = frozenset({'P', 'S'})

    def __init__(self) -> None:
        """Create an empty Oktalyzer module: 4 unsplit channels, one 64-row pattern, speed 6."""
        super().__init__()
        self.samples = [self._new_sample() for _ in range(self.SAMPLES)]
        self.channel_split = [0, 0, 0, 0]
        self.initial_speed = _DEFAULT_SPEED
        self._order_raw = bytes(128)
        self._n_orders_raw: int | None = None
        self._n_patterns_raw: int | None = None
        self._okt_ready = True

    @property
    def songname(self) -> str:
        """Oktalyzer files store no title: always empty."""
        return ''

    @songname.setter
    def songname(self, name: str) -> None:
        if name and self.__dict__.get('_okt_ready'):
            raise ValueError("Oktalyzer files store no song title.")

    @staticmethod
    def _new_sample() -> Sample:
        smp = Sample()
        smp.sample_type = 2
        return smp

    @property
    def file_extension(self) -> str:
        """File extension used when saving Oktalyzer songs."""
        return 'okt'

    def _tracker_text(self) -> str:
        return 'Oktalyzer'

    def copy(self: _OKTSongT) -> _OKTSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Speed and tempo ---------------------------------------------------------------

    @property
    def default_speed(self) -> int:
        """Ticks per row at the start of the song (the ``SPEE`` chunk)."""
        return self.initial_speed

    @default_speed.setter
    def default_speed(self, value: int) -> None:
        self.set_default_speed(value)

    @property
    def default_tempo(self) -> int:
        """Oktalyzer plays at a fixed tempo: 125 BPM."""
        return _TEMPO

    def set_default_speed(self, speed: int) -> None:
        """Set the ticks per row the song starts with (1-255)."""
        speed = self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed

    def set_default_tempo(self, bpm: int) -> None:
        raise NotImplementedError("Oktalyzer plays at a fixed tempo (125 BPM); only the speed changes.")

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """Oktalyzer has no tempo command: refused."""
        raise NotImplementedError("Oktalyzer plays at a fixed tempo (125 BPM); Sxx sets the speed (set_speed).")

    set_bpm = set_tempo

    @_effect_helper
    def set_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the volume up (positive, ``V5x``) or down (negative, ``V4x``) on every tick but the first."""
        return self._write_up_down(sequence_idx, channel, row, slide, 'volume_slide_up', 'volume_slide_down',
                                   "volume slide", 15, if_occupied=if_occupied)

    def scale_tempo(self, factor: float) -> list[str]:
        raise NotImplementedError("Oktalyzer plays at a fixed tempo, and speeds are whole ticks per row: "
                                  "they cannot be multiplied by a factor.")

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """Oktalyzer has no tempo command: always None."""
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """The speed an ``Sxx`` effect sets (``S01``-``S1F``), or ``None``."""
        command, value = Song._letter_effect(note_or_effect)
        return value if command == 'S' and value and value < 0x20 else None

    # Channels (Oktalyzer files store no restart position: the song restarts at order 0) ---

    def add_channel(self, count: int = 1) -> None:
        raise NotImplementedError("Oktalyzer channels come from splitting its 4 hardware channels: "
                                  "use set_channel_split.")

    def remove_channel(self, channel: int) -> None:
        raise NotImplementedError("Oktalyzer channels come from splitting its 4 hardware channels: "
                                  "use set_channel_split.")

    def set_n_channels(self, n: int) -> None:
        if n != self.n_channels:
            raise NotImplementedError("Oktalyzer channels come from splitting its 4 hardware channels: "
                                      "use set_channel_split.")

    def set_channel_split(self, hardware_channel: int, split: bool) -> None:
        """Split hardware channel 0-3 into two channels, or join them back.

        Splitting adds an empty channel after the hardware channel's first one;
        joining removes the second, which must be empty in every pattern.
        """
        hardware_channel = _index('hardware channel', hardware_channel)   # TypeError for a bool or a non-int
        if not 0 <= hardware_channel < 4:
            raise IndexError(f"Invalid hardware channel {hardware_channel} (expected 0-3).")
        first = hardware_channel + sum(1 for c in self.channel_split[:hardware_channel] if c)
        if bool(split) == bool(self.channel_split[hardware_channel]):
            return
        if split:
            for pat in self.patterns:
                pat.data.insert(first + 1, [Note() for _ in range(pat.n_rows)])
                pat.n_channels += 1
            self._n_channels += 1
            self._channel_inserted(first + 1)
            self.channel_split[hardware_channel] = 1
        else:
            if any(not cell.is_empty() for pat in self.patterns for cell in pat.data[first + 1]):
                raise ValueError(f"Channel {first + 1} is not empty: clear it before joining the hardware channel.")
            for pat in self.patterns:
                pat.data.pop(first + 1)
                pat.n_channels -= 1
            self._channel_removed(first + 1)
            self._n_channels -= 1
            self.channel_split[hardware_channel] = 0
        self._on_mutation()

    def is_split_channel(self, channel: int) -> bool:
        """Whether a channel is one of the two halves of a split hardware channel."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for split in self.channel_split:
            width = 2 if split else 1
            if channel < width:
                return bool(split)
            channel -= width
        return False

    # Patterns -------------------------------------------------------------------------

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Resize a sequence pattern to 1-128 rows (Oktalyzer's limit), truncating or extending with empty cells."""
        n_rows = self._check_range("row count", n_rows, 1, 128)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows != pat.n_rows:       # (a resize to the rows it has changes nothing: the grid is not built)
            for c in range(pat.n_channels):
                if n_rows < pat.n_rows:
                    pat.data[c] = pat.data[c][:n_rows]
                else:
                    pat.data[c].extend(Note() for _ in range(n_rows - pat.n_rows))
            pat.n_rows = n_rows
            self._own_pattern(pat)     # a resized placeholder is saved (and played), with its rows
        self._on_mutation()

    def _pcm_set(self, target: Sample) -> None:
        self._fit_loop(target)

    def _sample_replaced(self, target: Sample) -> None:
        self._fit_loop(target)

    @staticmethod
    def _fit_loop(smp: Sample) -> None:
        """A loop cut by new data, made one Oktalyzer stores: whole words (else none)."""
        smp.repeat_len -= smp.repeat_len % 2
        if smp.repeat_len <= 0 or smp.repeat_point % 2:
            smp.repeat_point, smp.repeat_len = 0, 0

    def _check_loop_points(self, start: int, length: int) -> None:
        if start % 2 or length % 2:
            raise ValueError(f"Loop ({start}, {length}) is not in whole words: Oktalyzer loop points are even.")

    def _stored_patterns(self) -> list[Pattern]:
        return self.patterns[:self._stored_pattern_count()]

    # Samples -----------------------------------------------------------------------

    def set_note(self, sequence_idx: int, channel: int, row: int, sample_idx: int, period: str,
                 effect: str | None = None):
        """Write a note (see :meth:`Song.set_note`). An Oktalyzer note always has a sample (1-36), and a
        sample number is stored only with a note: ``period=''`` with ``sample_idx=0`` clears the note."""
        text = self._canonical_note(period)
        if text and not sample_idx:
            raise ValueError("An Oktalyzer note needs a sample number (1-36).")
        if sample_idx and not text:
            raise ValueError("An Oktalyzer cell holds a sample number only with a note.")
        super().set_note(sequence_idx, channel, row, sample_idx, period, effect)

    def _update_n_actual_samples(self) -> None:
        for smp in self.samples:    # a sample put in by the shared MOD code plays on any channel (type 2)
            if not hasattr(smp, 'sample_type'):
                smp.sample_type = 2
            if len(smp.waveform) % 2 and self._stored_body(smp) is None:
                smp.waveform.append(0)  # Oktalyzer samples are whole words: an odd last byte is padded with 0
        super()._update_n_actual_samples()

    def set_sample_type(self, sample_idx: int, sample_type: int) -> None:
        """Set which channels a sample plays on: 0 split, 1 unsplit, 2 both."""
        sample_type = self._check_range("sample type", sample_type, 0, 2)
        self.get_sample(sample_idx).sample_type = sample_type

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        raise NotImplementedError("Oktalyzer samples have no finetune.")

    # Timing --------------------------------------------------------------------------

    _TIMING_RULES = RULES['mtm']

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation.

        Speed from the ``SPEE`` chunk and ``S01``-``S1F``, position jumps
        ``Pxx``, a fixed tempo of 125; orders naming a pattern the file does not
        store are skipped.
        """
        n_stored = len(self._stored_patterns())
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            for channel, cell in row_cells(pat, row):
                effect = cell.effect
                if len(effect) != 3:
                    continue
                if effect[0] == 'S':
                    param = int(effect[1:], 16)
                    if param < 0x20:
                        out.append((channel, 'F', param))
                elif effect[0] == 'P':
                    out.append((channel, 'B', int(effect[1:], 16)))
            return out

        return TimingSetup(rules=self._timing_rules(), orders=self._played_orders(), patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=self.initial_speed, tempo=_TEMPO, restart=0)

    def _played_orders(self) -> list[int]:
        orders: list[int] = []
        if not self.pattern_seq:
            return orders           # nothing plays (saving such a song is refused)
        n_orders, raw = self._orders_for_save()
        for order in raw[:n_orders]:
            if order == 0xFF:
                break
            orders.append(ORDER_SKIP if order == 0xFE else order)
        return orders

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load an Oktalyzer module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded).
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = okt_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not an Oktalyzer module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        chunks: dict[bytes, list[bytes]] = {}
        end = 8
        for cid, at, size in _chunk_headers(data):
            body = data[at:at + size]
            end = at + size
            if len(body) < size:
                self.load_warnings.append(f"The file ends inside a {cid.decode('latin-1')} chunk.")
            chunks.setdefault(cid, []).append(bytes(body))
        if end + 8 <= len(data):
            self.load_warnings.append(f"The {len(data) - end} bytes after the last chunk start with no Oktalyzer "
                                      "chunk ID; they are ignored.")

        self.channel_split = list(struct.unpack_from('>4H', chunks[b'CMOD'][0]))
        self._n_channels = n_channels = 4 + sum(1 for c in self.channel_split if c)
        speed = chunks.get(b'SPEE', [b''])[0]
        self.initial_speed = min(max(struct.unpack_from('>H', speed)[0], 1), 255) if len(speed) >= 2 else _DEFAULT_SPEED
        self._speed_raw = speed
        slen, plen = chunks.get(b'SLEN', [b''])[0], chunks.get(b'PLEN', [b''])[0]
        self._n_patterns_raw = struct.unpack_from('>H', slen)[0] if len(slen) >= 2 else None
        self._n_orders_raw = n_orders = struct.unpack_from('>H', plen)[0] if len(plen) >= 2 else 0
        self._order_raw = chunks.get(b'PATT', [b''])[0]
        seq = []
        for order in self._order_raw[:n_orders]:
            if order == 0xFF:
                break
            if order != 0xFE:
                seq.append(order)

        self.patterns = []
        for body in chunks.get(b'PBOD', [])[:256]:
            if len(body) < 2:
                pat = Pattern._from_cells(64, n_channels, Note, {})
                pat._okt_raw = None
            else:
                n_rows = min(max(struct.unpack_from('>H', body)[0], 1), _MAX_ROWS)
                cells = body[2:2 + 4 * n_rows * n_channels].ljust(4 * n_rows * n_channels, b'\x00')
                notes: dict[int, dict[int, Note]] = {}
                for row in range(n_rows):
                    for ch in range(n_channels):
                        at = 4 * (row * n_channels + ch)
                        period, sample, effect = _decode_cell(cells[at:at + 4])
                        if period or effect:
                            notes.setdefault(ch, {})[row] = Note(sample, period, effect)
                # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
                pat = Pattern._from_cells(n_rows, n_channels, Note, notes)
                pat._okt_raw = (bytes(body[:2]), cells)
            self.patterns.append(pat)
        while len(self.patterns) <= max(seq, default=-1):
            placeholder = Pattern._from_cells(64, n_channels, Note, {})
            placeholder._unstored = True
            self.patterns.append(placeholder)
        if not self.patterns:
            self.patterns.append(Pattern._from_cells(64, n_channels, Note, {}))
        self.pattern_seq = seq

        samp = chunks.get(b'SAMP', [b''])[0]
        self._n_sample_headers = min(len(samp) // 32, 36)
        bodies = [b for b in chunks.get(b'SBOD', []) if b]
        self.samples = [self._new_sample() for _ in range(self.SAMPLES)]
        for idx in range(self._n_sample_headers):
            header = samp[32 * idx:32 * idx + 32]
            smp = self.samples[idx]
            smp._okt_name_raw = bytes(header[:20])
            smp.name = header[:20].split(b'\x00', 1)[0].decode('latin-1')
            length, loop_start, loop_length, volume, sample_type = struct.unpack_from('>IHHHH', header, 20)
            smp._okt_header = (length, loop_start, loop_length, volume)
            smp.volume = min(volume, 64)
            smp.sample_type = sample_type
            n = length & ~1
            if n and bodies:
                body = bodies.pop(0)
                if len(body) < n:
                    self.load_warnings.append(f"Sample {idx + 1} has less data than its length; it is shortened.")
                smp.waveform = array.array('b', body[:n])
                smp._okt_body = body
            elif n:
                self.load_warnings.append(f"Sample {idx + 1} has no data in the file; it is empty.")
            smp.repeat_point, smp.repeat_len = self._loop_played(loop_start, loop_length, len(smp.waveform))
            smp._okt_loop = (smp.repeat_point, smp.repeat_len)
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist = named[0]   # Oktalyzer stores no title
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    # Saving ---------------------------------------------------------------------------

    def _fixed_order_count(self) -> int:
        return self._n_orders_raw or 0

    def _orders_for_save(self) -> tuple[int, bytes]:
        """``(number of orders, 128-byte order list)``: the loaded ones when the sequence is unchanged."""
        seq = list(self.pattern_seq)
        if not 1 <= len(seq) <= 128:
            raise ValueError(f"Oktalyzer order lists hold 1-128 entries ({len(seq)} given).")
        self._check_saved_orders(0xFD)
        raw = self._order_raw
        n = self._n_orders_raw
        if n is not None and self._normalized(raw[:n]) == seq:
            return n, bytes(raw).ljust(128, b'\x00')
        return len(seq), bytes(seq) + bytes(raw[len(seq):128]).ljust(128 - len(seq), b'\x00')

    @staticmethod
    def _normalized(raw: bytes) -> list[int]:
        out = []
        for order in raw:
            if order == 0xFF:
                break
            if order != 0xFE:
                out.append(order)
        return out

    def _encode_cell(self, note: Note, p_idx: int, row: int, ch: int) -> bytes:
        where = f"Pattern {p_idx}, row {row}, channel {ch}"
        try:
            effect = self._canonical_effect(note.effect)
            period = self._canonical_note(note.period)
            self._check_cell_instrument(note.instrument_idx)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}: {exc}") from None
        number = sample = 0
        if period:
            number = _note_number(period)
            if not 1 <= number <= 36:
                raise ValueError(f"{where}: note {period} is outside Oktalyzer's range C-4 to B-6.")
            if not note.instrument_idx:
                raise ValueError(f"{where}: an Oktalyzer note needs a sample number (1-36).")
            sample = note.instrument_idx - 1
        elif note.instrument_idx:
            raise ValueError(f"{where}: sample {note.instrument_idx} without a note (Oktalyzer stores a sample "
                             "number only with a note).")
        command = _COMMANDS.index(effect[0]) if effect else 0
        param = int(effect[1:], 16) if effect else 0
        return bytes([number, sample, command, param])

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        n_ch = self.n_channels
        if pat.n_channels != n_ch:
            raise ValueError(f"Pattern {p_idx} has {pat.n_channels} channels (the song has {n_ch}).")
        if not 1 <= pat.n_rows <= _MAX_ROWS:
            raise ValueError(f"Pattern {p_idx} has {pat.n_rows} rows (Oktalyzer: 1-128).")
        raw = getattr(pat, '_okt_raw', None)
        if raw is not None and struct.unpack('>H', raw[0])[0] != pat.n_rows:
            raw = None
        out = bytearray(raw[0] if raw is not None else struct.pack('>H', pat.n_rows))
        data = cell_columns(pat, Note())     # (the grid is not built)
        for row in range(pat.n_rows):
            for ch in range(n_ch):
                note = data[ch][row]
                if raw is not None:
                    at = 4 * (row * n_ch + ch)
                    stored = raw[1][at:at + 4]
                    if len(stored) == 4 and _decode_cell(stored) == (note.period, note.instrument_idx, note.effect):
                        out += stored   # unchanged: keep the ignored bits
                        continue
                out += self._encode_cell(note, p_idx, row, ch)
        return bytes(out)

    @staticmethod
    def _stored_body(smp: Sample) -> bytes | None:
        """The loaded ``SBOD`` chunk, while the sample data is what it held (bytes past the length included)."""
        body = getattr(smp, '_okt_body', None)
        header = getattr(smp, '_okt_header', None)
        if body is None or header is None:
            return None
        length = min(header[0] & ~1, len(body))
        if len(smp.waveform) != length or bytes(array.array('b', smp.waveform)) != body[:length]:
            return None
        return body

    @staticmethod
    def _chunk(cid: bytes, body: bytes) -> bytes:
        return cid + struct.pack('>I', len(body)) + body

    @staticmethod
    def _loop_played(loop_start: int, loop_length: int, length: int) -> tuple[int, int]:
        """``(repeat_point, repeat_len)`` played for stored loop fields (in words) in a sample of ``length``
        bytes: ``(0, 0)`` for a loop of 1 word or less, or one past the sample's end."""
        if loop_length * 2 > 2 and loop_start * 2 + loop_length * 2 <= length:
            return loop_start * 2, loop_length * 2
        return 0, 0

    def _sample_header(self, smp: Sample, idx: int) -> bytes:
        length = len(smp.waveform)
        if length > self.MAX_SAMPLE_BYTES:
            raise ValueError(f"Sample {idx} is {length} bytes long (Oktalyzer: at most 4 GB).")
        header: Any = getattr(smp, '_okt_header', None)   # the header fields as loaded
        stored = self._stored_body(smp)
        if length % 2 and stored is None:
            raise ValueError(f"Sample {idx} has an odd length ({length} bytes); Oktalyzer samples are whole words.")
        name_raw = getattr(smp, '_okt_name_raw', None)
        if name_raw is None or name_raw.split(b'\x00', 1)[0].decode('latin-1') != smp.name:
            name_raw = _encode_name(smp.name, 20)
        raw_length = header[0] if stored is not None else length
        # The loop as loaded keeps its stored fields while they play as the sample's loop at its length
        # (one the loader dropped stays dropped when the sample is lengthened).
        if header is not None and self._loop_played(header[1], header[2], length) == (smp.repeat_point, smp.repeat_len):
            loop_start, loop_length = header[1:3]
        elif smp.repeat_len > 2 and smp.repeat_point < length:   # a loop starting at or past the end is none
            _check_field(f"Sample {idx} loop start", smp.repeat_point, 0, length)
            _check_loop_end(f"Sample {idx}", smp.repeat_point, smp.repeat_len, length)
            if smp.repeat_point % 2 or smp.repeat_len % 2:
                raise ValueError(f"Sample {idx} loop ({smp.repeat_point}, {smp.repeat_len}) is not in whole words.")
            loop_start, loop_length = smp.repeat_point // 2, smp.repeat_len // 2
            if loop_start > 0xFFFF or loop_length > 0xFFFF:
                raise ValueError(f"Sample {idx} loop does not fit an Oktalyzer header (at most 131070 bytes).")
        else:
            loop_start = loop_length = 0
        volume = (header[3] if header is not None and min(header[3], 64) == smp.volume
                  else _saved_volume(f"Sample {idx}", smp.volume))
        sample_type = getattr(smp, 'sample_type', 2)
        if not 0 <= sample_type <= 0xFFFF:
            raise ValueError(f"Sample {idx} type {sample_type} (Oktalyzer: 0-2).")
        return name_raw[:20].ljust(20, b'\x00') + struct.pack('>IHHHH', raw_length, loop_start, loop_length,
                                                              volume, sample_type)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as an Oktalyzer module.

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        if len(self.channel_split) != 4 or self.n_channels != 4 + sum(1 for c in self.channel_split if c):
            raise ValueError("channel_split does not match the channel count (use set_channel_split).")
        n_orders, orders = self._orders_for_save()
        stored = self._stored_patterns()
        if not 1 <= len(stored) <= self.MAX_PATTERNS:
            raise ValueError(f"Oktalyzer files hold 1-{self.MAX_PATTERNS} patterns ({len(stored)}).")
        n_headers = self.SAMPLES   # Oktalyzer always stores 36 sample headers

        speed = getattr(self, '_speed_raw', b'')
        if len(speed) < 2 or min(max(struct.unpack_from('>H', speed)[0], 1), 255) != self.initial_speed:
            speed = struct.pack('>H', _check_field("Song initial speed", self.initial_speed, 0, 0xFFFF))
        n_patterns = self._n_patterns_raw if self._n_patterns_raw == len(stored) else len(stored)

        out = bytearray(_MAGIC)
        out += self._chunk(b'CMOD', struct.pack('>4H', *self.channel_split))
        out += self._chunk(b'SAMP', b''.join(self._sample_header(smp, idx)
                                             for idx, smp in enumerate(self.samples[:n_headers], start=1)))
        out += self._chunk(b'SPEE', speed)
        out += self._chunk(b'SLEN', struct.pack('>H', n_patterns))
        out += self._chunk(b'PLEN', struct.pack('>H', n_orders))
        out += self._chunk(b'PATT', orders)
        for p_idx, pat in enumerate(stored):
            out += self._chunk(b'PBOD', self._encode_pattern(pat, p_idx))
        for smp in self.samples[:n_headers]:
            if len(smp.waveform):       # no SBOD for an empty sample: empty SBOD chunks are skipped on load
                body = self._stored_body(smp)
                out += self._chunk(b'SBOD', body if body is not None else bytes(array.array('b', smp.waveform)))
        return out
