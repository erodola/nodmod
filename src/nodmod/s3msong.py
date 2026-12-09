"""Support for loading, editing, and saving PCM-based S3M modules."""

from __future__ import annotations

import copy
import array
import os
import struct
import sys
import wave

from .types import Pattern, S3MNote, S3MSample
from .effects import _UNNAMED_EFFECT_BASE, _played_effect_letter, _unnamed_effect_command
from ._effect_helpers import _effect_helper
from .song import ORDER_END_MARKER, Song, _encode_name, _rebuild_order_list
from .instrument_memory import InstrumentMemoryMixin
from .playback import ORDER_END, ORDER_SKIP, TimingSetup

__all__ = ['S3MSong']

class _CellError(ValueError):
    """A cell the S3M writer cannot encode (internal: gets the pattern number added)."""


_SIGN_FLIP = bytes(b ^ 0x80 for b in range(256))


def _flip_sign(raw: bytes, is_16bit: bool) -> bytes:
    """Convert little-endian PCM between unsigned and signed (flip each value's top bit) at C speed."""
    if not is_16bit:
        return raw.translate(_SIGN_FLIP)
    flipped = bytearray(raw)
    flipped[1::2] = flipped[1::2].translate(_SIGN_FLIP)
    return bytes(flipped)


_UNPARSED = object()  # cache-miss marker

class S3MSong(InstrumentMemoryMixin, Song):
    """Scream Tracker 3 song format with a MOD-like sample-oriented API.

    PCM samples and Adlib (OPL2 FM) instruments load and save (Adlib
    instruments as stored; see :class:`S3MSample`). Packed and stereo samples
    are detected and rejected explicitly.
    """

    # What a cell can hold (see Song._canonical_note / _canonical_effect).
    _NOTE_SPECIALS = ('off',)
    _EFFECT_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    _FIRST_EFFECT_COMMAND = 1  # A = 1
    _EFFECT_EXAMPLE = 'A06'
    _UNNAMED_EFFECTS = True
    _CELL_INSTRUMENT_MAX = 99
    _STORES_SAMPLE_FILENAME = True   # sample headers have a DOS file name field
    _CELL_INSTRUMENT_KIND = 'sample'

    ROWS = 64
    MAX_CHANNELS = 32
    MAX_SAMPLES = 99
    GLOBAL_EFFECTS = frozenset({'A', 'B', 'C', 'T', 'SB', 'SE', 'V'})  # see Song.GLOBAL_EFFECTS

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

    # Tracker IDs in the high nibble of the "created with" field (as OpenMPT reads them).
    _TRACKERS = {1: "Scream Tracker", 2: "Imago Orpheus", 3: "Impulse Tracker", 4: "Schism Tracker",
                 5: "OpenMPT", 6: "BeRoTracker", 7: "CreamTracker"}

    def _tracker_text(self) -> str:
        name = self._TRACKERS.get(self.tracker_version >> 12)
        if name is None:
            return f"unknown tracker 0x{self.tracker_version:04X}"
        if name in ("Scream Tracker", "Impulse Tracker"):
            return f"{name} {(self.tracker_version >> 8) & 0x0F}.{self.tracker_version & 0xFF:02X}"
        return name

    @property
    def file_extension(self) -> str:
        """File extension used when saving S3M songs."""
        return 's3m'

    @property
    def n_channels(self) -> int:
        """Number of active channels exposed through the compact editing API."""
        return self._n_channels

    @n_channels.setter
    def n_channels(self, n: int) -> None:
        """Resize the song to the requested compact channel count and rebuild S3M mappings."""
        if n < 1 or n > self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n} (expected 1-{self.MAX_CHANNELS}).")
        self._n_channels = n
        self.channel_settings = self._default_channel_settings(n)
        self._rebuild_channel_mappings()
        for pat in self.patterns:
            self._resize_pattern_channels(pat, n)
        self._on_mutation()

    def __init__(self):
        """Create an empty S3M song with one 64-row pattern and 16 channels."""
        super().__init__()

        self.sig1 = 0x1A
        self.song_type = 0x10
        self.tracker_version = 0x1320
        self.flags = 0
        self.global_volume = 64
        self.initial_speed = 6
        self.initial_tempo = 125
        self.master_volume = 0xB0
        self.ultra_click_removal = 0
        self.sample_type = 2
        self.default_pan_flag = 0
        self.special = 0
        self.reserved1 = 0
        self.reserved2 = b'\x00' * 8
        self.default_panning: list[int] = []
        self.order_count = 0
        self.instrument_count = 0
        self.pattern_count = 0
        self.order_list_raw: list[int] = []
        self.instrument_parapointers: list[int] = []
        self.pattern_parapointers: list[int] = []
        self.instrument_offsets: list[int] = []
        self.pattern_offsets: list[int] = []

        self.samples: list[S3MSample] = [S3MSample() for _ in range(self.MAX_SAMPLES)]
        self.n_actual_samples = 0

        self._n_channels = 0
        self.channel_settings: list[int] = []
        self.raw_channel_slots: list[int] = []
        self.compact_to_raw_channel: list[int] = []
        self.raw_to_compact_channel: dict[int, int] = {}

        self.n_channels = 16
        self.add_pattern()

    def _default_channel_settings(self, n_channels: int) -> list[int]:
        """Build a 32-slot S3M channel-settings table for a compact channel count."""
        default_active = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
        settings = default_active[:n_channels]
        while len(settings) < n_channels:
            settings.append(len(settings) & 0x0F)
        return settings + [255] * (self.MAX_CHANNELS - n_channels)

    def _default_channel_setting_for_index(self, compact_index: int) -> int:
        """Return the default raw S3M channel setting for a compact channel index."""
        return self._default_channel_settings(compact_index + 1)[compact_index]

    def _rebuild_channel_mappings(self) -> None:
        """Recompute raw-to-compact channel mappings from the 32-slot S3M table."""
        self.raw_channel_slots = [idx for idx, value in enumerate(self.channel_settings) if value != 255]
        self.compact_to_raw_channel = list(self.raw_channel_slots)
        self.raw_to_compact_channel = {raw: compact for compact, raw in enumerate(self.compact_to_raw_channel)}
        self._n_channels = len(self.compact_to_raw_channel)

    def _new_pattern(self) -> Pattern:
        """Create a new empty S3M pattern using S3M note objects (its grid is built when first used)."""
        return Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, {})

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        raw1, raw2 = self.compact_to_raw_channel[ch1], self.compact_to_raw_channel[ch2]
        settings = self.channel_settings
        settings[raw1], settings[raw2] = settings[raw2], settings[raw1]
        if len(self.default_panning) == 32:
            pans = self.default_panning
            pans[raw1], pans[raw2] = pans[raw2], pans[raw1]

    def _resize_pattern_channels(self, pat: Pattern, n_channels: int) -> None:
        """Resize a pattern to the requested channel count using blank S3M notes."""
        if pat.n_channels < n_channels:
            for _ in range(n_channels - pat.n_channels):
                pat.data.append([S3MNote() for _ in range(pat.n_rows)])
        elif pat.n_channels > n_channels:
            pat.data = pat.data[:n_channels]
        pat.n_channels = n_channels

    def _update_n_actual_samples(self) -> None:
        """Refresh the cached count of non-empty PCM sample slots."""
        self.n_actual_samples = sum(1 for sample in self.samples if len(sample.waveform) > 0)

    # Counts, pointers and offsets are worked out again on save; the channel maps follow raw_channel_slots.
    _DIFF_SKIP = Song._DIFF_SKIP | {
        'order_count', 'instrument_count', 'pattern_count', 'instrument_parapointers', 'pattern_parapointers',
        'instrument_offsets', 'pattern_offsets', 'n_actual_samples', 'compact_to_raw_channel', 'raw_to_compact_channel',
    }

    def copy(self) -> 'S3MSong':
        """Create a deep copy of the song, including S3M-specific header state."""
        new_song = S3MSong()
        new_song.artist = self.artist
        new_song.songname = self.songname
        new_song.patterns = copy.deepcopy(self.patterns)
        new_song.pattern_seq = copy.deepcopy(self.pattern_seq)
        new_song.samples = copy.deepcopy(self.samples)
        new_song.n_actual_samples = self.n_actual_samples
        new_song.sig1 = self.sig1
        new_song.song_type = self.song_type
        new_song.tracker_version = self.tracker_version
        new_song.flags = self.flags
        new_song.global_volume = self.global_volume
        new_song.initial_speed = self.initial_speed
        new_song.initial_tempo = self.initial_tempo
        new_song.master_volume = self.master_volume
        new_song.ultra_click_removal = self.ultra_click_removal
        new_song.sample_type = self.sample_type
        new_song.default_pan_flag = self.default_pan_flag
        new_song.special = self.special
        new_song.reserved1 = self.reserved1
        new_song.reserved2 = self.reserved2
        new_song.default_panning = copy.deepcopy(self.default_panning)
        new_song.order_count = self.order_count
        new_song.instrument_count = self.instrument_count
        new_song.pattern_count = self.pattern_count
        new_song.order_list_raw = list(self.order_list_raw)
        new_song.instrument_parapointers = list(self.instrument_parapointers)
        new_song.pattern_parapointers = list(self.pattern_parapointers)
        new_song.instrument_offsets = list(self.instrument_offsets)
        new_song.pattern_offsets = list(self.pattern_offsets)
        new_song.channel_settings = list(self.channel_settings)
        new_song._rebuild_channel_mappings()
        return new_song

    def save(self, fname: str, verbose: bool = False):
        """Save the song as a standard PCM S3M file."""
        if verbose:
            print(f'Saving to {fname}... ', end='', flush=True)

        order_list = self._build_order_list_for_save()
        instrument_count = self._instrument_count_for_save()
        pattern_count = self._stored_pattern_count()
        has_panning = len(self.default_panning) == 32 and self.default_pan_flag == 252
        default_pan_flag = 252 if has_panning else 0

        header_size = 96 + len(order_list) + 2 * instrument_count + 2 * pattern_count + (32 if has_panning else 0)
        payload = bytearray(header_size)

        order_offset = 96
        instrument_ptr_offset = order_offset + len(order_list)
        pattern_ptr_offset = instrument_ptr_offset + 2 * instrument_count
        panning_offset = pattern_ptr_offset + 2 * pattern_count

        payload[order_offset:order_offset + len(order_list)] = bytes(order_list)
        if has_panning:
            payload[panning_offset:panning_offset + 32] = bytes(self.default_panning)

        self._align16(payload)

        instrument_parapointers: list[int] = []
        pattern_parapointers: list[int] = []
        instrument_header_positions: list[int] = []

        for sample_idx in range(1, instrument_count + 1):
            instrument_parapointers.append(len(payload) >> 4)
            instrument_header_positions.append(len(payload))
            payload.extend(b'\x00' * 80)

        for pat_idx, pat in enumerate(self.patterns[:pattern_count]):
            self._align16(payload)
            pattern_parapointers.append(len(payload) >> 4)
            try:
                payload.extend(self._encode_pattern_block(pat))
            except _CellError as exc:
                raise ValueError(f"Pattern {pat_idx}, {exc}") from None

        sample_paragraphs: dict[int, int] = {}
        for sample_idx in range(1, instrument_count + 1):
            sample = self.samples[sample_idx - 1]
            self._validate_sample_for_save(sample, sample_idx)
            sample_bytes = self._encode_sample_data(sample)
            if sample_bytes:
                self._align16(payload)
                sample_paragraphs[sample_idx] = len(payload) >> 4
                payload.extend(sample_bytes)
            else:
                sample_paragraphs[sample_idx] = 0

        for sample_idx in range(1, instrument_count + 1):
            sample = self.samples[sample_idx - 1]
            header = self._build_instrument_header(sample, sample_paragraphs[sample_idx])
            pos = instrument_header_positions[sample_idx - 1]
            payload[pos:pos + 80] = header

        payload[0:28] = self._encode_text(self.songname, 28)
        payload[28] = self.sig1
        payload[29] = self.song_type
        struct.pack_into('<H', payload, 30, self.reserved1)
        struct.pack_into(
            '<6H',
            payload,
            32,
            len(order_list),
            instrument_count,
            pattern_count,
            self.flags,
            self.tracker_version,
            self.sample_type,
        )
        payload[44:48] = b'SCRM'
        payload[48] = self.global_volume
        payload[49] = self.initial_speed
        payload[50] = self.initial_tempo
        payload[51] = self.master_volume
        payload[52] = self.ultra_click_removal
        payload[53] = default_pan_flag
        payload[54:62] = self.reserved2[:8].ljust(8, b'\x00')
        struct.pack_into('<H', payload, 62, self.special)
        payload[64:96] = bytes(self.channel_settings[:32])

        if instrument_count:
            struct.pack_into(
                '<' + 'H' * instrument_count,
                payload,
                instrument_ptr_offset,
                *instrument_parapointers,
            )
        if pattern_count:
            struct.pack_into(
                '<' + 'H' * pattern_count,
                payload,
                pattern_ptr_offset,
                *pattern_parapointers,
            )

        with open(fname, 'wb') as s3m_file:
            s3m_file.write(payload)

        self.order_count = len(order_list)
        self.instrument_count = instrument_count
        self.pattern_count = pattern_count
        self.order_list_raw = list(order_list)
        self.instrument_parapointers = instrument_parapointers
        self.pattern_parapointers = pattern_parapointers
        self.instrument_offsets = [ptr << 4 for ptr in instrument_parapointers]
        self.pattern_offsets = [ptr << 4 for ptr in pattern_parapointers]
        self.default_pan_flag = default_pan_flag

        if verbose:
            print('done.')

    def load(self, fname: str, verbose: bool = False):
        """Load an S3M file, preserving S3M-specific metadata where possible."""
        self._on_mutation()  # loading replaces all pattern data
        if verbose:
            print(f'Loading {fname}... ', end='', flush=True)

        data = self._read_module(fname)

        if len(data) < 96:
            raise NotImplementedError("Invalid S3M file format (header too short).")

        self.artist = ""  # S3M files store no artist
        self.songname = self._decode_text(data[:28])

        # Byte 28 is a DOS EOF marker (normally 0x1A). Some real-world modules store
        # 0x00 here; 'SCRM' (checked below) is the identifying magic, so accept any
        # value and keep it as-is so saves round-trip the original header.
        self.sig1 = data[28]
        self.song_type = data[29]
        if self.song_type != 0x10:
            raise NotImplementedError(
                f"Not an S3M module. Type mismatch: type={self.song_type:#04x} (expected 0x10)."
            )

        self.reserved1 = struct.unpack_from('<H', data, 30)[0]
        (
            self.order_count,
            self.instrument_count,
            self.pattern_count,
            self.flags,
            self.tracker_version,
            self.sample_type,
        ) = struct.unpack_from('<6H', data, 32)

        if data[44:48] != b'SCRM':
            raise NotImplementedError(f"Not an S3M module. Missing SCRM signature: {data[44:48]!r}.")
        if self.sample_type not in (1, 2):
            raise NotImplementedError(f"Unsupported S3M sample type {self.sample_type}.")
        if self.instrument_count > self.MAX_SAMPLES:
            raise NotImplementedError(
                f"Too many instruments: {self.instrument_count} (S3M support currently expects <= {self.MAX_SAMPLES})."
            )

        self.global_volume = data[48]
        self.initial_speed = data[49] or self.initial_speed
        tempo = data[50]
        if tempo >= 33:
            self.initial_tempo = tempo
        header_speed, header_tempo = data[49], tempo  # adjusted below, once the tracker is known
        self.master_volume = data[51]
        self.ultra_click_removal = data[52]
        self.default_pan_flag = data[53]
        self.reserved2 = bytes(data[54:62])
        self.special = struct.unpack_from('<H', data, 62)[0]
        self.channel_settings = list(data[64:96])
        self._rebuild_channel_mappings()

        offset = 96
        tables_size = self.order_count + 2 * self.instrument_count + 2 * self.pattern_count
        if len(data) < offset + tables_size:
            raise NotImplementedError("Invalid S3M file format (truncated order/parapointer tables).")

        self.order_list_raw = list(data[offset:offset + self.order_count])
        offset += self.order_count

        if self.instrument_count:
            fmt = '<' + 'H' * self.instrument_count
            self.instrument_parapointers = list(struct.unpack_from(fmt, data, offset))
        else:
            self.instrument_parapointers = []
        offset += 2 * self.instrument_count

        if self.pattern_count:
            fmt = '<' + 'H' * self.pattern_count
            self.pattern_parapointers = list(struct.unpack_from(fmt, data, offset))
        else:
            self.pattern_parapointers = []
        offset += 2 * self.pattern_count

        self.instrument_offsets = [ptr << 4 for ptr in self.instrument_parapointers]
        self.pattern_offsets = [ptr << 4 for ptr in self.pattern_parapointers]

        highest_order = max((order for order in self.order_list_raw if order not in {0xFE, 0xFF}), default=-1)
        stored_count = self.pattern_count
        if highest_order >= self.pattern_count:
            missing = highest_order + 1 - self.pattern_count
            self.pattern_parapointers.extend([0] * missing)
            self.pattern_offsets.extend([0] * missing)
            self.pattern_count = highest_order + 1

        made_with_st3 = self._tracker_rules()[0]
        if header_speed == 255 and made_with_st3:
            self.initial_speed = 6        # ST3 fails to load a default speed of 255
        if header_tempo < 33 and not made_with_st3:
            self.initial_tempo = 32       # other trackers accept low tempos; ST3 uses 125

        self.default_panning = []
        if self.default_pan_flag == 252:
            if len(data) < offset + 32:
                raise NotImplementedError("Invalid S3M file format (missing default panning table).")
            self.default_panning = list(data[offset:offset + 32])

        self.patterns = [self._new_pattern() for _ in range(self.pattern_count)]
        self.pattern_seq = []
        for order in self.order_list_raw:
            if order == 0xFF:
                break
            if order == 0xFE:
                continue
            self.pattern_seq.append(order)

        self.samples = [S3MSample() for _ in range(self.MAX_SAMPLES)]
        self._load_pcm_instruments(data, fname)
        self._load_patterns(data, fname)
        for pat in self.patterns[stored_count:]:
            pat._unstored = True  # see _stored_pattern_count

        if verbose:
            print('done.')

    def _tracker_rules(self) -> tuple[bool, bool]:
        """Return ``(made_with_st3, st3_channel_rules)`` from the header fields.

        Follows OpenMPT's fingerprinting of the program that saved the file.
        ``st3_channel_rules`` is False for files from Impulse Tracker, Schism
        Tracker, Imago Orpheus and ModPlug Tracker, which play the effects of
        disabled channels; Scream Tracker 3 (and the others) ignore them.
        """
        tracker = self.tracker_version >> 12
        if tracker in (2, 3, 4):          # Imago Orpheus, Impulse Tracker, Schism Tracker
            return False, False
        if tracker != 1:                  # OpenMPT, BeRoTracker, Akord, ...
            return False, True
        if self.reserved2 == b'SCLUB2.0':  # Sound Club 2
            return False, True
        if self.tracker_version == 0x1320 and self.special == 0 and self.ultra_click_removal == 0:
            canonical = (bool(self.pattern_parapointers) and bool(self.instrument_parapointers)
                         and self.pattern_parapointers[0] > self.instrument_parapointers[0])
            if self.order_count % 2 == 0 and self.flags & ~0x50 == 0 and self.default_pan_flag == 252 and canonical:
                return False, False       # ModPlug Tracker / early OpenMPT, saved as "ST3.20"
            if self.default_pan_flag != 252 and self.flags in (0, 8):
                return False, True        # PlayerPRO, Velvet Studio, Impulse Tracker < 1.03
        return True, True

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (Scream Tracker 3 rules).

        The song ends at the first ``---`` (255) reached in order (a ``Bxx``
        can jump past it, to the orders stored there); ``+++`` (254) entries and
        orders naming a pattern the file does not store are skipped. Effects on
        disabled channels are ignored, as in ST3 (see :meth:`_tracker_rules`).
        """
        orders = self._build_order_list_for_save()
        disabled: set[int] = set()
        if self._tracker_rules()[1]:
            disabled = {compact for compact, raw in enumerate(self.compact_to_raw_channel)
                        if self.channel_settings[raw] & 0x80}

        parsed_effects: dict[str, tuple[str, int] | None] = {}

        def parse(effect: str) -> tuple[str, int] | None:
            # The letter OpenMPT acts on: commands past Z act as `command | 0x40` (lowercase: none).
            parsed = self._timing_effect(_played_effect_letter(effect) + effect[1:], upper=False)
            return parsed if parsed and parsed[0] in 'ABCST' else None  # the letters that affect timing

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
                if len(effect) != 3 or channel in disabled:
                    continue
                parsed = parsed_effects.get(effect, _UNPARSED)
                if parsed is _UNPARSED:
                    parsed = parsed_effects[effect] = parse(effect)
                if parsed:
                    out.append((channel, *parsed))
            return out

        n_stored = self._stored_pattern_count()
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        return TimingSetup(
            family='s3m',
            orders=[{0xFE: ORDER_SKIP, 0xFF: ORDER_END}.get(order, order) for order in orders],
            patterns=patterns,
            commands=commands, tick_duration=self.get_tick_duration,
            speed=self.initial_speed,
            tempo=self.initial_tempo,
            tempo_slide_per_tick=self._SLIDE_TEMPO_PER_TICK,
        )

    def _stored_pattern_count(self) -> int:
        """Number of patterns to store: all but trailing placeholders still blank.

        When the order list names patterns past the ones a file stores, the
        loader adds blank placeholder patterns so they can be edited. Players
        skip those orders, so a placeholder counts as unstored (skipped by
        playback, not saved) until something is written into it, or until a
        pattern is stored after it: the file then has to store it too, and
        players play it as an empty 64-row pattern (as OpenMPT does).
        """
        count = len(self.patterns)
        while count and getattr(self.patterns[count - 1], '_unstored', False) and all(
                cell.is_empty() for column in self.patterns[count - 1].data for cell in column):
            count -= 1
        return count

    def get_effective_row_count(self, sequence_idx: int) -> int:
        """Return the played row count for a sequence position, including row delays."""
        pat = self._get_sequence_pattern(sequence_idx)
        played_rows = 0
        for row in range(pat.n_rows):
            row_delay = 0
            interrupt = False
            for channel in range(pat.n_channels):
                effect = self._effect_text(pat.data[channel][row].effect)
                if effect == '':
                    continue
                if effect.startswith('SE') and len(effect) == 3:
                    row_delay = max(row_delay, int(effect[2], 16))
                if effect.startswith('B') and len(effect) == 3:
                    interrupt = True
                if effect.startswith('C') and len(effect) == 3:
                    hi = int(effect[1], 16)
                    lo = int(effect[2], 16)
                    if hi * 10 + lo < pat.n_rows:
                        interrupt = True
            played_rows += 1 + row_delay
            if interrupt:
                break
        return played_rows

    def get_used_samples(
        self,
        *,
        scope: str = "sequence",
        order: str = "sorted",
        resolved: bool = True,
    ) -> list[int]:
        """Return sample (instrument) indices used under sequence or reachable scope.

        With ``resolved=True`` (default), note cells without an instrument count
        the instrument recalled from channel memory (see
        ``nodmod.instrument_memory``). ``resolved=False`` only counts instrument
        numbers stored in cells.
        """
        self._validate_used_resource_args(scope, order)
        return self._finalize_used_values(self._memory_used_instruments(scope, resolved), order)

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new 64-row pattern and add it to the order list."""
        if n_rows != self.ROWS:
            raise ValueError(f"S3M patterns have fixed 64 rows (got {n_rows}).")
        if len(self.pattern_seq) + 1 > 256:
            raise ValueError(f"Pattern sequence too long ({len(self.pattern_seq) + 1}). S3M supports up to 256 orders.")
        self.patterns.append(self._new_pattern())
        pat_idx = len(self.patterns) - 1
        self.pattern_seq.append(pat_idx)
        self._sequence_changed()
        self._on_mutation()
        return pat_idx

    def add_to_sequence(self, pattern_idx: int, sequence_position: int | None = None) -> None:
        """Insert a pattern index into the order list, enforcing the S3M 256-order limit."""
        if len(self.pattern_seq) + 1 > 256:
            raise ValueError(f"Pattern sequence too long ({len(self.pattern_seq) + 1}). S3M supports up to 256 orders.")
        super().add_to_sequence(pattern_idx, sequence_position)

    def set_sequence(self, seq: list[int]) -> None:
        """Replace the order list, enforcing the S3M 256-order limit."""
        if len(seq) > 256:
            raise ValueError(f"Pattern sequence too long ({len(seq)}). S3M supports up to 256 orders.")
        super().set_sequence(seq)

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear all notes in the pattern referenced by the given sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        for channel in range(pat.n_channels):
            for row in range(pat.n_rows):
                pat.data[channel][row] = S3MNote()
        self._on_mutation()

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Validate pattern size requests for S3M's fixed 64-row patterns."""
        if n_rows != self.ROWS:
            raise ValueError(f"S3M patterns have fixed 64 rows (got {n_rows}).")
        self._get_sequence_pattern(sequence_idx)

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> S3MNote:
        """Return the stored note at a given sequence position, row, and compact channel.

        The instrument is exactly what the cell stores (``0`` = no instrument in
        this cell). ``get_note()`` (default ``resolved=True``) instead reports
        the instrument recalled from channel memory for note cells without one.
        """
        pat = self._get_sequence_pattern(sequence_idx)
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
        volume: int | None = None,
    ) -> None:
        """Write a note into a pattern slot.

        Without ``effect`` the cell keeps its current effect.
        If ``volume`` is ``None``, the existing S3M volume-column value is kept.

        :param sequence_idx: The 0-based sequence index to modify.
        :param channel: The 0-based compact channel index to modify.
        :param row: The 0-based row index to modify.
        :param instrument_idx: The 1-based sample index to write, or 0 for none.
        :param period: Note text such as ``C-5`` or ``off``.
        :param effect: Effect text. Omitted (``None``): the cell keeps its current effect. ``''``: the effect is cleared unless it is a global one (speed, tempo, jump, break, pattern loop or delay, global volume), which is kept.
        :param volume: S3M volume-column value in ``0..64``, or ``None`` to preserve it.
        :raises ValueError: S3M cannot store the note, effect, sample number or volume.
        """
        period = self._canonical_note(period)
        self._check_cell_instrument(instrument_idx)
        if effect is not None:
            effect = self._canonical_effect(effect)
        if volume is not None and not -1 <= volume <= 64:
            raise ValueError(f"Invalid S3M volume {volume} (expected 0-64, or -1 for none).")
        pat = self._get_sequence_pattern(sequence_idx)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels-1}).")
        cur_note = pat.data[channel][row]
        if effect is None:
            effect = cur_note.effect  # not given: the cell keeps its effect
        elif effect == '':
            effect = self._preserved_effect(cur_note.effect)  # keep only global effects
        new_note = S3MNote(
            instrument_idx=instrument_idx,
            period=period,
            effect=effect,
            volume=cur_note.volume if volume is None else volume,
        )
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
        volume: int | None = None,
    ) -> None:
        """Write an S3M note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, instrument_idx, period, effect, volume)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64, in the cell's volume column (S3M has no set-volume effect)."""
        self._check_range("volume", volume, 0, 64)
        self.get_note_raw(sequence_idx, row, channel).volume = volume
        self._on_mutation()

    def add_channel(self, count: int = 1) -> None:
        """Append one or more channels, allocating real S3M raw channel slots.

        S3M stores channel state in a fixed 32-slot raw channel table. This method
        finds unused raw slots, updates the serialized channel settings, and extends
        every in-memory pattern with empty note columns.

        :param count: Number of channels to add.
        """
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} (S3M supports 1-{self.MAX_CHANNELS}).")
        for _ in range(count):
            try:
                raw_slot = self.channel_settings.index(255)
            except ValueError as exc:
                raise ValueError("No unused S3M channel slots are available.") from exc
            self.channel_settings[raw_slot] = self._default_channel_setting_for_index(self.n_channels)
            for pat in self.patterns:
                pat.data.append([S3MNote() for _ in range(pat.n_rows)])
                pat.n_channels += 1
            self._rebuild_channel_mappings()

    def remove_channel(self, channel: int) -> None:
        """Remove a compact channel and free its backing raw S3M channel slot.

        :param channel: 0-based compact channel index to remove.
        """
        if self.n_channels <= 1:
            raise ValueError("Cannot remove last channel (S3M requires at least 1).")
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        raw_slot = self.compact_to_raw_channel[channel]
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self.channel_settings[raw_slot] = 255
        self._rebuild_channel_mappings()
        self._on_mutation()

    def clear_channel(self, channel: int) -> None:
        """Clear a channel across every pattern in the song.

        :param channel: 0-based compact channel index to clear.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        for pat in self.patterns:
            for row in range(pat.n_rows):
                pat.data[channel][row] = S3MNote()
        self._on_mutation()

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Enable or disable (mute) a channel at playback, keeping its notes.

        Sets bit 7 of the channel's setting byte. Scream Tracker 3 does not
        process any effect on a disabled channel, so disabling a channel that
        holds speed, tempo, jump or loop effects changes the song's timing too.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        raw = self.compact_to_raw_channel[channel]
        value = self.channel_settings[raw]
        self.channel_settings[raw] = (value & 0x7F) if enabled else (value | 0x80)
        self._on_mutation()

    def _channel_plays_effects(self, channel: int) -> bool:
        return self.is_channel_enabled(channel)  # ST3 ignores disabled channels, effects included

    def is_channel_enabled(self, channel: int) -> bool:
        """Return False if the channel is disabled (muted) in the channel settings."""
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        return not self.channel_settings[self.compact_to_raw_channel[channel]] & 0x80

    def set_default_channel_panning(self, channel: int, panning: int | None) -> None:
        """Set a channel's panning at the start of the song: 0 (left) to 64 (right), as in IT.

        S3M stores 16 positions, so the value is rounded to the nearest one.
        ``None`` gives the channel back its default (left or right side, from its
        channel setting). The panning table is written on save once one is set.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        if len(self.default_panning) != 32:
            self.default_panning = [0] * 32  # entries without 0x20 mean "the default"
        raw = self.compact_to_raw_channel[channel]
        if panning is None:
            self.default_panning[raw] &= ~0x20 & 0xFF
        else:
            self._check_range("channel panning", panning, 0, 64)
            self.default_panning[raw] = 0x20 | round(panning * 15 / 64)
        self.default_pan_flag = 252

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with."""
        self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed
        self._on_mutation()

    _INITIAL_TEMPO_MIN = 33  # Scream Tracker 3's range

    def set_default_tempo(self, bpm: int) -> None:
        """Set the tempo in BPM (33-255, Scream Tracker 3's range) the song starts with."""
        self._check_range("tempo", bpm, 33, 255)
        self.initial_tempo = bpm
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern.

        Global effects (speed, tempo, jumps, breaks, pattern loops and delays,
        global volume; see ``GLOBAL_EFFECTS``) stay, so the song's timing is
        unchanged. This edits the patterns; it is not a reversible mute. To silence a channel without editing
        patterns, use :meth:`set_channel_enabled`.

        :param channel: 0-based channel index.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels-1}).")
        for pat in self.patterns:
            pat.data[channel] = [S3MNote(effect=self._preserved_effect(note.effect)) for note in pat.data[channel]]
        self._on_mutation()

    def copy_sample_from(self, src: 'S3MSong', src_sample_idx: int, dst_sample_idx: int | None = None) -> int:
        """Copy a sample slot from another S3M song.

        If ``dst_sample_idx`` is omitted, the first empty destination slot is used.

        :param src: Source S3M song.
        :param src_sample_idx: 1-based source sample index.
        :param dst_sample_idx: Optional 1-based destination sample index.
        :return: The 1-based destination sample index.
        """
        self._check_same_format(src, 'copy_sample_from')
        if src_sample_idx <= 0 or src_sample_idx > src.MAX_SAMPLES:
            raise IndexError(f"Invalid source sample index {src_sample_idx} (expected 1-{src.MAX_SAMPLES}).")
        if dst_sample_idx is not None and (dst_sample_idx <= 0 or dst_sample_idx > self.MAX_SAMPLES):
            raise IndexError(f"Invalid destination sample index {dst_sample_idx} (expected 1-{self.MAX_SAMPLES}).")
        if dst_sample_idx is None:
            dst_sample_idx = next((idx for idx, sample in enumerate(self.samples, start=1)
                                   if self._slot_is_free(sample)), None)
            if dst_sample_idx is None:
                raise ValueError("Couldn't find an empty slot for the new sample.")
        self.samples[dst_sample_idx - 1] = copy.deepcopy(src.get_sample(src_sample_idx))
        self._update_n_actual_samples()
        self._on_mutation()
        return dst_sample_idx

    def set_n_channels(self, n: int) -> None:
        """Convenience wrapper around the channel-count property setter.

        Resizing the channel count rebuilds the compact-to-raw S3M channel mapping
        and resizes every in-memory pattern.

        :param n: New compact channel count in ``1..32``.
        """
        self.n_channels = n

    def get_sample(self, sample_idx: int) -> S3MSample:
        """Return one S3M sample slot.

        :param sample_idx: 1-based sample index.
        :return: The ``S3MSample`` object stored in that slot.
        """
        if sample_idx <= 0 or sample_idx > self.MAX_SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.MAX_SAMPLES}).")
        return self.samples[sample_idx - 1]

    def list_samples(self) -> list[S3MSample]:
        """Return the fixed-size S3M sample bank.

        Empty sample slots are included in the returned list.

        :return: The ordered list of S3M sample slots.
        """
        return self.samples

    def set_sample(self, sample_idx: int, sample: S3MSample) -> None:
        """Replace one S3M sample slot.

        :param sample_idx: 1-based sample index.
        :param sample: Replacement sample object.
        """
        if sample_idx <= 0 or sample_idx > self.MAX_SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.MAX_SAMPLES}).")
        self.samples[sample_idx - 1] = sample
        self._update_n_actual_samples()

    # Sample editing. S3M has 99 fixed sample slots (1-99); a note plays the
    # sample whose number it carries. A sample's rate (``c2spd``) is the rate
    # the note C-4 plays it at (S3M note names, see the README).

    def _free_slot(self, sample_idx: int | None) -> int:
        """Return ``sample_idx`` after checking it, or the first empty slot."""
        if sample_idx is not None:
            self.get_sample(sample_idx)
            return sample_idx
        for idx, sample in enumerate(self.samples, start=1):
            if self._slot_is_free(sample):
                return idx
        raise ValueError(f"All {self.MAX_SAMPLES} sample slots are used.")

    @staticmethod
    def _slot_is_free(sample: S3MSample) -> bool:
        """An empty slot that is not an Adlib instrument (which has no waveform)."""
        return len(sample.waveform) == 0 and sample.instrument_type in (0, 1)

    def _sample_changed(self, sample) -> None:
        # The loop, stereo and 16-bit bits of ``flags`` follow the sample, as save() writes them.
        if getattr(sample, 'instrument_type', 1) == 1:
            sample.flags = (sample.flags & ~0x07) | (0x01 if sample.repeat_len > 0 else 0) \
                | (0x02 if sample.is_stereo else 0) | (0x04 if sample.is_16bit else 0)

    def _store_sample(self, sample: S3MSample, sample_idx: int | None) -> int:
        self._check_sample_frames(len(sample.waveform), sample.is_16bit)
        idx = self._free_slot(sample_idx)
        self.samples[idx - 1] = sample
        self._update_n_actual_samples()
        self._on_mutation()
        return idx

    def load_sample(self, fname: str, sample_idx: int | None = None, name: str | None = None) -> int:
        """Load a PCM WAV file (8/16/24/32-bit) into a sample slot and return its 1-based index.

        The WAV's sample rate becomes the sample's ``c2spd``, so the note ``C-4``
        plays it at its original pitch. Stereo files are mixed down to mono
        (nodmod writes mono S3M samples), and 24- and 32-bit audio is reduced to 16 bits.

        :param sample_idx: Slot to fill (1-99); ``None`` for the first empty one.
        :param name: Sample name (at most 28 characters); defaults to the file name.
        """
        try:
            with wave.open(fname, 'rb') as wav:
                n_channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
                frames = wav.readframes(wav.getnframes())
        except wave.Error as exc:
            raise ValueError(f"Cannot read {fname!r} as a PCM WAV file: {exc}.") from exc
        if n_channels not in (1, 2):
            raise ValueError(f"{fname!r} has {n_channels} channels; expected mono or stereo.")
        if width == 1:
            pcm = array.array('b', bytes(b ^ 0x80 for b in frames))  # unsigned -> signed
        else:
            if width > 2:  # keep the two most significant bytes of each little-endian value
                frames = b''.join(frames[i + width - 2:i + width] for i in range(0, len(frames), width))
            pcm = array.array('h')
            pcm.frombytes(frames)
            if sys.byteorder == 'big':
                pcm.byteswap()
        if n_channels == 2:
            pcm = array.array(pcm.typecode, ((a + b) // 2 for a, b in zip(pcm[0::2], pcm[1::2])))
        sample = S3MSample()
        sample.instrument_type = 1
        sample.name = os.path.splitext(os.path.basename(fname))[0][:28] if name is None else name
        sample.filename = os.path.basename(fname)[:12] if self._STORES_SAMPLE_FILENAME else ''
        sample.is_16bit = width > 1
        sample.c2spd = rate
        sample.volume = 64
        sample.waveform = pcm
        return self._store_sample(sample, sample_idx)

    def load_sample_from_raw(
        self,
        raw: bytes | bytearray | list[float] | tuple[float, ...],
        sample_width: int,
        c2spd: int = 8363,
        name: str = "",
        sample_idx: int | None = None,
    ) -> int:
        """Create a sample from raw mono PCM and return its 1-based index.

        :param raw: Signed little-endian PCM bytes, or floats in ``[-1.0, 1.0]``.
        :param sample_width: 1 (8-bit) or 2 (16-bit).
        :param c2spd: Rate in Hz the note ``C-4`` plays the sample at.
        :param name: Sample name (at most 28 characters).
        :param sample_idx: Slot to fill (1-99); ``None`` for the first empty one.
        """
        if sample_width not in (1, 2):
            raise ValueError(f"Invalid sample_width {sample_width} (expected 1 or 2).")
        self._check_range("c2spd", c2spd, 1, 0xFFFFFFFF)
        typecode, peak = ('b', 127) if sample_width == 1 else ('h', 32767)
        if isinstance(raw, (list, tuple)):
            pcm = array.array(typecode, (int(max(-1.0, min(1.0, v)) * peak) for v in raw))
        else:
            pcm = array.array(typecode)
            pcm.frombytes(bytes(raw))
            if sample_width == 2 and sys.byteorder == 'big':
                pcm.byteswap()
        sample = S3MSample()
        sample.instrument_type = 1
        sample.name = name
        sample.is_16bit = sample_width == 2
        sample.c2spd = c2spd
        sample.volume = 64
        sample.waveform = pcm
        return self._store_sample(sample, sample_idx)

    def save_sample(self, sample_idx: int, fname: str) -> None:
        """Write a sample to a mono WAV file at its ``c2spd`` (the rate of the note C-4; 0 writes 8363 Hz)."""
        smp = self.get_sample(sample_idx)
        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data.")
        if smp.is_16bit:
            pcm = array.array('h', smp.waveform)
            if sys.byteorder == 'big':
                pcm.byteswap()
            data = pcm.tobytes()
        else:
            data = bytes(b ^ 0x80 for b in array.array('b', smp.waveform).tobytes())  # signed -> unsigned
        with wave.open(fname, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2 if smp.is_16bit else 1)
            wav.setframerate(smp.c2spd if smp.c2spd > 0 else 8363)   # a rate of 0 plays at 8363 Hz
            wav.writeframes(data)

    _SAMPLE_TUNING_FIELDS = ('c2spd',)

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False):
        """Return a sample's data (8- or 16-bit).

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized)

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data; an empty slot becomes a sample (at 8363 Hz).

        ``pcm`` is ``array('b')`` / ``array('h')``, raw signed little-endian bytes,
        or floats in ``[-1.0, 1.0]`` (multiplied by 128 or 32768, rounded, clipped;
        see :mod:`nodmod.pcm`). ``sample_width`` (1 or 2) is the width of raw bytes
        and of the stored result for floats; it defaults to the sample's own.
        Name, volume, tuning and everything that uses the sample stay; the loop
        stays too, cut to the new length.
        """
        target = self.get_sample(sample_idx)
        if target.instrument_type not in (0, 1):
            raise ValueError(f"Sample {sample_idx} is an Adlib instrument, not a PCM sample.")
        self._set_pcm(target, pcm, sample_width)
        if target.instrument_type == 0:
            target.instrument_type = 1
            target.volume = target.volume or 64
            target.c2spd = target.c2spd or 8363
        self._update_n_actual_samples()

    def replace_sample(self, sample_idx: int, source, *, keep_loop: bool = True, keep_tuning: bool = False) -> None:
        """Replace a sample's audio, keeping its slot, name, volume and everything that uses it.

        :param source: A WAV file path, or a sample object of this format (e.g. from another song).
        :param keep_loop: Keep the loop points (cut to the new length); ``False`` takes the
            new sample's (none, for a WAV).
        :param keep_tuning: Keep the tuning (``c2spd``); ``False`` (default) tunes it to the
            WAV's rate, so the new audio plays at its own pitch.
        """
        target = self.get_sample(sample_idx)
        if target.instrument_type not in (0, 1):
            raise ValueError(f"Sample {sample_idx} is an Adlib instrument, not a PCM sample.")

        def load(path: str) -> S3MSample:
            scratch = S3MSong()
            return scratch.get_sample(scratch.load_sample(path, 1))

        self._replace_sample_data(target, source, keep_loop, keep_tuning, load)
        target.instrument_type = 1
        self._update_n_actual_samples()

    def remove_unused_samples(self) -> dict[int, int]:
        """Empty the samples no note names and move the rest to the front; return ``{old: new}``.

        Notes are renumbered to match. A sample counts as used when a note in any
        stored pattern names it (call ``remove_unused_patterns()`` first to count
        only the patterns the song plays).
        """
        used = self._note_numbers_used(self.MAX_SAMPLES)
        self.samples, mapping = self._compact_note_slots(self.samples, used, S3MSample)
        self._renumber_notes(mapping)
        self._update_n_actual_samples()
        self._on_mutation()
        return mapping

    def remove_sample(self, sample_idx: int) -> None:
        """Empty a sample slot. Other slots keep their numbers, so notes still play the same samples."""
        self.get_sample(sample_idx)
        self.samples[sample_idx - 1] = S3MSample()
        self._update_n_actual_samples()
        self._on_mutation()

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Rename a sample (at most 28 characters)."""
        if len(name) > 28:
            raise ValueError(f"Sample name {name!r} is longer than 28 characters.")
        self.get_sample(sample_idx).name = name

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume notes start with when they use this sample, 0-64."""
        self._check_range("sample volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = volume

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Loop the sample from ``start`` for ``length`` samples (forward; S3M has no other loop). ``length`` 0 turns it off."""
        smp = self.get_sample(sample_idx)
        if start < 0 or length < 0 or start + length > len(smp.waveform):
            raise ValueError(f"Loop {start}+{length} does not fit sample {sample_idx} ({len(smp.waveform)} samples).")
        smp.repeat_point, smp.repeat_len = (start, length) if length else (0, 0)
        self._sample_changed(smp)

    def set_sample_rate(self, sample_idx: int, c2spd: int) -> None:
        """Set the rate in Hz the note ``C-4`` plays the sample at (S3M's "C2 speed"); it tunes the sample."""
        self._check_range("c2spd", c2spd, 1, 0xFFFFFFFF)
        self.get_sample(sample_idx).c2spd = c2spd
        self._on_mutation()

    def get_sample_rate(self, sample_idx: int) -> int:
        """Return the rate in Hz the note ``C-4`` plays the sample at (its c2spd)."""
        return self.get_sample(sample_idx).c2spd

    _RATE_NOTE = 'C-4'   # the note get_sample_rate() refers to (STM/STX: C-2, 669: C-5)

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        """The rate the reference note plays a sample at, as OpenMPT plays S3M (and STX):
        a rate of 0 as 8363 Hz, and rates under 1024 Hz at 1024 Hz."""
        rate = self._stored_rate(smp, sample_idx)
        return 8363 if rate == 0 else max(rate, 1024)

    @staticmethod
    def _stored_rate(smp: S3MSample, sample_idx: int) -> int:
        if smp.c2spd < 0:
            raise ValueError(f"Sample {sample_idx} has a negative rate ({smp.c2spd}).")
        return smp.c2spd

    def get_sample_duration(self, sample_idx: int, period: str | None = None) -> float:
        """Return how long a sample plays, in seconds, at the note ``period``.

        The default is the note :meth:`get_sample_rate` refers to (``C-4`` in S3M,
        ``C-2`` in STM and STX, ``C-5`` in 669), which plays the sample at that
        rate as OpenMPT plays it: a rate of 0 as 8363 Hz, and in S3M and STX rates
        under 1024 Hz at 1024 Hz (669 always plays at 8363 Hz). Other notes are
        scaled by equal temperament. Loops are not counted. Players cap very high
        pitches, so extreme notes play longer than this.

        :raises ValueError: The sample has no data (Adlib instruments have none), its
            rate is negative, or ``period`` is not a note of the format.
        """
        smp = self.get_sample(sample_idx)
        return self._sample_seconds(smp, f"Sample {sample_idx}", self._played_rate(smp, sample_idx),
                                    period, self._RATE_NOTE)

    def copy_samples_from(self, src: 'S3MSong', src_sample_indices: list[int]) -> list[int]:
        """Copy several samples from another song of the same format into the first free slots.

        Free slots are empty and not Adlib instruments. Nothing is copied unless every
        source sample has data (or is an Adlib instrument) and there are enough free slots.

        :return: The destination 1-based sample indices, in copy order.
        """
        self._check_same_format(src, 'copy_samples_from')
        for idx in src_sample_indices:
            smp = src.get_sample(idx)
            if smp._frame_count() == 0 and not smp.is_adlib:
                raise ValueError(f"Source sample {idx} is empty: nothing to copy.")
        free = [idx for idx, smp in enumerate(self.samples, start=1) if self._slot_is_free(smp)]
        if len(free) < len(src_sample_indices):
            raise ValueError(f"{len(src_sample_indices)} samples to copy, but only {len(free)} free slots.")
        targets = free[:len(src_sample_indices)]
        for idx, target in zip(src_sample_indices, targets):
            self.copy_sample_from(src, idx, target)
        return targets

    def keep_sample(self, sample_idx: int) -> None:
        """Empty every sample slot but ``sample_idx`` (which keeps its number).

        Notes naming the emptied slots stay, and play nothing.
        """
        self.get_sample(sample_idx)
        for idx in range(1, len(self.samples) + 1):
            if idx != sample_idx:
                self.samples[idx - 1] = S3MSample()
        self._update_n_actual_samples()
        self._on_mutation()

    # Loops: a loop is on when its length is above 0. S3M and STX players (OpenMPT) do not play
    # a loop that ends before frame 2, and play one starting past the end of the sample on its
    # last frame; STM and 669 play the first, and save the second as no loop.
    _S3M_LOOP_RULES = True

    def validate_sample_loop(self, sample_idx: int) -> None:
        """Raise ValueError if a sample's loop is on (length > 0) and does not fit inside the sample.

        In S3M and STX a loop that ends before frame 2 is refused too: players do not
        play it. A loop that is off (length 0) is valid whatever its start, which
        files keep. Adlib instruments have no loop.
        """
        smp = self.get_sample(sample_idx)
        if smp.is_adlib:
            return
        start, length = smp.repeat_point, smp.repeat_len
        if start < 0 or length < 0:
            raise ValueError(f"Loop {start}+{length} cannot be negative.")
        if length == 0:
            return
        frames = smp._frame_count()
        if start + length > frames:
            raise ValueError(f"Loop end {start + length} exceeds sample length {frames}.")
        if self._S3M_LOOP_RULES and start + length < 2:
            raise ValueError(f"Loop {start}+{length} ends before frame 2, so it does not play.")

    def validate_samples(self) -> None:
        """Raise ValueError naming the first sample whose loop :meth:`validate_sample_loop` refuses."""
        for idx in range(1, len(self.samples) + 1):
            try:
                self.validate_sample_loop(idx)
            except ValueError as exc:
                raise ValueError(f"Sample {idx}: {exc}") from exc

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Make every sample's loop one :meth:`validate_sample_loop` accepts, keeping how it plays.

        Negative values become 0 and a loop running past the end is shortened to end
        there. A loop starting past the end plays its last frame in S3M and STX, so
        it becomes that 1-frame loop (STM and 669: it is turned off, as they save it);
        in S3M and STX a loop ending before frame 2 is turned off, as it does not play.
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")
        changed = False
        for smp in self.samples:
            if smp.is_adlib:
                continue
            frames = smp._frame_count()
            start, length = max(0, smp.repeat_point), max(0, smp.repeat_len)
            if length > 0:
                if start >= frames:
                    start, length = (frames - 1, 1) if self._S3M_LOOP_RULES and frames else (0, 0)
                else:
                    length = min(length, frames - start)
                if self._S3M_LOOP_RULES and start + length < 2:
                    start, length = 0, 0
            if (start, length) != (smp.repeat_point, smp.repeat_len):
                smp.repeat_point, smp.repeat_len = start, length
                self._sample_changed(smp)
                changed = True
        if changed:
            self._on_mutation()

    def _load_pcm_instruments(self, data: bytes, fname: str) -> None:
        """Load PCM instrument headers and sample bodies from an S3M file image."""
        self.samples = [S3MSample() for _ in range(self.MAX_SAMPLES)]

        for inst_idx, inst_offset in enumerate(self.instrument_offsets, start=1):
            if inst_offset + 80 > len(data):
                raise NotImplementedError(
                    f"Invalid S3M instrument pointer for instrument {inst_idx} in {os.path.basename(fname)}."
                )

            inst = data[inst_offset:inst_offset + 80]
            inst_type = inst[0]
            sample = S3MSample()
            sample.instrument_type = inst_type
            sample.filename = self._decode_text(inst[1:13])
            sample.name = self._decode_text(inst[48:76])
            sample._signature = inst[76:80].decode('latin-1', errors='replace')

            if inst_type == 0:
                self.samples[inst_idx - 1] = sample
                continue

            if 2 <= inst_type <= 7:
                sample.opl_registers = bytes(inst[16:28])
                sample.volume = inst[28]
                sample.c2spd = struct.unpack_from('<I', inst, 32)[0]
                sample._adlib_header = bytes(inst)  # the bytes nodmod does not model, kept for saving
                self.samples[inst_idx - 1] = sample
                continue

            if inst_type != 1:
                raise NotImplementedError(
                    f"Unsupported S3M instrument type {inst_type} at instrument {inst_idx}."
                )

            para = (inst[13] << 16) | struct.unpack_from('<H', inst, 14)[0]
            sample.sample_offset = para << 4
            length_units = struct.unpack_from('<I', inst, 16)[0]
            loop_start = struct.unpack_from('<I', inst, 20)[0]
            loop_end = struct.unpack_from('<I', inst, 24)[0]
            sample.volume = inst[28]
            sample.dsk = inst[29]  # Preserve instrument-header byte 29 ("dsk") for exact round-trip.
            sample.pack = inst[30]
            sample.flags = inst[31]
            sample.is_stereo = bool(sample.flags & 0x02)
            sample.is_16bit = bool(sample.flags & 0x04)
            sample.c2spd = struct.unpack_from('<I', inst, 32)[0]
            sample._internal = bytes(inst[36:48])

            if sample.pack != 0:
                raise NotImplementedError(
                    f"Packed S3M samples are not supported yet (instrument {inst_idx} in {os.path.basename(fname)})."
                )
            if sample.is_stereo:
                raise NotImplementedError(
                    f"Stereo S3M samples are not supported yet (instrument {inst_idx} in {os.path.basename(fname)})."
                )

            byte_length = length_units * (2 if sample.is_16bit else 1)
            sample.waveform = self._decode_sample_waveform(data, sample.sample_offset, byte_length, sample.is_16bit)

            sample.repeat_point = loop_start
            if sample.flags & 0x01 and loop_end > loop_start:
                sample.repeat_len = loop_end - loop_start
            else:
                sample.repeat_len = 0

            self.samples[inst_idx - 1] = sample

        self._update_n_actual_samples()

    def _decode_sample_waveform(self, data: bytes, offset: int, byte_length: int, is_16bit: bool):
        """Decode signed or unsigned S3M PCM sample data into an array object."""
        if offset == 0 or byte_length == 0:
            return array.array('h' if is_16bit else 'b')
        if offset + byte_length > len(data):
            raise NotImplementedError("Invalid S3M sample data pointer (truncated sample data).")
        raw = data[offset:offset + byte_length]
        if is_16bit and byte_length % 2 != 0:
            raise NotImplementedError("Invalid S3M 16-bit sample length.")
        if self.sample_type != 1:
            raw = _flip_sign(raw, is_16bit)  # unsigned -> signed
        waveform = array.array('h' if is_16bit else 'b')
        waveform.frombytes(raw)
        if is_16bit and sys.byteorder != 'little':
            waveform.byteswap()
        return waveform

    def _load_patterns(self, data: bytes, fname: str) -> None:
        """Load all packed S3M patterns from the file image into in-memory patterns."""
        self.patterns = []
        for pat_idx, pat_offset in enumerate(self.pattern_offsets):
            if pat_offset == 0:
                self.patterns.append(Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, {}))  # empty
                continue
            if pat_offset + 2 > len(data):
                raise NotImplementedError(
                    f"Invalid S3M pattern pointer for pattern {pat_idx} in {os.path.basename(fname)}."
                )
            # The pattern starts with its packed length, which trackers write
            # inconsistently (with or without the two length bytes, or wrong).
            # Like Scream Tracker and OpenMPT, ignore it and read until 64 rows end.
            # Only the stored cells are decoded; the grid is built when first used (see Pattern._from_cells).
            cells: dict[int, dict[int, S3MNote]] = {}
            self._decode_pattern_data(cells, memoryview(data)[pat_offset + 2:])  # no copy
            self.patterns.append(Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, cells))

    def _decode_pattern_data(self, cells: dict[int, dict[int, S3MNote]], packed_data: bytes) -> None:
        """Decode one packed S3M pattern block into ``cells`` (channel -> row -> note)."""
        row = 0
        pos = 0
        while row < self.ROWS and pos < len(packed_data):
            what = packed_data[pos]
            pos += 1
            if what == 0:
                row += 1
                continue

            raw_channel = what & 0x1F
            note_value = None
            instrument_idx = 0
            volume = -1
            effect = ''

            if what & 0x20:
                if pos + 2 > len(packed_data):
                    return
                note_value = packed_data[pos]
                instrument_idx = packed_data[pos + 1]
                pos += 2

            if what & 0x40:
                if pos >= len(packed_data):
                    return
                raw_volume = packed_data[pos]
                volume = raw_volume if raw_volume <= 64 else -1
                pos += 1

            if what & 0x80:
                if pos + 2 > len(packed_data):
                    return
                command = packed_data[pos]
                info = packed_data[pos + 1]
                pos += 2
                if command != 0:
                    # A = 1 ... Z = 26; later commands have no letter and are kept as is
                    letter = chr(ord('A') + command - 1) if command <= 26 else chr(_UNNAMED_EFFECT_BASE + command)
                    effect = f"{letter}{info:02X}"

            compact_channel = self.raw_to_compact_channel.get(raw_channel)
            if compact_channel is None:
                continue

            # A cell stored twice keeps the last one.
            period = self._decode_note_value(note_value) if note_value is not None else ''
            cells.setdefault(compact_channel, {})[row] = S3MNote(instrument_idx, period, effect, volume)

    @staticmethod
    def _align16(payload: bytearray) -> None:
        """Pad a byte buffer to the next 16-byte paragraph boundary."""
        remainder = len(payload) % 16
        if remainder:
            payload.extend(b'\x00' * (16 - remainder))

    def _build_order_list_for_save(self) -> list[int]:
        """Build the raw order list to serialize, preserving explicit S3M markers when possible."""
        order_list = _rebuild_order_list(self.order_list_raw, self.pattern_seq)
        if ORDER_END_MARKER not in order_list:
            order_list.append(ORDER_END_MARKER)
        if len(order_list) > 256:
            raise ValueError(f"Pattern sequence too long ({len(order_list)}). S3M supports up to 256 orders.")
        return order_list

    def _instrument_count_for_save(self) -> int:
        """Return the number of instrument slots that must be serialized."""
        highest_non_empty = 0
        for idx, sample in enumerate(self.samples, start=1):
            if self._sample_slot_used(sample):
                highest_non_empty = idx
        return max(self.instrument_count, highest_non_empty)

    @staticmethod
    def _normalized_order_list(order_list: list[int]) -> list[int]:
        """Strip skip and end markers from a raw S3M order list."""
        normalized: list[int] = []
        for order in order_list:
            if order == 0xFF:
                break
            if order == 0xFE:
                continue
            normalized.append(order)
        return normalized

    @staticmethod
    def _encode_text(text: str, length: int) -> bytes:
        """Encode fixed-width S3M text fields using latin-1 with NUL padding."""
        return _encode_name(text, length)

    def _sample_slot_used(self, sample: S3MSample) -> bool:
        """Return True if a sample slot contains any serializable S3M content."""
        return (
            sample.instrument_type != 0
            or len(sample.waveform) > 0
            or sample.name != ''
            or sample.filename != ''
        )

    def _validate_sample_for_save(self, sample: S3MSample, sample_idx: int) -> None:
        """Reject unsupported S3M sample features before serialization."""
        if sample.is_adlib and len(sample.opl_registers) != 12:
            raise ValueError(f"Sample {sample_idx} is an Adlib instrument: opl_registers must be 12 bytes "
                             f"(got {len(sample.opl_registers)}).")
        if sample.pack != 0:
            raise NotImplementedError(f"Packed S3M samples are not supported yet (sample {sample_idx}).")
        if sample.is_stereo:
            raise NotImplementedError(f"Stereo S3M samples are not supported yet (sample {sample_idx}).")

    def _build_instrument_header(self, sample: S3MSample, sample_paragraph: int) -> bytes:
        """Assemble the 80-byte S3M instrument header for one sample slot."""
        header = bytearray(80)
        instrument_type = 1 if self._sample_slot_used(sample) and (sample.instrument_type == 1 or len(sample.waveform) > 0) else 0
        if sample.instrument_type in {2, 3, 4, 5, 6, 7}:
            instrument_type = sample.instrument_type
        if sample.is_adlib:
            header[:] = getattr(sample, '_adlib_header', b'').ljust(80, b'\x00')[:80]
            if not getattr(sample, '_adlib_header', b''):
                header[76:80] = b'SCRI'
        header[0] = instrument_type
        header[1:13] = self._encode_text(sample.filename, 12)
        if sample.is_adlib:
            header[16:28] = bytes(sample.opl_registers)
            header[28] = max(0, min(64, sample.volume))
            struct.pack_into('<I', header, 32, sample.c2spd)
        elif instrument_type == 1:
            header[13] = (sample_paragraph >> 16) & 0xFF
            struct.pack_into('<H', header, 14, sample_paragraph & 0xFFFF)
            struct.pack_into('<I', header, 16, len(sample.waveform))
            loop_start = sample.repeat_point
            loop_end = sample.repeat_point + sample.repeat_len
            struct.pack_into('<I', header, 20, loop_start)
            struct.pack_into('<I', header, 24, loop_end)
            header[28] = max(0, min(64, sample.volume))
            header[29] = int(getattr(sample, 'dsk', 0)) & 0xFF  # Persist S3M instrument-header byte 29 ("dsk").
            header[30] = sample.pack
            flags = sample.flags & ~0x07
            if sample.repeat_len > 0:
                flags |= 0x01
            if sample.is_stereo:
                flags |= 0x02
            if sample.is_16bit:
                flags |= 0x04
            header[31] = flags
            struct.pack_into('<I', header, 32, sample.c2spd or 8363)
            header[36:48] = getattr(sample, '_internal', b'\x00' * 12)[:12].ljust(12, b'\x00')
            header[76:80] = getattr(sample, '_signature', 'SCRS').encode('latin-1', errors='replace')[:4].ljust(4, b'\x00')
        else:
            header[76:80] = getattr(sample, '_signature', 'SCRS').encode('latin-1', errors='replace')[:4].ljust(4, b'\x00')
        header[48:76] = self._encode_text(sample.name, 28)
        return bytes(header)

    def _sample_byte_length(self, sample: S3MSample) -> int:
        """Return the serialized sample-data length in bytes."""
        unit_size = 2 if sample.is_16bit else 1
        return len(sample.waveform) * unit_size

    def _encode_sample_data(self, sample: S3MSample) -> bytes:
        """Encode an in-memory waveform into S3M PCM bytes."""
        if len(sample.waveform) == 0:
            return b''
        typecode = 'h' if sample.is_16bit else 'b'
        if isinstance(sample.waveform, array.array) and sample.waveform.typecode == typecode:
            # Fast path: the data is already signed 8/16-bit (any other sequence is clipped below).
            waveform = array.array(typecode, sample.waveform)
            if sample.is_16bit and sys.byteorder != 'little':
                waveform.byteswap()
            raw = waveform.tobytes()
            return raw if self.sample_type == 1 else _flip_sign(raw, sample.is_16bit)
        if sample.is_16bit:
            if self.sample_type == 1:
                waveform = array.array('h', (int(value) for value in sample.waveform))
                if sys.byteorder != 'little':
                    waveform.byteswap()
                return waveform.tobytes()
            unsigned_waveform = array.array('H', (max(0, min(65535, int(value) + 32768)) for value in sample.waveform))
            if sys.byteorder != 'little':
                unsigned_waveform.byteswap()
            return unsigned_waveform.tobytes()

        if self.sample_type == 1:
            waveform = array.array('b', (max(-128, min(127, int(value))) for value in sample.waveform))
            return waveform.tobytes()
        unsigned_waveform = array.array('B', (max(0, min(255, int(value) + 128)) for value in sample.waveform))
        return unsigned_waveform.tobytes()

    def _encode_pattern_block(self, pat: Pattern) -> bytes:
        """Encode a pattern into one packed S3M pattern block."""
        packed_data = bytearray()
        for row in range(pat.n_rows):
            for channel in range(pat.n_channels):
                note = pat.data[channel][row]
                raw_channel = self.compact_to_raw_channel[channel]
                have_note_inst = note.period != '' or note.instrument_idx != 0
                have_volume = 0 <= getattr(note, 'volume', -1) <= 64
                have_effect = self._effect_text(note.effect) != ''
                if not have_note_inst and not have_volume and not have_effect:
                    continue
                what = raw_channel
                if have_note_inst:
                    what |= 0x20
                if have_volume:
                    what |= 0x40
                if have_effect:
                    what |= 0x80
                try:
                    note_value = self._encode_note_value(note.period) if have_note_inst else 0
                    command, info = self._encode_effect(note.effect) if have_effect else (0, 0)
                    if not 0 <= note.instrument_idx <= 255:
                        raise ValueError(f"Invalid S3M sample number {note.instrument_idx}.")
                except ValueError as exc:
                    raise _CellError(f"row {row}, channel {channel}: {exc}") from None
                packed_data.append(what)
                if have_note_inst:
                    packed_data.append(note_value)
                    packed_data.append(note.instrument_idx)
                if have_volume:
                    packed_data.append(note.volume)
                if have_effect:
                    packed_data.append(command)
                    packed_data.append(info)
            packed_data.append(0)
        return struct.pack('<H', len(packed_data) + 2) + packed_data

    def _encode_note_value(self, period: str) -> int:
        """Return the S3M note byte of a cell's note: octave in the high nibble, semitone in the low one; 254 off, 255 none."""
        text = self._canonical_note(period)
        if text == '':
            return 255
        if text == 'off':
            return 254
        return (int(text[2]) << 4) | Song.PERIOD_SEQ.index(text[:2])

    def _encode_effect(self, effect: str) -> tuple[int, int]:
        """Return the S3M ``(command, info)`` bytes of a cell's effect (A = 1, ..., Z = 26)."""
        text = self._canonical_effect(effect)
        if text == '':
            return 0, 0
        command = _unnamed_effect_command(text[0])
        if command is None:
            command = ord(text[0]) - ord('A') + 1
        return command, int(text[1:], 16)

    @staticmethod
    def _decode_note_value(note_value: int) -> str:
        """Convert an S3M note byte into a note string or an empty slot marker."""
        if note_value == 255:
            return ''
        if note_value == 254:
            return 'off'
        if note_value >= 0xF0:
            return ''  # other values from 0xF0 up mean no note (OpenMPT)
        # Octave in the high nibble, semitone in the low one. Semitones 12-15 carry
        # into the next octave, as OpenMPT reads them; the top is B-9.
        index = min((note_value >> 4) * 12 + (note_value & 0x0F), 119)
        return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"

    @staticmethod
    def _decode_text(raw: bytes) -> str:
        """Decode an S3M fixed-width text field."""
        return raw.split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' ')

