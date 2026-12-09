"""Support for loading, editing, and saving MOD modules: ProTracker's 4 channels, and 1-32 channel variants."""

from __future__ import annotations
from .song import Song, _InvalidNote, _encode_name, _user_stacklevel
from .types import Sample, Pattern, Note
import array
import contextlib
import copy
import struct
import warnings
from . import _wav
from .playback import TimingSetup, simulate
from .probe import mod_tag_channels
from . import soundtracker as _stk
from .scaling import scaled as _scaling_scaled
from .views import CellView, PlaybackRowView, RowView

__all__ = ['MODSong']



_UNPARSED = object()  # cache-miss marker

class MODSong(Song):

    # What a cell can hold (see Song._canonical_note / _canonical_effect).
    _NOTE_OCTAVES = (2, 8)
    _EFFECT_LETTERS = '0123456789ABCDEF'
    _EFFECT_EXAMPLE = 'F06'
    _CELL_INSTRUMENT_MAX = 31
    _SAVES_FORMAT_TAG = True   # format_tag follows the channel count, as save() writes it
    _CELL_INSTRUMENT_KIND = 'sample'


    ROWS = 64
    CHANNELS = 4        # ProTracker's channel count, and new songs'
    MAX_CHANNELS = 32   # the most a MOD format tag can name (32CH)
    SAMPLES = 31
    MAX_SAMPLE_BYTES = 2 * 65535  # sample lengths are stored in 16-bit words
    PAL_CLOCK = 7093789.2  # Hz, classic Amiga PAL clock used by ProTracker-style MOD timing and period math.
    NTSC_SR = 8287  # Hz, reference C-5 playback rate from the standard MOD period table.
    # Sample rates come from the period table and this clock: C-5 (period 428) plays at
    # _PERIOD_CLOCK / 856 Hz. WAVs are resampled to _C5_RATE. MTM uses the NTSC clock (8363 Hz).
    _PERIOD_CLOCK = PAL_CLOCK
    _C5_RATE = NTSC_SR

    # OpenMPT period table for Tuning 0, Normal
    PERIOD_TABLE = {
        3424: 'C-2', 3232: 'C#2', 3048: 'D-2', 2880: 'D#2', 2712: 'E-2', 2560: 'F-2', 2416: 'F#2', 2280: 'G-2',
        2152: 'G#2', 2032: 'A-2', 1920: 'A#2', 1812: 'B-2',
        1712: 'C-3', 1616: 'C#3', 1524: 'D-3', 1440: 'D#3', 1356: 'E-3', 1280: 'F-3', 1208: 'F#3', 1140: 'G-3',
        1076: 'G#3', 1016: 'A-3', 960: 'A#3', 906: 'B-3',
        856: 'C-4', 808: 'C#4', 762: 'D-4', 720: 'D#4', 678: 'E-4', 640: 'F-4', 604: 'F#4', 570: 'G-4', 538: 'G#4',
        508: 'A-4', 480: 'A#4', 453: 'B-4',
        428: 'C-5', 404: 'C#5', 381: 'D-5', 360: 'D#5', 339: 'E-5', 320: 'F-5', 302: 'F#5', 285: 'G-5', 269: 'G#5',
        254: 'A-5', 240: 'A#5', 226: 'B-5',
        214: 'C-6', 202: 'C#6', 190: 'D-6', 180: 'D#6', 170: 'E-6', 160: 'F-6', 151: 'F#6', 143: 'G-6', 135: 'G#6',
        127: 'A-6', 120: 'A#6', 113: 'B-6',
        107: 'C-7', 101: 'C#7', 95: 'D-7', 90: 'D#7', 85: 'E-7', 80: 'F-7', 75: 'F#7', 71: 'G-7', 67: 'G#7', 63: 'A-7',
        60: 'A#7', 56: 'B-7',
        53: 'C-8', 50: 'C#8', 47: 'D-8', 45: 'D#8', 42: 'E-8', 40: 'F-8', 37: 'F#8', 35: 'G-8', 33: 'G#8', 31: 'A-8',
        30: 'A#8', 28: 'B-8'
    }

    INV_PERIOD_TABLE = {value: key for key, value in PERIOD_TABLE.items()}
    _SORTED_PERIODS = sorted(PERIOD_TABLE, reverse=True)  # for the nearest-note lookup

    @property
    def n_channels(self) -> int:
        """Number of channels: 4 for ProTracker modules, 1-32 for multi-channel ones (``6CHN``, ``8CHN``, ``16CH``, ...)."""
        return self._n_channels

    @property
    def file_extension(self) -> str:
        """File extension used when saving MOD songs."""
        return 'mod'

    def __init__(self):
        """
        Initializes the song with one empty pattern and an empty sample bank.
        This way, the song can be immediately saved as a valid module file.
        """
        super().__init__()

        self._n_channels = MODSong.CHANNELS
        self.patterns = [Pattern(n_rows=MODSong.ROWS, n_channels=MODSong.CHANNELS)]
        self.pattern_seq = [0]
        
        # MOD files store samples directly (notes reference samples by index).
        # We always store the maximum allowed slots, possibly with empty slots.
        self.samples = [Sample() for _ in range(MODSong.SAMPLES)]
        self.n_actual_samples = 0  # The number of non-empty samples present in the song.
        self._restart_position_raw = 127
        self._magic = "M.K."  # format tag read from the file; decides the old-timing heuristic
        # 15-sample Soundtracker modules (no tag): the version OpenMPT's heuristics
        # guess, and whether Exy cells are auto volume slides. None for 31-sample MODs.
        self._stk_version: int | None = None
        self._stk_auto_slides = False
        self._stk_order_tail = b''  # orders past the song length, kept for saving
        # Problems found while loading a damaged file (parts that are missing or cut short).
        self.load_warnings: list[str] = []

        # Mutation-versioned caches for MOD sample-memory resolution.
        self._resolution_version = 0
        self._resolved_sequence_cache_version = -1
        self._resolved_reachable_cache_version = -1
        self._resolved_sequence_cells: dict[tuple[int, int, int], int] = {}
        self._resolved_sequence_first_use: list[int] = []
        self._resolved_reachable_cells: dict[tuple[int, int], int] = {}
        self._resolved_reachable_first_use: list[int] = []
        self._resolved_reachable_rows: tuple[PlaybackRowView, ...] = ()

    def _update_n_actual_samples(self) -> None:
        """Refresh the cached count of non-empty sample slots."""
        self.n_actual_samples = sum(1 for sample in self.samples if len(sample.waveform) > 0)

    def _on_mutation(self) -> None:
        """Invalidate MOD resolved-sample caches after note/sequence mutations."""
        self._resolution_version += 1

    def _resolve_cell_instrument(self, raw_sample: int, period: str, latched_sample: int) -> tuple[int, int]:
        return self._resolve_effective_sample(raw_sample, period, latched_sample)

    @staticmethod
    def _resolve_effective_sample(raw_sample: int, period: str, latched_sample: int) -> tuple[int, int]:
        """Resolve a MOD cell's effective sample under channel-local sample memory.

        MOD cells can omit the raw sample nibble while still specifying a note
        period. In that case playback reuses the most recently latched sample in
        the same channel. The returned tuple contains both the effective sample
        for the current cell and the updated latched sample for the next cell.
        """
        if raw_sample > 0:
            latched_sample = raw_sample
        if period != '':
            if raw_sample > 0:
                return raw_sample, latched_sample
            return latched_sample, latched_sample
        return raw_sample, latched_sample

    def _ensure_sequence_resolution_cache(self) -> None:
        """Build or reuse the sequence-scope effective-sample cache."""
        if self._resolved_sequence_cache_version == self._resolution_version:
            return
        latched = [0] * self.n_channels
        cells: dict[tuple[int, int, int], int] = {}
        seen: set[int] = set()
        first_use: list[int] = []

        for sequence_idx, pattern_idx in enumerate(self.pattern_seq):
            if pattern_idx < 0 or pattern_idx >= len(self.patterns):
                continue
            pat = self.patterns[pattern_idx]
            n_channels = min(pat.n_channels, self.n_channels)
            data = pat.data
            for row in range(pat.n_rows):
                for channel in range(n_channels):
                    note = data[channel][row]
                    raw_sample = int(getattr(note, 'instrument_idx', 0))
                    period = getattr(note, 'period', '')
                    effective_sample, latched[channel] = self._resolve_effective_sample(
                        raw_sample,
                        period,
                        latched[channel],
                    )
                    cells[(sequence_idx, row, channel)] = effective_sample
                    used_sample = effective_sample if period != '' else raw_sample
                    if used_sample > 0 and used_sample not in seen:
                        seen.add(used_sample)
                        first_use.append(used_sample)

        self._resolved_sequence_cells = cells
        self._resolved_sequence_first_use = first_use
        self._resolved_sequence_cache_version = self._resolution_version

    def _ensure_reachable_resolution_cache(self) -> None:
        """Build or reuse the reachable-scope effective-sample cache."""
        if self._resolved_reachable_cache_version == self._resolution_version:
            return
        played_rows = tuple(self.iter_playback_rows())
        latched = [0] * self.n_channels
        cells: dict[tuple[int, int], int] = {}
        seen: set[int] = set()
        first_use: list[int] = []

        for played_row in played_rows:
            pattern_idx = played_row.pattern_idx
            if pattern_idx < 0 or pattern_idx >= len(self.patterns):
                continue
            pat = self.patterns[pattern_idx]
            row = played_row.row
            if row < 0 or row >= pat.n_rows:
                continue
            n_channels = min(pat.n_channels, self.n_channels)
            data = pat.data
            for channel in range(n_channels):
                note = data[channel][row]
                raw_sample = int(getattr(note, 'instrument_idx', 0))
                period = getattr(note, 'period', '')
                effective_sample, latched[channel] = self._resolve_effective_sample(
                    raw_sample,
                    period,
                    latched[channel],
                )
                cells[(played_row.visit_idx, channel)] = effective_sample
                used_sample = effective_sample if period != '' else raw_sample
                if used_sample > 0 and used_sample not in seen:
                    seen.add(used_sample)
                    first_use.append(used_sample)

        self._resolved_reachable_cells = cells
        self._resolved_reachable_first_use = first_use
        self._resolved_reachable_rows = played_rows
        self._resolved_reachable_cache_version = self._resolution_version

    @staticmethod
    def period_to_note(period_value: int) -> str:
        """Convert a raw MOD period value into note text."""
        if period_value not in MODSong.PERIOD_TABLE:
            raise ValueError(f"Unknown period value {period_value}.")
        return MODSong.PERIOD_TABLE[period_value]

    @staticmethod
    def note_to_period(note_str: str) -> int:
        """Convert note text into a raw MOD period value."""
        if note_str not in MODSong.INV_PERIOD_TABLE:
            raise ValueError(f"Unknown MOD note {note_str!r}.")
        return MODSong.INV_PERIOD_TABLE[note_str]

    _DIFF_SKIP = Song._DIFF_SKIP | {'n_actual_samples'}
    _DIFF_PRIVATE = {**Song._DIFF_PRIVATE, '_magic': 'format_tag', '_restart_position_raw': 'restart_position_raw',
                     '_stk_version': 'soundtracker_version', '_stk_auto_slides': 'soundtracker_auto_slides'}

    def copy(self) -> MODSong:
        """
        Creates a deep copy of this song.
        
        :return: A new MODSong instance with all data copied.
        """
        new_song = MODSong()
        new_song.artist = self.artist
        new_song.songname = self.songname
        new_song.patterns = copy.deepcopy(self.patterns)
        new_song.pattern_seq = copy.deepcopy(self.pattern_seq)
        new_song.samples = copy.deepcopy(self.samples)
        new_song.n_actual_samples = self.n_actual_samples
        new_song._restart_position_raw = self._restart_position_raw
        new_song._magic = self._magic
        new_song._n_channels = self._n_channels
        new_song._stk_version = self._stk_version
        new_song._stk_auto_slides = self._stk_auto_slides
        new_song._stk_order_tail = self._stk_order_tail
        new_song._muted_channels = self._muted_channels

        return new_song

    @property
    def restart_position(self) -> int | None:
        """Return normalized MOD restart position (127 maps to None)."""
        return self.get_restart_position(raw=False)

    def get_restart_position(self, raw: bool = False) -> int | None:
        """Return MOD restart position as raw header byte or normalized value."""
        value = self._restart_position_raw
        if raw:
            return value
        if value == 127:
            return None
        return value

    def _view_restart_position(self) -> int | None:
        return self._played_restart()

    def _played_restart(self) -> int:
        """The order playback restarts at, as OpenMPT reads the header byte."""
        if self._stk_version is not None:
            return 0  # Soundtracker's byte is a tempo
        restart = self._restart_position_raw
        if restart > len(self.pattern_seq) - 1 or restart == 0x78:
            return 0  # 0x78 is Soundtracker's tempo byte, 127 means "none"
        return restart

    # MOD has no header speed or tempo: a song starts at speed 6, tempo 125, and
    # `Fxx` effects on its first row set other values.

    @property
    def default_speed(self) -> int:
        """Ticks per row the song starts with (6 unless the first row sets another with ``Fxx``)."""
        first = next(self.iter_playback_rows(), None)
        return first.speed if first is not None else 6

    @property
    def default_tempo(self) -> int:
        """Tempo (BPM) the song starts with (125 unless the first row sets another with ``Fxx``)."""
        first = next(self.iter_playback_rows(), None)
        return round(first.tempo) if first is not None else 125

    def set_default_speed(self, speed: int) -> None:
        """Make the song start at ``speed`` ticks per row (1-31) with an ``Fxx`` on its first row.

        See :meth:`set_default_tempo`.
        """
        self._refuse_soundtracker("set_default_speed")
        self._set_first_row_f(speed, 1, 31, "speed")

    def _patterns_renumbered(self, mapping: dict[int, int]) -> None:
        # Orders past a Soundtracker song's length: keep those whose pattern stays.
        if self._stk_order_tail:
            tail = []
            for order in self._stk_order_tail:
                if order not in mapping:
                    break
                tail.append(mapping[order])
            self._stk_order_tail = bytes(tail)

    def _refuse_soundtracker(self, what: str) -> None:
        if self._stk_version is not None:
            raise NotImplementedError(f"{what}: Soundtracker effects differ from ProTracker's; "
                                      "call convert_to_31_samples() first.")

    def _tracker_text(self) -> str:
        return self.soundtracker_version or ''

    def set_default_tempo(self, bpm: int) -> None:
        """Make the song start at ``bpm`` (32-255) with an ``Fxx`` on its first row.

        MOD files store no starting speed or tempo, so this writes the effect on
        row 0 of the first order's pattern: it updates the ``Fxx`` already setting
        the tempo there, or uses the first channel with an empty effect. That
        pattern sets the tempo again each time it is played.

        :raises ValueError: ``bpm`` is out of range, or every channel on that row holds another effect.
        :raises NotImplementedError: A 15-sample Soundtracker module (see :meth:`convert_to_31_samples`).
        """
        self._refuse_soundtracker("set_default_tempo")
        self._set_first_row_f(bpm, 32, 255, "tempo")

    def _check_tempo_scalable(self) -> None:
        self._refuse_soundtracker("scale_tempo")
        if self._uses_vblank_timing():
            raise ValueError("This module plays with VBlank timing (every Fxx sets the speed), "
                             "so it has no tempo to scale.")

    def _check_tempo_scaled(self) -> None:
        if self._uses_vblank_timing():
            raise ValueError("With the scaled tempos this module would play with VBlank timing "
                             "(see the timing notes in the README); try a factor closer to 1.")

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        if not self.pattern_seq:
            return None
        pat = self._get_sequence_pattern(0)
        effects = [pat.data[ch][0].effect for ch in range(pat.n_channels)]
        if any(e[:1] == 'F' and int(e[1:], 16) >= 0x20 for e in effects if len(e) == 3):
            return None  # the first row sets the tempo: scaled with the other commands
        new = _scaling_scaled(125, factor)
        if new == 125:
            return None
        if not 32 <= new <= 255:
            errors.append(f"the starting tempo 125 would become {new} (expected 32-255)")
            return None
        if not all(effects):
            return lambda: self._set_first_row_f(new, 32, 255, "tempo")
        free = next(((row, ch) for row in range(1, pat.n_rows) for ch in range(pat.n_channels)
                     if not pat.data[ch][row].effect), None)
        if free is None:
            errors.append("the first pattern has no free effect column for the starting tempo")
            return None
        row, ch = free
        notes.append(f"row 0 of the first pattern has an effect on every channel: the starting tempo ({new}) "
                     f"is set on row {row} (channel {ch}), so the rows before it keep tempo 125")

        def write() -> None:
            pat.data[ch][row].effect = f"F{new:02X}"
        return write

    def _set_first_row_f(self, value: int, lo: int, hi: int, what: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise ValueError(f"Invalid MOD {what} {value!r} (expected {lo}-{hi}).")
        pat = self._get_sequence_pattern(0)
        same_kind = [ch for ch in range(pat.n_channels)
                     if pat.data[ch][0].effect[:1] == 'F' and lo <= int(pat.data[ch][0].effect[1:], 16) <= hi]
        free = [ch for ch in range(pat.n_channels) if pat.data[ch][0].effect == '']
        if not same_kind and not free:
            raise ValueError(f"Row 0 of the first pattern has an effect on every channel; "
                             f"free one to set the starting {what}.")
        channel = same_kind[-1] if same_kind else free[0]  # with several, the rightmost acts last
        pat.data[channel][0].effect = f"F{value:02X}"
        self._on_mutation()

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set MOD restart position as normalized value or raw header byte."""
        if position is None:
            self._restart_position_raw = 127
            return
        if not isinstance(position, int):
            raise TypeError(f"Invalid restart position type {type(position).__name__} (expected int or None).")
        if position < 0 or position > 255:
            raise ValueError(f"Invalid restart position {position} (expected 0-255).")
        if raw:
            self._restart_position_raw = position
            return
        self._restart_position_raw = position

    '''
    -------------------------------------
    IMPORT AND EXPORT
    -------------------------------------
    '''

    def load(self, fname: str, verbose: bool = False, *, metadata_from_filename: bool = False):
        """
        Loads a song from a standard MOD file.

        :param fname: The path to the module file.
        :param verbose: True to print progress messages (default: quiet).
        :param metadata_from_filename: When True, override metadata after load
            using ``artist - title`` parsing from the file path. By default,
            metadata is read from MOD file bytes.
        :return: None.
        """

        if verbose:
            print(f'Loading {fname}... ', end='', flush=True)

        self.load_warnings = []
        with contextlib.nullcontext(bytearray(self._read_module(fname))) as data:
            if len(data) < 1084 and not _stk.looks_like_soundtracker(data):
                raise NotImplementedError(f"Invalid MOD file (truncated header, {len(data)} bytes).")

            def _decode_header_bytes(raw: bytes) -> str:
                # 8-bit text, as trackers read it; save() writes it back byte for byte.
                return bytes(raw).decode('latin-1')

            self.artist = ""  # MOD files store no artist
            self.songname = _decode_header_bytes(bytes(data[:20])).rstrip('\x00')

            magic_string = _decode_header_bytes(data[1080:1080 + 4])
            n_channels = mod_tag_channels(magic_string)
            if n_channels is None and _stk.looks_like_soundtracker(data):
                self._load_soundtracker(data)
                if metadata_from_filename:
                    self.artist, self.songname = Song.artist_songname_from_filename(fname)
                self._on_mutation()
                if verbose:
                    print('done.')
                return
            self._stk_version = None
            self._stk_auto_slides = False
            self._stk_order_tail = b''
            if n_channels is None:  # non-standard mod file
                raise NotImplementedError(f"Not a supported MOD file: the format tag at byte 1080 is {magic_string!r} "
                                          "(supported: 31-sample MODs tagged M.K., M!K!, M&K!, N.T., FLT4, FLT8, "
                                          "OKTA, OCTA, CD61, CD81, xCHN, xxCH, xxCN or TDZx).")
            self._magic = magic_string
            self._n_channels = n_channels
            flt8 = magic_string in ('FLT8', 'EXO8')  # StarTrekker: each pattern is two 4-channel halves
            pattern_bytes = MODSong.ROWS * n_channels * 4

            # ----------------------------
            # Load pattern preamble data
            # ----------------------------

            song_length = data[950]  # song length in patterns
            self._restart_position_raw = data[951]
            self.pattern_seq = [0] * song_length

            orders = list(data[952:952 + 128])
            if flt8:
                # FLT8 orders name 4-channel halves: 0, 2, 4, ... (values from 128 are not patterns)
                orders = [x // 2 if x < 128 else x for x in orders]
            for p in range(song_length):
                self.pattern_seq[p] = orders[p]

            # The file stores patterns 0 to the highest one the order table names. Like
            # OpenMPT, count all 128 entries (entries past the song length can name
            # "hidden" patterns), unless the file size fits only the patterns the song uses.
            used_patterns = max(self.pattern_seq, default=0) + 1
            listed_patterns = max((x for x in orders if x < 128), default=0) + 1
            sample_bytes = sum(2 * int.from_bytes(data[42 + i * 30:44 + i * 30], byteorder='big', signed=False)
                               for i in range(MODSong.SAMPLES))
            fits_used = len(data) & ~1 == 1084 + used_patterns * pattern_bytes + sample_bytes  # (odd sizes: a stray byte)
            n_unique_patterns = used_patterns if fits_used else listed_patterns
            if 1084 + n_unique_patterns * pattern_bytes > len(data):
                self.load_warnings.append("The file ends inside the pattern data; the missing part is empty.")
            
            self.patterns = []

            # ----------------------------
            # Load sample data
            # ----------------------------

            sample_lengths = [0] * MODSong.SAMPLES
            self.n_actual_samples = 0

            self.samples = [Sample() for _ in range(MODSong.SAMPLES)]

            # all the waveforms are stored right after the pattern data
            waveform_idx = 1084 + n_unique_patterns * pattern_bytes

            for i in range(MODSong.SAMPLES):

                idx = 20 + i * 30 + 22
                sample_lengths[i] = 2 * int.from_bytes(data[idx:idx + 2], byteorder='big', signed=False)

                # some docs say this is equivalent to sample length = 0. not dealing with this now.
                assert sample_lengths[i] != 1

                if sample_lengths[i] > 0:
                    self.n_actual_samples += 1

                smp = Sample()
                smp.name = _decode_header_bytes(data[idx - 22:idx].rstrip(b'\x00'))

                # Lower four bits are the finetune value, stored as a signed 4-bit number.
                # The upper four bits are not used.
                smp.finetune = data[idx + 2]
                smp.finetune &= 0x0F

                # Volume range is 0x00-0x40 (or 0-64 decimal)
                smp.volume = data[idx + 3]

                smp.repeat_point = 2 * int.from_bytes(data[idx + 4:idx + 6], byteorder='big', signed=False)
                smp.repeat_len = 2 * int.from_bytes(data[idx + 6:idx + 8], byteorder='big', signed=False)

                # The digitized samples are raw 8-bit signed data.

                if sample_lengths[i] == 0:
                    smp.waveform = array.array('b')
                else:
                    raw = bytes(data[waveform_idx:waveform_idx + sample_lengths[i]])
                    if len(raw) < sample_lengths[i]:
                        self.load_warnings.append(
                            f"Sample {i + 1} is cut short by the end of the file; the missing part is silent.")
                        raw = raw.ljust(sample_lengths[i], b'\x00')
                    smp.waveform = array.array('b', raw)  # raw signed 8-bit values
                    waveform_idx += sample_lengths[i]

                self.samples[i] = smp

            # Data after the last sample (some files have a few stray bytes) is ignored, as in OpenMPT.

            # ----------------------------
            # Load pattern data
            # ----------------------------

            for p in range(n_unique_patterns):

                pat = Pattern(MODSong.ROWS, n_channels)
                grid = pat.data

                for r in range(MODSong.ROWS):
                    for c in range(n_channels):

                        # byte index
                        if flt8:  # channels 0-3 of all rows, then channels 4-7
                            idx = p * pattern_bytes + (c // 4) * 1024 + r * 16 + (c % 4) * 4
                        else:
                            idx = p * pattern_bytes + r * n_channels * 4 + c * 4

                        # a full 4-byte slot in the current channel, e.g. "C-5 11 F06"
                        note_raw = bytes(data[1084 + idx:1084 + idx + 4]).ljust(4, b'\x00')  # past the end: empty
                        grid[c][r] = MODSong._decode_cell(note_raw)

                self.patterns.append(pat)

            region = data[1084:1084 + n_unique_patterns * pattern_bytes]
            if any(b & 0xE0 for b in region[0::4]):
                self.load_warnings.append(
                    "Some cells set the unused top bits of the sample number (damaged data?); "
                    "they are ignored, as OpenMPT does, and not saved.")

        if metadata_from_filename:
            self.artist, self.songname = Song.artist_songname_from_filename(fname)

        self._on_mutation()
        if verbose:
            print('done.')

    @staticmethod
    def _decode_cell(note_raw: bytes) -> Note:
        """Build a note from a 4-byte MOD cell."""
        note = Note()
        note.instrument_idx = MODSong.get_sample_from_note(note_raw)
        note.period = MODSong.get_period_from_note(note_raw)
        e_type, e_param = MODSong.get_effect_from_note(note_raw)
        if e_type != 0 or e_param != 0:
            note.effect = f"{e_type:X}{e_param:02X}"
        return note

    def _load_soundtracker(self, data: bytes) -> None:
        """Read a 15-sample Soundtracker module (see ``nodmod.soundtracker``)."""
        total = sum(2 * _stk.sample_header(data, i)[1] for i in range(15))
        n_patterns = _stk.pattern_count(data, total)
        if n_patterns is None:
            raise NotImplementedError("Not a supported MOD file: too short for the Soundtracker module its header describes.")
        try:
            self._stk_version, self._stk_auto_slides = _stk.guess_version(data, n_patterns)
        except ValueError as exc:
            raise NotImplementedError(f"Not a supported MOD file: {exc}") from None
        self._magic = ''
        self._n_channels = 4
        song_length = data[470]
        self._restart_position_raw = data[471]  # the tempo byte (see soundtracker_tempo)
        self.pattern_seq = list(data[472:472 + song_length])
        self._stk_order_tail = bytes(data[472 + song_length:600])
        self.samples = [Sample() for _ in range(MODSong.SAMPLES)]
        offset = _stk.HEADER_SIZE + n_patterns * _stk.PATTERN_SIZE
        for i in range(15):
            name, length, finetune, volume, loop_start, loop_words = _stk.sample_header(data, i)
            smp = Sample()
            smp.name = name.rstrip(b'\x00').decode('latin-1')
            smp.finetune = finetune & 0x0F
            smp.volume = volume
            smp.repeat_point = loop_start  # in bytes here (ProTracker stores words)
            smp.repeat_len = 2 * loop_words
            raw = bytes(data[offset:offset + 2 * length])
            if len(raw) < 2 * length:
                self.load_warnings.append(f"Sample {i + 1} is cut short by the end of the file; the missing part is silent.")
                raw = raw.ljust(2 * length, b'\x00')
            smp.waveform = array.array('b', raw)
            offset += 2 * length
            self.samples[i] = smp
        self._update_n_actual_samples()
        self.patterns = []
        for p in range(n_patterns):
            pat = Pattern(MODSong.ROWS, 4)
            grid = pat.data
            base = _stk.HEADER_SIZE + p * _stk.PATTERN_SIZE
            if base + _stk.PATTERN_SIZE > len(data):
                self.load_warnings.append("The file ends inside the pattern data; the missing part is empty.")
            for r in range(MODSong.ROWS):
                for c in range(4):
                    cell = bytes(data[base + r * 16 + c * 4:base + r * 16 + c * 4 + 4]).ljust(4, b'\x00')
                    grid[c][r] = MODSong._decode_cell(cell)
            self.patterns.append(pat)

    @property
    def n_sample_slots(self) -> int:
        """31, or 15 for a 15-sample Soundtracker module (saved back with 15; see :meth:`convert_to_31_samples`)."""
        return 15 if self._stk_version is not None else MODSong.SAMPLES

    @property
    def soundtracker_version(self) -> str | None:
        """For a 15-sample module, the Soundtracker version that probably wrote it (as OpenMPT guesses), else None.

        The version decides what some effects mean (see ``nodmod.soundtracker.played_effect``):
        Ultimate Soundtracker knows only ``1xy`` arpeggio and ``2xy`` pitch bend, and later
        versions read ``Dxy`` as a volume slide. Cells keep the effects as stored.
        """
        return None if self._stk_version is None else _stk.VERSIONS[self._stk_version]

    @property
    def soundtracker_tempo(self) -> float | None:
        """For a 15-sample module, the tempo its header byte gives (125 by default; CIA timing otherwise), else None."""
        if self._stk_version is None:
            return None
        title = self.songname.encode('latin-1', 'replace').ljust(20, b'\x00')  # as stored: NUL-padded
        return _stk.cia_tempo(self._restart_position_raw, title)

    def convert_to_31_samples(self) -> None:
        """Turn a 15-sample Soundtracker module into a 31-sample ProTracker one (``M.K.``) that plays the same.

        Effects are rewritten to what they mean in the module's Soundtracker version
        (see :attr:`soundtracker_version`; ``Exy`` auto volume slides become one-row
        ``Axy`` slides), a header tempo becomes an ``Fxx`` on the first row (the nearest
        whole BPM, so a CIA tempo such as 108.48 plays a little differently), loop
        starts stay where they are, and the sample data before a loop start, which
        Soundtracker never plays, is cut off. Does nothing for a 31-sample module.
        """
        if self._stk_version is None:
            return
        converted = self.copy()  # converted aside, so a failure leaves the song as it was
        converted._convert_soundtracker()
        self.__dict__.update(converted.__dict__)

    def _convert_soundtracker(self) -> None:
        tempo = self.soundtracker_tempo
        for pat in self.patterns:
            for column in pat.data:
                for note in column:
                    if note.effect:
                        effect = _stk.played_effect(note.effect, self._stk_version, self._stk_auto_slides)
                        note.effect = '' if effect in ('F00',) else effect
        for smp in self.samples:
            smp.finetune = 0  # Soundtracker has no finetune; OpenMPT ignores the byte
            if smp.repeat_len > 2 and 0 < smp.repeat_point < len(smp.waveform):
                smp.waveform = smp.waveform[smp.repeat_point:]
                smp.repeat_point = 0
        self._stk_version = None
        self._stk_auto_slides = False
        self._stk_order_tail = b''
        self._magic = 'M.K.'
        self._restart_position_raw = 127
        self._on_mutation()
        if tempo is not None and round(tempo) != 125:
            self._set_first_row_f(max(32, min(255, round(tempo))), 32, 255, "tempo")

    def save(self, fname: str, verbose: bool = False, *, validate_samples: bool = False):
        """
        Saves the song as a standard MOD file.

        :param fname: Complete file path.
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds.
        :return: None.
        """

        if verbose:
            print(f'Saving to {fname}... ', end='', flush=True)

        if validate_samples:
            self.validate_samples()

        if len(self.pattern_seq) == 0:
            raise ValueError("A MOD song needs at least one order (see add_to_sequence / set_sequence).")
        if len(self.pattern_seq) > 128 or len(self.patterns) > 128:
            raise OverflowError(f"Too many patterns (sequence: {len(self.pattern_seq)}, unique: {len(self.patterns)}). MOD supports up to 128.")

        data = bytearray()

        str_to_bytes_padded = _encode_name

        # ----------------------------
        # Write the song title
        # ----------------------------

        data += str_to_bytes_padded(self.songname, 20)

        # ----------------------------
        # Write the sample headers
        # ----------------------------

        stk = self._stk_version is not None
        if stk:
            extra = [s + 1 for s in range(15, MODSong.SAMPLES) if len(self.samples[s].waveform)]
            used = [n for n in self._note_numbers_used(MODSong.SAMPLES) if n > 15]
            if extra or used:
                raise ValueError(f"A 15-sample Soundtracker module cannot hold samples past 15 "
                                 f"(found {extra or used}); call convert_to_31_samples() first.")
        for s in range(15 if stk else MODSong.SAMPLES):

            smp = self.samples[s]

            data += str_to_bytes_padded(smp.name, 22)

            # A brief note on the maximum sample length.
            # The two bytes encode the sample length in terms of number of words.
            # This means that 2^16 = 64K is the maximum length in words, i.e. 128K in bytes.

            n_words = (len(smp.waveform) + 1) // 2  # an odd last byte is padded with 0
            if 2 * n_words > MODSong.MAX_SAMPLE_BYTES:
                raise ValueError(f"Sample {s + 1} is {len(smp.waveform)} bytes long; "
                                 f"MOD samples hold at most {MODSong.MAX_SAMPLE_BYTES}.")
            data += n_words.to_bytes(2, byteorder='big', signed=False)

            data += ((smp.finetune << 4) >> 4).to_bytes(1, byteorder='big', signed=False)

            if smp.volume > 64:
                warnings.warn(f"Truncating max sample volume from {smp.volume} to 64.",
                              UserWarning, stacklevel=_user_stacklevel())
            data += min(smp.volume, 64).to_bytes(1, byteorder='big', signed=False)

            loop_start = smp.repeat_point if stk else smp.repeat_point // 2  # Soundtracker: bytes
            data += int(loop_start).to_bytes(2, byteorder='big', signed=False)
            data += int(smp.repeat_len / 2).to_bytes(2, byteorder='big', signed=False)

        # ----------------------------
        # Write the song sequence
        # ----------------------------

        data += len(self.pattern_seq).to_bytes(1, byteorder='big', signed=False)
        data += int(self._restart_position_raw).to_bytes(1, byteorder='big', signed=False)
        tag = '' if stk else self._tag_for_save()
        flt8 = tag in ('FLT8', 'EXO8')
        orders = [2 * x for x in self.pattern_seq] if flt8 else list(self.pattern_seq)
        tail = list(self._stk_order_tail[:128 - len(orders)]) if stk else []
        if any(x >= len(self.patterns) for x in tail):
            tail = []  # the tail named patterns that are gone
        data += bytearray(orders) + bytearray(tail) + bytearray(128 - len(orders) - len(tail))
        data += tag.encode('latin-1')
        last_pattern = max(orders + tail) if not flt8 else max(self.pattern_seq)

        # ----------------------------
        # Write the pattern data
        # ----------------------------

        for p in range(len(self.patterns)):

            if p > last_pattern:  # the file stores the patterns up to the highest one an order names
                break

            pat = self.patterns[p]

            if len(pat.data) != self.n_channels:
                raise NotImplementedError(f"Pattern {p} has {len(pat.data)} channels (the song has {self.n_channels}).")

            if len(pat.data[0]) != MODSong.ROWS:
                raise NotImplementedError(f"Cannot save MOD with {len(pat.data[0])} rows (expected 64).")

            # FLT8 stores channels 0-3 of all rows, then channels 4-7.
            cells = ([(r, c) for half in (0, 4) for r in range(MODSong.ROWS) for c in range(half, half + 4)] if flt8
                     else [(r, c) for r in range(MODSong.ROWS) for c in range(self.n_channels)])
            for r, c in cells:
                note = pat.data[c][r]

                try:
                    effect = self._canonical_effect(note.effect)
                    period = self._canonical_note(note.period)
                    self._check_cell_instrument(note.instrument_idx)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Pattern {p}, row {r}, channel {c}: {exc}") from None
                # A cell is 4 bytes: sample number split over the high nibbles of
                # bytes 0 and 2, 12-bit period, effect command nibble and parameter.
                efx_type = int(effect[0], 16) if effect else 0
                efx_param = int(effect[1:], 16) if effect else 0
                pd = MODSong.INV_PERIOD_TABLE[period] if period else 0

                note_raw = bytearray(4)
                note_raw[0] = (note.instrument_idx & 0xF0) | ((pd & 0xF00) >> 8)
                note_raw[1] = pd & 0xFF
                note_raw[2] = ((note.instrument_idx & 0x0F) << 4) | efx_type
                note_raw[3] = efx_param

                data += note_raw

        # ----------------------------
        # Write the sample data
        # ----------------------------

        for smp in self.samples:
            data += bytearray(smp.waveform)
            if len(smp.waveform) % 2:
                data += b'\x00'  # lengths are whole words

        # ----------------------------
        # Write the raw data to file
        # ----------------------------

        with open(fname, 'bw') as mod_file:
            mod_file.write(bytes(data))

        if verbose:
            print('done.')

    # Alias for backwards compatibility
    
    '''
    -------------------------------------
    SONG
    -------------------------------------
    '''

    '''
    -------------------------------------
    SAMPLES AND INSTRUMENTS
    -------------------------------------
    '''

    def load_sample(self, fname: str, sample_idx: int | None = None) -> tuple[int, Sample]:
        """
        Loads a sample from a WAV file, and stores it at the given sample index.

        Stereo audio is mixed to mono and reduced to 8 bits, and the audio is
        resampled to the rate ``C-5`` plays samples at (``NTSC_SR``, 8287 Hz; MTM
        8363 Hz), so the note ``C-5`` plays it at its original pitch.

        :param fname: The complete file path to the .wav file.
        :param sample_idx: The destination 1-based sample index, or None to use the next empty slot.
        :return: A tuple (int, Sample) containing:
                 - the index of the added sample, from 1 to 31
                 - the corresponding sample object
        """
        if sample_idx is not None and (sample_idx <= 0 or sample_idx > self.SAMPLES):
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")
        
        if sample_idx is None:
            for i in range(self.SAMPLES):
                if len(self.samples[i].waveform) == 0:
                    sample_idx = i + 1
                    break
            if sample_idx is None:
                raise ValueError(f"No empty sample slots available (1-{self.SAMPLES} are full).")

        self.samples[sample_idx - 1] = self._sample_from_wav(fname)  # all other attributes reset
        self._update_n_actual_samples()

        return sample_idx, self.samples[sample_idx - 1]

    def _sample_from_wav(self, fname) -> Sample:
        """A new sample holding a WAV's audio, mono, 8-bit, at the rate ``C-5`` plays samples at."""
        rate = self._C5_RATE
        audio = _wav.resample(_wav.to_mono(_wav.read_wav(fname)), rate)
        waveform = _wav.to_array(_wav.to_width(audio, 1))
        if len(waveform) > self.MAX_SAMPLE_BYTES:
            raise ValueError(
                f"{fname!r} is {len(waveform) / rate:.1f} s long at {rate} Hz; "
                f"{type(self).__name__.removesuffix('Song')} samples hold at most {self.MAX_SAMPLE_BYTES} bytes "
                f"({self.MAX_SAMPLE_BYTES / rate:.1f} s).")
        smp = Sample()
        smp.waveform = waveform
        return smp

    def _sample_frame_limit(self, is_16bit: bool) -> int | None:
        return self.MAX_SAMPLE_BYTES // (2 if is_16bit else 1)

    def load_sample_from_raw(self, raw_samples: list[float], sample_idx: int | None = None,
                             input_sr: int | None = None) -> tuple[int, Sample]:
        """
        Loads a sample from a raw list of samples, and stores it at the given sample index.
        The raw samples should be a mono list of normalized float values in the range [-1.0, 1.0].

        If the sample rate is different from the rate ``C-5`` plays samples at (``NTSC_SR``,
        8287 Hz; MTM 8363 Hz), the samples are resampled to it.

        :param raw_samples: Mono normalized PCM samples in the range [-1.0, 1.0].
        :param sample_idx: The destination 1-based sample index, or None to use the next empty slot.
        :param input_sr: The sample rate of the input raw samples (default: the ``C-5`` rate above).
        :return: A tuple (int, Sample) containing:
                 - the index of the added sample, from 1 to 31
                 - the corresponding sample object
        """
        if sample_idx is not None and (sample_idx <= 0 or sample_idx > self.SAMPLES):
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")
        
        if sample_idx is None:
            for i in range(self.SAMPLES):
                if len(self.samples[i].waveform) == 0:
                    sample_idx = i + 1
                    break
            if sample_idx is None:
                raise ValueError(f"No empty sample slots available (1-{self.SAMPLES} are full).")

        # convert floats to signed 8-bit PCM bytes
        pcm_bytes = bytearray()
        for s in raw_samples:
            # clip for safety
            if s > 1.0:
                s = 1.0
            elif s < -1.0:
                s = -1.0

            # scale to signed int8 (-128..127)
            pcm_bytes.append(struct.pack('b', int(s * 127))[0])

        if input_sr is None:
            input_sr = self._C5_RATE
        audio = _wav.WavAudio(list(array.array('b', bytes(pcm_bytes))), 1, 1, input_sr)
        waveform = _wav.to_array(_wav.resample(audio, self._C5_RATE))
        self._check_sample_frames(len(waveform))

        self.samples[sample_idx - 1] = Sample()  # reset all attributes
        self.samples[sample_idx - 1].waveform = waveform
        self._update_n_actual_samples()

        return sample_idx, self.samples[sample_idx - 1]
    
    def _get_effective_sample_rate(self, smp: Sample, period: str = "C-5") -> int:
        """
        Return the effective playback sample rate of a MOD sample.

        MOD stores finetune as a 4-bit value that shifts pitch in steps of one
        eighth of a semitone. This helper converts that tuning plus a reference
        note such as ``C-5`` into the effective WAV sample rate needed to hear
        the sample at that pitch.

        :param smp: The sample object.
        :param period: Note text used as the playback reference pitch (None: ``C-5``).
        :return: The effective sample rate in Hz.
        :raises ValueError: (also a ``KeyError``) ``period`` is not a note of the format.
        """
        if period is None:
            period = "C-5"
        try:
            note = self._canonical_note(period)
            table_period = MODSong.INV_PERIOD_TABLE[note]
        except (ValueError, TypeError, KeyError):
            raise _InvalidNote(f"Invalid note {period!r} for a {type(self).__name__} sample "
                               "(expected a note of the format, e.g. 'C-5').") from None
        # frequency = clock / (period * 2): PAL for MOD, NTSC for MTM
        base_freq = self._PERIOD_CLOCK / (table_period * 2)
        
        # account for finetune (-8 to +7, stored as 0-15).
        # finetune shifts the pitch by 1/8 of a semitone per unit
        finetune = smp.finetune
        if finetune > 7:  # Convert from 0-15 to -8 to +7
            finetune = finetune - 16
        
        # each finetune unit is 1/8 of a semitone
        # 2^(finetune / (8 * 12)) gives the frequency multiplier
        finetune_multiplier = 2 ** (finetune / 96.0)
        
        # calculate the effective sample rate
        effective_sample_rate = int(base_freq * finetune_multiplier)

        return effective_sample_rate
    
    _SAMPLE_TUNING_FIELDS = ('finetune',)

    def replace_sample(self, sample_idx: int, source, *, keep_loop: bool = True, keep_tuning: bool = False) -> None:
        """Replace a sample's audio, keeping its slot, name, volume and everything that uses it.

        :param source: A WAV file path, or a sample object of this format (e.g. from another song).
        :param keep_loop: Keep the loop points (cut to the new length); ``False`` takes the
            new sample's (none, for a WAV).
        :param keep_tuning: Keep the tuning (``finetune``; a WAV is resampled to the ``C-5`` rate); ``False`` (default) tunes it to the
            WAV's rate, so the new audio plays at its own pitch.
        """
        target = self.get_sample(sample_idx)
        self._replace_sample_data(target, source, keep_loop, keep_tuning,
                                  self._sample_from_wav)
        self._update_n_actual_samples()

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False):
        """Return a sample's data (MOD samples are 8-bit).

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized)

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data (MOD samples are 8-bit: ``sample_width`` 1).

        ``pcm`` is ``array('b')`` / ``array('h')``, raw signed little-endian bytes,
        or floats in ``[-1.0, 1.0]`` (multiplied by 128 or 32768, rounded, clipped;
        see :mod:`nodmod.pcm`). ``sample_width`` (1 or 2) is the width of raw bytes
        and of the stored result for floats; it defaults to the sample's own.
        Name, volume, tuning and everything that uses the sample stay; the loop
        stays too, cut to the new length.
        """
        self._set_pcm(self.get_sample(sample_idx), pcm, sample_width)
        self._update_n_actual_samples()

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Set the name of one MOD sample slot."""
        smp = self.get_sample(sample_idx)
        smp.name = name

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume of one MOD sample slot."""
        if volume < 0 or volume > 64:
            raise ValueError(f"Invalid volume {volume} (expected 0-64).")
        smp = self.get_sample(sample_idx)
        smp.volume = volume

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        """
        Sets the raw MOD finetune nibble.

        MOD stores finetune as 0-15, where 8-15 correspond to musical values -8 to -1.
        """
        if finetune < 0 or finetune > 15:
            raise ValueError(f"Invalid finetune {finetune} (expected 0-15).")
        smp = self.get_sample(sample_idx)
        smp.finetune = finetune

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set the loop start and length for one MOD sample slot."""
        smp = self.get_sample(sample_idx)
        smp.repeat_point = max(0, start)
        smp.repeat_len = max(0, length)

    def get_sample_pcm_i8(self, sample_idx: int) -> bytes:
        """Return raw signed 8-bit PCM bytes for one MOD sample slot."""
        smp = self.get_sample(sample_idx)
        return smp.waveform.tobytes()

    def set_sample_pcm_i8(
        self,
        sample_idx: int,
        pcm_i8: bytes | bytearray | memoryview | array.array,
        *,
        reset_meta: bool = False,
    ) -> None:
        """Set one MOD sample waveform from raw signed 8-bit PCM bytes."""
        smp = self.get_sample(sample_idx)

        raw: bytes
        if isinstance(pcm_i8, array.array):
            if pcm_i8.typecode not in {'b', 'B'}:
                raise TypeError(f"Invalid PCM array typecode {pcm_i8.typecode!r} (expected 'b' or 'B').")
            raw = pcm_i8.tobytes()
        elif isinstance(pcm_i8, (bytes, bytearray, memoryview)):
            raw = bytes(pcm_i8)
        else:
            raise TypeError(
                f"Invalid pcm_i8 type {type(pcm_i8).__name__} "
                "(expected bytes, bytearray, memoryview, or array.array)."
            )

        smp.waveform = array.array('b')
        smp.waveform.frombytes(raw)

        if reset_meta:
            smp.name = ""
            smp.finetune = 0
            smp.volume = 64
            smp.repeat_point = 0
            smp.repeat_len = 0
            smp.tune = ''

        self._update_n_actual_samples()

    def set_sample_loop_bytes(self, sample_idx: int, start_byte: int, length_byte: int) -> None:
        """Set MOD sample loop points using explicit byte units."""
        if start_byte < 0:
            raise ValueError(f"Invalid loop start {start_byte} (expected >= 0).")
        if length_byte < 0:
            raise ValueError(f"Invalid loop length {length_byte} (expected >= 0).")
        smp = self.get_sample(sample_idx)
        smp.repeat_point = start_byte
        smp.repeat_len = length_byte

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Sanitize loop metadata for all MOD sample slots.

        This is a convenience wrapper around ``Sample.sanitize_loop``.
        """
        for smp in self.samples:
            smp.sanitize_loop(mode=mode)

    def validate_samples(self) -> None:
        """Validate loop metadata for all MOD sample slots.

        :raises ValueError: If any slot contains invalid loop metadata.
        """
        for sample_idx, smp in enumerate(self.samples, start=1):
            try:
                smp.validate_loop()
            except ValueError as exc:
                raise ValueError(f"Sample {sample_idx}: {exc}") from exc

    def validate_sample_loop(self, sample_idx: int) -> None:
        """Validate one MOD sample loop using canonical safety rules.

        This delegates to ``Sample.validate_loop`` for the selected slot.

        :param sample_idx: The 1-based sample index to validate.
        """
        smp = self.get_sample(sample_idx)
        smp.validate_loop()


    def get_sample_duration(self, sample_idx: int, period: str | None = "C-5") -> float:
        """
        Return the playback duration of a MOD sample in seconds.

        Duration depends on the effective playback rate, so the same waveform can
        produce a different result for a different reference note or finetune.

        :param sample_idx: The sample index to query, 1 to 31.
        :param period: Note text used as the playback reference pitch (None: ``C-5``).
        :return: The sample duration in seconds.
        :raises ValueError: The sample is empty, or ``period`` is not a note of the
            format (that error is also a ``KeyError``, as before).
        """
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")

        smp = self.samples[sample_idx - 1]

        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data")
        
        effective_sample_rate = self._get_effective_sample_rate(smp, period)
        duration = len(smp.waveform) / effective_sample_rate

        return duration

    def save_sample(self, sample_idx: int, fname: str, period: str | None = "C-5", force_sample_rate: int = None):
        """
        Save one MOD sample as a WAV file.

        By default the exported WAV uses the effective playback sample rate implied
        by the MOD finetune and the chosen reference pitch. ``force_sample_rate``
        can be used to resample the exported audio to a fixed output rate instead.

        :param sample_idx: The sample index to save, 1 to 31.
        :param fname: The complete file path to the output .wav file.
        :param period: Note text used as the playback reference pitch (None: ``C-5``).
        :param force_sample_rate: Optional output WAV rate to resample to.
        :return: None.
        """
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")

        smp = self.samples[sample_idx - 1]

        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data")
        
        effective_sample_rate = self._get_effective_sample_rate(smp, period)
        audio = _wav.WavAudio(list(smp.waveform), smp.waveform.itemsize, 1, effective_sample_rate)
        if force_sample_rate is not None:
            audio = _wav.resample(audio, force_sample_rate)
        _wav.write_wav(fname, audio)

    def get_sample(self, sample_idx: int) -> Sample:
        """
        Returns the sample object at the given index.
        
        :param sample_idx: The sample index to retrieve, 1 to 31.
        :return: The sample object.
        """
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")

        return self.samples[sample_idx - 1]

    def list_samples(self) -> list[Sample]:
        """
        Return the fixed 31-slot MOD sample bank.

        Empty sample slots are included in the returned list.

        :return: The ordered list of MOD sample slots.
        """
        return self.samples

    def set_sample(self, sample_idx: int, sample: Sample) -> None:
        """
        Replaces the sample at the given index.
        """
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")
        self.samples[sample_idx - 1] = sample
        self._update_n_actual_samples()

    def copy_sample_from(self, src: 'MODSong', src_sample_idx: int, dst_sample_idx: int | None = None) -> int:
        """
        Copies a single sample from another MODSong into this song.

        :param src: The source MOD song.
        :param src_sample_idx: The 1-based sample index to copy from the source.
        :param dst_sample_idx: The destination 1-based sample index, or None to use the next empty slot.
        :return: The destination 1-based sample index.
        """
        self._check_same_format(src, 'copy_sample_from')
        if src_sample_idx <= 0 or src_sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid source sample index {src_sample_idx} (expected 1-{self.SAMPLES}).")
        if dst_sample_idx is not None and (dst_sample_idx <= 0 or dst_sample_idx > self.SAMPLES):
            raise IndexError(f"Invalid destination sample index {dst_sample_idx} (expected 1-{self.SAMPLES}).")

        src_smp = src.samples[src_sample_idx - 1]
        new_smp = Sample()
        new_smp.name = src_smp.name
        new_smp.finetune = src_smp.finetune
        new_smp.volume = src_smp.volume
        new_smp.repeat_point = src_smp.repeat_point
        new_smp.repeat_len = src_smp.repeat_len
        new_smp.waveform = src_smp.waveform.__class__(src_smp.waveform.typecode, src_smp.waveform)
        new_smp.tune = src_smp.tune

        if dst_sample_idx is None:
            for i in range(self.SAMPLES):
                if len(self.samples[i].waveform) == 0:
                    dst_sample_idx = i + 1
                    break
            if dst_sample_idx is None:
                raise ValueError("Couldn't find an empty slot for the new sample.")

        self.samples[dst_sample_idx - 1] = new_smp
        self._update_n_actual_samples()
        return dst_sample_idx

    def copy_samples_from(self, src: 'MODSong', src_sample_indices: list[int]) -> list[int]:
        """
        Copy multiple samples from another MOD song.

        Samples are inserted one by one into the next available empty slots.

        :param src: The source MOD song.
        :param src_sample_indices: 1-based source sample indices to copy.
        :return: The destination 1-based sample indices in copy order.
        """
        new_indices: list[int] = []
        for idx in src_sample_indices:
            new_indices.append(self.copy_sample_from(src, idx, None))
        return new_indices

    def remove_sample(self, sample_idx: int):
        """
        Deletes the sample from the sample bank.
        WARNING: This does not remove the sample notes from the song. The notes will stay, but will play mute.

        :param sample_idx: The sample index to remove, 1 to 31.
        :return: None.
        """
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")

        self.samples[sample_idx - 1] = Sample()
        self._update_n_actual_samples()

    def keep_sample(self, sample_idx: int):
        """
        Deletes all samples in the sample bank, except for the one specified by the given index.
        WARNING: This does not remove the sample notes from the song. The notes will stay, but will play mute.

        :param sample_idx: The sample index to be kept, 1 to 31.
        :return: None.
        """
        if sample_idx <= 0 or sample_idx > self.SAMPLES:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{self.SAMPLES}).")

        for s in range(self.SAMPLES):
            if s + 1 != sample_idx:
                self.samples[s] = Sample()
        self._update_n_actual_samples()

    def remove_unused_samples(self) -> dict[int, int]:
        """Empty the samples no note names and move the rest to the front; return ``{old: new}``.

        Notes are renumbered to match. A sample counts as used when a note in any
        stored pattern names it (call ``remove_unused_patterns()`` first to count
        only the patterns the song plays).
        """
        used = self._note_numbers_used(self.SAMPLES)
        self.samples, mapping = self._compact_note_slots(self.samples, used, Sample)
        self._renumber_notes(mapping)
        self._update_n_actual_samples()
        self._on_mutation()
        return mapping

    def get_used_samples(
        self,
        *,
        scope: str = "sequence",
        order: str = "sorted",
        resolved: bool = True,
    ) -> list[int]:
        """Return MOD sample indices referenced under sequence or reachable scope.

        Definitions:
        - raw sample: the 4+4-bit sample number stored in a MOD cell (`00..31`)
        - effective sample: channel-memory resolved sample used when a note period
          is present with raw sample `00`

        By default (`resolved=True`), MOD sample-memory semantics are applied:
        note rows with raw `00` inherit the channel's most recently latched sample,
        including across pattern boundaries in sequence/reachable traversal order.
        If no sample has been latched yet in that channel, effective sample is `0`.

        `resolved=False` returns legacy raw-cell behavior.
        """
        self._validate_used_resource_args(scope, order)
        if resolved:
            if scope == "sequence":
                self._ensure_sequence_resolution_cache()
                first_use = list(self._resolved_sequence_first_use)
            else:
                self._ensure_reachable_resolution_cache()
                first_use = list(self._resolved_reachable_first_use)
            return self._finalize_used_values(first_use, order)

        seen: set[int] = set()
        first_use: list[int] = []
        for note in self._iter_notes_by_scope(scope):
            sample_idx = getattr(note, 'instrument_idx', 0)
            if sample_idx > 0 and sample_idx not in seen:
                seen.add(sample_idx)
                first_use.append(sample_idx)
        return self._finalize_used_values(first_use, order)

    def iter_cells(self, *, sequence_only: bool = True, resolved: bool = True):
        """Yield immutable MOD cell snapshots.

        With ``resolved=True`` (default) and ``sequence_only=True``, returned
        ``CellView.instrument_idx`` uses MOD effective sample-memory semantics.
        With ``resolved=False`` or ``sequence_only=False``, raw stored sample
        nibbles are exposed.
        """
        if not resolved or not sequence_only:
            yield from super().iter_cells(sequence_only=sequence_only)
            return

        self._ensure_sequence_resolution_cache()
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only=True):
            pat = self.patterns[pattern_idx]
            for row in range(pat.n_rows):
                for channel in range(pat.n_channels):
                    raw_note = pat.data[channel][row]
                    raw_sample = int(getattr(raw_note, 'instrument_idx', 0))
                    effective_sample = self._resolved_sequence_cells.get((sequence_idx, row, channel), raw_sample)
                    view_note = raw_note
                    if effective_sample != raw_sample:
                        view_note = Note(effective_sample, raw_note.period, raw_note.effect)
                    yield self._make_cell_view(
                        sequence_idx=sequence_idx,
                        pattern_idx=pattern_idx,
                        row=row,
                        channel=channel,
                        note=view_note,
                    )

    def iter_rows(
        self,
        *,
        sequence_only: bool = True,
        reachable_only: bool = False,
        resolved: bool = True,
    ):
        """Yield immutable MOD row snapshots.

        With ``resolved=True`` (default), ``CellView.instrument_idx`` follows
        MOD effective sample-memory semantics under sequence or reachable
        traversal. With ``resolved=False``, raw stored sample nibbles are used.
        """
        if not resolved:
            yield from super().iter_rows(sequence_only=sequence_only, reachable_only=reachable_only)
            return

        if reachable_only:
            self._ensure_reachable_resolution_cache()
            for played_row in self._resolved_reachable_rows:
                if played_row.pattern_idx < 0 or played_row.pattern_idx >= len(self.patterns):
                    continue
                pat = self.patterns[played_row.pattern_idx]
                if played_row.row < 0 or played_row.row >= pat.n_rows:
                    continue
                cells: list[CellView] = []
                for channel in range(pat.n_channels):
                    raw_note = pat.data[channel][played_row.row]
                    raw_sample = int(getattr(raw_note, 'instrument_idx', 0))
                    effective_sample = self._resolved_reachable_cells.get((played_row.visit_idx, channel), raw_sample)
                    view_note = raw_note
                    if effective_sample != raw_sample:
                        view_note = Note(effective_sample, raw_note.period, raw_note.effect)
                    cells.append(
                        self._make_cell_view(
                            sequence_idx=played_row.sequence_idx,
                            pattern_idx=played_row.pattern_idx,
                            row=played_row.row,
                            channel=channel,
                            note=view_note,
                        )
                    )
                yield RowView(
                    sequence_idx=played_row.sequence_idx,
                    pattern_idx=played_row.pattern_idx,
                    row=played_row.row,
                    cells=tuple(cells),
                )
            return

        if not sequence_only:
            yield from super().iter_rows(sequence_only=False, reachable_only=False)
            return

        self._ensure_sequence_resolution_cache()
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only=True):
            pat = self.patterns[pattern_idx]
            for row in range(pat.n_rows):
                cells: list[CellView] = []
                for channel in range(pat.n_channels):
                    raw_note = pat.data[channel][row]
                    raw_sample = int(getattr(raw_note, 'instrument_idx', 0))
                    effective_sample = self._resolved_sequence_cells.get((sequence_idx, row, channel), raw_sample)
                    view_note = raw_note
                    if effective_sample != raw_sample:
                        view_note = Note(effective_sample, raw_note.period, raw_note.effect)
                    cells.append(
                        self._make_cell_view(
                            sequence_idx=sequence_idx,
                            pattern_idx=pattern_idx,
                            row=row,
                            channel=channel,
                            note=view_note,
                        )
                    )
                yield RowView(
                    sequence_idx=sequence_idx,
                    pattern_idx=pattern_idx,
                    row=row,
                    cells=tuple(cells),
                )
    
    '''
    -------------------------------------
    PATTERNS
    -------------------------------------
    '''

    def resize_pattern(self, pattern: int, n_rows: int) -> None:
        """
        MOD patterns have a fixed length of 64 rows; resizing is not supported.
        """
        if n_rows != MODSong.ROWS:
            raise ValueError(f"MOD patterns have fixed 64 rows (got {n_rows}).")


    def add_to_sequence(self, pattern_idx: int, sequence_position: int | None = None) -> None:
        """Insert a pattern into the MOD order list, enforcing the 128-order limit."""
        if len(self.pattern_seq) + 1 > 128:
            raise ValueError(f"Pattern sequence too long ({len(self.pattern_seq) + 1}). MOD supports up to 128.")
        super().add_to_sequence(pattern_idx, sequence_position)


    def set_sequence(self, seq: list[int]) -> None:
        """Replace the MOD order list, enforcing the 128-order limit."""
        if len(seq) > 128:
            raise ValueError(f"Pattern sequence too long ({len(seq)}). MOD supports up to 128.")
        super().set_sequence(seq)


    def clear_pattern(self, sequence_idx: int):
        """
        Clears completely a specified sequence pattern.
        The pattern is not removed from the song sequence, but all the notes are set to empty.

        :param sequence_idx: The 0-based sequence index to clear.
        :return: None.
        """
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

        p = self.pattern_seq[sequence_idx]
        for r in range(self.patterns[p].n_rows):
            for c in range(self.n_channels):
                self.patterns[p].data[c][r] = Note()
        self._on_mutation()

    def add_pattern(self) -> int:
        """
        Creates a brand new pattern, appends it to the pattern pool, and adds that pool index to the song sequence.

        :return: The new pattern pool index.
        """
        self.patterns.append(Pattern(MODSong.ROWS, self.n_channels))
        n = len(self.patterns) - 1
        self.pattern_seq.append(n)
        self._on_mutation()

        return n
        
    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation (ProTracker rules).

        Speed 6 and tempo 125 at the start. After the last order, playback
        continues at the restart position when the file sets a usable one.

        :param vblank: Time ``Fxx`` >= 0x20 as speed (old Amiga VBlank timing)
            rather than tempo. None decides as OpenMPT does: see
            :meth:`_uses_vblank_timing`.
        """
        if vblank is None:
            vblank = self._uses_vblank_timing()
        restart = self._played_restart()

        stk = self._stk_version
        startrekker = self._magic in self._STARTREKKER_TAGS
        noisetracker = self._is_noisetracker()

        parsed_effects: dict[str, tuple[str, int] | None] = {}

        def parse(effect: str) -> tuple[str, int] | None:
            if stk is not None:  # what the Soundtracker version plays
                effect = _stk.played_effect(effect, stk, self._stk_auto_slides)
            parsed = self._timing_effect(effect)
            if not parsed or parsed[0] not in 'BDEF':  # the letters that affect timing
                return None
            command, param = parsed
            if startrekker and command == 'E':
                return None  # StarTrekker has no Exy commands (OpenMPT ignores its macros)
            if startrekker and command == 'F':
                param = min(param, 0x1F)  # StarTrekker caps the speed at 31
            if noisetracker and command == 'D':
                param = 0  # NoiseTracker always breaks to row 0
            return command, param

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            data = pat.data
            for channel in range(pat.n_channels):
                effect = data[channel][row].effect
                if not effect:
                    continue
                parsed = parsed_effects.get(effect, _UNPARSED)
                if parsed is _UNPARSED:
                    parsed = parsed_effects[effect] = parse(effect)
                if parsed:
                    out.append((channel, *parsed))
            return out

        tempo = self.soundtracker_tempo if stk is not None else 125
        return TimingSetup(family='mod', orders=list(self.pattern_seq), patterns=self.patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=6, tempo=tempo, restart=restart, vblank=vblank)

    # Tags whose trackers had VBlank timing only (OpenMPT plays every Fxx as a speed).
    _NOISETRACKER_TAGS = frozenset({'N.T.', 'M&K!', 'FEST'})
    _STARTREKKER_TAGS = frozenset({'FLT4', 'FLT8', 'EXO4', 'EXO8'})

    def _is_noisetracker(self) -> bool:
        """Whether the module plays by NoiseTracker's rules (``Dxx`` breaks to row 0), as OpenMPT decides.

        True for NoiseTracker's tags, and for an ``M.K.`` module that uses only
        what NoiseTracker could write: notes in the Amiga range, no ``7xx``-``9xx``,
        ``E`` commands above ``E01`` or tempo ``Fxx``, at most one ``Dxx`` per
        pattern, no samples over 65535 bytes and no empty sample at volume 64.
        """
        if self._magic in self._NOISETRACKER_TAGS:
            return True
        if self._magic != 'M.K.':
            return False
        if any(len(s.waveform) > 65535 or (not len(s.waveform) and s.volume == 64) for s in self.samples):
            return False
        for pat in self.patterns:
            breaks = 0
            for column in pat.data:
                for note in column:
                    period = note.period
                    if period and not (period[-1] in '456' and len(period) == 3):
                        return False  # outside ProTracker's three octaves (C-4 to B-6 here)
                    effect = note.effect
                    if len(effect) != 3:
                        continue
                    command, param = effect[0], int(effect[1:], 16)
                    if command in '789' or (command == 'E' and param > 1) or (command == 'F' and param > 0x1F):
                        return False
                    if command == 'D':
                        breaks += 1
                        if breaks > 1:
                            return False
        return True

    def _uses_vblank_timing(self) -> bool:
        """Guess whether the module was written for VBlank timing, as OpenMPT does.

        Old Amiga players had no tempo: every ``Fxx`` set the speed. A
        ProTracker module (``M.K.`` / ``M!K!``) is played that way when it has
        ``Fxx`` values 0x20-0x63, no row setting both speed and tempo, no
        sample longer than 65535 bytes, and would last 8 minutes or more with
        tempo timing but less with VBlank timing.
        """
        if self._magic in self._NOISETRACKER_TAGS or self._magic in self._STARTREKKER_TAGS:
            return True  # these trackers only had VBlank timing
        if self._magic not in ("M.K.", "M!K!"):
            return False
        if any(len(sample.waveform) > 65535 for sample in self.samples):
            return False
        low_tempo = False
        for pat in self.patterns:
            for row in range(pat.n_rows):
                speed_on_row = tempo_on_row = False
                for column in pat.data:
                    effect = column[row].effect
                    parsed = self._timing_effect(effect) if effect else None
                    if parsed and parsed[0] == 'F':
                        if parsed[1] < 0x20:
                            speed_on_row = True
                        else:
                            tempo_on_row = True
                            low_tempo = low_tempo or parsed[1] < 100
                if speed_on_row and tempo_on_row:
                    return False
        if not low_tempo:
            return False

        def length(vblank: bool) -> float:
            end = 0.0
            for played in simulate(self._timing_setup(vblank)):
                end = played.end
            return end

        tempo_length = length(False)
        return tempo_length >= 480.0 and length(True) < tempo_length

    def get_effective_row_count(self, sequence_idx: int, include_loops: bool = True) -> int:
        """
        Returns the effective number of rows that get played in a sequence pattern.
        Accounts for position jumps, loops, and breaks.

        TODO: Implement a version for the entire song. 
              It's not so trivial, because of position jumps effects (Dxx) and such.

        :param sequence_idx: The 0-based sequence index to inspect.
        :param include_loops: True to count rows replayed by ``E6x`` pattern loops.
        :return: The effective number of rows that gets played in the pattern.
        """
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

        loop_start_row = 0  # used by E6x effect

        data = copy.deepcopy(self.patterns[self.pattern_seq[sequence_idx]].data)

        unrolled_data = [[] for _ in range(self.n_channels)]

        for r in range(len(data[0]) if data else 0):

            interrupt = False  # if true, the pattern is cut short by Bxx or Dxx effects

            for c in range(self.n_channels):

                unrolled_data[c].append(data[c][r])

                efx = data[c][r].effect
                if efx != "":

                    if efx[0] == "B" or efx[0] == "D":
                        interrupt = True

                    if include_loops and efx[:2] == "E6":

                        if int(efx[2], 16) == 0:  # E60 means loop start
                            loop_start_row = r
                        
                        loop_end_row = r
                        loop_count = int(efx[2], 16)

                        for loop in range(loop_count):
                            unrolled_data[c] += unrolled_data[c][loop_start_row:loop_end_row + 1]

            if interrupt:
                break
    
        return max([len(unrolled_data[c]) for c in range(self.n_channels)])

    '''
    -------------------------------------
    CHANNELS
    -------------------------------------
    '''

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every pattern (up to 32).

        A song with other than 4 channels is saved with the tag that names its
        count (``6CHN``, ``8CHN``, ``16CH``, ...): FastTracker 2 and OpenMPT play
        those, ProTracker only plays 4-channel modules.
        """
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        self._refuse_soundtracker("add_channel")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} (MOD supports 1-{self.MAX_CHANNELS}).")
        for pat in self.patterns:
            for _ in range(count):
                pat.data.append([Note() for _ in range(pat.n_rows)])
            pat.n_channels += count
        self._n_channels += count
        if self._SAVES_FORMAT_TAG:
            self._magic = self._tag_for_save()
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from every pattern (see :meth:`add_channel` for the saved tag)."""
        self._refuse_soundtracker("remove_channel")
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self._n_channels -= 1
        self._channel_removed(channel)
        if self._SAVES_FORMAT_TAG:
            self._magic = self._tag_for_save()
        self._on_mutation()

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (1-32)."""
        if not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n} (MOD supports 1-{self.MAX_CHANNELS}).")
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while self.n_channels > n:
            self.remove_channel(self.n_channels - 1)

    def _tag_for_save(self) -> str:
        """The format tag to write: the loaded one if it still names the channel count, else the usual one."""
        if mod_tag_channels(self._magic) == self.n_channels:
            return self._magic
        if self.n_channels == 4:
            return 'M.K.'
        return f"{self.n_channels}CHN" if self.n_channels < 10 else f"{self.n_channels}CH"

    def clear_channel(self, channel: int):
        """
        Clears completely a specified channel in the entire song.
        WARNING: Don't use this as a way to mute channels, as it also removes global effects.

        :param channel: The 0-based channel index to clear.
        :return: None.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")

        for p in range(len(self.patterns)):
            for r in range(self.patterns[p].n_rows):
                self.patterns[p].data[channel][r] = Note()
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern.

        Global effects (speed, tempo, jumps, breaks, pattern loops and delays,
        global volume; see ``GLOBAL_EFFECTS``) stay, so the song's timing is
        unchanged. This edits the patterns; it is not a reversible mute. MOD has no channel mute flag, so this
        is the way to silence a channel in a saved file.

        :param channel: 0-based channel index.
        """
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for pat in self.patterns:
            pat.data[channel] = [Note(effect=self._preserved_effect(note.effect)) for note in pat.data[channel]]
        self._on_mutation()

    '''
    -------------------------------------
    NOTES
    -------------------------------------
    '''

    @staticmethod
    def get_sample_from_note(note: bytearray) -> int:
        """
        Returns the sample number from a 4-byte note.

        :param note: A 4-byte note.
        :return: The sample number.
        """
        # Bit 4 of the first byte and the high nibble of the third (0-31). The first byte's
        # top 3 bits are read by no tracker (OpenMPT ignores them too); only damaged files set them.
        return (note[0] & 0x10) | (note[2] >> 4)

    @staticmethod
    def get_effect_from_note(note: bytearray) -> tuple[int, int]:
        """
        Returns the effect type and parameter from a note.
        Effects follow a hex format, e.g. E60 means (15,96) in decimal.

        :param note: A 4-byte note.
        :return: A tuple (int, int) containing the effect type and parameter.
        """
        return note[2] & 0x0F, note[3]

    @staticmethod
    def get_period_from_note(note: bytearray) -> str:
        """
        Returns the note period (pitch) from a 4-byte note.

        :param note: A 4-byte note.
        :return: The note period (pitch), or an empty string if no pitch is specified.
        """
        period_raw = ((note[0] & 0x0F) << 8) | note[1]
        if period_raw == 0 or period_raw == 0xFFF:
            return ""
        if period_raw in MODSong.PERIOD_TABLE:
            return MODSong.PERIOD_TABLE[period_raw]
        # A period not in the table plays as the nearest note, as OpenMPT reads it
        # (a tie goes to the higher note). Saving writes that note's period.
        periods = MODSong._SORTED_PERIODS  # high to low
        for i, table_period in enumerate(periods):
            if period_raw >= table_period:
                if i > 0 and periods[i - 1] - period_raw < period_raw - table_period:
                    table_period = periods[i - 1]
                return MODSong.PERIOD_TABLE[table_period]
        return MODSong.PERIOD_TABLE[periods[-1]]

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> Note:
        """Return the stored raw MOD note cell without sample-memory resolution.

        Raw sample values are the exact MOD cell sample nibble (`00..31`).
        Use this accessor when byte-level fidelity is required.
        """
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

        pat = self.patterns[self.pattern_seq[sequence_idx]]
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")

        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")

        return pat.data[channel][row]

    def get_note(self, sequence_idx: int, row: int, channel: int, *, resolved: bool = True) -> Note:
        """Return a MOD note cell with raw or effective sample semantics.

        Definitions:
        - raw sample: sample nibble stored in the MOD cell (`00..31`)
        - effective sample: channel-memory resolved sample used when a note
          period is present and raw sample is `00`

        Default behavior (`resolved=True`):
        - if period is present and raw sample is `00`, the most recently latched
          sample for that channel is returned
        - if no sample was ever latched on that channel, effective sample is `0`
        - sample-only rows (raw sample > 0 with empty period) update latch state
          for later note rows in that same channel
        - sample memory carries across rows and pattern boundaries in sequence order

        Performance:
        - resolution is backed by a mutation-versioned lazy cache and is not
          recomputed from scratch on every query

        Return shape:
        - when ``resolved=False``, returns the stored mutable note object
        - when ``resolved=True``, returns the stored note object if raw/effective
          sample match; otherwise returns a detached note snapshot with the
          effective sample index
        """
        raw_note = self.get_note_raw(sequence_idx, row, channel)
        if not resolved:
            return raw_note

        self._ensure_sequence_resolution_cache()
        raw_sample = int(getattr(raw_note, 'instrument_idx', 0))
        effective_sample = self._resolved_sequence_cells.get((sequence_idx, row, channel), raw_sample)
        if effective_sample == raw_sample:
            return raw_note
        return Note(effective_sample, raw_note.period, raw_note.effect)
    
    '''
    -------------------------------------
    EFFECTS
    -------------------------------------
    '''
