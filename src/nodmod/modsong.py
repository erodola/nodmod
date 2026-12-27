"""MOD modules (ProTracker's 4 channels, and 1-32 channel variants), and the ProTracker-style base MTM, DIGI, OKT, SFX and STP share."""

from __future__ import annotations

import dataclasses

from .instrument_memory import InstrumentMemoryMixin
from ._sample_bank import _SampleBankMixin
from ._effect_helpers import _old_pattern_keyword
from .song import _check_cell_index, Song, _InvalidNote, _Padding, _check_field, _cut_sample_text, _encode_name, _frames_to_load, _user_stacklevel
from ._song_util import _int_in_range, _is_index
from .types import FileSource, FileTarget, Sample, Pattern, Note, _SoundtrackerNote
import array
import contextlib
import copy
import struct
import warnings
from typing import TYPE_CHECKING, Any, Iterable, TypeVar
from . import _samplefile, _wav
from .playback import ORDER_END, RULES, TimingSetup, pattern_notes, row_cells, simulate
from .probe import mod_tag_channels
from . import soundtracker as _stk
from .scaling import scaled as _scaling_scaled

__all__ = ['MODSong']


_UNPARSED: Any = object()  # cache-miss marker (it stands in for a cached value)

_PAL_CLOCK = 7093789.2  # Hz, classic Amiga PAL clock used by ProTracker-style MOD timing and period math.
_NTSC_SR = 8287  # Hz, reference C-5 playback rate from the standard MOD period table.

# Amiga period table at finetune 0, C-2 to B-8 (ProTracker's three octaves, periods 856-113, are C-4 to B-6)
_PERIOD_TABLE = {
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

_INV_PERIOD_TABLE = {value: key for key, value in _PERIOD_TABLE.items()}
_SORTED_PERIODS = sorted(_PERIOD_TABLE, reverse=True)  # for the nearest-note lookup

_EMPTY_CELL = bytes(4)   # a stored cell with no note, sample or effect


def _is_blank(note: Note) -> bool:
    """Whether a cell holds no note, sample or effect, as created (stored as an empty cell, with nothing to check)."""
    return type(note.instrument_idx) is int and note.is_empty()


def _first_played_pattern(song: Song) -> Pattern | None:
    """The pattern a song starts with, which its first row played is in (None if it plays none): orders
    before it that players skip (naming a pattern the file does not store, or a placeholder) are passed over."""
    first = next(iter(song._simulate()), None)
    return None if first is None else song.patterns[first.pattern_idx]


_NoteT = TypeVar('_NoteT', bound=Note)


class _ProTrackerSong(InstrumentMemoryMixin[_NoteT], _SampleBankMixin, Song):
    """ProTracker-style cells, effects and samples: what MOD, MTM, DIGI, OKT, SFX and STP share (internal).

    Not a format: MODSong adds MOD's own file layout, format tag, Soundtracker support and
    timing rules; MTMSong, DIGISong and OKTSong their own.
    """

    if TYPE_CHECKING:
        # This family uses the default writers, including their sample_idx keyword.
        from ._song_edit import _SongEditMixin
        set_note = _SongEditMixin.set_note
        set_note_rc = _SongEditMixin.set_note_rc

    _FORMAT_NAME = 'MOD'   # in error messages
    _MAX_ORDERS = 128

    # What a cell can hold (see Song._canonical_note / _canonical_effect).
    _NOTE_OCTAVES = (2, 8)
    _EFFECT_LETTERS = '0123456789ABCDEF'
    _EFFECT_EXAMPLE = 'F06'
    _CELL_INSTRUMENT_MAX = 31
    _CELL_INSTRUMENT_KIND = 'sample'


    ROWS = 64
    CHANNELS = 4        # ProTracker's channel count, and new songs'
    MAX_CHANNELS = 32   # the most a MOD format tag can name (32CH)
    SAMPLES = 31
    MAX_SAMPLE_BYTES = 2 * 65535  # sample lengths are stored in 16-bit words
    # Sample rates come from the period table and this clock: C-5 (period 428) plays at
    # _PERIOD_CLOCK / 856 Hz. WAVs are resampled to _C5_RATE. MTM uses the NTSC clock (8363 Hz).
    _PERIOD_CLOCK = _PAL_CLOCK
    _C5_RATE = _NTSC_SR

    @property
    def n_channels(self) -> int:
        """Number of channels: 4 for ProTracker modules, 1-32 for multi-channel ones (``6CHN``, ``8CHN``, ``16CH``, ...)."""
        return self._n_channels


    def __init__(self) -> None:
        """
        Initializes the song with one empty pattern and an empty sample bank.
        This way, the song can be immediately saved as a valid module file.
        """
        super().__init__()

        self._n_channels = self.CHANNELS
        self.patterns = [Pattern(n_rows=self.ROWS, n_channels=self.CHANNELS)]
        self.pattern_seq = [0]

        # Notes name samples by number: every slot is kept, empty ones included.
        self.samples = [Sample() for _ in range(self.SAMPLES)]
        self.n_actual_samples = 0  # The number of non-empty samples present in the song.
        # Problems found while loading a damaged file (parts that are missing or cut short).
        self.load_warnings: list[str] = []


    _DIFF_SKIP = Song._DIFF_SKIP | {'n_actual_samples'}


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
        self._set_first_row_f(speed, 1, 31, "speed")


    def set_default_tempo(self, bpm: int) -> None:
        """Make the song start at ``bpm`` (32-255) with an ``Fxx`` on its first row.

        The file stores no starting speed or tempo, so this writes the effect on
        row 0 of the first pattern played (orders before it that are skipped, such
        as those naming a pattern the file does not store, are passed over): it
        updates the ``Fxx`` already setting the tempo there, or uses the first
        channel with an empty effect. That pattern sets the tempo again each time
        it is played.

        :raises ValueError: ``bpm`` is out of range, the song plays no pattern, or every channel on that
            row holds another effect.
        """
        self._set_first_row_f(bpm, 32, 255, "tempo")


    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        pat = _first_played_pattern(self)
        if pat is None:
            return None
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
        if not _is_index(value) or not lo <= value <= hi:
            raise ValueError(f"Invalid {self._FORMAT_NAME} {what} {value!r} (expected {lo}-{hi}).")
        pat = _first_played_pattern(self)
        if pat is None:
            raise ValueError(f"The song plays no pattern; add one before setting its starting {what}.")
        same_kind = [ch for ch in range(pat.n_channels)
                     if pat.data[ch][0].effect[:1] == 'F' and lo <= int(pat.data[ch][0].effect[1:], 16) <= hi]
        free = [ch for ch in range(pat.n_channels) if pat.data[ch][0].effect == '']
        if not same_kind and not free:
            raise ValueError(f"Row 0 of the first pattern has an effect on every channel; "
                             f"free one to set the starting {what}.")
        channel = same_kind[-1] if same_kind else free[0]  # with several, the rightmost acts last
        pat.data[channel][0].effect = f"F{value:02X}"
        self._on_mutation()


    '''
    -------------------------------------
    IMPORT AND EXPORT
    -------------------------------------
    '''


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

    @_samplefile.loads_sample_files(lambda result, args: (result[0],))
    def load_sample(self, fname: FileSource, sample_idx: int | None = None) -> tuple[int, Sample]:
        """
        Loads a sample from a WAV or 8SVX file (told apart by their header bytes), and stores it at the
        given sample index. An 8SVX file's name, volume and loop are kept.

        Stereo audio is mixed to mono and reduced to 8 bits, and the audio is
        resampled to the rate ``C-5`` plays samples at (8287 Hz in MOD, DIGI
        and OKT; 8363 Hz in MTM), so the note ``C-5`` plays it at its original pitch.

        :param fname: The WAV file: a path or a readable binary file object.
        :param sample_idx: The destination 1-based sample index, or None to use the next empty slot.
        :return: A tuple (int, Sample) containing:
                 - the index of the added sample, 1 to ``SAMPLES``
                 - the corresponding sample object
        """
        if sample_idx is not None:
            sample_idx = self._check_sample_idx(sample_idx)   # TypeError for a bool or a non-int; IndexError
        
        if sample_idx is None:
            for i in range(self.SAMPLES):
                if self.samples[i]._frame_count() == 0:
                    sample_idx = i + 1
                    break
            if sample_idx is None:
                raise ValueError(f"No empty sample slots available (1-{self.SAMPLES} are full).")

        self._check_slot_stored(sample_idx)
        self.samples[sample_idx - 1] = self._sample_from_wav(fname)  # all other attributes reset
        self._update_n_actual_samples()

        return sample_idx, self.samples[sample_idx - 1]

    def _sample_from_wav(self, fname) -> Sample:
        """A new sample holding a WAV's audio, mono, 8-bit, at the rate ``C-5`` plays samples at."""
        rate = self._C5_RATE
        audio = _wav.to_mono(_wav.read_wav(fname))
        # The length is checked before resampling too: audio at a tiny rate would grow without bound.
        frames = len(audio.samples) * rate // audio.rate if audio.rate > 0 else 0
        if frames <= self.MAX_SAMPLE_BYTES:
            _wav.check_growth(len(audio.samples), frames, audio.rate, rate)
            audio = _wav.resample(audio, rate)
            frames = len(audio.samples)
        if frames > self.MAX_SAMPLE_BYTES:
            raise ValueError(
                f"{fname!r} is {frames / rate:.1f} s long at {rate} Hz; "
                f"{type(self).__name__.removesuffix('Song')} samples hold at most {self.MAX_SAMPLE_BYTES} bytes "
                f"({self.MAX_SAMPLE_BYTES / rate:.1f} s).")
        waveform = _wav.to_array(_wav.to_width(audio, 1))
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

        If the sample rate is different from the rate ``C-5`` plays samples at (8287 Hz in
        MOD, DIGI and OKT; 8363 Hz in MTM), the samples are resampled to it.

        :param raw_samples: Mono normalized PCM samples in the range [-1.0, 1.0].
        :param sample_idx: The destination 1-based sample index, or None to use the next empty slot.
        :param input_sr: The sample rate of the input raw samples (default: the ``C-5`` rate above).
        :return: A tuple (int, Sample) containing:
                 - the index of the added sample, 1 to ``SAMPLES``
                 - the corresponding sample object
        """
        if sample_idx is not None:
            sample_idx = self._check_sample_idx(sample_idx)   # TypeError for a bool or a non-int; IndexError
        
        if sample_idx is None:
            for i in range(self.SAMPLES):
                if self.samples[i]._frame_count() == 0:
                    sample_idx = i + 1
                    break
            if sample_idx is None:
                raise ValueError(f"No empty sample slots available (1-{self.SAMPLES} are full).")

        self._check_slot_stored(sample_idx)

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
    
    def _get_effective_sample_rate(self, smp: Sample, period: str | None = "C-5") -> int:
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
            table_period = _INV_PERIOD_TABLE[note]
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
    _SAMPLE_CLASS = Sample
    _NOTE_CLASS = Note

    @property
    def _bank_size(self) -> int:
        return self.SAMPLES

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Set the name of one MOD sample slot."""
        smp = self.get_sample(sample_idx)
        smp.name = name

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume of one MOD sample slot (TypeError for a bool or a non-int; ValueError outside 0-64)."""
        volume = _int_in_range('volume', volume, 0, 64)
        smp = self.get_sample(sample_idx)
        smp.volume = volume

    def set_sample_finetune(self, sample_idx: int, finetune: int) -> None:
        """
        Sets the raw MOD finetune nibble.

        MOD stores finetune as 0-15, where 8-15 correspond to musical values -8 to -1.
        """
        finetune = _int_in_range('finetune', finetune, 0, 15)   # TypeError for a bool or a non-int
        smp = self.get_sample(sample_idx)
        smp.finetune = finetune

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set the loop start and length for one MOD sample slot."""
        self._check_loop_ints(start, length)
        smp = self.get_sample(sample_idx)
        self._check_loop_points(max(0, start), max(0, length))
        smp.repeat_point = max(0, start)
        smp.repeat_len = max(0, length)

    def _check_loop_points(self, start: int, length: int) -> None:
        """Hook: raise ValueError if the format cannot store this loop (byte units)."""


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

        :param sample_idx: The sample index to query, 1 to ``SAMPLES``.
        :param period: Note text used as the playback reference pitch (None: ``C-5``).
        :return: The sample duration in seconds.
        :raises ValueError: The sample is empty, or ``period`` is not a note of the
            format (that error is also a ``KeyError``, as before).
        """
        sample_idx = self._check_sample_idx(sample_idx)   # TypeError for a bool or a non-int; IndexError

        smp = self.samples[sample_idx - 1]

        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data")
        
        effective_sample_rate = self._get_effective_sample_rate(smp, period)
        duration = len(smp.waveform) / effective_sample_rate

        return duration

    def save_sample(self, sample_idx: int, fname: FileTarget, period: str | None = "C-5",
                    force_sample_rate: int | None = None, *, file_format: str | None = None) -> None:
        """
        Save one MOD sample as a WAV file (or an 8SVX file).

        By default the exported WAV uses the effective playback sample rate implied
        by the MOD finetune and the chosen reference pitch. ``force_sample_rate``
        can be used to resample the exported audio to a fixed output rate instead.

        :param sample_idx: The sample index to save, 1 to ``SAMPLES``.
        :param fname: The WAV file to write: a path or a writable binary file object.
        :param period: Note text used as the playback reference pitch (None: ``C-5``).
        :param force_sample_rate: Optional output WAV rate to resample to.
        :param file_format: ``'wav'`` or ``'8svx'`` (8-bit mono samples); ``None`` picks it from
            ``fname``'s extension (``.8svx``, ``.iff`` and ``.svx`` give 8SVX; any other, a type the sample cannot take, or a file
            object without a name, WAV).
        :return: None.
        """
        kind = _samplefile.resolve(fname, file_format, ('wav', '8svx'), 'save_sample')
        sample_idx = self._check_sample_idx(sample_idx)   # TypeError for a bool or a non-int; IndexError

        smp = self.samples[sample_idx - 1]

        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data")
        
        effective_sample_rate = self._get_effective_sample_rate(smp, period)
        audio = _wav.WavAudio(list(smp.waveform), smp.waveform.itemsize, 1, effective_sample_rate)
        if force_sample_rate is not None:
            audio = _wav.resample(audio, force_sample_rate)
        _samplefile.write(fname, audio, smp, kind, volume_max=self._SAMPLE_FILE_VOLUME_MAX,
                          loop_above=self._sample_loop_above(smp))

    '''
    -------------------------------------
    PATTERNS
    -------------------------------------
    '''

    @_old_pattern_keyword    # called ``pattern`` before 1.1.8
    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """
        ProTracker patterns have a fixed length of 64 rows; resizing is not
        supported. The sequence position is still checked, as in every other format.
        """
        if n_rows != self.ROWS:
            raise ValueError(f"{self._FORMAT_NAME} patterns have fixed 64 rows (got {n_rows}).")
        self._get_sequence_pattern(sequence_idx)


    def add_pattern(self) -> int:
        """
        Creates a brand new pattern, appends it to the pattern pool, and adds that pool index to the song sequence.

        :return: The new pattern pool index.
        """
        self._check_new_pattern()
        self.patterns.append(Pattern._from_cells(self.ROWS, self.n_channels, Note, {}))   # the grid is built when used
        n = len(self.patterns) - 1
        self.pattern_seq.append(n)
        self._on_mutation()

        return n
        

    '''
    -------------------------------------
    CHANNELS
    -------------------------------------
    '''

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every pattern (up to ``MAX_CHANNELS``)."""
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        if self.n_channels + count > self.MAX_CHANNELS:
            raise ValueError(f"Too many channels: {self.n_channels + count} "
                             f"({self._FORMAT_NAME} supports 1-{self.MAX_CHANNELS}).")
        for pat in self.patterns:
            for _ in range(count):
                pat.data.append([Note() for _ in range(pat.n_rows)])
            pat.n_channels += count
        self._n_channels += count
        self._on_mutation()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from every pattern."""
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def set_n_channels(self, n: int) -> None:
        """Add or remove channels at the end so the song has ``n`` (1-``MAX_CHANNELS``)."""
        if not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n} ({self._FORMAT_NAME} supports 1-{self.MAX_CHANNELS}).")
        if n > self.n_channels:
            self.add_channel(n - self.n_channels)
        while self.n_channels > n:
            self.remove_channel(self.n_channels - 1)


    '''
    -------------------------------------
    NOTES
    -------------------------------------
    '''


    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> _NoteT:
        """Return the stored raw note cell without sample-memory resolution.

        Raw sample values are the exact cell number (ProTracker stores `00..31`).
        Use this accessor when byte-level fidelity is required.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")

        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")

        return pat.data[channel][row]


_MODSongT = TypeVar('_MODSongT', bound='MODSong')   # copy() returns the song's own class


class MODSong(_ProTrackerSong[Note]):
    """A ProTracker MOD module (``.mod``): 4 channels, or 1-32 in multi-channel variants (``6CHN``, ``8CHN``, ...)."""

    _MAX_PATTERNS = 128
    _SAMPLE_FILE_LOOP_WORDS = True
    PAL_CLOCK = _PAL_CLOCK
    NTSC_SR = _NTSC_SR
    PERIOD_TABLE = _PERIOD_TABLE
    INV_PERIOD_TABLE = _INV_PERIOD_TABLE
    _SORTED_PERIODS = _SORTED_PERIODS
    # FLT8 / EXO8: the 128 order bytes as loaded when one is odd (2n + 1 names pattern n, as 2n
    # does), saved back while the orders they name are unchanged (b'': none odd, or not FLT8).
    _flt8_order_bytes = b''
    # 15-sample Soundtracker modules: the sample numbers past 15 that the cells named as loaded. They name no
    # sample, and are saved back.
    _loaded_past_15: frozenset[int] = frozenset()

    def __init__(self) -> None:
        """An empty 4-channel ProTracker module (``M.K.``) with one pattern: it can be saved as it is."""
        super().__init__()
        self._restart_position_raw = 127
        self._magic = "M.K."  # format tag read from the file; decides the old-timing heuristic
        # 15-sample Soundtracker modules (no tag): the version the heuristics in
        # nodmod.soundtracker guess, and whether Exy cells are auto volume slides. None for 31-sample MODs.
        self._stk_version: int | None = None
        self._stk_auto_slides = False
        # The order entries past the song length, as pattern numbers (FLT8: not doubled).
        # They are never played, but they can name "hidden" patterns: saved back after
        # the song's orders, so the file keeps storing those patterns.
        self._order_tail = b''

    def set_default_speed(self, speed: int) -> None:
        """Make the song start at ``speed`` ticks per row (1-31) with an ``Fxx`` on its first row.

        See :meth:`set_default_tempo`.
        """
        self._refuse_soundtracker("set_default_speed")
        super().set_default_speed(speed)

    def set_default_tempo(self, bpm: int) -> None:
        """Make the song start at ``bpm`` (32-255) with an ``Fxx`` on its first row.

        MOD files store no starting speed or tempo, so this writes the effect on
        row 0 of the first pattern played (orders before it naming no stored
        pattern, which are skipped, are passed over): it updates the ``Fxx``
        already setting the tempo there, or uses the first channel with an empty
        effect. That pattern sets the tempo again each time it is played.

        :raises ValueError: ``bpm`` is out of range, the song plays no pattern, or every channel on that
            row holds another effect.
        :raises NotImplementedError: A 15-sample Soundtracker module (see :meth:`convert_to_31_samples`).
        """
        self._refuse_soundtracker("set_default_tempo")
        super().set_default_tempo(bpm)

    def add_channel(self, count: int = 1) -> None:
        """Append empty channels to every pattern (up to 32).

        A song with other than 4 channels is saved with the tag that names its
        count (``6CHN``, ``8CHN``, ``16CH``, ...): FastTracker 2 and most modern
        players play those, ProTracker only plays 4-channel modules.
        """
        if count > 0:
            self._refuse_soundtracker("add_channel")
        super().add_channel(count)
        self._magic = self._tag_for_save()

    def remove_channel(self, channel: int) -> None:
        """Remove a channel from every pattern (see :meth:`add_channel` for the saved tag)."""
        self._refuse_soundtracker("remove_channel")
        super().remove_channel(channel)
        self._magic = self._tag_for_save()

    @property
    def file_extension(self) -> str:
        """File extension used when saving MOD songs."""
        return 'mod'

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

    _DIFF_PRIVATE = {**Song._DIFF_PRIVATE, '_magic': 'format_tag', '_restart_position_raw': 'restart_position_raw',
                     '_stk_version': 'soundtracker_version', '_stk_auto_slides': 'soundtracker_auto_slides'}

    def copy(self: _MODSongT) -> _MODSongT:
        """Return a deep copy of the song, of the song's own class (a subclass's copy is of that subclass)."""
        return copy.deepcopy(self)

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
        """The order playback restarts at, from the header byte (0 when it is out of range or not a restart position)."""
        if self._stk_version is not None:
            return 0  # Soundtracker's byte is a tempo
        restart = self._restart_position_raw
        if restart > len(self.pattern_seq) - 1 or restart == 0x78:
            return 0  # 0x78 is Soundtracker's tempo byte, 127 means "none"
        return restart

    def _patterns_renumbered(self, mapping: dict[int, int]) -> None:
        # Orders past the song length: keep those whose pattern stays, up to the first one whose pattern is gone.
        if self._order_tail:
            tail = []
            for order in self._order_tail:
                if order in mapping:
                    tail.append(mapping[order])
                elif self._names_no_pattern(order):
                    tail.append(order)
                else:
                    break
            self._order_tail = bytes(tail)

    def _check_orders_name_patterns(self) -> None:
        """Refuse an order naming a pattern the song does not have, unless its value names no stored
        pattern (in a 31-sample MOD, 128 and up; FLT8 / EXO8: 64 and up; a 15-sample one has none).
        A MOD file stores every pattern up to the highest one its orders name, so it would hold a blank
        pattern there, which plays; in the song, such an order plays no rows (#284)."""
        stored_limit = 256 if self._stk_version is not None else 64 if self._is_flt8() else 128
        for i, x in enumerate(self.pattern_seq):
            if len(self.patterns) <= x < stored_limit:
                raise ValueError(
                    f"Order {i} names pattern {x}, which the song does not have ({self._patterns_text()}): "
                    f"a {self._FORMAT_NAME} file stores every pattern up to the highest one its orders name, so "
                    "it would play there as a blank pattern. Add the pattern, or change the order.")

    def _names_no_pattern(self, order: int) -> bool:
        """True for an order past the song length that names no pattern the song can store, kept as it is,
        from the pattern count up: in a 31-sample MOD, 128-255 (FLT8 / EXO8, whose orders name 4-channel
        halves: 64-127, order bytes of 128 and up)."""
        if self._stk_version is not None:
            return False
        return order >= max(64 if self._is_flt8() else 128, len(self.patterns))

    def _timing_orders(self) -> list[int]:
        """The played orders for the playback simulation. In a 31-sample MOD other than FLT8 / EXO8,
        an order byte of 0xFF that names no stored pattern ends the song, as the end of the order
        list does (a jump past it plays on); other bytes naming none, 0xFE included, are skipped."""
        orders = list(self.pattern_seq)
        if 0xFF in orders and self._names_no_pattern(0xFF) and not self._is_flt8():
            orders = [ORDER_END if x == 0xFF else x for x in orders]
        return orders

    def _store_orders(self, orders, layout, setup, entry_of) -> None:
        self._order_tail = b''                   # orders past the song length: none of the subsong
        super()._store_orders(orders, layout, setup, entry_of)

    def _drop_dangling_order_tail(self) -> None:
        """Forget the orders past the song length if one names a pattern the file does not store (an order
        byte of 128 and up names none in 31-sample MODs: those are kept, see ``_names_no_pattern``)."""
        if any(x >= len(self.patterns) and not self._names_no_pattern(x) for x in self._order_tail):
            self._order_tail = b''  # saved as 0, as before; later patterns must not take their place

    def remove_all_patterns(self, sequence_only: bool) -> None:
        """
        Removes all patterns from the song sequence.

        :param sequence_only: If True, only the song sequence is cleared. The patterns are kept.
        """
        super().remove_all_patterns(sequence_only)
        if not sequence_only:
            self._order_tail = b''  # the patterns the orders past the song length named are gone

    def _odd_loop_text(self, start: int, length: int) -> str | None:
        """Why a MOD file cannot store the loop ``(start, length)`` (bytes), or None: its length is in words,
        and its start too but in 15-sample Soundtracker modules, which store it in bytes."""
        if length % 2 or (start % 2 and self._stk_version is None):
            where = "loop lengths are even" if self._stk_version is not None else "loop points are even"
            return f"Loop ({start}, {length}) is not in whole words: MOD {where}."
        return None

    # What a 15-sample Soundtracker module cannot store, refused when it is set and by save: samples past 15 (and
    # cells naming them, but those loaded), and loop starts past its 16-bit byte field.

    def _set_stk_version(self, version: int | None) -> None:
        self._stk_version = version
        self._NOTE_OCTAVES = (4, 6) if version is not None else MODSong._NOTE_OCTAVES
        self._CELL_INSTRUMENT_MAX = self.n_sample_slots   # what set_note takes
        self._loaded_past_15 = frozenset()

    def _cell_instrument_text(self, instrument_idx: int) -> str:
        if self._stk_version is not None and 15 < instrument_idx <= MODSong.SAMPLES:
            return self._past_15_text([instrument_idx])
        return super()._cell_instrument_text(instrument_idx)

    def _new_past_15(self, notes: Iterable[Note]) -> list[int]:
        """The sample numbers 16-31 that ``notes`` name and the loaded cells did not."""
        found = {note.instrument_idx for note in notes}
        return sorted(n for n in found if 15 < n <= MODSong.SAMPLES and n not in self._loaded_past_15)

    def _check_copied_cells(self, src, pat: Pattern, *, row: int | None = None, channel: int | None = None) -> None:
        if self._stk_version is None:
            return
        notes = [note for c, r, note in pat._cells_by_channel() if row in (None, r) and channel in (None, c)]
        if src is self:          # loaded cells can be copied within the song
            past = self._new_past_15(notes)
        else:
            past = sorted({note.instrument_idx for note in notes if 15 < note.instrument_idx <= MODSong.SAMPLES})
        if past:
            raise ValueError(self._past_15_text(past))
        for note in notes:
            if src is self and isinstance(note, _SoundtrackerNote) and note._raw_pitch:
                continue
            self._canonical_note(note.period)

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        super()._check_copied_pattern(pat, src_pattern_idx)
        if self._stk_version is None:
            # A copied legacy marker can represent an empty cell in the standard layout.
            for _, _, note in pat._cells_by_channel():
                if isinstance(note, _SoundtrackerNote):
                    note._raw_pitch = 0

    def _renumber_notes(self, mapping: dict[int, int]) -> None:
        super()._renumber_notes(mapping)
        if self._loaded_past_15:
            self._loaded_past_15 = frozenset(mapping.get(n, n) for n in self._loaded_past_15)

    @staticmethod
    def _past_15_text(slots: list[int]) -> str:
        return (f"A 15-sample Soundtracker module cannot hold samples past 15 (found {slots}); "
                "call convert_to_31_samples() first.")

    def _far_loop_text(self, start: int) -> str | None:
        if self._stk_version is None or start <= 0xFFFF:
            return None
        return f"Loop start {start} does not fit the file (expected 0-65535); call convert_to_31_samples() first."

    def _check_slot_stored(self, sample_idx: int, smp: Any = None) -> None:
        if sample_idx > self.n_sample_slots and (smp is None or smp._frame_count()):
            raise ValueError(self._past_15_text([sample_idx]))

    def _check_loop_points(self, start: int, length: int) -> None:
        if (problem := self._far_loop_text(start) or self._odd_loop_text(start, length)) is not None:
            raise ValueError(problem)

    def _pcm_set(self, target: Sample) -> None:
        self._fit_loop(target)

    def _sample_replaced(self, target: Sample) -> None:
        self._fit_loop(target)

    def _fit_loop(self, smp: Sample) -> None:
        """A loop cut by new data, made one a MOD file stores: whole words (else none)."""
        smp.repeat_len -= smp.repeat_len % 2
        if smp.repeat_len <= 0 or (smp.repeat_point % 2 and self._stk_version is None):
            smp.repeat_point, smp.repeat_len = 0, 0

    def _stored_sample(self, smp: Sample, what: str) -> Sample:
        """See :meth:`_SampleBankMixin._stored_sample`: a sample of a 15-sample Soundtracker module can loop from
        an odd byte, which a 31-sample one cannot store. A loop starting past byte 65535, which a 15-sample one
        cannot store, is refused."""
        start, length = smp.repeat_point, smp.repeat_len
        loops = length > 2 and start < smp._frame_count()  # (else it has no loop to change)
        far = self._far_loop_text(start)
        if far is not None and loops:
            raise ValueError(f"{what} {far[0].lower()}{far[1:]}")
        problem = self._odd_loop_text(start, length)
        if far is None and problem is None:
            return smp
        fitted = copy.deepcopy(smp)
        if far is not None:
            fitted.repeat_point = fitted.repeat_len = 0
        self._fit_loop(fitted)
        if loops and problem is not None:
            now = (f"the loop is ({fitted.repeat_point}, {fitted.repeat_len}) here"
                   if fitted.repeat_len > 2 else "the loop is dropped")
            name = f" ({smp.name!r})" if smp.name else ''
            warnings.warn(f"{what}{name}: {problem[0].lower()}{problem[1:-1]}; {now}.", UserWarning,
                          stacklevel=_user_stacklevel())
        return fitted

    def _refuse_soundtracker(self, what: str) -> None:
        if self._stk_version is not None:
            raise NotImplementedError(f"{what}: Soundtracker effects differ from ProTracker's; "
                                      "call convert_to_31_samples() first.")

    def _tracker_text(self) -> str:
        return self.soundtracker_version or ''

    def _check_tempo_scalable(self) -> None:
        self._refuse_soundtracker("scale_tempo")
        if self._uses_vblank_timing():
            raise ValueError("This module plays with VBlank timing (every Fxx sets the speed), "
                             "so it has no tempo to scale.")

    def _check_tempo_scaled(self) -> None:
        if self._uses_vblank_timing():
            raise ValueError("With the scaled tempos this module would play with VBlank timing "
                             "(see the timing notes in the README); try a factor closer to 1.")

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set MOD restart position as normalized value or raw header byte."""
        if position is None:
            self._restart_position_raw = 127
            return
        if not _is_index(position):
            raise TypeError(f"Invalid restart position type {type(position).__name__} (expected int or None).")
        if position < 0 or position > 255:
            raise ValueError(f"Invalid restart position {position} (expected 0-255).")
        if raw:
            self._restart_position_raw = position
            return
        self._restart_position_raw = position

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """
        Loads a song from a standard MOD file.

        :param fname: The module: a path, or a readable binary file object (read from its
            current position to the end).
        :param verbose: True to print progress messages (default: quiet).
        :param metadata_from_filename: When True, override metadata after load
            using ``artist - title`` parsing from the file path. By default,
            metadata is read from MOD file bytes.
        :param filename: For a file object, the name to use for ``metadata_from_filename``
            and messages (default: its ``name``; with neither, the metadata stays as loaded).
        :return: None.
        """

        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)

        self.load_warnings = []
        self._flt8_order_bytes = b''
        with contextlib.nullcontext(self._read_module(fname)) as data:
            if len(data) < 1084 and not _stk.looks_like_soundtracker(data):
                raise NotImplementedError(f"Invalid MOD file (truncated header, {len(data)} bytes).")

            def _decode_header_bytes(raw: bytes | bytearray) -> str:
                # 8-bit text, as trackers read it; save() writes it back byte for byte.
                return bytes(raw).decode('latin-1')

            self.artist = ""  # MOD files store no artist
            self.songname = _decode_header_bytes(bytes(data[:20])).rstrip('\x00')

            magic_string = _decode_header_bytes(data[1080:1080 + 4])
            n_channels = mod_tag_channels(magic_string)
            if n_channels is None and _stk.looks_like_soundtracker(data):
                self._load_soundtracker(data)
                self._drop_dangling_order_tail()
                if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
                    self.artist, self.songname = named
                self._on_mutation()
                if verbose:
                    print('done.')
                return
            self._set_stk_version(None)
            self._stk_auto_slides = False
            self._order_tail = b''
            sfx_samples = _stk.soundfx_samples(data) if n_channels is None else None
            if sfx_samples is not None:
                signature, sig_at = ('SONG', 60) if sfx_samples == 15 else ('SO31', 124)
                raise NotImplementedError("Not a supported MOD file: it has no format tag at byte 1080, and its "
                                          f"header is a SoundFX one (load it with SFXSong; its {signature!r} "
                                          f"signature at byte {sig_at} reads {bytes(data[sig_at:sig_at + 4])!r}).")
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
            if song_length > 128:
                # The order table holds 128 entries, so such a file plays all of them.
                self.load_warnings.append(f"The song length byte is {song_length}, past the 128 orders a MOD "
                                          "stores; all 128 are played and the length is saved as 128.")
                song_length = 128
            self._restart_position_raw = data[951]
            self.pattern_seq = [0] * song_length

            orders = list(data[952:952 + 128])
            stored_limit = 128  # order values from here on name no stored pattern
            past_flt8 = flt8 and any(x >= 128 for x in orders[:song_length])
            if flt8:
                # FLT8 orders name 4-channel halves: 0, 2, 4, ... An order byte from 128 on names
                # pattern 64 or later, past the 64 such a file can store (see the warning below).
                # An odd byte 2n + 1 names pattern n, as 2n does; the bytes are kept to save back.
                if any(x & 1 for x in orders):
                    self._flt8_order_bytes = bytes(orders)
                orders = [x // 2 for x in orders]
                stored_limit = 64
            for p in range(song_length):
                self.pattern_seq[p] = orders[p]
            self._order_tail = bytes(orders[song_length:])  # never played; saved back as they are

            # The file stores patterns 0 to the highest one the order table names.
            # Count all 128 entries (entries past the song length can name
            # "hidden" patterns), unless the file size fits only the patterns the song uses.
            sample_bytes = sum(2 * int.from_bytes(data[42 + i * 30:44 + i * 30], byteorder='big', signed=False)
                               for i in range(MODSong.SAMPLES))

            def fits(n_patterns: int) -> bool:  # (odd sizes: a stray byte)
                return len(data) & ~1 == 1084 + n_patterns * pattern_bytes + sample_bytes

            listed_patterns = max((x for x in orders if x < stored_limit), default=0) + 1
            if flt8:
                used_patterns = max(self.pattern_seq, default=0) + 1
                n_unique_patterns = used_patterns if fits(used_patterns) else listed_patterns
            else:
                # An order byte from 128 on names no stored pattern, unless the file size fits
                # the patterns up to the highest byte of the 128 (such a file stores up to 256).
                used_patterns = max((x for x in self.pattern_seq if x < 128), default=0) + 1
                all_patterns = max(orders) + 1
                n_unique_patterns = (used_patterns if fits(used_patterns) else
                                     all_patterns if fits(all_patterns) else listed_patterns)
            if 1084 + n_unique_patterns * pattern_bytes > len(data):
                self.load_warnings.append("The file ends inside the pattern data; the missing part is empty.")
            # Patterns read: a MOD song holds 128, so those from 128 on are read only when an order plays one.
            n_read = n_unique_patterns
            high = sorted({x for x in self.pattern_seq if x >= 128}) if not flt8 else []
            high_stored = [x for x in high if x < n_unique_patterns]
            high_missing = [x for x in high if x >= n_unique_patterns]
            if high_stored:
                self.load_warnings.append(
                    f"Some orders name patterns 128 and up ({', '.join(map(str, high_stored))}), which the file "
                    f"stores ({n_unique_patterns} patterns): they are read and played, but save() refuses more "
                    "than the 128 patterns a MOD song holds (remove_unused_patterns() renumbers the patterns "
                    "the song plays from 0).")
            elif n_unique_patterns > 128:
                n_read = 128
                self.load_warnings.append(
                    f"The file stores {n_unique_patterns} patterns (orders past the song length name patterns "
                    "128 and up); no order plays those from 128 on, which a MOD song cannot hold: they are not read.")
            skipped = [x for x in high_missing if x != 0xFF]
            if skipped:
                self.load_warnings.append(
                    f"Some orders name patterns the file does not store ({', '.join(map(str, skipped))}: "
                    "order bytes of 128 and up): they are skipped in playback, and saved back as they are.")
            if 0xFF in high_missing:
                # A played 0xFF naming no stored pattern ends the song (see _timing_orders).
                at = ', '.join(str(i) for i, x in enumerate(self.pattern_seq) if x == 0xFF)
                self.load_warnings.append(
                    f"Some orders are 0xFF (order {at}), naming no pattern the file stores: playback reaching one "
                    "ends the song, as the end of the order list does (a jump past it plays on); they are saved "
                    "back as they are.")
            if past_flt8:
                stored = (f"the file stores {n_unique_patterns} patterns, which a {magic_string} song cannot "
                          "save (see save())" if n_unique_patterns > 64
                          else "the file does not store them, so these orders are skipped")
                self.load_warnings.append(
                    f"Some orders name patterns past the 64 a {magic_string} file can store (order bytes of "
                    f"128 and up, as 4-channel halves pattern n is 2n): they are read as patterns 64-127, and {stored}.")
            
            self.patterns = []

            # ----------------------------
            # Load sample data
            # ----------------------------

            sample_lengths = [0] * MODSong.SAMPLES
            self.n_actual_samples = 0

            self.samples = [Sample() for _ in range(MODSong.SAMPLES)]

            # all the waveforms are stored right after the pattern data
            waveform_idx = 1084 + n_unique_patterns * pattern_bytes
            padding = _Padding(len(data))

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
                        # The zeros for the missing part count against the load's budget (see _Padding).
                        if _frames_to_load(sample_lengths[i], len(raw), 1, padding) < sample_lengths[i]:
                            self.load_warnings.append(_cut_sample_text(f"Sample {i + 1}", sample_lengths[i], len(raw)))
                        else:
                            self.load_warnings.append(
                                f"Sample {i + 1} is cut short by the end of the file; the missing part is silent.")
                            raw = raw.ljust(sample_lengths[i], b'\x00')
                    smp.waveform = array.array('b', raw)  # raw signed 8-bit values
                    waveform_idx += sample_lengths[i]

                self.samples[i] = smp

            # Data after the last sample (some files have a few stray bytes) is ignored.

            # ----------------------------
            # Load pattern data
            # ----------------------------

            for p in range(n_read):
                start = 1084 + p * pattern_bytes
                block = bytes(data[start:start + pattern_bytes]).ljust(pattern_bytes, b'\x00')  # past the end: empty
                self.patterns.append(MODSong._decode_pattern(block, n_channels, flt8))
            self._drop_dangling_order_tail()

            region = data[1084:1084 + n_read * pattern_bytes]
            if any(b & 0xE0 for b in region[0::4]):
                self.load_warnings.append(
                    "Some cells set the unused top bits of the sample number (damaged data?); "
                    "no tracker reads them, so they are ignored and not saved.")

        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist, self.songname = named

        self._on_mutation()
        if verbose:
            print('done.')

    @staticmethod
    def _decode_pattern(block: bytes, n_channels: int, flt8: bool = False, *, stk: bool = False) -> Pattern:
        """A stored 64-row pattern: its cells (4 bytes each, row by row; FLT8: channels 0-3 of all
        rows, then channels 4-7). Only cells that are not empty (four zero bytes) are decoded, and the
        grid is built when first used (see ``Pattern._from_cells``)."""
        cells: dict[int, dict[int, Note]] = {}
        for at in range(0, len(block), 4):
            note_raw = block[at:at + 4]
            if note_raw == _EMPTY_CELL:
                continue
            if flt8:
                half, cell = divmod(at, 1024)
                row, channel = cell // 16, half * 4 + cell % 16 // 4
            else:
                row, channel = divmod(at // 4, n_channels)
            note = MODSong._decode_cell(note_raw)
            if stk:
                period = ((note_raw[0] & 15) << 8) | note_raw[1]
                if period and period not in _stk._PERIODS:
                    # Preserve both off-table periods and exact notes outside the editable range.
                    original = _SoundtrackerNote(note.instrument_idx, note.period, note.effect)
                    original._raw_pitch = period
                    note = original
            cells.setdefault(channel, {})[row] = note
        return Pattern._from_cells(MODSong.ROWS, n_channels, Note, cells)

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

    def _load_soundtracker(self, data: bytes | bytearray) -> None:
        """Read a 15-sample Soundtracker module (see ``nodmod.soundtracker``)."""
        total = sum(2 * _stk.sample_header(data, i)[1] for i in range(15))
        n_patterns = _stk.pattern_count(data, total)
        if n_patterns is None:
            raise NotImplementedError("Not a supported MOD file: too short for the Soundtracker module its header describes.")
        try:
            version, self._stk_auto_slides = _stk.guess_version(data, n_patterns)
        except ValueError as exc:
            raise NotImplementedError(f"Not a supported MOD file: {exc}") from None
        self._set_stk_version(version)
        self._magic = ''
        self._n_channels = 4
        song_length = data[470]
        self._restart_position_raw = data[471]  # the tempo byte (see soundtracker_tempo)
        self.pattern_seq = list(data[472:472 + song_length])
        self._order_tail = bytes(data[472 + song_length:600])
        self.samples = [Sample() for _ in range(MODSong.SAMPLES)]
        offset = _stk.HEADER_SIZE + n_patterns * _stk.PATTERN_SIZE
        padding = _Padding(len(data))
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
                # The zeros for the missing part count against the load's budget (see _Padding).
                if _frames_to_load(2 * length, len(raw), 1, padding) < 2 * length:
                    self.load_warnings.append(_cut_sample_text(f"Sample {i + 1}", 2 * length, len(raw)))
                else:
                    self.load_warnings.append(
                        f"Sample {i + 1} is cut short by the end of the file; the missing part is silent.")
                    raw = raw.ljust(2 * length, b'\x00')
            smp.waveform = array.array('b', raw)
            offset += 2 * length
            self.samples[i] = smp
        self._update_n_actual_samples()
        self.patterns = []
        for p in range(n_patterns):
            base = _stk.HEADER_SIZE + p * _stk.PATTERN_SIZE
            if base + _stk.PATTERN_SIZE > len(data):
                self.load_warnings.append("The file ends inside the pattern data; the missing part is empty.")
            block = bytes(data[base:base + _stk.PATTERN_SIZE]).ljust(_stk.PATTERN_SIZE, b'\x00')
            self.patterns.append(MODSong._decode_pattern(block, 4, stk=True))
        self._loaded_past_15 = frozenset(self._new_past_15(note for pat in self.patterns for note in pattern_notes(pat)))

    @property
    def n_sample_slots(self) -> int:
        """31, or 15 for a 15-sample Soundtracker module (saved back with 15; see :meth:`convert_to_31_samples`)."""
        return 15 if self._stk_version is not None else MODSong.SAMPLES

    @property
    def soundtracker_version(self) -> str | None:
        """For a 15-sample module, the Soundtracker version that probably wrote it (guessed from its samples and effects), else None.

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
        version = self._stk_version
        assert version is not None   # convert_soundtracker() checked it
        tempo = self.soundtracker_tempo
        for pat in self.patterns:
            for column in pat.data:
                for note in column:
                    if isinstance(note, _SoundtrackerNote):
                        note._raw_pitch = 0
                    if note.effect:
                        effect = _stk.played_effect(note.effect, version, self._stk_auto_slides)
                        note.effect = '' if effect in ('F00',) else effect
        for smp in self.samples:
            smp.finetune = 0  # Soundtracker has no finetune: the byte does not play
            if smp.repeat_len > 2 and 0 < smp.repeat_point < len(smp.waveform):
                smp.waveform = smp.waveform[smp.repeat_point:]
                smp.repeat_point = 0
        self._set_stk_version(None)
        self.samples = [self._stored_sample(smp, f"Sample {idx}") for idx, smp in enumerate(self.samples, start=1)]
        self._stk_auto_slides = False
        self._magic = 'M.K.'  # the orders past the song length stay: a ProTracker file stores them too
        self._restart_position_raw = 127
        self._on_mutation()
        if tempo is not None and round(tempo) != 125:
            self._set_first_row_f(max(32, min(255, round(tempo))), 32, 255, "tempo")

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """
        Saves the song as a standard MOD file.

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds.
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes:
        """The bytes :meth:`save` writes."""
        if len(self.pattern_seq) == 0:
            raise ValueError("A MOD song needs at least one order (see add_to_sequence / set_sequence).")
        if not self.patterns:   # (#303)
            raise ValueError("A MOD song needs at least one pattern: a MOD file stores pattern 0 at least "
                             "(see add_pattern).")
        if len(self.pattern_seq) > 128 or len(self.patterns) > 128:
            raise OverflowError(f"Too many patterns (sequence: {len(self.pattern_seq)}, unique: {len(self.patterns)}). MOD supports up to 128.")
        stk = self._stk_version is not None
        if len(self.patterns) > 64 and self._is_flt8():
            raise OverflowError(f"Too many patterns ({len(self.patterns)}). A {self._tag_for_save()} MOD supports "
                                "up to 64: its orders name 4-channel halves, pattern n as 2n.")
        if len(self.patterns) > 64 and stk:   # (#297)
            raise OverflowError(f"Too many patterns ({len(self.patterns)}). A 15-sample Soundtracker MOD holds "
                                "up to 64: its orders name patterns 0-63.")
        # An order byte holds 0-255 (FLT8 / EXO8: the 4-channel half 2n, so patterns 0-127; a 15-sample
        # module 0-63); orders naming a pattern the song does not have are kept (players skip them)
        # where their value names no stored pattern (see _check_orders_name_patterns).
        if self._is_flt8():
            held = f"a {self._tag_for_save()} order holds patterns 0-127 (as 4-channel halves, pattern n as 2n)"
            self._check_saved_orders(127, held)
        else:
            self._check_saved_orders(63 if stk else 255, "a 15-sample Soundtracker order holds patterns 0-63" if stk
                                     else "a MOD order holds 0-255")
        self._check_orders_name_patterns()

        data = bytearray()

        str_to_bytes_padded = _encode_name

        # ----------------------------
        # Write the song title
        # ----------------------------

        data += str_to_bytes_padded(self.songname, 20)

        # ----------------------------
        # Write the sample headers
        # ----------------------------

        if stk:
            extra = [s + 1 for s in range(15, MODSong.SAMPLES) if len(self.samples[s].waveform)]
            # (pattern_notes reads the stored cells only while a grid is not built)
            past = extra or self._new_past_15(note for pat in self.patterns for note in pattern_notes(pat))
            if past:
                raise ValueError(self._past_15_text(past))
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

            where = f"Sample {s + 1}"
            _check_field(f"{where} finetune", smp.finetune, 0, 15)   # the low nibble: -8..-1 are 8-15
            _check_field(f"{where} volume", min(smp.volume, 64), 0, 64)   # past 64: saved as 64, with a warning
            if (far := self._far_loop_text(smp.repeat_point)) is not None:
                raise ValueError(f"{where} {far[0].lower()}{far[1:]}")
            _check_field(f"{where} loop start", smp.repeat_point, 0, 0x1FFFF)
            _check_field(f"{where} loop length", smp.repeat_len, 0, 0x1FFFF)
            if (problem := self._odd_loop_text(smp.repeat_point, smp.repeat_len)) is not None:
                raise ValueError(f"{where} {problem[0].lower()}{problem[1:]}")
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
        # The orders past the song length follow the song's (never played, but they keep the
        # patterns only they name stored), unless one names a pattern that is gone; those naming
        # no pattern a MOD stores (order bytes from 128 on) stay as they are.
        stored_limit = 256 if stk else 64 if flt8 else 128  # orders from here on name no stored pattern
        tail = list(self._order_tail[:128 - len(self.pattern_seq)])
        if any(x >= min(len(self.patterns), stored_limit) and not self._names_no_pattern(x) for x in tail):
            tail = []
        orders = list(self.pattern_seq) + tail
        # The file stores the patterns up to the highest one an order names.
        last_pattern = max((x for x in orders if x < stored_limit), default=0)
        orders += [0] * (128 - len(orders))
        if flt8:
            raw = self._flt8_order_bytes
            # FLT8 orders name 4-channel halves, pattern n as 2n; odd bytes as loaded stay while
            # the orders are unchanged.
            orders = list(raw) if raw and [x >> 1 for x in raw] == orders else [2 * x for x in orders]
        data += bytearray(orders)
        data += tag.encode('latin-1')

        # ----------------------------
        # Write the pattern data
        # ----------------------------

        illegal = 0
        for p in range(len(self.patterns)):

            if p > last_pattern:  # the file stores the patterns up to the highest one an order names
                break

            block = self._encode_pattern(p, flt8)
            if stk:
                # Moving or duplicating loaded exceptions can put a file over the recognition limits.
                score = _stk.malformed_cells(block, False)
                if p in self.pattern_seq:
                    illegal += score
                if ((p == 0 and score > _stk.MAX_FIRST_PATTERN_ERRORS)
                        or illegal > _stk.max_pattern_errors(last_pattern + 1)):
                    raise ValueError(f"Too many unusual cells for a recognizable 15-sample MOD (pattern {p}); "
                                     "call convert_to_31_samples() first.")
            data += block

        # ----------------------------
        # Write the sample data
        # ----------------------------

        for smp in self.samples:
            data += smp.waveform
            if len(smp.waveform) % 2:
                data += b'\x00'  # lengths are whole words

        return bytes(data)

    def _encode_pattern(self, p: int, flt8: bool) -> bytearray:
        """The stored bytes of pattern ``p``: 4 bytes per cell, row by row (FLT8: channels 0-3 of all
        rows, then channels 4-7). Empty cells are four zero bytes; a loaded pattern whose grid is not
        built has only its stored cells encoded."""
        pat = self.patterns[p]
        stored = pat._rows_of_cells()
        if stored is None:
            n_channels, n_rows = len(pat.data), len(pat.data[0])
        else:
            n_channels, n_rows = pat.n_channels, pat.n_rows
        if n_channels != self.n_channels:
            raise NotImplementedError(f"Pattern {p} has {n_channels} channels (the song has {self.n_channels}).")
        if n_rows != MODSong.ROWS:
            raise NotImplementedError(f"Cannot save MOD with {n_rows} rows (expected 64).")

        if stored is not None:
            cells = [(r, c, note) for r, row in enumerate(stored) for c, note in row]
        else:
            grid = pat.data
            cells = [(r, c, grid[c][r]) for half in (0, 4) for r in range(MODSong.ROWS) for c in range(half, half + 4)] \
                if flt8 else [(r, c, grid[c][r]) for r in range(MODSong.ROWS) for c in range(n_channels)]
        out = bytearray(len(_EMPTY_CELL) * MODSong.ROWS * n_channels)   # every cell empty to begin with
        for r, c, note in cells:
            if _is_blank(note):
                continue
            at = (c // 4) * 1024 + r * 16 + (c % 4) * 4 if flt8 else (r * n_channels + c) * 4
            out[at:at + 4] = self._encode_cell(note, p, r, c)
        return out

    def _encode_cell(self, note: Note, p: int, r: int, c: int) -> bytes:
        """The 4 bytes of a cell: sample number split over the high nibbles of bytes 0 and 2, 12-bit
        period, effect command nibble and parameter."""
        try:
            effect = self._canonical_effect(note.effect)
            pd = note._raw_pitch if self._stk_version is not None and isinstance(note, _SoundtrackerNote) else 0
            if not pd:
                period = self._canonical_note(note.period)
                pd = MODSong.INV_PERIOD_TABLE[period] if period else 0
            number = note.instrument_idx
            if number.__class__ is not int or number not in self._loaded_past_15:
                self._check_cell_instrument(number)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Pattern {p}, row {r}, channel {c}: {exc}") from None
        efx_type = int(effect[0], 16) if effect else 0
        efx_param = int(effect[1:], 16) if effect else 0
        return bytes(((note.instrument_idx & 0xF0) | ((pd & 0xF00) >> 8), pd & 0xFF,
                      ((note.instrument_idx & 0x0F) << 4) | efx_type, efx_param))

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
        if raw:
            self._check_slot_stored(sample_idx)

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
        self._check_loop_ints(start_byte, length_byte)
        if start_byte < 0:
            raise ValueError(f"Invalid loop start {start_byte} (expected >= 0).")
        if length_byte < 0:
            raise ValueError(f"Invalid loop length {length_byte} (expected >= 0).")
        smp = self.get_sample(sample_idx)
        self._check_loop_points(start_byte, length_byte)
        smp.repeat_point = start_byte
        smp.repeat_len = length_byte

    _TIMING_RULES = RULES['mod']

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation (ProTracker rules).

        Speed 6 and tempo 125 at the start. After the last order, playback
        continues at the restart position when the file sets a usable one;
        a played order byte of 0xFF naming no stored pattern ends the song
        the same way (see :meth:`_timing_orders`).

        :param vblank: Time ``Fxx`` >= 0x20 as speed (old Amiga VBlank timing)
            rather than tempo. None guesses from the module: see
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
                return None  # StarTrekker has no Exy commands (its Exy are synth macros, which do not play)
            if startrekker and command == 'F':
                param = min(param, 0x1F)  # StarTrekker caps the speed at 31
            if noisetracker and command == 'D':
                param = 0  # NoiseTracker always breaks to row 0
            return command, param

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            for channel, cell in row_cells(pat, row):
                effect = cell.effect
                if not effect:
                    continue
                parsed = parsed_effects.get(effect, _UNPARSED)
                if parsed is _UNPARSED:
                    parsed = parsed_effects[effect] = parse(effect)
                if parsed:
                    out.append((channel, *parsed))
            return out

        tempo = self.soundtracker_tempo   # None unless a 15-sample module (stk)
        if tempo is None:
            tempo = 125
        rules = self._timing_rules()
        if rules.vblank != vblank:
            rules = dataclasses.replace(rules, vblank=vblank)
        orders = self._timing_orders()
        # (pattern_seq keeps every order, 0xFF included: a row's sequence index is its order index)
        return TimingSetup(rules=rules, orders=orders, sequence_positions=range(len(orders)), patterns=self.patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=6, tempo=tempo, restart=restart)

    # Tags whose trackers had VBlank timing only (every Fxx plays as a speed).
    _NOISETRACKER_TAGS = frozenset({'N.T.', 'M&K!', 'FEST'})

    _STARTREKKER_TAGS = frozenset({'FLT4', 'FLT8', 'EXO4', 'EXO8'})

    def _is_noisetracker(self) -> bool:
        """Whether the module plays by NoiseTracker's rules (``Dxx`` breaks to row 0).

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
            for note in pattern_notes(pat):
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
        """Guess whether the module was written for VBlank timing.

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
                for _, cell in row_cells(pat, row):
                    effect = cell.effect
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

    def _is_flt8(self) -> bool:
        """True if the song is saved as a StarTrekker ``FLT8`` / ``EXO8`` module (patterns as two 4-channel halves)."""
        return self._stk_version is None and self._tag_for_save() in ('FLT8', 'EXO8')

    def _check_new_pattern(self, new_orders: int = 1) -> None:
        # FLT8 orders name 4-channel halves, pattern n as 2n: only patterns 0-63 fit in an order byte below 128.
        if len(self.patterns) >= 64 and self._is_flt8():
            raise ValueError(f"{self._tag_for_save()} MOD files hold at most 64 patterns "
                             "(their orders name 4-channel halves, pattern n as 2n).")
        # A 15-sample Soundtracker module's orders name patterns 0-63 (#297).
        if len(self.patterns) >= 64 and self._stk_version is not None:
            raise ValueError("15-sample Soundtracker MOD files hold at most 64 patterns (their orders name patterns "
                             "0-63; see convert_to_31_samples).")
        super()._check_new_pattern(new_orders)

    def _tag_for_save(self) -> str:
        """The format tag to write: the loaded one if it still names the channel count, else the usual one."""
        if mod_tag_channels(self._magic) == self.n_channels:
            return self._magic
        if self.n_channels == 4:
            return 'M.K.'
        return f"{self.n_channels}CHN" if self.n_channels < 10 else f"{self.n_channels}CH"

    @staticmethod
    def get_sample_from_note(note: bytes | bytearray) -> int:
        """
        Returns the sample number from a 4-byte note.

        :param note: A 4-byte note.
        :return: The sample number.
        """
        # Bit 4 of the first byte and the high nibble of the third (0-31). The first byte's
        # top 3 bits are read by no tracker; only damaged files set them.
        return (note[0] & 0x10) | (note[2] >> 4)

    @staticmethod
    def get_effect_from_note(note: bytes | bytearray) -> tuple[int, int]:
        """
        Returns the effect type and parameter from a note.
        Effects follow a hex format, e.g. E60 means (15,96) in decimal.

        :param note: A 4-byte note.
        :return: A tuple (int, int) containing the effect type and parameter.
        """
        return note[2] & 0x0F, note[3]

    @staticmethod
    def get_period_from_note(note: bytes | bytearray) -> str:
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
        # A period not in the table plays as the nearest note
        # (a tie goes to the higher note). 15-sample files also retain the original value.
        periods = MODSong._SORTED_PERIODS  # high to low
        for i, table_period in enumerate(periods):
            if period_raw >= table_period:
                if i > 0 and periods[i - 1] - period_raw < period_raw - table_period:
                    table_period = periods[i - 1]
                return MODSong.PERIOD_TABLE[table_period]
        return MODSong.PERIOD_TABLE[periods[-1]]
