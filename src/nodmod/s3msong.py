"""Support for loading, editing, and saving S3M modules (PCM and Adlib samples)."""

from __future__ import annotations

import copy
import array
import os
import struct
import sys
from typing import TYPE_CHECKING, Any, Callable, Iterator, TypeVar

from . import _samplefile, _wav
from . import scaling as _scaling
from .types import FileSource, FileTarget, Note, Pattern, S3MNote, S3MSample
from .effects import _UNNAMED_EFFECT_BASE, _played_effect_letter, _unnamed_effect_command
from ._effect_helpers import _effect_helper
from .song import (_check_cell_index, ORDER_END_MARKER, Song, _Padding, _PlaceholderPatterns, _check_field, _check_fields, _check_pattern_repeats, _saved_volume, _cut_sample_text, _decode_padded,
                   _encode_name, _index, _planar_frames_to_load, _rebuild_order_list)
from .instrument_memory import InstrumentMemoryMixin
from ._song_util import _stored_text
from ._sample_bank import _SampleBankMixin
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup, row_cells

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


_UNPARSED: Any = object()  # cache-miss marker (it stands in for a cached value)

_NoteT = TypeVar('_NoteT', bound=Note)


class _ScreamTrackerSong(InstrumentMemoryMixin[_NoteT], _SampleBankMixin, _PlaceholderPatterns):
    """Scream Tracker cells, effects and samples: what S3M, STM, STX, 669, PTM and FAR share (internal).

    Not a format: S3MSong adds S3M's channel table, header and file layout; STMSong,
    STXSong, Composer669Song, PTMSong and FARSong their own.
    """

    _FORMAT_NAME = 'S3M'   # in error messages
    _MAX_ORDERS = 256       # order-list entries the format stores (S3M: the end marker follows fewer than 256)
    _MAX_SPEED = 255        # Axx
    _VOLUMES: type[_scaling._Volumes] = _scaling._S3MVolumes
    # What a sample header stores: S3M (and STX) samples are 8- or 16-bit, with 28-character
    # names and 32-bit rates; STM and 669 narrow these.
    _SAMPLE_WIDTHS: tuple[int, ...] = (1, 2)
    # S3M sample headers can mark a sample stereo (flag 0x02); the other formats' samples are mono.
    _STEREO_SAMPLES = False
    # S3M and STX sample headers can hold Adlib (OPL2 FM) instruments; the other formats' samples are all PCM.
    _ADLIB_SAMPLES = False
    _MAX_SAMPLE_NAME = 28
    _MAX_SAMPLE_RATE = 0xFFFFFFFF
    _FIXED_SAMPLE_RATE: int | None = None   # 669: every sample plays at 8363 Hz (WAVs are resampled to it)
    _DIFF_SKIP = Song._DIFF_SKIP | {'n_actual_samples'}   # derived from the samples

    def __init__(self) -> None:
        super().__init__()
        self.samples: list[S3MSample] = [S3MSample() for _ in range(self.MAX_SAMPLES)]
        self.n_actual_samples = 0
        # Problems found while loading a damaged file (parts that are missing or cut short; #296).
        self.load_warnings: list[str] = []

    # What a cell can hold (see Song._canonical_note / _canonical_effect).
    _NOTE_SPECIALS: tuple[str, ...] = ('off',)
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

    @property
    def default_speed(self) -> int:
        """Ticks per row at the start of the song (stored as ``initial_speed``; XM's name)."""
        return self.initial_speed

    @default_speed.setter
    def default_speed(self, value: int) -> None:
        self.initial_speed = value

    @property
    def default_tempo(self) -> float:
        """Tempo (BPM) at the start of the song (stored as ``initial_tempo``; XM's name)."""
        return self.initial_tempo

    @default_tempo.setter
    def default_tempo(self, value: int) -> None:
        self.initial_tempo = value

    def _new_pattern(self) -> Pattern:
        """Create a new empty S3M pattern using S3M note objects (its grid is built when first used)."""
        return Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, {})

    def add_pattern(self, n_rows: int = ROWS) -> int:
        """Append a new 64-row pattern and add it to the order list."""
        if n_rows != self.ROWS:
            raise ValueError(f"{self._FORMAT_NAME} patterns have fixed 64 rows (got {n_rows}).")
        self._check_new_pattern()
        self.patterns.append(self._new_pattern())
        pat_idx = len(self.patterns) - 1
        self.pattern_seq.append(pat_idx)
        self._sequence_changed()
        self._on_mutation()
        return pat_idx

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Validate pattern size requests for S3M's fixed 64-row patterns."""
        if n_rows != self.ROWS:
            raise ValueError(f"{self._FORMAT_NAME} patterns have fixed 64 rows (got {n_rows}).")
        self._get_sequence_pattern(sequence_idx)

    def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> _NoteT:
        """Return the stored note at a given sequence position, row, and compact channel.

        The instrument is exactly what the cell stores (``0`` = no instrument in
        this cell). ``get_note()`` (default ``resolved=True``) instead reports
        the instrument recalled from channel memory for note cells without one.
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
        volume: int | None = None,
    ) -> None:
        """Write a note into a pattern slot.

        Without ``effect`` the cell keeps its current effect.
        If ``volume`` is ``None``, the existing volume-column value is kept.

        :param sequence_idx: The 0-based sequence index to modify.
        :param channel: The 0-based compact channel index to modify.
        :param row: The 0-based row index to modify.
        :param instrument_idx: The 1-based sample index to write, or 0 for none.
        :param period: Note text such as ``C-5``. DSM accepts ``C-0`` through
            ``B-9`` and an empty string. Only formats with a note cut accept ``off``.
        :param effect: Effect text. Omitted (``None``): the cell keeps its current effect. ``''``: the effect is cleared unless it is a global one (speed, tempo, jump, break, pattern loop or delay, global volume), which is kept.
        :param volume: Volume-column value in ``0..64``, or ``None`` to preserve it.
        :raises ValueError: The format cannot store the note, effect, sample number or volume.
        """
        period = self._canonical_note(period)
        instrument_idx = self._check_cell_instrument(instrument_idx)
        if effect is not None:
            effect = self._canonical_effect(effect)
        if volume is not None and volume.__class__ is not int:
            volume = self._cell_volume(volume)
        if volume is not None and not -1 <= volume <= 64:
            raise ValueError(f"Invalid {self._FORMAT_NAME} volume {volume} (expected 0-64, or -1 for none).")
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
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

    def _cell_volume(self, volume: Any) -> int:
        """A volume-column value given as other than an ``int``, as one (a numpy int); TypeError for a bool or a non-int."""
        if isinstance(volume, bool):
            raise TypeError(f"Invalid {self._FORMAT_NAME} volume {volume!r} (expected an int, not a bool).")
        return _index(f'{self._FORMAT_NAME} volume', volume)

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
    def set_volume(self: _ScreamTrackerSong[S3MNote], sequence_idx: int, channel: int, row: int, volume: int,
                   *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64, in the cell's volume column (S3M has no set-volume effect)."""
        volume = self._check_range("volume", volume, 0, 64)
        self.get_note_raw(sequence_idx, row, channel).volume = volume
        self._on_mutation()

    # Sample editing. The format has fixed 1-based sample slots (99 in S3M, 31 in
    # STM, 96 in STX, 64 in 669); a note plays the sample whose number it carries.
    # A sample's rate (``c2spd``) is the rate the note ``_RATE_NOTE`` plays it at
    # (S3M's C-4, STM's and STX's C-2; see the README).

    def _free_slot(self, sample_idx: int | None) -> int:
        """Return ``sample_idx`` after checking it, or the first empty slot."""
        if sample_idx is not None:
            return self._check_sample_idx(sample_idx)   # as an int; TypeError for a bool or a non-int
        for idx, sample in enumerate(self.samples, start=1):
            if self._slot_is_free(sample):
                return idx
        raise ValueError(f"All {self.MAX_SAMPLES} sample slots are used.")

    def _slot_is_free(self, sample: S3MSample) -> bool:
        """An empty slot that is not an Adlib instrument (which has no waveform)."""
        return sample.length == 0 and sample.instrument_type in (0, 1)

    _SAMPLE_CLASS: Callable[[], S3MSample] = S3MSample
    _NOTE_CLASS: type[Note] = S3MNote

    if TYPE_CHECKING:
        def get_sample(self, sample_idx: int) -> S3MSample: ...   # for type checkers only: S3M's samples

    @property
    def _bank_size(self) -> int:
        return self.MAX_SAMPLES

    def _check_pcm_slot(self, target: S3MSample, sample_idx: int) -> None:
        if target.instrument_type not in (0, 1):
            raise ValueError(f"Sample {sample_idx} is an Adlib instrument, not a PCM sample.")

    def _pcm_set(self, target: S3MSample) -> None:
        if target.instrument_type == 0:     # an empty slot becomes a sample
            target.instrument_type = 1
            target.volume = target.volume or 64
            target.c2spd = target.c2spd or 8363
            self._sample_changed(target)    # its loop / 16-bit flags, now that it is a sample

    def _refuse_stereo_samples(self) -> None:
        """Raise ValueError naming the first stereo sample, in a format whose samples are mono (on save)."""
        if self._STEREO_SAMPLES:
            return
        for idx, smp in enumerate(self.samples, start=1):
            if smp.is_stereo and not (self._ADLIB_SAMPLES and smp.is_adlib):   # (#318)
                raise ValueError(f"Sample {idx} is stereo; {self._FORMAT_NAME} samples are mono "
                                 "(mix it down, for example with set_sample_pcm).")

    def _check_replacement_sample(self, new: S3MSample, keep_tuning: bool) -> None:
        if new.is_stereo and not self._STEREO_SAMPLES:
            raise ValueError(f"{self._FORMAT_NAME} samples are mono; mix the sample down first "
                             "(for example with set_sample_pcm in its own song).")
        if new.is_16bit and 2 not in self._SAMPLE_WIDTHS:
            raise ValueError(f"{self._FORMAT_NAME} samples are 8-bit; convert the sample first "
                             "(for example with set_sample_pcm(..., sample_width=1) in its own song).")
        if not keep_tuning and new.c2spd < 0:
            raise ValueError(f"Invalid sample rate {new.c2spd} Hz (expected a positive number).")
        if not keep_tuning and new.c2spd > self._MAX_SAMPLE_RATE:
            raise ValueError(f"The sample's rate {new.c2spd} Hz is above {self._FORMAT_NAME}'s "
                             f"{self._MAX_SAMPLE_RATE} Hz (keep_tuning=True keeps this sample's rate).")

    def _sample_replaced(self, target: S3MSample) -> None:
        target.instrument_type = 1
        self._sample_changed(target)    # its loop / 16-bit flags, now that it is a sample

    def _sample_from_wav(self, path: str) -> S3MSample:
        scratch = type(self)()   # the format's own load_sample (STM, STX and 669 reduce audio to 8 bits)
        return scratch.get_sample(scratch.load_sample(path, 1))

    def _store_sample(self, sample: S3MSample, sample_idx: int | None) -> int:
        self._check_sample_frames(_frame_count(sample.waveform, sample.is_16bit, "The sample's waveform"),
                                  sample.is_16bit)
        idx = self._free_slot(sample_idx)
        self._sample_changed(sample)     # flags follow the new sample's width and loop
        self.samples[idx - 1] = sample
        self._update_n_actual_samples()
        self._on_mutation()
        return idx

    @_samplefile.loads_sample_files(lambda result, args: (result,), stereo=lambda song: song._STEREO_SAMPLES)
    def load_sample(self, fname: FileSource, sample_idx: int | None = None, name: str | None = None) -> int:
        """Load a WAV or 8SVX file (told apart by their header bytes) into a sample slot and return its
        1-based index. An 8SVX file's name, volume and loop are kept.

        ``fname`` is a path, an ``os.PathLike`` or a binary file object holding
        8/16/24/32-bit PCM or 32/64-bit floating-point audio. The WAV's sample rate
        becomes the sample's ``c2spd``, so the note ``C-4`` plays it at its original
        pitch. In S3M, DTM and GT2 stereo audio stays stereo (``waveform`` and ``waveform_right``)
        and more channels are mixed down to mono; the other formats' samples are mono,
        so they mix down any audio with more than one channel. 24-bit, 32-bit and
        floating-point audio is reduced to 16 bits
        (in STM, STX and 669, whose samples are 8-bit, to 8 bits). STM resamples audio
        above 65535 Hz to 65535 Hz, and 669, whose samples all play at 8363 Hz, resamples
        every WAV to 8363 Hz, so it keeps its pitch.

        :param sample_idx: Slot to fill (1 to ``MAX_SAMPLES``); ``None`` for the first empty one.
        :param name: Sample name (at most 28 characters, STM and 669 12); defaults to the file name.
        """
        if name is not None:
            self._check_sample_name(name)
        audio = _wav.read_wav(fname)
        if audio.channels > (2 if self._STEREO_SAMPLES else 1):
            audio = _wav.to_mono(audio)
        if audio.width > 2:
            audio = _wav.to_width(audio, 2)
        rate = self._FIXED_SAMPLE_RATE or min(audio.rate, self._MAX_SAMPLE_RATE)
        if audio.rate != rate:      # 669 plays every sample at 8363 Hz; STM stores rates up to 65535 Hz
            if audio.rate > 0:      # checked first: audio at a tiny rate would grow without bound
                frames = len(audio.samples) // audio.channels
                resampled = frames * rate // audio.rate
                self._check_sample_frames(resampled, audio.width == 2 and 2 in self._SAMPLE_WIDTHS)
                _wav.check_growth(frames, resampled, audio.rate, rate)
            audio = _wav.resample(audio, rate)
        if audio.width == 2 and 2 not in self._SAMPLE_WIDTHS:   # 8-bit formats: rounded to the nearest step
            audio = _wav.WavAudio([min(127, (v + 128) >> 8) for v in audio.samples], 1, 1, audio.rate)
        file_name = _wav.source_name(fname)
        sample = S3MSample()
        sample.instrument_type = 1
        sample.name = os.path.splitext(file_name)[0][:self._MAX_SAMPLE_NAME] if name is None else name
        sample.filename = file_name[:12] if self._STORES_SAMPLE_FILENAME else ''
        sample.is_16bit = audio.width == 2
        sample.c2spd = audio.rate
        sample.volume = 64
        pcm = _wav.to_array(audio)
        if audio.channels == 2:
            sample.is_stereo = True
            sample.waveform, sample.waveform_right = pcm[0::2], pcm[1::2]
        else:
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
        :param sample_width: 1 for 8-bit PCM. Formats with 16-bit support, including
            S3M and GDM, also accept 2. DSM, AMF and PSM require 1.
        :param c2spd: Rate in Hz the note ``_RATE_NOTE`` (``C-4`` in S3M) plays the sample at.
        :param name: Sample name. S3M and DSM allow 28 characters, GDM and
            DSMI AMF 32, Asylum AMF 22, PSM16 24 and chunked PSM 33.
        :param sample_idx: Slot to fill (1 to ``MAX_SAMPLES``); ``None`` for the first empty one.
        """
        sample_width = _index('sample_width', sample_width)   # TypeError for a bool or a non-int
        if sample_width not in self._SAMPLE_WIDTHS:
            if sample_width in (1, 2):
                raise ValueError(f"{self._FORMAT_NAME} samples are 8-bit (sample_width=1).")
            raise ValueError(f"Invalid sample_width {sample_width} (expected 1 or 2).")
        c2spd = self._check_range("c2spd", c2spd, 1, self._MAX_SAMPLE_RATE)
        self._check_sample_name(name)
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

    def save_sample(self, sample_idx: int, fname: FileTarget, *, file_format: str | None = None) -> None:
        """Write a sample to a WAV file at its ``c2spd`` (the rate of the note C-4; 0 writes 8363 Hz).

        Stereo samples in S3M, DTM and GT2 give stereo WAV files.
        ``fname`` is a path, an ``os.PathLike`` or a binary file object.
        ``file_format`` (keyword): ``'wav'`` or ``'8svx'`` (8-bit mono samples); ``None`` picks it from
        ``fname``'s extension (``.8svx``, ``.iff`` and ``.svx`` give 8SVX; any other, a type the sample cannot take, or a file object
        without a name, WAV).
        """
        kind = _samplefile.resolve(fname, file_format, ('wav', '8svx'), 'save_sample')
        smp = self.get_sample(sample_idx)
        if len(smp.waveform) == 0:
            raise ValueError(f"Sample {sample_idx} has no waveform data.")
        width = 2 if smp.is_16bit else 1
        typecode = 'h' if smp.is_16bit else 'b'
        pcm = _channel_pcm(smp.waveform, smp.is_16bit, f"Sample {sample_idx}'s waveform")
        channels = 1
        if smp.is_stereo:       # its channels as save() checks them (#310)
            right_data = smp.waveform_right
            right = None if right_data is None else _channel_pcm(right_data, smp.is_16bit,
                                                                 f"Sample {sample_idx}'s waveform_right")
            if right is None or len(right) != len(pcm):
                found = 'none' if right is None else f"{len(right)} frames"
                raise ValueError(f"Sample {sample_idx} is stereo: waveform_right needs the same length as "
                                 f"waveform ({len(pcm)} frames; found {found}).")
            frames, pcm = pcm, array.array(typecode, bytes(2 * width * len(pcm)))
            pcm[0::2], pcm[1::2] = frames, right
            channels = 2
        rate = smp.c2spd if smp.c2spd > 0 else 8363   # a rate of 0 plays at 8363 Hz
        audio = _wav.WavAudio(list(pcm), width, channels, rate)
        _samplefile.write(fname, audio, smp, kind, volume_max=self._SAMPLE_FILE_VOLUME_MAX)

    _SAMPLE_TUNING_FIELDS: tuple[str, ...] = ('c2spd',)

    def _check_sample_name(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"A sample name must be a string (got {name!r}).")
        if len(name) > self._MAX_SAMPLE_NAME:
            raise ValueError(f"Sample name {name!r} is longer than {self._MAX_SAMPLE_NAME} characters.")

    def set_sample_name(self, sample_idx: int, name: str) -> None:
        """Rename a sample (at most 28 characters; STM and 669 12)."""
        self._check_sample_name(name)
        self.get_sample(sample_idx).name = name

    def set_sample_volume(self, sample_idx: int, volume: int) -> None:
        """Set the volume notes start with when they use this sample, 0-64."""
        volume = self._check_range("sample volume", volume, 0, 64)
        self.get_sample(sample_idx).volume = volume

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Loop the sample from ``start`` for ``length`` samples (forward; these formats have no other loop). ``length`` 0 turns it off."""
        self._check_loop_ints(start, length)
        smp = self.get_sample(sample_idx)
        frames = _frame_count(smp.waveform, smp.is_16bit, f"Sample {sample_idx}'s waveform")
        if start < 0 or length < 0 or start + length > frames:
            raise ValueError(f"Loop {start}+{length} does not fit sample {sample_idx} ({frames} samples).")
        smp.repeat_point, smp.repeat_len = (start, length) if length else (0, 0)
        self._sample_changed(smp)

    def set_sample_rate(self, sample_idx: int, c2spd: int) -> None:
        """Set the rate in Hz the note ``C-4`` plays the sample at (S3M's "C2 speed"); it tunes the sample."""
        c2spd = self._check_range("c2spd", c2spd, 1, self._MAX_SAMPLE_RATE)
        self.get_sample(sample_idx).c2spd = c2spd
        self._on_mutation()

    def get_sample_rate(self, sample_idx: int) -> int:
        """Return the rate in Hz the note ``C-4`` plays the sample at (its c2spd)."""
        return self.get_sample(sample_idx).c2spd

    _RATE_NOTE = 'C-4'   # the note get_sample_rate() refers to (STM/STX: C-2, 669: C-5)

    def _played_rate(self, smp: S3MSample, sample_idx: int) -> int:
        """The rate the reference note plays a sample at in S3M (and STX):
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
        rate: a rate of 0 plays as 8363 Hz, and in S3M and STX rates
        under 1024 Hz at 1024 Hz (669 always plays at 8363 Hz). Other notes are
        scaled by equal temperament. Loops are not counted. Players cap very high
        pitches, so extreme notes play longer than this.

        :raises ValueError: The sample has no data (Adlib instruments have none), its
            rate is negative, or ``period`` is not a note of the format.
        """
        smp = self.get_sample(sample_idx)
        return self._sample_seconds(smp, f"Sample {sample_idx}", self._played_rate(smp, sample_idx),
                                    period, self._RATE_NOTE)

    # Loops: a loop is on when its length is above 0. S3M and STX players do not play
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

    def _encode_note_value(self, period: str) -> int:
        """Return the S3M note byte of a cell's note: octave in the high nibble, semitone in the low one; 254 off, 255 none."""
        text = self._canonical_note(period)
        if text == '':
            return 255
        if text == 'off':
            return 254
        return (int(text[2]) << 4) | Song.PERIOD_SEQ.index(text[:2])

    @staticmethod
    def _decode_note_value(note_value: int) -> str:
        """Convert an S3M note byte into a note string or an empty slot marker."""
        if note_value == 255:
            return ''
        if note_value == 254:
            return 'off'
        if note_value >= 0xF0:
            return ''  # other values from 0xF0 up mean no note
        # Octave in the high nibble, semitone in the low one. Semitones 12-15 carry
        # into the next octave; the top is B-9.
        index = min((note_value >> 4) * 12 + (note_value & 0x0F), 119)
        return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"

    _decode_text = staticmethod(_decode_padded)     # an S3M fixed-width text field


class _S3MSampleHeaders:
    """S3M's 80-byte sample headers and sample data, which S3M and STX files share (internal).

    Reads ``sample_type`` (1: signed data, 2: unsigned) and ``instrument_offsets``.
    """

    _ADLIB_SAMPLES = True   # these headers hold Adlib instruments (types 2-7) as well as PCM samples

    def _sample_changed(self, sample) -> None:
        # S3M and STX sample headers store flags: the loop, stereo and 16-bit bits of ``flags`` follow the sample, as save() writes them.
        if getattr(sample, 'instrument_type', 1) == 1:
            sample.flags = (sample.flags & ~0x07) | (0x01 if sample.repeat_len > 0 else 0) \
                | (0x02 if sample.is_stereo else 0) | (0x04 if sample.is_16bit else 0)

    def _load_pcm_instruments(self, data: bytes, fname: str) -> None:
        """Load PCM instrument headers and sample bodies from an S3M file image."""
        self.samples = [S3MSample() for _ in range(self.MAX_SAMPLES)]
        padding = _Padding(len(data))

        for inst_idx, inst_offset in enumerate(self.instrument_offsets, start=1):
            if inst_offset + 80 > len(data):
                raise NotImplementedError(
                    f"Invalid S3M instrument pointer for instrument {inst_idx} in {os.path.basename(fname)}."
                )

            inst = data[inst_offset:inst_offset + 80]
            inst_type = inst[0]
            sample = S3MSample()
            sample.instrument_type = inst_type
            sample._s3m_filename_raw, sample._s3m_name_raw = bytes(inst[1:13]), bytes(inst[48:76])   # saved as loaded
            sample.filename = self._decode_text(sample._s3m_filename_raw)
            sample.name = self._decode_text(sample._s3m_name_raw)
            sample._signature = inst[76:80].decode('latin-1', errors='replace')

            if inst_type == 0:
                self.samples[inst_idx - 1] = sample
                continue

            if 2 <= inst_type <= 7:
                sample.opl_registers = bytes(inst[16:28])
                sample.volume = inst[28]
                if sample.volume > 64:
                    sample._stored_volume = sample.volume   # past 64: saved again as stored while unchanged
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
            if sample.volume > 64:
                sample._stored_volume = sample.volume   # past 64: saved again as stored while unchanged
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
            if sample.is_stereo and not self._STEREO_SAMPLES:
                raise NotImplementedError(
                    f"Stereo samples are not part of the {self._FORMAT_NAME} format "
                    f"(instrument {inst_idx} in {os.path.basename(fname)}): {self._MONO_SAMPLES_REASON}"
                )

            # ``length`` counts frames per channel: a stereo sample stores its left channel, then its right one.
            # A sample the end of the file cuts short keeps its length while the zeros for the missing part fit
            # the load's budget, and otherwise the frames the file holds (see _planar_frames_to_load; #305).
            width, channels = (2 if sample.is_16bit else 1), (2 if sample.is_stereo else 1)
            offset = sample.sample_offset
            frames = length_units if offset else 0
            kept = _planar_frames_to_load(frames, len(data) - offset, width, channels, padding) if frames else 0
            sample.waveform = self._decode_sample_waveform(data, offset, kept * width, sample.is_16bit)
            if sample.is_stereo:    # (an empty stereo sample too: an empty right channel; #310)
                sample.waveform_right = self._decode_sample_waveform(
                    data, offset + frames * width, kept * width, sample.is_16bit)
            if kept:   # data other samples read too counts (see _Padding)
                stored = frames * width * channels      # (stereo: both channels, one after the other)
                padding.claim(offset, offset + stored, kept * width * channels)
            if kept < frames:
                self.load_warnings.append(_cut_sample_text(f"Sample {inst_idx}", frames, kept))
            elif frames and offset + frames * width * channels > len(data):
                self.load_warnings.append(f"Sample {inst_idx} is cut short by the end of the file; the missing "
                                          "part is silent.")

            sample.repeat_point = loop_start
            if sample.flags & 0x01 and loop_end > loop_start:
                sample.repeat_len = loop_end - loop_start
            else:
                sample.repeat_len = 0
            if kept < frames and sample.repeat_point + sample.repeat_len > kept:   # a loop past the frames kept
                sample.repeat_len = max(0, kept - sample.repeat_point)
                if sample.repeat_len < 2:
                    sample.repeat_point = sample.repeat_len = 0
                self._sample_changed(sample)

            self.samples[inst_idx - 1] = sample

        self._update_n_actual_samples()

    def _decode_sample_waveform(self, data: bytes, offset: int, byte_length: int, is_16bit: bool):
        """Decode signed or unsigned S3M PCM sample data into an array object (the part past the end of the
        file silent)."""
        if offset == 0 or byte_length == 0:
            return array.array('h' if is_16bit else 'b')
        raw = data[offset:offset + byte_length]
        if is_16bit and len(raw) % 2:
            raw = raw[:-1]      # (a frame the end of the file cuts in two is silent)
        if self.sample_type != 1:
            raw = _flip_sign(raw, is_16bit)  # unsigned -> signed
        waveform = array.array('h' if is_16bit else 'b')
        waveform.frombytes(raw)
        if is_16bit and sys.byteorder != 'little':
            waveform.byteswap()
        if len(raw) < byte_length:
            waveform.frombytes(bytes(byte_length - len(raw)))
        return waveform

    # Why a format of these headers has no stereo samples (STX), in load errors.
    _MONO_SAMPLES_REASON = ''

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
            _check_field(f"Sample {sample_idx} pack", sample.pack, 0, 0xFF)   # (a value no file stores)
            raise NotImplementedError(f"Packed S3M samples are not supported yet (sample {sample_idx}).")
        self._check_stereo_for_save(sample, sample_idx)

    def _check_stereo_for_save(self, sample: S3MSample, sample_idx: int) -> None:
        """Raise ValueError if a stereo sample cannot be saved: the format has none, or its channels differ in length."""
        if not sample.is_stereo or sample.is_adlib:
            return
        if not self._STEREO_SAMPLES:     # an empty sample too: its header would carry the stereo flag (#310)
            raise ValueError(f"Sample {sample_idx} is stereo; {self._FORMAT_NAME} samples are mono "
                             "(mix it down, for example with set_sample_pcm).")
        right = sample.waveform_right
        if not len(sample.waveform) and (right is None or not len(right)):
            return      # an empty stereo sample: its header stores no data
        frames = _frame_count(sample.waveform, sample.is_16bit, f"Sample {sample_idx}'s waveform")
        found_frames = None if right is None else _frame_count(right, sample.is_16bit,
                                                               f"Sample {sample_idx}'s waveform_right")
        if found_frames != frames:
            found = 'none' if found_frames is None else f"{found_frames} frames"
            raise ValueError(f"Sample {sample_idx} is stereo: waveform_right needs the same length as waveform "
                             f"({frames} frames; found {found}).")

    def _build_instrument_header(self, sample: S3MSample, sample_paragraph: int) -> bytes:
        """Assemble the 80-byte S3M instrument header for one sample slot."""
        where = next((f"Sample {i}" for i, smp in enumerate(self.samples, start=1) if smp is sample), "Sample")
        header = bytearray(80)
        instrument_type = 1 if self._sample_slot_used(sample) and (sample.instrument_type == 1 or len(sample.waveform) > 0) else 0
        if sample.instrument_type in {2, 3, 4, 5, 6, 7}:
            instrument_type = sample.instrument_type
        if sample.is_adlib:
            header[:] = getattr(sample, '_adlib_header', b'').ljust(80, b'\x00')[:80]
            if not getattr(sample, '_adlib_header', b''):
                header[76:80] = b'SCRI'
        header[0] = instrument_type
        header[1:13] = _stored_text(getattr(sample, '_s3m_filename_raw', None), sample.filename, 12)
        if sample.is_adlib:
            header[16:28] = bytes(sample.opl_registers)
            header[28] = (sample.volume if sample.volume == sample.__dict__.get('_stored_volume')
                          else _saved_volume(where, sample.volume))
            struct.pack_into('<I', header, 32, _check_field(f"{where} C4 rate", sample.c2spd, 0, 0xFFFFFFFF))
        elif instrument_type == 1:
            header[13] = (sample_paragraph >> 16) & 0xFF
            struct.pack_into('<H', header, 14, sample_paragraph & 0xFFFF)
            struct.pack_into('<I', header, 16, _frame_count(sample.waveform, sample.is_16bit))
            loop_start = sample.repeat_point
            loop_end = sample.repeat_point + sample.repeat_len
            _check_field(f"{where} loop start", loop_start, 0, 0xFFFFFFFF)
            _check_field(f"{where} loop end", loop_end, 0, 0xFFFFFFFF)
            struct.pack_into('<I', header, 20, loop_start)
            struct.pack_into('<I', header, 24, loop_end)
            header[28] = (sample.volume if sample.volume == sample.__dict__.get('_stored_volume')
                          else _saved_volume(where, sample.volume))
            header[29] = _check_field(f"{where} dsk byte", int(getattr(sample, 'dsk', 0)), 0, 0xFF)  # header byte 29
            header[30] = sample.pack
            flags = _check_field(f"{where} flags", sample.flags, 0, 0xFF) & ~0x07
            if sample.repeat_len > 0:
                flags |= 0x01
            if sample.is_stereo:
                flags |= 0x02
            if sample.is_16bit:
                flags |= 0x04
            header[31] = flags
            struct.pack_into('<I', header, 32, _check_field(f"{where} C4 rate", sample.c2spd or 8363, 0, 0xFFFFFFFF))
            header[36:48] = getattr(sample, '_internal', b'\x00' * 12)[:12].ljust(12, b'\x00')
            header[76:80] = getattr(sample, '_signature', 'SCRS').encode('latin-1', errors='replace')[:4].ljust(4, b'\x00')
        else:
            header[76:80] = getattr(sample, '_signature', 'SCRS').encode('latin-1', errors='replace')[:4].ljust(4, b'\x00')
        header[48:76] = _stored_text(getattr(sample, '_s3m_name_raw', None), sample.name, 28)
        return bytes(header)

    def _encode_sample_data(self, sample: S3MSample, sample_idx: int = 0) -> bytes:
        """Encode an in-memory waveform into S3M PCM bytes (a stereo sample: the left channel, then the right one)."""
        if len(sample.waveform) == 0:
            return b''
        raw = self._encode_channel(sample.waveform, sample.is_16bit, f"Sample {sample_idx}'s waveform")
        if sample.is_stereo and sample.waveform_right is not None:
            raw += self._encode_channel(sample.waveform_right, sample.is_16bit, f"Sample {sample_idx}'s waveform_right")
        return raw

    def _encode_channel(self, data, is_16bit: bool, what: str = "The sample data") -> bytes:
        """Encode one channel of PCM data in the song's ``sample_type`` (1: signed, 2: unsigned)."""
        waveform = _channel_pcm(data, is_16bit, what)
        if is_16bit and sys.byteorder != 'little':
            waveform.byteswap()
        raw = waveform.tobytes()
        return raw if self.sample_type == 1 else _flip_sign(raw, is_16bit)


def _frame_count(data, is_16bit: bool, what: str = "The sample data") -> int:
    """The number of frames in one channel of a sample's data.

    Bytes (``bytes``, ``bytearray``, ``memoryview``) hold PCM of the sample's width, so 16-bit
    data has one frame per 2 bytes; a trailing odd byte is refused with ValueError, as on save.
    Arrays and other sequences have one frame per item.
    """
    if isinstance(data, (bytes, bytearray, memoryview)):
        size = data.nbytes if isinstance(data, memoryview) else len(data)
        if not is_16bit:
            return size
        if size % 2:
            raise ValueError(f"{what} has {size} bytes; 16-bit data takes 2 bytes a frame.")
        return size // 2
    return len(data)


def _channel_pcm(data, is_16bit: bool, what: str) -> array.array:
    """One channel of a sample's data as a new signed ``array('b')`` (8-bit) or ``array('h')`` (16-bit).

    Bytes are signed little-endian PCM of the sample's width; other sequences of numbers are clamped to
    the width's range. An ``array('b')`` in a 16-bit sample, or an ``array('h')`` in an 8-bit one, is
    refused: its values are of the other width (#310).
    """
    typecode, low, high = ('h', -32768, 32767) if is_16bit else ('b', -128, 127)
    if isinstance(data, array.array):
        if data.typecode == typecode:
            return array.array(typecode, data)
        if data.typecode in ('b', 'h'):
            raise ValueError(f"{what} is array({data.typecode!r}), but the sample is "
                             f"{'16' if is_16bit else '8'}-bit (is_16bit={is_16bit}); "
                             f"its data needs array({typecode!r}).")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        if is_16bit and len(raw) % 2:
            raise ValueError(f"{what} has {len(raw)} bytes; 16-bit data takes 2 bytes a frame.")
        pcm = array.array(typecode)
        pcm.frombytes(raw)
        if is_16bit and sys.byteorder != 'little':
            pcm.byteswap()
        return pcm
    return array.array(typecode, (max(low, min(high, int(value))) for value in data))


_S3MSongT = TypeVar('_S3MSongT', bound='S3MSong')   # copy() returns the song's own class


def _pattern_spans(read: Callable[[int, int], bytes], size: int,
                   offsets: list[int]) -> Iterator[tuple[int, int]]:
    """The packed bytes of each pattern stored at ``offsets`` (0: none), as ``(start, end)``: from past its
    2-byte length (which trackers write inconsistently) to where its 64 rows end, or the end of the file
    (``read(at, n)``: the file's bytes, ``size`` long). The loader and the probe both use it (see
    ``_check_pattern_repeats``).

    Given one at a time, so that the check stops at the first pattern past its budget, and scanned once for
    each offset: an offset that repeats gives its span again without reading it.
    """
    seen: dict[int, tuple[int, int]] = {}
    for offset in offsets:
        if not offset or offset + 2 > size:
            continue
        span = seen.get(offset)
        if span is None:
            pos = start = offset + 2
            row = 0
            while row < 64 and pos < size:
                chunk = read(pos, min(size - pos, 0x4000))
                i, n = 0, len(chunk)
                while row < 64 and i < n:
                    what = chunk[i]
                    i += 1
                    if what == 0:
                        row += 1
                    else:      # a cell: note and instrument, volume, command and info, as its flags say
                        i += 2 * bool(what & 0x20) + bool(what & 0x40) + 2 * bool(what & 0x80)
                pos += i
            span = seen[offset] = (start, min(pos, size))
        yield span


class S3MSong(_S3MSampleHeaders, _ScreamTrackerSong[S3MNote]):
    """Scream Tracker 3 song format with a MOD-like sample-oriented API.

    PCM samples (8- or 16-bit, mono or stereo) and Adlib (OPL2 FM) instruments
    load and save (Adlib instruments as stored; see :class:`S3MSample`). A
    stereo sample (header flag 0x02) stores its left channel, then its right
    one, each as long as the header's length; ``waveform`` holds the left
    channel and ``waveform_right`` the right one. Packed samples are detected
    and rejected explicitly.
    """

    _MAX_PATTERNS = 0xFE    # orders name patterns 0-253 (254 and 255 are +++ and ---)
    _STEREO_SAMPLES = True
    _FIRST_EFFECT_COMMAND = 0
    _EFFECT_LETTERS = '@ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    _EFFECT_COMMANDS_TEXT = 'A-Z or @'

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False, right: bool = False):
        """Return a sample's data (8- or 16-bit); ``right=True``: a stereo sample's right channel.

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).

        :raises ValueError: ``right=True`` and the sample is mono.
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized, right)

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

    # Tracker IDs in the high nibble of the "created with" field.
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

    def __init__(self) -> None:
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

        self._n_channels = 0
        self.channel_settings = []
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

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        raw1, raw2 = self.compact_to_raw_channel[ch1], self.compact_to_raw_channel[ch2]
        settings = self.channel_settings
        settings[raw1], settings[raw2] = settings[raw2], settings[raw1]
        if len(self.default_panning) == 32:
            pans = self.default_panning
            pans[raw1], pans[raw2] = pans[raw2], pans[raw1]

    # Counts, pointers and offsets are worked out again on save; the channel maps follow raw_channel_slots.
    _DIFF_SKIP = Song._DIFF_SKIP | {
        'order_count', 'instrument_count', 'pattern_count', 'instrument_parapointers', 'pattern_parapointers',
        'instrument_offsets', 'pattern_offsets', 'n_actual_samples', 'compact_to_raw_channel', 'raw_to_compact_channel',
    }

    def copy(self: _S3MSongT) -> _S3MSongT:
        """Return a deep copy of the song, including S3M-specific header state, of the song's own class."""
        return copy.deepcopy(self)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a standard PCM S3M file.

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes (the header fields that describe them are set once they are
        written: see :meth:`_write_module`)."""
        self._check_saved_orders(0xFD, "S3M orders name patterns 0-253 (254 and 255 are +++ and ---)")   # (#291)
        _check_fields(lambda: "Song", [
            *((name.replace('_', ' '), getattr(self, name), 0, 0xFF) for name in (
                'sig1', 'song_type', 'global_volume', 'initial_speed', 'initial_tempo', 'master_volume',
                'ultra_click_removal')),
            *((name.replace('_', ' '), getattr(self, name), 0, 0xFFFF) for name in (
                'reserved1', 'flags', 'tracker_version', 'sample_type', 'special')),
            *((f"channel {ch} settings", value, 0, 0xFF) for ch, value in enumerate(self.channel_settings[:32], start=1)),
            *((f"channel {ch} default panning", value, 0, 0xFF) for ch, value in enumerate(self.default_panning[:32], start=1)),
            ('instrument count', self.instrument_count, 0, len(self.samples)),
            *((f"channel {ch} raw channel", value, 0, 31) for ch, value in enumerate(self.compact_to_raw_channel, start=1))])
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
            sample_bytes = self._encode_sample_data(sample, sample_idx)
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

        payload[0:28] = _stored_text(getattr(self, '_songname_raw', None), self.songname, 28)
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

        self._header_after_save = {
            'order_count': len(order_list),
            'instrument_count': instrument_count,
            'pattern_count': pattern_count,
            'order_list_raw': list(order_list),
            'instrument_parapointers': instrument_parapointers,
            'pattern_parapointers': pattern_parapointers,
            'instrument_offsets': [ptr << 4 for ptr in instrument_parapointers],
            'pattern_offsets': [ptr << 4 for ptr in pattern_parapointers],
            'default_pan_flag': default_pan_flag,
        }
        return payload

    def _write_module(self, target: FileTarget, data: bytes | bytearray) -> None:
        """Write the file, then set the header fields to those of the file written (unchanged if
        writing fails)."""
        header = self.__dict__.pop('_header_after_save', None)
        super()._write_module(target, data)
        for name, value in (header or {}).items():
            setattr(self, name, value)

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load an S3M file, preserving S3M-specific metadata where possible.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()  # loading replaces all pattern data
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)

        data = self._read_module(fname)

        if len(data) < 96:
            raise NotImplementedError("Invalid S3M file format (header too short).")
        self.load_warnings = []

        self.artist = ""  # S3M files store no artist
        self._songname_raw = bytes(data[:28])     # saved as loaded while it reads as the name
        self.songname = self._decode_text(self._songname_raw)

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
        self._load_pcm_instruments(data, self._module_label(fname, filename))
        self._load_patterns(data, self._module_label(fname, filename))
        for pat in self.patterns[stored_count:]:
            pat._unstored = True  # see _stored_pattern_count
        self._placeholder_scan = None  # collected from the new patterns on the next edit (see _on_mutation)

        if verbose:
            print('done.')

    def _tracker_rules(self) -> tuple[bool, bool]:
        """Return ``(made_with_st3, st3_channel_rules)`` from the header fields.

        The program that saved the file is told apart by its header fingerprint.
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

    _TIMING_RULES = RULES['s3m']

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
            # The letter the command plays as: commands past Z act as `command | 0x40` (lowercase: none).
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
            rules=self._timing_rules(),
            orders=[{0xFE: ORDER_SKIP, 0xFF: ORDER_END}.get(order, order) for order in orders],
            patterns=patterns,
            commands=commands, tick_duration=self.get_tick_duration,
            speed=self.initial_speed,
            tempo=self.initial_tempo,
        )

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
        if self.channel_settings.count(255) < count:
            raise ValueError("No unused S3M channel slots are available.")
        for _ in range(count):
            raw_slot = self.channel_settings.index(255)
            self.channel_settings[raw_slot] = self._default_channel_setting_for_index(self.n_channels)
            for pat in self.patterns:
                pat.data.append([S3MNote() for _ in range(pat.n_rows)])
                pat.n_channels += 1
            self._rebuild_channel_mappings()
        self._on_mutation()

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
            panning = self._check_range("channel panning", panning, 0, 64)
            self.default_panning[raw] = 0x20 | round(panning * 15 / 64)
        self.default_pan_flag = 252

    def set_default_speed(self, speed: int) -> None:
        """Set the speed (ticks per row, 1-255) the song starts with."""
        speed = self._check_range("speed", speed, 1, 255)
        self.initial_speed = speed
        self._on_mutation()

    _INITIAL_TEMPO_MIN = 33  # Scream Tracker 3's range

    def set_default_tempo(self, bpm: int) -> None:
        """Set the tempo in BPM (33-255, Scream Tracker 3's range) the song starts with."""
        bpm = self._check_range("tempo", bpm, 33, 255)
        self.initial_tempo = bpm
        self._on_mutation()

    def set_n_channels(self, n: int) -> None:
        """Convenience wrapper around the channel-count property setter.

        Resizing the channel count rebuilds the compact-to-raw S3M channel mapping
        and resizes every in-memory pattern.

        :param n: New compact channel count in ``1..32``.
        """
        self.n_channels = n

    def _load_patterns(self, data: bytes, fname: str) -> None:
        """Load all packed S3M patterns from the file image into in-memory patterns."""
        for pat_idx, pat_offset in enumerate(self.pattern_offsets):
            if pat_offset and pat_offset + 2 > len(data):
                raise NotImplementedError(
                    f"Invalid S3M pattern pointer for pattern {pat_idx} in {os.path.basename(fname)}."
                )
        _check_pattern_repeats(_pattern_spans(lambda at, n: data[at:at + n], len(data), self.pattern_offsets),
                               len(data))
        self.patterns = []
        for pat_idx, pat_offset in enumerate(self.pattern_offsets):
            if pat_offset == 0:
                self.patterns.append(Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, {}))  # empty
                continue
            # The pattern starts with its packed length, which trackers write
            # inconsistently (with or without the two length bytes, or wrong).
            # Like Scream Tracker, ignore it and read until 64 rows end.
            # Only the stored cells are decoded; the grid is built when first used (see Pattern._from_cells).
            cells: dict[int, dict[int, S3MNote]] = {}
            self._decode_pattern_data(cells, memoryview(data)[pat_offset + 2:])  # no copy
            self.patterns.append(Pattern._from_cells(self.ROWS, self.n_channels, S3MNote, cells))

    def _decode_pattern_data(self, cells: dict[int, dict[int, S3MNote]],
                             packed_data: bytes | memoryview) -> None:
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
                # Command zero (@) can set parameter memory. A stored @00 also
                # differs from an absent effect column in the packed stream.
                letter = chr(ord('@') + command) if command <= 26 else chr(_UNNAMED_EFFECT_BASE + command)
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

    _STORES_END_MARKERS = True

    def _order_count_class(self, n_orders: int) -> int:
        """What the order count tells about the tracker, in files whose header says Scream Tracker 3.20 and nothing
        more: ModPlug Tracker stores a multiple of 16 orders, Schism Tracker another even number."""
        return 16 if n_orders % 16 == 0 else n_orders % 2

    def _keeps_order_count_class(self) -> bool:
        """Whether players tell the loaded file's tracker, and so how it plays, by its order count."""
        return (self.order_count > 0 and self.tracker_version == 0x1320 and self.special == 0
                and self.ultra_click_removal == 0 and self.flags & ~0x50 == 0 and self.default_pan_flag == 252)

    def _build_order_list_for_save(self) -> list[int]:
        """Build the raw order list to serialize, preserving explicit S3M markers when possible."""
        order_list = _rebuild_order_list(self.order_list_raw, self.pattern_seq)
        # (a list as long as the loaded one is saved as it is)
        keeps_count_class = len(order_list) != self.order_count and self._keeps_order_count_class()
        if keeps_count_class:                    # the filling is made anew below
            while order_list[-2:] == [ORDER_END_MARKER] * 2:
                order_list.pop()
        if len(order_list) > 256:
            n_orders, markers = len(self.pattern_seq), len(order_list) - len(self.pattern_seq)
            kept = (f"; with the {markers} +++ / --- marker{'s' if markers > 1 else ''} kept from the file, "
                    f"{len(order_list)} entries") if markers > 0 else ''
            raise ValueError(f"Pattern sequence too long ({n_orders}{kept}). S3M supports up to 256 orders.")
        # A list without an end marker plays to its end and starts over, as one with it: an edited list gets one,
        # one saved as loaded is written as stored (256 orders fill the list: no end marker; #305).
        as_loaded = len(order_list) == self.order_count and order_list == list(self.order_list_raw)
        if ORDER_END_MARKER not in order_list and len(order_list) < 256 and not as_loaded:
            order_list.append(ORDER_END_MARKER)
        if keeps_count_class:                    # an edited list is filled up to a count telling the same tracker
            kind = self._order_count_class(self.order_count)
            while self._order_count_class(len(order_list)) != kind and len(order_list) < 256:
                order_list.append(ORDER_END_MARKER)
        return order_list

    def _instrument_count_for_save(self) -> int:
        """Return the number of instrument slots that must be serialized."""
        highest_non_empty = 0
        for idx, sample in enumerate(self.samples, start=1):
            if self._sample_slot_used(sample):
                highest_non_empty = idx
        return max(self.instrument_count, highest_non_empty)

    def _encode_pattern_block(self, pat: Pattern) -> bytes:
        """Encode a pattern into one packed S3M pattern block."""
        packed_data = bytearray()
        for row in range(pat.n_rows):
            for channel, note in row_cells(pat, row):     # (only the stored cells while the grid is not built)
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

    def _encode_effect(self, effect: str) -> tuple[int, int]:
        """Return the S3M ``(command, info)`` bytes of a cell's effect (A = 1, ..., Z = 26)."""
        text = self._canonical_effect(effect)
        if text == '':
            return 0, 0
        command = _unnamed_effect_command(text[0])
        if command is None:
            command = ord(text[0]) - ord('A') + 1
        return command, int(text[1:], 16)
