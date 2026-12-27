"""Song's sample data, and tempo and volume scaling. A mixin of :class:`~nodmod.Song`."""

import array
import copy
import os

from .types import Sample
from .pcm import _integer_width, as_pcm, pcm_to_floats
from . import scaling as _scaling
from ._song_base import _SongBase


class _SongSamplesMixin(_SongBase):
    """Song's sample data, and tempo and volume scaling; composed into :class:`~nodmod.Song`."""

    # Fields that tune a sample (what keep_tuning=True keeps in replace_sample).
    _SAMPLE_TUNING_FIELDS: tuple[str, ...] = ()

    def _compatible_sample(self, target: Sample, source: object) -> bool:
        """Whether the source and destination use interchangeable sample representations."""
        return type(source) is type(target)

    def _replace_sample_data(self, target: Sample, source, keep_loop: bool, keep_tuning: bool, load_wav) -> None:
        """Put new audio into ``target`` in place, keeping its other settings.

        ``source`` is a WAV path, read with ``load_wav(path) -> sample``, or a
        sample object of the same class. The name, volume, panning and the like
        stay; the loop stays too when ``keep_loop`` (cut to the new length), and
        the tuning when ``keep_tuning``. Since the sample object stays the same,
        whatever refers to it (notes, instruments, keyboard maps) is unchanged.
        """
        if isinstance(source, Sample):
            if not self._compatible_sample(target, source):
                raise TypeError(f"Expected a {type(target).__name__} or a WAV path, got {type(source).__name__}.")
            self._check_replacement_sample(source, keep_tuning)
            new = source
        elif isinstance(source, (str, os.PathLike)):
            new = load_wav(os.fspath(source))
        else:
            raise TypeError(f"Expected a WAV path or a {type(target).__name__}, got {type(source).__name__}.")
        n = new._frame_count()     # frames, not bytes (#314)
        if n == 0:
            raise ValueError("The new sample has no waveform data.")
        self._check_sample_frames(n, getattr(new, 'is_16bit', False))
        for field in ('waveform', 'waveform_right', 'is_16bit', 'is_stereo'):
            if hasattr(new, field):
                setattr(target, field, copy.copy(getattr(new, field)))
        if not keep_tuning:
            for field in self._SAMPLE_TUNING_FIELDS:
                setattr(target, field, getattr(new, field))
        loops = (('repeat_point', 'repeat_len', 'loop_type'),
                 ('sustain_loop_start', 'sustain_loop_len', 'sustain_loop_type'))
        for start_field, len_field, type_field in loops:
            if not hasattr(target, start_field):
                continue
            if keep_loop:
                start, length = getattr(target, start_field), getattr(target, len_field)
                if start >= n:
                    start = length = 0
                length = min(length, n - start)
                if length == 0:
                    start = 0
                    if hasattr(target, type_field):
                        setattr(target, type_field, Sample.LOOP_NONE)
                setattr(target, start_field, start)
                setattr(target, len_field, length)
            else:
                for field in (start_field, len_field, type_field):
                    # Some slots acquire their loop type only when a loop is first set.
                    if hasattr(target, field) or (field == type_field and hasattr(new, field)):
                        setattr(target, field, getattr(new, field, 0))
        self._sample_changed(target)
        self._on_mutation()

    def _sample_changed(self, sample: Sample) -> None:
        """Hook: ``sample``'s data or loop was changed (formats with derived sample fields update them)."""

    def _check_replacement_sample(self, new: Sample, keep_tuning: bool) -> None:
        """Hook: raise ValueError if ``replace_sample`` cannot put sample object ``new`` into this format."""

    def _get_pcm(self, sample: Sample, normalized: bool, right: bool = False):
        """A copy of a sample's data: ``array('b')`` / ``array('h')``, or floats (see :mod:`nodmod.pcm`)."""
        data = sample.waveform
        if right:
            right_data = getattr(sample, 'waveform_right', None)
            if right_data is None or not getattr(sample, 'is_stereo', True):    # (a mono sample's stale right channel: #310)
                raise ValueError("This sample is mono; it has no right channel.")
            data = right_data
        return pcm_to_floats(data) if normalized else array.array(data.typecode, data)

    def _sample_frame_limit(self, is_16bit: bool) -> int | None:
        """The most frames a sample of this format can store, or None when the limit is out of reach."""
        return None

    def _check_sample_frames(self, n_frames: int, is_16bit: bool = False) -> None:
        """Refuse sample data the format cannot store, when it is given rather than when saving."""
        limit = self._sample_frame_limit(is_16bit)
        if limit is not None and n_frames > limit:
            raise ValueError(f"The sample has {n_frames} frames; {self.file_extension.upper()} samples "
                             f"hold at most {limit}.")

    @staticmethod
    def _sample_can_be_16bit(sample: Sample) -> bool:
        """Whether this format's samples can hold 16-bit data (those that can have ``is_16bit``)."""
        return hasattr(sample, 'is_16bit')

    @staticmethod
    def _sample_is_16bit(sample: Sample) -> bool:
        return getattr(sample, 'is_16bit', False)

    def _set_pcm(self, target: Sample, pcm, sample_width: int | None) -> None:
        """Put new sample data into ``target``, keeping its name, volume, tuning and loop (cut to the new length)."""
        fmt = self.file_extension.upper()
        if sample_width is None and _integer_width(pcm) is None:
            sample_width = 2 if self._sample_is_16bit(target) else 1  # the sample's own width
        data = as_pcm(pcm, sample_width)
        if data.typecode == 'h' and not self._sample_can_be_16bit(target):
            raise ValueError(f"{fmt} samples are 8-bit; give 8-bit data (sample_width=1).")
        if not len(data):
            raise ValueError("No sample data (a sample needs at least one value).")
        new = type(target)()
        new.waveform = data
        if hasattr(new, 'is_16bit'):
            new.is_16bit = data.typecode == 'h'
        self._replace_sample_data(target, new, keep_loop=True, keep_tuning=True, load_wav=None)

    def scale_tempo(self, factor: float) -> list[str]:
        """Play the whole song ``factor`` times as fast: multiply the starting tempo and every tempo command.

        Every set-tempo command (``Fxx`` from ``F20`` in MOD/XM, ``Txx`` from
        ``T20`` in S3M/IT) and the starting tempo become ``tempo * factor``,
        rounded to the nearest BPM; S3M/IT tempo slides (``T0x`` / ``T1x``)
        are scaled too (1-15). Speeds (ticks per row) are not changed, so the
        same rows play and each lasts about ``1 / factor`` as long (within
        the rounding: half a BPM).

        MOD files store no starting tempo: when the first row sets none, a
        ``Fxx`` for ``125 * factor`` is written there (see ``set_default_tempo``),
        or on the first row with a free effect column.

        In formats with several effect columns, a tempo command that another
        column keeps from playing is scaled when the result fits the format's
        range and left as it is otherwise (it never plays).

        :return: Notes on what did not scale exactly (empty when everything
            did): the song's duration is compared before and after.
        :raises ValueError: A tempo would leave the format's range (the song
            is not changed), a MOD file plays with VBlank timing (every
            ``Fxx`` sets the speed, so it has no tempo), or the scaled starting
            tempo has nowhere to go (Extreme's Tracker 1.x files, which store
            none: see ``AMSSong``).
        """
        return _scaling.scale_tempo(self, factor)

    def _check_tempo_scalable(self) -> None:
        """Raise if this song's tempo cannot be scaled (MOD: VBlank timing)."""

    def _check_tempo_scaled(self) -> None:
        """Raise (the change is undone) if the scaled song no longer times as before (MOD: now VBlank)."""

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """Return a function that sets the scaled starting tempo, or note why it cannot be set in ``errors``."""
        tempo = getattr(self, 'initial_tempo') or 125   # formats with no ``initial_tempo`` override this
        new = _scaling.scaled(tempo, factor)
        lo, hi = self._INITIAL_TEMPO_MIN, getattr(self, 'MAX_TEMPO', 255)
        if not lo <= new <= hi:
            errors.append(f"the starting tempo {tempo} would become {new} (expected {lo}-{hi})")
            return None
        return lambda: setattr(self, 'initial_tempo', new)

    _INITIAL_TEMPO_MIN = 32

    def _tempo_extension_cells(self, pat, channel: int, row: int) -> list:
        """The cells after a tempo command that extend its value (MPTM's ``#xx``); none in other formats."""
        return []

    def scale_volume(self, factor: float, *, sample=None, instrument=None, channel: int | None = None) -> list[str]:
        """Make one sample, instrument or channel louder or quieter by ``factor`` (0.5: half the volume).

        Give exactly one of ``sample=`` (XM: ``(instrument, sample)``),
        ``instrument=`` (XM, IT) or ``channel=``.

        MOD, XM and S3M: a note plays at its sample's default volume unless a
        set-volume value overrides it (the volume column, ``Cxx`` in MOD/XM).
        For a sample or instrument, its default volume and every set-volume
        value that applies to its notes are multiplied; for a channel, the
        set-volume values in that channel, the default volume of samples only
        that channel plays, and where an instrument number resets the volume
        to another sample's default, the scaled default is written in the
        volume column (MOD: as ``Cxx``, when the effect column is free). Which
        sample a ``Cxx`` or volume applies to is followed through the order
        list, as the channel's instrument carries across rows. Volume slides
        are scaled with the volumes they slide (their speed, 1-15, rounded and
        kept at least 1), so fades keep their shape.

        IT has volume controls of its own, which are scaled instead: the
        sample's global volume (0-64), the instrument's (0-128), or the
        channel's starting volume and its ``Mxx`` commands (0-64).

        Values are rounded to the nearest integer and stop at the maximum, so
        a factor above 1 can only raise volumes below it (``set_sample_pcm``
        can make the sample data itself louder). Tremolo is left as it is.

        :return: Notes on what was not scaled exactly (values that reached the
            maximum, cells that also set the volume of other samples, notes
            with no free column); empty when everything was.
        """
        factor = _scaling.check_factor(factor, "volume", allow_zero=True)
        given = [name for name, value in (('sample', sample), ('instrument', instrument), ('channel', channel))
                 if value is not None]
        if len(given) != 1:
            raise TypeError("Give one of sample=, instrument= or channel=.")
        if channel is not None:
            if not 0 <= channel < self.n_channels:   # (an int: the int-argument wrapper checked its type)
                raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")
            return _scaling.scale_volume(self, factor, None, channel)
        return _scaling.scale_volume(self, factor, self._volume_targets(sample, instrument), None)

    def _volume_targets(self, sample, instrument) -> set:
        """The samples ``scale_volume`` scales (MOD and S3M: by 1-based number)."""
        if instrument is not None:
            raise ValueError(f"{self.file_extension.upper()} files have no instruments; give sample=.")
        self.get_sample(sample)  # checks the number
        return {sample}
