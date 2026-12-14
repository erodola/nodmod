"""The instrument bank of the formats whose notes name instruments (IMF, DBM, MDL and AMS).

:class:`_InstrumentBankMixin` holds what IMF, DBM, MDL and AMS share about their instruments and
channels; :class:`_NestedSamplesMixin` what IMF, MDL and AMS share about the samples each of their
instruments owns, addressed as ``(instrument, sample)``. A format keeps its own method where its
rules differ (IMF: loops against the waveform's length and samples saved at ``c5speed``; DBM: one
sample per instrument). Both are mixed in before the format's other bases.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from . import _samplefile, _wav
from ._song_util import _one_based_text
from .types import FileTarget, Sample

if TYPE_CHECKING:
    from .song import Song
    _Host = Song   # type checkers see the mixin as the song it is mixed into
else:
    _Host = object

__all__: list[str] = []


class _InstrumentBankMixin(_Host):
    """Instruments and channels of IMF, DBM, MDL and AMS.

    A format sets ``_NOTE_CLASS`` and ``_INSTRUMENT_CLASS``, and keeps its narrow
    return annotation with a one-line ``get_instrument`` override.
    """

    _NOTE_CLASS: Callable[..., Any]         # an empty cell (the note class)
    _INSTRUMENT_CLASS: Callable[[], Any]    # an empty instrument

    if TYPE_CHECKING:
        instruments: list[Any]   # for type checkers only: set up by the format

        def copy_instrument_from(self, src: Any, instrument_idx: int) -> int: ...
        def _memory_used_instruments(self, scope: str, resolved: bool) -> list[int]: ...   # InstrumentMemoryMixin

    def _check_channel(self, channel: int) -> None:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")

    def add_channel(self, count: int = 1) -> None:
        """Append ``count`` empty channels."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        self.set_n_channels(self.n_channels + count)

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[self._NOTE_CLASS() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [self._NOTE_CLASS() for _ in range(pat.n_rows)]
        self._on_mutation()

    def get_instrument(self, instrument_idx: int) -> Any:
        """Return the instrument at a 1-based index."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if not 1 <= instrument_idx <= len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} ({_one_based_text(len(self.instruments), 'the song has no instruments')}).")
        return self.instruments[instrument_idx - 1]

    def remove_instrument(self, instrument_idx: int) -> None:
        """Empty an instrument (name and samples) without renumbering the others."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = self._INSTRUMENT_CLASS()
        self._on_mutation()

    def remove_unused_instruments(self) -> dict[int, int]:
        """Remove the instruments no note names and renumber the rest; return ``{old: new}``.

        Notes are renumbered to match. An instrument counts as used when a note in
        any stored pattern names it.
        """
        used = self._note_numbers_used(len(self.instruments))
        self.instruments, mapping = self._compact_note_slots(self.instruments, used)
        self._renumber_notes(mapping)
        self._on_mutation()
        return mapping

    def duplicate_instrument(self, instrument_idx: int) -> int:
        """Append a copy of an instrument, samples included, and return the copy's number."""
        return self.copy_instrument_from(self, instrument_idx)

    def get_used_instruments(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]:
        """Return the instruments the song's notes use (see ``XMSong.get_used_instruments``)."""
        self._validate_used_resource_args(scope, order)
        return self._finalize_used_values(self._memory_used_instruments(scope, resolved), order)

    def _sample_changed(self, sample) -> None:
        if sample.loop_type == Sample.LOOP_NONE:
            sample.repeat_point = sample.repeat_len = 0


class _NestedSamplesMixin(_Host):
    """Samples owned by instruments, addressed as ``(instrument, sample)`` (IMF, MDL and AMS)."""

    if TYPE_CHECKING:
        instruments: list[Any]   # for type checkers only: set up by the format

        def get_sample(self, instrument_idx: int, sample_idx: int) -> Any: ...

    def _local_sample(self, inst: Any, sample_idx: int) -> int:
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise TypeError(f"Invalid sample index {sample_idx!r} (expected an int).")
        if not 1 <= sample_idx <= len(inst.samples):
            raise IndexError(f"Invalid sample index {sample_idx} ({_one_based_text(len(inst.samples), 'the instrument has no samples')}).")
        return sample_idx - 1

    def _all_samples(self) -> list:
        return [smp for inst in self.instruments for smp in inst.samples]

    def save_sample(self, instrument_idx: int, sample_idx: int, fname: FileTarget, sample_rate: int | None = None,
                    force_sample_rate: int | None = None, *, file_format: str | None = None) -> None:
        """Save a sample as a WAV file (at its rate unless ``sample_rate`` is given).

        ``file_format`` (keyword): ``'wav'`` or ``'8svx'`` (8-bit mono samples); ``None`` picks it from
        ``fname``'s extension (``.8svx``, ``.iff`` and ``.svx`` give 8SVX; any other, a type the sample cannot take, or a file object
        without a name, WAV).
        """
        kind = _samplefile.resolve(fname, file_format, ('wav', '8svx'), 'save_sample')
        smp = self.get_sample(instrument_idx, sample_idx)
        if not len(smp.waveform):
            raise ValueError(f"Instrument {instrument_idx} sample {sample_idx} has no waveform data")
        audio = _wav.WavAudio(list(smp.waveform), 2 if smp.is_16bit else 1, 1, sample_rate or smp.rate or 8363)
        if force_sample_rate is not None:
            audio = _wav.resample(audio, force_sample_rate)
        _samplefile.write(fname, audio, smp, kind, volume_max=self._SAMPLE_FILE_VOLUME_MAX)

    def get_sample_pcm(self, instrument_idx: int, sample_idx: int, *, normalized: bool = False):
        """Return a copy of a sample's data (``array('b')`` / ``array('h')``, or floats with ``normalized``)."""
        return self._get_pcm(self.get_sample(instrument_idx, sample_idx), normalized)

    def set_sample_pcm(self, instrument_idx: int, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data, keeping its settings (the loop is cut to the new length)."""
        self._set_pcm(self.get_sample(instrument_idx, sample_idx), pcm, sample_width)

    def get_sample_loop_type(self, instrument_idx: int, sample_idx: int) -> str:
        """``'none'``, ``'forward'`` or ``'pingpong'``: how a sample's loop plays."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.loop_type == Sample.LOOP_NONE or smp.repeat_len <= 0:
            return 'none'
        return 'pingpong' if smp.loop_type == Sample.LOOP_PINGPONG else 'forward'

    def validate_sample_loop(self, instrument_idx: int, sample_idx: int) -> None:
        """Raise ValueError if a sample's loop is enabled but empty or reaches past the end of the sample."""
        smp = self.get_sample(instrument_idx, sample_idx)
        if smp.loop_type == Sample.LOOP_NONE:
            return
        if smp.repeat_len <= 0:
            raise ValueError("Loop length must be >0 when the loop is enabled.")
        if smp.repeat_point < 0 or smp.repeat_point + smp.repeat_len > smp._frame_count():
            raise ValueError(f"Loop end {smp.repeat_point + smp.repeat_len} exceeds sample length "
                             f"{smp._frame_count()}.")

    def validate_samples(self) -> None:
        """Raise ValueError naming the first sample whose loop :meth:`validate_sample_loop` refuses."""
        for inst_idx, inst in enumerate(self.instruments, start=1):
            for sample_idx in range(1, len(inst.samples) + 1):
                try:
                    self.validate_sample_loop(inst_idx, sample_idx)
                except ValueError as exc:
                    raise ValueError(f"Instrument {inst_idx} sample {sample_idx}: {exc}") from exc

    def sanitize_samples(self, *, mode: str = "coerce") -> None:
        """Make every sample's loop one :meth:`validate_sample_loop` accepts, keeping how it plays.

        Negative values become 0 and a loop running past the end is shortened to
        end there; an empty loop, or one starting past the end, is turned off.
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")
        changed = False
        for smp in self._all_samples():
            if smp.loop_type == Sample.LOOP_NONE:
                continue
            frames = smp._frame_count()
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
