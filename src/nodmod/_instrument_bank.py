"""The instrument bank of the formats whose notes name instruments (IMF, DBM, MDL, AMS, XM and IT).

:class:`_InstrumentListMixin` holds what those formats share about their instrument list (IT uses
only this part); :class:`_InstrumentBankMixin` adds what IMF, DBM, MDL, AMS and XM share about
their channels, patterns and samples; :class:`_NestedSamplesMixin` what IMF, MDL and AMS share
about the samples each of their instruments owns, addressed as ``(instrument, sample)``. A format
keeps its own method where its rules differ (IMF: loops against the waveform's length and samples
saved at ``c5speed``; DBM: one sample per instrument; XM and IT: their own index checks), and
states its rules through the hooks below where only a check or a message differs. The mixins are
mixed in before the format's other bases.
"""
from __future__ import annotations

import contextlib
import copy
import numbers
from typing import TYPE_CHECKING, Any, Callable, Iterator

from . import _samplefile, _wav
from ._song_util import _one_based_text
from .types import FileTarget, Pattern, Sample
from .views import SampleView

if TYPE_CHECKING:
    from .song import Song
    _Host = Song   # type checkers see the mixin as the song it is mixed into
else:
    _Host = object

__all__: list[str] = []


class _InstrumentListMixin(_Host):
    """The instrument list of the formats whose notes name instruments (IMF, DBM, MDL, AMS, XM and IT).

    A format sets ``_INSTRUMENT_CLASS``, and keeps its narrow return annotation
    with a one-line ``get_instrument`` override.
    """

    _INSTRUMENT_CLASS: Callable[[], Any]    # an empty instrument

    if TYPE_CHECKING:
        instruments: list[Any]   # for type checkers only: set up by the format

        def copy_instrument_from(self, src: Any, instrument_idx: int) -> int: ...
        def _memory_used_instruments(self, scope: str, resolved: bool) -> list[int]: ...   # InstrumentMemoryMixin

    def _edit_state(self) -> Any:
        """What a copy between songs can change: the instrument list, and each instrument's samples and
        note map (formats with more add it, see :meth:`_restore_edit_state`)."""
        return list(self.instruments), [(inst, list(getattr(inst, 'samples', ())),
                                         copy.copy(getattr(inst, 'sample_map', None)))
                                        for inst in self.instruments]

    def _restore_edit_state(self, state: Any) -> None:
        instruments, contents = state
        self.instruments[:] = instruments
        for inst, samples, sample_map in contents:
            if hasattr(inst, 'samples'):
                inst.samples[:] = samples
            if hasattr(inst, 'sample_map'):
                inst.sample_map = sample_map

    @contextlib.contextmanager
    def _all_or_nothing(self) -> Iterator[None]:
        """Leave the song as it was if the edit inside raises (copies of several instruments or samples)."""
        state = self._edit_state()
        try:
            yield
        except BaseException:
            self._restore_edit_state(state)
            self._on_mutation()
            raise

    def get_instrument(self, instrument_idx: int) -> Any:
        """Return the instrument at a 1-based index."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, (int, numbers.Integral)):
            raise TypeError(f"Invalid instrument index {instrument_idx!r} (expected an int).")
        if not 1 <= instrument_idx <= len(self.instruments):
            raise IndexError(f"Invalid instrument index {instrument_idx} ({_one_based_text(len(self.instruments), 'the song has no instruments')}).")
        return self.instruments[instrument_idx - 1]

    def remove_instrument(self, instrument_idx: int) -> None:
        """Empty an instrument slot without renumbering the others (notes still name the same slots)."""
        self.get_instrument(instrument_idx)
        self.instruments[instrument_idx - 1] = self._INSTRUMENT_CLASS()
        self._on_mutation()

    def remove_unused_instruments(self) -> dict[int, int]:
        """Remove the instruments no note names and renumber the rest; return ``{old: new}``.

        Notes are renumbered to match. An instrument counts as used when a note in
        any stored pattern names it (call ``remove_unused_patterns()`` first to
        count only the patterns the song plays).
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
        """Return instrument indices used under sequence or reachable scope.

        With ``resolved=True`` (default), note cells without an instrument count
        the instrument recalled from channel memory (see
        ``nodmod.instrument_memory``). ``resolved=False`` only counts instrument
        numbers stored in cells.
        """
        self._validate_used_resource_args(scope, order)
        return self._finalize_used_values(self._memory_used_instruments(scope, resolved), order)


class _InstrumentBankMixin(_InstrumentListMixin):
    """Instruments, channels and patterns of IMF, DBM, MDL, AMS and XM.

    A format sets ``_NOTE_CLASS`` and ``_INSTRUMENT_CLASS``. Its rules enter through hooks:
    ``_check_rows`` (the row counts ``resize_pattern`` takes), ``_channel_settings_lists`` and
    ``_CHANNEL_DEFAULTS`` (the per-channel settings, one slot per possible channel, and the value
    of a free slot), ``_CHANNEL_COUNT_TEXT`` (the range in channel count errors),
    ``_check_new_last_channel`` (a channel that cannot be last) and ``_sample_view_finetune``
    (the finetune :meth:`iter_samples` reports). The samples are those of
    ``instrument.samples``, addressed as ``(instrument, sample)``: DBM, with one sample per
    instrument, keeps its own ``iter_samples`` and ``_volume_targets``.
    """

    _NOTE_CLASS: Callable[..., Any]         # an empty cell (the note class)
    _CHANNEL_DEFAULTS: tuple[Any, ...] = ()   # the value of a free slot of each _channel_settings_lists() list
    _CHANNEL_COUNT_TEXT = 'expected 1-{max}'  # the range named by channel count errors

    if TYPE_CHECKING:
        MAX_CHANNELS: int        # for type checkers only: set up by the format
        _n_channels: int

        def _check_rows(self, n_rows: int) -> None: ...

    def _check_channel(self, channel: int) -> None:
        if isinstance(channel, bool) or not isinstance(channel, numbers.Integral) or not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")

    def _channel_settings_lists(self) -> tuple[list[Any], ...]:
        """The per-channel settings that move with their channel, one slot per possible channel."""
        return ()

    def _reset_channel(self, ch: int) -> None:
        """Give a channel's settings the values of a free slot (``_CHANNEL_DEFAULTS``)."""
        for settings, default in zip(self._channel_settings_lists(), self._CHANNEL_DEFAULTS):
            settings[ch] = default

    def _check_new_last_channel(self, channel: int) -> None:
        """Refuse an edit that would leave ``channel`` last, if the format cannot store it there."""

    def _drop_channel_settings(self, channel: int) -> None:
        """Remove a channel's settings: later channels' move one place left, and the freed last slot is reset."""
        lists = self._channel_settings_lists()
        for settings in lists:
            settings.append(settings.pop(channel))
        if lists:
            self._reset_channel(len(lists[0]) - 1)

    def _cut_channel_settings(self, old: int, n: int) -> None:
        """Reset the settings of the slots from ``min(old, n)`` on, after a change of channel count from ``old`` to ``n``."""
        lists = self._channel_settings_lists()
        for ch in range(min(old, n), len(lists[0]) if lists else 0):
            self._reset_channel(ch)

    def set_n_channels(self, n: int) -> None:
        """Set the number of channels, adding empty channels or dropping the last ones (see ``MAX_CHANNELS``).

        In-memory mutes of the dropped channels go with them.
        """
        if isinstance(n, bool) or not isinstance(n, (int, numbers.Integral)) or not 1 <= n <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {n!r} ({self._CHANNEL_COUNT_TEXT.format(max=self.MAX_CHANNELS)}).")
        old = self._n_channels
        if n < old:
            self._check_new_last_channel(n - 1)
        for pat in self.patterns:
            if pat.n_channels < n:
                pat.data.extend([self._NOTE_CLASS() for _ in range(pat.n_rows)] for _ in range(n - pat.n_channels))
            else:
                del pat.data[n:]
            pat.n_channels = n
        self._cut_channel_settings(old, n)
        self._n_channels = n
        if self._muted_channels:
            self._muted_channels = frozenset(c for c in self._muted_channels if c < n)
        self._on_mutation()

    def add_channel(self, count: int = 1) -> None:
        """Append ``count`` empty channels."""
        if isinstance(count, bool) or not isinstance(count, (int, numbers.Integral)):
            raise TypeError(f"Invalid channel count {count!r} (expected an int).")
        if count <= 0:
            raise ValueError(f"Invalid channel count {count} (expected >=1).")
        self.set_n_channels(self.n_channels + count)

    def remove_channel(self, channel: int) -> None:
        """Delete a channel from every pattern; later channels (and their settings) move one place left."""
        self._check_channel(channel)
        if self.n_channels <= 1:
            raise ValueError("Cannot remove the last channel.")
        if channel == self.n_channels - 1:
            self._check_new_last_channel(channel - 1)
        for pat in self.patterns:
            pat.data.pop(channel)
            pat.n_channels -= 1
        self._drop_channel_settings(channel)
        self._n_channels -= 1
        self._channel_removed(channel)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        for settings in self._channel_settings_lists():
            settings[ch1], settings[ch2] = settings[ch2], settings[ch1]

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at a sequence position."""
        pat = self._get_sequence_pattern(sequence_idx)
        pat.data = [[self._NOTE_CLASS() for _ in range(pat.n_rows)] for _ in range(pat.n_channels)]
        self._on_mutation()

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        """Change the row count of the pattern at a sequence position; rows are cut or added at the end.

        A resize to the rows the pattern has changes nothing: a loaded pattern
        stays as stored. A placeholder resized to another row count is a pattern
        of the song's own from then on, saved and played with its rows.
        """
        self._check_rows(n_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        if n_rows == pat.n_rows:
            return
        for column in pat.data:
            if n_rows < len(column):
                del column[n_rows:]
            else:
                column.extend(self._NOTE_CLASS() for _ in range(n_rows - len(column)))
        pat.n_rows = n_rows
        own: Callable[[Pattern], None] | None = getattr(self, '_own_pattern', None)
        if own is not None:
            own(pat)
        self._on_mutation()

    def clear_channel(self, channel: int) -> None:
        """Clear every cell of a channel in every pattern."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [self._NOTE_CLASS() for _ in range(pat.n_rows)]
        self._on_mutation()

    @staticmethod
    def _sample_view_finetune(sample: Any) -> int:
        """The finetune :meth:`iter_samples` reports for a sample (0 where the format stores none)."""
        return 0

    def iter_samples(self, *, include_empty: bool = True) -> Iterator[SampleView]:
        """Yield a snapshot of every sample, numbered across instruments (``instrument_idx`` and
        ``instrument_sample_idx`` are the pair ``get_sample`` takes)."""
        flat = 1
        for inst_idx, inst in enumerate(self.instruments, start=1):
            for local, smp in enumerate(inst.samples, start=1):
                length = smp._frame_count()   # without decoding data still pending
                if include_empty or length:
                    yield SampleView(sample_idx=flat, name=smp.name, length=length,
                                     finetune=self._sample_view_finetune(smp), volume=smp.volume,
                                     loop_start=smp.repeat_point, loop_length=smp.repeat_len,
                                     instrument_idx=inst_idx, instrument_sample_idx=local)
                flat += 1

    def _volume_targets(self, sample, instrument) -> set:
        if instrument is not None:
            inst = self.get_instrument(instrument)
            return {(instrument, s + 1) for s in range(len(inst.samples))}
        if not (isinstance(sample, tuple) and len(sample) == 2):
            raise TypeError(f"{self._format_label()} samples are (instrument, sample) pairs: "
                            "give sample=(instrument, sample).")
        self.get_sample(*sample)  # checks the numbers
        return {tuple(sample)}

    def _sample_changed(self, sample) -> None:
        if sample.loop_type == Sample.LOOP_NONE:
            sample.repeat_point = sample.repeat_len = 0


class _NestedSamplesMixin(_Host):
    """Samples owned by instruments, addressed as ``(instrument, sample)`` (IMF, MDL and AMS)."""

    if TYPE_CHECKING:
        instruments: list[Any]   # for type checkers only: set up by the format

        def get_sample(self, instrument_idx: int, sample_idx: int) -> Any: ...

    def _local_sample(self, inst: Any, sample_idx: int) -> int:
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, (int, numbers.Integral)):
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
        if smp.loop_type == Sample.LOOP_NONE or smp.repeat_len <= 0 or not _samplefile.loop_starts_inside(smp):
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
