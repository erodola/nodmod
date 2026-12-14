"""The sample bank and fixed-grid pattern helpers of the formats with numbered sample slots.

MOD (and MTM, DIGI, OKT, SFX, STP) and S3M (and STM, STX, 669, PTM, FAR, ULT) keep a fixed number of
sample slots that notes name by number, and patterns whose channels all have
the same rows. :class:`_SampleBankMixin` holds what they share; a format sets
``_SAMPLE_CLASS`` and ``_NOTE_CLASS``, gives its slot count as ``_bank_size``
and overrides the hooks below where it differs (S3M: Adlib instruments are
not free slots and take no PCM data).
"""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Callable, cast

if TYPE_CHECKING:
    from .song import Song
    from .types import Sample
    _Host = Song   # type checkers see the mixin as the song it is mixed into
else:
    _Host = object

__all__: list[str] = []


class _SampleBankMixin(_Host):
    """Fixed-slot sample bank and pattern/channel helpers, mixed in before ``Song``."""

    _SAMPLE_CLASS: Callable[[], Any]   # an empty slot (a class, or a function making one)
    _NOTE_CLASS: Callable[..., Any]    # an empty cell (the note class)

    if TYPE_CHECKING:
        samples: list[Any]   # for type checkers only: the slots (_SAMPLE_CLASS instances), set up by the format

    @property
    def _bank_size(self) -> int:
        """The number of sample slots (``SAMPLES`` in MOD, ``MAX_SAMPLES`` in S3M)."""
        raise NotImplementedError

    def _check_sample_idx(self, sample_idx: int, what: str = '') -> None:
        if not isinstance(sample_idx, int) or isinstance(sample_idx, bool):
            raise TypeError(f"Invalid {what}sample index {sample_idx!r} (expected an int).")
        if sample_idx <= 0 or sample_idx > self._bank_size:
            raise IndexError(f"Invalid {what}sample index {sample_idx} (expected 1-{self._bank_size}).")

    # -- hooks ------------------------------------------------------------

    def _slot_is_free(self, sample) -> bool:
        """An empty slot, which copies and loads may fill."""
        return len(sample.waveform) == 0

    def _check_pcm_slot(self, target, sample_idx: int) -> None:
        """Raise if this slot cannot hold PCM data."""

    def _pcm_set(self, target) -> None:
        """Called after ``set_sample_pcm`` stored new data in ``target``."""

    def _sample_replaced(self, target) -> None:
        """Called after ``replace_sample`` stored new audio in ``target``."""

    def _sample_from_wav(self, fname):
        """A new sample holding a WAV's audio, as ``load_sample`` stores it."""
        raise NotImplementedError

    # -- slots ------------------------------------------------------------

    def get_sample(self, sample_idx: int) -> Sample:
        """Return the sample in a slot (1-based; empty slots included).

        :param sample_idx: The 1-based sample index (1 to the format's slot count, e.g. 31 in MOD, 99 in S3M).
        :return: The sample object (an :class:`S3MSample` in S3M, STM, STX, 669, PTM, FAR and ULT; an :class:`STPSample` in STP).
        """
        self._check_sample_idx(sample_idx)
        return self.samples[sample_idx - 1]

    def list_samples(self) -> list[Sample]:
        """Return the sample bank: every slot, in order, empty ones included.

        :return: The ordered list of sample slots.
        """
        return self.samples

    def set_sample(self, sample_idx: int, sample: Sample) -> None:
        """Put ``sample`` in a slot (1-based), replacing what was there.

        :param sample_idx: The 1-based sample index to replace.
        :param sample: The sample object to store.
        """
        self._check_sample_idx(sample_idx)
        self.samples[sample_idx - 1] = sample
        self._update_n_actual_samples()

    def remove_sample(self, sample_idx: int) -> None:
        """Empty a sample slot. Other slots keep their numbers; notes naming this one stay, and play nothing.

        :param sample_idx: The 1-based sample index to remove.
        """
        self._check_sample_idx(sample_idx)
        self.samples[sample_idx - 1] = self._SAMPLE_CLASS()
        self._update_n_actual_samples()
        self._on_mutation()

    def keep_sample(self, sample_idx: int) -> None:
        """Empty every sample slot but ``sample_idx`` (which keeps its number).

        Notes naming the emptied slots stay, and play nothing.

        :param sample_idx: The 1-based sample index to keep.
        """
        self._check_sample_idx(sample_idx)
        for idx in range(1, len(self.samples) + 1):
            if idx != sample_idx:
                self.samples[idx - 1] = self._SAMPLE_CLASS()
        self._update_n_actual_samples()
        self._on_mutation()

    def remove_unused_samples(self) -> dict[int, int]:
        """Empty the samples no note names and move the rest to the front; return ``{old: new}``.

        Notes are renumbered to match. A sample counts as used when a note in any
        stored pattern names it (call ``remove_unused_patterns()`` first to count
        only the patterns the song plays).
        """
        used = self._note_numbers_used(self._bank_size)
        self.samples, mapping = self._compact_note_slots(self.samples, used, self._SAMPLE_CLASS)
        self._renumber_notes(mapping)
        self._update_n_actual_samples()
        self._on_mutation()
        return mapping

    def _update_n_actual_samples(self) -> None:
        """Refresh the cached count of slots holding sample data."""
        self.n_actual_samples = sum(1 for sample in self.samples if sample.length > 0)   # (data not decoded yet too)

    # -- copying between songs --------------------------------------------

    def copy_sample_from(self, src: Song, src_sample_idx: int, dst_sample_idx: int | None = None) -> int:
        """Copy a sample from another song of the same format.

        :param src: The source song.
        :param src_sample_idx: 1-based source sample index.
        :param dst_sample_idx: 1-based destination index, or None for the first free slot.
        :return: The 1-based destination sample index.
        """
        self._check_same_format(src, 'copy_sample_from')
        src = cast(_SampleBankMixin, src)   # the same format as this song
        src._check_sample_idx(src_sample_idx, 'source ')
        if dst_sample_idx is not None:
            self._check_sample_idx(dst_sample_idx, 'destination ')
        else:
            dst_sample_idx = next((idx for idx, sample in enumerate(self.samples, start=1)
                                   if self._slot_is_free(sample)), None)
            if dst_sample_idx is None:
                raise ValueError("Couldn't find an empty slot for the new sample.")
        self.samples[dst_sample_idx - 1] = copy.deepcopy(src.get_sample(src_sample_idx))
        self._update_n_actual_samples()
        self._on_mutation()
        return dst_sample_idx

    def copy_samples_from(self, src: Song, src_sample_indices: list[int]) -> list[int]:
        """Copy several samples from another song of the same format into the first free slots.

        Nothing is copied unless every source sample holds something and there
        are enough free slots.

        :return: The destination 1-based sample indices, in copy order.
        """
        self._check_same_format(src, 'copy_samples_from')
        src = cast(_SampleBankMixin, src)   # the same format as this song
        for idx in src_sample_indices:
            src._check_sample_idx(idx, 'source ')
            if src._slot_is_free(src.get_sample(idx)):
                raise ValueError(f"Source sample {idx} is empty: nothing to copy.")
        free = [idx for idx, smp in enumerate(self.samples, start=1) if self._slot_is_free(smp)]
        if len(free) < len(src_sample_indices):
            raise ValueError(f"{len(src_sample_indices)} samples to copy, but only {len(free)} free slots.")
        targets = free[:len(src_sample_indices)]
        for idx, target in zip(src_sample_indices, targets):
            self.copy_sample_from(src, idx, target)
        return targets

    # -- sample data ------------------------------------------------------

    def get_sample_pcm(self, sample_idx: int, *, normalized: bool = False):
        """Return a sample's data.

        ``normalized=False`` gives a copy of the data, ``array('b')`` (8-bit) or
        ``array('h')`` (16-bit); ``normalized=True`` gives floats in ``[-1.0, 1.0)``
        (divided by 128 or 32768; see :mod:`nodmod.pcm`).
        """
        return self._get_pcm(self.get_sample(sample_idx), normalized)

    def set_sample_pcm(self, sample_idx: int, pcm, *, sample_width: int | None = None) -> None:
        """Replace a sample's data.

        ``pcm`` is ``array('b')`` / ``array('h')``, raw signed little-endian bytes,
        or floats in ``[-1.0, 1.0]`` (multiplied by 128 or 32768, rounded, clipped;
        see :mod:`nodmod.pcm`). ``sample_width`` (1 or 2) is the width of raw bytes
        and of the stored result for floats; it defaults to the sample's own (MOD,
        DIGI, OKT, SFX, STP, STM, STX and 669 store 8-bit samples only). Name, volume, tuning and everything
        that uses the sample stay; the loop stays too, cut to the new length. In
        S3M an empty slot becomes a sample (at 8363 Hz), and a stereo sample becomes mono.
        """
        target = self.get_sample(sample_idx)
        self._check_pcm_slot(target, sample_idx)
        self._set_pcm(target, pcm, sample_width)
        self._pcm_set(target)
        self._update_n_actual_samples()

    def replace_sample(self, sample_idx: int, source, *, keep_loop: bool = True, keep_tuning: bool = False) -> None:
        """Replace a sample's audio, keeping its slot, name, volume and everything that uses it.

        :param source: A WAV file path, or a sample object of this format (e.g. from another song).
        :param keep_loop: Keep the loop points (cut to the new length); ``False`` takes the
            new sample's (none, for a WAV).
        :param keep_tuning: Keep the tuning (MOD: ``finetune``, a WAV being resampled to the
            ``C-5`` rate; S3M: ``c2spd``); ``False`` (default) tunes it to the WAV's rate, so
            the new audio plays at its own pitch.
        """
        target = self.get_sample(sample_idx)
        self._check_pcm_slot(target, sample_idx)
        self._replace_sample_data(target, source, keep_loop, keep_tuning, self._sample_from_wav)
        self._sample_replaced(target)
        self._update_n_actual_samples()

    # -- patterns and channels --------------------------------------------

    def clear_pattern(self, sequence_idx: int) -> None:
        """Clear every cell of the pattern at this order-list position (it stays in the order list).

        :param sequence_idx: The 0-based sequence index to clear.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        for column in pat.data:
            for row in range(pat.n_rows):
                column[row] = self._NOTE_CLASS()
        self._on_mutation()

    def _check_channel(self, channel: int) -> None:
        if channel < 0 or channel >= self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")

    def clear_channel(self, channel: int) -> None:
        """Clear a channel in every pattern, global effects included (to keep them, see :meth:`clear_channel_notes`).

        :param channel: 0-based channel index.
        """
        self._check_channel(channel)
        for pat in self.patterns:
            for row in range(pat.n_rows):
                pat.data[channel][row] = self._NOTE_CLASS()
        self._on_mutation()

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes, instruments and channel effects in every pattern.

        Global effects (speed, tempo, jumps, breaks, pattern loops and delays,
        global volume; see ``GLOBAL_EFFECTS``) stay, so the song's timing is
        unchanged. This edits the patterns; it is not a reversible mute (S3M:
        :meth:`set_channel_enabled` silences a channel without editing them).

        :param channel: 0-based channel index.
        """
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [self._NOTE_CLASS(effect=self._preserved_effect(note.effect))
                                 for note in pat.data[channel]]
        self._on_mutation()

    def _resize_pattern_channels(self, pat, n_channels: int) -> None:
        """Give a pattern ``n_channels`` channels: empty ones added, or the last ones dropped."""
        if pat.n_channels < n_channels:
            for _ in range(n_channels - pat.n_channels):
                pat.data.append([self._NOTE_CLASS() for _ in range(pat.n_rows)])
        elif pat.n_channels > n_channels:
            pat.data = pat.data[:n_channels]
        pat.n_channels = n_channels
