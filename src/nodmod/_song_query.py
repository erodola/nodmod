"""Song's queries: metadata, views, diffs, iteration over cells, rows, effects and samples, used resources and
effect parsing. A mixin of :class:`~nodmod.Song`."""

from typing import TYPE_CHECKING, Any, Iterator, cast

from .effects import EffectInfo, decode_effect
from . import effects as _effects
from . import _diff
from .views import CellView, EffectView, MusicalDifference, RowView, SampleView, SongDifference, SongView
from ._song_util import _check_cell_index, _index, _is_index, _rebuild_order_list
from ._song_base import _SongBase

if TYPE_CHECKING:
    from .song import Song


class _SongQueryMixin(_SongBase):
    """Song's queries: metadata, views, diffs, cell, row, effect and sample iteration, used resources and effect parsing; composed into :class:`~nodmod.Song`."""

    '''
    -------------------------------------
    SONG
    -------------------------------------
    '''

    def get_effect_descriptions(self) -> dict[str, str]:
        """Describe each named effect in this format, using its setter's units and signs."""
        return _effects._descriptions(self._effect_format)

    def set_artist(self, artist_name: str):
        """Set the song artist metadata string."""
        self.artist = artist_name

    def set_songname(self, song_name: str):
        """Set the song title metadata string."""
        self.songname = song_name

    def view(self) -> SongView:
        """Return an immutable song-level snapshot."""
        n_channels = getattr(self, 'n_channels', self.patterns[0].n_channels if self.patterns else 0)
        used_instruments = self.get_used_instruments() if hasattr(self, 'get_used_instruments') else []
        return SongView(
            format=self.file_extension,
            songname=self.songname,
            artist=self.artist,
            sequence=tuple(self.pattern_seq),
            n_patterns=len(self.patterns),
            n_channels=n_channels,
            default_speed=self.default_speed,
            default_tempo=self.default_tempo,
            restart_position=self._view_restart_position(),
            tracker=self._tracker_text(),
            n_samples=sum(1 for smp in self._all_samples()
                          if smp._frame_count() > 0 or getattr(smp, 'opl_patch', None) is not None),
            n_instruments=len(getattr(self, 'instruments', [])),
            n_used_samples=len(self.get_used_samples()),
            n_used_instruments=len(used_instruments),
        )

    def _all_samples(self) -> list:
        """Every stored sample (XM: those of every instrument)."""
        return list(getattr(self, 'samples'))   # formats with no ``samples`` list override this

    def _sample_label(self, smp: Any) -> str:
        """``Sample <n>`` for a stored sample (found by identity), as a save error names it."""
        return next((f"Sample {i}" for i, s in enumerate(self._all_samples(), start=1) if s is smp), "Sample")

    # Song attributes diff() compares: the public ones, minus those below
    # (compared on their own, or derived from others), plus private ones under a public name.
    _DIFF_SKIP: frozenset[str] = frozenset({'patterns', 'samples', 'instruments', 'load_warnings'})
    _DIFF_PRIVATE: dict[str, str] = {'_n_channels': 'n_channels', '_muted_channels': 'muted_channels'}
    # Sample / instrument attributes that describe the file's layout, not the music.
    _DIFF_SKIP_ITEM: frozenset[str] = frozenset({'sample_offset', 'dsk', 'was_compressed'})

    def diff(self, other: 'Song', *, waveforms: bool = True,
             max_differences: int | None = None) -> list[SongDifference]:
        """List what differs between this song and ``other``, which must be of the same format.

        Compares the song fields (title, speeds, order list, channel settings
        and so on), every pattern cell, and every instrument and sample field.
        File-layout details (pointers, counts, padding, end-of-song markers at
        the end of the order list) and ``load_warnings`` are not compared. An empty list means the songs hold the same music::

            before = song.copy()
            song.transpose(12, channels=[0])
            for difference in before.diff(song):
                print(difference)   # cell (pattern 0, channel 0, row 4) period: 'C-4' != 'C-5'

        :param waveforms: Also compare sample data (the slowest part on large songs).
        :param max_differences: Stop after this many differences (``1``: just "do they differ?").
        :return: :class:`SongDifference` items: song fields first, then patterns and cells,
            instruments, samples.
        :raises TypeError: ``other`` is not a song of the same format.
        """
        if type(other) is not type(self):
            raise TypeError(f"Cannot diff {type(self).__name__} with {type(other).__name__}.")
        if max_differences is not None and (not _is_index(max_differences)
                                            or max_differences < 1):
            raise ValueError(f"Invalid max_differences {max_differences!r} (expected an integer >= 1, or None).")
        return _diff.diff_songs(self, other, waveforms=waveforms, max_differences=max_differences)

    def musical_diff(self, other: 'Song', *, time_tol: float = 1e-4, ignore_channel_order: bool = False,
                     max_differences: int | None = None) -> list[MusicalDifference]:
        """Compare played rows with another song of this format. See :func:`nodmod.musical_diff`."""
        from ._musical_diff import musical_diff
        return musical_diff(cast('Song', self), other, time_tol=time_tol, ignore_channel_order=ignore_channel_order,
                            max_differences=max_differences)

    def _diff_fields(self) -> dict[str, Any]:
        """The song fields ``diff()`` compares (formats add derived ones)."""
        return _diff.song_fields(self, self._ORDER_END)

    def _view_restart_position(self) -> int | None:
        """The order a finished song loops back to, or None if the format has none."""
        return None

    def _tracker_text(self) -> str:
        """The program that wrote the file, as the file says, or ''."""
        return ''

    def invalidate_caches(self) -> None:
        """Refresh derived data after editing ``pattern.data`` (or note objects) directly.

        nodmod's own setters and pattern/channel/order-list methods do this
        automatically. Call it after changing cells by hand, for example
        ``song.patterns[p].data[ch][row].instrument_idx = 3``, so resolved
        views (MOD sample memory, XM/S3M instrument memory) see the change.
        """
        self._on_mutation()

    def _on_mutation(self) -> None:
        """Hook called after successful in-memory song mutations.

        Format-specific subclasses may override this to invalidate caches or
        refresh derived data. The default implementation is a no-op.
        """
        return

    def _sequence_changed(self) -> None:
        """Called after an edit of ``pattern_seq``: S3M and IT apply it to their stored order list."""
        raw = getattr(self, 'order_list_raw', None)
        if raw is not None:
            self.order_list_raw = _rebuild_order_list(raw, self.pattern_seq, self._ORDER_SKIP, self._ORDER_END)

    def _iter_pattern_entries(self, sequence_only: bool) -> list[tuple[int, int]]:
        """Build deterministic traversal entries as (sequence_idx, pattern_idx)."""
        if sequence_only:
            entries: list[tuple[int, int]] = []
            for seq_idx, pat_idx in enumerate(self.pattern_seq):
                if 0 <= pat_idx < len(self.patterns):
                    entries.append((seq_idx, pat_idx))
            return entries
        return [(-1, pat_idx) for pat_idx in range(len(self.patterns))]

    @staticmethod
    def _make_cell_view(
        *,
        sequence_idx: int | None,
        pattern_idx: int,
        row: int,
        channel: int,
        note,
    ) -> CellView:
        """Build one immutable cell snapshot from a concrete note object (its class knows its fields)."""
        return note._cell_view(sequence_idx, pattern_idx, row, channel)

    def get_cell(self, sequence_idx: int, row: int, channel: int) -> CellView:
        """Return a read-only snapshot of a stored cell without building a sparse pattern's grid.

        All indices are zero-based. Instrument memory is not applied. For
        the resolved note use ``get_note``, for a live note use ``get_note_raw``.
        """
        sequence_idx = _index('sequence index', sequence_idx)
        pat = self._get_sequence_pattern(sequence_idx)
        row, channel = _check_cell_index(row, channel)
        if not 0 <= row < pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows - 1}).")
        if not 0 <= channel < pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels - 1}).")
        cells = pat._stored_cells()
        if cells is None:
            note = pat.data[channel][row]
        else:
            note = cells.get(channel, {}).get(row)
            if note is None:
                note = pat._note_class()
        return self._make_cell_view(sequence_idx=sequence_idx, pattern_idx=self.pattern_seq[sequence_idx],
                                    row=row, channel=channel, note=note)

    def iter_cells(self, *, sequence_only: bool = True) -> Iterator[CellView]:
        """Yield immutable cell snapshots in deterministic sequence,row,channel order.

        Notes:

        - For most formats this is a direct snapshot of stored note cells.
        - Subclasses may override this method to expose format-specific
          interpreted views (for example MOD effective sample-memory semantics).
        """
        make_view = self._make_cell_view
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only):
            for row, channel, note in self.patterns[pattern_idx]._cells_by_row():
                yield make_view(sequence_idx=sequence_idx, pattern_idx=pattern_idx, row=row, channel=channel,
                                note=note)

    def iter_rows(self, *, sequence_only: bool = True, reachable_only: bool = False) -> Iterator[RowView]:
        """Yield immutable row snapshots in deterministic sequence,row order.

        Notes:

        - For most formats row cells mirror stored note cells.
        - Subclasses may override this method to expose format-specific
          interpreted views (for example MOD effective sample-memory semantics).
        """
        if reachable_only:
            try:
                for played_row in self.iter_playback_rows():
                    pat = self.patterns[played_row.pattern_idx]
                    cells = tuple(
                        self._make_cell_view(
                            sequence_idx=played_row.sequence_idx,
                            pattern_idx=played_row.pattern_idx,
                            row=played_row.row,
                            channel=channel,
                            note=pat.data[channel][played_row.row],
                        )
                        for channel in range(pat.n_channels)
                    )
                    yield RowView(
                        sequence_idx=played_row.sequence_idx,
                        pattern_idx=played_row.pattern_idx,
                        row=played_row.row,
                        cells=cells,
                    )
            except NotImplementedError as exc:
                raise NotImplementedError(
                    "iter_rows(reachable_only=True) requires iter_playback_rows() support for this song format."
                ) from exc
            return

        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only):
            pat = self.patterns[pattern_idx]
            for row in range(pat.n_rows):
                cells = tuple(
                    self._make_cell_view(
                        sequence_idx=sequence_idx,
                        pattern_idx=pattern_idx,
                        row=row,
                        channel=channel,
                        note=pat.data[channel][row],
                    )
                    for channel in range(pat.n_channels)
                )
                yield RowView(
                    sequence_idx=sequence_idx,
                    pattern_idx=pattern_idx,
                    row=row,
                    cells=cells,
                )

    def is_speed_effect(self, effect: str) -> bool:
        """Return True if ``effect`` sets the speed in this song's format (``Fxx`` below 0x20 in MOD/XM, ``Axx`` in S3M/IT)."""
        return _effects.is_speed_effect(effect, self._effect_format)

    def is_tempo_effect(self, effect: str) -> bool:
        """Return True if ``effect`` sets the tempo in this song's format (``Fxx`` from 0x20 in MOD/XM, ``Txx`` in S3M/IT)."""
        return _effects.is_tempo_effect(effect, self._effect_format)

    def iter_effects(
        self,
        *,
        sequence_only: bool = True,
        include_empty: bool = False,
        decoded: bool = True,
    ) -> Iterator[EffectView]:
        """Yield immutable effect snapshots in deterministic sequence,row,channel order.

        With ``decoded=True`` each effect is decoded for the song's format (see
        ``nodmod.decode_effect``): command, argument, nibbles and, for extended
        commands (``Exy``, XM ``Xxy``, S3M/IT ``Sxy``), ``extended_cmd``, and what
        it does: ``name`` (as in ``EFFECT_CODES``, e.g. ``'vibrato'``) and ``value``.
        Effects the format cannot store have ``None`` fields. In formats with
        several effect columns (ULT, IMF, DBM, MDL; AMS and MED have four), a cell gives one
        snapshot per column, with ``column`` naming it (``'effect2'``...).
        """
        # Read from the cells directly: effects do not depend on instrument memory. Without
        # include_empty, the cells a pattern does not store (empty ones) are skipped.
        columns = self._EFFECT_COLUMNS
        fmt = self._effect_format
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only):
            for row, channel, note in self.patterns[pattern_idx]._cells_by_row(every_cell=include_empty):
                for column in columns:
                    raw = getattr(note, column) or ''
                    if not include_empty and raw == '':
                        continue

                    command = None
                    arg = None
                    x = None
                    y = None
                    extended_cmd = None
                    name = value = None
                    if decoded and raw != '':
                        try:
                            info = decode_effect(raw, fmt)
                        except (TypeError, ValueError):
                            info = None
                        if info is not None:
                            command = info.command
                            arg = info.arg
                            x = info.x
                            y = info.y
                            extended_cmd = info.extended_cmd
                            name, value = info.name, info.value

                    yield EffectView(
                        sequence_idx=sequence_idx,
                        pattern_idx=pattern_idx,
                        row=row,
                        channel=channel,
                        raw=raw,
                        command=command,
                        arg=arg,
                        x=x,
                        y=y,
                        extended_cmd=extended_cmd,
                        name=name,
                        value=value,
                        column=column,
                    )

    def decode_effect(self, effect: str) -> EffectInfo:
        """Decode an effect of this song's format: command, nibbles, and its ``name`` and ``value``.

        Same as ``nodmod.decode_effect(effect, song.file_extension)``; see ``EffectInfo``.
        """
        return decode_effect(effect, self._effect_format)

    def iter_samples(self, *, include_empty: bool = True) -> Iterator[SampleView]:
        """Yield immutable sample-slot snapshots for song formats with direct sample banks."""
        if not hasattr(self, 'samples'):
            return
        sample_slots = getattr(self, 'samples')
        if not isinstance(sample_slots, list):
            return
        for sample_idx, sample in enumerate(sample_slots, start=1):
            length = sample._frame_count() if hasattr(sample, '_frame_count') else len(getattr(sample, 'waveform', []))
            if not include_empty and length == 0 and getattr(sample, 'opl_patch', None) is None:
                continue                     # an FM (OPL) sample has no frames but is not empty
            yield SampleView(
                sample_idx=sample_idx,
                name=getattr(sample, 'name', ''),
                length=length,
                finetune=getattr(sample, 'finetune', 0),
                volume=getattr(sample, 'volume', 0),
                loop_start=getattr(sample, 'repeat_point', 0),
                loop_length=getattr(sample, 'repeat_len', 0),
            )

    @staticmethod
    def _validate_used_resource_args(scope: str, order: str) -> None:
        """Validate shared scope/order options used by used-resource APIs."""
        if scope not in {"sequence", "reachable"}:
            raise ValueError(f"Invalid scope {scope!r} (expected 'sequence' or 'reachable').")
        if order not in {"sorted", "first_use"}:
            raise ValueError(f"Invalid order {order!r} (expected 'sorted' or 'first_use').")

    @staticmethod
    def _finalize_used_values(first_use_values: list[int], order: str) -> list[int]:
        """Finalize a unique first-use list into caller-requested output ordering."""
        if order == "first_use":
            return first_use_values
        return sorted(first_use_values)

    @staticmethod
    def _cell_effects(note_or_effect) -> list[str]:
        """The effect texts of a cell (each of its columns) or of one effect."""
        if hasattr(note_or_effect, 'effect'):
            # Every column the cell has: a CellView has all four, None where the format has no such column.
            return [_SongQueryMixin._effect_text(getattr(note_or_effect, column)) for column in ('effect', 'effect2', 'effect3', 'effect4')
                    if getattr(note_or_effect, column, None) is not None]
        return [_SongQueryMixin._effect_text(note_or_effect)]

    @staticmethod
    def _effect_text(note_or_effect) -> str:
        """Normalize a note or raw effect value into uppercase effect text."""
        if hasattr(note_or_effect, 'effect'):
            effect = note_or_effect.effect
        elif note_or_effect is None:
            effect = ''
        else:
            effect = str(note_or_effect)
        return effect.strip().upper()

    @staticmethod
    def parse_effect(effect_str) -> tuple[str, int | None]:
        """Parse textual tracker effect notation into a command prefix and numeric value.

        Standard effects such as ``F06`` are returned as ``('F', 0x06)``.
        Extended effects with embedded subcommands such as ``E6F`` or ``X12``
        keep the two-character prefix so callers can distinguish the subcommand.

        :param effect_str: A note object or effect string such as ``F06`` or ``E6F``.
        :return: A tuple ``(command, value)``. Empty effects return ``('', None)``.
        """
        effect = _SongQueryMixin._effect_text(effect_str)
        if effect == '':
            return '', None
        if len(effect) < 2:
            raise ValueError(f"Invalid effect string {effect!r}.")
        if effect[0] in {'E', 'X'}:
            if len(effect) != 3:
                raise ValueError(f"Invalid extended effect string {effect!r}.")
            return effect[:2], int(effect[2], 16)
        return effect[0], int(effect[1:], 16)

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """Return the BPM encoded by a classic Fxx effect, if present.

        In classic tracker tempo semantics, ``F20`` and above represent BPM,
        while lower non-zero values represent speed instead.

        :param note_or_effect: A note object or effect string.
        :return: The BPM value, or ``None`` if the input does not encode BPM.
        """
        effect_name, value = _SongQueryMixin.parse_effect(note_or_effect)
        if effect_name == 'F' and value is not None and value >= 32:
            return value
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """Return the speed encoded by a classic Fxx effect, if present.

        In classic tracker tempo semantics, ``F01`` through ``F1F`` represent
        ticks-per-row, while larger values represent BPM instead.

        :param note_or_effect: A note object or effect string.
        :return: The ticks-per-row value, or ``None`` if the input does not encode speed.
        """
        effect_name, value = _SongQueryMixin.parse_effect(note_or_effect)
        if effect_name == 'F' and value is not None and 1 <= value <= 31:
            return value
        return None

    @staticmethod
    def _letter_effect(note_or_effect) -> tuple[str, int | None]:
        """Split an S3M / IT effect such as ``T96`` into ``('T', 0x96)`` (``('', None)`` if empty)."""
        effect = _SongQueryMixin._effect_text(note_or_effect).strip().upper()
        if effect == '':
            return '', None
        if len(effect) != 3:
            raise ValueError(f"Invalid effect string {effect!r} (expected a letter and two hex digits).")
        return effect[0], int(effect[1:], 16)

    @staticmethod
    def get_tick_duration(bpm: float) -> float:
        """
        Returns the duration of a single tick in seconds, given the tempo in BPM.
        A tick is the smallest unit of time in a song.
        When the music is played, each row is played for a number of ticks (called 'speed').

        :param bpm: The tempo in beats per minute.
        :return: The duration of a single tick in seconds.
        """

        return 2.5 / bpm  # the classic tracker rule: 125 BPM is 50 ticks per second (the Amiga's VBlank rate)
