"""Song's editing: the order list, patterns and cells, transposing, and removing what the song does not use. A
mixin of :class:`~nodmod.Song`."""

import copy
from typing import TYPE_CHECKING, Any, Iterable

from . import scaling as _scaling
from ._effect_helpers import _renamed_keywords
from ._song_util import _is_index, ORDER_END_MARKER, ORDER_SKIP_MARKER, PERIOD_SEQ, _PITCH_NAMES
from ._song_util import _check_cell_index, _check_index, _index
from ._song_base import _SongBase
from .types import Note

if TYPE_CHECKING:
    from .song import Song


class _SongEditMixin(_SongBase):
    """Song's editing: the order list, patterns and cells, transposing and removing what the song does not use; composed into :class:`~nodmod.Song`."""

    # Order-list entries and patterns a format's files hold (None: no limit nodmod checks on edit).
    # Every call that adds an order or a pattern checks them, so a song never outgrows its file.
    _MAX_ORDERS: int | None = None
    _MAX_PATTERNS: int | None = None
    # The raw order list's "+++" and "---" values (S3M, IT; MPTM stores 16-bit orders).
    _ORDER_SKIP = ORDER_SKIP_MARKER
    _ORDER_END = ORDER_END_MARKER

    def _format_label(self) -> str:
        """The format's name in error messages."""
        return getattr(self, '_FORMAT_NAME', None) or self.file_extension.upper()

    @staticmethod
    def _check_loop_ints(start, length) -> None:
        """Raise TypeError unless a loop's start and length are integers (``True`` / ``False`` are not 1 / 0)."""
        for value in (start, length):
            if not _is_index(value):
                raise TypeError(f"Invalid loop ({start!r}, {length!r}): start and length are integers, not "
                                f"{type(value).__name__}.")

    def _check_order_count(self, n_orders: int) -> None:
        """Raise ValueError if the order list would hold ``n_orders`` entries, more than the format stores."""
        if self._MAX_ORDERS is not None and n_orders > self._MAX_ORDERS:
            raise ValueError(f"Pattern sequence too long ({n_orders}). {self._format_label()} supports up to "
                             f"{self._MAX_ORDERS} orders.")

    def _check_saved_orders(self, top: int, held: str = '', orders: Iterable[int] | None = None,
                            where: str = '') -> None:
        """Raise ValueError naming the first order (of ``orders``, default ``pattern_seq``) outside 0-``top``,
        the patterns the format's orders name (#291). ``held`` is the rule in the message (default:
        "<format> orders name patterns 0-<top>"); ``where`` a prefix, such as the sequence. An order that is not
        an int (``True``, ``1.5``, ``'x'``, ``None``) raises TypeError (#311)."""
        for i, x in enumerate(self.pattern_seq if orders is None else orders):
            if not _is_index(x):
                raise TypeError(f"{where}{'order' if where else 'Order'} {i} is {x!r}, which cannot be saved: "
                                f"an order names a pattern by its index, an int.")
            if not 0 <= x <= top:
                raise ValueError(f"{where}{'order' if where else 'Order'} {i} names pattern {x}, which cannot be saved: "
                                 f"{held or f'{self._format_label()} orders name patterns 0-{top}'}.")

    def _patterns_text(self, lead: str = 'patterns') -> str:
        """The song's patterns in a message: "<lead> 0-<last>", or "the song has no patterns" (#303)."""
        n = len(self.patterns)
        return f"{lead} 0-{n - 1}" if n else "the song has no patterns"

    def _orders_text(self) -> str:
        """The order list in a message: "expected 0-<last>", or "the order list is empty"."""
        n = len(self.pattern_seq)
        return f"expected 0-{n - 1}" if n else "the order list is empty"

    def _check_new_pattern(self, new_orders: int = 1) -> None:
        """Raise ValueError unless one more pattern, and ``new_orders`` more orders, fit the format."""
        # The new pattern is number len(self.patterns), whatever the file stores: it must be one orders can name.
        if self._MAX_PATTERNS is not None and len(self.patterns) + 1 > self._MAX_PATTERNS:
            raise ValueError(f"{self._format_label()} files hold at most {self._MAX_PATTERNS} patterns.")
        self._check_order_count(len(self.pattern_seq) + new_orders)

    _VOLUMES: type[_scaling._Volumes] = _scaling._Volumes   # how scale_volume reads and writes volumes (XM, S3M, OKT and 669 their own)

    def add_to_sequence(self, pattern_idx: int, sequence_position: int | None = None) -> None:
        """
        Inserts an existing 0-based pattern pool index into the song sequence.

        :param pattern_idx: The 0-based pattern pool index to insert.
        :param sequence_position: The 0-based insertion position in `pattern_seq`, or None to append.
        """
        self._check_order_count(len(self.pattern_seq) + 1)
        if pattern_idx < 0 or pattern_idx >= len(self.patterns):
            raise IndexError(f"Invalid pattern index {pattern_idx} ({self._patterns_text('expected')}).")
        if sequence_position is None:
            self.pattern_seq.append(pattern_idx)
            self._sequence_changed()
            self._on_mutation()
            return
        if sequence_position < 0 or sequence_position > len(self.pattern_seq):
            raise IndexError(f"Invalid sequence position {sequence_position} (expected 0-{len(self.pattern_seq)}).")
        self.pattern_seq = self.pattern_seq[:sequence_position] + [pattern_idx] + self.pattern_seq[sequence_position:]
        self._sequence_changed()
        self._on_mutation()


    def set_sequence(self, seq: list[int]) -> None:
        """
        Sets the song sequence using 0-based pattern pool indices.
        """
        if not isinstance(seq, list):
            raise ValueError("Pattern sequence must be a list of integers.")
        orders = []
        for idx in seq:
            try:
                order = _index('pattern index', idx)    # numpy integers and 0-d arrays: stored as ints
            except TypeError:
                raise ValueError(f"Invalid pattern index {idx!r} (expected int).") from None
            if order < 0 or order >= len(self.patterns):
                raise IndexError(f"Invalid pattern index {idx} ({self._patterns_text('expected')}).")
            orders.append(order)
        self._check_order_count(len(seq))
        self.pattern_seq = orders
        self._sequence_changed()
        self._on_mutation()


    def remove_patterns_after(self, sequence_idx: int):
        """
        Removes all patterns (in the pattern sequence) after the specified one.

        :param sequence_idx: The 0-based sequence index after which all later sequence entries are removed.
        :return: None.
        """

        if sequence_idx.__class__ is not int:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")

        self.pattern_seq = self.pattern_seq[:sequence_idx + 1]
        self._sequence_changed()
        self._on_mutation()

    def remove_pattern(self, sequence_idx: int) -> None:
        """
        Removes a specified pattern from the song sequence.

        Example:
        - The current sequence is 2, 14, 1, 0, 0, 17
        - self.remove_pattern(3)
        - The new sequence is 2, 14, 1, 0, 17

        :param sequence_idx: The 0-based sequence index to remove.
        """
        if sequence_idx.__class__ is not int:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")

        self.pattern_seq = self.pattern_seq[:sequence_idx] + self.pattern_seq[sequence_idx + 1:]
        self._sequence_changed()
        self._on_mutation()

    def remove_all_patterns(self, sequence_only: bool) -> None:
        """
        Removes all patterns from the song sequence.

        :param sequence_only: If True, only the song sequence is cleared. The patterns are kept.
        """
        self.pattern_seq = []

        if not sequence_only:
            self.patterns = []
        self._sequence_changed()
        self._on_mutation()

    def keep_pattern(self, sequence_idx: int) -> None:
        """
        Removes all the other patterns different from 'pattern'.

        :param sequence_idx: The 0-based sequence index to keep.
        """
        if sequence_idx.__class__ is not int:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")

        self.pattern_seq = [self.pattern_seq[sequence_idx]]
        self._sequence_changed()
        self._on_mutation()

    def insert_pattern(self, sequence_idx: int, after: bool = True) -> int:
        """
        Inserts a copy of a pattern into the sequence, before or after the given index.

        :param sequence_idx: The 0-based sequence index to duplicate in place.
        :param after: If True, insert after; if False, insert before.
        :return: The new 0-based pattern pool index.
        """
        if sequence_idx.__class__ is not int:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")
        pat = self._get_sequence_pattern(sequence_idx)
        self._check_new_pattern()
        self.patterns.append(copy.deepcopy(pat))
        new_idx = len(self.patterns) - 1
        seq_pos = sequence_idx + 1 if after else sequence_idx
        self.pattern_seq = self.pattern_seq[:seq_pos] + [new_idx] + self.pattern_seq[seq_pos:]
        self._sequence_changed()
        self._on_mutation()
        return new_idx

    def duplicate_pattern(self, sequence_idx: int) -> int:
        """
        Creates a fresh copy of the given pattern, and appends it at the end of the song sequence.

        :param sequence_idx: The 0-based sequence index to duplicate.
        :return: The new 0-based pattern pool index.
        """
        if sequence_idx.__class__ is not int:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")
        pat = self._get_sequence_pattern(sequence_idx)
        self._check_new_pattern()
        self.patterns.append(copy.deepcopy(pat))
        n = len(self.patterns) - 1
        self.pattern_seq.append(n)
        self._sequence_changed()
        self._on_mutation()

        return n

    def detach_pattern(self, sequence_idx: int) -> int:
        """Replace one position in the active sequence with a fresh copy of its pattern.

        Return the new 0-based pattern index. Keep using the same sequence
        position to edit it. No order is inserted, so jumps and restart
        positions stay in place. Even a pattern played once gets a new copy.
        Raises ValueError if the copy would activate a missing pattern or
        change STP fractional timing, or if the pattern limit is reached.
        """
        sequence_idx = _index('sequence index', sequence_idx)
        pat = self._get_sequence_pattern(sequence_idx)
        self._check_new_pattern(new_orders=0)
        new_idx = len(self.patterns)
        # A previously skipped order (even after a stop) must not start
        # playing the new pattern, or a blank placeholder forced into storage.
        if self._is_placeholder(pat):
            raise ValueError("Cannot detach a placeholder for a skipped pattern.")
        if self._stored_pattern_count() < new_idx:
            raise ValueError("Cannot detach while trailing patterns are unstored placeholders.")
        for seq in getattr(self, 'sequences', (self,)):
            if new_idx in seq.pattern_seq or new_idx in getattr(seq, 'order_list_raw', ()):
                raise ValueError(f"An existing order already names missing pattern {new_idx}.")
        raw = self._detached_order_bytes(sequence_idx, new_idx)
        clone = copy.deepcopy(pat)
        self._check_detached_pattern(clone, self.pattern_seq[sequence_idx])
        self.patterns.append(clone)
        self.pattern_seq[sequence_idx] = new_idx
        if raw is not None:
            self._order_raw = raw
        self._sequence_changed()
        self._on_mutation()
        return new_idx

    @staticmethod
    def _is_placeholder(pat) -> bool:
        return getattr(pat, '_unstored', False)

    def _stored_pattern_count(self) -> int:
        return len(self.patterns)

    def _fixed_order_count(self) -> int:
        """Used length of a fixed byte table with skip and end markers, if present."""
        return 0

    def _detached_order_bytes(self, position: int, new_idx: int) -> bytes | None:
        """Keep the original table when the format still uses it for playback."""
        count = self._fixed_order_count()
        if not count:
            return None
        raw = self._order_raw[:count]
        end = raw.index(self._ORDER_END) if self._ORDER_END in raw else count
        slots = [i for i, order in enumerate(raw[:end]) if order != self._ORDER_SKIP]
        if [raw[i] for i in slots] != list(self.pattern_seq):
            return None
        if new_idx in raw:
            raise ValueError(f"An existing order already names missing pattern {new_idx}.")
        table = bytearray(self._order_raw)
        table[slots[position]] = new_idx
        return bytes(table)

    def _check_detached_pattern(self, clone, src_pattern_idx: int) -> None:
        """Check the copy before replacing a single order."""
        self._check_copied_pattern(clone, src_pattern_idx)

    @_renamed_keywords(src_song='src')    # called ``src_song`` before 1.3.0
    def copy_pattern_from(self, src: 'Song', src_pattern_idx: int) -> int:
        """
        Copies a source pattern pool entry from another song and appends it to this song and sequence.

        The source must be a song of the same format (effects, note ranges and
        sample numbers differ between formats). A pattern with fewer channels is
        padded with empty channels; one with more channels is accepted only if
        the extra channels are empty.

        :param src: The source song, of the same format (called ``src_song`` before 1.3.0: the old keyword
            still works, with a ``DeprecationWarning``).
        :param src_pattern_idx: The source pattern pool index.
        :return: The destination pattern pool index.
        :raises TypeError: The source song is another format.
        :raises ValueError: The pattern has notes on channels this song does not have.
        """
        self._check_same_format(src, 'copy_pattern_from')
        src_pattern_idx = _index('source pattern index', src_pattern_idx)   # TypeError for a bool or a non-int
        if src_pattern_idx < 0 or src_pattern_idx >= len(src.patterns):
            raise IndexError(f"Invalid source pattern index {src_pattern_idx} "
                             f"({src._patterns_text('expected').replace('the song', 'the source song')}).")
        self._check_new_pattern()
        self._check_copied_cells(src, src.patterns[src_pattern_idx])
        pat = copy.deepcopy(src.patterns[src_pattern_idx])
        self._check_copied_pattern(pat, src_pattern_idx)
        n_channels = self.n_channels
        if pat.n_channels > n_channels:
            if any(not note.is_empty() for column in pat.data[n_channels:] for note in column):
                raise ValueError(f"Source pattern {src_pattern_idx} has notes on channels {n_channels}-"
                                 f"{pat.n_channels - 1}, but this song has {n_channels} channels.")
            pat.data = pat.data[:n_channels]
        elif pat.n_channels < n_channels:
            note_class = type(pat.data[0][0])
            pat.data += [[note_class() for _ in range(pat.n_rows)] for _ in range(n_channels - pat.n_channels)]
        pat.n_channels = n_channels
        self.patterns.append(pat)
        new_idx = len(self.patterns) - 1
        self.pattern_seq.append(new_idx)
        self._sequence_changed()
        self._on_mutation()
        return new_idx

    def _check_copied_cells(self, src, pat, *, row: int | None = None, channel: int | None = None) -> None:
        """Raise ValueError if this song cannot store the cells about to be copied from ``pat``, a pattern of ``src``
        (this song or another of its format): the whole pattern, or one row or channel of it. Changes nothing."""

    def _check_copied_pattern(self, pat, src_pattern_idx: int) -> None:
        """Raise ValueError if a pattern copied from another song of this format cannot be stored here."""

    def is_pattern_empty(self, pattern: int) -> bool:
        """
        Return True if every note in the referenced sequence pattern is empty.

        This checks the concrete pattern reached through the song sequence, not a
        raw pattern-pool index.

        :param pattern: The 0-based sequence index to inspect.
        :return: True if every note in that sequence entry is empty.
        """
        pat = self._get_sequence_pattern(pattern)
        for channel in pat.data:
            for note in channel:
                if not note.is_empty():
                    return False
        return True

    def get_used_patterns(self) -> list[int]:
        """
        Return unique pattern-pool indices referenced by the song sequence.

        The result preserves first-use order, which is often more useful than a
        numerically sorted list when inspecting or rewriting sequences.

        :return: Pattern-pool indices referenced by ``pattern_seq`` in first-use order.
        """
        used = []
        seen = set()
        for pattern_idx in self.pattern_seq:
            if pattern_idx not in seen:
                seen.add(pattern_idx)
                used.append(pattern_idx)
        return used

    '''
    -------------------------------------
    NOTES
    -------------------------------------
    '''

    def get_note_rc(self, sequence_idx: int, row: int, channel: int) -> Note:
        """Return a note using canonical coordinate order (sequence, row, channel)."""
        return self.get_note(sequence_idx, row, channel)

    def set_note_rc(
        self,
        sequence_idx: int,
        row: int,
        channel: int,
        sample_idx: int,
        period: str,
        effect: str | None = None,
    ) -> None:
        """Write a note using canonical coordinate order (sequence, row, channel).

        In code shared by formats, pass the first four arguments positionally.
        Some formats name the fourth argument ``instrument_idx``.
        """
        self.set_note(sequence_idx, channel, row, sample_idx, period, effect)

    def clear_note_rc(self, sequence_idx: int, row: int, channel: int):
        """Clear one note using canonical coordinate order (sequence, row, channel)."""
        self.clear_note(sequence_idx, channel, row)

    def set_note(self, sequence_idx: int, channel: int, row: int, sample_idx: int, period: str,
                 effect: str | None = None) -> None:
        """
        Writes a note in the given pattern, channel and row with the given sample.
        In code shared by formats, pass the first four arguments positionally.
        Some formats name the fourth argument ``instrument_idx``.
        Without ``effect`` the cell keeps its current effect.

        :param sequence_idx: The 0-based sequence index to write to.
        :param channel: The channel index to write to, 0-based.
        :param row: The row index to write to, 0-based.
        :param sample_idx: The sample index to write.
        :param period: The note period (pitch) to write, e.g. "C-4".
        :param effect: Effect text. Omitted (``None``): the cell keeps its current effect. ``''``: the effect is cleared unless it is a global one (speed, tempo, jump, break, pattern loop or delay, global volume), which is kept.
        :return: None.
        :raises ValueError: The format cannot store the note, effect or sample number.
        """
        period = self._canonical_note(period)
        sample_idx = self._check_cell_instrument(sample_idx)
        if effect is not None:
            effect = self._canonical_effect(effect)
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels-1}).")
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        cur_note = pat.data[channel][row]
        if effect is None:
            effect = cur_note.effect  # not given: the cell keeps its effect
        elif effect == '':
            effect = self._preserved_effect(cur_note.effect)  # keep only global effects

        pat.data[channel][row] = type(cur_note)(sample_idx, period, effect)
        self._on_mutation()

    def clear_note(self, sequence_idx: int, channel: int, row: int):
        """
        Clear a single note cell completely.

        The replacement note is created using the existing note class for that
        pattern, so XM and S3M-specific note fields are reset correctly.

        :param sequence_idx: The 0-based sequence index to modify.
        :param channel: The 0-based channel index to clear.
        :param row: The 0-based row index to clear.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels-1}).")
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        pat.data[channel][row] = type(pat.data[channel][row])()
        self._on_mutation()

    def clear_row(self, sequence_idx: int, row: int):
        """
        Clear a full row across all channels in a sequence pattern.

        Each cell is reset using the concrete note type stored by that pattern.

        :param sequence_idx: The 0-based sequence index to modify.
        :param row: The 0-based row index to clear.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        _check_index('row', row)
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        for channel in range(pat.n_channels):
            pat.data[channel][row] = type(pat.data[channel][row])()
        self._on_mutation()

    def copy_row(self, src_sequence_idx: int, src_row: int, dst_sequence_idx: int, dst_row: int):
        """
        Copy a full row between sequence patterns.

        Destination cells are cleared first and then overwritten for the channel
        range common to both source and destination patterns. A row copied onto
        itself (the same pattern and row) stays as it is.

        :param src_sequence_idx: Source 0-based sequence index.
        :param src_row: Source 0-based row index.
        :param dst_sequence_idx: Destination 0-based sequence index.
        :param dst_row: Destination 0-based row index.
        """
        src_pat = self._get_sequence_pattern(src_sequence_idx)
        dst_pat = self._get_sequence_pattern(dst_sequence_idx)
        _check_index('source row', src_row)
        _check_index('destination row', dst_row)
        if src_row < 0 or src_row >= src_pat.n_rows:
            raise IndexError(f"Invalid source row index {src_row} (expected 0-{src_pat.n_rows-1}).")
        if dst_row < 0 or dst_row >= dst_pat.n_rows:
            raise IndexError(f"Invalid destination row index {dst_row} (expected 0-{dst_pat.n_rows-1}).")
        if src_pat is dst_pat and src_row == dst_row:
            # Onto itself (also from another order playing the same pattern): clearing it first would erase it.
            self._on_mutation()     # (as after every edit call; nothing changes)
            return
        self._check_copied_cells(self, src_pat, row=src_row)
        dst_data = dst_pat.data
        for channel in range(dst_pat.n_channels):
            dst_data[channel][dst_row] = type(dst_data[channel][dst_row])()
        src_data = src_pat.data
        for channel in range(min(src_pat.n_channels, dst_pat.n_channels)):
            dst_data[channel][dst_row] = copy.copy(src_data[channel][src_row])
        self._on_mutation()

    def shift_pattern(self, sequence_idx: int, delta_rows: int):
        """
        Shift all rows in a sequence pattern using clipping semantics.

        Positive values shift notes downward, negative values shift them upward.
        Notes pushed outside the pattern bounds are discarded, and newly exposed
        rows are filled with empty notes of the appropriate concrete note type.

        :param sequence_idx: The 0-based sequence index to modify.
        :param delta_rows: Row offset to apply to every note in the pattern.
        """
        pat = self._get_sequence_pattern(sequence_idx)
        data = pat.data
        for channel in range(pat.n_channels):
            old_rows = data[channel]
            # Each row takes a copy of the note delta_rows above it, or an empty note.
            data[channel] = [copy.copy(old_rows[row - delta_rows]) if 0 <= row - delta_rows < len(old_rows)
                             else type(old_rows[row])() for row in range(pat.n_rows)]
        self._on_mutation()

    def copy_channel_data(self, src_sequence_idx: int, src_channel: int, dst_sequence_idx: int, dst_channel: int):
        """
        Copies one channel's note data to another channel, across the same or different patterns.

        The destination channel is replaced in full, including effects. Extra source rows are
        skipped and extra destination rows are cleared. Neither pattern changes length.
        A channel copied onto itself (the same pattern and channel) stays as it is.
        """
        src_pat = self._get_sequence_pattern(src_sequence_idx)
        dst_pat = self._get_sequence_pattern(dst_sequence_idx)
        _check_index('source channel', src_channel)
        _check_index('destination channel', dst_channel)
        if src_channel < 0 or src_channel >= src_pat.n_channels:
            raise IndexError(f"Invalid source channel index {src_channel} (expected 0-{src_pat.n_channels-1}).")
        if dst_channel < 0 or dst_channel >= dst_pat.n_channels:
            raise IndexError(f"Invalid destination channel index {dst_channel} (expected 0-{dst_pat.n_channels-1}).")
        if src_pat is dst_pat and src_channel == dst_channel:
            # Onto itself (also from another order playing the same pattern): clearing it first would erase it.
            self._on_mutation()     # (as after every edit call; nothing changes)
            return
        self._check_copied_cells(self, src_pat, channel=src_channel)
        dst_data = dst_pat.data
        dst_data[dst_channel] = [type(dst_data[dst_channel][row])() for row in range(dst_pat.n_rows)]
        src_column, dst_column = src_pat.data[src_channel], dst_data[dst_channel]
        for row in range(min(src_pat.n_rows, dst_pat.n_rows)):
            dst_column[row] = copy.copy(src_column[row])
        self._on_mutation()

    def transpose(
        self,
        semitones: int,
        *,
        sequence_idx: int | list[int] | None = None,
        channels: list[int] | None = None,
        rows: list[int] | range | None = None,
        instruments: list[int] | None = None,
        out_of_range: str = 'raise',
    ) -> int:
        """Move notes up (positive) or down (negative) by ``semitones``; return how many changed.

        Each stored pattern is changed once, however often the order list plays
        it. Effects, the volume column and note off / cut / fade stay as they are.
        An inherited instrument matches if any selected visit uses it. All
        visits hear the change. Use ``detach_pattern`` first to edit just one.

        :param sequence_idx: Order-list position(s) whose patterns change; ``None`` (default) for every stored pattern.
        :param channels: Only these channels (0-based); ``None`` for all.
        :param rows: Only these rows (0-based), e.g. ``range(16)``; ``None`` for all.
        :param instruments: Only notes playing these sample/instrument numbers. A note
            without a number counts as the one its channel last used (see ``get_note``).
        :param out_of_range: What to do with a note the format cannot go to (see
            "Notes" in the README for each range): ``'raise'`` (default) raises
            ``ValueError`` before anything changes, ``'clamp'`` uses the lowest /
            highest note, ``'skip'`` leaves that note as it is.
        :raises IndexError: A channel, row or instrument number is negative, or a sequence position is invalid.
        """
        if not _is_index(semitones):
            raise TypeError(f"semitones must be an int (got {semitones!r}).")
        if out_of_range not in ('raise', 'clamp', 'skip'):
            raise ValueError(f"Invalid out_of_range {out_of_range!r} (expected 'raise', 'clamp' or 'skip').")
        visits: dict[int, list[int]] = {}
        if sequence_idx is None:
            targets = list(range(len(self.patterns)))
            if instruments is not None:
                for pos, pattern_idx in enumerate(self.pattern_seq):
                    visits.setdefault(pattern_idx, []).append(pos)
        else:
            single = isinstance(sequence_idx, (str, bytes)) or not hasattr(sequence_idx, '__iter__')
            positions: list[Any] = [sequence_idx] if single else list(sequence_idx)   # type: ignore[arg-type]
            for pos in dict.fromkeys(_index('sequence index', p) for p in positions):
                self._get_sequence_pattern(pos)
                visits.setdefault(self.pattern_seq[pos], []).append(pos)
            targets = list(visits)
        # each element an int, as sequence_idx's: a bool or float would match the channel (row, instrument) it equals
        wanted_channels = None if channels is None else {_index('channel index', c) for c in channels}
        wanted_rows = None if rows is None else (set(rows) if isinstance(rows, range)
                                                 else {_index('row index', r) for r in rows})
        wanted_instruments = None if instruments is None else {_index('instrument number', i) for i in instruments}
        for label, selection in (('channel', wanted_channels), ('row', wanted_rows),
                                 ('instrument', wanted_instruments)):
            if selection and (first := min(selection)) < 0:
                raise IndexError(f"Invalid {label} index {first} (expected a nonnegative index).")
        lowest, highest = self._note_index_bounds()
        lowest_text = f"{PERIOD_SEQ[lowest % 12]}{lowest // 12}"
        highest_text = f"{PERIOD_SEQ[highest % 12]}{highest // 12}"

        changes: list[tuple[Any, str]] = []  # (note object, new note text)
        count = 0
        edited = []   # the patterns with changes
        for pattern_idx in targets:
            pat = self.patterns[pattern_idx]
            n_changes = len(changes)
            selected = visits.get(pattern_idx)
            for channel, row, note in pat._cells_by_channel():   # the cells a pattern does not store are empty
                if wanted_channels is not None and channel not in wanted_channels:
                    continue
                if wanted_rows is not None and row not in wanted_rows:
                    continue
                text = note.period
                if len(text) != 3 or text[:2] not in _PITCH_NAMES:
                    continue  # empty, off, cut, fade
                if wanted_instruments is not None:
                    number = note.instrument_idx
                    if number == 0 and selected:
                        if not any(self.get_note(pos, row, channel).instrument_idx in wanted_instruments
                                   for pos in selected):
                            continue
                    elif number not in wanted_instruments:
                        continue
                if semitones == 0:  # even a pitch outside the editable range can be preserved as loaded
                    count += 1
                    continue
                index = int(text[2]) * 12 + PERIOD_SEQ.index(text[:2]) + semitones
                lo, hi = self._note_bounds_for(note, lowest, highest)
                if not lo <= index <= hi:
                    if out_of_range == 'skip':
                        continue
                    if out_of_range == 'raise':
                        top = highest_text if hi == highest else f"{PERIOD_SEQ[hi % 12]}{hi // 12}"
                        raise ValueError(
                            f"Pattern {pattern_idx}, row {row}, channel {channel}: {text} moved by {semitones} "
                            f"leaves the {self.file_extension.upper()} range {lowest_text} to {top} "
                            f"(nothing was changed; out_of_range='clamp' or 'skip' handle such notes).")
                    index = min(max(index, lo), hi)
                count += 1
                new_text = f"{PERIOD_SEQ[index % 12]}{index // 12}"
                if new_text != text:  # even assigning the same pitch can reset its original file encoding
                    changes.append((note, new_text))
            if len(changes) > n_changes:
                edited.append(pat)
        for pat in edited:
            pat._build_grid_for_edit()
        for note, text in changes:
            note.period = text
        if changes:
            self._on_mutation()
        return count

    # Removing what the song does not use. Order: patterns first (their notes
    # are what uses instruments and samples), then instruments, then samples.

    def remove_unused_patterns(self) -> dict[int, int]:
        """Remove the patterns no order plays and renumber the rest; return ``{old: new}`` (0-based).

        A pattern counts as used when an order names it, including orders after the
        end marker that S3M and IT keep (IT subsongs). The order list is renumbered
        to match, so the song plays the same. In MOD, the order entries past the song
        length do not count: patterns only they name are removed, and those entries
        are kept up to the first one whose pattern is gone (bytes of 128 and up, which
        name no pattern outside FLT8 / EXO8 files, are kept as they are).
        """
        n = len(self.patterns)
        raw = getattr(self, 'order_list_raw', None)
        refs = list(self.pattern_seq) + [v for v in (raw or []) if v < self._ORDER_SKIP]
        used = sorted({p for p in refs if 0 <= p < n}) or list(range(min(n, 1)))
        mapping = {old: new for new, old in enumerate(used)}
        if len(used) == n:
            return mapping
        self.patterns = [self.patterns[old] for old in used]
        self.pattern_seq = [mapping.get(p, p) for p in self.pattern_seq]  # missing patterns stay missing
        if raw is not None:
            self.order_list_raw = [mapping.get(v, v) if v < self._ORDER_SKIP else v for v in raw]
        names = getattr(self, 'pattern_names', None)  # IT pattern names, one per pattern
        if names:
            self.pattern_names = [names[old] if old < len(names) else '' for old in used]
        self._patterns_renumbered(mapping)
        self._on_mutation()
        return mapping

    def _patterns_renumbered(self, mapping: dict[int, int]) -> None:
        """Hook for format-specific references to patterns after remove_unused_patterns."""

    def _note_numbers_used(self, highest: int) -> list[int]:
        """Sample/instrument numbers 1..highest that some note of a stored pattern names."""
        found = {note.instrument_idx for pat in self.patterns for _, _, note in pat._cells_by_channel()}
        return sorted(v for v in found if 1 <= v <= highest)

    def _renumber_notes(self, mapping: dict[int, int]) -> None:
        """Rewrite every note's sample/instrument number through ``mapping``."""
        for pat in self.patterns:
            renumbered = [note for _, _, note in pat._cells_by_channel()
                          if mapping.get(note.instrument_idx, note.instrument_idx) != note.instrument_idx]
            if renumbered:
                pat._build_grid_for_edit()
            for note in renumbered:
                note.instrument_idx = mapping[note.instrument_idx]

    def _compact_note_slots(self, slots: list, used: list[int], empty=None) -> tuple[list, dict[int, int]]:
        """Keep the 1-based ``used`` slots, first to last; pad with ``empty()`` to the old size if given."""
        mapping = {old: new for new, old in enumerate(used, start=1)}
        kept = [slots[old - 1] for old in used]
        if empty is not None:
            kept += [empty() for _ in range(len(slots) - len(kept))]
        return kept, mapping
