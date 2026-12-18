"""Several order lists ("sequences", subsongs) in one song: MPTM and DBM.

:class:`_MultiSequenceMixin` holds the song's order lists in ``sequences`` and
routes ``pattern_seq`` and ``order_list_raw`` (and any other per-sequence
attribute a format declares with :func:`sequence_attribute`) to the selected
one, so every editing, timing and playback call works on it. Removing patterns
renumbers the orders of every sequence, and ``diff`` compares all of them.

A format sets ``_SEQUENCE_CLASS`` (a dataclass with at least ``name``,
``order_list_raw`` and ``pattern_seq``) and ``_MAX_SEQUENCES``, and lists the
mixin before ``Song`` (or the class it builds on).
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any
from ._song_util import _is_index

if TYPE_CHECKING:
    from .playback import TimingSetup
    from .song import Song
    _Host = Song   # type checkers see the mixin as the song it is mixed into
else:
    _Host = object

__all__: list[str] = []


def sequence_attribute(name: str, doc: str) -> property:
    """A song property that reads and writes ``name`` of the selected sequence."""
    def get(self):
        return getattr(self._seq(), name)

    def set_(self, value):
        setattr(self._seq(), name, value)
    return property(get, set_, doc=doc)


class _MultiSequenceMixin(_Host):
    """The ``sequences`` API, mixed in before ``Song``."""

    _SEQUENCE_CLASS: type
    _MAX_SEQUENCES: int
    _MAX_SEQUENCE_NAME: int | None = None   # characters a name can have (None: any)

    if TYPE_CHECKING:
        # For type checkers only: set up by _seq() (and the format's load) in the instance's __dict__.
        sequences: list[Any]     # instances of _SEQUENCE_CLASS
        _current_sequence: int

    def _seq(self):
        """The selected sequence (a first one is created on first use)."""
        sequences = self.__dict__.get('sequences')
        if not sequences:
            self.__dict__['sequences'] = sequences = [self._SEQUENCE_CLASS()]
            self.__dict__['_current_sequence'] = 0
        return sequences[self._current_sequence]

    pattern_seq = sequence_attribute('pattern_seq', "The selected sequence's played orders.")
    order_list_raw = sequence_attribute('order_list_raw', "The selected sequence's stored orders.")

    @property
    def current_sequence(self) -> int:
        """Index in :attr:`sequences` of the order list the song plays and edits."""
        self._seq()
        return self._current_sequence

    @current_sequence.setter
    def current_sequence(self, index: int) -> None:
        self._check_sequence(index)
        self._current_sequence = index
        self._on_mutation()

    def select_sequence(self, index: int) -> None:
        """Make ``sequences[index]`` the order list the song plays and edits."""
        self.current_sequence = index

    def _sequence_timing_setup(self, sequence: int | None) -> TimingSetup:
        if sequence is None:
            return self._timing_setup()
        self._seq()
        self._check_sequence(sequence)
        return self._timing_setup(self.sequences[sequence])   # type: ignore[call-arg]   # (MPTM's and DBM's take it)

    def _subsong_sequences(self) -> list[int | None]:
        selected = self.current_sequence
        return [selected, *(index for index in range(len(self.sequences)) if index != selected)]

    def _keep_sequence(self, sequence: int | None) -> None:
        self.sequences = [self._seq() if sequence is None else self.sequences[sequence]]
        self._current_sequence = 0

    def _check_sequence(self, index: int) -> None:
        if not _is_index(index):
            raise TypeError(f"A sequence index must be an int (got {index!r}).")
        if not 0 <= index < len(self.sequences):
            raise IndexError(f"Invalid sequence {index} (expected 0-{len(self.sequences) - 1}).")

    def _check_sequence_name(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"A sequence name must be a string (got {name!r}).")
        if self._MAX_SEQUENCE_NAME is not None and len(name) > self._MAX_SEQUENCE_NAME:
            raise ValueError(f"Sequence name {name!r} is longer than {self._MAX_SEQUENCE_NAME} characters.")

    def _new_sequence(self, name: str):
        """A new empty sequence for ``add_sequence`` (MPTM: it starts like the selected one)."""
        return self._SEQUENCE_CLASS(name=name)

    def _check_can_add_sequence(self) -> None:
        """Raise if the song cannot hold another sequence for a reason of its own (MED: MMD0 and MMD1 have one).

        ``add_sequence`` calls it first, before any other check."""

    def _check_can_name_sequence(self, name: str) -> None:
        """Raise if the song cannot give a sequence the name ``name`` for a reason of its own (MED: MMD0 and
        MMD1 sequences have none).

        ``set_sequence_name`` calls it first, before any other check."""

    def _sequence_removed(self, index: int) -> None:
        """Called by ``remove_sequence`` once ``sequences[index]`` is gone (MED renumbers its sections)."""

    def add_sequence(self, name: str = '', *, copy_of: int | None = None) -> int:
        """Append an order list and return its index (the selected one stays selected).

        :param copy_of: Index of a sequence to copy (its orders and settings);
            None: an empty order list.
        :raises ValueError: The song holds as many sequences as it can (MED: an MMD0 or MMD1 song,
            which has one play sequence), or the name is too long.
        """
        self._check_can_add_sequence()
        self._seq()
        if len(self.sequences) >= self._MAX_SEQUENCES:
            raise ValueError(f"{self._format_label()} songs hold at most {self._MAX_SEQUENCES} sequences.")
        self._check_sequence_name(name)
        if copy_of is not None:
            self._check_sequence(copy_of)
            source = self.sequences[copy_of]
            lists = {f.name: list(getattr(source, f.name)) for f in dataclasses.fields(source)
                     if isinstance(getattr(source, f.name), list)}   # (orders, MED's commands: not shared)
            new = dataclasses.replace(source, **(lists | {'name': name}))
        else:
            new = self._new_sequence(name)
        self.sequences.append(new)
        self._on_mutation()
        return len(self.sequences) - 1

    def remove_sequence(self, index: int) -> None:
        """Delete an order list (not the last one); later ones move down by one.

        If it was the selected one, the sequence after it (else the one before) is selected. MED: the sections
        naming later play sequences move down by one too, and those naming it are removed.
        """
        self._check_sequence(index)
        if len(self.sequences) == 1:
            raise ValueError("Cannot remove the last sequence.")
        del self.sequences[index]
        if self._current_sequence > index or self._current_sequence == len(self.sequences):
            self._current_sequence -= 1
        self._sequence_removed(index)
        self._on_mutation()

    def set_sequence_name(self, index: int, name: str) -> None:
        """Rename an order list.

        :raises ValueError: The name is too long, or the song's sequences have no name (MED: a name other
            than ``''`` in an MMD0 or MMD1 song).
        """
        self._check_can_name_sequence(name)
        self._check_sequence(index)
        self._check_sequence_name(name)
        self.sequences[index].name = name
        self._on_mutation()

    def _clear_sequence(self, seq) -> None:
        """Empty a sequence's orders (``remove_all_patterns``)."""
        seq.order_list_raw, seq.pattern_seq = [], []

    def remove_all_patterns(self, sequence_only: bool) -> None:
        """Clear the selected sequence's orders; with ``sequence_only=False`` remove every pattern too, and with
        them every sequence's orders."""
        super().remove_all_patterns(sequence_only)
        if not sequence_only:
            for seq in self.sequences:
                self._clear_sequence(seq)

    def remove_unused_patterns(self) -> dict[int, int]:
        """Remove the patterns no order of any sequence names and renumber the rest; return ``{old: new}``."""
        n = len(self.patterns)
        skip = self._ORDER_SKIP
        refs = {v for seq in self.sequences for v in seq.order_list_raw + seq.pattern_seq if v < skip}
        used = sorted(p for p in refs if 0 <= p < n) or list(range(min(n, 1)))
        mapping = {old: new for new, old in enumerate(used)}
        if len(used) == n:
            return mapping
        self.patterns = [self.patterns[old] for old in used]
        for seq in self.sequences:
            seq.pattern_seq = [mapping.get(p, p) for p in seq.pattern_seq]
            seq.order_list_raw = [mapping.get(v, v) if v < skip else v for v in seq.order_list_raw]
        names = getattr(self, 'pattern_names', None)
        if names:
            self.pattern_names = [names[old] if old < len(names) else '' for old in used]
        self._patterns_renumbered(mapping)
        self._on_mutation()
        return mapping

    def _sequence_orders(self, seq) -> list[int]:
        """The stored orders of ``seq``, as its file writes them (each format defines it)."""
        raise NotImplementedError

    def _sequence_fields(self, seq) -> dict:
        """What ``diff`` compares of one sequence."""
        return dataclasses.asdict(seq) | {'order_list_raw': self._sequence_orders(seq)}

    def _diff_fields(self) -> dict:
        fields = super()._diff_fields()
        fields.pop('sequences', None)
        fields['sequences'] = [self._sequence_fields(seq) for seq in self.sequences]
        fields['current_sequence'] = self.current_sequence
        return fields
