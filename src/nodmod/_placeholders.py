"""Placeholder patterns: the patterns a loader adds for orders naming patterns the file lacks.

:class:`_PlaceholderPatterns` subclasses ``Song``; :mod:`nodmod.song` re-exports it.
"""
from typing import TYPE_CHECKING

from . import playback as _playback
from .song import Song

if TYPE_CHECKING:
    from .types import Pattern

__all__: list[str] = []


class _PlaceholderPatterns(Song):
    """A song whose loader can add placeholder patterns (S3M family, DIGI, OKT, IMF, STP, AMS).

    A placeholder stands for a pattern the file lacks (an order naming a pattern
    past those stored): blank and flagged ``_unstored``, it is skipped by playback
    and not saved. Written into, it is a pattern of the song's own from then on:
    saved and played even once cleared again. Resized to another row count (or
    given another value of its own, such as a 669 speed or break row) it is one
    too, through ``_own_pattern``: a resize to the rows it has changes nothing.
    A copy of one (duplicate_pattern, insert_pattern, copy_pattern_from) is a
    new pattern of the song's own too.
    The placeholders are collected from the pattern flags when the pattern list
    changes, so edits of songs without placeholders scan nothing.
    """

    # (the pattern list, its length, its placeholders still blank): collected again when the list changes.
    _placeholder_scan: tuple | None = None

    @staticmethod
    def _is_placeholder(pat: 'Pattern') -> bool:
        return getattr(pat, '_unstored', False)

    def _own_pattern(self, pat: 'Pattern') -> None:
        """Make a placeholder a pattern of the song's own."""
        setattr(pat, '_unstored', False)

    def _stored_pattern_count(self) -> int:
        """Number of patterns to store: all but trailing placeholders still blank.

        When the order list names patterns past the ones a file stores, the
        loader adds blank placeholder patterns so they can be edited. Players
        skip those orders, so a placeholder counts as unstored (skipped by
        playback, not saved) until something is written into it (it stays a
        pattern of the song's own once cleared again), or until a pattern is
        stored after it: the file then has to store it too, and players play it
        as an empty pattern (S3M: of 64 rows).
        """
        count = len(self.patterns)
        while count and getattr(self.patterns[count - 1], '_unstored', False) and \
                _playback.is_blank(self.patterns[count - 1]):
            count -= 1
        return count

    def _on_mutation(self) -> None:
        patterns = getattr(self, 'patterns', None)
        if patterns is not None:
            scan = self._placeholder_scan
            if scan is None or scan[0] is not patterns or scan[1] != len(patterns):
                blank = [pat for pat in patterns if self._is_placeholder(pat)]
            else:
                blank = scan[2]
            if blank:
                for pat in blank:
                    if not _playback.is_blank(pat):
                        self._own_pattern(pat)
                blank = [pat for pat in blank if self._is_placeholder(pat)]
            self._placeholder_scan = (patterns, len(patterns), blank)
        super()._on_mutation()

    def _check_copied_pattern(self, pat: 'Pattern', src_pattern_idx: int) -> None:
        super()._check_copied_pattern(pat, src_pattern_idx)
        self._own_pattern(pat)

    def insert_pattern(self, sequence_idx: int, after: bool = True) -> int:
        new_idx = super().insert_pattern(sequence_idx, after)
        self._own_pattern(self.patterns[new_idx])
        return new_idx

    def duplicate_pattern(self, sequence_idx: int) -> int:
        new_idx = super().duplicate_pattern(sequence_idx)
        self._own_pattern(self.patterns[new_idx])
        return new_idx
