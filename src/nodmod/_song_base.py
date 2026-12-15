"""What the mixins of :class:`~nodmod.Song` see of it when type checked."""

from typing import TYPE_CHECKING, Callable, Iterator

if TYPE_CHECKING:
    from abc import ABC

    from ._effect_helpers import _EffectHelpersMixin
    from .song import Song
    from .types import Note, Pattern, Sample
    from .views import CellView, PlaybackRowView

    class _SongBase(_EffectHelpersMixin, ABC):
        """Song's other bases, and the attributes and methods of Song that one of its mixins (``_SongQueryMixin``,
        ``_SongTimingMixin``, ``_SongEditMixin``, ``_SongSamplesMixin``) uses and another part defines. At run
        time the mixins derive from ``object``; Song composes them."""

        # What every format provides (see Song).
        artist: str
        songname: str
        patterns: list[Pattern]
        pattern_seq: list[int]
        n_channels: int
        default_speed: int
        default_tempo: float
        get_sample: Callable[..., Sample]

        def get_note(self, sequence_idx: int, row: int, channel: int, *, resolved: bool = True) -> Note: ...
        def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]: ...

        # The raw order list (S3M, IT, MPTM, ...): its markers (_SongEditMixin) and the list itself, which
        # _SongQueryMixin and _SongEditMixin both assign.
        _ORDER_SKIP: int
        _ORDER_END: int
        order_list_raw: list[int]

        # Song's module I/O and cell-model core (song.py).
        @property
        def file_extension(self) -> str: ...
        def _note_bounds_for(self, note, lowest: int, highest: int) -> tuple[int, int]: ...
        def _note_index_bounds(self) -> tuple[int, int]: ...
        def _canonical_note(self, period: object) -> str: ...
        def _canonical_effect(self, effect: str) -> str: ...
        def _check_cell_instrument(self, instrument_idx: int) -> None: ...
        def _get_sequence_pattern(self, sequence_idx: int): ...
        def _check_same_format(self, src: 'Song', method: str) -> None: ...
        def _preserved_effect(self, effect: str) -> str: ...

        # The mixins' own, used by the others.
        def _on_mutation(self) -> None: ...
        def _sequence_changed(self) -> None: ...
        @staticmethod
        def _make_cell_view(
            *,
            sequence_idx: int | None,
            pattern_idx: int,
            row: int,
            channel: int,
            note,
        ) -> CellView: ...
        def iter_playback_rows(
            self,
            *,
            profile: str | None = None,
            exact: bool = True,
            max_steps: int = 250_000,
            include_cells: bool = False,
            resolved: bool = True,
        ) -> Iterator[PlaybackRowView]: ...
        def _orders_text(self) -> str: ...
else:
    _SongBase = object
