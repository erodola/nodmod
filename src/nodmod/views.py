"""Immutable read-only view types for song, cell, and sample inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    'CellView',
    'RowView',
    'PlaybackRowView',
    'EffectView',
    'SampleView',
    'SongView',
    'SongDifference',
]


@dataclass(frozen=True)
class CellView:
    """Read-only snapshot of one note cell in sequence context."""

    sequence_idx: int | None   # None for a played row after the end marker (reachable_only=True)
    pattern_idx: int
    row: int
    channel: int
    instrument_idx: int
    period: str
    effect: str
    vol_cmd: str | None = None
    vol_val: int | None = None
    volume: int | None = None
    effect2: str | None = None   # the second effect column (ULT, IMF, DBM, MDL, AMS); None in formats without one
    effect3: str | None = None   # the third and fourth effect columns (AMS); None in other formats
    effect4: str | None = None


@dataclass(frozen=True)
class RowView:
    """Read-only snapshot of one pattern row in sequence context."""

    sequence_idx: int | None   # None for a played row after the end marker (reachable_only=True)
    pattern_idx: int
    row: int
    cells: tuple[CellView, ...]


@dataclass(frozen=True)
class PlaybackRowView:
    """Read-only snapshot of one playback-visited row with timing metadata.

    ``cells`` holds the row's cells when ``iter_playback_rows(include_cells=True)``
    asked for them (one ``CellView`` per channel), and is empty otherwise.
    """

    visit_idx: int
    sequence_idx: int | None   # None for orders after the end marker, reached only by a jump
    pattern_idx: int
    row: int
    start_sec: float
    end_sec: float
    speed: int
    tempo: float               # fractional in some formats (e.g. MPTM, AMS, SoundFX)
    cells: tuple[CellView, ...] = ()


@dataclass(frozen=True)
class EffectView:
    """Read-only snapshot of one effect cell and optional decoded payload."""

    sequence_idx: int
    pattern_idx: int
    row: int
    channel: int
    raw: str
    command: str | None
    arg: int | None
    x: int | None
    y: int | None
    extended_cmd: str | None
    name: str | None = None
    value: int | None = None
    column: str = 'effect'      # 'effect2' ('effect3', 'effect4'): the cell's other effect columns


@dataclass(frozen=True)
class SampleView:
    """Read-only snapshot of one sample slot.

    For formats with instruments (XM), ``instrument_idx`` and ``instrument_sample_idx``
    are the 1-based instrument/sample pair used by ``get_sample()``. ``sample_idx``
    remains the flattened 1-based index across instruments for backward compatibility.
    """

    sample_idx: int
    name: str
    length: int
    finetune: int
    volume: int
    loop_start: int
    loop_length: int
    instrument_idx: int | None = None
    instrument_sample_idx: int | None = None


@dataclass(frozen=True)
class SongView:
    """Read-only snapshot of song-level metadata, with the same field names for every format.

    ``default_speed`` / ``default_tempo``: what the song starts with (for MOD, from
    the first row's ``Fxx``). ``restart_position``: the order a finished song
    plays again from (MOD, XM and 669, as players read it; ``None`` in S3M and IT, which have none).
    ``tracker``: the program that wrote the file, as the file says, or ``''``.
    ``n_samples`` / ``n_instruments``: stored samples with sample data, and stored
    instruments (``0`` in MOD and S3M, which have none). ``n_used_samples`` /
    ``n_used_instruments``: those the order list plays (``get_used_samples()``).
    """

    format: str
    songname: str
    artist: str
    sequence: tuple[int, ...]
    n_patterns: int
    n_channels: int
    default_speed: int = 6
    default_tempo: float = 125   # fractional in some formats (e.g. SoundFX, Soundtracker Pro II)
    restart_position: int | None = None
    tracker: str = ''
    n_samples: int = 0
    n_instruments: int = 0
    n_used_samples: int = 0
    n_used_instruments: int = 0


@dataclass(frozen=True)
class SongDifference:
    """One difference between two songs, from :meth:`Song.diff`.

    ``section`` is where it is, and ``index`` which item there:

    - ``'song'``: a song field (title, speed, order list, channel settings...); ``index`` is ``()``.
    - ``'pattern'``: a pattern's shape, or a pattern only one song has; ``index`` is ``(pattern,)``.
    - ``'cell'``: one cell; ``index`` is ``(pattern, channel, row)``, all 0-based.
    - ``'instrument'``: ``index`` is ``(instrument,)``, 1-based as in the rest of the API.
    - ``'sample'``: ``index`` is ``(sample,)``, 1-based; XM: ``(instrument, sample)``, as XM samples belong to instruments.

    ``field`` names what differs, such as ``'effect'``, ``'volume_envelope.nodes[2].tick'``
    or ``'present'`` (an item that only one song has). ``a`` and ``b`` are the
    two values. Sample data is not copied: a different length gives
    ``'waveform.length'``, otherwise the first differing frame, ``'waveform[i]'``.
    """

    section: str
    index: tuple[int, ...]
    field: str
    a: Any
    b: Any

    def __str__(self) -> str:
        names = {
            'pattern': ('pattern',),
            'cell': ('pattern', 'channel', 'row'),
            'instrument': ('instrument',),
            'sample': ('sample',) if len(self.index) == 1 else ('instrument', 'sample'),
        }.get(self.section, ())
        where = ', '.join(f"{name} {value}" for name, value in zip(names, self.index))
        place = f"{self.section} ({where})" if where else self.section
        return f"{place} {self.field}: {self.a!r} != {self.b!r}"
