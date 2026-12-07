"""Immutable read-only view types for song, cell, and sample inspection."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    'CellView',
    'RowView',
    'PlaybackRowView',
    'EffectView',
    'SampleView',
    'SongView',
]


@dataclass(frozen=True)
class CellView:
    """Read-only snapshot of one note cell in sequence context."""

    sequence_idx: int
    pattern_idx: int
    row: int
    channel: int
    instrument_idx: int
    period: str
    effect: str
    vol_cmd: str | None = None
    vol_val: int | None = None
    volume: int | None = None


@dataclass(frozen=True)
class RowView:
    """Read-only snapshot of one pattern row in sequence context."""

    sequence_idx: int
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
    sequence_idx: int
    pattern_idx: int
    row: int
    start_sec: float
    end_sec: float
    speed: int
    tempo: int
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


@dataclass(frozen=True)
class SampleView:
    """Read-only snapshot of one sample slot."""

    sample_idx: int
    name: str
    length: int
    finetune: int
    volume: int
    loop_start: int
    loop_length: int


@dataclass(frozen=True)
class SongView:
    """Read-only snapshot of song-level metadata, with the same field names for every format.

    ``default_speed`` / ``default_tempo``: what the song starts with (for MOD, from
    the first row's ``Fxx``). ``restart_position``: the order a finished song
    plays again from (MOD and XM, as players read it; ``None`` in S3M and IT, which have none).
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
    default_tempo: int = 125
    restart_position: int | None = None
    tracker: str = ''
    n_samples: int = 0
    n_instruments: int = 0
    n_used_samples: int = 0
    n_used_instruments: int = 0
