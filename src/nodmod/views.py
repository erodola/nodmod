"""Immutable read-only view types for song, cell, and sample inspection."""

from __future__ import annotations

from dataclasses import MISSING, FrozenInstanceError, dataclass, field as _field, fields
from typing import Any, TypeVar

__all__ = [
    'CellView',
    'RowView',
    'PlaybackRowView',
    'NoteEvent',
    'EffectView',
    'SampleView',
    'SongView',
    'SongDifference',
    'MusicalDifference',
    'LoopInfo',
    'SubsongInfo',
]


_View = TypeVar('_View', bound=type)


def _set_view_state(self, state) -> None:
    """Unpickle a view: its field values in order, or a dict of them (pickled by nodmod 1.2.1 and
    earlier, whose views had no ``__slots__``). Fields such a state lacks (added to the view since:
    a dict's missing names, the last fields past the values in order) take their defaults, and names
    that are not fields are dropped, as for cells (#255, #280)."""
    if not isinstance(state, dict):
        state = {field.name: value for field, value in zip(fields(self), state)}
    for field in fields(self):
        if field.name in state:
            value = state[field.name]
        elif field.default is not MISSING:
            value = field.default
        elif field.default_factory is not MISSING:
            value = field.default_factory()
        else:
            continue                               # a field without a default: none to give it
        object.__setattr__(self, field.name, value)


def _refuse_setattr(self, name: str, value: Any) -> None:
    raise FrozenInstanceError(f"cannot assign to field {name!r}")


def _refuse_delattr(self, name: str) -> None:
    raise FrozenInstanceError(f"cannot delete field {name!r}")


def _view(cls: _View) -> _View:
    """Finish a view class, a frozen dataclass with ``__slots__``.

    It also unpickles the views of nodmod 1.2.1, and setting or deleting any attribute raises
    ``FrozenInstanceError``, as it did before the views had slots (with slots, the dataclass's own
    check raises ``TypeError`` for names that are not fields, and for any name on Python 3.10).
    """
    setattr(cls, '__setstate__', _set_view_state)
    setattr(cls, '__setattr__', _refuse_setattr)
    setattr(cls, '__delattr__', _refuse_delattr)
    return cls


@_view
@dataclass(frozen=True, slots=True)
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
    effect2: str | None = None   # the second effect column (ULT, IMF, DBM, MDL, AMS, MED); None in formats without one
    effect3: str | None = None   # the third and fourth effect columns (AMS, MED); None in other formats
    effect4: str | None = None


@_view
@dataclass(frozen=True, slots=True)
class RowView:
    """Read-only snapshot of one pattern row in sequence context."""

    sequence_idx: int | None   # None for a played row after the end marker (reachable_only=True)
    pattern_idx: int
    row: int
    cells: tuple[CellView, ...]


@_view
@dataclass(frozen=True, slots=True)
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


    @property
    def start_seconds(self) -> float:
        return self.start_sec

    @property
    def end_seconds(self) -> float:
        return self.end_sec


@_view
@dataclass(frozen=True, slots=True)
class NoteEvent:
    """One note as played, from :meth:`Song.iter_note_events`: when it starts and ends, and what it is.

    - ``channel``: the 0-based channel that struck it.
    - ``start_sec``, ``end_sec``: seconds from the start of playback, as in :class:`PlaybackRowView`.
      ``end_sec`` is when the note can no longer be heard.
    - ``period``: the triggered pitch in the format's octaves. A retrigger
      can inherit this pitch from an earlier row even if its own cell has no note.
    - ``midi_note``: the pitch that sounds, as a MIDI note number, or None outside 0-127. 60 (middle C) is the note
      that plays a sample at 8363 Hz, whatever the format calls it: ``C-5`` in MOD, XM, IT, ...; ``C-4`` in S3M,
      FAR, PTM, ULT, MDL, AMS, DSM, GDM, AMF, PSM, DTM, GTK and GT2, and
      ``C-2`` in STM and STX. The instrument's note map, its relative note (XM, AMS)
      and transposes (OctaMED) are added; sample rates and finetunes, which tune the sample, are not.
    - ``instrument_idx``, ``sample_idx``: what plays it, 1-based, as ``get_sample()`` takes them: in formats whose
      cells name samples both are that sample's number; in IT and MPTM ``sample_idx`` is the song's sample the
      instrument maps the note to; in XM, IMF, MDL and AMS the sample within the instrument; in DBM both are the
      instrument's. ``sample_idx`` is None for a sound that is no stored sample (MIDI, OctaMED's synthetic ones).
    - ``volume``: what it starts at, 0-64 in every format: the sample's volume, or the one the note's row sets in
      the volume column or with a set-volume command, or the channel's when neither is given. Slides, envelopes,
      tremolo, and global, channel, instrument and mixing volumes are not included. 0 for a note struck silent
      and raised later.
    - ``end_reason``: ``'retrigger'`` (another note, or a retrigger command, takes the channel), ``'note_off'``
      (released, then faded out or ended by its envelope), ``'note_cut'`` (a cut note or command),
      ``'note_fade'`` (faded out otherwise), ``'sample_end'`` (a sample that does not loop ended),
      ``'volume_zero'`` (its volume or envelope went to 0 and stayed there) or ``'song_end'``.
    - ``order_idx``, ``pattern_idx``, ``row``: the row that struck it. ``order_idx`` is a position in the order
      list as the file stores it, markers included (S3M, IT and others have them), which is what ``start_order``
      takes; without markers it is the position in ``pattern_seq``.
    - ``sequence_idx``: the editable position in the played sequence, or None
      for a hidden order. Select that sequence before editing. A retrigger's
      row can sound a pitch inherited from an earlier row.
    """

    channel: int
    start_sec: float
    end_sec: float
    period: str
    midi_note: int | None
    instrument_idx: int
    sample_idx: int | None
    volume: int
    end_reason: str
    order_idx: int
    pattern_idx: int
    row: int
    sequence_idx: int | None = _field(default=None, compare=False)

    @property
    def start_seconds(self) -> float:
        return self.start_sec

    @property
    def end_seconds(self) -> float:
        return self.end_sec


@_view
@dataclass(frozen=True, slots=True)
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


@_view
@dataclass(frozen=True, slots=True)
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


@_view
@dataclass(frozen=True, slots=True)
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


@_view
@dataclass(frozen=True, slots=True)
class MusicalDifference:
    """A playback difference at a zero-based visit and its start time in the first song.

    Extra rows use the time of the song that still has rows. ``detail``
    identifies the differing field, and ``a`` and ``b`` give its two values.
    """

    visit_idx: int
    time_sec: float
    kind: str
    detail: str
    a: Any
    b: Any

    @property
    def time_seconds(self) -> float:
        """Row start in seconds."""
        return self.time_sec


@_view
@dataclass(frozen=True, slots=True)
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


@_view
@dataclass(frozen=True, slots=True)
class LoopInfo:
    """Where a song or subsong loops, from :meth:`Song.get_loop_info() <nodmod.Song.get_loop_info>`.

    Orders are positions in the stored order list, which ``Bxx`` jumps count, not indices in ``pattern_seq``
    (see ``get_loop_info``). The ``loop_*`` orders and rows are None for a song that does not loop, whose
    ``intro_sec`` is all of it.
    """

    loops: bool
    termination_reason: str      # 'backward_jump' or 'order_wrap' (it loops); 'order_end' (a subsong ending with the
    #                              order list), 'halt' (a stop command) or 'empty' (it plays nothing)
    total_sec: float             # intro_sec + loop_sec, exactly; get_song_duration() for the song itself
    intro_sec: float
    loop_sec: float
    loop_start_order: int | None
    loop_start_row: int | None
    loop_end_order: int | None   # the last row played before it loops
    loop_end_row: int | None

    @property
    def total_seconds(self) -> float:
        return self.total_sec

    @property
    def intro_seconds(self) -> float:
        return self.intro_sec

    @property
    def loop_seconds(self) -> float:
        return self.loop_sec


@_view
@dataclass(frozen=True, slots=True)
class SubsongInfo:
    """A song or hidden subsong, from :meth:`Song.discover_subsongs() <nodmod.Song.discover_subsongs>`.

    Orders are positions in the stored order list, which ``Bxx`` jumps count, not indices in ``pattern_seq``
    (see :meth:`Song.get_loop_info() <nodmod.Song.get_loop_info>`).
    """

    start_order: int
    sequence_idx: int | None         # the sequence it is in (MPTM, DBM); None in the other formats
    visited_orders: tuple[int, ...]  # the orders it plays, as first reached
    duration_sec: float              # intro_sec + loop_sec, exactly
    loops: bool
    loop_order: int | None           # the row the loop starts at; None if it does not loop
    loop_row: int | None
    intro_sec: float
    loop_sec: float
    termination_reason: str          # as in LoopInfo

    @property
    def duration_seconds(self) -> float:
        return self.duration_sec

    @property
    def intro_seconds(self) -> float:
        return self.intro_sec

    @property
    def loop_seconds(self) -> float:
        return self.loop_sec
