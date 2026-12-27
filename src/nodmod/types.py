"""
Data types for tracker music formats (MOD, XM, etc.)

This module contains all the data classes used across different tracker formats:
- Pattern, Note, MODNote, XMNote: musical content
- Sample: audio waveform data
- Instrument, EnvelopePoint: XM instrument containers and envelopes
- ITNote, ITSample, ITEnvelope, ITInstrument: Impulse Tracker types
- FilePath, BinaryReader, BinaryWriter, FileSource, FileTarget: what file arguments take
"""

import array
import copy
import operator
import os
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Mapping, Protocol, TypeAlias, Union

from .views import CellView


def _plain_int(value: Any) -> Any:
    """``value`` as an ``int`` when it stands for one (a numpy integer, a 0-d integer array); else unchanged."""
    if value.__class__ is int or isinstance(value, bool) or not hasattr(type(value), '__index__'):
        return value
    try:
        return operator.index(value)
    except TypeError:
        return value

__all__ = [
    'Pattern', 'Sample', 'XMSample', 'S3MSample', 'ITSample', 'EnvelopePoint', 'Instrument',
    'ITEnvelope', 'ITInstrument', 'Note', 'MODNote', 'XMNote', 'S3MNote', 'ITNote',
    'FilePath', 'BinaryReader', 'BinaryWriter', 'FileSource', 'FileTarget',
]


# What file arguments take (#185, #227). Loading, probing and saving modules and samples take a
# path or a binary file object; any object with ``read()`` (``write()`` to save) is taken for a
# file object, as at runtime, so these are protocols rather than ``typing.BinaryIO``: that and
# ``IO[bytes]`` refuse ``gzip.GzipFile`` and readers of one's own, which nodmod reads.

class BinaryReader(Protocol):
    """A readable binary file object: an open file (``'rb'``), ``io.BytesIO``, a ``zipfile`` member,
    a ``gzip`` file, an HTTP body, or any object whose ``read()`` returns all the bytes left.
    A text stream does not match (its ``read()`` returns ``str``)."""

    def read(self) -> bytes | bytearray | memoryview:
        """All the bytes left (nodmod calls it with no arguments)."""
        ...


class BinaryWriter(Protocol):
    """A writable binary file object: any object whose ``write()`` takes ``bytes``. A text
    stream does not match (its ``write()`` takes ``str``)."""

    def write(self, data: bytes, /) -> object:
        """Write ``data``. One that returns how many bytes it took (a raw stream) gets the rest in more calls."""
        ...


FilePath: TypeAlias = Union[str, bytes, os.PathLike[str], os.PathLike[bytes]]
"""A path: ``str``, ``bytes`` or ``os.PathLike`` (``pathlib.Path``). A file descriptor number is not one."""

FileSource: TypeAlias = Union[FilePath, BinaryReader]
"""What loading and probing read: a :data:`FilePath` or a :class:`BinaryReader`."""

FileTarget: TypeAlias = Union[FilePath, BinaryWriter]
"""What saving writes to: a :data:`FilePath` or a :class:`BinaryWriter`."""


class Note:
    """
    A note is a sample that is played at a specific pitch (period), possibly with envelopes.
    Every note can be modified by effects.
    This base class is used for MOD files.

    A cell holds its fields only (``instrument_idx``, ``period``, ``effect``,
    and those its format's cell class adds): other attributes cannot be set on it.
    """

    __slots__ = ('instrument_idx', 'period', 'effect')
    # Every field of the cell, in the order diff() lists them. Each cell class lists its own.
    _FIELDS: ClassVar[tuple[str, ...]] = ('instrument_idx', 'period', 'effect')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = ''):
        """Create a basic tracker note with sample/instrument, pitch, and effect."""

        # note that for mod files, instrument and sample are synonymous
        self.instrument_idx = instrument_idx

        self.period = period
        self.effect = effect

    # Copies. The fields hold strings and integers, so a copy shares nothing that can change:
    # a deep copy is a copy. Each cell class with fields of its own makes its copies.
    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect)

    def __deepcopy__(self, memo: dict):
        return self.__copy__()

    def _fields(self) -> dict[str, Any]:
        """The cell's fields by name, in the order of ``_FIELDS``."""
        return {name: getattr(self, name) for name in self._FIELDS}

    def __getstate__(self) -> dict[str, Any]:
        return self._fields()

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Pickled cells hold their fields by name (nodmod 1.2.1 and earlier pickled the cell's
        # ``__dict__``, the same names). Fields a pickle lacks take their defaults; other names are dropped.
        fields = type(self)()._fields()
        fields.update((name, value) for name, value in state.items() if name in fields)
        for name, value in fields.items():
            setattr(self, name, value)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        """The cell as a :class:`CellView` (see ``Song.iter_cells``); each cell class adds its own fields."""
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect)

    def __repr__(self):
        """Return a compact tracker-style textual representation of the note."""
        s = ''
        if self.period == '':
            s += '--- '
        else:
            s += self.period + ' '
        if self.instrument_idx == 0:
            s += '-- '
        else:
            s += f"{self.instrument_idx:02d}" + ' '
        if self.effect == '':
            s += '---'
        else:
            s += self.effect
        return s
    
    def is_empty(self) -> bool:
        """Return True if the note contains no pitch, instrument, or effect."""
        return self.instrument_idx == 0 and self.period == '' and self.effect == ''


# MOD-specific alias for clarity (MOD notes are identical to the base Note).
MODNote = Note


def _volume_view(volume: Any) -> int | None:
    """A volume column as views show it: None for none (a negative value)."""
    return volume if isinstance(volume, int) and volume >= 0 else None


def _volume_column_view(vol_cmd: Any, vol_val: Any) -> tuple[str | None, int | None]:
    """An XM / IT volume column as views show it, ``(vol_cmd, vol_val)``: None for none."""
    return (None if vol_cmd == '' else vol_cmd), _volume_view(vol_val)


class XMNote(Note):
    """
    Extended note class for XM files.
    XM notes have an additional volume column with its own command and value.
    
    Volume column commands:
        'v' - Set volume (0-64)
        'd' - Volume slide down
        'c' - Volume slide up  
        'b' - Fine volume slide down
        'a' - Fine volume slide up
        'u' - Vibrato speed
        'h' - Vibrato depth
        'p' - Set panning position
        'l' - Panning slide left
        'r' - Panning slide right
        'g' - Tone portamento
    """

    __slots__ = ('vol_cmd', 'vol_val')
    _FIELDS = ('instrument_idx', 'period', 'effect', 'vol_cmd', 'vol_val')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '',
                 vol_cmd: str = '', vol_val: int = -1):
        """Create an XM note with an optional volume-column command.

        XM stores note effects in two places: the main effect column and the
        dedicated volume column. ``vol_cmd`` should be one of the supported XM
        volume commands such as ``'v'`` or ``'p'``; ``vol_val`` stores the
        command parameter and defaults to ``-1`` when no volume-column data is set.

        :param instrument_idx: 1-based instrument index, or 0 for none.
        :param period: Note text such as ``C-5`` or ``off``.
        :param effect: Main effect-column text.
        :param vol_cmd: XM volume-column command, or ``''`` for none.
        :param vol_val: XM volume-column value, or ``-1`` for none.
        """
        # Set directly rather than through Note.__init__: patterns create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.effect = effect
        # XM-specific: volume column command and value
        # vol_cmd is a single character (v, d, c, b, a, u, h, p, l, r, g) or empty
        # Volume and panning use 0-64, other commands use 0-15 and -1 means no volume data.
        self.vol_cmd = vol_cmd
        self.vol_val = vol_val

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.vol_cmd, self.vol_val)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        *_volume_column_view(self.vol_cmd, self.vol_val))

    def __repr__(self):
        """Return a compact textual representation including the XM volume column."""
        s = ''
        # Period
        if self.period == '':
            s += '--- '
        elif self.period == 'off':
            s += '=== '
        else:
            s += self.period + ' '
        # Instrument
        if self.instrument_idx == 0:
            s += '-- '
        else:
            s += f"{self.instrument_idx:02d} "
        # Volume column
        if self.vol_cmd == '':
            s += '-- '
        else:
            s += f"{self.vol_cmd}{self.vol_val:02d} " if self.vol_val >= 0 else '-- '
        # Effect
        if self.effect == '':
            s += '---'
        else:
            s += self.effect
        return s
    
    def is_empty(self) -> bool:
        """Return True if the XM note has no note, instrument, volume, or effect data."""
        return self.instrument_idx == 0 and self.period == '' and \
               self.effect == '' and self.vol_cmd == ''


class _StoredPitch(Note):
    """Keep an exceptional file value until the cell's pitch is assigned.

    Only the two subclasses for these cells need the extra slot. The value
    follows the cell through copies and moves, outside the displayed fields.
    """

    __slots__ = ()
    _raw_pitch: int

    def __setattr__(self, name: str, value: Any) -> None:
        if name == 'period':
            object.__setattr__(self, '_raw_pitch', 0)
        object.__setattr__(self, name, value)

    def __copy__(self):
        copied = super().__copy__()
        copied._raw_pitch = self._raw_pitch
        return copied

    def __getstate__(self) -> dict[str, Any]:
        return {**self._fields(), '_raw_pitch': self._raw_pitch}

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._raw_pitch = state['_raw_pitch']

    def is_empty(self) -> bool:
        return not self._raw_pitch and super().is_empty()


class _SoundtrackerNote(_StoredPitch):
    __slots__ = ('_raw_pitch',)


class _PackedXMNote(_StoredPitch, XMNote):
    __slots__ = ('_raw_pitch',)


class S3MNote(Note):
    """
    Note class for S3M files.
    S3M notes add a simple volume column without XM's extra volume commands.
    """

    __slots__ = ('volume',)
    _FIELDS = ('instrument_idx', 'period', 'effect', 'volume')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', volume: int = -1):
        """Create an S3M note with an optional 0-64 volume-column value.

        S3M has a simple numeric volume column rather than XM's extra volume
        command language. A negative value indicates that the volume column is empty.

        :param instrument_idx: 1-based sample index, or 0 for none.
        :param period: Note text such as ``C-5`` or ``off``.
        :param effect: Main effect-column text.
        :param volume: Volume-column value in ``0..64``, or ``-1`` for none.
        """
        # Set directly rather than through Note.__init__: patterns create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.effect = effect
        self.volume = volume

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.volume)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        volume=_volume_view(self.volume))

    def __repr__(self):
        """Return a compact textual representation including the S3M volume column."""
        s = ''
        if self.period == '':
            s += '--- '
        elif self.period == 'off':
            s += '=== '
        else:
            s += self.period + ' '
        if self.instrument_idx == 0:
            s += '-- '
        else:
            s += f"{self.instrument_idx:02d} "
        if self.volume < 0:
            s += '-- '
        else:
            s += f"v{self.volume:02d} "
        if self.effect == '':
            s += '---'
        else:
            s += self.effect
        return s

    def is_empty(self) -> bool:
        """Return True if the S3M note has no note, instrument, volume, or effect data."""
        return self.instrument_idx == 0 and self.period == '' and self.effect == '' and self.volume < 0



class ITNote(Note):
    """
    Note class for Impulse Tracker (IT) files.

    ``period`` is a note such as ``C-5`` (IT notes span ``C-0`` to ``B-9``),
    ``''`` for no note, or one of the special values ``'off'`` (note off),
    ``'cut'`` (note cut) and ``'fade'`` (note fade).

    The volume column uses ``vol_cmd``/``vol_val`` like :class:`XMNote`, with the
    usual one-letter names of the IT volume commands:

        'v' - Set volume (0-64)
        'p' - Set panning (0-64)
        'a' - Fine volume slide up (0-9)
        'b' - Fine volume slide down (0-9)
        'c' - Volume slide up (0-9)
        'd' - Volume slide down (0-9)
        'e' - Pitch slide down (0-9)
        'f' - Pitch slide up (0-9)
        'g' - Tone portamento (0-9)
        'h' - Vibrato depth (0-9)
        'o' - Extended sample offset (0-9)
    """

    SPECIAL_PERIODS = frozenset({'off', 'cut', 'fade'})

    __slots__ = ('vol_cmd', 'vol_val')
    _FIELDS = ('instrument_idx', 'period', 'effect', 'vol_cmd', 'vol_val')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '',
                 vol_cmd: str = '', vol_val: int = -1):
        """Create an IT note.

        :param instrument_idx: 1-based instrument (or sample, in sample mode) index, or 0 for none.
        :param period: Note text such as ``C-5``, or ``'off'``, ``'cut'``, ``'fade'``, ``''``.
        :param effect: Main effect-column text such as ``A06``.
        :param vol_cmd: IT volume-column command letter, or ``''`` for none.
        :param vol_val: Volume-column value, or ``-1`` for none.
        """
        # Set directly rather than through Note.__init__: patterns create many cells.
        self.instrument_idx = instrument_idx
        self.period = period
        self.effect = effect
        self.vol_cmd = vol_cmd
        self.vol_val = vol_val

    def __copy__(self):
        return type(self)(self.instrument_idx, self.period, self.effect, self.vol_cmd, self.vol_val)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        *_volume_column_view(self.vol_cmd, self.vol_val))

    def __repr__(self):
        """Return a compact textual representation including the IT volume column."""
        special = {'': '--- ', 'off': '=== ', 'cut': '^^^ ', 'fade': '~~~ '}
        s = special.get(self.period, self.period + ' ')
        s += '-- ' if self.instrument_idx == 0 else f"{self.instrument_idx:02d} "
        if self.vol_cmd == '' or self.vol_val < 0:
            s += '--- '
        else:
            s += f"{self.vol_cmd}{self.vol_val:02d} "
        s += '---' if self.effect == '' else self.effect
        return s

    def is_empty(self) -> bool:
        """Return True if the IT note has no note, instrument, volume, or effect data."""
        return self.instrument_idx == 0 and self.period == '' and self.effect == '' and self.vol_cmd == ''


class Pattern:
    """
    A pattern is a page of notes, and is part of a song.
    It is made of a number of channels of same length; each channel stores a note per row.
    """

    def __init__(self, n_rows: int, n_channels: int, note_class: type | None = None):
        """Create a pattern grid of empty cells.

        :param note_class: The class of the cells (``Note`` by default; ``XMNote``,
            ``S3MNote`` or ``ITNote`` for those formats).
        """
        self.n_rows = n_rows
        self.n_channels = n_channels
        self._note_class = note_class or Note

        # use it as data[channel][row]
        self._data = [[self._note_class() for _ in range(n_rows)] for _ in range(n_channels)]

    if TYPE_CHECKING:
        _cells: Mapping[int, Mapping[int, Note]]   # for type checkers only: see below
        _unstored: bool
        _digi_raw: tuple[bytes, int, list[list[tuple[str, int, str]]]]

    # A loaded pattern can keep only its stored cells, ``_cells = {channel: {row: note}}``
    # (rows in increasing order), and build the grid of ``data`` when it is first used.
    # Scans (song lengths, used samples) read the stored cells and never build it.

    @classmethod
    def _from_cells(cls, n_rows: int, n_channels: int, note_class: type,
                    cells: Mapping[int, Mapping[int, Note]]) -> 'Pattern':
        """A pattern holding ``cells`` (channel -> row -> note, rows in increasing order); other cells are empty."""
        pat = cls.__new__(cls)
        pat.n_rows = n_rows
        pat.n_channels = n_channels
        pat._note_class = note_class
        pat._cells = cells
        return pat

    @property
    def data(self) -> list[list[Note]]:
        """The cells, as ``data[channel][row]``."""
        if '_cells' in self.__dict__:
            self._build_grid()
        return self._data

    @data.setter
    def data(self, value: list[list[Note]]) -> None:
        self.__dict__.pop('_cells', None)
        self.__dict__.pop('_row_index', None)
        self._data = value

    def __setstate__(self, state: dict) -> None:
        if 'data' in state:                 # pickled by nodmod 1.1.1 or earlier
            state['_data'] = state.pop('data')
        state.setdefault('_note_class', Note)
        self.__dict__.update(state)

    def _build_grid(self) -> None:
        cells = self.__dict__.pop('_cells')
        self.__dict__.pop('_row_index', None)
        new = self._note_class
        grid = [[new() for _ in range(self.n_rows)] for _ in range(self.n_channels)]
        for channel, rows in cells.items():
            if channel < self.n_channels:
                column = grid[channel]
                for row, note in rows.items():
                    if row < self.n_rows:
                        column[row] = note
        self._data = grid

    def _stored_cells(self) -> Mapping[int, Mapping[int, Note]] | None:
        """``{channel: {row: note}}`` while the grid is not built (rows in increasing order), else None."""
        return self.__dict__.get('_cells')

    def _cells_by_channel(self) -> list[tuple[int, int, Note]]:
        """``(channel, row, note)`` channel by channel, rows in order: every cell of the grid, or while
        it is not built only the stored cells (the others are empty). Does not build the grid."""
        cells = self.__dict__.get('_cells')
        if cells is None:
            return [(channel, row, note) for channel, column in enumerate(self._data) for row, note in enumerate(column)]
        n_rows = self.n_rows
        return [(channel, row, note) for channel in sorted(cells) if channel < self.n_channels
                for row, note in cells[channel].items() if row < n_rows]

    def _cells_by_row(self, every_cell: bool = True) -> list[tuple[int, int, Note]]:
        """``(row, channel, note)`` row by row, channels in order. Does not build the grid: while it is not
        built, the stored cells only, or with ``every_cell`` every cell (the cells not stored share one
        empty note, which must not be changed)."""
        rows = self._rows_of_cells()
        if rows is None:
            columns = [self._data[channel] for channel in range(self.n_channels)]
            return [(row, channel, column[row]) for row in range(self.n_rows) for channel, column in enumerate(columns)]
        if not every_cell:
            return [(row, channel, note) for row, cells in enumerate(rows) for channel, note in cells]
        empty = self._note_class()
        result = []
        for row, cells in enumerate(rows):
            notes = [empty] * self.n_channels
            for channel, note in cells:
                notes[channel] = note
            result += [(row, channel, note) for channel, note in enumerate(notes)]
        return result

    def _cell_texts(self) -> list[list[str]]:
        """The text of every cell, ``texts[row][channel]``, without building the grid."""
        if '_cells' not in self.__dict__:
            data = self._data
            return [[str(data[channel][row]) for channel in range(self.n_channels)] for row in range(self.n_rows)]
        empty = str(self._note_class())
        texts = [[empty] * self.n_channels for _ in range(self.n_rows)]
        for channel, row, note in self._cells_by_channel():
            texts[row][channel] = str(note)
        return texts

    def _build_grid_for_edit(self) -> None:
        """Build the grid before cells are changed in place: a pattern kept as stored cells counts as
        unchanged (saving can write its stored bytes as they are)."""
        if '_cells' in self.__dict__:
            self._build_grid()

    def __deepcopy__(self, memo: dict) -> 'Pattern':
        # Cells are copied directly (see Note.__copy__) rather than one by one through copy.deepcopy.
        new = Pattern.__new__(type(self))
        memo[id(self)] = new
        for name, value in self.__dict__.items():
            if name == '_data':
                value = [[note.__copy__() for note in column] for column in value]
            elif name == '_cells':
                value = {channel: {row: note.__copy__() for row, note in rows.items()}
                         for channel, rows in value.items()}
            elif name == '_row_index':
                continue                    # rebuilt from the copied cells when needed
            else:
                value = copy.deepcopy(value, memo)
            new.__dict__[name] = value
        return new

    def _rows_of_cells(self) -> list[list[tuple[int, Note]]] | None:
        """For each row, its stored ``(channel, note)`` pairs in channel order, while the grid is not built."""
        cells = self.__dict__.get('_cells')
        if cells is None:
            return None
        index = self.__dict__.get('_row_index')
        if index is None:
            index = [[] for _ in range(self.n_rows)]
            for channel in sorted(cells):
                if channel < self.n_channels:
                    for row, note in cells[channel].items():
                        if row < self.n_rows:
                            index[row].append((channel, note))
            self._row_index = index
        return index

    def __len__(self) -> int:
        """Return the number of rows in the pattern."""
        return self.n_rows

    def __repr__(self):
        """Render the pattern as tracker-style text, one row per line."""
        return ''.join('| '.join(f"{text} " for text in texts) + '\n' for texts in self._cell_texts())


def normalize_loop_type(loop_type: int | str) -> int:
    """Normalize a loop type name or constant to 0/1/2."""
    names = {
        'none': Sample.LOOP_NONE,
        'forward': Sample.LOOP_FORWARD,
        'pingpong': Sample.LOOP_PINGPONG,
        'bidi': Sample.LOOP_PINGPONG,
    }
    if isinstance(loop_type, str):
        key = loop_type.lower()
        if key not in names:
            raise ValueError(f"Invalid loop_type {loop_type!r} (expected one of {list(names)}).")
        return names[key]
    if (isinstance(loop_type, bool) or not hasattr(type(loop_type), '__index__')   # not a bool, a float, ...
            or loop_type not in (Sample.LOOP_NONE, Sample.LOOP_FORWARD, Sample.LOOP_PINGPONG)):
        raise ValueError(f"Invalid loop_type {loop_type!r} (expected 0, 1, or 2).")
    return operator.index(loop_type)


class Sample:
    """
    A sample is a digitized soundwave plus some additional attributes.
    This base class is used for MOD files where samples are referenced directly by notes.
    """

    # Loop type constants (shared with XMSample)
    LOOP_NONE = 0
    LOOP_FORWARD = 1
    LOOP_PINGPONG = 2

    if TYPE_CHECKING:
        _mtm_finetune: int
        _mtm_attribute: int
        _mtm_length: int
        _mtm_loop: tuple[int, int, int, int]

    def __init__(self):
        """Create an empty sample with MOD-compatible defaults."""
        self.name = ""

        # MOD sample attributes
        self.finetune = 0      # 0-15 (MOD uses 4-bit unsigned finetune)
        self.volume = 64       # 0-64
        self.repeat_point = 0  # Loop start (in samples)
        self.repeat_len = 0    # Loop length (in samples, 0 or 1 = no loop)

        # Waveform data: signed 8-bit samples (MOD is always 8-bit)
        self.waveform = array.array('b')

        # Tells which sample pitch corresponds to true G (Sol).
        self.tune = ''
    
    @property
    def length(self) -> int:
        """Return sample length in samples (not bytes)."""
        return self._frame_count()

    # Sample data a loader has not decoded yet is decoded when first read: the
    # loader stores ``_pending = (decode, args, frames)``, where ``decode(*args)``
    # returns the channels. Scanning songs (lengths, used samples) then never
    # pays for decoding audio it does not look at.
    @property
    def waveform(self) -> array.array:
        """The PCM data (the left channel of a stereo sample)."""
        if '_pending' in self.__dict__:
            self._decode_pending()
        return self._waveform

    @waveform.setter
    def waveform(self, value) -> None:
        if '_pending' in self.__dict__:
            self._decode_pending()  # keep any other channel as loaded
        self._waveform = value

    def _decode_pending(self) -> None:
        decode, args, _ = self.__dict__.pop('_pending')
        self._waveform = decode(*args)[0]

    def to_numpy(self, *, normalized: bool = True, dtype=None, right: bool = False):
        """The sample data as a new 1-D NumPy array (needs NumPy).

        Floats in ``[-1.0, 1.0)`` by default (``float32``; values divided by 128
        or 32768), or with ``normalized=False`` the integers as ``int8`` /
        ``int16``. ``right=True`` gives the right channel of a stereo XM, IT, MPTM,
        S3M or MED sample. To write data back, use the song's ``set_sample_pcm``, which
        takes NumPy arrays (see :mod:`nodmod.pcm`).
        """
        from .pcm import pcm_to_numpy
        data = self.waveform
        if right:
            right_data = getattr(self, 'waveform_right', None)
            if right_data is None or not getattr(self, 'is_stereo', True):    # (a mono sample's stale right channel: #310)
                raise ValueError("This sample is mono; it has no right channel.")
            data = right_data
        return pcm_to_numpy(data, normalized=normalized, dtype=dtype)

    def _frame_count(self) -> int:
        """The number of frames, without decoding data that is still pending."""
        pending = self.__dict__.get('_pending')
        return pending[2] if pending is not None else len(self.waveform)

    def validate_loop(self) -> None:
        """Validate loop metadata against waveform bounds.

        Validation is strict and canonical:

        - loop start/length must be non-negative
        - empty waveforms must have loop metadata disabled (`0,0`)
        - loop start must be inside waveform bounds for active loops
        - loop end must not exceed waveform length
        - loop lengths `<= 1` are considered disabled and must be canonicalized
          to `repeat_point=0`, `repeat_len=0`
        """
        start = int(self.repeat_point)
        length = int(self.repeat_len)
        n = len(self.waveform)

        if start < 0:
            raise ValueError(f"Loop start {start} cannot be negative.")
        if length < 0:
            raise ValueError(f"Loop length {length} cannot be negative.")

        if n == 0:
            if start != 0 or length != 0:
                raise ValueError(
                    "Empty waveform requires loop metadata to be disabled "
                    "(repeat_point=0, repeat_len=0)."
                )
            return

        if length <= 1:
            if start != 0 or length != 0:
                raise ValueError(
                    "Loop length <= 1 is treated as no loop; "
                    "use repeat_point=0 and repeat_len=0."
                )
            return

        if start >= n:
            raise ValueError(f"Loop start {start} is outside sample length {n}.")
        if start + length > n:
            raise ValueError(f"Loop end {start + length} exceeds sample length {n}.")

    def sanitize_loop(self, *, mode: str = "coerce") -> None:
        """Normalize loop metadata to safe in-bounds values.

        Supported modes:

        - `coerce` (default): clamp and disable invalid loops according to
          nodmod's MOD-compatible safety rules.
        """
        if mode != "coerce":
            raise ValueError(f"Invalid sanitize mode {mode!r} (expected 'coerce').")

        start = int(self.repeat_point)
        length = int(self.repeat_len)
        n = len(self.waveform)

        start = max(0, start)
        length = max(0, length)

        if n == 0:
            self.repeat_point = 0
            self.repeat_len = 0
            return

        if start >= n:
            self.repeat_point = 0
            self.repeat_len = 0
            return

        max_len = n - start
        if length > max_len:
            length = max_len

        if length <= 1:
            self.repeat_point = 0
            self.repeat_len = 0
            return

        self.repeat_point = start
        self.repeat_len = length


class _PlanarSample(Sample):
    """Lazy PCM with an optional second channel."""

    is_stereo = False
    _waveform_right: 'array.array[int] | None' = None

    @property
    def waveform_right(self) -> 'array.array[int] | None':
        """The right channel of a stereo sample, or ``None``."""
        if '_pending' in self.__dict__:
            self._decode_pending()
        return self._waveform_right

    @waveform_right.setter
    def waveform_right(self, value: 'array.array[int] | None') -> None:
        if '_pending' in self.__dict__:
            self._decode_pending()
        self._waveform_right = value

    def _decode_pending(self) -> None:
        decode, args, _ = self.__dict__.pop('_pending')
        channels = decode(*args)
        self._waveform = channels[0]
        if len(channels) > 1:
            self._waveform_right = channels[1]


class XMSample(_PlanarSample):
    """
    Extended sample class for XM files.
    XM samples have additional attributes: panning, relative note, 16-bit support,
    and a different finetune range.
    """

    def __init__(self) -> None:
        """Create an XM sample with panning, relative-note, and loop metadata."""
        super().__init__()
        
        # Override finetune semantics: XM uses signed -128 to +127 (±127 = one half-tone)
        self.finetune = 0
        
        # XM-specific attributes
        self.loop_type = Sample.LOOP_NONE  # 0=none, 1=forward, 2=ping-pong
        self.panning = 128       # 0-255 (128 = center)
        self.relative_note = 0   # Signed: -96 to +95; 0 with finetune 0: C-5 (FT2's C-4) plays at 8363 Hz
        self.is_16bit = False    # True for 16-bit samples
        
        # Internal: reserved byte for byte-perfect round-trip (users can ignore, default 0 is correct)
        self._reserved: int = 0
        self.is_stereo = False
        self._type_extra: int = 0  # Unmodelled bits of the sample type byte
        self._loop_bytes: tuple[int, int, int] | None = None

    if TYPE_CHECKING:
        _pending: tuple[Callable[..., list[array.array[int]]], tuple[tuple[bytes, ...], int, bool], int]

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Recover the two delta streams from pre-1.3.4 stereo pickles."""
        self.__dict__.update(state)
        if 'is_stereo' in state or not state.get('_type_extra', 0) & 0x20:
            return
        from .xmsong import XMSong, _decode_xm_sample
        self.is_stereo = True
        self._type_extra &= ~0x20
        width = 2 if self.is_16bit else 1
        if '_pending' in state:
            raw, length, _ = state['_pending'][1]
        else:
            raw = XMSong._encode_delta_samples(self._waveform, self.is_16bit)
            length = len(raw)
        frames = length // (2 * width)
        size = frames * width
        planes = raw[:size], raw[size:2 * size]
        self.__dict__['_pending'] = (_decode_xm_sample, (planes, size, self.is_16bit), frames)
        if self.repeat_point % 2 or self.repeat_len % 2:
            self._loop_bytes = 2 * width, self.repeat_point * width, self.repeat_len * width
        self.repeat_point //= 2
        self.repeat_len //= 2

    def _loop_byte_fields(self) -> tuple[int, int]:
        """Loop start and length as stored, retaining partial frames until edited."""
        width = (2 if self.is_16bit else 1) * self.n_channels
        start, length = self.repeat_point * width, self.repeat_len * width
        stored = getattr(self, '_loop_bytes', None)
        if stored is not None and stored[0] == width:
            if stored[1] // width == self.repeat_point:
                start = stored[1]
            if stored[2] // width == self.repeat_len:
                length = stored[2]
        return start, length

    @property
    def n_channels(self) -> int:
        """One channel for mono, two for stereo. Length and loop points count frames."""
        return 2 if self.is_stereo else 1


class S3MSample(Sample):
    """
    Sample class for S3M instruments: PCM samples (``instrument_type`` 1) and
    Adlib (OPL2 FM) instruments (``instrument_type`` 2 for melody, 3-7 for drums).

    An Adlib instrument has no waveform: its sound is ``opl_registers``, the 12
    OPL2 register bytes Scream Tracker stores (modulator and carrier settings,
    feedback / connection); ``volume`` and ``c2spd`` work as for PCM samples.

    A stereo S3M sample (``is_stereo``) has its left channel in ``waveform`` and
    its right one in ``waveform_right``, of the same length; ``waveform_right``
    is ``None`` for mono samples. Only S3M stores stereo samples; STM, STX, 669,
    PTM, FAR and ULT samples are mono.
    """

    def __init__(self) -> None:
        """Create an S3M PCM sample/instrument record with serialization metadata."""
        super().__init__()
        self.instrument_type = 0
        self.filename = ""
        self.c2spd = 8363
        self.pack = 0
        self.flags = 0
        self.is_16bit = False
        self.is_stereo = False
        self.waveform_right: array.array | None = None   # a stereo sample's right channel
        # Instrument-header byte 29 ("dsk" in old docs), preserved as-is.
        self.dsk = 0
        self.sample_offset = 0
        self._internal: bytes = b'\x00' * 12
        self._signature = "SCRS"
        self.opl_registers = b''   # Adlib instruments: the 12 OPL2 register bytes

    def __getstate__(self) -> dict[str, Any]:
        """Detach borrowed PCM buffers when copying or pickling the sample."""
        state = vars(self).copy()
        for name in ('_waveform', 'waveform_right'):
            if isinstance(state.get(name), memoryview):
                state[name] = bytearray(state[name])
        return state

    @property
    def is_adlib(self) -> bool:
        """True for an Adlib (OPL2 FM) instrument, which has no waveform."""
        return 2 <= self.instrument_type <= 7

    def _frame_count(self) -> int:
        """The number of frames: 16-bit data given as bytes holds 2 bytes a frame (#314; an odd last byte is
        not counted here, and is refused on save)."""
        data = None if self.__dict__.get('_pending') is not None else self.waveform   # (pending data stays so)
        if isinstance(data, (bytes, bytearray, memoryview)):
            size = data.nbytes if isinstance(data, memoryview) else len(data)
            return size // 2 if self.is_16bit else size
        return super()._frame_count()

    @property
    def _reserved_byte(self) -> int:
        """Backward-compatible alias for the S3M instrument-header dsk byte."""
        return self.dsk

    @_reserved_byte.setter
    def _reserved_byte(self, value: int) -> None:
        self.dsk = int(value) & 0xFF



_ITDecodeArgs = tuple[bytes, int, int, int, bool, int, int]


class ITSample(_PlanarSample):
    """
    Sample class for Impulse Tracker (IT) files.

    ``waveform`` holds the PCM data (``array('b')`` for 8-bit, ``array('h')``
    for 16-bit). For stereo samples ``waveform`` is the left channel and
    ``waveform_right`` the right channel (``None`` for mono samples).

    For stereo set ``is_stereo=True`` with equally long ``waveform`` and
    ``waveform_right`` arrays. Set ``is_16bit=True`` for typecode 'h' or
    ``False`` for 'b' on both channels.

    The regular loop uses ``repeat_point``/``repeat_len`` plus ``loop_type``;
    the sustain loop uses ``sustain_loop_start``/``sustain_loop_len`` plus
    ``sustain_loop_type``. Loop points are kept even when the loop is disabled.
    """

    if TYPE_CHECKING:
        _it_filename_raw: bytes
        _it_name_raw: bytes
        _pending: tuple[Callable[..., list[array.array[int]]], _ITDecodeArgs, int]

    _compressed_source: tuple[_ITDecodeArgs, bytes] | None = None

    def _decode_pending(self) -> None:
        from ._it_load import _decompress_it_sample
        decode, args, _ = self._pending
        super()._decode_pending()
        if decode is _decompress_it_sample:
            # Keep the immutable source shared across samples and copies. The arrays themselves
            # are writable (even through a memoryview), so check their contents again on save.
            self._compressed_source = args, self._pcm_digest()

    def _pcm_digest(self) -> bytes:
        from hashlib import sha256
        digest = sha256(self.waveform)
        if self.waveform_right is not None:
            digest.update(self.waveform_right)
        return digest.digest()

    def __init__(self) -> None:
        """Create an empty IT sample with IT default settings."""
        super().__init__()
        self.filename = ""
        self.global_volume = 64       # 0-64
        self.volume = 64              # default volume, 0-64
        self.panning = 32             # default panning, 0-64 (only applied when use_panning)
        self._stored_panning: int | None = None   # a panning past 64 the file stores (saved again while unchanged)
        self.use_panning = False
        self.c5speed = 8363           # playback rate of C-5, in Hz
        self.loop_type = Sample.LOOP_NONE
        self.sustain_loop_start = 0
        self.sustain_loop_len = 0
        self.sustain_loop_type = Sample.LOOP_NONE
        self.vibrato_speed = 0
        self.vibrato_depth = 0
        self.vibrato_rate = 0
        self.vibrato_type = 0         # 0=sine, 1=ramp down, 2=square, 3=random
        self.is_16bit = False
        self.is_stereo = False
        self.waveform_right: array.array | None = None
        # An FM (OPL) instrument, an OpenMPT extension: its 12-byte patch, kept as stored (it has no PCM); None for PCM samples.
        # Setting PCM data (set_sample_pcm, replace_sample with audio) clears it.
        self.opl_patch: bytes | None = None
        # How the sample was stored in the loaded file; save(compress_samples='preserve') reads it.
        self.was_compressed = False
        self._flags: int = 0          # raw IT sample flags byte as loaded
        self._cvt: int = 0            # raw IT convert byte as loaded

    def __setstate__(self, state: dict) -> None:
        # Pickled before 1.3.1, which had no ``_stored_panning``: a panning past 64 is one the file stored
        # (a load keeps 0-127), saved again while unchanged.
        if '_stored_panning' not in state:
            panning = state.get('panning')
            state = {**state, '_stored_panning': panning if isinstance(panning, int) and panning > 64 else None}
        self.__dict__.update(state)

    @property
    def has_data(self) -> bool:
        """Return True if the sample slot holds PCM data, or an FM (OPL) patch."""
        return self._frame_count() > 0 or getattr(self, 'opl_patch', None) is not None


class ITEnvelope:
    """An IT instrument envelope (volume, panning, or pitch/filter).

    ``nodes`` is a list of ``(tick, value)`` pairs (at most 25). Volume values
    are ``0..64``; panning and pitch values are signed ``-32..32``.
    Loop and sustain-loop bounds are node indices.
    """

    MAX_NODES = 25

    def __init__(self) -> None:
        """Create an empty, disabled envelope."""
        self.enabled = False
        self.loop = False
        self.sustain_loop = False
        self.carry = False
        self.filter = False          # pitch envelope only: acts as a filter envelope
        self.nodes: list[tuple[int, int]] = []
        self.loop_start = 0
        self.loop_end = 0
        self.sustain_start = 0
        self.sustain_end = 0
        self._flags_extra: int = 0   # unknown flag bits as loaded
        self._reserved: int = 0      # trailing reserved byte as loaded

    def __repr__(self) -> str:
        """Return a short summary of the envelope."""
        state = 'on' if self.enabled else 'off'
        return f"ITEnvelope({state}, {len(self.nodes)} nodes)"


class ITInstrument:
    """An Impulse Tracker instrument.

    ``keyboard`` maps each of the 120 notes (index 0 = ``C-0``) to a
    ``(note, sample_idx)`` pair: the note actually played (``0..119``) and the
    1-based sample index (``0`` = no sample).
    """

    _openmpt: Any = None    # (where its OpenMPT properties are stored, see _openmpt_ext: they go where it goes)

    if TYPE_CHECKING:
        _it_filename_raw: bytes
        _it_name_raw: bytes

    def __init__(self) -> None:
        """Create an empty IT instrument with IT default settings."""
        self.name = ""
        self.filename = ""
        self.new_note_action = 0          # 0=cut, 1=continue, 2=note off, 3=note fade
        self.duplicate_check_type = 0     # 0=off, 1=note, 2=sample, 3=instrument
        self.duplicate_check_action = 0   # 0=cut, 1=note off, 2=note fade
        self.fadeout = 0
        self.pitch_pan_separation = 0     # signed, -32..32
        self.pitch_pan_center = 60        # note index (C-5)
        self.global_volume = 128          # 0-128
        self.panning = 32                 # 0-64 (only applied when use_panning)
        self._stored_panning: int | None = None   # a panning past 64 the file stores (saved again while unchanged)
        self.use_panning = False
        self.random_volume = 0            # 0-100 (percent)
        self.random_panning = 0           # 0-64
        self.filter_cutoff = 0            # 0-127
        self.use_filter_cutoff = False
        self.filter_resonance = 0         # 0-127
        self.use_filter_resonance = False
        self.midi_channel = 0
        self.midi_program = 0xFF
        self.midi_bank = 0xFFFF
        self.keyboard: list[tuple[int, int]] = [(note, 0) for note in range(120)]
        self.volume_envelope = ITEnvelope()
        self.panning_envelope = ITEnvelope()
        self.pitch_envelope = ITEnvelope()
        # Internal fields kept as loaded (users can ignore these).
        self._tracker_version: int = 0
        self._num_samples: int = 0
        self._old_format: bool = False    # loaded from an IT 1.x (cmwt < 0x200) instrument
        self._padding: bytes = b'\x00' * 4  # trailing bytes (OpenMPT stores extension data here)

    def __setstate__(self, state: dict) -> None:
        # Pickled before 1.3.1, which had no ``_stored_panning``: a panning past 64 is one the file stored
        # (a load keeps 0-127), saved again while unchanged.
        if '_stored_panning' not in state:
            panning = state.get('panning')
            state = {**state, '_stored_panning': panning if isinstance(panning, int) and panning > 64 else None}
        self.__dict__.update(state)

    def get_sample_for_note(self, note_idx: int) -> int:
        """Return the 1-based sample index mapped to a note index (0 = none)."""
        if note_idx < 0 or note_idx >= 120:
            raise IndexError(f"Invalid note index {note_idx} (expected 0-119).")
        return self.keyboard[note_idx][1]

    def __repr__(self) -> str:
        """Return a short summary of the instrument."""
        return f"ITInstrument(name={self.name!r})"


class EnvelopePoint:
    """A single point in a volume or panning envelope."""
    def __init__(self, frame: int = 0, value: int = 0):
        """Create an envelope point at the given frame and value."""
        self.frame = frame  # X-coordinate (0-65535, but FT2 only supports 0-255)
        self.value = value  # Y-coordinate (0-64)

    def __repr__(self) -> str:
        return f"EnvelopePoint(frame={self.frame}, value={self.value})"


class Instrument:
    """
    An instrument is a container for samples, used in XM files.
    
    In MOD files, there is no concept of instruments - notes reference samples directly.
    In XM files, notes reference instruments, and each instrument can contain:

      - 0 samples (stub instrument, often used just for storing a name/comment)
      - 1 sample (simple instrument)
      - Multiple samples (e.g., different samples for different note ranges)
    
    The instrument also contains envelope and other playback settings.
    """

    # (envelope point counts stored past 12, with the points loaded: written back while those stay; #324)
    if TYPE_CHECKING:
        _envelope_bytes: tuple[bytes, bytes]
        _reserved_tail: bytes

    _envelope_counts: tuple[int, tuple[tuple[int, int], ...], int, tuple[tuple[int, int], ...]] | None = None
    _openmpt: Any = None    # (where its OpenMPT properties are stored, see _openmpt_ext: they go where it goes)

    def __init__(self) -> None:
        """Create an empty XM instrument with default envelopes and playback settings."""
        self.name = ""
        
        # --- Internal fields for byte-perfect round-trip (users can ignore these) ---
        # Instrument type byte: officially "always 0", default 0 is correct for new instruments
        self._type: int = 0
        # Original header size: 0 means "use standard size" (29 for empty, 263 for non-empty)
        self._header_size: int = 0
        
        # List of Sample objects belonging to this instrument
        self.samples: list[XMSample] = []
        
        # Internal 0-based sample_map: which sample slot to use for each note index 0-95.
        # Public APIs expose 1-based sample indices and convert at the boundary.
        # If empty, there is no public sample map configured yet.
        self.sample_map: list[int] = []
        
        # Volume envelope
        self.volume_envelope: list[EnvelopePoint] = []
        self.volume_sustain_point: int = 0
        self.volume_loop_start: int = 0
        self.volume_loop_end: int = 0
        self.volume_type: int = 0  # bit 0: On, bit 1: Sustain, bit 2: Loop
        
        # Panning envelope
        self.panning_envelope: list[EnvelopePoint] = []
        self.panning_sustain_point: int = 0
        self.panning_loop_start: int = 0
        self.panning_loop_end: int = 0
        self.panning_type: int = 0  # bit 0: On, bit 1: Sustain, bit 2: Loop
        
        # Vibrato settings (auto-vibrato applied to all notes in this instrument)
        self.vibrato_type: int = 0
        self.vibrato_sweep: int = 0
        self.vibrato_depth: int = 0
        self.vibrato_rate: int = 0
        
        # Volume fadeout (0-65535, applied after note release)
        self.volume_fadeout: int = 0

    @property
    def n_samples(self) -> int:
        """Return the number of samples in this instrument."""
        return len(self.samples)
    
    def is_empty(self) -> bool:
        """Return True if this instrument has no samples (stub instrument)."""
        return len(self.samples) == 0

    def set_sample_map(self, map96: list[int]):
        """
        Set the public 96-entry note-to-sample map using 1-based sample indices.

        The map is indexed by note number ``0..95`` (``C-1`` through ``B-8``).
        Values passed to this method are public 1-based sample indices; the
        instrument converts them internally to XM's stored 0-based representation.

        :param map96: A 96-entry list of 1-based sample indices.
        """
        if len(map96) != 96:
            raise ValueError(f"Sample map must have 96 entries (got {len(map96)}).")
        n_samples = len(self.samples)
        if n_samples == 0:
            # No samples: keep an empty map
            self.sample_map = []
            return
        for v in map96:
            if v < 1 or v > n_samples:
                raise IndexError(f"Invalid sample index {v} (expected 1-{n_samples}).")
        # Store as the internal 0-based sample_map representation.
        self.sample_map = [_plain_int(v) - 1 for v in map96]

    def get_sample_map(self) -> list[int]:
        """
        Return the public 96-entry note-to-sample map using 1-based sample indices.

        :return: A 96-entry list of 1-based sample indices, or an empty list if no map is configured.
        """
        if not self.sample_map:
            return []
        return [v + 1 for v in self.sample_map]

    @staticmethod
    def _note_str_to_idx(note: str | int) -> int:
        """Convert a note name or numeric note index into a 0-based note index."""
        from .song import Song

        return Song.note_to_index(note)

    def clear_sample_map(self) -> None:
        """Clear the public note-to-sample mapping for the instrument."""
        self.sample_map = []

    def set_sample_for_note(self, note: str | int, sample_idx: int):
        """
        Set the sample mapped to one note in the instrument.

        ``note`` may be either a tracker note string such as ``C-4`` or a raw
        note index in ``0..95``. ``sample_idx`` uses the public 1-based sample numbering.

        :param note: Note string or numeric note index.
        :param sample_idx: 1-based sample index within this instrument.
        """
        note_idx = self._note_str_to_idx(note)
        if note_idx < 0 or note_idx >= 96:
            raise IndexError(f"Invalid note index {note} (expected 0-95).")
        n_samples = len(self.samples)
        if n_samples == 0:
            raise ValueError("Instrument has no samples.")
        if sample_idx < 1 or sample_idx > n_samples:
            raise IndexError(f"Invalid sample index {sample_idx} (expected 1-{n_samples}).")
        if not self.sample_map or len(self.sample_map) != 96:
            self.sample_map = [0] * 96
        self.sample_map[note_idx] = sample_idx - 1

    def _normalize_envelope_points(self, points: list[EnvelopePoint | tuple[int, int]]) -> list[EnvelopePoint]:
        """Convert mixed envelope-point input into copied EnvelopePoint instances."""
        norm: list[EnvelopePoint] = []
        for p in points:
            if isinstance(p, EnvelopePoint):
                norm.append(EnvelopePoint(_plain_int(p.frame), _plain_int(p.value)))
            else:
                frame, value = p
                norm.append(EnvelopePoint(_plain_int(frame), _plain_int(value)))
        return norm

    def set_volume_envelope(
        self,
        points: list[EnvelopePoint | tuple[int, int]],
        sustain: int | None = None,
        loop: tuple[int, int] | None = None,
        enabled: bool = True,
        sustain_enabled: bool | None = None,
        loop_enabled: bool | None = None,
        raw_type: int | None = None,
    ):
        """Set the volume envelope points and control flags.

        The convenience arguments ``enabled``, ``sustain_enabled``, and
        ``loop_enabled`` are used to derive the XM envelope type bits unless
        ``raw_type`` is provided explicitly, in which case the raw bitfield wins.

        :param points: Envelope points as ``EnvelopePoint`` objects or ``(frame, value)`` tuples.
        :param sustain: Sustain-point index, or ``None`` for no sustain point.
        :param loop: Optional ``(start, end)`` loop-point indices.
        :param enabled: Whether the envelope should be marked enabled.
        :param sustain_enabled: Explicit sustain-flag override.
        :param loop_enabled: Explicit loop-flag override.
        :param raw_type: Optional raw XM envelope-type bitfield.
        """
        self._set_envelope('volume', points, sustain, loop, enabled, sustain_enabled, loop_enabled, raw_type)

    def set_panning_envelope(
        self,
        points: list[EnvelopePoint | tuple[int, int]],
        sustain: int | None = None,
        loop: tuple[int, int] | None = None,
        enabled: bool = True,
        sustain_enabled: bool | None = None,
        loop_enabled: bool | None = None,
        raw_type: int | None = None,
    ):
        """Set the panning envelope points and control flags.

        The convenience arguments ``enabled``, ``sustain_enabled``, and
        ``loop_enabled`` are used to derive the XM envelope type bits unless
        ``raw_type`` is provided explicitly, in which case the raw bitfield wins.

        :param points: Envelope points as ``EnvelopePoint`` objects or ``(frame, value)`` tuples.
        :param sustain: Sustain-point index, or ``None`` for no sustain point.
        :param loop: Optional ``(start, end)`` loop-point indices.
        :param enabled: Whether the envelope should be marked enabled.
        :param sustain_enabled: Explicit sustain-flag override.
        :param loop_enabled: Explicit loop-flag override.
        :param raw_type: Optional raw XM envelope-type bitfield.
        """
        self._set_envelope('panning', points, sustain, loop, enabled, sustain_enabled, loop_enabled, raw_type)

    def _set_envelope(self, kind: str, points: list[EnvelopePoint | tuple[int, int]], sustain: int | None,
                      loop: tuple[int, int] | None, enabled: bool, sustain_enabled: bool | None,
                      loop_enabled: bool | None, raw_type: int | None) -> None:
        """Check and store one envelope (see :meth:`set_volume_envelope`); nothing changes on an error."""
        from . import _envelope
        if isinstance(sustain, bool):  # True would silently mean point 1
            raise TypeError(f"sustain takes a point index, not {sustain!r}.")
        nodes = _envelope.validate_nodes(list(points), fmt='XM', kind=kind, values=(0, 64), max_points=12,
                                         max_tick=0xFFFF, equal_ticks=True)
        _envelope.refuse_marks_without_points(nodes, sustain, loop)
        sustain_point = 0 if sustain is None else _envelope.point_index(sustain, len(nodes), "sustain")
        loop_points = (0, 0) if loop is None else _envelope.point_range(loop, len(nodes), "loop")
        if raw_type is not None and (not _envelope._is_int(raw_type) or not 0 <= raw_type <= 0xFF):
            raise ValueError(f"Invalid raw envelope type {raw_type!r} (expected 0-255).")
        if sustain_enabled is None:
            sustain_enabled = sustain is not None
        if loop_enabled is None:
            loop_enabled = loop is not None
        if raw_type is not None:
            env_type = int(raw_type)
        else:
            env_type = (0x01 if enabled and nodes else 0) | (0x02 if sustain_enabled else 0) | (0x04 if loop_enabled else 0)
        setattr(self, f"{kind}_envelope", [EnvelopePoint(tick, value) for tick, value in nodes])
        setattr(self, f"{kind}_sustain_point", sustain_point)
        setattr(self, f"{kind}_loop_start", loop_points[0])
        setattr(self, f"{kind}_loop_end", loop_points[1])
        setattr(self, f"{kind}_type", env_type)

    def _validate_envelope(self, points: list[EnvelopePoint], sustain: int, loop_start: int, loop_end: int, name: str) -> None:
        """Validate one XM envelope against point-count and index constraints."""
        if len(points) > 12:
            raise ValueError(f"{name} envelope has {len(points)} points (XM supports up to 12).")
        last_frame = -1
        for p in points:
            if p.frame < 0:
                raise ValueError(f"{name} envelope frame {p.frame} is negative.")
            if p.value < 0 or p.value > 64:
                raise ValueError(f"{name} envelope value {p.value} out of range (0-64).")
            if p.frame < last_frame:
                raise ValueError(f"{name} envelope frames must be non-decreasing.")
            last_frame = p.frame
        if points:
            max_idx = len(points) - 1
            if sustain < 0 or sustain > max_idx:
                raise ValueError(f"{name} sustain point {sustain} out of range (0-{max_idx}).")
            if loop_start < 0 or loop_start > max_idx or loop_end < 0 or loop_end > max_idx:
                raise ValueError(f"{name} loop points out of range (0-{max_idx}).")
            if loop_start > loop_end:
                raise ValueError(f"{name} loop start {loop_start} greater than loop end {loop_end}.")

    def validate_volume_envelope(self) -> None:
        """Validate the instrument's volume envelope configuration."""
        self._validate_envelope(self.volume_envelope, self.volume_sustain_point, self.volume_loop_start, self.volume_loop_end, "volume")

    def validate_panning_envelope(self) -> None:
        """Validate the instrument's panning envelope configuration."""
        self._validate_envelope(self.panning_envelope, self.panning_sustain_point, self.panning_loop_start, self.panning_loop_end, "panning")

    def validate_envelopes(self) -> None:
        """Validate both instrument envelopes."""
        self.validate_volume_envelope()
        self.validate_panning_envelope()
