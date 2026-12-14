"""
Abstract base class for tracker song formats.

The Song class defines the common interface for all tracker formats (MOD, XM, etc.).
Format-specific implementations are in modsong.py, xmsong.py, etc.
"""

import array
import bisect
import copy
import dataclasses
import functools
import io
import numbers
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, TypeVar
from difflib import SequenceMatcher

from .effects import EffectInfo, _unnamed_effect_command, decode_effect
from . import effects as _effects
from . import playback as _playback
from .playback import TimingSetup, simulate
from .types import FileSource, FileTarget, Sample   # file types quoted below, so the docs show their names
from .pcm import _integer_width, as_pcm, pcm_to_floats
from . import scaling as _scaling
from . import _diff
from . import _module_io
from ._effect_helpers import _EffectHelpersMixin
from .views import CellView, EffectView, PlaybackRowView, RowView, SampleView, SongDifference, SongView

if TYPE_CHECKING:
    from types import FrameType

    from .types import Note, Pattern

__all__ = ['Song']


@functools.lru_cache(maxsize=8192)
def _parse_effect(effect: str, upper: bool) -> tuple[str, int] | None:
    """``'F06'`` -> ``('F', 6)`` (see Song._timing_effect); cached, as songs repeat the same few effects."""
    try:
        return (effect[0].upper() if upper else effect[0]), int(effect[1:], 16)
    except ValueError:
        return None

ORDER_SKIP_MARKER = 0xFE  # S3M/IT "+++": an order entry that is skipped when playing
ORDER_END_MARKER = 0xFF   # S3M/IT "---": the end of the song


def _rebuild_order_list(raw: list[int], seq: list[int], skip: int = ORDER_SKIP_MARKER,
                        end_marker: int = ORDER_END_MARKER) -> list[int]:
    """Return the S3M/IT order list to store for the order list ``seq``.

    ``raw`` is the order list as loaded, with ``+++`` and ``---`` entries, and
    ``seq`` the song's ``pattern_seq`` (its played entries, possibly edited).
    The edit is applied to ``raw``: ``+++`` entries stay before the order they
    preceded (a removed order's ``+++`` moves to the next one), and the entries
    after the first ``---`` (IT subsongs, unused orders) are kept as they are
    (like played orders, they may name patterns the song does not have; players
    skip those). ``Bxx`` jumps count ``+++`` entries, so keeping them keeps the
    jumps on target.
    """
    end = raw.index(end_marker) if end_marker in raw else len(raw)
    head, tail = raw[:end], raw[end:]
    old = [order for order in head if order != skip]
    if old == list(seq):
        return list(raw)
    # skips[i]: the +++ entries before old[i]; skips[-1]: those after the last order.
    skips: list[list[int]] = [[]]
    for order in head:
        if order == skip:
            skips[-1].append(order)
        else:
            skips.append([])
    new_skips: list[list[int]] = [[] for _ in range(len(seq) + 1)]
    carried: list[int] = []  # +++ entries of removed orders, waiting for the next kept one
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, list(seq), autojunk=False).get_opcodes():
        for k in range(i2 - i1):
            carried += skips[i1 + k]
            if j1 + k < j2:  # old[i1+k] is kept (or replaced) at seq[j1+k]
                new_skips[j1 + k] += carried
                carried = []
    new_skips[-1] += carried + skips[-1]
    out: list[int] = []
    for before, order in zip(new_skips, seq):
        out += before + [order]
    out += new_skips[-1]
    return out + tail


# Samples up to this many frames keep their stored length even when the file ends early.
_MAX_TRUNCATED_SAMPLE_FRAMES = 0x40000

# The zeros one load may add for samples the end of the file cuts short, past the file's own size (see _Padding).
_PADDING_SLACK = 1 << 20
# The sample data one load may read again (see _Padding.repeat): this many times the file's size, plus the slack.
_REPEAT_FACTOR = 4
_REPEAT_SLACK = 1 << 20

_HEX_DIGITS = frozenset('0123456789ABCDEF')


def _repeats_too_large(size: int) -> str:
    return (f"Damaged module: its samples read the same stored data again (data pointers that repeat or overlap, "
            f"or many samples naming one stored sample), more than {_REPEAT_FACTOR} times the file's {size} bytes "
            f"plus 1 MiB in all.")


class _Padding:
    """What one load may add to a module's own bytes for its samples. A loader makes one per file and
    passes it on for each sample, so that a small damaged or crafted file cannot make loading (and reading
    the waveforms) take much more memory than its size:

    - the zeros for the parts of samples the end of the file cuts off (:meth:`take`, through
      ``_frames_to_load``): as many bytes as the file has, plus ``_PADDING_SLACK`` (1 MiB);
    - the samples that read stored data another sample reads too (:meth:`claim`, :meth:`repeat`): sample
      headers whose data pointers repeat or overlap, or many samples naming one stored sample. Each such
      sample decodes a waveform of its own, so its decoded bytes count, up to ``_REPEAT_FACTOR`` (4) times
      the file's size plus ``_REPEAT_SLACK`` (1 MiB) in all; past that the file is refused.
    """

    __slots__ = ('left', 'size', 'repeat_left', '_starts', '_ends', '_seen')

    def __init__(self, file_size: int) -> None:
        self.left = file_size + _PADDING_SLACK
        self.size = file_size
        self.repeat_left = _REPEAT_FACTOR * file_size + _REPEAT_SLACK
        self._starts: list[int] = []    # the stored data claimed so far: disjoint spans, in order
        self._ends: list[int] = []
        self._seen: set[object] = set()   # the stored samples claimed so far (claim_stored)

    def take(self, size: int) -> bool:
        """Count ``size`` more bytes of zeros; False (counting nothing) when they do not fit."""
        if size > self.left:
            return False
        self.left -= size
        return True

    def repeat(self, size: int) -> None:
        """Count ``size`` more bytes of waveforms decoded from stored data that other samples read too.

        :raises NotImplementedError: Past the budget.
        """
        self.repeat_left -= size
        if self.repeat_left < 0:
            raise NotImplementedError(_repeats_too_large(self.size))

    def claim(self, start: int, end: int, decoded: int) -> bool:
        """Count a sample reading the stored bytes ``start:end`` of the file (cut at its end) into ``decoded``
        bytes of waveform: True if another sample read some of those bytes already (the decoded bytes then
        count through :meth:`repeat`).

        :raises NotImplementedError: Past the budget.
        """
        end = min(end, self.size)
        if start >= end:
            return False
        starts, ends = self._starts, self._ends
        first = bisect.bisect_left(ends, start)        # the spans touching this one (merged into it below)
        last = bisect.bisect_right(starts, end)
        overlaps = any(starts[k] < end and ends[k] > start for k in range(first, last))
        if overlaps:
            self.repeat(decoded)
        if first < last:
            start, end = min(start, starts[first]), max(end, ends[last - 1])
        starts[first:last] = [start]
        ends[first:last] = [end]
        return overlaps

    def claim_stored(self, key: object, decoded: int) -> bool:
        """Count a sample decoding the stored sample ``key`` names (formats whose instruments name stored
        samples by number) into ``decoded`` bytes of waveform: True if another sample decodes it too (the
        decoded bytes then count through :meth:`repeat`).

        :raises NotImplementedError: Past the budget.
        """
        if key not in self._seen:
            self._seen.add(key)
            return False
        self.repeat(decoded)
        return True


def _frames_to_load(frames: int, bytes_left: int, bytes_per_frame: int, padding: _Padding | None = None) -> int:
    """How many of a sample's ``frames`` are loaded when ``bytes_left`` bytes of the file follow its start.

    Samples of up to 0x40000 frames keep their length, and a part past the end
    of the file is silent (ProTracker modules rely on this), while the zeros
    for those parts fit the load's ``padding`` (see ``_Padding``). Longer ones,
    and those past that, keep only the frames the file holds, so that damaged
    lengths cannot claim gigabytes.
    """
    held = -(-max(bytes_left, 0) // bytes_per_frame)
    if frames <= held:
        return frames
    if frames > _MAX_TRUNCATED_SAMPLE_FRAMES or (padding is not None
                                                 and not padding.take((frames - held) * bytes_per_frame)):
        return held
    return frames


def _planar_frames_to_load(frames: int, bytes_left: int, width: int, channels: int,
                           padding: _Padding | None = None) -> int:
    """``_frames_to_load`` for a sample of ``channels`` stored one after the other, each ``frames`` values of
    ``width`` bytes (IT and MED stereo samples: the left channel, then the right one).

    A sample the file holds whole, or of up to 0x40000 frames whose zeros fit the ``padding``, keeps its
    length. Otherwise it keeps the frames the file holds of its first channel, the later channels' missing
    parts silent, while those zeros fit the ``padding``; past that, only the frames every channel holds.
    """
    if channels == 1:
        return _frames_to_load(frames, bytes_left, width, padding)
    left = max(bytes_left, 0)
    size = channels * frames * width
    if left >= size or (frames <= _MAX_TRUNCATED_SAMPLE_FRAMES and (padding is None or padding.take(size - left))):
        return frames
    held = min(frames, -(-left // width))
    present = sum(max(0, min(held * width, left - ch * frames * width)) for ch in range(channels))
    if padding is None or padding.take(channels * held * width - present):
        return held
    return max(0, min(held, (left - (channels - 1) * frames * width) // width))


def _cut_sample_text(what: str, frames: int, kept: int) -> str:
    return (f"{what} claims {frames} frames, but the file ends after {kept}; "
            "only those are loaded.")


class _InvalidNote(ValueError, KeyError):
    """A note a sample-rate or duration query cannot use.

    A ``ValueError``, and a ``KeyError`` too, as MOD's period lookup raised before.
    """
    __str__ = Exception.__str__


def _user_stacklevel() -> int:
    """Return the ``warnings.warn`` stacklevel of the first caller outside nodmod (for the caller of this function's caller)."""
    package_dir = os.path.dirname(os.path.abspath(__file__))
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package_dir + os.sep):
        frame, level = frame.f_back, level + 1
    return level


def _encode_name(text: str, length: int, pad: int = 0) -> bytes:
    """Encode a song, sample or instrument name into a fixed-width file field.

    Module names are 8-bit text: characters outside Latin-1 are written as ``?``
    (with a warning, so the loss is not silent), and longer names are cut.
    """
    return _encode_latin1(text)[:length].ljust(length, bytes([pad]))


def _decode_padded(raw: bytes | bytearray) -> str:
    """Decode a fixed-width text field: it ends at its first 0 byte, and trailing spaces are dropped."""
    return raw.split(b'\x00', 1)[0].decode('latin-1').rstrip(' ')


def _encode_latin1(text: str, what: str = 'Name') -> bytes:
    """Encode module text as Latin-1, characters outside it as ``?``, with a warning so the loss is not silent."""
    raw = text.encode('latin-1', errors='replace')
    if raw.count(b'?') > text.count('?'):
        warnings.warn(f"{what} {text!r} has characters module files cannot store; they are saved as '?'.",
                      UserWarning, stacklevel=_user_stacklevel())
    return raw


_SongT = TypeVar('_SongT', bound='Song')   # copy() returns the song's own class


class Song(_EffectHelpersMixin, ABC):
    """
    A song is a collection of patterns played in a specific sequence, possibly with repetitions.
    Songs can be loaded from file (e.g., MOD, XM format) or composed from scratch.
    
    Note: Sample/instrument storage is format-specific:
    - MODSong stores samples directly (notes reference samples)
    - XMSong stores instruments (notes reference instruments, which contain samples)

    Every song has a ``load_warnings`` list: what ``load`` found wrong or left out in the file it
    read (parts missing or cut short by the end of the file, data nodmod does not keep), one message
    each. It is empty on a new song, and each load replaces it. It is not saved, and :meth:`diff`
    does not compare it.
    """

    PERIOD_SEQ = ['C-', 'C#', 'D-', 'D#', 'E-', 'F-', 'F#', 'G-', 'G#', 'A-', 'A#', 'B-']
    _PITCH_NAMES = frozenset(PERIOD_SEQ)   # to test whether a text is one
    # Effects that act on the whole song rather than on their channel: song
    # timing and order (speed, tempo, jumps, breaks, pattern loops, row delays)
    # and global settings (global volume, the Amiga filter). They survive note
    # edits (``set_note`` without an effect, ``clear_channel_notes``), and the
    # effect helpers refuse to replace them with a different command. Entries
    # are command letters or two-character prefixes (``E6`` = ``E6x``).
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'E0', 'E6', 'EE'})  # MOD
    # The cell attributes holding effects: ULT, IMF, DBM and MDL cells have a second effect column, ``effect2``;
    # AMS and MED cells four (``effect`` to ``effect4``).
    _EFFECT_COLUMNS: tuple[str, ...] = ('effect',)
    _MIN_TEMPO_COMMAND = 32   # the lowest tempo a tempo command sets (ULT: 48; its F20-F2F set the speed)

    if TYPE_CHECKING:
        # For type checkers only: what every format provides, as an attribute, a property or a method.
        # None of it exists on Song at runtime.
        artist: str
        songname: str
        patterns: list[Pattern]
        pattern_seq: list[int]
        n_channels: int
        default_speed: int
        default_tempo: float   # fractional in some formats (SoundFX, Soundtracker Pro II, AMS)
        load_warnings: list[str]
        _preloaded: tuple[FileSource, bytes]   # set by load_song for load() (#92)

        def load(self, fname: FileSource, verbose: bool = False, *,
                 filename: str | None = "") -> None: ...
        def copy(self: _SongT) -> _SongT: ...
        def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> Note: ...
        def get_note(self, sequence_idx: int, row: int, channel: int, *, resolved: bool = True) -> Note: ...
        get_sample: Callable[..., Sample]   # MOD, S3M, IT, DBM: (sample); XM, IMF, MDL, AMS: (instrument, sample)
        def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]: ...
        def set_n_channels(self, n: int) -> None: ...

    def __init__(self):
        """Initialize shared song metadata, pattern storage, and sequence state."""

        self.artist = ""
        self.songname = "new song"
        self.patterns = []
        self.pattern_seq = []  # The actual sequence of patterns making up the song.

    def __repr__(self) -> str:
        n_channels = getattr(self, 'n_channels', self.patterns[0].n_channels if self.patterns else 0)
        return (
            f"{self.__class__.__name__}(songname={self.songname!r}, "
            f"patterns={len(self.patterns)}, sequence={len(self.pattern_seq)}, channels={n_channels})"
        )

    __str__ = __repr__

    '''
    -------------------------------------
    SONG
    -------------------------------------
    '''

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
        if max_differences is not None and (isinstance(max_differences, bool) or not isinstance(max_differences, int)
                                            or max_differences < 1):
            raise ValueError(f"Invalid max_differences {max_differences!r} (expected an integer >= 1, or None).")
        return _diff.diff_songs(self, other, waveforms=waveforms, max_differences=max_differences)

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
            return [Song._effect_text(getattr(note_or_effect, column)) for column in ('effect', 'effect2', 'effect3', 'effect4')
                    if getattr(note_or_effect, column, None) is not None]
        return [Song._effect_text(note_or_effect)]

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
        effect = Song._effect_text(effect_str)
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
        effect_name, value = Song.parse_effect(note_or_effect)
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
        effect_name, value = Song.parse_effect(note_or_effect)
        if effect_name == 'F' and value is not None and 1 <= value <= 31:
            return value
        return None

    @staticmethod
    def _letter_effect(note_or_effect) -> tuple[str, int | None]:
        """Split an S3M / IT effect such as ``T96`` into ``('T', 0x96)`` (``('', None)`` if empty)."""
        effect = Song._effect_text(note_or_effect).strip().upper()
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

    def _read_module(self, fname: 'FileSource') -> bytes:
        """The bytes of the module to load: those :func:`load_song` already read (#92), or those of
        ``fname``, a path or a binary file object (read from its current position, #184)."""
        preloaded = self.__dict__.pop('_preloaded', None)
        if preloaded is not None and (preloaded[0] is fname or preloaded[0] == fname):
            return preloaded[1]
        return _module_io.read(fname)

    def _write_module(self, target: 'FileTarget', data: bytes | bytearray) -> None:
        """Write a saved module's bytes to ``target``: a path (the file is replaced) or a writable
        binary file object, written at its current position and left open (#184)."""
        _module_io.write(target, data)

    @staticmethod
    def _filename_metadata(source, filename: str | None = '') -> tuple[str, str] | None:
        """``(artist, title)`` for ``metadata_from_filename``, from a path as given or, for a file
        object, from the ``filename`` hint, else its ``name``; None when it has no name (#184)."""
        if _module_io.is_reader(source):
            source = _module_io.stream_name(source, filename)
            if not source:
                return None
        return Song.artist_songname_from_filename(source)

    @staticmethod
    def _module_label(source, filename: str | None = '') -> str:
        """What progress and error messages call a module: a path as text, a file object by its name."""
        return _module_io.label(source, filename)

    def to_bytes(self, **kwargs) -> bytes:
        """Return the module as :meth:`save` would write it, without a file.

        Keyword arguments go to ``save()``: ``verbose``, and ``validate_samples``
        in every format whose ``save()`` takes it (all but XM, IT and MPTM, whose
        ``save()`` takes ``verbose`` only: there any ``validate_samples`` raises
        ``TypeError``). The bytes are those a file save writes.
        """
        buffer = io.BytesIO()
        self.save(buffer, **kwargs)
        return buffer.getvalue()

    @staticmethod
    def note_to_index(note: str | int) -> int:
        """
        Converts a note string like C-4 or F#3 to a 0-95 index.
        """
        if isinstance(note, int):
            return note
        s = note.strip().upper()
        if len(s) != 3 or s[1] not in ("-", "#"):
            raise ValueError(f"Invalid note format {note}. Expected like C-4 or F#3.")
        pitch = s[:2]
        try:
            octave = int(s[2])
        except ValueError as exc:
            raise ValueError(f"Invalid note octave {note}. Expected a single digit octave.") from exc
        if octave < 1 or octave > 8:
            raise ValueError(f"Invalid note octave {note}. Octave must be 1-8 (maps to note index 0-95).")
        if pitch not in Song._PITCH_NAMES:
            raise ValueError(f"Invalid note name {note}. Expected C-, C#, D-, D#, E-, F-, F#, G-, G#, A-, A#, B-.")
        note_idx = Song.PERIOD_SEQ.index(pitch)
        return (octave - 1) * 12 + note_idx

    @staticmethod
    def index_to_note(idx: int) -> str:
        """
        Converts a 0-95 note index to a note string like C-4.
        """
        if idx < 0 or idx >= 96:
            raise IndexError(f"Invalid note index {idx} (expected 0-95).")
        octave = idx // 12 + 1
        pitch = Song.PERIOD_SEQ[idx % 12]
        return f"{pitch}{octave}"


    @staticmethod
    def artist_songname_from_filename(filename: str | bytes | os.PathLike[str] | os.PathLike[bytes]):
        """Split a filename of the form 'artist - title.ext' into metadata fields (a ``bytes`` or
        ``os.PathLike`` path is decoded as :func:`os.fsdecode` does)."""
        filename = os.path.basename(os.fsdecode(filename))
        parts = filename.split(' - ', maxsplit=1)
        if len(parts) == 1:
            artist_name = ""  # no 'artist - title' pattern: unknown
            song_name = parts[0].strip()
        else:
            artist_name = parts[0].strip()
            song_name = parts[1].strip()
        song_name = os.path.splitext(song_name)[0]
        # print(f"{filename} | {artist_name} | {song_name}")
        return artist_name, song_name

    @property
    @abstractmethod
    def file_extension(self) -> str:
        """
        Returns the file extension for this song format (e.g., 'mod', 'xm').
        """
        pass

    @abstractmethod
    def save(self, fname: 'FileTarget', verbose: bool = False):
        """
        Saves the song to a file in its native format.

        :param fname: Complete file path, or a writable binary file object
            (written at its current position and left open; see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        """
        pass

    def render(self, fname: str, verbose: bool = False, cleanup: bool = True, channels: int = 1):
        """
        Renders the current song as a WAV file at 44.1kHz.

        NOTE: Requires openmpt123 or ffmpeg to be installed and available in PATH.

        The song is saved to a private temporary folder and rendered there, so
        no other file is touched: a module next to ``fname`` with the same name
        (``song.mod`` for ``song.wav``) stays as it is. ``fname`` is replaced
        only once the render has succeeded.

        :param fname: Complete path of the output WAV file.
        :param verbose: True to print progress messages (default: quiet).
        :param cleanup: True (default) to delete the module file rendered;
            False keeps it next to the WAV, with the same name and the format's
            extension (``FileExistsError`` if a file is already there).
        :param channels: Number of output channels for the render command.
        :return: None.
        """

        if channels <= 0:
            raise ValueError(f"Invalid channel count {channels} (expected >=1).")
        ext = self.file_extension
        kept_module = f"{os.path.splitext(fname)[0]}.{ext}"
        if not cleanup and os.path.exists(kept_module):
            raise FileExistsError(f"{kept_module!r} exists; render(cleanup=False) keeps the rendered module "
                                  "there and does not overwrite files.")

        if verbose:
            print("Rendering as wav... ", end='', flush=True)

        with tempfile.TemporaryDirectory(prefix="nodmod-render-") as folder:
            temp_file = os.path.join(folder, f"song.{ext}")
            temp_wav = f"{temp_file}.wav"
            self._render_source().save(temp_file, verbose=False)
            try:
                subprocess.run(
                    ["openmpt123", temp_file, "-q", "--channels", str(channels), "--samplerate", "44100", "--render"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                try:
                    subprocess.run(
                        ["ffmpeg", "-ar", "44100", "-i", temp_file, temp_wav],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except FileNotFoundError as e:
                    raise FileNotFoundError(
                        "Neither openmpt123 nor ffmpeg found. Install one of them to render WAV files."
                    ) from e
            shutil.move(temp_wav, fname)
            if not cleanup:
                shutil.move(temp_file, kept_module)

        if verbose:
            print("done.")

    # S3M/IT tempo slides (T0x/T1x) change the tempo tick by tick, as in
    # playback (True). False times the whole row at the tempo reached at its
    # end, a length estimate (see ``tempo_slide_per_tick`` in nodmod.playback).
    _SLIDE_TEMPO_PER_TICK = True

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (see :mod:`nodmod.playback`)."""
        raise NotImplementedError("Playback timing is not implemented for this song format.")

    @staticmethod
    def _timing_effect(effect: str, upper: bool = True) -> tuple[str, int] | None:
        """Split an effect such as ``'F06'`` into ``('F', 0x06)``; None if it is not a letter and two hex digits."""
        if len(effect) != 3:
            return None
        return _parse_effect(effect, upper)

    def _simulate(self, max_steps: int = 250_000):
        """Yield :class:`nodmod.playback.PlayedRow` for every row that plays, in order."""
        return simulate(self._timing_setup(), max_steps)

    def timestamp(self) -> list[list[tuple[float, int, int]]]:
        """Return row-end times, speeds and tempos in playback order.

        One list per stretch of consecutively played rows of a pattern (a new
        list starts at every order change, jump, break or pattern loop), each
        holding ``(end_time_seconds, speed, tempo)`` per row: the time at which
        the row has finished playing, and the speed and tempo it starts with.
        """
        timestamps: list[list[tuple[float, int, int]]] = []
        last_order = None
        for played in self._simulate():
            if played.jumped or played.order_idx != last_order or not timestamps:
                timestamps.append([])
                last_order = played.order_idx
            timestamps[-1].append((played.end, played.speed, played.tempo))
        return timestamps

    def iter_playback_rows(
        self,
        *,
        profile: str | None = None,  # noqa: ARG002
        exact: bool = True,  # noqa: ARG002
        max_steps: int = 250_000,
        include_cells: bool = False,
        resolved: bool = True,
    ) -> Iterator[PlaybackRowView]:
        """Yield the rows that play, in order, with source coordinates and timing.

        Follows the order list, jumps, breaks, pattern loops and row delays the
        way the format's tracker does (see :mod:`nodmod.playback`), and stops
        where the song starts repeating.
        ``speed`` and ``tempo`` are the values at the start of each row.
        ``profile`` and ``exact`` are accepted for compatibility and ignored.

        With ``include_cells=True`` each row also carries its ``cells``, so notes
        can be read in the order they are heard (a looped row appears once per
        repeat). With ``resolved=True`` (default) a note cell without a sample or
        instrument number reports the one its channel last used *in played
        order*, as the player recalls it (MOD sample memory, XM/S3M/IT instrument
        memory); ``resolved=False`` reports the stored numbers.

        :raises RuntimeError: More than ``max_steps`` rows were played.
        """
        resolve = self._resolve_cell_instrument if resolved else None
        latched: dict[int, int] = {}  # channel -> last sample/instrument, in played order
        for visit_idx, played in enumerate(self._simulate(max_steps)):
            cells: tuple = ()
            if include_cells:
                pat = self.patterns[played.pattern_idx]
                row_cells = []
                data = pat.data
                for channel in range(pat.n_channels):
                    note = data[channel][played.row]
                    cell = self._make_cell_view(sequence_idx=played.sequence_idx, pattern_idx=played.pattern_idx,
                                                row=played.row, channel=channel, note=note)
                    if resolve is not None:
                        effective, latched[channel] = resolve(cell.instrument_idx, cell.period, latched.get(channel, 0))
                        if effective != cell.instrument_idx:
                            cell = dataclasses.replace(cell, instrument_idx=effective)
                    row_cells.append(cell)
                cells = tuple(row_cells)
            yield PlaybackRowView(
                visit_idx=visit_idx,
                sequence_idx=played.sequence_idx,
                pattern_idx=played.pattern_idx,
                row=played.row,
                start_sec=played.start,
                end_sec=played.end,
                speed=played.speed,
                tempo=played.tempo,
                cells=cells,
            )

    # Channel memory for cells without a sample/instrument number: a function
    # (raw number, note, latched number) -> (number the cell plays, new latched
    # number), or None for formats without memory.
    _resolve_cell_instrument: Callable[[int, str, int], tuple[int, int]] | None = None

    def get_song_duration(self) -> float:
        """
        Returns the duration of the song in seconds.

        :return: The song duration in seconds.
        """
        end = 0.0
        for played in self._simulate():
            end = played.end   # the time the last row played has finished
        return end

    def get_song_info(self) -> dict:
        """
        Returns a quick song summary suitable for inspection or logging.
        """
        timestamps = []
        try:
            timestamps = self.timestamp()
        except Exception:
            timestamps = []
        first_row = timestamps[0][0] if timestamps and timestamps[0] else None
        n_channels = getattr(self, 'n_channels', self.patterns[0].n_channels if self.patterns else 0)
        info = {
            'format': self.file_extension,
            'songname': self.songname,
            'artist': self.artist,
            'n_patterns': len(self.patterns),
            'sequence_length': len(self.pattern_seq),
            'n_channels': n_channels,
            'sequence': list(self.pattern_seq),
            'speed': first_row[1] if first_row else None,
            'bpm': first_row[2] if first_row else None,
            'duration_seconds': timestamps[-1][-1][0] if timestamps else 0.0,   # as get_song_duration()
        }
        if hasattr(self, 'restart_position'):
            info['restart_position'] = getattr(self, 'restart_position')
        return info

    def _ascii_pattern_entries(self, sequence_only: bool) -> list[tuple[int | None, int]]:
        """Build pattern references for ASCII rendering."""
        if sequence_only:
            # Order entries without a stored pattern are skipped, as in iter_cells()/iter_rows().
            return [
                (seq_idx, pat_idx)
                for seq_idx, pat_idx in enumerate(self.pattern_seq)
                if 0 <= pat_idx < len(self.patterns)
            ]
        return [(None, pat_idx) for pat_idx in range(len(self.patterns))]

    def to_ascii(self, *, sequence_only: bool = True, include_headers: bool = False) -> str:
        """Return a deterministic tracker-style ASCII dump of pattern note cells.

        :param sequence_only: True to dump pattern order entries, False for full pattern pool.
        :param include_headers: True to include per-pattern metadata headers.
        :return: The ASCII dump as a Python string.
        """
        lines: list[str] = []
        entries = self._ascii_pattern_entries(sequence_only)

        for sequence_idx, pattern_idx in entries:
            pat = self.patterns[pattern_idx]
            if include_headers:
                if sequence_idx is None:
                    lines.append(
                        f"# Pattern pool {pattern_idx}: {pat.n_rows} rows, {pat.n_channels} channels"
                    )
                else:
                    lines.append(
                        f"# Pattern {sequence_idx} (unique pattern {pattern_idx}): "
                        f"{pat.n_rows} rows, {pat.n_channels} channels"
                    )
            lines += [''.join(f"| {text} " for text in texts) + '|' for texts in pat._cell_texts()]
            lines.append("")
        return "\n".join(lines)

    def save_ascii(self, fname: str, verbose: bool = False):
        """Write ``to_ascii()`` output to a file using ASCII encoding."""
        if verbose:
            print(f'Saving to {fname}... ', end='', flush=True)
        with open(fname, 'w', encoding='ascii') as file:
            file.write(self.to_ascii())
        if verbose:
            print('done.')
    
    '''
    -------------------------------------
    PATTERNS
    -------------------------------------
    '''

    def get_effective_row_count(self, sequence_idx: int, include_loops: bool = True) -> int:
        """Return the number of rows the pattern at this order-list position plays.

        The pattern is played as :meth:`iter_playback_rows` plays it, by the
        format's rules, from its first row until playback leaves it: at a
        position jump or pattern break (its row included), or at its end. A row
        delay (``EEx`` / ``SEx``) counts its repeats, and a pattern loop
        (``E6x`` / ``SBx``) the rows it replays, unless ``include_loops`` is
        False. Where the jump or break leads, and what the rest of the song
        does, does not matter.

        :param sequence_idx: The 0-based sequence index to inspect.
        :param include_loops: False to ignore pattern loops.
        :return: The number of rows played, row delays and loops included. 0 for an order that plays
            no pattern: one naming a pattern the file does not store, or a placeholder, which playback
            skips, and a MOD order byte of 0xFF naming no stored pattern, which ends the song.
        :raises IndexError: ``sequence_idx`` is not a position in ``pattern_seq``.
        :raises ValueError: An order names a pattern number the format cannot store (as
            :meth:`get_song_duration` does).
        """
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")
        setup = self._timing_setup()
        pattern_idx = self.pattern_seq[sequence_idx]
        if (not 0 <= pattern_idx < min(len(self.patterns), len(setup.patterns))
                or setup.patterns[pattern_idx] is None):
            return 0  # an order playback skips or ends at, as the timing does
        pat = self.patterns[pattern_idx]
        setup = dataclasses.replace(setup, orders=[0], patterns=[pat], restart=0)
        if not include_loops:
            commands = setup.commands
            letter, sub = ('E', 0x6) if setup.family in ('mod', 'xm', 'mtm') else ('S', 0xB)
            setup.commands = lambda p, row: [cmd for cmd in commands(p, row)
                                             if not (cmd[1] == letter and cmd[2] >> 4 == sub)]
        repeats: list[int] = []
        for _ in _playback._simulate(setup, one_pattern=True, repeats=repeats):
            pass
        return sum(repeats)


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
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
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
        "<format> orders name patterns 0-<top>"); ``where`` a prefix, such as the sequence."""
        for i, x in enumerate(self.pattern_seq if orders is None else orders):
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
        for idx in seq:
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise ValueError(f"Invalid pattern index {idx!r} (expected int).")
            if idx < 0 or idx >= len(self.patterns):
                raise IndexError(f"Invalid pattern index {idx} ({self._patterns_text('expected')}).")
        self._check_order_count(len(seq))
        self.pattern_seq = list(seq)
        self._sequence_changed()
        self._on_mutation()


    def remove_patterns_after(self, sequence_idx: int):
        """
        Removes all patterns (in the pattern sequence) after the specified one.

        :param sequence_idx: The 0-based sequence index after which all later sequence entries are removed.
        :return: None.
        """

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

    def copy_pattern_from(self, src_song: 'Song', src_pattern_idx: int) -> int:
        """
        Copies a source pattern pool entry from another song and appends it to this song and sequence.

        The source must be a song of the same format (effects, note ranges and
        sample numbers differ between formats). A pattern with fewer channels is
        padded with empty channels; one with more channels is accepted only if
        the extra channels are empty.

        :param src_song: The source song, of the same format.
        :param src_pattern_idx: The source pattern pool index.
        :return: The destination pattern pool index.
        :raises TypeError: The source song is another format.
        :raises ValueError: The pattern has notes on channels this song does not have.
        """
        self._check_same_format(src_song, 'copy_pattern_from')
        if src_pattern_idx < 0 or src_pattern_idx >= len(src_song.patterns):
            raise IndexError(f"Invalid source pattern index {src_pattern_idx} "
                             f"({src_song._patterns_text('expected').replace('the song', 'the source song')}).")
        self._check_new_pattern()
        pat = copy.deepcopy(src_song.patterns[src_pattern_idx])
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

    def get_note_rc(self, sequence_idx: int, row: int, channel: int):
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
    ):
        """Write a note using canonical coordinate order (sequence, row, channel)."""
        self.set_note(sequence_idx, channel, row, sample_idx, period, effect)

    def clear_note_rc(self, sequence_idx: int, row: int, channel: int):
        """Clear one note using canonical coordinate order (sequence, row, channel)."""
        self.clear_note(sequence_idx, channel, row)

    def set_note(self, sequence_idx:int, channel: int, row: int, sample_idx: int, period: str, effect: str | None = None):
        """
        Writes a note in the given pattern, channel and row with the given sample.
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
        self._check_cell_instrument(sample_idx)
        if effect is not None:
            effect = self._canonical_effect(effect)
        pat = self._get_sequence_pattern(sequence_idx)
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
        if src_row < 0 or src_row >= src_pat.n_rows:
            raise IndexError(f"Invalid source row index {src_row} (expected 0-{src_pat.n_rows-1}).")
        if dst_row < 0 or dst_row >= dst_pat.n_rows:
            raise IndexError(f"Invalid destination row index {dst_row} (expected 0-{dst_pat.n_rows-1}).")
        if src_pat is dst_pat and src_row == dst_row:
            # Onto itself (also from another order playing the same pattern): clearing it first would erase it.
            self._on_mutation()     # (as after every edit call; nothing changes)
            return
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

        A channel copied onto itself (the same pattern and channel) stays as it is.
        """
        src_pat = self._get_sequence_pattern(src_sequence_idx)
        dst_pat = self._get_sequence_pattern(dst_sequence_idx)
        if src_channel < 0 or src_channel >= src_pat.n_channels:
            raise IndexError(f"Invalid source channel index {src_channel} (expected 0-{src_pat.n_channels-1}).")
        if dst_channel < 0 or dst_channel >= dst_pat.n_channels:
            raise IndexError(f"Invalid destination channel index {dst_channel} (expected 0-{dst_pat.n_channels-1}).")
        if src_pat is dst_pat and src_channel == dst_channel:
            # Onto itself (also from another order playing the same pattern): clearing it first would erase it.
            self._on_mutation()     # (as after every edit call; nothing changes)
            return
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

        :param sequence_idx: Order-list position(s) whose patterns change; ``None`` (default) for every stored pattern.
        :param channels: Only these channels (0-based); ``None`` for all.
        :param rows: Only these rows (0-based), e.g. ``range(16)``; ``None`` for all.
        :param instruments: Only notes playing these sample/instrument numbers. A note
            without a number counts as the one its channel last used (see ``get_note``).
        :param out_of_range: What to do with a note the format cannot go to (see
            "Notes" in the README for each range): ``'raise'`` (default) raises
            ``ValueError`` before anything changes, ``'clamp'`` uses the lowest /
            highest note, ``'skip'`` leaves that note as it is.
        """
        if isinstance(semitones, bool) or not isinstance(semitones, int):
            raise TypeError(f"semitones must be an int (got {semitones!r}).")
        if out_of_range not in ('raise', 'clamp', 'skip'):
            raise ValueError(f"Invalid out_of_range {out_of_range!r} (expected 'raise', 'clamp' or 'skip').")
        if sequence_idx is None:
            targets = list(range(len(self.patterns)))
        else:
            positions = [sequence_idx] if isinstance(sequence_idx, int) else list(sequence_idx)
            for pos in positions:
                self._get_sequence_pattern(pos)  # raises IndexError for a bad position
            targets = list(dict.fromkeys(self.pattern_seq[pos] for pos in positions))  # each pattern once
        wanted_channels = None if channels is None else set(channels)
        wanted_rows = None if rows is None else set(rows)
        wanted_instruments = None if instruments is None else set(instruments)
        lowest, highest = self._note_index_bounds()
        lowest_text = f"{Song.PERIOD_SEQ[lowest % 12]}{lowest // 12}"
        highest_text = f"{Song.PERIOD_SEQ[highest % 12]}{highest // 12}"

        changes: list[tuple[Any, str]] = []  # (note object, new note text)
        edited = []   # the patterns with changes
        for pattern_idx in targets:
            pat = self.patterns[pattern_idx]
            n_changes = len(changes)
            # Notes without a number play the channel's last one; read it at the
            # pattern's first order position (the order the song reaches it in).
            first_pos = self.pattern_seq.index(pattern_idx) if pattern_idx in self.pattern_seq else None
            for channel, row, note in pat._cells_by_channel():   # the cells a pattern does not store are empty
                if wanted_channels is not None and channel not in wanted_channels:
                    continue
                if wanted_rows is not None and row not in wanted_rows:
                    continue
                text = note.period
                if len(text) != 3 or text[:2] not in Song._PITCH_NAMES:
                    continue  # empty, off, cut, fade
                if wanted_instruments is not None:
                    number = note.instrument_idx
                    if number == 0 and first_pos is not None:
                        number = self.get_note(first_pos, row, channel).instrument_idx
                    if number not in wanted_instruments:
                        continue
                index = int(text[2]) * 12 + Song.PERIOD_SEQ.index(text[:2]) + semitones
                lo, hi = self._note_bounds_for(note, lowest, highest)
                if not lo <= index <= hi:
                    if out_of_range == 'skip':
                        continue
                    if out_of_range == 'raise':
                        top = highest_text if hi == highest else f"{Song.PERIOD_SEQ[hi % 12]}{hi // 12}"
                        raise ValueError(
                            f"Pattern {pattern_idx}, row {row}, channel {channel}: {text} moved by {semitones} "
                            f"leaves the {self.file_extension.upper()} range {lowest_text} to {top} "
                            f"(nothing was changed; out_of_range='clamp' or 'skip' handle such notes).")
                    index = min(max(index, lo), hi)
                changes.append((note, f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"))
            if len(changes) > n_changes:
                edited.append(pat)
        for pat in edited:
            pat._build_grid_for_edit()
        for note, text in changes:
            note.period = text
        if changes:
            self._on_mutation()
        return len(changes)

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

    # Fields that tune a sample (what keep_tuning=True keeps in replace_sample).
    _SAMPLE_TUNING_FIELDS: tuple[str, ...] = ()

    def _replace_sample_data(self, target: Sample, source, keep_loop: bool, keep_tuning: bool, load_wav) -> None:
        """Put new audio into ``target`` in place, keeping its other settings.

        ``source`` is a WAV path, read with ``load_wav(path) -> sample``, or a
        sample object of the same class. The name, volume, panning and the like
        stay; the loop stays too when ``keep_loop`` (cut to the new length), and
        the tuning when ``keep_tuning``. Since the sample object stays the same,
        whatever refers to it (notes, instruments, keyboard maps) is unchanged.
        """
        if isinstance(source, Sample):
            if type(source) is not type(target):
                raise TypeError(f"Expected a {type(target).__name__} or a WAV path, got {type(source).__name__}.")
            self._check_replacement_sample(source, keep_tuning)
            new = source
        elif isinstance(source, (str, os.PathLike)):
            new = load_wav(os.fspath(source))
        else:
            raise TypeError(f"Expected a WAV path or a {type(target).__name__}, got {type(source).__name__}.")
        n = len(new.waveform)
        if n == 0:
            raise ValueError("The new sample has no waveform data.")
        self._check_sample_frames(n, getattr(new, 'is_16bit', False))
        for field in ('waveform', 'waveform_right', 'is_16bit', 'is_stereo'):
            if hasattr(new, field):
                setattr(target, field, copy.copy(getattr(new, field)))
        if not keep_tuning:
            for field in self._SAMPLE_TUNING_FIELDS:
                setattr(target, field, getattr(new, field))
        loops = (('repeat_point', 'repeat_len', 'loop_type'),
                 ('sustain_loop_start', 'sustain_loop_len', 'sustain_loop_type'))
        for start_field, len_field, type_field in loops:
            if not hasattr(target, start_field):
                continue
            if keep_loop:
                start, length = getattr(target, start_field), getattr(target, len_field)
                if start >= n:
                    start = length = 0
                length = min(length, n - start)
                if length == 0:
                    start = 0
                    if hasattr(target, type_field):
                        setattr(target, type_field, Sample.LOOP_NONE)
                setattr(target, start_field, start)
                setattr(target, len_field, length)
            else:
                for field in (start_field, len_field, type_field):
                    if hasattr(target, field):
                        setattr(target, field, getattr(new, field, 0))
        self._sample_changed(target)
        self._on_mutation()

    def _sample_changed(self, sample: Sample) -> None:
        """Hook: ``sample``'s data or loop was changed (formats with derived sample fields update them)."""

    def _check_replacement_sample(self, new: Sample, keep_tuning: bool) -> None:
        """Hook: raise ValueError if ``replace_sample`` cannot put sample object ``new`` into this format."""

    def _get_pcm(self, sample: Sample, normalized: bool, right: bool = False):
        """A copy of a sample's data: ``array('b')`` / ``array('h')``, or floats (see :mod:`nodmod.pcm`)."""
        data = sample.waveform
        if right:
            right_data = getattr(sample, 'waveform_right', None)
            if right_data is None:
                raise ValueError("This sample is mono; it has no right channel.")
            data = right_data
        return pcm_to_floats(data) if normalized else array.array(data.typecode, data)

    def _sample_frame_limit(self, is_16bit: bool) -> int | None:
        """The most frames a sample of this format can store, or None when the limit is out of reach."""
        return None

    def _check_sample_frames(self, n_frames: int, is_16bit: bool = False) -> None:
        """Refuse sample data the format cannot store, when it is given rather than when saving."""
        limit = self._sample_frame_limit(is_16bit)
        if limit is not None and n_frames > limit:
            raise ValueError(f"The sample has {n_frames} frames; {self.file_extension.upper()} samples "
                             f"hold at most {limit}.")

    @staticmethod
    def _sample_can_be_16bit(sample: Sample) -> bool:
        """Whether this format's samples can hold 16-bit data (those that can have ``is_16bit``)."""
        return hasattr(sample, 'is_16bit')

    @staticmethod
    def _sample_is_16bit(sample: Sample) -> bool:
        return getattr(sample, 'is_16bit', False)

    def _set_pcm(self, target: Sample, pcm, sample_width: int | None) -> None:
        """Put new sample data into ``target``, keeping its name, volume, tuning and loop (cut to the new length)."""
        fmt = self.file_extension.upper()
        if sample_width is None and _integer_width(pcm) is None:
            sample_width = 2 if self._sample_is_16bit(target) else 1  # the sample's own width
        data = as_pcm(pcm, sample_width)
        if data.typecode == 'h' and not self._sample_can_be_16bit(target):
            raise ValueError(f"{fmt} samples are 8-bit; give 8-bit data (sample_width=1).")
        if not len(data):
            raise ValueError("No sample data (a sample needs at least one value).")
        new = type(target)()
        new.waveform = data
        if hasattr(new, 'is_16bit'):
            new.is_16bit = data.typecode == 'h'
        self._replace_sample_data(target, new, keep_loop=True, keep_tuning=True, load_wav=None)

    def scale_tempo(self, factor: float) -> list[str]:
        """Play the whole song ``factor`` times as fast: multiply the starting tempo and every tempo command.

        Every set-tempo command (``Fxx`` from ``F20`` in MOD/XM, ``Txx`` from
        ``T20`` in S3M/IT) and the starting tempo become ``tempo * factor``,
        rounded to the nearest BPM; S3M/IT tempo slides (``T0x`` / ``T1x``)
        are scaled too (1-15). Speeds (ticks per row) are not changed, so the
        same rows play and each lasts about ``1 / factor`` as long (within
        the rounding: half a BPM).

        MOD files store no starting tempo: when the first row sets none, a
        ``Fxx`` for ``125 * factor`` is written there (see ``set_default_tempo``),
        or on the first row with a free effect column.

        In formats with several effect columns, a tempo command that another
        column keeps from playing is scaled when the result fits the format's
        range and left as it is otherwise (it never plays).

        :return: Notes on what did not scale exactly (empty when everything
            did): the song's duration is compared before and after.
        :raises ValueError: A tempo would leave the format's range (the song
            is not changed), a MOD file plays with VBlank timing (every
            ``Fxx`` sets the speed, so it has no tempo), or the scaled starting
            tempo has nowhere to go (Extreme's Tracker 1.x files, which store
            none: see ``AMSSong``).
        """
        return _scaling.scale_tempo(self, factor)

    def _check_tempo_scalable(self) -> None:
        """Raise if this song's tempo cannot be scaled (MOD: VBlank timing)."""

    def _check_tempo_scaled(self) -> None:
        """Raise (the change is undone) if the scaled song no longer times as before (MOD: now VBlank)."""

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """Return a function that sets the scaled starting tempo, or note why it cannot be set in ``errors``."""
        tempo = getattr(self, 'initial_tempo') or 125   # formats with no ``initial_tempo`` override this
        new = _scaling.scaled(tempo, factor)
        lo, hi = self._INITIAL_TEMPO_MIN, getattr(self, 'MAX_TEMPO', 255)
        if not lo <= new <= hi:
            errors.append(f"the starting tempo {tempo} would become {new} (expected {lo}-{hi})")
            return None
        return lambda: setattr(self, 'initial_tempo', new)

    _INITIAL_TEMPO_MIN = 32

    def _tempo_extension_cells(self, pat, channel: int, row: int) -> list:
        """The cells after a tempo command that extend its value (MPTM's ``#xx``); none in other formats."""
        return []

    def scale_volume(self, factor: float, *, sample=None, instrument=None, channel: int | None = None) -> list[str]:
        """Make one sample, instrument or channel louder or quieter by ``factor`` (0.5: half the volume).

        Give exactly one of ``sample=`` (XM: ``(instrument, sample)``),
        ``instrument=`` (XM, IT) or ``channel=``.

        MOD, XM and S3M: a note plays at its sample's default volume unless a
        set-volume value overrides it (the volume column, ``Cxx`` in MOD/XM).
        For a sample or instrument, its default volume and every set-volume
        value that applies to its notes are multiplied; for a channel, the
        set-volume values in that channel, the default volume of samples only
        that channel plays, and where an instrument number resets the volume
        to another sample's default, the scaled default is written in the
        volume column (MOD: as ``Cxx``, when the effect column is free). Which
        sample a ``Cxx`` or volume applies to is followed through the order
        list, as the channel's instrument carries across rows. Volume slides
        are scaled with the volumes they slide (their speed, 1-15, rounded and
        kept at least 1), so fades keep their shape.

        IT has volume controls of its own, which are scaled instead: the
        sample's global volume (0-64), the instrument's (0-128), or the
        channel's starting volume and its ``Mxx`` commands (0-64).

        Values are rounded to the nearest integer and stop at the maximum, so
        a factor above 1 can only raise volumes below it (``set_sample_pcm``
        can make the sample data itself louder). Tremolo is left as it is.

        :return: Notes on what was not scaled exactly (values that reached the
            maximum, cells that also set the volume of other samples, notes
            with no free column); empty when everything was.
        """
        factor = _scaling.check_factor(factor, "volume", allow_zero=True)
        given = [name for name, value in (('sample', sample), ('instrument', instrument), ('channel', channel))
                 if value is not None]
        if len(given) != 1:
            raise TypeError("Give one of sample=, instrument= or channel=.")
        if channel is not None:
            if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < self.n_channels:
                raise IndexError(f"Invalid channel index {channel!r} (expected 0-{self.n_channels - 1}).")
            return _scaling.scale_volume(self, factor, None, channel)
        return _scaling.scale_volume(self, factor, self._volume_targets(sample, instrument), None)

    def _volume_targets(self, sample, instrument) -> set:
        """The samples ``scale_volume`` scales (MOD and S3M: by 1-based number)."""
        if instrument is not None:
            raise ValueError(f"{self.file_extension.upper()} files have no instruments; give sample=.")
        self.get_sample(sample)  # checks the number
        return {sample}

    def swap_channels(self, ch1: int, ch2: int):
        """
        Swaps two channels: their columns in every pattern, and in S3M and IT
        their settings (panning, volume, name, enabled flag); in MTM their panning.
        """
        for ch in (ch1, ch2):
            if not 0 <= ch < self.n_channels:
                raise IndexError(f"Invalid channel index {ch} (expected 0-{self.n_channels - 1}).")
        if ch1 == ch2:
            return
        for pat in self.patterns:
            pat.data[ch1], pat.data[ch2] = pat.data[ch2], pat.data[ch1]
        self._swap_channel_settings(ch1, ch2)
        if self._muted_channels:  # MOD/XM in-memory mutes follow their channel
            swap = {ch1: ch2, ch2: ch1}
            self._muted_channels = frozenset(swap.get(c, c) for c in self._muted_channels)
        self._on_mutation()

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        """Swap per-channel settings (formats that store them override this)."""

    '''
    -------------------------------------
    EFFECTS
    -------------------------------------
    '''

    def set_effect_rc(self, sequence_idx: int, row: int, channel: int, effect: str = "", *, column: str = 'effect'):
        """Write an effect using canonical coordinate order (sequence, row, channel)."""
        self.set_effect(sequence_idx, channel, row, effect, column=column)

    def _check_effect_column(self, column: str) -> None:
        """Refuse a ``column=`` that is not one of the format's effect columns."""
        if column not in self._EFFECT_COLUMNS:
            raise ValueError(f"Invalid effect column {column!r}: {self._format_label()} cells have "
                             f"{', '.join(repr(c) for c in self._EFFECT_COLUMNS)}.")

    def set_effect2(self, sequence_idx: int, channel: int, row: int, effect: str = '') -> None:
        """Write the cell's second effect column (``''`` clears it), in formats whose cells have one (ULT, IMF, DBM,
        MDL, AMS, MED).
        Does not touch anything else.

        :raises NotImplementedError: The format's cells have one effect column.
        :raises ValueError: The format cannot store ``effect``.
        """
        if 'effect2' not in self._EFFECT_COLUMNS:
            raise NotImplementedError(f"{self._format_label()} cells have one effect column (use set_effect).")
        for what, value in (("channel", channel), ("row", row)):
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise TypeError(f"Invalid {what} index {value!r} (expected an int).")
        effect = self._canonical_effect(effect)
        setattr(self.get_note_raw(sequence_idx, row, channel), 'effect2', effect)   # a cell with an effect2 column
        self._on_mutation()

    def set_effect2_rc(self, sequence_idx: int, row: int, channel: int, effect: str = '') -> None:
        """Write the second effect column using canonical coordinate order (sequence, row, channel)."""
        self.set_effect2(sequence_idx, channel, row, effect)

    # ------------------------------------------------------------------
    # What a cell can hold. Each format sets these; set_note / set_effect check
    # their arguments with them, so a bad value fails where it is written rather
    # than when the song is saved.

    _NOTE_OCTAVES = (0, 9)                 # lowest and highest octave of the format's notes
    _NOTE_SPECIALS: tuple[str, ...] = ()   # other note values, e.g. ('off', 'cut', 'fade')
    _EFFECT_LETTERS = ''                   # characters that start an effect, e.g. 'ABC...'
    _EFFECT_EXAMPLE = ''
    _UNNAMED_EFFECTS = False               # commands past the last letter, stored as U+E000 + command
    _FIRST_EFFECT_COMMAND = 0              # command byte of _EFFECT_LETTERS[0] (S3M/IT: A = 1)
    _CELL_INSTRUMENT_MAX = 255             # highest sample/instrument number in a cell (0 = none)
    _CELL_INSTRUMENT_KIND = 'instrument'

    def _note_bounds_for(self, note, lowest: int, highest: int) -> tuple[int, int]:
        """The note range (see ``_note_index_bounds``) a cell can hold with ``note``'s sample number."""
        return lowest, highest

    def _note_index_bounds(self) -> tuple[int, int]:
        """The lowest and highest note (``octave * 12 + semitone``) the format's cells accept."""
        lo, hi = self._NOTE_OCTAVES
        valid = []
        for index in range(lo * 12, hi * 12 + 12):
            try:
                self._canonical_note(f"{Song.PERIOD_SEQ[index % 12]}{index // 12}")
            except ValueError:
                continue
            valid.append(index)
        return valid[0], valid[-1]

    def _canonical_note(self, period: object) -> str:
        """Return a note as cells store it (``'c-5'`` -> ``'C-5'``), or raise ValueError if the format has no such note."""
        if not isinstance(period, str):
            raise TypeError(f"A note must be a string such as 'C-5' (got {period!r}).")
        text = period.strip()
        if text == '':
            return ''
        if text.lower() in self._NOTE_SPECIALS:
            return text.lower()
        upper = text.upper()
        lo, hi = self._NOTE_OCTAVES
        if len(upper) == 3 and upper[:2] in Song._PITCH_NAMES and upper[2].isdigit() and lo <= int(upper[2]) <= hi:
            return upper
        specials = ''.join(f", '{special}'" for special in self._NOTE_SPECIALS)
        raise ValueError(f"Invalid {self.file_extension.upper()} note {period!r}: expected a note from C-{lo} to "
                         f"B-{hi} such as 'C-{(lo + hi + 1) // 2}'{specials}, or '' for none.")

    _EFFECT_COMMANDS_TEXT = ''   # how errors list the effect commands when they are not one range of letters

    def _canonical_effect(self, effect: str) -> str:
        """Return an effect as cells store it (``'f06'`` -> ``'F06'``), or raise ValueError if the format cannot store it."""
        if not isinstance(effect, str):
            raise TypeError(f"An effect must be a string such as {self._EFFECT_EXAMPLE!r} (got {effect!r}).")
        text = effect.strip()
        if text == '':
            return ''
        command = _unnamed_effect_command(text[0])
        letter_idx = None if command is None else command - self._FIRST_EFFECT_COMMAND
        if letter_idx is not None and 0 <= letter_idx < len(self._EFFECT_LETTERS):
            text = self._EFFECT_LETTERS[letter_idx] + text[1:]  # a command that has a letter is stored as it
            command = None
        unnamed = command is not None
        text = (text[0] if unnamed else text[0].upper()) + text[1:].upper()
        command_ok = text[0] in self._EFFECT_LETTERS or (unnamed and self._UNNAMED_EFFECTS)
        if len(text) != 3 or not command_ok or not _HEX_DIGITS.issuperset(text[1:]):
            commands = self._EFFECT_COMMANDS_TEXT or f"{self._EFFECT_LETTERS[0]}-{self._EFFECT_LETTERS[-1]}"
            raise ValueError(f"Invalid {self.file_extension.upper()} effect {effect!r}: expected a command "
                             f"{commands} and two hex digits, e.g. {self._EFFECT_EXAMPLE!r}, or '' for none.")
        return text

    def _check_cell_instrument(self, instrument_idx: int) -> None:
        """Raise ValueError if a cell cannot hold this sample/instrument number."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"A {self._CELL_INSTRUMENT_KIND} number must be an int (got {instrument_idx!r}).")
        if not 0 <= instrument_idx <= self._CELL_INSTRUMENT_MAX:
            raise ValueError(f"Invalid {self._CELL_INSTRUMENT_KIND} number {instrument_idx} "
                             f"(expected 1-{self._CELL_INSTRUMENT_MAX}, or 0 for none).")

    def set_effect(self, sequence_idx: int, channel: int, row: int, effect: str = "", *, column: str = 'effect'):
        """
        Writes a given effect in the given pattern, channel and row.
        Does not touch the period or sample, if present.

        :param sequence_idx: The 0-based sequence index to write to.
        :param channel: The channel index to write to, 0-based.
        :param row: The row index to write to, 0-based.
        :param effect: The desired effect, e.g. "ED1".
        :param column: The effect column to write (keyword only): ``'effect'`` (default), or
            ``'effect2'`` in formats whose cells have a second one (ULT, IMF, DBM, MDL; the same as
            ``set_effect2``), ``'effect3'`` / ``'effect4'`` in AMS and MED.
        :return: None.
        :raises ValueError: The format cannot store ``effect``, or has no such column.
        """
        if column != 'effect':
            self._check_effect_column(column)
            if column == 'effect2':
                self.set_effect2(sequence_idx, channel, row, effect)
                return
        effect = self._canonical_effect(effect)
        pat = self._get_sequence_pattern(sequence_idx)
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels-1}).")
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        setattr(pat.data[channel][row], column, effect)
        self._on_mutation()

    @staticmethod
    def note_in_range(note_str: str, lo: str | int, hi: str | int) -> bool:
        """
        Return True if a note falls within an inclusive note range.

        All inputs may be either tracker note strings such as ``C-4`` or raw
        numeric note indices.

        :param note_str: The note to test.
        :param lo: Lower inclusive bound.
        :param hi: Upper inclusive bound.
        :return: True if ``note_str`` is within ``[lo, hi]``.
        """
        def number(note: str | int) -> int:
            # Integers are note_to_index() values (C-1 = 0); notes may be C-0 to B-9.
            return note + 12 if isinstance(note, int) else Song._note_number(note)

        return number(lo) <= number(note_str) <= number(hi)

    @staticmethod
    def transpose_note(note_str: str, semitones: int) -> str:
        """
        Transposes a note string by the given number of semitones, within ``C-0`` to ``B-9``.

        Empty cells, ``off`` / ``cut`` / ``fade`` and SoundFX ``stp`` / ``brk`` are returned unchanged.
        Whether a format's cells hold the result is checked when it is written
        (``set_note``); :meth:`transpose` keeps notes in the format's range.

        :raises IndexError: The result is outside ``C-0`` to ``B-9``.
        """
        if note_str in ('', 'off', 'cut', 'fade', 'stp', 'brk'):
            return note_str  # empty cells, note off / cut / fade and SoundFX stop / break have no pitch
        new_number = Song._note_number(note_str) + semitones
        if not 0 <= new_number < 120:
            raise IndexError(f"Transposing {note_str} by {semitones} semitones leaves the note range C-0 to B-9.")
        return f"{Song.PERIOD_SEQ[new_number % 12]}{new_number // 12}"

    def _sample_seconds(self, sample, what: str, rate: float, period: str | None, reference: str) -> float:
        """Seconds a sample plays at ``period`` (None: ``reference``), given the ``rate`` the
        ``reference`` note plays it at (other notes scaled by equal temperament).

        ``period`` must be a note of the format (``_canonical_note``). Counts frames
        without decoding pending data.
        """
        if period is None:
            period = reference
        try:
            note = self._canonical_note(period)
            semitones = Song._note_number(note) - Song._note_number(reference)
        except (ValueError, TypeError):
            raise _InvalidNote(f"Invalid note {period!r} for a {type(self).__name__} sample "
                               f"(expected a note of the format, e.g. {reference!r}).") from None
        frames = sample._frame_count()
        if frames == 0:
            raise ValueError(f"{what} has no waveform data")
        return frames / (rate * 2 ** (semitones / 12))

    @staticmethod
    def _note_number(note: object) -> int:
        """``octave * 12 + semitone`` of a note from ``C-0`` (0) to ``B-9`` (119)."""
        text = note.strip().upper() if isinstance(note, str) else ''
        if len(text) != 3 or text[:2] not in Song._PITCH_NAMES or not text[2].isdigit():
            raise ValueError(f"Invalid note {note!r} (expected C-0 to B-9, e.g. 'C-4' or 'F#3').")
        return Song.PERIOD_SEQ.index(text[:2]) + 12 * int(text[2])

    @property
    def _effect_format(self) -> str:
        """The format whose effect commands the song's cells use: ``file_extension``, except STX, which uses STM's."""
        return _effects._check_format(self.file_extension)

    def _get_sequence_pattern(self, sequence_idx: int):
        """Return the concrete pattern referenced by a sequence position.

        :param sequence_idx: 0-based index into ``pattern_seq``.
        :return: The concrete pattern object referenced by that sequence entry.
        """
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")
        pattern_idx = self.pattern_seq[sequence_idx]
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Order {sequence_idx} names pattern {pattern_idx}, which the song does not have "
                             f"({self._patterns_text()}), so the order plays no rows.")
        return self.patterns[pattern_idx]

    def _check_same_format(self, src: 'Song', method: str) -> None:
        """Raise TypeError unless ``src`` is a song of this song's format."""
        if type(src) is not type(self):
            raise TypeError(f"{method} needs a {type(self).__name__} source, got {type(src).__name__}: "
                            "samples, instruments and patterns differ between formats.")

    # Channels muted in memory, for formats with no mute flag (IT, S3M and FAR store one).
    _muted_channels: frozenset[int] = frozenset()

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Mute (``False``) or unmute a channel, keeping its notes.

        MOD, XM, MTM, DIGI, OKT, SFX, STP, STM, STX, 669, PTM, ULT, DBM and AMS files have nowhere
        to store a mute, so there it lives in memory only: :meth:`render` leaves the channel's notes out (keeping its
        speed, tempo and jump effects, as a tracker's mute does), while
        :meth:`save`, the timing and the analysis calls still see every note.
        Copies keep the mute. S3M, IT, MPTM, FAR, IMF and MDL store the mute in the file.

        :param channel: 0-based channel index.
        """
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        muted = set(self._muted_channels)
        if enabled:
            muted.discard(channel)
        else:
            muted.add(channel)
        self._muted_channels = frozenset(muted)

    def is_channel_enabled(self, channel: int) -> bool:
        """Return False if the channel is muted (see :meth:`set_channel_enabled`)."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        return channel not in self._muted_channels

    def _channel_inserted(self, channel: int) -> None:
        """Keep in-memory mutes on the same channels after a channel is inserted at ``channel``."""
        if self._muted_channels:
            self._muted_channels = frozenset(c + (c >= channel) for c in self._muted_channels)

    def _channel_removed(self, channel: int) -> None:
        """Keep in-memory mutes on the same channels after ``channel`` is removed."""
        if self._muted_channels:
            self._muted_channels = frozenset(c - (c > channel) for c in self._muted_channels if c != channel)

    def _render_source(self) -> 'Song':
        """The song render() plays: a copy without the muted channels' notes, if any are muted."""
        muted = [c for c in sorted(self._muted_channels) if c < self.n_channels]
        if not muted:
            return self
        song = self.copy()
        for channel in muted:
            song.clear_channel_notes(channel)
        return song

    def mute_channel(self, channel: int) -> None:
        """Deprecated alias of :meth:`clear_channel_notes` (it removes the channel's notes).

        For a reversible mute that keeps the notes, use :meth:`set_channel_enabled`.
        """
        warnings.warn(
            "mute_channel() removes the channel's notes; it is deprecated in favour of "
            "clear_channel_notes() (or set_channel_enabled(channel, False) for a reversible mute).",
            DeprecationWarning,
            stacklevel=2,
        )
        self.clear_channel_notes(channel)

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes and channel effects, keeping global effects (format-specific)."""
        raise NotImplementedError

    def _global_effect_kind(self, effect) -> str:
        """Return which global effect ``effect`` is (e.g. ``'B'``, ``'SB'``), or ``''`` if it is channel-local.

        MOD/XM ``Fxx`` is reported as ``'F:speed'`` or ``'F:tempo'``, since one
        letter covers both.
        """
        effect = self._effect_text(effect).strip().upper()
        if len(effect) < 2:
            return ''
        if effect[:2] in self.GLOBAL_EFFECTS:
            return effect[:2]
        if effect[0] not in self.GLOBAL_EFFECTS:
            return ''
        fmt = self._effect_format
        if fmt in _effects._SHARED_SPEED_TEMPO and effect[0] == _effects.EFFECT_CODES[fmt]['speed'][0]:
            try:
                return 'F:speed' if int(effect[1:], 16) < 0x20 else 'F:tempo'
            except ValueError:
                return 'F'
        return effect[0]

    def _preserved_effect(self, effect: str) -> str:
        """Return ``effect`` if it is a global effect (see ``GLOBAL_EFFECTS``), else ``''``."""
        effect = self._effect_text(effect)
        return effect if self._global_effect_kind(effect) else ''


class _PlaceholderPatterns(Song):
    """A song whose loader can add placeholder patterns (S3M family, DIGI, OKT, IMF, STP).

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
