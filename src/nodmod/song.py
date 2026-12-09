"""
Abstract base class for tracker song formats.

The Song class defines the common interface for all tracker formats (MOD, XM, etc.).
Format-specific implementations are in modsong.py, xmsong.py, etc.
"""

import array
import copy
import dataclasses
import functools
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from abc import ABC, abstractmethod
from typing import Any
from difflib import SequenceMatcher

from .effects import EFFECT_CODES, _unnamed_effect_command, decode_effect, format_named_effect
from . import effects as _effects
from .playback import TimingSetup, simulate
from .types import Note, Sample
from .pcm import _integer_width, as_pcm, pcm_to_floats
from . import scaling as _scaling
from .views import CellView, EffectView, PlaybackRowView, RowView, SampleView, SongDifference, SongView

__all__ = ['Song']


_EFFECT_HELPER_ARGS = """

        Arguments: ``sequence_idx`` is the order-list position (as in
        ``set_note``), ``channel`` and ``row`` are 0-based. Values are plain
        integers (the helper writes the effect's hexadecimal text). The effect
        is written into the stored pattern, so every order position that plays
        that pattern changes. Out-of-range values raise ``ValueError``; effects
        the format lacks raise ``NotImplementedError``.

        ``if_occupied`` (keyword only) says what to do when the cell already holds
        another effect:

        - ``'replace'`` (default): overwrite it, except a global effect of another
          kind (speed, tempo, jump, break, loop, row delay, global volume), which
          raises ``ValueError`` instead of being lost.
        - ``'raise'``: raise ``ValueError``.
        - ``'volume_column'``: write the effect into the cell's volume column
          instead (XM, IT), when that column is free and has the exact same
          effect: volume, volume slides, fine volume slides, panning slides,
          portamento (IT), tone portamento, and vibrato with speed 0 (depth
          only). Values of 0 ("repeat the last one") cannot move there, as the
          volume column does not remember them. Otherwise ``ValueError``.
        - ``'free_channel'``: write it on the same row of the first channel to
          the right (then to the left) whose effect column is free. Only for
          global effects, which work from any channel; others raise ``ValueError``.

        The helpers return the channel written to, or ``None`` when the effect
        went into the volume column.
        """


_IF_OCCUPIED = ('replace', 'raise', 'volume_column', 'free_channel')


@functools.lru_cache(maxsize=8192)
def _parse_effect(effect: str, upper: bool) -> tuple[str, int] | None:
    """``'F06'`` -> ``('F', 6)`` (see Song._timing_effect); cached, as songs repeat the same few effects."""
    try:
        return (effect[0].upper() if upper else effect[0]), int(effect[1:], 16)
    except ValueError:
        return None

# IT volume-column tone portamento: speeds for gx (x = index).
_IT_VOLUME_TONE_PORTAMENTO = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)

ORDER_SKIP_MARKER = 0xFE  # S3M/IT "+++": an order entry that is skipped when playing
ORDER_END_MARKER = 0xFF   # S3M/IT "---": the end of the song


def _rebuild_order_list(raw: list[int], seq: list[int]) -> list[int]:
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
    end = raw.index(ORDER_END_MARKER) if ORDER_END_MARKER in raw else len(raw)
    head, tail = raw[:end], raw[end:]
    old = [order for order in head if order != ORDER_SKIP_MARKER]
    if old == list(seq):
        return list(raw)
    # skips[i]: the +++ entries before old[i]; skips[-1]: those after the last order.
    skips: list[list[int]] = [[]]
    for order in head:
        if order == ORDER_SKIP_MARKER:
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


_OPENMPT_UNCUT_FRAMES = 0x40000


def _frames_to_load(frames: int, bytes_left: int, bytes_per_frame: int) -> int:
    """How many of a sample's ``frames`` OpenMPT loads when ``bytes_left`` bytes of the file follow its start.

    Samples of up to 0x40000 frames keep their length, and a part past the end
    of the file is silent (ProTracker modules rely on this). Longer ones keep
    only the frames the file holds, so that a damaged length cannot claim
    gigabytes (OpenMPT's ``SampleIO::ReadSample``).
    """
    if frames <= _OPENMPT_UNCUT_FRAMES:
        return frames
    return min(frames, -(-max(bytes_left, 0) // bytes_per_frame))


def _cut_sample_text(what: str, frames: int, kept: int) -> str:
    return (f"{what} claims {frames} frames, but the file ends after {kept}; "
            "only those are loaded, as OpenMPT does.")


class _InvalidNote(ValueError, KeyError):
    """A note a sample-rate or duration query cannot use.

    A ``ValueError``, and a ``KeyError`` too, as MOD's period lookup raised before.
    """
    __str__ = Exception.__str__


def _user_stacklevel() -> int:
    """Return the ``warnings.warn`` stacklevel of the first caller outside nodmod (for the caller of this function's caller)."""
    package_dir = os.path.dirname(os.path.abspath(__file__))
    frame, level = sys._getframe(1), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package_dir + os.sep):
        frame, level = frame.f_back, level + 1
    return level


def _encode_name(text: str, length: int, pad: int = 0) -> bytes:
    """Encode a song, sample or instrument name into a fixed-width file field.

    Module names are 8-bit text: characters outside Latin-1 are written as ``?``
    (with a warning, so the loss is not silent), and longer names are cut.
    """
    raw = text.encode('latin-1', errors='replace')
    if raw.count(b'?') > text.count('?'):
        warnings.warn(f"Name {text!r} has characters module files cannot store; they are saved as '?'.",
                      UserWarning, stacklevel=_user_stacklevel())
    return raw[:length].ljust(length, bytes([pad]))


def _effect_helper(method):
    """Mark a public effect helper: document it, check ``if_occupied`` and accept the old ``pattern=`` keyword.

    The helper itself takes ``if_occupied`` (keyword only), passes it to the
    writer and returns the channel written to (``None`` for the volume column).

    The first argument of the effect helpers is an order-list (sequence)
    position, like ``set_note``'s ``sequence_idx``; before 1.0.9 it was called
    ``pattern``. Positional calls are unaffected; ``pattern=`` keeps working
    with a ``DeprecationWarning``.
    """
    @functools.wraps(method)
    def wrapper(self, *args, if_occupied: str = 'replace', **kwargs):
        if if_occupied not in _IF_OCCUPIED:
            raise ValueError(f"Invalid if_occupied {if_occupied!r} (expected one of {', '.join(_IF_OCCUPIED)}).")
        if 'pattern' in kwargs:
            if 'sequence_idx' in kwargs:
                raise TypeError(f"{method.__name__}() got both 'pattern' and 'sequence_idx'.")
            warnings.warn(
                f"{method.__name__}(pattern=...) is deprecated; use sequence_idx=... "
                "(it is an order-list position, not a pattern index).",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs['sequence_idx'] = kwargs.pop('pattern')
        return method(self, *args, if_occupied=if_occupied, **kwargs)
    wrapper.__doc__ = (method.__doc__ or '').rstrip() + _EFFECT_HELPER_ARGS
    return wrapper



class _DiffFull(Exception):
    """Raised inside Song.diff once max_differences are found."""


class _DiffCollector:
    """Collects Song.diff results, walking nested values field by field."""

    def __init__(self, limit: int | None, waveforms: bool):
        self.items: list[SongDifference] = []
        self.limit = limit
        self.waveforms = waveforms

    def add(self, section: str, index: tuple, field: str, a: Any, b: Any) -> None:
        self.items.append(SongDifference(section, index, field, a, b))
        if self.limit is not None and len(self.items) >= self.limit:
            raise _DiffFull

    def item_fields(self, item: Any) -> dict[str, Any]:
        """An instrument's or sample's public fields, minus file-layout ones."""
        fields = {name: value for name, value in vars(item).items()
                  if not name.startswith('_') and name not in Song._DIFF_SKIP_ITEM}
        for name in ('waveform', 'waveform_right'):  # sample properties (data decoded when read)
            if self.waveforms and name not in fields and isinstance(getattr(type(item), name, None), property):
                fields[name] = getattr(item, name)
        return fields

    def compare_items(self, section: str, prefix: tuple, list_a: list, list_b: list) -> None:
        for k in range(max(len(list_a), len(list_b))):
            index = prefix + (k + 1,)
            if k >= len(list_a) or k >= len(list_b):
                self.add(section, index, 'present', k < len(list_a), k < len(list_b))
            else:
                self.compare_fields(section, index, self.item_fields(list_a[k]), self.item_fields(list_b[k]))

    def compare_fields(self, section: str, index: tuple, a: dict, b: dict) -> None:
        for name in list(a) + [n for n in b if n not in a]:
            self.compare_value(section, index, name, a.get(name), b.get(name))

    def compare_value(self, section: str, index: tuple, field: str, a: Any, b: Any) -> None:
        if a is b:
            return
        if isinstance(a, (array.array, bytes, bytearray, memoryview)) and isinstance(b, type(a)):
            if not field.startswith('waveform') or self.waveforms:
                self._compare_buffer(section, index, field, a, b)
            return
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                self.add(section, index, field, a, b)
                return
            if a == b:
                return
            for k, (x, y) in enumerate(zip(a, b)):
                self.compare_value(section, index, f"{field}[{k}]", x, y)
            return
        if hasattr(a, '__dict__') and type(a) is type(b) and not isinstance(a, type):
            for name, value in vars(a).items():
                if not name.startswith('_'):
                    self.compare_value(section, index, f"{field}.{name}", value, getattr(b, name, None))
            return
        if a != b:
            self.add(section, index, field, a, b)

    def _compare_buffer(self, section: str, index: tuple, field: str, a: Any, b: Any) -> None:
        if len(a) != len(b):
            self.add(section, index, f"{field}.length", len(a), len(b))
        elif a != b:
            k = next(k for k, (x, y) in enumerate(zip(a, b)) if x != y)
            self.add(section, index, f"{field}[{k}]", a[k], b[k])


class Song(ABC):
    """
    A song is a collection of patterns played in a specific sequence, possibly with repetitions.
    Songs can be loaded from file (e.g., MOD, XM format) or composed from scratch.
    
    Note: Sample/instrument storage is format-specific:
    - MODSong stores samples directly (notes reference samples)
    - XMSong stores instruments (notes reference instruments, which contain samples)
    """

    PERIOD_SEQ = ['C-', 'C#', 'D-', 'D#', 'E-', 'F-', 'F#', 'G-', 'G#', 'A-', 'A#', 'B-']
    # Effects that act on the whole song rather than on their channel: song
    # timing and order (speed, tempo, jumps, breaks, pattern loops, row delays)
    # and global settings (global volume, the Amiga filter). They survive note
    # edits (``set_note`` without an effect, ``clear_channel_notes``), and the
    # effect helpers refuse to replace them with a different command. Entries
    # are command letters or two-character prefixes (``E6`` = ``E6x``).
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'E0', 'E6', 'EE'})  # MOD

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
            n_samples=sum(1 for smp in self._all_samples() if smp._frame_count() > 0),
            n_instruments=len(getattr(self, 'instruments', [])),
            n_used_samples=len(self.get_used_samples()),
            n_used_instruments=len(used_instruments),
        )

    def _all_samples(self) -> list:
        """Every stored sample (XM: those of every instrument)."""
        return list(self.samples)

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
        if max_differences is not None and max_differences < 1:
            raise ValueError(f"Invalid max_differences {max_differences!r} (expected >= 1 or None).")
        found = _DiffCollector(max_differences, waveforms)
        try:
            self._diff_into(other, found)
        except _DiffFull:
            pass
        return found.items

    def _diff_fields(self) -> dict[str, Any]:
        out = {name: value for name, value in vars(self).items()
               if not name.startswith('_') and name not in self._DIFF_SKIP}
        for name, public in self._DIFF_PRIVATE.items():
            out[public] = getattr(self, name, None)
        raw = out.get('order_list_raw')
        if raw:  # a missing end marker and a trailing 0xFF mean the same (save adds one)
            end = len(raw)
            while end and raw[end - 1] == ORDER_END_MARKER:
                end -= 1
            out['order_list_raw'] = raw[:end]
        return out

    def _diff_into(self, other: 'Song', found: '_DiffCollector') -> None:
        found.compare_fields('song', (), self._diff_fields(), other._diff_fields())
        # Patterns and cells.
        for p in range(max(len(self.patterns), len(other.patterns))):
            if p >= len(self.patterns) or p >= len(other.patterns):
                found.add('pattern', (p,), 'present', p < len(self.patterns), p < len(other.patterns))
                continue
            pa, pb = self.patterns[p], other.patterns[p]
            if (pa.n_rows, pa.n_channels) != (pb.n_rows, pb.n_channels):
                if pa.n_rows != pb.n_rows:
                    found.add('pattern', (p,), 'n_rows', pa.n_rows, pb.n_rows)
                if pa.n_channels != pb.n_channels:
                    found.add('pattern', (p,), 'n_channels', pa.n_channels, pb.n_channels)
                continue
            for c, (column_a, column_b) in enumerate(zip(pa.data, pb.data)):
                for r, (na, nb) in enumerate(zip(column_a, column_b)):
                    if na is not nb and vars(na) != vars(nb):
                        found.compare_fields('cell', (p, c, r), vars(na), vars(nb))
        # Instruments (XM keeps its samples in them), then samples.
        instruments_a, instruments_b = getattr(self, 'instruments', []), getattr(other, 'instruments', [])
        for i in range(max(len(instruments_a), len(instruments_b))):
            if i >= len(instruments_a) or i >= len(instruments_b):
                found.add('instrument', (i + 1,), 'present', i < len(instruments_a), i < len(instruments_b))
                continue
            ia, ib = instruments_a[i], instruments_b[i]
            nested = isinstance(getattr(ia, 'samples', None), list)
            fields_a, fields_b = found.item_fields(ia), found.item_fields(ib)
            if nested:
                fields_a.pop('samples', None)
                fields_b.pop('samples', None)
            found.compare_fields('instrument', (i + 1,), fields_a, fields_b)
            if nested:
                found.compare_items('sample', (i + 1,), ia.samples, ib.samples)
        if hasattr(self, 'samples'):
            found.compare_items('sample', (), self.samples, other.samples)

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
            self.order_list_raw = _rebuild_order_list(raw, self.pattern_seq)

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
        sequence_idx: int,
        pattern_idx: int,
        row: int,
        channel: int,
        note,
    ) -> CellView:
        """Build one immutable cell snapshot from a concrete note object."""
        vol_cmd = getattr(note, 'vol_cmd', None)
        if vol_cmd == '':
            vol_cmd = None
        vol_val = getattr(note, 'vol_val', None)
        if not isinstance(vol_val, int) or vol_val < 0:
            vol_val = None
        volume = getattr(note, 'volume', None)
        if not isinstance(volume, int) or volume < 0:
            volume = None
        return CellView(
            sequence_idx=sequence_idx,
            pattern_idx=pattern_idx,
            row=row,
            channel=channel,
            instrument_idx=getattr(note, 'instrument_idx', 0),
            period=getattr(note, 'period', ''),
            effect=getattr(note, 'effect', ''),
            vol_cmd=vol_cmd,
            vol_val=vol_val,
            volume=volume,
        )

    def iter_cells(self, *, sequence_only: bool = True):
        """Yield immutable cell snapshots in deterministic sequence,row,channel order.

        Notes:
        - For most formats this is a direct snapshot of stored note cells.
        - Subclasses may override this method to expose format-specific
          interpreted views (for example MOD effective sample-memory semantics).
        """
        for sequence_idx, pattern_idx in self._iter_pattern_entries(sequence_only):
            pat = self.patterns[pattern_idx]
            data = pat.data
            for row in range(pat.n_rows):
                for channel in range(pat.n_channels):
                    note = data[channel][row]
                    yield self._make_cell_view(
                        sequence_idx=sequence_idx,
                        pattern_idx=pattern_idx,
                        row=row,
                        channel=channel,
                        note=note,
                    )

    def iter_rows(self, *, sequence_only: bool = True, reachable_only: bool = False):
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
    ):
        """Yield immutable effect snapshots in deterministic sequence,row,channel order.

        With ``decoded=True`` each effect is decoded for the song's format (see
        ``nodmod.decode_effect``): command, argument, nibbles and, for extended
        commands (``Exy``, XM ``Xxy``, S3M/IT ``Sxy``), ``extended_cmd``, and what
        it does: ``name`` (as in ``EFFECT_CODES``, e.g. ``'vibrato'``) and ``value``.
        Effects the format cannot store have ``None`` fields.
        """
        for cell in self.iter_cells(sequence_only=sequence_only):
            raw = cell.effect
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
                    info = decode_effect(raw, self._effect_format)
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
                sequence_idx=cell.sequence_idx,
                pattern_idx=cell.pattern_idx,
                row=cell.row,
                channel=cell.channel,
                raw=raw,
                command=command,
                arg=arg,
                x=x,
                y=y,
                extended_cmd=extended_cmd,
                name=name,
                value=value,
            )

    def decode_effect(self, effect: str):
        """Decode an effect of this song's format: command, nibbles, and its ``name`` and ``value``.

        Same as ``nodmod.decode_effect(effect, song.file_extension)``; see ``EffectInfo``.
        """
        return decode_effect(effect, self._effect_format)

    def iter_samples(self, *, include_empty: bool = True):
        """Yield immutable sample-slot snapshots for song formats with direct sample banks."""
        if not hasattr(self, 'samples'):
            return
        sample_slots = getattr(self, 'samples')
        if not isinstance(sample_slots, list):
            return
        for sample_idx, sample in enumerate(sample_slots, start=1):
            length = sample._frame_count() if hasattr(sample, '_frame_count') else len(getattr(sample, 'waveform', []))
            if not include_empty and length == 0:
                continue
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

    def _iter_notes_by_scope(self, scope: str):
        """Yield note objects under the requested row-visibility scope."""
        if scope == "sequence":
            for _, pattern_idx in self._iter_pattern_entries(sequence_only=True):
                if pattern_idx < 0 or pattern_idx >= len(self.patterns):
                    continue
                pat = self.patterns[pattern_idx]
                for row in range(pat.n_rows):
                    for channel in range(pat.n_channels):
                        yield pat.data[channel][row]
            return

        for played_row in self.iter_playback_rows():
            pattern_idx = played_row.pattern_idx
            if pattern_idx < 0 or pattern_idx >= len(self.patterns):
                continue
            pat = self.patterns[pattern_idx]
            row = played_row.row
            if row < 0 or row >= pat.n_rows:
                continue
            for channel in range(pat.n_channels):
                yield pat.data[channel][row]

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
    def get_tick_duration(bpm: int) -> float:
        """
        Returns the duration of a single tick in seconds, given the tempo in BPM.
        A tick is the smallest unit of time in a song.
        When the music is played, each row is played for a number of ticks (called 'speed').

        :param bpm: The tempo in beats per minute.
        :return: The duration of a single tick in seconds.
        """

        return 2.5 / bpm  # See the 'Classic' tempo mode at https://wiki.openmpt.org/Manual:_Song_Properties

    def _read_module(self, fname: str) -> bytes:
        """The bytes of the file to load: those :func:`load_song` already read, or the file's (#92)."""
        preloaded = self.__dict__.pop('_preloaded', None)
        if preloaded is not None and preloaded[0] == fname:
            return preloaded[1]
        with open(fname, 'rb') as handle:
            return handle.read()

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
        if pitch not in Song.PERIOD_SEQ:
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
    def artist_songname_from_filename(filename: str):
        """Split a filename of the form 'artist - title.ext' into metadata fields."""
        filename = os.path.basename(filename)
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
    def save(self, fname: str, verbose: bool = False):
        """
        Saves the song to a file in its native format.

        :param fname: Complete file path.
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

    # S3M/IT tempo slides (T0x/T1x) change the tempo tick by tick, as in real
    # playback. OpenMPT's *reported* song length instead charges every tick of a
    # row at the tempo reached at the end of the row; False reproduces that
    # estimate (used by the corpus checks against ``openmpt123 --info``).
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
    ):
        """Yield the rows that play, in order, with source coordinates and timing.

        Follows the order list, jumps, breaks, pattern loops and row delays the
        way the format's tracker does (as emulated by OpenMPT; see
        :mod:`nodmod.playback`), and stops where the song starts repeating.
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
    _resolve_cell_instrument = None

    def get_song_duration(self) -> float:
        """
        Returns the duration of the song in seconds.

        :return: The song duration in seconds.
        """
        
        timestamps = self.timestamp()
        if not timestamps or not timestamps[-1]:
            return 0.0
        return timestamps[-1][-1][0]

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
            'duration_seconds': self.get_song_duration() if timestamps else 0.0,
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
            for row in range(pat.n_rows):
                row_text = ""
                for channel in range(pat.n_channels):
                    row_text += f"| {pat.data[channel][row]} "
                lines.append(f"{row_text}|")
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

    @abstractmethod
    def get_effective_row_count(self, sequence_idx: int) -> int:
        """
        Returns the effective number of rows that get played in a pattern.
        Accounts for position jumps, loops, and breaks.

        TODO: do a separate version for the entire song

        :param sequence_idx: The 0-based sequence index to inspect.
        :return: The effective number of rows that gets played in the pattern.
        """
        pass


    def add_to_sequence(self, pattern_idx: int, sequence_position: int | None = None) -> None:
        """
        Inserts an existing 0-based pattern pool index into the song sequence.

        :param pattern_idx: The 0-based pattern pool index to insert.
        :param sequence_position: The 0-based insertion position in `pattern_seq`, or None to append.
        """
        if pattern_idx < 0 or pattern_idx >= len(self.patterns):
            raise IndexError(f"Invalid pattern index {pattern_idx} (expected 0-{len(self.patterns)-1}).")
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
            if not isinstance(idx, int):
                raise ValueError(f"Invalid pattern index {idx} (expected int).")
            if idx < 0 or idx >= len(self.patterns):
                raise IndexError(f"Invalid pattern index {idx} (expected 0-{len(self.patterns)-1}).")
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
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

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
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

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
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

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
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")
        self.patterns.append(copy.deepcopy(self.patterns[self.pattern_seq[sequence_idx]]))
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
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")

        self.patterns.append(copy.deepcopy(self.patterns[self.pattern_seq[sequence_idx]]))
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
            raise IndexError(f"Invalid source pattern index {src_pattern_idx} (expected 0-{len(src_song.patterns)-1}).")
        pat = copy.deepcopy(src_song.patterns[src_pattern_idx])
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

        pat.data[channel][row] = Note(sample_idx, period, effect)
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
        range common to both source and destination patterns.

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
        for channel in range(dst_pat.n_channels):
            dst_pat.data[channel][dst_row] = type(dst_pat.data[channel][dst_row])()
        for channel in range(min(src_pat.n_channels, dst_pat.n_channels)):
            dst_pat.data[channel][dst_row] = copy.deepcopy(src_pat.data[channel][src_row])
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
        for channel in range(pat.n_channels):
            old_rows = pat.data[channel]
            new_rows = [type(old_rows[row])() for row in range(pat.n_rows)]
            for row, note in enumerate(old_rows):
                new_row = row + delta_rows
                if 0 <= new_row < pat.n_rows:
                    new_rows[new_row] = copy.deepcopy(note)
            pat.data[channel] = new_rows
        self._on_mutation()

    def copy_channel_data(self, src_sequence_idx: int, src_channel: int, dst_sequence_idx: int, dst_channel: int):
        """
        Copies one channel's note data to another channel, across the same or different patterns.
        """
        src_pat = self._get_sequence_pattern(src_sequence_idx)
        dst_pat = self._get_sequence_pattern(dst_sequence_idx)
        if src_channel < 0 or src_channel >= src_pat.n_channels:
            raise IndexError(f"Invalid source channel index {src_channel} (expected 0-{src_pat.n_channels-1}).")
        if dst_channel < 0 or dst_channel >= dst_pat.n_channels:
            raise IndexError(f"Invalid destination channel index {dst_channel} (expected 0-{dst_pat.n_channels-1}).")
        dst_pat.data[dst_channel] = [type(dst_pat.data[dst_channel][row])() for row in range(dst_pat.n_rows)]
        for row in range(min(src_pat.n_rows, dst_pat.n_rows)):
            dst_pat.data[dst_channel][row] = copy.deepcopy(src_pat.data[src_channel][row])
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

        changes = []  # (note object, new note text)
        for pattern_idx in targets:
            pat = self.patterns[pattern_idx]
            # Notes without a number play the channel's last one; read it at the
            # pattern's first order position (the order the song reaches it in).
            first_pos = self.pattern_seq.index(pattern_idx) if pattern_idx in self.pattern_seq else None
            data = pat.data
            for channel in range(pat.n_channels):
                if wanted_channels is not None and channel not in wanted_channels:
                    continue
                for row in range(pat.n_rows):
                    if wanted_rows is not None and row not in wanted_rows:
                        continue
                    note = data[channel][row]
                    text = note.period
                    if len(text) != 3 or text[:2] not in Song.PERIOD_SEQ:
                        continue  # empty, off, cut, fade
                    if wanted_instruments is not None:
                        number = note.instrument_idx
                        if number == 0 and first_pos is not None:
                            number = self.get_note(first_pos, row, channel).instrument_idx
                        if number not in wanted_instruments:
                            continue
                    index = int(text[2]) * 12 + Song.PERIOD_SEQ.index(text[:2]) + semitones
                    if not lowest <= index <= highest:
                        if out_of_range == 'skip':
                            continue
                        if out_of_range == 'raise':
                            raise ValueError(
                                f"Pattern {pattern_idx}, row {row}, channel {channel}: {text} moved by {semitones} "
                                f"leaves the {self.file_extension.upper()} range {lowest_text} to {highest_text} "
                                f"(nothing was changed; out_of_range='clamp' or 'skip' handle such notes).")
                        index = min(max(index, lowest), highest)
                    changes.append((note, f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"))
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
        to match, so the song plays the same.
        """
        n = len(self.patterns)
        raw = getattr(self, 'order_list_raw', None)
        refs = list(self.pattern_seq) + [v for v in (raw or []) if v < ORDER_SKIP_MARKER]
        used = sorted({p for p in refs if 0 <= p < n}) or list(range(min(n, 1)))
        mapping = {old: new for new, old in enumerate(used)}
        if len(used) == n:
            return mapping
        self.patterns = [self.patterns[old] for old in used]
        self.pattern_seq = [mapping.get(p, p) for p in self.pattern_seq]  # missing patterns stay missing
        if raw is not None:
            self.order_list_raw = [mapping.get(v, v) if v < ORDER_SKIP_MARKER else v for v in raw]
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
        found = {note.instrument_idx for pat in self.patterns for column in pat.data for note in column}
        return sorted(v for v in found if 1 <= v <= highest)

    def _renumber_notes(self, mapping: dict[int, int]) -> None:
        """Rewrite every note's sample/instrument number through ``mapping``."""
        for pat in self.patterns:
            for column in pat.data:
                for note in column:
                    if note.instrument_idx in mapping:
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

    def _get_pcm(self, sample: Sample, normalized: bool, right: bool = False):
        """A copy of a sample's data: ``array('b')`` / ``array('h')``, or floats (see :mod:`nodmod.pcm`)."""
        data = sample.waveform
        if right:
            if getattr(sample, 'waveform_right', None) is None:
                raise ValueError("This sample is mono; it has no right channel.")
            data = sample.waveform_right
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

    def _set_pcm(self, target: Sample, pcm, sample_width: int | None) -> None:
        """Put new sample data into ``target``, keeping its name, volume, tuning and loop (cut to the new length)."""
        fmt = self.file_extension.upper()
        if sample_width is None and _integer_width(pcm) is None:
            sample_width = 2 if getattr(target, 'is_16bit', False) else 1  # the sample's own width
        data = as_pcm(pcm, sample_width)
        if data.typecode == 'h' and not hasattr(target, 'is_16bit'):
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

        :return: Notes on what did not scale exactly (empty when everything
            did): the song's duration is compared before and after.
        :raises ValueError: A tempo would leave the format's range (the song
            is not changed), or a MOD file plays with VBlank timing (every
            ``Fxx`` sets the speed, so it has no tempo).
        """
        return _scaling.scale_tempo(self, factor)

    def _check_tempo_scalable(self) -> None:
        """Raise if this song's tempo cannot be scaled (MOD: VBlank timing)."""

    def _check_tempo_scaled(self) -> None:
        """Raise (the change is undone) if the scaled song no longer times as before (MOD: now VBlank)."""

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """Return a function that sets the scaled starting tempo, or note why it cannot be set in ``errors``."""
        tempo = self.initial_tempo or 125
        new = _scaling.scaled(tempo, factor)
        lo = self._INITIAL_TEMPO_MIN
        if not lo <= new <= 255:
            errors.append(f"the starting tempo {tempo} would become {new} (expected {lo}-255)")
            return None
        return lambda: setattr(self, 'initial_tempo', new)

    _INITIAL_TEMPO_MIN = 32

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

    def set_effect_rc(self, sequence_idx: int, row: int, channel: int, effect: str = ""):
        """Write an effect using canonical coordinate order (sequence, row, channel)."""
        self.set_effect(sequence_idx, channel, row, effect)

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

    def _canonical_note(self, period: str) -> str:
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
        if len(upper) == 3 and upper[:2] in Song.PERIOD_SEQ and upper[2].isdigit() and lo <= int(upper[2]) <= hi:
            return upper
        specials = ''.join(f", '{special}'" for special in self._NOTE_SPECIALS)
        raise ValueError(f"Invalid {self.file_extension.upper()} note {period!r}: expected a note from C-{lo} to "
                         f"B-{hi} such as 'C-{(lo + hi + 1) // 2}'{specials}, or '' for none.")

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
        if len(text) != 3 or not command_ok or any(c not in '0123456789ABCDEF' for c in text[1:]):
            first, last = self._EFFECT_LETTERS[0], self._EFFECT_LETTERS[-1]
            raise ValueError(f"Invalid {self.file_extension.upper()} effect {effect!r}: expected a command "
                             f"{first}-{last} and two hex digits, e.g. {self._EFFECT_EXAMPLE!r}, or '' for none.")
        return text

    def _check_cell_instrument(self, instrument_idx: int) -> None:
        """Raise ValueError if a cell cannot hold this sample/instrument number."""
        if isinstance(instrument_idx, bool) or not isinstance(instrument_idx, int):
            raise TypeError(f"A {self._CELL_INSTRUMENT_KIND} number must be an int (got {instrument_idx!r}).")
        if not 0 <= instrument_idx <= self._CELL_INSTRUMENT_MAX:
            raise ValueError(f"Invalid {self._CELL_INSTRUMENT_KIND} number {instrument_idx} "
                             f"(expected 1-{self._CELL_INSTRUMENT_MAX}, or 0 for none).")

    def set_effect(self, sequence_idx: int, channel: int, row: int, effect: str = ""):
        """
        Writes a given effect in the given pattern, channel and row.
        Does not touch the period or sample, if present.

        :param sequence_idx: The 0-based sequence index to write to.
        :param channel: The channel index to write to, 0-based.
        :param row: The row index to write to, 0-based.
        :param effect: The desired effect, e.g. "ED1".
        :return: None.
        :raises ValueError: The format cannot store ``effect``.
        """
        effect = self._canonical_effect(effect)
        pat = self._get_sequence_pattern(sequence_idx)
        if channel < 0 or channel >= pat.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{pat.n_channels-1}).")
        if row < 0 or row >= pat.n_rows:
            raise IndexError(f"Invalid row index {row} (expected 0-{pat.n_rows-1}).")
        pat.data[channel][row].effect = effect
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

        Empty cells and ``off`` / ``cut`` / ``fade`` are returned unchanged.
        Whether a format's cells hold the result is checked when it is written
        (``set_note``); :meth:`transpose` keeps notes in the format's range.

        :raises IndexError: The result is outside ``C-0`` to ``B-9``.
        """
        if note_str in ('', 'off', 'cut', 'fade'):
            return note_str  # empty cells and note off / cut / fade have no pitch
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
    def _note_number(note: str) -> int:
        """``octave * 12 + semitone`` of a note from ``C-0`` (0) to ``B-9`` (119)."""
        text = note.strip().upper() if isinstance(note, str) else ''
        if len(text) != 3 or text[:2] not in Song.PERIOD_SEQ or not text[2].isdigit():
            raise ValueError(f"Invalid note {note!r} (expected C-0 to B-9, e.g. 'C-4' or 'F#3').")
        return Song.PERIOD_SEQ.index(text[:2]) + 12 * int(text[2])

    # Effect helpers
    #
    # Each helper validates its arguments, packs them into an effect parameter
    # and writes the format's own command, looked up by effect name in
    # ``nodmod.effects.EFFECT_CODES`` (for example vibrato is ``4xy`` in MOD/XM
    # and ``Hxy`` in S3M/IT). Effects a format lacks raise NotImplementedError.
    # Public helpers are wrapped by ``_effect_helper``, which documents their
    # (sequence_idx, channel, row) arguments and accepts the pre-1.0.9 name
    # ``pattern`` for ``sequence_idx``.

    def _write_named_effect(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                            if_occupied: str = 'replace') -> int | None:
        """Write the named effect with an already packed parameter value, following ``if_occupied``.

        Returns the channel written to, or ``None`` when the effect went into
        the volume column.

        Refuses to replace a global effect (speed, tempo, jump, break, loop,
        delay, global volume) with a different command: that would silently
        change the whole song. Replacing it with the same kind (e.g. a new
        tempo over an old one) is allowed.
        """
        new = format_named_effect(self._effect_format, name, value)
        current = self.get_note_raw(sequence_idx, row, channel).effect
        policy = if_occupied
        where = f"Sequence position {sequence_idx}, channel {channel}, row {row}"
        same_kind = bool(self._global_effect_kind(new)) and self._global_effect_kind(current) == self._global_effect_kind(new)
        if current and current != new and policy != 'replace' and not (policy == 'free_channel' and same_kind):
            if policy == 'raise':
                raise ValueError(f"{where} already holds {current}; not writing {new} (if_occupied='raise').")
            if policy == 'volume_column':
                self._write_in_volume_column(sequence_idx, channel, row, name, value, new)
                return None
            channel = self._free_effect_channel(sequence_idx, channel, row, new)
        else:
            current_kind = self._global_effect_kind(current)
            if current_kind and current_kind != self._global_effect_kind(new):
                raise ValueError(
                    f"{where} holds {current}, which affects the whole song; writing {new} there would remove it. "
                    "Use a free channel (if_occupied='free_channel'), or clear the cell with set_effect(..., '') first."
                )
        self.set_effect(sequence_idx, channel, row, new)
        return channel

    def _free_effect_channel(self, sequence_idx: int, channel: int, row: int, new: str) -> int:
        """The nearest channel (right first) whose effect column is free on this row, for a global effect."""
        if not self._global_effect_kind(new):
            raise ValueError(f"{new} acts on its own channel's note, so it cannot move to another channel "
                             "(if_occupied='free_channel' is for speed, tempo, jumps, breaks and global volume).")
        n = self.n_channels
        for other in list(range(channel + 1, n)) + list(range(channel - 1, -1, -1)):
            if not self.get_note_raw(sequence_idx, row, other).effect and self._channel_plays_effects(other):
                return other
        raise ValueError(f"Sequence position {sequence_idx}, row {row} has no channel with a free effect column for {new}.")

    def _channel_plays_effects(self, channel: int) -> bool:
        """Whether the tracker acts on this channel's effects (S3M: not on disabled channels)."""
        return True

    @property
    def _effect_format(self) -> str:
        """The format whose effect commands the song's cells use: ``file_extension``, except STX, which uses STM's."""
        return _effects._check_format(self.file_extension)

    def _volume_column_equivalent(self, name: str, value: int) -> tuple[str, int] | None:
        """The ``(VOLUME_COLUMN_COMMANDS name, value)`` that does exactly what effect ``name`` does, or None."""
        fmt = self._effect_format
        hi, lo = value >> 4, value & 0x0F
        if value == 0 and name not in ('tone_portamento', 'volume'):
            return None  # x00 repeats the last value; the volume column has no such memory
        if name == 'volume' and value <= 64:
            return 'volume', value
        if name == 'volume_slide' and (hi == 0 or lo == 0) and (fmt == 'xm' or (hi, lo) != (0x0F, 0x0F)):
            if fmt == 'it' and (hi == 0x0F or lo == 0x0F) and value not in (0x0F, 0xF0):
                return None  # IT DxF / DFx are fine slides
            return ('volume_slide_up', hi) if hi else ('volume_slide_down', lo)
        if name in ('fine_volume_slide_up', 'fine_volume_slide_down'):
            return name, value
        if name == 'panning_slide' and fmt == 'xm' and (hi == 0 or lo == 0):
            return ('panning_slide_right', hi) if hi else ('panning_slide_left', lo)
        if name in ('portamento_up', 'portamento_down') and fmt == 'it' and value % 4 == 0:
            return name, value // 4  # IT's volume-column portamento moves 4 times as far
        if name == 'tone_portamento':
            if fmt == 'xm' and lo == 0:
                return 'tone_portamento', hi  # FT2: speed x * 16
            if fmt == 'it' and value in _IT_VOLUME_TONE_PORTAMENTO:
                return 'tone_portamento', _IT_VOLUME_TONE_PORTAMENTO.index(value)
        if name == 'vibrato' and hi == 0:
            return 'vibrato_depth', lo  # the speed is the last one used, as in 40y / H0y
        return None

    def _write_in_volume_column(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                                new: str) -> None:
        note = self.get_note_raw(sequence_idx, row, channel)
        where = f"Sequence position {sequence_idx}, channel {channel}, row {row}"
        if not hasattr(note, 'vol_cmd'):
            raise ValueError(f"{where} already holds {note.effect}, and {self.file_extension.upper()} has no "
                             f"volume column that can play {new}.")
        if note.vol_cmd:
            raise ValueError(f"{where} already holds {note.effect} and a volume-column command; not writing {new}.")
        equivalent = self._volume_column_equivalent(name, value)
        if equivalent is None or self._effect_format not in self.VOLUME_COLUMN_COMMANDS[equivalent[0]][1] \
                or equivalent[1] > self.VOLUME_COLUMN_COMMANDS[equivalent[0]][1][self._effect_format]:
            raise ValueError(f"{where} already holds {note.effect}, and the {self.file_extension.upper()} volume "
                             f"column has no exact equivalent of {new}.")
        self.set_volume_column(sequence_idx, channel, row, *equivalent)

    def _supports_effect(self, name: str) -> bool:
        """Return True if this format has the named effect."""
        return name in EFFECT_CODES.get(self._effect_format, {})

    @staticmethod
    def _check_range(what: str, value: int, lo: int, hi: int) -> None:
        """Raise ValueError unless ``lo <= value <= hi``."""
        if not isinstance(value, int) or isinstance(value, bool) or value < lo or value > hi:
            raise ValueError(f"Invalid {what} {value!r} (expected {lo}-{hi}).")

    @staticmethod
    def _up_down_param(what: str, slide: int) -> int:
        """Pack a signed slide (-15..15) as ``x0`` (up) or ``0y`` (down)."""
        Song._check_range(what, slide, -15, 15)
        return slide << 4 if slide > 0 else -slide

    def _write_up_down(self, sequence_idx: int, channel: int, row: int, slide: int, up: str, down: str, what: str,
                       limit: int, if_occupied: str = 'replace') -> int | None:
        """Write ``up`` for a positive slide and ``down`` for a negative one (0 writes ``up`` with 0)."""
        self._check_range(what, slide, -limit, limit)
        if slide >= 0:
            return self._write_named_effect(sequence_idx, channel, row, up, slide, if_occupied)
        return self._write_named_effect(sequence_idx, channel, row, down, -slide, if_occupied)

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """Set the tempo in BPM (32-255): ``Fxx`` in MOD/XM, ``Txx`` in S3M/IT. Alias: ``set_bpm``."""
        self._check_range("tempo", bpm, 32, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'tempo', bpm, if_occupied=if_occupied)

    @_effect_helper
    def set_speed(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """Set the speed in ticks per row (1-31): ``Fxx`` in MOD/XM, ``Axx`` in S3M/IT. Alias: ``set_ticks_per_row``."""
        self._check_range("ticks per row", ticks, 1, 31)
        return self._write_named_effect(sequence_idx, channel, row, 'speed', ticks, if_occupied=if_occupied)

    # Earlier names, kept as aliases.
    set_bpm = set_tempo
    set_ticks_per_row = set_speed

    @_effect_helper
    def set_arpeggio(self, sequence_idx: int, channel: int, row: int, note1: int, note2: int,
                     *, if_occupied: str = 'replace'):
        """Cycle the note through +0, +note1 and +note2 semitones each tick (``0xy`` / ``Jxy``)."""
        self._check_range("arpeggio offset", note1, 0, 15)
        self._check_range("arpeggio offset", note2, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'arpeggio', note1 << 4 | note2,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *, if_occupied: str = 'replace'):
        """Set the channel panning, 0 (left) to 255 (right).

        Written as ``8xx`` in MOD/XM, ``Xxx`` in IT, ``S8x`` in S3M and ``E8x`` in
        MTM (which have 16 positions, so the value is rounded down to a multiple of 16).
        """
        self._check_range("panning", panning, 0, 255)
        if self._effect_format in ('s3m', 'mtm'):
            panning >>= 4
        return self._write_named_effect(sequence_idx, channel, row, 'panning', panning, if_occupied=if_occupied)

    @_effect_helper
    def set_sample_offset(self, sequence_idx: int, channel: int, row: int, offset: int,
                          *, if_occupied: str = 'replace'):
        """Start the note's sample at ``offset * 256`` samples (``9xx`` / ``Oxx``)."""
        self._check_range("sample offset", offset, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'sample_offset', offset, if_occupied=if_occupied)

    @_effect_helper
    def set_position_jump(self, sequence_idx: int, channel: int, row: int, pos: int, *, if_occupied: str = 'replace'):
        """After this row, jump to order-list position ``pos`` (``Bxx``)."""
        self._check_range("position jump", pos, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'position_jump', pos, if_occupied=if_occupied)

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """After this row, continue at row ``row_target`` of the next pattern.

        Written as ``Dxx`` in MOD/XM and ``Cxx`` in S3M/IT; MOD, XM and S3M
        store the row as two decimal digits (0-99), IT in hexadecimal (0-255).
        """
        self._check_range("pattern break row", row_target, 0, 255 if self._effect_format == 'it' else 99)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_break', row_target,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_portamento(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the pitch up (positive) or down (negative) by ``slide`` units per tick.

        MOD/XM write ``1xx``/``2xx`` (up to 255); S3M/IT write ``Fxx``/``Exx``,
        where values above 0xDF are reserved for fine slides (see
        :meth:`set_fine_portamento`). A slide of 0 writes ``100`` / ``F00``, which
        repeats the previous slide in formats with effect memory (XM, S3M, IT).
        """
        limit = 0xDF if self._effect_format in ('s3m', 'it') else 255
        return self._write_up_down(sequence_idx, channel, row, slide, 'portamento_up', 'portamento_down',
                                   "portamento slide", limit, if_occupied=if_occupied)

    @_effect_helper
    def set_fine_portamento(self, sequence_idx: int, channel: int, row: int, slide: int,
                            *, if_occupied: str = 'replace'):
        """Slide the pitch once, on the first tick only, up (positive) or down (negative), -15..15."""
        return self._write_up_down(sequence_idx, channel, row, slide, 'fine_portamento_up', 'fine_portamento_down',
                                   "fine portamento", 15, if_occupied=if_occupied)

    @_effect_helper
    def set_extra_fine_portamento(self, sequence_idx: int, channel: int, row: int, slide: int,
                                  *, if_occupied: str = 'replace'):
        """Like :meth:`set_fine_portamento` with 4x finer steps (XM ``X1x``/``X2x``, S3M/IT ``FEx``/``EEx``)."""
        return self._write_up_down(sequence_idx, channel, row, slide,
                                   'extra_fine_portamento_up', 'extra_fine_portamento_down',
                                   "extra fine portamento", 15, if_occupied=if_occupied)

    @_effect_helper
    def set_tone_portamento(self, sequence_idx: int, channel: int, row: int, speed: int,
                            *, if_occupied: str = 'replace'):
        """Glide from the previous note to this row's note at ``speed`` (``3xx`` / ``Gxx``; 0 reuses the last speed)."""
        self._check_range("tone portamento speed", speed, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'tone_portamento', speed, if_occupied=if_occupied)

    @_effect_helper
    def set_tone_portamento_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                  *, if_occupied: str = 'replace'):
        """Continue the tone portamento while sliding the volume up (positive) or down (``5xy`` / ``Lxy``)."""
        value = self._up_down_param("tone portamento slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'tone_portamento_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace'):
        """Set the note volume, 0-64.

        MOD/XM write a ``Cxx`` effect; S3M and IT have no set-volume effect, so
        they write the cell's volume column instead.
        """
        self._check_range("volume", volume, 0, 64)
        return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)

    # Volume-column commands: name -> (letter, {format: largest value}). The value
    # is what the column stores: slides and vibrato are 0-15 in XM and 0-9 in IT;
    # IT's tone portamento 0-9 picks a speed from a table (1, 4, 8, 16, 32, 64, 96,
    # 128, 255), XM's is 0-15 (times 16).
    VOLUME_COLUMN_COMMANDS: dict[str, tuple[str, dict[str, int]]] = {
        'volume': ('v', {'xm': 64, 'it': 64, 's3m': 64}),
        'panning': ('p', {'xm': 64, 'it': 64}),
        'volume_slide_up': ('c', {'xm': 15, 'it': 9}),
        'volume_slide_down': ('d', {'xm': 15, 'it': 9}),
        'fine_volume_slide_up': ('a', {'xm': 15, 'it': 9}),
        'fine_volume_slide_down': ('b', {'xm': 15, 'it': 9}),
        'portamento_down': ('e', {'it': 9}),
        'portamento_up': ('f', {'it': 9}),
        'tone_portamento': ('g', {'xm': 15, 'it': 9}),
        'vibrato_speed': ('u', {'xm': 15}),
        'vibrato_depth': ('h', {'xm': 15, 'it': 9}),
        'panning_slide_left': ('l', {'xm': 15}),
        'panning_slide_right': ('r', {'xm': 15}),
    }

    @_effect_helper
    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace'):
        """Write a command into the cell's volume column, leaving the effect column as it is.

        ``command`` is a name from ``VOLUME_COLUMN_COMMANDS`` (e.g. ``'vibrato_depth'``,
        ``'panning'``, ``'volume_slide_up'``), or ``None`` to empty the column. XM and IT
        have the full set (``vibrato_speed`` and the panning slides are XM only,
        ``portamento_up`` / ``_down`` IT only); S3M only ``'volume'``; MOD has no
        volume column. Panning is 0 (left) to 64 (right); XM stores 16 positions,
        so it is rounded to a multiple of 4 (at most 60).
        """
        fmt = self._effect_format
        note = self.get_note_raw(sequence_idx, row, channel)
        if command is None:
            if hasattr(note, 'vol_cmd'):
                note.vol_cmd, note.vol_val = '', -1
            elif hasattr(note, 'volume'):
                note.volume = -1
            else:
                raise NotImplementedError(f"{fmt.upper()} cells have no volume column.")
            self._on_mutation()
            return
        if command not in self.VOLUME_COLUMN_COMMANDS:
            raise ValueError(f"Unknown volume-column command {command!r} "
                             f"(expected one of {sorted(self.VOLUME_COLUMN_COMMANDS)}).")
        letter, limits = self.VOLUME_COLUMN_COMMANDS[command]
        if fmt not in limits:
            have = sorted(name for name, (_, lim) in self.VOLUME_COLUMN_COMMANDS.items() if fmt in lim)
            raise NotImplementedError(f"The {fmt.upper()} volume column has no {command!r} "
                                      f"({'it has ' + ', '.join(have) if have else 'MOD has no volume column'}).")
        self._check_range(f"{command} value", value, 0, limits[fmt])
        if fmt == 's3m':
            note.volume = value
        else:
            if fmt == 'xm' and letter == 'p':
                value = min(15, round(value / 4)) * 4
            note.vol_cmd, note.vol_val = letter, value
        self._on_mutation()

    @_effect_helper
    def set_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the volume up (positive) or down (negative) on every tick but the first (``Axy`` / ``Dxy``)."""
        value = self._up_down_param("volume slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'volume_slide', value, if_occupied=if_occupied)

    @_effect_helper
    def set_fine_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                              *, if_occupied: str = 'replace'):
        """Change the volume once, on the first tick, up (positive) or down (``EAx``/``EBx`` / ``DxF``/``DFx``).

        The slide must not be 0. In S3M/IT the largest fine slide down is 14:
        ``D0F`` is a normal slide down by 15 and ``DFF`` a fine slide *up* by 15.
        """
        if slide == 0:
            raise ValueError("Invalid fine volume slide 0 (expected -15..-1 or 1..15).")
        if slide == -15 and self._effect_format in ('s3m', 'it'):
            raise ValueError("S3M/IT fine volume slides go down by at most 14 (DFF means a fine slide up by 15).")
        return self._write_up_down(sequence_idx, channel, row, slide, 'fine_volume_slide_up', 'fine_volume_slide_down',
                                   "fine volume slide", 15, if_occupied=if_occupied)

    @_effect_helper
    def set_vibrato(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                    *, if_occupied: str = 'replace'):
        """Oscillate the pitch (``4xy`` / ``Hxy``). Speed and depth are 0-15; 0 reuses the previous value."""
        self._check_range("vibrato speed", speed, 0, 15)
        self._check_range("vibrato depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_fine_vibrato(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                         *, if_occupied: str = 'replace'):
        """Vibrato with 4x finer depth (S3M/IT ``Uxy``)."""
        self._check_range("vibrato speed", speed, 0, 15)
        self._check_range("vibrato depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'fine_vibrato', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_vibrato_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Continue the vibrato while sliding the volume up (positive) or down (``6xy`` / ``Kxy``)."""
        value = self._up_down_param("vibrato slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_tremolo(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                    *, if_occupied: str = 'replace'):
        """Oscillate the volume (``7xy`` / ``Rxy``). Speed and depth are 0-15; 0 reuses the previous value."""
        self._check_range("tremolo speed", speed, 0, 15)
        self._check_range("tremolo depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'tremolo', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_tremor(self, sequence_idx: int, channel: int, row: int, on_ticks: int, off_ticks: int,
                   *, if_occupied: str = 'replace'):
        """Switch the note on for ``on_ticks`` and off for ``off_ticks``, repeatedly (XM ``Txy``, S3M/IT ``Ixy``)."""
        self._check_range("tremor on ticks", on_ticks, 0, 15)
        self._check_range("tremor off ticks", off_ticks, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'tremor', on_ticks << 4 | off_ticks,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_glissando(self, sequence_idx: int, channel: int, row: int, on: bool, *, if_occupied: str = 'replace'):
        """Make tone portamento slide in whole semitones (``E3x`` / ``S1x``)."""
        return self._write_named_effect(sequence_idx, channel, row, 'glissando', 1 if on else 0,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_vibrato_waveform(self, sequence_idx: int, channel: int, row: int, wave: int,
                             *, if_occupied: str = 'replace'):
        """Select the vibrato waveform: 0 sine, 1 ramp down, 2 square, 3 random (+4: don't restart; MOD/XM only)."""
        self._check_range("vibrato waveform", wave, 0, 7 if self._effect_format in ('mod', 'xm') else 3)
        if wave == 0 and self._effect_format == 'digi':
            raise ValueError("DigiBooster plays E40 as 'stop the sample', so the sine vibrato waveform (0, the "
                             "default) cannot be selected; waveforms 1-3 can.")
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato_waveform', wave, if_occupied=if_occupied)

    @_effect_helper
    def set_tremolo_waveform(self, sequence_idx: int, channel: int, row: int, wave: int,
                             *, if_occupied: str = 'replace'):
        """Select the tremolo waveform: 0 sine, 1 ramp down, 2 square, 3 random (+4: don't restart; MOD/XM only)."""
        self._check_range("tremolo waveform", wave, 0, 7 if self._effect_format in ('mod', 'xm') else 3)
        return self._write_named_effect(sequence_idx, channel, row, 'tremolo_waveform', wave, if_occupied=if_occupied)

    @_effect_helper
    def set_finetune(self, sequence_idx: int, channel: int, row: int, finetune: int, *, if_occupied: str = 'replace'):
        """Override the sample finetune for this note (``E5x`` / ``S2x``, 0-15)."""
        self._check_range("finetune", finetune, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'finetune', finetune, if_occupied=if_occupied)

    @_effect_helper
    def set_pattern_loop(self, sequence_idx: int, channel: int, row: int, count: int, *, if_occupied: str = 'replace'):
        """Mark a loop start (``count=0``) or loop back ``count`` times (``E6x`` / ``SBx``)."""
        self._check_range("pattern loop count", count, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_loop', count, if_occupied=if_occupied)

    @_effect_helper
    def set_retrigger(self, sequence_idx: int, channel: int, row: int, interval: int, *, if_occupied: str = 'replace'):
        """Restart the note every ``interval`` ticks (``E9x`` / ``Q0x``)."""
        self._check_range("retrigger interval", interval, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'retrigger', interval, if_occupied=if_occupied)

    @_effect_helper
    def set_retrigger_volume_slide(self, sequence_idx: int, channel: int, row: int, volume_slide: int, interval: int,
                                   *, if_occupied: str = 'replace'):
        """Retrigger every ``interval`` ticks, changing the volume each time (XM ``Rxy``, S3M/IT ``Qxy``).

        ``volume_slide`` is the tracker's 0-15 code: 0 none, 1-5 subtract 1/2/4/8/16,
        6 x2/3, 7 x1/2, 9-D add 1/2/4/8/16, E x3/2, F x2.
        """
        self._check_range("retrigger volume change", volume_slide, 0, 15)
        self._check_range("retrigger interval", interval, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'retrigger_volume_slide',
                                        volume_slide << 4 | interval, if_occupied=if_occupied)

    @_effect_helper
    def set_note_cut(self, sequence_idx: int, channel: int, row: int, tick: int, *, if_occupied: str = 'replace'):
        """Silence the note after ``tick`` ticks (``ECx`` / ``SCx``)."""
        self._check_range("note cut tick", tick, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'note_cut', tick, if_occupied=if_occupied)

    @_effect_helper
    def set_note_delay(self, sequence_idx: int, channel: int, row: int, tick: int, *, if_occupied: str = 'replace'):
        """Start this row's note ``tick`` ticks late (``EDx`` / ``SDx``)."""
        self._check_range("note delay tick", tick, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'note_delay', tick, if_occupied=if_occupied)

    @_effect_helper
    def set_pattern_delay(self, sequence_idx: int, channel: int, row: int, rows: int, *, if_occupied: str = 'replace'):
        """Repeat this row ``rows`` more times without retriggering notes (``EEx`` / ``SEx``)."""
        self._check_range("pattern delay", rows, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_delay', rows, if_occupied=if_occupied)

    @_effect_helper
    def set_fine_pattern_delay(self, sequence_idx: int, channel: int, row: int, ticks: int,
                               *, if_occupied: str = 'replace'):
        """Extend this row by ``ticks`` extra ticks (IT ``S6x``)."""
        self._check_range("fine pattern delay", ticks, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'fine_pattern_delay', ticks,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_global_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                          *, if_occupied: str = 'replace'):
        """Set the song's global volume: 0-64 in XM (``Gxx``) and S3M (``Vxx``), 0-128 in IT (``Vxx``)."""
        self._check_range("global volume", volume, 0, 128 if self._effect_format == 'it' else 64)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_global_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                *, if_occupied: str = 'replace'):
        """Slide the global volume up (positive) or down (negative) (XM ``Hxy``, IT ``Wxy``)."""
        value = self._up_down_param("global volume slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_panning_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace'):
        """Slide the panning right (positive) or left (negative), -15..15 (XM and IT ``Pxy``).

        XM and IT use opposite nibbles for the two directions; this writes the
        right one for the song's format.
        """
        self._check_range("panning slide", slide, -15, 15)
        right, left = (slide, 0) if slide >= 0 else (0, -slide)
        if self._effect_format == 'it':
            value = left << 4 | right   # IT: Px0 = left, P0y = right
        else:
            value = right << 4 | left   # XM: Px0 = right, P0y = left
        return self._write_named_effect(sequence_idx, channel, row, 'panning_slide', value, if_occupied=if_occupied)

    @_effect_helper
    def set_channel_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                           *, if_occupied: str = 'replace'):
        """Set the channel volume, 0-64 (IT ``Mxx``); it scales every note on the channel."""
        self._check_range("channel volume", volume, 0, 64)
        return self._write_named_effect(sequence_idx, channel, row, 'channel_volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_channel_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                 *, if_occupied: str = 'replace'):
        """Slide the channel volume up (positive) or down (negative) (IT ``Nxy``)."""
        value = self._up_down_param("channel volume slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'channel_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_panbrello(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                      *, if_occupied: str = 'replace'):
        """Oscillate the panning (IT ``Yxy``). Speed and depth are 0-15."""
        self._check_range("panbrello speed", speed, 0, 15)
        self._check_range("panbrello depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'panbrello', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_surround(self, sequence_idx: int, channel: int, row: int, on: bool = True, *, if_occupied: str = 'replace'):
        """Turn surround sound on or off for the channel (S3M/IT ``S91``/``S90``)."""
        return self._write_named_effect(sequence_idx, channel, row, 'surround', 1 if on else 0, if_occupied=if_occupied)

    @_effect_helper
    def set_reverb(self, sequence_idx: int, channel: int, row: int, on: bool = True, *, if_occupied: str = 'replace'):
        """Turn reverb on or off for the channel (S3M/IT ``S99``/``S98``).

        This is a ModPlug extension: it only has an audible effect in players
        with a reverb processor enabled, such as OpenMPT with reverb switched on.
        """
        return self._write_named_effect(sequence_idx, channel, row, 'reverb', 9 if on else 8, if_occupied=if_occupied)

    @_effect_helper
    def set_filter_cutoff(self, sequence_idx: int, channel: int, row: int, cutoff: int,
                          *, if_occupied: str = 'replace'):
        """Set the resonant filter cutoff, 0-127 (IT ``Zxx``).

        Uses IT's default MIDI macros, where ``Z00``-``Z7F`` set the cutoff while
        macro ``SF0`` is active (the default). 127 leaves the filter fully open.
        """
        self._check_range("filter cutoff", cutoff, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'midi_macro', cutoff, if_occupied=if_occupied)

    @_effect_helper
    def set_new_note_action(self, sequence_idx: int, channel: int, row: int, action: str,
                            *, if_occupied: str = 'replace'):
        """Choose what happens to a playing note when a new one starts (IT ``S73``-``S76``).

        :param action: ``'cut'``, ``'continue'``, ``'off'`` (note off) or ``'fade'``.
        """
        codes = {'cut': 3, 'continue': 4, 'off': 5, 'fade': 6}
        if action not in codes:
            raise ValueError(f"Invalid new note action {action!r} (expected one of {list(codes)}).")
        return self._write_named_effect(sequence_idx, channel, row, 'past_note_action', codes[action],
                                        if_occupied=if_occupied)

    def _get_sequence_pattern(self, sequence_idx: int):
        """Return the concrete pattern referenced by a sequence position.

        :param sequence_idx: 0-based index into ``pattern_seq``.
        :return: The concrete pattern object referenced by that sequence entry.
        """
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} (expected 0-{len(self.pattern_seq)-1}).")
        pattern_idx = self.pattern_seq[sequence_idx]
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Order {sequence_idx} names pattern {pattern_idx}, which the song does not have "
                             f"(patterns 0-{len(self.patterns) - 1}); players skip such orders.")
        return self.patterns[pattern_idx]

    def _check_same_format(self, src: 'Song', method: str) -> None:
        """Raise TypeError unless ``src`` is a song of this song's format."""
        if type(src) is not type(self):
            raise TypeError(f"{method} needs a {type(self).__name__} source, got {type(src).__name__}: "
                            "samples, instruments and patterns differ between formats.")

    # Channels muted in memory, for formats with no mute flag (IT and S3M store one).
    _muted_channels: frozenset[int] = frozenset()

    def set_channel_enabled(self, channel: int, enabled: bool) -> None:
        """Mute (``False``) or unmute a channel, keeping its notes.

        MOD, XM, MTM, DIGI, OKT, STM, STX and 669 files have nowhere to store
        a mute, so there it lives in memory only: :meth:`render` leaves the channel's notes out (keeping its
        speed, tempo and jump effects, as a tracker's mute does), while
        :meth:`save`, the timing and the analysis calls still see every note.
        Copies keep the mute. IT and S3M store the mute in the file.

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
        if effect[0] == 'F' and self._effect_format in ('mod', 'xm', 'mtm', 'digi'):
            try:
                return 'F:speed' if int(effect[1:], 16) < 0x20 else 'F:tempo'
            except ValueError:
                return 'F'
        return effect[0]

    def _preserved_effect(self, effect: str) -> str:
        """Return ``effect`` if it is a global effect (see ``GLOBAL_EFFECTS``), else ``''``."""
        effect = self._effect_text(effect)
        return effect if self._global_effect_kind(effect) else ''
