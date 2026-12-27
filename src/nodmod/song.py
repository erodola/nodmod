"""
Abstract base class for tracker song formats.

The Song class defines the common interface for all tracker formats (MOD, XM, etc.).
Format-specific implementations are in modsong.py, xmsong.py, etc.
"""

# Some of these are used only by the mixins now; song.py still holds them, as it did before the split.
import array  # noqa: F401
import copy  # noqa: F401
import dataclasses  # noqa: F401
import functools
import inspect
import io
import numbers
import operator
import os
import shutil
import subprocess
import tempfile
import types
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Iterable, Iterator, TypeVar  # noqa: F401

from .effects import EffectInfo, _unnamed_effect_command, decode_effect  # noqa: F401
from . import effects as _effects
from . import playback as _playback  # noqa: F401
from .playback import TimingRules, TimingSetup, simulate  # noqa: F401
from .types import FileSource, FileTarget, Sample   # file types quoted below, so the docs show their names
from .pcm import _integer_width, as_pcm, pcm_to_floats  # noqa: F401
from . import scaling as _scaling  # noqa: F401
from . import _diff  # noqa: F401
from . import _module_io
from ._effect_helpers import _EffectHelpersMixin, _renamed_keywords  # noqa: F401
# Song's mixins, by concern.
from ._song_query import _SongQueryMixin
from ._song_timing import _SongTimingMixin
from ._song_subsongs import _SongSubsongsMixin
from ._song_edit import _SongEditMixin
from ._song_samples import _SongSamplesMixin
from ._song_export import _SongExportMixin
from ._song_compact import _SongCompactMixin
from ._song_stems import _SongStemsMixin
from .views import CellView, EffectView, MusicalDifference, PlaybackRowView, RowView, SampleView, SongDifference, SongView  # noqa: F401
# The module helpers, in _song_util: the format modules (and tests) import them from here.
from ._song_util import (
    PERIOD_SEQ, _PITCH_NAMES, _is_index, _index as _index, _check_index as _check_index, _check_cell_index as _check_cell_index,
    _int_in_range as _int_in_range, ORDER_END_MARKER as ORDER_END_MARKER, ORDER_SKIP_MARKER as ORDER_SKIP_MARKER, _HEX_DIGITS as _HEX_DIGITS,
    _MAX_TRUNCATED_SAMPLE_FRAMES as _MAX_TRUNCATED_SAMPLE_FRAMES, _PADDING_SLACK as _PADDING_SLACK,
    _PATTERN_REPEAT_SLACK as _PATTERN_REPEAT_SLACK, _check_pattern_repeats as _check_pattern_repeats,
    _check_field as _check_field, _check_fields as _check_fields, _check_loop_end as _check_loop_end,
    _saved_volume as _saved_volume,
    _Padding as _Padding, _REPEAT_FACTOR as _REPEAT_FACTOR, _REPEAT_SLACK as _REPEAT_SLACK,
    _cut_sample_text as _cut_sample_text, _decode_padded as _decode_padded, _encode_latin1 as _encode_latin1,
    _encode_name as _encode_name, _frames_to_load as _frames_to_load, _parse_effect as _parse_effect,
    _planar_frames_to_load as _planar_frames_to_load, _rebuild_order_list as _rebuild_order_list,
    _repeats_too_large as _repeats_too_large, _user_stacklevel as _user_stacklevel,
)

if TYPE_CHECKING:
    from .types import Note, Pattern

__all__ = ['Song']


class _InvalidNote(ValueError, KeyError):
    """A note a sample-rate or duration query cannot use.

    A ``ValueError``, and a ``KeyError`` too, as MOD's period lookup raised before.
    """
    __str__ = Exception.__str__


_SongT = TypeVar('_SongT', bound='Song')   # copy() returns the song's own class


# The int arguments of the channel and pattern methods, by parameter name, with the text that names them
# when a call gives a bool or a non-int (``None`` passes where it is the parameter's default).
_INT_ARGUMENTS: dict[str, str] = {
    'channel': 'channel index', 'ch1': 'channel index', 'ch2': 'channel index',
    'count': 'channel count', 'n': 'channel count', 'n_rows': 'row count', 'delta_rows': 'row shift',
    'sequence_idx': 'sequence index', 'sequence_position': 'sequence index', 'pattern_idx': 'pattern index',
}
_INT_ARGUMENT_METHODS: tuple[str, ...] = (
    'clear_channel', 'remove_channel', 'clear_channel_notes', 'mute_channel', 'swap_channels', 'add_channel',
    'set_n_channels', 'set_channel_enabled', 'is_channel_enabled', 'set_channel_name', 'set_default_channel_panning',
    'get_default_channel_panning', 'set_default_channel_volume', 'set_channel_chorus', 'set_channel_reverb',
    'is_split_channel', 'scale_volume', 'add_pattern', 'resize_pattern', 'clear_pattern', 'remove_pattern',
    'insert_pattern', 'duplicate_pattern', 'remove_patterns_after', 'keep_pattern', 'shift_pattern',
    'add_to_sequence',
)
_NOT_GIVEN = object()


def _checking_int_arguments(func: Callable[..., Any]) -> Callable[..., Any] | None:
    """``func`` raising TypeError, before it runs, for a bool or non-int given to one of its
    :data:`_INT_ARGUMENTS`, and passing a numpy (or other ``numbers.Integral``) int on as an ``int``;
    None when ``func``'s signature cannot be read or names none of them."""
    try:
        params = list(inspect.signature(func).parameters.values())[1:]
    except (TypeError, ValueError):
        return None
    by_position = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    # Keyword-only parameters are looked up by name only (-1): extra positional arguments are func's to refuse.
    checked = [(i if p.kind in by_position else -1, p.name, _INT_ARGUMENTS[p.name], p.default is None)
               for i, p in enumerate(params)
               if p.name in _INT_ARGUMENTS and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    if not checked:
        return None

    @functools.wraps(func)
    def method(self, *args, **kwargs):
        for i, name, what, none_ok in checked:
            positional = 0 <= i < len(args)
            value = args[i] if positional else kwargs.get(name, _NOT_GIVEN)
            if value.__class__ is int or value is _NOT_GIVEN or (value is None and none_ok):
                continue
            value = _index(what, value)
            if positional:
                args = (*args[:i], value, *args[i + 1:])
            else:
                kwargs[name] = value
        return _call_with_ints(func, self, args, kwargs)

    method._checks_int_arguments = True   # type: ignore[attr-defined]
    return method


def _numpy_int(value: Any) -> bool:
    """Whether ``value`` stands for an int without being one: a numpy integer, a 0-d integer array."""
    if value.__class__ is int or isinstance(value, (bool, str, float, bytes, list, tuple, dict)) or value is None:
        return False
    if isinstance(value, numbers.Integral):
        return True
    if getattr(value, 'ndim', None) == 0:
        try:
            operator.index(value)
        except TypeError:
            return False
        return True
    return False


def _call_with_ints(func: Callable[..., Any], self: Any, args: tuple, kwargs: dict) -> Any:
    """``func(self, *args, **kwargs)``, each numpy (non-``int`` ``numbers.Integral``) argument passed as an ``int``."""
    for a in args:
        if a.__class__ is not int and _numpy_int(a):
            args = tuple(operator.index(a) if _numpy_int(a) else a for a in args)
            break
    if kwargs:
        for name, value in kwargs.items():
            if value.__class__ is not int and _numpy_int(value):
                kwargs[name] = operator.index(value)
    return func(self, *args, **kwargs)


def _is_nodmod_module(name: object) -> bool:
    return isinstance(name, str) and (name == 'nodmod' or name.startswith('nodmod.'))


# Public methods that store what they are given take a numpy integer as the ``int`` it stands for, so
# none is kept in the song. Readers (``get_``, ``is_``, ...) and the per-cell methods (effects are
# stored as text; cells check their numbers) are left out: they index with it or format it.
_READER_PREFIXES = ('get_', 'is_', 'iter_', 'list_', 'find_', 'to_', 'has_', 'note_', 'index_', 'decode_',
                    'timestamp', 'validate_', 'diff', 'save', 'render', 'load', 'copy', 'view', 'tempo_to_',
                    'invalidate_')
_CELL_METHODS = frozenset({
    'set_note', 'set_note_rc', 'set_effect', 'set_effect_rc', 'set_effect2', 'set_effect2_rc', 'clear_note',
    'clear_note_rc'})


# Parameter annotations that never hold an int: a method taking only these (or nothing) is not wrapped.
_NO_INT_ANNOTATIONS = frozenset({
    'str', 'bool', 'str | None', 'bool | None', 'None', 'FileSource', 'FileTarget', "'FileSource'", "'FileTarget'",
    'FileSource | None', 'FileTarget | None', 'Song', "'Song'", 'os.PathLike', 'bytes', 'bytes | bytearray'})


def _may_take_an_int(func: Callable[..., Any]) -> bool:
    """Whether ``func`` has a parameter (past ``self``) that may be given an int: one not annotated as
    a string, a bool, a file or a song (or not annotated); True when its signature cannot be read."""
    try:
        params = list(inspect.signature(func).parameters.values())[1:]
    except (TypeError, ValueError):
        return True
    def text(annotation: Any) -> str:   # a class (``str``) by its name, other annotations as written
        return annotation.__name__ if isinstance(annotation, type) else str(annotation)
    return any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.annotation is inspect.Parameter.empty
               or text(p.annotation) not in _NO_INT_ANNOTATIONS for p in params)


def _is_cell_method(func: Callable[..., Any]) -> bool:
    """Whether ``func`` writes one cell (it takes a ``channel`` and a ``row``), or its signature cannot be read."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return True
    return 'row' in params and 'channel' in params


def _taking_numpy_ints(func: Callable[..., Any]) -> Callable[..., Any]:
    """``func`` with each argument that is a non-bool ``numbers.Integral`` other than ``int`` (a numpy
    integer) passed on as an ``int``."""
    @functools.wraps(func)
    def method(self, *args, **kwargs):
        return _call_with_ints(func, self, args, kwargs)

    method._checks_int_arguments = True   # type: ignore[attr-defined]
    return method



class Song(_SongQueryMixin, _SongTimingMixin, _SongSubsongsMixin, _SongEditMixin, _SongSamplesMixin,
           _SongExportMixin, _SongCompactMixin, _SongStemsMixin, _EffectHelpersMixin, ABC):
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

    PERIOD_SEQ = PERIOD_SEQ
    _PITCH_NAMES = _PITCH_NAMES   # to test whether a text is one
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
    _SAMPLE_FILE_VOLUME_MAX: int | None = 64   # a sample's full volume, for 8SVX files (#236); None: no volume
    _SAMPLE_LOOP_ABOVE: int | None = None      # a loop is on above this length; None: by the sample's family
    _SAMPLE_FILE_LOOP_WORDS = False   # loops stored in words: an 8SVX file's loop is word-aligned on load
    _MIN_TEMPO_COMMAND = 32   # the lowest tempo a tempo command sets (ULT: 48; its F20-F2F set the speed)
    # What save(verbose=True) prints first: 'Saving to <file>... ' before the file is built, or as set
    # here ('Saving <file>... ' in IT and MPTM; in DBM, MDL and AMS once the file is built).
    _SAVE_MESSAGE = 'Saving to'
    _SAVE_MESSAGE_AFTER_BUILD = False

    if TYPE_CHECKING:
        # For type checkers only: what every format provides, as an attribute, a property or a method.
        # At runtime, formats provide these directly or inherit the default implementations.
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
        def iter_cells(self, *, sequence_only: bool = True, resolved: bool = True) -> Iterator[CellView]: ...
        def iter_rows(self, *, sequence_only: bool = True, reachable_only: bool = False,
                      resolved: bool = True) -> Iterator[RowView]: ...

        # The fourth argument is sample_idx or instrument_idx depending on the format.
        def set_note(self, sequence_idx: int, channel: int, row: int, index: int, /,
                     period: str, effect: str | None = None) -> None: ...
        def set_note_rc(self, sequence_idx: int, row: int, channel: int, index: int, /,
                        period: str, effect: str | None = None) -> None: ...
        get_sample: Callable[..., Sample]   # MOD, S3M, IT, DBM: (sample); XM, IMF, MDL, AMS: (instrument, sample)
        def get_used_samples(self, *, scope: str = 'sequence', order: str = 'sorted',
                             resolved: bool = True) -> list[int]: ...
        def set_n_channels(self, n: int) -> None: ...
        def validate_samples(self) -> None: ...

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Make every format's channel and pattern methods refuse a bool or non-int index or count with a
        TypeError before they change anything (see :data:`_INT_ARGUMENTS`)."""
        super().__init_subclass__(**kwargs)
        if not _is_nodmod_module(cls.__module__):
            return                  # a user's subclass: its methods, and its other bases, are left as they are
        for klass in cls.__mro__:
            # nodmod's own classes (formats and mixins) only, each method wrapped once where it is defined.
            if not _is_nodmod_module(klass.__module__):
                continue
            for name, func in list(vars(klass).items()):
                if (not isinstance(func, types.FunctionType) or getattr(func, '_checks_int_arguments', False)
                        or not _is_nodmod_module(func.__module__)):
                    continue        # staticmethod / classmethod objects, other callables, already wrapped
                wrapped: Callable[..., Any] | None = None
                if name in _INT_ARGUMENT_METHODS:
                    wrapped = _checking_int_arguments(func) or _taking_numpy_ints(func)
                elif (not name.startswith('_') and not name.startswith(_READER_PREFIXES)
                      and name not in _CELL_METHODS and func.__module__ != 'nodmod._effect_helpers'
                      and not _is_cell_method(func) and _may_take_an_int(func)):
                    wrapped = _taking_numpy_ints(func)
                if wrapped is not None:
                    setattr(klass, name, wrapped)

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

    def _read_module(self, fname: 'FileSource') -> bytes:
        """The bytes of the module to load: those :func:`load_song` already read (#92), or those of
        ``fname``, a path or a binary file object (read from its current position, #184)."""
        preloaded = self.__dict__.pop('_preloaded', None)
        if preloaded is not None and (preloaded[0] is fname or preloaded[0] == fname):
            return preloaded[1]
        return _module_io.read(fname)

    def __copy__(self: _SongT) -> _SongT:
        """Return an independently editable song, as :meth:`copy` does."""
        return self.copy()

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

        Keyword arguments go to ``save()``: ``verbose``, ``validate_samples``,
        and ``compress_samples`` in IT and MPTM (see ``ITSong.save()``). The
        bytes are those a file save writes.
        """
        buffer = io.BytesIO()
        self.save(buffer, **kwargs)
        return buffer.getvalue()

    @staticmethod
    def note_to_index(note: str | int) -> int:
        """
        Converts a note string like C-4 or F#3 to a 0-95 index.
        """
        if not isinstance(note, str):
            return _index('note index', note)   # TypeError for a bool or a non-int; numpy ints as ints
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
        idx = _index('note index', idx)   # TypeError for a bool or a non-int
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

    def save(self, fname: 'FileTarget', verbose: bool = False, *, validate_samples: bool = False) -> None:
        """
        Saves the song to a file in its native format.

        :param fname: Complete file path, or a writable binary file object
            (written at its current position and left open; see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early (ValueError) if any sample loop
            metadata is out of bounds (see the format's ``validate_samples()``).
        """
        self._save(fname, verbose, validate_samples)

    def _save(self, fname: 'FileTarget', verbose: bool, validate_samples: bool, **build_options: Any) -> None:
        """The steps of every format's :meth:`save`: check the samples when asked, build the file with
        :meth:`_build_file` (``build_options`` go to it), write it, and print progress when ``verbose``."""
        if verbose and not self._SAVE_MESSAGE_AFTER_BUILD:
            print(f'{self._SAVE_MESSAGE} {self._module_label(fname)}... ', end='', flush=True)
        if validate_samples:
            self.validate_samples()
        data = self._build_file(**build_options)
        if verbose and self._SAVE_MESSAGE_AFTER_BUILD:
            print(f'{self._SAVE_MESSAGE} {self._module_label(fname)}... ', end='', flush=True)
        self._write_module(fname, data)
        if verbose:
            print('done.')

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes: every format encodes its file here."""
        raise NotImplementedError(f"{type(self).__name__} cannot be saved.")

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
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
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
        if len(upper) == 3 and upper[:2] in Song._PITCH_NAMES and '0' <= upper[2] <= '9' and lo <= int(upper[2]) <= hi:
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

    def _check_cell_instrument(self, instrument_idx: int) -> int:
        """Raise ValueError if a cell cannot hold this sample/instrument number; return it as an ``int``
        (a numpy integer is taken)."""
        if instrument_idx.__class__ is not int:     # a numpy integer or 0-d integer array stands for its int
            try:
                if isinstance(instrument_idx, bool):
                    raise TypeError
                instrument_idx = operator.index(instrument_idx)
            except TypeError:
                raise TypeError(f"A {self._CELL_INSTRUMENT_KIND} number must be an int "
                                f"(got {instrument_idx!r}).") from None
        if not 0 <= instrument_idx <= self._CELL_INSTRUMENT_MAX:
            raise ValueError(self._cell_instrument_text(instrument_idx))
        return instrument_idx

    def _cell_instrument_text(self, instrument_idx: int) -> str:
        """Why a cell cannot hold this sample/instrument number."""
        return (f"Invalid {self._CELL_INSTRUMENT_KIND} number {instrument_idx} "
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
        if row.__class__ is not int or channel.__class__ is not int:
            row, channel = _check_cell_index(row, channel)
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
            # A bool is refused (TypeError); other values that are not ints are notes (ValueError if not one).
            if isinstance(note, str) or not (isinstance(note, bool) or hasattr(type(note), '__index__')):
                return Song._note_number(note)
            return _index('note index', note) + 12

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
        if len(text) != 3 or text[:2] not in Song._PITCH_NAMES or not '0' <= text[2] <= '9':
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
        if sequence_idx.__class__ is int and sequence_idx >= 0:
            try:                    # the common case, checked by the list lookups themselves
                pattern_idx = self.pattern_seq[sequence_idx]
                if pattern_idx >= 0:
                    return self.patterns[pattern_idx]
            except IndexError:
                pass
        else:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")
        pattern_idx = self.pattern_seq[sequence_idx]
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Order {sequence_idx} names pattern {pattern_idx}, which the song does not have "
                             f"({self._patterns_text()}), so the order plays no rows.")
        return self.patterns[pattern_idx]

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
        self._check_same_format(other, 'diff')
        if max_differences is not None and (not _is_index(max_differences)
                                            or max_differences < 1):
            raise ValueError(f"Invalid max_differences {max_differences!r} (expected an integer >= 1, or None).")
        return _diff.diff_songs(self, other, waveforms=waveforms, max_differences=max_differences)

    def musical_diff(self, other: 'Song', *, time_tol: float = 1e-4, ignore_channel_order: bool = False,
                     max_differences: int | None = None) -> list[MusicalDifference]:
        """Compare played rows with another song of this format. See :func:`nodmod.musical_diff`."""
        from ._musical_diff import musical_diff
        return musical_diff(self, other, time_tol=time_tol, ignore_channel_order=ignore_channel_order,
                            max_differences=max_differences)

    def _check_same_format(self, src: 'Song', method: str) -> None:
        """Raise TypeError unless ``src`` is a song of this song's format."""
        if type(src) is type(self):
            return
        if isinstance(src, Song) and self._codec_class() is src._codec_class():
            return
        if method == 'diff':
            raise TypeError(f"Cannot diff {type(self).__name__} with {type(src).__name__}.")
        raise TypeError(f"{method} needs a {type(self).__name__} source, got {type(src).__name__}: "
                        "different formats or custom codec overrides are incompatible.")

    def _codec_class(self) -> type['Song']:
        """Recognize empty subclasses without confusing a derived format with its parent."""
        from ._formats import BY_NAME

        cls = type(self)
        spec = BY_NAME.get(self.file_extension)
        if spec is None:
            return cls
        codec = spec.load_class()
        # A plain subclass adds only class metadata. Any additional behavior
        # or state may affect the representation, so require an exact type.
        while cls is not codec:
            if len(cls.__bases__) != 1 or not issubclass(cls, codec):
                return cls
            if any(name != '_abc_impl' and (not name.startswith('__') or callable(value))
                   for name, value in vars(cls).items()):
                return cls
            cls = cls.__bases__[0]
        return codec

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
            stacklevel=_user_stacklevel(),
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


# _PlaceholderPatterns subclasses Song: imported once Song is defined (re-exported for the format modules).
from ._placeholders import _PlaceholderPatterns as _PlaceholderPatterns  # noqa: E402
