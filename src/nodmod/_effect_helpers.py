"""The named effect helpers of every format (``set_vibrato``, ``set_volume``, ...).

``Song`` mixes in :class:`_EffectHelpersMixin`. Each helper validates its
arguments, packs them into an effect parameter and writes the format's own
command, looked up by effect name in ``nodmod.effects.EFFECT_CODES``; formats
override single helpers where their effects differ.
"""
from __future__ import annotations

import collections
import copy
import functools
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from ._song_util import _index, _user_stacklevel
from .effects import _DECIMAL_PATTERN_BREAK, _FINE_SLIDES_IN_COMMAND, EFFECT_CODES, format_named_effect

if TYPE_CHECKING:
    from .playback import TimingSetup
    from .types import Note, Pattern

__all__: list[str] = []

_P = ParamSpec('_P')
_R = TypeVar('_R')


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
          global effects that work from another channel. Loop markers and
          repeats that depend on channel memory must stay together.
        - ``'second_column'``: write it into the cell's next free effect column
          (``effect2`` in ULT, IMF, DBM, MDL, AMS, GDM and MED, then ``effect3``
          and ``effect4`` in AMS, GDM and MED), else ``ValueError``.

        In cells with several effect columns, a cell does not always play every
        column (an AMS cell plays one command; ULT, IMF and MDL cells play a
        second one only in the volume column). A speed, tempo, jump, break,
        loop or row delay that another column of the cell would keep from
        playing, or a write that would keep one from playing, raises
        ``ValueError`` (``'free_channel'`` moves the effect instead); one that
        loses to the same kind of command in another column is written there.

        The helpers return the channel written to, or ``None`` when the effect
        went into the volume column.
        """


_IF_OCCUPIED = frozenset({'replace', 'raise', 'volume_column', 'free_channel', 'second_column'})
_IF_OCCUPIED_TEXT = "replace, raise, volume_column, free_channel, second_column"   # as errors list them


def _cell_place(sequence_idx: int, channel: int, row: int) -> str:
    """How errors name a cell."""
    return f"Sequence position {sequence_idx}, channel {channel}, row {row}"


# IT volume-column tone portamento: speeds for gx (x = index).
_IT_VOLUME_TONE_PORTAMENTO = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)


def _sequence_idx_keyword(name: str, kwargs: dict[str, object]) -> None:
    """Rename an old ``pattern=`` keyword to ``sequence_idx=`` in ``kwargs``, with a ``DeprecationWarning``."""
    if 'pattern' in kwargs:
        if 'sequence_idx' in kwargs:
            raise TypeError(f"{name}() got both 'pattern' and 'sequence_idx'.")
        warnings.warn(
            f"{name}(pattern=...) is deprecated; use sequence_idx=... "
            "(it is an order-list position, not a pattern index).",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        kwargs['sequence_idx'] = kwargs.pop('pattern')


def _old_pattern_keyword(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """Accept the old ``pattern=`` keyword for a method whose first argument is now ``sequence_idx``."""
    @functools.wraps(method)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        _sequence_idx_keyword(method.__name__, kwargs)
        return method(*args, **kwargs)
    return wrapper


def _renamed_keywords(**renames: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Accept a method's old keyword names (``old='new'``): an old name keeps working with a
    ``DeprecationWarning`` naming the new one, and giving both raises ``TypeError``. Positional calls are
    unaffected."""
    def decorate(method: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(method)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if kwargs:
                for old, new in renames.items():
                    if old in kwargs:
                        name = f"{type(args[0]).__name__}.{method.__name__}" if args else method.__name__
                        if new in kwargs:
                            raise TypeError(f"{name}() got both {old!r} and {new!r}.")
                        warnings.warn(f"{name}({old}=...) is deprecated; use {new}=... instead.",
                                      DeprecationWarning, stacklevel=_user_stacklevel())
                        kwargs[new] = kwargs.pop(old)
            return method(*args, **kwargs)
        return wrapper
    return decorate


def _effect_helper(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """Mark a public effect helper: document it, check ``if_occupied`` and accept the old ``pattern=`` keyword.

    The helper itself takes ``if_occupied`` (keyword only), passes it to the
    writer and returns the channel written to (``None`` for the volume column).

    The first argument of the effect helpers is an order-list (sequence)
    position, like ``set_note``'s ``sequence_idx``; before 1.0.9 it was called
    ``pattern``. Positional calls are unaffected; ``pattern=`` keeps working
    with a ``DeprecationWarning``.
    """
    @functools.wraps(method)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if_occupied = kwargs.get('if_occupied', 'replace')
        if if_occupied not in _IF_OCCUPIED:
            raise ValueError(f"Invalid if_occupied {if_occupied!r} (expected one of {_IF_OCCUPIED_TEXT}).")
        _sequence_idx_keyword(method.__name__, kwargs)
        return method(*args, **kwargs)
    wrapper.__doc__ = (method.__doc__ or '').rstrip() + _EFFECT_HELPER_ARGS
    return wrapper


def _timing_kind(command: tuple[str, int]) -> tuple[str, int | None]:
    """What a playback-simulation command ``(letter, param)`` sets: its letter (``'S'``: with the sub-command,
    loop or delay)."""
    letter, param = command
    return letter, param >> 4 if letter == 'S' else None


def _kinds_overlap(a: str, b: str) -> bool:
    """Whether two different global-effect kinds set the same thing: one sets everything the other's command
    sets (ULT ``F00``, kind ``'F'``, sets both the speed and the tempo: ``'F:speed'``, ``'F:tempo'``)."""
    return a == b.split(':')[0] or b == a.split(':')[0]


class _EffectHelpersMixin:
    """Named effect helpers, mixed into ``Song`` (which provides the cell access they use)."""

    if TYPE_CHECKING:
        # For type checkers only: what the helpers use of the song they are mixed into (see Song).
        _EFFECT_COLUMNS: tuple[str, ...]
        _MIN_TEMPO_COMMAND: int
        patterns: list[Pattern]
        n_channels: int

        @property
        def file_extension(self) -> str: ...
        @property
        def _effect_format(self) -> str: ...
        def get_note_raw(self, sequence_idx: int, row: int, channel: int) -> Note: ...
        def set_effect(self, sequence_idx: int, channel: int, row: int, effect: str = "", *,
                       column: str = 'effect') -> None: ...
        def set_n_channels(self, n: int) -> None: ...
        def _global_effect_kind(self, effect: str) -> str: ...
        def _timing_setup(self) -> TimingSetup: ...
        def _get_sequence_pattern(self, sequence_idx: int) -> Pattern: ...
        def _format_label(self) -> str: ...
        def _on_mutation(self) -> None: ...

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
        tempo over an old one) is allowed. In cells with several effect
        columns, the same goes for what the cell plays (see
        :meth:`_column_conflict`).
        """
        if sequence_idx.__class__ is not int or channel.__class__ is not int or row.__class__ is not int:
            sequence_idx, channel = _index('sequence index', sequence_idx), _index('channel index', channel)
            row = _index('row index', row)
        new = format_named_effect(self._effect_format, name, value)
        note = self.get_note_raw(sequence_idx, row, channel)
        current = note.effect
        policy = if_occupied
        new_kind = self._global_effect_kind(new)
        current_kind = self._global_effect_kind(current)
        same_kind = bool(new_kind) and current_kind == new_kind
        extra_columns = self._EFFECT_COLUMNS[1:]   # effect2 (AMS: to effect4); none in most formats
        others = [getattr(note, column) for column in extra_columns]

        def write_at(target: int, column: str = 'effect') -> int:
            if name == 'pattern_loop' and target != channel and not self._can_move_loop(
                    sequence_idx, channel, row, target, value, new in (current, *others)):
                raise ValueError(f"Pattern loop {new} uses channel-specific memory. "
                                 "Write both loop commands on the same channel.")
            self.set_effect(sequence_idx, target, row, new, column=column)
            return target

        if extra_columns and any(effect == new and self._column_plays(note, channel, column)
                                 for column, effect in zip(extra_columns, others)):
            return channel                   # another column already plays it: nothing to write
        if extra_columns and new_kind and policy in ('replace', 'free_channel') and not same_kind:
            for column, effect in zip(extra_columns, others):
                if effect and self._global_effect_kind(effect) == new_kind:
                    # The same kind of global effect in another column: replaced where it is, not left
                    # to compete with the new one.
                    return write_at(*self._playing_place(sequence_idx, channel, row, column, new, policy))
        # A cell is occupied when any of its effect columns holds something else.
        occupant = current or next((effect for effect in others if effect and effect != new), '')
        if policy == 'second_column' and not current:
            occupant = ''                    # the first column is free
        if occupant and occupant != new and policy != 'replace' and not (policy == 'free_channel' and same_kind):
            if policy == 'raise':
                raise ValueError(f"{_cell_place(sequence_idx, channel, row)} already holds {occupant}; not writing "
                                 f"{new} (if_occupied='raise').")
            if policy == 'volume_column':
                self._write_in_volume_column(sequence_idx, channel, row, name, value, new, occupant)
                return None
            if policy == 'second_column':
                self._write_in_second_column(sequence_idx, channel, row, new)
                return channel
            return write_at(self._free_effect_channel(sequence_idx, channel, row, new))
        else:
            if current_kind and current_kind != new_kind:
                raise ValueError(
                    f"{_cell_place(sequence_idx, channel, row)} holds {current}, which affects the whole song; "
                    f"writing {new} there would remove it. "
                    "Use a free channel (if_occupied='free_channel'), or clear the cell with set_effect(..., '') first."
                )
            for effect in others if new_kind else ():
                kind = self._global_effect_kind(effect)
                if kind and kind != new_kind and _kinds_overlap(kind, new_kind):
                    raise ValueError(
                        f"{_cell_place(sequence_idx, channel, row)} holds {effect} in its second effect column, "
                        f"which sets what {new} would set "
                        "too. Use a free channel (if_occupied='free_channel'), or clear it with set_effect2(..., '') "
                        "first.")
            return write_at(*self._playing_place(sequence_idx, channel, row, 'effect', new, policy))

    def _can_move_loop(self, sequence_idx: int, channel: int, row: int, target: int,
                       count: int, already_stored: bool) -> bool:
        """A loop jumps on every channel, but its start and repeat counter usually belong to one."""
        setup = self._timing_setup()
        if setup.rules.shared_loop:
            return True
        letter, base = ('E', 0x60) if setup.rules.e_commands else ('S', 0xB0)
        if already_stored:
            # A DBM command in either column can already play on the destination.
            pat = self._get_sequence_pattern(sequence_idx)
            if (target, letter, base + count) in setup.commands(pat, row):
                return True
        # A lone repeat uses the same default start on either channel. Check
        # all patterns because a loop start can survive a pattern change.
        return count > 0 and not any(
            ch in (channel, target) and cmd == letter and param >> 4 == base >> 4
            for pattern in setup.patterns if pattern is not None
            for r in range(pattern.n_rows)
            for ch, cmd, param in setup.commands(pattern, r)
        )

    def _playing_place(self, sequence_idx: int, channel: int, row: int, column: str, new: str,
                       policy: str) -> tuple[int, str]:
        """``(channel, column)`` to write ``new`` into instead of the cell's ``column``, so that the cell's
        effect columns do not keep each other's timing commands from playing (see :meth:`_column_conflict`).

        A command that loses to the same kind of command in another column goes there
        (``'replace'``, ``'free_channel'``); with ``'free_channel'`` a global effect moves to a free
        channel; otherwise ``ValueError``.
        """
        note = self.get_note_raw(sequence_idx, row, channel)
        problem = self._column_conflict(note, channel, column, new)
        if problem is None:
            return channel, column
        kind = self._global_effect_kind(new)
        if kind and policy in ('replace', 'free_channel'):
            for other in self._EFFECT_COLUMNS:
                held = getattr(note, other)
                if other != column and held and self._global_effect_kind(held) == kind \
                        and self._column_conflict(note, channel, other, new) is None:
                    return channel, other
        if kind and policy == 'free_channel':
            return self._free_effect_channel(sequence_idx, channel, row, new), 'effect'
        # A free channel helps a global effect only: another acts on its own channel's note.
        hint = "Use a free channel (if_occupied='free_channel'), or clear" if kind else "Clear"
        raise ValueError(f"Sequence position {sequence_idx}, channel {channel}, row {row}: {problem}. {hint} the "
                         "other column with set_effect first.")

    def _column_conflict(self, note: Note, channel: int, column: str, new: str) -> str | None:
        """Why ``new`` cannot go into ``note``'s ``column``, or None.

        In formats whose cells have several effect columns, a cell does not always
        play them all (an AMS cell plays one command, ranked; ULT, IMF and MDL cells
        play a second one only in the volume column). This checks the timing commands
        (speed, tempo, jumps, breaks, loops, row delays) the cell plays on its own, by
        the format's rules: ``new`` must not lose to another column, nor make another
        column's command of a different kind stop playing. Commands a format moves to
        another channel of the row count as playing.
        """
        others = [other for other in self._EFFECT_COLUMNS if other != column and getattr(note, other)]
        if not others:
            return None

        def played(cell_column: str, value: str, blank: bool = False) -> collections.Counter[tuple[str, int]]:
            cell = copy.copy(note)
            if blank:
                for other in others:
                    setattr(cell, other, '')
            setattr(cell, cell_column, value)
            return self._cell_timing(cell, channel)

        with_new, without = played(column, new), played(column, '')
        alone = played(column, new, blank=True)
        held = ' and '.join(getattr(note, other) for other in others)
        if not alone <= with_new:
            # What ``new`` plays on its own must play in the cell: another column may drop it (an AMS
            # speed drops a tempo, the later of two speeds wins) or change it (an AMS 2D-3F after it).
            return f"the cell's {held} would keep {new} from playing"
        lost = {_timing_kind(command) for command in without - with_new} - {_timing_kind(c) for c in alone}
        if lost:
            return f"{new} would keep the cell's {held} from playing"
        return None

    def _column_plays(self, note: Note, channel: int, column: str) -> bool:
        """Whether ``note`` plays the timing commands its ``column`` plays on its own (see
        :meth:`_column_conflict`; always True for a column without one)."""
        alone = copy.copy(note)
        for other in self._EFFECT_COLUMNS:
            if other != column:
                setattr(alone, other, '')
        return self._cell_timing(alone, channel) <= self._cell_timing(note, channel)

    def _cell_timing(self, note: Note, channel: int) -> collections.Counter[tuple[str, int]]:
        """The timing commands ``(letter, param)`` a cell plays on its own: alone on a row of an empty song of this
        format (whichever channel of the row a command ends up on)."""
        scratch = type(self)()
        if hasattr(self, 'version'):     # formats with several file versions
            setattr(scratch, 'version', self.version)
        if scratch.n_channels != self.n_channels:
            scratch.set_n_channels(self.n_channels)
        pat = scratch.patterns[0]
        pat.data[channel][0] = note
        return collections.Counter((letter, param) for _, letter, param in scratch._timing_setup().commands(pat, 0))

    def _write_in_second_column(self, sequence_idx: int, channel: int, row: int, new: str) -> None:
        """Write ``new`` into the cell's first free effect column after the first (``if_occupied='second_column'``)."""
        note = self.get_note_raw(sequence_idx, row, channel)
        where = _cell_place(sequence_idx, channel, row)
        if 'effect2' not in self._EFFECT_COLUMNS:
            raise ValueError(f"{where} already holds {note.effect}, and {self.file_extension.upper()} cells have "
                             f"one effect column; not writing {new}.")
        columns = self._EFFECT_COLUMNS[1:]
        if any(getattr(note, column) == new and self._column_plays(note, channel, column) for column in columns):
            return
        free = next((column for column in columns if not getattr(note, column)), None)
        if free is None:
            held = ' and '.join(getattr(note, column) for column in self._EFFECT_COLUMNS)
            raise ValueError(f"{where} already holds {held}; not writing {new}.")
        problem = self._column_conflict(note, channel, free, new)
        if problem is not None:
            raise ValueError(f"{where}: {problem}; not writing {new} (if_occupied='second_column').")
        self.set_effect(sequence_idx, channel, row, new, column=free)

    def _free_effect_channel(self, sequence_idx: int, channel: int, row: int, new: str) -> int:
        """The nearest channel (right first) whose effect column is free on this row, for a global effect."""
        if not self._global_effect_kind(new):
            raise ValueError(f"{new} acts on its own channel's note, so it cannot move to another channel "
                             "(if_occupied='free_channel' is for speed, tempo, jumps, breaks and global volume).")
        n = self.n_channels
        for other in list(range(channel + 1, n)) + list(range(channel - 1, -1, -1)):
            cell = self.get_note_raw(sequence_idx, row, other)
            if not any(getattr(cell, column) for column in self._EFFECT_COLUMNS) and self._channel_plays_effects(other):
                return other
        raise ValueError(f"Sequence position {sequence_idx}, row {row} has no channel with a free effect column for {new}.")

    def _channel_plays_effects(self, channel: int) -> bool:
        """Whether the tracker acts on this channel's effects (S3M: not on disabled channels)."""
        return True

    def _volume_column_equivalent(self, name: str, value: int) -> tuple[str, int] | None:
        """The ``(VOLUME_COLUMN_COMMANDS name, value)`` that does exactly what effect ``name`` does, or None."""
        fmt = self._effect_format
        hi, lo = value >> 4, value & 0x0F
        if value == 0 and name not in ('tone_portamento', 'volume'):
            return None  # x00 repeats the last value; the volume column has no such memory
        if name == 'volume' and value <= 64:
            return 'volume', value
        if name == 'volume_slide' and (hi == 0 or lo == 0) and (fmt == 'xm' or (hi, lo) != (0x0F, 0x0F)):
            if fmt in ('it', 'mptm') and (hi == 0x0F or lo == 0x0F) and value not in (0x0F, 0xF0):
                return None  # IT DxF / DFx are fine slides
            return ('volume_slide_up', hi) if hi else ('volume_slide_down', lo)
        if name in ('fine_volume_slide_up', 'fine_volume_slide_down'):
            return name, value
        if name == 'panning_slide' and fmt == 'xm' and (hi == 0 or lo == 0):
            return ('panning_slide_right', hi) if hi else ('panning_slide_left', lo)
        if name in ('portamento_up', 'portamento_down') and fmt in ('it', 'mptm') and value % 4 == 0:
            return name, value // 4  # IT's volume-column portamento moves 4 times as far
        if name == 'tone_portamento':
            if fmt == 'xm' and lo == 0:
                return 'tone_portamento', hi  # FT2: speed x * 16
            if fmt in ('it', 'mptm') and value in _IT_VOLUME_TONE_PORTAMENTO:
                return 'tone_portamento', _IT_VOLUME_TONE_PORTAMENTO.index(value)
        if name == 'vibrato' and hi == 0:
            return 'vibrato_depth', lo  # the speed is the last one used, as in 40y / H0y
        return None

    def _write_in_volume_column(self, sequence_idx: int, channel: int, row: int, name: str, value: int,
                                new: str, occupant: str) -> None:
        note = self.get_note_raw(sequence_idx, row, channel)
        where = _cell_place(sequence_idx, channel, row)
        if not hasattr(note, 'vol_cmd'):
            raise ValueError(f"{where} already holds {occupant}, and {self.file_extension.upper()} has no "
                             f"volume column that can play {new}.")
        if note.vol_cmd:
            raise ValueError(f"{where} already holds {note.effect} and a volume-column command; not writing {new}.")
        equivalent = self._volume_column_equivalent(name, value)
        if equivalent is None or self._effect_format not in self.VOLUME_COLUMN_COMMANDS[equivalent[0]][1] \
                or equivalent[1] > self.VOLUME_COLUMN_COMMANDS[equivalent[0]][1][self._effect_format]:
            raise ValueError(f"{where} already holds {note.effect}, and the {self.file_extension.upper()} volume "
                             f"column has no exact equivalent of {new}.")
        self.set_volume_column(sequence_idx, channel, row, *equivalent)

    # The highest speed ``set_speed`` writes: MOD/XM ``F20`` and up set the tempo, S3M/IT ``Axx`` go to 255.
    _MAX_SPEED = 31

    def _check_volume_can_be_emptied(self, note: Note) -> None:
        """Raise ValueError if this cell must keep a volume (669 notes do)."""

    @staticmethod
    def _check_range(what: str, value: object, lo: int, hi: int) -> int:
        """``value`` as an ``int`` (it may be a numpy integer); ValueError unless it is one from ``lo`` to ``hi``."""
        try:
            number = _index(what, value)
        except TypeError:
            raise ValueError(f"Invalid {what} {value!r} (expected {lo}-{hi}).") from None
        if not lo <= number <= hi:
            raise ValueError(f"Invalid {what} {number!r} (expected {lo}-{hi}).")
        return number

    @staticmethod
    def _up_down_param(what: str, slide: int) -> int:
        """Pack a signed slide (-15..15) as ``x0`` (up) or ``0y`` (down)."""
        slide = _EffectHelpersMixin._check_range(what, slide, -15, 15)
        return slide << 4 if slide > 0 else -slide

    def _write_up_down(self, sequence_idx: int, channel: int, row: int, slide: int, up: str, down: str, what: str,
                       limit: int, if_occupied: str = 'replace') -> int | None:
        """Write ``up`` for a positive slide and ``down`` for a negative one (0 writes ``up`` with 0)."""
        slide = self._check_range(what, slide, -limit, limit)
        if slide >= 0:
            return self._write_named_effect(sequence_idx, channel, row, up, slide, if_occupied)
        return self._write_named_effect(sequence_idx, channel, row, down, -slide, if_occupied)

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace') -> int | None:
        """Set the tempo in BPM (normally 32–255, ULT 48–255, DSym 1–255).

        MOD and XM use ``Fxx``, S3M and IT use ``Txx`` and DSym uses ``2Fxxx``.
        Also available as ``set_bpm``.
        """
        bpm = self._check_range("tempo", bpm, self._MIN_TEMPO_COMMAND, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'tempo', bpm, if_occupied=if_occupied)

    @_effect_helper
    def set_speed(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace') -> int | None:
        """Set the speed in ticks per row: ``Fxx`` in MOD/XM (1-31), ``Axx`` in S3M/IT (1-255). Alias: ``set_ticks_per_row``."""
        ticks = self._check_range("ticks per row", ticks, 1, self._MAX_SPEED)
        return self._write_named_effect(sequence_idx, channel, row, 'speed', ticks, if_occupied=if_occupied)

    # Earlier names, kept as aliases.
    set_bpm = set_tempo
    set_ticks_per_row = set_speed

    @_effect_helper
    def set_arpeggio(self, sequence_idx: int, channel: int, row: int, note1: int, note2: int,
                     *, if_occupied: str = 'replace') -> int | None:
        """Cycle the note through +0, +note1 and +note2 semitones each tick (``0xy`` / ``Jxy``)."""
        note1 = self._check_range("arpeggio offset", note1, 0, 15)
        note2 = self._check_range("arpeggio offset", note2, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'arpeggio', note1 << 4 | note2,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_panning(self, sequence_idx: int, channel: int, row: int, panning: int, *, if_occupied: str = 'replace') -> int | None:
        """Set the channel panning, 0 (left) to 255 (right).

        Written as ``8xx`` in MOD/XM, ``Xxx`` in IT, ``S8x`` in S3M and ``E8x`` in
        MTM (which have 16 positions, so the value is rounded down to a multiple of 16).
        """
        panning = self._check_range("panning", panning, 0, 255)
        if self._effect_format == 'dsym':
            panning = 1 + (panning * 6 + 127) // 255
        elif '{:X}' in EFFECT_CODES[self._effect_format].get('panning', ''):    # a 4-bit position (S8x, E8x)
            panning >>= 4
        return self._write_named_effect(sequence_idx, channel, row, 'panning', panning, if_occupied=if_occupied)

    @_effect_helper
    def set_sample_offset(self, sequence_idx: int, channel: int, row: int, offset: int,
                          *, if_occupied: str = 'replace') -> int | None:
        """Start the note's sample at ``offset * 256`` samples (``9xx`` / ``Oxx``)."""
        offset = self._check_range("sample offset", offset, 0, 2047 if self._effect_format == 'dsym' else 255)
        return self._write_named_effect(sequence_idx, channel, row, 'sample_offset', offset, if_occupied=if_occupied)

    @_effect_helper
    def set_position_jump(self, sequence_idx: int, channel: int, row: int, pos: int, *, if_occupied: str = 'replace') -> int | None:
        """After this row, jump to order-list position ``pos`` (``Bxx``)."""
        pos = self._check_range("position jump", pos, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'position_jump', pos, if_occupied=if_occupied)

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace') -> int | None:
        """After this row, continue at row ``row_target`` of the next pattern.

        Written as ``Dxx`` in MOD/XM and ``Cxx`` in S3M/IT; MOD, XM and S3M
        store the row as two decimal digits (0-99), IT in hexadecimal (0-255).
        """
        row_target = self._check_range("pattern break row", row_target, 0,
                          99 if self._effect_format in _DECIMAL_PATTERN_BREAK else 255)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_break', row_target,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_portamento(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace') -> int | None:
        """Slide the pitch up (positive) or down (negative) by ``slide`` units per tick.

        MOD/XM write ``1xx``/``2xx`` (up to 255); S3M/IT write ``Fxx``/``Exx``
        (and DBM and MDL ``1xx``/``2xx``), where values above 0xDF are reserved for fine slides (see
        :meth:`set_fine_portamento`). A slide of 0 writes ``100`` / ``F00``, which
        repeats the previous slide in formats with effect memory (XM, S3M, IT).
        """
        limit = 0xDF if self._effect_format in _FINE_SLIDES_IN_COMMAND or self._effect_format in ('dbm', 'mdl') else 255
        return self._write_up_down(sequence_idx, channel, row, slide, 'portamento_up', 'portamento_down',
                                   "portamento slide", limit, if_occupied=if_occupied)

    @_effect_helper
    def set_fine_portamento(self, sequence_idx: int, channel: int, row: int, slide: int,
                            *, if_occupied: str = 'replace') -> int | None:
        """Slide the pitch once, on the first tick only, up (positive) or down (negative), -15..15."""
        return self._write_up_down(sequence_idx, channel, row, slide, 'fine_portamento_up', 'fine_portamento_down',
                                   "fine portamento", 15, if_occupied=if_occupied)

    @_effect_helper
    def set_extra_fine_portamento(self, sequence_idx: int, channel: int, row: int, slide: int,
                                  *, if_occupied: str = 'replace') -> int | None:
        """Like :meth:`set_fine_portamento` with 4x finer steps (XM ``X1x``/``X2x``, S3M/IT ``FEx``/``EEx``, DBM and MDL
        ``1Ex``/``2Ex``)."""
        return self._write_up_down(sequence_idx, channel, row, slide,
                                   'extra_fine_portamento_up', 'extra_fine_portamento_down',
                                   "extra fine portamento", 15, if_occupied=if_occupied)

    @_effect_helper
    def set_tone_portamento(self, sequence_idx: int, channel: int, row: int, speed: int,
                            *, if_occupied: str = 'replace') -> int | None:
        """Glide from the previous note to this row's note at ``speed`` (``3xx`` / ``Gxx``; 0 reuses the last speed)."""
        speed = self._check_range("tone portamento speed", speed, 0, 255)
        return self._write_named_effect(sequence_idx, channel, row, 'tone_portamento', speed, if_occupied=if_occupied)

    @_effect_helper
    def set_tone_portamento_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                  *, if_occupied: str = 'replace') -> int | None:
        """Continue the tone portamento while sliding the volume up (positive) or down (``5xy`` / ``Lxy``)."""
        value = self._up_down_param("tone portamento slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'tone_portamento_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_volume(self, sequence_idx: int, channel: int, row: int, volume: int, *, if_occupied: str = 'replace') -> int | None:
        """Set the note volume, 0-64.

        MOD/XM write a ``Cxx`` effect; S3M and IT have no set-volume effect, so
        they write the cell's volume column instead.
        """
        volume = self._check_range("volume", volume, 0, 64)
        return self._write_named_effect(sequence_idx, channel, row, 'volume', volume, if_occupied=if_occupied)

    # Volume-column commands: name -> (letter, {format: largest value}). The value
    # is what the column stores: slides and vibrato are 0-15 in XM and 0-9 in IT;
    # IT's tone portamento 0-9 picks a speed from a table (1, 4, 8, 16, 32, 64, 96,
    # 128, 255), XM's is 0-15 (times 16). S3M, STM (and STX, which uses STM's
    # effects) and 669 cells hold only a volume.
    VOLUME_COLUMN_COMMANDS: dict[str, tuple[str, dict[str, int]]] = {
        'volume': ('v', {'xm': 64, 'it': 64, 's3m': 64, 'stm': 64, '669': 15, 'ptm': 64, 'far': 15,
                         'dsm': 64, 'amf': 64, 'psm': 64, 'dtm': 62, 'dtm206': 64, 'gtk': 64, 'gt2': 64}),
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
        'sample_offset': ('o', {'it': 9}),
        'panning_slide_left': ('l', {'xm': 15}),
        'panning_slide_right': ('r', {'xm': 15}),
    }
    for _letter, _limits in VOLUME_COLUMN_COMMANDS.values():
        if 'it' in _limits:
            _limits['mptm'] = _limits['it']
    del _letter, _limits

    @_effect_helper
    def set_volume_column(self, sequence_idx: int, channel: int, row: int, command: str | None, value: int = 0,
                          *, if_occupied: str = 'replace') -> None:
        """Write a command into the cell's volume column, leaving the effect column as it is.

        ``command`` is a name from ``VOLUME_COLUMN_COMMANDS`` (e.g. ``'vibrato_depth'``,
        ``'panning'``, ``'volume_slide_up'``), or ``None`` to empty the column. XM and IT
        have the full set (``vibrato_speed`` and the panning slides are XM only,
        ``portamento_up`` / ``_down`` IT only); S3M, STM, STX and PTM only ``'volume'``
        (0-64), 669 and FAR only ``'volume'`` (0-15; a 669 note always keeps one, so it
        cannot be emptied). MOD, MTM, DIGI, OKT, SFX and STP have no volume column. Panning
        is 0 (left) to 64 (right); XM stores 16 positions, so it is rounded to a
        multiple of 4 (at most 60).
        """
        fmt = self._effect_format
        name = self.file_extension.upper()
        note: Any = self.get_note_raw(sequence_idx, row, channel)   # the format's cell: volume columns differ
        if command is None:
            if hasattr(note, 'vol_cmd'):
                note.vol_cmd, note.vol_val = '', -1
            elif hasattr(note, 'volume'):
                self._check_volume_can_be_emptied(note)
                note.volume = -1
            else:
                raise NotImplementedError(f"{name} cells have no volume column.")
            self._on_mutation()
            return
        if command not in self.VOLUME_COLUMN_COMMANDS:
            raise ValueError(f"Unknown volume-column command {command!r} "
                             f"(expected one of {sorted(self.VOLUME_COLUMN_COMMANDS)}).")
        letter, limits = self.VOLUME_COLUMN_COMMANDS[command]
        if fmt not in limits:
            have = sorted(cmd for cmd, (_, lim) in self.VOLUME_COLUMN_COMMANDS.items() if fmt in lim)
            if not have:
                raise NotImplementedError(f"{name} cells have no volume column.")
            raise NotImplementedError(f"The {name} volume column has no {command!r} (it has {', '.join(have)}).")
        value = self._check_range(f"{command} value", value, 0, limits[fmt])
        if not hasattr(note, 'vol_cmd'):     # a volume-only column (S3M, STM, STX, 669, PTM, FAR)
            note.volume = value
        else:
            if fmt == 'xm' and letter == 'p':
                value = min(15, round(value / 4)) * 4
            note.vol_cmd, note.vol_val = letter, value
        self._on_mutation()

    @_effect_helper
    def set_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace') -> int | None:
        """Slide the volume up (positive) or down (negative) on every tick but the first (``Axy`` / ``Dxy``)."""
        value = self._up_down_param("volume slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'volume_slide', value, if_occupied=if_occupied)

    @_effect_helper
    def set_fine_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                              *, if_occupied: str = 'replace') -> int | None:
        """Change the volume once, on the first tick, up (positive) or down (``EAx``/``EBx`` / ``DxF``/``DFx``).

        The slide must not be 0. In S3M/IT the largest fine slide down is 14:
        ``D0F`` is a normal slide down by 15 and ``DFF`` a fine slide *up* by 15.
        """
        if slide == 0:
            raise ValueError("Invalid fine volume slide 0 (expected -15..-1 or 1..15).")
        if slide == -15 and self._effect_format in _FINE_SLIDES_IN_COMMAND:
            letter = 'A' if self._effect_format == 'ptm' else 'D'
            raise ValueError(f"{self._format_label()} fine volume slides go down by at most 14 "
                             f"({letter}FF means a fine slide up by 15).")
        return self._write_up_down(sequence_idx, channel, row, slide, 'fine_volume_slide_up', 'fine_volume_slide_down',
                                   "fine volume slide", 15, if_occupied=if_occupied)

    @_effect_helper
    def set_vibrato(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                    *, if_occupied: str = 'replace') -> int | None:
        """Oscillate the pitch (``4xy`` / ``Hxy``). Speed and depth are 0-15; 0 reuses the previous value."""
        speed = self._check_range("vibrato speed", speed, 0, 15)
        depth = self._check_range("vibrato depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_fine_vibrato(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                         *, if_occupied: str = 'replace') -> int | None:
        """Vibrato with 4x finer depth (S3M/IT ``Uxy``)."""
        speed = self._check_range("vibrato speed", speed, 0, 15)
        depth = self._check_range("vibrato depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'fine_vibrato', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_vibrato_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace') -> int | None:
        """Continue the vibrato while sliding the volume up (positive) or down (``6xy`` / ``Kxy``)."""
        value = self._up_down_param("vibrato slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_tremolo(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                    *, if_occupied: str = 'replace') -> int | None:
        """Oscillate the volume (``7xy`` / ``Rxy``). Speed and depth are 0-15; 0 reuses the previous value."""
        speed = self._check_range("tremolo speed", speed, 0, 15)
        depth = self._check_range("tremolo depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'tremolo', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_tremor(self, sequence_idx: int, channel: int, row: int, on_ticks: int, off_ticks: int,
                   *, if_occupied: str = 'replace') -> int | None:
        """Switch the note on for ``on_ticks`` and off for ``off_ticks``, repeatedly (XM ``Txy``, S3M/IT ``Ixy``)."""
        on_ticks = self._check_range("tremor on ticks", on_ticks, 0, 15)
        off_ticks = self._check_range("tremor off ticks", off_ticks, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'tremor', on_ticks << 4 | off_ticks,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_glissando(self, sequence_idx: int, channel: int, row: int, on: bool, *, if_occupied: str = 'replace') -> int | None:
        """Make tone portamento slide in whole semitones (``E3x`` / ``S1x``)."""
        return self._write_named_effect(sequence_idx, channel, row, 'glissando', 1 if on else 0,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_vibrato_waveform(self, sequence_idx: int, channel: int, row: int, wave: int,
                             *, if_occupied: str = 'replace') -> int | None:
        """Select the vibrato waveform: 0 sine, 1 ramp down, 2 square, 3 random (+4: don't restart; MOD/XM only)."""
        wave = self._check_range("vibrato waveform", wave, 0, 7 if self._effect_format in ('mod', 'xm') else 3)
        if wave == 0 and self._effect_format == 'digi':
            raise ValueError("DigiBooster plays E40 as 'stop the sample', so the sine vibrato waveform (0, the "
                             "default) cannot be selected; waveforms 1-3 can.")
        return self._write_named_effect(sequence_idx, channel, row, 'vibrato_waveform', wave, if_occupied=if_occupied)

    @_effect_helper
    def set_tremolo_waveform(self, sequence_idx: int, channel: int, row: int, wave: int,
                             *, if_occupied: str = 'replace') -> int | None:
        """Select the tremolo waveform: 0 sine, 1 ramp down, 2 square, 3 random (+4: don't restart; MOD/XM only)."""
        wave = self._check_range("tremolo waveform", wave, 0, 7 if self._effect_format in ('mod', 'xm') else 3)
        return self._write_named_effect(sequence_idx, channel, row, 'tremolo_waveform', wave, if_occupied=if_occupied)

    @_effect_helper
    def set_finetune(self, sequence_idx: int, channel: int, row: int, finetune: int, *, if_occupied: str = 'replace') -> int | None:
        """Override the sample finetune for this note (``E5x`` / ``S2x``, 0-15)."""
        finetune = self._check_range("finetune", finetune, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'finetune', finetune, if_occupied=if_occupied)

    @_effect_helper
    def set_pattern_loop(self, sequence_idx: int, channel: int, row: int, count: int, *, if_occupied: str = 'replace') -> int | None:
        """Mark a loop start (``count=0``) or loop back ``count`` times (``E6x`` / ``SBx``)."""
        count = self._check_range("pattern loop count", count, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_loop', count, if_occupied=if_occupied)

    @_effect_helper
    def set_retrigger(self, sequence_idx: int, channel: int, row: int, interval: int, *, if_occupied: str = 'replace') -> int | None:
        """Restart the note every ``interval`` ticks (``E9x`` / ``Q0x``)."""
        interval = self._check_range("retrigger interval", interval, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'retrigger', interval, if_occupied=if_occupied)

    @_effect_helper
    def set_retrigger_volume_slide(self, sequence_idx: int, channel: int, row: int, volume_slide: int, interval: int,
                                   *, if_occupied: str = 'replace') -> int | None:
        """Retrigger every ``interval`` ticks, changing the volume each time (XM ``Rxy``, S3M/IT ``Qxy``).

        ``volume_slide`` is the tracker's 0-15 code: 0 none, 1-5 subtract 1/2/4/8/16,
        6 x2/3, 7 x1/2, 9-D add 1/2/4/8/16, E x3/2, F x2.
        """
        volume_slide = self._check_range("retrigger volume change", volume_slide, 0, 15)
        interval = self._check_range("retrigger interval", interval, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'retrigger_volume_slide',
                                        volume_slide << 4 | interval, if_occupied=if_occupied)

    @_effect_helper
    def set_note_cut(self, sequence_idx: int, channel: int, row: int, tick: int, *, if_occupied: str = 'replace') -> int | None:
        """Silence the note after ``tick`` ticks (``ECx`` / ``SCx``)."""
        tick = self._check_range("note cut tick", tick, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'note_cut', tick, if_occupied=if_occupied)

    @_effect_helper
    def set_note_delay(self, sequence_idx: int, channel: int, row: int, tick: int, *, if_occupied: str = 'replace') -> int | None:
        """Start this row's note ``tick`` ticks late (``EDx`` / ``SDx``)."""
        tick = self._check_range("note delay tick", tick, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'note_delay', tick, if_occupied=if_occupied)

    @_effect_helper
    def set_pattern_delay(self, sequence_idx: int, channel: int, row: int, rows: int, *, if_occupied: str = 'replace') -> int | None:
        """Repeat this row ``rows`` more times without retriggering notes (``EEx`` / ``SEx``)."""
        rows = self._check_range("pattern delay", rows, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'pattern_delay', rows, if_occupied=if_occupied)

    @_effect_helper
    def set_fine_pattern_delay(self, sequence_idx: int, channel: int, row: int, ticks: int,
                               *, if_occupied: str = 'replace') -> int | None:
        """Extend this row by ``ticks`` extra ticks (IT ``S6x``)."""
        ticks = self._check_range("fine pattern delay", ticks, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'fine_pattern_delay', ticks,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_global_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                          *, if_occupied: str = 'replace') -> int | None:
        """Set the song's global volume: 0-64 in XM (``Gxx``) and S3M (``Vxx``), 0-128 in IT (``Vxx``)."""
        volume = self._check_range("global volume", volume, 0, 128 if self._effect_format in ('it', 'mptm') else 64)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_global_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                *, if_occupied: str = 'replace') -> int | None:
        """Slide the global volume up (positive) or down (negative) (XM ``Hxy``, IT ``Wxy``)."""
        value = self._up_down_param("global volume slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'global_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_panning_slide(self, sequence_idx: int, channel: int, row: int, slide: int, *, if_occupied: str = 'replace') -> int | None:
        """Slide the panning right (positive) or left (negative), -15..15 (XM, IT and DBM ``Pxy``, IMF ``Bxy``,
        AMS ``18xy``).

        XM and IT use opposite nibbles for the two directions; this writes the
        right one for the song's format.
        """
        slide = self._check_range("panning slide", slide, -15, 15)
        right, left = (slide, 0) if slide >= 0 else (0, -slide)
        if self._effect_format in ('it', 'mptm', 'imf', 'dbm', 'ams'):
            value = left << 4 | right   # IT: Px0 = left, P0y = right (IMF Bxy, DBM Pxy and AMS 18xy too)
        else:
            value = right << 4 | left   # XM: Px0 = right, P0y = left
        return self._write_named_effect(sequence_idx, channel, row, 'panning_slide', value, if_occupied=if_occupied)

    @_effect_helper
    def set_channel_volume(self, sequence_idx: int, channel: int, row: int, volume: int,
                           *, if_occupied: str = 'replace') -> int | None:
        """Set the channel volume, 0-64 (IT ``Mxx``); it scales every note on the channel."""
        volume = self._check_range("channel volume", volume, 0, 64)
        return self._write_named_effect(sequence_idx, channel, row, 'channel_volume', volume, if_occupied=if_occupied)

    @_effect_helper
    def set_channel_volume_slide(self, sequence_idx: int, channel: int, row: int, slide: int,
                                 *, if_occupied: str = 'replace') -> int | None:
        """Slide the channel volume up (positive) or down (negative) (IT ``Nxy``)."""
        value = self._up_down_param("channel volume slide", slide)
        return self._write_named_effect(sequence_idx, channel, row, 'channel_volume_slide', value,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_panbrello(self, sequence_idx: int, channel: int, row: int, speed: int, depth: int,
                      *, if_occupied: str = 'replace') -> int | None:
        """Oscillate the panning (IT ``Yxy``). Speed and depth are 0-15."""
        speed = self._check_range("panbrello speed", speed, 0, 15)
        depth = self._check_range("panbrello depth", depth, 0, 15)
        return self._write_named_effect(sequence_idx, channel, row, 'panbrello', speed << 4 | depth,
                                        if_occupied=if_occupied)

    @_effect_helper
    def set_surround(self, sequence_idx: int, channel: int, row: int, on: bool = True, *, if_occupied: str = 'replace') -> int | None:
        """Turn surround sound on or off for the channel (S3M/IT ``S91``/``S90``)."""
        return self._write_named_effect(sequence_idx, channel, row, 'surround', 1 if on else 0, if_occupied=if_occupied)

    @_effect_helper
    def set_reverb(self, sequence_idx: int, channel: int, row: int, on: bool = True, *, if_occupied: str = 'replace') -> int | None:
        """Turn reverb on or off for the channel (S3M/IT ``S99``/``S98``).

        This is a ModPlug extension: it only has an audible effect in players
        that have a reverb processor and have it switched on.
        """
        return self._write_named_effect(sequence_idx, channel, row, 'reverb', 9 if on else 8, if_occupied=if_occupied)

    @_effect_helper
    def set_filter_cutoff(self, sequence_idx: int, channel: int, row: int, cutoff: int,
                          *, if_occupied: str = 'replace') -> int | None:
        """Set the resonant filter cutoff, 0-127 (IT ``Zxx``).

        Uses IT's default MIDI macros, where ``Z00``-``Z7F`` set the cutoff while
        macro ``SF0`` is active (the default). 127 leaves the filter fully open.
        """
        cutoff = self._check_range("filter cutoff", cutoff, 0, 127)
        return self._write_named_effect(sequence_idx, channel, row, 'midi_macro', cutoff, if_occupied=if_occupied)

    @_effect_helper
    def set_new_note_action(self, sequence_idx: int, channel: int, row: int, action: str,
                            *, if_occupied: str = 'replace') -> int | None:
        """Choose what happens to a playing note when a new one starts (IT ``S73``-``S76``).

        :param action: ``'cut'``, ``'continue'``, ``'off'`` (note off) or ``'fade'``.
        """
        codes = {'cut': 3, 'continue': 4, 'off': 5, 'fade': 6}
        if action not in codes:
            raise ValueError(f"Invalid new note action {action!r} (expected one of {list(codes)}).")
        return self._write_named_effect(sequence_idx, channel, row, 'past_note_action', codes[action],
                                        if_occupied=if_occupied)
