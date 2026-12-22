"""OpenMPT modules (``.mptm``).

An MPTM file is an Impulse Tracker file that OpenMPT extends: the header and
pattern layout are IT's, with up to 127 channels (the pattern channel byte
uses 7 bits) and the IT header's 64-entry channel tables continued in an
``STPM`` entry. Song properties IT has no room for follow the samples, in the
``STPM`` block (tempo mode, rows per beat, tempo swing, tempos above 255,
fractional tempos, ...), and a serialized block (``228``, see ``_ssb``) at the
end of the file, which the last four bytes point to, holds the order lists
("sequences", with their own names, restart positions, tempos and speeds), the
per-pattern time signatures and swing, and the parameter-control (PC) events
of plugins. Layouts are the ones OpenMPT reads and writes.
"""
from __future__ import annotations

import numbers
import operator
import dataclasses
import struct
import warnings
from itertools import accumulate
from typing import Any, Literal
from dataclasses import dataclass, field

from . import _ssb
from ._song_util import _is_index
from ._sequences import _MultiSequenceMixin, sequence_attribute
from .itsong import ITSong, _VOLUME_COLUMN
from ._openmpt_ext import OTHER_LIST, InstrumentProperties, instrument_block, tuning_map
from .effects import _unnamed_effect_command
from .playback import ORDER_END, ORDER_SKIP, RULES, TimingSetup
from ._effect_helpers import _renamed_keywords
from .song import _rebuild_order_list, _user_stacklevel
from .types import FileSource, FileTarget, Note, Pattern

ORDER_SKIP_MPTM = 0xFFFE    # "+++" in an MPTM order list
ORDER_END_MPTM = 0xFFFF     # "---"
SWING_UNITY = 1 << 24       # a tempo swing factor of 1 (even rows)

_TEMPO_FRACTION = 10000     # OpenMPT tempos are stored in 1/10000 BPM
_MAX_SEQUENCES = 50
_TEMPO_MODES = ('classic', 'alternative', 'modern')
_PC_NOTES = (0xFB, 0xFC)    # parameter control: smooth, plain
_DEFAULT_ROWS_PER_BEAT, _DEFAULT_ROWS_PER_MEASURE = 4, 16
_SSB_VERSION = 0x01320000   # the version number written in new serialized blocks

# STPM entry codes, as stored (OpenMPT writes most of them as big-endian magic numbers, little-endian).
_TEMPO = b'..TD'
_TEMPO_FRACT = b'DTFR'
_RPB = b'.BPR'
_RPM = b'.MPR'
_CHANNELS = b'...C'
_CHANNEL_SETTINGS = b'SnhC'
_TEMPO_MODE = b'..MT'
_SWING = b'SWNG'
_AUTHOR = b'AUTH'
_RESTART = b'..PR'
_BEHAVIOUR = b'.FSM'
_SAVED_WITH = b'VWSL'
_MIX_LEVELS = b'.MMP'
_CUES = b'CUES'

# OpenMPT's playback behaviour flags (bits of the stored ``_BEHAVIOUR`` entry) that change song timing.
_COMPATIBLE_PLAY = 0
_TEMPO_CLAMP = 8
_LOOP_TARGET_RESET = 16
_FT2_PATTERN_LOOP = 17
_LOOP_BREAK = 26
_LOOP_WITH_JUMPS_OLD = 49
_LOOP_WITH_JUMPS = 103
_IGNORE_UNMAPPED_CELL = 123
_N_BEHAVIOURS = 139
# The flags OpenMPT sets for a new MPTM song.
_DEFAULT_BEHAVIOUR = bytes.fromhex('80a637d786f2050000000000480308')


def _version(text: str) -> int:
    """OpenMPT's 32-bit version number of ``'1.17.02.46'``."""
    return int(''.join(text.split('.')), 16)


def _timing_behaviours(stored: bytes | None, saved_with: int) -> set[int]:
    """The timing flags OpenMPT plays a file with: the stored ones, upgraded by the version that saved it."""
    bits = set()
    stored = stored or b''               # none stored: no flags
    for i in range(min(len(stored), _N_BEHAVIOURS // 8 + 1) * 8):
        if i < _N_BEHAVIOURS and stored[i >> 3] >> (i & 7) & 1:
            bits.add(i)
    if not saved_with:
        return bits                      # OpenMPT upgrades only files that say which version saved them
    if saved_with < _version('1.17.02.46') and saved_with != _version('1.17.00.00'):
        bits.discard(_COMPATIBLE_PLAY)
    if _COMPATIBLE_PLAY in bits and saved_with < _version('1.26.00.00'):
        for bit, text in ((_TEMPO_CLAMP, '1.17.03.02'), (_LOOP_TARGET_RESET, '1.17.02.49'),
                          (_FT2_PATTERN_LOOP, '1.17.02.49'), (_LOOP_BREAK, '1.17.03.02'),
                          (_LOOP_WITH_JUMPS_OLD, '1.25.00.19')):
            v = _version(text)
            if saved_with >= v or saved_with == v & 0xFFFF0000:
                bits.add(bit)
            else:
                bits.discard(bit)
    for bit, text in ((_LOOP_WITH_JUMPS, '1.29.00.32'), (_IGNORE_UNMAPPED_CELL, '1.32.00.13')):
        v = _version(text)
        if saved_with < v & 0xFFFF0000 or v & 0xFFFF0000 < saved_with < v:
            bits.discard(bit)
    if saved_with < _version('1.17.00.00'):
        bits.add(_TEMPO_CLAMP)
    return bits


def _normalized_swing(factors: list[int]) -> list[int]:
    """Tempo swing factors as OpenMPT keeps them: each clamped to 1/4-4, then scaled to average 1."""
    if not factors:
        return []
    out = [min(max(f, SWING_UNITY // 4), SWING_UNITY * 4) for f in factors]
    average = sum(out) // len(out)
    out = [(f * SWING_UNITY + average // 2) // average for f in out]
    out[0] = (out[0] + SWING_UNITY * len(out) - sum(out)) & 0xFFFFFFFF
    return out


def _decode_swing(raw: bytes) -> list[int]:
    if len(raw) < 2:
        return []
    count = struct.unpack_from('<H', raw)[0]
    count = min(count, (len(raw) - 2) // 4)
    return _normalized_swing(list(struct.unpack_from(f'<{count}I', raw, 2)))


def _encode_swing(factors: list[int]) -> bytes:
    return struct.pack(f'<H{len(factors)}I', len(factors), *factors)


def _stable_swing(factors: list[int]) -> list[int]:
    """Normalized until normalizing again keeps them (OpenMPT normalizes on every load)."""
    for _ in range(64):
        normalized = _normalized_swing(factors)
        if normalized == factors:
            break
        factors = normalized
    return factors


def _fitted_swing(factors: list[int] | None, rows_per_beat: int) -> list[int]:
    """Swing as OpenMPT loads and plays it: one factor per row of a beat (missing ones are 1, extra ones
    dropped), normalized again to average 1."""
    if not factors:
        return []
    return _stable_swing((list(factors) + [SWING_UNITY] * rows_per_beat)[:rows_per_beat])


def _tempo_value(raw: int) -> int | float:
    """A tempo in BPM from OpenMPT's 1/10000 units (an int when whole)."""
    return raw // _TEMPO_FRACTION if raw % _TEMPO_FRACTION == 0 else raw / _TEMPO_FRACTION


def _tempo_raw(tempo: int | float) -> int:
    return round(tempo * _TEMPO_FRACTION)


def _pc(pat) -> dict:
    """A pattern's parameter-control events: ``{(row, channel): event}``."""
    return getattr(pat, '_mptm_pc', None) or {}


def _set_pc(pat, events: dict) -> None:
    if events:
        pat._mptm_pc = events
    else:
        pat.__dict__.pop('_mptm_pc', None)


def _keep_pc(pat, keep) -> None:
    """Keep the events at the ``(row, channel)`` positions ``keep(row, channel)`` accepts."""
    events = _pc(pat)
    if events:
        _set_pc(pat, {key: ev for key, ev in events.items() if keep(*key)})


@dataclass
class MPTMSequence:
    """One of an MPTM song's order lists ("sequence" in OpenMPT).

    ``order_list_raw`` holds the stored entries: pattern numbers,
    :data:`ORDER_SKIP_MPTM` (``+++``) and :data:`ORDER_END_MPTM` (``---``);
    ``pattern_seq`` the orders played (up to the first ``---``, without
    ``+++``). Edit the selected sequence through the song (``pattern_seq``,
    ``add_to_sequence``, ...), which keeps both in step; ``pattern_seq`` is the
    one saved. Each sequence has its own start speed, tempo (BPM, fractional
    allowed) and restart position.
    """

    name: str = ''
    order_list_raw: list[int] = field(default_factory=list)
    pattern_seq: list[int] = field(default_factory=list)
    restart_position: int = 0
    initial_speed: int = 6
    initial_tempo: int | float = 125


class MPTMSong(_MultiSequenceMixin, ITSong):
    """OpenMPT song (``.mptm``).

    Everything :class:`ITSong` offers, plus what OpenMPT adds:

    - up to 127 channels, 4000 patterns of 1-1024 rows, 3999 samples;
    - several order lists, :attr:`sequences` (see :class:`MPTMSequence`), of up to
      4000 orders each. :attr:`current_sequence` selects the one ``pattern_seq``,
      ``order_list_raw``, ``initial_speed``, ``initial_tempo`` and
      ``restart_position`` (and with them editing, timing and playback) refer to;
      :meth:`add_sequence`, :meth:`remove_sequence` and :meth:`set_sequence_name`
      manage them;
    - tempos of 32-1000 BPM, fractional ones included (``125.5``); ``#xx`` after a
      ``Txx``, ``Bxx`` or ``Cxx`` (in the next row of the channel) extends its value;
    - :attr:`tempo_mode`: ``'classic'`` (IT's), ``'alternative'`` (a tick lasts
      1/tempo seconds) or ``'modern'`` (the tempo is in beats per minute: a row lasts
      60 / (tempo x rows per beat) seconds, whatever the speed);
    - :attr:`rows_per_beat` / :attr:`rows_per_measure` (the time signature; IT's row
      highlights), which patterns can override, and tempo swing (a factor per row
      of a beat, :data:`SWING_UNITY` = 1) for the song and per pattern, both used
      in modern mode (:meth:`set_pattern_time_signature`, :meth:`set_pattern_tempo_swing`);
    - effects ``#`` (parameter extension), ``\\`` (smooth MIDI macro), ``:``
      (delay-cut), ``+`` and ``*`` (finetune), and the volume column's offset ``o0``-``o9``.

    Kept as loaded and saved back: plugin settings (the header's mix-plugin data),
    tunings, parameter-control (PC) notes (with their pattern, row and channel;
    the cell API does not show them), OpenMPT's playback-behaviour flags (which
    timing follows) and its other song properties. A file reloads unchanged, and
    saving a loaded song again writes the same bytes; it is not byte-identical
    to OpenMPT's own output.
    """

    MAX_CHANNELS = 127
    MAX_INSTRUMENTS = 255
    MAX_SAMPLES = 3999
    _MAX_PATTERNS = 4000
    _MAX_ORDERS = 4000
    _ORDER_SKIP = ORDER_SKIP_MPTM
    _ORDER_END = ORDER_END_MPTM
    _SEQUENCE_CLASS = MPTMSequence
    _MAX_SEQUENCES = _MAX_SEQUENCES
    _INITIAL_TEMPO_MIN = 32
    MAX_TEMPO = 1000
    _EFFECT_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ#\\:+*'
    _VOLUME_COLUMN = _VOLUME_COLUMN + (('o', 223, 232, 223),)
    GLOBAL_EFFECTS = ITSong.GLOBAL_EFFECTS | {'#'}
    _FORMAT_NAME = 'MPTM'
    # Mixing rate to time songs in whole samples, as OpenMPT renders them (None: exact durations).
    _MIX_RATE: int | None = None

    def __init__(self) -> None:
        """Create an empty MPTM song (sample mode, 16 channels, one 64-row pattern, classic tempo mode)."""
        super().__init__()
        self.created_with = 0x0891
        self.compatible_with = 0x0888
        self.special = 0x06
        self.tempo_mode = 'classic'
        self.rows_per_beat = _DEFAULT_ROWS_PER_BEAT
        self.rows_per_measure = _DEFAULT_ROWS_PER_MEASURE
        self.tempo_swing: list[int] = []
        self._instrument_properties: InstrumentProperties | None = None
        self._stpm: list[tuple[bytes, bytes]] = [(_BEHAVIOUR, _DEFAULT_BEHAVIOUR),
                                                 (_MIX_LEVELS, struct.pack('<i', 3))]
        self._mptm_extra: list[tuple[bytes, bytes]] = []
        self._mptm_version = _SSB_VERSION

    # ------------------------------------------------------------------
    # sequences (see _MultiSequenceMixin)

    def _new_sequence(self, name: str) -> MPTMSequence:
        current = self._seq()
        return MPTMSequence(name=name, initial_speed=current.initial_speed, initial_tempo=current.initial_tempo)

    def _clear_sequence(self, seq: MPTMSequence) -> None:
        seq.order_list_raw, seq.pattern_seq, seq.restart_position = [], [], 0

    initial_speed = sequence_attribute('initial_speed', "Ticks per row at the start of the selected sequence.")
    initial_tempo = sequence_attribute('initial_tempo', "Tempo (BPM, 32-1000, may be fractional) at the start "
                                                        "of the selected sequence.")
    restart_position = sequence_attribute('restart_position', "The order the selected sequence loops back to "
                                                              "(see :meth:`set_restart_position`).")

    def get_restart_position(self, raw: bool = False) -> int:
        """Return the order the selected sequence restarts from when it loops.

        A stored position past the end of the order list restarts at 0, which this returns;
        ``raw=True`` returns the stored position instead (as in MOD and XM).
        """
        return self.restart_position if raw else self._view_restart_position()

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the order the selected sequence restarts from (``None``: order 0).

        :param raw: Accepted for the same call as ``MODSong.set_restart_position``.
        :raises TypeError: The position is not an int (or None).
        :raises IndexError: The position is outside the order list.
        """
        if position is None:
            position = 0
        if not _is_index(position):
            raise TypeError(f"Invalid restart position type {type(position).__name__} (expected int or None).")
        if position < 0 or position >= max(len(self.pattern_seq), 1):
            raise IndexError(f"Invalid restart position {position} (expected 0-{max(len(self.pattern_seq), 1) - 1}).")
        self.restart_position = position
        self._on_mutation()

    def _view_restart_position(self) -> int:
        restart = self.restart_position
        return restart if 0 <= restart < len(self.pattern_seq) else 0

    # IT's row highlights are the time signature.
    @property
    def highlight_minor(self) -> int:
        """Rows per beat, as the IT header stores it (at most 255; see :attr:`rows_per_beat`)."""
        return min(255, self.rows_per_beat)

    @highlight_minor.setter
    def highlight_minor(self, value: int) -> None:
        self.rows_per_beat = value

    @property
    def highlight_major(self) -> int:
        """Rows per measure, as the IT header stores it (at most 255; see :attr:`rows_per_measure`)."""
        return min(255, self.rows_per_measure)

    @highlight_major.setter
    def highlight_major(self, value: int) -> None:
        self.rows_per_measure = value

    @property
    def file_extension(self) -> str:
        """File extension used when saving MPTM songs."""
        return 'mptm'

    _EFFECT_COMMANDS_TEXT = "A-Z, #, \\, :, + or *"

    @property
    def _effect_format(self) -> str:
        return 'mptm'  # IT's effect letters and OpenMPT's own (decode_effect(..., 'mptm'))

    def _tracker_text(self) -> str:
        saved_with = self._saved_with()
        if not saved_with:
            return "OpenMPT"
        return "OpenMPT " + '.'.join(f"{(saved_with >> s) & 0xFF:02X}" for s in (24, 16, 8, 0)).lstrip('0')

    def set_default_tempo(self, bpm: int | float) -> None:
        """Set the tempo (32-1000 BPM, fractions in 1/10000) the selected sequence starts with."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float, numbers.Real)):
            raise TypeError(f"A tempo must be a number (got {bpm!r}).")
        if not 32 <= bpm <= self.MAX_TEMPO:
            raise ValueError(f"Invalid tempo {bpm} (expected 32-{self.MAX_TEMPO}).")
        self.initial_tempo = _tempo_value(_tempo_raw(bpm))

    def set_tempo_mode(self, mode: str) -> None:
        """Set how the tempo is read: ``'classic'``, ``'alternative'`` or ``'modern'`` (see the class)."""
        if mode not in _TEMPO_MODES:
            raise ValueError(f"Invalid tempo mode {mode!r} (expected 'classic', 'alternative' or 'modern').")
        self.tempo_mode = mode

    def set_time_signature(self, rows_per_beat: int, rows_per_measure: int) -> None:
        """Set the song's rows per beat and per measure (1-65536)."""
        self._check_signature(rows_per_beat, rows_per_measure)
        self.rows_per_beat, self.rows_per_measure = rows_per_beat, rows_per_measure
        self.tempo_swing = _fitted_swing(self.tempo_swing, rows_per_beat)

    def set_tempo_swing(self, factors: list[int]) -> None:
        """Set the song's tempo swing: one factor per row of a beat (``SWING_UNITY`` = 1). Missing factors are 1,
        extra ones are dropped, and the factors are normalized to average 1, as OpenMPT does; changing the
        rows per beat fits them again. An empty list: no swing. Used in modern tempo mode."""
        self.tempo_swing = _fitted_swing(self._checked_swing(factors), self.rows_per_beat)

    @staticmethod
    def _check_signature(rows_per_beat: int, rows_per_measure: int) -> None:
        for value in (rows_per_beat, rows_per_measure):
            if not _is_index(value) or not 1 <= value <= 65536:
                raise ValueError(f"Invalid time signature {rows_per_beat}/{rows_per_measure} (expected 1-65536).")
        if rows_per_measure < rows_per_beat:
            raise ValueError("A measure cannot be shorter than a beat.")

    @staticmethod
    def _checked_swing(factors) -> list[int]:
        factors = list(factors)
        for f in factors:
            if not _is_index(f) or not 0 < int(f) <= 0xFFFFFFFF:
                raise ValueError(f"Invalid swing factor {f!r} (expected a positive int, {SWING_UNITY} = 1).")
        if len(factors) > 0xFFFF:
            raise ValueError("Too many swing factors.")
        return [int(f) for f in factors]     # numpy integers: scaled, and stored, as ints

    def _check_pattern_idx(self, pattern_idx: int) -> Pattern:
        if pattern_idx.__class__ is not int:
            if isinstance(pattern_idx, bool) or not hasattr(type(pattern_idx), '__index__'):
                raise TypeError(f"A pattern index must be an int (got {pattern_idx!r}).")
            try:
                pattern_idx = operator.index(pattern_idx)   # a numpy int or 0-d integer array, as its int
            except TypeError:
                raise TypeError(f"A pattern index must be an int (got {pattern_idx!r}).") from None
        if not 0 <= pattern_idx < len(self.patterns):
            raise IndexError(f"Invalid pattern {pattern_idx} ({self._patterns_text('expected')}).")
        return self.patterns[pattern_idx]

    def get_pattern_time_signature(self, pattern_idx: int) -> tuple[int, int] | None:
        """``(rows_per_beat, rows_per_measure)`` of a pattern that has its own, else None."""
        pat = self._check_pattern_idx(pattern_idx)
        signature = (getattr(pat, '_mptm_rpb', 0), getattr(pat, '_mptm_rpm', 0))
        return signature if any(signature) else None

    def set_pattern_time_signature(self, pattern_idx: int, rows_per_beat: int | None,
                                   rows_per_measure: int | None = None) -> None:
        """Give a pattern its own rows per beat and per measure (None: use the song's)."""
        pat = self._check_pattern_idx(pattern_idx)
        if rows_per_beat is None:
            pat._mptm_rpb = pat._mptm_rpm = 0
            pat._mptm_swing = []             # a pattern's swing needs its own time signature
            return
        if rows_per_measure is None:
            rows_per_measure = rows_per_beat * 4
        self._check_signature(rows_per_beat, rows_per_measure)
        pat._mptm_rpb, pat._mptm_rpm = rows_per_beat, rows_per_measure
        pat._mptm_swing = _fitted_swing(getattr(pat, '_mptm_swing', []), rows_per_beat)

    def get_pattern_tempo_swing(self, pattern_idx: int) -> list[int]:
        """A pattern's own tempo swing factors (empty: the song's swing applies)."""
        return list(getattr(self._check_pattern_idx(pattern_idx), '_mptm_swing', []))

    def set_pattern_tempo_swing(self, pattern_idx: int, factors: list[int]) -> None:
        """Give a pattern its own tempo swing (it needs its own time signature; empty: none), fitted to its rows
        per beat as :meth:`set_tempo_swing` does."""
        pat = self._check_pattern_idx(pattern_idx)
        factors = self._checked_swing(factors)
        if factors and not getattr(pat, '_mptm_rpb', 0):
            raise ValueError("Give the pattern its own time signature first (set_pattern_time_signature).")
        pat._mptm_swing = _fitted_swing(factors, pat._mptm_rpb) if factors else []

    # ------------------------------------------------------------------
    # tempo scaling: every sequence's starting tempo, and ``#xx`` extensions

    def _tempo_extension_cells(self, pat, channel: int, row: int) -> list:
        cells = []
        column = pat.data[channel]
        for r in range(row + 1, pat.n_rows):
            if not column[r].effect.startswith('#'):
                break
            cells.append(column[r])
        return cells

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        """Scale the starting tempo of every sequence (they share the patterns the commands are in)."""
        from . import scaling as _scaling
        new = []
        for i, seq in enumerate(self.sequences):
            tempo = _scaling.scaled(seq.initial_tempo, factor)
            if not 32 <= tempo <= self.MAX_TEMPO:
                errors.append(f"sequence {i}'s starting tempo {seq.initial_tempo} would become {tempo} "
                              f"(expected 32-{self.MAX_TEMPO})")
            new.append(tempo)
        if len(new) != len(self.sequences) or any(not 32 <= t <= self.MAX_TEMPO for t in new):
            return None

        def apply() -> None:
            for seq, tempo in zip(self.sequences, new):
                seq.initial_tempo = tempo
        return apply

    # ------------------------------------------------------------------
    # limits checked on the edit

    def add_sample(self, sample) -> int:
        if len(self.samples) >= self.MAX_SAMPLES:
            raise ValueError(f"MPTM songs hold at most {self.MAX_SAMPLES} samples.")
        return super().add_sample(sample)

    def add_instrument(self, instrument) -> int:
        # Counting the instruments a song in sample mode gets first (one per sample), before anything changes.
        if len(self.instruments) + self._instruments_created_on_adding() >= self.MAX_INSTRUMENTS:
            raise ValueError(f"MPTM songs hold at most {self.MAX_INSTRUMENTS} instruments.")
        return super().add_instrument(instrument)

    # ------------------------------------------------------------------
    # channels: PC events move with their channel

    def remove_channel(self, channel: int) -> None:
        super().remove_channel(channel)
        for pat in self.patterns:
            events = getattr(pat, '_mptm_pc', None)
            if events:
                pat._mptm_pc = {(row, ch - (ch > channel)): ev for (row, ch), ev in events.items() if ch != channel}

    @staticmethod
    def _resize_pattern_channels(pat, n_channels: int) -> None:
        ITSong._resize_pattern_channels(pat, n_channels)
        _keep_pc(pat, lambda row, ch: ch < n_channels)

    # ------------------------------------------------------------------
    # pattern edits: PC events are cleared, moved and copied with the cells they are in

    def clear_pattern(self, sequence_idx: int) -> None:
        super().clear_pattern(sequence_idx)
        _set_pc(self._get_sequence_pattern(sequence_idx), {})

    def resize_pattern(self, sequence_idx: int, n_rows: int) -> None:
        super().resize_pattern(sequence_idx, n_rows)
        _keep_pc(self._get_sequence_pattern(sequence_idx), lambda row, ch: row < n_rows)

    def clear_channel(self, channel: int) -> None:
        super().clear_channel(channel)
        for pat in self.patterns:
            _keep_pc(pat, lambda row, ch: ch != channel)

    def clear_note(self, sequence_idx: int, channel: int, row: int):
        super().clear_note(sequence_idx, channel, row)
        _keep_pc(self._get_sequence_pattern(sequence_idx), lambda r, ch: (r, ch) != (row, channel))

    def clear_row(self, sequence_idx: int, row: int):
        super().clear_row(sequence_idx, row)
        _keep_pc(self._get_sequence_pattern(sequence_idx), lambda r, ch: r != row)

    def copy_row(self, src_sequence_idx: int, src_row: int, dst_sequence_idx: int, dst_row: int):
        src_pat = self._get_sequence_pattern(src_sequence_idx)
        moved = {ch: ev for (row, ch), ev in _pc(src_pat).items() if row == src_row}
        super().copy_row(src_sequence_idx, src_row, dst_sequence_idx, dst_row)
        dst_pat = self._get_sequence_pattern(dst_sequence_idx)
        if dst_pat is src_pat and dst_row == src_row:
            return  # onto itself: its events stay too
        events = {key: ev for key, ev in _pc(dst_pat).items() if key[0] != dst_row}
        events.update({(dst_row, ch): ev for ch, ev in moved.items() if ch < dst_pat.n_channels})
        _set_pc(dst_pat, events)

    def shift_pattern(self, sequence_idx: int, delta_rows: int):
        super().shift_pattern(sequence_idx, delta_rows)
        pat = self._get_sequence_pattern(sequence_idx)
        _set_pc(pat, {(row + delta_rows, ch): ev for (row, ch), ev in _pc(pat).items()
                      if 0 <= row + delta_rows < pat.n_rows})

    def copy_channel_data(self, src_sequence_idx: int, src_channel: int, dst_sequence_idx: int, dst_channel: int):
        src_pat = self._get_sequence_pattern(src_sequence_idx)
        moved = {row: ev for (row, ch), ev in _pc(src_pat).items() if ch == src_channel}
        super().copy_channel_data(src_sequence_idx, src_channel, dst_sequence_idx, dst_channel)
        dst_pat = self._get_sequence_pattern(dst_sequence_idx)
        if dst_pat is src_pat and dst_channel == src_channel:
            return  # onto itself: its events stay too
        events = {key: ev for key, ev in _pc(dst_pat).items() if key[1] != dst_channel}
        events.update({(row, dst_channel): ev for row, ev in moved.items() if row < dst_pat.n_rows})
        _set_pc(dst_pat, events)

    @_renamed_keywords(src_song='src')    # called ``src_song`` before 1.3.0
    def copy_pattern_from(self, src, src_pattern_idx: int) -> int:
        new = super().copy_pattern_from(src, src_pattern_idx)
        pat = self.patterns[new]
        _keep_pc(pat, lambda row, ch: row < pat.n_rows and ch < pat.n_channels)
        return new

    def _swap_channel_settings(self, ch1: int, ch2: int) -> None:
        super()._swap_channel_settings(ch1, ch2)
        swap = {ch1: ch2, ch2: ch1}
        for pat in self.patterns:
            events = getattr(pat, '_mptm_pc', None)
            if events:
                pat._mptm_pc = {(row, swap.get(ch, ch)): ev for (row, ch), ev in events.items()}

    def _diff_fields(self) -> dict:
        fields = super()._diff_fields()
        fields['pattern_extras'] = [(getattr(p, '_mptm_rpb', 0), getattr(p, '_mptm_rpm', 0),
                                     getattr(p, '_mptm_swing', []), sorted(getattr(p, '_mptm_pc', {}).items()))
                                    for p in self.patterns]
        return fields

    # ------------------------------------------------------------------
    # cells

    @staticmethod
    def _decode_note(value: int) -> str:
        """Convert an MPTM note byte into note text (253 is a note fade, as in OpenMPT)."""
        if value == 253:
            return 'fade'
        return ITSong._decode_note(value)

    @staticmethod
    def _encode_note(period: str) -> int:
        return 253 if period == 'fade' else ITSong._encode_note(period)

    def _encode_effect(self, effect: str) -> tuple[int, int]:
        text = effect.strip().upper()
        index = self._EFFECT_LETTERS.find(text[:1]) if text else -1
        if index >= 26 and len(text) == 3:
            try:
                return index + 1, int(text[1:], 16)
            except ValueError:
                raise ValueError(f"Invalid MPTM effect parameter in {effect!r}.") from None
        return ITSong._encode_effect(effect)

    # ------------------------------------------------------------------
    # loading

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load an MPTM file.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._loading: dict = {}
        self.__dict__['sequences'] = [MPTMSequence()]
        self.__dict__['_current_sequence'] = 0
        try:
            super().load(fname, verbose, filename=filename)
            self._finish_load()
        finally:
            self.__dict__.pop('_loading', None)

    def _read_openmpt_extensions(self, data: bytes, data_blocks: list[tuple[int, int]]) -> None:
        ssb_at = None
        if len(data) >= 4:
            ptr = struct.unpack_from('<I', data, len(data) - 4)[0]
            if 0x100 <= ptr < len(data) and data[ptr:ptr + 3] == b'228':
                ssb_at = ptr
                self._blocks.append((ptr, len(data)))
        super()._read_openmpt_extensions(data, data_blocks)
        self._loading.update(data=data, ssb_at=ssb_at)

    def _finish_load(self) -> None:
        data = self._loading['data']
        name = 'MPTM file'
        if 0x88A < self.created_with <= 0x88D:
            raise NotImplementedError("MPTM files of OpenMPT 1.17.02.46-48 (an older order-list layout) are not supported.")
        ext, self._openmpt_ext = self._openmpt_ext, None
        self._instrument_properties = None
        self._stpm = []
        if ext is not None:
            self._instrument_properties = ext.properties
            if ext.stpm is not None:
                pos = ext.stpm + 4
                tail = ext.tail
                while pos + 6 <= len(tail):
                    size = struct.unpack_from('<H', tail, pos + 4)[0]
                    self._stpm.append((tail[pos:pos + 4], tail[pos + 6:pos + 6 + size]))
                    pos += 6 + size
        self._attach_cues()
        props = {code: value for code, value in self._stpm}    # the last of a code wins, as in OpenMPT

        def number(code: bytes) -> int | None:
            value = props.get(code)
            return int.from_bytes(value, 'little') if value else None

        # Tempo (header, then the int and fraction entries), speed and restart: the legacy defaults of every sequence.
        tempo_raw = max(31, data[0x33]) * _TEMPO_FRACTION
        tempo, tempo_fract = number(_TEMPO), number(_TEMPO_FRACT)
        if tempo is not None:
            tempo_raw = tempo * _TEMPO_FRACTION + tempo_raw % _TEMPO_FRACTION
        if tempo_fract is not None:
            tempo_raw = tempo_raw - tempo_raw % _TEMPO_FRACTION + tempo_fract
        if self._stpm:
            tempo_raw = min(max(tempo_raw, 32 * _TEMPO_FRACTION), self.MAX_TEMPO * _TEMPO_FRACTION)
        legacy: dict[str, Any] = dict(initial_tempo=_tempo_value(tempo_raw), initial_speed=data[0x32] or 6,
                      restart_position=number(_RESTART) or 0)
        mode = number(_TEMPO_MODE) or 0
        self.tempo_mode = _TEMPO_MODES[mode] if mode < len(_TEMPO_MODES) else 'classic'
        if self.special & 0x04:
            self.rows_per_beat, self.rows_per_measure = data[30], data[31]
        else:
            self.rows_per_beat, self.rows_per_measure = _DEFAULT_ROWS_PER_BEAT, _DEFAULT_ROWS_PER_MEASURE
        if (rows_per_beat := number(_RPB)) is not None:
            self.rows_per_beat = rows_per_beat
        if (rows_per_measure := number(_RPM)) is not None:
            self.rows_per_measure = rows_per_measure
        swing = _decode_swing(props[_SWING]) if _SWING in props and len(props[_SWING]) > 2 else []
        self.tempo_swing = _fitted_swing(swing, self.rows_per_beat)      # as OpenMPT fits it on load
        author = props.get(_AUTHOR)
        if author is not None:
            self.artist = author.split(b'\x00', 1)[0].decode('utf-8', errors='replace').rstrip(' ')

        # Channels: OpenMPT's count, and the settings of channels 65 and up.
        n_channels = self._n_channels
        stored_channels = number(_CHANNELS)
        if stored_channels is not None:
            n_channels = min(max(n_channels, stored_channels), self.MAX_CHANNELS)
        settings = props.get(_CHANNEL_SETTINGS, b'')
        if settings and len(settings) % 2 == 0 and len(settings) <= 2 * (self.MAX_CHANNELS - 64):
            n_channels = min(max(n_channels, 64 + len(settings) // 2), self.MAX_CHANNELS)
        else:
            settings = b''
        self.channel_panning = self.channel_panning[:64] + [32] * (self.MAX_CHANNELS - 64)
        self.channel_volume = self.channel_volume[:64] + [64] * (self.MAX_CHANNELS - 64)
        for i in range(len(settings) // 2):
            pan, vol = settings[2 * i], settings[2 * i + 1]
            if pan != 0xFF and 64 + i < n_channels:
                self.channel_panning[64 + i], self.channel_volume[64 + i] = pan, vol
        if n_channels != self._n_channels:
            self._n_channels = n_channels
            for pat in self.patterns:
                if pat._stored_cells() is not None:
                    pat.n_channels = n_channels
                else:
                    self._resize_pattern_channels(pat, n_channels)

        # The order lists: the header's, then the serialized block's.
        header_orders = [ORDER_END_MPTM if o == 0xFF else ORDER_SKIP_MPTM if o == 0xFE else o
                         for o in self.order_list_raw]
        sequences = [MPTMSequence(order_list_raw=header_orders, **legacy)]
        current = 0
        self._mptm_extra = []
        self._mptm_version = _SSB_VERSION
        ssb_at = self._loading['ssb_at']
        if ssb_at is not None and self.created_with > 0x889:
            try:
                top, _ = _ssb.read(data, ssb_at)
            except _ssb.SsbError as exc:
                self.load_warnings.append(f"OpenMPT's song data at the end of the {name} cannot be read ({exc}); "
                                          "it is not kept.")
                top = _ssb.Block(b'mptm')
            self._mptm_version = top.version or _SSB_VERSION
            for key, value in top.entries:
                if key == b'2' and len(value) >= 2:
                    count = min(struct.unpack_from('<H', value)[0], self._MAX_ORDERS, (len(value) - 2) // 2)
                    sequences[0].order_list_raw = list(struct.unpack_from(f'<{count}H', value, 2))
                elif key == b'mptPc':
                    self._read_pattern_extras(value)
                elif key == b'mptSeqC':
                    current = self._read_sequences(value, sequences, legacy)
                elif key not in (b'2',):
                    self._mptm_extra.append((key, value))
            tunings = next((value for key, value in self._mptm_extra if key == b'1'), None)
            if tunings is not None:
                block = self._instrument_properties.block if self._instrument_properties is not None else b''
                self._instrument_properties = InstrumentProperties(block, len(self.instruments), tunings)
                self._instrument_properties.attach(self.instruments, self._openmpt_settings)
        for seq in sequences:
            raw = seq.order_list_raw
            while raw and raw[-1] == ORDER_END_MPTM:
                raw.pop()                          # OpenMPT trims trailing "---" entries
            end = raw.index(ORDER_END_MPTM) if ORDER_END_MPTM in raw else len(raw)
            seq.pattern_seq = [o for o in raw[:end] if o != ORDER_SKIP_MPTM]
        self.__dict__['sequences'] = sequences
        self._current_sequence = current if current < len(sequences) else 0

    def _read_sequences(self, raw: bytes, sequences: list[MPTMSequence], legacy: dict) -> int:
        try:
            block, _ = _ssb.read(raw)
        except _ssb.SsbError as exc:
            self.load_warnings.append(f"The order lists cannot be read ({exc}); the header's is used.")
            return 0
        count = min(_ssb.uint(block.get(b'n')), _MAX_SEQUENCES)
        if count == 0:
            return 0
        current = _ssb.uint(block.get(b'c'))
        while len(sequences) < count:
            sequences.append(MPTMSequence())
        for i in range(count):
            seq = sequences[i]
            seq.restart_position = legacy['restart_position']
            seq.initial_tempo = legacy['initial_tempo']
            seq.initial_speed = legacy['initial_speed']
            entry = block.get(bytes([i]))
            if entry is None:
                continue
            try:
                item, _ = _ssb.read(entry)
            except _ssb.SsbError:
                continue
            encoding = 'utf-8' if _ssb.uint(item.get(b'u')) else 'cp1252'
            try:
                seq.name = _ssb.text(item.get(b'n')).split(b'\x00', 1)[0].decode(encoding, errors='replace')
            except _ssb.SsbError:
                self.load_warnings.append(f"Sequence {i}'s name cannot be read; it is left empty.")
            length = min(_ssb.uint(item.get(b'l')), self._MAX_ORDERS)
            orders = item.get(b'a')
            if orders is not None:
                length = min(length, len(orders) // 2)
                seq.order_list_raw = list(struct.unpack_from(f'<{length}H', orders))
            elif b'l' in item:
                seq.order_list_raw = []
            restart = item.get(b'r')
            if restart is not None and _ssb.uint(restart) < length:
                seq.restart_position = _ssb.uint(restart)
            elif not seq.order_list_raw:
                seq.restart_position = 0         # an empty sequence has nothing to restart into
            tempo, speed = _ssb.uint(item.get(b't')), _ssb.uint(item.get(b's'))
            if tempo > 0:
                seq.initial_tempo = _tempo_value(tempo)
                if not 32 <= seq.initial_tempo <= self.MAX_TEMPO:
                    self.load_warnings.append(f"Sequence {i}'s tempo {seq.initial_tempo} is out of range; "
                                              f"it is set to {min(max(seq.initial_tempo, 32), self.MAX_TEMPO)}.")
                    seq.initial_tempo = min(max(seq.initial_tempo, 32), self.MAX_TEMPO)
            if speed > 0:
                if speed > 255:
                    self.load_warnings.append(f"Sequence {i}'s speed {speed} is out of range; it is set to 255.")
                seq.initial_speed = min(speed, 255)
        return current

    def _read_pattern_extras(self, raw: bytes) -> None:
        """Per-pattern time signatures, swing and PC events (OpenMPT's ``mptPc`` block)."""
        try:
            block, _ = _ssb.read(raw)
        except _ssb.SsbError as exc:
            self.load_warnings.append(f"The per-pattern data cannot be read ({exc}); it is not kept.")
            return
        for idx, pat in enumerate(self.patterns[:min(_ssb.uint(block.get(b'num'), 0xFFFF), self._MAX_PATTERNS)]):
            entry = block.get(struct.pack('<H', idx))
            if entry is None:
                continue
            try:
                item, _ = _ssb.read(entry)
            except _ssb.SsbError:
                continue
            rpb, rpm = _ssb.uint(item.get(b'RPB.')), _ssb.uint(item.get(b'RPM.'))
            if rpb or rpm:
                pat._mptm_rpb, pat._mptm_rpm = rpb, rpm
            swing = _fitted_swing(_decode_swing(item.get(b'SWNG') or b''), rpb)
            if swing:
                pat._mptm_swing = swing
            events = self._decode_pc_events(item.get(b'data') or b'', pat.n_rows, self._n_channels)
            if events:
                pat._mptm_pc = events
                cells = pat._stored_cells()
                for row, channel in events:        # a PC note replaces what the IT data held there
                    if cells is not None:
                        cells.get(channel, {}).pop(row, None)
                    else:
                        pat.data[channel][row] = type(pat.data[channel][row])()

    @staticmethod
    def _decode_pc_events(raw: bytes, n_rows: int, n_channels: int) -> dict[tuple[int, int], tuple]:
        """``{(row, channel): (note, plugin, volcmd, vol, command, param)}`` of the PC notes in ``raw``."""
        events: dict[tuple[int, int], tuple] = {}
        last: dict[int, list[int]] = {}
        pos = row = 0
        while row < n_rows and pos < len(raw):
            byte = raw[pos]
            pos += 1
            if byte == 0:
                row += 1
                continue
            channel = (byte & 0x7F) - 1 if byte & 0x7F else 0
            mask = 0
            if byte & 0x80:
                if pos >= len(raw):
                    break
                mask = raw[pos]
                pos += 1
            values = last.setdefault(channel, [0] * 6)
            for bit in range(6):
                if mask & (1 << bit):
                    if pos >= len(raw):
                        return events
                    values[bit] = raw[pos]
                    pos += 1
            if mask & 0x40:
                if pos >= len(raw):
                    break
                pos += 1 + raw[pos]
            if values[0] in _PC_NOTES and channel < n_channels:
                events[(row, channel)] = tuple(values)
        return events

    # ------------------------------------------------------------------
    # saving

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False,
             compress_samples: bool | Literal['it214', 'it215', 'preserve'] = False) -> None:
        """Save the song as an MPTM file (see the class for what is kept).

        ``validate_samples`` and ``compress_samples`` work as in :meth:`ITSong.save`: ``validate_samples=True``
        refuses a sample whose loop does not fit (see :meth:`validate_samples`); ``compress_samples`` chooses
        how sample data is stored, ``False`` (the default) uncompressed, ``True`` / ``'it215'`` or ``'it214'``
        compressed as IT 2.15 or IT 2.14, ``'preserve'`` as loaded.

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        super().save(fname, verbose, validate_samples=validate_samples, compress_samples=compress_samples)

    def _sequence_orders(self, seq: MPTMSequence) -> list[int]:
        """The stored orders of ``seq`` for its ``pattern_seq``, without trailing ``---``."""
        k = next((k for k, s in enumerate(self.sequences) if s is seq), None)
        self._check_saved_orders(self._MAX_PATTERNS - 1, orders=seq.pattern_seq,
                                 where='' if k is None else f"Sequence {k}: ")
        raw = _rebuild_order_list(seq.order_list_raw, seq.pattern_seq, ORDER_SKIP_MPTM, ORDER_END_MPTM)
        if len(raw) > self._MAX_ORDERS:
            raise ValueError(f"Sequence {seq.name!r} has {len(raw)} orders (MPTM: at most {self._MAX_ORDERS}).")
        while raw and raw[-1] == ORDER_END_MPTM:
            raw.pop()
        return raw

    def _build_order_list_for_save(self) -> list[int]:
        """The header's 8-bit order list: the selected sequence, as OpenMPT writes it."""
        raw = self._sequence_orders(self._seq())
        if len(self.patterns) > 0xFD:
            raw = raw[:256]
        return [0xFF if o == ORDER_END_MPTM else 0xFE if o == ORDER_SKIP_MPTM or o > 0xFF else o for o in raw]

    def _header_speed_tempo(self) -> tuple[int, int]:
        seq = self._seq()
        return min(255, seq.initial_speed), min(255, _tempo_raw(seq.initial_tempo) // _TEMPO_FRACTION)

    def _check_saveable(self) -> None:
        """Raise ValueError for what an MPTM file cannot store."""
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"MPTM songs hold at most {self.MAX_INSTRUMENTS} instruments.")
        if len(self.samples) > self.MAX_SAMPLES:
            raise ValueError(f"MPTM songs hold at most {self.MAX_SAMPLES} samples.")
        if self.tempo_mode not in _TEMPO_MODES:
            raise ValueError(f"Invalid tempo mode {self.tempo_mode!r} (expected 'classic', 'alternative' or 'modern').")
        for seq in self.sequences:
            if not 1 <= seq.initial_speed <= 255:
                raise ValueError(f"Invalid speed {seq.initial_speed} in sequence {seq.name!r} (expected 1-255).")
            if not 32 <= seq.initial_tempo <= self.MAX_TEMPO:
                raise ValueError(f"Invalid tempo {seq.initial_tempo} in sequence {seq.name!r} "
                                 f"(expected 32-{self.MAX_TEMPO}).")

    def _stpm_bytes(self) -> bytes:
        """The ``STPM`` block: the loaded entries in their order, with the modelled ones brought up to date."""
        seq = self._seq()
        tempo = _tempo_raw(seq.initial_tempo)
        n_channels = self.n_channels
        rpb_needed = self.rows_per_beat > 255 or self.rows_per_measure > 255 or not self.special & 0x04
        modelled: dict[bytes, bytes | None] = {
            _TEMPO: struct.pack('<I', tempo // _TEMPO_FRACTION) if tempo // _TEMPO_FRACTION > 255 else None,
            _TEMPO_FRACT: struct.pack('<I', tempo % _TEMPO_FRACTION) if tempo % _TEMPO_FRACTION else None,
            _RPB: struct.pack('<I', self.rows_per_beat) if rpb_needed else None,
            _RPM: struct.pack('<I', self.rows_per_measure) if rpb_needed else None,
            _CHANNELS: struct.pack('<H', n_channels),
            _CHANNEL_SETTINGS: (bytes(b for ch in range(64, n_channels)
                                      for b in (self.channel_panning[ch], self.channel_volume[ch]))
                                if n_channels > 64 else None),
            _TEMPO_MODE: bytes([_TEMPO_MODES.index(self.tempo_mode)]) if self.tempo_mode != 'classic' else None,
            _RESTART: struct.pack('<H', seq.restart_position) if seq.restart_position else None,
            _SWING: (_encode_swing(_fitted_swing(self.tempo_swing, self.rows_per_beat))
                     if _fitted_swing(self.tempo_swing, self.rows_per_beat) else None),
            _AUTHOR: self.artist.encode('utf-8') if self.artist else None,
        }
        loaded = {code for code, _ in self._stpm}
        out = bytearray(b'STPM')

        def entry(code: bytes, value: bytes) -> None:
            if len(value) > 0xFFFF:
                raise ValueError(f"OpenMPT song property {code[::-1]!r} is too large.")
            out.extend(code + struct.pack('<H', len(value)) + value)

        cues = self._cue_entries()
        written = set()
        for code, value in self._stpm:
            if code in modelled:
                if code in written:
                    continue
                written.add(code)
                new = modelled[code]
                if new is None and code in (_RPB, _RPM):   # kept as loaded (values up to date)
                    new = struct.pack('<I', self.rows_per_beat if code == _RPB else self.rows_per_measure)
                if new is None and code in (_TEMPO, _RESTART, _TEMPO_MODE):
                    new = {_TEMPO: struct.pack('<I', tempo // _TEMPO_FRACTION), _RESTART: struct.pack('<H', 0),
                             _TEMPO_MODE: b'\x00'}[code]
                if new is not None:
                    entry(code, new)
            elif code == _CUES:                  # (the samples' own, where the first one was)
                for value in cues:
                    entry(code, value)
                cues = []
            else:
                entry(code, value)
        for value in cues:                       # (samples copied from another song)
            entry(_CUES, value)
        for code, new in modelled.items():
            if code not in loaded and new is not None:
                entry(code, new)
        return bytes(out)

    def _build_file(self, compress: str | None = None) -> bytes:
        self._check_saveable()
        # A file whose MPTM block starts before offset 0x100 is read as IT (by OpenMPT too): a small song is
        # padded with zero bytes after the header, where readers take nonzero bytes as mix-plugin data.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            data = super()._build_file(compress)
        ssb_at = struct.unpack_from('<I', data, len(data) - 4)[0]
        if ssb_at >= 0x100:
            for warning in caught:
                warnings.warn(warning.message, stacklevel=_user_stacklevel())
            return data
        self._save_padding = 0x100 - ssb_at
        try:
            return super()._build_file(compress)
        finally:
            del self._save_padding

    def _has_extension_tail(self) -> bool:
        return True                      # the song properties and the "228" block

    def _attach_cues(self) -> None:
        """Give the samples their cue points (``CUES`` entries: a sample number, then its cues), which follow them."""
        for code, value in self._stpm:
            if code == _CUES and len(value) >= 2:
                number = struct.unpack_from('<H', value)[0]
                if 1 <= number <= len(self.samples):     # (one for no sample is dropped)
                    self.samples[number - 1]._mptm_cues = bytes(value[2:])

    def _cue_entries(self) -> list[bytes]:
        """The ``CUES`` entries of the samples as they are now, in their order."""
        return [struct.pack('<H', number) + cues for number, sample in enumerate(self.samples, start=1)
                if (cues := getattr(sample, '_mptm_cues', None)) is not None]

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        # Pickled before 1.3.3: the cue points, for the sample count loaded.
        n_loaded = state.pop('_n_samples_loaded', None)
        if n_loaded is not None and any(code == _CUES for code, _ in state.get('_stpm', ())):
            if n_loaded == len(state.get('samples', ())):
                self.__dict__.update(state)
                self._attach_cues()
            else:
                warnings.warn("OpenMPT's sample cue points were stored for another sample list: they are not saved.",
                              stacklevel=2)
        # Pickled before 1.3.3: the XTPM block and the tuning map, for the instrument count loaded.
        cls_settings = type(self)._openmpt_settings
        if '_xtpm' in state:
            instruments = state.get('instruments', [])
            block, n_loaded = state.pop('_xtpm') or (b'', len(instruments))
            tunings = next((value for key, value in state.get('_mptm_extra', ()) if key == b'1'), None)
            properties = None
            if block or tunings is not None:
                if n_loaded == len(instruments):
                    properties = InstrumentProperties(block, n_loaded, tunings)
                    properties.attach(instruments, cls_settings)
                else:
                    warnings.warn(OTHER_LIST, stacklevel=2)
            state['_instrument_properties'] = properties
        self.__dict__.update(state)

    def _extension_tail(self, position: int) -> bytes:
        out, warning = instrument_block(self.instruments, self._instrument_properties, self._openmpt_settings,
                                        can_add=True)
        if warning:
            warnings.warn(warning, stacklevel=_user_stacklevel())
        out += self._stpm_bytes()
        ssb_at = position + len(out)
        out += _ssb.write(self._mptm_block())
        out += struct.pack('<I', ssb_at)
        return out

    def _mptm_block(self) -> _ssb.Block:
        version = self._mptm_version
        top = _ssb.Block(b'mptm', version=version)
        tunings, warning = tuning_map(self.instruments, self._instrument_properties)
        if warning:
            warnings.warn(warning, stacklevel=_user_stacklevel())
        for key, value in self._mptm_extra:
            if key != b'1':
                top.entries.append((key, value))
            elif tunings is not None:
                top.entries.append((key, tunings))
        current = self._sequence_orders(self._seq())
        if len(self.patterns) > 0xFD:
            top.entries.append((b'2', struct.pack(f'<H{len(current)}H', len(current), *current)))
        if any(getattr(p, '_mptm_rpb', 0) or getattr(p, '_mptm_rpm', 0) or getattr(p, '_mptm_swing', None)
               or getattr(p, '_mptm_pc', None) for p in self.patterns):
            top.entries.append((b'mptPc', _ssb.write(self._patterns_block(version))))
        sequences = _ssb.Block(b'mptSeqC', version=version)
        sequences.entries += [(b'n', bytes([len(self.sequences)])), (b'c', bytes([self.current_sequence]))]
        for i, seq in enumerate(self.sequences):
            orders = self._sequence_orders(seq)
            item = _ssb.Block(b'mptSeq', version=version)
            item.entries += [(b'u', b'\x01'), (b'n', _ssb.write_text(seq.name.encode('utf-8'))),
                             (b'l', struct.pack('<H', len(orders))),
                             (b'a', struct.pack(f'<{len(orders)}H', *orders))]
            # A sequence without one gets the song-wide restart position, the selected sequence's.
            if seq.restart_position > 0 or self._seq().restart_position > 0:
                item.entries.append((b'r', struct.pack('<H', seq.restart_position)))
            item.entries += [(b't', struct.pack('<I', _tempo_raw(seq.initial_tempo))),
                             (b's', struct.pack('<I', seq.initial_speed))]
            sequences.entries.append((bytes([i]), _ssb.write(item)))
        top.entries.append((b'mptSeqC', _ssb.write(sequences)))
        return top

    def _patterns_block(self, version: int) -> _ssb.Block:
        block = _ssb.Block(b'mptPc', version=version)
        dropped = 0
        for idx, pat in enumerate(self.patterns):
            item = _ssb.Block(b'mptP', version=version)
            events = getattr(pat, '_mptm_pc', {})
            stored = pat._stored_cells() if events else None   # (read while the grid is not built)
            kept = {}
            for (row, channel), event in events.items():
                if stored is not None:
                    cell = stored.get(channel, {}).get(row)
                    empty = cell is None or cell.is_empty()
                else:
                    empty = row < pat.n_rows and channel < pat.n_channels and pat.data[channel][row].is_empty()
                if row < pat.n_rows and channel < pat.n_channels and empty:
                    kept[(row, channel)] = event
                else:
                    dropped += 1
            item.entries.append((b'data', self._encode_pc_events(kept, pat.n_rows)))
            rpb, rpm = getattr(pat, '_mptm_rpb', 0), getattr(pat, '_mptm_rpm', 0)
            if rpb or rpm:
                item.entries += [(b'RPB.', struct.pack('<I', rpb)), (b'RPM.', struct.pack('<I', rpm))]
            swing = _fitted_swing(getattr(pat, '_mptm_swing', []), getattr(pat, '_mptm_rpb', 0))
            if swing:
                item.entries.append((b'SWNG', _encode_swing(swing)))
            block.entries.append((struct.pack('<H', idx), _ssb.write(item)))
        block.entries.append((b'num', struct.pack('<H', len(self.patterns))))
        if dropped:
            warnings.warn(f"{dropped} parameter-control (PC) notes are outside their pattern or share a cell with "
                          "a note or effect: they are not saved.", stacklevel=_user_stacklevel())
        return block

    @staticmethod
    def _encode_pc_events(events: dict[tuple[int, int], tuple], n_rows: int) -> bytes:
        out = bytearray()
        last: dict[int, tuple] = {}
        by_row: dict[int, list[int]] = {}
        for row, channel in events:
            by_row.setdefault(row, []).append(channel)
        for row in range(n_rows):
            for channel in sorted(by_row.get(row, ())):
                event = events[(row, channel)]
                previous = last.get(channel, (0,) * 6)
                mask = sum(1 << bit for bit in range(6) if event[bit] != previous[bit])
                out.append((channel + 1) | (0x80 if mask else 0))
                if mask:
                    out.append(mask)
                    out += bytes(event[bit] for bit in range(6) if mask & (1 << bit))
                    last[channel] = event
            out.append(0)
        return bytes(out)

    # ------------------------------------------------------------------
    # timing

    def _saved_with(self) -> int:
        for code, value in reversed(self._stpm):
            if code == _SAVED_WITH:
                return int.from_bytes(value, 'little')
        return 0

    def _behaviours(self) -> set[int]:
        stored = None
        for code, value in self._stpm:
            if code == _BEHAVIOUR:
                stored = value
        return _timing_behaviours(stored, self._saved_with())

    def _ignores_unmapped_cells(self) -> bool:
        return _IGNORE_UNMAPPED_CELL in self._behaviours()

    _TIMING_RULES = dataclasses.replace(RULES['it'], loop_skips_delayed_row=True, max_tempo=MAX_TEMPO)

    def _timing_setup(self, sequence: MPTMSequence | None = None) -> TimingSetup:
        """Describe the song for the playback simulation: IT's rules, with OpenMPT's MPTM extensions.

        ``sequence`` (None: the selected one) is played. Pattern loops and jumps follow the
        playback-behaviour flags the file stores (as OpenMPT upgrades them for
        the version that saved it); a tempo goes up to 1000 BPM (255 with the
        "clamp tempo" flag). ``#xx`` in the next row of a channel extends a
        ``Txx``, ``Bxx`` or ``Cxx`` to ``xxxx``. Tick and row lengths follow
        :attr:`tempo_mode`.
        """
        setup = super()._timing_setup()
        seq = self._seq() if sequence is None else sequence
        orders = [ORDER_SKIP if o == ORDER_SKIP_MPTM else ORDER_END if o == ORDER_END_MPTM else o
                  for o in self._sequence_orders(seq)]
        bits = self._behaviours()
        base_commands = setup.commands
        xparam = self._is_xparam

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = base_commands(pat, row)
            if out and row + 1 < pat.n_rows:
                stored = pat._stored_cells()     # (read while the grid is not built: the other cells are empty)
                for i, (channel, letter, param) in enumerate(out):
                    if letter in 'BCT':
                        cell = stored.get(channel, {}).get(row + 1) if stored is not None else pat.data[channel][row + 1]
                        follower = xparam(cell.effect) if cell is not None else None
                        if follower is not None:
                            out[i] = (channel, letter, (param << 8) | follower)
            return out

        rate = self._MIX_RATE
        tick_duration = setup.tick_duration
        row_seconds = None
        if self.tempo_mode == 'classic' and rate:
            def tick_duration(tempo):
                return (rate * 5 * _TEMPO_FRACTION // max(1, _tempo_raw(tempo) * 2)) / rate
        elif self.tempo_mode == 'alternative':
            def tick_duration(tempo):
                if rate:
                    return (rate * _TEMPO_FRACTION // max(1, _tempo_raw(tempo))) / rate
                return 1 / tempo
        elif self.tempo_mode == 'modern':
            row_seconds = self._modern_row_timer(rate)
        return dataclasses.replace(
            setup, orders=orders, commands=commands, speed=seq.initial_speed, tempo=seq.initial_tempo,
            restart=seq.restart_position, tick_duration=tick_duration, row_seconds=row_seconds,
            rules=dataclasses.replace(
                setup.rules, max_tempo=255 if _TEMPO_CLAMP in bits else setup.rules.max_tempo,
                loop_target_reset=_LOOP_TARGET_RESET in bits, exclusive_loops=_FT2_PATTERN_LOOP not in bits,
                jump_during_loop=_LOOP_WITH_JUMPS in bits or _LOOP_WITH_JUMPS_OLD in bits,
                loop_cancels_jump=_LOOP_WITH_JUMPS in bits, reset_loops_on_jump=_LOOP_BREAK not in bits))

    def _is_xparam(self, effect: str) -> int | None:
        """The parameter of a ``#xx`` (parameter extension) effect, or None for any other effect."""
        if len(effect) != 3:
            return None
        command = _unnamed_effect_command(effect[0])
        if effect[0] != '#' and (command is None or command | 0x40 != ord('[')):
            return None
        try:
            return int(effect[1:], 16)
        except ValueError:
            return None

    def _jump_extension(self, pat: Pattern, channel: int, row: int) -> Note | None:
        if row + 1 >= pat.n_rows:
            return None
        stored = pat._stored_cells()
        cell = stored.get(channel, {}).get(row + 1) if stored is not None else pat.data[channel][row + 1]
        return cell if cell is not None and self._is_xparam(cell.effect) is not None else None

    def _modern_row_timer(self, rate: int | None):
        """``row_seconds`` for modern tempo mode: a tick lasts 60 / (tempo x speed x rows per beat) seconds,
        times the row's swing factor."""
        song_rpb = self.rows_per_beat or 1
        song_swing = _fitted_swing(self.tempo_swing, song_rpb)
        carry = [0.0]

        def samples(tempo, speed, rpb, factor) -> int:
            accurate = rate * (60.0 / (_tempo_raw(tempo) / _TEMPO_FRACTION * (speed * rpb)))
            if factor is not None:
                accurate = accurate * factor / float(SWING_UNITY)
            count = int(accurate)
            carry[0] += accurate - count
            if carry[0] >= 1:
                count += 1
                carry[0] -= 1
            elif carry[0] <= -1:
                count -= 1
                carry[0] += 1
            return max(count, 1)

        def row_seconds(pat: Pattern, row: int, speed: int, tick_tempos: list, offsets: list | None = None) -> float:
            rpb = getattr(pat, '_mptm_rpb', 0)
            if rpb or getattr(pat, '_mptm_rpm', 0):
                swing = _fitted_swing(getattr(pat, '_mptm_swing', None), rpb) or song_swing
            else:
                rpb, swing = song_rpb, song_swing
            rpb = max(rpb, 1)
            factor = swing[row % len(swing)] if swing else None
            if not tick_tempos:
                return 0.0
            if rate:
                if tick_tempos.count(tick_tempos[0]) == len(tick_tempos):
                    count = samples(tick_tempos[0], speed, rpb, factor)
                    if offsets is not None:
                        offsets += [count * tick / rate for tick in range(len(tick_tempos))]
                    return count * len(tick_tempos) / rate
                counts = [samples(t, speed, rpb, factor) for t in tick_tempos]
                if offsets is not None:
                    offsets += [count / rate for count in accumulate(counts[:-1], initial=0)]
                return sum(counts) / rate
            scale = 1.0 if factor is None else factor / SWING_UNITY
            seconds = [60.0 / (t * speed * rpb) for t in tick_tempos]
            if offsets is not None:
                offsets += [second * scale for second in accumulate(seconds[:-1], initial=0.0)]
            return sum(seconds) * scale

        return row_seconds
