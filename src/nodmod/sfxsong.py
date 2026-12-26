"""SoundFX modules (``.sfx``, ``.sfx2``): load, edit, save, and time them.

SoundFX (Amiga, 1988) writes 4-channel modules of 64-row patterns with 15
8-bit samples (SoundFX 1.x, signature ``SONG``) or 31 (SoundFX 2.0 and
MultiMedia Sound, signature ``SO31``). ``SFXSong`` shares MOD's cells, samples
and editing API (not ``MODSong`` itself). What differs:

- Every row plays 6 ticks; the tempo comes from a timer value in the header
  (``tempo = 14565 * 122 / timer``, 122 BPM for the usual 14565) and no effect
  changes the speed or tempo.
- Effects are SoundFX's own: ``1xy`` arpeggio, ``2x0`` / ``20y`` portamento
  down / up, ``3xx`` / ``4xx`` Amiga filter on / off, ``5xx`` / ``6xx`` raise /
  lower the volume by ``xx`` from the sample's, ``7xy`` / ``8xy`` slide ``x``
  semitones down / up at speed ``y``, and ``9xy`` (an automatic slide, stored
  but not played).
- Two special cells fill the note, sample and effect: ``'stp'`` stops the note
  and ``'brk'`` ends the pattern (the next order starts at row 0). They are
  notes in nodmod: ``set_note(..., 0, 'stp')``.
- Samples are at most 128 KB; a sample's loop starts at any byte and lasts a
  whole number of words. The file stores no song title.
"""

from __future__ import annotations

import numbers
import array
import copy
import struct
from typing import Any, TypeVar

from .modsong import MODSong, _ProTrackerSong, _encode_name   # MODSong: its cell codec
from ._effect_helpers import _effect_helper
from .playback import RULES, TimingSetup, cell_columns, pattern_notes, row_cells
from . import scaling as _scaling
from .song import _Padding, _check_field, _check_loop_end, _cut_sample_text, _index, _saved_volume, _frames_to_load
from .types import FileSource, FileTarget, Note, Pattern, Sample

__all__ = ['SFXSong']

_MAGICS = {15: b'SONG', 31: b'SO31'}
_HEADER_AT = {15: 0x3C, 31: 0x7C}          # after the 32-bit sample lengths
_HEADER_SIZE = 20                          # magic, timer, 14 unknown bytes
_SAMPLE_HEADER_SIZE = 30
_ORDER_HEADER_SIZE = 130
_MAX_LENGTH = 131072                       # longer samples are invalid
_ROWS = 64
_PATTERN_SIZE = _ROWS * 4 * 4
_SPEED = 6
_TEMPO_FACTOR = 14565 * 122                # tempo = _TEMPO_FACTOR / timer
_MIN_TIMER = 178
_DEFAULT_TIMER = 14565                     # 122 BPM
_SPECIAL_BYTES = {'stp': 0xFE, 'brk': 0xFC}
_PIC = 0xFD                                # "no note": an empty cell
# The "Operation Stealth" conversions (BOND23 / BOND32) wrote STP cells as BRK; they read back as STP.
_BOND_FIRST_SAMPLES = ('BASSE2.AMI', 'PRA1.AMI')


def _variant(data: bytes) -> int | None:
    """15 or 31 (the sample count the header signature gives), or None; 15 is tried first."""
    for n_samples in (15, 31):
        at = _HEADER_AT[n_samples]
        if data[at:at + 4] == _MAGICS[n_samples] and len(data) >= at + 6 and \
                struct.unpack_from('>H', data, at + 4)[0] >= _MIN_TIMER:
            return n_samples
    return None


def sfx_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not a valid SoundFX module (None if it is)."""
    if len(data) < _HEADER_AT[15] + _HEADER_SIZE:
        return "the file is shorter than the SoundFX header"
    n_samples = _variant(data)
    if n_samples is None:
        for count, magic in _MAGICS.items():
            at = _HEADER_AT[count]
            if data[at:at + 4] == magic and len(data) < at + _HEADER_SIZE:
                return "the file is shorter than the SoundFX header"
        if data[0x3C:0x40] == b'SONG' or data[0x7C:0x80] == b'SO31':
            return f"the timer value is below {_MIN_TIMER}"
        return "it has no 'SONG' (15 samples) or 'SO31' (31 samples) signature"
    lengths = struct.unpack_from(f'>{n_samples}I', data, 0)
    for idx, length in enumerate(lengths, start=1):
        if length > _MAX_LENGTH:
            return f"sample {idx} is {length} bytes long (at most {_MAX_LENGTH})"
    orders_at = _HEADER_AT[n_samples] + _HEADER_SIZE + _SAMPLE_HEADER_SIZE * n_samples
    if len(data) < orders_at + _ORDER_HEADER_SIZE:
        return "the file ends before the order list"
    if data[orders_at] > 128:
        return f"{data[orders_at]} orders (at most 128)"
    names_at = orders_at - _SAMPLE_HEADER_SIZE * n_samples     # (each name: the first 22 bytes of its header)
    control = sum(1 for idx in range(n_samples)
                  for byte in data[names_at + _SAMPLE_HEADER_SIZE * idx:names_at + _SAMPLE_HEADER_SIZE * idx + 22]
                  if 0 < byte < 32)
    if control >= 128:
        return "its sample names are not text"
    return None


def _decode_name(raw: bytes) -> str:
    """A stored sample name: control characters and NULs as spaces, trailing spaces cut."""
    return bytes(32 if byte < 32 else byte for byte in raw).decode('latin-1').rstrip(' ')


def _decode_cell(raw: bytes, bond: bool) -> tuple[str, int, str]:
    """``(note, sample, effect)`` of a stored 4-byte cell."""
    if raw[0] == 0xFF and raw[1] in (0xFC, 0xFD, 0xFE):
        if raw[1] == _PIC:
            return '', 0, ''
        return ('brk' if raw[1] == 0xFC and not bond else 'stp'), 0, ''
    note = MODSong._decode_cell(raw)
    return note.period, note.instrument_idx, note.effect


def _played_length(header: tuple[int, int, int, int, int, int]) -> int:
    """The bytes a stored sample plays: all of them when looped, else the one-shot length (none without data)."""
    length, oneshot, _, _, _, loop_words = header
    if not length:
        return 0          # no data, whatever the one-shot length says
    return length if loop_words > 1 else 2 * oneshot


def _cell_key(note: Note) -> tuple[str, int, str]:
    return note.period, note.instrument_idx, note.effect


class _SFXVolumes(_scaling._Volumes):
    """``scale_volume`` for SoundFX: no effect sets the volume; ``5xx`` / ``6xx`` raise / lower it by ``xx``
    from the sample's, so they are scaled with it."""

    def explicit(self, note):
        return []

    def slides(self, note, factor):
        if note.effect[:1] not in ('5', '6'):
            return []
        new = f"{note.effect[0]}{min(0xFF, _scaling.scaled(int(note.effect[1:], 16), factor)):02X}"
        return [lambda: setattr(note, 'effect', new)] if new != note.effect else [lambda: None]

    def free_place(self, note):
        return None              # nowhere to write a volume: such notes are listed instead


_SFXSongT = TypeVar('_SFXSongT', bound='SFXSong')   # copy() returns the song's own class


class SFXSong(_ProTrackerSong[Note]):
    """A SoundFX module (``.sfx``). See the module docstring for how it differs from MOD."""

    _FORMAT_NAME = 'SoundFX'   # in error messages

    _NOTE_SPECIALS = ('stp', 'brk')
    _EFFECT_EXAMPLE = '137'
    MAX_CHANNELS = 4
    MAX_PATTERNS = 256
    _MAX_PATTERNS = MAX_PATTERNS
    MAX_SAMPLE_BYTES = 2 * 0xFFFF    # what an unlooped sample stores (a looped one in a file can be 131072)
    GLOBAL_EFFECTS = frozenset()
    _VOLUMES = _SFXVolumes

    def __init__(self, n_samples: int = 15):
        """Create an empty SoundFX module: 15 samples (SoundFX 1.x; 31 for SoundFX 2.0), one pattern, 122 BPM."""
        if n_samples not in (15, 31):
            raise ValueError(f"SoundFX modules have 15 or 31 samples (got {n_samples!r}).")
        super().__init__()
        self._set_sample_slots(n_samples)
        self.samples = [Sample() for _ in range(n_samples)]
        self.timer = _DEFAULT_TIMER
        self._header_unknown = bytes(14)
        self._restart_raw = 0
        self._order_raw = bytes(128)
        self._order_extra = bytes(4)
        self._tail = b''
        self._sfx_ready = True

    _DIFF_PRIVATE = {**_ProTrackerSong._DIFF_PRIVATE, '_restart_raw': 'restart_position'}

    def _set_sample_slots(self, n_samples: int) -> None:
        self.SAMPLES = n_samples
        self._CELL_INSTRUMENT_MAX = n_samples

    @property
    def n_sample_slots(self) -> int:
        """15 (SoundFX 1.x, ``SONG``) or 31 (SoundFX 2.0 / MultiMedia Sound, ``SO31``)."""
        return self.SAMPLES

    def convert_to_31_samples(self) -> None:
        """Make a 15-sample (SoundFX 1.x) module a 31-sample (SoundFX 2.0) one; nothing else changes."""
        if self.SAMPLES == 31:
            return
        self._set_sample_slots(31)
        self.samples.extend(Sample() for _ in range(16))
        self._on_mutation()

    @property
    def songname(self) -> str:
        """SoundFX files store no title: always empty."""
        return ''

    @songname.setter
    def songname(self, name: str) -> None:
        if name and self.__dict__.get('_sfx_ready'):
            raise ValueError("SoundFX files store no song title.")

    @property
    def file_extension(self) -> str:
        """File extension used when saving SoundFX songs."""
        return 'sfx'

    def _tracker_text(self) -> str:
        if self.SAMPLES == 31:
            return 'SoundFX 2.0 / MultiMedia Sound'
        return f"SoundFX 1.{self._version_digit()}"

    def _version_digit(self) -> int:
        """The version digit a 15-sample file is shown with: 9 with a BRK cell, 8 with low notes or ``9xy``, else 0."""
        digit = 0
        for pat in self._stored_patterns():
            for cell in pattern_notes(pat):
                if cell.period == 'brk':
                    return 9
                if (cell.period[2:].isdigit() and int(cell.period[2]) < 4) or cell.effect[:1] == '9':
                    digit = 8
        return digit

    def copy(self: _SFXSongT) -> _SFXSongT:
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Speed and tempo ---------------------------------------------------------------

    @property
    def default_speed(self) -> int:
        """SoundFX rows always last 6 ticks."""
        return _SPEED

    @property
    def default_tempo(self) -> float:
        """The tempo the header's timer value gives: ``14565 * 122 / timer`` BPM (122 for 14565)."""
        return round(_TEMPO_FACTOR / self.timer, 4)   # to 4 decimals

    def set_default_speed(self, speed: int) -> None:
        if speed != _SPEED:
            raise NotImplementedError("SoundFX rows always last 6 ticks; only the tempo changes (set_default_tempo).")

    def set_default_tempo(self, bpm: float) -> None:
        """Set the tempo (about 27-9982 BPM): the header's timer value becomes ``round(14565 * 122 / bpm)``."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float, numbers.Real)) or not bpm > 0:
            raise ValueError(f"Invalid tempo {bpm!r} (expected a positive number of BPM).")
        ratio = _TEMPO_FACTOR / bpm if bpm != float('inf') else 0.0
        timer = round(ratio) if ratio < 0x10000 else 0x10000     # a tiny tempo does not overflow round()
        if not _MIN_TIMER <= timer <= 0xFFFF:
            raise ValueError(f"Invalid tempo {bpm} (SoundFX plays {_TEMPO_FACTOR / 0xFFFF:.1f}-"
                             f"{_TEMPO_FACTOR / _MIN_TIMER:.1f} BPM).")
        self.timer = timer
        self._on_mutation()

    def scale_tempo(self, factor: float) -> list[str]:
        """Play the song ``factor`` times as fast: the header's timer value is divided by ``factor``.

        :return: A note when the rounded timer value does not give the exact tempo (empty otherwise).
        """
        factor = _scaling.check_factor(factor, 'tempo', allow_zero=False)
        target = self.default_tempo * factor
        self.set_default_tempo(target)
        if abs(self.default_tempo - target) > 1e-6:
            return [f"The tempo is {self.default_tempo} BPM (asked: {target:.4f}): the timer value is a whole number."]
        return []

    @_effect_helper
    def set_tempo(self, sequence_idx: int, channel: int, row: int, bpm: int, *, if_occupied: str = 'replace'):
        """SoundFX has no tempo command: refused."""
        raise NotImplementedError("SoundFX has no tempo command; the header sets the tempo (set_default_tempo).")

    set_bpm = set_tempo

    @_effect_helper
    def set_speed(self, sequence_idx: int, channel: int, row: int, ticks: int, *, if_occupied: str = 'replace'):
        """SoundFX has no speed command: refused."""
        raise NotImplementedError("SoundFX rows always last 6 ticks: there is no speed command.")

    set_ticks_per_row = set_speed

    @_effect_helper
    def set_pattern_break(self, sequence_idx: int, channel: int, row: int, row_target: int,
                          *, if_occupied: str = 'replace'):
        """After this row, continue at row 0 of the next order: a ``'brk'`` cell (only row 0 is possible).

        ``if_occupied`` applies to the whole cell, which ``'brk'`` fills.
        """
        row_target = _index('pattern break row', row_target)
        if row_target != 0:
            raise ValueError(f"Invalid pattern break row {row_target!r}: a SoundFX break always goes to row 0.")
        current = self.get_note_raw(sequence_idx, row, channel)
        if not current.is_empty() and current.period != 'brk' and if_occupied != 'replace':
            if if_occupied == 'raise':
                raise ValueError(f"Sequence position {sequence_idx}, channel {channel}, row {row} is not empty; "
                                 "not writing a break (if_occupied='raise').")
            raise ValueError(f"A SoundFX break fills the whole cell: if_occupied={if_occupied!r} cannot apply.")
        self.set_note(sequence_idx, channel, row, 0, 'brk')
        return channel

    @staticmethod
    def get_bpm(note_or_effect) -> int | None:
        """SoundFX has no tempo command: always None."""
        return None

    @staticmethod
    def get_ticks_per_row(note_or_effect) -> int | None:
        """SoundFX has no speed command: always None."""
        return None

    # Orders ------------------------------------------------------------------------

    @property
    def restart_position(self) -> int:
        """The order the song restarts at, as stored (played from order 0 when it is past the last order)."""
        return self._restart_raw

    def get_restart_position(self, raw: bool = False) -> int:
        """The order the song restarts at, as stored (0-255; see :attr:`restart_position`).

        ``raw`` is accepted for the MOD signature: SoundFX stores the order itself.
        """
        return self._restart_raw

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        """Set the stored restart order (0-255; None: 0; one past the last order restarts at 0).

        ``raw`` is accepted for the MOD signature: SoundFX stores the order itself.
        """
        position = 0 if position is None else position
        position = self._check_range("restart position", position, 0, 255)
        self._restart_raw = position
        self._on_mutation()

    def _store_orders(self, orders, layout, setup, entry_of) -> None:
        super()._store_orders(orders, layout, setup, entry_of)
        del self.patterns[max(self.pattern_seq) + 1:]      # (files store the patterns up to the last one played)

    def _played_restart(self) -> int:
        return self._restart_raw if self._restart_raw < len(self.pattern_seq) else 0

    def _view_restart_position(self) -> int | None:
        return self._played_restart()

    # Channels and patterns ----------------------------------------------------------

    def add_channel(self, count: int = 1) -> None:
        raise NotImplementedError("SoundFX modules always have 4 channels.")

    def remove_channel(self, channel: int) -> None:
        raise NotImplementedError("SoundFX modules always have 4 channels.")

    def set_n_channels(self, n: int) -> None:
        if n != 4:
            raise NotImplementedError("SoundFX modules always have 4 channels.")

    def _stored_patterns(self) -> list[Pattern]:
        """Patterns 0 up to the highest one the order list names: the ones a SoundFX file stores."""
        return self.patterns[:max(self.pattern_seq, default=-1) + 1]

    def set_note(self, sequence_idx: int, channel: int, row: int, sample_idx: int, period: str,
                 effect: str | None = None):
        """Write a note (see :meth:`Song.set_note`). ``'stp'`` (stop the note) and ``'brk'`` (end the
        pattern) fill the whole cell: they take no sample and no effect."""
        if self._canonical_note(period) in _SPECIAL_BYTES:
            if sample_idx or effect:
                raise ValueError(f"A SoundFX {period.strip().upper()} cell holds no sample or effect.")
            current = self.get_note_raw(sequence_idx, row, channel)
            if current.effect and effect is None:
                effect = ''
        super().set_note(sequence_idx, channel, row, sample_idx, period, effect)

    def set_effect(self, sequence_idx: int, channel: int, row: int, effect: str = "", *, column: str = 'effect'):
        """Write an effect (see :meth:`Song.set_effect`); ``'stp'`` and ``'brk'`` cells hold none."""
        if column != 'effect':
            self._check_effect_column(column)
        cell = self.get_note_raw(sequence_idx, row, channel)
        if cell.period in _SPECIAL_BYTES and self._canonical_effect(effect):
            raise ValueError(f"A SoundFX {cell.period.upper()} cell holds no effect: write a note there first.")
        super().set_effect(sequence_idx, channel, row, effect)

    def clear_channel_notes(self, channel: int) -> None:
        """Remove a channel's notes and effects in every pattern. Its ``'brk'`` cells stay (they end the
        pattern), so the song's timing is unchanged. This edits the patterns; see :meth:`set_channel_enabled`
        for a mute that keeps them."""
        self._check_channel(channel)
        for pat in self.patterns:
            pat.data[channel] = [Note(0, 'brk', '') if note.period == 'brk' else Note() for note in pat.data[channel]]
        self._on_mutation()

    def _check_copied_pattern(self, pat: Pattern, src_pattern_idx: int) -> None:
        for column in pat.data:
            for note in column:
                if note.instrument_idx > self.SAMPLES:
                    raise ValueError(f"Source pattern {src_pattern_idx} names sample {note.instrument_idx}; this "
                                     f"song has {self.SAMPLES} (convert_to_31_samples() first).")

    # Samples -------------------------------------------------------------------------

    def set_sample_loop(self, sample_idx: int, start: int, length: int) -> None:
        """Set a sample's loop (see :meth:`MODSong.set_sample_loop`): at least 4 bytes, a whole number of words,
        starting at byte 0-65535; ``length`` 0 removes it."""
        self._check_loop_ints(start, length)
        if length <= 0 and len(self.get_sample(sample_idx).waveform) > self.MAX_SAMPLE_BYTES:
            raise ValueError(f"Sample {sample_idx} is {len(self.get_sample(sample_idx).waveform)} bytes long: "
                             f"without a loop, SoundFX stores at most {self.MAX_SAMPLE_BYTES}.")
        super().set_sample_loop(sample_idx, start, length)

    def _pcm_set(self, target: Sample) -> None:
        self._fit_loop(target)

    def _sample_replaced(self, target: Sample) -> None:
        self._fit_loop(target)

    @staticmethod
    def _fit_loop(smp: Sample) -> None:
        """A loop cut by new data, made one SoundFX stores: whole words, at least 4 bytes (else none)."""
        if smp.repeat_len % 2:
            smp.repeat_len -= 1
        if smp.repeat_len < 4:
            smp.repeat_point, smp.repeat_len = 0, 0

    def _check_loop_points(self, start: int, length: int) -> None:
        if 0 < length < 4:
            raise ValueError(f"Loop ({start}, {length}) is too short: SoundFX loops are at least 4 bytes (2 words).")
        if length % 2:
            raise ValueError(f"Loop ({start}, {length}) is not a whole number of words: SoundFX loop lengths are even.")
        if start > 0xFFFF:
            raise ValueError(f"Loop start {start} does not fit a SoundFX header (at most 65535).")

    # Timing --------------------------------------------------------------------------

    _TIMING_RULES = RULES['mtm']

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation.

        Speed 6 and the header's tempo throughout; a ``'brk'`` cell breaks to
        row 0 of the next order.
        """
        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            return [(channel, 'D', 0) for channel, cell in row_cells(pat, row) if cell.period == 'brk']

        n_stored = len(self._stored_patterns())
        patterns = [pat if idx < n_stored else None for idx, pat in enumerate(self.patterns)]
        return TimingSetup(rules=self._timing_rules(), orders=list(self.pattern_seq), patterns=patterns, commands=commands,
                           tick_duration=self.get_tick_duration, speed=_SPEED, tempo=self.default_tempo,
                           restart=self._played_restart())

    # Loading -------------------------------------------------------------------------

    def _is_bond(self) -> bool:
        return len(self.samples) > 0 and self.samples[0].name in _BOND_FIRST_SAMPLES

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load a SoundFX module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded).
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = sfx_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a SoundFX module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        n_samples = _variant(data)
        assert n_samples is not None   # sfx_header_problem checked it
        self._set_sample_slots(n_samples)
        lengths = struct.unpack_from(f'>{n_samples}I', data, 0)
        pos = _HEADER_AT[n_samples] + 4
        self.timer = struct.unpack_from('>H', data, pos)[0]
        self._header_unknown = bytes(data[pos + 2:pos + 16])
        pos += 16

        self.samples = []
        for idx in range(n_samples):
            header = bytes(data[pos:pos + _SAMPLE_HEADER_SIZE])
            pos += _SAMPLE_HEADER_SIZE
            smp = Sample()
            smp._sfx_name_raw = header[:22]
            smp.name = _decode_name(header[:22])
            oneshot, finetune, volume, loop_start, loop_words = struct.unpack_from('>HBBHH', header, 22)
            smp._sfx_header = (lengths[idx], oneshot, finetune, volume, loop_start, loop_words)
            smp.volume = min(volume, 64)
            smp.finetune = finetune & 0x0F
            self.samples.append(smp)

        n_orders, self._restart_raw = data[pos], data[pos + 1]
        self._order_raw = bytes(data[pos + 2:pos + 130])
        pos += _ORDER_HEADER_SIZE
        seq = list(self._order_raw[:n_orders])
        if n_samples == 31:
            self._order_extra = bytes(data[pos:pos + 4])
            pos += 4
        else:
            self._order_extra = bytes(4)

        bond = self._is_bond()
        self._n_channels = 4
        self.patterns = []
        cut = False
        for _ in range(max(seq, default=-1) + 1):
            chunk = bytes(data[pos:pos + _PATTERN_SIZE])
            pos += _PATTERN_SIZE
            if len(chunk) < _PATTERN_SIZE:
                cut = True
                chunk = chunk.ljust(_PATTERN_SIZE, b'\x00')
            notes: dict[int, dict[int, Note]] = {}
            for row in range(_ROWS):
                for ch in range(4):
                    at = 16 * row + 4 * ch
                    period, sample, effect = _decode_cell(chunk[at:at + 4], bond)
                    if period or sample or effect:
                        notes.setdefault(ch, {})[row] = Note(sample, period, effect)
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            pat = Pattern._from_cells(_ROWS, 4, Note, notes)
            pat._sfx_raw = chunk
            self.patterns.append(pat)
        if cut:
            self.load_warnings.append("The file ends inside the patterns; the rest of them is empty.")
        if not self.patterns:
            self.patterns.append(Pattern._from_cells(_ROWS, 4, Note, {}))
        self.pattern_seq = seq

        padding = _Padding(len(data))
        for idx, smp in enumerate(self.samples, start=1):
            length, _, _, _, loop_start, loop_words = smp._sfx_header
            body = bytes(data[pos:pos + length])
            pos += length
            played = _played_length(smp._sfx_header)
            if len(body) < length:
                self.load_warnings.append(_cut_sample_text(f"Sample {idx}", length, len(body))
                                          if body else f"Sample {idx} has no data in the file; it is silent.")
            elif played > length:
                self.load_warnings.append(f"Sample {idx} is {played} bytes long by its header but stores {length}; "
                                          "the rest is silent.")
            smp._sfx_body = body
            # The zeros for the part the file lacks count against the load's budget (see _Padding): past it, the
            # sample keeps the bytes the file holds.
            played = _frames_to_load(played, len(body), 1, padding)
            smp.waveform = array.array('b', body[:played].ljust(played, b'\x00'))
            smp.repeat_point, smp.repeat_len = self._played_loop(played, loop_start, loop_words)
            smp._sfx_loop = (smp.repeat_point, smp.repeat_len)
        self._tail = bytes(data[pos:])
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist = named[0]   # SoundFX stores no title
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    @staticmethod
    def _played_loop(length: int, loop_start: int, loop_words: int) -> tuple[int, int]:
        """``(repeat_point, repeat_len)`` in bytes of a stored loop, clamped to the sample; ``(0, 0)`` for none."""
        if not length:
            return 0, 0
        start, end = loop_start, loop_start + 2 * loop_words
        start = min(start, length - 1)
        end = min(end, length)
        if start > end or end < 4 or end - start < 4:
            return 0, 0
        return start, end - start

    # Saving ---------------------------------------------------------------------------

    def _update_n_actual_samples(self) -> None:
        for smp in self.samples:   # unlooped SoundFX samples are whole words: an odd last byte is padded with 0
            if len(smp.waveform) % 2 and self._stored_body(smp) is None:
                smp.waveform.append(0)
        super()._update_n_actual_samples()

    @staticmethod
    def _stored_body(smp: Sample) -> bytes | None:
        """The loaded sample data, while the waveform is what it played (bytes past it included)."""
        body = getattr(smp, '_sfx_body', None)
        header = getattr(smp, '_sfx_header', None)
        if body is None or header is None:
            return None
        played = _played_length(header)
        if len(smp.waveform) != played or \
                bytes(array.array('b', smp.waveform)) != body[:played].ljust(played, b'\x00'):
            return None
        return body

    def _sample_fields(self, smp: Sample, idx: int) -> tuple[int, bytes, bytes]:
        """``(stored length, 30-byte header, data)`` of one sample."""
        name_raw = getattr(smp, '_sfx_name_raw', None)
        if name_raw is None or _decode_name(name_raw) != smp.name:
            name_raw = _encode_name(smp.name, 22)
        header: Any = getattr(smp, '_sfx_header', None)   # the header fields as loaded
        body = self._stored_body(smp)
        loop_kept = getattr(smp, '_sfx_loop', None) == (smp.repeat_point, smp.repeat_len)
        if body is not None and loop_kept:
            length, oneshot, _, _, loop_start, loop_words = header
        else:
            body = bytes(array.array('b', smp.waveform))
            length = len(body)
            if length > _MAX_LENGTH:
                raise ValueError(f"Sample {idx} is {length} bytes long (SoundFX: at most {_MAX_LENGTH}).")
            if smp.repeat_len > 3 and smp.repeat_point < length:   # a loop starting at or past the end is none
                _check_field(f"Sample {idx} loop start", smp.repeat_point, 0, length)
                _check_loop_end(f"Sample {idx}", smp.repeat_point, smp.repeat_len, length)
                if smp.repeat_len % 2:
                    raise ValueError(f"Sample {idx} loop ({smp.repeat_point}, {smp.repeat_len}) is not a whole "
                                     "number of words.")
                if smp.repeat_point > 0xFFFF:
                    raise ValueError(f"Sample {idx} loop starts at byte {smp.repeat_point} (SoundFX: at most 65535).")
                loop_start, loop_words = smp.repeat_point, smp.repeat_len // 2
                oneshot = min(length // 2, 0xFFFF)
            else:
                if length % 2 or length > 0x1FFFE:
                    raise ValueError(f"Sample {idx} is {length} bytes long: an unlooped SoundFX sample is a whole "
                                     "number of words, at most 131070 bytes.")
                loop_start, loop_words, oneshot = 0, 1, length // 2
        _check_field(f"Sample {idx} finetune", smp.finetune, 0, 15)   # the low nibble: -8..-1 are 8-15
        finetune = header[2] if header is not None and header[2] & 0x0F == smp.finetune else smp.finetune
        volume = (header[3] if header is not None and min(header[3], 64) == smp.volume
                  else _saved_volume(f"Sample {idx}", smp.volume))
        packed = name_raw[:22].ljust(22, b'\x00') + struct.pack('>HBBHH', oneshot, finetune, volume,
                                                                 loop_start, loop_words)
        return length, packed, body

    def _encode_cell(self, note: Note, p_idx: int, row: int, ch: int, bond: bool) -> bytes:
        where = f"Pattern {p_idx}, row {row}, channel {ch}"
        try:
            effect = self._canonical_effect(note.effect)
            period = self._canonical_note(note.period)
            self._check_cell_instrument(note.instrument_idx)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}: {exc}") from None
        if period in _SPECIAL_BYTES:
            if note.instrument_idx or effect:
                raise ValueError(f"{where}: a SoundFX {period.upper()} cell holds no sample or effect.")
            if period == 'brk' and bond:
                raise ValueError(f"{where}: this module's first sample is named {self.samples[0].name!r}, which marks "
                                 "an 'Operation Stealth' conversion: its BRK cells read back as STP. Rename it first.")
            return bytes([0xFF, _SPECIAL_BYTES[period], 0, 0])
        pd = MODSong.INV_PERIOD_TABLE[period] if period else 0
        command = int(effect[0], 16) if effect else 0
        param = int(effect[1:], 16) if effect else 0
        instrument = note.instrument_idx
        return bytes([(instrument & 0xF0) | (pd >> 8), pd & 0xFF, (instrument & 0x0F) << 4 | command, param])

    def _encode_pattern(self, pat: Pattern, p_idx: int, bond: bool) -> bytes:
        if pat.n_rows != _ROWS or pat.n_channels != 4:
            raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; "
                             "SoundFX patterns are 64 x 4.")
        raw = getattr(pat, '_sfx_raw', None)
        data = cell_columns(pat, Note())     # (the grid is not built)
        out = bytearray()
        for row in range(_ROWS):
            for ch in range(4):
                note = data[ch][row]
                if raw is not None:
                    stored = raw[16 * row + 4 * ch:16 * row + 4 * ch + 4]
                    if _decode_cell(stored, bond) == _cell_key(note):
                        out += stored   # unchanged: keep the ignored bits (and PIC cells)
                        continue
                out += self._encode_cell(note, p_idx, row, ch, bond)
        return bytes(out)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a SoundFX module (``SONG`` with 15 samples, ``SO31`` with 31).

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        seq = list(self.pattern_seq)
        if len(seq) > 128:
            raise ValueError(f"SoundFX order lists hold at most 128 entries ({len(seq)} given).")
        self._check_saved_orders(255)
        for i, p in enumerate(seq):
            if p >= len(self.patterns):   # (in the song, such an order plays no rows, #284)
                raise ValueError(
                    f"Order {i} names pattern {p}, which the song does not have ({self._patterns_text()}): "
                    "a SoundFX file stores every pattern up to the highest one its orders name, so it would play "
                    "there as a blank pattern. Add the pattern, or change the order.")
        stored = self._stored_patterns()
        for p_idx in range(len(stored), len(self.patterns)):
            if any(not cell.is_empty() for column in self.patterns[p_idx].data for cell in column):
                raise ValueError(f"Pattern {p_idx} is not in the order list: SoundFX files store only the patterns "
                                 f"up to the highest one played ({len(stored) - 1}).")
        n_samples = self.SAMPLES
        if len(self.samples) != n_samples:
            raise ValueError(f"The song has {len(self.samples)} samples; a SoundFX file stores {n_samples}.")
        if not _MIN_TIMER <= self.timer <= 0xFFFF:
            raise ValueError(f"Invalid timer value {self.timer} (SoundFX: {_MIN_TIMER}-65535).")
        fields = [self._sample_fields(smp, idx) for idx, smp in enumerate(self.samples, start=1)]
        raw_orders = self._order_raw
        orders = raw_orders if list(raw_orders[:len(seq)]) == seq else bytes(seq) + raw_orders[len(seq):]
        bond = self._is_bond()

        out = bytearray(struct.pack(f'>{n_samples}I', *(f[0] for f in fields)))
        out += _MAGICS[n_samples] + struct.pack('>H', self.timer) + self._header_unknown[:14].ljust(14, b'\x00')
        for field in fields:
            out += field[1]
        out += bytes([len(seq), self._restart_raw]) + bytes(orders[:128]).ljust(128, b'\x00')
        if n_samples == 31:
            out += self._order_extra[:4].ljust(4, b'\x00')
        for p_idx, pat in enumerate(stored):
            out += self._encode_pattern(pat, p_idx, bond)
        for field in fields:
            out += field[2]
        out += self._tail
        return out
