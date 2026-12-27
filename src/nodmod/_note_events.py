"""Playing a song's notes: the work behind :meth:`~nodmod.Song.iter_note_events`.

:class:`_Player` follows the rows :meth:`Song._simulate` plays and keeps what every channel sounds (a *voice*):
the note struck, its volume, where its sample is, its envelope and fade-out. A cell is first read into a
:class:`_Cell`, its commands by meaning (``effects.py`` names them), so the player itself knows no letters;
:class:`_Sounds` says what an instrument number and a note play. Formats differ in small rules, the ``_FAMILIES``
table's and the player's checks of ``self.family``.

What is approximated is listed in ``Song.iter_note_events``.
"""
from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING, Any, Iterator, NamedTuple, cast

from .effects import decode_effect
from .playback import PlaybackTrace, PlayedRow, RowTicks, row_cells
from .views import NoteEvent

if TYPE_CHECKING:
    from .song import Song
    from .views import PlaybackRowView

__all__: list[str] = []

_FULL_FADE = 65536
_SILENT_FADE = 256               # a fade-out this low is silence: under 1/256 of the volume
_SILENT_LEVEL = 1 / 8             # so is an envelope value this low, of 64
_INF = math.inf
_VOICES = 256                     # IT, MPTM: the most notes sounding at once, the channels' own included

# The note every format plays a sample of 8363 Hz at, as it names it: MIDI note 60.
_MIDDLE_C = {'s3m': 48, 'stm': 24, 'far': 48, 'ptm': 48, 'ult': 48, 'mdl': 48, 'ams': 48,
             'dtm': 48, 'dtm206': 48, 'gtk': 48, 'gt2': 48,
             'dsm': 48, 'gdm': 48, 'psm': 48, 'amf': 48, 'asylum': 48}  # others: C-5 (60)

# How a format's player behaves, where formats agree in groups.
_FAMILIES = {'mod': 'mod', 'digi': 'mod', 'sfx': 'mod', 'stp': 'mod', 'med': 'mod', 'xm': 'xm',
             'dsym': 'mod', 'dtm': 's3m', 'dtm206': 's3m', 'gtk': 's3m', 'gt2': 's3m',
             'dsm': 's3m', 'gdm': 's3m', 'psm': 's3m', 'amf': 's3m', 'asylum': 's3m',
             's3m': 's3m', 'stm': 's3m', '669': 's3m', 'far': 's3m', 'mtm': 's3m', 'it': 'it', 'mptm': 'it'}
#                (OKT, PTM, ULT, IMF, DBM, MDL and AMS: 'it' in most rules, told apart by the format)

# Rxy / Qxy: what a retrigger does to the volume (a factor, or a step of 64ths).
_RETRIGGER_FACTORS = {6: 10 / 16, 7: 8 / 16, 14: 24 / 16, 15: 32 / 16}
_RETRIGGER_STEPS = {1: -1, 2: -2, 3: -4, 4: -8, 5: -16, 9: 1, 10: 2, 11: 4, 12: 8, 13: 16}


# OctaMED's IFF instruments: octaves by type, and for each octave from C-4 the recording played (0 the shortest)
# and the octaves it is moved by.
_IFF_OCTAVES = {1: 5, 2: 3, 3: 2, 4: 4, 5: 6, 6: 7}
_IFF_PARTS = {2: (1, 1, 0, 0, 0, 0, 0, 0), 3: (2, 2, 1, 1, 0, 0, 0, 0), 4: (3, 3, 2, 2, 1, 0, 0, 0),
              5: (4, 3, 2, 1, 1, 0, 0, 0), 6: (5, 4, 3, 2, 1, 0, 0, 0), 7: (6, 5, 4, 3, 2, 1, 0, 0)}
_IFF_SHIFTS = {2: (0, 0, -1, -1, -2, -3, -4, -5), 3: (0, 0, -1, -1, -2, -3, -4, -5), 4: (0, 0, -1, -1, -2, -3, -4, -5),
               5: (1, 0, -1, -2, -2, -3, -4, -5), 6: (1, 0, -1, -2, -3, -4, -4, -5), 7: (1, 0, -1, -2, -3, -4, -5, -6)}


class _Envelope:
    """A volume envelope as played: its value at every tick, and the ticks its loops span (ends included)."""

    __slots__ = ('levels', 'loop', 'sustain', 'zeros')

    def __init__(self, nodes: list[tuple[int, int]], loop: tuple[int, int] | None,
                 sustain: tuple[int, int] | None) -> None:
        levels: list[float] = [float(nodes[0][1])] * (nodes[0][0] + 1)
        for (_, before), (tick, value) in zip(nodes, nodes[1:]):
            start = len(levels) - 1
            span = tick - start
            levels.extend(before + (value - before) * step / span for step in range(1, span + 1))
        self.levels = levels
        self.zeros = any(level < _SILENT_LEVEL for level in levels)
        last = len(nodes) - 1

        def span_of(bounds: tuple[int, int] | None) -> tuple[int, int] | None:
            if bounds is None or not 0 <= bounds[0] <= bounds[1] <= last:
                return None
            return nodes[bounds[0]][0], nodes[bounds[1]][0]
        self.loop = span_of(loop)
        self.sustain = span_of(sustain)


class _Sound(NamedTuple):
    """What an instrument number and a note play."""

    instrument_idx: int
    sample_idx: int | None
    midi_note: int | None
    key: object                       # the sample, to tell sounds apart
    frames: float                     # its length (infinite: a sound that is not a stored sample)
    rate: float                       # frames a second at this note
    volume: float | None = 64.0       # what the sample sets, 0-64 (None: it sets none)
    loop: tuple[int, int] | None = None       # (start, end) in frames
    sustain: tuple[int, int] | None = None    # the loop until the note is released
    pingpong: bool = False
    audible: bool = True              # False: its own global volume is 0
    envelope: _Envelope | None = None
    fadeout: int = 0                  # taken from 65536 every tick (0: it never fades)
    instrument: Any = None            # None: the format has none, or the song uses samples only
    wide: bool = False                # 16-bit


class _Cell:
    """A cell's note, and its commands by meaning."""

    __slots__ = ('note', 'period', 'instrument', 'off', 'volume', 'volume_step', 'portamento', 'delay', 'cut',
                 'cut_after', 'stop', 'key_off', 'offset', 'high_offset', 'slides', 'retrigger', 'action', 'auto',
                 'clip', 'ticks')

    def __init__(self) -> None:
        self.note: int | None = None
        self.period = ''
        self.instrument = 0
        self.off: str | None = None               # 'off', 'cut' or 'fade'
        self.volume: float | None = None          # 0-64
        self.volume_step: int | None = None       # SoundFX: from the sample's volume
        self.portamento = False
        self.delay: int | None = None             # ticks
        self.cut: int | None = None               # the tick a note cut plays on
        self.cut_after: int | None = None         # MPTM :xy: ticks after the delay
        self.stop = False                         # stops the sample on the first tick
        self.key_off: int | None = None           # the tick a key-off plays on
        self.offset: int | None = None            # frames (0: the last one again)
        self.high_offset: int | None = None       # 64K frames
        self.slides: list[tuple[str, float, str]] = []   # (when, 64ths, memory); see _Player._slide
        self.retrigger: tuple[str, int, int] | None = None    # (kind, ticks, volume change)
        self.action: int | None = None            # S7x
        self.auto: float | None = None            # STP: a slide repeated on the rows after it
        self.clip: tuple[str, int] | None = None  # STP: play one of the sample's loops
        self.ticks = False                        # something plays after the first tick


class _Voice:
    """A note sounding: the event it becomes, and what decides when it ends."""

    __slots__ = ('channel', 'start', 'serial', 'cell', 'sound', 'volume', 'played', 'at', 'position', 'ends',
                 'released', 'fading', 'fade', 'why', 'env_at', 'env_zero', 'level', 'silent_at', 'silent_why',
                 'heard', 'end', 'reason', 'note', 'looping', 'parked', 'frozen', 'faded')

    def __init__(self, channel: int, start: float, serial: int, cell: _Cell, note: int, sound: _Sound,
                 played: PlayedRow | PlaybackRowView) -> None:
        self.channel = channel
        self.start = start
        self.serial = serial
        self.cell = cell.period
        self.note = note
        self.sound = sound
        self.volume = 0.0                 # the event's
        self.played = played
        self.at = start                   # when ``position`` was true
        self.position = 0.0               # frames into the sample
        self.ends = _INF                  # when the sample ends
        self.released = False
        self.fading = False
        self.fade = _FULL_FADE
        self.why = 'note_fade'            # the reason if the fade-out or the envelope silences it
        self.env_at = 0
        self.env_zero = False
        self.level = 0.0                  # its volume now
        self.silent_at: float | None = None
        self.silent_why = 'volume_zero'
        self.heard = False
        self.end: float | None = None
        self.reason = ''
        self.looping = True               # False: its loop was left out (STP)
        self.parked = False               # left sounding in the background by a New Note Action
        self.faded = False                # XM: faded out, the sample running on unheard
        self.frozen: tuple[int, int] | None = None   # (tick, position): held in its envelope's sustain loop since

    def region(self) -> tuple[int, int] | None:
        sound = self.sound
        if sound.sustain is not None and not self.released:
            return sound.sustain
        return sound.loop if self.looping else None

    def advance(self, time: float) -> None:
        """Move ``position`` on to ``time``."""
        self.position += (time - self.at) * self.sound.rate
        self.at = time
        region = self.region()
        if region is not None and self.position >= region[1]:
            start, end = region
            length = end - start
            into = (self.position - start) % (2 * length if self.sound.pingpong else length)
            self.position = start + (into if into <= length else 2 * length - into)

    def schedule(self) -> None:
        """Work out when the sample ends from here."""
        self.ends = _INF if self.region() is not None or self.sound.frames == _INF else \
            self.at + max(0.0, self.sound.frames - self.position) / self.sound.rate

    @property
    def ticking(self) -> bool:
        """Whether every tick has to be played for it."""
        envelope = self.sound.envelope
        if self.faded:
            return False
        if self.fading and self.sound.fadeout > 0:
            return True
        if self.frozen is not None:
            return self.released
        return envelope is not None and (envelope.zeros or self.sound.fadeout > 0)

    def weight(self) -> float:
        """How loud it is now, for choosing a background voice to stop."""
        envelope, level = self.sound.envelope, self.level * self.fade / _FULL_FADE
        if envelope is not None:
            level *= envelope.levels[min(self.env_at, len(envelope.levels) - 1)] / 64
        return level


class _Channel:
    """What a channel remembers, and what it sounds."""

    __slots__ = ('voice', 'background', 'volume', 'instrument', 'cell', 'note', 'sound', 'offset', 'note_offset',
                 'high_offset', 'memory', 'counter', 'action', 'envelope_off', 'auto', 'cut', 'ticks', 'next_end')

    def __init__(self) -> None:
        self.voice: _Voice | None = None
        self.background: list[_Voice] = []
        self.ticks: list[_Voice] = []              # the background voices to play every tick
        self.next_end = _INF                       # when the first background voice's sample ends
        self.volume = 0.0
        self.instrument = 0
        self.cell: _Cell | None = None             # the last one with a note
        self.note: int | None = None
        self.sound: _Sound | None = None           # the last one played
        self.offset = 0
        self.note_offset = 0
        self.high_offset = 0
        self.memory: dict[str, float] = {}
        self.counter = 0                           # ticks to (or since) a retrigger
        self.cut = False                           # the last note was cut (S3M: no retrigger after it)
        self.action: int | None = None             # S73-S76: until the next note
        self.auto: float | None = None


# Reading cells --------------------------------------------------------------------------------------------------

class _Reader:
    """Reads a format's cells (each distinct cell once)."""

    def __init__(self, song: Song) -> None:
        self.song: Any = song
        self.fmt = song._effect_format
        self.family = _FAMILIES.get(self.fmt, 'it')
        self.known: dict[tuple, _Cell | None] = {}
        self.wide = False          # OctaMED: the block's hex volumes go to 127
        self.decode: Any = getattr(song, 'decode_effect') if self.fmt == 'med' else None
        fields = cast(Any, song.patterns[0]._note_class)._FIELDS if song.patterns else ('effect',)
        self.columns = [name for name in ('effect', 'effect2', 'effect3', 'effect4') if name in fields]

    def read(self, cell: Any) -> _Cell | None:
        """The cell, or None when it plays nothing that matters to notes."""
        effects = (self.song._played_effects(cell) if self.fmt in ('gdm', 'dsym') else
                   tuple(getattr(cell, name) for name in self.columns))
        column = (cell.vol_cmd, cell.vol_val) if hasattr(cell, 'vol_cmd') else getattr(cell, 'volume', None)
        key = (cell.period, cell.instrument_idx, column, effects, self.wide)
        try:
            return self.known[key]
        except KeyError:
            found = self.known[key] = self._read(*key[:4])
            return found

    def _read(self, period: str, instrument: int, column: Any, effects: tuple[str, ...]) -> _Cell | None:
        out = _Cell()
        out.period, out.instrument = period, instrument
        if period:
            if period in ('off', 'cut', 'fade'):
                out.off = 'cut' if self.family == 's3m' or self.fmt == 'ptm' else period
            elif period == 'stp':
                out.volume, out.cut = 0.0, 0
            elif period != 'brk':
                try:
                    out.note = self.song._note_number(period)
                except ValueError:
                    pass                     # not a note: nothing plays
        if isinstance(column, tuple):
            self._volume_command(out, *column)
        elif column is not None:
            self._volume(out, column)
        for effect in effects:
            if effect:
                try:
                    info = self.decode(effect) if self.decode is not None else decode_effect(effect, self.fmt)
                except ValueError:
                    continue
                self._effect(out, info)
        if self.fmt == 'ult' and effects[0][:1] == effects[1][:1] == '9':
            # (both columns: the second's parameter is the high byte, in steps of 256 frames)
            out.offset = (int(effects[1][1:], 16) << 8 | int(effects[0][1:], 16)) >> 6 << 8
        if self.fmt == 'mdl' and out.high_offset is not None:       # EFx: its low byte is the second column's parameter
            first = effects[0][:2] == 'EF'
            low = int(effects[1][1:], 16) if first and effects[1] else 0
            out.offset = (int((effects[0] if first else effects[1])[2], 16) << 8 | low) * 256
            out.high_offset = None
        out.ticks = bool(out.delay is not None or out.cut or out.cut_after is not None or out.key_off or out.retrigger
                         or out.slides)
        useful = (out.note is not None or instrument or out.off or out.ticks or out.volume is not None
                  or out.volume_step is not None or out.stop or out.cut is not None or out.delay is not None
                  or out.key_off is not None or out.offset is not None or out.high_offset is not None
                  or out.action is not None or out.auto is not None)
        return out if useful else None

    def _volume(self, out: _Cell, value: int) -> None:
        """A plain volume column."""
        fmt = self.fmt
        if fmt == 'mdl':
            if value > 0:
                out.volume = (value + 2) // 4
        elif value >= 0:
            out.volume = min(64.0, {'ams': 128 / 127, '669': 64 / 15, 'far': 64 / 15}.get(fmt, 1.0) * value)

    def _volume_command(self, out: _Cell, command: str, value: int) -> None:
        """An XM or IT volume column."""
        if not command or value < 0:
            return
        if command == 'v':
            out.volume = float(min(value, 64))
        elif command == 'g':
            out.portamento = True
        elif self.family == 'xm':
            if command in 'cd':
                out.slides.append(('tick', value if command == 'c' else -value, ''))
            elif command in 'ab':
                out.slides.append(('fine', value if command == 'a' else -value, ''))
        elif command in 'abcd':
            step = float(value) if command in 'ac' else -float(value)       # (-0.0: down, by the last step again)
            out.slides.append(('fine' if command in 'ab' else 'tick', step, 'column'))

    def _slide(self, out: _Cell, value: int) -> None:
        """``volume_slide``: up by the first digit or down by the second."""
        fmt, up, down = self.fmt, value >> 4, value & 0x0F
        if not value:
            # The last slide again, in the formats that remember it (DIGI does; MOD does not).
            if fmt not in ('mod', 'stp', 'sfx', 'stm', 'med', 'dsym', 'dtm'):
                out.slides.append(('again', 0, 'slide'))
            return
        if fmt in ('mod', 'xm', 'med', 'digi', 'stp', 'dsym'):
            out.slides.append(('tick', up or -down, 'slide'))
        elif fmt == 'stm':
            out.slides.append(('all' if (down or up) == 0x0F else 'tick', -down or up, ''))
        elif down == 0x0F and up:
            out.slides.append(('fine', up, 'slide'))
        elif up == 0x0F and down:
            out.slides.append(('fine', -down, 'slide'))
        elif up == 0x0F or down == 0x0F:
            out.slides.append(('all', up or -down, 'slide'))
        elif up and down and self.song.file_extension in ('it', 'mptm'):
            out.slides.append(('fine', 0, 'slide'))
        else:
            out.slides.append(('tick', -down or up, 'slide'))

    def _effect(self, out: _Cell, info: Any) -> None:
        name, value, fmt = info.name, info.value or 0, self.fmt
        if fmt == 'mtm' and name == 'note_delay':
            name = 'retrigger'                    # (E9x and EDx play alike)
        if name is None:
            if fmt == 'med' and info.command == '1F' and info.arg & 0xF0:
                out.delay = info.arg >> 4
            elif fmt in ('s3m', 'it', 'mptm', 'imf') and info.command in ('D', 'E') and fmt != 'imf':
                self._slide(out, info.arg)
            return
        if name == 'volume':
            out.volume = min(64.0, value * {'ult': 64 / 255, 'ams': 64 / 127}.get(fmt, 1.0))
        elif name == 'hex_volume':
            level = self.song._volume_of(value, self.wide)
            if level is not None:
                out.volume = float(min(64, level))
        elif name in ('volume_up', 'volume_down'):
            out.volume_step = value if name == 'volume_up' else -value
        elif name in ('volume_slide', 'protracker_volume_slide'):
            self._slide(out, value)
        elif name == 'vibrato_volume_slide':
            self._slide(out, value)
        elif name == 'tone_portamento_volume_slide':
            out.portamento = True
            self._slide(out, value)
        elif name in ('tone_portamento', 'tone_portamento_rows'):
            out.portamento = True
        elif name == 'tone_portamento_fine_volume_slide':
            out.portamento = True
            out.slides.append(('fine', -min(8, (value + 1) // 2), ''))
        elif name == 'vibrato_fine_volume_slide':
            out.slides.append(('fine', -min(8, (value + 1) // 2), ''))
        elif name == 'fine_volume_slide' and fmt == 'ams':
            out.slides.append(('tick', (info.x or -info.y) / 2, ''))
        elif name in ('extra_fine_volume_slide_up', 'extra_fine_volume_slide_down'):
            out.slides.append(('fine', value / 2 if name.endswith('up') else -value / 2, ''))
        elif name in ('fine_volume_slide_up', 'fine_volume_slide_down'):
            shared = fmt in ('s3m', 'it', 'mptm', 'ptm', 'gdm', 'amf')
            if shared or value or fmt in ('mdl', 'okt', 'xm'):
                memory = 'slide' if shared else name
                step = value if name.endswith('up') else -value
                out.slides.append(('fine' if value else 'again', step, memory))
        elif name in ('volume_slide_up', 'volume_slide_down'):
            sign = 1 if name.endswith('up') else -1
            if fmt == 'mdl':
                if not value:
                    out.slides.append(('again', 0, 'slide'))
                elif value < 0xE0:
                    if value >> 2:
                        out.slides.append(('tick', sign * min(15, value >> 2), 'slide'))
                elif value < 0xF0:
                    out.slides.append(('fine', sign * (value & 0x0F) / 4, 'slide'))
            elif fmt == 'far':
                out.slides.append(('fine', sign * value * 64 / 15 / 4, ''))
            else:
                out.slides.append(('tick', sign * value, ''))
        elif name == 'volume_slide_down_up':                 # STP: x down, y up
            if info.y - info.x:
                out.slides.append(('tick', info.y - info.x, ''))
        elif name == 'fine_volume_slide_down_up':
            if info.y - info.x:
                out.slides.append(('fine', info.y - info.x, ''))
        elif name == 'auto_fine_volume_slide':
            out.auto = float(info.y - info.x)
        elif name == 'delayed_fade':
            if info.x:
                out.auto = float(-info.x)
            else:
                out.cut = info.y
        elif name in ('sample_offset', 'high_sample_offset', 'coarse_sample_offset'):
            if name == 'sample_offset':
                out.offset = value * (1024 if fmt == 'ult' else 256)
            else:
                out.high_offset = value
        elif name == 'note_delay':
            out.delay = value
        elif name == 'delay_half_row':
            out.delay = 3
        elif name == 'delay_cut':
            out.delay, out.cut_after = value >> 4, value & 0x0F
        elif name == 'note_delay_and_retrigger':
            if value & 0xF0:
                out.delay = value >> 4
            elif value:
                out.retrigger = ('every', value, 0)
        elif name == 'note_cut':
            if not (fmt == 's3m' and not value):
                out.cut = max(value, 1) if fmt in ('it', 'mptm') else value
        elif name in ('stop_sample', 'sound_off'):
            out.stop = True
        elif name == 'release':
            out.off, out.note, out.instrument = 'off', None, 0
        elif name == 'note_off':                  # MED 0FFF
            if out.note is None:
                out.off = 'cut'
        elif name == 'key_off':
            out.key_off = value
        elif name in ('retrigger', 'retrigger_volume_slide', 'retrigger_count'):
            self._retrigger(out, info, name, value)
        elif name in ('play_twice', 'play_three_times'):
            out.retrigger = ('every', 3 if name == 'play_twice' else 2, 0)
        elif name in ('note_slide_up_retrigger', 'note_slide_down_retrigger'):
            if value >> 4:
                out.retrigger = ('every', value >> 4, 0)
        elif name == 'past_note_action':
            out.action = value
        elif name in ('play_loop', 'play_loop_once', 'play_loop_sequence_once', 'start_loop_sequence'):
            out.clip = (name, value)

    def _retrigger(self, out: _Cell, info: Any, name: str, value: int) -> None:
        fmt = self.fmt
        if name == 'retrigger_count':
            out.retrigger = ('every', 6 // (1 + value) + 1, 0)
        elif name == 'retrigger' and fmt not in ('s3m', 'it', 'mptm', 'imf'):
            kind = {'mod': 'row', 'mtm': 'once', 'xm': 'every'}.get(fmt, 'every' if self.family in ('mod', 's3m')
                                                                   else 'count')
            if value or fmt == 'xm':
                out.retrigger = (kind, value, 0)
        else:
            arg = info.arg if fmt != 'ams' else info.arg & 0xFF
            if not arg:
                out.retrigger = ('again', 0, 0)
            else:
                out.retrigger = ({'xm': 'multi', 's3m': 's3m'}.get(fmt, 'count'), arg & 0x0F, arg >> 4)


# What sounds ----------------------------------------------------------------------------------------------------

class _Sounds:
    """What each instrument number and note of a song play (each pair looked up once)."""

    def __init__(self, song: Song, *, xm_frames: bool = False) -> None:
        self.song: Any = song
        self.xm_frames = xm_frames
        self.fmt = song._effect_format
        self.middle = _MIDDLE_C.get(self.fmt, 60)
        self.known: dict[tuple[int, int], _Sound | None] = {}
        self.envelopes: dict[int, _Envelope | None] = {}
        self.instruments = {'xm': self._xm, 'it': self._it, 'mptm': self._it, 'imf': self._nested, 'mdl': self._nested,
                            'ams': self._nested, 'dbm': self._dbm, 'med': self._med,
                            'gt2': self._gt2}.get(self.fmt, self._sample)

    def get(self, instrument: int, note: int) -> _Sound | None:
        """The sound, or None when nothing plays."""
        key = (instrument, note)
        if key not in self.known:
            self.known[key] = self.instruments(instrument, note) if instrument > 0 else None
        return self.known[key]

    def _midi(self, note: int) -> int | None:
        midi = note - self.middle + 60
        return midi if 0 <= midi <= 127 else None

    @staticmethod
    def _name(note: int) -> str:
        from .song import Song
        return f"{Song.PERIOD_SEQ[note % 12]}{note // 12}"

    def _loops(self, kind: str, sample: Any) -> dict[str, Any]:
        """A sample's loop, given its type by name."""
        if kind == 'none':
            return {}
        frames = sample._frame_count()
        start, end = sample.repeat_point, min(sample.repeat_point + sample.repeat_len, frames)
        if not 0 <= start < end:
            return {}
        return {'loop': (start, end), 'pingpong': kind == 'pingpong'}

    def _sample(self, number: int, note: int) -> _Sound | None:
        """The formats whose cells name samples."""
        song = self.song
        if number > len(song.samples):
            return None
        sample = song.samples[number - 1]
        midi = self._midi(note)
        volume = float(min(64, sample.volume)) if self.fmt != 'ult' else sample.volume * 64 / 255
        if getattr(sample, 'is_adlib', False):
            return _Sound(number, number, midi, sample, _INF, 1.0, volume)
        frames = sample._frame_count()
        if not frames:
            return None
        if hasattr(song, '_played_rate'):
            rate = song._played_rate(sample, number) * 2 ** ((note - self.middle) / 12)
        else:
            try:
                rate = song._get_effective_sample_rate(sample, self._name(note))
            except ValueError:
                return None
        if rate <= 0:
            return None
        loops = self._loops(song.get_sample_loop_type(number), sample)
        if self.fmt == 'okt' and loops:
            loops['sustain'] = loops.pop('loop')              # (released by R)
        return _Sound(number, number, midi, sample, frames, rate, volume, wide=song._sample_is_16bit(sample),
                      **loops)

    def _gt2(self, number: int, note: int) -> _Sound | None:
        """Resolve the instrument key before applying the sample's rate and loop."""
        index, played, gain = self.song._resolve_sample(number, note)
        sound = self._sample(index, played) if index > 0 else None
        if sound is None:
            return None
        # The sample scales the entire voice. Only instrument gain initializes the slide level.
        volume = 64 * min(1.0, gain)
        if number not in self.envelopes:
            nodes = self.song._volume_nodes(number)
            self.envelopes[number] = _Envelope(nodes, None, None) if nodes else None
        envelope = self.envelopes[number]
        return sound._replace(instrument_idx=number, volume=volume, audible=sound.volume != 0, envelope=envelope)

    def _med(self, number: int, note: int) -> _Sound | None:
        song = self.song
        if number > len(song.samples):
            return None
        sample = song.samples[number - 1]
        volume = float(min(64, sample.volume))
        shifted = note + sample.transpose + song.play_transpose
        midi = self._midi(shifted)
        frames = sample._frame_count()
        if not frames:
            if sample.midi_channel or sample.is_opaque:
                return _Sound(number, None, midi, sample, _INF, 1.0, volume)
            return None
        loops = self._loops(song.get_sample_loop_type(number), sample)
        rate = float(song._get_effective_sample_rate(sample, self._name(note)))
        octaves = _IFF_OCTAVES.get(sample.instrument_type & 0x0F, 0) if sample.instrument_type > 0 else 0
        if octaves:
            # One recording per octave, each half as long as the one before it: high notes play the short ones.
            octave = min(max(shifted // 12 - 4, 0), 7)
            part = _IFF_PARTS[octaves][octave]
            unit = frames // ((1 << octaves) - 1)
            if not unit:
                return None
            frames = unit << part
            rate *= 2.0 ** _IFF_SHIFTS[octaves][octave]
            loops = {}
            if sample.repeat_len > 2:
                start = sample.repeat_point << part
                end = min(start + (sample.repeat_len << part), frames)
                loops = {'loop': (start, end)} if start < end else {}
        elif not sample.midi_channel:
            top = 84 if song.version < 2 or not song.flags2 & 0x80 else 96     # higher notes play octaves lower
            if shifted >= top:
                down = (shifted - top) // 12 + 1
                rate /= 2 ** down
                midi = self._midi(shifted - 12 * down)
        envelope = None
        if sample.hold:
            level = max(1, 64 // sample.decay) if sample.decay else 1
            envelope = _Envelope([(0, 64), (sample.hold - 1, 64), (sample.hold - 1 + level, 0)]
                                 if sample.hold > 1 else [(0, 64), (level, 0)], None, None)
        return _Sound(number, number, midi, sample, frames, rate, volume, envelope=envelope, **loops)

    def _envelope(self, source: Any, sustain: tuple[int, int] | None, nodes: list[tuple[int, int]] | None = None,
                  loop: tuple[int, int] | None = None) -> _Envelope | None:
        key = id(source)
        if key not in self.envelopes:
            points = source.nodes if nodes is None else nodes
            usable = points and all(a[0] < b[0] for a, b in zip(points, points[1:])) and points[0][0] >= 0
            self.envelopes[key] = _Envelope(list(points), loop, sustain) if usable else None
        return self.envelopes[key]

    def _xm(self, number: int, note: int) -> _Sound | None:
        song = self.song
        if number > len(song.instruments):
            return None
        inst = song.instruments[number - 1]
        index = note - 12                        # the map starts at C-1
        if not inst.samples or not 0 <= index < len(inst.sample_map):
            return None
        local = inst.sample_map[index]
        if not 0 <= local < len(inst.samples):
            return None
        sample = inst.samples[local]
        # XM note events have always counted individual PCM values, including both
        # stereo planes. Keep that clock for offsets, loops and ends while the
        # waveform API and sample durations count simultaneous frames.
        planes = 1 if self.xm_frames else sample.n_channels
        frames = sample._frame_count() * planes
        shifted = note + sample.relative_note
        if not frames or not 11 <= shifted <= 130:
            return None                         # (FastTracker's range)
        envelope = None
        if inst.volume_type & 1:
            kind, points = inst.volume_type, [(p.frame, p.value) for p in inst.volume_envelope]
            envelope = self._envelope(inst.volume_envelope,
                                      (inst.volume_sustain_point,) * 2 if kind & 2 else None, points,
                                      (inst.volume_loop_start, inst.volume_loop_end) if kind & 4 else None)
        width = 2 if sample.is_16bit else 1
        start_bytes, length_bytes = sample._loop_byte_fields()
        stride = width * (sample.n_channels if self.xm_frames else 1)
        start = start_bytes // stride
        end = min(frames, start + length_bytes // stride)
        loop = (start, end) if sample.loop_type and 0 <= start < end else None
        rate = 8363 * 2 ** ((shifted - 60 + sample.finetune / 128) / 12)
        return _Sound(number, local + 1, self._midi(shifted), sample, frames, rate, float(min(64, sample.volume)),
                      envelope=envelope, fadeout=inst.volume_fadeout * 2, instrument=inst, wide=sample.is_16bit,
                      loop=loop, pingpong=sample.loop_type == sample.LOOP_PINGPONG)

    def _it(self, number: int, note: int) -> _Sound | None:
        song = self.song
        inst = None
        played, sample_idx = note, number
        if song.uses_instruments:
            if number > len(song.instruments):
                return None
            inst = song.instruments[number - 1]
            if not 0 <= note < len(inst.keyboard):
                return None
            played, sample_idx = inst.keyboard[note]
        midi = self._midi(played)
        envelope, fadeout = None, 0
        if inst is not None:
            env = inst.volume_envelope
            if env.enabled:
                envelope = self._envelope(env, (env.sustain_start, env.sustain_end) if env.sustain_loop else None, None,
                                          (env.loop_start, env.loop_end) if env.loop else None)
            fadeout = inst.fadeout * 64
        sample = song.samples[sample_idx - 1] if 0 < sample_idx <= len(song.samples) else None
        frames = sample._frame_count() if sample is not None else 0
        if sample is None or not frames:
            if sample is not None and sample.opl_patch is not None:
                return _Sound(number, sample_idx, midi, sample, _INF, 1.0, float(min(64, sample.volume)),
                              envelope=envelope, fadeout=fadeout, instrument=inst)
            if inst is not None and 1 <= inst.midi_channel <= 17:
                return _Sound(number, None, midi, inst, _INF, 1.0, 64.0, envelope=envelope, fadeout=fadeout,
                              instrument=inst)
            return None
        rate = (8363 if sample.c5speed <= 0 else max(256, sample.c5speed)) * 2 ** ((played - 60) / 12)
        loops = self._loops(song.get_sample_loop_type(sample_idx), sample)
        start, end = sample.sustain_loop_start, min(sample.sustain_loop_start + sample.sustain_loop_len, frames)
        if sample.sustain_loop_type and 0 <= start < end:
            loops['sustain'] = (start, end)
            loops['pingpong'] = loops.get('pingpong', False) or sample.sustain_loop_type == 2
        return _Sound(number, sample_idx, midi, sample, frames, rate, float(min(64, sample.volume)),
                      audible=sample.global_volume > 0 and (inst is None or inst.global_volume > 0),
                      envelope=envelope, fadeout=fadeout, instrument=inst, **loops)

    def _nested(self, number: int, note: int) -> _Sound | None:
        """IMF, MDL and AMS: samples in instruments, chosen by note."""
        song, fmt = self.song, self.fmt
        if number > len(song.instruments):
            return None
        inst = song.instruments[number - 1]
        local = song._mapped_sample(inst, self._name(note))
        if local is None:
            return None
        sample = inst.samples[local]
        frames = sample._frame_count()
        if not frames:
            return None
        shifted, volume = note, float(sample.volume)
        source: Any = None
        sustain = loop = None
        if fmt == 'ams':
            shifted += sample.relative_note
            finetune = sample.finetune - 16 if sample.finetune & 8 else sample.finetune
            rate = (sample.rate or 8363) * 2 ** ((shifted - self.middle + finetune / 8) / 12)
            volume = volume * 64 / 127
            source, fadeout = inst.volume_envelope, inst.fadeout * 2
            if source.break_loop and source.loop and not source.sustain:
                sustain = (source.loop_start, source.loop_end)
            elif source.loop:
                loop = (source.loop_start, source.loop_end)
        elif fmt == 'mdl':
            rate = sample.rate * 2 ** ((note - self.middle) / 12)
            volume = volume * 64 / 255
            fadeout = (sample.fadeout + 1) // 2 * 2
            if sample.volume_envelope_enabled:
                source = song.volume_envelopes.get(sample.volume_envelope)
            if source is not None and source.loop:
                loop = (source.loop_start, source.loop_end)
        else:
            rate = sample.c5speed * 2 ** ((note - self.middle) / 12)
            source, fadeout = inst.volume_envelope, inst.fadeout * 2
            if source.loop:
                loop = (source.loop_start, source.loop_end)
            if not source.enabled and not fadeout:
                fadeout = _FULL_FADE
        if rate <= 0:
            return None
        envelope = None
        if source is not None and (fmt == 'mdl' or source.enabled):
            if source.sustain:
                sustain = (source.sustain_point,) * 2
            envelope = self._envelope(source, sustain, None, loop)
        return _Sound(number, local + 1, self._midi(shifted), sample, frames, rate,
                      None if fmt == 'mdl' and not sample.use_volume else min(64.0, volume), envelope=envelope,
                      fadeout=fadeout, instrument=inst, wide=sample.is_16bit,
                      **self._loops(song.get_sample_loop_type(number, local + 1), sample))

    def _dbm(self, number: int, note: int) -> _Sound | None:
        song = self.song
        if number > len(song.instruments):
            return None
        inst = song.instruments[number - 1]
        sample = inst.sample
        frames, rate = sample._frame_count(), song._played_rate(sample) * 2 ** ((note - self.middle) / 12)
        if not frames or rate <= 0:
            return None
        env, envelope = inst.volume_envelope, None
        if env is not None and env.enabled:
            points = [point for point, on in ((env.sustain_point, env.sustain),
                                              (env.sustain2_point, env.sustain2)) if on]
            envelope = self._envelope(env, (min(points),) * 2 if points else None, None,
                                      (env.loop_start, env.loop_end) if env.loop else None)
        return _Sound(number, number, self._midi(note), sample, frames, rate, float(min(64, sample.volume)),
                      envelope=envelope, fadeout=0 if envelope is not None else _FULL_FADE, instrument=inst,
                      wide=sample.is_16bit, **self._loops(song.get_sample_loop_type(number), sample))


# Playing --------------------------------------------------------------------------------------------------------

class _Player:
    """Plays the rows of a song, and hands out its notes once they have ended."""

    def __init__(self, song: Song, *, sounds: _Sounds | None = None) -> None:
        self.song: Any = song
        self.reader = _Reader(song)
        self.sounds = sounds if sounds is not None else _Sounds(song)
        self.fmt = self.reader.fmt
        self.family = self.reader.family
        self.instrument_mode = self.fmt in ('xm', 'imf', 'mdl', 'ams', 'dbm') or bool(
            getattr(song, 'uses_instruments', False))
        self.actions = self.fmt in ('it', 'mptm') and self.instrument_mode       # New Note Actions
        enabled = getattr(song, 'is_channel_enabled', None)
        self.channels = [_Channel() if enabled is None or enabled(channel) else None
                         for channel in range(song.n_channels)]
        self.split: dict[int, int] = {}           # Oktalyzer: each half of a split channel, and the other
        if self.fmt == 'okt':
            channel = 0
            for split in getattr(song, 'channel_split'):
                if split:
                    self.split.update({channel: channel + 1, channel + 1: channel})
                channel += 2 if split else 1
            for index in self.split:
                if index < len(self.channels):
                    self._channel(index).volume = 64.0
        self.gxx = bool(getattr(song, 'uses_compatible_gxx', False))
        self.old_effects = bool(getattr(song, 'uses_old_effects', False)) or self.fmt in ('dbm', 'ams')
        flags = getattr(song, 'flags', 0)
        # Whether volume slides play on a row's first tick too.
        self.fast_slides = self.fmt == 'med' and not flags & 0x20 or self.fmt == 's3m' and bool(
            flags & 0x40 or getattr(song, 'tracker_version', 0) == 0x1300)
        self.pt = self.fmt == 'mod' and song.n_channels == 4
        self.tick_base = self.tick_now = 0        # ticks played before this row, and the tick playing
        self.room = _VOICES - song.n_channels      # IT, MPTM: background voices at most
        self.quiet: list[tuple[float, int, _Voice]] = []    # background voices not played every tick, quietest first
        self.pending: list[_Voice] = []           # every voice not handed out yet, by onset
        self.struck: list[_Voice] = []            # this row's
        self.restarted: set[int] = set()         # channels whose sample restarted during a glide
        self.gliding: set[int] = set()           # channels given a different pitch target this row
        self.skipped: set[int] = set()           # delayed past this row or suppressed by the keyboard
        self.played: Any = None
        self.serial = 0

    def _channel(self, index: int) -> _Channel:
        channel = self.channels[index]
        assert channel is not None
        return channel

    # Handing out -------------------------------------------------------------------------------------------------

    def events(self, max_steps: int, sequence: int | None, start_order: int | None) -> Iterator[NoteEvent]:
        trace = PlaybackTrace(ticks=True)
        end = 0.0
        # (at the end of the order list, playback goes on at the restart position as a jump does: the channels
        # keep sounding and remember what they did)
        for played in self.song._simulate(max_steps, sequence=sequence, start_order=start_order, trace=trace):
            end = played.end
            assert trace.ticks is not None
            struck = self.play_row(played, trace.ticks)
            if struck:
                struck.sort(key=lambda voice: (voice.start, voice.channel, voice.serial))
                self.pending.extend(struck)
            yield from self._ready()
        if end:
            self._stop_all(end)
        yield from self._ready()

    def play_row(self, played: PlayedRow | PlaybackRowView, ticks: RowTicks) -> list[_Voice]:
        """Advance the voices of a caller's playback walk, returning just this row's attacks."""
        self.played = played
        if self.struck:
            self.struck = []
        self.restarted.clear()
        self.gliding.clear()
        self.skipped.clear()
        self._row(ticks)
        self.tick_base += len(ticks.times) - 1
        return self.struck

    def _stop_all(self, time: float) -> None:
        for channel in self.channels:
            if channel is not None:
                for voice in [*channel.background, *([channel.voice] if channel.voice else [])]:
                    self._end(voice, time, 'song_end')
                channel.voice, channel.background = None, []
                self._refresh(channel)

    def _ready(self) -> Iterator[NoteEvent]:
        """The notes at the head of the queue that have ended (a note still sounding holds back those after it)."""
        done = 0
        for voice in self.pending:
            if voice.end is None:
                break
            done += 1
            if voice.reason:
                played, sound = voice.played, voice.sound
                assert isinstance(played, PlayedRow)  # events() walks the stored orders
                yield NoteEvent(voice.channel, voice.start, voice.end, voice.cell, sound.midi_note,
                                sound.instrument_idx, sound.sample_idx, round(voice.volume), voice.reason,
                                played.order_idx, played.pattern_idx, played.row, played.sequence_idx)
        if done:
            del self.pending[:done]

    # A voice's life ----------------------------------------------------------------------------------------------

    def _end(self, voice: _Voice, time: float, reason: str) -> None:
        if voice.end is not None:
            return
        if voice.ends < time:
            time, reason = voice.ends, 'sample_end'
        if voice.silent_at is not None and voice.silent_at <= time:
            time, reason = voice.silent_at, voice.silent_why
        voice.end = max(time, voice.start)
        # ('': never heard, no event; nor is a note silenced or replaced on the tick it starts)
        voice.reason = reason if voice.heard and voice.sound.audible and voice.end > voice.start else ''

    def _expire(self, channel: _Channel, time: float) -> None:
        """Let go of the voices whose sample has ended by ``time``."""
        voice = channel.voice
        if voice is not None and (voice.end is not None or voice.ends <= time):
            self._end(voice, voice.ends, 'sample_end')
            channel.voice = None
        if channel.next_end <= time:
            for other in channel.background:
                if other.end is None and other.ends <= time:
                    self._end(other, other.ends, 'sample_end')
            self._refresh(channel)

    def _refresh(self, channel: _Channel) -> None:
        """Take the ended voices out of the channel's background, and note what the others need."""
        channel.background = [voice for voice in channel.background if voice.end is None]
        for voice in channel.ticks:
            if voice.end is None and not voice.ticking:
                self._park(voice)
        channel.ticks = [voice for voice in channel.background if voice.ticking]
        channel.next_end = min((voice.ends for voice in channel.background), default=_INF)

    def _hear(self, voice: _Voice, time: float, why: str = 'volume_zero') -> None:
        """Note whether the voice can be heard, after its volume or envelope changed."""
        if voice.level < 0.25 or voice.env_zero or voice.faded:
            if voice.silent_at is None:
                voice.silent_at, voice.silent_why = time, why
        else:
            voice.silent_at = None
            voice.heard = True

    def _unfade(self, voice: _Voice, time: float) -> None:
        """XM: the fade-out starts over, and a note it had silenced is heard again."""
        if voice.faded:
            voice.faded = False
            voice.env_zero = False
            self._hear(voice, time)

    def _set_volume(self, channel: _Channel, volume: float, time: float, why: str = 'volume_zero') -> None:
        channel.volume = min(64.0, max(0.0, volume))
        if channel.voice is not None:
            channel.voice.level = channel.volume
            self._hear(channel.voice, time, why)

    def _thaw(self, voice: _Voice) -> None:
        """Where a voice held in its envelope's sustain loop is now in the envelope (it was left alone meanwhile)."""
        if voice.frozen is not None:
            tick, position = voice.frozen
            envelope = voice.sound.envelope
            assert envelope is not None and envelope.sustain is not None
            start, end = envelope.sustain
            voice.env_at = start + (position - start + self.tick_now - tick) % (end - start + 1)
            voice.frozen = None

    def _release(self, voice: _Voice, time: float, why: str = 'note_off') -> None:
        """Key-off: the sustain loops are left, and the note fades if its instrument says so."""
        self._thaw(voice)
        sound = voice.sound
        if not voice.released:
            if sound.sustain is not None:
                voice.advance(time)
            voice.released = True
            voice.schedule()
        voice.why = why
        if sound.instrument is not None:
            if sound.envelope is None:
                voice.fading = True
            elif sound.fadeout and (sound.envelope.loop is not None or self.fmt in ('xm', 'mdl')):
                voice.fading = True

    def _play_tick(self, channel: _Channel, voice: _Voice, time: float) -> None:
        """A tick of the voice's envelope and fade-out."""
        sound = voice.sound
        if voice.fading and sound.fadeout:
            voice.fade -= sound.fadeout
            if voice.fade < _SILENT_FADE:
                if self.fmt == 'xm':                # the sample runs on unheard: an instrument number brings it back
                    voice.fade, voice.fading, voice.faded = 0, False, True
                    self._hear(voice, time, voice.why)
                    return
                self._end(voice, time, voice.why)
                return
        envelope = sound.envelope
        if envelope is None:
            return
        self._thaw(voice)
        position, last = voice.env_at, len(envelope.levels) - 1
        zero = envelope.levels[min(position, last)] < _SILENT_LEVEL
        if zero != voice.env_zero:
            voice.env_zero = zero
            self._hear(voice, time, voice.why if voice.released or voice.fading else 'volume_zero')
        position += 1
        sustain, loop = envelope.sustain, envelope.loop
        if sustain is not None and not voice.released:
            if position > sustain[1] and position - 1 <= sustain[1]:
                position = sustain[0]
            elif self.family == 'it' and position > sustain[1]:
                position = sustain[0]
        elif loop is not None and position >= loop[1] + (self.fmt != 'xm') and not (
                self.fmt == 'xm' and sustain is not None and sustain[1] == loop[1]):
            position = loop[0]
        elif position > last:
            position = last
            real_it = self.fmt in ('it', 'mptm')
            if real_it or (voice.released and self.fmt != 'mdl'):
                voice.fading = True
            if real_it and envelope.levels[last] < _SILENT_LEVEL:
                self._end(voice, time, voice.why if voice.released else 'volume_zero')
        voice.env_at = position
        if sustain is not None and not voice.released and not envelope.zeros and sustain[0] <= position <= sustain[1] \
                and not (voice.fading and sound.fadeout):
            voice.frozen = (self.tick_now + 1, position)      # (nothing heard changes until it is released)

    # Rows --------------------------------------------------------------------------------------------------------

    def _row(self, ticks: RowTicks) -> None:
        played, times = self.played, ticks.times
        cells: dict[int, _Cell] = {}
        pattern = self.song.patterns[played.pattern_idx]
        if self.fmt == 'med':
            self.reader.wide = self.song._is_vol7bit(pattern)
        for index, stored in row_cells(pattern, played.row):
            if index < len(self.channels):
                cell = self.reader.read(stored)
                if cell is not None:
                    cells[index] = cell
        if self.split:
            self._share_volumes(cells)
        for index, channel in enumerate(self.channels):
            if channel is None:
                continue
            cell = cells.get(index)
            voice = channel.voice
            if cell is not None or channel.auto is not None or channel.ticks or channel.next_end <= times[-1] or (
                    voice is not None and (voice.ticking or voice.ends <= times[-1])):
                self._play_channel(index, channel, cell, ticks)

    def _share_volumes(self, cells: dict[int, _Cell]) -> None:
        """Oktalyzer: the two halves of a split channel have one volume, which a ``V`` in either sets."""
        for index, cell in list(cells.items()):
            if index in self.split and (cell.volume is not None or cell.slides):
                other = cells.get(self.split[index])
                if other is None or (other.volume is None and not other.slides):
                    shared = _Cell()
                    if other is not None:
                        for name in _Cell.__slots__:
                            setattr(shared, name, getattr(other, name))
                    shared.volume, shared.slides = cell.volume, cell.slides
                    shared.ticks = shared.ticks or bool(cell.slides)
                    cells[self.split[index]] = shared

    def _play_channel(self, index: int, channel: _Channel, cell: _Cell | None, ticks: RowTicks) -> None:
        times, per_repeat = ticks.times, ticks.ticks_per_repeat
        n_ticks = len(times) - 1
        self.tick_now = self.tick_base
        self._expire(channel, times[0])
        start = 0
        if cell is not None and cell.delay is not None:
            start = cell.delay
            if self.fmt in ('it', 'mptm'):
                start = max(start, 1)
            if self.fmt == 's3m' and not start:
                cell = None
            elif start and start >= per_repeat and self.family in ('it', 'xm'):
                self.skipped.add(index)
                if cell.instrument and self.family == 'it' and self.fmt != 'mptm':
                    channel.instrument = cell.instrument
                cell = None
            elif start and self.pt and cell.instrument and channel.voice is not None:
                sound = self.sounds.get(cell.instrument, channel.voice.note)
                if sound is not None and sound.volume is not None:
                    self._set_volume(channel, sound.volume, times[0])
        if cell is not None and self._ignored(channel, cell):
            self.skipped.add(index)
            cell = None
        if channel.auto is not None and cell is not None and (
                cell.volume is not None or cell.slides or cell.auto is not None):
            channel.auto = None
        if cell is not None and cell.auto is not None:
            channel.auto = cell.auto or None
        if cell is not None and not start:
            self._trigger(index, channel, cell, times[0], False)
        fine_at = start if self.fmt in ('it', 'mptm') else 0
        busy = (cell is not None and cell.ticks)
        for tick in range(n_ticks):
            time, sub = times[tick], tick % per_repeat
            self.tick_now = self.tick_base + tick
            if tick:
                if not (busy or channel.ticks or (channel.voice is not None and channel.voice.ticking)):
                    break
                self._expire(channel, time)
            if cell is not None:
                if start and (tick == start or sub == start):
                    self._trigger(index, channel, cell, time, True)
                if cell.ticks:
                    self._commands(index, channel, cell, time, tick, sub, sub == fine_at, start)
                elif not tick and (cell.cut is not None or cell.key_off is not None):
                    self._commands(index, channel, cell, time, tick, sub, True, start)
            if channel.auto is not None and not sub:
                self._set_volume(channel, channel.volume + channel.auto, time)
            voice = channel.voice
            if voice is not None and voice.end is None and voice.ticking:
                self._play_tick(channel, voice, time)
            for voice in channel.ticks:
                if voice.end is None:
                    self._play_tick(channel, voice, time)
            if channel.voice is not None and channel.voice.end is not None:
                channel.voice = None
            if channel.ticks and any(voice.end is not None or not voice.ticking for voice in channel.ticks):
                self._refresh(channel)

    def _ignored(self, channel: _Channel, cell: _Cell) -> bool:
        """IT: a cell whose instrument maps its note to no sample plays nothing, effects included."""
        song = self.song
        if self.fmt not in ('it', 'mptm') or not cell.instrument or not song.uses_instruments \
                or not song._ignores_unmapped_cells() or cell.instrument > len(song.instruments):
            return False
        note = cell.note if cell.note is not None else (channel.note if not cell.off else None)
        instrument = song.instruments[cell.instrument - 1]
        if note is None or note >= len(instrument.keyboard) or instrument.keyboard[note][1] \
                or 1 <= instrument.midi_channel <= 17:
            return False
        channel.note, channel.instrument = note, cell.instrument
        if cell.note is not None:
            channel.cell = cell
        return True

    def _commands(self, index: int, channel: _Channel, cell: _Cell, time: float, tick: int, sub: int, first: bool,
                  start: int) -> None:
        """What the cell's commands do on this tick (its note aside)."""
        for when, step, memory in cell.slides:
            if when == 'again':
                kind = 'fine' if memory.startswith('fine') else 'tick'
                step = channel.memory.get(memory, 0)
                if memory in ('slide',):
                    kind = channel.memory.get('slide kind', 'tick')     # type: ignore[assignment]
            else:
                kind = when
                if memory == 'column':
                    step = step or math.copysign(channel.memory.get('column', 0), step)
                    if not step:
                        step = channel.memory.get('column', 0)
                    channel.memory['column'] = abs(step)
                elif memory and first:
                    channel.memory[memory] = step
                    if memory == 'slide':
                        channel.memory['slide kind'] = kind            # type: ignore[assignment]
            if kind == 'all' or (kind == 'fine') == first or (kind == 'tick' and first and self.fast_slides) \
                    or (kind == 'tick' and self.fmt == 'dbm' and self.played.speed == 1):
                if step and not (kind == 'tick' and first and not self.fast_slides and self.fmt != 'dbm'):
                    self._set_volume(channel, channel.volume + step, time)
        if cell.retrigger is not None:
            self._retrigger(index, channel, cell, time, tick, sub)
        if cell.cut is not None and tick == cell.cut or cell.cut_after is not None and tick == start + cell.cut_after:
            porta = self.fmt in ('it', 'mptm') and cell.portamento and cell.note is not None
            if not porta:
                self._cut(channel, time)
        if cell.key_off is not None and tick == cell.key_off and channel.voice is not None:
            self._release(channel.voice, time)

    def _cut(self, channel: _Channel, time: float) -> None:
        """A note cut: the sample stops, or in some formats plays on at volume 0."""
        if self.family in ('mod', 'xm') or self.fmt in ('mdl', 'mtm'):
            self._set_volume(channel, 0, time, 'note_cut')
        elif channel.voice is not None:
            self._end(channel.voice, time, 'note_cut')
            channel.voice = None
            channel.counter, channel.cut = 0, True

    def _retrigger(self, index: int, channel: _Channel, cell: _Cell, time: float, tick: int, sub: int) -> None:
        assert cell.retrigger is not None
        kind, every, change = cell.retrigger
        if kind == 'again':
            # (none yet: every tick, in the formats that count down or up)
            first = ('s3m' if self.fmt == 's3m' else 'count' if self.family == 'it' else '', 0, 0)
            kind, every, change = channel.memory.get('retrigger', first)    # type: ignore[misc]
        elif kind in ('count', 's3m', 'multi'):
            if kind == 'multi' and 'retrigger' in channel.memory:           # each half has its own memory
                before: Any = channel.memory['retrigger']
                every, change = every or before[1], change or before[2]
            channel.memory['retrigger'] = (kind, every, change)            # type: ignore[assignment]
        fire = False
        if kind == 'row':
            fire = bool(every) and not sub % every and (sub > 0 or cell.note is None)
        elif kind == 'once':
            fire = tick == every
        elif kind == 'every':
            fire = (tick == 0 if cell.note is None or self.fmt == 'xm' else False) if not every else \
                bool(tick) and not tick % every
        elif kind == 'count':
            if not tick and cell.note is not None:
                channel.counter = every
            else:
                channel.counter -= 1
                if channel.counter <= 0:
                    channel.counter, fire = every, True
        elif kind == 's3m':
            fire = channel.counter > 0 and not channel.counter % (every or 1)
            channel.counter += 1
        elif kind == 'multi':
            if not tick and cell.instrument and not cell.off:
                channel.counter = 1
            if not tick and cell.volume:
                return
            fire = channel.counter >= every and (tick > 0 or cell.note is None)
            if fire:
                channel.counter = 0
            channel.counter += 1
        if not fire:
            return
        voice = channel.voice
        if voice is None and (self.family == 'it' or channel.cut):
            return                           # a sample that has ended is not played again (but in S3M); nor a cut note
        if channel.sound is None or channel.note is None or channel.cell is None:
            return
        volume = channel.volume
        if change and not (kind == 'multi' and cell.volume is not None):
            volume = min(64.0, max(0.0, volume * _RETRIGGER_FACTORS[change] if change in _RETRIGGER_FACTORS else
                                   volume + _RETRIGGER_STEPS.get(change, 0)))
        channel.volume = volume
        new = self._strike(index, channel, channel.cell, channel.note, channel.sound, time, True)
        if voice is not None and kind not in ('every',):
            self._thaw(voice)
            new.env_at, new.released, new.fading, new.fade = voice.env_at, voice.released, voice.fading, voice.fade
            new.env_zero, new.why = voice.env_zero, voice.why
            new.schedule()
        self._settle(channel, time)

    # Notes -------------------------------------------------------------------------------------------------------

    def _strike(self, index: int, channel: _Channel, cell: _Cell, note: int, sound: _Sound, time: float,
                again: bool = False) -> _Voice:
        """Start a note on the channel (what it sounded has been dealt with, or is cut here); ``again``: a retrigger."""
        channel.cut = False
        if not again and self.fmt == 's3m':
            channel.counter = 0                  # S3M: a note restarts the retrigger count, which runs on across rows
        if channel.voice is not None:
            self._end(channel.voice, time, 'retrigger')
        self.serial += 1
        voice = channel.voice = _Voice(index, time, self.serial, cell, note, sound, self.played)
        voice.schedule()
        channel.sound = sound
        self.struck.append(voice)
        return voice

    def _settle(self, channel: _Channel, time: float) -> None:
        """A note just struck: note its volume, and whether it is heard."""
        voice = channel.voice
        if voice is not None:
            voice.level = voice.volume = channel.volume
            self._hear(voice, time)

    def _trigger(self, index: int, channel: _Channel, cell: _Cell, time: float, delayed: bool) -> None:
        """Play the cell's note, instrument and volume."""
        family, fmt = self.family, self.fmt
        voice, note, number = channel.voice, cell.note, cell.instrument
        pitch_cell = cell
        portamento = cell.portamento and note is not None and not (family == 'xm' and delayed)
        struck = None
        if cell.action is not None:
            self._past_notes(channel, cell.action, time)
        if cell.stop:
            if voice is not None:
                self._end(voice, time, 'note_cut')
                voice = channel.voice = None
        if fmt == 'xm':
            if cell.key_off == 0:
                note, number, portamento = None, 0, False
            elif delayed and note is None and not cell.off:
                # Recall the pitch, but apply this row's volume and commands.
                note, pitch_cell = channel.note, channel.cell or cell
            elif delayed and cell.off and (number or cell.volume is not None or (
                    voice is not None and voice.sound.envelope is not None)):
                if voice is not None:
                    voice.env_at, voice.fading, voice.fade, voice.frozen = 0, False, _FULL_FADE, None
                    self._unfade(voice, time)
                    if voice.sound.volume is not None:
                        self._set_volume(channel, voice.sound.volume, time)
                return
        valid = True
        if number:
            if fmt in ('it', 'mptm') and self.instrument_mode and number > len(self.song.instruments):
                channel.instrument, valid = number, False
            else:
                channel.instrument = number
            if fmt in ('mod', 'med', 's3m'):
                channel.note_offset = 0
        if cell.off:
            self._note_off(channel, cell, time)
        elif note is not None and valid:
            sound = self.sounds.get(channel.instrument, note)
            if fmt == 'okt' and sound is not None:
                sound = self._okt_sound(index, sound)
            if portamento and voice is None:
                if fmt == 'xm' or fmt == 'med' or (fmt == 's3m' and channel.sound is not None):
                    portamento, sound = False, None
                    note = None
                else:
                    portamento = False
            if note is None:
                pass
            elif portamento and voice is not None:
                if sound is None and number and fmt in ('it', 'mptm'):      # towards an empty sample
                    self._end(voice, time, 'note_cut')
                    voice = channel.voice = None
                    note = None
                elif fmt in ('it', 'mptm') and sound is not None and sound.key is not voice.sound.key and number:
                    if self.gxx:
                        voice.position, voice.at = 0.0, time
                        self.restarted.add(index)
                    else:
                        portamento = False
                if portamento and voice is not None and note is not None:
                    self._glide(channel, voice, sound, note, time, bool(number))
            if note is not None and not portamento:
                channel.note, channel.cell = note, pitch_cell
                if sound is None:
                    if fmt in ('it', 'mptm') and self.instrument_mode and not number:
                        pass                          # an unmapped note is not played
                    elif voice is not None:
                        self._end(voice, time, 'retrigger')
                        channel.voice = None
                    channel.sound = None
                else:
                    if voice is not None and self.actions and sound.instrument is not None:
                        self._new_note_action(channel, voice, sound, note, time)
                    if (number or channel.sound is None or self._reloads(channel, sound)) and sound.volume is not None:
                        channel.volume = sound.volume
                    struck = self._strike(index, channel, pitch_cell, note, sound, time)
                    channel.action = None
                    if channel.note_offset and not number and cell.offset is None:
                        self._seek(channel, struck, channel.note_offset)
            elif note is not None:
                channel.note = note
        elif number and valid:
            struck = self._instrument_alone(index, channel, cell, number, time)
        # The volume the cell sets, and where in the sample it starts.
        if cell.volume is not None:
            self._set_volume(channel, cell.volume, time, 'note_cut' if cell.period == 'stp' else 'volume_zero')
        elif cell.volume_step is not None and channel.sound is not None and number:
            self._set_volume(channel, (channel.sound.volume or 0) + cell.volume_step, time)
        if cell.offset is not None or cell.high_offset is not None:
            self._offset(channel, cell, struck, time)
        if cell.clip is not None and struck is not None and cell.clip[1] == 1:
            self._play_loop(struck, cell.clip[0])
        if struck is not None and channel.voice is struck:
            self._settle(channel, time)

    def _okt_sound(self, index: int, sound: _Sound) -> _Sound | None:
        """Oktalyzer: a sample plays on split channels, unsplit ones or both; split ones have a volume of their own."""
        kind, split = getattr(sound.key, 'sample_type', 2), index in self.split
        if kind == (1 if split else 0):
            return None
        if split:
            return sound._replace(volume=None, sustain=None if kind == 2 else sound.sustain)
        return sound

    def _reloads(self, channel: _Channel, sound: _Sound) -> bool:
        """Whether a note without an instrument number takes its sample's volume: it changes the sample."""
        return self.fmt in ('it', 'mptm') and channel.sound is not None and channel.sound.key is not sound.key

    def _glide(self, channel: _Channel, voice: _Voice, sound: _Sound | None, note: int, time: float,
               reload: bool) -> None:
        """Tone portamento: the note goes on, towards another pitch."""
        if sound is None:
            return
        voice.advance(time)
        same = sound.key is voice.sound.key
        rate = sound.rate if same else voice.sound.rate * 2 ** ((note - voice.note) / 12)
        if rate != voice.sound.rate:
            self.gliding.add(voice.channel)
        voice.sound = voice.sound._replace(rate=rate)
        voice.note = note
        voice.schedule()
        if reload:
            if self.fmt == 'xm' or self.fmt in ('it', 'mptm') and self.gxx:
                voice.env_at, voice.fading, voice.fade, voice.released, voice.frozen = 0, False, _FULL_FADE, False, None
                voice.schedule()
                self._unfade(voice, time)
            volume = voice.sound.volume if self.family == 'xm' else sound.volume
            if volume is not None:
                self._set_volume(channel, volume, time)

    def _instrument_alone(self, index: int, channel: _Channel, cell: _Cell, number: int, time: float) -> _Voice | None:
        """An instrument number without a note: its volume, and in some formats the last note again."""
        voice, note = channel.voice, channel.note
        if note is None:
            return None
        sound = self.sounds.get(number, note)
        if sound is None:
            return None
        before = voice.sound if voice is not None else channel.sound
        if self.family == 'it' and self.fmt not in ('mdl',):
            other = before is None or (before.instrument is not sound.instrument if self.instrument_mode
                                       else before.key is not sound.key)
            if other or voice is None:
                if sound.volume is not None:
                    channel.volume = sound.volume
                if voice is not None and self.actions:
                    self._new_note_action(channel, voice, sound, note, time)
                return self._strike(index, channel, channel.cell or cell, note, sound, time)
        if voice is None and (self.pt and sound.loop is not None or self.fmt in ('s3m', 'stm')):
            channel.volume = sound.volume or 0.0
            return self._strike(index, channel, channel.cell or cell, note, sound, time)
        if self.fmt == 'xm':
            if before is not None and before.volume is not None:
                self._set_volume(channel, before.volume, time)
            if voice is not None:
                voice.env_at, voice.fading, voice.fade, voice.released, voice.frozen = 0, False, _FULL_FADE, False, None
                voice.schedule()
                self._unfade(voice, time)
            return None
        if sound.volume is not None:
            self._set_volume(channel, sound.volume, time)
        if voice is not None and self.fmt == 'med':
            voice.env_at, voice.env_zero, voice.frozen = 0, False, None
            self._hear(voice, time)
        if voice is not None and sound.key is not voice.sound.key and self.fmt in ('s3m', 'stm'):
            voice.advance(time)                              # the new sample goes on where the old one was
            position = voice.position
            voice.sound = sound._replace(instrument_idx=voice.sound.instrument_idx, sample_idx=voice.sound.sample_idx,
                                         midi_note=voice.sound.midi_note)
            voice.position = position
            voice.schedule()
            if position > sound.frames:
                self._end(voice, time, 'sample_end')
                channel.voice = None
        return None

    def _note_off(self, channel: _Channel, cell: _Cell, time: float) -> None:
        voice = channel.voice
        if cell.instrument and voice is not None and self.fmt in ('it', 'mptm', 'xm'):
            sound = voice.sound
            if sound.volume is not None and cell.volume is None:
                self._set_volume(channel, sound.volume, time)
        if voice is None:
            if self.fmt == 'xm':
                channel.volume = 0.0
            return
        if cell.off == 'cut':
            self._end(voice, time, 'note_cut')
            channel.voice = None
        elif cell.off == 'fade':
            if self.instrument_mode:
                voice.fading = True
                voice.why = 'note_fade'
        elif self.fmt == 'xm' and voice.sound.envelope is None and not cell.instrument and cell.volume is None:
            self._set_volume(channel, 0, time, 'note_off')
            voice.released = voice.fading = True
            voice.why = 'note_off'
        else:
            self._release(voice, time)

    def _offset(self, channel: _Channel, cell: _Cell, struck: _Voice | None, time: float) -> None:
        if cell.high_offset is not None:
            channel.high_offset = cell.high_offset
            if cell.offset is None and self.fmt not in ('digi', 'dbm'):
                return
        if cell.offset:
            channel.offset = cell.offset
        frames = channel.offset + (channel.high_offset << 16)
        if self.fmt in ('dbm', 'digi'):
            channel.high_offset = 0
        if self.pt:
            channel.note_offset += frames
            frames = channel.note_offset
            channel.note_offset += channel.offset
        elif self.fmt in ('s3m', 'med'):
            channel.note_offset = frames
        voice = struck
        if voice is None and self.fmt in ('mtm', 'mdl') and cell.note is None:
            voice = channel.voice
            if voice is not None and frames >= voice.sound.frames:
                return
        if voice is not None:
            voice.at = time
            self._seek(channel, voice, frames)

    def _seek(self, channel: _Channel, voice: _Voice, frames: float) -> None:
        """Start the sample ``frames`` in."""
        sound, fmt = voice.sound, self.fmt
        if sound.frames == _INF:
            return
        if fmt in ('mdl', 'ptm') and sound.wide:
            frames = frames // 2
        region = voice.region()
        if region is not None and frames >= region[1] and fmt in ('s3m', 'mtm'):
            frames = region[0] + (frames - region[0]) % (region[1] - region[0])
        if frames >= (region[1] if region is not None else sound.frames):
            # Past the end (of the loop, in a looped sample).
            if fmt in ('xm', 's3m', 'mtm'):
                voice.end, voice.reason = voice.start, ''        # no note plays
                channel.voice = None
                return
            if fmt in ('it', 'mptm'):
                frames = sound.frames if self.old_effects else 0
            elif fmt in ('mod', 'dsym') or region is None and fmt in ('dbm', 'ams', 'ptm', 'ult') and sound.frames > 4:
                frames = region[0] if region is not None else sound.frames     # (silent: DBM, AMS, PTM and ULT
                #                                                                 play only the last two frames)
            else:
                frames = region[0] if region is not None else 0  # the sample from its start
        voice.position = float(frames)
        voice.schedule()

    @staticmethod
    def _play_loop(voice: _Voice, how: str) -> None:
        """Soundtracker Pro II: start at the sample's loop, playing only the loop or on past it, once or looped."""
        loop = voice.sound.loop
        if loop is None:
            return
        voice.position = float(loop[0])
        voice.looping = how in ('play_loop', 'start_loop_sequence')
        if how == 'play_loop_once':
            voice.sound = voice.sound._replace(frames=loop[1])
        voice.schedule()

    # New Note Actions --------------------------------------------------------------------------------------------

    def _new_note_action(self, channel: _Channel, voice: _Voice, sound: _Sound, note: int, time: float) -> None:
        """What becomes of the notes sounding when another is struck (Impulse Tracker instruments)."""
        for other in [voice, *channel.background]:
            instrument = other.sound.instrument
            if instrument is None or other.end is not None:
                continue
            check = instrument.duplicate_check_type
            same = instrument is sound.instrument and (
                check == 3 or (check == 2 and other.sound.key is sound.key) or (check == 1 and other.note == note))
            if check and same:
                action = instrument.duplicate_check_action
                if action == 0:
                    self._end(other, time, 'retrigger')
                elif action == 1:
                    self._release(other, time)
                else:
                    other.fading, other.why = True, 'note_fade'
        if voice.end is None:
            action = channel.action if channel.action is not None else voice.sound.instrument.new_note_action \
                if voice.sound.instrument is not None else 0
            if action == 0 or voice.level < 0.25 or not voice.sound.audible:
                self._end(voice, time, 'retrigger')
            else:
                if action == 2:
                    self._release(voice, time)
                elif action == 3:
                    voice.fading, voice.why = True, 'note_fade'
                if voice.fading and not voice.sound.fadeout and voice.fade <= 0:
                    self._end(voice, time, voice.why)
                if voice.end is None and self._make_room(voice, time):
                    voice.parked = True
                    channel.background.append(voice)
                    if not voice.ticking:
                        self._park(voice)
        channel.voice = None
        self._refresh(channel)

    def _park(self, voice: _Voice) -> None:
        # Duplicate cuts can keep making room without ever asking _make_room
        # to pop old voices. Bound the dead entries and the rows they retain.
        if len(self.quiet) > 2 * _VOICES:
            self.quiet = [item for item in self.quiet if item[2].end is None and not item[2].ticking]
            heapq.heapify(self.quiet)
        heapq.heappush(self.quiet, (voice.weight() / (2 if voice.region() else 1), voice.serial, voice))

    def _make_room(self, voice: _Voice, time: float) -> bool:
        """IT, MPTM: whether the voice can go on in the background, all voices in use counted. When all are, the
        quietest background voice stops (looped ones count half as loud; of equals, the oldest), if it is
        quieter than ``voice``; otherwise ``voice`` stops (False)."""
        if sum(len(channel.background) for channel in self.channels if channel is not None) < self.room:
            return True
        quiet = self.quiet
        while quiet and (quiet[0][2].end is not None or quiet[0][2].ticking):
            heapq.heappop(quiet)                    # (ended, or played every tick now: weighed below)
        best = quiet[0][:2] if quiet else (_INF, 0)
        victim = quiet[0][2] if quiet else None
        for channel in self.channels:
            for other in channel.ticks if channel is not None else ():
                if other.end is None:
                    weight = (other.weight() / (2 if other.region() else 1), other.serial)
                    if weight < best:
                        best, victim = weight, other
        if victim is None or best[0] >= voice.weight():
            self._end(voice, time, 'retrigger')
            return False
        self._end(victim, time, 'retrigger')
        owner = self.channels[victim.channel]
        if owner is not None:
            self._refresh(owner)
        return True

    def _past_notes(self, channel: _Channel, action: int, time: float) -> None:
        """``S7x``: what the notes in the background do, or what the sounding one will do."""
        if not self.instrument_mode:
            return
        if action <= 2:
            for voice in channel.background:
                if action == 0:
                    self._end(voice, time, 'note_cut')
                elif action == 1:
                    self._release(voice, time)
                else:
                    voice.fading, voice.why = True, 'note_fade'
            self._refresh(channel)
        elif action <= 6:
            channel.action = action - 3
        elif action in (7, 8) and channel.voice is not None:
            voice = channel.voice
            if action == 7:
                voice.sound, voice.env_zero = voice.sound._replace(envelope=None), False
                self._hear(voice, time)
