"""Scale a song's tempo, or the volume of a sample, instrument or channel (``Song.scale_tempo``, ``Song.scale_volume``).

Tempo: the starting tempo and every set-tempo command are multiplied (S3M/IT
tempo slides too), so every row lasts ``1 / factor`` as long; the rows played
do not change.

Volume, in MOD, XM and S3M: a note plays at its sample's default volume unless
a set-volume value overrides it (the volume column, or ``Cxx`` in MOD/XM).
Scaling a sample multiplies its default volume and every set-volume value that
applies to its notes; scaling a channel multiplies the set-volume values in
that channel and writes one where an instrument number resets the volume to a
default. In IT, the format's own volume controls are scaled instead: the
sample's or instrument's global volume, or the channel volume and its ``Mxx``
commands. Volume slides are scaled with the volumes they slide (their speed,
1-15 per tick, rounded and kept at least 1), so fades keep their shape;
tremolo is left as it is.
"""
from __future__ import annotations

import functools
import math
import operator
from collections.abc import Callable
from typing import Any

from ._song_util import _index

from .effects import _EXTRA_NAMES, _FINE_SLIDES_IN_COMMAND, EFFECT_CODES, decode_effect, format_named_effect

__all__: list[str] = []

_NON_TRIGGER = frozenset({'', 'off', 'cut', 'fade', 'stp', 'brk'})   # SoundFX stp / brk play no sample
_MAX_LISTED = 5


def check_factor(factor: Any, what: str, allow_zero: bool) -> float:
    """Validate a scale factor (a finite number, positive or, for volume, zero)."""
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) and not hasattr(factor, '__float__'):
        raise TypeError(f"Invalid {what} factor type {type(factor).__name__} (expected a number).")
    value = float(factor)
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"Invalid {what} factor {factor!r} (expected a number above 0{' or 0' if allow_zero else ''}).")
    return value


def scaled(value: float, factor: float) -> int:
    """``value * factor`` rounded to the nearest integer (halves up)."""
    return math.floor(value * factor + 0.5)


def _decode(effect: str, fmt: str):
    try:
        return decode_effect(effect, fmt)
    except ValueError:
        return None


_VOLUME_SLIDES = frozenset({'volume_slide', 'tone_portamento_volume_slide', 'vibrato_volume_slide',
                            'fine_volume_slide_up', 'fine_volume_slide_down'})


def scale_rate(rate: int, factor: float, top: int = 15) -> int:
    """A slide speed scaled: 0 (repeat the last) stays 0, others stay within 1..top."""
    rate, top = _index('slide speed', rate), _index('top', top)   # TypeError for a bool or a non-int
    return min(top, max(1, scaled(rate, factor))) if rate else 0


def scale_slide_arg(arg: int, factor: float, st3_style: bool, extended: bool = False) -> int:
    """Scale a slide's ``xy`` parameter (x up, y down).

    ``st3_style``: S3M/IT ``DxF`` / ``DFy`` are fine slides (``DFF`` is a fine
    slide up by 15, so a fine slide down stays below 15). ``extended``: MOD/XM
    ``EAx`` / ``EBx``, whose speed is the low nibble.
    """
    arg = _index('slide parameter', arg)   # TypeError for a bool or a non-int
    x, y = arg >> 4, arg & 0x0F
    if extended:
        return x << 4 | scale_rate(y, factor)
    if st3_style and y == 0x0F and x:
        return scale_rate(x, factor) << 4 | 0x0F
    if st3_style and x == 0x0F and y:
        return 0xF0 | scale_rate(y, factor, 14)
    return scale_rate(x, factor) << 4 | scale_rate(y, factor)


def _where(cells: list[tuple[int, int, int]]) -> str:
    shown = ", ".join(f"pattern {p} row {r} channel {c}" for p, r, c in cells[:_MAX_LISTED])
    return shown + (f" and {len(cells) - _MAX_LISTED} more" if len(cells) > _MAX_LISTED else "")


# Tempo ------------------------------------------------------------------------

_AMS_MODIFIER = 0x2D   # AMS commands 2D-3F replace the parameter of the command the cell plays so far
_TEMPO_NAMES = ('tempo', 'tempo_slide_up', 'tempo_slide_down')


@functools.cache
def _tempo_command_starts(fmt: str) -> frozenset[str]:
    """The first characters (upper case) of the effects that set or slide the tempo in ``fmt``.

    ``scale_tempo`` decodes only the effects starting with one of them.
    """
    codes = {**EFFECT_CODES[fmt], **_EXTRA_NAMES[fmt]}
    return frozenset(codes[name][0] for name in _TEMPO_NAMES if name in codes)


def _ams_modified_cell(note, columns) -> bool:
    """Whether an AMS cell holds a command (2D-3F) that changes the parameter of the command before it."""
    return any(len(text) == 4 and int(text[:2], 16) >= _AMS_MODIFIER
               for text in (getattr(note, attr) for attr in columns) if text)


def _scale_ams_modified_cell(note, columns, factor: float, lowest: int, where: str, edits: list, errors: list) -> None:
    """Scale the tempo an AMS cell with a parameter-changing command (2D-3F) plays.

    The cell's commands play in order into one effect slot. A command ranked at least as
    high as the slot's takes it, with its own parameter; a 2D-3F replaces the parameter of
    the command holding the slot. The slot's parameter is the last 2D-3F's after the
    command holding it (from 0x20 a tempo, below it a tempo slide by the low digit), or
    that command's own when no 2D-3F follows it (a 0Fxx after a 2D-3F takes the slot).
    """
    from .amssong import _played_effect, _slot_step
    attrs = [attr for attr in columns if getattr(note, attr)]
    commands = [(int(getattr(note, attr)[:2], 16), int(getattr(note, attr)[2:], 16)) for attr in attrs]
    kind, param = 'none', 0
    last = 0                  # the command giving the slot's parameter
    for idx, (code, value) in enumerate(commands):
        kind, param, took = _slot_step(kind, param, code, value)
        if took:
            last = idx
    if kind != 'tempo':
        return
    if param >= 0x20:
        new = scaled(param, factor)
        if not lowest <= new <= 255:
            errors.append(f"{where}: tempo {param} would become {new} (tempo commands take {lowest}-255)")
            return
    elif param & 0x0F:
        new = (param & 0xF0) | scale_rate(param & 0x0F, factor)
    else:
        return
    commands[last] = (commands[last][0], new)
    if _played_effect(commands) != ('tempo', new):
        errors.append(f"{where}: the tempo its commands set cannot be scaled")
        return
    edits.append((note, attrs[last], f"{commands[last][0]:02X}{new:02X}"))

def scale_tempo(song, factor: float) -> list[str]:
    """See ``Song.scale_tempo``."""
    factor = check_factor(factor, "tempo", allow_zero=False)
    fmt = song._effect_format
    song._check_tempo_scalable()
    notes: list[str] = []
    before = song.get_song_duration()
    edits: list[tuple[Any, str, str]] = []   # (note, effect column, new effect)
    edited = []                              # the patterns with edits
    errors: list[str] = []
    columns = song._EFFECT_COLUMNS
    lowest = song._MIN_TEMPO_COMMAND
    starts = _tempo_command_starts(fmt)
    for p_idx, pat in enumerate(song.patterns):
        n_edits = len(edits)
        # A pattern kept as stored cells is read from them (the others are empty), and stays so unless edited.
        for ch, row, note in pat._cells_by_channel():
            if fmt == 'ams' and _ams_modified_cell(note, columns):
                _scale_ams_modified_cell(note, columns, factor, lowest, f"pattern {p_idx} row {row} channel {ch}",
                                         edits, errors)
                continue
            for attr in columns:
                effect = getattr(note, attr)
                if not effect:
                    continue
                if isinstance(effect, str) and effect.strip()[:1].upper() not in starts:
                    continue    # not a tempo command: not decoded
                info = _decode(effect, fmt)
                if info is None or info.name not in _TEMPO_NAMES:
                    continue
                extension = song._tempo_extension_cells(pat, ch, row) if attr == 'effect' else []
                if extension:
                    # MPTM: ``Txx`` then ``#yy`` in the next row is the tempo 0xXXYY.
                    where = f"pattern {p_idx} row {row} channel {ch}"
                    value = (int(effect[1:3], 16) << 8) | int(extension[0].effect[1:3], 16)
                    new = scaled(value, factor)
                    if len(extension) > 1 or value < lowest:
                        errors.append(f"{where}: tempo {effect} with {len(extension)} parameter "
                                      "extension(s) cannot be scaled")
                    elif not lowest <= new <= song.MAX_TEMPO:
                        errors.append(f"{where}: tempo {value} would become {new} (tempo commands take "
                                      f"{lowest}-{song.MAX_TEMPO})")
                    elif new <= 255:
                        edits += [(note, attr, format_named_effect(fmt, 'tempo', new)), (extension[0], 'effect', '')]
                    else:
                        edits += [(note, attr, f"T{new >> 8:02X}"), (extension[0], 'effect', f"#{new & 0xFF:02X}")]
                    continue
                if info.name == 'tempo':
                    new = scaled(info.value, factor)
                    if not lowest <= new <= 255:
                        if len(columns) > 1 and not song._column_plays(note, ch, attr):
                            continue    # another column keeps it from playing (an AMS speed drops a tempo)
                        errors.append(f"pattern {p_idx} row {row} channel {ch}: tempo {info.value} would "
                                      f"become {new} (tempo commands take {lowest}-255)")
                        continue
                elif info.value:  # T00 repeats the last slide
                    new = min(15, max(1, scaled(info.value, factor)))
                else:
                    continue
                edits.append((note, attr, format_named_effect(fmt, info.name, new)))
        if len(edits) > n_edits:
            edited.append(pat)
    initial = song._scaled_initial_tempo(factor, errors, notes)
    if errors:
        raise ValueError(f"Cannot scale the tempo by {factor:g}: " + "; ".join(errors[:_MAX_LISTED])
                         + (f"; and {len(errors) - _MAX_LISTED} more" if len(errors) > _MAX_LISTED else "") + ".")
    # What the edits and ``initial()`` may change, to restore if a check fails: the edited cells, and the
    # effect columns of the patterns whose grid is built (``initial()`` changes cells it has read, which
    # built their grid; the patterns kept as stored cells are unchanged).
    undo = [(note, attr, getattr(note, attr)) for note, attr, _ in edits]
    built = [list(column) for pat in song.patterns if pat._stored_cells() is None for column in pat.data]
    saved = [(cells, attr, list(map(operator.attrgetter(attr), cells))) for cells in built for attr in columns]
    initial_tempo = getattr(song, 'initial_tempo', None)
    for pat in edited:
        pat._build_grid_for_edit()
    for note, attr, effect in edits:
        setattr(note, attr, effect)
    try:
        if initial is not None:
            initial()
        song._on_mutation()
        song._check_tempo_scaled()
    except Exception:
        for cells, attr, values in saved:
            for note, value in zip(cells, values):
                setattr(note, attr, value)
        for note, attr, effect in undo:
            setattr(note, attr, effect)
        if getattr(song, 'initial_tempo', None) != initial_tempo:
            song.initial_tempo = initial_tempo
        song._on_mutation()
        raise
    after = song.get_song_duration()
    if before and after and abs(before / after / factor - 1) > 0.01:
        notes.append(f"the song now lasts {after:.1f} s (it lasted {before:.1f} s): {before / after:.3g} times "
                     f"as fast, not {factor:g}; tempo slides of speed 1 and tempos held at the limits (32, 255) "
                     "do not scale, and in MOD a tempo written on a pattern that plays again applies there too")
    return notes


# Volume (MOD, XM, S3M) --------------------------------------------------------

class _Volumes:
    """What ``scale_volume`` needs to know about one format: by default, ``Cxx``-style set-volume effects and
    volume slides in every effect column of the song's ``_EFFECT_COLUMNS``."""

    MAX = 64                 # the loudest set-volume value
    SAMPLE_DEFAULTS = True   # samples have a default volume to scale
    DEFAULT_MAX = 64         # the loudest sample default volume

    def stored_default(self, value: float) -> int:
        """A scaled sample default volume (not yet rounded, at most ``DEFAULT_MAX``) as the format stores it."""
        return scaled(value, 1)

    def default_as_cell(self, value: int) -> int:
        """The set-volume value that plays as a sample default volume of ``value``."""
        return value

    def __init__(self, song):
        self.song = song
        self.fmt = song._effect_format

    def key(self, instrument: int, period: str | None):
        """The sample a note of ``instrument`` at ``period`` plays (a key ``sample_of`` takes), or None."""
        return instrument

    def sample_of(self, key):
        return self.song.get_sample(key)

    def explicit(self, note) -> list[tuple[str, int]]:
        """The set-volume values in a cell: ``('column', v)``, and ``(where, v)`` for each effect column
        ``where`` of the song's ``_EFFECT_COLUMNS`` setting it (at most ``MAX``)."""
        out = []
        for where in self.song._EFFECT_COLUMNS:
            text = getattr(note, where)
            info = _decode(text, self.fmt) if text else None
            if info is not None and info.name == 'volume':
                out.append((where, min(info.value, self.MAX)))
        return out

    def write(self, note, where: str, value: int) -> None:
        setattr(note, where, format_named_effect(self.fmt, 'volume', value))

    def slide_flags(self, info) -> tuple[bool, bool]:
        """``scale_slide_arg``'s ``st3_style`` and ``extended`` for a volume slide (``info``, as decoded)."""
        return self.fmt in _FINE_SLIDES_IN_COMMAND, info.is_extended

    def slides(self, note, factor: float) -> list[Callable[[], None]]:
        """Edits that scale the cell's volume slides, in any effect column (none if it has none)."""
        out: list[Callable[[], None]] = []
        for where in self.song._EFFECT_COLUMNS:
            text = getattr(note, where)
            info = _decode(text, self.fmt) if text else None
            if info is None or info.name not in _VOLUME_SLIDES:
                continue
            arg = scale_slide_arg(info.arg, factor, *self.slide_flags(info))
            new = f"{info.raw[0]}{arg:02X}"
            if new == info.raw:
                out.append(lambda: None)
            else:
                out.append(functools.partial(setattr, note, where, new))
        return out

    def free_place(self, note) -> str | None:
        """Where a set-volume value can be added to a cell that has none (its first free effect column), or None."""
        return next((where for where in self.song._EFFECT_COLUMNS if not getattr(note, where)), None)

    def extra_notes(self) -> list[str]:
        """Notes of the format's own on what the edits made did not scale exactly (once they are made)."""
        return []


class _XMVolumes(_Volumes):
    def key(self, instrument, period):
        if instrument < 1 or instrument > len(self.song.instruments):
            return None
        inst = self.song.instruments[instrument - 1]
        if len(inst.samples) == 1:
            return (instrument, 1)
        if period and period not in _NON_TRIGGER and len(inst.sample_map) == 96:
            try:
                local = inst.sample_map[self.song.note_to_index(period)]
            except (TypeError, ValueError):
                return None
            if 0 <= local < len(inst.samples):
                return (instrument, local + 1)
        return None

    def sample_of(self, key):
        return self.song.get_sample(*key)

    def explicit(self, note):
        out = [('column', note.vol_val)] if note.vol_cmd == 'v' else []
        return out + super().explicit(note)

    def slides(self, note, factor):
        out = super().slides(note, factor)
        if note.vol_cmd in ('a', 'b', 'c', 'd') and note.vol_val > 0:
            new = scale_rate(note.vol_val, factor)
            out.append(lambda: setattr(note, 'vol_val', new))
        return out

    def write(self, note, where, value):
        if where == 'column':
            note.vol_cmd, note.vol_val = 'v', value
        else:
            super().write(note, where, value)

    def free_place(self, note):
        return 'column' if not note.vol_cmd else super().free_place(note)


class _OKTVolumes(_Volumes):
    """Oktalyzer: ``V00``-``V40`` set the volume; ``V4x``-``V7x`` slide it by ``x``."""

    SLIDES = frozenset({'volume_slide_down', 'volume_slide_up', 'fine_volume_slide_down', 'fine_volume_slide_up'})

    def slides(self, note, factor):
        if not note.effect:
            return []
        info = _decode(note.effect, self.fmt)
        if info is None or info.name not in self.SLIDES:
            return []
        new = f"V{info.x:X}{scale_rate(info.y, factor):X}"
        return [lambda: setattr(note, 'effect', new)] if new != info.raw else [lambda: None]


class _S3MVolumes(_Volumes):
    def explicit(self, note):
        return [('column', note.volume)] if note.volume >= 0 else []

    def write(self, note, where, value):
        note.volume = value

    def free_place(self, note):
        return 'column'


class _ColumnAndEffectVolumes(_S3MVolumes):
    """``scale_volume`` for DSM and PTM: the volume column, and ``Cxx`` in the effect column."""

    def explicit(self, note):
        return super().explicit(note) + _Volumes.explicit(self, note)

    def write(self, note, where, value):
        if where == 'effect':
            _Volumes.write(self, note, where, value)
        else:
            super().write(note, where, value)


def _volumes_for(song) -> _Volumes:
    return song._VOLUMES(song)


def _cell_keys(song, vol: _Volumes) -> dict[tuple[int, int, int], set]:
    """For every cell, the samples playing on its channel there, over every time it plays.

    The order list is walked in order, with each channel's instrument and note
    carried across rows and patterns. Patterns the order list does not play are
    read on their own, starting with nothing playing.
    """
    keys: dict[tuple[int, int, int], set] = {}

    def walk(pattern_indices, instrument, period):
        for p_idx in pattern_indices:
            pat = song.patterns[p_idx]
            for row in range(pat.n_rows):
                for ch in range(pat.n_channels):
                    note = pat.data[ch][row]
                    if note.instrument_idx > 0:
                        instrument[ch] = note.instrument_idx
                    if note.period not in _NON_TRIGGER:
                        period[ch] = note.period
                    key = vol.key(instrument[ch], period[ch]) if instrument[ch] else None
                    keys.setdefault((p_idx, row, ch), set()).add(key)

    n = max((pat.n_channels for pat in song.patterns), default=0)
    played = [p for p in song.pattern_seq if 0 <= p < len(song.patterns)]
    walk(played, [0] * n, [None] * n)
    for p_idx in range(len(song.patterns)):
        if p_idx not in set(played):
            walk([p_idx], [0] * n, [None] * n)
    return keys


def scale_volume(song, factor: float, targets: set | None, channel: int | None) -> list[str]:
    """MOD/XM/S3M ``scale_volume``: ``targets`` are sample keys, or ``channel`` is a channel."""
    vol = _volumes_for(song)
    keys = _cell_keys(song, vol)
    capped = 0
    ambiguous: list[tuple[int, int, int]] = []
    no_room: list[tuple[int, int, int]] = []
    edits: list[Callable[..., None]] = []   # each called with no arguments

    def scale_value(value: int, top: int = vol.MAX) -> int:
        nonlocal capped
        new = scaled(value, factor)
        if new > top:
            capped += 1
            new = top
        return new

    exclusive: set = set()
    if channel is not None and vol.SAMPLE_DEFAULTS:
        # Samples that only this channel plays: scaling their default volume is exact and needs no column.
        channels_of: dict = {}
        for (p_idx, row, ch), cell_keys in keys.items():
            if song.patterns[p_idx].data[ch][row].instrument_idx > 0:
                for key in cell_keys - {None}:
                    channels_of.setdefault(key, set()).add(ch)
        exclusive = {key for key, chans in channels_of.items() if chans == {channel}}
    for key in sorted(targets if targets is not None and vol.SAMPLE_DEFAULTS else exclusive):
        smp = vol.sample_of(key)
        if targets is None and not len(smp.waveform) and not getattr(smp, 'is_opaque', False):
            continue          # a channel's notes naming an empty slot: nothing plays, and some formats do not store it
        exact = smp.volume * factor
        if exact > vol.DEFAULT_MAX + 0.5:
            capped += 1
        new = vol.stored_default(min(exact, vol.DEFAULT_MAX))
        edits.append(lambda smp=smp, new=new: setattr(smp, 'volume', new))

    for p_idx, pat in enumerate(song.patterns):
        for ch in range(pat.n_channels):
            if channel is not None and ch != channel:
                continue
            for row in range(pat.n_rows):
                note = pat.data[ch][row]
                explicit = vol.explicit(note)
                slides = vol.slides(note, factor)
                cell_keys = keys.get((p_idx, row, ch), set()) - {None}
                if targets is not None:
                    if not (explicit or slides) or not cell_keys & targets:
                        continue
                    if not cell_keys <= targets:
                        ambiguous.append((p_idx, row, ch))
                        continue
                edits.extend(slides)
                if targets is None and not explicit:
                    if note.instrument_idx <= 0 or factor == 1:
                        continue
                    if cell_keys and cell_keys <= exclusive:
                        continue  # its sample's default volume is scaled
                    # The instrument number resets the volume to the sample's default: write it scaled.
                    defaults = {vol.sample_of(k).volume for k in cell_keys}
                    if len(defaults) != 1:
                        if defaults:
                            ambiguous.append((p_idx, row, ch))
                        continue
                    default = defaults.pop()
                    new = scale_value(default, vol.DEFAULT_MAX)
                    if new == default:
                        continue
                    new = vol.default_as_cell(new)
                    place = vol.free_place(note)
                    if place is None:
                        no_room.append((p_idx, row, ch))
                        continue
                    edits.append(lambda note=note, place=place, new=new: vol.write(note, place, new))
                    continue
                for where, value in explicit:
                    new = scale_value(value)
                    edits.append(lambda note=note, where=where, new=new: vol.write(note, where, new))

    for edit in edits:
        edit()
    song._on_mutation()
    notes = []
    if capped:
        notes.append(f"{capped} volume{'s' if capped > 1 else ''} reached the maximum, {vol.MAX}, and "
                     f"{'are' if capped > 1 else 'is'} louder by less than {factor:g}x")
    if ambiguous:
        notes.append(f"{len(ambiguous)} cell{'s' if len(ambiguous) > 1 else ''} also set the volume of other "
                     f"samples (the pattern plays more than once, or the note's sample is unknown); left as "
                     f"{'they are' if len(ambiguous) > 1 else 'it is'}: {_where(ambiguous)}")
    if no_room:
        notes.append(f"{len(no_room)} note{'s' if len(no_room) > 1 else ''} with an instrument number had no free "
                     f"column for a volume; left at the default volume: {_where(no_room)}")
    return notes + vol.extra_notes()
