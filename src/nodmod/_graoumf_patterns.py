"""Graoumf cell layout, normalized effect spellings and exact per-field write-back."""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, cast

from ._song_util import _check_field
from .effects import _UNNAMED_EFFECT_BASE, _unnamed_effect_command
from .song import Song
from .types import Pattern, S3MNote

if TYPE_CHECKING:
    from .graoumfsong import _GraoumfSong

_COMMAND = {1: 'F', 2: 'E', 3: 'G', 4: 'H', 7: 'R', 11: 'B', 13: 'C', 16: 'J', 0xA8: 'A'}
_BYTE = {text: code for code, text in _COMMAND.items()}
_SPECIAL = {9: 'SD', 10: 'SC', 0xAA: 'SE'}
_PREFIX = {text: code for code, text in _SPECIAL.items()}
_SLIDES = {0x14: 'D', 0x18: 'L', 0x1C: 'K'}
_SLIDE_CODE = {text: code for code, text in _SLIDES.items()}


@functools.lru_cache(maxsize=4096)
def effect_text(code: int, arg: int, gtk: bool, modern: bool) -> str:
    """Decode a native command pair. Unnamed effects retain their complete command byte."""
    if code == 0:
        return ''
    if code in _COMMAND:
        return f'{_COMMAND[code]}{arg:02X}'
    if code in _SPECIAL:
        return f'{_SPECIAL[code]}{min(15, arg):X}'
    if code == 15:
        return f'A{arg:02X}' if arg < 32 else f'T{arg:02X}'
    if code == 0xA9 and not modern:
        # A9 changes the 50 Hz tick by two sample periods per unit about 128.
        tick = 1 / 50 + (arg - 128) * 2 / 49170
        return f'T{round(2.5 / tick):02X}'
    if code & ~1 in _SLIDES:
        slide = _SLIDES[code & ~1]
        return f'{slide}0{min(15, arg):X}' if code & 1 else f'{slide}{min(15, arg):X}0'
    if code in (0xA4, 0xA5):
        return f'D{min(15, arg):X}F' if code == 0xA4 else f'DF{min(14, arg):X}'
    value = ((code & 15) << 8) | arg
    if 0x20 <= code <= 0x2F:
        return f'W{min(64, value >> 2):02X}'
    if 0x40 <= code <= 0x4F:
        return f'X{value >> 4:02X}'
    if 0x50 <= code <= 0x5F:
        return f'V{min(64, (value + 16) >> 5):02X}'
    if code == 0x90:
        return f'O{arg:02X}'
    return chr(_UNNAMED_EFFECT_BASE + code) + f'{arg:02X}'


@functools.lru_cache(maxsize=4096)
def effect_bytes(effect: str, gtk: bool) -> bytes:
    if not effect:
        return bytes(2)
    command, arg = effect[0], int(effect[1:], 16)
    if command in _BYTE:
        return bytes((_BYTE[command], arg))
    if effect[:2] in _PREFIX:
        return bytes((_PREFIX[effect[:2]], arg & 15))
    if command == 'T' and arg >= 32:
        return bytes((15, arg))
    if command == 'X':
        return (0x4000 | arg << 4).to_bytes(2, 'big')
    if command == 'V' and arg <= 64:
        return (0x5000 | arg << 5).to_bytes(2, 'big')
    if command == 'W' and arg <= 64:
        return (0x2000 | arg << 2).to_bytes(2, 'big')
    if command == 'O':
        return bytes((0x90, arg))
    if command == 'D':
        if arg & 15 == 15 and arg > 15:
            return bytes((0xA4, arg >> 4))
        if arg >> 4 == 15 and arg & 15:
            return bytes((0xA5, arg & 15))
    if command in _SLIDE_CODE:
        up = _SLIDE_CODE[command]
        if not arg & 15:
            return bytes((up, arg >> 4))
        if arg < 16:
            return bytes((up + 1, arg))
    unnamed = _unnamed_effect_command(command)
    if unnamed is not None:
        return bytes((unnamed, arg))
    raise ValueError(f'Graoumf cannot store effect {effect!r} exactly.')


class _LoadedNote(S3MNote):
    """Retain sub-step volumes and alternate effect bytes with the cell they belong to."""

    __slots__ = ('_original',)

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', volume: int = -1,
                 original: bytes = b''):
        super().__init__(instrument_idx, period, effect, volume)
        self._original = original

    def __copy__(self) -> _LoadedNote:
        return _LoadedNote(self.instrument_idx, self.period, self.effect, self.volume, self._original)

    def __getstate__(self) -> dict[str, Any]:
        return {**self._fields(), '_original': self._original}

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._original = state['_original']


def _volume(value: int) -> int:
    return (value + 2) // 4 if value else -1


_PITCH = tuple(f'{Song.PERIOD_SEQ[i % 12]}{i // 12}' for i in range(120))


def _period(value: int, gtk: bool) -> str:
    low, high = (24, 83) if gtk else (1, 119)
    if low <= value <= high:
        return _PITCH[value]
    return ''


def read_pattern(data: bytes, rows: int, channels: int, gtk: bool, version: int) -> Pattern:
    width = 4 if gtk and version < 4 else 5
    cells: dict[int, dict[int, S3MNote]] = {}
    blank = bytes(width)
    for pos in range(0, rows * channels * width, width):
        raw = data[pos:pos + width]
        if raw == blank:
            continue
        row, ch = divmod(pos // width, channels)
        effect = effect_text(raw[2], raw[3], gtk, version >= 6)
        level = _volume(raw[4]) if width == 5 else -1
        cells.setdefault(ch, {})[row] = _LoadedNote(raw[1], _period(raw[0], gtk), effect, level, raw)
    return Pattern._from_cells(rows, channels, S3MNote, cells)


def write_pattern(song: _GraoumfSong, pattern: Pattern) -> bytes:
    gtk, modern = song.file_extension == 'gtk', song.version >= 6
    width = 4 if gtk and song.version < 4 else 5
    result = bytearray(width * pattern.n_rows * pattern.n_channels)
    for row, ch, note in pattern._cells_by_row(every_cell=False):
        cell = cast(S3MNote, note)
        pos = (row * pattern.n_channels + ch) * width
        orig = cell._original if isinstance(cell, _LoadedNote) else b''
        pitch = song._canonical_note(cell.period)
        result[pos] = orig[0] if orig and _period(orig[0], gtk) == pitch else (
            song._note_number(pitch) if pitch else 0)
        result[pos + 1] = song._check_cell_instrument(cell.instrument_idx)
        text = song._canonical_effect(cell.effect)
        if orig and effect_text(orig[2], orig[3], gtk, modern) == text:
            result[pos + 2:pos + 4] = orig[2:4]
        else:
            result[pos + 2:pos + 4] = effect_bytes(text, gtk)
        value = _check_field('Graoumf cell volume', cell.volume, -1, 64 if width == 5 else -1)
        if width == 5:
            result[pos + 4] = orig[4] if len(orig) == 5 and _volume(orig[4]) == value else (
                0 if value < 0 else min(255, max(1, value * 4)))
    return bytes(result)
