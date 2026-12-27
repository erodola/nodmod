"""PSM effect bytes and their editable letter spelling."""
from __future__ import annotations

from functools import lru_cache

# Byte assignments common to PSM16 and the chunked format differ by one
# after the volume slides. Combined effects differ in both number and units.
_SIMPLE = {14: 'G', 20: 'H', 30: 'R', 40: 'O', 41: 'Q', 50: 'B', 51: 'C', 60: 'A', 61: 'T', 70: 'J'}
_EXTENDED = {15: 'S1', 21: 'S3', 31: 'S4', 42: 'SC', 43: 'SD', 52: 'SB', 53: 'SE', 71: 'S2', 72: 'S8'}


def width(code: int, old: bool) -> int:
    if code == (40 if old else 41):
        return 4
    return 3 if not old and code == 51 else 2


def decode(raw: bytes, dialect: str) -> str:
    """An effect as played. Original bytes stay with the entry for lossless edits."""
    old, regular = dialect == 'old', dialect == 'file'
    number, arg = raw[0], raw[1]
    if not old:
        if number == 16:
            return f'L{arg & 240:02X}'
        if number == 17:
            return f'S1{arg & 1:X}'
        if number == 18:
            return f'L0{arg >> 4:X}'
        if number == 19:
            return f'S{arg:02X}'
        if number == 23:
            return f'KF{arg & 15:X}'
        if number == 24:
            return f'K{arg:02X}'
        if number >= 11:
            number -= 1
        elif number > 4:
            return ''
    if 1 <= number <= 4:
        amount = (arg // 2 if regular else arg) & 15
        if regular and number == 4 and arg < 2:
            return f'DF{arg:X}'
        return ('', f'D{amount:X}F', f'D{amount:X}0', f'DF{amount:X}', f'D0{amount:X}')[number]
    if 10 <= number <= 13:
        direction = 'F' if number < 12 else 'E'
        if number in (10, 12) or (regular and arg < 4):
            return f'{direction}F{(arg // 4 if regular and arg >= 4 else arg) & 15:X}'
        return f'{direction}{arg // 4 if regular else arg:02X}'
    if number in (16, 17, 22, 23):
        return ('L' if number <= 17 else 'K') + f'{(arg & 15) << (4 if number % 2 == 0 else 0):02X}'
    if number in _EXTENDED:
        return f'{_EXTENDED[number]}{arg & 15:X}'
    if number not in _SIMPLE:
        return ''
    if number == 40:
        arg = raw[2]
    elif number == 14 and regular:
        arg //= 4
    elif number == 50 and not old:
        arg //= 2
    elif number == 51:
        arg = ((arg // 10) << 4 | (arg % 10)) if old and arg <= 99 else 0
    return f'{_SIMPLE[number]}{arg:02X}'


@lru_cache(maxsize=3)
def _spellings(dialect: str) -> dict[str, bytes]:
    """Invert only exact spellings. Never round an unrepresentable user edit."""
    old = dialect == 'old'
    codes = [1, 2, 3, 4] + [n + int(not old) for n in (*_SIMPLE, *_EXTENDED, 10, 11, 12, 13)]
    codes += [16, 17, 22, 23] if old else [16, 17, 18, 23, 24]
    spellings: dict[str, bytes] = {}
    for code in codes:
        size = width(code, old)
        for arg in range(256):
            raw = bytes([code, 0, arg, 0]) if size == 4 else bytes([code, arg]) + bytes(size - 2)
            effect = decode(raw, dialect)
            if effect:
                spellings.setdefault(effect, raw)
    return spellings


def encode(effect: str, dialect: str) -> bytes:
    raw = _spellings(dialect).get(effect)
    if raw is None:
        raise ValueError(f'PSM {dialect} cannot store effect {effect!r} exactly.')
    return raw
