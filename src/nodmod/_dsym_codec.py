"""Digital Symphony's 32-bit cells and shared 64-row track bank."""
from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from ._dsym_packing import Budget, block
from ._dsym_probe import EMPTY_TRACK, TRACKS_PER_BLOCK, Header, order_table
from ._song_util import PERIOD_SEQ, _int_in_range
from .types import Note, Pattern


_HEX = frozenset('0123456789ABCDEF')
_PITCHES = ('',) + tuple(f'{note}{octave}' for octave in range(4, 7) for note in PERIOD_SEQ)
_NUMBERS = {name: index for index, name in enumerate(_PITCHES)}
_BLANK = bytes(256)
_MAX_CELLS = EMPTY_TRACK * 64


def parse_effect(text: str) -> tuple[int, int]:
    """Accept the short form or a complete 6-bit command and 12-bit parameter."""
    if not isinstance(text, str):
        raise TypeError("A DSym effect must be a string.")
    text = text.strip().upper()
    if not text:
        return 0, 0
    if len(text) in (3, 5) and _HEX.issuperset(text):
        if len(text) == 3:
            if text[0] == 'E':
                return 16 + int(text[1], 16), int(text[2], 16)
            return int(text[0], 16), int(text[1:], 16)
        if text[0] <= '3':
            return int(text[:2], 16), int(text[2:], 16)
    raise ValueError(f"Invalid DSym effect {text!r}. Expected three hex digits or 00000-3FFFF.")


@lru_cache(maxsize=4096)
def effect_text(code: int, arg: int) -> str:
    """Keep familiar shorthand only where it uniquely identifies the underlying fields."""
    if not code and not arg:
        return ''
    if code <= 15 and code != 14 and arg <= 255:
        return f'{code:X}{arg:02X}'
    if 16 <= code <= 31 and arg <= 15:
        return f'E{code - 16:X}{arg:X}'
    return f'{code:02X}{arg:03X}'


def tempo(arg: int) -> int:
    """Command 2F stores eighths of a BPM. Zero has no effect."""
    return min(255, max(1, (arg + 4) // 8)) if arg else 0


@dataclass(frozen=True)
class TrackBank:
    """Keep the original blocks if all referenced tracks still have their original cells."""

    table: tuple[int, ...]
    tracks: tuple[bytes, ...]
    packed: bytes


def _check_expansion(columns: Iterable[tuple[bytes, int]], budget: Budget | None = None) -> None:
    """Bound allocation before shared tracks become independent editable cells."""
    cells = 0
    for raw, copies in columns:
        if raw == _BLANK:
            continue
        used = sum(1 for (word,) in struct.iter_unpack('<I', raw) if word)
        cells += used * copies
        if cells > _MAX_CELLS:
            raise ValueError(f"DSym track references expand to more than {_MAX_CELLS} nonempty cells.")
        if budget is not None:
            budget.charge(4 * used * (copies - 1))


def read_tracks(data: bytes, h: Header, budget: Budget) -> tuple[TrackBank, int]:
    before = budget.remaining
    table, pos = order_table(data, h, budget)
    tracks: list[bytes] = []
    for index in range(0, h.tracks, TRACKS_PER_BLOCK):
        size = min(h.tracks - index, TRACKS_PER_BLOCK) * 256
        raw, pos = block(data, pos, size, budget)
        tracks.extend(raw[i:i + 256] for i in range(0, size, 256))
    numbers = tuple(n for (n,) in struct.iter_unpack('<H', table))
    counts = Counter(numbers)
    columns = ((tracks[n], count) for n, count in counts.items() if n != EMPTY_TRACK)
    _check_expansion(columns, budget if before != budget.remaining else None)
    return TrackBank(numbers, tuple(tracks), data[h.end:pos]), pos


def _track_rows(raw: bytes) -> list[tuple[int, int, str, str]]:
    rows = []
    for row, (word,) in enumerate(struct.iter_unpack('<I', raw)):
        if not word:
            continue
        pitch = word & 63
        if pitch >= len(_PITCHES) or word & 0x3000:
            raise ValueError("Invalid DSym pitch or sample number.")
        rows.append((row, (word >> 6) & 63, _PITCHES[pitch], effect_text((word >> 14) & 63, word >> 20)))
    return rows


def patterns(bank: TrackBank, channels: int) -> list[Pattern]:
    """One editable pattern per order. A reference never shares mutable cells."""
    result = []
    decoded: dict[int, list[tuple[int, int, str, str]]] = {}
    for start in range(0, len(bank.table), channels):
        cells = {}
        for ch, number in enumerate(bank.table[start:start + channels]):
            if number == EMPTY_TRACK:
                continue
            if number not in decoded:
                decoded[number] = _track_rows(bank.tracks[number])
            if decoded[number]:
                cells[ch] = {r: Note(slot, pitch, fx) for r, slot, pitch, fx in decoded[number]}
        result.append(Pattern._from_cells(64, channels, Note, cells))
    return result


def _columns(pat: Pattern, channels: int) -> list[bytes]:
    if pat.n_channels != channels or pat.n_rows != 64:
        raise ValueError(f"DSym patterns must have 64 rows and {channels} channels.")
    columns = [bytearray(256) for _ in range(channels)]
    for ch, row, note in pat._cells_by_channel():
        pitch = _NUMBERS.get(note.period)
        if pitch is None:
            raise ValueError(f"Invalid DSym note {note.period!r} (expected C-4 to B-6).")
        sample = _int_in_range("DSym sample number", note.instrument_idx, 0, 63)
        code, arg = parse_effect(note.effect)
        word = pitch | (sample << 6) | (code << 14) | (arg << 20)
        struct.pack_into('<I', columns[ch], row * 4, word)
    return [bytes(c) for c in columns]


def write_tracks(patterns: list[Pattern], sequence: list[int], channels: int, original: TrackBank | None
                 ) -> tuple[int, bytes]:
    """Deduplicate by encoded content when the order list or a track changed."""
    cache: dict[int, list[bytes]] = {}
    raw = []
    for index in sequence:
        if index not in cache:
            cache[index] = _columns(patterns[index], channels)
        raw.extend(cache[index])
    if original and len(raw) == len(original.table):
        if all(track == (_BLANK if n == EMPTY_TRACK else original.tracks[n])
               for track, n in zip(raw, original.table)):
            return len(original.tracks), original.packed
    _check_expansion(Counter(raw).items())
    numbers: dict[bytes, int] = {}
    out = bytearray(b'\x00')  # raw order table
    for track in raw:
        number = EMPTY_TRACK if track == _BLANK else numbers.setdefault(track, len(numbers))
        if len(numbers) > EMPTY_TRACK:
            raise ValueError("More than 4096 distinct DSym tracks.")
        out.extend(struct.pack('<H', number))
    for index, track in enumerate(numbers):
        if index % TRACKS_PER_BLOCK == 0:
            out.append(0)
        out.extend(track)
    return len(numbers), bytes(out)
