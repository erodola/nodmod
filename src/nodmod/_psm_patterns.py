"""Variable-height PSM patterns. Preserve native commands on unrelated edits."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import cast

from . import _psm_effects as effects
from ._psm_probe import word
from .song import Song
from .types import Pattern, S3MNote


@dataclass(frozen=True)
class Entry:
    channel: int
    raw: bytes
    pitch: int | None
    sample: int
    volume: int
    command: bytes


def _pitch(value: int | None, dialect: str) -> str:
    if value is None:
        return ''
    if dialect == 'file':
        if value > 128:
            return 'off' if value >= 254 else ''
        index = 12 * (value >> 4) + (value & 15)
    else:
        if dialect == 'sinaria' and value > 84:
            return 'off' if value >= 254 else ''
        index = value + 23
    if index >= 120:
        return ''
    return f'{Song.PERIOD_SEQ[index % 12]}{index // 12}'


def _pitch_byte(period: str, dialect: str) -> int:
    if period == 'off' and dialect != 'old':
        return 255 if dialect == 'file' else 254
    value = Song._note_number(period)
    if dialect == 'file' and value <= 96:
        return (value // 12 << 4) + value % 12
    if dialect != 'file' and 23 <= value <= (107 if dialect == 'sinaria' else 119):
        return value - 23
    raise ValueError(f'Note {period!r} is outside the PSM {dialect} range.')


def _entry(raw: bytes, pos: int, end: int, old: bool) -> tuple[Entry, int]:
    start = pos
    mask = raw[pos]
    pos += 1
    channel = mask & 31
    if not old:
        if pos == end:
            raise ValueError('Missing PSM channel byte.')
        channel = raw[pos]
        pos += 1
    has_note = bool(mask & 128)
    has_sample = has_note if old else bool(mask & 64)
    has_vol = bool(mask & (64 if old else 32))
    has_effect = bool(mask & (32 if old else 16))
    if pos + has_note + has_sample + has_vol + 2 * has_effect > end:
        raise ValueError('Truncated PSM pattern entry.')
    note = raw[pos] if has_note else None
    pos += has_note
    sample = raw[pos] + int(not old) if has_sample else 0
    pos += has_sample
    volume = raw[pos] if has_vol else -1
    pos += has_vol
    if sample > 255:
        raise ValueError('Invalid PSM sample reference.')
    if has_vol:
        volume = min(64, volume if old else (volume + 1) // 2)
    command = b''
    if has_effect:
        size = effects.width(raw[pos], old)
        if pos + size > end:
            raise ValueError('Truncated PSM effect parameter.')
        command = raw[pos:pos + size]
        pos += size
    return Entry(channel, raw[start:pos], note, sample, volume, command), pos


def _rows(data: bytes, n_rows: int, old: bool) -> tuple[list[list[Entry]], bytes]:
    pos = 0
    rows: list[list[Entry]] = []
    for _ in range(n_rows):
        if old:
            end = len(data)
        else:
            end = pos + word(data, pos)
            pos += 2
            if end < pos or end > len(data):
                raise ValueError('Invalid PSM pattern row length.')
        row: list[Entry] = []
        while pos < end and not (old and data[pos] == 0):
            if len(row) >= 256:
                raise ValueError('Too many PSM entries on a row.')
            value, pos = _entry(data, pos, end, old)
            row.append(value)
        if old:
            if pos == end:
                raise ValueError('Missing PSM16 row terminator.')
            pos += 1
        rows.append(row)
    return rows, data[pos:]


def _cell(value: Entry, dialect: str) -> S3MNote:
    return S3MNote(value.sample, _pitch(value.pitch, dialect),
                   effects.decode(value.command, dialect) if value.command else '', value.volume)


def _combined(row: list[Entry]) -> dict[int, Entry]:
    """Some rows send the effect in a second packet for the same channel."""
    combined: dict[int, Entry] = {}
    for item in row:
        prev = combined.get(item.channel)
        if prev is not None:
            item = Entry(item.channel, prev.raw + item.raw,
                         prev.pitch if item.pitch is None else item.pitch,
                         item.sample or prev.sample, prev.volume if item.volume < 0 else item.volume,
                         item.command or prev.command)
        combined[item.channel] = item
    return combined


def read_pattern(data: bytes, dialect: str, channels: int) -> Pattern:
    old = dialect == 'old'
    start = 4 if old else 14 if dialect == 'sinaria' else 10
    height = data[2] if old else word(data, start - 2)
    rows, _ = _rows(data[start:], height, old)
    cells: dict[int, dict[int, S3MNote]] = {}
    for number, row in enumerate(rows):
        for value in _combined(row).values():
            if value.channel < channels:
                cells.setdefault(value.channel, {})[number] = _cell(value, dialect)
    pat = Pattern._from_cells(height, channels, S3MNote, cells)
    # Pattern IDs identify slots, not musical content. They are held by the
    # container so identical native streams compare equal during compaction.
    pat.__dict__['_psm_source'] = (data if old else data[start - 2:], dialect, channels)
    return pat


def _write_entry(ch: int, note: S3MNote, dialect: str, previous: Entry | None) -> bytes:
    old = dialect == 'old'
    before = _cell(previous, dialect) if previous else None
    volume = note.volume
    sample = note.instrument_idx
    if not -1 <= volume <= 64 or not 0 <= sample <= 255:
        raise ValueError('PSM volumes must be 0–64 or -1 and sample numbers 0–255.')
    if (before and previous and before.period == note.period and before.effect == note.effect
            and before.instrument_idx == sample and before.volume == volume):
        return previous.raw
    if note.is_empty():
        return b''
    flags = ch if old else 0
    body = bytearray() if old else bytearray([ch])
    if note.period:
        flags |= 128
        body.append(_pitch_byte(note.period, dialect))
    elif old and sample:
        raise ValueError('PSM16 stores a sample number only with a note.')
    if sample or (old and note.period):
        if not old:
            flags |= 64
        body.append(sample if old else sample - 1)
    if volume >= 0:
        flags |= 64 if old else 32
        body.append(volume if old else max(0, volume * 2 - 1))
    command = b''
    if previous and before and note.effect == before.effect:
        command = previous.command
    elif note.effect:
        command = effects.encode(note.effect, dialect)
    if command:
        flags |= 32 if old else 16
        body += command
    return bytes([flags]) + body


def write_pattern(pat: Pattern, dialect: str, identifier: bytes) -> bytes:
    old = dialect == 'old'
    if not 1 <= pat.n_rows <= (64 if old else 1024):
        raise ValueError(f'Invalid PSM {dialect} row count {pat.n_rows}.')
    prev: tuple[bytes, str, int] | None = pat.__dict__.get('_psm_source')
    data = prev[0] if prev and prev[1] == dialect else b''
    start = 4 if old else 2
    height = (data[2] if old else word(data, 0)) if data else 0
    same_grid = bool(prev and data and prev[2] == pat.n_channels and height == pat.n_rows)
    if same_grid and pat._stored_cells() is not None:
        return data if old else struct.pack('<I', len(data) + 4 + len(identifier)) + identifier + data
    rows, tail = _rows(data[start:], height, old)
    body = bytearray()
    for i in range(pat.n_rows):
        entries = rows[i] if i < height else []
        original = _combined(entries)
        encoded = bytearray()
        replaced: set[int] = set()
        for value in entries:
            ch = value.channel
            if ch >= pat.n_channels:
                if same_grid:
                    encoded += value.raw
                continue
            if ch in replaced:
                continue
            result = _write_entry(ch, cast(S3MNote, pat.data[ch][i]), dialect, original[ch])
            if result == original[ch].raw:
                encoded += value.raw
            else:
                encoded += result
                replaced.add(ch)
        for ch in range(pat.n_channels):
            if ch not in original:
                encoded += _write_entry(ch, cast(S3MNote, pat.data[ch][i]), dialect, None)
        if old:
            body.extend(encoded)
            body.append(0)
        else:
            body += struct.pack('<H', len(encoded) + 2) + encoded
    if old:
        if same_grid and data[4:] == body + tail:
            return data
        size = (len(body) + 19) & ~15
        return struct.pack('<HBB', size, pat.n_rows, pat.n_channels) + body.ljust(size - 4, b'\0')
    if same_grid:
        body += tail
    return struct.pack('<I', len(body) + 6 + len(identifier)) + identifier + struct.pack('<H', pat.n_rows) + body
