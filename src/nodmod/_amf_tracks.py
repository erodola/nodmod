"""DSMI track commands and the two levels of references from orders to tracks."""

from __future__ import annotations

import functools
import struct
from collections import Counter
from dataclasses import dataclass, field
from typing import cast

from ._amf_probe import Header, header_size, track_layout
from ._module_io import Peek
from .song import Song
from .types import Pattern, S3MNote

# Commands with a literal byte, followed by those carrying signed increments.
_LITERAL = {0x81: 'A', 0x86: 'G', 0x87: 'I', 0x88: 'J', 0x89: 'H', 0x8C: 'C',
            0x8D: 'B', 0x8F: 'Q', 0x90: 'O', 0x95: 'T'}
_SLIDE = {0x82: 'D', 0x8A: 'L', 0x8B: 'K'}
_COMMAND = {v: k for k, v in {**_LITERAL, **_SLIDE}.items()}
_END = b'\xff\xff\xff'


def signed(value: int) -> int:
    return value - 256 if value >= 128 else value


@functools.lru_cache(maxsize=128)
def pitch(number: int) -> str:
    return Song.PERIOD_SEQ[number % 12] + str(number // 12)


@functools.lru_cache(maxsize=2048)
def _effect(code: int, arg: int) -> str:
    if code in _LITERAL:
        return f'{_LITERAL[code]}{arg:02X}'
    if code in _SLIDE or code == 0x91:
        if code == 0x91 and not arg:
            return ''
        amount = abs(signed(arg)) & 15
        fine = 15 if code == 0x91 else 0
        value = (fine << 4 | amount) if arg >= 128 else (amount << 4 | fine)
        return f'{_SLIDE.get(code, "D")}{value:02X}'
    if code in (0x84, 0x92, 0x96):
        if code != 0x84 and not arg:
            return ''
        amount = abs(signed(arg)) & 127
        if code != 0x84:
            amount = 0xF0 | (amount & 15)
        return f'{"F" if arg >= 128 else "E"}{amount:02X}'
    if code in (0x93, 0x94):
        return f'{"SD" if code == 0x93 else "SC"}{arg & 15:X}'
    if code == 0x97:
        return f'X{min(128, max(0, signed(arg) + 64)):02X}'
    return ''


def effect_bytes(effect: str) -> tuple[int, int]:
    """The unique normal encoding for an edited command. Untouched rows keep their own bytes."""
    letter, value = effect[0], int(effect[1:], 16)
    hi, lo = divmod(value, 16)
    if letter in 'DLK':
        if letter == 'D':
            if lo == 15 and hi:
                return 0x91, hi
            if hi == 15 and lo:
                return 0x91, -lo & 255
        if not (hi and lo):
            return _COMMAND[letter], (hi or -lo) & 255
    elif letter in 'EF':
        if value < 128 or hi == 15:
            # Fine pitch slides use a nonzero signed byte. Only its low
            # magnitude nibble is used, so ±16 represents a zero step.
            arg = (lo or 16) if hi == 15 else value
            if letter == 'F':
                arg = (-arg & 255) or 128
            return (0x92 if hi == 15 else 0x84), arg
    elif letter == 'S' and hi in (12, 13):
        return (0x93 if hi == 13 else 0x94), lo
    elif letter == 'X' and value <= 128:
        return 0x97, (value - 64) & 255
    elif letter in _COMMAND:
        return _COMMAND[letter], value
    raise ValueError(f"DSMI cannot encode effect {effect!r}.")


def _track_notes(raw: bytes) -> dict[int, S3MNote]:
    notes: dict[int, S3MNote] = {}
    for row, code, arg in struct.iter_unpack('BBB', raw):
        if row == 255 and code == arg == 255:
            break
        if code == 0x80:
            if arg == 255:
                raise ValueError("DSMI instrument index exceeds 255")
            notes.setdefault(row, S3MNote()).instrument_idx = arg + 1
        elif code == 0x83:
            notes.setdefault(row, S3MNote()).volume = min(arg, 64)
        elif code == arg == 0:
            notes.setdefault(row, S3MNote()).period = 'off'
        elif 12 <= code < 127:
            cell = notes.setdefault(row, S3MNote())
            cell.period = pitch(code - 12)
            if arg != 255:
                cell.volume = min(arg, 64)
        elif code > 0x80 and (effect := _effect(code, arg)):
            notes.setdefault(row, S3MNote()).effect = effect
    return dict(sorted(notes.items()))


def _write_row(row: int, note: S3MNote, *, write_effect: bool) -> bytes:
    events = bytearray()
    if note.instrument_idx:
        events.extend((row, 0x80, note.instrument_idx - 1))
    volume = note.volume
    if note.period == 'off':
        events.extend((row, 0, 0))
    elif note.period:
        events.extend((row, Song._note_number(note.period) + 12, volume & 255))
        volume = -1
    if volume != -1:
        events.extend((row, 0x83, volume))
    if note.effect and write_effect:
        events.extend((row, *effect_bytes(note.effect)))
    return bytes(events)


def _same(a: S3MNote | None, b: S3MNote | None) -> bool:
    return (a is b or (a is not None and b is not None and a.instrument_idx == b.instrument_idx
                       and a.period == b.period and a.volume == b.volume and a.effect == b.effect))


def _edited_track(raw: bytes, old: dict[int, S3MNote], new: dict[int, S3MNote], rows: int) -> bytes:
    # Keep opaque records even on edited rows. A pitch or volume edit must
    # also preserve all original commands if the effect column did not change.
    changed = {r for r in old.keys() | new.keys() if r < rows and not _same(old.get(r), new.get(r))}
    if not changed:
        return raw
    effects = {r for r in changed if (old[r].effect if r in old else '') != (new[r].effect if r in new else '')}
    by_row = {r: bytearray(_write_row(r, new[r], write_effect=r in effects)) for r in changed if r in new}
    tail = _END
    for pos in range(0, len(raw), 3):
        triple = raw[pos:pos + 3]
        if triple == _END:
            tail = raw[pos:]
            break
        row, code, arg = triple
        if row in changed:
            if code in (0x80, 0x83) or code == arg == 0 or 12 <= code < 127:
                continue
            if row in effects and _effect(code, arg):
                continue
        by_row.setdefault(row, bytearray()).extend(triple)
    return b''.join(by_row[row] for row in sorted(by_row)) + tail


@dataclass(frozen=True)
class TrackPool:
    """One-based map entries and packed tracks. Zero at either level means silence."""

    mapping: tuple[int, ...] = ()
    tracks: tuple[bytes, ...] = ()

    def raw(self, ref: int) -> bytes:
        if not 1 <= ref <= len(self.mapping):
            return b''
        physical = self.mapping[ref - 1]
        return self.tracks[physical - 1] if physical else b''


@dataclass(frozen=True)
class _TrackRefs:
    # Compare physical bytes (including unknown commands) when merging
    # equivalent patterns. A logical track number is only an address.
    ids: tuple[int, ...] = field(compare=False)
    payloads: tuple[bytes, ...]


class _Order(Pattern):
    refs: _TrackRefs

    def remove_ref(self, channel: int) -> None:
        ids, data = self.refs.ids, self.refs.payloads
        self.refs = _TrackRefs(ids[:channel] + ids[channel + 1:], data[:channel] + data[channel + 1:])

    def swap_refs(self, first: int, second: int) -> None:
        ids = list(self.refs.ids) + [0] * (self.n_channels - len(self.refs.ids))
        data = list(self.refs.payloads) + [b''] * (self.n_channels - len(self.refs.payloads))
        ids[first], ids[second] = ids[second], ids[first]
        data[first], data[second] = data[second], data[first]
        self.refs = _TrackRefs(tuple(ids), tuple(data))


def read_tracks(data: bytes, h: Header, warnings: list[str]) -> tuple[list[Pattern], list[int], TrackPool, int]:
    mapping, spans, pos = track_layout(Peek.of(data), h, len(data))
    pool = TrackPool(mapping, tuple(data[start:end] for start, end in spans))
    patterns: list[Pattern] = []
    sequence: list[int] = []
    indices: dict[tuple[int, tuple[int, ...]], int] = {}
    decoded: dict[int, dict[int, S3MNote]] = {}
    pointer = header_size(h.version)
    warned = False
    for _ in range(h.orders):
        rows = 64
        if h.version == 14:
            rows = struct.unpack_from('<H', data, pointer)[0]
            pointer += 2
        refs = struct.unpack_from(f'<{h.channels}H', data, pointer)
        pointer += 2 * h.channels
        key = rows, refs
        if key in indices:
            sequence.append(indices[key])
            continue
        indices[key] = len(patterns)
        sequence.append(len(patterns))
        cells: dict[int, dict[int, S3MNote]] = {}
        for channel, ref in enumerate(refs):
            if ref > len(mapping):
                if not warned:
                    warnings.append("DSMI order refers past the track map. Missing tracks play as silence.")
                    warned = True
                continue
            if not ref or not (physical := mapping[ref - 1]):
                continue
            if physical not in decoded:
                decoded[physical] = _track_notes(pool.raw(ref))
            if decoded[physical]:
                cells[channel] = {r: cell.__copy__() for r, cell in decoded[physical].items() if r < rows}
        pat = cast(_Order, _Order._from_cells(rows, h.channels, S3MNote, cells))
        pat.refs = _TrackRefs(refs, tuple(pool.raw(ref) for ref in refs))
        patterns.append(pat)
    return patterns, sequence, pool, pos


def compact_pool(patterns: list[Pattern], pool: TrackPool) -> TrackPool:
    """Drop unreferenced logical and physical tracks after removing or merging patterns."""
    orders = [pat for pat in patterns if isinstance(pat, _Order)]
    used = sorted({ref for pat in orders for ref in pat.refs.ids if 0 < ref <= len(pool.mapping)})
    physical = sorted({pool.mapping[ref - 1] for ref in used} - {0})
    tracks = tuple(pool.tracks[i - 1] for i in physical)
    indices = {old: new for new, old in enumerate(physical, 1)}
    remap = {old: new for new, old in enumerate(used, 1)}
    for pat in orders:
        pat.refs = _TrackRefs(tuple(remap.get(ref, 0) for ref in pat.refs.ids), pat.refs.payloads)
    return TrackPool(tuple(indices.get(pool.mapping[ref - 1], 0) for ref in used), tracks)


def write_tracks(patterns: list[Pattern], pool: TrackPool, version: int, channels: int) -> tuple[bytes, bytes, int]:
    """Write order references, forking any shared track whose cells changed."""
    tracks = list(pool.tracks)
    mapping = list(pool.mapping)
    # Reuse a private slot across edits. Count each pattern only once,
    # even if it is visited repeatedly in the order list.
    unique = {id(pat): pat for pat in patterns if isinstance(pat, _Order)}
    uses = Counter(ref for pat in unique.values() for ref in pat.refs.ids if ref)
    aliases = Counter(mapping)
    created: dict[bytes, int] = {}
    decoded: dict[bytes, dict[int, S3MNote]] = {}
    orders = bytearray()
    # Do not let appending a track turn a dangling reference into a sounding one.
    missing = {ref for ref in uses if ref > len(mapping)}
    encoded: dict[int, bytes] = {}
    seen_orders: set[bytes] = set()

    def register(physical: int) -> int:
        while len(mapping) + 1 in missing:
            mapping.append(0)
        if len(mapping) >= 65535 or physical > 65535:
            raise ValueError("DSMI track table is full")
        mapping.append(physical)
        return len(mapping)

    for pat in patterns:
        if id(pat) in encoded:
            orders += encoded[id(pat)]
            continue
        header = struct.pack('<H', pat.n_rows) if version == 14 else b''
        old = pat.refs if isinstance(pat, _Order) else _TrackRefs((), ())
        refs = []
        columns: list[dict[int, S3MNote]] = [{} for _ in range(channels)]
        for ch, row, note in pat._cells_by_channel():
            cell = cast(S3MNote, note)
            if cell.period or cell.instrument_idx or cell.effect or cell.volume != -1:
                columns[ch][row] = cell
        for ch, column in enumerate(columns):
            ref = old.ids[ch] if ch < len(old.ids) else 0
            raw = old.payloads[ch] if ch < len(old.payloads) else b''
            # A pattern copied from another file carries that file's bytes,
            # but its logical address may mean something else in this pool.
            if raw != pool.raw(ref):
                ref = 0
            if raw not in decoded:
                decoded[raw] = _track_notes(raw)
            edited = _edited_track(raw, decoded[raw], column, pat.n_rows)
            if edited != pool.raw(ref):
                if 0 < ref <= len(pool.mapping) and uses[ref] == 1:
                    physical = pool.mapping[ref - 1]
                    if physical and aliases[physical] == 1:
                        tracks[physical - 1] = edited
                    else:
                        tracks.append(edited)
                        if len(tracks) > 65535:
                            raise ValueError("DSMI track table is full")
                        mapping[ref - 1] = len(tracks)
                elif edited in created:
                    ref = created[edited]
                else:
                    tracks.append(edited)
                    ref = created[edited] = register(len(tracks))
            refs.append(ref)
        record = header + struct.pack(f'<{channels}H', *refs)
        if record in seen_orders:
            # Distinct but equal patterns must remain independently editable.
            # Alias their first logical track, without duplicating PCM or events.
            physical = mapping[refs[0] - 1] if 0 < refs[0] <= len(mapping) else 0
            refs[0] = register(physical)
            record = header + struct.pack(f'<{channels}H', *refs)
        seen_orders.add(record)
        encoded[id(pat)] = record
        orders += record
    payload = bytearray(struct.pack(f'<{len(mapping)}H', *mapping))
    for raw in tracks:
        count = len(raw) // 3 - (version == 1)
        if not 0 <= count <= 0xFFFFFF:
            raise ValueError("invalid DSMI track length")
        payload += count.to_bytes(3, 'little')
        payload += raw
    return bytes(orders), bytes(payload), len(mapping)
