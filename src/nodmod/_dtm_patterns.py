"""Digital Tracker's four-byte cells and Digital Home Studio's timed tracks."""
from __future__ import annotations

import struct
from typing import TYPE_CHECKING, NamedTuple, cast

from ._dtm_probe import MAX_ROWS, u16
from .effects import _UNNAMED_EFFECT_BASE
from .modsong import MODSong
from .song import Song
from .types import Pattern, S3MNote

if TYPE_CHECKING:
    from .dtmsong import DTMSong


COMMANDS = '0123456789ABCDEF'
_EXTRA = {16: 'G', 17: 'H', 25: 'P', 27: 'R', 29: 'T', 34: 'Y'}
EXTENDED = COMMANDS + ''.join(_EXTRA.get(i, chr(_UNNAMED_EFFECT_BASE + i)) for i in range(16, 256))
_NOTES = tuple(f'{Song.PERIOD_SEQ[i % 12]}{i // 12}' for i in range(108))
_LEGACY = {period: note[:2] + str(int(note[2]) - 1) for period, note in MODSong.PERIOD_TABLE.items()}
_PERIODS = {value: key for key, value in _LEGACY.items()}
_EMPTY = bytes(4)


class _Column(NamedTuple):
    """Original bytes and timebase for a column, including details absent from the editable grid."""

    data: bytes = b''
    rows: int = 0
    speed: int = 1


def source_columns(pat: Pattern) -> list[_Column]:
    """Split the original payload only when channel edits require independent columns."""
    moved = getattr(pat, '_dtm_columns', None)
    if moved is not None:
        columns = list(moved)
    else:
        version, count, rows, speed, raw = getattr(pat, '_dtm_source', ('', 0, 0, 1, b''))
        if version == '2.06':
            columns = [_Column(track, rows, speed) for track in _tracks(raw, count)]
        else:
            columns = [_Column(b''.join(raw[p:p + 4] for p in range(8 + 4 * ch, len(raw), 4 * count)), rows)
                       for ch in range(count)]
    return columns[:pat.n_channels] + [_Column()] * max(0, pat.n_channels - len(columns))


def _legacy_pitch(period: int) -> str:
    if period in (0, 0xfff):
        return ''
    if period in _LEGACY:
        return _LEGACY[period]
    return _LEGACY[min(_LEGACY, key=lambda p: (abs(p - period), p))]


def _pitch(code: int) -> str:
    if not 0 < code < 128:
        return ''
    return _NOTES[12 * (code >> 4) + (code & 15) - 1]


def _flat_cell(cell: bytes, legacy: bool) -> S3MNote:
    a, b, c, param = cell
    if legacy:
        period = _legacy_pitch((a & 15) * 256 + b)
        slot = (a & 0x30) | (c >> 4)
        volume = -1
    else:
        period = _pitch(a)
        slot = (b & 3) * 16 + (c >> 4)
        volume = (b >> 2) - 1
    effect = f'{c & 15:X}{param:02X}' if c & 15 or param else ''
    return S3MNote(slot, period, effect, volume)


def _tracks(raw: bytes, channels: int) -> list[bytes]:
    pos = 12
    tracks = []
    for _ in range(channels):
        count = u16(raw, pos)
        end = pos + 2 + count + count % 2
        if end > len(raw):
            raise ValueError("Truncated DTM track.")
        tracks.append(raw[pos:end])
        pos = end
    if pos != len(raw):
        raise ValueError("Unexpected data after DTM tracks.")
    return tracks


def _events(track: bytes) -> list[tuple[int, bytes]]:
    """Each five-byte event is followed by a variable-width tick delta to its successor."""
    end = 2 + u16(track)
    pos = 2
    tick = 0
    events = []
    while pos < end:
        if end - pos < 6:
            raise ValueError("Truncated DTM event.")
        events.append((tick, track[pos:pos + 5]))
        delta = track[pos + 5]
        pos += 6
        if delta & 128:
            if pos == end:
                raise ValueError("Truncated DTM tick delta.")
            delta = (delta & 127) * 256 + track[pos]
            pos += 1
        tick += delta
    return events


def _column(events: list[tuple[int, bytes]], rows: int, speed: int) -> dict[int, S3MNote]:
    column: dict[int, S3MNote] = {}
    for tick, raw in events:
        row = tick // speed
        if row >= rows or not any(raw):
            continue
        pitch, volume, slot, command, param = raw
        if slot > 63:
            raise ValueError("DTM event refers to an invalid instrument.")
        cell = column.setdefault(row, S3MNote())
        if pitch:
            cell.period = 'off' if pitch >= 128 else _NOTES[pitch] if pitch < len(_NOTES) else ''
        if volume:
            cell.volume = min(64, volume)
        if slot:
            cell.instrument_idx = slot
        if command or param:
            cell.effect = f'{EXTENDED[command]}{param:02X}'
    # An unrecognized pitch alone has no grid representation. Keep its raw
    # event unless the row is edited, even after the grid is materialized.
    return {row: cell for row, cell in column.items() if not cell.is_empty()}


def read_pattern(raw: bytes, channels: int, version: str, speed: int) -> Pattern:
    rows = u16(raw, 6)
    cells: dict[int, dict[int, S3MNote]] = {}
    if version == '2.06':
        rows //= speed
        for ch, track in enumerate(_tracks(raw, channels)):
            cells[ch] = _column(_events(track), rows, speed)
    else:
        legacy = version == 'legacy'
        for pos in range(8, len(raw), 4):
            value = raw[pos:pos + 4]
            if value != _EMPTY:
                row, ch = divmod((pos - 8) // 4, channels)
                cells.setdefault(ch, {})[row] = _flat_cell(value, legacy)
    pat = Pattern._from_cells(rows, channels, S3MNote, cells)
    # The slot belongs to the directory, never to the pattern's identity.
    # A moved or duplicated pattern gets its new slot when written.
    vars(pat)['_dtm_source'] = version, channels, rows, speed, raw[:4] + bytes(2) + raw[6:]
    return pat


def _fields(song: DTMSong, cell: S3MNote) -> tuple[str, int, int, int, int]:
    pitch = song._canonical_note(cell.period)
    effect = song._canonical_effect(cell.effect)
    slot = song._check_cell_instrument(cell.instrument_idx)
    volume = song._check_volume(cell.volume)
    command = EXTENDED.index(effect[0]) if effect else 0
    param = int(effect[1:], 16) if effect else 0
    return pitch, slot, volume, command, param


def _flat_bytes(song: DTMSong, cell: S3MNote, orig: bytes) -> bytes:
    pitch, slot, volume, command, param = _fields(song, cell)
    if song.version == 'legacy':
        period = _PERIODS[pitch] if pitch else 0
        if orig and _legacy_pitch(u16(orig) & 0xfff) == pitch:
            period = u16(orig) & 0xfff
        a, b = period >> 8 | (slot & 0x30), period & 255
        if orig:
            a |= orig[0] & 0xc0
    else:
        if orig and _pitch(orig[0]) == pitch:
            a = orig[0]
        elif pitch:
            # The last three codes extend octave seven to D-8. Bit seven
            # indicates an empty pitch, so these must stay below 0x80.
            number = song._note_number(pitch)
            a = number + 4 * min(number // 12, 7) + 1
        else:
            a = 0
        b = ((volume + 1) << 2) | (slot >> 4)
    return bytes([a, b, ((slot & 15) << 4) | command, param])


def _extended_bytes(song: DTMSong, cell: S3MNote) -> bytes:
    pitch, slot, volume, command, param = _fields(song, cell)
    code = 128 if pitch == 'off' else song._note_number(pitch) if pitch else 0
    return bytes([code, max(volume, 0), slot, command, param])


def _write_track(song: DTMSong, cells: dict[int, S3MNote], rows: int, track: bytes,
                 old_rows: int, old_speed: int) -> bytes:
    events = _events(track) if track else []
    previous = _column(events, old_rows, old_speed)
    changed = {r for r in previous.keys() | cells.keys()
               if r not in previous or r not in cells or previous[r]._fields() != cells[r]._fields()}
    speed = song.initial_speed
    if not changed and rows == old_rows and speed == old_speed and track:
        return track
    # Keep simultaneous events, sub-row timing and unnamed opcodes away from the edited rows.
    output = []
    for tick, raw in events:
        row, sub = divmod(tick, old_speed)
        if row < min(rows, old_rows) and row not in changed:
            output.append((row * speed + sub * speed // old_speed, raw))
    if not output or output[0] != (0, bytes(5)):
        output.insert(0, (0, bytes(5)))
    output.extend((r * speed, _extended_bytes(song, cells[r])) for r in sorted(changed) if r in cells)
    output.sort(key=lambda pair: pair[0])
    data = bytearray()
    for i, (tick, raw) in enumerate(output):
        delay = output[i + 1][0] - tick if i + 1 < len(output) else 0
        if delay > 32767:
            raise ValueError("DTM tick delta exceeds 32767.")
        data += raw
        if delay < 128:
            data.append(delay)
        else:
            data += struct.pack('>H', 0x8000 | delay)
    if len(data) > 65535:
        raise ValueError("DTM track exceeds 65535 bytes.")
    return struct.pack('>H', len(data)) + bytes(data) + bytes(len(data) % 2)


def write_pattern(song: DTMSong, pat: Pattern, index: int) -> bytes:
    rows, channels = pat.n_rows, pat.n_channels
    if not 1 <= rows <= MAX_ROWS or channels != song.n_channels:
        raise ValueError(f"Invalid DTM pattern {index} dimensions.")
    version, old_channels, old_rows, speed, raw = getattr(pat, '_dtm_source', ('', 0, 0, 1, b''))
    extended = song.version == '2.06'
    if raw and version != song.version:
        raise ValueError("Cannot reuse a pattern from a different DTM layout.")
    moved = getattr(pat, '_dtm_columns', None)
    if (raw and moved is None and pat._stored_cells() is not None and (channels, rows) == (old_channels, old_rows)
            and (not extended or speed == song.initial_speed)):
        return raw[:4] + struct.pack('>H', index) + raw[6:]
    prefix = raw[:4] if raw else b'\xff' * 4
    if extended:
        ticks = rows * song.initial_speed
        if rows == old_rows and speed == song.initial_speed:
            ticks = u16(raw, 6)
        if ticks > 65535:
            raise ValueError("DTM pattern exceeds 65535 ticks.")
        tracks = source_columns(pat)
        cols: list[dict[int, S3MNote]] = [{} for _ in range(channels)]
        for ch, row, cell in pat._cells_by_channel():
            if not cell.is_empty():
                cols[ch][row] = cast(S3MNote, cell)
        body = b''.join(_write_track(song, col, rows, *track) for col, track in zip(cols, tracks))
        reserved = raw[8:12] if raw else bytes(4)
        return prefix + struct.pack('>HH', index, ticks) + reserved + body
    data = bytearray(4 * rows * channels)
    for ch, row, cell in pat._cells_by_channel():
        offset = 4 * (row * channels + ch)
        if moved is not None:
            orig = moved[ch].data[row * 4:row * 4 + 4] if ch < len(moved) else b''
        else:
            pos = 8 + 4 * (row * old_channels + ch)
            orig = raw[pos:pos + 4] if ch < old_channels else b''
        if not cell.is_empty() or orig and orig != _EMPTY and _flat_cell(orig, version == 'legacy').is_empty():
            data[offset:offset + 4] = _flat_bytes(song, cast(S3MNote, cell), orig)
    return prefix + struct.pack('>HH', index, rows) + data
