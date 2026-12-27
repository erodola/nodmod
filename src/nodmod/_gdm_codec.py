"""GDM's packed pattern entries, four effect columns and unsigned PCM."""
from __future__ import annotations

import array
import struct
from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

from ._pcm_codec import le_pcm_bytes, pcm_from_le
from ._song_util import _check_field, _decode_padded, _stored_text
from .s3msong import _channel_pcm, _flip_sign
from .song import Song
from .types import Note, Pattern, S3MSample
from .views import CellView

if TYPE_CHECKING:
    from .gdmsong import GDMSong

COLUMNS = ('effect', 'effect2', 'effect3', 'effect4')
LETTERS = '0123456789ABCDEFGHIJKLMNOPQRSTUV'
_LOOP = 1
_WIDE = 2
_VOLUME = 4
_SLOTS = (0, 1, 2, 3)


@lru_cache(maxsize=341)
def _display_slots(chain: tuple[int, ...]) -> tuple[int, ...]:
    """Keep the first use of each encoded slot. Give duplicates unused columns."""
    free = iter(slot for slot in _SLOTS if slot not in chain)
    slots: list[int] = []
    for slot in chain:
        slots.append(next(free) if slot in slots else slot)
    return tuple(slots)


class GDMNote(Note):
    """A GDM note, sample number and four individually addressed effect slots.

    Effects play in packet order. If a packet uses a slot twice, the second
    command occupies the first column unused by any command in the packet.
    """

    __slots__ = ('effect2', 'effect3', 'effect4', '_chain')
    _FIELDS = ('instrument_idx', 'period', *COLUMNS, 'chain_order')

    def __init__(self, instrument_idx: int = 0, period: str = '', effect: str = '', effect2: str = '',
                 effect3: str = '', effect4: str = '') -> None:
        super().__init__(instrument_idx, period, effect)
        self.effect2, self.effect3, self.effect4 = effect2, effect3, effect4
        self._chain: tuple[int, ...] = ()

    def __copy__(self) -> GDMNote:
        cell = type(self)(self.instrument_idx, self.period, self.effect, self.effect2, self.effect3, self.effect4)
        cell._chain = self._chain
        return cell

    def __setstate__(self, state: dict[str, Any]) -> None:
        GDMNote.__init__(self, state['instrument_idx'], state['period'], *(state[col] for col in COLUMNS))
        self._chain = state.get('chain_order', ())

    @property
    def chain_order(self) -> tuple[int, ...]:
        """Encoded zero-based effect slots in playback order, or () for normal column order."""
        if not self._chain:
            return ()
        slots = _display_slots(self._chain)
        active = tuple(i for i in _SLOTS if getattr(self, COLUMNS[i]))
        if len(active) == len(slots) and all(i in slots for i in active):
            return self._chain
        # A slot was added or removed. Preserve the order of surviving commands
        # and emit distinct indices so the next load assigns the same columns.
        order = tuple(i for i in slots if i in active) + tuple(i for i in active if i not in slots)
        return order if order != active else ()

    def _effect_slots(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Paired encoded and editable indices, in playback order."""
        order = self.chain_order
        return (order, _display_slots(order)) if order else (_SLOTS, _SLOTS)

    def _cell_view(self, sequence_idx: int | None, pattern_idx: int, row: int, channel: int) -> CellView:
        return CellView(sequence_idx, pattern_idx, row, channel, self.instrument_idx, self.period, self.effect,
                        effect2=self.effect2, effect3=self.effect3, effect4=self.effect4)

    def __repr__(self) -> str:
        sample = f"{self.instrument_idx:02d}" if self.instrument_idx else '--'
        commands = ' '.join(getattr(self, name) or '---' for name in COLUMNS)
        return f"{self.period or '---'} {sample} {commands}"

    def is_empty(self) -> bool:
        return not (self.instrument_idx or self.period or self.effect or self.effect2 or self.effect3 or self.effect4)


@lru_cache(maxsize=128)
def _pitch(value: int) -> str:
    """One-based chromatic pitch within the octave. Noncanonical nibbles carry."""
    if not value:
        return ''
    index = ((value - 1) >> 4) * 12 + ((value - 1) & 15)
    return Song.PERIOD_SEQ[index % 12] + str(index // 12)


@lru_cache(maxsize=2048)
def _effect(command: int, param: int) -> str:
    return f'{LETTERS[command]}{param:02X}'


def _entries(raw: bytes, channels: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield row, channel (-1 for a row end), start and exclusive end.

    An out-of-range channel byte itself advances the row. The next byte is
    another mask, not the first field of a discarded event. Stop after row 63
    even when the block has bytes left. Short blocks have implicit empty rows.
    """
    row, pos = 0, 2
    while pos < len(raw) and row < 64:
        start = pos
        mask = raw[pos]
        pos += 1
        if not mask or mask & 31 >= channels:
            yield row, -1, start, pos
            row += 1
            continue
        if mask & 0x20:
            pos += 2
            if pos > len(raw):
                raise ValueError(f"Truncated GDM note on row {row}.")
        if mask & 0x40:
            count = 0
            while True:
                if pos + 2 > len(raw):
                    raise ValueError(f"Truncated GDM effect chain on row {row}.")
                count += 1
                if count > 4:
                    raise ValueError(f"More than four GDM effects on row {row}.")
                command = raw[pos]
                pos += 2
                if not command & 0x20:
                    break
        yield row, mask & 31, start, pos


def _read_entry(note: GDMNote, raw: bytes, pos: int, end: int) -> None:
    mask = raw[pos]
    pos += 1
    if mask & 0x20:
        note.period = _pitch(raw[pos] & 127)
        note.instrument_idx = raw[pos + 1]
        pos += 2
    if mask & 0x40:
        for column in COLUMNS:
            setattr(note, column, '')
        if pos + 2 == end:
            note._chain = ()
            code = raw[pos]
            setattr(note, COLUMNS[code >> 6], _effect(code & 31, raw[pos + 1]))
            return
        chain = tuple(raw[i] >> 6 for i in range(pos, end, 2))
        note._chain = () if all(a < b for a, b in zip(chain, chain[1:])) else chain
        for slot in _display_slots(chain):
            code = raw[pos]
            setattr(note, COLUMNS[slot], _effect(code & 31, raw[pos + 1]))
            pos += 2


def decode_pattern(raw: bytes, channels: int) -> Pattern:
    notes: dict[int, dict[int, GDMNote]] = {}
    for row, ch, pos, end in _entries(raw, channels):
        if ch >= 0:
            column = notes.setdefault(ch, {})
            if row not in column:
                column[row] = GDMNote()
            _read_entry(column[row], raw, pos, end)
    pattern = Pattern._from_cells(64, channels, GDMNote, notes)
    setattr(pattern, '_gdm_source', (channels, raw))
    return pattern


def _pack_cell(song: GDMSong, note: GDMNote, ch: int, pitch: int | None) -> bytes:
    mask = ch
    out = bytearray()
    if note.period or note.instrument_idx:
        mask |= 0x20
        old = pitch or 0
        if _pitch(old & 127) != note.period:
            text = song._canonical_note(note.period)
            old = (old & 128) | ((int(text[2]) << 4) + Song.PERIOD_SEQ.index(text[:2]) + 1) if text else 0
        out.extend((old, song._check_cell_instrument(note.instrument_idx)))
    for slot, index in zip(*note._effect_slots()):
        effect = song._canonical_effect(getattr(note, COLUMNS[index]))
        if effect:
            if mask & 0x40:
                out[-2] |= 0x20
            mask |= 0x40
            out.extend((slot << 6 | LETTERS.index(effect[0]), int(effect[1:], 16)))
    return bytes([mask]) + out if out else b''


def encode_pattern(song: GDMSong, pattern: Pattern) -> bytes:
    """Preserve untouched entries, including repeated events, noncanonical pitches and inactive channels."""
    if pattern.n_rows != 64 or pattern.n_channels != song.n_channels:
        raise ValueError("GDM patterns must have 64 rows and match the song's channel count.")
    channels, raw = getattr(pattern, '_gdm_source', (0, b''))
    if channels == song.n_channels and pattern._stored_cells() is not None:
        return raw
    # Compare complete cells. A pitch and its effects can occupy separate packets.
    previous: dict[tuple[int, int], GDMNote] = {}
    pitches: dict[tuple[int, int], int] = {}
    entries: list[list[tuple[int, bytes]]] = [[] for _ in range(64)]
    endings = bytearray(64)
    end = 2
    for row, ch, pos, end in _entries(raw, channels):
        if ch < 0:
            if channels == song.n_channels:
                endings[row] = raw[pos]
            continue
        if ch >= song.n_channels:
            continue
        entries[row].append((ch, raw[pos:end]))
        key = (row, ch)
        _read_entry(previous.setdefault(key, GDMNote()), raw, pos, end)
        if raw[pos] & 0x20:
            pitches[key] = raw[pos + 1]

    cells = cast('dict[tuple[int, int], GDMNote]', {(r, c): cell for c, r, cell in pattern._cells_by_channel()
                                                   if not cell.is_empty()})
    changed = {key for key, cell in cells.items() if key not in previous or
               cell._fields() != previous[key]._fields()}
    changed.update(key for key, cell in previous.items() if key not in cells and not cell.is_empty())
    if not changed and channels == song.n_channels:
        return raw
    out = bytearray()
    for row, packets in enumerate(entries):
        for ch, packet in packets:
            if (row, ch) not in changed:
                out += packet
        for ch in range(song.n_channels):
            key = row, ch
            if key in changed and key in cells:
                out += _pack_cell(song, cells[key], ch, pitches.get(key))
        out.append(endings[row])
    out += raw[end:]
    if len(out) > 65533:
        raise ValueError("GDM pattern length exceeds 65535 bytes.")
    return struct.pack('<H', len(out) + 2) + out


def _pcm(raw: bytes, wide: bool) -> list[array.array[int]]:
    return [pcm_from_le(_flip_sign(raw, wide), wide)]


def _loop(header: bytes | bytearray, frames: int) -> tuple[int, int]:
    """The stored end is one past the exclusive end. Both loop positions count frames."""
    start, end = struct.unpack_from('<II', header, 49)
    end = min(frames, end - 1)
    if header[57] & _LOOP and start < end:
        return start, end - start
    return 0, 0


def decode_sample(header: bytes, body: bytes) -> S3MSample:
    sample = S3MSample()
    sample.name = _decode_padded(header[:32])
    sample.filename = _decode_padded(header[32:44])
    sample.c2spd = struct.unpack_from('<H', header, 58)[0]
    sample.is_16bit = bool(header[57] & _WIDE)
    sample.volume = min(64, header[60]) if header[57] & _VOLUME else 0
    if body:
        sample.instrument_type = 1
        frames = len(body) // (2 if sample.is_16bit else 1)
        sample.repeat_point, sample.repeat_len = _loop(header, frames)
        sample.__dict__['_pending'] = (_pcm, (body, sample.is_16bit), frames)
    setattr(sample, '_gdm_header', header)
    return sample


def _body(sample: S3MSample, idx: int) -> bytes:
    pending = sample.__dict__.get('_pending')
    if pending and pending[0] is _pcm:
        raw, wide = pending[1]
        if wide == sample.is_16bit:
            return bytes(raw)
    waveform = sample.waveform
    if not len(waveform):
        return b''
    if not isinstance(waveform, array.array) or waveform.typecode != ('h' if sample.is_16bit else 'b'):
        waveform = _channel_pcm(waveform, sample.is_16bit, f"Sample {idx} waveform")
    return _flip_sign(le_pcm_bytes(waveform, sample.is_16bit), sample.is_16bit)


def encode_sample(sample: S3MSample, idx: int) -> tuple[bytes, bytes]:
    """Only update fields whose interpreted values changed, including disabled loop metadata."""
    raw: bytes = getattr(sample, '_gdm_header', b'')
    header = bytearray(raw or bytes(62))
    if len(sample.name) > 32 or len(sample.filename) > 12:
        raise ValueError(f"Sample {idx} exceeds GDM's 32-character name or 12-character file name.")
    header[:32] = _stored_text(raw[:32], sample.name, 32)
    header[32:44] = _stored_text(raw[32:44], sample.filename, 12)
    body = _body(sample, idx)
    flags = header[57]
    if not raw or sample.volume != (min(64, header[60]) if flags & _VOLUME else 0):
        header[60] = _check_field(f"Sample {idx} volume", sample.volume, 0, 64)
        flags |= _VOLUME
    old_length = struct.unpack_from('<I', header, 45)[0]
    old_frames = old_length // (2 if flags & _WIDE else 1)
    loop = (sample.repeat_point, sample.repeat_len)
    if loop != _loop(header, old_frames) or sample.length != old_frames:
        start, length = loop
        if start < 0 or length < 0 or start + length > sample.length:
            raise ValueError(f"Sample {idx} loop is outside its waveform.")
        flags = flags | _LOOP if length else flags & ~_LOOP
        struct.pack_into('<II', header, 49, start, start + length + 1)
    header[57] = flags | _WIDE if sample.is_16bit else flags & ~_WIDE
    struct.pack_into('<I', header, 45, _check_field(f"Sample {idx} length", len(body), 0, 0xFFFFFFFF))
    struct.pack_into('<H', header, 58, _check_field(f"Sample {idx} rate", sample.c2spd, 0, 0xFFFF))
    return bytes(header), body
