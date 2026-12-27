"""DSIK packed events and mono PCM chunks."""
from __future__ import annotations

import array
import struct
from typing import cast

from ._song_util import _check_field, _decode_padded, _stored_text
from .song import Song
from .types import Pattern, S3MNote, S3MSample

_FLIP = bytes(i ^ 128 for i in range(256))


def read_pattern(data: bytes, channels: int) -> Pattern:
    notes: dict[int, dict[int, S3MNote]] = {}
    pos = 2
    for row in range(64):
        while True:
            if pos == len(data):
                raise ValueError(f"DSM pattern ends inside row {row}.")
            mask = data[pos]
            pos += 1
            if not mask:
                break
            channel = mask & 15
            size = (mask >> 5).bit_count() + 2 * bool(mask & 16)
            if channel >= channels or not size or pos + size > len(data):
                raise ValueError(f"Invalid DSM event in row {row}, channel {channel}.")
            cell = notes.setdefault(channel, {}).setdefault(row, S3MNote())
            if mask & 128:
                n = data[pos]
                if 1 <= n <= 120:
                    cell.period = Song.PERIOD_SEQ[(n - 1) % 12] + str((n - 1) // 12)
                elif n:
                    raise ValueError(f"Unsupported DSM note {n} in row {row}.")
                pos += 1
            if mask & 64:
                cell.instrument_idx = data[pos]
                pos += 1
            if mask & 32:
                cell.volume = min(data[pos], 64)
                pos += 1
            if mask & 16:
                command, value = data[pos:pos + 2]
                if command > 15:
                    raise ValueError(f"Unsupported DSM command {command:#x} in row {row}.")
                cell.effect = f'{command:X}{value:02X}'
                pos += 2
    if pos != len(data):
        raise ValueError("Unexpected data after DSM row 63.")
    pattern = Pattern._from_cells(64, channels, S3MNote, notes)
    # Keep unusual event order and split masks until the pattern changes.
    pattern.__dict__['_dsm_encoding'] = (pack_pattern(pattern), data)
    return pattern


def pack_pattern(pattern: Pattern) -> bytes:
    if pattern.n_rows != 64:
        raise ValueError("DSM patterns must have 64 rows.")
    out = bytearray(2)
    last = 0
    for row, ch, note in pattern._cells_by_row(False):
        cell = cast(S3MNote, note)
        volume = cell.volume
        if not (cell.period or cell.instrument_idx or cell.effect or volume is not None and volume >= 0):
            continue
        out.extend(bytes(row - last))
        last = row
        at = len(out)
        out.append(ch)
        if cell.period:
            out[at] |= 128
            out.append(Song._note_number(cell.period) + 1)
        if cell.instrument_idx:
            out[at] |= 64
            out.append(_check_field('DSM sample number', cell.instrument_idx, 1, 255))
        if volume is not None and volume >= 0:
            out[at] |= 32
            out.append(_check_field('DSM volume', volume, 0, 64))
        if cell.effect:
            if len(cell.effect) != 3 or any(c not in '0123456789ABCDEF' for c in cell.effect.upper()):
                raise ValueError(f"Invalid DSM effect {cell.effect!r}.")
            out[at] |= 16
            out.extend((int(cell.effect[0], 16), int(cell.effect[1:], 16)))
    out.extend(bytes(64 - last))
    struct.pack_into('<H', out, 0, len(out))
    original = getattr(pattern, '_dsm_encoding', None)
    if original and original[0] == out:
        return bytes(original[1])
    return bytes(out)


def _pcm(raw: bytes, signed: bool) -> tuple[array.array[int]]:
    return (array.array('b', raw if signed else raw.translate(_FLIP)),)


def read_sample(data: bytes) -> S3MSample:
    smp = S3MSample()
    smp.filename = _decode_padded(data[:13])
    smp.name = _decode_padded(data[36:64])
    flags, volume, length, start, end = struct.unpack_from('<HBIII', data, 13)
    smp.volume = min(volume, 64)
    smp.c2spd = int.from_bytes(data[32:34], 'little')
    smp.instrument_type = int(bool(length))
    if flags & 1 and start < min(end, length):
        smp.repeat_point = start
        smp.repeat_len = min(end, length) - start
    if length:
        smp.__dict__['_pending'] = (_pcm, (data[64:64 + length], bool(flags & 2)), length)
    smp.__dict__['_dsm_header'] = data[:64]
    smp.__dict__['_dsm_tail'] = data[64 + length:]
    smp.__dict__['_dsm_loop'] = (length, smp.repeat_point, smp.repeat_len)
    return smp


def pack_sample(smp: S3MSample) -> bytes:
    if smp.is_16bit or smp.is_stereo or smp.is_adlib or smp.pack:
        raise ValueError("DSM requires uncompressed 8-bit mono PCM.")
    header = bytearray(getattr(smp, '_dsm_header', bytes(64)))
    header[:13] = _stored_text(bytes(header[:13]), smp.filename, 13)
    header[36:64] = _stored_text(bytes(header[36:64]), smp.name, 28)
    if min(header[15], 64) != smp.volume:
        header[15] = _check_field('DSM sample volume', smp.volume, 0, 64)
    struct.pack_into('<H', header, 32, _check_field('DSM sample rate', smp.c2spd, 0, 65535))
    length = smp.length
    if (length, smp.repeat_point, smp.repeat_len) != getattr(smp, '_dsm_loop', None):
        start = smp.repeat_point if smp.repeat_len else 0
        if not 0 <= start <= start + smp.repeat_len <= length:
            raise ValueError("DSM loop exceeds sample bounds.")
        header[13] = (header[13] & 2) | int(bool(smp.repeat_len))
        struct.pack_into('<III', header, 16, length, start, start + smp.repeat_len)
    pending = smp.__dict__.get('_pending')
    if pending and pending[0] is _pcm:
        raw = pending[1][0]
    else:
        raw = bytes(smp.waveform)
        if len(raw) != length:
            raise ValueError("DSM requires one byte per sample frame.")
        if not header[13] & 2:
            raw = raw.translate(_FLIP)
    return bytes(header) + raw + getattr(smp, '_dsm_tail', b'')
