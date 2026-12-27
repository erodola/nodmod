"""PSM sample directory fields and lazy mono PCM."""
from __future__ import annotations

import array
import struct
from dataclasses import dataclass

from ._psm_probe import Block, dword, word
from ._song_util import _check_field, _decode_padded, _encode_latin1
from .ptmsong import _decode_pcm, _encode_pcm
from .types import S3MSample


@dataclass(frozen=True)
class Fields:
    name: int
    name_size: int
    slot: int
    volume: int
    rate: int


_FIELDS = {
    'old': Fields(13, 24, 45, 61, 62),
    'file': Fields(13, 33, 52, 68, 73),
    'sinaria': Fields(17, 33, 56, 73, 78),
}


def _decode(raw: bytes, flags: int) -> list[array.array[int]]:
    if flags & 16:
        pcm = array.array('b', raw)
    else:
        pcm = _decode_pcm(raw, False)
    if flags & 8:
        pcm = array.array('b', bytes(x ^ 128 for x in pcm.tobytes()))
    return [pcm]


def _encode(smp: S3MSample, flags: int) -> bytes:
    pending = smp.__dict__.get('_pending')
    if pending and pending[0] is _decode and pending[1][1] == flags:
        raw: bytes = pending[1][0]
        return raw
    if smp.is_16bit or getattr(smp.waveform, 'itemsize', 1) != 1:
        raise ValueError('PSM samples require 8-bit PCM.')
    pcm = array.array('b', smp.waveform)
    if flags & 8:
        pcm = array.array('b', bytes(x ^ 128 for x in pcm.tobytes()))
    return pcm.tobytes() if flags & 16 else _encode_pcm(pcm, False)


def _volume(value: int, old: bool) -> int:
    return min(64, value if old else (value + 1) // 2)


def _loop(h: bytes, dialect: str) -> tuple[int, int]:
    if not h[47 if dialect == 'old' else 0] & 128:
        return 0, 0
    pos = 48 if dialect == 'old' else _FIELDS[dialect].slot + 2
    length, start, end = struct.unpack_from('<III', h, pos)
    if dialect == 'file':
        end += 1
    end = min(end, length)
    return (start, end - start) if end > start else (0, 0)


def read_sample(data: bytes, block: Block, dialect: str) -> S3MSample:
    f = _FIELDS[dialect]
    old = dialect == 'old'
    h = data[block.start:block.start + (64 if old else 96)]
    start = dword(h, 37) if old else block.start + 96
    length = dword(h, 48 if old else f.slot + 2)
    raw = data[start:start + length]
    sample = S3MSample()
    sample.name = _decode_padded(h[f.name:f.name + f.name_size])
    sample.filename = _decode_padded(h[:13] if old else h[1:9])
    sample.volume = _volume(h[f.volume], old)
    sample.c2spd = word(h, f.rate)
    sample.repeat_point, sample.repeat_len = _loop(h, dialect)
    sample.instrument_type = int(bool(length))
    sample.__dict__['_psm_dialect'] = dialect
    sample.__dict__['_psm_header'] = h
    if not old:
        sample.__dict__['_psm_tail'] = data[start + length:block.end]
    if length:
        sample.__dict__['_pending'] = (_decode, (raw, h[47] & 24 if old else 0), length)
    return sample


def _put_text(h: bytearray, start: int, size: int, value: str, what: str) -> None:
    if _decode_padded(h[start:start + size]) != value:
        encoded = _encode_latin1(value, what)
        if len(encoded) > size:
            raise ValueError(f'{what} exceeds {size} bytes.')
        h[start:start + size] = encoded.ljust(size, b'\0')


def write_sample(sample: S3MSample, slot: int, dialect: str, offset: int = 0) -> tuple[bytes, bytes]:
    old = dialect == 'old'
    f = _FIELDS[dialect]
    # A copied sample can come from either of the other two header layouts.
    source = sample.__dict__.get('_psm_header') if sample.__dict__.get('_psm_dialect') == dialect else None
    h = bytearray(source if source else bytes(64 if old else 96))
    if not source:
        if old:
            h[60] = 0x70
        else:
            width = 4 if dialect == 'file' else 8
            prefix = b'I' if width == 4 else b'INS'
            h[9:9 + width] = (prefix + str(slot - 1).encode('ascii')).ljust(width)
            h[f.slot - 1] = 255
    body = _encode(sample, h[47] & 24 if old else 0)
    _put_text(h, f.name, f.name_size, sample.name, 'PSM sample name')
    _put_text(h, 0 if old else 1, 13 if old else 8, sample.filename, 'PSM sample filename')
    if _volume(h[f.volume], old) != sample.volume:
        volume = _check_field('PSM sample volume', sample.volume, 0, 64)
        h[f.volume] = volume if old else max(0, volume * 2 - 1)
    struct.pack_into('<H', h, f.rate, _check_field('PSM sample rate', sample.c2spd, 0, 65535))
    struct.pack_into('<H', h, f.slot, slot if old else slot - 1)
    if old:
        struct.pack_into('<I', h, 37, offset if body else 0)
    pos = 48 if old else f.slot + 2
    if len(body) != dword(bytes(h), pos) or (sample.repeat_point, sample.repeat_len) != _loop(bytes(h), dialect):
        start, length = sample.repeat_point, sample.repeat_len
        if start < 0 or length < 0 or start + length > len(body):
            raise ValueError(f'PSM sample {slot} loop outside the waveform.')
        flags = 47 if old else 0
        h[flags] = (h[flags] & 127) | (128 if length else 0)
        end = start + length - int(dialect == 'file') if length else 0
        struct.pack_into('<III', h, pos, len(body), start, end)
    return bytes(h), body + (sample.__dict__.get('_psm_tail', b'') if source else b'')


def slots(samples: list[S3MSample], original: list[int]) -> list[int]:
    """Keep the original slot order and append newly populated slots."""
    known = set(original)
    return original + [i for i, s in enumerate(samples, 1) if i not in known and (
        s.length or s.name or s.filename or s.volume != 64 or s.c2spd != 8363)]
