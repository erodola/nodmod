"""AMF sample headers and lazily decoded 8-bit PCM."""

from __future__ import annotations

import array
import math
from dataclasses import dataclass

from ._amf_probe import ASYLUM_SAMPLE, Header, sample_struct, text_field
from ._amf_tracks import signed
from ._pcm_codec import le_pcm_bytes
from ._song_util import _check_field, _encode_latin1
from .types import S3MSample

_FLIP = bytes(i ^ 128 for i in range(256))


def _decode(raw: bytes, unsigned: bool) -> list[array.array]:
    return [array.array('b', raw.translate(_FLIP) if unsigned else raw)]


def _pcm(sample: S3MSample, unsigned: bool) -> bytes:
    pending = vars(sample).get('_pending')
    if pending and pending[0] is _decode and pending[1][1] == unsigned:
        return pending[1][0]
    if isinstance(sample.waveform, (bytes, bytearray, memoryview)):
        data = bytes(sample.waveform)
    else:
        data = le_pcm_bytes(sample.waveform, False)
    return data.translate(_FLIP) if unsigned else data


def write_text(value: str, original: bytes, width: int, field: str) -> bytes:
    if original and value == text_field(original):
        return original
    raw = _encode_latin1(value, field)
    if len(raw) > width:
        raise ValueError(f"{field} exceeds {width} bytes.")
    return raw.ljust(width, b'\0')


def _asylum_rate(fine: int, transpose: int) -> int:
    eighths = signed(transpose) * 8 + ((fine + 8) % 16 - 8)
    return round(8363 * 2 ** (eighths / 96))


def _asylum_tuning(rate: int) -> tuple[int, int]:
    if rate <= 0:
        raise ValueError("Asylum sample rates must be positive.")
    eighths = round(96 * math.log2(rate / 8363))
    transpose = (eighths + 4) // 8
    _check_field("Asylum transpose", transpose, -128, 127)
    return (eighths - transpose * 8) & 15, transpose & 255


def quantized_rate(rate: int) -> int:
    """Nearest Asylum sample rate, in eighths of a semitone."""
    return _asylum_rate(*_asylum_tuning(rate))


@dataclass(frozen=True)
class _HeaderState:
    raw: bytes
    rate: int
    loop: tuple[int, int, int]
    index: int


def discard_incompatible_header(sample: S3MSample, version: int, dsmi: bool) -> None:
    """A sample copied between layouts cannot reuse its native field offsets."""
    header = vars(sample).get('_amf_header')
    fields = sample_struct(version) if dsmi else ASYLUM_SAMPLE
    if header and len(header.raw) != fields.size:
        del vars(sample)['_amf_header']


def read_samples(data: bytes, h: Header, pos: int, samples: list[S3MSample]) -> int:
    """Parse headers in slot order and read PCM in storage order."""
    dsmi = h.family == 'dsmi'
    fields = sample_struct(h.version) if dsmi else ASYLUM_SAMPLE
    bodies: list[tuple[int, int, int]] = []
    for i in range(h.samples):
        start = h.sample_offset + fields.size * i
        raw = data[start:start + fields.size]
        smp = samples[i]
        if dsmi:
            kind, name, filename, index, length, rate, volume, loop, end = fields.unpack(raw)
            smp.filename = text_field(filename)
            if not kind:
                length = 0
        else:
            name, fine, volume, transpose, length, loop, repeat = fields.unpack(raw)
            index = i + 1
            rate = _asylum_rate(fine, transpose)
            end = loop + repeat if repeat > 2 else 0
        smp.name = text_field(name)
        smp.volume = min(volume, 64)
        smp.c2spd = rate
        if length:
            smp.instrument_type = 1
            bodies.append((index, i, length))
            if 0 <= loop < min(end, length):
                smp.repeat_point = loop
                smp.repeat_len = min(end, length) - loop
        vars(smp)['_amf_header'] = _HeaderState(raw, rate, (length, smp.repeat_point, smp.repeat_len), index)
    for _, slot, length in sorted(bodies):
        vars(samples[slot])['_pending'] = (_decode, (data[pos:pos + length], dsmi), length)
        pos += length
    return pos


def write_samples(samples: list[S3MSample], version: int, dsmi: bool) -> tuple[bytes, bytes]:
    """Build the headers and PCM streams, retaining gaps in the sample bank."""
    headers = bytearray()
    bodies: list[bytes] = []
    fields = sample_struct(version) if dsmi else ASYLUM_SAMPLE
    # Retain physical PCM order when samples move between slots. New data
    # follows surviving blocks. The index is one-based and excludes empty slots.
    slots = [i for i, smp in enumerate(samples) if smp.length]
    if dsmi:
        slots.sort(key=lambda i: getattr(vars(samples[i]).get('_amf_header'), 'index', 0) or 256)
    positions = {i: k for k, i in enumerate(slots, 1)}
    for i, smp in enumerate(samples):
        label = f"Sample {i + 1}"
        if smp.is_16bit or smp.is_stereo or smp.is_adlib:
            raise ValueError(f"{label} must be 8-bit mono PCM.")
        original: _HeaderState | None = vars(smp).get('_amf_header')
        if original and len(original.raw) != fields.size:
            original = None
        raw = original.raw if original else bytes(fields.size)
        length = _check_field(f"{label} length", smp.length, 0, 65535 if dsmi and version < 10 else 0xFFFFFFFF)
        volume = _check_field(f"{label} volume", smp.volume, 0, 64)
        loop, repeat = smp.repeat_point, smp.repeat_len
        _check_field(f"{label} loop start", loop, 0, length)
        _check_field(f"{label} loop length", repeat, 0, length - loop)
        keep_loop = original and original.loop == (length, loop, repeat)
        rate = smp.c2spd
        if dsmi:
            _check_field(f"{label} sample rate", rate, 0, 65535)
            kind, name, filename, index, size, _, vol, old_loop, old_end = fields.unpack(raw)
            if keep_loop:
                loop, end = old_loop, old_end
            else:
                end = loop + repeat if repeat else 0
            if length or not original or original.loop[0]:
                kind, index, size = int(bool(length)), positions.get(i, 0), length
            headers += fields.pack(kind, write_text(smp.name, name, 32, label),
                                   write_text(smp.filename, filename, 13, f"{label} filename"), index,
                                   size, rate, vol if volume == min(vol, 64) else volume, loop, end)
        else:
            name, fine, vol, transpose, _, old_loop, old_repeat = fields.unpack(raw)
            if not original or rate != original.rate:
                fine, transpose = _asylum_tuning(rate)
            if keep_loop:
                loop, repeat = old_loop, old_repeat
            headers += fields.pack(write_text(smp.name, name, 22, label), fine,
                                   vol if volume == min(vol, 64) else volume, transpose, length, loop, repeat)
    for i in slots:
        bodies.append(_pcm(samples[i], dsmi))
    return bytes(headers), b''.join(bodies)
