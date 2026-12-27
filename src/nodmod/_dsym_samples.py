"""Digital Symphony's sample descriptors, packed data and lazy signed waveforms."""
from __future__ import annotations

import array
import sys
from dataclasses import dataclass

from ._dsym_packing import Budget, lzw, sigma_delta
from ._dsym_probe import Header
from ._song_util import _encode_latin1, _int_in_range
from .types import Sample


def _expand(code: int) -> int:
    """The log byte has the sign at the low end and a three-bit exponent."""
    level = ((132 + (code & 30) * 4) << (code >> 5)) - 132
    return level if code & 1 else -(level or 1)


_LOG = tuple(_expand(i) for i in range(256))
_DELTA_LOG = tuple(_LOG[2 * (i - 128) + 1 if i >= 128 else 2 * (127 - i)] for i in range(256))
_OFFSET = bytes(x ^ 128 for x in range(256))


@dataclass(frozen=True)
class _Source:
    codec: int
    frames: int
    raw: bytes


def _decode(source: _Source) -> tuple[array.array[int]]:
    codec, frames, raw = source.codec, source.frames, source.raw
    if codec == 0:
        return (array.array('h', map(_LOG.__getitem__, raw)),)
    if codec == 1:
        deltas, _ = lzw(raw, 0, frames)
        value = 0
        decoded = bytearray()
        for delta in deltas:
            value = (value + delta) & 255
            decoded.append(value)
        return (array.array('b', bytes(decoded)),)
    if codec == 2:
        return (array.array('b', raw),)
    if codec == 3:
        pcm = array.array('h', raw)
        if sys.byteorder == 'big':
            pcm.byteswap()
        return (pcm,)
    linear, _ = sigma_delta(raw, 0, frames)
    if codec == 4:
        return (array.array('b', linear.translate(_OFFSET)),)
    return (array.array('h', map(_DELTA_LOG.__getitem__, linear)),)


def _sample_end(data: bytes, pos: int, codec: int, frames: int, budget: Budget) -> int:
    """Locate the next descriptor without allocating the decoded waveform."""
    if codec in (1, 4, 5):
        budget.charge(frames * (2 if codec == 5 else 1))
        unpack = lzw if codec == 1 else sigma_delta
        return unpack(data, pos, frames, scan=True)[1]
    if codec == 0:
        budget.charge(frames * 2)
    elif codec not in (2, 3):
        raise ValueError(f"Unknown DSym sample encoding {codec}.")
    end = pos + frames * (2 if codec == 3 else 1)
    if end > len(data):
        raise ValueError("Truncated DSym sample data.")
    return end


def read_samples(data: bytes, pos: int, h: Header, budget: Budget) -> tuple[list[Sample], int]:
    samples: list[Sample] = []
    for tag, frames in h.samples:
        smp = Sample()
        samples.append(smp)
        end = pos + (tag & 127)
        if end > len(data):
            raise ValueError("Truncated DSym sample name.")
        smp.name = data[pos:end].decode('latin-1')
        pos = end
        if tag & 128:
            continue
        if pos + 8 + bool(frames) > len(data):
            raise ValueError("Truncated DSym sample header.")
        start = int.from_bytes(data[pos:pos + 3], 'little') * 2
        length = int.from_bytes(data[pos + 3:pos + 6], 'little') * 2
        if length > 2:
            if start + length > frames:
                raise ValueError("DSym sample loop extends beyond its waveform.")
            smp.repeat_point, smp.repeat_len = start, length
        smp.volume = _int_in_range("DSym sample volume", data[pos + 6], 0, 64)
        smp.finetune = data[pos + 7] & 15
        smp.__dict__['_dsym_header'] = data[pos:pos + 8]
        pos += 8
        if frames:
            codec = data[pos]
            pos += 1
            end = _sample_end(data, pos, codec, frames, budget)
            source = _Source(codec, frames, data[pos:end])
            smp.__dict__['_dsym_source'] = source
            smp.__dict__['_pending'] = _decode, (source,), frames
            pos = end
    return samples, pos


def is_wide(smp: Sample) -> bool:
    if '_pending' in smp.__dict__:
        return smp.__dict__['_dsym_source'].codec in (0, 3, 5)
    return smp.waveform.typecode == 'h'


def _audio(smp: Sample) -> bytes:
    """Keep the original byte stream after inspection as well as a lazy save."""
    source: _Source | None = smp.__dict__.get('_dsym_source')
    if source and source.frames == smp.length:
        if ('_pending' in smp.__dict__ or
                ((source.codec in (0, 3, 5)) == is_wide(smp) and smp.waveform == _decode(source)[0])):
            return bytes([source.codec]) + source.raw
    if is_wide(smp):
        pcm = smp.waveform
        if sys.byteorder == 'big':
            pcm = array.array('h', pcm)
            pcm.byteswap()
        return b'\x03' + pcm.tobytes()
    return b'\x02' + array.array('b', smp.waveform).tobytes()


def _words(value: int) -> bytes:
    value = _int_in_range("DSym sample length or loop point", value, 0, 0x1FFFFFE)
    if value & 1:
        raise ValueError("DSym sample lengths and loop points must be even numbers of frames.")
    return (value // 2).to_bytes(3, 'little')


def write_samples(samples: list[Sample]) -> tuple[bytes, bytes]:
    descriptors = bytearray()
    payload = bytearray()
    for smp in samples:
        name = _encode_latin1(smp.name, "DSym sample name")
        if len(name) > 127:
            raise ValueError("DSym sample names occupy at most 127 bytes.")
        payload.extend(name)
        original: bytes = smp.__dict__.get('_dsym_header', b'')
        frames = smp.length
        start, length = smp.repeat_point, smp.repeat_len
        volume = _int_in_range("DSym sample volume", smp.volume, 0, 64)
        tune = _int_in_range("DSym sample finetune", smp.finetune, 0, 15)
        if not (original or frames or start or length or tune or volume != 64):
            descriptors.append(128 | len(name))
            continue
        descriptors.append(len(name))
        descriptors.extend(_words(frames))
        if not (start or length) and original and int.from_bytes(original[3:6], 'little') <= 1:
            payload.extend(original[:6])  # the two disabled loop encodings
        else:
            if start + length > frames:
                raise ValueError("DSym sample loop extends beyond its waveform.")
            payload.extend(_words(start))
            payload.extend(_words(length))
        payload.append(volume)
        payload.append(original[7] if original and original[7] & 15 == tune else tune if tune < 8 else tune + 240)
        if frames:
            payload.extend(_audio(smp))
    return bytes(descriptors), bytes(payload)
