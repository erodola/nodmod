"""Sample descriptors and lazy interleaved audio. SAM2 PCM is little-endian."""
from __future__ import annotations

import array
import struct
import sys

from ._graoumf_probe import dword, word
from ._song_util import _check_field, _decode_padded, _stored_text
from .types import S3MSample, Sample, _PlanarSample


class _StereoSample(S3MSample, _PlanarSample):
    """Either channel may be requested first."""


def _decode(raw: bytes, wide: bool, stereo: bool, little: bool) -> list[array.array[int]]:
    pcm = array.array('h' if wide else 'b', raw)
    if wide and little != (sys.byteorder == 'little'):
        pcm.byteswap()
    return [pcm[::2], pcm[1::2]] if stereo else [pcm]


def _encode(smp: S3MSample, little: bool) -> bytes:
    pending = vars(smp).get('_pending')
    if pending and pending[0] is _decode and pending[1][1:] == (smp.is_16bit, smp.is_stereo, little):
        raw: bytes = pending[1][0]
        return raw
    code = 'h' if smp.is_16bit else 'b'
    left = smp.waveform
    if isinstance(left, (bytes, bytearray, memoryview)):
        left = _decode(bytes(left), smp.is_16bit, False, True)[0]
    if getattr(left, 'typecode', code) != code:
        raise ValueError('Graoumf sample width and PCM type disagree.')
    pcm = array.array(code, left)
    if smp.is_stereo:
        right = smp.waveform_right
        if right is None or len(right) != len(pcm) or getattr(right, 'typecode', code) != code:
            raise ValueError('GT2 stereo samples require two equal-length channels of the same width.')
        stereo = array.array(code, [0]) * (2 * len(pcm))
        stereo[::2], stereo[1::2] = pcm, array.array(code, right)
        pcm = stereo
    if smp.is_16bit and little != (sys.byteorder == 'little'):
        pcm.byteswap()
    return pcm.tobytes()


def _volume(value: int) -> int:
    return min(64, (value + 2) // 4)


def _loop(start: int, length: int, frames: int, kind: int) -> tuple[int, int, int]:
    if start >= frames or not kind or not length:
        return 0, 0, Sample.LOOP_NONE
    return start, min(length, frames - start), kind


def read_sample(h: bytes, raw: bytes, layout: str, tail: bytes = b'') -> S3MSample:
    """Read one bounded header and its PCM payload, keeping original loop and gain precision."""
    modern = layout == 'SAM2'
    gtk = layout.startswith('GTK')
    if gtk:
        name = h[:32 if layout == 'GTK1' else 28]
        wide, stereo = layout != 'GTK1' and word(h, len(h) - 20) == 2, False
        rate = 8363 if layout == 'GTK1' else word(h, len(h) - 18)
        _, start, length, volume, fine = struct.unpack_from('>3IHh', h, len(h) - 16)
        kind = Sample.LOOP_FORWARD if start + length > 2 else Sample.LOOP_NONE
    elif modern:
        name = h[10:38]
        wide, stereo = word(h, 40) == 16, word(h, 44) == 2
        volume, flags = word(h, 48), word(h, 52)
        rate, fine = dword(h, 62), 0
        start, length = dword(h, 70), dword(h, 74)
        kind = (Sample.LOOP_PINGPONG if flags & 2 else Sample.LOOP_FORWARD) if flags & 1 else Sample.LOOP_NONE
    else:
        name = h[10:38]
        flags = word(h, 38)
        wide, stereo = word(h, 42) == 16, bool(flags & 1)
        rate, _, start, length, volume, fine = struct.unpack_from('>H3IHh', h, 44)
        # A two-byte sentinel is common in old sample blocks, even when
        # there is no loop. The threshold is in bytes for both widths.
        kind = Sample.LOOP_PINGPONG if flags & 2 else Sample.LOOP_FORWARD
        if start + length <= 2:
            kind = Sample.LOOP_NONE
    stride = (1 + wide) * (1 + stereo)
    frames = len(raw) // stride
    if not modern:
        start, length = start // stride, length // stride
    sample = _StereoSample() if stereo else S3MSample()
    sample.name, sample.volume, sample.finetune = _decode_padded(name), _volume(volume), fine
    sample.is_16bit, sample.is_stereo = wide, stereo
    sample.c2spd = rate
    sample.instrument_type = int(bool(frames))
    loop = _loop(start, length, frames, kind)
    sample.repeat_point, sample.repeat_len, kind = loop
    if not gtk:
        vars(sample)['loop_type'] = kind
    vars(sample)['_graoumf'] = (layout, h, tail, frames, stride, loop)
    if frames:
        vars(sample)['_pending'] = (_decode, (raw, wide, stereo, modern), frames)
    else:
        sample.waveform = array.array('h' if wide else 'b')
        if stereo:
            sample.waveform_right = sample.waveform[:]
    return sample


def write_sample(smp: S3MSample, slot: int, layout: str) -> tuple[bytes, bytes]:
    """Return a descriptor and payload. Byte-oriented loops follow a changed frame width."""
    gtk = layout.startswith('GTK')
    modern = layout == 'SAM2'
    original = vars(smp).get('_graoumf')
    if original and layout != original[0]:
        original = None
    hsize = (48 if layout in ('GTK1', 'GTK2') else 64) if gtk else (86 if modern else 64)
    h = bytearray(original[1] if original else bytes(hsize))
    if gtk and smp.is_stereo:
        raise ValueError('GTK stores mono samples.')
    if layout == 'GTK1' and (smp.is_16bit or smp.c2spd not in (0, 8363)):
        raise ValueError('GTK v1 stores only 8-bit samples at 8363 Hz.')
    raw = _encode(smp, modern)
    stride = (1 + smp.is_16bit) * (1 + smp.is_stereo)
    frames = len(raw) // stride
    start, length = smp.repeat_point, smp.repeat_len
    kind = getattr(smp, 'loop_type', Sample.LOOP_FORWARD) if length else Sample.LOOP_NONE
    if min(start, length) < 0 or start + length > frames:
        raise ValueError(f'Graoumf sample {slot} loop extends past its waveform.')
    loop = start, length, kind
    keep = original and original[3:] == (frames, stride, loop)
    if not modern:
        start, length = start * stride, length * stride
        if length and start + length <= 2:
            raise ValueError('A legacy Graoumf loop must end beyond byte two.')
    pos = 0 if gtk else 10
    size = 32 if layout == 'GTK1' else 28
    if len(smp.name) > size:
        raise ValueError(f'Graoumf sample names have at most {size} characters.')
    h[pos:pos + size] = _stored_text(bytes(h[pos:pos + size]), smp.name, size)
    volume = _check_field('Graoumf volume', smp.volume, 0, 64)
    rate = _check_field('Graoumf rate', smp.c2spd, 0, 0xFFFFFFFF if modern else 65535)
    fine = _check_field('Graoumf finetune', smp.finetune, -32768, 32767)
    if gtk:
        gain = len(h) - 4
        if layout != 'GTK1':
            if not original and len(h) == 64:
                struct.pack_into('>H', h, 42, 65535)
            if frames or not original or word(h, len(h) - 20) == 2 or smp.is_16bit:
                struct.pack_into('>H', h, len(h) - 20, stride)
            struct.pack_into('>H', h, len(h) - 18, rate)
        if not keep:
            struct.pack_into('>3I', h, len(h) - 16, len(raw), start, length)
        struct.pack_into('>h', h, len(h) - 2, fine)
    elif modern:
        gain = 48
        if fine:
            raise ValueError('SAM2 has no legacy finetune field.')
        if not original:
            struct.pack_into('>3H', h, 40, 8, 1, 1)
            struct.pack_into('>H', h, 46, 65535)
            struct.pack_into('>H', h, 54, 48)
            struct.pack_into('>H', h, 60, 65535)
            struct.pack_into('>HI', h, 80, 512, len(h))
        struct.pack_into('>H', h, 40, 16 if smp.is_16bit else 8)
        struct.pack_into('>H', h, 44, 1 + smp.is_stereo)
        struct.pack_into('>I', h, 62, rate)
        if not keep:
            flags = word(h, 52) & ~3
            if length:
                flags |= 3 if kind == Sample.LOOP_PINGPONG else 1
            struct.pack_into('>H', h, 52, flags)
            struct.pack_into('>3I', h, 66, frames, start, length)
    else:
        gain = 58
        if not original:
            struct.pack_into('>H', h, 40, 65535)
        # 8-bit stereo and 16-bit mono have identical frame widths.
        flags = (word(h, 38) & ~1) | int(smp.is_stereo)
        if not keep:
            flags = (flags & ~2) | (2 if kind == Sample.LOOP_PINGPONG else 0)
            struct.pack_into('>3I', h, 46, len(raw), start, length)
        struct.pack_into('>H', h, 38, flags)
        struct.pack_into('>2H', h, 42, 16 if smp.is_16bit else 8, rate)
        struct.pack_into('>h', h, 60, fine)
    if _volume(word(h, gain)) != volume:
        struct.pack_into('>H', h, gain, volume * 4)
    if not gtk:
        if original:
            raw += original[2]
        struct.pack_into('>4sIH', h, 0, layout.encode('ascii'), len(h) + len(raw), slot)
    return bytes(h), raw


def occupied(sample: S3MSample) -> bool:
    return bool(sample.length or sample.name or sample.volume != 64 or sample.c2spd != 8363 or sample.finetune
                or sample.is_16bit or sample.is_stereo)
