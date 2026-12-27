"""GT2 keyboard maps and numbered envelope programs."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

from ._graoumf_probe import word
from ._song_util import _check_field, _decode_padded, _stored_text


@dataclass
class GT2Instrument:
    """A GT2 instrument, independent of sample numbering.

    Each of 128 keyboard entries is a signed semitone offset and a 1-based
    sample slot (0 for none). Volume 256 gives full gain. Panning is -1
    for the channel default, otherwise 0 (left) to 4095 (right).
    An envelope number of zero leaves that modulation off. Extended
    instruments may hold volume_points as (tick, level) pairs, 0–4096.
    """

    name: str = ''
    volume: int = 256
    panning: int = -1
    volume_envelope: int = 0
    tone_envelope: int = 0
    panning_envelope: int = 0
    keyboard: list[tuple[int, int]] = field(default_factory=lambda: [(0, 0)] * 128)
    volume_points: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class GT2Envelope:
    """Native envelope program, with key-off offset in bytes from its first opcode.

    Keep commands as bytes so waits, jumps and counter loops survive edits.
    A single zero is the end instruction.
    """

    name: str = ''
    key_off: int = 0
    data: bytes = b'\0'


def read_instrument(h: bytes) -> GT2Instrument:
    gain, pan, volume, tone, balance = struct.unpack_from('>Hh3H', h, 40)
    keyboard = [(offset, slot) for slot, offset in struct.iter_unpack('>Bb', h[60:316])]
    inst = GT2Instrument(_decode_padded(h[10:38]), gain, pan, volume, tone, balance, keyboard)
    if len(h) >= 700 and word(h, 58) == 2:
        tick = 0
        count = word(h, 418)
        if count <= 64:
            for i in range(count):
                duration, value = struct.unpack_from('>2H', h, 444 + 4 * i)
                inst.volume_points.append((tick, value))
                tick += duration
    vars(inst)['_original'] = h
    vars(inst)['_points'] = tuple(inst.volume_points)
    return inst


def write_instrument(inst: GT2Instrument, slot: int) -> bytes:
    if len(inst.name) > 28 or len(inst.keyboard) != 128:
        raise ValueError(f'GT2 instrument {slot} requires a name of at most 28 characters and 128 keys.')
    h = bytearray(vars(inst).get('_original', bytes(316)))
    struct.pack_into('>4sIH', h, 0, b'INST', len(h), slot)
    h[10:38] = _stored_text(bytes(h[10:38]), inst.name, 28)
    struct.pack_into('>Hh3H', h, 40, _check_field('GT2 instrument volume', inst.volume, 0, 65535),
                     _check_field('GT2 instrument panning', inst.panning, -1, 4095),
                     *(_check_field('GT2 envelope number', number, 0, 255)
                       for number in (inst.volume_envelope, inst.tone_envelope, inst.panning_envelope)))
    for i, (offset, sample) in enumerate(inst.keyboard):
        struct.pack_into('>Bb', h, 60 + 2 * i, _check_field('GT2 keyboard sample', sample, 0, 255),
                         _check_field('GT2 keyboard transposition', offset, -128, 127))
    points = inst.volume_points
    if tuple(points) != vars(inst).get('_points', ()):
        if len(h) < 700 or word(h, 58) != 2:
            raise ValueError('Inline volume points require an extended GT2 instrument.')
        if len(points) > 64 or points and points[0][0] != 0:
            raise ValueError('Use at most 64 GT2 volume points, starting at tick 0.')
        struct.pack_into('>H', h, 418, len(points))
        for i, (tick, value) in enumerate(points):
            if i + 1 < len(points):
                delta = _check_field('GT2 point spacing', points[i + 1][0] - tick, 1, 65535)
                struct.pack_into('>H', h, 444 + 4 * i, delta)
            struct.pack_into('>H', h, 446 + 4 * i, _check_field('GT2 point level', value, 0, 4096))
    return bytes(h)


def read_envelope(h: bytes) -> GT2Envelope:
    env = GT2Envelope(_decode_padded(h[10:30]), word(h, 30), h[32:])
    vars(env)['_name'] = h[10:30]
    return env


def write_envelope(env: GT2Envelope, tag: bytes, slot: int) -> bytes:
    if len(env.name) > 20 or not isinstance(env.data, bytes):
        raise ValueError('GT2 envelopes require a name of at most 20 characters and a byte program.')
    raw = _stored_text(vars(env).get('_name'), env.name, 20)
    return struct.pack('>4sIH20sH', tag, len(env.data) + 32, _check_field('GT2 envelope number', slot, 1, 255),
                       raw, _check_field('GT2 key-off offset', env.key_off, 0, 65535)) + env.data
