"""Amiga IFF 8SVX sample files: reading and writing (#236).

An 8SVX file is an IFF ``FORM`` of type ``8SVX`` holding big-endian chunks:

- ``VHDR`` (20 bytes): ``oneShotHiSamples``, ``repeatHiSamples``, ``samplesPerHiCycle`` (32-bit),
  ``samplesPerSec`` (16-bit), ``ctOctave``, ``sCompression`` (8-bit) and ``volume`` (16.16 fixed
  point: ``0x10000`` is full volume);
- ``NAME``: the sample's name;
- ``CHAN`` (optional, 32-bit): 2 left, 4 right, 6 stereo (the left channel's data, then the right one's);
- ``BODY``: signed 8-bit PCM, or Fibonacci-delta coded data when ``sCompression`` is 1.

The loop is ``repeatHiSamples`` frames long and starts after the ``oneShotHiSamples`` frames;
a loop length of 0 means no loop. Every chunk is padded to an even length.
"""

from __future__ import annotations

import array
import struct
from dataclasses import dataclass, field

FULL_VOLUME = 0x10000
_FIBONACCI = (-34, -21, -13, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 13, 21)
_CHAN_STEREO = 6


def is_8svx(data: bytes) -> bool:
    """True when ``data`` starts as an IFF 8SVX file (``FORM....8SVX``)."""
    return len(data) >= 12 and data[:4] == b'FORM' and data[8:12] == b'8SVX'


@dataclass
class Svx:
    """A decoded 8SVX sample: one array of signed 8-bit frames per channel (1 or 2)."""
    channels: list[array.array]
    rate: int
    name: str = ''
    volume: int = FULL_VOLUME            # 16.16 fixed point
    loop_start: int = 0
    loop_length: int = 0                 # 0: no loop
    warnings: list[str] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return len(self.channels[0])


def _fibonacci_delta(body: bytes) -> bytes:
    """Decode Fibonacci-delta data: a pad byte, the first value, then two 4-bit codes a byte (high one first)."""
    if len(body) < 2:
        return b''
    x = body[1]
    out = bytearray(2 * (len(body) - 2))
    i = 0
    for byte in body[2:]:
        x = (x + _FIBONACCI[byte >> 4]) & 0xFF
        out[i] = x
        x = (x + _FIBONACCI[byte & 0x0F]) & 0xFF
        out[i + 1] = x
        i += 2
    return bytes(out)


def read(data: bytes, label: str = '') -> Svx:
    """Decode an 8SVX file's bytes. Raises ValueError for malformed or truncated files and
    NotImplementedError for compression other than Fibonacci-delta."""
    what = label or 'The data'
    if not is_8svx(data):
        raise ValueError(f"{what} is not an IFF 8SVX file.")
    form_end = min(len(data), 8 + struct.unpack_from('>I', data, 4)[0])
    vhdr = name = chan = body = None
    warnings: list[str] = []
    pos = 12
    while pos + 8 <= form_end:
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from('>I', data, pos + 4)[0]
        start = pos + 8
        if start + size > len(data):
            raise ValueError(f"{what} is truncated: its {chunk_id.decode('latin-1')!r} chunk "
                             f"claims {size} bytes, {len(data) - start} are left.")
        if start + size > form_end:          # (a FORM size stored too small: the chunk is read, with a warning)
            warnings.append(f"{what}'s {chunk_id.decode('latin-1')!r} chunk runs {start + size - form_end} "
                            "bytes past the end of its FORM.")
        chunk = data[start:start + size]
        if chunk_id == b'VHDR' and vhdr is None:
            vhdr = chunk
        elif chunk_id == b'NAME' and name is None:
            name = chunk
        elif chunk_id == b'CHAN' and chan is None:
            chan = chunk
        elif chunk_id == b'BODY' and body is None:
            body = chunk
        pos = start + size + (size & 1)
    if vhdr is None or len(vhdr) < 20:
        raise ValueError(f"{what} has no complete VHDR chunk.")
    if body is None:
        raise ValueError(f"{what} has no BODY chunk.")
    one_shot, repeat, _, rate, octaves, compression, volume = struct.unpack_from('>IIIHBBI', vhdr)
    if rate < 1:
        raise ValueError(f"{what} plays at {rate} Hz.")
    if compression not in (0, 1):
        raise NotImplementedError(f"{what} uses 8SVX compression {compression}; "
                                  "only uncompressed and Fibonacci-delta data can be loaded.")
    n_channels = 2 if chan is not None and len(chan) >= 4 and struct.unpack_from('>I', chan)[0] == _CHAN_STEREO else 1
    half = len(body) // n_channels
    parts = [body[i * half:(i + 1) * half] for i in range(n_channels)]
    if compression == 1:
        parts = [_fibonacci_delta(part) for part in parts]
    frames = min(len(part) for part in parts)
    if octaves > 1:
        first = one_shot + repeat
        if 0 < first < frames:
            frames = first
        warnings.append(f"{what} holds {octaves} octaves; only the first one is loaded.")
    channels = [array.array('b', part[:frames]) for part in parts]
    loop_start = loop_length = 0
    if repeat and one_shot < frames:
        loop_start, loop_length = one_shot, min(repeat, frames - one_shot)
    text = (name or b'').split(b'\x00', 1)[0].decode('latin-1').rstrip(' ')
    return Svx(channels, rate, text, volume, loop_start, loop_length, warnings)


def _chunk(chunk_id: bytes, payload: bytes) -> bytes:
    return chunk_id + struct.pack('>I', len(payload)) + payload + (b'\x00' if len(payload) & 1 else b'')


def write(pcm: array.array | list[int], rate: int, name: str = '', volume: int = FULL_VOLUME,
          loop_start: int = 0, loop_length: int = 0) -> bytes:
    """An uncompressed, one-octave, mono 8SVX file (VHDR, NAME and BODY) of signed 8-bit ``pcm``."""
    if not 1 <= rate <= 0xFFFF:
        raise ValueError(f"8SVX files store rates of 1-65535 Hz, not {rate} Hz.")
    frames = len(pcm)
    if loop_length > 0:
        one_shot, repeat = loop_start, loop_length
    else:
        one_shot, repeat = frames, 0
    vhdr = struct.pack('>IIIHBBI', one_shot, repeat, 0, rate, 1, 0, max(0, min(FULL_VOLUME, volume)))
    body = (pcm if isinstance(pcm, array.array) and pcm.typecode == 'b' else array.array('b', pcm)).tobytes()
    text = name.encode('latin-1', errors='replace')
    form = b'8SVX' + _chunk(b'VHDR', vhdr) + _chunk(b'NAME', text) + _chunk(b'BODY', body)
    return b'FORM' + struct.pack('>I', len(form)) + form
