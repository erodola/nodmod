"""WAV reading, writing and conversion for MOD and XM sample I/O, with no third-party packages (#96).

nodmod used pydub (and through it ``audioop``) for these steps. This module
reproduces the exact integer arithmetic of the calls it made, so samples
loaded, resampled and saved come out byte for byte as before:

- reading: pydub's WAV parser (8-bit data made signed; 24-bit data widened to
  32 bits with pydub's own padding byte);
- ``tomono`` (stereo), pydub's average for more channels, ``lin2lin`` and
  ``ratecv`` (CPython ``Modules/audioop.c``);
- writing: the ``wave`` module, with 8-bit data made unsigned again.

Samples are lists of signed integers at a given width in bytes (1, 2 or 4).
"""

from __future__ import annotations

import array
import struct
import sys
import wave
from dataclasses import dataclass
from math import gcd

_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_TYPECODES = {1: 'b', 2: 'h', 4: 'i' if array.array('i').itemsize == 4 else 'l'}


@dataclass
class WavAudio:
    """Interleaved signed samples of ``width`` bytes (1, 2 or 4)."""
    samples: list[int]
    width: int
    channels: int
    rate: int


def _chunks(data: bytes):
    """Yield (id, start, size) for each RIFF chunk after the WAVE header."""
    pos = 12
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from('<I', data, pos + 4)[0]
        yield chunk_id, pos + 8, size
        if chunk_id == b'data':
            return
        pos += 8 + size + (size & 1)   # chunks are padded to an even length


def read_wav(fname: str) -> WavAudio:
    """Read a PCM or floating-point WAV file.

    Floating-point data becomes 32-bit integers as ffmpeg converts it, which is
    what pydub did for such files (it handed them to ffmpeg).
    """
    with open(fname, 'rb') as handle:
        data = handle.read()
    if len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError(f"{fname!r} is not a WAV file.")
    fmt = audio = None
    for chunk_id, start, size in _chunks(data):
        if chunk_id == b'fmt ' and size >= 16:
            fmt = data[start:start + size]
        elif chunk_id == b'data':
            audio = data[start:start + size]
    if fmt is None or audio is None:
        raise ValueError(f"{fname!r} has no {'fmt' if fmt is None else 'data'} chunk.")
    tag, channels, rate = struct.unpack_from('<HHI', fmt, 0)
    bits = struct.unpack_from('<H', fmt, 14)[0]
    if tag == _WAVE_FORMAT_EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack_from('<H', fmt, 24)[0]   # first two bytes of the subformat GUID
    if channels < 1 or rate < 1:
        raise ValueError(f"{fname!r} has {channels} channels at {rate} Hz.")

    if tag == _WAVE_FORMAT_IEEE_FLOAT and bits in (32, 64):
        code = 'f' if bits == 32 else 'd'
        step = bits // 8
        count = len(audio) // (step * channels) * channels
        values = struct.unpack_from(f'<{count}{code}', audio)
        top = 2 ** 31
        samples = [max(-top, min(top - 1, round(v * top))) for v in values]
        return WavAudio(samples, 4, channels, rate)

    width = bits // 8
    if tag != _WAVE_FORMAT_PCM or width not in (1, 2, 3, 4) or bits % 8:
        raise ValueError(f"{fname!r} holds {bits}-bit audio in WAV format 0x{tag:04X}; "
                         "only 8, 16, 24 and 32-bit PCM and 32 or 64-bit float WAV files can be loaded.")
    audio = audio[:len(audio) // (width * channels) * (width * channels)]
    if width == 1:
        samples = [b - 128 for b in audio]                     # WAV 8-bit data is unsigned
    elif width == 3:
        # pydub widens 24-bit data to 32 bits keeping the value in the top three bytes,
        # with 0xFF as the low byte of negative samples.
        samples = []
        for i in range(0, len(audio), 3):
            value = int.from_bytes(audio[i:i + 3], 'little', signed=True)
            samples.append(value << 8 | (0xFF if value < 0 else 0))
        width = 4
    else:
        samples = list(_from_bytes(audio, width))
    return WavAudio(samples, width, channels, rate)


def _from_bytes(data: bytes, width: int) -> array.array:
    values = array.array(_TYPECODES[width])
    values.frombytes(data)
    if sys.byteorder == 'big':
        values.byteswap()
    return values


def to_mono(audio: WavAudio) -> WavAudio:
    """Mix down to one channel: the floor of the mean of two channels; each channel's
    share rounded down, then summed, for more (as pydub did)."""
    n = audio.channels
    if n == 1:
        return audio
    s = audio.samples
    if n == 2:
        mono = [(left + right) >> 1 for left, right in zip(s[0::2], s[1::2])]
    else:
        mono = [sum(value // n for value in s[i:i + n]) for i in range(0, len(s), n)]
    return WavAudio(mono, audio.width, 1, audio.rate)


def to_width(audio: WavAudio, width: int) -> WavAudio:
    """``audioop.lin2lin``: keep the top bits (shift up, or shift down rounding to minus infinity)."""
    if width == audio.width:
        return audio
    shift = 8 * (width - audio.width)
    if shift > 0:
        samples = [v << shift for v in audio.samples]
    else:
        samples = [v >> -shift for v in audio.samples]
    return WavAudio(samples, width, audio.channels, audio.rate)


def resample(audio: WavAudio, rate: int) -> WavAudio:
    """``audioop.ratecv`` (linear interpolation, no filter), for mono audio."""
    if rate == audio.rate or not audio.samples:
        return WavAudio(audio.samples, audio.width, audio.channels, rate)
    if audio.channels != 1:
        raise ValueError("resample() takes mono audio.")
    g = gcd(audio.rate, rate)
    inrate, outrate = audio.rate // g, rate // g
    up = 32 - 8 * audio.width          # samples are interpolated as 32-bit values
    out = []
    append = out.append
    d = -outrate
    prev = cur = 0
    for value in audio.samples:
        prev, cur = cur, value << up
        d += outrate
        while d >= 0:
            # C: (int)(((double)prev * d + (double)cur * (outrate - d)) / outrate); the
            # products are exact doubles and Python's int division rounds the same way.
            append(int((prev * d + cur * (outrate - d)) / outrate) >> up)
            d -= inrate
    return WavAudio(out, audio.width, 1, rate)


def to_array(audio: WavAudio) -> array.array:
    """The samples as an ``array`` of the width's type (``'b'`` or ``'h'``)."""
    return array.array(_TYPECODES[audio.width], audio.samples)


def write_wav(fname: str, audio: WavAudio) -> None:
    """Write a PCM WAV file (8-bit data made unsigned, as WAV stores it)."""
    if audio.width == 1:
        data = bytes((v + 128) & 0xFF for v in audio.samples)
    else:
        values = array.array(_TYPECODES[audio.width], audio.samples)
        if sys.byteorder == 'big':
            values.byteswap()
        data = values.tobytes()
    with wave.open(fname, 'wb') as out:
        out.setnchannels(audio.channels)
        out.setsampwidth(audio.width)
        out.setframerate(audio.rate)
        out.setnframes(len(audio.samples) // audio.channels)
        out.writeframesraw(data)
