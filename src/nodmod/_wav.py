"""WAV reading, writing and conversion for every format's sample I/O, with no third-party packages (#96, #156).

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
import io
import math
import os
import struct
import sys
import wave
from dataclasses import dataclass
from math import gcd

from . import _iff8svx, _module_io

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


def _pydub_chunks(data: bytes) -> tuple[bytes, bytes] | None:
    """(fmt, data) found as pydub's own parser found them, or None where it failed.

    It scans at most 10 chunks from byte 12, without pad bytes, stops at the
    data chunk and takes the first fmt chunk; it does not check the RIFF header.
    """
    pos = 12
    chunks: list[tuple[bytes, int, int]] = []   # (id, data start, size)
    while pos + 8 <= len(data) and len(chunks) < 10:
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from('<I', data, pos + 4)[0]
        chunks.append((chunk_id, pos + 8, size))
        if chunk_id == b'data':
            break
        pos += size + 8
    fmts = [c for c in chunks if c[0] == b'fmt ']
    if not fmts or fmts[0][2] < 16 or not chunks or chunks[-1][0] != b'data':
        return None
    (_, fmt_start, fmt_size), (_, data_start, data_size) = fmts[0], chunks[-1]
    return data[fmt_start:fmt_start + fmt_size], data[data_start:data_start + data_size]


def _riff_chunks(data: bytes) -> tuple[bytes | None, bytes | None]:
    """(fmt, data) of a well-formed RIFF or RF64 file: chunks padded to an even
    length, in any order (what pydub's ffmpeg fallback read).

    RF64 stores the data chunk's size as 0xFFFFFFFF and the real, 64-bit size
    in the ``ds64`` chunk before it, so chunks after the audio are not read as audio.
    """
    fmt = audio = None
    ds64_data_size = None
    pos = 12
    while pos + 8 <= len(data) and (fmt is None or audio is None):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from('<I', data, pos + 4)[0]
        if chunk_id == b'ds64' and size >= 16 and pos + 24 <= len(data):
            ds64_data_size = struct.unpack_from('<Q', data, pos + 16)[0]   # after the 64-bit RIFF size
        elif chunk_id == b'data' and size == 0xFFFFFFFF and ds64_data_size is not None:
            size = ds64_data_size
        if chunk_id == b'fmt ' and fmt is None and size >= 16:
            fmt = data[pos + 8:pos + 8 + size]
        elif chunk_id == b'data' and audio is None:
            audio = data[pos + 8:pos + 8 + size]       # without a ds64 size, RF64 audio runs to the end
        pos += 8 + size + (size & 1)
    return fmt, audio


def source_name(source) -> str:
    """The file name of a WAV source: a path, or a file object opened from one ('' for in-memory data)."""
    if hasattr(source, 'read') or hasattr(source, 'write'):
        source = getattr(source, 'name', '')
        if not isinstance(source, (str, bytes, os.PathLike)):
            return ''
    name = os.path.basename(os.fspath(source))
    return name.decode('utf-8', errors='replace') if isinstance(name, bytes) else name


def _read_bytes(source) -> bytes:
    """A WAV source's bytes: a path's file, or a binary file object read from its start, as pydub
    did, if it can seek (else from where it is: a ZIP member or an HTTP body cannot go back)."""
    if _module_io.is_reader(source):
        _module_io.check_binary(source, 'rb')
        _module_io.try_seek(source, 0)
        return _module_io.as_read_bytes(source.read(), source)
    with open(os.fspath(source), 'rb') as handle:
        return handle.read()


def read_wav(fname) -> WavAudio:
    """Read a PCM or floating-point WAV file (a path, ``os.PathLike`` or binary file object),
    or an IFF 8SVX file (8-bit), told apart by their header bytes.

    Floating-point data becomes 32-bit integers as ffmpeg converts it, which is
    what pydub did for such files (it handed them to ffmpeg).
    """
    data = _read_bytes(fname)
    if _iff8svx.is_8svx(data):                 # an IFF 8SVX file, known by its header bytes (#236)
        from ._samplefile import audio_from_8svx
        return audio_from_8svx(data, fname)
    found = None if data[:4] == b'RF64' else _pydub_chunks(data)   # pydub read RF64 audio to the end
    fmt: bytes | None
    audio: bytes | None
    if found is not None:
        fmt, audio = found
    else:
        if len(data) < 12 or data[:4] not in (b'RIFF', b'RF64') or data[8:12] != b'WAVE':
            raise ValueError(f"{fname!r} is not a WAV file.")
        fmt, audio = _riff_chunks(data)
        if fmt is None or audio is None:
            raise ValueError(f"{fname!r} has no {'fmt' if fmt is None else 'data'} chunk.")
    if len(fmt) < 16:
        raise ValueError(f"{fname!r} has a truncated fmt chunk ({len(fmt)} bytes; at least 16 expected).")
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

        def to_int(v: float) -> int:
            if math.isnan(v):
                return 0                               # as ffmpeg gave
            if math.isinf(v):
                return top - 1 if v > 0 else -top
            return max(-top, min(top - 1, round(v * top)))

        return WavAudio([to_int(v) for v in values], 4, channels, rate)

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
        # Each share rounds down, so the sum can fall one step under the minimum
        # (pydub then failed): it is held at the minimum.
        low = -(1 << (8 * audio.width - 1))
        mono = [max(low, sum(value // n for value in s[i:i + n])) for i in range(0, len(s), n)]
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


# The most frames resampling a loaded sample up to a format's rate may make (when it makes more than it reads):
# 2,000 frames at 1 Hz would otherwise become 16.7 million at 8363 Hz.
UPSAMPLE_FRAME_LIMIT = 1 << 22


def check_growth(frames: int, resampled: int, rate: int, target: int) -> None:
    """Refuse resampling ``frames`` at ``rate`` Hz to ``resampled`` frames at ``target`` Hz past :data:`UPSAMPLE_FRAME_LIMIT`."""
    if resampled > max(frames, UPSAMPLE_FRAME_LIMIT):
        raise ValueError(f"The audio is {frames} frames at {rate} Hz: resampled to {target} Hz it would be "
                         f"{resampled} frames, past the {UPSAMPLE_FRAME_LIMIT} a loaded sample may grow to.")


def resample(audio: WavAudio, rate: int) -> WavAudio:
    """``audioop.ratecv`` (linear interpolation, no filter), for mono audio."""
    if rate <= 0 or audio.rate <= 0:
        raise ValueError(f"Invalid sample rate {min(rate, audio.rate)} (expected a positive number of Hz).")
    if rate == audio.rate or not audio.samples:
        return WavAudio(audio.samples, audio.width, audio.channels, rate)
    if audio.channels != 1:
        raise ValueError("resample() takes mono audio.")
    g = gcd(audio.rate, rate)
    inrate, outrate = audio.rate // g, rate // g
    up = 32 - 8 * audio.width          # samples are interpolated as 32-bit values
    out: list[int] = []
    append = out.append
    d = -outrate
    prev = cur = 0
    for value in audio.samples:
        prev, cur = cur, value << up
        d += outrate
        while d >= 0:
            # C: (int)(((double)prev * d + (double)cur * (outrate - d)) / outrate), in doubles.
            append(int((float(prev) * d + float(cur) * (outrate - d)) / outrate) >> up)
            d -= inrate
    return WavAudio(out, audio.width, 1, rate)


def to_array(audio: WavAudio) -> array.array:
    """The samples as an ``array`` of the width's type (``'b'`` or ``'h'``)."""
    return array.array(_TYPECODES[audio.width], audio.samples)


def write_wav(fname, audio: WavAudio) -> None:
    """Write a PCM WAV file (a path, ``os.PathLike`` or binary file object; 8-bit data made unsigned)."""
    if audio.width == 1:
        data = bytes((v + 128) & 0xFF for v in audio.samples)
    else:
        values = array.array(_TYPECODES[audio.width], audio.samples)
        if sys.byteorder == 'big':
            values.byteswap()
        data = values.tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as out:
        out.setnchannels(audio.channels)
        out.setsampwidth(audio.width)
        out.setframerate(audio.rate)
        out.setnframes(len(audio.samples) // audio.channels)
        out.writeframesraw(data)
    # Written whole, as modules are: a path (wave.open() took a bytes path for a file object), or
    # a file object that needs only write() (wave also calls flush()), however much each call takes.
    _module_io.write(fname, buffer.getvalue())
