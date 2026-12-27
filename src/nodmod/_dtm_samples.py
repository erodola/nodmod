"""Digital Tracker's instrument table and lazy signed big-endian, interleaved PCM."""
from __future__ import annotations

import array
import struct
import sys
from typing import Any

from ._dtm_probe import u16
from ._song_util import _check_field, _decode_padded, _stored_text
from .s3msong import _channel_pcm
from .types import S3MSample, _PlanarSample


class DTMSample(_PlanarSample, S3MSample):
    """One Digital Tracker instrument, with a second channel for stereo samples.

    Loop points and lengths are in frames. The original instrument extension
    and reserved header fields travel with the sample when its slot changes.
    """

    _header = b''
    _extension = b''
    _tail = b''

    def __init__(self) -> None:
        super().__init__()
        self.midi_note = 48

    def __getstate__(self) -> dict[str, Any]:
        """Detach a borrowed right channel, stored separately by the lazy decoder."""
        state = super().__getstate__()
        if isinstance(state.get('_waveform_right'), memoryview):
            state['_waveform_right'] = bytearray(state['_waveform_right'])
        return state


def _decode(raw: bytes, wide: bool, stereo: bool) -> tuple[array.array, ...]:
    values = array.array('h' if wide else 'b', raw)
    if wide and sys.byteorder == 'little':
        values.byteswap()
    return (values[::2], values[1::2]) if stereo else (values,)


def _stride(sample: S3MSample) -> int:
    return (2 if sample.is_16bit else 1) * (2 if sample.is_stereo else 1)


def _loop(raw: bytes, stride: int, frames: int) -> tuple[int, int]:
    start, length = struct.unpack_from('>II', raw, 10)
    start //= stride
    length = min(length // stride, frames - start)
    return (start, length) if length > 1 else (0, 0)


def read_samples(table: bytes, audio: dict[int, bytes], slots: list[int], samples: list[S3MSample],
                 common_rate: int) -> None:
    """Read the fixed part first, then associate any indexed extension records."""
    extended = bool(table[0] & 0x80)
    pos = 2
    for slot in slots:
        if extended:
            pos += 2
        raw = table[pos:pos + 50]
        pos += 50
        sample = DTMSample()
        samples[slot] = sample
        sample._header = raw
        sample.finetune = raw[8]
        sample.volume = min(64, raw[9])
        sample.name = _decode_padded(raw[18:40])
        sample.is_16bit = raw[41] == 16
        sample.is_stereo = bool(raw[40] & 1)
        sample.midi_note = u16(raw, 42)
        sample.c2spd = common_rate or int.from_bytes(raw[46:50], 'big')
        pcm = audio.get(slot, b'')
        stride = _stride(sample)
        frames, remainder = divmod(len(pcm), stride)
        sample.instrument_type = int(bool(frames))
        sample.repeat_point, sample.repeat_len = _loop(raw, stride, frames)
        if remainder:
            sample._tail = pcm[-remainder:]
            pcm = pcm[:-remainder]
        if pcm or sample.is_16bit or sample.is_stereo:
            vars(sample)['_pending'] = _decode, (pcm, sample.is_16bit, sample.is_stereo), frames
    if extended:
        pos += 2
        for _ in slots:
            slot = u16(table, pos)
            vars(samples[slot])['_extension'] = table[pos + 2:pos + 15]
            pos += 15


def _pcm(sample: S3MSample, label: str) -> bytes:
    pending = vars(sample).get('_pending')
    if pending and pending[0] is _decode and pending[1][1:] == (sample.is_16bit, sample.is_stereo):
        return pending[1][0]
    left = _channel_pcm(sample.waveform, sample.is_16bit, label)
    if sample.is_stereo:
        if sample.waveform_right is None:
            raise ValueError(f"{label} needs a right channel.")
        right = _channel_pcm(sample.waveform_right, sample.is_16bit, label)
        if len(left) != len(right):
            raise ValueError(f"{label} needs equally long channels.")
        data = array.array(left.typecode, bytes(len(left) * left.itemsize * 2))
        data[::2], data[1::2] = left, right
    else:
        data = left
    if sample.is_16bit and sys.byteorder == 'little':
        data.byteswap()
    return data.tobytes()


def _write_sample(sample: S3MSample, slot: int, common_rate: int) -> tuple[bytes, bytes]:
    label = f"Sample {slot + 1}"
    if sample.is_adlib:
        raise ValueError(f"{label} must be PCM.")
    raw = getattr(sample, '_header', b'')
    header = bytearray(raw or bytes(50))
    stride = _stride(sample)
    pcm = _pcm(sample, label)
    frames = len(pcm) // stride
    if raw and (raw[41] == 16, bool(raw[40] & 1)) == (sample.is_16bit, sample.is_stereo):
        tail = getattr(sample, '_tail', b'')
        if len(pcm) + len(tail) == int.from_bytes(raw[4:8], 'big'):
            pcm += tail
    size = _check_field(label + " byte length", len(pcm), 0, 0xFFFFFFFD)
    struct.pack_into('>I', header, 4, size)
    header[8] = _check_field(label + " finetune", sample.finetune, 0, 255)
    if not raw or min(64, raw[9]) != sample.volume:
        header[9] = _check_field(label + " volume", sample.volume, 0, 64)
    if not raw or _loop(raw, stride, frames) != (sample.repeat_point, sample.repeat_len):
        start = _check_field(label + " loop start", sample.repeat_point, 0, frames)
        length = _check_field(label + " loop length", sample.repeat_len, 0, frames - start)
        if length == 1:
            raise ValueError(f"{label} needs at least two frames for a loop.")
        struct.pack_into('>II', header, 10, start * stride, length * stride)
    if len(sample.name) > 22:
        raise ValueError(f"{label} name exceeds 22 characters.")
    header[18:40] = _stored_text(bytes(header[18:40]), sample.name, 22)
    header[40] = (header[40] & 0xfe) | int(sample.is_stereo)
    if size or not raw or (header[41] == 16) != sample.is_16bit:
        header[41] = 16 if sample.is_16bit else 8
    midi = _check_field(label + " MIDI note", getattr(sample, 'midi_note', 48), 0, 65535)
    rate = _check_field(label + " rate", sample.c2spd, 0, 0xffffffff)
    struct.pack_into('>H', header, 42, midi)
    if not raw or not common_rate:
        struct.pack_into('>I', header, 46, rate)
    return bytes(header), pcm


def write_samples(samples: list[S3MSample], original: bytes, slots: list[int],
                  extended: bool, common_rate: int) -> tuple[bytes, dict[int, bytes], int]:
    """Retain sparse slot numbers and explicit empty headers."""
    used = [i for i, s in enumerate(samples) if s.length or s.name or s.volume != 64 or s.c2spd != 8363
            or s.is_16bit or s.is_stereo or s.finetune or getattr(s, 'midi_note', 48) != 48]
    if extended:
        indices = slots + [i for i in used if i not in slots]
    else:
        # New files include a blank slot. Loaded directories may contain none.
        indices = list(range(1 + max([*slots, *used], default=-1 if original else 0)))
    # A legacy header may override every instrument rate. Once a slot is
    # retuned, write all effective rates individually and drop the override.
    if common_rate and any(samples[i].c2spd != common_rate for i in indices):
        common_rate = 0
    table = bytearray(struct.pack('>H', len(indices) | (0x8000 if extended else 0)))
    audio = {}
    for slot in indices:
        sample = samples[slot]
        header, audio[slot] = _write_sample(sample, slot, common_rate)
        if extended:
            table += slot.to_bytes(2, 'big')
        table += header
    if extended:
        # Extension entries have their own ordering, independent of the fixed headers.
        marker = 2 + len(slots) * 52
        table += original[marker:marker + 2] or b'\x00\x04'
        extensions = [u16(original, marker + 2 + i * 15) for i in range(len(slots))]
        for slot in extensions + indices[len(slots):]:
            table += slot.to_bytes(2, 'big')
            table += getattr(samples[slot], '_extension', b'') or b'\x00\xff\xff' + bytes(10)
    return bytes(table), audio, common_rate
