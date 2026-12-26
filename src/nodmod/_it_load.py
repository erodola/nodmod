"""Read IT and MPTM headers, instruments, sample data and packed patterns."""

from __future__ import annotations

import array
import struct
import sys
from typing import TYPE_CHECKING, Callable

from . import _it_envelope, _it_layout as it
from ._it_codec import _compressed_channel_end, _compressed_channel_scan, _decompress_it_channel
from ._song_util import _Padding, _check_pattern_repeats, _cut_sample_text, _planar_frames_to_load
from .effects import _UNNAMED_EFFECT_BASE
from .types import ITEnvelope, ITInstrument, ITNote, ITSample, Pattern, Sample

if TYPE_CHECKING:
    from .itsong import ITSong


def _pattern_spans(read: Callable[[int, int], bytes], size: int, pointers: list[int]) -> list[tuple[int, int]]:
    """The packed bytes of each pattern the pattern ``pointers`` name that loads its cells (``read(at, n)``:
    the file's bytes, ``size`` long), as ``(start, end)`` with ``end`` cut at the end of the file. The loader
    and the probe both use it (see ``_check_pattern_repeats``)."""
    spans = []
    for ptr in pointers:
        if ptr == 0 or ptr + 8 > size:
            continue
        packed_len, n_rows = struct.unpack('<HH', read(ptr, 4))
        if it.MIN_ROWS <= n_rows <= it.MAX_ROWS:
            spans.append((ptr + 8, min(ptr + 8 + packed_len, size)))
    return spans


def _sample_frames(read: Callable[[int, int], bytes], size: int, data_ptr: int, length: int, width: int,
                   n_channels: int, compressed: bool, padding: _Padding) -> tuple[int, int, bool]:
    """How many frames of an IT sample's ``length`` load, its channels stored one after the other from
    ``data_ptr`` (``read(at, n)``: the file's bytes, ``size`` long), with ``padding`` counting the zeros
    for the frames the file lacks (see ``_Padding``). The loader and the probe both use it.

    An uncompressed sample keeps its frames as in ``_planar_frames_to_load``. A compressed one keeps at most
    8 frames per byte of the file from ``data_ptr`` on (4 when stereo: a frame takes at least one bit per
    channel); of those, all while the zeros for its silent frames (see :func:`_compressed_channel_scan`) fit
    the padding, otherwise the frames its first channel holds while the zeros for the other channels' silent
    ones fit, and past that the frames every channel holds.

    :return: ``(frames kept, where the stored bytes the sample spans end (past the end of the file when it
        is cut short), whether some frames kept are silent or the end of the file cuts a block short)``.
    """
    if not compressed:
        kept = _planar_frames_to_load(length, size - data_ptr, width, n_channels, padding)
        end = data_ptr + (n_channels - 1) * length * width + kept * width
        return kept, end, end > size

    def scan(frames: int) -> tuple[int, list[int], int]:
        # (each channel stored ``stored`` frames long, ``frames`` of them decoded)
        pos, prefixes, silent = data_ptr, [], 0
        for _ in range(n_channels):
            end, prefix, quiet = _compressed_channel_scan(read, size, pos, frames, width == 2)
            prefixes.append(prefix)
            silent += quiet
            pos = end if frames == stored else _compressed_channel_scan(read, size, pos, stored, width == 2)[0]
        return pos, prefixes, silent

    stored, length = length, min(length, max(size - data_ptr, 0) * (8 // n_channels))
    end, prefixes, silent = scan(length)
    if not silent or padding.take(silent * width):
        return length, end, silent > 0 or end > size     # (a last block the end of the file cuts short)
    kept = prefixes[0]
    silent = scan(kept)[2] if n_channels > 1 else 0
    if silent and not padding.take(silent * width):
        kept, silent = min(prefixes), 0
    return kept, end, silent > 0


def _decode_pcm(chunk: bytes, is_16bit: bool, cvt: int) -> array.array[int]:
    """Decode uncompressed IT PCM data into a signed array."""
    if cvt & (it.CVT_SIGNED | it.CVT_BIG_ENDIAN | it.CVT_DELTA) == it.CVT_SIGNED:
        # Fast path: plain signed little-endian PCM (the common case).
        wave = array.array('h' if is_16bit else 'b')
        wave.frombytes(chunk)
        if is_16bit and sys.byteorder != 'little':
            wave.byteswap()
        return wave
    if is_16bit:
        wave = array.array('H')
        wave.frombytes(chunk)
        if (sys.byteorder == 'little') == bool(cvt & it.CVT_BIG_ENDIAN):
            wave.byteswap()
        mask, sign = 0xFFFF, 0x8000
    else:
        wave = array.array('B', chunk)
        mask, sign = 0xFF, 0x80
    values = list(wave)
    if not cvt & it.CVT_SIGNED:
        values = [v ^ sign for v in values]  # unsigned -> signed representation
    if cvt & it.CVT_DELTA:
        acc = 0
        for i, v in enumerate(values):
            acc = (acc + v) & mask
            values[i] = acc
    return array.array('h' if is_16bit else 'b', ((v ^ sign) - sign for v in values))


def _decode_uncompressed(data: bytes, data_ptr: int, stored: int, length: int, is_16bit: bool, n_channels: int,
                         cvt: int) -> list[array.array[int]]:
    """Decode ``length`` frames of each channel of an uncompressed IT sample, the channels stored one after
    the other from ``data_ptr``, each ``stored`` frames long. Frames past the end of the file are silent
    (zeros added once decoded, so that unsigned and delta-coded data end in silence too)."""
    width = 2 if is_16bit else 1
    channels = []
    for ch in range(n_channels):
        start = data_ptr + ch * stored * width
        chunk = bytes(data[start:start + length * width])
        if len(chunk) % width:
            # A frame the end of the file cuts in two: plain signed little-endian data keeps its low byte (its
            # high byte read as 0); otherwise it is silent too (a 0 byte would not decode to silence).
            plain = cvt & (it.CVT_SIGNED | it.CVT_BIG_ENDIAN | it.CVT_DELTA) == it.CVT_SIGNED
            chunk = chunk + bytes(width - len(chunk) % width) if plain else chunk[:len(chunk) - len(chunk) % width]
        wave = _decode_pcm(chunk, is_16bit, cvt)
        if len(wave) < length:
            wave.frombytes(bytes((length - len(wave)) * width))
        channels.append(wave)
    return channels


def _decompress_it_sample(data: bytes, pos: int, length: int, is_16bit: bool, it215: bool,
                          n_channels: int, stored: int | None = None) -> list[array.array[int]]:
    """Decode ``length`` frames of each channel of a compressed IT sample, the channels stored one after the
    other, each ``stored`` frames long (by default ``length``; a sample cut short loads fewer)."""
    channels = []
    for _ in range(n_channels):
        values, end = _decompress_it_channel(data, pos, length, is_16bit, it215)
        channels.append(values)
        pos = end if stored is None or stored == length else _compressed_channel_end(data, pos, stored, is_16bit)
    return channels


def load_instrument(song: ITSong, data: bytes, ptr: int, old_format: bool) -> ITInstrument:
    """Load one instrument (IT 2.x, or IT 1.x when ``old_format``)."""
    inst = ITInstrument()
    if ptr == 0 or ptr + 4 > len(data) or data[ptr:ptr + 4] != b'IMPI':
        return inst
    raw = bytes(data[ptr:ptr + it.INSTRUMENT_SIZE]).ljust(it.INSTRUMENT_SIZE, b'\x00')
    song._blocks.append((ptr, ptr + it.INSTRUMENT_SIZE))
    inst._it_filename_raw, inst._it_name_raw = raw[4:16], raw[0x20:0x3A]   # saved as loaded
    inst.filename = song._decode_text(inst._it_filename_raw)
    inst.name = song._decode_text(inst._it_name_raw)
    keyboard = []
    for i in range(120):
        note, sample_idx = raw[0x40 + 2 * i], raw[0x41 + 2 * i]
        keyboard.append((note if note < 120 else i, sample_idx))
    inst.keyboard = keyboard

    if old_format:
        # IT 1.x layout, converted to the IT 2.x fields (volume envelope only, coarser fadeout).
        flags, vls, vle, sls, sle = raw[0x11:0x16]
        fadeout, inst.new_note_action, dnc, inst._tracker_version, inst._num_samples = struct.unpack_from(
            '<HBBHB', raw, 0x18
        )
        inst.fadeout = fadeout * 2  # IT 1.x fadeout units are twice as coarse
        inst.duplicate_check_type = dnc
        inst._old_format = True
        env = inst.volume_envelope
        env.enabled = bool(flags & 0x01)
        env.loop = bool(flags & 0x02)
        env.sustain_loop = bool(flags & 0x04)
        env.loop_start, env.loop_end, env.sustain_start, env.sustain_end = vls, vle, sls, sle
        for i in range(ITEnvelope.MAX_NODES):
            tick, value = raw[0x1F8 + 2 * i], raw[0x1F9 + 2 * i]
            if tick == 0xFF:
                break
            env.nodes.append((tick, value))
        if max(vls, vle) >= len(env.nodes):
            env.loop = False
        if max(sls, sle) >= len(env.nodes):
            env.sustain_loop = False
        return inst

    (inst.new_note_action, inst.duplicate_check_type, inst.duplicate_check_action, inst.fadeout,
     inst.pitch_pan_separation, inst.pitch_pan_center, inst.global_volume, dfp,
     inst.random_volume, inst.random_panning, inst._tracker_version,
     inst._num_samples) = struct.unpack_from('<BBBHbBBBBBHB', raw, 0x11)
    inst.panning = dfp & 0x7F
    if inst.panning > 64:
        inst._stored_panning = inst.panning   # past 64: saved again as stored while unchanged
    inst.use_panning = not (dfp & 0x80)
    ifc, ifr, inst.midi_channel, inst.midi_program = raw[0x3A:0x3E]
    inst.filter_cutoff = ifc & 0x7F
    inst.use_filter_cutoff = bool(ifc & 0x80)
    inst.filter_resonance = ifr & 0x7F
    inst.use_filter_resonance = bool(ifr & 0x80)
    inst.midi_bank = struct.unpack_from('<H', raw, 0x3E)[0]
    inst.volume_envelope = _it_envelope.decode(raw[0x130:0x182])
    inst.panning_envelope = _it_envelope.decode(raw[0x182:0x1D4])
    inst.pitch_envelope = _it_envelope.decode(raw[0x1D4:0x226])
    inst._padding = raw[0x226:it.INSTRUMENT_SIZE]
    return inst


def load_sample(song: ITSong, data: bytes, ptr: int, sample_idx: int, name: str,
                 padding: _Padding | None = None) -> ITSample:
    """Load one sample header and its PCM data."""
    smp = ITSample()
    if ptr == 0 or ptr + 4 > len(data) or data[ptr:ptr + 4] != b'IMPS':
        return smp
    raw = bytes(data[ptr:ptr + it.SAMPLE_HEADER_SIZE]).ljust(it.SAMPLE_HEADER_SIZE, b'\x00')
    song._blocks.append((ptr, ptr + it.SAMPLE_HEADER_SIZE))
    smp._it_filename_raw, smp._it_name_raw = raw[4:16], raw[0x14:0x2E]   # saved as loaded
    smp.filename = song._decode_text(smp._it_filename_raw)
    smp.global_volume, flags, smp.volume = raw[0x11:0x14]
    smp.name = song._decode_text(smp._it_name_raw)
    cvt, dfp = raw[0x2E], raw[0x2F]
    (length, loop_begin, loop_end, smp.c5speed, sus_begin, sus_end,
     data_ptr) = struct.unpack_from('<7I', raw, 0x30)
    smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_rate, smp.vibrato_type = raw[0x4C:0x50]
    if length > it.MAX_SAMPLE_LENGTH:
        song.load_warnings.append(
            f"Sample {sample_idx} claims {length} frames; cut to the maximum of {it.MAX_SAMPLE_LENGTH}."
        )
        length = it.MAX_SAMPLE_LENGTH
    smp.panning = dfp & 0x7F
    if smp.panning > 64:
        smp._stored_panning = smp.panning     # past 64: saved again as stored while unchanged
    smp.use_panning = bool(dfp & 0x80)
    smp._flags = flags
    smp._cvt = cvt

    smp.repeat_point = loop_begin
    smp.repeat_len = max(0, loop_end - loop_begin)
    if flags & it.SMP_LOOP:
        smp.loop_type = Sample.LOOP_PINGPONG if flags & it.SMP_BIDI_LOOP else Sample.LOOP_FORWARD
    smp.sustain_loop_start = sus_begin
    smp.sustain_loop_len = max(0, sus_end - sus_begin)
    if flags & it.SMP_SUSTAIN:
        smp.sustain_loop_type = Sample.LOOP_PINGPONG if flags & it.SMP_BIDI_SUSTAIN else Sample.LOOP_FORWARD

    smp.is_16bit = bool(flags & it.SMP_16BIT)
    # Old IT versions left the stereo flag set on mono samples: it counts only from IT 2.14.
    smp.is_stereo = bool(flags & it.SMP_STEREO) and song.created_with >= 0x214
    typecode = 'h' if smp.is_16bit else 'b'
    smp.waveform = array.array(typecode)
    if smp.is_stereo:       # (an empty stereo sample too: an empty right channel, as load_sample gives)
        smp.waveform_right = array.array(typecode)
    if not (flags & it.SMP_DATA) or length == 0:
        return smp
    if cvt == it.CVT_OPL:
        # An OPL (FM synth) instrument, kept as stored. It has no PCM.
        patch = bytes(data[data_ptr:data_ptr + it.OPL_PATCH_SIZE])
        if len(patch) < it.OPL_PATCH_SIZE:
            song.load_warnings.append(f"Sample {sample_idx}'s OPL patch is truncated ({len(patch)} of "
                                      f"{it.OPL_PATCH_SIZE} bytes); the missing part is zeros.")
        smp.opl_patch = patch.ljust(it.OPL_PATCH_SIZE, b'\x00')
        song._blocks.append((data_ptr, min(len(data), data_ptr + it.OPL_PATCH_SIZE)))
        return smp

    # A stereo sample stores its left channel, then its right one (each ``stored`` frames).
    n_channels = 2 if smp.is_stereo else 1
    width = 2 if smp.is_16bit else 1
    compressed = bool(flags & it.SMP_COMPRESSED)
    stored = length
    if padding is None:
        padding = _Padding(len(data))
    kept, end, silent = _sample_frames(lambda at, n: data[at:at + n], len(data), data_ptr, length, width,
                                       n_channels, compressed, padding)
    if compressed and min(end, len(data)) > data_ptr:
        # The stored bytes the blocks span count when they repeat, even where they decode to fewer frames
        # or to none (a run of empty blocks is read through too).
        padding.claim(data_ptr, end, max(n_channels * kept * width, min(end, len(data)) - data_ptr))
    if kept < length:
        song.load_warnings.append(_cut_sample_text(f"Sample {sample_idx}", length, kept))
        length = kept
        if length == 0:
            return smp
    elif silent:                           # (one warning a sample)
        song.load_warnings.append(f"Sample {sample_idx} data is truncated; the missing part is silent.")
    if compressed:
        # Decoded when the sample data is first read (see ITSample.waveform).
        smp.was_compressed = True
        song._blocks.append((data_ptr, end))
        smp._pending = (_decompress_it_sample, (data, data_ptr, length, smp.is_16bit, bool(cvt & it.CVT_DELTA),
                                                n_channels, stored), length)
        return smp
    if not smp.is_16bit and cvt == it.CVT_ADPCM:
        raise NotImplementedError(f"ADPCM-compressed IT samples are not supported (sample {sample_idx} in {name}).")
    if smp.is_16bit and cvt & it.CVT_PTM8TO16:
        raise NotImplementedError(f"PTM 8-to-16-bit IT samples are not supported (sample {sample_idx} in {name}).")
    song._blocks.append((data_ptr, data_ptr + (n_channels - 1) * stored * width + length * width))
    args = (data, data_ptr, stored, length, smp.is_16bit, n_channels, cvt)
    if padding.claim(data_ptr, end, n_channels * length * width):
        # Data another sample reads too: shared, each sample decoding its own waveform when first read.
        smp._pending = (_decode_uncompressed, args, length)
        return smp
    channels = _decode_uncompressed(*args)
    smp.waveform = channels[0]
    if smp.is_stereo:
        smp.waveform_right = channels[1]
    return smp


def _load_pattern_cells(song: ITSong, data: bytes, ptr: int, pat_idx: int) -> tuple[int, dict[int, dict[int, ITNote]]]:
    """Decode one packed pattern into ``(n_rows, {channel: {row: note}})``."""
    if ptr == 0:
        return song.ROWS, {}
    if ptr + 8 > len(data):
        song.load_warnings.append(f"Pattern {pat_idx} offset is outside the file; loaded as empty.")
        return song.ROWS, {}
    packed_len, n_rows = struct.unpack_from('<HH', data, ptr)
    if n_rows < song.MIN_ROWS or n_rows > song.MAX_ROWS:
        song.load_warnings.append(f"Pattern {pat_idx} has an invalid row count {n_rows}; loaded as empty.")
        return song.ROWS, {}
    packed = data[ptr + 8:ptr + 8 + packed_len]
    song._blocks.append((ptr, ptr + 8 + packed_len))
    cells: dict[int, dict[int, ITNote]] = {}
    # "Last value" memory starts empty: reusing it before a value was stored yields nothing.
    slots = max(song._CHANNEL_OF_BYTE) + 1
    last_mask = [0] * slots
    last_note: list[int | None] = [None] * slots
    last_inst: list[int | None] = [None] * slots
    last_vol: list[int | None] = [None] * slots
    last_cmd: list[tuple[int, int] | None] = [None] * slots
    channel_of = song._CHANNEL_OF_BYTE
    volume_column = song._VOLUME_COLUMN
    letters = song._EFFECT_LETTERS
    pos = 0
    row = 0
    end = len(packed)
    while row < n_rows and pos < end:
        channel_var = packed[pos]
        pos += 1
        if channel_var == 0:
            row += 1
            continue
        channel = channel_of[channel_var]
        if channel_var & 0x80:
            if pos >= end:
                break
            last_mask[channel] = packed[pos]
            pos += 1
        mask = last_mask[channel]
        note_val = inst_val = vol_val = cmd = None
        if mask & 0x01:
            if pos >= end:
                break
            note_val = last_note[channel] = packed[pos]
            pos += 1
        if mask & 0x02:
            if pos >= end:
                break
            inst_val = last_inst[channel] = packed[pos]
            pos += 1
        if mask & 0x04:
            if pos >= end:
                break
            vol_val = last_vol[channel] = packed[pos]
            pos += 1
        if mask & 0x08:
            if pos + 2 > end:
                break
            cmd = last_cmd[channel] = (packed[pos], packed[pos + 1])
            pos += 2
        if mask & 0x10:
            note_val = last_note[channel]
        if mask & 0x20:
            inst_val = last_inst[channel]
        if mask & 0x40:
            vol_val = last_vol[channel]
        if mask & 0x80:
            cmd = last_cmd[channel]

        note = ITNote()
        if note_val is not None:
            note.period = song._decode_note(note_val)
        if inst_val is not None:
            note.instrument_idx = inst_val
        if vol_val is not None:
            note.vol_cmd, note.vol_val = it._decode_volume_column(vol_val, volume_column)
        if cmd is not None and cmd[0] != 0:
            letter = letters[cmd[0] - 1] if cmd[0] <= len(letters) else chr(_UNNAMED_EFFECT_BASE + cmd[0])
            note.effect = f"{letter}{cmd[1]:02X}"
        if not note.is_empty():
            cells.setdefault(channel, {})[row] = note
    return n_rows, cells


def read(song: ITSong, data: bytes, name: str) -> int:
    """Read the base module and return the index of the first sample or pattern span in ``song._blocks``."""
    if len(data) < it.HEADER_SIZE or data[:4] != b'IMPM':
        raise NotImplementedError(f"Not an IT module (missing IMPM header): {name}.")

    song.load_warnings = []
    song.__dict__.pop('MAX_CHANNELS', None)      # (up to 127 again only if this file has more than 64)
    song._loaded_channel_settings = None
    song.artist = ""  # IT files store no artist
    song._songname_raw = bytes(data[4:30])     # saved as loaded while it reads as the name
    song.songname = song._decode_text(song._songname_raw)
    song.highlight_minor = data[30]
    song.highlight_major = data[31]
    (order_count, instrument_count, sample_count, pattern_count,
     song.created_with, song.compatible_with, song.flags, song.special) = struct.unpack_from('<8H', data, 0x20)
    (song.global_volume, song.mix_volume, speed, tempo,
     song.panning_separation, song.pitch_wheel_depth) = struct.unpack_from('<6B', data, 0x30)
    song.initial_speed = speed or 6
    song.initial_tempo = tempo if tempo >= 31 else 125
    message_length, message_offset = struct.unpack_from('<HI', data, 0x36)
    song._reserved = bytes(data[0x3C:0x40])
    song.channel_panning = list(data[0x40:0x80])
    song.channel_volume = list(data[0x80:0xC0])

    offset = it.HEADER_SIZE
    tables_size = order_count + 4 * (instrument_count + sample_count + pattern_count)
    if len(data) < offset + tables_size:
        raise NotImplementedError(f"Invalid IT file (truncated order/offset tables): {name}.")
    song.order_list_raw = list(data[offset:offset + order_count])
    offset += order_count
    instrument_offsets = list(struct.unpack_from(f'<{instrument_count}I', data, offset))
    offset += 4 * instrument_count
    sample_offsets = list(struct.unpack_from(f'<{sample_count}I', data, offset))
    offset += 4 * sample_count
    pattern_offsets = list(struct.unpack_from(f'<{pattern_count}I', data, offset))
    offset += 4 * pattern_count
    # (start, end) of every block read, to detect data nodmod does not understand.
    song._blocks = [(0, offset)]

    # Edit history: only trusted if it ends before the first data block (else its count is bogus).
    pointers = [p for p in instrument_offsets + sample_offsets + pattern_offsets if p]
    if song.special & 0x01 and message_offset:
        pointers.append(message_offset)
    min_ptr = min(pointers, default=len(data))
    song.edit_history = []
    if song.special & 0x02 and offset + 2 <= len(data):
        n_entries = struct.unpack_from('<H', data, offset)[0]
        history_end = offset + 2 + n_entries * it.HISTORY_ENTRY_SIZE
        if history_end <= len(data) and history_end <= min_ptr:
            song.edit_history = [
                bytes(data[offset + 2 + i * it.HISTORY_ENTRY_SIZE:offset + 2 + (i + 1) * it.HISTORY_ENTRY_SIZE])
                for i in range(n_entries)
            ]
            song._blocks.append((offset, history_end))
            offset = history_end

    song.midi_config = None
    if song.flags & 0x80 or song.special & 0x08:
        if offset + it.MIDI_CONFIG_SIZE <= min(len(data), min_ptr):
            song.midi_config = bytes(data[offset:offset + it.MIDI_CONFIG_SIZE])
            song._blocks.append((offset, offset + it.MIDI_CONFIG_SIZE))
            offset += it.MIDI_CONFIG_SIZE      # pattern and channel names follow it
        else:
            song.load_warnings.append("The header announces a MIDI configuration, but the file has no room "
                                      "for one before its data; it is ignored and not saved.")

    song.pattern_names = []
    song.channel_names = []
    song._pattern_names_raw = []   # the stored names, saved as loaded while they read as the names
    song._channel_names_raw = []
    for tag, size, target, raws in ((b'PNAM', it.PATTERN_NAME_SIZE, song.pattern_names, song._pattern_names_raw),
                                    (b'CNAM', it.CHANNEL_NAME_SIZE, song.channel_names, song._channel_names_raw)):
        if data[offset:offset + 4] == tag and offset + 8 <= len(data):
            chunk_len = struct.unpack_from('<I', data, offset + 4)[0]
            chunk = data[offset + 8:offset + 8 + chunk_len]
            raws.extend(bytes(chunk[i:i + size]) for i in range(0, len(chunk) - size + 1, size))
            target.extend(song._decode_text(raw) for raw in raws)
            song._blocks.append((offset, offset + 8 + chunk_len))
            offset += 8 + chunk_len
    # The number of channel names counts towards the channel count (see below);
    # trailing empty names carry no other information.
    named_channels = len(song.channel_names)
    while song.channel_names and not song.channel_names[-1]:
        song.channel_names.pop()
    song._read_header_extra(data, offset, min_ptr)

    song.message = ""
    if song.special & 0x01 and message_length and message_offset < len(data):
        raw = data[message_offset:message_offset + message_length].split(b'\x00', 1)[0]
        song._blocks.append((message_offset, min(len(data), message_offset + message_length)))
        song.message = raw.decode('latin-1').replace('\r\n', '\n').replace('\r', '\n')

    old_instruments = song.compatible_with < 0x200
    song.instruments = [load_instrument(song, data, ptr, old_instruments) for ptr in instrument_offsets]
    first_data_block = len(song._blocks)
    padding = _Padding(len(data))
    song.samples = [load_sample(song, data, ptr, idx, name, padding)
                    for idx, ptr in enumerate(sample_offsets, start=1)]

    # Order entries may refer to patterns that are not stored. They stay in pattern_seq
    # and are skipped during traversal, as they are when playing.
    _check_pattern_repeats(_pattern_spans(lambda at, n: data[at:at + n], len(data), pattern_offsets), len(data))
    decoded = [_load_pattern_cells(song, data, ptr, idx) for idx, ptr in enumerate(pattern_offsets)]
    # The channel count is not stored: use the highest channel with notes, or the
    # number of channel names if that is larger.
    used_channels = max((max(cells, default=-1) + 1 for _, cells in decoded), default=0)
    if used_channels > song.MAX_CHANNELS:
        song._allow_extended_channels()
    song._n_channels = max(1, used_channels, min(named_channels, song.MAX_CHANNELS))
    # The grid of each pattern is built when it is first used (see Pattern._from_cells).
    song.patterns = [Pattern._from_cells(n_rows, song._n_channels, ITNote, cells) for n_rows, cells in decoded]
    return first_data_block
