"""Write the IT portion of IT and MPTM modules, including pending samples."""

from __future__ import annotations

import array
import copy
import struct
import sys
import warnings
from typing import TYPE_CHECKING

from . import _it_envelope, _it_layout as it
from ._it_codec import _compress_it_channel, _compressed_extent
from ._it_load import _decompress_it_sample
from ._song_util import _check_field, _check_fields, _encode_latin1, _stored_text, _user_stacklevel
from .playback import row_cells
from .types import ITInstrument, ITSample, Pattern, Sample

if TYPE_CHECKING:
    from .itsong import ITSong


def _compress_mode(value: object) -> str | None:
    """The sample compression ``save(compress_samples=value)`` asks for: None (uncompressed), ``'it214'``,
    ``'it215'`` or ``'preserve'``."""
    if value is False:
        return None
    if value is True:
        return 'it215'
    if isinstance(value, str) and value in ('it214', 'it215', 'preserve'):
        return value
    raise ValueError(f"Invalid compress_samples {value!r} (expected False, True, 'it214', 'it215' or 'preserve').")


def _without_opl(smp: ITSample) -> ITSample:
    """A shallow copy of ``smp`` without its OPL patch (to encode the rest of its header)."""
    plain = copy.copy(smp)
    plain.opl_patch = None
    return plain


def _encode_pattern(song: ITSong, pat: Pattern) -> bytes:
    """Pack one pattern using IT's mask and last-value compression."""
    if pat.n_channels > song.MAX_CHANNELS:
        raise ValueError(f"IT patterns support at most {song.MAX_CHANNELS} channels (got {pat.n_channels}).")
    out = bytearray()
    last_mask = [-1] * song.MAX_CHANNELS
    last: list[list[tuple[int, ...] | None]] = [[None, None, None, None] for _ in range(song.MAX_CHANNELS)]
    volume_column = song._VOLUME_COLUMN
    for row in range(pat.n_rows):
        for channel, note in row_cells(pat, row):     # (only the stored cells while the grid is not built)
            fields: list[tuple[int, ...] | None] = [None, None, None, None]  # note, instrument, volume column, effect
            try:
                if note.period != '':
                    fields[0] = (song._encode_note(note.period),)
                if note.instrument_idx:
                    if not 0 < note.instrument_idx <= 255:
                        raise ValueError(f"Invalid IT instrument index {note.instrument_idx} (expected 1-255).")
                    fields[1] = (note.instrument_idx,)
                vol_cmd = getattr(note, 'vol_cmd', '')
                vol_val = getattr(note, 'vol_val', -1)
                if vol_cmd != '' and vol_val >= 0:
                    fields[2] = (it._encode_volume_column(vol_cmd, vol_val, volume_column),)
                if note.effect != '':
                    fields[3] = song._encode_effect(note.effect)
            except ValueError as exc:
                raise ValueError(f"row {row}, channel {channel}: {exc}") from None
            if all(f is None for f in fields):
                continue
            mask = 0
            values = bytearray()
            for bit, value in enumerate(fields):
                if value is None:
                    continue
                if last[channel][bit] == value:
                    mask |= 0x10 << bit
                else:
                    mask |= 0x01 << bit
                    last[channel][bit] = value
                    values.extend(value)
            if mask == last_mask[channel]:
                out.append(channel + 1)
            else:
                out.append((channel + 1) | 0x80)
                out.append(mask)
                last_mask[channel] = mask
            out.extend(values)
        out.append(0)
    if len(out) > 0xFFFF:
        raise ValueError(f"IT pattern data too large ({len(out)} bytes packed, limit 65535).")
    return bytes(out)


def encode_instrument(song: ITSong, inst: ITInstrument) -> bytes:
    """Encode an instrument into its 554-byte IT 2.x block."""
    out = bytearray(it.INSTRUMENT_SIZE)
    out[0:4] = b'IMPI'
    out[4:16] = _stored_text(getattr(inst, '_it_filename_raw', None), inst.filename, 12)
    def label() -> str:   # (only for an error)
        return f"Instrument {next((i for i, x in enumerate(song.instruments, start=1) if x is inst), 0)}"
    if not 0 <= inst.panning <= 64 and inst.panning != getattr(inst, '_stored_panning', None):
        _check_field(f"{label()} panning", inst.panning, 0, 64)
    dfp = (inst.panning & 0x7F) | (0 if inst.use_panning else 0x80)
    _check_fields(label, [
        *((name.replace('_', ' '), getattr(inst, name), 0, 0xFF) for name in (
            'new_note_action', 'duplicate_check_type', 'duplicate_check_action', 'pitch_pan_center',
            'global_volume', 'random_volume', 'random_panning', 'midi_channel', 'midi_program')),
        ('pitch pan separation', inst.pitch_pan_separation, -0x80, 0x7F),
        ('fadeout', inst.fadeout, 0, 0xFFFF), ('midi bank', inst.midi_bank, 0, 0xFFFF)])
    struct.pack_into(
        '<BBBHbBBBBBHB', out, 0x11,
        inst.new_note_action, inst.duplicate_check_type, inst.duplicate_check_action, inst.fadeout,
        inst.pitch_pan_separation, inst.pitch_pan_center, inst.global_volume, dfp,
        inst.random_volume, inst.random_panning, inst._tracker_version, inst._num_samples,
    )
    out[0x20:0x3A] = _stored_text(getattr(inst, '_it_name_raw', None), inst.name, 26)
    out[0x3A] = (inst.filter_cutoff & 0x7F) | (0x80 if inst.use_filter_cutoff else 0)
    out[0x3B] = (inst.filter_resonance & 0x7F) | (0x80 if inst.use_filter_resonance else 0)
    out[0x3C], out[0x3D] = inst.midi_channel, inst.midi_program
    struct.pack_into('<H', out, 0x3E, inst.midi_bank)
    if len(inst.keyboard) != 120:
        raise ValueError(f"IT keyboard maps must have 120 entries (got {len(inst.keyboard)}).")
    if any(not 0 <= sample_idx <= 255 for _, sample_idx in inst.keyboard):
        raise ValueError(f"Instrument {inst.name!r}: a note map can name samples 1-255.")
    for i, (note, sample_idx) in enumerate(inst.keyboard):
        out[0x40 + 2 * i], out[0x41 + 2 * i] = note, sample_idx
    out[0x130:0x182] = _it_envelope.encode(inst.volume_envelope, lambda: f"{label()} volume envelope")
    out[0x182:0x1D4] = _it_envelope.encode(inst.panning_envelope, lambda: f"{label()} panning envelope")
    out[0x1D4:0x226] = _it_envelope.encode(inst.pitch_envelope, lambda: f"{label()} pitch envelope")
    out[0x226:it.INSTRUMENT_SIZE] = bytes(inst._padding).ljust(4, b'\x00')[:4]
    return bytes(out)


def encode_sample_header(song: ITSong, smp: ITSample, data_ptr: int, codec: str | None = None) -> bytes:
    """Encode a sample header: signed PCM, uncompressed or (``codec`` ``'it214'`` / ``'it215'``)
    compressed, or an OPL patch."""
    _check_fields(lambda: next((f"Sample {i}" for i, s in enumerate(song.samples, start=1) if s is smp), "Sample"), (
        ('loop start', smp.repeat_point, 0, 0xFFFFFFFF),
        ('loop end', smp.repeat_point + smp.repeat_len, 0, 0xFFFFFFFF),
        ('sustain loop start', smp.sustain_loop_start, 0, 0xFFFFFFFF),
        ('sustain loop end', smp.sustain_loop_start + smp.sustain_loop_len, 0, 0xFFFFFFFF),
        ('C5 speed', smp.c5speed, 0, 0xFFFFFFFF),
        ('global volume', smp.global_volume, 0, 0xFF), ('volume', smp.volume, 0, 0xFF), ('panning', smp.panning, 0, 127 if smp.panning == getattr(smp, '_stored_panning', None) else 64),
        ('vibrato speed', smp.vibrato_speed, 0, 0xFF), ('vibrato depth', smp.vibrato_depth, 0, 0xFF),
        ('vibrato rate', smp.vibrato_rate, 0, 0xFF), ('vibrato type', smp.vibrato_type, 0, 0xFF)))
    if _stored_opl_patch(smp) is not None:
        out = bytearray(encode_sample_header(song, _without_opl(smp), 0))
        # The loop bits as for PCM samples (from loop_type and sustain_loop_type); the data bits as stored.
        loop_bits = it.SMP_LOOP | it.SMP_SUSTAIN | it.SMP_BIDI_LOOP | it.SMP_BIDI_SUSTAIN
        out[0x12] = smp._flags & ~loop_bits | out[0x12] & loop_bits | it.SMP_DATA
        out[0x2E] = it.CVT_OPL
        struct.pack_into('<I', out, 0x30, it.OPL_PATCH_SIZE)
        struct.pack_into('<I', out, 0x48, data_ptr)
        return bytes(out)
    frames = smp._frame_count()          # (data not decoded yet stays so)
    flags = 0
    if frames:
        flags |= it.SMP_DATA
        if codec is not None:
            flags |= it.SMP_COMPRESSED
    if smp.is_16bit:
        flags |= it.SMP_16BIT
    if smp.is_stereo:
        flags |= it.SMP_STEREO  # kept on empty samples too, as loaded
    if smp.loop_type != Sample.LOOP_NONE:
        flags |= it.SMP_LOOP | (it.SMP_BIDI_LOOP if smp.loop_type == Sample.LOOP_PINGPONG else 0)
    else:
        flags |= smp._flags & it.SMP_BIDI_LOOP  # dormant ping-pong bit, kept as loaded
    if smp.sustain_loop_type != Sample.LOOP_NONE:
        flags |= it.SMP_SUSTAIN | (it.SMP_BIDI_SUSTAIN if smp.sustain_loop_type == Sample.LOOP_PINGPONG else 0)
    else:
        flags |= smp._flags & it.SMP_BIDI_SUSTAIN
    out = bytearray(it.SAMPLE_HEADER_SIZE)
    out[0:4] = b'IMPS'
    out[4:16] = _stored_text(getattr(smp, '_it_filename_raw', None), smp.filename, 12)
    out[0x11], out[0x12], out[0x13] = smp.global_volume, flags, smp.volume
    out[0x14:0x2E] = _stored_text(getattr(smp, '_it_name_raw', None), smp.name, 26)
    out[0x2E] = it.CVT_SIGNED | (it.CVT_DELTA if frames and codec == 'it215' else 0)
    out[0x2F] = (smp.panning & 0x7F) | (0x80 if smp.use_panning else 0)
    struct.pack_into(
        '<7I', out, 0x30, frames,
        smp.repeat_point, smp.repeat_point + smp.repeat_len, smp.c5speed,
        smp.sustain_loop_start, smp.sustain_loop_start + smp.sustain_loop_len,
        data_ptr if frames else 0,
    )
    out[0x4C:0x50] = bytes([smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_rate, smp.vibrato_type])
    return bytes(out)


def _stored_opl_patch(smp: ITSample) -> bytes | None:
    """The OPL patch of a sample, while it has no PCM, else None."""
    patch = getattr(smp, 'opl_patch', None)
    return patch if patch is not None and not smp._frame_count() else None


def _encode_sample_blob(smp: ITSample, compress: str | None) -> tuple[bytes | memoryview, str | None]:
    """Encode a sample's data for the ``compress`` mode of :meth:`save` (None: uncompressed).

    :return: ``(the bytes, 'it214' / 'it215' when they are compressed, else None)``.
    """
    if compress is None or _stored_opl_patch(smp) is not None or not smp._frame_count():
        return _encode_sample_data(smp), None
    if compress == 'preserve':
        if not smp.was_compressed:
            return _encode_sample_data(smp), None
        compress = 'it215' if smp._cvt & it.CVT_DELTA else 'it214'
    blocks = _stored_blocks(smp, compress)
    if blocks is not None:
        return blocks, compress
    channels = _sample_channels(smp)
    it215 = compress == 'it215'
    return b''.join(_compress_it_channel(pcm, smp.is_16bit, it215) for pcm in channels), compress


def _stored_blocks(smp: ITSample, codec: str) -> memoryview | None:
    """Whole blocks that still describe this sample, without decoding pending data."""
    pending = smp.__dict__.get('_pending')
    if pending is not None and pending[0] is _decompress_it_sample:
        source, digest = pending[1], None
    elif smp._compressed_source is not None:
        source, digest = smp._compressed_source
    else:
        return None
    data, data_ptr, length, is_16bit, it215, n_channels, stored = source
    if (codec != ('it215' if it215 else 'it214') or length != stored or length != smp._frame_count()
            or is_16bit != smp.is_16bit or n_channels != (2 if smp.is_stereo else 1)):
        return None
    if digest is not None:
        _sample_channels(smp)  # Check lengths and types before comparing the raw bytes.
        if smp._pcm_digest() != digest:
            return None
    end = _compressed_extent(data, data_ptr, length, is_16bit, n_channels)
    return None if end is None else memoryview(data)[data_ptr:end]


def _check_stereo(smp: ITSample, sample_idx: int | None = None) -> None:
    """Check channel counts, lengths and PCM widths without decoding pending data."""
    frames = smp._frame_count()
    pending = smp.__dict__.get('_pending')
    if pending is not None:
        # Both IT decoders return the requested frame count for each stored channel.
        right_frames = frames if pending[1][5] == 2 else None
    else:
        right = smp.waveform_right
        right_frames = None if right is None else len(right)
    if not smp.is_stereo and right_frames:
        label = 'IT sample' if sample_idx is None else f"Sample {sample_idx}"
        raise ValueError(f"{label} has waveform_right data but is_stereo is false.")
    if smp.is_stereo and (right_frames or 0) != frames:
        if sample_idx is None:
            raise ValueError("Stereo IT samples need waveform_right with the same length as waveform.")
        found = 'none' if right_frames is None else f"{right_frames} frames"
        raise ValueError(f"Sample {sample_idx} is stereo: waveform_right needs the same length as "
                         f"waveform ({frames} frames; found {found}).")
    if frames:
        expected = 'h' if smp.is_16bit else 'b'
        if pending is not None:
            decode, args, _ = pending
            wide = args[3] if decode is _decompress_it_sample else args[4]
            wrong = 'waveform' if bool(wide) != smp.is_16bit else None
        elif smp.waveform.typecode != expected:
            wrong = 'waveform'
        elif smp.is_stereo and smp.waveform_right is not None and smp.waveform_right.typecode != expected:
            wrong = 'waveform_right'
        else:
            wrong = None
        if wrong:
            prefix = '' if sample_idx is None else f"Sample {sample_idx} "
            raise ValueError(f"{prefix}{wrong}: IT {16 if smp.is_16bit else 8}-bit samples need array('{expected}') data.")


def _sample_channels(smp: ITSample, sample_idx: int | None = None) -> list[array.array[int]]:
    """The channels of a sample's PCM (left then right for stereo), checked for saving."""
    _check_stereo(smp, sample_idx)
    channels = [smp.waveform]
    if smp.is_stereo and smp.waveform_right:
        channels.append(smp.waveform_right)
    return channels


def _encode_sample_data(smp: ITSample) -> bytes:
    """Encode sample PCM as little-endian signed data (left then right for stereo)."""
    patch = _stored_opl_patch(smp)
    if patch is not None:
        _check_stereo(smp)
        return patch
    expected = 'h' if smp.is_16bit else 'b'
    out = bytearray()
    for pcm in _sample_channels(smp):
        if sys.byteorder == 'little':
            out += pcm.tobytes()          # already in the stored byte order
        else:
            chunk = array.array(expected, pcm)
            chunk.byteswap()
            out += chunk.tobytes()
    return bytes(out)


def build_file(song: ITSong, compress: str | None = None) -> bytes:
    """Serialize the whole song into IT file bytes (``compress``: see :func:`_compress_mode`)."""
    orders = song._build_order_list_for_save()
    n_ins, n_smp, n_pat = len(song.instruments), len(song.samples), len(song.patterns)
    # Readers find extension data after the last sample or pattern data: a song with neither
    # stores an empty pattern to mark where it is (it loads back as an unused empty pattern).
    anchor_pattern = not song.patterns and not song.samples and song._has_extension_tail()
    n_pat += anchor_pattern
    if n_pat > 0xFFFF or n_ins > 0xFFFF or n_smp > 0xFFFF:
        raise ValueError("Too many IT patterns, instruments, or samples.")

    special = song.special & ~0x0B  # message / history / MIDI bits are recomputed below
    flags = song.flags & ~0x80
    if song.message:
        special |= 0x01
    if song.edit_history or song.special & 0x02:
        special |= 0x02
    if song.midi_config is not None:
        if len(song.midi_config) != it.MIDI_CONFIG_SIZE:
            raise ValueError(f"IT MIDI configuration must be {it.MIDI_CONFIG_SIZE} bytes.")
        special |= 0x08
        flags |= song.flags & 0x80
    created_with = song.created_with
    if created_with < 0x214 and any(s.is_stereo for s in song.samples):
        created_with = 0x214  # older versions' stereo flag is ignored on load
    compatible_with = song.compatible_with
    if song.instruments:                 # written in the IT 2.x layout, which needs 0x200
        compatible_with = max(compatible_with, 0x200)
    blobs = []
    for idx, smp in enumerate(song.samples, start=1):
        try:
            blobs.append(_encode_sample_blob(smp, compress))
        except ValueError as exc:
            raise ValueError(f"Sample {idx} {exc}") from exc
    if compatible_with < 0x215 and any(codec == 'it215' for _, codec in blobs):
        # Readers take a sample's IT 2.15 flag only from a file compatible with IT 2.15 (IT 2.14 samples
        # are read by their flag alone, whatever the versions).
        changed = song._version_raise_text(created_with, compatible_with, bytes(song._reserved))
        if changed:
            warnings.warn(changed, stacklevel=_user_stacklevel())
        compatible_with = 0x215

    extras = bytearray()
    if special & 0x02:
        extras += struct.pack('<H', len(song.edit_history))
        for entry in song.edit_history:
            if len(entry) != it.HISTORY_ENTRY_SIZE:
                raise ValueError(f"IT edit history entries must be {it.HISTORY_ENTRY_SIZE} bytes.")
            extras += entry
    if song.midi_config is not None:
        extras += song.midi_config
    channel_names, keep_channel_count = song._channel_names_for_save()
    for tag, names, size, force, raws in (
            (b'PNAM', song.pattern_names, it.PATTERN_NAME_SIZE, False, getattr(song, '_pattern_names_raw', [])),
            (b'CNAM', channel_names, it.CHANNEL_NAME_SIZE, keep_channel_count, getattr(song, '_channel_names_raw', []))):
        if any(names) or (force and names):
            chunk = b''.join(_stored_text(raws[i] if i < len(raws) else None, name, size)
                             for i, name in enumerate(names))
            extras += tag + struct.pack('<I', len(chunk)) + chunk
    extras += song._header_extra_bytes() + bytes(song._save_padding)

    tables_pos = it.HEADER_SIZE + len(orders)
    pos = tables_pos + 4 * (n_ins + n_smp + n_pat) + len(extras)
    # Keep the original compressed blocks as views until the final join copies them into the file.
    body: list[bytes | memoryview] = []

    message_bytes = b''
    message_offset = 0
    if song.message:
        message_bytes = _encode_latin1(song.message.replace('\n', '\r'), 'Message') + b'\x00'
        if len(message_bytes) > 0xFFFF:
            raise ValueError("IT song message is too long.")
        message_offset = pos
        body.append(message_bytes)
        pos += len(message_bytes)

    instrument_ptrs = []
    for inst in song.instruments:
        instrument_ptrs.append(pos)
        body.append(encode_instrument(song, inst))
        pos += it.INSTRUMENT_SIZE

    sample_ptrs = []
    data_pos = pos + it.SAMPLE_HEADER_SIZE * n_smp
    for smp, (blob, codec) in zip(song.samples, blobs):
        sample_ptrs.append(pos)
        body.append(encode_sample_header(song, smp, data_pos, codec))
        pos += it.SAMPLE_HEADER_SIZE
        data_pos += len(blob)
    body.extend(blob for blob, _ in blobs)
    pos = data_pos

    pattern_ptrs = []
    for pat_idx, pat in enumerate(song.patterns):
        if pat.n_rows < song.MIN_ROWS or pat.n_rows > song.MAX_ROWS:
            raise ValueError(f"Invalid {song.file_extension.upper()} pattern row count {pat.n_rows} in pattern {pat_idx}.")
        try:
            packed = _encode_pattern(song, pat)
        except ValueError as exc:
            raise ValueError(f"Pattern {pat_idx}, {exc}") from None
        if pat.n_rows == song.ROWS and len(packed) == pat.n_rows:
            pattern_ptrs.append(0)  # empty 64-row pattern
            continue
        pattern_ptrs.append(pos)
        block = struct.pack('<HH4x', len(packed), pat.n_rows) + packed
        body.append(block)
        pos += len(block)
    if pattern_ptrs and not any(pattern_ptrs) and not song.samples and song._has_extension_tail():
        # Readers find extension data after the last sample or pattern data: with none
        # (no samples, only empty 64-row patterns), store the first pattern to mark where it is.
        packed = _encode_pattern(song, song.patterns[0])
        pattern_ptrs[0] = pos
        block = struct.pack('<HH4x', len(packed), song.patterns[0].n_rows) + packed
        body.append(block)
        pos += len(block)
    if anchor_pattern:
        pattern_ptrs.append(pos)
        block = struct.pack('<HH4x', song.ROWS, song.ROWS) + bytes(song.ROWS)
        body.append(block)
        pos += len(block)

    header = bytearray(it.HEADER_SIZE)
    header[0:4] = b'IMPM'
    header[4:30] = _stored_text(getattr(song, '_songname_raw', None), song.songname, 26)
    speed, tempo = song._header_speed_tempo()
    _check_fields(lambda: "Song", [
        *((name, value, 0, 0xFF) for name, value in (
            ('highlight minor', song.highlight_minor), ('highlight major', song.highlight_major),
            ('global volume', song.global_volume), ('mix volume', song.mix_volume), ('initial speed', speed),
            ('initial tempo', tempo), ('panning separation', song.panning_separation),
            ('pitch wheel depth', song.pitch_wheel_depth))),
        *((name, value, 0, 0xFFFF) for name, value in (
            ('created with', created_with), ('compatible with', compatible_with), ('flags', flags),
            ('special', special))),
        *((f"channel {ch} panning", value, 0, 0xFF) for ch, value in enumerate(song.channel_panning[:max(64, song.n_channels)], start=1)),
        *((f"channel {ch} volume", value, 0, 0xFF) for ch, value in enumerate(song.channel_volume[:max(64, song.n_channels)], start=1))])
    header[30], header[31] = song.highlight_minor, song.highlight_major
    struct.pack_into('<8H', header, 0x20, len(orders), n_ins, n_smp, n_pat,
                     created_with, compatible_with, flags, special)
    struct.pack_into('<6B', header, 0x30, song.global_volume, song.mix_volume, speed,
                     tempo, song.panning_separation, song.pitch_wheel_depth)
    struct.pack_into('<HI', header, 0x36, len(message_bytes), message_offset)
    header[0x3C:0x40] = song._reserved
    if len(song.channel_panning) != song.MAX_CHANNELS or len(song.channel_volume) != song.MAX_CHANNELS:
        raise ValueError(f"Channel panning and volume tables must have {song.MAX_CHANNELS} entries.")
    header[0x40:0x80] = bytes(song.channel_panning[:64])   # the header holds 64 channels
    header[0x80:0xC0] = bytes(song.channel_volume[:64])

    body.append(song._extension_tail(pos))   # after the last sample and pattern data, where readers look for it

    tables = struct.pack(f'<{n_ins + n_smp + n_pat}I', *instrument_ptrs, *sample_ptrs, *pattern_ptrs)
    return b''.join((header, bytes(orders), tables, extras, *body))
