"""Probes that follow offsets in the module's tables to inspect related headers."""

from __future__ import annotations

import dataclasses
import struct
from typing import TYPE_CHECKING

from . import _module_io, _ssb
from ._amf_probe import _probe_amf as _probe_amf
from ._dsm_probe import _probe_dsm as _probe_dsm
from ._dsym_probe import _probe_dsym as _probe_dsym
from ._dtm_probe import _probe_dtm as _probe_dtm
from ._gdm_probe import _probe_gdm as _probe_gdm
from ._graoumf_probe import _probe_gt2 as _probe_gt2, _probe_gtk as _probe_gtk
from ._psm_probe import _probe_psm as _probe_psm
from ._probe_med import _probe_med as _probe_med
from ._probe_samples import _s3m_sample_repeats

if TYPE_CHECKING:
    from .probe import ProbeResult


def _probe_xm(path: str | bytes, src: _module_io.Peek) -> ProbeResult:
    from .probe import ProbeResult
    from ._xm_validation import xm_header_problem, xm_pattern_problem
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}
    data = src.head

    if len(data) < 80:
        errors.append(f"XM header is truncated ({len(data)} bytes, expected at least 80).")
        return ProbeResult(path, 'xm', False, None, tuple(warnings), tuple(errors), metadata)

    if not data.startswith(b'Extended Module: '):
        errors.append("Missing XM signature 'Extended Module: '.")
        return ProbeResult(path, 'xm', False, None, tuple(warnings), tuple(errors), metadata)

    # What load refuses (the header, then the 9-byte pattern headers, read where they are).
    problem = xm_header_problem(data, src.size) or xm_pattern_problem(
        src.at, 60 + struct.unpack_from('<I', data, 60)[0], struct.unpack_from('<H', data, 70)[0], src.size)
    if problem:
        return ProbeResult(path, 'xm', False, None, (), (problem,), {})

    tracker_name = data[38:58].rstrip(b'\x00').decode('latin-1', errors='replace')
    metadata['tracker_name'] = tracker_name
    metadata['version'] = struct.unpack_from('<H', data, 58)[0]
    header_size = struct.unpack_from('<I', data, 60)[0]
    metadata['header_size'] = header_size

    metadata['song_length'] = struct.unpack_from('<H', data, 64)[0]
    metadata['restart_position'] = struct.unpack_from('<H', data, 66)[0]
    metadata['n_channels'] = struct.unpack_from('<H', data, 68)[0]
    metadata['n_patterns'] = struct.unpack_from('<H', data, 70)[0]
    metadata['n_instruments'] = struct.unpack_from('<H', data, 72)[0]
    metadata['default_speed'] = struct.unpack_from('<H', data, 76)[0]
    metadata['default_tempo'] = struct.unpack_from('<H', data, 78)[0]

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='xm',
        supported=supported,
        loader='XMSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _probe_s3m(path: str | bytes, src: _module_io.Peek) -> ProbeResult:
    from .probe import ProbeResult
    data = src.head
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}

    if len(data) < 96:
        errors.append(f"S3M header is truncated ({len(data)} bytes, expected at least 96).")
        return ProbeResult(path, 's3m', False, None, tuple(warnings), tuple(errors), metadata)

    sig1 = data[28]
    song_type = data[29]
    sig = data[44:48]
    order_count, instrument_count, pattern_count, _flags, _tracker, sample_type = struct.unpack_from('<6H', data, 32)

    metadata['sig1'] = sig1
    metadata['song_type'] = song_type
    metadata['signature'] = sig.decode('latin-1', errors='replace')
    metadata['order_count'] = order_count
    metadata['instrument_count'] = instrument_count
    metadata['pattern_count'] = pattern_count
    metadata['sample_type'] = sample_type

    if song_type != 0x10:
        errors.append(f"Not an S3M module (type={song_type:#04x}, expected 0x10).")
    if sig1 != 0x1A:
        warnings.append(f"Non-standard S3M EOF marker at byte 28 ({sig1:#04x}, expected 0x1a); loading anyway.")
    if sig != b'SCRM':
        errors.append(f"Missing S3M signature 'SCRM' (found {sig!r}).")
    if sample_type not in (1, 2):
        errors.append(f"Unsupported S3M sample type {sample_type}.")
    if instrument_count > 99:
        errors.append(f"Too many instruments {instrument_count} (supported up to 99).")

    table_offset = 96 + order_count
    table_size = 2 * instrument_count + 2 * pattern_count
    if src.size < table_offset + table_size:
        errors.append("Truncated S3M parapointer tables.")
    else:
        instrument_ptrs = struct.unpack(f'<{instrument_count}H', src.at(table_offset, 2 * instrument_count))

        for inst_idx, para in enumerate(instrument_ptrs, start=1):
            inst_offset = para << 4
            if inst_offset + 80 > src.size:
                errors.append(f"Invalid S3M instrument pointer at slot {inst_idx}.")
                continue
            header = src.at(inst_offset, 32)
            inst_type = header[0]
            if 2 <= inst_type <= 7:
                continue  # Adlib instrument: loaded and saved as stored
            if inst_type not in (0, 1):
                errors.append(f"Unsupported S3M instrument type {inst_type} at instrument {inst_idx}.")
                continue
            if inst_type == 1 and header[30] != 0:   # (stereo samples, flag 0x02, load)
                errors.append(f"Packed S3M samples are unsupported (instrument {inst_idx}).")
        pattern_ptrs = struct.unpack(f'<{pattern_count}H', src.at(table_offset + 2 * instrument_count,
                                                                  2 * pattern_count))
        for pat_idx, para in enumerate(pattern_ptrs):
            if para and (para << 4) + 2 > src.size:     # (as the load refuses it)
                errors.append(f"Invalid S3M pattern pointer for pattern {pat_idx}.")
                break
        if not errors:
            problem = _s3m_sample_repeats(src, [para << 4 for para in instrument_ptrs])
            if problem:
                errors.append(problem)
        if not errors:
            from .s3msong import _pattern_spans as _s3m_pattern_spans
            from .song import _check_pattern_repeats
            try:
                _check_pattern_repeats(_s3m_pattern_spans(src.at, src.size, [para << 4 for para in pattern_ptrs]),
                                       src.size)
            except NotImplementedError as exc:
                errors.append(str(exc))

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='s3m',
        supported=supported,
        loader='S3MSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _probe_mptm(path: str | bytes, src: _module_io.Peek) -> ProbeResult:
    from .probe import _is_mptm
    result = _probe_it(path, src)
    errors = list(result.errors)
    is_mptm = _is_mptm(src)
    if not is_mptm:
        errors.append("Not an MPTM file: no extension block at the end of the file.")
    elif 0x88A < struct.unpack_from('<H', src.head, 0x28)[0] <= 0x88D:
        errors.append("MPTM files with the older order-list layout (versions 0x88B–0x88D) are unsupported.")
    supported = not errors
    metadata = dict(result.metadata)
    warnings = list(result.warnings)
    if is_mptm:
        try:
            metadata.update(_mptm_sequence_metadata(src))
        except _ssb.SsbError as exc:
            warnings.append(f"MPTM order lists cannot be read ({exc}); the IT header's values are given.")
    return dataclasses.replace(result, detected_format='mptm', supported=supported,
                               loader='MPTMSong' if supported else None, errors=tuple(errors),
                               warnings=tuple(warnings), metadata=metadata)


def _mptm_sequence_metadata(src: _module_io.Peek) -> dict[str, object]:
    """The selected sequence's order count, speed and tempo, from the extension block at the end of an MPTM file
    (the IT header holds at most 256 orders and a tempo of 255)."""
    ptr = struct.unpack('<I', src.at(src.size - 4, 4))[0]
    top, _ = _ssb.read(src.at(ptr, src.size - ptr))      # the block's offsets count from its start
    out: dict[str, object] = {}
    legacy = top.get(b'2')
    if legacy is not None and len(legacy) >= 2:
        out['order_count'] = min(struct.unpack_from('<H', legacy)[0], (len(legacy) - 2) // 2)
    raw = top.get(b'mptSeqC')
    if raw is None:
        return out
    block, _ = _ssb.read(raw)
    current = _ssb.uint(block.get(b'c'))
    entry = block.get(bytes([current])) if current < 256 else None   # sequence keys are one byte
    if entry is None:
        return out
    item, _ = _ssb.read(entry)
    orders = item.get(b'a')
    if b'l' in item:
        out['order_count'] = min(_ssb.uint(item.get(b'l')), len(orders) // 2 if orders is not None else 0)
    tempo, speed = _ssb.uint(item.get(b't')), _ssb.uint(item.get(b's'))
    if tempo > 0:                        # 1/10000 BPM
        out['initial_tempo'] = tempo // 10000 if tempo % 10000 == 0 else tempo / 10000
    if speed > 0:
        out['initial_speed'] = speed
    return out


def _probe_it(path: str | bytes, src: _module_io.Peek) -> ProbeResult:
    from .probe import ProbeResult
    data = src.head
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}

    if len(data) < 0xC0 or not data.startswith(b'IMPM'):
        errors.append(f"IT header is truncated or missing 'IMPM' ({len(data)} bytes).")
        return ProbeResult(path, 'it', False, None, tuple(warnings), tuple(errors), metadata)

    order_count, instrument_count, sample_count, pattern_count, cwt, cmwt, flags, special = struct.unpack_from(
        '<8H', data, 0x20
    )
    metadata['songname'] = data[4:30].split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' ')
    metadata['created_with'] = cwt
    metadata['compatible_with'] = cmwt
    metadata['flags'] = flags
    metadata['special'] = special
    metadata['uses_instruments'] = bool(flags & 0x04)
    metadata['order_count'] = order_count
    metadata['instrument_count'] = instrument_count
    metadata['sample_count'] = sample_count
    metadata['pattern_count'] = pattern_count
    metadata['initial_speed'] = data[0x32]
    metadata['initial_tempo'] = data[0x33]

    table_offset = 0xC0 + order_count
    table_size = 4 * (instrument_count + sample_count + pattern_count)
    if src.size < table_offset + table_size:
        errors.append("Truncated IT offset tables.")
    else:
        from .itsong import _MAX_SAMPLE_LENGTH, _sample_frames
        from .song import _Padding
        sample_ptrs = struct.unpack(f'<{sample_count}I', src.at(table_offset + 4 * instrument_count, 4 * sample_count))
        compressed = 0
        padding = _Padding(src.size)     # the samples' data as ITSong._load_sample counts it (see _Padding)
        for smp_idx, ptr in enumerate(sample_ptrs, start=1):
            if ptr == 0:
                continue
            raw = src.at(ptr, 0x50).ljust(0x50, b'\x00') if ptr + 4 <= src.size else bytes(0x50)
            length = min(struct.unpack_from('<I', raw, 0x30)[0], _MAX_SAMPLE_LENGTH)
            data_ptr, smp_flags = struct.unpack_from('<I', raw, 0x48)[0], raw[0x12]
            if raw[:4] == b'IMPS' and smp_flags & 0x01 and length and raw[0x2E] != 0x40 and not errors:
                width = 2 if smp_flags & 0x02 else 1
                n_channels = 2 if smp_flags & 0x04 and cwt >= 0x214 else 1
                kept, end, _ = _sample_frames(src.at, src.size, data_ptr, length, width, n_channels,
                                              bool(smp_flags & 0x08), padding)
                try:
                    if smp_flags & 0x08:     # (compressed: the blocks read count even when none decode)
                        if min(end, src.size) > data_ptr:
                            padding.claim(data_ptr, end, max(n_channels * kept * width, min(end, src.size) - data_ptr))
                    elif kept:
                        padding.claim(data_ptr, end, n_channels * kept * width)
                except NotImplementedError as exc:
                    errors.append(str(exc))
            header = src.at(ptr, 0x30) if ptr + 80 <= src.size else b''
            if header[:4] != b'IMPS':
                warnings.append(f"Invalid IT sample header at sample {smp_idx}; it loads as empty.")
                continue
            smp_flags, cvt = header[0x12], header[0x2E]
            if not smp_flags & 0x01:
                continue
            if smp_flags & 0x08:
                compressed += 1
            elif not smp_flags & 0x02 and cvt == 0xFF:
                errors.append(f"ADPCM-compressed IT samples are unsupported (sample {smp_idx}).")
            elif smp_flags & 0x02 and cvt & 0x08:
                errors.append(f"PTM 8-to-16-bit IT samples are unsupported (sample {smp_idx}).")
        metadata['compressed_samples'] = compressed
        from .itsong import _pattern_spans
        from .song import _check_pattern_repeats
        pattern_ptrs = list(struct.unpack(f'<{pattern_count}I', src.at(table_offset + 4 * (instrument_count
                                                                                          + sample_count),
                                                                         4 * pattern_count)))
        try:
            _check_pattern_repeats(_pattern_spans(src.at, src.size, pattern_ptrs), src.size)
        except NotImplementedError as exc:
            errors.append(str(exc))

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='it',
        supported=supported,
        loader='ITSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _dbm_info_in(data: bytes) -> bool:
    """Whether the counts ``dbm_header_problem`` checks are in ``data``, the head of a DigiBooster Pro
    module: the rest of the module does not change what it finds there (#254)."""
    from .dbmsong import _read_chunks
    info = next((payload for tag, _, payload in _read_chunks(data)[0] if tag == b'INFO'), None)
    return info is not None and len(info) >= 10


def _dbm_sample_repeats(src: _module_io.Peek, places: dict[bytes, tuple[int, int]], n_instruments: int,
                        n_samples: int) -> str | None:
    """The error a DigiBooster Pro load raises for instruments naming one stored sample past the load's budget
    (see ``song._Padding``), from the INST records and the SMPL chunk's sample headers (as
    ``DBMSong._read_bank`` reads them); None if they do not."""
    from .dbmsong import _INST_SIZE
    from .song import _Padding, _frames_to_load
    if b'SMPL' not in places or b'INST' not in places:
        return None
    at, size = places[b'SMPL']
    padding = _Padding(size)
    decoded: list[int | None] = []       # the bytes each stored sample decodes to (None: no data)
    pos = 0
    for _ in range(n_samples):
        if pos + 8 > size:
            decoded.append(None)
            pos = size
            continue
        flags, length = struct.unpack('>2I', src.at(at + pos, 8))
        width = 0 if not flags & 7 else 4 if flags & 4 else 2 if flags & 2 else 1
        start, end = pos + 8, pos + 8 + length * width
        frames = _frames_to_load(length, size - start, width, padding) if width else 0
        decoded.append(frames * (1 if width == 1 else 2) if width else None)
        pos = size if width and end > size else end
    inst_at, inst_size = places[b'INST']
    records = src.at(inst_at, min(inst_size, n_instruments * _INST_SIZE))
    for idx in range(len(records) // _INST_SIZE):
        ref = struct.unpack_from('>H', records, idx * _INST_SIZE + 30)[0]
        held = decoded[ref - 1] if 1 <= ref <= len(decoded) else None
        if held is not None:
            try:
                padding.claim_stored(ref, held)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _probe_dbm(path: str | bytes, src: _module_io.Peek) -> ProbeResult:
    from .probe import ProbeResult
    from . import dbmsong
    from .dbmsong import DBMSong, dbm_header_problem
    problem = dbm_header_problem(src.head)
    if problem and not src.complete and not _dbm_info_in(src.head):
        problem = dbm_header_problem(src.whole())
    if problem:
        return ProbeResult(path, 'dbm', False, None, (), (f"Not a DigiBooster Pro module: {problem}.",), {})
    # The first NAME, INFO and SONG chunks (the chunks as dbmsong._read_chunks reads them; the others are skipped).
    chunks: dict[bytes, bytes] = {}
    places: dict[bytes, tuple[int, int]] = {}    # the first INST and SMPL chunks: where, and how long (as cut)
    pos, count = 8, 0
    while pos + 8 <= src.size:
        count += 1
        if count > dbmsong.MAX_CHUNKS:       # (as dbm_header_problem finds on the whole file)
            return ProbeResult(path, 'dbm', False, None, (), (f"Not a DigiBooster Pro module: more than "
                                                              f"{dbmsong.MAX_CHUNKS} chunks.",), {})
        header = src.at(pos, 8)
        tag, length = header[:4], struct.unpack_from('>I', header, 4)[0]
        if tag in (b'NAME', b'INFO', b'SONG') and tag not in chunks:
            chunks[tag] = src.at(pos + 8, length)
        if tag in (b'INST', b'SMPL') and tag not in places:
            places[tag] = (pos + 8, max(0, min(length, src.size - pos - 8)))
        pos += 8 + length
    n_instruments, n_samples, n_songs, n_patterns, n_channels = struct.unpack_from('>5H', chunks[b'INFO'])
    problem = _dbm_sample_repeats(src, places, n_instruments, n_samples)
    if problem:
        return ProbeResult(path, 'dbm', False, None, (), (problem,), {})
    song = chunks.get(b'SONG', b'')
    n_orders = 0
    if n_songs and len(song) >= 46:   # no songs: the file plays nothing, whatever the SONG chunk holds
        count = struct.unpack_from('>H', song, 44)[0]
        orders = struct.unpack_from(f'>{count}H', song, 46) if 46 + 2 * count <= len(song) else ()
        orders = orders[:orders.index(0xFFFF)] if 0xFFFF in orders else orders
        n_orders = sum(1 for order in orders if order != 0xFFFE)
    metadata = {
        'version': f"{src.head[4]:x}.{src.head[5]:02x}",
        'songname': chunks.get(b'NAME', b'').split(b'\x00', 1)[0].decode('latin-1'),
        'n_channels': max(1, n_channels),
        'n_patterns': n_patterns,
        'n_orders': n_orders,
        'n_instruments': n_instruments,
        'n_samples': n_samples,
        'n_subsongs': max(1, n_songs),
    }
    return ProbeResult(path, 'dbm', True, DBMSong.__name__, (), (), metadata)
