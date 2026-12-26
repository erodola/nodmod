"""Probes that read the module header and order list."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from . import soundtracker as _stk

if TYPE_CHECKING:
    from .probe import ProbeResult


def _probe_mod(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult, _MOD_MAGIC_CHANNELS, mod_tag_channels
    warnings: list[str] = []
    errors: list[str] = []
    metadata: dict[str, object] = {}

    tag = data[1080:1084].decode('latin-1') if len(data) >= 1084 else ''
    if mod_tag_channels(tag) is None and _stk.looks_like_soundtracker(data):
        song_length = data[470]
        metadata.update(magic=None, n_samples=15, n_channels=4, song_length=song_length,
                        tempo_byte=data[471], max_pattern_index=max(data[472:472 + song_length], default=0))
        warnings.append("No format tag: recognized as a 15-sample Soundtracker module by checking its header.")
        return ProbeResult(path, 'mod', True, 'MODSong', tuple(warnings), tuple(errors), metadata)

    if len(data) < 1084:
        errors.append(f"MOD header is truncated ({len(data)} bytes, expected at least 1084).")
        return ProbeResult(path, 'mod', False, None, tuple(warnings), tuple(errors), metadata)

    magic = data[1080:1084].decode('latin-1', errors='replace')
    song_length = data[950]
    restart_raw = data[951]
    table = data[952:1080]
    max_pattern_index = max(table[:song_length]) if song_length > 0 else 0

    metadata['magic'] = magic
    metadata['song_length'] = song_length
    metadata['restart_raw'] = restart_raw
    metadata['max_pattern_index'] = max_pattern_index
    metadata['n_channels'] = mod_tag_channels(magic)
    metadata['n_samples'] = 31

    if song_length > 128:
        warnings.append(f"MOD song length {song_length} is past the 128 orders the file stores; read as 128.")
    if mod_tag_channels(magic) is None:
        errors.append(
            f"Unsupported MOD magic {magic!r}. Supported: {', '.join(sorted(_MOD_MAGIC_CHANNELS))}, "
            "xCHN, xxCH, xxCN and TDZx."
        )
    if song_length == 0:
        warnings.append("MOD song length is 0.")

    supported = len(errors) == 0
    return ProbeResult(
        path=path,
        detected_format='mod',
        supported=supported,
        loader='MODSong' if supported else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
        metadata=metadata,
    )


def _probe_stm(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult, _header_problem
    problem = _header_problem('stm', data)
    if problem:
        return ProbeResult(path, 'stm', False, None, (), (f"Not a Scream Tracker 2 module: {problem}.",), {})
    metadata = {
        'tracker_name': data[20:28].decode('latin-1'),
        'version': f"{data[30]}.{data[31]:02d}",
        'n_patterns': data[33],
        'tempo_byte': data[32],
        'n_channels': 4,
    }
    return ProbeResult(path, 'stm', True, 'STMSong', (), (), metadata)


def _probe_stx(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult, _header_problem
    problem = _header_problem('stx', data)
    if problem:
        return ProbeResult(path, 'stx', False, None, (), (f"Not an STX module: {problem}.",), {})
    n_patterns, n_samples, n_orders = struct.unpack_from('<3H', data, 48)
    metadata = {
        'tracker_name': data[20:28].decode('latin-1'),
        'n_patterns': n_patterns,
        'n_samples': n_samples,
        'n_orders': n_orders,
        'tempo_byte': data[43],
        'n_channels': 4,
    }
    return ProbeResult(path, 'stx', True, 'STXSong', (), (), metadata)


def _probe_669(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult, _header_problem
    problem = _header_problem('669', data)
    if problem:
        return ProbeResult(path, '669', False, None, (), (f"Not a 669 module: {problem}.",), {})
    metadata: dict[str, object] = {
        'tracker': 'UNIS 669' if data[:2] == b'JN' else 'Composer 669',
        'n_samples': data[110],
        'n_patterns': data[111],
        'n_channels': 8,
    }
    return ProbeResult(path, '669', True, 'Composer669Song', (), (), metadata)


def _probe_digi(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .digisong import digi_header_problem
    problem = digi_header_problem(data)
    if problem:
        return ProbeResult(path, 'digi', False, None, (), (f"Not a DigiBooster module: {problem}.",), {})
    metadata = {
        'version': data[20:24].decode('latin-1'),
        'n_channels': data[25],
        'n_patterns': data[46] + 1,
        'n_orders': data[47] + 1,
        'packed': bool(data[26]),
    }
    return ProbeResult(path, 'digi', True, 'DIGISong', (), (), metadata)


def _probe_okt(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .oktsong import okt_channel_split, okt_header_problem
    problem = okt_header_problem(data)
    if problem:
        return ProbeResult(path, 'okt', False, None, (), (f"Not an Oktalyzer module: {problem}.",), {})
    split = okt_channel_split(data)
    assert split is not None              # okt_header_problem checked it
    metadata: dict[str, object] = {'n_channels': 4 + sum(1 for c in split if c), 'channel_split': list(split)}
    return ProbeResult(path, 'okt', True, 'OKTSong', (), (), metadata)


def _probe_sfx(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .sfxsong import _HEADER_AT, _HEADER_SIZE, _SAMPLE_HEADER_SIZE, _variant, sfx_header_problem
    problem = sfx_header_problem(data)
    if problem:
        return ProbeResult(path, 'sfx', False, None, (), (f"Not a SoundFX module: {problem}.",), {})
    n_samples = _variant(data)
    assert n_samples is not None          # sfx_header_problem checked it
    orders_at = _HEADER_AT[n_samples] + _HEADER_SIZE + _SAMPLE_HEADER_SIZE * n_samples
    n_orders = data[orders_at]
    metadata: dict[str, object] = {
        'n_samples': n_samples,
        'n_channels': 4,
        'n_orders': n_orders,
        'n_patterns': max(data[orders_at + 2:orders_at + 2 + n_orders], default=-1) + 1,
    }
    return ProbeResult(path, 'sfx', True, 'SFXSong', (), (), metadata)


def _probe_ptm(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .ptmsong import ptm_header_problem
    problem = ptm_header_problem(data)
    if problem:
        return ProbeResult(path, 'ptm', False, None, (), (f"Not a PTM module: {problem}.",), {})
    n_orders, n_samples, n_patterns, n_channels = struct.unpack_from('<4H', data, 32)
    metadata = {
        'songname': data[:28].split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' '),
        'n_samples': n_samples,
        'n_channels': n_channels,
        'n_orders': n_orders,
        'n_patterns': n_patterns,
    }
    return ProbeResult(path, 'ptm', True, 'PTMSong', (), (), metadata)


def _probe_far(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .farsong import _HEADER_SIZE, far_header_problem
    problem = far_header_problem(data)
    if problem:
        return ProbeResult(path, 'far', False, None, (), (f"Not a FAR module: {problem}.",), {})
    at = _HEADER_SIZE + struct.unpack_from('<H', data, 96)[0]
    sizes = struct.unpack_from('<256H', data, at + 259)
    metadata = {
        'songname': data[4:44].split(b'\x00', 1)[0].decode('latin-1', errors='replace').rstrip(' '),
        'n_channels': 16,
        'n_orders': data[at + 257],
        'n_patterns': sum(1 for size in sizes if size),
    }
    return ProbeResult(path, 'far', True, 'FARSong', (), (), metadata)


def _probe_stp(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .stpsong import STPSong, stp_header_problem
    problem = stp_header_problem(data)
    if problem:
        return ProbeResult(path, 'stp', False, None, (), (f"Not a Soundtracker Pro II module: {problem}.",), {})
    metadata = {
        'version': struct.unpack_from('>H', data, 4)[0],
        'n_orders': data[6],
        'n_samples': struct.unpack_from('>H', data, 200)[0],
    }
    return ProbeResult(path, 'stp', True, STPSong.__name__, (), (), metadata)


def _probe_ult(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .ultsong import ULTSong, _decode_title, _sample_header_size, ult_header_problem
    problem = ult_header_problem(data)
    if problem:
        return ProbeResult(path, 'ult', False, None, (), (f"Not an UltraTracker module: {problem}.",), {})
    version = data[14] - 0x30
    at = 48 + data[47] * 32
    n_samples = data[at]
    at += 1 + n_samples * _sample_header_size(version)
    orders = data[at:at + 256]
    metadata = {
        'version': version,
        'songname': _decode_title(data[15:47]),
        'n_channels': data[at + 256] + 1,
        'n_patterns': data[at + 257] + 1,
        'n_orders': sum(1 for order in orders.split(b'\xff', 1)[0] if order != 0xFE),
        'n_samples': n_samples,
    }
    return ProbeResult(path, 'ult', True, ULTSong.__name__, (), (), metadata)


def _probe_imf(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .imfsong import IMFSong, _channel_count, imf_header_problem
    problem = imf_header_problem(data)
    if problem:
        return ProbeResult(path, 'imf', False, None, (), (f"Not an Imago Orpheus module: {problem}.",), {})
    n_orders, n_patterns, n_instruments = struct.unpack_from('<3H', data, 32)
    metadata = {
        'songname': data[:31].split(b'\x00', 1)[0].decode('latin-1'),
        'n_channels': _channel_count([data[64 + 16 * ch + 15] for ch in range(32)]),
        'n_patterns': n_patterns,
        'n_orders': sum(1 for order in data[576:576 + n_orders] if order != 0xFF),
        'n_instruments': n_instruments,
        'default_speed': data[48],
        'default_tempo': data[49],
    }
    return ProbeResult(path, 'imf', True, IMFSong.__name__, (), (), metadata)


def _probe_mtm(path: str | bytes, data: bytes) -> ProbeResult:
    from .probe import ProbeResult
    from .mtmsong import mtm_header_problem
    problem = mtm_header_problem(data)
    if problem:
        return ProbeResult(path, 'mtm', False, None, (), (f"Not a supported MTM module: {problem}.",), {})
    metadata = {
        'version': f"{data[3] >> 4}.{data[3] & 0x0F}",
        'n_channels': data[33],
        'n_patterns': data[27] + 1,
        'n_orders': data[28] + 1,
    }
    return ProbeResult(path, 'mtm', True, 'MTMSong', (), (), metadata)
