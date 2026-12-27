"""Read and assemble GTK tables and GT2 chunks without normalizing opaque data."""
from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from ._graoumf_instruments import GT2Instrument, read_envelope, read_instrument, write_envelope, write_instrument
from ._graoumf_patterns import read_pattern, write_pattern
from ._graoumf_probe import MAX_CHUNKS, SIDECARS, Layout, dword, word
from ._graoumf_samples import occupied, read_sample, write_sample
from ._song_util import _check_field, _decode_padded, _stored_text
from .types import Pattern

if TYPE_CHECKING:
    from .graoumfsong import GTKSong, GT2Song, _GraoumfSong

_ENVELOPES = (b'VENV', b'TENV', b'PENV')


def _title(song: _GraoumfSong, h: bytearray, start: int) -> None:
    if len(song.songname) > 32 or len(song.artist) > 160:
        raise ValueError('Graoumf title and author fields hold 32 and 160 bytes respectively.')
    h[start:start + 32] = _stored_text(bytes(h[start:start + 32]), song.songname, 32)
    h[start + 32:start + 192] = _stored_text(bytes(h[start + 32:start + 192]), song.artist, 160)


def load_gtk(song: GTKSong, data: bytes, info: Layout) -> None:
    song._header = data[:206]
    song.artist = _decode_padded(data[36:196])
    song._orders = data[info.table:info.table + 512]
    song._sample_count = len(info.samples)
    stride = 48 if info.version < 3 else 64
    for i, block in info.samples.items():
        end = 206 + stride * i
        song.samples[i - 1] = read_sample(data[end - stride:end], data[block.start:block.end], f'GTK{info.version}')
    song.patterns = [read_pattern(data[c.start:c.end], info.rows, info.channels, True, info.version)
                     for c in info.patterns.values()]


def save_gtk(song: GTKSong) -> bytes:
    highest = max((i for i, smp in enumerate(song.samples, 1) if occupied(smp)), default=0)
    count = max(song._sample_count, highest)
    header = bytearray(song._header)
    _title(song, header, 4)
    rows = song.patterns[0].n_rows
    struct.pack_into('>5H', header, 196, count, rows, song.n_channels, len(song.pattern_seq), song.restart_position)
    pcm = []
    for i in range(count):
        desc, raw = write_sample(song.samples[i], i + 1, f'GTK{song.version}')
        header.extend(desc)
        pcm.append(raw)
    orders = struct.pack(f'>{len(song.pattern_seq)}H', *song.pattern_seq)
    header.extend(orders + song._orders[len(orders):])
    # The highest order reference determines the start of the PCM.
    if max(song.pattern_seq) + 1 != len(song.patterns):
        raise ValueError('GTK cannot save trailing unreferenced patterns. Add an order or remove unused patterns.')
    for pattern in song.patterns:
        if pattern.n_rows != rows:
            raise ValueError('Every GTK pattern must have the same row count.')
        header.extend(write_pattern(song, pattern))
    return b''.join([bytes(header), *pcm, song._tail])


def load_gt2(song: GT2Song, data: bytes, info: Layout) -> None:
    song._header = data[:info.chunks[0].end]
    song.artist = _decode_padded(data[40:200])
    if info.version < 6:
        song.initial_speed, song.initial_tempo = struct.unpack_from('>2H', data, 228)
        pans = min(info.channels, word(data, 234), (len(song._header) - 236) // 2)
        song.channel_panning[:pans] = struct.unpack_from(f'>{pans}H', data, 236)
    song.instruments = [GT2Instrument() for _ in range(max(info.instruments, default=0))]
    song.patterns = []
    for i in range(len(info.patterns)):
        c = info.patterns[i]
        h = data[c.start:c.start + 32]
        rows = word(h, 28)
        end = c.start + 32 + 5 * rows * info.channels
        pat = read_pattern(data[c.start + 32:end], rows, info.channels, False, info.version)
        vars(pat)['_gt2'] = h[:8] + bytes(2) + h[10:], data[end:c.end]
        song.patterns.append(pat)
    for block in info.chunks[1:]:
        tag, slot = block.tag, block.slot
        h = data[block.start:block.end]
        if tag in (b'SAMP', b'SAM2'):
            if tag == b'SAMP':
                offset, size = 64, dword(h, 46)
            else:
                offset, size = dword(h, 82), dword(h, 66) * word(h, 44) * (word(h, 40) // 8)
            song.samples[slot - 1] = read_sample(h[:offset], h[offset:offset + size], tag.decode('ascii'),
                                                 h[offset + size:])
            h = b''
        elif tag == b'INST':
            song.instruments[slot - 1] = read_instrument(h)
            h = b''
        elif tag in _ENVELOPES:
            song._envelope_bank(tag)[slot] = read_envelope(h)
            h = b''
        elif tag == b'PATD':
            h = b''
        elif tag in SIDECARS and slot < len(song.patterns):
            vars(song.patterns[slot]).setdefault('_gt2_extra', {})[tag] = h[:8] + bytes(2) + h[10:]
            h = b''
        elif tag == b'TCN2' and info.version >= 6:
            song.initial_tempo, song.initial_speed = word(h, 10), word(h, 14)
        elif tag == b'TVOL' and len(h) >= 10:
            n = min(info.channels, word(h, 8), (len(h) - 10) // 2)
            song.channel_volumes[:n] = struct.unpack_from(f'>{n}H', h, 10)
        song._chunks.append((tag, slot, h))


def _chunk(tag: bytes, body: bytes) -> bytes:
    return struct.pack('>4sI', tag, len(body) + 8) + body


def _pack(values: list[int]) -> bytes:
    return struct.pack(f'>{len(values)}H', *(_check_field('GT2 word', n, 0, 65535) for n in values))


def _channel_table(raw: bytes, values: list[int], default: int, original_channels: int) -> bytes:
    """Keep short or padded channel tables intact until an edit changes their values."""
    count = word(raw, 0)
    if len(values) == original_channels:
        stored = min(count, original_channels)
        if raw[2:2 + 2 * stored] == _pack(values[:stored]) and all(v == default for v in values[stored:]):
            return raw
    return _pack([len(values), *values]) + raw[2 + 2 * count:]


def _settings(song: GT2Song) -> bytes:
    header = bytearray(song._header)
    _title(song, header, 8)
    if len(song.channel_panning) != song.n_channels or len(song.channel_volumes) != song.n_channels:
        raise ValueError('GT2 requires one panning and volume entry per channel.')
    if song.version < 6:
        struct.pack_into('>2H', header, 228, song.initial_speed, song.initial_tempo)
        header[234:] = _channel_table(song._header[234:], song.channel_panning, 2048, song._original_channels)
        struct.pack_into('>I', header, 4, len(header))
    elif any(value != 2048 for value in song.channel_panning):
        raise ValueError('GT2 v6 and later have no editable header panning table. Use a panning effect.')
    return bytes(header)


def _pattern(song: GT2Song, pat: Pattern, slot: int) -> bytes:
    head, tail = vars(pat).get('_gt2', (bytes(32), b''))
    header = bytearray(head)
    if '_gt2' not in vars(pat):
        struct.pack_into('>H', header, 26, int(song.version >= 6))
    struct.pack_into('>H', header, 8, slot)
    struct.pack_into('>2H', header, 28, pat.n_rows, pat.n_channels)
    return _chunk(b'PATD', header[8:] + write_pattern(song, pat) + tail)


def _content(song: GT2Song) -> dict[tuple[bytes, int], bytes]:
    blocks: dict[tuple[bytes, int], bytes] = {}
    for i, pat in enumerate(song.patterns):
        blocks[b'PATD', i] = _pattern(song, pat, i)
        for tag, h in vars(pat).get('_gt2_extra', {}).items():
            blocks[tag, i] = h[:8] + _pack([i]) + h[10:]
    for i, inst in enumerate(song.instruments, 1):
        if '_original' in vars(inst) or inst != GT2Instrument() or i == len(song.instruments):
            blocks[b'INST', i] = write_instrument(inst, i)
    for tag in _ENVELOPES:
        for i, env in song._envelope_bank(tag).items():
            blocks[tag, i] = write_envelope(env, tag, i)
    for i, sample in enumerate(song.samples, 1):
        source = vars(sample).get('_graoumf')
        if not source and not occupied(sample):
            continue
        layout = 'SAM2' if song.version >= 6 else 'SAMP'
        if source and source[0] in ('SAM2', 'SAMP'):
            layout = source[0]
        blocks[layout.encode('ascii'), i] = b''.join(write_sample(sample, i, layout))
    return blocks


def save_gt2(song: GT2Song) -> bytes:
    """Replace numbered chunks in situ and append new slots before the end marker."""
    blocks = _content(song)
    output = [_settings(song)]
    new_orders = _pack([len(song.pattern_seq), song.restart_position, *song.pattern_seq])
    instruments = sum(tag == b'INST' for tag, _ in blocks)
    marker = b''
    settings = False
    volumes = False
    for tag, slot, h in song._chunks:
        if tag == b'ENDC':
            marker = h
        elif tag == b'SONG':
            output.append(_chunk(tag, new_orders + h[12 + 2 * word(h, 8):]))
        elif tag == b'PATS':
            output.append(_chunk(tag, _pack([song.n_channels, len(song.patterns)]) + h[12:]))
        elif tag in (b'PINS', b'PFXS', b'PMIS') and len(h) >= 12:
            output.append(h[:10] + _pack([len(song.patterns)]) + h[12:])
        elif tag == b'ORCH' and len(h) >= 10:
            output.append(h[:8] + _pack([instruments]) + h[10:])
        elif tag == b'TVOL':
            volumes = True
            output.append(_chunk(tag, _channel_table(h[8:], song.channel_volumes, 4096, song._original_channels)))
        elif tag == b'TCN2' and song.version >= 6:
            settings = True
            output.append(h[:10] + _pack([song.initial_tempo]) + h[12:14] + _pack([song.initial_speed]) + h[16:])
        elif h:
            output.append(h)
        else:
            block = blocks.pop((tag, slot), None)
            if block is not None:
                output.append(block)
    if song.version >= 6 and not settings and (song.initial_tempo, song.initial_speed) != (125, 6):
        output.append(_chunk(b'TCN2', _pack([0, song.initial_tempo, 0, song.initial_speed, 4, 4])))
    if not volumes and any(value != 4096 for value in song.channel_volumes):
        output.append(_chunk(b'TVOL', _pack([song.n_channels, *song.channel_volumes])))
    output.extend(blocks.values())
    if len(output) + bool(marker) > MAX_CHUNKS:
        raise ValueError('Too many GT2 chunks after editing.')
    if len(marker) >= 12 and dword(marker, 8):
        marker = marker[:8] + struct.pack('>I', sum(map(len, output)) + len(marker)) + marker[12:]
    return b''.join([*output, marker, song._tail])
