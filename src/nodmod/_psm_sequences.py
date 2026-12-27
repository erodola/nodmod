"""PSM native order programs. Each SONG has independent settings."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

from ._psm_probe import chunks, operations, pattern_number, word
from ._song_util import _check_field, _decode_padded, _encode_latin1


def chunk(tag: bytes, body: bytes) -> bytes:
    return tag + struct.pack('<I', len(body)) + body


@dataclass
class PSMSequence:
    """One native song. Orders refer to the module's common pattern pool.

    Select a sequence with select_sequence to edit its speed, tempo,
    channel settings and restart position through the song API.
    """

    name: str = ''
    pattern_seq: list[int] = field(default_factory=list)
    order_list_raw: list[int] = field(default_factory=list)
    initial_speed: int = 6
    initial_tempo: int = 125
    restart_position: int = 0
    panning: list[int] = field(default_factory=list)
    pan_modes: list[int] = field(default_factory=list)
    channel_volumes: list[int] = field(default_factory=list)
    _source: bytes = field(default=b'', repr=False, compare=False)
    _pool_channels: int = field(default=0, repr=False, compare=False)

    def _append_channel(self, *, legacy: bool = False) -> None:
        pan = 192 if len(self.panning) % 4 in (1, 2) else 64
        self.panning.append(round(pan / 17) * 17 if legacy else pan)
        self.pan_modes.append(0)
        self.channel_volumes.append(255)


def new_sequence(name: str, channels: int, *, legacy: bool = False) -> PSMSequence:
    seq = PSMSequence(name)
    for _ in range(channels):
        seq._append_channel(legacy=legacy)
    return seq


def _parts(source: bytes) -> list[tuple[bytes, bytes]]:
    return [(b.tag, b.body(source)) for b in chunks(lambda i, n: source[i:i + n], 11, len(source))]


def read_sequence(source: bytes, channels: int, wide: bool, indices: dict[int, int]) -> PSMSequence:
    seq = new_sequence(_decode_padded(source[:9]), channels)
    seq._source = source
    seq._pool_channels = channels
    jump = 0
    order_lines = []
    for tag, data in _parts(source):
        if tag == b'PPAN':
            for ch in range(min(channels, len(data) // 2)):
                seq.pan_modes[ch], seq.panning[ch] = data[ch * 2], data[ch * 2 + 1] ^ 128
        if tag != b'OPLH':
            continue
        for line, op in enumerate(operations(data, wide)):
            code = op[0]
            if code == 1:
                order_lines.append(line)
                seq.pattern_seq.append(indices[pattern_number(op[1:])])
            elif code in (3, 4):
                jump = word(op, 1)
            elif code == 7:
                seq.initial_speed = op[1] or 6
            elif code == 8:
                seq.initial_tempo = op[1] if op[1] >= 32 else 125
            elif code == 13 and op[1] < channels:
                seq.panning[op[1]], seq.pan_modes[op[1]] = op[2] ^ 128, op[3]
            elif code == 14 and op[1] < channels:
                seq.channel_volumes[op[1]] = op[2]
    seq.restart_position = next((i for i, line in enumerate(order_lines) if line >= jump), 0)
    seq.order_list_raw = seq.pattern_seq.copy()
    return seq


def _pan_op(seq: PSMSequence, ch: int) -> bytes:
    return bytes([13, ch, seq.panning[ch] ^ 128, seq.pan_modes[ch]])


def _volume_op(seq: PSMSequence, ch: int) -> bytes:
    return bytes([14, ch, seq.channel_volumes[ch]])


def _program(seq: PSMSequence, names: list[bytes], ops: list[bytes], separate_pan: bool, width: int) -> bytes:
    """Change orders by ordinal, then retarget jumps in command coordinates."""
    out: list[bytes] = []
    if not ops:
        out.append(b'\x0c\x00\xff\x00\x00\x01\x00')
    if not any(op[0] == 7 for op in ops):
        out.append(bytes([7, seq.initial_speed]))
    if not any(op[0] == 8 for op in ops):
        out.append(bytes([8, seq.initial_tempo]))
    pans = {op[1] for op in ops if op[0] == 13}
    volumes = {op[1] for op in ops if op[0] == 14}
    for ch in range(width):
        if not separate_pan and ch not in pans:
            out.append(_pan_op(seq, ch))
        if ch not in volumes and seq.channel_volumes[ch] != 255:
            out.append(_volume_op(seq, ch))
    order_count = 0
    last = max((i for i, op in enumerate(ops) if op[0] == 1), default=-1)
    for line, op in enumerate(ops):
        code = op[0]
        if code == 1:
            stop = len(seq.pattern_seq) if line == last else min(order_count + 1, len(seq.pattern_seq))
            while order_count < stop:
                out.append(b'\x01' + names[seq.pattern_seq[order_count]])
                order_count += 1
            continue
        if code in (7, 8):
            op = bytes([code, seq.initial_speed if code == 7 else seq.initial_tempo])
        if code in (13, 14):
            if op[1] >= width:
                continue
            op = _pan_op(seq, op[1]) if code == 13 else _volume_op(seq, op[1])
        out.append(op)
    if last < 0:
        out.extend(b'\x01' + names[i] for i in seq.pattern_seq)
    lines = [i for i, op in enumerate(out) if op[0] == 1]
    target = struct.pack('<H', lines[seq.restart_position])
    if any(op[0] in (3, 4) for op in out):
        out = [op[:1] + target + op[3:] if op[0] in (3, 4) else op for op in out]
    elif seq.restart_position or not ops:
        out.insert(lines[-1] + 1, b'\x04' + target)
    if not ops:
        out.append(b'\0')
    return struct.pack('<H', len(out)) + b''.join(out)


def _directory(body: bytes) -> bytes:
    return struct.pack('<I', len(body) + 4) + body


def write_sequence(seq: PSMSequence, names: list[bytes], old_names: list[bytes],
                   sample_ids: dict[int, bytes], channels: int, wide: bool) -> bytes:
    """Keep unknown subchunks and retain the original script unless its inputs change."""
    _check_field('PSM initial speed', seq.initial_speed, 1, 255)
    _check_field('PSM initial tempo', seq.initial_tempo, 32, 255)
    _check_field('PSM restart order', seq.restart_position, 0, len(seq.pattern_seq) - 1)
    indices = {pattern_number(name): i for i, name in enumerate(old_names)}
    old = read_sequence(seq._source, channels, wide, indices) if seq._source else None
    parts = _parts(seq._source) if old else [(b'OPLH', b'')]
    draws_pan = any(tag == b'PPAN' for tag, _ in parts)
    name = _encode_latin1(seq.name, 'PSM sequence name')
    if len(name) > 9:
        raise ValueError('PSM sequence names hold at most 9 bytes.')
    title = seq._source[:9] if old and old.name == seq.name else name.ljust(9)
    # Native songs can be narrower than the shared pattern pool. Preserve
    # their width unless the pool was resized or an extra channel configured.
    width = channels
    if old and channels == seq._pool_channels:
        native = seq._source[10]
        if (old.panning[native:] == seq.panning[native:] and old.pan_modes[native:] == seq.pan_modes[native:]
                and old.channel_volumes[native:] == seq.channel_volumes[native:]):
            width = native
    output = [title, bytes([1, width])]
    for tag, body in parts:
        if tag == b'OPLH':
            if (not old or old.pattern_seq != seq.pattern_seq or old_names != names
                    or old.initial_speed != seq.initial_speed or old.initial_tempo != seq.initial_tempo
                    or old.restart_position != seq.restart_position or old.panning != seq.panning
                    or old.pan_modes != seq.pan_modes or old.channel_volumes != seq.channel_volumes
                    or width != seq._source[10]):
                body = _program(seq, names, list(operations(body, wide)), draws_pan, width)
        elif tag == b'PPAN' and old and (old.panning != seq.panning or old.pan_modes != seq.pan_modes):
            body = b''.join(bytes([seq.pan_modes[ch], seq.panning[ch] ^ 128]) for ch in range(width)) + body[2 * width:]
        elif tag == b'PATT' and old_names != names:
            body = _directory(b''.join(names))
        elif tag == b'DSAM' and sample_ids:
            span = 18 if wide else 14
            existing = {word(body, pos + span - 2) + 1 for pos in range(4, len(body) - span + 1, span)}
            added = [name for slot, name in sample_ids.items() if slot not in existing]
            if added:
                body = _directory(body[4:] + b''.join(added))
        output.append(chunk(tag, body))
    return b''.join(output)
