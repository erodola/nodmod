"""PSM16 offset tables and paragraph-aligned data blocks."""
from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from ._psm_patterns import write_pattern
from ._psm_probe import Layout, dword, title_text, word
from ._psm_samples import slots, write_sample
from ._psm_sequences import PSMSequence, new_sequence
from ._song_util import _check_field, _encode_latin1

if TYPE_CHECKING:
    from .psmsong import PSMSong


def read_legacy(data: bytes, layout: Layout) -> PSMSequence:
    seq = new_sequence('', layout.channels, legacy=True)
    seq.initial_speed = data[67] or 6
    seq.initial_tempo = data[68] if data[68] >= 32 else 125
    offset = dword(data, 82)
    seq.pattern_seq = list(data[offset:offset + layout.orders])
    seq.order_list_raw = seq.pattern_seq.copy()
    pan = dword(data, 86)
    if pan:
        seq.panning = [(v & 15) * 17 for v in data[pan:pan + layout.channels]]
    return seq


def _pad(block: bytes) -> bytes:
    """Pad a new block to a paragraph boundary."""
    return block + bytes(-len(block) % 16)


def _header(source: bytes, song: PSMSong, seq: PSMSequence, count: int) -> bytearray:
    h = bytearray(source[:146] or bytes(146))
    if not source:
        h[:4], h[63], h[65], h[69] = b'PSM\xfe', 26, 16, 64
    if title_text(bytes(h[4:63])) != song.songname:
        name = _encode_latin1(song.songname, 'PSM title')
        if len(name) > 59:
            raise ValueError('PSM16 title exceeds 59 bytes.')
        h[4:63] = name.ljust(59, b'\0')
    h[67] = _check_field('PSM speed', seq.initial_speed, 1, 255)
    h[68] = _check_field('PSM tempo', seq.initial_tempo, 32, 255)
    if len(seq.pattern_seq) != word(source, 72):
        struct.pack_into('<HH', h, 70, len(seq.pattern_seq), len(seq.pattern_seq))
    struct.pack_into('<HH', h, 74, len(song.patterns), count)
    if song.n_channels != max(word(source, 78), word(source, 80)):
        struct.pack_into('<HH', h, 78, song.n_channels, song.n_channels)
    return h


def write_legacy(song: PSMSong) -> bytes:
    """Relocate the four tables, comments and PCM after size-changing edits."""
    source = song._legacy_source
    seq = song.sequences[0]
    if len(song.sequences) != 1 or seq.restart_position:
        raise ValueError('PSM16 stores a single sequence restarting at order zero.')
    used = slots(song.samples, song._sample_slots)
    h = _header(source, song, seq, len(used))
    order_data = bytes(seq.pattern_seq)
    pan_data = bytes(min(15, (p + 8) // 17) for p in seq.panning)
    patterns = b''.join(write_pattern(p, 'old', b'') for p in song.patterns)
    struct.pack_into('<I', h, 102, len(patterns))
    out = bytearray(h)
    offsets: dict[int, int] = {}
    if source:
        order, pan, pat, smp, comment, size = struct.unpack_from('<6I', source, 82)
        # Each span is replaced in place in file order. Keep the gaps, block
        # labels and any trailing extension data, even when offsets move.
        spans = [(order, word(source, 72), 82, order_data), (pat, size, 90, patterns)]
        if pan:
            spans.append((pan, song._original_channels, 86, pan_data))
        if smp:
            spans.append((smp, 64 * word(source, 76), 94, bytes(64 * len(used))))
        for i, index in enumerate(song._sample_slots):
            pos = smp + i * 64
            start, length = dword(source, pos + 37), dword(source, pos + 48)
            if length:
                spans.append((start, length, -index, write_sample(song.samples[index - 1], index, 'old')[1]))
        cursor = 146
        for start, length, field, contents in sorted(spans):
            if cursor <= comment < start:
                struct.pack_into('<I', out, 98, len(out) + comment - cursor)
            out += source[cursor:start]
            if field < 0:
                offsets[-field] = len(out)
            else:
                struct.pack_into('<I', out, field, len(out))
            out += contents
            cursor = start + length
            if len(contents) != length and field != 94:
                out += bytes((length - len(contents)) % 16)
        if cursor <= comment < len(source):
            struct.pack_into('<I', out, 98, len(out) + comment - cursor)
        out += source[cursor:]
    else:
        out += bytes(14)
        for tag, field, content in ((b'PORD', 82, order_data), (b'PPAN', 86, pan_data), (b'PPAT', 90, patterns)):
            out += tag
            struct.pack_into('<I', out, field, len(out))
            out += _pad(content)
        out += b'PSAM'
    if source and not dword(source, 86):
        out += b'PPAN'
        struct.pack_into('<I', out, 86, len(out))
        out += _pad(pan_data)
    headers = bytearray()
    for slot in used:
        offset = offsets.get(slot, len(out))
        header, body = write_sample(song.samples[slot - 1], slot, 'old', offset)
        if slot not in offsets:
            out += _pad(body)
        headers += header
    if source and dword(source, 94):
        at = dword(bytes(out[:146]), 94)
        out[at:at + len(headers)] = headers
    else:
        out += b'PSAH'
        struct.pack_into('<I', out, 94, len(out))
        out += headers
    return bytes(out)
