"""Write the PSM FILE container, retaining native pattern IDs and unknown chunks."""
from __future__ import annotations

import struct
from collections import deque
from typing import TYPE_CHECKING

from ._psm_patterns import write_pattern
from ._psm_probe import pattern_number, title_text
from ._psm_samples import slots, write_sample
from ._psm_sequences import chunk, write_sequence
from ._song_util import _encode_latin1

if TYPE_CHECKING:
    from .psmsong import PSMSong


def _identifiers(song: PSMSong, wide: bool) -> list[bytes]:
    names = song._pattern_ids[:len(song.patterns)]
    taken = {pattern_number(name) for name in names}
    number = 0
    while len(names) < len(song.patterns):
        while number in taken:
            number += 1
        prefix = b'PATT' if wide else b'P'
        names.append((prefix + str(number).encode('ascii')).ljust(8 if wide else 4))
        number += 1
    return names


def write_chunks(song: PSMSong) -> bytes:
    wide = song.dialect == 'sinaria'
    names = _identifiers(song, wide)
    patterns = deque(write_pattern(p, song.dialect, name) for p, name in zip(song.patterns, names))
    samples: deque[bytes] = deque()
    added: dict[int, bytes] = {}
    for slot in slots(song.samples, song._sample_slots):
        header, body = write_sample(song.samples[slot - 1], slot, song.dialect)
        samples.append(header + body)
        if body and slot not in song._populated:
            added[slot] = header[1:17 if wide else 13] + struct.pack('<H', slot - 1)
    songs = deque(write_sequence(seq, names, song._pattern_ids, added, song.n_channels, wide)
                  for seq in song.sequences)
    queues = {b'PBOD': patterns, b'SONG': songs, b'DSMP': samples}
    output: list[bytes] = []
    title = _encode_latin1(song.songname, 'PSM title')
    if len(title) > 256:
        raise ValueError('PSM title exceeds 256 bytes.')
    if title and not any(tag == b'TITL' for tag, _ in song._chunks):
        output.append(chunk(b'TITL', title))
    for tag, data in song._chunks:
        if tag in queues:
            if not queues[tag]:
                continue
            data = queues[tag].popleft()
        elif tag == b'TITL' and title_text(data[:256]) != song.songname:
            data = title
        output.append(chunk(tag, data))
    for tag, queue in queues.items():
        output.extend(chunk(tag, b) for b in queue)
    return b'PSM ' + struct.pack('<I', sum(map(len, output))) + b'FILE' + b''.join(output)
