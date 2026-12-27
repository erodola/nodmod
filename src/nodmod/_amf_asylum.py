"""Asylum V1.0 uses fixed pages of eight channels with four bytes per cell."""

from __future__ import annotations

import struct
from typing import cast

from ._amf_probe import ASYLUM_PATTERN_SIZE, ASYLUM_PATTERNS
from ._amf_tracks import pitch
from .effects import _EFFECT_COMMANDS
from .song import Song
from .types import Pattern, S3MNote

COMMANDS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def read_patterns(data: bytes, count: int) -> list[Pattern]:
    patterns: list[Pattern] = []
    pos = ASYLUM_PATTERNS
    for _ in range(count):
        raw = data[pos:pos + ASYLUM_PATTERN_SIZE]
        cells: dict[int, dict[int, S3MNote]] = {}
        for idx, (note, sample, command, argument) in enumerate(struct.iter_unpack('BBBB', raw)):
            if not (note or sample or command or argument):
                continue
            row, ch = divmod(idx, 8)
            if (note >= 120 or sample > 64 or command >= len(COMMANDS)
                    or COMMANDS[command] not in _EFFECT_COMMANDS['asylum']):
                raise ValueError(f"Invalid Asylum cell at pattern {len(patterns)}, row {row}, channel {ch}.")
            period = pitch(note) if note else ''
            effect = f'{COMMANDS[command]}{argument:02X}' if command or argument else ''
            cells.setdefault(ch, {})[row] = S3MNote(sample, period, effect)
        patterns.append(Pattern._from_cells(64, 8, S3MNote, cells))
        pos += ASYLUM_PATTERN_SIZE
    return patterns


def write_patterns(patterns: list[Pattern]) -> bytes:
    data = bytearray(len(patterns) * ASYLUM_PATTERN_SIZE)
    for index, pattern in enumerate(patterns):
        if pattern.n_rows != 64 or pattern.n_channels != 8:
            raise ValueError("Asylum patterns have 64 rows and 8 channels.")
        for ch, row, note in pattern._cells_by_channel():
            if cast(S3MNote, note).volume != -1:
                raise ValueError("Asylum has no volume column. Use a Cxx effect.")
            command = COMMANDS.index(note.effect[0]) if note.effect else 0
            arg = int(note.effect[1:], 16) if note.effect else 0
            key = Song._note_number(note.period) if note.period else 0
            if note.period and not key:
                raise ValueError("Asylum reserves pitch zero for empty notes.")
            offset = index * ASYLUM_PATTERN_SIZE + 4 * (row * 8 + ch)
            data[offset:offset + 4] = bytes((key, note.instrument_idx, command, arg))
    return bytes(data)
