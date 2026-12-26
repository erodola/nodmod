"""OctaMED header, block and sequence probes."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from . import _module_io

if TYPE_CHECKING:
    from .probe import ProbeResult


def _med_header_problem(data: bytes, size: int) -> str | None:
    """What is wrong with an OctaMED header (MMD0-MMD3, or MMDC), its pointers checked against the file's size."""
    from .medsong import med_header_problem
    if data[:4] == b'MMDC':
        data = b'MMD0' + data[4:]           # packed by MMDC: the same header
    return med_header_problem(data, size)


def _probe_med(path: str | bytes, src: _module_io.Peek) -> ProbeResult:
    """Probe an OctaMED module: its header, song structure, block headers and song name."""
    from .probe import ProbeResult
    from .medsong import (MEDSong, tempo_to_bpm, _block_memory, _LOAD_CUT_ENTRIES, _LOAD_FACTOR,
                          _LOAD_STORED_SLACK, _PSEQ_HEAD, _entries_empty, _entries_held, _load_too_large,
                          _instruments_problem, _grids_too_large, _grids_too_large_text,
                          _patterns_loaded)
    from . import _mmdc
    from ._song_util import _Padding
    head = src.head
    problem = _med_header_problem(head, src.size)
    if problem:
        return ProbeResult(path, 'med', False, None, (), (f"Not an OctaMED module: {problem}.",), {})
    variant = head[:4].decode('latin-1')
    metadata: dict[str, object] = {'version': variant}
    song_at, blocks_at, exp_at = (struct.unpack_from('>I', head, at)[0] for at in (8, 16, 32))
    song = src.at(song_at, 788)
    n_blocks, n_orders = struct.unpack_from('>HH', song, 504)
    n_slots = song[787]
    n_sections = n_orders
    orders = list(song[508:508 + n_orders])     # MMD0/MMD1 (MMD2/MMD3: the play sequences', below)
    modern = variant in ('MMD2', 'MMD3')
    if n_slots > 63 or n_blocks > 0x7FFF or (not modern and n_orders > 256):
        return ProbeResult(path, 'med', False, None, (), (
            f"Damaged OctaMED module: {n_slots} instruments, {n_blocks} blocks, {n_orders} orders.",), metadata)
    if modern:
        # MMD2/MMD3: the song length counts sections; the orders are the first play sequence's (as loaded).
        table, n_seqs = struct.unpack_from('>I', song, 508)[0], struct.unpack_from('>H', song, 522)[0]
        first = struct.unpack('>I', src.at(table, 4).ljust(4, b'\x00'))[0] if table >= 52 and n_seqs else 0
        n_orders = 0
        if first >= 52:
            raw = src.at(first, 42)
            if len(raw) == 42:
                length = struct.unpack_from('>H', raw, 40)[0]
                entries = src.at(first + 42, 2 * length)
                # (entries from 0x8000 are skipped; load drops those naming blocks past the file's and 255)
                n_orders = sum(1 for (order,) in struct.iter_unpack('>H', entries[:len(entries) // 2 * 2])
                               if order < max(n_blocks, 256))
        metadata['n_subsongs'] = max(1, n_seqs)
    if modern and not (table and n_seqs):
        orders = []
    ptrs = src.at(blocks_at, 4 * n_blocks) if blocks_at and n_blocks else b''
    old_style = variant in ('MMD0', 'MMDC')      # MMDC: an MMD0 module with packed blocks (headers as stored)
    head_size = 2 if old_style else 8
    tracks = []
    too_large = ProbeResult(path, 'med', False, None, (), (_load_too_large(src.size),), metadata)
    # The blocks and play sequences that load nothing from the file (see MEDSong._claim_entries and _claim_empty):
    # those listed past the pointers the file holds, those whose pointer names nothing in the file, and (counted
    # below) blocks whose header holds no playable size.
    held_blocks = _entries_held(blocks_at, n_blocks, src.size)
    block_ptrs = struct.unpack(f'>{n_blocks}I', ptrs.ljust(4 * n_blocks, b'\x00'))
    listed_cut = n_blocks - held_blocks + _entries_empty(block_ptrs[:held_blocks], src.size, head_size)
    seq_ptrs: tuple[int, ...] = ()
    if modern:
        listed_cut += n_seqs - _entries_held(table, n_seqs, src.size)
        if table and n_seqs:
            held_ptrs = src.at(table, 4 * _entries_held(table, n_seqs, src.size))
            seq_ptrs = struct.unpack(f'>{len(held_ptrs) // 4}I', held_ptrs)
            listed_cut += _entries_empty(seq_ptrs, src.size, _PSEQ_HEAD)
    if listed_cut > _LOAD_CUT_ENTRIES:
        return too_large
    # The bytes the blocks claim (see MEDSong._claim): the pointers the file holds, zeros for those its end cuts off;
    # MMD2/MMD3: the play sequences' pointers too.
    stored, cut = len(ptrs), 4 * n_blocks - len(ptrs) if blocks_at else 0
    if modern and table and n_seqs:
        held = max(0, min(4 * n_seqs, src.size - table))
        stored, cut = stored + held, cut + 4 * n_seqs - held
        claimed, orders = _med_sequence_claims(src, seq_ptrs, _LOAD_FACTOR * src.size + _LOAD_STORED_SLACK - stored)
        stored += claimed
        if _med_past_budget(stored, cut, src.size):
            return too_large
    if modern:
        # (the sections, and the tracks' volumes and panning: see MEDSong._load_play_sequences)
        sections_at, vols_at, n_tracks, pans_at = (struct.unpack_from('>IIHxxI', song, 512))
        for at, length in ((sections_at, 2 * n_sections), (vols_at, n_tracks), (pans_at, n_tracks)):
            if at and length:
                stored += max(0, min(length, src.size - at))
    infos: dict[tuple[int, int, int], tuple[int, int]] = {}   # (info, rows, tracks) -> what its block info claims
    unpacked = 0                           # MMDC: what the blocks unpack to (see _mmdc.check_size)
    packed: dict[int, tuple[int, int] | None] = {}   # MMDC: the bytes each block takes, packed, and those stored
                                                     # as they are (by offset)
    repeats = _Padding(src.size)           # the stored bytes the blocks read (see MEDSong._claim_repeat)
    blocks: list[tuple[int, int]] = []     # each block's tracks and rows (see MEDSong._claim_grids)
    earning: list[tuple[int, int | None]] = []   # the bytes each stores that no block before it does, and the
                                                 # cells that may not be empty (likewise)
    for idx, at in enumerate(block_ptrs):    # (as MEDSong._load_blocks loads them)
        if variant == 'MMDC' and at:
            sizes = src.at(at, 2)
            unpacked += sizes[0] * (sizes[1] + 1) * 3 if len(sizes) == 2 else 0
        block = src.at(at, head_size) if at >= 52 else b''
        if len(block) != head_size:
            continue
        n, lines = (block[0], block[1]) if old_style else struct.unpack_from('>HH', block)
        if not (1 <= n <= 64 and lines < 4096):
            listed_cut += 1                    # (loads as an empty block: see MEDSong._load_blocks)
            if listed_cut > _LOAD_CUT_ENTRIES:
                return too_large
            continue
        tracks.append(n)
        blocks.append((n, lines + 1))
        memory = _block_memory(n, lines + 1)    # (a block read again: see MEDSong._claim_repeat)
        if variant == 'MMDC':
            # Packed: what the block's packed bytes take (see MEDSong._unpack_block).
            if at not in packed:
                size = n * (lines + 1) * 3
                counts = _mmdc.packed_counts(src.at(at + 2, 2 * size), size)
                packed[at] = None if counts is None else (2 + counts[0], counts[1])
            kept = packed[at]
            if kept is None:
                return ProbeResult(path, 'med', False, None, (), (
                    f"Damaged MMDC module: block {idx}'s packed data is cut short by the end of the file.",),
                    metadata)
            stored += kept[0]
            repeated = repeats.claim(at, at + kept[0], 0)
            stored += _block_memory(n, lines + 1, kept[1]) if repeated else 0
            earning.append((0 if repeated else kept[0], kept[1]))
            continue
        size = head_size + n * (lines + 1) * (3 if variant == 'MMD0' else 4)
        held = max(0, min(size, src.size - at))
        stored, cut = stored + held, cut + size - held
        repeated = repeats.claim(at, at + size, 0)
        stored += memory if repeated else 0
        earning.append((0 if repeated else held, None))
        info = 0 if old_style else struct.unpack_from('>I', block, 4)[0]
        if info:
            # MMD1-MMD3: the block info, its highlight mask, name, command pages and command data.
            key = (info, lines + 1, n)
            if key not in infos:
                infos[key] = _med_block_info_claims(src, info, lines + 1, n)
            stored, cut = stored + infos[key][0], cut + infos[key][1]
        if _med_past_budget(stored, cut, src.size):
            return too_large
    if _grids_too_large(src.size, blocks, _patterns_loaded(n_blocks, orders), lambda: earning):
        return ProbeResult(path, 'med', False, None, (), (_grids_too_large_text(src.size),), metadata)
    if exp_at:
        # The MMDInfo chain (see MEDSong._load_exp): each entry's 12-byte header and data, cut at the end of
        # the file.
        at, seen = struct.unpack('>I', src.at(exp_at + 56, 4).ljust(4, b'\x00'))[0], set[int]()
        while at >= 52 and at + 12 <= src.size and at not in seen and len(seen) < 64:
            seen.add(at)
            entry = src.at(at, 12)
            stored += min(12 + struct.unpack_from('>I', entry, 8)[0], src.size - at)
            at = struct.unpack_from('>I', entry)[0]
    smplarr = struct.unpack_from('>I', head, 24)[0]
    if smplarr and n_slots:
        # The instruments' pointers, zeros for those the end of the file cuts off (see MEDSong._read_pointers).
        cut += 4 * n_slots - max(0, min(4 * n_slots, src.size - smplarr))
    if _med_past_budget(stored, cut, src.size):
        return too_large
    problem = _instruments_problem(src.at, src.size, struct.unpack_from('>I', head, 24)[0], n_slots)
    if problem:
        return ProbeResult(path, 'med', False, None, (), (problem,), metadata)
    if unpacked > _mmdc.MAX_RATIO * src.size:
        return ProbeResult(path, 'med', False, None, (), (
            f"Damaged MMDC module: its blocks unpack to {unpacked} bytes, more than {_mmdc.MAX_RATIO} times the "
            "file's size.",), metadata)
    songname = ''
    warnings: list[str] = []
    if exp_at:
        exp = src.at(exp_at, 80).ljust(80, b'\x00')
        name_at, name_len = struct.unpack_from('>II', exp, 44)
        if name_at >= 52 and name_len:
            name = b''
            while len(name) < name_len and b'\x00' not in name:    # (read in steps: lengths can be damaged)
                part = src.at(name_at + len(name), min(name_len - len(name), 0x10000))
                if not part:
                    break
                name += part
            songname = name.split(b'\x00', 1)[0].decode('latin-1')
        if head[51] or struct.unpack_from('>I', exp)[0]:
            warnings.append(f"The file holds {max(head[51], 1)} more song(s); the first one is loaded.")
    metadata.update(songname=songname, n_channels=max(tracks or [4]),
                    n_orders=n_orders, n_patterns=n_blocks, n_instruments=n_slots,
                    default_speed=min(32, max(1, song[769])),
                    default_tempo=tempo_to_bpm(struct.unpack_from('>H', song, 764)[0], song[767], song[768]) or 125.0)
    return ProbeResult(path, 'med', True, MEDSong.__name__, tuple(warnings), (), metadata)


def _med_past_budget(stored: int, cut: int, size: int) -> bool:
    """Whether the bytes a MED load claims are past its budget (see ``MEDSong._claim``)."""
    from .medsong import _LOAD_CUT_SLACK, _LOAD_FACTOR, _LOAD_STORED_SLACK
    return stored > _LOAD_FACTOR * size + _LOAD_STORED_SLACK or cut > _LOAD_FACTOR * size + _LOAD_CUT_SLACK


def _med_pointer_ok(at: int, size: int, length: int = 1) -> bool:
    return 52 <= at and at + length <= size       # (see MEDSong._pointer_ok)


def _med_block_info_claims(src: _module_io.Peek, info: int, rows: int, tracks: int) -> tuple[int, int]:
    """The bytes loading a block's info claims (read from the file, and zeros for what its end cuts off): the
    info, its highlight mask and name, its command page table and pages, and its command data table and data
    (see ``MEDSong._load_block_info``)."""
    size = src.size
    if not _med_pointer_ok(info, size, 36):
        return 0, 0
    stored, cut = 36, 0
    mask, name, name_len, table, ext_table = struct.unpack_from('>IIIII', src.at(info, 20))
    if mask and _med_pointer_ok(mask, size):
        stored += min((rows + 31) // 32 * 4, size - mask)
    if name and name_len and _med_pointer_ok(name, size):
        stored += min(name_len, size - name)
    cells = rows * tracks
    n_pages = 0
    for at, length, first in ((table, 2 * cells, True), (ext_table, cells, False)):
        if not (at and _med_pointer_ok(at, size, 4)):
            continue
        count = min(struct.unpack('>H', src.at(at, 2))[0], 256) if first else 1 + n_pages
        n_pages = count if first else n_pages
        start = at + 4 if first else at        # (the page table: a 4-byte head, then its pointers)
        kept = max(0, min(4 * count, size - start))
        stored, cut = stored + kept + (start - at), cut + 4 * count - kept
        raw = src.at(start, kept).ljust(4 * count, b'\x00')
        for ptr in struct.unpack(f'>{count}I', raw):
            if ptr and _med_pointer_ok(ptr, size):
                held = min(length, size - ptr)
                stored, cut = stored + held, cut + length - held
    return stored, cut


class _BlockReader:
    """A module's bytes read in blocks of 4 KiB, each read once when first needed: structures that overlap or
    repeat (play sequences 4 bytes apart, command tables they share) read no byte of the file twice."""

    _BLOCK = 1 << 12

    def __init__(self, src: _module_io.Peek) -> None:
        self.src = src
        self.size = src.size
        self._blocks: dict[int, bytes] = {}

    def at(self, offset: int, length: int) -> bytes:
        """The ``length`` bytes at ``offset`` (fewer past the end of the module)."""
        end = min(offset + length, self.size)
        if offset >= end:
            return b''
        first, last = offset // self._BLOCK, (end - 1) // self._BLOCK
        parts = []
        for k in range(first, last + 1):
            block = self._blocks.get(k)
            if block is None:
                block = self._blocks[k] = self.src.at(k * self._BLOCK, self._BLOCK)
            parts.append(block)
        joined = parts[0] if len(parts) == 1 else b''.join(parts)
        return joined[offset - first * self._BLOCK:end - first * self._BLOCK]


def _med_sequence_claims(src: _module_io.Peek, pointers: tuple[int, ...], limit: int) -> tuple[int, list[int]]:
    """The bytes loading MMD2/MMD3 play sequences claims: each one's head and orders, and its command table,
    and the memory of those whose bytes overlap another's (see ``MEDSong._load_play_sequences`` and
    ``medsong._LOAD_SEQUENCE``); counted until past ``limit``. And the highest block the sequences counted name
    (entries from 0x8000 left out), as a list (empty if none)."""
    from .medsong import _LOAD_COMMAND, _LOAD_ORDER, _LOAD_SEQUENCE, _PSEQ_HEAD, _SEQ_SKIP
    from ._song_util import _Padding
    size = src.size
    reader = _BlockReader(src)
    heads: dict[int, tuple[int, int]] = {}            # (by offset: each one's bytes, and its command table's offset)
    top: list[int] = []
    spans: dict[int, tuple[int, int]] = {}            # the command tables' bytes and commands (by offset)
    seqs, tables = _Padding(size), _Padding(size)     # the stored bytes read so far (see MEDSong._claim_repeat)
    total = 0
    for at in pointers:
        if not _med_pointer_ok(at, size, _PSEQ_HEAD):
            continue
        if at not in heads:
            head = reader.at(at, _PSEQ_HEAD)
            commands_at, length = struct.unpack_from('>I', head, 32)[0], struct.unpack_from('>H', head, 40)[0]
            heads[at] = min(_PSEQ_HEAD + 2 * length, size - at), commands_at
            entries = reader.at(at + _PSEQ_HEAD, (heads[at][0] - _PSEQ_HEAD) // 2 * 2)
            named = [order for (order,) in struct.iter_unpack('>H', entries) if order < _SEQ_SKIP]
            top = [max(top + named)] if top or named else top
        held, commands_at = heads[at]
        total += held
        total += _LOAD_SEQUENCE + _LOAD_ORDER * ((held - _PSEQ_HEAD) // 2) if seqs.claim(at, at + held, 0) else 0
        if commands_at and _med_pointer_ok(commands_at, size, 4):
            if commands_at not in spans:
                spans[commands_at] = _med_command_span(reader, commands_at)
            span, count = spans[commands_at]
            total += span + (_LOAD_COMMAND * count if tables.claim(commands_at, commands_at + span, 0) else 0)
        if total > limit:
            break
    return total, top


def _med_command_span(reader: _BlockReader, at: int) -> tuple[int, int]:
    """The bytes a play sequence's command table at ``at`` takes, up to its end mark, cut at the end of the
    file, and how many commands it holds (see ``MEDSong._load_sequence_commands``)."""
    size, pos, count = reader.size, at, 0
    while pos + 4 <= size and count < 0x10000:
        head = reader.at(pos, 4)
        offset, length = struct.unpack_from('>H', head)[0], head[3]
        pos += 4
        if offset == 0xFFFF:
            break
        count += 1
        pos += length
    return min(pos, size) - at, count
