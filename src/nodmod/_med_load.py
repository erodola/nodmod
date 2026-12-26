"""MEDSong's loader: reads MMD0 to MMD3 and MMDC modules (a mixin of :class:`~nodmod.MEDSong`)."""

from __future__ import annotations

import array
import struct
import sys

from typing import Any, Callable, Iterable, Iterator, cast

from . import _mmdc, medsynth as _medsynth
from .song import _cut_sample_text, _frames_to_load, _Padding, _planar_frames_to_load
from .types import FileSource, Pattern
from .medsong import (
    _BLOCK_INFO_SIZE, _block_memory, _cell_model, _CLAIMED, _command_table, _decode_cell, _decode_pcm,
    _entries_empty, _entries_held, _ENTRY_SIZE, _EXP_POINTERS, _EXP_SIZE, _EXT_LOOP, _grids_too_large,
    _grids_too_large_text,
    _HEADER_SIZE, _INSTR_HEADER_SIZE, _instrument_extent, _is_pcm_type, _LOAD_COMMAND, _LOAD_CUT_ENTRIES,
    _LOAD_CUT_SLACK, _LOAD_FACTOR, _LOAD_ORDER, _LOAD_SEQUENCE, _LOAD_STORED_SLACK, _load_too_large, _MAX_LOADED_ROWS,
    _MAX_LOADED_TRACKS, _MAX_ORDERS, _MEDSongBase, _NO_BLOCK, _NOTATION_SIZE, _note_tables, _PAGE_COLUMNS,
    _patterns_loaded, _PLAIN_TYPES, _PSEQ_HEAD, _RGB_SIZE, _SEQ_SKIP, _silent_tail, _SLOTS, _SONG_SIZE, _UINT32,
    med_header_problem, MEDNote, MEDSample, MEDSequence, TYPE_16BIT, TYPE_DELTA, TYPE_HYBRID, TYPE_PACKED, TYPE_STEREO,
    TYPE_SYNTH
)


class _MEDLoaderMixin(_MEDSongBase):
    """MEDSong's loading methods; composed into :class:`~nodmod.MEDSong`."""

    # Loading -------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, metadata_from_filename: bool = False,
             filename: str | None = ""):
        """Load an OctaMED module (MMD0 to MMD3, or MMDC: an MMD0 module with packed blocks).

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object for ``metadata_from_filename`` and messages
        (default: its ``name``; with neither, the metadata stays as loaded). An MMDC file's
        blocks are unpacked (see :attr:`was_packed`).

        :raises NotImplementedError: Not an OctaMED module, or one too damaged to read: blocks,
            command pages, play sequences and MMDInfo entries claiming more than 4 times the file's
            size (pointers that repeat; see the module docstring), and for an MMDC file also
            packed blocks cut short by the end of the file, or blocks that would unpack to more
            than 128 times the file's size.
        """
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        self._load_data(self._read_module(fname))
        if metadata_from_filename and (named := self._filename_metadata(fname, filename)):
            self.artist = named[0]
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        packed = data[:4] == b'MMDC'          # an MMD0 module whose blocks are packed (see _mmdc)
        problem = med_header_problem(b'MMD0' + data[4:] if packed else data)
        if problem:
            raise NotImplementedError(f"Not an OctaMED module: {problem}.")
        version = 0 if packed else data[3] - 0x30
        song_at = struct.unpack_from('>I', data, 8)[0]
        n_blocks, n_orders = struct.unpack_from('>HH', data, song_at + 504)   # (MMD2, MMD3: sections)
        n_slots = data[song_at + 787]
        if n_slots > _SLOTS:
            raise NotImplementedError(f"Not a valid OctaMED module: {n_slots} instruments (at most {_SLOTS}).")
        if n_blocks > 0x7FFF or (version < 2 and n_orders > _MAX_ORDERS):
            raise NotImplementedError(f"Not a valid OctaMED module: {n_blocks} blocks and {n_orders} orders.")
        self._on_mutation()
        self._mmdc = packed
        self._claimed: list[int] | None = [0, 0, 0]   # (see _claim and _claim_entries)
        # The stored bytes the blocks, play sequences and command tables loaded so far read (see _claim_repeat).
        self._repeats: dict[str, _Padding] | None = {kind: _Padding(len(data)) for kind in ('block', 'pseq', 'pcmd')}
        try:
            self._load_parts(data, version, song_at, n_blocks, n_orders, n_slots)
        finally:
            self._claimed = self._repeats = None
        self._update_n_actual_samples()
        self._on_mutation()

    def _load_parts(self, data: bytes, version: int, song_at: int, n_blocks: int, n_orders: int,
                    n_slots: int) -> None:
        self.load_warnings = []
        self.artist = ''
        self.version = self._loaded_version = version
        self._pseq_raw, self._pcmd_raw, self._pseq_ptrs, self._loaded_play = {}, {}, [], ()
        self._image = bytes(data)
        self._regions = {}
        self._hdr_raw = bytes(data[:_HEADER_SIZE])
        self._region(('header',), 0, _HEADER_SIZE)
        self._song_raw = bytes(data[song_at:song_at + _SONG_SIZE])
        self._region(('song',), song_at, _SONG_SIZE)
        song = self._song_raw
        self.med_tempo = struct.unpack_from('>H', song, 764)[0]
        self.flags, self.flags2, self._speed = song[767], song[768], song[769]
        self.play_transpose = struct.unpack_from('>b', song, 766)[0]
        self._n_slots = n_slots
        self._order_count = n_orders
        self._vol7bit = False
        if version < 2:
            self._track_vols, self._track_pans = list(song[770:786]), []
            orders = list(song[508:508 + n_orders])
            self.__dict__['sequences'] = [MEDSequence('', orders, list(orders))]
            self.__dict__['_current_sequence'] = 0
            self.sections = [0]
        else:
            self._load_play_sequences(n_orders)
        self._load_exp(data)
        self._load_blocks(data, struct.unpack_from('>I', data, 16)[0], n_blocks)
        self._load_samples(data, struct.unpack_from('>I', data, 24)[0])
        extra = data[51] if struct.unpack_from('>I', data, 32)[0] else 0
        if extra or self._exp_pointer('nextmod'):
            kept = "Saving drops them (an MMDC file is saved anew, unpacked)" if self._mmdc else \
                "The others are kept while the file is saved in place"
            self.load_warnings.append(f"The file holds {max(extra, 1)} more song(s); nodmod loads the first. {kept}.")

    def _load_play_sequences(self, n_sections: int) -> None:
        """MMD2/MMD3: the play sequences, the sections and the tracks' volumes and panning."""
        song = self._song_raw
        table, sections_at, vols_at, n_tracks, n_seqs, pans_at = struct.unpack_from('>IIIHHI', song, 508)
        sequences = []
        self._claim_entries(table, n_seqs)
        self._pseq_ptrs = self._read_pointers(('pseqarr',), table, n_seqs)
        self._claim_empty(self._pseq_ptrs[:_entries_held(table, n_seqs, len(self._image))], _PSEQ_HEAD)
        for k, at in enumerate(self._pseq_ptrs):
            seq = MEDSequence()
            sequences.append(seq)
            if not self._pointer_ok(at, _PSEQ_HEAD):
                if at:
                    self.load_warnings.append(f"Play sequence {k} is not in the file (at {at}); it is empty.")
                continue
            length = struct.unpack_from('>H', self._image, at + 40)[0]
            raw = self._region(('pseq', k), at, _PSEQ_HEAD + 2 * length)
            self._pseq_raw[k] = raw
            seq.name = raw[:32].split(b'\x00', 1)[0].decode('latin-1')
            count = (len(raw) - _PSEQ_HEAD) // 2
            self._claim_repeat('pseq', at, len(raw), _LOAD_SEQUENCE + _LOAD_ORDER * max(0, count))
            if count < length:
                self.load_warnings.append(f"Play sequence {k} is cut short by the end of the file.")
            seq.order_list_raw = list(struct.unpack_from(f'>{count}H', raw, _PSEQ_HEAD))
            seq.pattern_seq = [order for order in seq.order_list_raw if order < _SEQ_SKIP]
            commands_at = struct.unpack_from('>I', raw, 32)[0]
            if commands_at and self._pointer_ok(commands_at, 4):
                seq.commands = self._load_sequence_commands(k, commands_at)
        if not sequences:
            sequences.append(MEDSequence())
        self.__dict__['sequences'] = sequences
        self.__dict__['_current_sequence'] = 0
        raw = self._region(('sections',), sections_at, 2 * n_sections) if sections_at and n_sections else b''
        self.sections = list(struct.unpack(f'>{len(raw) // 2}H', raw[:len(raw) // 2 * 2]))
        if len(self.sections) < n_sections:
            self.load_warnings.append(f"The song's sections are cut short by the end of the file ({len(self.sections)} "
                                      f"of {n_sections}).")
        self._track_vols = list(self._region(('trackvols',), vols_at, n_tracks)) if vols_at and n_tracks else []
        self._track_pans = [b - 256 if b > 127 else b for b in self._region(('trackpans',), pans_at, n_tracks)] \
            if pans_at and n_tracks else []
        self._loaded_play = (list(self.sections), len(sequences), list(self._track_vols))

    def _load_sequence_commands(self, k: int, at: int) -> list[tuple[int, int, bytes]]:
        """A play sequence's command table, up to its end mark (position 0xFFFF)."""
        data, pos = self._image, at
        commands: list[tuple[int, int, bytes]] = []
        ended = False
        while pos + 4 <= len(data) and len(commands) < 0x10000:
            offset, command, size = struct.unpack_from('>HBB', data, pos)
            pos += 4
            if offset == 0xFFFF:
                ended = True
                break
            commands.append((offset, command, bytes(data[pos:pos + size])))
            pos += size
        raw = self._region(('pcmd', k), at, pos - at)
        self._claim_repeat('pcmd', at, len(raw), _LOAD_COMMAND * len(commands))
        # A table the end of the file (or the count) cuts short is stored anew whole, with its end mark.
        self._pcmd_raw[k] = (list(commands), raw if ended else _command_table(commands))
        return commands

    def _region(self, key: tuple, at: int, length: int) -> bytes:
        """Record where a structure lies (cut at the end of the file) and return its bytes."""
        data = self._image
        kept = max(0, min(length, len(data) - at))
        if key[0] in _CLAIMED:
            self._claim(kept, 0)
        self._regions[key] = (at, kept)
        return data[at:at + kept]

    def _padded(self, blob: bytes, size: int) -> bytes:
        """A structure the end of the file cut short, with zeros for what it lacks."""
        if len(blob) >= size:
            return blob
        self._claim(0, size - len(blob))
        return blob + bytes(size - len(blob))

    def _claim(self, stored: int, cut: int) -> None:
        """Count the bytes a structure being loaded takes (``stored``: read from the file; ``cut``: zeros for what
        the end of the file cuts off). A damaged or crafted file whose pointers repeat, or whose sizes run far
        past its end, cannot make loading take much more memory than its size: see ``_LOAD_FACTOR``."""
        claimed = getattr(self, '_claimed', None)
        if claimed is None:
            return
        claimed[0] += stored
        claimed[1] += cut
        size = len(self._image)
        if claimed[0] > _LOAD_FACTOR * size + _LOAD_STORED_SLACK or claimed[1] > _LOAD_FACTOR * size + _LOAD_CUT_SLACK:
            raise NotImplementedError(_load_too_large(size))

    def _claim_repeat(self, kind: str, at: int, length: int, memory: int | Callable[[], int]) -> None:
        """Count ``memory`` bytes more (or what ``memory()`` gives) if the ``length`` stored bytes at ``at`` of a
        structure being loaded (a ``'block'``, ``'pseq'`` or ``'pcmd'`` table) overlap those of one of its kind
        loaded before: see ``_LOAD_SEQUENCE``."""
        repeats = getattr(self, '_repeats', None)
        if repeats is not None and repeats[kind].claim(at, at + length, 0):
            self._claim(memory() if callable(memory) else memory, 0)

    def _claim_entries(self, at: int, count: int) -> None:
        """Count the entries of a pointer array at ``at`` (blocks or play sequences) past the pointers the file
        holds: see ``_LOAD_CUT_ENTRIES``."""
        claimed = getattr(self, '_claimed', None)
        if claimed is None:
            return
        size = len(self._image)
        claimed[2] += count - _entries_held(at, count, size)
        if claimed[2] > _LOAD_CUT_ENTRIES:
            raise NotImplementedError(_load_too_large(size))

    def _claim_empty(self, pointers: Iterable[int], head: int) -> None:
        """Count the entries of a pointer array the file holds (blocks or play sequences) that load nothing
        from it: see ``_LOAD_CUT_ENTRIES``."""
        claimed = getattr(self, '_claimed', None)
        if claimed is None:
            return
        claimed[2] += _entries_empty(pointers, len(self._image), head)
        if claimed[2] > _LOAD_CUT_ENTRIES:
            raise NotImplementedError(_load_too_large(len(self._image)))

    def _exp_pointer(self, name: str) -> int:
        offset = next(at for at, field in _EXP_POINTERS.items() if field == name)
        return struct.unpack_from('>I', self._exp_raw.ljust(_EXP_SIZE, b'\x00'), offset)[0] if self._exp_raw else 0

    def _pointer_ok(self, at: int, size: int = 1) -> bool:
        return _HEADER_SIZE <= at and at + size <= len(self._image)

    def _load_exp(self, data: bytes) -> None:
        exp_at = struct.unpack_from('>I', data, 32)[0]
        self._exp_raw = self._region(('exp',), exp_at, _EXP_SIZE) if exp_at else b''
        self._songname = ''
        self._ext_size, self._ext_count, self._info_size, self._info_count = 0, 0, 0, 0
        self._ext_raw = self._info_raw = b''
        self._exp_extra = {}
        self._mmdinfo = []
        if not self._exp_raw:
            return
        exp = self._exp_raw.ljust(_EXP_SIZE, b'\x00')     # (one the end of the file cuts short: zeros)
        ext_at, ext_count, ext_size = struct.unpack_from('>IHH', exp, 4)
        if ext_at and ext_count and ext_size and self._pointer_ok(ext_at):
            self._ext_raw = self._region(('iext',), ext_at, ext_count * ext_size)
            self._ext_count, self._ext_size = ext_count, ext_size
        info_at, info_count, info_size = struct.unpack_from('>IHH', exp, 20)
        if info_at and info_count and info_size and self._pointer_ok(info_at):
            self._info_raw = self._region(('iinfo',), info_at, info_count * info_size)
            self._info_count, self._info_size = info_count, info_size
        anno_at, anno_len = struct.unpack_from('>II', exp, 12)
        if anno_at and anno_len and self._pointer_ok(anno_at):
            self._exp_extra['anno'] = self._region(('anno',), anno_at, anno_len)
        name_at, name_len = struct.unpack_from('>I', exp, 44)[0], struct.unpack_from('>I', exp, 48)[0]
        if name_at and name_len and self._pointer_ok(name_at):
            raw = self._region(('songname',), name_at, name_len)
            self._exp_extra['songname'] = raw
            self._songname = raw.split(b'\x00', 1)[0].decode('latin-1')
        for name, size in (('rgb', _RGB_SIZE), ('ninfo', _NOTATION_SIZE)):
            at = self._exp_pointer(name)
            if at and self._pointer_ok(at, size):
                self._exp_extra[name] = self._region((name,), at, size)
        at, seen = self._exp_pointer('mmdinfo'), set()
        while at and self._pointer_ok(at, 12) and at not in seen and len(self._mmdinfo) < 64:
            seen.add(at)
            length = struct.unpack_from('>I', data, at + 8)[0]
            self._mmdinfo.append(self._region(('mmdinfo', len(self._mmdinfo)), at, 12 + length))
            at = struct.unpack_from('>I', data, at)[0]

    def _load_blocks(self, data: bytes, array_at: int, n_blocks: int) -> None:
        version = self.version
        layout = self._layout()
        names = _note_tables(version)[0]
        width, head = (3, 2) if version == 0 else (4, 8)
        self._block_ptrs = self._read_pointers(('blockarr',), array_at, n_blocks)
        if self._mmdc:
            _mmdc.check_size(data, self._block_ptrs)
        self._claim_entries(array_at, n_blocks)
        self._claim_empty(self._block_ptrs[:_entries_held(array_at, n_blocks, len(data))], head)
        self._claim_grids(data, head)
        self._unplayable = []
        stored: dict[int, Pattern] = {}
        # Share identical strings across blocks and pages for this load only.
        # Growing the process-wide intern table can exceed the song's grid budget.
        effects: dict[str, str] = {}
        high_notes = 0
        for idx, at in enumerate(self._block_ptrs):
            if not at or at == _NO_BLOCK:
                continue
            if not self._pointer_ok(at, head):
                self.load_warnings.append(f"Block {idx} is not in the file (at {at}); orders naming it are skipped.")
                continue
            if version == 0:
                tracks, lines, info = data[at], data[at + 1], 0
            else:
                tracks, lines, info = struct.unpack_from('>HHI', data, at)
            rows = lines + 1
            if not 1 <= tracks <= _MAX_LOADED_TRACKS or rows > _MAX_LOADED_ROWS:
                kept = "saving drops it (an MMDC file is saved anew, unpacked)" if self._mmdc else \
                    "it is kept as stored while the file is saved in place"
                self.load_warnings.append(f"Block {idx} ({tracks} tracks, {rows} rows) cannot be played; {kept}.")
                self._unplayable.append(idx)
                self._claim_empty((0,), head)         # (loads as an empty block, as one the file lacks)
                continue
            size = tracks * rows * width
            if self._mmdc:
                body = self._unpack_block(data, idx, at, size)
            else:
                body = self._region(('block', idx), at, head + size)[head:]
            if self._mmdc:
                # (at most as many notes as the bytes its packed data stores as they are)
                self._claim_repeat('block', *self._regions[('block', idx)], lambda: _block_memory(
                    tracks, rows, cast(tuple, _mmdc.packed_counts(data[at + 2:at + 2 + 2 * size], size))[1]))
            else:
                self._claim_repeat('block', *self._regions[('block', idx)], _block_memory(tracks, rows))
            cut = len(body) < size
            if cut:
                self.load_warnings.append(f"Block {idx} is cut short by the end of the file; its missing rows are "
                                          "empty.")
                body = self._padded(body, size)
            cells: dict[int, dict[int, MEDNote]] = {}
            for row in range(rows):
                base = row * tracks * width
                for ch in range(tracks):
                    at_cell = base + ch * width
                    if not any(body[at_cell:at_cell + width]):
                        continue
                    note, instrument, command, param = _decode_cell(body, at_cell, version)
                    if note > 72:
                        high_notes += 1
                    period, instrument, effect = _cell_model(note, instrument, command, param, names)
                    if effect:
                        effect = effects.setdefault(effect, effect)
                    if period or instrument or effect:
                        cells.setdefault(ch, {})[row] = MEDNote(instrument, period, effect)
            block_info = self._load_block_info(idx, info, rows, tracks) if version >= 1 else {}
            for k, page in enumerate(block_info.get('pages', ())[:len(_PAGE_COLUMNS)]):
                if page is None:
                    continue
                column = _PAGE_COLUMNS[k]
                for cell in range(len(page) // 2):
                    if page[2 * cell] or page[2 * cell + 1]:
                        row, ch = divmod(cell, tracks)
                        held = cells.setdefault(ch, {}).get(row)
                        if held is None:
                            held = cells[ch][row] = MEDNote()
                        text = f"{page[2 * cell]:02X}{page[2 * cell + 1]:02X}"
                        setattr(held, column, effects.setdefault(text, text))
            # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
            pat = Pattern._from_cells(rows, tracks, MEDNote, cells)
            pat._med_raw = (rows, tracks, body)
            pat._med_width = layout
            pat._med_tracks = tracks
            pat._med_cut = cut
            if version >= 1:
                pat._med_info = block_info.get('info')
                for name in ('hlmask', 'name'):
                    if name in block_info:
                        setattr(pat, f'_med_{name}', block_info[name])
                pat._med_pages = block_info.get('pages', [])
                pat._med_page_ptrs = block_info.get('page_ptrs', [])
                pat._med_cmdext = block_info.get('cmdext')
                pat._med_cx_ptrs = block_info.get('cx_ptrs', [])
                pat._med_ptable_head = block_info.get('ptable_head', b'')
                if pat._med_cmdext is not None:
                    self._vol7bit = True
            stored[idx] = pat
        if high_notes:
            self.load_warnings.append(f"{high_notes} cell(s) hold notes past B-9 (MED notes 73-127): they load "
                                      "without a note, and are saved as stored while unchanged.")
        self._n_channels = max([pat.n_channels for pat in stored.values()] or [self.CHANNELS])
        orders = [order for seq in self.sequences for order in seq.pattern_seq]
        top = max([len(self._block_ptrs) - 1, *orders], default=0)
        if top >= max(len(self._block_ptrs), self.MAX_PATTERNS):
            # Orders naming blocks far past the file's: kept in the play sequences as stored, but not played.
            top = max(len(self._block_ptrs), self.MAX_PATTERNS) - 1
            for seq in self.sequences:
                seq.pattern_seq = [order for order in seq.pattern_seq if order <= top]
            self.load_warnings.append("Orders naming blocks past the file's are skipped.")
        self.patterns = []
        for idx in range(top + 1):
            pat = stored.get(idx) or self._new_pattern(self.ROWS)
            if idx not in stored:
                pat._med_missing = True  # type: ignore[union-attr]  # (MEDSong._new_pattern makes a Pattern)
            pat.n_channels = self._n_channels    # (a grid not built yet gets empty channels when it is)
            self.patterns.append(pat)

    def _claim_grids(self, data: bytes, head: int) -> None:
        """Count the memory the patterns being loaded take, from the blocks' headers, before any is read: see
        ``_LOAD_GRID_SLACK``."""
        if getattr(self, '_claimed', None) is None:
            return
        blocks, places = [], []
        for at in self._block_ptrs:          # (the blocks _load_blocks loads)
            if not at or not self._pointer_ok(at, head):
                continue
            tracks, lines = (data[at], data[at + 1]) if self.version == 0 else struct.unpack_from('>HH', data, at)
            if 1 <= tracks <= _MAX_LOADED_TRACKS and lines < _MAX_LOADED_ROWS:
                blocks.append((tracks, lines + 1))
                places.append(at)
        n_patterns = _patterns_loaded(len(self._block_ptrs),
                                      (order for seq in self.sequences for order in seq.pattern_seq))

        def stored() -> Iterator[tuple[int, int | None]]:
            # Each block's header and cells (MMDC: its packed bytes), cut at the end of the file; nothing for one
            # whose bytes overlap those of a block before it. And the cells that may not be empty: MMDC, as many as
            # the bytes its packed data stores as they are.
            seen = _Padding(len(data))
            for at, (tracks, rows) in zip(places, blocks):
                size = tracks * rows * (3 if self.version == 0 else 4)
                cells = None
                if self._mmdc:
                    counts = _mmdc.packed_counts(data[at + 2:at + 2 + 2 * size], size)
                    held, cells = (0, 0) if counts is None else (2 + counts[0], counts[1])
                else:
                    held = min(head + size, len(data) - at)
                yield 0 if seen.claim(at, at + held, 0) else held, cells
        if _grids_too_large(len(data), blocks, n_patterns, stored):
            raise NotImplementedError(_grids_too_large_text(len(data)))

    def _unpack_block(self, data: bytes, idx: int, at: int, size: int) -> bytes:
        """MMDC: a block's cells, unpacked (see ``_mmdc.check_size`` for how much a file's blocks may unpack to).
        Its packed bytes count as claimed (see ``_claim``): each cell stored takes at least one, so blocks that
        repeat cannot make loading take much more memory than the file's size."""
        body, end = _mmdc.unpack_block(data, at + 2, size, idx)
        self._regions[('block', idx)] = (at, end - at)
        self._claim(end - at, 0)
        return body

    def _read_pointers(self, key: tuple, at: int, count: int) -> array.array:
        """``count`` pointers of an array at ``at`` (0 for those past the end of the file), 4 bytes each."""
        out = array.array(_UINT32)
        if not at or not count:
            out.frombytes(bytes(4 * count))
            return out
        out.frombytes(self._padded(self._region(key, at, 4 * count), 4 * count))
        if sys.byteorder == 'little':
            out.byteswap()
        return out

    def _load_block_info(self, idx: int, info: int, rows: int, tracks: int) -> dict[str, Any]:
        """A block's extra information (MMD1 and later): highlighted rows and name (kept as stored), and
        its command pages (``pages``: each page's cells, 2 bytes each, or None for one not in the file)
        and command data (``cmdext``: a byte per cell of the block and of each page, or None)."""
        out: dict[str, Any] = {}
        if not info:
            return out
        if not self._pointer_ok(info, _BLOCK_INFO_SIZE):
            self.load_warnings.append(f"Block {idx}'s information (at {info}) is not in the file; it is ignored.")
            return out
        raw = self._region(('binfo', idx), info, _BLOCK_INFO_SIZE)
        out['info'] = raw
        mask, name, name_len, table, ext_table = struct.unpack_from('>IIIII', raw.ljust(20, b'\x00'))
        if mask and self._pointer_ok(mask):
            out['hlmask'] = self._region(('hlmask', idx), mask, (rows + 31) // 32 * 4)
        if name and name_len and self._pointer_ok(name):
            out['name'] = self._region(('bname', idx), name, name_len)
        size = rows * tracks
        if table and self._pointer_ok(table, 4):
            count = min(struct.unpack_from('>H', self._image, table)[0], 256)
            head = self._region(('ptable', idx), table, 4 + 4 * count)
            out['ptable_head'] = head[:4]
            ptrs = list(struct.unpack(f'>{count}I', self._padded(head[4:], 4 * count)))
            out['page_ptrs'] = ptrs
            pages: list[bytes | None] = []
            for k, at in enumerate(ptrs):
                if at and self._pointer_ok(at):
                    pages.append(self._padded(self._region(('page', idx, k), at, 2 * size), 2 * size))
                else:
                    pages.append(None)
            out['pages'] = pages
            if count > len(_PAGE_COLUMNS) and any(page is not None and any(page) for page in pages[3:]):
                self.load_warnings.append(f"Block {idx} has {count} command pages; nodmod edits the first "
                                          f"{len(_PAGE_COLUMNS)} (effect2-effect4) and keeps the others as stored "
                                          "while the block keeps its size.")
        if ext_table and self._pointer_ok(ext_table, 4):
            count = 1 + len(out.get('page_ptrs', ()))
            ptrs = list(struct.unpack(f'>{count}I', self._padded(self._region(('cxtable', idx), ext_table, 4 * count),
                                                                 4 * count)))
            out['cx_ptrs'] = ptrs
            out['cmdext'] = [self._padded(self._region(('cx', idx, k), at, size), size)
                             if at and self._pointer_ok(at) else None for k, at in enumerate(ptrs)]
        return out

    def _load_samples(self, data: bytes, array_at: int) -> None:
        song = self._song_raw
        ptrs = self._read_pointers(('smplarr',), array_at, self._n_slots)
        self._sample_ptrs = ptrs
        padding = _Padding(len(data))
        shared: dict = {}                  # what the instruments read so far keep (see _load_instrument)
        self.samples = [MEDSample() for _ in range(self.SAMPLES)]
        for slot in range(self.SAMPLES):
            smp = self.samples[slot]
            entry = song[slot * _ENTRY_SIZE:(slot + 1) * _ENTRY_SIZE]
            ext = self._ext_raw[slot * self._ext_size:(slot + 1) * self._ext_size] if slot < self._ext_count else b''
            info = self._info_raw[slot * self._info_size:(slot + 1) * self._info_size] \
                if slot < self._info_count else b''
            smp._med_entry, smp._med_ext, smp._med_info = entry, ext, info
            if slot >= self._n_slots:      # not an instrument of the song: its stored bytes are kept
                ext = info = b''
            _, _, smp.midi_channel, smp.midi_preset, volume, smp.transpose = struct.unpack('>HHBBBb', entry)
            smp.volume = min(volume, 64)
            ext_full = ext.ljust(6, b'\x00')
            smp.hold, smp.decay = ext_full[0], ext_full[1]
            finetune = ext_full[3] - 256 if ext_full[3] > 127 else ext_full[3]
            smp.finetune = max(-8, min(7, finetune)) & 0x0F
            smp.default_pitch = ext_full[4]
            smp.name = info[:40].split(b'\x00', 1)[0].decode('latin-1')
            at = ptrs[slot] if slot < len(ptrs) else 0
            length = 0
            if at:
                length = self._load_instrument(smp, slot, at, padding, shared)
            loop = self._stored_loop(entry, ext, length or smp._loop_frames())
            smp.repeat_point, smp.repeat_len = loop
            smp._med_loop = loop
            smp._med_fields = self._sample_fields(smp)
            smp._med_slot, smp._med_image = slot, self._image

    def _load_instrument(self, smp: MEDSample, slot: int, at: int, padding: _Padding,
                         shared: dict | None = None) -> int:
        """Read one instrument into ``smp``; return its sample length (0 for one kept as stored). ``padding``:
        the zeros the load may still add for the parts of instruments the end of the file cuts off, and the
        budget of the slots whose stored bytes overlap those of another slot. ``shared``: what the instruments read
        so far keep: slots that name one instrument share its stored bytes (immutable), but each decodes its
        own waveform or sound when first read, and is stored whole once the file is stored anew: each slot whose
        stored bytes (its header, and its data or tables) overlap those of a slot read before, the same
        instrument or not, counts its bytes against ``padding`` (see ``_Padding.claim``), so that a small file
        whose slots all name one large instrument, or instruments that overlap, is refused."""
        data = self._image
        if not self._pointer_ok(at, _INSTR_HEADER_SIZE):
            self.load_warnings.append(f"Instrument {slot + 1} is not in the file (at {at}); it is empty.")
            return 0
        length, kind = struct.unpack_from('>Ih', data, at)
        smp.instrument_type = smp._med_kind = kind
        shared = {} if shared is None else shared
        if _is_pcm_type(kind):
            # 8-bit mono (a plain type), or 16-bit, stereo or delta-coded: the length is one channel's bytes;
            # a stereo sample stores its left channel, then its right one.
            width, channels = (2 if kind & TYPE_16BIT else 1), (2 if kind & TYPE_STEREO else 1)
            if at not in shared:
                shared[at] = (self._region(('instr', slot), at, _INSTR_HEADER_SIZE + length * channels),
                              self._regions[('instr', slot)])
            raw, self._regions[('instr', slot)] = shared[at]
            stored = length // width
            cut = len(raw) < _INSTR_HEADER_SIZE + length * channels
            # (each slot's zeros count against the padding, so a slot past it keeps what the file holds)
            frames = _planar_frames_to_load(stored, len(data) - at - _INSTR_HEADER_SIZE, width, channels, padding)
            if (at, frames) not in shared:
                size = frames * width          # (of each channel, read where the file stores it)
                shared[at, frames] = b''.join(_silent_tail(raw[_INSTR_HEADER_SIZE + ch * length:
                                                               _INSTR_HEADER_SIZE + ch * length + size],
                                                           size, width, bool(kind & TYPE_DELTA))
                                              for ch in range(channels))
            body = shared[at, frames]
            # (the slot keeps its stored bytes, for an in-place save, and its own waveform once read: a slot
            # whose waveform the end of the file cuts to nothing still keeps the stored bytes it names)
            padding.claim(at, at + _INSTR_HEADER_SIZE + length * channels, max(len(body), len(raw)))
            if frames < stored:
                self.load_warnings.append(_cut_sample_text(f"Instrument {slot + 1}", stored, frames))
            elif cut:
                self.load_warnings.append(f"Instrument {slot + 1} is cut short by the end of the file; the missing "
                                          "part is silent.")
            # Decoded when first read (see Sample.waveform): scans and saves do not read it.
            smp._pending = (_decode_pcm, (body,) if kind in _PLAIN_TYPES else
                            (body, kind & (TYPE_16BIT | TYPE_STEREO | TYPE_DELTA)), frames)
            smp._med_body = body
            smp._med_instr = raw
            if kind not in _PLAIN_TYPES:
                smp.is_16bit, smp.is_stereo = width == 2, channels == 2
            return frames
        # The part the end of the file cuts off is kept as zeros; but a damaged length cannot claim
        # gigabytes: past 256 KiB, only what the file holds is kept, and the instrument is kept only
        # while the file is saved in place (its stored length claims more). So is a synthetic or hybrid
        # instrument with a waveform past the end of the file: stored anew elsewhere, its offset would
        # name other bytes.
        full, outside = self._instrument_extent(at, length, kind)
        extent = _frames_to_load(full, len(data) - at, 1, padding)
        if at not in shared:                 # (the bytes the file holds: those of every slot naming it)
            shared[at] = (self._region(('instr', slot), at, extent), self._regions[('instr', slot)])
        smp._med_opaque, self._regions[('instr', slot)] = shared[at]
        padding.claim(at, at + extent, extent)
        smp._med_extent = extent
        smp._med_capped = extent < full or outside
        smp._med_instr = smp._med_opaque
        if kind in (TYPE_SYNTH, TYPE_HYBRID) and _medsynth.readable(smp):
            if len(smp._med_opaque) < smp._med_extent:
                self.load_warnings.append(f"Instrument {slot + 1} is cut short by the end of the file; the missing "
                                          "part is silent.")
            return 0                         # its sound: smp.synth, read when first asked for
        what = {TYPE_SYNTH: 'a synthetic instrument', TYPE_HYBRID: 'a hybrid instrument'}.get(
            kind, f"stored as type {kind:#x} ({'packed' if kind > 0 and kind & TYPE_PACKED else 'unknown'})")
        self.load_warnings.append(f"Instrument {slot + 1} is {what}: it is kept as stored (no waveform).")
        return 0

    def _instrument_extent(self, at: int, length: int, kind: int) -> tuple[int, bool]:
        data = self._image
        return _instrument_extent(lambda where, size: data[where:where + size], len(data), at, length, kind)

    def _stored_loop(self, entry: bytes, ext: bytes, length: int) -> tuple[int, int]:
        """``(repeat_point, repeat_len)`` a sample plays from its stored entry and extension (``(0, 0)``: none).

        Loops are in words in the song's sample entry, or in bytes in an
        instrument extension of 18 bytes or more; with 6 bytes or more, the
        extension's loop flag says whether the sample loops (else a loop of more
        than one word does).
        """
        start, words = struct.unpack_from('>HH', entry)
        looping = words > 1
        begin, size = 2 * start, 2 * words
        if len(ext) >= 6:
            looping = bool(ext[5] & _EXT_LOOP) and (words > 1 or len(ext) >= 18)
        if len(ext) >= 18:
            begin, size = struct.unpack_from('>II', ext, 10)
        if not looping or length <= 0:
            return 0, 0
        begin = min(begin, length)
        end = min(begin + size, length)
        return (begin, end - begin) if end - begin > 1 else (0, 0)

    @staticmethod
    def _sample_fields(smp: MEDSample) -> tuple:
        """What a sample's entry, extension and name store, as nodmod models them (compared on save)."""
        return (smp.volume, smp.transpose, smp.midi_channel, smp.midi_preset, smp.hold, smp.decay, smp.finetune,
                smp.default_pitch, smp.repeat_point, smp.repeat_len, smp.name)
