"""DBMSong's loader: reads DigiBooster Pro modules (a mixin of :class:`~nodmod.DBMSong`)."""

from __future__ import annotations

import array
import struct

from .song import _cut_sample_text, _frames_to_load, _Padding
from .types import FileSource, Pattern, Sample
from .dbmsong import (
    _BankEntry, _cell_key, _DBMSongBase, _decode_bank_pcm, _decode_text, _EMPTY_BANK_ENTRY, _EMPTY_CELL,
    _encode_bank_entry, _ENV_LOOP, _ENV_ON, _ENV_POINTS, _ENV_SIZE, _ENV_SUSTAIN, _ENV_SUSTAIN2, _INST_NAME, _INST_SIZE,
    _LOOP_FORWARD, _LOOP_PINGPONG, _MAX_LOADED_ROWS, _MODELLED, _ORDER_END, _ORDER_SKIP, _read_chunks,
    _read_pattern_cells, _SONG_NAME, dbm_header_problem, DBMEnvelope, DBMInstrument, DBMNote, DBMSequence
)


class _DBMLoaderMixin(_DBMSongBase):
    """DBMSong's loading methods; composed into :class:`~nodmod.DBMSong`."""

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a DigiBooster Pro module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = dbm_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a DigiBooster Pro module: {problem}.")
        self.load_warnings = []
        self.version = data[4] << 8 | data[5]
        self._reserved = bytes(data[6:8])
        chunks, self._trailer = _read_chunks(data)
        first: dict[bytes, bytes] = {}
        self._layout = []
        self._raw = {}
        for tag, length, payload in chunks:
            if tag in _MODELLED and tag not in first:
                first[tag] = payload
                self._layout.append(tag)
                if len(payload) < length:
                    self.load_warnings.append(f"The {tag.decode('latin-1')} chunk is cut short by the end of "
                                              "the file.")
            else:
                self._layout.append((tag, len(payload), payload))   # a chunk cut short saves with what it holds
        self._raw['complete'] = {tag for tag, length, payload in chunks if tag in first and len(payload) == length}
        n_instruments, n_samples, n_songs, n_patterns, n_channels = struct.unpack_from('>5H', first[b'INFO'])
        self._n_channels = max(1, n_channels)
        self._bank_token = object()

        name = first.get(b'NAME')
        self.songname = _decode_text(name) if name is not None else ''
        self.artist = ''
        clean = {b'NAME'}                           # chunks whose stored bytes hold just what was read from them
        if self._read_songs(first.get(b'SONG'), n_songs):
            clean.add(b'SONG')
        self._read_instruments(first.get(b'INST'), n_instruments)
        for kind, tag in (('volume', b'VENV'), ('panning', b'PENV')):
            if self._read_envelopes(first.get(tag), kind):
                clean.add(tag)
        self._read_patterns(first.get(b'PATT'), n_patterns)
        self._read_bank(first.get(b'SMPL'), n_samples)
        dspe = first.get(b'DSPE')
        self._dspe = None
        if dspe is not None and len(dspe) >= 2 and 2 + struct.unpack_from('>H', dspe)[0] <= len(dspe):
            mask_len = struct.unpack_from('>H', dspe)[0]
            self._dspe = [list(dspe[2:2 + mask_len]), dspe[2 + mask_len:]]
        elif dspe is not None:
            self._layout[self._layout.index(b'DSPE')] = (b'DSPE', len(dspe), dspe)   # kept as stored
        pnam = first.get(b'PNAM')
        if pnam is not None:
            self._layout[self._layout.index(b'PNAM')] = (b'PNAM', len(pnam), pnam)
            self._pnam_key = self._pattern_names_key()
        else:
            self._pnam_key = None
        plan = self._bank_plan()
        self._loaded_states = {tag: self._chunk_state(tag, plan) for tag in _MODELLED}
        for tag, payload in first.items():
            if tag in (b'NAME', b'SONG', b'VENV', b'PENV') and tag in self._raw['complete'] and tag in clean:
                self._raw[tag] = (payload, self._loaded_states[tag])
        if self._raw['no songs'] and b'SONG' in first:
            # The SONG chunk holds no song read (INFO counts none, or it holds less than one): kept as stored
            # while the made-up empty song is unchanged.
            self._raw[b'SONG'] = (first[b'SONG'], self._loaded_states[b'SONG'])
        if b'INFO' in self._raw['complete']:
            self._raw[b'INFO'] = (first[b'INFO'], struct.unpack_from('>5H', first[b'INFO']))   # the stored counts
        self._raw['signed panning'] = self._signed_panning()
        if verbose:
            print('done.')

    def _read_songs(self, raw: bytes | None, n_songs: int) -> bool:
        """Read the songs; return whether all ``n_songs`` (at least one) were read whole."""
        sequences = []
        whole = True
        pos = 0
        size = len(raw) if raw is not None else 0
        for idx in range(n_songs):
            if pos + 46 > size:
                if raw is not None:
                    self.load_warnings.append(f"The SONG chunk ends before song {idx}; songs {idx}-{n_songs - 1} "
                                              "are not loaded.")
                whole = False
                break
            assert raw is not None   # size is 0 without it
            name_raw = raw[pos:pos + _SONG_NAME]
            count = struct.unpack_from('>H', raw, pos + _SONG_NAME)[0]
            pos += 46
            seq = DBMSequence(name=_decode_text(name_raw))
            seq._dbm_name = (name_raw, seq.name)
            if pos + 2 * count <= size:
                seq.order_list_raw = list(struct.unpack_from(f'>{count}H', raw, pos))
                pos += 2 * count
            else:
                self.load_warnings.append(f"Song {idx}'s orders run past the end of the SONG chunk; it has none.")
                whole = False
            end = seq.order_list_raw.index(_ORDER_END) if _ORDER_END in seq.order_list_raw else None
            seq.pattern_seq = [o for o in seq.order_list_raw[:end] if o != _ORDER_SKIP]
            sequences.append(seq)
        self._raw['no songs'] = not sequences       # the file stores none: an empty one is made up
        self.__dict__['sequences'] = sequences or [DBMSequence()]
        self.__dict__['_current_sequence'] = 0
        return whole and bool(sequences)

    def _read_instruments(self, raw: bytes | None, n_instruments: int) -> None:
        self.instruments = []
        if raw is None and n_instruments:
            self.load_warnings.append(f"The file has no INST chunk: its {n_instruments} instruments are empty.")
        for idx in range(n_instruments):
            record = raw[idx * _INST_SIZE:(idx + 1) * _INST_SIZE] if raw is not None else b''
            whole = len(record) == _INST_SIZE
            if raw is not None and not whole:
                self.load_warnings.append(f"Instrument {idx + 1} is cut short by the end of the INST chunk; "
                                          "it is empty.")
            inst = DBMInstrument()
            ref = 0
            if whole:
                ref, volume, rate, loop_start, loop_len, panning, flags = struct.unpack_from('>HHIIIhH', record, 30)
                inst.name = _decode_text(record[:_INST_NAME])
                inst.panning = panning
                smp = inst.sample
                smp.volume, smp.rate = volume, rate
                if loop_len and flags & (_LOOP_FORWARD | _LOOP_PINGPONG):
                    smp.loop_type = Sample.LOOP_PINGPONG if flags & _LOOP_PINGPONG else Sample.LOOP_FORWARD
                    smp.repeat_point, smp.repeat_len = loop_start, loop_len
                inst._dbm_raw = (record, inst._record_fields())
            inst.sample._dbm_ref = (self._bank_token, ref)
            self.instruments.append(inst)
        if raw is not None:
            self._raw['INST tail'] = raw[n_instruments * _INST_SIZE:]

    def _read_envelopes(self, raw: bytes | None, kind: str) -> bool:
        """Read a VENV or PENV chunk; return whether each of its records set an envelope (none was dropped)."""
        if raw is None:
            return False
        count = struct.unpack_from('>H', raw)[0] if len(raw) >= 2 else 0
        signed = kind == 'panning' and self._signed_panning()
        clean = len(raw) >= 2
        numbers = set()
        for idx in range(count):
            record = raw[2 + idx * _ENV_SIZE:2 + (idx + 1) * _ENV_SIZE]
            if len(record) < _ENV_SIZE:
                self.load_warnings.append(f"{kind.capitalize()} envelope {idx} is cut short by the end of its "
                                          "chunk; it is not loaded.")
                return False
            number, flags, segments, sustain, loop_start, loop_end, sustain2 = struct.unpack_from('>HBBBBBB', record)
            if not 1 <= number <= len(self.instruments) or number in numbers:
                clean = False                   # names no instrument, or one an earlier record set
            numbers.add(number)
            if not 1 <= number <= len(self.instruments):
                continue
            values = struct.unpack_from('>64h' if signed else '>64H', record, 8)
            ticks = struct.unpack_from('>64H', record, 8)
            env = DBMEnvelope()
            env.enabled = bool(flags & _ENV_ON)
            env.nodes = [(ticks[2 * i], values[2 * i + 1]) for i in range(min(segments, _ENV_POINTS - 1) + 1)]
            env.sustain, env.sustain_point = bool(flags & _ENV_SUSTAIN), sustain
            env.sustain2, env.sustain2_point = bool(flags & _ENV_SUSTAIN2), sustain2
            env.loop, env.loop_start, env.loop_end = bool(flags & _ENV_LOOP), loop_start, loop_end
            env._dbm_raw = (record, env._fields(), signed)
            setattr(self.instruments[number - 1], f"{kind}_envelope", env)
        return clean

    def _read_patterns(self, raw: bytes | None, n_patterns: int) -> None:
        self.patterns = []
        if raw is None:
            if n_patterns:
                self.load_warnings.append(f"The file has no PATT chunk: its {n_patterns} patterns are not loaded.")
            return
        pos = 0
        n_channels = self.n_channels
        for p_idx in range(n_patterns):
            header = raw[pos:pos + 6]
            if len(header) < 6:
                n_rows, size = 0, 0
            else:
                n_rows, size = struct.unpack('>HI', header)
            end = min(pos + 6 + size, len(raw))
            stored = raw[pos:end]
            whole = len(header) == 6 and pos + 6 + size <= len(raw)
            pos = end
            if not 1 <= n_rows <= _MAX_LOADED_ROWS:
                if len(header) < 6:
                    self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the PATT chunk; "
                                              "it is not played.")
                    stored = struct.pack('>HI', 0, 0)            # saved as an empty pattern of 0 rows
                else:
                    self.load_warnings.append(f"Pattern {p_idx} has {n_rows} rows (1-4096 play); it is not played.")
                    if not whole:
                        self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the PATT chunk.")
                        stored = struct.pack('>HI', n_rows, len(stored) - 6) + stored[6:]   # the size of what is left
                pat = self._new_pattern()
                pat._dbm_skipped = stored
                pat._dbm_index = p_idx
                self.patterns.append(pat)
                continue
            if not whole:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the PATT chunk.")
            cells = _read_pattern_cells(stored[6:], n_rows, n_channels)
            grid = {ch: {row: DBMNote(inst, period, effect, effect2)
                         for row, (period, inst, effect, effect2) in sorted(rows.items())
                         if (period, inst, effect, effect2) != _EMPTY_CELL}
                    for ch, rows in cells.items()}
            grid = {ch: rows for ch, rows in grid.items() if rows}
            pat = Pattern._from_cells(n_rows, n_channels, DBMNote, grid)
            if whole:
                keys = {ch: {row: _cell_key(note) for row, note in rows.items()} for ch, rows in grid.items()}
                pat._dbm_raw = (stored, n_rows, n_channels, keys)
            pat._dbm_index = p_idx
            self.patterns.append(pat)
        self._raw['PATT tail'] = raw[pos:] if pos <= len(raw) else b''

    def _read_bank(self, raw: bytes | None, n_samples: int) -> None:
        self._bank = []
        pos = 0
        size = len(raw) if raw is not None else 0
        padding = _Padding(size)
        missing = None
        for idx in range(n_samples):
            if pos + 8 > size:
                if missing is None:
                    missing = idx
                self._bank.append(_BankEntry(_EMPTY_BANK_ENTRY, 0, 0, b''))   # read as no data, saved as such
                pos = size
                continue
            assert raw is not None   # size is 0 without it
            flags, length = struct.unpack_from('>2I', raw, pos)
            width = 0 if not flags & 7 else 4 if flags & 4 else 2 if flags & 2 else 1
            start = pos + 8
            frames = _frames_to_load(length, size - start, width, padding) if width else 0
            data = raw[start:start + frames * width]
            end = start + length * width
            if width and end > size:
                if frames < length:
                    self.load_warnings.append(_cut_sample_text(f"Stored sample {idx + 1}", length, frames))
                else:
                    self.load_warnings.append(f"Stored sample {idx + 1} is cut short by the end of the file; "
                                              "the rest is silent.")
                pcm = _decode_bank_pcm(data, width, frames)[0]
                entry_raw = _encode_bank_entry(pcm, width != 1)      # saved as read
                self._bank.append(_BankEntry(entry_raw, 2 if width == 4 else width, frames, entry_raw[8:]))
                pos = size
                continue
            self._bank.append(_BankEntry(raw[pos:end], width, length if width else 0, data))
            pos = end
        if raw is not None:
            self._raw['SMPL tail'] = raw[pos:]
        if missing is not None:
            where = ("The file has no SMPL chunk" if raw is None
                     else f"The SMPL chunk ends before stored sample {missing + 1}")
            self.load_warnings.append(f"{where}: stored samples {missing + 1}-{n_samples} are empty.")
        used = set()
        for inst in self.instruments:
            ref = inst.sample._dbm_ref[1]
            used.add(ref)
            if 1 <= ref <= len(self._bank):
                entry = self._bank[ref - 1]
                smp = inst.sample
                smp.is_16bit = entry.width in (2, 4)
                if entry.width:
                    # Instruments naming one stored sample share its bytes; each decodes a waveform of its own,
                    # which counts against the load's budget (see _Padding).
                    padding.claim_stored(ref, entry.frames * (1 if entry.width == 1 else 2))
                    smp._pending = (_decode_bank_pcm, (entry.data, entry.width, entry.frames), entry.frames)
                else:
                    smp.waveform = array.array('b')
        self._bank_free = frozenset(idx for idx in range(len(self._bank)) if idx + 1 not in used)
