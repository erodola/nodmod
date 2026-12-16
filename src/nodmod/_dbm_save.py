"""DBMSong's writer: saves DigiBooster Pro modules (a mixin of :class:`~nodmod.DBMSong`)."""

from __future__ import annotations

import struct

from typing import cast, Mapping

from .song import _encode_latin1, _rebuild_order_list, Song
from .types import FileTarget, Pattern, Sample
from .dbmsong import (
    _cell_key, _DBMSongBase, _decode_bank_pcm, _effect_bytes, _EMPTY_CELL, _encode_bank_entry, _ENV_LOOP, _ENV_ON,
    _ENV_POINTS, _ENV_SUSTAIN, _ENV_SUSTAIN2, _INST_NAME, _is_int, _LOOP_FORWARD, _LOOP_PINGPONG, _MAGIC,
    _MAX_LOADED_ROWS, _NOTE_OFF, _ORDER, _ORDER_END, _ORDER_SKIP, _SONG_NAME, DBMInstrument, DBMNote, DBMSample,
    DBMSequence
)


class _DBMWriterMixin(_DBMSongBase):
    """DBMSong's saving methods; composed into :class:`~nodmod.DBMSong`."""

    # Saving ---------------------------------------------------------------------------

    def _chunk_state(self, tag: bytes, plan: tuple[list[bytes], list[int]] | None = None):
        """What a modelled chunk holds, compared with its state when loaded (to keep its stored bytes).

        ``plan`` is :meth:`_bank_plan`'s (worked out here if not given).
        """
        if tag == b'NAME':
            return self.songname
        if tag == b'SONG':
            return tuple((seq.name, tuple(self._sequence_orders(seq))) for seq in self.sequences)
        if tag in (b'VENV', b'PENV'):
            kind = 'volume_envelope' if tag == b'VENV' else 'panning_envelope'
            return tuple((idx, env._fields()) for idx, inst in enumerate(self.instruments, start=1)
                         if (env := getattr(inst, kind)) is not None)
        if tag == b'PATT':
            return len(self.patterns)
        if tag not in (b'INFO', b'INST', b'SMPL'):
            return None
        entries, refs = plan if plan is not None else self._bank_plan()
        if tag == b'INFO':
            return (len(self.instruments), len(entries), len(self.sequences), len(self.patterns), self.n_channels)
        if tag == b'INST':                      # each record names its stored sample
            return tuple((inst._record_fields(), ref) for inst, ref in zip(self.instruments, refs))
        return tuple(entries)                   # SMPL: each stored sample (data, or none), not just their count

    def _stores_no_songs(self) -> bool:
        """Whether the file read no song (an empty one was made up) and the songs are still just that one."""
        return bool(self._raw.get('no songs') and self._loaded_states is not None
                    and self._chunk_state(b'SONG') == self._loaded_states[b'SONG'])

    def _sequence_orders(self, seq: DBMSequence) -> list[int]:
        """The stored orders of ``seq`` for its ``pattern_seq``."""
        k = next((k for k, s in enumerate(self.sequences) if s is seq), None)
        self._check_saved_orders(_ORDER_SKIP - 1, orders=seq.pattern_seq, where='' if k is None else f"Song {k}: ")
        return _rebuild_order_list(seq.order_list_raw, seq.pattern_seq, _ORDER_SKIP, _ORDER_END)

    def _pattern_names_key(self) -> tuple:
        """Which loaded patterns are where, and whether each is skipped (see :meth:`_pattern_names`)."""
        return tuple((getattr(pat, '_dbm_index', None), self._skipped_bytes(pat) is not None)
                     for pat in self.patterns)

    def _pattern_names(self, payload: bytes) -> bytes | None:
        """The ``PNAM`` chunk to save (``payload``: as loaded), or None to drop it.

        ``PNAM`` holds an encoding byte, then one name (a length byte and its
        characters) for each pattern that is played (1-4096 rows), in pattern
        order: a pattern of 0 or more than 4096 rows takes none. The names are
        kept while the loaded patterns are where they were. A skipped pattern
        written into (so played) gets an empty name, so that the others keep
        theirs; bytes after the names are kept. Once patterns are added, removed
        or reordered, the names are dropped.
        """
        key, loaded = self._pattern_names_key(), self._pnam_key
        if key == loaded:
            return payload
        if loaded is None or not payload or [idx for idx, _ in key] != [idx for idx, _ in loaded]:
            return None
        names, pos = [], 1
        for _, skipped in loaded:
            if skipped or pos == len(payload):
                continue                        # no name; or none left (players read an empty one)
            end = pos + 1 + payload[pos]
            if end > len(payload):
                return None                     # a name cut short
            names.append(payload[pos:end])
            pos = end
        found = iter(names)
        out = bytearray(payload[:1])
        for (_, was), (_, now) in zip(loaded, key):
            name = b'\x00' if was else next(found, b'')
            if not now:                         # a skipped pattern takes no name
                out += name
        return bytes(out + payload[pos:])

    def _bank_plan(self) -> tuple[list[bytes], list[int]]:
        """The stored samples to save and each instrument's reference to them (1-based; 0: none).

        An instrument whose data is unchanged keeps its reference; a changed one
        rewrites its stored sample if no other instrument uses it, else adds one;
        stored samples no instrument uses any more are dropped (those unused when
        loaded are kept), and the references renumbered.
        """
        bank = self._bank
        n = len(bank)
        plan: list[tuple[str, int]] = []
        for inst in self.instruments:
            smp = inst.sample
            token, ref = getattr(smp, '_dbm_ref', (None, 0))
            if token is self._bank_token and self._pcm_unchanged(smp, ref):
                plan.append(('kept', ref))
            else:
                plan.append(('changed', ref if token is self._bank_token else 0))
        kept = {ref for kind, ref in plan if kind == 'kept' and 1 <= ref <= n}
        rewritten: dict[int, bytes] = {}
        added: list[bytes] = []
        for idx, (kind, ref) in enumerate(plan):
            if kind == 'kept':
                continue
            smp = self.instruments[idx].sample
            if not len(smp.waveform):
                plan[idx] = ('none', 0)
                continue
            entry = _encode_bank_entry(smp.waveform, smp.waveform.typecode == 'h')
            if 1 <= ref <= n and ref not in kept and ref - 1 not in rewritten:
                rewritten[ref - 1] = entry
                plan[idx] = ('kept', ref)
            else:
                added.append(entry)
                plan[idx] = ('added', len(added))
        survivors = [j for j in range(n) if j in self._bank_free or j + 1 in kept or j in rewritten]
        renumber = {j + 1: k + 1 for k, j in enumerate(survivors)}
        entries = [rewritten.get(j, bank[j].raw) for j in survivors] + added
        refs = []
        for kind, ref in plan:
            if kind == 'added':
                refs.append(len(survivors) + ref)
            elif kind == 'none':
                refs.append(0)
            elif 1 <= ref <= n:
                refs.append(renumber[ref])
            else:
                refs.append(ref if ref > len(entries) else 0)   # no data: kept while it names nothing
        return entries, refs

    def _pcm_unchanged(self, smp: DBMSample, ref: int) -> bool:
        """Whether ``smp`` still holds the data of stored sample ``ref`` (none if ``ref`` names none)."""
        if not 1 <= ref <= len(self._bank):
            return smp._frame_count() == 0
        entry = self._bank[ref - 1]
        pending = smp.__dict__.get('_pending')
        if pending is not None:
            return pending[1][0] is entry.data and pending[1][1:] == (entry.width, entry.frames)
        wave = smp.waveform
        if entry.width == 0:
            return len(wave) == 0
        wide = entry.width in (2, 4)
        return (wave.typecode == ('h' if wide else 'b') and len(wave) == entry.frames
                and wave == _decode_bank_pcm(entry.data, entry.width, entry.frames)[0])

    def _stored_pattern(self, pat: Pattern) -> bytes | None:
        """A pattern's stored bytes (rows, size and data) while its cells are unchanged, else None."""
        stored = getattr(pat, '_dbm_raw', None)
        if stored is None:
            return None
        raw, n_rows, n_channels, keys = stored
        if not _is_int(pat.n_rows) or (pat.n_rows, pat.n_channels, self.n_channels) != (n_rows, n_channels, n_channels):
            return None
        cells = cast('Mapping[int, Mapping[int, DBMNote]] | None', pat._stored_cells())   # DBM cells
        if cells is not None:
            current = {ch: {row: _cell_key(note) for row, note in rows.items()} for ch, rows in cells.items()}
        else:
            current = {}
            for ch, column in enumerate(cast('list[list[DBMNote]]', pat.data)):
                rows = {row: key for row, note in enumerate(column) if (key := _cell_key(note)) != _EMPTY_CELL}
                if rows:
                    current[ch] = rows
        return raw if current == keys else None

    def _encode_rows(self, pat: Pattern, p_idx: int | None) -> bytes:
        out = bytearray()
        for row in range(pat.n_rows):
            for ch in range(pat.n_channels):
                cell = pat.data[ch][row]
                inst = cell.instrument_idx
                if inst or type(inst) is not int:
                    self._check_cell_instrument(inst)    # an int: False or 0.0 is refused as True is, on an empty cell too
                if cell.is_empty():
                    continue
                where = f"Pattern {p_idx}, row {row}, channel {ch}"
                flags, body = 0, bytearray()
                if cell.period:
                    flags |= 0x01
                    body.append(self._encode_note(cell.period, where))
                if inst:
                    flags |= 0x02
                    body.append(inst)
                for text, bits in ((cell.effect, (0x04, 0x08)), (cell.effect2, (0x10, 0x20))):
                    command, param = self._encode_effect(text, where)
                    if command:
                        flags |= bits[0]
                        body.append(command)
                    if param:
                        flags |= bits[1]
                        body.append(param)
                if flags:
                    out += bytes([ch + 1, flags]) + body
            out.append(0)
        return bytes(out)

    def _encode_note(self, period: str, where: str) -> int:
        if period == 'off':
            return _NOTE_OFF
        try:
            number = Song._note_number(self._canonical_note(period))
        except ValueError:
            raise ValueError(f"{where}: invalid DBM note {period!r} (expected C#1 to B-9 or 'off').") from None
        octave, semitone = divmod(number, 12)
        return (octave - 1) << 4 | semitone

    def _encode_effect(self, text: str, where: str) -> tuple[int, int]:
        if not text:
            return 0, 0
        try:
            return _effect_bytes(self._canonical_effect(text))
        except ValueError:
            raise ValueError(f"{where}: invalid DBM effect {text!r}.") from None

    def _encode_pattern(self, pat: Pattern, p_idx: int) -> bytes:
        skipped = self._skipped_bytes(pat)
        if skipped is not None:
            return skipped
        stored = self._stored_pattern(pat)
        if stored is not None:
            return stored
        n_rows = pat.n_rows
        if isinstance(n_rows, bool) or not isinstance(n_rows, int) or not self.MIN_ROWS <= n_rows <= _MAX_LOADED_ROWS:
            # New patterns have up to 1024 rows; loaded ones of up to 4096 play, and are saved with their rows.
            raise ValueError(f"Pattern {p_idx} has {n_rows!r} rows (DBM: {self.MIN_ROWS}-{_MAX_LOADED_ROWS}).")
        rows = self._encode_rows(pat, p_idx)
        return struct.pack('>HI', pat.n_rows, len(rows)) + rows

    def _check_instruments(self) -> None:
        """Raise ValueError for an instrument value or envelope point the file cannot store.

        Checked before any stored bytes are reused, as those are kept while the
        values compare equal, and ``True == 1``, ``1.0 == 1``.
        """
        for idx, inst in enumerate(self.instruments, start=1):
            smp = inst.sample
            for what, value, lo, hi in (("volume", smp.volume, 0, 0xFFFF), ("rate", smp.rate, 0, 0xFFFFFFFF),
                                        ("panning", inst.panning, -0x8000, 0x7FFF),
                                        ("loop start", smp.repeat_point, 0, 0xFFFFFFFF),
                                        ("loop length", smp.repeat_len, 0, 0xFFFFFFFF)):
                if not _is_int(value) or not lo <= value <= hi:
                    raise ValueError(f"Instrument {idx}: invalid {what} {value!r}.")
            for kind in ('volume', 'panning'):
                env = getattr(inst, f"{kind}_envelope")
                if env is None:
                    continue
                if not 1 <= len(env.nodes) <= _ENV_POINTS:
                    raise ValueError(f"Instrument {idx}'s {kind} envelope has {len(env.nodes)} points (DBM: 1-32).")
                signed = kind == 'panning' and self._signed_panning()
                low, high = (-0x8000, 0x7FFF) if signed else (0, 0xFFFF)   # the stored range
                for tick, value in env.nodes:
                    if not _is_int(tick) or not _is_int(value) or not 0 <= tick <= 0xFFFF or not low <= value <= high:
                        raise ValueError(f"Instrument {idx}'s {kind} envelope point ({tick!r}, {value!r}) is out "
                                         "of range.")
                for what, value in (("sustain point", env.sustain_point), ("second sustain point", env.sustain2_point),
                                    ("loop start", env.loop_start), ("loop end", env.loop_end)):
                    if not _is_int(value) or not 0 <= value <= 255:
                        raise ValueError(f"Instrument {idx}'s {kind} envelope {what} {value!r} is out of range.")

    def _encode_instrument(self, inst: DBMInstrument, ref: int, idx: int) -> bytes:
        """An instrument's record (its values checked by :meth:`_check_instruments`)."""
        stored = getattr(inst, '_dbm_raw', None)
        if stored is not None and stored[1] == inst._record_fields():
            return stored[0][:30] + struct.pack('>H', ref) + stored[0][32:]
        smp = inst.sample
        flags = 0
        if smp.loop_type != Sample.LOOP_NONE and smp.repeat_len > 0:
            flags = _LOOP_PINGPONG if smp.loop_type == Sample.LOOP_PINGPONG else _LOOP_FORWARD
        loop = (smp.repeat_point, smp.repeat_len) if flags else (0, 0)
        self._check_text(inst.name, _INST_NAME, f"Instrument {idx}: name")
        name = _encode_latin1(inst.name, 'Instrument name').ljust(_INST_NAME, b'\x00')
        return name + struct.pack('>HHIIIhH', ref, smp.volume, smp.rate, *loop, inst.panning, flags)

    def _encode_envelopes(self, kind: str) -> bytes:
        """The VENV or PENV chunk (its values checked by :meth:`_check_instruments`)."""
        tag = b'VENV' if kind == 'volume' else b'PENV'
        stored = self._raw.get(tag)
        state = self._chunk_state(tag)
        signed = kind == 'panning' and self._signed_panning()
        if stored is not None and stored[1] == state and (kind == 'volume' or signed == self._raw['signed panning']):
            return stored[0]                    # (panning values: while they read the same way as when loaded)
        records = []
        for idx, inst in enumerate(self.instruments, start=1):
            env = getattr(inst, f"{kind}_envelope")
            if env is None:
                continue
            raw = getattr(env, '_dbm_raw', None)
            if raw is not None and raw[1:] == (env._fields(), signed):   # stored values read the same way
                records.append(struct.pack('>H', idx) + raw[0][2:])
                continue
            flags = ((_ENV_ON if env.enabled else 0) | (_ENV_SUSTAIN if env.sustain else 0)
                     | (_ENV_LOOP if env.loop else 0) | (_ENV_SUSTAIN2 if env.sustain2 else 0))
            points = []
            for tick, value in env.nodes:
                points += [tick, value & 0xFFFF]
            points += [0] * (2 * _ENV_POINTS - len(points))
            records.append(struct.pack('>HBBBBBB64H', idx, flags, len(env.nodes) - 1, env.sustain_point,
                                       env.loop_start, env.loop_end, env.sustain2_point, *points))
        return struct.pack('>H', len(records)) + b''.join(records)

    def _encode_songs(self) -> bytes:
        stored = self._raw.get(b'SONG')
        if stored is not None and stored[1] == self._chunk_state(b'SONG'):
            return stored[0]
        out = bytearray()
        for idx, seq in enumerate(self.sequences):
            orders = self._sequence_orders(seq)
            if len(orders) > 0xFFFF:
                raise ValueError(f"Song {idx} has {len(orders)} orders (DBM: at most 65535).")
            name = getattr(seq, '_dbm_name', None)
            if name is not None and name[1] == seq.name:
                out += name[0]
            else:
                self._check_sequence_name(seq.name)
                out += _encode_latin1(seq.name, 'Sequence name')[:_SONG_NAME].ljust(_SONG_NAME, b'\x00')
            out += struct.pack(f'>H{len(orders)}H', len(orders), *orders)
        return bytes(out)

    def _encode_chunk(self, tag: bytes, plan: tuple[list[bytes], list[int]]) -> bytes | None:
        """A modelled chunk's bytes, or None to leave it out."""
        stored = self._raw.get(tag)
        if tag == b'NAME':
            if stored is not None and stored[1] == self.songname:
                return stored[0]
            self._check_text(self.songname, _SONG_NAME, 'Song name')
            return _encode_latin1(self.songname, 'Song name')[:_SONG_NAME].ljust(_SONG_NAME, b'\x00')
        if tag == b'INFO':
            # A file that read no song stores none while the empty one made up for it is unchanged (its SONG
            # chunk, if any, is kept as stored), and a file without a PATT chunk none while no pattern is added:
            # a new INFO counts none, and the stored counts are kept, those that read as none included.
            no_songs = self._stores_no_songs()
            no_patterns = not self.patterns and b'PATT' not in self._layout
            values = (len(self.instruments), len(plan[0]), 0 if no_songs else len(self.sequences),
                      len(self.patterns), self.n_channels)
            if stored is not None and all(old == new or (idx == 2 and no_songs) or (idx == 3 and no_patterns)
                                          for idx, (old, new) in enumerate(zip(stored[1], values))):
                return stored[0]
            return struct.pack('>5H', *values)
        if tag == b'SONG':
            return self._encode_songs()
        if tag == b'INST':
            body = b''.join(self._encode_instrument(inst, ref, idx)
                            for idx, (inst, ref) in enumerate(zip(self.instruments, plan[1]), start=1))
            return body + self._raw.get('INST tail', b'')
        if tag in (b'VENV', b'PENV'):
            return self._encode_envelopes('volume' if tag == b'VENV' else 'panning')
        if tag == b'PATT':
            return (b''.join(self._encode_pattern(pat, idx) for idx, pat in enumerate(self.patterns))
                    + self._raw.get('PATT tail', b''))
        if tag == b'SMPL':
            return b''.join(plan[0]) + self._raw.get('SMPL tail', b'')
        if tag == b'DSPE':
            if self._dspe is None:
                return None
            mask, rest = self._dspe
            out = struct.pack('>H', len(mask)) + bytes(mask) + rest
            return out
        return None

    def _wanted(self, tag: bytes, plan: tuple[list[bytes], list[int]]) -> bool:
        """Whether a modelled chunk the layout lacks is added on save (``plan``: :meth:`_bank_plan`'s)."""
        if tag in (b'PNAM', b'DSPE'):
            return False
        if self._loaded_states is None:     # a new song
            if tag in (b'VENV', b'PENV'):
                return bool(self._chunk_state(tag))
            return True
        return self._chunk_state(tag, plan) != self._loaded_states.get(tag)

    def _build_file(self) -> bytes:
        version = self.version
        if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version <= 0x3FF:
            raise ValueError(f"Invalid DBM version {version!r} (expected 0x0000-0x03FF: DigiBooster Pro 0-3).")
        if not 1 <= self.n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {self.n_channels} (DBM supports 1-{self.MAX_CHANNELS}).")
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"DBM files hold at most {self.MAX_INSTRUMENTS} instruments.")
        if len(self.patterns) > 0xFFFF:
            raise ValueError(f"DBM files hold at most 65535 patterns (got {len(self.patterns)}).")
        plan = self._bank_plan()
        if len(plan[0]) > 0xFFFF:
            raise ValueError(f"DBM files hold at most 65535 stored samples (this song would store {len(plan[0])}).")
        if len(self.sequences) > 0xFFFF:
            raise ValueError(f"DBM files hold at most 65535 songs (got {len(self.sequences)}).")
        self._check_instruments()
        layout = list(self._layout)
        present = {entry for entry in layout if isinstance(entry, bytes)}
        for tag in _ORDER:
            if tag in present or not self._wanted(tag, plan):
                continue
            later = [i for i, entry in enumerate(layout) if isinstance(entry, bytes)
                     and _ORDER.index(entry) > _ORDER.index(tag)]
            layout.insert(later[0] if later else len(layout), tag)
        out = bytearray(_MAGIC + bytes([self.version >> 8 & 0xFF, self.version & 0xFF]) + self._reserved)
        for entry in layout:
            if isinstance(entry, tuple):
                tag, length, payload = entry
                if tag == b'PNAM':
                    names = self._pattern_names(payload)
                    if names is None:
                        continue                # the names no longer match the patterns
                    payload, length = names, len(names)
                out += tag + struct.pack('>I', length) + payload
                continue
            payload = self._encode_chunk(entry, plan)
            if payload is None:
                continue
            out += entry + struct.pack('>I', len(payload)) + payload
        return bytes(out + self._trailer)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a DigiBooster Pro module.

        :param validate_samples: Refuse (ValueError) a sample whose loop runs past its end.

        ``fname`` is a path or a writable binary file object (see also :meth:`to_bytes`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)
