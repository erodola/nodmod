"""AMSSong's writer: saves Extreme's Tracker and Velvet Studio modules (a mixin of :class:`~nodmod.AMSSong`)."""

from __future__ import annotations

import functools
import struct
import warnings

from typing import TYPE_CHECKING, Any, cast

from ._pcm_codec import le_pcm_bytes
from .song import _check_field, _user_stacklevel, Song
from .types import FileTarget, Pattern, Sample
from .amssong import (
    _AMSSongBase, _cell_key, _decode_stored, _decode_text, _DESCRIPTION_WIDTH, _EMPTY_CELL, _ENV_KINDS, _MAP_NOTES,
    _message_lines, _Stored, _StoredPattern, _V1_MAGIC, _V1_SAMPLE_HEADER, _V2_MAGIC, _V2_SAMPLE_HEADER,
    _VOLUME_COMMAND, AMSEnvelope, AMSInstrument, AMSNote, AMSSample
)

if TYPE_CHECKING:
    from .amssong import AMSSong


class _AMSWriterMixin(_AMSSongBase):
    """AMSSong's saving methods; composed into :class:`~nodmod.AMSSong`."""

    # Saving ---------------------------------------------------------------------------

    def _valid_stored(self, pat: Pattern) -> _StoredPattern | None:
        """The pattern's stored form, if it came from this song's file and still has its shape."""
        stored = getattr(pat, '_ams_stored', None)
        if stored is None or stored.token is not self._token or stored.n_rows != pat.n_rows:
            return None
        if self._v1 and stored.n_channels != self.n_channels:
            return None
        return stored

    def _put_text(self, stored: bytes | None, text: str, what: str) -> bytes:
        """A length-prefixed text field: the stored one while it still reads as ``text``.

        Editing keeps each text within its tracker's limit; a longer one loaded from a
        file is saved as it is (the field holds up to 255 characters).
        """
        if stored is not None and _decode_text(stored[1:]) == text:
            return stored
        raw = text.encode('latin-1', errors='replace')
        if raw.count(b'?') > text.count('?'):
            warnings.warn(f"{what} {text!r} has characters AMS files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if len(raw) > 255:
            raise ValueError(f"{what} {text!r} is longer than 255 characters.")
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        return bytes([len(raw)]) + raw

    def _encode_message(self, major: int) -> bytes:
        """The song message as stored: Extreme's Tracker's runs of spaces, or Velvet Studio's header and RLE."""
        stored = self._stored.get('description')
        if stored is not None and stored[1] == self.message:
            return stored[0]
        width = _DESCRIPTION_WIDTH[major]
        text = ''.join(line.ljust(width) for line in _message_lines(self.message, width))
        raw = text.encode('latin-1', errors='replace')
        if raw.count(b'?') > text.count('?'):
            warnings.warn("The song message has characters AMS files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        out = bytearray()
        i = 0
        while i < len(raw):
            byte = raw[i]
            run = 1
            limit = 0x7F if major == 1 else 0xFF
            while i + run < len(raw) and raw[i + run] == byte and run < limit:
                run += 1
            if major == 1:
                if byte == 0x20 and run >= 2:
                    out.append(0x80 | run)
                else:
                    out += bytes([byte]) * run
            elif run >= 4 or byte == 0xFF:
                out += bytes([0xFF, byte, run])
            else:
                out += bytes([byte]) * run
            i += run
        if major == 1:
            return bytes(out)
        if not out:
            out, raw = bytearray(b'\xff\x20\x4a'), b' ' * 74
        head = stored[0][8:11] if stored is not None and len(stored[0]) >= 11 else b'\x01\x00\x01'
        return struct.pack('<II', 11 + len(out), len(raw)) + head + bytes(out)

    @staticmethod
    @functools.lru_cache(maxsize=256)
    def _note_byte(period: str, v1: bool) -> int:
        if not period:
            return 0
        if period == 'off':
            return 1
        index = Song._note_number(period)
        return index - 12 if v1 else index + 2

    def _encode_cell(self, note: AMSNote, v1: bool) -> tuple[int, bytes, int] | None:
        """A cell's ``(flags bits, stored bytes, commands)`` as nodmod writes it, or None if it is empty."""
        has_note = bool(note.period or note.instrument_idx)
        if has_note and note.volume < 0 and not (note.effect or note.effect2 or note.effect3 or note.effect4):
            return 0, bytes([self._note_byte(note.period, v1), note.instrument_idx]), 0
        commands = self._note_commands(note)
        if not has_note and not commands:
            return None
        return self._cell_bytes(self._note_byte(note.period, v1) if has_note else None, note.instrument_idx,
                                commands)

    @staticmethod
    def _cell_bytes(note_byte: int | None, instrument: int, commands) -> tuple[int, bytes, int]:
        body = bytearray()
        if note_byte is not None:
            body += bytes([note_byte | (0x80 if commands else 0), instrument])
        last = len(commands) - 1
        for i, (code, param) in enumerate(commands):
            more = 0x80 if i < last else 0
            if code == _VOLUME_COMMAND:
                body.append(0x40 | param | more)
            else:
                body += bytes([code | more, param])
        return (0 if note_byte is not None else 0x40), bytes(body), len(commands)

    def _pattern_rows(self, pat: Pattern) -> tuple[bytes, int, int]:
        """A pattern's stored rows, the channels its cells use and the most commands a cell has."""
        v1 = self._v1
        stored = self._valid_stored(pat)
        if stored is not None and (notes := pat._stored_cells()) is not None:
            return stored.data, max(notes, default=-1) + 1, stored.most
        rows: list[list[tuple[int, int, bytes]]] = [[] for _ in range(pat.n_rows)]
        used = most = 0
        for ch, column in enumerate(cast('list[list[AMSNote]]', pat.data)):   # AMS cells
            for row, note in enumerate(column):
                key = _cell_key(note)
                entry = stored.cells.get((ch, row)) if stored is not None else None
                if entry is not None and entry[0] == key:
                    _, note_byte, instrument, commands, chunks = entry
                    if len(chunks) == 1:
                        bits, body = chunks[0]
                    else:
                        bits, body, _ = self._cell_bytes(note_byte, instrument, commands)
                    count = len(commands)
                else:
                    if key == _EMPTY_CELL:
                        continue
                    if v1 and note.period not in ('', 'off') and not 24 <= Song._note_number(note.period) < 120:
                        raise ValueError(f"Note {note.period} is outside Extreme's Tracker's range (C-2 to B-9).")
                    encoded = self._encode_cell(note, v1)
                    if encoded is None:
                        continue
                    bits, body, count = encoded
                rows[row].append((ch, bits, body))
                used = max(used, ch + 1)
                most = max(most, count)
        out = bytearray()
        for cells in rows:
            if not cells:
                out.append(0xFF)
                continue
            cells.sort(key=lambda item: item[0])
            last = len(cells) - 1
            for i, (ch, bits, body) in enumerate(cells):
                out.append(ch | bits | (0x80 if i == last else 0))
                out += body
        return bytes(out), used, most

    def _kept_data(self, smp: AMSSample) -> _Stored | None:
        """The sample's stored data, if it is still the sample's data."""
        token, ref = getattr(smp, '_ams_ref', (None, None))
        if token is not self._token or ref is None:
            return None
        pending = smp.__dict__.get('_pending')
        if pending is not None:
            return ref if pending[1][0] is ref else None
        wave = smp.waveform
        if wave.typecode != ('h' if ref.wide else 'b') or len(wave) != ref.frames:
            return None
        return ref if wave == _decode_stored(ref)[0] else None

    def _sample_plan(self) -> tuple[dict[int, tuple], list[int]]:
        """Each sample's ``(data or None, length field, pack bits, 16-bit)`` by ``id``, and each instrument's shadow
        number (0: it stores its own data)."""
        plan: dict[int, tuple] = {}
        kept: dict[int, _Stored | None] = {}
        shadows = [0] * len(self.instruments)
        loaded_shadow = [getattr(inst, '_ams_shadow', (None, 0))[0] is self._token and bool(inst.samples)
                         for inst in self.instruments]

        def own(smp: AMSSample) -> tuple:
            return self._own_data(smp, kept[id(smp)])

        for smp in self._all_samples():
            kept[id(smp)] = self._kept_data(smp)
        for idx, inst in enumerate(self.instruments):
            if not loaded_shadow[idx]:
                for smp in inst.samples:
                    plan[id(smp)] = own(smp)
        for idx, inst in enumerate(self.instruments):
            if not loaded_shadow[idx]:
                continue
            original = inst._ams_shadow[1]
            order = ([original - 1] if 0 < original <= len(self.instruments) else []) + \
                [i for i in range(len(self.instruments)) if i != original - 1]
            for src in order:
                if loaded_shadow[src] or src == idx:
                    continue
                source = self.instruments[src]
                if len(source.samples) < len(inst.samples):
                    continue
                if all(self._shares_data(smp, source.samples[k], kept) for k, smp in enumerate(inst.samples)):
                    shadows[idx] = src + 1
                    break
            for smp in inst.samples:
                if shadows[idx]:
                    header = getattr(smp, '_ams_header', None)
                    ref = kept[id(smp)]
                    if header is not None and header[0] is self._token:
                        length, pack = header[3], header[4]
                    else:
                        length, pack = (ref.length, ref.pack_bits) if ref is not None else (0, 0)
                    plan[id(smp)] = (None, length, pack, ref.wide if ref is not None else bool(smp.is_16bit))
                else:
                    plan[id(smp)] = own(smp)
        return plan, shadows

    def _own_data(self, smp: AMSSample, ref: _Stored | None) -> tuple:
        """``(data, length field, pack bits, 16-bit)`` a sample stores (an empty one keeps its stored pack bits).

        Data the file cut short is saved whole (unpacked, as loaded), so that it does not claim the bytes after it.
        """
        if ref is not None and ref.whole:
            return ref.data, ref.length, ref.pack_bits, ref.wide
        wave = smp.waveform
        wide = wave.typecode == 'h' if len(wave) else bool(smp.is_16bit)
        header = getattr(smp, '_ams_header', None)
        pack = header[4] if not len(wave) and header is not None and header[0] is self._token and not header[3] else 0
        return le_pcm_bytes(wave), len(wave), pack, wide

    def _shares_data(self, smp: AMSSample, source: AMSSample, kept: dict) -> bool:
        mine, theirs = kept[id(smp)], kept[id(source)]
        if mine is not None:
            return mine is theirs
        return (theirs is None and getattr(smp, '_ams_ref', (None,))[0] is self._token
                and not smp._frame_count() and not source._frame_count())

    def _encode_envelope(self, env: AMSEnvelope) -> bytes:
        nodes = env.nodes[:self.MAX_ENVELOPE_POINTS]
        curves = list(env.curves) + [0] * (len(nodes) - len(env.curves))
        out = bytearray([env.speed & 0xFF, env.sustain_point & 0xFF, env.loop_start & 0xFF, env.loop_end & 0xFF,
                         len(nodes)])
        previous = 0
        for i, (tick, value) in enumerate(nodes):
            delta = tick if i == 0 else tick - previous
            previous = tick
            if not 0 <= delta <= 511:
                raise ValueError(f"Envelope points are at most 511 ticks apart (got {delta}).")
            out += bytes([delta & 0xFF, (delta >> 8) | (curves[i] & 3) << 1, value & 0xFF])
        return bytes(out)

    def _encode_instrument(self, inst: AMSInstrument, shadow: int, number: int) -> bytes:
        """An instrument record, from its name to its envelope flags (its samples' headers follow)."""
        raw: Any = getattr(inst, '_ams_raw', None)   # (token, record, fields, shadow at, high bytes) as loaded
        mine = raw is not None and raw[0] is self._token
        if mine and raw[2] == inst._record_fields():
            record = bytearray(raw[1])
            if raw[3] is not None:
                record[raw[3]] = shadow
            return bytes(record)
        old_name = raw[1][:1 + raw[1][0]] if mine else None
        out = bytearray(self._put_text(old_name, inst.name, 'Instrument name'))
        if len(inst.samples) > self.MAX_SAMPLES_PER_INSTRUMENT:
            raise ValueError(f"Instrument {number} has {len(inst.samples)} samples (AMS: at most 16).")
        out.append(len(inst.samples))
        if not inst.samples:
            return bytes(out)
        sample_map = list(inst.sample_map) + [0] * (_MAP_NOTES - len(inst.sample_map))
        if any(not 0 <= value <= 255 for value in sample_map):
            raise ValueError(f"Instrument {number}'s note map has values outside 0-255.")
        if self.version & 0xFF == 0:
            if any(sample_map[:12]) or any(sample_map[108:]):
                raise ValueError(f"Instrument {number}'s note map names samples below C-1 or above B-8; Velvet "
                                 "Studio 2.00 files map C-1 to B-8 only.")
            out += bytes(sample_map[12:108])
        else:
            out += bytes(sample_map[:_MAP_NOTES])
        flags = 0
        for k, kind in enumerate(_ENV_KINDS):
            env = getattr(inst, f"{kind}_envelope")
            out += self._encode_envelope(env)
            flags |= ((1 if env.loop else 0) | (2 if env.sustain else 0) | (4 if env.enabled else 0)) << (3 * k)
            flags |= (1 << (9 + k)) if env.break_loop else 0
        high_vib, high_flags = raw[4] if mine else (0, 0)
        out.append(shadow)
        out += struct.pack('<HH', (inst.fadeout & 0xFFF) | (inst.vibrato_amplify & 3) << 12 | high_vib,
                           flags | high_flags)
        return bytes(out)

    def _encode_sample_header(self, smp: AMSSample, length: int, pack: int, wide: bool, v1: bool,
                              where: str = 'Sample') -> bytes:
        """A sample's name and header (Extreme's Tracker: the header, then the name, stored apart);
        ``where`` names the sample in errors."""
        size = _V1_SAMPLE_HEADER if v1 else _V2_SAMPLE_HEADER
        header: Any = getattr(smp, '_ams_header', None)   # (token, header, fields, length, pack) as loaded
        mine = header is not None and header[0] is self._token
        if mine and header[2] == smp._header_fields() and header[3] == length and header[4] == pack:
            return header[1]
        old_name = header[1][:1 + header[1][0]] if mine else None
        base = bytearray(header[1][1 + header[1][0]:] if mine else bytes(size))
        name = self._put_text(old_name, smp.name, 'Sample name')
        looped = smp.loop_type != Sample.LOOP_NONE and smp.repeat_len > 0
        if looped:
            start, end = smp.repeat_point, smp.repeat_point + smp.repeat_len
            _check_field(f"{where} loop start", start, 0, 0xFFFFFFFF)
            _check_field(f"{where} loop end", end, 0, 0xFFFFFFFF)
        elif mine and (v1 and not struct.unpack_from('<I', base, 4)[0] < struct.unpack_from('<I', base, 8)[0]
                       or not v1 and not base[19] & 0x08):
            start, end = struct.unpack_from('<II', base, 4)
        else:
            start = end = 0
        for what, value, hi in (("volume", smp.volume, 127), ("panning", smp.panning, 15),
                                ("finetune", smp.finetune, 15), ("rate", smp.rate, 0xFFFF)):
            if not 0 <= value <= hi:
                raise ValueError(f"{where} ({smp.name!r}): invalid {what} {value} (expected 0-{hi}).")
        struct.pack_into('<III', base, 0, length, start, end)
        if v1:
            base[12] = smp.panning << 4 | smp.finetune
            struct.pack_into('<H', base, 13, smp.rate)
            base[15] = smp.volume
            wide_bits = base[16] & 0x84 if base[16] & 0x84 and wide else (0x04 if wide else 0)
            base[16] = (base[16] & ~0x87 & 0xFF) | wide_bits | pack
        else:
            self._check_range(f"{where} sampled rate", smp.sampled_rate, 0, 0xFFFF)
            self._check_range(f"{where} relative note", smp.relative_note, -128, 127)
            struct.pack_into('<HBHbB', base, 12, smp.sampled_rate, smp.panning << 4 | smp.finetune, smp.rate,
                             smp.relative_note, smp.volume)
            flags = base[19] & ~0x5F & 0xFF
            flags |= pack | (0x04 if wide else 0) | (0x40 if smp.reverse else 0)
            if looped:
                flags |= 0x08 | (0x10 if smp.loop_type == Sample.LOOP_PINGPONG else 0)
            base[19] = flags
        return name + bytes(base)

    def _check_v1(self) -> None:
        """Refuse what an Extreme's Tracker 1.x file cannot hold."""
        if len(self.instruments) > 255:
            raise ValueError("Extreme's Tracker files hold at most 255 samples.")
        for number, inst in enumerate(self.instruments, start=1):
            if not inst._is_plain():
                raise ValueError(f"Instrument {number} has settings Extreme's Tracker 1.x files cannot store (a "
                                 "name, several samples, a note map, envelopes, a fade-out or a vibrato "
                                 "amplification); they have one sample per number.")
            for smp in inst.samples:
                self._check_v1_sample(smp, f"Instrument {number}'s sample")
        if self.artist:
            raise ValueError("Extreme's Tracker 1.x files have no composer name.")
        if self.initial_speed != 6 or self.initial_tempo != 125:
            raise ValueError("Extreme's Tracker 1.x files start at speed 6 and 125 BPM.")
        if self.linear_slides:
            raise ValueError("Extreme's Tracker 1.x files have no linear slides.")
        if any(pat.n_rows != 64 for pat in self.patterns):
            raise ValueError("Extreme's Tracker 1.x patterns have 64 rows.")
        if any(ord(c) >= 0x80 for c in self.message):
            raise ValueError("Extreme's Tracker 1.x messages hold ASCII characters only.")

    def _converted(self) -> 'AMSSong':
        """A copy that keeps no stored headers or rows (it keeps stored sample data), to save as another version."""
        song = self.copy()
        song._stored = {}
        song._loaded_version = song.version
        for pat in song.patterns:
            pat.__dict__.pop('_ams_stored', None)
        for inst in song.instruments:
            inst.__dict__.pop('_ams_raw', None)
            for smp in inst.samples:
                smp.__dict__.pop('_ams_header', None)
        return song  # type: ignore[return-value]  # (self, so song, is an AMSSong)

    def _build_file(self) -> bytes:
        if not 1 <= self.n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {self.n_channels} (AMS supports 1-{self.MAX_CHANNELS}).")
        if self.version >> 8 not in (1, 2) or (self.version >> 8 == 2 and self.version & 0xFF > 2):
            raise ValueError(f"Invalid AMS format version {self.version:#x} (expected 0x1xx for Extreme's Tracker, "
                             "0x200-0x202 for Velvet Studio).")
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"AMS files hold at most {self.MAX_INSTRUMENTS} instruments.")
        if not self.patterns or len(self.patterns) > 0xFFFF:
            raise ValueError("AMS files hold 1 to 65535 patterns.")
        if len(self.pattern_seq) > 0xFFFF:
            raise ValueError(f"AMS order lists hold at most 65535 orders ({len(self.pattern_seq)} given).")
        self._check_saved_orders(0xFFFF)
        if self._v1:
            self._check_v1()
        else:
            self._check_range("speed", self.initial_speed, 1, 255)
            self._check_tempo(self.initial_tempo)
        if self._loaded_version is not None and self.version != self._loaded_version:
            return self._converted()._build_file()
        self._non_ascii = False
        data = self._build_v1() if self._v1 else self._build_v2()
        if self._non_ascii:
            warnings.warn("Velvet Studio and Extreme's Tracker show text in code page 437: characters outside "
                          "ASCII are saved as their Latin-1 bytes and may look different there.", UserWarning,
                          stacklevel=_user_stacklevel())
        return data + self._stored.get('trailer', b'')

    def _saved_patterns(self) -> tuple[list[Pattern], list[int]]:
        """The patterns a file stores, and its orders. Patterns standing for those the loaded file lacks (still
        empty, so not played) are left out when no stored pattern comes after them: the orders naming them then
        name patterns past those stored, which players skip, as in the file loaded. One before a stored pattern
        is stored (empty), and the orders naming it name a pattern past those stored instead."""
        missing = self._missing_patterns
        if not missing:
            return self.patterns, self.pattern_seq
        count = len(self.patterns)
        while count > 1 and count - 1 in missing:
            count -= 1                        # the file stores one pattern at least
        past = {idx: len(self.patterns) + rank for rank, idx in enumerate(sorted(i for i in missing if i < count))}
        return self.patterns[:count], [past.get(order, order) for order in self.pattern_seq]

    def _patterns_out(self, v1: bool, patterns: list[Pattern], rows: list | None = None) -> bytes:
        """``patterns`` as stored; ``rows``: each one's ``_pattern_rows`` if already made."""
        out = bytearray()
        if rows is None:
            rows = [self._pattern_rows(pat) for pat in patterns]
        if v1:
            for data, _, _ in rows:
                out += struct.pack('<I', len(data)) + data
            return bytes(out)
        n_channels = self.n_channels
        headers = []
        for pat, (data, used, most) in zip(patterns, rows):
            stored = self._valid_stored(pat)
            if stored is not None:
                channels, commands = stored.header & 0x1F, stored.header >> 5
            else:
                channels, commands = n_channels - 1, max(1, min(7, most))
            channels = min(n_channels - 1, max(channels, used - 1))
            if stored is None or data != stored.data:
                commands = max(commands, min(7, most))       # rewritten rows: room for their commands
            headers.append(commands << 5 | channels)
        if max(header & 0x1F for header in headers) + 1 < n_channels:
            headers[0] = (headers[0] & 0xE0) | (n_channels - 1)
        names = self.pattern_names
        for idx, (pat, (data, _, _)) in enumerate(zip(patterns, rows)):
            stored = self._valid_stored(pat)
            name = names[idx] if idx < len(names) else ''
            raw_name = self._put_text(stored.name if stored is not None and stored.name else None, name,
                                      'Pattern name')
            body = bytes([pat.n_rows - 1, headers[idx]]) + raw_name + data
            out += struct.pack('<I', len(body)) + body
        return bytes(out)

    def _build_v2(self) -> bytes:
        stored = self._stored
        out = bytearray(_V2_MAGIC)
        out += self._put_text(stored.get('name'), self.songname, 'Song name')
        low = self.version & 0xFF
        patterns, orders = self._saved_patterns()
        out += bytes([low, 2, len(self.instruments)]) + struct.pack('<HH', len(patterns), len(orders))
        tempo_raw, tempo_model = stored.get('tempo', (None, None))
        speed_raw, speed_model = stored.get('speed', (None, None))
        speed = speed_raw if speed_model == self.initial_speed and speed_raw is not None else self.initial_speed
        flags = stored.get('flags', 0)
        flags = (flags | 0x40) if self.linear_slides else (flags & ~0x40)
        if low >= 2:
            tempo = tempo_raw if tempo_model == self.initial_tempo and tempo_raw is not None \
                else round(self.initial_tempo * 256)
            out += struct.pack('<HB', tempo, speed) + stored.get('defaults', bytes(3)) + struct.pack('<H', flags)
        else:
            tempo = tempo_raw if tempo_model == self.initial_tempo and tempo_raw is not None \
                else int(self.initial_tempo)
            out += bytes([tempo, speed, flags & 0xFF])
        plan, shadows = self._sample_plan()
        for number, inst in enumerate(self.instruments, start=1):
            out += self._encode_instrument(inst, shadows[number - 1], number)
            for sample_idx, smp in enumerate(inst.samples, start=1):
                _, length, pack, wide = plan[id(smp)]
                out += self._encode_sample_header(smp, length, pack, wide, False,
                                                  f"Instrument {number} sample {sample_idx}")
        out += self._put_text(stored.get('composer'), self.artist, 'Composer name')
        channel_raw = stored.get('channels') or [None] * 32
        for ch in range(32):          # all 32 names: set_n_channels clears those of the channels it drops
            out += self._put_text(channel_raw[ch], self.channel_names[ch], 'Channel name')
        out += self._encode_message(2)
        out += struct.pack(f'<{len(orders)}H', *orders)
        out += self._patterns_out(False, patterns)
        for idx, inst in enumerate(self.instruments):
            if shadows[idx]:
                continue
            for smp in inst.samples:
                out += plan[id(smp)][0]
        return bytes(out)

    def _build_v1(self) -> bytes:
        stored = self._stored
        config, midi, extra = stored.get('v1_head', (None, 0, b''))
        patterns, orders = self._saved_patterns()
        rows = [self._pattern_rows(pat) for pat in patterns]
        # The most commands a cell has: kept as stored unless rewritten patterns have more.
        most = max((m for pat, (data, _, m) in zip(patterns, rows)
                    if (kept := self._valid_stored(pat)) is None or data != kept.data), default=0)
        commands = max(config >> 5, min(7, most)) if config is not None else min(7, max(1, most))
        config = commands << 5 | (self.n_channels - 1)
        samples = [inst.samples[0] if inst.samples else None for inst in self.instruments]
        out = bytearray(_V1_MAGIC)
        out += bytes([self.version & 0xFF, 1, config, len(samples)])
        out += struct.pack('<HHBH', len(patterns), len(orders), midi, len(extra)) + extra
        plan = []
        for smp in samples:
            if smp is None:
                plan.append((b'', 0, 0, False))
                continue
            plan.append(self._own_data(smp, self._kept_data(smp)))
        names = []
        for inst_idx, (smp, (_, length, pack, wide)) in enumerate(zip(samples, plan), start=1):
            if smp is None:
                names.append(b'\x00')
                out += bytes(_V1_SAMPLE_HEADER)
                continue
            raw = self._encode_sample_header(smp, length, pack, wide, True, f"Instrument {inst_idx} sample 1")
            names.append(raw[:1 + raw[0]])
            out += raw[1 + raw[0]:]
        out += self._put_text(stored.get('name'), self.songname, 'Song name')
        out += b''.join(names)
        channel_raw = stored.get('channels') or []
        for ch in range(self.n_channels):
            old = channel_raw[ch] if ch < len(channel_raw) else None
            out += self._put_text(old, self.channel_names[ch], 'Channel name')
        pattern_raw = stored.get('pattern_names') or []
        for idx in range(len(patterns)):
            old = pattern_raw[idx] if idx < len(pattern_raw) else None
            name = self.pattern_names[idx] if idx < len(self.pattern_names) else ''
            out += self._put_text(old, name, 'Pattern name')
        message = self._encode_message(1)
        if len(message) > 0xFFFF:
            raise ValueError(f"The song message takes {len(message)} bytes; Extreme's Tracker files hold at most "
                             "65535.")
        out += struct.pack('<H', len(message)) + message
        out += struct.pack(f'<{len(orders)}H', *orders)
        out += self._patterns_out(True, patterns, rows)
        for data, _, _, _ in plan:
            out += data
        return bytes(out)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a Velvet Studio or Extreme's Tracker module, as ``version`` says (unchanged parts
        keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)
