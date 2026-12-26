"""AMSSong's loader: reads Extreme's Tracker and Velvet Studio modules (a mixin of :class:`~nodmod.AMSSong`)."""

from __future__ import annotations

import array
import struct

from .song import _frames_to_load, _Padding
from .types import FileSource, Pattern, Sample
from .amssong import (
    _AMSSongBase, _cell_key, _decode_stored, _decode_text, _DESCRIPTION_WIDTH, _effect_text, _EFFECTS, _ENV_KINDS,
    _MAP_NOTES, _note_name, _parse_body, _Reader, _Stored, _StoredPattern, _Token, _V1_MAGIC, _V1_SAMPLE_HEADER,
    _V2_SAMPLE_HEADER, _VOLUME_COMMAND, ams_header_problem, AMSEnvelope, AMSInstrument, AMSNote, AMSSample
)


class _AMSLoaderMixin(_AMSSongBase):
    """AMSSong's loading methods; composed into :class:`~nodmod.AMSSong`."""

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Velvet Studio or Extreme's Tracker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        try:
            self._load_data(data)
        except (IndexError, struct.error, KeyError, ValueError) as exc:     # a damaged file nodmod's checks missed
            raise NotImplementedError(f"Damaged AMS module: {exc}.") from None
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        # (the probe loads through here too: both refuse what the header check refuses)
        problem = ams_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not an AMS module: {problem}.")
        self.load_warnings = []
        self._token = _Token()
        self._stored = {}
        self.artist = ''
        self.message = ''
        self.linear_slides = False
        self.channel_names = [''] * 32
        self.instruments = []
        self.initial_speed, self.initial_tempo = 6, 125
        self._hidden: list[str] = []
        if data[:7] == _V1_MAGIC:
            self._load_v1(data)
        else:
            self._load_v2(data)
        self._loaded_version = self.version
        while self.pattern_names and not self.pattern_names[-1]:
            self.pattern_names.pop()             # names past the last one given are empty anyway
        if self._hidden:
            self.load_warnings.append(
                "Some cells hold more than nodmod shows (" + ', '.join(sorted(set(self._hidden)))
                + "); they are saved as stored while their pattern is unchanged.")
        del self._hidden
        self._on_mutation()

    def _load_v1(self, data: bytes) -> None:
        r = _Reader(data, 7)
        low, high, config, n_samples = r.take(4)
        n_patterns, n_orders = r.u16(), r.u16()
        midi = r.u8()
        extra = r.take(r.u16())
        self.version = high << 8 | low
        headers = [r.take(_V1_SAMPLE_HEADER) for _ in range(n_samples)]
        name_raw = r.pascal()
        self.songname = _decode_text(name_raw[1:])
        sample_names = [r.pascal() for _ in range(n_samples)]
        n_channels = (config & 0x1F) + 1
        channel_raw = [r.pascal() for _ in range(n_channels)]
        pattern_raw = [r.pascal() for _ in range(n_patterns)]
        description = r.take(r.u16())
        self.pattern_seq = [r.u16() for _ in range(n_orders)]
        self._n_channels = n_channels
        for ch, raw in enumerate(channel_raw):
            self.channel_names[ch] = _decode_text(raw[1:])
        self.pattern_names = [_decode_text(raw[1:]) for raw in pattern_raw]
        self.message = self._decode_message(description, 1)
        self._stored.update(v1_head=(config, midi, extra), name=name_raw, channels=channel_raw,
                            pattern_names=pattern_raw, description=(description, self.message))
        self.patterns = []
        for p_idx in range(n_patterns):
            if r.left() < 4:
                self.load_warnings.append(f"The file ends before pattern {p_idx}; the missing patterns are empty.")
                self.patterns.append(self._new_pattern(64))
                continue
            size = r.u32()
            chunk = data[r.pos:r.pos + size]
            r.pos += len(chunk)
            if len(chunk) < size:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the file.")
            self.patterns.append(self._read_pattern(chunk, 64, 0, b'', p_idx))
        for idx, header in enumerate(headers):
            length, loop_start, loop_end = struct.unpack_from('<3I', header)
            pan_finetune, rate, volume, flags = header[12], struct.unpack_from('<H', header, 13)[0], header[15], header[16]
            smp = AMSSample()
            smp.name = _decode_text(sample_names[idx][1:])
            smp.panning, smp.finetune = pan_finetune >> 4, pan_finetune & 0x0F
            smp.rate = smp.sampled_rate = rate
            smp.volume = volume
            smp.is_16bit = bool(flags & 0x84)
            stored = self._read_sample_data(r, length, smp.is_16bit, flags & 3, f"Sample {idx + 1}")
            self._attach(smp, stored, smp.is_16bit, r.padding)
            looped = min(loop_start, length) < min(loop_end, length)
            if looped:
                smp.loop_type = Sample.LOOP_FORWARD
                smp.repeat_point = min(loop_start, length)
                smp.repeat_len = min(loop_end, length) - smp.repeat_point
            smp._ams_header = (self._token, sample_names[idx] + header, smp._header_fields(), length, flags & 3)
            inst = AMSInstrument()
            inst.samples.append(smp)
            self.instruments.append(inst)
        self._stored['trailer'] = data[r.pos:]

    def _load_v2(self, data: bytes) -> None:
        r = _Reader(data, 7)
        name_raw = r.pascal()
        self.songname = _decode_text(name_raw[1:])
        low, high, n_instruments = r.take(3)
        n_patterns, n_orders = r.u16(), r.u16()
        self.version = high << 8 | low
        if low >= 2:
            tempo, speed = r.u16(), r.u8()
            defaults = r.take(3)
            flags = r.u16()
            value = max(tempo, 32 << 8)
            self.initial_tempo = value >> 8 if not value & 0xFF else value / 256
        else:
            tempo, speed, flags = r.take(3)
            defaults = b''
            self.initial_tempo = max(tempo, 32)
        self.initial_speed = max(speed, 1)
        self.linear_slides = bool(flags & 0x40)
        self._stored.update(name=name_raw, tempo=(tempo, self.initial_tempo), speed=(speed, self.initial_speed),
                            defaults=defaults, flags=flags)
        shadows = []
        for idx in range(n_instruments):
            inst, shadow = self._read_instrument(r, low, idx + 1)
            self.instruments.append(inst)
            shadows.append(shadow)
        composer_raw = r.pascal()
        self.artist = _decode_text(composer_raw[1:])
        channel_raw = [r.pascal() for _ in range(32)]
        for ch, raw in enumerate(channel_raw):
            self.channel_names[ch] = _decode_text(raw[1:])
        head = r.take(11)
        packed_len, unpacked_len = struct.unpack_from('<II', head)
        text = r.take(packed_len - 11) if packed_len > 11 else b''
        self.message = self._decode_message(text, 2)
        self._stored.update(composer=composer_raw, channels=channel_raw, description=(head + text, self.message))
        self.pattern_seq = [r.u16() for _ in range(n_orders)]
        self.patterns, self.pattern_names = [], []
        missing: list[Pattern] = []
        used_channels = 1
        for p_idx in range(n_patterns):
            if r.left() < 4:
                if not missing:
                    self.load_warnings.append(f"The file ends before pattern {p_idx}; the orders naming the "
                                              "missing patterns are skipped, and saving keeps them skipped while "
                                              "those patterns stay empty.")
                missing.append(self._new_pattern(64))
                missing[-1]._unstored = True      # a placeholder (_PlaceholderPatterns)
                self.patterns.append(missing[-1])
                self.pattern_names.append('')
                continue
            size = r.u32()
            chunk = data[r.pos:r.pos + size]
            r.pos += len(chunk)
            if len(chunk) < size:
                self.load_warnings.append(f"Pattern {p_idx} is cut short by the end of the file.")
            n_rows = (chunk[0] + 1) if chunk else 1
            header = chunk[1] if len(chunk) > 1 else 0
            name_len = chunk[2] if len(chunk) > 2 else 0
            name = chunk[2:3 + name_len]
            self.pattern_names.append(_decode_text(name[1:]))
            if len(name) != 1 + name_len:
                name = b''                        # cut short: its length byte would claim the rows saved after it
            pat = self._read_pattern(chunk[3 + name_len:], n_rows, header, name, p_idx)
            self.patterns.append(pat)
            used_channels = max(used_channels, (header & 0x1F) + 1, pat.n_channels)
        self._placeholder_scan = None          # collected from the new patterns on the next edit
        self._n_channels = used_channels
        for pat in self.patterns:
            pat.n_channels = used_channels
        for idx, inst in enumerate(self.instruments):
            if shadows[idx]:
                continue
            for local, smp in enumerate(inst.samples):
                length, flags = smp.__dict__.pop('_ams_length'), smp.__dict__.pop('_ams_flags')
                stored = self._read_sample_data(r, length, bool(flags & 4), flags & 3,
                                                f"Instrument {idx + 1} sample {local + 1}")
                self._attach(smp, stored, bool(flags & 4), r.padding)
                self._finish_sample(smp, length, flags)
        for idx, inst in enumerate(self.instruments):
            if not shadows[idx]:
                continue
            inst._ams_shadow = (self._token, shadows[idx])
            source = self.instruments[shadows[idx] - 1] if shadows[idx] <= len(self.instruments) else None
            for local, smp in enumerate(inst.samples):
                length, flags = smp.__dict__.pop('_ams_length'), smp.__dict__.pop('_ams_flags')
                ref = None
                if source is not None and not shadows[shadows[idx] - 1] and local < len(source.samples):
                    ref = source.samples[local].__dict__.get('_ams_ref', (None, None))[1]
                self._attach(smp, ref, bool(ref.wide) if ref is not None else bool(flags & 4), r.padding)
                self._finish_sample(smp, length, flags)
        self._stored['trailer'] = data[r.pos:]

    def _read_instrument(self, r: _Reader, low: int, number: int) -> tuple[AMSInstrument, int]:
        start = r.pos
        inst = AMSInstrument()
        name_raw = r.pascal()
        inst.name = _decode_text(name_raw[1:])
        n_samples = r.u8()
        if not n_samples:
            inst._ams_raw = (self._token, r.data[start:r.pos], inst._record_fields(), None, (0, 0))
            return inst, 0
        if low > 0:
            inst.sample_map = list(r.take(_MAP_NOTES))
        else:
            inst.sample_map = [0] * 12 + list(r.take(96)) + [0] * 12
        envelopes = []
        for kind in _ENV_KINDS:
            head = r.take(5)
            points = r.take(head[4] * 3)
            env = AMSEnvelope()
            env.speed, env.sustain_point, env.loop_start, env.loop_end = head[:4]
            tick = 0
            for i in range(head[4]):
                delta = points[3 * i] | (points[3 * i + 1] & 1) << 8
                tick = delta if i == 0 else tick + delta
                env.nodes.append((tick, points[3 * i + 2]))
                env.curves.append((points[3 * i + 1] >> 1) & 3)
            envelopes.append(env)
            setattr(inst, f"{kind}_envelope", env)
        shadow_at = r.pos - start
        shadow = r.u8()
        vibrato_fadeout, env_flags = r.u16(), r.u16()
        inst.fadeout = vibrato_fadeout & 0xFFF
        inst.vibrato_amplify = (vibrato_fadeout >> 12) & 3
        for k, env in enumerate(envelopes):
            bits = env_flags >> (3 * k)
            env.loop, env.sustain, env.enabled = bool(bits & 1), bool(bits & 2), bool(bits & 4)
            env.break_loop = bool(env_flags & (1 << (9 + k)))
        record = r.data[start:r.pos]
        for local in range(n_samples):
            name = r.pascal()
            header = r.take(_V2_SAMPLE_HEADER)
            length, loop_start, loop_end, sampled_rate = struct.unpack_from('<3IH', header)
            pan_finetune, rate, relative, volume, flags = header[14], struct.unpack_from('<H', header, 15)[0], \
                struct.unpack_from('<b', header, 17)[0], header[18], header[19]
            smp = AMSSample()
            smp.name = _decode_text(name[1:])
            smp.sampled_rate, smp.rate, smp.relative_note, smp.volume = sampled_rate, rate, relative, volume
            smp.panning, smp.finetune = pan_finetune >> 4, pan_finetune & 0x0F
            smp.reverse = bool(flags & 0x40)
            smp._ams_length, smp._ams_flags = length, flags
            smp._ams_raw_header = (name + header, loop_start, loop_end)
            inst.samples.append(smp)
        # The record as stored, compared on save with what the instrument holds once its samples are in.
        inst._ams_raw = (self._token, record, inst._record_fields(), shadow_at,
                         (vibrato_fadeout & 0xC000, env_flags & 0xF000))
        return inst, shadow

    def _finish_sample(self, smp: AMSSample, length: int, flags: int) -> None:
        """Set a Velvet Studio sample's loop (once its data is read) and remember its stored header."""
        raw, loop_start, loop_end = smp.__dict__.pop('_ams_raw_header')
        start, end = min(loop_start, length), min(loop_end, length)
        if flags & 0x08 and start < end:
            smp.loop_type = Sample.LOOP_PINGPONG if flags & 0x10 else Sample.LOOP_FORWARD
            smp.repeat_point, smp.repeat_len = start, end - start
        smp._ams_header = (self._token, raw, smp._header_fields(), length, flags & 3)

    def _attach(self, smp: AMSSample, stored: _Stored | None, wide: bool, padding: _Padding | None = None) -> None:
        """Give a sample its stored data (decoded when first read). With ``padding``, stored data that other
        samples hold too (a shadow instrument's) counts against the load's budget (see ``_Padding``): each
        decodes a waveform of its own."""
        smp._ams_ref = (self._token, stored)
        smp.is_16bit = wide
        if stored is not None and stored.frames and padding is not None:
            padding.claim_stored(id(stored), stored.frames * (2 if stored.wide else 1))
        if stored is not None and stored.frames:
            smp._pending = (_decode_stored, (stored,), stored.frames)
        else:
            smp.waveform = array.array('h' if wide else 'b')

    def _read_sample_data(self, r: _Reader, length: int, wide: bool, pack_bits: int, what: str) -> _Stored | None:
        """Read one sample's data as the trackers do: a damaged length is cut to what the file can hold."""
        if not length:
            return None
        width = 2 if wide else 1
        left = r.left()
        if pack_bits:
            if left <= 9:
                self.load_warnings.append(f"{what} has no packed data; it is silent.")
                return None
            packed_size = struct.unpack_from('<I', r.data, r.pos + 4)[0]
            # Each 3 packed bytes (a run) give at most 255 bytes: 85 per packed byte after the 9-byte header.
            frames = min(length, min(packed_size, left - 9) * 85 // width)
            take = min(9 + packed_size, left)
            data = r.take(take)
            if take < 9 + packed_size:
                self.load_warnings.append(f"{what} is cut short by the end of the file; the rest is silent.")
            elif frames < length:
                self.load_warnings.append(f"{what} claims {length} frames, more than its packed data can hold; "
                                          f"{frames} are loaded.")
            # Packed data read whole is saved as stored (its header says how many bytes it has); cut short, it
            # would claim the bytes saved after it.
            return _Stored(data, frames, wide, True, length, pack_bits, take == 9 + packed_size)
        frames = _frames_to_load(length, left, width, r.padding)
        if frames < length:
            self.load_warnings.append(f"{what} claims {length} frames, but the file ends after {frames}; "
                                      "only those are loaded.")
        data = r.take(min(frames * width, left))
        if len(data) < frames * width:
            self.load_warnings.append(f"{what} is cut short by the end of the file; the rest is silent.")
        return _Stored(data, frames, wide, False, length, pack_bits, frames == length and len(data) == length * width)

    def _read_pattern(self, data: bytes, n_rows: int, header: int, name: bytes, p_idx: int) -> Pattern:
        """A pattern's cells from its stored rows (Extreme's Tracker: channels past the song's are not shown)."""
        v1 = self._v1
        visible = self._n_channels if v1 else 32
        merged: dict[tuple[int, int], list] = {}       # (channel, row) -> [note byte, instrument, commands, chunks]
        pos = 0
        size = len(data)
        cut = False
        for row in range(n_rows):
            while pos < size:
                flags = data[pos]
                pos += 1
                if flags == 0xFF:
                    break
                start = pos
                try:
                    has_note = not flags & 0x40
                    more = True
                    if has_note:
                        more = bool(data[pos] & 0x80)
                        data[pos + 1]
                        pos += 2
                    while more:
                        byte = data[pos]
                        more = bool(byte & 0x80)
                        if not byte & 0x40:
                            data[pos + 1]
                            pos += 1
                        pos += 1
                except IndexError:
                    cut = True
                    pos = size
                    break
                body = data[start:pos]
                note_byte, instrument, commands = _parse_body(body, has_note)
                ch = flags & 0x1F
                entry = merged.get((ch, row))
                if entry is None:
                    merged[(ch, row)] = [note_byte if has_note else None, instrument, commands, [(flags & 0x60, body)]]
                else:
                    if has_note:
                        entry[0], entry[1] = note_byte, instrument
                    entry[2] = entry[2] + commands
                    entry[3].append((flags & 0x60, body))
                if flags & 0x80:
                    break
        if cut:
            self.load_warnings.append(f"Pattern {p_idx}'s last cell is cut short by the end of its data.")
        cells: dict[int, dict[int, AMSNote]] = {}
        keys: dict[int, dict[int, tuple]] = {}
        stored_cells: dict = {}
        stored_commands: dict = {}
        used = most = 0
        for (ch, row), (note_byte, instrument, commands, chunks) in sorted(merged.items()):
            if ch >= visible:
                self._hidden.append("cells on channels past the song's")
                continue
            note = AMSNote(instrument_idx=instrument)
            if note_byte:
                if note_byte == 1:
                    note.period = 'off'
                elif not v1 and 2 <= note_byte <= 121:
                    note.period = _note_name(note_byte - 2)
                elif v1 and 12 <= note_byte <= 107:
                    note.period = _note_name(note_byte + 12)
                else:
                    self._hidden.append("notes the tracker does not play")
            effects = []
            for code, param in commands:
                if code == _VOLUME_COMMAND:
                    if note.volume < 0:
                        note.volume = param
                    else:
                        effects.append(f"0C{param * 2:02X}")
                else:
                    effects.append(_effect_text(code, param) if code or param else '')   # '0000' keeps its column
            while effects and not effects[-1]:
                effects.pop()
            if len(effects) > 4:
                effects = [text for text in effects if text]
                if len(effects) > 4:
                    self._hidden.append("more than four effects")
            for column, text in zip(_EFFECTS, effects):
                setattr(note, column, text)
            if len(chunks) > 1:
                self._hidden.append("a channel stored twice on a row")
            if note.is_empty() and not commands and note_byte is None:
                continue
            cells.setdefault(ch, {})[row] = note
            used = max(used, ch + 1)
            most = max(most, len(commands))
            # A regular entry can be written directly from the note, even after a neighbouring edit.
            # Preserve duplicates, ignored flag bits or note bytes, and nonstandard command order.
            if (len(chunks) == 1 and not chunks[0][0] & 0x20
                    and (note_byte is None or note.period or (note_byte == 0 and instrument))
                    and (not commands or commands == self._note_commands(note))):
                continue
            key = _cell_key(note)
            keys.setdefault(ch, {})[row] = key
            stored_cells[(ch, row)] = (key, note_byte, instrument, commands, chunks)
            if commands:
                stored_commands[(ch, row)] = commands
        n_channels = self._n_channels if v1 else max(used, 1)
        pat = Pattern._from_cells(n_rows, n_channels, AMSNote, cells)
        pat._ams_stored = _StoredPattern(self._token, data, n_rows, self._n_channels if v1 else 0, keys,
                                         stored_cells, stored_commands, header, name, most)
        return pat

    @staticmethod
    def _decode_message(raw: bytes, major: int) -> str:
        """The song message: Extreme's Tracker stores bytes from 0x80 for runs of spaces; Velvet Studio packs runs
        of a byte as 0xFF, the byte and a count. Both store lines of a fixed width, without line breaks."""
        if major == 1:
            text = ''.join(' ' * (b & 0x7F) if b & 0x80 else chr(b) for b in raw)
        else:
            out = bytearray()
            i = 0
            while i < len(raw):
                byte = raw[i]
                i += 1
                if byte == 0xFF and len(raw) - i >= 2:
                    out += bytes([raw[i]]) * raw[i + 1]
                    i += 2
                else:
                    out.append(byte)
            text = out.decode('latin-1')
        width = _DESCRIPTION_WIDTH[major]
        lines = [text[i:i + width].rstrip(' \x00') for i in range(0, len(text), width)]
        return '\n'.join(lines).rstrip('\n')
