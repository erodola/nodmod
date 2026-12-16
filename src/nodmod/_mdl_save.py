"""MDLSong's writer: saves Digitrakker modules (a mixin of :class:`~nodmod.MDLSong`)."""

from __future__ import annotations

import struct
import warnings

from typing import TYPE_CHECKING, cast, Mapping

from ._pcm_codec import le_pcm_bytes
from .song import _decode_padded as _decode_text, _user_stacklevel
from .types import FileTarget, Pattern, Sample
from .mdlsong import (
    _BankEntry, _cell_key, _decode_bank_data, _EMPTY_CELL, _ENV_KINDS, _ENV_POINTS, _ENV_TAGS, _info_channels,
    _INFO_SIZE, _MAGIC, _MAX_ENVELOPES, _MDLSongBase, _MODELLED, _ORDER_V0, _ORDER_V1, _padded, _RANGE_SIZE,
    MDLEnvelope, MDLInstrument, MDLNote, MDLSample
)

if TYPE_CHECKING:
    from .mdlsong import MDLSong


class _MDLWriterMixin(_MDLSongBase):
    """MDLSong's saving methods; composed into :class:`~nodmod.MDLSong`."""

    # Saving ---------------------------------------------------------------------------

    def _instrument_state(self, inst: MDLInstrument) -> tuple:
        return (inst.name, tuple((smp._range_fields(), getattr(smp, '_mdl_ref', (None, None, 0))[2])
                                 for smp in inst.samples))

    def _channel_setup(self) -> bytes:
        """The IN chunk's 32 channel bytes: panning, and bit 7 for a channel that is off (or past the song's)."""
        out = bytearray(self._setup_raw)
        for ch in range(32):
            if ch < self.n_channels:
                self._check_range(f"Channel {ch} panning", self.channel_panning[ch], 0, 127)
                out[ch] = self.channel_panning[ch] | (0 if self.channel_enabled[ch] else 0x80)
            else:
                out[ch] |= 0x80
        return bytes(out)

    def _chunk_state(self, tag: bytes):
        """What a modelled chunk holds, compared with its state when loaded (to keep its stored bytes)."""
        if tag == b'IN':
            return (self.songname, self.artist, tuple(self.pattern_seq), self.restart_position, self.global_volume,
                    self.initial_speed, self.initial_tempo, self._channel_setup(), self.n_channels,
                    tuple(self.channel_names[:self.n_channels]))
        if tag == b'ME':
            return self.message
        if tag == b'PN':
            return self._padded_pattern_names()
        if tag in (b'VE', b'PE', b'FE'):
            kind = next(k for k, t in _ENV_TAGS.items() if t == tag)
            return tuple(sorted((n, env._fields()) for n, env in self._envelope_table(kind).items()))
        if tag == b'II':
            return tuple(self._instrument_state(inst) for inst in self.instruments)
        return None

    def _put_text(self, stored: bytes | None, text: str, size: int, what: str) -> bytes:
        """A text field: its stored bytes while they still read as ``text``, else ``text`` padded with spaces."""
        if stored is not None and len(stored) == size and _decode_text(stored) == text:
            return stored
        raw = text.encode('latin-1', errors='replace')
        if raw.count(b'?') > text.count('?'):
            warnings.warn(f"{what} {text!r} has characters MDL files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if len(raw) > size:
            raise ValueError(f"{what} {text!r} is longer than {size} characters.")
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        return raw.ljust(size, b' ')

    def _encode_info(self, n_orders: int) -> bytes:
        stored = self._raw.get('IN')
        if stored is not None and self._loaded_states and self._chunk_state(b'IN') == self._loaded_states[b'IN']:
            return stored
        for what, value, lo, hi in (("global volume", self.global_volume, 0, 255),
                                    ("speed", self.initial_speed, 0, 255),
                                    ("tempo", self.initial_tempo, 0, 255),
                                    ("restart position", self.restart_position, 0, 0xFFFF)):
            value = self._check_range(what, value, lo, hi)
        base = _padded(stored or b'', _INFO_SIZE)
        out = bytearray()
        out += self._put_text(base[:32] if stored else None, self.songname, 32, 'Song name')
        out += self._put_text(base[32:52] if stored else None, self.artist, 20, 'Composer name')
        setup = self._channel_setup()
        out += struct.pack('<2H', n_orders, self.restart_position)
        out += bytes([self.global_volume, self.initial_speed, self.initial_tempo]) + setup
        out += bytes(self.pattern_seq)
        written = max(_info_channels(setup),
                      max((ch + 1 for ch in range(self.n_channels) if self.channel_names[ch]), default=0))
        at = self._names_at
        for ch in range(written):
            old = stored[at + 8 * ch:at + 8 * ch + 8] if stored is not None else None
            name = self.channel_names[ch] if ch < self.n_channels else ''
            out += self._put_text(old, name, 8, 'Channel name')
        return bytes(out)

    def _encode_message(self) -> bytes:
        stored = self._raw.get('ME')
        if stored is not None and self._loaded_states and self.message == self._loaded_states[b'ME']:
            return stored
        raw = self.message.replace('\r\n', '\n').replace('\n', '\r').encode('latin-1', errors='replace')
        if raw.count(b'?') > self.message.count('?'):
            warnings.warn("The song message has characters MDL files cannot store; they are saved as '?'.",
                          UserWarning, stacklevel=_user_stacklevel())
        if any(byte >= 0x80 for byte in raw):
            self._non_ascii = True
        return raw + b'\x00'

    @staticmethod
    def _column_keys(pat: Pattern) -> list[dict[int, tuple]]:
        """Each channel's non-empty cells as ``{row: key}``."""
        stored = cast('Mapping[int, Mapping[int, MDLNote]] | None', pat._stored_cells())   # MDL cells
        columns: list[dict[int, tuple]] = [{} for _ in range(pat.n_channels)]
        if stored is not None:
            for ch, rows in stored.items():
                if ch < pat.n_channels:
                    columns[ch] = {row: key for row, note in rows.items() if (key := _cell_key(note)) != _EMPTY_CELL}
            return columns
        for ch, column in enumerate(cast('list[list[MDLNote]]', pat.data)):
            columns[ch] = {row: key for row, note in enumerate(column) if (key := _cell_key(note)) != _EMPTY_CELL}
        return columns

    def _encode_pattern_names(self, names: tuple[str, ...]) -> bytes | None:
        """The PN chunk of a version 0 file (its stored bytes while the names are unchanged); None for 1.x."""
        if not self._v0:
            return None
        stored = self._raw.get('PN')
        if (self._loaded_states and self._chunk_state(b'PN') == self._loaded_states.get(b'PN')
                and (stored is not None or b'PN' not in self._layout)):
            return stored                    # None: the file had no PN chunk, and still needs none
        return b''.join(self._put_text(stored[16 * i:16 * i + 16] if stored else None, name, 16, 'Pattern name')
                        for i, name in enumerate(names))

    def _raw_tags(self) -> set[str]:
        return {key for key in self._raw if isinstance(key, str) and len(key) == 2}

    @staticmethod
    def _encode_envelope(number: int, env: MDLEnvelope, stored: bytes | None) -> bytes:
        nodes = env.nodes
        if len(nodes) > _ENV_POINTS:
            raise ValueError(f"Envelope {number} has {len(nodes)} points (at most {_ENV_POINTS}).")
        out = bytearray([number])
        previous = None
        for tick, value in nodes:
            if previous is None:
                step = stored[1] if stored is not None and stored[1] else 1
            else:
                step = tick - previous
                if not 1 <= step <= 255:
                    raise ValueError(f"Envelope {number}: points are 1-255 ticks apart.")
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
                raise ValueError(f"Envelope {number}: a point's value is stored in a byte, 0-255 (Digitrakker's "
                                 "values are 0-63).")
            out += bytes([step, value])
            previous = tick
        out += bytes(2 * (_ENV_POINTS - len(nodes)))
        reserved = stored[31] & 0xC0 if stored is not None else 0
        for what, value in (("sustain point", env.sustain_point), ("loop start", env.loop_start),
                            ("loop end", env.loop_end)):
            if not 0 <= value <= 14:
                raise ValueError(f"Envelope {number}: the {what} is 0-14.")
        out.append(reserved | env.sustain_point | (0x10 if env.sustain else 0) | (0x20 if env.loop else 0))
        out.append(env.loop_start | env.loop_end << 4)
        return bytes(out)

    def _encode_envelopes(self, kind: str) -> bytes:
        tag = _ENV_TAGS[kind]
        stored = self._raw.get(tag.decode())
        if stored is not None and self._loaded_states and self._chunk_state(tag) == self._loaded_states[tag]:
            return stored
        table = self._envelope_table(kind)
        records = self._raw.get(f'{kind} records', {})
        out = bytearray([len(table)])
        for number, env in sorted(table.items()):
            if not 0 <= number < _MAX_ENVELOPES:
                raise ValueError(f"Invalid {kind} envelope number {number} (0-63).")
            old = records.get(number)
            if old is not None and old[1] == env._fields():
                out += old[0]
            else:
                out += self._encode_envelope(number, env, old[0] if old is not None else None)
        return bytes(out)

    def _bank_unchanged(self, smp: MDLSample, entry: _BankEntry) -> bool:
        if smp._bank_fields() != entry.fields:
            return False
        if self._v0 and smp.volume != entry.volume:
            return False
        pending = smp.__dict__.get('_pending')
        if pending is not None:
            return pending[1][0] is entry.data and pending[2] == entry.frames
        wave = smp.waveform
        return (wave.typecode == ('h' if entry.wide else 'b') and len(wave) == entry.frames
                and wave == _decode_bank_data(entry.data, entry.frames, entry.wide, entry.packed)[0])

    def _bank_plan(self) -> tuple[list[tuple[bytes, bytes]], dict[int, int], bool]:
        """The stored samples to save (IS record, SA data), each sample's stored number (by ``id``), and whether
        the stored samples are unchanged.

        A sample whose bank part is unchanged keeps naming its stored sample; a
        changed one rewrites it if no other sample uses it, else adds one (in
        version 0 files the stored number is the instrument's); stored samples
        no sample uses any more are dropped (those unused when loaded are kept).
        """
        bank = self._bank
        v0 = self._v0
        plan = []
        for inst_idx, inst in enumerate(self.instruments, start=1):
            if v0 and len(inst.samples) > 1:
                raise ValueError(f"Instrument {inst_idx} has {len(inst.samples)} samples; version 0 MDL files "
                                 "play one sample per number.")
            for smp in inst.samples:
                token, ref, number = getattr(smp, '_mdl_ref', (None, None, 0))
                mine = token is self._bank_token
                if mine and ref is not None and (not v0 or bank[ref].number == inst_idx) \
                        and self._bank_unchanged(smp, bank[ref]):
                    plan.append((smp, inst_idx, 'kept', ref))
                elif mine and ref is None and not v0 and self._is_unstored(smp):
                    plan.append((smp, inst_idx, 'none', number))
                else:
                    plan.append((smp, inst_idx, 'changed', ref if mine else None))
        kept = {ref for _, _, kind, ref in plan if kind == 'kept'}
        rewritten: dict[int, MDLSample] = {}
        added: list[tuple[MDLSample, int]] = []
        for smp, inst_idx, kind, ref in plan:
            if kind != 'changed':
                continue
            if ref is not None and ref not in kept and ref not in rewritten and (not v0 or bank[ref].number == inst_idx):
                rewritten[ref] = smp
            else:
                added.append((smp, inst_idx))
        survivors = [j for j in range(len(bank)) if j in self._bank_unused or j in kept or j in rewritten]
        taken = {bank[j].number for j in survivors}
        top = self._bank_top
        taken |= {number for _, _, kind, number in plan if kind == 'none' and 1 <= number <= top}
        numbers: dict[int, int] = {}
        entries: list[tuple[bytes, bytes]] = []
        for j in survivors:
            if j in rewritten:
                smp = rewritten[j]
                entries.append(self._encode_bank_entry(smp, bank[j].number, bank[j]))
                numbers[id(smp)] = bank[j].number
            else:
                entries.append((bank[j].header, bank[j].data))
        free = (n for n in range(1, 256) if n not in taken)
        for smp, inst_idx in added:
            number = inst_idx if v0 else next(free, None)
            if number is None or number > 255:
                raise ValueError(f"The samples need more than {self.MAX_STORED_SAMPLES} stored samples, the most an "
                                 "MDL file holds.")
            entries.append(self._encode_bank_entry(smp, number, None))
            numbers[id(smp)] = number
        new_top = max([bank[j].number for j in survivors] + list(numbers.values()), default=0)
        for smp, inst_idx, kind, ref in plan:
            if kind == 'kept':
                numbers[id(smp)] = bank[ref].number
            elif kind == 'none':
                # A sample naming no stored sample keeps its number while that still names none.
                numbers[id(smp)] = ref if 1 <= ref <= top or ref > new_top else 0
        if len(entries) > self.MAX_STORED_SAMPLES:
            raise ValueError(f"The samples need {len(entries)} stored samples; MDL files hold at most "
                             f"{self.MAX_STORED_SAMPLES}.")
        unchanged = not rewritten and not added and len(survivors) == len(bank)
        return entries, numbers, unchanged

    def _encode_bank_entry(self, smp: MDLSample, number: int, old: _BankEntry | None) -> tuple[bytes, bytes]:
        where = f"Sample {smp.name!r}" if smp.name else f"Stored sample {number}"
        wave = smp.waveform
        if len(wave) and smp.is_16bit != (wave.typecode == 'h'):
            raise ValueError(f"{where}: is_16bit does not match its waveform's sample width.")
        width = 2 if smp.is_16bit else 1
        data = le_pcm_bytes(wave) if len(wave) else b''
        name, filename, rate, wide, loop_type, start, length = smp._bank_fields()
        if self._v0:
            rate = self._check_range(f"{where} rate", rate, 0, 0xFFFF)
        else:
            rate = self._check_range(f"{where} rate", rate, 0, 0xFFFFFFFF)
        if loop_type == Sample.LOOP_NONE:
            loop = (0, 0)
        else:
            loop = (start * width, length * width)
            start = self._check_range(f"{where} loop start", start, 0, 0xFFFFFFFF // width)
            length = self._check_range(f"{where} loop length", length, 0, 0xFFFFFFFF // width)
        base = old.header if old is not None else None
        header_size = 57 if self._v0 else 59
        record = bytearray([number])
        record += self._put_text(base[1:33] if base else None, name, 32, 'Sample name')
        record += self._put_text(base[33:41] if base else None, filename, 8, 'Sample file name')
        record += struct.pack('<H' if self._v0 else '<I', rate)
        record += struct.pack('<3I', len(data), *loop)
        volume = smp.volume if self._v0 else (old.volume if old is not None else 0)
        volume = self._check_range(f"{where} volume", volume, 0, 255)
        flags = (base[header_size - 1] & 0xF0) if base and len(base) == header_size else 0
        flags |= (1 if smp.is_16bit else 0) | (2 if loop_type == Sample.LOOP_PINGPONG else 0)
        record += bytes([volume, flags])
        return bytes(record), data

    def _encode_instruments(self, numbers: dict[int, int]) -> bytes:
        stored = self._raw.get('II')
        records = self._raw.get('II records', {})
        state = self._chunk_state(b'II')
        refs_same = all(numbers.get(id(smp), 0) == getattr(smp, '_mdl_ref', (None, None, 0))[2]
                        and getattr(smp, '_mdl_ref', (None,))[0] is self._bank_token
                        for inst in self.instruments for smp in inst.samples)
        if stored is not None and refs_same and self._loaded_states and state == self._loaded_states[b'II']:
            return stored
        out = bytearray()
        count = 0
        for number, inst in enumerate(self.instruments, start=1):
            if inst._is_blank() and number not in records and number < len(self.instruments):
                continue                 # a gap: it loads as a blank instrument (the last one is stored)
            if len(inst.samples) > self.MAX_SAMPLES_PER_INSTRUMENT:
                raise ValueError(f"Instrument {number} has {len(inst.samples)} samples (at most "
                                 f"{self.MAX_SAMPLES_PER_INSTRUMENT}).")
            old = records.get(number)
            same_refs = all(numbers.get(id(smp), 0) == getattr(smp, '_mdl_ref', (None, None, 0))[2]
                            and getattr(smp, '_mdl_ref', (None,))[0] is self._bank_token for smp in inst.samples)
            if old is not None and same_refs and old[1] == self._instrument_state(inst):
                out += old[0]
            else:
                out += bytes([number, len(inst.samples)])
                out += self._put_text(old[0][2:34] if old else None, inst.name, 32, 'Instrument name')
                for smp in inst.samples:
                    out += self._encode_range(smp, numbers.get(id(smp), 0), number)
            count += 1
        return bytes([count]) + bytes(out)

    def _encode_range(self, smp: MDLSample, number: int, inst_idx: int) -> bytes:
        where = f"Instrument {inst_idx} sample"
        for what, value, hi in (("last note", smp.last_note, 255), ("volume", smp.volume, 255),
                                ("panning", smp.panning, 255), ("fadeout", smp.fadeout, 0xFFFF),
                                ("vibrato speed", smp.vibrato_speed, 255), ("vibrato depth", smp.vibrato_depth, 255),
                                ("vibrato sweep", smp.vibrato_sweep, 255), ("vibrato type", smp.vibrato_type, 255),
                                ("volume envelope", smp.volume_envelope, 63),
                                ("panning envelope", smp.panning_envelope, 63),
                                ("pitch envelope", smp.pitch_envelope, 63)):
            value = self._check_range(f"{where} {what}", value, 0, hi)
        stored = getattr(smp, '_mdl_range', None) or bytes(_RANGE_SIZE)
        out = bytearray(stored)
        out[0], out[1], out[2] = number, smp.last_note, smp.volume
        out[3] = smp.volume_envelope | (0x40 if smp.use_volume else 0) | (0x80 if smp.volume_envelope_enabled else 0)
        out[4] = smp.panning
        out[5] = smp.panning_envelope | (0x40 if smp.use_panning else 0) | (0x80 if smp.panning_envelope_enabled else 0)
        struct.pack_into('<H', out, 6, smp.fadeout)
        out[8:12] = bytes([smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_sweep, smp.vibrato_type])
        out[13] = smp.pitch_envelope | (stored[13] & 0x40) | (0x80 if smp.pitch_envelope_enabled else 0)
        return bytes(out)

    def _check_v0(self) -> None:
        """Refuse what a version 0 file cannot hold."""
        default = MDLSample()
        if self.instruments and not self.instruments[-1].samples:
            # Instrument n is stored sample n: the file holds no trace of empty instruments past the last sample.
            first = len(self.instruments)
            while first > 1 and not self.instruments[first - 2].samples:
                first -= 1
            which = f"Instrument {first} has" if first == len(self.instruments) else \
                f"Instruments {first}-{len(self.instruments)} have"
            raise ValueError(f"{which} no sample; version 0 MDL files store only samples (instrument n is sample "
                             "n), so empty instruments after the last sample would be lost. Give them a sample, "
                             "or remove them (remove_unused_instruments removes those no note names).")
        for number, inst in enumerate(self.instruments, start=1):
            if inst.name:
                raise ValueError(f"Instrument {number} has a name; version 0 MDL files have no instruments.")
            for smp in inst.samples:
                fields, expected = list(smp._range_fields()), list(default._range_fields())
                fields[1] = expected[1]                      # the volume: stored with the sample
                if fields != expected:
                    raise ValueError(f"Instrument {number}'s sample has settings version 0 MDL files cannot store "
                                     "(note range, panning, fade-out, vibrato or envelopes); only its volume.")
        if any(self._envelope_table(kind) for kind in _ENV_KINDS):
            raise ValueError("Version 0 MDL files have no envelopes.")

    def _converted(self) -> 'MDLSong':
        """A copy that keeps nothing as stored, to save as another format version (0.x / 1.x) than loaded."""
        song = self.copy()
        song._raw = {}
        song._loaded_states = None
        song._loaded_version = song.version
        song._track_token = object()
        song._bank_token = object()
        song._bank, song._bank_unused = [], frozenset()
        song._layout = [entry for entry in song._layout if isinstance(entry, tuple) and entry[0] not in _MODELLED]
        for pat in song.patterns:
            pat._mdl_stored = None
        return song  # type: ignore[return-value]  # (self, so song, is an MDLSong)

    def _build_file(self) -> bytes:
        if not 1 <= self.n_channels <= self.MAX_CHANNELS:
            raise ValueError(f"Invalid channel count {self.n_channels} (MDL supports 1-{self.MAX_CHANNELS}).")
        self._check_range("format version", self.version, 0, 0x1F)
        if len(self.instruments) > self.MAX_INSTRUMENTS:
            raise ValueError(f"MDL files hold at most {self.MAX_INSTRUMENTS} instruments.")
        if len(self.pattern_seq) > 0xFFFF:
            raise ValueError(f"MDL order lists hold at most 65535 orders ({len(self.pattern_seq)} given).")
        self._check_saved_orders(255)
        if self._v0:
            self._check_v0()
        if self._loaded_states is not None and self.version >> 4 != self._loaded_version >> 4:
            return self._converted()._build_file()
        self._non_ascii = False
        track_plan = self._track_plan()
        bank, numbers, bank_unchanged = self._bank_plan()
        payloads: dict[bytes, bytes | None] = {}
        payloads[b'IN'] = self._encode_info(len(self.pattern_seq))
        payloads[b'ME'] = self._encode_message() if self.message or 'ME' in self._raw or b'ME' in self._layout else None
        pa, tr, pn = self._encode_patterns(track_plan)
        payloads[b'PA'], payloads[b'TR'], payloads[b'PN'] = pa, tr, pn
        if not self._v0:
            payloads[b'II'] = self._encode_instruments(numbers)
            for kind in _ENV_KINDS:
                tag = _ENV_TAGS[kind]
                wanted = self._envelope_table(kind) or tag in self._layout
                payloads[tag] = self._encode_envelopes(kind) if wanted else None
        no_sa = b'SA' not in self._layout and not any(data for _, data in bank)     # (a damaged file)
        if bank_unchanged and 'IS' in self._raw and ('SA' in self._raw or no_sa) and self._raw.get('IS complete'):
            payloads[b'IS'], payloads[b'SA'] = self._raw['IS'], self._raw.get('SA')
        else:
            payloads[b'IS'] = (bytes([len(bank)]) + b''.join(header for header, _ in bank)
                               + self._raw.get('IS tail', b''))
            payloads[b'SA'] = b''.join(data for _, data in bank) + self._raw.get('SA tail', b'')
        if not bank and b'IS' not in self._layout:
            payloads[b'IS'] = payloads[b'SA'] = None
        order = _ORDER_V0 if self._v0 else _ORDER_V1
        layout = [entry for entry in self._layout if not isinstance(entry, bytes) or entry in order]
        present = {entry for entry in layout if isinstance(entry, bytes)}
        for tag in order:
            if tag in present or payloads.get(tag) is None:
                continue
            later = [i for i, entry in enumerate(layout) if isinstance(entry, bytes) and order.index(entry) > order.index(tag)]
            layout.insert(later[0] if later else len(layout), tag)
        out = bytearray(_MAGIC + bytes([self.version]))
        for idx, entry in enumerate(layout):
            if isinstance(entry, tuple):
                tag, length, payload = entry
                if idx < len(layout) - 1 or self._trailer:
                    length = len(payload)    # a chunk cut short by the end of the file: no longer last
                out += tag + struct.pack('<I', length) + payload
                continue
            payload = payloads.get(entry)
            if payload is None:
                payload = b'\x00' if entry in (b'VE', b'PE', b'FE', b'II', b'IS') else b''
            out += entry + struct.pack('<I', len(payload)) + payload
        if self._non_ascii:
            warnings.warn("Digitrakker shows text in code page 437: characters outside ASCII are saved as their "
                          "Latin-1 bytes and may look different there.", UserWarning, stacklevel=_user_stacklevel())
        return bytes(out + self._trailer)

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as a Digitrakker module (unchanged parts keep their stored bytes).

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        """
        super().save(fname, verbose, validate_samples=validate_samples)
