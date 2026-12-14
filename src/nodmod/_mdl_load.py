"""MDLSong's loader: reads Digitrakker modules (a mixin of :class:`~nodmod.MDLSong`)."""

from __future__ import annotations

import array
import struct

from .song import _decode_padded as _decode_text, _frames_to_load, _Padding, _PATTERN_REPEAT_SLACK, _REPEAT_FACTOR
from .types import FileSource, Pattern, Sample
from .mdlsong import (
    _BankEntry, _decode_bank_data, _decode_track, _ENV_KINDS, _ENV_POINTS, _ENV_SIZE, _ENV_TAGS, _info_channels,
    _INFO_SIZE, _MDLSongBase, _MODELLED, _padded, _RANGE_SIZE, _read_chunks, mdl_header_problem, MDLEnvelope,
    MDLInstrument, MDLNote, MDLSample
)


class _MDLLoaderMixin(_MDLSongBase):
    """MDLSong's loading methods; composed into :class:`~nodmod.MDLSong`."""

    # Loading --------------------------------------------------------------------------

    def load(self, fname: FileSource, verbose: bool = False, *, filename: str | None = ""):
        """Load a Digitrakker module.

        ``fname`` is a path or a readable binary file object, read from its current position to
        the end. ``filename`` names a file object in messages (default: its ``name``).
        """
        self._on_mutation()
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)
        data = self._read_module(fname)
        problem = mdl_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a Digitrakker module: {problem}.")
        try:
            self._load_data(data)
        except (IndexError, struct.error, KeyError) as exc:      # a damaged file nodmod's checks missed
            raise NotImplementedError(f"Damaged Digitrakker module: {exc!r}.") from None
        if verbose:
            print('done.')

    def _load_data(self, data: bytes) -> None:
        self.load_warnings = []
        self.version = self._loaded_version = data[4]
        chunks, self._trailer = _read_chunks(data)
        first: dict[bytes, bytes] = {}
        self._layout = []
        complete: set[bytes] = set()
        for tag, length, payload in chunks:
            if tag in _MODELLED and tag not in first:
                first[tag] = payload
                self._layout.append(tag)
                if len(payload) < length:
                    self.load_warnings.append(f"The {tag.decode('latin-1')} chunk is cut short by the end of the file.")
                else:
                    complete.add(tag)
            else:
                self._layout.append((tag, length, payload))
        if self._v0:          # chunks version 0 files do not have: kept as stored, not read
            self._layout = [(tag, len(first[tag]), first.pop(tag)) if tag in (b'II', b'VE', b'PE', b'FE') else tag
                            for tag in self._layout]
        else:
            self._layout = [(tag, len(first[tag]), first.pop(tag)) if tag == b'PN' else tag for tag in self._layout]
        self._raw = {tag.decode(): payload for tag, payload in first.items() if tag in complete}
        self._track_token = object()
        self._bank_token = object()
        self.artist = ''

        info = first[b'IN']
        self._read_info(info)
        message = first.get(b'ME')
        self.message = (message.split(b'\x00', 1)[0].decode('latin-1').replace('\r', '\n')
                        if message is not None else '')
        self._read_patterns(first.get(b'PA'), first.get(b'TR'), first.get(b'PN'), len(data))
        self._read_info_channels(info)
        for kind in _ENV_KINDS:
            self._read_envelopes(kind, first.get(_ENV_TAGS[kind]))
        padding = self._read_bank(first.get(b'IS'), first.get(b'SA'))
        if self._v0:
            self._instruments_from_bank(padding)
        else:
            self._read_instruments(first.get(b'II'), padding)
        self._loaded_pattern_names = self._padded_pattern_names()
        while self.pattern_names and not self.pattern_names[-1]:
            self.pattern_names.pop()
        self._loaded_states = {tag: self._chunk_state(tag) for tag in _MODELLED}
        self._mdl_loaded_patterns = len(self.patterns)
        self._mdl_loaded_channels = self._n_channels
        self._on_mutation()

    def _read_info(self, info: bytes) -> None:
        self.songname = _decode_text(info[:32])
        self.artist = _decode_text(info[32:52])
        n_orders, self.restart_position = struct.unpack_from('<2H', info, 52)
        self.global_volume, self.initial_speed, self.initial_tempo = info[56:59]
        self._setup_raw = bytes(info[59:91])
        if len(info) >= _INFO_SIZE + n_orders:
            self.pattern_seq = list(info[_INFO_SIZE:_INFO_SIZE + n_orders])
            self._names_at = _INFO_SIZE + n_orders
        else:
            self.load_warnings.append(f"The IN chunk is too short for its {n_orders} orders; the song has none.")
            self.pattern_seq = []
            self._names_at = _INFO_SIZE

    def _read_info_channels(self, info: bytes) -> None:
        """Channel settings and names (once the channel count is known)."""
        n_channels = self._n_channels
        at = self._names_at
        for ch in range(32):
            value = self._setup_raw[ch]
            self.channel_panning[ch] = value & 0x7F
            self.channel_enabled[ch] = not value & 0x80
            self.channel_names[ch] = _decode_text(info[at + 8 * ch:at + 8 * ch + 8])
            if ch >= n_channels:
                self._reset_channel(ch)        # past the song's channels: kept as stored, not modelled
        written = max(_info_channels(self._setup_raw), 0)
        self._raw['IN names'] = written
        self._raw['IN tail'] = bytes(info[at + 8 * written:])

    def _read_patterns(self, pa: bytes | None, tr: bytes | None, pn: bytes | None, size: int) -> None:
        """Read the patterns and tracks of a file of ``size`` bytes.

        Patterns name their tracks by number, and many may name one: each naming makes a note of its own for
        every cell the track gives, so the notes count, up to ``_REPEAT_FACTOR`` (4) times the file's size plus
        ``_PATTERN_REPEAT_SLACK`` (64 Ki) in all (a 10-byte track can give 256 notes).

        :raises NotImplementedError: Past that.
        """
        tracks = [b'']
        if tr is not None and len(tr) >= 2:
            count = struct.unpack_from('<H', tr)[0]
            pos = 2
            for idx in range(count):
                length = struct.unpack_from('<H', _padded(tr[pos:pos + 2], 2))[0]
                tracks.append(tr[pos + 2:pos + 2 + length])
                pos += 2 + length
            self._raw['TR tail'] = tr[pos:]
        self._tracks = tracks
        records = []
        n_channels = _info_channels(self._setup_raw)
        if pa is not None and len(pa) >= 1:
            pos = 1
            for p_idx in range(pa[0]):
                if self._v0:
                    stored, n_rows, header = 32, 64, None
                else:
                    header = _padded(pa[pos:pos + 18], 18)
                    stored, n_rows = header[0], header[1] + 1
                    pos += 18
                refs = struct.unpack(f'<{stored}H', _padded(pa[pos:pos + 2 * stored], 2 * stored))
                pos += 2 * stored
                records.append((n_rows, refs, header))
                for ch, ref in enumerate(refs[:32]):
                    if ref:
                        n_channels = max(n_channels, ch + 1)
            self._raw['PA tail'] = pa[pos:]
        self._n_channels = n_channels = max(1, n_channels)
        decoded: dict[tuple[int, int], dict] = {}
        notes_left = _REPEAT_FACTOR * size + _PATTERN_REPEAT_SLACK
        self.patterns = []
        self.pattern_names = []
        for p_idx, (n_rows, refs, header) in enumerate(records):
            keys: dict[int, dict] = {}
            for ch, ref in enumerate(refs[:n_channels]):
                if not ref or ref >= len(tracks):
                    continue
                cells = decoded.get((ref, n_rows))
                if cells is None:
                    cells = decoded[(ref, n_rows)] = _decode_track(tracks[ref], n_rows)
                if cells:
                    keys[ch] = cells
                    notes_left -= len(cells)
            if notes_left < 0:
                raise NotImplementedError(
                    f"Damaged module: its patterns name tracks that give more than {_REPEAT_FACTOR} times the "
                    f"file's {size} bytes plus {_PATTERN_REPEAT_SLACK} notes in all.")
            grid = {ch: {row: MDLNote(key[1], key[0], key[3], key[4], key[2]) for row, key in cells.items()}
                    for ch, cells in keys.items()}
            pat = Pattern._from_cells(n_rows, n_channels, MDLNote, grid)
            pat._mdl_stored = (self._track_token, n_rows, n_channels, refs, header, keys)
            self.patterns.append(pat)
            if header is not None:
                self.pattern_names.append(_decode_text(header[2:18]))
        if self._v0 and pn is not None:
            self.pattern_names = [_decode_text(pn[16 * i:16 * i + 16]) for i in range(len(self.patterns))]
        if not self.patterns:
            self.load_warnings.append("The file stores no patterns.")

    def _read_envelopes(self, kind: str, raw: bytes | None) -> None:
        table: dict[int, MDLEnvelope] = {}
        records: dict[int, bytes] = {}
        if raw is not None and len(raw) >= 1:
            for idx in range(raw[0]):
                record = raw[1 + _ENV_SIZE * idx:1 + _ENV_SIZE * (idx + 1)]
                if len(record) < _ENV_SIZE or record[0] > 63:
                    continue
                env = MDLEnvelope()
                tick = -record[1]
                for n in range(_ENV_POINTS):
                    x, y = record[1 + 2 * n], record[2 + 2 * n]
                    if not x:
                        break
                    tick += x
                    env.nodes.append((tick, y))
                flags, loop = record[31], record[32]
                env.sustain_point, env.sustain, env.loop = flags & 0x0F, bool(flags & 0x10), bool(flags & 0x20)
                env.loop_start, env.loop_end = loop & 0x0F, loop >> 4
                table[record[0]] = env
                records[record[0]] = bytes(record)
        setattr(self, f"{kind}_envelopes", table)
        self._raw[f'{kind} records'] = {number: (records[number], env._fields()) for number, env in table.items()}

    def _read_bank(self, info: bytes | None, data: bytes | None) -> _Padding:
        """The IS records and their data, in file order (the data follows in the same order). Returns the
        load's budget (see ``_Padding``), for the samples the instruments make of them."""
        self._bank = []
        width = 57 if self._v0 else 59
        pos = 1
        sa = data or b''
        padding = _Padding(len(info or b'') + len(sa))     # (silent frames, cut short or not stored, count too)
        cursor = 0
        if info is not None and len(info) >= 1:
            for idx in range(info[0]):
                if pos >= len(info) or info[pos] == 0 or pos + 57 > len(info):
                    break
                header = info[pos:pos + width]
                record = _padded(header, width)
                number = record[0]
                if self._v0:
                    rate = struct.unpack_from('<H', record, 41)[0]
                    at = 43
                else:
                    rate = struct.unpack_from('<I', record, 41)[0]
                    at = 45
                length, loop_start, loop_length = struct.unpack_from('<3I', record, at)
                volume, flags = record[at + 12], record[at + 13]
                pos += width
                wide = bool(flags & 1)
                packed = bool(flags & 0x0C)
                frames = min(length // 2 if wide else length, 0x10000000)
                left = len(sa) - cursor
                taken = b''
                what = f"Sample {number}"
                if data is None:
                    if frames:
                        self.load_warnings.append(f"{what} has no data (the file has no SA chunk); it is silent.")
                        frames = _frames_to_load(frames, 0, 2 if wide else 1, padding)
                elif packed:
                    frames = min(frames, left * 8)
                    if frames and left >= 8:
                        size = struct.unpack_from('<I', sa, cursor)[0]
                        if size >= 4:
                            taken = sa[cursor:cursor + 4 + size]
                            if len(taken) < 4 + size:
                                self.load_warnings.append(f"{what} is cut short by the end of the file; the rest "
                                                          "is silent.")
                            # A frame takes at least 5 bits (16-bit data: 13); a longer sample than its data
                            # can hold keeps only those frames.
                            held = -(-(len(taken) - 4) * 8 // (13 if wide else 5))
                            kept = _frames_to_load(frames, held * (2 if wide else 1), 2 if wide else 1, padding)
                            if kept < frames:
                                self.load_warnings.append(f"{what} claims {frames} frames, more than its packed "
                                                          f"data can hold; {kept} are loaded.")
                                frames = kept
                        else:
                            # Digitrakker stores packed data in whole 4-byte words: a smaller size is read as
                            # no data, and the next sample's data starts where this one's would.
                            self.load_warnings.append(f"{what}'s packed data claims {size} bytes (less than 4); "
                                                      "it is silent, and the next sample's data starts at its "
                                                      "size field.")
                            frames = _frames_to_load(frames, 0, 2 if wide else 1, padding)
                    elif frames:
                        self.load_warnings.append(f"{what} has no packed data; it is silent.")
                elif frames:
                    step = 2 if wide else 1
                    kept = _frames_to_load(frames, left, step, padding)
                    if kept < frames:
                        self.load_warnings.append(f"{what} claims {frames} frames, but the file ends after {kept}; "
                                                  "only those are loaded.")
                        frames = kept
                    taken = sa[cursor:cursor + frames * step]
                    if len(taken) < frames * step:
                        self.load_warnings.append(f"{what} is cut short by the end of the file; the rest is silent.")
                cursor += len(taken)
                looped = loop_length != 0
                if looped:
                    first = loop_start // 2 if wide else loop_start
                    end = (loop_start + loop_length) // 2 if wide else loop_start + loop_length
                    loop = (Sample.LOOP_PINGPONG if flags & 2 else Sample.LOOP_FORWARD, first, end - first)
                    if loop[2] <= 0:
                        loop = (Sample.LOOP_NONE, 0, 0)
                else:
                    loop = (Sample.LOOP_NONE, 0, 0)
                fields = (_decode_text(record[1:33]), _decode_text(record[33:41]), rate, wide) + loop
                self._bank.append(_BankEntry(bytes(header), number, fields, volume, bytes(taken), frames, wide,
                                             packed and bool(taken)))
        self._raw['IS tail'] = info[pos:] if info is not None else b''
        self._raw['SA tail'] = sa[cursor:]
        self._raw['IS complete'] = all(len(entry.header) == width for entry in self._bank)
        return padding

    def _sample_from_bank(self, ref: int | None, number: int, padding: _Padding | None = None) -> MDLSample:
        """A sample holding stored sample ``ref``'s bank part (None: none). With ``padding``, a stored sample
        that other samples hold too counts against the load's budget (see ``_Padding``): each decodes a
        waveform of its own."""
        smp = MDLSample()
        smp._mdl_ref = (self._bank_token, ref, number)
        if ref is None:
            return smp
        entry = self._bank[ref]
        (smp.name, smp.filename, smp.rate, smp.is_16bit, smp.loop_type, smp.repeat_point,
         smp.repeat_len) = entry.fields
        if entry.frames and padding is not None:
            padding.claim_stored(ref, entry.frames * (2 if entry.wide else 1))
        if entry.frames:
            smp._pending = (_decode_bank_data, (entry.data, entry.frames, entry.wide, entry.packed), entry.frames)
        else:
            smp.waveform = array.array('h' if entry.wide else 'b')
        return smp

    def _bank_numbers(self) -> dict[int, int]:
        """Each stored sample number's entry (the last one with that number)."""
        return {entry.number: idx for idx, entry in enumerate(self._bank)}

    def _instruments_from_bank(self, padding: _Padding | None = None) -> None:
        """Version 0: each stored sample ``n`` is instrument ``n``, one sample covering every note."""
        numbers = self._bank_numbers()
        self.instruments = [MDLInstrument() for _ in range(max(numbers, default=0))]
        for number, ref in numbers.items():
            smp = self._sample_from_bank(ref, number, padding)
            smp.volume = self._bank[ref].volume
            self.instruments[number - 1].samples.append(smp)
        self._bank_unused = frozenset(set(range(len(self._bank))) - set(numbers.values()))
        self._raw['II records'] = {}

    def _read_instruments(self, raw: bytes | None, padding: _Padding | None = None) -> None:
        numbers = self._bank_numbers()
        top = max(numbers, default=0)
        self.instruments = []
        records: dict[int, tuple] = {}
        used: set[int] = set()
        pos = 1
        if raw is not None and len(raw) >= 1:
            for _ in range(raw[0]):
                if pos + 2 > len(raw):
                    break
                number, n_samples = raw[pos], raw[pos + 1]
                size = 34 + _RANGE_SIZE * n_samples
                if number == 0 or pos + size > len(raw):
                    pos += size
                    continue
                record = bytes(raw[pos:pos + size])
                pos += size
                inst = MDLInstrument()
                inst.name = _decode_text(record[2:34])
                for k in range(n_samples):
                    rng = record[34 + _RANGE_SIZE * k:34 + _RANGE_SIZE * (k + 1)]
                    ref = numbers.get(rng[0]) if 1 <= rng[0] <= top else None
                    smp = self._sample_from_bank(ref, rng[0], padding)
                    self._apply_range(smp, rng)
                    inst.samples.append(smp)
                while len(self.instruments) < number:
                    self.instruments.append(MDLInstrument())
                self.instruments[number - 1] = inst
                records[number] = (record, self._instrument_state(inst))
        for inst in self.instruments:
            for smp in inst.samples:
                if smp._mdl_ref[1] is not None:
                    used.add(smp._mdl_ref[1])
        self._bank_unused = frozenset(set(range(len(self._bank))) - used)
        self._raw['II records'] = records
        self._raw['II tail'] = raw[pos:] if raw is not None else b''

    @staticmethod
    def _apply_range(smp: MDLSample, rng: bytes) -> None:
        smp.last_note, smp.volume = rng[1], rng[2]
        flags = rng[3]
        smp.volume_envelope, smp.use_volume, smp.volume_envelope_enabled = flags & 0x3F, bool(flags & 0x40), bool(flags & 0x80)
        smp.panning = rng[4]
        flags = rng[5]
        smp.panning_envelope, smp.use_panning, smp.panning_envelope_enabled = flags & 0x3F, bool(flags & 0x40), bool(flags & 0x80)
        smp.fadeout = struct.unpack_from('<H', rng, 6)[0]
        smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_sweep, smp.vibrato_type = rng[8:12]
        flags = rng[13]
        smp.pitch_envelope, smp.pitch_envelope_enabled = flags & 0x3F, bool(flags & 0x80)
        smp._mdl_range = bytes(rng)
