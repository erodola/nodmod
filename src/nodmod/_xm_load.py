"""XMSong's loader: reads FastTracker 2 modules (a mixin of :class:`~nodmod.XMSong`)."""

import contextlib
import warnings

from ._openmpt_ext import OpenMPTExtensions
from .effects import _UNNAMED_EFFECT_BASE
from ._song_util import _cut_sample_text, _planar_frames_to_load, _Padding
from .types import FileSource, Instrument, Pattern, XMNote, XMSample
from .xmsong import _decode_xm_sample, _FIELD_COUNT, _XMSongBase


_MAX_CHANNELS = 127


def xm_header_problem(data: bytes | bytearray, size: int | None = None) -> str | None:
    """Why an XM module is one ``load`` refuses for its header (None if it is not), as ``load`` words it.

    ``data`` may be only the start of a module of ``size`` bytes (default: all of it) holding its
    header (60 bytes and the size its header gives) and order list."""
    size = len(data) if size is None else size
    if len(data) < 80:
        return f"Invalid XM file (truncated header, {len(data)} bytes)."
    if bytes(data[:17]) != b'Extended Module: ':
        return f"Not an XM module. Magic string: {bytes(data[:17]).decode('latin-1')}."
    if data[37] != 0x1A:
        return "Invalid XM file format (header mismatch)."
    version = int.from_bytes(data[58:60], 'little')
    if version < 0x0104:
        return f"Unsupported XM version {version} (expected 0x0104)."
    if size < 60 + int.from_bytes(data[60:64], 'little'):
        return "Invalid XM file (truncated header)."
    n_channels = int.from_bytes(data[68:70], 'little')
    if not 1 <= n_channels <= _MAX_CHANNELS:
        return f"Invalid XM channel count {n_channels} (expected 1-{_MAX_CHANNELS})."
    n_instruments = int.from_bytes(data[72:74], 'little')
    if n_instruments > 256:
        return f"Too many instruments: {n_instruments} (expected 1-256)."
    song_length = int.from_bytes(data[64:66], 'little')
    if song_length > 256 or 80 + song_length > size:
        return f"Invalid XM order list length {song_length}."
    n_patterns = int.from_bytes(data[70:72], 'little')
    if n_patterns > 256:
        return f"Too many patterns: {n_patterns} (XM supports 1-256)."
    return None


def xm_pattern_problem(read, start: int, n_patterns: int, size: int) -> str | None:
    """Why the pattern headers of an XM module are ones ``load`` refuses (None if they are not), as ``load``
    words it. ``read(offset, length)`` gives the module's bytes, ``start`` is where its patterns start (60
    plus the header's size) and ``size`` its size. Only the 9-byte pattern headers are read."""
    pos = start
    for p in range(n_patterns):
        if pos + 9 > size:
            return None                     # (the file ends before this pattern: it and the rest load empty)
        header = read(pos, 9)
        header_len = int.from_bytes(header[:4], 'little')
        if not 9 <= header_len <= size - pos:
            return f"Invalid XM pattern header length {header_len} in pattern {p}."
        if header[4] != 0:
            return "Unsupported packing type (expected 0)."
        pos += header_len + int.from_bytes(header[7:9], 'little')
    return None


class _XMLoaderMixin(_XMSongBase):
    """XMSong's loading methods; composed into :class:`~nodmod.XMSong`."""

    def load(self, fname: 'FileSource', verbose: bool = False, *, filename: str | None = ""):
        """
        Loads a song from a standard XM file.

        :param fname: The module: a path, or a readable binary file object (read from its
            current position to the end).
        :param verbose: True to print progress messages (default: quiet).
        :param filename: For a file object, the name messages use (default: its ``name``).
        :return: None.
        """
        self._on_mutation()  # loading replaces all pattern data
        self.load_warnings = []
        if verbose:
            print(f'Loading {self._module_label(fname, filename)}... ', end='', flush=True)

        with contextlib.nullcontext(self._read_module(fname)) as data:
            problem = xm_header_problem(data)       # (what probe_file checks too)
            if problem is None:
                problem = xm_pattern_problem(lambda at, n: data[at:at + n], 60 + int.from_bytes(data[60:64], 'little'),
                                             int.from_bytes(data[70:72], 'little'), len(data))
            if problem is not None:
                raise NotImplementedError(problem)
            if len(data) < 80:
                raise NotImplementedError(f"Invalid XM file (truncated header, {len(data)} bytes).")

            # ----------------------------
            # Load fixed-size header data
            # ----------------------------

            header = data[:60]
            magic_string = header[:17].decode('latin-1')

            if magic_string != "Extended Module: ":  # non-standard xm file
                raise NotImplementedError(f"Not an XM module. Magic string: {magic_string}.")
            
            self.songname = header[17:37].decode('latin-1').rstrip(' \x00')
            self._name_padding = {
                'songname': self._padding_byte(header[17:37]),
                'tracker_name': self._padding_byte(header[38:58]),
            }
            self._name_fields = {'songname': bytes(header[17:37]), 'tracker_name': bytes(header[38:58])}

            if header[37] != 0x1A:
                raise NotImplementedError("Invalid XM file format (header mismatch).")
            
            self.tracker_name = header[38:58].decode('latin-1').rstrip(' \x00')
            
            version = int.from_bytes(header[58:60], byteorder='little', signed=False)
            if version < 0x0104:
                raise NotImplementedError(f"Unsupported XM version {version} (expected 0x0104).")
            
            # ----------------------------
            # Load variable-size header data
            # ----------------------------

            # Header size (4 bytes at offset 60) - relative to offset 60, not file start
            header_size = int.from_bytes(data[60:64], byteorder='little', signed=False)
            if len(data) < 60 + header_size:
                raise NotImplementedError("Invalid XM file (truncated header).")
            self._header_size = header_size if header_size < 276 else None

            # song restart position (where to loop back to)
            self.song_restart = int.from_bytes(data[66:68], byteorder='little', signed=False)

            # number of channels
            n_channels = int.from_bytes(data[68:70], byteorder='little', signed=False)
            if not 1 <= n_channels <= self.MAX_CHANNELS:
                raise NotImplementedError(
                    f"Invalid XM channel count {n_channels} (expected 1-{self.MAX_CHANNELS}).")
            self.n_channels = n_channels

            # number of instruments (note : some instruments may be empty)
            self.n_instruments = int.from_bytes(data[72:74], byteorder='little', signed=False)
            if self.n_instruments > 256:
                raise NotImplementedError(f"Too many instruments: {self.n_instruments} (expected 1-256).")
            self.instruments = [Instrument() for _ in range(self.n_instruments)]

            # 0 = Amiga frequency table; 1 = Linear frequency table
            self.flags = int.from_bytes(data[74:76], byteorder='little', signed=False)
            
            # speed / ticks per row
            self.default_speed = int.from_bytes(data[76:78], byteorder='little', signed=False)

            # tempo / BPM
            self.default_tempo = int.from_bytes(data[78:80], byteorder='little', signed=False)

            # ----------------------------
            # Load pattern preamble data
            # ----------------------------

            # song length in patterns
            song_length = int.from_bytes(data[64:66], byteorder='little', signed=False)
            if song_length > 256 or 80 + song_length > len(data):
                raise NotImplementedError(f"Invalid XM order list length {song_length}.")

            self.pattern_seq = [0] * song_length
            for p in range(song_length):
                self.pattern_seq[p] = data[80 + p]

            n_unique_patterns = int.from_bytes(data[70:72], byteorder='little', signed=False)
            if n_unique_patterns > 256:
                raise NotImplementedError(f"Too many patterns: {n_unique_patterns} (XM supports 1-256).")
            
            # ----------------------------
            # Load pattern data
            # ----------------------------

            def get_period(note_byte, pat_num, row, chan) -> str:

                note_val = note_byte & 0x7F

                if note_val == 0:
                    period_ = ''  # no note
                elif note_val <= 96:
                    # XM notes: 1=C-1, 2=C#1, ..., 12=B-1, 13=C-2, ...
                    note_idx = (note_val - 1) % 12
                    octave = (note_val - 1) // 12 + 1
                    period_ = f"{self.PERIOD_SEQ[note_idx]}{octave}"
                elif note_val == 97:
                    period_ = 'off'  # note off (key off)
                else:
                    # Invalid note values (98-127) - warn and ignore
                    if verbose:
                        warnings.warn(f"Non-standard note value {note_val} at pattern {pat_num}, row {row}, channel {chan}. Ignoring.")
                    period_ = ''

                return period_

            def get_instrument(instrument_byte, pat_num, row, chan) -> int:

                if instrument_byte > 256:
                    return 0  # Treat as "no instrument change"
                            
                return instrument_byte

            def get_volume(volume_byte) -> tuple[str, int]:

                volume_cmd = ''
                volume_val = 0
                cmd_nibble = volume_byte & 0xF0
                val_nibble = volume_byte & 0x0F

                # FastTracker 2 leaves 0x01-0x0F and 0x51-0x5F undefined in the
                # volume column, so non-standard bytes are treated as "no volume
                # data" rather than assigned guessed semantics.

                if volume_byte == 0:
                    pass  # Empty volume column, keep defaults
                elif volume_byte < 0x10:
                    pass  # Values 0x01-0x0F are undefined in XM, ignore them
                elif cmd_nibble >= 0x10 and cmd_nibble <= 0x40:  # set volume 0-64
                    volume_cmd = 'v'
                    volume_val = volume_byte - 0x10
                elif volume_byte == 0x50:
                    volume_cmd = 'v'
                    volume_val = 64
                elif volume_byte > 0x50 and volume_byte < 0x60:
                    pass  # Values 0x51-0x5F are undefined in XM, ignore them

                elif cmd_nibble == 0x60:  # volume slide down
                    volume_cmd = 'd'
                    volume_val = val_nibble

                elif cmd_nibble == 0x70:  # volume slide up
                    volume_cmd = 'c'
                    volume_val = val_nibble

                elif cmd_nibble == 0x80:  # fine volume slide down
                    volume_cmd = 'b'
                    volume_val = val_nibble

                elif cmd_nibble == 0x90:  # fine volume slide up
                    volume_cmd = 'a'
                    volume_val = val_nibble

                elif cmd_nibble == 0xA0:  # vibrato speed
                    volume_cmd = 'u'
                    volume_val = val_nibble

                elif cmd_nibble == 0xB0:  # vibrato depth
                    volume_cmd = 'h'
                    volume_val = val_nibble

                elif cmd_nibble == 0xC0:  # set panning position
                    volume_cmd = 'p'
                    volume_val = val_nibble * 4

                elif cmd_nibble == 0xD0:  # panning slide left
                    volume_cmd = 'l'
                    volume_val = val_nibble

                elif cmd_nibble == 0xE0:  # panning slide right
                    volume_cmd = 'r'
                    volume_val = val_nibble

                elif cmd_nibble == 0xF0:  # tone portamento
                    volume_cmd = 'g'
                    volume_val = val_nibble

                return volume_cmd, volume_val

            def get_efx_type(effect_byte, pat_num, row, chan) -> str:
                # Types 0-35 are written 0-9 and A-Z (FT2 uses 0-F, G, H, K, L, P, R, T
                # and X; other trackers some of the rest); later types have no letter.
                if effect_byte < len(self._EFFECT_LETTERS):
                    return self._EFFECT_LETTERS[effect_byte]
                return chr(_UNNAMED_EFFECT_BASE + effect_byte)

            def get_efx_param(effect_type, effect_param_byte):
                # For most effects, the parameter is the full byte (00-FF), e.g. B1A
                #
                # For effects E and X, the parameter byte is split into two nibbles:
                #   - High nibble: sub-effect type
                #   - Low nibble: actual parameter (0-F)
                #
                # Effect E sub-effects (from xm.txt):
                #   E1x - Fine porta up
                #   E2x - Fine porta down
                #   E3x - Set gliss control
                #   E4x - Set vibrato control
                #   E5x - Set finetune
                #   E6x - Set loop begin/loop
                #   E7x - Set tremolo control
                #   E9x - Retrig note
                #   EAx - Fine volume slide up
                #   EBx - Fine volume slide down
                #   ECx - Note cut
                #   EDx - Note delay
                #   EEx - Pattern delay
                #
                # Effect X sub-effects:
                #   X1x - Extra fine porta up
                #   X2x - Extra fine porta down
                #
                if effect_type == "E" or effect_type == "X":
                    sub_effect = (effect_param_byte >> 4) & 0x0F
                    param = effect_param_byte & 0x0F
                    return f"{sub_effect:01X}{param:01X}"
                else:
                    return f"{effect_param_byte:02X}"

            self.patterns = []

            # Pattern data starts at offset 60 + header_size
            pattern_data = memoryview(data)[60 + header_size:]   # (not copied: small parts are, below)
            cur_pat_idx = 0

            for p in range(n_unique_patterns):
                if cur_pat_idx + 9 > len(pattern_data):
                    # The file ends before this pattern: it and the rest are empty.
                    self.load_warnings.append(
                        f"The file ends before pattern {p}; {self._range_text('pattern', p, n_unique_patterns - 1)} empty.")
                    for _ in range(p, n_unique_patterns):
                        self.patterns.append(self._empty_pattern(64))
                    break

                # Header: length (4 bytes, normally 9), packing type, row count, packed size.
                header_len = int.from_bytes(pattern_data[cur_pat_idx:cur_pat_idx + 4], byteorder='little', signed=False)
                if not 9 <= header_len <= len(pattern_data) - cur_pat_idx:
                    raise NotImplementedError(f"Invalid XM pattern header length {header_len} in pattern {p}.")
                if pattern_data[cur_pat_idx + 4] != 0:
                    raise NotImplementedError("Unsupported packing type (expected 0).")

                # A row count of 0 means 64 (FT2 reads it so).
                n_rows = int.from_bytes(pattern_data[cur_pat_idx+5:cur_pat_idx+7], byteorder='little', signed=False) or 64
                # each pattern has a different size in bytes due to packing
                pattern_data_size = int.from_bytes(pattern_data[cur_pat_idx+7:cur_pat_idx+9], byteorder='little', signed=False)

                # Only the stored cells are kept; the grid is built when first used (see Pattern._from_cells).
                cells: dict[int, dict[int, XMNote]] = {}
                chunk_start = cur_pat_idx + header_len  # longer headers: skip the extra bytes (the header stores its own length)
                chunk_end = chunk_start + pattern_data_size
                if chunk_end > len(pattern_data):
                    self.load_warnings.append(f"The file ends inside pattern {p}; the rest of it is empty.")
                chunk = bytes(pattern_data[chunk_start:chunk_end])
                chunk_len = len(chunk)
                pos = 0  # where the next cell starts
                # A cell is at most 5 bytes; bytes past the packed size read as 0, as in FT2.
                next_byte = iter(bytes(chunk) + bytes(5)).__next__

                # Cells are stored row by row: every channel of row 0, then row 1, ...
                # Each starts with a byte: with bit 7 set, it says which fields follow
                # (bit 0 note, 1 instrument, 2 volume, 3 effect, 4 parameter); otherwise
                # it is the note and all four other fields follow.
                for r in range(n_rows):
                    for c in range(self.n_channels):
                        if pos >= chunk_len:
                            break
                        packed_byte = next_byte()
                        if packed_byte & 0x80:
                            flags = packed_byte
                            if not flags & 0x1F:
                                pos += 1
                                continue                  # an empty cell
                            pos += 1 + _FIELD_COUNT[flags & 0x1F]
                            note_byte = next_byte() if flags & 0x01 else None
                        else:
                            flags = 0x1E
                            pos += 5
                            note_byte = packed_byte
                        period = get_period(note_byte, p, r, c) if note_byte is not None else ''
                        instrument = get_instrument(next_byte(), p, r, c) if flags & 0x02 else 0
                        volume_cmd, volume_val = get_volume(next_byte()) if flags & 0x04 else ('', -1)
                        effect = get_efx_type(next_byte(), p, r, c) if flags & 0x08 else ''
                        if flags & 0x10:
                            param_byte = next_byte()
                            if effect == '' and not flags & 0x08:
                                effect = '0'  # a parameter without an effect byte is arpeggio
                            if effect != '':
                                effect = f"{effect}{get_efx_param(effect, param_byte)}"
                        elif effect != '':
                            # Packed cells may omit a zero parameter byte (FT2 and nodmod's
                            # own writer do). Normalize to the canonical 3-char form, e.g. 'C00'.
                            effect = f"{effect}{get_efx_param(effect, 0)}"

                        if instrument or period or effect or volume_cmd:
                            cells.setdefault(c, {})[r] = XMNote(instrument, period, effect, volume_cmd, volume_val)

                self.patterns.append(Pattern._from_cells(n_rows, self.n_channels, XMNote, cells))
                cur_pat_idx += header_len + pattern_data_size

            # ----------------------------
            # Load instrument data
            # ----------------------------

            # Each instrument has a variable-size header. If n_samples > 0,
            # an extended header with sample mapping and envelopes follows.
            
            instrument_data = pattern_data[cur_pat_idx:]
            padding = _Padding(len(instrument_data))
            cur_inst_idx = 0
            instruments_complete = True

            for i in range(self.n_instruments):
                if cur_inst_idx + 29 > len(instrument_data):
                    self.load_warnings.append(
                        f"The file ends before instrument {i + 1}; {self._range_text('instrument', i + 1, self.n_instruments)} empty.")
                    instruments_complete = False
                    break
                try:
                    # Read instrument header size (4 bytes)
                    inst_header_size = int.from_bytes(
                        instrument_data[cur_inst_idx:cur_inst_idx + 4], 
                        byteorder='little', signed=False
                    )
                
                    # Store original header size for round-trip saving
                    self.instruments[i]._header_size = inst_header_size
                
                    # Instrument name (22 bytes at offset +4)
                    name_bytes = bytes(instrument_data[cur_inst_idx + 4:cur_inst_idx + 26])
                    self.instruments[i].name = name_bytes.decode('latin-1').rstrip('\x00')
                
                    # Instrument type at offset +26 (officially "always 0", but often random)
                    self.instruments[i]._type = instrument_data[cur_inst_idx + 26]
                
                    # Number of samples in this instrument (2 bytes at offset +27)
                    n_samples = int.from_bytes(
                        instrument_data[cur_inst_idx + 27:cur_inst_idx + 29], 
                        byteorder='little', signed=False
                    )
                
                    if verbose:
                        print(f"Instrument {i + 1}: '{self.instruments[i].name}' ({n_samples} samples)")
                    if n_samples == 0 and inst_header_size > 29:
                        # (saved back as stored: players read the writing tracker from such fields)
                        self.instruments[i]._empty_tail = bytes(
                            instrument_data[cur_inst_idx + 29:cur_inst_idx + inst_header_size])
                
                    # Total bytes to skip for this instrument (header + sample headers + sample data)
                    total_inst_size = inst_header_size
                
                    if n_samples > 0:
                        # Extended header follows (starting at offset +29)
                        ext_offset = cur_inst_idx + 29
                    
                        # Sample header size (4 bytes) - size of each sample header that follows
                        sample_header_size = int.from_bytes(
                            instrument_data[ext_offset:ext_offset + 4], 
                            byteorder='little', signed=False
                        )
                    
                        self._decode_instrument_body(self.instruments[i], bytes(instrument_data[ext_offset + 4:ext_offset + 234]))

                        # ----------------------------
                        # Load sample data
                        # ----------------------------
                    
                        # Pre-allocate sample slots for this instrument
                        self.instruments[i].samples = [XMSample() for _ in range(n_samples)]
                    
                        # Calculate total size: instrument header + all sample headers + all sample data
                        # Sample headers follow the instrument header
                        # Sample data follows all sample headers
                        sample_headers_start = cur_inst_idx + inst_header_size
                        total_sample_data_size = 0
                    
                        # First pass: read all sample headers and calculate total data size
                        sample_lengths = []  # Store lengths for second pass
                        sample_is_16bit = []  # Store bit depth for second pass
                    
                        for s in range(n_samples):
                            sample_hdr_offset = sample_headers_start + s * sample_header_size
                        
                            header_sample, sample_length, is_16bit = self._decode_sample_header(
                                bytes(instrument_data[sample_hdr_offset:sample_hdr_offset + 40]))
                            self.instruments[i].samples[s] = header_sample

                            sample_lengths.append(sample_length)
                            sample_is_16bit.append(is_16bit)
                            total_sample_data_size += sample_length
                    
                        # Second pass: read sample data (comes after all sample headers)
                        sample_data_start = sample_headers_start + n_samples * sample_header_size
                        sample_data_offset = 0
                    
                        for s in range(n_samples):
                            sample = self.instruments[i].samples[s]
                            sample_length = sample_lengths[s]
                            is_16bit = sample_is_16bit[s]
                        
                            if sample_length == 0:
                                continue
                        
                            data_start = sample_data_start + sample_data_offset
                            sample_data_offset += sample_length
                            width = 2 if is_16bit else 1
                            channels = sample.n_channels
                            frames = sample_length // (width * channels)
                            if sample_length % (width * channels):
                                self.load_warnings.append(
                                    f"Sample {s + 1} of instrument {i + 1} ends in a partial frame. "
                                    "The incomplete frame is discarded.")
                            available = len(instrument_data) - data_start
                            kept = _planar_frames_to_load(frames, available, width, channels, padding)
                            if kept < frames:
                                self.load_warnings.append(
                                    _cut_sample_text(f"Sample {s + 1} of instrument {i + 1}", frames, kept))
                            elif available < sample_length:
                                self.load_warnings.append(
                                    f"Sample {s + 1} of instrument {i + 1} is cut short by the end of the file; "
                                    "the missing part is silent.")
                            # Keep each plane at its original offset even when padding was limited.
                            size = kept * width
                            offsets = (data_start + ch * frames * width for ch in range(channels))
                            planes = tuple(bytes(instrument_data[at:at + size]) for at in offsets)
                            sample._pending = (_decode_xm_sample, (planes, size, is_16bit), kept)

                        total_inst_size = inst_header_size + n_samples * sample_header_size + total_sample_data_size
                
                    # Move to next instrument
                    cur_inst_idx += total_inst_size
                except IndexError:
                    self.instruments[i] = Instrument()
                    self.load_warnings.append(
                        f"The file ends inside instrument {i + 1}; {self._range_text('instrument', i + 1, self.n_instruments)} empty.")
                    instruments_complete = False
                    break

            # What follows the last sample is kept as stored and written back after the saved
            # file's samples: OpenMPT stores its song text, MIDI configuration, pattern and channel
            # names, plugins and extension blocks there (see _openmpt_ext).
            tail = bytes(instrument_data[cur_inst_idx:]) if instruments_complete else b''
            self._openmpt_ext = OpenMPTExtensions(tail, self.n_instruments, self.n_channels) if tail else None
            if self._openmpt_ext is not None and self._openmpt_ext.properties is not None:
                self._openmpt_ext.properties.attach(self.instruments, self._openmpt_settings)

        if verbose:
            print('done.')
