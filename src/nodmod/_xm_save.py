"""XMSong's writer: saves FastTracker 2 modules (a mixin of :class:`~nodmod.XMSong`)."""

import warnings

from ._openmpt_ext import instrument_block
from .playback import cell_columns
from .song import _check_fields, _encode_name, _user_stacklevel
from .types import FileTarget, XMNote
from .xmsong import _is_empty_cell, _XMSongBase


class _XMWriterMixin(_XMSongBase):
    """XMSong's saving methods; composed into :class:`~nodmod.XMSong`."""

    def save(self, fname: 'FileTarget', verbose: bool = False, *, validate_samples: bool = False) -> None:
        """
        Saves the song as a standard XM file.

        :param fname: Complete file path, or a writable binary file object (see also :meth:`to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _build_file(self) -> bytes | bytearray:
        """The bytes :meth:`save` writes."""
        # The order table holds 256 bytes (#291).
        self._check_order_count(len(self.pattern_seq))
        if len(self.instruments) > self.MAX_INSTRUMENTS:     # (a list edited directly: load refuses more)
            raise ValueError(f"XM files hold at most {self.MAX_INSTRUMENTS} instruments.")
        self._check_saved_orders(255)

        data = bytearray()

        def str_to_bytes_padded(s: str, max_len: int, pad: int = 0x00) -> bytes:
            """Convert string to bytes, truncating or padding as needed."""
            return _encode_name(s, max_len, pad)

        def volume_to_byte(vol_cmd: str, vol_val: int) -> int:
            """Convert volume command and value to XM volume byte."""
            if vol_cmd == '':
                return 0
            if vol_cmd == 'v':
                # XM set-volume bytes are a contiguous 0x10-0x50 range for values 0-64.
                return 0x10 + max(0, min(vol_val, 64))
            elif vol_cmd == 'd':  # volume slide down
                return 0x60 + vol_val
            elif vol_cmd == 'c':  # volume slide up
                return 0x70 + vol_val
            elif vol_cmd == 'b':  # fine volume slide down
                return 0x80 + vol_val
            elif vol_cmd == 'a':  # fine volume slide up
                return 0x90 + vol_val
            elif vol_cmd == 'u':  # vibrato speed
                return 0xA0 + vol_val
            elif vol_cmd == 'h':  # vibrato depth
                return 0xB0 + vol_val
            elif vol_cmd == 'p':  # set panning
                return 0xC0 + min(15, vol_val // 4)
            elif vol_cmd == 'l':  # panning slide left
                return 0xD0 + vol_val
            elif vol_cmd == 'r':  # panning slide right
                return 0xE0 + vol_val
            elif vol_cmd == 'g':  # tone portamento
                return 0xF0 + vol_val
            return 0

        # ----------------------------
        # Write XM header (60 bytes fixed + variable part)
        # ----------------------------

        # ID text (17 bytes)
        data += b'Extended Module: '
        
        # Module name (20 bytes, space-padded)
        data += self._name_field('songname')
        
        # Always 0x1A
        data += bytes([0x1A])
        
        # Tracker name (20 bytes, padded like the loaded file, else with spaces)
        data += self._name_field('tracker_name')
        
        # Version (2 bytes, little-endian: 0x0104 stored as 04 01)
        data += bytes([0x04, 0x01])
        
        # --- Variable header starts here (offset 60) ---
        
        # Header size (4 bytes) - size from this offset, which is 20 + 256 = 276; a shorter one as loaded, while
        # the order table it holds has room for the song's orders
        header_size = 276
        loaded_size = getattr(self, '_header_size', None)
        if loaded_size is not None and 20 + len(self.pattern_seq) <= loaded_size < 276:
            header_size = loaded_size
        data += header_size.to_bytes(4, byteorder='little')
        
        # Song length in pattern order table (2 bytes)
        data += len(self.pattern_seq).to_bytes(2, byteorder='little')
        
        _check_fields(lambda: "Song", ((name.replace('_', ' '), getattr(self, name), 0, 0xFFFF)
                                       for name in ('song_restart', 'flags', 'default_speed', 'default_tempo')))
        # Restart position (2 bytes)
        data += self.song_restart.to_bytes(2, byteorder='little')
        
        # Number of channels (2 bytes)
        if self.n_channels > self.FT2_CHANNELS:
            warnings.warn(f"This XM has {self.n_channels} channels: FastTracker 2 plays only {self.FT2_CHANNELS} "
                          "(most modern players play them all).", UserWarning, stacklevel=_user_stacklevel())
        data += self.n_channels.to_bytes(2, byteorder='little')
        
        # Number of patterns (2 bytes)
        data += len(self.patterns).to_bytes(2, byteorder='little')
        
        # Number of instruments (2 bytes)
        data += len(self.instruments).to_bytes(2, byteorder='little')
        
        # Flags (2 bytes)
        data += self.flags.to_bytes(2, byteorder='little')
        
        # Default speed (2 bytes)
        data += self.default_speed.to_bytes(2, byteorder='little')
        
        # Default tempo (2 bytes)
        data += self.default_tempo.to_bytes(2, byteorder='little')
        
        # Pattern order table (256 bytes)
        pattern_order = bytearray(256)
        for i, p in enumerate(self.pattern_seq):
            if i < 256:
                pattern_order[i] = p
        data += pattern_order[:header_size - 20]
        
        # ----------------------------
        # Write pattern data
        # ----------------------------
        
        empty_note = XMNote()
        for pat_idx, pat in enumerate(self.patterns):
            # Pack pattern data first to know the size
            packed_pattern = bytearray()
            # A loaded pattern whose grid is not built gives its stored cells and empty_note for the others.
            columns = cell_columns(pat, empty_note)

            for r in range(pat.n_rows):
                for c in range(pat.n_channels):
                    note = columns[c][r]
                    if note is empty_note or _is_empty_cell(note):
                        packed_pattern.append(0x80)   # an empty cell: a pack byte with no fields
                        continue
                    try:
                        note_byte = self._encode_note(note.period)
                        efx_type, efx_param = self._encode_effect(note.effect)
                    except ValueError as exc:
                        raise ValueError(f"Pattern {pat_idx}, row {r}, channel {c}: {exc}") from None
                    inst_byte = note.instrument_idx
                    vol_cmd = getattr(note, 'vol_cmd', '')
                    vol_val = getattr(note, 'vol_val', -1)
                    vol_byte = volume_to_byte(vol_cmd, vol_val)
                    
                    # Determine which fields are present (for packing)
                    has_note = note_byte != 0
                    has_inst = inst_byte != 0
                    has_vol = vol_byte != 0
                    has_efx = efx_type != 0
                    has_param = efx_param != 0
                    
                    # Decide whether to use packed or unpacked format
                    # Unpacked (5 bytes): write note, inst, vol, efx, param directly
                    # - Only valid when note_byte < 0x80 (otherwise conflicts with packed marker)
                    # - Makes sense when all 5 fields are non-zero
                    # Packed (1 + N bytes): write pack_byte followed by present fields
                    # - Saves space when some fields are zero
                    
                    all_fields_present = has_note and has_inst and has_vol and has_efx and has_param
                    can_use_unpacked = note_byte > 0 and note_byte < 0x80
                    
                    if all_fields_present and can_use_unpacked:
                        # Use unpacked format (5 bytes)
                        packed_pattern.append(note_byte)
                        packed_pattern.append(inst_byte)
                        packed_pattern.append(vol_byte)
                        packed_pattern.append(efx_type)
                        packed_pattern.append(efx_param)
                    else:
                        # Use packed format
                        pack_byte = 0x80
                        if has_note:
                            pack_byte |= 0x01
                        if has_inst:
                            pack_byte |= 0x02
                        if has_vol:
                            pack_byte |= 0x04
                        if has_efx:
                            pack_byte |= 0x08
                        if has_param:
                            pack_byte |= 0x10
                        
                        packed_pattern.append(pack_byte)
                        if has_note:
                            packed_pattern.append(note_byte)
                        if has_inst:
                            packed_pattern.append(inst_byte)
                        if has_vol:
                            packed_pattern.append(vol_byte)
                        if has_efx:
                            packed_pattern.append(efx_type)
                        if has_param:
                            packed_pattern.append(efx_param)
            
            # Pattern header (9 bytes)
            data += (9).to_bytes(4, byteorder='little')  # Pattern header length
            data += bytes([0])  # Packing type (always 0)
            data += pat.n_rows.to_bytes(2, byteorder='little')  # Number of rows
            data += len(packed_pattern).to_bytes(2, byteorder='little')  # Packed data size
            
            # Pattern data
            data += packed_pattern
        
        # ----------------------------
        # Write instrument data
        # ----------------------------
        
        for inst_idx, inst in enumerate(self.instruments, start=1):
            n_samples = len(inst.samples)
            
            if n_samples == 0:
                # Empty instrument: use stored header size for round-trip, default 29
                inst_header_size = inst._header_size if inst._header_size > 0 else 29
                data += inst_header_size.to_bytes(4, byteorder='little')
                data += str_to_bytes_padded(inst.name, 22)
                data += bytes([inst._type])  # Instrument type
                data += (0).to_bytes(2, byteorder='little')  # Number of samples
                # If original header was larger than 29, pad with zeros (or the sample header size)
                extra_bytes = inst_header_size - 29
                stored = getattr(inst, '_empty_tail', b'')
                if extra_bytes > 0 and len(stored) == extra_bytes:
                    data += stored                    # (as loaded: players read the writing tracker from it)
                elif extra_bytes > 0:
                    # Usually this is the sample header size field (4 bytes = 0x28000000 = 40)
                    data += (40).to_bytes(4, byteorder='little')
                    extra_bytes -= 4
                    if extra_bytes > 0:
                        data += bytes(extra_bytes)
            else:
                # Full instrument header (263 bytes typical)
                # Header size covers up to (but not including) sample headers
                inst_header_size = 263
                data += inst_header_size.to_bytes(4, byteorder='little')
                data += str_to_bytes_padded(inst.name, 22)
                data += bytes([inst._type])  # Instrument type
                data += n_samples.to_bytes(2, byteorder='little')
                
                # Extended header (234 bytes)
                sample_header_size = 40
                data += sample_header_size.to_bytes(4, byteorder='little')
                
                data += self._encode_instrument_body(inst, f"Instrument {inst_idx}")
                
                # --- Sample headers (40 bytes each) ---
                for sample_idx, sample in enumerate(inst.samples, start=1):
                    data += self._encode_sample_header(sample, f"Instrument {inst_idx} sample {sample_idx}")
                
                # --- Sample data (delta-encoded) ---
                for sample in inst.samples:
                    if sample.length == 0:
                        continue
                    data += self._sample_data_bytes(sample)

        ext = getattr(self, '_openmpt_ext', None)
        if ext is not None:   # after the last sample, where it was (see load)
            tail, warning = ext.for_save(self.instruments, self.n_channels, self._openmpt_settings)
            data += tail
        else:                 # (instruments copied from a song that has OpenMPT's properties)
            warning = instrument_block(self.instruments, None, self._openmpt_settings, can_add=False)[1]
        if warning:
            warnings.warn(warning, stacklevel=_user_stacklevel())

        return data
