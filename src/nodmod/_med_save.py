"""MEDSong's writer: saves MMD0 to MMD3 modules (a mixin of :class:`~nodmod.MEDSong`)."""

from __future__ import annotations

import array
import struct
import warnings

from typing import Any, Callable

from . import medsynth as _medsynth
from .medsynth import MEDSynth
from .playback import cell_columns
from .song import _encode_latin1, _user_stacklevel
from .types import FileTarget, Note, Pattern
from .medsong import (
    _ALL_COLUMNS, _BLOCK_INFO_SIZE, _cell_model, _command_table, _decode_cell, _decode_pcm, _delta_coded, _effect_bytes,
    _ENTRY_SIZE, _EXP_DROPPED, _EXP_POINTERS, _EXP_SIZE, _EXT_LOOP, _HEADER_SIZE, _ints_within, _is_int, _is_sequence,
    _loaded_body, _MAX_ENTRY_SIZE, _MAX_ORDERS, _MAX_ROWS, _MAX_TRACKS, _MEDSongBase, _NEW_EXT_SIZE, _NEW_FILE_ONLY,
    _NEW_INFO_SIZE, _NO_BLOCK, _note_tables, _OCTAVE_PARTS, _PAGE_COLUMNS, _pcm_bytes, _PLAIN_TYPES, _PSEQ_HEAD,
    _SECTIONS_MAX, _SEQ_SKIP, _SONG_SIZE, FLAG_VOLHEX, MEDNote, MEDSample, MEDSequence, TYPE_16BIT, TYPE_DELTA,
    TYPE_HYBRID, TYPE_PACKED, TYPE_STEREO, TYPE_SYNTH
)


class _MEDWriterMixin(_MEDSongBase):
    """MEDSong's saving methods; composed into :class:`~nodmod.MEDSong`."""

    # Saving --------------------------------------------------------------------------

    def save(self, fname: FileTarget, verbose: bool = False, *, validate_samples: bool = False) -> None:
        """Save the song as an OctaMED module (MMD0 to MMD3, as ``version`` says).

        Unchanged parts keep their stored bytes. While every structure keeps its
        size, the edits are written in place and the rest of the file is kept as
        it is; otherwise the file is stored anew, without the parts nodmod cannot
        place again (other songs of a multi-song file, MIDI dumps, ARexx and
        MIDI command settings, track names, effect groups, the command pages past
        the third of a resized block), with a warning for each.

        MMD0 and MMD1 files hold one play sequence, without a name or commands:
        a song with more play sequences, or with play sequence commands (which
        change how it plays), raises ``ValueError``; its play sequence's name,
        the tracks' panning and the volumes of tracks past 16 are dropped with a
        warning.

        :param fname: Complete file path, or a writable binary file object (see also :meth:`~nodmod.Song.to_bytes`).
        :param verbose: True to print progress messages (default: quiet).
        :param validate_samples: When True, fail early if any sample loop
            metadata is out of bounds (see :meth:`validate_samples`).
        :return: None.
        """
        super().save(fname, verbose, validate_samples=validate_samples)

    def _check_save(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version not in (0, 1, 2, 3):
            raise ValueError(f"Invalid version {self.version!r} (0-3 for MMD0-MMD3).")
        self._check_sequences()
        self._check_range("tempo value", self.med_tempo, 0, 0xFFFF)     # (0 plays as the lowest tempo)
        self._check_range("speed", self._speed, 0, 255)                 # (0 plays as 1)
        self._check_range("flags", self.flags, 0, 255)
        self._check_range("flags2", self.flags2, 0, 255)
        self._check_range("play transpose", self.play_transpose, -128, 127)
        layout = self._layout()
        if self.n_channels > _MAX_TRACKS[self.version] and any(
                self._stored_tracks(pat) > max(_MAX_TRACKS[self.version], getattr(pat, '_med_tracks', 0)
                                               if getattr(pat, '_med_width', 0) == layout else 0)
                for pat in self.patterns if self._pattern_is_stored(pat)):    # (blocks loaded so keep theirs)
            raise ValueError(f"MMD{self.version} blocks have at most {_MAX_TRACKS[self.version]} tracks.")
        for idx, pat in enumerate(self.patterns):
            loaded = getattr(pat, '_med_raw', None)
            if loaded is not None and loaded[0] == pat.n_rows and getattr(pat, '_med_width', 0) == layout:
                continue                       # loaded so (up to 4096 rows): kept
            if pat.n_rows > _MAX_ROWS[self.version] and self._pattern_is_stored(pat):
                raise ValueError(f"Pattern {idx}: MMD{self.version} blocks have at most {_MAX_ROWS[self.version]} "
                                 f"rows ({pat.n_rows}).")
        if self.version == 0:
            for idx, pat in enumerate(self.patterns):
                if self._pattern_is_stored(pat) and self._has_pages(note for _, _, note in pat._cells_by_channel()):
                    raise ValueError(f"Pattern {idx}: MMD0 blocks have no command pages (effect2-effect4); clear "
                                     "them or save as MMD1 or later.")
        for idx, smp in enumerate(self.samples, start=1):
            where = f"Sample {idx}: "
            self._check_name(smp.name, where)
            for what, value, lo, hi in (("volume", smp.volume, 0, 64), ("transpose", smp.transpose, -128, 127),
                                        ("finetune", smp.finetune, 0, 15), ("hold", smp.hold, 0, 255),
                                        ("decay", smp.decay, 0, 255), ("default pitch", smp.default_pitch, 0, 255),
                                        ("MIDI channel", smp.midi_channel, 0, 255),
                                        ("MIDI preset", smp.midi_preset, 0, 255)):
                value = self._check_range(f"{where}{what}", value, lo, hi)
            self._check_loop_ints(smp.repeat_point, smp.repeat_len)
            if not (0 <= smp.repeat_point <= 0xFFFFFFFF and 0 <= smp.repeat_len <= 0xFFFFFFFF):
                raise ValueError(f"{where}invalid loop ({smp.repeat_point}, {smp.repeat_len}).")
            kind = smp.instrument_type
            if isinstance(kind, bool) or not isinstance(kind, int):
                raise TypeError(f"{where}instrument_type is an int, not {type(kind).__name__}.")
            kind = self._check_range(f"{where}instrument type", kind, -0x8000, 0x7FFF)
            frames = smp._frame_count()
            right = smp.waveform_right if '_pending' not in smp.__dict__ else None
            if not frames and right is not None and len(right):
                raise ValueError(f"{where}a right channel without a left one (set waveform first).")
            if frames and kind >= 0 and (bool(smp.is_16bit) != bool(kind & TYPE_16BIT)
                                         or bool(smp.is_stereo) != bool(kind & TYPE_STEREO)):
                raise ValueError(f"{where}is_16bit ({smp.is_16bit!r}) and is_stereo ({smp.is_stereo!r}) must match "
                                 f"instrument type {kind:#x} (flag 0x10 16-bit, 0x20 stereo).")
            synth = smp.__dict__.get('_synth') if not frames else None
            if synth is not None:            # (a sound set or read; stored as checked here, see medsynth)
                if not isinstance(synth, MEDSynth):
                    raise TypeError(f"{where}synth is a MEDSynth or None, not {type(synth).__name__}.")
                synth._check(where)
            if not frames and kind in (TYPE_SYNTH, TYPE_HYBRID) and (smp.is_16bit or smp.is_stereo):
                raise ValueError(f"{where}a synthetic or hybrid instrument is 8-bit and mono (its sample too): "
                                 f"is_16bit ({smp.is_16bit!r}) and is_stereo ({smp.is_stereo!r}) must be False.")
            if smp.is_opaque and smp.__dict__.get('_synth') is None and kind != getattr(smp, '_med_kind', kind):
                # (a synthetic or hybrid sound read or set is checked against its type when stored: see medsynth)
                raise ValueError(f"{where}the type of an instrument kept as stored cannot change (it is "
                                 f"{smp._med_kind}); give it a waveform to make it a sample.")
            if getattr(smp, '_med_instr', None) is not None and self._data_unchanged(smp):
                continue                     # the data and type as loaded: saved as stored
            parts = _OCTAVE_PARTS.get(kind & 0x0F) if kind >= 0 else None
            if frames and (kind < 0 or kind & TYPE_PACKED or kind & 0x0F not in _PLAIN_TYPES
                           or (parts and frames % ((1 << parts) - 1))):
                raise ValueError(f"{where}instrument type {kind} does not hold a sample of {frames} frames (0 holds "
                                 "any; 1-6 multi-octave data that splits into its octaves; flags 0x10 16-bit, "
                                 "0x20 stereo).")
            if frames > self.MAX_SAMPLE_BYTES:
                raise ValueError(f"{where}{frames} bytes long (at most {self.MAX_SAMPLE_BYTES}).")
            if not frames or _loaded_body(smp) is not None:
                continue                     # (data as loaded, not decoded yet: nothing to check)
            channels = [smp.waveform] + ([smp.waveform_right] if smp.waveform_right is not None else [])
            for data in channels:
                code = getattr(data, 'typecode', 'b')
                if code not in ('b', 'h'):
                    raise ValueError(f"{where}OctaMED samples are 8-bit or 16-bit (array('b') or array('h')).")
                if not isinstance(data, array.array):
                    try:
                        array.array('b', data)
                    except (OverflowError, TypeError) as exc:
                        raise ValueError(f"{where}8-bit sample values are integers from -128 to 127 "
                                         f"({exc}).") from None
            if len(channels) > 1 and (len(channels[1]) != frames or getattr(channels[1], 'typecode', 'b')
                                      != getattr(channels[0], 'typecode', 'b')):
                raise ValueError(f"{where}the right channel must have the left one's length and width.")
            wide = getattr(smp.waveform, 'typecode', 'b') == 'h'
            stereo = len(channels) > 1 and frames > 0
            if bool(kind & TYPE_16BIT) != wide or bool(kind & TYPE_STEREO) != stereo:
                raise ValueError(f"{where}instrument type {kind:#x} does not match its data ({'16' if wide else '8'}-bit "
                                 f"{'stereo' if stereo else 'mono'}): flag 0x10 is 16-bit, 0x20 stereo.")

    def _check_sequences(self) -> None:
        """The play sequences and sections this version can store, and the tracks' volumes and panning."""
        version = self.version
        sequences = self.sequences
        if not isinstance(sequences, list) or not 1 <= len(sequences) <= self._MAX_SEQUENCES:
            raise ValueError(f"Invalid play sequences: a list of 1-{self._MAX_SEQUENCES} MEDSequence.")
        blocks = 255 if version < 2 else _SEQ_SKIP - 1          # the blocks an order can name
        for k, seq in enumerate(sequences):
            if not isinstance(seq, MEDSequence):
                raise TypeError(f"Play sequence {k} is a {type(seq).__name__}, not a MEDSequence.")
            for what, values, top in (('order_list_raw', seq.order_list_raw, 0xFFFF),
                                      ('pattern_seq', seq.pattern_seq, blocks)):
                if not _ints_within(values, 0, top):
                    if _is_sequence(values):
                        bad = next(((i, v) for i, v in enumerate(values) if not _is_int(v)), None)
                        if bad is not None and what == 'pattern_seq':           # (#314)
                            raise TypeError(f"Play sequence {k}: order {bad[0]} is {bad[1]!r}, which cannot be saved: "
                                            f"an order names a block by its index, an int.")
                        if bad is not None:                                     # (#321)
                            raise TypeError(f"Play sequence {k}: order_list_raw entry {bad[0]} is {bad[1]!r}, which "
                                            f"cannot be saved: a stored entry is an int from 0 to {top}.")
                    if what == 'pattern_seq' and _is_sequence(values) and all(   # ints, one out of range (#291)
                            _is_int(v) for v in values):
                        i, block = next((i, v) for i, v in enumerate(values) if not 0 <= v <= top)
                        raise ValueError(f"Play sequence {k}: order {i} names block {block}, which cannot be saved: "
                                         f"MMD{version} orders name blocks 0-{top}.")
                    raise ValueError(f"Play sequence {k}: {what} is a list of ints from 0 to {top}"
                                     f"{f' (MMD{version} orders name blocks 0-255)' if top == 255 else ''}.")
            if not _is_sequence(seq.commands):
                raise ValueError(f"Play sequence {k}: commands is a list of (position, command, extra bytes).")
            for entry in seq.commands:
                if not _is_sequence(entry) or len(entry) != 3 or not all(
                        isinstance(v, int) and not isinstance(v, bool) for v in entry[:2]) \
                        or not 0 <= entry[0] < 0xFFFF or not 0 <= entry[1] <= 255 \
                        or not isinstance(entry[2], (bytes, bytearray)) or len(entry[2]) > 255:
                    raise ValueError(f"Play sequence {k}: invalid command {entry!r} (position 0-65534, command "
                                     "0-255, up to 255 extra bytes).")
        for what, values, lo, hi in (('track volumes', self._track_vols, 0, 255),
                                     ('track panning', self._track_pans, -128, 127)):
            if not _ints_within(values, lo, hi):
                raise ValueError(f"Invalid {what} {values!r}: ints from {lo} to {hi}.")
        if not _ints_within(self.sections, 0, 0xFFFF):
            raise ValueError(f"Invalid sections {self.sections!r}: a list of play sequence indices (0-65535).")
        if version < 2:
            if len(self.sequences) != 1 or list(self.sections) != [0]:
                raise ValueError(f"MMD{version} files hold one play sequence (the song has {len(self.sequences)}, "
                                 f"sections {list(self.sections)!r}); save as MMD2 or MMD3 (version = 2).")
            seq = list(self.pattern_seq)
            if len(seq) > _MAX_ORDERS:
                raise ValueError(f"OctaMED order lists hold at most {_MAX_ORDERS} orders ({len(seq)} given).")
            if self.sequences[0].commands:
                raise ValueError(f"MMD{version} files store no play sequence commands (stop, jump), which change how "
                                 "the song plays; clear them (sequences[0].commands = []) or save as MMD2 or MMD3 "
                                 "(version = 2).")
            return
        if len(self.sections) > _SECTIONS_MAX:
            raise ValueError(f"Invalid sections: at most {_SECTIONS_MAX} play sequence indices "
                             f"({len(self.sections)} given).")
        for k, seq in enumerate(self.sequences):
            try:
                self._check_sequence_name(seq.name)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"Play sequence {k}: {exc}") from None
            _encode_latin1(seq.name, f"Play sequence {k}'s name")
            if len(self._sequence_orders(seq)) > 0xFFFF:
                raise ValueError(f"Play sequence {k}: OctaMED play sequences hold at most 65535 entries, naming "
                                 f"blocks 0-32767.")

    # A save plan: every structure to store, in the order a new file holds them, as
    # ``key -> (size, build(place, inplace), size in place)``. ``place`` maps keys to offsets;
    # ``inplace`` is True when the structures go where the loaded file has them (the size in
    # place differs only for a structure the end of the file cuts short, kept as it is).

    def _build_file(self) -> bytes:
        """The module's bytes: the loaded file with the changed structures written in place when they all
        keep their size, else a new file."""
        self._check_save()
        if self.version < 2:
            dropped = ["the play sequence's name"] if self.sequences[0].name else []
            if any(self._track_pans):
                dropped.append("the tracks' panning")
            if any(volume != 64 for volume in self._track_vols[16:]):
                dropped.append("the volumes of tracks past 16")
            if dropped:
                warnings.warn(f"MMD{self.version} files do not store {' or '.join(dropped)}: saving drops "
                              f"{'it' if len(dropped) == 1 else 'them'} (MMD2 and MMD3 files store "
                              f"{'it' if len(dropped) == 1 else 'them'}).", UserWarning, stacklevel=_user_stacklevel())
        if self.version == 0:
            self._warn_mmd0_drops()
        plan = self._plan()
        regions = self._regions
        kept = {key for key, entry in plan.items() if entry[2] != _NEW_FILE_ONLY or key in regions}
        if self._image and not self.was_packed and kept == set(regions) \
                and all(plan[key][2] == regions[key][1] for key in kept):
            out = bytearray(self._image)
            place = {key: at for key, (at, _) in regions.items()}
            blobs = {key: plan[key][1](place, True) for key in kept}
            for key, blob in blobs.items():
                at = place[key]
                if out[at:at + len(blob)] != blob:
                    out[at:at + len(blob)] = blob
            # Structures that overlap in the file must agree; else the file is stored anew.
            if all(out[place[key]:place[key] + len(blob)] == blob for key, blob in blobs.items()):
                return bytes(out)
        return self._rebuild(plan)

    def _warn_mmd0_drops(self) -> None:
        """MMD0 blocks have no block information: warn of what saving drops of a block loaded or made with one."""
        dropped: dict[str, list[str]] = {}
        for idx, pat in enumerate(self.patterns):
            if not self._pattern_is_stored(pat):
                continue
            pages = getattr(pat, '_med_pages', None) or ()
            if any(page is not None and any(page) for page in pages[len(_PAGE_COLUMNS):]):
                dropped.setdefault(f"the command pages past the first {len(_PAGE_COLUMNS)}", []).append(str(idx))
            if self._has_cmdext(pat):
                dropped.setdefault("the command data (with it, hexadecimal volumes of 0-127 become volumes of "
                                   "0-64)" if self.flags & FLAG_VOLHEX else "the command data", []).append(str(idx))
            if any(getattr(pat, '_med_name', None) or b'') or any(getattr(pat, '_med_hlmask', None) or b''):
                dropped.setdefault("the names and highlighted rows", []).append(str(idx))
        if dropped:
            what = '; '.join(f"{name} of block(s) {', '.join(blocks)}" for name, blocks in dropped.items())
            warnings.warn(f"MMD0 blocks store no block information: saving drops {what} (MMD1 to MMD3 files "
                          "store it).", UserWarning, stacklevel=_user_stacklevel())

    def _rebuild(self, plan: dict) -> bytes:
        """A new file: the structures one after the other, at even offsets."""
        dropped = [what for name, what in _EXP_DROPPED.items() if self._exp_pointer(name)]
        if self._image and self._hdr_raw[51] and self._exp_raw and "the file's other songs" not in dropped:
            dropped.insert(0, "the file's other songs")
        if any(len(getattr(pat, '_med_pages', ()) or ()) > len(_PAGE_COLUMNS) and getattr(pat, '_med_raw', None)
               and (pat.n_rows, self._stored_tracks(pat)) != pat._med_raw[:2]
               for pat in self.patterns if self._pattern_is_stored(pat)):
            dropped.append(f"the command pages past the first {len(_PAGE_COLUMNS)} of resized blocks")
        capped = [str(slot + 1) for slot in range(self.SAMPLES) if ('instr', slot) in plan
                  and getattr(self.samples[slot], '_med_capped', False) and plan[('instr', slot)][0] == 0]
        unplayable = [str(idx) for idx in getattr(self, '_unplayable', ())
                      if idx < len(self.patterns) and not self._pattern_is_stored(self.patterns[idx])]
        if unplayable:
            dropped.append(f"block(s) {', '.join(unplayable)} (too large to play)")
        if capped:
            dropped.append(f"instrument(s) {', '.join(capped)} (cut short by the end of the file, or naming data "
                           "past it)")
        if (self._ext_count and self._ext_size > _MAX_ENTRY_SIZE) or (
                self._info_count and self._info_size > _MAX_ENTRY_SIZE):
            dropped.append(f"the instrument extension bytes past {_MAX_ENTRY_SIZE} per instrument")
        if dropped:
            warnings.warn(f"Saving this OctaMED file anew drops {', '.join(dropped)} (nodmod keeps them only "
                          "while every structure keeps its size).", UserWarning, stacklevel=_user_stacklevel())
        place: dict[tuple, int] = {}
        pos = 0
        keys = list(plan)
        for n, (key, (length, _, _)) in enumerate(plan.items()):
            if length:                      # (an empty structure is not stored: pointers to it are 0)
                place[key] = pos
                # A block's command data arrays lie one after the other (see _plan_block); what follows them
                # starts at an even offset again.
                pos += length
                after = keys[n + 1] if n + 1 < len(keys) else ()
                if key[0] != 'cx' or after[:2] != ('cx', key[1]):
                    pos += pos & 1
        out = bytearray(pos)
        for key, (length, build, _) in plan.items():
            if not length:
                continue
            blob = build(place, False)
            assert len(blob) == length, key
            out[place[key]:place[key] + length] = blob
        struct.pack_into('>I', out, 4, len(out))
        return bytes(out)

    @staticmethod
    def _pointer(place: dict, inplace: bool, key: tuple, raw: int) -> int:
        """A pointer to a structure: where it is placed, else the stored value in place (0 in a new file)."""
        if key in place:
            return place[key]
        return raw if inplace else 0

    def _plan(self) -> dict[tuple, tuple[int, Callable[[dict, bool], bytes], int]]:
        plan: dict[tuple, tuple[int, Callable[[dict, bool], bytes], int]] = {}

        def add(key: tuple, size: int, build: Callable[[dict, bool], bytes], inplace_size: int | None = None) -> None:
            plan[key] = (size, build, size if inplace_size is None else inplace_size)

        def fixed(blob: bytes) -> Callable[[dict, bool], bytes]:
            return lambda place, inplace: blob

        version = self.version
        stored = [idx for idx, pat in enumerate(self.patterns) if self._pattern_is_stored(pat)]
        loaded_blocks = len(getattr(self, '_block_ptrs', ()))
        n_blocks = max(stored[-1] + 1 if stored else 0, min(loaded_blocks, len(self.patterns)))
        slots = self._slot_count()
        changes = [self._sample_changes(slot) for slot in range(self.SAMPLES)]
        ext_size, ext_count, info_size, info_count = self._extension_layout(slots)
        names = self._songname_bytes()
        anno = self._exp_extra.get('anno', b'')
        need_exp = bool(self._exp_raw or not self._image or ext_count or info_count or names or anno)

        def header(place: dict, inplace: bool) -> bytes:
            out = bytearray(self._hdr_raw or bytes(_HEADER_SIZE))
            out[:4] = f"MMD{version}".encode('ascii')
            for at, key in ((8, ('song',)), (16, ('blockarr',)), (24, ('smplarr',)), (32, ('exp',))):
                stored_at = struct.unpack_from('>I', out, at)[0]
                pointer = self._pointer(place, inplace, key, stored_at)
                if key == ('blockarr',) and not pointer and not inplace:
                    pointer = place[('song',)]     # no blocks: an empty array, which must still lie in the file
                struct.pack_into('>I', out, at, pointer)
            if not inplace:
                out[51] = 0                  # no other songs
            return bytes(out)
        add(('header',), _HEADER_SIZE, header)
        add(('song',), _SONG_SIZE, lambda place, inplace: self._song_bytes(changes, n_blocks, slots, ext_size,
                                                                           ext_count, place, inplace))
        if version >= 2:
            self._plan_play_sequences(add)
        if need_exp:
            layout = (ext_size, ext_count, info_size, info_count)
            # A new file stores entries of at most 64 bytes (a damaged size can claim 65535 per entry).
            new_layout = (min(ext_size, _MAX_ENTRY_SIZE), ext_count, min(info_size, _MAX_ENTRY_SIZE), info_count)
            kept = len(self._exp_raw) if self._exp_raw else _EXP_SIZE
            if kept < _EXP_SIZE:
                # The end of the file cuts the expansion structure short: kept so while what it lacks is zeros.
                blob = self._exp_bytes({key: at for key, (at, _) in self._regions.items()}, True, layout, names, anno)
                kept = _EXP_SIZE if any(blob[kept:]) else kept
            add(('exp',), _EXP_SIZE, lambda place, inplace: self._exp_bytes(
                place, inplace, layout if inplace else new_layout, names, anno)[:kept if inplace else _EXP_SIZE], kept)
            for key, size, count, new_size, entries in (
                    (('iext',), ext_size, ext_count, new_layout[0], self._ext_bytes(changes, ext_size, ext_count)),
                    (('iinfo',), info_size, info_count, new_layout[2],
                     self._info_bytes(changes, info_size, info_count))):
                if count:
                    cut = b''.join(entries[k:k + new_size] for k in range(0, len(entries), size)) \
                        if new_size < size else entries
                    loaded = self._regions.get(key)
                    if loaded is not None and loaded[1] < len(entries) and not any(entries[loaded[1]:]):
                        entries = entries[:loaded[1]]     # cut short by the end of the file: kept so in place
                    def entry_bytes(place: dict, inplace: bool, entries: bytes = entries, cut: bytes = cut) -> bytes:
                        return entries if inplace else cut
                    add(key, len(cut), entry_bytes, len(entries))
            if names:
                add(('songname',), len(names), fixed(names))
            if anno:
                add(('anno',), len(anno), fixed(anno))
            for name in ('rgb', 'ninfo'):
                raw = self._exp_extra.get(name)
                if raw is not None:
                    add((name,), len(raw), fixed(raw))
            for k, raw in enumerate(self._mmdinfo):
                def mmdinfo(place: dict, inplace: bool, k: int = k, raw: bytes = raw) -> bytes:
                    if len(raw) < 4:
                        return raw
                    nxt = self._pointer(place, inplace, ('mmdinfo', k + 1), struct.unpack_from('>I', raw)[0])
                    if inplace or len(raw) < 12:
                        return struct.pack('>I', nxt) + raw[4:]
                    # A new file stores the length kept (less than the stored one when the file was cut short).
                    return struct.pack('>I', nxt) + raw[4:8] + struct.pack('>I', len(raw) - 12) + raw[12:]
                add(('mmdinfo', k), len(raw), mmdinfo)
        if n_blocks:
            # A block the file does not store, before one it stores, points past the end of the file: players
            # read a block at a pointer of 0 (the file's header) and skip one they cannot reach.
            add(('blockarr',), 4 * n_blocks, lambda place, inplace: b''.join(
                struct.pack('>I', self._pointer(place, inplace, ('block', idx),
                                                self._loaded_pointer('_block_ptrs', idx)) or (0 if inplace else _NO_BLOCK))
                for idx in range(n_blocks)))
        for idx in stored:
            self._plan_block(add, idx, self.patterns[idx])
        if slots:
            add(('smplarr',), 4 * slots, lambda place, inplace: b''.join(
                struct.pack('>I', self._pointer(place, inplace, ('instr', slot),
                                                self._loaded_pointer('_sample_ptrs', slot)))
                for slot in range(slots)))
        for slot in range(slots):
            self._plan_instrument(add, slot)
        return plan

    def _kept_size(self, key: tuple, blob: bytes, fill: int = 0) -> int | None:
        """The size in place of a structure the end of the file cut short, while what it lacks is ``fill`` bytes
        (zeros, by default)."""
        loaded = self._regions.get(key)
        if loaded is not None and loaded[1] < len(blob) and all(value == fill for value in blob[loaded[1]:]):
            return loaded[1]
        return None

    def _add_blob(self, add: Callable, key: tuple, blob: bytes, fill: int = 0) -> None:
        kept = self._kept_size(key, blob, fill)
        add(key, len(blob), lambda place, inplace: blob[:kept] if inplace and kept is not None else blob, kept)

    def _track_settings(self) -> tuple[list[int], list[int] | None]:
        """MMD2/MMD3: the tracks' volumes and panning to store (None: no panning, as loaded)."""
        n = self.n_channels
        vols = list(self._track_vols) if ('trackvols',) in self._regions and self._track_vols \
            else (list(self._track_vols) + [64] * n)[:n]
        pans: list[int] | None = list(self._track_pans)
        if ('trackpans',) not in self._regions:
            pans = None if self._image and not any(self._track_pans) else (list(self._track_pans) + [0] * n)[:n]
        # One count gives both lists' length: one the end of the file cut short is stored whole (full volume,
        # centred), so that no other structure's bytes are read as its own.
        count = max(len(vols), len(pans) if pans is not None else 0)
        vols += [64] * (count - len(vols))
        if pans is not None:
            pans += [0] * (count - len(pans))
        return vols, pans

    def _plan_play_sequences(self, add: Callable) -> None:
        """MMD2/MMD3: the play sequence table, the play sequences and their commands, the sections, and the
        tracks' volumes and panning."""
        sequences = self.sequences
        regions = self._regions
        as_loaded = self._loaded_play
        # A play sequence the file lacks (a pointer of 0, or past its end), still empty, stays so in place.
        absent = [('pseq', k) not in regions and not seq.name and not seq.pattern_seq and not seq.order_list_raw
                  and not seq.commands and bool(as_loaded) and len(sequences) == as_loaded[1] for k, seq in
                  enumerate(sequences)]
        table_region = regions.get(('pseqarr',))
        size = 4 * len(sequences)
        if table_region is None:
            table_kept = _NEW_FILE_ONLY if all(absent) and self._image else None
        else:
            table_kept = table_region[1] if table_region[1] < size and all(absent[table_region[1] // 4:]) else None
        add(('pseqarr',), size, lambda place, inplace: b''.join(
            struct.pack('>I', self._pointer(place, inplace, ('pseq', k), self._loaded_pointer('_pseq_ptrs', k)))
            for k in range(len(sequences)))[:table_kept if inplace and table_kept is not None else None], table_kept)
        for k, seq in enumerate(sequences):
            stored = self._pseq_raw.get(k, b'')
            orders = self._sequence_orders(seq)
            head = bytearray(stored[:_PSEQ_HEAD].ljust(_PSEQ_HEAD, b'\x00'))
            if stored[:32].split(b'\x00', 1)[0].decode('latin-1') != seq.name:
                head[:32] = _encode_latin1(seq.name, 'Play sequence name').ljust(32, b'\x00')
            struct.pack_into('>H', head, 40, len(orders))
            entries = struct.pack(f'>{len(orders)}H', *orders)
            commands_at = struct.unpack_from('>I', head, 32)[0]
            loaded = self._pcmd_raw.get(k)
            if loaded is not None and loaded[0] == seq.commands:
                table = loaded[1]
            elif seq.commands:
                table = _command_table(seq.commands)
            else:
                table = b''

            def build(place: dict, inplace: bool, head: bytearray = head, entries: bytes = entries, k: int = k,
                      commands_at: int = commands_at) -> bytes:
                out = bytearray(head)
                struct.pack_into('>I', out, 32, self._pointer(place, inplace, ('pcmd', k), commands_at))
                return bytes(out) + entries
            blob = bytes(head) + entries
            kept = _NEW_FILE_ONLY if absent[k] else self._kept_size(('pseq', k), blob)
            add(('pseq', k), len(blob), (lambda place, inplace, build=build, kept=kept:
                                         build(place, inplace)[:kept] if inplace and kept is not None
                                         else build(place, inplace)), kept)
            if table:
                region = self._regions.get(('pcmd', k))
                stored = self._image[region[0]:region[0] + region[1]] if region is not None else b''
                kept = len(stored) if loaded is not None and table is loaded[1] and stored != table else None
                add(('pcmd', k), len(table), (lambda place, inplace, table=table, stored=stored, kept=kept:
                                              stored if inplace and kept is not None else table), kept)
        if self.sections or ('sections',) in regions:
            self._add_blob(add, ('sections',), struct.pack(f'>{len(self.sections)}H', *self.sections))
        vols, pans = self._track_settings()
        region = regions.get(('trackvols',))
        if region is not None and not region[1] and as_loaded and self._track_vols == as_loaded[2]:
            # A table past the end of the file stays so in place; a new file stores the volumes played.
            add(('trackvols',), len(vols), lambda place, inplace, blob=bytes(vols): b'' if inplace else blob, 0)
        elif vols:
            self._add_blob(add, ('trackvols',), bytes(vols), 64)
        if pans or ('trackpans',) in regions:
            self._add_blob(add, ('trackpans',), bytes(value & 0xFF for value in pans or ()))

    def _loaded_pointer(self, name: str, idx: int) -> int:
        ptrs = getattr(self, name, ())
        return ptrs[idx] if idx < len(ptrs) else 0

    def _plan_block(self, add: Callable, idx: int, pat: Pattern) -> None:
        version = self.version
        tracks = self._stored_tracks(pat)
        body = self._encode_block(pat, idx, tracks)
        head = 2 if version == 0 else 8
        stored = getattr(pat, '_med_raw', None)
        loaded = self._regions.get(('block', idx))
        raw_info = 0
        if loaded is not None and version >= 1 and getattr(pat, '_med_width', (3,))[0] == 4 and loaded[1] >= 8:
            raw_info = struct.unpack_from('>I', self._image, loaded[0] + 4)[0]
        kept = None              # the size of a block the end of the file cut short, while unchanged
        if stored is not None and loaded is not None and getattr(pat, '_med_cut', False) and body is stored[2] \
                and pat.n_rows == stored[0] and tracks == stored[1]:
            kept = loaded[1]

        def block(place: dict, inplace: bool) -> bytes:
            if version == 0:
                out = bytes([tracks, pat.n_rows - 1]) + body
            else:
                out = struct.pack('>HHI', tracks, pat.n_rows - 1,
                                  self._pointer(place, inplace, ('binfo', idx), raw_info)) + body
            return out[:kept] if inplace and kept is not None else out
        add(('block', idx), head + len(body), block, kept)
        if version == 0:
            return
        info_raw = getattr(pat, '_med_info', None)
        mask = getattr(pat, '_med_hlmask', None)
        name = getattr(pat, '_med_name', None)
        # Command pages and command data store the same bytes in MMD1 to MMD3: kept across those versions.
        pages, cmdext = self._encode_pages(pat, idx, tracks, self._same_pages(pat, tracks))
        if info_raw is None and not pages and cmdext is None:
            return
        page_ptrs = list(getattr(pat, '_med_page_ptrs', ()) or ())
        cx_ptrs = list(getattr(pat, '_med_cx_ptrs', ()) or ())
        info_fields = struct.unpack_from('>IIIII', (info_raw or b'').ljust(20, b'\x00'))

        def info(place: dict, inplace: bool) -> bytes:
            out = bytearray((info_raw or b'').ljust(_BLOCK_INFO_SIZE, b'\x00'))
            struct.pack_into('>II', out, 0, self._pointer(place, inplace, ('hlmask', idx), info_fields[0]),
                             self._pointer(place, inplace, ('bname', idx), info_fields[1]))
            if not inplace:
                struct.pack_into('>I', out, 8, len(name) if name else 0)
            struct.pack_into('>II', out, 12, self._pointer(place, inplace, ('ptable', idx), info_fields[3]),
                             self._pointer(place, inplace, ('cxtable', idx), info_fields[4]))
            return bytes(out)
        add(('binfo', idx), _BLOCK_INFO_SIZE, info)
        if mask is not None:
            size = (pat.n_rows + 31) // 32 * 4
            loaded_mask = self._regions.get(('hlmask', idx))
            blob = mask[:size].ljust(size, b'\x00')
            add(('hlmask', idx), size, lambda place, inplace: blob[:len(mask)] if inplace else blob,
                len(mask) if loaded_mask is not None and stored is not None and pat.n_rows == stored[0] else None)
        if name:
            add(('bname', idx), len(name), lambda place, inplace: name)
        if pages or ('ptable', idx) in self._regions:
            table_head = getattr(pat, '_med_ptable_head', b'') or bytes(4)

            size = 4 + 4 * len(pages)
            loaded_table = self._regions.get(('ptable', idx))
            table_kept = loaded_table[1] if loaded_table and loaded_table[1] < size \
                and len(pages) == len(page_ptrs) else None

            def table(place: dict, inplace: bool) -> bytes:
                # (in place, the count stays as stored: past 256, nodmod loads the first 256 pages)
                count = table_head[:2] if inplace and len(pages) == len(page_ptrs) and len(table_head) == 4 \
                    else struct.pack('>H', len(pages))
                out = bytearray(count + table_head[2:4])
                for k in range(len(pages)):
                    stored_at = page_ptrs[k] if k < len(page_ptrs) else 0
                    out += struct.pack('>I', self._pointer(place, inplace, ('page', idx, k), stored_at))
                return bytes(out[:table_kept] if inplace and table_kept is not None else out)
            add(('ptable', idx), size, table, table_kept)
            for k, page in enumerate(pages):
                if page is not None:
                    self._add_blob(add, ('page', idx, k), page)
        if cmdext is not None:
            size = 4 * len(cmdext)
            loaded_table = self._regions.get(('cxtable', idx))
            ext_kept = loaded_table[1] if loaded_table and loaded_table[1] < size \
                and len(cmdext) == len(cx_ptrs) else None

            def ext_table(place: dict, inplace: bool) -> bytes:
                out = b''.join(struct.pack('>I', self._pointer(place, inplace, ('cx', idx, k),
                                                               cx_ptrs[k] if k < len(cx_ptrs) else 0))
                               for k in range(len(cmdext)))
                return out[:ext_kept] if inplace and ext_kept is not None else out
            add(('cxtable', idx), size, ext_table, ext_kept)
            # A new file stores the arrays one after the other (see _rebuild): the block's, then those of the
            # pages it stores (one it lacked as zeros), so that reading them from the first, one for each page
            # stored, finds each page's own; then those of the pages it does not store.
            run = [0] + [k + 1 for k, page in enumerate(pages) if page is not None]
            zeros = bytes(pat.n_rows * tracks)
            for k in run + [k for k in range(1, len(cmdext)) if k not in run]:
                array_bytes = cmdext[k]
                if array_bytes is not None:
                    self._add_blob(add, ('cx', idx, k), array_bytes)
                elif k in run:
                    add(('cx', idx, k), len(zeros), lambda place, inplace: zeros, _NEW_FILE_ONLY)

    def _block_columns(self, pat: Pattern, tracks: int) -> list[dict[int, Note]]:
        """Each stored track's cells by row (only the cells a block not built yet stores)."""
        stored = pat._stored_cells()
        if stored is not None:
            return [dict(stored.get(ch, {})) for ch in range(tracks)]
        return [{row: cell for row, cell in enumerate(pat.data[ch])} if ch < len(pat.data) else {}
                for ch in range(tracks)]

    def _encode_pages(self, pat: Pattern, idx: int, tracks: int,
                      same_shape: bool) -> tuple[list[bytes | None], list[bytes | None] | None]:
        """A block's command pages (each page's cells, 2 bytes each; None: not stored) and command data
        (a byte per cell of the block and of each page; None: none), as stored: pages and data the block
        keeps unchanged keep their bytes."""
        rows = pat.n_rows
        size = rows * tracks
        loaded_pages = list(getattr(pat, '_med_pages', ()) or ()) if same_shape else []
        built = pat._stored_cells() is None
        columns = self._block_columns(pat, tracks) if built or not same_shape else None
        used = 0
        if columns is not None:
            for column in columns:
                for cell in column.values():
                    for k, name in enumerate(_PAGE_COLUMNS):
                        if getattr(cell, name):
                            used = max(used, k + 1)
        count = max(used, len(loaded_pages) if same_shape else min(len(loaded_pages), used),
                    len(getattr(pat, '_med_page_ptrs', ()) or ()) if same_shape else 0)
        pages: list[bytes | None] = []
        for k in range(count):
            stored = loaded_pages[k] if k < len(loaded_pages) else None
            if k >= len(_PAGE_COLUMNS):
                pages.append(self._moved(pat, stored, 2) if stored is not None else None)
                continue
            if columns is None:
                pages.append(stored if stored is not None or not same_shape else None)
                continue
            name = _PAGE_COLUMNS[k]
            out = bytearray(2 * size)
            for ch, column in enumerate(columns):
                for row, cell in column.items():
                    effect = getattr(cell, name)
                    if effect and row < rows:
                        try:
                            command, param = _effect_bytes(self._canonical_effect(effect))
                        except ValueError as exc:
                            raise ValueError(f"Pattern {idx}, row {row}, channel {ch}: {exc}") from None
                        out[2 * (row * tracks + ch):2 * (row * tracks + ch) + 2] = bytes([command, param])
            blob = bytes(out)
            # A page loaded without (a pointer of 0) stays so while empty.
            pages.append(None if stored is None and not any(blob) and (k >= used or k < len(loaded_pages)) else blob)
        while pages and pages[-1] is None and len(pages) > len(getattr(pat, '_med_page_ptrs', ()) or ()):
            pages.pop()
        if getattr(pat, '_med_cmdext', None) is None:
            if self._vol7bit and getattr(pat, '_med_raw', None) is None:
                return pages, [bytes(size) for _ in range(1 + len(pages))]     # (a new block of such a song)
            return pages, None
        current = self._current_cmdext(pat, tracks)
        return pages, [current[k] if k < len(current) else bytes(size) for k in range(1 + len(pages))]

    def _current_cmdext(self, pat: Pattern, tracks: int) -> list[bytes | None]:
        """A block's command data as saved, for its cells as they are now: an array for the block's own cells,
        then one for each command page, in the order of the page table (see ``_load_block_info``; None: an array
        the file lacks, as zeros). A cell keeps its extra byte while it keeps its command on its page, also once
        moved to another channel (``swap_channels``, ``remove_channel``) or its block resized; other cells'
        bytes are 0 (those of a page the block did not store, given commands, too). The data of pages past the
        third stays as stored while the block keeps its size, as those pages do."""
        loaded: list[bytes | None] = list(getattr(pat, '_med_cmdext', None) or ())
        raw = getattr(pat, '_med_raw', None)
        chmap = getattr(pat, '_med_chmap', None)
        rowmap = getattr(pat, '_med_rowmap', None)
        rows = pat.n_rows
        same_size = raw is not None and (rows, tracks) == raw[:2]
        if same_size and chmap is None and rowmap is None and pat._stored_cells() is not None:
            return loaded                       # nothing changed
        size = rows * tracks
        old_rows, old_tracks = raw[:2] if raw is not None else (0, 0)
        if chmap is None:
            chmap = list(range(tracks))
        if rowmap is None:
            rowmap = list(range(min(rows, old_rows)))
        columns = self._block_columns(pat, tracks)
        pages: list = list(getattr(pat, '_med_pages', ()) or ())
        out: list[bytes | None] = []
        for k, data in enumerate(loaded):
            owner = k - 1                                         # (-1: the block's own cells)
            if data is None:
                out.append(None if same_size else bytes(size))
                continue
            if owner >= len(_PAGE_COLUMNS):                       # (a page past the third)
                out.append(self._moved(pat, data, 1) if same_size else bytes(size))
                continue
            page = pages[owner] if owner >= 0 else None
            name = _ALL_COLUMNS[owner + 1]
            new = bytearray(size)
            for ch in range(tracks):
                origin = chmap[ch] if ch < len(chmap) else None
                if origin is None or origin >= old_tracks:
                    continue
                for row in range(min(rows, len(rowmap))):
                    source = rowmap[row]
                    if source is None or source >= old_rows:
                        continue
                    at = source * old_tracks + origin
                    if not data[at]:
                        continue
                    if owner < 0:
                        was = _cell_model(*_decode_cell(raw[2], at * 4, 1))[2] if raw is not None else ''
                    else:
                        was = f"{page[2 * at]:02X}{page[2 * at + 1]:02X}" if page else ''
                        was = '' if was == '0000' else was
                    cell = columns[ch].get(row)
                    if (getattr(cell, name, '') if cell is not None else '').upper() == was:
                        new[row * tracks + ch] = data[at]
            out.append(bytes(new))
        return out

    def _encode_block(self, pat: Pattern, p_idx: int, tracks: int) -> bytes:
        """A block's cells, as stored: unchanged cells keep their bytes."""
        version = self.version
        width = 3 if version == 0 else 4
        names = _note_tables(version)[0]
        stored = getattr(pat, '_med_raw', None)
        if getattr(pat, '_med_width', self._layout()) != self._layout():
            stored = None                   # loaded from another version: its cells are stored differently
        raw = stored[2] if stored is not None and stored[0] == pat.n_rows and stored[1] == tracks else None
        if raw is not None and pat._stored_cells() is not None:
            return raw                      # the grid was never built: nothing changed
        out = bytearray()
        data = cell_columns(pat, MEDNote())
        empty = bytes(width)
        for row in range(pat.n_rows):
            for ch in range(tracks):
                cell = data[ch][row] if ch < len(data) else None
                if raw is not None:
                    at = (row * tracks + ch) * width
                    old = raw[at:at + width]
                    model = ('', 0, '') if cell is None else (cell.period, cell.instrument_idx, cell.effect)
                    if _cell_model(*_decode_cell(old, 0, version), names) == model:
                        out += old      # unchanged: keep the bytes nodmod does not model
                        continue
                if cell is None or cell.is_empty():
                    out += empty
                    continue
                out += self._encode_cell(cell, version, f"Pattern {p_idx}, row {row}, channel {ch}")
        return bytes(out)

    def _encode_cell(self, cell: Note, version: int, where: str) -> bytes:
        try:
            effect = self._canonical_effect(cell.effect)
            period = self._canonical_note(cell.period) if cell.period else ''
            self._check_cell_instrument(cell.instrument_idx)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}: {exc}") from None
        note = _note_tables(version)[1][period] if period else 0
        instrument = cell.instrument_idx
        command, param = _effect_bytes(effect)
        if version == 0:
            return bytes([note | (instrument & 0x10) << 3 | (instrument & 0x20) << 1,
                          (instrument & 0x0F) << 4 | command, param])
        return bytes([note, instrument, command, param])

    def _slot_count(self) -> int:
        """The instrument count the song stores: the loaded one, more for a slot used past it."""
        count = self._n_slots
        for slot in range(self.SAMPLES - 1, count - 1, -1):
            smp = self.samples[slot]
            if smp._frame_count() or smp.is_opaque or smp.name or self._fields_set(smp, slot):
                return slot + 1
        return count

    def _owns(self, smp: MEDSample, slot: int) -> bool:
        """Whether ``smp`` is the sample this song's file stores in ``slot``: loaded there from the bytes the song
        holds (by this song or a copy of it). Its stored bytes and fields then are the slot's; any other sample
        (moved to another slot, put there with ``set_sample`` or ``samples[i] = ...``, or loaded by another
        song) is written whole."""
        stored = smp.__dict__
        return stored.get('_med_slot') == slot and stored.get('_med_image', self._image) is self._image

    def _fields_set(self, smp: MEDSample, slot: int) -> bool:
        """Whether a sample without data has settings of its own to store (MIDI, hold, decay, ...): edited
        since loaded, or set in a new one."""
        if self._owns(smp, slot):
            return self._sample_changes(slot) != {}
        return any((smp.midi_channel, smp.midi_preset, smp.hold, smp.decay, smp.finetune, smp.default_pitch,
                    smp.transpose))

    def _plan_instrument(self, add: Callable, slot: int) -> None:
        smp = self.samples[slot]
        synth = _medsynth.stored_bytes(smp, f"Sample {slot + 1}: ")     # a synthetic or hybrid sound changed
        if synth is not None:
            add(('instr', slot), len(synth), lambda place, inplace: synth)
            return
        raw = getattr(smp, '_med_instr', None)
        loaded = self._regions.get(('instr', slot))
        frames = smp._frame_count()
        opaque = smp.__dict__.get('_med_opaque')
        if raw is not None and self._data_unchanged(smp):
            # The data as loaded keeps its stored bytes (a delta-coded sample stays so), also once copied or
            # moved to another slot.
            if opaque is not None and getattr(smp, '_med_capped', False):
                full = b''                   # dropped from a new file (see _rebuild)
            elif opaque is not None:
                full = opaque.ljust(smp._med_extent, b'\x00')
            else:
                full = struct.pack('>Ih', len(smp._med_body) // (2 if smp.instrument_type & TYPE_STEREO else 1),
                                   smp.instrument_type) + smp._med_body
            # In place, the bytes as loaded go where the slot's were: its own, or the bytes of another whole
            # instrument, or cut short by the end of the file there too (else what follows would be read as
            # theirs). Copied or moved to a slot the file did not store: a new file (an instrument capped at
            # load is dropped from it, with a warning: see _rebuild).
            if loaded is None or not (self._owns(smp, slot) or loaded[0] + loaded[1] == len(self._image)
                                      or raw == full):
                add(('instr', slot), len(full), lambda place, inplace: full)
                return
            add(('instr', slot), len(full), lambda place, inplace: raw if inplace else full, len(raw))
            return
        if not frames:
            return
        kind = smp.instrument_type
        # A delta-coded type stores each value as the difference from the one before (see _decode_pcm).
        channels = [smp.waveform] + ([smp.waveform_right] if smp.waveform_right is not None
                                     and len(smp.waveform_right) else [])
        data = [_pcm_bytes(_delta_coded(channel) if kind & TYPE_DELTA else channel) for channel in channels]
        body = struct.pack('>Ih', len(data[0]), kind) + b''.join(data)
        add(('instr', slot), len(body), lambda place, inplace: body)

    @staticmethod
    def _data_unchanged(smp: MEDSample) -> bool:
        """Whether a loaded instrument still holds the data it was loaded with (none for one kept as stored)."""
        if smp.__dict__.get('_med_opaque') is not None:
            return smp._frame_count() == 0
        body = getattr(smp, '_med_body', None)
        if body is None or smp.instrument_type != getattr(smp, '_med_kind', None):
            return False
        if smp.__dict__.get('_pending') is not None:
            return _loaded_body(smp) is body
        kind = smp.instrument_type
        if kind in _PLAIN_TYPES:
            return getattr(smp.waveform, 'typecode', '') == 'b' and smp.waveform.tobytes() == body \
                and not smp.waveform_right
        channels = _decode_pcm(body, kind & (TYPE_16BIT | TYPE_STEREO | TYPE_DELTA))
        right = smp.waveform_right
        return smp.waveform == channels[0] and (right if right else None) == (channels[1] if len(channels) > 1 else None)

    _FIELD_NAMES = ('volume', 'transpose', 'midi_channel', 'midi_preset', 'hold', 'decay', 'finetune',
                    'default_pitch', 'repeat_point', 'repeat_len', 'name')

    def _sample_changes(self, slot: int) -> dict[str, Any]:
        """The fields of a slot that differ from what the file stores (all of them for a new sample)."""
        smp = self.samples[slot]
        # (a sample moved to another slot, e.g. by remove_unused_samples, or from another song, is written whole)
        loaded = getattr(smp, '_med_fields', None) if self._owns(smp, slot) else None
        now = self._sample_fields(smp)
        if loaded == now:
            return {}
        return {name: value for idx, (name, value) in enumerate(zip(self._FIELD_NAMES, now))
                if loaded is None or loaded[idx] != value}

    def _needed_ext_size(self, smp: MEDSample, slot: int) -> int:
        """The instrument extension entry size a sample's fields need in ``slot`` (0: none). A loop of odd
        bytes, of 2 bytes (a loop of one word plays as none) or past 131070 bytes needs loops in bytes, but
        for the loop a sample was loaded with (cut to its sample) in its own slot (see :meth:`_owns`), or
        from loops in words (an odd length ending at the sample's end) in any slot or song: while the loop
        still reads back so (in its own slot, its stored loop cut to the sample's length now; from loops in
        words, it still ends at the sample's end), else a new waveform's length would change it."""
        loop = (smp.repeat_point, smp.repeat_len)
        as_loaded = False
        if loop == getattr(smp, '_med_loop', None):
            if self._owns(smp, slot):
                ext = smp._med_ext if slot < self._n_slots else b''
                as_loaded = self._stored_loop(smp._med_entry, ext, smp._loop_frames()) == loop
            else:
                as_loaded = len(getattr(smp, '_med_ext', b'')) < 18 and smp.repeat_len != 2 \
                    and sum(loop) == smp._loop_frames()
        if smp.repeat_len > 1 and not as_loaded and (
                smp.repeat_point % 2 or smp.repeat_len % 2 or smp.repeat_len == 2 or max(loop) > 0x1FFFE):
            return 18
        for size, value in ((5, smp.default_pitch), (4, smp.finetune), (2, smp.decay), (1, smp.hold)):
            if value:
                return size
        return 0

    def _extension_layout(self, slots: int) -> tuple[int, int, int, int]:
        """``(extension entry size, count, info entry size, count)`` to store."""
        ext_size = self._ext_size if self._ext_count else _NEW_EXT_SIZE
        info_size = self._info_size or _NEW_INFO_SIZE
        # Entries past the 63 instruments hold nothing (a damaged count can claim 65535 of them).
        ext_count, info_count = min(self._ext_count, self.SAMPLES), min(self._info_count, self.SAMPLES)
        if not self._image:
            ext_count = info_count = slots
        need_ext = need_info = needed = 0
        for slot in range(slots):
            smp = self.samples[slot]
            if smp.name:
                need_info = slot + 1
                if len(smp.name) > min(info_size, 40):
                    info_size = max(info_size, _NEW_INFO_SIZE)      # a longer name than the entries hold
                    info_count = max(info_count, slots)
            size = self._needed_ext_size(smp, slot)
            if size:
                need_ext, needed = slot + 1, max(needed, size)
        if needed > ext_size:
            ext_size = max(needed, _NEW_EXT_SIZE)
            ext_count = max(ext_count, slots)
        if need_ext > ext_count:
            ext_count = max(slots, need_ext)
        if need_info > info_count:
            info_count = max(slots, need_info)
        return ext_size, ext_count, info_size, info_count

    def _ext_bytes(self, changes: list, size: int, count: int) -> bytes:
        out = bytearray()
        for slot in range(count):
            smp = self.samples[slot] if slot < self.SAMPLES else None
            stored = getattr(smp, '_med_ext', b'') or b''
            raw = bytearray(stored.ljust(size, b'\x00')[:size])
            changed = dict(changes[slot]) if slot < self.SAMPLES else {}
            if smp is not None and len(stored) < min(size, 18) and slot < self._slot_count():
                # The entry grows: what it did not store is taken from the sample (its loop above all).
                changed.update(hold=1, decay=1, finetune=1, default_pitch=1, repeat_len=1)
            if smp is not None and changed:
                for at, name, value in ((0, 'hold', smp.hold), (1, 'decay', smp.decay),
                                        (3, 'finetune', ((smp.finetune ^ 8) - 8) & 0xFF),
                                        (4, 'default_pitch', smp.default_pitch)):
                    if at < size and name in changed:
                        raw[at] = value
                if 'repeat_point' in changed or 'repeat_len' in changed:
                    looping = smp._loop_frames() > 0 and smp.repeat_len > 1
                    if size >= 6:
                        raw[5] = raw[5] | _EXT_LOOP if looping else raw[5] & ~_EXT_LOOP & 0xFF
                    if size >= 18:
                        struct.pack_into('>II', raw, 10, *((smp.repeat_point, smp.repeat_len) if looping else (0, 0)))
            out += raw
        return bytes(out)

    def _info_bytes(self, changes: list, size: int, count: int) -> bytes:
        out = bytearray()
        for slot in range(count):
            smp = self.samples[slot] if slot < self.SAMPLES else None
            raw = bytearray((getattr(smp, '_med_info', b'') or b'').ljust(size, b'\x00')[:size])
            if smp is not None and 'name' in changes[slot]:
                width = min(40, size)
                raw[:width] = _encode_latin1(smp.name, 'Sample name').ljust(40, b'\x00')[:width]
            out += raw
        return bytes(out)

    def _songname_bytes(self) -> bytes:
        raw = self._exp_extra.get('songname', b'')
        if raw.split(b'\x00', 1)[0].decode('latin-1') == self.songname:
            return raw
        return _encode_latin1(self.songname, 'Song name') + b'\x00' if self.songname else b''

    def _exp_bytes(self, place: dict, inplace: bool, layout: tuple[int, int, int, int], names: bytes,
                   anno: bytes) -> bytes:
        out = bytearray(self._exp_raw.ljust(_EXP_SIZE, b'\x00') if self._exp_raw else bytes(_EXP_SIZE))
        for at, name in _EXP_POINTERS.items():
            key = ('mmdinfo', 0) if name == 'mmdinfo' else (name,)
            struct.pack_into('>I', out, at, self._pointer(place, inplace, key, struct.unpack_from('>I', out, at)[0]))
        ext_size, ext_count, info_size, info_count = layout
        # The counts and sizes as loaded stay (also those of a list whose pointer is not in the file).
        if ext_count != self._ext_count or (ext_count and ext_size != self._ext_size):
            struct.pack_into('>HH', out, 8, ext_count, ext_size if ext_count else 0)
        if info_count != self._info_count or (info_count and info_size != self._info_size):
            struct.pack_into('>HH', out, 24, info_count, info_size if info_count else 0)
        if not inplace or anno != self._exp_extra.get('anno', b''):
            struct.pack_into('>I', out, 16, len(anno))
        if not inplace or names != self._exp_extra.get('songname', b''):
            struct.pack_into('>I', out, 48, len(names))
        return bytes(out)

    def _song_bytes(self, changes: list, n_blocks: int, slots: int, ext_size: int, ext_count: int,
                    place: dict | None = None, inplace: bool = False) -> bytes:
        out = bytearray(self._song_raw or bytes(_SONG_SIZE))
        loaded = getattr(self, "_loaded_version", self.version if self._song_raw else None)
        if loaded is not None and (loaded >= 2) != (self.version >= 2):
            out[508:764] = bytes(256)          # another version's fields: MMD0/MMD1 orders or MMD2 pointers
            out[770:786] = bytes(16)
        for slot in range(self.SAMPLES):
            changed = changes[slot]
            if not changed:
                continue
            smp = self.samples[slot]
            at = slot * _ENTRY_SIZE
            if 'repeat_point' in changed or 'repeat_len' in changed:
                frames = smp._loop_frames()
                looping = frames and smp.repeat_len > 1
                # A loop ending at the sample's end plays up to it, also when its words reach one byte past.
                end_words = (smp.repeat_point + smp.repeat_len + 1) // 2 * 2 \
                    if smp.repeat_point + smp.repeat_len == frames else smp.repeat_point + smp.repeat_len
                words = (smp.repeat_point // 2, (end_words - smp.repeat_point) // 2) if looping else (0, 0)
                if max(words) > 0xFFFF and (ext_size < 18 or slot >= ext_count):   # (no entry holds it in bytes)
                    raise ValueError(f"Sample {slot + 1}: loop ({smp.repeat_point}, {smp.repeat_len}) is too long "
                                     "for this file (loops in words, at most 131070 bytes).")
                struct.pack_into('>HH', out, at, min(words[0], 0xFFFF), min(words[1], 0xFFFF))
            for offset, name, fmt in ((4, 'midi_channel', 'B'), (5, 'midi_preset', 'B'), (6, 'volume', 'B'),
                                      (7, 'transpose', 'b')):
                if name in changed:
                    struct.pack_into(f'>{fmt}', out, at + offset, getattr(smp, name))
        if self.version >= 2:
            place = place or {}
            raw = struct.unpack_from('>IIIHHI', out, 508)
            vols, pans = self._track_settings()
            # In place, a count stays as stored while what it counts is as loaded (also when the file holds
            # less of it than it says).
            loaded = self._loaded_play if inplace and self._loaded_play else None
            n_sections = struct.unpack_from('>H', out, 506)[0] if loaded and self.sections == loaded[0] \
                else len(self.sections)
            n_seqs = raw[4] if loaded and len(self.sequences) == loaded[1] else len(self.sequences)
            n_tracks = raw[3] if loaded and self._track_vols == loaded[2] else len(vols)
            struct.pack_into('>HH', out, 504, n_blocks, n_sections)
            struct.pack_into('>IIIHHI', out, 508, self._pointer(place, inplace, ('pseqarr',), raw[0]),
                             self._pointer(place, inplace, ('sections',), raw[1]),
                             self._pointer(place, inplace, ('trackvols',), raw[2]), n_tracks, n_seqs,
                             self._pointer(place, inplace, ('trackpans',), raw[5]))
        else:
            seq = list(self.pattern_seq)
            struct.pack_into('>HH', out, 504, n_blocks, len(seq))
            if self._order_count is None or list(out[508:508 + self._order_count]) != seq:
                out[508:508 + len(seq)] = bytes(seq)
            out[770:786] = bytes((list(self._track_vols) + [64] * 16)[:16])
        struct.pack_into('>Hb', out, 764, self.med_tempo, self.play_transpose)
        out[767], out[768], out[769] = self.flags, self.flags2, self._speed
        if not self._song_raw:
            out[786] = 64                         # the master volume
        out[787] = slots
        return bytes(out)
