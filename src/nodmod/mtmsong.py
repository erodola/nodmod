"""MultiTracker (MTM) modules: load, edit, save, and time them as OpenMPT plays them.

MTM is a multi-channel ProTracker variant: up to 32 channels, 31 samples and
ProTracker's effects (``0xy``-``Fxx``). ``MTMSong`` is a :class:`MODSong` with
MTM's file layout, so cells, samples and the editing API work the same way.
What differs:

- Notes are numbered from ``C#3`` to ``D#8`` (OpenMPT's octave numbers, as in MOD).
- MultiTracker does not play ``8xx`` panning (it has ``E8x``), ``E0x``, ``E3x``,
  ``E4x``, ``E6x`` pattern loops, ``E7x`` or ``EFx``: they load and save, and the
  timing ignores them, as OpenMPT does.
- Each channel has a default panning (``channel_panning``, 0-15).
- In MultiTracker, ``Fxx`` speed commands reset the tempo to 125 and tempo
  commands reset the speed to 6. OpenMPT plays a file that way when it has both
  kinds and never on the same row (other players of the time did not), and so
  does nodmod's timing.
- The song message (``message``) is kept, in lines of up to 39 characters.
- Patterns are stored as shared 64-row tracks; saving stores each distinct track once.
"""

from __future__ import annotations

import array
import copy
import functools
import struct

from .modsong import MODSong
from .playback import TimingSetup
from .song import Song, _encode_name
from .types import Note, Pattern, Sample

__all__ = ['MTMSong', 'mtm_header_problem']

_HEADER_SIZE = 66
_SAMPLE_HEADER_SIZE = 37
_TRACK_SIZE = 192          # 64 rows of 3 bytes
_LINE = 40                 # song message: 39 characters and a NUL per line
_FIRST_NOTE = 37           # note 1 is C#3 (note index 37)
_LAST_NOTE = 99            # note 63 is D#8
_SIGN_FLIP = bytes(b ^ 0x80 for b in range(256))
_UNPLAYED_EXTENDED = frozenset({0x0, 0x3, 0x4, 0x6, 0x7, 0xF})  # Exy MultiTracker ignores


def mtm_header_problem(data: bytes) -> str | None:
    """Why ``data`` is not an MTM module nodmod loads, or None if it is one."""
    if len(data) < _HEADER_SIZE or data[:3] != b'MTM':
        return "no MTM signature"
    if data[3] >= 0x20:
        return f"version {data[3] >> 4}.{data[3] & 0x0F} (expected 1.x)"
    n_tracks, last_pattern, last_order, comment_size, n_samples, _, rows, n_channels = \
        struct.unpack_from('<HBBHBBBB', data, 24)
    if last_order > 127:
        return f"{last_order + 1} orders (at most 128)"
    if not 1 <= n_channels <= 32:
        return f"{n_channels} channels (expected 1-32)"
    if rows not in (0, 64):
        return f"patterns of {rows} rows (nodmod supports MultiTracker's 64)"
    if n_samples > 31:
        return f"{n_samples} samples (nodmod supports up to 31)"
    needed = (_HEADER_SIZE + _SAMPLE_HEADER_SIZE * n_samples + 128 + _TRACK_SIZE * n_tracks
              + 64 * (last_pattern + 1) + comment_size)
    if len(data) < needed:
        return "the file ends before its sample data"
    for idx in range(n_samples):
        if data[_HEADER_SIZE + _SAMPLE_HEADER_SIZE * idx + 36] & 0x01:
            return f"sample {idx + 1} is 16-bit (nodmod supports 8-bit MTM samples)"
    return None


@functools.lru_cache(maxsize=4096)
def _played_command(effect: str) -> tuple[str, int] | None:
    """The command OpenMPT keeps for an MTM effect text, as ``('F', 6)`` (None: no command)."""
    parsed = Song._timing_effect(effect) if effect else None
    if parsed:
        command, param = parsed
        if command == '8' or (command == 'E' and param >> 4 in _UNPLAYED_EXTENDED) or (command == '0' and param == 0):
            return None
    return parsed


def _note_name(index: int) -> str:
    return f"{Song.PERIOD_SEQ[index % 12]}{index // 12}"


def _note_index(note: str) -> int:
    """``'C-0'`` -> 0, ``'C#3'`` -> 37 (-1 for text that is not a note)."""
    if len(note) != 3 or note[:2] not in Song.PERIOD_SEQ or not note[2].isdigit():
        return -1
    return Song.PERIOD_SEQ.index(note[:2]) + 12 * int(note[2])


def _signed_finetune(nibble: int) -> int:
    return nibble - 16 if nibble >= 8 else nibble


class MTMSong(MODSong):
    """A MultiTracker module (``.mtm``). See the module docstring for how it differs from MOD."""

    _NOTE_OCTAVES = (3, 8)
    GLOBAL_EFFECTS = frozenset({'B', 'D', 'F', 'EE'})
    MAX_SAMPLE_BYTES = 0xFFFFFFFF
    MAX_PATTERNS = 256
    _DEFAULT_PANNING = (0x04, 0x0C)

    def __init__(self):
        """Create an empty 4-channel MultiTracker module with one pattern."""
        super().__init__()
        self.version = 0x10
        self.message = ''
        self.channel_panning = [self._DEFAULT_PANNING[ch % 2] for ch in range(32)]
        self._attribute = 0
        self._rows_byte = 64
        self._order_raw = b''
        self._message_raw = b''
        self._n_sample_headers = 31

    @property
    def file_extension(self) -> str:
        """File extension used when saving MTM songs."""
        return 'mtm'

    def _tracker_text(self) -> str:
        return f"MultiTracker {self.version >> 4}.{self.version & 0x0F}"

    def copy(self) -> 'MTMSong':
        """Create a deep copy of the song."""
        return copy.deepcopy(self)

    # Notes ---------------------------------------------------------------------

    def _canonical_note(self, period: str) -> str:
        note = super()._canonical_note(period)
        if note and not _FIRST_NOTE <= _note_index(note) <= _LAST_NOTE:
            raise ValueError(f"Invalid MTM note {period!r}: expected a note from C#3 to D#8, or '' for none.")
        return note

    # Song settings -------------------------------------------------------------

    def _uses_vblank_timing(self) -> bool:
        return False

    def _is_noisetracker(self) -> bool:
        return False

    def _played_restart(self) -> int:
        return 0

    def get_restart_position(self, raw: bool = False) -> int | None:
        """MTM files store no restart position: always None."""
        return None

    @property
    def restart_position(self) -> int | None:
        """MTM files store no restart position: always None."""
        return None

    def set_restart_position(self, position: int | None, *, raw: bool = False) -> None:
        raise NotImplementedError("MTM files store no restart position; the song restarts at order 0.")

    def set_default_channel_panning(self, channel: int, panning: int) -> None:
        """Set a channel's starting panning, 0 (left) to 255 (right), stored in 16 steps (``channel_panning``)."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        self._check_range("panning", panning, 0, 255)
        self.channel_panning[channel] = panning >> 4

    def get_default_channel_panning(self, channel: int) -> int:
        """A channel's starting panning, 0-255, as OpenMPT plays it."""
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"Invalid channel index {channel} (expected 0-{self.n_channels - 1}).")
        return (self.channel_panning[channel] & 0x0F) * 16 + 8

    def remove_channel(self, channel: int) -> None:
        super().remove_channel(channel)
        del self.channel_panning[channel]
        self.channel_panning.append(self._DEFAULT_PANNING[len(self.channel_panning) % 2])

    def add_pattern(self) -> int:
        if len(self.patterns) >= self.MAX_PATTERNS:
            raise ValueError(f"MTM files hold at most {self.MAX_PATTERNS} patterns.")
        return super().add_pattern()

    # Timing --------------------------------------------------------------------

    def _multitracker_reset(self) -> bool:
        """Whether speed commands also set tempo 125 and tempo commands speed 6 (see the module docstring).

        OpenMPT plays a file that way when it has speed and tempo commands but
        never both on one row.
        """
        has_speed = has_tempo = same_row = False
        for pat in self.patterns:
            for row in range(pat.n_rows):
                speed = tempo = False
                for ch in range(pat.n_channels):
                    command = _played_command(pat.data[ch][row].effect)
                    if command and command[0] == 'F':
                        if command[1] < 0x20:
                            speed = True
                        else:
                            tempo = True
                has_speed |= speed
                has_tempo |= tempo
                same_row |= speed and tempo
        return has_speed and has_tempo and not same_row

    def _scaled_initial_tempo(self, factor: float, errors: list[str], notes: list[str]):
        write = super()._scaled_initial_tempo(factor, errors, notes)
        if write is None:
            return None

        def write_keeping_the_rule_off() -> None:
            pat = self._get_sequence_pattern(0)
            row0 = [pat.data[ch][0].effect for ch in range(pat.n_channels)]
            write()
            if not self._multitracker_reset():
                return
            # A song with speed commands only, none on its first row: the new tempo would turn
            # MultiTracker's rule on. Speed 6 (the starting speed) on the same row keeps it off.
            free = [ch for ch in range(pat.n_channels) if not pat.data[ch][0].effect]
            if free and any(pat.data[ch][0].effect != row0[ch] for ch in range(pat.n_channels)):
                pat.data[free[0]][0].effect = 'F06'
                self._on_mutation()
                notes.append(f"F06 (the starting speed) was written on row 0 (channel {free[0]}) next to the "
                             "starting tempo, so MultiTracker's speed/tempo rule stays off")
        return write_keeping_the_rule_off

    def _check_tempo_scalable(self) -> None:
        self._reset_before_scaling = self._multitracker_reset()

    def _check_tempo_scaled(self) -> None:
        if self._multitracker_reset() != self.__dict__.pop('_reset_before_scaling', None):
            raise ValueError("The scaled song would play by MultiTracker's speed/tempo rules (speed commands "
                             "setting tempo 125), as the original does not: the tempo written on its first row "
                             "is never on a row with a speed command. Set the tempo on such a row first.")

    def _implied_speed_and_tempo(self, pat: Pattern, row: int) -> tuple[int, str] | None:
        """``(channel, effect)`` that MultiTracker's speed/tempo rule adds on this row, or None.

        The rule is on when :meth:`_multitracker_reset` is True: the row's first
        ``Fxx`` decides (a speed adds ``F7D``, tempo 125; a tempo adds ``F06``),
        on the row's first channel without a played effect, as OpenMPT writes it
        when loading. None when the row has no ``Fxx`` or no such channel.
        """
        first_kind = free = None
        for channel in range(pat.n_channels):
            command = _played_command(pat.data[channel][row].effect)
            if command is None:
                if free is None:
                    free = channel
            elif command[0] == 'F' and first_kind is None:
                first_kind = 'speed' if command[1] < 0x20 else 'tempo'
        if first_kind is None or free is None:
            return None
        return free, 'F7D' if first_kind == 'speed' else 'F06'

    def scale_tempo(self, factor: float) -> list[str]:
        """See :meth:`Song.scale_tempo`.

        When MultiTracker's speed/tempo rule is on (see the module docstring),
        the tempo 125 and speed 6 it implies are first written out as ``Fxx``
        commands (which plays the same), so they scale too. Refused
        (``ValueError``, song unchanged) when the scaled song would turn the
        rule on: a song with speed commands only, whose first row has none.
        """
        if not self._multitracker_reset():
            return super().scale_tempo(factor)
        undo = [(note, note.effect) for pat in self.patterns for column in pat.data for note in column]
        written = 0
        for pat in self.patterns:
            for row in range(pat.n_rows):
                implied = self._implied_speed_and_tempo(pat, row)
                if implied:
                    pat.data[implied[0]][row].effect = implied[1]
                    written += 1
        self._on_mutation()
        try:
            notes = super().scale_tempo(factor)
        except Exception:
            for note, effect in undo:
                note.effect = effect
            self._on_mutation()
            raise
        notes.append(f"MultiTracker's rule (speed commands set tempo 125, tempo commands speed 6) was written "
                     f"out as {written} Fxx commands, so those tempos scaled too")
        return notes

    def _timing_setup(self, vblank: bool | None = None) -> TimingSetup:
        """Describe the song for the playback simulation, as OpenMPT loads and plays MTM files.

        ProTracker's rules without its break-on-delayed-row and ``Bxx``-after-``Dxx``
        quirks; the commands MultiTracker does not play are ignored. When the
        song has speed and tempo commands but never both on one row, a speed
        command also sets tempo 125 and a tempo command speed 6 (written on the
        row's first channel without an effect, as OpenMPT does when loading).
        """
        multitracker_reset = self._multitracker_reset()

        def commands(pat: Pattern, row: int) -> list[tuple[int, str, int]]:
            out = []
            for channel in range(pat.n_channels):
                command = _played_command(pat.data[channel][row].effect)
                if command and command[0] in 'BDEF':
                    out.append((channel, *command))
            if multitracker_reset:
                implied = self._implied_speed_and_tempo(pat, row)
                if implied:
                    out.append((implied[0], 'F', int(implied[1][1:], 16)))
                    out.sort()
            return out

        return TimingSetup(family='mtm', orders=list(self.pattern_seq), patterns=self.patterns,
                           commands=commands, tick_duration=self.get_tick_duration, speed=6, tempo=125, restart=0)

    # Loading -------------------------------------------------------------------

    def load(self, fname: str, verbose: bool = False):
        """Load a MultiTracker module."""
        if verbose:
            print(f'Loading {fname}... ', end='', flush=True)
        with open(fname, 'rb') as handle:
            data = handle.read()
        problem = mtm_header_problem(data)
        if problem:
            raise NotImplementedError(f"Not a supported MTM module: {problem}.")
        self.load_warnings = []
        self.artist = ''
        self.version = data[3]
        self.songname = data[4:24].split(b'\x00', 1)[0].decode('latin-1')
        (n_tracks, last_pattern, last_order, comment_size, n_samples, self._attribute,
         self._rows_byte, n_channels) = struct.unpack_from('<HBBHBBBB', data, 24)
        self._n_channels = n_channels
        self.channel_panning = list(data[34:66])

        pos = _HEADER_SIZE
        self.samples = [Sample() for _ in range(self.SAMPLES)]
        lengths = []
        for idx in range(n_samples):
            lengths.append(self._read_sample_header(data, pos, self.samples[idx]))
            pos += _SAMPLE_HEADER_SIZE
        self._n_sample_headers = n_samples

        self._order_raw = bytes(data[pos:pos + 128])
        pos += 128
        seq = []
        for order in self._order_raw[:last_order + 1]:
            if order == 0xFF:
                break
            if order == 0xFE:
                self.load_warnings.append("A skipped (+++) order entry was removed from the order list.")
                continue
            seq.append(order)

        tracks_at = pos
        pos += _TRACK_SIZE * n_tracks
        decoded: dict[int, list[tuple[str, int, str]]] = {}
        self.patterns = []
        for p_idx in range(last_pattern + 1):
            table = struct.unpack_from('<32H', data, pos)
            pos += 64
            pat = Pattern(n_rows=64, n_channels=n_channels)
            for ch in range(n_channels):
                track = table[ch]
                if not 1 <= track <= n_tracks:
                    continue
                rows = decoded.get(track)
                if rows is None:
                    rows = decoded[track] = self._decode_track(data, tracks_at + _TRACK_SIZE * (track - 1))
                column = pat.data[ch]
                for row, (period, instrument, effect) in enumerate(rows):
                    if period or instrument or effect:
                        column[row] = Note(instrument, period, effect)
            self.patterns.append(pat)
        if any(order >= len(self.patterns) for order in seq):
            self.load_warnings.append("The order list names patterns the file does not store; they play as empty.")
            while len(self.patterns) <= max(seq):
                self.patterns.append(Pattern(n_rows=64, n_channels=n_channels))
        self.pattern_seq = seq

        self._message_raw = bytes(data[pos:pos + comment_size])
        self.message = self._decode_message(self._message_raw)
        pos += comment_size

        for idx, length in enumerate(lengths):
            # OpenMPT reads the samples one after another, and none of a sample of 2 bytes or less.
            raw = data[pos:pos + length]
            pos += length
            if len(raw) < length:
                self.load_warnings.append(f"Sample {idx + 1} is cut short by the end of the file; the missing part is silent.")
                raw += bytes([0x80]) * (length - len(raw))
            if length:
                self.samples[idx].waveform = array.array('b', raw.translate(_SIGN_FLIP))
        self._update_n_actual_samples()
        self._on_mutation()
        if verbose:
            print('done.')

    def _read_sample_header(self, data: bytes, pos: int, smp: Sample) -> int:
        """Read one sample header into ``smp``; return the number of bytes of data OpenMPT reads for it."""
        name, length, loop_start, loop_end, finetune, volume, attribute = \
            struct.unpack_from('<22sIIIbBB', data, pos)
        smp.name = name.split(b'\x00', 1)[0].decode('latin-1')
        smp.finetune = finetune & 0x0F
        smp._mtm_finetune = finetune     # MultiTracker stores -128..127; MOD's 0-15 nibble is the low bits
        smp.volume = min(volume, 64)
        smp._mtm_attribute = attribute
        if length <= 2:
            return 0
        end = min(max(loop_end, 1) - 1, length)    # OpenMPT plays the loop one byte short of loop_end
        start = loop_start
        if start + 4 >= end:
            start = end = 0
        if end > 2:
            smp.repeat_point, smp.repeat_len = start, end - start
        smp._mtm_loop = (loop_start, loop_end, smp.repeat_point, smp.repeat_len)
        return length

    def _decode_track(self, data: bytes, pos: int) -> list[tuple[str, int, str]]:
        rows = []
        for row in range(64):
            b0, b1, param = data[pos + 3 * row:pos + 3 * row + 3]
            note = b0 >> 2
            instrument = ((b0 & 0x03) << 4) | (b1 >> 4)
            if instrument > self.SAMPLES:
                instrument = 0  # MTM cells can name samples up to 63; files hold at most 31
            command = b1 & 0x0F
            effect = f"{command:X}{param:02X}" if command or param else ''
            rows.append((_note_name(note + 36) if note else '', instrument, effect))
        return rows

    @staticmethod
    def _decode_message(raw: bytes) -> str:
        lines = []
        for start in range(0, len(raw), _LINE):
            lines.append(raw[start:start + _LINE - 1].split(b'\x00', 1)[0].decode('latin-1').rstrip(' '))
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(lines)

    @staticmethod
    def _encode_message(text: str) -> bytes:
        if not text:
            return b''
        out = bytearray()
        for line in text.split('\n'):
            encoded = line.encode('latin-1', errors='replace')
            for start in range(0, max(len(encoded), 1), _LINE - 1):
                out += encoded[start:start + _LINE - 1].ljust(_LINE, b'\x00')
        if len(out) > 0xFFFF:
            raise ValueError("The song message is too long for an MTM file (at most 1638 lines).")
        return bytes(out)

    # Saving --------------------------------------------------------------------

    def _encode_track(self, pat: Pattern, ch: int, p_idx: int) -> bytes:
        out = bytearray()
        for row, cell in enumerate(pat.data[ch]):
            where = f"Pattern {p_idx}, row {row}, channel {ch}"
            note = 0
            if cell.period:
                index = _note_index(cell.period)
                if not _FIRST_NOTE <= index <= _LAST_NOTE:
                    raise ValueError(f"{where}: note {cell.period!r} (MTM: C#3 to D#8).")
                note = index - 36
            instrument = cell.instrument_idx
            if not 0 <= instrument <= 63:
                raise ValueError(f"{where}: sample {instrument} (MTM: 1-63).")
            command = param = 0
            if cell.effect:
                parsed = self._timing_effect(cell.effect)
                if parsed is None or parsed[0] not in '0123456789ABCDEF':
                    raise ValueError(f"{where}: effect {cell.effect!r}.")
                command, param = int(parsed[0], 16), parsed[1]
            out += bytes([note << 2 | instrument >> 4, (instrument & 0x0F) << 4 | command, param])
        return bytes(out)

    def _orders_for_save(self) -> bytes:
        seq = list(self.pattern_seq)
        if not 1 <= len(seq) <= 128:
            raise ValueError(f"MTM order lists hold 1-128 entries ({len(seq)} given).")
        if any(not 0 <= p < len(self.patterns) for p in seq):
            raise ValueError("The order list names a pattern the song does not have.")
        raw = self._order_raw
        if len(raw) == 128 and list(raw[:len(seq)]) == seq:
            return raw  # unchanged: keep the entries after the song's end too
        return bytes(seq) + bytes(128 - len(seq))

    def _encode_sample_header(self, smp: Sample, length: int) -> bytes:
        loop = getattr(smp, '_mtm_loop', None)
        if loop is not None and loop[2:] == (smp.repeat_point, smp.repeat_len) and length == len(smp.waveform):
            loop_start, loop_end = loop[:2]
        elif smp.repeat_len > 2 and smp.repeat_point + smp.repeat_len <= length:
            loop_start, loop_end = smp.repeat_point, smp.repeat_point + smp.repeat_len + 1
        else:
            loop_start = loop_end = 0
        finetune = getattr(smp, '_mtm_finetune', None)
        if finetune is None or finetune & 0x0F != smp.finetune:
            finetune = _signed_finetune(smp.finetune & 0x0F)
        attribute = getattr(smp, '_mtm_attribute', 0) & ~0x01
        return (_encode_name(smp.name, 22)
                + struct.pack('<IIIbBB', length, loop_start, loop_end, finetune, max(0, min(64, smp.volume)), attribute))

    def save(self, fname: str, verbose: bool = False, **_ignored):
        """Save the song as a MultiTracker module.

        Each distinct track is stored once. Samples of 2 bytes or less are saved
        empty (players read no data for them).
        """
        if verbose:
            print(f'Saving to {fname}... ', end='', flush=True)
        n_channels = self.n_channels
        if not 1 <= n_channels <= 32:
            raise ValueError(f"MTM files have 1-32 channels ({n_channels}).")
        if not 1 <= len(self.patterns) <= self.MAX_PATTERNS:
            raise ValueError(f"MTM files hold 1-{self.MAX_PATTERNS} patterns ({len(self.patterns)}).")
        orders = self._orders_for_save()

        track_numbers: dict[bytes, int] = {}
        tracks = bytearray()
        tables = bytearray()
        empty = bytes(_TRACK_SIZE)
        for p_idx, pat in enumerate(self.patterns):
            if pat.n_rows != 64 or pat.n_channels != n_channels:
                raise ValueError(f"Pattern {p_idx} is {pat.n_rows} rows x {pat.n_channels} channels; "
                                 f"MTM patterns are 64 x {n_channels}.")
            numbers = []
            for ch in range(n_channels):
                track = self._encode_track(pat, ch, p_idx)
                if track == empty:
                    numbers.append(0)
                    continue
                number = track_numbers.get(track)
                if number is None:
                    number = track_numbers[track] = len(track_numbers) + 1
                    tracks += track
                numbers.append(number)
            tables += struct.pack('<32H', *(numbers + [0] * (32 - n_channels)))
        if len(track_numbers) > 0xFFFF:
            raise ValueError(f"The song has {len(track_numbers)} distinct tracks; MTM files hold at most 65535.")

        message = self._message_raw if self.message == self._decode_message(self._message_raw) \
            else self._encode_message(self.message)
        n_headers = max([self._n_sample_headers]
                        + [idx + 1 for idx, smp in enumerate(self.samples) if len(smp.waveform)])
        sample_headers = bytearray()
        sample_data = bytearray()
        for smp in self.samples[:n_headers]:
            data = bytes(array.array('b', smp.waveform)) if len(smp.waveform) > 2 else b''
            sample_headers += self._encode_sample_header(smp, len(data))
            sample_data += data.translate(_SIGN_FLIP)

        out = bytearray(b'MTM')
        out.append(self.version & 0xFF)
        out += self.songname.encode('latin-1', errors='replace')[:20].ljust(20, b'\x00')
        out += struct.pack('<HBBHBBBB', len(track_numbers), len(self.patterns) - 1, len(self.pattern_seq) - 1,
                           len(message), n_headers, self._attribute, self._rows_byte, n_channels)
        out += bytes(p & 0xFF for p in self.channel_panning[:32])
        out += sample_headers + orders + tracks + tables + message + sample_data
        with open(fname, 'wb') as handle:
            handle.write(out)
        if verbose:
            print('done.')
