"""Played-order comparison. All caches live for the duration of a single comparison."""
from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import islice, zip_longest
from numbers import Real
from typing import Any, Iterator

from ._edit_playback import mix_gain
from ._note_events import _Player, _Sounds
from ._song_util import _is_index
from .effects import _played_effect_letter, _winning_effect
from .instrument_memory import _delay_skipped
from .pcm import as_pcm
from .playback import PlaybackTrace, row_cells
from .song import Song
from .views import CellView, MusicalDifference, PlaybackRowView


@dataclass(frozen=True, slots=True, eq=False)
class _PCM:
    """An interned plane. Once normalized, identity suffices even for long common prefixes."""

    width: int
    data: bytes

    @classmethod
    def read(cls, plane: Any, end: int | None) -> _PCM:
        view = memoryview(plane)[:end].cast('B')
        if plane.itemsize == 2:
            low = 0 if sys.byteorder == 'little' else 1
            if any(view[low::2]):
                return cls(2, bytes(view))
            view = view[1-low::2]
        return cls(1, bytes(view))

    def frames(self) -> Iterator[int]:
        for value in memoryview(self.data).cast('b' if self.width == 1 else 'h'):
            yield value * (256 if self.width == 1 else 1)


class _Planes:
    """Share normalized planes and scan each differing pair once within this comparison."""

    def __init__(self) -> None:
        self.known: dict[tuple[int, bytes], _PCM] = {}
        self.changes: dict[tuple[_PCM, _PCM], tuple[int, int | None, int | None]] = {}

    def read(self, plane: Any, end: int | None, width: int) -> _PCM:
        if isinstance(plane, (bytes, bytearray, memoryview)):
            plane = as_pcm(plane, width)
        value = _PCM.read(plane, end)
        return self.known.setdefault((value.width, value.data), value)

    def first(self, a: _PCM, b: _PCM) -> tuple[int, int | None, int | None]:
        if (a, b) not in self.changes:
            for i, (p, q) in enumerate(zip_longest(a.frames(), b.frames())):
                if p != q:
                    self.changes[a, b] = i, p, q
                    break
        return self.changes[a, b]


def _freeze(value: Any) -> Any:
    """Small instrument parameters, including envelope points."""
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    if hasattr(value, '__dict__'):
        return tuple((k, _freeze(v)) for k, v in sorted(vars(value).items()) if not k.startswith('_'))
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _parameters(item: Any, names: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple((key, _freeze(getattr(item, key))) for key in names if hasattr(item, key)
                 and (key != 'panning' or getattr(item, 'use_panning', True)))


_ENVELOPES = ('volume_envelope', 'panning_envelope', 'pitch_envelope')
_SAMPLE = ('panning', 'global_volume', 'reverse', 'vibrato_type', 'vibrato_sweep', 'vibrato_speed',
           'vibrato_depth', 'vibrato_rate', 'sustain_loop_type', 'loop_type', 'opl_registers', 'opl_patch',
           'hold', 'decay', 'sample_type', 'midi_channel', 'midi_preset', 'default_pitch')
_INSTRUMENT = ('new_note_action', 'duplicate_check_type', 'duplicate_check_action', 'pitch_pan_separation',
               'pitch_pan_center', 'random_volume', 'random_panning', 'filter_cutoff', 'filter_resonance',
               'use_filter_cutoff', 'use_filter_resonance', 'midi_program', 'midi_bank',
               'volume_type', 'volume_sustain_point', 'volume_loop_start', 'volume_loop_end', 'panning_type',
               'panning_sustain_point', 'panning_loop_start', 'panning_loop_end', 'filter_envelope',
               'vibrato_envelope', 'vibrato_amplify') + _SAMPLE + _ENVELOPES
_CHANNEL = ('channel_panning', 'channel_volume', 'channel_chorus', 'channel_reverb', 'channel_status',
            '_track_pans', '_track_vols')

_Fields = tuple[tuple[str, Any], ...]


class _Reader:
    def __init__(self, song: Song, planes: _Planes, compare_slide_mode: bool):
        self.song = song
        self.compare_slide_mode = compare_slide_mode
        self.sounds = _Sounds(song, xm_frames=True)
        track = song.file_extension in ('it', 'mptm') or compare_slide_mode
        self.player = _Player(song, sounds=self.sounds) if track else None
        self.trace = PlaybackTrace(ticks=True) if self.player else None
        self.pitch_memory: dict[tuple[int, str], int] = {}
        self.planes = planes
        self.samples: dict[tuple[int, int | None], _Fields] = {}
        self.instruments: dict[int, tuple[Any, ...]] = {}
        self.channels = [self._channel(i) for i in range(song.n_channels)]
        self.last_note: dict[int, int] = {}
        self.last_sample: dict[int, object] = {}
        self.volume: int | None = getattr(song, 'global_volume', 64)
        self.slides: dict[int, str] = {}

    def rows(self, start_order: int | None) -> Iterator[PlaybackRowView]:
        if start_order is None and self.trace is None:
            return self.song.iter_playback_rows(include_cells=True)
        return self.song._iter_playback_rows(include_cells=True, start_order=start_order, trace=self.trace)

    def _channel(self, index: int) -> tuple[Any, ...]:
        song: Any = self.song
        settings = [song.is_channel_enabled(index)]
        for field in _CHANNEL:
            values = getattr(song, field, None)
            if values is not None and index < len(values):
                settings.append(values[index])
        if song.file_extension == '669':
            settings.append(song.get_default_channel_panning(index))
        if song.file_extension in ('mod', 'sfx', 'stp', 'ams') or (
                song.file_extension == 'med' and index >= len(song._track_pans)):
            settings.append(('side', index % 4 in (0, 3)))
        if song.file_extension == 'okt':
            # The two halves of a split hardware channel share its output side.
            slot = index
            for hardware, split in enumerate(song.channel_split):
                slot -= 2 if split else 1
                if slot < 0:
                    settings.extend((bool(split), hardware in (0, 3)))
                    break
        if song.file_extension == 's3m':
            raw = song.compact_to_raw_channel[index]
            pan = song.default_panning[raw] if song.default_pan_flag == 252 and song.default_panning else 0
            settings.append(pan & 15 if pan & 32 else ('side', bool(song.channel_settings[raw] & 8)))
        return tuple(settings)

    def _sound(self, cell: CellView, explicit: bool) -> _Fields:
        try:
            note = self.song._note_number(cell.period)
        except ValueError:
            if cell.channel not in self.last_note:
                return ()  # Instrument memory alone has no pitch to select a sample.
            note = self.last_note[cell.channel]
        else:
            self.last_note[cell.channel] = note
        sound = self.sounds.get(cell.instrument_idx, note)
        if sound is None:
            return ()
        sample: Any = sound.key
        loop = sound.loop
        end = loop[1] if loop and not sound.sustain else None
        if self.song.file_extension == 'mod' and sound.loop and not sound.loop[0]:
            end = None  # The first pass may play the whole sample.
        key = (id(sample), end)
        if key not in self.samples:
            fields: list[tuple[str, Any]] = [('settings', _parameters(sample, _SAMPLE))]
            if self.song.file_extension == 'mdl':
                for name in _ENVELOPES:
                    table = getattr(self.song, name + 's')
                    env = table.get(getattr(sample, name)) if getattr(sample, name + '_enabled') else None
                    fields.append((name, env._plays() if env is not None else None))
            if self.song.file_extension == 'med' and sample.synth is not None:
                synth = sample.synth._diff_view()
                fields.append(('program', _parameters(synth, ('volume_table', 'waveform_table',
                                                             'volume_speed', 'waveform_speed'))))
                if synth.sample is not None:
                    hybrid = (sample.repeat_point, sample.repeat_len) if sample.repeat_len > 2 else None
                    fields.append(('hybrid loop', hybrid))
                    fields.append(('hybrid', self.planes.read(synth.sample, None, 1)))
                fields.extend((f'wave {i}', self.planes.read(wave, None, 1)) for i, wave in enumerate(synth.waveforms))
            if hasattr(sample, 'waveform'):
                width = 2 if self.song._sample_is_16bit(sample) else 1
                left = self.planes.read(sample.waveform, end, width)
                right = getattr(sample, 'waveform_right', None) if getattr(sample, 'is_stereo', False) else None
                fields.extend((('waveform', left),
                               ('waveform_right', self.planes.read(right, end, width) if right is not None else left)))
            self.samples[key] = tuple(fields)
        inst = sound.instrument
        if id(inst) not in self.instruments:
            self.instruments[id(inst)] = _parameters(inst, _INSTRUMENT)
        # A non-PCM voice has no sample clock to express the mapped pitch.
        pitch = ('midi_note', sound.midi_note) if math.isinf(sound.frames) else ('rate', sound.rate)
        # A keyboard can select a different sample even when the instrument
        # is inherited. IT reloads its volume, including for identical PCM.
        previous = self.last_sample.get(cell.channel)
        self.last_sample[cell.channel] = sample
        if self.song.file_extension == 'ams' and sample.panning:
            # The sample supplies the pan from this attack onwards.
            self.channels[cell.channel] = (self.song.is_channel_enabled(cell.channel), sample.panning)
        reset = explicit or (self.song.file_extension in ('it', 'mptm') and previous is not None
                             and previous is not sample)
        return (pitch, ('volume', sound.volume), ('volume reset', reset),
                ('loop', loop), ('sustain', sound.sustain),
                ('pingpong', sound.pingpong), ('fadeout', sound.fadeout),
                ('instrument', self.instruments[id(inst)])) + self.samples[key]

    def _slide_mode(self, cell: CellView, start_seconds: float, struck: bool) -> bool | None:
        """Only attach the pitch table to commands whose slides use it."""
        player, ch = self.player, cell.channel
        if not self.compare_slide_mode or player is None or ch in player.skipped:
            return None
        xm = self.song.file_extension == 'xm'
        effect = cell.effect.upper()
        command = effect[:1] if xm or not effect else _played_effect_letter(effect)
        glide = 'glide' if xm or player.gxx else 'pitch'
        fine = False
        value = 0
        if xm and effect.startswith(('E1', 'E2', 'X1', 'X2')):
            key, value = effect[:2], int(effect[2:], 16)
            fine = True
        elif xm and command in ('1', '2'):
            key, value = command, int(effect[1:], 16)
        elif not xm and command in ('E', 'F'):
            key, value = 'pitch', int(effect[1:], 16)
        elif not xm and cell.vol_cmd in ('e', 'f'):
            key, value = 'pitch', cell.vol_val or 0
        elif command == ('3' if xm else 'G') or cell.vol_cmd == 'g' or ch in player.gliding:
            # IT can share glide speed with ordinary slides, even when
            # the command sets only memory without a target pitch.
            value = int(effect[1:], 16) if command in ('3', 'G') else cell.vol_val or 0
            key = glide
            if ch not in player.gliding:
                if value:
                    self.pitch_memory[ch, key] = value
                return None
        else:
            return None
        if value:
            self.pitch_memory[ch, key] = value
        else:
            value = self.pitch_memory.get((ch, key), 0)
        if not xm and command in ('E', 'F') and value >= 0xE0:
            fine, value = True, value & 15
        assert self.trace is not None and self.trace.ticks is not None
        if not value or (not fine and self.trace.ticks.ticks_per_repeat < 2):
            return None
        state = player.channels[ch]
        if not struck and (state is None or state.voice is None or state.voice.ends <= start_seconds):
            return None
        return getattr(self.song, 'uses_linear_frequency' if xm else 'uses_linear_slides')

    def _apply_pan(self, cell: CellView) -> None:
        """A direct pan replaces the initial left/right assignment, including on later rows."""
        fmt = self.song.file_extension
        if fmt not in ('ams', 'med', 'mod'):
            return
        settings = self.channels[cell.channel]
        if not isinstance(settings[-1], tuple) or settings[-1][0] != 'side':
            return
        if fmt == 'med':
            from .medsong import MEDSong, _K_PANNING
            assert isinstance(self.song, MEDSong)
            if not any(kind == _K_PANNING for kind, _ in self.song._cell_plays(cell)):
                return
        elif fmt == 'ams':
            # Volume occupies its own column. A later pitch or timing
            # command can displace an earlier pan from the effect column.
            effects = self.song._cell_effects(cell)
            last = next((fx for fx in reversed(effects) if fx and not fx.startswith('0C')), '')
            if not last.startswith('08'):
                return
        elif not cell.effect or self.song.decode_effect(cell.effect).name not in ('panning', 'coarse_panning'):
            return
        # The command and its value are already compared in their own fields.
        self.channels[cell.channel] = settings[:-1]

    def _voices(self, channel: int, attacks: int) -> _Fields:
        """Compare voice actions by onset visit, irrespective of how either bank is numbered."""
        assert self.player is not None
        state = self.player.channels[channel]
        if state is None:
            return ()
        background = []
        for voice in state.background:
            assert isinstance(voice.played, PlaybackRowView)
            background.append((voice.played.visit_idx, voice.released, voice.fading))
        return (('attacks', attacks), ('sample restart', channel in self.player.restarted),
                ('background voices', tuple(background)))

    def read(self, row: PlaybackRowView) -> tuple[int | None, tuple[Any, ...], dict[int, _Fields]]:
        commands: list[tuple[str, str]] = []
        channels = {}
        fmt = self.song.file_extension
        slid = False
        attacks: Counter[int] = Counter()
        if self.player is not None:
            assert self.trace is not None and self.trace.ticks is not None
            for voice in self.player.play_row(row, self.trace.ticks):
                attacks[voice.channel] += 1
                self.last_note[voice.channel] = voice.note
        pat = self.song.patterns[row.pattern_idx]
        explicit = {ch for ch, note in row_cells(pat, row.row) if note.instrument_idx}
        for cell in row.cells:
            skipped = self.player is not None and cell.channel in self.player.skipped
            fields: list[tuple[str, Any]] = []
            winner = None
            for name in ('period', 'vol_cmd', 'vol_val', 'volume', 'effect', 'effect2', 'effect3', 'effect4'):
                value = getattr(cell, name)
                if value is None or value == '':
                    continue
                if name.startswith('effect'):
                    if fmt in ('it', 'mptm', 's3m'):
                        value = _played_effect_letter(value) + value[1:]
                    kind = self.song._global_effect_kind(value)
                    if kind:
                        if skipped or not self.song._channel_plays_effects(cell.channel):
                            continue
                        if winner is None:
                            winner = _winning_effect(fmt, cell)
                            if winner is not None:
                                commands.append((winner[0], str(winner[1])))
                        if winner is not None:
                            continue
                        if fmt in ('it', 'mptm', 's3m', 'mod', 'xm'):
                            # The simulator already applied direct speed and tempo settings.
                            # Preserve stops, slides and zero-parameter memory commands.
                            if kind in ('F:speed', 'F:tempo', 'A') and value[1:] != '00':
                                continue
                            if kind == 'T' and int(value[1:], 16) >= 32:
                                continue
                            if (fmt == 'xm' and kind == 'G') or kind == 'V':
                                if slid:
                                    # Keep a later reset in order with the slides it can override.
                                    commands.append(('volume slide', value))
                                self.volume = int(value[1:], 16)
                                continue
                            if kind in ('W', 'H'):
                                slid = True
                                kind = 'volume slide'
                                if value[1:] == '00':
                                    value = self.slides.get(cell.channel, value)
                                else:
                                    self.slides[cell.channel] = value
                        commands.append((kind, value))
                        continue
                fields.append((name, value))
            if not skipped and (cell.instrument_idx or cell.period) and not _delay_skipped(fmt, cell.effect, row.speed):
                sound = self._sound(cell, cell.channel in explicit)
                fields.extend(sound)
                if fmt in ('it', 'mptm') and sound:
                    fields.extend(self._voices(cell.channel, attacks[cell.channel]))
            if fields:
                self._apply_pan(cell)
                mode = self._slide_mode(cell, row.start_seconds, cell.channel in attacks)
                if mode is not None:
                    fields.append(('linear slides', mode))
                fields.append(('channel settings', self.channels[cell.channel]))
                channels[cell.channel] = tuple(fields)
        # Keep the relative order of commands of the same kind (last one wins in some formats).
        commands.sort(key=lambda pair: pair[0])
        # A slide depends on the absolute level going in. Only the resulting level is unknown.
        volume = self.volume
        if slid:
            self.volume = None
        return volume, tuple(commands), channels


def _first_field(a: _Fields, b: _Fields, planes: _Planes) -> tuple[str, Any, Any]:
    left, right = dict(a), dict(b)
    for name in dict.fromkeys((*left, *right)):
        x, y = left.get(name), right.get(name)
        if x == y:
            continue
        if isinstance(x, _PCM) and isinstance(y, _PCM):
            i, p, q = planes.first(x, y)
            return f'{name}[{i}]', p, q
        if isinstance(x, _PCM) or isinstance(y, _PCM):
            return name, x is not None, y is not None
        return name, x, y
    raise AssertionError('Expected differing fields')


class _Permutation:
    """Two channels can still match iff their complete histories match."""

    def __init__(self, count: int):
        self.groups = [[0] * count, [0] * count]

    def compare(self, a: dict[int, _Fields], b: dict[int, _Fields]) -> tuple[_Fields, _Fields] | None:
        # Refine the partition using only the preceding class and the current cell.
        ids: dict[tuple[int, _Fields], int] = {}
        for groups, row in zip(self.groups, (a, b)):
            for i, previous in enumerate(groups):
                groups[i] = ids.setdefault((previous, row.get(i, ())), len(ids))
        left, right = map(Counter, self.groups)
        if left == right:
            return None
        # A surplus and a deficit within one preceding class explain the failure.
        index = list(ids)
        previous, first = index[next(iter(left - right))]
        second = next(index[j][1] for j in right - left if index[j][0] == previous)
        return first, second


def _compare(a: Song, b: Song, tol: float, unordered: bool, *,
             start_order: int | None = None) -> Iterator[MusicalDifference]:
    planes = _Planes()
    mode = {'xm': 'uses_linear_frequency', 'it': 'uses_linear_slides', 'mptm': 'uses_linear_slides'}.get(a.file_extension)
    compare_mode = mode is not None and getattr(a, mode) != getattr(b, mode)
    left, right = _Reader(a, planes, compare_mode), _Reader(b, planes, compare_mode)
    gain_a, gain_b = mix_gain(a), mix_gain(b)
    gain_changed = gain_a != gain_b
    permutation = _Permutation(max(a.n_channels, b.n_channels)) if unordered else None
    visits = 0
    for x, y in zip_longest(left.rows(start_order), right.rows(start_order)):
        if x is None or y is None:
            row = x if x is not None else y
            assert row is not None
            yield MusicalDifference(row.visit_idx, row.start_sec, 'row', 'present', x is not None, y is not None)
            return
        i, t = x.visit_idx, x.start_sec
        visits = i + 1
        if i == 0:
            for field in ('master_volume', 'mix_volume', 'panning_separation'):
                u, v = getattr(a, field, None), getattr(b, field, None)
                if u != v:
                    yield MusicalDifference(i, t, 'global', field, u, v)
        for field in ('start_seconds', 'end_seconds', 'speed', 'tempo'):
            u, v = getattr(x, field), getattr(y, field)
            if abs(u - v) > (tol if field.endswith('_seconds') else 0):
                yield MusicalDifference(i, t, 'timing', field, u, v)
        va, ga, ca = left.read(x)
        vb, gb, cb = right.read(y)
        if gain_changed and (left.samples or right.samples):
            for field, gain in gain_a.items():
                if gain != gain_b[field]:
                    yield MusicalDifference(i, t, 'global', field, gain, gain_b[field])
            gain_changed = False
        if va != vb:
            yield MusicalDifference(i, t, 'global', 'global_volume', va, vb)
        if ga != gb:
            yield MusicalDifference(i, t, 'global', 'commands', ga, gb)
        if permutation:
            mismatch = permutation.compare(ca, cb)
            if mismatch:
                name, u, v = _first_field(*mismatch, planes)
                yield MusicalDifference(i, t, 'channel', f'no consistent channel permutation for {name}', u, v)
                permutation = _Permutation(max(a.n_channels, b.n_channels))
        else:
            for ch in sorted(ca.keys() | cb.keys()):
                first, second = ca.get(ch, ()), cb.get(ch, ())
                if first != second:
                    name, u, v = _first_field(first, second, planes)
                    kind = 'cell' if name in CellView.__annotations__ else 'sample'
                    yield MusicalDifference(i, t, kind, f'channel {ch} {name}', u, v)
    if a._view_restart_position() != b._view_restart_position():
        loop_a, loop_b = a.get_loop_info(start_order=start_order), b.get_loop_info(start_order=start_order)
        if loop_a.loops != loop_b.loops or abs(loop_a.intro_seconds - loop_b.intro_seconds) > tol:
            yield MusicalDifference(visits, loop_a.total_seconds, 'loop', 'restart_seconds',
                                    loop_a.intro_seconds if loop_a.loops else None,
                                    loop_b.intro_seconds if loop_b.loops else None)


def musical_diff(a: Song, b: Song, *, time_tol: float = 1e-4, ignore_channel_order: bool = False,
                 max_differences: int | None = None) -> list[MusicalDifference]:
    """Compare two songs of the same format in playback order, up to the first repeat.

    Compare row times with absolute tolerance in seconds, speed and tempo,
    global commands independent of channel placement, and channel cells with
    their resolved sounds. Ignore titles, slot numbers and unused patterns.
    With ``ignore_channel_order=True`` a consistent channel permutation must
    preserve channel settings across all visits. Supply a positive
    ``max_differences`` to stop early. An empty list means no differences
    were found in this model. It does not certify rendered audio equivalence.
    """
    if not isinstance(a, Song) or not isinstance(b, Song):
        raise TypeError('Expected two songs of the same format.')
    a._check_same_format(b, 'musical_diff')
    if not isinstance(ignore_channel_order, bool):
        raise TypeError('ignore_channel_order must be a bool.')
    if isinstance(time_tol, bool) or not isinstance(time_tol, Real) or not math.isfinite(time_tol) or time_tol < 0:
        raise ValueError('time_tol must be a finite nonnegative number of seconds.')
    if max_differences is not None and (not _is_index(max_differences) or max_differences < 1):
        raise ValueError('max_differences must be a positive integer or None.')
    limit = min(int(max_differences), sys.maxsize) if max_differences is not None else None
    return list(islice(_compare(a, b, time_tol, ignore_channel_order), limit))
