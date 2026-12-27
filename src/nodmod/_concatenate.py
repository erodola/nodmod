"""Join songs of one format and check the result against the rows each played."""

from bisect import bisect_left
from collections.abc import Sequence
from io import BytesIO
from math import isclose
from typing import Any, NamedTuple, TypeVar

from ._edit_playback import GlobalVolumes, VolumeRow, check_grid_budget, mix_gain
from ._note_events import _Player
from ._sample_bank import _SampleBankMixin
from ._song_util import _index
from .effects import EFFECT_CODES, _played_effect_letter, _winning_effect, format_named_effect
from .instrument_memory import _NON_TRIGGER_PERIODS, _has_number_only_cells, _delay_skipped
from .itsong import ITSong
from .modsong import MODSong
from .playback import PlaybackEnd, PlaybackTrace, PlayedRow, order_positions, pattern_notes, playable_orders, row_cells
from .song import Song
from .types import ITNote, Pattern

_SongT = TypeVar('_SongT', bound=Song)
_MAX_STEPS = 250_000


def _check_settings(first: Song, song: Song) -> None:
    """One header and one channel layout must do for every part."""
    if isinstance(song, MODSong) and song.n_sample_slots != 31:
        raise ValueError("concatenate_songs needs 31-sample MODs.")
    if len(getattr(song, 'sequences', [song])) != 1:
        raise ValueError("concatenate_songs needs one sequence per song.")
    if song.file_extension == 'med' and (getattr(song, 'sections') != [0] or getattr(song, 'sequences')[0].commands):
        raise ValueError("MED concatenation needs one section without play sequence commands.")
    if isinstance(song, ITSong) and song._plugin_data:
        raise ValueError("Cannot combine IT plugin routing.")
    if getattr(song, '_bank_unused', None) or getattr(song, '_bank_free', None):
        raise ValueError("Cannot move stored samples outside the instrument bank.")
    for name in ('uses_instruments', 'flags', 'linear_slides', 'channel_settings', 'channel_split',
                 'channel_panning', 'channel_volume', 'default_panning', 'channel_status', '_muted_channels',
                 'channel_enabled', 'master_volume', 'mix_volume', 'panning_separation', 'tempo_mode',
                 'tempo_swing', 'version', 'version_minor', 'SAMPLES', 'timer', 'flags2', 'play_transpose',
                 '_track_vols', '_track_pans'):
        if getattr(song, name, None) != getattr(first, name, None):
            raise ValueError(f"Cannot combine songs with different {name.lstrip('_')} settings.")
    if song.file_extension == 'dsym' and getattr(first, '_effects') != getattr(song, '_effects'):
        raise ValueError("Cannot combine Digital Symphony songs with different effect masks.")
    if song.file_extension == 'gt2' and getattr(first, 'channel_volumes') != getattr(song, 'channel_volumes'):
        raise ValueError("Cannot combine GT2 songs with different channel_volumes settings.")
    if song._effect_format == 'stm' and getattr(first, 'global_volume') != getattr(song, 'global_volume'):
        raise ValueError("STM and STX have no command to change global volume.")


def _slots(song: _SampleBankMixin, named: set[int]) -> list[int]:
    """A fixed-size bank has gaps. Reserve even a silent slot if a pattern names it."""
    return [i for i, sample in enumerate(song.samples, 1)
            if i in named or sample.length or sample.name or getattr(sample, 'filename', '')
            or getattr(sample, 'instrument_type', 0) or sample.finetune or sample.repeat_point
            or sample.repeat_len > 2 or sample.volume not in (0, 64) or sample.tune
            or getattr(sample, 'c2spd', 8363) not in (0, 8363)
            or any(getattr(sample, key, 0) for key in ('midi_channel', 'midi_preset', 'hold', 'decay',
                                                       'default_pitch', 'transpose', 'is_opaque'))]


def _merge_gt2_instruments(dest: Any, part: Any, samples: dict[int, int]) -> dict[int, int]:
    """Relocate independent keyboard and envelope references in the appended bank."""
    base = len(dest.instruments)
    if base + len(part.instruments) > dest.MAX_INSTRUMENTS:
        raise ValueError("The combined GT2 instrument bank exceeds 255 slots.")
    # A mapped sample takes its gain from the instrument at the *sample*
    # slot. Appending instruments can also change an implicit full gain.
    gains = {slot: dest._gain(slot) for inst in dest.instruments for _, slot in inst.keyboard if slot}
    gains.update((new, part._gain(old)) for old, new in samples.items())
    for inst in part.instruments:
        inst.keyboard = [(transpose, samples[i] if i else 0) for transpose, i in inst.keyboard]
    for table, field in (('volume_envelopes', 'volume_envelope'), ('pitch_envelopes', 'tone_envelope'),
                         ('panning_envelopes', 'panning_envelope')):
        target = getattr(dest, table)
        source = getattr(part, table)
        # A reference to an absent program must remain silent after a join.
        used = set(target) | {getattr(inst, field) for inst in dest.instruments}
        needed = set(source) | {getattr(inst, field) for inst in part.instruments}
        needed.discard(0)
        free = [i for i in range(1, 256) if i not in used]
        if len(needed) > len(free):
            raise ValueError(f"Not enough GT2 slots for {table}.")
        mapping = dict(zip(sorted(needed), free))
        target.update((mapping[i], program) for i, program in source.items())
        for inst in part.instruments:
            setattr(inst, field, mapping.get(getattr(inst, field), 0))
    dest.instruments.extend(part.instruments)
    dest._restore_gains(gains)
    return {i: base + i for i in range(1, len(part.instruments) + 1)}


def _merge_bank(dest: Any, part: Any, occupied: set[int]) -> None:
    """Redirect every pattern in a private copy, played or not."""
    named = {_index('sample or instrument index', cell.instrument_idx)
             for pat in part.patterns for cell in pattern_notes(pat) if cell.instrument_idx}
    if isinstance(part, _SampleBankMixin):
        samples = named
        if part.file_extension == 'gt2':
            instruments = getattr(part, 'instruments')
            if any(not 1 <= i <= len(instruments) for i in named):
                raise ValueError("A GT2 pattern names a missing instrument.")
            samples = {i for inst in instruments for _, i in inst.keyboard if i}
        if any(not 1 <= i <= part._bank_size for i in samples):
            raise ValueError("A pattern names a sample outside the sample bank.")
        used = _slots(part, samples)
        if part is dest:
            occupied.update(used)
            return
        free = [i for i in range(1, dest._bank_size + 1) if i not in occupied]
        if len(used) > len(free):
            raise ValueError(f"Not enough sample slots in {dest._format_label()} "
                             f"({len(used)} needed, {len(free)} free).")
        mapping = dict(zip(used, free))
        for old, new in mapping.items():
            dest.samples[new - 1] = part.samples[old - 1]
        occupied.update(mapping.values())
        dest._update_n_actual_samples()
        if part.file_extension == 'gt2':
            mapping = _merge_gt2_instruments(dest, part, mapping)
    elif isinstance(part, ITSong):
        # Even sample-mode files can contain instruments. Move each sample exactly once,
        # including those no keyboard names, and preserve sharing across keyboards.
        sample_base = 0 if part is dest else len(dest.samples)
        inst_base = 0 if part is dest else len(dest.instruments)
        if sample_base + len(part.samples) > 255 or inst_base + len(part.instruments) > 255:
            raise ValueError("The combined IT sample or instrument bank exceeds 255 slots.")
        for inst in part.instruments:
            if any(not 0 <= i <= len(part.samples) for _, i in inst.keyboard):
                raise ValueError("An IT instrument names a missing sample.")
            inst.keyboard = [(pitch, int(i) + sample_base if i else 0) for pitch, i in inst.keyboard]
        count, base = ((len(part.instruments), inst_base) if part.uses_instruments
                       else (len(part.samples), sample_base))
        mapping = {i: base + i for i in range(1, count + 1)}
        if part is not dest:
            dest.instruments.extend(part.instruments)
            dest.samples.extend(part.samples)
    else:
        # Instruments own their samples. Use the format's copy for shared resources
        # such as MDL's numbered envelope tables.
        mapping = {i: i if part is dest else dest.copy_instrument_from(part, i)
                   for i in range(1, len(part.instruments) + 1)}
    if not named.issubset(mapping):
        raise ValueError("A pattern names a missing instrument or sample.")
    if any(mapping[i] > dest._CELL_INSTRUMENT_MAX for i in named):
        raise ValueError("A remapped instrument number exceeds the format's cell limit.")
    part._renumber_notes(mapping)


def _normalize_commands(part: Song) -> None:
    """Make aliased control commands visible to jump relocation and boundary resets."""
    if part.file_extension in ('it', 'mptm', 's3m'):
        for pat in part.patterns:
            for _, _, note in pat._cells_by_channel():
                if note.effect:
                    letter = _played_effect_letter(note.effect)
                    if letter != note.effect[0] and letter in part.GLOBAL_EFFECTS:
                        pat._build_grid_for_edit()
                        note.effect = letter + note.effect[1:]


def _unique_pattern(song: Song, entry: int) -> Pattern:
    """Keep edits to a boundary row local to its order."""
    idx = song.pattern_seq[entry]
    if song.pattern_seq.count(idx) > 1:
        idx = song.detach_pattern(entry)
    return song.patterns[idx]


def _continue_at(song: Song, entry: int, row: int, target: int) -> None:
    """Leave a terminal jump's row at the same time but continue at row zero of the next song."""
    pat = _unique_pattern(song, entry)
    if song._effect_format == 'stm':
        # STM and STX defer Bxx to a later break or to the pattern's last free row.
        jumps = [(r, ch, note) for ch, r, note in pat._cells_by_channel()
                 if r <= row and note.effect.startswith('B')]
        if jumps:
            pat._build_grid_for_edit()
            max(jumps)[2].effect = format_named_effect('stm', 'position_jump', target)
    for channel, note in row_cells(pat, row):
        for column in song._EFFECT_COLUMNS:
            effect = getattr(note, column)
            if not effect:
                continue
            if song._is_jump(effect):
                low = song._jump_extension(pat, channel, row)
                high = target if low is None else target >> 8
                if high > 255:
                    raise ValueError(f"The jump to order {target} does not fit in the effect column.")
                pat._build_grid_for_edit()
                setattr(note, column, song._jump_text(effect)[:-2] + f'{high:02X}')
                if low is not None:
                    low.effect = low.effect[:-2] + f'{target & 255:02X}'
            elif song.decode_effect(effect).name in ('pattern_break', 'long_pattern_break'):
                pat._build_grid_for_edit()
                setattr(note, column, effect[:-2] + '00')


def _volume(song: Song) -> int:
    return getattr(song, 'global_volume', 127 if song.file_extension == 'ams' else 64)


class _FinalState(NamedTuple):
    speed: int
    tempo: float | None
    volume: int | None


def _record(part: Song, base: int, expected: list[PlayedRow], volumes: list[VolumeRow],
            latched: set[int], pitches: dict[int, int] | None, number: int) -> tuple[PlaybackEnd, _FinalState]:
    """Record the part before editing, with order numbers and row ends in the joined timeline."""
    elapsed = expected[-1].end if expected else 0.0
    # For MPTM pickups carry only the outgoing pitch into the new part. A
    # strike before a local pitched cell is a new attack, not a ringing tail.
    player = _Player(part) if pitches is not None else None
    if player is not None and pitches:
        for index, state in enumerate(player.channels):
            if state is not None:
                state.note = pitches.get(index)
    trace = PlaybackTrace(ticks=player is not None)
    local: set[int] = set()
    volume: int | None = _volume(part)
    reader = GlobalVolumes(part)
    for played in part._simulate(trace=trace):
        if len(expected) >= _MAX_STEPS:
            raise ValueError(f"The combined song exceeds the {_MAX_STEPS} playback step limit.")
        if played.sequence_idx is None:
            raise ValueError("Cannot concatenate playback beyond an end marker.")
        expected.append(played._replace(sequence_idx=base + played.sequence_idx, end=elapsed + played.end))
        volumes.append(reader.read(part.patterns[played.pattern_idx], played.row))
        if player is not None:
            assert trace.ticks is not None
            for attack in player.play_row(played, trace.ticks):
                if player._channel(attack.channel).cell is None:
                    raise ValueError(f"Part {number}, order {played.order_idx}, row {played.row}, "
                                     f"channel {attack.channel} would recall the previous song's pitch.")
        tempo: float | None = played.tempo
        for ch, note in row_cells(part.patterns[played.pattern_idx], played.row):
            if _delay_skipped(part.file_extension, note.effect, played.speed):
                continue
            trigger = note.period not in _NON_TRIGGER_PERIODS
            if note.instrument_idx:
                local.add(ch)
            elif trigger and ch in latched and ch not in local:
                raise ValueError(f"Part {number}, order {played.order_idx}, row {played.row}, channel {ch} "
                                 "would recall the previous song's instrument.")
            for col in part._EFFECT_COLUMNS:
                fx = getattr(note, col)
                if fx:
                    name = part.decode_effect(fx).name or ''
                    if name.startswith('global_volume'):
                        volume = None
                    if name.startswith('tempo_slide'):
                        # The row reports its first tick. Its last tick can have a different tempo.
                        tempo = None
    latched.update(local)
    if pitches is not None and player is not None:
        for index, state in enumerate(player.channels):
            if state is not None and state.note is not None:
                pitches[index] = state.note
    end = trace.end
    if end is None or end.last_order is None:
        raise ValueError("Cannot concatenate a song that plays no rows.")
    return end, _FinalState(expected[-1].speed, tempo, volume)


def _boundary(song: Song, first: PlayedRow, previous: _FinalState) -> bool:
    """Restore changed defaults and report whether a global-volume reset was needed."""
    fmt = song._effect_format
    codes = EFFECT_CODES[fmt]
    pat = song.patterns[first.pattern_idx]
    present: set[str] = set()
    fine_slide: int | None = None
    enabled = {ch for ch in range(song.n_channels) if song._channel_plays_effects(ch)}
    if fmt == 'dbm':
        # A seemingly empty column can carry a command displaced from another cell.
        loaded = GlobalVolumes(song).dbm_row(pat, 0)
        enabled.difference_update(loaded)
        present.update('global_volume' if name == 'GLOBALVOLUME' else name.lower()
                       for name, _ in loaded.values())
    for channel, note in row_cells(pat, 0):
        if fmt == 'dbm':
            continue
        if (isinstance(song, ITSong) and isinstance(note, ITNote) and note.instrument_idx
                and song.uses_instruments and song._ignores_unmapped_cells()):
            if not note.period and note.instrument_idx <= len(song.instruments):
                inst = song.instruments[note.instrument_idx - 1]
                if not 1 <= inst.midi_channel <= 17 and any(not sample for _, sample in inst.keyboard):
                    # An instrument-only cell may depend on the preceding part's last pitch.
                    if note.effect and song._global_effect_kind(note.effect):
                        raise ValueError("A boundary command depends on the previous song's note memory.")
                    enabled.discard(channel)
            if song._cell_is_ignored(note, channel, [0] * song.n_channels):
                enabled.discard(channel)
        if channel not in enabled:
            continue
        winner = _winning_effect(fmt, note)
        if winner is not None:
            present.add(winner[0])
            continue
        for column in song._EFFECT_COLUMNS:
            effect = getattr(note, column)
            if effect:
                info = song.decode_effect(effect)
                command = info.name
                if (fmt in ('it', 'mptm') and command == 'global_volume_slide' and info.x and info.y
                        and 15 in (info.x, info.y) and fine_slide is None):
                    fine_slide = channel
                if command and (command != 'speed' or int(effect[-2:], 16)):
                    present.add(command)
    resets = []
    if fmt == 'stm':
        if (previous.speed, previous.tempo) != (first.speed, first.tempo) and 'speed' not in present:
            resets.append(f"A{getattr(song, 'tempo_byte') or 0x60:02X}")
    else:
        if 'speed' in codes and 'speed' not in present and previous.speed != first.speed and fmt != '669':
            resets.append(format_named_effect(fmt, 'speed', first.speed))
        if 'tempo' in codes and 'tempo' not in present and previous.tempo != first.tempo:
            if int(first.tempo) != first.tempo:
                raise ValueError("Cannot restore a fractional tempo with a single command.")
            value = getattr(song, 'med_tempo') if fmt == 'med' else int(first.tempo)
            resets.append(format_named_effect(fmt, 'tempo', value))
    reset_volume = 'global_volume' in codes and 'global_volume' not in present and previous.volume != _volume(song)
    if reset_volume:
        resets.append(format_named_effect(fmt, 'global_volume', _volume(song)))
    if not resets:
        return False
    pat = _unique_pattern(song, 0)
    free = [ch for ch in range(pat.n_channels) if ch in enabled
            and not any(getattr(pat.data[ch][0], col) for col in song._EFFECT_COLUMNS)]
    free.sort(key=lambda ch: bool(pat.data[ch][0].instrument_idx))
    if len(free) < len(resets):
        raise ValueError(f"Not enough free effects on the first row for boundary commands {', '.join(resets)}.")
    if reset_volume and fine_slide is not None:
        # Fine Wxy acts on tick zero, in channel order. Reserve an earlier slot for
        # the volume reset before assigning speed and tempo the remaining columns.
        slot = next((ch for ch in free if ch < fine_slide), None)
        if slot is None:
            raise ValueError(f"Cannot reset global volume before the fine slide on channel {fine_slide}.")
        pat.data[slot][0].effect = resets.pop()
        free.remove(slot)
    for channel, effect in zip(free, resets):
        pat.data[channel][0].effect = effect
    return reset_volume


def _check_rows(song: Song, expected: list[PlayedRow], volumes: list[VolumeRow], loop: tuple[int, int] | None) -> None:
    """Check all visits. Tick additions start at a different float in later parts."""
    trace = PlaybackTrace()
    count = 0
    reader = GlobalVolumes(song)
    for played in song._simulate(trace=trace):
        if count == len(expected):
            raise ValueError("The joined song keeps playing after the last input ends.")
        was = expected[count]
        if ((played.sequence_idx, played.row, played.speed, played.tempo) !=
                (was.sequence_idx, was.row, was.speed, was.tempo)
                or not isclose(played.end, was.end, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError(f"Cannot preserve playback at order {was.sequence_idx}, row {was.row}.")
        if reader.read(song.patterns[played.pattern_idx], played.row) != volumes[count]:
            raise ValueError(f"Cannot preserve global volume at order {was.sequence_idx}, row {was.row}.")
        count += 1
    if count != len(expected):
        raise ValueError("Playback would stop before the end of the joined song.")
    assert trace.end is not None
    if loop is not None and (trace.end.loop_order, trace.end.loop_row) != loop:
        raise ValueError("The joined song cannot preserve the final loop target.")


def concatenate_songs(songs: Sequence[_SongT], *, on_overflow: str = 'raise') -> _SongT:
    """Join two or more songs of one format on independent copies.

    Return a song of the first input's class and with its header. Append all banks and
    patterns, relocating sample, instrument and jump numbers. Redirect earlier terminal
    jumps and restore changed timing and global volume on incoming first rows.

    :raises TypeError: The input is not a sequence of songs of the same type.
    :raises ValueError: Fewer than two songs, incompatible settings, no room for an edit,
        or the joined song would play different rows or timing. Only ``on_overflow='raise'``
        is supported. No samples, instruments or patterns are dropped to make room.
    """
    if not isinstance(songs, Sequence) or not all(isinstance(s, Song) for s in songs):
        raise TypeError("concatenate_songs needs a sequence of songs.")
    if len(songs) < 2:
        raise ValueError("concatenate_songs needs at least two songs.")
    if on_overflow != 'raise':
        raise ValueError("The only supported on_overflow policy is 'raise'.")
    first = songs[0]
    for source in songs[1:]:
        first._check_same_format(source, 'concatenate_songs')
    first._check_order_count(sum(len(s.pattern_seq) for s in songs))
    channels = max(s.n_channels for s in songs)
    check_grid_budget(songs, channels)
    expected: list[PlayedRow] = []
    volumes: list[VolumeRow] = []
    occupied: set[int] = set()
    latched: set[int] = set()
    pitches: dict[int, int] | None = None
    if first.file_extension == 'mptm' and any(_has_number_only_cells(s) for s in songs[1:]):
        pitches = {}
    previous: _FinalState | None = None
    joined = first.copy()
    for number, source in enumerate(songs):
        part = source.copy() if number else joined
        if not part.pattern_seq:
            raise ValueError("Cannot concatenate a song with an empty order list.")
        part._check_saved_orders(len(part.patterns) - 1)
        _normalize_commands(part)
        setup = part._timing_setup()
        orders = list(order_positions(setup))
        if len(orders) != len(part.pattern_seq) or any(setup.patterns[i] is None for i in part.pattern_seq):
            raise ValueError("Cannot concatenate an order list with missing patterns.")
        base = len(joined.pattern_seq) if number else 0
        if set(playable_orders(setup)).difference(orders):
            raise ValueError("Cannot join orders after an end marker. Extract the subsong first.")
        start = len(expected)
        end, state = _record(part, base, expected, volumes, latched, pitches, number + 1)
        gain = mix_gain(part)
        if part.n_channels < channels:
            part.set_n_channels(channels)
        if gain != mix_gain(joined) and next(source.iter_note_events(), None) is not None:
            reason = 'IMF amplification' if 'amplification' in gain else 'channel count'
            raise ValueError(f"Part {number + 1} would change mix level due to different {reason}.")
        _check_settings(joined, part)
        # Normalize skip markers. Jump parameters count raw entries, not just pattern_seq.
        restart = bisect_left(orders, setup.restart)
        if restart >= len(orders):
            restart = 0
        part._renumber_jumps(lambda target: base + (bisect_left(orders, target) if target <= orders[-1] else restart))
        if number + 1 < len(songs):
            last = expected[-1]
            assert last.sequence_idx is not None
            entry = last.sequence_idx - base
            if end.via in ('jump', 'break'):
                _continue_at(part, entry, last.row, base + len(orders))
            elif part.file_extension == 'xm' and end.loop_row:
                # The last E60 can otherwise start the next pattern partway down.
                _unique_pattern(part, entry)
                part.set_pattern_break(entry, 0, last.row, 0, if_occupied='free_channel')
        if previous is not None and _boundary(part, expected[start], previous):
            volumes[start] = GlobalVolumes(part).read(part.patterns[part.pattern_seq[0]], 0)
        _merge_bank(joined, part, occupied)
        if number:
            offset = len(joined.patterns)
            if joined._MAX_PATTERNS is not None and offset + len(part.patterns) > joined._MAX_PATTERNS:
                raise ValueError(f"{joined._format_label()} holds at most {joined._MAX_PATTERNS} patterns.")
            names = getattr(joined, 'pattern_names', None)
            if names is not None and (part_names := getattr(part, 'pattern_names', None)):
                names.extend([''] * (offset - len(names)) + part_names)
            joined.patterns.extend(part.patterns)
            joined.pattern_seq.extend(offset + int(i) for i in part.pattern_seq)
        previous = state
    if isinstance(joined, MODSong):
        # A MOD stores patterns up to the largest order byte, including orders after the song length.
        top = len(joined.patterns) - 1
        joined._order_tail = bytes([top]) if top > max(joined.pattern_seq) else b''
    if hasattr(joined, 'order_list_raw'):
        joined.order_list_raw = list(joined.pattern_seq)
    if hasattr(joined, '_order_raw'):
        joined._order_raw = b''
    joined._sequence_changed()
    joined.invalidate_caches()
    # A single song class can also cover layouts with no stored restart.
    set_restart = getattr(joined, 'set_restart_position', None) if joined._view_restart_position() is not None else None
    if set_restart is not None:
        set_restart(base + restart)
    loop = None
    if (set_restart is not None or end.via == 'jump') and end.loop_order is not None and end.loop_row is not None:
        loop = (base + bisect_left(orders, end.loop_order), end.loop_row)
    _check_rows(joined, expected, volumes, loop)
    loaded = type(joined)()
    loaded.load(BytesIO(joined.to_bytes()))
    if len(loaded.patterns) < len(joined.patterns) or loaded.pattern_seq != joined.pattern_seq:
        raise ValueError("The joined song would lose patterns or orders when saved.")
    _check_rows(loaded, expected, volumes, loop)
    return joined
