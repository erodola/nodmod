"""Lossless sample passes. All slot numbers still used by a pattern or map stay fixed."""
from __future__ import annotations

from array import array
from copy import copy
from typing import Any, Iterator

from .effects import _played_effect_letter

_IT = ('it', 'mptm')
_NESTED = ('xm', 'imf', 'ams', 'mdl')


def _empty_pcm(sample) -> None:
    """Keep the original header, apart from the length and now invalid loop."""
    sample.waveform = array('h' if sample.is_16bit else 'b')
    if sample.is_stereo:
        sample.waveform_right = sample.waveform[:]
    sample.repeat_point = sample.repeat_len = 0
    if hasattr(sample, 'loop_type'):  # XM
        sample.loop_type = 0
        sample._loop_bytes = None
    else:  # S3M
        sample.flags &= ~1


def _banks(song) -> Iterator[tuple[str, list[Any], set[int], bool]]:
    """One-based references from all stored cells, or from the entire keyboard map."""
    fmt = song.file_extension
    if fmt in _NESTED:
        for i, inst in enumerate(song.instruments, 1):
            if fmt == 'mdl':
                used = {n for n, span in enumerate(song._note_spans(inst), 1) if span is not None}
            else:
                used = {int(v) + 1 for v in inst.sample_map or [0]}
            yield f"instrument {i} ", inst.samples, used, True
    elif fmt == 'dbm':
        raise ValueError("one sample per instrument")
    else:
        if fmt == 'gt2' or fmt in _IT and song.uses_instruments:
            used = {v for inst in song.instruments for _, v in inst.keyboard}
        else:
            used = set(song._note_numbers_used(len(song.samples)))
        yield '', song.samples, used, fmt in _IT


def remove_unused_instruments(song) -> list[str]:
    if not hasattr(song, 'instruments') or not getattr(song, 'uses_instruments', True):
        raise ValueError("no instrument bank in use")
    used = set(song._note_numbers_used(len(song.instruments)))
    actions = []
    for i in range(len(song.instruments), 0, -1):
        if i in used:
            continue
        inst = song.instruments[i - 1]
        if song.file_extension == 'xm' and not inst.samples:
            # A sample-less header can itself select playback compatibility.
            continue
        if i == len(song.instruments):
            song.instruments.pop()
        elif song.file_extension == 'ams' and song._v1 and not any(s.length for s in inst.samples):
            # AMS 1.x reloads every interior slot with one sample header, even
            # when it was saved empty. There is no instrument to remove again.
            continue
        elif song.file_extension == 'xm':
            # In XM a sample-less instrument has a different header. Introducing
            # even one of them can change the playback rules for the entire song.
            if not any(s.length for s in inst.samples):
                continue
            for sample in inst.samples:
                _empty_pcm(sample)
            actions.append(f"emptied instrument {i}, retaining XM sample headers")
            continue
        else:
            if not (getattr(inst, 'samples', None) or getattr(getattr(inst, 'sample', None), 'length', 0)
                    or any(number for _, number in getattr(inst, 'keyboard', ()))):
                continue
            song.remove_instrument(i)
        actions.append(f"removed instrument {i}")
    if song.file_extension == 'xm':
        song.n_instruments = len(song.instruments)
    return actions


def remove_unused_samples(song) -> list[str]:
    if song.file_extension == 'med':
        raise ValueError("synthetic instruments and shared sample data")
    actions = []
    for label, bank, used, shrink in _banks(song):
        for i in range(len(bank), 0, -1):
            if i in used:
                continue
            sample = bank[i - 1]
            if shrink and i == len(bank):
                bank.pop()
            elif sample.length and song.file_extension == 's3m':
                # S3M headers can select replay rules even on unused slots.
                # Another slot may still play this very same sample object.
                bank[i - 1] = copy(sample)
                _empty_pcm(bank[i - 1])
            elif sample.length and song.file_extension != 'mdl':
                # Don't shift a live note or keyboard map, or reset name-only slots.
                bank[i - 1] = type(sample)()
            else:
                continue
            actions.append(f"removed {label}sample {i}")
    if actions and hasattr(song, '_update_n_actual_samples'):
        song._update_n_actual_samples()
    return actions


def pcm_size(song) -> int:
    return sum(int(s.length) * (2 if song._sample_is_16bit(s) else 1)
               * (2 if getattr(s, 'is_stereo', False) else 1) for s in song._all_samples())


def _check_addressing(song) -> None:
    fmt = song.file_extension
    if fmt not in ('mod', 'xm', 's3m', *_IT) or getattr(song, '_stk_version', None) is not None:
        raise ValueError("unsupported PCM layout")
    # Include hidden patterns, zero-parameter memory recalls, high offsets,
    # reverse playback and extended volume-column offsets. A command in one
    # pattern can affect a note in another through instrument/effect memory.
    def unsafe(effect: str) -> bool:
        if fmt in ('mod', 'xm'):
            return effect.upper().startswith(('9', 'EF', 'X9'))
        played = _played_effect_letter(effect) + effect[1:].upper()
        return played.startswith(('O', 'SA', 'S9', 'S00'))

    if any((n.effect and unsafe(n.effect)) or getattr(n, 'vol_cmd', '').lower() == 'o'
           for p in song.patterns for _, _, n in p._cells_by_channel()):
        raise ValueError("offset, reverse or sample-changing effects")


def edit_pcm(song, name: str, skipped: list[str]) -> list[str]:
    fmt = song.file_extension
    if name == 'stereo_to_mono' and fmt not in _IT:
        raise ValueError("only IT and MPTM stereo samples")
    _check_addressing(song)
    actions = []
    for i, s in enumerate(song._all_samples(), 1):
        if not s.length:
            continue
        label = f"Sample {i}"
        stereo = getattr(s, 'is_stereo', False)
        wide = getattr(s, 'is_16bit', False)
        if name == 'reduce_bit_depth' and not wide or name == 'stereo_to_mono' and not stereo:
            continue
        end = int(s.repeat_point) + int(s.repeat_len)
        if name == 'trim_samples':
            if not 0 < end < s.length or s.repeat_len <= 0:
                continue
            # On short loops interpolation can still read past the loop end.
            if (s.repeat_point < 0 or s.repeat_len < 4 or not getattr(s, 'loop_type', 1)
                    or getattr(s, 'sustain_loop_type', 0) or getattr(s, 'sustain_loop_len', 0)
                    or fmt == 'mod' and (not s.repeat_point or end % 2)):
                skipped.append(f"{label} has an ambiguous, inactive or sustain loop")
                continue
        if (getattr(s, '_loop_bytes', None) or getattr(s, '_mptm_cues', None)
                or getattr(s, 'pack', 0) or getattr(s, '_type_extra', 0)):
            skipped.append(f"{label} has extended sample data")
            continue
        left = s.waveform
        right = getattr(s, 'waveform_right', None)
        planes = [left] if right is None else [left, right]
        if stereo != (right is not None) or any(
                not isinstance(p, array) or p.typecode != ('h' if wide else 'b') or len(p) != s.length for p in planes):
            skipped.append(f"{label} is not standard signed PCM")
            continue
        if name == 'trim_samples':
            actions.append(f"{label} trimmed from {s.length} to {end} frames")
            s.waveform = left[:end]
            if right is not None:
                s.waveform_right = right[:end]
        elif name == 'reduce_bit_depth':
            if any(v % 256 for p in planes for v in p):
                skipped.append(f"{label} needs 16 bits")
                continue
            s.waveform = array('b', (v // 256 for v in left))
            if right is not None:
                s.waveform_right = array('b', (v // 256 for v in right))
            s.is_16bit = False
            if fmt == 's3m':
                s.flags &= ~4
            actions.append(f"{label} reduced to 8 bits")
        elif left == right:
            s.is_stereo = False
            s.waveform_right = None
            actions.append(f"{label} reduced to mono")
        else:
            skipped.append(f"{label} has different stereo channels")
    return actions
