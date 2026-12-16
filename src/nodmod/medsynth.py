"""OctaMED synthetic and hybrid instruments: their sound, as :class:`MEDSynth` (``MEDSample.synth``).

A synthetic instrument plays short waveforms under two programs, run step by
step while a note plays: the volume table sets the volume, the waveform table
picks the waveform and bends the pitch. A hybrid instrument plays a sample
under the same programs (its first waveform is the sample). The file stores
such an instrument (big-endian) as:

- an instrument header: a 32-bit length (272, the size of what follows up to
  the waveform offsets) and a 16-bit type, -1 (synthetic) or -2 (hybrid);
- a byte of default decay (the instrument's decay, as OctaMED keeps it), 3
  reserved bytes, a copy of the hybrid sample's loop in words (start, length:
  16 bits each), the tables' lengths (16 bits each, 0-128), their speeds (a
  byte each) and the waveform count (16 bits, 0-64);
- the volume table and the waveform table, 128 bytes each;
- one 32-bit offset per waveform, from the start of the instrument;
- the waveforms: a synthetic one is its length in words (16 bits) and its
  signed 8-bit values; a hybrid instrument's first one is its sample, an
  instrument header of its own (the length in bytes, type 0) and its values.

An instrument whose waveforms take more bytes in all than it stores (offsets
that repeat, or waveforms that overlap) does not read as one: it is kept as
stored, so that reading it takes no more memory than its size.

A hybrid instrument's loop is read as a sample's is: from the song's sample
entry (in words), and from the instrument extension when the file has one
(with 6 bytes or more, its loop flag says whether the sample loops; with 18
bytes or more, it holds the loop in bytes). Saving writes the loop to all of
them, and to the copy in the instrument.
"""

from __future__ import annotations

import numbers
import array
import struct
from typing import Any

__all__ = ['MEDSynth']

HEADER_SIZE = 278                # the instrument header and the synthetic one, up to the waveform offsets
_FIELDS = '>IhB3sHHHHBBH'        # length, type, default decay, reserved, loop, table lengths, speeds, count
_TABLE = 128
_MAX_WAVEFORMS = 64
_MAX_WAVEFORM_BYTES = 2 * 0xFFFF
_MAX_SAMPLE_BYTES = 0x7FFFFFFF
_SYNTH, _HYBRID = -1, -2
_UNSET = object()


class MEDSynth:
    """The sound of an OctaMED synthetic or hybrid instrument: its programs and waveforms.

    A :class:`MEDSample` holds one in ``synth`` (``None`` for samples). Set
    ``sample.synth = MEDSynth(...)`` to make a slot such an instrument (its type
    follows: -2 with a ``sample``, else -1), ``None`` to empty it.

    - ``volume_table``: the volume program, up to 128 bytes (0-255) run one
      step every ``volume_speed`` ticks: 0-64 set the volume; ``F0 n`` sets
      the speed, ``F1 n`` waits n steps, ``F2 n`` / ``F3 n`` slide the volume
      down / up by n per step, ``F4 w`` / ``F5 w`` play waveform w as a
      one-shot / looping volume envelope, ``FA n`` makes the waveform program
      jump to step n, ``FB`` halts, ``FE n`` jumps to step n and ``FF`` ends.
    - ``waveform_table``: the waveform program, up to 128 bytes run one step
      every ``waveform_speed`` ticks: 0-63 select a waveform (of ``waveforms``;
      in a hybrid instrument, 0 is its sample and 1 on the waveforms);
      ``F0``-``F3``, ``FB``, ``FE`` and ``FF`` as above (``F2`` / ``F3``
      slide the pitch), ``F4 n`` / ``F5 n`` set the vibrato depth / speed,
      ``F6`` resets the pitch, ``F7 w`` sets the vibrato waveform, ``FA n``
      makes the volume program jump to step n, and ``FC`` ... ``FD``
      list an arpeggio's notes.
    - ``volume_speed``, ``waveform_speed``: ticks per program step (0-255).
    - ``waveforms``: the synthetic waveforms, signed 8-bit (``array('b')``),
      each of an even length of up to 131070 bytes; at most 64 (63 in a
      hybrid instrument, whose sample is the first one the file stores).
    - ``sample``: a hybrid instrument's sample, signed 8-bit (``array('b')``),
      or ``None`` (a synthetic instrument). Its loop is the
      :class:`MEDSample`'s (``repeat_point``, ``repeat_len``).

    The tables are lists of ints (their length is the program's length). The
    bytes players do not read (the reserved ones, the default decay, the
    tables' bytes past their lengths) are kept as stored.
    """

    MAX_TABLE = _TABLE
    MAX_WAVEFORMS = _MAX_WAVEFORMS
    MAX_WAVEFORM_BYTES = _MAX_WAVEFORM_BYTES

    def __init__(self, *, volume_table=(), waveform_table=(), volume_speed: int = 0, waveform_speed: int = 0,
                 waveforms=(), sample=None) -> None:
        """Create a synthetic sound (a hybrid one with a ``sample``); all fields as in the class docstring.

        The other fields are checked when the sound is set on a :class:`MEDSample` and when it is saved.

        :raises ValueError: A waveform or the sample holds a value that is not a signed 8-bit integer (a bool is
            not one).
        """
        self.volume_table: list[int] = list(volume_table)
        self.waveform_table: list[int] = list(waveform_table)
        self.volume_speed = volume_speed
        self.waveform_speed = waveform_speed
        self.waveforms: list[array.array] = [_signed_array(w, f"synth waveform {k}") for k, w in enumerate(waveforms)]
        self.sample: array.array | None = None if sample is None else _signed_array(sample, "hybrid sample")
        # As stored: the header's length field, default decay, reserved bytes, the hybrid loop in words, and the
        # tables' 128 bytes (what lies past their lengths stays).
        self._kept: tuple = (272, 0, bytes(3), (0, 0), bytes(_TABLE), bytes(_TABLE))

    @property
    def is_hybrid(self) -> bool:
        """Whether the sound is a hybrid instrument's (it has a ``sample``)."""
        return self.sample is not None

    # Song.diff walks the fields; these hold sample data, compared only with ``waveforms=True``.
    _DIFF_DATA = frozenset({'waveforms', 'sample'})

    def _fields(self) -> tuple:
        """What ``==`` compares: the fields as ``Song.diff`` sees them (see :meth:`_diff_view`), so that data
        given as bytes compares by the signed values the file stores."""
        view = self._diff_view()
        return (view.volume_table, view.waveform_table, view.volume_speed, view.waveform_speed, view.waveforms,
                view.sample)

    def _diff_view(self) -> MEDSynth:
        """The sound as ``Song.diff`` compares it: its data as stored (``array('b')``; tables as lists), so that
        values set as other sequences compare by their values. Itself when they are so already."""
        data = (self.volume_table, self.waveform_table, self.sample, *(self.waveforms if isinstance(
            self.waveforms, list) else ()))
        if all(type(value) is list for value in data[:2]) and all(
                value is None or isinstance(value, array.array) and value.typecode == 'b' for value in data[2:]):
            return self
        view = object.__new__(MEDSynth)
        view.__dict__.update(self.__dict__)
        view.volume_table, view.waveform_table = _values(self.volume_table), _values(self.waveform_table)
        view.sample = _diff_array(self.sample)
        if isinstance(self.waveforms, list):
            view.waveforms = [_diff_array(w) for w in self.waveforms]
        return view

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MEDSynth):
            return NotImplemented
        return self._fields() == other._fields()

    __hash__ = None      # type: ignore[assignment]  # (mutable)

    def __repr__(self) -> str:
        sample: Any = self.sample
        size = len(sample) if hasattr(sample, '__len__') else '?'
        kind = f"hybrid, a {size}-byte sample and" if sample is not None else "synthetic,"
        return (f"MEDSynth({kind} {len(self.waveforms)} waveforms, tables of {len(self.volume_table)} and "
                f"{len(self.waveform_table)} steps)")

    def _check(self, where: str = '') -> None:
        """Raise TypeError / ValueError for a field the file cannot store."""
        for name in ('volume_table', 'waveform_table'):
            table = getattr(self, name)
            if not isinstance(table, list):
                raise TypeError(f"{where}synth {name} is a list of ints, not {type(table).__name__}.")
            if len(table) > _TABLE:
                raise ValueError(f"{where}synth {name} holds at most {_TABLE} steps ({len(table)}).")
            for value in table:
                _check_byte(value, f"{where}synth {name} value")
        for name in ('volume_speed', 'waveform_speed'):
            _check_byte(getattr(self, name), f"{where}synth {name}")
        waveforms = self.waveforms
        if not isinstance(waveforms, list):
            raise TypeError(f"{where}synth waveforms is a list of array('b'), not {type(waveforms).__name__}.")
        most = _MAX_WAVEFORMS - (self.sample is not None)
        if len(waveforms) > most:
            raise ValueError(f"{where}a {'hybrid' if self.sample is not None else 'synthetic'} instrument holds at "
                             f"most {most} synth waveforms ({len(waveforms)}).")
        for k, wave in enumerate(waveforms):
            size = len(_signed_bytes(wave, f"{where}synth waveform {k}"))
            if size % 2 or size > _MAX_WAVEFORM_BYTES:
                raise ValueError(f"{where}synth waveform {k} has {size} values: an even number, at most "
                                 f"{_MAX_WAVEFORM_BYTES} (the file stores lengths in words).")
        if self.sample is not None:
            size = len(_signed_bytes(self.sample, f"{where}hybrid sample"))
            if size > _MAX_SAMPLE_BYTES:
                raise ValueError(f"{where}hybrid sample of {size} bytes (at most {_MAX_SAMPLE_BYTES}).")


def _values(data: Any) -> Any:
    """A sequence as a list (to compare by value); anything else (None, an iterator) as it is, not consumed."""
    return list(data) if hasattr(data, '__len__') and hasattr(data, '__iter__') else data


def _diff_array(data: Any) -> Any:
    """Data as ``array('b')`` when it is a sequence of 8-bit values; else as it is."""
    if data is None or isinstance(data, array.array) and data.typecode == 'b' or not hasattr(data, '__len__'):
        return data
    try:
        return _signed_array(data, '', held=True)
    except (TypeError, ValueError):
        return data


def _check_byte(value: Any, what: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, numbers.Integral)):
        raise TypeError(f"{what} is an int (0-255), not {type(value).__name__}.")
    if not 0 <= int(value) <= 255:
        raise ValueError(f"{what} {value} out of range (0-255).")


def _signed_array(data: Any, what: str, *, held: bool = False) -> array.array:
    """``data`` as signed 8-bit values (``array('b')``; ``held``: a field's value, read without consuming it).

    :raises TypeError: ``held`` and ``data`` is not a sequence (an iterator, a number).
    :raises ValueError: A value is not an integer from -128 to 127 (a bool is not one).
    """
    if held:
        check_sequence(data, what)
    try:
        if not isinstance(data, (array.array, bytes, bytearray, memoryview)):
            data = data if isinstance(data, (list, tuple)) else list(data)
            if bool in set(map(type, data)):
                raise TypeError("True and False are not 8-bit values")
        return array.array('b', data)
    except (OverflowError, TypeError) as exc:
        raise ValueError(f"{what}: 8-bit values are integers from -128 to 127 ({exc}).") from None


def check_sequence(data: Any, what: str) -> None:
    """Raise TypeError unless ``data`` (a field's value) is a sequence, read without consuming it."""
    if not (hasattr(data, '__len__') and hasattr(data, '__iter__')):
        raise TypeError(f"{what} is an array('b') or a sequence of ints, not {type(data).__name__}.")


def _signed_bytes(data: Any, what: str) -> bytes:
    """A field's data as stored: signed 8-bit values."""
    if isinstance(data, array.array):
        if data.typecode != 'b':
            raise ValueError(f"{what} is 8-bit: array('b'), not array({data.typecode!r}).")
        return data.tobytes()
    return _signed_array(data, what, held=True).tobytes()


# Reading and writing ---------------------------------------------------------------------------

def _layout(raw: bytes) -> tuple | None:
    """The fields and waveform places of a stored synthetic or hybrid instrument, or None when it cannot be
    read as one (then it is kept as stored): ``(fields, [(offset, data start, data length)])``."""
    if len(raw) < HEADER_SIZE:
        return None
    fields = struct.unpack_from(_FIELDS, raw)
    kind, count = fields[1], fields[10]
    if kind not in (_SYNTH, _HYBRID) or fields[6] > _TABLE or fields[7] > _TABLE or count > _MAX_WAVEFORMS \
            or (kind == _HYBRID and not count) or HEADER_SIZE + 4 * count > len(raw):
        return None
    places = []
    for k, offset in enumerate(struct.unpack_from(f'>{count}I', raw, HEADER_SIZE)):
        if kind == _HYBRID and k == 0:
            if offset < HEADER_SIZE or offset + 6 > len(raw):
                return None
            length, sample_kind = struct.unpack_from('>Ih', raw, offset)
            start = offset + 6
            if sample_kind != 0:           # (OctaMED stores hybrids' samples as 8-bit mono ones)
                return None
        else:
            if offset < HEADER_SIZE or offset + 2 > len(raw):
                return None
            length, start = 2 * struct.unpack_from('>H', raw, offset)[0], offset + 2
        if start + length > len(raw):
            return None
        places.append((offset, start, length))
    if sum(length for _, _, length in places) > len(raw):
        return None        # waveforms that repeat (or overlap) claim more than the instrument stores: kept as stored
    return fields, places


def _parse(raw: bytes) -> MEDSynth | None:
    layout = _layout(raw)
    if layout is None:
        return None
    fields, places = layout
    synth = MEDSynth()
    tables = raw[22:22 + _TABLE], raw[22 + _TABLE:HEADER_SIZE]
    synth.volume_table = list(tables[0][:fields[6]])
    synth.waveform_table = list(tables[1][:fields[7]])
    synth.volume_speed, synth.waveform_speed = fields[8], fields[9]
    waves = [array.array('b', raw[start:start + length]) for _, start, length in places]
    if fields[1] == _HYBRID:
        synth.sample = waves.pop(0)
    synth.waveforms = waves
    synth._kept = (fields[0], fields[2], fields[3], (fields[4], fields[5]), tables[0], tables[1])
    return synth


def _build(synth: MEDSynth, loop: tuple[int, int]) -> bytes:
    """A synthetic or hybrid instrument as stored (laid out in order), its sample's loop ``loop`` (in words)."""
    length, decay, reserved, _, volume_kept, wave_kept = synth._kept
    waves = [_signed_bytes(w, 'synth waveform') for w in synth.waveforms]
    hybrid = synth.sample is not None
    if hybrid:
        waves.insert(0, _signed_bytes(synth.sample, 'hybrid sample'))
    count = len(waves)
    volume, wave = bytes(synth.volume_table), bytes(synth.waveform_table)
    out = bytearray(struct.pack(_FIELDS, length, _HYBRID if hybrid else _SYNTH, decay, reserved, loop[0], loop[1],
                                len(volume), len(wave), synth.volume_speed, synth.waveform_speed, count))
    out += volume + volume_kept[len(volume):] + wave + wave_kept[len(wave):]
    offsets = bytearray()
    body = bytearray()
    at = HEADER_SIZE + 4 * count
    for k, data in enumerate(waves):
        if (at + len(body)) & 1:
            body.append(0)                    # waveforms start at even offsets
        offsets += struct.pack('>I', at + len(body))
        if hybrid and k == 0:
            body += struct.pack('>Ih', len(data), 0) + data
        else:
            body += struct.pack('>H', len(data) // 2) + data
    return bytes(out + offsets + body)


# MEDSample's hooks --------------------------------------------------------------------------------

def _loaded_bytes(smp: Any) -> bytes | None:
    """A loaded instrument's stored bytes (the part the end of the file cuts off as zeros), or None for one
    not kept as stored, or kept only in part (a damaged length claimed more than the file holds)."""
    raw = smp.__dict__.get('_med_opaque')
    if raw is None or getattr(smp, '_med_capped', False):
        return None
    return raw.ljust(getattr(smp, '_med_extent', len(raw)), b'\x00')


def readable(smp: Any) -> bool:
    """Whether a loaded instrument kept as stored reads as a synthetic or hybrid one."""
    raw = _loaded_bytes(smp)
    return raw is not None and _layout(raw) is not None


def loaded_synth(smp: Any) -> MEDSynth | None:
    """A loaded synthetic or hybrid instrument's sound, read from its stored bytes (None when it cannot be)."""
    raw = _loaded_bytes(smp)
    return None if raw is None else _parse(raw)


def hybrid_frames(smp: Any) -> int:
    """The length of a hybrid instrument's sample (0 for any other instrument), read without decoding it."""
    if smp.instrument_type != _HYBRID:
        return 0
    synth = smp.__dict__.get('_synth', _UNSET)
    if synth is _UNSET:
        raw = _loaded_bytes(smp)
        layout = _layout(raw) if raw is not None else None
        return layout[1][0][2] if layout is not None else 0
    return len(synth.sample) if synth is not None and synth.sample is not None else 0


def _loop_words(smp: Any, frames: int) -> tuple[int, int]:
    """A sample's loop in words, as the song's sample entry stores it (a loop ending at the sample's end ends
    on the word holding its last byte)."""
    start, length = smp.repeat_point, smp.repeat_len
    if not frames or length <= 1:
        return 0, 0
    end = (start + length + 1) // 2 * 2 if start + length == frames else start + length
    return min(start // 2, 0xFFFF), min((end - start) // 2, 0xFFFF)


def stored_bytes(smp: Any, where: str) -> bytes | None:
    """The bytes to store for a synthetic or hybrid instrument whose sound changed (or that is new); None to
    keep what the file stores (or for any other instrument).

    :raises TypeError, ValueError: The sound or the instrument's type cannot be stored.
    """
    if smp._frame_count():
        return None
    synth = smp.__dict__.get('_synth', _UNSET)
    loop_changed = (smp.repeat_point, smp.repeat_len) != getattr(smp, '_med_loop', None)
    if synth is _UNSET:
        if not (loop_changed and smp.instrument_type == _HYBRID):
            return None                  # never read: as stored
        synth = loaded_synth(smp)
    if synth is None:
        return None
    if not isinstance(synth, MEDSynth):
        raise TypeError(f"{where}synth is a MEDSynth or None, not {type(synth).__name__}.")
    synth._check(where)
    kind = _HYBRID if synth.sample is not None else _SYNTH
    if smp.instrument_type != kind:
        raise ValueError(f"{where}instrument_type {smp.instrument_type} does not match its synth: -1 for a "
                         "synthetic instrument, -2 for a hybrid one (with a sample); set synth again to set it.")
    stored_loop = synth._kept[3]
    loop = _loop_words(smp, len(synth.sample)) if synth.sample is not None and loop_changed else stored_loop
    blob = _build(synth, loop)
    raw = _loaded_bytes(smp)
    if raw is not None:
        if blob == raw:
            return None
        loaded = _parse(raw)
        if loaded is not None and blob == _build(loaded, loaded._kept[3]):
            return None                  # as loaded (stored in another layout): kept as stored
    return blob
