"""OpenMPT's extension data at the end of IT and XM files (#112).

OpenMPT writes extra song data after the last sample (and, in IT files, pattern)
data: an ``XTPM`` block of instrument properties, then an ``STPM`` block of song
properties (playback-compatibility flags, mix levels, tempo mode, channel count,
author, ...). OpenMPT reads them from the end of that data, so a file saved
without them can play differently. nodmod does not model these properties: it
keeps the bytes as stored and writes them back after the saved file's data.

Layouts (all little-endian), as OpenMPT writes them:

- ``XTPM``, then entries ``code (4 bytes), size (uint16), size bytes per instrument``;
- ``STPM``, then entries ``code (4 bytes), size (uint16), size bytes``.

The ``XTPM`` entries hold one value per instrument. Each loaded instrument keeps a
reference to its values (:class:`InstrumentProperties`), which go where it goes: a saved
song's entries follow its instrument list, whatever was removed, added, copied or
reordered. An instrument the file did not have gets the values its own settings
give, or the property's default.

Many properties hold what the instrument's own fields hold too (its fadeout, panning,
envelopes, ...), and players take the property's value. Each instrument also keeps
what its own fields gave each property at the load: a field edited since then is
stored again from the instrument (a property that cannot hold the new value is
dropped, and players read the instrument's field). The others keep their stored
values, even where these are finer than the instrument's fields (a fadeout in
1/32 steps of IT's, a panning in 1/4 steps). The ``STPM`` entry ``C...`` is OpenMPT's
channel count, which can exceed nodmod's (OpenMPT keeps empty channels at the
end): when the song gains or loses channels, it changes by as many.
"""
from __future__ import annotations

import struct
from typing import Any, Callable, Iterable

_CHANNELS_CODE = b'...C'      # "C..." as OpenMPT writes the 32-bit code, little-endian
_CHANNEL_SETTINGS_CODE = b'SnhC'   # "ChnS": the panning and volume of channels 65 and up


def _xtpm_end(tail: bytes, start: int, n_instruments: int) -> int | None:
    """Where the ``XTPM`` block at ``start`` ends (an ``STPM`` block or the end of the data), or None."""
    if tail[start:start + 4] != b'XTPM' or n_instruments <= 0:
        return None
    pos = start + 4
    while pos < len(tail):
        if tail[pos:pos + 4] == b'STPM':
            return pos
        if pos + 6 > len(tail):
            return None
        size = struct.unpack_from('<H', tail, pos + 4)[0]
        pos += 6 + size * n_instruments
    return pos if pos == len(tail) else None


def _stpm_entries(tail: bytes, start: int) -> list[tuple[int, bytes, int]] | None:
    """``(offset, code, size)`` of each entry of the ``STPM`` block at ``start``, which must reach the end."""
    if tail[start:start + 4] != b'STPM':
        return None
    entries = []
    pos = start + 4
    while pos < len(tail):
        if pos + 6 > len(tail):
            return None
        code = tail[pos:pos + 4]
        size = struct.unpack_from('<H', tail, pos + 4)[0]
        entries.append((pos, code, size))
        pos += 6 + size
    return entries if pos == len(tail) else None


# The value of an instrument without the property, by code as stored (a little-endian integer of the entry's size).
_DEFAULTS = {
    b'...P': 128, b'...R': 5, b'..BM': 0, b'..CM': 0, b'..MF': 0xFF, b'..OF': 256, b'..PM': 0, b'..RV': 0,
    b'..SC': 0, b'..SR': 0, b'..VG': 64, b'.PiM': 0, b'DWPM': 2, b'HEVP': 0, b'HOVP': 2, b'LTTP': 0, b'PTTF': 0,
    b'NREA': 0xFF, b'NREP': 0xFF, b'NREV': 0xFF,
}
_MIX_PLUGIN = b'.PiM'      # the instrument's plugin: a slot number of its own song
_DEFAULT_TUNING = b'->MPT_ORIGINAL_IT<-'


class Field:
    """What an instrument's own fields give for an OpenMPT property: ``key``, compared with the one at the load to
    tell an edit, and ``encode(size)``, the value to store (None: it cannot be stored in ``size`` bytes)."""

    __slots__ = ('key', 'encode')

    def __init__(self, key: Any, encode: Callable[[int], bytes | None]) -> None:
        self.key = key
        self.encode = encode


def code(name: str) -> bytes:
    """A property's code as files store it (OpenMPT's ``FO..`` is stored ``..OF``)."""
    return name.encode('latin-1')[::-1]


def number(value: int, key: Any = None) -> Field:
    """An integer property, ``key`` (default: ``value``) the fields it comes from."""
    def encode(size: int) -> bytes | None:
        try:
            return value.to_bytes(size, 'little', signed=value < 0)
        except OverflowError:
            return None
    return Field(value if key is None else key, encode)


def opaque(key: Any) -> Field:
    """A property that follows fields nodmod reads but cannot store again (flags of other bits)."""
    return Field(key, lambda size: None)


def text(value: str) -> Field:
    def encode(size: int) -> bytes | None:
        try:
            raw = value.encode('latin-1')
        except UnicodeEncodeError:
            return None
        return raw.ljust(size, b'\x00') if len(raw) <= size else None
    return Field(value, encode)


def envelope_fields(kind: str, nodes: list[tuple[int, int]], offset: int, loop: tuple[int, int],
                    sustain: tuple[int, int], key: Any) -> dict[bytes, Field]:
    """The properties of an envelope (``kind``: ``'V'`` volume, ``'P'`` panning, ``'Pi'`` pitch), whose values
    are stored ``value + offset``; ``key`` tells an edit of any of them."""
    names = {'V': ('VE..', 'VP[.', 'VE[.', 'VLS.', 'VLE.', 'VSB.', 'VSE.', 'VFLG'),
             'P': ('PE..', 'PP[.', 'PE[.', 'PLS.', 'PLE.', 'PSB.', 'PSE.', 'AFLG'),
             'Pi': ('PiE.', 'PiP[', 'PiE[', 'PiLS', 'PiLE', 'PiSB', 'PiSE', 'PFLG')}[kind]

    def ticks(size: int) -> bytes | None:
        if len(nodes) > size // 2 or any(not 0 <= tick <= 0xFFFF for tick, _ in nodes):
            return None
        return b''.join(struct.pack('<H', tick) for tick, _ in nodes).ljust(size, b'\x00')

    def values(size: int) -> bytes | None:
        stored = [value + offset for _, value in nodes]
        return bytes(stored).ljust(size, b'\x00') if len(stored) <= size and all(0 <= v <= 255 for v in stored) else None

    fields = {code(names[0]): number(len(nodes), key), code(names[1]): Field(key, ticks),
              code(names[2]): Field(key, values), code(names[7]): opaque(key)}
    for name, value in zip(names[3:7], loop + sustain):
        fields[code(name)] = number(value, key)
    return fields


class InstrumentProperties:
    """The instrument properties a file stores: its ``XTPM`` block, and its tuning map (MPTM).

    The instruments it was loaded with refer to it, ``instrument._openmpt = (properties, index)``. It never
    changes after the load, and copies of a song or an instrument share it: two instruments of
    one file are told by it.
    """

    def __init__(self, block: bytes, n_instruments: int, tuning_map: bytes | None = None) -> None:
        self.block = bytes(block)            # with its XTPM code, or b''
        self.n_instruments = n_instruments
        self.tuning_map = tuning_map
        self.fields: dict[bytes, tuple[int, int]] = {}   # code -> (size, offset of the first instrument's value)
        pos = 4
        while pos + 6 <= len(self.block):
            size = struct.unpack_from('<H', self.block, pos + 4)[0]
            self.fields.setdefault(self.block[pos:pos + 4], (size, pos + 6))
            pos += 6 + size * n_instruments
        self.tunings, self.tuning_ids = self._read_tunings(tuning_map)
        self.loaded: list[dict[bytes, Any]] = []   # per instrument: the keys of its own fields at the load (see Field)

    def __deepcopy__(self, memo: dict) -> InstrumentProperties:
        return self

    def _read_tunings(self, data: bytes | None) -> tuple[dict[bytes, int], tuple[int, ...]]:
        """The tunings' numbers by name, and each instrument's; empty if the map does not parse."""
        if data is None or len(data) < 2:
            return {}, ()
        names = {}
        pos = 2
        for _ in range(struct.unpack_from('<H', data)[0]):
            end = pos + 1 + (data[pos] if pos < len(data) else 0)
            if end + 2 > len(data):
                return {}, ()
            names[data[pos + 1:end]] = struct.unpack_from('<H', data, end)[0]
            pos = end + 2
        if len(data) - pos != 2 * self.n_instruments:
            return {}, ()
        return names, struct.unpack_from(f'<{self.n_instruments}H', data, pos)

    def attach(self, instruments: list[Any], settings: Callable[[Any], dict[bytes, Field]]) -> None:
        """Make the loaded instruments refer to their values, and keep what their own fields give them now."""
        self.loaded = []
        for index, instrument in enumerate(instruments[:self.n_instruments]):
            instrument._openmpt = (self, index)
            own = settings(instrument)
            self.loaded.append({name: own[name].key for name in self.fields if name in own})

    def edited(self, index: int, name: bytes, own: dict[bytes, Field]) -> bool:
        """Whether the field behind property ``name`` of the instrument loaded at ``index`` was edited since."""
        loaded = getattr(self, 'loaded', ())
        loaded = loaded[index] if index < len(loaded) else {}
        return name in loaded and name in own and own[name].key != loaded[name]

    def is_of(self, instruments: list[Any]) -> bool:
        """Whether ``instruments`` are the loaded ones, in their order."""
        return len(instruments) == self.n_instruments and all(
            place is not None and place[0] is self and place[1] == index
            for index, place in enumerate(instrument._openmpt for instrument in instruments))

    def value(self, index: int, code: bytes) -> bytes | None:
        if code not in self.fields:
            return None
        size, at = self.fields[code]
        return self.block[at + size * index:at + size * (index + 1)]

    def tuning(self, index: int) -> bytes:
        """The name of an instrument's tuning."""
        if not self.tuning_ids:
            return _DEFAULT_TUNING
        return next((name for name, number in self.tunings.items() if number == self.tuning_ids[index]), _DEFAULT_TUNING)


# (songs pickled before 1.3.3, whose instruments do not refer to their properties)
OTHER_LIST = ("OpenMPT's instrument properties (the XTPM block and the tunings) were stored for another instrument list: "
              "they are not saved.")


def _code_names(codes: Iterable[bytes]) -> str:
    return ', '.join(code[::-1].decode('latin-1').rstrip('.') for code in codes)


def instrument_block(instruments: list[Any], stored: InstrumentProperties | None,
                     settings: Callable[[Any], dict[bytes, Field]], *, can_add: bool) -> tuple[bytes, str | None]:
    """The ``XTPM`` block of a song's instrument list, and a warning about what it cannot hold.

    ``stored`` is the block the song was loaded with. ``settings`` gives what an instrument's own fields give the
    properties (see :class:`Field`). ``can_add``: whether a song without the block may get one, for instruments
    copied into it.
    """
    own = [settings(instrument) for instrument in instruments]

    def edited(k: int, name: bytes) -> bool:
        place = instruments[k]._openmpt
        return place is not None and place[0].edited(place[1], name, own[k])

    if (stored is not None and stored.is_of(instruments)
            and not any(edited(k, name) for k in range(len(instruments)) for name in stored.fields)):
        return stored.block, None

    def default(k: int, name: bytes, size: int) -> bytes | None:
        if name in own[k]:
            return own[k][name].encode(size)
        value = _DEFAULTS.get(name)
        return None if value is None or value >> (8 * size) else value.to_bytes(size, 'little')

    def value_of(k: int, name: bytes, size: int) -> bytes | None:
        if edited(k, name):
            return own[k][name].encode(size)
        place = instruments[k]._openmpt
        value = place[0].value(place[1], name) if place is not None else None
        if value is not None and place[0] is not stored:         # copied from another song
            if name == _MIX_PLUGIN:
                value = None
            elif len(value) != size:                             # (the size depends on the version that wrote it)
                number = int.from_bytes(value, 'little')
                value = number.to_bytes(size, 'little') if name in _DEFAULTS and not number >> (8 * size) else None
        return value if value is not None else default(k, name, size)

    sizes = {name: size for name, (size, _) in stored.fields.items()} if stored is not None else {}
    lost = []
    for k, instrument in enumerate(instruments):
        place = instrument._openmpt
        if place is None or place[0] is stored:
            continue
        for name, (size, _) in place[0].fields.items():          # properties the song does not store yet
            if name in sizes or name == _MIX_PLUGIN or name in lost:
                continue
            if value_of(k, name, size) != default(k, name, size):
                if (name in _DEFAULTS or name in own[k]) and (can_add or sizes):
                    sizes[name] = size
                else:
                    lost.append(name)
    out = bytearray()
    for name, size in sizes.items():
        values = [value_of(k, name, size) for k in range(len(instruments))]
        if None in values:
            lost.append(name)
        else:
            out += name + struct.pack('<H', size) + b''.join(value for value in values if value is not None)
    warning = None
    if lost:
        warning = (f"OpenMPT's instrument properties {_code_names(lost)} (in the XTPM block) are not saved: they cannot be "
                   "stored for the instruments as they are now (players read the instruments' own fields instead).")
    return b'XTPM' + bytes(out) if out and instruments else b'', warning


def tuning_map(instruments: list[Any], stored: InstrumentProperties | None) -> tuple[bytes | None, str | None]:
    """The tuning map of an MPTM song's instrument list (None: none), and a warning about what it cannot hold."""
    if stored is not None and stored.is_of(instruments):
        return stored.tuning_map, None
    names = dict(stored.tunings) if stored is not None else {}
    if stored is not None and stored.tuning_map is not None and not names:
        return None, "OpenMPT's instrument tunings were stored for another instrument list: they are not saved."
    tunings, lost = [], False
    for instrument in instruments:
        place = instrument._openmpt
        tuning = place[0].tuning(place[1]) if place is not None else _DEFAULT_TUNING
        if tuning != _DEFAULT_TUNING and tuning not in names:    # a tuning of another song, not in this one
            tuning, lost = _DEFAULT_TUNING, True
        tunings.append(tuning)
    warning = ("The OpenMPT tunings of instruments copied from another song are not saved: this song does not have them."
               if lost else None)
    if not names:
        return None, warning
    if _DEFAULT_TUNING in tunings and _DEFAULT_TUNING not in names:
        names[_DEFAULT_TUNING] = max(names.values()) + 1
    out = struct.pack('<H', len(names)) + b''.join(bytes([len(name)]) + name + struct.pack('<H', number)
                                                   for name, number in names.items())
    return out + struct.pack(f'<{len(tunings)}H', *(names[tuning] for tuning in tunings)), warning


class OpenMPTExtensions:
    """The extension data of a loaded file, and what it depends on."""

    def __init__(self, tail: bytes, n_instruments: int, n_channels: int):
        self.tail = bytes(tail)
        self.n_instruments = n_instruments
        self.n_channels = n_channels
        # Where the blocks are: XTPM is found by its layout (it has to end at STPM or at the end).
        self.xtpm = None
        search = 0
        while True:
            at = self.tail.find(b'XTPM', search)
            if at < 0:
                break
            end = _xtpm_end(self.tail, at, n_instruments)
            if end is not None:
                self.xtpm = (at, end)
                break
            search = at + 1
        self.properties = InstrumentProperties(self.tail[slice(*self.xtpm)], n_instruments) if self.xtpm else None
        stpm_from = self.xtpm[1] if self.xtpm else 0
        self.stpm = None
        search = stpm_from
        while True:
            at = self.tail.find(b'STPM', search)
            if at < 0:
                break
            if _stpm_entries(self.tail, at) is not None:
                self.stpm = at
                break
            search = at + 1

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if 'properties' not in state:        # pickled before 1.3.3: the instruments do not refer to it (see for_save)
            self.properties = (InstrumentProperties(self.tail[slice(*self.xtpm)], self.n_instruments)
                               if self.xtpm else None)
            self.unattached = True

    unattached = False

    @property
    def found(self) -> bool:
        """True if the data holds an ``XTPM`` or ``STPM`` block that parses."""
        return self.xtpm is not None or self.stpm is not None

    def stored_channels(self) -> int | None:
        """The channel count the ``STPM`` block stores (OpenMPT's ``C...`` entry), or None."""
        if self.stpm is None:
            return None
        for pos, code, size in _stpm_entries(self.tail, self.stpm) or ():
            if code == _CHANNELS_CODE and size in (2, 4):     # written in 2 or 4 bytes
                return int.from_bytes(self.tail[pos + 6:pos + 6 + size], 'little')
        return None

    def channel_settings(self) -> bytes:
        """The (panning, volume) byte pairs of channels 65 and up the ``STPM`` block stores (``ChnS``), or b''."""
        if self.stpm is None:
            return b''
        for pos, code, size in _stpm_entries(self.tail, self.stpm) or ():
            if code == _CHANNEL_SETTINGS_CODE and size % 2 == 0 and size <= 2 * (127 - 64):
                return self.tail[pos + 6:pos + 6 + size]
        return b''

    def for_save(self, instruments: list[Any], n_channels: int, settings: Callable[[Any], dict[bytes, Field]],
                 channel_settings: bytes | None = None) -> tuple[bytes, str | None]:
        """The bytes to write after the saved file's data, and a warning if part of them had to be dropped
        (``settings``: see :func:`instrument_block`)."""
        tail = self.tail
        stpm = self.stpm
        old = None
        if self.unattached and self.properties is not None:
            if len(instruments) == self.n_instruments:
                self.properties.attach(instruments, settings)
            else:
                self.properties, old = None, OTHER_LIST
        self.unattached = False
        block, warning = instrument_block(instruments, self.properties, settings, can_add=stpm is not None)
        warning = warning or old
        start, end = self.xtpm or (stpm, stpm)
        if start is not None and end is not None:
            tail = tail[:start] + block + tail[end:]
            if stpm is not None:
                stpm += len(block) - (end - start)
        if stpm is not None and n_channels != self.n_channels:
            entries = _stpm_entries(tail, stpm)
            out = bytearray(tail)
            for pos, code, size in entries or ():
                if code == _CHANNELS_CODE and size in (2, 4):
                    stored = int.from_bytes(out[pos + 6:pos + 6 + size], 'little')
                    value = max(n_channels, stored + n_channels - self.n_channels)
                    out[pos + 6:pos + 6 + size] = value.to_bytes(size, 'little')
            tail = bytes(out)
        if stpm is not None and channel_settings is not None:
            # New channel settings replace the stored ones (or follow the block's entries).
            entry = _CHANNEL_SETTINGS_CODE + struct.pack('<H', len(channel_settings)) + channel_settings
            for pos, code, size in _stpm_entries(tail, stpm) or ():
                if code == _CHANNEL_SETTINGS_CODE:
                    tail = tail[:pos] + (entry if channel_settings else b'') + tail[pos + 6 + size:]
                    break
            else:
                if channel_settings:
                    tail = tail + entry
        return tail, warning
