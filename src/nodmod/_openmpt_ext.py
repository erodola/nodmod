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

The ``XTPM`` entries hold one value per instrument, so they only stay valid while
the song keeps its instrument count. The ``STPM`` entry ``C...`` is OpenMPT's
channel count, which can exceed nodmod's (OpenMPT keeps empty channels at the
end): when the song gains or loses channels, it changes by as many.
"""
from __future__ import annotations

import struct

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

    def for_save(self, n_instruments: int, n_channels: int,
                 channel_settings: bytes | None = None) -> tuple[bytes, str | None]:
        """The bytes to write after the saved file's data, and a warning if part of them had to be dropped."""
        tail = self.tail
        warning = None
        stpm = self.stpm
        if self.xtpm is not None and n_instruments != self.n_instruments:
            start, end = self.xtpm
            tail = tail[:start] + tail[end:]
            if stpm is not None:
                stpm -= end - start
            warning = (f"OpenMPT's instrument properties (the XTPM block) were stored for {self.n_instruments} "
                       f"instruments and the song now has {n_instruments}: they are not saved.")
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
