"""Shared header and pattern checks for XM probing and loading."""

from collections.abc import Callable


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


def xm_pattern_problem(read: Callable[[int, int], bytes | bytearray], start: int,
                       n_patterns: int, size: int) -> str | None:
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
