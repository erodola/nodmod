"""Additional pattern and sample extent checks for MOD, STM, STX, S3M and PTM."""

from __future__ import annotations

import struct

from . import _module_io
from . import soundtracker as _stk


def _stk_pattern_problem(src: _module_io.Peek) -> str | None:
    """The error ``MODSong``'s load raises for a 15-sample Soundtracker module too short for the patterns and
    samples its header describes (see ``soundtracker.pattern_count``); None if it does not."""
    from .probe import mod_tag_channels
    data = src.head
    if len(data) >= 1084 and mod_tag_channels(data[1080:1084].decode('latin-1')) is not None:
        return None                                          # (a tagged MOD)
    total = sum(2 * _stk.sample_header(data, i)[1] for i in range(15))
    start = src.at(0, min(src.size, _stk.HEADER_SIZE + 129 * _stk.PATTERN_SIZE))   # (a hidden pattern included)
    if _stk.pattern_count(start, total, size=src.size) is None:
        return "Not a supported MOD file: too short for the Soundtracker module its header describes."
    return None


def _s3m_sample_repeats(src: _module_io.Peek, offsets: list[int], stereo: bool = True) -> str | None:
    """The error S3M and STX loads raise for the instrument headers at ``offsets``: a header past the end of
    the file, a type or packing they do not take, a stereo sample in STX (``stereo=False``), or samples reading
    stored data again past the load's budget (see ``song._Padding``); None if they raise none. Sample data the
    end of the file cuts short loads (#305), its frames counted as the load counts them."""
    from .song import _Padding, _planar_frames_to_load
    padding = _Padding(src.size)
    for idx, offset in enumerate(offsets, start=1):
        if offset + 80 > src.size:
            return f"Invalid S3M instrument pointer at slot {idx}."
        header = src.at(offset, 32)
        if header[0] != 1:
            if header[0] > 7:
                return f"Unsupported S3M instrument type {header[0]} at instrument {idx}."
            continue    # an empty slot, or an Adlib instrument (loaded and saved as stored)
        if header[30] != 0:
            return f"Packed S3M samples are unsupported (instrument {idx})."
        if header[31] & 0x02 and not stereo:     # (#304)
            from .stxsong import STXSong
            return (f"Stereo samples are not part of the STX format (instrument {idx}): "
                    f"{STXSong._MONO_SAMPLES_REASON}")
        start = (header[13] << 16 | struct.unpack_from('<H', header, 14)[0]) << 4
        # (16-bit: 2 bytes a frame; stereo: the left channel, then the right one)
        width, channels = (2 if header[31] & 0x04 else 1), (2 if header[31] & 0x02 else 1)
        frames = struct.unpack_from('<I', header, 16)[0] if start else 0
        kept = _planar_frames_to_load(frames, src.size - start, width, channels, padding) if frames else 0
        if kept:
            try:
                padding.claim(start, start + frames * width * channels, kept * width * channels)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _stx_word(src: _module_io.Peek, offset: int) -> int:
    """The little-endian word at ``offset``, or 0 past the end of the module (as STXSong.load reads it)."""
    word = src.at(offset, 2)
    return struct.unpack('<H', word)[0] if len(word) == 2 else 0


def _stx_sample_repeats(src: _module_io.Peek) -> str | None:
    """:func:`_s3m_sample_repeats` for an STX module (its sample table, as STXSong.load reads it), and the
    order list and patterns the load refuses (#318)."""
    from .stmsong import _ORDER_END
    from .stxsong import _MAX_PATTERN_BYTES, _NEW_PATTERN_SIZE
    orders_at, n_orders = (struct.unpack_from('<H', src.head, 36)[0] << 4) + 32, struct.unpack_from('<H', src.head, 52)[0]
    entries = src.at(orders_at, 5 * n_orders)
    if any(order > 63 and order not in (_ORDER_END, 255) for order in entries[::5]):
        return "Not an STX module: the order list names patterns past 63."
    patterns, n_patterns = struct.unpack_from('<H', src.head, 32)[0] << 4, struct.unpack_from('<H', src.head, 48)[0]
    pointers = src.at(patterns, 2 * n_patterns)
    pattern_ptrs = struct.unpack(f'<{len(pointers) // 2}H', pointers)
    for p_idx, ptr in enumerate(pattern_ptrs):
        if ptr << 4 > src.size:     # (as the load refuses it)
            return f"Not an STX module: pattern {p_idx} starts past the end of the file."
    pattern_size = struct.unpack_from('<H', src.head, 28)[0]
    if pattern_ptrs and pattern_size != _NEW_PATTERN_SIZE and _stx_word(src, pattern_ptrs[0] << 4) == pattern_size:
        for p_idx, ptr in enumerate(pattern_ptrs):     # the old format: each pattern starts with its size
            if _stx_word(src, ptr << 4) > _MAX_PATTERN_BYTES:
                return f"Not an STX module: pattern {p_idx} is too large."
    table, n_samples = struct.unpack_from('<H', src.head, 34)[0] << 4, struct.unpack_from('<H', src.head, 50)[0]
    pointers = src.at(table, 2 * n_samples)
    return _s3m_sample_repeats(src, [para << 4 for para in struct.unpack(f'<{len(pointers) // 2}H', pointers)],
                               stereo=False)


def _stm_sample_repeats(src: _module_io.Peek) -> str | None:
    """The error a Scream Tracker 2 load raises for samples reading stored data again past the load's budget
    (see ``song._Padding``); None if they do not."""
    from .stmsong import _HEADER_SIZE, _SAMPLE_HEADER_SIZE, _sample_span
    from .song import _Padding
    padding = _Padding(src.size)
    for idx in range(31):
        header = src.at(_HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE, _SAMPLE_HEADER_SIZE)
        if len(header) < _SAMPLE_HEADER_SIZE:
            break
        offset, length, kept, _ = _sample_span(header, src.size, padding)
        if length and _HEADER_SIZE < offset < src.size:
            try:
                padding.claim(offset, offset + kept, kept)
            except NotImplementedError as exc:
                return str(exc)
    return None


def _ptm_sample_repeats(src: _module_io.Peek) -> str | None:
    """The error a PTM load raises for samples reading stored data again past the load's budget (see
    ``song._Padding``); None if they do not."""
    from .ptmsong import _HEADER_SIZE, _SAMPLE_HEADER_SIZE, _loaded_length
    from .song import _Padding
    padding = _Padding(src.size)
    for idx in range(struct.unpack_from('<H', src.head, 34)[0]):
        header = src.at(_HEADER_SIZE + idx * _SAMPLE_HEADER_SIZE, _SAMPLE_HEADER_SIZE).ljust(_SAMPLE_HEADER_SIZE,
                                                                                             b'\x00')
        offset, length = struct.unpack_from('<2I', header, 18)
        if header[0] & 0x03 == 1 and length:
            length = _loaded_length(offset, length, 2 if header[0] & 0x10 else 1, src.size, padding)[0]
            try:
                padding.claim(offset, offset + length, length)
            except NotImplementedError as exc:
                return str(exc)
    return None
