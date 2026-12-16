"""OctaMED modules packed with MMDC: the blocks' packing.

An ``MMDC`` file is an ``MMD0`` module whose blocks are packed; everything
else (the header and its pointers, the song structure, the instruments and the
expansion data) is stored as in an ``MMD0`` file. A packed block keeps its
2-byte header (track count, row count minus one) and packs its cells (3 bytes
each, row after row) as runs, each starting with a byte ``n``:

- ``n`` of 0-127: the next ``n + 1`` bytes are the cells' bytes as they are;
- ``n`` of 128-255: ``256 - n`` zero bytes (1 to 128).

A run that reaches past the block's end ends with it, so a block packs into at
most twice its bytes (runs of one byte as it is). The packing has no
references back into what was unpacked, so a block unpacks to at most 128
bytes per packed byte; as a guard against files that claim more (many block
pointers to one small packed block), a module's blocks unpack to at most
``MAX_RATIO`` times the file's size in all.
"""

from __future__ import annotations

from typing import Iterable

__all__: list[str] = []

MAX_RATIO = 128     # bytes a packed byte gives at most (a run of 128 zeros)


def check_size(data: bytes, pointers: Iterable[int]) -> None:
    """Refuse a file whose blocks (``pointers``, each block loaded once per pointer) would unpack to more than
    ``MAX_RATIO`` times its size, before any is unpacked.

    :raises NotImplementedError: They would.
    """
    total = sum(data[at] * (data[at + 1] + 1) * 3 for at in pointers if 0 < at and at + 2 <= len(data))
    if total > MAX_RATIO * len(data):
        raise NotImplementedError(f"Damaged MMDC module: its blocks unpack to {total} bytes, more than {MAX_RATIO} "
                                  "times the file's size.")


def packed_size(packed: bytes, size: int) -> int | None:
    """How many bytes from the start of ``packed`` pack ``size`` bytes of a block's cells (as
    :func:`unpack_block` reads them), or None when ``packed`` ends first. At most ``2 * size``: runs of one
    byte as it is, each taking two."""
    counts = packed_counts(packed, size)
    return None if counts is None else counts[0]


def packed_counts(packed: bytes, size: int) -> tuple[int, int] | None:
    """``(packed_size(packed, size), how many of the cells' bytes are stored as they are)``: only those can
    hold anything but zero, so a block holds at most that many cells that are not empty."""
    at, filled, end, literal = 0, 0, len(packed), 0
    while filled < size:
        if at >= end:
            return None
        run = packed[at]
        at += 1
        if run & 0x80:
            filled += 256 - run
            continue
        count = min(run + 1, size - filled)
        if at + count > end:
            return None
        at += count
        filled += count
        literal += count
    return at, literal


def unpack_block(data: bytes, at: int, size: int, idx: int) -> tuple[bytes, int]:
    """Unpack ``size`` bytes of block ``idx``'s cells, packed from ``data[at]`` on.

    :return: ``(the cells' bytes, where the packed data ends)``.
    :raises NotImplementedError: The packed data is cut short by the end of the file.
    """
    out = bytearray(size)
    end, filled = len(data), 0
    while filled < size:
        if at >= end:
            raise NotImplementedError(f"Damaged MMDC module: block {idx}'s packed data is cut short by the end of "
                                      "the file.")
        run = data[at]
        at += 1
        if run & 0x80:
            filled += 256 - run              # zeros (out starts zeroed)
            continue
        count = min(run + 1, size - filled)
        if at + count > end:
            raise NotImplementedError(f"Damaged MMDC module: block {idx}'s packed data is cut short by the end of "
                                      "the file.")
        out[filled:filled + count] = data[at:at + count]
        at += count
        filled += count
    return bytes(out), at
