"""Sample data (PCM) without NumPy: the conversions the ``get_sample_pcm`` / ``set_sample_pcm`` calls use.

Sample data is signed integers: 8-bit (``array('b')``, -128..127) or 16-bit
(``array('h')``, -32768..32767). As floats it is "normalized" to ``[-1.0, 1.0]``:

- integers to floats: divide by 128 (8-bit) or 32768 (16-bit), so -128 is
  -1.0 and 127 is 0.9921875;
- floats to integers: multiply by 128 or 32768, round to the nearest integer
  (halves round up), and limit to the integer range, so 1.0 becomes 127 or
  32767. Values outside ``[-1.0, 1.0]`` are clipped the same way.

These two are exact inverses on integers: converting a sample to floats and
back gives the same integers. Raw bytes are signed and little-endian, as
module files store them.
"""

from __future__ import annotations

import array
import math
import numbers
import sys
from collections.abc import Iterable

__all__ = ['pcm_to_floats', 'floats_to_pcm', 'as_pcm']

_TYPECODES = {1: 'b', 2: 'h'}
_SCALE = {'b': 128, 'h': 32768}


def _check_width(sample_width: int) -> str:
    if sample_width not in _TYPECODES:
        raise ValueError(f"Invalid sample_width {sample_width!r} (expected 1 for 8-bit or 2 for 16-bit).")
    return _TYPECODES[sample_width]


def pcm_to_floats(pcm: array.array) -> list[float]:
    """Normalize 8-bit (``'b'``) or 16-bit (``'h'``) sample data to floats in ``[-1.0, 1.0)``."""
    if not isinstance(pcm, array.array) or pcm.typecode not in _SCALE:
        raise TypeError("Expected sample data as array('b') or array('h').")
    scale = 1.0 / _SCALE[pcm.typecode]
    return [value * scale for value in pcm]


def floats_to_pcm(values: Iterable[float], sample_width: int) -> array.array:
    """Quantize floats in ``[-1.0, 1.0]`` to 8-bit (``sample_width=1``) or 16-bit (``2``) sample data.

    Each value is multiplied by 128 or 32768, rounded to the nearest integer
    (halves up) and limited to -128..127 or -32768..32767.

    :raises ValueError: A value is not a finite number.
    """
    typecode = _check_width(sample_width)
    scale = _SCALE[typecode]
    lo, hi = -scale, scale - 1
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(f"Invalid sample value {value!r} (expected a finite number in [-1.0, 1.0]).")
        out.append(min(hi, max(lo, math.floor(value * scale + 0.5))))
    return array.array(typecode, out)


def as_pcm(data, sample_width: int | None = None) -> array.array:
    """Turn any accepted sample data into a new ``array('b')`` or ``array('h')``.

    Accepted:

    - ``array('b')`` / ``array('h')``: integer samples, 8- or 16-bit by type
      (``sample_width``, if given, must agree);
    - ``bytes``, ``bytearray`` or ``memoryview``: raw signed little-endian
      samples, ``sample_width`` bytes each (required);
    - a list, tuple, ``array('f')`` / ``array('d')`` or other iterable of
      numbers: normalized floats (see :func:`floats_to_pcm`), quantized to
      ``sample_width`` (required).

    :raises TypeError: Unsupported data, such as a string or an ``array('i')``.
    :raises ValueError: Missing or conflicting ``sample_width``, or a byte
        count that is not a whole number of samples.
    """
    if sample_width is not None:
        _check_width(sample_width)
    if isinstance(data, array.array) and data.typecode in _SCALE:
        width = 1 if data.typecode == 'b' else 2
        if sample_width is not None and sample_width != width:
            raise ValueError(f"array({data.typecode!r}) holds {8 * width}-bit samples, not {8 * sample_width}-bit.")
        return array.array(data.typecode, data)
    if isinstance(data, (bytes, bytearray, memoryview)):
        if sample_width is None:
            raise ValueError("Raw bytes need a sample_width (1 for 8-bit, 2 for 16-bit).")
        raw = bytes(data)
        if len(raw) % sample_width:
            raise ValueError(f"{len(raw)} bytes is not a whole number of {8 * sample_width}-bit samples.")
        pcm = array.array(_TYPECODES[sample_width])
        pcm.frombytes(raw)
        if sample_width == 2 and sys.byteorder == 'big':
            pcm.byteswap()
        return pcm
    if isinstance(data, (str, dict, set)) or (isinstance(data, array.array) and data.typecode not in 'fd'):
        raise TypeError(f"Unsupported sample data {type(data).__name__}"
                        f"{'(' + repr(data.typecode) + ')' if isinstance(data, array.array) else ''}: expected "
                        "array('b'/'h'), bytes, or a sequence of floats in [-1.0, 1.0].")
    if not isinstance(data, Iterable):
        raise TypeError(f"Unsupported sample data {type(data).__name__}: expected "
                        "array('b'/'h'), bytes, or a sequence of floats in [-1.0, 1.0].")
    if sample_width is None:
        raise ValueError("Float samples need a sample_width (1 for 8-bit, 2 for 16-bit).")
    return floats_to_pcm(data, sample_width)
