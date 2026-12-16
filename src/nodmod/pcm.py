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

NumPy is optional. When it is installed, :func:`pcm_to_numpy` returns sample
data as a NumPy array, and every function here that takes sample data also
takes NumPy arrays (converted with the same rules, without a Python loop):
``int8`` / ``int16`` arrays are integer samples, float arrays normalized ones.
"""

from __future__ import annotations

import array
import math
import numbers
import operator
import sys
from collections.abc import Iterable

__all__ = ['pcm_to_floats', 'floats_to_pcm', 'as_pcm', 'pcm_to_numpy']

_TYPECODES = {1: 'b', 2: 'h'}
_SCALE = {'b': 128, 'h': 32768}


def _check_width(sample_width: int) -> str:
    # A bool or a float is no width; a numpy int (or 0-d integer array) is taken as its int.
    if (isinstance(sample_width, bool) or not hasattr(type(sample_width), '__index__')
            or operator.index(sample_width) not in _TYPECODES):
        raise ValueError(f"Invalid sample_width {sample_width!r} (expected 1 for 8-bit or 2 for 16-bit).")
    return _TYPECODES[operator.index(sample_width)]


def _numpy():
    """The NumPy module, imported on first use (nodmod itself does not need it)."""
    try:
        import numpy
    except ImportError:
        raise ImportError("This needs NumPy: pip install numpy (or nodmod[numpy]).") from None
    return numpy


def _ndarray(data):
    """``data`` if it is a NumPy array (without importing NumPy when the caller has not), else None."""
    np = sys.modules.get('numpy')
    return data if np is not None and isinstance(data, np.ndarray) else None


def _integer_width(data) -> int | None:
    """1 or 2 if ``data`` holds integer samples by its type (array('b'/'h'), NumPy int8/int16), else None."""
    if isinstance(data, array.array):
        return {'b': 1, 'h': 2}.get(data.typecode)
    if _ndarray(data) is not None:
        return {'int8': 1, 'int16': 2}.get(data.dtype.name)
    return None


def pcm_to_numpy(pcm: array.array, *, normalized: bool = True, dtype=None):
    """Sample data as a new 1-D NumPy array (needs NumPy).

    :param pcm: ``array('b')`` or ``array('h')``, as ``get_sample_pcm`` returns it.
    :param normalized: True for floats in ``[-1.0, 1.0)`` (divided by 128 or
        32768, as :func:`pcm_to_floats`); False for the integers as ``int8`` /
        ``int16``.
    :param dtype: The array's type; default ``float32`` (normalized) or the
        integers' own type. Normalized values are exact in ``float32``.
    """
    np = _numpy()
    if not isinstance(pcm, array.array) or pcm.typecode not in _SCALE:
        raise TypeError("Expected sample data as array('b') or array('h').")
    raw = np.array(pcm, dtype=np.int8 if pcm.typecode == 'b' else np.int16)
    if not normalized:
        return raw if dtype is None else raw.astype(dtype)
    dtype = np.dtype(np.float32 if dtype is None else dtype)
    if dtype.kind != 'f':
        raise ValueError(f"Normalized samples are fractions, which {dtype.name} cannot hold: give a float "
                         "dtype, or normalized=False for the integers.")
    return (raw.astype(dtype) / _SCALE[pcm.typecode]).astype(dtype, copy=False)


def _numpy_to_pcm(data, sample_width: int | None) -> array.array:
    """as_pcm for a NumPy array: the same rules, vectorized."""
    np = sys.modules['numpy']
    if data.ndim != 1:
        raise ValueError(f"Sample data must be one-dimensional (got shape {data.shape}); "
                         "sample data is one channel (mono); stereo samples hold their channels "
                         "separately, waveform and waveform_right.")
    width = _integer_width(data)
    if width is not None:
        if sample_width is not None and sample_width != width:
            raise ValueError(f"{data.dtype.name} holds {8 * width}-bit samples, not {8 * sample_width}-bit.")
        out = array.array(_TYPECODES[width])
        out.frombytes(data.astype(data.dtype.newbyteorder('=')).tobytes())
        return out
    if data.dtype.kind == 'O':
        if sample_width is None:
            raise ValueError("Float samples need a sample_width (1 for 8-bit, 2 for 16-bit).")
        return floats_to_pcm(data.tolist(), sample_width)
    if data.dtype.kind != 'f':
        raise TypeError(f"Unsupported NumPy sample data ({data.dtype.name}): use int8 / int16 for integer "
                        "samples, or floats in [-1.0, 1.0].")
    if sample_width is None:
        raise ValueError("Float samples need a sample_width (1 for 8-bit, 2 for 16-bit).")
    typecode = _check_width(sample_width)
    values = data.astype(np.float64)  # exact for float16/32; the same arithmetic as floats_to_pcm
    if not np.isfinite(values).all():
        bad = values[~np.isfinite(values)][0]
        raise ValueError(f"Invalid sample value {bad!r} (expected a finite number in [-1.0, 1.0]).")
    scale = _SCALE[typecode]
    ints = np.clip(np.floor(values * scale + 0.5), -scale, scale - 1)
    out = array.array(typecode)
    out.frombytes(ints.astype(np.int8 if typecode == 'b' else np.int16).tobytes())
    return out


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
    ndarray = _ndarray(values)
    if ndarray is not None and ndarray.dtype.kind == 'f':
        return _numpy_to_pcm(ndarray, sample_width)
    scale = _SCALE[typecode]
    lo, hi = -scale, scale - 1
    out: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(f"Invalid sample value {value!r} (expected a finite number in [-1.0, 1.0]).")
        value = float(value)   # NumPy integer scalars would overflow in their own type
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
      ``sample_width`` (required);
    - a 1-D NumPy array: ``int8`` / ``int16`` as integer samples, floats as
      normalized ones (other types are refused: cast them first).

    :raises TypeError: Unsupported data, such as a string or an ``array('i')``.
    :raises ValueError: Missing or conflicting ``sample_width``, or a byte
        count that is not a whole number of samples.
    """
    if sample_width is not None:
        _check_width(sample_width)
        sample_width = operator.index(sample_width)   # a numpy int as its int
    if _ndarray(data) is not None:
        return _numpy_to_pcm(data, sample_width)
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
