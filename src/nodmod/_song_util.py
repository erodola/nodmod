"""Module helpers of :mod:`nodmod.song`, which re-exports them: order lists, the load budget (``_Padding``),
truncated-sample lengths and fixed-width text fields."""
import bisect
import functools
import operator
import os
import sys
import warnings
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any, Callable, Iterable

if TYPE_CHECKING:
    from types import FrameType

__all__: list[str] = []


@functools.lru_cache(maxsize=8192)
def _parse_effect(effect: str, upper: bool) -> tuple[str, int] | None:
    """``'F06'`` -> ``('F', 6)`` (see Song._timing_effect); cached, as songs repeat the same few effects."""
    try:
        return (effect[0].upper() if upper else effect[0]), int(effect[1:], 16)
    except ValueError:
        return None

# The note names of an octave, C to B (``Song.PERIOD_SEQ`` is this list).
PERIOD_SEQ = ['C-', 'C#', 'D-', 'D#', 'E-', 'F-', 'F#', 'G-', 'G#', 'A-', 'A#', 'B-']
_PITCH_NAMES = frozenset(PERIOD_SEQ)   # to test whether a text is one

ORDER_SKIP_MARKER = 0xFE  # S3M/IT "+++": an order entry that is skipped when playing
ORDER_END_MARKER = 0xFF   # S3M/IT "---": the end of the song


def _rebuild_order_list(raw: list[int], seq: list[int], skip: int = ORDER_SKIP_MARKER,
                        end_marker: int = ORDER_END_MARKER) -> list[int]:
    """Return the S3M/IT order list to store for the order list ``seq``.

    ``raw`` is the order list as loaded, with ``+++`` and ``---`` entries, and
    ``seq`` the song's ``pattern_seq`` (its played entries, possibly edited).
    The edit is applied to ``raw``: ``+++`` entries stay before the order they
    preceded (a removed order's ``+++`` moves to the next one), and the entries
    after the first ``---`` (IT subsongs, unused orders) are kept as they are
    (like played orders, they may name patterns the song does not have; players
    skip those). ``Bxx`` jumps count ``+++`` entries, so keeping them keeps the
    jumps on target.
    """
    end = raw.index(end_marker) if end_marker in raw else len(raw)
    head, tail = raw[:end], raw[end:]
    old = [order for order in head if order != skip]
    if old == list(seq):
        return list(raw)
    if len(old) == len(seq):  # positional substitutions keep every marker at its raw index
        replacements = iter(seq)
        return [skip if order == skip else next(replacements) for order in head] + tail
    # skips[i]: the +++ entries before old[i]; skips[-1]: those after the last order.
    skips: list[list[int]] = [[]]
    for order in head:
        if order == skip:
            skips[-1].append(order)
        else:
            skips.append([])
    new_skips: list[list[int]] = [[] for _ in range(len(seq) + 1)]
    carried: list[int] = []  # +++ entries of removed orders, waiting for the next kept one
    # Match the unchanged prefix first. A longer match later in a repeated
    # pattern run must not pull a skip past an order we kept in place.
    prefix = 0
    while prefix < min(len(old), len(seq)) and old[prefix] == seq[prefix]:
        prefix += 1
    new_skips[:prefix] = skips[:prefix]
    matcher = SequenceMatcher(None, old[prefix:], seq[prefix:], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        for k in range(i2 - i1):
            carried += skips[prefix + i1 + k]
            if j1 + k < j2:  # old[i1+k] is kept (or replaced) at seq[j1+k]
                new_skips[prefix + j1 + k] += carried
                carried = []
    new_skips[-1] += carried + skips[-1]
    out: list[int] = []
    for before, order in zip(new_skips, seq):
        out += before + [order]
    out += new_skips[-1]
    return out + tail


# Samples up to this many frames keep their stored length even when the file ends early.
_MAX_TRUNCATED_SAMPLE_FRAMES = 0x40000

# The zeros one load may add for samples the end of the file cuts short, past the file's own size (see _Padding).
_PADDING_SLACK = 1 << 20
# The sample data one load may read again (see _Padding.repeat): this many times the file's size, plus the slack.
_REPEAT_FACTOR = 4
_REPEAT_SLACK = 1 << 20

_HEX_DIGITS = frozenset('0123456789ABCDEF')


def _repeats_too_large(size: int) -> str:
    return (f"Damaged module: its samples read the same stored data again (data pointers that repeat or overlap, "
            f"or many samples naming one stored sample), more than {_REPEAT_FACTOR} times the file's {size} bytes "
            f"plus 1 MiB in all.")


class _Padding:
    """What one load may add to a module's own bytes for its samples. A loader makes one per file and
    passes it on for each sample, so that a small damaged or crafted file cannot make loading (and reading
    the waveforms) take much more memory than its size:

    - the zeros for the parts of samples the end of the file cuts off (:meth:`take`, through
      ``_frames_to_load``): as many bytes as the file has, plus ``_PADDING_SLACK`` (1 MiB);
    - the samples that read stored data another sample reads too (:meth:`claim`, :meth:`repeat`): sample
      headers whose data pointers repeat or overlap, or many samples naming one stored sample. Each such
      sample decodes a waveform of its own, so its decoded bytes count, up to ``_REPEAT_FACTOR`` (4) times
      the file's size plus ``_REPEAT_SLACK`` (1 MiB) in all; past that the file is refused.
    """

    __slots__ = ('left', 'size', 'repeat_left', '_starts', '_ends', '_seen')

    def __init__(self, file_size: int) -> None:
        self.left = file_size + _PADDING_SLACK
        self.size = file_size
        self.repeat_left = _REPEAT_FACTOR * file_size + _REPEAT_SLACK
        self._starts: list[int] = []    # the stored data claimed so far: disjoint spans, in order
        self._ends: list[int] = []
        self._seen: set[object] = set()   # the stored samples claimed so far (claim_stored)

    def take(self, size: int) -> bool:
        """Count ``size`` more bytes of zeros; False (counting nothing) when they do not fit."""
        if size > self.left:
            return False
        self.left -= size
        return True

    def repeat(self, size: int) -> None:
        """Count ``size`` more bytes of waveforms decoded from stored data that other samples read too.

        :raises NotImplementedError: Past the budget.
        """
        self.repeat_left -= size
        if self.repeat_left < 0:
            raise NotImplementedError(_repeats_too_large(self.size))

    def claim(self, start: int, end: int, decoded: int) -> bool:
        """Count a sample reading the stored bytes ``start:end`` of the file (cut at its end) into ``decoded``
        bytes of waveform: True if another sample read some of those bytes already (the decoded bytes then
        count through :meth:`repeat`).

        :raises NotImplementedError: Past the budget.
        """
        end = min(end, self.size)
        if start >= end:
            return False
        starts, ends = self._starts, self._ends
        first = bisect.bisect_left(ends, start)        # the spans touching this one (merged into it below)
        last = bisect.bisect_right(starts, end)
        overlaps = any(starts[k] < end and ends[k] > start for k in range(first, last))
        if overlaps:
            self.repeat(decoded)
        if first < last:
            start, end = min(start, starts[first]), max(end, ends[last - 1])
        starts[first:last] = [start]
        ends[first:last] = [end]
        return overlaps

    def claim_stored(self, key: object, decoded: int) -> bool:
        """Count a sample decoding the stored sample ``key`` names (formats whose instruments name stored
        samples by number) into ``decoded`` bytes of waveform: True if another sample decodes it too (the
        decoded bytes then count through :meth:`repeat`).

        :raises NotImplementedError: Past the budget.
        """
        if key not in self._seen:
            self._seen.add(key)
            return False
        self.repeat(decoded)
        return True


# The packed pattern bytes one load may decode again (see _check_pattern_repeats): this many times the
# file's size, plus this many bytes.
_PATTERN_REPEAT_SLACK = 1 << 16


def _check_pattern_repeats(spans: Iterable[tuple[int, int]], size: int) -> None:
    """Check the packed patterns of a file of ``size`` bytes, each stored at ``start:end`` (cut at the end of
    the file). Pattern pointers that repeat or overlap decode the same stored bytes again, each pattern into
    cells of its own, and a stored cell takes at least one byte: the bytes read again count, up to
    ``_REPEAT_FACTOR`` (4) times the file's size plus ``_PATTERN_REPEAT_SLACK`` (64 KiB) in all.

    :raises NotImplementedError: Past that.
    """
    reads = _Padding(size)
    reads.repeat_left = _REPEAT_FACTOR * size + _PATTERN_REPEAT_SLACK
    try:
        for start, end in spans:
            reads.claim(start, end, min(end, size) - start)
    except NotImplementedError:
        raise NotImplementedError(
            f"Damaged module: its pattern pointers read the same packed pattern data again (pointers that "
            f"repeat or overlap), more than {_REPEAT_FACTOR} times the file's {size} bytes plus 64 KiB in all."
        ) from None


def _frames_to_load(frames: int, bytes_left: int, bytes_per_frame: int, padding: _Padding | None = None) -> int:
    """How many of a sample's ``frames`` are loaded when ``bytes_left`` bytes of the file follow its start.

    Samples of up to 0x40000 frames keep their length, and a part past the end
    of the file is silent (ProTracker modules rely on this), while the zeros
    for those parts fit the load's ``padding`` (see ``_Padding``). Longer ones,
    and those past that, keep only the frames the file holds, so that damaged
    lengths cannot claim gigabytes.
    """
    held = -(-max(bytes_left, 0) // bytes_per_frame)
    if frames <= held:
        return frames
    if frames > _MAX_TRUNCATED_SAMPLE_FRAMES or (padding is not None
                                                 and not padding.take((frames - held) * bytes_per_frame)):
        return held
    return frames


def _planar_frames_to_load(frames: int, bytes_left: int, width: int, channels: int,
                           padding: _Padding | None = None) -> int:
    """``_frames_to_load`` for a sample of ``channels`` stored one after the other, each ``frames`` values of
    ``width`` bytes (IT, MPTM, S3M and MED stereo samples: the left channel, then the right one).

    A sample the file holds whole, or of up to 0x40000 frames whose zeros fit the ``padding``, keeps its
    length. Otherwise it keeps the frames the file holds of its first channel, the later channels' missing
    parts silent, while those zeros fit the ``padding``; past that, only the frames every channel holds.
    """
    if channels == 1:
        return _frames_to_load(frames, bytes_left, width, padding)
    left = max(bytes_left, 0)
    size = channels * frames * width
    if left >= size or (frames <= _MAX_TRUNCATED_SAMPLE_FRAMES and (padding is None or padding.take(size - left))):
        return frames
    held = min(frames, -(-left // width))
    present = sum(max(0, min(held * width, left - ch * frames * width)) for ch in range(channels))
    if padding is None or padding.take(channels * held * width - present):
        return held
    return max(0, min(held, (left - (channels - 1) * frames * width) // width))


def _check_field(what: str, value: int, lo: int, hi: int) -> int:
    """Return ``value`` when the file field ``lo``-``hi`` holds it; otherwise raise ValueError naming
    ``what`` (the sample, and the instrument where the format has them), before a save writes anything."""
    if not lo <= value <= hi:
        raise ValueError(f"{what} {value} does not fit the file (expected {lo}-{hi}).")
    return value


def _saved_volume(where: str, volume: int, top: int = 64) -> int:
    """The sample volume a 0-``top`` field stores: past ``top``, ``top`` with a warning; ValueError naming
    ``where`` below 0."""
    _check_field(f"{where} volume", min(volume, top), 0, top)
    if volume > top:
        warnings.warn(f"Truncating max sample volume from {volume} to {top}.", UserWarning,
                      stacklevel=_user_stacklevel())
    return min(volume, top)


def _check_fields(where: Callable[[], str], fields: Iterable[tuple[str, int, int, int]]) -> None:
    """:func:`_check_field` for each ``(what, value, lo, hi)``; ``where()`` names the sample, called only
    for a value that does not fit."""
    for what, value, lo, hi in fields:
        if not lo <= value <= hi:
            _check_field(f"{where()} {what}", value, lo, hi)


def _check_loop_end(where: str, start: int, length: int, frames: int) -> None:
    """Raise ValueError naming ``where`` (the sample) when a loop that starts inside a sample of ``frames``
    frames runs past its end: a writer that stores no such loop refuses it, before a save writes anything."""
    if start + length > frames:
        raise ValueError(f"{where} loop ({start}, {length}) runs past the sample's end ({frames} frames).")


def _one_based_text(n: int, empty: str) -> str:
    """A 1-based index range in a message: "expected 1-<n>", or ``empty`` (such as "the song has no
    instruments") when there is nothing to name (#305)."""
    return f"expected 1-{n}" if n else empty


def _cut_sample_text(what: str, frames: int, kept: int) -> str:
    return (f"{what} claims {frames} frames, but the file ends after {kept}; "
            "only those are loaded.")


def _user_stacklevel() -> int:
    """Return the ``warnings.warn`` stacklevel of the first caller outside nodmod (for the caller of this function's caller)."""
    package_dir = os.path.dirname(os.path.abspath(__file__))
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package_dir + os.sep):
        frame, level = frame.f_back, level + 1
    return level


def _encode_name(text: str, length: int, pad: int = 0) -> bytes:
    """Encode a song, sample or instrument name into a fixed-width file field.

    Module names are 8-bit text: characters outside Latin-1 are written as ``?``
    (with a warning, so the loss is not silent), and longer names are cut.
    """
    return _encode_latin1(text)[:length].ljust(length, bytes([pad]))


def _stored_text(raw: bytes | None, text: str, length: int) -> bytes:
    """A fixed-width text field read by :func:`_decode_padded`: the bytes loaded (``raw``, with their
    trailing spaces and any bytes after the first 0) while they still read as ``text``, else ``text``
    encoded by :func:`_encode_name`."""
    if raw is not None and len(raw) == length and _decode_padded(raw) == text:
        return bytes(raw)
    return _encode_name(text, length)


def _decode_padded(raw: bytes | bytearray) -> str:
    """Decode a fixed-width text field: it ends at its first 0 byte, and trailing spaces are dropped."""
    return raw.split(b'\x00', 1)[0].decode('latin-1').rstrip(' ')


def _encode_latin1(text: str, what: str = 'Name') -> bytes:
    """Encode module text as Latin-1, characters outside it as ``?``, with a warning so the loss is not silent."""
    raw = text.encode('latin-1', errors='replace')
    if raw.count(b'?') > text.count('?'):
        warnings.warn(f"{what} {text!r} has characters module files cannot store; they are saved as '?'.",
                      UserWarning, stacklevel=_user_stacklevel())
    return raw


def _index(what: str, value: Any) -> int:
    """``value`` as an ``int``: an int, or an object standing for one (``__index__``: numpy integers and 0-d
    integer arrays); TypeError (``Invalid {what} ...``) for a bool or anything else."""
    if value.__class__ is int:
        return value
    if isinstance(value, bool):         # (numpy bools have no ``__index__``)
        raise TypeError(f"Invalid {what} {value!r} (expected an int).")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"Invalid {what} {value!r} (expected an int).") from None


def _int_in_range(what: str, value: Any, lo: int, hi: int) -> int:
    """``value`` as an ``int`` (see :func:`_index`: TypeError for a bool or a non-int), ValueError
    (``Invalid {what} {value} (expected {lo}-{hi}).``) outside ``lo``-``hi``."""
    value = _index(what, value)
    if not lo <= value <= hi:
        raise ValueError(f"Invalid {what} {value} (expected {lo}-{hi}).")
    return value


def _check_index(what: str, value: object) -> None:
    """TypeError for an index that is a bool or not an int (numpy ints pass); callers skip it for an ``int``."""
    _index(f'{what} index', value)


def _check_cell_index(row: Any, channel: Any) -> tuple[int, int]:
    """A cell's row and channel as ints (see :func:`_index`); TypeError for a bool or a non-int."""
    return _index('row index', row), _index('channel index', channel)


def _is_index(value: Any) -> bool:
    """Whether ``value`` stands for an int (see :func:`_index`): an int, a numpy integer or a 0-d integer
    array, not a bool."""
    if value.__class__ is int:
        return True
    if isinstance(value, bool):
        return False
    try:
        operator.index(value)
    except TypeError:
        return False
    return True
