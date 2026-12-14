"""The engine behind ``Song.diff()``: walks two songs of the same format field by field.

``Song`` keeps the public ``diff()`` and the per-format hooks (``_DIFF_SKIP``,
``_DIFF_PRIVATE``, ``_DIFF_SKIP_ITEM`` and ``_diff_fields()``); this module
holds the comparison itself.
"""
from __future__ import annotations

import array
import operator
from typing import TYPE_CHECKING, Any, Iterator

from .views import SongDifference

if TYPE_CHECKING:
    from .types import Note

__all__: list[str] = []

_BUFFERS = (array.array, bytes, bytearray, memoryview)


def diff_songs(a, b, *, waveforms: bool = True, max_differences: int | None = None) -> list[SongDifference]:
    """List what differs between songs ``a`` and ``b`` (checked by ``Song.diff``: same format)."""
    found = _DiffCollector(max_differences, waveforms, type(a)._DIFF_SKIP_ITEM)
    try:
        _compare_songs(a, b, found)
    except _DiffFull:
        pass
    return found.items


def song_fields(song, order_end: int) -> dict[str, Any]:
    """A song's compared fields: its public attributes minus ``_DIFF_SKIP``, plus the
    ``_DIFF_PRIVATE`` ones under their public names. A raw order list loses its
    trailing ``order_end`` markers (a missing marker and one at the end mean the same)."""
    out = {name: value for name, value in vars(song).items()
           if not name.startswith('_') and name not in song._DIFF_SKIP}
    for name, public in song._DIFF_PRIVATE.items():
        out[public] = getattr(song, name, None)
    raw = out.get('order_list_raw')
    if raw:
        end = len(raw)
        while end and raw[end - 1] == order_end:
            end -= 1
        out['order_list_raw'] = raw[:end]
    return out


def _compare_songs(a, b, found: _DiffCollector) -> None:
    """Add every difference between two songs of the same format to ``found``."""
    found.compare_fields('song', (), a._diff_fields(), b._diff_fields())
    # Patterns and cells.
    for p in range(max(len(a.patterns), len(b.patterns))):
        if p >= len(a.patterns) or p >= len(b.patterns):
            found.add('pattern', (p,), 'present', p < len(a.patterns), p < len(b.patterns))
            continue
        pa, pb = a.patterns[p], b.patterns[p]
        if (pa.n_rows, pa.n_channels) != (pb.n_rows, pb.n_channels):
            if pa.n_rows != pb.n_rows:
                found.add('pattern', (p,), 'n_rows', pa.n_rows, pb.n_rows)
            if pa.n_channels != pb.n_channels:
                found.add('pattern', (p,), 'n_channels', pa.n_channels, pb.n_channels)
            continue
        cell_class = pa._note_class
        values = operator.attrgetter(*cell_class._FIELDS)   # a cell's fields, read in one call
        for c, r, na, nb in _cell_pairs(pa, pb):
            if na is nb or type(na) is cell_class and type(nb) is cell_class and values(na) == values(nb):
                continue
            fields_a, fields_b = na._fields(), nb._fields()
            if fields_a != fields_b:
                found.compare_fields('cell', (p, c, r), fields_a, fields_b)
    # Instruments (XM keeps its samples in them), then samples.
    instruments_a, instruments_b = getattr(a, 'instruments', []), getattr(b, 'instruments', [])
    for i in range(max(len(instruments_a), len(instruments_b))):
        if i >= len(instruments_a) or i >= len(instruments_b):
            found.add('instrument', (i + 1,), 'present', i < len(instruments_a), i < len(instruments_b))
            continue
        ia, ib = instruments_a[i], instruments_b[i]
        nested = isinstance(getattr(ia, 'samples', None), list)
        fields_a, fields_b = found.item_fields(ia), found.item_fields(ib)
        if nested:
            fields_a.pop('samples', None)
            fields_b.pop('samples', None)
        found.compare_fields('instrument', (i + 1,), fields_a, fields_b)
        if nested:
            found.compare_items('sample', (i + 1,), ia.samples, ib.samples)
    if hasattr(a, 'samples'):
        found.compare_items('sample', (), a.samples, b.samples)


def _cell_pairs(pa, pb) -> Iterator[tuple[int, int, Note, Note]]:
    """``(channel, row, cell a, cell b)`` of two patterns of the same shape, channel by channel, rows in order.

    A pattern whose grid is not built is read from its stored cells, and stays so: the cells it does
    not store are empty, so only the cells either pattern stores can differ.
    """
    cells_a, cells_b = pa._stored_cells(), pb._stored_cells()
    if cells_a is None and cells_b is None:
        for c, (column_a, column_b) in enumerate(zip(pa.data, pb.data)):
            for r, (na, nb) in enumerate(zip(column_a, column_b)):
                yield c, r, na, nb
    elif cells_a is not None and cells_b is not None:
        empty_a, empty_b = pa._note_class(), pb._note_class()
        for c in sorted(set(cells_a) | set(cells_b)):
            if c >= pa.n_channels:
                continue
            rows_a, rows_b = cells_a.get(c, {}), cells_b.get(c, {})
            for r in sorted(set(rows_a) | set(rows_b)):
                if r < pa.n_rows:
                    yield c, r, rows_a.get(r, empty_a), rows_b.get(r, empty_b)
    elif cells_a is not None:           # a is stored, b built: every cell of b against a's
        empty_a = pa._note_class()
        for c, column_b in enumerate(pb.data[:pa.n_channels]):
            rows_a = cells_a.get(c, {})
            for r, nb in enumerate(column_b[:pa.n_rows]):
                yield c, r, rows_a.get(r, empty_a), nb
    else:                               # a built, b stored
        for c, r, nb, na in _cell_pairs(pb, pa):
            yield c, r, na, nb


class _DiffFull(Exception):
    """Raised once ``max_differences`` are found."""


class _DiffCollector:
    """Collects Song.diff results, walking nested values field by field."""

    def __init__(self, limit: int | None, waveforms: bool, skip_item: frozenset[str] = frozenset()):
        self.items: list[SongDifference] = []
        self.skip_item = skip_item   # sample / instrument fields not compared (Song._DIFF_SKIP_ITEM)
        self.limit = limit
        self.waveforms = waveforms

    def add(self, section: str, index: tuple, field: str, a: Any, b: Any) -> None:
        self.items.append(SongDifference(section, index, field, a, b))
        if self.limit is not None and len(self.items) >= self.limit:
            raise _DiffFull

    def item_fields(self, item: Any) -> dict[str, Any]:
        """An instrument's or sample's public fields, minus file-layout ones."""
        fields = {name: value for name, value in vars(item).items()
                  if not name.startswith('_') and name not in self.skip_item}
        for name in ('waveform', 'waveform_right'):  # sample properties (data decoded when read)
            if self.waveforms and name not in fields and isinstance(getattr(type(item), name, None), property):
                fields[name] = getattr(item, name)
        return fields

    def compare_items(self, section: str, prefix: tuple, list_a: list, list_b: list) -> None:
        for k in range(max(len(list_a), len(list_b))):
            index = prefix + (k + 1,)
            if k >= len(list_a) or k >= len(list_b):
                self.add(section, index, 'present', k < len(list_a), k < len(list_b))
            else:
                self.compare_fields(section, index, self.item_fields(list_a[k]), self.item_fields(list_b[k]))

    def compare_fields(self, section: str, index: tuple, a: dict, b: dict) -> None:
        for name in list(a) + [n for n in b if n not in a]:
            self.compare_value(section, index, name, a.get(name), b.get(name))

    def compare_value(self, section: str, index: tuple, field: str, a: Any, b: Any) -> None:
        if a is b:
            return
        if not self.waveforms and field.startswith('waveform') and (
                isinstance(a, _BUFFERS) or isinstance(b, _BUFFERS)):
            return                              # sample data, also a channel one side lacks (``None``)
        if isinstance(a, _BUFFERS) and isinstance(b, type(a)):
            if not field.startswith('waveform') or self.waveforms:
                self._compare_buffer(section, index, field, a, b)
            return
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                self.add(section, index, field, a, b)
                return
            if a == b:
                return
            for k, (x, y) in enumerate(zip(a, b)):
                self.compare_value(section, index, f"{field}[{k}]", x, y)
            return
        if hasattr(a, '__dict__') and type(a) is type(b) and not isinstance(a, type):
            data = () if self.waveforms else getattr(a, '_DIFF_DATA', ())    # fields of sample data
            for name, value in vars(a).items():
                if not name.startswith('_') and name not in data:
                    self.compare_value(section, index, f"{field}.{name}", value, getattr(b, name, None))
            return
        if a != b:
            self.add(section, index, field, a, b)

    def _compare_buffer(self, section: str, index: tuple, field: str, a: Any, b: Any) -> None:
        if len(a) != len(b):
            self.add(section, index, f"{field}.length", len(a), len(b))
        elif a != b:
            k = next(k for k, (x, y) in enumerate(zip(a, b)) if x != y)
            self.add(section, index, f"{field}[{k}]", a[k], b[k])
