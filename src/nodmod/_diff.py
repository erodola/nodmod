"""The engine behind ``Song.diff()``: walks two songs of the same format field by field.

``Song`` keeps the public ``diff()`` and the per-format hooks (``_DIFF_SKIP``,
``_DIFF_PRIVATE``, ``_DIFF_SKIP_ITEM`` and ``_diff_fields()``); this module
holds the comparison itself.
"""
from __future__ import annotations

import array
from typing import Any

from .views import SongDifference

__all__: list[str] = []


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
        for c, (column_a, column_b) in enumerate(zip(pa.data, pb.data)):
            for r, (na, nb) in enumerate(zip(column_a, column_b)):
                if na is not nb and vars(na) != vars(nb):
                    found.compare_fields('cell', (p, c, r), vars(na), vars(nb))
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
        if isinstance(a, (array.array, bytes, bytearray, memoryview)) and isinstance(b, type(a)):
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
            for name, value in vars(a).items():
                if not name.startswith('_'):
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
