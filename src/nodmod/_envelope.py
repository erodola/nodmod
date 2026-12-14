"""Envelope checks shared by IT, IMF, DBM, MDL and AMS: nodes, point indices, ranges and kinds.

Each format passes its own limits; the checks and their messages are the same everywhere.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _article(fmt: str) -> str:
    return 'An' if fmt[:1] in 'AEFHILMNORSX' else 'A'


def validate_nodes(points: Iterable, *, fmt: str, kind: str, values: tuple[int, int], max_points: int,
                   min_points: int = 0, min_enabled: int = 0, enabled: bool = True,
                   first_tick: tuple[int, int] = (0, 0xFFFF), max_step: int | None = None,
                   max_tick: int | None = None) -> list[tuple[int, int]]:
    """Turn ``points`` into ``(tick, value)`` nodes, or raise ValueError.

    A point is a ``(tick, value)`` pair or an object with ``frame`` and ``value``. Ticks and values are
    ints (not bools); values lie in ``values``; the first tick lies in ``first_tick`` and each later one
    is 1 to ``max_step`` (no limit when None) past the one before, and at most ``max_tick``. There are
    ``min_points`` to ``max_points`` points, and at least ``min_enabled`` when ``enabled``.
    """
    lo, hi = values
    nodes: list[tuple[int, int]] = []
    for point in points:
        tick, value = (point.frame, point.value) if hasattr(point, 'frame') else point
        if not _is_int(value) or not lo <= value <= hi:
            raise ValueError(f"Invalid {kind} envelope value {value!r} (expected {lo}-{hi}).")
        if not _is_int(tick):
            raise ValueError(f"Invalid envelope tick {tick!r} (expected an int).")
        if nodes:
            prev = nodes[-1][0]
            if tick <= prev:
                raise ValueError(f"Envelope ticks must increase from one point to the next "
                                 f"(point {len(nodes)}: {tick} after {prev}).")
            if max_step is not None and tick - prev > max_step:
                raise ValueError(f"Invalid envelope tick step {tick - prev} at point {len(nodes)} "
                                 f"(expected 1-{max_step}).")
        elif not first_tick[0] <= tick <= first_tick[1]:
            if first_tick[0] == first_tick[1]:
                raise ValueError(f"{_article(fmt)} {fmt} envelope starts at tick {first_tick[0]} (got {tick}).")
            raise ValueError(f"Invalid first envelope tick {tick} (expected {first_tick[0]}-{first_tick[1]}).")
        if max_tick is not None and tick > max_tick:
            raise ValueError(f"Invalid envelope tick {tick} (expected 0-{max_tick}).")
        nodes.append((tick, value))
    count = len(nodes)
    if not min_points <= count <= max_points:
        limits = f"{min_points}-{max_points}" if min_points else f"at most {max_points}"
        raise ValueError(f"{_article(fmt)} {fmt} envelope has {limits} points (got {count}).")
    if enabled and count < min_enabled:
        raise ValueError(f"An enabled {fmt} envelope needs at least {min_enabled} points (got {count}).")
    return nodes


def refuse_marks_without_points(nodes: list, *marks: object) -> None:
    """Refuse a sustain or loop (any of ``marks`` not None) on an envelope without points."""
    if not nodes and any(mark is not None for mark in marks):
        raise ValueError("An envelope without points has no sustain or loop point.")


def point_index(spec: object, n_points: int, what: str) -> int:
    """Check a point index (an int, not a bool) of an envelope of ``n_points`` points."""
    if not _is_int(spec) or not 0 <= spec < n_points:  # type: ignore[operator]
        raise ValueError(f"Invalid {what} point {spec!r} (expected a point index 0-{n_points - 1}).")
    return spec  # type: ignore[return-value]


def point_range(spec, n_points: int, what: str, *, single: bool = False) -> tuple[int, int]:
    """Check a ``(first, last)`` pair of point indices of an envelope of ``n_points`` points.

    With ``single``, an int index ``i`` also stands for ``(i, i)`` and a bool is a TypeError; the
    pair's items are then only compared, not type-checked.
    """
    if single:
        if isinstance(spec, bool):  # True would silently mean point 1
            raise TypeError(f"{what} takes a point index or a (first, last) pair of point indices, not {spec!r}.")
        is_index = isinstance(spec, int)
        first, last = (spec, spec) if is_index else spec
        valid = 0 <= first <= last < n_points
    else:
        is_index = False
        first, last = spec
        valid = _is_int(first) and _is_int(last) and 0 <= first <= last < n_points
    if not valid:
        if is_index:
            raise ValueError(f"Invalid {what} point {spec!r} (expected a point index 0-{n_points - 1}).")
        raise ValueError(f"Invalid {what} {spec!r} (expected a (first, last) pair of point indices "
                         f"0-{n_points - 1}).")
    return first, last


def check_kind(kind: object, kinds: Collection[str]) -> None:
    """Refuse an envelope kind not in ``kinds`` (in their order)."""
    if kind not in kinds:
        names = [repr(name) for name in kinds]
        listed = ', '.join(names[:-1]) + f" or {names[-1]}"
        raise ValueError(f"Invalid envelope kind {kind!r} (expected {listed}).")
