"""IT instrument envelope editing and the 82-byte envelope block."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Callable

from . import _envelope
from ._song_util import _check_fields
from .types import ITEnvelope

if TYPE_CHECKING:
    from .itsong import ITSong

RANGES = {'volume': (0, 64), 'panning': (-32, 32), 'pitch': (-32, 32)}


def set_envelope(song: ITSong, instrument_idx: int, kind: str, points: list[tuple[int, int]],
                 sustain: int | tuple[int, int] | None, loop: tuple[int, int] | None,
                 enabled: bool, carry: bool, filter_mode: bool = False) -> None:
    """Validate and store one instrument envelope (see :meth:`set_volume_envelope`)."""
    points = list(points)
    try:
        old: ITEnvelope | None = getattr(song.get_instrument(instrument_idx), f"{kind}_envelope")
    except (TypeError, IndexError):
        old = None  # refused below, after the points are checked
    if (old is not None and _envelope.same_points(points, old.nodes)
            and (bool(enabled), bool(carry), bool(filter_mode)) == (old.enabled, old.carry, old.filter)
            and _envelope.same_mark(sustain, old.sustain_loop, (old.sustain_start, old.sustain_end), single=True)
            and _envelope.same_mark(loop, old.loop, (old.loop_start, old.loop_end), single=True)):
        return  # the values it has: keep the envelope as it is, with the flag bits and bytes it was loaded with
    nodes = _envelope.validate_nodes(points, fmt='IT', kind=kind, values=RANGES[kind],
                                     min_points=1, max_points=ITEnvelope.MAX_NODES, first_tick=(0, 0),
                                     max_tick=0xFFFF, equal_ticks=True)
    n = len(nodes)
    env = ITEnvelope()
    env.nodes, env.enabled, env.carry, env.filter = nodes, enabled, carry, filter_mode
    sustain_range = None if sustain is None else _envelope.point_range(sustain, n, "sustain", single=True)
    loop_range = None if loop is None else _envelope.point_range(loop, n, "loop", single=True)
    if sustain_range:
        env.sustain_loop = True
        env.sustain_start, env.sustain_end = sustain_range
    if loop_range:
        env.loop = True
        env.loop_start, env.loop_end = loop_range
    setattr(song.get_instrument(instrument_idx), f"{kind}_envelope", env)
    song._on_mutation()


def decode(raw: bytes) -> ITEnvelope:
    """Decode an 82-byte IT envelope block."""
    env = ITEnvelope()
    flags, num, env.loop_start, env.loop_end, env.sustain_start, env.sustain_end = raw[:6]
    env.enabled = bool(flags & 0x01)
    env.loop = bool(flags & 0x02)
    env.sustain_loop = bool(flags & 0x04)
    env.carry = bool(flags & 0x08)
    env.filter = bool(flags & 0x80)
    env._flags_extra = flags & 0x70
    env._reserved = raw[81]
    for i in range(min(num, ITEnvelope.MAX_NODES)):
        value, tick = struct.unpack_from('<bH', raw, 6 + 3 * i)
        env.nodes.append((tick, value))
    return env


def encode(env: ITEnvelope, where: Callable[[], str] = lambda: 'Envelope') -> bytes:
    """Encode an envelope into its 82-byte IT block (ValueError naming ``where`` for a point index its
    bytes cannot hold)."""
    if len(env.nodes) > ITEnvelope.MAX_NODES:
        raise ValueError(f"IT envelopes support at most {ITEnvelope.MAX_NODES} nodes (got {len(env.nodes)}).")
    _check_fields(where, ((name.replace('_', ' '), getattr(env, name), 0, 0xFF)
                                  for name in ('loop_start', 'loop_end', 'sustain_start', 'sustain_end')))
    flags = (
        (0x01 if env.enabled else 0) | (0x02 if env.loop else 0) | (0x04 if env.sustain_loop else 0)
        | (0x08 if env.carry else 0) | (0x80 if env.filter else 0) | (env._flags_extra & 0x70)
    )
    out = bytearray(82)
    out[0:6] = bytes([flags, len(env.nodes), env.loop_start, env.loop_end, env.sustain_start, env.sustain_end])
    for i, (tick, value) in enumerate(env.nodes):
        struct.pack_into('<bH', out, 6 + 3 * i, value, tick)
    out[81] = env._reserved
    return bytes(out)
