"""Standard MIDI File type 1 writer. All tracks use the same playback clock."""
from __future__ import annotations

import struct
from bisect import bisect_right
from typing import TYPE_CHECKING

from ._song_util import _index
from .playback import simulate

if TYPE_CHECKING:
    from .song import Song


def _vlq(value: int) -> bytes:
    if not 0 <= value <= 0x0FFFFFFF:
        raise ValueError(f'MIDI delta time {value} exceeds four bytes. Try a lower ppq.')
    data = bytearray([value & 127])
    while value > 127:
        value >>= 7
        data.append(128 | (value & 127))
    return bytes(reversed(data))


class _Clock:
    """Map seconds to ticks against the actual integer tempos and ticks written."""

    def __init__(self, song: Song, ppq: int) -> None:
        self.scale = ppq * 1_000_000
        self.seconds = [0.0]
        self.ticks = [0]
        self.tempos = [500_000]
        self.end = 0
        # A MED jump can take a row of time without a pattern cell. The public
        # row iterator omits those rows because they have no source coordinates.
        for row in simulate(song._sequence_timing_setup(None)):
            # Some formats have fractional tempos or lie outside MIDI's range.
            tempo = min(0xFFFFFF, max(1, round(60_000_000 / row.tempo))) if row.tempo > 0 else 500_000
            if tempo != self.tempos[-1]:
                tick = self.tick(row.start)
                if tick == self.ticks[-1]:
                    self.tempos[-1] = tempo
                else:
                    elapsed = (tick - self.ticks[-1]) * self.tempos[-1] / self.scale
                    self.seconds.append(self.seconds[-1] + elapsed)
                    self.ticks.append(tick)
                    self.tempos.append(tempo)
            self.end = self.tick(row.end)

    def tick(self, seconds: float) -> int:
        i = bisect_right(self.seconds, seconds) - 1
        return self.ticks[i] + round((seconds - self.seconds[i]) * self.scale / self.tempos[i])


def _track(events: list[tuple[int, bytes]], end: int) -> bytes:
    data = bytearray()
    previous = 0
    for tick, event in sorted(events, key=lambda pair: pair[0]) + [(end, b'\xff\x2f\x00')]:
        # A delta takes at most four bytes. Empty text events span longer rests.
        while tick - previous > 0x0FFFFFFF:
            data.extend(b'\xff\xff\xff\x7f\xff\x01\x00')
            previous += 0x0FFFFFFF
        data.extend(_vlq(tick - previous))
        data.extend(event)
        previous = tick
    return b'MTrk' + struct.pack('>I', len(data)) + data


def encode(song: Song, ppq: int, mode: str) -> bytes:
    ppq = _index('ppq', ppq)
    if not 1 <= ppq <= 32767:
        raise ValueError('ppq must be between 1 and 32767.')
    if mode not in ('by_channel', 'by_instrument'):
        raise ValueError("channel_mode must be 'by_channel' or 'by_instrument'.")
    clock = _Clock(song, ppq)
    tempos = [(t, b'\xff\x51\x03' + us.to_bytes(3, 'big')) for t, us in zip(clock.ticks, clock.tempos)]
    tracks = [_track(tempos, clock.end)]
    groups: dict[int, list[tuple[int, bytes]]] = {}
    for note in song.iter_note_events():
        if note.midi_note is None:
            continue
        group = note.channel if mode == 'by_channel' else max(0, note.instrument_idx - 1)
        channel = group % 16
        velocity = max(1, min(127, round(note.volume * 127 / 64)))
        events = groups.setdefault(group, [])
        # Stable order at a shared tick ends a note before retriggering it.
        events.append((clock.tick(note.start_sec), bytes((0x90 | channel, note.midi_note, velocity))))
        events.append((clock.tick(note.end_sec), bytes((0x80 | channel, note.midi_note, 0))))
    for group, events in sorted(groups.items()):
        label = f'Channel {group}' if mode == 'by_channel' else f'Instrument {group + 1}'
        name = b'\xff\x03' + _vlq(len(label)) + label.encode('ascii')
        port = bytes((0xFF, 0x21, 1, group // 16))
        tracks.append(_track([(0, name), (0, port), *events], clock.end))
    return struct.pack('>4sIHHH', b'MThd', 6, 1, len(tracks), ppq) + b''.join(tracks)
