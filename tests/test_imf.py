"""Imago Orpheus modules (#147): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

import struct

import pytest

from nodmod import IMFNote, IMFSong, decode_effect, detect_format, format_named_effect, load_song, probe_file
from nodmod.imfsong import imf_header_problem


def _header(*, name: bytes = b'imf song', orders: int = 1, patterns: int = 1, instruments: int = 0, flags: int = 1,
            speed: int = 6, tempo: int = 125, master: int = 64, amp: int = 48, statuses=(0,) * 4) -> bytes:
    out = name.ljust(32, b'\x00') + struct.pack('<4H', orders, patterns, instruments, flags) + bytes(8)
    out += bytes([speed, tempo, master, amp]) + bytes(8) + b'IM10'
    for ch in range(32):
        status = statuses[ch] if ch < len(statuses) else 2
        out += b''.ljust(12, b'\x00') + bytes([0, 0, 128, status])
    return out


def _cell(channel: int, note: int | None = None, inst: int = 0, effects=()) -> bytes:
    """One stored cell: a note byte and instrument, then up to two (command, param) pairs."""
    mask = channel | (0x20 if note is not None else 0) | ((0x40, 0xC0)[len(effects) - 1] if effects else 0)
    out = bytes([mask]) + (bytes([note, inst]) if note is not None else b'')
    return out + b''.join(bytes(pair) for pair in effects)


def _pattern(rows: dict[int, list[bytes]], n_rows: int = 64) -> bytes:
    body = b''.join(b''.join(rows.get(row, [])) + b'\x00' for row in range(n_rows))
    return struct.pack('<2H', len(body) + 4, n_rows) + body


def _instrument(name: bytes = b'inst', samples=(), sample_map: int = 0) -> bytes:
    header = name.ljust(32, b'\x00') + bytes([sample_map]) * 120 + bytes(8) + bytes(192)
    header += bytes(24) + struct.pack('<HH', 0, len(samples)) + b'II10'
    assert len(header) == 384
    return header + b''.join(samples)


def _sample(name: bytes = b'smp', frames: int = 8, *, volume: int = 64, rate: int = 8363, flags: int = 0) -> bytes:
    width = 2 if flags & 4 else 1
    header = name.ljust(16, b'\x00') + struct.pack('<4I', frames * width, 0, 0, rate) + bytes([volume, 0])
    header = header.ljust(48, b'\x00') + bytes([flags]) + bytes(11) + b'IS10'
    return header + bytes(range(frames * width))


def _build(*, orders=(0,), patterns=None, instruments=(), statuses=(0,) * 4, **header) -> bytes:
    patterns = patterns if patterns is not None else [_pattern({})]
    out = _header(orders=len(orders), patterns=len(patterns), instruments=len(instruments), statuses=statuses, **header)
    return out + bytes(orders).ljust(256, b'\xff') + b''.join(patterns) + b''.join(instruments)


def _write(tmp_path, data: bytes, name: str = 'song.imf') -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def _resaved(tmp_path, song: IMFSong) -> bytes:
    path = tmp_path / 'resaved.imf'
    song.save(str(path))
    return path.read_bytes()


def test_new_song(tmp_path) -> None:
    song = IMFSong()
    assert (song.n_channels, len(song.patterns), song.pattern_seq) == (8, 1, [0])
    assert (song.default_speed, song.default_tempo, song.file_extension) == (6, 125, 'imf')
    assert song.uses_linear_slides
    path = tmp_path / 'new.imf'
    song.save(str(path))
    again = load_song(str(path))
    assert type(again) is IMFSong and not again.diff(song)
    assert again.get_song_duration() == pytest.approx(64 * 6 * 0.02)


def test_load_cells_and_save_byte_for_byte(tmp_path) -> None:
    cells = {0: [_cell(0, 0x40, 1, [(0x0C, 0x20), (0x01, 0x06)]), _cell(2, 160)],
             3: [_cell(1, effects=[(0x24, 0x11)])],
             5: [_cell(3, 0x8B, 1)]}
    sample = _sample(frames=16)
    data = _build(patterns=[_pattern(cells)], instruments=[_instrument(samples=[sample], sample_map=0)],
                  orders=(0, 0xFF, 0))
    song = load_song(_write(tmp_path, data))
    assert isinstance(song, IMFSong)
    cell = song.patterns[0].data[0][0]
    assert isinstance(cell, IMFNote)
    assert (cell.period, cell.instrument_idx, cell.effect, cell.effect2) == ('C-5', 1, 'C20', '106')
    assert repr(cell) == 'C-5 01 C20 106'
    assert song.patterns[0].data[2][0].period == 'off'
    assert song.patterns[0].data[3][5].period == 'B-9'
    unnamed = song.patterns[0].data[1][3].effect
    assert unnamed[1:] == '11' and decode_effect(unnamed, 'imf').name is None
    assert song.n_channels == 4
    assert song.pattern_seq == [0, 0]                        # the +++ order is skipped
    assert list(song.get_sample(1, 1).waveform[:3]) == [0, 1, 2]
    assert _resaved(tmp_path, song) == data
    assert song.get_song_duration() == pytest.approx(2 * 64 * 6 * 0.02)


def test_effect2_api(tmp_path) -> None:
    song = IMFSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, [0.5, -0.5] * 50, 1)
    song.set_note(0, 0, 0, inst, 'C-5', 'C20', '106')
    song.set_effect2(0, 1, 4, 'XB2')
    song.set_note(0, 2, 8, 0, 'off')
    assert song.patterns[0].data[0][0].effect2 == '106'
    assert song.patterns[0].data[1][4].effect2 == 'XB2'
    row = next(iter(song.iter_rows()))
    assert (row.cells[0].effect, row.cells[0].effect2) == ('C20', '106')
    assert 'C-5 01 C20 106' in song.to_ascii()
    song.set_note(0, 0, 0, inst, 'D-5')                      # no effects given: the cell keeps them
    assert (song.patterns[0].data[0][0].effect, song.patterns[0].data[0][0].effect2) == ('C20', '106')
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, inst, 'C-0')
    with pytest.raises(NotImplementedError):
        song.set_volume_column(0, 0, 0, 'v', 10)
    path = tmp_path / 'e.imf'
    song.save(str(path))
    assert not load_song(str(path)).diff(song)


def test_effects() -> None:
    assert decode_effect('106', 'imf').name == 'speed'
    assert decode_effect('2A0', 'imf').name == 'tempo'
    assert decode_effect('20A', 'imf').name == 'tempo_slide_down'
    assert decode_effect('U10', 'imf').value == 16           # breaks are hex
    assert decode_effect('XA2', 'imf').name == 'pattern_loop'
    assert decode_effect('XB1', 'imf').name == 'pattern_delay'
    assert decode_effect('E10', 'imf').name == 'fine_volume_slide_up'
    assert decode_effect('K02', 'imf').name == 'extra_fine_portamento_up'
    assert format_named_effect('imf', 'pattern_break', 0x12) == 'U12'
    assert format_named_effect('imf', 'fine_volume_slide_up', 3) == 'E30'
    assert format_named_effect('imf', 'tempo_slide_up', 2) == '212'


def _duration(cells, *, statuses=(0,) * 4, n_rows: int = 64, orders=(0,)) -> float:
    song = IMFSong()
    song.set_n_channels(len(statuses))
    song.channel_status[:len(statuses)] = list(statuses)
    song.resize_pattern(0, n_rows)
    for (ch, row), (effect, effect2) in cells.items():
        cell = song.patterns[0].data[ch][row]
        cell.effect, cell.effect2 = effect, effect2
    song.set_sequence(list(orders))
    song._on_mutation()
    return song.get_song_duration()


TICK = 0.02     # at tempo 125


@pytest.mark.parametrize("cells, orders, expected", [
    ({}, (0,), 64 * 6 * TICK),
    ({(0, 0): ('103', '')}, (0,), 64 * 3 * TICK),
    ({(0, 0): ('', '103')}, (0,), 64 * 3 * TICK),               # the second column plays too
    ({(0, 0): ('103', '104')}, (0,), 64 * 3 * TICK),            # two in a cell: OpenMPT keeps the first
    ({(0, 5): ('U00', '')}, (0, 0), 2 * 6 * 6 * TICK),          # break to the next order's row 0
    ({(0, 3): ('XB2', '')}, (0,), 66 * 6 * TICK),               # row delay
    ({(0, 3): ('XE5', '')}, (0,), 69 * 6 * TICK),               # XE4-XEF play as a row delay in OpenMPT
    ({(0, 0): ('100', '')}, (0,), 64 * 6 * TICK),               # speed 0 is ignored
])
def test_timing(cells, orders, expected) -> None:
    assert _duration(cells, orders=orders) == pytest.approx(expected)


def test_tempo_and_loops() -> None:
    assert _duration({(0, 0): ('2FA', '')}) == pytest.approx(64 * 6 * 2.5 / 250)
    assert _duration({(0, 0): ('200', '')}) == pytest.approx(64 * 6 * TICK)   # no tempo memory
    loop = _duration({(0, 4): ('XA0', ''), (0, 9): ('XA2', '')})
    assert loop == pytest.approx((64 + 12) * 6 * TICK)
    # A loop jumping back from a delayed row skips its first row, as OpenMPT plays IMF.
    delayed = _duration({(0, 4): ('XA0', ''), (0, 9): ('XA1', ''), (1, 9): ('XB1', '')})
    assert delayed == pytest.approx((64 + 1 + 5 + 1) * 6 * TICK)


def test_disabled_channels_play_no_global_effects() -> None:
    assert _duration({(1, 0): ('103', '')}, statuses=(0, 2, 0)) == pytest.approx(64 * 6 * TICK)
    assert _duration({(1, 0): ('103', '')}, statuses=(0, 1, 0)) == pytest.approx(64 * 3 * TICK)   # muted ones do


def test_channels(tmp_path) -> None:
    data = _build(statuses=(0, 2, 1, 2))
    song = load_song(_write(tmp_path, data))
    assert song.n_channels == 3                              # the last channel that is not disabled
    assert (song.is_channel_enabled(0), song.is_channel_enabled(2)) == (True, False)
    assert _resaved(tmp_path, song) == data
    song.set_channel_name(0, 'lead')
    song.set_default_channel_panning(1, 200)
    song.add_channel()
    assert song.n_channels == 4
    path = tmp_path / 'c.imf'
    song.save(str(path))
    again = load_song(str(path))
    assert not again.diff(song)
    assert again.channel_names[0] == 'lead' and again.get_default_channel_panning(1) == 200
    with pytest.raises(ValueError):
        song.set_channel_name(0, 'x' * 12)


def test_instruments_and_samples(tmp_path) -> None:
    song = IMFSong()
    inst = song.new_instrument()
    song.set_instrument_name(inst, 'piano')
    first = song.load_sample_from_raw(inst, [0.25] * 100, 2, 22050, 'low')
    second = song.load_sample_from_raw(inst, [0.5] * 50, 1, 8363, 'high')
    song.set_sample_map_all(inst, first)
    song.set_sample_map_range(inst, second, 'C-6', 'B-9')
    song.set_volume_envelope(inst, [(0, 64), (10, 32), (40, 0)], sustain=1)
    song.set_sample_loop(inst, second, 10, 20, 'pingpong')
    song.set_sample_panning(inst, first, 64)
    song.set_instrument_fadeout(inst, 100)
    song.set_note(0, 0, 0, inst, 'C-7')
    assert song.get_used_instruments() == [inst]
    assert song.get_sample_rate(inst, first) == 22050
    assert song.get_sample(inst, first).is_16bit and not song.get_sample(inst, second).is_16bit
    path = tmp_path / 'i.imf'
    song.save(str(path))
    again = load_song(str(path))
    assert not again.diff(song)
    loaded = again.get_instrument(inst)
    assert loaded.name == 'piano' and loaded.fadeout == 100
    assert loaded.volume_envelope.enabled and loaded.volume_envelope.nodes == [(0, 64), (10, 32), (40, 0)]
    assert again.get_sample(inst, second).loop_type == 2
    with pytest.raises(ValueError):
        song.set_instrument_name(inst, 'x' * 32)
    with pytest.raises(ValueError):
        song.set_sample_name(inst, first, 'x' * 13)
    with pytest.raises(ValueError):
        song.set_sample_volume(inst, first, 65)


def test_out_of_range_stored_values_save_as_they_are(tmp_path) -> None:
    data = _build(instruments=[_instrument(samples=[_sample(volume=172)])])
    song = load_song(_write(tmp_path, data))
    assert song.get_sample(1, 1).volume == 172
    assert _resaved(tmp_path, song) == data


def test_detection_and_probe(tmp_path) -> None:
    path = _write(tmp_path, _build(name=b'probed', statuses=(0, 0, 2, 0)), 'p.bin')
    assert detect_format(path) == 'imf'
    result = probe_file(path)
    assert result.supported and result.loader == 'IMFSong'
    assert result.metadata['songname'] == 'probed' and result.metadata['n_channels'] == 4
    bad = bytearray(_build())
    bad[49] = 20
    assert 'tempo' in imf_header_problem(bytes(bad))
    result = probe_file(_write(tmp_path, bytes(bad), 'bad.imf'))
    assert not result.supported and 'Imago Orpheus' in result.errors[0]
    assert imf_header_problem(_build(statuses=(2, 2))) == "every channel is disabled"
