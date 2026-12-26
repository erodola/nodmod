"""Farandole Composer modules (#145): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

from pathlib import Path
import struct

import pytest

from nodmod import FARSong, decode_effect, detect_format, format_named_effect, load_song, probe_file
from nodmod.farsong import far_header_problem

TICK = 2.5 / 80


def _sample(name: bytes = b'', data: bytes = b'', *, volume: int = 15, loop_start: int = 0, loop_end: int = 0,
            loop: bool = False, wide: bool = False) -> bytes:
    return (name.ljust(32, b'\x00') + struct.pack('<IBBIIBB', len(data), 0, volume, loop_start, loop_end,
                                                    1 if wide else 0, 8 if loop else 0) + data)


def _pattern(rows: int, cells=None, *, brk: int | None = None) -> bytes:
    """A stored pattern: ``cells`` maps (row, channel) to 4 bytes; the break byte defaults to rows - 2."""
    body = bytearray(rows * 64)
    for (row, ch), raw in (cells or {}).items():
        body[(row * 16 + ch) * 4:(row * 16 + ch) * 4 + 4] = raw
    return bytes([rows - 2 if brk is None else brk, 0]) + bytes(body)


def _build(*, patterns=None, orders=(0,), speed: int = 4, samples=None, message: bytes = b'',
           restart: int = 0, on=None, name: bytes = b'far song', tail: bytes = b'') -> bytes:
    patterns = patterns if patterns is not None else {0: _pattern(64)}
    header = bytearray(98)
    header[:4], header[44:47], header[49] = b'FAR\xfe', b'\r\n\x1a', 0x10
    header[4:44] = name.ljust(40, b'\x00')
    header[50:66] = bytes(on or [1] * 16)
    header[75] = speed
    header[76:92] = bytes([3, 12] * 8)
    struct.pack_into('<H', header, 47, 98 + len(message) + 771)
    struct.pack_into('<H', header, 96, len(message))
    sizes = [len(patterns.get(p, b'')) for p in range(256)]
    order_header = bytes(orders).ljust(256, b'\xff') + bytes([len(patterns), len(orders), restart])
    order_header += struct.pack('<256H', *sizes)
    samples = samples or {}
    sample_map = bytearray(8)
    for idx in samples:
        sample_map[idx >> 3] |= 1 << (idx & 7)
    return (bytes(header) + message + order_header + b''.join(patterns[p] for p in sorted(patterns))
            + bytes(sample_map) + b''.join(samples[i] for i in sorted(samples)) + tail)


def _write(tmp_path, data: bytes, name: str = 'song.far') -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_new_song(tmp_path) -> None:
    song = FARSong()
    assert (song.n_channels, len(song.samples), song.pattern_seq, song.patterns[0].n_rows) == (16, 64, [0], 64)
    assert (song.initial_speed, song.initial_tempo) == (4, 80)
    assert song.file_extension == 'far' and song._tracker_text() == 'Farandole Composer'
    assert song.get_song_duration() == pytest.approx(64 * 4 * TICK)
    path = _write(tmp_path, b'')
    song.save(path)
    assert far_header_problem(Path(path).read_bytes()) is None
    back = load_song(path)
    assert type(back) is FARSong and back.diff(song) == [] and back.load_warnings == []


def test_load_cells_samples_and_save_byte_for_byte(tmp_path) -> None:
    cells = {(0, 0): bytes([25, 2, 16, 0xF3]),     # C-5, sample 3, volume 15, F03
             (1, 1): bytes([0, 7, 5, 0xB4]),       # volume 4 alone (the sample byte is ignored), B04
             (2, 2): bytes([73, 0, 17, 0x00])}     # note 73 and volume 17: nothing
    data = _build(patterns={0: _pattern(32, cells), 2: _pattern(10)}, orders=(0, 2, 1),
                  message=b'hello'.ljust(132, b' ') + b'world', on=[1, 0] + [1] * 14,
                  samples={0: _sample(b'kick', b'\x01\x02\x03\x04', volume=8, loop_start=1, loop_end=9, loop=True),
                           2: _sample(b'wide', struct.pack('<3h', 1, -1, 300), volume=20, wide=True)},
                  tail=b'junk')
    path = _write(tmp_path, data)
    song = load_song(path)
    assert type(song) is FARSong and song.load_warnings == []
    assert song.pattern_seq == [0, 2, 1] and [p.n_rows for p in song.patterns[:3:2]] == [32, 10]
    assert repr(song.patterns[0].data[0][0]) == 'C-5 03 v15 F03'
    cell = song.patterns[0].data[1][1]
    assert (cell.period, cell.instrument_idx, cell.volume, cell.effect) == ('', 0, 4, 'B04')
    assert song.patterns[0].data[2][2].is_empty()
    assert song.message == 'hello\nworld' and not song.is_channel_enabled(1) and song.is_channel_enabled(0)
    kick, wide = song.get_sample(1), song.get_sample(3)
    assert (kick.name, kick.volume, list(kick.waveform), kick.repeat_point, kick.repeat_len) == (
        'kick', 32, [1, 2, 3, 4], 1, 3)                        # the loop end is cut to the sample's
    assert wide.is_16bit and list(wide.waveform) == [1, -1, 300] and wide.volume == 64
    assert song.get_sample_rate(1) == 8363
    # pattern 1 is not stored: its order is skipped
    assert song.get_song_duration() == pytest.approx((32 + 10) * 3 * TICK)     # F03 on the first row
    out = _write(tmp_path, b'', 'out.far')
    song.save(out)
    assert Path(out).read_bytes() == data
    song.set_note(0, 3, 5, 1, 'B-8', 'F02', 0)
    song.message = 'changed'
    song.set_channel_enabled(1, True)
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == [] and back.is_channel_enabled(1)
    assert back.get_song_duration() == song.get_song_duration()


def test_break_row_and_its_channel(tmp_path) -> None:
    """A stored break row before the last two ends the pattern one row later (OpenMPT), on a free channel."""
    full = {(5, ch): bytes([0, 0, 0, 0x50 | ch]) for ch in range(16)}    # row 5: every channel has an effect
    data = _build(patterns={0: _pattern(32, full, brk=4), 1: _pattern(16, brk=14)}, orders=(0, 1))
    song = load_song(_write(tmp_path, data))
    rows = [(r.sequence_idx, r.row) for r in song.iter_playback_rows()]
    assert rows[:7] == [(0, r) for r in range(7)] and rows[7] == (1, 0)   # the break moves on to row 6
    assert len(rows) == 7 + 16 and song.get_effective_row_count(0) == 7
    out = _write(tmp_path, b'', 'out.far')
    song.save(out)
    assert Path(out).read_bytes() == data
    song.set_channel_enabled(0, False)             # the loader's break lands on a muted channel: not played
    assert song.get_effective_row_count(0) == 32
    song.set_channel_enabled(0, True)
    assert song.get_effective_row_count(0) == 7
    song.resize_pattern(0, 40)                     # a resized pattern plays whole
    assert song.get_effective_row_count(0) == 40


def test_effects() -> None:
    table = {'103': ('fine_portamento_up', 3), '20F': ('fine_portamento_down', 15), 'B07': ('panning', 7),
             'F04': ('speed', 4), '305': ('tone_portamento_rows', 5), '602': ('vibrato_speed', 2),
             'A03': ('volume_portamento', 3), 'D01': ('fine_tempo_down', 1)}
    for raw, (name, value) in table.items():
        info = decode_effect(raw, 'far')
        assert (info.name, info.value) == (name, value), raw
        assert format_named_effect('far', name, value) == raw
    song = FARSong()
    song.set_panning(0, 0, 0, 200)
    song.set_speed(0, 1, 0, 6)
    song.set_volume(0, 2, 0, 9)
    assert [repr(song.patterns[0].data[ch][0]) for ch in range(3)] == ['--- -- -- B0C', '--- -- -- F06',
                                                                        '--- -- v09 ---']
    for bad in ('F12', '000', 'G01'):
        with pytest.raises(ValueError, match="effect"):
            song.set_effect(0, 0, 1, bad)
    with pytest.raises(NotImplementedError, match="fixed tempo"):
        song.set_tempo(0, 0, 0, 125)
    with pytest.raises(NotImplementedError, match="pattern-break"):
        song.set_pattern_break(0, 0, 0, 0)
    with pytest.raises(ValueError, match="sample number"):
        song.set_note(0, 0, 0, 0, 'C-4')
    with pytest.raises(ValueError, match="C-3"):
        song.set_note(0, 0, 0, 1, 'B-2')


def test_patterns_rows_speed_and_samples(tmp_path) -> None:
    song = FARSong()
    song.add_pattern(16)
    song.resize_pattern(0, 8)
    song.set_default_speed(3)
    with pytest.raises(ValueError, match="2-256"):
        song.add_pattern(1)
    with pytest.raises(NotImplementedError, match="16 channels"):
        song.add_channel()
    idx = song.load_sample_from_raw(struct.pack('<4h', 1, 2, 3, 4) * 5, 2, 44100, 'wide')
    song.set_sample_loop(idx, 2, 10)
    song.set_sample_volume(idx, 30)
    assert song.get_sample(idx).volume == 32 and song.get_sample(idx).c2spd == 8363
    song.set_note(1, 0, 0, idx, 'C-4', '', 15)
    song.set_default_channel_panning(3, 255)
    song.set_restart_position(1)
    out = _write(tmp_path, b'')
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == [] and [p.n_rows for p in back.patterns] == [8, 16]
    assert back.get_song_duration() == pytest.approx(24 * 3 * TICK) and back.get_default_channel_panning(3) == 248
    with pytest.raises(NotImplementedError, match="fixed tempo"):
        song.scale_tempo(2)


def test_detection_and_probe(tmp_path) -> None:
    data = _build(orders=(0, 0), name=b'probe me')
    path = _write(tmp_path, data, 'song.bin')
    assert detect_format(path) == 'far'
    result = probe_file(path)
    assert result.supported and result.loader == 'FARSong'
    assert result.metadata == {'songname': 'probe me', 'n_channels': 16, 'n_orders': 2, 'n_patterns': 1}
    bad = bytearray(data)
    bad[44:47] = b'xxx'
    assert far_header_problem(bytes(bad)) == "bytes 44-46 are not CR LF EOF"
    with pytest.raises(NotImplementedError, match="Not a FAR module"):
        FARSong().load(_write(tmp_path, bytes(bad), 'bad.far'))


# v1.1.8 audit (#168) ---------------------------------------------------------------


def test_scale_volume_keeps_sample_volumes_in_steps_of_4(tmp_path) -> None:
    song = FARSong()
    song.load_sample_from_raw([0.5] * 40, 1)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 1, 0, 1, 'C-4', '703')
    song.scale_volume(0.5, sample=1)
    assert song.get_sample(1).volume == 32 and song.get_note(0, 0, 1).effect == '702'
    song.scale_volume(0.3, sample=1)                       # 9.6: stored as 8
    assert song.get_sample(1).volume == 8
    path = _write(tmp_path, b'')
    song.save(path)
    assert load_song(path).diff(song) == []

    shared = FARSong()
    shared.load_sample_from_raw([0.5] * 40, 1)
    shared.set_note(0, 0, 0, 1, 'C-4')
    shared.set_note(0, 1, 0, 1, 'C-4')                     # the sample plays on two channels
    shared.scale_volume(0.5, channel=0)
    assert shared.get_sample(1).volume == 64 and shared.get_note(0, 0, 0).volume == 8   # 32 of 64 is cell 7.5


def test_order_and_pattern_limits(tmp_path) -> None:
    song = FARSong()
    while len(song.patterns) < 254:
        song.add_pattern()
        song.set_sequence([0])
    with pytest.raises(ValueError, match="at most 254 patterns"):
        song.add_pattern()
    song.set_sequence([253] * 255)
    with pytest.raises(ValueError):
        song.set_sequence([0] * 256)
    path = _write(tmp_path, b'')
    song.save(path)
    back = load_song(path)
    assert back.pattern_seq == [253] * 255 and back.diff(song) == []


def test_loads_and_saves_agree(tmp_path) -> None:
    long_name = b'n' * 32                                  # OpenMPT reads 31 characters and a NUL
    data = _build(samples={0: _sample(long_name, bytes(16))})
    song = load_song(_write(tmp_path, data))
    assert song.get_sample(1).name == 'n' * 31
    song.set_sample_volume(1, 32)
    path = _write(tmp_path, b'', 'edited.far')
    song.save(path)
    assert load_song(path).diff(song) == []

    song = load_song(_write(tmp_path, _build(patterns={0: _pattern(64), 1: _pattern(64)}, orders=(0, 1)), 'two.far'))
    song.add_pattern()
    song.save(path)
    stored = Path(path).read_bytes()
    at = 98 + 256
    assert stored[at] == 3                                # the stored pattern count follows the edit

    song = FARSong()
    song.patterns[0].data[0][0].period, song.patterns[0].data[0][0].instrument_idx = 'C-4', 100
    with pytest.raises(ValueError, match="sample number 1-64"):
        song.save(path)


def test_damaged_sample_lengths_load_only_what_the_file_holds(tmp_path) -> None:
    data = bytearray(_build(samples={0: _sample(b'big', bytes(range(100)))}))
    at = len(data) - 100 - 48 + 32
    struct.pack_into('<I', data, at, 0x7FFFFFF0)
    song = load_song(_write(tmp_path, bytes(data)))
    assert len(song.get_sample(1).waveform) <= 100 and 'claims' in song.load_warnings[0]
    path = _write(tmp_path, b'', 'resaved.far')
    song.save(path)
    back = load_song(path)
    assert back.diff(song) == [] and back.load_warnings == []


def test_a_nul_inside_a_message_line_is_a_space() -> None:
    """The line goes on after the NUL, as players show it; an untouched save keeps the bytes."""
    from nodmod import load_song_from_bytes
    data = _build(message=b'  \x00TITLE'.ljust(132, b' ') + b'RENAISS\x00ANCE'.ljust(132, b'\x00'))
    song = load_song_from_bytes(data)
    assert song.message == '   TITLE\nRENAISS ANCE'
    assert song.to_bytes() == data
    song.message = song.message.replace('TITLE', 'NEW')
    assert load_song_from_bytes(song.to_bytes()).message == '   NEW\nRENAISS ANCE'
