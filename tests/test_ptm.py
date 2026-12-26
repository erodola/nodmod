"""PolyTracker modules (#144): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

from pathlib import Path
import struct

import pytest

from nodmod import PTMSong, decode_effect, detect_format, format_named_effect, load_song, probe_file
from nodmod.ptmsong import ptm_header_problem

_SMP_PCM = 0x01


def _delta(values: bytes) -> bytes:
    out, last = bytearray(), 0
    for byte in values:
        out.append((byte - last) & 0xFF)
        last = byte
    return bytes(out)


def _sample_header(flags: int = 0, name: bytes = b'', filename: bytes = b'', volume: int = 64, c4speed: int = 8363,
                   length: int = 0, loop_start: int = 0, loop_end: int = 0, magic: bytes = b'PTMS') -> bytes:
    return (bytes([flags]) + filename.ljust(12, b'\x00') + bytes([volume]) + struct.pack('<H', c4speed) + bytes(2)
            + struct.pack('<4I', 0, length, loop_start, loop_end) + bytes(14) + name.ljust(28, b'\x00') + magic)


def _build(*, channels: int = 4, orders=(0,), patterns=(b'\x00' * 64,), samples=(), panning=None,
           name: bytes = b'song', n_orders: int | None = None) -> bytes:
    """A PTM file laid out as PolyTracker writes it: ``samples`` are ``(header, data)`` pairs."""
    samples = list(samples) or [(_sample_header(), b'')]
    header = bytearray(608)
    header[:28] = name.ljust(28, b'\x00')
    header[28], header[29], header[30] = 26, 0x03, 2
    struct.pack_into('<5H', header, 32, n_orders or len(orders), len(samples), len(patterns), channels, 0)
    header[44:48] = b'PTMF'
    header[64:96] = bytes(panning or [3, 12] * 16)
    header[96:96 + len(orders)] = bytes(orders)
    pos = 608 + 80 * len(samples)
    body = bytearray()
    for idx, pattern in enumerate(patterns):
        start = -(-pos // 16) * 16
        body += bytes(start - pos) + pattern
        struct.pack_into('<H', header, 352 + 2 * idx, start >> 4)
        pos = start + len(pattern)
    start = -(-pos // 16) * 16
    body += bytes(start - pos)
    headers = bytearray()
    for smp_header, data in samples:
        smp_header = bytearray(smp_header)
        struct.pack_into('<I', smp_header, 18, start)
        headers += smp_header
        start += len(data)
    return bytes(header) + bytes(headers) + bytes(body) + b''.join(data for _, data in samples)


def _row(*entries: bytes) -> bytes:
    return b''.join(entries) + b'\x00'


def _pattern(rows: dict[int, bytes]) -> bytes:
    return b''.join(rows.get(row, b'\x00') for row in range(64))


def _write(tmp_path, data: bytes, name: str = 'song.ptm') -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_new_song(tmp_path) -> None:
    song = PTMSong()
    assert (song.n_channels, len(song.samples), song.pattern_seq) == (4, 255, [0])
    assert (song.default_speed, song.default_tempo, song.initial_speed, song.initial_tempo) == (6, 125, 6, 125)
    assert song.file_extension == 'ptm' and song._tracker_text() == 'PolyTracker 2.03'
    assert [song.get_default_channel_panning(ch) for ch in range(4)] == [0x34, 0xC4, 0x34, 0xC4]
    path = _write(tmp_path, b'')
    song.save(path)
    assert ptm_header_problem(Path(path).read_bytes()) is None
    back = load_song(path)
    assert type(back) is PTMSong and back.diff(song) == [] and back.load_warnings == []


def test_load_cells_and_save_byte_for_byte(tmp_path) -> None:
    pattern = _pattern({
        0: _row(bytes([0xE0, 49, 1, 0x0F, 0x7D, 40]),       # C-4, sample 1, F7D, volume 40
                bytes([0x21, 254, 0])),                       # channel 1: note cut
        1: _row(bytes([0x42, 0x10, 0x30]),                    # channel 2: G30 (global volume)
                bytes([0x43, 0x18, 0x55]),                    # channel 3: command 0x18 (nothing)
                bytes([0x80 | 1, 90])),                       # channel 1: volume 90 (plays as 64)
        2: _row(bytes([0x20, 0, 2]),                          # a sample without a note
                bytes([0x25, 121, 3])),                       # channel 5 (past the 4 channels): ignored
    })
    data = _build(patterns=(pattern,), samples=[(_sample_header(_SMP_PCM, b'lead', b'LEAD.SMP', length=4),
                                                 _delta(b'\x01\x02\xfe\x00'))])
    path = _write(tmp_path, data)
    song = load_song(path)
    cells = song.patterns[0].data
    assert repr(cells[0][0]) == 'C-4 01 v40 F7D' and cells[1][0].period == 'off'
    assert (cells[2][1].effect, cells[3][1].effect, cells[1][1].volume) == ('G30', '', 64)
    assert (cells[0][2].period, cells[0][2].instrument_idx) == ('', 2)
    smp = song.get_sample(1)
    assert (smp.name, smp.filename, smp.c2spd, list(smp.waveform)) == ('lead', 'LEAD.SMP', 8363, [1, 2, -2, 0])
    out = _write(tmp_path, b'', 'out.ptm')
    song.save(out)
    assert Path(out).read_bytes() == data
    song.set_note(0, 0, 3, 1, 'D-4')                         # an edit re-encodes the pattern...
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == []
    raw = Path(out).read_bytes()
    assert bytes([0x43, 0x18, 0x55]) in raw and bytes([0x81, 90]) in raw   # ...keeping unchanged cells' bytes


def test_duplicate_entries_keep_the_last_cell_when_rewriting(tmp_path) -> None:
    first = bytes([0x20, 49, 1])
    last = bytes([0x80, 90])  # displayed as volume 64
    raw = _build(patterns=(_pattern({0: _row(first, last)}),))
    song = load_song(_write(tmp_path, raw))
    assert song.to_bytes() == raw and song.patterns[0]._stored_cells() is not None
    cell = song.patterns[0].data[0][0]
    assert cell.period == '' and cell.volume == 64
    assert song.to_bytes() == raw
    song.set_note(0, 0, 1, 1, 'D-4')
    expected = _pattern({0: _row(last), 1: _row(bytes([0x20, 51, 1]))})
    assert song.to_bytes() == _build(patterns=(expected,))
    cell.volume = -1
    assert song.to_bytes() == _build(patterns=(_pattern({1: _row(bytes([0x20, 51, 1]))}),))


def test_samples_16bit_and_loops(tmp_path) -> None:
    pcm16 = struct.pack('<4h', 1000, -1000, 32767, -32768)
    data = _build(samples=[
        (_sample_header(_SMP_PCM | 0x04, length=8, loop_start=2, loop_end=8), _delta(bytes(range(8)))),
        (_sample_header(_SMP_PCM | 0x04 | 0x08 | 0x10, length=8, loop_start=2, loop_end=8), _delta(pcm16)),
        (_sample_header(_SMP_PCM, length=4, loop_start=0, loop_end=4), _delta(b'\x00\x01\x02\x03')),
    ])
    song = load_song(_write(tmp_path, data))
    first, second, third = (song.get_sample(i) for i in (1, 2, 3))
    assert (first.repeat_point, first.repeat_len) == (2, 5)            # OpenMPT plays the stored end - 1
    assert song.get_sample_loop_type(1) == 'forward'
    assert second.is_16bit and list(second.waveform) == [1000, -1000, 32767, -32768]
    assert (second.repeat_point, second.repeat_len, song.get_sample_loop_type(2)) == (1, 2, 'pingpong')
    assert (third.repeat_len, song.get_sample_loop_type(3)) == (0, 'none')   # no loop flag
    song.set_sample_loop(3, 1, 3, 'pingpong')
    song.set_sample_loop(1, 0, 0)
    out = _write(tmp_path, b'', 'out.ptm')
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == []
    assert (back.get_sample(3).repeat_point, back.get_sample(3).repeat_len) == (1, 3)
    assert back.get_sample_loop_type(3) == 'pingpong' and back.get_sample_loop_type(1) == 'none'


def test_new_samples_round_trip(tmp_path) -> None:
    song = PTMSong()
    eight = song.load_sample_from_raw([0.5, -0.5, 0.25] * 20, 1, 22050, 'eight')
    sixteen = song.load_sample_from_raw(struct.pack('<3h', 1, -2, 300) * 10, 2, 44100, 'sixteen')
    song.set_sample_loop(sixteen, 3, 20)
    song.set_note(0, 0, 0, eight, 'C-4', '', 32)
    song.set_note(0, 1, 0, sixteen, 'B-9')
    out = _write(tmp_path, b'')
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == [] and back.get_sample(sixteen).is_16bit
    assert back.get_sample_rate(sixteen) == 44100
    with pytest.raises(ValueError, match="c2spd"):
        song.set_sample_rate(eight, 70000)


def test_orders_skip_end_and_unstored_patterns(tmp_path) -> None:
    data = _build(orders=(0, 0xFE, 1, 5, 0xFF, 1), n_orders=6, patterns=(b'\x00' * 64, b'\x00' * 64))
    song = load_song(_write(tmp_path, data))
    assert song.pattern_seq == [0, 1, 5] and len(song.patterns) == 6
    assert song.get_song_duration() == pytest.approx(2 * 64 * 6 * 2.5 / 125)   # pattern 5 is not stored
    out = _write(tmp_path, b'', 'out.ptm')
    song.save(out)
    assert Path(out).read_bytes() == data
    song.set_sequence([1, 0])
    song.save(out)
    back = load_song(out)
    assert back.pattern_seq == [1, 0] and struct.unpack_from('<H', Path(out).read_bytes(), 32)[0] == 2


def test_effects() -> None:
    table = {'1F3': ('fine_portamento_up', 3), '2E2': ('extra_fine_portamento_down', 2), '105': ('portamento_up', 5),
             'A3F': ('fine_volume_slide_up', 3), 'AF2': ('fine_volume_slide_down', 2), 'A30': ('volume_slide', 0x30),
             'E85': ('panning', 5), 'G40': ('global_volume', 64), 'H13': ('retrigger_volume_slide', 0x13),
             'I44': ('fine_vibrato', 0x44), 'J23': ('note_slide_up', 0x23), 'M11': ('note_slide_down_retrigger', 0x11),
             'N10': ('reverse_sample_offset', 0x10), 'D12': ('pattern_break', 12), 'F1F': ('speed', 31),
             'F20': ('tempo', 32), '800': (None, None), 'E15': (None, None)}
    for raw, (name, value) in table.items():
        info = decode_effect(raw, 'ptm')
        assert (info.name, info.value) == (name, value), raw
        if name:
            assert format_named_effect('ptm', name, value) == raw
    song = PTMSong()
    song.set_panning(0, 0, 0, 200)
    song.set_fine_volume_slide(0, 1, 0, -3)
    song.set_global_volume(0, 2, 0, 32)
    song.set_pattern_break(0, 3, 0, 12)
    assert [song.patterns[0].data[ch][0].effect for ch in range(4)] == ['E8C', 'AF3', 'G20', 'D12']
    with pytest.raises(ValueError, match="effect"):
        song.set_effect(0, 0, 1, 'O00')


def test_timing_and_starting_tempo(tmp_path) -> None:
    song = PTMSong()
    song.set_effect(0, 0, 4, 'E60')
    song.set_effect(0, 0, 9, 'E62')                 # rows 4-9 play three times
    song.set_effect(0, 1, 20, 'EE3')                # row 20 plays four times
    assert song.get_effective_row_count(0) == 64 + 12 + 3
    song.set_default_tempo(150)
    song.set_default_speed(3)
    assert (song.default_speed, song.default_tempo) == (3, 150)
    assert sorted(song.patterns[0].data[ch][0].effect for ch in range(4)) == ['', '', 'F03', 'F96']
    assert song.get_song_duration() == pytest.approx(79 * 3 * 2.5 / 150)
    with pytest.raises(NotImplementedError, match="no song tempo"):
        song.initial_tempo = 140
    # no restart position is stored: no restart calls, as in S3M (#170)
    assert not hasattr(song, 'set_restart_position') and not hasattr(song, 'get_restart_position')
    assert song.view().restart_position is None and 'restart_position' not in song.get_song_info()


def test_channels_and_panning(tmp_path) -> None:
    song = PTMSong()
    song.set_default_channel_panning(1, 0)
    song.add_channel(3)
    assert song.n_channels == 7 and all(p.n_channels == 7 for p in song.patterns)
    song.set_note(0, 6, 0, 0, 'C-5')
    song.swap_channels(0, 1)
    assert song.get_default_channel_panning(0) == 4
    song.remove_channel(2)
    assert song.n_channels == 6 and song.patterns[0].data[5][0].period == 'C-5'
    out = _write(tmp_path, b'')
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == [] and back.get_default_channel_panning(0) == 4
    with pytest.raises(ValueError, match="1-32"):
        song.set_n_channels(33)


def test_detection_and_probe(tmp_path) -> None:
    data = _build(channels=6, orders=(0, 0), name=b'probe me')
    path = _write(tmp_path, data, 'song.bin')
    assert detect_format(path) == 'ptm'
    result = probe_file(path)
    assert result.supported and result.loader == 'PTMSong'
    assert result.metadata == {'songname': 'probe me', 'n_samples': 1, 'n_channels': 6, 'n_orders': 2,
                               'n_patterns': 1}
    bad = bytearray(data)
    struct.pack_into('<H', bad, 38, 33)
    assert ptm_header_problem(bytes(bad)) == "33 channels (1-32)"
    bad_path = _write(tmp_path, bytes(bad), 'bad.ptm')
    assert not probe_file(bad_path).supported
    with pytest.raises(NotImplementedError, match="Not a PTM module"):
        PTMSong().load(bad_path)



# v1.1.8 audit (#168) ---------------------------------------------------------------


def test_a_jump_past_the_end_marker_plays_the_orders_there(tmp_path) -> None:
    """OpenMPT ends the song at an order 255, but a jump can still reach the orders after it (7.8 s, as openmpt123)."""
    jump = _pattern({0: _row(bytes([0x40, 0x0B, 0x02]))})                 # B02 on channel 0
    data = _build(orders=(0, 0xFF, 1), patterns=(jump, b'\x00' * 64))
    song = load_song(_write(tmp_path, data))
    assert song.get_song_duration() == pytest.approx(7.8, abs=0.01)


def test_damaged_sample_lengths_load_only_what_the_file_holds(tmp_path) -> None:
    header = bytearray(_sample_header(_SMP_PCM, b'big', length=100))
    data = bytearray(_build(samples=[(bytes(header), _delta(bytes(range(100))))]))
    struct.pack_into('<I', data, 608 + 22, 0x7FFFFFF0)                   # a length of 2 GiB
    song = load_song(_write(tmp_path, bytes(data)))
    assert len(song.get_sample(1).waveform) <= 100 and 'claims' in song.load_warnings[0]
    path = _write(tmp_path, b'', 'resaved.ptm')
    song.save(path)
    back = load_song(path)
    assert back.diff(song) == [] and back.load_warnings == []


def test_channel_edits(tmp_path) -> None:
    song = PTMSong()
    song.set_channel_enabled(2, False)
    song.remove_channel(0)
    assert sorted(song._muted_channels) == [1]                            # the mute stays on its channel

    # an entry for channel 3 in a 2-channel file is ignored; adding channels must not bring it back
    entry = bytes([0x20 | 3, 49, 1])
    song = load_song(_write(tmp_path, _build(channels=2, patterns=(_pattern({0: _row(entry)}),))))
    assert song.get_note(0, 0, 1).is_empty()
    song.add_channel(2)
    path = _write(tmp_path, b'', 'wider.ptm')
    song.save(path)
    assert load_song(path).diff(song) == []

    for bad in (lambda s: s.add_channel(True), lambda s: s.remove_channel(False),
                lambda s: s.set_sample_loop(1, False, 4),
                lambda s: s.set_note(0, 0, 0, 1, 'C-4', '', volume=True)):
        target = PTMSong()
        target.load_sample_from_raw([0.5] * 40, 1)
        with pytest.raises(TypeError):
            bad(target)


def test_an_empty_order_list_plays_nothing() -> None:
    song = PTMSong()
    song.set_sequence([])
    assert (song.get_song_duration(), song.timestamp(), list(song.iter_playback_rows())) == (0.0, [], [])


def test_names_warn_once_and_messages_name_ptm(tmp_path) -> None:
    import warnings
    song = PTMSong()
    song.songname = 'caf€'
    song.load_sample_from_raw([0.5] * 40, 1)
    song.set_sample_name(1, 'x€')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        song.save(_write(tmp_path, b''))
    assert len(caught) == 2
    with pytest.raises(ValueError, match="PTM fine volume slides go down by at most 14 \\(AFF"):
        song.set_fine_volume_slide(0, 0, 0, -15)
