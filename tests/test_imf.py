"""Imago Orpheus modules (#147): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

import struct
import warnings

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


# v1.1.9 audit (#179) ---------------------------------------------------------------------------


def _reloaded(tmp_path, song: IMFSong) -> IMFSong:
    path = tmp_path / 'reloaded.imf'
    song.save(str(path))
    return load_song(str(path))


def test_damaged_parts_save_with_their_real_lengths(tmp_path) -> None:
    # A 16-bit sample claiming 9 bytes, with 8 in the file: saving rewrites its length, so a sample added
    # after it is not shifted by a byte.
    header = bytearray(_sample(frames=4, flags=4)[:64])
    struct.pack_into('<I', header, 16, 9)
    song = load_song(_write(tmp_path, _build(instruments=[_instrument(samples=[bytes(header) + bytes(8)])])))
    song.load_sample_from_raw(1, [0.5] * 10, 1, name='two')
    again = _reloaded(tmp_path, song)
    assert len(again.get_instrument(1).samples) == 2 and not again.diff(song)
    # A pattern cut short by the end of the file: saving rewrites its length.
    data = _build(patterns=[_pattern({0: [_cell(0, 0x40, 1)]}, n_rows=4)[:-1]])
    song = load_song(_write(tmp_path, data))
    song.add_pattern()
    song.new_instrument('x')
    again = _reloaded(tmp_path, song)
    assert (len(again.patterns), len(again.instruments)) == (2, 1) and not again.diff(song)
    # An instrument claiming 5 samples, with 1 in the file: saving rewrites its count.
    inst = bytearray(_instrument(samples=[_sample()]))
    struct.pack_into('<H', inst, 378, 5)
    song = load_song(_write(tmp_path, _build(instruments=[bytes(inst)])))
    assert song.load_warnings
    song.new_instrument('two')
    again = _reloaded(tmp_path, song)
    assert [len(i.samples) for i in again.instruments] == [1, 0] and not again.diff(song)


@pytest.mark.parametrize("stored", [struct.pack('<2H', 4, 0), struct.pack('<2H', 7, 4097) + bytes(3)])
def test_patterns_of_0_or_more_than_4096_rows_are_not_played(tmp_path, stored) -> None:
    data = _build(orders=(0, 1, 2), patterns=[_pattern({}), stored, _pattern({}, n_rows=32)])
    song = load_song(_write(tmp_path, data))
    assert song.load_warnings and song.patterns[1].n_rows == 64        # a blank placeholder
    assert song.get_song_duration() == pytest.approx(96 * 6 * TICK)      # openmpt123: 11.519s
    assert len(list(song.iter_playback_rows())) == 96 and len(song.timestamp()) == 2
    song.get_effective_row_count(1)                                      # no IndexError
    assert _resaved(tmp_path, song) == data
    song.set_note(1, 0, 0, 0, '', '106')                                 # written into: an ordinary pattern
    assert song.get_song_duration() == pytest.approx((96 * 6 + 64 * 6) * TICK)
    assert not _reloaded(tmp_path, song).diff(song)


def test_a_pattern_of_4096_rows_is_played(tmp_path) -> None:
    song = load_song(_write(tmp_path, _build(patterns=[_pattern({}, n_rows=4096)])))
    assert song.get_song_duration() == pytest.approx(4096 * 6 * TICK)    # openmpt123: 8:11.520


def test_speed_0_plays_as_6(tmp_path) -> None:
    song = load_song(_write(tmp_path, _build(speed=0)))
    assert song.get_song_duration() == pytest.approx(64 * 6 * TICK)      # openmpt123: 7.680s
    song = load_song(_write(tmp_path, _build(speed=0, patterns=[_pattern({0: [_cell(0, effects=[(0x02, 0x80)])]})])))
    song._SLIDE_TEMPO_PER_TICK = False
    assert song.get_song_duration() == pytest.approx(64 * 6 * 2.5 / 128)


def test_add_channel_takes_a_positive_int() -> None:
    song = IMFSong()
    for count, error in ((0, ValueError), (-1, ValueError), (True, TypeError), (False, TypeError), (1.0, TypeError)):
        with pytest.raises(error):
            song.add_channel(count)
    assert song.n_channels == 8
    song.add_channel(2)
    assert song.n_channels == 10


@pytest.mark.parametrize("edit, args", [('remove_channel', (3,)), ('set_n_channels', (3,)),
                                        ('swap_channels', (2, 3)), ('swap_channels', (3, 2))])
def test_channel_edits_never_leave_a_disabled_channel_last(tmp_path, edit, args) -> None:
    song = load_song(_write(tmp_path, _build(statuses=(0, 0, 2, 0))))
    with pytest.raises(ValueError, match='disabled'):
        getattr(song, edit)(*args)
    assert song.n_channels == 4 and song.channel_status[:4] == [0, 0, 2, 0]
    song.remove_channel(1)                                               # the last channel stays: fine
    song.swap_channels(0, 1)
    assert song.channel_status[:3] == [2, 0, 0]
    assert not _reloaded(tmp_path, song).diff(song)


def test_skip_markers_survive_pattern_removal(tmp_path) -> None:
    jump = {0: [_cell(0, effects=[(0x1D, 0x02)])]}                       # T02: jump to order 2 (+++ counted)
    patterns = [_pattern({}), _pattern(jump), _pattern({}), _pattern({})]
    song = load_song(_write(tmp_path, _build(orders=(1, 0xFF, 2, 3), patterns=patterns)))
    assert song.order_list_raw == [1, 0xFF, 2, 3] and song.pattern_seq == [1, 2, 3]
    expected = (1 + 128) * 6 * TICK                                      # openmpt123: 15.479s
    assert song.get_song_duration() == pytest.approx(expected)
    assert song.remove_unused_patterns() == {1: 0, 2: 1, 3: 2}
    assert song.order_list_raw == [0, 0xFF, 1, 2]
    assert song.get_song_duration() == pytest.approx(expected)
    again = _reloaded(tmp_path, song)
    assert again.get_song_duration() == pytest.approx(expected) and not again.diff(song)
    without = load_song(_write(tmp_path, _build(orders=(0, 1, 2), patterns=patterns[1:]), 'without.imf'))
    assert without.diff(again)                                           # the +++ is a difference


def test_names_are_checked_when_set_and_warned_about_once_at_save(tmp_path) -> None:
    song = IMFSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, [0.25] * 10, 1)
    wav = str(tmp_path / 'a_long_file_name.wav')
    song.save_sample(inst, 1, wav)
    with pytest.raises(ValueError):
        song.load_sample(inst, wav, name='x' * 13)
    assert song.get_sample(inst, song.load_sample(inst, wav)).name == 'a_long_file_'   # the file name is cut
    with pytest.raises(ValueError):
        song.load_sample_from_raw(inst, [0.25], 1, name='x' * 13)
    with pytest.raises(TypeError):
        song.load_sample_from_raw(inst, [0.25], True)
    with pytest.raises(ValueError):
        song.set_songname('x' * 32)
    song.set_songname('x' * 31)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        song.set_channel_name(0, 'Ω')
        song.set_instrument_name(inst, 'Ω')
        song.set_sample_name(inst, 1, 'Ω')
        assert not caught                                                # nothing at edit time
        song.save(str(tmp_path / 'w.imf'))
    assert len(caught) == 3                                              # one each, at save


def test_resized_or_copied_placeholder_is_saved(tmp_path) -> None:
    data = _build(orders=(0, 1))                                         # pattern 1 is not in the file
    song = load_song(_write(tmp_path, data))
    song.resize_pattern(1, 32)
    again = _reloaded(tmp_path, song)
    assert again.patterns[1].n_rows == 32 and not again.diff(song)
    copied = IMFSong()
    copied.copy_pattern_from(load_song(_write(tmp_path, data)), 1)
    assert not _reloaded(tmp_path, copied).diff(copied)


def test_truncated_files(tmp_path) -> None:
    data = _build(orders=(0, 1), patterns=[_pattern({}), _pattern({})])
    song = load_song(_write(tmp_path, data[:576 + 256 + len(_pattern({}))]))
    assert song.load_warnings
    assert song.get_song_duration() == pytest.approx(64 * 6 * TICK)      # openmpt123: 7.680s
    song = load_song(_write(tmp_path, _build(instruments=[_instrument(name=b'cut')])[:-10]))
    assert song.load_warnings and song.get_instrument(1).name == ''     # OpenMPT reads nothing into it


def test_an_envelope_without_points_has_no_sustain_or_loop() -> None:
    song = IMFSong()
    inst = song.new_instrument()
    for kwargs in ({'sustain': 0}, {'loop': (0, 0)}):
        with pytest.raises(ValueError):
            song.set_volume_envelope(inst, [], enabled=False, **kwargs)
    song.set_volume_envelope(inst, [], enabled=False)


def test_sample_loop_off(tmp_path) -> None:
    song = IMFSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, [0.25] * 10, 1)
    song.set_sample_loop(inst, 1, 0, 0, 'forward')                      # an empty loop is no loop
    assert song.get_sample(inst, 1).loop_type == 0 and not _reloaded(tmp_path, song).diff(song)
    song.set_sample_loop(inst, 1, 2, 4, 'pingpong')
    again = _reloaded(tmp_path, song)
    again.set_sample_loop(inst, 1, 0, 0, 'none')
    header = _resaved(tmp_path, again)[-10 - 64:-10]                     # the last sample's header
    assert header[60:64] == b'IS10'
    assert header[48] & 0x03 == 0 and struct.unpack_from('<2I', header, 20) == (0, 0)


def test_channel_status(tmp_path) -> None:
    song = IMFSong()
    song.channel_status[0] = 3
    with pytest.raises(ValueError):
        song.save(str(tmp_path / 's.imf'))
    song.channel_status[0] = 2
    song.set_channel_enabled(0, False)                                   # a disabled channel stays disabled
    assert song.channel_status[0] == 2
    song.set_channel_enabled(0, True)
    assert song.channel_status[0] == 0


def test_xm_and_ult_parity() -> None:
    song = IMFSong()
    song.set_key_off(0, 0, 0, 5)
    assert song.patterns[0].data[0][0].effect == 'Q05'
    with pytest.raises(NotImplementedError):
        song.set_volume_column(0, 0, 0, 'volume', 10)
    src = IMFSong()
    for name in ('one', 'two'):
        inst = src.new_instrument(name)
        src.load_sample_from_raw(inst, [0.25] * 20, 1, name=name)
        src.load_sample_from_raw(inst, [0.5] * 20, 1)
    assert song.copy_instruments_from(src, [2, 1]) == {2: 1, 1: 2}
    assert [i.name for i in song.instruments] == ['two', 'one']
    assert song.copy_samples_from(src, 1, [2, 1], 1) == [3, 4]
    assert song.get_sample(1, 4).name == 'one'
    song.set_sample_loop(1, 1, 5, 10, 'pingpong')
    assert (song.get_sample_loop_type(1, 1), song.get_sample_loop_type(1, 2)) == ('pingpong', 'none')
    smp = song.get_sample(1, 2)
    smp.loop_type, smp.repeat_point, smp.repeat_len = 1, 15, 10          # runs past the end
    other = song.get_sample(1, 3)
    other.loop_type, other.repeat_point, other.repeat_len = 1, 30, 4     # starts past the end
    song.sanitize_samples()
    assert (smp.repeat_point, smp.repeat_len, smp.loop_type) == (15, 5, 1)
    assert (other.repeat_point, other.repeat_len, other.loop_type) == (0, 0, 0)
    song.validate_samples()
    with pytest.raises(ValueError):
        song.sanitize_samples(mode='strict')
