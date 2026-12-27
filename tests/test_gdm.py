"""General DigiMusic layout, cell, timing and sample regressions."""
from __future__ import annotations

import copy
import io
import pickle
import struct
from array import array

import pytest

from nodmod import GDMSong, decode_effect, load_song_from_bytes, probe_bytes


def _module(pattern: bytes = bytes(64), *, wide: bool = False) -> bytes:
    """Independent fixture with the sample table before the orders and private padding."""
    header = bytearray(157)
    header[:4] = b'GDM\xfe'
    header[4:10] = b'A\x00tail'
    header[36:42] = b'Player'
    header[68:77] = b'\r\n\x1aGMFS\x01\x00'
    header[81:113] = bytes([0, 15, 255, 7] + [255] * 28)
    header[113:118] = bytes([64, 6, 125, 3, 0])
    block = struct.pack('<H', len(pattern) + 2) + pattern
    struct.pack_into('<IBIBIIB', header, 118, 219, 0, 223, 0, 157, 223 + len(block), 0)
    pcm = bytes([0, 128, 255, 127, 0, 128, 255, 127])
    sample = bytearray(62)
    sample[:4] = b'Test'
    struct.pack_into('<IIIBHBB', sample, 45, len(pcm), 1, 5, 7 if wide else 5, 11200, 42, 255)
    return bytes(header + sample + b'\x00pad' + block + pcm + b'opaque')


def _read(data: bytes) -> GDMSong:
    song = load_song_from_bytes(data)
    assert isinstance(song, GDMSong)
    return song


@pytest.mark.parametrize("packet", ["40 6c 04 0c 05 00", "40 6c 04 4c 05 00"])
def test_volume_replaces_the_last_played_command(packet):
    song = _read(_module(bytes.fromhex(packet)))
    song.set_note(0, 0, 0, 1, 'C-4', volume=32)
    cell = _read(song.to_bytes()).get_note_raw(0, 0, 0)
    assert (cell.effect, cell.effect2) == ('C20', 'C04')


def test_independent_header_and_lazy_layout() -> None:
    raw = _module()
    result = probe_bytes(raw, filename='wrong.mod')
    assert result.supported and result.detected_format == 'gdm'
    assert result.metadata['n_channels'] == 2
    assert result.metadata['n_samples'] == result.metadata['n_patterns'] == result.metadata['n_orders'] == 1
    song = _read(raw)
    assert (song.songname, song.artist, song.channel_panning) == ('A', 'Player', [0, 15])
    sample = song.get_sample(1)
    assert sample.length == 8 and song.get_sample_rate(1) == 11200
    assert song.get_duration() == pytest.approx(7.68)
    assert song.to_bytes() == raw
    assert song.patterns[0]._stored_cells() is not None
    song.set_songname('Changed')
    song.add_pattern()
    song.set_note(1, 1, 63, 1, 'B-7', 'C40')
    edited = song.to_bytes()
    assert '_pending' in vars(sample)
    assert b'pad' in edited and edited.endswith(raw[-14:])
    assert edited[81:113] == raw[81:113]
    restored = _read(edited)
    assert restored.to_bytes() == edited
    assert restored.songname == 'Changed' and restored.pattern_seq == [0, 1]
    assert restored.get_note_raw(1, 63, 1).period == 'B-7'
    assert list(restored.get_sample_pcm(1)) == [-128, 0, 127, -1] * 2


def test_wide_sample_frame_units_and_replacement() -> None:
    raw = _module(wide=True)
    song = _read(raw)
    sample = song.get_sample(1)
    assert (sample.length, sample.repeat_point, sample.repeat_len) == (4, 1, 3)
    assert song.get_sample_pcm(1) == array('h', [0, -1] * 2)
    assert song.to_bytes() == raw
    song.set_sample_pcm(1, array('h', [-32768, 0, 32767, 1, -1]))
    song.set_sample_loop(1, 2, 3)
    song.set_sample_rate(1, 22050)
    song.set_sample_name(1, 'Wide')
    saved = song.to_bytes()
    assert struct.unpack_from('<III', saved, 157 + 45) == (10, 2, 6)
    assert saved.endswith(b'\x00\x00\x00\x80\xff\xff\x01\x80\xff\x7fopaque')
    assert _read(saved).diff(song) == []
    song.set_sample_pcm(1, array('b', [5, 6]))
    restored = _read(song.to_bytes())
    assert restored.get_sample_pcm(1) == array('b', [5, 6])
    assert restored.get_sample_loop_type(1) == 'none'


def test_raw_signed_waveform_bytes_use_the_sample_width() -> None:
    song = GDMSong()
    sample = song.get_sample(1)
    sample.is_16bit = True
    sample.waveform = b'\x00\x80\xff\x7f'
    assert _read(song.to_bytes()).get_sample_pcm(1) == array('h', [-32768, 32767])
    sample.waveform = b'\x80'
    with pytest.raises(ValueError, match='2 bytes'):
        song.to_bytes()


def test_four_slots_with_a_short_pattern_and_hidden_pitch_bit() -> None:
    raw = _module(bytes.fromhex('61 c1 01 2c 20 64 12 ae d2 cf 03 00'))
    song = _read(raw)
    note = song.get_note_raw(0, 0, 1)
    assert (note.period, note.instrument_idx) == ('C-4', 1)
    assert (note.effect, note.effect2, note.effect3, note.effect4) == ('C20', '412', 'ED2', 'F03')
    assert song.get_ticks_per_row(note) == 3 and song.get_duration() == pytest.approx(3.84)
    assert song.get_note_raw(0, 63, 1).is_empty()
    assert song.to_bytes() == raw
    song.set_effect(0, 1, 0, 'E11', column='effect3')
    edited = song.to_bytes()
    assert bytes.fromhex('61 c1 01 2c 20 64 12 ae 11 cf 03') in edited
    restored = _read(edited)
    assert restored.to_bytes() == edited
    view = next(c for c in restored.iter_cells() if c.row == 0 and c.channel == 1)
    assert (view.effect, view.effect2, view.effect3, view.effect4) == ('C20', '412', 'E11', 'F03')
    for duplicate in (copy.copy(restored), copy.deepcopy(restored), pickle.loads(pickle.dumps(restored))):
        duplicate.set_effect(0, 1, 0, 'V78', column='effect4')
        assert duplicate.get_bpm(duplicate.get_note_raw(0, 0, 1)) == 120
        assert restored.to_bytes() == edited


@pytest.mark.parametrize(('chain', 'columns', 'duration'), [
    ('6f 03 04 10', ('410', 'F03'), 7.68),
    ('2f 03 0c 10', ('F03', 'C10'), 3.84),
])
def test_chain_order_and_duplicate_slots_survive_note_edits(
        chain: str, columns: tuple[str, str], duration: float) -> None:
    packet = bytes.fromhex(chain)
    raw = _module(b'\x40' + packet + b'\x00')
    song = _read(raw)
    cell = song.get_note_raw(0, 0, 0)
    assert (cell.effect, cell.effect2) == columns
    assert song.get_duration() == pytest.approx(duration)
    assert song.to_bytes() == raw
    for duplicate in (copy.copy(song), copy.deepcopy(song), pickle.loads(pickle.dumps(song))):
        duplicate.set_note(0, 0, 0, 1, 'C-4')
        edited = duplicate.to_bytes()
        assert b'\x60\x41\x01' + packet + b'\x00' in edited
        restored = _read(edited)
        assert restored.get_duration() == pytest.approx(duration)
        assert restored.to_bytes() == edited
        assert restored.diff(duplicate) == []
    assert song.to_bytes() == raw


def test_repeated_slot_can_be_cleared_independently() -> None:
    song = _read(_module(bytes.fromhex('40 2f 03 0c 10 00')))
    song.set_effect(0, 0, 0, '')
    restored = _read(song.to_bytes())
    cell = restored.get_note_raw(0, 0, 0)
    assert (cell.effect, cell.effect2) == ('', 'C10')
    assert restored.get_duration() == pytest.approx(7.68)
    assert restored.diff(song) == []


def test_fifth_command_does_not_silently_displace_a_slot() -> None:
    raw = _module(bytes.fromhex('40 2f 03 2c 10 24 11 22 02 01 04 00'))
    with pytest.raises(ValueError, match='More than four'):
        _read(raw)


def test_named_helpers_protect_global_commands_and_keep_slot_numbers() -> None:
    song = GDMSong()
    song.set_speed(0, 0, 0, 3)
    song.set_volume(0, 0, 0, 44, if_occupied='second_column')
    with pytest.raises(ValueError, match='playing'):
        song.set_vibrato(0, 0, 0, 1, 2, if_occupied='second_column')
    assert song.set_tempo(0, 0, 0, 160, if_occupied='free_channel') == 1
    assert song.get_duration() == pytest.approx(3.0)
    song.set_note_rc(0, 1, 0, 1, 'C-5', 'C40', effect2='U80', effect3='J30')
    with pytest.raises(ValueError, match='global volume'):
        song.set_arpeggio(0, 0, 1, 4, 7, if_occupied='second_column')
    song.clear_channel_notes(0)
    restored = _read(song.to_bytes())
    assert restored.get_note_raw(0, 0, 0).effect == 'F03'
    assert restored.get_note_raw(0, 0, 0).effect2 == ''
    assert restored.get_note_raw(0, 1, 0).effect3 == 'J30'
    assert restored.get_note_raw(0, 1, 0).period == ''


def test_fine_volume_slide_recalled_from_another_slot() -> None:
    song = GDMSong()
    song.set_sample_pcm(1, bytes([10] * 64))
    song.set_sample_loop(1, 0, 64)
    song.set_sample_volume(1, 8)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_effect(0, 0, 1, 'EB4', column='effect2')
    song.set_effect(0, 0, 2, 'A00')
    event, = _read(song.to_bytes()).iter_note_events()
    assert event.end_reason == 'volume_zero'
    assert event.end_sec == pytest.approx(0.24)


def test_native_speed_literal_break_and_channel_32() -> None:
    song = GDMSong()
    song.set_n_channels(32)
    song.add_pattern()
    song.set_default_tempo(100)
    song.set_default_speed(3)
    song.set_default_channel_panning(31, 255)
    song.set_note(0, 31, 0, 255, 'B-7', 'C40', effect2='U80', effect4='D12')
    song.set_speed(1, 31, 18, 32)
    restored = _read(song.to_bytes())
    assert restored.get_default_channel_panning(31) == 248
    assert restored.get_note_raw(0, 0, 31).instrument_idx == 255
    assert restored.get_ticks_per_row('F20') == 32
    assert decode_effect('D12', 'gdm').value == 18
    assert restored.get_duration() == pytest.approx((3 + (64 - 18) * 32) * 2.5 / 100)
    restored.remove_channel(0)
    assert _read(restored.to_bytes()).get_note_raw(0, 0, 30).effect4 == 'D12'


def test_outside_channel_mask_advances_one_row_before_next_byte() -> None:
    # Channel 2 is inactive. The following 0C is another inactive mask, followed by two row ends.
    raw = _module(bytes.fromhex('40 0f 06 42 0c 00 00 40 0f 02 00'))
    song = _read(raw)
    assert song.get_note_raw(0, 4, 0).effect == 'F02'
    assert song.get_duration() == pytest.approx((4 * 6 + 60 * 2) * 0.02)
    assert song.to_bytes() == raw
    song.add_channel()
    # Activating a channel must not turn old mask bytes into an audible event.
    assert _read(song.to_bytes()).get_duration() == pytest.approx(song.get_duration())


@pytest.mark.parametrize('pos,bad', [
    (0, b'BAD!'), (71, b'BAD!'), (75, b'\x02'), (81, b'\xff'), (114, b'\x00'), (115, b'\x00'),
    (118, bytes(4)), (123, b'\xff' * 4), (132, bytes(4)), (136, b'\xff'), (157 + 45, b'\xff' * 4),
    (223, b'\x01\x00'), (223, b'\xff\xff'), (128, struct.pack('<I', 219)),
])
def test_bad_header_or_span_is_rejected_by_probe_and_loader(pos: int, bad: bytes) -> None:
    data = bytearray(_module())
    data[pos:pos + len(bad)] = bad
    assert not probe_bytes(data, filename='example.gdm').supported
    with pytest.raises(ValueError):
        GDMSong().load(io.BytesIO(data))


@pytest.mark.parametrize('block', [b'\x20\x41', b'\x40', b'\x40\x2f\x03', b'\x40\x2f\x03\x40'])
def test_partial_entries_do_not_read_into_the_sample(block: bytes) -> None:
    with pytest.raises(ValueError, match='Truncated GDM'):
        GDMSong().load(io.BytesIO(_module(block)))
