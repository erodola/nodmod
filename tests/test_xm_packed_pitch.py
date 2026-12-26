"""Packed XM note bytes and the canonical empty effect and volume columns (#379)."""
import pickle

import pytest

from nodmod import XMSong, load_song_from_bytes


def _pattern_start(data: bytes | bytearray) -> int:
    header = 60 + int.from_bytes(data[60:64], 'little')
    return header + int.from_bytes(data[header:header + 4], 'little')


def _load(first: bytes) -> XMSong:
    song = XMSong()
    song.n_channels = 1
    data = bytearray(song.to_bytes())
    pos = _pattern_start(data)
    size = int.from_bytes(data[pos - 2:pos], 'little')
    assert data[pos] == 0x80
    data[pos:pos + 1] = first
    data[pos - 2:pos] = (size + len(first) - 1).to_bytes(2, 'little')
    loaded = load_song_from_bytes(data)
    assert isinstance(loaded, XMSong)
    return loaded


def _packed(song: XMSong) -> bytes:
    data = song.to_bytes()
    assert load_song_from_bytes(data).to_bytes() == data
    return data[_pattern_start(data):]


@pytest.mark.parametrize('value,text', [(49, 'C-5'), (177, 'C-5'), (225, 'off'), (128, ''), (255, '')])
def test_original_note_byte_survives_unrelated_edits(value, text) -> None:
    first = bytes([0x81, value])
    song = _load(first)
    assert _packed(song).startswith(first)
    assert song.patterns[0]._stored_cells() is not None
    copied = song.copy()
    assert copied.get_note_raw(0, 0, 0).period == text
    copied.set_effect(0, 0, 0, 'C20')
    copied.set_volume_column(0, 0, 0, 'volume', 0)
    copied.patterns[0].data[0][0].instrument_idx = 1
    copied.copy_row(0, 0, 0, 1)
    expected = bytes([0x9F, value, 1, 16, 12, 32]) if value >= 128 else bytes([value, 1, 16, 12, 32])
    assert _packed(copied).startswith(expected * 2)
    assert _packed(pickle.loads(pickle.dumps(copied))).startswith(expected * 2)
    assert _packed(song).startswith(first + b'\x80')
    copied.clear_note(0, 0, 0)
    assert _packed(copied).startswith(b'\x80' + expected)


def test_pitch_replacement_discards_the_packed_byte() -> None:
    song = _load(bytes([0x83, 177, 1]))
    edited = song.copy()
    edited.transpose(1)
    assert _packed(edited).startswith(bytes([0x83, 50, 1]))
    edited.transpose(-1)
    assert _packed(edited).startswith(bytes([0x83, 49, 1]))
    song.set_note(0, 0, 0, 1, 'C-5')
    assert _packed(song).startswith(bytes([0x83, 49, 1]))
    song = _load(bytes([0x81, 177]))
    song.patterns[0].data[0][0].period = 'C-5'
    assert _packed(song).startswith(bytes([0x81, 49]))
    song = _load(bytes([0x81, 128]))
    song.patterns[0].data[0][0].period = ''
    assert _packed(song).startswith(b'\x80')


def test_noop_transpose_preserves_the_packed_byte() -> None:
    first = bytes([0x81, 224])  # B-8 with the high bit set
    song = _load(first)
    song.transpose(0)
    song.transpose(1, out_of_range='clamp')
    assert _packed(song).startswith(first)


@pytest.mark.parametrize('first', [bytes([49, 1, 0, 0, 0]), bytes([0x9F, 49, 1, 0, 0, 0]),
                                   bytes([0x8B, 49, 1, 0]), bytes([0x93, 49, 1, 0])])
def test_empty_fields_match_omitted_fields(first) -> None:
    song = _load(first)
    assert not song.diff(_load(bytes([0x83, 49, 1])))
    assert not song.diff(load_song_from_bytes(song.to_bytes()))


def test_empty_fields_without_a_pitch_need_no_stored_cell() -> None:
    song = _load(bytes([0x9F, 0, 0, 0, 0, 0]))
    assert song.patterns[0]._stored_cells() == {}
    assert _packed(song).startswith(b'\x80')


def test_nonempty_zero_commands_and_parameters() -> None:
    song = _load(bytes([0x94, 16, 0x37]))
    note = song.get_note_raw(0, 0, 0)
    assert (note.vol_cmd, note.vol_val, note.effect) == ('v', 0, '037')
    song.set_effect(0, 0, 0, 'C00')
    assert _packed(song).startswith(bytes([0x8C, 16, 12]))
    song.set_effect(0, 0, 0, '000')
    assert song.get_note_raw(0, 0, 0).effect == ''
