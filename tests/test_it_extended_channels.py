"""IT files OpenMPT saved with more than 64 channels (up to 127) load and save with their channels (#340)."""
from __future__ import annotations

import struct
import warnings

import pytest

from nodmod import ITSong, load_song_from_bytes


def _entry(code: bytes, payload: bytes) -> bytes:
    return code + struct.pack('<H', len(payload)) + payload


def _one_note_file(channel_byte: int, tail: bytes = b'') -> bytes:
    """An IT file whose one note is on the channel ``channel_byte`` names (0x81 for channel 1)."""
    song = ITSong()
    song.set_n_channels(1)                         # (no channel names are stored)
    song.load_sample_from_raw([0.5, -0.5] * 50, 1, name='sq')
    song.set_note(0, 0, 0, 1, 'C-5')
    data = bytearray(song.to_bytes())
    n_orders, n_ins, n_smp = struct.unpack_from('<HHH', data, 0x20)
    ptr = struct.unpack_from('<I', data, 0xC0 + n_orders + 4 * (n_ins + n_smp))[0]
    assert data[ptr + 8] == 0x81
    data[ptr + 8] = channel_byte
    return bytes(data) + tail


def test_channel_bytes_past_64_name_their_own_channels() -> None:
    data = _one_note_file(0x80 | 66)
    song = load_song_from_bytes(data)
    assert song.n_channels == 66 and song.MAX_CHANNELS == 127
    assert song.get_note(0, 0, 65).period == 'C-5' and song.get_note(0, 0, 1).period == ''
    assert song.to_bytes() == data                 # saved as loaded, with the 7-bit channel byte
    song.set_n_channels(127)                       # up to 127 channels now
    with pytest.raises(ValueError, match='1-127'):
        song.set_n_channels(128)
    song.set_note(0, 70, 3, 1, 'D-5')
    song.set_n_channels(71)
    back = load_song_from_bytes(song.to_bytes())
    assert back.n_channels == 71 and back.get_note(0, 3, 70).period == 'D-5'


def test_plain_it_songs_keep_64_channels() -> None:
    song = load_song_from_bytes(_one_note_file(0x81))
    assert song.MAX_CHANNELS == 64
    with pytest.raises(ValueError, match='1-64'):
        song.set_n_channels(65)
    with pytest.raises(ValueError, match='1-64'):
        ITSong().set_n_channels(65)


def test_stored_count_and_channel_settings_past_64() -> None:
    settings = bytes([10, 20, 0xFF, 0xFF, 30, 40])      # channels 65-67; 0xFF keeps the defaults
    tail = b'STPM' + _entry(b'...C', struct.pack('<H', 100)) + _entry(b'SnhC', settings)
    data = _one_note_file(0x81, tail)
    song = load_song_from_bytes(data)
    assert song.n_channels == 100 and len(song.channel_panning) == 127
    assert (song.channel_panning[64], song.channel_volume[64]) == (10, 20)
    assert (song.channel_panning[65], song.channel_volume[65]) == (32, 64)
    assert (song.channel_panning[66], song.channel_volume[66]) == (30, 40)
    assert song.to_bytes() == data                 # unchanged settings are saved as stored
    song.channel_panning[65] = 50
    back = load_song_from_bytes(song.to_bytes())
    assert back.channel_panning[64:67] == [10, 50, 30] and back.n_channels == 100
    back.set_n_channels(64)                        # no channel past 64 is left: the entry goes
    again = back.to_bytes()
    assert b'SnhC' not in again and load_song_from_bytes(again).n_channels == 64


def test_stored_count_past_64_without_channel_settings() -> None:
    data = _one_note_file(0x81, b'STPM' + _entry(b'...C', struct.pack('<H', 80)))
    song = load_song_from_bytes(data)
    assert song.n_channels == 80
    assert song.to_bytes() == data                 # no ChnS entry added for default settings
    song.set_default_channel_volume(79, 10)
    back = load_song_from_bytes(song.to_bytes())
    assert back.channel_volume[79] == 10 and back.channel_volume[78] == 64 and back.n_channels == 80


def test_channel_settings_past_64_without_extension_data_warn_at_save() -> None:
    song = load_song_from_bytes(_one_note_file(0x80 | 66))   # no extension data
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        song.to_bytes()                            # default settings: nothing is lost
    song.set_default_channel_volume(65, 10)
    song.set_default_channel_panning(64, 0)
    with pytest.warns(UserWarning, match=r'Channels 65, 66 panning and volume are not saved'):
        data = song.to_bytes()
    back = load_song_from_bytes(data)
    assert back.n_channels == 66 and back.channel_volume[65] == 64
