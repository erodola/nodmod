"""The header data after an IT file's channel names (OpenMPT's mix-plugin chunks) is kept and saved back (#340)."""
from __future__ import annotations

import struct

import pytest

from nodmod import ITSong, MPTMSong, load_song_from_bytes

_FX00 = b'FX00' + struct.pack('<I', 12) + b'OMXD' + b'\x01\x02\x03\x04\x05\x06\x07\x08'


def _chfx(values: list[int]) -> bytes:
    return b'CHFX' + struct.pack('<I', 4 * len(values)) + struct.pack(f'<{len(values)}I', *values)


def _with_plugins(cls, plugins: bytes):
    """A song loaded from a file whose header holds ``plugins`` after the channel names."""
    song = cls()
    song.set_n_channels(4)
    for ch in range(4):
        song.set_note(0, ch, 0, 0, 'C-5')
    song._plugin_data = plugins      # as a load keeps it
    return load_song_from_bytes(song.to_bytes())


def _chfx_values(song) -> list[int]:
    data = song._plugin_data
    at = data.find(b'CHFX')
    size = struct.unpack_from('<I', data, at + 4)[0]
    return list(struct.unpack_from(f'<{size // 4}I', data, at + 8))


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_plugin_chunks_are_kept_and_saved_back(cls) -> None:
    plugins = _chfx([1, 0, 2, 0, 0, 0]) + _FX00
    song = _with_plugins(cls, plugins)
    assert not any('extra header data' in w for w in song.load_warnings), song.load_warnings
    assert song._plugin_data == plugins
    data = song.to_bytes()
    assert plugins in data
    assert load_song_from_bytes(data).to_bytes() == data     # untouched saves are byte-identical


def test_channel_plugins_follow_channel_edits() -> None:
    song = _with_plugins(ITSong, _chfx([1, 2, 3, 4, 5, 6]) + _FX00)
    song.swap_channels(0, 2)
    assert _chfx_values(song) == [3, 2, 1, 4, 5, 6]
    song.remove_channel(1)
    assert _chfx_values(song) == [3, 1, 4, 5, 6, 0]
    song.set_n_channels(2)                  # the dropped channel loses its plugin...
    assert _chfx_values(song) == [3, 1, 0, 5, 6, 0]
    song.set_n_channels(5)                  # ...and new channels get none
    assert _chfx_values(song) == [3, 1, 0, 0, 0, 0]
    assert song._plugin_data.endswith(_FX00)
    back = load_song_from_bytes(song.to_bytes())
    assert _chfx_values(back) == [3, 1, 0, 0, 0, 0]


def test_swap_past_the_chunk_and_data_that_is_not_chunks() -> None:
    song = _with_plugins(ITSong, _chfx([7, 8]))
    song.swap_channels(1, 3)                # channel 3 has no entry: it counts as none
    assert _chfx_values(song) == [7, 0]
    odd = b'not plugin chunks, but nonzero'
    song = _with_plugins(ITSong, odd)
    song.remove_channel(0)
    assert song._plugin_data == odd         # kept as it is
