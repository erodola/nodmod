"""Detection takes the lengths an Oktalyzer or FAR header gives against the module's size, so a file
longer than the 64 KiB head it reads is told as probe_bytes and load tell it (#337)."""

from __future__ import annotations

import gzip
import io
import struct

import pytest

from nodmod import detect_format, detect_format_from_bytes, load_song, load_song_from_bytes, probe_bytes, probe_file


def _mod(size: int) -> bytes:
    """A 4-channel MOD of ``size`` bytes: one pattern, and one sample holding the rest."""
    sample = size - 2108
    assert sample % 2 == 0 and 0 < sample < 0x20000
    data = bytearray(b'long module'.ljust(20, b'\x00'))
    data += b'sample'.ljust(22, b'\x00') + struct.pack('>HBBHH', sample // 2, 0, 64, 0, 1)
    data += bytes(30 * 30)
    data += bytes([1, 0x7F]) + bytes(128) + b'M.K.'
    data += bytes([0x01, 0xAC, 0x10, 0x00]) + bytes(1020)
    data += bytes((i * 7) & 0xFF for i in range(sample))
    assert len(data) == size
    return bytes(data)


def _okt_titled(size: int = 100_000) -> bytes:
    return b'OKTASONG' + _mod(size)[8:]


def _far_titled(size: int = 65_800, header_length: int = 98, message_length: int = 0xFFFF) -> bytes:
    data = bytearray(_mod(size))
    data[:4] = b'FAR\xfe'
    data[44:47] = b'\r\n\x1a'
    struct.pack_into('<H', data, 47, header_length)
    struct.pack_into('<H', data, 96, message_length)
    return bytes(data)


def _everyone(data: bytes, tmp_path, name: str = 'song.mod') -> tuple:
    path = tmp_path / name
    path.write_bytes(data)
    return (detect_format(str(path)), detect_format(io.BytesIO(data)), detect_format_from_bytes(data),
            probe_file(str(path)).detected_format, probe_bytes(data).detected_format,
            type(load_song(str(path))).__name__, type(load_song_from_bytes(data)).__name__)


@pytest.mark.parametrize('make', [_okt_titled, lambda: _okt_titled(130_000), _far_titled,
                                  lambda: _far_titled(66_402)],
                         ids=['okt', 'okt 130 KB', 'far', 'far 2 bytes short'])
def test_mod_over_64_kib_titled_like_okt_or_far_is_a_mod_everywhere(make, tmp_path) -> None:
    data = make()
    assert len(data) > 1 << 16
    assert _everyone(data, tmp_path) == ('mod',) * 5 + ('MODSong',) * 2
    assert probe_file(io.BytesIO(data)).supported


def test_mod_titled_like_far_is_a_mod_in_a_container_too(tmp_path) -> None:
    blob = gzip.compress(_far_titled())
    assert _everyone(blob, tmp_path, 'song.mod.gz') == ('mod',) * 5 + ('MODSong',) * 2


def test_far_lengths_inside_the_file_still_detect_far() -> None:
    # The order list ends at byte 66,404 of a 66,404-byte file: a FAR header by its lengths.
    data = _far_titled(66_404)
    assert detect_format_from_bytes(data) == 'far'
    assert detect_format(io.BytesIO(data)) == 'far'
    assert detect_format_from_bytes(gzip.compress(data)) == 'far'


def test_okt_whose_channel_setup_lies_past_the_head_is_detected() -> None:
    # A first chunk of 100,000 bytes, then CMOD: found by reading the chunk headers.
    data = b'OKTASONG' + b'XXXX' + struct.pack('>I', 100_000) + bytes(100_000) \
        + b'CMOD' + struct.pack('>I', 8) + bytes(8)
    assert detect_format_from_bytes(data) == 'okt'
    assert detect_format(io.BytesIO(data)) == 'okt'


class _Pipe(io.RawIOBase):
    """A stream that cannot seek."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        return self._data.readinto(buffer)


@pytest.mark.parametrize('make', [_okt_titled, lambda: _okt_titled(130_000)], ids=['okt', 'okt 130 KB'])
def test_mod_titled_like_okt_is_a_mod_where_its_size_is_not_known(make, tmp_path) -> None:
    # In a container or a pipe, the chunks in the head must be Oktalyzer ones: the title's are not.
    data = make()
    packed = gzip.compress(data)
    assert _everyone(packed, tmp_path, 'song.mod.gz') == ('mod',) * 5 + ('MODSong',) * 2
    for blob, name in ((data, 'song.mod'), (packed, 'song.mod.gz')):
        assert detect_format(_Pipe(blob), filename=name) == 'mod'
        assert probe_file(_Pipe(blob), filename=name).detected_format == 'mod'
        assert type(load_song(_Pipe(blob), filename=name)).__name__ == 'MODSong'


def test_okt_whose_channel_setup_lies_past_the_head_of_a_container_is_detected() -> None:
    # Oktalyzer chunks up to the head's end: taken for Oktalyzer, its size unknown.
    data = b'OKTASONG' + b'SAMP' + struct.pack('>I', 100_000) + bytes(100_000) \
        + b'CMOD' + struct.pack('>I', 8) + bytes(8)
    assert detect_format_from_bytes(gzip.compress(data)) == 'okt'
    assert detect_format(_Pipe(data)) == 'okt'
    other = b'OKTASONG' + b'XXXX' + struct.pack('>I', 100_000) + bytes(100_000) \
        + b'CMOD' + struct.pack('>I', 8) + bytes(8)
    assert detect_format_from_bytes(other) == 'okt'                           # (its size known: CMOD found)
    assert detect_format_from_bytes(gzip.compress(other), filename='x') == 'okt'   # (damaged: no other claims it)
