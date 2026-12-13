"""MOD (not FLT8): order bytes of 128 and up, played or past the song length (#260)."""
from __future__ import annotations

import io

import pytest

from nodmod import MODSong

_SAMPLE = bytes(range(0, 128, 2)) * 4  # 256 bytes


def _pattern(k: int) -> bytes:
    """Pattern ``k``: a note on row 0 (pattern 0 also sets speed 31), and a break on row ``k % 64``,
    so it plays ``k % 64 + 1`` rows of 0.62 s (the played patterns show in the duration)."""
    block = bytearray(1024)
    block[0:4] = bytes([0x01, 0xAC, 0x1F, 31]) if k == 0 else bytes([0x01, 0xAC, 0x10, 0])
    at = (k % 64 * 4 + 1) * 4
    block[at:at + 4] = bytes([0, 0, 0x0D, 0])
    return bytes(block)


def _mod(song_length: int, orders: list[int], n_stored: int) -> bytes:
    """An M.K. module with the order bytes ``orders``, storing patterns ``0`` to ``n_stored - 1``."""
    data = bytearray(b'high orders'.ljust(20, b'\0'))
    data += b'smp'.ljust(22, b'\0') + (len(_SAMPLE) // 2).to_bytes(2, 'big') + bytes([0, 64, 0, 0, 0, 1])
    data += (b'\0' * 22 + bytes([0, 0, 0, 0, 0, 0, 0, 1])) * 30
    data += bytes([song_length, 127]) + bytes(orders).ljust(128, b'\0') + b'M.K.'
    data += b''.join(_pattern(k) for k in range(n_stored)) + _SAMPLE
    return bytes(data)


def _load(data: bytes) -> MODSong:
    song = MODSong()
    song.load(io.BytesIO(data))
    return song


def test_played_order_past_127_reads_the_stored_pattern_with_a_warning() -> None:
    # The file size fits patterns 0-130: the order byte 130 names a stored pattern, which is played.
    song = _load(_mod(3, [0, 130, 1], 131))
    assert len(song.patterns) == 131 and song.pattern_seq == [0, 130, 1]
    assert song.get_song_duration() == pytest.approx(3.72)  # openmpt123: 00:03.720
    assert bytes(song.samples[0].waveform) == _SAMPLE
    assert len(song.load_warnings) == 1 and '(130)' in song.load_warnings[0]
    assert 'remove_unused_patterns()' in song.load_warnings[0]
    with pytest.raises(OverflowError):
        song.to_bytes()
    song.remove_unused_patterns()  # pattern 130 becomes 2
    assert song.pattern_seq == [0, 2, 1]
    assert _load(song.to_bytes()).get_song_duration() == pytest.approx(3.72)


def test_stored_patterns_count_order_bytes_past_the_song_length() -> None:
    # The highest order byte is 131 (past the song length): the size fits 131 patterns (the played
    # orders) but not 132 (all of them), and bytes of 128 and up count only then: the file stores 0-1.
    song = _load(_mod(3, [0, 130, 1, 131], 131))
    assert len(song.patterns) == 2 and song.pattern_seq == [0, 130, 1]
    assert song.get_song_duration() == pytest.approx(1.86)  # openmpt123: 00:01.859
    assert any('skipped' in w for w in song.load_warnings)
    # When the size fits all 132, they are stored, and 130 is played.
    song = _load(_mod(3, [0, 130, 1, 131], 132))
    assert len(song.patterns) == 132 and song.get_song_duration() == pytest.approx(3.72)  # openmpt123: 3.720


def test_file_storing_256_patterns_only_tail_orders_name() -> None:
    # Orders past the song length are 0xFF and the file stores 256 patterns: the samples follow them.
    data = _mod(2, [0, 1] + [0xFF] * 126, 256)
    song = _load(data)
    assert len(song.patterns) == 128 and song.pattern_seq == [0, 1]
    assert bytes(song.samples[0].waveform) == _SAMPLE
    assert len(song.load_warnings) == 1 and '256 patterns' in song.load_warnings[0]
    assert song.get_song_duration() == pytest.approx(1.86)  # openmpt123: 00:01.859
    saved = song.to_bytes()
    assert list(saved[952:1080]) == [0, 1] + [0xFF] * 126
    back = _load(saved)
    assert len(back.patterns) == 2 and bytes(back.samples[0].waveform) == _SAMPLE and not back.load_warnings


@pytest.mark.parametrize('tail', [[3, 0xFF], [0xFF, 3], [3, 200, 2], [3] + [0xFF] * 125])
def test_hidden_orders_keep_order_bytes_past_127(tail: list[int]) -> None:
    # Pattern 3 is named only past the song length, next to order bytes naming no stored pattern.
    data = _mod(2, [0, 1] + tail, 4)
    song = _load(data)
    assert len(song.patterns) == 4 and not song.load_warnings
    assert song.get_song_duration() == pytest.approx(1.86)  # openmpt123: 00:01.859
    assert song.to_bytes() == data


def test_remove_unused_patterns_keeps_hidden_order_bytes_past_127() -> None:
    song = _load(_mod(2, [0, 2, 2, 0xFF, 0], 3))
    assert song.remove_unused_patterns() == {0: 0, 2: 1}
    saved = song.to_bytes()
    assert list(saved[952:958]) == [0, 1, 1, 0xFF, 0, 0] and len(_load(saved).patterns) == 2


@pytest.mark.parametrize('byte', [130, 0xFE, 0xFF])
def test_played_order_naming_no_stored_pattern_is_skipped_and_saved(byte: int) -> None:
    data = _mod(3, [0, byte, 1], 2)
    song = _load(data)
    assert song.pattern_seq == [0, byte, 1] and len(song.patterns) == 2
    assert len(song.load_warnings) == 1 and f'({byte}:' in song.load_warnings[0]
    if byte != 0xFF:  # (a played 0xFF: libxmp skips it, OpenMPT ends the song there)
        assert song.get_song_duration() == pytest.approx(1.86)  # openmpt123: 00:01.859
    assert song.to_bytes() == data


def test_save_stores_only_patterns_orders_below_128_name() -> None:
    # Orders 0, 130, 1, 2 with patterns 0-2; without the last order, pattern 2 is named by none:
    # the file stores patterns 0-1 (130 names none), so the samples are where players read them.
    song = _load(_mod(4, [0, 130, 1, 2], 3))
    song.remove_pattern(3)
    back = _load(song.to_bytes())
    assert len(back.patterns) == 2 and bytes(back.samples[0].waveform) == _SAMPLE


@pytest.mark.parametrize('tag', ['FLT8', 'EXO8'])
def test_flt8_save_stores_only_patterns_orders_below_64_name(tag: str) -> None:
    song = MODSong()
    song.set_n_channels(8)
    song.set_sample_pcm_i8(1, _SAMPLE)
    song.add_pattern()
    song.add_pattern()
    data = bytearray(song.to_bytes())
    data[1080:1084] = tag.encode('latin-1')
    data[950] = 4
    data[952:956] = bytes([0, 130, 2, 4])  # halves: patterns 0, 65, 1, 2
    song = _load(bytes(data))
    song.remove_pattern(3)
    back = _load(song.to_bytes())
    assert back.pattern_seq == [0, 65, 1] and len(back.patterns) == 2
    assert bytes(back.samples[0].waveform) == _SAMPLE
