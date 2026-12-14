"""MOD: FLT8 / EXO8 order bytes of 128 and up are read as halves, and save() never fails on a byte (#248)."""
from __future__ import annotations

import io

import pytest

from nodmod import MODSong


def _flt8_bytes(tag: str = 'FLT8', orders: tuple[int, ...] = (0, 130)) -> bytes:
    """The #248 repro: an empty 8-channel song tagged ``tag`` whose orders are the bytes ``orders``."""
    song = MODSong()
    song.set_n_channels(8)
    data = bytearray(song.to_bytes())
    data[1080:1084] = tag.encode('latin-1')
    data[950] = len(orders)
    data[952:952 + len(orders)] = bytes(orders)
    return bytes(data)


def _load(data: bytes) -> MODSong:
    song = MODSong()
    song.load(io.BytesIO(data))
    return song


@pytest.mark.parametrize('tag', ['FLT8', 'EXO8'])
def test_flt8_order_byte_past_127_is_a_half_and_saves(tag: str) -> None:
    data = _flt8_bytes(tag)
    song = _load(data)
    # Order bytes name 4-channel halves (pattern n is 2n), from 128 on too: 130 is pattern 65, which
    # the file does not store, so players skip that order.
    assert song.pattern_seq == [0, 65] and len(song.patterns) == 1
    assert len(song.load_warnings) == 1 and 'past the 64' in song.load_warnings[0]
    assert 'skipped' in song.load_warnings[0]
    assert song.get_song_duration() == pytest.approx(7.68)
    saved = song.to_bytes()
    assert saved == data
    assert _load(saved).pattern_seq == [0, 65]


def test_flt8_odd_order_byte_past_127() -> None:
    data = _flt8_bytes(orders=(0, 131, 0))
    song = _load(data)
    assert song.pattern_seq == [0, 65, 0]
    assert song.get_song_duration() == pytest.approx(2 * 7.68)
    assert song.to_bytes() == data                        # the odd byte saves back as it is (#272)
    song.pattern_seq[1] = 65                              # (the same orders)
    assert song.to_bytes() == data
    song.pattern_seq[0] = 65
    assert list(song.to_bytes()[952:955]) == [130, 130, 0]  # orders changed: as the halves, the even bytes


@pytest.mark.parametrize('orders', [(1, 0, 1), (0, 255, 0), (0, 129, 1), (1,) * 128])
def test_flt8_odd_order_bytes_save_back_and_play_as_the_even_byte(orders) -> None:
    # A 4-channel half 2n + 1 names pattern n, as 2n does; the bytes stay as they are in an untouched save (#272).
    data = _flt8_bytes(orders=orders)
    song = _load(data)
    even = _load(_flt8_bytes(orders=tuple(x & ~1 for x in orders)))
    assert song.pattern_seq == even.pattern_seq == [x // 2 for x in orders]
    assert song.get_song_duration() == pytest.approx(even.get_song_duration())
    assert song.to_bytes() == data
    assert _load(song.copy().to_bytes()).to_bytes() == data


def test_flt8_odd_order_bytes_past_the_song_length_save_back() -> None:
    data = bytearray(_flt8_bytes(orders=(0,)))
    data[953:956] = bytes([1, 129, 255])                  # hidden orders: never played
    song = _load(bytes(data))
    assert song.pattern_seq == [0]
    assert song.to_bytes() == data


def test_flt8_orders_edited_save_as_even_bytes() -> None:
    song = _load(_flt8_bytes(orders=(1, 1)))
    song.add_to_sequence(0)                               # the order table is the same: [0, 0, 0, ...]
    assert list(song.to_bytes()[950:956]) == [3, 127, 1, 1, 0, 0]
    song.duplicate_pattern(2)                             # a new order 3 plays a copy, pattern 1
    assert list(song.to_bytes()[950:957]) == [4, 127, 0, 0, 0, 2, 0]
    song = _load(_flt8_bytes(orders=(1, 1)))
    song.set_n_channels(12)                               # saved as 12CH: orders name whole patterns
    saved = song.to_bytes()
    assert saved[1080:1084] == b'12CH' and list(saved[950:955]) == [2, 127, 0, 0, 0]


def test_flt8_orders_past_the_song_length_give_no_warning() -> None:
    data = bytearray(_flt8_bytes(orders=(0,)))
    data[953] = 200                            # a hidden order: not played
    song = _load(bytes(data))
    assert song.load_warnings == [] and song.pattern_seq == [0]
    song.to_bytes()


def test_flt8_file_saved_with_more_than_64_patterns() -> None:
    # How nodmod saved a FLT8 song with more than 64 patterns before 1.2.3 (#234): order bytes up to 138,
    # and all 70 patterns stored. The file size fits them, so they are read, and save() refuses them.
    song = MODSong()
    song.set_n_channels(8)
    for _ in range(69):
        song.add_pattern()
    for p in range(70):
        song.set_note(p, p % 8, p % 64, 1, 'C-4')
    head = bytearray(song.to_bytes()[:1084])
    head[952:952 + 70] = bytes(2 * x for x in range(70))
    head[1080:1084] = b'FLT8'
    data = bytes(head) + b''.join(song._encode_pattern(p, True) for p in range(70))
    back = _load(data)
    assert len(back.patterns) == 70 and back.pattern_seq == list(range(70))
    song._magic = 'FLT8'
    assert back.diff(song) == []
    assert len(back.load_warnings) == 1 and 'stores 70 patterns' in back.load_warnings[0]
    with pytest.raises(OverflowError, match='up to 64'):
        back.to_bytes()


@pytest.mark.parametrize('order', [128, 200, -1])
def test_flt8_save_refuses_an_order_past_127(order: int) -> None:
    song = _load(_flt8_bytes(orders=(0,)))
    song.pattern_seq.append(127)
    assert song.to_bytes()[953] == 254
    song.pattern_seq[1] = order
    with pytest.raises(ValueError, match=f'Order 1 names pattern {order}, which cannot be saved: a FLT8 order'):
        song.to_bytes()


@pytest.mark.parametrize('order', [256, -1])
def test_mod_save_refuses_an_order_past_255(order: int) -> None:
    song = MODSong()
    song.pattern_seq.append(255)
    assert song.to_bytes()[953] == 255
    song.pattern_seq[1] = order
    with pytest.raises(ValueError, match='a MOD order holds 0-255'):
        song.to_bytes()
