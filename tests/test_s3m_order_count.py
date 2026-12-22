"""S3M: an edited order list keeps a length that tells the same tracker (#218)."""
from __future__ import annotations

import pytest

from nodmod import S3MSong, load_song_from_bytes


def _loaded(n_orders: int, **header: int) -> S3MSong:
    song = S3MSong()
    song.add_pattern()
    song.order_list_raw = [0, 1] + [255] * (n_orders - 2)
    song.pattern_seq = [0, 1]
    song.default_panning = [0x27] * 32
    fields = dict(tracker_version=0x1320, flags=0, special=0, ultra_click_removal=0, default_pan_flag=252)
    for name, value in {**fields, **header}.items():
        setattr(song, name, value)
    data = song.to_bytes()
    assert data[0x20] == n_orders
    song = load_song_from_bytes(data)
    assert song.to_bytes() == data and song.pattern_seq == [0, 1]
    return song


@pytest.mark.parametrize('n_orders, length, saved', [
    (16, 5, 16), (16, 15, 16), (16, 16, 32), (32, 4, 16), (6, 3, 4), (6, 14, 18), (6, 15, 18), (7, 3, 5), (7, 15, 17),
    (16, 255, 256), (6, 252, 254),
])
def test_edited_order_lists_keep_telling_the_tracker(n_orders: int, length: int, saved: int) -> None:
    song = _loaded(n_orders)
    song.set_sequence([0, 1] * (length // 2) + [1] * (length % 2))
    data = song.to_bytes()
    back = load_song_from_bytes(data)
    assert data[0x20] + 256 * data[0x21] == saved
    assert back.order_list_raw == song.pattern_seq + [255] * (saved - length)
    assert back.pattern_seq == song.pattern_seq and len(song.pattern_seq) == length
    assert back.get_song_duration() == song.get_song_duration()


@pytest.mark.parametrize('header', [dict(ultra_click_removal=16), dict(tracker_version=0x1301), dict(flags=8),
                                    dict(default_pan_flag=0)])
def test_other_headers_tell_the_tracker_whatever_the_count(header: dict) -> None:
    song = _loaded(16, **header)
    song.add_to_sequence(0)
    assert song.to_bytes()[0x20] == 17


def test_untouched_lists_without_an_end_marker_are_saved_as_stored() -> None:
    data = bytearray(_loaded(16).to_bytes())
    data[0x60:0x70] = bytes([0, 1] * 8)
    song = load_song_from_bytes(bytes(data))
    assert song.to_bytes() == data and song.order_count == 16          # (no end marker added: the same tracker)
    song.add_to_sequence(0)
    edited = song.to_bytes()
    assert edited[0x20] == 32 and edited[0x60 + 17] == 255             # (an edited list gets one)
    assert load_song_from_bytes(edited).get_song_duration() == song.get_song_duration()
