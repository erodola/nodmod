"""The starting tempo goes on the first pattern played, past leading orders players skip (#269).

ULT, DIGI and PTM files whose first order names a pattern the file does not store (a placeholder,
skipped), and MODs whose first order byte is 128 or more naming no stored pattern. Durations are
``openmpt123 --info --subsong 0`` ones of the saved files.
"""
from __future__ import annotations

import io

import pytest

from nodmod import MODSong, load_song_from_bytes

from . import test_digi, test_ptm, test_ult
from .test_mod_high_order_bytes import _load, _mod


def _empty_mod(orders: list[int]) -> bytes:
    """An M.K. module storing one empty pattern (the #269 reproducer)."""
    out = bytearray(1084 + 64 * 4 * 4)
    out[:4], out[950], out[951], out[1080:1084] = b'TEST', len(orders), 127, b'M.K.'
    out[952:952 + len(orders)] = bytes(orders)
    return bytes(out)


def _digi(orders: list[int]) -> bytes:
    data = bytearray(test_digi._song().to_bytes())   # 2 patterns
    data[47] = len(orders) - 1
    data[48:48 + len(orders)] = bytes(orders)
    return bytes(data)


_LEADING_SKIPPED = {
    'ult': (lambda: test_ult._build(orders=(3, 0)), 7.68, 6.40),   # openmpt123: 00:06.399
    'digi': (lambda: _digi([9, 0, 1]), 10.32, 8.60),             # openmpt123: 00:08.599
    'ptm': (lambda: test_ptm._build(orders=(5, 0)), 7.68, 6.40),   # openmpt123: 00:06.399
    'mod_200': (lambda: _empty_mod([200, 0]), 7.68, 6.40),         # openmpt123: 00:06.399
    'mod_fe': (lambda: _empty_mod([0xFE, 0]), 7.68, 6.40),
    'mod_ff': (lambda: _empty_mod([0xFF, 0]), 7.68, 6.40),         # a song starts at its first pattern
}


@pytest.mark.parametrize('case', sorted(_LEADING_SKIPPED))
def test_scale_tempo_skips_leading_skipped_orders(case: str) -> None:
    build, before, after = _LEADING_SKIPPED[case]
    song = load_song_from_bytes(build())
    assert song.get_song_duration() == pytest.approx(before)
    assert song.scale_tempo(1.2) == []
    assert song.get_song_duration() == pytest.approx(after)   # was 12.80 (DIGI 15.00), or IndexError in MOD
    assert load_song_from_bytes(song.to_bytes()).get_song_duration() == pytest.approx(after)


@pytest.mark.parametrize('case', sorted(_LEADING_SKIPPED))
def test_set_default_tempo_skips_leading_skipped_orders(case: str) -> None:
    build, _, after = _LEADING_SKIPPED[case]
    song = load_song_from_bytes(build())
    song.set_default_tempo(150)
    assert song.default_tempo == 150 and song.get_song_duration() == pytest.approx(after)
    song.set_default_speed(3)
    assert song.default_speed == 3


def test_starting_tempo_of_a_song_playing_no_pattern() -> None:
    song = load_song_from_bytes(_mod(1, [200], 1))   # its one order names no stored pattern
    assert song.get_song_duration() == 0
    assert song.scale_tempo(1.2) == []
    with pytest.raises(ValueError, match='plays no pattern'):
        song.set_default_tempo(150)


@pytest.mark.parametrize('tail', [[2, 130], [130, 2]])
def test_flt8_keeps_order_bytes_past_127_next_to_hidden_patterns(tail: list[int]) -> None:
    # FLT8 orders name 4-channel halves (pattern n is 2n): orders past the song length name hidden
    # pattern 1 and, as byte 130, pattern 65, which no FLT8 file stores. Both are kept and saved back,
    # so the file still stores pattern 1 (it saved 1 pattern and all-zero orders).
    data = bytearray(_mod(1, [0] + tail, 4))
    data[1080:1084] = b'FLT8'
    song = MODSong()
    song.load(io.BytesIO(bytes(data)))
    assert len(song.patterns) == 2 and list(song._order_tail[:2]) == [x // 2 for x in tail]
    assert song.to_bytes() == data
    assert len(_load(song.to_bytes()).patterns) == 2
