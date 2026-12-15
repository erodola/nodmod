"""#327: XM ``resize_pattern``, ``add_pattern``, ``clear_channel`` and ``remove_channel`` refuse bools and
non-ints with a TypeError, before anything changes; ints out of range keep their XM messages."""
from __future__ import annotations

import pytest

from nodmod import XMSong


def _song() -> XMSong:
    song = XMSong()
    song.add_pattern(16)
    song.set_note(1, 1, 0, 1, 'C-5')
    return song


@pytest.mark.parametrize("n_rows", [1.5, 32.0, True, False, '32', None])
def test_resize_pattern_refuses_non_int_row_counts(n_rows) -> None:
    song = _song()
    before = song.copy()
    with pytest.raises(TypeError, match=r"Invalid row count .* \(expected an int\)\."):
        song.resize_pattern(1, n_rows)
    assert song.patterns[song.pattern_seq[1]].n_rows == 16
    assert before.diff(song) == []


@pytest.mark.parametrize("n_rows", [1.5, True, '64'])
def test_add_pattern_refuses_non_int_row_counts(n_rows) -> None:
    song = _song()
    n_patterns, seq = len(song.patterns), list(song.pattern_seq)
    with pytest.raises(TypeError, match=r"Invalid row count .* \(expected an int\)\."):
        song.add_pattern(n_rows)
    assert (len(song.patterns), song.pattern_seq) == (n_patterns, seq)


@pytest.mark.parametrize("method", ['clear_channel', 'remove_channel'])
@pytest.mark.parametrize("channel", [True, False, 1.0, '1', None])
def test_channel_methods_refuse_non_int_channels(method, channel) -> None:
    song = _song()
    before = song.copy()
    with pytest.raises(TypeError, match=r"Invalid channel index .* \(expected an int\)\."):
        getattr(song, method)(channel)
    assert song.n_channels == before.n_channels
    assert before.diff(song) == []


def test_out_of_range_ints_keep_their_messages() -> None:
    song = _song()
    with pytest.raises(ValueError, match=r"Invalid row count 0 \(expected 1-256\)\."):
        song.resize_pattern(0, 0)
    with pytest.raises(ValueError, match=r"Invalid row count 257\. XM supports 1-256 rows\."):
        song.add_pattern(257)
    with pytest.raises(IndexError, match=r"Invalid channel index 99 \(expected 0-7\)\."):
        song.clear_channel(99)
    with pytest.raises(IndexError, match=r"Invalid channel index -1 \(expected 0-7\)\."):
        song.remove_channel(-1)


def test_numpy_ints_still_work() -> None:
    np = pytest.importorskip("numpy")
    song = _song()
    song.resize_pattern(1, np.int64(32))
    assert song.patterns[song.pattern_seq[1]].n_rows == 32
    song.clear_channel(np.int64(1))
    song.remove_channel(np.int64(1))
    assert song.n_channels == 7
