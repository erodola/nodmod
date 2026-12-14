"""Clear errors for orders that are not ints, and messages for songs with no instruments or samples
(#311, #305)."""
from __future__ import annotations

import pytest

import nodmod
from nodmod import IMFSong, ITSong, XMSong

_ALL_CLASSES = sorted((getattr(nodmod, n) for n in nodmod.__all__ if n.endswith('Song') and n != 'Song'),
                      key=lambda c: c.__name__)


@pytest.mark.parametrize("bad", [True, False, 1.5, 'x', None], ids=repr)
@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=lambda c: c.__name__)
def test_saving_an_order_that_is_not_an_int_raises_a_clear_error(cls, bad) -> None:
    song = cls()
    seq = list(song.pattern_seq) or [0]
    song.pattern_seq = seq + [bad]
    with pytest.raises(TypeError) as info:
        song.to_bytes()
    assert repr(bad) in str(info.value)
    assert info.type is TypeError   # every format, DBM, MPTM and MED too (#314)


def test_a_numpy_int_order_still_saves() -> None:
    np = pytest.importorskip('numpy')
    xm = XMSong()
    xm.pattern_seq = [np.int64(0)]
    assert nodmod.load_song_from_bytes(xm.to_bytes()).pattern_seq == [0]


def test_xm_restart_position_on_an_empty_order_list_says_so() -> None:
    xm = XMSong()
    xm.remove_all_patterns(sequence_only=True)
    with pytest.raises(IndexError, match=r"Invalid song restart position 0 \(the order list is empty\)"):
        xm.set_song_restart(0)


@pytest.mark.parametrize("cls", [c for c in _ALL_CLASSES if c.__name__ in ('AMSSong', 'DBMSong', 'IMFSong', 'MDLSong')],
                         ids=lambda c: c.__name__)
def test_instrument_index_on_a_song_without_instruments_says_so(cls) -> None:
    song = cls()
    while song.instruments:
        song.instruments.pop()
    with pytest.raises(IndexError, match=r"\(the song has no instruments\)"):
        song.get_instrument(1)


def test_it_sample_index_on_a_song_without_samples_says_so() -> None:
    with pytest.raises(IndexError, match=r"Invalid sample index 1 \(the song has no samples\)"):
        ITSong().set_sample_pcm(1, b'x')


def test_it_sample_index_in_range_still_names_the_range() -> None:
    it = ITSong()
    it.new_sample()
    with pytest.raises(IndexError, match=r"Invalid sample index 2 \(expected 1-1\)"):
        it.set_sample_pcm(2, b'x')


def test_imf_stored_order_out_of_range_says_what_entries_hold() -> None:
    imf = IMFSong()
    imf.order_list_raw = [0, 300]
    imf.pattern_seq = [0, 300]
    with pytest.raises(ValueError):
        imf.to_bytes()


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=lambda c: c.__name__)
def test_numpy_int_orders_save_in_every_format(cls) -> None:
    np = pytest.importorskip('numpy')
    song = cls()
    if not song.pattern_seq:
        pytest.skip("this format's new song has no orders")
    song.pattern_seq = [np.int64(p) for p in song.pattern_seq]
    assert nodmod.load_song_from_bytes(song.to_bytes()).pattern_seq == [int(p) for p in song.pattern_seq]
