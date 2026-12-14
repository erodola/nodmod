"""MOD: a file stores pattern 0 at least, so save() refuses a song with no patterns; messages about a song with no
patterns say so, not "patterns 0--1", in every format (#303)."""
from __future__ import annotations

import pytest

import nodmod
from nodmod import MODSong, SFXSong

from .test_mod_flt8_limit_and_song_length import _flt8


@pytest.mark.parametrize("flt8, order", [(False, 130), (True, 70)])
def test_a_mod_song_with_no_patterns_is_refused(flt8: bool, order: int) -> None:
    song = _flt8() if flt8 else MODSong()
    song.remove_all_patterns(sequence_only=False)
    song.pattern_seq = [order]                       # an order naming no stored pattern
    song.set_sample_pcm(1, bytes([10, 20, 30, 40] * 512))
    with pytest.raises(ValueError, match="A MOD song needs at least one pattern"):
        song.to_bytes()


def test_messages_about_a_song_with_no_patterns() -> None:
    sfx = SFXSong()
    sfx.remove_all_patterns(sequence_only=False)
    sfx.pattern_seq = [3]
    with pytest.raises(ValueError, match=r"Order 0 names pattern 3, which the song does not have \(the song has no "
                                         r"patterns\)"):
        sfx.to_bytes()
    song = MODSong()
    song.remove_all_patterns(sequence_only=False)
    song.pattern_seq = [0]
    with pytest.raises(IndexError, match=r"Order 0 names pattern 0, which the song does not have \(the song has no "
                                         r"patterns\), so the order plays no rows"):
        song.get_note(0, 0, 0)
    with pytest.raises(IndexError, match=r"Invalid pattern index 0 \(the song has no patterns\)"):
        song.add_to_sequence(0)
    with pytest.raises(IndexError, match=r"Invalid pattern index 0 \(the song has no patterns\)"):
        song.set_sequence([0])
    song.pattern_seq = [3]
    with pytest.raises(ValueError, match=r"the song has no patterns"):
        song._check_orders_name_patterns()
    for text in (str(e) for e in _messages(song)):
        assert "0--1" not in text


def _messages(song: MODSong) -> list[Exception]:
    out: list[Exception] = []
    for call in (lambda: song.to_bytes(), lambda: song.get_note(0, 0, 0), lambda: song.add_to_sequence(0),
                 lambda: song._check_orders_name_patterns()):
        try:
            call()
        except (ValueError, IndexError) as exc:
            out.append(exc)
    return out


def test_wording_with_patterns_is_unchanged() -> None:
    song = MODSong()
    song.pattern_seq = [0, 5, 0]
    with pytest.raises(ValueError, match=r"Order 1 names pattern 5, which the song does not have \(patterns 0-0\)"):
        song.to_bytes()
    with pytest.raises(IndexError, match=r"Invalid pattern index 5 \(expected 0-0\)"):
        song.add_to_sequence(5)



@pytest.mark.parametrize("cls_name, call", [("AMSSong", "get_pattern_name"), ("MDLSong", "get_pattern_name"),
                                            ("MPTMSong", "get_pattern_time_signature")])
def test_pattern_calls_of_other_formats_with_no_patterns(cls_name: str, call: str) -> None:
    song = getattr(nodmod, cls_name)()
    song.remove_all_patterns(sequence_only=False)
    with pytest.raises(IndexError, match=r"Invalid pattern (index )?0 \(the song has no patterns\)"):
        getattr(song, call)(0)


_ALL_CLASSES = sorted((getattr(nodmod, n) for n in nodmod.__all__ if n.endswith('Song') and n != 'Song'),
                      key=lambda c: c.__name__)


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=lambda c: c.__name__)
def test_copy_pattern_from_a_song_with_no_patterns_says_so(cls) -> None:
    full, empty = cls(), cls()
    empty.remove_all_patterns(sequence_only=False)
    with pytest.raises(IndexError, match=r"Invalid source pattern index 0 \(the source song has no patterns\)"):
        full.copy_pattern_from(empty, 0)


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=lambda c: c.__name__)
def test_order_calls_on_an_empty_order_list_say_so(cls) -> None:
    song = cls()
    song.pattern_seq = []
    for call in (lambda: song.remove_pattern(0), lambda: song.duplicate_pattern(0), lambda: song.get_note(0, 0, 0)):
        with pytest.raises(IndexError, match=r"Invalid sequence index 0 \(the order list is empty\)"):
            call()
    full = cls()
    with pytest.raises(IndexError, match=r"Invalid sequence index 99 \(expected 0-"):
        full.remove_pattern(99)
