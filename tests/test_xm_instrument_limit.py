"""XM songs hold at most 256 instruments, the count XM load accepts: adding past it is refused before the
song changes, and save refuses a list edited past it, so a save never writes a file load refuses."""
from __future__ import annotations

import io

import pytest

import nodmod
from nodmod import XMSong
from nodmod.types import Instrument

_RAW = bytes(range(16))


def _full_song():
    song = XMSong()
    for _ in range(XMSong.MAX_INSTRUMENTS):
        song.new_instrument('x')
    return song


def _source():
    src = XMSong()
    inst = src.new_instrument('lead')
    src.load_sample_from_raw(inst, _RAW, 1)
    return src


def test_new_instrument_stops_at_256_and_the_full_song_loads():
    song = _full_song()
    assert XMSong.MAX_INSTRUMENTS == 256
    with pytest.raises(ValueError, match='at most 256 instruments'):
        song.new_instrument('one too many')
    assert len(song.instruments) == 256 and song.n_instruments == 256
    assert len(nodmod.load_song_from_bytes(song.to_bytes()).instruments) == 256


@pytest.mark.parametrize('call', ['copy_instrument_from', 'copy_instruments_from', 'duplicate_instrument',
                                  'load_instrument'])
def test_every_adding_path_refuses_past_256_and_leaves_the_song_unchanged(call):
    song, src = _full_song(), _source()
    before = song.to_bytes()
    with pytest.raises(ValueError, match='at most 256 instruments'):
        if call == 'copy_instrument_from':
            song.copy_instrument_from(src, 1)
        elif call == 'copy_instruments_from':
            song.copy_instruments_from(src, [1])
        elif call == 'duplicate_instrument':
            song.duplicate_instrument(1)
        else:
            xi = io.BytesIO()
            src.save_instrument(1, xi)
            song.load_instrument(io.BytesIO(xi.getvalue()))
    assert len(song.instruments) == 256 and song.n_instruments == 256 and song.to_bytes() == before


def test_copy_instruments_from_is_all_or_nothing_at_the_limit():
    song, src = XMSong(), _source()
    for _ in range(XMSong.MAX_INSTRUMENTS - 1):
        song.new_instrument('x')
    with pytest.raises(ValueError, match='at most 256 instruments'):
        song.copy_instruments_from(src, [1, 1])
    assert len(song.instruments) == 255 and song.n_instruments == 255


def test_load_instrument_takes_instruments_past_128():
    song, src = XMSong(), _source()
    for _ in range(200):
        song.new_instrument('x')
    xi = io.BytesIO()
    src.save_instrument(1, xi)
    assert song.load_instrument(io.BytesIO(xi.getvalue())) == 201


def test_save_refuses_a_list_edited_past_256():
    song = _full_song()
    song.instruments.append(Instrument())
    with pytest.raises(ValueError, match='at most 256 instruments'):
        song.to_bytes()
