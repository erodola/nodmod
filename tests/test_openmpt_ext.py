"""OpenMPT's extension data after the samples of IT and XM files is kept (#112)."""
from __future__ import annotations

import struct
import warnings
from pathlib import Path

import pytest

from nodmod import ITSong, XMSong, load_song, load_song_from_bytes
from .test_helpers import assert_true


def _entry(code: bytes, payload: bytes) -> bytes:
    return code + struct.pack('<H', len(payload)) + payload


def _stpm(channels: int) -> bytes:
    return b'STPM' + _entry(b'.BPR', struct.pack('<I', 4)) + _entry(b'...C', struct.pack('<H', channels)) \
        + _entry(b'AUTH', b'someone')


def _xtpm(n_instruments: int) -> bytes:
    return b'XTPM' + struct.pack('<4sH', b'..VD', 1) + bytes(range(1, n_instruments + 1))


def _it_song() -> ITSong:
    song = ITSong()
    song.load_sample_from_raw([0.5, -0.5] * 50, 1, name='sq')
    song.new_instrument('lead', sample_idx=1)
    song.new_instrument('pad', sample_idx=1)
    song.set_note(0, 0, 0, 1, 'C-5')
    return song


def _xm_song() -> XMSong:
    song = XMSong()
    song.new_instrument('lead')
    song.load_sample_from_raw(1, [0.5, -0.5] * 50, 1)
    song.new_instrument('pad')
    song.load_sample_from_raw(2, [0.25, -0.25] * 50, 1)
    return song


def _with_tail(song, tmp_path: Path, tail: bytes, ext: str) -> tuple[Path, bytes]:
    plain = tmp_path / f"plain.{ext}"
    song.save(str(plain))
    path = tmp_path / f"ext.{ext}"
    path.write_bytes(plain.read_bytes() + tail)
    return path, tail


@pytest.mark.parametrize('ext', ['it', 'xm'])
def test_extension_data_is_saved_back(tmp_path: Path, ext: str) -> None:
    song = _it_song() if ext == 'it' else _xm_song()
    tail = _xtpm(2) + _stpm(song.n_channels)
    path, tail = _with_tail(song, tmp_path, tail, ext)
    back = load_song(str(path))
    assert_true(back.load_warnings == [], f"nothing reported: {back.load_warnings}")
    out = tmp_path / f"again.{ext}"
    back.save(str(out))
    assert_true(out.read_bytes() == path.read_bytes(), "saved as loaded")
    back.copy().save(str(out))
    assert_true(out.read_bytes().endswith(tail), "a copy keeps it")
    back.set_note(0, 1, 3, 1, 'D-5')
    back.save(str(out))
    assert_true(out.read_bytes().endswith(tail), "after the edited data")
    assert_true(load_song(str(out)).get_note_raw(0, 3, 1).period == 'D-5', "the edit is saved")


@pytest.mark.parametrize('ext', ['it', 'xm'])
def test_instrument_count_change_drops_instrument_properties(tmp_path: Path, ext: str) -> None:
    song = _it_song() if ext == 'it' else _xm_song()
    stpm = _stpm(song.n_channels)
    path, _ = _with_tail(song, tmp_path, _xtpm(2) + stpm, ext)
    back = load_song(str(path))
    back.new_instrument('third')
    out = tmp_path / f"again.{ext}"
    with pytest.warns(UserWarning, match="XTPM"):
        back.save(str(out))
    data = out.read_bytes()
    assert_true(data.endswith(stpm) and b'XTPM' not in data, "song properties kept, per-instrument ones dropped")


@pytest.mark.parametrize('ext', ['it', 'xm'])
def test_channel_count_follows_the_song(tmp_path: Path, ext: str) -> None:
    song = _it_song() if ext == 'it' else _xm_song()
    n = song.n_channels
    path, _ = _with_tail(song, tmp_path, _stpm(n + 3), ext)   # OpenMPT can keep more (empty) channels
    back = load_song(str(path))
    back.add_channel(2)
    out = tmp_path / f"again.{ext}"
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        back.save(str(out))
    data = out.read_bytes()
    assert_true(data.endswith(_stpm(n + 5)), "shifted by the channels added")


def test_unknown_it_tail_is_reported(tmp_path: Path) -> None:
    path, _ = _with_tail(_it_song(), tmp_path, b'junk data', 'it')
    back = load_song(str(path))
    assert_true(any("9 bytes after the sample and pattern data" in w for w in back.load_warnings), back.load_warnings)
    padding, _ = _with_tail(_it_song(), tmp_path, bytes(16), 'it')
    assert_true(load_song(str(padding)).load_warnings == [], "zero padding is not worth a warning")


@pytest.mark.parametrize('width', [2, 4])
def test_it_channel_count_stored_by_openmpt_is_the_songs(tmp_path: Path, width: int) -> None:
    """An IT file's ``C...`` entry (2 or 4 bytes) counts its empty last channels, as OpenMPT reads it (#340)."""
    song = _it_song()
    song.set_n_channels(2)                  # notes in channel 1 only
    n = song.n_channels
    tail = b'STPM' + _entry(b'...C', (n + 3).to_bytes(width, 'little'))
    path, _ = _with_tail(song, tmp_path, tail, 'it')
    back = load_song(str(path))
    assert_true(back.n_channels == n + 3, f"{back.n_channels} channels")
    assert_true(back.to_bytes() == path.read_bytes(), "saved as loaded (no channel names are added)")
    back.remove_channel(n + 2)
    again = load_song_from_bytes(back.to_bytes())
    assert_true(again.n_channels == n + 2, f"{again.n_channels} channels after removing one")
    again.add_channel(4)
    assert_true(load_song_from_bytes(again.to_bytes()).n_channels == n + 6, "and after adding four")
