"""OpenMPT's extension data after the samples of IT and XM files is kept (#112)."""
from __future__ import annotations

import pickle
import struct
import warnings
from pathlib import Path

import pytest

from nodmod import ITSong, MPTMSong, XMSong, load_song, load_song_from_bytes
from nodmod._openmpt_ext import InstrumentProperties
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
def test_unknown_instrument_properties_are_dropped_for_new_instruments(tmp_path: Path, ext: str) -> None:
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


# Each instrument's properties follow it (#218) -----------------------------------------

_FIELDS = {b'..MF': 1, b'.PiM': 1, b'..OF': 4, b'...P': 4, b'DWPM': 1}


def _block(**values: list[int]) -> bytes:
    """An XTPM block: ``MF=[...]`` the values of ``..MF``, one per instrument."""
    out = b'XTPM'
    for code, size in _FIELDS.items():
        name = code.decode().strip('.')
        if name in values:
            out += code + struct.pack('<H', size) + b''.join(v.to_bytes(size, 'little') for v in values[name])
    return out


def _tail_of(song) -> bytes:
    """What the saved song stores from its XTPM block on (no warning is given)."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        data = song.to_bytes()
    return data[data.rindex(b'XTPM'):] if b'XTPM' in data else b''


def _loaded(ext: str, block: bytes):
    return load_song_from_bytes((_it_song() if ext == 'it' else _xm_song()).to_bytes() + block)


@pytest.mark.parametrize('ext', ['it', 'xm'])
def test_instrument_properties_follow_every_instrument_edit(ext: str) -> None:
    block = _block(MF=[0, 1], PiM=[3, 4], OF=[96, 128], DWPM=[12, 24])
    song = _loaded(ext, block)
    assert _tail_of(song) == block
    edited = song.copy()
    edited.remove_unused_patterns()
    edited.set_note(0, 0, 0, 2, 'C-5')                        # only instrument 2 is used
    assert edited.remove_unused_instruments() == {2: 1}
    assert _tail_of(edited) == _block(MF=[1], PiM=[4], OF=[128], DWPM=[24])
    edited = song.copy()
    assert edited.duplicate_instrument(2) == 3
    assert _tail_of(edited) == _block(MF=[0, 1, 1], PiM=[3, 4, 4], OF=[96, 128, 128], DWPM=[12, 24, 24])
    edited = pickle.loads(pickle.dumps(song))
    edited.instruments.reverse()
    assert _tail_of(edited) == _block(MF=[1, 0], PiM=[4, 3], OF=[128, 96], DWPM=[24, 12])
    edited = song.copy()
    edited.new_instrument('third')
    edited.set_instrument_fadeout(3, 7)                       # (a new one: its own settings and the defaults)
    assert _tail_of(edited) == _block(MF=[0, 1, 0xFF], PiM=[3, 4, 0], OF=[96, 128, 7 * (32 if ext == 'it' else 1)],
                                      DWPM=[12, 24, 2])
    edited = song.copy()
    edited.remove_instrument(1)                               # (the slot is emptied: nothing of the old one stays)
    assert _tail_of(edited) == _block(MF=[0xFF, 1], PiM=[0, 4], OF=[0, 128], DWPM=[2, 24])
    assert _tail_of(song) == block


@pytest.mark.parametrize('ext', ['it', 'xm'])
def test_instrument_properties_are_copied_between_songs(ext: str) -> None:
    src = _loaded(ext, _block(MF=[0, 1], PiM=[3, 4], DWPM=[12, 24]))
    song = _loaded(ext, _block(MF=[0xFF, 0]))
    song.copy_instrument_from(src, 2)                         # (a plugin number means another plugin here)
    assert _tail_of(song) == _block(MF=[0xFF, 0, 1]) + _block(DWPM=[2, 2, 24])[4:]
    plain = _it_song() if ext == 'it' else _xm_song()         # not an OpenMPT file: it gets no OpenMPT data
    plain.copy_instrument_from(src, 2)
    with pytest.warns(UserWarning, match='instrument properties FM, MPWD'):
        assert b'XTPM' not in plain.to_bytes()


@pytest.mark.parametrize('grow', [False, True])
def test_songs_pickled_before_the_instruments_knew_their_properties(grow: bool) -> None:
    block = _block(MF=[0, 1])
    song = _loaded('it', block)
    state = dict(song._openmpt_ext.__dict__)
    del state['properties']
    for inst in song.instruments:
        del inst._openmpt
    song._openmpt_ext = type(song._openmpt_ext).__new__(type(song._openmpt_ext))
    song._openmpt_ext.__setstate__(state)
    if grow:                                                  # (whose they are is not known: not saved)
        song.new_instrument('third')
        with pytest.warns(UserWarning, match='XTPM'):
            assert b'XTPM' not in song.to_bytes()
    else:
        assert _tail_of(song) == block
        assert song.duplicate_instrument(2) == 3 and _tail_of(song) == _block(MF=[0, 1, 1])


@pytest.mark.parametrize('grow', [False, True])
def test_mptm_songs_pickled_before_the_instruments_knew_their_properties(grow: bool) -> None:
    song = MPTMSong()
    song.load_sample_from_raw([0.5, -0.5] * 50, 1)
    song.new_instrument('a', sample_idx=1)
    state = dict(song.__dict__)
    del state['_instrument_properties']
    state['_xtpm'] = (_block(MF=[1]), 1 + grow)
    old = MPTMSong.__new__(MPTMSong)
    if grow:
        with pytest.warns(UserWarning, match='XTPM'):
            old.__setstate__(state)
        assert b'XTPM' not in old.to_bytes()
    else:
        old.__setstate__(state)
        assert _block(MF=[1]) in old.to_bytes()


def test_mptm_tunings_follow_the_instruments() -> None:
    names = [b'->MPT_ORIGINAL_IT<-', b'Just']
    head = struct.pack('<H', 2) + b''.join(bytes([len(n)]) + n + struct.pack('<H', i) for i, n in enumerate(names))
    song = MPTMSong()
    song.load_sample_from_raw([0.5, -0.5] * 50, 1)
    for name in 'abc':
        song.new_instrument(name, sample_idx=1)
    song.set_note(0, 0, 0, 3, 'C-5')
    song.set_note(0, 0, 1, 1, 'C-5')
    song._mptm_extra.append((b'1', head + struct.pack('<3H', 0, 0, 1)))
    song._instrument_properties = InstrumentProperties(b'', 3, song._mptm_extra[-1][1])
    song._instrument_properties.attach(song.instruments, song._openmpt_settings)
    song = load_song_from_bytes(song.to_bytes())

    def ids(song) -> bytes:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            back = load_song_from_bytes(song.to_bytes())
        value = dict(back._mptm_extra)[b'1']
        assert value.startswith(head)
        return value[len(head):]
    assert ids(song) == struct.pack('<3H', 0, 0, 1)
    song.remove_unused_instruments()
    assert ids(song) == struct.pack('<2H', 0, 1)
    song.duplicate_instrument(2)
    song.new_instrument('new')
    assert ids(song) == struct.pack('<4H', 0, 1, 1, 0)
    other = MPTMSong()
    other.copy_instrument_from(song, 2)
    with pytest.warns(UserWarning, match='tunings of instruments copied from another song'):
        assert b'1' not in dict(load_song_from_bytes(other.to_bytes())._mptm_extra)


# A field edited after loading wins over its stored property (#218) ----------------------

def _it_with(*entries: tuple[str, int, list[int]]) -> ITSong:
    """The IT song of ``_it_song`` with an XTPM block of ``(code, size, values per instrument)``."""
    block = b'XTPM' + b''.join(name.encode()[::-1] + struct.pack('<H', size)
                               + b''.join(v.to_bytes(size, 'little') for v in values) for name, size, values in entries)
    return load_song_from_bytes(_it_song().to_bytes() + block + _stpm(_it_song().n_channels))


def test_edited_fields_are_stored_again_and_untouched_ones_keep_their_values() -> None:
    song = _it_with(('FO..', 4, [2273, 100]), ('P...', 4, [110, 128]), ('VS..', 1, [0, 7]))
    data = song.to_bytes()
    song.instruments[1].panning = song.instruments[1].panning      # (unchanged: the stored values stay)
    assert song.to_bytes() == data
    song.instruments[0].fadeout = 200
    song.instruments[1].random_volume = 40
    back = _tail_of(load_song_from_bytes(song.to_bytes()))
    assert back == _tail_of(song)
    at = {name: back.index(name.encode()[::-1]) + 6 for name in ('FO..', 'P...', 'VS..')}
    assert back[at['FO..']:at['FO..'] + 8] == struct.pack('<2I', 200 << 5, 100)
    assert back[at['P...']:at['P...'] + 8] == struct.pack('<2I', 110, 128)   # (finer than IT's own panning)
    assert back[at['VS..']:at['VS..'] + 2] == bytes([0, 40])


def test_an_edit_a_property_cannot_hold_drops_it() -> None:
    song = _it_with(('VE..', 4, [3, 3]), ('VP[.', 6, [0, 0]), ('VE[.', 3, [64, 64]))
    song.instruments[0].volume_envelope.nodes = [(0, 64), (5, 32), (9, 16), (20, 0)]   # 4 nodes: 3 fit
    with pytest.warns(UserWarning, match='instrument properties VP\\[, VE\\[ .*instruments\' own fields'):
        tail = _tail_of_unchecked(song)
    assert tail.startswith(b'XTPM' + b'..EV') and b'.[PV' not in tail and b'.[EV' not in tail


def _tail_of_unchecked(song) -> bytes:
    data = song.to_bytes()
    return data[data.rindex(b'XTPM'):]


def test_xm_fadeout_and_envelopes_follow_their_edits() -> None:
    song = load_song_from_bytes(_xm_song().to_bytes() + _block(OF=[1000, 1000]) + _stpm(2))
    assert _tail_of(song).startswith(_block(OF=[1000, 1000]))
    song.instruments[1].volume_fadeout = 77
    assert _tail_of(song).startswith(_block(OF=[1000, 77]))
