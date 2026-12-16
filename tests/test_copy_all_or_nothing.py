"""#337: instrument and sample copies between songs change the song only when they succeed; XM add_sample
checks its argument's type."""
from __future__ import annotations

import pytest

from nodmod import AMSSong, DBMSong, IMFSong, ITSong, MDLSong, MPTMSong, XMSong
from nodmod.types import ITInstrument, Sample

_RAW = bytes(range(16))


def _it_source(cls=ITSong):
    src = cls()
    a = src.load_sample_from_raw(_RAW, 1)
    b = src.load_sample_from_raw(_RAW, 1)
    inst = src.new_instrument('lead', a)
    src.instruments[inst - 1].keyboard[60] = (60, b)
    return src, inst


# ---- IT / MPTM copy_instrument_from -------------------------------------------------------------

@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_copy_instrument_into_a_sample_mode_song_with_notes(cls):
    """Instrument mode comes first: only the song's own sample gets a 1:1 instrument."""
    src, inst = _it_source(cls)
    song = cls()
    song.load_sample_from_raw(_RAW, 1)
    song.set_note(0, 0, 0, 1, 'C-5')
    assert not song.uses_instruments
    idx = song.copy_instrument_from(src, inst)
    assert idx == 2 and len(song.instruments) == 2 and len(song.samples) == 3
    assert {s for _, s in song.instruments[0].keyboard} == {1}
    assert {s for _, s in song.instruments[1].keyboard} == {2, 3}
    song.to_bytes()


def test_mptm_copy_instrument_past_the_instrument_limit_leaves_the_song_unchanged():
    src, inst = _it_source(MPTMSong)
    song = MPTMSong()
    song.load_sample_from_raw(_RAW, 1)
    for _ in range(MPTMSong.MAX_INSTRUMENTS):
        song.instruments.append(ITInstrument())
    song.set_instrument_mode(True)
    with pytest.raises(ValueError, match='at most'):
        song.copy_instrument_from(src, inst)
    assert len(song.samples) == 1 and len(song.instruments) == MPTMSong.MAX_INSTRUMENTS


def test_it_copy_instrument_in_sample_mode_rolls_back_the_mode_switch(monkeypatch):
    src, inst = _it_source()
    song = ITSong()
    song.load_sample_from_raw(_RAW, 1)
    song.set_note(0, 0, 0, 1, 'C-5')
    before = song.to_bytes()

    def fail(self, instrument):
        raise ValueError('no room')
    monkeypatch.setattr(ITSong, 'add_instrument', fail)
    with pytest.raises(ValueError, match='no room'):
        song.copy_instrument_from(src, inst)
    assert not song.uses_instruments and song.instruments == [] and len(song.samples) == 1
    monkeypatch.undo()
    assert song.to_bytes() == before


# ---- copies of several instruments or samples: all or nothing -------------------------------------

def _xm():
    song = XMSong()
    inst = song.new_instrument('a')
    song.load_sample_from_raw(inst, _RAW, 1)
    song.load_sample_from_raw(inst, _RAW, 1)
    return song


def _nested(cls):
    song = cls()
    inst = song.new_instrument('a')
    song.load_sample_from_raw(inst, _RAW, 1)
    song.load_sample_from_raw(inst, _RAW, 1)
    return song


def _dbm():
    song = DBMSong()
    song.load_sample_from_raw(_RAW, 1)
    song.load_sample_from_raw(_RAW, 1)
    return song


_MAKERS = {'XM': _xm, 'IMF': lambda: _nested(IMFSong), 'MDL': lambda: _nested(MDLSong),
           'AMS': lambda: _nested(AMSSong), 'DBM': _dbm}


def _shape(song):
    return [len(getattr(inst, 'samples', ())) for inst in song.instruments]


@pytest.mark.parametrize('fmt', list(_MAKERS))
def test_copy_instruments_from_copies_none_when_one_fails(fmt):
    src, song = _MAKERS[fmt](), _MAKERS[fmt]()
    before, shape = song.to_bytes(), _shape(song)
    with pytest.raises(IndexError):
        song.copy_instruments_from(src, [1, 99])
    assert _shape(song) == shape and song.to_bytes() == before
    if fmt == 'XM':
        assert song.n_instruments == len(song.instruments)


@pytest.mark.parametrize('fmt', [f for f in _MAKERS if f != 'DBM'])
def test_copy_samples_from_copies_none_when_one_fails(fmt):
    src, song = _MAKERS[fmt](), _MAKERS[fmt]()
    before, shape = song.to_bytes(), _shape(song)
    with pytest.raises(IndexError):
        song.copy_samples_from(src, 1, [1, 99], 1)
    assert _shape(song) == shape and song.to_bytes() == before


def test_xm_copy_samples_into_an_instrument_without_samples_keeps_its_map():
    src, song = _xm(), XMSong()
    song.new_instrument('empty')
    sample_map = song.instruments[0].sample_map
    with pytest.raises(IndexError):
        song.copy_samples_from(src, 1, [1, 99], 1)
    assert song.instruments[0].samples == [] and song.instruments[0].sample_map == sample_map


def test_dbm_copy_samples_from_copies_none_when_one_fails():
    src, song = _dbm(), _dbm()
    before = song.to_bytes()
    with pytest.raises(IndexError):
        song.copy_samples_from(src, [1, 99])
    assert len(song.instruments) == 2 and song.to_bytes() == before


def test_mdl_copy_instruments_from_restores_the_envelope_tables():
    src, song = _nested(MDLSong), _nested(MDLSong)
    src.set_volume_envelope(1, [(0, 63), (10, 0)])
    src.set_volume_envelope(1, [(0, 10), (5, 63), (9, 0)], sample_idx=2)
    tables = dict(song.volume_envelopes)
    with pytest.raises(IndexError):
        song.copy_instruments_from(src, [1, 99])
    assert song.volume_envelopes == tables and len(song.instruments) == 1


def test_xm_copy_instrument_from_leaves_the_song_unchanged_on_an_error(monkeypatch):
    src, song = _xm(), _xm()
    before = song.to_bytes()

    def fail(self, instrument_idx, sample):
        raise ValueError('no room')
    monkeypatch.setattr(XMSong, 'add_sample', fail)
    with pytest.raises(ValueError, match='no room'):
        song.copy_instrument_from(src, 1)
    monkeypatch.undo()
    assert len(song.instruments) == 1 and song.n_instruments == 1 and song.to_bytes() == before


@pytest.mark.parametrize('fmt', list(_MAKERS))
def test_copies_of_several_still_work(fmt):
    src, song = _MAKERS[fmt](), _MAKERS[fmt]()
    assert song.copy_instruments_from(src, [1, 2] if fmt == 'DBM' else [1]) == (
        {1: 3, 2: 4} if fmt == 'DBM' else {1: 2})
    if fmt == 'DBM':
        assert song.copy_samples_from(src, [1]) == {1: 5}
    else:
        assert song.copy_samples_from(src, 1, [1, 2], 1) == [3, 4]
    song.to_bytes()


# ---- XM add_sample checks its argument ----------------------------------------------------------

def test_xm_add_sample_refuses_a_sample_of_another_class():
    song = XMSong()
    song.new_instrument('a')
    with pytest.raises(TypeError, match='XMSample'):
        song.add_sample(1, Sample())
    assert song.instruments[0].samples == []


# ---- #338: replace_sample docstrings and save return annotations --------------------------------

def _song_classes():
    import nodmod
    return [getattr(nodmod, n) for n in sorted(dir(nodmod)) if n.endswith('Song') and n != 'Song']


@pytest.mark.parametrize('cls', _song_classes(), ids=lambda c: c.__name__)
def test_replace_sample_docstring_names_8svx(cls):
    assert '8SVX' in cls.replace_sample.__doc__


@pytest.mark.parametrize('cls', _song_classes(), ids=lambda c: c.__name__)
def test_saves_are_annotated_to_return_none(cls):
    for name in ('save', 'save_sample', 'save_instrument'):
        fn = getattr(cls, name, None)
        if fn is not None:
            assert fn.__annotations__.get('return') in ('None', None), (cls.__name__, name)
            assert 'return' in fn.__annotations__, (cls.__name__, name)
