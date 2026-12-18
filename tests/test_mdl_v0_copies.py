"""Copies into a version 0 MDL song refuse what its files cannot store, as save would (#351)."""
from __future__ import annotations

import array

import pytest

from nodmod import AMSSong, MDLSong, load_song_from_bytes

V0_SETTINGS = "settings version 0 MDL files cannot store"


def _v0() -> MDLSong:
    song = MDLSong()
    song.version = 0
    song.new_instrument()
    song.load_sample_from_raw(1, [0.1] * 32, 1)
    return song


def _v1(edit=None, name: str = '') -> MDLSong:
    """A version 1.1 song: instrument 1 plain, instrument 2 (named ``name``) changed by ``edit(song)``."""
    song = MDLSong()
    for n in (1, 2):
        song.new_instrument(name if n == 2 else '')
        song.load_sample_from_raw(n, array.array('b', [n, 2, 3, 4]), sample_width=1)
    if edit is not None:
        edit(song)
    return song


REFUSED = [
    (None, 'Lead', "Instrument 2 has a name; version 0 MDL files have no instruments."),
    (lambda s: s.load_sample_from_raw(2, bytes(4), 1), '', "Instrument 2 has 2 samples; version 0 MDL files"),
    (lambda s: s.set_sample_panning(2, 1, 10), '', V0_SETTINGS),
    (lambda s: s.set_sample_fadeout(2, 1, 5), '', V0_SETTINGS),
    (lambda s: s.set_sample_vibrato(2, 1, 1, 1), '', V0_SETTINGS),
    (lambda s: s.set_sample_last_note(2, 1, 'C-3'), '', V0_SETTINGS),
    (lambda s: s.set_sample_volume(2, 1, None), '', V0_SETTINGS),
    (lambda s: s.set_volume_envelope(2, [(0, 63), (10, 0)]), '', V0_SETTINGS),
    (lambda s: s.set_pitch_envelope(2, [(0, 32)]), '', V0_SETTINGS),
    (lambda s: s.set_sample_rate(2, 1, 96000), '', "version 0 files: at most 65535"),
]


@pytest.mark.parametrize('edit,name,match', REFUSED)
def test_mdl_v0_instrument_copies_refuse_what_save_refuses(edit, name, match) -> None:
    src, song = _v1(edit, name), _v0()
    before = song.to_bytes()
    with pytest.raises(ValueError, match=match):
        song.copy_instrument_from(src, 2)
    assert song.to_bytes() == before and len(song.instruments) == 1
    with pytest.raises(ValueError, match=match):
        song.copy_instruments_from(src, [1, 2])          # (the first one could be copied)
    assert song.to_bytes() == before and len(song.instruments) == 1


@pytest.mark.parametrize('edit,name,match', [case for case in REFUSED[2:]])
def test_mdl_v0_sample_copies_refuse_what_save_refuses(edit, name, match) -> None:
    src, song = _v1(edit), _v0()
    empty = song.new_instrument()
    tables = (dict(song.volume_envelopes), dict(song.panning_envelopes), dict(song.pitch_envelopes))
    for call in (lambda: song.copy_sample_from(src, 2, 1, empty), lambda: song.copy_samples_from(src, 2, [1], empty)):
        with pytest.raises(ValueError, match=match):
            call()
        assert not song.get_instrument(empty).samples
        # the source's envelope tables do not stay behind either
        assert (song.volume_envelopes, song.panning_envelopes, song.pitch_envelopes) == tables
    with pytest.raises(ValueError, match="play one sample per number"):
        song.copy_sample_from(_v1(), 1, 1, 1)


def test_mdl_v0_takes_the_instruments_its_files_store() -> None:
    """Envelope table 0 of the source, which an instrument without envelopes names too, is not copied."""
    src = _v1(lambda s: s.set_volume_envelope(2, [(0, 63), (10, 0)]))
    assert src.get_sample(1, 1).volume_envelope == 0 and 0 in src.volume_envelopes
    src.set_sample_volume(1, 1, 40)
    song = _v0()
    assert song.copy_instrument_from(src, 1) == 2 and song.copy_instruments_from(src, [1]) == {1: 3}
    assert song.copy_sample_from(src, 1, 1, song.new_instrument()) == 1
    assert song.duplicate_instrument(2) == 5
    assert not song.volume_envelopes
    again = load_song_from_bytes(song.to_bytes())
    assert isinstance(again, MDLSong) and again.version == 0
    assert [list(inst.samples[0].waveform) for inst in again.instruments[1:]] == [[1, 2, 3, 4]] * 4
    assert again.get_sample(2, 1).volume == 40


def test_mdl_v1_copies_are_unchanged() -> None:
    src = _v1(lambda s: s.set_volume_envelope(2, [(0, 63), (10, 0)]), 'Lead')
    song = MDLSong()
    song.copy_instrument_from(src, 2)
    assert song.get_instrument(1).name == 'Lead' and song.volume_envelopes
    song.to_bytes()


def test_ams_v1_refuses_a_v2_instrument() -> None:
    src = AMSSong()
    src.new_instrument('Lead')
    song = AMSSong()
    song.version = 0x101
    with pytest.raises(ValueError, match="Extreme's Tracker"):
        song.copy_instruments_from(src, [1])
    assert not song.instruments
