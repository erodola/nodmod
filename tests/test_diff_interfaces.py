"""Format identity and runtime annotations for the public comparison API."""
from typing import get_type_hints

import pytest

import nodmod as n
from .test_format_contract import formats


@formats
def test_plain_subclass_and_registered_codec(spec):
    base = spec.load_class()

    class EditedSong(base):
        pass

    song = EditedSong()
    song.duplicate_pattern(0)
    control = base()
    control.duplicate_pattern(0)
    loaded = n.load_song_from_bytes(song.to_bytes())
    assert type(loaded) is base
    assert type(song.copy()) is EditedSong
    for a, b in ((song, loaded), (loaded, song)):
        assert a.diff(b) == []
        assert a.musical_diff(b) == []
        assert n.musical_diff(a, b) == []
    result = song.compact()
    expected = 0 if spec.name == 'dsym' else 1  # DSym shares tracks, with a pattern per order.
    assert result.patterns_merged == expected
    assert result == control.compact()
    assert song.to_bytes() == control.to_bytes()
    assert loaded.compact().patterns_merged == expected
    assert song.musical_diff(loaded) == []


@pytest.mark.parametrize('bad', ['False', 0, 1, None])
def test_permutation_switch_requires_a_boolean(bad):
    song = n.MODSong()
    with pytest.raises(TypeError, match='ignore_channel_order'):
        n.musical_diff(song, song, ignore_channel_order=bad)
    with pytest.raises(TypeError, match='ignore_channel_order'):
        song.musical_diff(song, ignore_channel_order=bad)


def test_codec_override_or_different_format_is_not_a_pass_through():
    class Custom(n.MODSong):
        def to_bytes(self):
            return super().to_bytes() + b'extension'

    for a, b in ((Custom(), n.MODSong()), (n.ITSong(), n.MPTMSong()), (n.S3MSong(), n.STXSong())):
        with pytest.raises(TypeError):
            a.musical_diff(b)
        with pytest.raises(TypeError):
            b.musical_diff(a)


@pytest.mark.parametrize('func, argument, difference', [
    (n.musical_diff, 'a', n.MusicalDifference),
    (n.Song.musical_diff, 'other', n.MusicalDifference),
    (n.Song.diff, 'other', n.SongDifference),
])
def test_comparison_type_hints(func, argument, difference):
    hints = get_type_hints(func)
    assert hints[argument] is n.Song
    assert hints['return'] == list[difference]
