"""Song's code split into mixin modules (#332): the same class, the same members, checks and warnings."""

import pickle
import warnings

import pytest

import nodmod
from nodmod import MODSong, S3MSong, XMSong
from nodmod._song_edit import _SongEditMixin
from nodmod._song_query import _SongQueryMixin
from nodmod._song_samples import _SongSamplesMixin
from nodmod._song_subsongs import _SongSubsongsMixin
from nodmod._song_timing import _SongTimingMixin
from nodmod.song import _INT_ARGUMENT_METHODS, Song

_MIXINS = (_SongQueryMixin, _SongTimingMixin, _SongSubsongsMixin, _SongEditMixin, _SongSamplesMixin)
_SONG_CLASSES = [getattr(nodmod, name) for name in nodmod.__all__
                 if isinstance(getattr(nodmod, name), type) and issubclass(getattr(nodmod, name), Song)]


def test_song_composes_its_mixins() -> None:
    assert Song.__bases__[:5] == _MIXINS
    assert Song.iter_cells is _SongQueryMixin.iter_cells
    assert Song.get_song_duration is _SongTimingMixin.get_song_duration
    assert Song.get_loop_info is _SongSubsongsMixin.get_loop_info
    assert Song.transpose is _SongEditMixin.transpose
    assert Song.scale_volume is _SongSamplesMixin.scale_volume
    assert set(_SONG_CLASSES) == {Song, *(spec.load_class() for spec in nodmod._formats.FORMATS)}


@pytest.mark.parametrize("cls", _SONG_CLASSES[1:] if _SONG_CLASSES[0] is Song else _SONG_CLASSES,
                         ids=lambda cls: cls.__name__)
def test_the_int_check_wraps_mixin_methods(cls: type) -> None:
    for name in _INT_ARGUMENT_METHODS:
        func = getattr(cls, name, None)
        if func is not None:
            assert getattr(func, '_checks_int_arguments', False), f"{cls.__name__}.{name}"


@pytest.mark.parametrize("call", [
    lambda song: song.add_to_sequence(True),          # _SongEditMixin
    lambda song: song.remove_pattern(0.0),            # _SongEditMixin
    lambda song: song.scale_volume(1.0, channel=True),  # _SongSamplesMixin
])
def test_mixin_methods_refuse_non_int_indices(call) -> None:
    song = MODSong()
    with pytest.raises(TypeError, match=r"expected an int"):
        call(song)


def test_renamed_keyword_of_a_mixin_method_warns_at_the_caller() -> None:
    src, dst = S3MSong(), S3MSong()
    with pytest.warns(DeprecationWarning, match=r"copy_pattern_from\(src_song=") as record:
        dst.copy_pattern_from(src_song=src, src_pattern_idx=0)
    assert record[0].filename == __file__


def test_warning_from_song_py_still_points_at_the_caller() -> None:
    song = XMSong()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        song.set_songname("café ☃")
        song.to_bytes()
    assert record and all(w.filename == __file__ for w in record)


def test_a_song_pickles_and_copies() -> None:
    song = MODSong()
    song.set_songname("split")
    again = pickle.loads(pickle.dumps(song))
    assert type(again) is MODSong and again.to_bytes() == song.to_bytes()
