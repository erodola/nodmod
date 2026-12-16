"""Int arguments in v1.3.2 (#343, #342 item 3, #345 item 3): bools and floats refused, numpy ints and 0-d
integer arrays taken (and stored as ints), keyword-only arguments checked by name, and the MPTM instrument
limit counted before a mode switch creates instruments."""
from __future__ import annotations

import pickle

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITInstrument, ITSong, MDLSong,
                    MEDSong, MODSong, MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, SFXSong, STMSong, STPSong,
                    STXSong, Song, ULTSong, XMSong, pcm)

PROTRACKER = [MODSong, MTMSong, DIGISong, OKTSong, SFXSong, STPSong]
NESTED = [XMSong, IMFSong, MDLSong, AMSSong]


def _numpy():
    return pytest.importorskip("numpy")


# ---- #343 item 1 ---------------------------------------------------------------------------------------

def test_keyword_only_int_arguments_are_not_taken_by_position() -> None:
    with pytest.raises(TypeError, match='positional argument'):
        MODSong().scale_volume(0.5, 1, 2, 3.5)
    with pytest.raises(TypeError, match='Invalid channel index 3.5'):
        MODSong().scale_volume(0.5, channel=3.5)


def test_copy_pattern_from_refuses_a_bool() -> None:
    with pytest.raises(TypeError, match='Invalid source pattern index True'):
        MODSong().copy_pattern_from(MODSong(), True)


@pytest.mark.parametrize('bad', [True, 1.5, '1'])
def test_okt_set_channel_split_refuses_non_ints(bad) -> None:
    song = OKTSong()
    before = list(song.channel_split), song.n_channels
    with pytest.raises(TypeError, match='Invalid hardware channel'):
        song.set_channel_split(bad, True)
    assert (list(song.channel_split), song.n_channels) == before


def _xm():
    song = XMSong()
    song.new_instrument('a')
    song.load_sample_from_raw(1, [0.1] * 16, 1)
    return song


@pytest.mark.parametrize('method', ['get_sample', 'remove_sample'])
def test_xm_sample_index_refuses_a_bool(method) -> None:
    song = _xm()
    with pytest.raises(TypeError, match='Invalid sample index True'):
        getattr(song, method)(1, True)
    assert len(song.get_instrument(1).samples) == 1


@pytest.mark.parametrize('cls', [XMSong, ITSong, MPTMSong])
@pytest.mark.parametrize('bad', [1.5, '1'])
def test_get_instrument_refuses_non_ints_cleanly(cls, bad) -> None:
    song = cls()
    song.new_instrument('a')
    with pytest.raises(TypeError, match='Invalid instrument index'):
        song.get_instrument(bad)


def test_note_helpers_refuse_bools() -> None:
    with pytest.raises(TypeError, match='Invalid note index True'):
        Song.note_to_index(True)
    with pytest.raises(TypeError, match='Invalid note index True'):
        Song.index_to_note(True)
    with pytest.raises(TypeError, match='Invalid note index True'):
        Song.note_in_range('C-4', True, 100)
    with pytest.raises(TypeError, match='Invalid note index'):
        Song.note_to_index(1.5)
    with pytest.raises(ValueError):     # a bound that is neither an int nor a note: as before
        Song.note_in_range('C-4', 1.5, 100)


def test_note_helpers_take_numpy_ints() -> None:
    np = _numpy()
    assert Song.note_to_index(np.int64(5)) == 5 and type(Song.note_to_index(np.int64(5))) is int
    assert Song.index_to_note(np.int64(5)) == Song.index_to_note(5)
    assert Song.note_in_range('C-4', np.int64(1), np.array(100))


@pytest.mark.parametrize('speed', [True, 1.0])
def test_669_vibrato_refuses_a_bool_or_float_speed(speed) -> None:
    song = Composer669Song()
    with pytest.raises(ValueError, match='Invalid vibrato speed'):
        song.set_vibrato(0, 0, 0, speed=speed, depth=1)
    assert song.get_note(0, 0, 0).effect == ''


@pytest.mark.parametrize('cls', [S3MSong, STMSong, STXSong, PTMSong, Composer669Song, FARSong])
@pytest.mark.parametrize('bad', [1.0, True, '1'])
def test_cell_volume_refuses_non_ints(cls, bad) -> None:
    song = cls()
    with pytest.raises(TypeError, match='volume'):
        song.set_note(0, 0, 0, 1, 'C-4', volume=bad)


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('bad', [1.0, True, '1'])
def test_it_volume_column_value_refuses_non_ints(cls, bad) -> None:
    with pytest.raises(TypeError, match='volume-column value'):
        cls().set_note(0, 0, 0, 1, 'C-5', vol_val=bad)


@pytest.mark.parametrize('cls', [MODSong, MTMSong, DIGISong, OKTSong, SFXSong, STPSong, MEDSong])
def test_mod_family_sample_paths_refuse_a_bool_index(cls) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 16, 1)
    with pytest.raises(TypeError, match='Invalid sample index True'):
        song.get_sample_duration(True)
    with pytest.raises(TypeError, match='Invalid sample index'):
        song.load_sample_from_raw([0.1] * 16, 1.0)


@pytest.mark.parametrize('cls', [S3MSong, ITSong, Composer669Song, FARSong, ULTSong, DBMSong])
def test_raw_sample_width_refuses_a_bool_or_float(cls) -> None:
    for bad in (True, 1.0):
        with pytest.raises(TypeError, match='sample_width|sample width'):
            cls().load_sample_from_raw([0.1] * 16, bad)


@pytest.mark.parametrize('bad', [True, 1.0])
def test_pcm_width_refuses_a_bool_or_float(bad) -> None:
    with pytest.raises(ValueError, match='Invalid sample_width'):
        pcm.floats_to_pcm([0.5], bad)


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, DBMSong])
@pytest.mark.parametrize('bad', [True, 1.0])
def test_loop_type_refuses_a_bool_or_float(cls, bad) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 64, 1)
    with pytest.raises(ValueError, match='Invalid loop_type'):
        song.set_sample_loop(1, 0, 32, bad)


def test_med_tempo_to_bpm_refuses_a_bool_or_float() -> None:
    for bad in (True, 33.0):
        with pytest.raises(TypeError, match='Invalid tempo value'):
            MEDSong().tempo_to_bpm(bad)


# ---- #343 item 2: readers take what writers take ----------------------------------------------------------

def test_readers_take_0d_integer_arrays() -> None:
    np = _numpy()
    one = np.array(1)
    mod = MODSong()
    mod.load_sample_from_raw([0.1] * 16, 1)
    assert mod.get_sample(one) is mod.get_sample(1)
    s3m = S3MSong()
    idx = s3m.load_sample_from_raw([0.1] * 16, 1, sample_idx=one)
    assert idx == 1 and type(idx) is int
    it = ITSong()
    it.new_instrument('a')
    assert it.get_instrument(one) is it.get_instrument(1)
    xm = _xm()
    assert xm.get_sample(one, one) is xm.get_sample(1, 1)
    for cls in (AMSSong, MDLSong):
        song = cls()
        assert song.get_pattern_name(np.array(0)) == ''
    assert type(DBMSong().load_sample_from_raw([0.1] * 16, np.array(1))) is int
    assert pcm.as_pcm(b'\x00\x01', np.array(2)).typecode == 'h'


@pytest.mark.parametrize('cls', [ITSong, IMFSong, DBMSong, MDLSong, AMSSong])
def test_envelope_setters_take_0d_integer_arrays(cls) -> None:
    np = _numpy()
    song = cls()
    if isinstance(song, ITSong):
        song.set_instrument_mode(True)
    song.new_instrument('a')
    song.set_volume_envelope(np.array(1), [(np.array(0), np.array(1)), (np.array(5), np.array(2))],
                             sustain=np.array(1))
    assert pickle.loads(pickle.dumps(song)).to_bytes() == song.to_bytes()


def test_mdl_effect_helpers_return_an_int_channel() -> None:
    np = _numpy()
    for channel in (MDLSong().set_volume_slide(0, np.int64(0), 0, 1), MDLSong().set_sample_offset(0, np.array(0), 0, 2)):
        assert channel == 0 and type(channel) is int


def test_mptm_pattern_settings_take_0d_integer_arrays() -> None:
    np = _numpy()
    song = MPTMSong()
    song.set_pattern_time_signature(np.array(0), 4, 16)
    assert song.get_pattern_time_signature(np.array(0)) == (4, 16)
    with pytest.raises(TypeError, match='A pattern index must be an int'):
        song.get_pattern_time_signature(True)


def test_methods_without_int_parameters_are_not_wrapped() -> None:
    for name in ('set_artist', 'set_songname', 'remove_unused_patterns', 'new_sample'):
        assert not hasattr(getattr(ITSong, name), '__wrapped__'), name
    assert hasattr(MODSong.set_sample_volume, '__wrapped__')


def test_index_helpers_live_in_song_util() -> None:
    from nodmod import _song_edit, _song_query, _song_util, song
    assert song._index is _song_util._index and song._check_cell_index is _song_util._check_cell_index
    assert not hasattr(_song_edit, 'Song') and not hasattr(_song_query, 'Song')   # no binding after the fact
    assert Song.PERIOD_SEQ is _song_util.PERIOD_SEQ


# ---- #342 item 3 ---------------------------------------------------------------------------------------

@pytest.mark.parametrize('cls', PROTRACKER)
@pytest.mark.parametrize('method', ['set_sample_volume', 'set_sample_finetune'])
@pytest.mark.parametrize('bad', [True, 1.0, 32.0, '1'])
def test_protracker_sample_setters_refuse_bools_and_floats(cls, method, bad) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 16, 1)
    before = (song.get_sample(1).volume, song.get_sample(1).finetune)
    if cls is OKTSong and method == 'set_sample_finetune':
        with pytest.raises(NotImplementedError):
            getattr(song, method)(1, bad)
        return
    with pytest.raises(TypeError, match=f"Invalid {'volume' if 'volume' in method else 'finetune'}"):
        getattr(song, method)(1, bad)
    assert (song.get_sample(1).volume, song.get_sample(1).finetune) == before


@pytest.mark.parametrize('cls', PROTRACKER)
def test_protracker_sample_setters_take_numpy_ints(cls) -> None:
    np = _numpy()
    song = cls()
    song.load_sample_from_raw([0.1] * 16, 1)
    song.set_sample_volume(1, np.int64(40))
    assert song.get_sample(1).volume == 40 and type(song.get_sample(1).volume) is int
    if cls is not OKTSong:
        song.set_sample_finetune(1, np.array(3))
        assert song.get_sample(1).finetune == 3 and type(song.get_sample(1).finetune) is int
    song.to_bytes()


@pytest.mark.parametrize('cls', PROTRACKER)
def test_protracker_range_errors_keep_their_type(cls) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 16, 1)
    with pytest.raises(ValueError, match='Invalid volume 65'):
        song.set_sample_volume(1, 65)


# ---- #345 item 3 ---------------------------------------------------------------------------------------

def _sample_mode_mptm(n_samples: int) -> MPTMSong:
    song = MPTMSong()
    song.set_instrument_mode(False)
    for k in range(n_samples):
        song.new_sample(f"s{k}")
    song.set_note(0, 0, 0, 1, 'C-5')
    return song


@pytest.mark.parametrize('add', ['add_instrument', 'new_instrument'])
def test_mptm_adding_from_sample_mode_counts_the_created_instruments(add) -> None:
    song = _sample_mode_mptm(255)
    flags = song.flags
    with pytest.raises(ValueError, match='at most 255 instruments'):
        song.add_instrument(ITInstrument()) if add == 'add_instrument' else song.new_instrument('x')
    assert song.instruments == [] and song.flags == flags and not song.uses_instruments


def test_mptm_adding_from_sample_mode_below_the_limit() -> None:
    song = _sample_mode_mptm(254)
    assert song.add_instrument(ITInstrument()) == 255
    song.to_bytes()
