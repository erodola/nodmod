"""Cross-format API parity: ``save(validate_samples=)``, ``resize_pattern`` and the 669 order limit (#164)."""
from __future__ import annotations

import inspect
import os

import pytest

from nodmod import (AMSSong, Composer669Song, DBMSong, DIGISong, FARSong, IMFSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong, MTMSong, OKTSong,
                    PTMSong, S3MSong, SFXSong, STMSong, STPSong, STXSong, ULTSong, XMSong)


_SAVE_WITH_VALIDATION = [S3MSong, STMSong, STXSong, Composer669Song, PTMSong, FARSong, ULTSong, IMFSong, DBMSong, MDLSong, AMSSong,
                         MEDSong]


def _song_with_bad_loop(cls):
    song = cls()
    song.add_pattern()
    if cls in (IMFSong, MDLSong, AMSSong):
        inst = song.new_instrument()
        smp = song.get_sample(inst, song.load_sample_from_raw(inst, [0.0, 0.1, -0.1, 0.0], 1))
        smp.loop_type = smp.LOOP_FORWARD          # IMF and MDL check a loop only when it is on, as XM does
    elif cls is MEDSong:
        song.set_sample_pcm(1, bytes(4))
        smp = song.get_sample(1)
    else:
        smp = song.get_sample(song.load_sample_from_raw([0.0, 0.1, -0.1, 0.0], 1))
    if cls is DBMSong:
        smp.loop_type = smp.LOOP_FORWARD          # DBM checks a loop only when it is on
    smp.repeat_point = 3
    smp.repeat_len = 4           # 3 + 4 > the 4 frames of the sample
    return song


@pytest.mark.parametrize("cls", _SAVE_WITH_VALIDATION)
def test_save_takes_validate_samples_as_a_keyword(cls) -> None:
    param = inspect.signature(cls.save).parameters.get("validate_samples")
    assert param is not None, f"{cls.__name__}.save() should accept validate_samples"
    assert param.kind is inspect.Parameter.KEYWORD_ONLY, "validate_samples should be keyword-only"
    assert param.default is False, "validate_samples should default to False"


@pytest.mark.parametrize("cls", _SAVE_WITH_VALIDATION)
def test_save_validate_samples_rejects_a_loop_past_the_end(cls, tmp_dir: str) -> None:
    song = _song_with_bad_loop(cls)
    out = os.path.join(tmp_dir, f"bad.{cls.__name__}")
    with pytest.raises(ValueError, match="Loop end"):
        song.save(out, validate_samples=True)
    assert not os.path.exists(out), "a refused save should write no file"


# Writers whose files store no loop running past the sample's end refuse one also without the flag
# (follow-up to #328); the others store it as it is.
_REFUSE_LOOP_PAST_THE_END = (STMSong, Composer669Song)


@pytest.mark.parametrize("cls", _SAVE_WITH_VALIDATION)
def test_save_without_validate_samples_still_writes(cls, tmp_dir: str) -> None:
    song = _song_with_bad_loop(cls)
    out = os.path.join(tmp_dir, f"plain.{cls.__name__}")
    if cls in _REFUSE_LOOP_PAST_THE_END:
        with pytest.raises(ValueError, match=r"^Sample 1 loop \(3, 4\) runs past the sample's end \(4 frames\)\.$"):
            song.save(out)
        assert not os.path.exists(out)
        return
    song.save(out)               # the loop is only checked when the flag asks for it
    assert os.path.exists(out)


def test_protracker_resize_pattern_checks_the_sequence_index() -> None:
    song = MODSong()
    song.add_pattern()
    song.resize_pattern(0, 64)   # a valid position still passes
    with pytest.raises(IndexError, match="Invalid sequence index"):
        song.resize_pattern(len(song.pattern_seq), 64)


def test_mtm_resize_pattern_checks_the_sequence_index() -> None:
    song = MTMSong()
    song.set_n_channels(4)
    song.add_pattern()
    song.resize_pattern(0, song.rows_per_pattern)
    with pytest.raises(IndexError, match="Invalid sequence index"):
        song.resize_pattern(len(song.pattern_seq), song.rows_per_pattern)


def test_669_order_limit_is_the_shared_scream_tracker_limit() -> None:
    # MAX_ORDERS stays public (like MAX_PATTERNS); the shared checks read _MAX_ORDERS, the same limit.
    assert Composer669Song.MAX_ORDERS == Composer669Song._MAX_ORDERS == 128, "669 stores 128 orders"
    song = Composer669Song()
    song.set_sequence([0] * 128)
    with pytest.raises(ValueError, match="128"):
        song.set_sequence([0] * 129)
    with pytest.raises(ValueError, match="128"):
        song.add_to_sequence(0)


@pytest.mark.parametrize("cls", [MODSong, MTMSong])
def test_resize_pattern_still_takes_the_old_keyword(cls) -> None:
    song = cls()
    if not song.pattern_seq:
        song.add_pattern()
    with pytest.warns(DeprecationWarning, match="resize_pattern\\(pattern=...\\) is deprecated") as record:
        song.resize_pattern(pattern=0, n_rows=64)
    assert record[0].filename == __file__
    with pytest.raises(TypeError, match="both 'pattern' and 'sequence_idx'"):
        song.resize_pattern(pattern=0, sequence_idx=0, n_rows=64)


# set_sample_loop takes integer loop points everywhere (#172) -------------------------

_LOOP_FORMATS = [MODSong, MTMSong, DIGISong, OKTSong, SFXSong, STPSong, S3MSong, STMSong, STXSong, Composer669Song,
                 FARSong, PTMSong, ULTSong, ITSong, XMSong, IMFSong, MPTMSong, DBMSong, MDLSong, AMSSong, MEDSong]


def _looped(cls):
    """A song with a 16-frame sample and a call that sets its loop: ``loop(start, length)``."""
    song = cls()
    if cls in (XMSong, IMFSong, MDLSong, AMSSong):
        inst = song.new_instrument()
        song.load_sample_from_raw(inst, bytes(16), 1)
        return song, lambda start, length: song.set_sample_loop(inst, 1, start, length)
    if cls in (ITSong, MPTMSong, DBMSong):
        idx = song.load_sample_from_raw(bytes(16), 1)
    else:
        song.set_sample_pcm(1, bytes(16))
        idx = 1
    return song, lambda start, length: song.set_sample_loop(idx, start, length)


@pytest.mark.parametrize("cls", _LOOP_FORMATS, ids=lambda c: c.__name__)
def test_set_sample_loop_refuses_bools_and_floats(cls) -> None:
    song, loop = _looped(cls)
    for start, length in ((True, 4), (0, False), (2.0, 4), (0, 4.0)):
        with pytest.raises(TypeError, match="integers"):
            loop(start, length)


@pytest.mark.parametrize("cls", _LOOP_FORMATS, ids=lambda c: c.__name__)
def test_set_sample_loop_takes_numpy_integers(cls) -> None:
    np = pytest.importorskip("numpy")
    _, loop = _looped(cls)
    loop(np.int64(2), np.int16(4))


def test_other_loop_setters_refuse_bools() -> None:
    mod = MODSong()
    mod.set_sample_pcm(1, bytes(16))
    with pytest.raises(TypeError):
        mod.set_sample_loop_bytes(1, True, 4)
    it = ITSong()
    idx = it.load_sample_from_raw(bytes(16), 1)
    with pytest.raises(TypeError):
        it.set_sample_sustain_loop(idx, 0, False)
    sfx = SFXSong()
    sfx.set_sample_pcm(1, bytes(16))
    sfx.get_sample(1).waveform.extend(bytes(SFXSong.MAX_SAMPLE_BYTES))   # too long to store without a loop
    with pytest.raises(TypeError):                               # the type is checked first
        sfx.set_sample_loop(1, 0, False)
