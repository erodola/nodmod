"""Cross-format API parity: ``save(validate_samples=)``, ``resize_pattern`` and the 669 order limit (#164)."""
from __future__ import annotations

import inspect
import os

import pytest

from nodmod import Composer669Song, FARSong, MODSong, MTMSong, PTMSong, S3MSong, STMSong, STXSong


_SAVE_WITH_VALIDATION = [S3MSong, STMSong, STXSong, Composer669Song, PTMSong, FARSong]


def _song_with_bad_loop(cls):
    song = cls()
    song.add_pattern()
    idx = song.load_sample_from_raw([0.0, 0.1, -0.1, 0.0], 1)
    smp = song.get_sample(idx)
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


@pytest.mark.parametrize("cls", _SAVE_WITH_VALIDATION)
def test_save_without_validate_samples_still_writes(cls, tmp_dir: str) -> None:
    song = _song_with_bad_loop(cls)
    out = os.path.join(tmp_dir, f"plain.{cls.__name__}")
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
