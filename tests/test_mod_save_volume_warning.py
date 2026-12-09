import warnings

import pytest

from nodmod import MODSong


def test_save_warns_on_volume_truncation_and_stays_quiet(tmp_path, capsys) -> None:
    song = MODSong()
    song.samples[0].volume = 100
    out_path = tmp_path / "truncated.mod"

    with pytest.warns(UserWarning, match="Truncating max sample volume from 100 to 64"):
        song.save(str(out_path))

    captured = capsys.readouterr()
    assert captured.out == "", "save() should not print the truncation warning to stdout"

    reloaded = MODSong()
    reloaded.load(str(out_path))
    assert reloaded.samples[0].volume == 64, "saved volume should be clamped to 64"


def test_save_without_truncation_is_silent(tmp_path) -> None:
    song = MODSong()
    song.samples[0].volume = 32
    out_path = tmp_path / "ok.mod"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        song.save(str(out_path))

    reloaded = MODSong()
    reloaded.load(str(out_path))
    assert reloaded.samples[0].volume == 32
