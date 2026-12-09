"""render() works in a private temporary folder and touches no other file (#91)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from nodmod import MODSong
from .test_helpers import assert_true


@pytest.fixture
def fake_openmpt(monkeypatch):
    """Stand in for openmpt123: write ``<module>.wav`` next to the module, as ``--render`` does."""
    calls = []

    def run(args, **kwargs):
        calls.append(list(args))
        module = args[1]
        assert_true(Path(module).is_file(), "the module is saved before rendering")
        Path(module + ".wav").write_bytes(b"RIFF fake wav")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_render_leaves_a_module_with_the_same_name_alone(tmp_path: Path, fake_openmpt) -> None:
    original = tmp_path / "song.mod"
    original.write_bytes(b"the user's module")
    out = tmp_path / "song.wav"
    MODSong().render(str(out))
    assert_true(original.read_bytes() == b"the user's module", "not overwritten, not deleted")
    assert_true(out.read_bytes() == b"RIFF fake wav", "the WAV is written")
    assert_true(sorted(p.name for p in tmp_path.iterdir()) == ["song.mod", "song.wav"], "nothing left behind")
    assert_true(not Path(fake_openmpt[0][1]).parent.exists(), "the temporary folder is removed")


def test_render_keeps_the_module_only_when_asked(tmp_path: Path, fake_openmpt) -> None:
    out = tmp_path / "song.wav"
    MODSong().render(str(out), cleanup=False)
    kept = tmp_path / "song.mod"
    assert_true(kept.is_file() and out.is_file(), "cleanup=False keeps the module next to the WAV")
    with pytest.raises(FileExistsError, match="song.mod"):
        MODSong().render(str(out), cleanup=False)          # and never overwrites one


def test_failed_render_keeps_the_previous_wav(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "song.wav"
    out.write_bytes(b"previous render")

    def fail(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        MODSong().render(str(out))
    assert_true(out.read_bytes() == b"previous render", "replaced only after a successful render")
