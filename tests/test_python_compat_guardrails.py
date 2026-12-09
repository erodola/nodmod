from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .test_helpers import assert_true


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _run_subprocess(script: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) if not pythonpath else f"{SRC}{os.pathsep}{pythonpath}"
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


# audioop is blocked too (Python 3.13+ has none; audioop-lts installs it), except on
# 3.10, whose own ``wave`` module imports it from the standard library.
_BLOCK_AUDIO_PACKAGES = r"""
import builtins
import sys

real_import = builtins.__import__
blocked = ("pydub", "pyaudioop") + (("audioop",) if sys.version_info >= (3, 11) else ())

def guard(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in blocked:
        raise ModuleNotFoundError(f"No module named {name!r}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guard
"""


def test_import_needs_no_audio_packages() -> None:
    result = _run_subprocess(_BLOCK_AUDIO_PACKAGES + "import nodmod\nprint('import-ok')\n")
    assert_true(result.returncode == 0 and "import-ok" in result.stdout,
                f"import nodmod without pydub/audioop.\nstdout={result.stdout}\nstderr={result.stderr}")


def test_wav_sample_io_needs_no_audio_packages(tmp_path) -> None:
    """MOD and XM WAV load/save work with pydub and audioop unavailable (#96)."""
    script = _BLOCK_AUDIO_PACKAGES + f"""
import os
from nodmod import MODSong, XMSong
folder = {str(tmp_path)!r}
mod = MODSong()
mod.load_sample_from_raw([0.5, -0.5] * 500, 1, input_sr=22050)
mod.save_sample(1, os.path.join(folder, "mod.wav"), force_sample_rate=44100)
idx, smp = MODSong().load_sample(os.path.join(folder, "mod.wav"))
xm = XMSong()
inst = xm.new_instrument("Guard")
xm.load_sample(inst, os.path.join(folder, "mod.wav"))
xm.save_sample(inst, 1, os.path.join(folder, "xm.wav"))
print("wav-ok", len(smp.waveform))
"""
    result = _run_subprocess(script)
    assert_true(result.returncode == 0 and "wav-ok" in result.stdout,
                f"WAV sample I/O without pydub/audioop.\nstdout={result.stdout}\nstderr={result.stderr}")
