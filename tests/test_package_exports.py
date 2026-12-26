"""The package's exports are explicit, and its submodules import each other directly (#103)."""
from __future__ import annotations

import re
import subprocess
import sys
import types
from pathlib import Path

import nodmod

PACKAGE = Path(nodmod.__file__).parent


def test_star_import_gives_exactly_the_public_api() -> None:
    namespace: dict = {}
    exec("from nodmod import *", namespace)
    namespace.pop("__builtins__")
    assert sorted(namespace) == sorted(nodmod.__all__)
    assert len(set(nodmod.__all__)) == len(nodmod.__all__)
    assert not [n for n in nodmod.__all__ if isinstance(getattr(nodmod, n), types.ModuleType)]
    for name in ("load_song", "MODSong", "XMSong", "S3MSong", "ITSong", "Sample", "Note", "EFFECT_CODES",
                 "probe_file", "pcm_to_floats", "SampleView"):
        assert name in nodmod.__all__, name
    assert nodmod.MODNote is nodmod.Note
    assert nodmod.types.Sample is nodmod.Sample          # submodules stay reachable as attributes


def test_no_submodule_imports_the_package_itself() -> None:
    offenders = [f"{path.name}: {line.strip()}" for path in sorted(PACKAGE.glob("*.py"))
                 for line in path.read_text().splitlines()
                 if re.match(r"\s*(from nodmod[ .]|import nodmod\b)", line)]
    assert offenders == []


def _cold(code: str) -> None:
    setup = f"import sys; sys.path.insert(0, {str(PACKAGE.parent)!r}); import nodmod\n"
    result = subprocess.run([sys.executable, "-I", "-c", setup + code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_root_and_loader_defer_format_classes() -> None:
    _cold("""
names = dir(nodmod)
assert set(nodmod.__all__) <= set(names)
assert 'nodmod.song' not in sys.modules
from nodmod import loader, _formats
assert set(loader._SONG_TYPES) == set(_formats.BY_NAME)
assert not any('nodmod.' + spec.module in sys.modules for spec in _formats.FORMATS)
from nodmod import XMSong
assert XMSong is nodmod.xmsong.XMSong is loader._SONG_TYPES['xm']
assert 'nodmod.itsong' not in sys.modules
assert 'numpy' not in sys.modules
assert dir(nodmod) == names
assert not hasattr(nodmod, 'NoSuchSong')
""")


def test_every_format_can_be_the_first_import() -> None:
    from nodmod import _formats
    for spec in _formats.FORMATS:
        _cold(f"""
from nodmod.{spec.module} import {spec.song_class}
assert nodmod.{spec.song_class} is {spec.song_class}
assert type(nodmod.load_song_from_bytes({spec.song_class}().to_bytes())) is {spec.song_class}
""")


def test_probe_can_be_first_use(tmp_path: Path) -> None:
    path = tmp_path / 'first.xm'
    path.write_bytes(nodmod.XMSong().to_bytes())
    _cold(f"assert nodmod.probe_file({str(path)!r}).supported")


def test_inspection_can_be_first_use() -> None:
    _cold("import inspect; inspect.getmembers(nodmod)")
