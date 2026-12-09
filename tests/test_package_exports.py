"""The package's exports are explicit, and its submodules import each other directly (#103)."""
from __future__ import annotations

import random
import re
import shutil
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


def test_any_import_order_in_init_works(tmp_path: Path) -> None:
    text = (PACKAGE / "__init__.py").read_text()
    statements = re.findall(r"^from \.\w+ import (?:\([^)]*\)|.*)$", text, re.M)
    rest = text
    for statement in statements:
        rest = rest.replace(statement + "\n", "", 1)
    for seed in range(5):
        work = tmp_path / str(seed)
        shutil.copytree(PACKAGE, work / "nodmod", ignore=shutil.ignore_patterns("__pycache__"))
        shuffled = statements[:]
        random.Random(seed).shuffle(shuffled)
        (work / "nodmod" / "__init__.py").write_text("\n".join(shuffled) + "\n" + rest)
        result = subprocess.run([sys.executable, "-I", "-c",
                                 f"import sys; sys.path.insert(0, {str(work)!r}); import nodmod; nodmod.MODSong()"],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
