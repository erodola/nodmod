"""``nodmod.__version__`` is the version pyproject.toml builds."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nodmod

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pyproject_version() -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(text)["project"]["version"]
    # Python 3.10 has no tomllib: the ``version`` line of the [project] table.
    project = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
    assert project is not None, "pyproject.toml has no [project] table"
    found = re.search(r'^version\s*=\s*"([^"]+)"\s*$', project.group(1), re.MULTILINE)
    assert found is not None, "the [project] table has no version"
    return found.group(1)


def test_version_matches_pyproject() -> None:
    assert nodmod.__version__ == _pyproject_version()


def test_checkout_lock_matches_package() -> None:
    lock = PYPROJECT.with_name("uv.lock")
    if not lock.exists():  # source distributions omit the development lockfile
        return
    versions = re.findall(r'^name = "nodmod"\nversion = "([^"]+)"$', lock.read_text(encoding="utf-8"), re.MULTILINE)
    assert versions == [nodmod.__version__]
