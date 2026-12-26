"""Check built distributions before they ship (#186): what CI runs on every PR and the publish workflow before uploading.

Usage, from the repository root, after ``python -m build``::

    python .github/scripts/check_dist.py dist [--typecheck]

It checks that the wheel and the sdist each hold ``nodmod/py.typed`` and carry the version in
``pyproject.toml``. Then it installs the wheel into a fresh virtual environment and, from outside the
source tree, imports the installed copy, finds its ``py.typed`` and runs ``tests/typing_smoke.py``
(load, probe, save and ``to_bytes`` on the bundled music). With ``--typecheck`` it also installs mypy
into that environment and type-checks ``tests/typing_smoke.py`` against the installed wheel.
Standard library only; works on Linux, macOS and Windows.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MYPY = "mypy==2.4.1"                        # the version pyproject.toml's [tool.mypy] section names


def project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib
        version = tomllib.loads(text).get("project", {}).get("version")
    else:                                   # Python 3.10 has no tomllib: the [project] table's version line
        project = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
        match = re.search(r'^version\s*=\s*"([^"]+)"', project.group(1) if project else "", re.MULTILINE)
        version = match.group(1) if match else None
    if not isinstance(version, str):
        sys.exit("check_dist: no [project] version in pyproject.toml")
    return version


def only(dist: Path, pattern: str) -> Path:
    found = sorted(dist.glob(pattern))
    if len(found) != 1:
        sys.exit(f"check_dist: expected one {pattern} in {dist}, found {[p.name for p in found]}")
    return found[0]


def run(*args: str | Path, cwd: Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], cwd=cwd, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dist", type=Path, help="the folder python -m build wrote to")
    parser.add_argument("--typecheck", action="store_true", help=f"also type-check tests/typing_smoke.py ({MYPY})")
    options = parser.parse_args()
    dist = options.dist.resolve()
    version = project_version()

    wheel, sdist = only(dist, "nodmod-*.whl"), only(dist, "nodmod-*.tar.gz")
    if not wheel.name.startswith(f"nodmod-{version}-") or sdist.name != f"nodmod-{version}.tar.gz":
        sys.exit(f"check_dist: {wheel.name} and {sdist.name} are not both version {version} (pyproject.toml)")
    with zipfile.ZipFile(wheel) as zf:
        if "nodmod/py.typed" not in zf.namelist():
            sys.exit(f"check_dist: {wheel.name} has no nodmod/py.typed")
    with tarfile.open(sdist) as tf:
        for name in tf.getnames():
            if set(name.split('/')[1:]) & {'datasets', 'prototypes', 'plans'}:
                sys.exit(f"check_dist: local asset included in sdist: {name}")
        if f"nodmod-{version}/src/nodmod/py.typed" not in tf.getnames():
            sys.exit(f"check_dist: {sdist.name} has no src/nodmod/py.typed")
    print(f"py.typed is in {wheel.name} and {sdist.name}")

    # ignore_cleanup_errors: Windows can hold on to files of a just-finished process.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env = Path(tmp) / "venv"
        venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(env)
        python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        run(python, "-m", "pip", "install", "-q", "--no-index", wheel, cwd=Path(tmp))
        check = (
            "import importlib.resources, pathlib, sys, nodmod\n"
            "where = pathlib.Path(nodmod.__file__).resolve()\n"
            "assert pathlib.Path(sys.prefix).resolve() in where.parents, f'nodmod imported from {where}'\n"
            "assert importlib.resources.files('nodmod').joinpath('py.typed').is_file(), 'no py.typed installed'\n"
            f"assert nodmod.__version__ == {version!r}, nodmod.__version__\n"
            "print('installed', nodmod.__version__, 'at', where.parent)\n"
        )
        # -I: neither the source tree nor the current folder is on sys.path, so only the installed wheel imports.
        run(python, "-I", "-c", check, cwd=Path(tmp))
        run(python, "-I", ROOT / "tests" / "typing_smoke.py", cwd=Path(tmp))
        if options.typecheck:
            run(python, "-m", "pip", "install", "-q", MYPY, cwd=Path(tmp))
            # From the temporary folder, with pyproject.toml's [tool.mypy], a cache of its own and no
            # MYPYPATH, so nodmod resolves to the installed wheel and the checkout is left as it was.
            clean = {k: v for k, v in os.environ.items() if k != "MYPYPATH"}
            run(python, "-m", "mypy", "--config-file", ROOT / "pyproject.toml", "--cache-dir", Path(tmp) / "mypy_cache",
                "--python-executable", python, ROOT / "tests" / "typing_smoke.py", cwd=Path(tmp), env=clean)
    print("check_dist: ok")


if __name__ == "__main__":
    main()
