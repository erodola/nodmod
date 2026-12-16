# Contributing to nodmod

Thanks for helping. Bug reports, fixes, test coverage, documentation and new tracker operations are all welcome; the [README](https://github.com/erodola/nodmod#contributing) lists the kinds of contribution that help most.

## Before you start

- **Check whether someone is already on it.** An issue that is assigned, or that shows a linked pull request, is being worked on. Comment there rather than starting a second fix.
- **Say you'd like to take it.** Comment on the issue and wait for a reply before putting in a lot of work. Issues in an open milestone are usually planned for the next release, so ask before picking one up.
- **Open an issue first** for a change that has none, unless it is a small documentation fix.

## How work is tracked

- When work on an issue starts, the issue is assigned. The pull request that fixes it names it (`Fixes #N`), so GitHub links the two and the link shows on the issue.
- A milestone's fixes collect on a feature branch, `feature/vX.Y.Z`. Its pull request is opened early as a draft and lists the issues it fixes.
- Issues close when the release is merged into `main` and published, not when their fix lands on the feature branch.

## Making a change

- Branch from `main`, keep one topic per pull request, and name the issue it fixes.
- Add tests that fail without your change.
- Add a line to the `[Unreleased]` section of [CHANGELOG.md](CHANGELOG.md), under `Fixed`, `Added`, `Changed` or `Deprecated`.
- Keep the public API compatible: don't reorder positional arguments, and rename only through a deprecation shim that keeps the old name working.
- Run the tests, the linter, the type checker and the docs build before you send it:

```bash
uv run --with pytest python -m pytest -q tests
uvx ruff check src tests benchmarks
uv run --with mypy==2.4.1 mypy src/nodmod
uv run --python 3.12 --with-requirements docs/requirements.txt sphinx-build -W --keep-going -b html docs docs/_build/html
```

`tests/test_local_corpus.py` runs the round-trip and timing checks on a folder of your own modules (`NODMOD_CORPUS_DIR=... pytest tests/test_local_corpus.py`; the timing check needs `openmpt123`).

## Reporting a bug

Include the nodmod version (`python -c "import nodmod; print(nodmod.__version__)"`), what you ran, and what happened. If a module loads, saves, times or renders wrong, attach it or say where to find it.
