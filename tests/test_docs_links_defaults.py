"""What the README and the API docs show of the loading functions (#338)."""

from __future__ import annotations

from pathlib import Path
import inspect
import os

import nodmod
from nodmod import _containers


def test_signature_defaults_are_the_default_limit() -> None:
    # The docs show the default as written (autodoc_preserve_defaults), so it is spelled as a value (#338).
    for function in (nodmod.load_song, nodmod.load_song_from_bytes, nodmod.probe_file, nodmod.probe_bytes,
                     nodmod.detect_format, nodmod.detect_format_from_bytes):
        default = inspect.signature(function).parameters['max_uncompressed_size'].default
        assert default == _containers.DEFAULT_LIMIT, function.__name__


def test_readme_links_are_absolute() -> None:
    # PyPI shows the README: a link relative to the repository goes nowhere there (#338).
    readme = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'README.md')
    text = Path(readme).read_text(encoding='utf-8')
    assert '](docs/' not in text
    assert 'https://erodola.github.io/nodmod/usage.html#compressed-modules' in text
