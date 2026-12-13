"""Sphinx configuration for the nodmod documentation (https://erodola.github.io/nodmod/).

Build from the repository root, with warnings as errors:

    pip install -r docs/requirements.txt -e .
    sphinx-build -W --keep-going -b html docs docs/_build/html
"""

from __future__ import annotations

import os
import sys

# Document the source tree even when nodmod is not installed.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import nodmod  # noqa: E402

project = 'nodmod'
author = 'Emanuele Rodolà'
copyright = '2025-2026, Emanuele Rodolà'
release = nodmod.__version__
version = release

extensions = [
    'myst_parser',
    'sphinx.ext.autodoc',
    'sphinx.ext.viewcode',
]

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}
root_doc = 'index'
exclude_patterns = ['_build', 'requirements.txt']

# MyST: GitHub-style anchors for "#section" links in the Markdown pages.
myst_heading_anchors = 3
myst_enable_extensions = ['colon_fence']

# autodoc: the docstrings are reST (:param:, :return:, :class:), rendered as written.
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'show-inheritance': True,
}
autodoc_typehints = 'signature'
# File arguments show their alias (documented in api/types), not its expanded union.
autodoc_type_aliases = {
    'FilePath': 'nodmod.types.FilePath',
    'FileSource': 'nodmod.types.FileSource',
    'FileTarget': 'nodmod.types.FileTarget',
    '_ITSongT': 'nodmod.ITSong',     # ITSong.copy() returns the song's own class (MPTM's page lists its own members)
}
python_use_unqualified_type_names = True
autodoc_preserve_defaults = True
add_module_names = False
python_display_short_literal_types = True

html_baseurl = 'https://erodola.github.io/nodmod/'
html_theme = 'furo'
html_title = f'nodmod {release}'
html_show_sourcelink = False
html_theme_options = {
    'source_repository': 'https://github.com/erodola/nodmod/',
    'source_branch': 'main',
    'source_directory': 'docs/',
}


# Objects documented under their submodule's name (``nodmod.types.X``, ``nodmod.medsong.X``) rather than as
# ``nodmod.X``, as the rest of their module is.
_SUBMODULE_DOCUMENTED = {
    'nodmod.types': ('BinaryReader', 'BinaryWriter'),
    'nodmod.medsong': ('tempo_to_bpm',),
}


def _skip_protocol_source(app, modname, fullname):
    """No [source] page links for objects documented under their submodule's name.

    viewcode links a module's source back to its docs under one name per module, taken from the
    first object documented from it; types.py's other classes are documented as ``nodmod.X``, the
    protocols as ``nodmod.types.X`` (and medsong's ``tempo_to_bpm`` as ``nodmod.medsong.X``), so
    their back-links would miss their anchors.
    """
    if fullname.split('.')[0] in _SUBMODULE_DOCUMENTED.get(modname, ()):
        return 'nodmod'          # the package, which does not define them: viewcode makes no link
    return None


def setup(app):
    app.connect('viewcode-follow-imported', _skip_protocol_source)
