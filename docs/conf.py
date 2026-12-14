"""Sphinx configuration for the nodmod documentation (https://erodola.github.io/nodmod/).

Build from the repository root, with warnings as errors:

    pip install -r docs/requirements.txt -e .
    sphinx-build -W --keep-going -b html docs docs/_build/html
"""

from __future__ import annotations

import os
import re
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


def _class_typevars() -> dict[str, str]:
    """The private ``TypeVar``s of nodmod's modules bound to one of its classes, as that class.

    ``copy(self: _MODSongT) -> _MODSongT`` returns the song's own class: it shows as ``copy() -> MODSong``
    instead of the private name. A name bound to different classes in two modules is left as it is.
    """
    import importlib
    import pkgutil
    import typing
    bounds: dict[str, set[str]] = {}
    for info in pkgutil.iter_modules(nodmod.__path__):
        module = importlib.import_module(f'nodmod.{info.name}')
        for name, value in vars(module).items():
            if name.startswith('_') and isinstance(value, typing.TypeVar):
                bound = value.__bound__
                bound_name = getattr(bound, '__forward_arg__', getattr(bound, '__name__', None))
                if bound_name in nodmod.__all__:
                    bounds.setdefault(name, set()).add(f'nodmod.{bound_name}')
    return {name: targets.pop() for name, targets in sorted(bounds.items()) if len(targets) == 1}


_CLASS_TYPEVARS = _class_typevars()
# File arguments show their alias (documented in api/types), not its expanded union; copy() its class
# (where annotations stay strings: see _show_class_typevars for the others).
autodoc_type_aliases = {
    'FilePath': 'nodmod.types.FilePath',
    'FileSource': 'nodmod.types.FileSource',
    'FileTarget': 'nodmod.types.FileTarget',
    **_CLASS_TYPEVARS,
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


_TYPEVAR_NAME = re.compile(r'(?<![\w.])~?(?:nodmod\.\w+\.)?(_\w+)')


def _show_class_typevars(app, what, name, obj, options, signature, return_annotation):
    """Signatures naming a private ``TypeVar`` of :func:`_class_typevars` show its class instead.

    autodoc_type_aliases applies to annotations kept as strings (``from __future__ import
    annotations``) only; in a module without it, ``copy() -> _XMSongT`` reaches autodoc as the
    ``TypeVar`` itself.
    """
    def shown(text):
        return text and _TYPEVAR_NAME.sub(lambda m: _CLASS_TYPEVARS.get(m.group(1), m.group(0)), text)
    return shown(signature), shown(return_annotation)


def setup(app):
    app.connect('viewcode-follow-imported', _skip_protocol_source)
    app.connect('autodoc-process-signature', _show_class_typevars)
