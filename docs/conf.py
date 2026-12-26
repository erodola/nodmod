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
    import typing
    bounds: dict[str, set[str]] = {}
    # Resolve public classes before inspecting their defining modules. Some
    # formats initialize their mixins as part of importing the class.
    classes = [getattr(nodmod, name) for name in nodmod.__all__]
    for module in {sys.modules[cls.__module__] for cls in classes if isinstance(cls, type)}:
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


_SPLIT_MIXIN = re.compile(r'_[A-Z]\w*(Timing|Loader|Writer)Mixin|_Song(Query|Edit|Samples)Mixin')


def _split_parts(cls) -> list:
    """A class whose code is split into mixins (``class MEDSong(_MEDTimingMixin, _MEDLoaderMixin,
    _MEDWriterMixin, ...)``, ``class Song(_SongQueryMixin, _SongTimingMixin, _SongEditMixin, _SongSamplesMixin,
    ...)``): the class and those mixins, in the order their members are listed. Other classes: the class alone."""
    return [cls, *(base for base in cls.__bases__ if _SPLIT_MIXIN.fullmatch(base.__name__))]


def _source_order(owner, name: str) -> int | None:
    """Where ``owner`` defines ``name`` in its module's source (as autodoc's ``bysource`` order reads it), or
    None."""
    from sphinx.pycode import ModuleAnalyzer
    try:
        analyzer = ModuleAnalyzer.for_module(owner.__module__)
        analyzer.analyze()
    except Exception:
        return None
    return analyzer.tagorder.get(f'{owner.__qualname__}.{name}')


def _sort_split_members(sort_members):
    """``member-order: bysource`` for classes split into mixins: the class's own members in their source
    order, then those of its mixins in theirs, then the inherited ones, as autodoc lists the members of a
    class defined in one piece."""
    def sort(documenters, order, **kwargs):
        documenters = sort_members(documenters, order, **kwargs)
        cls = getattr(kwargs.get('props'), '_obj', None)
        parts = _split_parts(cls) if order == 'bysource' and isinstance(cls, type) else []
        if len(parts) < 2:
            return documenters

        def key(entry):
            name = entry[0].name
            owner = next((c for c in cls.__mro__ if name in vars(c)), None)
            at = _source_order(owner, name) if owner in parts else None
            return (1, 0, 0) if at is None else (0, parts.index(owner), at)
        return sorted(documenters, key=key)
    return sort


def _filter_split_members(is_filtered):
    """``:inherited-members: Song`` for classes split into mixins: a member a mixin of ``Song`` defines (``iter_cells``
    of ``_SongQueryMixin``) counts as Song's own, so a format's page leaves it out, as it did when Song held it."""
    def filtered(member_name, *, member_cls, parent, inherited_members, get_attr):
        if isinstance(parent, type):
            owner = next((c for c in parent.__mro__ if member_name in vars(c)), None)
            for base in parent.__mro__[1:]:
                if base.__name__ in inherited_members and owner in _split_parts(base)[1:]:
                    return True
        return is_filtered(member_name, member_cls=member_cls, parent=parent, inherited_members=inherited_members,
                           get_attr=get_attr)
    return filtered


def _split_source(app, modname):
    """viewcode's tags for a module holding a mixin of a split class: the mixin's members also tagged as the
    class's (``MEDSong.save`` for ``_MEDWriterMixin.save``), so that the class's page
    links them to their source."""
    renames = {}
    for name in nodmod.__all__:
        cls = getattr(nodmod, name)
        if isinstance(cls, type):
            for part in _split_parts(cls)[1:]:
                if part.__module__ == modname:
                    renames[f'{part.__qualname__}.'] = f'{cls.__name__}.'
    if not renames:
        return None
    from sphinx.pycode import ModuleAnalyzer
    analyzer = ModuleAnalyzer.for_module(modname)
    tags = dict(analyzer.find_tags())
    for tag, value in list(tags.items()):
        for old, new in renames.items():
            if tag.startswith(old):
                tags.setdefault(new + tag[len(old):], value)
    return analyzer.code, tags


def setup(app):
    from sphinx.ext.autodoc._dynamic import _member_finder   # (sphinx 9: autodoc sorts members here)
    _member_finder._sort_members = _sort_split_members(_member_finder._sort_members)
    _member_finder._is_filtered_inherited_member = _filter_split_members(
        _member_finder._is_filtered_inherited_member)
    app.connect('viewcode-follow-imported', _skip_protocol_source)
    app.connect('viewcode-find-source', _split_source)
    app.connect('autodoc-process-signature', _show_class_typevars)
