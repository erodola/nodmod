"""The registry of the module formats nodmod reads.

One entry per format: its name (as ``load_song`` and ``detect_format`` give it), its Song class, its
file extensions and its probe. ``loader._SONG_TYPES``, the probe tables of ``probe.py``, the extension
fallback of detection and the extension list of the local corpus tests are built from it. Detection
itself, which looks at the file's contents, is an ordered rule list in ``probe.py``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .song import Song

__all__ = ['FORMATS', 'BY_NAME', 'EXTENSIONS', 'FormatSpec']

ProbeKind = Literal['head', 'seeking', 'whole']


@dataclass(frozen=True)
class FormatSpec:
    """One module format.

    ``extensions`` are the suffixes the extension fallback of detection takes it by (``str.endswith``:
    a bare ``.mod`` name matches too); MOD's also name the files detection checks for an untagged
    15-sample Soundtracker module (``.mod``, ``.stk``, ``.m15``). ``probe`` names a function in the module selected by
    ``probe_kind``: ``'head'`` (given the module's first 64 KiB, or all of it when its header check fails
    there), ``'seeking'`` (reads the headers the module's tables point to) or ``'whole'`` (given the whole
    module, which it loads, into the Song ``load_song`` returns).
    """

    name: str
    module: str
    song_class: str
    extensions: tuple[str, ...]
    probe: str
    probe_kind: ProbeKind

    def load_class(self) -> type[Song]:
        """The format's Song class (its module imported on first use)."""
        cls: type[Song] = getattr(importlib.import_module(f'.{self.module}', __package__), self.song_class)
        return cls


# In the order the extension fallback of detection tries them.
FORMATS: tuple[FormatSpec, ...] = (
    FormatSpec('mod', 'modsong', 'MODSong', ('.mod', '.stk', '.m15'), '_probe_mod', 'head'),
    FormatSpec('xm', 'xmsong', 'XMSong', ('.xm',), '_probe_xm', 'seeking'),
    FormatSpec('s3m', 's3msong', 'S3MSong', ('.s3m',), '_probe_s3m', 'seeking'),
    FormatSpec('it', 'itsong', 'ITSong', ('.it',), '_probe_it', 'seeking'),
    FormatSpec('mptm', 'mptmsong', 'MPTMSong', ('.mptm',), '_probe_mptm', 'seeking'),
    FormatSpec('stm', 'stmsong', 'STMSong', ('.stm',), '_probe_stm', 'head'),
    FormatSpec('stx', 'stxsong', 'STXSong', ('.stx',), '_probe_stx', 'head'),
    FormatSpec('mtm', 'mtmsong', 'MTMSong', ('.mtm',), '_probe_mtm', 'head'),
    FormatSpec('669', 'composer669song', 'Composer669Song', ('.669',), '_probe_669', 'head'),
    FormatSpec('digi', 'digisong', 'DIGISong', ('.digi',), '_probe_digi', 'head'),
    FormatSpec('okt', 'oktsong', 'OKTSong', ('.okt', '.okta'), '_probe_okt', 'head'),
    FormatSpec('sfx', 'sfxsong', 'SFXSong', ('.sfx', '.sfx2', '.mms'), '_probe_sfx', 'head'),
    FormatSpec('ptm', 'ptmsong', 'PTMSong', ('.ptm',), '_probe_ptm', 'head'),
    FormatSpec('far', 'farsong', 'FARSong', ('.far',), '_probe_far', 'head'),
    FormatSpec('stp', 'stpsong', 'STPSong', ('.stp',), '_probe_stp', 'head'),
    FormatSpec('ult', 'ultsong', 'ULTSong', ('.ult',), '_probe_ult', 'head'),
    FormatSpec('imf', 'imfsong', 'IMFSong', ('.imf',), '_probe_imf', 'head'),
    FormatSpec('dbm', 'dbmsong', 'DBMSong', ('.dbm',), '_probe_dbm', 'seeking'),
    FormatSpec('mdl', 'mdlsong', 'MDLSong', ('.mdl',), '_probe_mdl', 'whole'),
    FormatSpec('ams', 'amssong', 'AMSSong', ('.ams',), '_probe_ams', 'whole'),
    FormatSpec('dsm', 'dsmsong', 'DSMSong', ('.dsm',), '_probe_dsm', 'seeking'),
    FormatSpec('gdm', 'gdmsong', 'GDMSong', ('.gdm',), '_probe_gdm', 'seeking'),
    FormatSpec('amf', 'amfsong', 'AMFSong', ('.amf',), '_probe_amf', 'seeking'),
    FormatSpec('psm', 'psmsong', 'PSMSong', ('.psm',), '_probe_psm', 'seeking'),
    FormatSpec('dtm', 'dtmsong', 'DTMSong', ('.dtm',), '_probe_dtm', 'seeking'),
    FormatSpec('dsym', 'dsymsong', 'DSymSong', ('.dsym', '.dsyn', '.dysn'), '_probe_dsym', 'seeking'),
    FormatSpec('gtk', 'graoumfsong', 'GTKSong', ('.gtk',), '_probe_gtk', 'seeking'),
    FormatSpec('gt2', 'graoumfsong', 'GT2Song', ('.gt2',), '_probe_gt2', 'seeking'),
    FormatSpec('med', 'medsong', 'MEDSong', ('.med', '.mmd0', '.mmd1', '.mmd2', '.mmd3', '.mmdc'), '_probe_med',
               'seeking'),
)

BY_NAME: dict[str, FormatSpec] = {spec.name: spec for spec in FORMATS}

# Every extension a format is taken by.
EXTENSIONS: frozenset[str] = frozenset(ext for spec in FORMATS for ext in spec.extensions)
