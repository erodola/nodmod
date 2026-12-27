"""Public package exports for nodmod tracker song types and format handlers."""

import typing as _typing
from importlib import import_module as _import_module

from . import _formats

if _typing.TYPE_CHECKING:
    from .types import (
        EnvelopePoint, ITEnvelope, ITInstrument, ITNote, ITSample, Instrument, MODNote, Note, Pattern, S3MNote,
        S3MSample, Sample, XMNote, XMSample,
    )
    from .song import Song
    from ._song_compact import CompactReport
    from ._musical_diff import musical_diff
    from ._concatenate import concatenate_songs
    from .views import MusicalDifference
    from .effects import (
        EffectInfo, EFFECT_CODES, decode_effect, decode_mod_effect, encode_mod_effect, format_named_effect,
        is_speed_effect, is_tempo_effect, merge_xy, split_xy,
    )
    from .views import (CellView, EffectView, LoopInfo, NoteEvent, PlaybackRowView, RowView, SampleView, SongDifference,
                        SongView, SubsongInfo)
    from .pcm import as_pcm, floats_to_pcm, pcm_to_floats, pcm_to_numpy
    from .probe import ProbeResult, detect_format, detect_format_from_bytes, probe_bytes, probe_file
    from .loader import load_song, load_song_from_bytes
    from .modsong import MODSong
    from .xmsong import XMSong
    from .s3msong import S3MSong
    from .itsong import ITSong
    from .stmsong import STMSong
    from .stxsong import STXSong
    from .mtmsong import MTMSong
    from .composer669song import Composer669Song
    from .digisong import DIGISong
    from .oktsong import OKTSong
    from .sfxsong import SFXSong
    from .ptmsong import PTMSong
    from .amfsong import AMFSong
    from .dsmsong import DSMSong
    from .dsymsong import DSymSong
    from .dtmsong import DTMSample, DTMSong
    from .graoumfsong import GT2Envelope, GT2Instrument, GT2Song, GTKSong
    from .gdmsong import GDMNote, GDMSong
    from .psmsong import PSMSequence, PSMSong
    from .farsong import FARSong
    from .stpsong import STPNote, STPSample, STPSong
    from .ultsong import ULTNote, ULTSong
    from .imfsong import IMFEnvelope, IMFInstrument, IMFNote, IMFSample, IMFSong
    from .mptmsong import MPTMSequence, MPTMSong
    from .dbmsong import DBMEnvelope, DBMInstrument, DBMNote, DBMSample, DBMSequence, DBMSong
    from .mdlsong import MDLEnvelope, MDLInstrument, MDLNote, MDLSample, MDLSong
    from .amssong import AMSEnvelope, AMSInstrument, AMSNote, AMSSample, AMSSong
    from .medsong import MEDNote, MEDSample, MEDSequence, MEDSong
    from .medsynth import MEDSynth
else:
    # Keep the actual objects in the package namespace once requested. In
    # particular, imports, pickling and isinstance all see the same classes.
    _exports = {spec.song_class: spec.module for spec in _formats.FORMATS}
    for _module, _names in {
        'types': 'EnvelopePoint ITEnvelope ITInstrument ITNote ITSample Instrument MODNote Note Pattern '
                 'S3MNote S3MSample Sample XMNote XMSample',
        'song': 'Song',
        '_song_compact': 'CompactReport',
        '_musical_diff': 'musical_diff',
        '_concatenate': 'concatenate_songs',
        'effects': 'EffectInfo EFFECT_CODES decode_effect decode_mod_effect encode_mod_effect format_named_effect '
                   'is_speed_effect is_tempo_effect merge_xy split_xy',
        'views': 'CellView EffectView LoopInfo NoteEvent PlaybackRowView RowView SampleView SongDifference '
                 'SongView SubsongInfo MusicalDifference',
        'pcm': 'as_pcm floats_to_pcm pcm_to_floats pcm_to_numpy',
        'probe': 'ProbeResult detect_format detect_format_from_bytes probe_bytes probe_file',
        'loader': 'load_song load_song_from_bytes',
        'stpsong': 'STPNote STPSample',
        'ultsong': 'ULTNote',
        'gdmsong': 'GDMNote',
        'dtmsong': 'DTMSample',
        'graoumfsong': 'GT2Envelope GT2Instrument',
        'psmsong': 'PSMSequence',
        'imfsong': 'IMFEnvelope IMFInstrument IMFNote IMFSample',
        'mptmsong': 'MPTMSequence',
        'dbmsong': 'DBMEnvelope DBMInstrument DBMNote DBMSample DBMSequence',
        'mdlsong': 'MDLEnvelope MDLInstrument MDLNote MDLSample',
        'amssong': 'AMSEnvelope AMSInstrument AMSNote AMSSample',
        'medsong': 'MEDNote MEDSample MEDSequence',
        'medsynth': 'MEDSynth',
    }.items():
        _exports.update(dict.fromkeys(_names.split(), _module))
    del _module, _names

    def __getattr__(name: str) -> _typing.Any:
        module = _exports.get(name)
        if module is not None:
            value = getattr(_import_module('.' + module, __name__), name)
            globals()[name] = value
            return value
        if name.isidentifier() and not name.startswith('__'):
            try:
                return _import_module('.' + name, __name__)
            except ModuleNotFoundError as exc:
                if exc.name != f'{__name__}.{name}':
                    raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        # Include the submodules previously imported at startup, even before
        # their first use. The MIDI encoder has always loaded on demand.
        from pkgutil import iter_modules
        modules = {m.name for m in iter_modules(__path__) if m.name != '_midi'}
        hidden = {'_exports', '_typing', '_import_module', '__getattr__', '__dir__', '_xm_validation',
                  '_it_layout', '_it_load', '_it_save', '_it_envelope',
                  '_probe_head', '_probe_med', '_probe_samples', '_probe_seeking', '_probe_whole'}
        return sorted((globals().keys() | set(__all__) | modules) - hidden)

__all__ = [
    'CompactReport',
    'MusicalDifference', 'musical_diff',
    'concatenate_songs',
    'AMSEnvelope', 'AMSInstrument', 'AMSNote', 'AMSSample', 'AMSSong', 'as_pcm', 'CellView', 'Composer669Song', 'DBMEnvelope', 'DBMInstrument', 'DBMNote', 'DBMSample',
    'DBMSequence', 'DBMSong', 'decode_effect', 'decode_mod_effect', 'detect_format', 'detect_format_from_bytes', 'DIGISong',
    'EFFECT_CODES', 'EffectInfo', 'EffectView', 'encode_mod_effect', 'EnvelopePoint', 'FARSong', 'floats_to_pcm',
    'format_named_effect', 'IMFEnvelope', 'IMFInstrument', 'IMFNote', 'IMFSample', 'IMFSong', 'Instrument', 'is_speed_effect', 'is_tempo_effect', 'ITEnvelope', 'ITInstrument', 'ITNote',
    'ITSample', 'ITSong', 'load_song', 'load_song_from_bytes', 'LoopInfo', 'MDLEnvelope', 'MDLInstrument', 'MDLNote', 'MDLSample', 'MDLSong', 'MEDNote', 'MEDSample', 'MEDSequence', 'MEDSong', 'MEDSynth', 'merge_xy', 'MODNote', 'MPTMSequence', 'MPTMSong', 'MODSong', 'MTMSong', 'Note', 'NoteEvent', 'OKTSong', 'Pattern',
    'pcm_to_floats', 'pcm_to_numpy', 'PlaybackRowView', 'probe_bytes', 'probe_file', 'ProbeResult', 'PTMSong', 'RowView', 'S3MNote',
    'AMFSong', 'DSMSong', 'GDMNote', 'GDMSong', 'PSMSequence', 'PSMSong',
    'DSymSong', 'DTMSample', 'DTMSong', 'GT2Envelope', 'GT2Instrument', 'GT2Song', 'GTKSong',
    'S3MSample', 'S3MSong', 'Sample', 'SampleView', 'SFXSong', 'Song', 'SongDifference', 'SongView', 'split_xy', 'STMSong',
    'STPNote', 'STPSample', 'STPSong', 'STXSong', 'SubsongInfo', 'ULTNote', 'ULTSong', 'XMNote', 'XMSample', 'XMSong',
]

__version__ = '1.4.0'
