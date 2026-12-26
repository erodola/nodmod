"""Structured snapshots and Standard MIDI files for one song."""
from __future__ import annotations

import base64
import json
import operator
from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any, cast

from . import _module_io
from ._pcm_codec import le_pcm_bytes
from .types import FileTarget, ITSample

if TYPE_CHECKING:
    from .song import Song


def _metadata(value: Any) -> Any:
    """Detach sequence and instrument settings, omitting audio and private file state."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, bytes):
        return list(value)
    if isinstance(value, (list, tuple)):
        return [_metadata(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _metadata(v) for k, v in value.items()}
    if hasattr(value, '__index__'):
        return operator.index(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _metadata(asdict(value))
    return {k: _metadata(v) for k, v in vars(value).items()
            if not k.startswith('_') and k not in ('sample', 'samples')}


def _samples(song: Song, audio: bool) -> list[dict[str, Any]]:
    result = []
    for view, sample in zip(song.iter_samples(), song._all_samples(), strict=True):
        item = _metadata(asdict(view))
        wide = getattr(sample, 'is_16bit', False)
        stereo = getattr(sample, 'is_stereo', False)
        item.update(sample_width=2 if wide else 1, n_channels=2 if stereo else 1)
        for field in ('loop_type', 'relative_note', 'c5speed', 'c2spd', 'rate', 'panning',
                      'volume_envelope', 'panning_envelope', 'pitch_envelope', 'last_note', 'transpose',
                      'use_panning', 'sustain_loop_start', 'sustain_loop_len', 'sustain_loop_type',
                      'volume_envelope_enabled', 'panning_envelope_enabled', 'pitch_envelope_enabled'):
            if hasattr(sample, field):
                item[field] = _metadata(getattr(sample, field))
        if audio:
            if isinstance(sample, ITSample):
                from ._it_save import _check_stereo
                _check_stereo(sample, view.sample_idx)
            planes = [sample.waveform]
            if stereo:
                right = sample.waveform_right
                if right is None and not len(sample.waveform):
                    right = sample.waveform
                if right is None or len(right) != len(sample.waveform):
                    raise ValueError(f'Sample {view.sample_idx} needs two equally long channels.')
                planes.append(right)
            item['pcm_base64'] = [base64.b64encode(le_pcm_bytes(plane, wide)).decode('ascii') for plane in planes]
        result.append(item)
    return result


class _SongExportMixin:
    """Outbound file formats shared by all songs."""

    def to_dict(self, *, include_waveforms: bool = False, include_empty_cells: bool = False,
                sequence_only: bool = False) -> dict[str, Any]:
        """Return a detached, JSON-compatible snapshot (schema version 1).

        Patterns hold nonempty stored cells in row and channel order. With
        sequence_only, include each referenced pattern once in first-use order.
        Set include_empty_cells for the full grid or include_waveforms for a
        list of base64 signed little-endian PCM channels per sample.
        """
        song = cast('Song', self)
        indices = dict.fromkeys(i for _, i in song._iter_pattern_entries(sequence_only))
        sequences = getattr(song, 'sequences', [])
        if sequence_only:
            for sequence in sequences:
                for i in sequence.pattern_seq:
                    if 0 <= i < len(song.patterns):
                        indices[i] = None
        patterns = []
        for index in indices:
            pattern = song.patterns[index]
            cells = []
            for row, channel, note in pattern._cells_by_row(every_cell=include_empty_cells):
                if include_empty_cells or not note.is_empty():
                    cell = _metadata(asdict(note._cell_view(None, index, row, channel)))
                    del cell['sequence_idx'], cell['pattern_idx']
                    cells.append(cell)
            patterns.append(dict(pattern_idx=index, n_rows=pattern.n_rows, n_channels=pattern.n_channels, cells=cells))
        envelopes = {k: _metadata(getattr(song, k)) for k in
                     ('volume_envelopes', 'panning_envelopes', 'pitch_envelopes') if hasattr(song, k)}
        return dict(schema_version=1, format=song.file_extension, songname=song.songname, artist=song.artist,
                    message=getattr(song, 'message', getattr(song, 'annotation', '')), n_channels=song.n_channels,
                    default_speed=song.default_speed, default_tempo=song.default_tempo,
                    duration_seconds=song.get_song_duration(), pattern_seq=list(song.pattern_seq),
                    sequences=_metadata(sequences), current_sequence=getattr(song, 'current_sequence', None),
                    sections=_metadata(getattr(song, 'sections', [])), patterns=patterns,
                    samples=_samples(song, include_waveforms), instruments=_metadata(getattr(song, 'instruments', [])),
                    envelopes=envelopes)

    def to_json(self, *, include_waveforms: bool = False, include_empty_cells: bool = False,
                sequence_only: bool = False, indent: int | None = None) -> str:
        """Return the snapshot from :meth:`to_dict` as JSON with optional indentation."""
        snapshot = self.to_dict(include_waveforms=include_waveforms, include_empty_cells=include_empty_cells,
                                sequence_only=sequence_only)
        return json.dumps(snapshot, indent=indent, allow_nan=False)

    def to_midi(self, *, ppq: int = 480, channel_mode: str = 'by_channel') -> bytes:
        """Export played notes and tempo changes as a type 1 Standard MIDI File.

        Group by tracker channel or instrument ('by_channel' or 'by_instrument').
        ppq sets ticks per quarter note (1 to 32767). Notes outside MIDI pitch
        range are omitted. Sample audio, patches and effect automation are absent.
        """
        from ._midi import encode
        return encode(cast('Song', self), ppq, channel_mode)

    def save_midi(self, target: FileTarget, *, ppq: int = 480, channel_mode: str = 'by_channel') -> None:
        """Write :meth:`to_midi` to a path or writable binary stream."""
        _module_io.write(target, self.to_midi(ppq=ppq, channel_mode=channel_mode))
