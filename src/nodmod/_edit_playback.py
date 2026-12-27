"""Shared playback safeguards for structural edits."""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

from .effects import _played_effect_letter, _winning_effect
from .playback import row_cells

if TYPE_CHECKING:
    from .itsong import ITSong
    from .song import Song
    from .types import Pattern


def mix_gain(song: Song) -> dict[str, int]:
    """Header settings that scale every attack, including on an otherwise empty grid."""
    fmt = song.file_extension
    if fmt == 'imf':
        return {'amplification': getattr(song, 'amplification')}
    if fmt in ('mod', 'digi'):
        # The mixer scales by channel count up to eight, with a two-channel floor for MOD.
        return {'mix channels': min(8, max(2 if fmt == 'mod' else 1, song.n_channels))}
    return {}


def check_grid_budget(songs: Iterable[Song], width: int = 0) -> None:
    """Bound additional cells allocated by editing sparse patterns as mutable grids."""
    extra = 0
    for song in songs:
        for pat in song.patterns:
            existing = pat.n_channels if pat._stored_cells() is None else 0
            extra += pat.n_rows * (max(width, pat.n_channels) - existing)
            if extra > 1_000_000:
                raise ValueError("the edit could expand pattern grids by over one million cells")


VolumeRow = tuple[tuple[str, int], ...]


class GlobalVolumes:
    """Volume commands a timing trace alone cannot verify.

    Some formats drop a whole cell depending on the preceding note, or
    resolve competing effect columns by moving commands to other channels.
    Read those commands once per played row, retaining pitch memory.
    """

    def __init__(self, song: Song):
        self.song: Any = song
        self.fmt = song.file_extension
        self.last: list[int | None] = [0] * song.n_channels
        self.slides: dict[int, int] = {}
        it = cast('ITSong', song) if self.fmt in ('it', 'mptm') else None
        self.ignore = it is not None and it.uses_instruments and it._ignores_unmapped_cells()
        self.loaded: dict[int, list[dict[int, tuple[str, int]]]] = {}

    def dbm_row(self, pat: Pattern, row: int) -> dict[int, tuple[str, int]]:
        from .dbmsong import _loaded_rows
        if id(pat) not in self.loaded:
            self.loaded[id(pat)] = _loaded_rows(self.song._pattern_stream(pat), pat.n_rows, pat.n_channels)
        return self.loaded[id(pat)][row]

    def read(self, pat: Pattern, row: int) -> VolumeRow:
        if self.fmt == 'dbm':
            fields = self.dbm_row(pat, row)
            return tuple(fields[ch] for ch in sorted(fields) if fields[ch][0] in ('GLOBALVOLUME', 'GLOBALVOLSLIDE'))
        if self.fmt not in ('it', 'mptm', 's3m', 'ams', 'mdl', 'imf'):
            return ()
        result = []
        for ch, note in row_cells(pat, row):
            if self.ignore and self.song._cell_is_ignored(note, ch, self.last):
                continue
            if not self.song._channel_plays_effects(ch):
                continue
            winner = _winning_effect(self.fmt, note)
            if winner is not None:
                if winner[0].startswith(('global_volume', 'globalvol')):
                    result.append(winner)
            elif (note.effect and (letter := _played_effect_letter(note.effect)) in ('V', 'W')
                  and letter in self.song.GLOBAL_EFFECTS):
                value = int(note.effect[1:], 16)
                if letter == 'W' and self.fmt in ('it', 'mptm'):
                    # A zero parameter can recall a previous part's slide.
                    if value:
                        self.slides[ch] = value
                    else:
                        value = self.slides.get(ch, 0)
                result.append((letter, value))
        return tuple(result)
