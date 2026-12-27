"""Song's timing: playback rules, timestamps, played rows, durations, song info and ASCII dumps. A mixin of
:class:`~nodmod.Song`."""

import dataclasses
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Iterator, cast

from . import _note_events
from . import playback as _playback
from .playback import PlaybackTrace, PlayedRow, TimingRules, TimingSetup, row_notes, simulate
from .types import Note
from .views import NoteEvent, PlaybackRowView
from ._song_util import _parse_effect
from ._song_util import _index
from ._song_base import _SongBase

if TYPE_CHECKING:
    from .song import Song


class _SongTimingMixin(_SongBase):
    """Song's timing: playback rules, timestamps, played rows, durations, song info and ASCII dumps; composed into :class:`~nodmod.Song`."""

    # Tempo slides (T0x/T1x) change the tempo tick by tick, as in playback
    # (True). False times the whole row at the tempo reached at its end, a
    # length estimate (see ``TimingRules.tempo_slide_per_tick`` in nodmod.playback).
    # Every format's timing follows it (see :meth:`_timing_rules`).
    _SLIDE_TEMPO_PER_TICK = True

    # The format's playback rules (a ``nodmod.playback.RULES`` preset or a ``dataclasses.replace``
    # of one). Every format states its own; :meth:`_timing_setup` passes them on through
    # :meth:`_timing_rules`, so patching this attribute changes the format's timing.
    _TIMING_RULES: ClassVar[TimingRules]

    def _timing_rules(self) -> TimingRules:
        """The format's :attr:`_TIMING_RULES`, with ``tempo_slide_per_tick`` from :attr:`_SLIDE_TEMPO_PER_TICK`."""
        rules = self._TIMING_RULES
        if rules.tempo_slide_per_tick != self._SLIDE_TEMPO_PER_TICK:
            rules = dataclasses.replace(rules, tempo_slide_per_tick=self._SLIDE_TEMPO_PER_TICK)
        return rules

    def _timing_setup(self) -> TimingSetup:
        """Describe the song for the playback simulation (see :mod:`nodmod.playback`)."""
        raise NotImplementedError("Playback timing is not implemented for this song format.")

    @staticmethod
    def _timing_effect(effect: str, upper: bool = True) -> tuple[str, int] | None:
        """Split an effect such as ``'F06'`` into ``('F', 0x06)``; None if it is not a letter and two hex digits."""
        if len(effect) != 3:
            return None
        return _parse_effect(effect, upper)

    def _sequence_timing_setup(self, sequence: int | None) -> TimingSetup:
        """:meth:`_timing_setup` for one of the song's sequences (MPTM, DBM), the selected one staying selected.
        None is the one the song plays; the other formats play one (MED: all its sections), number 0.

        :raises IndexError: The song has no sequence ``sequence``.
        """
        if sequence is not None and _index('sequence', sequence) != 0:
            raise IndexError(f"Invalid sequence {sequence} (the song plays one, 0).")
        return self._timing_setup()

    def _simulate(self, max_steps: int = 250_000, *, sequence: int | None = None, start_order: int | None = None,
                  start_row: int = 0, trace: PlaybackTrace | None = None) -> Iterator[PlayedRow]:
        """Yield :class:`nodmod.playback.PlayedRow` for every row that plays, in order: the one way in for
        everything that plays the song.

        :param sequence: The sequence to play (see :meth:`_sequence_timing_setup`).
        :param start_order: The position in that setup's ``orders`` to start at (None: the first that plays);
            it, ``start_row`` and ``trace`` are :func:`nodmod.playback.simulate`'s.
        """
        return simulate(self._sequence_timing_setup(sequence), max_steps, start_order=start_order,
                        start_row=start_row, trace=trace)

    def timestamp(self) -> list[list[tuple[float, int, int]]]:
        """Return row-end times, speeds and tempos in playback order.

        One list per stretch of consecutively played rows of a pattern (a new
        list starts at every order change, jump, break or pattern loop), each
        holding ``(end_time_seconds, speed, tempo)`` per row: the time at which
        the row has finished playing, and the speed and tempo it starts with.
        """
        timestamps: list[list[tuple[float, int, int]]] = []
        last_order = None
        rows: Any = self._simulate()        # (tempos can be fractional: see PlayedRow)
        for played in rows:
            if played.jumped or played.order_idx != last_order or not timestamps:
                timestamps.append([])
                last_order = played.order_idx
            timestamps[-1].append((played.end, played.speed, played.tempo))
        return timestamps

    def iter_playback_rows(
        self,
        *,
        profile: str | None = None,  # noqa: ARG002
        exact: bool = True,  # noqa: ARG002
        max_steps: int = 250_000,
        include_cells: bool = False,
        resolved: bool = True,
    ) -> Iterator[PlaybackRowView]:
        """Yield the rows that play, in order, with source coordinates and timing.

        Follows the order list, jumps, breaks, pattern loops and row delays the
        way the format's tracker does (see :mod:`nodmod.playback`), and stops
        where the song starts repeating.
        ``speed`` and ``tempo`` are the values at the start of each row.
        ``profile`` and ``exact`` are accepted for compatibility and ignored.

        With ``include_cells=True`` each row also carries its ``cells``, so notes
        can be read in the order they are heard (a looped row appears once per
        repeat). With ``resolved=True`` (default) a note cell without a sample or
        instrument number reports the one its channel last used *in played
        order*, as the player recalls it (MOD sample memory, XM/S3M/IT instrument
        memory); ``resolved=False`` reports the stored numbers.

        :raises RuntimeError: More than ``max_steps`` rows were played.
        """
        yield from self._iter_playback_rows(max_steps=max_steps, include_cells=include_cells, resolved=resolved)

    def _iter_playback_rows(self, *, max_steps: int = 250_000, include_cells: bool = False,
                            resolved: bool = True, start_order: int | None = None,
                            trace: PlaybackTrace | None = None) -> Iterator[PlaybackRowView]:
        """Row views for a playback comparison, including starts past the main song."""
        resolve = self._resolve_cell_instrument if resolved else None
        latched: dict[int, int] = {}  # channel -> last sample/instrument, in played order
        for visit_idx, played in enumerate(self._simulate(max_steps, start_order=start_order, trace=trace)):
            cells: tuple = ()
            if include_cells:
                row_cells = []
                for channel, note in enumerate(row_notes(self.patterns[played.pattern_idx], played.row)):
                    cell = self._make_cell_view(sequence_idx=played.sequence_idx, pattern_idx=played.pattern_idx,
                                                row=played.row, channel=channel, note=note)
                    if resolve is not None:
                        effective, latched[channel] = resolve(note, latched.get(channel, 0), played.speed)
                        if effective != cell.instrument_idx:
                            cell = dataclasses.replace(cell, instrument_idx=effective)
                    row_cells.append(cell)
                cells = tuple(row_cells)
            yield PlaybackRowView(
                visit_idx=visit_idx,
                sequence_idx=played.sequence_idx,
                pattern_idx=played.pattern_idx,
                row=played.row,
                start_sec=played.start,
                end_sec=played.end,
                speed=played.speed,
                tempo=played.tempo,
                cells=cells,
            )

    def iter_note_events(self, *, sequence: int | None = None, start_order: int | None = None,
                         max_steps: int = 250_000) -> Iterator[NoteEvent]:
        """Yield the notes the song plays, with the times each starts and ends: a :class:`NoteEvent` each.

        The song is played as by ``iter_playback_rows()`` and ``get_song_duration()``: from its first playable order
        to its first loop or end, in the active sequence (MPTM and DBM). ``sequence`` plays another sequence, and
        ``start_order`` starts at another position of the order list, such as a hidden subsong's; neither changes
        the song. Times count from where playback starts, and never pass its end.

        Where the order list ends and playback goes on at the restart position, the channels carry on as after a
        jump: notes keep sounding across it.

        Each note a channel strikes is one event, from its start (after any delay) to when it can no longer be
        heard: tone portamento, volume changes and silences in between do not split it, a retrigger command does.
        ``end_reason`` is ``'volume_zero'`` only when the note stays silent until its end. Notes never heard (an
        empty sample, volume 0 throughout, a delay past the row's end, a sample offset past the sample's end where
        the format plays nothing there, a note cut or replaced on the tick it starts) and channels the song mutes
        give none, so no event has a length of 0. In IT and MPTM, notes that New Note Actions leave sounding go on
        next to the channel's new note, so a channel's events can overlap. At most 256 notes sound at once, the
        channels' own included: a note moved to the background past that takes the place of the quietest note
        there (one with a sample loop counts at half its volume; the oldest goes first among equals), or stops,
        if every one is as loud as it or louder. The note that stops ends with ``'retrigger'``.

        Events come in the order of their starts; those that start together in the order of their channels. As a
        note's end is only known once it is played, an event comes out when every note that started before it has
        ended too, so a long note holds back those after it until it ends (at the latest, until the song does).

        Only the samples' lengths and loops are read, not their audio, and patterns stay undecoded. What differs
        from the sound a player makes:

        - Where a sample without a loop ends follows the note's pitch, not pitch slides, vibrato, arpeggios or
          pitch envelopes (a slide up ends it sooner); tone portamento counts as reaching its pitch at once.
        - For compatibility with 1.3.3, stereo XM note ends count both channels' PCM values. An unlooped
          sample can sustain an event for twice its audio duration. Use ``get_sample_duration()`` for the audio.
        - Volume envelopes start over with each note, also those set to carry on (IT, MPTM).
        - Global, channel, instrument and mixing volumes, tremolo and tremor are left out: a note they silence goes
          on. A sample whose own global volume is 0 (IT) is not heard.
        - Backward play commands are ignored, as are sample loops after the first (Soundtracker Pro II), the
          sample change at the end of a loop (MOD).
        - OctaMED's synthetic sounds, MIDI and OPL instruments have no length: their notes last until they are
          ended. Echoes and plugins do not prolong a note.
        - IT files are played by Impulse Tracker's rules, also those of older versions of other trackers.

        Arguments are checked when iteration starts (at the first ``next()``), not at the call.

        :param sequence: The sequence to play (MPTM, DBM), or None for the active one.
        :param start_order: The position in the order list, as the file stores it, to start at, or None.
        :param max_steps: The most rows to play.
        :raises IndexError: On a ``sequence`` or ``start_order`` the song does not have, when iteration starts.
        :raises TypeError: ``sequence``, ``start_order`` or ``max_steps`` is a bool or not an int, when iteration
            starts.
        :raises ValueError: ``max_steps`` is not positive, when iteration starts.
        :raises RuntimeError: If the song plays more than ``max_steps`` rows.
        """
        return _note_events._Player(cast('Song', self)).events(max_steps, sequence, start_order)

    # Channel memory for cells without a sample/instrument number: a function
    # (note, latched number, speed) -> (number the cell plays, new latched
    # number), or None for formats without memory.
    _resolve_cell_instrument: Callable[[Note, int, int | None], tuple[int, int]] | None = None

    def get_song_duration(self) -> float:
        """
        Returns the duration of the song in seconds.

        :return: The song duration in seconds.
        """
        end = 0.0
        for played in self._simulate():
            end = played.end   # the time the last row played has finished
        return end

    def get_duration(self) -> float:
        """Return the song's duration in seconds, as :meth:`get_song_duration` does."""
        return self.get_song_duration()

    def get_song_info(self) -> dict:
        """
        Returns a quick song summary suitable for inspection or logging.
        """
        timestamps = []
        try:
            timestamps = self.timestamp()
        except Exception:
            timestamps = []
        first_row = timestamps[0][0] if timestamps and timestamps[0] else None
        n_channels = getattr(self, 'n_channels', self.patterns[0].n_channels if self.patterns else 0)
        info = {
            'format': self.file_extension,
            'songname': self.songname,
            'artist': self.artist,
            'n_patterns': len(self.patterns),
            'sequence_length': len(self.pattern_seq),
            'n_channels': n_channels,
            'sequence': list(self.pattern_seq),
            'speed': first_row[1] if first_row else None,
            'bpm': first_row[2] if first_row else None,
            'duration_seconds': timestamps[-1][-1][0] if timestamps else 0.0,   # as get_song_duration()
        }
        if hasattr(self, 'restart_position'):
            info['restart_position'] = getattr(self, 'restart_position')
        return info

    def _ascii_pattern_entries(self, sequence_only: bool) -> list[tuple[int | None, int]]:
        """Build pattern references for ASCII rendering."""
        if sequence_only:
            # Order entries without a stored pattern are skipped, as in iter_cells()/iter_rows().
            return [
                (seq_idx, pat_idx)
                for seq_idx, pat_idx in enumerate(self.pattern_seq)
                if 0 <= pat_idx < len(self.patterns)
            ]
        return [(None, pat_idx) for pat_idx in range(len(self.patterns))]

    def to_ascii(self, *, sequence_only: bool = True, include_headers: bool = False) -> str:
        """Return a deterministic tracker-style ASCII dump of pattern note cells.

        :param sequence_only: True to dump pattern order entries, False for full pattern pool.
        :param include_headers: True to include per-pattern metadata headers.
        :return: The ASCII dump as a Python string.
        """
        return "\n".join(self._ascii_lines(self._ascii_pattern_entries(sequence_only), include_headers))

    def _ascii_lines(self, entries: list[tuple[int | None, int]], include_headers: bool) -> Iterator[str]:
        """Yield one line at a time, including a separator after each pattern."""
        for sequence_idx, pattern_idx in entries:
            pat = self.patterns[pattern_idx]
            if include_headers:
                if sequence_idx is None:
                    yield f"# Pattern pool {pattern_idx}: {pat.n_rows} rows, {pat.n_channels} channels"
                else:
                    yield (f"# Pattern {sequence_idx} (unique pattern {pattern_idx}): "
                           f"{pat.n_rows} rows, {pat.n_channels} channels")
            for texts in pat._cell_texts():
                yield ''.join(f"| {text} " for text in texts) + '|'
            yield ""

    def save_ascii(self, fname: str, verbose: bool = False):
        """Write ``to_ascii()`` output to a file using ASCII encoding."""
        if verbose:
            print(f'Saving to {fname}... ', end='', flush=True)
        with open(fname, 'w', encoding='ascii') as file:
            file.write(self.to_ascii())
        if verbose:
            print('done.')
    
    '''
    -------------------------------------
    PATTERNS
    -------------------------------------
    '''

    def get_effective_row_count(self, sequence_idx: int, include_loops: bool = True) -> int:
        """Return the number of rows the pattern at this order-list position plays.

        The pattern is played as :meth:`iter_playback_rows` plays it, by the
        format's rules, from its first row until playback leaves it: at a
        position jump or pattern break (its row included), or at its end. A row
        delay (``EEx`` / ``SEx``) counts its repeats, and a pattern loop
        (``E6x`` / ``SBx``) the rows it replays, unless ``include_loops`` is
        False. Where the jump or break leads, and what the rest of the song
        does, does not matter.

        :param sequence_idx: The 0-based sequence index to inspect.
        :param include_loops: False to ignore pattern loops.
        :return: The number of rows played, row delays and loops included. 0 for an order that plays
            no pattern: one naming a pattern the file does not store, or a placeholder, which playback
            skips, and a MOD order byte of 0xFF naming no stored pattern, which ends the song.
        :raises IndexError: ``sequence_idx`` is not a position in ``pattern_seq``.
        :raises ValueError: An order names a pattern number the format cannot store (as
            :meth:`get_song_duration` does).
        """
        if sequence_idx.__class__ is not int:
            sequence_idx = _index('sequence index', sequence_idx)
        if sequence_idx < 0 or sequence_idx >= len(self.pattern_seq):
            raise IndexError(f"Invalid sequence index {sequence_idx} ({self._orders_text()}).")
        setup = self._timing_setup()
        pattern_idx = self.pattern_seq[sequence_idx]
        if (not 0 <= pattern_idx < min(len(self.patterns), len(setup.patterns))
                or setup.patterns[pattern_idx] is None):
            return 0  # an order playback skips or ends at, as the timing does
        pat = self.patterns[pattern_idx]
        setup = dataclasses.replace(setup, orders=[0], patterns=[pat], restart=0)
        if not include_loops:
            commands = setup.commands
            letter, sub = ('E', 0x6) if setup.rules.e_commands else ('S', 0xB)
            setup.commands = lambda p, row: [cmd for cmd in commands(p, row)
                                             if not (cmd[1] == letter and cmd[2] >> 4 == sub)]
        repeats: list[int] = []
        for _ in _playback._simulate(setup, one_pattern=True, repeats=repeats):
            pass
        return sum(repeats)
