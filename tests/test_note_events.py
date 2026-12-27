"""``Song.iter_note_events()``: the notes a song plays, with their start and end times (#237)."""
from __future__ import annotations

import glob
import os
import pickle
import types
from array import array
from typing import Any

import pytest

import nodmod
from nodmod import (DBMSong, ITSong, MDLSong, MEDSong, MODSong, MPTMSong, MTMSong, NoteEvent, OKTSong, S3MSong,
                    STMSong, XMSong, load_song, load_song_from_bytes)

MUSIC = os.path.join(os.path.dirname(__file__), '..', 'music')
TICK = 0.02                     # at 125 BPM
ROW = 6 * TICK
SECOND = 8363                   # frames of a sample that last one second at middle C
near = pytest.approx


def _song(cls: type, cells: dict[tuple[int, int], tuple], *, frames: int = 10 * SECOND, loop: bool = False,
          volume: int = 64, instruments: int = 1) -> Any:
    """A song of one pattern: ``cells[channel, row] = (note, instrument, effect[, volume])``, instruments all playing
    silence of ``frames`` frames."""
    song = cls()
    for number in range(1, instruments + 1):
        if cls is XMSong:
            args: tuple = (song.new_instrument('x'), 1)
            song.load_sample_from_raw(args[0], bytes(frames), 1)
        elif cls is ITSong:
            args = (song.load_sample_from_raw(bytes(frames), 1),)
        else:
            args = (number,)
            song.set_sample_pcm(number, array('b', bytes(frames)))
        song.set_sample_volume(*args, volume)
        if loop:
            song.set_sample_loop(*args, 0, frames // 2 * 2)
    _write(song, cells)
    return song


def _write(song: Any, cells: dict[tuple[int, int], tuple], sequence_idx: int = 0) -> None:
    for (channel, row), (note, instrument, effect, *volume) in cells.items():
        if not volume:
            song.set_note(sequence_idx, channel, row, instrument, note, effect)
        elif isinstance(song, S3MSong):
            song.set_note(sequence_idx, channel, row, instrument, note, effect, volume=volume[0])
        else:
            song.set_note(sequence_idx, channel, row, instrument, note, effect, vol_cmd=volume[0][0],
                          vol_val=volume[0][1])


def _events(song: Any, **options: Any) -> list[NoteEvent]:
    """The song's events, after checking what holds for every song."""
    before = song.to_bytes()
    events = list(song.iter_note_events(**options))
    assert song.to_bytes() == before, "the song is not changed"
    length = max((row.end for row in song._simulate(**options)), default=0.0)
    assert [(e.start_sec, e.channel) for e in events] == sorted((e.start_sec, e.channel) for e in events)
    for e in events:
        assert 0 <= e.start_sec <= e.end_sec <= length
        assert e.volume is not None and 0 <= e.volume <= 64
    return events


def _spans(song: Any, **options: Any) -> list[tuple]:
    """``(start, end, reason)`` of each event, in ticks at 125 BPM."""
    return [(near(e.start_sec / TICK), near(e.end_sec / TICK), e.end_reason) for e in _events(song, **options)]


def _got(song: Any) -> list[tuple[float, float, str]]:
    return [(round(e.start_sec / TICK, 3), round(e.end_sec / TICK, 3), e.end_reason) for e in _events(song)]


# The event -----------------------------------------------------------------------------------------------------

def test_event_fields() -> None:
    song = _song(XMSong, {(0, 4): ('C-5', 1, 'C20'), (1, 8): ('D#5', 1, '')}, loop=True, volume=48)
    first, second = _events(song)
    assert first == NoteEvent(channel=0, start_sec=near(4 * ROW), end_sec=near(64 * ROW), period='C-5', midi_note=60,
                              instrument_idx=1, sample_idx=1, volume=32, end_reason='song_end', order_idx=0,
                              pattern_idx=0, row=4)
    assert (second.channel, second.period, second.midi_note, second.volume) == (1, 'D#5', 63, 48)
    with pytest.raises(AttributeError):
        first.volume = 3                      # type: ignore[misc]
    assert pickle.loads(pickle.dumps(first)) == first


def test_it_is_a_generator_and_notes_wait_for_those_before_them() -> None:
    song = _song(MODSong, {(0, 0): ('C-5', 1, ''), (1, 1): ('C-5', 1, ''), (1, 2): ('C-5', 1, ''),
                           (0, 8): ('C-5', 1, '')}, loop=True)
    events = song.iter_note_events()
    assert isinstance(events, types.GeneratorType)
    assert [(e.channel, e.row) for e in events] == [(0, 0), (1, 1), (1, 2), (0, 8)]


def test_notes_starting_together_come_by_channel() -> None:
    song = _song(MODSong, {(channel, row): ('C-5', 1, '') for channel in (3, 1, 2, 0) for row in (0, 5)}, loop=True)
    assert [(e.row, e.channel) for e in _events(song)] == [(row, channel) for row in (0, 5) for channel in range(4)]


@pytest.mark.parametrize('cls, period', [
    (MODSong, 'C-5'), (XMSong, 'C-5'), (ITSong, 'C-5'), (MTMSong, 'C-5'), (OKTSong, 'C-5'), (S3MSong, 'C-4'),
    (STMSong, 'C-2')])
def test_midi_60_plays_a_sample_at_8363_hz(cls: type, period: str) -> None:
    """The note that plays 8363 frames a second is MIDI 60 in every format, and an octave up plays it in half."""
    if cls is STMSong:
        song = cls()
        song.set_sample_pcm(1, array('b', bytes(SECOND)))
        song.set_note(0, 0, 0, 1, period)
        up = None
    else:
        song = _song(cls, {(0, 0): (period, 1, '')}, frames=SECOND - 1)
        up = _song(cls, {(0, 0): (period[:2] + str(int(period[2]) + 1), 1, '')}, frames=SECOND - 1)
    (event,) = _events(song)
    assert event.midi_note == 60 and event.end_reason == 'sample_end'
    assert event.end_sec - event.start_sec == near(1.0, rel=0.02)
    if up is not None:
        (event,) = _events(up)
        assert event.midi_note == 72 and event.end_sec == near(0.5, rel=0.02)


def test_midi_note_follows_relative_note_and_note_map() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, '')})
    song.instruments[0].samples[0].relative_note = 12
    (event,) = _events(song)
    assert (event.period, event.midi_note) == ('C-5', 72) and event.end_sec == near(5, rel=0.02)
    song = _song(ITSong, {(0, 0): ('C-5', 1, '')})
    song.new_instrument('x', 1)
    song.instruments[0].keyboard[60] = (48, 1)
    assert [(e.period, e.midi_note, e.instrument_idx, e.sample_idx) for e in _events(song)] == [('C-5', 48, 1, 1)]


# Times ---------------------------------------------------------------------------------------------------------

def test_looped_and_unlooped_samples() -> None:
    cells = {(0, 0): ('C-5', 1, '')}
    assert _spans(_song(XMSong, cells, frames=SECOND)) == [(0, 50, 'sample_end')]
    assert _spans(_song(XMSong, cells, frames=SECOND, loop=True)) == [(0, 64 * 6, 'song_end')]


def test_speed_and_tempo_changes() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (1, 2): ('', 0, 'F03'), (1, 4): ('', 0, 'FFA'),
                          (0, 6): ('C-5', 1, '')}, loop=True)
    assert _events(song)[0].end_sec == near(2 * ROW + 2 * 3 * TICK + 2 * 3 * TICK / 2)


def _check_starts(song: Any, **options: Any) -> None:
    """Every note starts on a tick of a played row that holds its cell, and every row's tick times are the walk's."""
    from nodmod.playback import PlaybackTrace
    trace = PlaybackTrace(ticks=True)
    ticks: dict[tuple[int, int, int], set[float]] = {}
    for played in song._simulate(trace=trace, **options):
        assert trace.ticks is not None
        ticks.setdefault((played.order_idx, played.pattern_idx, played.row), set()).update(trace.ticks.times[:-1])
    for event in _events(song, **options):
        assert event.start_sec in ticks[event.order_idx, event.pattern_idx, event.row]


def test_tempo_slides_loops_and_row_delays_line_up_with_the_rows() -> None:
    song = _song(ITSong, {(0, 0): ('C-5', 1, ''), (1, 1): ('', 0, 'T14'), (0, 2): ('D-5', 1, ''),
                          (1, 2): ('', 0, 'SB0'), (0, 3): ('E-5', 1, 'SD2'), (1, 3): ('', 0, 'SE2'),
                          (1, 4): ('', 0, 'SB1'), (0, 5): ('F-5', 1, '')}, loop=True)
    _check_starts(song)
    starts = {(row.row, round(row.start_sec, 9)) for row in song.iter_playback_rows()}
    events = _events(song)
    # the looped rows play twice, and the delayed note of the row played three times over starts each time
    assert [e.row for e in events] == [0, 2, 3, 3, 3, 2, 3, 3, 3, 5]
    assert all((e.row, round(e.start_sec, 9)) in starts for e in events if e.row != 3)
    stamps = [end for part in song.timestamp() for end, _, _ in part]
    assert all(any(abs(e.start_sec - t) < 1e-9 for t in [0.0, *stamps]) for e in events if e.row != 3)
    assert events[-1].end_sec == near(song.get_song_duration())


@pytest.mark.parametrize('cls, effect', [(MODSong, 'ED2'), (XMSong, 'ED2'), (S3MSong, 'SD2'), (ITSong, 'SD2')])
def test_note_delay(cls: type, effect: str) -> None:
    song = _song(cls, {(0, 0): ('C-4', 1, ''), (0, 4): ('D-4', 1, effect)}, loop=True)
    assert _spans(song) == [(0, 26, 'retrigger'), (26, 384, 'song_end')]


@pytest.mark.parametrize('cls, effect', [(XMSong, 'ED9'), (S3MSong, 'SD9'), (ITSong, 'SD9')])
def test_a_note_delayed_past_its_row_does_not_play(cls: type, effect: str) -> None:
    song = _song(cls, {(0, 0): ('C-4', 1, ''), (0, 4): ('D-4', 1, effect)}, loop=True)
    assert _spans(song) == [(0, 384, 'song_end')]


@pytest.mark.parametrize('cls, effect', [(MODSong, 'EC3'), (XMSong, 'EC3'), (S3MSong, 'SC3'), (ITSong, 'SC3')])
def test_note_cut(cls: type, effect: str) -> None:
    song = _song(cls, {(0, 0): ('C-4', 1, effect)}, loop=True)
    assert _spans(song) == [(0, 3, 'note_cut')]


@pytest.mark.parametrize('cls, effect', [(MODSong, 'E92'), (XMSong, 'E92'), (S3MSong, 'Q02'), (ITSong, 'Q02')])
def test_retrigger_gives_an_event_each(cls: type, effect: str) -> None:
    song = _song(cls, {(0, 0): ('C-4', 1, effect), (0, 1): ('', 0, '')}, loop=True)
    assert _spans(song) == [(0, 2, 'retrigger'), (2, 4, 'retrigger'), (4, 384, 'song_end')]


@pytest.mark.parametrize('cls, effect', [(MODSong, '3FF'), (XMSong, '3FF'), (S3MSong, 'GFF'), (ITSong, 'GFF')])
def test_tone_portamento_continues_the_note(cls: type, effect: str) -> None:
    song = _song(cls, {(0, 0): ('C-4', 1, ''), (0, 4): ('G-4', 1, effect), (0, 8): ('C-4', 1, '')}, loop=True)
    assert _spans(song) == [(0, 48, 'retrigger'), (48, 384, 'song_end')]
    assert _events(song)[0].period == 'C-4'


@pytest.mark.parametrize('cls, effect, starts', [(MODSong, '3FF', True), (S3MSong, 'GFF', True), (ITSong, 'GFF', True),
                                                 (XMSong, '3FF', False)])
def test_tone_portamento_without_a_note_playing(cls: type, effect: str, starts: bool) -> None:
    song = _song(cls, {(0, 4): ('G-4', 1, effect)}, loop=True)
    assert _spans(song) == ([(24, 384, 'song_end')] if starts else [])


def test_sample_offset_ends_the_sample_sooner() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, '910'), (0, 16): ('C-5', 1, '900'), (0, 32): ('C-5', 1, '9FF')},
                 frames=SECOND)
    left = 50 * (1 - 4096 / SECOND)
    assert _spans(song) == [(0, left, 'sample_end'), (96, 96 + left, 'sample_end')]        # (the last: past the end)


def test_mdl_sample_offset_takes_both_columns() -> None:
    song = MDLSong()
    song.load_sample_from_raw(song.new_instrument('x'), bytes(0x13000), 1)
    for row, offset in ((0, 0x020), (48, 0x123)):
        song.set_note(0, 0, row, 1, 'C-5')
        song.set_sample_offset(0, 0, row, offset)
    lengths = [event.end_sec - event.start_sec for event in _events(song)]
    assert lengths == [near((0x13000 - offset * 256) / SECOND / 2, rel=0.02) for offset in (0x020, 0x123)]


# Volume --------------------------------------------------------------------------------------------------------

def test_silence_that_lasts_ends_the_note() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (0, 4): ('', 0, 'C00')}, loop=True)
    assert _spans(song) == [(0, 24, 'volume_zero')]


def test_a_silence_in_between_does_not_split_the_note() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (0, 4): ('', 0, 'C00'), (0, 8): ('', 0, 'C10')}, loop=True)
    assert _spans(song) == [(0, 384, 'song_end')]


def test_a_note_struck_silent() -> None:
    """Never raised: no event. Raised later: one event, from where it was struck, with volume 0."""
    song = _song(XMSong, {(0, 0): ('C-5', 1, 'C00'), (0, 8): ('D-5', 1, 'C00'), (0, 12): ('', 0, 'C20')}, loop=True)
    (event,) = _events(song)
    assert (event.row, event.volume, event.end_reason) == (8, 0, 'song_end')


def test_volume_slide_to_silence() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, 'A0F'), (0, 1): ('', 0, 'A0F')}, loop=True)
    assert _spans(song) == [(0, 5, 'volume_zero')]                       # 64 - 5 * 15 < 0 on the fifth tick


def test_slides_on_the_first_tick_too() -> None:
    """S3M fast volume slides, OctaMED songs without the ProTracker slide flag, and STM slides by 15."""
    song = _song(S3MSong, {(0, 0): ('C-4', 1, 'D08'), (0, 1): ('', 0, 'D08')}, loop=True)
    assert _spans(song) == [(0, 9, 'volume_zero')]                       # five slides a row
    song.flags |= 0x40
    assert _spans(song) == [(0, 7, 'volume_zero')]                       # six
    song = STMSong()
    song.set_sample_pcm(1, array('b', bytes(5000)))
    song.set_sample_loop(1, 0, 5000)
    song.set_note(0, 0, 0, 1, 'C-2', 'D0F')
    tick = list(song.iter_playback_rows())[0].end_sec / 6
    (event,) = _events(song)                                             # 64 - 5 * 15 < 0 on the fifth tick
    assert event.end_reason == 'volume_zero' and event.end_sec == near(4 * tick)
    song = MEDSong()
    song.load_sample_from_raw(bytes(5000), 1)
    song.set_sample_loop(1, 0, 5000)
    song.set_note(0, 0, 0, 1, 'C-4', '0D08')
    song.set_note(0, 0, 1, 0, '', '0D08')
    slow, fast = song.copy(), song.copy()
    slow.flags, fast.flags = song.flags | 0x20, song.flags & ~0x20
    ends = [_events(s)[0].end_sec for s in (slow, fast)]
    assert ends[0] > ends[1] and [_events(s)[0].end_reason for s in (slow, fast)] == ['volume_zero'] * 2


@pytest.mark.parametrize('cls, cell, volume', [
    (XMSong, ('C-5', 1, ''), 48), (XMSong, ('C-5', 1, '', ('v', 20)), 20), (MODSong, ('C-5', 1, 'C10'), 16),
    (ITSong, ('C-5', 1, '', ('v', 20)), 20), (S3MSong, ('C-5', 1, '', 20), 20)])
def test_initial_volume(cls: type, cell: tuple, volume: int) -> None:
    assert [e.volume for e in _events(_song(cls, {(0, 0): cell}, volume=48))] == [volume]


def test_a_note_without_an_instrument_keeps_the_channel_volume() -> None:
    song = _song(MODSong, {(0, 0): ('C-5', 1, 'C10'), (0, 4): ('D-5', 0, ''), (0, 8): ('D-5', 1, '')}, loop=True)
    assert [(e.volume, e.sample_idx) for e in _events(song)] == [(16, 1), (16, 1), (64, 1)]


def test_mdl_and_ams_volumes_are_out_of_64() -> None:
    for name in ('MDLSong', 'AMSSong'):
        song = getattr(nodmod, name)()
        song.load_sample_from_raw(song.new_instrument('x'), bytes(1000), 1)
        song.set_note(0, 0, 0, 1, 'C-4', volume=255 if name == 'MDLSong' else 32)
        assert [(e.volume, e.midi_note) for e in _events(song)] == [(64 if name == 'MDLSong' else 32, 60)]


# Notes that do not sound ---------------------------------------------------------------------------------------

def test_empty_and_missing_samples() -> None:
    song = _song(MODSong, {(0, 0): ('C-5', 2, ''), (1, 0): ('C-5', 0, ''), (2, 0): ('C-5', 1, ''),
                           (2, 4): ('C-5', 2, '')}, loop=True)
    assert [(e.channel, round(e.end_sec / TICK), e.end_reason) for e in _events(song)] == [(2, 24, 'retrigger')]


def test_muted_channels_give_no_events() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (1, 0): ('C-5', 1, 'F03')}, loop=True)
    song.set_channel_enabled(1, False)
    (event,) = _events(song)
    assert event.channel == 0 and event.end_sec == near(song.get_song_duration()) == near(64 * 3 * TICK)


def test_s3m_and_it_note_cut_notes() -> None:
    song = _song(S3MSong, {(0, 0): ('C-4', 1, ''), (0, 2): ('off', 0, '')}, loop=True)
    assert _spans(song) == [(0, 12, 'note_cut')]
    song = _song(ITSong, {(0, 0): ('C-4', 1, ''), (0, 2): ('cut', 0, '')}, loop=True)
    assert _spans(song) == [(0, 12, 'note_cut')]


# Envelopes and New Note Actions --------------------------------------------------------------------------------

def test_xm_key_off() -> None:
    cells = {(0, 0): ('C-5', 1, ''), (0, 2): ('off', 0, '')}
    song = _song(XMSong, cells, loop=True)
    assert _spans(song) == [(0, 12, 'note_off')]                         # no envelope: silent at once
    song.set_volume_envelope(1, [(0, 64), (10, 0)], sustain=0)
    assert _spans(song) == [(0, 22, 'note_off')]                         # held, then down the envelope
    song.set_volume_envelope(1, [(0, 64), (10, 0)])
    song.set_effect(0, 0, 2, '')
    assert _spans(_rewritten(song, (0, 2))) == [(0, 10, 'volume_zero')]


def _rewritten(song: Any, *cells: tuple[int, int]) -> Any:
    """``song`` with these cells emptied."""
    for channel, row in cells:
        song.set_note(0, channel, row, 0, '', '')
    return song


def test_xm_fadeout() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (0, 2): ('off', 0, '')}, loop=True)
    song.set_volume_envelope(1, [(0, 64), (10, 64)], sustain=0)
    song.instruments[0].volume_fadeout = 4096
    (event,) = _events(song)
    assert event.end_reason == 'note_off' and 12 + 6 <= event.end_sec / TICK <= 12 + 16


def _it(nna: int, cells: dict[tuple[int, int], tuple], **options: Any) -> ITSong:
    song = _song(ITSong, cells, loop=True)
    song.new_instrument('x', 1)
    song.instruments[0].new_note_action = nna
    for name, value in options.items():
        setattr(song.instruments[0], name, value)
    return song


NOTES = {(0, 0): ('C-5', 1, ''), (0, 4): ('D-5', 1, '')}


@pytest.mark.parametrize('nna, first', [
    (0, (0, 24, 'retrigger')), (1, (0, 384, 'song_end')), (2, (0, 24 + 8, 'note_off')), (3, (0, 24 + 8, 'note_fade'))])
def test_it_new_note_actions(nna: int, first: tuple) -> None:
    (start, end, reason), second = _got(_it(nna, NOTES, fadeout=128))
    assert (start, reason) == (first[0], first[2]) and end == near(first[1], abs=1)
    assert second == (24, 384, 'song_end')


@pytest.mark.parametrize('check, plays', [(0, 1), (1, 1), (2, 0), (3, 0)])
def test_it_duplicate_checks(check: int, plays: int) -> None:
    """Continue, with duplicate samples or instruments (not notes: these differ) cut."""
    first = _got(_it(1, NOTES, duplicate_check_type=check, duplicate_check_action=0))[0]
    assert first == ((0, 384, 'song_end') if plays else (0, 24, 'retrigger'))


@pytest.mark.parametrize('effect, expected', [
    ('S70', (0, 48, 'note_cut')), ('S71', (0, 48 + 8, 'note_off')), ('S72', (0, 48 + 8, 'note_fade'))])
def test_it_past_note_actions(effect: str, expected: tuple) -> None:
    start, end, reason = _got(_it(1, {**NOTES, (0, 8): ('', 0, effect)}, fadeout=128))[0]
    assert (start, reason) == (expected[0], expected[2]) and end == near(expected[1], abs=1)


def test_it_s73_sets_the_next_note_action() -> None:
    song = _it(1, {**NOTES, (0, 2): ('', 0, 'S73')})
    assert _got(song)[0] == (0, 24, 'retrigger')


def test_it_fade_note() -> None:
    (start, end, reason) = _got(_it(0, {(0, 0): ('C-5', 1, ''), (0, 2): ('fade', 0, '')}, fadeout=128))[0]
    assert reason == 'note_fade' and end == near(12 + 8, abs=1)


def test_it_sustain_loop_plays_until_the_note_is_released() -> None:
    song = _it(0, {(0, 0): ('C-5', 1, ''), (0, 8): ('off', 0, '')})
    song.set_sample_loop(1, 0, 0)
    song.set_sample_pcm(1, array('b', bytes(SECOND)))
    song.samples[0].sustain_loop_start, song.samples[0].sustain_loop_len = 0, 100
    song.samples[0].sustain_loop_type = 1
    (event,) = _events(song)
    assert event.end_reason == 'sample_end' and event.end_sec == near(48 * TICK + 1.0, abs=0.02)


def test_a_voice_left_in_the_background_overlaps_the_next() -> None:
    a, b = _events(_it(1, NOTES))
    assert a.channel == b.channel == 0 and a.end_sec > b.start_sec


# Choosing what plays -------------------------------------------------------------------------------------------

def _two_songs(cls: type = XMSong) -> Any:
    """Order 0 loops on itself; order 1, a second song, is never reached from it."""
    song = _song(cls, {(0, 0): ('C-5', 1, ''), (1, 3): ('', 0, 'B00')}, loop=True)
    song.add_pattern()
    song.pattern_seq = [0, 1]
    _write(song, {(0, 2): ('E-5', 1, ''), (1, 7): ('', 0, 'B01')}, 1)
    return song


def test_hidden_subsong_by_start_order() -> None:
    song = _two_songs()
    assert [(e.period, e.order_idx) for e in _events(song)] == [('C-5', 0)]
    (event,) = _events(song, start_order=1)
    assert (event.period, event.order_idx, event.pattern_idx, event.row) == ('E-5', 1, 1, 2)
    assert event.start_sec == near(2 * ROW) and event.end_sec == near(8 * ROW)
    _check_starts(song, start_order=1)


def test_order_idx_is_what_start_order_takes() -> None:
    """In the order list as stored, end markers counted."""
    song = _song(S3MSong, {(0, 0): ('C-4', 1, '')}, loop=True)
    (event,) = _events(song)
    assert _events(song, start_order=event.order_idx) == [event]


@pytest.mark.parametrize('cls', [MPTMSong, DBMSong])
def test_sequences(cls: type) -> None:
    song = cls()
    song.load_sample_from_raw(bytes(1000), 1)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.add_pattern()
    song.pattern_seq = [0]
    second = song.add_sequence('second')
    song.current_sequence = second
    song.pattern_seq = [1]
    song.set_note(0, 0, 4, 1, 'E-5')
    song.current_sequence = 0
    assert {e.period for e in _events(song)} == {'C-5'}
    assert {e.period for e in _events(song, sequence=1)} == {'E-5'} and song.current_sequence == 0
    song.current_sequence = 1
    assert {e.period for e in _events(song)} == {'E-5'}
    assert {e.period for e in _events(song, sequence=0)} == {'C-5'}


def test_bad_arguments() -> None:
    song = _two_songs()
    with pytest.raises(IndexError, match='start order 5'):
        list(song.iter_note_events(start_order=5))
    with pytest.raises(IndexError, match='sequence 3'):
        list(song.iter_note_events(sequence=3))
    with pytest.raises(TypeError):
        song.iter_note_events(0)                      # keyword only
    for options, error in [({'start_order': True}, TypeError), ({'sequence': 1.0}, TypeError),
                           ({'max_steps': 0}, ValueError)]:
        events = song.iter_note_events(**options)     # (checked at the first next())
        with pytest.raises(error):
            next(events)


def test_volume_is_an_int() -> None:
    import typing
    assert typing.get_type_hints(NoteEvent)['volume'] is int


def test_max_steps() -> None:
    song = _song(MODSong, {(0, 0): ('C-5', 1, ''), (0, 1): ('C-5', 1, '')}, loop=True)
    assert len(list(song.iter_note_events(max_steps=64))) == 2
    events = song.iter_note_events(max_steps=10)
    assert next(events).row == 0
    with pytest.raises(RuntimeError, match='max_steps'):
        list(events)


# Whole songs ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('path', sorted(glob.glob(os.path.join(MUSIC, '*.*'))), ids=os.path.basename)
def test_real_songs(path: str) -> None:
    """The bounds and order of every event, its place, and no pattern decoded for it."""
    try:
        song = load_song(path)
    except (ValueError, NotImplementedError):
        pytest.skip("not a module")
    events = list(song.iter_note_events())
    assert all(pat._stored_cells() is not None for pat in song.patterns)
    assert events == _events(song) == list(song.copy().iter_note_events())
    assert events
    _check_starts(song)


def test_edits_show() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, '')}, loop=True)
    assert len(_events(song)) == 1
    song.set_note(0, 0, 8, 1, 'D-5')
    assert [e.period for e in _events(load_song_from_bytes(song.to_bytes()))] == ['C-5', 'D-5']
    assert [e.period for e in _events(song)] == ['C-5', 'D-5']


def test_empty_song() -> None:
    song = MODSong()
    assert _events(song) == []
    song.pattern_seq = []
    assert list(song.iter_note_events()) == []


# v1.3.3 audit --------------------------------------------------------------------------------------------------

SHORT = 300                     # frames: about 0.036 s at middle C, under two ticks


def test_s3m_retrigger_plays_a_sample_that_has_ended() -> None:
    song = _song(S3MSong, {(0, 0): ('C-4', 1, 'Q03')}, frames=SHORT)
    assert [round(e.start_sec / TICK) for e in _events(song)] == [0, 3]


def test_s3m_no_retrigger_after_a_note_cut() -> None:
    song = _song(S3MSong, {(0, 0): ('C-4', 1, 'SC1'), (0, 1): ('', 0, 'Q01')}, loop=True)
    assert _spans(song) == [(0, 1, 'note_cut')]


@pytest.mark.parametrize('frames', [SHORT, 4000])
def test_s3m_retrigger_count_runs_across_rows_and_restarts_with_a_note(frames: int) -> None:
    """A note restarts the count: each row's note plays, and three ticks later its retrigger; no event is empty."""
    song = _song(S3MSong, {(0, 0): ('C-4', 1, 'Q03'), (0, 1): ('C-4', 1, 'Q03')}, frames=frames)
    events = _events(song)
    assert [round(e.start_sec / TICK) for e in events] == [0, 3, 6, 9]
    assert all(e.end_sec > e.start_sec for e in events)


def test_retrigger_on_the_tick_of_a_lone_instrument_number_is_one_note() -> None:
    song = _song(ITSong, {(0, 0): ('C-5', 1, ''), (0, 1): ('', 2, 'Q00')}, frames=4000, instruments=2)
    events = _events(song)
    assert all(e.end_sec > e.start_sec for e in events)
    assert [round(e.start_sec / TICK) for e in events] == [0, 6, 7, 8, 9, 10, 11]


@pytest.mark.parametrize('make, plays', [
    (lambda: _offset_past_end(nodmod.DIGISong(), '910'), True),
    (lambda: _offset_past_end(MEDSong(), '1910'), True),
    (lambda: _offset_past_end(MODSong(), '910'), False),
    (lambda: _offset_past_end(MTMSong(), '910'), False),
    (lambda: _offset_past_end(nodmod.PTMSong(), '910', 'C-4'), False),
    (lambda: _offset_past_end(nodmod.ULTSong(), '904', 'C-4'), False)])
def test_sample_offset_past_the_end(make: Any, plays: bool) -> None:
    """DIGI and OctaMED play the sample from its start; MOD, MTM, PTM and ULT nothing (no empty event)."""
    events = _events(make())
    if plays:
        (event,) = events
        assert event.end_reason == 'sample_end' and event.end_sec == near(1000 / SECOND, rel=0.02)
    else:
        assert events == []


def _offset_past_end(song: Any, effect: str, note: str = 'C-5') -> Any:
    song.set_sample_pcm(1, array('b', [100] * 1000))
    song.set_note(0, 0, 0, 1, note, effect)
    return song


def test_ult_offset_in_both_columns() -> None:
    """The second column's parameter is the high byte, in 256-frame steps: ``91F 920`` starts 32768 frames in."""
    song = nodmod.ULTSong()
    song.set_sample_pcm(1, array('b', [100] * 40000))
    song.set_note(0, 0, 0, 1, 'C-4', '91F', '920')
    (event,) = _events(song)
    assert event.end_sec == near((40000 - 32768) / SECOND, rel=0.02)


@pytest.mark.parametrize('make', [
    lambda: _song(ITSong, {(0, 0): ('C-5', 1, 'O10')}, frames=1000),
    lambda: _song(S3MSong, {(0, 0): ('C-4', 1, 'D0F', 15)}, loop=True),
    lambda: _zero_envelope()])
def test_notes_silenced_on_the_tick_they_start_give_no_event(make: Any) -> None:
    song = make()
    if isinstance(song, ITSong):
        song.flags |= 0x10                           # old effects: an offset past the end plays its last frame
    assert _events(song) == []


def _zero_envelope() -> XMSong:
    song = _song(XMSong, {(0, 0): ('C-5', 1, '')}, loop=True)
    song.set_volume_envelope(1, [(0, 0), (10, 0)])
    return song


def test_background_voices_are_limited() -> None:
    """IT: 256 notes at once, the channels' own included; the quietest background note (looped ones count half,
    then the oldest) makes room, or the outgoing note stops when it is quieter."""
    song = _it(1, {(0, row): ('C-5', 1, '') for row in range(64)})
    for _ in range(3):
        song.add_to_sequence(0)
    events = _events(song)
    room = 256 - song.n_channels
    assert len(events) == 256 > room
    for event in events:
        assert sum(1 for other in events if other.start_sec <= event.start_sec < other.end_sec) <= room + 1
    # the first note is the oldest background note when the 194th is struck
    assert [(e.end_reason, round(e.end_sec / ROW)) for e in events[:2]] == [('retrigger', room + 1), ('retrigger', room + 2)]
    assert events[-1].end_reason == 'song_end'


@pytest.mark.parametrize('nna, envelope', [(1, False), (3, False), (1, True)])
def test_many_background_voices_stay_cheap(nna: int, envelope: bool, monkeypatch: Any) -> None:
    """Voices that only wait (looped, fading with no fade-out, held at a sustain loop) are not played tick by tick."""
    from nodmod import _note_events
    song = _it(nna, {(channel, row): (('C-5', 'E-5', 'G-5')[row % 3], 1, '') for channel in range(8)
                     for row in range(64)})
    if envelope:
        song.set_volume_envelope(1, [(0, 64), (10, 32), (20, 40)], sustain=(1, 2))
        song.instruments[0].fadeout = 256
    for _ in range(3):
        song.add_to_sequence(0)
    calls = 0
    play_tick = _note_events._Player._play_tick

    def counted(*args: Any) -> None:
        nonlocal calls
        calls += 1
        play_tick(*args)
    monkeypatch.setattr(_note_events._Player, '_play_tick', counted)
    assert len(_events(song)) == 4 * 64 * 8
    assert calls <= 4 * 64 * 8 * 25                  # (each note's first 20 ticks, to its sustain loop)


def test_channels_carry_on_when_the_order_list_starts_over() -> None:
    """Running off the end continues at the restart position as a jump does: notes keep sounding, and a channel
    remembers its instrument."""
    song = _song(MODSong, {(0, 0): ('C-5', 1, ''), (1, 3): ('', 0, 'B02')}, loop=True)
    song.add_pattern()
    song.add_pattern()
    song.pattern_seq = [0, 1, 2]
    _write(song, {(2, 2): ('G-5', 0, '')}, 1)
    _write(song, {(2, 1): ('E-5', 1, '')}, 2)
    song._restart_position_raw = 1
    end = song.get_song_duration()
    events = _events(song)
    assert [(e.period, e.order_idx, e.instrument_idx, e.end_reason) for e in events] == [
        ('C-5', 0, 1, 'song_end'), ('E-5', 2, 1, 'retrigger'), ('G-5', 1, 1, 'song_end')]
    assert events[0].end_sec == events[2].end_sec == near(end)
    restart = next(row.start_sec for row in song.iter_playback_rows() if row.pattern_idx == 1)
    assert events[1].end_sec == events[2].start_sec == near(restart + 2 * ROW)
    _check_starts(song)


def test_jump_and_break_on_one_row_and_pattern_loops() -> None:
    song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (1, 1): ('', 0, 'E60'), (0, 2): ('D-5', 1, ''),
                          (1, 3): ('', 0, 'E61'), (2, 4): ('', 0, 'B01'), (3, 4): ('', 0, 'D02')}, loop=True)
    song.add_pattern()
    song.pattern_seq = [0, 1]
    _write(song, {(0, 1): ('F-5', 1, ''), (0, 2): ('G-5', 1, '')}, 1)
    events = _events(song)
    assert [(e.period, e.pattern_idx, e.row) for e in events] == [
        ('C-5', 0, 0), ('D-5', 0, 2), ('D-5', 0, 2), ('G-5', 1, 2)]
    _check_starts(song)


def test_xm_an_instrument_number_brings_back_a_faded_note() -> None:
    """XM: a note faded out after its key-off goes on unheard, and an instrument number brings it back (with tone
    portamento too): it is one note, from its start to its end, and nothing new is struck."""
    for later in [('', 1, ''), ('E-5', 1, '3FF')]:
        song = _song(XMSong, {(0, 0): ('C-5', 1, ''), (0, 1): ('off', 0, ''), (0, 16): later}, loop=True)
        song.set_volume_envelope(1, [(0, 64), (10, 64)], sustain=0)
        song.instruments[0].volume_fadeout = 4095
        (event,) = _events(song)
        assert (event.start_sec, event.end_reason) == (0, 'song_end')


def test_digi_volume_slide_00_slides_again() -> None:
    """DIGI remembers the last volume slide (``A00``); MOD does not."""
    cells = {(0, 0): ('C-5', 1, ''), (0, 1): ('', 0, 'A04'), **{(0, row): ('', 0, 'A00') for row in range(2, 64)}}
    events = [_events(_song(cls, cells, loop=True)) for cls in (nodmod.DIGISong, MODSong)]
    assert events[0][0].end_reason == 'volume_zero' and events[0][0].end_sec == near(4 * ROW + TICK)
    assert events[1][0].end_reason == 'song_end'


@pytest.mark.parametrize('command', ['0A', '0D'])
def test_med_zero_slide_has_no_memory(command: str) -> None:
    cells = {(0, 0): ('C-5', 1, ''), (0, 1): ('', 0, command + '04')}
    song = _song(MEDSong, cells, loop=True)
    before = _events(song)
    assert before[0].end_reason == 'song_end'
    for row in range(2, 8):
        song.set_effect(0, 0, row, command + '00')
    assert _events(song) == before
    for row in range(2, 8):
        song.set_effect(0, 0, row, command + '04')
    assert _events(song)[0].end_reason == 'volume_zero'


def test_gt2_one_volume_curve_per_instrument():
    from nodmod import GT2Song
    from nodmod._note_events import _Sounds
    song = GT2Song()
    song.set_sample_pcm(1, bytes([20] * 64))
    song.new_instrument('tone', sample_idx=1)
    song.get_instrument(1).volume_envelope = 1
    song.get_instrument(1).volume_points = [(0, 4096), (4096, 0)]
    sounds = _Sounds(song)
    first = sounds.get(1, 48).envelope
    assert first is not None and sounds.get(1, 49).envelope is first
