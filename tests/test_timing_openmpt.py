"""MOD, XM and S3M playback order and timing, checked against OpenMPT.

Each case builds a small song exercising one rule of ``nodmod.playback``;
the expected lengths are what ``openmpt123 --info`` (libopenmpt 0.8) reports
for the saved file.
"""
from __future__ import annotations

import os

import pytest

from nodmod import ITSong, MODSong, S3MSong, STMSong, STXSong, XMSong, load_song
from .test_helpers import assert_true


def mod(n_patterns: int = 1, orders: list[int] | None = None) -> MODSong:
    """Return a MOD of ``n_patterns`` empty patterns played in order (or ``orders``)."""
    s = MODSong()
    for _ in range(n_patterns - 1):
        s.add_pattern()
    if orders is not None:
        s.pattern_seq = list(orders)
    return s


def xm(n_patterns: int = 1, orders: list[int] | None = None, rows: int = 64) -> XMSong:
    """Return a 4-channel XM of ``n_patterns`` empty patterns played in order (or ``orders``)."""
    s = XMSong()
    s.set_n_channels(4)
    # OpenMPT reads the last pattern as empty when nothing follows it in the file,
    # so give the song an instrument (stored after the patterns).
    s.new_instrument("x")
    s.patterns = []
    s.pattern_seq = []
    for _ in range(n_patterns):
        s.add_pattern(rows)
    if orders is not None:
        s.pattern_seq = list(orders)
    return s


def s3m(n_patterns: int = 1, orders: list[int] | None = None) -> S3MSong:
    """Return a 4-channel S3M of ``n_patterns`` empty patterns played in order (or raw ``orders``)."""
    s = S3MSong()
    s.set_n_channels(4)
    for _ in range(n_patterns - 1):
        s.add_pattern()
    if orders is not None:
        s.order_list_raw = list(orders) + [0xFF]
        s.pattern_seq = [o for o in orders if o != 0xFE]
    return s


def fx(s, *cells: tuple[int, int, int, str]):
    """Set effects given as ``(pattern, channel, row, effect)``."""
    for pat, ch, row, effect in cells:
        s.patterns[pat].data[ch][row].effect = effect
    return s


def _mod_restart() -> MODSong:
    s = fx(mod(3), (0, 0, 63, 'B02'))  # order 1 is skipped on the first pass...
    s.set_restart_position(1)          # ...and played after the restart
    return s


def _mod_vblank() -> MODSong:
    # F1F then F20 on separate rows: with tempo timing this lasts over 8 minutes,
    # with VBlank timing (F20 = speed 32) much less, so OpenMPT picks VBlank.
    return fx(mod(4), (0, 0, 0, 'F1F'), (0, 0, 1, 'F20'))


def _xm_restart() -> XMSong:
    s = fx(xm(3), (0, 0, 63, 'B02'))
    s.set_song_restart(1)
    return s


def _s3m_disabled_channel() -> S3MSong:
    s = fx(s3m(), (0, 1, 0, 'A10'), (0, 2, 4, 'C00'))
    s.set_channel_enabled(1, False)  # ST3 ignores the speed change on the disabled channel
    return s


OPENMPT_CASES = {
    # MOD
    'mod plain': (lambda: mod(2), 15.359),
    'mod backward jump ends the song': (lambda: fx(mod(3), (2, 0, 10, 'B01')), 16.679),
    'mod jump past the order list restarts': (lambda: fx(mod(2), (0, 0, 5, 'B05')), 0.72),
    'mod Dxx right of Bxx keeps its row': (lambda: fx(mod(2), (0, 0, 3, 'B01'), (0, 1, 3, 'D10')), 6.96),
    'mod Bxx right of Dxx goes to row 0': (lambda: fx(mod(3), (0, 0, 3, 'D10'), (0, 1, 3, 'B02')), 8.16),
    'mod break with a single order': (lambda: fx(mod(1), (0, 0, 20, 'D10')), 2.52),
    'mod break past the last row': (lambda: fx(mod(2), (0, 0, 2, 'D70')), 8.04),
    'mod F00 is ignored': (lambda: fx(mod(1), (0, 0, 0, 'F00'), (0, 0, 1, 'F03')), 3.9),
    'mod speed and tempo': (lambda: fx(mod(1), (0, 0, 0, 'F03'), (0, 1, 0, 'F96'), (0, 0, 9, 'FFF')), 2.065),
    'mod pattern loop': (lambda: fx(mod(1), (0, 0, 4, 'E60'), (0, 0, 8, 'E62')), 8.88),
    'mod nested loops on two channels': (
        lambda: fx(mod(1), (0, 0, 4, 'E60'), (0, 0, 8, 'E61'), (0, 1, 2, 'E60'), (0, 1, 12, 'E62')), 12.119),
    'mod row delay': (lambda: fx(mod(1), (0, 0, 3, 'EE2'), (0, 1, 3, 'EE4')), 8.16),
    'mod break on a delayed row skips the target row': (
        lambda: fx(mod(2), (0, 0, 5, 'EE2'), (0, 1, 5, 'D10')), 7.32),
    'mod loop after a row delay skips the loop start': (
        lambda: fx(mod(1), (0, 0, 2, 'E60'), (0, 0, 6, 'E61'), (0, 1, 6, 'EE1')), 8.4),
    'mod restart position': (_mod_restart, 23.04),
    'mod VBlank timing': (_mod_vblank, 163.819),
    # XM
    'xm plain, short patterns': (lambda: xm(2, rows=32), 7.68),
    'xm E60 quirk: next pattern starts at the loop row': (
        lambda: fx(xm(2), (0, 0, 8, 'E60'), (0, 0, 12, 'E61')), 14.999),
    'xm Bxx clears the E60 quirk': (
        lambda: fx(xm(3), (0, 0, 8, 'E60'), (0, 0, 12, 'E61'), (0, 0, 40, 'B01')), 20.879),
    'xm loop overrides a break to its left': (
        lambda: fx(xm(2), (0, 1, 4, 'E60'), (0, 0, 10, 'D05'), (0, 1, 10, 'E61')), 16.439),
    'xm Bxx right of Dxx goes to row 0': (lambda: fx(xm(3), (0, 0, 3, 'D10'), (0, 1, 3, 'B02')), 8.16),
    'xm F00 is ignored': (lambda: fx(xm(1), (0, 0, 0, 'F00'), (0, 0, 1, 'F03')), 3.9),
    'xm speed and tempo': (lambda: fx(xm(1), (0, 0, 0, 'F02'), (0, 1, 0, 'F40')), 5.0),
    'xm row delay, rightmost wins': (lambda: fx(xm(1), (0, 0, 3, 'EE4'), (0, 1, 3, 'EE1')), 7.8),
    'xm order naming a missing pattern is skipped': (lambda: xm(1, orders=[0, 5, 0]), 15.359),
    'xm restart position': (_xm_restart, 23.04),
    # S3M
    's3m plain': (lambda: s3m(2), 15.359),
    's3m one loop shared by all channels': (lambda: fx(s3m(), (0, 0, 4, 'SB0'), (0, 1, 8, 'SB1')), 8.28),
    's3m loop start resets at a new pattern': (lambda: fx(s3m(2), (0, 0, 4, 'SB0'), (1, 0, 8, 'SB1')), 16.439),
    's3m next loop starts after the finished one': (
        lambda: fx(s3m(), (0, 0, 2, 'SB0'), (0, 0, 4, 'SB1'), (0, 0, 6, 'SB1')), 8.28),
    's3m SE0 is ignored': (lambda: fx(s3m(), (0, 0, 3, 'SE0'), (0, 1, 3, 'SE2')), 7.92),
    's3m break row is decimal': (lambda: fx(s3m(2), (0, 0, 3, 'C10')), 6.96),
    's3m break past row 63 is ignored': (lambda: fx(s3m(2), (0, 0, 3, 'C70')), 15.359),
    's3m effects on disabled channels are ignored': (_s3m_disabled_channel, 0.6),
    's3m +++ entries and Bxx order positions': (lambda: fx(s3m(2, orders=[0, 0xFE, 1]), (0, 0, 0, 'B02')), 7.8),
    's3m self jump ends the song': (lambda: fx(s3m(), (0, 0, 63, 'B00')), 7.68),
    's3m tempo slide': (lambda: fx(s3m(), (0, 0, 0, 'T60'), (0, 0, 1, 'T05'), (0, 0, 9, 'T18')), 9.278),
    's3m T00 repeats the last tempo command': (lambda: fx(s3m(), (0, 0, 1, 'T05'), (0, 0, 2, 'T00')), 12.669),
}


@pytest.mark.parametrize("name", list(OPENMPT_CASES))
def test_song_length_matches_openmpt(name: str, monkeypatch) -> None:
    # OpenMPT reports lengths with whole-sample ticks at 48 kHz, timing tempo-slide rows at their final tempo.
    for cls in (MODSong, XMSong, S3MSong):
        monkeypatch.setattr(cls, "get_tick_duration", staticmethod(lambda bpm: (120000 // bpm) / 48000))
        monkeypatch.setattr(cls, "_SLIDE_TEMPO_PER_TICK", False)
    build, expected = OPENMPT_CASES[name]
    duration = build().get_song_duration()
    assert_true(abs(duration - expected) < 0.0015, f"{name}: {duration:.4f} s, OpenMPT {expected:.3f} s")


def _past_end_marker(cls, end: int, effect: str | None):
    """Orders ``0, end marker, 1``; pattern 0 sets speed 3 and may hold ``effect`` on row 10."""
    s = cls()
    s.add_pattern()
    s.add_pattern()
    s.set_effect(0, 1, 0, 'A30' if end == 99 else 'A03')
    n_orders = 128 if end == 99 else 3
    s.order_list_raw = [0, end, 1] + [end] * (n_orders - 3)
    s.pattern_seq = [0]
    if effect:
        s.set_effect(0, 0, 10, effect)
    return s


@pytest.mark.parametrize('cls', [S3MSong, ITSong])
def test_jump_past_the_end_marker(cls) -> None:
    # OpenMPT plays orders stored after "---" when Bxx jumps there (#90); lengths from openmpt123
    rows = [(r.sequence_idx, r.pattern_idx, r.row) for r in _past_end_marker(cls, 0xFF, 'B02').iter_playback_rows()]
    assert_true(len(rows) == 11 + 64 and rows[11] == (None, 1, 0),
                f"pattern 1 plays, outside pattern_seq: {rows[10:12]}")
    assert_true(abs(_past_end_marker(cls, 0xFF, 'B02').get_song_duration() - 4.5) < 1e-9, "4.5 s")
    assert_true(abs(_past_end_marker(cls, 0xFF, 'B01').get_song_duration() - 0.66) < 1e-9,
                "a jump onto the marker restarts: 0.66 s")
    assert_true(abs(_past_end_marker(cls, 0xFF, None).get_song_duration() - 3.84) < 1e-9,
                "played in order, the marker ends the song: 3.84 s")


def test_stm_jump_past_the_end_marker() -> None:
    # OpenMPT moves STM's Bxx to the pattern's last row: pattern 0 plays whole, then pattern 1
    song = _past_end_marker(STMSong, 99, 'B02')
    rows = [(r.sequence_idx, r.pattern_idx, r.row) for r in song.iter_playback_rows()]
    assert_true(len(rows) == 128 and rows[64] == (None, 1, 0), f"pattern 1 plays: {rows[63:65]}")
    assert_true(len(list(_past_end_marker(STMSong, 99, None).iter_playback_rows())) == 64, "the marker ends the song")



@pytest.mark.parametrize('cls', [STMSong, STXSong])
def test_stm_orders_after_the_end_marker_survive_edits(cls, tmp_dir: str) -> None:
    # an edit of pattern_seq keeps the orders stored after the end marker, which a Bxx plays (#90)
    song = _past_end_marker(cls, 99, 'B02')
    before = song.get_song_duration()
    copy_idx = song.duplicate_pattern(0)          # pattern_seq [0, 2]: the end marker moves one entry on
    song.set_sequence([copy_idx])                 # [2]: the same music, from another pattern
    assert_true(song.order_list_raw[:3] == [copy_idx, 99, 1], f"the tail is kept: {song.order_list_raw[:4]}")
    out = os.path.join(tmp_dir, "a." + song.file_extension)
    song.save(out)
    back = load_song(out)
    assert_true(abs(song.get_song_duration() - before) < 1e-9 and abs(back.get_song_duration() - before) < 1e-9,
                "pattern 1 still plays after the jump")


@pytest.mark.parametrize("tracker, name, pad, restart, flags, seconds", [
    ('', 'new song', 0x20, 0, 0, 7.68),                         # unknown tracker: pattern 0, as FT2
    ('OpenMPT 1.31', 'x', 0x20, 0, 0, 0.0),                     # OpenMPT allows an empty song
    ('MilkyTracker 1.0', 'x', 0x20, 0, 0, 7.68),
    ('FastTracker v2.00', 'abc', 0x20, 0, 0, 7.68),             # FT2
    ('FastTracker v2.00', 'abc', 0x20, 0, 0x1000, 0.0),         # new ModPlug: extended filter range
    ('FastTracker v2.00', 'abc', 0x00, 0, 0, 0.0),              # FT2 clone: zero-padded name
    ('FastTracker v2.00', 'abc\x00', 0x20, 0, 0, 7.68),         # PlayerPRO: zero, then spaces
    ('FastTracker v2.00', 'abc\x00', 0x20, 2, 0, 0.0),          # ... but a restart position: FT2 clone
    ('FastTracker v2.00', 'abc\x00def', 0x20, 0, 0, 0.0),
])
def test_xm_empty_order_list(tmp_path, tracker, name, pad, restart, flags, seconds) -> None:
    """An XM with no orders plays pattern 0, unless OpenMPT credits a tracker that allows an empty song (#120)."""
    s = xm()
    s.pattern_seq = []
    s.tracker_name, s.songname, s.song_restart, s.flags = tracker, name, restart, flags
    s._name_padding['songname'] = pad
    path = tmp_path / "empty.xm"
    s.save(str(path))
    for song in (s, load_song(str(path))):
        assert_true(abs(song.get_song_duration() - seconds) < 1e-6, f"{song.get_song_duration()} s, OpenMPT {seconds}")
