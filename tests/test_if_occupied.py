"""Effect helpers' if_occupied= option (#72): replace, raise, volume_column, free_channel."""
from __future__ import annotations

import pytest

from nodmod import DBMSong, ITSong, MDLSong, MODSong, MPTMSong, S3MSong, XMSong, load_song_from_bytes
from .test_helpers import assert_raises_msg, assert_true


@pytest.mark.parametrize("cls", [MODSong, XMSong, ITSong, MPTMSong, DBMSong])
@pytest.mark.parametrize("count", [0, 2])
def test_free_channel_keeps_pattern_loops_on_their_channel(cls, count):
    song = cls()
    song.set_pattern_loop(0, 0, 2 if count else 4, 0 if count else 2)
    row = 4 if count else 2
    song.set_vibrato(0, 0, row, 4, 1)
    before = song.to_bytes()
    with pytest.raises(ValueError, match="loop.*channel"):
        song.set_pattern_loop(0, 0, row, count, if_occupied="free_channel")
    assert song.to_bytes() == before
    song.set_pattern_loop(0, 0, row, count)
    assert len(list(load_song_from_bytes(song.to_bytes()).iter_playback_rows())) == 70


def test_shared_pattern_loop_can_move_to_a_free_channel():
    song = S3MSong()
    song.set_pattern_loop(0, 0, 2, 0)
    song.set_vibrato(0, 0, 4, 4, 1)
    assert song.set_pattern_loop(0, 0, 4, 2, if_occupied="free_channel") == 1
    assert len(list(load_song_from_bytes(song.to_bytes()).iter_playback_rows())) == 70


@pytest.mark.parametrize("channel", [0, 1])
def test_dropped_repeat_can_move_only_when_neither_channel_has_loop_memory(channel):
    song = MDLSong()
    song.set_effect(0, 0, 4, '780')
    song.set_effect2(0, 0, 4, 'E62')
    isolated = song.copy()
    assert isolated.set_pattern_loop(0, 0, 4, 2, if_occupied='free_channel') == 1
    assert len(list(isolated.iter_playback_rows())) == 74
    song.set_pattern_loop(0, channel, 2, 0)
    before = song.to_bytes()
    with pytest.raises(ValueError, match="loop.*channel"):
        song.set_pattern_loop(0, 0, 4, 2, if_occupied='free_channel')
    assert song.to_bytes() == before


def test_repeat_cannot_move_away_from_a_marker_in_an_earlier_pattern():
    song = MODSong()
    song.add_pattern()
    song.set_pattern_loop(0, 0, 2, 0)
    song.set_vibrato(1, 0, 4, 4, 1)
    with pytest.raises(ValueError, match="loop.*channel"):
        song.set_pattern_loop(1, 0, 4, 2, if_occupied='free_channel')


def _cell(song, channel, row=0):
    return song.get_note_raw(0, row, channel)


@pytest.mark.parametrize("cls", [MODSong, XMSong, S3MSong, ITSong])
def test_replace_is_the_default_and_raise_refuses(cls) -> None:
    song = cls()
    song.set_arpeggio(0, 0, 0, 3, 7)
    assert_true(song.set_vibrato(0, 0, 0, 4, 2) == 0, "returns the channel written")
    vibrato = _cell(song, 0).effect
    assert_raises_msg(ValueError, "if_occupied='raise'", song.set_arpeggio, 0, 0, 0, 3, 7, if_occupied='raise')
    assert_true(_cell(song, 0).effect == vibrato, "unchanged")
    song.set_vibrato(0, 0, 0, 4, 2, if_occupied='raise')  # the same effect again is fine
    assert_raises_msg(ValueError, "Invalid if_occupied", song.set_vibrato, 0, 0, 0, 4, 2, if_occupied='later')


@pytest.mark.parametrize("cls", [MODSong, XMSong, S3MSong, ITSong])
def test_free_channel_moves_global_effects_only(cls) -> None:
    song = cls()
    song.set_vibrato(0, 1, 0, 4, 2)
    song.set_vibrato(0, 2, 0, 4, 2)
    assert_true(song.set_speed(0, 1, 0, 3, if_occupied='free_channel') == 3, "next free channel to the right")
    assert_true(song.decode_effect(_cell(song, 3).effect).name == 'speed', _cell(song, 3).effect)
    last = song.n_channels - 1
    for ch in range(4, last + 1):
        song.set_vibrato(0, ch, 0, 1, 1)
    assert_true(song.set_tempo(0, last, 0, 140, if_occupied='free_channel') == 0, "then to the left")
    assert_raises_msg(ValueError, "acts on its own channel", song.set_arpeggio, 0, 1, 0, 3, 7, if_occupied='free_channel')
    # Every channel on row 0 now holds an effect.
    assert_raises_msg(ValueError, "no channel with a free effect column", song.set_tempo, 0, 1, 0, 150,
                      if_occupied='free_channel')
    # An empty cell is simply written.
    assert_true(song.set_speed(0, 0, 1, 4, if_occupied='free_channel') == 0, "free cell")


def test_volume_column_xm() -> None:
    song = XMSong()
    song.set_arpeggio(0, 0, 0, 3, 7)
    assert_true(song.set_volume_slide(0, 0, 0, -5, if_occupied='volume_column') is None, "volume column")
    cell = _cell(song, 0)
    assert_true((cell.effect, cell.vol_cmd, cell.vol_val) == ('037', 'd', 5), f"{cell!r}")
    for call, expected in ((lambda: song.set_vibrato(0, 1, 0, 0, 6, if_occupied='volume_column'), ('h', 6)),
                           (lambda: song.set_tone_portamento(0, 2, 0, 0x30, if_occupied='volume_column'), ('g', 3)),
                           (lambda: song.set_volume(0, 3, 0, 0, if_occupied='volume_column'), ('v', 0))):
        channel = len([c for c in range(4) if _cell(song, c).vol_cmd])
        song.set_arpeggio(0, channel, 0, 1, 2)
        call()
        assert_true((_cell(song, channel).vol_cmd, _cell(song, channel).vol_val) == expected, f"{_cell(song, channel)!r}")
    song.set_arpeggio(0, 4, 0, 1, 2)
    assert_raises_msg(ValueError, "no exact equivalent", song.set_vibrato, 0, 4, 0, 4, 6, if_occupied='volume_column')
    assert_raises_msg(ValueError, "no exact equivalent", song.set_volume_slide, 0, 4, 0, 0, if_occupied='volume_column')
    assert_raises_msg(ValueError, "volume-column command", song.set_volume_slide, 0, 0, 0, 2, if_occupied='volume_column')


def test_volume_column_it_and_formats_without_one() -> None:
    song = ITSong()
    song.set_arpeggio(0, 0, 0, 3, 7)
    song.set_portamento(0, 0, 0, 0x10, if_occupied='volume_column')
    assert_true((_cell(song, 0).vol_cmd, _cell(song, 0).vol_val) == ('f', 4), f"{_cell(song, 0)!r}")
    song.set_arpeggio(0, 1, 0, 3, 7)
    song.set_tone_portamento(0, 1, 0, 0x20, if_occupied='volume_column')
    assert_true((_cell(song, 1).vol_cmd, _cell(song, 1).vol_val) == ('g', 5), f"{_cell(song, 1)!r}")
    song.set_arpeggio(0, 2, 0, 3, 7)
    assert_raises_msg(ValueError, "no exact equivalent", song.set_volume_slide, 0, 2, 0, 12, if_occupied='volume_column')
    mod = MODSong()
    mod.set_arpeggio(0, 0, 0, 3, 7)
    assert_raises_msg(ValueError, "MOD has no volume column", mod.set_volume_slide, 0, 0, 0, 2, if_occupied='volume_column')


def test_free_channel_replaces_the_same_kind_and_skips_disabled_s3m_channels() -> None:
    song = MODSong()
    song.set_effect(0, 3, 0, 'F03')
    assert_true(song.set_speed(0, 3, 0, 6, if_occupied='free_channel') == 3, "speed over speed: in place")
    assert_true(_cell(song, 3).effect == 'F06' and not _cell(song, 2).effect, "replaced")
    s3m = S3MSong()
    s3m.set_vibrato(0, 0, 0, 4, 0)
    s3m.set_channel_enabled(1, False)
    assert_true(s3m.set_speed(0, 0, 0, 3, if_occupied='free_channel') == 2, "disabled channel skipped")


def test_pcm_accepts_numpy_numbers() -> None:
    np = pytest.importorskip("numpy")
    from nodmod import as_pcm
    assert_true(list(as_pcm(np.array([0.5, -1.0], dtype=np.float32), 1)) == [64, -128], "float32")


def test_helpers_pass_the_policy_explicitly() -> None:
    """The policy is an argument of each helper, not state left on the song (#106)."""
    import inspect
    import threading
    song = XMSong()
    song.set_tempo(0, 0, 0, 140)
    before = set(vars(song))
    assert_true(song.set_tempo(0, 0, 0, 150, if_occupied='free_channel') == 0, "same kind: replaced in place")
    assert_true(song.set_speed(0, 0, 0, 3, if_occupied='free_channel') == 1, "another kind: next free channel")
    assert_true(song.set_volume_slide(0, 0, 1, 2, if_occupied='volume_column') == 0, "free cell: written as an effect")
    song.set_effect(0, 0, 2, "A0F")
    assert_true(song.set_volume_slide(0, 0, 2, 2, if_occupied='volume_column') is None, "volume column: None")
    assert_true(set(vars(song)) == before, "no attributes left on the song")
    params = inspect.signature(XMSong.set_tempo).parameters
    assert_true(params['if_occupied'].kind is inspect.Parameter.KEYWORD_ONLY, "visible in the signature")
    assert_true(params['if_occupied'].default == 'replace', "default replace")

    # Two threads writing with different policies on different songs do not see each other's.
    songs = [XMSong(), XMSong()]
    for s in songs:
        s.set_effect(0, 0, 0, "A0F")
    errors = []

    def work(s, policy):
        try:
            for _ in range(300):
                if policy == 'raise':
                    with pytest.raises(ValueError):
                        s.set_vibrato(0, 0, 0, 0, 1, if_occupied='raise')
                else:
                    assert s.set_vibrato(0, 0, 0, 0, 1, if_occupied='volume_column') is None
                    s.set_volume_column(0, 0, 0, None)
        except BaseException as exc:          # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(songs[0], 'raise')),
               threading.Thread(target=work, args=(songs[1], 'volume_column'))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert_true(not errors, f"{errors[:1]}")


def _first_column_effect(song, value: int, **kwargs):
    """A channel effect for the first column: a volume, or in MDL (whose volume is the cell's) an arpeggio."""
    if type(song).__name__ == 'MDLSong':
        return song.set_arpeggio(0, 0, 0, value >> 4, value & 15, **kwargs)
    return song.set_volume(0, 0, 0, value, **kwargs)


@pytest.mark.parametrize("cls, tempo, other", [("ULTSong", "F96", "C20"), ("IMFSong", "2FA", "A08"), ("DBMSong", "F96", "C20"),
                                               ("MDLSong", "7FA", "C20"), ("AMSSong", "0FFA", "0A08")])
def test_the_second_effect_column_counts(cls, tempo, other) -> None:
    """ULT and IMF cells have two effect columns: the helpers look at both (#176)."""
    import nodmod
    song_class = getattr(nodmod, cls)
    song = song_class()
    song.set_effect(0, 0, 0, other)
    song.set_effect2(0, 1, 0, tempo)
    assert song.set_pattern_break(0, 0, 0, 5, if_occupied='free_channel') == 2     # channel 1 is not free
    song = song_class()
    song.set_effect2(0, 0, 0, tempo)
    with pytest.raises(ValueError, match="already holds"):
        _first_column_effect(song, 10, if_occupied='raise')
    _first_column_effect(song, 10, if_occupied='second_column')                 # the first column is free
    assert song.get_note_raw(0, 0, 0).effect2 == tempo
    song = song_class()
    song.set_effect2(0, 0, 0, tempo)
    song.set_tempo(0, 0, 0, 200)                                                  # replaced where it is
    cell = song.get_note_raw(0, 0, 0)
    assert cell.effect == '' and song.get_bpm(cell) == 200
    song.set_effect2_rc(0, 0, 0, '')
    assert song.get_note_raw(0, 0, 0).effect2 == ''


def test_set_effect2_needs_a_second_column() -> None:
    with pytest.raises(NotImplementedError, match="one effect column"):
        MODSong().set_effect2(0, 0, 0, 'F06')


@pytest.mark.parametrize("cls, tempo", [("ULTSong", "F96"), ("IMFSong", "2FA"), ("DBMSong", "F96"), ("MDLSong", "7FA"),
                                        ("AMSSong", "0FFA")])
def test_an_effect_already_in_the_second_column_is_not_written_again(cls, tempo) -> None:
    """#181: no duplicate in both columns, and errors name what the cell holds."""
    import nodmod
    song = getattr(nodmod, cls)()
    song.set_effect2(0, 0, 0, tempo)
    song.set_tempo(0, 0, 0, int(tempo[-2:], 16), if_occupied='raise')
    cell = song.get_note_raw(0, 0, 0)
    assert (cell.effect, cell.effect2) == ('', tempo)
    with pytest.raises(ValueError, match=f"already holds {tempo},"):
        # AMS has a volume column, but of even volumes only
        _first_column_effect(song, 0x21 if cls == 'AMSSong' else 0x20, if_occupied='volume_column')


def test_ult_f00_in_the_second_column_is_not_overridden() -> None:
    """``F00`` sets the speed and the tempo: a tempo next to it is refused, as over it (#181)."""
    from nodmod import ULTSong
    song = ULTSong()
    song.set_effect2(0, 0, 0, 'F00')
    with pytest.raises(ValueError, match="second effect column"):
        song.set_tempo(0, 0, 0, 200)
    song.set_effect2(0, 0, 0, 'F06')                 # a speed: the cell plays one of the two, and on
    with pytest.raises(ValueError, match="keep FC8 from playing"):   # channel 0 the tempo has nowhere to go
        song.set_tempo(0, 0, 0, 200)
    song.set_effect2(0, 1, 0, 'F06')                 # on channel 1 it moves to channel 0's free effect column
    song.set_tempo(0, 1, 0, 200)
    assert song.get_note_raw(0, 0, 1).effect == 'FC8'
