"""v1.2.0 follow-ups in shared code (#212): detection, multi-column effect writes, scale_tempo."""
from __future__ import annotations

from pathlib import Path
import io
import os

import pytest

from nodmod import (AMSSong, DBMSong, IMFSong, MDLSong, S3MSong, ULTSong, detect_format, detect_format_from_bytes,
                    load_song, probe_file)


def _cells(song, channel: int = 0, row: int = 0):
    cell = song.get_note_raw(0, row, channel)
    return tuple(getattr(cell, column) for column in song._EFFECT_COLUMNS)


def _saved(song) -> bytes:
    out = io.BytesIO()
    song.save(out)
    return out.getvalue()


# Detection ---------------------------------------------------------------------------------------

def _check_not_s3m(tmp_path, data: bytes, fmt: str, name: str) -> None:
    assert data[44:48] == b'SCRM' and data[29] == 0x10        # what an S3M header has there
    path = os.path.join(tmp_path, name)
    Path(path).write_bytes(data)
    assert detect_format(path) == fmt and detect_format_from_bytes(data) == fmt
    probe = probe_file(path)
    assert probe.detected_format == fmt and probe.supported, probe
    assert type(load_song(path)).__name__ == f"{fmt.upper()}Song"


def test_ams_v2_header_fields_at_byte_29_are_not_an_s3m_type(tmp_path) -> None:
    # A Velvet Studio title is 0-30 characters long: byte 29 can be the speed or a count.
    song = AMSSong()
    song.set_songname('My Cool Song')                # 12 characters: byte 29 is the speed
    song.set_default_speed(16)
    song.set_artist('DJ Test SCRM')
    _check_not_s3m(tmp_path, _saved(song), 'ams', 'speed.ams')

    song = AMSSong()
    song.set_songname('A' * 18)                      # byte 29: the pattern count
    for _ in range(15):
        song.add_pattern()
    song.set_artist('XXSCRM')
    _check_not_s3m(tmp_path, _saved(song), 'ams', 'patterns.ams')

    song = AMSSong()
    song.set_songname('A' * 16)                      # byte 29: the order count
    song.pattern_seq = [0] * 16
    song.set_artist('A' * 4 + 'SCRM')
    _check_not_s3m(tmp_path, _saved(song), 'ams', 'orders.ams')


@pytest.mark.parametrize("cls, title_at, text_at", [(DBMSong, 16, 16), (MDLSong, 11, 43)])
def test_dbm_mdl_text_like_an_s3m_header_is_not_an_s3m(tmp_path, cls, title_at, text_at) -> None:
    song = cls()
    song.set_songname('A' * 32)
    if cls is MDLSong:
        song.set_artist('A' * 20)
    data = bytearray(_saved(song))
    assert data[title_at:title_at + 20] == b'A' * 20 and data[text_at:text_at + 5] == b'AAAAA'
    data[29] = 0x10                                  # in the title
    data[44:48] = b'SCRM'                            # in the title (DBM) or the composer (MDL)
    _check_not_s3m(tmp_path, bytes(data), cls.__name__[:3].lower(), 'x.' + cls.__name__[:3].lower())


def test_extremes_tracker_title_like_an_s3m_header_is_not_an_s3m(tmp_path) -> None:
    song = AMSSong()
    song.version = 0x130
    song.set_songname('A' * 30)
    data = bytearray(_saved(song))
    assert data[19:49] == b'A' * 30
    data[29] = 0x10
    data[44:48] = b'SCRM'
    _check_not_s3m(tmp_path, bytes(data), 'ams', 'v1.ams')


def test_an_s3m_titled_like_another_format_is_still_an_s3m(tmp_path) -> None:
    for title in ('DBM0', 'DMDL', 'Extreme', 'AMShdr\x1a'):
        song = S3MSong()
        song.set_songname(title)
        data = _saved(song)
        assert detect_format_from_bytes(data) == 's3m', title
        path = os.path.join(tmp_path, 'x.s3m')
        Path(path).write_bytes(data)
        assert probe_file(path).supported and isinstance(load_song(path), S3MSong)


# Effect helpers in cells with several effect columns ---------------------------------------------

def test_ams_same_command_as_another_column_replaces_the_one_that_plays() -> None:
    # Of two speeds (or tempos) in an AMS cell the later plays: writing the first one's value replaces it.
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F03')
    song.set_effect(0, 0, 0, '0F05', column='effect2')
    assert song.set_speed(0, 0, 0, 3) == 0
    assert _cells(song) == ('0F03', '0F03', '', '') and song.get_ticks_per_row(song.get_note_raw(0, 0, 0)) == 3
    assert song.get_song_duration() == pytest.approx(64 * 3 * 0.02)
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F80')
    song.set_effect(0, 0, 0, '0FA0', column='effect2')
    song.set_tempo(0, 0, 0, 128)
    assert _cells(song) == ('0F80', '0F80', '', '') and song.get_bpm(song.get_note_raw(0, 0, 0)) == 128
    assert song.get_song_duration() == pytest.approx(64 * 6 * 2.5 / 128)


@pytest.mark.parametrize("cls, first, second, plays", [
    (DBMSong, 'F03', 'F05', 3),      # DBM and MDL: the second column's speed plays
    (MDLSong, 'F03', 'F05', 3),
    (ULTSong, 'F05', 'F03', 5),      # ULT and IMF: the first column's
    (IMFSong, '105', '103', 5),
    (ULTSong, 'F03', 'F05', 5),      # the second column's speed does not play: it is not taken as written
    (IMFSong, '103', '105', 5),
])
def test_two_column_same_command_as_the_other_column(cls, first, second, plays) -> None:
    song = cls()
    song.set_effect(0, 0, 0, first)
    song.set_effect2(0, 0, 0, second)
    song.set_speed(0, 0, 0, plays)
    assert song.get_ticks_per_row(song.get_note_raw(0, 0, 0)) == plays, _cells(song)
    assert song.get_song_duration() == pytest.approx(64 * plays * 0.02)


def test_ams_command_held_but_dropped_is_written_where_it_plays() -> None:
    # The cell holds 0F80, but its speed drops it: the tempo goes to a free channel.
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F03')
    song.set_effect(0, 0, 0, '0F80', column='effect2')
    assert song.set_tempo(0, 0, 0, 128, if_occupied='free_channel') == 1
    assert _cells(song, 1) == ('0F80', '', '', '') and song.get_bpm(song.get_note_raw(0, 0, 1)) == 128
    assert [row.tempo for row in song.iter_playback_rows()][:2] == [128, 128]
    for policy, match in (('replace', "keep 0F80 from playing"), ('raise', "already holds 0F03"),
                          ('second_column', "keep 0F80 from playing")):
        song = AMSSong()
        song.set_effect(0, 0, 0, '0F03')
        song.set_effect(0, 0, 0, '0F80', column='effect2')
        with pytest.raises(ValueError, match=match):
            song.set_tempo(0, 0, 0, 128, if_occupied=policy)
        assert _cells(song) == ('0F03', '0F80', '', '')


@pytest.mark.parametrize("cls, cells, call, args", [
    (ULTSong, ('D05', 'F03'), 'set_speed', (3,)),            # the break plays; the speed has nowhere to go
    (MDLSong, ('780', 'E62'), 'set_pattern_loop', (2,)),     # the tempo plays, not the loop
    (DBMSong, ('E62', 'EE2'), 'set_pattern_delay', (2,)),    # the loop plays, not the delay
])
def test_two_column_command_held_but_dropped_is_not_taken_as_written(cls, cells, call, args) -> None:
    song = cls()
    song.set_effect(0, 0, 0, cells[0])
    song.set_effect2(0, 0, 0, cells[1])
    with pytest.raises(ValueError, match="already holds"):
        getattr(song, call)(0, 0, 0, *args, if_occupied='raise')
    assert getattr(song, call)(0, 0, 0, *args, if_occupied='free_channel') == 1
    assert _cells(song, 1)[0] == cells[1]
    pat = song.patterns[0]
    played = {(letter, param) for _, letter, param in song._timing_setup().commands(pat, 0)}
    alone = cls()
    getattr(alone, call)(0, 0, 0, *args)
    assert {(letter, param) for _, letter, param in alone._timing_setup().commands(alone.patterns[0], 0)} <= played


def test_ams_command_changed_by_a_parameter_command_after_it() -> None:
    # 2D05 after a tempo makes it a tempo slide: a tempo written there would not play.
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F80')
    song.set_effect(0, 0, 0, '2D05', column='effect2')
    before = song.get_song_duration()
    with pytest.raises(ValueError, match="2D05 would keep 0F8C from playing"):
        song.set_tempo(0, 0, 0, 140)
    assert _cells(song) == ('0F80', '2D05', '', '') and song.get_song_duration() == before
    song = AMSSong()
    song.set_effect(0, 0, 0, '2D05', column='effect2')
    with pytest.raises(ValueError, match="keep 0F03 from playing"):
        song.set_speed(0, 0, 0, 3)
    assert song.set_speed(0, 0, 0, 3, if_occupied='free_channel') == 1
    assert song.get_song_duration() == pytest.approx(64 * 3 * 0.02)


def test_a_channel_effect_that_cannot_play_does_not_suggest_a_free_channel() -> None:
    song = AMSSong()
    song.set_effect(0, 0, 0, '0E60', column='effect2')
    with pytest.raises(ValueError, match="from playing. Clear the other column") as info:
        song.set_portamento(0, 0, 0, 3)
    assert 'free_channel' not in str(info.value)
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F03', column='effect2')
    with pytest.raises(ValueError, match=r"from playing. Use a free channel \(if_occupied='free_channel'\)"):
        song.set_tempo(0, 0, 0, 0x90)


# scale_tempo -------------------------------------------------------------------------------------

def test_scale_tempo_skips_a_tempo_that_does_not_play() -> None:
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F20')
    song.set_effect(0, 0, 0, '0F03', column='effect2')   # the speed drops the tempo
    before = song.get_song_duration()
    assert song.scale_tempo(0.5) == []
    assert _cells(song) == ('0F20', '0F03', '', '')     # it cannot be halved: left as it is
    assert song.get_song_duration() == pytest.approx(2 * before)
    song.scale_tempo(2)
    assert _cells(song) == ('0F40', '0F03', '', '')     # it can be doubled: scaled with the rest
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F20')                    # one that plays still refuses
    with pytest.raises(ValueError, match="tempo 32 would become 16"):
        song.scale_tempo(0.5)
    song = MDLSong()                                    # MDL: the cell plays the speed, not the tempo
    song.set_effect(0, 0, 0, 'F03')
    song.set_effect2(0, 0, 0, '7F0')
    assert song.get_bpm(song.get_note_raw(0, 0, 0)) is None
    song.scale_tempo(2)                                 # 240 BPM cannot be doubled
    assert _cells(song) == ('F03', '7F0')
