"""MOD: FLT8 / EXO8 songs hold at most 64 patterns (#234); a song length above 128 is read as 128 (#235)."""
from __future__ import annotations

import io

import pytest

from nodmod import MODSong, detect_format, load_song, probe_file


def _flt8(tag: str = 'FLT8') -> MODSong:
    song = MODSong()
    song.set_n_channels(8)
    data = bytearray(song.to_bytes())
    data[1080:1084] = tag.encode('latin-1')
    flt8 = MODSong()
    flt8.load(io.BytesIO(bytes(data)))
    return flt8


@pytest.mark.parametrize('tag', ['FLT8', 'EXO8'])
def test_flt8_refuses_the_65th_pattern(tag: str) -> None:
    song = _flt8(tag)
    for _ in range(63):
        song.add_pattern()
    assert len(song.patterns) == 64
    song.set_note(63, 7, 5, 0, 'C-4')
    for add in (song.add_pattern, lambda: song.insert_pattern(0), lambda: song.duplicate_pattern(0),
                lambda: song.copy_pattern_from(song, 0)):
        with pytest.raises(ValueError, match='at most 64 patterns'):
            add()
    assert len(song.patterns) == 64 and len(song.pattern_seq) == 64
    back = MODSong()
    back.load(io.BytesIO(song.to_bytes()))
    assert len(back.patterns) == 64 and back.pattern_seq == list(range(64))
    assert back.diff(song) == []


def test_other_eight_channel_tags_keep_128_patterns() -> None:
    song = MODSong()
    song.set_n_channels(8)                      # 8CHN
    for _ in range(127):
        song.add_pattern()
    back = MODSong()
    back.load(io.BytesIO(song.to_bytes()))
    assert len(back.patterns) == 128 and back.pattern_seq == list(range(128))
    song = _flt8()
    song.remove_channel(7)                       # 7CHN: no longer stored as halves
    for _ in range(70):
        song.add_pattern()
    assert len(song.patterns) == 71


def test_flt8_save_refuses_more_than_64_patterns() -> None:
    song = _flt8()
    song._magic = '8CHN'                         # how a song gets there: patterns added under another tag
    for _ in range(69):
        song.add_pattern()
    song._magic = 'FLT8'
    with pytest.raises(OverflowError, match='up to 64'):
        song.to_bytes()


def _long_song(song_length: int) -> bytes:
    song = MODSong()
    song.add_pattern()
    song.set_note(1, 0, 0, 0, 'C-4')
    data = bytearray(song.to_bytes())
    data[950] = song_length
    data[952:1080] = bytes(i % 2 for i in range(128))      # orders 0, 1, 0, 1, ...
    return bytes(data)


@pytest.mark.parametrize('song_length', [129, 200, 255])
def test_song_length_above_128_is_read_as_128(song_length: int, tmp_path) -> None:
    data = _long_song(song_length)
    song = MODSong()
    song.load(io.BytesIO(data))
    assert song.pattern_seq == [i % 2 for i in range(128)]
    assert len(song.patterns) == 2
    assert any('song length' in w for w in song.load_warnings)
    saved = song.to_bytes()
    assert saved[950] == 128 and saved[:950] + saved[951:] == data[:950] + data[951:]
    loaded = load_song(io.BytesIO(data))
    assert loaded.pattern_seq == song.pattern_seq and loaded.to_bytes() == saved
    path = tmp_path / 'long.mod'
    path.write_bytes(data)
    probe = probe_file(str(path))
    assert probe.supported and probe.errors == ()
    assert any('song length' in w for w in probe.warnings)


def test_song_length_128_loads_without_warning() -> None:
    data = _long_song(128)
    song = MODSong()
    song.load(io.BytesIO(data))
    assert len(song.pattern_seq) == 128 and song.load_warnings == []
    assert song.to_bytes() == data


def test_untagged_soundtracker_song_length_above_128_is_still_refused(tmp_path) -> None:
    """A 15-sample module has no tag: its song length is one of the checks that recognize it."""
    from .test_mod_soundtracker import _stk_file
    path = str(tmp_path / 'song.stk')
    data = bytearray(_stk_file(path, {}))
    assert detect_format(path) == 'mod' and probe_file(path).supported
    data[470] = 129
    with open(path, 'wb') as fh:
        fh.write(data)
    # (.stk is a MOD extension, #331: detected as MOD by its name, then refused as .mod files are)
    assert not probe_file(path).supported
    with pytest.raises(NotImplementedError):
        MODSong().load(io.BytesIO(bytes(data)))
