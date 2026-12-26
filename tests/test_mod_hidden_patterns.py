"""MOD order entries past the song length (#208): kept through save, edits and copies, never played."""
from __future__ import annotations

from pathlib import Path
import io

import pytest

from nodmod import MODSong, load_song
from .test_helpers import assert_true
from .test_mod_soundtracker import _stk_file


def _to_flt8(data: bytearray, n_patterns: int) -> bytearray:
    """Turn an 8CHN file into a FLT8 one: two 4-channel halves per pattern, doubled orders."""
    data[1080:1084] = b'FLT8'
    data[952:1080] = bytes(2 * x for x in data[952:1080])
    for p in range(n_patterns):
        start = 1084 + p * 2048
        rows = [data[start + r * 32:start + r * 32 + 32] for r in range(64)]
        data[start:start + 2048] = b''.join(r[:16] for r in rows) + b''.join(r[16:] for r in rows)
    return data


def _hidden_file(tag: str = 'M.K.', n_patterns: int = 4, song_length: int = 2) -> bytes:
    """A module whose orders are 0, 1, ..., n_patterns - 1 with only the first ``song_length`` played.

    Pattern p holds a note on row p, so each pattern differs from the others.
    """
    n_channels = 8 if tag == 'FLT8' else {'M.K.': 4, '6CHN': 6, '8CHN': 8}[tag]
    song = MODSong()
    song.set_n_channels(n_channels)
    song.set_sample_pcm_i8(1, bytes(range(64)))
    for _ in range(n_patterns - 1):
        song.add_pattern()
    for p in range(n_patterns):
        song.set_note(p, n_channels - 1, p, 1, 'C-4', 'C20')
    song.set_effect(0, 0, 0, 'F03')
    buf = io.BytesIO()
    song.save(buf)
    data = bytearray(buf.getvalue())
    if tag == 'FLT8':
        data = _to_flt8(data, n_patterns)
    data[950] = song_length
    return bytes(data)


def _load(data: bytes) -> MODSong:
    song = MODSong()
    song.load(io.BytesIO(data))
    return song


def _save(song: MODSong) -> bytes:
    buf = io.BytesIO()
    song.save(buf)
    return buf.getvalue()


def _orders(data: bytes) -> list[int]:
    return list(data[952:1080])


def _cells(song: MODSong) -> list:
    return [[[repr(note) for note in column] for column in pat.data] for pat in song.patterns]


@pytest.mark.parametrize("tag", ['M.K.', '6CHN', '8CHN', 'FLT8'])
def test_hidden_patterns_survive_save_and_reload(tag: str) -> None:
    data = _hidden_file(tag)
    song = _load(data)
    assert_true(song.pattern_seq == [0, 1] and len(song.patterns) == 4, f"{song.pattern_seq} {len(song.patterns)}")
    out = _save(song)
    assert_true(out == data, "an unchanged file saves back byte for byte")
    back = _load(out)
    assert_true(len(back.patterns) == 4 and _cells(back) == _cells(song), "patterns 2 and 3 are still stored")
    assert_true(back.diff(song) == [], f"{back.diff(song)[:3]}")
    step = 2 if tag == 'FLT8' else 1
    assert_true(_orders(out)[:4] == [0, step, 2 * step, 3 * step], f"orders past the song length: {_orders(out)[:4]}")


@pytest.mark.parametrize("tag", ['M.K.', '8CHN', 'FLT8'])
def test_hidden_orders_are_never_played(tag: str) -> None:
    data = _hidden_file(tag)
    pattern_bytes = (len(data) - 1084 - 64) // 4  # four patterns, then the 64-byte sample
    # The same song without the orders past its length, and without patterns 2 and 3.
    plain_data = data[:952 + 2] + bytes(126) + data[1080:1084 + 2 * pattern_bytes] + data[-64:]
    for jump in (False, True):
        song, plain = _load(data), _load(plain_data)
        assert_true(len(song.patterns) == 4 and len(plain.patterns) == 2, f"{len(plain.patterns)}")
        if jump:  # a jump to order 2, past the song length
            song.set_effect(1, 0, 10, 'B02')
            plain.set_effect(1, 0, 10, 'B02')
        rows = [(r.sequence_idx, r.pattern_idx, r.row) for r in song.iter_playback_rows()]
        assert_true(rows == [(r.sequence_idx, r.pattern_idx, r.row) for r in plain.iter_playback_rows()],
                    "same rows played")
        assert_true(song.get_song_duration() == plain.get_song_duration(), "same duration")
        assert_true({p for _, p, _ in rows} == {0, 1}, "only the song's own patterns play")


def test_remove_unused_patterns_drops_hidden_patterns_and_their_orders() -> None:
    song = _load(_hidden_file())
    mapping = song.remove_unused_patterns()
    assert_true(mapping == {0: 0, 1: 1} and len(song.patterns) == 2, f"{mapping}")
    out = _save(song)
    assert_true(_orders(out) == [0, 1] + [0] * 126, f"{_orders(out)[:6]}")
    assert_true(len(out) == 1084 + 2 * 1024 + 64, "two patterns stored")


def test_remove_unused_patterns_renumbers_hidden_orders() -> None:
    data = bytearray(_hidden_file(n_patterns=4, song_length=2))
    data[952:958] = bytes([0, 2, 2, 0, 3, 2])  # plays 0, 2; past the end: 2, 0, 3, 2
    song = _load(bytes(data))
    assert_true(len(song.patterns) == 4, "patterns up to 3 are stored")
    cells = _cells(song)
    song.remove_unused_patterns()
    assert_true(song.pattern_seq == [0, 1] and _cells(song) == [cells[0], cells[2]], "1 and 3 are removed")
    out = _save(song)
    # 2 -> 1 and 0 -> 0 are kept; the entries from the one that named pattern 3 on are dropped.
    assert_true(_orders(out)[:6] == [0, 1, 1, 0, 0, 0], f"{_orders(out)[:6]}")
    assert_true(_cells(_load(out)) == _cells(song), "saved as edited")


@pytest.mark.parametrize("tag", ['M.K.', 'FLT8'])
def test_sequence_edits_keep_the_hidden_orders(tag: str) -> None:
    step = 2 if tag == 'FLT8' else 1
    song = _load(_hidden_file(tag))
    song.remove_pattern(1)  # the song is now [0]; the orders past it follow
    out = _save(song)
    assert_true(_orders(out)[:4] == [0, 2 * step, 3 * step, 0], f"{_orders(out)[:4]}")
    assert_true(len(_load(out).patterns) == 4, "the hidden patterns are still stored")

    song = _load(_hidden_file(tag))
    new = song.add_pattern()
    assert_true(new == 4 and song.pattern_seq == [0, 1, 4], f"{new} {song.pattern_seq}")
    out = _save(song)
    assert_true(_orders(out)[:6] == [x * step for x in [0, 1, 4, 2, 3, 0]], f"{_orders(out)[:6]}")
    back = _load(out)
    assert_true(len(back.patterns) == 5 and _cells(back) == _cells(song), "all five patterns stored")


def test_hidden_orders_are_cut_when_the_song_fills_the_order_list() -> None:
    song = _load(_hidden_file())
    song.set_sequence([0, 1] * 63 + [0])  # 127 orders: one entry left for the orders past the end
    out = _save(song)
    assert_true(_orders(out)[127] == 2 and len(_load(out).patterns) == 3, "pattern 3 is no longer named")
    song.add_to_sequence(1)
    out = _save(song)
    assert_true(len(_load(out).patterns) == 2, "128 orders: nothing past the end")


def test_set_n_channels_keeps_hidden_patterns() -> None:
    song = _load(_hidden_file('FLT8'))
    song.set_n_channels(6)  # FLT8 -> 6CHN: the orders are no longer doubled
    out = _save(song)
    assert_true(out[1080:1084] == b'6CHN' and _orders(out)[:4] == [0, 1, 2, 3], f"{out[1080:1084]} {_orders(out)[:4]}")
    back = _load(out)
    assert_true(len(back.patterns) == 4 and _cells(back) == _cells(song), "all four patterns stored")


def test_copy_keeps_hidden_orders() -> None:
    data = _hidden_file('8CHN')
    song = _load(data)
    twin = song.copy()
    assert_true(_save(twin) == data, "the copy saves the same bytes")
    twin.remove_unused_patterns()
    assert_true(_save(song) == data, "editing the copy leaves the original as it was")


def test_remove_all_patterns_drops_hidden_orders() -> None:
    song = _load(_hidden_file())
    song.remove_all_patterns(sequence_only=False)
    for _ in range(4):
        song.add_pattern()
    out = _save(song)
    assert_true(_orders(out) == [0, 1, 2, 3] + [0] * 124, f"{_orders(out)[:8]}")


def test_hidden_orders_naming_missing_patterns_are_dropped() -> None:
    data = bytearray(_hidden_file(n_patterns=2, song_length=2))
    data[954:956] = bytes([0xFF, 1])  # 0xFF names no stored pattern: saved as it is (#260)
    song = _load(bytes(data))
    assert_true(len(song.patterns) == 2, f"{len(song.patterns)}")
    out = _save(song)
    assert_true(out == bytes(data) and len(_load(out).patterns) == 2, f"{_orders(out)[:4]}")

    data = bytearray(_hidden_file(n_patterns=2, song_length=2))
    data[954] = 5  # past the end: pattern 5, which the file (sized for patterns 0 and 1) does not store
    song = _load(bytes(data))
    assert_true(len(song.patterns) == 2, f"{len(song.patterns)}")
    for _ in range(4):
        song.add_pattern()  # a new pattern 5 does not take the missing one's place past the end
    assert_true(_orders(_save(song)) == [0, 1, 2, 3, 4, 5] + [0] * 122, f"{_orders(_save(song))[:8]}")


def test_converted_soundtracker_module_keeps_hidden_patterns(tmp_dir: str) -> None:
    path = f"{tmp_dir}/stk.mod"
    data = bytearray(_stk_file(path, {}, orders=[0, 1]))
    data[470] = 1  # song length 1: pattern 1 is named only past the end
    Path(path).write_bytes(data)
    song = load_song(path)
    assert_true(song.soundtracker_version is not None and len(song.patterns) == 2, "hidden pattern loaded")
    song.convert_to_31_samples()
    out = _save(song)
    back = _load(out)
    assert_true(out[1080:1084] == b'M.K.' and _orders(out)[:2] == [0, 1], f"{_orders(out)[:2]}")
    assert_true(len(back.patterns) == 2 and _cells(back) == _cells(song), "the hidden pattern is still stored")
