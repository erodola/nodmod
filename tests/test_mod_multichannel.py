"""Multi-channel MODs (#52): every tag family loads, plays and saves back with its tag."""
from __future__ import annotations

from pathlib import Path
import os

import pytest

from nodmod import MODSong, load_song, probe_file
from .test_helpers import assert_true


def _song(n_channels: int) -> MODSong:
    song = MODSong()
    song.set_n_channels(n_channels)
    song.load_sample_from_raw([0.5, -0.5] * 32, 1)
    song.add_pattern()
    song.set_sequence([1, 0, 1])
    for ch in range(n_channels):
        song.set_note(0, ch, ch, 1, 'C-4')
        song.set_note(1, ch, 63 - ch, 1, 'E-5', f'C{ch:02X}')
    song.set_effect(0, n_channels - 1, 0, 'F04')
    return song


def _cells(song: MODSong) -> list:
    return [[[repr(note) for note in column] for column in pat.data] for pat in song.patterns]


def _retag(path: str, tag: bytes) -> None:
    data = bytearray(Path(path).read_bytes())
    data[1080:1084] = tag
    Path(path).write_bytes(data)


@pytest.mark.parametrize("n_channels, tag", [(1, b'1CHN'), (6, b'6CHN'), (8, b'8CHN'), (12, b'12CH'), (32, b'32CH')])
def test_channel_counts_round_trip(n_channels: int, tag: bytes, tmp_dir: str) -> None:
    song = _song(n_channels)
    path = os.path.join(tmp_dir, f"multi{n_channels}.mod")
    song.save(path)
    data = Path(path).read_bytes()
    assert_true(data[1080:1084] == tag, f"saved with {tag!r}")
    assert_true(len(data) == 1084 + 2 * 64 * n_channels * 4 + 64, "two patterns of 64 rows x channels x 4 bytes")
    back = load_song(path)
    assert_true(back.n_channels == n_channels and _cells(back) == _cells(song), "same cells")
    assert_true(back.get_song_duration() == song.get_song_duration(), "same length")
    again = os.path.join(tmp_dir, "again.mod")
    back.save(again)
    assert_true(Path(again).read_bytes() == data, "byte for byte")
    probe = probe_file(path)
    assert_true(probe.supported and probe.metadata['n_channels'] == n_channels, f"{probe}")


@pytest.mark.parametrize("tag, n_channels", [(b'OCTA', 8), (b'OKTA', 8), (b'CD81', 8), (b'CD61', 6), (b'TDZ3', 3),
                                             (b'16CN', 16), (b'M&K!', 4), (b'N.T.', 4), (b'M!K!', 4)])
def test_other_tags_keep_their_tag(tag: bytes, n_channels: int, tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "tagged.mod")
    _song(n_channels).save(path)
    _retag(path, tag)
    song = load_song(path)
    assert_true(song.n_channels == n_channels, f"{tag!r}: {song.n_channels} channels")
    out = os.path.join(tmp_dir, "tagged_out.mod")
    song.save(out)
    assert_true(Path(out).read_bytes() == Path(path).read_bytes(), f"{tag!r} saved back byte for byte")
    song.add_channel()
    song.save(out)
    n = n_channels + 1
    expected = b'M.K.' if n == 4 else (f"{n}CHN" if n < 10 else f"{n}CH").encode()
    assert_true(Path(out).read_bytes()[1080:1084] == expected, "a changed channel count gets the usual tag")


def test_flt8_patterns_are_two_four_channel_halves(tmp_dir: str) -> None:
    song = _song(8)
    path = os.path.join(tmp_dir, "eight.mod")
    song.save(path)
    data = bytearray(Path(path).read_bytes())
    # Rewrite as StarTrekker FLT8: orders doubled, each pattern as channels 0-3 then 4-7.
    data[1080:1084] = b'FLT8'
    data[952:952 + 3] = bytes(2 * x for x in data[952:952 + 3])
    for p in range(2):
        start = 1084 + p * 2048
        rows = [data[start + r * 32:start + r * 32 + 32] for r in range(64)]
        data[start:start + 2048] = b''.join(r[:16] for r in rows) + b''.join(r[16:] for r in rows)
    flt8 = os.path.join(tmp_dir, "flt8.mod")
    Path(flt8).write_bytes(data)
    back = load_song(flt8)
    assert_true(back.n_channels == 8 and back.pattern_seq == [1, 0, 1] and _cells(back) == _cells(song), "FLT8 read")
    out = os.path.join(tmp_dir, "flt8_out.mod")
    back.save(out)
    assert_true(Path(out).read_bytes() == bytes(data), "FLT8 saved back byte for byte")


def test_tracker_rules_of_noisetracker_and_startrekker(tmp_dir: str) -> None:
    song = MODSong()
    song.set_effect(0, 0, 0, 'F40')     # tempo 64 in ProTracker, speed 64 in VBlank-only trackers
    song.set_effect(0, 1, 2, 'E62')     # a pattern loop: StarTrekker has no Exy
    song.set_effect(0, 2, 7, 'D10')     # NoiseTracker breaks to row 0
    song.set_sequence([0, 0])
    path = os.path.join(tmp_dir, "rules.mod")
    song.save(path)
    lengths = {}
    for tag in (b'M.K.', b'N.T.', b'FLT4'):
        _retag(path, tag)
        played = list(load_song(path).iter_playback_rows())
        lengths[tag] = (len(played), played[0].speed, [r.row for r in played][8:10])
    assert_true(lengths[b'M.K.'][1] == 6, "ProTracker: F40 is a tempo")
    # NoiseTracker: F40 is a speed, E62 loops rows 0-2 twice, D10 breaks to row 0: 2 x (9 + 5) rows.
    assert_true(lengths[b'N.T.'][:2] == (28, 64), f"NoiseTracker {lengths[b'N.T.']}")
    # StarTrekker: the speed is capped at 31, E62 is ignored and D10 breaks to row 10: 8 + 54 rows.
    assert_true(lengths[b'FLT4'] == (62, 31, [10, 11]), f"StarTrekker {lengths[b'FLT4']}")


def test_flt8_order_tail_with_ff(tmp_dir: str) -> None:
    song = _song(8)
    path = os.path.join(tmp_dir, "e8.mod")
    song.save(path)
    data = bytearray(Path(path).read_bytes())
    data[1080:1084] = b'FLT8'
    data[952:952 + 5] = bytes([2, 0, 2, 0xFF, 0xFF])  # orders past the song length: 0xFF
    for p in range(2):
        start = 1084 + p * 2048
        rows = [data[start + r * 32:start + r * 32 + 32] for r in range(64)]
        data[start:start + 2048] = b''.join(r[:16] for r in rows) + b''.join(r[16:] for r in rows)
    Path(path).write_bytes(data)
    back = load_song(path)
    assert_true(len(back.patterns) == 2 and not back.load_warnings, f"{len(back.patterns)} {back.load_warnings}")
