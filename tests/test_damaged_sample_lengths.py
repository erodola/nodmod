"""A damaged sample length loads only the data the file holds, as OpenMPT does (#113)."""
from __future__ import annotations

import random
import struct
import time
from pathlib import Path

import pytest

from nodmod import DIGISong, ITSong, MTMSong, XMSong, load_song
from .test_helpers import assert_true
from .test_it_load import _encode_channel, build_it, sample_header

FRAMES = 0x40000 + 4321       # longer than OpenMPT's limit for keeping a cut sample's length
HUGE = 0x7FFF0000


def _song(fmt: str):
    pcm = [0.5, -0.25, 0.75, -1.0] * (FRAMES // 4) + [0.5] * (FRAMES % 4)
    if fmt == 'xm':
        song = XMSong()
        song.new_instrument('lead')
        song.load_sample_from_raw(1, pcm, 1)
    elif fmt == 'it':
        song = ITSong()
        song.load_sample_from_raw(pcm, 1)
    elif fmt == 'mtm':
        song = MTMSong()
        song.load_sample_from_raw(pcm)
    else:
        song = DIGISong()
        song.load_sample_from_raw(pcm)
    return song


def _sample(song, fmt: str):
    return song.instruments[0].samples[0] if fmt == 'xm' else song.samples[0]


def _with_length(data: bytes, old: int, new: int, big_endian: bool) -> bytes:
    fmt = '>I' if big_endian else '<I'
    stored = struct.pack(fmt, old)
    assert data.count(stored) == 1, "the length field is found by its value"
    return data.replace(stored, struct.pack(fmt, new))


def _load_quickly(path: Path):
    start = time.perf_counter()
    song = load_song(str(path))
    assert_true(time.perf_counter() - start < 10, "no huge allocation")
    return song


@pytest.mark.parametrize('fmt', ['xm', 'it', 'mtm', 'digi'])
def test_huge_length_keeps_the_data_present(tmp_path: Path, fmt: str) -> None:
    song = _song(fmt)
    path = tmp_path / f"a.{fmt}"
    song.save(str(path))
    data = _with_length(path.read_bytes(), FRAMES, HUGE, big_endian=fmt == 'digi')
    path.write_bytes(data)
    back = _load_quickly(path)
    smp = _sample(back, fmt)
    n = len(smp.waveform)
    assert_true(FRAMES <= n <= len(data), f"the frames the file holds: {n}")
    assert_true(list(smp.waveform[:8]) == list(_sample(song, fmt).waveform[:8]), "the data is read")
    assert_true(any("claims" in w for w in back.load_warnings), f"reported: {back.load_warnings}")
    out = tmp_path / f"again.{fmt}"
    back.save(str(out))
    assert_true(out.stat().st_size < 2 * len(data), "saved at the size it loaded")


@pytest.mark.parametrize('fmt', ['xm', 'mtm', 'digi'])     # their sample data is at the end of the file
def test_short_cut_sample_keeps_its_length(tmp_path: Path, fmt: str) -> None:
    """Up to 0x40000 frames, the part past the end of the file is silent, as in OpenMPT."""
    song = _song(fmt)
    del _sample(song, fmt).waveform[0x100:]
    path = tmp_path / f"a.{fmt}"
    song.save(str(path))
    path.write_bytes(path.read_bytes()[:-0x80])
    back = load_song(str(path))
    assert_true(len(_sample(back, fmt).waveform) == 0x100, "full length")
    assert_true(any("cut short" in w for w in back.load_warnings), f"reported: {back.load_warnings}")


@pytest.mark.parametrize('stereo', [False, True])
def test_compressed_it_length_is_limited(tmp_path: Path, stereo: bool) -> None:
    rng = random.Random(3)
    values = [rng.randint(-50, 50) for _ in range(5000)]
    body = _encode_channel(values, False, False, rng)
    if stereo:
        body += _encode_channel(values, False, False, rng)
    flags = 0x01 | 0x08 | (0x04 if stereo else 0)
    header = sample_header(flags=flags, cvt=0x01, length=0x7FFFFFF)
    path = tmp_path / "c.it"
    path.write_bytes(build_it(samples=[(header, body)]))
    back = _load_quickly(path)
    n = len(back.samples[0].waveform)
    limit = len(path.read_bytes()) * (4 if stereo else 8)
    assert_true(5000 <= n <= limit, f"at most 8 frames a byte per channel: {n}")
    assert_true(list(back.samples[0].waveform[:50]) == values[:50], "decoded")
    assert_true(any("claims" in w for w in back.load_warnings), back.load_warnings)
