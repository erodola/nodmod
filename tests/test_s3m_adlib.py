"""S3M Adlib (OPL2 FM) instruments (#78)."""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from nodmod import S3MSong, load_song, probe_file
from .test_helpers import assert_true

_PATCH = bytes([0x01, 0x11, 0x4F, 0x00, 0xF1, 0xD2, 0x53, 0x74, 0x00, 0x00, 0x06, 0x00])


def _adlib_song() -> S3MSong:
    song = S3MSong()
    smp = song.get_sample(1)
    smp.instrument_type = 2               # Adlib melody instrument
    smp.opl_registers = _PATCH
    smp.volume = 48
    smp.c2spd = 8363
    smp.name = "fm bass"
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_effect(0, 0, 0, 'A04')
    return song


def test_adlib_instrument_round_trip(tmp_dir: str) -> None:
    song = _adlib_song()
    out = os.path.join(tmp_dir, "fm.s3m")
    song.save(out)
    assert_true(probe_file(out).supported, "probed as supported")
    data = Path(out).read_bytes()
    order_count, instrument_count = struct.unpack_from('<HH', data, 0x20)
    header_at = struct.unpack_from('<H', data, 0x60 + order_count)[0] << 4
    header = data[header_at:header_at + 80]
    assert_true(header[0] == 2 and header[16:28] == _PATCH and header[28] == 48 and header[76:80] == b'SCRI',
                f"Adlib header written: {header.hex()}")
    back = load_song(out)
    smp = back.get_sample(1)
    assert_true(smp.is_adlib and smp.opl_registers == _PATCH and len(smp.waveform) == 0, "loaded back")
    assert_true(song.diff(back) == [], f"same song: {song.diff(back)}")
    again = os.path.join(tmp_dir, "fm2.s3m")
    back.save(again)
    assert_true(Path(again).read_bytes() == data, "saving again gives the same bytes")
    assert_true(list(back.get_used_samples()) == [1], "an Adlib instrument counts as used")


def test_adlib_instruments_refuse_pcm_and_bad_registers(tmp_dir: str) -> None:
    song = _adlib_song()
    with pytest.raises(ValueError, match="Adlib"):
        song.set_sample_pcm(1, [0.0, 0.5])
    song.get_sample(1).opl_registers = b'\x00' * 5
    with pytest.raises(ValueError, match="12 bytes"):
        song.save(os.path.join(tmp_dir, "bad.s3m"))
