"""S3M header byte 28 (DOS EOF marker) leniency.

Some real-world modules (e.g. "Starshine" by Purple Motion, ModArchive #60693)
store 0x00 instead of 0x1A at byte 28. 'SCRM' at byte 44 identifies the format,
so these files must load; a wrong type byte (29) must still be rejected.
"""
from __future__ import annotations

import os

from nodmod import S3MSong, load_song, probe_file
from .test_helpers import assert_raises_msg, assert_true


def _write_patched_s3m(path: str, offset: int, value: int) -> None:
    song = S3MSong()
    song.n_channels = 1
    song.set_effect(0, 0, 0, "A03")
    song.save(path, verbose=False)
    with open(path, "r+b") as f:
        f.seek(offset)
        f.write(bytes([value]))


def test_s3m_loads_with_nonstandard_eof_marker(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "eof00.s3m")
    _write_patched_s3m(path, 28, 0x00)

    song = load_song(path)
    assert_true(isinstance(song, S3MSong), "S3M with 0x00 at byte 28 should load as S3MSong")
    assert_true(song.sig1 == 0x00, "S3M loader should keep the original byte 28 value")
    assert_true(song.timestamp()[0][1][1] == 3, "S3M pattern data should load normally")

    out_path = os.path.join(tmp_dir, "eof00_resaved.s3m")
    song.save(out_path, verbose=False)
    with open(out_path, "rb") as f:
        assert_true(f.read()[28] == 0x00, "S3M save should round-trip the original byte 28 value")


def test_s3m_probe_warns_on_nonstandard_eof_marker(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "eof00_probe.s3m")
    _write_patched_s3m(path, 28, 0x00)

    result = probe_file(path)
    assert_true(result.supported and not result.errors, "S3M probe should accept 0x00 at byte 28")
    assert_true(any("byte 28" in w for w in result.warnings), "S3M probe should warn about byte 28")


def test_s3m_still_rejects_wrong_type_byte(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "badtype.s3m")
    _write_patched_s3m(path, 29, 0x11)

    assert_raises_msg(NotImplementedError, "type=0x11", S3MSong().load, path)
    result = probe_file(path)
    assert_true(not result.supported and any("type=0x11" in e for e in result.errors), "S3M probe should reject wrong type")
