"""XM header text fields keep their padding (trackers are identified by them)."""
from __future__ import annotations

from nodmod import XMSong
from .test_helpers import assert_true


def test_tracker_name_padding_is_kept(tmp_path) -> None:
    song = XMSong()
    song.tracker_name = "Sk@le Tracker"
    path = tmp_path / "a.xm"
    song.save(str(path), verbose=False)
    data = bytearray(path.read_bytes())
    assert_true(data[38:58] == b"Sk@le Tracker".ljust(20, b" "), "new songs pad with spaces, like FT2")
    data[38:58] = b"Sk@le Tracker".ljust(20, b"\x00")
    path.write_bytes(bytes(data))
    loaded = XMSong()
    loaded.load(str(path), verbose=False)
    out = tmp_path / "b.xm"
    loaded.save(str(out), verbose=False)
    assert_true(out.read_bytes()[38:58] == b"Sk@le Tracker".ljust(20, b"\x00"), "zero padding kept")
