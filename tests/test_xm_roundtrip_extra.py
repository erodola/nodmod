"""XM header text fields keep their padding (trackers are identified by them)."""
from __future__ import annotations

from nodmod import XMSong
from .test_helpers import assert_raises_msg, assert_true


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


def _xm_bytes(tmp_path) -> bytes:

    from nodmod.types import XMSample
    import array
    song = XMSong()
    song.set_n_channels(4)
    inst = song.new_instrument("lead")
    smp = XMSample()
    smp.waveform = array.array('b', [0, 20, 40, 20, 0, -20, -40, -20] * 100)
    song.add_sample(inst, smp)
    song.set_note(0, channel=0, row=0, instrument_idx=inst, period="C-4", effect="F03")
    path = tmp_path / "full.xm"
    song.save(str(path))
    return path.read_bytes()


def test_xm_cut_short_loads_what_is_there(tmp_path) -> None:

    data = _xm_bytes(tmp_path)
    for cut, expected in ((len(data) - 300, "is cut short"), (len(data) - 900, "ends inside instrument 1"),
                          (350, "inside pattern 0")):
        path = tmp_path / "cut.xm"
        path.write_bytes(data[:cut])
        song = XMSong()
        song.load(str(path))
        assert_true(any(expected in w for w in song.load_warnings), f"cut at {cut}: {song.load_warnings}")
        song.save(str(tmp_path / "resaved.xm"))  # what was read can be saved again
    song = XMSong()
    song.load(str(tmp_path / "full.xm"))
    assert_true(song.load_warnings == [], "a complete file has no warnings")
    smp = song.instruments[0].samples[0]
    path = tmp_path / "cut.xm"
    path.write_bytes(data[:len(data) - 300])
    cut_song = XMSong()
    cut_song.load(str(path))
    cut_smp = cut_song.instruments[0].samples[0]
    assert_true(len(cut_smp.waveform) == len(smp.waveform) and cut_smp.waveform[:500] == smp.waveform[:500]
                and set(cut_smp.waveform[500:]) == {0}, "the missing part of the sample is silent")


def test_xm_damaged_header_raises_clear_error(tmp_path) -> None:

    data = bytearray(_xm_bytes(tmp_path))
    for blob, message in ((bytes(data[:70]), "truncated header"), (b"not a module at all" * 10, "Not an XM module")):
        path = tmp_path / "bad.xm"
        path.write_bytes(blob)
        assert_raises_msg(NotImplementedError, message, lambda: XMSong().load(str(path)))
    data[68] = 0  # channel count
    path = tmp_path / "bad.xm"
    path.write_bytes(bytes(data))
    assert_raises_msg(NotImplementedError, "channel count 0", lambda: XMSong().load(str(path)))


def test_xm_more_than_32_channels(tmp_path) -> None:
    import pytest
    song = XMSong()
    song.set_n_channels(40)
    song.set_note(0, 39, 5, 0, 'C-5')
    with pytest.warns(UserWarning, match="FastTracker 2 plays only 32"):
        song.save(str(tmp_path / "wide.xm"))
    loaded = XMSong()
    loaded.load(str(tmp_path / "wide.xm"))
    assert_true(loaded.n_channels == 40 and loaded.get_note_raw(0, 5, 39).period == 'C-5', "40 channels load back")
    try:
        song.set_n_channels(128)
    except ValueError as exc:
        assert_true("1-127" in str(exc), str(exc))
    else:
        raise AssertionError("128 channels should be refused")
