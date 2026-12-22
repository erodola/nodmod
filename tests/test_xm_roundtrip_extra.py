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


# Untouched saves keep what players read (#218 follow-up) ------------------------------------

def _xm_with_one_sample() -> tuple[bytes, int, int]:
    """A small XM, the offset of its sample's type byte and of its instrument header."""
    from nodmod import XMSong
    from nodmod.types import EnvelopePoint
    song = XMSong()
    song.load_sample_from_raw(song.new_instrument('inst-x'), bytes(range(64)) * 2, sample_width=1)
    song.instruments[0].samples[0].name = 'smp-x'
    song.instruments[0].volume_envelope = [EnvelopePoint(0, 64), EnvelopePoint(10, 0)]
    song.set_note(0, 0, 0, 1, 'C-5')
    data = song.to_bytes()
    return data, data.index(b'smp-x') - 18 + 14, data.index(b'inst-x') - 4


def test_a_stereo_flag_in_the_sample_type_is_saved_back() -> None:
    """ModPlug's stereo flag (0x20): players read the data as the left channel, then the right one."""
    from nodmod import load_song_from_bytes
    data, type_at, _ = _xm_with_one_sample()
    stereo = bytearray(data)
    stereo[type_at] |= 0x20
    song = load_song_from_bytes(bytes(stereo))
    assert song.to_bytes() == stereo
    assert song.copy().to_bytes() == stereo


def test_a_short_header_and_unused_envelope_points_are_saved_as_loaded() -> None:
    from nodmod import load_song_from_bytes
    data, _, inst_at = _xm_with_one_sample()
    unused = bytearray(data)
    unused[inst_at + 129 + 8:inst_at + 129 + 16] = bytes([1, 2, 3, 4, 5, 6, 7, 8])   # (past the 2 points counted)
    n_orders = int.from_bytes(data[64:66], 'little')
    short = bytes(unused[:60]) + (20 + n_orders).to_bytes(4, 'little') + bytes(unused[64:80 + n_orders]) + bytes(unused[336:])
    song = load_song_from_bytes(short)
    assert song.to_bytes() == short
    song.add_to_sequence(0)                         # (no room left in the short order table: a full one)
    saved = song.to_bytes()
    assert int.from_bytes(saved[60:64], 'little') == 276
    assert load_song_from_bytes(saved).pattern_seq == [0, 0]


def test_midi_settings_and_empty_instrument_headers_are_saved_as_loaded() -> None:
    """ModPlug's MIDI settings (the instrument header's reserved bytes) and an empty instrument's header bytes,
    whose sample header size players read to tell the tracker."""
    from nodmod import XMSong, load_song_from_bytes
    data, _, inst_at = _xm_with_one_sample()
    midi = bytearray(data)
    midi[inst_at + 241] = 128                       # (MIDI on)
    song = load_song_from_bytes(bytes(midi))
    assert song.to_bytes() == midi
    copy = XMSong()
    copy.copy_instrument_from(song, 1)
    assert copy.to_bytes().count(bytes(midi[inst_at + 241:inst_at + 263])) == 1
    empty = XMSong()
    empty.new_instrument('empty-x')
    stored = bytearray(empty.to_bytes())
    at = stored.index(b'empty-x') - 4
    stored[at:at + 4] = (263).to_bytes(4, 'little')
    stored[at + 29:at + 29] = bytes(234)            # (a full header, sample header size 0)
    assert load_song_from_bytes(bytes(stored)).to_bytes() == stored
