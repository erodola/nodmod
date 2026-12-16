"""IT (Impulse Tracker) saving tests."""
from __future__ import annotations

import array
import random
import struct

import pytest

from nodmod import ITEnvelope, ITInstrument, ITSample, ITSong, Sample, load_song
from .test_helpers import assert_true, compare_it_songs
from .test_it_load import (
    _encode_channel,
    _envelope,
    build_it,
    cell,
    instrument_block,
    sample_header,
    write,
)


def _roundtrip(song: ITSong, tmp_path, name: str = "out.it") -> ITSong:
    path = tmp_path / name
    song.save(str(path), verbose=False)
    return load_song(str(path), verbose=False)


def _rich_file() -> bytes:
    rng = random.Random(11)
    left = [rng.randint(-3000, 3000) for _ in range(400)]
    right = [rng.randint(-3000, 3000) for _ in range(400)]
    mono = [rng.randint(-120, 120) for _ in range(250)]
    samples = [
        (sample_header(flags=0x0F, cvt=0x05, length=400, loop=(10, 300), sus=(5, 50)),
         _encode_channel(left, True, True, rng) + _encode_channel(right, True, True, rng)),
        (sample_header(flags=0x01 | 0x08 | 0x10 | 0x40, cvt=0x01, length=250, loop=(0, 250), dfp=0x80 | 12, vib=(3, 4, 5, 1)),
         _encode_channel(mono, False, False, rng)),
        (sample_header(flags=0x00), b""),
    ]
    inst = instrument_block(
        keyboard=[(n, 1 if n % 2 else 2) for n in range(120)],
        volenv=_envelope(0x07, [(0, 64), (3, 40), (9, 0)], lpb=0, lpe=2, slb=1, sle=1),
        panenv=_envelope(0x09, [(0, -20), (8, 20)]),
        pitchenv=_envelope(0x81, [(0, 0), (4, -32)]),
    )
    packed = (
        cell(0, 0x0F, 60, 1, 32, 1, 0x05)
        + cell(3, 0x0F, 255, 2, 150, 20, 0x80)
        + b"\x00"
        + cell(0, 0x0F, 254, 1, 70, 19, 0xB2)
        + cell(9, 0x07, 200, 1, 205)
        + b"\x00" * 31
    )
    history = struct.pack("<H", 1) + bytes(range(8))
    midi = bytes(i % 251 for i in range(4896))
    return build_it(
        patterns=[(32, packed), None, (128, b"\x00" * 128)],
        orders=(0, 0xFE, 2, 1, 0xFF, 0),
        samples=samples,
        instruments=[inst, instrument_block(name=b"second")],
        flags=0x0D | 0x20,
        special=0x02 | 0x04 | 0x08,
        extra_after_tables=history + midi,
        message=b"Greetings\rto everyone",
    )


def test_rich_file_roundtrip(tmp_path) -> None:
    original = load_song(write(tmp_path, _rich_file()), verbose=False)
    reloaded = _roundtrip(original, tmp_path)
    compare_it_songs(original, reloaded)
    assert_true(reloaded.order_list_raw == [0, 0xFE, 2, 1, 0xFF, 0], "unchanged order list is kept as loaded")
    assert_true(not reloaded.samples[0].was_compressed, "samples are saved uncompressed")
    assert_true(reloaded.get_sample(1).is_stereo, "stereo survives")


def test_saving_nodmod_output_again_is_byte_identical(tmp_path) -> None:
    original = load_song(write(tmp_path, _rich_file()), verbose=False)
    first = tmp_path / "first.it"
    second = tmp_path / "second.it"
    original.save(str(first), verbose=False)
    load_song(str(first), verbose=False).save(str(second), verbose=False)
    assert_true(first.read_bytes() == second.read_bytes(), "save -> load -> save must reproduce the same bytes")


def test_song_built_through_api_roundtrip(tmp_path) -> None:
    song = ITSong()
    song.n_channels = 4
    song.songname = "API song"
    song.message = "multi\nline"
    song.flags |= 0x04  # instrument mode
    smp = ITSample()
    smp.name = "saw"
    smp.is_16bit = True
    smp.is_stereo = True
    smp.waveform = array.array("h", range(-500, 500, 10))
    smp.waveform_right = array.array("h", range(500, -500, -10))
    smp.loop_type = Sample.LOOP_PINGPONG
    smp.repeat_point, smp.repeat_len = 10, 50
    song.samples.append(smp)
    inst = ITInstrument()
    inst.name = "saw lead"
    inst.keyboard = [(n, 1) for n in range(120)]
    inst.volume_envelope.enabled = True
    inst.volume_envelope.nodes = [(0, 64), (20, 0)]
    song.instruments.append(inst)
    song.set_note(0, 0, 0, 1, "C-5", "A04", vol_cmd="v", vol_val=48)
    song.set_note(0, 1, 2, 1, "B-9", "T80", vol_cmd="p", vol_val=64)
    song.set_note(0, 2, 4, 0, "fade", "", vol_cmd="h", vol_val=9)
    song.set_note(0, 3, 6, 0, "cut")
    song.set_note(0, 3, 7, 0, "off", "SB1")
    song.add_pattern(100)
    song.set_note(1, 0, 99, 1, "C-0", "C00")
    reloaded = _roundtrip(song, tmp_path)
    compare_it_songs(song, reloaded)
    assert_true(reloaded.uses_instruments and reloaded.message == "multi\nline", "header survives")


def test_changed_sequence_rebuilds_order_list(tmp_path) -> None:
    song = load_song(write(tmp_path, _rich_file()), verbose=False)  # orders 0 +++ 2 1 --- 0
    song.pattern_seq = [2, 0]
    reloaded = _roundtrip(song, tmp_path)
    assert_true(reloaded.order_list_raw == [2, 0, 0xFE, 0xFF, 0], "+++ and the orders after --- are kept")
    assert_true(reloaded.pattern_seq == [2, 0], "pattern_seq preserved")


def test_sequence_edits_keep_skip_markers_and_subsongs(tmp_path) -> None:
    song = load_song(write(tmp_path, _rich_file()), verbose=False)  # orders 0 +++ 2 1 --- 0
    song.add_to_sequence(1, 1)
    assert_true(_roundtrip(song, tmp_path).order_list_raw == [0, 1, 0xFE, 2, 1, 0xFF, 0], "inserted order")
    song.remove_pattern(0)
    assert_true(_roundtrip(song, tmp_path).order_list_raw == [1, 0xFE, 2, 1, 0xFF, 0], "removed order")
    song.remove_pattern(1)
    assert_true(_roundtrip(song, tmp_path).order_list_raw == [1, 0xFE, 1, 0xFF, 0], "+++ moves to the next order")


def test_empty_patterns_and_offsets(tmp_path) -> None:
    song = ITSong()
    song.add_pattern(32)
    path = tmp_path / "empty.it"
    song.save(str(path), verbose=False)
    data = path.read_bytes()
    n_orders, n_ins, n_smp, n_pat = struct.unpack_from("<4H", data, 0x20)
    ptrs = struct.unpack_from(f"<{n_pat}I", data, 0xC0 + n_orders + 4 * (n_ins + n_smp))
    assert_true(ptrs[0] == 0 and ptrs[1] != 0, "an empty 64-row pattern is stored as offset 0; other sizes are kept")
    reloaded = load_song(str(path), verbose=False)
    assert_true([p.n_rows for p in reloaded.patterns] == [64, 32], "row counts survive")


def test_old_format_instruments_are_written_in_new_layout(tmp_path) -> None:
    b = bytearray(554)
    b[0:4] = b"IMPI"
    b[0x11] = 0x01
    struct.pack_into("<HBBHB", b, 0x18, 30, 1, 0, 0, 0)
    b[0x20:0x23] = b"Old"
    for i in range(120):
        b[0x40 + 2 * i] = i
    b[0x1F8], b[0x1F9], b[0x1FA], b[0x1FB], b[0x1FC] = 0, 64, 10, 0, 0xFF
    song = load_song(write(tmp_path, build_it(instruments=[bytes(b)], flags=0x0D, cmwt=0x0100)), verbose=False)
    reloaded = _roundtrip(song, tmp_path)
    assert_true(reloaded.compatible_with >= 0x200, "compatible-with version raised for the IT 2.x layout")
    compare_it_songs(song, reloaded)


def test_pattern_and_channel_names(tmp_path) -> None:
    names = b"PNAM" + struct.pack("<I", 64) + b"Intro".ljust(32, b"\x00") + b"Verse".ljust(32, b"\x00")
    names += b"CNAM" + struct.pack("<I", 40) + b"Drums".ljust(20, b"\x00") + b"Bass".ljust(20, b"\x00")
    song = load_song(write(tmp_path, build_it(patterns=[(64, b"\x00" * 64)] * 2, extra_after_tables=names)), verbose=False)
    assert_true(song.pattern_names == ["Intro", "Verse"] and song.channel_names == ["Drums", "Bass"], "names load")
    assert_true(song.load_warnings == [], "known chunks do not warn")
    compare_it_songs(song, _roundtrip(song, tmp_path))


def test_unknown_header_data_is_kept(tmp_path) -> None:
    """The header data after the tables (plugin settings) is kept and saved back, without a warning (#340)."""
    extra = b"FX00" + bytes(range(1, 40))
    song = load_song(write(tmp_path, build_it(extra_after_tables=extra)), verbose=False)
    assert_true(song.load_warnings == [], f"nothing reported: {song.load_warnings}")
    assert_true(extra in song.to_bytes(), "plugin data is saved back")


def _song_with_note(**kw) -> ITSong:
    song = ITSong()
    note = song.patterns[0].data[0][0]
    for name, value in kw.items():
        setattr(note, name, value)
    return song


@pytest.mark.parametrize("song,message", [
    (_song_with_note(effect="A1"), "Invalid effect"),
    (_song_with_note(effect="AXY"), "Invalid effect parameter"),
    (_song_with_note(vol_cmd="v", vol_val=65), "Invalid volume-column value"),
    (_song_with_note(vol_cmd="z", vol_val=1), "Invalid volume-column command"),
    (_song_with_note(period="H-5"), "Invalid IT note"),
    (_song_with_note(instrument_idx=300), "Invalid IT instrument index"),
])
def test_invalid_cells_are_rejected(tmp_path, song, message) -> None:
    with pytest.raises(ValueError, match=message):
        song.save(str(tmp_path / "bad.it"), verbose=False)


def test_invalid_samples_are_rejected(tmp_path) -> None:
    song = ITSong()
    smp = ITSample()
    smp.is_stereo = True
    smp.waveform = array.array("b", [1, 2, 3])
    song.samples.append(smp)
    with pytest.raises(ValueError, match="waveform_right"):
        song.save(str(tmp_path / "bad.it"), verbose=False)
    smp.is_stereo = False
    smp.is_16bit = True
    with pytest.raises(ValueError, match="array\\('h'\\)"):
        song.save(str(tmp_path / "bad.it"), verbose=False)


def test_envelope_node_limit(tmp_path) -> None:
    song = ITSong()
    inst = ITInstrument()
    inst.volume_envelope.nodes = [(i, 0) for i in range(ITEnvelope.MAX_NODES + 1)]
    song.instruments.append(inst)
    with pytest.raises(ValueError, match="at most 25 nodes"):
        song.save(str(tmp_path / "bad.it"), verbose=False)


def test_instrument_padding_reserved_bytes_and_dormant_bidi_bits_survive(tmp_path) -> None:
    inst = bytearray(instrument_block(volenv=_envelope(0x01, [(0, 64), (4, 0)])))
    inst[0x130 + 81] = 0x5A            # volume envelope reserved byte
    inst[550:554] = b"\x80\x80\x80\x81"  # trailing padding (OpenMPT extension data)
    hdr = sample_header(flags=0x01 | 0x40 | 0x80, length=8, loop=(1, 6))  # bidi bits without loops
    song = load_song(write(tmp_path, build_it(instruments=[bytes(inst)], samples=[(hdr, bytes(8))], flags=0x0D)), verbose=False)
    out = tmp_path / "out.it"
    song.save(str(out), verbose=False)
    data = out.read_bytes()
    n_orders, n_ins, n_smp = struct.unpack_from("<3H", data, 0x20)
    ins_ptr = struct.unpack_from("<I", data, 0xC0 + n_orders)[0]
    smp_ptr = struct.unpack_from("<I", data, 0xC0 + n_orders + 4 * n_ins)[0]
    assert_true(data[ins_ptr + 0x130 + 81] == 0x5A, "envelope reserved byte kept")
    assert_true(data[ins_ptr + 550:ins_ptr + 554] == b"\x80\x80\x80\x81", "instrument padding kept")
    assert_true(data[smp_ptr + 0x12] & 0xC0 == 0xC0, "dormant ping-pong bits kept")
    compare_it_songs(song, load_song(str(out), verbose=False))


def test_dangling_order_entries_are_saved_unchanged(tmp_path) -> None:
    song = load_song(write(tmp_path, build_it(orders=(0, 5, 0xFF))), verbose=False)
    reloaded = _roundtrip(song, tmp_path)
    assert_true(len(reloaded.patterns) == 1 and reloaded.order_list_raw == [0, 5, 0xFF], "no placeholder pattern is written")


def test_sequence_edits_keep_subsongs_naming_missing_patterns() -> None:
    from nodmod.song import _rebuild_order_list
    raw = [0, 1, 0xFF, 2, 5, 0xFF]  # the subsong after --- names pattern 5, which may not exist
    assert_true(_rebuild_order_list(raw, [0, 1, 2]) == [0, 1, 2, 0xFF, 2, 5, 0xFF], "the subsong is kept")


def test_compatible_with_kept_without_instruments(tmp_path) -> None:
    """Only instruments need the IT 2.x value: a song without them keeps its own (#119)."""
    song = load_song(write(tmp_path, build_it(cmwt=0x0100)), verbose=False)
    assert_true(song.compatible_with == 0x100 and not song.instruments, "an IT 1.x song without instruments")
    back = _roundtrip(song, tmp_path)
    assert_true(back.compatible_with == 0x100 and back.diff(song) == [], "kept")
    song.load_sample_from_raw([0.5, -0.5] * 10, 1)
    song.new_instrument("lead", sample_idx=1)
    assert_true(_roundtrip(song, tmp_path, "b.it").compatible_with == 0x200, "instruments are written in the 2.x layout")
