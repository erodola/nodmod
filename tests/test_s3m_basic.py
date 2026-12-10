import os
import struct
import tempfile

from nodmod import S3MSong
from nodmod.types import S3MNote, S3MSample
from .test_helpers import assert_true, assert_raises_msg, pick_files


def test_s3m_basic_types() -> None:
    note = S3MNote(1, "off", "A06", 40)
    assert_true("===" in repr(note), "S3MNote repr should show note-off")
    assert_true(not note.is_empty(), "S3MNote should not be empty")

    sample = S3MSample()
    assert_true(sample.c2spd == 8363, "S3MSample default c2spd mismatch")
    assert_true(sample.length == 0, "S3MSample should start empty")


def test_s3m_song_defaults() -> None:
    song = S3MSong()
    assert_true(song.file_extension == "s3m", "S3MSong extension mismatch")
    assert_true(song.n_channels == 16, "S3MSong default channels mismatch")
    assert_true(len(song.patterns) == 1, "S3MSong should start with one pattern")
    assert_true(song.pattern_seq == [0], "S3MSong should start with one sequence entry")
    assert_true(song.patterns[0].n_rows == 64, "S3MSong pattern row count mismatch")
    assert_true(song.patterns[0].n_channels == 16, "S3MSong pattern channel count mismatch")
    assert_true(all(isinstance(song.patterns[0].data[c][0], S3MNote) for c in range(song.n_channels)), "Pattern cells should use S3MNote")
    assert_true(len(song.samples) == song.MAX_SAMPLES, "S3MSong sample bank size mismatch")
    assert_true(song.get_sample(1).c2spd == 8363, "S3MSong sample bank default mismatch")
    assert_true(song.raw_channel_slots == list(range(16)), "S3MSong raw channel slots mismatch")
    assert_true(song.compact_to_raw_channel == list(range(16)), "S3MSong compact channel map mismatch")


def test_s3m_basic_editing() -> None:
    song = S3MSong()
    song.set_note(0, 0, 0, 1, "C-4", volume=32)
    note = song.get_note(0, 0, 0)
    assert_true(note.instrument_idx == 1, "S3MSong note instrument mismatch")
    assert_true(note.period == "C-4", "S3MSong note period mismatch")
    assert_true(note.volume == 32, "S3MSong note volume mismatch")

    song.set_ticks_per_row(0, 0, 1, 3)
    song.set_bpm(0, 0, 2, 150)
    assert_true(song.get_note(0, 1, 0).effect == "A03", "S3MSong speed effect mismatch")
    assert_true(song.get_note(0, 2, 0).effect == "T96", "S3MSong tempo effect mismatch")

    song.clear_pattern(0)
    assert_true(song.get_note(0, 0, 0).is_empty(), "clear_pattern should empty notes")


def test_s3m_sequence_limits() -> None:
    song = S3MSong()
    song.patterns = []
    song.pattern_seq = []
    for _ in range(254):
        song.add_pattern()
    assert_raises_msg(ValueError, "at most 254 patterns", song.add_pattern)   # orders name 0-253 (#169)


def test_s3m_channel_ops() -> None:
    song = S3MSong()
    song.n_channels = 2
    song.add_channel(1)
    assert_true(song.n_channels == 3, "S3M add_channel should increase channel count")
    assert_true(song.patterns[0].n_channels == 3, "S3M pattern channel count should update")

    song.set_note(0, 1, 0, 1, "C-4", volume=20)
    song.clear_channel(1)
    assert_true(song.get_note(0, 0, 1).is_empty(), "S3M clear_channel should empty notes")

    song.remove_channel(1)
    assert_true(song.n_channels == 2, "S3M remove_channel should decrease channel count")

    assert_raises_msg(ValueError, "channel count", song.add_channel, 0)
    assert_raises_msg(IndexError, "Invalid channel index", song.clear_channel, 9)
    assert_raises_msg(IndexError, "Invalid channel index", song.remove_channel, 9)
    song.remove_channel(0)
    assert_raises_msg(ValueError, "last channel", song.remove_channel, 0)


def test_s3m_mute_channel_preserves_global_effects() -> None:
    song = S3MSong()
    song.n_channels = 1
    song.set_effect(0, 0, 0, "A03")
    song.set_effect(0, 0, 1, "B01")
    song.set_effect(0, 0, 2, "C12")
    song.set_effect(0, 0, 3, "T96")
    song.set_effect(0, 0, 4, "SB2")
    song.set_effect(0, 0, 5, "SE3")
    song.set_effect(0, 0, 6, "D0F")
    song.clear_channel_notes(0)
    assert_true(song.get_note(0, 0, 0).effect == "A03", "S3M clear_channel_notes should preserve Axx")
    assert_true(song.get_note(0, 1, 0).effect == "B01", "S3M clear_channel_notes should preserve Bxx")
    assert_true(song.get_note(0, 2, 0).effect == "C12", "S3M clear_channel_notes should preserve Cxx")
    assert_true(song.get_note(0, 3, 0).effect == "T96", "S3M clear_channel_notes should preserve Txx")
    assert_true(song.get_note(0, 4, 0).effect == "SB2", "S3M clear_channel_notes should preserve SBx")
    assert_true(song.get_note(0, 5, 0).effect == "SE3", "S3M clear_channel_notes should preserve SEx")
    assert_true(song.get_note(0, 6, 0).effect == "", "S3M clear_channel_notes should clear channel-local effects")


def _build_s3m_header_bytes() -> bytes:
    title = b"Header Test\x00" + b"\x00" * (28 - len("Header Test") - 1)
    header = bytearray()
    header += title
    header += bytes([0x1A, 0x10])
    header += struct.pack("<H", 0)
    header += struct.pack("<6H", 5, 0, 3, 0x0080, 0x1320, 2)
    header += b"SCRM"
    header += bytes([64, 6, 125, 0xB0, 0, 252])
    header += b"ABCDEFGH"
    header += struct.pack("<H", 0)
    header += bytes([0, 8, 1, 9, 255, 255, 255, 255] + [255] * 24)
    header += bytes([0, 0xFE, 2, 0xFF, 1])
    header += struct.pack("<3H", 0x0030, 0x0040, 0x0050)
    header += bytes(range(32))
    data = bytearray(header)
    for offset in (0x300, 0x400, 0x500):
        if len(data) > offset:
            raise AssertionError("Synthetic S3M header fixture exceeded a declared pattern offset")
        data += b"\x00" * (offset - len(data))
        data += struct.pack("<H", 2)
    return bytes(data)


def test_s3m_header_load_synthetic() -> None:
    payload = _build_s3m_header_bytes()
    with tempfile.NamedTemporaryFile(suffix=".s3m", delete=False) as tmp:
        tmp.write(payload)
        path = tmp.name
    try:
        song = S3MSong()
        song.load(path, verbose=False)
        assert_true(song.songname == "Header Test", "S3M synthetic title mismatch")
        assert_true(song.order_count == 5, "S3M synthetic order_count mismatch")
        assert_true(song.instrument_count == 0, "S3M synthetic instrument_count mismatch")
        assert_true(song.pattern_count == 3, "S3M synthetic pattern_count mismatch")
        assert_true(song.order_list_raw == [0, 0xFE, 2, 0xFF, 1], "S3M raw order list mismatch")
        assert_true(song.pattern_seq == [0, 2], "S3M pattern sequence should skip marker/end orders")
        assert_true(song.instrument_offsets == [], "S3M instrument offsets mismatch")
        assert_true(song.pattern_offsets == [0x300, 0x400, 0x500], "S3M pattern offsets mismatch")
        assert_true(song.default_panning == list(range(32)), "S3M default panning mismatch")
        assert_true(song.n_channels == 4, "S3M compact channel count mismatch")
        assert_true(song.raw_channel_slots == [0, 1, 2, 3], "S3M raw channel slot mapping mismatch")
        assert_true(song.reserved2 == b"ABCDEFGH", "S3M reserved header bytes mismatch")
    finally:
        os.remove(path)


def test_s3m_header_load_real_files() -> None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "music"))
    assert_true(os.path.isdir(root), "Repo music/ directory not found for S3M header tests")
    files = sorted(pick_files(root, ".s3m", 3))
    assert_true(len(files) > 0, "No S3M files found in repo music/ for header tests")
    for path in files:
        song = S3MSong()
        song.load(path, verbose=False)
        assert_true(song.song_type == 0x10, "Real S3M song type mismatch")
        assert_true(song.sample_type in (1, 2), "Real S3M sample type mismatch")
        assert_true(song.order_count >= len(song.pattern_seq), "Real S3M order count mismatch")
        assert_true(song.pattern_count == len(song.patterns), "Real S3M pattern placeholder mismatch")
        assert_true(song.n_channels >= 1, "Real S3M channel count mismatch")
        assert_true(len(song.channel_settings) == 32, "Real S3M channel settings length mismatch")
        if song.default_pan_flag == 252:
            assert_true(len(song.default_panning) == 32, "Real S3M panning table mismatch")
        else:
            assert_true(song.default_panning == [], "Real S3M panning table should be absent")


if __name__ == '__main__':
    test_s3m_basic_types()
    test_s3m_song_defaults()
    test_s3m_basic_editing()
    test_s3m_sequence_limits()
    test_s3m_channel_ops()
    test_s3m_mute_channel_preserves_global_effects()
    test_s3m_header_load_synthetic()
    test_s3m_header_load_real_files()
    print("OK: test_s3m_basic.py")

def test_s3m_set_channel_enabled_round_trips(tmp_path) -> None:
    song = S3MSong()
    song.set_n_channels(4)
    song.set_note(0, 2, 0, 1, "C-5")
    song.set_channel_enabled(2, False)
    assert_true(not song.is_channel_enabled(2) and song.is_channel_enabled(1), "flag set")
    path = tmp_path / "muted.s3m"
    song.save(str(path), verbose=False)
    loaded = S3MSong()
    loaded.load(str(path), verbose=False)
    assert_true(loaded.n_channels == 4 and not loaded.is_channel_enabled(2), "disabled channel kept")
    assert_true(loaded.get_note_raw(0, 0, 2).period == "C-5", "notes kept")
    loaded.set_channel_enabled(2, True)
    assert_true(loaded.is_channel_enabled(2), "enabled again")


def _two_pattern_file(tmp_path) -> bytes:
    song = S3MSong()
    song.set_n_channels(4)
    song.add_pattern()
    song.patterns[1].data[0][63] = S3MNote(1, 'C-5', 'A03')  # last cell of the last row
    path = tmp_path / "two.s3m"
    song.save(str(path))
    return path.read_bytes()


def test_s3m_orders_to_unstored_patterns_are_skipped_and_not_saved(tmp_path) -> None:
    data = bytearray(_two_pattern_file(tmp_path))
    order_count = struct.unpack_from('<H', data, 32)[0]
    assert_true(list(data[96:96 + 3]) == [0, 1, 0xFF], "fixture order list")
    data[97] = 5  # order 1 now names pattern 5; the file stores patterns 0-1
    path = tmp_path / "unstored.s3m"
    path.write_bytes(bytes(data))

    song = S3MSong()
    song.load(str(path))
    assert_true(song.pattern_seq == [0, 5] and len(song.patterns) == 6, "placeholders keep pattern 5 editable")
    assert_true(abs(song.get_song_duration() - 64 * 6 * 0.02) < 1e-9, "order 1 is skipped, as in OpenMPT")
    song.save(str(path))
    assert_true(struct.unpack_from('<H', path.read_bytes(), 36)[0] == 2, "placeholders are not saved")
    assert_true(order_count == 3, "fixture order count")

    song.set_note(1, channel=0, row=0, instrument_idx=1, period='C-5')  # write into pattern 5
    assert_true(abs(song.get_song_duration() - 2 * 64 * 6 * 0.02) < 1e-9, "an edited placeholder plays")
    song.save(str(path))
    assert_true(struct.unpack_from('<H', path.read_bytes(), 36)[0] == 6, "and is saved")


def test_s3m_pattern_length_field_is_ignored(tmp_path) -> None:
    data = bytearray(_two_pattern_file(tmp_path))
    pattern_ptr_offset = 96 + 3 + 2 * struct.unpack_from('<H', data, 34)[0]
    offset = struct.unpack_from('<H', data, pattern_ptr_offset + 2)[0] * 16
    length = struct.unpack_from('<H', data, offset)[0]
    struct.pack_into('<H', data, offset, length - 5)  # ModPlug wrote lengths that cut the last cell
    path = tmp_path / "short_length.s3m"
    path.write_bytes(bytes(data))
    song = S3MSong()
    song.load(str(path))
    cell = song.patterns[1].data[0][63]
    assert_true((cell.period, cell.effect) == ('C-5', 'A03'), "the whole pattern is read, as in ST3 and OpenMPT")


def test_s3m_note_bytes_past_b_carry_into_the_next_octave() -> None:
    decode = S3MSong._decode_note_value
    assert_true(decode(0x0F) == 'D#1', "octave 0, semitone 15 is D#1, as OpenMPT reads it")
    assert_true(decode(0x4B) == 'B-4' and decode(0x9F) == 'B-9', "B-4 as is; the top is B-9")
    assert_true(decode(0xFE) == 'off' and decode(0xFF) == '' and decode(0xF3) == '', "off, none")


def test_s3m_sequence_edits_keep_skip_markers(tmp_path) -> None:
    song = S3MSong()
    song.set_n_channels(4)
    song.add_pattern()
    song.order_list_raw = [0, 0xFE, 1, 0xFF]
    song.pattern_seq = [0, 1]
    song.patterns[0].data[0][0].effect = 'B02'  # jumps to order 2 (pattern 1): Bxx counts +++
    song.add_to_sequence(0)
    path = tmp_path / "markers.s3m"
    song.save(str(path))
    loaded = S3MSong()
    loaded.load(str(path))
    assert_true(loaded.order_list_raw[:4] == [0, 0xFE, 1, 0], "the +++ stays in place")
    rows = list(loaded.iter_playback_rows())
    assert_true(rows[1].pattern_idx == 1 and rows[1].row == 0, "B02 still reaches pattern 1")
