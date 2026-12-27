"""Independent byte layouts and public editing regressions for PSM."""
from __future__ import annotations

import array
import struct
from io import BytesIO

import pytest

from nodmod import PSMSong, load_song_from_bytes, probe_bytes


@pytest.mark.parametrize('source', ['old', 'file', 'sinaria'])
@pytest.mark.parametrize('dest', ['old', 'file', 'sinaria'])
def test_sample_copy_uses_destination_layout(source, dest):
    song = PSMSong(dialect=source)
    song.set_sample_pcm(1, bytes([50, 206]) * 200)
    song.set_sample_loop(1, 10, 9)
    song.set_sample_rate(1, 400)
    loaded = load_song_from_bytes(song.to_bytes())
    target = PSMSong(dialect=dest)
    target.copy_sample_from(loaded, 1, 1)
    saved = target.to_bytes()
    restored = load_song_from_bytes(saved)
    sample = restored.get_sample(1)
    assert (sample.repeat_point, sample.repeat_len) == (10, 9)
    assert sample.waveform == loaded.get_sample(1).waveform
    assert restored.to_bytes() == saved
    assert restored.get_sample_duration(1) == pytest.approx(1.0)


def test_incompatible_pattern_and_sample_copies_are_atomic():
    source = PSMSong()
    source.set_note(0, 0, 0, 1, 'C-0')
    source.set_sample_name(1, 'x' * 31)
    dest = PSMSong(dialect='old')
    before = dest.to_bytes()
    with pytest.raises(TypeError, match='dialect'):
        dest.copy_pattern_from(source, 0)
    with pytest.raises(ValueError, match='name'):
        dest.copy_sample_from(source, 1)
    assert dest.to_bytes() == before


def test_save_enforces_the_reader_grid_limit():
    song = PSMSong()
    song.set_n_channels(32)
    for _ in range(128):
        song.add_pattern(1024)
    with pytest.raises(ValueError, match='grid'):
        song.to_bytes()


def test_shortened_sequence_resets_a_removed_restart():
    song = PSMSong()
    song.add_pattern()
    song.set_restart_position(1)
    song.set_sequence([0])
    assert load_song_from_bytes(song.to_bytes()).get_restart_position() == 0


@pytest.mark.parametrize('dialect', ['old', 'file', 'sinaria'])
def test_title_with_a_leading_null(dialect):
    song = PSMSong(dialect=dialect)
    song.set_songname('Small')
    raw = song.to_bytes().replace(b'Small', b'\0mall', 1)
    restored = load_song_from_bytes(raw)
    assert restored.songname.endswith('mall')
    assert restored.to_bytes() == raw


def test_removed_legacy_sample_has_stable_empty_pointer():
    song = PSMSong(dialect='old')
    song.set_sample_pcm(1, array.array('b', [10, 0, -4] * 40))
    song.set_sample_pcm(2, array.array('b', [90, 0, -3] * 60))
    song.set_note(0, 0, 0, 2, 'C-4')
    loaded = load_song_from_bytes(song.to_bytes())
    loaded.compact()
    saved = loaded.to_bytes()
    restored = load_song_from_bytes(saved)
    assert restored.get_sample(1).length == 0
    assert restored.to_bytes() == saved


def _chunk(tag, body):
    return tag + struct.pack('<I', len(body)) + body


def test_native_channel_count_survives_mixed_width_song_edits():
    raw = PSMSong().to_bytes()
    narrow = PSMSong()
    narrow.set_n_channels(2)
    data = narrow.to_bytes()
    offset = data.index(b'SONG', 28)
    size = struct.unpack_from('<I', data, offset + 4)[0]
    native_song = data[offset:offset + 8 + size]
    offset = len(raw)
    raw = b'PSM ' + struct.pack('<I', len(raw) + len(native_song) - 12) + raw[8:] + native_song
    song = load_song_from_bytes(raw)
    assert len(song.sequences) == 2
    assert song.to_bytes() == raw
    song.select_sequence(1)
    song.set_default_tempo(100)
    changed = song.to_bytes()
    assert changed[offset + 18] == 2
    assert len(changed) == len(raw)
    assert load_song_from_bytes(changed).to_bytes() == changed
    song.add_channel()
    assert load_song_from_bytes(song.to_bytes()).n_channels == 5


def _row(*packet):
    return struct.pack('<H', len(packet) + 2) + bytes(packet)


def _container(wide=False):
    """Two orders sharing a nonzero pattern ID, plus independent opaque data."""
    ident = b'PATT37  ' if wide else b'P37 '
    pitch = 25 if wide else 0x40
    rows = (_row(0xe0, 0, pitch, 0, 99, 0x10, 0, 61, 3)  # Note, then speed on the same channel.
            + _row(0x10, 1, 41, 0, 3, 0, 0x10, 2, 0x90, 0xab)
            + _row(0x10, 1, 41, 0, 0, 0))
    pat = ident + struct.pack('<H', 3) + rows
    program = (struct.pack('<H', 7) + bytes([7, 5, 8, 150, 13, 1, 0x7f, 0])
               + (b'\x01' + ident) * 2 + bytes([4, 4, 0, 0]))
    song = b'START    \x01\x04' + _chunk(b'OPLH', program) + _chunk(b'USER', b'abcd')
    slot, volume, rate = (56, 73, 78) if wide else (52, 68, 73)
    sample = bytearray(96)
    sample[0] = 128
    struct.pack_into('<HIII', sample, slot, 0, 4, 1, 4 if wide else 3)
    sample[volume] = 79
    struct.pack_into('<H', sample, rate, 11025)
    body = (_chunk(b'SDFT', b'MAINSONG') + _chunk(b'TITL', b'Short')
            + _chunk(b'SONG', song) + _chunk(b'ABCD', b'\xff0123')
            + _chunk(b'PBOD', struct.pack('<I', len(pat) + 4) + pat)
            + _chunk(b'DSMP', sample + bytes([1, 2, 254, 255])))
    return b'PSM ' + struct.pack('<I', len(body)) + b'FILE' + body


@pytest.mark.parametrize('wide', [False, True])
def test_pattern_ids_split_packets_and_unknown_data(wide):
    raw = _container(wide)
    probe = probe_bytes(raw, filename='wrong.mod')
    assert probe.supported and probe.detected_format == 'psm'
    assert probe.metadata['n_sequences'] == 1
    assert probe.metadata['n_orders'] == 2
    song = load_song_from_bytes(raw)
    assert song.dialect == ('sinaria' if wide else 'file')
    assert (song.pattern_seq, song.get_restart_position()) == ([0, 0], 1)
    assert (song.initial_speed, song.initial_tempo) == (5, 150)
    assert song.get_default_channel_panning(1) == 255
    note = song.get_note_raw(1, 0, 0)
    assert (note.period, note.instrument_idx, note.volume, note.effect) == ('C-4', 1, 50, 'A03')
    assert song.get_note_raw(0, 1, 1).effect == 'O03'
    assert song.get_note_raw(0, 2, 1).effect == 'O00'
    sample = song.get_sample(1)
    assert (sample.repeat_point, sample.repeat_len, sample.volume, sample.c2spd) == (1, 3, 40, 11025)
    assert song.to_bytes() == raw
    assert '_pending' in vars(sample)
    assert list(sample.waveform) == [1, 3, 1, 0]
    assert song.to_bytes() == raw

    song.detach_pattern(1)
    song.set_songname('Longer title')
    song.set_note(1, 3, 1, 1, 'E-4')
    song.set_default_tempo(135)
    song.set_sample_loop(1, 1, 2)
    edited = song.to_bytes()
    assert edited.count(bytes([0x10, 2, 0x90, 0xab])) == 2
    assert _chunk(b'USER', b'abcd') in edited
    assert edited.index(b'SONG', edited.index(b'TITL')) < edited.index(
        _chunk(b'ABCD', b'\xff0123')) < edited.index(b'PBOD')
    pcm = edited.index(b'DSMP') + 8 + 96
    assert edited[pcm:pcm + 4] == bytes([1, 2, 254, 255])
    restored = load_song_from_bytes(edited)
    assert restored.get_note_raw(0, 1, 3).is_empty()
    assert restored.get_note_raw(1, 1, 3).period == 'E-4'
    assert restored.get_sample(1).repeat_len == 2
    assert restored.get_restart_position() == 1
    assert restored.initial_tempo == 135
    assert restored.to_bytes() == edited


def test_legacy_offsets_and_sample_relocation():
    song = PSMSong(dialect='old')
    song.resize_pattern(0, 2)
    song.set_default_channel_panning(2, 255)
    song.set_note(0, 0, 0, 1, 'C-4', 'A03')
    song.set_effect(0, 1, 1, 'C12')
    song.set_sample_pcm(1, array.array('b', [1, 3, 1, 0]))
    song.set_sample_loop(1, 1, 3)
    raw = song.to_bytes()
    assert raw.startswith(b'PSM\xfe')
    orders, pan, pat, headers = struct.unpack_from('<4I', raw, 82)
    assert raw[orders] == 0 and raw[pan + 2] == 15
    assert struct.unpack_from('<HBB', raw, pat) == (16, 2, 4)
    assert raw[pat + 4:pat + 14] == bytes([0xa0, 25, 1, 60, 3, 0, 0x21, 51, 12, 0])
    pcm = struct.unpack_from('<I', raw, headers + 37)[0]
    assert raw[pcm:pcm + 4] == bytes([1, 2, 254, 255])
    assert struct.unpack_from('<III', raw, headers + 48) == (4, 1, 4)
    loaded = load_song_from_bytes(raw)
    assert loaded.get_note_raw(0, 1, 1).effect == 'C12'
    assert loaded.get_sample(1).repeat_len == 3
    assert '_pending' in vars(loaded.get_sample(1))
    loaded.add_pattern(64)
    loaded.set_sample_pcm(2, array.array('b', [0, -1] * 90))
    changed = loaded.to_bytes()
    restored = load_song_from_bytes(changed)
    assert list(restored.get_sample(1).waveform) == [1, 3, 1, 0]
    assert restored.get_sample(2).length == 180
    assert restored.pattern_seq == [0, 1]
    assert restored.to_bytes() == changed


@pytest.mark.parametrize('dialect', ['old', 'file', 'sinaria'])
def test_fresh_channels_and_inclusive_first_frame_loop(dialect):
    song = PSMSong(dialect=dialect)
    song.add_channel(2)
    song.set_sample_pcm(1, array.array('b', [-1, 0, 1, 2]))
    song.set_sample_loop(1, 0, 1)
    assert not song.diff(load_song_from_bytes(song.to_bytes()))


@pytest.mark.parametrize('wide', [False, True])
def test_edit_last_song_and_compact_all_sequences(wide):
    song = load_song_from_bytes(_container(wide))
    for i in range(1, 16):
        song.add_sequence(f'Song {i}', copy_of=0)
    song.select_sequence(15)
    song.detach_pattern(0)
    song.set_default_speed(7)
    song.set_default_tempo(140)
    song.set_default_channel_panning(1, 0)
    song.set_restart_position(0)
    song.duplicate_pattern(0)
    song.set_note(2, 0, 2, 1, 'G-4')
    loaded = load_song_from_bytes(song.to_bytes())
    assert len(loaded.patterns) == 3
    assert len(loaded.discover_subsongs()) == 16
    assert loaded.get_loop_info(sequence=15).total_seconds == pytest.approx(song.get_duration())
    loaded.compact()
    restored = load_song_from_bytes(loaded.to_bytes())
    assert len(restored.patterns) == 2
    for i in range(15):
        restored.select_sequence(i)
        assert restored.pattern_seq == [0, 0]
        assert restored.get_restart_position() == 1
        assert (restored.initial_speed, restored.initial_tempo) == (5, 150)
        assert restored.get_default_channel_panning(1) == 255
        assert restored.get_note_raw(0, 2, 0).is_empty()
    restored.select_sequence(15)
    assert restored.pattern_seq == [0, 0, 1]
    assert restored.get_restart_position() == 0
    assert (restored.initial_speed, restored.initial_tempo) == (7, 140)
    assert restored.get_default_channel_panning(1) == 0
    assert restored.get_note_raw(2, 2, 0).period == 'G-4'
    assert restored.to_bytes() == loaded.to_bytes()


def test_legacy_hidden_order_flows_into_shared_tail():
    song = PSMSong(dialect='old')
    song.resize_pattern(0, 1)
    song.add_pattern(2)
    song.add_pattern(3)
    song.set_effect(0, 0, 0, 'B02')
    loaded = load_song_from_bytes(song.to_bytes())
    assert len(loaded.sequences) == 1
    first, hidden = loaded.discover_subsongs()
    assert first.visited_orders == (0, 2)
    assert hidden.visited_orders == (1, 2)
    assert hidden.duration_sec == pytest.approx(5 * 6 * 0.02)
    with pytest.raises(ValueError):
        loaded.add_sequence()


def test_scale_tempo_includes_unselected_songs_atomically():
    song = PSMSong()
    song.set_tempo(0, 0, 1, 125)
    song.select_sequence(song.add_sequence("B", copy_of=0))
    song.set_default_tempo(140)
    song.scale_tempo(1.2)
    assert [seq.initial_tempo for seq in song.sequences] == [150, 168]
    assert song.get_note_raw(0, 1, 0).effect == 'T96'
    song.select_sequence(0)
    before = song.to_bytes()
    with pytest.raises(ValueError, match='sequence 1'):
        song.scale_tempo(1.6)
    assert song.to_bytes() == before


@pytest.mark.parametrize('dialect', ['old', 'file', 'sinaria'])
def test_global_effect_safety_and_clamping(dialect):
    song = PSMSong(dialect=dialect)
    song.set_speed(0, 0, 0, 3)
    with pytest.raises(ValueError, match='whole song'):
        song.set_panning(0, 0, 0, 255)
    assert song.set_panning(0, 1, 0, 255) == 1
    assert song.set_tempo(0, 1, 0, 132, if_occupied='free_channel') == 2
    if dialect != 'old':
        with pytest.raises(ValueError):
            song.set_effect(0, 0, 1, 'C12')
    low = 'C-0' if dialect == 'file' else 'B-1'
    high = {'old': 'B-9', 'file': 'C-8', 'sinaria': 'B-8'}[dialect]
    for row, note, change in [(1, low, -12), (2, high, 12)]:
        song.set_note(0, 0, row, 1, note)
        song.transpose(change, out_of_range='clamp')
        restored = load_song_from_bytes(song.to_bytes())
        assert restored.get_note_raw(0, row, 0).period == note
        assert restored.get_note_raw(0, 0, 0).effect == 'A03'
        assert restored.get_note_raw(0, 0, 1).effect == 'S8F'


@pytest.mark.parametrize('wide', [False, True])
def test_chunk_boundaries_and_missing_pattern(wide):
    raw = _container(wide)
    for pos in (4, raw.index(b'OPLH') + 4, raw.index(b'PBOD') + 8,
                raw.index(b'DSMP') + 8 + (58 if wide else 54)):
        damaged = bytearray(raw)
        struct.pack_into('<I', damaged, pos, 0xffffffff)
        assert not probe_bytes(damaged).supported
        with pytest.raises(ValueError):
            PSMSong().load(BytesIO(damaged))
    bad = raw.replace(b'37 ', b'38 ', 1)
    assert not probe_bytes(bad).supported
    with pytest.raises(ValueError, match='missing pattern'):
        PSMSong().load(BytesIO(bad))
    row = raw.index(b'PBOD') + 8 + (14 if wide else 10)
    with pytest.raises(ValueError, match='row length'):
        PSMSong().load(BytesIO(raw[:row] + b'\x01\x00' + raw[row + 2:]))
    for wrong in (raw[:-1], raw.replace(b'FILE', b'FILL'), raw.replace(b'PSM ', b'PSM!')):
        assert not probe_bytes(wrong, filename='fake.psm').supported


def test_legacy_malformed_offsets():
    song = PSMSong(dialect='old')
    song.set_sample_pcm(1, array.array('b', [1, 2, 3]))
    raw = song.to_bytes()
    headers = struct.unpack_from('<I', raw, 94)[0]
    for pos, value in [(82, 0), (90, 0xffffffff), (headers + 37, headers), (headers + 48, len(raw))]:
        damaged = bytearray(raw)
        struct.pack_into('<I', damaged, pos, value)
        assert not probe_bytes(damaged).supported
        with pytest.raises(ValueError):
            PSMSong().load(BytesIO(damaged))
