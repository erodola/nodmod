"""Independent Digital Tracker encodings and regressions for all three layouts."""
from __future__ import annotations

import gzip
import io
import pickle
import struct
from array import array

import pytest

from nodmod import DTMSample, DTMSong, decode_effect, load_song_from_bytes, probe_bytes


def chunk(tag, body):
    return tag + struct.pack('>I', len(body)) + body


def instrument(length, rate=8000, flags=8, start=0, repeat=0):
    return struct.pack('>IIBBII22sHII', 99, length, 0, 60, start, repeat, b'Wave', flags, 48 << 16, rate)


def fixture(*, version=b'2.04', rate=0, pattern=None, table=None, extra=b'', slot=0):
    header = struct.pack('>HHHHHI20s', 0, 8, 0, 6, 125, rate, b'First\0suffix')
    orders = struct.pack('>HHIB', 1, 0, 100, 3)
    info = struct.pack('>HH4s', 2, 1, version)
    pcm = struct.pack('>8h', 300, -300, -200, 200, 100, -100, -50, 50)
    sample = instrument(len(pcm), flags=0x2110, start=4, repeat=12)
    if table is None:
        table = b'\x00\x01' + sample
    if pattern is None:
        pattern = struct.pack('>IHH', 19, 3, 2) + bytes.fromhex('41 84 1f 03') + bytes(12)
    return (chunk(b'D.T.', header) + chunk(b'S.Q.', orders) + chunk(b'XTRA', b'abc') + extra +
            chunk(b'PATT', info) + chunk(b'INST', table) + chunk(b'DAPT', pattern) +
            chunk(b'DAIT', struct.pack('>H', slot) + pcm))


def timed_fixture(track=None):
    slot = 5
    inst = instrument(16)
    table = struct.pack('>HH', 0x8001, slot) + inst + struct.pack('>HH', 4, slot) + bytes(range(13))
    # A delta of 132 ticks advances to row 22 at speed six.
    if track is None:
        track = bytes.fromhex('00 00 00 00 00 80 84 30 20 06 10 40 00')
    pattern = (struct.pack('>IHHIH', 19, 3, 193, 240, len(track)) + track + b'\xff' * (len(track) % 2)
               + b'\0\x06' + bytes(6))
    extra = (chunk(b'SV19', struct.pack('>HI', 24, 0x80000000) + bytes(64)) +
             chunk(b'IENV', b'odd') + chunk(b'PEFX', bytes(12)))
    return fixture(version=b'2.06', pattern=pattern, table=table, extra=extra, slot=slot)


def test_dtm_sparse_patterns_odd_chunks_unknown_fields_and_stereo():
    raw = fixture()
    probe = probe_bytes(raw, filename="wrong.xm")
    assert probe.supported and probe.detected_format == 'dtm'
    assert probe.metadata['n_patterns'] == 4 and probe.metadata['n_channels'] == 2
    song = load_song_from_bytes(raw)
    assert isinstance(song, DTMSong) and song.version == '2.04'
    assert song.pattern_seq == [3] and song.songname == 'First'
    note = song.get_note_raw(0, 0, 0)
    assert (note.period, note.instrument_idx, note.volume, note.effect) == ('C-4', 1, 32, 'F03')
    assert song.get_duration() == pytest.approx(0.12)
    sample = song.get_sample(1)
    assert isinstance(sample, DTMSample)
    assert (sample.length, sample.repeat_point, sample.repeat_len) == (4, 1, 3)
    pending = vars(sample)['_pending']
    assert song.to_bytes() == raw
    song.set_songname("Second")
    song.set_sample_name(1, "New")
    song.set_sample_loop(1, 0, 4)
    song.set_note(0, 1, 1, 63, 'F#4', '812', volume=62)
    saved = song.to_bytes()
    assert vars(sample)['_pending'] is pending
    assert chunk(b'XTRA', b'abc') in saved and b'\x21\x10\x00\x30' in saved
    restored = load_song_from_bytes(saved)
    assert restored.get_note_raw(0, 1, 1)._fields() == song.get_note_raw(0, 1, 1)._fields()
    assert restored.get_sample_pcm(1, right=True) == array('h', [-300, 200, -100, 50])
    assert restored.get_sample_pcm(1) == array('h', [300, -200, 100, -50])
    assert restored.samples[0].repeat_len == 4 and restored.samples[0].name == 'New'
    assert restored.to_bytes() == saved
    restored.samples[0].waveform_right[2] = 1000
    assert load_song_from_bytes(restored.to_bytes()).get_sample_pcm(1, right=True)[2] == 1000


def test_dtm_extended_tracks_and_fractional_tempo():
    raw = timed_fixture()
    song = load_song_from_bytes(raw)
    assert song.version == '2.06' and song.default_tempo == 125.5 and song.initial_tempo == 125
    assert song.get_duration() == pytest.approx(32 * 6 * 2.5 / 125.5)
    assert song.get_sample(6).length == 16 and song.get_sample(1).length == 0
    note = song.get_note_raw(0, 22, 0)
    assert (note.instrument_idx, note.period, note.volume, note.effect) == (6, 'C-4', 32, 'G40')
    assert decode_effect(note.effect, 'dtm').name == 'global_volume'
    assert song.to_bytes() == raw
    song.set_default_tempo(96.75)
    song.set_note(0, 1, 3, 6, 'D-4', 'Y40', volume=64)
    song.set_note(0, 1, 5, 6, 'off')
    song.set_sample_pcm(2, bytes(32))
    saved = song.to_bytes()
    assert b'\x80\x02' in saved and chunk(b'IENV', b'odd') in saved and chunk(b'PEFX', bytes(12)) in saved
    restored = load_song_from_bytes(saved)
    assert restored.to_bytes() == saved
    assert restored.default_tempo == 96.75 and restored.view().default_tempo == 96.75
    assert restored.get_note_raw(0, 22, 0).effect == 'G40'
    assert restored.get_note_raw(0, 3, 1).effect == 'Y40'
    assert restored.get_note_raw(0, 5, 1).period == 'off'
    restored.set_default_tempo(100)
    restored.set_default_speed(3)
    new = load_song_from_bytes(restored.to_bytes())
    assert new.get_note_raw(0, 22, 0).period == 'C-4'
    assert new.default_tempo == 100 and new.get_duration() == pytest.approx(32 * 3 * 0.025)


def test_dtm_legacy_header_rate_and_raw_period():
    # 427 is close to period 428 (C-4). The noncanonical period survives unrelated edits.
    body = struct.pack('>IHH', 3, 3, 2) + bytes.fromhex('01 ab 10 00') + bytes(12)
    raw = fixture(version=bytes(4), rate=12000, pattern=body)
    song = load_song_from_bytes(raw)
    assert song.version == 'legacy'
    assert song.get_note_raw(0, 0, 0).period == 'C-4'
    assert song.get_sample_rate(1) == 12000
    assert song.get_sample_duration(1) == pytest.approx(4 / 12000)
    assert song.to_bytes() == raw
    song.set_volume(0, 0, 0, 32)
    assert b'\x01\xab\x1c\x20' in song.to_bytes()
    song.set_sample_rate(1, 20000)
    updated = load_song_from_bytes(song.to_bytes())
    assert updated.get_sample_rate(1) == 20000
    with pytest.raises(ValueError, match='volume column'):
        updated.set_note(0, 0, 1, 1, 'C-4', volume=40)


@pytest.mark.parametrize('version', ('legacy', '2.04', '2.06'))
def test_dtm_authoring_and_copy_isolation(version):
    song = DTMSong(version=version)
    song.set_n_channels(32)
    song.resize_pattern(0, 96)
    song.set_sample_pcm(63, bytes(800))
    song.set_note(0, 31, 95, 63, 'C-4')
    song.duplicate_pattern(0)
    restored = load_song_from_bytes(song.to_bytes())
    clone = pickle.loads(pickle.dumps(restored))
    clone.samples[62].waveform[0] = 100
    clone.clear_note(0, 31, 95)
    assert restored.get_note_raw(0, 95, 31).period == 'C-4'
    assert restored.samples[62].waveform[0] == 0
    assert clone.get_note_raw(1, 95, 31).period == 'C-4'
    assert restored.compact().patterns_merged == 1
    assert restored.pattern_seq == [0, 0]
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 64, 'C-4')
    with pytest.raises(ValueError):
        song.add_channel()


def test_dtm_volume_columns_and_protected_effects():
    song = DTMSong()
    song.set_speed(0, 0, 0, 3)
    song.set_volume_column(0, 0, 0, 'volume', 0)
    with pytest.raises(ValueError):
        song.set_volume(0, 0, 0, 1)
    with pytest.raises(ValueError):
        song.set_volume_column(0, 0, 0, 'volume', 63)
    song.set_note(0, 0, 0, 1, 'D-4', '')
    cell = load_song_from_bytes(song.to_bytes()).get_note_raw(0, 0, 0)
    assert (cell.effect, cell.volume) == ('F03', 0)
    with pytest.raises(ValueError):
        DTMSong(version='2.06').set_note(0, 0, 0, 1, 'C-4', volume=0)


def test_dtm_row_control_and_independent_loop_counters():
    song = DTMSong()
    song.resize_pattern(0, 4)
    for ch in [0, 1]:
        song.set_pattern_loop(0, ch, 0, 0)
        song.set_pattern_loop(0, ch, 3, 1)
    song.add_pattern(n_rows=4)
    assert song.get_duration() == pytest.approx(12 * 0.12)
    song.set_pattern_loop(1, 0, 3, 3)
    # The preceding loop advances its target past the last row. Resuming
    # there advances to the following order, which wraps to the restart.
    assert song.get_duration() == pytest.approx(28 * 0.12)
    song.clear_pattern(0)
    song.clear_pattern(1)
    song.resize_pattern(1, 32)
    song.set_pattern_break(0, 1, 0, 10)
    song.set_position_jump(0, 0, 0, 1)
    assert song.get_duration() == pytest.approx(23 * 0.12)


def test_dtm_delayed_loop_and_nondecimal_break():
    song = DTMSong()
    song.resize_pattern(0, 4)
    song.set_effect(0, 1, 1, 'E60')
    song.set_effect(0, 1, 2, 'E62')
    song.set_effect(0, 0, 2, 'EE3')
    song.set_effect(0, 0, 3, 'D0A')
    song.add_pattern(n_rows=11)
    restored = load_song_from_bytes(song.to_bytes())
    assert [r.row for r in restored.iter_playback_rows()] == [0, 1, 2, 2, 2, 3, 10]


@pytest.mark.parametrize('version,stops', [('legacy', False), ('2.04', False), ('2.06', True)])
def test_dtm_slide_memory(version, stops):
    song = DTMSong(version=version)
    song.set_sample_pcm(1, bytes([10, 20]) * 128)
    song.set_sample_loop(1, 0, 256)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_effect(0, 0, 1, 'A08')
    song.set_effect(0, 0, 2, 'A00')
    event = next(load_song_from_bytes(song.to_bytes()).iter_note_events())
    assert (event.end_sec < 1) == stops


def test_dtm_unsupported_names_are_not_native_modules():
    for sig in (b'SONG', b'DeFy', b'ICE!', b'FA04', b'FA08', b'8CHN'):
        assert not probe_bytes(sig + bytes(200), filename='wrong.dtm').supported


def test_dtm_note_in_a_second_order_is_not_an_untagged_module_header():
    song = DTMSong()
    song.set_sample_pcm(1, array('b', [0, 40, -40, 0] * 16))
    song.set_note(0, 0, 0, 1, 'C-4')
    song.add_pattern()
    song = load_song_from_bytes(song.to_bytes())
    song.set_note(0, 0, 12, 1, 'G-5', 'F06')
    song.transpose(-34)
    raw = song.to_bytes()
    assert probe_bytes(raw).detected_format == 'dtm'
    assert load_song_from_bytes(raw).to_bytes() == raw


def test_dtm_corrupt_directory_and_resource_limits():
    raw = fixture()
    for bad in (raw[:14], raw[:-1], raw + b'abc', raw + chunk(b'PATT', bytes(8)),
                raw.replace(b'D.T.\0\0\0"', b'D.T.\xff\xff\xff\xff'),
                fixture(table=b'\xff\xff'), fixture(table=b'\0\1' + instrument(0xffffffff))):
        assert not probe_bytes(bad).supported
        with pytest.raises(ValueError):
            DTMSong().load(io.BytesIO(bad))
    with pytest.raises(ValueError):
        load_song_from_bytes(raw, max_input_bytes=len(raw) - 1)
    with pytest.raises(ValueError):
        load_song_from_bytes(gzip.compress(raw), max_decompressed_bytes=len(raw) - 1)
    with pytest.raises(RuntimeError, match='max_steps'):
        list(load_song_from_bytes(raw).iter_playback_rows(max_steps=1))


@pytest.mark.parametrize('track', [bytes(5), bytes(5) + b'\x80', b'\x30\x20\xff\0\0\0'])
def test_dtm_invalid_timed_tracks_fail_atomically(track):
    song = DTMSong()
    song.set_songname("Keep")
    with pytest.raises(ValueError):
        song.load(io.BytesIO(timed_fixture(track)))
    assert song.songname == 'Keep'



def test_dtm_last_pitch_codes_and_clamped_transpose():
    song = DTMSong()
    for row, name in enumerate(('C-8', 'C#8', 'D-8')):
        song.set_note(0, 0, row, 1, name)
    raw = song.to_bytes()
    restored = load_song_from_bytes(raw)
    for row, name in enumerate(('C-8', 'C#8', 'D-8')):
        assert restored.get_note_raw(0, row, 0).period == name
    assert restored.to_bytes() == raw
    restored.transpose(12, out_of_range='clamp')
    assert load_song_from_bytes(restored.to_bytes()).get_note_raw(0, 0, 0).period == 'D-8'
    with pytest.raises(ValueError, match="D-8"):
        song.set_note(0, 0, 0, 1, 'D#8')


def test_dtm_extended_instrument_order_and_unnamed_effect():
    original = load_song_from_bytes(timed_fixture(bytes.fromhex('30 20 06 16 40 00')))
    original.set_sample_pcm(2, bytes(32))
    raw = original.to_bytes()
    pos = raw.index(b'INST') + 8 + 4 + 52 * 2
    raw = raw[:pos] + raw[pos + 15:pos + 30] + raw[pos:pos + 15] + raw[pos + 30:]
    song = load_song_from_bytes(raw)
    assert song.get_note_raw(0, 0, 0).effect == '\ue01640'
    assert song.to_bytes() == raw
    song.set_note(0, 0, 0, 6, 'D-4')
    assert load_song_from_bytes(song.to_bytes()).get_note_raw(0, 0, 0).effect == '\ue01640'
    assert not probe_bytes(raw[:pos] + raw[pos + 15:pos + 30] + raw[pos + 15:]).supported


def test_dtm_detaches_borrowed_stereo_channels_when_copied():
    song = load_song_from_bytes(fixture())
    sample = song.get_sample(1)
    left, right = bytearray(8), bytearray(8)
    sample.waveform = memoryview(left)
    sample.waveform_right = memoryview(right)
    clone = song.copy()
    left[0] = right[0] = 50
    assert clone.get_sample_pcm(1)[0] == 0
    assert clone.get_sample_pcm(1, right=True)[0] == 0
    assert clone.to_bytes() != song.to_bytes()


def test_dtm_remove_channel_keeps_surviving_period_and_ticks():
    cells = bytes.fromhex('01 aa 10 00 01 ab 10 00') + bytes(8)
    song = load_song_from_bytes(fixture(version=bytes(4), pattern=struct.pack('>IHH', 3, 3, 2) + cells))
    song.remove_channel(0)
    assert bytes.fromhex('01 ab 10 00') in song.to_bytes()
    track = bytes.fromhex('00 00 00 00 00 05 30 20 06 10 40 00')
    timed = struct.pack('>H', len(track)) + track
    empty = b'\x00\x06' + bytes(6)
    song = load_song_from_bytes(timed_fixture(track).replace(timed + empty, empty + timed))
    song.remove_channel(0)
    assert timed in song.to_bytes()


def test_dtm_noncanonical_period_flags_survive_inspection():
    body = struct.pack('>IHH', 3, 3, 2) + bytes.fromhex('c1 aa 10 00') + bytes(12)
    raw = fixture(version=bytes(4), pattern=body)
    song = load_song_from_bytes(raw)
    song.get_note_raw(0, 0, 1)
    assert song.to_bytes() == raw


@pytest.mark.parametrize('table', [bytes(2), b'\0\1' + instrument(0, flags=0x2180)])
def test_dtm_empty_sample_directory(table):
    data = DTMSong().to_bytes()
    raw = data[:data.index(b'INST')] + chunk(b'INST', table) + data[data.index(b'DAPT'):data.index(b'DAIT')]
    assert load_song_from_bytes(raw).to_bytes() == raw


@pytest.mark.parametrize('version', ['2.04', '2.06'])
def test_dtm_scale_explicit_volume(version):
    song = DTMSong(version=version)
    song.set_note(0, 0, 0, 1, 'C-4', volume=32)
    song.set_sample_pcm(1, bytes(120))
    song.scale_volume(.5, sample=1)
    assert song.get_note_raw(0, 0, 0).volume == 16


def test_dtm_timed_column_moves_keep_subrow_delay():
    track = bytes.fromhex('00 00 00 00 00 05 30 20 06 10 40 00')
    song = load_song_from_bytes(timed_fixture(track))
    song.swap_channels(0, 1)
    assert track in song.to_bytes()
    song.copy_channel_data(0, 1, 0, 0)
    assert song.to_bytes().count(track) == 2


@pytest.mark.parametrize('factor, expected', [(1, 125.5), (2, 251), (0.5, 62.75)])
def test_dtm_scale_fractional_tempo(factor, expected):
    song = load_song_from_bytes(timed_fixture())
    song.scale_tempo(factor)
    assert song.default_tempo == expected
    assert load_song_from_bytes(song.to_bytes()).default_tempo == expected


def test_dtm_one_frame_loops_fail_validation_and_sanitize():
    song = load_song_from_bytes(fixture())
    sample = song.get_sample(1)
    sample.repeat_len = 1
    with pytest.raises(ValueError, match='two frames'):
        song.validate_samples()
    song.sanitize_samples()
    assert (sample.repeat_point, sample.repeat_len) == (0, 0)
    song.validate_samples()
    assert load_song_from_bytes(song.to_bytes()).get_sample(1).repeat_len == 0


@pytest.mark.parametrize('version, factor, expected', [('2.04', 2, 62), ('2.06', 0, 1)])
def test_dtm_scale_column_limits_and_keep_neighbor_effect(version, factor, expected):
    song = DTMSong(version=version)
    song.set_note(0, 0, 0, 1, 'C-4', 'F06', volume=32)
    song.scale_volume(factor, sample=1)
    note = load_song_from_bytes(song.to_bytes()).get_note_raw(0, 0, 0)
    assert (note.volume, note.effect) == (expected, 'F06')


def test_dtm_scale_volume_legacy_uses_free_effect_column():
    song = DTMSong(version='legacy')
    for ch in [0, 1]:
        song.set_note(0, ch, 0, 1, 'C-4')
    song.scale_volume(.5, channel=0)
    assert load_song_from_bytes(song.to_bytes()).get_note_raw(0, 0, 0).effect == 'C20'


def test_dtm_copy_track_to_new_channel_and_pattern():
    track = bytes.fromhex('00 00 00 00 00 05 30 20 06 10 40 00')
    song = load_song_from_bytes(timed_fixture(track))
    song.add_channel()
    song.swap_channels(0, 2)
    song.add_pattern(n_rows=32)
    song.copy_channel_data(0, 2, 1, 1)
    song.remove_channel(0)
    assert song.to_bytes().count(track) == 2


@pytest.mark.parametrize('pitch', [108, 127])
def test_dtm_opaque_pitch_only_event_survives_read(pitch):
    raw = timed_fixture(bytes([pitch, 0, 0, 0, 0, 0]))
    song = load_song_from_bytes(raw)
    song.get_note_raw(0, 0, 0)
    assert song.to_bytes() == raw


def test_dtm_204_note_and_channel_limit_messages():
    song = DTMSong()
    with pytest.raises(ValueError, match='D-8'):
        song.set_note(0, 1, 2, 1, 'off')
    song.set_n_channels(32)
    with pytest.raises(ValueError, match='32 channels'):
        song.add_channel()
