"""Independent Digital Symphony headers, track references and sample streams."""
from __future__ import annotations

import io
import struct
import wave
from array import array

import pytest

from nodmod import DSymSong, decode_effect, load_song_from_bytes, probe_bytes
from nodmod._dsym_packing import lzw, sigma_delta


def _bits(pairs):
    value = size = 0
    for code, width in pairs:
        value |= code << size
        size += width
    return value.to_bytes((size + 31) // 32 * 4, 'little')


def _packed(*values):
    return b'\x01' + _bits((x, 9) for x in (*values, 257))


def _file(*, version=1, orders=(0, 0), channels=2, tracks=None, n_tracks=1, table=None,
          sample=b'\x02\x00\x7f\x80\xff', frames=4, message=b''):
    if tracks is None:
        # Row 0 has C-5, sample 1 and a 125 BPM command.
        tracks = b'\x00' + struct.pack('<I', 13 | (1 << 6) | (47 << 14) | (1000 << 20)) + bytes(252)
    if table is None:
        table = b'\x00' + struct.pack(f'<{len(orders)}H', *orders)
    return (bytes.fromhex('020113131412010b') + struct.pack('<BBHH', version, channels, len(orders) // channels, n_tracks)
            + len(message).to_bytes(3, 'little') + b'\x03' + (frames // 2).to_bytes(3, 'little')
            + b'\x84' + b'\x80' * 61 + b'\x05Title' + b'\xff' * 8 + table + tracks
            + b'One' + bytes(6) + b'\x40\xfe' + sample + b'Name' + (b'\x00' + message if message else b''))


@pytest.mark.parametrize('version', [0, 1])
@pytest.mark.parametrize('filename', ['', 'wrong.it', 'music.dsyn', 'music.dysn'])
def test_order_isolation_edit_and_lazy_writeback(version, filename):
    data = _file(version=version, orders=(0, 0, 0, 4096), message=b'A\rB') + b'\x00\x00'
    probe = probe_bytes(data, filename=filename)
    assert probe.supported and probe.detected_format == 'dsym'
    assert probe.metadata['version'] == version
    song = load_song_from_bytes(data, filename=filename)
    assert isinstance(song, DSymSong) and song.to_bytes() == data
    assert (song.message, song.songname, song.get_sample(2).name) == ('A\rB', 'Title', 'Name')
    sample = song.get_sample(1)
    pending = sample.__dict__['_pending']
    assert sample.finetune == 14 and sample.length == 4
    first = song.get_note_raw(0, 0, 0)
    assert (first.period, first.instrument_idx, first.effect) == ('C-5', 1, '2F3E8')
    assert not song.get_note_raw(1, 0, 1).period
    song.set_note(0, 0, 0, 63, 'F#5')
    song.set_effect(0, 0, 0, '22abc')
    song.set_songname("Edit")
    song.set_sample_name(1, 'Bells')
    song.message = 'Updated'
    saved = song.to_bytes()
    assert sample.__dict__['_pending'] is pending
    reloaded = load_song_from_bytes(saved)
    assert (reloaded.songname, reloaded.message, reloaded.get_sample(1).name) == ('Edit', 'Updated', 'Bells')
    note = reloaded.get_note_raw(0, 0, 0)
    assert (note.period, note.instrument_idx, note.effect) == ('F#5', 63, '22ABC')
    assert reloaded.get_note_raw(0, 0, 1).period == reloaded.get_note_raw(1, 0, 0).period == 'C-5'
    assert reloaded.to_bytes() == saved


def test_track_index_is_a_word_and_blocks_restart_after_2000_tracks():
    tracks = bytes(1 + 2000 * 256) + b'\x00\x24' + bytes(255)
    song = load_song_from_bytes(_file(orders=(508, 2000), tracks=tracks, n_tracks=2001))
    assert song.get_note_raw(0, 0, 0).period == ''
    assert song.get_note_raw(0, 0, 1).period == 'B-6'
    assert not probe_bytes(_file(orders=(0, 1))).supported
    assert not probe_bytes(_file(orders=(4097, 4096))).supported


@pytest.mark.parametrize(('payload', 'expected'), [
    (b'\x00\x00\x03\xfe\xff', array('h', [-1, 8, -32124, 32124])),
    (_packed(1, 2, 255, 254), array('b', [1, 3, 2, 0])),
    (b'\x02\x00\x7f\x80\xff', array('b', [0, 127, -128, -1])),
    (b'\x03' + struct.pack('<hhhh', -32768, 0, 1024, 32767), array('h', [-32768, 0, 1024, 32767])),
    (b'\x04\x04\x80\x02\x05\x01', array('b', [0, 1, -1, -1])),
    (b'\x05\x04\x80\x02\x05\x01', array('h', [0, 8, -1, -1])),
])
def test_sample_encodings_inspection_and_mutable_waveform(payload, expected):
    data = _file(sample=payload)
    song = load_song_from_bytes(data)
    sample = song.get_sample(1)
    assert sample.waveform.typecode == expected.typecode
    assert sample.waveform == expected
    assert song.to_bytes() == data
    sample.waveform[0] = 77
    saved = song.to_bytes()
    again = load_song_from_bytes(saved)
    assert again.get_sample(1).waveform[0] == 77
    assert again.get_sample(1).waveform[1:] == expected[1:]
    assert again.to_bytes() == saved


def test_lzw_width_transition_clear_and_self_reference():
    # 255 literals define phrases 258 through 511. The reset is a 10-bit code.
    packed = _bits([(55, 9)] * 255 + [(256, 10), (65, 9), (258, 9), (257, 9)])
    assert lzw(packed, 0, 258) == (b'7' * 255 + b'AAA', len(packed))
    assert lzw(packed, 0, 258, scan=True) == (b'', len(packed))
    for bad in (packed[:-1], _packed(258)[1:], _packed(65, 260)[1:], _packed(65)[1:]):
        with pytest.raises(ValueError):
            lzw(bad, 0, 258)
    with pytest.raises(ValueError, match='exceeds'):
        lzw(packed, 0, 257)


def test_sigma_delta_width_changes_and_truncation():
    raw = b'\x02' + _bits([(128, 8), (2, 8), (3, 8), (4, 7), (0, 7), (255, 8)])
    expected = bytes((128, 129, 128, 130, 3))
    assert sigma_delta(raw, 0, 5) == (expected, len(raw))
    with pytest.raises(ValueError):
        sigma_delta(raw[:4], 0, 5)
    with pytest.raises(ValueError, match='width'):
        sigma_delta(bytes(8), 0, 2)


def test_packed_orders_and_tracks_share_one_budget_with_samples():
    # Use entries 258..278 (2..22), the first literal and three final literals.
    table = _packed(0, 258, 0)
    tracks = _packed(0, *range(258, 279), 0, 0, 0)
    data = _file(table=table, tracks=tracks, sample=_packed(1, 2, 3, 4))
    assert not probe_bytes(data, max_decompressed_bytes=259).supported
    with pytest.raises(ValueError, match='max_decompressed_bytes'):
        load_song_from_bytes(data, max_decompressed_bytes=263)
    with pytest.raises(ValueError, match='max_input_bytes'):
        load_song_from_bytes(data, max_input_bytes=len(data) - 1)
    song = load_song_from_bytes(data, max_decompressed_bytes=264)
    assert song.is_pattern_empty(0) and song.to_bytes() == data
    assert list(song.get_sample(1).waveform) == [1, 3, 6, 10]


def test_short_and_invalid_inputs_are_bounded():
    data = _file()
    for pos in range(len(data)):
        with pytest.raises(ValueError):
            DSymSong().load(io.BytesIO(data[:pos]))
    for changed in (_file(version=2), _file(sample=b'\xff'), _file(sample=b'\x04', frames=33554430),
                    _file(sample=_packed(256, 258)), _file(tracks=b'\x07')):
        with pytest.raises(ValueError):
            DSymSong().load(io.BytesIO(changed))


def test_timing_helpers_protect_tempo_and_support_long_speeds():
    song = DSymSong()
    song.set_default_speed(255)
    song.set_default_tempo(100)
    assert song.default_speed == 255 and song.default_tempo == 100
    assert song.get_ticks_per_row('FFF') == 255 and song.get_bpm('FFF') is None
    assert song.get_bpm('2F3E8') == 125 and song.get_bpm('2F0') is None
    assert decode_effect('2F3E8', 'dsym').value == 125
    with pytest.raises(ValueError):
        song.set_vibrato(0, 1, 0, 1, 2)
    assert song.set_volume(0, 2, 0, 32) == 2
    song.set_pattern_break(0, 0, 1, 18)
    song.add_pattern()
    saved = load_song_from_bytes(song.to_bytes())
    assert saved.get_note_raw(0, 1, 0).effect == 'D12'
    assert saved.get_duration() == pytest.approx((2 + 46) * 255 * 2.5 / 100)
    with pytest.raises(RuntimeError):
        saved.get_loop_info(max_steps=4)
    saved.scale_tempo(1.5)
    assert saved.default_tempo == 150 and saved.default_speed == 255


def test_silent_subsong_and_shared_tail_keep_independent_playback_lengths():
    song = DSymSong()
    song.add_pattern()
    song.add_pattern()
    song.set_position_jump(0, 0, 63, 0)
    song.set_position_jump(1, 0, 63, 1)
    song.set_position_jump(2, 0, 63, 1)
    song.set_note(2, 0, 0, 1, 'C-5')
    song.set_sample_pcm(1, bytes([42, 0]) * 32)
    restored = load_song_from_bytes(song.to_bytes())
    first, silent, tail = restored.discover_subsongs()
    assert [first.start_order, silent.start_order, tail.start_order] == [0, 1, 2]
    assert silent.duration_sec == pytest.approx(7.68)
    assert tail.visited_orders == (2, 1)
    assert tail.duration_sec == pytest.approx(15.36)


def test_sample_change_keeps_frame_units_and_rejects_odd_lengths():
    song = DSymSong()
    song.set_sample_pcm(63, array('h', range(512)))
    song.set_sample_loop(63, 20, 200)
    restored = load_song_from_bytes(song.to_bytes())
    sample = restored.get_sample(63)
    assert (sample.repeat_point, sample.repeat_len, sample.length) == (20, 200, 512)
    with pytest.raises(ValueError, match='even'):
        restored.set_sample_loop(63, 1, 4)
    with pytest.raises(ValueError, match='even'):
        restored.set_sample_pcm(63, b'123', sample_width=1)
    assert restored.get_sample(63).length == 512


@pytest.mark.parametrize(('commands', 'end'), [
    (['22100'], 0.20), (['22101'], 0.20), (['12200', 'A02'], 0.30),
    (['11200', 'A02'], 0.30), (['1A100', 'A03'], 0.26),
])
def test_volume_part_of_compound_pitch_commands_ends_notes(commands, end):
    song = DSymSong()
    song.set_sample_pcm(1, bytes([32]) * 256)
    song.set_sample_loop(1, 0, 256)
    song.set_sample_volume(1, 4)
    song.set_note(0, 0, 0, 1, 'C-5')
    for row, command in enumerate(commands, 1):
        song.set_effect(0, 0, row, command)
    event, = load_song_from_bytes(song.to_bytes()).iter_note_events()
    assert event.end_reason == 'volume_zero'
    assert event.end_sec == pytest.approx(end)


def test_packed_aliases_are_bounded_before_allocating_note_objects():
    # 513 orders refer to the same full track on eight channels.
    # A run of 1+...+127+80 zero bytes fits in 128 dictionary codes.
    table = _packed(0, *range(258, 384), 336)
    data = _file(orders=(0,) * 4104, channels=8, table=table, tracks=b'\0' + b'\x01\0\0\0' * 64)
    assert len(data) < 1024
    with pytest.raises(ValueError, match='nonempty cells'):
        load_song_from_bytes(data)
    # A smaller shared table needs four bytes for the second copy of the note.
    small = _file(table=_packed(0, 258, 0))
    with pytest.raises(ValueError, match='max_decompressed_bytes'):
        load_song_from_bytes(small, max_decompressed_bytes=7)
    assert load_song_from_bytes(small, max_decompressed_bytes=8).to_bytes() == small


def test_native_sample_offset_and_pan_units():
    song = DSymSong()
    song.set_sample_offset(0, 0, 0, 255)
    song.set_panning(0, 1, 0, 255)
    offset, pan = load_song_from_bytes(song.to_bytes()).iter_effects()
    assert (offset.raw, offset.value) == ('091FE', 255)
    assert (pan.raw, pan.value) == ('30007', 7)


def test_wav_padding_and_shortened_loop():
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as wav:
        wav.setparams((1, 1, 8287, 0, 'NONE', ''))
        wav.writeframes(bytes([130]) * 33)
    stream.seek(0)
    song = DSymSong()
    slot, smp = song.load_sample(stream)
    assert smp.length == 34 and smp.waveform[-1] == 0
    with pytest.raises(ValueError, match='four'):
        song.set_sample_loop(slot, 0, 2)
    with pytest.raises(ValueError, match='fit'):
        song.set_sample_loop(slot, 30, 8)
    song.set_sample_loop(slot, 28, 6)
    song.set_sample_pcm(slot, bytes(30))
    assert smp.repeat_point == smp.repeat_len == 0
    assert load_song_from_bytes(song.to_bytes()).get_sample(slot).length == 30


def test_local_jump_uses_the_played_order_and_effect_column_order():
    song = DSymSong()
    song.add_pattern()
    song.pattern_seq = [0, 0, 1, 1]
    song.set_effect(2, 0, 3, '2B008')
    # A spare effect column to the right supplies the jump after the break.
    info = song.get_loop_info()
    assert info.loop_start_order == 2 and info.loop_start_row == 0
    assert info.total_seconds == pytest.approx((128 + 4) * .12)
    song.set_effect(2, 0, 3, '')
    song.set_effect(2, 3, 3, '2B008')
    # The break comes last, so rows 4..7 are skipped on each appearance.
    assert song.get_duration() == pytest.approx((128 + 60 * 2) * .12)
    assert load_song_from_bytes(song.to_bytes()).get_duration() == pytest.approx(song.get_duration())


def test_rightmost_delay_wins_and_stop_command_ends_a_looped_note():
    song = DSymSong()
    song.set_sample_pcm(1, bytes([32]) * 64)
    song.set_sample_loop(1, 0, 64)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_effect(0, 1, 0, 'EE2')
    song.set_effect(0, 2, 0, 'EE1')
    song.set_effect(0, 0, 1, '32000')
    assert song.get_duration() == pytest.approx(65 * .12)
    event, = song.iter_note_events()
    assert event.end_sec == pytest.approx(.24)


def test_selecting_a_free_sample_slot_leaves_other_waveforms_lazy():
    song = load_song_from_bytes(_file())
    pending = song.get_sample(1).__dict__['_pending']
    slot, _ = song.load_sample_from_raw([0.0, 0.25] * 16)
    assert slot == 2
    assert song.get_sample(1).__dict__['_pending'] is pending


def test_command_mask_keeps_cells_but_controls_timing_and_note_events():
    song = DSymSong()
    song.set_default_tempo(100)
    song.set_default_speed(3)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_sample_pcm(1, bytes([20]) * 64)
    song.set_sample_loop(1, 0, 64)
    song.set_effect(0, 0, 1, '32000')
    song.set_effect_enabled(0x2F, False)
    song.set_effect_enabled(0x0F, False)
    song.set_effect_enabled(0x32, False)
    data = song.to_bytes()
    restored = load_song_from_bytes(data)
    assert not restored.get_effect_enabled(0x2F)
    assert restored.get_note_raw(0, 0, 0).effect == '2F320'
    assert restored.get_duration() == pytest.approx(7.68)
    assert next(restored.iter_note_events()).end_sec == pytest.approx(7.68)
    with pytest.raises(ValueError, match='disabled'):
        restored.set_default_tempo(80)
    for code in (0x2F, 0x0F, 0x32):
        restored.set_effect_enabled(code, True)
    assert restored.get_duration() == pytest.approx(4.8)
    assert next(restored.iter_note_events()).end_sec == pytest.approx(0.075)
    assert [diff.field for diff in song.diff(restored)] == ['effect_mask']


def test_dsym_update_extended_speed_and_offset():
    song = DSymSong()
    song.set_effect(0, 3, 0, '0F100')
    song.set_default_speed(16)
    assert song.default_speed == 16
    song.set_sample_offset(0, 0, 1, 2047)
    assert song.get_note_raw(0, 1, 0).effect == '09FFE'
    with pytest.raises(ValueError):
        song.set_sample_offset(0, 0, 1, 2048)


@pytest.mark.parametrize('left,right,total', [('D12', 'EE2', 6.12), ('E62', 'EE2', 16.8),
                                               ('E62', 'E62', 16.32), ('E62', 'EE0', 16.08)])
def test_dsym_simultaneous_loop_and_delay(left, right, total):
    song = DSymSong()
    song.add_pattern()
    song.set_effect(0, 0, 3, left)
    song.set_effect(0, 3, 3, right)
    assert song.get_duration() == pytest.approx(total)


def test_dsym_offset_past_end_is_silent_unless_looping():
    song = DSymSong()
    song.set_sample_pcm(1, bytes([64]) * 1024)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_sample_offset(0, 0, 0, 4)
    assert not list(song.iter_note_events())
    song.set_sample_loop(1, 0, 512)
    assert len(list(song.iter_note_events())) == 1


@pytest.mark.parametrize('before,after', [
    ('1A400', '1A200'), ('11404', '11204'), ('22403', '22203'), ('01480', '01280'),
    ('2A004', '2A002'), ('A40', 'A20'), ('E14', 'E14'),
])
def test_dsym_scale_compound_slide_keeps_pitch(before, after):
    song = DSymSong()
    song.set_sample_pcm(1, bytes([64]) * 512)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_effect(0, 0, 1, before)
    song.scale_volume(.5, sample=1)
    assert load_song_from_bytes(song.to_bytes()).get_note_raw(0, 1, 0).effect == after


def test_dsym_copying_samples_stays_lazy():
    source = DSymSong()
    for slot in (1, 3):
        source.set_sample_pcm(slot, bytes([32]) * 64)
    src = load_song_from_bytes(source.to_bytes())
    dst = src.copy()
    assert dst.copy_samples_from(src, [1]) == [2]
    for song in (src, dst):
        for slot in (1, 3):
            assert vars(song.get_sample(slot)).get('_pending')
