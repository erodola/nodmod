"""Independent RIFF/DSMF examples with odd chunk sizes and split events."""
from __future__ import annotations

import io
import struct
from array import array

import pytest

from nodmod import DSMSong, load_song_from_bytes, probe_bytes


def chunk(tag, data):
    return tag + struct.pack('<I', len(data)) + data


def fixture(signed=True, events=b'\x8f\x31\x7f\x01\x20\x08\xa4', rows=64):
    header = bytearray(192)
    header[:8] = b'Lead\0xyz'
    struct.pack_into('<4H4B', header, 36, 1, 1, 1, 16, 64, 192, 6, 125)
    header[48:64] = bytes([0, 128] * 8)
    sample = bytearray(64)
    struct.pack_into('<HBIII4xH', sample, 13, 3 if signed else 1, 56, 5, 1, 4, 8000)
    pcm = bytes([128, 225, 0, 31, 127] if signed else [0, 97, 128, 159, 255])
    pattern = struct.pack('<H', 2 + len(events) + rows) + events + bytes(rows)
    return chunk(b'RIFF', b'DSMF' + chunk(b'SONG', header) + chunk(b'INST', sample + pcm)
                 + chunk(b'info', b'abc') + chunk(b'PATT', pattern)) + b'tail'


@pytest.mark.parametrize('signed', (True, False))
def test_sample_flags_mask_order_and_lazy_writeback(signed):
    raw = fixture(signed)
    result = probe_bytes(raw, filename='wrong.xm')
    assert result.supported and result.detected_format == 'dsm'
    assert result.metadata['n_channels'] == 16
    song = load_song_from_bytes(raw)
    assert isinstance(song, DSMSong)
    cell = song.get_note_raw(0, 0, 15)
    assert (cell.period, cell.instrument_idx, cell.volume, cell.effect) == ('C-4', 1, 32, '8A4')
    assert song.get_default_channel_panning(15) == 255
    assert song.get_sample_rate(1) == 8000
    sample = song.get_sample(1)
    assert (sample.repeat_point, sample.repeat_len, sample.volume) == (1, 3, 56)
    pending = sample.__dict__['_pending']
    assert song.to_bytes() == raw
    song.set_songname('Next')
    song.set_panning(0, 15, 0, 255)
    song.add_pattern()
    song.set_note(1, 0, 2, 1, 'D-4')
    data = song.to_bytes()
    assert sample.__dict__['_pending'] is pending
    assert chunk(b'info', b'abc') in data and data.endswith(b'tail')
    restored = load_song_from_bytes(data)
    assert restored.get_note_raw(0, 0, 15).effect == '880'
    assert restored.get_note_raw(1, 2, 0).period == 'D-4'
    assert restored.get_note_raw(0, 2, 0).period == ''
    assert restored.songname == 'Next'
    assert list(sample.waveform) == [-128, -31, 0, 31, 127]
    assert song.to_bytes() == data == restored.to_bytes()
    sample.waveform[1] = -21
    assert load_song_from_bytes(song.to_bytes()).get_sample(1).waveform[1] == -21
    song.set_sample_loop(1, 0, 0)
    song.set_sample_pcm(1, array('b', [0, 2, -2] * 5))
    longer = song.to_bytes()
    assert len(longer) == len(data) + 10
    assert load_song_from_bytes(longer).to_bytes() == longer


def test_timing_and_global_effect_occupancy():
    song = DSMSong()
    song.set_default_tempo(100)
    song.set_speed(0, 1, 0, 3)
    song.set_note(0, 0, 3, 1, 'C-4')
    song.set_sample_pcm(1, bytes(300))
    assert next(song.iter_note_events()).start_sec == pytest.approx(0.225)
    with pytest.raises(ValueError):
        song.set_vibrato(0, 1, 0, 2, 3)
    song.set_note(0, 1, 0, 1, 'D-4', '')
    assert song.get_note_raw(0, 0, 1).effect == 'F03'
    song.set_pattern_break(0, 2, 3, 16)
    song.add_pattern()
    saved = load_song_from_bytes(song.to_bytes())
    assert saved.get_note_raw(0, 3, 2).effect == 'D16'
    assert saved.get_duration() == pytest.approx((4 + 48) * 3 * 0.025)


def test_empty_sample_and_channel_resize():
    song = DSMSong()
    song.set_sample_name(2, 'empty')
    song.set_n_channels(16)
    song.set_default_channel_panning(15, 0)
    song.set_note(0, 15, 3, 2, 'F-4')
    song.remove_channel(1)
    restored = load_song_from_bytes(song.to_bytes())
    assert restored.get_sample(2).length == 0
    assert restored.get_sample(2).name == 'empty'
    assert restored.get_default_channel_panning(14) == 0
    assert restored.get_note_raw(0, 3, 14).period == 'F-4'


@pytest.mark.parametrize('signature', (b'RIFF\x10\0\0\0WAVE', b'DSM\x10', b'DSm\x1a'))
def test_dsm_extension_does_not_override_invalid_signature(signature):
    assert not probe_bytes(signature + bytes(500), filename='x.dsm').supported


@pytest.mark.parametrize('field,value', [(4, 2**32-1), (16, 191), (20 + 40, 2),
                                         (212 + 8 + 16, 6), (-4 - 73, 255)])
def test_bad_chunk_spans(field, value):
    data = bytearray(fixture())
    struct.pack_into('<I', data, field, value)
    assert not probe_bytes(data).supported
    with pytest.raises(ValueError):
        DSMSong().load(io.BytesIO(data))


def test_short_last_row():
    with pytest.raises(ValueError, match='row 63'):
        DSMSong().load(io.BytesIO(fixture(events=b'\x10\x0f\x06', rows=63)))


def test_append_preserves_jump_target_across_order_skip():
    song = DSMSong()
    song.add_pattern()
    song.add_pattern()
    song.set_effect(0, 0, 0, 'B02')
    raw = bytearray(song.to_bytes())
    raw[56] = 4
    raw[84:88] = bytes([0, 254, 1, 2])
    loaded = load_song_from_bytes(raw)
    before = loaded.get_duration()
    loaded.add_pattern()
    after = loaded.to_bytes()
    assert after[84:89] == bytes([0, 254, 1, 2, 3])
    assert load_song_from_bytes(after).get_duration() == pytest.approx(before + 7.68)


def test_wrong_channel_count_does_not_save_unreadable_data():
    song = DSMSong()
    song.patterns[0].n_channels += 1
    with pytest.raises(ValueError, match="channel"):
        song.to_bytes()


def test_low_rate_sample_plays_at_its_stored_rate():
    song = DSMSong()
    song.set_sample_pcm(1, bytes(512))
    song.set_sample_rate(1, 500)
    restored = load_song_from_bytes(song.to_bytes())
    assert restored.get_sample_duration(1) == pytest.approx(1.024)


def test_surround_and_return_to_center():
    song = DSMSong()
    assert song.decode_effect('8A4').name == 'surround'
    song.set_surround(0, 0, 0)
    song.set_surround(0, 0, 1, False)
    saved = load_song_from_bytes(song.to_bytes())
    assert saved.get_note_raw(0, 0, 0).effect == '8A4'
    assert saved.get_note_raw(0, 1, 0).effect == '840'
