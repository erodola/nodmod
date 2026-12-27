"""Interchange export checks using only the standard library."""
from array import array
from base64 import b64decode
from io import BytesIO
import json
import struct

import pytest

import nodmod as n


def test_dsym_pcm_width_survives_lazy_export():
    song = n.DSymSong()
    values = [31000, -30000] * 4
    song.set_sample_pcm(1, array('h', values))
    restored = n.load_song_from_bytes(song.to_bytes())
    sample = restored.get_sample(1)
    pending = vars(sample)['_pending']
    assert restored.to_dict()['samples'][0]['sample_width'] == 2
    assert vars(sample)['_pending'] is pending
    exported = restored.to_dict(include_waveforms=True)['samples'][0]
    assert b64decode(exported['pcm_base64'][0]) == struct.pack('<8h', *values)


def _number(stream):
    value = 0
    for _ in range(4):
        byte, = stream.read(1)
        value = (value << 7) + (byte & 127)
        if byte < 128:
            return value
    raise AssertionError('overlong variable-length quantity')


def _read_midi(payload):
    stream = BytesIO(payload)
    magic, size, kind, count, ppq = struct.unpack('>4sIHHH', stream.read(14))
    assert (magic, size, kind) == (b'MThd', 6, 1)
    changes, notes, ends = [], [], []

    def seconds(tick):
        at, total, tempo = 0, 0, 500000
        for start, new in changes:
            if start > tick:
                break
            total += (start - at) * tempo
            at, tempo = start, new
        return (total + (tick - at) * tempo) / (ppq * 1_000_000)

    for track in range(count):
        tag, length = struct.unpack('>4sI', stream.read(8))
        assert tag == b'MTrk'
        block = BytesIO(stream.read(length))
        tick = 0
        while True:
            tick += _number(block)
            status, = block.read(1)
            if status == 255:
                code, = block.read(1)
                data = block.read(_number(block))
                if code == 81:
                    assert track == 0 and len(data) == 3
                    changes.append((tick, int.from_bytes(data, 'big')))
                if code == 47:
                    assert not data and block.tell() == length
                    ends.append(seconds(tick))
                    break
            else:
                pitch, velocity = block.read(2)
                assert track and status >> 4 in (8, 9)
                assert pitch < 128 and velocity < 128
                notes.append((seconds(tick), status, pitch, velocity))
    assert not stream.read()
    return changes, notes, ends


@pytest.mark.parametrize('mode, count', [('by_channel', 3), ('by_instrument', 2)])
def test_tempo_map_and_notes(mode, count, tmp_path):
    song = n.ITSong()
    song.load_sample_from_raw(bytes(8363), 1)
    song.set_note(0, 0, 1, 1, 'C-5')
    song.set_tempo(0, 1, 2, 150)
    song.set_note(0, 1, 3, 1, 'C-5', 'SD2')
    song.set_effect(0, 2, 5, 'T11')
    data = song.to_midi(channel_mode=mode)
    changes, notes, ends = _read_midi(data)
    assert changes[:2] == [(0, 480000), (240, 400000)]
    assert len(changes) >= 3
    assert len(ends) == count
    assert ends == pytest.approx([song.get_duration()] * count, abs=0.001)
    events = list(song.iter_note_events())
    assert len(events) == 2
    for kind, field in ((9, 'start_seconds'), (8, 'end_seconds')):
        times = [t for t, status, pitch, _ in notes if status >> 4 == kind and pitch == 60]
        assert times == pytest.approx([getattr(e, field) for e in events], abs=0.001)
    target = tmp_path / 'test.mid'
    stream = BytesIO()
    for dest in (target, stream):
        song.save_midi(dest, channel_mode=mode)
    assert target.read_bytes() == stream.getvalue() == data


def test_midi_includes_med_jump_without_a_pattern_row():
    song = n.MEDSong()
    song.version = 2
    song.resize_pattern(0, 16)
    song.add_pattern(16)
    song.add_pattern(16)
    song.sequences[0].pattern_seq = [0, 1, 2]
    song.sequences[0].commands = [(1, 2, bytes([0, 2])), (2, 2, bytes(2))]
    loaded = n.load_song_from_bytes(song.to_bytes())
    assert loaded.get_song_duration() == pytest.approx(2.04)
    assert _read_midi(loaded.to_midi())[2] == pytest.approx([loaded.get_song_duration()])


def test_long_silence_and_invalid_arguments():
    song = n.ITSong()
    song.set_default_speed(255)
    song.set_sequence([0] * 13)
    assert _read_midi(song.to_midi(ppq=32767))[2] == pytest.approx([song.get_duration()])
    for ppq in (0, 32768):
        with pytest.raises(ValueError):
            song.to_midi(ppq=ppq)
    with pytest.raises(TypeError):
        song.to_midi(ppq=True)
    with pytest.raises(ValueError):
        song.to_midi(channel_mode='unknown')


def test_export_envelopes_waveforms_and_repeated_patterns():
    song = n.XMSong()
    inst = song.new_instrument('Test')
    song.load_sample_from_raw(inst, bytes(4), 2)
    song.set_sample_pcm(1, 1, array('h', [-1, 258]), right=array('h', [1, -258]))
    song.set_volume_envelope(1, [(0, 64), (12, 0)])
    song.add_pattern()
    song.set_sequence([1, 1])
    song.set_note(0, 0, 0, 1, 'C-5')
    data = song.to_dict(sequence_only=True, include_waveforms=True)
    assert data == json.loads(song.to_json(indent=2, sequence_only=True, include_waveforms=True))
    assert data['schema_version'] == 1
    assert data['pattern_seq'] == [1, 1]
    assert [p['pattern_idx'] for p in data['patterns']] == [1]
    assert len(data['patterns'][0]['cells']) == 1
    assert data['instruments'][0]['volume_envelope'][1] == {'frame': 12, 'value': 0}
    assert [b64decode(c) for c in data['samples'][0]['pcm_base64']] == [b'\xff\xff\x02\x01', b'\x01\x00\xfe\xfe']
    assert 'pcm_base64' not in song.to_dict()['samples'][0]
    assert len(song.to_dict(include_empty_cells=True)['patterns'][0]['cells']) == 64 * song.n_channels
    data['instruments'][0]['sample_map'][0] = 4
    assert song.get_instrument(1).sample_map[0] == 0


def test_empty_stereo_and_multiple_sections():
    song = n.S3MSong()
    song.get_sample(1).is_stereo = True
    assert song.to_dict(include_waveforms=True)['samples'][0]['pcm_base64'] == ['', '']
    med = n.MEDSong()
    med.version = 3
    med.add_pattern()
    med.set_sequence([0])
    med.add_sequence('B')
    med.select_sequence(1)
    med.set_sequence([1])
    med.select_sequence(0)
    med.sections = [0, 1]
    data = med.to_dict(sequence_only=True)
    assert [p['pattern_idx'] for p in data['patterns']] == [0, 1]
    assert data['sections'] == [0, 1] and data['current_sequence'] == 0


def test_dbm_rebuilding_a_pattern_stream_stays_sparse():
    song = n.DBMSong()
    song.set_note(0, 0, 0, 1, 'C-5')
    loaded = n.load_song_from_bytes(song.to_bytes())
    pattern = loaded.patterns[0]
    original = pattern._stored_cells()
    assert original is not None
    pattern.__dict__.pop('_dbm_raw', None)
    loaded.to_json()
    assert loaded.to_bytes() == song.to_bytes()
    assert pattern._stored_cells() is original
