"""Independent, synthetic Graoumf tables and chunk layouts."""
import copy
import gzip
import io
import pickle
import struct

import pytest

from nodmod import GTKSong, GT2Song, GT2Envelope, Sample, load_song_from_bytes, probe_bytes


def _gtk(version, channels=4):
    pcm = bytes(range(16))
    header = b'GTK' + bytes([version]) + bytes(192) + struct.pack('>5H', 1, 8, channels, 1, 0)
    prefix = bytes(28 if version < 3 else 44)
    descriptor = prefix + struct.pack('>2H3I2H', 1, 8363, len(pcm), 0, 2, 255, 0)
    width = 4 if version < 4 else 5
    first = bytes((48, 1, 0x4C, 0x23, 81))[:width]
    return header + descriptor + bytes(512) + first.ljust(width * 8 * channels, b'\0') + pcm


def _chunk(tag, body):
    return tag + struct.pack('>I', len(body) + 8) + body


def _gt2(version, channels=4):
    header = bytes(192) + struct.pack('>BBH', 1, 1, 2000) + bytes(24)
    if version < 6:
        header += struct.pack('>4H', 6, 125, 1280, channels) + b'\x08\x00' * channels
    data = bytes((48, 1, 0xA8, 6, 0)).ljust(8 * channels * 5, b'\0')
    instrument = struct.pack('>H', 1) + bytes(30) + struct.pack('>2H', 256, 65535) + bytes(16) + b'\x02\x00' * 128
    pcm = struct.pack(('<' if version >= 6 else '>') + '8h', 1, -2, 3, -4, 5, -6, 7, -8)
    prefix = struct.pack('>H', 2) + bytes(28)
    if version >= 6:
        desc = struct.pack('>12H4I2HI', 0, 16, 1, 2, 65535, 256, 0, 3, 48, 0, 0, 65535, 8000, 4, 1, 3, 0, 512, 86)
        sample = _chunk(b'SAM2', prefix + desc + pcm)
    else:
        desc = struct.pack('>4H3I3H', 3, 65535, 16, 8000, len(pcm), 4, 12, 256, 0, 0)
        sample = _chunk(b'SAMP', prefix + desc + pcm)
    return b''.join((
        _chunk(b'GT2' + bytes([version]), header),
        _chunk(b'SONG', struct.pack('>3H', 1, 0, 0)),
        _chunk(b'PATS', struct.pack('>2H', channels, 1)),
        _chunk(b'PATD', bytes(18) + struct.pack('>3H', int(version >= 6), 8, channels) + data),
        _chunk(b'ORCH', b'\0\1'), _chunk(b'INST', instrument), sample,
    ))


@pytest.mark.parametrize('version', range(1, 5))
def test_gtk_tables_and_precision(version):
    raw = _gtk(version)
    song = load_song_from_bytes(raw)
    assert isinstance(song, GTKSong) and song.version == version
    assert song.get_note_raw(0, 0, 0).effect == 'XC2'
    assert song.get_note_raw(0, 0, 0).volume == (20 if version == 4 else -1)
    assert song.get_sample(1).repeat_len == 0
    assert song.to_bytes() == raw
    song.set_note(0, 0, 0, 1, 'D-4')
    assert song.to_bytes() == raw.replace(b'\x30\x01\x4c\x23', b'\x32\x01\x4c\x23')
    if version < 4:
        with pytest.raises(ValueError, match='volume column'):
            song.set_volume_column(0, 0, 0, 'volume', 22)
    song.set_volume(0, 0, 2, 22)
    saved = load_song_from_bytes(song.to_bytes())
    assert saved.get_note_raw(0, 2, 0).effect == 'W16'
    assert list(saved.get_sample_pcm(1)) == list(range(16))


@pytest.mark.parametrize('version', [1, 2, 3, 4, 6, 7, 8, 9])
def test_gt2_layouts_stereo_lazy_and_sparse_banks(version):
    raw = _gt2(version)
    song = load_song_from_bytes(raw)
    assert isinstance(song, GT2Song) and song.version == version
    assert song.get_used_samples() == [2] and song.get_used_instruments() == [1]
    assert song.to_bytes() == raw
    sample = song.get_sample(2)
    assert '_pending' in vars(sample)
    assert (sample.repeat_point, sample.repeat_len, sample.loop_type) == (1, 3, Sample.LOOP_PINGPONG)
    assert list(song.get_sample_pcm(2, right=True)) == [-2, -4, -6, -8]
    assert list(song.get_sample_pcm(2)) == [1, 3, 5, 7]
    assert song.to_bytes() == raw
    sample.waveform_right[0] = 100
    song.get_instrument(1).keyboard[48] = (2, 2)
    saved = load_song_from_bytes(song.to_bytes())
    assert next(saved.iter_note_events()).midi_note == 62
    assert list(saved.get_sample_pcm(2, right=True)) == [100, -4, -6, -8]
    assert saved.to_bytes() == song.to_bytes()


@pytest.mark.parametrize('build', [_gtk, _gt2])
def test_graoumf_channel_boundary_and_copy(build):
    raw = build(4, channels=32)
    result = probe_bytes(raw)
    assert result.supported and result.metadata['n_channels'] == 32
    song = load_song_from_bytes(raw)
    with pytest.raises(ValueError):
        song.add_channel()
    for other in (copy.copy(song), copy.deepcopy(song), pickle.loads(pickle.dumps(song))):
        other.add_pattern()
        other.set_note(1, 31, 7, 1, 'D-4')
        other.get_sample(other.get_used_samples()[0]).waveform[0] = 19
        saved = load_song_from_bytes(other.to_bytes())
        assert saved.get_note_raw(1, 7, 31).period == 'D-4'
        assert saved.get_note_raw(0, 0, 0).period == 'C-4'
        assert not saved.get_note_raw(0, 7, 31).period
        assert song.to_bytes() == raw


def test_gt2_chunk_extensions_and_tail():
    extra = (_chunk(b'XCOM', b'comment') + _chunk(b'MIXP', bytes(12)) + _chunk(b'PFXS', b'\0\0\0\1')
             + _chunk(b'EXTN', b'opaque') + _chunk(b'ENDC', bytes(4)) + b'extension data')
    raw = _gt2(8) + extra
    song = load_song_from_bytes(raw)
    assert song.to_bytes() == raw
    song.set_songname('Update')
    song.set_default_tempo(142)
    saved = load_song_from_bytes(song.to_bytes())
    assert saved.songname == 'Update' and saved.default_tempo == 142
    assert extra[:-26] in saved.to_bytes() and saved.to_bytes().endswith(extra[-26:])
    assert saved.to_bytes() == song.to_bytes()


@pytest.mark.parametrize('bank,field,tag', [('volume_envelopes', 'volume_envelope', b'VENV'),
                                             ('pitch_envelopes', 'tone_envelope', b'TENV'),
                                             ('panning_envelopes', 'panning_envelope', b'PENV')])
def test_gt2_envelope_programs(bank, field, tag):
    envelope = _chunk(tag, struct.pack('>H20sH', 3, b'Test', 3) + b'\x02\x00\x02\x00')
    raw = _gt2(4) + envelope
    song = load_song_from_bytes(raw)
    assert song.to_bytes() == raw
    assert getattr(song, bank)[3] == GT2Envelope('Test', 3, b'\x02\x00\x02\x00')
    getattr(song, bank)[3].name = 'Edited'
    setattr(song.get_instrument(1), field, 3)
    saved = load_song_from_bytes(song.to_bytes())
    assert getattr(saved, bank)[3].name == 'Edited'
    assert getattr(saved.get_instrument(1), field) == 3


def test_gt2_inline_envelope_timing():
    raw = _gt2(8)
    pos = raw.index(b'INST')
    h = bytearray(raw[pos:pos + 316] + bytes(1512))
    struct.pack_into('>I', h, 4, len(h))
    struct.pack_into('>H', h, 44, 1)
    struct.pack_into('>H', h, 58, 2)
    struct.pack_into('>H', h, 418, 2)
    struct.pack_into('>4H', h, 444, 5, 4096, 65535, 0)
    data = raw[:pos] + h + raw[pos + 316:]
    song = load_song_from_bytes(data)
    assert song.to_bytes() == data
    assert song.get_instrument(1).volume_points == [(0, 4096), (5, 0)]
    evt = next(song.iter_note_events())
    assert evt.end_sec == pytest.approx(0.1)
    song.get_instrument(1).volume_points = [(0, 4096), (10, 0)]
    saved = load_song_from_bytes(song.to_bytes())
    assert next(saved.iter_note_events()).end_sec == pytest.approx(0.2)


def test_gt2_volume_slide_uses_gain_at_mapped_sample_slot():
    song = load_song_from_bytes(_gt2(4))
    song.get_sample(2).volume = 16
    song.get_instrument(1).volume = 256
    song.new_instrument('Gain', sample_idx=2)
    song.get_instrument(2).volume = 128
    for row in range(1, 5):
        song.set_volume_slide(0, 0, row, -2)
    event = next(song.iter_note_events())
    assert event.volume == 32
    assert event.end_sec == pytest.approx(0.50)
    song.compact()
    saved = load_song_from_bytes(song.to_bytes())
    assert next(saved.iter_note_events()) == event
    saved.remove_unused_instruments()
    saved.remove_unused_samples()
    moved = next(load_song_from_bytes(saved.to_bytes()).iter_note_events())
    assert moved.sample_idx == 1 and moved.volume == 32 and moved.end_sec == event.end_sec


@pytest.mark.parametrize('build', [_gtk, _gt2])
def test_graoumf_bounds(build):
    raw = build(4)
    for check in (probe_bytes, load_song_from_bytes):
        with pytest.raises(ValueError):
            check(raw, max_input_bytes=len(raw) - 1)
        with pytest.raises(ValueError):
            check(gzip.compress(raw), max_decompressed_bytes=len(raw) - 1)
    with pytest.raises(RuntimeError, match='max_steps'):
        list(load_song_from_bytes(raw).iter_playback_rows(max_steps=1))
    song = load_song_from_bytes(raw)
    for bad in (raw[:-1], raw[:3] + b'\x05' + raw[4:], build(4, 33)):
        assert not probe_bytes(bad).supported
        with pytest.raises(ValueError):
            song.load(io.BytesIO(bad))
        assert song.to_bytes() == raw


def test_gt2_invalid_chunks():
    raw = _gt2(8)
    pos = raw.index(b'SAM2')
    for bad in (raw + b'EXTN' + bytes(4), raw + b'EXTN\xff\xff\xff\xff', raw + raw[pos:],
                raw[:pos + 66] + b'\xff' * 4 + raw[pos + 70:], raw[:pos + 82] + bytes(4) + raw[pos + 86:]):
        assert not probe_bytes(bad).supported
        with pytest.raises(ValueError):
            GT2Song().load(io.BytesIO(bad))
    assert not probe_bytes(b'+SNT' + bytes(128), filename='other.gtk').supported


def test_gt2_sample_from_gtk_uses_chunk_header():
    source = load_song_from_bytes(_gtk(4))
    target = GT2Song()
    target.set_sample(1, source.get_sample(1))
    saved = load_song_from_bytes(target.to_bytes())
    assert list(saved.get_sample_pcm(1)) == list(range(16))


def test_gt2_replace_stereo_by_mono_same_frame_width():
    from array import array
    song = GT2Song()
    song.set_sample_pcm(1, array('b', [44, -44] * 50))
    sample = song.get_sample(1)
    sample.is_stereo = True
    sample.waveform_right = array('b', [11, -11] * 50)
    restored = load_song_from_bytes(song.to_bytes())
    restored.set_sample_pcm(1, array('h', [567, -567] * 50))
    mono = load_song_from_bytes(restored.to_bytes()).get_sample(1)
    assert not mono.is_stereo and mono.is_16bit and len(mono.waveform) == 100


@pytest.mark.parametrize('tag', [b'PAFX', b'PAIN', b'PAMI'])
def test_gt2_duplicate_pattern_extension(tag):
    data = _gt2(8) + _chunk(tag, bytes(8)) + _chunk(tag, bytes(9))
    assert not probe_bytes(data).supported
    with pytest.raises(ValueError, match='duplicate'):
        GT2Song().load(io.BytesIO(data))
    with pytest.raises(NotImplementedError, match='duplicate'):
        load_song_from_bytes(data)


@pytest.mark.parametrize('version,header,length', [(4, 64, 46), (8, 86, 66)])
def test_gt2_empty_stereo(version, header, length):
    data = bytearray(_gt2(version)[:-16])
    start = len(data) - header
    struct.pack_into('>I', data, start + 4, header)
    struct.pack_into('>I', data, start + length, 0)
    assert load_song_from_bytes(data).to_bytes() == data


@pytest.mark.parametrize('speed', [0, 256, 65535])
@pytest.mark.parametrize('version', [4, 8])
def test_gt2_invalid_speed(speed, version):
    data = bytearray(_gt2(version))
    song = load_song_from_bytes(data)
    if version == 4:
        struct.pack_into('>H', data, 228, speed)
    else:
        data.extend(_chunk(b'TCN2', struct.pack('>6H', 0, 125, 0, speed, 4, 4)))
    assert not probe_bytes(data).supported
    with pytest.raises(ValueError):
        GT2Song().load(io.BytesIO(data))
    with pytest.raises(NotImplementedError, match='initial speed'):
        load_song_from_bytes(data)
    song.initial_speed = speed
    with pytest.raises(ValueError, match='initial speed'):
        song.to_bytes()


@pytest.mark.parametrize('version', [4, 8])
def test_gt2_channel_settings_without_volume_chunk(version):
    song = load_song_from_bytes(_gt2(version))
    song.channel_volumes[1] = 1234
    assert load_song_from_bytes(song.to_bytes()).channel_volumes == song.channel_volumes
    song.channel_panning[1] = 345
    if version == 4:
        assert load_song_from_bytes(song.to_bytes()).channel_panning == song.channel_panning
    else:
        with pytest.raises(ValueError, match='panning'):
            song.to_bytes()


@pytest.mark.parametrize('version', range(1, 5))
def test_gtk_scale_volume_shared_sample(version):
    song = load_song_from_bytes(_gtk(version))
    song.set_note(0, 1, 1, 1, 'C-4')
    assert not song.scale_volume(0.5, channel=1)
    saved = load_song_from_bytes(song.to_bytes())
    cell = saved.get_note_raw(0, 1, 1)
    assert (cell.effect, cell.volume) == (('W20', -1) if version < 4 else ('', 32))
    assert saved.get_sample(1).volume == 64


def test_gtk_scale_volume_effect():
    song = load_song_from_bytes(_gtk(4))
    song.set_note(0, 1, 1, 1, 'C-4')
    song.set_volume(0, 1, 1, 42)
    assert not song.scale_volume(0.5, sample=1)
    saved = load_song_from_bytes(song.to_bytes())
    assert saved.get_note_raw(0, 1, 1).effect == 'W15'
    assert [ev.volume for ev in saved.iter_note_events() if ev.channel == 1] == [21]


def test_gt2_scale_volume_mapped_sample():
    song = load_song_from_bytes(_gt2(4))
    song.new_instrument('Gain', sample_idx=2)
    song.get_instrument(2).volume = 128
    song.set_note(0, 1, 0, 1, 'C-4')
    assert not song.scale_volume(0.5, channel=0)
    saved = load_song_from_bytes(song.to_bytes())
    assert {ev.channel: ev.volume for ev in saved.iter_note_events()} == {0: 16, 1: 32}
    assert not saved.scale_volume(0.5, sample=2)
    assert saved.get_sample(2).volume == 32
    assert saved.get_note_raw(0, 0, 0).volume == 16


@pytest.mark.parametrize('version', [4, 8])
@pytest.mark.parametrize('tempo', [0, 31, 256, 65535])
def test_gt2_invalid_tempo(tempo, version):
    data = bytearray(_gt2(version))
    song = load_song_from_bytes(data)
    if version == 4:
        struct.pack_into('>H', data, 230, tempo)
    else:
        data.extend(_chunk(b'TCN2', struct.pack('>6H', 0, tempo, 0, 6, 4, 4)))
    assert not probe_bytes(data).supported
    with pytest.raises(ValueError):
        GT2Song().load(io.BytesIO(data))
    with pytest.raises(NotImplementedError, match='initial tempo'):
        load_song_from_bytes(data)
    song.initial_tempo = tempo
    with pytest.raises(ValueError):
        song.to_bytes()


def test_gt2_partial_channel_tables_preserve_padding_and_accept_edits():
    header = bytearray(_gt2(4))
    struct.pack_into('>H', header, 234, 1)
    raw = bytes(header) + _chunk(b'TVOL', struct.pack('>2H', 1, 2000) + b'extension')
    song = load_song_from_bytes(raw)
    assert song.to_bytes() == raw
    assert song.channel_volumes == [2000, 4096, 4096, 4096]
    song.channel_volumes[1] = 1000
    song.channel_panning[2] = 4000
    data = song.to_bytes()
    restored = load_song_from_bytes(data)
    assert restored.channel_volumes == song.channel_volumes
    assert restored.channel_panning == song.channel_panning
    assert data.endswith(b'extension') and restored.to_bytes() == data


def test_gt2_scale_channel_with_missing_gain_slot():
    song = load_song_from_bytes(_gt2(4))
    assert not song.scale_volume(0.5, channel=0)
    saved = load_song_from_bytes(song.to_bytes())
    assert next(saved.iter_note_events()).volume == 32
    assert saved.get_sample(2).volume == 64


def test_gt2_check_chunk_budget_after_channel_edit():
    data = _gt2(4) + _chunk(b'XYZ!', b'') * (4096 - 7)
    song = load_song_from_bytes(data)
    assert song.to_bytes() == data
    song.channel_volumes[1] = 1000
    with pytest.raises(ValueError, match='Too many GT2 chunks'):
        song.to_bytes()


def test_gt2_replace_between_loaded_stereo_and_mono_slots():
    song = load_song_from_bytes(_gt2(4))
    song.set_sample_pcm(1, bytes([1] * 32))
    song.replace_sample(1, song.get_sample(2), keep_loop=False)
    assert song.get_sample_pcm(1, right=True) == song.get_sample_pcm(2, right=True)
    song.set_sample_pcm(1, bytes([2] * 32))
    song.replace_sample(2, song.get_sample(1))
    restored = load_song_from_bytes(song.to_bytes())
    assert not restored.get_sample(2).is_stereo
    assert restored.get_sample_pcm(2) == song.get_sample_pcm(1)


def test_gt2_replace_into_blank_slot_retains_loop_type():
    song = GT2Song()
    song.set_sample_pcm(2, bytes([1] * 32))
    song.set_sample_loop(2, 1, 16, 'pingpong')
    song.replace_sample(1, song.get_sample(2), keep_loop=False)
    assert song.get_sample_loop_type(1) == 'pingpong'
    assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == 'pingpong'


@pytest.mark.parametrize('cls', [GTKSong, GT2Song])
def test_graoumf_clipped_loop_must_clear_legacy_sentinel(cls):
    song = cls()
    song.set_sample_pcm(1, bytes([32] * 16))
    song.set_sample_loop(1, 0, 8)
    song.set_sample_pcm(1, bytes([32, 64]))
    assert song.get_sample_loop_type(1) == 'none'
    assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == 'none'
    with pytest.raises(ValueError, match='byte two'):
        song.set_sample_loop(1, 0, 2)
    assert song.get_sample_loop_type(1) == 'none'


@pytest.mark.parametrize('cls', [GTKSong, GT2Song])
def test_graoumf_channel_limit_message(cls):
    song = cls()
    song.set_n_channels(32)
    with pytest.raises(ValueError, match='32 channels'):
        song.add_channel()
