"""Independent DSMI and Asylum controls for the two AMF layouts."""
from __future__ import annotations

import io
import struct
from array import array

import pytest

from nodmod import AMFSong, decode_effect, load_song_from_bytes, probe_bytes


def dsmi(version=14, *, notes=b'\x00\x80\x00\x00\x3c\x20\x01\x83\x04\x02\x81\x03',
         refs=(1, 2, 0, 0), mapping=(1, 1)):
    """Two logical tracks pointing at one physical track, then a short PCM block."""
    head = b'AMF' + bytes([version]) + b'Example\x00suffix'.ljust(32, b'\0')
    head += struct.pack('<BBH', 1, 1, len(mapping))
    if version >= 9:
        head += b'\x04' + bytes(32 if version >= 12 else 16)
    if version >= 13:
        head += bytes([125, 6])
    if version == 14:
        head += struct.pack('<H', 64)
    head += struct.pack('<4H', *refs)
    width = 'H' if version < 10 else 'I'
    sample = struct.pack('<B32s13sI' + width + 'HB' + width * 2, 1, b'Pulse', b'x.pcm', 1, 5, 8000, 58, 1, 5)
    track = (len(notes) // 3 + (version != 1)).to_bytes(3, 'little') + notes + b'\xff\xff\xff'
    return head + sample + struct.pack(f'<{len(mapping)}H', *mapping) + track + bytes([0, 1, 128, 132, 255])


def asylum():
    head = bytearray(294 + 64 * 37)
    head[:24] = b'ASYLUM Music Format V1.0'
    head[32:41] = bytes([6, 125, 1, 2, 3, 1, 0, 1, 0])
    struct.pack_into('<22sBBBIII', head, 294, b'Pulse', 0, 48, 0, 5, 1, 4)
    head[1500:1503] = b'pad'
    patterns = bytearray(4096)
    patterns[28:32] = bytes([48, 1, 0x0F, 4])
    patterns[2048:2052] = bytes([50, 1, 0x1B, 0x25])
    return bytes(head + patterns) + bytes([128, 255, 0, 32, 127])


@pytest.mark.parametrize('version', [1, *range(8, 15)])
def test_dsmi_layout_and_isolated_track_edits(version):
    raw = dsmi(version)
    probe = probe_bytes(raw, filename='wrong.xm')
    assert probe.supported and probe.detected_format == 'amf'
    assert probe.metadata['version'] == version
    song = load_song_from_bytes(raw)
    assert isinstance(song, AMFSong)
    assert (song.family, song.version, song.songname) == ('dsmi', version, 'Example')
    assert song.get_cell(0, 0, 0).period == song.get_cell(0, 0, 1).period == 'C-4'
    assert song.get_cell(0, 0, 0).volume == 32
    assert song.get_cell(0, 1, 0).volume == 4
    assert song.get_cell(0, 2, 0).effect == 'A03'
    assert song.get_duration() == pytest.approx((2 * 6 + 62 * 3) * .02)
    sample = song.get_sample(1)
    pending = vars(sample)['_pending']
    assert (sample.repeat_point, sample.repeat_len, sample.volume, sample.c2spd) == (1, 4, 58, 8000)
    assert song.to_bytes() == raw
    song.set_note(0, 0, 0, 1, 'F-4')
    assert song.get_note_raw(0, 0, 1).period == 'C-4'
    song.set_songname('Next')
    song.add_pattern()
    song.set_note(1, 1, 1, 1, 'G-4')
    changed = song.to_bytes()
    assert vars(sample)['_pending'] is pending
    assert list(sample.waveform) == [-128, -127, 0, 4, 127]
    restored = load_song_from_bytes(changed)
    assert restored.songname == 'Next' and restored.version == version
    assert restored.get_cell(0, 0, 0).period == 'F-4'
    assert restored.get_cell(0, 0, 1).period == 'C-4'
    assert restored.get_cell(1, 1, 1).period == 'G-4'
    assert restored.to_bytes() == changed


@pytest.mark.parametrize('version', [0, *range(2, 8), 15, 255])
def test_unrecognized_version_never_falls_through_to_a_newer_layout(version):
    data = b'AMF' + bytes([version]) + dsmi()[4:]
    result = probe_bytes(data, filename='song.amf')
    assert not result.supported and 'version' in ' '.join(result.errors)
    with pytest.raises(ValueError, match='version'):
        AMFSong(version=version)


@pytest.mark.parametrize('data', [
    b'ASYLUM Music Format V1.1' + bytes(4100), asylum()[:-1], dsmi()[:-1],
    dsmi()[:75] + b'\xff\xff' + dsmi()[77:], dsmi(mapping=(65535, 1)),
    dsmi()[:154] + b'\xff\xff\xff' + dsmi()[157:],
    dsmi()[:135] + b'\xff\xff\xff\xff' + dsmi()[139:],
])
def test_bad_header_pattern_track_and_pcm_extents(data):
    assert not probe_bytes(data, filename='invalid.amf').supported
    with pytest.raises((ValueError, NotImplementedError)):
        AMFSong().load(io.BytesIO(data))


def test_dsmi_effects_and_native_coordinates():
    song = AMFSong()
    song.set_n_channels(32)
    song.resize_pattern(0, 16)
    song.add_pattern(32)
    song.set_default_channel_panning(31, 255)
    song.set_panning(0, 31, 0, 255)
    song.set_volume(0, 31, 0, 50)
    song.set_volume_slide(0, 31, 1, -3)
    song.set_fine_volume_slide(0, 31, 2, 4)
    song.set_portamento(0, 31, 3, 7)
    song.set_portamento(0, 31, 4, -7)
    song.set_speed(0, 1, 0, 3)
    song.set_tempo(0, 2, 0, 100)
    song.set_pattern_break(0, 31, 5, 16)
    with pytest.raises(ValueError):
        song.set_vibrato(0, 1, 0, 1, 1)
    song.set_note(0, 1, 0, 1, 'C-4', '')
    song.set_note(1, 31, 16, 1, 'off')
    restored = load_song_from_bytes(song.to_bytes())
    assert restored.get_default_channel_panning(31) == 255
    assert restored.get_note_raw(0, 0, 31).volume == 50
    assert [restored.get_cell(0, r, 31).effect for r in range(6)] == [
        'X80', 'D03', 'D4F', 'F07', 'E07', 'C10']
    assert restored.get_cell(1, 16, 31).period == 'off'
    assert restored.get_bpm('T64') == 100
    assert restored.get_bpm('F64') is None
    assert AMFSong.get_ticks_per_row('A03') == 3 and restored.get_ticks_per_row('F03') is None
    assert restored.get_duration() == pytest.approx((6 + 16) * 3 * .025)


def test_matching_order_references_and_explicit_detach():
    song = load_song_from_bytes(dsmi())
    song.set_sequence([0, 0])
    shared = load_song_from_bytes(song.to_bytes())
    assert shared.pattern_seq == [0, 0]
    shared.detach_pattern(1)
    independent = load_song_from_bytes(shared.to_bytes())
    assert independent.pattern_seq == [0, 1]
    independent.clear_note(1, row=0, channel=0)
    assert independent.get_cell(1, 0, 1).period == independent.get_cell(0, 0, 0).period == 'C-4'
    assert not independent.get_cell(1, 0, 0).period


def test_missing_track_remains_silent_when_adding_data():
    raw = dsmi(refs=(1, 3, 0, 0))
    song = load_song_from_bytes(raw)
    assert song.load_warnings and not song.get_cell(0, 0, 1).period
    assert song.to_bytes() == raw
    song.set_note(0, 2, 0, 1, 'A-4')
    restored = load_song_from_bytes(song.to_bytes())
    assert not restored.get_cell(0, 0, 1).period
    assert restored.get_cell(0, 0, 2).period == 'A-4'


def test_asylum_order_and_effect_language():
    raw = asylum()
    result = probe_bytes(raw)
    assert result.supported and result.metadata['family'] == 'asylum'
    song = load_song_from_bytes(raw)
    assert (song.family, song.version, song.n_channels) == ('asylum', 1, 8)
    assert song.pattern_seq == [0, 1, 0] and song.restart_position == 1
    assert song.get_ticks_per_row('F04') == 4 and song.get_ticks_per_row('A04') is None
    assert song.get_bpm('F80') == 128
    assert song.get_cell(0, 0, 7).period == 'C-4'
    assert song.get_cell(1, 0, 0).effect == 'R25'
    assert decode_effect('R25', 'asylum').name == 'retrigger_volume_slide'
    assert song.to_bytes() == raw
    assert list(song.get_sample(1).waveform) == [-128, -1, 0, 32, 127]
    assert song.get_duration() == pytest.approx(3 * 64 * 4 * .02)
    assert next(song.iter_note_events()).midi_note == 60
    with pytest.raises(ValueError, match='title'):
        song.set_songname('No header field')
    with pytest.raises(ValueError, match='channels'):
        song.add_channel()
    with pytest.raises(ValueError):
        song.set_volume(0, 7, 0, 12)
    song.set_volume(1, 1, 10, 12)
    song.set_note(1, 2, 8, 1, 'A-4')
    saved = song.to_bytes()
    assert saved[1500:1503] == b'pad'
    restored = load_song_from_bytes(saved)
    assert restored.get_cell(1, 10, 1).effect == 'C0C'
    assert restored.get_cell(1, 8, 2).period == 'A-4'
    assert restored.to_bytes() == saved


@pytest.mark.parametrize('data', [dsmi(1), dsmi(14), asylum()])
def test_replace_pcm_and_reject_unrepresentable_samples(data):
    song = load_song_from_bytes(data)
    values = array('b', [-20, 0, 42, 44] * 16)
    song.set_sample_pcm(1, values)
    song.set_sample_loop(1, 4, 28)
    song.set_sample_rate(1, 16726)
    song.set_sample_name(1, 'Lead')
    restored = load_song_from_bytes(song.to_bytes())
    smp = restored.get_sample(1)
    assert (smp.name, smp.repeat_point, smp.repeat_len, smp.c2spd) == ('Lead', 4, 28, 16726)
    assert smp.waveform == values
    with pytest.raises(ValueError, match='8-bit'):
        song.set_sample_pcm(1, array('h', [1, 2]))
    if song.family == 'dsmi' and song.version < 10:
        with pytest.raises(ValueError, match='65535'):
            song.set_sample_pcm(1, bytes(65536))
    assert song.to_bytes() == restored.to_bytes()


def test_repeated_track_edits_reuse_private_storage():
    song = load_song_from_bytes(dsmi())
    sizes = set()
    for note in ['F-4', 'G-4', 'A-4', 'C-4'] * 3:
        song.set_note(0, 0, 0, 1, note)
        data = song.to_bytes()
        sizes.add(len(data))
        song = load_song_from_bytes(data)
        assert song.get_cell(0, 0, 0).period == note
        assert song.get_cell(0, 0, 1).period == 'C-4'
        assert song.to_bytes() == data
    assert len(sizes) == 1


def test_unknown_commands_survive_edits_in_the_same_row():
    opaque = bytes([0, 0xA8, 0xC1])
    raw = dsmi(notes=b'\x00\x80\x00\x00\x3c\x20' + opaque, refs=(1, 0, 0, 0), mapping=(1,))
    song = load_song_from_bytes(raw)
    song.set_note(0, 0, 0, 1, 'E-4')
    assert song.to_bytes() == raw.replace(b'\x00\x3c\x20', b'\x00\x40\x20')


def test_probe_counts_distinct_dsmi_patterns():
    song = AMFSong()
    song.set_sequence([0, 0])
    assert probe_bytes(song.to_bytes()).metadata['n_patterns'] == 1
    song.detach_pattern(1)
    assert probe_bytes(song.to_bytes()).metadata['n_patterns'] == 2


def test_asylum_import_rate_and_short_loop_limits():
    song = AMFSong(family='asylum')
    song.load_sample_from_raw(bytes(32), 1, c2spd=11025)
    restored = load_song_from_bytes(song.to_bytes())
    assert song.get_sample_rate(1) == restored.get_sample_rate(1)
    song.set_sample_loop(1, 0, 3)
    for length in (1, 2):
        with pytest.raises(ValueError, match='loop'):
            song.set_sample_loop(1, 0, length)
    assert song.get_sample(1).repeat_len == 3


def test_dsmi_resource_limit_counts_stored_patterns_not_repeated_orders():
    song = AMFSong()
    song.set_n_channels(32)
    song.resize_pattern(0, 256)
    song.set_sequence([0] * 123)
    data = song.to_bytes()
    assert probe_bytes(data).supported
    assert load_song_from_bytes(data).pattern_seq == [0] * 123
    song.set_sequence([0])
    for _ in range(122):
        song.add_pattern(256)
    with pytest.raises(ValueError, match='dimensions'):
        song.to_bytes()


@pytest.mark.parametrize('source, destination', [({}, {'family': 'asylum'}), ({'version': 9}, {}), ({}, {'version': 9})])
def test_sample_copy_uses_destination_header_layout(source, destination):
    song = AMFSong(**source)
    target = AMFSong(**destination)
    song.set_sample_pcm(1, bytes(400))
    song.set_sample_loop(1, 10, 9)
    song.set_sample_rate(1, 16726)
    target.copy_sample_from(load_song_from_bytes(song.to_bytes()), 1, 1)
    sample = load_song_from_bytes(target.to_bytes()).get_sample(1)
    assert (sample.repeat_point, sample.repeat_len, sample.c2spd) == (10, 9, 16726)


def test_unmodeled_effects_never_block_a_save_after_loading():
    raw = bytearray(asylum())
    raw[2664] = 16
    with pytest.raises(ValueError, match='Invalid Asylum cell'):
        AMFSong().load(io.BytesIO(raw))
    raw = dsmi(notes=b'\x00\x92\x10')
    assert load_song_from_bytes(raw).to_bytes() == raw


@pytest.mark.parametrize('family, slide, repeat, level, end', [
    ('dsmi', 'D02', 'D00', 20, .34),
    ('asylum', 'A02', 'A00', 20, .34),
    ('dsmi', 'DF2', 'D00', 4, .24),
    ('asylum', 'EB2', 'A00', 4, 7.68),
])
def test_volume_slide_memory(family, slide, repeat, level, end):
    song = AMFSong(family=family)
    song.load_sample_from_raw(bytes([160, 48] * 16), 1)
    song.set_sample_loop(1, 0, 32)
    song.set_sample_volume(1, level)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_effect(0, 0, 1, slide)
    song.set_effect(0, 0, 2, repeat)
    event = next(load_song_from_bytes(song.to_bytes()).iter_note_events())
    assert event.end_sec == pytest.approx(end)


def test_asylum_restart_follows_extracted_orders():
    song = AMFSong(family='asylum')
    song.add_pattern()
    song.add_pattern()
    song.restart_position = 2
    extracted = song.extract_subsong(1)
    assert load_song_from_bytes(extracted.to_bytes()).get_restart_position() == 1


def test_pattern_copy_rejects_reinterpreting_commands_across_amf_families():
    song = AMFSong()
    song.set_speed(0, 0, 0, 3)
    target = AMFSong(family='asylum')
    with pytest.raises(TypeError, match='family'):
        target.copy_pattern_from(song, 0)
    assert target.pattern_seq == [0]


def test_copy_loaded_dsmi_pattern_preserves_opaque_source_records():
    opaque = bytes([0, 0xA8, 0xC1])
    source = load_song_from_bytes(dsmi(notes=b'\x00\x80\x00\x00\x3c\x20' + opaque))
    target = load_song_from_bytes(dsmi())
    target.copy_pattern_from(source, 0)
    data = target.to_bytes()
    assert opaque in data
    restored = load_song_from_bytes(data)
    assert restored.get_cell(0, 2, 0).effect == 'A03'
    assert restored.get_cell(1, 2, 0).effect == ''
    assert restored.to_bytes() == data


def test_dsmi_one_frame_loop_at_start():
    song = AMFSong()
    song.set_sample_pcm(1, bytes(4))
    song.set_sample_loop(1, 0, 1)
    song.validate_samples()
    assert load_song_from_bytes(song.to_bytes()).get_sample(1).repeat_len == 1


@pytest.mark.parametrize('family,offset', [('dsmi', 73), ('asylum', 33)])
def test_invalid_header_tempo_is_rejected_at_probe(family, offset):
    data = bytearray(AMFSong(family=family).to_bytes())
    data[offset] = 20
    assert not probe_bytes(data).supported


def test_sample_copy_checks_layout_limits_before_assignment():
    song = AMFSong()
    song.set_sample_pcm(1, bytes(65536))
    song.set_sample_name(1, 'A' * 31)
    for dest in (AMFSong(family='asylum'), AMFSong(version=8)):
        before = dest.to_bytes()
        with pytest.raises(ValueError):
            dest.copy_sample_from(song, 1)
        assert dest.to_bytes() == before


def test_sample_copy_rejects_unrepresentable_loops_and_rates_before_assignment():
    asylum = AMFSong(family='asylum')
    asylum.set_sample_pcm(1, bytes(4))
    data = bytearray(asylum.to_bytes())
    data[294 + 24] = 36  # Three octaves above the base rate.
    high = load_song_from_bytes(data)
    dsmi = AMFSong()
    dsmi.set_sample_pcm(1, bytes(4))
    dsmi.set_sample_loop(1, 0, 1)
    for source, dest, field in ((high, dsmi, 'rate'), (dsmi, asylum, 'loop')):
        before = dest.to_bytes()
        with pytest.raises(ValueError, match=field):
            dest.copy_sample_from(source, 1, 1)
        assert dest.to_bytes() == before


def test_shortened_asylum_sequence_resets_a_removed_restart():
    song = AMFSong(family='asylum')
    song.add_pattern()
    song.set_restart_position(1)
    song.set_sequence([0])
    assert load_song_from_bytes(song.to_bytes()).get_restart_position() == 0
