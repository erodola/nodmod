"""DigiBooster Pro modules (#58): load, edit, save and time them."""
from __future__ import annotations

import array
import struct
import warnings

import pytest

from nodmod import (DBMEnvelope, DBMInstrument, DBMNote, DBMSample, DBMSequence, DBMSong, decode_effect,
                    detect_format, format_named_effect, load_song, probe_file)
from nodmod.dbmsong import dbm_header_problem


def _chunk(tag: bytes, payload: bytes, length: int | None = None) -> bytes:
    return tag + struct.pack('>I', len(payload) if length is None else length) + payload


def _cell(channel: int, note: int | None = None, inst: int = 0, effect=(0, 0), effect2=(0, 0)) -> bytes:
    """One stored cell: channel (1-based), flags, then the values the flags name."""
    flags, body = 0, b''
    if note is not None:
        flags, body = 0x01, bytes([note])
    if inst:
        flags, body = flags | 0x02, body + bytes([inst])
    for (command, param), bits in ((effect, (0x04, 0x08)), (effect2, (0x10, 0x20))):
        if command:
            flags, body = flags | bits[0], body + bytes([command])
        if param:
            flags, body = flags | bits[1], body + bytes([param])
    return bytes([channel, flags]) + body


def _pattern(rows: dict[int, list[bytes]], n_rows: int = 64) -> bytes:
    body = b''.join(b''.join(rows.get(row, [])) + b'\x00' for row in range(n_rows))
    return struct.pack('>HI', n_rows, len(body)) + body


def _instrument(name: bytes = b'inst', ref: int = 1, volume: int = 64, rate: int = 8363, loop=(0, 0),
                panning: int = 0, flags: int = 0) -> bytes:
    return name.ljust(30, b'\x00') + struct.pack('>HHIIIhH', ref, volume, rate, *loop, panning, flags)


def _envelope(inst: int, points, flags: int = 1, sustain: int = 0, loop=(0, 0), sustain2: int = 0,
              signed: bool = False) -> bytes:
    values = [v for point in points for v in point] + [0] * (64 - 2 * len(points))
    return struct.pack('>HBBBBBB', inst, flags, len(points) - 1, sustain, *loop, sustain2) + \
        struct.pack('>' + ''.join('Hh'[signed] if i % 2 else 'H' for i in range(64)), *values)


def _bank_entry(pcm: bytes, width: int, frames: int | None = None) -> bytes:
    flags = {1: 1, 2: 2, 4: 4}[width]
    return struct.pack('>2I', flags, len(pcm) // width if frames is None else frames) + pcm


def _songs(*songs) -> bytes:
    return b''.join(name.ljust(44, b'\x00') + struct.pack(f'>H{len(orders)}H', len(orders), *orders)
                    for name, orders in songs)


def _module(*, version: bytes = b'\x02\x21', name: bytes = b'dbm song', channels: int = 4, songs=None,
            instruments=(), patterns=(), bank=(), extra=(), info=None, n_instruments=None) -> bytes:
    songs = songs or [(b'main', [0])]
    n_inst = len(instruments) if n_instruments is None else n_instruments
    info = info or struct.pack('>5H', n_inst, len(bank), len(songs), len(patterns), channels)
    out = b'DBM0' + version + b'\x00\x00'
    out += _chunk(b'NAME', name.ljust(44, b'\x00')) + _chunk(b'INFO', info)
    out += _chunk(b'SONG', _songs(*songs)) + _chunk(b'INST', b''.join(instruments))
    for tag, payload in extra:
        if tag in (b'VENV', b'PENV'):
            out += _chunk(tag, payload)
    out += _chunk(b'PATT', b''.join(patterns)) + _chunk(b'SMPL', b''.join(bank))
    for tag, payload in extra:
        if tag not in (b'VENV', b'PENV'):
            out += _chunk(tag, payload)
    return out


def _load(tmp_path, data: bytes, name: str = 'a.dbm') -> DBMSong:
    path = tmp_path / name
    path.write_bytes(data)
    return load_song(str(path))


def _resave(tmp_path, song: DBMSong) -> bytes:
    path = tmp_path / 'saved.dbm'
    song.save(str(path))
    return path.read_bytes()


def _rich_module() -> bytes:
    """Three instruments (two share stored sample 1), 8-, 16- and 32-bit data, an unused entry, envelopes,
    two songs, echo settings and an unknown chunk."""
    pattern = _pattern({0: [_cell(1, 0x40, 1, (0xF, 0x03), (0xC, 0x20)), _cell(2, 0x1F)],
                        4: [_cell(3, 0x42, 2, (0xE, 0x62))], 8: [_cell(4, 0x47, 3, (0, 0), (0x1F, 0x01))]})
    instruments = [_instrument(b'one', 1, loop=(2, 4), flags=1, panning=-20),
                   _instrument(b'two', 1, volume=40, rate=16726),
                   _instrument(b'three', 2, loop=(0, 8), flags=2),
                   _instrument(b'four', 3)]
    bank = [_bank_entry(bytes(range(16)), 1), _bank_entry(bytes(range(32)), 2),
            _bank_entry(bytes(range(64)), 4), _bank_entry(b'\x05' * 4, 1)]
    venv = struct.pack('>H', 2) + _envelope(1, [(0, 64), (8, 32), (16, 0)], flags=3, sustain=1) + \
        _envelope(3, [(0, 10), (4, 64)], flags=5, loop=(0, 1))
    penv = struct.pack('>H', 1) + _envelope(2, [(0, 32), (10, 0)])
    dspe = struct.pack('>H', 4) + bytes([0, 1, 0, 1]) + bytes(range(8))
    return _module(songs=[(b'main', [0, 0xFFFE, 1]), (b'b side', [1, 0xFFFF, 0])],
                   instruments=instruments, patterns=[pattern, _pattern({}, 16)], bank=bank,
                   extra=[(b'VENV', venv), (b'PENV', penv), (b'DSPE', dspe), (b'XTRA', b'kept as is')])


# Loading and saving -----------------------------------------------------------------------

def test_detect_probe_and_load(tmp_path) -> None:
    data = _rich_module()
    path = tmp_path / 'song.bin'
    path.write_bytes(data)
    assert detect_format(str(path)) == 'dbm'
    probe = probe_file(str(path))
    assert probe.supported and probe.loader == 'DBMSong'
    assert probe.metadata == {'version': '2.21', 'songname': 'dbm song', 'n_channels': 4, 'n_patterns': 2,
                              'n_orders': 2, 'n_instruments': 4, 'n_samples': 4, 'n_subsongs': 2}
    song = load_song(str(path))
    assert isinstance(song, DBMSong) and song.load_warnings == []
    assert song.songname == 'dbm song' and song.n_channels == 4 and song.version == 0x221
    assert [inst.name for inst in song.instruments] == ['one', 'two', 'three', 'four']
    cell = song.get_note_raw(0, 0, 0)
    assert isinstance(cell, DBMNote) and (cell.period, cell.instrument_idx, cell.effect, cell.effect2) == \
        ('C-5', 1, 'F03', 'C20')
    assert song.get_note_raw(0, 0, 1).period == 'off'
    assert song.get_note_raw(0, 8, 3).effect2 == 'V01' and song.get_note_raw(0, 8, 3).period == 'G-5'
    assert song.pattern_seq == [0, 1] and song.sequences[1].pattern_seq == [1]
    assert song.sequences[0].order_list_raw == [0, 0xFFFE, 1]


def test_an_unchanged_file_saves_byte_for_byte(tmp_path) -> None:
    data = _rich_module()
    song = _load(tmp_path, data)
    assert _resave(tmp_path, song) == data
    song.get_sample_pcm(3)                       # decoding the data changes nothing
    assert _resave(tmp_path, song) == data


def test_a_new_song_round_trips(tmp_path) -> None:
    song = DBMSong()
    inst = song.load_sample_from_raw([0.0, 0.5, -0.5, 0.25] * 8, 2, name='lead')
    song.set_note(0, 0, 0, inst, 'C-5', 'F03', 'C20')
    song.set_note(0, 1, 2, inst, 'off')
    song.set_sample_loop(inst, 4, 8, 'pingpong')
    song.set_volume_envelope(inst, [(0, 64), (10, 32), (20, 0)], sustain=1, loop=(0, 1))
    song.set_panning_envelope(inst, [(0, 32), (10, 0)])
    song.add_sequence('second')
    first = _resave(tmp_path, song)
    back = load_song(str(tmp_path / 'saved.dbm'))
    assert back.diff(song) == []
    assert _resave(tmp_path, back) == first
    assert back.get_instrument(inst).volume_envelope.sustain_point == 1


def test_types() -> None:
    song = DBMSong()
    idx = song.new_instrument('x')
    inst = song.get_instrument(idx)
    assert isinstance(inst, DBMInstrument) and isinstance(inst.sample, DBMSample)
    assert song.get_sample(idx) is inst.sample and song.samples == [inst.sample]
    assert isinstance(song.sequences[0], DBMSequence)
    song.set_volume_envelope(idx, [(0, 64)])
    assert isinstance(inst.volume_envelope, DBMEnvelope)
    assert song.view().restart_position is None
    assert song.file_extension == 'dbm'


def test_edits_save_and_reload(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_songname('renamed')
    song.set_instrument_name(2, 'second')
    song.set_instrument_panning(1, 100)
    song.set_sample_volume(3, 20)
    song.set_note(0, 2, 10, 4, 'A#3', 'A0F', 'E61')
    song.set_sequence_name(1, 'flip')
    _resave(tmp_path, song)
    back = load_song(str(tmp_path / 'saved.dbm'))
    assert back.diff(song) == []
    assert back.songname == 'renamed' and back.get_instrument(1).panning == 100


def test_chunks_keep_their_order_and_unknown_ones_stay(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_songname('x')
    data = _resave(tmp_path, song)
    assert b'XTRA\x00\x00\x00\x0akept as is' in data
    tags = []
    pos = 8
    while pos < len(data):
        tags.append(data[pos:pos + 4])
        pos += 8 + struct.unpack_from('>I', data, pos + 4)[0]
    assert tags == [b'NAME', b'INFO', b'SONG', b'INST', b'VENV', b'PENV', b'PATT', b'SMPL', b'DSPE', b'XTRA']


def test_removing_a_channel_updates_the_echo_settings(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.remove_channel(1)
    data = _resave(tmp_path, song)
    at = data.index(b'DSPE')
    assert data[at + 8:at + 13] == struct.pack('>H', 3) + bytes([0, 0, 1])
    song.swap_channels(0, 1)
    data = _resave(tmp_path, song)
    at = data.index(b'DSPE')
    assert data[at + 10:at + 13] == bytes([0, 0, 1])


# The shared sample data -------------------------------------------------------------------

def _bank(data: bytes) -> tuple[list[bytes], list[int]]:
    """The stored samples and each instrument's reference in a saved file."""
    chunks = {}
    pos = 8
    while pos < len(data):
        length = struct.unpack_from('>I', data, pos + 4)[0]
        chunks.setdefault(data[pos:pos + 4], data[pos + 8:pos + 8 + length])
        pos += 8 + length
    n_inst, n_samples = struct.unpack_from('>2H', chunks[b'INFO'])
    refs = [struct.unpack_from('>H', chunks[b'INST'], 50 * i + 30)[0] for i in range(n_inst)]
    entries, pos = [], 0
    smpl = chunks[b'SMPL']
    for _ in range(n_samples):
        flags, length = struct.unpack_from('>2I', smpl, pos)
        width = 4 if flags & 4 else 2 if flags & 2 else 1 if flags & 1 else 0
        entries.append(smpl[pos:pos + 8 + length * width])
        pos += 8 + length * width
    return entries, refs


def test_instruments_sharing_data_each_get_a_copy(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    assert list(song.get_sample_pcm(1)) == list(song.get_sample_pcm(2)) == list(range(16))
    assert song.get_sample(1).waveform is not song.get_sample(2).waveform
    song.set_sample_volume(2, 10)                # settings do not touch the data: still shared
    entries, refs = _bank(_resave(tmp_path, song))
    assert refs == [1, 1, 2, 3] and len(entries) == 4


def test_changing_shared_data_stores_it_again(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_sample_pcm(2, bytes([9] * 8))
    entries, refs = _bank(_resave(tmp_path, song))
    assert refs == [1, 5, 2, 3] and len(entries) == 5
    assert entries[4] == struct.pack('>2I', 1, 8) + bytes([9] * 8)
    assert entries[3] == _bank_entry(b'\x05' * 4, 1)       # unused when loaded: kept


def test_changing_unshared_data_rewrites_it_in_place(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_sample_pcm(3, bytes([7] * 6), sample_width=1)
    entries, refs = _bank(_resave(tmp_path, song))
    assert refs == [1, 1, 2, 3] and entries[1] == struct.pack('>2I', 1, 6) + bytes([7] * 6)
    back = load_song(str(tmp_path / 'saved.dbm'))
    assert back.diff(song) == []


def test_data_no_instrument_uses_any_more_is_dropped(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.remove_instrument(3)                    # the only user of stored sample 2
    entries, refs = _bank(_resave(tmp_path, song))
    assert refs == [1, 1, 0, 2] and len(entries) == 3     # renumbered; the unused-at-load entry stays
    assert load_song(str(tmp_path / 'saved.dbm')).diff(song) == []


def test_new_instruments_add_data_and_copies_keep_sharing(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    copy = song.duplicate_instrument(1)
    new = song.load_sample_from_raw(bytes([1, 2, 3]), 1, name='new')
    entries, refs = _bank(_resave(tmp_path, song))
    assert refs == [1, 1, 2, 3, 1, 5] and len(entries) == 5
    assert (copy, new) == (5, 6)
    assert load_song(str(tmp_path / 'saved.dbm')).diff(song) == []


def test_32_bit_data_reads_as_16_bit_and_saves_as_stored(tmp_path) -> None:
    pcm32 = struct.pack('>4i', 0x12345678, -0x7FFF0000, 0x00010000, -1)
    data = _module(instruments=[_instrument(b'wide', 1)], patterns=[_pattern({})], bank=[_bank_entry(pcm32, 4)])
    song = _load(tmp_path, data)
    assert list(song.get_sample_pcm(1)) == [0x1234, -0x7FFF, 1, -1]
    assert song.get_sample(1).is_16bit
    assert _resave(tmp_path, song) == data
    song.set_sample_pcm(1, array.array('h', [1, 2]))
    entries, _ = _bank(_resave(tmp_path, song))
    assert entries[0] == struct.pack('>2I2h', 2, 2, 1, 2)


def test_references_to_no_data_stay(tmp_path) -> None:
    data = _module(instruments=[_instrument(b'none', 0), _instrument(b'past', 9)], patterns=[_pattern({})])
    song = _load(tmp_path, data)
    assert len(song.get_sample(1).waveform) == len(song.get_sample(2).waveform) == 0
    assert _resave(tmp_path, song) == data
    song.set_sample_pcm(2, bytes([1, 2]))
    _, refs = _bank(_resave(tmp_path, song))
    assert refs == [0, 1]


# Samples and instruments ------------------------------------------------------------------

def test_sample_calls_take_the_instrument_number(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    assert song.get_sample_loop_type(1) == 'forward' and song.get_sample_loop_type(3) == 'pingpong'
    assert song.get_sample_loop_type(2) == 'none'
    song.set_sample_loop(2, 1, 4)
    assert song.get_sample_loop_type(2) == 'forward'
    song.set_sample_name(2, 'renamed')
    assert song.get_instrument(2).name == 'renamed'
    assert song.get_sample_rate(2) == 16726
    assert song.get_sample_duration(1) == pytest.approx(16 / (8363 * 8303 / 8363))
    views = list(song.iter_samples())
    assert [v.sample_idx for v in views] == [1, 2, 3, 4] and views[1].name == 'renamed'
    assert song.get_used_samples() == [1, 2, 3]


def test_loops_are_checked() -> None:
    song = DBMSong()
    idx = song.load_sample_from_raw(bytes(8), 1)
    song.set_sample_loop(idx, 4, 8)
    with pytest.raises(ValueError, match="Sample 1"):
        song.validate_samples()
    song.sanitize_samples()
    assert (song.get_sample(idx).repeat_point, song.get_sample(idx).repeat_len) == (4, 4)
    song.set_sample_loop(idx, 0, 0)
    assert song.get_sample_loop_type(idx) == 'none'


def test_wav_samples(tmp_path) -> None:
    import wave
    wav = tmp_path / 'kick.wav'
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(struct.pack('<8h', 0, 1000, -1000, 500, 0, 0, 0, 0))
    song = DBMSong()
    idx = song.load_sample(str(wav))
    assert song.get_instrument(idx).name == 'kick.wav'
    assert round(song.get_sample_rate(idx) * 8303 / 8363) == 22050
    out = tmp_path / 'out.wav'
    song.save_sample(idx, str(out))
    with wave.open(str(out)) as w:
        assert w.getframerate() == 22050 and w.getnframes() == 8


def test_instrument_management(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    other = DBMSong()
    assert other.copy_instrument_from(song, 1) == 1
    assert other.get_instrument(1).volume_envelope.nodes == [(0, 64), (8, 32), (16, 0)]
    assert other.copy_instruments_from(song, [2, 3]) == {2: 2, 3: 3}
    _resave(tmp_path, other)
    assert load_song(str(tmp_path / 'saved.dbm')).diff(other) == []
    mapping = song.remove_unused_instruments()
    assert mapping == {1: 1, 2: 2, 3: 3} and len(song.instruments) == 3
    song.clear_envelope(1, 'volume')
    assert song.get_instrument(1).volume_envelope is None
    with pytest.raises(ValueError):
        song.clear_envelope(1, 'pitch')


def test_envelope_limits() -> None:
    song = DBMSong()
    idx = song.new_instrument()
    with pytest.raises(ValueError):
        song.set_volume_envelope(idx, [(0, 65)])
    with pytest.raises(ValueError):
        song.set_volume_envelope(idx, [(t, 0) for t in range(33)])
    with pytest.raises(ValueError):
        song.set_volume_envelope(idx, [(4, 0), (2, 0)])
    with pytest.raises(ValueError):
        song.set_panning_envelope(idx, [(0, -1)])      # before version 3: 0-64
    song.version = 0x300
    song.set_panning_envelope(idx, [(0, -128), (4, 128)])


def test_signed_panning_envelopes_in_version_3(tmp_path) -> None:
    penv = struct.pack('>H', 1) + _envelope(1, [(0, -100), (4, 100)], signed=True)
    data = _module(version=b'\x03\x00', instruments=[_instrument(b'x', 0)], patterns=[_pattern({})],
                   extra=[(b'PENV', penv)])
    song = _load(tmp_path, data)
    assert song.get_instrument(1).panning_envelope.nodes == [(0, -100), (4, 100)]
    assert _resave(tmp_path, song) == data
    song.set_panning_envelope(1, [(0, -50), (4, 50)])
    _resave(tmp_path, song)
    assert load_song(str(tmp_path / 'saved.dbm')).get_instrument(1).panning_envelope.nodes == [(0, -50), (4, 50)]


# Cells and limits -------------------------------------------------------------------------

def test_notes_and_effects() -> None:
    song = DBMSong()
    song.set_note(0, 0, 0, 0, 'C#1')
    song.set_note(0, 0, 1, 0, 'B-9', 'G40', 'K05')
    with pytest.raises(ValueError, match="C-1"):
        song.set_note(0, 0, 2, 0, 'C-1')
    with pytest.raises(ValueError):
        song.set_note(0, 0, 2, 0, 'C-5', '☃')
    song.set_note(0, 0, 3, 0, '', '000')
    assert song.get_note_raw(0, 3, 0).effect == ''
    with pytest.raises(NotImplementedError):
        song.set_volume_column(0, 0, 0, 'v', 10)
    song.set_volume(0, 0, 4, 32)
    song.set_key_off(0, 1, 4, 3)
    assert song.get_note_raw(0, 4, 0).effect == 'C20' and song.get_note_raw(0, 4, 1).effect == 'K03'


def test_effect_names() -> None:
    assert decode_effect('F06', 'dbm').name == 'speed' and decode_effect('F7D', 'dbm').name == 'tempo'
    assert decode_effect('D16', 'dbm').value == 16
    assert (decode_effect('E31', 'dbm').name, decode_effect('V01', 'dbm').name) == ('play_backwards', 'echo_on_off')
    assert format_named_effect('dbm', 'global_volume', 64) == 'G40'
    assert format_named_effect('dbm', 'echo_delay', 3) == 'W03'
    assert decode_effect('05', 'dbm').name is None       # commands past Z are kept as stored


def test_commands_past_z_are_kept(tmp_path) -> None:
    data = _module(patterns=[_pattern({0: [_cell(1, effect=(0x30, 0x05))]})])
    song = _load(tmp_path, data)
    assert song.get_note_raw(0, 0, 0).effect == '05'
    song.set_note(0, 1, 0, 0, 'C-5')                 # the pattern changes: the command is written again
    _resave(tmp_path, song)
    assert load_song(str(tmp_path / 'saved.dbm')).get_note_raw(0, 0, 0).effect == '05'


def test_limits() -> None:
    song = DBMSong()
    song.set_n_channels(128)
    with pytest.raises(ValueError):
        song.add_channel()
    with pytest.raises(ValueError):
        song.add_pattern(1025)
    song.add_pattern(1)
    for _ in range(255):
        song.new_instrument()
    with pytest.raises(ValueError, match="255"):
        song.new_instrument()
    with pytest.raises(ValueError):
        song.set_songname('x' * 45)
    with pytest.raises(ValueError):
        song.set_instrument_name(1, 'x' * 31)
    for _ in range(49):
        song.add_sequence()
    with pytest.raises(ValueError, match="50 sequences"):
        song.add_sequence()


def test_files_past_the_limits_are_refused(tmp_path) -> None:
    for data, reason in ((_module(channels=129), "129 channels"), (b'DBM0\x04\x00\x00\x00', "version 4"),
                         (b'DBM0\x02\x00\x00\x00', "no INFO"),
                         (_module(n_instruments=256), "256 instruments")):
        assert reason in dbm_header_problem(data)
        path = tmp_path / 'bad.dbm'
        path.write_bytes(data)
        with pytest.raises(NotImplementedError, match="Not a DigiBooster Pro module"):
            load_song(str(path))


def test_non_latin1_text_warns(tmp_path) -> None:
    song = DBMSong()
    song.set_songname('café ☃')
    with pytest.warns(UserWarning, match="saved as '\\?'"):
        _resave(tmp_path, song)


def test_truncated_files_load_or_refuse(tmp_path) -> None:
    data = _rich_module()
    path = tmp_path / 'cut.dbm'
    for end in range(0, len(data), 7):
        path.write_bytes(data[:end])
        try:
            song = DBMSong()
            song.load(str(path))
        except NotImplementedError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.get_song_duration()
            for idx in range(1, len(song.instruments) + 1):
                song.get_sample_pcm(idx)
            song.save(str(tmp_path / 'again.dbm'))


def test_unplayed_patterns_are_kept_and_skipped(tmp_path) -> None:
    empty = struct.pack('>HI', 0, 3) + b'\x00\x01\x02'
    data = _module(songs=[(b'main', [0, 1, 7, 0xFFFE, 1])], patterns=[empty, _pattern({}, 16)])
    song = _load(tmp_path, data)
    assert any('0 rows' in warning for warning in song.load_warnings)
    assert song.get_song_duration() == pytest.approx(2 * 16 * 6 * 0.02)
    assert _resave(tmp_path, song) == data


_EMPTY_STORED = struct.pack('>HI', 0, 3) + b'\x00\x01\x02'          # a pattern of 0 rows: not played


def _unplayed_first(tmp_path) -> tuple[DBMSong, bytes]:
    data = _module(songs=[(b'main', [0, 1])], patterns=[_EMPTY_STORED, _pattern({}, 16)])
    return _load(tmp_path, data), data


def test_an_unplayed_pattern_written_into_stays_played_once_cleared(tmp_path) -> None:
    song, data = _unplayed_first(tmp_path)
    song.clear_pattern(0)                                               # writes nothing into it
    assert song.get_effective_row_count(0) == 0 and _resave(tmp_path, song) == data
    song.set_note(0, 0, 0, 1, 'C-5')
    song.clear_pattern(0)
    assert [song.get_effective_row_count(i) for i in range(2)] == [64, 16]   # an ordinary pattern now (#258)
    back = _reloaded(tmp_path, song)
    assert back.patterns[0].n_rows == 64 and back.get_effective_row_count(0) == 64
    assert back.get_song_duration() == pytest.approx((64 + 16) * 6 * 0.02)


def test_a_resize_to_the_rows_it_has_changes_nothing(tmp_path) -> None:
    song, data = _unplayed_first(tmp_path)
    song.resize_pattern(0, song.patterns[0].n_rows)                     # the placeholder's 64 rows (#269)
    assert song.get_effective_row_count(0) == 0 and _resave(tmp_path, song) == data
    song.resize_pattern(1, 16)                                          # a loaded pattern stays lazy
    assert song.patterns[1]._stored_cells() is not None and _resave(tmp_path, song) == data
    song.resize_pattern(0, 32)
    assert song.get_effective_row_count(0) == 32                        # another row count: played (#258)


@pytest.mark.parametrize("how", ["duplicate", "insert", "copy_from"])
def test_the_copy_of_an_unplayed_pattern_is_played(tmp_path, how) -> None:
    song, data = _unplayed_first(tmp_path)
    if how == "duplicate":
        new = song.duplicate_pattern(0)
    elif how == "insert":
        new = song.insert_pattern(0)
    else:
        new = song.copy_pattern_from(_load(tmp_path, data, 'src.dbm'), 0)
    seq_idx = song.pattern_seq.index(new)
    assert song.get_effective_row_count(seq_idx) == 64 and song.get_effective_row_count(0) == 0   # (#258)
    back = _reloaded(tmp_path, song)
    assert back.patterns[new].n_rows == 64 and back.get_effective_row_count(seq_idx) == 64
    assert back._skipped_bytes(back.patterns[0]) == _EMPTY_STORED                            # the original: as stored


def test_an_unplayed_pattern_written_into_from_another_song_stays_played(tmp_path) -> None:
    data = _module(songs=[(b'main', [1]), (b'b side', [0, 1])], patterns=[_EMPTY_STORED, _pattern({}, 16)])
    song = _load(tmp_path, data)
    song.select_sequence(1)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.select_sequence(0)
    song.add_to_sequence(0)                                             # an edit while the other song is selected
    song.select_sequence(1)
    song.clear_pattern(0)
    assert song.get_effective_row_count(0) == 64
    song.select_sequence(0)
    assert song.get_effective_row_count(1) == 64


def _names(*names: bytes) -> bytes:
    """A ``PNAM`` payload: an encoding byte, then each name with its length."""
    return b'\x00' + b''.join(bytes([len(name)]) + name for name in names)


def test_pattern_names_stay_once_an_unplayed_pattern_is_written_into(tmp_path) -> None:
    # PNAM names the patterns played, in order: one of 0 rows takes none, so 'ab' is pattern 1's (#262).
    data = _module(songs=[(b'main', [0, 1])], patterns=[_EMPTY_STORED, _pattern({}, 16)],
                   extra=[(b'PNAM', _names(b'ab'))])
    song = _load(tmp_path, data)
    assert _resave(tmp_path, song) == data
    song.set_note(0, 0, 0, 1, 'C-5')                    # pattern 0 is played now: it takes an empty name
    assert _chunks(_resave(tmp_path, song))[b'PNAM'] == _names(b'', b'ab')
    song.clear_pattern(0)
    assert _chunks(_resave(tmp_path, song))[b'PNAM'] == _names(b'', b'ab')


def test_pattern_names_with_unplayed_patterns_between_and_bytes_after(tmp_path) -> None:
    big = struct.pack('>HI', 5000, 0)                   # more than 4096 rows: not played
    patterns = [_pattern({}, 16), _EMPTY_STORED, _pattern({}, 16), big, _pattern({}, 8)]
    data = _module(songs=[(b'main', [0, 1, 2, 3, 4])], patterns=patterns,
                   extra=[(b'PNAM', _names(b'one', b'three', b'five', b'spare'))])
    song = _load(tmp_path, data)
    song.set_note(3, 0, 0, 1, 'C-5')
    assert _chunks(_resave(tmp_path, song))[b'PNAM'] == _names(b'one', b'three', b'', b'five', b'spare')
    song.set_note(1, 0, 0, 1, 'C-5')
    assert _chunks(_resave(tmp_path, song))[b'PNAM'] == _names(b'one', b'', b'three', b'', b'five', b'spare')
    song = _load(tmp_path, _module(songs=[(b'main', [0, 1, 2])], patterns=patterns[:3],
                                   extra=[(b'PNAM', _names(b'one'))]))   # names for fewer patterns
    song.set_note(1, 0, 0, 1, 'C-5')
    assert _chunks(_resave(tmp_path, song))[b'PNAM'] == _names(b'one', b'')


@pytest.mark.parametrize("edit", ["add", "remove", "cut name"])
def test_pattern_names_are_dropped_once_patterns_are_added_or_removed(tmp_path, edit) -> None:
    names = _names(b'one', b'two') if edit != "cut name" else _names(b'one', b'two')[:-1]
    data = _module(songs=[(b'main', [0, 1, 2])], patterns=[_pattern({}, 16), _EMPTY_STORED, _pattern({}, 16)],
                   extra=[(b'PNAM', names)])
    song = _load(tmp_path, data)
    if edit == "add":
        song.add_pattern()
    elif edit == "remove":
        song.remove_pattern(0)
        song.remove_unused_patterns()                   # pattern 0 goes: the others move down
    else:
        song.set_note(1, 0, 0, 1, 'C-5')                # names to move, but the last one is cut short
    assert b'PNAM' not in _chunks(_resave(tmp_path, song))


# Songs (sequences) ------------------------------------------------------------------------

def test_songs_are_sequences(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    assert len(song.sequences) == 2 and song.sequences[1].name == 'b side'
    first = song.get_song_duration()
    song.select_sequence(1)
    assert song.pattern_seq == [1] and song.get_song_duration() == pytest.approx(16 * 6 * 0.02)
    song.add_to_sequence(0)
    assert song.sequences[1].order_list_raw == [1, 0, 0xFFFF, 0]
    song.select_sequence(0)
    assert song.get_song_duration() == first
    song.remove_sequence(1)
    _resave(tmp_path, song)
    assert len(load_song(str(tmp_path / 'saved.dbm')).sequences) == 1


# Timing -----------------------------------------------------------------------------------

def _timed(tmp_path, rows: dict[int, list[bytes]], orders=(0,), n_patterns: int = 1) -> float:
    patterns = [_pattern(rows)] + [_pattern({}) for _ in range(n_patterns - 1)]
    return _load(tmp_path, _module(songs=[(b'main', list(orders))], patterns=patterns)).get_song_duration()


# (expected seconds from the rows as DigiBooster Pro plays them: 64 rows at speed 6, tempo 125 = 7.68 s)
@pytest.mark.parametrize("rows, expected", [
    ({0: [_cell(1, effect=(0xF, 3))]}, 3.84),
    ({0: [_cell(1, effect=(0xF, 3), effect2=(0xF, 0x50))]}, 7.68 * 125 / 80 / 2),   # speed and tempo
    ({0: [_cell(1, effect=(0xC, 0x20), effect2=(0xF, 3))]}, 3.84),                  # volume + speed: both play
    ({0: [_cell(1, effect=(0xA, 0x12), effect2=(0xF, 3))]}, 3.84),                  # the speed moves on
    ({0: [_cell(c, effect=(0xA, 0x12), effect2=(0xF, 3) if c == 1 else (0, 0)) for c in (1, 2, 3, 4)]}, 3.84),
    ({0: [_cell(1, effect=(0xA, 0x12), effect2=(0xF, 3)), _cell(2, effect=(0xA, 0x12), effect2=(0xF, 2))]}, 2.56),
    ({0: [_cell(1, effect=(0xF, 0x40), effect2=(0xF, 2))]}, 64 * 2 * 2.5 / 64),     # tempo 64 and speed 2
    ({3: [_cell(2, effect=(0xE, 0xE2)), _cell(1, effect=(0xE, 0xE5))]}, 7.92),     # the rightmost delay counts
    ({0: [_cell(1, effect=(0xF, 0))]}, 7.68),                                       # F00 does nothing
])
def test_how_rows_play(tmp_path, rows, expected) -> None:
    assert _timed(tmp_path, rows) == pytest.approx(expected)


def test_breaks_jumps_and_loops(tmp_path) -> None:
    assert _timed(tmp_path, {0: [_cell(1, effect=(0xD, 0x16))]}, orders=(0, 0)) == pytest.approx(5.88)
    assert _timed(tmp_path, {8: [_cell(1, effect=(0xB, 0), effect2=(0xD, 0x10))]}, orders=(0, 0)) == \
        pytest.approx(8.64)
    loop = {0: [_cell(1, effect=(0xE, 0x60))], 4: [_cell(1, effect=(0xE, 0x62))]}
    assert _timed(tmp_path, loop) == pytest.approx(8.88)
    # a loop jumping back from a row with a row delay goes on one row after its start
    delayed = {2: [_cell(1, effect=(0xE, 0x60))], 6: [_cell(1, effect=(0xE, 0x62)), _cell(2, effect=(0xE, 0xE2))]}
    assert _timed(tmp_path, delayed) == pytest.approx(9.36)


def test_default_speed_and_tempo() -> None:
    song = DBMSong()
    assert (song.default_speed, song.default_tempo, song.initial_speed, song.initial_tempo) == (6, 125, 6, 125)
    song.set_default_tempo(150)
    song.set_default_speed(3)
    assert song.get_note_raw(0, 0, 0).effect == 'F96' and song.get_note_raw(0, 0, 1).effect == 'F03'
    assert (song.default_speed, song.default_tempo) == (3, 150)
    song.set_default_tempo(140)                      # the tempo already there is updated
    assert song.get_note_raw(0, 0, 0).effect == 'F8C' and song.get_note_raw(0, 0, 2).effect == ''
    with pytest.raises(ValueError):
        song.set_default_tempo(20)


def test_scale_tempo_writes_the_starting_tempo() -> None:
    song = DBMSong()
    before = song.get_song_duration()
    song.scale_tempo(2.0)
    assert song.get_note_raw(0, 0, 0).effect == 'FFA'
    assert song.get_song_duration() == pytest.approx(before / 2)


def test_effect_helpers_write_dbm_commands() -> None:
    song = DBMSong()
    song.set_panning_slide(0, 0, 0, 3)                  # right: P0y, as in IT
    song.set_global_volume(0, 1, 0, 64)
    assert song.get_note_raw(0, 0, 0).effect == 'P03' and song.get_note_raw(0, 0, 1).effect == 'G40'
    with pytest.raises(ValueError):
        song.set_portamento(0, 0, 1, 0xE0)              # 1Ex / 1Fx are fine slides
    with pytest.raises(ValueError):
        song.set_global_volume(0, 0, 1, 65)


def test_scale_volume_reads_both_columns() -> None:
    song = DBMSong()
    idx = song.load_sample_from_raw(bytes(4), 1)
    song.set_note(0, 0, 0, idx, 'C-5', 'F03', 'C20')
    song.set_note(0, 1, 0, idx, 'C-5', 'A40', '')
    song.scale_volume(0.5, sample=idx)
    assert song.get_sample(idx).volume == 32
    assert song.get_note_raw(0, 0, 0).effect2 == 'C10' and song.get_note_raw(0, 0, 1).effect == 'A20'


# Damaged files and edits (#196) -----------------------------------------------------------

def _reloaded(tmp_path, song: DBMSong) -> DBMSong:
    _resave(tmp_path, song)
    return load_song(str(tmp_path / 'saved.dbm'))


def test_a_chunk_cut_short_saves_with_what_it_holds(tmp_path) -> None:
    head = _module(patterns=[_pattern({})])
    data = head[:head.index(b'SMPL')] + _chunk(b'XTRA', b'abc', length=100)   # no SMPL; XTRA cut short
    song = _load(tmp_path, data)
    idx = song.load_sample_from_raw(bytes(range(8)), 1)                 # adds a SMPL chunk after XTRA
    again = _reloaded(tmp_path, song)
    assert list(again.get_sample_pcm(idx)) == list(range(8))


@pytest.mark.parametrize("bank", [[], [_bank_entry(bytes(range(4)), 1)], [_bank_entry(bytes(range(4)), 1), b'\0\0']])
def test_stored_samples_past_the_end_stay_numbered(tmp_path, bank) -> None:
    info = struct.pack('>5H', 3, 3, 1, 1, 4)                            # three stored samples, fewer in SMPL
    data = _module(instruments=[_instrument(b'a', 1), _instrument(b'b', 2), _instrument(b'c', 3)],
                   patterns=[_pattern({})], bank=bank, info=info)
    song = _load(tmp_path, data)
    assert any('stored samples' in warning and 'empty' in warning for warning in song.load_warnings)
    idx = song.load_sample_from_raw(bytes([9] * 6), 1)
    again = _reloaded(tmp_path, song)
    assert list(again.get_sample_pcm(idx)) == [9] * 6
    assert list(again.get_sample_pcm(1)) == ([0, 1, 2, 3] if bank else [])
    assert len(again.get_sample_pcm(2)) == len(again.get_sample_pcm(3)) == 0


def test_a_file_without_smpl_warns(tmp_path) -> None:
    data = _module(instruments=[_instrument(b'a', 1)], patterns=[_pattern({})],
                   info=struct.pack('>5H', 1, 1, 1, 1, 4))
    data = data[:data.index(b'SMPL')]
    song = _load(tmp_path, data)
    assert any('no SMPL chunk' in warning for warning in song.load_warnings)
    assert _resave(tmp_path, song) == data


@pytest.mark.parametrize("tail", [b'', b'\x00\x40\x00', struct.pack('>HI', 5000, 100) + bytes(10),
                                  struct.pack('>HI', 0, 50) + bytes(3)])
def test_patterns_past_the_end_stay_numbered(tmp_path, tail) -> None:
    info = struct.pack('>5H', 0, 0, 1, 3, 4)                            # three patterns, fewer in PATT
    data = _module(patterns=[_pattern({}, 16), tail], info=info)
    song = _load(tmp_path, data)
    assert len(song.patterns) == 3 and any('cut short' in warning for warning in song.load_warnings)
    song.add_pattern(8)
    song.set_note(len(song.pattern_seq) - 1, 1, 2, 0, 'C-5')
    again = _reloaded(tmp_path, song)
    assert len(again.patterns) == 4 and again.patterns[3].n_rows == 8
    assert again.patterns[3].data[1][2].period == 'C-5'
    assert again.get_song_duration() == pytest.approx((16 + 8) * 6 * 0.02)


def test_loaded_patterns_of_up_to_4096_rows_play_edit_and_save(tmp_path) -> None:
    data = _module(patterns=[_pattern({0: [_cell(1, 0x40)]}, 2000)])
    song = _load(tmp_path, data)
    assert song.patterns[0].n_rows == 2000 and song.get_song_duration() == pytest.approx(2000 * 6 * 0.02)
    song.set_note(0, 1, 1999, 0, 'D-5')
    song.add_channel()
    again = _reloaded(tmp_path, song)
    pat = again.patterns[0]
    assert (pat.n_rows, pat.n_channels) == (2000, 5)
    assert pat.data[0][0].period == 'C-5' and pat.data[1][1999].period == 'D-5'
    with pytest.raises(ValueError):                                     # new and resized patterns: 1-1024 rows
        song.resize_pattern(0, 1500)
    with pytest.raises(ValueError):
        song.add_pattern(1025)
    song.patterns[0].n_rows = 4097
    with pytest.raises(ValueError, match="1-4096"):
        _resave(tmp_path, song)


def test_the_starting_tempo_goes_to_the_first_played_pattern(tmp_path) -> None:
    empty = struct.pack('>HI', 0, 0)
    data = _module(songs=[(b'main', [5, 0, 1])], patterns=[empty, _pattern({}, 16)])
    song = _load(tmp_path, data)
    song.set_default_tempo(150)
    song.set_default_speed(3)
    assert song.get_note_raw(2, 0, 0).effect == 'F96' and song.get_note_raw(2, 0, 1).effect == 'F03'
    assert song._skipped_bytes(song.patterns[0]) == empty
    assert (song.default_tempo, song.default_speed) == (150, 3)
    assert song.get_song_duration() == pytest.approx(16 * 3 * 2.5 / 150)
    song.set_sequence([0])
    with pytest.raises(ValueError, match="plays no pattern"):
        song.set_default_tempo(150)


def test_too_many_stored_samples_are_refused(tmp_path) -> None:
    data = _module(patterns=[_pattern({})], info=struct.pack('>5H', 0, 0xFFFF, 1, 1, 4))
    song = _load(tmp_path, data)
    song.load_sample_from_raw(bytes(4), 1)
    with pytest.raises(ValueError, match="65535 stored samples"):
        _resave(tmp_path, song)


def _penv_song(tmp_path, version: bytes, nodes, name: str = 'a.dbm') -> DBMSong:
    penv = struct.pack('>H', 1) + _envelope(1, nodes, signed=version >= b'\x03')
    return _load(tmp_path, _module(version=version, instruments=[_instrument(b'x', 0)], patterns=[_pattern({})],
                                   extra=[(b'PENV', penv)]), name)


def test_panning_envelopes_convert_between_versions(tmp_path) -> None:
    v3 = _penv_song(tmp_path, b'\x03\x00', [(0, -128), (4, 0), (8, 128), (12, -99)], 'v3.dbm')
    v2 = _penv_song(tmp_path, b'\x02\x21', [(0, 0), (4, 32), (8, 64)], 'v2.dbm')
    with pytest.raises(ValueError, match="-99"):                        # no exact 0-64 value
        v2.copy_instrument_from(v3, 1)
    assert len(v2.instruments) == 1
    v3.get_instrument(1).panning_envelope.nodes[3] = (12, -96)
    idx = v2.copy_instrument_from(v3, 1)
    assert v2.get_instrument(idx).panning_envelope.nodes == [(0, 0), (4, 32), (8, 64), (12, 8)]
    back = v3.copy_instrument_from(_penv_song(tmp_path, b'\x02\x21', [(0, 0), (4, 32), (8, 64)]), 1)
    assert v3.get_instrument(back).panning_envelope.nodes == [(0, -128), (4, 0), (8, 128)]
    assert _reloaded(tmp_path, v2).get_instrument(idx).panning_envelope.nodes == [(0, 0), (4, 32), (8, 64), (12, 8)]
    assert v2.copy_instrument_from(v2, 1) == 3                          # same version: copied as it is
    assert v2.get_instrument(3).panning_envelope.nodes == [(0, 0), (4, 32), (8, 64)]
    # a loaded version 3 envelope is not written as stored into an older file
    venv = struct.pack('>H', 1) + _envelope(1, [(0, 64), (4, 0)]) + b'tail'
    data = _module(version=b'\x03\x00', instruments=[_instrument(b'x', 0)], patterns=[_pattern({})],
                   extra=[(b'VENV', venv)])
    assert _resave(tmp_path, _load(tmp_path, data)) == data
    loaded = _penv_song(tmp_path, b'\x03\x00', [(0, -100), (4, 100)])
    loaded.version = 0x221
    with pytest.raises(ValueError, match="out of range"):
        _resave(tmp_path, loaded)


def test_envelopes_naming_no_instrument_do_not_reach_new_ones(tmp_path) -> None:
    venv = struct.pack('>H', 1) + _envelope(2, [(0, 64), (8, 0)])     # instrument 2 does not exist
    song = _load(tmp_path, _module(instruments=[_instrument(b'x', 0)], patterns=[_pattern({})],
                                   extra=[(b'VENV', venv)]))
    assert song.get_instrument(1).volume_envelope is None
    song.new_instrument('new')
    assert _reloaded(tmp_path, song).get_instrument(2).volume_envelope is None


def test_songs_not_read_are_not_saved(tmp_path) -> None:
    info = struct.pack('>5H', 0, 0, 0, 1, 4)                            # no songs: the SONG chunk is not read
    song = _load(tmp_path, _module(songs=[(b'main', [0, 0])], patterns=[_pattern({})], info=info))
    assert song.sequences[0].name == '' and song.pattern_seq == []
    song.new_instrument()
    again = _reloaded(tmp_path, song)
    assert again.sequences[0].name == '' and again.pattern_seq == []


def test_direct_changes_are_checked_on_save(tmp_path) -> None:
    song = DBMSong()
    idx = song.new_instrument()
    song.get_instrument(idx).name = 'x' * 31
    with pytest.raises(ValueError, match="30"):
        _resave(tmp_path, song)
    song.get_instrument(idx).name = 'x'
    song.set_volume_envelope(idx, [(0, 64), (4, 0)])
    env = song.get_instrument(idx).volume_envelope
    env.nodes[1] = (4, True)
    with pytest.raises(ValueError, match="True"):
        _resave(tmp_path, song)
    env.nodes[1] = (4, 0)
    env.sustain_point = False
    with pytest.raises(ValueError, match="False"):
        _resave(tmp_path, song)
    env.sustain_point = 0
    song.version = 0x400
    with pytest.raises(ValueError, match="version"):
        _resave(tmp_path, song)


def test_small_fixes(tmp_path) -> None:
    song = DBMSong()
    song.version = 0x205
    assert song.view().tracker == 'DigiBooster Pro 2.05'
    path = tmp_path / 'x.dbm'
    path.write_bytes(_rich_module())
    song.artist = 'someone'
    song.load(str(path))
    assert song.artist == ''
    with pytest.raises(TypeError):
        song.get_note_raw(0, True, 0)
    with pytest.raises(TypeError):
        song.set_note(0, False, 0, 0, 'C-5')
    idx = song.load_sample_from_raw(bytes(4), 1, name='raw')
    song.load_sample_from_raw(bytes(4), 1, instrument_idx=idx)
    assert song.get_instrument(idx).name == 'raw'                       # no name: the instrument keeps its own
    song.load_sample_from_raw(bytes(4), 1, name='renamed', instrument_idx=idx)
    assert song.get_instrument(idx).name == 'renamed'


# Follow-ups (#213) ------------------------------------------------------------------------

def _chunks(data: bytes) -> dict[bytes, bytes]:
    """A file's chunks (the first of each tag)."""
    chunks: dict[bytes, bytes] = {}
    pos = 8
    while pos + 8 <= len(data):
        length = struct.unpack_from('>I', data, pos + 4)[0]
        chunks.setdefault(data[pos:pos + 4], data[pos + 8:pos + 8 + length])
        pos += 8 + length
    return chunks


def _without(data: bytes, tag: bytes) -> bytes:
    at = data.index(tag)
    return data[:at] + data[at + 8 + struct.unpack_from('>I', data, at + 4)[0]:]


def _info(data: bytes) -> tuple[int, ...]:
    """``(instruments, stored samples, songs, patterns, channels)`` of a saved file."""
    return struct.unpack_from('>5H', _chunks(data)[b'INFO'])


def _wav(tmp_path) -> str:
    scratch = DBMSong()
    scratch.load_sample_from_raw(bytes([10, 20, 30, 40]), 1)
    scratch.save_sample(1, str(tmp_path / 'x.wav'))
    return str(tmp_path / 'x.wav')


def _copy_in(song: DBMSong) -> None:
    src = DBMSong()
    src.load_sample_from_raw(bytes([10, 20, 30, 40]), 1)
    song.copy_sample_from(src, 1, instrument_idx=1)


@pytest.mark.parametrize("edit", [
    lambda song, tmp: song.load_sample_from_raw(bytes([10, 20, 30, 40]), 1, instrument_idx=1),
    lambda song, tmp: song.set_sample_pcm(1, bytes([10, 20, 30, 40]), sample_width=1),
    lambda song, tmp: (song.remove_instrument(1), song.load_sample_from_raw(bytes([10, 20, 30, 40]), 1,
                                                                            instrument_idx=1)),
    lambda song, tmp: song.replace_sample(1, _wav(tmp)),
    lambda song, tmp: song.load_sample(_wav(tmp), instrument_idx=1),
    lambda song, tmp: _copy_in(song),
], ids=['load_sample_from_raw', 'set_sample_pcm', 'remove_and_load', 'replace_sample', 'load_sample',
        'copy_sample_from'])
def test_a_file_without_smpl_keeps_the_samples_put_in_place(tmp_path, edit) -> None:
    data = _without(_module(instruments=[_instrument(b'a', 1), _instrument(b'b', 2)], patterns=[_pattern({})],
                            info=struct.pack('>5H', 2, 2, 1, 1, 4)), b'SMPL')
    song = _load(tmp_path, data)
    edit(song, tmp_path)
    saved = _resave(tmp_path, song)
    assert b'SMPL' in _chunks(saved)
    again = load_song(str(tmp_path / 'saved.dbm'))
    assert list(again.get_sample_pcm(1)) == [10, 20, 30, 40] and list(again.get_sample_pcm(2)) == []
    song = _load(tmp_path, data)                                        # data taken away: nothing to store
    song.remove_instrument(1)
    again = _reloaded(tmp_path, song)
    assert list(again.get_sample_pcm(1)) == [] and list(again.get_sample_pcm(2)) == []


def test_a_file_without_inst_keeps_the_sample_an_instrument_is_given(tmp_path) -> None:
    data = _without(_module(instruments=[_instrument(b'a', 0)], patterns=[_pattern({})],
                            info=struct.pack('>5H', 1, 0, 1, 1, 4)), b'INST')
    song = _load(tmp_path, data)
    assert _resave(tmp_path, song) == data
    song.load_sample_from_raw(bytes([10, 20, 30, 40]), 1, instrument_idx=1)   # the record's values stay the same
    saved = _resave(tmp_path, song)
    assert b'INST' in _chunks(saved)
    assert list(load_song(str(tmp_path / 'saved.dbm')).get_sample_pcm(1)) == [10, 20, 30, 40]


def _songless(songs, n_songs: int, keep_song_chunk: bool) -> bytes:
    data = _module(songs=songs, patterns=[_pattern({})], info=struct.pack('>5H', 0, 0, n_songs, 1, 4))
    return data if keep_song_chunk else _without(data, b'SONG')


@pytest.mark.parametrize("songs, n_songs, keep_song_chunk", [
    ([(b'main', [0])], 0, False), ([(b'main', [0])], 1, False), ([(b'main', [0])], 3, False),
    ([(b'main', [0, 0])], 0, True),                                     # a SONG chunk INFO counts no song of
    ([(b'main', [0])], 0, True),
])
def test_a_file_storing_no_song_saves_back_and_never_claims_one(tmp_path, songs, n_songs, keep_song_chunk) -> None:
    data = _songless(songs, n_songs, keep_song_chunk)
    song = _load(tmp_path, data)
    assert len(song.sequences) == 1 and song.sequences[0].name == '' and song.pattern_seq == []
    assert _resave(tmp_path, song) == data                              # unchanged: byte for byte
    song.new_instrument()                                               # INFO is written again
    saved = _resave(tmp_path, song)
    assert _info(saved)[2] == 0                                         # it counts no song
    assert _chunks(saved).get(b'SONG') == _chunks(data).get(b'SONG')
    again = load_song(str(tmp_path / 'saved.dbm'))
    assert len(again.sequences) == 1 and again.sequences[0].name == '' and again.pattern_seq == []
    assert len(again.instruments) == 1
    song.set_sequence([0])                                              # a song to store
    saved = _resave(tmp_path, song)
    assert _info(saved)[2] == 1 and b'SONG' in _chunks(saved)
    assert load_song(str(tmp_path / 'saved.dbm')).pattern_seq == [0]
    song.set_sequence([])                                               # back to the empty song made up
    saved = _resave(tmp_path, song)
    assert _info(saved)[2] == 0 and _chunks(saved).get(b'SONG') == _chunks(data).get(b'SONG')


def test_a_file_without_patt_saves_back_and_never_claims_a_pattern(tmp_path) -> None:
    data = _without(_module(patterns=[_pattern({}), _pattern({})]), b'PATT')   # INFO counts two patterns
    song = _load(tmp_path, data)
    assert song.patterns == [] and _resave(tmp_path, song) == data
    song.new_instrument()
    assert _info(_resave(tmp_path, song))[3] == 0
    song.add_pattern(16)
    saved = _resave(tmp_path, song)
    assert _info(saved)[3] == 1 and b'PATT' in _chunks(saved)
    assert load_song(str(tmp_path / 'saved.dbm')).patterns[0].n_rows == 16


def test_bools_and_floats_do_not_pass_for_stored_values(tmp_path) -> None:
    venv = struct.pack('>H', 1) + _envelope(1, [(0, 0), (4, 1)], sustain=0)
    data = _module(instruments=[_instrument(b'x', 1, volume=1, loop=(0, 1), flags=1)], bank=[_bank_entry(bytes(4), 1)],
                   patterns=[_pattern({0: [_cell(1, 0x40, 1)]}, 1)], extra=[(b'VENV', venv)])
    assert _resave(tmp_path, _load(tmp_path, data)) == data
    song = _load(tmp_path, data)
    env = song.get_instrument(1).volume_envelope
    env.nodes[0] = (False, False)
    env.nodes[1] = (4, True)
    env.sustain_point = False
    with pytest.raises(ValueError, match="False"):
        _resave(tmp_path, song)
    for where, field, value in [('sample', 'volume', True), ('sample', 'volume', 1.0), ('sample', 'rate', 8363.0),
                                ('sample', 'repeat_point', False), ('sample', 'repeat_len', True),
                                ('instrument', 'panning', False)]:
        song = _load(tmp_path, data)
        target = song.get_instrument(1) if where == 'instrument' else song.get_sample(1)
        setattr(target, field, value)
        with pytest.raises(ValueError, match=repr(value)):
            _resave(tmp_path, song)
    for value in (True, 1.0, False, 0.0):                # also when falsy, on a cell with a note (#256)
        song = _load(tmp_path, data)
        song.get_note_raw(0, 0, 0).instrument_idx = value
        with pytest.raises(TypeError, match=repr(value)):
            _resave(tmp_path, song)
    song = _load(tmp_path, data)
    song.patterns[0].n_rows = True
    with pytest.raises(ValueError, match="True"):
        _resave(tmp_path, song)
    # a chunk the file lacks: its values are checked as well
    song = _load(tmp_path, _without(_module(instruments=[_instrument(b'', 0)], patterns=[_pattern({})],
                                            info=struct.pack('>5H', 1, 0, 1, 1, 4)), b'INST'))
    song.get_sample(1).rate = 8363.0
    with pytest.raises(ValueError, match="8363.0"):
        _resave(tmp_path, song)


# (each checked against how DigiBooster Pro files play: the second column wins)
@pytest.mark.parametrize("effect, effect2, speed, tempo", [
    ('F03', 'F05', 5, None), ('F50', 'F80', None, 0x80), ('F04', 'F00', None, None), ('F00', 'F04', 4, None),
    ('F03', 'F50', 3, 0x50), ('F50', 'F03', 3, 0x50),
])
def test_speed_and_tempo_of_a_cell(effect, effect2, speed, tempo) -> None:
    cell = DBMNote(0, '', effect, effect2)
    assert (DBMSong.get_ticks_per_row(cell), DBMSong.get_bpm(cell)) == (speed, tempo)
    song = DBMSong()
    song.set_note(0, 0, 0, 0, '', effect, effect2)
    assert song.get_song_duration() == pytest.approx(64 * (speed or 6) * 2.5 / (tempo or 125))
