"""OctaMED modules, MMD0 and MMD1 (#53): load, edit, save and time them."""
from __future__ import annotations

import array
import io
import random
import struct
import warnings

import pytest

from nodmod import MEDNote, MEDSample, MEDSequence, MEDSong, detect_format, detect_format_from_bytes, load_song, \
    load_song_from_bytes, probe_bytes, probe_file
from nodmod.effects import decode_effect, format_named_effect
from nodmod.medsong import med_header_problem, tempo_to_bpm


# Crafted files -----------------------------------------------------------------------------

def _cell(version: int, note: int = 0, instrument: int = 0, command: int = 0, param: int = 0) -> bytes:
    if version == 0:
        return bytes([note | (instrument & 0x10) << 3 | (instrument & 0x20) << 1,
                      (instrument & 0x0F) << 4 | command, param])
    return bytes([note, instrument, command, param])


def _block(version: int, tracks: int, rows: int, cells: dict) -> bytes:
    """``cells``: ``{(row, track): (note, instrument, command, param)}``."""
    body = b''.join(_cell(version, *cells.get((row, ch), ())) for row in range(rows) for ch in range(tracks))
    head = bytes([tracks, rows - 1]) if version == 0 else struct.pack('>HHI', tracks, rows - 1, 0)
    return head + body


def _sample(pcm: bytes, kind: int = 0) -> bytes:
    return struct.pack('>Ih', len(pcm), kind) + pcm


def _synth(waveforms: int = 2, hybrid: bool = False) -> bytes:
    """A synthetic (or hybrid) instrument: a 278-byte header with its tables, then its waveforms."""
    head = bytearray(struct.pack('>Ih', 0, -2 if hybrid else -1) + bytes(272))
    struct.pack_into('>H', head, 20, waveforms)
    offsets, data = [], b''
    for k in range(waveforms):
        offsets.append(278 + 4 * waveforms + len(data))
        if hybrid and k == 0:
            data += _sample(bytes(range(16)))
        else:
            data += struct.pack('>H', 16) + bytes(range(k, k + 32))      # 16 words
    return bytes(head) + b''.join(struct.pack('>I', at) for at in offsets) + data


def _mmd(version: int, blocks, seq, instruments=(), *, entries=None, tempo: int = 33, speed: int = 6,
         flags: int = 0, flags2: int = 0, exp: dict | None = None, extra_songs: int = 0) -> bytes:
    """An MMD0/MMD1 module. ``blocks``: ``[(tracks, rows, cells)]``; ``instruments``: instrument bytes (or
    None); ``entries``: ``[(rep words, replen words, volume, transpose)]``; ``exp``: ``iext`` (bytes per
    entry), ``iinfo`` (names), ``songname``, ``anno``, ``rexx`` (bytes kept as stored)."""
    n_slots = len(instruments)
    entries = list(entries or [(0, 1, 64, 0)] * n_slots)
    song = bytearray(788)
    for slot, (rep, replen, volume, transpose) in enumerate(entries):
        struct.pack_into('>HHBBBb', song, slot * 8, rep, replen, 0, 0, volume, transpose)
    struct.pack_into('>HH', song, 504, len(blocks), len(seq))
    song[508:508 + len(seq)] = bytes(seq)
    struct.pack_into('>HbBBB', song, 764, tempo, 0, flags, flags2, speed)
    song[786], song[787] = 64, n_slots
    out = bytearray(52) + song
    pointers = {}

    def put(blob: bytes) -> int:
        if len(out) % 2:
            out.append(0)
        pointers[len(pointers)] = at = len(out)
        out.extend(blob)
        return at

    block_at = put(bytes(4 * len(blocks)))
    for idx, (tracks, rows, cells) in enumerate(blocks):
        struct.pack_into('>I', out, block_at + 4 * idx, put(_block(version, tracks, rows, cells)))
    smpl_at = put(bytes(4 * n_slots)) if n_slots else 0
    for slot, instrument in enumerate(instruments):
        if instrument is not None:
            struct.pack_into('>I', out, smpl_at + 4 * slot, put(instrument))
    exp_at = 0
    if exp is not None:
        exp_at = put(bytes(80))
        if 'iext' in exp:
            size = len(exp['iext'][0])
            struct.pack_into('>IHH', out, exp_at + 4, put(b''.join(exp['iext'])), len(exp['iext']), size)
        if 'iinfo' in exp:
            names = b''.join(name.ljust(42, b'\x00') for name in exp['iinfo'])
            struct.pack_into('>IHH', out, exp_at + 20, put(names), len(exp['iinfo']), 42)
        if 'anno' in exp:
            struct.pack_into('>II', out, exp_at + 12, put(exp['anno']), len(exp['anno']))
        if 'songname' in exp:
            struct.pack_into('>II', out, exp_at + 44, put(exp['songname'] + b'\x00'), len(exp['songname']) + 1)
        if 'rexx' in exp:
            struct.pack_into('>I', out, exp_at + 60, put(exp['rexx']))
    out[:4] = f'MMD{version}'.encode()
    struct.pack_into('>IIIIIII', out, 4, len(out), 52, 0, block_at, 0, smpl_at, 0)
    struct.pack_into('>I', out, 32, exp_at)
    out[51] = extra_songs
    return bytes(out)


def _ext(hold: int = 0, decay: int = 0, finetune: int = 0, pitch: int = 0, flags: int = 0,
         loop: tuple[int, int] | None = None) -> bytes:
    out = struct.pack('>BBBbBBH', hold, decay, 0, finetune, pitch, flags, 0) + bytes(2)
    return out + (struct.pack('>II', *loop) if loop is not None else bytes(8))


PCM = bytes(range(0, 128, 2)) * 2            # 128 bytes


def _rich(version: int = 1) -> bytes:
    """Two blocks, three instruments (a sample, a synth, a sample with a loop in bytes), names and text."""
    cells0 = {(0, 0): (13, 1, 0x0C, 0x40), (0, 1): (25, 3, 0x09, 0x03), (2, 2): (0, 0, 0x0F, 0x7D),
              (4, 3): (1, 1, 0x00, 0x37)}
    cells1 = {(0, 0): (37, 1, 0x0B, 0x00), (3, 1): (0, 0, 0x0D, 0x10)}
    return _mmd(version, [(4, 16, cells0), (4, 32, cells1)], [0, 1, 0], [_sample(PCM), _synth(), _sample(PCM)],
                entries=[(0, 1, 64, 0), (0, 0, 40, 0), (8, 16, 50, -12)],
                exp={'iext': [_ext(1, 2, 3, 0, 0), _ext(), _ext(0, 0, -2, 25, 0x01, (17, 33))],
                     'iinfo': [b'lead', b'synth', b'bass'], 'songname': b'crafted', 'anno': b'hello there',
                     'rexx': b'REXXDATA'})


def _load(data: bytes) -> MEDSong:
    song = MEDSong()
    song._load_data(data)
    return song


def _at(song: MEDSong, sequence_idx: int, channel: int, row: int) -> MEDNote:
    return song.get_note_raw(sequence_idx, row, channel)


def _reload(song: MEDSong) -> MEDSong:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _load(song.to_bytes())


# Detection and loading ---------------------------------------------------------------------

def test_detect_probe_and_load(tmp_path) -> None:
    for version in (0, 1):
        path = tmp_path / f'rich.mmd{version}'
        path.write_bytes(_rich(version))
        assert detect_format(str(path)) == 'med'
        result = probe_file(str(path))
        assert result.supported and result.loader == 'MEDSong' and not result.errors
        assert result.metadata == {'version': f'MMD{version}', 'songname': 'crafted', 'n_channels': 4,
                                   'n_orders': 3, 'n_patterns': 2, 'n_instruments': 3, 'default_speed': 6,
                                   'default_tempo': 125.0}
        song = load_song(str(path))
        assert type(song) is MEDSong and song.version == version
    assert med_header_problem(b'MMD1' + bytes(10)) is not None
    assert "song structure" in med_header_problem(b'MMD1' + bytes(48))


def test_a_damaged_header_is_still_an_octamed_file(tmp_path) -> None:
    data = bytearray(_rich())
    struct.pack_into('>I', data, 8, len(data))                # the song structure is past the end
    path = tmp_path / 'damaged.mmd1'
    path.write_bytes(bytes(data))
    assert detect_format(str(path)) == 'med'
    assert not probe_file(str(path)).supported
    with pytest.raises(NotImplementedError, match='Not an OctaMED module'):
        load_song(str(path))


def test_what_loads() -> None:
    song = _load(_rich())
    assert (song.songname, song.n_channels, song.pattern_seq, [p.n_rows for p in song.patterns]) == \
        ('crafted', 4, [0, 1, 0], [16, 32])
    assert (song.med_tempo, song.default_tempo, song.default_speed) == (33, 125.0, 6)
    cell = _at(song, 0, 0, 0)
    assert isinstance(cell, MEDNote) and (cell.period, cell.instrument_idx, cell.effect) == ('C-5', 1, '0C40')
    assert repr(cell) == 'C-5 01 0C40'
    assert (_at(song, 0, 1, 0).period, _at(song, 0, 3, 4).period) == ('C-6', 'C-4')
    assert _at(song, 0, 3, 4).effect == '0037'                         # an arpeggio
    lead, synth, bass = song.samples[:3]
    assert isinstance(lead, MEDSample) and lead.name == 'lead' and lead.waveform.tobytes() == PCM
    assert (lead.hold, lead.decay, lead.finetune, lead.volume) == (1, 2, 3, 64)
    assert synth.is_opaque and len(synth.waveform) == 0 and synth.instrument_type == -1
    assert (bass.name, bass.transpose, bass.finetune, bass.default_pitch) == ('bass', -12, 14, 25)
    assert (bass.repeat_point, bass.repeat_len) == (17, 33)                   # in bytes: the extension's
    assert synth.synth is not None and not any('synthetic' in w for w in song.load_warnings)   # read (#191)


def test_loops_in_words_unless_the_extension_holds_bytes() -> None:
    data = _mmd(1, [(4, 4, {})], [0], [_sample(PCM)], entries=[(8, 16, 64, 0)])
    smp = _load(data).samples[0]
    assert (smp.repeat_point, smp.repeat_len) == (16, 32)
    data = _mmd(1, [(4, 4, {})], [0], [_sample(PCM)], entries=[(8, 16, 64, 0)], exp={'iext': [_ext()[:6]]})
    assert _load(data).samples[0].repeat_len == 0                             # the flag says it does not loop


# Saving ------------------------------------------------------------------------------------

@pytest.mark.parametrize('version', [0, 1])
def test_an_unchanged_file_saves_byte_for_byte(version) -> None:
    data = _rich(version)
    song = _load(data)
    song.get_song_duration()
    song.to_ascii()
    for smp in song.samples:
        smp.waveform
    assert song.to_bytes() == data


def test_edits_that_keep_the_layout_are_written_in_place() -> None:
    data = _rich()
    song = _load(data)
    song.set_note(0, 2, 5, 3, 'E-5', '0C20')
    song.set_sample_name(1, 'lead2')
    song.samples[0].volume = 33
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = song.to_bytes()
    assert len(out) == len(data) and b'REXXDATA' in out and b'hello there' in out
    back = _load(out)
    assert back.diff(song) == [] and back.samples[0].name == 'lead2'
    assert sum(a != b for a, b in zip(out, data)) <= 8


def test_other_edits_store_the_file_anew() -> None:
    song = _load(_rich())
    song.add_pattern(8)
    song.set_note(3, 0, 1, 1, 'G-5', '0906')
    with pytest.warns(UserWarning, match='ARexx'):
        out = song.to_bytes()
    assert b'REXXDATA' not in out and b'hello there' in out and struct.unpack_from('>I', out, 4)[0] == len(out)
    back = _load(out)
    assert back.diff(song) == [] and back.samples[1].is_opaque
    assert back.to_bytes() == out                                            # nodmod's own output is stable
    assert _synth() in out                                                    # the synth, as stored


@pytest.mark.parametrize('version', [0, 1])
def test_a_new_song_round_trips(version) -> None:
    song = MEDSong()
    song.version = version
    song.songname = 'new'
    song.set_n_channels(6)
    song.add_pattern(100)
    idx, _ = song.load_sample_from_raw([0.5, -0.5] * 40)
    song.set_sample_name(idx, 'square')
    song.set_sample_transpose(idx, 3)
    song.set_sample_loop(idx, 3, 21)                          # odd: stored in bytes
    song.samples[idx - 1].hold, song.samples[idx - 1].decay = 4, 5
    song.set_note(0, 0, 0, idx, 'C-4', '0C64')
    song.set_note(1, 5, 99, 35, 'D-9', '0F90')
    song.set_default_speed(3)
    song.set_default_tempo(140)
    first = song.to_bytes()
    back = _load(first)
    assert back.diff(song) == [] and back.version == version and back.songname == 'new'
    assert (back.samples[0].repeat_point, back.samples[0].repeat_len) == (3, 21)
    assert back.to_bytes() == first
    assert back.get_song_duration() == pytest.approx(song.get_song_duration())


def test_the_version_can_change() -> None:
    mmd0 = _load(_rich(0))
    mmd0.version = 1
    back = _reload(mmd0)
    assert back.version == 1 and back.diff(mmd0) == []
    mmd1 = _load(_rich(1))
    mmd1.set_effect(0, 0, 1, '1D04')
    mmd1.version = 0
    with pytest.raises(ValueError, match='MMD0 cells store commands 00-0F'):
        mmd1.to_bytes()


def test_notes_past_b9_load_without_a_note_and_save_as_stored() -> None:
    data = _mmd(1, [(4, 4, {(0, 0): (80, 1, 0x0C, 0x20)})], [0], [_sample(PCM)])
    song = _load(data)
    assert _at(song, 0, 0, 0).period == '' and _at(song, 0, 0, 0).effect == '0C20'
    assert any('past B-9' in w for w in song.load_warnings)
    assert song.to_bytes() == data
    song.set_effect(0, 0, 0, '0C30')
    assert _load(song.to_bytes()).get_note_raw(0, 0, 0).effect == '0C30'


def test_mmd0_cells_store_six_bit_instruments() -> None:
    song = MEDSong()
    song.version = 0
    song.set_note(0, 0, 0, 51, 'D-9', '0F05')
    back = _reload(song)
    assert (_at(back, 0, 0, 0).instrument_idx, _at(back, 0, 0, 0).period) == (51, 'D-9')


def test_synthetic_and_hybrid_instruments_are_kept_until_given_a_waveform() -> None:
    data = _mmd(1, [(4, 4, {(0, 0): (13, 2, 0, 0)})], [0], [_synth(3), _synth(2, hybrid=True)])
    song = _load(data)
    assert [s.is_opaque for s in song.samples[:2]] == [True, True]
    assert song.samples[1].instrument_type == -2 and song.to_bytes() == data
    song.set_sample_pcm(1, PCM)
    back = _reload(song)
    assert not back.samples[0].is_opaque and back.samples[0].waveform.tobytes() == PCM
    assert back.samples[0].instrument_type == 0 and back.samples[1].is_opaque


def test_multi_octave_instruments() -> None:
    pcm = bytes(range(124))                                   # 5 octaves: 4 + 8 + 16 + 32 + 64 bytes
    data = _mmd(1, [(4, 4, {})], [0], [_sample(pcm, kind=1)])
    song = _load(data)
    assert song.samples[0].instrument_type == 1 and song.samples[0].waveform.tobytes() == pcm
    song.samples[0].volume = 10
    assert _reload(song).samples[0].instrument_type == 1      # unchanged data: still 5 octaves
    song.set_sample_pcm(1, bytes(100))                        # no longer splits into its octaves
    assert _reload(song).samples[0].instrument_type == 0


def test_other_songs_are_kept_in_place_only() -> None:
    data = _mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={}, extra_songs=2)
    song = _load(data)
    assert any('2 more song(s)' in w for w in song.load_warnings)
    song.set_note(0, 0, 0, 1, 'C-5')
    assert song.to_bytes()[51] == 2
    song.add_pattern(4)
    with pytest.warns(UserWarning, match="other songs"):
        assert song.to_bytes()[51] == 0


def test_text_outside_latin1_warns_on_save() -> None:
    song = MEDSong()
    song.songname = 'sóng ✓'
    with pytest.warns(UserWarning, match='Song name'):
        out = song.to_bytes()
    assert _load(out).songname == 'sóng ?'


# Validation ---------------------------------------------------------------------------------

def test_limits_are_checked_when_edited() -> None:
    song = MEDSong()
    with pytest.raises(ValueError, match='1-64 tracks'):
        song.set_n_channels(65)
    with pytest.raises(ValueError, match='1-3200 rows'):
        song.add_pattern(3201)
    with pytest.raises(ValueError):
        song.set_default_speed(33)
    with pytest.raises(ValueError, match='C-4 to B-9'):
        song.set_note(0, 0, 0, 1, 'B-3')
    with pytest.raises(ValueError, match='four hex digits'):
        song.set_effect(0, 0, 0, 'F06')
    with pytest.raises(ValueError, match='at most 40'):
        song.set_sample_name(1, 'x' * 41)
    with pytest.raises(ValueError):
        song.set_sample_transpose(1, 128)
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 64, 'C-5')
    with pytest.raises((TypeError, ValueError)):
        song.set_note(0, 0, 0, True, 'C-5')
    with pytest.raises((TypeError, ValueError)):
        song.set_sample_loop(1, 1.0, 2)
    song.version = 0
    with pytest.raises(ValueError, match='1-16 tracks'):
        song.set_n_channels(17)
    with pytest.raises(ValueError, match='1-256 rows'):
        song.add_pattern(257)
    with pytest.raises(ValueError, match='C-4 to D-9'):
        song.set_note(0, 0, 0, 1, 'D#9')
    with pytest.raises(ValueError, match='commands 00-0F'):
        song.set_effect(0, 0, 0, '1D04')
    with pytest.raises(ValueError, match='row 0 only'):
        song.set_pattern_break(0, 0, 0, 4)
    song.set_pattern_break(0, 0, 0, 0)
    assert _at(song, 0, 0, 0).effect == '0F00'


# Effects and timing -------------------------------------------------------------------------

def test_decode_effect_names_med_commands() -> None:
    names = {e: (decode_effect(e, 'med').name, decode_effect(e, 'med').value)
             for e in ('0906', '0F00', '0F7D', '0FF1', '0B02', '1D10', '1603', '1E02', '0C40', '1F30', '1F03',
                       '1F23', '0C4A', '0C99')}
    assert names == {'0906': ('speed', 6), '0F00': ('next_pattern', 0), '0F7D': ('tempo', 125),
                     '0FF1': ('play_twice', None), '0B02': ('position_jump', 2), '1D10': ('pattern_break', 16),
                     '1603': ('pattern_loop', 3), '1E02': ('pattern_delay', 2), '0C40': ('volume', 40),
                     '1F30': ('note_delay', 3), '1F03': ('retrigger', 3), '1F23': ('note_delay_and_retrigger', 0x23),
                     '0C4A': ('volume', 50), '0C99': (None, None)}


def test_tempo_modes() -> None:
    assert tempo_to_bpm(33) == pytest.approx(125)
    assert tempo_to_bpm(5) == pytest.approx(6 * 1773447 / 14500 / 5)          # SoundTracker-compatible
    assert tempo_to_bpm(3, flags=0x40) == 152                                   # 8-channel mode
    assert tempo_to_bpm(120, flags2=0x23) == 120 and tempo_to_bpm(60, flags2=0x27) == 120   # BPM mode
    assert tempo_to_bpm(5, flags2=0x20) == 111.5
    assert tempo_to_bpm(5, flags2=0x80) == 157.86                               # mixing mode
    song = MEDSong()
    song.set_default_tempo(140)
    assert song.med_tempo == 37 and song.default_tempo == pytest.approx(37 / 0.264)
    song.flags2 = 0x23
    song.set_default_tempo(140)
    assert song.med_tempo == 140
    song.set_tempo(0, 0, 0, 150)
    assert _at(song, 0, 0, 0).effect == '0F96' and song.get_bpm('0F96') == 150
    assert MEDSong.get_ticks_per_row('0920') == 32 and MEDSong.get_ticks_per_row('0921') is None


ROW = 6 * 2.5 / 125            # a row at speed 6, 125 BPM (MED's default: tempo 33)


def _timed(cells, *, rows: int = 64, blocks: int = 1, seq=None, flags: int = 0, flags2: int = 0,
           tempo: int = 33, version: int = 1) -> float:
    """``cells``: ``[(block, track, row, effect)]``."""
    song = MEDSong()
    song.version = version
    song.flags, song.flags2, song.med_tempo = flags, flags2, tempo
    song.resize_pattern(0, rows)
    for _ in range(blocks - 1):
        song.add_pattern(rows)
    if seq is not None:
        song.set_sequence(seq)
    for block, track, row, effect in cells:
        song.patterns[block].data[track][row].effect = effect
    song.invalidate_caches()
    return _reload(song).get_song_duration()


@pytest.mark.parametrize('flags, flags2, tempo, bpm', [
    (0, 0, 33, 125), (0, 0, 5, 6 * 1773447 / 14500 / 5), (0x40, 0, 3, 152), (0, 0x23, 120, 120),
    (0, 0x27, 60, 120), (0, 0x20, 5, 111.5), (0, 0x80, 5, 157.86), (0, 0, 0, 125), (0, 0, 2000, 2000 / 0.264)])
def test_the_header_tempo(flags, flags2, tempo, bpm) -> None:
    assert _timed([], flags=flags, flags2=flags2, tempo=tempo) == pytest.approx(64 * 6 * 2.5 / bpm)


# Durations openmpt123 reports for these (at 125 BPM its ticks are exact).
@pytest.mark.parametrize('cells, kwargs, expected', [
    ([(0, 1, 4, '0F7D')], {}, 4 * ROW + 60 * 6 * 2.5 / 473),                  # 125 / 0.264, rounded
    ([(0, 1, 4, '0F01')], {}, 4 * ROW + 60 * 6 * 2.5 / 112),                  # 1 and 2 play at 112
    ([(0, 1, 4, '0F03')], {}, 4 * ROW + 60 * 6 * 2.5 / 245),                  # SoundTracker-compatible
    ([(0, 1, 4, '0FF0')], {'flags2': 0x2F}, None),                            # 960 BPM: see below
    ([(0, 0, 0, '0901'), (0, 1, 10, '0920'), (0, 1, 20, '0921'), (0, 1, 30, '0903')], {}, 15.04),
    ([(0, 0, 8, '0F00'), (1, 0, 4, '1D05'), (2, 2, 20, '1D40'), (3, 3, 3, '0B04')],
     {'rows': 32, 'blocks': 4, 'seq': [0, 1, 2, 3, 1]}, 4.68),
    ([(0, 0, 4, '1600'), (0, 0, 8, '1603'), (0, 1, 10, '1602'), (1, 1, 12, '1612')],
     {'rows': 32, 'blocks': 2}, 35.52),
    ([(0, 0, 2, '1E03'), (0, 1, 2, '1E01'), (0, 2, 5, '1E20')], {'rows': 32}, 5.76),
    ([(0, 0, 4, '1600'), (0, 1, 6, '1E02'), (0, 0, 6, '1602')], {'rows': 32}, 5.04),
    ([(0, 0, 2, '1600'), (0, 0, 4, '1601'), (0, 1, 5, '0B01'), (1, 0, 2, '1602')],
     {'rows': 16, 'blocks': 2}, 3.24),
    ([(0, 0, 4, '0B02'), (0, 1, 4, '1D03')], {'rows': 16, 'blocks': 3}, 2.16),
    ([(0, 0, 3, '0FFE'), (0, 1, 4, '0FFF')], {'rows': 16}, 16 * ROW),       # end of song is ignored
])
def test_how_commands_play(cells, kwargs, expected) -> None:
    if expected is None:
        expected = 4 * 6 * 2.5 / 132 + 60 * 6 * 2.5 / 960          # BPM mode, 16 rows per beat: 33 is 132 BPM
    assert _timed(cells, **kwargs) == pytest.approx(expected)


@pytest.mark.parametrize('after, bpm', [('', 960), ('0C20', 960), ('0110', 960), ('0A0F', 960), ('0500', 960),
                                         ('1A02', 960), ('0A12', 255), ('0510', 255), ('0D10', 960)])
def test_tempos_past_255_bpm_need_the_next_row(after, bpm) -> None:
    row = 6 * 2.5 / 132                      # BPM mode, 16 rows per beat: tempo 33 plays at 132 BPM
    cells = [(0, 1, 4, '0FF0')] + ([(0, 1, 5, after)] if after else [])
    assert _timed(cells, flags2=0x2F) == pytest.approx(4 * row + 60 * 6 * 2.5 / bpm)
    assert _timed([(0, 1, 63, '0FF0')], flags2=0x2F) == pytest.approx(63 * row + 6 * 2.5 / 255)   # last row


def test_mmd0_timing() -> None:
    assert _timed([(0, 1, 4, '0F90')], version=0) == pytest.approx(4 * ROW + 60 * 6 * 2.5 / 545)


def test_missing_blocks_are_skipped() -> None:
    data = bytearray(_mmd(1, [(4, 16, {}), (4, 32, {})], [0, 1, 0], [_sample(PCM)]))
    struct.pack_into('>I', data, 840 + 4, 0)                 # block 1 is not stored
    song = _load(bytes(data))
    assert song.get_song_duration() == pytest.approx(32 * ROW)
    assert song.to_bytes() == bytes(data)


def test_scale_tempo_and_volume() -> None:
    song = MEDSong()
    song.set_effect(0, 0, 8, '0F40')
    before = song.get_song_duration()
    assert song.scale_tempo(2) == []
    assert (song.med_tempo, _at(song, 0, 0, 8).effect) == (66, '0F80')
    assert song.get_song_duration() == pytest.approx(before / 2, rel=0.01)
    song.set_effect(0, 0, 9, '0FF0')                       # 909 BPM: twice that is past 1000
    with pytest.raises(ValueError, match='0FF0'):
        song.scale_tempo(2)
    song = MEDSong()
    song.set_volume(0, 0, 0, 64)
    assert _at(song, 0, 0, 0).effect == '0C64'                       # decimal digits
    song.scale_volume(0.5, channel=0)
    assert _at(song, 0, 0, 0).effect == '0C32'
    song.flags |= 0x10                                                        # hexadecimal volumes
    song.set_volume(0, 0, 1, 64)
    assert _at(song, 0, 0, 1).effect == '0C40'


def test_the_song_api_works_on_a_loaded_file() -> None:
    song = _load(_rich())
    assert song.get_song_info()['duration_seconds'] == pytest.approx(song.get_song_duration())
    assert song.view() is not None and isinstance(song.to_ascii(), str)
    assert song.get_effective_row_count(0) == 16
    rows = list(song.iter_playback_rows())
    assert [row.sequence_idx for row in rows[:1]] == [0] and len(rows) == 17      # 0B00 jumps back
    assert song.validate_samples() is None
    song.transpose(2)
    assert _at(song, 0, 0, 0).period == 'D-5'
    assert song.get_sample_duration(1) > 0
    song.remove_unused_samples()
    other = MEDSong()
    assert other.copy_sample_from(song, 1) == 1 and other.samples[0].waveform.tobytes() == PCM
    assert _reload(song).diff(song) == []


# Damaged files -------------------------------------------------------------------------------

def test_damaged_files_load_or_refuse() -> None:
    sources = [_rich(0), _rich(1)]
    variants = [src[:end] for src in sources for end in range(0, len(src), 7)]
    rnd = random.Random(53)
    for source in sources:
        for _ in range(300):
            damaged = bytearray(source)
            for _ in range(rnd.randrange(1, 6)):
                damaged[rnd.randrange(4, len(source))] = rnd.randrange(256)
            variants.append(bytes(damaged))
    for variant in variants:
        probe_bytes(variant)
        try:
            song = _load(variant)
        except NotImplementedError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.get_song_duration()
            for sample in song.samples:
                sample.waveform
            try:
                out = song.to_bytes()
            except ValueError:                   # a value the file holds but OctaMED cannot
                continue
            assert _load(out).to_bytes() == out


def test_huge_lengths_are_cut_to_the_file() -> None:
    data = bytearray(_mmd(1, [(4, 4, {})], [0], [_sample(PCM), _sample(PCM, kind=0x30)]))
    at = struct.unpack_from('>I', data, struct.unpack_from('>I', data, 24)[0] + 4)[0]
    struct.pack_into('>I', data, at, 0x7FFFFFF0)              # a 16-bit stereo sample claiming 4 GiB
    song = _load(bytes(data))
    assert any('claims' in w for w in song.load_warnings) and song.to_bytes() == bytes(data)
    frames = song.samples[1]._frame_count()
    song.add_pattern(4)
    out = song.to_bytes()
    # (the frames the file holds of its left channel, and as many zeros for its right one)
    assert len(out) < 2 * len(data) and _load(out).samples[1]._frame_count() == frames


# Placeholder blocks (an order naming a block the file lacks) ------------------------------------------------

def _with_placeholder() -> MEDSong:
    song = MEDSong()
    pat = song._new_pattern(64)
    pat._med_missing = True
    song.patterns.append(pat)
    song.set_sequence([0, 1])
    return song


def test_placeholder_written_into_stays_played_once_cleared() -> None:
    song = _with_placeholder()
    assert song.get_effective_row_count(1) == 0
    song.set_note(1, 0, 0, 1, 'C-5')
    song.clear_pattern(1)
    assert song.get_effective_row_count(1) == 64
    reloaded = MEDSong()
    reloaded.load(io.BytesIO(song.to_bytes()))
    assert len(reloaded.patterns) == 2 and reloaded.get_effective_row_count(1) == 64


def test_copies_of_a_placeholder_are_played() -> None:
    song = _with_placeholder()
    song.duplicate_pattern(1)
    assert [song.get_effective_row_count(i) for i in range(3)] == [64, 0, 64]
    song = _with_placeholder()
    song.insert_pattern(1)
    assert [song.get_effective_row_count(i) for i in range(3)] == [64, 0, 64]


def test_placeholder_left_untouched_stays_skipped() -> None:
    song = _with_placeholder()
    song.set_note(0, 0, 0, 1, 'C-5')
    song.resize_pattern(1, 64)          # the rows it has: no change
    assert song.get_effective_row_count(1) == 0
    reloaded = MEDSong()
    reloaded.load(io.BytesIO(song.to_bytes()))
    assert reloaded.get_effective_row_count(1) == 0  # the file still lacks it: skipped again


# v1.2.3 audit: copies, channels, empty songs, packed files, save-time checks (#266) -----------------

def test_opaque_instruments_survive_copies_and_compaction() -> None:
    src = _load(_mmd(1, [(4, 4, {})], [0], [_synth(3)]))
    dst = MEDSong()
    dst.copy_sample_from(src, 1, 1)
    back = _reload(dst)
    assert back.samples[0].is_opaque and back.samples[0].instrument_type == -1
    song = _load(_mmd(1, [(4, 4, {(0, 0): (13, 2, 0, 0)})], [0], [None, _synth(2)]))
    song.remove_unused_samples()
    back = _reload(song)
    assert back.samples[0].is_opaque and _at(back, 0, 0, 0).instrument_idx == 1


def test_blocks_copied_between_mmd0_and_mmd1_songs() -> None:
    cells = {(0, 0): (13, 1, 0x0C, 0x20), (1, 2): (25, 2, 0x09, 0x03)}
    for src_version, dst_version in ((0, 1), (1, 0)):
        src = _load(_mmd(src_version, [(4, 4, cells)], [0], [_sample(PCM)]))
        for materialize in (False, True):
            dst = _load(_mmd(dst_version, [(4, 2, {})], [0], [_sample(PCM)]))
            idx = dst.copy_pattern_from(src, 0)
            if materialize:
                dst.patterns[idx].data
            back = _reload(dst)
            assert [repr(_at(back, 1, ch, row)) for ch, row in ((0, 0), (2, 1))] == ['C-5 01 0C20', 'C-6 02 0903']


def test_a_wider_block_copied_keeps_the_song_width() -> None:
    src = _load(_mmd(1, [(8, 4, {(0, 0): (13, 1, 0, 0)})], [0], [_sample(PCM)]))
    dst = MEDSong()
    dst.copy_pattern_from(src, 0)
    back = _reload(dst)
    assert back.n_channels == 4 and back.diff(dst) == []


def test_removing_the_only_track_of_a_block_keeps_one() -> None:
    song = _load(_mmd(1, [(1, 4, {}), (4, 4, {(0, 3): (13, 1, 0, 0)})], [0, 1], [_sample(PCM)]))
    song.remove_channel(0)
    back = _reload(song)
    assert back._unplayable == [] and back.get_effective_row_count(0) == 4


def test_a_song_without_blocks_saves_a_file_that_loads() -> None:
    song = MEDSong()
    song.remove_all_patterns(False)
    out = song.to_bytes()
    assert med_header_problem(out) is None and _load(out).patterns == []
    assert load_song_from_bytes(out).patterns == []


def test_damaged_packed_files_probe_as_damaged_octamed_files() -> None:
    result = probe_bytes(b'MMDC' + struct.pack('>I', 12345) + bytes(range(100)))
    assert (result.detected_format, result.supported) == ('med', False)
    assert 'Not an OctaMED module' in result.errors[0]


@pytest.mark.parametrize('edit, error', [
    (lambda s: setattr(s, 'version', True), ValueError),
    (lambda s: setattr(s, 'version', 1.0), ValueError),
    (lambda s: (setattr(s.samples[0], 'repeat_point', 2 ** 32), setattr(s.samples[0], 'repeat_len', 10)), ValueError),
    (lambda s: setattr(s.samples[0], 'repeat_len', 2 ** 32), ValueError),
    (lambda s: setattr(s.samples[0], 'instrument_type', 0.0), TypeError),
    (lambda s: setattr(s.samples[0], 'instrument_type', True), TypeError),
    (lambda s: setattr(s.samples[0], 'waveform', [1000]), ValueError),
])
def test_bad_values_fail_cleanly_on_save(edit, error) -> None:
    song = _load(_rich())
    edit(song)
    with pytest.raises(error):
        song.to_bytes()


# v1.2.3 audit: loops, track counts, sample state, short structures, probes, extensions (#267) -------------

def test_a_two_byte_loop_is_stored_in_bytes() -> None:
    song = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)]))
    song.set_sample_loop(1, 0, 2)
    assert (song.samples[0].repeat_point, song.samples[0].repeat_len) == (0, 2)
    back = _reload(song)
    assert (back.samples[0].repeat_point, back.samples[0].repeat_len) == (0, 2)


def test_mmd0_files_hold_16_tracks_even_when_loaded_wider() -> None:
    song = _load(_mmd(1, [(32, 4, {(0, 31): (13, 1, 0, 0)})], [0], [_sample(PCM)]))
    assert song.to_bytes()
    song.version = 0
    with pytest.raises(ValueError, match='16 tracks'):
        song.to_bytes()


@pytest.mark.parametrize('grow', [lambda s: s.set_n_channels(8), lambda s: s.add_channel(4)])
def test_added_channels_are_kept_when_empty(grow) -> None:
    song = _load(_mmd(1, [(4, 4, {(0, 0): (13, 1, 0, 0)}), (2, 4, {})], [0, 1], [_sample(PCM)]))
    grow(song)
    back = _reload(song)
    assert back.n_channels == 8 and back.diff(song) == []


def test_sample_data_makes_a_plain_sample() -> None:
    song = _load(_mmd(1, [(4, 4, {})], [0], [_synth(2), _sample(bytes(124), kind=1)]))
    song.set_sample_pcm(1, PCM)
    assert song.samples[0].instrument_type == 0 and not song.samples[0].is_opaque
    song.samples[0].waveform = array.array('b')
    assert not song.samples[0].is_opaque                     # an empty slot now, not the synth again
    song.set_sample_pcm(2, bytes(100))                       # no longer splits into 5 octaves
    assert song.samples[1].instrument_type == 0
    back = _reload(song)
    assert back.diff(song) == [] and back.samples[1].instrument_type == 0


def test_a_changed_instrument_type_is_saved_in_place() -> None:
    song = _load(_mmd(1, [(4, 4, {})], [0], [_sample(bytes(124))]))
    song.samples[0].instrument_type = 1                      # 124 bytes split into 5 octaves
    out = song.to_bytes()
    assert len(out) == len(_mmd(1, [(4, 4, {})], [0], [_sample(bytes(124))])) and _load(out).samples[0].instrument_type == 1


def test_a_one_word_synth_waveform_at_the_end_of_the_file() -> None:
    head = bytearray(struct.pack('>Ih', 0, -1) + bytes(272))
    struct.pack_into('>H', head, 20, 1)
    synth = bytes(head) + struct.pack('>I', 282) + struct.pack('>H', 1) + b'\x01\x02'
    data = _mmd(1, [(4, 4, {})], [0], [synth])
    assert data.endswith(synth)
    song = _load(data)
    assert song.samples[0]._med_extent == len(synth) and song.to_bytes() == data
    song.add_pattern(4)
    assert _load(song.to_bytes()).samples[0]._med_opaque == synth


def test_an_expansion_structure_cut_short_by_the_end_of_the_file() -> None:
    full = _mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={})
    exp_at = struct.unpack_from('>I', full, 32)[0]
    assert exp_at + 80 == len(full)
    data = full[:exp_at + 52]
    assert med_header_problem(data) is None and probe_bytes(data).supported
    song = _load(data)
    assert song.to_bytes() == data
    song.songname = 'named'
    assert _reload(song).songname == 'named'


def test_probe_reports_what_load_reads() -> None:
    data = bytearray(_mmd(1, [(6, 4, {}), (4, 4, {})], [0, 1], [_sample(PCM)], tempo=0,
                          exp={'songname': b'title'}))
    blockarr = struct.unpack_from('>I', data, 16)[0]
    struct.pack_into('>I', data, blockarr, 4)                 # block 0 points into the header
    exp_at = struct.unpack_from('>I', data, 32)[0]
    for name_at in (struct.unpack_from('>I', data, exp_at + 44)[0], 8):
        struct.pack_into('>I', data, exp_at + 44, name_at)
        meta, song = probe_bytes(bytes(data)).metadata, _load(bytes(data))
        assert (meta['n_channels'], meta['songname'], meta['default_tempo']) == \
            (song.n_channels, song.songname, song.default_tempo)
    assert meta['default_tempo'] == 125.0 and meta['songname'] == ''


def test_settings_of_instruments_past_the_stored_count_are_kept() -> None:
    song = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)]))
    song.samples[4].midi_channel = 3
    song.samples[5].hold = 7
    back = _reload(song)
    assert back.samples[4].midi_channel == 3 and back.samples[5].hold == 7


def test_damaged_entry_sizes_do_not_grow_a_new_file() -> None:
    data = bytearray(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={'iext': [_ext(1)], 'iinfo': [b'x']}))
    exp_at = struct.unpack_from('>I', data, 32)[0]
    struct.pack_into('>HH', data, exp_at + 8, 1, 0xFFFF)
    struct.pack_into('>HH', data, exp_at + 24, 1, 0xFFFF)
    song = _load(bytes(data))
    assert song.to_bytes() == bytes(data)
    song.add_pattern(4)
    with pytest.warns(UserWarning, match='past 64'):
        out = song.to_bytes()
    assert len(out) < len(data) + 300 and _load(out).samples[0].hold == 1


def test_names_longer_than_the_stored_entries() -> None:
    data = bytearray(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={'iinfo': [b'abc']}))
    exp_at = struct.unpack_from('>I', data, 32)[0]
    struct.pack_into('>H', data, exp_at + 26, 20)            # 20-byte entries
    song = _load(bytes(data))
    song.set_sample_name(1, 'a name of thirty characters ok')
    assert _reload(song).samples[0].name == 'a name of thirty characters ok'


def test_long_mmd1_blocks_save_while_unchanged() -> None:
    song = _load(_mmd(1, [(1, 3300, {(0, 0): (13, 1, 0, 0)})], [0], [_sample(PCM)]))
    assert song.patterns[0].n_rows == 3300 and _load(song.to_bytes()).patterns[0].n_rows == 3300


def test_unplayable_blocks_follow_renumbering() -> None:
    data = bytearray(_mmd(1, [(4, 4, {}), (4, 4, {}), (4, 4, {})], [0, 2], [_sample(PCM)]))
    block2 = struct.unpack_from('>I', data, struct.unpack_from('>I', data, 16)[0] + 8)[0]
    struct.pack_into('>H', data, block2, 0)                  # 0 tracks: cannot be played
    song = _load(bytes(data))
    assert song._unplayable == [2]
    song.remove_unused_patterns()
    assert song._unplayable == [1]


def test_diff_sees_stored_instruments_and_the_song_transpose() -> None:
    a = _load(_mmd(1, [(4, 4, {})], [0], [_synth(2)]))
    b = _load(_mmd(1, [(4, 4, {})], [0], [_synth(3)]))
    assert any(d.field.startswith('synths[0].waveforms') for d in a.diff(b))       # (read since #191)
    a.play_transpose = -3
    assert _reload(a).play_transpose == -3 and any(d.field == 'play_transpose' for d in a.diff(b))
    assert a.view().n_samples == 1 and len(list(a.iter_samples(include_empty=False))) == 1


def test_sample_settings_and_channels_refuse_bools_and_floats() -> None:
    song = _load(_rich())
    for call in (lambda: song.set_sample_volume(1, True), lambda: song.set_sample_volume(1, 10.5),
                 lambda: song.set_sample_finetune(1, True), lambda: song.set_sample_finetune(1, 1.5)):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(TypeError):
        song.remove_channel(True)


def test_track_volumes_follow_their_channels() -> None:
    data = bytearray(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)]))
    data[52 + 770:52 + 774] = bytes([10, 20, 30, 40])
    song = _load(bytes(data))
    song.swap_channels(0, 1)
    song.remove_channel(1)
    out = _reload(song).to_bytes()
    assert list(out[52 + 770:52 + 775]) == [20, 30, 40, 0, 0]


def test_an_untouched_save_leaves_samples_undecoded() -> None:
    song = _load(_rich())
    assert '_pending' in song.samples[0].__dict__
    song.to_bytes()
    assert '_pending' in song.samples[0].__dict__


def test_data_pending_from_another_decoder_is_not_the_loaded_data() -> None:
    song = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)]))
    smp = song.samples[0]
    smp._pending = (lambda body: (array.array('b', bytes(len(body))),), (smp._med_body,), len(PCM))
    assert _reload(song).samples[0].waveform.tobytes() == bytes(len(PCM))


# v1.2.3 audit: volumes, breaks, tempo scaling, tempos past 255 BPM, effect names (#268) ------------------

def test_scale_volume_on_a_channel_scales_stored_instruments() -> None:
    song = _load(_mmd(1, [(4, 4, {(0, 0): (13, 1, 0, 0), (1, 1): (13, 2, 0, 0)})], [0], [_synth(2), _sample(PCM)],
                      entries=[(0, 1, 40, 0), (0, 1, 40, 0)]))
    song.scale_volume(0.5, channel=0)
    assert [smp.volume for smp in song.samples[:2]] == [20, 40]


def test_scale_volume_slides() -> None:
    song = _load(_mmd(1, [(4, 4, {(0, 0): (0, 0, 0x05, 0x40), (1, 0): (0, 0, 0x06, 0x08),
                                  (2, 0): (0, 0, 0x1A, 0x20), (3, 0): (0, 0, 0x1B, 0x04)})], [0], [_sample(PCM)]))
    song.scale_volume(1.0, channel=0)
    assert [_at(song, 0, 0, row).effect for row in range(4)] == ['0540', '0608', '1A20', '1B04']
    song.scale_volume(0.5, channel=0)
    assert [_at(song, 0, 0, row).effect for row in range(4)] == ['0520', '0604', '1A08', '1B02']


def test_a_pattern_break_replaces_0f00() -> None:
    song = _load(_mmd(1, [(4, 4, {(0, 0): (0, 0, 0x0F, 0x00)})], [0], [_sample(PCM)]))
    song.set_pattern_break(0, 0, 0, 5)
    assert _at(song, 0, 0, 0).effect == '1D05'


def test_scale_tempo_by_one_changes_nothing() -> None:
    song = _load(_mmd(1, [(4, 4, {(0, 0): (0, 0, 0x0F, 0x01), (1, 1): (0, 0, 0x0F, 0x02)})], [0], [_sample(PCM)],
                      tempo=200, flags2=0x3F))                      # 1600 BPM
    before = song.to_bytes()
    assert song.scale_tempo(1.0) == [] and song.to_bytes() == before


def test_scale_tempo_keeps_to_the_tempo_mode() -> None:
    song = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], tempo=3, flags=0x40))    # 8-channel mode: 99-179 BPM
    with pytest.raises(ValueError, match='starting tempo'):
        song.scale_tempo(2)
    cells = {(row, 0): (0, 0, 0x0F, 0xF0) for row in range(0, 14, 2)}
    song = _load(_mmd(1, [(4, 14, cells)], [0], [_sample(PCM)], flags2=0x20))     # BPM mode, 1 row per beat
    with pytest.raises(ValueError, match='and 2 more'):
        song.scale_tempo(3)


def test_scale_tempo_reads_tempos_as_they_play() -> None:
    song = _load(_mmd(1, [(4, 8, {(0, 0): (0, 0, 0x0F, 0x40)})], [0], [_sample(PCM)]))
    song.patterns[0].data[0][0].effect = '0f40'                       # a direct edit, in lower case
    song.scale_tempo(2)
    assert song.get_bpm(_at(song, 0, 0, 0)) == pytest.approx(485, abs=4)
    # 0FF0 (909 BPM) followed by 0A12 plays at 255 BPM: scaled from there
    song = _load(_mmd(1, [(4, 8, {(0, 0): (0, 0, 0x0F, 0xF0), (1, 0): (0, 0, 0x0A, 0x12)})], [0], [_sample(PCM)]))
    song.scale_tempo(0.5)
    assert song.get_bpm(_at(song, 0, 0, 0)) == pytest.approx(127.5, abs=3)


def test_a_slide_repeat_takes_the_low_byte_of_a_fast_tempo() -> None:
    row = 6 * 2.5 / 132
    expected = 4 * row + 60 * 6 * 2.5 / 255                           # openmpt123: 3.979 s
    assert _timed([(0, 1, 4, '0FF0'), (0, 1, 5, '0A00')], flags2=0x2F) == pytest.approx(expected)
    song = _load(_mmd(1, [(4, 64, {(4, 1): (0, 0, 0x0F, 0xF0), (5, 1): (13, 1, 0x0A, 0x00)})], [0],
                      [_sample(PCM)], flags2=0x2F))
    before = song.get_song_duration()
    song.clear_channel_notes(1)
    assert _at(song, 0, 1, 5).period == '' and song.get_song_duration() == pytest.approx(before)
    song = _load(_mmd(1, [(4, 64, {(4, 1): (0, 0, 0x0F, 0xF0), (5, 1): (13, 1, 0x0A, 0x00)})], [0],
                      [_sample(PCM)], flags2=0x2F))
    song.set_channel_enabled(1, False)
    assert song.get_song_duration() == pytest.approx(before)


def test_med_effect_names_and_volumes() -> None:
    assert decode_effect('0C64', 'mmd0').value == 64 and decode_effect('0906', '.MMD1').name == 'speed'
    assert format_named_effect('med', 'volume', 64) == '0C64'
    assert format_named_effect('med', 'note_delay_and_retrigger', 0x23) == '1F23'
    song = _load(_mmd(1, [(4, 4, {(0, 0): (0, 0, 0x0C, 0x40)})], [0], [_sample(PCM)], flags=0x10))  # hex volumes
    info = song.decode_effect('0C40')
    assert (info.name, info.value) == ('hex_volume', 0x40)
    assert [(v.name, v.value) for v in song.iter_effects() if v.command == '0C'] == [('hex_volume', 0x40)]
    song.set_volume(0, 0, 1, 48)
    assert _at(song, 0, 0, 1).effect == '0C30'
    song.flags = 0
    song.set_volume(0, 0, 1, 48)
    assert _at(song, 0, 0, 1).effect == '0C48'


def test_malformed_effects_are_not_global() -> None:
    song = MEDSong()
    assert song._global_effect_kind('0FZZ') == '' and song._global_effect_kind('09ZZ') == ''
    assert song.get_bpm('0FZZ') is None and song.get_ticks_per_row('09ZZ') is None


# MMD2 and MMD3 (#190) -----------------------------------------------------------------------

def _mmd23(version: int, blocks, sequences, sections, instruments=(), *, tempo: int = 33, speed: int = 6,
           flags: int = 0, flags2: int = 0, track_vols=None, track_pans=None) -> bytes:
    """An MMD2/MMD3 module. ``blocks``: ``[(tracks, rows, cells, pages, cmdext)]`` (``pages``: a
    ``{(row, track): (command, param)}`` per command page; ``cmdext``: None, or a byte per cell of the
    block and of each page); ``sequences``: ``[(name, entries, commands)]`` (``commands``: ``[(offset,
    command, extra bytes)]``); ``sections``: play sequence numbers."""
    n_slots = len(instruments)
    song = bytearray(788)
    for slot in range(n_slots):
        struct.pack_into('>HHBBBb', song, slot * 8, 0, 1, 0, 0, 64, 0)
    tracks = max(block[0] for block in blocks)
    struct.pack_into('>HH', song, 504, len(blocks), len(sections))
    struct.pack_into('>HbBBB', song, 764, tempo, 0, flags, flags2, speed)
    song[786], song[787] = 64, n_slots
    out = bytearray(52) + song

    def put(blob: bytes) -> int:
        if len(out) % 2:
            out.append(0)
        at = len(out)
        out.extend(blob)
        return at

    seq_ptrs = []
    for name, entries, commands in sequences:
        table = b''.join(struct.pack('>HBB', o, c, len(x)) + x for o, c, x in commands)
        cmd_at = put(table + b'\xff\xff\x00\x00') if commands else 0
        seq_ptrs.append(put(name.ljust(32, b'\x00') + struct.pack('>IIH', cmd_at, 0, len(entries))
                            + struct.pack(f'>{len(entries)}H', *entries)))
    seq_table = put(b''.join(struct.pack('>I', at) for at in seq_ptrs))
    section_at = put(struct.pack(f'>{len(sections)}H', *sections))
    vols_at = put(bytes(track_vols if track_vols is not None else [64] * tracks))
    pans_at = put(bytes(value & 0xFF for value in track_pans)) if track_pans is not None else 0
    struct.pack_into('>IIIHHI', out, 52 + 508, seq_table, section_at, vols_at, tracks, len(sequences), pans_at)
    block_at = put(bytes(4 * len(blocks)))
    for idx, (n, rows, cells, pages, cmdext) in enumerate(blocks):
        at = put(_block(version, n, rows, cells))
        struct.pack_into('>I', out, block_at + 4 * idx, at)
        if pages or cmdext is not None:
            page_ptrs = [put(b''.join(bytes(page.get((row, ch), (0, 0))) for row in range(rows) for ch in range(n)))
                         for page in pages]
            table = put(struct.pack('>HH', len(pages), 0) + b''.join(struct.pack('>I', p) for p in page_ptrs)) \
                if pages else 0
            ext = put(b''.join(struct.pack('>I', put(data) if data is not None else 0) for data in cmdext)) \
                if cmdext is not None else 0
            info = put(struct.pack('>IIIII', 0, 0, 0, table, ext) + bytes(16))
            struct.pack_into('>I', out, at + 4, info)
    smpl_at = put(bytes(4 * n_slots)) if n_slots else 0
    for slot, instrument in enumerate(instruments):
        struct.pack_into('>I', out, smpl_at + 4 * slot, put(instrument))
    out[:4] = f'MMD{version}'.encode()
    struct.pack_into('>IIIIIII', out, 4, len(out), 52, 0, block_at, 0, smpl_at, 0)
    return bytes(out)


def _pair(version: int = 2, **kwargs) -> bytes:
    """Two blocks, two play sequences (one with a skipped entry), sections ``[0, 1, 0]``; block 0 has two
    command pages."""
    pages = [{(2, 0): (0x0F, 0x40)}, {(3, 1): (0x0C, 0x20)}]
    cells = {(0, 0): (13, 1, 0x09, 0x05), (1, 1): (25, 1, 0, 0)}
    return _mmd23(version, [(4, 16, cells, pages, None), (4, 32, {}, [], None)],
                  [(b'intro', [0, 1], []), (b'loop', [1, 0x8000, 0], [])], [0, 1, 0], [_sample(PCM)], **kwargs)


def test_mmd2_and_mmd3_load_and_save_byte_for_byte(tmp_path) -> None:
    for version in (2, 3):
        data = _pair(version, track_vols=[64, 50, 40, 30], track_pans=[0, -16, 16, 3])
        path = tmp_path / f'pair.mmd{version}'
        path.write_bytes(data)
        assert detect_format(str(path)) == 'med' and detect_format_from_bytes(data) == 'med'
        result = probe_file(str(path))
        assert result.supported and result.metadata['version'] == f'MMD{version}'
        assert (result.metadata['n_orders'], result.metadata['n_subsongs'], result.metadata['n_channels']) == (2, 2, 4)
        song = load_song(str(path))
        assert isinstance(song, MEDSong) and song.version == version and song.load_warnings == []
        assert [seq.name for seq in song.sequences] == ['intro', 'loop'] and song.sections == [0, 1, 0]
        assert song.pattern_seq == [0, 1] and song.sequences[1].pattern_seq == [1, 0]
        assert song.sequences[1].order_list_raw == [1, 0x8000, 0]           # a skipped entry, kept
        assert _at(song, 0, 0, 2).effect2 == '0F40' and _at(song, 0, 1, 3).effect3 == '0C20'
        assert song.to_bytes() == data and song.diff(_load(data)) == []
        song.set_effect(0, 2, 5, '0110')                          # in place
        out = song.to_bytes()
        assert len(out) == len(data) and _load(out).diff(song) == [] and _load(out).to_bytes() == out
        song.add_pattern(8)                                       # stored anew
        out = song.to_bytes()
        again = _load(out)
        assert again.diff(song) == [] and again.to_bytes() == out
        assert again._track_vols == [64, 50, 40, 30] and again._track_pans == [0, -16, 16, 3]


def test_mmd3_notes_are_two_octaves_lower() -> None:
    data = _mmd23(3, [(4, 4, {(0, 0): (1, 1, 0, 0), (1, 0): (25, 1, 0, 0)}, [], None)], [(b'', [0], [])], [0],
                  [_sample(PCM)])
    song = _load(data)
    assert _at(song, 0, 0, 0).period == 'C-2' and _at(song, 0, 0, 1).period == 'C-4'
    song.version = 2                         # the same pitches: C-4 is MMD2's first note
    with pytest.raises(ValueError, match='C-2'):
        song.to_bytes()
    song.set_note(0, 0, 0, 1, 'C-5')
    again = _load(song.to_bytes())
    assert (_at(again, 0, 0, 0).period, _at(again, 0, 0, 1).period) == ('C-5', 'C-4')
    with pytest.raises(ValueError):
        again.set_note(0, 0, 0, 1, 'C-3')


def _big_endian(values) -> bytes:
    return b''.join(struct.pack('>h', value) for value in values)


def test_16_bit_stereo_and_delta_samples() -> None:
    wide = [0, 1000, -1000, 32767, -32768, 5]
    stereo = bytes([1, 2, 3, 4]) + bytes([0xFB, 0xFA, 0xF9, 0xF8])         # left, then right
    delta = bytes([10, 5, 0xFB, 0x7F])                                     # 10, 15, 10, 137 -> -119
    instruments = [struct.pack('>Ih', 12, 0x10) + _big_endian(wide), struct.pack('>Ih', 4, 0x20) + stereo,
                   struct.pack('>Ih', 4, 0x40) + delta]
    data = _mmd23(3, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], instruments)
    song = _load(data)
    one, two, three = song.samples[:3]
    assert (one.is_16bit, one.is_stereo, list(one.waveform)) == (True, False, wide)
    assert two.is_stereo and list(two.waveform) == [1, 2, 3, 4] and list(two.waveform_right) == [-5, -6, -7, -8]
    assert list(three.waveform) == [10, 15, 10, -119] and three.instrument_type == 0x40
    assert song.to_bytes() == data
    song.set_sample_name(1, 'wide')                               # stored anew, as loaded
    song.add_pattern(4)
    out = song.to_bytes()
    again = _load(out)
    assert again.diff(song) == [] and again.to_bytes() == out and again.samples[2].instrument_type == 0x40
    song.samples[2].waveform = array.array('b', [10, 15, 10, -119])        # new data: not delta-coded
    assert song.samples[2].instrument_type == 0
    song.samples[1].waveform_right = None                         # mono
    assert song.samples[1].instrument_type == 0 and not song.samples[1].is_stereo
    song.set_sample_pcm(4, array.array('h', [1, -2, 3]))
    assert song.samples[3].instrument_type == 0x10
    again = _load(song.to_bytes())
    assert again.diff(song) == [] and list(again.samples[3].waveform) == [1, -2, 3]
    assert list(again.samples[2].waveform) == [10, 15, 10, -119]
    song.samples[1].waveform_right = array.array('b', [9, 9, 9, 9])          # stereo again
    assert song.samples[1].instrument_type == 0x20
    assert list(_load(song.to_bytes()).samples[1].waveform_right) == [9, 9, 9, 9]


def test_play_sequences_follow_the_sequences_api() -> None:
    song = _load(_pair())
    assert song.current_sequence == 0
    song.select_sequence(1)
    assert song.pattern_seq == [1, 0]
    song.set_sequence_name(1, 'chorus')
    with pytest.raises(ValueError):
        song.set_sequence_name(1, 'x' * 33)                       # 32 characters at most
    third = song.add_sequence('copy', copy_of=0)
    assert song.sequences[third].pattern_seq == [0, 1] and song.current_sequence == 1
    song.sections = [2, 1]
    song.remove_sequence(0)                                       # sections naming later ones move down
    assert song.sections == [1, 0] and [seq.name for seq in song.sequences] == ['chorus', 'copy']
    again = _reload(song)
    assert again.diff(song) == [] and again.sections == [1, 0]
    old = MEDSong()
    with pytest.raises(ValueError, match='one play sequence'):
        old.add_sequence('more')
    old.sections = [0, 0]
    with pytest.raises(ValueError):
        old.to_bytes()


def test_med_sequence_rules_go_through_the_mixin_hooks() -> None:
    """#295 B12: MEDSong keeps the mixin's sequence methods and states its version rules in the hooks."""
    from nodmod._sequences import _MultiSequenceMixin
    for name in ('add_sequence', 'set_sequence_name', 'remove_sequence'):
        assert getattr(MEDSong, name) is getattr(_MultiSequenceMixin, name)
    old = MEDSong()                                               # MMD1
    with pytest.raises(ValueError, match=r'^MMD1 songs have one play sequence; set version = 2 \(MMD2\) or 3 '
                                         r'for more\.$'):
        old.add_sequence('more', copy_of=7)                       # the version check comes first
    with pytest.raises(ValueError, match=r'^MMD1 play sequences have no name; set version = 2 \(MMD2\) or 3 '
                                         r'to name them\.$'):
        old.set_sequence_name(5, 'x')                             # before the index check
    old.set_sequence_name(0, '')
    song = _load(_pair())
    song.sequences[0].commands = [(0, 1, b'')]
    copy = song.add_sequence('copy', copy_of=0)
    song.sequences[copy].commands.append((1, 1, b''))
    song.sequences[copy].order_list_raw.append(0)
    assert song.sequences[0].commands == [(0, 1, b'')]          # nothing is shared with the source
    assert song.sequences[0].order_list_raw != song.sequences[copy].order_list_raw
    song.sections = [0, 2, 1, 2]
    song.remove_sequence(1)
    assert song.sections == [0, 1, 1]


def test_unused_blocks_count_every_play_sequence() -> None:
    song = _load(_mmd23(2, [(4, 4, {}, [], None)] * 4, [(b'a', [0], []), (b'b', [2], [])], [0], [_sample(PCM)]))
    assert song.remove_unused_patterns() == {0: 0, 2: 1}
    assert song.sequences[1].pattern_seq == [1] and _reload(song).diff(song) == []
    song.remove_all_patterns(sequence_only=False)
    assert all(seq.pattern_seq == [] for seq in song.sequences)


def test_command_pages_are_effect_columns() -> None:
    song = _load(_pair())
    song.set_effect2(0, 3, 4, '0A10')
    song.set_effect(0, 3, 4, '0905', column='effect4')
    song.set_effect2_rc(0, 5, 3, '0110')
    views = {(v.row, v.channel, v.column): v.raw for v in song.iter_effects()}
    assert views[(4, 3, 'effect2')] == '0A10' and views[(4, 3, 'effect4')] == '0905'
    assert views[(5, 3, 'effect2')] == '0110'
    again = _reload(song)
    assert again.diff(song) == [] and _at(again, 0, 3, 4).effect4 == '0905'
    song.resize_pattern(0, 8)                                     # pages follow the block's size
    again = _reload(song)
    assert again.diff(song) == [] and _at(again, 0, 0, 2).effect2 == '0F40'
    old = MEDSong()
    old.version = 0
    with pytest.raises(NotImplementedError):
        old.set_effect2(0, 0, 0, '0905')
    song.sections = [0]
    song.remove_sequence(1)
    song.version = 0
    with pytest.raises(ValueError, match='command pages'):
        song.to_bytes()


def test_set_note_keeps_pages_and_their_timing() -> None:
    song = _load(_pair())
    song.set_note(0, 0, 2, 1, 'D-5')                              # the page's tempo stays
    assert _at(song, 0, 0, 2).effect2 == '0F40'
    song.set_note(0, 1, 3, 1, 'E-5', effect3='')                  # a channel command is cleared
    assert _at(song, 0, 1, 3).effect3 == ''
    song.set_note(0, 2, 0, 1, 'C-5', '0012', effect2='1603')      # an arpeggio keeps the loop from playing
    before = song.get_song_duration()
    song.set_note(0, 2, 0, 1, 'C-5', '')                          # clearing it would make the loop play
    assert _at(song, 0, 2, 0).effect2 == '' and song.get_song_duration() == pytest.approx(before)
    song.set_note(0, 2, 0, 1, 'C-5', '0012', effect2='1603')
    song.clear_channel_notes(2)
    assert _at(song, 0, 2, 0).effect2 == '' and song.get_song_duration() == pytest.approx(before)


def _pages_song(main: str, page: str) -> MEDSong:
    song = MEDSong()
    song.version = 2
    song.resize_pattern(0, 8)
    song.set_note(0, 0, 2, 1, 'C-5', main)
    song.set_effect2(0, 0, 2, page)
    song.set_effect(0, 1, 5, '0903')
    return _reload(song)


# Lengths from openmpt123 --info (libopenmpt 0.8.10) for these songs (0F40 plays at 132 BPM, 0F60 at 198).
PAGE_LENGTHS = [
    ('0905', '0F40', 0.72), ('0F40', '0905', 0.72),       # a speed outweighs a tempo: the tempo is not played
    ('0905', '0907', 0.84), ('0F40', '0F60', 0.4254),     # two of a kind: the page's
    ('1603', '0012', 0.78), ('1603', '0110', 1.86),       # an arpeggio outweighs a loop; a portamento moves aside
    ('0442', '1E02', 1.02), ('1E02', '0012', 0.78), ('0012', '1E02', 0.78),
    ('0C20', '0B01', 0.36), ('0F00', '0905', 0.36), ('1D04', '0905', 0.66), ('0B01', '1D02', 0.36),
    ('0A12', '0F40', 0.5189), ('0F40', '0C20', 0.5189)]


@pytest.mark.parametrize('main, page, expected', PAGE_LENGTHS)
def test_command_pages_play_by_octameds_rules(main, page, expected) -> None:
    assert _pages_song(main, page).get_song_duration() == pytest.approx(expected, abs=0.0015)


def test_sections_play_their_sequences_in_turn() -> None:
    # Block 0: 16 rows, block 1: 32 rows, speed 6 at 125 BPM (0.12 s a row); sections [0, 1, 0].
    song = _load(_mmd23(2, [(4, 16, {}, [], None), (4, 32, {}, [], None)],
                        [(b'a', [0, 1], []), (b'b', [1, 0x8000, 0], [])], [0, 1, 0], [_sample(PCM)]))
    assert song.get_song_duration() == pytest.approx(0.12 * (48 * 3))
    song.sections = [1]
    assert song.get_song_duration() == pytest.approx(0.12 * 48)
    song.select_sequence(1)                                       # the sections play, whichever is selected
    assert song.get_song_duration() == pytest.approx(0.12 * 48)


@pytest.mark.parametrize('commands, sections, rows', [
    ([(1, 1, b'')], [0], 16),                                     # stop at entry 1
    ([(2, 2, b'\x00\x00')], [0], 16 + 32),                        # jump back to entry 0: the song loops
    ([(0, 2, b'\x00\x02')], [0], 1 + 16),                         # from the first entry (a row of its own)
    ([(0, 2, b'\x00\x01')], [0], 32 + 16),                        # to the next one
    ([], [0, 0], 2 * (16 + 32 + 16)),
])
def test_play_sequence_commands(commands, sections, rows) -> None:
    data = _mmd23(2, [(4, 16, {}, [], None), (4, 32, {}, [], None)], [(b'', [0, 1, 0], commands)], sections,
                  [_sample(PCM)])
    song = _load(data)
    assert song.sequences[0].commands == commands and song.to_bytes() == data
    assert song.get_song_duration() == pytest.approx(0.12 * rows)
    song.sequences[0].commands = [(1, 1, b'')]                    # stored anew when changed
    again = _reload(song)
    assert again.sequences[0].commands == [(1, 1, b'')] and again.get_song_duration() == pytest.approx(0.12 * 16)


def test_jumps_count_the_entries_between_sections() -> None:
    # Section 2 starts at entry 3 (entries 0 and 1, then a skipped one between sections): 0B03 jumps there.
    data = _mmd23(2, [(4, 16, {(15, 0): (0, 0, 0x0B, 0x03)}, [], None), (4, 32, {}, [], None)],
                  [(b'', [0, 1], []), (b'', [1], [])], [0, 1], [_sample(PCM)])
    assert _load(data).get_song_duration() == pytest.approx(0.12 * (16 + 32))


def test_scale_tempo_and_volume_on_command_pages() -> None:
    song = _pages_song('0C40', '0F40')
    bpm = song.get_bpm('0F40')
    song.scale_tempo(2)
    assert song.get_bpm(_at(song, 0, 0, 2).effect2) == pytest.approx(2 * bpm, rel=0.05)
    song.set_effect(0, 0, 3, '0C20', column='effect3')
    song.scale_volume(0.5, channel=0)
    assert _at(song, 0, 0, 2).effect == '0C20' and _at(song, 0, 0, 3).effect3 == '0C10'


def test_blocks_with_command_data_store_7_bit_volumes() -> None:
    data = _mmd23(3, [(4, 4, {(0, 0): (13, 1, 0x0C, 0x7F)}, [], [bytes(16)]),
                      (4, 4, {(0, 0): (13, 1, 0x0C, 0x40)}, [], None)],
                  [(b'', [0, 1], [])], [0], [_sample(PCM)], flags=0x10)
    song = _load(data)
    assert song.to_bytes() == data
    song.scale_volume(0.5, channel=0)
    assert (_at(song, 0, 0, 0).effect, _at(song, 1, 0, 0).effect) == ('0C40', '0C20')
    song.set_volume(0, 0, 1, 64)
    song.set_volume(1, 0, 1, 64)
    assert (_at(song, 0, 0, 1).effect, _at(song, 1, 0, 1).effect) == ('0C7F', '0C40')
    assert _reload(song).diff(song) == []


def test_diff_sees_sequences_sections_and_pages() -> None:
    a, b = _load(_pair()), _load(_pair())
    b.sections = [0]
    b.set_sequence_name(1, 'other')
    b.set_effect2(0, 0, 0, '0110')
    fields = {d.field.split('[')[0] for d in a.diff(b)}
    assert {'sections', 'sequences', 'effect2'} <= fields


def test_damaged_mmd2_files_load_or_refuse() -> None:
    sources = [_pair(2), _pair(3, track_pans=[1, 2, 3, 4]),
               _mmd23(2, [(4, 4, {}, [{(0, 0): (9, 3)}], [bytes(16), bytes(16)])],
                      [(b'a', [0], [(0, 2, b'\x00\x00')])], [0], [_sample(PCM, 0x30)])]
    variants = [src[:end] for src in sources for end in range(0, len(src), 5)]
    rnd = random.Random(190)
    for source in sources:
        for _ in range(300):
            damaged = bytearray(source)
            for _ in range(rnd.randrange(1, 6)):
                damaged[rnd.randrange(4, len(source))] = rnd.randrange(256)
            variants.append(bytes(damaged))
    for variant in variants:
        probe_bytes(variant)
        try:
            song = _load(variant)
        except NotImplementedError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.get_song_duration()
            for sample in song.samples:
                sample.waveform
            try:
                out = song.to_bytes()
            except ValueError:
                continue
            assert _load(out).to_bytes() == out


def test_a_play_sequence_name_can_fill_its_32_bytes() -> None:
    data = _mmd23(2, [(4, 4, {}, [], None)], [(b'n' * 32, [0], [])], [0], [_sample(PCM)])
    song = _load(data)
    assert song.sequences[0].name == 'n' * 32 and song.to_bytes() == data
    song.add_pattern(4)
    assert _reload(song).sequences[0].name == 'n' * 32


def test_sections_play_at_most_65535_entries() -> None:
    song = _load(_mmd23(2, [(4, 1, {}, [], None)], [(b'', [0] * 300, [])], [0] * 1000, [_sample(PCM)]))
    assert len(song._timing_setup().orders) == 0xFFFF          # (as players read it; not 300 499 entries)
    song.select_sequence(0)
    song.add_pattern(1)                                       # MMD2 play sequences hold more than 256 entries
    assert len(song.pattern_seq) == 301


def test_a_command_table_without_its_end_mark_is_stored_with_one() -> None:
    data = bytearray(_mmd23(2, [(4, 4, {}, [], None)], [(b'', [0, 0], [])], [0], [_sample(PCM)]))
    seq_at = struct.unpack_from('>I', data, struct.unpack_from('>I', data, 52 + 508)[0])[0]
    struct.pack_into('>I', data, seq_at + 32, len(data))         # commands at the end of the file:
    cut = bytes(data) + b'\x00\x01\x01\x00' + b'\x00\x05\x00\x03\x07'  # a stop, then one cut short
    song = _load(cut)
    assert song.sequences[0].commands == [(1, 1, b''), (5, 0, b'\x07')] and song.to_bytes() == cut
    song.add_pattern(4)
    again = _reload(song)
    assert again.sequences[0].commands == song.sequences[0].commands and _reload(again).to_bytes() == again.to_bytes()


# v1.2.4 audit -------------------------------------------------------------------------------------

def test_a_multi_octave_type_whose_length_does_not_split_saves_as_stored() -> None:
    # Type 2 (three octaves) needs a length that splits into 7 parts; an untouched one is kept as stored.
    data = _mmd(1, [(4, 4, {})], [0], [_sample(bytes(10), kind=2)])
    song = _load(data)
    assert song.to_bytes() == data
    assert len(song.samples[0].waveform) == 10 and song.to_bytes() == data     # (decoded, still unchanged)
    song.samples[0].waveform = array.array('b', bytes(12))
    assert song.samples[0].instrument_type == 0                               # new data: a plain sample
    song.samples[0].instrument_type = 2
    with pytest.raises(ValueError, match='does not hold a sample of 12 frames'):
        song.to_bytes()


# Lengths from openmpt123 --info (libopenmpt 0.8.10). A tempo past 255 BPM writes its low byte into the next
# row even when it loses its own cell; the command that wins the cell takes that byte as its high byte.
@pytest.mark.parametrize('main, page, column, expected, last', [
    ('0F98', '0F1E', 'effect2', 0.72, 0.8366),    # 112 BPM with the low byte of 576: 0x7040, at most 1000 BPM
    ('0F98', '0B01', 'effect2', 0.12, 0.12),      # a jump to 0x140, past the song: it ends
    ('1D02', '0F45', 'effect3', 2.16, 2.16),      # a break to row 0x205, past the block: row 0
    ('0F45', '1D02', 'effect3', 2.16, 3.72)])     # on the last row the break goes to row 255, past the block
def test_a_fast_tempo_that_loses_its_cell_still_sends_its_low_byte(main, page, column, expected, last) -> None:
    song = MEDSong()
    song.version = 2
    song.resize_pattern(0, 16)
    song.add_pattern(16)
    song.set_sequence([0, 1, 0])
    song.set_effect(0, 1, 0, main)
    song.set_effect(0, 1, 0, page, column=column)
    assert _reload(song).get_song_duration() == pytest.approx(expected, abs=0.0015)
    song.set_effect(1, 1, 15, main)
    song.set_effect(1, 1, 15, page, column=column)
    assert _reload(song).get_song_duration() == pytest.approx(last, abs=0.0015)


def _fast(version: int = 1) -> MEDSong:
    song = MEDSong()
    song.version = version
    song.resize_pattern(0, 16)
    return song


def test_helpers_keep_tempos_past_255_bpm_playing() -> None:
    song = _fast()
    song.set_tempo(0, 0, 0, 700)                                   # 0FB9: 701 BPM, with the next row's place
    before = song.get_song_duration()
    for write in (lambda: song.set_speed(0, 0, 1, 4), lambda: song.set_arpeggio(0, 0, 1, 3, 7)):
        with pytest.raises(ValueError, match='would change what row 0 plays'):
            write()
    assert _at(song, 0, 0, 1).effect == '' and song.get_song_duration() == before
    assert song.set_speed(0, 0, 1, 4, if_occupied='free_channel') == 1     # another track's row below is free
    song.set_volume(0, 0, 1, 20)                                   # a volume plays from the volume column
    assert _reload(song).get_song_duration() == pytest.approx((6 + 15 * 4) * 2.5 / 701)   # openmpt123: 0.235
    for row, below in ((15, None), (4, '0B01')):
        song = _fast()
        if below:
            song.set_effect(0, 0, row + 1, below)
        with pytest.raises(ValueError, match='would not play its tempo 701 BPM'):
            song.set_tempo(0, 0, row, 700)                        # it would play at 255 BPM
        assert _at(song, 0, 0, row).effect == ''


def test_helpers_do_not_write_where_a_page_tempo_takes_the_row() -> None:
    song = _fast(2)
    song.set_effect(0, 0, 0, '0FC1', column='effect2')             # 731 BPM, on a command page
    with pytest.raises(ValueError, match='would not play its speed 4'):
        song.set_speed(0, 0, 1, 4)                                 # the tempo's low byte would overwrite it
    for ch in (1, 2, 3):
        song.set_effect(0, ch, 1, '0C10')
    with pytest.raises(ValueError, match='no channel with a free effect column where 0904 plays'):
        song.set_speed(0, 1, 1, 4, if_occupied='free_channel')
    assert all(_at(song, 0, ch, 1).effect != '0904' for ch in range(4))


@pytest.mark.parametrize('version', [0, 1, 2, 3])
def test_blocks_the_file_lacks_before_a_stored_one_are_not_null_pointers(version) -> None:
    song = MEDSong()
    song.version = version
    song.resize_pattern(0, 16)
    song.add_pattern(16)
    data = bytearray(song.to_bytes())
    song_at = struct.unpack_from('>I', data, 8)[0]
    if version < 2:
        data[song_at + 508 + 1] = 5                                  # the second order names block 5
    else:
        first = struct.unpack_from('>I', data, struct.unpack_from('>I', data, song_at + 508)[0])[0]
        struct.pack_into('>H', data, first + 42 + 2, 5)
    song = _load(bytes(data))
    song.add_pattern(16)                                             # block 6, after the missing 2-5
    out = song.to_bytes()
    ptrs = struct.unpack_from('>7I', out, struct.unpack_from('>I', out, 16)[0])
    # Players read a block at a pointer of 0 (openmpt123 refused the file); one past the end is skipped.
    assert ptrs[2:6] == (0xFFFFFFFF,) * 4 and all(ptrs[:2] + ptrs[6:])
    again = _load(out)
    assert again.load_warnings == [] and again.get_song_duration() == pytest.approx(32 * ROW)   # openmpt123: 3.84


def _jumping(cells, commands) -> MEDSong:
    """Blocks of 8, 12, 16 and 20 rows played in turn; ``cells``: ``{(block, track, row): effect}``."""
    song = MEDSong()
    song.version = 2
    song.patterns = []
    for rows in (8, 12, 16, 20):
        song.add_pattern(rows)
    song.pattern_seq = [0, 1, 2, 3]
    for (block, track, row), effect in cells.items():
        song.patterns[block].data[track][row].effect = effect
    song.sequences[0].commands = commands
    song.invalidate_caches()
    return _reload(song)


_BUSY = {(1, ch, 11): '0C20' for ch in range(4)}


# Lengths from openmpt123 --info (libopenmpt 0.8.10); a row lasts 0.12 s.
@pytest.mark.parametrize('cells, commands, rows', [
    ({}, [(2, 2, b'\x00\x00')], 20),                               # after block 1: back to position 0
    ({(1, 0, 11): '0B03'}, [(2, 2, b'\x00\x00')], 40),             # the block's own jump plays instead
    (_BUSY, [(2, 2, b'\x00\x00')], 19),                            # every slot taken: on the row before
    ({**_BUSY, (1, 3, 11): '2E08'},[(2, 2, b'\x00\x00')], 20),   # a panning moves aside
    ({}, [(2, 2, b'\x00\x03'), (2, 2, b'\x00\x00')], 20),          # two at one position: the later one
    ({}, [(1, 2, b'\x00\x03'), (0, 2, b'\x00\x02')], 37)])         # the first one's own row keeps the second out
def test_play_sequence_jumps_are_written_where_players_write_them(cells, commands, rows) -> None:
    assert _jumping(cells, commands).get_song_duration() == pytest.approx(rows * ROW)


def test_probe_counts_the_play_sequence_entries_load_keeps() -> None:
    data = _mmd23(2, [(4, 4, {}, [], None)], [(b'', [0, 0x7FFF, 0, 0x8000], [])], [0], [_sample(PCM)])
    song = _load(data)
    assert len(song.pattern_seq) == probe_bytes(data, filename='x.mmd2').metadata['n_orders'] == 2


def _with_command_data() -> bytes:
    """An MMD3 block of 4 tracks and 8 rows with a command page: ``2940`` on track 1 (extra byte 0x80) and
    ``0C20`` on the page, track 2 (extra byte 0x10)."""
    cells = {(2, 1): (13, 1, 0x29, 0x40)}
    cmdext = [bytes(9) + b'\x80' + bytes(22), bytes(10) + b'\x10' + bytes(21)]
    return _mmd23(3, [(4, 8, cells, [{(2, 2): (0x0C, 0x20)}], cmdext)], [(b'', [0], [])], [0], [_sample(PCM)])


def _extra_bytes(song: MEDSong) -> list[tuple[int, int, int, int]]:
    """``(array, row, channel, byte)`` of every non-zero command data byte of block 0 (as saved and loaded)."""
    pat = _reload(song).patterns[0]
    tracks = pat._med_tracks
    return [(k, at // tracks, at % tracks, value) for k, data in enumerate(pat._med_cmdext) for at, value in
            enumerate(data) if value]


@pytest.mark.parametrize('edit, expected', [
    (lambda s: s.swap_channels(1, 2), [(0, 2, 2, 0x80), (1, 2, 1, 0x10)]),
    (lambda s: s.remove_channel(0), [(0, 2, 0, 0x80), (1, 2, 1, 0x10)]),
    (lambda s: s.remove_channel(1), [(1, 2, 1, 0x10)]),
    (lambda s: s.add_channel(1), [(0, 2, 1, 0x80), (1, 2, 2, 0x10)]),
    (lambda s: s.resize_pattern(0, 5), [(0, 2, 1, 0x80), (1, 2, 2, 0x10)]),
    (lambda s: s.resize_pattern(0, 2), []),
    (lambda s: s.set_effect(0, 1, 2, '2941'), [(1, 2, 2, 0x10)]),       # a changed command loses its byte
    (lambda s: s.shift_pattern(0, 1), [(0, 3, 1, 0x80), (1, 3, 2, 0x10)]),
    (lambda s: s.shift_pattern(0, -2), [(0, 0, 1, 0x80), (1, 0, 2, 0x10)]),
    (lambda s: (s.shift_pattern(0, 3), s.resize_pattern(0, 6)), [(0, 5, 1, 0x80), (1, 5, 2, 0x10)]),
    (lambda s: (s.swap_channels(1, 2), s.shift_pattern(0, -1)), [(0, 1, 2, 0x80), (1, 1, 1, 0x10)])])
def test_command_data_stays_with_its_cells(edit, expected) -> None:
    song = _load(_with_command_data())
    assert _extra_bytes(song) == [(0, 2, 1, 0x80), (1, 2, 2, 0x10)]
    edit(song)
    assert _extra_bytes(song) == expected


def test_command_data_arrays_lie_one_after_the_other() -> None:
    song = _load(_with_command_data())
    song.add_channel(1)
    song.resize_pattern(0, 7)                                     # 5 tracks x 7 rows: arrays of 35 bytes
    pat = _reload(song).patterns[0]
    assert pat._med_cx_ptrs[1] == pat._med_cx_ptrs[0] + 35       # players read them from the first pointer


def test_saving_as_mmd0_or_mmd1_refuses_play_sequence_commands_and_warns_of_what_it_drops() -> None:
    song = _load(_mmd23(2, [(20, 4, {}, [], None)], [(b'main', [0, 0, 0], [(1, 1, b'')])], [0], [_sample(PCM)],
                        track_pans=[3] + [0] * 19))
    song.version = 1
    with pytest.raises(ValueError, match='store no play sequence commands'):
        song.to_bytes()                                           # the stop command changes how the song plays
    song.sequences[0].commands = []
    with pytest.warns(UserWarning, match="do not store the play sequence's name or the tracks' panning"):
        again = _load(song.to_bytes())
    assert again.sequences[0].name == '' and again._track_pans == []
    with pytest.raises(ValueError, match='play sequences have no name'):
        again.set_sequence_name(0, 'main')
    again.set_sequence_name(0, '')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        again.to_bytes()


def test_scale_volume_adds_volumes_on_free_command_pages() -> None:
    song = MEDSong()
    song.load_sample_from_raw([0.5] * 100, 1)
    song.set_sample_volume(1, 40)
    song.set_note(0, 0, 0, 1, 'C-5', '0A12')                      # one command: a volume plays next to it
    song.set_note(0, 0, 1, 1, 'C-5', '0D0F', effect2='2E0F')      # a slide and a panning: no room left
    song.set_note(0, 0, 2, 1, 'C-5', '0B00', effect2='0904')      # a jump outweighs a speed: a volume plays
    song.set_note(0, 1, 0, 1, 'C-5')                              # (the sample plays on another channel too)
    notes = song.scale_volume(0.5, channel=0)
    assert (_at(song, 0, 0, 0).effect, _at(song, 0, 0, 0).effect2) == ('0A11', '0C20')
    assert (_at(song, 0, 0, 1).effect2, _at(song, 0, 0, 1).effect3) == ('2E0F', '')
    assert _at(song, 0, 0, 2).effect3 == '0C20' and any('1 note' in note and 'row 1 ' in note for note in notes)
    old = MEDSong()
    old.version = 0
    old.load_sample_from_raw([0.5] * 100, 1)
    old.set_note(0, 0, 0, 1, 'C-5', '0A12')
    old.set_note(0, 1, 0, 1, 'C-5')
    assert any('no free column' in note for note in old.scale_volume(0.5, channel=0))   # MMD0: no pages


@pytest.mark.parametrize('version', [1, 3])
def test_removing_the_widest_block_keeps_the_song_s_channels(version) -> None:
    if version == 1:
        data = _mmd(1, [(4, 8, {(0, 0): (13, 1, 0, 0)}), (8, 8, {})], [0])
    else:
        data = _mmd23(3, [(4, 8, {(0, 0): (13, 1, 0, 0)}, [], None), (8, 8, {}, [], None)], [(b'', [0], [])], [0])
    song = _load(data)
    assert song.n_channels == 8
    assert song.remove_unused_patterns() == {0: 0}
    again = _reload(song)
    assert again.n_channels == 8 and again.diff(song) == []


def test_an_odd_loop_ending_at_the_sample_s_end_keeps_its_last_byte() -> None:
    odd = PCM[:101]                                               # loop words 8-58: bytes 16-116, cut to 16-101
    song = _load(_mmd(1, [(4, 4, {(0, 0): (13, 2, 0, 0)})], [0], [_sample(PCM), _sample(odd)],
                      entries=[(0, 1, 64, 0), (8, 50, 64, 0)]))
    assert (song.samples[1].repeat_point, song.samples[1].repeat_len) == (16, 85)
    song.remove_unused_samples()                                  # sample 2 is saved anew as sample 1
    again = _reload(song)
    assert (again.samples[0].repeat_point, again.samples[0].repeat_len) == (16, 85)


def _damaged(at: int, fmt: str, value) -> bytes:
    data = bytearray(_pair())
    struct.pack_into(fmt, data, 52 + at, len(data) + 4 if value == 'past' else value)
    return bytes(data)


@pytest.mark.parametrize('at, fmt, value', [
    (508, '>I', 'past'),        # the play sequence table past the end of the file
    (522, '>H', 0),             # no play sequences
    (512, '>I', 0),             # no sections, while the count says 3
    (512, '>I', 'past'),
    (516, '>I', 'past')])       # the track volumes past the end of the file
def test_damaged_play_sequences_save_as_stored(at, fmt, value) -> None:
    data = _damaged(at, fmt, value)
    song = _load(data)
    assert song.to_bytes() == data
    song.set_n_channels(5)                                        # stored anew: a file that loads
    again = _reload(song)
    assert again.sections == song.sections and len(again.sequences) == len(song.sequences)


def test_a_missing_play_sequence_and_more_than_256_command_pages_save_as_stored() -> None:
    song = _load(_pair())
    data = bytearray(_pair())
    struct.pack_into('>I', data, struct.unpack_from('>I', data, 52 + 508)[0] + 4, 0)     # play sequence 1: none
    struct.pack_into('>H', data, song._regions[('ptable', 0)][0], 300)                   # 300 command pages
    data = bytes(data)
    song = _load(data)
    assert song.sequences[1].pattern_seq == [] and len(song.patterns[0]._med_pages) == 256
    assert song.to_bytes() == data


# v1.2.4 audit fixes (#277, #278, #279) ----------------------------------------------------------------------

def _delta_song(empty_first: bool = False) -> MEDSong:
    """An MMD3 song whose instrument 1 (2 with ``empty_first``) is delta-coded: ``10, 15, 10, -119``."""
    delta = struct.pack('>Ih', 4, 0x40) + bytes([10, 5, 0xFB, 0x7F])
    instruments = [_sample(PCM), delta] if empty_first else [delta]
    song = _load(_mmd23(3, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], instruments))
    if empty_first:
        song.samples[0] = MEDSample()
    return song


def test_delta_coded_samples_stay_delta_coded_when_edited_copied_or_moved() -> None:
    song = _delta_song()
    song.samples[0].waveform[0] = 50                              # changed in place: the type stays
    again = _reload(song)
    assert again.samples[0].instrument_type == 0x40 and list(again.samples[0].waveform) == [50, 15, 10, -119]
    song = _delta_song(empty_first=True)
    song.set_note(0, 0, 0, 2, 'C-5')
    assert song.remove_unused_samples() == {2: 1}
    again = _reload(song)
    assert list(again.samples[0].waveform) == [10, 15, 10, -119]
    src, dst = _delta_song(empty_first=True), MEDSong()
    dst.version = 3
    dst.copy_sample_from(src, 2, 1)
    assert list(_reload(dst).samples[0].waveform) == [10, 15, 10, -119]
    new = MEDSong()                                               # a type given delta coding by hand
    new.samples[0].waveform = array.array('h', [100, -300, 32767, -32768])
    new.samples[0].instrument_type |= 0x40
    new.version = 2
    again = _reload(new)
    assert again.samples[0].instrument_type == 0x50 and list(again.samples[0].waveform) == [100, -300, 32767, -32768]


def test_save_sample_keeps_both_channels_of_a_stereo_sample() -> None:
    import wave
    song = MEDSong()
    for idx, code in ((1, 'b'), (2, 'h')):
        smp = song.samples[idx - 1]
        smp.waveform = array.array(code, [1, 2, 3, 4])
        smp.waveform_right = array.array(code, [-1, -2, -3, -4])
        buffer = io.BytesIO()
        song.save_sample(idx, buffer)
        buffer.seek(0)
        with wave.open(buffer) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (2, 1 if code == 'b' else 2, 4)
            frames = wav.readframes(4)
        if code == 'h':
            assert list(struct.unpack('<8h', frames)) == [1, -1, 2, -2, 3, -3, 4, -4]
        buffer = io.BytesIO()
        song.save_sample(idx, buffer, force_sample_rate=16574)       # resampled: still two channels
        buffer.seek(0)
        with wave.open(buffer) as wav:
            assert wav.getnchannels() == 2 and wav.getnframes() > 4
        assert list(song.get_sample_pcm(idx, right=True)) == [-1, -2, -3, -4]
    with pytest.raises(ValueError, match='mono'):
        song.samples[2].waveform = array.array('b', [1])
        song.get_sample_pcm(3, right=True)


def test_structures_after_command_data_arrays_lie_at_even_offsets() -> None:
    song = _load(_with_command_data())
    song.add_channel(1)
    song.resize_pattern(0, 7)                                     # 5 tracks x 7 rows: arrays of 35 bytes
    song.add_pattern(4)
    data = song.to_bytes()
    again = _load(data)
    pat = again.patterns[0]
    assert pat._med_cx_ptrs[1] == pat._med_cx_ptrs[0] + 35
    pointers = [at for key, (at, _) in again._regions.items() if key[0] not in ('cx',)]
    assert all(at % 2 == 0 for at in pointers), sorted(key for key, (at, _) in again._regions.items() if at % 2)


def test_track_panning_cut_short_by_the_end_of_the_file_is_stored_whole() -> None:
    data = bytearray(_pair(2, track_vols=[64, 50, 40, 30], track_pans=[0, -16, 16, 3]))
    struct.pack_into('>I', data, 52 + 508 + 16, len(data) - 2)     # the panning: the file's last 2 bytes
    data = bytes(data)
    song = _load(data)
    assert len(song._track_pans) == 2 and song.to_bytes() == data
    song.add_pattern(4)                                           # stored anew
    again = _reload(song)
    assert again._track_vols == [64, 50, 40, 30] and again._track_pans == song._track_pans + [0, 0]
    at, size = again._regions[('trackpans',)]                    # no other structure's bytes read as panning
    assert size == 4 and not any(at <= other < at + 4 for key, (other, _) in again._regions.items()
                                 if key != ('trackpans',))


def _bomb(n_blocks: int, n_pages: int, tracks: int = 64, lines: int = 4095) -> bytes:
    """An MMD3 file whose ``n_blocks`` block pointers all name one block header (``tracks`` x ``lines + 1``), cut
    short by the end of the file, with ``n_pages`` command page pointers naming the file's last byte."""
    data = bytearray(_mmd23(3, [(1, 1, {}, [], None)], [(b'', [0], [])], [0]))
    block_at = struct.unpack_from('>I', data, 16)[0]
    at = len(data)
    info_at, table_at = at + 8, at + 8 + 36
    page_at = table_at + 4 + 4 * n_pages + 1
    data += struct.pack('>HHI', tracks, lines, info_at if n_pages else 0)
    data += struct.pack('>IIIII', 0, 0, 0, table_at if n_pages else 0, 0) + bytes(16)
    data += struct.pack('>HH', n_pages, 0) + b''.join(struct.pack('>I', page_at - 1) for _ in range(n_pages))
    data += bytes(2)
    struct.pack_into('>H', data, 52 + 504, n_blocks)
    struct.pack_into('>I', data, 16, len(data))
    data += b''.join(struct.pack('>I', at) for _ in range(n_blocks))
    struct.pack_into('>I', data, 4, len(data))
    assert block_at
    return bytes(data)


@pytest.mark.parametrize('n_blocks, n_pages', [(4, 16), (256, 256), (256, 0), (1, 0)])
def test_blocks_and_pages_cannot_claim_far_more_than_the_file_holds(n_blocks, n_pages) -> None:
    import tracemalloc
    data = _bomb(n_blocks, n_pages)
    tracemalloc.start()
    try:
        with pytest.raises(NotImplementedError, match='claim far more'):
            _load(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20
    assert probe_bytes(data).supported is False


def test_a_block_cut_short_still_loads() -> None:
    song = _load(_bomb(1, 3, tracks=16, lines=63))
    assert song.patterns[0].n_rows == 64 and len(song.patterns[0]._med_pages) == 3
    assert any('cut short' in text for text in song.load_warnings)


def test_play_sequence_jumps_keep_the_rows_of_the_block_before_them() -> None:
    song = MEDSong()
    song.version = 2
    song.resize_pattern(0, 16)
    song.add_pattern(16)
    song.samples[0].waveform = array.array('b', [10] * 100)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.sequences[0].pattern_seq = [0, 1]
    song.sequences[0].commands = [(1, 2, struct.pack('>H', 0))]
    rows = list(song.iter_playback_rows(include_cells=True))
    assert [(row.pattern_idx, row.row) for row in rows] == [(0, row) for row in range(16)]
    assert rows[0].cells[0].instrument_idx == 1
    assert len(list(song.iter_rows(reachable_only=True, resolved=False))) == 16
    assert len(list(song.iter_rows(reachable_only=True))) == 16
    assert song.get_used_samples(scope='reachable') == [1]
    song.sequences[0].pattern_seq = [0, 1, 1]                     # a jump from a first position: a row of its own
    song.sequences[0].commands = [(0, 2, struct.pack('>H', 2))]
    rows = list(song.iter_playback_rows(include_cells=True))
    assert [(row.pattern_idx, row.row) for row in rows] == [(1, row) for row in range(16)]
    assert rows[0].start_sec > 0 and song.get_song_duration() == rows[-1].end_sec


def test_scale_volume_keeps_a_tempo_past_255_bpm_on_the_row_above_whole() -> None:
    song = MEDSong()
    song.version = 2
    song.resize_pattern(0, 16)
    song.samples[0].waveform = array.array('b', [10] * 100)
    song.set_note(0, 1, 0, 1, 'C-5')
    song.set_effect(0, 0, 0, '0F80')                              # 485 BPM: its low byte takes row 1
    song.set_note(0, 0, 1, 1, 'C-5', '0104')                      # plays from the volume column
    song.set_note(0, 2, 1, 1, 'C-5')
    before = song.get_song_duration()
    notes = song.scale_volume(0.5, channel=0)
    assert song.get_song_duration() == before and _at(song, 0, 0, 1).effect2 == ''
    assert any('no free column' in note for note in notes)
    song.scale_volume(0.5, channel=2)                             # no tempo above: a volume is added
    assert _at(song, 0, 2, 1).effect == '0C32'


def test_command_data_of_pages_past_the_third_follows_its_page() -> None:
    def song_with(page4: dict) -> MEDSong:
        cells = {(0, 0): (13, 1, 0x1E, 0x01)}                     # row 0 plays twice
        pages = [{}, {}, {}, page4, {(0, 0): (0x29, 0x10)}]       # 2910 with its command byte plays an offset
        cmdext = [bytes(16)] * 5 + [b'\x55' + bytes(15)]
        return _load(_mmd23(3, [(4, 4, cells, pages, cmdext)], [(b'', [0], [])], [0], [_sample(PCM)]))
    for page4 in ({}, {(3, 3): (0x0C, 0x10)}):                    # an empty fourth page, or one in use
        song = song_with(page4)
        assert song._played_rows(song.patterns[0])[0] == []       # the offset takes the row repeat's place
        assert song.get_song_duration() == pytest.approx(0.48)


def test_scale_tempo_with_command_pages() -> None:
    song = MEDSong()
    song.resize_pattern(0, 16)
    song.set_note(0, 0, 0, 0, '', '0F80', effect2='1D00')        # the break takes the tempo's place
    assert song.scale_tempo(2.5) == [] and _at(song, 0, 0, 0).effect == '0F80'
    song = MEDSong()
    song.resize_pattern(0, 16)
    song.set_note(0, 0, 0, 0, '', effect2='0F40')
    song.set_effect(0, 0, 1, '090C')
    before = song.to_bytes()
    with pytest.raises(ValueError, match=r'row 1 would play nothing \(it plays speed 12\)'):
        song.scale_tempo(2)                                       # 0F80 would take row 1's place
    assert song.to_bytes() == before


def test_scale_volume_reads_lowercase_effects() -> None:
    song = MEDSong()
    song.set_note(0, 0, 0, 0, '', '0C40', effect2='0A40')
    cell = _at(song, 0, 0, 0)
    cell.effect, cell.effect2 = '0c40', '0a40'
    song.scale_volume(0.5, channel=0)
    assert (cell.effect, cell.effect2) == ('0C20', '0A20')


def test_set_note_clears_what_it_is_given_to_clear_next_to_a_fast_tempo() -> None:
    for pages in (False, True):
        song = MEDSong()
        song.resize_pattern(0, 16)
        song.set_effect(0, 0, 0, '0F80')
        song.set_effect(0, 0, 1, '0704')                          # takes the low byte's place: 255 BPM
        if pages:
            song.set_note(0, 0, 8, 0, '', effect2='0C10')         # a command page on another row
        song.set_note(0, 0, 1, 0, '', '')
        assert _at(song, 0, 0, 1).effect == '' and song._played_rows(song.patterns[0])[0] == [(0, 'T', 485)]


def test_helpers_refusing_a_write_of_one_column_name_no_other_column() -> None:
    song = MEDSong()
    song.resize_pattern(0, 16)
    with pytest.raises(ValueError) as error:
        song.set_tempo(0, 0, 15, 500)
    message = str(error.value)
    assert 'other column' not in message and 'free channel' not in message and message.endswith('does not play.')


def _four_pages(version: int, cmdext=None) -> bytes:
    """A block of 4 tracks and 8 rows whose fourth command page holds speed 3 (track 0, row 0)."""
    pages = [{}, {}, {}, {(0, 0): (0x09, 0x03)}]
    return _mmd23(version, [(4, 8, {(0, 1): (37, 1, 0, 0)}, pages, cmdext)], [(b'', [0], [])], [0], [_sample(PCM)])


@pytest.mark.parametrize('loaded, saved', [(2, 3), (3, 2), (3, 1), (1, 3)])
def test_pages_past_the_third_survive_a_change_between_mmd1_and_mmd3(loaded, saved) -> None:
    song = _load(_four_pages(loaded) if loaded >= 2 else _four_pages(2))
    song.version = saved
    before = song.get_song_duration()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        again = _load(song.to_bytes())
    assert again.patterns[0]._med_pages[3][:2] == b'\x09\x03' and again.get_song_duration() == before


def test_saving_command_data_as_mmd0_warns() -> None:
    cells = {(0, 0): (37, 1, 0x0C, 0x40)}                         # volume 32 in a block storing 7-bit volumes
    song = _load(_mmd23(3, [(4, 8, cells, [], [bytes(32)])], [(b'', [0], [])], [0], [_sample(PCM)], flags=0x10))
    song.version = 0
    with pytest.warns(UserWarning, match=r'command data .*of block\(s\) 0'):
        song.to_bytes()
    song = _load(_four_pages(2))
    song.version = 0
    with pytest.warns(UserWarning, match=r'command pages past the first 3 of block\(s\) 0'):
        song.to_bytes()


def test_blocks_copied_from_another_version_are_checked_when_copied() -> None:
    def song_of(version: int) -> MEDSong:
        song = MEDSong()
        song.version = version
        return song
    src = song_of(3)
    src.set_note(0, 0, 0, 1, 'C-2')                               # MMD3 only
    with pytest.raises(ValueError, match='Source pattern 0, row 0, channel 0'):
        song_of(2).copy_pattern_from(src, 0)
    src = song_of(2)
    src.set_note(0, 1, 2, 1, 'B-9')                               # MMD1 and MMD2 only
    dst = song_of(3)
    with pytest.raises(ValueError, match='row 2, channel 1'):
        dst.copy_pattern_from(src, 0)
    assert len(dst.patterns) == 1
    src = song_of(1)
    src.set_note(0, 0, 0, 0, '', effect2='0C20')
    with pytest.raises(ValueError, match='command pages'):
        song_of(0).copy_pattern_from(src, 0)
    src.set_note(0, 0, 0, 0, '', '1D05', effect2='')
    with pytest.raises(ValueError, match='MMD0'):
        song_of(0).copy_pattern_from(src, 0)
    src.set_note(0, 0, 0, 0, 'C-5', '0D05')
    assert song_of(0).copy_pattern_from(src, 0) == 1


def test_track_settings_follow_channels_removed_and_added() -> None:
    song = _load(_pair(2, track_vols=[64, 50, 40, 30], track_pans=[0, -16, 16, 3]))
    song.remove_channel(1)
    assert song._track_vols == [64, 40, 30] and song._track_pans == [0, 16, 3]
    song.add_channel(2)
    again = _reload(song)
    assert again.n_channels == 5 and again._track_vols == [64, 40, 30, 64, 64]
    assert again._track_pans == [0, 16, 3, 0, 0]


@pytest.mark.parametrize('edit, error', [
    (lambda s: s.__dict__.__setitem__('sequences', []), ValueError),
    (lambda s: s.sequences.append('loop'), TypeError),
    (lambda s: s.sequences.extend(MEDSequence() for _ in range(0x10000)), ValueError),
    (lambda s: setattr(s.sequences[0], 'commands', [(True, 2, b'\x00\x00')]), ValueError),
    (lambda s: setattr(s.sequences[0], 'commands', [(0, True, b'')]), ValueError),
    (lambda s: setattr(s.sequences[0], 'commands', [(0, 2)]), ValueError),
    (lambda s: setattr(s.sequences[0], 'commands', [5]), ValueError),
    (lambda s: setattr(s.sequences[0], 'pattern_seq', [False, 1]), TypeError),   # (order_list_raw: [0, 1])
    (lambda s: setattr(s.sequences[0], 'pattern_seq', [0.0, 1]), TypeError),
    (lambda s: setattr(s.sequences[0], 'order_list_raw', ['bad']), TypeError),        # (#321, as pattern_seq)
    (lambda s: setattr(s.sequences[0], 'order_list_raw', [0, 1.0]), TypeError),
    (lambda s: setattr(s.sequences[0], 'order_list_raw', [0, 0x10000]), ValueError),
    (lambda s: setattr(s, 'sections', [False, 1, 0]), ValueError),
    (lambda s: setattr(s.sequences[0], 'name', 'a\x00b'), ValueError),
    (lambda s: s._track_vols.__setitem__(0, True), ValueError),
    (lambda s: s._track_vols.__setitem__(0, 1.5), ValueError),
    (lambda s: s._track_pans.__setitem__(0, 200), ValueError),
    (lambda s: s._track_pans.__setitem__(0, -200), ValueError)])
def test_bad_play_sequences_and_track_settings_fail_cleanly_on_save(edit, error) -> None:
    song = _load(_pair(2, track_vols=[64, 50, 40, 30], track_pans=[0, -16, 16, 3]))
    edit(song)
    with pytest.raises(error, match='Play sequence|play sequences|track|sections'):
        song.to_bytes()


def test_mmd1_sections_refuse_bools() -> None:
    song = MEDSong()
    song.sections = [False]
    with pytest.raises(ValueError, match='sections'):
        song.to_bytes()
    with pytest.raises(ValueError, match='NUL'):
        song.version = 2
        song.set_sequence_name(0, 'a\x00b')


def test_an_emptied_stereo_sample_leaves_no_stereo_state() -> None:
    song = MEDSong()
    smp = song.samples[0]
    smp.waveform = array.array('h', [1, 2, 3])
    smp.waveform_right = array.array('h', [4, 5, 6])
    assert smp.instrument_type == 0x30
    smp.waveform = array.array('b')
    assert (smp.is_stereo, smp.is_16bit, smp.waveform_right, smp.instrument_type) == (False, False, None, 0)
    song.to_bytes()
    smp.waveform_right = array.array('b', [1, 2])                 # a right channel without a left one
    with pytest.raises(ValueError, match='right channel without a left one'):
        song.to_bytes()
    smp.waveform_right = None
    smp.waveform = array.array('b', [1, 2])
    smp.is_stereo = True                                          # flags that do not match the data
    with pytest.raises(ValueError, match='is_stereo'):
        song.to_bytes()


def test_a_hybrid_instrument_takes_no_right_channel_or_stereo_flags() -> None:
    from nodmod import MEDSynth
    song = MEDSong()
    smp = song.samples[0]
    smp.synth = MEDSynth(volume_table=[64], waveform_table=[0], sample=array.array('b', range(-50, 50)))
    song.to_bytes()
    smp.waveform_right = array.array('b', [1, 2])
    with pytest.raises(ValueError, match='right channel without a left one'):
        song.to_bytes()
    smp.waveform_right = None
    smp.is_stereo = True
    with pytest.raises(ValueError, match='8-bit and mono'):
        song.to_bytes()
    with pytest.raises(ValueError, match='mono'):
        song.get_sample_pcm(1, right=True)


def test_swapped_channels_take_their_pages_past_the_third_along() -> None:
    cmdext = [bytes(32)] * 4 + [b'\x77' + bytes(31)]
    for version, extra in ((2, None), (3, cmdext)):
        song = _load(_four_pages(version, extra))
        before = song.get_song_duration()
        song.swap_channels(0, 1)
        assert song.get_song_duration() == before
        pat = _reload(song).patterns[0]
        assert pat._med_pages[3][:4] == b'\x00\x00\x09\x03'
        if extra is not None:
            assert pat._med_cmdext[4][:2] == b'\x00\x77'


# v1.2.5 audit of the fixes above (#277, #278, #279) --------------------------------------------------------


def _mmdc_of_empty_blocks(n_blocks: int, tracks: int, rows: int, repeat: bool = False) -> bytes:
    """An MMDC module of ``n_blocks`` empty blocks, packed as runs of zeros (``repeat``: all pointing at one)."""
    song = MEDSong()
    song.version = 0
    song.resize_pattern(0, 1)
    for _ in range(n_blocks - 1):
        song.add_pattern(1)
    song.set_sequence(list(range(n_blocks)))
    out = bytearray(song.to_bytes())
    blocks_at = struct.unpack_from('>I', out, 16)[0]
    first = None
    for idx in range(n_blocks):
        out += bytes(len(out) & 1)
        if repeat and first is not None:
            struct.pack_into('>I', out, blocks_at + 4 * idx, first)
            continue
        first = len(out)
        struct.pack_into('>I', out, blocks_at + 4 * idx, first)
        out += bytes([tracks, rows - 1])
        left = tracks * rows * 3
        while left > 0:
            out.append(256 - min(128, left))
            left -= 128
    struct.pack_into('>I', out, 4, len(out))
    out[:4] = b'MMDC'
    return bytes(out)


@pytest.mark.parametrize('n_blocks, tracks, rows, repeat, refused', [
    (140, 8, 64, False, None), (20, 64, 256, False, None), (4, 64, 256, True, 'unpack'),
    # (#321: 200 such blocks, an 82 KB file, load into grids of 3.3 million cells, 300 MB once built)
    (200, 64, 256, False, 'claim far more memory')])
def test_mmdc_files_probe_as_they_load(n_blocks, tracks, rows, repeat, refused) -> None:
    data = _mmdc_of_empty_blocks(n_blocks, tracks, rows, repeat)
    assert probe_bytes(data).supported is (refused is None)
    if refused is None:
        assert len(load_song_from_bytes(data).patterns) == n_blocks
    else:
        with pytest.raises(NotImplementedError, match=refused):
            _load(data)


@pytest.mark.parametrize('commands, duration', [
    ([(1, 2, b'\x00\x02'), (2, 2, b'\x00\x00')], 2.04),     # (openmpt123: 2.04 s)
    ([(0, 2, b'\x00\x02'), (2, 2, b'\x00\x01')], 0.12)])
def test_song_info_and_timestamps_end_with_the_song_when_it_jumps(commands, duration) -> None:
    song = MEDSong()
    song.version = 2
    song.resize_pattern(0, 16)
    song.add_pattern(16)
    song.add_pattern(16)
    song.sequences[0].pattern_seq = [0, 1, 2]
    song.sequences[0].commands = commands
    assert song.get_song_duration() == pytest.approx(duration)
    assert song.get_song_info()['duration_seconds'] == song.get_song_duration()
    assert song.timestamp()[-1][-1][0] == song.get_song_duration()
    rows = list(song.iter_playback_rows())                       # (a jump's own row is left out)
    assert not rows or rows[-1].end_sec <= song.get_song_duration()


@pytest.mark.parametrize('second', ['0C20', '0304', '0037', '0402', '0A04', '1904'])
def test_scale_tempo_refuses_to_take_the_place_of_any_command_below(second) -> None:
    song = MEDSong()
    song.resize_pattern(0, 16)
    song.set_note(0, 0, 0, 0, '', '', effect2='0F40')
    song.set_note(0, 0, 1, 1, 'C-5', second)
    before = song.to_bytes()
    with pytest.raises(ValueError, match=f"take the place of row 1's {second}"):
        song.scale_tempo(2)
    assert song.to_bytes() == before


def test_scale_tempo_refuses_a_fast_tempo_that_cannot_take_its_low_byte() -> None:
    song = MEDSong()
    song.resize_pattern(0, 16)
    song.set_note(0, 0, 0, 0, '', '0F40')
    song.set_note(0, 0, 1, 1, 'C-5', '0037')                      # an arpeggio: the tempo would play at 255
    before = song.to_bytes()
    with pytest.raises(ValueError, match='would play at 255 BPM, not 485'):
        song.scale_tempo(2)
    assert song.to_bytes() == before
    song.set_effect(0, 0, 1, '0C20')                              # a volume plays from the volume column
    assert song.scale_tempo(2) == [] and _at(song, 0, 0, 0).effect == '0F80'


@pytest.mark.parametrize('version', [1, 2])
def test_sequences_of_ints_save_whatever_their_type(version) -> None:
    song = MEDSong()
    song.version = version
    song.add_pattern(8)
    song.sequences[0].pattern_seq = (0, 1)
    song.sections = (0,)
    song._track_vols = tuple(song._track_vols)
    song._track_pans = tuple(song._track_pans)
    song.sequences[0].commands = ()
    again = _reload(song)
    assert again.pattern_seq == [0, 1] and again.sections == [0]


def test_mmd1_orders_out_of_range_fail_naming_the_order() -> None:
    for bad in (-1, 256, 65534):
        song = MEDSong()
        song.sequences[0].pattern_seq = [0, bad]
        with pytest.raises(ValueError) as info:
            song.to_bytes()
        assert str(info.value) == (f'Play sequence 0: order 1 names block {bad}, which cannot be saved: MMD1 orders '
                                   'name blocks 0-255.')
    song = MEDSong()
    song.sequences[0].pattern_seq = [0, 'x']
    with pytest.raises(TypeError, match="Play sequence 0: order 1 is 'x', which cannot be saved"):
        song.to_bytes()


def test_hex_volumes_follow_the_version_the_song_saves_as() -> None:
    cells = {(0, 0): (37, 1, 0, 0)}
    data = _mmd23(3, [(4, 8, cells, [], [bytes(32)])], [(b'', [0], [])], [0], [_sample(PCM)], flags=0x10)
    for version, effect in ((3, '0C40'), (2, '0C40'), (0, '0C20')):     # MMD0 blocks store no command data
        song = _load(data)
        song.version = version
        song.add_pattern(8)
        for seq in (0, 1):
            song.add_to_sequence(1) if seq else None
            song.set_volume(seq, 1, 2, 32)
            assert song.get_note_raw(seq, 2, 1).effect == effect
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            again = _load(song.to_bytes())
        for idx in (0, 1):
            pat = again.patterns[idx]
            assert again._volume_of(int(pat.data[1][2].effect[2:], 16), again._is_vol7bit(pat)) == 32


def test_command_data_arrays_lie_one_after_the_other_around_a_page_without_one() -> None:
    cells = {(0, 0): (13, 1, 0x1E, 0x01)}                         # row 0 plays twice
    pages = [{}, {(0, 0): (0x29, 0x10)}]                          # 2910 with its command byte plays an offset
    cmdext = [bytes(16), None, b'\x55' + bytes(15)]               # (page 0 has no array: zeros)
    song = _load(_mmd23(3, [(4, 4, cells, pages, cmdext)], [(b'', [0], [])], [0], [_sample(PCM)]))
    assert song._played_rows(song.patterns[0])[0] == [] and song.get_song_duration() == pytest.approx(0.48)
    song.add_pattern(4)                                           # stores the file anew
    before = song.get_song_duration()
    again = _reload(song)
    regions = again._regions
    assert [regions[('cx', 0, k)][0] - regions[('cx', 0, 0)][0] for k in (1, 2)] == [16, 32]   # one after the other
    assert again.patterns[0]._med_cmdext[1] == bytes(16) and again.patterns[0]._med_cmdext[2][0] == 0x55
    assert again.get_song_duration() == before                     # (openmpt123 too: 0.96 s)


def test_scale_volume_in_a_block_with_more_pages_looks_at_the_rows_around_each_cell(monkeypatch) -> None:
    seen = []
    track_cells = MEDSong._track_cells

    def counting(self, pat, column, *args, **kwargs):
        seen.append(len(column))
        return track_cells(self, pat, column, *args, **kwargs)
    monkeypatch.setattr(MEDSong, '_track_cells', counting)
    for rows in (64, 256):
        cells = {(row, 0): (37, 1, 0, 0) for row in range(rows)} | {(0, 2): (37, 1, 0, 0)}   # (sample 1 in 2 channels)
        pages = [{}, {}, {}, {(0, 3): (0x0A, 0x01)}]
        song = _load(_mmd23(3, [(4, rows, cells, pages, None)], [(b'', [0], [])], [0], [_sample(PCM)]))
        seen.clear()
        song.scale_volume(0.5, channel=0)
        assert _at(song, 0, 0, 5).effect == '0C32'
        assert sum(seen) <= 16 * rows                             # (not rows * rows)


def test_orders_naming_blocks_far_past_the_file_are_saved_as_stored() -> None:
    data = _mmd23(2, [(4, 8, {}, [], None)], [(b'', [0, 300, 0], [])], [0], [_sample(PCM)])
    song = _load(data)
    assert song.pattern_seq == [0, 0] and song.sequences[0].order_list_raw == [0, 300, 0]
    assert song.to_bytes() == data
    song.resize_pattern(0, 9)                                     # stored anew
    assert _reload(song).sequences[0].order_list_raw == [0, 300, 0]


# v1.2.5 audit follow-ups (#288) ---------------------------------------------------------------------------

def test_a_sample_cut_short_by_the_end_of_its_file_copied_mid_file_is_stored_whole() -> None:
    src = MEDSong()
    src.version = 3
    src.get_sample(1).waveform = array.array('b', [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    cut = _load(src.to_bytes()[:-4])                              # 12 bytes at the end of the file, claiming 16
    dst = MEDSong()
    dst.version = 3
    dst.get_sample(1).waveform = array.array('b', [1, 2, 3, 4, 5, 6])          # 12 bytes, mid-file
    dst.get_sample(2).waveform = array.array('b', [99, 98, 97, 96, 95, 94])
    dst = _load(dst.to_bytes())
    dst.copy_sample_from(cut, 1, 1)
    back = _load(dst.to_bytes())
    assert list(back.samples[0].waveform) == [10, 20, 30, 40, 50, 60, 0, 0, 0, 0]
    assert list(back.samples[1].waveform) == [99, 98, 97, 96, 95, 94]
    data = dst.to_bytes()                                         # into the last slot: in place
    dst = _load(data)
    dst.copy_sample_from(cut, 1, 2)
    out = dst.to_bytes()
    assert len(out) == len(data) and list(_load(out).samples[1].waveform) == [10, 20, 30, 40, 50, 60, 0, 0, 0, 0]


def _put_set_sample(song: MEDSong, slot: int, smp: MEDSample) -> None:
    song.set_sample(slot + 1, smp)


def _put_item(song: MEDSong, slot: int, smp: MEDSample) -> None:
    song.samples[slot] = smp


def _put_slice(song: MEDSong, slot: int, smp: MEDSample) -> None:
    song.samples[slot:slot + 1] = [smp]


def _put_insert(song: MEDSong, slot: int, smp: MEDSample) -> None:
    song.samples.insert(slot, smp)
    del song.samples[slot + 1]


_PUT = pytest.mark.parametrize('put', [_put_set_sample, _put_item, _put_slice, _put_insert])


@_PUT
def test_a_sample_of_another_song_put_in_a_slot_of_the_same_number_is_stored_whole(put) -> None:
    src = MEDSong()
    src.version = 3
    src.get_sample(1).waveform = array.array('b', [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    cut = _load(src.to_bytes()[:-4])                              # 12 bytes at the end of the file, claiming 16
    dst = MEDSong()
    dst.version = 3
    dst.get_sample(1).waveform = array.array('b', [1, 2, 3, 4, 5, 6])          # 12 bytes, mid-file
    dst.get_sample(2).waveform = array.array('b', [99, 98, 97, 96, 95, 94])
    dst = _load(dst.to_bytes())
    put(dst, 0, cut.samples[0])
    back = _load(dst.to_bytes())
    assert list(back.samples[0].waveform) == [10, 20, 30, 40, 50, 60, 0, 0, 0, 0]
    assert list(back.samples[1].waveform) == [99, 98, 97, 96, 95, 94]


def _two_songs() -> tuple[MEDSong, MEDSong]:
    a = MEDSong()
    a.get_sample(1).waveform = array.array('b', [1, 2, 3, 4])
    a.samples[0].volume, a.samples[0].name, a.samples[0].hold = 40, 'from A', 3
    b = MEDSong()
    b.get_sample(1).waveform = array.array('b', [9, 9, 9, 9])
    b.samples[0].volume, b.samples[0].name = 64, 'bbbbbb'
    return _load(a.to_bytes()), _load(b.to_bytes())


@_PUT
def test_a_sample_of_another_song_put_in_a_slot_of_the_same_number_keeps_its_settings(put) -> None:
    a, b = _two_songs()
    data = a.to_bytes()
    put(b, 0, a.samples[0])                    # the same object, in both songs
    back = _load(b.to_bytes())
    smp = back.samples[0]
    assert (smp.volume, smp.name, smp.hold, list(smp.waveform)) == (40, 'from A', 3, [1, 2, 3, 4])
    assert back.diff(b) == []
    assert a.to_bytes() == data                # still its own in A


@pytest.mark.parametrize('put', [_put_set_sample, _put_item, None])
@pytest.mark.parametrize('ext', [None, _ext()[:6]], ids=['no_iext', 'iext6'])
@pytest.mark.parametrize('loop', [(17, 33), (0, 2), (0, 140000)])
def test_a_sample_from_a_file_of_loops_in_bytes_keeps_its_loop_in_one_of_loops_in_words(loop, ext, put) -> None:
    # #301: the loop the sample was loaded with needs loops in bytes in the other file too.
    pcm = bytes(range(256)) * 600
    src = _load(_mmd(1, [(4, 4, {})], [0], [_sample(pcm)], exp={'iext': [_ext(flags=0x01, loop=loop)]}))
    dst = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp=None if ext is None else {'iext': [ext]}))
    if put is None:
        dst.copy_sample_from(src, 1, 1)
    else:
        put(dst, 0, src.samples[0])
    back = _load(dst.to_bytes())
    assert (back.samples[0].repeat_point, back.samples[0].repeat_len) == loop and back._ext_size == 18


def test_a_loop_of_odd_length_to_the_end_loaded_from_loops_in_words_stays_in_words_in_any_slot() -> None:
    src = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM + b'\x01')], entries=[(32, 33, 64, 0)]))
    assert (src.samples[0].repeat_point, src.samples[0].repeat_len) == (64, 65)    # (cut to the sample)
    dst = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={'iext': [_ext()[:6]]}))
    dst.copy_sample_from(src, 1, 2)
    back = _load(dst.to_bytes())
    assert (back.samples[1].repeat_point, back.samples[1].repeat_len) == (64, 65) and back._ext_size == 6


def test_one_sample_in_two_slots_is_stored_whole_in_each() -> None:
    a, b = _two_songs()
    b.samples[0] = b.samples[1] = a.samples[0]
    back = _load(b.to_bytes())
    for smp in back.samples[:2]:
        assert (smp.volume, smp.name, smp.hold, list(smp.waveform)) == (40, 'from A', 3, [1, 2, 3, 4])


def test_a_copy_of_the_song_or_its_sample_keeps_the_stored_bytes() -> None:
    import copy
    import pickle
    a, _ = _two_songs()
    a.samples[0].waveform = array.array('b', [1, 2, 3, 5])     # in place: the rest keeps its stored bytes
    a.samples[0].volume = 41
    data = a.to_bytes()
    assert len(data) == len(_two_songs()[0].to_bytes())
    for song in (a.copy(), copy.deepcopy(a), pickle.loads(pickle.dumps(a))):
        assert song.to_bytes() == data
    a.samples[0] = copy.deepcopy(a.samples[0])
    assert a.to_bytes() == data
    clone = a.copy()
    clone.samples[0] = a.samples[0]            # loaded from the same bytes: the same stored slot
    assert clone.to_bytes() == data


def test_scale_tempo_leaves_tempos_a_page_past_the_third_takes_the_place_of() -> None:
    pages = [{}, {}, {}, {(0, 0): (0x0F, 0x20)}]                  # 121 BPM, over the cell's 0F30 (182 BPM)
    data = _mmd23(3, [(4, 8, {(0, 0): (13, 1, 0x0F, 0x30)}, pages, None)], [(b'', [0], [])], [0], [_sample(PCM)])
    song = _load(data)
    before = song.get_song_duration()
    notes = song.scale_tempo(1.25)
    assert _at(song, 0, 0, 0).effect == '0F30' and song.get_song_duration() == before
    assert notes[0] == "1 tempo(s) on command pages past the third are kept as stored (not scaled)"


def _cx_song(pages: list[dict], cmdext: list, missing: tuple = ()) -> bytes:
    """A block of 4 tracks and 4 rows: row 0 plays twice (``1E01``), unless a ``2910`` with a command byte on
    a page takes its place (an offset). ``missing``: pages whose pointer is 0."""
    data = bytearray(_mmd23(3, [(4, 4, {(0, 0): (13, 1, 0x1E, 0x01)}, pages, cmdext)], [(b'', [0], [])], [0],
                            [_sample(PCM)]))
    table = _load(bytes(data))._regions[('ptable', 0)][0]
    for k in missing:
        struct.pack_into('>I', data, table + 4 + 4 * k, 0)
    return bytes(data)


_Z, _V, _P29 = bytes(16), b'\x55' + bytes(15), {(0, 0): (0x29, 0x10)}


@pytest.mark.parametrize('pages, cmdext, missing, seconds', [
    ([{}, _P29], [_Z, _V, _Z], (0,), 0.6),                        # the array of a missing page is read by none
    ([{}, _P29], [_Z, _Z, _V], (0,), 0.48),
    ([{}, {}, {}, {}, _P29], [_Z, _Z, _Z, _Z, _V, _Z], (3,), 0.6),
    ([{}, {}, {}, {}, _P29], [_Z, _Z, _Z, _Z, _V, _Z], (1,), 0.6),
    ([{}, _P29], [None, _V, _V], (), 0.48),                        # no first array: the block's cells read zeros
    ([{}, _P29], [_Z, None, _V], (), 0.48),
    ([{}, _P29], [_Z, _Z, _V], (), 0.48),                          # (openmpt123 agrees on these two)
    ([{}, _P29], [_Z, _V, _Z], (), 0.6),
])
def test_command_data_is_read_one_array_for_each_page_of_the_page_table(pages, cmdext, missing, seconds) -> None:
    # Each array at its own pointer, the table's first for the block's cells and the next one for each page of
    # the page table (#293). Files nodmod stores anew lay them one after the other, and play the same when read
    # from the first array on, one for each page stored (checked against openmpt123).
    data = _cx_song(pages, cmdext, missing)
    song = _load(data)
    assert song.get_song_duration() == pytest.approx(seconds) and song._is_vol7bit(song.patterns[0])
    assert song.to_bytes() == data
    song.set_note(0, 2, 2, 1, 'C-4')                              # in place: the missing page stays so
    assert _reload(song).get_song_duration() == pytest.approx(seconds)
    song.samples[1].waveform = array.array('b', bytes(300))      # stored anew
    back = _reload(song)
    assert back.get_song_duration() == pytest.approx(seconds) and back.diff(song) == []
    regions, stored = back._regions, [0] + [k + 1 for k, page in enumerate(back.patterns[0]._med_pages) if page]
    assert [regions[('cx', 0, k)][0] for k in stored] == [regions[('cx', 0, 0)][0] + 16 * n for n in range(len(stored))]
    if missing and missing[0] < 3:                                # a command on the missing page: it is stored
        song.set_effect(0, 3, 3, '0C20', column=('effect2', 'effect3', 'effect4')[missing[0]])
        assert song.get_song_duration() == pytest.approx(seconds)
        back = _reload(song)
        assert back.patterns[0]._med_pages[missing[0]] is not None
        assert back.get_song_duration() == pytest.approx(seconds)


@pytest.mark.parametrize('missing', [(), (0,)])
def test_a_page_given_commands_takes_no_command_data_it_did_not_play(missing) -> None:
    # #301: a block of two pages (page 0 missing, or empty) whose last array holds a byte for page 1's cell;
    # a third page, or the missing one, given a command there plays it without that byte (checked against
    # openmpt123 on the saved files).
    song = _load(_cx_song([{}, {}], [_Z, _Z, _V], missing))
    assert song.get_song_duration() == pytest.approx(0.6)
    song.set_effect(0, 0, 0, '2910', column='effect4')           # a new page
    assert song.get_song_duration() == pytest.approx(0.6) and _reload(song).get_song_duration() == pytest.approx(0.6)
    song = _load(_cx_song([{}, _P29], [_Z, _V, _Z], missing))
    assert song.get_song_duration() == pytest.approx(0.6)          # (the byte under page 0's cell plays with none)
    song.set_effect(0, 0, 0, '2910', column='effect2')           # page 0's cell, over its array's byte
    assert song.get_song_duration() == pytest.approx(0.6) and _reload(song).get_song_duration() == pytest.approx(0.6)
    assert _reload(song).patterns[0]._med_cmdext[1] == _Z


# Load memory: pointer arrays of entries that load nothing, and structures probe and load count alike (#306, #311)

def _refused(data: bytes) -> tuple[bool, bool]:
    """Whether loading, and probing, refuse ``data`` for claiming far more than its size."""
    try:
        _load(data)
        loads = True
    except NotImplementedError as error:
        assert 'claim far more' in str(error), error
        loads = False
    return not loads, not probe_bytes(data).supported


def _with_blocks(base: bytes, pointers: list[int], *, pad: int = 0, extra: bytes = b'') -> tuple[bytearray, int]:
    """``base`` with ``extra`` (then ``pad`` zeros) appended, and a new block array of ``pointers`` (-1: the
    start of ``extra``); returns the file and where ``extra`` starts."""
    data = bytearray(base) + bytes(len(base) & 1)
    extra_at = len(data)
    data += extra + bytes(pad)
    array_at = len(data)
    data += struct.pack(f'>{len(pointers)}I', *[extra_at if at == -1 else at for at in pointers])
    struct.pack_into('>I', data, 16, array_at)
    struct.pack_into('>H', data, struct.unpack_from('>I', data, 8)[0] + 504, len(pointers))
    return data, extra_at


def _small(version: int) -> bytes:
    if version > 1:
        return _mmd23(version, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], [_sample(PCM)])
    return _mmd(1, [(4, 4, {})], [0], [_sample(PCM)])


@pytest.mark.parametrize('version', [1, 2, 3])
def test_null_block_pointers_in_the_file_are_bounded(version) -> None:
    # #311: 0 pointers the file holds load into empty blocks, as those past its end do; both count against
    # _LOAD_CUT_ENTRIES (before, only those past the end of the file did: 32,767 null pointers took 28 MB).
    base = _small(version)
    first = struct.unpack_from('>I', base, struct.unpack_from('>I', base, 16)[0])[0]
    for count, refused in ((100, False), (1100, True)):
        data, _ = _with_blocks(base, [first] + [0] * count)
        assert _refused(bytes(data)) == (refused, refused), count
    song = _load(bytes(_with_blocks(base, [first] + [0] * 100)[0]))     # (a few null pointers still load)
    assert len(song.patterns) == 101 and _load(song.to_bytes()).patterns[0].n_rows == 4
    # (a block whose header holds no playable size counts too: it loads as an empty block)
    data, _ = _with_blocks(base, [-1] * 1100, extra=bytes(8))
    assert _refused(bytes(data)) == (True, True)


def test_null_play_sequence_and_block_pointers_sharing_one_zero_buffer_are_refused() -> None:
    # #311: the audit's file: 32,767 null block pointers and 65,535 null play sequence pointers in one 256 KiB
    # buffer of zeros (before: probed as supported, and 28 MB to load).
    base = bytearray(_mmd23(2, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], [_sample(PCM)]))
    zeros = len(base)
    base += bytes(4 * 0xFFFF)
    song_at = struct.unpack_from('>I', base, 8)[0]
    struct.pack_into('>I', base, 16, zeros)
    struct.pack_into('>H', base, song_at + 504, 0x7FFF)
    struct.pack_into('>I', base, song_at + 508, zeros)
    struct.pack_into('>H', base, song_at + 522, 0xFFFF)
    assert _refused(bytes(base)) == (True, True)
    struct.pack_into('>H', base, song_at + 504, 1)
    for n_seqs, refused in ((1000, False), (1100, True)):
        struct.pack_into('>H', base, song_at + 522, n_seqs)
        assert _refused(bytes(base)) == (refused, refused), n_seqs


@pytest.mark.parametrize('version', [0, 1, 2])
def test_pointers_to_one_small_block_claim_the_memory_each_block_takes(version) -> None:
    # #314: each block whose bytes another block read already claims the memory its object takes
    # (medsong._block_memory), not only its bytes: 32,767 pointers to one 5-byte MMD0 block claimed 163 KB of a
    # 132 KB file's budget and took 39 MB to load. #326: the object claimed 512 bytes, but a block not yet built
    # takes about 1.1 to 2 KB; it now claims what a pattern of its size claims (2,480 bytes for this 1x1 one),
    # and 40 pointers to that block (a 1.3 KB file) are refused (60 loaded).
    base = bytearray(_small(max(version, 1)))
    if version == 0:
        base[:4] = b'MMD0'
    block = b'\x01\x00' + bytes(3) if version == 0 else struct.pack('>HHI', 1, 0, 0) + bytes(4)
    for count, refused in ((20, False), (40, True), (1000, True)):
        data, _ = _with_blocks(bytes(base), [-1] * count, extra=block)
        assert _refused(bytes(data)) == (refused, refused), count
    song = _load(bytes(_with_blocks(bytes(base), [-1] * 20, extra=block)[0]))
    assert len(song.patterns) == 20 and song.patterns[19].n_rows == 1


def test_overlapping_play_sequences_claim_the_memory_each_takes() -> None:
    # #314: play sequence pointers 4 bytes apart, overlapping in one region of pointers to a shared command
    # table: each sequence claimed 46 bytes but loaded into an object of about 1 KB (a 373 KB file took 32 MB).
    # Each sequence overlapping another now claims its object too (medsong._LOAD_OBJECT), and each command table
    # read again its commands (_LOAD_COMMAND).
    def overlapping(count: int) -> bytes:
        data = bytearray(_small(2))
        data += bytes(-len(data) % 4)
        commands = len(data)
        data += b'\xff\xff\x00\x00'
        region = len(data)
        data += struct.pack('>I', commands) * (count + 11)
        table = len(data)
        data += b''.join(struct.pack('>I', region + 4 * k) for k in range(count))
        song_at = struct.unpack_from('>I', data, 8)[0]
        struct.pack_into('>I', data, song_at + 508, table)
        struct.pack_into('>H', data, song_at + 522, count)
        return bytes(data)
    # (#326: each such sequence claims 768 bytes, as it takes about 700, not 512: 120 of them are refused; 133
    # loaded.)
    for count, refused in ((50, False), (120, True), (3000, True)):
        assert _refused(overlapping(count)) == (refused, refused), count
    assert len(_load(overlapping(50)).sequences) == 50


@pytest.mark.parametrize('stereo', [False, True])
def test_overlapping_instruments_count_against_the_shared_instrument_budget(stereo) -> None:
    # #317: instrument slots 6 bytes apart in one large payload, each naming the rest of it: only slots naming
    # the same pointer counted (63 slots in a 1 MB file took 126 MB to load, 193 MB once decoded). Slots whose
    # bytes overlap those of another now count as those naming one instrument do.
    def overlapping(slots: int, payload: int) -> bytes:
        raw = bytearray(MEDSong().to_bytes())
        song_at = struct.unpack_from('>I', raw, 8)[0]
        raw[song_at + 787] = slots
        array_at = len(raw)
        raw += bytes(4 * slots)
        payload_at = len(raw)
        raw += bytes(payload)
        for k in range(slots):
            at = payload_at + 6 * k
            struct.pack_into('>I', raw, array_at + 4 * k, at)
            channels = 2 if stereo else 1
            struct.pack_into('>Ih', raw, at, (len(raw) - (at + 6)) // channels, 0x20 if stereo else 0)  # (0x20: stereo)
        struct.pack_into('>I', raw, 24, array_at)
        struct.pack_into('>I', raw, 4, len(raw))
        return bytes(raw)
    data = overlapping(63, 200_000)
    assert not probe_bytes(data).supported
    with pytest.raises(NotImplementedError, match='read the same stored data'):
        _load(data)
    data = overlapping(5, 200_000)                  # (a few overlapping slots still load)
    assert probe_bytes(data).supported and len(_load(data).samples[4].waveform) > 0


@pytest.mark.parametrize('kind', [0x20, 0x30])
def test_overlapping_cut_short_stereo_instruments_count_the_bytes_they_keep(kind) -> None:
    # #323: stereo slots 6 bytes apart, each one channel as long as the rest of the file (the right channel past
    # its end): once the padding ran out, they decoded no frame and counted nothing, yet each kept the stored
    # bytes it names (a 1 MB file took 67 MB). Each now counts those bytes, in load() and in the probe.
    def overlapping(slots: int, payload: int) -> bytes:
        raw = bytearray(MEDSong().to_bytes())
        song_at = struct.unpack_from('>I', raw, 8)[0]
        raw[song_at + 787] = slots
        array_at = len(raw)
        raw += bytes(4 * slots)
        payload_at = len(raw)
        raw += bytes(payload)
        for k in range(slots):
            at = payload_at + 6 * k
            struct.pack_into('>I', raw, array_at + 4 * k, at)
            struct.pack_into('>Ih', raw, at, len(raw) - at - 6, kind)
        struct.pack_into('>I', raw, 24, array_at)
        struct.pack_into('>I', raw, 4, len(raw))
        return bytes(raw)
    data = overlapping(63, 1_000_000)
    assert not probe_bytes(data).supported
    with pytest.raises(NotImplementedError, match='read the same stored data'):
        _load(data)
    data = overlapping(3, 1_000_000)                # (a few still load)
    assert probe_bytes(data).supported and _load(data).samples[2].instrument_type == kind


def _block_info(name_at: int = 0, name_len: int = 0, table: int = 0, ext: int = 0) -> bytes:
    return struct.pack('>IIIII', 0, name_at, name_len, table, ext) + bytes(16)


@pytest.mark.parametrize('version', [1, 2, 3])
def test_probe_counts_block_names_as_load_does(version) -> None:
    # #306: blocks whose info names one large region are refused by load once they claim more than 4 times the
    # file and 64 KiB; the probe now counts block info too (it accepted these).
    for n, refused in ((2, False), (12, True)):
        # A 1-track, 1-row block whose info names (nearly) the whole file as its name.
        data, extra_at = _with_blocks(_small(version), [0] * n, pad=32768,
                                      extra=_block_info(52, 0x7FFFFFFF) + struct.pack('>HHI', 1, 0, 0) + bytes(4))
        struct.pack_into('>I', data, extra_at + 36 + 4, extra_at)
        struct.pack_into(f'>{n}I', data, struct.unpack_from('>I', data, 16)[0], *[extra_at + 36] * n)
        assert _refused(bytes(data)) == (refused, refused), n


@pytest.mark.parametrize('version', [1, 2, 3])
def test_probe_counts_command_pages_and_data_as_load_does(version) -> None:
    # #306: a 4-track, 64-row block with 64 command pages and 65 command data arrays, all naming one region.
    pages, cells = 64, 4 * 64
    for n, refused in ((1, False), (3, True)):
        head = struct.pack('>HHI', 4, 63, 0) + bytes(4 * cells)
        tables = 36 + 4 + 4 * pages + 4 * (pages + 1)
        data, extra_at = _with_blocks(_small(version), [0] * n, pad=2 * cells, extra=head + bytes(tables))
        info_at = extra_at + len(head)
        table, ext, region = info_at + 36, info_at + 40 + 4 * pages, extra_at + len(head) + tables
        data[info_at:info_at + 36] = _block_info(table=table, ext=ext)
        struct.pack_into('>HH', data, table, pages, 0)
        struct.pack_into(f'>{pages}I', data, table + 4, *[region] * pages)
        struct.pack_into(f'>{pages + 1}I', data, ext, *[region] * (pages + 1))
        struct.pack_into('>I', data, extra_at + 4, info_at)
        struct.pack_into(f'>{n}I', data, struct.unpack_from('>I', data, 16)[0], *[extra_at] * n)
        assert _refused(bytes(data)) == (refused, refused), n


@pytest.mark.parametrize('commands', [False, True])
def test_probe_counts_play_sequences_as_load_does(commands) -> None:
    # #306: play sequences that repeat onto one long one, or onto one whose command table runs to the end of the
    # file, are refused by load past the budget; the probe counts their orders and command tables too.
    base = bytearray(_mmd23(2, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], [_sample(PCM)]))
    base += bytes(len(base) & 1)
    seq_at = len(base)
    base += bytes(32) + struct.pack('>IIH', seq_at + 42 if commands else 0, 0, 0 if commands else 0xFFFF)
    base += bytes(32768)
    song_at = struct.unpack_from('>I', base, 8)[0]
    # (#314: a command table read again claims the memory of its commands, 64 bytes each: the second pointer
    # to a table of 8,192 commands, zeros to the end of the file, is refused too. #326: a sequence read again
    # claims 48 bytes for each order, as its orders take up to 46: the second pointer to one of 16,363 orders, in
    # a 34 KB file, is refused; 12 were before.)
    for n, refused in ((1, False), (2, True)):
        data = base + struct.pack(f'>{n}I', *[seq_at] * n)
        struct.pack_into('>I', data, song_at + 508, len(base))
        struct.pack_into('>H', data, song_at + 522, n)
        assert _refused(bytes(data)) == (refused, refused), n


def test_an_odd_loop_from_loops_in_words_survives_longer_data() -> None:
    # #308: a loop loaded from loops in words, cut to its sample (an odd length ending at its end), was saved in
    # words once the sample got longer data: it reloaded as (64, 66), or (64, 64) once copied to another song.
    src = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM + b'\x01')], entries=[(32, 33, 64, 0)]))
    smp = src.samples[0]
    assert (smp.repeat_point, smp.repeat_len) == (64, 65)
    smp.waveform = array.array('b', bytes(len(smp.waveform) + 100))
    back = _load(src.to_bytes())
    assert (back.samples[0].repeat_point, back.samples[0].repeat_len) == (64, 65)
    dst = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={'iext': [_ext()[:6]]}))
    dst.copy_sample_from(src, 1, 2)
    again = _load(dst.to_bytes())
    assert (again.samples[1].repeat_point, again.samples[1].repeat_len) == (64, 65)
    # (with its data, the loop keeps loops in words: still cut to the sample's end)
    plain = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM + b'\x01')], entries=[(32, 33, 64, 0)]))
    assert plain._ext_size == 0 and _load(plain.to_bytes())._ext_size == 0
    other = _load(_mmd(1, [(4, 4, {})], [0], [_sample(PCM)], exp={'iext': [_ext()[:6]]}))
    other.copy_sample_from(plain, 1, 2)
    assert _load(other.to_bytes())._ext_size == 6


def test_probe_reads_overlapping_play_sequences_once(monkeypatch, tmp_path) -> None:
    # Play sequences 4 bytes apart in one region, all naming one command table: the probe read 64 KiB per
    # sequence (30,000 of them: 1.97 GB from a 373 KB file). It reads each byte of the file at most once. (Since
    # #314 each sequence overlapping another claims the memory of its object, 768 bytes since #326: 400 of them
    # still load, 500 did.)
    from nodmod import _module_io
    data = bytearray(_mmd23(2, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], [_sample(PCM)]))
    data += bytes(-len(data) % 4)
    commands = len(data)
    data += b'\xff\xff\x00\x00' + bytes(70000)
    region = len(data)
    n = 400
    data += struct.pack('>I', commands) * (n + 11)
    table = len(data)
    data += b''.join(struct.pack('>I', region + 4 * k) for k in range(n))
    song_at = struct.unpack_from('>I', data, 8)[0]
    struct.pack_into('>I', data, song_at + 508, table)
    struct.pack_into('>H', data, song_at + 522, n)
    path = tmp_path / 'seq.mmd2'
    path.write_bytes(bytes(data))
    read = [0]
    at = _module_io.Peek.at

    def counting(self, offset, length):
        out = at(self, offset, length)
        read[0] += len(out)
        return out
    monkeypatch.setattr(_module_io.Peek, 'at', counting)
    assert probe_file(str(path)).supported
    assert read[0] < 2 * len(data)                  # (before: 500 reads of 64 KiB, 400 times the file)
