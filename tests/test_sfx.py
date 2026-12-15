"""SoundFX modules (#150): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

import io
import struct

import pytest

from nodmod import MODSong, SFXSong, decode_effect, detect_format, format_named_effect, load_song, probe_file
from nodmod.sfxsong import sfx_header_problem


def _sample_header(name: bytes = b'', oneshot: int = 0, finetune: int = 0, volume: int = 64,
                   loop_start: int = 0, loop_words: int = 1) -> bytes:
    return name.ljust(22, b'\x00') + struct.pack('>HBBHH', oneshot, finetune, volume, loop_start, loop_words)


def _build(n_samples: int = 15, *, timer: int = 14565, orders=(0,), restart: int = 0, cells=None,
           samples=None, unknown: bytes = bytes(14), extra: bytes = bytes(4), tail: bytes = b'') -> bytes:
    """A SoundFX file: ``cells`` maps (pattern, row, channel) to 4 bytes, ``samples`` index to (header, data)."""
    samples = samples or {}
    lengths, headers, bodies = [], b'', b''
    for idx in range(n_samples):
        header, body = samples.get(idx, (_sample_header(), b''))
        lengths.append(len(body))
        headers += header
        bodies += body
    out = struct.pack(f'>{n_samples}I', *lengths)
    out += (b'SONG' if n_samples == 15 else b'SO31') + struct.pack('>H', timer) + unknown
    out += headers + bytes([len(orders), restart]) + bytes(orders).ljust(128, b'\x00')
    if n_samples == 31:
        out += extra
    patterns = bytearray(1024 * (max(orders, default=-1) + 1))
    for (pat, row, ch), raw in (cells or {}).items():
        at = 1024 * pat + 16 * row + 4 * ch
        patterns[at:at + 4] = raw
    return out + bytes(patterns) + bodies + tail


def _write(tmp_path, data: bytes, name: str = 'song.sfx') -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def _cell(period: int = 0, sample: int = 0, command: int = 0, param: int = 0) -> bytes:
    return bytes([(sample & 0xF0) | (period >> 8), period & 0xFF, (sample & 0x0F) << 4 | command, param])


def test_new_song() -> None:
    song = SFXSong()
    assert (song.n_channels, song.n_sample_slots, len(song.samples)) == (4, 15, 15)
    assert (song.default_speed, song.default_tempo, song.timer) == (6, 122.0, 14565)
    assert song.songname == '' and song.file_extension == 'sfx' and song._tracker_text() == 'SoundFX 1.0'
    with pytest.raises(ValueError, match="no song title"):
        song.songname = 'x'
    assert SFXSong(31).n_sample_slots == 31
    with pytest.raises(ValueError, match="15 or 31"):
        SFXSong(16)


def test_load_reads_cells_samples_and_orders(tmp_path) -> None:
    data = _build(orders=(1, 0, 1), restart=2, cells={
        (0, 0, 0): _cell(428, 1, 1, 0x37),          # C-5, sample 1, arpeggio
        (0, 1, 1): b'\xff\xfe\x00\x00',              # STP
        (0, 2, 2): b'\xff\xfd\x12\x34',              # PIC: nothing (stray bytes kept)
        (0, 3, 3): b'\xff\xfc\x00\x00',              # BRK
        (1, 5, 0): _cell(856, 2, 2, 0x50),           # C-4, sample 2, portamento down 5
    }, samples={
        0: (_sample_header(b'bass\x01', oneshot=3, volume=70, finetune=0x13), b'\x01\x02\x03\x04\x05\x06\x07\x08'),
        1: (_sample_header(b'lead', oneshot=2, loop_start=2, loop_words=3), bytes(range(10))),
    })
    song = load_song(_write(tmp_path, data))
    assert type(song) is SFXSong and song.load_warnings == []
    assert song.pattern_seq == [1, 0, 1] and len(song.patterns) == 2 and song.restart_position == 2
    cells = [song.patterns[0].data[c][r] for c, r in ((0, 0), (1, 1), (2, 2), (3, 3))]
    assert [(n.period, n.instrument_idx, n.effect) for n in cells] == [
        ('C-5', 1, '137'), ('stp', 0, ''), ('', 0, ''), ('brk', 0, '')]
    assert song.patterns[1].data[0][5].effect == '250'
    bass, lead = song.samples[:2]
    assert (bass.name, bass.volume, bass.finetune, list(bass.waveform)) == ('bass', 64, 3, [1, 2, 3, 4, 5, 6])
    assert (bass.repeat_point, bass.repeat_len) == (0, 0)             # one-shot: 3 words of the 8 bytes
    assert len(lead.waveform) == 10 and (lead.repeat_point, lead.repeat_len) == (2, 6)   # looped: all 10 bytes
    assert song.view().restart_position == 2


def test_resave_is_byte_identical_and_edits_touch_only_their_cell(tmp_path) -> None:
    data = _build(n_samples=31, timer=9000, orders=(0, 0), restart=7, unknown=b'\x01' * 14, extra=b'abcd',
                  tail=b'stray', cells={(0, 2, 2): b'\xff\xfd\x12\x34', (0, 0, 0): _cell(0x1AC, 1, 0xC, 0x22)},
                  samples={0: (_sample_header(b'x\x1f', oneshot=1, volume=99), b'\x05\x06\x07'),
                           3: (_sample_header(oneshot=1), b'')})
    path = _write(tmp_path, data)
    song = load_song(path)
    out = tmp_path / 'again.sfx'
    song.save(str(out))
    assert out.read_bytes() == data
    song.set_note(0, 1, 9, 1, 'D-5', '305')
    song.save(str(out))
    changed = out.read_bytes()
    diffs = [i for i in range(len(data)) if data[i] != changed[i]]
    cell = len(data) - 3 - 5 - 1024 + 16 * 9 + 4
    assert len(changed) == len(data) and diffs and all(cell <= i < cell + 4 for i in diffs)
    assert load_song(str(out)).patterns[0].data[1][9].effect == '305'


def test_empty_slot_with_a_one_word_length_is_empty(tmp_path) -> None:
    """Many files give empty slots a one-shot length of 1 word: OpenMPT reads no data for them."""
    song = load_song(_write(tmp_path, _build(samples={2: (_sample_header(oneshot=1), b'')})))
    assert len(song.samples[2].waveform) == 0 and song.load_warnings == []


def test_probe_and_detection(tmp_path) -> None:
    path = _write(tmp_path, _build(n_samples=31, orders=(0, 2, 1)), 'song.bin')
    assert detect_format(path) == 'sfx'
    result = probe_file(path)
    assert result.supported and result.loader == 'SFXSong'
    assert result.metadata == {'n_samples': 31, 'n_channels': 4, 'n_orders': 3, 'n_patterns': 3}


@pytest.mark.parametrize("data, reason", [
    (_build(timer=177), "timer value is below 178"),
    (b'\x00' * 200, "no 'SONG'"),
    (_build(samples={0: (_sample_header(), b'')})[:60] + b'SONG', "shorter than the SoundFX header"),
])
def test_header_problems(data, reason) -> None:
    assert reason in sfx_header_problem(data)


def test_header_problems_need_the_whole_header(tmp_path) -> None:
    data = bytearray(_build())
    data[0:4] = struct.pack('>I', 131073)
    assert "at most 131072" in sfx_header_problem(bytes(data))
    data = bytearray(_build())
    data[0x3C + 20 + 15 * 30] = 129
    assert "129 orders" in sfx_header_problem(bytes(data))
    path = _write(tmp_path, bytes(data))
    with pytest.raises(NotImplementedError, match="Not a SoundFX module: 129 orders"):
        SFXSong().load(path)


def test_round_trip_of_a_new_song(tmp_path) -> None:
    for n_samples in (15, 31):
        song = SFXSong(n_samples)
        song.load_sample_from_raw([0.5, -0.5] * 100, n_samples)
        song.set_sample_loop(n_samples, 50, 100)
        song.add_pattern()
        song.set_note(0, 0, 0, n_samples, 'C-3', '137')
        song.set_note(0, 1, 4, 0, 'stp')
        song.set_pattern_break(0, 2, 15, 0)
        song.set_portamento(1, 0, 3, -5)
        song.set_portamento(1, 0, 4, 7)
        song.set_default_tempo(140)
        song.pattern_seq = [0, 1, 0]
        path = tmp_path / f'new{n_samples}.sfx'
        song.save(str(path))
        back = load_song(str(path))
        assert back.diff(song) == [] and back.n_sample_slots == n_samples
        assert [back.patterns[1].data[0][r].effect for r in (3, 4)] == ['250', '207']
        assert back.default_tempo == 140.0039          # timer round(14565 * 122 / 140) = 12692
        again = tmp_path / 'again.sfx'
        back.save(str(again))
        assert again.read_bytes() == path.read_bytes()


def test_timing_follows_breaks_and_the_header_tempo() -> None:
    song = SFXSong()
    song.add_pattern()
    song.pattern_seq = [0, 1]
    tick = 2.5 / 122
    assert song.get_song_duration() == pytest.approx(128 * 6 * tick)
    song.set_note(0, 3, 15, 0, 'brk')                 # pattern 0 ends after row 15
    assert song.get_song_duration() == pytest.approx(80 * 6 * tick)
    assert song.get_effective_row_count(0) == 16
    song.set_default_tempo(61)
    assert song.get_song_duration() == pytest.approx(80 * 6 * 2.5 / song.default_tempo)
    assert song._tracker_text() == 'SoundFX 1.9'


def test_version_text_follows_openmpt() -> None:
    song = SFXSong()
    assert song._tracker_text() == 'SoundFX 1.0'
    song.set_note(0, 0, 0, 1, 'B-3')                  # below C-4
    assert song._tracker_text() == 'SoundFX 1.8'
    song.convert_to_31_samples()
    assert song._tracker_text() == 'SoundFX 2.0 / MultiMedia Sound' and len(song.samples) == 31


def test_special_cells_hold_nothing_else() -> None:
    song = SFXSong()
    song.set_note(0, 0, 0, 1, 'C-5', '137')
    song.set_note(0, 0, 0, 0, 'STP')                  # replaces the whole cell
    cell = song.patterns[0].data[0][0]
    assert (cell.period, cell.instrument_idx, cell.effect) == ('stp', 0, '')
    with pytest.raises(ValueError, match="no sample or effect"):
        song.set_note(0, 0, 1, 1, 'brk')
    with pytest.raises(ValueError, match="no sample or effect"):
        song.set_note(0, 0, 1, 0, 'brk', '300')
    with pytest.raises(ValueError, match="row 0"):
        song.set_pattern_break(0, 0, 2, 5)
    song.set_note(0, 1, 2, 1, 'C-5')
    with pytest.raises(ValueError, match="not empty"):
        song.set_pattern_break(0, 1, 2, 0, if_occupied='raise')


def test_operation_stealth_breaks_read_as_stops(tmp_path) -> None:
    """The BOND23 / BOND32 conversions stored STP as BRK; OpenMPT reads them back by the first sample's name."""
    data = _build(cells={(0, 0, 0): b'\xff\xfc\x00\x00'},
                  samples={0: (_sample_header(b'BASSE2.AMI', oneshot=1), b'\x00\x00')})
    song = load_song(_write(tmp_path, data))
    assert song.patterns[0].data[0][0].period == 'stp' and song.get_effective_row_count(0) == 64
    out = tmp_path / 'again.sfx'
    song.save(str(out))
    assert out.read_bytes() == data
    song.set_note(0, 1, 0, 0, 'brk')
    with pytest.raises(ValueError, match="BASSE2.AMI"):
        song.save(str(out))


def test_effect_names() -> None:
    assert (decode_effect('137', 'sfx').name, decode_effect('137', 'sfx').value) == ('arpeggio', 0x37)
    assert (decode_effect('250', 'sfx').name, decode_effect('250', 'sfx').value) == ('portamento_down', 5)
    assert (decode_effect('207', 'sfx').name, decode_effect('207', 'sfx').value) == ('portamento_up', 7)
    assert decode_effect('200', 'sfx').name is None and decode_effect('257', 'sfx').name is None
    assert decode_effect('7A3', 'sfx2').name == 'note_slide_down' and decode_effect('620', 'sfx').name == 'volume_down'
    assert format_named_effect('sfx', 'portamento_down', 15) == '2F0'
    for bad in (0, 16):                          # '200' would be no slide at all
        with pytest.raises(ValueError, match="1-15"):
            format_named_effect('sfx', 'portamento_up', bad)


def test_refused_edits() -> None:
    song = SFXSong()
    for call in (lambda: song.set_tempo(0, 0, 0, 125), lambda: song.set_speed(0, 0, 0, 3),
                 lambda: song.set_volume(0, 0, 0, 32), lambda: song.add_channel(),
                 lambda: song.set_default_speed(3)):
        with pytest.raises(NotImplementedError):
            call()
    with pytest.raises(ValueError, match="BPM"):
        song.set_default_tempo(20)
    with pytest.raises(ValueError, match="whole number of words"):
        song.set_sample_loop(1, 0, 5)
    assert song.scale_tempo(2) != [] and song.timer == round(14565 * 122 / 244.0)


def test_unreferenced_patterns_are_not_lost_silently(tmp_path) -> None:
    song = SFXSong()
    song.add_pattern()
    song.pattern_seq = [0]
    song.save(str(tmp_path / 'a.sfx'))                # empty: dropped
    song.patterns[1].data[0][0].period = 'C-5'
    with pytest.raises(ValueError, match="Pattern 1 is not in the order list"):
        song.save(str(tmp_path / 'b.sfx'))


# v1.1.8 audit (#167) ---------------------------------------------------------------


def _with_sample() -> SFXSong:
    song = SFXSong()
    song.load_sample_from_raw([0.5, -0.5] * 20, 1)
    return song


def test_stop_and_break_cells_recall_no_sample() -> None:
    song = _with_sample()
    song.set_note(0, 0, 0, 1, 'C-3')
    song.set_note(0, 0, 1, 0, 'stp')
    song.set_note(0, 0, 2, 0, 'brk')
    assert [song.get_note(0, row, 0).instrument_idx for row in (1, 2)] == [0, 0]
    played = [row.cells[0].instrument_idx for row in song.iter_playback_rows(include_cells=True) if row.row in (1, 2)]
    assert played == [0, 0]
    song.transpose(2)
    assert [song.get_note(0, row, 0).period for row in range(3)] == ['D-3', 'stp', 'brk']


def test_stop_and_break_cells_take_no_effect() -> None:
    song = _with_sample()
    for special in ('stp', 'brk'):
        song.set_note(0, 0, 0, 0, special)
        with pytest.raises(ValueError, match="holds no effect"):
            song.set_effect(0, 0, 0, '137')
        song.set_effect(0, 0, 0, '')                         # writing nothing is fine


def test_clearing_or_muting_a_channel_keeps_its_breaks() -> None:
    song = _with_sample()
    song.set_note(0, 0, 15, 0, 'brk')
    song.set_note(0, 0, 3, 1, 'C-3', '137')
    song.set_channel_enabled(0, False)
    assert song._render_source().get_effective_row_count(0) == 16
    song.set_channel_enabled(0, True)
    song.clear_channel_notes(0)
    assert song.get_effective_row_count(0) == 16 and song.get_note(0, 3, 0).is_empty()


def test_scale_volume_of_a_channel_lists_what_it_cannot_scale() -> None:
    song = _with_sample()
    song.set_note(0, 0, 0, 1, 'C-3', '520')
    song.set_note(0, 1, 0, 1, 'C-3')                         # sample 1 also plays on channel 1
    notes = song.scale_volume(0.5, channel=0)
    assert notes and song.get_sample(1).volume == 64
    assert song.get_note(0, 0, 0).effect == '510'            # 5xx raises the volume by xx: scaled with it
    song.scale_volume(0.5, sample=1)
    assert song.get_sample(1).volume == 32 and song.get_note(0, 0, 0).effect == '508'


def test_diff_sees_the_restart_position() -> None:
    a, b = _with_sample(), _with_sample()
    b.set_restart_position(1)
    assert [d.field for d in a.diff(b)] == ['restart_position']


def test_sample_edits_check_what_the_file_stores(tmp_path) -> None:
    song = _with_sample()
    for n in (131072, 131071):                               # unlooped: at most 65535 words
        with pytest.raises(ValueError):
            song.set_sample_pcm(1, bytes(n))
    song.set_sample_pcm(1, bytes(131070))
    with pytest.raises(ValueError, match="at least 4 bytes"):
        song.set_sample_loop(1, 0, 2)
    song.set_sample_pcm(1, bytes(20))
    song.set_sample_loop(1, 2, 6)
    song.set_sample_pcm(1, bytes(7))                         # the cut loop would be (2, 5): odd
    assert (song.get_sample(1).repeat_point, song.get_sample(1).repeat_len) == (2, 4)
    song.set_sample_pcm(1, bytes(5))                         # (2, 3) is too short: no loop
    assert (song.get_sample(1).repeat_point, song.get_sample(1).repeat_len) == (0, 0)
    path = _write(tmp_path, b'')
    song.save(path)
    assert load_song(path).diff(song) == []

    data = _build(samples={0: (_sample_header(b'long', 0, loop_start=0, loop_words=32768), bytes(131072))})
    long = load_song(_write(tmp_path, data, 'long.sfx'))       # a looped file sample can be 131072 bytes
    assert len(long.get_sample(1).waveform) == 131072 and long.get_sample(1).repeat_len == 65536
    with pytest.raises(ValueError, match="without a loop"):
        long.set_sample_loop(1, 0, 0)


def test_other_refused_values() -> None:
    song = _with_sample()
    with pytest.raises(TypeError):
        song.set_pattern_break(0, 0, 0, False)
    with pytest.raises(ValueError, match="Invalid tempo"):
        song.set_default_tempo(1e-320)
    with pytest.raises(TypeError):
        song.scale_tempo('bad')
    src = SFXSong(31)
    src.set_note(0, 0, 0, 20, 'C-3')
    with pytest.raises(ValueError, match="convert_to_31_samples"):
        SFXSong(15).copy_pattern_from(src, 0)


def test_a_header_cut_before_the_timer_says_so() -> None:
    data = _build(31)
    for cut in range(128, 144):                              # the SO31 signature is there, the header is not
        problem = sfx_header_problem(data[:cut])
        assert problem and 'timer' not in problem
    assert sfx_header_problem(data[:129]) == "the file is shorter than the SoundFX header"


def test_restart_position_calls_match_mod() -> None:
    """SoundFX stores a restart order: get_restart_position as well as set_restart_position (#170)."""
    song = SFXSong()
    song.add_pattern()
    song.set_sequence([0, 1, 0])
    song.set_restart_position(2)
    assert song.get_restart_position() == song.get_restart_position(raw=True) == song.restart_position == 2
    song.set_restart_position(None)
    assert song.get_restart_position() == 0


def _soundtracker_shaped_sfx() -> bytes:
    """A SoundFX file whose header also passes the 15-sample Soundtracker plausibility checks."""
    samples = {i: (_sample_header(f'sample {i}'.encode(), oneshot=0x100, loop_words=1), bytes(range(256)) * 4)
               for i in range(4)}
    samples.update({i: (_sample_header(volume=0), b'') for i in range(4, 15)})
    return _build(samples=samples, cells={(0, 0, 0): _cell(428, 1)}, orders=(0, 1))


@pytest.mark.parametrize('signature', [b'SONG', b'\x00ONG', b'XXXX'])
def test_mod_load_refuses_a_soundfx_file_as_a_soundtracker_module(tmp_path, signature) -> None:
    # #331: MODSong.load took a SoundFX file (its signature damaged or not) for a 15-sample Soundtracker
    # module; probe_file and load_song do not either, whatever its name.
    data = _soundtracker_shaped_sfx()
    data = data[:60] + signature + data[64:]
    song = MODSong()
    with pytest.raises(NotImplementedError, match="SoundFX"):
        song.load(io.BytesIO(data), filename='easylife.sfx')
    for name in ('song.mod', 'song', 'song.stk', 'song.sfx'):
        path = _write(tmp_path, data, name)
        if signature == b'SONG':
            assert type(load_song(path)) is SFXSong
            continue
        assert detect_format(path) != 'mod' or not probe_file(path).supported
        with pytest.raises((NotImplementedError, ValueError)):
            load_song(path)
