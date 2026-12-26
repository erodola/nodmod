"""Soundtracker Pro II modules (#151): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

from pathlib import Path
import struct

import pytest

from nodmod import STPSong, decode_effect, detect_format, format_named_effect, load_song, probe_file
from nodmod.stpsong import stp_header_problem

TICK = 0.02   # at 125 BPM (CIA timer value 3546)


def _header(version: int, orders, *, rows: int = 64, speed: int = 6, frac: int = 0, timer: int = 3546,
            n_samples: int = 0, struct_size: int = 82) -> bytes:
    out = b'STP3' + struct.pack('>HBB', version, len(orders), rows) + bytes(orders).ljust(128, b'\x00')
    out += struct.pack('>HHHHIH', speed, frac, timer, 2, 0, 50) + bytes(50) + struct.pack('>HH', n_samples,
                                                                                          struct_size)
    return out


def _cells(rows: int, channels: int, cells) -> bytes:
    body = bytearray(rows * channels * 4)
    for (row, ch), raw in (cells or {}).items():
        body[(row * channels + ch) * 4:(row * channels + ch) * 4 + 4] = bytes(raw)
    return bytes(body)


def _sample_v2(idx: int, data: bytes, *, name: bytes = b'', path: bytes = b'', volume: int = 64,
               loop=(0, 0), finetune: int = 0) -> bytes:
    front = path + b'\x00' + b'\x00' + name + b'\x00'
    front += b'\x00' * (len(front) % 2)
    chunk = front + struct.pack('>IBBIIHHBB', len(data), volume, 0, *loop, 0, 16574, finetune, 0)
    return struct.pack('>HI', idx, len(chunk) + 2) + chunk + struct.pack('>H', 0)


def _sample_v1(idx: int, data: bytes, *, name: bytes = b'', volume: int = 64, loop=(0, 0)) -> bytes:
    chunk = b'df0:'.ljust(31, b'\x00') + b'\x00' + name.ljust(30, b'\x00')
    chunk += struct.pack('>IBBIIHHBB', len(data), volume, 0, *loop, 0, 16574, 0, 0)
    return struct.pack('>H', idx) + chunk + struct.pack('>H', 0)


def _build(patterns, *, version: int = 2, orders=(0,), samples=(), file_order=None, tail: bytes = b'',
           **header) -> bytes:
    """``patterns``: {index: (rows, channels, {(row, ch): (sample, note, command, param)})};
    ``samples``: [(index, data, entry bytes)]."""
    if version == 0:
        rows = next(iter(patterns.values()))[0]
        out = _header(0, orders, rows=rows, n_samples=len(samples), **header)
        out += b''.join(entry for _, _, entry in samples) + struct.pack('>H', len(patterns))
        out += b''.join(_cells(rows, 4, patterns[p][2]) for p in sorted(patterns))
    else:
        out = _header(version, orders, n_samples=len(samples), struct_size=4 if version == 2 else 82, **header)
        out += b''.join(entry for _, _, entry in samples)
        for p in file_order or sorted(patterns):
            rows, channels, cells = patterns[p]
            out += struct.pack('>HHH', p, rows, channels) + _cells(rows, channels, cells)
        out += b'\xff\xff' + b'\xff\xff' + bytes(range(1, 18)) + b'\x1b' * 17
    return out + b''.join(data for _, data, _ in sorted(samples)) + tail


def _write(tmp_path, data: bytes, name: str = 'song.stp') -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_new_song(tmp_path) -> None:
    song = STPSong()
    assert (song.n_channels, len(song.samples), song.pattern_seq, song.version) == (4, 255, [0], 2)
    assert (song.default_speed, song.default_tempo, song.speed_fraction, song.songname) == (6, 125.0, 0, '')
    assert song.file_extension == 'stp' and song._tracker_text() == 'Soundtracker Pro II v2'
    assert song.get_song_duration() == pytest.approx(64 * 6 * TICK)
    path = _write(tmp_path, b'')
    song.save(path)
    assert stp_header_problem(Path(path).read_bytes()) is None
    back = load_song(path)
    assert type(back) is STPSong and back.diff(song) == [] and back.load_warnings == []
    with pytest.raises(ValueError, match="no song title"):
        song.songname = 'x'


@pytest.mark.parametrize('version', [1, 2])
def test_load_cells_samples_and_save_byte_for_byte(tmp_path, version) -> None:
    cells = {(0, 0): (3, 24, 0x4F, 0x05),     # C-4, sample 3, speed 5
             (1, 1): (0, 0, 0x0D, 0x20),      # volume slide down 2
             (2, 2): (7, 0, 0x00, 0x00),      # a sample without a note
             (3, 3): (0, 96, 0x00, 0x00)}     # note byte 96: OpenMPT plays nothing
    one = (lambda idx, data, **kw: _sample_v2(idx, data, **kw)) if version == 2 else \
        (lambda idx, data, **kw: _sample_v1(idx, data, **{k: v for k, v in kw.items() if k in ('name', 'loop')}))
    samples = [(3, b'\x01\x02\x03\x04', one(3, b'\x01\x02\x03\x04', name=b'kick', loop=(1, 10))),
               (1, b'\x05' * 6, one(1, b'\x05' * 6, name=b'snare'))]
    data = _build({0: (16, 4, cells), 2: (8, 2, {})}, version=version, orders=(0, 2, 1), samples=samples,
                  file_order=[2, 0], tail=b'junk')
    path = _write(tmp_path, data)
    song = load_song(path)
    assert type(song) is STPSong and song.load_warnings == [] and song.version == version
    assert song.pattern_seq == [0, 2, 1] and [song.patterns[p].n_rows for p in (0, 2)] == [16, 8]
    assert repr(song.patterns[0].data[0][0]) == 'C-4 03 4F05'
    assert repr(song.patterns[0].data[1][1]) == '--- -- 0D20'
    assert song.patterns[0].data[2][2].instrument_idx == 7 and song.patterns[0].data[3][3].is_empty()
    kick, snare = song.get_sample(3), song.get_sample(1)
    assert (kick.name, list(kick.waveform), kick.repeat_point, kick.repeat_len) == ('kick', [1, 2, 3, 4], 1, 3)
    assert (snare.name, snare.repeat_len) == ('snare', 0)
    # pattern 1 is not stored: its order is skipped; speed 5 from the first row
    assert song.get_song_duration() == pytest.approx((16 + 8) * 5 * TICK)
    out = _write(tmp_path, b'', 'out.stp')
    song.save(out)
    assert Path(out).read_bytes() == data
    song.set_note(0, 3, 5, 2, 'B-8', '4F03')
    song.set_sample_name(3, 'renamed')
    song.set_sample_loop(1, 2, 3)
    song.set_default_speed(4, fraction=2)
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == [] and back.speed_fraction == 2
    assert back.get_song_duration() == song.get_song_duration()


def test_fractional_speed_in_file_order(tmp_path) -> None:
    """OpenMPT adds a tick to every other row for a fraction of 2, scanning patterns in file order."""
    song = load_song(_write(tmp_path, _build({0: (64, 4, {})}, frac=2)))
    assert song.speed_fraction == 2
    assert song.get_song_duration() == pytest.approx((64 * 6 + 32) * TICK)
    busy = {(0, ch): (0, 0, 0x01, 1) for ch in range(4)}    # row 0: no free channel, no extra tick
    song = load_song(_write(tmp_path, _build({0: (64, 4, busy)}, frac=2)))
    assert song.get_song_duration() == pytest.approx((64 * 6 + 31) * TICK)
    # pattern 0 (stored first) sets the fraction for pattern 1, though 1 plays first
    data = _build({0: (64, 4, {(0, 0): (0, 0, 0x0F, 0x62)}), 1: (64, 4, {})}, orders=(1, 0))
    song = load_song(_write(tmp_path, data))
    assert song.get_song_duration() == pytest.approx((64 * 6 + 32 + 64 * 6 + 31) * TICK)
    song.set_effect(1, 0, 0, '0F60')        # no fraction any more
    assert song.get_song_duration() == pytest.approx(2 * 64 * 6 * TICK)
    out = _write(tmp_path, b'', 'out.stp')
    song.save(out)
    assert load_song(out).get_song_duration() == song.get_song_duration()


def test_timing_commands(tmp_path) -> None:
    song = load_song(_write(tmp_path, _build({0: (64, 4, {(10, 1): (0, 0, 0x12, 0x10)}), 1: (64, 4, {})},
                                             orders=(0, 1))))
    assert song.get_song_duration() == pytest.approx((11 + 48) * 6 * TICK)     # 1210: row 16, in hex
    song = load_song(_write(tmp_path, _build({0: (64, 4, {(4, 1): (0, 0, 0x4E, 0x60), (10, 1): (0, 0, 0x4E, 0x62),
                                                          (20, 0): (0, 0, 0x4E, 0xE2)})})))
    assert song.get_song_duration() == pytest.approx((64 + 14 + 2) * 6 * TICK)
    song = load_song(_write(tmp_path, _build({0: (64, 4, {(10, 1): (0, 0, 0xF1, 0x00)})}, timer=2608)))
    assert song.default_tempo == pytest.approx(169.9578)
    assert song.get_song_duration() == pytest.approx(60 * 2.5 / 169.9578 + 54 * 6 * 2.5 / 255)   # F100: 1731 BPM -> 255
    assert STPSong.get_bpm('F100') == 255 and STPSong.get_bpm('4F7D') == 125 and STPSong.get_bpm('4F06') is None
    assert STPSong.get_ticks_per_row('4F06') == 6 and STPSong.get_ticks_per_row('0F31') == 3


def test_effective_row_count() -> None:
    song = STPSong()
    song.set_effect(0, 0, 4, '4E60')
    song.set_effect(0, 0, 9, '4E62')              # rows 4-9 play three times: 12 more rows
    song.set_effect(0, 1, 20, '4EE3')             # row 20 plays four times: 3 more
    assert song.get_effective_row_count(0) == 64 + 12 + 3
    assert song.get_effective_row_count(0, include_loops=False) == 64 + 3
    song.set_effect(0, 2, 40, '1210')             # break after row 40
    assert song.get_effective_row_count(0) == 41 + 12 + 3


def test_effects() -> None:
    table = {'4F06': ('speed', 6), '4F7D': ('tempo', 125), 'F1A2': ('cia_tempo', 0x1A2), '1210': ('pattern_break', 16),
             '4E62': ('pattern_loop', 2), '4EE3': ('pattern_delay', 3), '0C40': ('volume', 64),
             '0F31': ('fractional_speed', 0x31), '0D41': ('volume_slide_down_up', 0x41), '1D02': ('fine_volume_slide_down_up', 2)}
    for raw, (name, value) in table.items():
        info = decode_effect(raw, 'stp')
        assert (info.name, info.value) == (name, value), raw
        assert format_named_effect('stp', name, value) == raw
    assert decode_effect('4E62', 'stp').extended_cmd == '4E6'
    with pytest.raises(ValueError, match="four hex digits"):
        decode_effect('F06', 'stp')
    song = STPSong()
    song.set_speed(0, 0, 0, 4)
    song.set_tempo(0, 1, 0, 140)
    song.set_volume_slide(0, 2, 0, -3)
    song.set_fine_volume_slide(0, 3, 0, 2)
    song.set_pattern_break(0, 0, 1, 20)
    assert [song.patterns[0].data[ch][0].effect for ch in range(4)] == ['4F04', '4F8C', '0D30', '1D02']
    assert song.patterns[0].data[0][1].effect == '1214'
    for bad in ('F06', '4G00', '12345'):
        with pytest.raises(ValueError, match="four hex digits"):
            song.set_effect(0, 0, 2, bad)
    song.set_effect(0, 0, 2, '0000')
    assert song.patterns[0].data[0][2].effect == ''
    with pytest.raises(ValueError, match="C#2"):
        song.set_note(0, 0, 0, 1, 'C-2')


def test_patterns_channels_samples_and_tempo(tmp_path) -> None:
    song = STPSong()
    song.add_pattern(16)
    song.resize_pattern(0, 8)
    with pytest.raises(ValueError, match="1-4096"):
        song.add_pattern(0)
    with pytest.raises(NotImplementedError, match="channels"):
        song.add_channel()
    assert not hasattr(song, 'set_restart_position') and song.view().restart_position is None   # (#170)
    idx, smp = song.load_sample_from_raw([0.0, 0.5, -0.5, 0.25] * 8, input_sr=8287)
    song.set_sample_loop(idx, 4, 12)
    song.set_sample_volume(idx, 40)
    song.set_sample_finetune(idx, -6)
    song.set_note(1, 0, 0, idx, 'C-5', '0C20')
    song.set_default_tempo(150)
    out = _write(tmp_path, b'')
    song.save(out)
    back = load_song(out)
    assert back.diff(song) == [] and [p.n_rows for p in back.patterns] == [8, 16]
    assert back.get_sample(idx).finetune == -6 and back.timer == round(443250 / 150)
    assert back.get_song_duration() == pytest.approx(24 * 6 * 2.5 / back.default_tempo)
    before = song.get_song_duration()
    song.set_effect(1, 1, 4, 'F200')
    assert isinstance(song.scale_tempo(2), list)
    assert song.timer == round(round(443250 / 150) / 2) and song.patterns[1].data[1][4].effect == 'F100'
    assert song.get_song_duration() < before


def test_version_0(tmp_path) -> None:
    data = _build({0: (32, 4, {(0, 0): (1, 30, 0x4F, 0x03)}), 1: (32, 4, {})}, version=0, orders=(0, 1, 1),
                  samples=[(1, b'\x01\x02', _sample_v1(1, b'\x01\x02', name=b'v0')[:-2])])   # no loop list
    song = load_song(_write(tmp_path, data))
    assert song.version == 0 and song.get_sample(1).name == 'v0' and [p.n_rows for p in song.patterns] == [32, 32]
    assert song.get_song_duration() == pytest.approx(96 * 3 * TICK)
    out = _write(tmp_path, b'', 'out.stp')
    song.save(out)
    assert Path(out).read_bytes() == data
    with pytest.raises(ValueError, match="same row count"):
        song.resize_pattern(0, 16)
    with pytest.raises(NotImplementedError, match="finetune"):
        song.set_sample_finetune(1, 3)
    assert song.patterns[song.add_pattern()].n_rows == 32


def test_detection_and_probe(tmp_path) -> None:
    data = _build({0: (64, 4, {})}, orders=(0, 0))
    path = _write(tmp_path, data, 'song.bin')
    assert detect_format(path) == 'stp'
    result = probe_file(path)
    assert result.supported and result.loader == 'STPSong'
    assert result.metadata == {'version': 2, 'n_orders': 2, 'n_samples': 0}
    bad = bytearray(data)
    bad[148:150] = b'\x00\x10'
    assert stp_header_problem(bytes(bad)) == "the MIDI settings are not 50 bytes long"
    with pytest.raises(NotImplementedError, match="Not a Soundtracker Pro II module"):
        STPSong().load(_write(tmp_path, bytes(bad), 'bad.stp'))


def test_sample_names_and_paths_fit_what_openmpt_reads(tmp_path) -> None:
    """Names keep their closing NUL inside the 31 bytes OpenMPT reads (a 31-byte name broke the header)."""
    song = STPSong()
    song.load_sample_from_raw([0.1, -0.2] * 50, 1)
    song.set_sample_volume(1, 40)
    song.set_sample_name(1, 'x' * 30)
    with pytest.raises(ValueError, match="30 characters"):
        song.set_sample_name(1, 'x' * 31)
    with pytest.raises(ValueError, match="30 characters"):
        song.set_sample_name(1, 'a\x00b')
    for path in ('a', 'p' * 256):
        song.samples[0].filename = path
        out = tmp_path / 'names.stp'
        song.save(str(out))
        back = STPSong()
        back.load(str(out))
        assert back.diff(song) == []
    song.samples[0].filename = 'p' * 257
    with pytest.raises(ValueError, match="paths 256"):
        song.save(str(tmp_path / 'long.stp'))


# v1.1.8 audit (#166) ---------------------------------------------------------------


def test_empty_samples_have_no_loop(tmp_path) -> None:
    song = STPSong()
    song.set_sample_name(1, 'empty')
    song.get_sample(3).filename = 'drum.iff'                 # a path alone is kept too
    path = _write(tmp_path, b'')
    song.save(path)
    back = load_song(path)
    assert (back.get_sample(1).repeat_point, back.get_sample(1).repeat_len) == (0, 0)
    back.validate_samples()
    back.save(path, validate_samples=True)
    assert back.diff(song) == [] and back.get_sample(3).filename == 'drum.iff'


def _two_sample_song(tmp_path, version: int = 2) -> STPSong:
    make = _sample_v2 if version == 2 else _sample_v1
    samples = [(1, b'\x01\x02\x03\x04', make(1, b'\x01\x02\x03\x04', name=b'unused')),
               (3, b'\x05\x06\x07\x08\x09\x0a', make(3, b'\x05\x06\x07\x08\x09\x0a', name=b'kick'))]
    data = _build({0: (4, 4, {(0, 0): (3, 36, 0, 0)})}, version=version, samples=samples)
    return load_song(_write(tmp_path, data, f'two{version}.stp'))


@pytest.mark.parametrize('version', [1, 2])
def test_moved_and_copied_samples_save_under_their_new_number(tmp_path, version) -> None:
    song = _two_sample_song(tmp_path, version)
    assert song.remove_unused_samples() == {3: 1}             # sample 3 moves to slot 1
    path = _write(tmp_path, b'', 'moved.stp')
    song.save(path)
    back = load_song(path)
    assert back.diff(song) == [] and back.get_sample(1).name == 'kick'
    assert bytes(back.get_sample(1).waveform) == b'\x05\x06\x07\x08\x09\x0a' and not back.get_sample(3).name

    src = _two_sample_song(tmp_path, version)
    for dst in (STPSong(), _two_sample_song(tmp_path, 1), _two_sample_song(tmp_path, 2)):   # v1 into v2 and back
        dst.copy_sample_from(src, 3, 5)
        dst.save(path)
        back = load_song(path)
        assert back.diff(dst) == [] and back.get_sample(5).name == 'kick'


def test_removing_patterns_keeps_their_file_order_and_timing(tmp_path) -> None:
    cells = {0: {}, 1: {(0, 0): (0, 0, 0x0F, 0x62)}, 2: {(3, 0): (0, 0, 0x0F, 0x51)}, 3: {(1, 0): (0, 0, 0x0F, 0x43)}}
    data = _build({p: (7, 4, cells[p]) for p in range(4)}, orders=(1, 2, 3), frac=1, file_order=[2, 3, 1, 0])
    song = load_song(_write(tmp_path, data))
    before = song.get_song_duration()
    assert song.remove_unused_patterns() == {1: 0, 2: 1, 3: 2}
    assert song.get_song_duration() == pytest.approx(before)
    path = _write(tmp_path, b'', 'compact.stp')
    song.save(path)
    assert load_song(path).get_song_duration() == pytest.approx(before)

    # an unplayed pattern that sets the fraction stays in the file (unplayable), so the timing holds
    data = _build({p: (7, 4, cells[p]) for p in range(4)}, orders=(0, 2), frac=1, file_order=[3, 1, 0, 2])
    song = load_song(_write(tmp_path, data))
    before = song.get_song_duration()
    song.remove_unused_patterns()
    assert len(song.patterns) == 2 and song.get_song_duration() == pytest.approx(before)
    song.save(path)
    back = load_song(path)
    assert back.get_song_duration() == pytest.approx(before) and len(back.patterns) == 2


def test_c2_is_not_an_stp_note() -> None:
    song = STPSong()
    song.set_note(0, 0, 0, 1, 'C#2')
    with pytest.raises(ValueError, match="C#2 to B-9"):
        song.transpose(-1)
    song.transpose(-1, out_of_range='clamp')
    assert song.get_note(0, 0, 0).period == 'C#2'
    with pytest.raises(ValueError, match="C-2"):
        song.set_note(0, 0, 0, 1, 'C-2')


def test_cut_sample_headers_raise_a_clear_error(tmp_path) -> None:
    song = STPSong()
    song.load_sample_from_raw([0.1] * 20, 1)
    path = _write(tmp_path, b'')
    song.save(path)
    data = Path(path).read_bytes()
    for cut in range(204, 240):
        try:
            load_song(_write(tmp_path, data[:cut], 'cut.stp'))
        except (NotImplementedError, ValueError):
            pass


def test_a_cut_sample_keeps_its_stored_length_only_while_last(tmp_path) -> None:
    samples = [(1, b'\x01\x02\x03\x04', _sample_v2(1, b'\x01\x02\x03\x04', name=b'cut'))]
    song = load_song(_write(tmp_path, _build({0: (4, 4, {(0, 0): (1, 36, 0, 0)})}, samples=samples)[:-2]))
    assert len(song.get_sample(1).waveform) == 2 and song.load_warnings
    song.load_sample_from_raw([0.5] * 10, 2)                  # data now follows the cut sample
    path = _write(tmp_path, b'', 'after.stp')
    song.save(path)
    back = load_song(path)
    assert back.diff(song) == [] and len(back.get_sample(2).waveform) == len(song.get_sample(2).waveform)


def test_speed_and_tempo_predicates() -> None:
    from nodmod.effects import is_speed_effect, is_tempo_effect
    assert is_speed_effect('0F62', 'stp') and is_speed_effect('4F06', 'stp')
    assert not is_speed_effect('0F02', 'stp') and not is_speed_effect('4F20', 'stp')
    assert is_tempo_effect('F800', 'stp') and is_tempo_effect('4F7D', 'stp')
    assert not is_tempo_effect('F000', 'stp') and not is_tempo_effect('4F06', 'stp')


def test_scale_volume_and_tempo() -> None:
    song = STPSong()
    song.load_sample_from_raw([0.5] * 20, 1)
    song.set_note(0, 0, 0, 1, 'C-5', '0D24')
    song.set_note(0, 0, 1, 1, 'C-5', '1D40')
    song.set_note(0, 0, 2, 1, 'C-5', '0C30')
    song.scale_volume(0.5, sample=1)
    assert [song.get_note(0, r, 0).effect for r in range(3)] == ['0D12', '1D20', '0C18']
    with pytest.raises(ValueError, match=r"would become 0\.01 BPM"):
        song.scale_tempo(1e-4)


def test_edits_check_what_the_file_can_store(tmp_path) -> None:
    song = STPSong()
    for _ in range(100):
        song.add_pattern()
    song.set_sequence([0])
    for _ in range(27):
        song.add_pattern()
    with pytest.raises(ValueError, match="at most 128 patterns"):
        song.add_pattern()

    v0 = load_song(_write(tmp_path, _build({0: (64, 4, {})}, version=0)))
    src = STPSong()
    src.resize_pattern(0, 32)
    with pytest.raises(ValueError, match="Source pattern 0"):
        v0.copy_pattern_from(src, 0)

    tuned = STPSong()
    tuned.load_sample_from_raw([0.1] * 20, 1)
    tuned.set_sample_finetune(1, 3)
    v1 = load_song(_write(tmp_path, _build({0: (4, 4, {})}, version=1), 'v1.stp'))
    v1.load_sample_from_raw([0.2] * 20, 1)
    with pytest.raises(ValueError, match="finetune"):
        v1.replace_sample(1, tuned.get_sample(1))
    v1.replace_sample(1, tuned.get_sample(1), keep_tuning=True)
    with pytest.raises(ValueError, match="finetune"):
        v1.copy_sample_from(tuned, 1, 2)

    with pytest.raises(ValueError, match="Invalid tempo"):
        song.set_default_tempo(1e-320)


def test_copying_a_sample_into_a_version_1_song_checks_the_name_and_path_limits(tmp_path) -> None:
    src = STPSong()
    src.set_sample_pcm(1, bytes([1, 2]))
    src.set_sample_pcm(2, bytes([3]))
    v1 = load_song(_write(tmp_path, _build({0: (4, 4, {})}, version=1), 'v1.stp'))

    src.get_sample(1).filename = 'p' * 50
    with pytest.raises(ValueError, match="paths of up to 31"):
        v1.copy_sample_from(src, 1, 2)
    src.get_sample(1).filename = 'p' * 31                   # exactly what version 1 files store
    assert v1.copy_sample_from(src, 1, 2) == 2
    path = _write(tmp_path, b'', 'copy.stp')
    v1.save(path)
    assert load_song(path).get_sample(2).filename == 'p' * 31

    src.get_sample(2).name = 'n' * 31
    with pytest.raises(ValueError, match="names of up to 30"):
        v1.copy_sample_from(src, 2, 3)


def test_copying_a_sample_into_a_version_2_song_checks_the_name_and_path_too() -> None:
    """Version 2 names hold up to 30 characters and paths 256, without NULs (#176)."""
    src = STPSong()
    src.set_sample_pcm(1, bytes([1, 2]))
    dst = STPSong()
    assert dst.version == 2
    for name, path in (('n' * 31, ''), ('a\x00b', ''), ('', 'p' * 257)):
        src.get_sample(1).name, src.get_sample(1).filename = name, path
        with pytest.raises(ValueError, match="without NULs"):
            dst.copy_sample_from(src, 1, 2)
    src.get_sample(1).name, src.get_sample(1).filename = 'n' * 30, 'p' * 256
    assert dst.copy_sample_from(src, 1, 2) == 2


def test_a_resized_placeholder_pattern_is_saved(tmp_path) -> None:
    song = load_song(_write(tmp_path, _build({0: (4, 4, {})}, orders=(0, 2))))
    assert song.patterns[2]._unstored
    song.resize_pattern(1, 16)                                # order 1 names pattern 2, which the file lacks
    path = _write(tmp_path, b'', 'placeholder.stp')
    song.save(path)
    back = load_song(path)
    assert back.patterns[2].n_rows == 16 and back.get_song_duration() == pytest.approx(song.get_song_duration())
