"""UltraTracker modules (#146): load, edit, save and time them as OpenMPT plays them."""
from __future__ import annotations

from pathlib import Path
import struct

import pytest

from nodmod import ULTNote, ULTSong, decode_effect, detect_format, format_named_effect, load_song, probe_file
from nodmod.ultsong import ult_header_problem

EMPTY_TRACK = bytes([0xFC, 64, 0, 0, 0, 0, 0])


def _sample(version: int = 4, *, name: bytes = b'', filename: bytes = b'', frames: int = 0, wide: bool = False,
            loop=None, pingpong: bool = False, volume: int = 255, rate: int = 8363, finetune: int = 0,
            start: int = 0) -> bytes:
    width = 2 if wide else 1
    loop_start, loop_end = loop or (0, 0)
    flags = (4 if wide else 0) | (8 if loop else 0) | (16 if pingpong else 0)
    header = name.ljust(32, b' ') + filename.ljust(12, b' ')
    header += struct.pack('<4IBB', loop_start * width, loop_end * width, start, start + frames, volume, flags)
    return header + (struct.pack('<Hh', rate, finetune) if version >= 4 else struct.pack('<h', finetune))


def _event(note: int = 0, sample: int = 0, effect: str = '', effect2: str = '', repeat: int = 1) -> bytes:
    c1, p1 = (int(effect[0], 16), int(effect[1:], 16)) if effect else (0, 0)
    c2, p2 = (int(effect2[0], 16), int(effect2[1:], 16)) if effect2 else (0, 0)
    event = bytes([note, sample, c2 << 4 | c1, p1, p2])
    return (bytes([0xFC, repeat]) if repeat != 1 else b'') + event


def _track(*events: bytes, rows: int) -> bytes:
    """``events`` covering ``rows`` rows, then empty rows to 64."""
    rest = 64 - rows
    return b''.join(events) + (_event(repeat=rest) if rest > 1 else _event() if rest else b'')


def _build(*, version: int = 4, name: bytes = b'ult song', message: bytes = b'', samples=(), data: bytes = b'',
           orders=(0,), channels: int = 4, patterns: int = 1, panning=None, tracks=None, tail: bytes = b'') -> bytes:
    out = b'MAS_UTrack_V00' + bytes([0x30 + version]) + name.ljust(32, b' ') + bytes([len(message) // 32]) + message
    out += bytes([len(samples)]) + b''.join(samples)
    out += bytes(orders).ljust(256, b'\xff') + bytes([channels - 1, patterns - 1])
    if version >= 3:
        out += bytes(panning if panning is not None else [3, 12] * (channels // 2) + [3] * (channels % 2))
    tracks = tracks or {}
    for ch in range(channels):
        for pat in range(patterns):
            out += tracks.get((ch, pat), EMPTY_TRACK)
    return out + data + tail


def _write(tmp_path, data: bytes, name: str = 'song.ult') -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def _duration_of(tmp_path, cells, *, version: int = 4, channels: int = 4, orders=(0,)) -> float:
    """The duration of a one-pattern song whose ``cells`` map (channel, row) to (effect, effect2)."""
    song = ULTSong()
    song.version = version
    song.set_n_channels(channels)
    song.set_sequence(list(orders))
    for (ch, row), (effect, effect2) in cells.items():
        song.set_note(0, ch, row, 0, '', effect, effect2)
    path = str(tmp_path / 'timing.ult')
    song.save(path)
    return load_song(path).get_song_duration()


def test_new_song(tmp_path) -> None:
    song = ULTSong()
    assert (song.n_channels, len(song.samples), song.pattern_seq, song.version) == (4, 255, [0], 4)
    assert (song.initial_speed, song.initial_tempo) == (6, 125)
    assert song.file_extension == 'ult' and song._tracker_text() == 'UltraTracker 1.6'
    assert song.get_song_duration() == pytest.approx(64 * 6 * 0.02)
    path = str(tmp_path / 'new.ult')
    song.save(path)
    loaded = load_song(path)
    assert type(loaded) is ULTSong and loaded.diff(song) == []
    assert repr(ULTNote(3, 'C-5', 'F06', 'A0F')) == 'C-5 03 F06 A0F' and ULTNote().is_empty()


def test_load_cells_samples_and_save_byte_for_byte(tmp_path) -> None:
    wave8 = bytes([0, 10, 20, 30, 246, 236]) * 10
    wave16 = struct.pack('<8h', 0, 1000, -1000, 32767, -32768, 5, 6, 7)
    track0 = _track(_event(37, 1, 'F04', 'C80'), _event(repeat=3), _event(61, 2, 'A0F', '', repeat=4), rows=8)
    track1 = _track(_event(1, 1, '', 'D12'), _event(96), rows=2)
    data = _build(message=b'hello'.ljust(32, b' ') + b'second line'.ljust(32, b' '),
                  samples=[_sample(name=b'eight', filename=b'EIGHT.WAV', frames=60, loop=(10, 50), volume=200,
                                   rate=16000, finetune=-300),
                           _sample(name=b'sixteen', frames=8, wide=True, loop=(2, 6), pingpong=True, start=60)],
                  data=wave8 + wave16, channels=2, panning=[1, 14], tracks={(0, 0): track0, (1, 0): track1})
    song = load_song(_write(tmp_path, data))
    assert (song.songname, song.message, song.n_channels, song.version) == ('ult song', 'hello\nsecond line', 2, 4)
    assert [song.get_default_channel_panning(ch) for ch in (0, 1)] == [24, 232]
    cells = song.patterns[0].data
    assert repr(cells[0][0]) == 'C-5 01 F04 C80' and cells[0][1].is_empty() and cells[0][3].is_empty()
    assert [repr(cells[0][row]) for row in (4, 7, 8)] == ['C-7 02 A0F ---', 'C-7 02 A0F ---', '--- -- --- ---']
    assert repr(cells[1][0]) == 'C-2 01 --- D12' and cells[1][1].period == 'B-9'
    eight, sixteen = song.get_sample(1), song.get_sample(2)
    assert (eight.name, eight.filename, eight.volume, eight.c2spd, eight.finetune) == ('eight', 'EIGHT.WAV', 200, 16000, -300)
    assert (eight.repeat_point, eight.repeat_len, song.get_sample_loop_type(1)) == (10, 40, 'forward')
    assert list(eight.waveform[:6]) == [0, 10, 20, 30, -10, -20]
    assert sixteen.is_16bit and list(sixteen.waveform[:5]) == [0, 1000, -1000, 32767, -32768]
    assert (sixteen.repeat_point, sixteen.repeat_len, song.get_sample_loop_type(2)) == (2, 4, 'pingpong')
    out = str(tmp_path / 'out.ult')
    song.save(out)
    assert Path(out).read_bytes() == data
    song.set_note(0, 1, 5, 2, 'E-4', 'F30')                  # an edited track is stored anew
    song.save(out)
    again = load_song(out)
    assert again.diff(song) == [] and Path(out).read_bytes()[:400] == data[:400]


def test_effect2_api(tmp_path) -> None:
    song = ULTSong()
    song.set_note(0, 0, 0, 1, 'C-4', 'F06', 'A0F')
    song.set_note(0, 0, 0, 2, 'D-4')                         # no effects given: both stay
    assert (song.patterns[0].data[0][0].effect, song.patterns[0].data[0][0].effect2) == ('F06', 'A0F')
    song.set_note(0, 0, 0, 2, 'D-4', '', '')                 # '' keeps global effects only
    assert (song.patterns[0].data[0][0].effect, song.patterns[0].data[0][0].effect2) == ('F06', '')
    song.set_effect2(0, 0, 0, 'd10')
    assert song.patterns[0].data[0][0].effect2 == 'D10'
    song.set_effect2(0, 0, 0, '000')                         # stored as two zero bytes: no effect
    assert song.patterns[0].data[0][0].effect2 == ''
    with pytest.raises(ValueError, match="Invalid ULT effect"):
        song.set_effect2(0, 0, 0, 'G00')
    song.set_volume(0, 1, 4, 200)
    assert song.set_tempo(0, 1, 4, 150, if_occupied='second_column') == 1
    assert repr(song.patterns[0].data[1][4]) == '--- -- CC8 F96'
    with pytest.raises(ValueError, match="already holds"):
        song.set_speed(0, 1, 4, 3, if_occupied='second_column')
    effects = [(e.channel, e.row, e.column, e.raw, e.name) for e in song.iter_effects()]
    assert effects == [(0, 0, 'effect', 'F06', 'speed'), (1, 4, 'effect', 'CC8', 'volume'),
                       (1, 4, 'effect2', 'F96', 'tempo')]
    cell = next(c for c in song.iter_cells() if c.channel == 1 and c.row == 4)
    assert (cell.effect, cell.effect2, cell.volume) == ('CC8', 'F96', None)
    assert 'CC8 F96' in song.to_ascii()
    assert ULTSong.get_bpm(song.patterns[0].data[1][4]) == 150 and ULTSong.get_ticks_per_row('F2F') == 47
    song.clear_channel_notes(0)
    assert (song.patterns[0].data[0][0].effect, song.patterns[0].data[0][0].period) == ('F06', '')
    other = song.copy()
    other.set_effect2(0, 1, 4, 'F97')
    assert [(d.field, d.a, d.b) for d in song.diff(other)] == [('effect2', 'F96', 'F97')]
    with pytest.raises(NotImplementedError, match="no volume column"):
        song.set_volume_column(0, 0, 0, 'volume', 3)
    from nodmod import S3MSong
    with pytest.raises(ValueError, match="one effect column"):
        s3m = S3MSong()
        s3m.set_note(0, 0, 0, 0, '', 'A06')
        s3m.set_tempo(0, 0, 0, 150, if_occupied='second_column')


def test_effects() -> None:
    assert decode_effect('F2F', 'ult').name == 'speed' and decode_effect('F30', 'ult').name == 'tempo'
    assert (decode_effect('C80', 'ult').name, decode_effect('C80', 'ult').value) == ('volume', 0x80)
    assert decode_effect('B07', 'ult').name == 'panning' and decode_effect('E83', 'ult').name == 'fine_pattern_delay'
    assert format_named_effect('ult', 'pattern_break', 12) == 'D12'
    song = ULTSong()
    assert song.set_speed(0, 0, 0, 47) == 0 and song.patterns[0].data[0][0].effect == 'F2F'
    with pytest.raises(ValueError):
        song.set_speed(0, 0, 1, 48)
    with pytest.raises(ValueError):
        song.set_tempo(0, 0, 1, 47)
    song.set_panning(0, 1, 0, 255)
    song.set_sample_offset(0, 2, 0, 3)
    assert [song.patterns[0].data[ch][0].effect for ch in (1, 2)] == ['B0F', '903']
    song.set_default_tempo(150)
    assert song.default_tempo == 150 and song.get_bpm(song.patterns[0].data[1][0]) is None


@pytest.mark.parametrize("cells, version, expected", [
    ({(0, 0): ('F03', '')}, 4, 64 * 3 * 0.02),                          # speed
    ({(0, 0): ('F2F', '')}, 4, 64 * 47 * 0.02),                         # F20-F2F are speeds
    ({(0, 0): ('', 'F7D'), (1, 0): ('F03', '')}, 4, 64 * 3 * 2.5 / 125),
    ({(0, 0): ('', 'FFA')}, 4, 64 * 6 * 2.5 / 250),                     # tempo in the second column
    ({(0, 0): ('F00', '')}, 4, 64 * 6 * 0.02),                          # F00: speed 6, tempo 125
    ({(0, 0): ('E83', '')}, 4, 64 * 6 * 0.02 + 3 * 0.02),               # E8x: more ticks on the row
    ({(0, 0): ('E83', '')}, 3, 64 * 6 * 0.02),                          # not before version 4
    ({(0, 9): ('D12', '')}, 4, (10 + 52) * 6 * 0.02),                   # decimal break row (order list [0, 0])
    ({(0, 1): ('F91', 'F04')}, 4, (1 * 6 + 63 * 4) * 0.02),             # the tempo fits nowhere: lost
    ({(1, 1): ('F91', 'F04')}, 4, 6 * 0.02 + 63 * 4 * 2.5 / 0x91),      # ...unless channel 0 is free
    ({(0, 1): ('F04', 'F05')}, 4, (1 * 6 + 63 * 4) * 0.02),             # two speeds: the first one plays
])
def test_timing(tmp_path, cells, version, expected) -> None:
    orders = (0, 0) if ('D12', '') in cells.values() else (0,)
    assert _duration_of(tmp_path, cells, version=version, orders=orders) == pytest.approx(expected, abs=1e-6)


def test_a_lost_command_moves_once_per_stored_event(tmp_path) -> None:
    """A repeated event moves the command that fits nowhere to another channel on its first row only."""
    busy_row_0 = _track(_event(effect='C40'), rows=1)
    pair = _track(_event(effect='F91', effect2='F04', repeat=2), rows=2)
    data = _build(channels=2, tracks={(0, 0): busy_row_0, (1, 0): pair})
    song = load_song(_write(tmp_path, data))
    assert song.get_song_duration() == pytest.approx(64 * 4 * 0.02)          # row 0 has no room: tempo lost
    song.set_note(0, 1, 1, 1, 'C-4')     # rows 0 and 1 now differ: saved as two events, and row 1 has room
    assert song.get_song_duration() == pytest.approx(4 * 0.02 + 63 * 4 * 2.5 / 0x91)
    path = str(tmp_path / 'two_events.ult')
    song.save(path)
    assert load_song(path).get_song_duration() == pytest.approx(song.get_song_duration())


def test_versions(tmp_path) -> None:
    song = load_song(_write(tmp_path, _build(version=2, samples=[_sample(2, frames=4)], data=bytes(4))))
    assert song.version == 2 and song._tracker_text() == 'UltraTracker 1.4'
    assert [song.get_default_channel_panning(ch) for ch in range(4)] == [64, 192, 64, 192]
    with pytest.raises(ValueError, match="store no channel panning"):
        song.set_default_channel_panning(0, 0)
    with pytest.raises(ValueError, match="8363 Hz"):
        song.set_sample_rate(1, 16000)
    song.set_sample_finetune(1, 100)
    song.remove_channel(0)
    path = str(tmp_path / 'v2.ult')
    song.save(path)
    assert load_song(path).diff(song) == []
    song.version = 4                                          # the sample headers grow to 66 bytes
    song.set_sample_rate(1, 16000)
    song.save(path)
    loaded = load_song(path)
    assert (loaded.version, loaded.get_sample(1).c2spd, loaded.get_sample(1).finetune) == (4, 16000, 100)


def test_samples(tmp_path) -> None:
    song = ULTSong()
    idx = song.load_sample_from_raw([0.5, -0.5] * 50, 2, 22050, 'tone')
    smp = song.get_sample(idx)
    assert (smp.volume, smp.c2spd, smp.is_16bit, song.get_sample_rate(idx)) == (255, 22050, True, 22050)
    song.set_sample_volume(idx, 128)
    song.set_sample_loop(idx, 10, 20, 'pingpong')
    song.set_sample_finetune(idx, 32767)
    with pytest.raises(ValueError):
        song.set_sample_volume(idx, 256)
    assert song.get_sample_duration(idx) == pytest.approx(100 / round(22050 * 2 ** (32767 / 32768 / 12)), rel=1e-3)
    path = str(tmp_path / 'samples.ult')
    song.save(path)
    loaded = load_song(path)
    assert loaded.diff(song) == [] and loaded.get_sample_loop_type(idx) == 'pingpong'


def test_scaling_reads_both_columns(tmp_path) -> None:
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', 'F7D', 'C40')
    song.set_note(0, 1, 0, 0, '', 'A0F', 'FA0')
    song.scale_tempo(1.2)
    assert (song.patterns[0].data[0][0].effect, song.patterns[0].data[1][0].effect2) == ('F96', 'FC0')
    song.scale_volume(2, channel=0)
    assert song.patterns[0].data[0][0].effect2 == 'C80'
    song.set_note(0, 2, 0, 0, '', 'F30')
    with pytest.raises(ValueError, match="48-255"):
        song.scale_tempo(0.5)


def test_detection_and_probe(tmp_path) -> None:
    path = _write(tmp_path, _build(version=3, name=b'probed', channels=3, patterns=2, orders=(1, 0, 0xFE, 1)),
                  name='song.bin')
    assert detect_format(path) == 'ult'
    result = probe_file(path)
    assert result.supported and result.loader == 'ULTSong'
    assert result.metadata == {'version': 3, 'songname': 'probed', 'n_channels': 3, 'n_patterns': 2, 'n_orders': 3,
                               'n_samples': 0}
    assert load_song(path).pattern_seq == [1, 0, 1]
    assert ult_header_problem(b'MAS_UTrack_V005' + bytes(400)) == "version byte 0x35 (expected '1'-'4')"
    assert ult_header_problem(b'MAS_UTrack_V004' + bytes(40)) == "the file ends inside its header"
    bad = bytearray(_build())
    bad[48 + 1 + 256] = 40                                    # the channel count byte
    assert ult_header_problem(bytes(bad)) == "41 channels (nodmod: 1-32)"


def test_damaged_files_load_what_they_hold(tmp_path) -> None:
    data = _build(samples=[_sample(frames=100)], data=bytes(range(40)))
    song = load_song(_write(tmp_path, data))
    waveform = song.get_sample(1).waveform
    assert len(waveform) == 100 and list(waveform[38:42]) == [38, 39, 0, 0] and not any(waveform[40:])
    assert song.load_warnings == ["Sample 1 is cut short by the end of the file; the missing part is silent."]
    cut = _build(channels=2, patterns=2)[:-10]
    song = load_song(_write(tmp_path, cut, 'cut.ult'))
    assert song.load_warnings == ["The file ends inside the patterns; the missing rows are empty."]
    path = str(tmp_path / 'resaved.ult')
    song.save(path)
    assert load_song(path).diff(song) == []


# v1.1.9 audit (#178) -------------------------------------------------------------

def _row0(song: ULTSong) -> list[str]:
    return [repr(song.patterns[0].data[ch][0]) for ch in range(song.n_channels)]


def test_first_row_speed_and_tempo_split_at_f30() -> None:
    song = ULTSong()
    song.set_default_speed(32)                                # F20-F2F are speeds
    assert song.patterns[0].data[0][0].effect == 'F20' and song.default_speed == 32
    with pytest.raises(ValueError, match="48-255"):
        song.set_default_tempo(35)
    with pytest.raises(ValueError, match="1-47"):
        song.set_default_speed(48)
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', 'F25')
    song.set_default_tempo(140)                               # F25 (speed 37) stays
    assert _row0(song)[:2] == ['--- -- F25 ---', '--- -- F8C ---']
    assert (song.default_speed, song.default_tempo) == (37, 140)
    song.set_note(0, 2, 0, 0, '', 'C40', 'F96')               # the rightmost tempo, here in the second column
    song.set_default_tempo(160)
    assert _row0(song)[1:3] == ['--- -- F8C ---', '--- -- C40 FA0']
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', '', 'C40')                  # a cell with an effect in either column is not free
    song.set_default_tempo(150)
    assert _row0(song)[:2] == ['--- -- --- C40', '--- -- F96 ---']
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', 'F00')                      # F00 sets the speed: replaced
    song.set_default_speed(8)
    assert _row0(song)[0] == '--- -- F08 ---'


def test_scale_tempo_starting_tempo_reads_both_columns() -> None:
    with pytest.raises(ValueError, match="would become 38 \\(expected 48-255\\)"):
        ULTSong().scale_tempo(0.3)
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', 'F04', 'FA0')
    song.scale_tempo(1.2)                                     # the first row's tempo is scaled, none is added
    assert _row0(song)[:2] == ['--- -- F04 FC0', '--- -- --- ---']
    song = ULTSong()
    song.scale_tempo(1.2)
    assert _row0(song)[0] == '--- -- F96 ---' and song.get_song_duration() == pytest.approx(64 * 6 * 2.5 / 150)


def test_global_effect_kind_splits_f_at_f30() -> None:
    song = ULTSong()
    song.set_speed(0, 0, 0, 37)                               # F25
    with pytest.raises(ValueError, match="holds F25"):
        song.set_tempo(0, 0, 0, 120)
    song.set_speed(0, 0, 0, 6)                                # a speed over a speed
    assert song.patterns[0].data[0][0].effect == 'F06'
    song.set_tempo(0, 1, 0, 150)
    song.set_tempo(0, 1, 0, 160)
    assert song.patterns[0].data[1][0].effect == 'FA0'
    song.set_effect(0, 2, 0, 'F00')                           # speed 6 and tempo 125: neither replaces it
    for call in (lambda: song.set_speed(0, 2, 0, 3), lambda: song.set_tempo(0, 2, 0, 150)):
        with pytest.raises(ValueError, match="holds F00"):
            call()
    assert song.set_tempo(0, 2, 0, 150, if_occupied='free_channel') == 3
    assert song.patterns[0].data[2][0].effect == 'F00'


def test_f00_counts_as_speed_and_tempo(tmp_path) -> None:
    from nodmod import is_speed_effect, is_tempo_effect
    assert is_speed_effect('F00', 'ult') and is_tempo_effect('F00', 'ult')
    assert is_speed_effect('F2F', 'ult') and not is_tempo_effect('F2F', 'ult') and is_tempo_effect('F30', 'ult')
    assert not is_speed_effect('F00', 'mod') and not is_tempo_effect('F00', 'mod')
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', 'F96')
    song.set_note(0, 0, 10, 0, '', 'F00')                     # tempo 125 again: it does not scale
    assert song.get_song_duration() == pytest.approx(10 * 6 * 2.5 / 150 + 54 * 6 * 0.02)   # openmpt123: 7.48 s
    with pytest.raises(ValueError, match="pattern 0 row 10 channel 0: F00 sets the tempo back to 125"):
        song.scale_tempo(2)
    assert song.patterns[0].data[0][0].effect == 'F96'        # nothing changed
    song.set_note(0, 1, 10, 0, '', 'FC8')                     # with a tempo on its row, F00 keeps it (openmpt123: 5.05 s)
    assert song.get_song_duration() == pytest.approx(10 * 6 * 2.5 / 150 + 54 * 6 * 2.5 / 200)
    song.scale_tempo(1.25)
    assert [song.patterns[0].data[ch][row].effect for ch, row in ((0, 0), (1, 10))] == ['FBC', 'FFA']
    song = ULTSong()
    song.set_note(0, 0, 0, 0, '', 'F00')                      # on the first row, the starting tempo goes next to it
    song.scale_tempo(1.2)
    assert _row0(song)[:2] == ['--- -- F00 ---', '--- -- F96 ---']
    path = str(tmp_path / 'f00.ult')
    song.save(path)
    assert load_song(path).get_song_duration() == pytest.approx(64 * 6 * 2.5 / 150)   # openmpt123: 6.40 s


def test_orders_name_patterns_0_to_253(tmp_path) -> None:
    song = ULTSong()
    while len(song.patterns) < 254:
        song.add_pattern()
    with pytest.raises(ValueError, match="at most 254 patterns"):
        song.add_pattern()
    song.set_sequence([0, 253])
    path = str(tmp_path / 'many.ult')
    song.save(path)
    assert load_song(path).pattern_seq == [0, 253]
    data = _build(patterns=256)                               # a file can store 256; orders cannot name the last two
    loaded = load_song(_write(tmp_path, data))
    assert len(loaded.patterns) == 256
    loaded.save(path)
    assert Path(path).read_bytes() == data
    loaded.set_sequence([0, 254])
    with pytest.raises(ValueError, match="ULT orders name patterns 0-253"):
        loaded.save(path)


def test_cut_panning_table_reads_zeros(tmp_path) -> None:
    data = _build(channels=4, panning=[1, 2])[:48 + 1 + 256 + 2 + 2]   # the file ends after two panning bytes
    song = load_song(_write(tmp_path, data))
    assert len(song.channel_panning) == 32
    assert [song.get_default_channel_panning(ch) for ch in range(4)] == [24, 40, 8, 8]
    song.remove_channel(0)
    assert len(song.channel_panning) == 32


def test_cut_sample_header_is_written_anew(tmp_path) -> None:
    data = _build(samples=[_sample(frames=10_000_000)], data=bytes(100))
    song = load_song(_write(tmp_path, data))
    assert len(song.get_sample(1).waveform) == 100
    song.load_sample_from_raw(bytes(50), 1, sample_idx=2)
    path = str(tmp_path / 'resaved.ult')
    song.save(path)
    loaded = load_song(path)
    assert [len(loaded.get_sample(idx).waveform) for idx in (1, 2)] == [100, 50] and loaded.diff(song) == []


def test_rate_0_plays_at_8363(tmp_path) -> None:
    data = _build(samples=[_sample(frames=8363, rate=0, finetune=1000)], data=bytes(8363))
    song = load_song(_write(tmp_path, data))
    assert song.get_sample(1).c2spd == 0 and song.get_sample_duration(1) == pytest.approx(1.0)


def test_placeholder_pattern_plays_no_commands(tmp_path) -> None:
    song = load_song(_write(tmp_path, _build(orders=(0, 3))))
    assert song.pattern_seq == [0, 3] and song.get_effective_row_count(1) == 0   # skipped by players


def _wav_file(tmp_path, rate: int, frames: int = 100) -> str:
    import wave
    path = str(tmp_path / f'{rate}.wav')
    with wave.open(path, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack(f'<{frames}h', *range(frames)))
    return path


@pytest.mark.parametrize("version", [2, 4])
def test_replace_and_copy_sample_keep_the_8363_hz_rule(tmp_path, version) -> None:
    v4 = ULTSong()
    v4.load_sample_from_raw(bytes(100), 1, 16000)
    v4.set_sample_loop(1, 10, 50)
    song = ULTSong()
    song.version = version
    song.load_sample_from_raw(bytes(10), 1)
    song.set_sample_finetune(1, 500)
    song.replace_sample(1, _wav_file(tmp_path, 44100))       # version 1-3: resampled to 8363 Hz
    smp = song.get_sample(1)
    expected_rate, expected_frames = (8363, 19) if version < 4 else (44100, 100)
    assert (smp.c2spd, len(smp.waveform), smp.finetune) == (expected_rate, expected_frames, 0)
    song.replace_sample(1, v4.get_sample(1), keep_loop=False)
    expected_rate, expected_frames, loop = (8363, 52, (5, 26)) if version < 4 else (16000, 100, (10, 50))
    assert (smp.c2spd, len(smp.waveform), (smp.repeat_point, smp.repeat_len)) == (expected_rate, expected_frames, loop)
    idx = song.copy_sample_from(v4, 1)
    copied = song.get_sample(idx)
    assert (copied.c2spd, len(copied.waveform)) == (expected_rate, expected_frames)
    assert (len(v4.get_sample(1).waveform), v4.get_sample(1).c2spd) == (100, 16000)       # the source is untouched
    path = str(tmp_path / 'replaced.ult')
    song.save(path)
    assert load_song(path).diff(song) == []


def test_replace_sample_takes_the_finetune_and_refuses_stereo() -> None:
    import array
    from nodmod.types import S3MSample
    song = ULTSong()
    song.load_sample_from_raw(bytes(10), 1)
    song.set_sample_finetune(1, 500)
    other = ULTSong()
    other.load_sample_from_raw(bytes(20), 1)
    other.set_sample_finetune(1, -100)
    song.replace_sample(1, other.get_sample(1), keep_tuning=True)
    assert song.get_sample(1).finetune == 500
    song.replace_sample(1, other.get_sample(1))
    assert song.get_sample(1).finetune == -100
    s3m = S3MSample()                                         # an S3M sample has no finetune: 0
    s3m.waveform = array.array('b', bytes(30))
    song.replace_sample(1, s3m)
    assert (song.get_sample(1).finetune, len(song.get_sample(1).waveform)) == (0, 30)
    s3m.is_stereo, s3m.waveform_right = True, array.array('b', bytes(30))
    with pytest.raises(ValueError, match="mono"):
        song.replace_sample(1, s3m)


def test_empty_slot_with_edited_settings_is_saved(tmp_path) -> None:
    song = ULTSong()
    song.set_sample_volume(3, 100)
    song.set_sample_finetune(3, 7)
    song.get_sample(3).filename = 'X.WAV'
    path = str(tmp_path / 'slot.ult')
    song.save(path)
    loaded = load_song(path)
    assert loaded.diff(song) == [] and loaded.get_sample(3).volume == 100


def test_stored_tracks_follow_their_channels(tmp_path) -> None:
    """Removing or swapping channels keeps each track's stored events (they decide where lost commands go)."""
    busy_row_0 = _track(_event(effect='C40'), rows=1)
    pair = _track(_event(effect='F91', effect2='F04'), _event(effect='F91', effect2='F04'), rows=2)   # two events
    data = _build(channels=3, tracks={(0, 0): busy_row_0, (1, 0): busy_row_0, (2, 0): pair})
    expected = 4 * 0.02 + 63 * 4 * 2.5 / 0x91                 # row 1 starts an event: its tempo moves to channel 0
    song = load_song(_write(tmp_path, data))
    assert song.get_song_duration() == pytest.approx(expected)
    swapped = song.copy()
    swapped.swap_channels(1, 2)
    assert swapped.get_song_duration() == pytest.approx(expected)
    song.remove_channel(1)
    assert song.get_song_duration() == pytest.approx(expected)
    path = str(tmp_path / 'removed.ult')
    song.save(path)
    assert load_song(path).get_song_duration() == pytest.approx(expected)
    stale = _track(_event(97), rows=1)                        # note byte 97 plays nothing
    song = load_song(_write(tmp_path, _build(channels=2, tracks={(1, 0): stale})))
    song.remove_channel(1)
    song.add_channel()
    song.save(path)
    assert bytes([97, 0, 0, 0, 0]) not in Path(path).read_bytes()


def test_sample_addresses_past_32_bits(tmp_path) -> None:
    data = _build(samples=[_sample(frames=10, start=0xFFFFFFF0)], data=bytes(10))
    song = load_song(_write(tmp_path, data))
    song.set_sample_pcm(1, bytes(100), sample_width=1)
    song.load_sample_from_raw(bytes(30), 1, sample_idx=2)
    path = str(tmp_path / 'wrapped.ult')
    song.save(path)
    loaded = load_song(path)
    assert [len(loaded.get_sample(idx).waveform) for idx in (1, 2)] == [100, 30] and loaded.diff(song) == []


def test_bools_are_not_ints(tmp_path) -> None:
    song = ULTSong()
    for call in (lambda: song.set_default_channel_panning(True, 128), lambda: song.get_default_channel_panning(True),
                 lambda: song.set_effect2(0, True, 0, 'F06'), lambda: song.set_effect2(0, 0, False, 'F06'),
                 lambda: song.load_sample_from_raw(bytes(4), True)):
        with pytest.raises(TypeError):
            call()
    song.version = True
    with pytest.raises(TypeError, match="version"):
        song.save(str(tmp_path / 'bool.ult'))


def test_empty_order_list_saves(tmp_path) -> None:
    data = _build(orders=())
    song = load_song(_write(tmp_path, data))
    assert song.pattern_seq == [] and song.get_song_duration() == 0
    path = str(tmp_path / 'no_orders.ult')
    song.save(path)
    assert Path(path).read_bytes() == data
    song = ULTSong()
    song.set_sequence([])
    song.save(path)
    assert load_song(path).pattern_seq == []


def test_embedded_nuls_in_title(tmp_path) -> None:
    from nodmod import load_song_from_bytes, probe_bytes

    data = bytearray(ULTSong().to_bytes())
    data[15:47] = b'one\0two\0\0three '.ljust(32, b'\0')
    path = tmp_path / 'title.ult'
    path.write_bytes(data)
    for result in (probe_bytes(data), probe_file(path)):
        assert result.metadata['songname'] == 'one two  three'
    song = load_song_from_bytes(data)
    assert song.songname == 'one two  three'
    assert song.to_bytes() == data
    song.set_songname('edited')
    assert load_song_from_bytes(song.to_bytes()).songname == 'edited'
    assert song.to_bytes()[15:47] == b'edited'.ljust(32, b' ')
