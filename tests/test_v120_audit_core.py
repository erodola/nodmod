"""v1.2.0 audit follow-ups in shared code (#195, and the core parts of #196, #197 and #198)."""
from __future__ import annotations

from pathlib import Path
import array
import os
import struct

import pytest

from nodmod import (AMSSong, DBMSong, DIGISong, MDLSong, MODSong, MPTMSong, PTMSong, S3MSong, Song, STMSong, STXSong,
                    decode_effect, detect_format, is_tempo_effect, load_song, probe_file)
from nodmod.views import CellView
from .test_helpers import assert_true
from .test_mod_soundtracker import _stk_file


def _check(path: str, fmt: str) -> None:
    probe = probe_file(path)
    assert_true(detect_format(path) == fmt, f"{os.path.basename(path)}: detected {detect_format(path)!r}, expected {fmt!r}")
    assert_true(probe.detected_format == fmt and probe.supported, f"{os.path.basename(path)}: {probe}")


# Detection ---------------------------------------------------------------------------------------

def test_scrm_at_byte_44_does_not_hijack_dbm_mdl_ams(tmp_dir: str) -> None:
    dbm = DBMSong()
    dbm.set_songname('A' * 28 + 'SCRM')
    dbm.save(os.path.join(tmp_dir, 'x.dbm'))
    _check(os.path.join(tmp_dir, 'x.dbm'), 'dbm')

    mdl = MDLSong()
    mdl.set_artist('XSCRM')
    mdl.save(os.path.join(tmp_dir, 'x.mdl'))
    _check(os.path.join(tmp_dir, 'x.mdl'), 'mdl')

    ams2 = AMSSong()
    ams2.set_songname('A' * 20)
    ams2.set_artist('SCRM')
    ams2.save(os.path.join(tmp_dir, 'v2.ams'))
    _check(os.path.join(tmp_dir, 'v2.ams'), 'ams')

    ams1 = AMSSong()
    ams1.version = 0x102
    ams1.set_songname('A' * 25 + 'SCRM')
    ams1.save(os.path.join(tmp_dir, 'v1.ams'))
    _check(os.path.join(tmp_dir, 'v1.ams'), 'ams')

    # The same files without an extension: the content decides.
    for name in ('x.dbm', 'x.mdl', 'v2.ams', 'v1.ams'):
        data = Path(os.path.join(tmp_dir, name)).read_bytes()
        bare = os.path.join(tmp_dir, name.replace('.', '_'))
        Path(bare).write_bytes(data)
        assert_true(detect_format(bare) == os.path.splitext(name)[1][1:], f"{name} without extension")


def test_s3m_with_damaged_header_is_still_s3m(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, 'x.s3m')
    S3MSong().save(path)
    data = bytearray(Path(path).read_bytes())
    data[28] = 0                   # a missing EOF marker loads
    Path(path).write_bytes(data)
    _check(path, 's3m')
    data[29] = 0x11                # a wrong type does not, but the file is still reported as an S3M
    bare = os.path.join(tmp_dir, 'damaged')
    Path(bare).write_bytes(data)
    probe = probe_file(bare)
    assert_true(probe.detected_format == 's3m' and not probe.supported, f"{probe}")


def test_dbm0_title_does_not_hijack_other_formats(tmp_dir: str) -> None:
    for cls, ext in ((MODSong, 'mod'), (STMSong, 'stm'), (STXSong, 'stx'), (PTMSong, 'ptm')):
        song = cls()
        song.set_songname('DBM0')
        path = os.path.join(tmp_dir, f'dbm0.{ext}')
        song.save(path)
        _check(path, ext)
    path = os.path.join(tmp_dir, 'dbm0_stk.mod')
    data = bytearray(_stk_file(path, {}))
    data[:20] = b'DBM0 title'.ljust(20, b'\x00')
    Path(path).write_bytes(data)
    _check(path, 'mod')


def test_damaged_signatures_fall_back(tmp_dir: str) -> None:
    # A damaged DigiBooster Pro or Digitrakker file is still reported as one, whatever its name.
    for magic, fmt in ((b'DBM0\x09\x00\x00\x00', 'dbm'), (b'DMDL\x11', 'mdl')):
        path = os.path.join(tmp_dir, f'damaged_{fmt}.bin')
        Path(path).write_bytes(magic + bytes(200))
        probe = probe_file(path)
        assert_true(detect_format(path) == fmt and probe.detected_format == fmt and not probe.supported,
                    f"{fmt}: {probe}")


def test_soundtracker_titles_do_not_look_like_damaged_modules(tmp_dir: str) -> None:
    for title in (b'Extreme song', b'MTM song', b'DMDL song', b'DBM0 song', b'AMShdr\x1a'):
        path = os.path.join(tmp_dir, 'stk.mod')
        data = bytearray(_stk_file(path, {}))
        data[:20] = title.ljust(20, b'\x00')
        Path(path).write_bytes(data)
        _check(path, 'mod')


def test_mdl_and_ams_probe_report_load_warnings_as_warnings(tmp_dir: str) -> None:
    for cls, ext in ((MDLSong, 'mdl'), (AMSSong, 'ams')):
        path = os.path.join(tmp_dir, f'cut.{ext}')
        cls().save(path)
        data = Path(path).read_bytes()
        Path(path).write_bytes(data[:-1])
        probe = probe_file(path)
        assert_true(probe.supported and probe.warnings and not probe.errors, f"{ext}: {probe}")


def _dbm_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    chunks, pos = [], 8
    while pos + 8 <= len(data):
        length = struct.unpack_from('>I', data, pos + 4)[0]
        chunks.append((data[pos:pos + 4], data[pos + 8:pos + 8 + length]))
        pos += 8 + length
    return chunks


def _dbm_build(header: bytes, chunks: list[tuple[bytes, bytes]]) -> bytes:
    return header + b''.join(tag + struct.pack('>I', len(payload)) + payload for tag, payload in chunks)


def test_dbm_probe_orders_without_songs(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, 'nosongs.dbm')
    DBMSong().save(path)
    data = Path(path).read_bytes()
    chunks = _dbm_chunks(data)
    info = next(payload for tag, payload in chunks if tag == b'INFO')
    patched = info[:4] + struct.pack('>H', 0) + info[6:]           # INFO: no songs (the SONG chunk stays)
    Path(path).write_bytes(_dbm_build(data[:8], [(t, patched if t == b'INFO' else p) for t, p in chunks]))
    song = load_song(path)
    assert_true(probe_file(path).metadata['n_orders'] == len(song.pattern_seq) == 0,
                f"{probe_file(path).metadata} vs {song.pattern_seq}")


def test_probe_instrument_count_matches_the_loaded_song(tmp_dir: str) -> None:
    # Digitrakker version 0 and Extreme's Tracker files store samples only; they load with one
    # instrument per sample, and probe_file counts those, as view() does.
    ams = AMSSong()
    ams.version = 0x130
    for name in ('a', 'b'):
        ams.load_sample_from_raw(ams.new_instrument(), bytes(array.array('b', [0, 40, 80, 40] * 16)), 1, name=name)
    path = os.path.join(tmp_dir, 'v1.ams')
    ams.save(path)
    loaded = load_song(path)
    assert_true(probe_file(path).metadata['n_instruments'] == loaded.view().n_instruments == 2,
                f"{probe_file(path).metadata} vs {loaded.view()}")
    mdl = MDLSong()
    mdl.version = 0x07
    mdl.load_sample_from_raw(mdl.new_instrument(), bytes(array.array('b', [0, 40, 80, 40] * 16)), 1)
    path = os.path.join(tmp_dir, 'v0.mdl')
    mdl.save(path)
    loaded = load_song(path)
    assert_true(loaded.version == 0x07 and probe_file(path).metadata['n_instruments'] == loaded.view().n_instruments == 1,
                f"{probe_file(path).metadata} vs {loaded.view()}")


# Effects -----------------------------------------------------------------------------------------

def test_mdl_low_tempo_commands() -> None:
    assert_true(is_tempo_effect('710', 'mdl') and is_tempo_effect('701', 'mdl') and is_tempo_effect('7FF', 'mdl'),
                "Digitrakker's 7xx sets any tempo from 1")
    assert_true(not is_tempo_effect('700', 'mdl') and MDLSong().is_tempo_effect('71F'), "700 sets none")
    song = MDLSong()
    song.set_tempo(0, 0, 0, 16)
    assert_true(song.is_tempo_effect(song.get_note_raw(0, 0, 0).effect), f"{song.get_note_raw(0, 0, 0)}")
    assert_true(not is_tempo_effect('F10', 'mod') and is_tempo_effect('F20', 'dbm'), "other formats unchanged")


def test_mdl_700_is_not_scaled() -> None:
    info = decode_effect('700', 'mdl')
    assert_true(info.name is None and info.value is None and info.command == '7', f"{info}")
    song = MDLSong()
    song.set_effect(0, 0, 0, '714')
    song.set_effect(0, 0, 4, '700')
    song.set_effect(0, 1, 8, '740')
    song.scale_tempo(2)
    cells = song.patterns[0].data
    assert_true((cells[0][0].effect, cells[0][4].effect, cells[1][8].effect) == ('728', '700', '780'),
                f"{cells[0][0]} {cells[0][4]} {cells[1][8]}")


def test_mdl_has_no_unnamed_commands() -> None:
    with pytest.raises(ValueError):
        decode_effect('00', 'mdl')
    assert_true(decode_effect('00', 'dbm').command == '', "DBM keeps its unnamed commands")


def test_cell_effects_skip_missing_columns() -> None:
    cell = CellView(0, 0, 0, 0, 0, 'C-5', 'F06')
    assert_true(Song._cell_effects(cell) == ['F06'], f"{Song._cell_effects(cell)}")
    two = CellView(0, 0, 0, 0, 0, 'C-5', 'F06', effect2='')
    assert_true(Song._cell_effects(two) == ['F06', ''], f"{Song._cell_effects(two)}")
    four = CellView(0, 0, 0, 0, 0, 'C-5', '0F06', effect2='', effect3='0F80', effect4=None)
    assert_true(Song._cell_effects(four) == ['0F06', '', '0F80'], f"{Song._cell_effects(four)}")
    assert_true(Song._cell_effects('f06') == ['F06'] and Song._cell_effects(None) == [''], "plain effects")
    assert_true(DBMSong.get_ticks_per_row(cell) == 6, "a one-column view")


# Song-level ----------------------------------------------------------------------------------------

def test_set_sequence_name_counts_as_a_mutation() -> None:
    for cls in (MPTMSong, DBMSong):
        song = cls()
        calls = []
        song._on_mutation = lambda calls=calls: calls.append(1)
        song.set_sequence_name(0, 'intro')
        assert_true(calls, f"{cls.__name__}")


def test_digi_refuses_dbm_and_points_to_dbmsong(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, 'x.dbm')
    DBMSong().save(path)
    with pytest.raises(NotImplementedError, match='DBMSong'):
        DIGISong().load(path)


def test_effective_row_count_of_unplayed_patterns(tmp_dir: str) -> None:
    # DigiBooster Pro: a 0-row pattern loads as a blank placeholder that players skip.
    song = DBMSong()
    song.add_pattern()
    song.set_sequence([0, 1])
    path = os.path.join(tmp_dir, 'skip.dbm')
    song.save(path)
    data = Path(path).read_bytes()
    chunks = _dbm_chunks(data)
    patt = next(payload for tag, payload in chunks if tag == b'PATT')
    first = 6 + struct.unpack_from('>I', patt, 2)[0]
    patt = patt[:first] + struct.pack('>HI', 0, 0)
    Path(path).write_bytes(_dbm_build(data[:8], [(t, patt if t == b'PATT' else p) for t, p in chunks]))
    loaded = load_song(path)
    assert_true(loaded.get_effective_row_count(0) == 64 and loaded.get_effective_row_count(1) == 0,
                f"{loaded.get_effective_row_count(1)}")
    assert_true(loaded.get_effective_row_count(1, include_loops=False) == 0, "without loops too")

    # AMS: a pattern the file ends before is missing; players skip it.
    song = AMSSong()
    song.add_pattern()
    song.set_sequence([0, 1])
    song.set_note(0, 0, 0, 0, 'C-4')
    path = os.path.join(tmp_dir, 'missing.ams')
    song.save(path)
    data = Path(path).read_bytes()
    for cut in range(1, 200):
        Path(path).write_bytes(data[:-cut])
        loaded = load_song(path)
        if any('ends before pattern 1' in text for text in loaded.load_warnings):
            break
    else:
        raise AssertionError("no cut leaves pattern 1 missing")
    assert_true(loaded.get_effective_row_count(0) == 64 and loaded.get_effective_row_count(1) == 0,
                f"{loaded.get_effective_row_count(1)}")

    # S3M: an order naming a pattern the file does not store (a placeholder until written into).
    s3m = S3MSong()
    s3m.add_pattern()
    s3m.set_sequence([0, 1])
    path = os.path.join(tmp_dir, 'unstored.s3m')
    s3m.save(path)
    data = bytearray(Path(path).read_bytes())
    data[97] = 5
    Path(path).write_bytes(data)
    loaded = load_song(path)
    assert_true(loaded.pattern_seq == [0, 5] and loaded.get_effective_row_count(1) == 0,
                f"{loaded.pattern_seq} {loaded.get_effective_row_count(1)}")
    loaded.set_note(1, 0, 0, 1, 'C-5')
    assert_true(loaded.get_effective_row_count(1) == 64, "a placeholder written into plays")


# Effect helpers ------------------------------------------------------------------------------------

def test_ams_panning_slide_direction() -> None:
    # 18xy: x slides left, y right (rendered with openmpt123: 18F0 ends hard left, 180F hard right).
    song = AMSSong()
    song.set_panning_slide(0, 0, 0, 5)
    song.set_panning_slide(0, 0, 1, -5)
    assert_true((song.get_note_raw(0, 0, 0).effect, song.get_note_raw(0, 1, 0).effect) == ('1805', '1850'),
                f"{song.get_note_raw(0, 0, 0)} / {song.get_note_raw(0, 1, 0)}")


def _cell(song, channel: int = 0):
    cell = song.get_note_raw(0, 0, channel)
    return tuple(getattr(cell, column) for column in song._EFFECT_COLUMNS)


def test_ams_global_command_is_not_left_overridden() -> None:
    # An AMS cell plays one command: the highest ranked (speed above tempo), the later of equal ones.
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F03', column='effect2')
    with pytest.raises(ValueError, match="keep 0F90 from playing"):
        song.set_tempo(0, 0, 0, 0x90)
    assert_true(_cell(song) == ('', '0F03', '', ''), f"{_cell(song)}")
    assert_true(song.set_tempo(0, 0, 0, 0x90, if_occupied='free_channel') == 1 and _cell(song, 1)[0] == '0F90',
                f"{_cell(song, 1)}")

    song = AMSSong()                                   # a speed over a tempo would drop the tempo
    song.set_effect(0, 0, 0, '0F80', column='effect2')
    with pytest.raises(ValueError, match="keep the cell's 0F80 from playing"):
        song.set_speed(0, 0, 0, 4)

    song = AMSSong()                                   # two speeds: the later one plays, so it is replaced
    song.set_effect(0, 0, 0, '0F03')
    song.set_effect(0, 0, 0, '0F05', column='effect2')
    song.set_speed(0, 0, 0, 4)
    assert_true(_cell(song) == ('0F03', '0F04', '', '') and song.get_song_duration() == pytest.approx(64 * 4 * 0.02),
                f"{_cell(song)} {song.get_song_duration()}")

    song = AMSSong()                                   # a later column that would lose is refused too
    song.set_effect(0, 0, 0, '0F03')
    with pytest.raises(ValueError, match="keep 0F90 from playing"):
        song.set_tempo(0, 0, 0, 0x90, if_occupied='second_column')

    song = AMSSong()                                   # a command that would drop a pattern loop
    song.set_effect(0, 0, 0, '0E60', column='effect2')
    with pytest.raises(ValueError, match="keep the cell's 0E60 from playing"):
        song.set_portamento(0, 0, 0, 3)


def test_two_column_formats_keep_global_commands_playing() -> None:
    from nodmod import IMFSong, ULTSong
    # IMF and MDL cells play one of two commands that do not fit the volume column; ULT and DBM move a
    # lost global command to a free channel (ULT: one before it).
    for cls, speed, tempo, lost in ((IMFSong, '103', '290', True), (MDLSong, 'F03', '790', True),
                                    (ULTSong, 'F03', 'F90', True), (DBMSong, 'F03', 'F90', False)):
        song = cls()
        song.set_effect2(0, 0, 0, speed)
        if lost:
            with pytest.raises(ValueError, match=f"keep {tempo} from playing"):
                song.set_tempo(0, 0, 0, 0x90)
        else:
            song.set_tempo(0, 0, 0, 0x90)
            assert_true(_cell(song) == (tempo, speed), f"{cls.__name__}: {_cell(song)}")
    song = DBMSong()                                   # DBM: of two speeds in a cell, the second column's plays
    song.set_effect(0, 0, 0, 'F03')
    song.set_effect2(0, 0, 0, 'F05')
    song.set_speed(0, 0, 0, 4)
    assert_true(_cell(song) == ('F03', 'F04'), f"{_cell(song)}")
    song = ULTSong()                                   # ULT: the first column's plays
    song.set_effect(0, 0, 0, 'F03')
    song.set_effect2(0, 0, 0, 'F05')
    song.set_speed(0, 0, 0, 4)
    assert_true(_cell(song) == ('F04', 'F05'), f"{_cell(song)}")


def test_dbm_extra_fine_portamento() -> None:
    # DigiBooster Pro plays 1Ex / 2Ex as extra fine portamentos (1Fx / 2Fx fine), like S3M's FEx / EEx.
    song = DBMSong()
    song.set_extra_fine_portamento(0, 0, 0, 3)
    song.set_extra_fine_portamento(0, 0, 1, -2)
    assert_true((song.get_note_raw(0, 0, 0).effect, song.get_note_raw(0, 1, 0).effect) == ('1E3', '2E2'),
                f"{song.get_note_raw(0, 0, 0)} / {song.get_note_raw(0, 1, 0)}")
    assert_true(decode_effect('1E3', 'dbm').name == 'extra_fine_portamento_up'
                and decode_effect('2EF', 'dbm').name == 'extra_fine_portamento_down'
                and decode_effect('130', 'dbm').name == 'portamento_up', "decoded names")


def test_ams_scale_tempo_follows_parameter_commands() -> None:
    # AMS 2D-3F replace the parameter of the command the cell plays: ('0F60', '2D90') sets tempo 0x90.
    song = AMSSong()
    song.set_effect(0, 0, 0, '0F60')
    song.set_effect(0, 0, 0, '2D90', column='effect2')
    before = song.get_song_duration()
    assert_true(song.scale_tempo(0.5) == [] and song.get_song_duration() == pytest.approx(2 * before),
                f"{song.get_note_raw(0, 0, 0)} {song.get_song_duration()} vs {before}")
    assert_true(_cell(song) == ('0F60', '2D48', '', ''), f"{_cell(song)}")
    song = AMSSong()                                   # below 0x20: a tempo slide, scaled as one
    song.set_effect(0, 0, 0, '0F60')
    song.set_effect(0, 0, 0, '2D04', column='effect2')
    song.scale_tempo(1.5)
    assert_true(_cell(song) == ('0F60', '2D06', '', ''), f"{_cell(song)}")
    song = AMSSong()                                   # a jump outranks the tempo: the 2D changes the jump
    for column, text in (('effect', '0F60'), ('effect2', '2D01'), ('effect3', '0B00')):
        song.set_effect(0, 0, 0, text, column=column)
    song.scale_tempo(2)
    assert_true(_cell(song) == ('0F60', '2D01', '0B00', ''), f"{_cell(song)}")
