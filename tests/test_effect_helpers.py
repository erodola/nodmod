"""The named effect helpers (``set_vibrato``, ``set_reverb``, ...) write each format's own command."""
from __future__ import annotations

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong
from nodmod.effects import EFFECT_CODES, format_named_effect
from .test_helpers import assert_true

FORMATS = {'mod': MODSong, 'xm': XMSong, 's3m': S3MSong, 'it': ITSong}

# helper name, arguments after (pattern, channel, row), expected text per format (None = not available)
CASES = [
    ('set_ticks_per_row', (6,), {'mod': 'F06', 'xm': 'F06', 's3m': 'A06', 'it': 'A06'}),
    ('set_bpm', (150,), {'mod': 'F96', 'xm': 'F96', 's3m': 'T96', 'it': 'T96'}),
    ('set_arpeggio', (4, 7), {'mod': '047', 'xm': '047', 's3m': 'J47', 'it': 'J47'}),
    ('set_portamento', (5,), {'mod': '105', 'xm': '105', 's3m': 'F05', 'it': 'F05'}),
    ('set_portamento', (-5,), {'mod': '205', 'xm': '205', 's3m': 'E05', 'it': 'E05'}),
    ('set_fine_portamento', (3,), {'mod': 'E13', 'xm': 'E13', 's3m': 'FF3', 'it': 'FF3'}),
    ('set_fine_portamento', (-3,), {'mod': 'E23', 'xm': 'E23', 's3m': 'EF3', 'it': 'EF3'}),
    ('set_extra_fine_portamento', (2,), {'mod': None, 'xm': 'X12', 's3m': 'FE2', 'it': 'FE2'}),
    ('set_tone_portamento', (32,), {'mod': '320', 'xm': '320', 's3m': 'G20', 'it': 'G20'}),
    ('set_tone_portamento_slide', (-2,), {'mod': '502', 'xm': '502', 's3m': 'L02', 'it': 'L02'}),
    ('set_vibrato', (4, 2), {'mod': '442', 'xm': '442', 's3m': 'H42', 'it': 'H42'}),
    ('set_fine_vibrato', (4, 2), {'mod': None, 'xm': None, 's3m': 'U42', 'it': 'U42'}),
    ('set_vibrato_slide', (3,), {'mod': '630', 'xm': '630', 's3m': 'K30', 'it': 'K30'}),
    ('set_tremolo', (8, 3), {'mod': '783', 'xm': '783', 's3m': 'R83', 'it': 'R83'}),
    ('set_tremor', (2, 1), {'mod': None, 'xm': 'T21', 's3m': 'I21', 'it': 'I21'}),
    ('set_volume_slide', (4,), {'mod': 'A40', 'xm': 'A40', 's3m': 'D40', 'it': 'D40'}),
    ('set_volume_slide', (-4,), {'mod': 'A04', 'xm': 'A04', 's3m': 'D04', 'it': 'D04'}),
    ('set_fine_volume_slide', (2,), {'mod': 'EA2', 'xm': 'EA2', 's3m': 'D2F', 'it': 'D2F'}),
    ('set_fine_volume_slide', (-2,), {'mod': 'EB2', 'xm': 'EB2', 's3m': 'DF2', 'it': 'DF2'}),
    ('set_sample_offset', (16,), {'mod': '910', 'xm': '910', 's3m': 'O10', 'it': 'O10'}),
    ('set_position_jump', (3,), {'mod': 'B03', 'xm': 'B03', 's3m': 'B03', 'it': 'B03'}),
    ('set_pattern_break', (16,), {'mod': 'D16', 'xm': 'D16', 's3m': 'C16', 'it': 'C10'}),
    ('set_panning', (0x80,), {'mod': '880', 'xm': '880', 's3m': 'S88', 'it': 'X80'}),
    ('set_panning_slide', (3,), {'mod': None, 'xm': 'P30', 's3m': None, 'it': 'P03'}),
    ('set_panning_slide', (-3,), {'mod': None, 'xm': 'P03', 's3m': None, 'it': 'P30'}),
    ('set_glissando', (True,), {'mod': 'E31', 'xm': 'E31', 's3m': 'S11', 'it': 'S11'}),
    ('set_vibrato_waveform', (2,), {'mod': 'E42', 'xm': 'E42', 's3m': 'S32', 'it': 'S32'}),
    ('set_tremolo_waveform', (1,), {'mod': 'E71', 'xm': 'E71', 's3m': 'S41', 'it': 'S41'}),
    ('set_finetune', (5,), {'mod': 'E55', 'xm': 'E55', 's3m': 'S25', 'it': 'S25'}),
    ('set_pattern_loop', (2,), {'mod': 'E62', 'xm': 'E62', 's3m': 'SB2', 'it': 'SB2'}),
    ('set_retrigger', (3,), {'mod': 'E93', 'xm': 'E93', 's3m': 'Q03', 'it': 'Q03'}),
    ('set_retrigger_volume_slide', (9, 3), {'mod': None, 'xm': 'R93', 's3m': 'Q93', 'it': 'Q93'}),
    ('set_note_cut', (3,), {'mod': 'EC3', 'xm': 'EC3', 's3m': 'SC3', 'it': 'SC3'}),
    ('set_note_delay', (2,), {'mod': 'ED2', 'xm': 'ED2', 's3m': 'SD2', 'it': 'SD2'}),
    ('set_pattern_delay', (4,), {'mod': 'EE4', 'xm': 'EE4', 's3m': 'SE4', 'it': 'SE4'}),
    ('set_fine_pattern_delay', (2,), {'mod': None, 'xm': None, 's3m': None, 'it': 'S62'}),
    ('set_global_volume', (48,), {'mod': None, 'xm': 'G30', 's3m': 'V30', 'it': 'V30'}),
    ('set_global_volume_slide', (2,), {'mod': None, 'xm': 'H20', 's3m': None, 'it': 'W20'}),
    ('set_channel_volume', (32,), {'mod': None, 'xm': None, 's3m': None, 'it': 'M20'}),
    ('set_channel_volume_slide', (-1,), {'mod': None, 'xm': None, 's3m': None, 'it': 'N01'}),
    ('set_panbrello', (4, 8), {'mod': None, 'xm': None, 's3m': None, 'it': 'Y48'}),
    ('set_surround', (True,), {'mod': None, 'xm': None, 's3m': 'S91', 'it': 'S91'}),
    ('set_reverb', (True,), {'mod': None, 'xm': None, 's3m': 'S99', 'it': 'S99'}),
    ('set_reverb', (False,), {'mod': None, 'xm': None, 's3m': 'S98', 'it': 'S98'}),
    ('set_filter_cutoff', (64,), {'mod': None, 'xm': None, 's3m': None, 'it': 'Z40'}),
    ('set_new_note_action', ('fade',), {'mod': None, 'xm': None, 's3m': None, 'it': 'S76'}),
]


@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("method, args, expected", CASES, ids=[f"{c[0]}{c[1]}" for c in CASES])
def test_helper_writes_the_format_command(fmt, method, args, expected) -> None:
    song = FORMATS[fmt]()
    want = expected[fmt]
    if want is None:
        with pytest.raises(NotImplementedError):
            getattr(song, method)(0, 0, 1, *args)
        return
    getattr(song, method)(0, 0, 1, *args)
    got = song.get_note_raw(0, 1, 0).effect if hasattr(song, 'get_note_raw') else song.patterns[0].data[0][1].effect
    assert_true(got == want, f"{fmt} {method}{args}: wrote {got!r}, expected {want!r}")


def test_set_volume_uses_the_volume_column_where_there_is_one() -> None:
    for song_cls, read in ((S3MSong, lambda n: n.volume), (ITSong, lambda n: (n.vol_cmd, n.vol_val)),
                           (XMSong, lambda n: (n.vol_cmd, n.vol_val))):
        song = song_cls()
        song.set_volume(0, 0, 2, 40)
        note = song.get_note_raw(0, 2, 0)
        assert_true(note.effect == '' and read(note) in (40, ('v', 40)), f"{song_cls.__name__}: {note!r}")
    song = MODSong()  # MOD has no volume column
    song.set_volume(0, 0, 2, 40)
    assert_true(song.patterns[0].data[0][2].effect == 'C28', "MOD Cxx")


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_argument_ranges_are_checked(fmt) -> None:
    song = FORMATS[fmt]()
    for method, args in (('set_vibrato', (16, 0)), ('set_volume_slide', (16,)), ('set_bpm', (31,)),
                         ('set_ticks_per_row', (0,)), ('set_pattern_break', (256,)), ('set_volume', (65,))):
        with pytest.raises(ValueError):
            getattr(song, method)(0, 0, 0, *args)
    limit = 0xDF if fmt in ('s3m', 'it') else 255
    with pytest.raises(ValueError):
        song.set_portamento(0, 0, 0, limit + 1)


def test_it_files_with_helper_effects_save_and_reload(tmp_path) -> None:
    song = ITSong()
    for row, method, args in [(0, 'set_reverb', ()), (1, 'set_filter_cutoff', (40,)), (2, 'set_vibrato', (3, 4)),
                              (3, 'set_panning_slide', (-2,)), (4, 'set_pattern_break', (0x30,))]:
        getattr(song, method)(0, 0, row, *args)
    path = tmp_path / "fx.it"
    song.save(str(path), verbose=False)
    reloaded = ITSong()
    reloaded.load(str(path), verbose=False)
    got = [reloaded.get_note_raw(0, r, 0).effect for r in range(5)]
    assert_true(got == ['S99', 'Z28', 'H34', 'P20', 'C30'], f"reloaded {got}")


def test_format_named_effect_lookup() -> None:
    assert_true(format_named_effect('it', 'vibrato', 0x42) == 'H42', "lookup")
    assert_true(format_named_effect('xm', 'pattern_break', 12) == 'D12', "decimal break")
    with pytest.raises(NotImplementedError):
        format_named_effect('mod', 'reverb', 9)
    with pytest.raises(ValueError):
        format_named_effect('xyz', 'vibrato', 0)
    assert_true(set(EFFECT_CODES) == {'mod', 'xm', 's3m', 'it', 'mptm', 'stm', 'mtm', '669', 'digi', 'okt', 'sfx', 'ptm', 'far', 'stp', 'ult', 'imf', 'dbm', 'mdl', 'ams', 'med',
                                       'dsm', 'amf', 'asylum', 'psm', 'gdm', 'dtm', 'dtm206', 'dsym', 'gtk', 'gt2'}, "formats")


def test_speed_and_tempo_getters_follow_the_format() -> None:
    assert_true((ITSong.get_bpm('T80'), ITSong.get_bpm('T10'), ITSong.get_bpm('F20')) == (128, None, None), "IT tempo")
    assert_true((S3MSong.get_ticks_per_row('A06'), S3MSong.get_ticks_per_row('A00')) == (6, None), "S3M speed")
    assert_true((MODSong.get_bpm('F7D'), XMSong.get_ticks_per_row('F06')) == (125, 6), "MOD/XM Fxx")


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_fine_volume_slide_rejects_ambiguous_values(fmt) -> None:
    song = FORMATS[fmt]()
    with pytest.raises(ValueError):
        song.set_fine_volume_slide(0, 0, 0, 0)  # S3M/IT D0F would be a normal slide down by 15
    if fmt in ('s3m', 'it'):
        with pytest.raises(ValueError):
            song.set_fine_volume_slide(0, 0, 0, -15)  # DFF is a fine slide up
        song.set_fine_volume_slide(0, 0, 0, -14)
        assert_true(song.get_note_raw(0, 0, 0).effect == 'DFE', "largest fine slide down")


# #162: set_speed takes S3M/IT's full Axx range.

@pytest.mark.parametrize("cls, top, text", [(S3MSong, 255, 'AFF'), (ITSong, 255, 'AFF'), (MODSong, 31, 'F1F'),
                                            (XMSong, 31, 'F1F')])
def test_set_speed_range(cls, top, text) -> None:
    song = cls()
    song.set_speed(0, 0, 0, top)
    assert song.get_note_raw(0, 0, 0).effect == text
    with pytest.raises(ValueError, match=f"1-{top}"):
        song.set_speed(0, 0, 1, top + 1)
