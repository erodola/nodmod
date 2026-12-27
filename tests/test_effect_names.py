"""decode_effect gives each effect's name and value: writing them back gives the same text."""
from __future__ import annotations

import pytest

from nodmod import ITSong, XMSong
from nodmod.effects import EFFECT_CODES, decode_effect, format_named_effect
from .test_helpers import assert_true


@pytest.mark.parametrize("fmt", ["mod", "xm", "s3m", "it"])
def test_every_named_effect_decodes_to_a_name_that_writes_it_back(fmt: str) -> None:
    for name, template in EFFECT_CODES[fmt].items():
        top = 15 if '{:X}' in template else (99 if name == 'pattern_break' and fmt != 'it' else 255)
        for value in range(top + 1):
            text = format_named_effect(fmt, name, value)
            info = decode_effect(text, fmt)
            if name in ('surround', 'reverb') and info.name is None:
                continue  # S92-S97, S9A-S9F: other sound controls, unnamed
            assert_true(info.name is not None, f"{fmt} {text} ({name} {value}) has no name")
            again = format_named_effect(fmt, info.name, info.value)
            assert_true(again == text, f"{fmt} {text}: decoded as {info.name} {info.value}, which writes {again}")


@pytest.mark.parametrize("fmt, text, name, value", [
    ("mod", "F06", "speed", 6), ("xm", "F7D", "tempo", 125), ("mod", "E0F", "amiga_filter", 15),
    ("s3m", "D0F", "volume_slide", 0x0F), ("s3m", "D3F", "fine_volume_slide_up", 3),
    ("it", "DF2", "fine_volume_slide_down", 2), ("it", "DFF", "fine_volume_slide_up", 15),
    ("it", "S91", "surround", 1), ("s3m", "S99", "reverb", 9), ("it", "Q05", "retrigger", 5),
    ("it", "Q35", "retrigger_volume_slide", 0x35), ("it", "T05", "tempo_slide_down", 5), ("it", "T96", "tempo", 150),
    ("s3m", "C12", "pattern_break", 12), ("it", "C12", "pattern_break", 18), ("s3m", "X80", "fine_panning", 0x80),
    ("it", "S84", "coarse_panning", 4), ("s3m", "EF2", "fine_portamento_down", 2), ("it", "Z40", "midi_macro", 0x40),
])
def test_ambiguous_commands(fmt: str, text: str, name: str, value: int) -> None:
    info = decode_effect(text, fmt)
    assert_true((info.name, info.value) == (name, value), f"{fmt} {text}: {info.name} {info.value}")


def test_iter_effects_and_song_decode_effect() -> None:
    song = XMSong()
    song.set_vibrato(0, 0, 4, speed=4, depth=2)
    effects = list(song.iter_effects())
    assert_true([(e.name, e.value) for e in effects] == [('vibrato', 0x42)], f"{effects}")
    assert_true(ITSong().decode_effect('H42').name == 'vibrato', "song.decode_effect uses the song's format")


def test_gdm_scale_tempo_preserves_slide_direction_and_memory():
    from nodmod import GDMSong
    song = GDMSong()
    for row, effect in enumerate(('V1F', 'V01', 'V00')):
        song.set_effect(0, 0, row, effect)
    song.scale_tempo(1.5)
    assert [song.get_note_raw(0, row, 0).effect for row in range(3)] == ['V1F', 'V02', 'V00']


@pytest.mark.parametrize('fmt,raw,name,value', [
    ('dsym', '0F100', 'speed', 255),
    ('dsym', 'FFF', 'speed', 255),
    ('dsym', '0BFFF', 'position_jump', 255),
    ('dsym', '16010', 'pattern_loop', 15),
    ('dsym', '1E100', 'pattern_delay', 15),
    ('dsym', '2F008', 'tempo', 1),
    ('dsym', '2F7F8', 'tempo', 255),
    ('dsym', '30007', 'panning', 7),
    ('dsym', '09FFF', 'sample_offset', 2047),
    ('dtm206', 'G30', 'global_volume', 48),
    ('gtk', 'K10', 'vibrato_volume_slide', 16),
    ('gt2', 'L01', 'tone_portamento_volume_slide', 1),
])
def test_native_effect_values(fmt, raw, name, value):
    from nodmod.effects import is_speed_effect, is_tempo_effect
    info = decode_effect(raw, fmt)
    assert (info.name, info.value) == (name, value)
    assert decode_effect(info, fmt) == info
    for source in (raw, info):
        assert is_speed_effect(source, fmt) == (name == 'speed')
        assert is_tempo_effect(source, fmt) == (name == 'tempo')
    canonical = decode_effect(format_named_effect(fmt, name, value), fmt)
    assert (canonical.name, canonical.value) == (name, value)
