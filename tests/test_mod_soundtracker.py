"""15-sample Soundtracker modules (#59): recognized, timed as OpenMPT does, saved back in their layout."""
from __future__ import annotations

from pathlib import Path
import os

from nodmod import MODSong, load_song, probe_file
from nodmod.soundtracker import VERSIONS, cia_tempo
from .test_helpers import assert_raises_msg, assert_true

PERIODS = {'C-2': 428, 'E-2': 339, 'G-2': 285}  # ProTracker periods (nodmod names them C-4, E-4, G-4)


def _stk_file(path: str, effects: dict[tuple[int, int], tuple[int, int]], *, tempo_byte: int = 0x78,
              orders: list[int] | None = None, disk_names: bool = False) -> bytes:
    """Write a Soundtracker module: 15 samples, 2 patterns, notes on channel 0 and the given effects.

    ``effects``: {(pattern, row): (command, param)} on channel 1.
    """
    orders = orders if orders is not None else [0, 1]
    data = bytearray(b'stk test'.ljust(20, b'\x00'))
    for i in range(15):
        name = (f"st-01:smp{i}" if disk_names else f"smp{i}").encode().ljust(22, b'\x00')
        length = 50 if i < 2 else 0
        loop = (10, 20) if i == 1 else (0, 1)
        data += name + length.to_bytes(2, 'big') + bytes([0, 64 if length else 0]) + \
            loop[0].to_bytes(2, 'big') + loop[1].to_bytes(2, 'big')
    data += bytes([len(orders), tempo_byte]) + bytes(orders).ljust(128, b'\x00')
    for p in range(max(orders) + 1):
        for row in range(64):
            for ch in range(4):
                cell = bytearray(4)
                if ch == 0 and row % 8 == 0:
                    period = list(PERIODS.values())[row // 8 % 3]
                    cell[0], cell[1], cell[2] = period >> 8, period & 0xFF, 0x10
                if ch == 1 and (p, row) in effects:
                    command, param = effects[(p, row)]
                    cell[2], cell[3] = command, param
                data += cell
    data += bytes((i * 7) & 0x7F for i in range(200))
    Path(path).write_bytes(data)
    return bytes(data)


def test_ultimate_soundtracker(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "ust.mod")
    # UST's 1xy arpeggio and 2xy pitch bend; no "st-xx:" disk names, so OpenMPT guesses version 1.8.
    original = _stk_file(path, {(0, 4): (1, 0x37), (1, 8): (2, 0x03)})
    probe = probe_file(path)
    assert_true(probe.supported and probe.metadata['n_samples'] == 15, f"{probe}")
    song = load_song(path)
    assert_true(song.n_sample_slots == 15 and song.soundtracker_version == VERSIONS[1], f"{song.soundtracker_version}")
    assert_true(song.get_sample(2).repeat_point == 10 and song.get_sample(2).repeat_len == 40, "loop start in bytes")
    assert_true(abs(song.get_song_duration() - 128 * 6 * 0.02) < 1e-9, f"{song.get_song_duration()}")
    assert_true(song.view().tracker == VERSIONS[1], "view().tracker")
    out = os.path.join(tmp_dir, "ust_out.mod")
    song.save(out)
    assert_true(Path(out).read_bytes() == original, "saved back byte for byte")
    song.convert_to_31_samples()
    assert_true(song.get_note_raw(0, 4, 1).effect == '037' and song.get_note_raw(1, 8, 1).effect == '103',
                "1xy -> 0xy arpeggio, 2x0y -> 10y portamento up")


def test_soundtracker_2_pattern_break_and_cia_tempo(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "st2.mod")
    _stk_file(path, {(0, 0): (0xF, 0x33), (1, 32): (0xD, 0x00)}, tempo_byte=106)
    song = load_song(path)
    assert_true(song.soundtracker_version == VERSIONS[-1] and song.soundtracker_tempo == cia_tempo(106), "ST 2.x, CIA")
    tick = 2.5 / cia_tempo(106)
    # F33 plays as speed 3 (low nibble); a lone D00 is a pattern break: 64 + 33 rows.
    assert_true(abs(song.get_song_duration() - 97 * 3 * tick) < 1e-6, f"{song.get_song_duration()} {97 * 3 * tick}")
    assert_raises_msg(NotImplementedError, "convert_to_31_samples", song.set_default_speed, 4)
    song.convert_to_31_samples()
    assert_true(song.n_sample_slots == 31 and song.get_note_raw(0, 0, 1).effect == 'F03', "effects rewritten")
    assert_true(song.get_sample(2).repeat_point == 0 and len(song.get_sample(2).waveform) == 90, "audio before the loop cut")
    out = os.path.join(tmp_dir, "converted.mod")
    song.save(out)
    back = load_song(out)
    assert_true(back._magic == 'M.K.' and back.default_tempo == 108, f"{back.default_tempo}")
    assert_true(abs(back.get_song_duration() - 97 * 3 * 2.5 / 108) < 1e-6, "plays the same, at 108 BPM")


def test_soundtracker_iii_volume_slides(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "st3.mod")
    _stk_file(path, {(0, row): (0xD, 0x01) for row in range(1, 64)} | {(0, 0): (0xF, 0x04)})
    song = load_song(path)
    assert_true(song.soundtracker_version == VERSIONS[3], f"{song.soundtracker_version}")
    assert_true(abs(song.get_song_duration() - 128 * 4 * 0.02) < 1e-9, "Dxy are volume slides, not breaks")
    song.convert_to_31_samples()
    assert_true(song.get_note_raw(0, 5, 1).effect == 'A01', "Dxy -> Axy")


def test_soundtracker_save_refuses_samples_past_15(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "st15.mod")
    _stk_file(path, {})
    song = load_song(path)
    assert_raises_msg(ValueError, "cannot hold samples past 15", song.load_sample_from_raw, [0.1] * 20, 16)
    song.get_sample(16).waveform.extend([1] * 20)
    assert_raises_msg(ValueError, "cannot hold samples past 15", song.save, os.path.join(tmp_dir, "bad.mod"))


def test_random_bytes_are_not_a_soundtracker_module(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, "noise.mod")
    Path(path).write_bytes(bytes((i * 37 + 11) & 0xFF for i in range(5000)))
    assert_true(not probe_file(path).supported, "not recognized")
    song = MODSong()
    assert_raises_msg(NotImplementedError, "Not a supported MOD file", song.load, path)


def test_review_fixes_soundtracker(tmp_dir: str) -> None:
    from nodmod import detect_format
    # The jjk55 module's tempo byte is ignored, by the version guess and the tempo alike.
    path = os.path.join(tmp_dir, "jjk.mod")
    data = bytearray(_stk_file(path, {}, tempo_byte=0x50))
    data[:20] = b'jjk55'.ljust(20, b'\x00')
    Path(path).write_bytes(data)
    assert_true(load_song(path).soundtracker_tempo == 125.0, "jjk55 plays at 125")
    # Amiga-style names and .stk / .m15 files are detected.
    for name in ("mod.title", "song.stk", "song.m15"):
        other = os.path.join(tmp_dir, name)
        Path(other).write_bytes(data)
        assert_true(detect_format(other) == 'mod', name)
    # A conversion that cannot place its tempo leaves the song unchanged.
    path = os.path.join(tmp_dir, "full_row.mod")
    _stk_file(path, {(0, 0): (0xC, 0x20)}, tempo_byte=0x50)
    song = load_song(path)
    for ch in (0, 2, 3):
        song.set_effect(0, ch, 0, 'C20')
    song.get_sample(1).finetune = 3
    assert_raises_msg(ValueError, "every channel", song.convert_to_31_samples)
    assert_true(song.n_sample_slots == 15 and song.soundtracker_tempo != 125.0, "still a Soundtracker module")
    song.set_effect(0, 3, 0, '')
    song.convert_to_31_samples()
    assert_true(song.get_sample(1).finetune == 0, "Soundtracker finetune bytes are dropped")
    assert_raises_msg(NotImplementedError, "convert_to_31_samples", load_song(path).add_channel, 1)
