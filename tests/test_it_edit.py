"""IT editing API: channels, patterns, song settings, samples, instruments and envelopes."""
from __future__ import annotations

import array
import math
import shutil
import struct
import subprocess
import wave

import pytest

from nodmod import ITSample, ITSong, load_song
from .test_helpers import assert_true, compare_it_songs


def sine(n: int = 2000, period: int = 50) -> list[float]:
    return [0.8 * math.sin(2 * math.pi * i / period) for i in range(n)]


def reload(song: ITSong, tmp_path, name: str = "song.it") -> ITSong:
    path = tmp_path / name
    song.save(str(path), verbose=False)
    loaded = load_song(str(path), verbose=False)
    compare_it_songs(song, loaded)
    return loaded


def test_channels(tmp_path) -> None:
    song = ITSong()
    song.set_n_channels(4)
    song.set_note(0, 3, 0, 1, 'C-5', 'A04')
    song.set_note(0, 1, 2, 1, 'D-5', 'H42')
    song.set_default_channel_panning(3, 'surround')
    song.set_default_channel_volume(3, 20)
    song.set_channel_name(3, "lead")
    song.remove_channel(1)
    assert_true(song.n_channels == 3 and song.patterns[0].n_channels == 3, "channel removed")
    assert_true(song.get_note_raw(0, 0, 2).period == 'C-5', "later channels move left")
    assert_true((song.channel_panning[2], song.channel_volume[2], song.channel_names[2]) == (100, 20, "lead"),
                "settings move with the channel")
    song.add_channel(2)
    assert_true(song.n_channels == 5, "channels added")
    song.clear_channel_notes(2)
    assert_true(song.get_note_raw(0, 0, 2).effect == 'A04' and song.get_note_raw(0, 0, 2).period == '',
                "mute keeps structural effects")
    song.set_channel_enabled(0, False)
    assert_true(song.channel_panning[0] & 0x80, "disabled flag")
    song.set_channel_enabled(0, True)
    assert_true(song.channel_panning[0] == 32, "enabled again")
    song.clear_channel(2)
    assert_true(song.get_note_raw(0, 0, 2).is_empty(), "cleared")
    with pytest.raises(IndexError):
        song.clear_channel(5)
    reload(song, tmp_path)


def test_patterns_and_song_settings(tmp_path) -> None:
    song = ITSong()
    song.set_note(0, 0, 63, 1, 'C-5')
    song.resize_pattern(0, 32)
    assert_true(song.patterns[0].n_rows == 32 and len(song.patterns[0].data[0]) == 32, "shrunk")
    song.resize_pattern(0, 100)
    assert_true(song.patterns[0].n_rows == 100 and song.get_note_raw(0, 99, 0).is_empty(), "grown")
    with pytest.raises(ValueError):
        song.resize_pattern(0, 1025)
    song.set_note(0, 0, 5, 1, 'C-5')
    song.clear_pattern(0)
    assert_true(song.get_note_raw(0, 5, 0).is_empty(), "cleared")
    song.set_default_speed(4)
    song.set_default_tempo(140)
    song.set_linear_slides(False)
    assert_true((song.initial_speed, song.initial_tempo, song.uses_linear_slides) == (4, 140, False), "settings")
    with pytest.raises(ValueError):
        song.set_default_tempo(20)
    loaded = reload(song, tmp_path)
    assert_true(abs(loaded.get_song_duration() - 100 * 4 * 2.5 / 140) < 1e-9, "duration uses the new settings")


def test_samples_from_raw_and_settings(tmp_path) -> None:
    song = ITSong()
    s8 = song.load_sample_from_raw(sine(), 1, c5speed=22050, name="sine8")
    s16 = song.load_sample_from_raw(struct.pack('<4h', 0, 1000, -1000, 32767), 2, name="raw16")
    assert_true((s8, s16) == (1, 2), "indices")
    assert_true(song.get_sample(1).waveform.typecode == 'b' and song.get_sample(2).is_16bit, "widths")
    assert_true(list(song.get_sample(2).waveform) == [0, 1000, -1000, 32767], "raw bytes")
    song.set_sample_name(1, "renamed")
    song.set_sample_volume(1, 40)
    song.set_sample_global_volume(1, 50)
    song.set_sample_panning(1, 10)
    song.set_sample_rate(1, 44100)
    song.set_sample_loop(1, 100, 500, 'pingpong')
    song.set_sample_sustain_loop(1, 0, 50)
    song.set_sample_vibrato(1, 'square', 10, 20, 30)
    smp = song.get_sample(1)
    assert_true((smp.name, smp.volume, smp.global_volume, smp.panning, smp.use_panning, smp.c5speed)
                == ("renamed", 40, 50, 10, True, 44100), "sample settings")
    assert_true((smp.repeat_point, smp.repeat_len, smp.loop_type) == (100, 500, ITSample.LOOP_PINGPONG), "loop")
    assert_true((smp.sustain_loop_start, smp.sustain_loop_len, smp.sustain_loop_type) == (0, 50, 1), "sustain")
    assert_true((smp.vibrato_type, smp.vibrato_speed, smp.vibrato_depth, smp.vibrato_rate) == (2, 10, 20, 30),
                "vibrato")
    with pytest.raises(ValueError):
        song.set_sample_loop(1, 1900, 200)
    with pytest.raises(ValueError):
        song.set_sample_loop(1, 0, 10, 'backwards')
    song.set_sample_panning(1, None)
    assert_true(not song.get_sample(1).use_panning, "panning off")
    copy_idx = song.duplicate_sample(1)
    assert_true(copy_idx == 3 and song.get_sample(3).waveform == song.get_sample(1).waveform, "duplicate")
    song.remove_sample(2)
    assert_true(len(song.samples) == 3 and not song.get_sample(2).has_data, "slot emptied, indices kept")
    reload(song, tmp_path)


def test_wav_round_trip(tmp_path) -> None:
    left = array.array('h', [int(30000 * math.sin(i / 10)) for i in range(500)])
    right = array.array('h', [-v for v in left])
    interleaved = array.array('h', [v for pair in zip(left, right) for v in pair])
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(32000)
        wav.writeframes(interleaved.tobytes())
    song = ITSong()
    idx = song.load_sample(str(path))
    smp = song.get_sample(idx)
    assert_true(smp.name == "stereo" and smp.c5speed == 32000 and smp.is_stereo and smp.is_16bit, "header")
    assert_true(smp.waveform == left and smp.waveform_right == right, "channels")
    out = tmp_path / "out.wav"
    song.save_sample(idx, str(out))
    with wave.open(str(out), 'rb') as wav:
        assert_true((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (2, 2, 32000), "format")
        assert_true(wav.readframes(wav.getnframes()) == interleaved.tobytes(), "exact data")

    mono8 = tmp_path / "mono8.wav"
    with wave.open(str(mono8), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(8000)
        wav.writeframes(bytes([128, 255, 0, 200]))
    idx8 = song.load_sample(str(mono8), name="eight")
    assert_true(list(song.get_sample(idx8).waveform) == [0, 127, -128, 72], "unsigned 8-bit converted")
    song.save_sample(idx8, str(tmp_path / "back8.wav"))
    with wave.open(str(tmp_path / "back8.wav"), 'rb') as wav:
        assert_true(wav.readframes(4) == bytes([128, 255, 0, 200]), "8-bit written unsigned")

    not_wav = tmp_path / "not.wav"
    not_wav.write_bytes(b"this is not a wav file")
    with pytest.raises(ValueError):
        song.load_sample(str(not_wav))


def test_instruments_keyboard_and_envelopes(tmp_path) -> None:
    song = ITSong()
    a = song.load_sample_from_raw(sine(), 1, name="a")
    b = song.load_sample_from_raw(sine(period=25), 1, name="b")
    song.set_note(0, 0, 0, a, 'C-5')
    assert_true(not song.uses_instruments, "starts in sample mode")
    inst = song.new_instrument("lead", sample_idx=b)
    assert_true(song.uses_instruments, "switched to instrument mode")
    assert_true(inst == 3 and len(song.instruments) == 3, "one instrument per existing sample, then the new one")
    assert_true(song.get_instrument(1).keyboard[60] == (60, a), "existing notes keep playing sample 1")
    song.set_sample_map_range(inst, a, 'C-3', 'B-4')
    song.set_sample_for_note(inst, 'C-6', a, play_note='C-5')
    kb = song.get_instrument(inst).keyboard
    assert_true(kb[36] == (36, a) and kb[59] == (59, a) and kb[60] == (60, b) and kb[72] == (60, a), "keyboard")
    song.set_instrument_name(inst, "lead 2")
    song.set_instrument_volume(inst, 100)
    song.set_instrument_panning(inst, 48)
    song.set_instrument_fadeout(inst, 256)
    song.set_instrument_new_note_action(inst, 'fade')
    song.set_instrument_filter(inst, cutoff=90, resonance=30)
    song.set_instrument_random_variation(inst, volume=10, panning=4)
    song.set_volume_envelope(inst, [(0, 0), (4, 64), (20, 32), (40, 0)], sustain=2, loop=(1, 2))
    song.set_panning_envelope(inst, [(0, -32), (30, 32)], carry=True)
    song.set_pitch_envelope(inst, [(0, 32), (50, 0)], filter=True)
    ins = song.get_instrument(inst)
    assert_true((ins.name, ins.global_volume, ins.panning, ins.fadeout, ins.new_note_action)
                == ("lead 2", 100, 48, 256, 3), "instrument settings")
    assert_true((ins.filter_cutoff, ins.use_filter_cutoff, ins.filter_resonance, ins.random_volume)
                == (90, True, 30, 10), "filter and variation")
    env = ins.volume_envelope
    assert_true(env.enabled and env.loop and env.sustain_loop and (env.sustain_start, env.sustain_end) == (2, 2),
                "volume envelope")
    assert_true(ins.panning_envelope.carry and ins.pitch_envelope.filter, "panning and pitch envelopes")
    for bad in ([(1, 0)], [(0, 0), (5, 10), (4, 10)], [(0, 65)], [(t, 0) for t in range(26)]):
        with pytest.raises(ValueError):
            song.set_volume_envelope(inst, bad)
    with pytest.raises(ValueError):
        song.set_volume_envelope(inst, [(0, 0), (5, 5)], loop=(0, 2))
    with pytest.raises(ValueError):
        song.set_instrument_new_note_action(inst, 'explode')
    loaded = reload(song, tmp_path)
    assert_true(loaded.get_used_samples() == [a], "note cell still plays sample 1 through instrument 1")
    dup = song.duplicate_instrument(inst)
    assert_true(song.get_instrument(dup).keyboard == kb, "duplicate shares samples")
    song.clear_envelope(dup, 'pitch')
    assert_true(not song.get_instrument(dup).pitch_envelope.enabled, "cleared")
    song.remove_instrument(1)
    assert_true(len(song.instruments) == 4 and song.get_instrument(1).name == '', "slot emptied")


def test_copy_instrument_between_songs(tmp_path) -> None:
    src = ITSong()
    s1 = src.load_sample_from_raw(sine(), 1, name="x")
    s2 = src.load_sample_from_raw(sine(period=10), 1, name="y")
    inst = src.new_instrument("two", sample_idx=s1)
    src.set_sample_map_range(inst, s2, 'C-6', 'B-9')
    dst = ITSong()
    dst.load_sample_from_raw(sine(period=99), 1, name="already here")
    new_inst = dst.copy_instrument_from(src, inst)
    keyboard = dst.get_instrument(new_inst).keyboard
    assert_true({smp for _, smp in keyboard} == {2, 3}, f"samples appended and remapped: {set(keyboard)}")
    assert_true(dst.get_sample(2).name == "x" and dst.get_sample(3).name == "y", "copied samples")
    reload(dst, tmp_path)


def test_song_built_from_scratch_plays(tmp_path) -> None:
    """A song made only through the API saves, reloads, and plays in OpenMPT when it is installed."""
    song = ITSong()
    song.set_n_channels(4)
    lead = song.new_instrument("lead", sample_idx=song.load_sample_from_raw(sine(4000, 40), 2, c5speed=44100))
    song.set_sample_loop(1, 0, 4000)
    song.set_volume_envelope(lead, [(0, 64), (30, 20)], sustain=1)
    song.set_instrument_new_note_action(lead, 'fade')
    song.set_instrument_fadeout(lead, 128)
    for row, note in enumerate(['C-5', 'E-5', 'G-5', 'C-6'] * 4):
        song.set_note(0, row % 2, row * 4, lead, note)
    song.set_default_tempo(160)
    song.set_ticks_per_row(0, 3, 0, 4)
    song.set_vibrato(0, 0, 8, 6, 3)
    song.set_reverb(0, 1, 0)
    song.set_filter_cutoff(0, 2, 0, 100)
    song.set_volume(0, 0, 12, 48)
    path = tmp_path / "scratch.it"
    loaded = reload(song, tmp_path, "scratch.it")
    assert_true(abs(loaded.get_song_duration() - 64 * 4 * 2.5 / 160) < 1e-9, "timing")
    exe = shutil.which("openmpt123")
    if exe is None:
        pytest.skip("openmpt123 is not installed")
    wav_path = tmp_path / "scratch.wav"
    subprocess.run([exe, "--quiet", "--render", "--force", str(path)], check=True, timeout=60,
                   capture_output=True)
    rendered = tmp_path / "scratch.it.wav"
    data = rendered.read_bytes() if rendered.exists() else wav_path.read_bytes()
    assert_true(any(b not in (0,) for b in data[100:20000]), "OpenMPT renders non-silent audio")


def test_instrument_mode_creates_instruments_only_when_notes_need_them() -> None:
    fresh = ITSong()
    smp = fresh.load_sample_from_raw(sine(), 1)
    assert_true(fresh.new_instrument("lead", sample_idx=smp) == 1 and len(fresh.instruments) == 1,
                "no notes yet: no extra instruments")
    used = ITSong()
    smp = used.load_sample_from_raw(sine(), 1)
    used.set_note(0, 0, 0, smp, 'C-5')
    assert_true(used.new_instrument("lead") == 2, "notes reference sample 1: instrument 1 keeps playing it")
    forced = ITSong()
    forced.load_sample_from_raw(sine(), 1)
    forced.set_instrument_mode(True, create_instruments=True)
    assert_true(len(forced.instruments) == 1, "explicit request")


# Found by mypy (#185): a bool or float note reached note_index() and raised AttributeError.
@pytest.mark.parametrize('note', [True, 1.5, None])
def test_a_keyboard_note_that_is_not_text_or_a_number_is_a_type_error(note) -> None:
    song = ITSong()
    a = song.load_sample_from_raw(sine(), 1, name="a")
    inst = song.new_instrument("lead", sample_idx=a)
    with pytest.raises(TypeError, match="A note must be a string"):
        song.set_sample_for_note(inst, note, a)
    with pytest.raises(TypeError, match="A note must be a string"):
        song.set_sample_map_range(inst, a, 'C-3', note)
