"""A 15-sample Soundtracker MOD refuses, when it is set and with save's message, what its files cannot store: samples
past 15 and loop starts past byte 65535 (#351)."""
from __future__ import annotations

import array
import copy
import io
import wave

import pytest

from nodmod import MODSong, Sample, load_song_from_bytes

from .test_mod_odd_loop_copies import _soundtracker

PAST_15 = (r"^A 15-sample Soundtracker module cannot hold samples past 15 \(found \[{}\]\); "
           r"call convert_to_31_samples\(\) first\.$")
FAR = r"oop start 66000 does not fit the file \(expected 0-65535\); call convert_to_31_samples\(\) first\.$"


def _wav() -> io.BytesIO:
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8287)
        w.writeframes(bytes(range(64)))
    out.seek(0)
    return out


def _mod(start: int = 66000) -> MODSong:
    """A 31-sample MOD: sample 1 plain, sample 2 of 70000 bytes looping from ``start``."""
    song = MODSong()
    song.set_sample_pcm(1, array.array('b', range(64)))
    song.set_sample_pcm(2, array.array('b', bytes(70000)))
    song.set_sample_loop(2, start, 100)
    return song


def _refused(song: MODSong, call, match: str) -> None:
    before, samples = song.to_bytes(), copy.deepcopy(song.samples)
    with pytest.raises(ValueError, match=match):
        call()
    assert song.to_bytes() == before and song.n_actual_samples == sum(1 for s in samples if len(s.waveform))
    for old, new in zip(samples, song.samples):
        assert (old.name, old.waveform, old.repeat_point, old.repeat_len) == \
            (new.name, new.waveform, new.repeat_point, new.repeat_len)


@pytest.mark.parametrize('call', [
    lambda song: song.copy_sample_from(_mod(), 1, 20),
    lambda song: song.set_sample(20, _mod().get_sample(1)),
    lambda song: song.load_sample(_wav(), 20),
    lambda song: song.load_sample_from_raw([0.1] * 32, 20),
    lambda song: song.set_sample_pcm(20, array.array('b', [1, 2])),
    lambda song: song.set_sample_pcm_i8(20, bytes(4)),
    lambda song: song.replace_sample(20, _mod().get_sample(1)),
], ids=['copy', 'set', 'load', 'load_raw', 'pcm', 'pcm_i8', 'replace'])
def test_slots_past_15_are_refused(tmp_path, call) -> None:
    song = _soundtracker(tmp_path)
    _refused(song, lambda: call(song), PAST_15.format(20))
    song.convert_to_31_samples()                         # the way out the message names
    call(song)
    assert len(load_song_from_bytes(song.to_bytes()).get_sample(20).waveform)


def test_automatic_slots_stop_at_15(tmp_path) -> None:
    song = _soundtracker(tmp_path)
    used = song.n_actual_samples
    _refused(song, lambda: song.copy_samples_from(_mod(), [1] * (16 - used)), PAST_15.format(16))
    assert song.copy_samples_from(_mod(), [1] * (15 - used))[-1] == 15
    for call in (lambda: song.copy_sample_from(_mod(), 1), lambda: song.load_sample(_wav()),
                 lambda: song.load_sample_from_raw([0.1] * 32)):
        _refused(song, call, PAST_15.format(16))


def test_loop_starts_past_the_field_are_refused(tmp_path) -> None:
    song = _soundtracker(tmp_path)
    song.set_sample_pcm(3, array.array('b', bytes(70000)))
    source = _mod()
    for call in (lambda: song.set_sample_loop(3, 66000, 100), lambda: song.set_sample_loop_bytes(3, 66000, 100),
                 lambda: song.copy_sample_from(source, 2, 4), lambda: song.copy_samples_from(source, [1, 2]),
                 lambda: song.set_sample(4, source.get_sample(2)),
                 lambda: song.replace_sample(3, source.get_sample(2), keep_loop=False)):
        _refused(song, call, FAR)
    song.replace_sample(3, source.get_sample(2))         # (keeps the sample's own loop: none)
    song.set_sample_loop(3, 65535, 100)                  # the last start the field holds
    assert load_song_from_bytes(song.to_bytes()).get_sample(3).repeat_point == 65535
    song.samples[2].repeat_point = 66000
    with pytest.raises(ValueError, match="^Sample 3 l" + FAR):
        song.to_bytes()


def test_what_a_15_sample_file_stores_is_taken(tmp_path) -> None:
    """Empty slots past 15, and a start past the field in a sample without a loop, which plays the same without."""
    song = _soundtracker(tmp_path, (11, 40))
    song.set_sample(20, Sample())
    song.copy_sample_from(MODSong(), 1, 21)
    source = _mod()
    source.set_sample_loop(2, 66000, 2)
    song.copy_sample_from(source, 2, 5)
    assert (song.get_sample(5).repeat_point, song.get_sample(5).repeat_len) == (0, 0)
    assert source.get_sample(2).repeat_point == 66000
    back = load_song_from_bytes(song.to_bytes())
    assert isinstance(back, MODSong) and back.n_sample_slots == 15
    for idx in range(1, 16):                             # everything loaded can be put back
        back.set_sample(idx, back.get_sample(idx))
        back.set_sample_loop(idx, back.get_sample(idx).repeat_point, back.get_sample(idx).repeat_len)
    assert back.to_bytes() == song.to_bytes()


def test_31_sample_mods_are_unchanged() -> None:
    song = MODSong()
    song.copy_sample_from(_mod(), 2, 20)
    assert load_song_from_bytes(song.to_bytes()).get_sample(20).repeat_point == 66000
