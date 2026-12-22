"""A 15-sample Soundtracker MOD refuses, when it is set and with save's message, what its files cannot store: samples
past 15, notes naming them, and loop starts past byte 65535 (#351)."""
from __future__ import annotations

import array
import copy
import io
import wave

import pytest

from nodmod import MODSong, Note, Sample, load_song_from_bytes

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


# Notes naming samples 16-31.

def _cells(song: MODSong) -> list[str]:
    return [str(note) for pat in song.patterns for column in pat.data for note in column]


def _cells_refused(song: MODSong, call, match: str) -> None:
    cells, orders = _cells(song), list(song.pattern_seq)
    _refused(song, call, match)
    assert _cells(song) == cells and song.pattern_seq == orders


def _loaded_with_20(tmp_path) -> tuple[MODSong, bytes]:
    """A 15-sample file whose cell at row 5, channel 2 names sample 20 (bit 4 of its first byte), and its bytes."""
    data = bytearray(_soundtracker(tmp_path).to_bytes())
    data[600 + 5 * 16 + 2 * 4:600 + 5 * 16 + 3 * 4] = bytes([0x11, 0xAC, 0x40, 0x00])
    song = load_song_from_bytes(bytes(data), filename='loaded.mod')
    assert isinstance(song, MODSong) and song.n_sample_slots == 15
    return song, bytes(data)


def test_notes_past_15_are_refused(tmp_path) -> None:
    song = _soundtracker(tmp_path)
    for idx in (16, 20, 31):
        _cells_refused(song, lambda: song.set_note(0, 1, 3, idx, 'C-5', 'C20'), PAST_15.format(idx))
        _cells_refused(song, lambda: song.set_note_rc(0, 3, 1, idx, 'C-5'), PAST_15.format(idx))
    _cells_refused(song, lambda: song.set_note(0, 1, 3, 32, 'C-5'), r"^Invalid sample number 32 \(expected 1-15, or 0")
    song.set_note(0, 1, 3, 15, 'C-5')
    assert load_song_from_bytes(song.to_bytes()).get_note(0, 3, 1).instrument_idx == 15
    song.convert_to_31_samples()
    song.set_note(0, 1, 3, 31, 'C-5')
    assert load_song_from_bytes(song.to_bytes()).get_note(0, 3, 1).instrument_idx == 31


def test_the_limit_follows_the_song(tmp_path) -> None:
    """A copy keeps it; loading a 31-sample module into the same object lifts it, and a 15-sample one sets it."""
    stk = _soundtracker(tmp_path)
    copied = stk.copy()
    _cells_refused(copied, lambda: copied.set_note(0, 1, 3, 20, 'C-5'), PAST_15.format(20))
    stored, song = stk.to_bytes(), MODSong()
    song.set_note(0, 1, 3, 20, 'C-5')
    song.load(io.BytesIO(stored), filename='a.mod')
    _cells_refused(song, lambda: song.set_note(0, 1, 3, 20, 'C-5'), PAST_15.format(20))
    song.load(io.BytesIO(MODSong().to_bytes()))
    song.set_note(0, 1, 3, 20, 'C-5')
    assert song.to_bytes()


def test_copied_patterns_naming_samples_past_15_are_refused(tmp_path) -> None:
    song, source = _soundtracker(tmp_path), MODSong()
    source.set_note(0, 1, 3, 20, 'C-5')
    source.set_note(0, 2, 60, 17, '')
    for src in (source, load_song_from_bytes(source.to_bytes())):
        _cells_refused(song, lambda: song.copy_pattern_from(src, 0), PAST_15.format('17, 20'))
    loaded, _ = _loaded_with_20(tmp_path)        # a cell another 15-sample song was loaded with
    _cells_refused(song, lambda: song.copy_pattern_from(loaded, 0), PAST_15.format(20))
    for row, channel in ((3, 1), (60, 2)):
        source.clear_note(0, channel, row)
    source.set_note(0, 1, 3, 15, 'C-5')
    copied = song.copy_pattern_from(source, 0)
    assert load_song_from_bytes(song.to_bytes()).patterns[copied].data[1][3].instrument_idx == 15


def test_copied_rows_and_channels_naming_samples_past_15_are_refused(tmp_path) -> None:
    """Cells given such a number directly, which save refuses, are not spread."""
    song = _soundtracker(tmp_path)
    song.patterns[0].data[1][3] = Note(20, 'C-5', '')
    cells = _cells(song)
    for call in (lambda: song.copy_row(0, 3, 0, 9), lambda: song.copy_channel_data(0, 1, 0, 3),
                 lambda: song.copy_pattern_from(song, 0), song.to_bytes):
        with pytest.raises(ValueError, match=PAST_15.format(20)):
            call()
        assert _cells(song) == cells and len(song.patterns) == 2
    song.copy_row(0, 4, 0, 9)                    # (the other rows and channels can be copied)
    song.copy_channel_data(0, 0, 0, 3)


def test_loaded_cells_past_15_stay(tmp_path) -> None:
    song, data = _loaded_with_20(tmp_path)
    assert song.to_bytes() == data               # untouched
    assert song.get_note(0, 5, 2).instrument_idx == 20 and song.to_bytes() == data
    _cells_refused(song, lambda: song.set_note(0, 1, 3, 20, 'C-5'), PAST_15.format(20))     # new notes are refused
    song.copy_row(0, 5, 0, 9)
    song.copy_channel_data(0, 2, 0, 3)
    song.swap_channels(1, 2)
    song.shift_pattern(0, 1)
    song.copy_pattern_from(song, 0)
    song.duplicate_pattern(0)
    for kept in (song, song.copy()):
        back = load_song_from_bytes(kept.to_bytes(), filename='back.mod')
        assert isinstance(back, MODSong) and back.n_sample_slots == 15 and _cells(back) == _cells(song)
        for pat in (back.patterns[0], back.patterns[2], back.patterns[3]):
            assert [(row, ch) for row in range(64) for ch in range(4)
                    if pat.data[ch][row].instrument_idx == 20] == [(6, 1), (6, 3), (10, 1), (10, 3)]
    song.patterns[0].data[0][0].instrument_idx = 21      # not one the file had
    with pytest.raises(ValueError, match=PAST_15.format(21)):
        song.to_bytes()


def test_loaded_cells_past_15_are_renumbered_with_the_samples(tmp_path) -> None:
    song, _ = _loaded_with_20(tmp_path)
    for idx in range(1, 16):
        song.set_sample_pcm(idx, array.array('b', [1, 2, 3, 4]))
        song.set_note(0, 3, idx, idx, 'C-5')
    assert song.remove_unused_samples()[20] == 16
    back = load_song_from_bytes(song.to_bytes(), filename='back.mod')
    assert back.get_note(0, 5, 2).instrument_idx == 16
