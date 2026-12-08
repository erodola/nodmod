"""Limits checked when a value is given, and fields that follow the edits saving depends on (#115)."""
from __future__ import annotations

import wave
from pathlib import Path

import pytest

from nodmod import Composer669Song, EnvelopePoint, MODSong, S3MSong, STMSong, STXSong, load_song
from .test_helpers import assert_true


def test_sample_length_refused_when_given() -> None:
    stm = STMSong()
    stm.load_sample_from_raw([0.5, -0.5] * 10, 1)
    with pytest.raises(ValueError, match="65535"):
        stm.set_sample_pcm(1, bytes(70000), sample_width=1)
    with pytest.raises(ValueError, match="65535"):
        stm.load_sample_from_raw(bytes(70000), 1)
    assert_true(len(stm.samples[0].waveform) == 20, "the sample is unchanged")

    mod = MODSong()
    mod.load_sample_from_raw([0.5, -0.5] * 10, sample_idx=1)
    with pytest.raises(ValueError, match="131070"):
        mod.set_sample_pcm(1, bytes(140000), sample_width=1)
    with pytest.raises(ValueError, match="131070"):
        mod.load_sample_from_raw([0.0] * 140000, sample_idx=1)
    assert_true(len(mod.samples[0].waveform) == 20, "the sample is unchanged")

    stx = STXSong()                                # S3M's 32-bit lengths
    stx.load_sample_from_raw(bytes(70000), 1)
    assert_true(len(stx.samples[0].waveform) == 70000, "STX takes it")


def test_mod_cell_sample_bits_as_openmpt_reads_them(tmp_path: Path) -> None:
    song = MODSong()
    song.load_sample_from_raw([0.5, -0.5] * 10, sample_idx=5)
    song.set_note(0, 0, 0, 5, 'C-4')
    path = tmp_path / "a.mod"
    song.save(str(path))
    data = bytearray(path.read_bytes())
    data[1084] |= 0xE0                             # bits no tracker reads, set in a damaged file
    path.write_bytes(bytes(data))
    back = load_song(str(path))
    assert_true(back.get_note_raw(0, 0, 0).instrument_idx == 5, "sample 5, as in OpenMPT")
    assert_true(any("top bits" in w for w in back.load_warnings), back.load_warnings)
    again = tmp_path / "b.mod"
    back.save(str(again))                          # used to fail: "Invalid sample number 229"
    assert_true(load_song(str(again)).get_note_raw(0, 0, 0).instrument_idx == 5, "saved")


def test_numpy_scalars_and_dtypes() -> None:
    np = pytest.importorskip("numpy")
    song = S3MSong()
    song.load_sample_from_raw([0.5] * 4, 1)
    song.set_sample_pcm(1, [np.int8(1), np.int8(-1)])             # normalized values, like ints
    assert_true(list(song.samples[0].waveform) == [127, -128], "no overflow in int8 arithmetic")
    smp = song.samples[0]
    assert_true(smp.to_numpy(dtype=np.float16).dtype == np.float16, "the dtype asked for")
    with pytest.raises(ValueError, match="normalized=False"):
        smp.to_numpy(dtype=np.int8)
    assert_true(smp.to_numpy(normalized=False, dtype=np.int16).tolist() == [127, -128], "integers")


@pytest.mark.parametrize('cls', [S3MSong, STXSong])
def test_s3m_flags_follow_the_loop(tmp_path: Path, cls) -> None:
    song = cls()
    song.load_sample_from_raw([0.5, -0.5] * 100, 1)
    if cls is STXSong:
        song.add_pattern()
    song.set_sample_loop(1, 10, 100)
    assert_true(song.samples[0].flags & 0x01, "loop bit set")
    song.set_sample_pcm(1, [0.25] * 8)                              # the loop no longer fits
    assert_true(song.samples[0].repeat_len == 0 and not song.samples[0].flags & 0x01, "loop bit cleared")
    path = tmp_path / f"a.{song.file_extension}"
    song.save(str(path))
    assert_true(load_song(str(path)).diff(song) == [], "nothing stale after a reload")


@pytest.mark.parametrize('cls', [STMSong, Composer669Song, S3MSong])
def test_sample_filename_only_where_stored(tmp_path: Path, cls) -> None:
    wav = tmp_path / "kick.wav"
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8363)
        w.writeframes(bytes([128, 200, 60, 128] * 20))
    song = cls()
    idx = song.load_sample(str(wav))
    expected = 'kick.wav' if cls is S3MSong else ''
    assert_true(song.samples[idx - 1].filename == expected, f"filename {song.samples[idx - 1].filename!r}")
    if cls is not S3MSong:
        path = tmp_path / f"a.{song.file_extension}"
        song.save(str(path))
        assert_true(load_song(str(path)).diff(song) == [], "nothing stale after a reload")


def test_mod_format_tag_follows_channels(tmp_path: Path) -> None:
    song = MODSong()
    song.add_channel(2)
    assert_true(song._magic == '6CHN', "saved as 6CHN, so diff's format_tag says so too")
    path = tmp_path / "a.mod"
    song.save(str(path))
    back = load_song(str(path))
    assert_true(back.diff(song) == [], f"nothing stale: {back.diff(song)}")
    back.remove_channel(0)
    back.remove_channel(0)
    assert_true(back._magic == 'M.K.', "back to M.K.")


def test_envelope_point_repr() -> None:
    assert_true(repr(EnvelopePoint(3, 40)) == "EnvelopePoint(frame=3, value=40)", "readable in diffs")

