"""Limits checked when a value is given, and fields that follow the edits saving depends on (#115)."""
from __future__ import annotations

import os
import wave
from pathlib import Path

import pytest

from nodmod import Composer669Song, EnvelopePoint, FARSong, MODSong, PTMSong, S3MSong, STMSong, STXSong, ULTSong, load_song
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


@pytest.mark.parametrize('cls', [STMSong, Composer669Song, S3MSong, PTMSong, FARSong, ULTSong])
def test_sample_filename_only_where_stored(tmp_path: Path, cls) -> None:
    wav = tmp_path / "kick.wav"
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8363)
        w.writeframes(bytes([128, 200, 60, 128] * 20))
    song = cls()
    idx = song.load_sample(str(wav))
    expected = 'kick.wav' if cls in (S3MSong, PTMSong, ULTSong) else ''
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



# #161: every call that adds an order or a pattern checks the format's limits; 8-bit
# formats refuse 16-bit samples; per-format rules are checked on edit; bools are not ints.

from nodmod import AMSSong, DBMSong, DIGISong, IMFSong, MDLSong, MEDSong, MPTMSong, MTMSong, OKTSong, SFXSong, STPSong, XMSong  # noqa: E402

_ORDER_LIMITS = [(MODSong, 128), (MTMSong, 128), (DIGISong, 128), (OKTSong, 128), (SFXSong, 128), (STPSong, 128), (STMSong, 128),
                 (STXSong, 128), (Composer669Song, 128), (S3MSong, 256), (PTMSong, 256), (FARSong, 255), (ULTSong, 256),
                 (XMSong, 256), (IMFSong, 256), (MPTMSong, 4000), (DBMSong, 1024), (MDLSong, 255),
                 (AMSSong, 65535), (MEDSong, 256)]
_ADDERS = {
    'add_pattern': lambda song, cls: song.add_pattern(),
    'add_to_sequence': lambda song, cls: song.add_to_sequence(0),
    'insert_pattern': lambda song, cls: song.insert_pattern(0),
    'duplicate_pattern': lambda song, cls: song.duplicate_pattern(0),
    'copy_pattern_from': lambda song, cls: song.copy_pattern_from(cls(), 0),
}


@pytest.mark.parametrize("op", sorted(_ADDERS))
@pytest.mark.parametrize("cls, limit", _ORDER_LIMITS, ids=lambda v: getattr(v, '__name__', str(v)))
def test_no_call_adds_an_order_past_the_limit(cls, limit, op) -> None:
    song = cls()
    if not song.pattern_seq:
        song.add_pattern()
    song.set_sequence([0] * limit)
    with pytest.raises(ValueError, match=f"supports up to {limit} orders"):
        _ADDERS[op](song, cls)
    assert len(song.pattern_seq) == limit
    with pytest.raises(ValueError, match=f"supports up to {limit} orders"):
        song.set_sequence([0] * (limit + 1))


@pytest.mark.parametrize("cls, limit", [(STMSong, 64), (MODSong, 128), (Composer669Song, 128), (PTMSong, 128),
                                         (FARSong, 254), (ULTSong, 254), (IMFSong, 255),
                                         (MPTMSong, 4000), (DBMSong, 1024), (MDLSong, 255), (AMSSong, 1024),
                                         (MEDSong, 256)],
                         ids=lambda v: getattr(v, '__name__', str(v)))
def test_no_call_adds_a_pattern_past_the_limit(cls, limit) -> None:
    song = cls()
    while len(song.patterns) < limit:
        song.add_pattern()
        song.set_sequence([0])
    for op in ('add_pattern', 'insert_pattern', 'duplicate_pattern', 'copy_pattern_from'):
        with pytest.raises(ValueError, match=f"at most {limit} patterns"):
            _ADDERS[op](song, cls)
    assert len(song.patterns) == limit


@pytest.mark.parametrize("cls", [STMSong, STXSong])
def test_8bit_formats_refuse_16bit_raw(cls) -> None:
    with pytest.raises(ValueError, match="8-bit"):
        cls().load_sample_from_raw(bytes(20), 2)


@pytest.mark.parametrize("cls", [STMSong, STXSong, Composer669Song])
def test_8bit_formats_refuse_a_16bit_replacement(cls) -> None:
    src = S3MSong()
    i = src.load_sample_from_raw(bytes(20), 2)
    song = cls()
    j = song.load_sample_from_raw([0.5] * 10, 1)
    with pytest.raises(ValueError, match="8-bit"):
        song.replace_sample(j, src.get_sample(i))
    assert not song.get_sample(j).is_16bit and len(song.get_sample(j).waveform) == 10


def test_669_replacement_keeps_669_rate() -> None:
    src = S3MSong()
    i = src.load_sample_from_raw(bytes(20), 1, c2spd=22050)
    song = Composer669Song()
    j = song.load_sample_from_raw(bytes(4), 1)
    song.replace_sample(j, src.get_sample(i))
    assert song.get_sample(j).c2spd == 8363


def _wav(path: Path, rate: int, n: int = 200) -> Path:
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(rate)
        w.writeframes(bytes(128 + (i % 50) for i in range(n)))
    return path


def test_stm_rate_and_name_limits(tmp_path: Path) -> None:
    song = STMSong()
    i = song.load_sample_from_raw(bytes(20), 1)
    with pytest.raises(ValueError, match="1-65535"):
        song.set_sample_rate(i, 70000)
    with pytest.raises(ValueError, match="1-65535"):
        song.load_sample_from_raw(bytes(20), 1, c2spd=70000)
    with pytest.raises(ValueError, match="12 characters"):
        song.set_sample_name(i, 'x' * 13)
    with pytest.raises(ValueError, match="12 characters"):
        song.load_sample(_wav(tmp_path / "a.wav", 8000), name='x' * 13)
    j = song.load_sample(_wav(tmp_path / "a_very_long_sample_name.wav", 96000))
    smp = song.get_sample(j)
    assert (smp.name, smp.c2spd) == ('a_very_long_', 65535)    # resampled to the highest rate STM stores
    song.save(str(tmp_path / "x.stm"))
    assert song.diff(load_song(str(tmp_path / "x.stm"))) == []


def test_stx_keeps_s3m_sample_limits() -> None:
    song = STXSong()
    i = song.load_sample_from_raw(bytes(20), 1, c2spd=96000, name='x' * 28)
    assert song.get_sample(i).c2spd == 96000


def test_format_rules_checked_on_edit() -> None:
    with pytest.raises(ValueError, match="D#8 only with samples 1-32"):
        Composer669Song().set_note(0, 0, 0, 33, 'D#8')
    Composer669Song().set_note(0, 0, 0, 32, 'D#8')
    okt = OKTSong()
    i, _ = okt.load_sample_from_raw(bytes(20), 1)
    for start, length in ((1, 4), (2, 3)):
        with pytest.raises(ValueError, match="whole words"):
            okt.set_sample_loop(i, start, length)
    okt.set_sample_loop(i, 2, 4)
    short = MTMSong()
    short.set_rows_per_pattern(32)
    song = MTMSong()
    with pytest.raises(ValueError, match="32 rows; MTM patterns all have 64"):
        song.copy_pattern_from(short, 0)
    song.set_rows_per_pattern(32)
    assert song.copy_pattern_from(short, 0) == 1


def test_bools_are_not_indices() -> None:
    for song in (MODSong(), XMSong()):
        with pytest.raises(TypeError, match="bool"):
            song.set_restart_position(True)
    mod = MODSong()
    mod.load_sample_from_raw(bytes(20), 1)
    with pytest.raises(TypeError, match="True"):
        mod.get_sample(True)


# #157: sample flags follow new samples, only where the file stores them; add_channel invalidates caches.

import array  # noqa: E402

from nodmod import ITSong  # noqa: E402


def _wav16(path: Path) -> Path:
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(array.array('h', range(-4000, 4000, 40)).tobytes())
    return path


def _reloads_unchanged(song, tmp_path: Path) -> None:
    path = tmp_path / f"x.{song.file_extension}"
    song.save(str(path))
    assert song.diff(load_song(str(path))) == []


def test_s3m_16bit_samples_reload_unchanged(tmp_path: Path) -> None:
    raw = S3MSong()
    raw.load_sample_from_raw([0.0, 0.5, -0.5, 0.25] * 8, sample_width=2)
    assert raw.get_sample(1).flags == 0x04
    _reloads_unchanged(raw, tmp_path)
    wav = S3MSong()
    wav.load_sample(_wav16(tmp_path / "a.wav"))
    _reloads_unchanged(wav, tmp_path)
    copied = S3MSong()
    copied.copy_sample_from(raw, 1)
    _reloads_unchanged(copied, tmp_path)


@pytest.mark.parametrize("cls", [STMSong, STXSong, Composer669Song])
def test_8bit_formats_reload_wav_and_loops_unchanged(cls, tmp_path: Path) -> None:
    song = cls()
    i = song.load_sample(_wav16(tmp_path / "a.wav"))
    assert not song.get_sample(i).is_16bit
    j = song.load_sample_from_raw([0.0, 0.5] * 20, 1)
    song.set_sample_loop(j, 4, 20)
    _reloads_unchanged(song, tmp_path)


@pytest.mark.parametrize("cls", [S3MSong, XMSong, ITSong])
def test_add_channel_invalidates_instrument_memory(cls) -> None:
    song = cls()
    version = song._memory_version
    song.add_channel()
    assert song._memory_version > version



# v1.1.8 audit (#169) ---------------------------------------------------------------


@pytest.mark.parametrize("cls, limit", [(SFXSong, 256), (OKTSong, 254), (S3MSong, 254), (XMSong, 256), (DIGISong, 256)],
                         ids=lambda v: getattr(v, '__name__', str(v)))
def test_new_patterns_get_numbers_orders_can_name(cls, limit) -> None:
    """The new pattern's number counts, not how many patterns the file would store."""
    song = cls()
    while len(song.patterns) < limit:
        song.add_pattern()
        song.set_sequence([0])                 # SFX stores only the named patterns; they still count
    with pytest.raises(ValueError, match=f"at most {limit} patterns"):
        song.add_pattern()


def test_placeholders_count_toward_the_limit() -> None:
    song = DIGISong()
    while len(song.patterns) < 256:
        song.add_pattern()
        song.set_sequence([0])
    for pat in song.patterns[1:]:
        pat._unstored = True                   # as a file whose orders name patterns it does not store
    song.set_sequence([0])
    with pytest.raises(ValueError, match="at most 256 patterns"):
        song.add_pattern()


@pytest.mark.parametrize("cls", [STMSong, STXSong])
def test_resize_checks_the_position(cls) -> None:
    for idx in (-1, 99):
        with pytest.raises(IndexError):
            cls().resize_pattern(idx, 64)


def test_bools_are_not_it_or_xm_indices() -> None:
    it = ITSong()
    it.load_sample_from_raw(bytes(100), 1)
    xm = XMSong()
    xm.new_instrument()
    mod = MODSong()
    mod.add_pattern()
    for call, error in ((lambda: it.get_sample(True), TypeError), (lambda: xm.get_instrument(True), TypeError),
                        (lambda: mod.set_sequence([True]), ValueError)):
        with pytest.raises(error):
            call()


def test_669_transpose_keeps_d_sharp_8_for_samples_1_to_32(tmp_dir: str) -> None:
    song = Composer669Song()
    song.load_sample_from_raw(bytes(100), 1, sample_idx=33)
    song.set_note(0, 0, 0, 33, 'D-8')
    with pytest.raises(ValueError, match="D-8"):
        song.transpose(1)
    song.transpose(1, out_of_range='clamp')
    assert song.get_note(0, 0, 0).period == 'D-8'
    song.save(os.path.join(tmp_dir, 'ok.669'))


def test_it_load_sample_checks_the_name(tmp_dir: str) -> None:
    path = os.path.join(tmp_dir, 'a.wav')
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(bytes(100))
    with pytest.raises(ValueError, match="25 characters"):
        ITSong().load_sample(path, name='x' * 26)
