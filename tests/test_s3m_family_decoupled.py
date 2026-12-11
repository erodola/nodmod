"""STM, STX and 669 share S3M's cells and samples without being S3MSongs (#142)."""
from __future__ import annotations

import pytest

from nodmod import Composer669Song, FARSong, PTMSong, S3MSong, STMSong, STXSong, ULTSong
from nodmod.s3msong import _ScreamTrackerSong

# S3M's own: its 32-slot channel table and header fields.
_S3M_ONLY = ('channel_settings', 'raw_channel_slots', 'compact_to_raw_channel', 'raw_to_compact_channel',
             'default_panning', 'sig1', 'song_type', 'tracker_version', 'flags', 'master_volume',
             'default_pan_flag', 'set_default_channel_panning')


@pytest.mark.parametrize("cls, channels", [(STMSong, 4), (STXSong, 4), (Composer669Song, 8)])
def test_not_an_s3msong_and_without_s3ms_own_state(cls, channels) -> None:
    song = cls()
    assert not isinstance(song, S3MSong) and isinstance(song, _ScreamTrackerSong)
    assert [name for name in _S3M_ONLY if hasattr(song, name)] == []
    assert song.n_channels == channels and [p.n_channels for p in song.patterns] == [channels]
    assert not any(name.endswith('_ready') for name in vars(song))
    song.n_channels = channels                               # the fixed count is accepted
    with pytest.raises(NotImplementedError):
        song.n_channels = channels + 1


def test_stx_is_not_an_stm_and_has_no_stm_header() -> None:
    song = STXSong()
    assert not isinstance(song, STMSong)
    assert [n for n in ('dos_eof', 'file_type', 'version_major', 'version_minor', '_header_reserved')
            if hasattr(song, n)] == []
    assert song.sample_type == 1 and song.copy().diff(song) == []


@pytest.mark.parametrize("cls", [STMSong, STXSong, Composer669Song, PTMSong, FARSong, ULTSong])
def test_mute_stays_in_memory(cls) -> None:
    song = cls()
    song.set_channel_enabled(1, False)
    assert not song.is_channel_enabled(1) and song.is_channel_enabled(0)
    song.set_channel_enabled(1, True)
    assert song.is_channel_enabled(1)


def test_s3m_keeps_its_api() -> None:
    song = S3MSong()
    assert all(hasattr(song, name) for name in _S3M_ONLY)
    song.set_default_channel_panning(0, 64)
    assert song.default_panning[song.compact_to_raw_channel[0]] == 0x2F


def test_messages_name_the_format() -> None:
    for cls, name in ((STMSong, 'STM'), (STXSong, 'STX')):
        song = cls()
        song.set_sequence([0] * 128)
        with pytest.raises(ValueError, match=f"{name} supports up to 128 orders"):
            song.set_sequence([0] * 129)
        with pytest.raises(ValueError, match=f"{name} supports up to 128 orders"):
            song.add_to_sequence(0)
    s3m = S3MSong()
    s3m.set_sequence([0] * 256)
    with pytest.raises(ValueError, match="S3M supports up to 256 orders"):
        s3m.set_sequence([0] * 257)


@pytest.mark.parametrize("cls", [S3MSong, STMSong, STXSong, Composer669Song])
def test_diff_skips_the_derived_sample_count(cls) -> None:
    song = cls()
    song.load_sample_from_raw(bytes(range(64)), 1)
    other = song.copy()
    other.remove_sample(1)
    fields = [d.field for d in song.diff(other)]
    assert fields and 'n_actual_samples' not in fields


@pytest.mark.parametrize("cls", [STMSong, STXSong, Composer669Song])
def test_replace_sample_reduces_a_16bit_wav_to_8_bits(cls, tmp_path) -> None:
    import array
    import wave
    wav = tmp_path / "s.wav"
    with wave.open(str(wav), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8363)
        handle.writeframes(array.array('h', [0, 16384, -16384, 32767] * 8).tobytes())
    song = cls()
    song.load_sample_from_raw(bytes(16), 1)
    song.replace_sample(1, str(wav))
    smp = song.get_sample(1)
    assert not smp.is_16bit and smp.waveform.typecode == 'b' and len(smp.waveform) == 32
    song.save(str(tmp_path / f"out.{song.file_extension}"))


def test_stx_messages_say_stx() -> None:
    with pytest.raises(NotImplementedError, match="STX files have 4 channels"):
        STXSong().add_channel()


def test_s3m_flags_follow_pcm_written_into_an_empty_slot() -> None:
    song = S3MSong()
    song.set_sample_pcm(1, [0.0, 0.5, -0.5, 0.25], sample_width=2)
    assert song.get_sample(1).flags & 0x04                  # 16-bit, set on the first write
