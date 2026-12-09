"""STM, STX and 669 share S3M's cells and samples without being S3MSongs (#142)."""
from __future__ import annotations

import pytest

from nodmod import Composer669Song, S3MSong, STMSong, STXSong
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


@pytest.mark.parametrize("cls", [STMSong, STXSong, Composer669Song])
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
    song = STMSong()
    with pytest.raises(ValueError, match="STM supports up to 256 orders"):
        song.set_sequence([0] * 257)
