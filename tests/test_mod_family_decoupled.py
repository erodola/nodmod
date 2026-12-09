"""MTM, DIGI and OKT share MOD's ProTracker-style code without being MODSongs (#141)."""
from __future__ import annotations

import array

import pytest

from nodmod import DIGISong, MODSong, MTMSong, OKTSong
from nodmod.modsong import _ProTrackerSong

# MOD's own: Soundtracker modules, the format tag, the restart byte, raw period
# tables and 8-bit byte helpers.
_MOD_ONLY = ('convert_to_31_samples', 'n_sample_slots', 'soundtracker_version', 'soundtracker_tempo',
             'NTSC_SR', 'PAL_CLOCK', 'PERIOD_TABLE', 'INV_PERIOD_TABLE', 'period_to_note', 'note_to_period',
             'get_sample_pcm_i8', 'set_sample_pcm_i8', 'set_sample_loop_bytes', 'get_sample_from_note',
             'get_effect_from_note', 'get_period_from_note', 'restart_position', 'get_restart_position',
             'set_restart_position')


@pytest.mark.parametrize("cls", [MTMSong, DIGISong, OKTSong])
def test_not_a_modsong_and_without_mods_own_api(cls) -> None:
    song = cls()
    assert not isinstance(song, MODSong) and isinstance(song, _ProTrackerSong)
    assert [name for name in _MOD_ONLY if hasattr(song, name)] == []
    assert song.view().restart_position is None
    assert not hasattr(song, '_magic') and not hasattr(song, '_stk_version')


def test_mod_keeps_its_api() -> None:
    song = MODSong()
    assert all(hasattr(song, name) for name in _MOD_ONLY)
    song.add_channel(2)
    assert song._magic == '6CHN'                           # MOD's format tag follows the channel count


def test_mtm_16bit_pcm_without_a_patched_flag() -> None:
    song = MTMSong()
    song.set_sample_pcm(1, array.array('h', [0, 1000, -1000, 5]))
    smp = song.get_sample(1)
    assert smp.waveform.typecode == 'h' and 'is_16bit' not in vars(smp)
    song.set_sample_pcm(1, [0.5, -0.5])                     # floats keep the sample's own width
    assert smp.waveform.typecode == 'h' and list(smp.waveform) == [16384, -16384]
    with pytest.raises(ValueError, match="8-bit"):
        DIGISong().set_sample_pcm(1, array.array('h', [1, 2]))
