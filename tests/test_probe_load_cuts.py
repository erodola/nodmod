"""The probe and the load agree on cut-short AMS and 15-sample Soundtracker modules (#306)."""
from __future__ import annotations

import io
import os

import pytest

import nodmod


def _loads(cls, data: bytes) -> bool:
    try:
        cls().load(io.BytesIO(data))
    except NotImplementedError:
        return False
    return True


def _stk(tmp_path, long_samples: bool) -> bytes:
    from .test_mod_soundtracker import _stk_file
    data = bytearray(_stk_file(os.path.join(str(tmp_path), 'stk.mod'), {}))
    if long_samples:                         # samples of 74,000 bytes each, which the file does not hold
        for i in range(2):
            data[20 + 30 * i + 22:20 + 30 * i + 24] = (37000).to_bytes(2, 'big')
    return bytes(data)


def test_soundtracker_module_too_short_for_its_samples_is_refused_by_the_probe(tmp_path) -> None:
    data = _stk(tmp_path, long_samples=True)
    # Before: the probe accepted it, and the load refused it.
    probed = nodmod.probe_bytes(data, filename='stk.mod')
    assert not probed.supported
    assert probed.errors == ("Not a supported MOD file: too short for the Soundtracker module its header "
                             "describes.",)
    assert not _loads(nodmod.MODSong, data)


@pytest.mark.parametrize('long_samples', [False, True])
def test_soundtracker_module_cut_anywhere_is_probed_as_it_loads(tmp_path, long_samples: bool) -> None:
    data = _stk(tmp_path, long_samples)
    for n in range(600, len(data) + 1, 37):
        probed = nodmod.probe_bytes(data[:n], filename='stk.mod')
        if probed.detected_format == 'mod':
            assert probed.supported is _loads(nodmod.MODSong, data[:n]), n


def test_ams_header_cut_short_is_refused_by_the_load_the_probe_runs() -> None:
    song = nodmod.AMSSong()
    for _ in range(3):
        song.add_pattern()
    song.set_sequence([0, 1, 2, 3, 0, 1])
    data = song.to_bytes()
    for n in range(8, len(data)):
        probed = nodmod.probe_bytes(data[:n], filename='x.ams')
        direct = nodmod.AMSSong()
        try:
            direct._load_data(data[:n])          # (what the probe and load_song run)
            loaded = True
        except (NotImplementedError, IndexError, ValueError):    # (load() raises NotImplementedError for both)
            loaded = False
        # Before: the header check refused cuts the loading code took (82 to 89 bytes here, inside its tables).
        assert probed.supported is loaded is _loads(nodmod.AMSSong, data[:n]), n
