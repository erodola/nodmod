"""Views pickled by earlier versions unpickle whole; XM and PTM sample encoders guard their inputs (#255)."""
from __future__ import annotations

import array
import copyreg
import io
import pickle

import pytest

import nodmod
from nodmod import CellView, EffectView, SampleView
from nodmod.xmsong import XMSong
from .test_save_stability import _generated


class _DictStatePickler(pickle.Pickler):
    """Pickles a view as nodmod 1.2.1 and earlier did, its ``__dict__``: here a dict given by the test."""

    def __init__(self, file, view, state) -> None:
        super().__init__(file, 2)
        self.view, self.state = view, state

    def reducer_override(self, obj):
        if obj is self.view:
            return copyreg.__newobj__, (type(obj),), self.state
        return NotImplemented


def _pickled_as_dict(view, state: dict) -> bytes:
    buffer = io.BytesIO()
    _DictStatePickler(buffer, view, state).dump(view)
    return buffer.getvalue()


_OLD_STATES = [   # views of earlier versions: without fields added since, and with a name that is none
    (CellView(0, 1, 2, 3, 4, "C-5", "A01"),
     {"sequence_idx": 0, "pattern_idx": 1, "row": 2, "channel": 3, "instrument_idx": 4, "period": "C-5",
      "effect": "A01", "vol_cmd": None, "vol_val": None, "volume": None, "effect2": None}),
    (CellView(0, 1, 2, 3, 4, "C-5", "A01", volume=9),
     {"sequence_idx": 0, "pattern_idx": 1, "row": 2, "channel": 3, "instrument_idx": 4, "period": "C-5",
      "effect": "A01", "volume": 9, "old_name": 5}),
    (EffectView(0, 1, 2, 3, "A01", "A", 1, 0, 1, None, "speed", 1),
     {"sequence_idx": 0, "pattern_idx": 1, "row": 2, "channel": 3, "raw": "A01", "command": "A", "arg": 1,
      "x": 0, "y": 1, "extended_cmd": None, "name": "speed", "value": 1}),
    (SampleView(1, "kick", 100, 0, 64, 0, 0),
     {"sample_idx": 1, "name": "kick", "length": 100, "finetune": 0, "volume": 64, "loop_start": 0,
      "loop_length": 0, "extra": "dropped"}),
]


@pytest.mark.parametrize(("view", "state"), _OLD_STATES)
def test_views_pickled_as_dicts_by_earlier_versions_load_whole(view, state) -> None:
    loaded = pickle.loads(_pickled_as_dict(view, state))
    assert type(loaded) is type(view)
    assert loaded == view and hash(loaded) == hash(view) and repr(loaded) == repr(view)
    assert not hasattr(loaded, "old_name") and not hasattr(loaded, "extra")
    assert pickle.loads(pickle.dumps(loaded)) == view


def test_xm_delta_encoding_reads_an_iterator_once() -> None:
    values = [0, 5, -3, 127, -128, 64]
    for is_16bit in (False, True):
        expected = XMSong._encode_delta_samples(values, is_16bit)
        assert XMSong._encode_delta_samples(iter(values), is_16bit) == expected
        assert XMSong._encode_delta_samples((v for v in values), is_16bit) == expected
        assert XMSong._encode_delta_samples(array.array("h", values), is_16bit) == expected


def test_ptm_save_decodes_sample_data_pending_from_another_decoder() -> None:
    """A PTM sample's pending data is taken as the PTM loader's only when the PTM decoder stores it."""
    song = _generated(nodmod.PTMSong)
    pcm = array.array("b", [0, 10, 20, -30, 40, -50] * 50)
    smp = song.get_sample(1)
    reference = song.copy()
    reference.get_sample(1).waveform = array.array("b", pcm)
    smp._pending = (lambda: [array.array("b", pcm)], (), len(pcm))   # not ptmsong._decode_sample
    assert song.to_bytes() == reference.to_bytes()
    assert list(nodmod.load_song_from_bytes(song.to_bytes()).get_sample(1).waveform) == list(pcm)
