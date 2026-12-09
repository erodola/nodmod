"""Sample data loaded from XM and compressed IT files is decoded when first read (#82)."""
from __future__ import annotations

import copy
import os
import pickle

from nodmod import load_song
from .test_helpers import assert_true

MUSIC = os.path.join(os.path.dirname(__file__), '..', 'music')


def test_xm_samples_decode_on_first_read(tmp_dir: str) -> None:
    path = os.path.join(MUSIC, "catch_22.xm")
    eager = {(i, s): list(smp.waveform) for i, inst in enumerate(load_song(path).instruments)
             for s, smp in enumerate(inst.samples)}
    song = load_song(path)
    samples = [smp for inst in song.instruments for smp in inst.samples]
    pending = [smp for smp in samples if '_pending' in vars(smp)]
    assert_true(pending, "load leaves sample data undecoded")
    # Lengths, views and scans do not decode.
    lengths = [smp.length for smp in samples]
    song.view()
    song.get_used_samples()
    song.get_song_duration()
    views = list(song.iter_samples())                          # #94: it decoded every sample
    assert_true(all('_pending' in vars(smp) for smp in pending), "still undecoded")
    assert_true(lengths == [len(smp.waveform) for smp in samples], "lengths match the decoded data")
    assert_true([v.length for v in views] == lengths, "iter_samples() reports the decoded lengths")
    # Copies and pickles decode to the same data; diff sees no difference.
    song = load_song(path)
    for other in (copy.deepcopy(song), song.copy(), pickle.loads(pickle.dumps(song))):
        assert_true(song.diff(other) == [], "no differences")
        got = {(i, s): list(smp.waveform) for i, inst in enumerate(other.instruments) for s, smp in enumerate(inst.samples)}
        assert_true(got == eager, "same data")
    # Writing over undecoded data, and saving, work as before.
    song.instruments[0].samples[0].waveform = song.instruments[0].samples[0].waveform[:10]
    out = os.path.join(tmp_dir, "lazy.xm")
    song.save(out)
    back = load_song(out)
    assert_true(len(back.instruments[0].samples[0].waveform) == 10, "edited sample saved")
    assert_true(list(back.instruments[1].samples[0].waveform) == eager[(1, 0)], "other samples saved")
