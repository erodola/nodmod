"""Sample data loaded from XM, compressed IT and PTM files is decoded when first read (#82, #199)."""
from __future__ import annotations

import array
import copy
import os
import pickle

from nodmod import PTMSong, load_song, load_song_from_bytes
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


def test_ptm_samples_decode_on_first_read(tmp_dir: str) -> None:
    """#199: PolyTracker sample data (8- and 16-bit) is decoded when first read; an untouched save keeps it."""
    song = PTMSong()
    narrow = song.load_sample_from_raw(bytes(range(0, 256, 3)), 1)
    wide = song.load_sample_from_raw(array.array('h', range(-30000, 30000, 997)).tobytes(), 2)
    song.set_note(0, 0, 0, narrow, 'C-4')
    song.set_note(0, 1, 0, wide, 'C-4')
    data = song.to_bytes()
    loaded = load_song_from_bytes(data)
    samples = [loaded.samples[narrow - 1], loaded.samples[wide - 1]]
    assert_true(all('_pending' in vars(smp) for smp in samples), "load leaves sample data undecoded")
    loaded.get_song_duration()
    loaded.get_used_samples()
    lengths = [smp.length for smp in samples]
    assert_true(loaded.to_bytes() == data, "an untouched save keeps the bytes")
    assert_true(all('_pending' in vars(smp) for smp in samples), "scans and saves do not decode")
    assert_true(lengths == [len(song.samples[narrow - 1].waveform), len(song.samples[wide - 1].waveform)], "lengths")
    assert_true(loaded.diff(song) == [] and loaded.to_bytes() == data, "decoded: the same data, saved the same")
    assert_true(samples[1].waveform.typecode == 'h' and samples[1].waveform == song.samples[wide - 1].waveform, "16-bit")
    samples[0].waveform = samples[0].waveform[:10]
    out = os.path.join(tmp_dir, "lazy.ptm")
    loaded.save(out)
    back = load_song(out)
    assert_true(len(back.samples[narrow - 1].waveform) == 10, "edited sample saved")
    assert_true(back.samples[wide - 1].waveform == song.samples[wide - 1].waveform, "other samples saved")


def test_xm_untouched_save_keeps_samples_undecoded() -> None:
    """#200: an XM sample loaded whole is saved from its stored delta bytes, without decoding it."""
    from nodmod import XMSong
    song = XMSong()
    for raw, width in ((bytes(range(0, 256, 3)), 1), (array.array('h', range(-32000, 32000, 611)).tobytes(), 2)):
        song.load_sample_from_raw(song.new_instrument(), raw, width)
    song.set_note(0, 0, 0, 1, 'C-5')
    data = song.to_bytes()
    loaded = load_song_from_bytes(data)
    samples = [smp for inst in loaded.instruments for smp in inst.samples]
    assert_true(len(samples) == 2 and all('_pending' in vars(smp) for smp in samples), "loaded undecoded")
    assert_true(loaded.to_bytes() == data, "the same bytes")
    assert_true(all('_pending' in vars(smp) for smp in samples), "still undecoded after saving")
    for smp in samples:
        smp.waveform               # noqa: B018  (decoded: saved by encoding it again)
    assert_true(loaded.to_bytes() == data, "decoded data encodes to the same bytes")


def test_xm_delta_encoding_matches_the_reference() -> None:
    from nodmod import XMSong
    values = [0, 5, -3, 127, -128, 64, -1, 300, -300, 70000, -70000, 32767, -32768, 1]

    def reference(wave, is_16bit):
        out, old = bytearray(), 0
        for val in wave:
            delta = (val - old) & (0xFFFF if is_16bit else 0xFF)
            out += delta.to_bytes(2 if is_16bit else 1, 'little')
            old = val
        return bytes(out)
    for is_16bit in (False, True):
        for wave in (values, values[:1], []):
            assert XMSong._encode_delta_samples(wave, is_16bit) == reference(wave, is_16bit)
