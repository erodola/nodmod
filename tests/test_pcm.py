"""Sample data without NumPy (#32): nodmod.pcm conversions and get/set_sample_pcm in every format."""
from __future__ import annotations

import array
import os

import pytest

from nodmod import ITSong, MODSong, S3MSong, XMSong, as_pcm, floats_to_pcm, load_song, pcm_to_floats
from .test_helpers import assert_raises_msg, assert_true

MUSIC = os.path.join(os.path.dirname(__file__), "..", "music")


def test_conversions_are_exact_inverses() -> None:
    for typecode, lo, hi in (('b', -128, 127), ('h', -32768, 32767)):
        ints = array.array(typecode, range(lo, hi + 1, 1 if typecode == 'b' else 7))
        floats = pcm_to_floats(ints)
        assert_true(min(floats) == -1.0 and max(floats) < 1.0, "range")
        assert_true(floats_to_pcm(floats, 1 if typecode == 'b' else 2) == ints, f"round trip {typecode}")
    # Rounding (halves up) and clipping.
    assert_true(list(floats_to_pcm([1.0, -1.0, 2.5, -7, 0.5 / 128, -0.5 / 128, 0.0], 1)) == [127, -128, 127, -128, 1, 0, 0],
                "8-bit")
    assert_true(list(floats_to_pcm([1.0, -1.0], 2)) == [32767, -32768], "16-bit")
    assert_raises_msg(ValueError, "finite number", floats_to_pcm, [float('nan')], 1)
    assert_raises_msg(ValueError, "sample_width", floats_to_pcm, [0.0], 3)


def test_as_pcm_inputs() -> None:
    assert_true(as_pcm(b'\x01\xff', 1) == array.array('b', [1, -1]), "bytes 8-bit")
    assert_true(as_pcm(bytearray(b'\x01\x80'), 2) == array.array('h', [-32767]), "bytes 16-bit little-endian")
    assert_true(as_pcm(memoryview(b'\x05'), 1) == array.array('b', [5]), "memoryview")
    source = array.array('h', [1, 2])
    copy = as_pcm(source)
    assert_true(copy == source and copy is not source, "array copy")
    assert_true(as_pcm(array.array('d', [0.5]), 1) == array.array('b', [64]), "float array")
    assert_true(as_pcm((0.5, -0.5), 2) == array.array('h', [16384, -16384]), "tuple of floats")
    assert_raises_msg(ValueError, "need a sample_width", as_pcm, b'\x00')
    assert_raises_msg(ValueError, "need a sample_width", as_pcm, [0.0])
    assert_raises_msg(ValueError, "whole number", as_pcm, b'\x00\x00\x00', 2)
    assert_raises_msg(ValueError, "not 8-bit", as_pcm, array.array('h', [0]), 1)
    assert_raises_msg(TypeError, "Unsupported", as_pcm, "abc", 1)
    assert_raises_msg(TypeError, "Unsupported", as_pcm, array.array('i', [0]), 1)
    assert_raises_msg(TypeError, "Unsupported", as_pcm, 5, 1)


def _new_sample(song):
    """A song with one 8-bit sample of 100 values looped at 20-80; returns the sample arguments."""
    pcm = array.array('b', [(i % 50) - 25 for i in range(100)])
    if isinstance(song, MODSong):
        song.set_sample_pcm_i8(1, pcm)
        song.set_sample_loop(1, 20, 60)
        return (1,)
    if isinstance(song, XMSong):
        inst = song.new_instrument("i")
        smp = song.load_sample_from_raw(inst, pcm.tobytes(), 1)
        sample = song.get_sample(inst, smp)
        args = (inst, smp)
    elif isinstance(song, S3MSong):
        args = (song.load_sample_from_raw(pcm.tobytes(), 1),)
        sample = song.get_sample(*args)
    else:
        args = (song.load_sample_from_raw(pcm.tobytes(), 1),)
        sample = song.get_sample(*args)
    sample.repeat_point, sample.repeat_len = 20, 60
    if hasattr(sample, 'loop_type'):
        sample.loop_type = 1
    return args


@pytest.mark.parametrize("cls", [MODSong, XMSong, S3MSong, ITSong])
def test_get_and_set_sample_pcm(cls, tmp_dir: str) -> None:
    song = cls()
    args = _new_sample(song)
    data = song.get_sample_pcm(*args)
    assert_true(data.typecode == 'b' and len(data) == 100 and data[0] == -25, f"{data[:3]}")
    data[0] = 99
    assert_true(song.get_sample_pcm(*args)[0] == -25, "a copy")
    floats = song.get_sample_pcm(*args, normalized=True)
    assert_true(floats[0] == -25 / 128, f"{floats[0]}")
    # Floats back give the same data.
    song.set_sample_pcm(*args, floats)
    assert_true(song.get_sample_pcm(*args) == array.array('b', [(i % 50) - 25 for i in range(100)]), "same data")
    # Shorter data keeps the loop, cut to the new length.
    song.set_sample_pcm(*args, [0.25] * 50)
    sample = song.get_sample(*args)
    assert_true((len(sample.waveform), sample.repeat_point, sample.repeat_len) == (50, 20, 30), "loop cut")
    path = os.path.join(tmp_dir, f"pcm.{song.file_extension}")
    song.save(path)
    back = load_song(path)
    assert_true(list(back.get_sample_pcm(*args)) == [32] * 50, f"{list(back.get_sample_pcm(*args))[:3]}")
    assert_raises_msg(ValueError, "No sample data", song.set_sample_pcm, *args, [])
    if cls is MODSong:
        assert_raises_msg(ValueError, "8-bit", song.set_sample_pcm, *args, array.array('h', [1]))
        assert_raises_msg(ValueError, "8-bit", song.set_sample_pcm, *args, [0.5], sample_width=2)
    else:
        song.set_sample_pcm(*args, [0.5, -1.0], sample_width=2)
        sample = song.get_sample(*args)
        assert_true(sample.is_16bit and list(song.get_sample_pcm(*args)) == [16384, -32768], "now 16-bit")
        song.set_sample_pcm(*args, b'\x00\x40')  # raw bytes in the sample's own width (16-bit now)
        assert_true(list(song.get_sample_pcm(*args)) == [16384], "raw bytes")
        back_path = os.path.join(tmp_dir, f"pcm16.{song.file_extension}")
        song.save(back_path)
        assert_true(list(load_song(back_path).get_sample_pcm(*args)) == [16384], "16-bit saved")


def test_s3m_empty_slot_and_it_stereo() -> None:
    song = S3MSong()
    song.set_sample_pcm(3, [0.5, 0.25])
    sample = song.get_sample(3)
    assert_true((sample.instrument_type, sample.volume, sample.c2spd) == (1, 64, 8363), "a new sample")
    assert_true(3 in [i for i in range(1, 4) if len(song.get_sample(i).waveform)], "stored")
    it = ITSong()
    idx = it.load_sample_from_raw(b'\x01\x02', 1)
    smp = it.get_sample(idx)
    smp.is_stereo, smp.waveform_right = True, array.array('b', [3, 4])
    assert_true(list(it.get_sample_pcm(idx, right=True)) == [3, 4], "right channel")
    it.set_sample_pcm(idx, [0.0])
    assert_true(not it.get_sample(idx).is_stereo, "mono now")
    assert_raises_msg(ValueError, "mono", it.get_sample_pcm, idx, right=True)


# NumPy (optional) ------------------------------------------------------------

def test_numpy_round_trip_matches_the_pure_python_rules() -> None:
    np = pytest.importorskip("numpy")
    from nodmod import as_pcm, floats_to_pcm, pcm_to_floats, pcm_to_numpy
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.uniform(-1.2, 1.2, 5000), np.arange(-256, 257) / 256, [0.5 / 128, -0.5 / 128]])
    for width in (1, 2):
        for dtype in (np.float64, np.float32):
            got = as_pcm(values.astype(dtype), width)
            want = floats_to_pcm(values.astype(dtype).tolist(), width)
            assert_true(got == want, f"{width} {dtype}")
        pcm = want
        assert_true(as_pcm(pcm_to_numpy(pcm), width) == pcm, "exact round trip")
        assert_true(pcm_to_numpy(pcm).tolist() == pcm_to_floats(pcm), "same floats")
        raw = pcm_to_numpy(pcm, normalized=False)
        assert_true(raw.dtype == (np.int8 if width == 1 else np.int16) and raw.tolist() == list(pcm), "integers")
        assert_true(as_pcm(raw) == pcm and as_pcm(raw.astype(raw.dtype.newbyteorder('>'))) == pcm, "int arrays")


def test_numpy_input_is_checked() -> None:
    np = pytest.importorskip("numpy")
    from nodmod import as_pcm
    with pytest.raises(ValueError, match="one-dimensional"):
        as_pcm(np.zeros((4, 2)), 1)
    with pytest.raises(TypeError, match="int8 / int16"):
        as_pcm(np.zeros(4, dtype=np.int32), 1)
    with pytest.raises(ValueError, match="16-bit samples, not 8-bit"):
        as_pcm(np.zeros(4, dtype=np.int16), 1)
    with pytest.raises(ValueError, match="finite"):
        as_pcm(np.array([0.0, np.nan]), 1)
    with pytest.raises(ValueError, match="sample_width"):
        as_pcm(np.zeros(4))


def test_sample_to_numpy_and_set_sample_pcm_with_numpy() -> None:
    np = pytest.importorskip("numpy")
    from nodmod import ITSong
    song = load_song(os.path.join(MUSIC, "spice_it_up.mod"))
    smp = song.samples[0]
    audio = smp.to_numpy()
    assert_true(audio.dtype == np.float32 and len(audio) == smp.length, "float32, same length")
    song.set_sample_pcm(1, audio * 0.5)
    assert_true(song.samples[0].to_numpy(normalized=False).tolist()
                == [min(127, max(-128, int(np.floor(v * 64 + 0.5)))) for v in audio.astype(np.float64)], "halved")
    song.set_sample_pcm(2, np.arange(-5, 5, dtype=np.int8))
    assert_true(list(song.samples[1].waveform) == list(range(-5, 5)), "int8 written as integers")
    with pytest.raises(ValueError, match="8-bit"):
        song.set_sample_pcm(2, np.zeros(4, dtype=np.int16))
    it = ITSong()
    idx = it.load_sample_from_raw(bytes(4), 1)
    it.set_sample_pcm(idx, np.zeros(4, dtype=np.int16))
    assert_true(it.samples[idx - 1].is_16bit, "int16 makes a 16-bit IT sample")
    with pytest.raises(ValueError, match="mono"):
        it.samples[0].to_numpy(right=True)
