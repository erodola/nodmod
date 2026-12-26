"""IT 2.14 / 2.15 compressed sample saving: ``save(..., compress_samples=...)`` (#240)."""
from __future__ import annotations

import array
import cProfile
import io
import pstats
import random
import struct
import sys
import warnings

import pytest

from nodmod import ITSample, ITSong, MPTMSong, load_song, load_song_from_bytes
from nodmod._it_codec import _compress_it_channel, _decompress_it_channel
from .test_it_load import _encode_channel, build_it, sample_header, write

LENGTHS = (16383, 16384, 16385, 32767, 32768, 32769)
_SMP_COMPRESSED, _CVT_DELTA = 0x08, 0x04


def _signal(kind: str, n: int, bits: int, rng: random.Random) -> array.array:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if kind == 'silence':
        values = [0] * n
    elif kind == 'ramp':          # full scale, lowest to highest, then wrapping around
        values = [lo + (i * 37) % (hi - lo + 1) for i in range(n)]
    else:
        values = [rng.randint(lo, hi) for _ in range(n)]
    return array.array('h' if bits == 16 else 'b', values)


def _sample(left: array.array, right: array.array | None = None) -> ITSample:
    smp = ITSample()
    smp.is_16bit = left.typecode == 'h'
    smp.is_stereo = right is not None
    smp.waveform = left
    smp.waveform_right = right
    return smp


def _reload(data: bytes, ext: str = 'it') -> ITSong:
    song = load_song(io.BytesIO(data), filename=f'song.{ext}', verbose=False)
    assert isinstance(song, ITSong)
    return song


def _sample_headers(data: bytes) -> list[tuple[int, int]]:
    """``(flags, cvt)`` of each sample header of IT file bytes."""
    n_ord, n_ins, n_smp = struct.unpack_from('<3H', data, 0x20)
    ptrs = struct.unpack_from(f'<{n_smp}I', data, 0xC0 + n_ord + 4 * n_ins)
    return [(data[p + 0x12], data[p + 0x2E]) for p in ptrs]


def _versions(data: bytes) -> tuple[int, int]:
    return struct.unpack_from('<2H', data, 0x28)


@pytest.mark.parametrize('mode', ['it214', 'it215', True])
@pytest.mark.parametrize('bits', [8, 16])
@pytest.mark.parametrize('stereo', [False, True])
def test_lossless_round_trip(mode, bits: int, stereo: bool) -> None:
    """Silence, full-scale ramps and white noise, at lengths around the block sizes, reload bit for bit."""
    rng = random.Random(bits * 10 + stereo)
    song = ITSong()
    for kind in ('silence', 'ramp', 'noise'):
        for n in LENGTHS:
            left = _signal(kind, n, bits, rng)
            right = _signal('noise' if kind == 'ramp' else 'ramp', n, bits, rng) if stereo else None
            song.samples.append(_sample(left, right))
    data = song.to_bytes(compress_samples=mode)
    it215 = mode != 'it214'
    assert _sample_headers(data) == [(0x01 | _SMP_COMPRESSED | (0x02 if bits == 16 else 0) | (0x04 if stereo else 0),
                                      0x01 | (_CVT_DELTA if it215 else 0))] * len(song.samples)
    again = _reload(data)
    for a, b in zip(song.samples, again.samples):
        assert b.was_compressed and bool(b._cvt & _CVT_DELTA) == it215
        assert b.waveform == a.waveform and b.waveform.typecode == a.waveform.typecode
        assert b.waveform_right == a.waveform_right
    assert len(data) < len(song.to_bytes())


@pytest.mark.parametrize('bits', [8, 16])
@pytest.mark.parametrize('it215', [False, True])
def test_encoder_codes_every_width_change(bits: int, it215: bool) -> None:
    """Runs of values of every width, short and long, so that every width change is coded."""
    rng = random.Random(bits + it215)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    values, x = [], 0
    while len(values) < 20000:
        step = 1 << rng.randint(0, bits)
        for _ in range(rng.choice([1, 2, 7, 60, 400])):
            x = max(lo, min(hi, x + rng.randint(-step // 2, step // 2)))
            values.append(x)
    stream = _compress_it_channel(values, bits == 16, it215)
    decoded, end = _decompress_it_channel(stream + b'\x12\x34', 0, len(values), bits == 16, it215)
    assert list(decoded) == values and end == len(stream)


@pytest.mark.parametrize('mode', ['it215', True])
def test_it215_samples_raise_only_compatible_with_and_warn(mode) -> None:
    """Readers take the IT 2.15 flag from files compatible with 0x0215; created_with is kept (#340)."""
    song = ITSong()
    song.created_with = song.compatible_with = 0x200
    song.samples.append(_sample(array.array('b', [1, 2, 3])))
    assert _versions(song.to_bytes()) == (0x200, 0x200)
    with pytest.warns(UserWarning, match='raised from 0x0200 to 0x0215, and its Zxx filter macros'):
        assert _versions(song.to_bytes(compress_samples=mode)) == (0x200, 0x215)
    for versions in ((0x217, 0x200), (0x214, 0x202)):            # ModPlug Tracker's versions
        song.created_with, song.compatible_with = versions
        with pytest.warns(UserWarning, match='no longer played as a ModPlug Tracker file'):
            assert _versions(song.to_bytes(compress_samples=mode)) == (versions[0], 0x215)
    song.created_with = song.compatible_with = 0x214
    song._reserved = b'CHBI'
    with pytest.warns(UserWarning, match='ChibiTracker'):
        assert _versions(song.to_bytes(compress_samples=mode)) == (0x214, 0x215)
    song._reserved = bytes(4)                                   # a plain IT 2.14 file: raised, silently
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert _versions(song.to_bytes(compress_samples=mode)) == (0x214, 0x215)
    song.created_with = song.compatible_with = 0x217            # compatible with IT 2.15 already: kept, silently
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert _versions(song.to_bytes(compress_samples=mode)) == (0x217, 0x217)
        song.samples[0].waveform = array.array('b')             # nothing compressed: nothing raised
        song.created_with = song.compatible_with = 0x200
        assert _versions(song.to_bytes(compress_samples=mode)) == (0x200, 0x200)


@pytest.mark.parametrize('versions', [(0x200, 0x200), (0x217, 0x200), (0x100, 0x100), (0x217, 0x216), (0x5122, 0x215)])
def test_it214_samples_keep_both_versions(versions) -> None:
    """IT 2.14 samples are read by their flag alone, so the versions are kept as loaded, silently (#340)."""
    song = ITSong()
    song.created_with, song.compatible_with = versions
    song.samples.append(_sample(array.array('b', [1, 2, 3])))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        data = song.to_bytes(compress_samples='it214')
    assert _versions(data) == versions
    assert list(load_song_from_bytes(data).samples[0].waveform) == [1, 2, 3]


@pytest.mark.parametrize('value', [0, 1, None, 'IT215', 'it216', 'yes', b'it215', 1.0])
def test_other_values_are_refused(value) -> None:
    song = ITSong()
    with pytest.raises(ValueError, match='compress_samples'):
        song.to_bytes(compress_samples=value)
    with pytest.raises(ValueError, match='compress_samples'):
        MPTMSong().to_bytes(compress_samples=value)


def test_default_and_false_write_uncompressed_samples_unchanged(tmp_path) -> None:
    rng = random.Random(4)
    left = [rng.randint(-2000, 2000) for _ in range(500)]
    right = [rng.randint(-30000, 30000) for _ in range(500)]
    stereo = _encode_channel(left, True, True, rng) + _encode_channel(right, True, True, rng)
    path = write(tmp_path, build_it(samples=[
        (sample_header(flags=0x01 | 0x02 | 0x04 | 0x08, cvt=0x05, length=500), stereo),
        (sample_header(flags=0x01, cvt=0x01, length=4), bytes([1, 2, 3, 4]))]))
    song = load_song(path, verbose=False)
    default = song.to_bytes()
    assert song.to_bytes(compress_samples=False) == default
    out = tmp_path / 'out.it'
    song.save(str(out), compress_samples=False)
    assert out.read_bytes() == default
    assert [flags & _SMP_COMPRESSED for flags, _ in _sample_headers(default)] == [0, 0]


def _compressed_file(tmp_path, *, it215: bool, cut: int = 0) -> tuple[str, list[int], bytes]:
    rng = random.Random(11)
    values = [rng.randint(-3000, 3000) for _ in range(40000)]      # three 16-bit blocks
    blocks = _encode_channel(values, True, it215, rng)
    plain = bytes([5, 6, 7, 8])
    data = build_it(samples=[(sample_header(flags=0x01 | 0x02 | 0x08, cvt=0x05 if it215 else 0x01, length=40000),
                              blocks[:len(blocks) - cut]),
                             (sample_header(flags=0x01, cvt=0x01, length=4), plain)])
    return write(tmp_path, data), values, blocks


@pytest.mark.parametrize('it215', [False, True])
def test_preserve_copies_untouched_samples_without_decoding(tmp_path, it215: bool) -> None:
    path, values, blocks = _compressed_file(tmp_path, it215=it215)
    song = load_song(path, verbose=False)
    loaded = 'it215' if it215 else 'it214'
    for mode in ('preserve', loaded):
        data = song.to_bytes(compress_samples=mode)
        assert '_pending' in song.samples[0].__dict__, "the sample is not decoded"
        assert blocks in data, "its stored blocks are written as loaded"
        cvt = 0x01 | (_CVT_DELTA if it215 else 0)
        expected_second = (0x01, 0x01) if mode == 'preserve' else (0x01 | _SMP_COMPRESSED, cvt)
        assert _sample_headers(data) == [(0x01 | 0x02 | _SMP_COMPRESSED, cvt), expected_second]
        again = _reload(data)
        assert list(again.samples[0].waveform) == values and list(again.samples[1].waveform) == [5, 6, 7, 8]
    # The other IT version re-encodes it (reading it)
    other = song.to_bytes(compress_samples='it214' if it215 else 'it215')
    assert blocks not in other and list(_reload(other).samples[0].waveform) == values


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('mode', ['it214', 'it215'])
def test_preserve_reuses_stored_data_alongside_edits(cls, mode) -> None:
    song = cls()
    left = array.array('h', range(500))
    right = array.array('h', reversed(left))
    song.samples.extend([_sample(left, right), _sample(left, right)])
    song.set_note(0, 0, 0, 2, 'C-5')
    loaded = _reload(song.to_bytes(compress_samples=mode), song.file_extension)
    loaded.message = 'Shift the data offsets'
    edited, kept = loaded.samples
    edited.waveform_right[0] = -32768
    kept.name = 'New name'

    blob, codec = loaded._encode_sample_blob(kept, 'preserve')
    assert codec == mode
    assert isinstance(blob, memoryview) and blob.obj is kept._pending[1][0]
    saved = loaded.to_bytes(compress_samples='preserve', validate_samples=True)
    assert '_pending' in kept.__dict__
    again = _reload(saved, song.file_extension)
    assert again.samples[0].waveform_right[0] == -32768
    assert again.samples[1].name == kept.name
    assert again.samples[1].waveform == left and again.samples[1].waveform_right == right
    assert again.get_note_raw(0, 0, 0).instrument_idx == 2


def test_preserve_re_encodes_changed_and_cut_samples(tmp_path) -> None:
    path, values, blocks = _compressed_file(tmp_path, it215=True)
    song = load_song(path, verbose=False)
    song.samples[0].waveform[0] = 1234                         # read and changed: encoded again, as IT 2.15
    data = song.to_bytes(compress_samples='preserve')
    assert _sample_headers(data)[0] == (0x01 | 0x02 | _SMP_COMPRESSED, 0x01 | _CVT_DELTA)
    assert list(_reload(data).samples[0].waveform) == [1234] + values[1:]

    # Cut short by the end of the file: its blocks are not copied (they would read the bytes after them).
    cut_path, _, _ = _compressed_file(tmp_path, it215=True, cut=30)
    cut = load_song(cut_path, verbose=False)
    data = cut.to_bytes(compress_samples='preserve')
    assert _sample_headers(data)[0] == (0x01 | 0x02 | _SMP_COMPRESSED, 0x01 | _CVT_DELTA)
    assert list(_reload(data).samples[0].waveform) == list(load_song(cut_path, verbose=False).samples[0].waveform)


def test_preserve_keeps_new_and_uncompressed_samples_uncompressed() -> None:
    song = ITSong()
    song.samples.append(_sample(array.array('b', [1, 2, 3])))
    data = song.to_bytes(compress_samples='preserve')
    assert _sample_headers(data) == [(0x01, 0x01)] and data == song.to_bytes()


def test_empty_samples_and_opl_patches_are_never_compressed(tmp_path) -> None:
    patch = bytes(range(1, 13))
    path = write(tmp_path, build_it(samples=[(sample_header(cvt=0x40, length=12, name=b"fm"), patch)]))
    song = load_song(path, verbose=False)
    song.samples.append(ITSample())
    for mode in ('it214', 'it215', 'preserve'):
        data = song.to_bytes(compress_samples=mode)
        assert data == song.to_bytes()
        assert [flags & _SMP_COMPRESSED for flags, _ in _sample_headers(data)] == [0, 0]
        assert _reload(data).samples[0].opl_patch == patch


def test_mptm_saves_compressed_samples(tmp_path) -> None:
    rng = random.Random(2)
    song = MPTMSong()
    song.set_note(0, 0, 0, 1, 'C-5')
    left, right = _signal('noise', 20000, 16, rng), _signal('ramp', 20000, 16, rng)
    song.samples.append(_sample(left, right))
    data = song.to_bytes(compress_samples='it215')
    again = _reload(data, 'mptm')
    assert isinstance(again, MPTMSong) and again.samples[0].was_compressed
    path = tmp_path / 'again.mptm'
    again.save(str(path), compress_samples='preserve')
    assert path.read_bytes() == data, "saving the reloaded song as loaded gives the same bytes"
    assert '_pending' in again.samples[0].__dict__
    assert again.samples[0].waveform == left and again.samples[0].waveform_right == right


def test_encoding_calls_per_frame_are_bounded() -> None:
    """C loops do the work per frame: Python calls are made per block and per run of values of one width
    (here, a noisy signal of short runs, under one call per frame; before Python 3.12 a list comprehension
    counts as a call too)."""
    rng = random.Random(3)
    values, x = [], 0
    for _ in range(0x10000):
        x = max(-32768, min(32767, x + rng.randint(-400, 400)))
        values.append(x)
    profile = cProfile.Profile()
    profile.enable()
    _compress_it_channel(values, True, True)
    profile.disable()
    calls = pstats.Stats(profile).total_calls      # type: ignore[attr-defined]
    assert calls < len(values) * (1 if sys.version_info >= (3, 12) else 2), calls


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('mode', ['it214', 'it215'])
@pytest.mark.parametrize('typecode, stereo', [('b', False), ('h', True)])
def test_preserve_after_waveform_diff_and_copy(cls, mode, typecode, stereo, monkeypatch) -> None:
    song = cls()
    left = array.array(typecode, range(-100, 100))
    right = array.array(typecode, reversed(left)) if stereo else None
    song.add_sample(_sample(left, right))
    loaded = _reload(song.to_bytes(compress_samples=mode), song.file_extension)
    expected = loaded.to_bytes(compress_samples='preserve')
    before = loaded.copy()
    assert loaded.diff(before, waveforms=True) == []
    assert '_pending' not in vars(loaded.samples[0])
    after = loaded.copy()

    def unexpected_encode(*args):
        pytest.fail('Unchanged compressed data was encoded again')

    with monkeypatch.context() as patch:
        patch.setattr('nodmod._it_save._compress_it_channel', unexpected_encode)
        for unchanged in (loaded, before, after):
            assert unchanged.to_bytes(compress_samples='preserve') == expected
            assert unchanged.to_bytes(compress_samples=mode) == expected
            assert not (_sample_headers(unchanged.to_bytes())[0][0] & _SMP_COMPRESSED)

    # A writable view can change a channel without assigning to the sample.
    sample = after.samples[0]
    memoryview(sample.waveform_right if stereo else sample.waveform)[-1] = -12
    got = _reload(after.to_bytes(compress_samples='preserve'), song.file_extension).samples[0]
    assert (got.waveform, got.waveform_right) == (sample.waveform, sample.waveform_right)
    assert loaded.samples[0].waveform == left and loaded.samples[0].waveform_right == right
    assert loaded.to_bytes(compress_samples='preserve') == expected


def test_preserve_after_read_keeps_original_blocks_and_respects_encoding_edits(tmp_path) -> None:
    path, values, blocks = _compressed_file(tmp_path, it215=False)
    song = load_song(path, verbose=False)
    smp = song.samples[0]
    assert list(smp.waveform) == values
    smp.name = 'Edited'
    assert blocks in song.to_bytes(compress_samples='preserve')
    assert blocks in song.to_bytes(compress_samples='it214')

    smp._cvt |= _CVT_DELTA
    changed = song.to_bytes(compress_samples='preserve')
    assert _sample_headers(changed)[0][1] & _CVT_DELTA
    assert list(_reload(changed).samples[0].waveform) == values

    smp._cvt &= ~_CVT_DELTA
    smp.waveform = array.array('b', smp.waveform.tobytes())
    smp.is_16bit = False
    assert _reload(song.to_bytes(compress_samples='preserve')).samples[0].waveform == smp.waveform


def test_preserve_after_read_checks_channel_layout_and_type() -> None:
    song = ITSong()
    song.add_sample(_sample(array.array('b', range(50)), array.array('b', range(50, 100))))
    loaded = _reload(song.to_bytes(compress_samples=True))
    smp = loaded.samples[0]
    smp.waveform.extend(smp.waveform_right)
    smp.is_stereo = False
    smp.waveform_right = None
    got = _reload(loaded.to_bytes(compress_samples='preserve')).samples[0]
    assert not got.is_stereo and list(got.waveform) == list(range(100))

    smp.waveform = array.array('B', smp.waveform.tobytes())
    with pytest.raises(ValueError, match='8-bit samples'):
        loaded.to_bytes(compress_samples='preserve')
