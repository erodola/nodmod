"""Load memory stays within a bound relative to the file's size (#282, #283).

- MED pointers that repeat (blocks, an MMDC file's packed blocks, instruments) claim their bytes again, up to
  4 times the file's size and 64 KiB; a synthetic instrument whose waveforms repeat is kept as stored.
- Samples cut short by the end of the file are padded with at most the file's size plus 1 MiB of zeros in
  all; past that they keep only the frames the file holds.
"""
from __future__ import annotations

import array
import io
import struct
import tracemalloc

import pytest

import nodmod
from nodmod import MEDSong, load_song
from nodmod.song import _PADDING_SLACK, _Padding, _frames_to_load


def _peak(fn):
    """``(fn(), peak traced bytes)``; an exception from ``fn`` is returned in place of its result."""
    tracemalloc.start()
    try:
        try:
            result = fn()
        except NotImplementedError as exc:
            result = exc
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# The padding budget ------------------------------------------------------------------------------------------

def test_padding_budget_counts_the_zeros_of_every_sample() -> None:
    padding = _Padding(100)
    assert _frames_to_load(1000, 10, 2, padding) == 1000            # 1990 bytes of zeros: they fit
    assert padding.left == 100 + _PADDING_SLACK - 1990             # (the file holds 5 frames)
    assert _frames_to_load(0x40000, 0, 4, padding) == 0              # 1 MiB more: past the budget
    assert _frames_to_load(0x40000, 0, 4) == 0x40000                 # (without a budget: kept whole)
    assert _frames_to_load(500, 2000, 1, padding) == 500             # held whole: no zeros
    assert _frames_to_load(0x40001, 300, 1, padding) == 300          # longer than 0x40000: what the file holds


def _pcm(n: int) -> bytes:
    return bytes([0x11]) * n


def _song(fmt: str, k: int, n: int):
    """A song of ``k`` 8-bit samples of ``n`` frames."""
    if fmt in ('digi', 'mtm', 'med'):
        song = {'digi': nodmod.DIGISong, 'mtm': nodmod.MTMSong, 'med': nodmod.MEDSong}[fmt]()
        for i in range(k):
            song.samples[i].waveform = array.array('b', _pcm(n))
            song.samples[i].volume = 64
    elif fmt in ('669', 'ult'):
        song = {'669': nodmod.Composer669Song, 'ult': nodmod.ULTSong}[fmt]()
        for i in range(k):
            song.load_sample_from_raw(_pcm(n), 1, sample_idx=i + 1)
    elif fmt == 'ptm':
        song = nodmod.PTMSong()
        for i in range(k):
            song.load_sample_from_raw(_pcm(n), 1, sample_idx=i + 1)
    elif fmt in ('it', 'mptm'):
        song = nodmod.ITSong() if fmt == 'it' else nodmod.MPTMSong()
        for _ in range(k):
            song.load_sample_from_raw(_pcm(n), 1)
    else:
        song = {'ams': nodmod.AMSSong, 'mdl': nodmod.MDLSong}[fmt]()
        for i in range(k):
            song.new_instrument(f'i{i}')
            song.load_sample_from_raw(i + 1, _pcm(n), 1)
    return song


def _cut_before_samples(song) -> bytes:
    """The song's file, cut where its first sample's data starts (every sample is cut short)."""
    data = song.to_bytes()
    for marker in (_pcm(64), bytes([0x91]) * 64, _pcm(1) + bytes(63)):   # (669: unsigned; PTM: delta-coded)
        at = data.find(marker)
        if at >= 0:
            return data[:at]
    raise AssertionError("no sample data found")


def _sample_objects(song) -> list:
    out = list(getattr(song, 'samples', None) or [])
    for inst in getattr(song, 'instruments', None) or []:
        out += list(getattr(inst, 'samples', None) or [])
    return out


@pytest.mark.parametrize('fmt', ['digi', 'mtm', '669', 'ult', 'ptm', 'it', 'mptm', 'ams', 'mdl'])
def test_samples_cut_short_are_padded_within_the_files_size_and_1_mib(fmt: str) -> None:
    data = _cut_before_samples(_song(fmt, 16, 0x40000))         # 16 samples claiming 4 MiB past the end
    song, load_peak = _peak(lambda: load_song(io.BytesIO(data)))
    frames, read_peak = _peak(lambda: sum(len(smp.waveform) for smp in _sample_objects(song)))
    assert frames <= len(data) + _PADDING_SLACK
    assert frames >= _PADDING_SLACK - 0x40000                    # the first ones keep their length
    assert any('only those are loaded' in text for text in song.load_warnings)
    # Before: 4 MiB of zeros, and about 5 times that decoded (PTM); now about 1 MiB.
    assert load_peak < len(data) + 2 * _PADDING_SLACK and read_peak < 6 * _PADDING_SLACK


def test_669_samples_cannot_claim_gigabytes_past_the_end_of_the_file() -> None:
    song = nodmod.Composer669Song()
    for i in range(4):
        song.load_sample_from_raw(_pcm(64), 1, sample_idx=i + 1)
    data = bytearray(_cut_before_samples(song))
    for i in range(4):
        struct.pack_into('<I', data, 497 + 25 * i + 13, 0x4000000 - 1)   # just under 64 MiB each
    back, peak = _peak(lambda: load_song(io.BytesIO(bytes(data))))
    assert peak < 1 << 20                                       # (before: 64 MiB per sample, twice)
    assert all(len(smp.waveform) == 0 for smp in back.samples)
    assert back.load_warnings[0] == ("Sample 1 claims 67108863 frames, but the file ends after 0; only those "
                                     "are loaded.")


def test_a_sample_cut_short_within_the_budget_keeps_its_length() -> None:
    data = _cut_before_samples(_song('digi', 1, 0x40000))
    back = load_song(io.BytesIO(data))
    assert len(back.samples[0].waveform) == 0x40000
    assert back.load_warnings == ["Sample 1 is cut short by the end of the file; the missing part is silent."]


# MED -----------------------------------------------------------------------------------------------------------

def _mmd0(instruments: list[bytes], pointers: list[int], blocks: tuple[bytes, ...] = (), n_block_ptrs: int = 1,
          magic: bytes = b'MMD0') -> bytes:
    """An MMD0 (or MMDC) module: block pointers to ``blocks[0]`` (a 4-track, 64-row empty block by default),
    and slots pointing at ``instruments[pointers[slot]]``."""
    song = bytearray(788)
    struct.pack_into('>HH', song, 504, n_block_ptrs, 1)
    struct.pack_into('>HbBBB', song, 764, 33, 0, 0, 0, 6)
    song[787] = len(pointers)
    for slot in range(len(pointers)):
        song[slot * 8 + 6] = 64
    out = bytearray(52) + song
    block_arr = len(out)
    out += bytes(4 * n_block_ptrs)
    block_at = len(out)
    out += blocks[0] if blocks else bytes([4, 63]) + bytes(4 * 64 * 3)
    for k in range(n_block_ptrs):
        struct.pack_into('>I', out, block_arr + 4 * k, block_at)
    smp_arr = len(out)
    out += bytes(4 * len(pointers))
    places = []
    for blob in instruments:
        out += bytes(len(out) & 1)
        places.append(len(out))
        out += blob
    for slot, k in enumerate(pointers):
        struct.pack_into('>I', out, smp_arr + 4 * slot, places[k])
    out[:4] = magic
    struct.pack_into('>IIIIIII', out, 4, len(out), 52, 0, block_arr, 0, smp_arr if pointers else 0, 0)
    return bytes(out)


def _load_med(data: bytes) -> MEDSong:
    song = MEDSong()
    song._load_data(data)
    return song


def _dense_block(packed: bool) -> bytes:
    """A 64-track, 256-row block, every cell used (MMDC: packed in literal runs of 128 bytes)."""
    cells = bytes([0x01, 0x11, 0x23]) * (64 * 256)
    if packed:
        cells = b''.join(bytes([len(cells[k:k + 128]) - 1]) + cells[k:k + 128] for k in range(0, len(cells), 128))
    return bytes([64, 255]) + cells


@pytest.mark.parametrize('magic', [b'MMD0', b'MMDC'])
def test_med_block_pointers_that_repeat_are_refused_past_4_times_the_file(magic: bytes) -> None:
    block = _dense_block(magic == b'MMDC')
    for n, loads in ((1, True), (4, True), (6, False), (130, False)):
        data = _mmd0([], [], (block,), n, magic)
        song, peak = _peak(lambda: _load_med(data))
        assert isinstance(song, MEDSong) == loads, (n, song)
        if not loads:
            assert 'claim far more' in str(song)
        # A dense block's cells take about 55 times its bytes; 4 times the file at most (before, MMDC: 334 MB
        # for 130 pointers to a 50 KB block).
        assert peak < 300 * len(data) + (4 << 20), (n, peak)


def test_med_untouched_mmd0_with_repeated_block_pointers_saves_as_stored() -> None:
    data = _mmd0([], [], (_dense_block(False)[:2] + bytes(64 * 256 * 3),), 3)
    song = _load_med(data)
    assert song.to_bytes() == data and len(song.patterns) == 3


def _synth_instrument(n_waves: int, wave: int) -> bytes:
    """A synthetic instrument whose ``n_waves`` waveform offsets all name one waveform of ``wave`` bytes."""
    head = struct.pack('>IhB3sHHHHBBH', 272, -1, 0, bytes(3), 0, 0, 1, 1, 1, 1, n_waves)
    head += bytes([64]) + bytes(127) + bytes([0]) + bytes(127)
    at = len(head) + 4 * n_waves
    head += struct.pack('>I', at) * n_waves
    return head + struct.pack('>H', wave // 2) + bytes([0x11]) * wave


def test_med_synth_waveforms_that_repeat_are_kept_as_stored() -> None:
    data = _mmd0([_synth_instrument(64, 131070)], [0])
    song = _load_med(data)
    assert song.load_warnings == ["Instrument 1 is a synthetic instrument: it is kept as stored (no waveform)."]
    synth, peak = _peak(lambda: song.samples[0].synth)
    assert synth is None and song.samples[0].is_opaque
    _, diff_peak = _peak(lambda: song.diff(song.copy()))
    assert max(peak, diff_peak) < 4 * len(data)                 # (before: 8.8 MB, and 145 MB for diff)
    assert song.to_bytes() == data
    readable = _load_med(_mmd0([_synth_instrument(2, 100)], [0]))    # (repeating within its size: read)
    assert readable.samples[0].synth is not None and len(readable.samples[0].synth.waveforms) == 2


@pytest.mark.parametrize('instrument', [_synth_instrument(1, 131070), struct.pack('>Ih', 0x20000, 0) + _pcm(0x20000)])
def test_med_slots_naming_one_instrument_share_its_bytes(instrument: bytes) -> None:
    data = _mmd0([instrument], [0] * 63)
    song, peak = _peak(lambda: _load_med(data))                 # (690fb80 refused it; 1.2.5 took 8 MB and 16 MB)
    assert isinstance(song, MEDSong) and peak < 4 * len(data)
    assert song.to_bytes() == data
    if song.samples[0].is_opaque:
        return
    first, last = song.samples[0], song.samples[62]
    assert list(first.waveform) == list(last.waveform) == list(array.array('b', _pcm(0x20000)))
    first.waveform[0] = -first.waveform[0] or 5                # each slot's waveform is its own
    assert last.waveform[0] == array.array('b', _pcm(0x20000))[0]
    back = _load_med(song.to_bytes())
    assert back.samples[0].waveform[0] == first.waveform[0] and list(back.samples[62].waveform) == list(last.waveform)


def test_med_probe_and_load_agree_on_mmdc_packed_blocks_that_repeat() -> None:
    # A 64-track, 256-row block packed as runs of a cell and 9 zeros: it unpacks to 2.4 times its 20 KiB, so
    # 8 pointers to it claim more than 4 times the file and 64 KiB, but unpack to far less than 128 times it.
    sparse = bytes([64, 255]) + (bytes([0x02, 0x01, 0x11, 0x23, 0xF7])) * (64 * 256 // 4)
    for n, loads in ((1, True), (6, True), (8, False)):
        data = _mmd0([], [], (sparse,), n, b'MMDC')
        song, _ = _peak(lambda: _load_med(data))
        assert isinstance(song, MEDSong) == loads, (n, song)
        probed = nodmod.probe_bytes(data)
        assert probed.supported == loads, (n, probed.errors)        # (before, probe accepted them all)
    cut = _mmd0([], [], (sparse[:200],), 1, b'MMDC')
    with pytest.raises(NotImplementedError, match='cut short'):
        _load_med(cut)
    assert 'cut short' in nodmod.probe_bytes(cut).errors[0]


def _with_mmdinfo(n: int, tail: int) -> bytes:
    """An MMD1 module whose MMDInfo chain has ``n`` entries, each claiming the rest of the file (``tail`` bytes
    of zeros after the chain)."""
    data = bytearray(_mmd0([], []))
    data[:4] = b'MMD1'
    exp = len(data)
    data += bytes(80)
    first = len(data)
    for k in range(n):
        data += struct.pack('>III', first + 12 * (k + 1) if k + 1 < n else 0, 0, 12 * (n - k - 1) + tail)
    data += bytes(tail)
    struct.pack_into('>I', data, exp + 56, first)
    struct.pack_into('>I', data, 32, exp)
    struct.pack_into('>I', data, 4, len(data))
    return bytes(data)


def test_med_mmdinfo_entries_that_overlap_are_refused_past_4_times_the_file() -> None:
    data = _with_mmdinfo(64, 1 << 18)
    song, peak = _peak(lambda: _load_med(data))
    assert isinstance(song, NotImplementedError) and 'MMDInfo entries claim far more' in str(song)
    assert peak < 6 * len(data) + (1 << 20)                     # (before: 64 times the file)
    assert not nodmod.probe_bytes(data).supported
    data = _with_mmdinfo(3, 1 << 18)
    assert _load_med(data).to_bytes() == data and nodmod.probe_bytes(data).supported


@pytest.mark.parametrize('shared', [True, False])
def test_med_short_instruments_claiming_256_kib_are_padded_within_the_budget(shared: bool) -> None:
    # 63 slots naming one short instrument header (or 63 headers in a row), each claiming 256 KiB.
    data = _mmd0([struct.pack('>Ih', 0x40000, 0) + bytes(16)], [0] * 63) if shared else \
        _mmd0([struct.pack('>Ih', 0x40000, 0)] * 63, list(range(63)))
    song, peak = _peak(lambda: _load_med(data))
    assert len(song.load_warnings) == 63
    frames, read_peak = _peak(lambda: sum(len(smp.waveform) for smp in song.samples))
    # (what the file holds of headers in a row counts again for each: claimed, up to 4 times the file)
    assert frames <= 5 * len(data) + (1 << 16) + _PADDING_SLACK
    assert max(peak, read_peak) < len(data) + 3 * _PADDING_SLACK   # (before: 15.9 MB, and 32.6 MB read)
    assert song.to_bytes() == data


# Stereo samples (IT, MPTM, MED) store their left channel, then their right one ----------------------------------

def _it_stereo(cls, frames: int, n_mono_before: int = 0):
    """An IT (or MPTM) song: ``n_mono_before`` short mono samples, then a stereo one of ``frames`` frames
    (left 0x11, right 0x22)."""
    song = cls()
    for _ in range(n_mono_before):
        song.load_sample_from_raw(bytes([0x33]) * 2, 1)
    smp = nodmod.ITSample()
    smp.is_stereo = True
    smp.waveform = array.array('b', bytes([0x11]) * frames)
    smp.waveform_right = array.array('b', bytes([0x22]) * frames)
    song.add_sample(smp)
    return song


def _channels(smp) -> tuple[int, int, int, int]:
    """``(frames, left frames of 0x11, right frames of 0x22, right frames of 0x11)``."""
    left, right = bytes(smp.waveform), bytes(smp.waveform_right)
    assert len(left) == len(right) and not left.count(0x22)
    return len(left), left.count(0x11), right.count(0x22), right.count(0x11)


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
def test_it_long_stereo_sample_cut_short_reads_each_channel_where_it_is_stored(cls) -> None:
    data = _it_stereo(cls, 0x50000).to_bytes()          # longer than 0x40000 frames: what the file holds
    right = data.find(bytes([0x22]) * 64)
    # Cut inside the right channel (before: 196608 frames, and the right channel held left audio).
    smp = load_song(io.BytesIO(data[:right + 0x10000])).samples[-1]
    assert _channels(smp) == (0x50000, 0x50000, 0x10000, 0)
    smp = load_song(io.BytesIO(data[:right - 0x20000])).samples[-1]           # cut inside the left channel
    assert _channels(smp) == (0x30000, 0x30000, 0, 0)


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
def test_it_stereo_sample_cut_short_past_the_padding_budget_keeps_its_left_channel(cls) -> None:
    data = bytearray(_it_stereo(cls, 0x20000, n_mono_before=4).to_bytes())
    heads = [at for at in range(len(data)) if data[at:at + 4] == b'IMPS']
    for at in heads[:4]:                                 # 4 mono samples claiming 1 MiB past the end of the file
        struct.pack_into('<I', data, at + 0x30, 0x40000)
        struct.pack_into('<I', data, at + 0x48, 0x7FFFFFF0)
    right = data.find(bytes([0x22]) * 64)
    # Cut 0x8000 bytes into the left channel (before: 16384 frames, the right channel read from the left one).
    song = load_song(io.BytesIO(bytes(data[:right - 0x18000])))
    assert _channels(song.samples[-1]) == (0x8000, 0x8000, 0, 0)
    assert ("Sample 5 claims 131072 frames, but the file ends after 32768; only those are loaded."
            in song.load_warnings)


def _compressed_constant(value: int, frames: int) -> bytes:
    """IT 2.14 8-bit compressed blocks of ``frames`` values ``value``: the first value of each block at 9 bits,
    then 1-bit zero deltas."""
    out = b''
    for start in range(0, frames, 0x8000):
        count = min(0x8000, frames - start)
        bits = [(value >> k) & 1 for k in range(9)] + [(0x100 >> k) & 1 for k in range(9)] + [0] * (count - 1)
        block = bytes(sum(bit << j for j, bit in enumerate(bits[k:k + 8])) for k in range(0, len(bits), 8))
        out += struct.pack('<H', len(block)) + block
    return out


def test_it_compressed_stereo_sample_cut_short_reads_its_right_channel_where_it_is_stored() -> None:
    from .test_it_load import build_it, sample_header
    frames = 0x40000
    left, right = _compressed_constant(0x11, frames), _compressed_constant(0x22, frames)
    data = build_it(samples=[(sample_header(flags=0x01 | 0x04 | 0x08, cvt=0x01, length=frames), left + right)],
                    cwt=0x0214)
    data = data[:len(data) - len(right) + 2000]          # cut inside the right channel's first block
    smp = load_song(io.BytesIO(data)).samples[0]
    n, held_left, held_right, left_in_right = _channels(smp)
    # Compressed, a sample keeps at most 4 frames a byte of the file that follows it when stereo (8 when
    # mono), here fewer than these 1-bit frames; the right channel is read from its own blocks (before, 98,304
    # of its frames were the left channel's).
    assert (n, held_left, left_in_right) == (139520, 139520, 0)
    assert 0 < held_right < 0x8000


def _med_stereo(frames: int) -> bytes:
    return struct.pack('>Ih', frames, 0x20) + bytes([0x11]) * frames + bytes([0x22]) * frames


def test_med_long_stereo_sample_cut_short_reads_each_channel_where_it_is_stored() -> None:
    data = _mmd0([_med_stereo(0x50000)], [0])
    right = data.find(bytes([0x22]) * 64)
    song = _load_med(data[:right + 0x10000])
    # Before: 196608 frames, and 131072 of the right channel's were the left channel's.
    assert _channels(song.samples[0]) == (0x50000, 0x50000, 0x10000, 0)
    assert song.load_warnings == ["Instrument 1 is cut short by the end of the file; the missing part is silent."]


def test_med_stereo_sample_cut_short_past_the_padding_budget_keeps_its_left_channel() -> None:
    mono = struct.pack('>Ih', 0x40000, 0)                # 5 headers claiming 256 KiB each, running past the end
    data = _mmd0([mono] * 5 + [_med_stereo(0x20000)], [0, 1, 2, 3, 4, 5])
    right = data.find(bytes([0x22]) * 64)
    song = _load_med(data[:right - 0x18000])             # cut 0x8000 bytes into the left channel
    assert _channels(song.samples[5]) == (0x8000, 0x8000, 0, 0)
    assert song.load_warnings[-1] == ("Instrument 6 claims 131072 frames, but the file ends after 32768; only "
                                      "those are loaded.")


# MED pointer tables (#298) and MMDC packed sizes (#301) ----------------------------------------------------------

def test_med_tiny_files_listing_tens_of_thousands_of_blocks_or_sequences_are_refused() -> None:
    from .test_med import PCM, _mmd23, _sample
    pseq = bytearray(_mmd23(2, [(4, 4, {}, [], None)], [(b'', [0], [])], [0], [_sample(PCM)]))
    struct.pack_into('>I', pseq, 52 + 508, len(pseq) - 4)
    struct.pack_into('>H', pseq, 52 + 522, 0xFFFF)               # 65,535 play sequences
    blocks = bytearray(_mmd0([], []))
    struct.pack_into('>H', blocks, 52 + 504, 0x7FFF)             # 32,767 blocks
    struct.pack_into('>I', blocks, 16, len(blocks) - 4)
    for data in (bytes(pseq), bytes(blocks)):
        song, peak = _peak(lambda: _load_med(data))
        # Before: 12 to 18 MiB loaded (80 MiB with a diff) from about 1 KiB.
        assert isinstance(song, NotImplementedError) and peak < 1 << 20
        assert not nodmod.probe_bytes(data).supported


def test_mmdc_block_packed_to_twice_its_size_is_probed_as_it_loads() -> None:
    from .test_med_synth_mmdc import _mmdc
    data = _mmdc([], [0], packed=[bytes([4, 63]) + b'\x00\x01' * 768])   # one-byte runs: 2 bytes a byte
    song = _load_med(data)
    assert len(song.patterns) == 1
    assert nodmod.probe_bytes(data).supported            # (before, refused past 1/128 more than its size)
