"""Load memory stays within a bound relative to the file's size (#282, #283, #292, #298, #301, #302).

- MED pointers that repeat (blocks, an MMDC file's packed blocks, instruments) claim their bytes again, up to
  4 times the file's size and 64 KiB; a synthetic instrument whose waveforms repeat is kept as stored. Each
  block and play sequence listed claims 256 bytes.
- Samples cut short by the end of the file are padded with at most the file's size plus 1 MiB of zeros in
  all (silence after decoding); past that they keep only the frames the file holds.
- Samples reading stored data again (data pointers that repeat or overlap, instruments naming one stored
  sample) decode at most 4 times the file's size plus 1 MiB in all; past that the load (and the probe)
  refuses the file.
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


def _dense_block(packed: bool, tracks: int = 64, rows: int = 256) -> bytes:
    """A block (64 tracks, 256 rows by default), every cell used (MMDC: packed in literal runs of 128 bytes)."""
    cells = bytes([0x01, 0x11, 0x23]) * (tracks * rows)
    if packed:
        cells = b''.join(bytes([len(cells[k:k + 128]) - 1]) + cells[k:k + 128] for k in range(0, len(cells), 128))
    return bytes([tracks, rows - 1]) + cells


@pytest.mark.parametrize('magic', [b'MMD0', b'MMDC'])
@pytest.mark.parametrize('tracks, rows, counts', [(64, 256, ((1, True), (2, False), (130, False))),
                                                  (4, 16, ((1, True), (4, True), (12, False), (130, False)))])
def test_med_block_pointers_that_repeat_are_refused_past_the_budget(magic: bytes, tracks: int, rows: int,
                                                                    counts: tuple) -> None:
    # Each pointer to a block read before claims the memory of its object and cells (512 and 128 bytes each,
    # #314): before, only its bytes counted, so pointers to a dense block loaded up to 4 times the file, its
    # cells taking about 40 times their bytes (MMDC before 1.2.7: 334 MB for 130 pointers to a 50 KB block).
    block = _dense_block(magic == b'MMDC', tracks, rows)
    for n, loads in counts:
        data = _mmd0([], [], (block,), n, magic)
        song, peak = _peak(lambda: _load_med(data))
        assert isinstance(song, MEDSong) == loads, (n, song)
        assert nodmod.probe_bytes(data).supported == loads, n
        if not loads:
            assert 'claim far more' in str(song)
        assert peak < 20 * len(data) + (2 << 20), (n, peak)


def test_med_untouched_mmd0_with_repeated_block_pointers_saves_as_stored() -> None:
    data = _mmd0([], [], (_dense_block(False, 4, 16),), 3)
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
    data = _mmd0([instrument], [0] * 8)
    song, peak = _peak(lambda: _load_med(data))                 # (690fb80 refused it; 1.2.5 took 8 MB and 16 MB)
    assert isinstance(song, MEDSong) and peak < 4 * len(data)
    assert song.to_bytes() == data
    if song.samples[0].is_opaque:
        return
    first, last = song.samples[0], song.samples[7]
    assert list(first.waveform) == list(last.waveform) == list(array.array('b', _pcm(0x20000)))
    first.waveform[0] = -first.waveform[0] or 5                # each slot's waveform is its own
    assert last.waveform[0] == array.array('b', _pcm(0x20000))[0]
    back = _load_med(song.to_bytes())
    assert back.samples[0].waveform[0] == first.waveform[0] and list(back.samples[7].waveform) == list(last.waveform)


@pytest.mark.parametrize('instrument', [_synth_instrument(1, 131070), struct.pack('>Ih', 0x20000, 0) + _pcm(0x20000)])
def test_med_slots_naming_one_instrument_count_against_the_load_budget(instrument: bytes) -> None:
    # #308: each slot decodes its own waveform or sound when read, and is stored whole in a file stored anew:
    # 63 slots naming one 1 MiB sample held 69 MiB once read, and saved as 65 MB. From the second slot on, each
    # counts its bytes against the budget of samples that read the same stored data again.
    data = _mmd0([instrument], [0] * 63)
    with pytest.raises(NotImplementedError, match="naming one stored sample"):
        _load_med(data)
    result = nodmod.probe_bytes(data)
    assert not result.supported and "naming one stored sample" in result.errors[0]
    assert nodmod.probe_bytes(_mmd0([instrument], [0] * 8)).supported


def test_med_probe_and_load_agree_on_mmdc_packed_blocks_that_repeat() -> None:
    # A 64-track, 256-row block packed as runs of a cell and 9 zeros: it unpacks to 2.4 times its 20 KiB, far
    # less than 128 times the file; a second pointer to it claims the memory of its 16,384 cells (#314).
    sparse = bytes([64, 255]) + (bytes([0x02, 0x01, 0x11, 0x23, 0xF7])) * (64 * 256 // 4)
    for n, loads in ((1, True), (2, False), (8, False)):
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


# Samples reading the same stored data again (#292) -------------------------------------------------------------

def _imps(data) -> list[int]:
    return [at for at in range(len(data)) if data[at:at + 4] == b'IMPS']


def _it_shared(cls, n: int, frames: int, compressed: bool) -> bytes:
    """``n`` IT (or MPTM) sample headers pointing at the first one's ``frames`` bytes (compressed: claiming
    8 frames for each byte from there to the end of the file)."""
    song = cls()
    song.load_sample_from_raw(_pcm(frames), 1)
    for _ in range(n - 1):
        song.load_sample_from_raw(bytes([0x22]) * 2, 1)
    data = bytearray(song.to_bytes())
    heads = _imps(data)
    ptr = struct.unpack_from('<I', data, heads[0] + 0x48)[0]
    for at in heads:
        struct.pack_into('<II', data, at + 0x30, 8 * (len(data) - ptr) if compressed else frames, 0)
        struct.pack_into('<I', data, at + 0x48, ptr)
        data[at + 0x12] |= 0x08 if compressed else 0
    return bytes(data)


def _scrs_shared(cls, n: int, frames: int, stereo: bool = False) -> bytes:
    """``n`` S3M (or STX) sample headers pointing at the first one's ``frames`` bytes (stereo: as many frames
    of each channel, the left one, then the right one)."""
    song = cls()
    song.load_sample_from_raw(_pcm(frames * (2 if stereo else 1)), 1, sample_idx=1)
    for i in range(2, n + 1):
        song.load_sample_from_raw(bytes([0x22]) * 2, 1, sample_idx=i)
    data = bytearray(song.to_bytes())
    heads = [at - 76 for at in range(len(data)) if data[at:at + 4] == b'SCRS']
    struct.pack_into('<I', data, heads[0] + 16, frames)
    pointer = data[heads[0] + 13:heads[0] + 20]                    # (paragraph and length)
    for at in heads:
        data[at + 13:at + 20] = pointer
        data[at + 31] |= 0x02 if stereo else 0
    return bytes(data)


def _ptm_shared(frames: int) -> bytes:
    song = nodmod.PTMSong()
    song.load_sample_from_raw(_pcm(frames), 1, sample_idx=1)
    for i in range(2, 256):
        song.load_sample_from_raw(bytes([0x22]) * 2, 1, sample_idx=i)
    data = bytearray(song.to_bytes())
    pointer = data[608 + 18:608 + 26]                              # (offset and length)
    for i in range(255):
        data[608 + 80 * i + 18:608 + 80 * i + 26] = pointer
    return bytes(data)


def _stm_shared(frames: int) -> bytes:
    song = nodmod.STMSong()
    song.load_sample_from_raw(_pcm(frames), 1, sample_idx=1)
    for i in range(2, 32):
        song.load_sample_from_raw(bytes([0x22]) * 2, 1, sample_idx=i)
    data = bytearray(song.to_bytes())
    pointer = data[48 + 14:48 + 18]                                # (paragraph and length)
    for i in range(31):
        data[48 + 32 * i + 14:48 + 32 * i + 18] = pointer
    return bytes(data)


def _dbm_shared(frames: int) -> bytes:
    song = nodmod.DBMSong()
    song.load_sample_from_raw(_pcm(frames), 1)
    for _ in range(254):
        song.load_sample_from_raw(bytes([0x22]) * 2, 1)
    data = bytearray(song.to_bytes())
    at = data.find(b'INST') + 8
    for i in range(255):
        struct.pack_into('>H', data, at + 50 * i + 30, 1)          # every instrument plays sample 1
    return bytes(data)


def _mdl_chunks(data):
    pos = 5
    while pos + 6 <= len(data):
        size = struct.unpack_from('<I', data, pos + 2)[0]
        yield bytes(data[pos:pos + 2]), pos, size
        pos += 6 + size


def _mdl_shared(frames: int) -> bytes:
    song = nodmod.MDLSong()
    for i in range(255):
        song.new_instrument(f'i{i}')
        song.load_sample_from_raw(i + 1, _pcm(frames) if i == 0 else bytes([0x22]) * 2, 1)
    data = bytearray(song.to_bytes())
    first = next(data[pos + 7] for tag, pos, _ in _mdl_chunks(data) if tag == b'IS')
    for tag, pos, _ in _mdl_chunks(data):
        if tag == b'II':                                           # every range plays the first stored sample
            at = pos + 7
            for _ in range(data[pos + 6]):
                for k in range(data[at + 1]):
                    data[at + 34 + 14 * k] = first
                at += 34 + 14 * data[at + 1]
    return bytes(data)


def _ams_shared(frames: int) -> bytes:
    from .test_ams import _instrument, _sample_v2, _v2
    source = _instrument([_sample_v2(frames, name=b'big')], name=b'src')
    shadows = [_instrument([_sample_v2(frames, name=b'echo')], name=b'sh', shadow=1) for _ in range(254)]
    return _v2([(16, {})], [0], [source] + shadows, _pcm(frames))


_SHARED = {
    'it': lambda: _it_shared(nodmod.ITSong, 99, 40000, False),
    'it compressed': lambda: _it_shared(nodmod.ITSong, 99, 40000, True),
    'mptm': lambda: _it_shared(nodmod.MPTMSong, 99, 40000, False),
    'mptm compressed': lambda: _it_shared(nodmod.MPTMSong, 99, 40000, True),
    's3m': lambda: _scrs_shared(nodmod.S3MSong, 99, 40000),
    's3m stereo': lambda: _scrs_shared(nodmod.S3MSong, 60, 20000, stereo=True),
    'stx': lambda: _scrs_shared(nodmod.STXSong, 31, 60000),
    'stm': lambda: _stm_shared(60000),
    'ptm': lambda: _ptm_shared(40000),
    'dbm': lambda: _dbm_shared(40000),
    'mdl': lambda: _mdl_shared(40000),
    'ams': lambda: _ams_shared(40000),
}


@pytest.mark.parametrize('case', list(_SHARED))
def test_samples_reading_one_stored_sample_again_are_refused_past_4_times_the_file(case: str) -> None:
    data = _SHARED[case]()
    song, peak = _peak(lambda: load_song(io.BytesIO(data)))
    # Before: each header decoded the data again, up to 400 times the file's size.
    assert isinstance(song, NotImplementedError) and 'read the same stored data again' in str(song)
    assert peak < 4 * len(data) + (1 << 20)
    probed = nodmod.probe_bytes(data)
    assert not probed.supported and 'read the same stored data again' in probed.errors[0]


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
@pytest.mark.parametrize('compressed', [False, True])
def test_it_samples_sharing_their_data_within_the_budget_load(cls, compressed: bool) -> None:
    data = _it_shared(cls, 3, 40000, compressed)
    song, peak = _peak(lambda: load_song(io.BytesIO(data)))
    assert nodmod.probe_bytes(data).supported
    waves = [bytes(smp.waveform) for smp in song.samples]
    assert waves[0] == waves[1] == waves[2] and (compressed or waves[0] == _pcm(40000))
    assert peak < len(data) + (1 << 20)                  # (uncompressed: the first decoded, the others pending)


def _tiny_blocks(cls, n: int) -> bytes:
    """``n`` compressed samples, each a block of 1 byte claiming 0x8000 frames."""
    song = cls()
    for _ in range(n):
        song.load_sample_from_raw(bytes([1, 0, 0]), 1)
    data = bytearray(song.to_bytes())
    for at in _imps(data):
        struct.pack_into('<I', data, at + 0x30, 0x8000)
        data[at + 0x12] |= 0x08
    return bytes(data)


def test_it_compressed_samples_of_tiny_blocks_are_padded_within_the_budget() -> None:
    data = _tiny_blocks(nodmod.MPTMSong, 3999)
    song = load_song(io.BytesIO(data))
    frames = sum(len(smp.waveform) for smp in song.samples)
    # Before: 110 million frames (8 a byte of the rest of the file each); now the silent ones count as padding,
    # each block holding at most 8.
    assert frames <= len(data) + _PADDING_SLACK + 8 * 3999
    assert len(song.load_warnings) == 3999               # one a sample


# Padding (#302) ------------------------------------------------------------------------------------------------

def _mod_padded() -> bytes:
    song = nodmod.MODSong()
    for smp in song.samples:
        smp.waveform = array.array('b', _pcm(0x1FFFE))
        smp.volume = 64
    return song.to_bytes()[:1084 + 1024]


def _sfx_padded() -> bytes:
    song = nodmod.SFXSong()
    song.samples[0].waveform = array.array('b', _pcm(64))
    song.samples[0].volume = 64
    data = bytearray(song.to_bytes())
    at = (0x7C if len(song.samples) == 31 else 0x3C) + 20
    for i in range(len(song.samples)):
        struct.pack_into('>I', data, 4 * i, 0x20000)                # every sample claims 128 KiB
        struct.pack_into('>H', data, at + 30 * i + 22, 0xFFFF)
        data[at + 30 * i + 25] = 64
    return bytes(data[:data.find(_pcm(64))])


def _stm_padded() -> bytes:
    song = nodmod.STMSong()
    song.load_sample_from_raw(_pcm(64), 1, sample_idx=1)
    data = bytearray(song.to_bytes())
    at = data.find(_pcm(64))
    for i in range(31):                                               # every sample claims 64 KiB from there
        struct.pack_into('<4H', data, 48 + 32 * i + 14, at >> 4, 0xFFFF, 0, 0xFFFF)
        data[48 + 32 * i + 22] = 64
    return bytes(data[:at + 16])


@pytest.mark.parametrize('build', [_mod_padded, _sfx_padded, _stm_padded])
def test_mod_sfx_stm_samples_cut_short_are_padded_within_the_budget(build) -> None:
    data = build()
    song, peak = _peak(lambda: load_song(io.BytesIO(data)))
    frames = sum(len(smp.waveform) for smp in song.samples)
    assert frames <= len(data) + _PADDING_SLACK                   # (before: 2 to 4 MiB)
    assert peak < len(data) + 2 * _PADDING_SLACK
    assert len(song.samples[-1].waveform) <= 16                   # past the budget: the frames the file holds


def test_mdl_16_bit_packed_samples_with_no_data_count_2_bytes_a_frame() -> None:
    song = nodmod.MDLSong()
    for i in range(20):
        song.new_instrument(f'i{i}')
        song.load_sample_from_raw(i + 1, struct.pack('<h', 1000) * 4, 2)
    data = bytearray(song.to_bytes())
    for tag, pos, size in _mdl_chunks(data):
        if tag == b'IS':
            at = pos + 7
            for _ in range(data[pos + 6]):
                struct.pack_into('<I', data, at + 45, 0x80000)        # 0x40000 16-bit frames
                data[at + 58] |= 0x08 | 0x01                         # packed, 16-bit
                at += 59
        if tag == b'SA':                                             # packed sizes under 4: no data
            payload = struct.pack('<I', 2) + bytes(0x10000)
            data[pos + 2:pos + 6 + size] = struct.pack('<I', len(payload)) + payload
            break
    song = load_song(io.BytesIO(bytes(data)))
    frames = sum(len(smp.waveform) for smp in _sample_objects(song))
    assert 0 < 2 * frames <= len(data) + _PADDING_SLACK          # (before: 1 byte a frame, twice the frames)


def test_it_unsigned_and_delta_samples_cut_short_are_padded_with_silence() -> None:
    from .test_it_load import build_it, sample_header
    for cvt, stored in ((0x00, bytes([0x91]) * 100), (0x05, bytes([0x11]) + bytes(99))):
        data = build_it(samples=[(sample_header(cvt=cvt, length=1000), stored)])
        smp = load_song(io.BytesIO(data[:data.find(stored) + 100])).samples[0]
        # Before: an unsigned sample went on at -128, a delta one at its last value.
        assert list(smp.waveform) == [0x11] * 100 + [0] * 900, cvt


def test_it_stereo_sample_cut_in_its_left_channel_warns_once() -> None:
    data = _it_stereo(nodmod.ITSong, 0x1000).to_bytes()
    song = load_song(io.BytesIO(data[:data.find(_pcm(64)) + 0x800]))
    assert _channels(song.samples[0]) == (0x1000, 0x800, 0, 0)
    assert song.load_warnings == ["Sample 1 data is truncated; the missing part is silent."]   # (before, twice)


def test_ptm_sample_cut_short_is_padded_with_silence() -> None:
    song = nodmod.PTMSong()
    song.load_sample_from_raw(_pcm(1000), 1, sample_idx=1)
    data = song.to_bytes()
    smp = load_song(io.BytesIO(data[:data.find(bytes([0x11]) + bytes(63)) + 100])).samples[0]
    assert list(smp.waveform) == [0x11] * 100 + [0] * 900             # (before: 0x11 to the end)


def test_med_delta_sample_cut_short_is_padded_with_silence() -> None:
    data = _mmd0([struct.pack('>Ih', 1000, 0x40) + bytes([0x11]) + bytes(999)], [0])
    smp = _load_med(data[:len(data) - 900]).samples[0]
    assert list(smp.waveform) == [0x11] * 100 + [0] * 900             # (before: 0x11 to the end)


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


def _med_entry_files(n: int) -> dict[str, bytes]:
    """Well-formed MED files listing ``n`` small blocks (MMD0, MMD1, MMDC) or ``n`` one-order play sequences."""
    from .test_med import PCM, _block, _mmd, _mmd23, _sample
    from .test_med_synth_mmdc import _mmdc, _pack
    tiny = [(1, 1, {(0, 0): (13, 1, 0, 0)})] * n
    empty = _block(0, 4, 64, {})
    return {
        'mmd0': _mmd(0, tiny, list(range(min(n, 255)))),
        'mmd1': _mmd(1, tiny, list(range(min(n, 255)))),
        'mmdc': _mmdc([], list(range(min(n, 255))), packed=[empty[:2] + _pack(empty[2:]) for _ in range(n)]),
        'mmd2': _mmd23(2, [(4, 4, {}, [], None)], [(b'', [0], [])] * n, [0], [_sample(PCM)]),
    }


def test_med_files_of_many_small_blocks_or_play_sequences_load() -> None:
    # v1.2.7 before release counted 256 bytes for each one, and refused these from about 300 to 620 of them.
    for name, data in _med_entry_files(2000).items():
        song, peak = _peak(lambda: _load_med(data))
        assert isinstance(song, MEDSong), (name, song)
        assert nodmod.probe_bytes(data).supported, name
        assert peak < 2048 * 2000 + (1 << 20), (name, peak, len(data))   # (about 1 KiB a block, as in 1.2.6)


def _med_distinct_blocks(n: int, wide: int, rows: int = 1, null: int = 0) -> bytes:
    """An MMD0 file of one block of ``wide`` tracks and ``rows`` rows, then ``n`` distinct 1-track, 1-row blocks
    (5 stored bytes each, a note in each) and ``null`` block pointers of 0 (placeholders)."""
    raw = bytearray(MEDSong().to_bytes())
    raw[:4] = b'MMD0'
    song_at = struct.unpack_from('>I', raw, 8)[0]
    wide_at = len(raw)
    raw += bytes([wide, rows - 1]) + bytes(3 * wide * rows)
    blocks_at = len(raw)
    raw += bytes([1, 0, 0x01, 0x10, 0x00]) * n
    array_at = len(raw)
    raw += struct.pack('>I', wide_at) + b''.join(struct.pack('>I', blocks_at + 5 * k) for k in range(n))
    raw += bytes(4 * null)
    struct.pack_into('>I', raw, 16, array_at)
    struct.pack_into('>H', raw, song_at + 504, n + 1 + null)
    struct.pack_into('>I', raw, 4, len(raw))
    return bytes(raw)


@pytest.mark.parametrize('n, wide, loads', [(30000, 64, False), (6000, 64, False), (2000, 64, True),
                                            (30000, 4, True)])
def test_med_distinct_small_blocks_claim_the_grids_they_load_into(n, wide, loads) -> None:
    # #321: every block claims its object and its grid's cells at the song's width (medsong._LOAD_GRID_SLACK).
    # 30,000 distinct 1x1 MMD0 blocks next to one 64-track block (a 272 KB file) loaded, peaking at 32.6 MB, and
    # took 357 MB once every grid was built (each as wide as the 64-track one). #326: each block claims the most
    # it takes before its grid is built (at its own width) or once built (at the song's), about 20 KB here: 5,123
    # of them load at most (7,300 before), and 30,000 next to a 4-track block.
    data = _med_distinct_blocks(n, wide)
    song, peak = _peak(lambda: _load_med(data))
    assert isinstance(song, MEDSong) == loads == nodmod.probe_bytes(data).supported, (n, wide, song)
    if loads:
        assert len(song.patterns) == n + 1 and song.patterns[n].data[0][0].period
    else:
        assert 'claim far more memory' in str(song) and peak < 4 << 20, peak   # (refused before the blocks are read)


@pytest.mark.parametrize('null, wide, loads', [(1000, 64, False), (250, 64, False), (150, 64, True),
                                               (1000, 4, True)])
def test_med_placeholder_blocks_claim_the_grids_they_build(null, wide, loads) -> None:
    # #321: placeholders for blocks the file lacks (pointers of 0, up to 1,024 of them) build 64-row grids at the
    # song's width when read: 1,000 of them next to one 64-track block (an 18 KB file) took 365 MB once read. They
    # claim their grids too; at 4 channels (34 MB claimed, 23 MB once read) they still load. (#326: each claims
    # 504 KB at 64 channels, 530 KB before: 199 of them load at most, 189 did.)
    data = _med_distinct_blocks(0, wide, rows=64, null=null)
    song, _ = _peak(lambda: _load_med(data))
    assert isinstance(song, MEDSong) == loads == nodmod.probe_bytes(data).supported, (null, wide, song)
    if loads:
        assert len(song.patterns) == null + 1 and song.patterns[null].n_channels == wide


@pytest.mark.parametrize('version', [0, 2, 3])
@pytest.mark.parametrize('top, loads', [(255, False), (150, True)])
def test_med_placeholders_for_orders_past_the_blocks_claim_their_grids(version, top, loads) -> None:
    # #321: orders naming blocks past the file's load placeholders up to block 255; the probe reads every play
    # sequence's highest block (MMD2/MMD3) to count them as load does.
    from .test_med import PCM, _mmd, _mmd23, _sample
    if version == 0:
        data = _mmd(0, [(64, 64, {})], [0, top])
    else:
        data = _mmd23(version, [(64, 64, {}, [], None)], [(b'', [0], []), (b'', [0, top, 0x8000 + 300], [])], [0],
                      [_sample(PCM)])
    song, _ = _peak(lambda: _load_med(data))
    assert isinstance(song, MEDSong) == loads == nodmod.probe_bytes(data).supported, (version, top, song)
    if loads:
        assert len(song.patterns) == top + 1


def _dense_cells(tracks: int, rows: int) -> dict:
    """Every cell of a block holding a note, an instrument and a command, varying from cell to cell."""
    return {(row, ch): (1 + (row * 7 + ch) % 60, 1 + (row + ch) % 31, (1, 3, 4, 0xC)[ch % 4], (row * ch) & 0xFF)
            for row in range(rows) for ch in range(tracks)}


def _dense_med(fmt: str, n: int, tracks: int = 64, rows: int = 256, tail: list | None = None,
               played: bool = False) -> bytes:
    """A file of ``n`` dense blocks (see ``_dense_cells``), then the blocks ``tail`` (``[(tracks, rows)]``, empty),
    playing the first block (``played``: each dense block in turn)."""
    seq = list(range(min(n, 200))) if played else [0]
    from .test_med import PCM, _block, _mmd, _mmd23, _sample
    from .test_med_synth_mmdc import _mmdc, _pack
    cells = _dense_cells(tracks, rows)
    tail = tail or []
    if fmt in ('MMD2', 'MMD3'):
        blocks = [(tracks, rows, cells, [], None)] * n + [(t, r, {}, [], None) for t, r in tail]
        return _mmd23(int(fmt[3]), blocks, [(b'', seq, [])], [0], [_sample(PCM)])
    if fmt == 'MMDC':
        packed = [blob[:2] + _pack(blob[2:]) for blob in
                  [_block(0, tracks, rows, cells)] * n + [_block(0, t, r, {}) for t, r in tail]]
        return _mmdc([], seq, packed=packed)
    return _mmd(int(fmt[3]), [(tracks, rows, cells)] * n + [(t, r, {}) for t, r in tail], seq)


@pytest.mark.parametrize('fmt', ['MMD0', 'MMD1', 'MMD2', 'MMD3', 'MMDC'])
def test_med_dense_full_width_blocks_pay_for_their_grids(fmt: str, monkeypatch) -> None:
    # #326: each 64-track cell claimed 128 bytes once its grid is built and stores 3 or 4, so dense full-width
    # files claimed about 32 to 43 times their size, against 4 times plus 96 MiB: those of more than about
    # 3.6 MB of blocks (2.6 MB in MMD0) were refused. Each block now earns 73 bytes for each byte it stores, up
    # to its own claim (medsong._GRID_EARN; a cell claims 224 bytes and a row 128). With no slack, 4 such blocks (a 197
    # to 263 KB file) load, as a 10 MB file does with it.
    from nodmod import medsong
    monkeypatch.setattr(medsong, '_LOAD_GRID_SLACK', 0)
    data = _dense_med(fmt, 4)
    song = _load_med(data)
    assert nodmod.probe_bytes(data).supported
    assert len(song.patterns) == 4 and song.patterns[3].n_channels == 64 and song.patterns[3].data[63][255].period


@pytest.mark.parametrize('fmt', ['MMD1', 'MMD3'])
@pytest.mark.parametrize('n, null, loads', [(8, 0, True), (25, 0, False), (0, 1, False)])
def test_med_dense_block_earns_no_more_than_its_own_grid(fmt: str, n: int, null: int, loads: bool,
                                                         monkeypatch) -> None:
    # #326: what a block's stored bytes earn pays for its own grid only. One dense 64-track, 256-row block earns
    # more than its grid claims from MMD1 on (292 bytes for its 4 stored for a cell, against 224): that surplus
    # (about 1.06 MB) does not pay for the grids of empty 1-track blocks next to it (about 20 KB each, at the
    # song's width) or of a placeholder (504 KB). With no slack, only 4 times the file's size (262 KB) does.
    from nodmod import medsong
    monkeypatch.setattr(medsong, '_LOAD_GRID_SLACK', 0)
    data = bytearray(_dense_med(fmt, 1, tail=[(1, 1)] * n))
    if null:
        data, _ = _with_null_blocks(data, null)
    assert len(data) < 66 << 10
    song, _ = _peak(lambda: _load_med(bytes(data)))
    assert isinstance(song, MEDSong) == loads == nodmod.probe_bytes(bytes(data)).supported, (fmt, n, null, song)
    if not loads:
        assert 'claim far more memory' in str(song)


def _with_null_blocks(data: bytearray, null: int) -> tuple[bytearray, int]:
    """``data`` with ``null`` block pointers of 0 (placeholders) after its blocks: the block array moved to
    its end."""
    song_at = struct.unpack_from('>I', data, 8)[0]
    n_blocks = struct.unpack_from('>H', data, song_at + 504)[0]
    array_at = struct.unpack_from('>I', data, 16)[0]
    pointers = data[array_at:array_at + 4 * n_blocks]
    data += bytes(len(data) & 1)
    moved = len(data)
    data += pointers + bytes(4 * null)
    struct.pack_into('>I', data, 16, moved)
    struct.pack_into('>H', data, song_at + 504, n_blocks + null)
    struct.pack_into('>I', data, 4, len(data))
    return data, moved


def _peak_built(data: bytes, read: str = 'build') -> tuple[MEDSong, int]:
    """Load ``data`` and read it through ``read`` (see ``_READS``; by default, build every pattern's grid):
    ``(the song, the peak traced bytes)``."""
    def build() -> MEDSong:
        song = _load_med(data)
        _READS[read](song)
        return song
    return _peak(build)


# The read paths that may keep something for the cells of a block whose grid is not built (#326).
_READS = {
    'build': lambda song: [pat.data for pat in song.patterns] and None,
    'iter_cells': lambda song: sum(1 for _ in song.iter_cells(sequence_only=False)),
    'iter_cells_raw': lambda song: sum(1 for _ in song.iter_cells(sequence_only=False, resolved=False)),
    'iter_cells_seq': lambda song: sum(1 for _ in song.iter_cells()),
    'iter_effects': lambda song: sum(1 for _ in song.iter_effects(sequence_only=False, include_empty=True)),
    'iter_rows': lambda song: sum(1 for _ in song.iter_rows(sequence_only=False)),
    'get_note': lambda song: sum(1 for k, idx in enumerate(song.pattern_seq)
                                 for row in range(min(4, song.patterns[idx].n_rows))
                                 for ch in range(min(4, song.patterns[idx].n_channels)) if song.get_note(k, row, ch)),
    'view': lambda song: song.view() and None,
    'diff': lambda song: song.diff(song) and None,
    'duration': lambda song: song.get_song_duration(),
    'to_ascii': lambda song: len(song.to_ascii(sequence_only=False)),
}


@pytest.mark.parametrize('fmt', ['MMD0', 'MMD1'])
@pytest.mark.parametrize('n, tracks, rows', [(200, 64, 1), (20, 1, 256), (50, 8, 16), (100, 4, 64), (4, 64, 64)])
def test_med_dense_blocks_take_no_more_than_their_grids_claim(fmt: str, n: int, tracks: int, rows: int) -> None:
    # #326: before its grid is built, a block keeps a table of notes for each channel holding some (about 240
    # bytes) and each note (165 to 190 bytes, each with a string of its own for its effect); once built, its
    # grid took 137 to 156 bytes a cell. Its claim (medsong._block_memory) counted 64 bytes a channel and 128 a
    # cell, below both: 200 dense 64-track, 1-row blocks took 26 KB each against 13.8 KB claimed. It now counts
    # 256 and 176, and the cells share their effects' strings (120 to 150 bytes a note, 95 to 115 a built cell):
    # blocks that store every cell take at most their claim.
    from nodmod.medsong import _grids_claim
    data = _dense_med(fmt, n, tracks, rows)
    song, peak = _peak_built(data)
    assert isinstance(song, MEDSong) and len(song.patterns) == n
    assert peak < _grids_claim([(tracks, rows)] * n, n) + (256 << 10), peak


def test_med_equal_effects_share_storage_across_blocks() -> None:
    song = _load_med(_dense_med('MMD1', 2, tracks=4, rows=8))
    first, second = (pattern.data[1][2] for pattern in song.patterns)
    assert first is not second
    assert first.effect == "0302" and first.effect is second.effect


def _tight_claim(data: bytes, n_patterns: int) -> int:
    """What the patterns of an MMD0 or MMDC file claim, its packed blocks holding at most as many cells that are
    not empty as the bytes they store as they are (see medsong._grids_too_large)."""
    from nodmod import _mmdc
    from nodmod.medsong import _grids_claim
    song_at, array_at = struct.unpack_from('>I', data, 8)[0], struct.unpack_from('>I', data, 16)[0]
    blocks, cells = [], []
    for k in range(struct.unpack_from('>H', data, song_at + 504)[0]):
        at = struct.unpack_from('>I', data, array_at + 4 * k)[0]
        if at:
            tracks, rows = data[at], data[at + 1] + 1
            blocks.append((tracks, rows))
            counts = _mmdc.packed_counts(data[at + 2:], 3 * tracks * rows) if data[:4] == b'MMDC' else None
            cells.append(counts[1] if counts else None)
    return _grids_claim(blocks, n_patterns, cells)


@pytest.mark.parametrize('case', ['tiny', 'placeholders', 'mmdc', 'mmdc-wide'])
def test_med_narrow_and_empty_blocks_take_no_more_than_their_grids_claim(case: str) -> None:
    # #326: a block claims the most it takes before its grid is built, at its own width, holding at most as many
    # notes as cells it stores (an MMDC block: as bytes it stores as they are), or once its grid is built, at the
    # song's width: narrow blocks in a wide song, and blocks the file packs empty, no longer claim a note for each
    # cell at the song's width (the 2,000 4-track, 64-row MMDC blocks below claimed 96 MB of the 96 MiB slack;
    # they now claim 67 MB, and take 48 MB).
    from .test_med_synth_mmdc import _mmdc, _pack
    from .test_med import _block
    empty = _block(0, 4, 64, {})
    data = {'tiny': lambda: _med_distinct_blocks(2000, 64),
            'placeholders': lambda: _med_distinct_blocks(0, 64, rows=64, null=100),
            'mmdc': lambda: _mmdc([], [0], packed=[empty[:2] + _pack(empty[2:])] * 2000),
            'mmdc-wide': lambda: _dense_med('MMDC', 1, rows=64, tail=[(4, 64)] * 100)}[case]()
    song, peak = _peak_built(data)
    assert isinstance(song, MEDSong) and nodmod.probe_bytes(data).supported
    assert peak < _tight_claim(data, len(song.patterns)), peak
    if case == 'mmdc':
        assert _tight_claim(data, 2000) < 0.7 * ((4 * len(data)) + (96 << 20))


@pytest.mark.parametrize('fmt', ['MMD0', 'MMD1', 'MMDC'])
def test_med_dense_full_width_files_take_at_most_what_their_bytes_earn(fmt: str, monkeypatch) -> None:
    # #326: a file of dense 64-track blocks takes at most 4 times its size and what its blocks earn
    # (medsong._GRID_EARN for each byte), the slack aside: about 40 times its size in MMD0, 30 from MMD1 on, and
    # 62 and 47 once read cell by cell without building the grids (with 40 earned, they took more than the 44
    # times allowed once built: 62 in MMD0).
    from nodmod import medsong
    from nodmod.medsong import _GRID_EARN, _LOAD_FACTOR
    monkeypatch.setattr(medsong, '_LOAD_GRID_SLACK', 0)
    data = _dense_med(fmt, 4, rows=128, played=True)       # (a read lists one pattern's cells at a time on top)
    for read in ('build', 'iter_cells', 'iter_effects', 'duration'):
        song, peak = _peak_built(data, read)
        assert isinstance(song, MEDSong) and peak < (_LOAD_FACTOR + _GRID_EARN) * len(data), (read, peak / len(data))


@pytest.mark.parametrize('read', list(_READS))
@pytest.mark.parametrize('fmt, n, tracks, rows', [('MMD0', 2, 64, 128), ('MMD0', 20, 1, 256), ('MMD1', 50, 8, 16),
                                                  ('MMD1', 50, 4, 64), ('MMD0', 200, 64, 1)])
def test_med_blocks_read_without_their_grids_take_no_more_than_their_claim(read: str, fmt: str, n: int, tracks: int,
                                                                           rows: int) -> None:
    # #326: reading the cells of a block whose grid is not built row by row (iter_cells and iter_effects over
    # every pattern, timing) keeps a list of each row's notes, about 64 bytes a note and 56 to 120 a row: 16 dense
    # 64-track, 256-row MMD0 blocks (a 0.79 MB file) kept 48.6 MB after iter_cells(sequence_only=False), 3.04 MB
    # a block against 2.90 MB claimed. Each note now claims 224 bytes and each row 128: every read path keeps
    # within the claim (and with no slack, within what dense blocks earn: see the test below).
    from nodmod.medsong import _grids_claim
    data = _dense_med(fmt, n, tracks, rows, played=True)
    # Warm up the shared effect decoding cache (at most 4,096 entries), as earlier tests do in a full run.
    _READS[read](_load_med(data))
    song, peak = _peak_built(data, read)
    assert isinstance(song, MEDSong) and len(song.patterns) == n, song
    assert peak < _grids_claim([(tracks, rows)] * n, n) + (256 << 10), peak


def test_med_blocks_repeating_a_dense_one_earn_nothing(monkeypatch) -> None:
    # #326: a block whose stored bytes overlap those of a block before it earns nothing for its grid.
    from nodmod import medsong
    monkeypatch.setattr(medsong, '_LOAD_GRID_SLACK', 0)
    monkeypatch.setattr(medsong, '_LOAD_STORED_SLACK', 1 << 30)      # (repeats past the stored budget)
    data = bytearray(_dense_med('MMD1', 2, rows=64))
    assert isinstance(_load_med(bytes(data)), MEDSong)       # (two copies: each earns its own grid)
    array_at = struct.unpack_from('>I', data, 16)[0]
    data[array_at + 4:array_at + 8] = data[array_at:array_at + 4]     # both pointers naming the first copy
    assert isinstance(_peak(lambda: _load_med(bytes(data)))[0], NotImplementedError)
    assert not nodmod.probe_bytes(bytes(data)).supported


@pytest.mark.parametrize('n_blocks, loads', [(1024, True), (1025, False)])
def test_med_blocks_listed_past_the_pointers_the_file_holds_are_bounded(n_blocks: int, loads: bool) -> None:
    from .test_med import _mmd
    data = bytearray(_mmd(0, [(4, 4, {})], [0]))
    struct.pack_into('>H', data, 52 + 504, n_blocks)
    struct.pack_into('>I', data, 16, len(data) - 2)               # the block array: 2 bytes of the last pointer
    song, peak = _peak(lambda: _load_med(bytes(data)))
    assert isinstance(song, MEDSong) == loads and peak < 1 << 20
    assert nodmod.probe_bytes(bytes(data)).supported == loads


@pytest.mark.parametrize('n', [50, 400, 1500])
def test_med_probe_and_load_agree_on_play_sequences_and_block_info(n: int) -> None:
    from .test_med import PCM, _mmd23, _sample
    seqs = _mmd23(2, [(4, 4, {}, [], None)], [(b'', [0], [])] * n, [0], [_sample(PCM)])
    info = _mmd23(3, [(1, 1, {}, [{(0, 0): (0x0F, 0x01)}], [bytes(1), bytes(1)])] * n, [(b'', [0], [])], [0],
                  [_sample(PCM)])
    for data in (seqs, info):
        song, _ = _peak(lambda: _load_med(data))
        assert isinstance(song, MEDSong) and nodmod.probe_bytes(data).supported


def test_it_16_bit_sample_cut_inside_a_frame_is_silent_from_there() -> None:
    from .test_it_load import build_it, sample_header
    for cvt, frame in ((0x01, struct.pack('<h', 16)), (0x00, struct.pack('<H', 16 + 0x8000)),
                       (0x05, None), (0x03, struct.pack('>h', 16))):
        stored = (struct.pack('<h', 16) + bytes(2 * 999)) if frame is None else frame * 1000
        data = build_it(samples=[(sample_header(flags=0x01 | 0x02, cvt=cvt, length=1000), stored)])
        cut = data[:data.find(stored) + 2 * 500 + 1]                 # 500 frames, then one byte of frame 500
        wave = list(load_song(io.BytesIO(cut)).samples[0].waveform)
        # Plain signed data keeps the cut frame's low byte; the others are silent from it (an unsigned sample
        # read -32752 there, its missing byte padded before the conversion).
        assert wave == [16] * (501 if cvt == 0x01 else 500) + [0] * (499 if cvt == 0x01 else 500), cvt


@pytest.mark.parametrize('cls_name, most', [('MODSong', 1.2), ('XMSong', 2.2)])
def test_load_of_a_module_with_trailing_data_does_not_copy_the_file(cls_name: str, most: float, tmp_path) -> None:
    # MOD and XM loads copied the whole file into a bytearray, and XM sliced the bytes after its header and
    # after its patterns too: 2 and 6 times the size of a module with 10 MB of trailing data. XM keeps what
    # follows its last sample to save it back (as SoundFX, FAR, IT and others do), so it holds that once more.
    data = getattr(nodmod, cls_name)().to_bytes() + bytes(10 * 1000 * 1000)
    path = tmp_path / 'trailing.bin'
    path.write_bytes(data)
    load_song(str(path))                                   # (warm up: imports and tables)
    loaded, peak = _peak(lambda: load_song(str(path)))
    assert type(loaded).__name__ == cls_name
    assert peak < most * len(data), peak / len(data)
