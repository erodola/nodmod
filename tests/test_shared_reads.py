"""Stored data that a module reads more than once stays bounded in load and probe (#308, #311).

- IT/MPTM compressed samples: a run of empty blocks (block size 0) is skipped at once, and the stored bytes
  a sample's blocks span count against the load's budget when they repeat, even where they decode to fewer.
- IT/MPTM pattern pointers that repeat or overlap read their packed bytes again, up to 4 times the file's
  size plus 64 KiB in all; past that the load and the probe refuse the file.
"""
from __future__ import annotations

import cProfile
import io
import pstats
import struct
import tracemalloc

import pytest

import nodmod


def _calls(fn):
    """``(fn(), number of function calls it made)``; an exception from ``fn`` is returned in place of its result."""
    profile = cProfile.Profile()
    profile.enable()
    try:
        result = fn()
    except NotImplementedError as exc:
        result = exc
    finally:
        profile.disable()
    return result, pstats.Stats(profile).total_calls      # type: ignore[attr-defined]


def _load(cls, data: bytes):
    song = cls()
    song.load(io.BytesIO(data))
    return song


def _imps(data) -> list[int]:
    return [at for at in range(len(data)) if data[at:at + 4] == b'IMPS']


# Compressed samples over empty blocks (#311) -------------------------------------------------------------------

def _empty_blocks(cls, n: int, zeros: int) -> bytes:
    """``n`` compressed samples of 1 frame, all pointing at ``zeros`` zero bytes (``zeros // 2`` empty blocks)."""
    song = cls()
    for _ in range(n):
        song.load_sample_from_raw(b'\x00\x00', 1)
    data = bytearray(song.to_bytes())
    at = len(data)
    data += bytes(zeros)
    for head in _imps(data):
        struct.pack_into('<I', data, head + 0x30, 1)
        struct.pack_into('<I', data, head + 0x48, at)
        data[head + 0x12] |= 0x08
    return bytes(data)


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
def test_it_compressed_samples_over_runs_of_empty_blocks_are_refused_quickly(cls) -> None:
    data = _empty_blocks(cls, 500, 20 * 1024)
    # Before: each sample walked its 10,240 empty blocks one at a time (4 s to load, 2.4 s to probe, the
    # probe accepting the file); now runs of empty blocks are skipped at once, and the 20 KiB each sample
    # spans count as read again.
    probed, probe_calls = _calls(lambda: nodmod.probe_bytes(data))
    assert not probed.supported and 'read the same stored data again' in probed.errors[0]
    song, load_calls = _calls(lambda: _load(cls, data))
    assert isinstance(song, NotImplementedError) and 'read the same stored data again' in str(song)
    assert probe_calls < 200_000 and load_calls < 200_000


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
def test_it_compressed_samples_over_runs_of_empty_blocks_within_the_budget_load_quickly(cls) -> None:
    data = _empty_blocks(cls, 3, 200 * 1024)
    probed, probe_calls = _calls(lambda: nodmod.probe_bytes(data))
    assert probed.supported
    song, load_calls = _calls(lambda: _load(cls, data))
    assert [list(smp.waveform) for smp in song.samples] == [[0]] * 3        # each 1 silent frame
    assert probe_calls < 20_000 and load_calls < 20_000                    # (before: over 300,000 each)


def test_it_compressed_sample_after_empty_blocks_decodes_as_before() -> None:
    from nodmod._it_codec import _compressed_channel_end, _decompress_it_channel
    block = b'\x05\x00' + bytes([0x11, 0x01, 0x00, 0x00, 0x00])        # one block of 5 bytes
    for zeros in (0, 2, 6, 0x1000, 0x1002, 0x3001):
        data = bytes(zeros) + block
        if zeros % 2:
            continue
        values, end = _decompress_it_channel(data, 0, 4, False, False)
        assert end == len(data) == _compressed_channel_end(data, 0, 4, False)
        assert list(values) == list(_decompress_it_channel(block, 0, 4, False, False)[0])
    # An odd run: the byte after the last empty block starts a block size (here 0x0500).
    data = bytes(3) + b'\x05'
    assert _compressed_channel_end(data, 0, 4, False) == 2 + 2 + 0x0500


# Pattern pointers that repeat (#308) ---------------------------------------------------------------------------

def _shared_patterns(cls, n_pat: int, rows: int = 200) -> bytes:
    """``n_pat`` pattern pointers naming one packed pattern of ``rows`` rows x 64 channels, a note on row 0
    of each channel and the same note again (1 byte a cell) on every other row."""
    song = cls()
    while len(song.patterns) < n_pat:
        song.add_pattern()
    raw = bytearray(song.to_bytes())
    ordnum, insnum, smpnum, patnum = struct.unpack_from('<4H', raw, 0x20)
    table = 0xC0 + ordnum + 4 * insnum + 4 * smpnum
    body = bytearray()
    for ch in range(64):
        body += bytes([0x80 | (ch + 1), 0x11, 60])
    body.append(0)
    for row in range(1, rows):
        for ch in range(64):
            body += bytes([0x80 | (ch + 1), 0x10]) if row == 1 else bytes([ch + 1])
        body.append(0)
    at = len(raw)
    raw += struct.pack('<HH4x', len(body), rows) + body
    for k in range(patnum):
        struct.pack_into('<I', raw, table + 4 * k, at)
    return bytes(raw)


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
def test_it_pattern_pointers_that_repeat_are_refused_past_4_times_the_file(cls) -> None:
    data = _shared_patterns(cls, 200)
    tracemalloc.start()
    try:
        song = _load(cls, data)
    except NotImplementedError as exc:
        song = exc
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Before: 200 patterns of 12,800 stored cells each from a 14.5 KB file (397 MiB once their grids were built).
    assert isinstance(song, NotImplementedError) and 'read the same packed pattern data again' in str(song)
    assert peak < 1 << 20
    probed = nodmod.probe_bytes(data)
    assert not probed.supported and 'read the same packed pattern data again' in probed.errors[0]


@pytest.mark.parametrize('cls', [nodmod.ITSong, nodmod.MPTMSong])
def test_it_pattern_pointers_that_repeat_within_the_budget_load_as_separate_patterns(cls) -> None:
    data = _shared_patterns(cls, 3, rows=16)
    assert nodmod.probe_bytes(data).supported
    song = _load(cls, data)
    assert [str(p.data[5][7]) for p in song.patterns] == [str(song.patterns[0].data[5][7])] * 3
    song.patterns[1].data[5][7].period = 'C-4'
    assert song.patterns[0].data[5][7].period != 'C-4' and song.patterns[2].data[5][7].period != 'C-4'


# PTM samples naming one stored sample (#311) -------------------------------------------------------------------

def test_ptm_8_and_16_bit_samples_naming_one_cut_short_sample_each_pad_their_own_way() -> None:
    from nodmod.ptmsong import _silent_tail
    song = nodmod.PTMSong()
    song.load_sample_from_raw(bytes([0x11]) * 1000, 1, sample_idx=1)
    song.load_sample_from_raw(bytes([0x22]) * 2, 1, sample_idx=2)
    data = bytearray(song.to_bytes())
    data[608 + 80 + 18:608 + 80 + 26] = data[608 + 18:608 + 26]       # sample 2 names sample 1's data
    data[608] |= 0x10                                                # sample 1 is 16-bit, sample 2 8-bit
    offset, length = struct.unpack_from('<II', data, 608 + 18)
    data = data[:offset + 101]                                       # cut inside a 16-bit frame
    loaded = nodmod.PTMSong()
    loaded.load(io.BytesIO(bytes(data)))
    stored = bytes(data[offset:])
    # Before: sample 2 shared sample 1's bytes, padded for 16 bits (byte 102 the running sum, not 0).
    assert loaded.samples[0]._ptm_body == _silent_tail(stored, length, 2)
    assert loaded.samples[1]._ptm_body == _silent_tail(stored, length, 1)


# MDL patterns naming one track (#308) --------------------------------------------------------------------------

def _mdl_shared_tracks(n_patterns: int) -> bytes:
    """``n_patterns`` patterns of 256 rows x 32 channels, every channel naming one track of 256 notes."""
    song = nodmod.MDLSong()
    song.set_n_channels(32)
    pat = song.patterns[0]
    for row in range(pat.n_rows):
        pat.data[0][row].period = 'C-4'
        pat.data[0][row].instrument_idx = 1
    data = bytearray(song.to_bytes())
    pos = 5
    while pos + 6 <= len(data):
        size = struct.unpack_from('<I', data, pos + 2)[0]
        if data[pos:pos + 2] == b'PA':
            ref = struct.unpack_from('<H', data, pos + 7 + 18)[0]
            body = bytes([n_patterns]) + (bytes([32, 255]) + bytes(16) + struct.pack('<H', ref) * 32) * n_patterns
            data[pos:pos + 6 + size] = b'PA' + struct.pack('<I', len(body)) + body
            break
        pos += 6 + size
    return bytes(data)


def test_mdl_patterns_naming_one_track_are_refused_past_4_times_the_file() -> None:
    data = _mdl_shared_tracks(255)
    tracemalloc.start()
    try:
        song = _load(nodmod.MDLSong, data)
    except NotImplementedError as exc:
        song = exc
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Before: 2,088,960 notes (217 MiB) from a 21.5 KB file.
    assert isinstance(song, NotImplementedError) and 'name tracks that give more than' in str(song)
    assert peak < 32 << 20
    probed = nodmod.probe_bytes(data)
    assert not probed.supported and 'name tracks that give more than' in probed.errors[0]


def test_mdl_patterns_naming_one_track_within_the_budget_load() -> None:
    data = _mdl_shared_tracks(4)
    assert nodmod.probe_bytes(data).supported
    song = _load(nodmod.MDLSong, data)
    assert [str(p.data[31][63]) for p in song.patterns] == [str(song.patterns[0].data[0][0])] * 4


# S3M pattern parapointers that repeat (#308) -------------------------------------------------------------------

def _s3m_shared_patterns(n_pat: int) -> bytes:
    """``n_pat`` pattern parapointers naming one packed pattern of 64 rows x 32 channels, every cell a note."""
    song = nodmod.S3MSong()
    while len(song.patterns) < n_pat:
        song.add_pattern()
    raw = bytearray(song.to_bytes())
    ordnum, insnum, patnum = struct.unpack_from('<3H', raw, 32)
    table = 96 + ordnum + 2 * insnum
    body = bytearray()
    for _ in range(64):
        for ch in range(32):
            body += bytes([0x20 | ch, 0x41, 0x01])
        body.append(0)
    while len(raw) % 16:
        raw.append(0)
    at = len(raw)
    raw += struct.pack('<H', len(body) + 2) + body
    for k in range(patnum):
        struct.pack_into('<H', raw, table + 2 * k, at >> 4)
    return bytes(raw)


def test_s3m_pattern_parapointers_that_repeat_are_refused_past_4_times_the_file() -> None:
    data = _s3m_shared_patterns(100)
    tracemalloc.start()
    try:
        song = _load(nodmod.S3MSong, data)
    except NotImplementedError as exc:
        song = exc
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Before: 100 patterns of 2,048 stored cells each from a 14.6 KB file (14 MiB once their grids were built).
    assert isinstance(song, NotImplementedError) and 'read the same packed pattern data again' in str(song)
    assert peak < 1 << 20
    probed = nodmod.probe_bytes(data)
    assert not probed.supported and 'read the same packed pattern data again' in probed.errors[0]


def test_s3m_pattern_parapointers_that_repeat_within_the_budget_load_as_separate_patterns() -> None:
    data = _s3m_shared_patterns(4)
    assert nodmod.probe_bytes(data).supported
    song = _load(nodmod.S3MSong, data)
    assert [str(p.data[5][7]) for p in song.patterns] == [str(song.patterns[0].data[5][7])] * 4
    song.patterns[1].data[5][7].instrument_idx = 2
    assert [p.data[5][7].instrument_idx for p in song.patterns] == [1, 2, 1, 1]


def test_s3m_pattern_span_ends_where_its_64_rows_end() -> None:
    from nodmod.s3msong import _pattern_spans
    body = bytes([0x20 | 1, 0x41, 0x01, 0xE0 | 2, 0x41, 1, 32, 1, 2]) + bytes(64) + b'\xff' * 10
    data = bytes(16) + b'\x00\x00' + body
    read = lambda at, n: data[at:at + n]                                 # noqa: E731
    assert list(_pattern_spans(read, len(data), [0, 16])) == [(18, 18 + 9 + 64)]
    assert list(_pattern_spans(read, 30, [16])) == [(18, 30)]                  # (cut short: to the end of the file)


def _s3m_endless_patterns(n_pat: int, run: int, step: int) -> bytes:
    """``n_pat`` pattern parapointers into one run of ``run`` 0xFF bytes (cells of 6 bytes, no row ends), each
    ``step`` paragraphs past the one before (0: all naming its start)."""
    song = nodmod.S3MSong()
    raw = bytearray(song.to_bytes()[:96])
    struct.pack_into('<3H', raw, 32, 2, 0, n_pat)
    raw += bytes([0, 0xFF])
    table = len(raw)
    raw += bytes(2 * n_pat)
    raw += bytes(-len(raw) % 16)
    at = len(raw)
    raw += struct.pack('<H', run & 0xFFFF) + b'\xff' * run
    for k in range(n_pat):
        struct.pack_into('<H', raw, table + 2 * k, (at >> 4) + k * step)
    return bytes(raw)


@pytest.mark.parametrize('step', [0, 1])
def test_s3m_parapointers_into_a_pattern_with_no_row_ends_are_scanned_within_the_budget(step: int) -> None:
    data = _s3m_endless_patterns(1000, 40_000, step)
    # Before: each parapointer scanned the run to the end of the file again, all of them before the budget was
    # checked (millions of calls); now an offset is scanned once, and the check stops at the first pattern
    # past the budget.
    probed, probe_calls = _calls(lambda: nodmod.probe_bytes(data, filename='x.s3m'))
    song, load_calls = _calls(lambda: _load(nodmod.S3MSong, data))
    assert not probed.supported and 'read the same packed pattern data again' in probed.errors[0]
    assert isinstance(song, NotImplementedError) and 'read the same packed pattern data again' in str(song)
    assert probe_calls < 8_000 and load_calls < 8_000              # (before: about 19,000 each)
    read = []
    real_at = nodmod._module_io.Peek.at
    def counting_at(self, offset: int, length: int) -> bytes:
        got = real_at(self, offset, length)
        read.append(len(got))
        return got
    nodmod._module_io.Peek.at = counting_at                       # type: ignore[method-assign]
    try:
        nodmod.probe_bytes(data, filename='x.s3m')
    finally:
        nodmod._module_io.Peek.at = real_at                        # type: ignore[method-assign]
    assert sum(read) < 6 * len(data) + (1 << 16)                   # (before: about 20 MB)
