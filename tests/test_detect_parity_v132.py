"""Detection decides the same from a path, bytes, a container and a pipe, and load_song never returns an
empty song (#341); the MED probe charges the instrument pointers the file cuts off as load does, and
31-sample SoundFX files are not Soundtracker modules (#344); an OKT-titled MOD is a MOD in a container (#345)."""

from __future__ import annotations

import gzip
import io
import struct
import tracemalloc

import pytest

import nodmod
from nodmod import (DBMSong, MEDSong, MODSong, S3MSong, SFXSong, detect_format, detect_format_from_bytes,
                    load_song, load_song_from_bytes, probe_bytes, probe_file)
from nodmod import _module_io, loader


class _Pipe(io.RawIOBase):
    """A stream that cannot seek."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        return self._data.readinto(buffer)


def _everywhere(data: bytes, tmp_path, name: str = 'song') -> set:
    """What detection, probes and loads say of ``data`` from a path, bytes, gzip and a pipe."""
    path = tmp_path / name
    path.write_bytes(data)
    packed = gzip.compress(data)

    def load(fn):
        try:
            return type(fn()).__name__
        except (NotImplementedError, ValueError) as exc:
            return type(exc).__name__

    def probe(result):
        return result.detected_format, result.supported
    return {
        ('detect', detect_format(str(path)), detect_format_from_bytes(data), detect_format_from_bytes(packed),
         detect_format(_Pipe(data), filename=name), detect_format(_Pipe(packed), filename=name + '.gz')),
        ('probe', probe(probe_file(str(path))), probe(probe_bytes(data)), probe(probe_bytes(packed)),
         probe(probe_file(_Pipe(data), filename=name))),
        ('load', load(lambda: load_song(str(path))), load(lambda: load_song_from_bytes(data)),
         load(lambda: load_song_from_bytes(packed)), load(lambda: load_song(_Pipe(data), filename=name))),
    }


def _same(results: set) -> dict:
    """``{kind: the one answer}``, asserting every source gave it."""
    out = {}
    for kind, *answers in results:
        assert len(set(answers)) == 1, (kind, answers)
        out[kind] = answers[0]
    return out


def _mdl_of_many_chunks() -> bytes:
    """A Digitrakker module of more than 1,024 chunks whose bytes 29 and 44 hold an S3M's (the #341 file)."""
    buf = bytearray(b"DMDL\x11" + b"IN" + struct.pack("<I", 91) + bytes(91))
    for _ in range(1024):
        buf += b"XX" + struct.pack("<I", 0)
    buf[28:30] = b"\x1a\x10"
    struct.pack_into("<6H", buf, 32, 0, 0, 0, 0, 0x1320, 1)
    buf[44:48] = b"SCRM"
    buf += b"PP" + struct.pack("<I", 65000) + bytes(65000)
    return bytes(buf)


def test_mdl_of_too_many_chunks_is_refused_alike_and_never_loads_empty(tmp_path) -> None:
    answers = _same(_everywhere(_mdl_of_many_chunks(), tmp_path))
    assert answers == {'detect': 'mdl', 'probe': ('mdl', False), 'load': 'NotImplementedError'}


def _dbm_with_info_past_the_head() -> bytes:
    """A valid DigiBooster Pro module whose NAME chunk runs past 64 KiB, holding a MOD tag at byte 1080."""
    data = DBMSong().to_bytes()
    assert data[8:12] == b'NAME'
    length = struct.unpack_from('>I', data, 12)[0]
    name = bytearray(data[16:16 + length].ljust(70_000, b'\x00'))
    name[1080 - 16:1084 - 16] = b'M.K.'
    return data[:12] + struct.pack('>I', len(name)) + bytes(name) + data[16 + length:]


def test_dbm_whose_info_chunk_lies_past_the_head_is_a_dbm_everywhere(tmp_path) -> None:
    answers = _same(_everywhere(_dbm_with_info_past_the_head(), tmp_path))
    assert answers == {'detect': 'dbm', 'probe': ('dbm', True), 'load': 'DBMSong'}


@pytest.mark.parametrize('name', ['dbm', 'mdl'])
def test_the_song_information_chunk_counts_among_the_first_1024_chunks_only(name) -> None:
    from nodmod.probe import _start_header_passes

    def module(n_before: int) -> bytes:       # its song information chunk is chunk ``n_before + 1``
        if name == 'dbm':
            data = DBMSong().to_bytes()
            return data[:8] + (b'YYYY' + bytes(4)) * n_before + data[data.index(b'INFO'):]
        data = nodmod.MDLSong().to_bytes()
        return data[:5] + (b'YY' + bytes(4)) * n_before + data[data.index(b'IN', 5):]

    for n_before, passes in ((1023, True), (1024, False)):
        data = module(n_before)
        for src in (_module_io.Peek.of(data), _module_io.Peek(io.BytesIO(data), 1 << 16),
                    _module_io.Peek(_Pipe(data), 1 << 16)):
            assert _start_header_passes(name, src) is passes, (n_before, src)


def test_load_song_loads_the_format_the_probe_finds(monkeypatch) -> None:
    # Should detection on the head and the probe ever differ, the probe's format is loaded: never the empty
    # song of the other format.
    src = S3MSong()
    src.songname = 'probe wins'
    data = src.to_bytes()
    monkeypatch.setattr(loader, '_detect_format_from_data', lambda name, data: 'mdl')
    song = load_song_from_bytes(data)
    assert isinstance(song, S3MSong) and song.songname == 'probe wins'
    monkeypatch.setattr(loader, '_detect_format_from_data', lambda name, data: 'ams')
    assert isinstance(load_song_from_bytes(data), S3MSong)
    with pytest.raises(ValueError, match='Unsupported or unrecognized'):
        load_song_from_bytes(b'\x01' * 2000)


class _NoSeekForward(io.RawIOBase):
    """A stream that seeks back but fails seeking forward (as one keeping a window behind it may)."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._data.tell()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence != io.SEEK_SET or offset > self._data.tell():
            raise OSError("cannot seek forward")
        return self._data.seek(offset)

    def readinto(self, buffer) -> int:
        return self._data.readinto(buffer)


def test_a_stream_whose_seek_back_cannot_return_is_read_on_in_order() -> None:
    data = bytes(range(256)) * 1024
    stream = _NoSeekForward(data)
    with _module_io.Peek(stream, 1 << 16) as src:
        assert src.reads_forward
        assert src.at(70_000, 8) == data[70_000:70_008]
        assert src.whole() == data                       # (the head was read twice, offsets shifted by 64 KiB)


def test_mptm_through_a_stream_whose_seek_back_cannot_return() -> None:
    song = nodmod.MPTMSong()
    song.load_sample_from_raw([0.25, -0.25] * 60_000, 1)
    data = song.to_bytes()
    assert len(data) > 1 << 16 and detect_format_from_bytes(data) == 'mptm'
    assert detect_format(_NoSeekForward(data)) == 'mptm'
    assert probe_file(_NoSeekForward(data)).detected_format == 'mptm'


def _peak(fn) -> tuple[object, int]:
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_whole_of_a_file_holds_it_about_once(tmp_path) -> None:
    size = 10 * 1000 * 1000
    path = tmp_path / 'big.bin'
    path.write_bytes(bytes(range(256)) * (size // 256))

    def whole():
        with _module_io.Peek(str(path), 1 << 16) as src:
            return len(src.whole())
    length, peak = _peak(whole)
    assert length == size // 256 * 256
    assert peak < 1.1 * size, peak                       # (2 times its size before)


@pytest.mark.parametrize('kind', [bytearray, memoryview])
def test_detection_of_bytes_in_a_bytearray_or_memoryview_copies_only_the_head(kind) -> None:
    data = kind(MODSong().to_bytes() + bytes(10 * 1000 * 1000))
    fmt, peak = _peak(lambda: detect_format_from_bytes(data))
    assert fmt == 'mod'
    assert peak < 1 << 20, peak                          # (10 MB before)


def test_payload_reader_reads_a_memoryview_of_another_format() -> None:
    import array
    values = array.array('h', range(1000))
    reader = _module_io.payload_reader(memoryview(values))
    assert reader.read() == values.tobytes()
    assert detect_format_from_bytes(memoryview(MODSong().to_bytes())[::1]) == 'mod'
    with pytest.raises(TypeError):
        _module_io.payload_reader('text')


@pytest.mark.parametrize('tag', [b'SAMP', b'PBOD', b'SBOD'])
def test_mod_titled_like_okt_with_a_long_first_chunk_is_a_mod_in_a_container(tag, tmp_path) -> None:
    # A MOD over 64 KiB whose title starts with OKTASONG and an Oktalyzer chunk tag of more than 64 KiB: the
    # head does not show an Oktalyzer module (its first chunk is not the channel setup).
    from tests.test_detect_size_parity import _mod
    data = bytearray(_mod(100_000))
    data[:16] = b'OKTASONG' + tag + struct.pack('>I', 70_000)
    answers = _same(_everywhere(bytes(data), tmp_path, 'song.mod'))
    assert answers == {'detect': 'mod', 'probe': ('mod', True), 'load': 'MODSong'}


def test_okt_whose_first_chunk_is_its_channel_setup_is_detected_in_a_container() -> None:
    okt = nodmod.OKTSong()
    okt.load_sample_from_raw([0.1] * 80_000, 1)
    data = okt.to_bytes()
    assert len(data) > 1 << 16 and data[8:12] == b'CMOD'
    assert detect_format_from_bytes(gzip.compress(data)) == 'okt'
    assert detect_format(_Pipe(data)) == 'okt'


def test_med_probe_charges_the_instrument_pointers_the_file_cuts_off(monkeypatch) -> None:
    # The budget for zeros standing for what the end of the file cuts off: probe and load agree at its edge.
    from nodmod import _med_load, medsong
    song = MEDSong()
    for slot in range(20):
        song.load_sample_from_raw([0.1] * 16, slot + 1)
    data = bytearray(song.to_bytes())
    struct.pack_into('>I', data, 24, len(data) - 8)      # 72 of the 80 pointer bytes past the end
    data = bytes(data)
    for slack in range(-4 * len(data) - 8, -4 * len(data) + 120, 4):
        monkeypatch.setattr(medsong, '_LOAD_CUT_SLACK', slack)
        monkeypatch.setattr(_med_load, '_LOAD_CUT_SLACK', slack)
        supported = probe_bytes(data).supported
        try:
            load_song_from_bytes(data)
            loads = True
        except NotImplementedError:
            loads = False
        assert supported == loads, slack + 4 * len(data)


def _so31(signature: bytes = b'SO31') -> bytes:
    """A 31-sample SoundFX module whose header also passes the 15-sample Soundtracker checks."""
    lengths = [0] * 31
    lengths[10] = 0x200          # (bytes 42-43: a Soundtracker sample 1 of 512 words)
    lengths[11] = 0x10000        # (byte 45: its volume, 1)
    out = bytearray(struct.pack('>31I', *lengths))
    out += signature + struct.pack('>H', 0x3535) + bytes(14)
    out += bytes(30 * 31) + bytes([1, 0]) + bytes(128) + bytes(4)
    out[470] = 1                 # (a Soundtracker song length of 1)
    return bytes(out + bytes(1024) + bytes(sum(lengths)))


def test_valid_31_sample_soundfx_loads_as_soundfx_and_not_as_mod() -> None:
    data = _so31()
    for name in ('song.sfx', 'song.mod', 'song'):
        assert detect_format_from_bytes(data, filename=name) == 'sfx'
        song = load_song_from_bytes(data, filename=name)
        assert isinstance(song, SFXSong) and song.n_sample_slots == 31
    with pytest.raises(NotImplementedError, match="SoundFX one .*'SO31' signature at byte 124"):
        MODSong().load(io.BytesIO(data))


def test_damaged_31_sample_soundfx_is_refused_as_15_sample_ones_are() -> None:
    data = _so31(b'SX31')
    with pytest.raises(NotImplementedError, match="'SO31' signature at byte 124 reads b'SX31'"):
        MODSong().load(io.BytesIO(data))
    assert detect_format_from_bytes(data, filename='song') is None
    assert not probe_bytes(data, filename='song.mod').supported
    for name in ('song.mod', 'song.sfx'):
        with pytest.raises(NotImplementedError):
            load_song_from_bytes(data, filename=name)


def test_chunk_walk_past_the_head_of_a_container_or_a_pipe_keeps_nothing() -> None:
    # A DigiBooster Pro signature and a first chunk of 30 MB: the walk reads on to its end without keeping it.
    data = b'DBM0\x02\x00\x00\x00' + b'NAME' + struct.pack('>I', 30_000_000) + bytes(30_000_000)
    packed = gzip.compress(data, 1)
    for fn in (lambda: detect_format_from_bytes(packed), lambda: detect_format(_Pipe(data))):
        fmt, peak = _peak(fn)
        assert fmt == 'dbm' and peak < 8_000_000, peak          # (damaged: no INFO chunk; 60 MB kept before)


def test_a_container_read_ahead_is_decompressed_again_for_other_reads() -> None:
    from nodmod import _containers
    data = bytes(range(251)) * 1000
    with _containers.unwrap(_module_io.Peek.of(gzip.compress(data)), 'x.gz', 1 << 26) as inner:
        src = inner.src
        assert src.read_ahead(65_530, 12) == data[65_530:65_542]
        assert src.read_ahead(200_000, 8) == data[200_000:200_008]
        assert src.read_ahead(250_995, 50) == data[250_995:]
        assert src.at(100_000, 8) == data[100_000:100_008]
        assert src.whole() == data


def test_okt_chunks_end_at_the_first_other_id(tmp_path) -> None:
    # Trailing zeros were read as 1.25 million empty chunks, all kept: twice the file's size (#345 follow-up).
    song = nodmod.OKTSong()
    song.load_sample_from_raw([0.1, -0.1] * 500, 1)
    saved = song.to_bytes()
    data = saved + bytes(10_000_000)
    path = tmp_path / 'trailing.okt'
    path.write_bytes(data)
    load_song(str(path))                                   # (warm up)
    loaded, peak = _peak(lambda: load_song(str(path)))
    assert peak < 1.2 * len(data), peak / len(data)
    assert loaded.load_warnings == ["The 10000000 bytes after the last chunk start with no Oktalyzer chunk ID; "
                                    "they are ignored."]
    assert loaded.to_bytes() == saved
    assert probe_file(str(path)).supported and detect_format(str(path)) == 'okt'


def test_okt_channel_setup_after_another_chunk_id_is_not_found_anywhere(tmp_path) -> None:
    # Load, probe_file and detection read the chunks alike: a CMOD chunk after one of another ID is not the module's.
    saved = nodmod.OKTSong().to_bytes()
    assert saved[8:12] == b'CMOD'
    data = saved[:8] + b'XXXX' + bytes(4) + saved[8:] + bytes(70_000)
    assert not probe_bytes(data).supported and not probe_file(io.BytesIO(data)).supported
    with pytest.raises(NotImplementedError, match='no channel setup'):
        load_song_from_bytes(data)
    from nodmod.probe import _head_header_passes
    for src in (_module_io.Peek.of(data), _module_io.Peek(io.BytesIO(data), 1 << 16),
                _module_io.Peek(_Pipe(data), 1 << 16)):
        assert not _head_header_passes('okt', src)
