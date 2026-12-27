"""WAV sample I/O without pydub (#96).

The expected hashes were made by nodmod 1.1.4 (pydub 0.25.1 and audioop, with
ffmpeg for the files pydub's own parser could not read) from the WAVs built
below, so these tests compare with pydub itself rather than with a reading of it.
"""
from __future__ import annotations

import hashlib
import io
import math
import struct
from pathlib import Path

import pytest

from nodmod import MODSong, XMSong

def lcg_bytes(seed: int, n: int) -> bytes:
    x, out = seed, bytearray()
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(x >> 16 & 0xFF)
    return bytes(out)

def make_wav(width, channels, rate, tag=1, extensible=False, layout="plain", frames=300, seed=1):
    if tag == 3:
        raw = lcg_bytes(seed, frames * channels * 2)
        vals = [(int.from_bytes(raw[i:i + 2], 'little') / 65535.0) * 2.4 - 1.2 for i in range(0, len(raw), 2)]
        data = struct.pack(f'<{len(vals)}f', *vals)
    else:
        data = lcg_bytes(seed, frames * channels * width)
    fmt = struct.pack('<HHIIHH', 0xFFFE if extensible else tag, channels, rate, rate * width * channels,
                      width * channels, width * 8)
    if extensible:
        fmt += struct.pack('<HHIH', 22, width * 8, 0, tag) + b'\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71'
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_size = 0xFFFFFFFF if layout == "rf64" else len(data)
    data_chunk = b'data' + struct.pack('<I', data_size) + data
    if layout == "plain":
        chunks = fmt_chunk + data_chunk
    elif layout == "odd_unpadded":
        chunks = b'LIST' + struct.pack('<I', 5) + b'abcde' + fmt_chunk + data_chunk
    elif layout == "odd_padded":
        chunks = b'LIST' + struct.pack('<I', 5) + b'abcde\x00' + fmt_chunk + data_chunk
    elif layout == "fmt_after_data":
        chunks = data_chunk + fmt_chunk
    elif layout == "rf64":
        ds64 = b'ds64' + struct.pack('<I', 28) + struct.pack('<QQQI', 4 + len(fmt_chunk) + 8 + len(data) + 36,
                                                         len(data), frames, 0)
        chunks = ds64 + fmt_chunk + data_chunk
    body = b'WAVE' + chunks
    magic = b'RF64' if layout == "rf64" else b'RIFF'
    size = 0xFFFFFFFF if layout == "rf64" else len(body)
    return magic + struct.pack('<I', size) + body

_CASES = [
    (1, 1, 8287, 1, False, "plain"), (1, 2, 22050, 1, False, "plain"), (2, 1, 44100, 1, False, "plain"),
    (2, 2, 48000, 1, False, "plain"), (2, 3, 11025, 1, False, "plain"), (3, 1, 44100, 1, False, "plain"),
    (3, 2, 96000, 1, False, "plain"), (4, 2, 32000, 1, False, "plain"), (2, 2, 44100, 1, True, "plain"),
    (3, 6, 48000, 1, True, "plain"), (4, 1, 44100, 3, False, "plain"), (4, 2, 22050, 3, False, "plain"),
    (2, 2, 44100, 1, False, "odd_unpadded"), (2, 2, 44100, 1, False, "odd_padded"),
    (2, 1, 22050, 1, False, "fmt_after_data"), (2, 2, 44100, 1, False, "rf64"), (1, 1, 8363, 1, False, "rf64"),
]

def digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode() if not isinstance(p, (bytes, bytearray)) else p)
    return h.hexdigest()[:16]


# case: (MOD load_sample, XM load_sample) hashes
_PYDUB_LOADS = {
    (1, 1, 8287, 1, False, 'plain'): ('508c420d678003f3', '1d7867786b85fef9'),
    (1, 2, 22050, 1, False, 'plain'): ('9f4ff6ed8f059301', '431936a6998127a0'),
    (2, 1, 44100, 1, False, 'plain'): ('b69aff24968721de', 'cb32436ff2b99b8f'),
    (2, 2, 48000, 1, False, 'plain'): ('7bb6af0a4909176f', 'c4bc6a670f7c69fe'),
    (2, 3, 11025, 1, False, 'plain'): ('c31c79f1529b39f1', 'f3cb6a6fd7325a1d'),
    (3, 1, 44100, 1, False, 'plain'): ('903fc5d23833e15a', '10a44012354269b3'),
    (3, 2, 96000, 1, False, 'plain'): ('53f6e07871eaea89', '15a780fab30a4c40'),
    (4, 2, 32000, 1, False, 'plain'): ('e68d50ae58e62948', '8b2edbe0b86606e3'),
    (2, 2, 44100, 1, True, 'plain'): ('3e985b5986f8dbfe', '5af77ed8fd648b8b'),
    (3, 6, 48000, 1, True, 'plain'): ('69c55e2ff67dc265', '9fb709818f80c0a2'),
    (4, 1, 44100, 3, False, 'plain'): ('15b5b848ab0548e6', 'ef32ac2e48d8507d'),
    (4, 2, 22050, 3, False, 'plain'): ('b0cb1370f5135f87', 'b130620b93fa4cfd'),
    (2, 2, 44100, 1, False, 'odd_unpadded'): ('2ce4672ef9da4e7c', '4cbbf519b8ecb8be'),
    (2, 2, 44100, 1, False, 'odd_padded'): ('04c83541723e426f', '05dc6edf5f596545'),
    (2, 1, 22050, 1, False, 'fmt_after_data'): ('d6fe4268e5c95205', '16fb0cf94af80110'),
    (2, 2, 44100, 1, False, 'rf64'): ('89fd065f6e6a69dc', '43b1511014533589'),
    (1, 1, 8363, 1, False, 'rf64'): ('c9017a3f100ad9df', 'ed5b28c0fdd913a8'),
}

# MOD then XM save_sample to a Path: native rate, force_sample_rate=44100, =8000
_PYDUB_SAVES = ['3689e5957c21cfbc', 'a9d25a57de35ff7f', '4a2d7d871aee9ed5', 'aaf34297d69223a4', '42d7374f60f8f534', 'c40864925d28bf35']


@pytest.mark.parametrize("case", list(_PYDUB_LOADS), ids=lambda c: "-".join(map(str, c)))
def test_loads_match_pydub(tmp_path: Path, case) -> None:
    width, channels, rate, tag, extensible, layout = case
    path = tmp_path / "in.wav"
    path.write_bytes(make_wav(width, channels, rate, tag, extensible, layout, seed=_CASES.index(case) + 1))
    _, smp = MODSong().load_sample(str(path))
    xm = XMSong()
    xm.load_sample(xm.new_instrument("g"), path)                  # a Path works too
    x = xm.get_sample(1, 1)
    got = (digest(smp.waveform.typecode, smp.waveform.tobytes()),
           digest(x.waveform.typecode, x.waveform.tobytes(), x.is_16bit, x.relative_note, x.finetune))
    assert got == _PYDUB_LOADS[case]


def test_saves_match_pydub_and_take_paths_and_files(tmp_path: Path) -> None:
    mod = MODSong()
    mod.load_sample_from_raw([((i * 37) % 200 - 100) / 100 for i in range(700)], 1, input_sr=22050)
    source = tmp_path / "src.wav"
    source.write_bytes(make_wav(2, 2, 48000, seed=_CASES.index((2, 2, 48000, 1, False, "plain")) + 1))
    xm = XMSong()
    xm.load_sample(xm.new_instrument("s"), str(source))
    saves = []
    for force in (None, 44100, 8000):
        out = tmp_path / "save.wav"
        mod.save_sample(1, out, force_sample_rate=force)
        saves.append(digest(out.read_bytes()))
        xm.save_sample(1, 1, out, force_sample_rate=force)
        saves.append(digest(out.read_bytes()))
    assert saves == _PYDUB_SAVES
    buffer = io.BytesIO()
    xm.save_sample(1, 1, buffer)
    xm.save_sample(1, 1, str(tmp_path / "s.wav"))
    assert buffer.getvalue() == (tmp_path / "s.wav").read_bytes()
    buffer.seek(5)                                                 # read from the start, as pydub did
    _, smp = MODSong().load_sample(buffer)
    assert len(smp.waveform) > 0


def _float_wav(path: Path, values, channels: int = 1) -> str:
    data = struct.pack(f'<{len(values)}f', *values)
    fmt = struct.pack('<HHIIHH', 3, channels, 8363, 8363 * 4 * channels, 4 * channels, 32)
    body = b'WAVE' + b'fmt ' + struct.pack('<I', 16) + fmt + b'data' + struct.pack('<I', len(data)) + data
    path.write_bytes(b'RIFF' + struct.pack('<I', len(body)) + body)
    return str(path)


def test_float_specials_and_clipping_as_ffmpeg(tmp_path: Path) -> None:
    path = _float_wav(tmp_path / "f.wav", [0.5, math.nan, math.inf, -math.inf, -0.25, 1.0, -1.5])
    xm = XMSong()
    xm.load_sample(xm.new_instrument("f"), path)
    assert list(xm.get_sample(1, 1).waveform) == [16384, 0, 32767, -32768, -8192, 32767, -32768]


def test_mixing_many_channels_at_full_scale_does_not_overflow(tmp_path: Path) -> None:
    path = _float_wav(tmp_path / "f3.wav", [-1.0] * 9, channels=3)    # pydub failed here
    xm = XMSong()
    xm.load_sample(xm.new_instrument("f"), path)
    assert list(xm.get_sample(1, 1).waveform) == [-32768] * 3


@pytest.mark.parametrize("content, message", [
    (b"not a wav file at all", "not a WAV file"),
    (b"RIFF\x04\x00\x00\x00WAVE", "no fmt chunk"),
])
def test_bad_wavs_raise_value_error(tmp_path: Path, content: bytes, message: str) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        MODSong().load_sample(str(path))


def test_compressed_wavs_and_bad_rates_are_refused_clearly(tmp_path: Path) -> None:
    path = tmp_path / "alaw.wav"
    path.write_bytes(make_wav(1, 1, 8000, tag=6))                    # A-law
    with pytest.raises(ValueError, match="format 0x0006"):
        MODSong().load_sample(str(path))
    mod = MODSong()
    mod.load_sample_from_raw([0.5] * 10, 1)
    with pytest.raises(ValueError, match="sample rate"):
        mod.save_sample(1, str(tmp_path / "x.wav"), force_sample_rate=0)


# #156: S3M, STM, STX, 669 and IT read and write WAVs through nodmod._wav, as MOD and XM do.

from nodmod import Composer669Song, ITSong, PTMSong, S3MSong, STMSong, STXSong  # noqa: E402

_SHARED_WAV_FORMATS = [S3MSong, STMSong, STXSong, Composer669Song, ITSong]


def _wav_bytes(width=2, channels=1, rate=22050, tag=1, frames=64, layout="plain"):
    return make_wav(width, channels, rate, tag=tag, layout=layout, frames=frames, seed=7)


@pytest.mark.parametrize("cls", _SHARED_WAV_FORMATS)
def test_s3m_family_and_it_take_paths_and_file_objects(tmp_path: Path, cls) -> None:
    path = tmp_path / "kick.wav"
    path.write_bytes(_wav_bytes())
    song = cls()
    by_path = song.get_sample(song.load_sample(path))                       # pathlib.Path
    by_file = song.get_sample(song.load_sample(io.BytesIO(path.read_bytes())))
    assert list(by_path.waveform) == list(by_file.waveform) and len(by_path.waveform) > 0
    assert by_path.name == "kick" and by_file.name == ""
    out = tmp_path / "out.wav"
    song.save_sample(1, out)                                                 # pathlib.Path
    buffer = io.BytesIO()
    song.save_sample(1, buffer)
    assert out.read_bytes() == buffer.getvalue() and out.read_bytes()[:4] == b"RIFF"


@pytest.mark.parametrize("cls", [S3MSong, ITSong])
def test_s3m_and_it_load_float_and_many_channel_wavs(tmp_path: Path, cls) -> None:
    for name, content, channels in (("float", _wav_bytes(4, 1, tag=3), 1), ("six", _wav_bytes(2, 6), 1),
                                    ("stereo_float", _wav_bytes(4, 2, tag=3), 2)):
        path = tmp_path / f"{name}.wav"
        path.write_bytes(content)
        song = cls()
        smp = song.get_sample(song.load_sample(str(path)))
        assert smp.is_16bit and len(smp.waveform) == 64
        assert smp.is_stereo == (channels == 2)      # S3M keeps stereo too since #241


def test_s3m_family_wav_loads_match_xm_and_it_and_s3m_keeps_stereo(tmp_path: Path) -> None:
    path = tmp_path / "s.wav"
    path.write_bytes(_wav_bytes(3, 2, 44100))
    ptm = PTMSong()                                     # the S3M family's mono formats mix down as XM does
    xm = XMSong()
    inst = xm.new_instrument("x")
    mono = ptm.get_sample(ptm.load_sample(str(path)))
    assert not mono.is_stereo and mono.waveform_right is None
    assert list(mono.waveform) == list(xm.get_sample(inst, xm.load_sample(inst, str(path))).waveform)
    it = ITSong()
    smp = it.get_sample(it.load_sample(str(path)))
    assert smp.is_stereo and len(smp.waveform) == len(smp.waveform_right) == 64
    s3m = S3MSong()
    s3m_smp = s3m.get_sample(s3m.load_sample(str(path)))   # #241: S3M keeps stereo, as IT does
    assert s3m_smp.is_stereo and (list(s3m_smp.waveform), list(s3m_smp.waveform_right)) == \
        (list(smp.waveform), list(smp.waveform_right))


def test_truncated_fmt_chunk_raises_value_error(tmp_path: Path) -> None:
    data_chunk = b'data' + struct.pack('<I', 4) + b'\x00\x01\x02\x03'
    fmt_chunk = b'fmt ' + struct.pack('<I', 16) + struct.pack('<HHI', 1, 1, 8000)   # 8 of 16 bytes, then EOF
    body = b'WAVE' + data_chunk + fmt_chunk
    path = tmp_path / "short_fmt.wav"
    path.write_bytes(b'RIFF' + struct.pack('<I', len(body)) + body)
    for load in (lambda: MODSong().load_sample(str(path)), lambda: S3MSong().load_sample(str(path))):
        with pytest.raises(ValueError, match="truncated fmt chunk"):
            load()


def test_rf64_audio_stops_at_its_ds64_size(tmp_path: Path) -> None:
    clean = _wav_bytes(2, 1, layout="rf64")
    trailing = b'LIST' + struct.pack('<I', 12) + b'INFOISFT\x02\x00ab'
    (tmp_path / "clean.wav").write_bytes(clean)
    (tmp_path / "trailing.wav").write_bytes(clean + trailing)
    for cls in (S3MSong, ITSong):
        a, b = cls(), cls()
        clean_smp = a.get_sample(a.load_sample(str(tmp_path / "clean.wav")))
        trailing_smp = b.get_sample(b.load_sample(str(tmp_path / "trailing.wav")))
        assert list(clean_smp.waveform) == list(trailing_smp.waveform) and len(clean_smp.waveform) == 64
    mod = MODSong()
    mod.load_sample(str(tmp_path / "trailing.wav"))
    ref = MODSong()
    ref.load_sample(str(tmp_path / "clean.wav"))
    assert list(mod.get_sample(1).waveform) == list(ref.get_sample(1).waveform)


# Streams (#226) ----------------------------------------------------------------------------------------------------

import gzip  # noqa: E402
import os  # noqa: E402
import zipfile  # noqa: E402

import nodmod  # noqa: E402
from nodmod import _wav  # noqa: E402

_ONE_SAMPLE_ARG = {"MODSong", "MTMSong", "DIGISong", "OKTSong", "SFXSong", "STPSong", "S3MSong", "STMSong", "STXSong",
                   "Composer669Song", "FARSong", "PTMSong", "ULTSong", "ITSong", "MPTMSong", "DBMSong", "MEDSong",
                   "AMFSong", "DSMSong", "GDMSong", "PSMSong", "DTMSong", "DSymSong", "GTKSong", "GT2Song"}
_ALL_FORMATS = sorted(n for n in nodmod.__all__ if n.endswith("Song") and n != "Song")


def _load_sample(song, source) -> None:
    """Every format's load_sample: (fname, ...) or, with instruments, (instrument, fname)."""
    if type(song).__name__ in _ONE_SAMPLE_ARG:
        song.load_sample(source)
    else:
        song.load_sample(song.new_instrument(), source)


class _UnseekableFile(io.BytesIO):
    def seekable(self) -> bool:
        return False


class _UnseekableRaw(io.RawIOBase):
    """A pipe or an HTTP body: readable, cannot seek."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def readinto(self, b) -> int:
        return self._data.readinto(b)


def test_every_format_has_load_sample() -> None:
    assert len(_ALL_FORMATS) == len(nodmod._formats.FORMATS) and all(hasattr(getattr(nodmod, n), "load_sample") for n in _ALL_FORMATS)


@pytest.mark.parametrize("cls_name", _ALL_FORMATS)
def test_load_sample_from_a_non_seekable_zip_member(cls_name: str, tmp_path: Path) -> None:
    """A ZIP member read from a file that cannot seek has ``seek`` but cannot: it is read from where it is."""
    wav = _wav_bytes(2, 1, rate=8363)
    (tmp_path / "kick.wav").write_bytes(wav)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("kick.wav", wav)
    cls = getattr(nodmod, cls_name)
    by_path, by_member = cls(), cls()
    _load_sample(by_path, tmp_path / "kick.wav")
    with zipfile.ZipFile(_UnseekableFile(buffer.getvalue())) as zf, zf.open("kick.wav") as member:
        assert hasattr(member, "seek") and not member.seekable()
        _load_sample(by_member, member)
    assert by_member.diff(by_path) == []


def test_wav_streams_that_say_they_can_seek_but_cannot() -> None:
    """``gzip.GzipFile`` says it can seek even over a pipe; one that fails to seek is read from where it is."""
    wav = _wav_bytes(2, 1, rate=8363)
    expected = _wav.read_wav(io.BytesIO(wav))
    stream = gzip.GzipFile(fileobj=_UnseekableRaw(gzip.compress(wav)), mode="rb")
    assert stream.seekable()
    assert _wav.read_wav(stream) == expected

    class FailingSeek(io.BytesIO):
        def seek(self, *args):
            raise io.UnsupportedOperation("seek")

    assert _wav.read_wav(FailingSeek(wav)) == expected        # read from where it is: its start


def test_wav_text_streams_are_refused() -> None:
    xm = XMSong()
    for load in (MODSong().load_sample, lambda f: xm.load_sample(xm.new_instrument(), f)):
        with pytest.raises(TypeError, match="binary mode, 'rb'"):
            load(io.StringIO("RIFF\x00\x00\x00\x00WAVE"))
    mod = MODSong()
    mod.load_sample(io.BytesIO(_wav_bytes()))
    with pytest.raises(TypeError, match="binary mode, 'wb'"):
        mod.save_sample(1, io.StringIO())


def test_wav_text_files_are_refused_before_decoding(tmp_path: Path) -> None:
    path = tmp_path / "kick.wav"
    path.write_bytes(_wav_bytes(2, 1))
    assert max(path.read_bytes()) >= 0x80                      # text mode would fail decoding these
    with open(path, encoding="utf-8") as handle, pytest.raises(TypeError, match="binary mode"):
        MODSong().load_sample(handle)
    mod = MODSong()
    mod.load_sample(path)
    with open(tmp_path / "out.wav", "w", encoding="utf-8") as out, pytest.raises(TypeError, match="binary mode"):
        mod.save_sample(1, out)


def test_wav_bytes_paths_and_file_descriptors(tmp_path: Path) -> None:
    path = tmp_path / "kick.wav"
    path.write_bytes(_wav_bytes(2, 1))
    mod = MODSong()
    mod.load_sample(os.fsencode(str(path)))
    out = tmp_path / "out.wav"
    mod.save_sample(1, os.fsencode(str(out)))                  # wave.open() took the bytes for a file object
    buffer = io.BytesIO()
    mod.save_sample(1, buffer)
    assert out.read_bytes() == buffer.getvalue()
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(TypeError, match="PathLike"):
            mod.load_sample(fd)
        with pytest.raises(TypeError, match="PathLike"):
            mod.save_sample(1, fd)
        os.fstat(fd)                                           # still open
    finally:
        os.close(fd)


def test_save_sample_to_a_non_seekable_zip_member(tmp_path: Path) -> None:
    mod = MODSong()
    mod.load_sample(io.BytesIO(_wav_bytes()))
    buffer = io.BytesIO()
    mod.save_sample(1, buffer)
    archive = tmp_path / "out.zip"
    with zipfile.ZipFile(archive, "w") as zf, zf.open("s.wav", "w") as member:
        assert not member.seekable()
        mod.save_sample(1, member)
    with zipfile.ZipFile(archive) as zf:
        assert zf.read("s.wav") == buffer.getvalue()


def test_save_sample_to_minimal_and_partial_writers() -> None:
    """A writer with write() only (wave also called flush()), and a raw stream taking part of each write
    (wave dropped the rest), get the whole file, as modules do."""
    class WriteOnly:
        def __init__(self) -> None:
            self.parts: list[bytes] = []

        def write(self, data) -> int:
            self.parts.append(bytes(data))
            return len(data)

    class Trickle(io.RawIOBase):
        def __init__(self) -> None:
            self.chunks: list[bytes] = []

        def writable(self) -> bool:
            return True

        def write(self, b) -> int:
            self.chunks.append(bytes(b[:100]))
            return min(len(b), 100)

    mod = MODSong()
    mod.load_sample(io.BytesIO(_wav_bytes(frames=600)))
    buffer = io.BytesIO()
    mod.save_sample(1, buffer)
    assert len(buffer.getvalue()) > 200
    write_only, trickle = WriteOnly(), Trickle()
    mod.save_sample(1, write_only)
    mod.save_sample(1, trickle)
    assert b"".join(write_only.parts) == b"".join(trickle.chunks) == buffer.getvalue()
