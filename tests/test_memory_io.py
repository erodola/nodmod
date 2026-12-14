"""In-memory module I/O (#184): file objects and bytes for loading, probing and saving, in every format."""
from __future__ import annotations

import dataclasses
import gzip
import io
import os
import sys
import tarfile
import typing
import zipfile

import pytest

import nodmod
from nodmod import (detect_format, detect_format_from_bytes, load_song, load_song_from_bytes, probe_bytes,
                    probe_file)
from .test_mod_soundtracker import _stk_file
from .test_save_stability import _generated

FORMATS = ["MODSong", "XMSong", "S3MSong", "ITSong", "MPTMSong", "STMSong", "STXSong", "MTMSong", "Composer669Song",
           "DIGISong", "OKTSong", "SFXSong", "PTMSong", "FARSong", "STPSong", "ULTSong", "IMFSong", "DBMSong",
           "MDLSong", "AMSSong", "MEDSong"]
NO_VALIDATE_SAMPLES = {"XMSong", "ITSong", "MPTMSong"}         # their save() takes no validate_samples
METADATA_FROM_FILENAME = {"MODSong": True, "MTMSong": True, "DIGISong": True,   # True: artist and title
                          "OKTSong": False, "SFXSong": False, "STPSong": False}  # False: the artist only


@pytest.fixture(params=FORMATS)
def made(request, tmp_path):
    """(class, song, the bytes a file save writes, that file's path) for each format."""
    cls = getattr(nodmod, request.param)
    song = _generated(cls)
    path = tmp_path / f"made.{song.file_extension}"
    song.save(str(path))
    return cls, song, path.read_bytes(), path


class _UnseekableFile(io.BytesIO):
    """A file that says it cannot seek (a pipe, a socket, an HTTP body): a ZIP member read from it cannot either."""

    def seekable(self) -> bool:
        return False


def _zip_archive(name: str, data: bytes) -> zipfile.ZipFile:
    """A ZIP archive holding ``data`` as ``name``, read from a file that cannot seek, so its members cannot."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, data)
    return zipfile.ZipFile(_UnseekableFile(buffer.getvalue()))


def test_every_format_is_covered() -> None:
    assert sorted(FORMATS) == sorted(n for n in nodmod.__all__ if n.endswith("Song") and n != "Song")


# Loading -----------------------------------------------------------------------------------------------------------

def test_load_from_bytesio(made) -> None:
    cls, song, data, _ = made
    loaded = load_song(io.BytesIO(data))
    assert type(loaded) is cls and loaded.diff(song) == []
    direct = cls()
    direct.load(io.BytesIO(data))
    assert direct.diff(song) == []


def test_load_reads_from_the_current_position(made) -> None:
    cls, song, data, _ = made
    stream = io.BytesIO(b"junk" * 10 + data)
    stream.seek(40)
    loaded = load_song(stream)
    assert type(loaded) is cls and loaded.diff(song) == []
    assert stream.tell() == 40 + len(data)                     # read to the end


def test_load_from_a_non_seekable_zip_member(made) -> None:
    cls, song, data, _ = made
    name = f"inside/made.{song.file_extension}"
    with _zip_archive(name, data) as zf:
        with zf.open(name) as member:
            assert hasattr(member, "seek") and not member.seekable()
            with pytest.raises(io.UnsupportedOperation):
                member.seek(0)
            loaded = load_song(member)
        with zf.open(name) as member:
            direct = cls()
            direct.load(member)
    assert type(loaded) is cls and loaded.diff(song) == [] and direct.diff(song) == []


def test_load_song_from_bytes(made) -> None:
    cls, song, data, _ = made
    for payload in (data, bytearray(data), memoryview(data)):
        loaded = load_song_from_bytes(payload)
        assert type(loaded) is cls and loaded.diff(song) == []


def test_bytes_helpers_refuse_other_types(tmp_path) -> None:
    for call in (load_song_from_bytes, probe_bytes, detect_format_from_bytes):
        with pytest.raises(TypeError, match="bytes"):
            call(str(tmp_path / "song.mod"))                   # a path is not the module's bytes
        with pytest.raises(TypeError, match="bytes"):
            call(io.BytesIO(b"M.K."))


def test_a_text_stream_is_refused() -> None:
    with pytest.raises(TypeError, match="binary mode"):
        load_song(io.StringIO("Extended Module: "))
    with pytest.raises(TypeError, match="binary mode"):
        probe_file(io.StringIO("Extended Module: "))


def test_bytes_paths_stay_paths(made) -> None:
    cls, song, data, path = made
    raw_path = os.fsencode(str(path))
    assert type(load_song(raw_path)) is cls
    assert probe_file(raw_path).path == raw_path               # as before: the path as given
    assert detect_format(raw_path) == detect_format(str(path))


# Probing -----------------------------------------------------------------------------------------------------------

def test_probe_and_detect_from_bytes_and_streams(made) -> None:
    cls, song, data, path = made
    by_path = probe_file(str(path))
    assert by_path.supported and by_path.loader == cls.__name__
    for result in (probe_bytes(data), probe_file(io.BytesIO(data))):
        assert dataclasses.replace(result, path=by_path.path) == by_path
        assert result.path == ""
    fmt = detect_format(str(path))
    assert detect_format_from_bytes(data) == fmt and detect_format(io.BytesIO(data)) == fmt


def test_probe_and_detect_put_seekable_streams_back(made) -> None:
    cls, song, data, path = made
    stream = io.BytesIO(b"\x00" * 7 + data)
    stream.seek(7)
    assert probe_file(stream).supported and stream.tell() == 7
    assert detect_format(stream) == detect_format(str(path)) and stream.tell() == 7
    assert type(load_song(stream)) is cls                      # still readable from where it was


def test_probe_and_detect_on_a_non_seekable_zip_member(made) -> None:
    cls, song, data, path = made
    name = f"made.{song.file_extension}"
    with _zip_archive(name, data) as zf:
        with zf.open(name) as member:
            assert not member.seekable()
            result = probe_file(member)
        with zf.open(name) as member:
            fmt = detect_format(member)
    assert result.supported and result.loader == cls.__name__ and result.path == name
    assert fmt == detect_format(str(path))


def test_probe_result_path(tmp_path) -> None:
    data = _generated(nodmod.MODSong).to_bytes()
    path = tmp_path / "named.mod"
    path.write_bytes(data)
    assert probe_file(io.BytesIO(data)).path == ""
    assert probe_file(io.BytesIO(data), filename="hint.mod").path == "hint.mod"
    assert probe_bytes(data).path == "" and probe_bytes(data, filename="hint.mod").path == "hint.mod"
    with open(path, "rb") as handle:
        assert probe_file(handle).path == str(path)            # the file object's name
        assert probe_file(handle, filename="other.mod").path == "other.mod"   # the hint comes first
    with open(os.fsencode(str(path)), "rb") as handle:
        assert probe_file(handle).path == str(path)            # a bytes name, decoded
    with open(os.open(path, os.O_RDONLY), "rb") as handle:     # its name is a file descriptor number
        assert probe_file(handle).path == ""
    assert probe_file(path).path == str(path) and probe_file(path, filename="ignored.xm").path == str(path)


def test_the_filename_hint_drives_extension_detection(tmp_path) -> None:
    """An untagged 15-sample Soundtracker MOD is recognized by its name only."""
    data = _stk_file(str(tmp_path / "song.mod"), {})
    assert detect_format_from_bytes(data) == "mod"             # no name at all: taken as an Amiga-style title
    assert detect_format_from_bytes(data, filename="song.stk") == "mod"
    assert detect_format_from_bytes(data, filename="song.bin") is None
    assert probe_bytes(data, filename="song.m15").supported
    other = tmp_path / "song.bin"
    other.write_bytes(data)
    with open(other, "rb") as handle:
        assert detect_format(handle) is None                   # by its name
        assert detect_format(handle, filename="song.mod") == "mod"
        assert handle.tell() == 0
        assert load_song(handle, filename="song.mod").n_sample_slots == 15
    with pytest.raises(ValueError, match="song.bin"):
        load_song_from_bytes(data, filename="song.bin")
    with pytest.raises(ValueError, match="<stream>"):
        load_song_from_bytes(b"\x00" * 2000 + b"nothing")


# Saving ------------------------------------------------------------------------------------------------------------

def test_save_to_bytesio_and_to_bytes_match_a_file_save(made) -> None:
    cls, song, data, _ = made
    stream = io.BytesIO()
    song.save(stream)
    assert stream.getvalue() == data and not stream.closed
    assert song.to_bytes() == data
    assert song.to_bytes(verbose=False) == data


def test_save_writes_at_the_current_position(made) -> None:
    cls, song, data, _ = made
    stream = io.BytesIO()
    stream.write(b"prefix")
    song.save(stream)
    assert stream.getvalue() == b"prefix" + data and stream.tell() == 6 + len(data)


def test_save_to_a_file_object_and_a_zip_member(made, tmp_path) -> None:
    cls, song, data, _ = made
    path = tmp_path / "via_handle.bin"
    with open(path, "wb") as handle:
        song.save(handle)
    assert path.read_bytes() == data
    archive = str(tmp_path / "out.zip")
    with zipfile.ZipFile(archive, "w") as zf, zf.open("song.bin", "w") as member:
        song.save(member)                                      # write-only and not seekable
    with zipfile.ZipFile(archive) as zf:
        assert zf.read("song.bin") == data


def test_to_bytes_forwards_validate_samples(made) -> None:
    cls, song, data, _ = made
    if cls.__name__ in NO_VALIDATE_SAMPLES:
        with pytest.raises(TypeError, match="validate_samples"):
            song.to_bytes(validate_samples=True)
    else:
        assert song.to_bytes(validate_samples=True) == data


def test_a_raw_stream_that_takes_part_of_the_data_gets_all_of_it() -> None:
    class Trickle(io.RawIOBase):
        def __init__(self):
            self.chunks = []

        def writable(self):
            return True

        def write(self, b):
            self.chunks.append(bytes(b[:100]))
            return min(len(b), 100)

    song = _generated(nodmod.XMSong)
    sink = Trickle()
    song.save(sink)
    assert b"".join(sink.chunks) == song.to_bytes()


def test_verbose_names_a_stream_by_its_name(capsys) -> None:
    data = _generated(nodmod.MODSong).to_bytes()
    load_song(io.BytesIO(data), verbose=True)
    assert "Loading <stream>..." in capsys.readouterr().out
    load_song(io.BytesIO(data), verbose=True, filename="hinted.mod")
    assert "Loading hinted.mod..." in capsys.readouterr().out
    _generated(nodmod.MODSong).to_bytes(verbose=True)
    assert "Saving to <stream>..." in capsys.readouterr().out


def test_load_errors_on_streams_name_the_stream() -> None:
    with pytest.raises(NotImplementedError, match="<stream>"):
        nodmod.ITSong().load(io.BytesIO(b"IMPM" + bytes(100)))  # a truncated header
    data = bytearray(_generated(nodmod.S3MSong).to_bytes())
    s3m = nodmod.S3MSong()
    with pytest.raises(NotImplementedError, match="in song.s3m"):
        s3m.load(io.BytesIO(bytes(data[:0x70])), filename="dir/song.s3m")   # instrument data cut off


# metadata_from_filename --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls_name", sorted(METADATA_FROM_FILENAME))
def test_metadata_from_filename_on_streams(cls_name: str, tmp_path) -> None:
    cls = getattr(nodmod, cls_name)
    song = _generated(cls)
    data = song.to_bytes()
    stored = load_song_from_bytes(data)
    with_title = METADATA_FROM_FILENAME[cls_name]

    nameless = cls()
    nameless.load(io.BytesIO(data), metadata_from_filename=True)           # no name: the metadata stays
    assert (nameless.artist, nameless.songname) == (stored.artist, stored.songname)

    hinted = cls()
    hinted.load(io.BytesIO(data), metadata_from_filename=True, filename="some/dir/Arty - Tune.mod")
    assert hinted.artist == "Arty"
    assert hinted.songname == ("Tune" if with_title else stored.songname)

    path = tmp_path / f"Named - Piece.{song.file_extension}"
    path.write_bytes(data)
    with open(path, "rb") as handle:
        named = cls()
        named.load(handle, metadata_from_filename=True)                     # the file object's name
    by_path = cls()
    by_path.load(str(path), metadata_from_filename=True)
    assert named.artist == by_path.artist == "Named"
    assert named.songname == by_path.songname == ("Piece" if with_title else stored.songname)
    by_bytes_path = cls()
    by_bytes_path.load(os.fsencode(str(path)), metadata_from_filename=True)   # #226: it raised TypeError
    assert (by_bytes_path.artist, by_bytes_path.songname) == (by_path.artist, by_path.songname)


# Streams and paths at the edges (#226) -----------------------------------------------------------------------------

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


def test_probe_and_detect_on_a_gzip_file_over_a_pipe(made) -> None:
    """``gzip.GzipFile`` says it can seek even when what it reads cannot, and fails going back."""
    cls, song, data, path = made
    packed = gzip.compress(data)
    fmt = detect_format(str(path))

    def stream() -> gzip.GzipFile:
        return gzip.GzipFile(fileobj=_UnseekableRaw(packed), mode="rb")

    gz = stream()
    assert gz.seekable()
    result = probe_file(gz, filename="x." + song.file_extension)      # the bytes were read: no error
    assert result.supported and result.loader == cls.__name__
    assert detect_format(stream()) == fmt
    assert type(load_song(stream())) is cls


@pytest.mark.parametrize("cls_name", FORMATS)
def test_probe_and_detect_on_a_gzip_file_over_a_pipe_past_the_head(cls_name: str) -> None:
    """Past 64 KiB, a check that needs the module's size or its end read the rest of such a file
    instead of seeking to its end, which it cannot come back from (#254)."""
    data = _with_large_samples(getattr(nodmod, cls_name)).to_bytes()
    assert len(data) > 120_000
    packed = gzip.compress(data)

    def stream() -> gzip.GzipFile:
        return gzip.GzipFile(fileobj=_UnseekableRaw(packed), mode="rb")

    assert detect_format(stream()) == detect_format_from_bytes(data)
    assert probe_file(stream()) == probe_bytes(data)
    assert type(load_song(stream())) is getattr(nodmod, cls_name)


def test_gzip_files_over_seekable_files_are_still_put_back() -> None:
    data = _with_large_samples(nodmod.ITSong).to_bytes()
    gz = gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(b"\x00" * 5 + data)), mode="rb")
    gz.read(5)
    assert probe_file(gz) == probe_bytes(data) and gz.tell() == 5
    assert detect_format(gz) == "it" and gz.tell() == 5
    assert load_song(gz).to_bytes() == data


class _OwnSeekableReader:
    """A seekable reader of one's own, not an ``io.IOBase``: its ``read()`` takes no size."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)
        self.reads = 0

    def read(self) -> bytes:
        self.reads += 1
        return self._data.read()

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._data.tell()

    def seek(self, position: int) -> int:
        return self._data.seek(position)


@pytest.mark.parametrize("cls_name", ["MODSong", "ITSong", "DBMSong", "MDLSong"])
def test_probe_and_detect_put_temporary_files_and_own_readers_back(cls_name: str) -> None:
    """``tempfile.NamedTemporaryFile`` and seekable readers that are not an ``io.IOBase`` are put back
    where they were, so that ``load_song`` reads them next (#254); a temporary file is read only as far
    as needed."""
    import tempfile
    cls = getattr(nodmod, cls_name)
    data = _with_large_samples(cls).to_bytes()
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(b"\x00" * 3 + data)
        f.seek(3)
        assert probe_file(f) == probe_bytes(data, filename=f.name) and f.tell() == 3
        assert detect_format(f) == detect_format_from_bytes(data) and f.tell() == 3
        assert type(load_song(f)) is cls
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.file = counting = _CountingFile(data)                      # what the wrapper reads from
        assert probe_file(f) == probe_bytes(data, filename=f.name) and f.tell() == 0
        # (IT: and the 4 header bytes of its pattern, stored past the samples: see _check_pattern_repeats)
        assert counting.bytes_read == {"MDLSong": len(data), "ITSong": 65_536 + 4}.get(cls_name, 65_536)
    reader = _OwnSeekableReader(b"\x00" * 3 + data)
    reader.seek(3)
    assert probe_file(reader) == probe_bytes(data) and reader.tell() == 3
    assert detect_format(reader) == detect_format_from_bytes(data) and reader.tell() == 3
    assert type(load_song(reader)) is cls and reader.reads == 3


def test_a_damaged_dbm_header_in_the_head_is_refused_without_reading_further() -> None:
    """A DigiBooster Pro file whose ``INFO`` chunk, in the first 64 KiB, is refused: the rest of the file
    is not read (#254)."""
    data = bytearray(_with_large_samples(nodmod.DBMSong).to_bytes())
    info = data.find(b"INFO") + 8
    data[info + 8:info + 10] = (999).to_bytes(2, "big")                # 999 channels
    for call in (detect_format, probe_file):
        stream = _CountingFile(bytes(data))
        assert call(stream) == (probe_bytes if call is probe_file else detect_format_from_bytes)(bytes(data))
        assert stream.bytes_read == 65_536 and stream.tell() == 0
    assert "999 channels" in probe_bytes(bytes(data)).errors[0]


class _FailingTell(io.BytesIO):
    def tell(self) -> int:
        raise io.UnsupportedOperation("tell")


class _FailingSeek(io.BytesIO):
    def __init__(self, data: bytes, error: type[Exception]) -> None:
        super().__init__(data)
        self.error = error

    def seek(self, *args) -> int:
        raise self.error("seek")


def test_probe_and_detect_on_streams_whose_tell_or_seek_fails() -> None:
    data = _generated(nodmod.XMSong).to_bytes()
    assert detect_format(_FailingTell(data)) == "xm" and probe_file(_FailingTell(data)).supported
    for error in (io.UnsupportedOperation, OSError, ValueError):
        stream = _FailingSeek(data, error)
        assert probe_file(stream).supported
        assert stream.tell() == len(data)                               # left where the read left it
        assert detect_format(_FailingSeek(data, error)) == "xm"


def test_text_files_are_refused_before_decoding(made, tmp_path) -> None:
    """A real module in text mode: refused before reading, not with the decoder's UnicodeDecodeError."""
    cls, song, data, path = made
    with pytest.raises(UnicodeDecodeError):
        path.read_text(encoding="utf-8")                                # what reading it first ran into
    for call in (load_song, probe_file, detect_format, lambda h: cls().load(h)):
        with open(path, encoding="utf-8") as handle, pytest.raises(TypeError, match="binary mode, 'rb'"):
            call(handle)
    with open(tmp_path / "out.bin", "w", encoding="utf-8") as handle, \
            pytest.raises(TypeError, match="binary mode, 'wb'"):
        song.save(handle)
    with pytest.raises(TypeError, match="binary mode, 'wb'"):
        song.save(io.StringIO())


def test_file_descriptors_are_refused_everywhere(made, tmp_path) -> None:
    """An int is not a path: every entry point refuses it as ``os.fspath`` does, and leaves it open."""
    cls, song, data, path = made
    fd = os.open(path, os.O_RDWR)
    try:
        calls = (load_song, probe_file, detect_format, lambda f: cls().load(f), song.save)
        for call in calls:
            with pytest.raises(TypeError, match="PathLike"):
                call(fd)
            os.fstat(fd)                                                # still open
        assert path.read_bytes() == data                                # nothing written to it
    finally:
        os.close(fd)


def test_filename_none_is_no_name(made) -> None:
    cls, song, data, path = made
    loaded = load_song(io.BytesIO(data), filename=None)
    assert type(loaded) is cls and loaded.diff(song) == []
    assert load_song_from_bytes(data, filename=None).diff(song) == []
    direct = cls()
    direct.load(io.BytesIO(data), filename=None)
    assert direct.diff(song) == []
    fmt = detect_format(str(path))
    assert detect_format(io.BytesIO(data), filename=None) == detect_format_from_bytes(data, filename=None) == fmt
    assert probe_file(io.BytesIO(data), filename=None) == probe_bytes(data, filename=None) == probe_bytes(data)
    assert probe_file(path, filename=None).path == str(path)


def test_bytes_paths_are_decoded_in_messages(tmp_path, capsys) -> None:
    broken = tmp_path / "broken.it"
    broken.write_bytes(b"IMPM" + bytes(100))
    with pytest.raises(NotImplementedError, match=r"IMPM header\): broken\.it\.$"):
        nodmod.ITSong().load(os.fsencode(str(broken)))
    cut = tmp_path / "cut.s3m"
    cut.write_bytes(_generated(nodmod.S3MSong).to_bytes()[:0x70])
    with pytest.raises(NotImplementedError, match=r"in cut\.s3m\.?\)?$"):
        nodmod.S3MSong().load(os.fsencode(str(cut)))
    unknown = tmp_path / "unknown.bin"
    unknown.write_bytes(b"\x00" * 2000)
    with pytest.raises(ValueError, match=r"format: '[^']*unknown\.bin'\.$"):
        load_song(os.fsencode(str(unknown)))
    good = tmp_path / "good.mod"
    good.write_bytes(_generated(nodmod.MODSong).to_bytes())
    nodmod.MODSong().load(os.fsencode(str(good)), verbose=True)
    out = capsys.readouterr().out
    assert f"Loading {good}..." in out and "b'" not in out


# Annotations (#227) ------------------------------------------------------------------------------------------------

def test_file_arguments_are_annotated_as_the_runtime_takes_them() -> None:
    """Every file argument resolves at runtime (help(), Sphinx) to FileSource or FileTarget."""
    from nodmod.types import FileSource, FileTarget

    def hint(func, name):
        return typing.get_type_hints(func)[name]

    for func in (load_song, probe_file, detect_format):
        assert hint(func, "path") == FileSource and hint(func, "filename") == typing.Optional[str]
    for func in (load_song_from_bytes, probe_bytes, detect_format_from_bytes):
        assert hint(func, "filename") == typing.Optional[str]
    for name in FORMATS:
        cls = getattr(nodmod, name)
        assert hint(cls.load, "fname") == FileSource, name
        assert hint(cls.save, "fname") == FileTarget, name
        assert hint(cls.load, "filename") == typing.Optional[str], name
        assert hint(cls.load_sample, "fname") == FileSource, name
        if hasattr(cls, "save_sample"):
            assert hint(cls.save_sample, "fname") == FileTarget, name


def test_copy_returns_the_songs_own_class() -> None:
    returned = typing.get_type_hints(nodmod.MPTMSong.copy)["return"]
    assert isinstance(returned, typing.TypeVar) and returned.__bound__ == typing.ForwardRef("ITSong")
    assert typing.get_type_hints(nodmod.MPTMSong.copy)["self"] is returned
    assert type(nodmod.MPTMSong().copy()) is nodmod.MPTMSong
    for name in FORMATS:
        cls = getattr(nodmod, name)
        hinted = typing.get_type_hints(cls.copy)["return"]
        if isinstance(hinted, typing.TypeVar):                         # copy(self: T) -> T, bound to a class of cls's MRO
            bound = hinted.__bound__
            bound_name = bound.__forward_arg__ if isinstance(bound, typing.ForwardRef) else bound.__name__
            assert bound_name in {k.__name__ for k in cls.__mro__}, name
            assert typing.get_type_hints(cls.copy)["self"] is hinted, name
        else:
            assert hinted is cls, name                                  # no copy() names another class
        assert type(cls().copy()) is cls, name


# Reading only what is needed (#199) --------------------------------------------------------------------------------

class _CountingFile(io.BytesIO):
    """A seekable stream that counts the bytes read from it."""

    bytes_read = 0

    def read(self, size: int | None = -1) -> bytes:
        out = super().read(size)
        self.bytes_read += len(out)
        return out

    def readinto(self, b) -> int:
        n = super().readinto(b)
        self.bytes_read += n
        return n


def _with_large_samples(cls):
    """A song whose two samples make it about 120 KB long: well past the header."""
    song = cls()
    pcm = bytes(range(0, 256, 2)) * 470
    numbers = []
    for k in (1, 2):
        if cls.__name__ in ("XMSong", "IMFSong", "MDLSong", "AMSSong"):
            numbers.append(song.new_instrument())
            song.load_sample_from_raw(numbers[-1], pcm, 1)
        elif cls.__name__ in ("ITSong", "MPTMSong", "DBMSong"):
            numbers.append(song.load_sample_from_raw(pcm, 1))
        else:
            song.set_sample_pcm(k, pcm)
            numbers.append(k)
    song.set_note(0, 0, 0, numbers[0], "C-5")
    song.set_note(0, 1, 4, numbers[1], "E-5")
    return song


@pytest.mark.parametrize("cls_name", FORMATS)
def test_probe_and_detect_read_the_header_only(cls_name: str) -> None:
    data = _with_large_samples(getattr(nodmod, cls_name)).to_bytes()
    assert len(data) > 120_000
    stream = _CountingFile(data)
    assert detect_format(stream) == detect_format_from_bytes(data)
    assert stream.bytes_read <= 66_000 and stream.tell() == 0          # the first 64 KiB, and a few bytes past it
    stream = _CountingFile(data)
    assert probe_file(stream) == probe_bytes(data) and stream.tell() == 0
    if cls_name in ("MDLSong", "AMSSong"):
        assert stream.bytes_read == len(data)                           # probed by loading the whole file
    else:
        assert stream.bytes_read <= 66_000


@pytest.mark.parametrize("cls_name", ["MDLSong", "AMSSong"])
def test_load_song_parses_mdl_and_ams_once(cls_name: str, monkeypatch) -> None:
    cls = getattr(nodmod, cls_name)
    data = _generated(cls).to_bytes()
    calls = []
    parse = cls._load_data
    monkeypatch.setattr(cls, "_load_data", lambda self, *args: calls.append(1) or parse(self, *args))
    song = load_song_from_bytes(data)
    assert type(song) is cls and len(calls) == 1                       # the probe's parse is the loaded song
    assert song.to_bytes() == data and song.diff(load_song(io.BytesIO(data))) == []


@pytest.mark.parametrize("cls_name", ["MDLSong", "AMSSong", "MODSong"])
def test_verbose_load_song_prints_as_load_does(cls_name: str, tmp_path, capsys) -> None:
    song = _generated(getattr(nodmod, cls_name))
    path = tmp_path / f"v.{song.file_extension}"
    song.save(str(path))
    load_song(str(path), verbose=True)
    via_load_song = capsys.readouterr().out
    getattr(nodmod, cls_name)().load(str(path), verbose=True)
    assert via_load_song == capsys.readouterr().out == f"Loading {path}... done.\n"


def _large_mod() -> bytes:
    song = nodmod.MODSong()
    song.set_sample_pcm(1, bytes(range(0, 256, 2)) * 600)       # past the 64 KiB a probe reads
    return song.to_bytes()


@pytest.mark.skipif(sys.version_info < (3, 14), reason="gzip buffers 128 KiB, so it can go back, from Python 3.14")
def test_a_gzip_file_over_a_pipe_is_put_back_where_it_can_go_back() -> None:
    data = _large_mod()
    stream = gzip.GzipFile(fileobj=_UnseekableRaw(gzip.compress(data)), mode="rb")
    assert detect_format(stream) == 'mod'
    assert stream.tell() == 0
    assert load_song(stream).to_bytes() == data


def test_detect_and_probe_a_streaming_tar_member() -> None:
    """A member of a tar read as a stream says it can seek by asking its stream, which cannot answer."""
    data = _large_mod()
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode='w') as tar:
        info = tarfile.TarInfo('x.mod')
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    for call in (detect_format, probe_file):
        with tarfile.open(fileobj=io.BytesIO(packed.getvalue()), mode='r|') as tar:
            member = tar.extractfile(tar.next())
            result = call(member)
            assert (result if call is detect_format else result.detected_format) == 'mod'
