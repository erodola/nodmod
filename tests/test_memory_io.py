"""In-memory module I/O (#184): file objects and bytes for loading, probing and saving, in every format."""
from __future__ import annotations

import dataclasses
import io
import os
import zipfile

import pytest

import nodmod
from nodmod import (detect_format, detect_format_from_bytes, load_song, load_song_from_bytes, probe_bytes,
                    probe_file)
from .test_mod_soundtracker import _stk_file
from .test_save_stability import _generated

FORMATS = ["MODSong", "XMSong", "S3MSong", "ITSong", "MPTMSong", "STMSong", "STXSong", "MTMSong", "Composer669Song",
           "DIGISong", "OKTSong", "SFXSong", "PTMSong", "FARSong", "STPSong", "ULTSong", "IMFSong", "DBMSong",
           "MDLSong", "AMSSong"]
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
