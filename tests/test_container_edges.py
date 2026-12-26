"""Container edge cases (#336): zip member names that are not valid UTF-8, LZMA dictionaries larger
than the limit allows (xz and LZMA-compressed zip members), and zip members that are, or are not,
companion files."""

from __future__ import annotations

from pathlib import Path
import io
import lzma
import os
import struct
import zipfile
import zlib

import pytest

from nodmod import (detect_format, detect_format_from_bytes, load_song, load_song_from_bytes,
                    probe_bytes, probe_file)
from nodmod._containers import _LZMA_DICTIONARY, ContainerError

MUSIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'music')
MOD = Path(os.path.join(MUSIC, 'spice_it_up.mod')).read_bytes()


def _zip(members: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', method) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return out.getvalue()


def _all_six(blob: bytes, tmp_path, name: str, **kwargs) -> list:
    """What the six entry points give for ``blob`` (an exception's type and message where one raises)."""
    path = tmp_path / name
    path.write_bytes(blob)
    calls = [lambda: detect_format(str(path), **kwargs), lambda: detect_format_from_bytes(blob, **kwargs),
             lambda: probe_file(str(path), **kwargs), lambda: probe_bytes(blob, **kwargs),
             lambda: load_song(str(path), **kwargs), lambda: load_song_from_bytes(blob, **kwargs)]
    out = []
    for call in calls:
        try:
            out.append(call())
        except Exception as exc:  # noqa: BLE001 (recorded, checked by the caller)
            out.append(exc)
    return out


# ---- 1. names that are not valid UTF-8 ---------------------------------------------------------------------------

def _bad_utf8_name_zip(where: str) -> bytes:
    """A zip of one module whose name is flagged UTF-8 (bit 0x0800) but is not, in the local header,
    the central directory or both."""
    data = bytearray(_zip({'ab.mod': MOD}))
    places = {'local': [(b'PK\x03\x04', 6, 30)], 'central': [(b'PK\x01\x02', 8, 46)]}
    places['both'] = places['local'] + places['central']
    for signature, flags, name in places[where]:
        at = data.find(signature)
        struct.pack_into('<H', data, at + flags, struct.unpack_from('<H', data, at + flags)[0] | 0x0800)
        data[at + name:at + name + 2] = b'\xff\xfe'
    return bytes(data)


@pytest.mark.parametrize('where', ['local', 'central', 'both'])
def test_zip_member_name_not_in_utf8_is_an_unreadable_container(where: str, tmp_path) -> None:
    detect_path, detect_bytes, probe_path, probe_data, load_path, load_data = _all_six(
        _bad_utf8_name_zip(where), tmp_path, 'pack.zip')
    assert detect_path is None and detect_bytes is None
    for result in (probe_path, probe_data):
        assert not result.supported and result.container == 'zip'
        assert result.errors
    for exc in (load_path, load_data):
        assert type(exc) is ContainerError and exc.container == 'zip'


# ---- 2. LZMA dictionaries -----------------------------------------------------------------------------------------

def _xz_with_dictionary(prop: int) -> bytes:
    """A small xz file whose LZMA2 dictionary property (in its block header, checksum recomputed) is ``prop``."""
    data = bytearray(lzma.compress(b'x' * 10, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE))
    size = data[12] * 4 + 4
    header = data[12:12 + size]
    at = header.find(b'\x21\x01')           # LZMA2 filter, 1 property byte
    header[at + 2] = prop
    header[-4:] = struct.pack('<I', zlib.crc32(bytes(header[:-4])))
    data[12:12 + size] = header
    return bytes(data)


def _zip_lzma_with_dictionary(dict_size: int) -> bytes:
    """A small zip of one LZMA-compressed member whose LZMA properties declare ``dict_size``."""
    data = bytearray(_zip({'a.mod': b'x' * 10}, zipfile.ZIP_LZMA))
    name, extra = struct.unpack_from('<HH', data, 26)
    struct.pack_into('<I', data, 30 + name + extra + 5, dict_size)
    return bytes(data)


@pytest.mark.parametrize('blob, name', [(_xz_with_dictionary(39), 'big.xz'),
                                        (_zip_lzma_with_dictionary(0x7FFFFFFF), 'big.zip')],
                         ids=['xz 3 GiB', 'zip 2 GiB'])
@pytest.mark.parametrize('limit', [1024, None], ids=['1 KiB', 'default'])
def test_lzma_dictionary_past_what_the_limit_allows_is_refused(blob: bytes, name: str, limit, tmp_path) -> None:
    kwargs = {} if limit is None else {'max_uncompressed_size': limit}
    for result in _all_six(blob, tmp_path, name, **kwargs):
        assert type(result) is ValueError, result
        assert 'LZMA dictionary' in str(result) and 'max_uncompressed_size' in str(result)


def test_lzma_dictionary_up_to_the_limit_or_64_mib_is_taken(tmp_path) -> None:
    # xz's highest preset uses a 64 MiB dictionary: taken whatever the limit.
    blob = lzma.compress(MOD, preset=9 | lzma.PRESET_EXTREME)
    for result in _all_six(blob, tmp_path, 'song.mod.xz', max_uncompressed_size=len(MOD)):
        assert not isinstance(result, Exception), result
    assert load_song_from_bytes(blob).to_bytes() == load_song_from_bytes(MOD).to_bytes()
    # A larger dictionary is taken under a limit as large.
    big = lzma.compress(MOD, filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 2 * _LZMA_DICTIONARY}])
    with pytest.raises(ValueError, match='LZMA dictionary'):
        load_song_from_bytes(big)
    assert load_song_from_bytes(big, max_uncompressed_size=2 * _LZMA_DICTIONARY).to_bytes() \
        == load_song_from_bytes(MOD).to_bytes()
    lzma_zip = _zip({'song.mod': MOD}, zipfile.ZIP_LZMA)
    for limit in ({}, {'max_uncompressed_size': len(MOD)}):
        for result in _all_six(lzma_zip, tmp_path, 'song.zip', **limit):
            assert not isinstance(result, Exception), result
    edge = _zip_lzma_with_dictionary(_LZMA_DICTIONARY)
    assert detect_format_from_bytes(edge, max_uncompressed_size=1024) == 'mod'     # (by its name)
    with pytest.raises(ValueError, match='LZMA dictionary'):
        detect_format_from_bytes(_zip_lzma_with_dictionary(_LZMA_DICTIONARY + 1), max_uncompressed_size=1024)


def test_xz_streams_and_padding_still_read() -> None:
    two = lzma.compress(MOD[:1000]) + lzma.compress(MOD[1000:])
    assert load_song_from_bytes(two).to_bytes() == load_song_from_bytes(MOD).to_bytes()
    with pytest.raises(ContainerError):
        load_song_from_bytes(lzma.compress(MOD)[:-30])


@pytest.mark.parametrize('padding', [4, 8, 64, 1 << 17])
def test_xz_stream_padding_is_taken_between_and_after_streams(padding: int, tmp_path) -> None:
    # Stream padding: null bytes, a multiple of 4 of them, after any stream (as xz -d takes it).
    expected = load_song_from_bytes(MOD).to_bytes()
    first, second = lzma.compress(MOD[:5000]), lzma.compress(MOD[5000:])
    for blob in (lzma.compress(MOD) + bytes(padding), first + bytes(padding) + second,
                 first + bytes(padding) + second + bytes(padding)):
        path = tmp_path / 'song.mod.xz'
        path.write_bytes(blob)
        assert load_song_from_bytes(blob).to_bytes() == load_song(str(path)).to_bytes() == expected
        assert detect_format_from_bytes(blob) == 'mod' and probe_bytes(blob).supported


@pytest.mark.parametrize('tail', [bytes(3), bytes(5), bytes(4) + b'junk', b'not an xz stream'],
                         ids=['3 nulls', '5 nulls', 'nulls then junk', 'junk'])
def test_xz_followed_by_anything_but_padding_is_refused(tail: bytes) -> None:
    # As xz -d does: "Compressed data is corrupt".
    blob = lzma.compress(MOD) + tail
    with pytest.raises(ContainerError):
        load_song_from_bytes(blob)
    with pytest.raises(ContainerError):
        load_song_from_bytes(lzma.compress(MOD[:5000]) + tail + lzma.compress(MOD[5000:]))
    assert detect_format_from_bytes(blob) is None           # (a damaged container, read to its end)
    result = probe_bytes(blob)
    assert not result.supported and result.container == 'xz'


# ---- 3. companions -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('names', [
    ['folder\\', 'folder\\song.mod'],
    ['readme.stk'], ['README.M15'],
    ['mod.txt'], ['mod.me', 'info.txt'], ['MOD.1st'], ['mod.songname', 'readme.txt'],
], ids=lambda names: '+'.join(names))
def test_zip_of_one_module_among_folders_and_amiga_names(names: list[str], tmp_path) -> None:
    members = {name: (b'' if name.endswith('\\') else MOD if i == len(names) - 1 or name.lower().startswith(
        ('mod.', 'readme.')) else b'text') for i, name in enumerate(names)}
    expected = load_song_from_bytes(MOD).to_bytes()
    detect_path, detect_bytes, probe_path, probe_data, load_path, load_data = _all_six(
        _zip(members), tmp_path, 'pack.zip')
    assert detect_path == detect_bytes == 'mod'
    assert probe_path.supported and probe_data.supported
    assert load_path.to_bytes() == load_data.to_bytes() == expected


def test_amiga_names_and_companions_together_are_several_modules() -> None:
    assert '2 candidate modules' in probe_bytes(_zip({'mod.intro': MOD, 'song.mod': MOD})).errors[0]
    # A system file stays a companion, Amiga name or not.
    assert probe_bytes(_zip({'__MACOSX/mod.song': b'x', '._mod.song': b'x', 'mod.song': MOD})).supported
