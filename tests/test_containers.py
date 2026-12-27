"""Compressed containers (#239): gzip (.gz, .mdz/.xmz/.s3z/.itz), bzip2, xz and single-module zip files
are unwrapped by load_song, probe_file, probe_bytes, detect_format and detect_format_from_bytes."""
from __future__ import annotations

from pathlib import Path
import bz2
import gzip
import io
import lzma
import os
import random
import re
import struct
import tracemalloc
import zipfile
import zlib

import pytest

from nodmod import (ProbeResult, detect_format, detect_format_from_bytes, load_song, load_song_from_bytes, probe_bytes,
                    probe_file)
from nodmod._containers import _COMPANION_EXTENSIONS, inner_name
from nodmod._formats import EXTENSIONS

MUSIC = os.path.join(os.path.dirname(__file__), '..', 'music')
MOD = Path(os.path.join(MUSIC, 'spice_it_up.mod')).read_bytes()
XM = Path(os.path.join(MUSIC, 'catch_22.xm')).read_bytes()
S3M = Path(os.path.join(MUSIC, 'celestial_lullabye.s3m')).read_bytes()
MiB = 1 << 20


def _zip(members: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED, dirs: tuple[str, ...] = ()) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', method) as zf:
        for d in dirs:
            zf.writestr(zipfile.ZipInfo(d), b'')
        for name, data in members.items():
            zf.writestr(name, data)
    return out.getvalue()


WRAP = {
    'gzip': gzip.compress,
    'bzip2': bz2.compress,
    'xz': lzma.compress,
    'zip': lambda data: _zip({'song.mod': data}),
}


def _stk() -> bytes:
    """A 15-sample Soundtracker module: no format tag, recognized by its ``.mod`` name only."""
    data = bytearray(b'stk test'.ljust(20, b'\x00'))
    for i in range(15):
        length = 50 if i < 2 else 0
        data += f"smp{i}".encode().ljust(22, b'\x00') + length.to_bytes(2, 'big') + bytes([0, 64 if length else 0])
        data += (0).to_bytes(2, 'big') + (1).to_bytes(2, 'big')
    data += bytes([2, 0x78]) + bytes([0, 1]).ljust(128, b'\x00')
    for _ in range(2 * 64 * 4):
        data += bytes([0x01, 0xAC, 0x10, 0x00])
    data += bytes(200)
    return bytes(data)


class _Pipe(io.RawIOBase):
    """A stream that cannot seek."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        return self._data.readinto(buffer)


def _sources(blob: bytes, tmp_path, name: str):
    """The same container as a path, a seekable stream and a stream that cannot seek."""
    path = tmp_path / name
    path.write_bytes(blob)
    return [('path', lambda: str(path), {}),
            ('stream', lambda: io.BytesIO(blob), {'filename': name}),
            ('pipe', lambda: _Pipe(blob), {'filename': name})]


# ---- every container, for paths, bytes and streams ---------------------------------------------------------------

@pytest.mark.parametrize('container', list(WRAP))
@pytest.mark.parametrize('raw', [MOD, XM, S3M], ids=['mod', 'xm', 's3m'])
def test_every_container_for_paths_bytes_and_streams(container: str, raw: bytes, tmp_path) -> None:
    blob = WRAP[container](raw)
    expected_format = detect_format_from_bytes(raw)
    expected_probe = probe_bytes(raw)
    expected_bytes = load_song_from_bytes(raw).to_bytes()
    assert expected_probe.container is None

    assert detect_format_from_bytes(blob) == expected_format
    probed = probe_bytes(blob)
    assert probed.container == container
    assert (probed.detected_format, probed.supported, probed.metadata) == \
        (expected_probe.detected_format, expected_probe.supported, expected_probe.metadata)
    assert load_song_from_bytes(blob).to_bytes() == expected_bytes

    for kind, source, kwargs in _sources(blob, tmp_path, 'wrapped.bin'):
        assert detect_format(source(), **kwargs) == expected_format, kind
        probed = probe_file(source(), **kwargs)
        assert probed.container == container and probed.supported, kind
        assert probed.metadata == expected_probe.metadata, kind
        assert load_song(source(), **kwargs).to_bytes() == expected_bytes, kind


def test_probe_path_is_the_container_path(tmp_path) -> None:
    path = tmp_path / 'song.xm.gz'
    path.write_bytes(gzip.compress(XM))
    result = probe_file(str(path))
    assert result.path == str(path) and result.detected_format == 'xm' and result.container == 'gzip'
    assert probe_bytes(gzip.compress(XM), filename='a.xmz').path == 'a.xmz'


def test_probe_result_stays_compatible() -> None:
    result = ProbeResult('x', 'mod', True, 'MODSong', (), (), {})
    assert result.container is None
    assert result == ProbeResult('x', 'mod', True, 'MODSong', (), (), {}, None)


def test_gzip_with_several_members_and_multi_stream_bzip2_xz() -> None:
    half = len(XM) // 2
    for compress in (gzip.compress, bz2.compress, lzma.compress):
        blob = compress(XM[:half]) + compress(XM[half:])
        assert load_song_from_bytes(blob).to_bytes() == load_song_from_bytes(XM).to_bytes()


# ---- decompress=False ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('container', list(WRAP))
def test_decompress_false_keeps_the_raw_behaviour(container: str, tmp_path) -> None:
    blob = WRAP[container](MOD)
    assert detect_format_from_bytes(blob, decompress=False) is None
    result = probe_bytes(blob, decompress=False)
    assert not result.supported and result.detected_format is None and result.container is None
    with pytest.raises(ValueError, match='Unsupported or unrecognized'):
        load_song_from_bytes(blob, decompress=False)
    path = tmp_path / 'x.gz'
    path.write_bytes(blob)
    assert detect_format(str(path), decompress=False) is None
    assert probe_file(str(path), decompress=False).container is None
    with pytest.raises(ValueError, match='Unsupported or unrecognized'):
        load_song(str(path), decompress=False)
    # Raw modules are the same either way.
    assert probe_bytes(MOD, decompress=False) == probe_bytes(MOD)


def test_a_module_whose_name_starts_like_a_container_is_not_one() -> None:
    for prefix in (b'BZh9', b'\x1f\x8b', b'PK', b'BZh91AY'):
        data = prefix + MOD[len(prefix):]
        assert detect_format_from_bytes(data) == 'mod'
        assert probe_bytes(data).container is None
        assert load_song_from_bytes(data).songname.startswith(prefix.decode('latin-1'))


# ---- filename hints ------------------------------------------------------------------------------------------------

def test_inner_name_mapping() -> None:
    assert inner_name('song.mod.gz') == 'song.mod'
    assert inner_name('dir/song.xm.bz2') == 'dir/song.xm'
    assert inner_name('song.it.xz') == 'song.it'
    assert inner_name('song.mdz') == 'song.mod'
    assert inner_name('song.xmz') == 'song.xm'
    assert inner_name('song.s3z') == 'song.s3m'
    assert inner_name('song.itz') == 'song.it'
    assert inner_name('SONG.MDZ') == 'SONG.MOD'
    assert inner_name('song.gz') == 'song'
    assert inner_name('song.mod') == 'song.mod'
    assert inner_name('') == ''


def test_soundtracker_mod_needs_its_hint_after_unwrapping(tmp_path) -> None:
    stk = _stk()
    for name in ('x.bin', 'x.mdz', 'x.mod.gz', 'x.zip'):      # an extension that is no module's: not recognized
        assert detect_format_from_bytes(stk, filename=name) is None, name
    assert detect_format_from_bytes(stk, filename='x.mod') == 'mod'
    cases = [
        (gzip.compress(stk), 'x.mdz'), (gzip.compress(stk), 'x.MDZ'), (gzip.compress(stk), 'x.mod.gz'),
        (bz2.compress(stk), 'x.mod.bz2'), (lzma.compress(stk), 'x.mod.xz'),
        (_zip({'readme.txt': b'hi', 'x.mod': stk}), 'pack.zip'),
    ]
    for blob, name in cases:
        assert detect_format_from_bytes(blob, filename=name) == 'mod', name
        result = probe_bytes(blob, filename=name)
        assert result.supported and result.metadata['n_samples'] == 15, name
        song = load_song_from_bytes(blob, filename=name)
        assert song.n_sample_slots == 15, name
        path = tmp_path / name
        path.write_bytes(blob)
        assert detect_format(str(path)) == 'mod' and probe_file(str(path)).supported, name
        assert load_song(str(path)).n_sample_slots == 15, name
        assert detect_format(io.BytesIO(blob), filename=name) == 'mod', name
    # Without the .mod name it is not recognized: the inner name is what counts (a zip member named
    # .bin is no module's). A bare ``x.gz`` holds ``x``: a name with no extension, as
    # untagged modules are often named, so it is recognized.
    for blob, name in [(gzip.compress(stk), 'x.bin.gz'), (_zip({'x.bin': stk}), 'x.mod')]:
        assert detect_format_from_bytes(blob, filename=name) is None, name
    assert detect_format_from_bytes(gzip.compress(stk), filename='x.gz') == 'mod'


def test_hint_maps_xmz_s3z_itz() -> None:
    # Formats with a signature are found whatever the name; the hint is only mapped.
    for data, name, fmt in [(XM, 'a.xmz', 'xm'), (S3M, 'a.s3z', 's3m'), (MOD, 'a.mdz', 'mod')]:
        assert detect_format_from_bytes(gzip.compress(data), filename=name) == fmt


# ---- zip members ---------------------------------------------------------------------------------------------------

def test_zip_companions_are_ignored(tmp_path) -> None:
    blob = _zip({'file_id.diz': b'x', 'README': b'x', 'readme.1st': b'x', 'info.nfo': b'x', 'notes.txt': b'x',
                 'Readme.md': b'x', '__MACOSX/._song.xm': b'\x00' * 100, '._song.xm': b'x', '.DS_Store': b'x',
                 'Thumbs.db': b'x', 'pack/song.xm': XM}, dirs=('pack/', 'empty/'))
    assert detect_format_from_bytes(blob) == 'xm'
    assert probe_bytes(blob).container == 'zip'
    assert load_song_from_bytes(blob).to_bytes() == load_song_from_bytes(XM).to_bytes()
    stored = _zip({'song.xm': XM, 'file_id.diz': b'x'}, method=zipfile.ZIP_STORED)
    assert load_song_from_bytes(stored).to_bytes() == load_song_from_bytes(XM).to_bytes()


def test_zip_with_several_modules_or_none_is_refused(tmp_path) -> None:
    several = _zip({'a.mod': MOD, 'b.xm': XM, 'file_id.diz': b'x'})
    none = _zip({'file_id.diz': b'x', 'readme.txt': b'x'}, dirs=('d/',))
    path = tmp_path / 'several.zip'
    path.write_bytes(several)
    for call in (lambda: load_song_from_bytes(several), lambda: load_song(str(path))):
        with pytest.raises(ValueError, match=r"2 candidate modules \('a.mod', 'b.xm'\)"):
            call()
    with pytest.raises(ValueError, match='no candidate module'):
        load_song_from_bytes(none)
    # Detection and probes take such a zip for a file that is not a module.
    for blob, why in ((several, r"2 candidate modules \('a.mod', 'b.xm'\)"), (none, 'no candidate module')):
        assert detect_format_from_bytes(blob) is None
        _assert_unsupported(probe_bytes(blob), 'zip', why)
    assert detect_format(str(path)) is None
    _assert_unsupported(probe_file(str(path)), 'zip', '2 candidate modules')


def _assert_unsupported(result: ProbeResult, container: str | None, error: str) -> None:
    assert not result.supported and result.detected_format is None and result.loader is None, result
    assert result.container == container and len(result.errors) == 1, result
    assert re.search(error, result.errors[0]), result.errors


def _zip_without_a_module(what: str) -> bytes:
    if what == 'docx':
        return _zip({'[Content_Types].xml': b'<x/>', 'word/document.xml': b'<x/>', 'docProps/app.xml': b'<x/>'})
    if what == 'jar':
        return _zip({'META-INF/MANIFEST.MF': b'Manifest-Version: 1.0', 'a/B.class': b'\xca\xfe\xba\xbe'})
    if what == 'empty':
        return _zip({}, dirs=('pack/',))
    if what == 'readme only':
        return _zip({'README': b'hello'})
    return _zip({'a.mod': MOD, 'b.xm': XM})          # several modules


# Ordinary files that are not modules, from a container (#239 audit): detection gives None and probes an
# unsupported result (as for any other file), loading raises ValueError.
_NOT_MODULES = {
    **{f'zip {what}': (lambda what=what: _zip_without_a_module(what), 'zip', what)
       for what in ('docx', 'jar', 'empty', 'readme only', 'several modules')},
    'zip without members': (lambda: _zip({}), None, 'Unsupported or unrecognized'),   # (no local header: no container)
    'bad zip': (lambda: b'PK\x03\x04' + bytes(100), 'zip', 'not a zip file'),
    'zip magic only': (lambda: b'PK\x03\x04', 'zip', 'not a zip file'),
    'zip without its end': (lambda: WRAP['zip'](MOD)[:-30], 'zip', 'not a zip file'),
    **{f'truncated {name}': (lambda name=name: WRAP[name](MOD)[:200], name, 'Cannot decompress')
       for name in ('gzip', 'bzip2', 'xz')},
    'truncated gzip header': (lambda: WRAP['gzip'](MOD)[:5], 'gzip', 'gzip'),
    'damaged xz': (lambda: _XZ_HEAD + bytes(60), 'xz', 'xz'),
}
_XZ_HEAD = lzma.compress(b'')[:6]


@pytest.mark.parametrize('case', list(_NOT_MODULES))
def test_a_container_without_a_readable_module_is_no_module(case: str, tmp_path) -> None:
    make, container, why = _NOT_MODULES[case]
    blob = make()
    why = {'docx': '3 candidate modules', 'jar': '2 candidate modules', 'empty': 'no candidate module',
           'readme only': 'no candidate module', 'several modules': '2 candidate modules'}.get(why, why)
    path = tmp_path / 'thing.docx'
    path.write_bytes(blob)
    assert detect_format_from_bytes(blob) is None
    assert detect_format(str(path)) is None
    assert detect_format(io.BytesIO(blob)) is None
    probe_error = why if container else 'Unrecognized tracker module format'
    _assert_unsupported(probe_bytes(blob), container, probe_error)
    _assert_unsupported(probe_file(str(path)), container, probe_error)
    assert probe_file(str(path)).path == str(path)
    with pytest.raises(ValueError, match=why):
        load_song_from_bytes(blob)
    with pytest.raises(ValueError, match=why):
        load_song(str(path))
    # The bytes as they are: no format, as in 1.2.9.
    assert detect_format_from_bytes(blob, decompress=False) is None
    assert not probe_bytes(blob, decompress=False).supported


def test_a_container_past_the_limit_still_raises_in_detection_and_probes() -> None:
    blob = gzip.compress(XM)
    for call in (lambda: detect_format_from_bytes(blob, max_uncompressed_size=100),
                 lambda: probe_bytes(blob, max_uncompressed_size=100),
                 lambda: probe_bytes(gzip.compress(S3M), max_uncompressed_size=len(S3M) - 1)):
        with pytest.raises(ValueError, match='max_uncompressed_size') as info:
            call()
        assert type(info.value) is ValueError
    # Invalid limits raise even for files that are no module.
    with pytest.raises(ValueError, match='max_uncompressed_size must'):
        probe_bytes(_zip_without_a_module('docx'), max_uncompressed_size=0)


def test_a_probe_reads_only_what_it_needs_so_a_load_may_still_fail() -> None:
    # The module is larger than the limit, past the bytes the probe reads: supported, yet not loadable. (A MOD:
    # its probe reads its head; the big probe reads every pattern header, so the size too, since 1.3.1.)
    from nodmod import MODSong
    song = MODSong()
    song.set_sample_pcm(1, random.Random(0).randbytes(120_000))
    big = song.to_bytes()
    blob = gzip.compress(big)
    limit = (1 << 16) + 1
    assert len(big) > limit
    assert probe_bytes(blob, max_uncompressed_size=limit).supported
    with pytest.raises(ValueError, match='max_uncompressed_size'):
        load_song_from_bytes(blob, max_uncompressed_size=limit)
    # So may a container cut short past those bytes.
    cut = gzip.compress(big)[:-2000]
    assert probe_bytes(cut).supported
    with pytest.raises(ValueError, match='Cannot decompress'):
        load_song_from_bytes(cut)
    # Or a zip member whose checksum is wrong past them.
    stored = bytearray(_zip({'song.xm': big}, method=zipfile.ZIP_STORED))
    stored[stored.index(b'song.xm') + len(b'song.xm') + len(big) - 10] ^= 0xFF
    assert probe_bytes(bytes(stored)).supported
    with pytest.raises(ValueError, match='CRC'):
        load_song_from_bytes(bytes(stored))


def test_zip_companions_keep_modules_named_like_them() -> None:
    # A module named readme... is a module; images, icons and programs are companions.
    blob = _zip({'readme_theme.mod': MOD, 'README.txt': b'x', 'readme': b'x', 'cover.JPG': b'x', 'cover.jpeg': b'x',
                 'shot.png': b'x', 'anim.gif': b'x', 'logo.bmp': b'x', 'folder.ico': b'x', 'site.url': b'x',
                 'player.exe': b'MZ', 'info.htm': b'x', 'manual.pdf': b'x'})
    assert detect_format_from_bytes(blob) == 'mod'
    assert probe_bytes(blob).supported
    assert load_song_from_bytes(blob).to_bytes() == load_song_from_bytes(MOD).to_bytes()
    assert not _COMPANION_EXTENSIONS & EXTENSIONS
    # A readme with a module's extension is a candidate too.
    for name in ('readme.xm', 'README.MOD', 'readme.mptm'):
        several = _zip({'song.mod': MOD, name: XM})
        assert '2 candidate modules' in probe_bytes(several).errors[0], name


@pytest.mark.parametrize('metadata', ['__MACOSX/track.mod', '._track.mod'])
def test_zip_metadata_is_excluded_before_checking_module_extensions(metadata):
    assert not probe_bytes(_zip({metadata: MOD})).supported
    data = _zip({metadata: MOD, 'readme_theme.xm': XM})
    assert detect_format_from_bytes(data) == 'xm'
    assert load_song_from_bytes(data).file_extension == 'xm'


# ---- one layer only ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('outer', list(WRAP))
@pytest.mark.parametrize('inner', list(WRAP))
def test_nested_containers_are_not_unwrapped_twice(outer: str, inner: str) -> None:
    nested = WRAP[outer](WRAP[inner](MOD)) if outer != 'zip' else _zip({'song.bin.gz': WRAP[inner](MOD)})
    assert detect_format_from_bytes(nested, filename='song.bin.gz') is None
    result = probe_bytes(nested, filename='song.bin.gz')
    assert result.container == outer and not result.supported and result.detected_format is None
    with pytest.raises(ValueError, match='Unsupported or unrecognized'):
        load_song_from_bytes(nested, filename='song.bin.gz')
    # With a module's name the inner container goes to the extension fallback, as any other bytes do,
    # and is refused there: it is not unwrapped.
    name = 'song.mod.gz' if outer != 'zip' else 'song.zip'
    nested = nested if outer != 'zip' else _zip({'song.mod': WRAP[inner](MOD)})
    assert not probe_bytes(nested, filename=name).supported
    with pytest.raises((ValueError, NotImplementedError)):
        load_song_from_bytes(nested, filename=name)


# ---- size limit ----------------------------------------------------------------------------------------------------

def _gzip_bomb(size: int) -> bytes:
    """A gzip file of ``size`` zero bytes (members of 1 MiB each), about 1 KB per MiB."""
    return gzip.compress(bytes(MiB)) * (size // MiB)


def _peak(call) -> tuple[BaseException | None, int]:
    tracemalloc.start()
    try:
        call()
        error = None
    except BaseException as exc:      # noqa: BLE001 (returned to the test)
        error = exc
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return error, peak


def test_gzip_bomb_is_refused_at_a_small_peak() -> None:
    bomb = _gzip_bomb(1 << 30)                        # 1 GB, about 1 MB compressed
    assert len(bomb) < 2 * MiB
    error, peak = _peak(lambda: load_song_from_bytes(bomb, max_uncompressed_size=MiB))
    assert isinstance(error, ValueError) and 'max_uncompressed_size' in str(error), error
    assert peak < 8 * MiB, peak
    error, peak = _peak(lambda: load_song_from_bytes(bomb))           # the default limit: 64 MiB
    assert isinstance(error, ValueError) and 'max_uncompressed_size' in str(error), error
    assert peak < 100 * MiB, peak
    # Detection and probes decompress the head only (64 KiB of zeros are no module's)...
    for call in (lambda: detect_format_from_bytes(bomb), lambda: probe_bytes(bomb)):
        error, peak = _peak(call)
        assert error is None and peak < 8 * MiB, (error, peak)
    assert not probe_bytes(bomb).supported
    error, peak = _peak(lambda: detect_format_from_bytes(bomb, filename='x.mod'))     # (by its name)
    assert error is None and peak < 8 * MiB, (error, peak)
    # ... unless the probe needs the whole module (an untagged 15-sample MOD's length): then the limit holds.
    error, peak = _peak(lambda: probe_bytes(bomb, filename='x.mod'))
    assert isinstance(error, ValueError) and 'max_uncompressed_size' in str(error), error
    assert peak < 100 * MiB, peak
    error, peak = _peak(lambda: probe_bytes(bomb, filename='x.mod', max_uncompressed_size=MiB))
    assert isinstance(error, ValueError) and peak < 8 * MiB, (error, peak)
    with pytest.raises(ValueError, match='max_uncompressed_size'):
        detect_format_from_bytes(bomb, max_uncompressed_size=1000)


@pytest.mark.parametrize('compress', [bz2.compress, lzma.compress], ids=['bzip2', 'xz'])
def test_bzip2_and_xz_bombs_are_refused(compress) -> None:
    bomb = compress(bytes(MiB)) * 64                  # several streams, 64 MiB in all
    error, peak = _peak(lambda: load_song_from_bytes(bomb, max_uncompressed_size=MiB))
    assert isinstance(error, ValueError) and 'max_uncompressed_size' in str(error), error
    assert peak < 16 * MiB, peak          # (xz's decoder holds its 8 MiB dictionary)


def _zip_lying(data_size: int, declared: int) -> bytes:
    """A zip archive of one deflated member of ``data_size`` zero bytes, its headers declaring ``declared``."""
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    chunk = bytes(MiB)
    payload = b''.join(deflate.compress(chunk) for _ in range(data_size // MiB)) + deflate.flush()
    name = b'bomb.mod'
    local = struct.pack('<4s5H3L2H', b'PK\x03\x04', 20, 0, 8, 0, 0, 0, len(payload), declared, len(name), 0) + name
    central = struct.pack('<4s6H3L5H2L', b'PK\x01\x02', 20, 20, 0, 8, 0, 0, 0, len(payload), declared,
                          len(name), 0, 0, 0, 0, 0, 0) + name
    end = struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 1, 1, len(central), len(local) + len(payload), 0)
    return local + payload + central + end


@pytest.mark.parametrize('declared', [1000, 0xFFFFFFFE])
def test_zip_whose_declared_size_lies_is_refused(declared: int) -> None:
    bomb = _zip_lying(256 * MiB, declared)
    assert len(bomb) < 2 * MiB
    error, peak = _peak(lambda: load_song_from_bytes(bomb, max_uncompressed_size=MiB))
    assert isinstance(error, ValueError), error
    assert peak < 8 * MiB, peak
    error, peak = _peak(lambda: load_song_from_bytes(bomb))
    assert isinstance(error, ValueError), error
    assert peak < 100 * MiB, peak


def test_limit_is_inclusive() -> None:
    blob = gzip.compress(XM)
    assert load_song_from_bytes(blob, max_uncompressed_size=len(XM)).to_bytes() == load_song_from_bytes(XM).to_bytes()
    with pytest.raises(ValueError, match='max_uncompressed_size'):
        load_song_from_bytes(blob, max_uncompressed_size=len(XM) - 1)
    with pytest.raises(ValueError, match='max_uncompressed_size'):
        probe_bytes(gzip.compress(S3M), max_uncompressed_size=len(S3M) - 1)   # (S3M sample headers are read)
    # A raw module is not limited.
    assert load_song_from_bytes(XM, max_uncompressed_size=1).to_bytes() == load_song_from_bytes(XM).to_bytes()


@pytest.mark.parametrize('value, error', [(True, TypeError), (False, TypeError), (0, ValueError), (-1, ValueError),
                                          (1.5, TypeError), ('64', TypeError), (None, TypeError)])
def test_max_uncompressed_size_is_validated(value, error, tmp_path) -> None:
    path = tmp_path / 'x.mod'
    path.write_bytes(MOD)
    calls = [lambda **kw: load_song(str(path), **kw), lambda **kw: load_song_from_bytes(MOD, **kw),
             lambda **kw: probe_file(str(path), **kw), lambda **kw: probe_bytes(MOD, **kw),
             lambda **kw: detect_format(str(path), **kw), lambda **kw: detect_format_from_bytes(MOD, **kw)]
    for call in calls:
        with pytest.raises(error, match='max_uncompressed_size must'):
            call(max_uncompressed_size=value)
        with pytest.raises(error, match='max_uncompressed_size must'):
            call(max_uncompressed_size=value, decompress=False)


# ---- damaged containers --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('container', list(WRAP))
def test_damaged_containers_raise_value_error(container: str) -> None:
    blob = WRAP[container](XM)
    cut = blob[:len(blob) // 2]
    with pytest.raises(ValueError, match=container):
        load_song_from_bytes(cut)
    # Probes read the module's head, and say what they could not read when it is cut short there.
    head_cut = blob[:200]
    assert detect_format_from_bytes(head_cut) is None
    _assert_unsupported(probe_bytes(head_cut), container, container)


# ---- streams -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('container', list(WRAP))
def test_stream_position_is_restored(container: str, tmp_path) -> None:
    blob = WRAP[container](S3M)
    stream = io.BytesIO(b'junk' * 10 + blob + b'tail')
    stream.seek(40)
    assert detect_format(stream) == 's3m' and stream.tell() == 40
    assert probe_file(stream).container == container and stream.tell() == 40
    path = tmp_path / 'x.bin'
    path.write_bytes(b'junk' + blob)
    with open(path, 'rb') as handle:
        handle.seek(4)
        assert detect_format(handle) == 's3m' and handle.tell() == 4
        assert probe_file(handle).supported and handle.tell() == 4
        with pytest.raises(ValueError):
            detect_format(handle, max_uncompressed_size=100)
        assert handle.tell() == 4


@pytest.mark.parametrize('container', list(WRAP))
def test_non_seekable_streams(container: str) -> None:
    blob = WRAP[container](XM)
    assert detect_format(_Pipe(blob)) == 'xm'
    assert probe_file(_Pipe(blob)).container == container
    assert load_song(_Pipe(blob)).to_bytes() == load_song_from_bytes(XM).to_bytes()
    stk = gzip.compress(_stk())
    assert detect_format(_Pipe(stk), filename='x.mdz') == 'mod'
    assert load_song(_Pipe(stk), filename='x.mdz').n_sample_slots == 15


def test_a_gzip_file_object_is_read_as_it_is_given() -> None:
    # A file object that decompresses already gives the module: it is not unwrapped again.
    with gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(XM))) as member:
        assert load_song(member).to_bytes() == load_song_from_bytes(XM).to_bytes()


def test_bytes_after_the_last_gzip_member_are_ignored() -> None:
    expected = load_song_from_bytes(XM).to_bytes()
    for padding in (b'\x00' * 512, b'junk'):
        assert load_song_from_bytes(gzip.compress(XM) + padding).to_bytes() == expected
    with pytest.raises(ValueError, match='gzip'):
        load_song_from_bytes(b'\x1f\x8b\x08' + b'junk' * 10)          # a damaged header
