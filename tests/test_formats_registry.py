"""The registry of formats (#295 B8), the detection rules built on it, and their header checks (B9)."""

from __future__ import annotations

import io
import struct

import pytest

import nodmod
from nodmod import _formats, loader, probe


def test_registry_names_every_format_once() -> None:
    names = [spec.name for spec in _formats.FORMATS]
    assert len(names) == len(set(names)) == 29
    assert set(_formats.BY_NAME) == set(names)


def test_song_types_come_from_the_registry() -> None:
    assert loader._SONG_TYPES == {spec.name: getattr(nodmod, spec.song_class) for spec in _formats.FORMATS}


def test_song_classes_still_import_from_the_loader() -> None:
    # 1.2.9 imported every Song class into nodmod.loader; the registry gives them by name (#295 audit).
    from nodmod.loader import AMSSong, MEDSong, XMSong  # noqa: F401
    assert XMSong is nodmod.XMSong and MEDSong is nodmod.MEDSong
    for spec in _formats.FORMATS:
        assert getattr(loader, spec.song_class) is getattr(nodmod, spec.song_class)
    assert loader.Song is nodmod.Song
    with pytest.raises(AttributeError, match="no attribute 'NotASong'"):
        loader.NotASong  # noqa: B018
    with pytest.raises(ImportError):
        from nodmod.loader import NotASong  # noqa: F401


def test_every_format_has_one_probe_of_its_kind() -> None:
    tables = {'head': probe._HEAD_PROBES, 'seeking': probe._SEEKING_PROBES, 'whole': probe._WHOLE_PROBES}
    for spec in _formats.FORMATS:
        assert [kind for kind, table in tables.items() if spec.name in table] == [spec.probe_kind]
        assert tables[spec.probe_kind][spec.name].__name__ == spec.probe
    assert sum(len(table) for table in tables.values()) == len(_formats.FORMATS)


def test_extension_fallback_and_corpus_extensions() -> None:
    assert probe._EXTENSION_FORMATS[0] == (('.mod', '.stk', '.m15'), 'mod')
    assert [fmt for _, fmt in probe._EXTENSION_FORMATS] == [spec.name for spec in _formats.FORMATS]
    assert _formats.EXTENSIONS == {
        '.mod', '.stk', '.m15', '.xm', '.s3m', '.it', '.stm', '.stx', '.mtm', '.669', '.digi', '.okt', '.okta', '.sfx', '.sfx2',
        '.mms', '.ptm', '.far', '.stp', '.ult', '.imf', '.mptm', '.dbm', '.mdl', '.ams', '.med', '.mmd0',
        '.mmd1', '.mmd2', '.mmd3', '.mmdc', '.dsm', '.gdm', '.psm', '.amf',
        '.dtm', '.dsym', '.dsyn', '.dysn', '.gtk', '.gt2'}
    for spec in _formats.FORMATS:
        for ext in spec.extensions:
            assert nodmod.detect_format_from_bytes(b'\x00' * 16, filename=f'x{ext}') == spec.name
            assert nodmod.detect_format_from_bytes(b'\x00' * 16, filename=ext) == spec.name   # (a bare name)


def test_detection_rules_are_ordered_data() -> None:
    rules = probe._DETECTION_RULES
    assert {name for _, name, _ in rules} == set(_formats.BY_NAME)
    tiers = [tier for tier, _, _ in rules]
    assert tiers == sorted(tiers, key=['signature', 'weak', 'damaged'].index)
    order = [name for tier, name, _ in rules if tier == 'signature']
    assert order[:4] == ['xm', 'mptm', 'it', 's3m']        # MPTM before IT: both start with IMPM
    # Start-of-file signatures come before the MOD tag at byte 1080.
    first_mod = next(i for i, (_, name, _) in enumerate(rules) if name == 'mod')
    assert all(i < first_mod for i, (tier, _, _) in enumerate(rules) if tier == 'signature')


# Detection runs the header checks of DIGI, OKT, FAR, STP and ULT, on the module's head only (#295 B9).

_SIGNATURES = {'digi': b'DIGI Booster module\x00', 'okt': b'OKTASONG', 'far': b'FAR\xfe', 'stp': b'STP3',
               'ult': b'MAS_UTrack_V00'}


@pytest.mark.parametrize('fmt', sorted(_SIGNATURES))
def test_mod_whose_title_starts_with_a_signature_is_a_mod(fmt: str) -> None:
    data = bytearray(nodmod.MODSong().to_bytes())
    data[:len(_SIGNATURES[fmt])] = _SIGNATURES[fmt]     # (the 20-byte title)
    assert nodmod.detect_format_from_bytes(bytes(data)) == 'mod'
    assert nodmod.probe_bytes(bytes(data)).supported
    assert isinstance(nodmod.load_song_from_bytes(bytes(data)), nodmod.MODSong)


def _damaged(fmt: str) -> bytes:
    """A file with ``fmt``'s signature and a header its check refuses."""
    data = bytearray(1200)
    data[:len(_SIGNATURES[fmt])] = _SIGNATURES[fmt]
    if fmt == 'digi':
        data[25] = 9                        # 9 channels
    elif fmt == 'stp':
        data[5] = 7                         # version 7
    elif fmt == 'ult':
        data[14] = ord('9')                 # version byte
    return bytes(data)                      # (OKT: no CMOD chunk; FAR: no CR LF EOF at 44)


@pytest.mark.parametrize('fmt', sorted(_SIGNATURES))
def test_damaged_header_is_still_named_when_no_format_claims_it(fmt: str) -> None:
    data = _damaged(fmt)
    assert nodmod.detect_format_from_bytes(data) == fmt
    assert not nodmod.probe_bytes(data).supported
    with pytest.raises(NotImplementedError, match=f'Unsupported {fmt.upper()} module'):
        nodmod.load_song_from_bytes(data)


@pytest.mark.parametrize('fmt', sorted(_SIGNATURES))
def test_damaged_header_with_a_mod_tag_is_a_mod(fmt: str) -> None:
    data = bytearray(nodmod.MODSong().to_bytes())
    damaged = _damaged(fmt)
    data[:44] = damaged[:44]
    if fmt == 'digi':
        data[25] = 9
    assert nodmod.detect_format_from_bytes(bytes(data)) == 'mod'


class _Counting(io.BytesIO):
    """A seekable stream recording the furthest byte read from it."""

    furthest = 0

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self.furthest = max(self.furthest, self.tell())
        return data

    def readinto(self, buffer) -> int:
        n = super().readinto(buffer)
        self.furthest = max(self.furthest, self.tell())
        return n


def _far(message_length: int, size: int) -> bytes:
    head = bytearray(98)
    head[:4], head[44:47] = b'FAR\xfe', b'\r\n\x1a'
    struct.pack_into('<HH', head, 47, 98, 0)
    struct.pack_into('<H', head, 96, message_length)
    return bytes(head) + bytes(size - 98)


@pytest.mark.parametrize('data, fmt', [
    (_far(65000, 1 << 20), 'far'),                                                     # order list past the head
    (_damaged('digi') + bytes(1 << 20), 'digi'),
    (b'MAS_UTrack_V004' + bytes(33) + bytes(1 << 20), 'ult'),
])
def test_detection_reads_the_head_only(data: bytes, fmt: str) -> None:
    stream = _Counting(data)
    assert nodmod.detect_format(stream) == fmt
    assert 0 < stream.furthest <= 1 << 16


def test_detection_reads_the_okt_chunk_headers_past_the_head_only() -> None:
    # The CMOD chunk past the head is found by reading the chunk header before it, and its own (#337).
    cmod = 8 + 8 + (1 << 17)
    data = b'OKTASONG' + b'SAMP' + struct.pack('>I', 1 << 17) + bytes(1 << 17) + b'CMOD' + struct.pack('>I', 8) \
        + bytes(8) + bytes(1 << 20)
    stream = _Counting(data)
    assert nodmod.detect_format(stream) == 'okt'
    assert stream.furthest == cmod + 8


def test_far_header_check_on_a_head() -> None:
    from nodmod.farsong import far_header_problem
    data = _far(65000, 1 << 16)
    assert far_header_problem(data) == "the file ends inside the order list"
    assert far_header_problem(data, partial=True) is None
    assert far_header_problem(data[:44] + b'\x00' + data[45:], partial=True) == "bytes 44-46 are not CR LF EOF"


def test_stk_and_m15_names_work_as_mod_ones() -> None:
    # #331: .stk and .m15 (15-sample Soundtracker names) are MOD extensions: the 15-sample check and the
    # extension fallback take them as they take .mod.
    assert _formats.BY_NAME['mod'].extensions == ('.mod', '.stk', '.m15')
    noise = bytes((i * 37 + 11) & 0xFF for i in range(5000))
    for name in ('x.mod', 'x.stk', 'X.STK', 'x.m15'):
        assert nodmod.detect_format_from_bytes(noise, filename=name) == 'mod'
        result = nodmod.probe_bytes(noise, filename=name)
        assert result.detected_format == 'mod' and not result.supported
        assert "Unsupported MOD magic" in result.errors[0]
    assert nodmod.detect_format_from_bytes(noise, filename='x.bin') is None
