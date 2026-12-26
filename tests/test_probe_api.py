from pathlib import Path
import array
import os
import struct

import pytest

from nodmod import MODSong, S3MSong, XMSong, detect_format, load_song, probe_file
from .test_helpers import assert_true


def _make_mod(path: str) -> None:
    song = MODSong()
    song.save(path, verbose=False)


def _make_xm(path: str) -> None:
    song = XMSong()
    song.save(path, verbose=False)


def _make_s3m(path: str) -> None:
    song = S3MSong()
    sample = song.get_sample(1)
    sample.instrument_type = 1
    sample.waveform = array.array("b", [1, -1, 2, -2])
    song.save(path, verbose=False)


def test_probe_valid_formats(tmp_dir: str) -> None:
    mod_path = os.path.join(tmp_dir, "probe_valid.mod")
    xm_path = os.path.join(tmp_dir, "probe_valid.xm")
    s3m_path = os.path.join(tmp_dir, "probe_valid.s3m")
    _make_mod(mod_path)
    _make_xm(xm_path)
    _make_s3m(s3m_path)

    mod = probe_file(mod_path)
    xm = probe_file(xm_path)
    s3m = probe_file(s3m_path)

    assert_true(mod.detected_format == "mod" and mod.supported and mod.loader == "MODSong", "valid MOD probe mismatch")
    assert_true(xm.detected_format == "xm" and xm.supported and xm.loader == "XMSong", "valid XM probe mismatch")
    assert_true(s3m.detected_format == "s3m" and s3m.supported and s3m.loader == "S3MSong", "valid S3M probe mismatch")
    assert_true(detect_format(mod_path) == "mod", "detect_format MOD mismatch")
    assert_true(detect_format(xm_path) == "xm", "detect_format XM mismatch")
    assert_true(detect_format(s3m_path) == "s3m", "detect_format S3M mismatch")


def test_probe_malformed_file(tmp_dir: str) -> None:
    bad_path = os.path.join(tmp_dir, "probe_bad.bin")
    with open(bad_path, "wb") as handle:
        handle.write(b"not a tracker module")
    res = probe_file(bad_path)
    assert_true(res.supported is False, "malformed file should be unsupported")
    assert_true(res.detected_format is None, "malformed file should have no detected format")
    assert_true(len(res.errors) > 0, "malformed file should expose structured errors")


def test_probe_unsupported_mod_magic(tmp_dir: str) -> None:
    mod_path = os.path.join(tmp_dir, "probe_bad_magic.mod")
    _make_mod(mod_path)

    with open(mod_path, "r+b") as handle:
        payload = bytearray(handle.read())
        payload[1080:1084] = b"99CH"
        handle.seek(0)
        handle.write(payload)
        handle.truncate()

    res = probe_file(mod_path)
    assert_true(res.detected_format == "mod", "unsupported MOD variant should still detect as mod")
    assert_true(res.supported is False, "unsupported MOD magic should be unsupported")
    assert_true(any("Unsupported MOD magic" in err for err in res.errors), "unsupported MOD magic reason missing")
    assert_true(res.metadata.get("magic") == "99CH", "probe metadata should expose MOD magic")


def test_probe_s3m_adlib(tmp_dir: str) -> None:
    s3m_path = os.path.join(tmp_dir, "probe_adlib.s3m")
    _make_s3m(s3m_path)

    with open(s3m_path, "r+b") as handle:
        payload = bytearray(handle.read())
        order_count, instrument_count, _pattern_count = struct.unpack_from("<3H", payload, 32)
        assert_true(instrument_count >= 1, "fixture should contain at least one S3M instrument")
        ptr_offset = 96 + order_count
        inst_ptr = struct.unpack_from("<H", payload, ptr_offset)[0]
        inst_offset = inst_ptr << 4
        payload[inst_offset] = 2  # Adlib instrument type
        handle.seek(0)
        handle.write(payload)
        handle.truncate()

    res = probe_file(s3m_path)
    assert_true(res.detected_format == "s3m", "Adlib S3M detects as s3m")
    assert_true(res.supported is True and not res.errors, f"Adlib S3M is supported (since 1.1.3): {res.errors}")


if __name__ == "__main__":
    tmp_dir = os.path.join(os.getcwd(), "dev")
    test_probe_valid_formats(tmp_dir)
    test_probe_malformed_file(tmp_dir)
    test_probe_unsupported_mod_magic(tmp_dir)
    test_probe_s3m_adlib(tmp_dir)
    print("OK: test_probe_api.py")


@pytest.mark.parametrize('cls', ['MTMSong', 'DIGISong', 'OKTSong', 'STXSong', 'SFXSong', 'PTMSong', 'FARSong', 'STPSong', 'ULTSong',
                                 'IMFSong', 'MPTMSong', 'DBMSong', 'MDLSong', 'AMSSong', 'MEDSong'])
def test_mod_tag_by_chance_does_not_win(tmp_dir: str, cls: str) -> None:
    """A MOD tag at byte 1080 (in a sample name or sample data) does not hide a signature at the start (#114)."""
    import nodmod
    song_cls = getattr(nodmod, cls)
    song = song_cls()
    if cls == 'MTMSong':
        song.load_sample_from_raw([0.5, -0.5] * 600, sample_idx=28)
        song.set_sample_name(28, 'x' * 15 + 'M.K.')      # sample 28's name covers bytes 1065-1086
    elif cls in ('STXSong', 'PTMSong', 'FARSong', 'ULTSong', 'MPTMSong', 'DBMSong'):
        song.load_sample_from_raw([0.5, -0.5] * 600, 1)
        if not song.patterns:
            song.add_pattern()
    elif cls in ('IMFSong', 'MDLSong', 'AMSSong'):
        song.load_sample_from_raw(song.new_instrument(), [0.5, -0.5] * 600, 1)
    else:
        song.load_sample_from_raw([0.5, -0.5] * 600)
    path = os.path.join(tmp_dir, f"tagged.{song.file_extension}")
    song.save(path)
    data = bytearray(Path(path).read_bytes())
    data[1080:1084] = b'M.K.'
    with open(path, 'wb') as f:
        f.write(bytes(data))
    assert probe_file(path).detected_format == song.file_extension
    assert type(nodmod.load_song(path)) is song_cls


@pytest.mark.parametrize('cls', ['STPSong', 'MODSong', 'STMSong', 'Composer669Song'])
def test_ptmf_by_chance_does_not_win(tmp_dir: str, cls: str) -> None:
    """PTMF at byte 44 (an STP order list, a 669 message, a MOD or STM name) does not hide the real format (#168)."""
    import nodmod
    song = getattr(nodmod, cls)()
    if not song.patterns:
        song.add_pattern()
    path = os.path.join(tmp_dir, f"ptmf.{song.file_extension}")
    song.save(path)
    data = bytearray(Path(path).read_bytes())
    data[44:48] = b'PTMF'
    with open(path, 'wb') as f:
        f.write(bytes(data))
    assert probe_file(path).detected_format == song.file_extension
    assert type(nodmod.load_song(path)) is getattr(nodmod, cls)


def test_weak_signatures_do_not_claim_other_formats(tmp_path) -> None:
    """``MTM`` at the start and ``IM10`` at byte 60 are claimed only with a whole valid header; an STM, or a 669
    that OpenMPT's MOD probe refuses, keeps its format with a MOD tag at byte 1080 (#176)."""
    from nodmod import Composer669Song, MODSong, MTMSong, STMSong

    mod = MODSong()
    mod.songname = 'MTM groove'
    mod.set_sample_pcm(2, bytes(8))
    mod.set_sample_name(2, 'abcdefghijIM10')            # IM10 at bytes 60-63
    path = tmp_path / 'a.mod'
    mod.save(str(path))
    assert path.read_bytes()[:3] == b'MTM' and path.read_bytes()[60:64] == b'IM10'
    assert detect_format(str(path)) == 'mod' and type(load_song(str(path))) is MODSong

    for song, name in ((STMSong(), 'b.stm'), (Composer669Song(), 'c.669')):
        path = tmp_path / name
        song.save(str(path))
        data = bytearray(path.read_bytes())
        data += bytes(max(0, 1084 - len(data)))
        data[1080:1084] = b'M.K.'
        path.write_bytes(bytes(data))
        if name.endswith('.stm'):
            # Bytes 1080-1083 lie in an STM's order list, and 'M.K.' names patterns past 63, which STM load
            # refuses: the header check refuses them too, so probe and load agree (#331 audit).
            assert not probe_file(path).supported or probe_file(path).detected_format != 'stm'
            continue
        assert detect_format(str(path)) == name[-3:]

    path = tmp_path / 'd.mtm'
    MTMSong().save(str(path))
    data = bytearray(path.read_bytes())
    data[3] = 0x30                                      # a version nodmod does not load: still reported as MTM
    path.write_bytes(bytes(data))
    assert detect_format(str(path)) == 'mtm' and not probe_file(str(path)).supported


def _xm_variants():
    data = Path(os.path.join(os.path.dirname(__file__), '..', 'music', 'catch_22.xm')).read_bytes()
    start = 60 + struct.unpack_from('<I', data, 60)[0]                    # the first pattern header
    variants = {}
    for label, at, value in (('byte 37', 37, b'\x00'), ('version', 58, b'\x03\x01'),
                             ('pattern header length', start, struct.pack('<I', 5)),
                             ('packing type', start + 4, b'\x01')):
        changed = bytearray(data)
        changed[at:at + len(value)] = value
        variants[label] = bytes(changed)
    return data, variants


def test_xm_probe_refuses_what_load_refuses() -> None:
    # Audit 2: probe_file checked only the length and ID text of an XM file; load also refuses a byte 37
    # other than 0x1A, a version below 0x0104 and pattern headers it cannot read.
    from nodmod import load_song_from_bytes, probe_bytes
    data, variants = _xm_variants()
    assert probe_bytes(data).supported
    for label, changed in variants.items():
        result = probe_bytes(changed)
        assert not result.supported, label
        with pytest.raises(NotImplementedError) as refused:
            load_song_from_bytes(changed)
        assert str(refused.value).endswith(result.errors[0]), label
