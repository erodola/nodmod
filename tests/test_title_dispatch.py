"""An IT or XM signature can also be the first part of another module's title."""
from array import array
import gzip
import io
import json
import struct
import zipfile

import pytest

import nodmod as n
from nodmod.__main__ import main
from .test_detect_head_bounded import _SyntheticPipe
from .test_format_contract import populated

_TITLES = ['ImpMix', 'IMPMix', 'Extended Module: Hi']


@pytest.mark.parametrize("title", [b'D.T.', b'GTK\x04', b'GT2\x08', bytes.fromhex('020113131412010b')])
@pytest.mark.parametrize("cls", [n.MODSong, n.S3MSong])
def test_tracker_signatures_in_titles(title, cls):
    original = cls().to_bytes()
    data = title + original[len(title):]
    for payload in (data, gzip.compress(data)):
        assert n.detect_format_from_bytes(payload, filename='wrong.dtm') == cls().file_extension
        assert n.probe_bytes(payload).supported
        assert isinstance(n.load_song_from_bytes(payload), cls)


@pytest.mark.parametrize("title", [b'RIFF1234DSMF', b'PSM\xfe', b'PSM 1234FILE', b'AMF\x0e', b'GDM\xfe'])
def test_dos_signature_in_mod_title(title):
    data = n.MODSong().to_bytes()
    data = title + data[len(title):]
    for source in (data, gzip.compress(data)):
        assert n.detect_format_from_bytes(source) == 'mod'
        assert n.probe_bytes(source, filename='wrong.psm').detected_format == 'mod'
        assert isinstance(n.load_song_from_bytes(source), n.MODSong)


def _check_dispatch(song, tmp_path, capsys):
    data = song.to_bytes()
    direct = type(song)()
    direct.load(io.BytesIO(data))
    expected = list(direct.iter_note_events())
    fmt = song.file_extension
    wrong = 'test.mod' if fmt != 'mod' else 'test.it'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(wrong, data)
    for payload in (data, gzip.compress(data), buf.getvalue()):
        path = tmp_path / wrong
        path.write_bytes(payload)
        assert n.detect_format_from_bytes(payload) == n.detect_format(path) == fmt
        for probe in (n.probe_bytes(payload, filename=wrong), n.probe_file(path)):
            assert probe.supported and probe.detected_format == fmt
        for loaded in (n.load_song_from_bytes(payload, filename=wrong), n.load_song(path)):
            assert type(loaded) is type(song)
            assert loaded.songname == direct.songname
            assert list(loaded.iter_note_events()) == expected
        assert main(['probe', '--json', str(path)]) == 0
        record, = json.loads(capsys.readouterr().out)
        assert record['detected_format'] == fmt and record['supported']
        assert main(['info', '--json', str(path)]) == 0
        assert json.loads(capsys.readouterr().out)['format'] == fmt
        assert path.read_bytes() == payload


@pytest.mark.parametrize('cls', [n.MODSong, n.S3MSong, n.STMSong, n.STXSong, n.PTMSong, n.IMFSong])
@pytest.mark.parametrize('title', _TITLES)
@pytest.mark.parametrize('blank', [False, True])
def test_signature_in_title(cls, title, blank, tmp_path, capsys):
    song = cls()
    if not blank:
        pcm = array('b', [0, 40, -40, 0] * 64)
        if cls is n.IMFSong:
            song.load_sample_from_raw(song.new_instrument(), pcm.tobytes(), 1)
        else:
            song.set_sample_pcm(1, pcm)
        song.set_note(0, 0, 1, 1, 'C-4')
        assert len(list(song.iter_note_events())) == 1
    song.set_songname(title)
    _check_dispatch(song, tmp_path, capsys)


@pytest.mark.parametrize('fmt', ['it', 'mptm', 'xm'])
def test_real_signature_with_wrong_suffix(fmt, tmp_path, capsys):
    from nodmod import _formats

    song = populated(_formats.BY_NAME[fmt])
    _check_dispatch(song, tmp_path, capsys)
    # A tag among stored samples alone isn't a MOD header, even with a
    # plausible song length in byte 950.
    song.get_sample(*((1,) if fmt == 'xm' else ()), 1).waveform = array('b', [1] * 8192)
    data = bytearray(song.to_bytes())
    data[1080:1084] = b'M.K.'
    assert n.detect_format_from_bytes(data, filename='song.mod') == fmt


def test_ambiguous_headers_are_refused(tmp_path, capsys):
    data = bytearray(n.MODSong().to_bytes())
    data[:4] = b'IMPM'
    # A second valid header lives in the MOD sample names. IT's empty
    # pattern has a zero pointer. The first MOD sample is two words long.
    struct.pack_into('<6H', data, 32, 1, 0, 0, 1, 0x214, 0x200)
    data[50:52] = bytes([6, 125])
    data[193:197] = bytes(4)
    data.extend(bytes(4))
    for cls in (n.ITSong, n.MODSong):
        direct = cls()
        direct.load(io.BytesIO(data))
        assert direct.pattern_seq == [0] and not direct.load_warnings
    for name in ('song.it', 'song.mod'):
        path = tmp_path / name
        path.write_bytes(gzip.compress(data))
        assert n.detect_format(path) is None
        assert n.detect_format_from_bytes(data, filename=name) is None
        for probe in (n.probe_file(path), n.probe_bytes(data)):
            assert not probe.supported and probe.detected_format is None
            assert 'ambiguous' in probe.errors[0].lower()
        with pytest.raises(ValueError, match='[Aa]mbiguous'):
            n.load_song(path)
        with pytest.raises(ValueError, match='[Aa]mbiguous'):
            n.load_song_from_bytes(data, filename=name)
        assert main(['info', str(path)]) == 1
        assert 'ambiguous' in capsys.readouterr().err.lower()


def test_false_mptm_version_in_mod_name_stays_bounded():
    data = bytearray(n.MODSong().to_bytes())
    data[:4] = b'IMPM'
    data[40:42] = b'\x89\x08'
    stream = _SyntheticPipe(bytes(data), 10 << 20)
    assert n.detect_format(stream) == 'mod'
    assert stream.total <= 1 << 16


@pytest.mark.parametrize('frames', [4, 8, 24, 1028])
def test_mod_sample_length_can_look_like_an_it_version(frames):
    song = n.MODSong()
    song.set_songname('IMPMix')
    song.set_sample_pcm(1, array('b', [0, 40, -40, 0] * (frames // 4)))
    song.set_note(0, 0, 1, 1, 'C-4')
    assert n.detect_format_from_bytes(song.to_bytes()) == 'mod'


def test_long_mod_name_cannot_supply_it_tables_in_a_stream():
    song = n.MODSong()
    song.set_songname('IMPMix')
    song.set_sample_pcm(1, array('b', [0, 40, -40, 0] * 16385))
    song.get_sample(1).name = 'long drum sample names'
    data = song.to_bytes()
    assert n.detect_format_from_bytes(data) == n.detect_format_from_bytes(gzip.compress(data)) == 'mod'


def test_inactive_loop_offsets_do_not_hide_mod(tmp_path, capsys):
    song = n.MODSong()
    song.set_sample_pcm(1, array('b', [0, 40, -40, 0] * 64))
    song.set_note(0, 0, 1, 1, 'C-4')
    song.set_sample_loop(2, 8, 0)
    song.set_songname('IMPMix')
    _check_dispatch(song, tmp_path, capsys)


def test_untagged_mod_collision_with_wrong_suffix(tmp_path, capsys):
    from .test_mod_soundtracker import _stk_file

    song = n.load_song_from_bytes(_stk_file(str(tmp_path / 'old.mod'), {}))
    song.set_songname('IMPMix')
    _check_dispatch(song, tmp_path, capsys)


@pytest.mark.parametrize('length', [129, 255])
def test_legacy_mod_order_limit_applies_despite_title(length):
    from .test_mod_flt8_limit_and_song_length import _long_song

    data = b'IMPMix' + _long_song(length)[6:]
    assert n.detect_format_from_bytes(data) == 'mod'
    assert len(n.load_song_from_bytes(data, filename='song.it').pattern_seq) == 128


def test_mod_title_with_imperfect_sample_headers():
    song = n.MODSong()
    song.set_songname('IMPMix')
    song.set_sample_pcm(1, array('b', [0, 40, -40, 0] * 64))
    song.set_note(0, 0, 1, 1, 'C-4')
    song.set_sample_loop(2, 8, 4)
    data = bytearray(song.to_bytes())
    for fine in (0, 0xF0):
        data[44] = fine
        assert n.probe_bytes(data).detected_format == 'mod'
        assert len(list(n.load_song_from_bytes(data).iter_note_events())) == 1
