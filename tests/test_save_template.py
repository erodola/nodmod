"""The shared ``Song.save`` (#295 B5): every format builds its file in ``_build_file`` and saves through one
template, and XM, IT and MPTM take ``validate_samples=`` as the other formats do."""
from __future__ import annotations

import inspect
import io

import pytest

import nodmod
from nodmod import ITSong, MPTMSong, Sample, Song, XMSong, load_song_from_bytes
from .test_save_stability import _generated

FORMATS = ["MODSong", "XMSong", "S3MSong", "ITSong", "MPTMSong", "STMSong", "STXSong", "MTMSong", "Composer669Song",
           "DIGISong", "OKTSong", "SFXSong", "PTMSong", "FARSong", "STPSong", "ULTSong", "IMFSong", "DBMSong",
           "MDLSong", "AMSSong", "MEDSong"]
PRINTED_AFTER_BUILD = {"DBMSong", "MDLSong", "AMSSong"}     # 'Saving <file>... ' once the file is built
SAVING_WITHOUT_TO = {"ITSong", "MPTMSong"} | PRINTED_AFTER_BUILD


class _Named(io.BytesIO):
    name = "target.bin"


@pytest.mark.parametrize("cls_name", FORMATS)
def test_every_save_writes_what_build_file_returns(cls_name: str, monkeypatch, capsys) -> None:
    cls = getattr(nodmod, cls_name)
    song = cls()
    calls: list[str] = []

    def build(self, **options):
        calls.append('build')
        print('<build>', end='')
        return b'BUILT'

    def validate(self):
        calls.append('validate')

    monkeypatch.setattr(cls, '_build_file', build)
    monkeypatch.setattr(cls, 'validate_samples', validate)
    target = _Named()
    song.save(target, True, validate_samples=True)
    assert target.getvalue() == b'BUILT'
    assert calls == ['validate', 'build']
    word = 'Saving' if cls_name in SAVING_WITHOUT_TO else 'Saving to'
    printed = f'{word} target.bin... '
    expected = f'<build>{printed}done.\n' if cls_name in PRINTED_AFTER_BUILD else f'{printed}<build>done.\n'
    assert capsys.readouterr().out == expected
    assert song.to_bytes() == b'BUILT' and calls[-1] == 'build' and 'validate' not in calls[2:]


@pytest.mark.parametrize("cls_name", FORMATS)
def test_every_save_is_the_shared_one_or_delegates_to_it(cls_name: str, monkeypatch) -> None:
    cls = getattr(nodmod, cls_name)
    seen: list[tuple] = []
    template = Song._save

    def spy(self, fname, verbose, validate_samples, **options):
        seen.append((verbose, validate_samples, options))
        return template(self, fname, verbose, validate_samples, **options)

    monkeypatch.setattr(Song, '_save', spy)
    song = _generated(cls)
    data = song.to_bytes()
    assert seen == [(False, False, {'compress': None} if cls_name in ("ITSong", "MPTMSong") else {})]
    assert data == song.to_bytes(validate_samples=True)
    params = inspect.signature(cls.save).parameters
    assert list(params)[:3] == ['self', 'fname', 'verbose']
    assert params['validate_samples'].kind is inspect.Parameter.KEYWORD_ONLY
    assert params['validate_samples'].default is False


@pytest.mark.parametrize("cls", [ITSong, MPTMSong])
def test_it_and_mptm_keep_compress_samples(cls, tmp_path) -> None:
    song = _generated(cls)
    plain, packed = song.to_bytes(), song.to_bytes(compress_samples=True)
    assert packed != plain
    assert song.to_bytes(validate_samples=True, compress_samples=True) == packed
    path = tmp_path / f"song.{song.file_extension}"
    song.save(str(path), False, compress_samples='it214')
    assert path.read_bytes() == song.to_bytes(compress_samples='it214')
    assert inspect.signature(cls.save).parameters['compress_samples'].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(ValueError):
        song.to_bytes(validate_samples=True, compress_samples='zip')


@pytest.mark.parametrize("cls_name", FORMATS)
def test_save_refuses_a_negative_loop_start_in_the_header(cls_name: str) -> None:
    song = _generated(getattr(nodmod, cls_name))
    smp = song.list_samples()[0]
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_FORWARD, -2, 8
    with pytest.raises(ValueError, match=r"(?i)(sample|instrument) (1|'smp').*loop"):
        song.to_bytes()


@pytest.mark.parametrize("cls_name", [
    "MODSong", "XMSong", "S3MSong", "STXSong", "ITSong", "MPTMSong", "PTMSong", "FARSong", "STPSong",
    "ULTSong", "IMFSong", "AMSSong",
])
def test_save_refuses_a_loop_field_too_large_for_the_header(cls_name: str) -> None:
    song = _generated(getattr(nodmod, cls_name))
    smp = song.list_samples()[0]
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_FORWARD, 4, 2**32
    with pytest.raises(ValueError, match=r"(?i)sample 1.*loop"):
        song.to_bytes()


@pytest.mark.parametrize("start, length", [(2 * 0x10000, 4), (0, -1)])
def test_mod_checks_loop_fields_in_words(start, length) -> None:
    song = _generated(nodmod.MODSong)
    smp = song.get_sample(1)
    smp.repeat_point = 2 * 0xFFFF
    assert song.to_bytes()
    smp.repeat_point, smp.repeat_len = start, length
    with pytest.raises(ValueError, match="Sample 1.*loop"):
        song.to_bytes()


@pytest.mark.parametrize("cls", [ITSong, MPTMSong])
def test_save_checks_the_stored_sustain_loop_end_even_when_off(cls) -> None:
    song = _generated(cls)
    idx = song.load_sample_from_raw(bytes(32), 1)
    smp = song.get_sample(idx)
    smp.sustain_loop_start, smp.sustain_loop_len = 0xFFFFFFFF - 4, 4
    assert song.to_bytes()   # both fields fit, even though the loop is past the waveform
    smp.sustain_loop_len += 1
    with pytest.raises(ValueError, match=r"Sample 2.*[Ss]ustain loop"):
        song.to_bytes()


def test_xm_loop_fields_count_bytes_for_16_bit_samples() -> None:
    song = _generated(XMSong)
    song.new_instrument()
    song.load_sample_from_raw(2, bytes(32), 2)
    smp = song.get_sample(2, 1)
    smp.repeat_point = 2**31
    with pytest.raises(ValueError, match="Instrument 2 sample 1.*loop"):
        song.to_bytes()


def _xm_with_bad_loop() -> XMSong:
    song = _generated(XMSong)
    song.new_instrument()
    song.load_sample_from_raw(2, bytes(40), 1)
    smp = song.get_sample(2, 1)
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_FORWARD, 30, 20
    return song


def test_xm_validate_samples_refuses_a_loop_past_the_end(tmp_path) -> None:
    song = _xm_with_bad_loop()
    with pytest.raises(ValueError, match=r"^Instrument 2 sample 1: Loop end 50 exceeds sample length 40\.$"):
        song.validate_samples()
    path = tmp_path / "song.xm"
    with pytest.raises(ValueError, match="Instrument 2 sample 1"):
        song.save(str(path), validate_samples=True)
    assert not path.exists()
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="Instrument 2 sample 1"):
        song.save(buffer, validate_samples=True)
    assert buffer.getvalue() == b''
    song.save(str(path))   # without the check the song saves as before
    assert path.exists()


def test_xm_validate_samples_accepts_good_loops() -> None:
    song = _generated(XMSong)
    smp = song.get_sample(1, 1)
    smp.loop_type, smp.repeat_point, smp.repeat_len = Sample.LOOP_PINGPONG, 0, len(smp.waveform)
    song.validate_samples()
    assert song.to_bytes(validate_samples=True) == song.to_bytes()


@pytest.mark.parametrize("cls", [ITSong, MPTMSong])
@pytest.mark.parametrize("loop, message", [
    (('repeat_point', 'repeat_len', 'loop_type', 20, 20), "Sample 1: Loop 20+20 does not fit the sample (32 frames)."),
    (('repeat_point', 'repeat_len', 'loop_type', 0, 0), "Sample 1: Loop length must be >0 when the loop is on."),
    (('sustain_loop_start', 'sustain_loop_len', 'sustain_loop_type', -1, 4),
     "Sample 1: Sustain loop -1+4 does not fit the sample (32 frames)."),
    (('sustain_loop_start', 'sustain_loop_len', 'sustain_loop_type', 30, 3),
     "Sample 1: Sustain loop 30+3 does not fit the sample (32 frames)."),
])
def test_it_validate_samples_checks_both_loops(cls, loop, message) -> None:
    song = _generated(cls)
    start_field, len_field, type_field, start, length = loop
    smp = song.get_sample(1)
    setattr(smp, start_field, start)
    setattr(smp, len_field, length)
    setattr(smp, type_field, Sample.LOOP_FORWARD)
    with pytest.raises(ValueError) as caught:
        song.validate_samples()
    assert str(caught.value) == message
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="Sample 1"):
        song.save(buffer, validate_samples=True)
    assert buffer.getvalue() == b''
    if start < 0:
        with pytest.raises(ValueError, match=r"Sample 1.*[Ss]ustain loop"):
            song.save(buffer)
        assert buffer.getvalue() == b''
    else:
        song.save(buffer)   # without the check the song saves as before
        assert buffer.getvalue()


@pytest.mark.parametrize("cls", [ITSong, MPTMSong])
def test_it_validate_samples_skips_loops_that_are_off(cls) -> None:
    song = _generated(cls)
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len, smp.loop_type = 99, 5, Sample.LOOP_NONE   # off: not checked
    smp.sustain_loop_start, smp.sustain_loop_len, smp.sustain_loop_type = 0, 32, Sample.LOOP_PINGPONG
    song.validate_samples()
    assert song.to_bytes(validate_samples=True) == song.to_bytes()


def test_it_validate_samples_keeps_pending_samples_pending() -> None:
    song = _generated(ITSong)
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len, smp.loop_type = 0, 16, Sample.LOOP_FORWARD
    loaded = load_song_from_bytes(song.to_bytes(compress_samples=True))
    assert isinstance(loaded, ITSong)
    pending = [s for s in loaded.samples if s.__dict__.get('_pending') is not None]
    loaded.validate_samples()
    assert all(s.__dict__.get('_pending') is not None for s in pending)


def test_xm_channel_warning_names_the_callers_line(recwarn) -> None:
    song = _generated(XMSong)
    song.set_n_channels(34)
    song.to_bytes()
    song.save(io.BytesIO())
    found = [w for w in recwarn if "FastTracker 2 plays only" in str(w.message)]
    assert len(found) == 2 and all(w.filename == __file__ for w in found)
