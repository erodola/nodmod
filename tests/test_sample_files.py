"""Standalone sample and instrument files (#236): 8SVX in every format, .its / .iti in IT and MPTM, .xi in XM."""
from __future__ import annotations

import array
import io
import struct
import warnings

import pytest

import nodmod
from nodmod import (DBMSong, ITSong, MEDSong, MODSong, MPTMSong, S3MSong, XMSong)
from nodmod import _iff8svx, _wav
from nodmod.types import Sample

PCM = array.array('b', [((i * 7) % 200) - 100 for i in range(1000)])


def svx(pcm=PCM, rate=8363, name='Bass drum', volume=0x8000, loop=(200, 300)) -> bytes:
    return _iff8svx.write(pcm, rate, name, volume, *loop)


def raw_svx(vhdr: bytes, body: bytes, extra: bytes = b'') -> bytes:
    def chunk(cid, payload):
        return cid + struct.pack('>I', len(payload)) + payload + (b'\x00' if len(payload) & 1 else b'')
    form = b'8SVX' + chunk(b'VHDR', vhdr) + extra + chunk(b'BODY', body)
    return b'FORM' + struct.pack('>I', len(form)) + form


def vhdr(one_shot, repeat, rate=8363, octaves=1, compression=0, volume=0x10000) -> bytes:
    return struct.pack('>IIIHBBI', one_shot, repeat, 0, rate, octaves, compression, volume)


class _Unseekable(io.BytesIO):
    def seekable(self):
        return False

    def seek(self, *args):
        raise io.UnsupportedOperation("seek")


# ---- every format: (new song, load a sample file, the sample, save a sample) ----------------------------

def _mod_like(cls):
    def load(song, src, **kw):
        return (song.load_sample(src, **kw)[0],)
    return cls, load


def _flat(cls):
    def load(song, src, **kw):
        return (song.load_sample(src, **kw),)
    return cls, load


def _nested(cls):
    def load(song, src, **kw):
        inst = song.new_instrument('i') if not song.instruments else 1
        return (inst, song.load_sample(inst, src, **kw))
    return cls, load


def _xm():
    def load(song, src, **kw):
        inst = song.new_instrument('i') if not song.instruments else 1
        return (inst, song.load_sample(inst, src))
    return XMSong, load


FORMATS = {
    'MOD': _mod_like(nodmod.MODSong), 'MTM': _mod_like(nodmod.MTMSong), 'DIGI': _mod_like(nodmod.DIGISong),
    'OKT': _mod_like(nodmod.OKTSong), 'SFX': _mod_like(nodmod.SFXSong), 'STP': _mod_like(nodmod.STPSong),
    'MED': _mod_like(MEDSong),
    'S3M': _flat(S3MSong), 'STM': _flat(nodmod.STMSong), 'STX': _flat(nodmod.STXSong),
    '669': _flat(nodmod.Composer669Song), 'PTM': _flat(nodmod.PTMSong), 'FAR': _flat(nodmod.FARSong),
    'ULT': _flat(nodmod.ULTSong), 'IT': _flat(ITSong), 'MPTM': _flat(MPTMSong), 'DBM': _flat(DBMSong),
    'XM': _xm(), 'AMS': _nested(nodmod.AMSSong), 'IMF': _nested(nodmod.IMFSong), 'MDL': _nested(nodmod.MDLSong),
}
VOLUME_MAX = {'AMS': 127, 'MDL': 255, 'ULT': 255, '669': None}


def _save(song, addr, target, **kw):
    if isinstance(song, MODSong):
        return song.save_sample(addr[0], target, None, **kw) if isinstance(song, MEDSong) else \
            song.save_sample(addr[0], target, **kw)
    return song.save_sample(*addr, target, **kw)


@pytest.mark.parametrize('fmt', sorted(FORMATS))
def test_every_format_loads_and_saves_8svx(fmt):
    cls, load = FORMATS[fmt]
    song = cls()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        addr = load(song, io.BytesIO(svx(rate=8363)))
    smp = song.get_sample(*addr)
    n = len(smp.waveform)
    assert n > 0
    # the loop moves with the audio when the format resamples it (MOD family: to the rate C-5 plays)
    ratio = n / len(PCM)
    assert abs(smp.repeat_point - 200 * ratio) <= 1 and abs(smp.repeat_len - 300 * ratio) <= 1
    vmax = VOLUME_MAX.get(fmt, 64)
    if vmax is not None:
        assert smp.volume == round(vmax / 2) or (fmt == 'FAR' and smp.volume == 32)
    assert (song.get_instrument(addr[0]).name if fmt == 'DBM' else smp.name).startswith('Bass')
    out = io.BytesIO()
    _save(song, addr, out, file_format='8svx')
    back = _iff8svx.read(out.getvalue())
    assert back.frames == n and back.loop_length > 0
    assert back.name.startswith('Bass')


@pytest.mark.parametrize('fmt', sorted(FORMATS))
def test_every_format_refuses_its_and_16bit_8svx(fmt):
    cls, load = FORMATS[fmt]
    song = cls()
    pcm16 = array.array('h', [v * 256 for v in PCM])
    buf = io.BytesIO()
    _wav.write_wav(buf, _wav.WavAudio(list(pcm16), 2, 1, 8363))
    addr = load(song, io.BytesIO(buf.getvalue()))
    allowed_its = fmt in ('IT', 'MPTM')
    if not allowed_its:
        with pytest.raises(ValueError, match="'wav', '8svx'"):
            _save(song, addr, io.BytesIO(), file_format='its')
    if song.get_sample(*addr).waveform.itemsize == 2:
        with pytest.raises(ValueError, match='8-bit'):
            _save(song, addr, io.BytesIO(), file_format='8svx')
    with pytest.raises(ValueError):
        _save(song, addr, io.BytesIO(), file_format='xi')


# ---- 8SVX details ----------------------------------------------------------------------------------------

def test_8svx_loads_name_volume_loop_and_rate_in_representative_formats():
    data = svx(rate=22050, volume=0x10000 * 3 // 4)
    s3m = S3MSong()
    smp = s3m.get_sample(s3m.load_sample(io.BytesIO(data)))
    assert (smp.c2spd, smp.volume, smp.name, smp.repeat_point, smp.repeat_len) == (22050, 48, 'Bass drum', 200, 300)
    assert list(smp.waveform) == list(PCM)
    it = ITSong()
    smp = it.get_sample(it.load_sample(io.BytesIO(data)))
    assert (smp.c5speed, smp.volume, smp.name, smp.loop_type) == (22050, 48, 'Bass drum', Sample.LOOP_FORWARD)
    assert (smp.repeat_point, smp.repeat_len) == (200, 300)
    xm = XMSong()
    xm.new_instrument()
    smp = xm.get_sample(1, xm.load_sample(1, io.BytesIO(data)))
    assert xm.get_sample_rate(1, 1) == pytest.approx(22050, rel=0.01)
    assert (smp.volume, smp.name, smp.loop_type, smp.repeat_point, smp.repeat_len) == (48, 'Bass drum', 1, 200, 300)
    mod = MODSong()
    idx, smp = mod.load_sample(io.BytesIO(svx(rate=mod._C5_RATE)))
    assert (smp.volume, smp.name, smp.repeat_point, smp.repeat_len) == (32, 'Bass drum', 200, 300)
    assert list(smp.waveform) == list(PCM)
    med = MEDSong()
    idx, smp = med.load_sample(io.BytesIO(svx(rate=8287)))
    assert (smp.volume, smp.name, smp.repeat_point, smp.repeat_len) == (32, 'Bass drum', 200, 300)


@pytest.mark.parametrize('fmt', ['MOD', 'S3M', 'XM', 'IT', 'MED'])
def test_8svx_saves_name_volume_loop_and_rate(fmt):
    cls, load = FORMATS[fmt]
    song = cls()
    rate = 8287 if fmt in ('MOD', 'MED') else 16000
    addr = load(song, io.BytesIO(svx(rate=rate, volume=0x10000, loop=(0, 0), name='')))
    smp = song.get_sample(*addr)
    smp.name = 'Snare'
    smp.volume = 16
    smp.repeat_point, smp.repeat_len = 100, 400
    if hasattr(smp, 'loop_type'):
        smp.loop_type = Sample.LOOP_FORWARD
    out = io.BytesIO()
    _save(song, addr, out, file_format='8svx')
    back = _iff8svx.read(out.getvalue())
    assert (back.name, back.volume, back.loop_start, back.loop_length) == ('Snare', 0x4000, 100, 400)
    assert abs(back.rate - rate) <= rate * 0.01
    assert list(back.channels[0]) == list(smp.waveform)


def test_8svx_file_is_byte_faithful_through_it_and_s3m():
    data = svx(rate=12345, volume=0x10000, loop=(10, 990))
    for song in (ITSong(), S3MSong()):
        idx = song.load_sample(io.BytesIO(data))
        out = io.BytesIO()
        song.save_sample(idx, out, file_format='8svx')
        assert out.getvalue() == data


def test_8svx_no_loop_and_name_argument():
    data = svx(loop=(0, 0))
    song = ITSong()
    smp = song.get_sample(song.load_sample(io.BytesIO(data), name='Mine'))
    assert smp.name == 'Mine' and smp.loop_type == Sample.LOOP_NONE


def test_8svx_fibonacci_delta_is_decoded():
    # pad, first value 10, then codes: +1 (9), -1 (7) / +21 (15), -34 (0)
    body = bytes([0, 10, 0x97, 0xF0])
    data = raw_svx(vhdr(4, 0, compression=1), body)
    got = _iff8svx.read(data).channels[0]
    assert list(got) == [11, 10, 31, -3]
    song = ITSong()
    assert list(song.get_sample(song.load_sample(io.BytesIO(data))).waveform) == [11, 10, 31, -3]


def test_8svx_other_compression_is_not_implemented():
    with pytest.raises(NotImplementedError):
        S3MSong().load_sample(io.BytesIO(raw_svx(vhdr(4, 0, compression=2), b'\x00' * 4)))


def test_8svx_multi_octave_loads_the_first_octave_with_a_warning():
    body = bytes(range(10)) + bytes(20)          # octave 1: 4 + 6 frames; octave 2 twice as long
    data = raw_svx(vhdr(4, 6, octaves=2), body)
    song = ITSong()
    with pytest.warns(UserWarning, match='octaves'):
        idx = song.load_sample(io.BytesIO(data))
    smp = song.get_sample(idx)
    assert list(smp.waveform) == list(range(10))
    assert (smp.repeat_point, smp.repeat_len) == (4, 6)


def test_8svx_stereo_keeps_both_channels_where_the_format_takes_stereo():
    chan = b'CHAN' + struct.pack('>I', 4) + struct.pack('>I', 6)
    data = raw_svx(vhdr(4, 0), bytes([1, 2, 3, 4]) + bytes([0xFF, 0xFE, 0xFD, 0xFC]), chan)
    it = ITSong()
    smp = it.get_sample(it.load_sample(io.BytesIO(data)))
    assert smp.is_stereo and list(smp.waveform) == [1, 2, 3, 4] and list(smp.waveform_right) == [-1, -2, -3, -4]
    s3m = S3MSong()
    assert s3m.get_sample(s3m.load_sample(io.BytesIO(data))).is_stereo
    mod = MODSong()
    with pytest.warns(UserWarning, match='left channel'):
        _, smp = mod.load_sample(io.BytesIO(data))
    assert len(smp.waveform) > 0
    stereo_it = io.BytesIO()
    with pytest.raises(ValueError, match='mono'):
        it.save_sample(1, stereo_it, file_format='8svx')


@pytest.mark.parametrize('cut', range(0, 80))
def test_8svx_truncated_raises_value_error(cut):
    data = svx(pcm=PCM[:30])
    if cut >= len(data):
        return
    with pytest.raises(ValueError):
        ITSong().load_sample(io.BytesIO(data[:cut]))


def test_8svx_malformed():
    with pytest.raises(ValueError, match='VHDR'):
        _iff8svx.read(b'FORM\x00\x00\x00\x0c8SVXBODY\x00\x00\x00\x00')
    with pytest.raises(ValueError, match='BODY'):
        _iff8svx.read(b'FORM\x00\x00\x00\x1c8SVX' + b'VHDR' + struct.pack('>I', 20) + vhdr(0, 0))
    with pytest.raises(ValueError, match='Hz'):
        _iff8svx.read(raw_svx(vhdr(1, 0, rate=0), b'\x00'))
    with pytest.raises(ValueError, match='65535'):
        _iff8svx.write(PCM, 70000)
    data = raw_svx(vhdr(1, 0), b'\x00\x01')
    body_size_at = data.index(b'BODY') + 4
    with pytest.raises(ValueError, match='claims'):     # a chunk claiming 4 GiB: refused, nothing allocated
        _iff8svx.read(data[:body_size_at] + struct.pack('>I', 0xFFFFFFF0) + data[body_size_at + 4:])


# ---- choosing the type ----------------------------------------------------------------------------------

@pytest.mark.parametrize('ext,kind', [('.wav', 'wav'), ('.WAV', 'wav'), ('.iff', '8svx'), ('.8SVX', '8svx'),
                                      ('.svx', '8svx'), ('.its', 'its'), ('.ItS', 'its'), ('.raw', 'wav'), ('', 'wav')])
def test_extension_inference(tmp_path, ext, kind):
    song = ITSong()
    song.load_sample(io.BytesIO(svx()))
    path = tmp_path / f"out{ext}"
    song.save_sample(1, str(path))
    head = path.read_bytes()[:12]
    assert {'wav': b'RIFF', '8svx': b'FORM', 'its': b'IMPS'}[kind] == head[:4]
    # a file object with that name too
    named = tmp_path / f"named{ext}"
    with open(named, 'wb') as handle:
        song.save_sample(1, handle)
    assert named.read_bytes() == path.read_bytes()


def test_in_memory_targets_fall_back_to_wav():
    song = S3MSong()
    song.load_sample(io.BytesIO(svx()))
    buf = io.BytesIO()
    song.save_sample(1, buf)
    assert buf.getvalue()[:4] == b'RIFF'
    explicit = io.BytesIO()
    song.save_sample(1, explicit, file_format='wav')
    assert explicit.getvalue() == buf.getvalue()
    xm = XMSong()
    xm.new_instrument()
    xm.load_sample(1, io.BytesIO(svx()))
    out = io.BytesIO()
    xm.save_instrument(1, out)            # an instrument's own type
    assert out.getvalue().startswith(b'Extended Instrument: ')


def test_impossible_types_raise_value_error(tmp_path):
    s3m = S3MSong()
    s3m.load_sample(io.BytesIO(svx()))
    with pytest.raises(ValueError, match="'its'"):
        s3m.save_sample(1, io.BytesIO(), file_format='its')
    with pytest.raises(ValueError):
        s3m.save_sample(1, io.BytesIO(), file_format='mp3')
    xm = XMSong()
    xm.new_instrument()
    xm.load_sample(1, io.BytesIO(svx()))
    with pytest.raises(ValueError, match="'xi'"):
        xm.save_instrument(1, io.BytesIO(), file_format='iti')
    with pytest.raises(ValueError):
        xm.save_sample(1, 1, io.BytesIO(), file_format='xi')
    it = ITSong()
    it.load_sample(io.BytesIO(svx()))
    it.new_instrument('x', 1)
    with pytest.raises(ValueError, match="'iti'"):
        it.save_instrument(1, io.BytesIO(), file_format='xi')
    it.save_instrument(1, str(tmp_path / 'x.xi'))        # an extension it cannot write: its own type
    assert (tmp_path / 'x.xi').read_bytes()[:4] == b'IMPI'
    with pytest.raises(TypeError):
        it.save_sample(1, io.BytesIO(), file_format=3)    # type: ignore[arg-type]


def test_wav_saves_are_unchanged():
    """``save_sample`` with no ``file_format`` writes the WAV it wrote before (#236)."""
    mod = MODSong()
    mod.load_sample(io.BytesIO(svx(rate=8287)))
    smp = mod.get_sample(1)
    expected = io.BytesIO()
    _wav.write_wav(expected, _wav.WavAudio(list(smp.waveform), 1, 1, mod._get_effective_sample_rate(smp, 'C-5')))
    got = io.BytesIO()
    mod.save_sample(1, got)
    assert got.getvalue() == expected.getvalue()
    it = ITSong()
    it.load_sample(io.BytesIO(svx(rate=12000)))
    expected = io.BytesIO()
    _wav.write_wav(expected, _wav.WavAudio(list(it.get_sample(1).waveform), 1, 1, 12000))
    got = io.BytesIO()
    it.save_sample(1, got)
    assert got.getvalue() == expected.getvalue()


def test_wav_load_is_unchanged_and_reads_unseekable_streams():
    buf = io.BytesIO()
    _wav.write_wav(buf, _wav.WavAudio(list(PCM), 1, 1, 11025))
    for song in (ITSong(), MPTMSong()):
        stream = _Unseekable(buf.getvalue())
        stream.name = 'kick.wav'
        smp = song.get_sample(song.load_sample(stream))
        assert (smp.name, smp.c5speed, list(smp.waveform)) == ('kick', 11025, list(PCM))


# ---- .its ---------------------------------------------------------------------------------------------------

def _rich_it_sample(song, stereo=False, sixteen=False):
    typecode = 'h' if sixteen else 'b'
    scale = 256 if sixteen else 1
    idx = song.load_sample_from_raw(array.array(typecode, [v * scale for v in PCM]).tobytes(),
                                    2 if sixteen else 1, 22050, 'rich')
    smp = song.get_sample(idx)
    if stereo:
        smp.is_stereo = True
        smp.waveform_right = array.array(typecode, [-v * scale for v in PCM])
    song.set_sample_loop(idx, 10, 500, 'pingpong')
    song.set_sample_sustain_loop(idx, 20, 100, 'forward')
    song.set_sample_vibrato(idx, 'square', 3, 4, 5)
    song.set_sample_panning(idx, 40)
    song.set_sample_global_volume(idx, 50)
    song.set_sample_volume(idx, 33)
    smp.filename = 'rich.raw'
    return idx


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('stereo,sixteen', [(False, False), (True, True), (False, True)])
def test_its_round_trip(tmp_path, cls, stereo, sixteen):
    src = cls()
    idx = _rich_it_sample(src, stereo, sixteen)
    path = tmp_path / 'rich.its'
    src.save_sample(idx, str(path))
    data = path.read_bytes()
    assert data[:4] == b'IMPS' and len(data) == 80 + len(PCM) * (2 if stereo else 1) * (2 if sixteen else 1)
    a, b = cls(), cls()
    a.copy_sample_from(src, idx)
    b.load_sample(str(path))
    assert a.diff(b) == []
    out = io.BytesIO()
    b.save_sample(1, out, file_format='its')
    assert out.getvalue() == data


def test_its_compressed_sample_loads():
    src = ITSong()
    idx = _rich_it_sample(src, sixteen=True)
    smp = src.get_sample(idx)
    blob, codec = ITSong._encode_sample_blob(smp, 'it215')
    data = src._encode_sample_header(smp, 80, codec) + blob
    song = ITSong()
    got = song.get_sample(song.load_sample(io.BytesIO(data)))
    assert list(got.waveform) == list(smp.waveform) and got.was_compressed


@pytest.mark.parametrize('cut', [0, 3, 4, 40, 79, 80, 81, 500, 1079])
def test_its_truncated_raises_value_error(cut):
    src = ITSong()
    _rich_it_sample(src)
    out = io.BytesIO()
    src.save_sample(1, out, file_format='its')
    with pytest.raises(ValueError):
        ITSong().load_sample(io.BytesIO(out.getvalue()[:cut]))


def test_its_unseekable_stream():
    src = ITSong()
    _rich_it_sample(src)
    out = io.BytesIO()
    src.save_sample(1, out, file_format='its')
    song = ITSong()
    song.load_sample(_Unseekable(out.getvalue()))
    assert song.get_sample(1).name == 'rich'


# ---- .iti --------------------------------------------------------------------------------------------------

def _it_instrument_song(cls=ITSong):
    song = cls()
    song.new_sample('unused')                   # the instrument's samples are not the first ones
    a = _rich_it_sample(song)
    b = _rich_it_sample(song, sixteen=True)
    inst = song.new_instrument('lead', a)
    song.set_sample_map_range(inst, b, 'C-6', 'B-9')
    song.set_volume_envelope(inst, [(0, 64), (10, 32), (20, 0)], sustain=(1, 1), loop=(0, 2))
    song.set_panning_envelope(inst, [(0, -10), (5, 10)])
    song.set_instrument_new_note_action(inst, 'fade')
    song.set_instrument_fadeout(inst, 256)
    song.set_instrument_filter(inst, 100, 20)
    return song, inst


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_iti_round_trip(tmp_path, cls):
    src, inst = _it_instrument_song(cls)
    path = tmp_path / 'lead.ITI'
    src.save_instrument(inst, str(path))
    data = path.read_bytes()
    assert data[:4] == b'IMPI' and data[0x1E] == 2
    a, b = cls(), cls()
    a.copy_instrument_from(src, inst)
    assert b.load_instrument(str(path)) == 1
    assert a.diff(b) == []
    # into a song with samples already: the note map follows the new sample numbers
    c, _ = _it_instrument_song(cls)
    n = len(c.samples)
    new = c.load_instrument(io.BytesIO(data))
    assert {s for _, s in c.get_instrument(new).keyboard} == {n + 1, n + 2}
    out = io.BytesIO()
    b.save_instrument(1, out)
    assert out.getvalue() == data


@pytest.mark.parametrize('cut', [0, 3, 100, 553, 554, 600, 714, 800, 1500])
def test_iti_truncated_raises_value_error(cut):
    src, inst = _it_instrument_song()
    out = io.BytesIO()
    src.save_instrument(inst, out)
    with pytest.raises(ValueError):
        ITSong().load_instrument(io.BytesIO(out.getvalue()[:cut]))


def test_iti_not_an_instrument():
    with pytest.raises(ValueError, match=r'^The \.iti data is not an \.iti instrument file'):
        ITSong().load_instrument(io.BytesIO(b'IMPS' + bytes(600)))
    with pytest.raises(ValueError, match=r'^The \.xi data is not'):
        XMSong().load_instrument(io.BytesIO(bytes(600)))


# ---- .xi ---------------------------------------------------------------------------------------------------

def _xm_instrument_song():
    song = XMSong()
    song.new_instrument('decoy')
    inst = song.new_instrument('pad')
    song.load_sample(inst, io.BytesIO(svx(rate=22050)))
    wav16 = io.BytesIO()
    _wav.write_wav(wav16, _wav.WavAudio([v * 256 for v in PCM], 2, 1, 44100))
    second = song.load_sample(inst, io.BytesIO(wav16.getvalue()))
    song.set_sample_loop(inst, second, 50, 100, 'pingpong')
    song.set_sample_panning(inst, second, 200)
    song.set_sample_finetune(inst, second, -20)
    song.set_sample_map_range(inst, second, 'C-6', 'B-8')
    song.set_volume_envelope(inst, [(0, 64), (16, 20), (40, 0)], sustain=1, loop=(0, 1))
    song.set_panning_envelope(inst, [(0, 0), (10, 64)])
    song.set_instrument_vibrato(inst, 1, 2, 3, 4)
    song.set_instrument_fadeout(inst, 512)
    return song, inst


def test_xi_round_trip(tmp_path):
    src, inst = _xm_instrument_song()
    path = tmp_path / 'pad.xi'
    src.save_instrument(inst, str(path))
    data = path.read_bytes()
    assert data.startswith(b'Extended Instrument: pad') and data[0x2B] == 0x1A
    a, b = XMSong(), XMSong()
    a.copy_instrument_from(src, inst)
    assert b.load_instrument(str(path)) == 1
    assert a.diff(b) == []
    out = io.BytesIO()
    b.save_instrument(1, out, file_format='xi')
    assert out.getvalue() == data


@pytest.mark.parametrize('cut', [0, 10, 21, 297, 298, 330, 377, 378, 1000, 1377])
def test_xi_truncated_raises_value_error(cut):
    src, inst = _xm_instrument_song()
    out = io.BytesIO()
    src.save_instrument(inst, out)
    with pytest.raises(ValueError):
        XMSong().load_instrument(io.BytesIO(out.getvalue()[:cut]))


def test_xi_other_version_and_too_many_samples():
    src, inst = _xm_instrument_song()
    out = io.BytesIO()
    src.save_instrument(inst, out)
    data = bytearray(out.getvalue())
    old = bytes(data[:64]) + b'\x01\x01' + bytes(data[66:])
    with pytest.raises(NotImplementedError):
        XMSong().load_instrument(io.BytesIO(old))
    data[296:298] = (60000).to_bytes(2, 'little')
    with pytest.raises(ValueError, match='at most 16'):
        XMSong().load_instrument(io.BytesIO(bytes(data)))


# ---- audit follow-ups ---------------------------------------------------------------------------------------

def _wav_bytes(samples, width, channels, rate):
    buf = io.BytesIO()
    _wav.write_wav(buf, _wav.WavAudio(list(samples), width, channels, rate))
    return buf.getvalue()


def test_inferred_types_the_format_or_sample_cannot_take_write_a_wav(tmp_path):
    """Calls without ``file_format`` write the WAV they wrote before #236; only an explicit type raises."""
    mod = MODSong()
    mod.load_sample(io.BytesIO(svx(rate=8287)))
    mod.save_sample(1, str(tmp_path / 'x.its'))
    plain = io.BytesIO()
    mod.save_sample(1, plain)
    assert (tmp_path / 'x.its').read_bytes() == plain.getvalue()
    s3m = S3MSong()
    s3m.load_sample(io.BytesIO(svx()))
    s3m.save_sample(1, str(tmp_path / 'y.its'))
    assert (tmp_path / 'y.its').read_bytes()[:4] == b'RIFF'
    it = ITSong()
    it.load_sample(io.BytesIO(_wav_bytes([v * 256 for v in PCM], 2, 1, 8363)))              # 16-bit
    it.load_sample(io.BytesIO(_wav_bytes([v for v in PCM for _ in (0, 1)], 1, 2, 8363)))  # stereo
    it.load_sample(io.BytesIO(svx(rate=8363)))
    it.set_sample_rate(3, 96000)                                                             # past 8SVX's rates
    for idx in (1, 2, 3):
        for ext in ('.8svx', '.IFF', '.svx'):
            path = tmp_path / f"s{idx}{ext}"
            it.save_sample(idx, str(path))
            expected = io.BytesIO()
            it.save_sample(idx, expected)
            assert path.read_bytes() == expected.getvalue()
        with pytest.raises(ValueError):
            it.save_sample(idx, io.BytesIO(), file_format='8svx')
    med = MEDSong()
    med.load_sample_from_raw([0.1, -0.2] * 50)
    med.get_sample(1).is_stereo = True
    med.get_sample(1).waveform_right = array.array('b', med.get_sample(1).waveform)
    med.save_sample(1, str(tmp_path / 'm.svx'))
    assert (tmp_path / 'm.svx').read_bytes()[:4] == b'RIFF'
    with pytest.raises(ValueError):
        mod.save_sample(1, io.BytesIO(), file_format='its')


@pytest.mark.parametrize('cls', [MODSong, nodmod.MTMSong, nodmod.Composer669Song, nodmod.FARSong])
@pytest.mark.parametrize('kind', ['wav', '8svx'])
def test_tiny_rates_are_refused_before_resampling(cls, kind):
    import tracemalloc
    data = _iff8svx.write([0] * 2000, 1) if kind == '8svx' else _wav_bytes([0] * 2000, 1, 1, 1)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError):
            cls().load_sample(io.BytesIO(data))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000


def test_odd_8svx_loop_survives_a_mod_save():
    data = _iff8svx.write([((i * 7) % 256) - 128 for i in range(4001)], 8287, 'Name', 0x8000, 1001, 1999)
    for cls in (MODSong, nodmod.OKTSong):
        song = cls()
        idx, smp = song.load_sample(io.BytesIO(data))
        assert smp.repeat_point % 2 == 0 and smp.repeat_len % 2 == 0
        assert smp.repeat_point + smp.repeat_len == 3000
        again = cls()
        again.load(io.BytesIO(song.to_bytes()))
        back = again.get_sample(idx)
        assert (back.repeat_point, back.repeat_len) == (smp.repeat_point, smp.repeat_len)


# ---- v1.3.0 follow-ups (#321, #323, #324) -------------------------------------------------------------------

def _opl_its(patch=bytes(range(1, 13)), name='fm') -> bytes:
    song = ITSong()
    idx = song.new_sample(name)
    song.get_sample(idx).opl_patch = patch
    out = io.BytesIO()
    song.save_sample(idx, out, file_format='its')
    return out.getvalue()


def _aliased_iti(sample: nodmod.types.ITSample, codec=None, blob: bytes | None = None, n=255) -> bytes:
    """An .iti whose ``n`` sample headers all point to one stored sample."""
    song = ITSong()
    if blob is None:
        blob = song._encode_sample_data(sample)
    inst = nodmod.types.ITInstrument()
    inst.keyboard = [(note, 1) for note in range(120)]
    inst._num_samples = n
    ptr = 554 + 80 * n
    header = song._encode_sample_header(sample, ptr, codec) if codec else song._encode_sample_header(sample, ptr)
    return song._encode_instrument(inst) + header * n + blob


def _peak(fn):
    import tracemalloc
    tracemalloc.start()
    try:
        fn()
    finally:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return peak


@pytest.mark.parametrize('compressed', [False, True])
def test_iti_aliased_data_offsets_are_charged(compressed):
    """#323: 255 sample headers naming one stored sample are charged as in a module load, and refused."""
    smp = nodmod.types.ITSample()
    if compressed:
        smp.waveform = array.array('b', bytes(400_000))
        blob, codec = ITSong._encode_sample_blob(smp, 'it215')
        data = _aliased_iti(smp, codec, blob)
        assert len(data) < 100_000
    else:
        smp.waveform = array.array('b', [(i % 200) - 100 for i in range(500_000)])
        data = _aliased_iti(smp)

    def load():
        song = ITSong()
        with pytest.raises(NotImplementedError, match='read the same stored data again'):
            song.load_instrument(io.BytesIO(data))
        assert song.samples == [] and song.instruments == []
    assert _peak(load) < 12_000_000


def test_iti_a_few_aliased_samples_still_load():
    smp = nodmod.types.ITSample()
    smp.waveform = array.array('b', range(-100, 100))
    song = ITSong()
    song.load_instrument(io.BytesIO(_aliased_iti(smp, n=3)))
    assert [list(s.waveform) for s in song.samples] == [list(range(-100, 100))] * 3


def _set_ptr(data: bytes, at: int, ptr: int) -> bytes:
    out = bytearray(data)
    struct.pack_into('<I', out, at + 0x48, ptr)
    return bytes(out)


@pytest.mark.parametrize('ptr', [0, 4, 79])
def test_its_data_offset_inside_the_header_is_refused(ptr):
    src = ITSong()
    _rich_it_sample(src)
    out = io.BytesIO()
    src.save_sample(1, out, file_format='its')
    with pytest.raises(ValueError, match='inside the headers'):
        ITSong().load_sample(io.BytesIO(_set_ptr(out.getvalue(), 0, ptr)))


@pytest.mark.parametrize('ptr', [0, 100, 554 + 80])
def test_iti_data_offset_inside_the_headers_is_refused(ptr):
    src, inst = _it_instrument_song()
    out = io.BytesIO()
    src.save_instrument(inst, out)
    song = ITSong()
    with pytest.raises(ValueError, match='inside the headers'):
        song.load_instrument(io.BytesIO(_set_ptr(out.getvalue(), 554, ptr)))
    assert song.samples == []


@pytest.mark.parametrize('how', ['cut', 'far'])
def test_its_truncated_opl_patch_is_refused_and_a_module_warns(tmp_path, how):
    data = _opl_its()
    bad = data[:-5] if how == 'cut' else _set_ptr(data, 0, 999_999)
    with pytest.raises(ValueError, match='OPL patch is truncated'):
        ITSong().load_sample(io.BytesIO(bad))
    ITSong().load_sample(io.BytesIO(data))            # the whole patch loads
    from tests.test_it_load import build_it, sample_header, write
    module = build_it(samples=[(sample_header(cvt=0x40, length=12, name=b'fm'), bytes(range(1, 8)))])
    module = module[:module.index(bytes(range(1, 8))) + 7]        # the file ends inside the patch
    song = nodmod.load_song(write(tmp_path, module), verbose=False)
    assert song.samples[0].opl_patch == bytes(range(1, 8)) + bytes(5)
    assert any('OPL patch is truncated' in w for w in song.load_warnings)


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('as_stream', [False, True])
def test_replace_sample_with_an_opl_its_file_keeps_the_patch(tmp_path, cls, as_stream):
    patch = bytes(range(1, 13))
    path = tmp_path / 'fm.its'
    path.write_bytes(_opl_its(patch))
    song = cls()
    idx = _rich_it_sample(song)
    song.replace_sample(idx, io.BytesIO(path.read_bytes()) if as_stream else str(path))
    smp = song.get_sample(idx)
    assert smp.opl_patch == patch and len(smp.waveform) == 0 and smp.name == 'rich'
    # PCM files still replace the audio (and clear a patch)
    wav = tmp_path / 'a.wav'
    _wav.write_wav(str(wav), _wav.WavAudio(list(PCM), 1, 1, 11025))
    song.replace_sample(idx, io.BytesIO(wav.read_bytes()) if as_stream else str(wav))
    smp = song.get_sample(idx)
    assert smp.opl_patch is None and list(smp.waveform) == list(PCM) and smp.c5speed == 11025


def _iti_bytes(n_samples=2):
    src, inst = _it_instrument_song()
    out = io.BytesIO()
    src.save_instrument(inst, out)
    assert out.getvalue()[0x1E] == n_samples
    return out.getvalue()


def test_load_instrument_into_a_sample_mode_song_with_notes():
    """#324: instrument mode comes first, so only the song's own samples get 1:1 instruments."""
    song = ITSong()
    song.load_sample_from_raw(bytes(range(10)), 1)
    song.set_note(0, 0, 0, 1, 'C-5')
    assert not song.uses_instruments
    idx = song.load_instrument(io.BytesIO(_iti_bytes()))
    assert idx == 2 and len(song.instruments) == 2 and len(song.samples) == 3
    assert {s for _, s in song.instruments[0].keyboard} == {1}
    assert {s for _, s in song.instruments[1].keyboard} == {2, 3}
    song.to_bytes()


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_load_instrument_past_255_samples_leaves_the_song_unchanged(cls):
    song = cls()
    for _ in range(254):
        song.new_sample()
    before = song.to_bytes()
    with pytest.raises(ValueError, match='1-255'):
        song.load_instrument(io.BytesIO(_iti_bytes()))
    assert len(song.samples) == 254 and not song.uses_instruments and song.instruments == []
    assert song.to_bytes() == before


def test_mptm_load_instrument_past_the_instrument_limit_leaves_the_song_unchanged():
    song = MPTMSong()
    song.load_sample_from_raw(bytes(range(10)), 1)
    for _ in range(MPTMSong.MAX_INSTRUMENTS):
        song.instruments.append(nodmod.types.ITInstrument())
    song.set_instrument_mode(True)
    with pytest.raises(ValueError, match='at most'):
        song.load_instrument(io.BytesIO(_iti_bytes()))
    assert len(song.samples) == 1 and len(song.instruments) == MPTMSong.MAX_INSTRUMENTS


def test_load_instrument_in_sample_mode_rolls_back_the_mode_switch(monkeypatch):
    song = ITSong()
    song.load_sample_from_raw(bytes(range(10)), 1)
    song.set_note(0, 0, 0, 1, 'C-5')
    data = _iti_bytes()

    def fail(self, inst):
        raise ValueError('no room')
    monkeypatch.setattr(ITSong, 'add_instrument', fail)
    with pytest.raises(ValueError, match='no room'):
        song.load_instrument(io.BytesIO(data))
    assert not song.uses_instruments and song.instruments == [] and len(song.samples) == 1


class _ForwardOnly(io.BytesIO):
    """A stream that says it can seek, but fails going back (as gzip over a pipe on Python 3.10)."""

    def seek(self, pos, whence=0):
        if whence == 0 and pos < self.tell():
            raise OSError("cannot seek back")
        return super().seek(pos, whence)


def _sample_payload(kind):
    if kind == 'its':
        src = ITSong()
        _rich_it_sample(src)
        out = io.BytesIO()
        src.save_sample(1, out, file_format='its')
        payload = out.getvalue()
    elif kind == '8svx':
        payload = svx()
    else:
        payload = _wav_bytes(list(PCM), 1, 1, 8363)
    return payload


@pytest.mark.parametrize('kind', ['wav', '8svx', 'its'])
@pytest.mark.parametrize('how', ['gzip', 'forward-only'])
def test_sample_files_load_from_streams_that_cannot_seek_back(kind, how):
    """#324: the first bytes, read to tell the file type, are not lost."""
    import gzip
    payload = _sample_payload(kind)
    if how == 'gzip':
        stream = gzip.GzipFile(fileobj=_Unseekable(gzip.compress(payload)), mode='rb')
    else:
        stream = _ForwardOnly(payload)
    assert stream.seekable()
    song = ITSong()
    smp = song.get_sample(song.load_sample(stream))
    assert list(smp.waveform)[:len(PCM)] == list(PCM)[:len(smp.waveform)] and len(smp.waveform) == len(PCM)


def _envelope_xi(n_points=255) -> bytes:
    src, inst = _xm_instrument_song()
    out = io.BytesIO()
    src.save_instrument(inst, out)
    data = bytearray(out.getvalue())
    data[66 + 192] = data[66 + 193] = n_points
    return bytes(data)


def test_xi_envelope_point_counts_are_bounded_to_12():
    data = _envelope_xi()
    song = XMSong()
    song.load_instrument(io.BytesIO(data))
    inst = song.get_instrument(1)
    assert len(inst.volume_envelope) == 12 and len(inst.panning_envelope) == 12
    assert [(p.frame, p.value) for p in inst.volume_envelope[:3]] == [(0, 64), (16, 20), (40, 0)]
    out = io.BytesIO()
    song.save_instrument(1, out)
    assert out.getvalue() == data                     # unchanged: the stored count stays
    song.set_volume_envelope(1, [(0, 64), (10, 0)])
    out = io.BytesIO()
    song.save_instrument(1, out)
    assert out.getvalue()[66 + 192:66 + 194] == bytes([2, 255])   # (the panning one is as loaded)


def test_xm_module_envelope_point_counts_are_bounded_to_12():
    src, inst = _xm_instrument_song()
    module = bytearray(src.to_bytes())
    at = module.index(b'pad\x00') - 4 + 29 + 4 + 192     # the instrument's point counts
    assert module[at:at + 2] == bytes([3, 2])
    module[at:at + 2] = bytes([200, 13])
    song = XMSong()
    song.load(io.BytesIO(bytes(module)))
    inst = song.get_instrument(2)
    assert len(inst.volume_envelope) == 12 and len(inst.panning_envelope) == 12
    assert song.to_bytes() == bytes(module)


def test_xi_instrument_without_samples_keeps_an_empty_sample_map():
    """#321: a 0-sample instrument round trips with ``sample_map == []``."""
    src = XMSong()
    inst = src.new_instrument('empty')
    assert src.get_instrument(inst).sample_map == []
    out = io.BytesIO()
    src.save_instrument(inst, out)
    song = XMSong()
    song.load_instrument(io.BytesIO(out.getvalue()))
    assert song.get_instrument(1).sample_map == []
    again = io.BytesIO()
    song.save_instrument(1, again)
    assert again.getvalue() == out.getvalue()


def test_8svx_save_with_a_negative_loop_start():
    song = MODSong()
    idx, smp = song.load_sample(io.BytesIO(svx(loop=(0, 0))))
    smp.repeat_point, smp.repeat_len = -10, 100
    out = io.BytesIO()
    song.save_sample(idx, out, file_format='8svx')
    back = _iff8svx.read(out.getvalue())
    assert (back.loop_start, back.loop_length) == (0, 100)


def test_8svx_far_keeps_31_character_names():
    song = nodmod.FARSong()
    idx = song.load_sample(io.BytesIO(svx(name='A' * 31 + 'BCDEF')))
    assert song.get_sample(idx).name == 'A' * 31


def test_8svx_med_keeps_2_frame_loops():
    song = MEDSong()
    idx, smp = song.load_sample(io.BytesIO(svx(loop=(0, 0))))
    song.set_sample_loop(idx, 100, 2)
    out = io.BytesIO()
    song.save_sample(idx, out, file_format='8svx')
    back = _iff8svx.read(out.getvalue())
    assert (back.loop_start, back.loop_length) == (100, 2)


def test_8svx_chunk_past_the_form_end_warns():
    data = bytearray(svx())
    struct.pack_into('>I', data, 4, len(data) - 8 - 100)      # the FORM ends 100 bytes into the BODY
    back = _iff8svx.read(bytes(data))
    assert len(back.channels[0]) == len(PCM)
    assert any("'BODY' chunk runs 100 bytes past the end of its FORM" in w for w in back.warnings)
    with pytest.warns(UserWarning, match='past the end of its FORM'):
        ITSong().load_sample(io.BytesIO(bytes(data)))
