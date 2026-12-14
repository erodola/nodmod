"""IT/MPTM follow-ups of v1.2.8 (#314, #317, #318).

- Compressed samples whose blocks decode to no frame still count the stored bytes they span (#317).
- A compressed sample whose last block the end of the file cuts short is warned about (#314).
- ``compress_samples='preserve'`` follows ``was_compressed`` for samples not read since loading (#318).
- An OPL patch replacing a sample takes none of the old data's 16-bit, stereo or compressed flags (#318); a
  loaded OPL sample keeps the flags it was stored with.
- Stereo samples: an empty one loads with an empty right channel; ``save_sample`` and ``save`` refuse a right
  channel that is missing, of another length, or present without a left one (#318).
"""
from __future__ import annotations

import array
import cProfile
import io
import pstats
import struct
import wave

import pytest

import nodmod
from nodmod import ITSample, ITSong, MPTMSong


def _calls(fn):
    """``(fn(), number of function calls it made)``; NotImplementedError from ``fn`` is returned instead."""
    profile = cProfile.Profile()
    profile.enable()
    try:
        result = fn()
    except NotImplementedError as exc:
        result = exc
    finally:
        profile.disable()
    return result, pstats.Stats(profile).total_calls      # type: ignore[attr-defined]


def _load(cls, data: bytes):
    song = cls()
    song.load(io.BytesIO(data))
    return song


def _imps(data) -> list[int]:
    return [at for at in range(len(data)) if data[at:at + 4] == b'IMPS']


# Compressed samples over empty blocks that decode to no frame (#317) -----------------------------------------

def _it_zero_blocks(n_smp: int, zero_len: int) -> bytes:
    """An IT file whose ``n_smp`` sample headers are one compressed sample of 1,500,000 frames, its blocks
    ``zero_len`` zero bytes to the end of the file (empty blocks: no frame kept)."""
    hdr = bytearray(0xC0)
    hdr[:4] = b'IMPM'
    struct.pack_into('<8H', hdr, 0x20, 0, 0, n_smp, 0, 0x0214, 0x0214, 0, 0)
    hdr[0x32], hdr[0x33] = 6, 125
    smp_hdr_off = 0xC0 + 4 * n_smp
    data_off = smp_hdr_off + 0x50
    buf = bytearray(data_off + zero_len)
    buf[:0xC0] = hdr
    for i in range(n_smp):
        struct.pack_into('<I', buf, 0xC0 + 4 * i, smp_hdr_off)
    buf[smp_hdr_off:smp_hdr_off + 4] = b'IMPS'
    buf[smp_hdr_off + 0x12] = 0x09                # data, compressed
    struct.pack_into('<I', buf, smp_hdr_off + 0x30, 1_500_000)
    struct.pack_into('<I', buf, smp_hdr_off + 0x48, data_off)
    return bytes(buf)


def _mptm_zero_blocks(n_smp: int, zero_len: int) -> bytes:
    """The same in an MPTM file: ``n_smp`` compressed samples of 1,500,000 frames over ``zero_len`` zeros."""
    song = MPTMSong()
    for _ in range(n_smp):
        song.load_sample_from_raw(b'\x00\x00', 1)
    data = bytearray(song.to_bytes())
    at = len(data)
    data += bytes(zero_len)
    for head in _imps(data):
        struct.pack_into('<I', data, head + 0x30, 1_500_000)
        struct.pack_into('<I', data, head + 0x48, at)
        data[head + 0x12] |= 0x08
    return bytes(data)


@pytest.mark.parametrize('cls, build', [(ITSong, _it_zero_blocks), (MPTMSong, _mptm_zero_blocks)])
def test_compressed_samples_keeping_no_frame_count_the_blocks_they_read(cls, build) -> None:
    data = build(1000, 200_000)
    # Before: no frame kept, so nothing counted: every sample read the 200,000 zero bytes again and the probe
    # accepted the file (10,000 samples took seconds).
    probed, probe_calls = _calls(lambda: nodmod.probe_bytes(data))
    assert not probed.supported and 'read the same stored data again' in probed.errors[0]
    song, load_calls = _calls(lambda: _load(cls, data))
    assert isinstance(song, NotImplementedError) and 'read the same stored data again' in str(song)
    assert probe_calls < 40_000 and load_calls < 40_000     # (before: 420,000 and 328,000)


@pytest.mark.parametrize('cls, build', [(ITSong, _it_zero_blocks), (MPTMSong, _mptm_zero_blocks)])
def test_one_compressed_sample_keeping_no_frame_still_loads_empty(cls, build) -> None:
    data = build(1, 200_000)
    assert nodmod.probe_bytes(data).supported
    song = _load(cls, data)
    assert len(song.samples[0].waveform) == 0
    assert any('Sample 1' in text for text in song.load_warnings)


# A compressed sample whose last block is cut short (#314) -------------------------------------------------------

def test_compressed_sample_with_its_last_block_cut_short_is_warned_about() -> None:
    song = ITSong()
    song.load_sample_from_raw(bytes((i * 37) & 0xFF for i in range(1000)), 1)
    data = song.to_bytes(compress_samples=True)
    head = _imps(data)[0]
    data_ptr = struct.unpack_from('<I', data, head + 0x48)[0]
    block_size = struct.unpack_from('<H', data, data_ptr)[0]
    assert data_ptr + 2 + block_size == len(data)       # (the sample data ends the file)
    cut = data[:-3]
    assert 8 * (block_size - 3) >= 1000                 # the bytes left still hold 8 frames per byte
    full, short = _load(ITSong, data), _load(ITSong, cut)
    assert full.load_warnings == []
    assert len(short.samples[0].waveform) == 1000
    assert short.load_warnings == ["Sample 1 data is truncated; the missing part is silent."]


# compress_samples='preserve' and was_compressed (#318) ----------------------------------------------------------

def _compressed_song(cls=ITSong, codec='it215') -> bytes:
    song = cls()
    song.load_sample_from_raw(bytes((i * 7) & 0xFF for i in range(500)), 1)
    return song.to_bytes(compress_samples=codec)


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('read_first', [False, True])
def test_preserve_follows_was_compressed_set_to_false(cls, read_first) -> None:
    song = _load(cls, _compressed_song(cls))
    smp = song.samples[0]
    expected = list(smp.waveform) if read_first else list(_load(cls, _compressed_song(cls)).samples[0].waveform)
    smp.was_compressed = False
    out = song.to_bytes(compress_samples='preserve')
    assert not out[_imps(out)[0] + 0x12] & 0x08            # stored uncompressed, whatever was read first
    assert list(_load(cls, out).samples[0].waveform) == expected


def test_preserve_follows_the_delta_bit_and_untouched_samples_still_pass_through() -> None:
    data = _compressed_song(ITSong, 'it214')
    song = _load(ITSong, data)
    assert song.to_bytes(compress_samples='preserve') == data          # untouched: the stored blocks
    song.samples[0]._cvt |= 0x04                                       # now IT 2.15
    out = song.to_bytes(compress_samples='preserve')
    head = _imps(out)[0]
    assert out[head + 0x12] & 0x08 and out[head + 0x2E] & 0x04
    assert list(_load(ITSong, out).samples[0].waveform) == list(_load(ITSong, data).samples[0].waveform)


# An OPL patch replacing a sample (#318) --------------------------------------------------------------------------

def test_opl_patch_replacing_a_compressed_16_bit_stereo_sample_drops_their_flags() -> None:
    song = ITSong()
    smp = ITSample()
    smp.is_16bit = smp.is_stereo = True
    smp.waveform = array.array('h', range(0, 4000, 4))
    smp.waveform_right = array.array('h', range(0, 2000, 2))
    song.add_sample(smp)
    song = _load(ITSong, song.to_bytes(compress_samples=True))
    assert song.samples[0]._flags & 0x0F == 0x0F
    opl = ITSample()
    opl.opl_patch = bytes(range(12))
    song.replace_sample(1, opl)
    target = song.samples[0]
    assert not (target.is_16bit or target.is_stereo or target.was_compressed)
    out = song.to_bytes(compress_samples='preserve')
    head = _imps(out)[0]
    assert out[head + 0x12] & 0x0F == 0x01 and out[head + 0x2E] == 0x40
    back = _load(ITSong, out).samples[0]
    assert back.opl_patch == bytes(range(12))
    assert not (back.is_16bit or back.is_stereo)


def test_opl_patch_replacing_a_sample_takes_the_flags_it_was_stored_with() -> None:
    # OpenMPT stores OPL samples with the compressed flag set (0x09): they save as loaded, and a replacement
    # keeps it too.
    song = ITSong()
    song.load_sample_from_raw(bytes(100), 2)
    opl = ITSample()
    opl.opl_patch = bytes(range(12))
    opl._flags = 0x09
    song.add_sample(opl)
    data = song.to_bytes()
    assert data[_imps(data)[1] + 0x12] == 0x09
    loaded = _load(ITSong, data)
    assert loaded.to_bytes() == data
    loaded.replace_sample(1, loaded.samples[1])
    out = loaded.to_bytes()
    assert out[_imps(out)[0] + 0x12] == 0x09 and not loaded.samples[0].is_16bit


# Stereo guards (#318) --------------------------------------------------------------------------------------------

def _stereo_wav(frames: int, width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as out:
        out.setnchannels(2)
        out.setsampwidth(width)
        out.setframerate(22050)
        out.writeframes(bytes(2 * width * frames))
    return buf.getvalue()


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('width', [1, 2])
def test_empty_stereo_sample_loads_with_an_empty_right_channel(cls, width) -> None:
    song = cls()
    song.load_sample(io.BytesIO(_stereo_wav(0, width)))
    smp = song.samples[0]
    assert smp.is_stereo and smp.waveform_right is not None and len(smp.waveform_right) == 0
    back = _load(cls, song.to_bytes())
    right = back.samples[0].waveform_right
    assert back.samples[0].is_stereo and right is not None and len(right) == 0
    assert right.typecode == ('h' if width == 2 else 'b')
    assert song.diff(back) == []
    assert len(back.get_sample_pcm(1, right=True)) == 0


def test_save_sample_refuses_a_stereo_sample_without_its_right_channel() -> None:
    song = ITSong()
    song.load_sample(io.BytesIO(_stereo_wav(10)))
    smp = song.samples[0]
    smp.waveform_right = None
    with pytest.raises(ValueError, match=r"Sample 1 is stereo: waveform_right needs the same length as "
                                         r"waveform \(10 frames; found none\)"):
        song.save_sample(1, io.BytesIO())
    smp.waveform_right = array.array('h', bytes(8))
    with pytest.raises(ValueError, match=r"\(10 frames; found 4 frames\)"):
        song.save_sample(1, io.BytesIO())
    smp.waveform_right = array.array('h', range(10))
    out = io.BytesIO()
    song.save_sample(1, out)
    with wave.open(io.BytesIO(out.getvalue())) as back:
        assert back.getnchannels() == 2 and back.getnframes() == 10


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_save_refuses_a_right_channel_without_a_left_one(cls) -> None:
    song = cls()
    song.load_sample(io.BytesIO(_stereo_wav(0)))
    song.samples[0].waveform_right = array.array('h', [1, 2, 3])
    with pytest.raises(ValueError, match='waveform_right with the same length as waveform'):
        song.to_bytes()
    song.samples[0].waveform_right = array.array('h')
    song.to_bytes()


def test_opl_header_loop_bits_follow_loop_type_and_sustain_loop_type() -> None:
    from nodmod.types import Sample
    song = ITSong()
    song.load_sample_from_raw(bytes(400), 2)
    smp = song.samples[0]
    smp.loop_type = smp.sustain_loop_type = Sample.LOOP_PINGPONG
    smp.repeat_point, smp.repeat_len, smp.sustain_loop_start, smp.sustain_loop_len = 2, 10, 0, 5
    song = _load(ITSong, song.to_bytes(compress_samples=True))
    opl = ITSample()
    opl.opl_patch = bytes(range(12))
    song.replace_sample(1, opl, keep_loop=False)
    back = _load(ITSong, song.to_bytes()).samples[0]
    assert back.opl_patch == bytes(range(12))
    assert back.loop_type == back.sustain_loop_type == Sample.LOOP_NONE        # (before: 2 and 2)
    # A loaded OPL sample: a loop switched off is saved off, a ping-pong one switched on is saved on.
    back.loop_type = Sample.LOOP_PINGPONG
    again = _load(ITSong, _song_with(back).to_bytes()).samples[0]
    assert again.loop_type == Sample.LOOP_PINGPONG and again.sustain_loop_type == Sample.LOOP_NONE
    again.loop_type = Sample.LOOP_NONE
    assert _load(ITSong, _song_with(again).to_bytes()).samples[0].loop_type == Sample.LOOP_NONE


def _song_with(smp: ITSample) -> ITSong:
    song = ITSong()
    song.add_sample(smp)
    return song
