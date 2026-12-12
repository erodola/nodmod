"""Digitrakker modules (#148): load, edit, save and time them."""
from __future__ import annotations

import array
import random
import struct
import warnings

import pytest

from nodmod import (MDLEnvelope, MDLInstrument, MDLNote, MDLSample, MDLSong, decode_effect, detect_format,
                    load_song, probe_file)
from nodmod.mdlsong import _unpack_sample, mdl_header_problem


# Crafted files -----------------------------------------------------------------------------

def _chunk(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack('<I', len(payload)) + payload


def _info(orders=(0,), n_channels: int = 4, title: bytes = b'crafted', composer: bytes = b'nobody',
          names=(), speed: int = 6, tempo: int = 125, restart: int = 0, setup: bytes | None = None) -> bytes:
    if setup is None:
        setup = bytes([0x40] * n_channels + [0xC0] * (32 - n_channels))
    out = title.ljust(32, b' ') + composer.ljust(20, b' ')
    out += struct.pack('<2H', len(orders), restart) + bytes([255, speed, tempo]) + setup + bytes(orders)
    return out + b''.join(name.ljust(8, b' ') for name in names)


def _cell(note: int = 0, inst: int = 0, volume: int = 0, effect=(0, 0), effect2=(0, 0)) -> bytes:
    """One stored cell (``y = 3``): flags, then the values the flags name."""
    flags, body = 0, b''
    for bit, value in ((1, note), (2, inst), (4, volume)):
        if value:
            flags, body = flags | bit, body + bytes([value])
    if effect[0] or effect2[0]:
        flags, body = flags | 8, body + bytes([effect[0] | effect2[0] << 4])
    for bit, value in ((16, effect[1]), (32, effect2[1])):
        if value:
            flags, body = flags | bit, body + bytes([value])
    return bytes([flags << 2 | 3]) + body


def _skip(rows: int) -> bytes:
    return bytes([(rows - 1) << 2])


def _patterns_v1(patterns) -> bytes:
    """``patterns``: ``[(rows, name, [track numbers])]``."""
    out = bytes([len(patterns)])
    for rows, name, refs in patterns:
        out += bytes([len(refs), rows - 1]) + name.ljust(16, b' ') + struct.pack(f'<{len(refs)}H', *refs)
    return out


def _tracks(tracks) -> bytes:
    return struct.pack('<H', len(tracks)) + b''.join(struct.pack('<H', len(t)) + t for t in tracks)


def _range(sample: int, last_note: int = 119, volume: int = 255, use_volume: bool = True, panning: int = 64,
           use_panning: bool = False, fadeout: int = 0, vol_env: int | None = None) -> bytes:
    vflags = (0x40 if use_volume else 0) | ((0x80 | vol_env) if vol_env is not None else 0)
    pflags = 0x40 if use_panning else 0
    return bytes([sample, last_note, volume, vflags, panning, pflags]) + struct.pack('<H', fadeout) + bytes(6)


def _instruments(instruments) -> bytes:
    """``instruments``: ``[(number, name, [ranges])]``."""
    out = bytes([len(instruments)])
    for number, name, ranges in instruments:
        out += bytes([number, len(ranges)]) + name.ljust(32, b' ') + b''.join(ranges)
    return out


def _envelopes(envelopes) -> bytes:
    """``envelopes``: ``[(number, [(step, value)], flags, loop)]``."""
    out = bytes([len(envelopes)])
    for number, points, flags, loop in envelopes:
        body = b''.join(bytes(point) for point in points).ljust(30, b'\x00')
        out += bytes([number]) + body + bytes([flags, loop])
    return out


def _sample_v1(number: int, name: bytes, length: int, loop=(0, 0), flags: int = 0, rate: int = 8363,
               volume: int = 0) -> bytes:
    return (bytes([number]) + name.ljust(32, b' ') + b'file'.ljust(8, b' ') + struct.pack('<I', rate)
            + struct.pack('<3I', length, *loop) + bytes([volume, flags]))


def _sample_v0(number: int, name: bytes, length: int, volume: int = 64, flags: int = 0, rate: int = 8363) -> bytes:
    return (bytes([number]) + name.ljust(32, b' ') + b'file'.ljust(8, b' ') + struct.pack('<H', rate)
            + struct.pack('<3I', length, 0, 0) + bytes([volume, flags]))


def _pack(values: list[int], wide: bool) -> bytes:
    """Digitrakker's packing (pack type 1 for 8-bit, 2 for 16-bit data): Huffman-coded deltas of the high bytes."""
    bits: list[int] = []

    def put(value: int, count: int) -> None:
        bits.extend((value >> k) & 1 for k in range(count))

    previous = 0
    for value in values:
        word = value & 0xFFFF if wide else value & 0xFF
        if wide:
            put(word & 0xFF, 8)
        high = word >> 8 if wide else word
        delta = (high - previous) & 0xFF
        previous = high
        sign, magnitude = (0, delta) if delta < 0x80 else (1, ~delta & 0xFF)
        put(sign, 1)
        if magnitude < 8:
            put(1, 1)
            put(magnitude, 3)
        else:
            put(0, 1)
            zeros, nibble = divmod(magnitude - 8, 16)
            bits.extend([0] * zeros + [1])
            put(nibble, 4)
    bits.extend([0] * (-len(bits) % 8))
    data = bytes(sum(bit << k for k, bit in enumerate(bits[i:i + 8])) for i in range(0, len(bits), 8))
    return struct.pack('<I', len(data)) + data


_PCM1 = [(k * 37) % 256 - 128 for k in range(40)]          # 8-bit, unpacked, looped
_PCM2 = [(k * 4099) % 65536 - 32768 for k in range(30)]    # 16-bit, packed
_PCM3 = [(-1) ** k * k for k in range(25)]                 # 8-bit, packed, used by no instrument


def _rich_module(extra: bytes = b'') -> bytes:
    """A version 1.1 file: two patterns sharing a track, three instruments, a shared and an unused sample."""
    track1 = (_cell(49, 1, 0x80, effect=(0xF, 3)) + _skip(1) + _cell(50, 1) + bytes([1 << 2 | 1])   # repeat x2
              + bytes([0 << 2 | 2]))                                                                 # copy row 0
    track2 = _skip(3) + _cell(61, 2, effect2=(0x1, 0x10)) + _cell(255)                              # G10, key off
    track3 = _cell(37, 3, effect=(0x7, 0x90), effect2=(0xE, 0xE2))
    sa = (array.array('b', _PCM1).tobytes() + _pack(_PCM2, True) + _pack(_PCM3, False))
    data = b'DMDL\x11'
    data += _chunk(b'IN', _info(orders=(0, 1, 0), names=(b'lead', b'bass')))
    data += _chunk(b'ME', b'line one\rline two\x00')
    data += _chunk(b'PA', _patterns_v1([(16, b'intro', [1, 2]), (32, b'', [1, 0, 3])]))
    data += _chunk(b'TR', _tracks([track1, track2, track3]))
    data += _chunk(b'II', _instruments([
        (1, b'piano', [_range(1, last_note=47, vol_env=0), _range(2, volume=128, use_panning=True, panning=20)]),
        (2, b'shared', [_range(1, fadeout=300)]),
        (3, b'gap', [_range(9), _range(2, last_note=60)]),                     # sample 9 is not stored
    ]))
    data += _chunk(b'VE', _envelopes([(0, [(1, 63), (10, 32), (20, 0)], 0x11, 0x20)]))
    data += _chunk(b'PE', b'\x00')
    data += _chunk(b'FE', b'\x00')
    data += _chunk(b'IS', bytes([3]) + _sample_v1(1, b'ramp', 40, loop=(10, 20), volume=7)
                   + _sample_v1(2, b'wide', 60, flags=0x01 | 0x08, rate=22050)
                   + _sample_v1(3, b'unused', 25, flags=0x04))
    data += _chunk(b'SA', sa)
    return data + extra


def _v0_module() -> bytes:
    data = b'DMDL\x07'
    data += _chunk(b'IN', _info(orders=(0, 0), n_channels=2, names=(b'one', b'two')))
    data += _chunk(b'PN', b'first'.ljust(16, b' '))
    data += _chunk(b'PA', bytes([1]) + struct.pack('<32H', 1, 2, *([0] * 30)))
    data += _chunk(b'TR', _tracks([_cell(49, 1, effect=(0xF, 4)), _skip(8) + _cell(52, 2, 0x20)]))
    data += _chunk(b'IS', bytes([2]) + _sample_v0(1, b'kick', 8, volume=50) + _sample_v0(2, b'snare', 6, volume=60))
    data += _chunk(b'SA', bytes(range(8)) + bytes(range(6)))
    return data


def _load(tmp_path, data: bytes, name: str = 'in.mdl') -> MDLSong:
    path = tmp_path / name
    path.write_bytes(data)
    song = MDLSong()
    song.load(str(path))
    return song


def _resave(tmp_path, song: MDLSong) -> bytes:
    path = tmp_path / 'saved.mdl'
    song.save(str(path))
    return path.read_bytes()


def _reload(tmp_path, song: MDLSong) -> MDLSong:
    _resave(tmp_path, song)
    return load_song(str(tmp_path / 'saved.mdl'))


def _is_records(data: bytes) -> list[tuple[int, str]]:
    """The stored samples of a saved file: ``[(number, name)]``."""
    song = MDLSong()
    song._load_data(data)
    return [(entry.number, entry.fields[0]) for entry in song._bank]


# Loading and saving ------------------------------------------------------------------------

def test_detect_probe_and_load(tmp_path) -> None:
    path = tmp_path / 'x.mdl'
    path.write_bytes(_rich_module())
    assert detect_format(str(path)) == 'mdl'
    result = probe_file(str(path))
    assert result.supported and result.loader == 'MDLSong'
    assert result.metadata == {'version': '1.1', 'songname': 'crafted', 'artist': 'nobody', 'n_channels': 4,
                               'n_orders': 3, 'n_patterns': 2, 'n_instruments': 3, 'n_samples': 3}
    assert type(load_song(str(path))) is MDLSong
    assert mdl_header_problem(b'DMDL\x20') is not None and mdl_header_problem(b'DMDX\x11') is not None


def test_what_loads(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    assert (song.songname, song.artist, song.message) == ('crafted', 'nobody', 'line one\nline two')
    assert song.n_channels == 4 and song.pattern_seq == [0, 1, 0]
    assert song.channel_names[:3] == ['lead', 'bass', '']
    assert song.pattern_names == ['intro'] and [p.n_rows for p in song.patterns] == [16, 32]
    cells = [repr(song.get_note_raw(0, row, 0)) for row in range(6)]
    assert cells == ['C-4 01 80 F03 ---', '--- -- -- --- ---', 'C#4 01 -- --- ---', 'C#4 01 -- --- ---',
                     'C#4 01 -- --- ---', 'C-4 01 80 F03 ---']
    assert repr(song.get_note_raw(0, 3, 1)) == 'C-5 02 -- --- G10' and song.get_note_raw(0, 4, 1).period == 'off'
    assert repr(song.get_note_raw(1, 0, 2)) == 'C-3 03 -- 790 EE2'
    assert song.get_note_raw(1, 0, 1).is_empty()
    piano = song.get_instrument(1)
    assert piano.name == 'piano' and piano.n_samples == 2
    low, high = piano.samples
    assert (low.name, low.rate, low.is_16bit, low.repeat_point, low.repeat_len) == ('ramp', 8363, False, 10, 20)
    assert list(low.waveform) == _PCM1 and list(high.waveform) == _PCM2 and high.is_16bit and high.rate == 22050
    assert (high.volume, high.use_panning, high.panning) == (128, True, 20)
    assert song.get_sample_note_range(1, 1) == ('C-0', 'B-3') and song.get_sample_note_range(1, 2) == ('C-4', 'B-9')
    assert song.get_sample_note_range(3, 1) is None                 # sample 9 is not stored: skipped
    assert song.get_sample_note_range(3, 2) == ('C-0', 'C-5')
    assert song.get_sample(2, 1).fadeout == 300 and list(song.get_sample(2, 1).waveform) == _PCM1
    env = song.get_envelope(1, 1, 'volume')
    assert env.nodes == [(0, 63), (10, 32), (30, 0)] and env.sustain and env.sustain_point == 1
    assert env.loop is False and (env.loop_start, env.loop_end) == (0, 2)
    assert low.volume_envelope_enabled and not high.volume_envelope_enabled
    assert isinstance(piano, MDLInstrument) and isinstance(low, MDLSample) and isinstance(env, MDLEnvelope)
    assert isinstance(song.get_note_raw(0, 0, 0), MDLNote)


def test_an_unchanged_file_saves_byte_for_byte(tmp_path) -> None:
    data = _rich_module(extra=_chunk(b'XX', b'kept'))
    song = _load(tmp_path, data)
    assert _resave(tmp_path, song) == data
    assert _resave(tmp_path, song.copy()) == data
    for sample in song._all_samples():
        sample.waveform                                       # decoded: still saved as stored
    assert _resave(tmp_path, song) == data


def test_v0_files(tmp_path) -> None:
    data = _v0_module()
    song = _load(tmp_path, data)
    assert song.version == 0x07 and song.pattern_names == ['first']
    assert [inst.n_samples for inst in song.instruments] == [1, 1]
    assert [song.get_sample(n, 1).volume for n in (1, 2)] == [50, 60]
    assert song.get_sample_note_range(2, 1) == ('C-0', 'B-9')
    assert repr(song.get_note_raw(0, 8, 1)) == 'D#4 02 20 --- ---'
    assert probe_file(str(tmp_path / 'in.mdl')).metadata['n_instruments'] == 0
    assert _resave(tmp_path, song) == data
    song.set_sample_volume(2, 1, 33)
    song.set_note(0, 1, 9, 1, 'D-4')
    again = _reload(tmp_path, song)
    assert again.version == 0x07 and again.get_sample(2, 1).volume == 33
    assert again.get_note_raw(0, 9, 1).period == 'D-4' and again.pattern_names == ['first']
    with pytest.raises(ValueError, match="64 rows"):
        song.add_pattern(32)
    converted = again.copy()
    converted.version = 0x11
    as_v1 = _reload(tmp_path, converted)
    assert as_v1.version == 0x11 and as_v1.diff(converted) == [] and as_v1.get_sample(2, 1).volume == 33
    as_v1.version = 0x07                                  # and back
    assert _reload(tmp_path, as_v1).diff(again) == []
    song.set_instrument_name(1, 'named')
    with pytest.raises(ValueError, match="no instruments"):
        _resave(tmp_path, song)
    song.set_instrument_name(1, '')
    song.set_sample_panning(1, 1, 10)
    with pytest.raises(ValueError, match="version 0"):
        _resave(tmp_path, song)


def test_a_new_song_round_trips(tmp_path) -> None:
    song = MDLSong()
    inst = song.new_instrument('lead')
    song.load_sample_from_raw(inst, [0.5, -0.5, 0.25, 0.0] * 8, 2, rate=16000, name='saw')
    song.set_sample_loop(inst, 1, 4, 8, 'pingpong')
    song.set_volume_envelope(inst, [(0, 63), (5, 0)], loop=(0, 1))
    song.set_note(0, 0, 0, inst, 'C-4', 'F03', 'G08', volume=0xC0)
    song.set_note(0, 3, 63, inst, 'off')
    song.set_pattern_name(0, 'only')
    song.set_channel_name(1, 'drums')
    song.set_default_channel_panning(2, 0)
    song.set_message('a\nb')
    again = _reload(tmp_path, song)
    assert song.diff(again) == []
    assert _resave(tmp_path, again) == (tmp_path / 'saved.mdl').read_bytes()


def test_tracks_are_shared_and_deduplicated(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    assert len(song._tracks) - 1 == 3
    song.set_note(1, 0, 10, 1, 'D-4')                         # pattern 1 no longer shares track 1
    again = _reload(tmp_path, song)
    assert len(again._tracks) - 1 == 4
    assert again.get_note_raw(1, 10, 0).period == 'D-4' and again.get_note_raw(0, 10, 0).is_empty()
    again.set_note(1, 0, 10, 0, '')                           # equal again: stored once
    third = _reload(tmp_path, again)
    assert len(third._tracks) - 1 == 3
    fresh = MDLSong()
    fresh.add_pattern()
    for idx in (0, 1):
        fresh.set_note(idx, 2, 5, 0, 'C-4')
    stored = _reload(tmp_path, fresh)
    assert len(stored._tracks) - 1 == 1 and stored.get_note_raw(1, 5, 2).period == 'C-4'


def test_trailing_channels_that_are_off_and_empty_are_kept(tmp_path) -> None:
    song = MDLSong()
    song.set_n_channels(6)
    song.set_channel_enabled(5, False)
    song.set_channel_enabled(4, False)
    again = _reload(tmp_path, song)
    assert again.n_channels == 6 and not again.is_channel_enabled(5)


# The sample bank ---------------------------------------------------------------------------

def test_changing_shared_data_stores_it_again(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_sample_name(2, 1, 'mine')                        # sample 1 is also instrument 1's
    data = _resave(tmp_path, song)
    assert _is_records(data) == [(1, 'ramp'), (2, 'wide'), (3, 'unused'), (4, 'mine')]
    again = load_song(str(tmp_path / 'saved.mdl'))
    assert again.get_sample(1, 1).name == 'ramp' and again.get_sample(2, 1).name == 'mine'
    assert list(again.get_sample(2, 1).waveform) == _PCM1


def test_changing_unshared_data_rewrites_it_in_place(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_sample_pcm(1, 2, array.array('h', [1, 2, 3]))   # sample 2: also instrument 3's
    song.set_sample_pcm(3, 2, array.array('h', [1, 2, 3]))
    data = _resave(tmp_path, song)
    assert [number for number, _ in _is_records(data)] == [1, 2, 3, 4]
    song = _load(tmp_path, _rich_module())
    song.get_sample(2, 1).fadeout = 1                         # not the bank's part: nothing stored again
    song.set_sample_name(1, 2, 'solo')
    song.remove_instrument(3)                                 # sample 2 had two users: now one
    data = _resave(tmp_path, song)
    assert _is_records(data) == [(1, 'ramp'), (2, 'solo'), (3, 'unused')]
    assert load_song(str(tmp_path / 'saved.mdl')).get_sample(2, 1).fadeout == 1


def test_data_no_sample_uses_any_more_is_dropped(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.remove_instrument(1)
    song.remove_instrument(3)                                 # nothing uses sample 2; sample 3 was unused
    assert _is_records(_resave(tmp_path, song)) == [(1, 'ramp'), (3, 'unused')]


def test_copies_keep_sharing_and_ranges_naming_no_sample_stay(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    copy = song.duplicate_instrument(1)
    other = MDLSong()
    other.copy_instrument_from(song, 1)
    assert _is_records(_resave(tmp_path, song)) == [(1, 'ramp'), (2, 'wide'), (3, 'unused')]
    again = load_song(str(tmp_path / 'saved.mdl'))
    assert again.get_instrument(copy).n_samples == 2 and again.get_sample_note_range(3, 1) is None
    assert other.get_envelope(1, 1, 'volume').nodes == [(0, 63), (10, 32), (30, 0)]
    assert list(_reload(tmp_path, other).get_sample(1, 2).waveform) == _PCM2


def test_note_ranges(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.set_sample_last_note(1, 1, 'C-5')
    assert song.get_sample_note_range(1, 2) == ('C#5', 'B-9')
    song.set_sample_map_range(1, 2, 'C#5', 'G-7')
    assert _reload(tmp_path, song).get_sample_note_range(1, 2) == ('C#5', 'G-7')
    with pytest.raises(ValueError, match="consecutive"):
        song.set_sample_map_range(1, 2, 'D-5', 'G-7')
    assert song.remove_unused_samples() == {(1, 1): 1, (1, 2): 2, (2, 1): 1, (3, 2): 1}
    assert song.get_instrument(3).n_samples == 1


# Packed samples ----------------------------------------------------------------------------

def _bitwise_unpack(packed: bytes, frames: int, wide: bool) -> list[int]:
    """Digitrakker's unpacking, one bit at a time."""
    bits = [(byte >> k) & 1 for byte in packed for k in range(8)]
    pos, out, delta = 0, [0] * frames, 0

    def read(count: int) -> int:
        nonlocal pos
        if pos + count > len(bits):
            raise EOFError
        value = sum(bit << k for k, bit in enumerate(bits[pos:pos + count]))
        pos += count
        return value

    try:
        for j in range(frames):
            low = read(8) if wide else 0
            sign = read(1)
            if read(1):
                high = read(3)
            else:
                high = 8
                while not read(1):
                    high += 0x10
                high += read(4)
            if sign:
                high = ~high
            delta = (delta + high) & 0xFF
            value = low | delta << 8 if wide else delta
            out[j] = value - (0x10000 if wide else 0x100) if value & (0x8000 if wide else 0x80) else value
    except EOFError:
        pass
    return out


@pytest.mark.parametrize("wide", [False, True])
def test_packed_samples_unpack(wide: bool) -> None:
    rnd = random.Random(148)
    top = 32768 if wide else 128
    values = [rnd.randrange(-top, top) for _ in range(500)] + [0] * 20 + [top - 1, -top] * 10
    packed = _pack(values, wide)
    assert list(_unpack_sample(packed[4:], len(values), wide)) == values
    cut = list(_unpack_sample(packed[4:20], len(values), wide))       # the rest is silent
    assert cut == _bitwise_unpack(packed[4:20], len(values), wide) and cut[-1] == 0
    for _ in range(300):
        data = bytes(rnd.choice((0, 0, 0, 1, 0x80, 255, rnd.randrange(256))) for _ in range(rnd.randrange(40)))
        frames = rnd.randrange(60)
        assert list(_unpack_sample(data, frames, wide)) == _bitwise_unpack(data, frames, wide)


def test_changed_samples_are_saved_unpacked(tmp_path) -> None:
    song = _load(tmp_path, _rich_module())
    song.get_sample(1, 2).waveform[0] = 5                    # shared with instrument 3: stored again
    data = _resave(tmp_path, song)
    again = load_song(str(tmp_path / 'saved.mdl'))
    assert list(again.get_sample(1, 2).waveform) == [5] + _PCM2[1:]
    assert not again._bank[again.get_sample(1, 2)._mdl_ref[1]].packed
    assert again._bank[again.get_sample(3, 2)._mdl_ref[1]].packed
    assert len(data) > len(_rich_module())


# Editing -----------------------------------------------------------------------------------

def test_effect_columns() -> None:
    song = MDLSong()
    with pytest.raises(ValueError, match="second-column"):
        song.set_effect(0, 0, 0, 'G10')
    with pytest.raises(ValueError, match="first-column"):
        song.set_effect2(0, 0, 0, '310')
    song.set_effect2(0, 0, 0, 'G10')
    song.set_effect2(0, 0, 1, '000')
    assert song.get_note_raw(0, 0, 0).effect2 == 'G10' and song.get_note_raw(0, 1, 0).effect2 == ''
    song.set_volume_slide(0, 1, 0, -3)
    song.set_tempo(0, 2, 0, 20)
    song.set_panning(0, 3, 0, 255)
    assert song.get_note_raw(0, 0, 1).effect2 == 'H0C' and song.get_note_raw(0, 0, 2).effect == '714'
    assert song.get_note_raw(0, 0, 3).effect == '87F'
    song.set_sample_offset(0, 0, 5, 0x123)
    cell = song.get_note_raw(0, 5, 0)
    assert (cell.effect, cell.effect2) == ('EF1', '023')
    song.set_volume(0, 0, 6, 200)
    song.set_fine_volume_slide(0, 0, 7, 2)
    assert song.get_note_raw(0, 6, 0).volume == 200 and song.get_note_raw(0, 7, 0).effect2 == 'GF2'
    assert MDLSong.get_bpm(song.get_note_raw(0, 0, 2)) == 20
    song.set_note(0, 0, 8, 0, '', effect2='F02')
    assert MDLSong.get_ticks_per_row(song.get_note_raw(0, 8, 0)) == 2
    assert decode_effect('EF1', 'mdl').name == 'high_sample_offset' and decode_effect('I12', 'mdl').name == \
        'retrigger_volume_slide'
    with pytest.raises(ValueError):
        song.set_portamento(0, 0, 9, 0xE0)                    # 1Ex / 1Fx are fine slides
    with pytest.raises(NotImplementedError):
        song.set_volume_column(0, 0, 9, 'panning', 3)
    view = next(song.iter_cells())
    assert view.volume is None and view.effect2 == 'G10'


def test_limits(tmp_path) -> None:
    song = MDLSong()
    with pytest.raises(ValueError):
        song.set_n_channels(33)
    with pytest.raises(ValueError):
        song.add_pattern(257)
    with pytest.raises(ValueError):
        song.resize_pattern(0, 0)
    with pytest.raises(ValueError):
        song.set_songname('x' * 33)
    with pytest.raises(ValueError):
        song.set_artist('x' * 21)
    with pytest.raises(ValueError):
        song.set_channel_name(0, 'x' * 9)
    with pytest.raises(ValueError):
        song.set_pattern_name(0, 'x' * 17)
    with pytest.raises(ValueError):
        song.set_default_tempo(3)
    with pytest.raises(ValueError):
        song.set_default_speed(0)
    with pytest.raises(ValueError):
        song.set_volume(0, 0, 0, 256)
    inst = song.new_instrument()
    for _ in range(16):
        song.load_sample_from_raw(inst, bytes(2), 1)
    with pytest.raises(ValueError, match="16"):
        song.load_sample_from_raw(inst, bytes(2), 1)
    with pytest.raises(ValueError):
        song.set_sample_name(inst, 1, 'x' * 33)
    with pytest.raises(ValueError):
        song.set_sample_filename(inst, 1, 'x' * 9)
    with pytest.raises(ValueError):
        song.set_volume_envelope(inst, [(k, 0) for k in range(16)])
    with pytest.raises(ValueError):
        song.set_volume_envelope(inst, [(0, 64)])
    with pytest.raises(ValueError):
        song.set_volume_envelope(inst, [(0, 1), (300, 1)])
    for number in range(64):
        song.set_pitch_envelope(inst, [(0, number % 64), (1 + number, 0)])
    with pytest.raises(ValueError, match="64"):
        song.set_pitch_envelope(inst, [(0, 1), (200, 1)])
    while len(song.instruments) < 255:
        song.new_instrument()
    with pytest.raises(ValueError):
        song.new_instrument()
    _resave(tmp_path, song)


def test_text_outside_ascii_warns_once_per_save(tmp_path) -> None:
    song = MDLSong()
    song.set_songname('café')
    song.set_artist('Müller')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _resave(tmp_path, song)
    assert [str(w.message) for w in caught if 'code page 437' in str(w.message)] != []
    assert len(caught) == 1
    assert load_song(str(tmp_path / 'saved.mdl')).songname == 'café'
    song.set_artist('Muller')
    song.set_songname('snow ☃')
    with pytest.warns(UserWarning, match="saved as '\\?'"):
        _resave(tmp_path, song)


def test_damaged_files_load_or_refuse(tmp_path) -> None:
    data = _rich_module()
    path = tmp_path / 'cut.mdl'
    rnd = random.Random(148)
    variants = [data[:end] for end in range(0, len(data), 3)]
    for _ in range(300):
        damaged = bytearray(data)
        for _ in range(rnd.randrange(1, 6)):
            damaged[rnd.randrange(5, len(data))] = rnd.randrange(256)
        variants.append(bytes(damaged))
    for variant in variants:
        path.write_bytes(variant)
        try:
            song = MDLSong()
            song.load(str(path))
        except NotImplementedError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.get_song_duration()
            for sample in song._all_samples():
                sample.waveform
            try:
                song.save(str(tmp_path / 'again.mdl'))
            except ValueError:                        # a value the file holds but Digitrakker cannot
                continue


# Timing ------------------------------------------------------------------------------------

def _timed(cells, n_channels: int = 4, off=(), speed: int = 6, tempo: int = 125) -> float:
    """``cells``: ``[(channel, row, effect, effect2, volume)]`` in one 64-row pattern."""
    song = MDLSong()
    song.set_n_channels(n_channels)
    song.set_default_speed(speed)
    song.set_default_tempo(tempo)
    for channel in off:
        song.set_channel_enabled(channel, False)
    for channel, row, effect, effect2, volume in cells:
        song.set_note(0, channel, row, 0, '', effect, effect2, volume=volume)
    return song.get_song_duration()


ROW = 6 * 2.5 / 125          # a row at speed 6, tempo 125


@pytest.mark.parametrize("cells, expected", [
    ([(0, 0, 'F03', '', 0)], 32 * ROW),
    ([(0, 0, '714', '', 0)], 64 * 6 * 2.5 / 20),                                 # tempos below 32 play
    ([(0, 0, '714', '', 0), (1, 4, '700', '', 0)], 4 * 6 * 2.5 / 20 + 2.5 / 20 + 5 * 2.5 / 32 + 59 * 6 * 2.5 / 32),
    ([(1, 4, '700', '', 0)], 64 * ROW),                                          # 700: no tempo memory
    ([(0, 3, 'EE3', '', 0), (2, 3, 'EE1', '', 0)], 67 * ROW),                    # the leftmost delay counts
    ([(0, 3, 'EE1', 'EE3', 0)], 67 * ROW),                                       # ... in either column
    ([(0, 0, 'F03', '7A0', 0x40)], 32 * ROW),                                    # the tempo loses
    ([(0, 0, '410', '7A0', 0)], 64 * 6 * 2.5 / 160),                             # the vibrato moves aside
    ([(0, 0, 'EF1', 'F02', 0)], 64 * 2 * 2.5 / 125),                             # offset 0x102 and speed 2
    ([(0, 0, 'F02', 'G10', 0)], 64 * 2 * 2.5 / 125),
    ([(0, 0, 'F00', '', 0)], 64 * ROW),
])
def test_how_rows_play(cells, expected) -> None:
    assert _timed(cells) == pytest.approx(expected)


def test_channels_that_are_off_still_play_their_effects() -> None:
    assert _timed([(1, 0, 'F03', '', 0)], off=(1,)) == pytest.approx(32 * ROW)


def test_breaks_jumps_and_loops() -> None:
    song = MDLSong()
    song.add_pattern()
    song.set_effect(0, 3, 1, 'D15')
    assert song.get_song_duration() == pytest.approx((2 + 49) * ROW)            # decimal row 15
    song.set_effect(0, 3, 1, 'B00')
    song.set_effect2(0, 3, 1, 'D15')                                            # with a jump: both play
    assert song.get_song_duration() == pytest.approx(2 * ROW + 49 * ROW)
    assert _timed([(0, 2, 'E60', '', 0), (0, 6, 'E62', '', 0)]) == pytest.approx(74 * ROW)
    # a loop jumping back from a row with a row delay goes on one row after its start
    assert _timed([(1, 2, 'E60', '', 0), (1, 6, 'E62', '', 0), (2, 6, 'EE2', '', 0)]) == pytest.approx(
        (64 + 2 + 2 * (4 + 2)) * ROW)
    assert _timed([(0, 3, 'F03', 'E62', 0)]) == pytest.approx(3 * ROW + 61 * ROW / 2)   # the loop loses


def test_restart_position() -> None:
    song = MDLSong()
    song.add_pattern()
    song.set_restart_position(1)
    assert song.get_restart_position() == 1 and song._view_restart_position() == 1
    with pytest.raises(ValueError):
        song.set_restart_position(255)


def test_scale_volume_and_tempo() -> None:
    song = MDLSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(4), 1)
    song.set_note(0, 0, 0, inst, 'C-4', '', 'G20', volume=0x80)
    song.scale_volume(0.5, instrument=inst)
    assert song.get_note_raw(0, 0, 0).volume == 0x40 and song.get_note_raw(0, 0, 0).effect2 == 'G10'
    before = song.get_song_duration()
    song.scale_tempo(2.0)
    assert song.get_song_duration() == pytest.approx(before / 2)
