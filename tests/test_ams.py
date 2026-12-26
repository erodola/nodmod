"""Velvet Studio and Extreme's Tracker modules (#149): load, edit, save and time them."""
from __future__ import annotations

import array
import random
import struct
import warnings

import pytest

from nodmod import (AMSEnvelope, AMSInstrument, AMSNote, AMSSample, AMSSong, MODSong, detect_format, load_song,
                    probe_file)
from nodmod.amssong import _unpack, ams_header_problem


# Crafted files -----------------------------------------------------------------------------

def _pstr(text: bytes) -> bytes:
    return bytes([len(text)]) + text


def _rows(n_rows: int, cells: dict) -> bytes:
    """``cells``: ``{(row, channel): (note byte or None, instrument, [commands])}``; a command is
    ``('v', volume)`` or ``(code, param)``. Channels of a row are stored in the order given."""
    out = bytearray()
    for row in range(n_rows):
        entries = [(ch, value) for (r, ch), value in cells.items() if r == row]
        if not entries:
            out.append(0xFF)
            continue
        for i, (ch, (note, inst, cmds)) in enumerate(entries):
            out.append(ch | (0x80 if i == len(entries) - 1 else 0) | (0x40 if note is None else 0))
            if note is not None:
                out += bytes([note | (0x80 if cmds else 0), inst])
            for j, cmd in enumerate(cmds):
                more = 0x80 if j < len(cmds) - 1 else 0
                out += bytes([more | 0x40 | cmd[1]]) if cmd[0] == 'v' else bytes([more | cmd[0], cmd[1]])
    return bytes(out)


def _sample_v2(length: int, *, name: bytes = b'smp', loop=(0, 0), flags: int = 0, rate: int = 8363,
               volume: int = 127, relative: int = 0, pan_finetune: int = 0) -> bytes:
    return _pstr(name) + struct.pack('<IIIHBHbBB', length, loop[0], loop[1], rate, pan_finetune, rate, relative,
                                     volume, flags)


def _instrument(samples, *, name: bytes = b'ins', keymap: bytes | None = None, minor: int = 2,
                shadow: int = 0, envelope: bytes = bytes(5), fadeout: int = 0) -> bytes:
    out = _pstr(name) + bytes([len(samples)])
    if not samples:
        return out
    out += (keymap if keymap is not None else bytes(120 if minor else 96))
    out += envelope + bytes(5) + bytes(5)
    out += bytes([shadow]) + struct.pack('<HH', fadeout, 0)
    return out + b''.join(samples)


def _v2(patterns, orders, instruments=(), data: bytes = b'', *, tempo=(125, 0), speed: int = 6, minor: int = 2,
        description: bytes | None = None, flags: int = 0, composer: bytes = b'', channels=(b'',) * 32) -> bytes:
    """``patterns``: ``[(rows, cells)]`` or ``[(rows, cells, header byte, name)]``; ``channels``: 32 names."""
    out = bytearray(b'AMShdr\x1a' + _pstr(b'crafted'))
    out += bytes([minor, 2, len(instruments)]) + struct.pack('<HH', len(patterns), len(orders))
    if minor >= 2:
        out += struct.pack('<HB', tempo[0] << 8 | tempo[1], speed) + bytes(3) + struct.pack('<H', flags)
    else:
        out += bytes([tempo[0], speed, flags])
    out += b''.join(instruments)
    out += _pstr(composer) + b''.join(_pstr(name) for name in channels)
    if description is None:
        description = b'\xff\x20\x4a'
    out += struct.pack('<II', 11 + len(description), 74) + bytes([1, 0, 1]) + description
    out += b''.join(struct.pack('<H', order) for order in orders)
    for pattern in patterns:
        rows, cells = pattern[:2]
        header, name = pattern[2:] if len(pattern) > 2 else (0x1F, b'')
        body = bytes([rows - 1, header]) + _pstr(name) + _rows(rows, cells)
        out += struct.pack('<I', len(body)) + body
    return bytes(out + data)


def _v1(patterns, orders, samples=(), data: bytes = b'', *, channels: int = 4, description: bytes = b'') -> bytes:
    """``samples``: ``[(length, loop start, loop end, flags, name)]``; patterns have 64 rows."""
    out = bytearray(b'Extreme' + bytes([48, 1, 0x20 | (channels - 1), len(samples)]))
    out += struct.pack('<HHBH', len(patterns), len(orders), 0, 0)
    for length, start, end, flags, _ in samples:
        out += struct.pack('<IIIBHBB', length, start, end, 0, 8363, 127, flags)
    out += _pstr(b'crafted') + b''.join(_pstr(name) for *_, name in samples)
    out += _pstr(b'') * channels + _pstr(b'') * len(patterns)
    out += struct.pack('<H', len(description)) + description
    out += b''.join(struct.pack('<H', order) for order in orders)
    for cells in patterns:
        body = _rows(64, cells)
        out += struct.pack('<I', len(body)) + body
    return bytes(out + data)


N_C4 = 2 + 48          # Velvet Studio's note byte for C-4
WAVE = bytes((i * 37) & 0x7F for i in range(64))


def _reference_unpack(src: bytes, n: int, mark: int) -> bytes:
    """Velvet Studio's sample unpacking, step by step (slow)."""
    temp = bytearray(n)
    i, j, pos, out = len(src), n, 0, 0
    while i and j:
        ch = src[pos]
        pos += 1
        i -= 1
        if i and ch == mark:
            rep = min(src[pos], j)
            pos += 1
            i -= 1
            if i and rep:
                ch = src[pos]
                pos += 1
                i -= 1
                for _ in range(rep):
                    temp[out] = ch
                    out += 1
                    j -= 1
            else:
                temp[out] = mark
                out += 1
                j -= 1
        else:
            temp[out] = ch
            out += 1
            j -= 1
    used = n - j
    dst = bytearray(n)
    bit, k = 0x80, 0
    for i in range(used):
        byte, dh = temp[i], 0
        for count in range(8):
            value = ((byte & bit) | ((byte & bit) << 8)) >> ((dh + 8 - count) & 7)
            bit = ((bit | (bit << 8)) >> 1) & 0xFF
            dst[k] |= value & 0xFF
            k += 1
            if k >= n:
                k, dh = 0, dh + 1
        bit = ((bit | (bit << 8)) >> dh) & 0xFF
    old = 0
    for i in range(used):
        p = dst[i]
        p = -(p & 0x7F) if p != 128 and p & 0x80 else (-128 if p == 128 else p)
        old = (old - p) & 0xFF
        dst[i] = old
    return bytes(dst)


def _rich_v2() -> bytes:
    """Two instruments (the second a shadow of the first), a packed 8-bit and a packed 16-bit sample, a
    message, named patterns and cells with several commands."""
    rnd = random.Random(149)
    packed8 = bytes(rnd.randrange(256) for _ in range(40))
    packed16 = bytes(rnd.choice((0xE0, 1, rnd.randrange(256))) for _ in range(60))
    first = _instrument([_sample_v2(300, flags=0x09, loop=(10, 200), name=b'packed'),
                         _sample_v2(100, flags=0x05, name=b'packed16'), _sample_v2(len(WAVE), name=b'plain')],
                        name=b'lead', keymap=bytes([0] * 60 + [1] * 30 + [2] * 30), fadeout=0x2100,
                        envelope=bytes([6, 1, 0, 1, 3, 0, 0, 127, 10, 2, 64, 20, 0, 0]))
    shadow = _instrument([_sample_v2(300, flags=0x01, name=b'shadow')], name=b'echo', shadow=1)
    empty = _instrument([], name=b'nothing')
    cells = {
        (0, 0): (N_C4, 1, [('v', 40), (0x0F, 0x03), (0x0A, 0x02)]),
        (0, 3): (N_C4 + 12, 2, []),
        (2, 1): (None, 0, [('v', 20), ('v', 10), (0x0F, 0x90)]),
        (4, 2): (None, 0, [(0x00, 0x00), (0x0E, 0xE2)]),
        (6, 5): (1, 1, [(0x04, 0x44), (0x07, 0x22), (0x10, 0x01), (0x11, 0x08), (0x1C, 0x40)]),
        (9, 0): (None, 0, [(0x1D, 0x05)]),
    }
    data = (struct.pack('<IIB', 300, len(packed8), 0xE0) + packed8 + struct.pack('<IIB', 200, len(packed16), 0x01)
            + packed16 + WAVE)
    return _v2([(16, cells, 0x45, b'intro'), (32, {(0, 1): (None, 0, [(0x0B, 0x00)])}, 0x25, b'b')], [0, 1],
               [first, shadow, empty], data, tempo=(128, 0xB3), speed=4, flags=0x40, composer=b'someone',
               description=b'hello\xff\x20\x45more text')


def _load(tmp_path, data: bytes, name: str = 'x.ams') -> AMSSong:
    path = tmp_path / name
    path.write_bytes(data)
    song = load_song(str(path))
    assert type(song) is AMSSong
    return song


def _resave(tmp_path, song: AMSSong, name: str = 'saved.ams') -> AMSSong:
    path = tmp_path / name
    song.save(str(path))
    back = load_song(str(path))
    assert back.diff(song) == []
    second = tmp_path / ('again-' + name)
    back.save(str(second))
    assert second.read_bytes() == path.read_bytes()
    return back


# Detection and loading -----------------------------------------------------------------------

def test_detect_probe_and_load(tmp_path) -> None:
    path = tmp_path / 'rich.ams'
    path.write_bytes(_rich_v2())
    assert detect_format(str(path)) == 'ams'
    result = probe_file(str(path))
    assert result.supported and result.loader == 'AMSSong'
    assert result.metadata == {'version': '2.02', 'tracker': 'Velvet Studio 2.02', 'songname': 'crafted',
                               'artist': 'someone', 'n_channels': 6, 'n_orders': 2, 'n_patterns': 2,
                               'n_instruments': 3, 'n_samples': 4}
    path.write_bytes(_v1([{}], [0], [(64, 0, 0, 0, b'one')], WAVE))
    assert probe_file(str(path)).metadata['version'] == '1.48'
    assert probe_file(str(path)).metadata['n_instruments'] == 1  # one instrument per sample, as loaded
    assert ams_header_problem(b'AMShdr\x1a\x00\x05\x02') is not None
    assert "2.05" in ams_header_problem(b'AMShdr\x1a' + _pstr(b'') + bytes([5, 2]) + bytes(80))
    path.write_bytes(b'AMShdr\x1a' + _pstr(b'') + bytes([5, 2]) + bytes(80))
    assert detect_format(str(path)) == 'ams'                    # a damaged one: nothing else claims it
    assert not probe_file(str(path)).supported
    with pytest.raises(NotImplementedError, match="Not an AMS module"):
        load_song(str(path))


def test_what_loads(tmp_path) -> None:
    song = _load(tmp_path, _rich_v2())
    assert song.version == 0x202 and song.n_channels == 6 and song.linear_slides
    assert song.initial_speed == 4 and song.initial_tempo == 128 + 0xB3 / 256
    assert song.artist == 'someone' and song.message == 'hello\nmore text'     # 74-character lines
    assert song.pattern_names == ['intro', 'b'] and [p.n_rows for p in song.patterns] == [16, 32]
    lead, echo, empty = song.instruments
    assert (lead.name, echo.name, empty.name, empty.samples) == ('lead', 'echo', 'nothing', [])
    assert lead.fadeout == 0x100 and lead.vibrato_amplify == 2
    assert lead.sample_map[59:61] == [0, 1] and lead.sample_map[119] == 2
    assert lead.volume_envelope.nodes == [(0, 127), (10, 64), (30, 0)] and lead.volume_envelope.curves == [0, 1, 0]
    smp = song.get_sample(1, 1)
    assert (smp.name, smp.loop_type, smp.repeat_point, smp.repeat_len) == ('packed', AMSSample.LOOP_FORWARD, 10, 190)
    assert song.get_sample(1, 2).is_16bit and song.get_sample(1, 2).waveform.typecode == 'h'
    assert song.get_sample(1, 3).waveform.tobytes() == WAVE
    assert list(song.get_sample(2, 1).waveform) == list(smp.waveform)       # the shadow plays the first's data
    cell = song.get_note_raw(0, 0, 0)
    assert (cell.period, cell.instrument_idx, cell.volume, cell.effect, cell.effect2) == ('C-4', 1, 40, '0F03', '0A02')
    cell = song.get_note_raw(0, 2, 1)
    assert (cell.volume, cell.effect, cell.effect2) == (20, '0C14', '0F90')      # a second volume: an effect
    cell = song.get_note_raw(0, 4, 2)
    assert (cell.effect, cell.effect2) == ('', '0EE2')                         # 0000 keeps its column
    assert song.get_note_raw(0, 6, 5).period == 'off'
    assert song.load_warnings and 'four effects' in song.load_warnings[0]


def test_the_note_range_and_v200_note_maps(tmp_path) -> None:
    keymap = bytes([0] * 48 + [1] * 48)                     # 2.00: 96 notes, C-1 to B-8
    inst = _instrument([_sample_v2(4), _sample_v2(4)], keymap=keymap, minor=0)
    song = _load(tmp_path, _v2([(4, {(0, 0): (2, 1, []), (1, 0): (121, 1, [])})], [0], [inst], bytes(8),
                               minor=0, tempo=(140, 0)))
    assert song.version == 0x200 and song.initial_tempo == 140
    assert song.instruments[0].sample_map[:12] == [0] * 12 and song.instruments[0].sample_map[60:62] == [1, 1]
    assert [song.get_note_raw(0, r, 0).period for r in (0, 1)] == ['C-0', 'B-9']
    song.set_sample_for_note(1, 'C-0', 2)
    with pytest.raises(ValueError, match="2.00"):
        song.save(str(tmp_path / 'x.ams'))
    song.set_sample_for_note(1, 'C-0', 1)
    _resave(tmp_path, song, 'v200.ams')
    song.version = 0x202                                    # 2.02 maps all 120 notes
    song.set_sample_for_note(1, 'C-0', 2)
    _resave(tmp_path, song)


# Saving -------------------------------------------------------------------------------------------

def test_an_unchanged_file_saves_byte_for_byte(tmp_path) -> None:
    for data in (_rich_v2(), _v1([{(0, 0): (36, 1, [(0x0F, 0x04)])}], [0], [(64, 0, 32, 0, b'one')], WAVE,
                                 description=b'one\x81two')):
        song = _load(tmp_path, data)
        song.get_song_duration()
        for smp in song._all_samples():
            smp.waveform                                     # decoding the samples keeps them as stored
        out = tmp_path / 'out.ams'
        song.save(str(out))
        assert out.read_bytes() == data


def test_a_new_song_round_trips(tmp_path) -> None:
    song = AMSSong()
    assert song.version == 0x202 and song.n_channels == 4 and song.patterns[0].n_rows == 64
    inst = song.new_instrument('lead')
    song.load_sample_from_raw(inst, [0.0, 0.5, -0.5, 0.25] * 20, 2, rate=22050, name='saw')
    song.load_sample_from_raw(inst, bytes(range(100)), 1, name='b')
    song.set_sample_map_range(inst, 2, 'C-5', 'B-9')
    song.set_volume_envelope(inst, [(0, 127), (10, 64), (30, 0)], sustain=1, loop=(0, 1), curves=[0, 1, 2])
    song.set_panning_envelope(inst, [(0, 0), (5, 255)], break_loop=True)
    song.set_instrument_fadeout(inst, 300)
    song.set_note(0, 0, 0, inst, 'C-4', '0F03', '0A0F', 20, effect3='0E60', effect4='0480')
    song.set_effect(0, 1, 2, '0F80', column='effect4')
    song.add_pattern(100)
    song.set_default_tempo(128.7)
    song.set_message('hello\n\n' + 'x' * 100)
    song.set_songname('demo')
    song.set_artist('me')
    song.set_channel_name(1, 'bass')
    song.set_pattern_name(1, 'second')
    assert song.message == 'hello\n\n' + 'x' * 74 + '\n' + 'x' * 26        # wrapped as the file stores it
    back = _resave(tmp_path, song)
    assert back.initial_tempo == 32947 / 256 and back.get_note_raw(0, 2, 1).effect4 == '0F80'


def test_the_shadow_instrument_shares_its_data_until_one_changes(tmp_path) -> None:
    data = _rich_v2()
    song = _load(tmp_path, data)
    copy = song.copy()
    copy.save(str(tmp_path / 'copy.ams'))
    assert (tmp_path / 'copy.ams').read_bytes() == data                 # a copy keeps sharing too
    song.set_sample_name(2, 1, 'renamed')                                # settings only: still a shadow
    out = tmp_path / 'a.ams'
    song.save(str(out))
    assert len(out.read_bytes()) == len(data) + 1
    song.get_sample(1, 1).waveform[0] = 99                               # the source changes: the shadow keeps
    back = _resave(tmp_path, song)                                       # its own (old) data
    assert back.get_sample(1, 1).waveform[0] == 99
    assert list(back.get_sample(2, 1).waveform) == list(_load(tmp_path, data).get_sample(2, 1).waveform)
    song = _load(tmp_path, data)
    song.get_sample(2, 1).waveform[5] = 7                                # the shadow changes: it stores its data
    back = _resave(tmp_path, song)
    assert back.get_sample(2, 1).waveform[5] == 7
    assert list(back.get_sample(1, 1).waveform) == list(_load(tmp_path, data).get_sample(1, 1).waveform)


def test_packed_samples_unpack_as_velvet_studio_does() -> None:
    rnd = random.Random(7)
    for _ in range(300):
        n, mark = rnd.randrange(0, 300), rnd.randrange(256)
        src = bytes(rnd.choice((mark, 0, 1, rnd.randrange(256))) for _ in range(rnd.randrange(0, 200)))
        assert _unpack(src, n, mark) == _reference_unpack(src, n, mark)


def test_packed_data_loads_and_changed_samples_are_saved_unpacked(tmp_path) -> None:
    data = _rich_v2()
    song = _load(tmp_path, data)
    start = data.index(struct.pack('<IIB', 300, 40, 0xE0))
    packed = data[start + 9:start + 49]
    assert song.get_sample(1, 1).waveform.tobytes() == _reference_unpack(packed, 300, 0xE0)
    wide = data[start + 49 + 9:start + 49 + 69]
    expected = array.array('h', _reference_unpack(wide, 200, 0x01))
    assert list(song.get_sample(1, 2).waveform) == list(expected)
    song.get_sample(1, 1).waveform[3] = 1
    back = _resave(tmp_path, song)
    assert list(back.get_sample(1, 1).waveform) == list(song.get_sample(1, 1).waveform)
    assert len((tmp_path / 'saved.ams').read_bytes()) > len(data)


def test_unchanged_cells_keep_their_commands_and_changed_ones_are_rewritten(tmp_path) -> None:
    song = _load(tmp_path, _rich_v2())
    song.set_effect(0, 0, 3, '0F05')                                     # the pattern changes
    back = _resave(tmp_path, song)
    assert back.get_note_raw(0, 6, 5).effect4 == '1108'
    assert back.load_warnings and 'four effects' in back.load_warnings[0]  # the fifth one is still there
    assert back.get_song_duration() == pytest.approx(song.get_song_duration())
    song.set_effect(0, 5, 6, '0401')                                     # the cell changes: four effects left
    back = _resave(tmp_path, song)
    assert not back.load_warnings


def test_unusual_entry_bytes_survive_a_neighbouring_edit(tmp_path) -> None:
    """Keep ignored bits and empty fields, even though a freshly written cell would omit them."""
    cells = {(0, 0): (50, 1, []), (1, 0): (0, 0, []), (2, 0): (122, 1, []),
             (3, 0): (None, 0, [(0x0F, 4), ('v', 11), (0, 0)])}
    rows = _rows(4, cells)
    unusual = bytes([rows[0] | 0x20]) + rows[1:]
    raw = _v2([(5, cells)], [0]).replace(rows, unusual)
    song = _load(tmp_path, raw)
    duration = song.get_song_duration()
    assert song.to_bytes() == raw and song.patterns[0]._stored_cells() is not None
    song.set_note(0, 0, 4, 1, 'D-4')
    assert unusual in song.to_bytes()
    assert _resave(tmp_path, song).get_song_duration() == pytest.approx(duration)


def test_v1_files(tmp_path) -> None:
    data = _v1([{(0, 0): (36, 1, [(0x0F, 0x04)]), (1, 6): (None, 0, [(0x0F, 0x02)])}, {}], [0, 1],
               [(64, 0, 32, 0, b'one'), (0, 0, 0, 1, b'')], WAVE, channels=4, description=b'hi\x85there')
    song = _load(tmp_path, data)
    assert song.version == 0x130 and song.n_channels == 4 and len(song.instruments) == 2
    assert song.get_note_raw(0, 0, 0).period == 'C-4' and song.get_sample(1, 1).repeat_len == 32
    assert song.message == 'hi     there' and song.load_warnings          # channel 6 is past the song's 4
    assert song.get_song_duration() == pytest.approx(128 * 4 * 2.5 / 125)     # channel 6's 0F02 does not play
    for edit in (lambda: song.set_instrument_name(1, 'x'), lambda: song.load_sample_from_raw(1, bytes(4), 1),
                 lambda: song.set_volume_envelope(1, [(0, 1), (2, 3)]), lambda: song.set_artist('me'),
                 lambda: song.set_sample_loop(1, 1, 0, 4, 'pingpong'), lambda: song.set_sample_relative_note(1, 1, 2),
                 lambda: song.add_pattern(32), lambda: song.set_default_speed(3), lambda: song.set_linear_slides(True),
                 lambda: song.set_pattern_break(0, 0, 0, 70), lambda: song.set_note(0, 0, 0, 1, 'B-1')):
        with pytest.raises(ValueError):
            edit()
    _resave(tmp_path, song)
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(8), 1, name='new')
    back = _resave(tmp_path, song)
    assert back.version == 0x130 and back.get_sample(3, 1).name == 'new'
    song.version = 0x202                                                 # now a Velvet Studio file
    song.set_instrument_name(1, 'named')
    back = _resave(tmp_path, song, 'v2.ams')
    assert back.version == 0x202 and back.instruments[0].name == 'named'
    assert back.get_song_duration() == pytest.approx(song.get_song_duration())
    back.version = 0x130                                                 # a name 1.x cannot store
    with pytest.raises(ValueError, match="1.x"):
        back.save(str(tmp_path / 'v1.ams'))
    back.set_instrument_name(1, '')
    assert _resave(tmp_path, back, 'v1.ams').version == 0x130


def test_version_conversions_check_what_the_version_stores(tmp_path) -> None:
    song = _load(tmp_path, _rich_v2())
    song.version = 0x201
    with pytest.raises(ValueError, match="whole tempos"):
        song.save(str(tmp_path / 'x.ams'))
    song.set_default_tempo(130)
    back = _resave(tmp_path, song)
    assert back.version == 0x201 and back.initial_tempo == 130 and back.get_sample(2, 1).waveform == \
        song.get_sample(2, 1).waveform
    with pytest.raises(ValueError):
        back.set_default_tempo(130.5)
    song.version = 0x300
    with pytest.raises(ValueError, match="version"):
        song.save(str(tmp_path / 'x.ams'))


def test_text_outside_ascii_warns_once_per_save(tmp_path) -> None:
    song = AMSSong()
    song.set_songname('café')
    song.set_artist('Müller')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _resave(tmp_path, song)
    assert [w for w in caught if 'code page 437' in str(w.message)] and len(caught) == 1
    assert load_song(str(tmp_path / 'saved.ams')).songname == 'café'
    song.set_artist('Muller')
    song.set_songname('snow ☃')
    with pytest.warns(UserWarning, match="saved as '\\?'"):
        song.save(str(tmp_path / 'snow.ams'))


# Editing ---------------------------------------------------------------------------------------

def test_four_effect_columns() -> None:
    song = AMSSong()
    song.set_effect(0, 0, 0, '0f06')
    song.set_effect(0, 0, 0, '0A01', column='effect3')
    song.set_effect2(0, 0, 0, '0000')
    song.set_effect_rc(0, 3, 1, '0F07', column='effect4')
    assert song.get_note_raw(0, 3, 1).effect4 == '0F07'
    cell = song.get_note_raw(0, 0, 0)
    assert (cell.effect, cell.effect2, cell.effect3, cell.effect4) == ('0F06', '', '0A01', '')
    for bad in ('0F6', '4000', 'zz00', 6):
        with pytest.raises((ValueError, TypeError)):
            song.set_effect(0, 0, 0, bad)
    with pytest.raises(ValueError, match="effect column"):
        song.set_effect(0, 0, 0, '0F06', column='effect5')
    with pytest.raises(ValueError, match="effect column"):
        MODSong().set_effect(0, 0, 0, 'F06', column='effect3')
    assert MODSong().set_effect(0, 0, 0, 'F06', column='effect') is None
    song.set_speed(0, 0, 1, 3)
    song.set_volume(0, 0, 1, 64, if_occupied='second_column')
    song.set_volume_slide(0, 0, 1, 2, if_occupied='second_column')
    song.set_vibrato(0, 0, 1, 4, 4, if_occupied='second_column')
    cell = song.get_note_raw(0, 1, 0)
    assert (cell.effect, cell.effect2, cell.effect3, cell.effect4) == ('0F03', '0C40', '0A20', '0444')
    with pytest.raises(ValueError, match="already holds 0F03 and 0C40 and 0A20 and 0444"):
        song.set_tremolo(0, 0, 1, 1, 1, if_occupied='second_column')
    with pytest.raises(ValueError, match="affects the whole song"):
        song.set_tempo(0, 0, 1, 140)                                     # the speed would go
    assert song.get_bpm(song.get_note_raw(0, 1, 0)) is None and song.get_ticks_per_row('0F03') == 3
    song.set_note(0, 2, 2, 0, '', effect4='0F99')
    assert song.get_bpm(song.get_note_raw(0, 2, 2)) == 0x99
    effects = [(e.row, e.channel, e.column, e.raw) for e in song.iter_effects()]
    assert (1, 0, 'effect4', '0444') in effects and (2, 2, 'effect4', '0F99') in effects
    view = next(song.iter_cells())
    assert (view.effect, view.effect2, view.effect3, view.effect4) == ('0F06', '', '0A01', '')
    assert repr(song.get_note_raw(0, 0, 0)) == '--- -- -- 0F06 ---- 0A01 ----'


def test_set_note_keeps_global_effects_and_writes_the_volume() -> None:
    song = AMSSong()
    inst = song.new_instrument()
    song.set_note(0, 0, 0, 0, '', '0F03', '0401', effect3='0B01')
    song.set_note(0, 0, 0, inst, 'c-4', '', '', 30, effect3='')
    cell = song.get_note_raw(0, 0, 0)
    assert (cell.period, cell.effect, cell.effect2, cell.effect3, cell.volume) == ('C-4', '0F03', '', '0B01', 30)
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, inst, 'C-4', volume=64)
    with pytest.raises(ValueError):
        song.set_note(0, 0, 0, 256, 'C-4')
    song.set_volume_column(0, 0, 0, 'volume', 63)
    assert cell.volume == 63
    song.set_volume_column(0, 0, 0, None)
    assert song.get_note_raw(0, 0, 0).volume == -1
    song.set_effect(0, 0, 2, '0401')
    song.set_volume(0, 0, 2, 64, if_occupied='volume_column')
    assert song.get_note_raw(0, 2, 0).volume == 32
    song.set_pattern_break(0, 0, 3, 12)
    song.set_pattern_break(0, 1, 3, 100)
    assert (song.get_note_raw(0, 3, 0).effect, song.get_note_raw(0, 3, 1).effect) == ('0D12', '1D64')


def test_instruments_samples_and_note_maps(tmp_path) -> None:
    song = AMSSong()
    inst = song.new_instrument('drums')
    for i in range(16):
        song.load_sample_from_raw(inst, bytes([i]) * 8, 1, name=f's{i}')
    with pytest.raises(ValueError, match="16 samples"):
        song.load_sample_from_raw(inst, bytes(4), 1)
    song.set_sample_map_all(inst, 1)
    song.set_sample_for_note(inst, 'D-3', 3)
    song.set_sample_for_note(inst, 0, 4)
    song.set_note(0, 0, 0, inst, 'D-3')
    song.set_note(0, 0, 1, inst, 'E-3')
    assert song.get_used_samples() == [1, 3]
    mapping = song.remove_unused_samples()
    assert mapping == {(1, 1): 1, (1, 3): 2, (1, 4): 3} and len(song.instruments[0].samples) == 3
    assert song.instruments[0].sample_map[0] == 2
    song.set_sample_loop(inst, 2, 2, 4, 'pingpong')
    song.set_sample_reverse(inst, 2, True)
    song.set_sample_relative_note(inst, 2, -12)
    song.set_sample_panning(inst, 2, 8)
    song.set_sample_finetune(inst, 2, -1)
    assert song.get_sample_loop_type(inst, 2) == 'pingpong' and song.get_sample(inst, 2).finetune == 15
    copy = song.duplicate_instrument(inst)
    song.copy_instruments_from(_load(tmp_path, _rich_v2()), [1, 2])
    assert len(song.instruments) == 4 and song.instruments[copy - 1].samples[1].reverse
    song.clear_envelope(3, 'volume')
    assert song.instruments[2].volume_envelope == AMSEnvelope()
    with pytest.raises(ValueError):
        song.set_volume_envelope(1, [(0, 1)] * 64)
    with pytest.raises(ValueError):
        song.set_volume_envelope(1, [(0, 1), (600, 2)])
    back = _resave(tmp_path, song)
    assert back.get_sample(3, 1).waveform == song.get_sample(3, 1).waveform
    assert isinstance(back.instruments[0], AMSInstrument) and isinstance(back.get_note_raw(0, 0, 0), AMSNote)
    song.sanitize_samples()
    song.validate_samples()


def test_limits() -> None:
    song = AMSSong()
    with pytest.raises(ValueError):
        song.set_n_channels(33)
    song.set_n_channels(32)
    with pytest.raises(ValueError):
        song.add_pattern(257)
    with pytest.raises(ValueError):
        song.add_pattern(0)
    song.add_pattern(256)
    song.add_pattern(1)
    for setter, bad in ((song.set_default_tempo, 31), (song.set_default_tempo, 256), (song.set_default_speed, 0),
                        (song.set_songname, 'x' * 31), (song.set_artist, 'x' * 31)):
        with pytest.raises(ValueError):
            setter(bad)
    with pytest.raises(ValueError):
        song.set_channel_name(0, 'x' * 12)
    with pytest.raises(ValueError):
        song.set_pattern_name(0, 'x' * 11)
    while len(song.instruments) < 255:
        song.new_instrument()
    with pytest.raises(ValueError):
        song.new_instrument()


def test_damaged_files_load_or_refuse(tmp_path) -> None:
    data = _rich_v2()
    variants = [data[:end] for end in range(0, len(data), 3)]
    v1 = _v1([{(0, 0): (36, 1, [(0x0F, 0x04)])}], [0], [(64, 0, 32, 1, b'one')], struct.pack('<IIB', 64, 20, 1)
             + bytes(range(20)))
    variants += [v1[:end] for end in range(0, len(v1), 2)]
    rnd = random.Random(149)
    for source in (data, v1):
        for _ in range(200):
            damaged = bytearray(source)
            for _ in range(rnd.randrange(1, 6)):
                damaged[rnd.randrange(7, len(source))] = rnd.randrange(256)
            variants.append(bytes(damaged))
    path = tmp_path / 'cut.ams'
    for variant in variants:
        path.write_bytes(variant)
        try:
            song = AMSSong()
            song.load(str(path))
        except NotImplementedError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.get_song_duration()
            for sample in song._all_samples():
                sample.waveform
            try:
                song.save(str(tmp_path / 'again.ams'))
            except ValueError:                   # a value the file holds but the tracker cannot
                continue


def test_huge_lengths_are_cut_to_the_file(tmp_path) -> None:
    inst = _instrument([_sample_v2(0x7FFFFFFF, flags=0x01), _sample_v2(0xFFFFFFF0, flags=0x04)])
    song = _load(tmp_path, _v2([(4, {})], [0], [inst], struct.pack('<IIB', 9, 20, 1) + bytes(20) + bytes(30)))
    assert song.get_sample(1, 1)._frame_count() == 20 * 85          # what 20 packed bytes can hold
    assert song.get_sample(1, 2)._frame_count() == 15               # the 30 bytes left
    assert len(song.load_warnings) == 2


# Timing --------------------------------------------------------------------------------------------

ROW = 6 * 2.5 / 125          # a row at speed 6, tempo 125


def _timed(cells, *, rows: int = 64, patterns: int = 1, tempo=125) -> float:
    """``cells``: ``[(pattern, channel, row, [effects])]``; the orders play the patterns once each."""
    song = AMSSong()
    song.set_n_channels(8)
    song.set_default_tempo(tempo)
    song.resize_pattern(0, rows)
    for _ in range(patterns - 1):
        song.add_pattern(rows)
    for pat, channel, row, effects in cells:
        effects = list(effects) + [''] * (4 - len(effects))
        song.set_note(pat, channel, row, 0, '', effects[0], effects[1], effect3=effects[2], effect4=effects[3])
    return song.get_song_duration()


@pytest.mark.parametrize("cells, expected", [
    ([(0, 0, 0, ['0F03', '0F50'])], 64 * 3 * 2.5 / 125),                       # the tempo ranks lower: dropped
    ([(0, 0, 0, ['0F50', '0F03'])], 64 * 3 * 2.5 / 125),                       # ... before or after the speed
    ([(0, 0, 0, ['0F03', '0F09'])], 64 * 9 * 2.5 / 125),                       # the later speed wins
    ([(0, 0, 0, ['0F03']), (0, 1, 0, ['0F09'])], 64 * 9 * 2.5 / 125),          # the rightmost channel wins
    ([(0, 0, 4, ['0F00'])], 64 * ROW),                                         # 0F00 does nothing
    ([(0, 0, 4, ['0F00', '0F03'])], 4 * ROW + 60 * 3 * 2.5 / 125),
    ([(0, 0, 3, ['0EE2']), (0, 0, 4, ['0EE3'])], 69 * ROW),                    # two row delays in a row
    ([(0, 3, 3, ['0EE3']), (0, 0, 3, ['0EE1'])], 65 * ROW),                    # the leftmost delay counts
    ([(0, 0, 3, ['0EE3', '0A02'])], 64 * ROW),                                 # the slide drops the delay
    ([(0, 0, 3, ['0A02', '0EE3'])], 64 * ROW),                                 # ... and the delay ranks lower
    ([(0, 0, 3, ['0EE1', '2D61'])], 64 * ROW + 1 * 2.5 / 125),                 # 2D61 turns it into a fine delay
])
def test_how_cells_play(cells, expected) -> None:
    assert _timed(cells) == pytest.approx(expected)


def test_tempo_slides_and_low_tempos() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 0, '', '0F60', '2D15')            # 2D-3F change the parameter: a tempo of 0x15
    rows = list(song.iter_playback_rows())                   # slides up by 5 on every tick but the first
    assert rows[1].tempo == 125 + 5 * 5
    song = AMSSong()
    song.initial_tempo = 20                                  # a header tempo below 32 plays as 32
    assert song.get_song_duration() == pytest.approx(64 * 6 * 2.5 / 32)


def test_breaks_jumps_and_loops() -> None:
    assert _timed([(0, 2, 3, ['0D12'])], patterns=2) == pytest.approx((4 + 52) * ROW)    # decimal row 12
    assert _timed([(0, 2, 3, ['1D12'])], patterns=2) == pytest.approx((4 + 46) * ROW)    # hex row 18
    assert _timed([(0, 2, 3, ['0D99'])], patterns=2) == pytest.approx((4 + 64) * ROW)    # past the end: row 0
    assert _timed([(0, 2, 8, ['0B01', '0D05'])], patterns=2) == pytest.approx((9 + 59) * ROW)
    assert _timed([(0, 2, 8, ['0D05', '0F02'])], patterns=2) == pytest.approx((9 + 59) * ROW)   # the speed goes
    loop = [(0, 0, 2, ['0E60']), (0, 0, 6, ['0E62'])]
    assert _timed(loop) == pytest.approx((64 + 10) * ROW)
    # a loop jumping back from a row with a row delay goes on one row after its start
    assert _timed(loop + [(0, 1, 6, ['0EE2'])]) == pytest.approx((64 + 2 + 2 * (4 + 2)) * ROW)
    # loops on two channels both run (Impulse Tracker's rules)
    assert _timed([(0, 0, 0, ['0E60']), (0, 1, 0, ['0E60']), (0, 1, 4, ['0E61']), (0, 0, 8, ['0E62'])]) == \
        pytest.approx(11.64, abs=0.002)
    # a jump on a row whose loop jumps back is taken; a break is not
    assert _timed([(0, 0, 0, ['0E60']), (0, 0, 8, ['0E62']), (0, 1, 8, ['0B01'])], patterns=2) == \
        pytest.approx(3 * (9 + 64) * ROW)                        # the loop count is not reset by the jump
    assert _timed([(0, 0, 0, ['0E60']), (0, 0, 8, ['0E62']), (0, 1, 8, ['0D10'])], patterns=2) == \
        pytest.approx((27 + 54) * ROW)
    # a finished loop's next start is the row after it: a loop end alone plays once the second time
    song = AMSSong()
    song.set_effect(0, 0, 63, '0E63')
    song.add_to_sequence(0)
    assert song.get_song_duration() == pytest.approx(5 * 64 * ROW)


def test_fractional_tempos() -> None:
    song = AMSSong()
    song.set_default_tempo(125.5)
    assert song.initial_tempo == 125.5
    assert song.get_song_duration() == pytest.approx(64 * 6 * 2.5 / 125.5)
    song.set_default_tempo(99.3)
    assert song.initial_tempo == round(99.3 * 256) / 256


def test_scale_volume_transpose_and_tempo() -> None:
    song = AMSSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(4), 1)
    song.set_note(0, 0, 0, inst, 'C-4', '0C40', '0A40', 30)
    song.scale_volume(0.5, instrument=inst)
    cell = song.get_note_raw(0, 0, 0)
    assert (cell.volume, cell.effect, cell.effect2) == (15, '0C20', '0A20')
    assert song.get_sample(inst, 1).volume in (63, 64)
    song.transpose(3)
    assert song.get_note_raw(0, 0, 0).period == 'D#4'
    before = song.get_song_duration()
    song.scale_tempo(2.0)
    assert song.get_song_duration() == pytest.approx(before / 2)


# Audit follow-ups (#198) ----------------------------------------------------------------------------

@pytest.mark.parametrize("sample, data", [
    (_sample_v2(100), bytes(range(1, 41))),                                       # the file ends inside it
    (_sample_v2(100, flags=0x01), struct.pack('<IIB', 100, 50, 0xE0) + bytes(range(1, 21))),   # packed, cut
    (_sample_v2(0x7FFFFFFF), bytes(range(1, 201))),                               # a length past the file
], ids=['unpacked', 'packed', 'huge length'])
def test_sample_data_cut_short_does_not_claim_what_is_saved_after_it(tmp_path, sample, data) -> None:
    song = _load(tmp_path, _v2([(4, {})], [0], [_instrument([sample])], data))
    first = song.get_sample_pcm(1, 1)
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes([5, 6, 7, 8]), 1)
    back = _resave(tmp_path, song)
    assert back.get_sample_pcm(1, 1) == first
    assert list(back.get_sample_pcm(inst, 1)) == [5, 6, 7, 8]


def test_packed_data_holds_85_frames_per_byte_after_its_header(tmp_path) -> None:
    inst = _instrument([_sample_v2(0x7FFFFFFF, flags=0x01)])
    song = _load(tmp_path, _v2([(4, {})], [0], [inst], struct.pack('<IIB', 9, 1000, 1) + bytes(20)))
    assert song.get_sample(1, 1)._frame_count() == 20 * 85


def test_a_pattern_name_cut_short_does_not_claim_the_rows(tmp_path) -> None:
    full = _v2([(4, {(0, 0): (N_C4, 0, [])}, 0x1F, b'first'), (4, {}, 0x1F, b'ABCDEFGHIJ')], [0, 1])
    song = _load(tmp_path, full[:full.index(b'ABCDEFGHIJ') + 3])          # the file ends inside the name
    assert song.get_pattern_name(1) == 'ABC'
    song.set_note(1, 0, 0, 0, 'C-4')
    back = _resave(tmp_path, song)
    assert back.get_note_raw(1, 0, 0).period == 'C-4'
    assert back.get_pattern_name(1) == 'ABC'


def test_unchanged_instruments_keep_their_stored_records(tmp_path) -> None:
    reserved = bytes([0, 0, 0, 1, 2]) + bytes([0, 0xA8, 64, 10, 0xF0, 32])   # reserved bits 3-7 of byte 1 set
    many = bytes([0, 0, 0, 0, 64]) + bytes([1, 0, 50]) * 64                    # past Velvet Studio's 63 points
    data = _v2([(4, {})], [0], [_instrument([_sample_v2(0)], envelope=reserved),
                               _instrument([_sample_v2(0)], envelope=many),
                               _instrument([_sample_v2(0)] * 17)])            # past Velvet Studio's 16 samples
    song = _load(tmp_path, data)
    assert len(song.get_instrument(2).volume_envelope.nodes) == 64
    path = tmp_path / 'same.ams'
    song.save(str(path))
    assert path.read_bytes() == data
    song.set_instrument_fadeout(1, 5)                    # an edited instrument is saved from what it holds
    song.save(str(path))
    assert path.read_bytes() != data
    assert load_song(str(path)).get_instrument(1).fadeout == 5


def test_channel_names_past_the_used_channels_are_kept(tmp_path) -> None:
    names = [b'chan %d' % ch for ch in range(32)]
    data = _v2([(4, {(0, 0): (N_C4, 0, [])}, 0x23, b'')], [0], channels=names)
    song = _load(tmp_path, data)
    assert song.n_channels == 4 and song.channel_names[31] == 'chan 31'
    path = tmp_path / 'same.ams'
    song.save(str(path))
    assert path.read_bytes() == data
    song.set_note(0, 1, 2, 0, 'D-4')
    assert _resave(tmp_path, song).channel_names == song.channel_names
    song.set_n_channels(2)                               # dropped channels lose their names
    assert _resave(tmp_path, song).channel_names == [n.decode() for n in names[:2]] + [''] * 30


def test_the_starting_tempo_fits_its_field(tmp_path) -> None:
    song = AMSSong()
    with pytest.raises(ValueError, match="255.996"):
        song.set_default_tempo(255.999)                  # 2.02: 8.8 bits, at most 65535 / 256
    song.set_default_tempo(65535 / 256)
    assert _resave(tmp_path, song).initial_tempo == 65535 / 256
    assert song.get_song_duration() == pytest.approx(64 * 6 * 2.5 * 256 / 65535)     # played as stored
    song.initial_tempo = 255.999
    with pytest.raises(ValueError, match="255.996"):
        song.save(str(tmp_path / 'x.ams'))
    song.version = 0x201
    song.initial_tempo = 255
    assert _resave(tmp_path, song).initial_tempo == 255
    with pytest.raises(ValueError, match="whole tempos"):
        song.set_default_tempo(255.5)
    with pytest.raises(ValueError, match="32-255"):
        song.set_default_tempo(256)


def test_scale_tempo_keeps_velvet_studio_fractions() -> None:
    song = AMSSong()
    song.set_default_tempo(255.5)
    song.scale_tempo(1.0)
    assert song.initial_tempo == 255.5
    song.scale_tempo(0.5)
    assert song.initial_tempo == 127.75
    with pytest.raises(ValueError, match="starting tempo"):
        song.scale_tempo(2.1)
    song.version = 0x201
    song.set_default_tempo(200)
    song.scale_tempo(0.75)
    assert song.initial_tempo == 150


def test_scale_tempo_writes_extremes_tracker_starting_tempo(tmp_path) -> None:
    song = AMSSong()
    song.version = 0x130
    song.set_note(0, 0, 0, 0, '', '0A02')                # a channel with an effect is not free
    before = song.get_song_duration()
    assert song.scale_tempo(1.5) == []
    assert song.initial_tempo == 125
    assert (song.get_note_raw(0, 0, 0).effect, song.get_note_raw(0, 0, 1).effect) == ('0A02', '0FBC')
    assert song.get_song_duration() == pytest.approx(before * 125 / 188)       # 187.5 rounded
    back = _resave(tmp_path, song)
    back.scale_tempo(0.5)                                # the first row sets the tempo: scaled in place
    assert [back.get_note_raw(0, 0, ch).effect for ch in range(3)] == ['0A02', '0F5E', '']
    full = AMSSong()
    full.version = 0x130
    full.set_n_channels(1)
    full.set_note(0, 0, 0, 0, '', '0F80', '0F03')        # the speed drops the tempo: row 0 sets none
    with pytest.raises(ValueError, match="free one"):
        full.scale_tempo(2.0)
    assert full.get_note_raw(0, 0, 0).effect == '0F80'   # nothing changed


def _with_missing(names: bool = False) -> bytes:
    """Patterns 0 (not in the orders) and 1 stored, and the file ends before pattern 2; orders 1, 2."""
    full = _v2([(64, {}, 0x1F, b'zero' if names else b''), (64, {}, 0x1F, b'one' if names else b''),
                (64, {}, 0x1F, b'')], [1, 2])
    return full[:-(4 + 3 + 64)]


def test_missing_patterns_follow_the_pattern_edits(tmp_path) -> None:
    song = _load(tmp_path, _with_missing())
    assert song.get_song_duration() == pytest.approx(64 * ROW)       # the missing pattern is not played
    assert song.remove_unused_patterns() == {1: 0, 2: 1}
    assert song.get_song_duration() == pytest.approx(64 * ROW)
    song.set_note(1, 0, 3, 0, 'C-4')                     # an edited one is played
    assert song.get_song_duration() == pytest.approx(128 * ROW)
    copy = song.copy()
    song.set_note(1, 0, 3, 0, '')
    assert copy.get_song_duration() == pytest.approx(128 * ROW)
    song = _load(tmp_path, _with_missing())
    song.duplicate_pattern(1)                            # a copy of it is a pattern of the song's own
    assert song.get_song_duration() == pytest.approx(128 * ROW)


def test_a_missing_pattern_is_named_once_written_into(tmp_path) -> None:
    song = _load(tmp_path, _with_missing())              # pattern 2 stands for one the file lacks (#269)
    with pytest.raises(ValueError, match="Pattern 2 stands for one the file lacks"):
        song.set_pattern_name(2, 'chorus')
    song.set_pattern_name(2, '')                         # no name: nothing to store
    assert song.get_pattern_name(2) == '' and song.get_song_duration() == pytest.approx(64 * ROW)
    song.set_note(1, 0, 0, 0, 'C-4')                     # written into: played, and its name is saved with it
    song.set_pattern_name(2, 'chorus')
    path = tmp_path / 'named.ams'
    song.save(str(path))
    back = load_song(str(path))
    assert back.get_pattern_name(2) == 'chorus' and back.get_song_duration() == pytest.approx(128 * ROW)


def test_remove_all_patterns_removes_their_names_and_placeholders(tmp_path) -> None:
    song = _load(tmp_path, _with_missing(names=True))
    assert song.pattern_names == ['zero', 'one']
    song.remove_all_patterns(sequence_only=True)
    assert song.pattern_names == ['zero', 'one']
    song.remove_all_patterns(sequence_only=False)
    assert song.pattern_names == []
    for _ in range(3):
        song.add_pattern()
    assert song.get_pattern_name(0) == ''
    assert song.get_song_duration() == pytest.approx(3 * 64 * ROW)


def test_extremes_tracker_checks_what_is_copied_or_added() -> None:
    v2 = AMSSong()
    inst = v2.new_instrument()
    v2.load_sample_from_raw(inst, bytes(8), 1)
    v2.set_sample_relative_note(inst, 1, 3)
    v2.set_note(0, 0, 0, 0, 'C-1')
    v1 = AMSSong()
    v1.version = 0x130
    with pytest.raises(ValueError, match="relative note"):
        v1.copy_instrument_from(v2, inst)
    with pytest.raises(ValueError, match="C-2 to B-9"):
        v1.copy_pattern_from(v2, 0)
    assert len(v1.patterns) == 1
    v1.new_instrument()
    reverse = AMSSample()
    reverse.reverse = True
    with pytest.raises(ValueError, match="reversed"):
        v1.add_sample(1, reverse)
    v1.load_sample_from_raw(1, bytes(8), 1)
    source = AMSSample()
    source.waveform = array.array('b', bytes(16))
    source.loop_type, source.repeat_point, source.repeat_len = AMSSample.LOOP_PINGPONG, 0, 8
    with pytest.raises(ValueError, match="ping-pong"):
        v1.replace_sample(1, 1, source, keep_tuning=True, keep_loop=False)
    source.reverse = True
    v1.replace_sample(1, 1, source, keep_tuning=False, keep_loop=True)    # neither is taken: accepted
    v1._build_file()


def test_scale_volume_scales_every_volume_slide() -> None:
    song = AMSSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(4), 1)
    song.set_note(0, 0, 0, inst, 'C-4', '0584', '0640', effect3='1A20', effect4='1EA8')
    song.set_note(0, 0, 1, inst, 'C-4', '1EB4', '150F', effect3='1607', effect4='0EA2')
    song.scale_volume(0.5, instrument=inst)
    row0, row1 = song.get_note_raw(0, 0, 0), song.get_note_raw(0, 1, 0)
    assert [getattr(row0, c) for c in ('effect', 'effect2', 'effect3', 'effect4')] == ['0542', '0620', '1A10', '1EA4']
    # 15xx / 16xx slide by (xx + 1) // 2, at most 8: 8 -> 4 is 1507, 4 -> 2 is 1603
    assert [getattr(row1, c) for c in ('effect', 'effect2', 'effect3', 'effect4')] == ['1EB2', '1507', '1603', '0EA1']


def test_set_volume_column_follows_if_occupied() -> None:
    song = AMSSong()
    with pytest.raises(ValueError, match="if_occupied"):
        song.set_volume_column(0, 0, 0, 'volume', 10, if_occupied='invalid')
    song.set_volume_column(0, 0, 0, 'volume', 10)
    with pytest.raises(ValueError, match="already holds"):
        song.set_volume_column(0, 0, 0, 'volume', 20, if_occupied='raise')
    song.set_volume_column(0, 0, 0, 'volume', 10, if_occupied='raise')
    with pytest.warns(DeprecationWarning):
        song.set_volume_column(pattern=0, channel=0, row=0, command='volume', value=5)
    assert song.get_note_raw(0, 0, 0).volume == 5


def test_extremes_tracker_message_length_is_checked(tmp_path) -> None:
    song = AMSSong()
    song.version = 0x130
    song.set_message(('ab' * 38 + '\n') * 900)
    with pytest.raises(ValueError, match="65535"):
        song.save(str(tmp_path / 'x.ams'))


def test_get_bpm_and_speed_read_what_plays() -> None:
    assert AMSSong.get_bpm(AMSNote(effect='0F80', effect2='0F03')) is None        # the speed drops the tempo
    assert AMSSong.get_ticks_per_row(AMSNote(effect='0F80', effect2='0F03')) == 3
    assert AMSSong.get_bpm(AMSNote(effect='0F80', effect2='0FA0')) == 0xA0        # the later tempo wins
    assert AMSSong.get_bpm(AMSNote(effect='0F60', effect2='2D15')) is None        # a tempo slide
    assert AMSSong.get_bpm(AMSNote(effect3='0F90')) == 0x90
    assert AMSSong.get_bpm('0F80') == 0x80 and AMSSong.get_ticks_per_row('0F06') == 6
    assert AMSSong.get_bpm('ZZZZ') is None and AMSSong.get_ticks_per_row('0F') is None


def test_bools_are_not_indices() -> None:
    song = AMSSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(4), 1)
    song.add_pattern()
    with pytest.raises(TypeError):
        song.get_pattern_name(True)
    with pytest.raises(TypeError):
        song.set_pattern_name(True, 'x')
    with pytest.raises(ValueError):
        song.set_volume_envelope(inst, [(0, 10), (True, 20)])


def test_sample_duration_counts_finetune() -> None:
    song = AMSSong()
    inst = song.new_instrument()
    song.load_sample_from_raw(inst, bytes(8363), 1, rate=8363)
    assert song.get_sample_duration(inst, 1) == pytest.approx(1.0)
    song.set_sample_finetune(inst, 1, -8)                # a semitone down: plays longer
    assert song.get_sample_duration(inst, 1) == pytest.approx(2 ** (1 / 12))
    song.set_sample_finetune(inst, 1, 4)
    song.set_sample_relative_note(inst, 1, -1)
    assert song.get_sample_duration(inst, 1) == pytest.approx(2 ** (0.5 / 12))


def test_clear_channel_notes_keeps_what_changes_a_kept_effect() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 0, 'C-4', '0F60', '2D15')     # a tempo slide (2D15 changes 0F60's parameter)
    song.set_note(0, 0, 1, 0, 'C-4', '0A02', '2D15', effect3='0B00', effect4='2E01')
    song.clear_channel_notes(0)
    first, second = song.get_note_raw(0, 0, 0), song.get_note_raw(0, 1, 0)
    assert (first.period, first.effect, first.effect2) == ('', '0F60', '2D15')
    assert (second.effect, second.effect2, second.effect3, second.effect4) == ('', '', '0B00', '2E01')


def test_extremes_tracker_saves_room_for_the_commands(tmp_path, monkeypatch) -> None:
    data = _v1([{(0, 0): (36, 1, [(0x0F, 0x04)])}], [0], [(0, 0, 0, 0, b'one')])
    song = _load(tmp_path, data)
    path = tmp_path / 'same.ams'
    song.save(str(path))
    assert path.read_bytes() == data
    song.set_note(0, 1, 1, 0, '', '0A01', '0F03', effect3='0B00')
    song.save(str(path))
    assert path.read_bytes()[9] >> 5 == 3                 # the most commands a cell has
    calls = []
    original = AMSSong._pattern_rows
    monkeypatch.setattr(AMSSong, '_pattern_rows', lambda self, pat: calls.append(pat) or original(self, pat))
    new = AMSSong()
    new.version = 0x130
    new.add_pattern()
    new.save(str(path))
    assert len(calls) == 2                               # each pattern encoded once


# #215 ----------------------------------------------------------------------------------------------

def _effects(song: AMSSong, row: int, channel: int = 0) -> tuple[str, ...]:
    cell = song.get_note_raw(0, row, channel)
    return (cell.effect, cell.effect2, cell.effect3, cell.effect4)


def test_clear_channel_notes_keeps_parameter_commands_across_empty_and_dropped_columns() -> None:
    # A 2D-3F changes the command holding the cell's effect slot: an empty column or a channel effect ranked
    # lower than that command (dropped when it plays) may sit between them.
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F60', effect2='', effect3='2D80')
    song.set_note(0, 0, 1, 1, 'C-4', effect='0F60', effect2='0110', effect3='2D80')
    song.set_note(0, 0, 2, 1, 'C-4', effect='0F60', effect2='2D70', effect3='', effect4='2E80')
    song.set_note(0, 0, 3, 1, 'C-4', effect='0110', effect2='0F60', effect3='2D80')     # the tempo outranks it
    song.set_note(0, 0, 4, 1, 'C-4', effect='0F60', effect2='0D00', effect3='2D02')     # the break's parameter
    before = song.get_song_duration()
    assert [song.get_bpm(song.get_note_raw(0, row, 0)) for row in range(4)] == [128] * 4
    song.clear_channel_notes(0)
    assert _effects(song, 0) == ('0F60', '', '2D80', '')
    assert _effects(song, 1) == ('0F60', '', '2D80', '')
    assert _effects(song, 2) == ('0F60', '2D70', '', '2E80')
    assert _effects(song, 3) == ('', '0F60', '2D80', '')
    assert _effects(song, 4) == ('0F60', '0D00', '2D02', '')
    assert [song.get_bpm(song.get_note_raw(0, row, 0)) for row in range(4)] == [128] * 4
    assert song.get_song_duration() == pytest.approx(before)
    assert [row.tempo for row in song.iter_playback_rows()][:3] == [128, 128, 128]


def test_clear_channel_notes_drops_parameter_commands_of_dropped_effects() -> None:
    song = AMSSong()
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F60', effect2='0A02', effect3='', effect4='2D15')
    song.set_note(0, 0, 1, 1, 'C-4', effect='', effect2='2D15')               # an empty slot: changes nothing
    song.set_note(0, 0, 2, 1, 'C-4', effect='0E60', effect2='0110', effect3='2D05')   # the portamento's
    song.clear_channel_notes(0)
    # 0A02 ranks below the tempo, so 2D15 changes the tempo: it stays.
    assert _effects(song, 0) == ('0F60', '', '', '2D15')
    assert _effects(song, 1) == ('', '', '', '')
    assert _effects(song, 2) == ('', '', '', '')     # the portamento held the slot: the loop start never played (#242)


def test_extremes_tracker_scale_tempo_with_a_tempo_slide_on_row_0() -> None:
    # Rendered with openmpt123: a tempo slide slides from the starting tempo, set on a channel before it (one
    # set after it on the row stops the slide).
    song = AMSSong()
    song.version = 0x102
    song.set_note(0, 1, 0, 1, 'C-4', effect='0F80', effect2='2D05')           # slides 5 down per tick
    before = song.get_song_duration()
    assert list(song.iter_playback_rows())[1].tempo == 125 - 5 * 5
    song.scale_tempo(1.5)
    assert _effects(song, 0, 0) == ('0FBC', '', '', '') and _effects(song, 0, 1) == ('0F80', '2D08', '', '')
    assert list(song.iter_playback_rows())[1].tempo == 188 - 5 * 8
    assert song.get_song_duration() == pytest.approx(before / (148 / 100), rel=0.002)
    song = AMSSong()                                     # no channel before the slide: refused
    song.version = 0x102
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F80', effect2='2D05')
    with pytest.raises(ValueError, match="slides the tempo on channel 0: free a channel left of it"):
        song.scale_tempo(1.5)
    assert _effects(song, 0) == ('0F80', '2D05', '', '') and _effects(song, 0, 1) == ('', '', '', '')
    song = AMSSong()                                     # a tempo set with 2D-3F: scaled where it is
    song.version = 0x102
    song.set_note(0, 0, 0, 1, 'C-4', effect='0F60', effect2='2D80')
    song.scale_tempo(1.5)
    assert _effects(song, 0) == ('0F60', '2DC0', '', '') and _effects(song, 0, 1) == ('', '', '', '')


def test_a_missing_pattern_written_into_stays_played_once_cleared(tmp_path) -> None:
    song = _load(tmp_path, _with_missing())              # orders 1, 2; the file ends before pattern 2
    assert song.get_effective_row_count(1) == 0
    song.set_note(1, 0, 3, 0, 'C-4')
    assert song.get_effective_row_count(1) == 64
    song.clear_pattern(1)
    assert song.get_effective_row_count(1) == 64 and song.get_song_duration() == pytest.approx(128 * ROW)
    song = _load(tmp_path, _with_missing())
    song.set_note(1, 0, 3, 0, 'C-4')
    song.set_note(1, 0, 3, 0, '')
    assert song.get_effective_row_count(1) == 64
    song = _load(tmp_path, _with_missing())              # an edit that leaves it empty changes nothing
    song.set_note(1, 0, 3, 0, '')
    assert song.get_effective_row_count(1) == 0
    song = _load(tmp_path, _with_missing())
    song.patterns[2].data[0][3].period = 'C-4'           # by hand: played while it holds something
    assert song.get_effective_row_count(1) == 64
    song.patterns[2].data[0][3].period = ''
    assert song.get_effective_row_count(1) == 0


def test_resize_to_the_rows_a_pattern_has_changes_nothing(tmp_path) -> None:
    # A loaded pattern stays as stored (no grid built), a missing pattern's placeholder stays missing (#269).
    full = _v2([(64, {}), (64, {}), (64, {})], [2, 1])
    song = _load(tmp_path, full)
    pat = song.patterns[song.pattern_seq[1]]
    assert pat._stored_cells() is not None
    song.resize_pattern(1, pat.n_rows)
    assert pat._stored_cells() is not None
    assert song.to_bytes() == full
    cut = _load(tmp_path, full[:-(4 + 3 + 64)])         # the file ends before pattern 2, which order 0 names
    before = cut.get_song_duration()
    cut.resize_pattern(0, cut.patterns[cut.pattern_seq[0]].n_rows)
    assert cut.get_song_duration() == pytest.approx(before)
