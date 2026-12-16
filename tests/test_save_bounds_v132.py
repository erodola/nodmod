"""v1.3.2 save bounds and loop round trips (#342, #344, #345): a value a file field cannot hold raises a
ValueError naming it; loops agree between ``get_sample_loop_type``, ``save()``, the reload and 8SVX files;
loaded loops and names are written back only while they still hold."""
from __future__ import annotations

import io
import struct
import warnings

import pytest

from nodmod import (DIGISong, IMFSong, ITSong, MEDSong, MPTMSong, MTMSong, OKTSong, PTMSong, S3MSong, STMSong,
                    STXSong, XMSong, load_song_from_bytes)
from nodmod import _iff8svx
from nodmod.types import EnvelopePoint


def _svx_loop(song, *addr) -> tuple[int, int]:
    out = io.BytesIO()
    song.save_sample(*addr, out, file_format='8svx')
    svx = _iff8svx.read(out.getvalue())
    return svx.loop_start, svx.loop_length


# ---- #342 item 1: OKT even negative loop start -------------------------------------------------------------

@pytest.mark.parametrize('start', [-2, -4, -128])
def test_okt_even_negative_loop_start_is_a_value_error(start) -> None:
    song = OKTSong()
    song.load_sample_from_raw([0.1] * 32, 1)
    song.set_sample_loop(1, 0, 8)
    song.get_sample(1).repeat_point = start
    with pytest.raises(ValueError, match="Sample 1 loop start"):
        song.to_bytes()


# ---- #342 item 2: MTM and DIGI finetune outside 0-15 -------------------------------------------------------

@pytest.mark.parametrize('cls', [MTMSong, DIGISong])
@pytest.mark.parametrize('value', [0x37, -1, 16])
def test_mtm_digi_finetune_outside_the_nibble_is_refused(cls, value) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 32, 1)
    song.get_sample(1).finetune = value
    with pytest.raises(ValueError, match=f"Sample 1 finetune {value} does not fit"):
        song.to_bytes()


@pytest.mark.parametrize('cls', [MTMSong, DIGISong])
def test_mtm_digi_finetune_in_range_round_trips(cls) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 32, 1)
    song.get_sample(1).finetune = 9
    assert load_song_from_bytes(song.to_bytes()).get_sample(1).finetune == 9


# ---- #342 item 4: XM envelope setters ----------------------------------------------------------------------

BAD_ENVELOPES = [
    dict(points=[(0.0, 0), (10.5, 64)]), dict(points=[(0, 0), (-1, 64)]), dict(points=[(0, 0), (10, -5)]),
    dict(points=[(0, 0), (10, 65)]), dict(points=[(0, 0), (10, '5')]), dict(points=[(0, 0), (70000, 1)]),
    dict(points=[(0, 0)] * 13), dict(points=[(5, 0), (4, 1)]),
    dict(points=[(0, 0), (10, 64)], loop=(0.0, 1.0)), dict(points=[(0, 0), (10, 64)], loop=(1, 0)),
    dict(points=[(0, 0), (10, 64)], loop=(0, 2)), dict(points=[(0, 0), (10, 64)], sustain=-1),
    dict(points=[(0, 0), (10, 64)], sustain=2), dict(points=[(0, 0), (10, 64)], sustain=0.0),
    dict(points=[(0, 0), (10, 64)], raw_type=-1), dict(points=[(0, 0), (10, 64)], raw_type=256),
    dict(points=[(0, 0), (10, 64)], raw_type=True), dict(points=[], sustain=0), dict(points=[], loop=(0, 0)),
]


def _xm_with_instrument() -> XMSong:
    song = XMSong()
    inst = song.new_instrument("a")
    song.load_sample_from_raw(inst, [0.1] * 32, 1)
    return song


@pytest.mark.parametrize('kind', ['volume', 'panning'])
@pytest.mark.parametrize('kwargs', BAD_ENVELOPES)
def test_xm_envelope_setters_refuse_what_save_cannot_write(kind, kwargs) -> None:
    song = _xm_with_instrument()
    song.set_volume_envelope(1, [(0, 32), (4, 16)], sustain=1) if kind == 'volume' else \
        song.set_panning_envelope(1, [(0, 32), (4, 16)], sustain=1)
    inst = song.get_instrument(1)
    before = (list(getattr(inst, f"{kind}_envelope")), getattr(inst, f"{kind}_sustain_point"),
              getattr(inst, f"{kind}_type"))
    with pytest.raises(ValueError):
        getattr(song, f"set_{kind}_envelope")(1, **kwargs)
    assert (list(getattr(inst, f"{kind}_envelope")), getattr(inst, f"{kind}_sustain_point"),
            getattr(inst, f"{kind}_type")) == before
    song.to_bytes()


def test_xm_envelope_sustain_bool_is_still_a_type_error() -> None:
    song = _xm_with_instrument()
    with pytest.raises(TypeError):
        song.set_volume_envelope(1, [(0, 0), (10, 64)], sustain=True)


def test_xm_envelope_setters_take_numpy_ints_and_store_ints() -> None:
    np = pytest.importorskip('numpy')
    song = _xm_with_instrument()
    song.set_volume_envelope(1, [(np.int16(0), np.int64(3)), EnvelopePoint(np.uint8(10), np.int32(64))],
                             sustain=np.int32(1), loop=(np.int8(0), 1), raw_type=np.uint8(7))
    inst = song.get_instrument(1)
    values = [inst.volume_sustain_point, inst.volume_loop_start, inst.volume_loop_end, inst.volume_type]
    values += [x for p in inst.volume_envelope for x in (p.frame, p.value)]
    assert all(type(v) is int for v in values)
    assert [(p.frame, p.value) for p in inst.volume_envelope] == [(0, 3), (10, 64)]
    loaded = load_song_from_bytes(song.to_bytes()).get_instrument(1)
    assert [(p.frame, p.value) for p in loaded.volume_envelope] == [(0, 3), (10, 64)]
    assert (loaded.volume_sustain_point, loaded.volume_loop_end, loaded.volume_type) == (1, 1, 7)


def test_xm_envelope_equal_ticks_are_taken() -> None:
    song = _xm_with_instrument()
    song.set_panning_envelope(1, [(0, 0), (0, 64), (5, 32)])
    assert len(song.get_instrument(1).panning_envelope) == 3


# ---- #342 item 5: header and instrument fields --------------------------------------------------------------

@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('field,value', [
    ('fadeout', 70000), ('fadeout', -1), ('global_volume', 256), ('midi_bank', 1 << 16),
    ('new_note_action', -1), ('pitch_pan_separation', 200), ('random_volume', 300), ('midi_channel', 256)])
def test_it_instrument_fields_are_value_errors_naming_the_instrument(cls, field, value) -> None:
    song = cls()
    song.set_instrument_mode(True)
    if not song.instruments:
        song.new_instrument("a")
    setattr(song.instruments[0], field, value)
    with pytest.raises(ValueError, match=f"Instrument 1 {field.replace('_', ' ')} {value} does not fit"):
        song.to_bytes()


@pytest.mark.parametrize('field', ['loop_start', 'sustain_end'])
def test_it_envelope_point_indices_are_value_errors(field) -> None:
    song = ITSong()
    song.set_instrument_mode(True)
    if not song.instruments:
        song.new_instrument("a")
    setattr(song.instruments[0].panning_envelope, field, 256)
    with pytest.raises(ValueError, match="Instrument 1 panning envelope"):
        song.to_bytes()


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('field', ['initial_speed', 'initial_tempo', 'global_volume', 'mix_volume',
                                   'highlight_minor', 'pitch_wheel_depth'])
@pytest.mark.parametrize('value', [-1, 256])
def test_it_header_bytes_are_value_errors(cls, field, value) -> None:
    if cls is MPTMSong and value == 256 and field in ('initial_tempo', 'highlight_minor'):
        pytest.skip("MPTM stores tempos past 255 and rows per beat past 255 elsewhere")
    song = cls()
    setattr(song, field, value)
    with pytest.raises(ValueError, match=f"Song {field.replace('_', ' ')}|Invalid (speed|tempo)"):   # (MPTM: per sequence)
        song.to_bytes()


def test_it_channel_tables_are_value_errors() -> None:
    song = ITSong()
    song.channel_volume[3] = 300
    with pytest.raises(ValueError, match="Song channel 4 volume 300"):
        song.to_bytes()


@pytest.mark.parametrize('field,value', [('volume_fadeout', 70000), ('volume_fadeout', -1), ('vibrato_rate', 256),
                                         ('volume_sustain_point', 256), ('panning_type', -1)])
def test_xm_instrument_fields_are_value_errors(field, value) -> None:
    song = _xm_with_instrument()
    setattr(song.get_instrument(1), field, value)
    with pytest.raises(ValueError, match=f"Instrument 1 {field.replace('_', ' ')} {value} does not fit"):
        song.to_bytes()


def test_xm_envelope_points_set_directly_are_value_errors() -> None:
    song = _xm_with_instrument()
    song.set_volume_envelope(1, [(0, 0), (10, 64)])
    song.get_instrument(1).volume_envelope[1].frame = 70000
    with pytest.raises(ValueError, match="Instrument 1 volume envelope point 1 tick 70000"):
        song.to_bytes()


@pytest.mark.parametrize('field', ['song_restart', 'default_speed', 'default_tempo', 'flags'])
def test_xm_header_fields_are_value_errors(field) -> None:
    song = XMSong()
    setattr(song, field, -1)
    with pytest.raises(ValueError, match=f"Song {field.replace('_', ' ')} -1"):
        song.to_bytes()


@pytest.mark.parametrize('field,value', [('flags', -1), ('flags', 1 << 16), ('initial_speed', 256),
                                         ('master_volume', -1), ('special', 1 << 16)])
def test_s3m_header_fields_are_value_errors(field, value) -> None:
    song = S3MSong()
    setattr(song, field, value)
    with pytest.raises(ValueError, match=f"Song {field.replace('_', ' ')} {value}"):
        song.to_bytes()


@pytest.mark.parametrize('cls,field,value', [(STMSong, 'version_major', 256), (OKTSong, 'initial_speed', -1),
                                             (PTMSong, 'version', 1 << 16)])
def test_other_header_fields_are_value_errors(cls, field, value) -> None:
    song = cls()
    setattr(song, field, value)
    with pytest.raises(ValueError, match=f"Song {field.replace('_', ' ')} {value}"):
        song.to_bytes()


def test_imf_envelope_point_indices_are_value_errors() -> None:
    song = IMFSong()
    song.new_instrument("a")
    song.get_instrument(1).filter_envelope.loop_end = 256
    with pytest.raises(ValueError, match="Instrument 1 filter envelope loop end 256"):
        song.to_bytes()


# ---- #345 item 1: a loaded loop the loader dropped stays dropped --------------------------------------------

def test_okt_dropped_loop_stays_dropped_when_the_sample_is_lengthened() -> None:
    okt = OKTSong()
    okt.load_sample_from_raw([0.1] * 64, 1)
    raw = bytearray(okt.to_bytes())
    struct.pack_into(">HH", raw, raw.find(b"SAMP") + 8 + 24, 10, 30)
    song = load_song_from_bytes(bytes(raw))
    assert song.get_sample_loop_type(1) == "none"
    assert song.to_bytes() == bytes(raw)              # untouched: the stored fields are kept
    song.set_sample_pcm(1, b"\x10\x20" * 50, sample_width=1)
    assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == "none"


def _digi_with_loop(start: int, length: int) -> tuple[bytes, DIGISong]:
    digi = DIGISong()
    digi.load_sample_from_raw([0.1] * 64, 1)
    raw = bytearray(digi.to_bytes())
    struct.pack_into(">I", raw, 300, start)
    struct.pack_into(">I", raw, 424, length)
    return bytes(raw), load_song_from_bytes(bytes(raw))


def test_digi_dropped_loop_stays_dropped_when_the_sample_is_lengthened() -> None:
    raw, song = _digi_with_loop(80, 20)
    assert song.get_sample_loop_type(1) == "none"
    assert song.to_bytes() == raw
    song.set_sample_pcm(1, b"\x10\x20" * 60, sample_width=1)
    assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == "none"


def test_digi_cut_loop_stays_cut_when_the_sample_is_lengthened() -> None:
    raw, song = _digi_with_loop(10, 100)
    smp = song.get_sample(1)
    assert (smp.repeat_point, smp.repeat_len) == (10, 54)
    assert song.to_bytes() == raw
    song.set_sample_pcm(1, b"\x10\x20" * 100, sample_width=1)
    smp = load_song_from_bytes(song.to_bytes()).get_sample(1)
    assert (smp.repeat_point, smp.repeat_len) == (10, 54)


# ---- #345 item 2: STM loop end at the 0xFFFF no-loop mark ---------------------------------------------------

def test_stm_loop_ending_at_frame_65535_is_refused() -> None:
    song = STMSong()
    song.load_sample_from_raw([0.1] * 65535, 1)
    song.set_sample_loop(1, 65000, 535)
    with pytest.raises(ValueError, match="no loop"):
        song.to_bytes()
    song.set_sample_loop(1, 65000, 534)
    assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == "forward"


# ---- #344 item 3: loops at the no-loop threshold agree everywhere -------------------------------------------

@pytest.mark.parametrize('cls,loop,on', [
    (MTMSong, (0, 4), False), (MTMSong, (0, 3), False), (MTMSong, (12, 4), False), (MTMSong, (0, 5), True),
    (MTMSong, (11, 5), True), (MEDSong, (15, 2), False), (MEDSong, (14, 2), True), (MEDSong, (15, 1), False),
    (DIGISong, (15, 1), True), (DIGISong, (0, 1), True)])
def test_loop_type_save_reload_and_8svx_agree(cls, loop, on) -> None:
    song = cls()
    song.load_sample_from_raw([0.1] * 16, 1)
    song.set_sample_loop(1, *loop)
    expected = 'forward' if on else 'none'
    assert song.get_sample_loop_type(1) == expected
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == expected
    assert (_svx_loop(song, 1)[1] > 0) == on


def test_mtm_16bit_loop_threshold_is_two_frames() -> None:
    song = MTMSong()
    song.load_sample_from_raw([0.1] * 16, 1)
    song.set_sample_pcm(1, b"\x00\x10" * 16, sample_width=2)
    for length, on in ((2, False), (3, True)):
        song.set_sample_loop(1, 0, length)
        expected = 'forward' if on else 'none'
        assert song.get_sample_loop_type(1) == expected
        assert load_song_from_bytes(song.to_bytes()).get_sample_loop_type(1) == expected


# ---- #344 item 4: names keep their stored bytes while unchanged ---------------------------------------------

def _patched(song, field_at: int, raw: bytes) -> bytes:
    data = bytearray(song.to_bytes())
    data[field_at:field_at + len(raw)] = raw
    return bytes(data)


@pytest.mark.parametrize('cls,width', [(S3MSong, 28), (ITSong, 26), (STMSong, 20), (STXSong, 20)])
def test_song_name_trailing_spaces_survive_an_untouched_save(cls, width) -> None:
    song = cls()
    song.songname = "abc"
    at = 4 if cls is ITSong else 0
    raw = b"abc  " + b"\x00" * (width - 5)
    data = _patched(song, at, raw)
    loaded = load_song_from_bytes(data)
    assert loaded.songname == "abc"
    assert loaded.to_bytes()[at:at + width] == raw
    loaded.songname = "abd"
    assert loaded.to_bytes()[at:at + width] == b"abd" + b"\x00" * (width - 3)


def test_s3m_sample_name_trailing_spaces_survive_an_untouched_save() -> None:
    song = S3MSong()
    song.load_sample_from_raw([0.1] * 32, 1)
    song.set_sample_name(1, "kick")
    data = song.to_bytes()
    at = data.find(b"kick")
    data = data[:at] + b"kick    " + data[at + 8:]
    loaded = load_song_from_bytes(data)
    assert loaded.get_sample(1).name == "kick"
    assert loaded.to_bytes() == data
    loaded.set_sample_name(1, "snare")
    assert b"snare\x00" in loaded.to_bytes()


def test_it_instrument_and_sample_names_keep_their_stored_bytes() -> None:
    song = ITSong()
    song.set_instrument_mode(True)
    if not song.instruments:
        song.new_instrument("a")
    song.instruments[0].name = "lead"
    data = song.to_bytes()
    at = data.find(b"lead")
    data = data[:at] + b"lead  " + data[at + 6:]
    loaded = load_song_from_bytes(data)
    assert loaded.instruments[0].name == "lead"
    assert loaded.to_bytes() == data


# ---- follow-ups: S3M internal fields, IT pattern and channel names, MTM message, MOD odd loops --------------

@pytest.mark.parametrize('field,value', [('instrument_count', 10 ** 9), ('instrument_count', -1)])
def test_s3m_instrument_count_is_a_value_error(field, value) -> None:
    song = S3MSong()
    setattr(song, field, value)
    with pytest.raises(ValueError, match=f"Song instrument count {value}"):
        song.to_bytes()


@pytest.mark.parametrize('value', [-1, 32])
def test_s3m_raw_channel_map_is_a_value_error(value) -> None:
    song = S3MSong()
    song.compact_to_raw_channel[0] = value
    with pytest.raises(ValueError, match=f"Song channel 1 raw channel {value}"):
        song.to_bytes()


def test_s3m_negative_pack_is_a_value_error() -> None:
    song = S3MSong()
    song.load_sample_from_raw([0.1] * 32, 1)
    song.get_sample(1).pack = -1
    with pytest.raises(ValueError, match="Sample 1 pack -1"):
        song.to_bytes()


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_it_pattern_and_channel_names_keep_their_stored_bytes(cls) -> None:
    song = cls()
    song.pattern_names = ["intro"]
    song.channel_names = ["drums"]
    data = song.to_bytes()
    for name in (b"intro", b"drums"):
        at = data.find(name)
        data = data[:at] + name + b"  " + data[at + len(name) + 2:]
    loaded = load_song_from_bytes(data)
    assert loaded.pattern_names[0] == "intro" and loaded.channel_names[0] == "drums"
    assert loaded.to_bytes() == data
    loaded.channel_names[0] = "bass"
    assert b"bass\x00" in loaded.to_bytes()


def test_mtm_message_keeps_trailing_spaces_on_an_untouched_save() -> None:
    song = MTMSong()
    song.message = "hello"
    data = song.to_bytes()
    at = data.find(b"hello")
    data = data[:at] + b"hello   " + data[at + 8:]
    loaded = load_song_from_bytes(data)
    assert loaded.message == "hello"
    assert loaded.to_bytes() == data


@pytest.mark.parametrize('loop', [(1, 6), (2, 7), (3, 5)])
def test_mod_odd_loops_are_refused(loop) -> None:
    from nodmod import MODSong
    song = MODSong()
    song.load_sample_from_raw([0.1] * 32, 1)
    with pytest.raises(ValueError, match="is not in whole words"):
        song.set_sample_loop(1, *loop)
    with pytest.raises(ValueError, match="is not in whole words"):
        song.set_sample_loop_bytes(1, *loop)
    smp = song.get_sample(1)
    smp.repeat_point, smp.repeat_len = loop
    with pytest.raises(ValueError, match="Sample 1 loop .* is not in whole words"):
        song.to_bytes()


def test_mod_loop_cut_by_new_data_is_made_whole_words() -> None:
    from nodmod import MODSong
    song = MODSong()
    song.load_sample_from_raw([0.1] * 32, 1)
    song.set_sample_loop(1, 4, 20)
    song.set_sample_pcm(1, b"\x10" * 15, sample_width=1)    # the loop is cut to (4, 11) by the new length
    smp = song.get_sample(1)
    assert smp.repeat_len % 2 == 0 and smp.repeat_point % 2 == 0
    song.to_bytes()


def test_soundtracker_mod_loop_start_in_bytes_may_be_odd() -> None:
    from nodmod import MODSong
    song = MODSong()
    song.load_sample_from_raw([0.1] * 32, 1)
    song._stk_version = 0     # a 15-sample Soundtracker module stores its loop starts in bytes
    song.set_sample_loop(1, 3, 6)
    with pytest.raises(ValueError, match="loop lengths are even"):
        song.set_sample_loop(1, 3, 5)
