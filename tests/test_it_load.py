"""IT (Impulse Tracker) loading tests on synthetic files built byte by byte."""
from __future__ import annotations

import random
import struct

import pytest

from nodmod import ITNote, ITSample, ITSong, Sample, detect_format, load_song, probe_file
from nodmod.itsong import _decompress_it_channel
from .test_helpers import assert_true


# ----------------------------------------------------------------------------
# builders

def _header(*, songname=b"Test song", orders=(0, 0xFF), n_ins=0, n_smp=0, n_pat=1,
            cwt=0x0214, cmwt=0x0214, flags=0x09, special=0x00, speed=6, tempo=125,
            msg_len=0, msg_off=0, pan=None, vol=None) -> bytearray:
    head = bytearray(0xC0)
    head[0:4] = b"IMPM"
    head[4:30] = songname.ljust(26, b"\x00")
    head[30], head[31] = 4, 16
    struct.pack_into("<8H", head, 0x20, len(orders), n_ins, n_smp, n_pat, cwt, cmwt, flags, special)
    struct.pack_into("<6B", head, 0x30, 128, 48, speed, tempo, 128, 0)
    struct.pack_into("<HI", head, 0x36, msg_len, msg_off)
    head[0x40:0x80] = bytes(pan if pan is not None else [32] * 64)
    head[0x80:0xC0] = bytes(vol if vol is not None else [64] * 64)
    return head + bytes(orders)


def build_it(*, patterns=(), samples=(), instruments=(), orders=None, extra_after_tables=b"",
             message=b"", **header_kw) -> bytes:
    """Assemble an IT file. ``patterns`` items are ``(n_rows, packed)`` or ``None`` (offset 0);
    ``samples`` items are ``(header80, data)``; ``instruments`` items are 554-byte blocks."""
    patterns = list(patterns) or [(64, b"\x00" * 64)]
    if orders is None:
        orders = tuple(range(len(patterns))) + (0xFF,)
    if message:
        header_kw.setdefault("special", 0)
        header_kw["special"] |= 0x01
    head = _header(orders=orders, n_ins=len(instruments), n_smp=len(samples), n_pat=len(patterns),
                   msg_len=len(message), **header_kw)
    table_pos = len(head)
    out = head + bytearray(4 * (len(instruments) + len(samples) + len(patterns))) + extra_after_tables
    ptrs = []
    for block in instruments:
        ptrs.append(len(out))
        out += block
    sample_headers = []
    for hdr, data in samples:
        ptrs.append(len(out))
        sample_headers.append(len(out))
        out += hdr
    for (hdr, data), hpos in zip(samples, sample_headers):
        struct.pack_into("<I", out, hpos + 0x48, len(out))
        out += data
    for pat in patterns:
        if pat is None:
            ptrs.append(0)
            continue
        n_rows, packed = pat
        ptrs.append(len(out))
        out += struct.pack("<HH4x", len(packed), n_rows) + packed
    struct.pack_into(f"<{len(ptrs)}I", out, table_pos, *ptrs)
    if message:
        struct.pack_into("<I", out, 0x38, len(out))
        out += message + b"\x00"
    return bytes(out)


def sample_header(*, flags=0x01, cvt=0x01, length=0, loop=(0, 0), sus=(0, 0), c5=8363, vol=64,
                  gvl=64, dfp=0x20, name=b"smp", vib=(0, 0, 0, 0)) -> bytes:
    h = bytearray(80)
    h[0:4] = b"IMPS"
    h[4:16] = b"file.raw".ljust(12, b"\x00")
    h[0x11], h[0x12], h[0x13] = gvl, flags, vol
    h[0x14:0x2E] = name.ljust(26, b"\x00")
    h[0x2E], h[0x2F] = cvt, dfp
    struct.pack_into("<6I", h, 0x30, length, loop[0], loop[1], c5, sus[0], sus[1])
    h[0x4C:0x50] = bytes(vib)
    return bytes(h)


def _envelope(flags, nodes, lpb=0, lpe=0, slb=0, sle=0) -> bytes:
    env = bytearray(82)
    env[0:6] = bytes([flags, len(nodes), lpb, lpe, slb, sle])
    for i, (tick, value) in enumerate(nodes):
        struct.pack_into("<bH", env, 6 + 3 * i, value, tick)
    return bytes(env)


def instrument_block(*, name=b"inst", keyboard=None, dfp=0x80 | 32, ifc=0x80 | 100, ifr=10,
                     volenv=None, panenv=None, pitchenv=None) -> bytes:
    b = bytearray(554)
    b[0:4] = b"IMPI"
    b[4:16] = b"inst.iti".ljust(12, b"\x00")
    struct.pack_into("<BBBHbBBBBBHB", b, 0x11, 3, 1, 2, 256, -8, 60, 100, dfp, 20, 10, 0x0214, 2)
    b[0x20:0x3A] = name.ljust(26, b"\x00")
    b[0x3A:0x3E] = bytes([ifc, ifr, 1, 5])
    struct.pack_into("<H", b, 0x3E, 0x0102)
    keyboard = keyboard or [(n, 1) for n in range(120)]
    for i, (note, smp) in enumerate(keyboard):
        b[0x40 + 2 * i], b[0x41 + 2 * i] = note, smp
    b[0x130:0x182] = volenv or _envelope(0, [])
    b[0x182:0x1D4] = panenv or _envelope(0, [])
    b[0x1D4:0x226] = pitchenv or _envelope(0, [])
    return bytes(b)


def write(tmp_path, data: bytes, name="song.it") -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def cell(channel: int, mask: int, *values: int) -> bytes:
    return bytes([(channel + 1) | 0x80, mask, *values])


# ----------------------------------------------------------------------------
# header, orders, message

def test_header_fields_orders_and_message(tmp_path) -> None:
    pan = [32] * 64
    pan[1] = 0x80 | 10  # disabled channel
    data = build_it(
        patterns=[(64, b"\x00" * 64), (32, b"\x00" * 32)],
        orders=(1, 0xFE, 0, 0xFF, 1),
        flags=0x0D | 0x10,
        speed=4,
        tempo=140,
        pan=pan,
        message=b"line one\rline two",
    )
    song = load_song(write(tmp_path, data), verbose=False)
    assert_true(isinstance(song, ITSong), "load_song should return ITSong")
    assert_true(song.songname == "Test song", "song name")
    assert_true((song.initial_speed, song.initial_tempo) == (4, 140), "speed/tempo")
    assert_true(song.uses_instruments and song.uses_linear_slides and song.uses_old_effects, "flags")
    assert_true(not song.uses_compatible_gxx, "Gxx flag")
    assert_true(song.pattern_seq == [1, 0], "skip 0xFE markers, stop at 0xFF")
    assert_true(song.order_list_raw == [1, 0xFE, 0, 0xFF, 1], "raw order list kept")
    assert_true([p.n_rows for p in song.patterns] == [64, 32], "variable row counts")
    assert_true(song.channel_panning[1] == 0x80 | 10, "raw channel panning kept")
    assert_true(song.message == "line one\nline two", "CR line breaks become newlines")
    assert_true(song.file_extension == "it", "extension")


def test_edit_history_and_midi_config(tmp_path) -> None:
    history = struct.pack("<H", 2) + b"\x01" * 8 + b"\x02" * 8
    midi = bytes(range(256)) * 19 + bytes(32)  # 4896 bytes
    data = build_it(special=0x02 | 0x08, extra_after_tables=history + midi)
    song = load_song(write(tmp_path, data), verbose=False)
    assert_true(song.edit_history == [b"\x01" * 8, b"\x02" * 8], "edit history entries")
    assert_true(song.midi_config == midi, "embedded MIDI configuration")


def test_edit_history_flag_without_room_is_ignored(tmp_path) -> None:
    # Old trackers set the history flag without writing it; the "count" would run into data.
    data = build_it(special=0x02)
    song = load_song(write(tmp_path, data), verbose=False)
    assert_true(song.edit_history == [], "bogus edit history must be ignored")


# ----------------------------------------------------------------------------
# patterns

def test_pattern_packing_with_mask_memory(tmp_path) -> None:
    row0 = (
        cell(0, 0x0F, 60, 2, 32, 1, 0x06)       # C-5, ins 2, v32, A06
        + cell(5, 0x01, 255)                      # note off on channel 5
        + b"\x00"
    )
    row1 = (
        bytes([1]) + bytes([])                    # channel 0, reuse mask 0x0F -> needs values
        + bytes([61, 3, 70, 20, 0x10])            # C#5, ins 3, a5 (fine vol up 5), T10
        + cell(2, 0xF0)                           # channel 2: last values (all zero/none yet)
        + b"\x00"
    )
    row2 = cell(0, 0xF0) + cell(3, 0x01, 254) + cell(4, 0x01, 200) + cell(6, 0x01, 253) + b"\x00"
    packed = row0 + row1 + row2 + b"\x00" * 13
    song = load_song(write(tmp_path, build_it(patterns=[(16, packed)])), verbose=False)
    pat = song.patterns[0]
    assert_true(song.n_channels == 6, "n_channels = highest channel with content + 1 (channel 6 only has note 253)")
    c = pat.data[0]
    assert_true((c[0].period, c[0].instrument_idx, c[0].vol_cmd, c[0].vol_val, c[0].effect) == ("C-5", 2, "v", 32, "A06"), "row 0")
    assert_true((c[1].period, c[1].instrument_idx, c[1].vol_cmd, c[1].vol_val, c[1].effect) == ("C#5", 3, "a", 5, "T10"), "row 1 with remembered mask")
    assert_true((c[2].period, c[2].instrument_idx, c[2].vol_cmd, c[2].vol_val, c[2].effect) == ("C#5", 3, "a", 5, "T10"), "row 2 repeats last values")
    assert_true(pat.data[5][0].period == "off", "255 = note off")
    assert_true(pat.data[3][2].period == "cut", "254 = note cut")
    assert_true(pat.data[4][2].period == "fade", "120-252 = note fade")
    assert_true(pat.data[2][1].is_empty(), "last-value reuse before any value leaves the cell empty")
    assert_true(repr(pat.data[3][2]) == "^^^ -- --- ---", "cut repr")


@pytest.mark.parametrize("raw,expected", [
    (0, ("v", 0)), (64, ("v", 64)), (65, ("a", 0)), (74, ("a", 9)), (75, ("b", 0)), (85, ("c", 0)),
    (95, ("d", 0)), (105, ("e", 0)), (115, ("f", 0)), (124, ("f", 9)), (125, ("", -1)),
    (128, ("p", 0)), (192, ("p", 64)), (193, ("g", 0)), (203, ("h", 0)), (212, ("h", 9)), (213, ("", -1)),
])
def test_volume_column_decoding(tmp_path, raw, expected) -> None:
    packed = cell(0, 0x04, raw) + b"\x00" * 64
    song = load_song(write(tmp_path, build_it(patterns=[(64, packed)])), verbose=False)
    note = song.patterns[0].data[0][0]
    assert_true((note.vol_cmd, note.vol_val) == expected, f"volume byte {raw}")


def test_missing_patterns_and_null_offsets(tmp_path) -> None:
    data = build_it(patterns=[None], orders=(0, 3, 0xFF))
    song = load_song(write(tmp_path, data), verbose=False)
    assert_true(len(song.patterns) == 1 and song.patterns[0].n_rows == 64, "a null offset is an empty 64-row pattern")
    assert_true(song.pattern_seq == [0, 3], "orders past the stored patterns are kept (OpenMPT skips them)")
    assert_true(sum(1 for _ in song.iter_rows()) == 64, "traversal skips the missing pattern")
    assert_true(song.n_channels == 1, "no notes at all -> one channel")


# ----------------------------------------------------------------------------
# samples

def _pcm8(values) -> bytes:
    return bytes(v & 0xFF for v in values)


def _pcm16(values, big=False) -> bytes:
    return struct.pack((">" if big else "<") + "h" * len(values), *values)


def test_uncompressed_sample_variants(tmp_path) -> None:
    wave = [0, 5, -5, 127, -128, 3]
    wave16 = [0, 1000, -1000, 32767, -32768, 7]
    deltas = [wave[0]] + [(b - a) for a, b in zip(wave, wave[1:])]
    samples = [
        (sample_header(length=6, cvt=0x01), _pcm8(wave)),                                   # signed 8
        (sample_header(length=6, cvt=0x00), bytes((v + 128) & 0xFF for v in wave)),        # unsigned 8
        (sample_header(flags=0x03, length=6, cvt=0x01), _pcm16(wave16)),                   # signed 16 LE
        (sample_header(flags=0x03, length=6, cvt=0x03), _pcm16(wave16, big=True)),         # big endian
        (sample_header(length=6, cvt=0x05), _pcm8(deltas)),                                # delta 8
        (sample_header(flags=0x00, length=6), b""),                                        # no data flag
    ]
    song = load_song(write(tmp_path, build_it(samples=samples)), verbose=False)
    got = [list(s.waveform) for s in song.samples]
    assert_true(got[0] == wave and got[1] == wave and got[4] == wave, "8-bit variants")
    assert_true(got[2] == wave16 and got[3] == wave16, "16-bit variants")
    assert_true(got[5] == [] and not song.samples[5].has_data, "sample without data flag is empty")
    assert_true(song.samples[2].waveform.typecode == "h", "16-bit samples use array('h')")


def test_sample_header_fields_and_loops(tmp_path) -> None:
    hdr = sample_header(flags=0x01 | 0x10 | 0x20 | 0x80, length=100, loop=(10, 90), sus=(20, 30),
                        c5=22050, vol=40, gvl=50, dfp=0x80 | 48, name=b"lead", vib=(1, 2, 3, 2))
    song = load_song(write(tmp_path, build_it(samples=[(hdr, bytes(100))])), verbose=False)
    s = song.get_sample(1)
    assert_true((s.name, s.filename, s.c5speed, s.volume, s.global_volume) == ("lead", "file.raw", 22050, 40, 50), "fields")
    assert_true((s.panning, s.use_panning) == (48, True), "sample panning flag")
    assert_true((s.repeat_point, s.repeat_len, s.loop_type) == (10, 80, Sample.LOOP_FORWARD), "loop")
    assert_true((s.sustain_loop_start, s.sustain_loop_len, s.sustain_loop_type) == (20, 10, Sample.LOOP_PINGPONG), "sustain loop")
    assert_true((s.vibrato_speed, s.vibrato_depth, s.vibrato_rate, s.vibrato_type) == (1, 2, 3, 2), "vibrato")


def test_dormant_loop_points_are_kept(tmp_path) -> None:
    hdr = sample_header(length=50, loop=(5, 45))
    s = load_song(write(tmp_path, build_it(samples=[(hdr, bytes(50))])), verbose=False).get_sample(1)
    assert_true((s.repeat_point, s.repeat_len, s.loop_type) == (5, 40, Sample.LOOP_NONE), "disabled loop keeps its points")


def test_stereo_samples_and_old_stereo_flag(tmp_path) -> None:
    left, right = [1, 2, 3], [-1, -2, -3]
    hdr = sample_header(flags=0x05, length=3)
    song = load_song(write(tmp_path, build_it(samples=[(hdr, _pcm8(left + right))])), verbose=False)
    s = song.get_sample(1)
    assert_true(s.is_stereo and list(s.waveform) == left and list(s.waveform_right) == right, "stereo split")
    # Files made with IT < 2.14 may carry a stale stereo flag: treat the sample as mono.
    old = load_song(write(tmp_path, build_it(samples=[(hdr, _pcm8(left + right))], cwt=0x0200), "old.it"), verbose=False)
    s = old.get_sample(1)
    assert_true(not s.is_stereo and s.waveform_right is None and list(s.waveform) == left, "old stereo flag ignored")


# -- compressed samples ------------------------------------------------------

class _BitWriter:
    def __init__(self) -> None:
        self.bits: list[int] = []

    def write(self, value: int, n: int) -> None:
        self.bits.extend((value >> i) & 1 for i in range(n))

    def to_bytes(self) -> bytes:
        out = bytearray()
        for i in range(0, len(self.bits), 8):
            out.append(sum(bit << j for j, bit in enumerate(self.bits[i:i + 8])))
        return bytes(out)


def _encode_block(values: list[int], is_16bit: bool, it215: bool, rng: random.Random) -> bytes:
    """Reference IT 2.14/2.15 encoder for tests: picks random legal widths per value."""
    if is_16bit:
        def_w, fetch_a, lower_b, upper_b, bits = 17, 4, -8, 7, 16
    else:
        def_w, fetch_a, lower_b, upper_b, bits = 9, 3, -4, 3, 8
    mask = (1 << bits) - 1
    w = _BitWriter()
    width = def_w
    prev = prev_d = 0
    for value in values:
        d = (value - prev) & mask
        prev = value
        if it215:
            v, prev_d = (d - prev_d) & mask, d
        else:
            v = d
        signed = v - (1 << bits) if v & (1 << (bits - 1)) else v

        def fits(n: int) -> bool:
            if n >= def_w:
                return True
            if not -(1 << (n - 1)) <= signed < (1 << (n - 1)):
                return False
            raw, top = signed & ((1 << n) - 1), 1 << (n - 1)
            if n <= 6:
                return raw != top
            return not (top + lower_b <= raw <= top + upper_b)

        candidates = [n for n in range(1, def_w + 1) if fits(n)]
        target = rng.choice(candidates[:3] + [def_w])
        if target != width:
            top = 1 << (width - 1)
            code = target - 1 if target < width else target - 2
            if width <= 6:
                w.write(top, width)
                w.write(code, fetch_a)
            elif width < def_w:
                w.write(top + lower_b + code, width)
            else:
                w.write(top | (target - 1), width)
            width = target
        if width == def_w:
            w.write(v, def_w)
        else:
            w.write(signed & ((1 << width) - 1), width)
    block = w.to_bytes()
    return struct.pack("<H", len(block)) + block


def _encode_channel(values, is_16bit, it215, rng) -> bytes:
    per_block = 0x4000 if is_16bit else 0x8000
    return b"".join(_encode_block(values[i:i + per_block], is_16bit, it215, rng) for i in range(0, len(values), per_block))


@pytest.mark.parametrize("is_16bit", [False, True])
@pytest.mark.parametrize("it215", [False, True])
def test_compressed_decoder_matches_reference_encoder(is_16bit: bool, it215: bool) -> None:
    rng = random.Random(1234)
    bits = 16 if is_16bit else 8
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    values, x = [], 0
    for i in range(0x8000 + 777 if not is_16bit else 0x4000 + 777):  # spans two blocks
        step = rng.choice([0, 1, 3, 20, 100, 1 << (bits - 2), 1 << bits])
        x = max(lo, min(hi, x + rng.randint(-step, step)))
        values.append(x)
    stream = _encode_channel(values, is_16bit, it215, rng)
    decoded, end = _decompress_it_channel(stream + b"\xAA\xBB", 0, len(values), is_16bit, it215)
    assert_true(list(decoded) == values, "decoded samples must match the encoded ones")
    assert_true(end == len(stream), "decoder must stop after the sample's blocks")


def test_compressed_sample_in_file_including_stereo(tmp_path) -> None:
    rng = random.Random(7)
    left = [rng.randint(-2000, 2000) for _ in range(500)]
    right = [rng.randint(-30000, 30000) for _ in range(500)]
    stereo = _encode_channel(left, True, True, rng) + _encode_channel(right, True, True, rng)
    mono8 = [rng.randint(-100, 100) for _ in range(300)]
    samples = [
        (sample_header(flags=0x01 | 0x02 | 0x04 | 0x08, cvt=0x05, length=500), stereo),
        (sample_header(flags=0x01 | 0x08, cvt=0x01, length=300), _encode_channel(mono8, False, False, rng)),
    ]
    path = write(tmp_path, build_it(samples=samples))
    song = load_song(path, verbose=False)
    a, b = song.get_sample(1), song.get_sample(2)
    assert_true(list(a.waveform) == left and list(a.waveform_right) == right and a.was_compressed, "IT215 16-bit stereo")
    assert_true(list(b.waveform) == mono8 and b.waveform.typecode == "b", "IT214 8-bit mono")
    assert_true(probe_file(path).metadata["compressed_samples"] == 2, "probe counts compressed samples")


def test_truncated_compressed_block_is_silent_not_an_error() -> None:
    rng = random.Random(3)
    values = [rng.randint(-50, 50) for _ in range(200)]
    stream = _encode_channel(values, False, False, rng)
    decoded, _ = _decompress_it_channel(stream[:-20], 0, len(values), False, False)
    assert_true(len(decoded) == len(values), "length is preserved")
    assert_true(decoded[-1] == 0, "the undecodable tail is silent")


def test_adpcm_samples_are_rejected(tmp_path) -> None:
    path = write(tmp_path, build_it(samples=[(sample_header(length=4, cvt=0xFF), bytes(4))]))
    result = probe_file(path)
    assert_true(not result.supported and "ADPCM" in result.errors[0], "probe reports ADPCM as unsupported")
    with pytest.raises(NotImplementedError, match="ADPCM"):
        load_song(path, verbose=False)


# ----------------------------------------------------------------------------
# instruments

def test_new_format_instrument(tmp_path) -> None:
    keyboard = [(n, 1 if n < 60 else 2) for n in range(120)]
    keyboard[0] = (200, 1)  # invalid target note falls back to the key itself
    inst = instrument_block(
        name=b"Piano", keyboard=keyboard,
        volenv=_envelope(0x01 | 0x02, [(0, 64), (10, 32), (20, 0)], lpb=0, lpe=1),
        panenv=_envelope(0x01, [(0, -32), (5, 32)]),
        pitchenv=_envelope(0x80 | 0x01, [(0, 0), (8, -10)]),
    )
    song = load_song(write(tmp_path, build_it(instruments=[inst], flags=0x0D)), verbose=False)
    i = song.get_instrument(1)
    assert_true((i.name, i.filename) == ("Piano", "inst.iti"), "names")
    assert_true((i.new_note_action, i.duplicate_check_type, i.duplicate_check_action, i.fadeout) == (3, 1, 2, 256), "NNA/DCT/DCA/fadeout")
    assert_true((i.pitch_pan_separation, i.pitch_pan_center, i.global_volume) == (-8, 60, 100), "pitch-pan, global volume")
    assert_true((i.panning, i.use_panning) == (32, False), "dfp bit 7 means 'do not use panning'")
    assert_true((i.random_volume, i.random_panning) == (20, 10), "random variation")
    assert_true((i.filter_cutoff, i.use_filter_cutoff, i.filter_resonance, i.use_filter_resonance) == (100, True, 10, False), "filter")
    assert_true((i.midi_channel, i.midi_program, i.midi_bank) == (1, 5, 0x0102), "MIDI")
    assert_true(i.keyboard[0] == (0, 1) and i.keyboard[59] == (59, 1) and i.keyboard[60] == (60, 2), "keyboard")
    v = i.volume_envelope
    assert_true(v.enabled and v.loop and not v.sustain_loop and v.nodes == [(0, 64), (10, 32), (20, 0)], "volume envelope")
    assert_true(i.panning_envelope.nodes == [(0, -32), (5, 32)], "signed panning values")
    assert_true(i.pitch_envelope.filter and i.pitch_envelope.enabled, "filter envelope flag")


def test_old_format_instrument(tmp_path) -> None:
    b = bytearray(554)
    b[0:4] = b"IMPI"
    b[0x11:0x16] = bytes([0x01 | 0x02 | 0x04, 0, 1, 5, 6])   # env on/loop/sustain; sustain out of range
    struct.pack_into("<HBBHB", b, 0x18, 20, 2, 1, 0x0100, 1)
    b[0x20:0x3A] = b"Old".ljust(26, b"\x00")
    for i in range(120):
        b[0x40 + 2 * i], b[0x41 + 2 * i] = i, 1
    nodes = [(0, 64), (4, 40), (9, 0)]
    for i, (tick, value) in enumerate(nodes):
        b[0x1F8 + 2 * i], b[0x1F9 + 2 * i] = tick, value
    b[0x1F8 + 2 * len(nodes)] = 0xFF
    song = load_song(write(tmp_path, build_it(instruments=[bytes(b)], flags=0x0D, cmwt=0x0100)), verbose=False)
    i = song.get_instrument(1)
    assert_true(i._old_format and i.name == "Old", "old format detected")
    assert_true((i.fadeout, i.new_note_action, i.duplicate_check_type) == (40, 2, 1), "old fields converted")
    env = i.volume_envelope
    assert_true(env.nodes == nodes and env.enabled and env.loop, "nodes end at tick 0xFF")
    assert_true(not env.sustain_loop, "sustain loop past the last node is disabled")


# ----------------------------------------------------------------------------
# API behaviour

def _instrument_mode_song(tmp_path) -> ITSong:
    keyboard = [(n, 1 if n < 60 else 2) for n in range(120)]
    inst = instrument_block(keyboard=keyboard)
    samples = [(sample_header(length=4), bytes(4)), (sample_header(length=4), bytes(4))]
    packed = (
        cell(0, 0x03, 48, 1) + b"\x00"       # C-4 ins 1 -> sample 1
        + cell(0, 0x01, 72) + b"\x00"         # C-6, no instrument -> latched 1 -> sample 2
        + cell(0, 0x01, 254) + b"\x00"        # note cut: never takes the latch
        + b"\x00" * 61
    )
    return load_song(write(tmp_path, build_it(patterns=[(64, packed)], instruments=[inst], samples=samples, flags=0x0D)), verbose=False)


def test_instrument_memory_and_used_resources(tmp_path) -> None:
    song = _instrument_mode_song(tmp_path)
    assert_true(song.get_note(0, 1, 0).instrument_idx == 1, "note without instrument resolves to latch")
    assert_true(song.get_note_raw(0, 1, 0).instrument_idx == 0, "raw cell unchanged")
    assert_true(song.get_note(0, 2, 0).instrument_idx == 0, "note cut does not take the latch")
    assert_true(song.get_used_instruments() == [1], "used instruments")
    assert_true(song.get_used_samples() == [1, 2], "keyboard maps C-4 and C-6 to samples 1 and 2")
    assert_true(song.get_used_samples(resolved=False) == [1], "raw view only sees the explicit instrument")


def test_sample_mode_used_resources(tmp_path) -> None:
    samples = [(sample_header(length=4), bytes(4))] * 3
    packed = cell(0, 0x03, 60, 3) + b"\x00" + cell(0, 0x01, 61) + b"\x00" * 63
    song = load_song(write(tmp_path, build_it(patterns=[(64, packed)], samples=samples)), verbose=False)
    assert_true(not song.uses_instruments, "sample mode")
    assert_true(song.get_used_samples() == [3] and song.get_used_instruments() == [], "sample-mode used resources")


def test_set_note_keeps_volume_column_and_structural_effect() -> None:
    song = ITSong()
    song.set_note(0, 0, 0, 1, "C-5", "A06", vol_cmd="v", vol_val=40)
    song.set_note(0, 0, 0, 2, "D-5")
    note = song.get_note_raw(0, 0, 0)
    assert_true(isinstance(note, ITNote), "ITNote cells")
    assert_true((note.instrument_idx, note.period, note.effect, note.vol_cmd, note.vol_val) == (2, "D-5", "A06", "v", 40), "kept values")
    song.clear_note(0, 0, 0)
    assert_true(isinstance(song.get_note_raw(0, 0, 0), ITNote), "clear_note keeps the IT note type")


def test_note_index_covers_it_range() -> None:
    assert_true(ITSong.note_index("C-0") == 0 and ITSong.note_index("B-9") == 119, "IT note range")
    with pytest.raises(ValueError):
        ITSong.note_index("off")


def test_detection_and_probe(tmp_path) -> None:
    path = write(tmp_path, build_it(), "noext.bin")
    assert_true(detect_format(path) == "it", "IMPM signature detects IT regardless of extension")
    result = probe_file(path)
    assert_true(result.supported and result.loader == "ITSong", "probe")
    assert_true(isinstance(load_song(path, verbose=False), ITSong), "load_song dispatch")


def test_new_song_defaults() -> None:
    song = ITSong()
    assert_true((song.n_channels, len(song.patterns), song.pattern_seq) == (16, 1, [0]), "defaults")
    song.n_channels = 4
    assert_true(song.patterns[0].n_channels == 4, "channel resize")
    assert_true(song.add_pattern(200) == 1 and song.patterns[1].n_rows == 200, "variable rows")
    with pytest.raises(ValueError):
        song.add_pattern(0)
    copied = song.copy()
    assert_true(copied is not song and copied.patterns[1].n_rows == 200, "copy")


def test_huge_claimed_sample_length_is_capped() -> None:
    """A corrupt header claiming more frames than OpenMPT allows is cut to OpenMPT's limit."""
    from nodmod.itsong import _MAX_SAMPLE_LENGTH
    decoded, _ = _decompress_it_channel(b"", 0, 1000, False, False)
    assert_true(len(decoded) == 1000 and not any(decoded), "missing data is silent")
    assert_true(_MAX_SAMPLE_LENGTH == 0x10000000, "OpenMPT's limit")


def test_compressed_samples_are_decoded_when_first_read(tmp_path) -> None:
    import copy
    import pickle
    rng = random.Random(8)
    left = [rng.randint(-2000, 2000) for _ in range(400)]
    right = [rng.randint(-2000, 2000) for _ in range(400)]
    stereo = _encode_channel(left, True, True, rng) + _encode_channel(right, True, True, rng)
    samples = [(sample_header(flags=0x01 | 0x02 | 0x04 | 0x08, cvt=0x05, length=400), stereo)]
    path = write(tmp_path, build_it(samples=samples))
    song = load_song(path, verbose=False)
    smp = song.get_sample(1)
    assert_true('_pending' in vars(smp), "not decoded by load")
    assert_true(smp.length == 400 and smp.has_data and song.view().n_samples == 1, "length known without decoding")
    assert_true(song.get_sample_duration(1) == 400 / song.get_sample_rate(1), "duration known without decoding")
    assert_true('_pending' in vars(smp), "still not decoded")
    # Copies, pickles and diffs see the same data.
    for other in (copy.deepcopy(song), song.copy(), pickle.loads(pickle.dumps(song))):
        assert_true(list(other.get_sample(1).waveform_right) == right, "copy decodes")
        assert_true(song.diff(other) == [], "no differences")
    # Replacing one channel before reading keeps the other as loaded.
    smp.waveform_right = smp.waveform_right[:0] + smp.waveform_right
    fresh = load_song(path, verbose=False).get_sample(1)
    fresh.waveform_right = None
    assert_true(list(fresh.waveform) == left, "left kept")
    # Saving writes the decoded data.
    out = str(tmp_path / "saved.it")
    load_song(path, verbose=False).save(out)
    back = load_song(out, verbose=False).get_sample(1)
    assert_true(list(back.waveform) == left and list(back.waveform_right) == right, "saved")


def test_names_after_an_embedded_midi_config_are_read(tmp_path) -> None:
    """Pattern and channel names follow the 4896-byte MIDI configuration (they were read from inside it)."""
    pnam = b"PNAM" + struct.pack("<I", 32) + b"intro".ljust(32, b"\x00")
    cnam = b"CNAM" + struct.pack("<I", 20) + b"bass".ljust(20, b"\x00")
    data = build_it(special=0x08, extra_after_tables=bytes(4896) + pnam + cnam)
    song = load_song(write(tmp_path, data), verbose=False)
    assert song.pattern_names[0] == "intro" and song.channel_names[0] == "bass"
    assert song.midi_config == bytes(4896)
    out = tmp_path / "again.it"
    song.save(str(out))
    again = load_song(str(out))
    assert again.pattern_names[0] == "intro" and again.channel_names[0] == "bass"


def test_opl_samples_are_kept(tmp_path) -> None:
    """OpenMPT's OPL (FM) samples keep their 12-byte patch through a save; they have no waveform."""
    patch = bytes(range(1, 13))
    data = build_it(samples=[(sample_header(cvt=0x40, length=12, name=b"fm"), patch)])
    song = load_song(write(tmp_path, data), verbose=False)
    assert song.samples[0].opl_patch == patch and len(song.samples[0].waveform) == 0
    first, second = tmp_path / "a.it", tmp_path / "b.it"
    song.save(str(first))
    saved = first.read_bytes()
    n_orders = struct.unpack_from("<H", saved, 0x20)[0]
    header = struct.unpack_from("<I", saved, 0xC0 + n_orders)[0]
    assert saved[header + 0x2E] == 0x40 and struct.unpack_from("<I", saved, header + 0x30)[0] == 12
    data_ptr = struct.unpack_from("<I", saved, header + 0x48)[0]
    assert saved[data_ptr:data_ptr + 12] == patch
    load_song(str(first)).save(str(second))
    assert second.read_bytes() == saved


def test_a_midi_config_that_does_not_fit_before_the_data_is_ignored(tmp_path) -> None:
    """The header flags a MIDI configuration, but the sample data starts first (#177)."""
    pnam = b"PNAM" + struct.pack("<I", 32) + b"intro".ljust(32, b"\x00")
    data = build_it(special=0x08, extra_after_tables=pnam, samples=[(sample_header(length=4), b"\x01\x02\x03\x04")])
    song = load_song(write(tmp_path, data), verbose=False)
    assert song.midi_config is None and song.pattern_names[0] == "intro"
    assert list(song.samples[0].waveform) == [1, 2, 3, 4]
    assert any("MIDI configuration" in w for w in song.load_warnings)


def test_opl_samples_compare_replace_and_count(tmp_path) -> None:
    """``opl_patch`` is compared by ``diff()``, cleared by new PCM and taken by ``replace_sample`` (#177)."""
    patch = bytes(range(1, 13))
    data = build_it(samples=[(sample_header(cvt=0x40, length=12, name=b"fm"), patch)])
    song = load_song(write(tmp_path, data), verbose=False)
    other = load_song(write(tmp_path, data), verbose=False)
    other.samples[0].opl_patch = bytes(12)
    assert [d.field for d in song.diff(other)] == ["opl_patch[0]"]
    assert song.samples[0].has_data and song.view().n_samples == 1
    with pytest.raises(ValueError, match="FM instrument"):
        song.save_sample(1, str(tmp_path / "fm.wav"))
    pcm = ITSong()
    pcm.add_sample(type(song.samples[0])())
    pcm.set_sample_pcm(1, b"\x01\x02\x03")
    pcm.replace_sample(1, song.samples[0])
    assert pcm.samples[0].opl_patch == patch and len(pcm.samples[0].waveform) == 0
    pcm.set_sample_pcm(1, b"\x01\x02")
    assert pcm.samples[0].opl_patch is None


def test_keyboard_samples_above_255_are_refused() -> None:
    """An IT keyboard map stores a sample number in one byte (#177)."""
    song = ITSong()
    for _ in range(256):
        song.add_sample(ITSample())
    with pytest.raises(ValueError):
        song.new_instrument("x", 256)
    with pytest.raises(ValueError):
        song.set_instrument_mode(True, create_instruments=True)
    song.new_instrument("x", 1)
    with pytest.raises(ValueError):
        song.set_sample_for_note(1, "C-5", 256)


def test_shrinking_the_channel_count_drops_the_names_past_it(tmp_path) -> None:
    """Channel names count as channels when the file is read (#177)."""
    song = ITSong()
    song.n_channels = 64
    song.set_channel_name(1, "b")
    song.set_channel_name(60, "lead")
    song.n_channels = 20
    assert song.channel_names == ["", "b"]
    song.save(str(tmp_path / "c.it"))
    again = load_song(str(tmp_path / "c.it"))
    assert again.n_channels == 20 and song.diff(again) == []


def test_copying_an_instrument_checks_the_keyboard_limit_first() -> None:
    """Its samples would be numbered past 255 (#181): nothing is copied."""
    src = ITSong()
    inst = src.new_instrument("x", src.load_sample_from_raw(bytes(4), 1))
    dst = ITSong()
    for _ in range(255):
        dst.add_sample(ITSample())
    with pytest.raises(ValueError, match="1-255"):
        dst.copy_instrument_from(src, inst)
    assert len(dst.samples) == 255 and not dst.instruments


def test_iter_samples_keeps_fm_samples(tmp_path) -> None:
    patch = bytes(range(1, 13))
    data = build_it(samples=[(sample_header(cvt=0x40, length=12, name=b"fm"), patch)])
    song = load_song(write(tmp_path, data), verbose=False)
    assert [v.sample_idx for v in song.iter_samples(include_empty=False)] == [1]
