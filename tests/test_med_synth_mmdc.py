"""OctaMED synthetic, hybrid and MIDI instruments, and MMDC (packed) modules (#191)."""
from __future__ import annotations

import array
import random
import struct
import tracemalloc
import warnings

import pytest

from nodmod import MEDSample, MEDSong, MEDSynth, detect_format_from_bytes, load_song_from_bytes, medsynth, probe_bytes
from nodmod.medsong import med_header_problem

from .test_med import _block, _load, _mmd, _reload, _sample


# Crafted instruments -------------------------------------------------------------------------------------

def _synth(volume=(64, 0xF1, 3, 32, 0xFF), wave=(0, 1, 0xFE, 0), speeds=(2, 3), waves=None, sample=None,
           loop=(0, 0), decay=0, tails=False) -> bytes:
    """A synthetic instrument (a hybrid one with ``sample``), laid out as OctaMED stores it."""
    waves = [bytes(range(k, k + 32)) for k in range(2)] if waves is None else waves
    parts = ([struct.pack('>Ih', len(sample), 0) + sample] if sample is not None else []) + \
        [struct.pack('>H', len(w) // 2) + w for w in waves]
    vol_table = bytes(volume).ljust(128, b'\x07' if tails else b'\x00')
    wave_table = bytes(wave).ljust(128, b'\x00')
    head = struct.pack('>IhB3sHHHHBBH', 272, -2 if sample is not None else -1, decay, bytes(3), loop[0], loop[1],
                       len(volume), len(wave), speeds[0], speeds[1], len(parts)) + vol_table + wave_table
    offsets, body = [], b''
    for part in parts:
        if (278 + 4 * len(parts) + len(body)) % 2:
            body += b'\x00'
        offsets.append(278 + 4 * len(parts) + len(body))
        body += part
    return head + b''.join(struct.pack('>I', at) for at in offsets) + body


HYBRID_PCM = bytes(range(0, 100))


def _song_with_synths() -> bytes:
    """A synthetic instrument, a hybrid one (its sample looping from byte 20, 40 bytes) and a sample."""
    return _mmd(1, [(4, 4, {(0, 0): (13, 1, 0, 0), (1, 1): (13, 2, 0, 0)})], [0],
                [_synth(), _synth(sample=HYBRID_PCM, waves=[bytes(16)], loop=(10, 20)), _sample(HYBRID_PCM)],
                entries=[(0, 0, 64, 0), (10, 20, 50, 0), (0, 1, 64, 0)])


# Synthetic and hybrid instruments ---------------------------------------------------------------------

def test_synthetic_and_hybrid_instruments_are_read() -> None:
    song = _load(_song_with_synths())
    synth, hybrid, plain = song.samples[:3]
    assert synth.is_opaque and hybrid.is_opaque and not plain.is_opaque
    assert '_synth' not in synth.__dict__                      # read when first asked for
    sound = synth.synth
    assert isinstance(sound, MEDSynth) and not sound.is_hybrid and synth.instrument_type == -1
    assert (sound.volume_table, sound.waveform_table, sound.volume_speed, sound.waveform_speed) == \
        ([64, 0xF1, 3, 32, 0xFF], [0, 1, 0xFE, 0], 2, 3)
    assert [w.tobytes() for w in sound.waveforms] == [bytes(range(0, 32)), bytes(range(1, 33))]
    assert all(w.typecode == 'b' for w in sound.waveforms)
    sound = hybrid.synth
    assert sound.is_hybrid and sound.sample.tobytes() == HYBRID_PCM and [w.tobytes() for w in sound.waveforms] == \
        [bytes(16)]
    assert (hybrid.repeat_point, hybrid.repeat_len) == (20, 40)             # the hybrid's loop, in bytes
    assert plain.synth is None and len(synth.waveform) == 0
    assert not any('synthetic' in w or 'hybrid' in w for w in song.load_warnings)
    assert 'MEDSynth(hybrid, a 100-byte sample and 1 waveforms' in repr(sound)


def test_untouched_synthetic_instruments_save_byte_for_byte() -> None:
    data = _mmd(1, [(4, 4, {})], [0], [_synth(tails=True, decay=9), _synth(sample=HYBRID_PCM + b'\x01', loop=(3, 4))],
                entries=[(0, 0, 64, 0), (3, 4, 64, 0)])
    song = _load(data)
    assert song.to_bytes() == data
    assert '_synth' not in song.samples[0].__dict__                       # an untouched save does not read them
    song.samples[0].synth, song.samples[1].synth                         # read: still as stored
    song.diff(_load(data))
    assert song.to_bytes() == data


def test_edited_sounds_save_and_reload_equal() -> None:
    data = _song_with_synths()
    song = _load(data)
    sound = song.samples[0].synth
    sound.volume_speed = 5                                               # same size: written in place
    out = song.to_bytes()
    assert len(out) == len(data) and out != data
    back = _reload(song)
    assert back.samples[0].synth.volume_speed == 5 and back.diff(song) == []
    sound.volume_table.append(0xFB)
    sound.waveform_table = [0xFC, 0, 12, 0xFD, 1, 0xFF]
    sound.waveforms.append(array.array('b', range(-8, 8)))
    hybrid = song.samples[1].synth
    hybrid.sample = array.array('b', range(-50, 51))                     # odd: the next waveform stays even
    song.samples[1].repeat_point, song.samples[1].repeat_len = 10, 31
    out = song.to_bytes()
    back = _load(out)
    assert back.diff(song) == [] and back.to_bytes() == out
    assert back.samples[0].synth == sound and back.samples[1].synth == hybrid
    assert (back.samples[1].repeat_point, back.samples[1].repeat_len) == (10, 31)
    assert back.get_song_duration() == song.get_song_duration()


def test_a_hybrid_loop_edit_alone_rewrites_its_copy_in_the_instrument() -> None:
    song = _load(_song_with_synths())
    song.samples[1].repeat_point, song.samples[1].repeat_len = 4, 16
    out = song.to_bytes()
    back = _load(out)
    assert (back.samples[1].repeat_point, back.samples[1].repeat_len) == (4, 16)
    at = struct.unpack_from('>I', out, struct.unpack_from('>I', out, 24)[0] + 4)[0]
    assert struct.unpack_from('>HH', out, at + 10) == (2, 8)              # the synth header's copy, in words


def test_new_synthetic_and_hybrid_instruments() -> None:
    song = MEDSong()
    song.samples[0].synth = MEDSynth(volume_table=[64, 0xFF], waveform_table=[0, 0xFF], volume_speed=1,
                                     waveform_speed=1, waveforms=[[0, 100, 0, -100]])
    song.samples[2].synth = MEDSynth(waveform_table=[0, 1], sample=range(-20, 20), waveforms=[bytes(8)])
    song.samples[2].repeat_point, song.samples[2].repeat_len = 8, 16
    assert (song.samples[0].instrument_type, song.samples[2].instrument_type) == (-1, -2)
    assert song.samples[0].is_opaque and song.view().n_samples == 2
    song.set_note(0, 0, 0, 3, 'C-5')
    back = _reload(song)
    assert back.diff(song) == []
    assert back.samples[2].synth.sample.tolist() == list(range(-20, 20))
    assert (back.samples[2].repeat_point, back.samples[2].repeat_len) == (8, 16)
    assert back.samples[1].synth is None and not back.samples[1].is_opaque
    assert song.load_sample_from_raw([0.0] * 10)[0] == 2                 # the first free slot


def test_setting_and_clearing_a_synth() -> None:
    song = _load(_song_with_synths())
    plain = song.samples[2]
    plain.synth = None                                                   # not a synthetic instrument: nothing
    assert len(plain.waveform) == 100
    plain.synth = MEDSynth(waveforms=[bytes(4)])                         # a sample becomes a synthetic one
    assert plain.instrument_type == -1 and len(plain.waveform) == 0 and (plain.repeat_point, plain.repeat_len) == \
        (0, 0)
    song.samples[0].synth = None                                         # empties the slot
    assert not song.samples[0].is_opaque and song.samples[0].instrument_type == 0
    back = _reload(song)
    assert back.diff(song) == []
    assert back.samples[0].synth is None and back.samples[0].is_opaque is False
    assert back.samples[2].synth == MEDSynth(waveforms=[bytes(4)])
    song.samples[1].waveform = array.array('b', [1, 2, 3, 4])            # a hybrid becomes a plain sample
    assert song.samples[1].synth is None and song.samples[1].instrument_type == 0
    assert _reload(song).samples[1].waveform.tolist() == [1, 2, 3, 4]


def _replaced(synth: MEDSynth, **fields) -> MEDSynth:
    for name, value in fields.items():
        setattr(synth, name, value)
    return synth


@pytest.mark.parametrize('make, error', [
    (lambda: 'synth', TypeError),
    (lambda: MEDSynth(volume_table=[0] * 129), ValueError),
    (lambda: MEDSynth(volume_table=[256]), ValueError),
    (lambda: MEDSynth(volume_table=[True]), TypeError),
    (lambda: MEDSynth(volume_speed=-1), ValueError),
    (lambda: MEDSynth(waveform_speed=1.0), TypeError),
    (lambda: MEDSynth(waveforms=[bytes(3)]), ValueError),
    (lambda: MEDSynth(waveforms=[bytes(2)] * 65), ValueError),
    (lambda: MEDSynth(waveforms=[bytes(2)] * 64, sample=b''), ValueError),
    (lambda: _replaced(MEDSynth(), waveforms=[array.array('h', [0, 0])]), ValueError),
    (lambda: _replaced(MEDSynth(), sample=[300]), ValueError),
])
def test_bad_sounds_are_refused_when_set(make, error) -> None:
    smp = MEDSample()
    with pytest.raises(error):
        smp.synth = make()
    assert smp.synth is None and smp.instrument_type == 0


@pytest.mark.parametrize('edit, error', [
    (lambda s: s.volume_table.append(300), ValueError),
    (lambda s: setattr(s, 'waveform_table', [0] * 200), ValueError),
    (lambda s: s.waveforms.append(array.array('b', [1, 2, 3])), ValueError),
    (lambda s: setattr(s, 'volume_speed', None), TypeError),
    (lambda s: setattr(s, 'waveforms', None), TypeError),
    (lambda s: setattr(s, 'sample', array.array('b', [1, 2])), ValueError),     # a hybrid's: type -1 says not
])
def test_bad_edits_fail_cleanly_on_save(edit, error) -> None:
    song = _load(_song_with_synths())
    edit(song.samples[0].synth)
    with pytest.raises(error):
        song.to_bytes()


def test_copies_and_compaction_keep_the_sound_and_the_hybrid_loop() -> None:
    src = _load(_song_with_synths())
    dst = MEDSong()
    assert dst.copy_sample_from(src, 2) == 1 and dst.copy_sample_from(src, 1) == 2
    back = _reload(dst)
    assert back.samples[0].synth == src.samples[1].synth and back.samples[1].synth == src.samples[0].synth
    assert (back.samples[0].repeat_point, back.samples[0].repeat_len) == (20, 40)    # (lost before #191)
    song = _load(_mmd(1, [(4, 4, {(0, 0): (13, 3, 0, 0)})], [0],
                      [None, None, _synth(sample=HYBRID_PCM, waves=[], loop=(5, 6))],
                      entries=[(0, 0, 64, 0), (0, 0, 64, 0), (5, 6, 64, 0)]))
    assert song.remove_unused_samples() == {3: 1}
    back = _reload(song)
    assert back.samples[0].synth.sample.tobytes() == HYBRID_PCM
    assert (back.samples[0].repeat_point, back.samples[0].repeat_len) == (10, 12)


def test_diff_reports_the_sound_field_by_field() -> None:
    a, b = _load(_song_with_synths()), _load(_song_with_synths())
    b.samples[0].synth.waveform_speed = 9
    b.samples[1].synth.waveforms[0][3] = 5
    fields = {d.field for d in a.diff(b)}
    assert fields == {'synths[0].waveform_speed', 'synths[1].waveforms[0][3]'}


def _shared_hybrid(n_slots: int, size: int) -> bytes:
    """An MMD0 file whose ``n_slots`` slots all name one hybrid instrument (of a ``size``-byte sample)."""
    data = bytearray(_mmd(0, [(4, 4, {(0, 0): (13, 1, 0, 0)})], [0],
                          [_synth(sample=bytes(k & 0x7F for k in range(size)), waves=[bytes(16)])]
                          + [None] * (n_slots - 1), entries=[(0, 0, 64, 0)] * n_slots))
    table = struct.unpack_from('>I', data, 24)[0]
    struct.pack_into(f'>{n_slots}I', data, table, *[struct.unpack_from('>I', data, table)[0]] * n_slots)
    return bytes(data)


@pytest.mark.parametrize('waveforms', [False, True])
def test_diff_reads_a_sound_shared_by_many_slots_once(monkeypatch, waveforms) -> None:
    # #301: slots naming one instrument share its bytes; diff reads its sound once and keeps none of it.
    a = _load(_shared_hybrid(16, 1 << 16))   # (63 slots are refused: see test_load_memory)
    b = a.copy()
    reads = []
    loaded_synth = medsynth.loaded_synth

    def counting(smp):
        out = loaded_synth(smp)
        if out is not None:            # (the slots past the song's: no sound)
            reads.append(1)
        return out
    monkeypatch.setattr(medsynth, 'loaded_synth', counting)
    tracemalloc.start()
    try:
        assert a.diff(b, waveforms=waveforms) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(reads) == 2 and peak < 2 ** 20                     # (one per song; not 16 copies of 64 KiB each)
    assert not any('_synth' in smp.__dict__ for song in (a, b) for smp in song.samples)
    b.samples[5].synth.volume_speed = 9
    assert [d.field for d in a.diff(b, waveforms=waveforms)] == ['synths[5].volume_speed']


def test_sounds_compare_equal_as_diff_compares_them() -> None:
    # #301: bytes hold the values the file stores, read as signed 8-bit values.
    a, b = _load(_song_with_synths()), _load(_song_with_synths())
    a.samples[1].synth.sample = array.array('b', [-1, -2])
    b.samples[1].synth.sample = b'\xff\xfe'
    assert a.samples[1].synth == b.samples[1].synth and a.diff(b) == []
    assert _load(a.to_bytes()).to_bytes() == _load(b.to_bytes()).to_bytes()
    b.samples[1].synth.sample = [255, 254]                         # not 8-bit values: refused when saved
    assert a.samples[1].synth != b.samples[1].synth and a.diff(b) != []


def test_hybrid_loops_follow_the_sample_checks() -> None:
    song = _load(_song_with_synths())
    song.validate_samples()
    song.samples[1].repeat_len = 500
    with pytest.raises(ValueError, match='exceeds'):
        song.validate_samples()
    song.sanitize_samples()
    assert (song.samples[1].repeat_point, song.samples[1].repeat_len) == (20, 80)


def test_instruments_that_do_not_read_as_synths_are_kept_as_stored() -> None:
    bad = bytearray(_synth())
    struct.pack_into('>H', bad, 14, 129)                                # a volume table longer than 128
    hybrid = bytearray(_synth(sample=HYBRID_PCM))
    struct.pack_into('>h', hybrid, 278 + 4 * 3 + 4, 0x10)                 # a 16-bit hybrid sample
    data = _mmd(1, [(4, 4, {})], [0], [bytes(bad), bytes(hybrid)])
    song = _load(data)
    assert [s.synth for s in song.samples[:2]] == [None, None]
    assert all(s.is_opaque for s in song.samples[:2]) and len(song.load_warnings) == 2
    song.samples[0].transpose = 3
    out = song.to_bytes()
    assert _load(out).samples[0]._med_opaque == bytes(bad) and _load(out).diff(song) == []


def test_midi_instruments() -> None:
    data = _mmd(1, [(4, 4, {(0, 0): (13, 1, 0, 0)})], [0], [None])
    raw = bytearray(data)
    struct.pack_into('>BB', raw, 52 + 4, 3, 17)                          # MIDI channel 3, preset 17
    song = _load(bytes(raw))
    smp = song.samples[0]
    assert (smp.midi_channel, smp.midi_preset, smp.synth, smp.is_opaque) == (3, 17, None, False)
    assert song.to_bytes() == bytes(raw)
    smp.midi_preset, smp.transpose = 18, -5
    back = _reload(song)
    assert (back.samples[0].midi_channel, back.samples[0].midi_preset, back.samples[0].transpose) == (3, 18, -5)
    assert back.diff(song) == []


# MMDC: MMD0 modules with packed blocks ---------------------------------------------------------------

def _pack(body: bytes) -> bytes:
    """Pack a block's cells as MMDC does: runs of zeros (2-128), and bytes as they are (1-128)."""
    out, k = bytearray(), 0
    while k < len(body):
        zeros = 0
        while k + zeros < len(body) and body[k + zeros] == 0 and zeros < 128:
            zeros += 1
        if zeros >= 2:
            out.append(256 - zeros)
            k += zeros
            continue
        end = k + 1
        while end < len(body) and end - k < 128 and not (body[end] == 0 and end + 1 < len(body)
                                                         and body[end + 1] == 0):
            end += 1
        out.append(end - k - 1)
        out += body[k:end]
        k = end
    return bytes(out)


def _mmdc(blocks, seq, instruments=(), *, packed=None) -> bytes:
    """An MMDC module: ``_mmd(0, ...)``'s structures, its blocks packed (``packed``: the packed blocks' bytes
    given as they are, a 2-byte header each)."""
    n_slots = len(instruments)
    song = bytearray(788)
    for slot in range(n_slots):
        struct.pack_into('>HHBBBb', song, slot * 8, 0, 1, 0, 0, 64, 0)
    n_blocks = len(packed) if packed is not None else len(blocks)
    struct.pack_into('>HH', song, 504, n_blocks, len(seq))
    song[508:508 + len(seq)] = bytes(seq)
    struct.pack_into('>HbBBB', song, 764, 33, 0, 0, 0, 6)
    song[786], song[787] = 64, n_slots
    out = bytearray(52) + song

    def put(blob: bytes) -> int:
        if len(out) % 2:
            out.append(0)
        at = len(out)
        out.extend(blob)
        return at

    if packed is None:
        packed = [_block(0, tracks, rows, cells)[:2] + _pack(_block(0, tracks, rows, cells)[2:])
                  for tracks, rows, cells in blocks]
    block_at = put(bytes(4 * n_blocks))
    for idx, blob in enumerate(packed):
        struct.pack_into('>I', out, block_at + 4 * idx, put(blob))
    smpl_at = put(bytes(4 * n_slots)) if n_slots else 0
    for slot, instrument in enumerate(instruments):
        struct.pack_into('>I', out, smpl_at + 4 * slot, put(instrument))
    out[:4] = b'MMDC'
    struct.pack_into('>IIIIIII', out, 4, len(out), 52, 0, block_at, 0, smpl_at, 0)
    return bytes(out)


CELLS = {(0, 0): (13, 1, 0x0C, 0x40), (0, 2): (25, 1, 0x09, 0x03), (5, 1): (1, 1, 0x0F, 0x7D),
         (15, 3): (37, 1, 0x0B, 0x00)}


def test_mmdc_files_load_as_the_mmd0_module_they_pack() -> None:
    data = _mmdc([(4, 16, CELLS), (2, 8, {(7, 1): (2, 1, 0, 0)})], [0, 1, 0], [_sample(HYBRID_PCM), _synth()])
    plain = _mmd(0, [(4, 16, CELLS), (2, 8, {(7, 1): (2, 1, 0, 0)})], [0, 1, 0], [_sample(HYBRID_PCM), _synth()])
    assert len(data) < len(plain) and detect_format_from_bytes(data) == 'med'
    result = probe_bytes(data)
    assert result.supported and result.metadata['version'] == 'MMDC'
    assert (result.metadata['n_channels'], result.metadata['n_patterns'], result.metadata['n_orders']) == (4, 2, 3)
    song = load_song_from_bytes(data)
    assert isinstance(song, MEDSong) and song.was_packed and song.version == 0
    reference = _load(plain)
    assert song.diff(reference) == [] and song.get_song_duration() == reference.get_song_duration()
    assert song.samples[1].synth == reference.samples[1].synth
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = song.to_bytes()                                            # unpacked, as MMD0
    assert out[:4] == b'MMD0' and med_header_problem(out) is None
    back = _load(out)
    assert not back.was_packed and back.diff(song) == [] and back.to_bytes() == out


def test_mmdc_runs_as_players_unpack_them() -> None:
    # From a packed file: two bytes as they are, 4 zeros, 8 bytes as they are (into the next row), then zeros
    # to the block's end (a run past its end ends with it).
    stream = bytes([0x01, 0x17, 0x10, 0xFC, 0x07, 0x0D, 0x20, 0x00, 0x07, 0x30, 0x00, 0x18, 0x10, 0x81, 0x81])
    cells = bytes([0x17, 0x10, 0, 0, 0, 0, 0x0D, 0x20, 0, 0x07, 0x30, 0]) + bytes([0x18, 0x10]) + bytes(10)
    song = _load(_mmdc([], [0], packed=[bytes([4, 1]) + stream]))
    as_is = _load(_mmdc([], [0], packed=[bytes([4, 1, len(cells) - 1]) + cells]))
    assert song.diff(as_is) == []
    assert [song.get_note_raw(0, 0, ch).instrument_idx for ch in range(4)] == [1, 0, 2, 3]
    assert song.get_note_raw(0, 1, 0).instrument_idx == 1 and song.get_note_raw(0, 1, 1).is_empty()
    # a run of bytes past the block's end ends with it
    song = _load(_mmdc([], [0], packed=[bytes([1, 0, 0x7F]) + bytes(range(1, 129))]))
    assert (song.get_note_raw(0, 0, 0).instrument_idx, song.get_note_raw(0, 0, 0).effect) == (0, '0203')


@pytest.mark.parametrize('packed, message', [
    ([bytes([4, 15, 0xFE, 0x05, 1, 2])], 'cut short'),                  # a run of bytes past the file's end
    ([bytes([4, 15, 0x80])], 'cut short'),                               # zeros, then the file ends
])
def test_mmdc_blocks_cut_short_are_refused(packed, message) -> None:
    with pytest.raises(NotImplementedError, match=message):
        _load(_mmdc([], [0], packed=packed))


def test_mmdc_blocks_cannot_unpack_past_128_times_the_file() -> None:
    data = bytearray(_mmdc([], list(range(200)), packed=[bytes([64, 255]) + bytes([0x80]) * 384] * 2))
    n_blocks = 4000                                                      # all pointing to the first block
    table = struct.unpack_from('>I', data, 16)[0]
    first = struct.unpack_from('>I', data, table)[0]
    head = bytearray(data)
    struct.pack_into('>H', head, 52 + 504, n_blocks)
    head += struct.pack('>I', first) * n_blocks
    struct.pack_into('>I', head, 16, len(data))
    tracemalloc.start()
    try:
        with pytest.raises(NotImplementedError, match='128 times'):
            _load(bytes(head))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * len(head) + 2 ** 20                                # refused before any block is unpacked


def test_damaged_mmdc_files_load_or_refuse() -> None:
    source = _mmdc([(4, 16, CELLS), (2, 8, {(7, 1): (2, 1, 0, 0)})], [0, 1, 0], [_sample(HYBRID_PCM), _synth()])
    variants = [source[:end] for end in range(0, len(source), 5)]
    rnd = random.Random(191)
    for _ in range(400):
        damaged = bytearray(source)
        for _ in range(rnd.randrange(1, 6)):
            damaged[rnd.randrange(4, len(source))] = rnd.randrange(256)
        variants.append(bytes(damaged))
    for variant in variants:
        probe_bytes(variant)
        try:
            song = _load(variant)
        except NotImplementedError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            song.get_song_duration()
            for sample in song.samples:
                sample.waveform, sample.synth
            try:
                out = song.to_bytes()
            except ValueError:
                continue
            assert _load(out).to_bytes() == out


def test_a_hybrid_cut_short_by_the_end_of_the_file_reads_with_silence() -> None:
    data = _mmd(1, [(4, 4, {})], [0], [_synth(sample=HYBRID_PCM, waves=[])], entries=[(0, 0, 64, 0)])[:-10]
    song = _load(data)
    assert any('cut short' in w for w in song.load_warnings)
    assert song.samples[0].synth.sample.tobytes() == HYBRID_PCM[:-10] + bytes(10)
    assert song.to_bytes() == data


# v1.2.5 audit ---------------------------------------------------------------------------------------------

def test_a_waveform_past_the_end_of_the_file_keeps_the_instrument_only_in_place() -> None:
    bad = bytearray(_synth())
    struct.pack_into('>I', bad, 278 + 4, 0x7FE8)           # the second waveform: past the end of the file
    data = _mmd(1, [(4, 4, {})], [0], [_sample(HYBRID_PCM), bytes(bad)], entries=[(0, 0, 64, 0)] * 2)
    song = _load(data)
    assert song.samples[1].synth is None and song.to_bytes() == data          # kept while saved in place
    song.samples[2].waveform = array.array('b', bytes(range(128)) * 300)       # stored anew: bytes follow it
    with pytest.warns(UserWarning, match=r'drops instrument\(s\) 2 \(cut short by the end of the file, or naming'):
        back = _load(song.to_bytes())
    # (Kept, its offset would name the next instrument's bytes, read as its own.)
    assert back.samples[1].synth is None and back.samples[1].instrument_type == 0
    assert ('instr', 1) not in back._regions


@pytest.mark.parametrize('fields', [{'sample': [300]}, {'waveforms': [[200, 0]]}, {'waveforms': [[1.5, 0]]},
                                    {'sample': [-129]}])
def test_the_constructor_refuses_values_that_are_not_signed_bytes(fields) -> None:
    with pytest.raises(ValueError, match='8-bit values are integers from -128 to 127'):
        MEDSynth(**fields)


def test_mmdc_blocks_that_cannot_be_played_are_dropped_and_the_warning_says_so() -> None:
    playable = _block(0, 4, 4, CELLS)
    data = _mmdc([], [1], packed=[bytes([0, 3]), playable[:2] + _pack(playable[2:])])
    song = _load(data)
    warning = [w for w in song.load_warnings if w.startswith('Block 0 ')]
    assert warning == ["Block 0 (0 tracks, 4 rows) cannot be played; saving drops it (an MMDC file is saved anew, "
                       "unpacked)."]
    with pytest.warns(UserWarning, match=r'block\(s\) 0 \(too large to play\)'):
        song.to_bytes()


def test_a_hybrid_loop_is_read_as_a_sample_loop_is() -> None:
    # The instrument extension's loop flag (6 bytes or more) says whether the hybrid's sample loops.
    pcm = bytes(range(0, 200))
    for flags, loop in ((0, (0, 0)), (1, (20, 40))):
        data = _mmd(1, [(4, 4, {})], [0], [_synth(sample=pcm, waves=[], loop=(10, 20))], entries=[(10, 20, 64, 0)],
                    exp={'iext': [struct.pack('>BBBbBB', 0, 0, 0, 0, 0, flags)]})
        song = _load(data)
        assert (song.samples[0].repeat_point, song.samples[0].repeat_len) == loop
        assert song.to_bytes() == data


def test_a_shrunk_hybrid_sample_keeps_its_loop_as_a_shrunk_sample_does() -> None:
    song = _load(_song_with_synths())
    plain, hybrid = song.samples[2], song.samples[1]
    plain.repeat_point, plain.repeat_len = hybrid.repeat_point, hybrid.repeat_len
    plain.waveform = array.array('b', bytes(30))
    hybrid.synth.sample = array.array('b', bytes(30))
    assert (plain.repeat_point, plain.repeat_len) == (hybrid.repeat_point, hybrid.repeat_len) == (20, 40)
    with pytest.raises(ValueError, match='Loop end 60 exceeds sample length 30'):
        hybrid.validate_loop()
    back = _reload(song)
    assert (back.samples[1].repeat_point, back.samples[1].repeat_len) == \
        (back.samples[2].repeat_point, back.samples[2].repeat_len) == (20, 10)     # clamped as saved


def test_an_instrument_kept_as_stored_and_cut_short_reloads_equal_once_stored_anew() -> None:
    packed = struct.pack('>Ih', 400, 0x80) + bytes(range(100))   # a packed sample, cut short by the file
    data = _mmd(0, [(4, 4, {})], [0], [packed])
    song = _load(data)
    assert song.samples[0].is_opaque
    song.add_pattern(4)                                                  # stored anew: the missing part as zeros
    back = _load(song.to_bytes())
    assert len(back.samples[0]._med_opaque) == 406 and back.diff(song) == []


# v1.2.5 audit follow-ups (#287) ---------------------------------------------------------------------------

@pytest.mark.parametrize('cut', [50, 280])
def test_a_synth_header_or_offset_table_cut_short_is_kept_only_in_place(cut) -> None:
    # Stored anew, the zeros standing for the missing header or offsets would be followed by the next
    # instrument, whose bytes would be read as the offsets (and the waveform they name).
    data = _mmd(1, [(4, 4, {})], [0], [_synth(waves=[bytes(32)])], entries=[(0, 0, 64, 0)])
    data += bytes(len(data) % 2)
    at = struct.unpack_from('>I', data, struct.unpack_from('>I', data, 24)[0])[0]
    data = data[:at + cut]
    song = _load(data)
    assert song.samples[0].synth is None and song.samples[0].is_opaque
    assert song.load_warnings == ['Instrument 1 is a synthetic instrument: it is kept as stored (no waveform).']
    assert song.to_bytes() == data
    song.samples[1].waveform = array.array('b', [k % 100 for k in range(300)])
    with pytest.warns(UserWarning, match=r'drops instrument\(s\) 1 \(cut short by the end of the file'):
        back = _load(song.to_bytes())
    assert back.load_warnings == [] and not back.samples[0].is_opaque and back.samples[0].synth is None
    assert list(back.samples[1].waveform) == [k % 100 for k in range(300)]


def _loop_words(data: bytes, slot: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """An instrument's loop in words: in the song's sample entry, and in its synth header's copy."""
    song_at = struct.unpack_from('>I', data, 8)[0]
    instr = struct.unpack_from('>I', data, struct.unpack_from('>I', data, 24)[0] + 4 * slot)[0]
    return struct.unpack_from('>HH', data, song_at + 8 * slot), struct.unpack_from('>HH', data, instr + 10)


@pytest.mark.parametrize('slot', [1, 2])          # a looped hybrid instrument, a looped sample
def test_a_new_hybrid_sound_writes_the_instrument_loop_to_its_copy(slot) -> None:
    song = _load(_song_with_synths())
    if slot == 2:
        song.samples[2].repeat_point, song.samples[2].repeat_len = 20, 40
        song = _reload(song)
    smp = song.samples[slot]
    assert (smp.repeat_point, smp.repeat_len) == (20, 40)
    smp.synth = MEDSynth(sample=HYBRID_PCM, waveforms=[bytes(16)])
    out = song.to_bytes()
    assert _loop_words(out, slot) == ((10, 20), (10, 20))
    back = _load(out)
    assert (back.samples[slot].repeat_point, back.samples[slot].repeat_len) == (20, 40)
    assert back.samples[slot].synth == smp.synth


def test_the_same_sound_set_again_keeps_its_stored_bytes() -> None:
    data = _song_with_synths()
    song = _load(data)
    song.samples[1].synth = song.samples[1].synth
    assert song.to_bytes() == data


def test_a_synthetic_sound_made_hybrid_in_place_saves() -> None:
    song = _load(_song_with_synths())
    smp = song.samples[0]
    smp.synth.sample = array.array('b', range(50))
    smp.instrument_type = -2
    back = _load(song.to_bytes())
    assert back.samples[0].instrument_type == -2 and back.samples[0].synth == smp.synth
    smp.synth.sample = None                                     # and back
    with pytest.raises(ValueError, match=r'instrument_type -2 does not match its synth'):
        song.to_bytes()
    smp.instrument_type = -1
    assert _load(song.to_bytes()).samples[0].synth == smp.synth


def _capped_synth_song(first: bytes | None) -> MEDSong:
    """Instrument 2: a synthetic one naming a waveform past the end of the file (kept only in place)."""
    bad = bytearray(_synth())
    struct.pack_into('>I', bad, 278 + 4, 0x7FFFFF00)
    song = _load(_mmd(1, [(4, 4, {(0, 0): (13, 2, 0, 0)})], [0], [first, bytes(bad)],
                      entries=[(0, 0, 64, 0)] * 2))
    assert song.samples[1]._med_capped and song.samples[1].is_opaque
    return song


def test_instruments_kept_only_in_place_warn_when_copied_or_moved_and_dropped() -> None:
    src = _capped_synth_song(_sample(HYBRID_PCM))
    dst = MEDSong()
    dst.copy_sample_from(src, 2, 5)
    with pytest.warns(UserWarning, match=r'drops instrument\(s\) 5 \(cut short by the end of the file, or naming'):
        back = _load(dst.to_bytes())
    assert not back.samples[4].is_opaque
    for first in (None, _sample(HYBRID_PCM)):        # moved to a slot the file does not store, or one it does
        song = _capped_synth_song(first)
        assert song.remove_unused_samples() == {2: 1}
        with pytest.warns(UserWarning, match=r'drops instrument\(s\) 1 \(cut short by the end of the file'):
            back = _load(song.to_bytes())
        assert not back.samples[0].is_opaque and not back.samples[1].is_opaque


def test_an_empty_waveform_keeps_a_synthetic_sound() -> None:
    song = MEDSong()
    smp = song.samples[0]
    smp.synth = MEDSynth(waveforms=[bytes(4)])
    smp.waveform = array.array('h')
    assert (smp.instrument_type, smp.is_16bit, smp.is_opaque) == (-1, False, True)
    assert _load(song.to_bytes()).samples[0].synth == smp.synth


def test_sample_data_given_in_place_hides_the_synthetic_sound() -> None:
    song = _load(_song_with_synths())
    smp = song.samples[0]
    assert smp.synth is not None
    smp.waveform.extend([1, 2, 3, 4])                         # a sample now, whose type says otherwise
    assert not smp.is_opaque and smp.synth is None
    with pytest.raises(ValueError, match='instrument type -1 does not hold a sample of 4 frames'):
        song.to_bytes()
    smp.instrument_type = 0
    back = _load(song.to_bytes())
    assert list(back.samples[0].waveform) == [1, 2, 3, 4] and back.samples[0].synth is None


@pytest.mark.parametrize('fields', [{'sample': [True, False]}, {'waveforms': [[True, False]]}])
def test_the_constructor_refuses_bools(fields) -> None:
    with pytest.raises(ValueError, match='8-bit values are integers from -128 to 127'):
        MEDSynth(**fields)


@pytest.mark.parametrize('value, name', [((v for v in range(4)), 'generator'), (5, 'int')])
def test_data_that_is_not_a_sequence_is_refused_cleanly(value, name) -> None:
    song = MEDSong()
    smp = song.samples[0]
    smp.synth = MEDSynth(sample=bytes(10))
    smp.synth.sample = value
    message = rf"hybrid sample is an array\('b'\) or a sequence of ints, not {name}"
    with pytest.raises(TypeError, match=message):
        song.to_bytes()
    with pytest.raises(TypeError, match=message):
        song.validate_samples()
    smp.synth.sample = None
    smp.instrument_type = -1
    smp.synth.waveforms = [value]
    with pytest.raises(TypeError, match=rf"synth waveform 0 is an array\('b'\) or a sequence of ints, not {name}"):
        song.to_bytes()


def test_diff_compares_sounds_by_value_and_their_data_only_with_waveforms() -> None:
    a, b = _load(_song_with_synths()), _load(_song_with_synths())
    sound = b.samples[1].synth
    sound.sample = list(sound.sample)                          # the same values, as a list
    sound.waveforms[0] = bytes(sound.waveforms[0])
    sound.volume_speed = 7
    assert [d.field for d in a.diff(b)] == ['synths[1].volume_speed']
    sound.waveforms[0] = bytes([9]) + bytes(15)
    sound.sample[3] = -1
    assert [d.field for d in a.diff(b)] == ['synths[1].volume_speed', 'synths[1].waveforms[0][0]',
                                            'synths[1].sample[3]']
    assert [d.field for d in a.diff(b, waveforms=False)] == ['synths[1].volume_speed']
    assert isinstance(sound.sample, list) and isinstance(sound.waveforms[0], bytes)     # (not changed)


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('n_blocks', [200, 20000])
def test_probe_and_load_agree_on_a_block_array_the_file_cuts_short(packed, n_blocks) -> None:
    # Block pointers from the file's last byte: what the end of the file cuts off counts as zeros. Each block
    # listed also claims 256 bytes (#298): 20000 of them in a 976-byte file are refused by both (they loaded,
    # into 20000 placeholder blocks taking 7 MB).
    data = bytearray(_mmdc([(4, 4, {})], [0]) if packed else _mmd(0, [(4, 4, {})], [0]))
    song_at = struct.unpack_from('>I', data, 8)[0]
    data = data.ljust(976, b'\x00')[:976]
    struct.pack_into('>H', data, song_at + 504, n_blocks)
    struct.pack_into('>II', data, 4, 976, 52)
    struct.pack_into('>I', data, 16, 975)
    struct.pack_into('>I', data, 24, 0)                         # (no instruments)
    result = probe_bytes(bytes(data))
    if n_blocks == 200:
        assert result.supported and result.errors == () and result.metadata['n_patterns'] == 200
        assert len(load_song_from_bytes(bytes(data))._block_ptrs) == 200
        return
    assert not result.supported and 'claim far more than' in result.errors[0]
    tracemalloc.start()
    try:
        with pytest.raises(NotImplementedError, match='claim far more than'):
            load_song_from_bytes(bytes(data))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 ** 20
