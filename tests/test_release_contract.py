"""Reproducible release checks on generated songs."""
import gzip
import os
import random

import pytest

import nodmod as n
from .test_format_contract import formats, populated


@pytest.mark.parametrize('read', [n.probe_bytes, n.detect_format_from_bytes, n.load_song_from_bytes])
def test_buffer_and_container_budgets(read):
    payload = n.MODSong().to_bytes()
    packed = gzip.compress(payload)
    assert len(packed) < 1024
    assert read(packed, max_input_bytes=len(packed), max_decompressed_bytes=len(payload))
    for buffer in (payload, bytearray(payload), memoryview(payload).cast('H')):
        with pytest.raises(ValueError, match='max_input_bytes'):
            read(buffer, max_input_bytes=len(payload) - 1)
    for limits in (dict(max_decompressed_bytes=64), dict(max_decompressed_bytes=len(payload), max_uncompressed_size=64)):
        with pytest.raises(ValueError):
            read(packed, **limits)


@formats
def test_playback_budget(spec):
    song = populated(spec)
    with pytest.raises(RuntimeError, match='max_steps'):
        list(song.iter_playback_rows(max_steps=1))


@pytest.mark.skipif(not os.getenv('NODMOD_RELEASE_CHECKS'), reason='set NODMOD_RELEASE_CHECKS for the release sweep')
@formats
def test_seeded_edits(spec):
    rng = random.Random('nodmod/' + spec.name)
    base = populated(spec)
    base.add_pattern()
    initial = base.to_bytes()
    for _ in range(300):
        song = n.load_song_from_bytes(initial)
        sequence = rng.randrange(2)
        channel = rng.randrange(song.n_channels)
        row = rng.randrange(song.patterns[sequence].n_rows)
        song.set_note(sequence, channel, row, 1, rng.choice(('C-5', 'D-5', 'G-5')))
        song.set_effect(sequence, channel, row, song._EFFECT_EXAMPLE)
        song.transpose(rng.randint(-36, 36), out_of_range='clamp')
        data = song.to_bytes()
        assert n.probe_bytes(data).supported
        assert n.load_song_from_bytes(data).to_bytes() == data


@pytest.mark.skipif(not os.getenv('NODMOD_RELEASE_CHECKS'), reason='set NODMOD_RELEASE_CHECKS for the release sweep')
@pytest.mark.parametrize('spec', [s for s in n._formats.FORMATS if s.name in ('gt2', 'gtk', 'dtm', 'dsym')],
                         ids=lambda s: s.name)
def test_mutated_module_inputs(spec):
    """Truncation and damaged fields must produce controlled parser errors."""
    rng = random.Random('input/' + spec.name)
    base = populated(spec).to_bytes()
    for attempt in range(300):
        data = bytearray(base)
        start = rng.randrange(len(data))
        if attempt % 3 == 0:
            del data[start:]
        elif attempt % 3 == 1:
            data[start] ^= 1 << rng.randrange(8)
        else:
            data[start:start + 4] = b'\xff' * min(4, len(data) - start)
        for read in (n.probe_bytes, n.load_song_from_bytes):
            try:
                read(data, max_input_bytes=len(base), max_decompressed_bytes=2**20)
            except (ValueError, NotImplementedError):
                pass
