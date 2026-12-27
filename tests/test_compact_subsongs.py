"""Compaction must keep every song a plain save would play, including hidden ones."""

from array import array
from copy import deepcopy

import pytest

from nodmod import (AMSSong, Composer669Song, IMFSong, ITSong, MPTMSong, S3MSong, STMSong, STXSong, XMSong,
                    load_song_from_bytes)

_PCM = array('b', [18, 64, -32, -12] * 128)


def _reload(song):
    return load_song_from_bytes(song.to_bytes())


def _check_starts(before, after):
    starts = before.discover_subsongs()
    assert starts and after.discover_subsongs() == starts
    for sub in starts:
        start = sub.start_order
        assert after.get_loop_info(start_order=start) == before.get_loop_info(start_order=start)

        def events(song):
            return [(e.channel, e.start_sec, e.end_sec, e.period, e.instrument_idx, e.sample_idx, e.end_reason)
                    for e in song.iter_note_events(start_order=start)]
        assert events(after) == events(before)


@pytest.mark.parametrize('start', [0, 1, 2])
@pytest.mark.parametrize('mode', ['shared', 'independent', 'reload', 'disabled'])
def test_s3m_unused_sample_preserves_live_slot(start, mode):
    song = S3MSong()
    song.set_sample_pcm(1, _PCM[:])
    song.set_sample_loop(1, 8, 504)
    sample = song.get_sample(1)
    sample.name = 'pulse'
    sample._internal = bytes(range(12))
    song.set_sample(2, deepcopy(sample) if mode == 'independent' else sample)
    if start:
        song.add_pattern()
        song.set_position_jump(0, 0, 1, 0)
    song.set_note(int(bool(start)), 0, 2, 1, 'C-4')
    if start == 2:
        song.pattern_seq = [0]
        song.order_list_raw = [0, 255, 1]
    if mode == 'reload':
        song = _reload(song)
    assert (song.get_sample(1) is song.get_sample(2)) == (mode in ('shared', 'disabled'))
    before = _reload(song)
    assert len(list(before.iter_note_events(start_order=start))) == 1
    remove = mode != 'disabled'
    report = song.compact(remove_unused_samples=remove)
    assert report.samples_removed == int(remove)
    assert report.pcm_bytes_saved == (len(_PCM) if remove else 0)
    for result in (song, _reload(song)):
        _check_starts(before, result)
        live, spare = result.get_sample(1), result.get_sample(2)
        assert live.waveform == _PCM
        assert (live.repeat_point, live.repeat_len) == (8, 504)
        assert (spare.name, spare._internal) == ('pulse', bytes(range(12)))
        assert (spare.length, spare.repeat_len) == ((0, 0) if remove else (512, 504))
    assert not _reload(song).compact(remove_unused_samples=remove).actions


def test_hidden_sample_change_on_reload_declines_edit(monkeypatch):
    from nodmod import loader

    song = S3MSong()
    song.set_sample_pcm(1, _PCM[:])
    song.set_sample_pcm(2, _PCM[:])
    song.add_pattern()
    song.set_position_jump(0, 0, 1, 0)
    song.set_note(1, 0, 2, 1, 'C-4')
    saved = song.to_bytes()

    def changed(*args, **kwargs):
        loaded = load_song_from_bytes(*args, **kwargs)
        loaded.get_sample(1).waveform[0] += 1
        return loaded

    monkeypatch.setattr(loader, 'load_song_from_bytes', changed)
    report = song.compact()
    assert not report.actions and any('resolved sounds' in reason for reason in report.skipped)
    assert song.to_bytes() == saved


def test_hidden_loop_change_with_same_duration_declines_edit(monkeypatch):
    from nodmod import loader

    song = S3MSong()
    song.set_sample_pcm(1, _PCM[:])
    song.add_pattern()
    song.add_pattern()
    song.set_position_jump(0, 0, 1, 0)
    song.set_position_jump(2, 0, 1, 1)
    saved = song.to_bytes()
    original = song.get_loop_info(start_order=1)

    def changed(*args, **kwargs):
        loaded = load_song_from_bytes(*args, **kwargs)
        loaded.set_effect(2, 0, 1, 'B02')
        modified = loaded.get_loop_info(start_order=1)
        assert modified.total_sec == original.total_sec
        assert modified.loop_sec < original.loop_sec
        return loaded

    monkeypatch.setattr(loader, 'load_song_from_bytes', changed)
    report = song.compact()
    assert not report.actions and any('loop points' in reason for reason in report.skipped)
    assert song.to_bytes() == saved


@pytest.mark.parametrize('remove_unused', [False, True])
def test_imf_skip_stays_before_hidden_loop_after_delete(remove_unused):
    song = IMFSong()
    song.load_sample_from_raw(song.new_instrument(), _PCM.tobytes(), 1)
    song.set_effect(0, 0, 0, 'T00')
    song.add_pattern()
    song.set_note(1, 0, 0, 1, 'C-5')
    song.duplicate_pattern(1)
    song.add_pattern()
    song.set_note(3, 0, 0, 1, 'D-5', 'T02')
    song.order_list_raw = [0, 1, 255, 2, 3]
    edited = _reload(song)
    edited.pattern_seq.pop(1)
    before = _reload(edited)
    assert before.order_list_raw == [0, 255, 2, 3]
    assert before.get_loop_info(start_order=2).loop_sec == pytest.approx(7.8)
    report = edited.compact(remove_unused_patterns=remove_unused)
    assert report.patterns_merged + report.patterns_removed == 1
    result = _reload(edited)
    for after in (edited, result):
        assert after.order_list_raw == [0, 255, 1, 2]
        _check_starts(before, after)
        assert after.get_loop_info(start_order=3) == before.get_loop_info(start_order=3)
    assert not result.compact().actions


def test_imf_unreferenced_pattern_removed_in_first_pass():
    song = IMFSong()
    song.set_note(0, 0, 0, 1, 'C-5')
    song.duplicate_pattern(0)
    song.add_pattern()
    song.set_note(2, 0, 0, 1, 'D-5')
    song.pattern_seq = [0, 1, 2, 0]
    song.order_list_raw = [0, 255, 1, 2, 0]
    edited = _reload(song)
    edited.pattern_seq.pop(2)
    before = _reload(edited)
    report = edited.compact()
    assert report.patterns_removed == report.patterns_merged == 1
    result = _reload(edited)
    _check_starts(before, result)
    assert result.order_list_raw == [0, 255, 0, 0]
    assert not result.compact().actions


@pytest.mark.parametrize('cls', [STMSong, STXSong, Composer669Song])
@pytest.mark.parametrize('reverse', [True, False])
@pytest.mark.parametrize('remove_unused', [True, False])
def test_merge_keeps_only_tails_the_writer_keeps(cls, reverse, remove_unused):
    song = cls()
    note = 'C-5' if cls is Composer669Song else 'C-2'
    song.set_sample_pcm(1, _PCM[:])
    song.set_note(0, 0, 0, 1, note)
    song.duplicate_pattern(0)
    song.add_pattern()
    song.set_note(2, 0, 0, 1, note.replace('C', 'D'))
    song.pattern_seq = [0, 1]
    song.order_list_raw = [0, 1, 255, 2] + ([] if cls is STXSong else [255] * 124)
    edited = _reload(song)
    if reverse:
        edited.pattern_seq.reverse()
    before = _reload(edited)
    assert len(before.discover_subsongs()) == (1 if reverse else 2)
    report = edited.compact(remove_unused_patterns=remove_unused)
    assert report.patterns_merged == 1
    assert report.patterns_removed == int(reverse and remove_unused)
    result = _reload(edited)
    for after in (edited, result):
        _check_starts(before, after)
        assert after.order_list_raw == [{0: 0, 1: 0, 2: 1}.get(i, i) for i in before.order_list_raw]
    assert not result.compact(remove_unused_patterns=remove_unused).actions


@pytest.mark.parametrize('cls', [XMSong, ITSong, MPTMSong, S3MSong])
@pytest.mark.parametrize('length', [3, 4])
def test_short_loop_interpolation_keeps_tail(cls, length):
    song = cls()
    inst = (song.new_instrument(),) if cls is XMSong else ()
    song.load_sample_from_raw(*inst, bytes(8 + length) + bytes([127] * 128), 1)
    song.set_sample_loop(*inst, 1, 8, length)
    song.set_note(0, 0, 0, 1, 'C-5')
    report = song.compact()
    assert report.samples_trimmed == int(length == 4)
    assert _reload(song).get_sample(*inst, 1).length == 8 + length + (128 if length == 3 else 0)


def test_ams_v1_empty_interior_sample_headers_survive_reload():
    song = AMSSong()
    song.version = 0x130
    for i in range(4):
        song.load_sample_from_raw(song.new_instrument(), _PCM.tobytes(), 1)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 0, 2, 4, 'C-4')
    song.remove_instrument(2)
    before = _reload(song)
    assert before.get_sample(2, 1).length == 0
    edited = before.copy()
    report = edited.compact()
    assert report.instruments_removed == 1
    assert report.pcm_bytes_saved == len(_PCM)
    result = _reload(edited)
    assert [inst.samples[0].length for inst in result.instruments] == [len(_PCM), 0, 0, len(_PCM)]
    _check_starts(before, result)
    assert not result.compact().actions
