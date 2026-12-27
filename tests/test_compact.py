"""Lossless compaction, including order layouts and stored but unselected sequences."""
from __future__ import annotations

from array import array
from dataclasses import FrozenInstanceError
from inspect import signature
from pathlib import Path

import pytest

from nodmod import (CompactReport, Composer669Song, DBMSong, DIGISong, ITSong, MODSong, MPTMSong,
                    S3MSong, Song, XMSong, load_song_from_bytes)
from .test_format_contract import formats, populated


@formats
@pytest.mark.parametrize('reload_first', [False, True])
def test_compact_every_format(spec, reload_first):
    song = populated(spec)
    song.duplicate_pattern(0)
    saved = song.to_bytes()
    if reload_first:
        song = load_song_from_bytes(saved)
    before = song.copy()
    report = song.compact()
    assert isinstance(report, CompactReport)
    if spec.name == 'dsym':
        # Identical track references are already shared on disk. Reloading
        # reconstructs independent editable patterns for the two orders.
        assert report.patterns_merged == 0
        assert song.pattern_seq == [0, 1]
        assert not load_song_from_bytes(saved).compact().actions
    else:
        assert report.patterns_merged == 1
        assert song.pattern_seq == [0, 0]
    assert report.bytes_before == len(saved)
    data = song.to_bytes()
    assert report.bytes_after == len(data)
    assert report.bytes_saved == len(saved) - len(data)
    assert report.bytes_saved == 0 if spec.name == 'dsym' else report.bytes_saved > 0
    assert report.pcm_bytes_saved == 0
    for other in (song, load_song_from_bytes(data)):
        assert before.musical_diff(other, time_tol=0) == []
        assert before.timestamp() == other.timestamp()
        assert before.get_song_duration() == other.get_song_duration()
    assert song.optimize().actions == ()
    assert song.to_bytes() == data


def test_switches_and_deterministic_preview():
    song = MODSong()
    song.duplicate_pattern(0)
    song.set_sample_pcm(2, array('b', [10, 20] * 16))
    preview = song.copy().optimize()
    assert preview.patterns_merged == 1
    assert preview.samples_removed == 1
    assert preview.pcm_bytes_saved == 32
    with pytest.raises(FrozenInstanceError):
        preview.samples_removed = 0
    before = song.to_bytes()
    disabled = dict.fromkeys(list(signature(Song.compact).parameters)[1:], False)
    report = song.compact(**disabled)
    assert not report.actions and len(report.skipped) == len(disabled)
    for name in disabled:
        assert f'{name}: disabled' in report.skipped
        with pytest.raises(TypeError, match=name):
            song.compact(**{name: 1})
    assert song.to_bytes() == before
    assert song.compact() == preview


@pytest.mark.parametrize('cls', [MPTMSong, DBMSong])
def test_all_sequences_remap_stored_and_editable_orders(cls):
    song = cls()
    song.duplicate_pattern(0)
    song.add_pattern()
    song.set_note(2, 0, 0, 1, 'F-5')
    song.select_sequence(song.add_sequence('B', copy_of=0))
    song.pattern_seq = [1]
    song.order_list_raw = [song._ORDER_SKIP, 1, song._ORDER_END, 2]
    first = song.sequences[0]
    first.pattern_seq = [0, 2]
    first.order_list_raw = [0, 2]
    assert song.compact().patterns_merged == 1
    assert song.current_sequence == 1
    assert song.sequences[0].pattern_seq == [0, 1]
    assert song.order_list_raw == [song._ORDER_SKIP, 0, song._ORDER_END, 1]
    assert song.pattern_seq == [0]
    assert len(song.patterns) == 2


def test_pattern_metadata_and_cell_fields():
    song = MPTMSong()
    song.duplicate_pattern(0)
    song.set_pattern_time_signature(1, 3, 12)
    assert not song.compact().patterns_merged
    named = ITSong()
    named.duplicate_pattern(0)
    named.pattern_names = ['intro', 'verse']
    assert not named.compact().patterns_merged
    other = Composer669Song()
    other.duplicate_pattern(0)
    other.set_pattern_speed(1, 8)
    assert not other.compact().patterns_merged
    song2 = DBMSong()
    song2.duplicate_pattern(0)
    song2.patterns[1].data[0][0].effect2 = 'C20'
    assert not song2.compact().patterns_merged


@pytest.mark.parametrize('cls', [MODSong, XMSong, S3MSong, ITSong, DBMSong, MPTMSong])
def test_pruning_remaps_jump(cls):
    song = cls()
    song.add_pattern()
    song.add_pattern()
    song.set_effect(0, 0, 0, 'B02')
    song.set_effect(2, 0, 1, 'B00')
    assert not song.compact().orders_removed
    before = song.timestamp()
    report = song.compact(prune_unreachable_orders=True)
    assert report.orders_removed == report.patterns_removed == 1
    assert song.pattern_seq == [0, 1]
    assert song.get_note_raw(0, 0, 0).effect == 'B01'
    assert song.timestamp() == before
    assert song.compact(prune_unreachable_orders=True).actions == ()


@pytest.mark.parametrize('cls', [S3MSong, ITSong, DBMSong, MPTMSong])
def test_only_prune_unvisited_raw_orders(cls):
    song = cls()
    song.add_pattern()
    song.add_pattern()
    song.pattern_seq = [0]
    song.order_list_raw = [0, song._ORDER_END, 1, 2]
    song.set_effect(0, 0, 0, 'B02')
    song.patterns[1].data[0][0].effect = 'B00'
    assert song.compact().orders_removed == 0
    assert song.order_list_raw[-2:] == [1, 2]
    report = song.compact(prune_unreachable_orders=True)
    assert report.orders_removed == report.patterns_removed == 1
    assert song.order_list_raw == [0, song._ORDER_END, 1]
    assert song.get_note_raw(0, 0, 0).effect == 'B02'


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_pcm_and_referenced_numbers(cls):
    song = cls()
    song.load_sample_from_raw(bytes(32), 1)
    song.load_sample_from_raw(bytes(128), 2)
    song.new_instrument('live', sample_idx=2)
    song.new_instrument('dead', sample_idx=1)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_note(0, 0, 2, 0, 'G-5')
    song.set_sample_loop(2, 8, 24, 'pingpong')
    sample = song.get_sample(2)
    sample.is_stereo = True
    sample.waveform = array('h', [-32768, 0, 256, 32512] * 16)
    sample.waveform_right = sample.waveform[:]
    before = song.copy()
    report = song.compact()
    assert report.instruments_removed == report.samples_removed == 1
    assert report.samples_trimmed == report.samples_reduced == report.samples_made_mono == 1
    assert report.pcm_bytes_saved == 32 + 64 * 4 - 32
    assert song.get_note(0, 2, 0).instrument_idx == 1
    assert song.get_sample(2).waveform == array('b', [-128, 0, 1, 127] * 8)
    assert song.get_sample(2).waveform_right is None
    assert list(song.iter_note_events()) == list(before.iter_note_events())
    assert before.musical_diff(load_song_from_bytes(song.to_bytes())) == []
    assert song.compact().actions == ()


def test_xm_nested_samples():
    song = XMSong()
    for _ in range(2):
        inst = song.new_instrument()
        song.load_sample_from_raw(inst, bytes(32), 1)
        song.load_sample_from_raw(inst, bytes(128), 2)
    song.get_instrument(2).sample_map = [1] * 96
    song.set_note(0, 0, 0, 2, 'C-5')
    song.set_sample_loop(2, 2, 8, 32)
    report = song.compact(reduce_bit_depth=False)
    assert report.instruments_removed == 1 and report.samples_removed == 2
    assert report.samples_trimmed == 1 and not report.samples_reduced
    assert song.get_note(0, 0, 0).instrument_idx == 2
    assert song.get_sample(2, 2).is_16bit
    assert song.get_sample(2, 2).length == 40
    assert song.compact().samples_reduced == 1


def test_xm_interior_gap_preserves_header_shape():
    # Changing a full header to an empty one can change playback compatibility
    # for the entire file, even though no cell selects that instrument.
    song = XMSong()
    for i in range(3):
        song.load_sample_from_raw(song.new_instrument(), bytes([i + 1] * 64), 1)
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_note(0, 0, 4, 3, 'G-5')
    song.set_sample_loop(2, 1, 0, 48)
    restored = load_song_from_bytes(song.to_bytes())
    report = restored.compact()
    assert report.pcm_bytes_saved == report.bytes_saved == 64
    again = load_song_from_bytes(restored.to_bytes())
    assert [len(i.samples) for i in again.instruments] == [1, 1, 1]
    assert again.get_sample(2, 1).length == 0
    assert again.get_sample_loop_type(2, 1) == 'none'
    assert not again.compact().actions


def test_s3m_unused_sample_preserves_playback_metadata():
    song = S3MSong()
    song.set_sample_pcm(1, array('b', [0, 60, 0, -60] * 16))
    song.set_sample_pcm(2, array('b', [0, 1, 0, -1]))
    song.set_sample_loop(2, 0, 4)
    sample = song.get_sample(2)
    sample.name = 'spare'
    sample._internal = bytes(range(12))
    song.set_note(0, 0, 0, 1, 'C-4')
    assert song.compact().pcm_bytes_saved == 4
    again = load_song_from_bytes(song.to_bytes())
    empty = again.get_sample(2)
    assert empty.instrument_type == 1 and empty.name == 'spare'
    assert empty._internal == bytes(range(12))
    assert empty.length == empty.repeat_len == 0
    assert not again.compact().actions


def test_sustain_offset_and_unequal_planes_protect_audio():
    song = ITSong()
    song.load_sample_from_raw(bytes(128), 2)
    song.set_sample_loop(1, 0, 32)
    song.set_sample_sustain_loop(1, 0, 60)
    song.set_note(0, 0, 0, 1, 'C-5')
    s = song.get_sample(1)
    s.is_stereo = True
    s.waveform_right = s.waveform[:]
    s.waveform_right[1] = -1
    assert not song.compact().actions
    song.set_sample_sustain_loop(1, 0, 0, 'none')
    song.set_effect(0, 2, 1, 'O00')
    s.waveform_right[1] = 0
    assert not song.compact().actions


def test_it_intermediate_instrument_and_sample_numbers():
    song = ITSong()
    for level in (1, 2):
        song.new_instrument(sample_idx=song.load_sample_from_raw(bytes([level] * 64), 1))
    song.set_note(0, 0, 0, 2, 'C-5')
    assert not song.compact(remove_unused_instruments=False).actions
    report = song.compact()
    assert report.instruments_removed == report.samples_removed == 1
    assert report.pcm_bytes_saved == 64
    note = next(song.iter_note_events())
    assert note.instrument_idx == note.sample_idx == 2
    assert not song.compact().actions


@pytest.mark.parametrize('cls', [MODSong, XMSong])
def test_jump_and_restart_agree_after_pruning(cls):
    song = cls()
    song.add_pattern()
    song.add_pattern()
    song.set_effect(0, 0, 0, 'B02')
    song.set_restart_position(2)
    assert song.compact(prune_unreachable_orders=True).orders_removed == 1
    assert song.get_restart_position() == 1
    assert song.get_note_raw(0, 0, 0).effect == 'B01'


def test_mod_first_pass_loop_and_offset():
    song = MODSong()
    song.set_sample_pcm(1, array('b', [0, 64, 0, -64] * 128))
    song.set_note(0, 0, 0, 1, 'C-5')
    song.set_sample_loop(1, 0, 64)
    assert not song.compact().samples_trimmed
    song.set_sample_loop(1, 32, 64)
    song.set_effect(0, 0, 0, '901')
    assert not song.compact().samples_trimmed
    song.set_effect(0, 0, 0, '')
    assert song.compact().samples_trimmed == 1
    assert song.get_sample(1).length == 96


@pytest.mark.parametrize('cls', [MODSong, DIGISong])
def test_count_sensitive_mix(cls):
    song = cls()
    song.set_note(0, 0, 0, 1, 'C-5')
    assert not song.compact(remove_empty_channels=True).channels_removed


def test_empty_channels_keep_settings_and_commands():
    song = ITSong()
    song.channel_names = ['one', 'two', 'clock', 'extra']
    song.channel_panning[1] = 13
    song.set_effect(0, 2, 1, 'A03')
    song.set_channel_enabled(1, False)
    song.set_note(0, 1, 1, 1, 'C-5')
    old = song.n_channels
    assert not song.compact().channels_removed
    assert song.compact(remove_empty_channels=True).channels_removed == old - 3
    assert song.channel_names == ['one', 'two', 'clock']
    assert not song.is_channel_enabled(1)
    assert song.channel_panning[1] & 127 == 13
    assert song.get_note_raw(0, 1, 2).effect == 'A03'


def test_noop_effects_are_opt_in_and_keep_global_commands():
    song = XMSong()
    song.set_effect(0, 1, 0, 'F06')
    song.set_effect(0, 1, 1, 'C20')
    song.set_note(0, 0, 1, 1, 'C-5', 'C20')
    assert not song.compact().effects_removed
    assert song.compact(strip_noop_effects=True).effects_removed == 1
    assert song.get_note_raw(0, 1, 1).effect == ''
    assert song.get_note_raw(0, 1, 0).effect == 'C20'
    assert song.get_note_raw(0, 0, 1).effect == 'F06'


def test_rejected_edit_keeps_input(monkeypatch):
    song = MODSong()
    song.duplicate_pattern(0)
    data = song.to_bytes()
    original = MODSong.to_bytes

    def larger(candidate):
        return original(candidate) + bytes(2000 if len(candidate.patterns) == 1 else 0)

    monkeypatch.setattr(MODSong, 'to_bytes', larger)
    report = song.compact()
    assert not report.actions and any('grow' in reason for reason in report.skipped)
    assert song.to_bytes() == data


def test_changed_sound_on_reload_rejects_pass(monkeypatch):
    from nodmod import loader

    song = MODSong()
    song.set_sample_pcm(1, array('b', [10, 20] * 32))
    song.set_note(0, 0, 0, 1, 'C-5')
    song.duplicate_pattern(0)
    data = song.to_bytes()

    def damaged_reload(*args, **kwargs):
        restored = load_song_from_bytes(*args, **kwargs)
        restored.get_sample(1).waveform[4] = -9
        return restored

    monkeypatch.setattr(loader, 'load_song_from_bytes', damaged_reload)
    report = song.compact()
    assert not report.actions and any('resolved sounds' in reason for reason in report.skipped)
    assert song.to_bytes() == data


def test_documented_example():
    text = (Path(__file__).parents[1] / 'docs' / 'compaction.md').read_text(encoding='utf-8')
    exec(text.split('```python\n', 1)[1].split('```', 1)[0], {})


def test_s3m_memoryview_planes_across_checked_copies():
    song = S3MSong()
    song.load_sample_from_raw(bytes(8), 2)
    sample = song.get_sample(1)
    sample.waveform = memoryview(bytearray(8))
    sample.is_stereo = True
    sample.waveform_right = memoryview(b'\x01\x00' * 4)
    song._sample_changed(sample)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.duplicate_pattern(0)
    saved = load_song_from_bytes(song.to_bytes())
    assert song.compact().patterns_merged == 1
    sample.waveform[0] = 4
    assert not song.musical_diff(saved)
    assert not song.musical_diff(load_song_from_bytes(song.to_bytes()))


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, S3MSong, DBMSong])
def test_removed_order_is_not_a_stored_reference(cls):
    song = cls()
    song.add_pattern()
    song.set_note(1, 0, 1, 1, 'C-4')
    edited = load_song_from_bytes(song.to_bytes())
    edited.pattern_seq.pop()
    assert edited.compact().patterns_removed == 1
    assert not load_song_from_bytes(edited.to_bytes()).compact().actions


def test_large_sparse_grids_are_not_expanded_on_channel_pruning(monkeypatch):
    s = MPTMSong()
    s.set_n_channels(127)
    s.resize_pattern(0, 1024)
    s.set_note(0, 0, 0, 1, 'C-5', 'B00')
    song = load_song_from_bytes(s.to_bytes())
    for _ in range(8):
        song.duplicate_pattern(0)
    song = load_song_from_bytes(song.to_bytes())
    monkeypatch.setattr(type(song.patterns[0]), '_build_grid', lambda self: pytest.fail('expanded sparse grid'))
    report = song.compact(remove_empty_channels=True, merge_patterns=False)
    assert any('grid' in reason for reason in report.skipped)


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, DBMSong, S3MSong])
@pytest.mark.parametrize('remove_unused', [True, False])
def test_merge_keeps_skip_position_after_user_edits(cls, remove_unused):
    s = cls()
    s.load_sample_from_raw(bytes([20, 40] * 32), 1)
    s.set_note(0, 0, 0, 1, 'C-4')
    s.duplicate_pattern(0)
    s.add_pattern()
    s.set_note(2, 0, 0, 1, 'D-4')
    s.add_pattern()
    s.set_effect(3, 0, 0, 'B01')
    s.pattern_seq = [0, 1, 2, 0]
    s.order_list_raw = [0, s._ORDER_SKIP, 1, 2, 0, s._ORDER_END, 3]
    edited = load_song_from_bytes(s.to_bytes())
    edited.pattern_seq.pop(0)
    baseline = load_song_from_bytes(edited.to_bytes())
    assert edited.compact(remove_unused_patterns=remove_unused).patterns_merged == 1
    result = load_song_from_bytes(edited.to_bytes())
    assert result.order_list_raw.index(s._ORDER_SKIP) == baseline.order_list_raw.index(s._ORDER_SKIP)
    assert result.get_loop_info(start_order=5) == baseline.get_loop_info(start_order=5)


def test_ptm_edit_does_not_restore_stale_hidden_orders():
    from nodmod import PTMSong
    song = PTMSong()
    song.set_sample_pcm(1, array('b', [1, 30, -40, 1] * 32))
    song.set_note(0, 0, 0, 1, 'C-4')
    song.duplicate_pattern(0)
    song.add_pattern()
    song.set_note(2, 0, 0, 1, 'D-4')
    song.pattern_seq = [0, 1, 2, 2, 2]
    data = bytearray(song.to_bytes())
    data[96:101] = bytes([0, 254, 1, 255, 2])
    edited = load_song_from_bytes(data)
    edited.pattern_seq.reverse()
    before = load_song_from_bytes(edited.to_bytes()).discover_subsongs()
    edited.compact()
    assert load_song_from_bytes(edited.to_bytes()).discover_subsongs() == before
