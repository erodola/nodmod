"""Structural stem splitting across all module formats."""
import pytest

from nodmod import IMFSong, ITSong, MODSong, MPTMSong, S3MSong, SFXSong, XMSong, load_song_from_bytes
from nodmod._formats import FORMATS


def _song(cls):
    song = cls()
    for slot in (1, 2, 3):
        data = [slot / 8, -slot / 8] * 50
        if song.file_extension in ('xm', 'imf', 'mdl', 'ams'):
            song.load_sample_from_raw(song.new_instrument(str(slot)), data, sample_width=1)
        elif song.file_extension == 'gt2':
            song.new_instrument(str(slot), sample_idx=song.load_sample_from_raw(data, sample_width=1))
        elif song.file_extension in ('mod', 'sfx', 'stp', 'digi', 'med', 'okt', 'mtm', 'dsym'):
            song.load_sample_from_raw(data, slot)
        else:
            song.load_sample_from_raw(data, sample_width=1)
    return song


def _same_clock(song, stem):
    assert type(stem) is type(song)
    for result in (stem, load_song_from_bytes(stem.to_bytes())):
        assert result.timestamp() == song.timestamp()
        assert result.get_song_duration() == song.get_song_duration()


@pytest.mark.parametrize('fmt', FORMATS, ids=lambda fmt: fmt.name)
def test_all_formats(fmt):
    song = _song(fmt.load_class())
    song.set_note(0, 0, 0, 2, 'C-4')
    song.set_note(0, 1, 1, 3, 'D-4')
    if fmt.name != 'sfx':
        song.set_speed(0, 2, 2, 3)
    before = song.to_bytes()
    for by in ('channel', 'instrument', 'sample'):
        stems = song.split_stems(by=by)
        assert list(stems) == ([0, 1] if by == 'channel' else [2, 3])
        for channel, stem in enumerate(stems.values()):
            _same_clock(song, stem)
            assert stem.get_used_samples() == [1]
            loaded = load_song_from_bytes(stem.to_bytes())
            assert loaded.get_used_samples() == [1]
            assert loaded.get_note(0, channel, channel).period == ('C-4', 'D-4')[channel]
            assert not loaded.get_note(0, 1 - channel, 1 - channel).period
    assert song.to_bytes() == before


@pytest.mark.parametrize('by', ['channel', 'instrument', 'sample'])
def test_timing_and_global_volume_survive_on_cleared_channels(by):
    song = _song(XMSong)
    song.add_pattern()
    song.set_note(0, 1, 1, 2, 'C-4', 'F07')
    song.set_note(0, 2, 3, 3, 'D-4', 'G30')
    song.set_effect(0, 3, 0, 'F91')
    song.set_effect(0, 3, 2, 'E60')
    song.set_effect(0, 3, 4, 'E62')
    song.set_effect(0, 4, 5, 'EE2')
    song.set_effect(0, 4, 9, 'D12')
    song.set_effect(1, 5, 15, 'B00')
    song.set_effect(1, 5, 14, 'C10')
    stems = song.split_stems(by=by, prune_unused=False)
    assert list(stems) == ([1, 2] if by == 'channel' else [2, 3])
    for stem in stems.values():
        _same_clock(song, stem)
        assert stem.get_note_raw(0, 3, 2).effect == 'G30'
        assert stem.get_note_raw(0, 1, 1).effect == 'F07'
        assert stem.get_note_raw(1, 14, 5).is_empty()
        assert len(stem.instruments) == 3


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, S3MSong])
def test_command_memory_including_loop_recall(cls):
    song = _song(cls)
    song.set_note(0, 0, 0, 1, 'C-4')
    for row, effect in enumerate(('T91', 'A03', 'SB0', 'S62', 'SE1', 'SB1', 'S00', 'T00', 'V20')):
        song.set_effect(0, 1, row, effect)
    for by in ('channel', 'instrument'):
        stem, = song.split_stems(by=by).values()
        _same_clock(song, stem)
        assert stem.get_note_raw(0, 8, 1).effect == 'V20'


@pytest.mark.parametrize('cls', [MODSong, XMSong, S3MSong, ITSong])
@pytest.mark.parametrize('by', ['instrument', 'sample'])
def test_shared_pattern_recalls_different_instruments_per_order(cls, by):
    song = _song(cls)
    song.add_pattern()
    song.add_pattern()
    song.set_note(0, 0, 0, 2, 'C-4')
    song.set_note(1, 0, 0, 0, 'D-4')
    song.set_note(2, 0, 0, 3, 'E-4')
    song.set_sequence([0, 1, 2, 1])
    if cls in (ITSong, S3MSong):
        song.order_list_raw = [0, 254, 1, 2, 1, 255]  # the fourth order has sequence index 2
    assert song.get_note(3, 0, 0).instrument_idx == 3  # populate the source's memory cache
    first, second = song.split_stems(by=by, prune_unused=False).values()
    for stem, used, other, slot in ((first, 1, 3, 2), (second, 3, 1, 3)):
        _same_clock(song, stem)
        assert stem.pattern_seq[1] != stem.pattern_seq[3]
        if cls in (ITSong, S3MSong):
            assert stem.order_list_raw == [0, 254, 1, 2, 3, 255]
        assert stem.get_note(used, 0, 0).period == 'D-4'
        assert stem.get_note(used, 0, 0).instrument_idx == slot
        assert stem.get_note_raw(used, 0, 0).instrument_idx == 0
        assert stem.get_note(other, 0, 0).is_empty()
    assert song.pattern_seq == [0, 1, 2, 1]


def test_jump_skips_a_latch_and_local_controls_follow_the_note():
    song = _song(XMSong)
    song.add_pattern()
    song.set_note(0, 0, 0, 2, '')
    song.set_note(0, 1, 0, 3, 'G-4')
    song.set_effect(0, 2, 1, 'D00')
    song.set_note(0, 0, 2, 1, 'C-4')
    song.set_note(1, 0, 0, 0, 'D-4')
    song.set_note(1, 1, 0, 0, 'E-4')
    song.set_effect(1, 0, 1, 'C20')
    song.set_note(1, 0, 2, 0, 'off')
    stems = song.split_stems(by='instrument', prune_unused=False)
    assert list(stems) == [2, 3]
    assert stems[2].get_note(1, 0, 0).instrument_idx == 2
    assert stems[2].get_note(1, 1, 0).effect == 'C20'
    assert stems[2].get_note(1, 2, 0).period == 'off'
    assert stems[3].get_note(1, 0, 1).instrument_idx == 3
    assert all(stems[3].get_note(1, row, 0).is_empty() for row in (0, 1, 2))


@pytest.mark.parametrize('cls', [XMSong, ITSong, MPTMSong])
def test_sample_map_resolves_pitches_after_a_removed_latch(cls):
    song = _song(cls)
    if cls is XMSong:
        song.load_sample_from_raw(2, bytes(range(100)), 1)
        song.set_sample_map_range(2, 2, 'D-4', 'D-4')
    else:
        song.new_instrument('a', sample_idx=1)
        song.new_instrument('b', sample_idx=2)
        song.set_sample_map_range(2, 3, 'D-4', 'D-4')
    song.set_note(0, 0, 0, 2, 'C-4')
    song.set_note(0, 0, 1, 0, 'D-4')
    song.set_note(0, 0, 2, 0, 'E-4')
    assert list(song.split_stems(by='instrument')) == [2]
    stems = song.split_stems(by='sample', prune_unused=False)
    assert list(stems) == [2, 3]
    for key, stem in stems.items():
        _same_clock(song, stem)
        assert stem.get_used_samples() == [key]
        assert [stem.get_note(0, i, 0).period for i in range(3)] == (
            ['C-4', '', 'E-4'] if key == 2 else ['', 'D-4', ''])


def test_sfx_break_is_preserved_and_creates_no_stem():
    song = _song(SFXSong)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 2, 4, 0, 'brk')
    stem, = song.split_stems().values()
    _same_clock(song, stem)
    assert stem.get_note_raw(0, 4, 2).period == 'brk'


def test_conflicting_memory_in_one_pattern_loop_fails_without_editing():
    song = _song(MODSong)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 0, 1, 0, 'D-4', 'E60')
    song.set_note(0, 0, 2, 2, 'E-4', 'E61')
    original = song.to_bytes()
    with pytest.raises(ValueError, match='loop visits'):
        song.split_stems(by='instrument')
    assert song.to_bytes() == original
    _same_clock(song, song.split_stems()[0])


def test_mutations_are_isolated_and_the_source_grid_stays_lazy():
    song = _song(XMSong)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 1, 0, 1, 'C-4')
    song = load_song_from_bytes(song.to_bytes())
    original = song.to_bytes()
    stored = song.patterns[0]._stored_cells()
    first, second = song.split_stems().values()
    assert stored is not None and song.patterns[0]._stored_cells() is stored
    other = second.to_bytes()
    first.get_note_raw(0, 0, 0).period = 'D-4'
    first.get_sample(1, 1).waveform[0] = 0
    first.instruments[0].name = 'changed'
    first.add_pattern()
    assert second.to_bytes() == other
    assert song.to_bytes() == original


def test_empty_and_invalid_arguments():
    song = MODSong()
    song.set_effect(0, 1, 0, 'F80')
    assert song.split_stems() == song.split_stems(by='sample') == {}
    with pytest.raises(ValueError, match='by'):
        song.split_stems(by='track')
    with pytest.raises(TypeError, match='by'):
        song.split_stems(by=None)
    with pytest.raises(TypeError, match='prune_unused'):
        song.split_stems(prune_unused=1)


def test_second_effect_column_can_carry_an_imf_delay():
    song = _song(IMFSong)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_effect2(0, 1, 1, 'XE5')
    for by in ('channel', 'instrument', 'sample'):
        stem, = song.split_stems(by=by).values()
        _same_clock(song, stem)
        assert stem.get_note_raw(0, 1, 1).effect2 == 'XE5'


def test_ignored_it_tempo_does_not_start_playing():
    song = _song(ITSong)
    song.new_instrument('a', sample_idx=1)
    song.new_instrument('unmapped')
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 1, 1, 2, 'D-4', 'T96')
    for by in ('channel', 'instrument', 'sample'):
        for stem in song.split_stems(by=by).values():
            _same_clock(song, stem)


def test_extended_tempo_stays_on_its_channel():
    song = _song(MPTMSong)
    song.set_note(0, 1, 0, 1, 'C-4')
    song.set_effect(0, 2, 1, 'T01')
    song.set_effect(0, 2, 2, '#4D')
    stem, = song.split_stems(by='instrument').values()
    _same_clock(song, stem)
    assert stem.get_note_raw(0, 2, 2).effect == '#4D'


def test_subclass_and_mute_settings_survive():
    class SongWithMetadata(MODSong):
        pass

    song = _song(SongWithMetadata)
    song.set_channel_enabled(0, False)
    song.set_note(0, 0, 0, 2, 'C-4')
    stem, = song.split_stems().values()
    assert type(stem) is SongWithMetadata
    assert not stem.is_channel_enabled(0)
    stem.set_channel_enabled(0, True)
    assert not song.is_channel_enabled(0)


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_sample_mode_prunes_dormant_keyboards(cls):
    song = _song(cls)
    for i in (1, 2):
        song.new_instrument(str(i), sample_idx=i)
    song.set_instrument_mode(False)
    song.set_note(0, 0, 0, 2, 'C-4')
    stem = song.split_stems()[0]
    assert not stem.instruments and len(stem.samples) == 1
    assert stem.samples[0].waveform == song.samples[1].waveform
    assert len(song.split_stems(prune_unused=False)[0].instruments) == len(song.instruments) == 2


@pytest.mark.parametrize('cls', [MODSong, XMSong, S3MSong, ITSong, MPTMSong])
def test_sparse_stems_retain_only_stored_cells(cls):
    song = _song(cls)
    for channel in range(3):
        song.set_note(0, channel, 0, channel + 1, 'C-4')
    song.add_pattern()
    src = load_song_from_bytes(song.to_bytes())
    for stem in src.split_stems().values():
        assert all(p._stored_cells() is not None for p in stem.patterns)
        assert len(stem.patterns[0]._cells_by_channel()) == 1
        assert not stem.musical_diff(load_song_from_bytes(stem.to_bytes()))


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, S3MSong])
def test_aliased_loop_memory_in_stem(cls):
    song = _song(cls)
    song.set_note(0, 0, 0, 1, 'C-4')
    for row, effect in enumerate(('SB0', 'SB1', chr(0xe053) + '00')):
        song.get_note_raw(0, row, 1).effect = effect
    saved = load_song_from_bytes(song.to_bytes())
    _same_clock(saved, saved.split_stems()[0])


@pytest.mark.parametrize('unmapped', ['C-0', 'C-4'])
def test_it_volume_command_after_pitch_memory_change(unmapped):
    song = _song(ITSong)
    song.new_instrument('a', sample_idx=1)
    song.new_instrument('b', sample_idx=1)
    song.set_sample_for_note(2, unmapped, 0)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_note(0, 0, 1, 2, '', 'V00')
    song.set_note(0, 0, 2, 2, 'C-4')
    saved = load_song_from_bytes(song.to_bytes())
    if unmapped == 'C-4':
        # The source skips V00. Removing the preceding C-4 would activate it.
        with pytest.raises(ValueError, match='global volume'):
            saved.split_stems(by='instrument')
    else:
        # Writing the inherited C-4 keeps V00 active even with C-0 unmapped.
        first, second = saved.split_stems(by='instrument').values()
        for stem in (first, second):
            cell = load_song_from_bytes(stem.to_bytes()).get_note_raw(0, 1, 0)
            assert cell.effect == 'V00'
            assert cell.period == ('C-4' if stem is second else '')


def test_dbm_stem_cannot_activate_a_displaced_volume():
    from nodmod import DBMSong
    song = DBMSong()
    song.set_n_channels(2)
    song.load_sample_from_raw([0.25, -0.25] * 50, sample_width=1)
    song.set_note(0, 0, 0, 1, 'C-4', 'F06', 'G00')
    song.set_effect(0, 1, 0, '011')
    with pytest.raises(ValueError, match='global volume'):
        load_song_from_bytes(song.to_bytes()).split_stems()


def test_sparse_edit_limit_before_clock_or_join(monkeypatch):
    from nodmod import concatenate_songs
    song = MPTMSong()
    song.set_n_channels(127)
    song.resize_pattern(0, 1024)
    song.load_sample_from_raw(bytes([20, 40] * 32), 1)
    song.set_note(0, 0, 0, 1, 'C-5', 'B00')
    song = load_song_from_bytes(song.to_bytes())
    for _ in range(8):
        song.duplicate_pattern(0)
    song = load_song_from_bytes(song.to_bytes())
    monkeypatch.setattr(type(song.patterns[0]), '_build_grid', lambda self: pytest.fail('expanded sparse grid'))
    with pytest.raises(ValueError, match='grid'):
        song.split_stems()
    with pytest.raises(ValueError, match='grid'):
        concatenate_songs([song, song])


def test_s3m_local_command_does_not_count_as_global_volume():
    song = _song(S3MSong)
    song.set_note(0, 0, 0, 1, 'C-4')
    song.set_effect(0, 1, 1, 'W10')
    saved = load_song_from_bytes(song.to_bytes())
    _same_clock(saved, saved.split_stems()[0])


@pytest.mark.parametrize('speed, delay', [(6, 5), (6, 6), (6, 7), (7, 6), (9, 9), (10, 9)])
def test_xm_delay_respects_played_speed_and_sample_map(speed, delay):
    song = XMSong()
    song.new_instrument()
    song.new_instrument()
    for slot, level in [(1, .25), (1, .5), (2, .75)]:
        song.load_sample_from_raw(slot, [level, -level] * 64, 1)
    song.set_sample_map_range(1, 2, 'G-5', 'G-5')
    song.set_note(0, channel=1, row=0, instrument_idx=1, period='F-4')
    song.set_note(0, channel=1, row=2, instrument_idx=2, period='A-4', effect=f'ED{delay:X}')
    song.set_note(0, channel=1, row=5, instrument_idx=0, period='G-5')
    if speed != 6:
        song.set_speed(0, channel=3, row=1, ticks=speed)
    song = load_song_from_bytes(song.to_bytes())
    switch = delay < speed
    owner, local, flat = (2, 1, 3) if switch else (1, 2, 2)
    events = list(song.iter_note_events())
    assert [event.row for event in events] == ([0, 2, 5] if switch else [0, 5])
    assert (events[-1].instrument_idx, events[-1].sample_idx) == (owner, local)
    assert song.get_used_samples(scope='reachable') == [1, flat]
    assert song.get_used_instruments(scope='reachable') == ([1, 2] if switch else [1])
    assert list(song.iter_playback_rows(include_cells=True))[5].cells[1].instrument_idx == owner
    assert list(song.iter_rows(reachable_only=True))[5].cells[1].instrument_idx == owner
    assert song.get_note_raw(0, 2, 1).instrument_idx == 2

    for by, key in [('instrument', owner), ('sample', flat), ('channel', 1)]:
        for prune in (False, True):
            stems = song.split_stems(by=by, prune_unused=prune)
            attacks = []
            for source, stem in stems.items():
                loaded = load_song_from_bytes(stem.to_bytes())
                for event in loaded.iter_note_events():
                    if event.row == 5:
                        samples = loaded.instruments[event.instrument_idx - 1].samples
                        attacks.append((source, samples[event.sample_idx - 1].waveform))
            assert attacks == [(key, song.instruments[owner - 1].samples[local - 1].waveform)]

    changed = song.copy()
    wave = changed.instruments[0].samples[1].waveform
    for i in range(len(wave)):
        wave[i] = 0
    changes = song.musical_diff(load_song_from_bytes(changed.to_bytes()), max_differences=1)
    assert [(d.visit_idx, d.kind) for d in changes] == ([] if switch else [(5, 'sample')])


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('by', ['sample', 'instrument'])
@pytest.mark.parametrize('prune', [False, True])
def test_it_number_only_attack_inherits_pitch_across_orders(cls, by, prune):
    song = _song(cls)
    song.new_instrument('a', sample_idx=1)
    song.new_instrument('b', sample_idx=3)
    song.set_sample_for_note(2, 'A-4', 2)
    song.add_pattern()
    song.set_note(0, channel=0, row=0, instrument_idx=1, period='A-4')
    song.set_note(1, channel=0, row=5, instrument_idx=2, period='')
    song = load_song_from_bytes(song.to_bytes())
    before = song.to_bytes()
    assert [e.sample_idx for e in song.iter_note_events()] == [1, 2]
    assert song.get_used_samples(scope='reachable', order='first_use') == [1, 2]
    stems = song.split_stems(by=by, prune_unused=prune)
    assert list(stems) == [1, 2]
    loaded = load_song_from_bytes(stems[2].to_bytes())
    event, = loaded.iter_note_events()
    assert (event.order_idx, event.row, event.period) == (1, 5, 'A-4')
    assert loaded.get_sample(event.sample_idx).waveform == song.get_sample(2).waveform
    assert song.to_bytes() == before


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_it_number_only_without_history_or_during_same_voice(cls):
    song = _song(cls)
    song.new_instrument('a', sample_idx=1)
    song.new_instrument('b', sample_idx=2)
    song.set_sample_loop(1, 0, 100)
    song.set_note(0, 0, 0, 1, 'A-4')
    song.set_note(0, 1, 1, 2, '')   # no pitch on this channel
    song.set_note(0, 0, 2, 1, '')   # a volume reset, no new attack
    song.set_note(0, 0, 5, 1, 'G-5')
    assert song.get_used_samples(scope='reachable') == [1]
    stems = song.split_stems(by='sample')
    assert list(stems) == [1]
    assert stems[1].get_note_raw(0, 2, 0).instrument_idx == 1
    for result in (song, load_song_from_bytes(stems[1].to_bytes())):
        assert [(e.row, e.period) for e in result.iter_note_events()] == [(0, 'A-4'), (5, 'G-5')]


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('mapped', [True, False])
def test_it_skipped_note_cannot_supply_a_retrigger_pitch(cls, mapped):
    song = _song(cls)
    if mapped:
        song.new_instrument('a', sample_idx=1)
        song.new_instrument('b', sample_idx=3)
        song.set_sample_for_note(2, 'A-4', 2)
    song.set_note(0, 0, 0, 1, 'A-4')
    song.set_note(0, 0, 2, 2, 'D-4', 'SD6')
    song.set_note(0, 0, 5, 2, '')
    song = load_song_from_bytes(song.to_bytes())
    for by in ('sample', 'instrument'):
        for prune in (True, False):
            stem = song.split_stems(by=by, prune_unused=prune)[2]
            restored = load_song_from_bytes(stem.to_bytes())
            assert [(e.row, e.period) for e in restored.iter_note_events()] == [(5, 'A-4')]
    changed = song.copy()
    changed.get_sample(2).waveform[0] = 0
    assert [d.visit_idx for d in song.musical_diff(changed)] == [5]


@pytest.mark.parametrize('delay', [5, 6])
def test_xm_delayed_number_only_switch(delay):
    song = _song(XMSong)
    song.set_note(0, 1, 0, 1, 'A-4')
    song.set_note(0, 1, 2, 2, '', f'ED{delay}')
    song = load_song_from_bytes(song.to_bytes())
    expected = [1, 2] if delay == 5 else [1]
    assert song.get_used_samples(scope='reachable') == expected
    for by in ('instrument', 'sample'):
        for prune in (True, False):
            stems = song.split_stems(by=by, prune_unused=prune)
            assert list(stems) == expected
            if delay == 5:
                loaded = load_song_from_bytes(stems[2].to_bytes())
                event, = loaded.iter_note_events()
                assert (event.row, event.period, event.start_seconds) == (2, 'A-4', pytest.approx(.34))


@pytest.mark.parametrize('delay', [5, 6])
def test_xm_delay_alone_after_number_change(delay):
    song = _song(XMSong)
    song.set_note(0, 0, 0, 1, 'A-4')
    song.set_note(0, 0, 2, 2, '')
    song.set_effect(0, 0, 5, f'ED{delay}')
    song = load_song_from_bytes(song.to_bytes())
    for by in ('instrument', 'sample'):
        for prune in (True, False):
            stems = song.split_stems(by=by, prune_unused=prune)
            attacks = [(key, e.row, e.period) for key, stem in stems.items()
                       for e in load_song_from_bytes(stem.to_bytes()).iter_note_events()]
            assert attacks == [(1, 0, 'A-4')] + ([(2, 5, 'A-4')] if delay == 5 else [])


@pytest.mark.parametrize('effect', ['E92', 'R03'])
def test_unrelated_xm_delay_does_not_add_a_retrigger(effect):
    song = _song(XMSong)
    song.set_note(0, 0, 0, 1, 'A-4')
    song.set_effect(0, 1, 4, 'ED5')
    song.set_effect(0, 0, 5, effect)
    song = load_song_from_bytes(song.to_bytes())
    expected = [e.start_seconds for e in song.iter_note_events()]
    assert len(expected) >= 2
    for by in ('sample', 'instrument'):
        stem = load_song_from_bytes(song.split_stems(by=by)[1].to_bytes())
        assert [e.start_seconds for e in stem.iter_note_events()] == expected
        assert stem.get_note_raw(0, 5, 0).period == ''


@pytest.mark.parametrize('switch,volume', [(False, 0), (False, 32), (True, 0), (True, 32)])
def test_xm_delay_recall_keeps_channel_volume(switch, volume):
    song = _song(XMSong)
    song.set_note(0, 0, 0, 1, 'A-4')
    if switch:
        song.set_note(0, 0, 2, 2, '')
        song.get_sample(2, 1).volume = volume
    else:
        song.set_effect(0, 0, 2, f'C{volume:02X}')
    song.set_effect(0, 0, 5, 'ED5')
    song = load_song_from_bytes(song.to_bytes())
    expected = [(e.row, e.volume) for e in song.iter_note_events()]
    for by in ('instrument', 'sample'):
        for prune in (True, False):
            stems = song.split_stems(by=by, prune_unused=prune)
            actual = [(e.row, e.volume) for stem in stems.values()
                      for e in load_song_from_bytes(stem.to_bytes()).iter_note_events()]
            assert actual == expected


def test_xm_delay_recall_cannot_displace_a_volume_command():
    song = _song(XMSong)
    song.set_note(0, 0, 0, 1, 'A-4')
    song.set_note(0, 0, 2, 2, '')
    song.get_sample(2, 1).volume = 0
    song.set_note(0, 0, 5, 0, '', 'ED5', vol_cmd='p', vol_val=32)
    before = song.to_bytes()
    with pytest.raises(ValueError, match='inherited XM volume.*occupied volume column'):
        song.split_stems(by='instrument')
    assert song.to_bytes() == before


@pytest.mark.parametrize('volume', [0, 32, 64])
def test_xm_delay_recall_keeps_explicit_volume(volume):
    song = _song(XMSong)
    song.set_note(0, 0, 0, 1, 'A-4')
    song.set_note(0, 0, 2, 2, '')
    song.set_note(0, 0, 5, 0, '', 'ED5', vol_cmd='v', vol_val=volume)
    song = load_song_from_bytes(song.to_bytes())
    stem = load_song_from_bytes(song.split_stems(by='instrument')[2].to_bytes())
    assert stem.get_note_raw(0, 5, 0).vol_val == volume
    for result in (song, stem):
        events = [(e.period, e.volume) for e in result.iter_note_events() if e.row == 5]
        assert events == ([('A-4', volume)] if volume else [])
