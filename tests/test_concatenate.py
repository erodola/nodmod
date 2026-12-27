"""The ordered rows, bank references and sounds of same-format song joins."""

import pytest

from nodmod import (
    DIGISong, EFFECT_CODES, IMFSong, ITSong, MODSong, MPTMSong, S3MSong, XMSong, concatenate_songs, load_song_from_bytes,
)
from nodmod._formats import FORMATS


def test_fixed_restart_layouts_do_not_request_a_stored_restart():
    from nodmod import AMFSong, PSMSong
    for song in (AMFSong(), PSMSong(dialect='old')):
        joined = concatenate_songs([song, song])
        assert joined.get_restart_position() is None
        assert joined.get_duration() == pytest.approx(2 * song.get_duration())


def _tone(cls, amplitude):
    song = cls()
    data = [amplitude, -amplitude] * 64
    if song.file_extension in ('xm', 'imf', 'mdl', 'ams'):
        song.load_sample_from_raw(song.new_instrument('tone'), data, 1)
    elif song.file_extension == 'gt2':
        song.new_instrument('tone', sample_idx=song.load_sample_from_raw(data, sample_width=1))
    elif song.file_extension in ('mod', 'sfx', 'stp', 'digi', 'med', 'okt', 'mtm', 'dsym'):
        song.load_sample_from_raw(data, 1)
    else:
        song.load_sample_from_raw(data, sample_width=1)
    song.set_note(0, 0, 1, 1, 'C-4')
    return song


def _assert_timing(result, *sources):
    actual = iter(result.iter_playback_rows())
    start = order = 0
    for song in sources:
        for expected in song.iter_playback_rows():
            row = next(actual)
            assert (row.sequence_idx, row.row) == (expected.sequence_idx + order, expected.row)
            assert (row.speed, row.tempo) == (expected.speed, expected.tempo)
            assert row.end_sec == pytest.approx(start + expected.end_sec, abs=1e-9)
        start += song.get_song_duration()
        order += len(song.pattern_seq)
    assert next(actual, None) is None
    assert result.get_song_duration() == pytest.approx(start, abs=1e-9)


@pytest.mark.parametrize('fmt', FORMATS, ids=lambda fmt: fmt.name)
def test_loaded_songs_retain_both_samples_and_trigger_times(fmt):
    a, b = [load_song_from_bytes(_tone(fmt.load_class(), level).to_bytes()) for level in (.25, .75)]
    before = a.to_bytes(), b.to_bytes()
    joined = concatenate_songs((a, b))
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        assert type(result) is type(a)
        _assert_timing(result, a, b)
        left, right = result.iter_note_events()
        assert (left.instrument_idx, right.instrument_idx) == (1, 2)
        assert right.start_sec == pytest.approx(a.get_song_duration() + next(b.iter_note_events()).start_sec)
        waves = [sample.waveform for sample in result._all_samples() if sample.length]
        assert len(waves) == 2 and max(waves[0]) < max(waves[1])
    assert (a.to_bytes(), b.to_bytes()) == before


@pytest.mark.parametrize('cls', [MODSong, XMSong, ITSong, S3MSong])
def test_internal_jumps_early_terminal_jump_break_and_last_loop(cls):
    a, b = cls(), cls()
    for _ in range(3):
        a.add_pattern()
        b.add_pattern()
    a.set_position_jump(0, 0, 2, 2)
    a.set_position_jump(2, 0, 5, 0)
    a.set_pattern_break(2, 1, 5, 1)
    b.set_position_jump(0, 0, 3, 2)
    b.set_position_jump(2, 0, 4, 0)
    joined = concatenate_songs([a, b])
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        _assert_timing(result, a, b)
        assert result.get_note_raw(0, 2, 0).effect == 'B02'
        assert result.get_note_raw(2, 5, 0).effect == 'B04'
        assert result.get_note_raw(4, 3, 0).effect == 'B06'
        assert result.get_note_raw(6, 4, 0).effect == 'B04'
        assert result.get_loop_info().loop_start_order == 4


@pytest.mark.parametrize('cls', [MODSong, XMSong, ITSong, S3MSong])
def test_resets_are_local_to_first_order_and_keep_existing_effect(cls):
    a, b = cls(), cls()
    a.set_speed(0, 0, 1, 3)
    a.set_tempo(0, 1, 1, 160)
    if cls is not MODSong:
        a.set_global_volume(0, 2, 1, 20)
    if cls in (ITSong, S3MSong):
        b.global_volume = 50
    b.set_effect(0, 0, 0, 'SE1' if cls in (ITSong, S3MSong) else 'EE1')
    b.set_speed(0, 0, 3, 7)
    b.set_sequence([0, 0])
    before = b.to_bytes()
    joined = concatenate_songs([a, b])
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        _assert_timing(result, a, b)
        assert result.pattern_seq[1] != result.pattern_seq[2]
        first = [result.get_note_raw(1, 0, i).effect for i in range(4)]
        assert first[:3] == (['SE1', 'A06', 'T7D'] if cls in (ITSong, S3MSong) else ['EE1', 'F06', 'F7D'])
        assert first[3] == {XMSong: 'G40', MODSong: ''}.get(cls, 'V32')
        assert result.get_note_raw(2, 0, 1).effect == ''
    assert b.to_bytes() == before


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_shared_it_keyboard_samples_empty_keys_and_unplayed_samples(cls):
    a, b = _tone(cls, .25), _tone(cls, .5)
    for song in (a, b):
        song.set_instrument_mode(True, create_instruments=False)
    a.new_instrument('lead', sample_idx=1)
    b.load_sample_from_raw(bytes(range(96)), 1, name='unplayed')
    b.new_instrument('first', sample_idx=1)
    b.new_instrument('second', sample_idx=1)
    b.instruments[1].keyboard[0] = (5, 0)
    b.set_note(0, 0, 3, 2, 'D-4')
    b.set_note(0, 0, 4, 0, 'E-4')
    joined = concatenate_songs([a, b])
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        assert [i.name for i in result.instruments] == ['lead', 'first', 'second']
        assert result.instruments[2].keyboard[0] == (5, 0)
        assert [i.keyboard[1] for i in result.instruments] == [(1, 1), (1, 2), (1, 2)]
        assert result.samples[2].name == 'unplayed'
        assert result.get_note_raw(1, 4, 0).instrument_idx == 0
        assert result.get_note(1, 4, 0).instrument_idx == 3
    joined.instruments[1].keyboard[1] = (1, 0)
    assert b.instruments[0].keyboard[1] == (1, 1)


def test_xm_nested_bank_and_three_parts_keep_original_timing():
    a, b = _tone(XMSong, .25), _tone(XMSong, .5)
    b.set_n_channels(10)
    b.set_default_tempo(139)
    b.set_default_speed(5)
    b.load_sample_from_raw(1, bytes(range(96)), 1)
    b.set_sample_map_range(1, 2, 'D-4', 'D-4')
    b.new_instrument('unused')
    b.set_note(0, 1, 0, 1, 'D-4')
    b.set_effect(0, 0, 2, 'E60')
    b.set_effect(0, 0, 4, 'E62')
    joined = concatenate_songs([a, b, a])
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        _assert_timing(result, a, b, a)
        assert result.get_restart_position() == 2
        assert result.n_channels == 10
        assert [i.name for i in result.instruments] == ['tone', 'tone', 'unused', 'tone']
        assert result.instruments[1].sample_map == b.instruments[0].sample_map
        assert result.get_note_raw(2, 1, 0).instrument_idx == 4
    joined.instruments[3].samples[0].waveform[0] = 0
    assert joined.instruments[0].samples[0].waveform[0] == a.instruments[0].samples[0].waveform[0] != 0


def test_it_jump_counts_skip_markers_before_relocation():
    a, b = ITSong(), ITSong()
    b.add_pattern()
    b.add_pattern()
    b.order_list_raw = [0, 254, 1, 2, 255]
    b.set_effect(0, 0, 0, 'B03')
    b.set_effect(2, 0, 4, 'B00')
    joined = concatenate_songs([a, b])
    assert joined.get_note_raw(1, 0, 0).effect == 'B03'
    assert joined.get_note_raw(3, 4, 0).effect == 'B01'
    _assert_timing(joined, a, b)


def test_silent_fixed_slots_and_unplayed_patterns_are_not_reused():
    a, b = MODSong(), _tone(MODSong, .5)
    a.set_note(0, 0, 0, 1, 'C-4')
    a.samples[1].name = 'reserved'
    b.add_pattern()
    b.set_note(1, 0, 2, 1, 'D-4')
    b.set_sequence([0])
    joined = concatenate_songs([a, b])
    assert joined.get_note_raw(1, 1, 0).instrument_idx == 3
    assert joined.patterns[2].data[0][2].instrument_idx == 3
    assert joined.get_sample(3).waveform == b.get_sample(1).waveform
    assert not joined.get_sample(1).length and joined.get_sample(2).name == 'reserved'


def test_rejects_mixed_inputs_before_copying(monkeypatch):
    a = MODSong()
    monkeypatch.setattr(a, 'copy', lambda: pytest.fail('copied before checking formats'))
    with pytest.raises(TypeError, match='formats'):
        concatenate_songs([a, a, XMSong()])
    with pytest.raises(TypeError):
        concatenate_songs([a, None])
    with pytest.raises(ValueError, match='at least two'):
        concatenate_songs([a])
    with pytest.raises(ValueError, match='on_overflow'):
        concatenate_songs([a, a], on_overflow='truncate')


def test_conflicts_and_overflow_do_not_edit_sources():
    a, b = _tone(MODSong, .5), MODSong()
    b.set_note(0, 0, 0, 0, 'D-4')
    with pytest.raises(ValueError, match='recall'):
        concatenate_songs([a, b])
    a.set_speed(0, 0, 1, 2)
    for channel in range(b.n_channels):
        b.set_note(0, channel, 0, 1, 'C-4', 'C20')
    before = a.to_bytes(), b.to_bytes()
    with pytest.raises(ValueError, match='free effects'):
        concatenate_songs([a, b])
    assert (a.to_bytes(), b.to_bytes()) == before
    a.set_speed(0, 0, 1, 6)
    for sample in a.samples:
        sample.name = 'full'
    with pytest.raises(ValueError, match='sample slots'):
        concatenate_songs([a, b])
    a.set_sequence([0] * 128)
    with pytest.raises(ValueError, match='orders'):
        concatenate_songs([a, b])


def test_it_mode_mismatch_and_unrepresentable_memory_are_refused():
    a, b = ITSong(), ITSong()
    a.set_effect(0, 3, 5, 'T01')
    b.set_effect(0, 3, 3, 'T00')
    with pytest.raises(ValueError, match='preserve playback'):
        concatenate_songs([a, b])
    b.new_instrument()
    with pytest.raises(ValueError, match='uses_instruments'):
        concatenate_songs([a, b])


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, S3MSong])
def test_final_row_tempo_slide_also_needs_a_reset(cls):
    a, b = cls(), cls()
    a.set_effect(0, 3, 63, 'T01')
    joined = concatenate_songs([a, b])
    assert joined.get_note_raw(1, 0, 0).effect == 'T7D'
    _assert_timing(joined, a, b)


def test_same_input_keeps_unplayed_mod_pattern_when_saved():
    a = _tone(MODSong, .25)
    a.add_pattern()
    a.set_note(1, 0, 10, 1, 'G-4')
    a.set_sequence([0])
    loaded = load_song_from_bytes(concatenate_songs([a, a]).to_bytes())
    assert loaded.pattern_seq == [0, 2]
    assert loaded.patterns[3].data[0][10].instrument_idx == 2


def test_hidden_orders_are_not_activated():
    a = ITSong()
    a.add_pattern()
    a.set_sequence([0])
    a.order_list_raw = [0, 255, 1]
    with pytest.raises(ValueError, match='after an end marker'):
        concatenate_songs([a, ITSong()])


@pytest.mark.parametrize('fmt', [fmt for fmt in FORMATS if fmt.name == 'stx'
                                 or 'position_jump' in EFFECT_CODES[fmt.name]], ids=lambda fmt: fmt.name)
def test_position_jump_formats_relocate_terminal_and_final_jump(fmt):
    a, b = fmt.load_class()(), fmt.load_class()()
    for song in (a, b):
        song.set_position_jump(0, 0, 9, 0)
    joined = concatenate_songs([a, b])
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        _assert_timing(result, a, b)
        assert result.get_loop_info().loop_start_order == 1


def test_it_unmapped_note_cannot_carry_a_boundary_volume_command():
    a, b = ITSong(), ITSong()
    for song in (a, b):
        song.new_instrument('silent')
    b.global_volume = 64
    b.set_note(0, 0, 0, 1, 'C-4')
    for ch in range(1, b.n_channels):
        b.set_effect(0, ch, 0, 'D10')
    with pytest.raises(ValueError, match='free effects'):
        concatenate_songs([a, b])


def test_numpy_indices_are_accepted_by_bank_and_order_mapping():
    np = pytest.importorskip('numpy')
    a, b = _tone(MODSong, .25), _tone(MODSong, .5)
    b.pattern_seq = [np.int64(0)]
    b.patterns[0].data[0][1].instrument_idx = np.int64(1)
    joined = concatenate_songs([a, b])
    assert joined.pattern_seq == [0, 1]
    assert joined.get_note_raw(1, 1, 0).instrument_idx == 2


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, S3MSong])
def test_command_aliases_at_boundary(cls):
    a, b = cls(), cls()
    a.get_note_raw(0, 1, 0).effect = chr(0xe056) + '00'
    b.get_note_raw(0, 5, 0).effect = chr(0xe042) + '00'
    a, b = [load_song_from_bytes(song.to_bytes()) for song in (a, b)]
    result = concatenate_songs([a, b])
    assert result.get_note_raw(1, 5, 0).effect == 'B01'
    assert any(result.get_note_raw(1, 0, c).effect == f'V{b.global_volume:02X}' for c in range(b.n_channels))


def test_mapped_instrument_only_volume_wins_at_join():
    a, b = [_tone(ITSong, 0.25) for _ in range(2)]
    for song in (a, b):
        song.new_instrument('mapped', sample_idx=1)
    a.set_global_volume(0, 0, 3, 0)
    b.set_note(0, 0, 0, 1, '', 'V20')
    joined = concatenate_songs([a, b])
    assert [cell.effect for cell in joined.iter_cells() if cell.sequence_idx == 1 and cell.effect] == ['V20']


@pytest.mark.parametrize('fmt', ['stm', 'ptm', 'ult'])
def test_reserve_unused_sample_with_stored_rate(fmt):
    cls = next(spec for spec in FORMATS if spec.name == fmt).load_class()
    a, b = cls(), cls()
    b.set_sample_rate(1, 11111)
    b = load_song_from_bytes(b.to_bytes())
    joined = concatenate_songs([a, b])
    assert joined.samples[0].c2spd == 11111


def test_join_stops_at_combined_step_budget(monkeypatch):
    from nodmod import _concatenate
    monkeypatch.setattr(_concatenate, '_MAX_STEPS', 70, raising=False)
    with pytest.raises(ValueError, match='70'):
        concatenate_songs([ITSong(), ITSong()])


@pytest.mark.parametrize('cls', [ITSong, MPTMSong, XMSong])
def test_volume_on_muted_channel_is_still_global(cls):
    a, b = cls(), cls()
    for song in (a, b):
        song.set_channel_enabled(0, False)
    a.set_global_volume(0, 1, 1, 0)
    b.set_global_volume(0, 0, 0, 32)
    result = concatenate_songs([a, b])
    assert not result.get_note_raw(1, 0, 1).effect


@pytest.mark.parametrize('fmt, speed, volume', [('imf', '106', 'V30'), ('mdl', 'F06', 'C30'), ('ams', '0F06', '2C30')])
def test_suppressed_volume_needs_a_reset(fmt, speed, volume):
    cls = next(spec for spec in FORMATS if spec.name == fmt).load_class()
    a, b = cls(), cls()
    a.set_global_volume(0, 0, 1, 0)
    b.set_effect(0, 0, 0, speed)
    b.set_effect2(0, 0, 0, volume)
    joined = concatenate_songs([a, b])
    assert joined.decode_effect(joined.get_note_raw(1, 0, 1).effect).name == 'global_volume'


def test_dbm_reset_cannot_displace_a_played_volume():
    from nodmod import DBMSong
    song = DBMSong()
    song.set_n_channels(2)
    song.load_sample_from_raw([0.25, -0.25] * 50, sample_width=1)
    song.set_note(0, 0, 0, 1, 'C-4', 'F06', 'G00')
    prior = song.copy()
    prior.set_effect(0, 1, 0, '011')
    prior.set_effect(0, 1, 1, 'F99')
    with pytest.raises(ValueError, match='free effects'):
        concatenate_songs([prior, song])


def test_join_refuses_newly_active_global_volume_after_boundary():
    a, b = [_tone(ITSong, 0.25) for _ in range(2)]
    for song in (a, b):
        song.new_instrument('a', sample_idx=1)
        song.new_instrument('b', sample_idx=1)
        song.instruments[1].keyboard[0] = (0, 0)
    b.set_note(0, 0, 1, 2, '', 'V00')
    b.set_note(0, 0, 2, 2, 'C-4')
    with pytest.raises(ValueError, match='global volume'):
        concatenate_songs([a, b])


def test_budget_uses_padded_width(monkeypatch):
    s = MPTMSong()
    s.set_n_channels(1)
    s.resize_pattern(0, 1024)
    s.set_note(0, 0, 0, 1, 'C-5', 'B00')
    song = load_song_from_bytes(s.to_bytes())
    for _ in range(8):
        song.duplicate_pattern(0)
    song = load_song_from_bytes(song.to_bytes())
    other = MPTMSong()
    other.set_n_channels(127)
    monkeypatch.setattr(type(song.patterns[0]), '_build_grid', lambda self: pytest.fail('expanded sparse grid'))
    with pytest.raises(ValueError, match='grid'):
        concatenate_songs([song, other])


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('effect,volume', [('WFE', 14), ('WFA', 10), ('W2F', 10)])
def test_volume_reset_must_precede_fine_slide(cls, effect, volume):
    a, b = cls(), _tone(cls, .25)
    b.global_volume = volume
    b.set_effect(0, 0, 0, effect)
    before = a.to_bytes(), b.to_bytes()
    with pytest.raises(ValueError, match='global volume.*fine slide'):
        concatenate_songs([a, b])
    assert (a.to_bytes(), b.to_bytes()) == before

    # An earlier slot is available, but would normally be taken by the speed reset.
    a.set_speed(0, 0, 1, 3)
    b.set_effect(0, 0, 0, '')
    b.set_effect(0, 1, 0, effect)
    before = a.to_bytes(), b.to_bytes()
    joined = concatenate_songs([a, b])
    for result in (joined, load_song_from_bytes(joined.to_bytes())):
        assert [result.get_note_raw(1, 0, ch).effect for ch in range(3)] == [f'V{volume:02X}', effect, 'A06']
    assert (a.to_bytes(), b.to_bytes()) == before

    b.set_effect(0, 0, 0, 'D10')
    with pytest.raises(ValueError, match='fine slide'):
        concatenate_songs([a, b])


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
@pytest.mark.parametrize('slide,override', [('W02', ''), ('WFE', 'V40')])
def test_ordinary_slide_or_absolute_override_needs_no_earlier_slot(cls, slide, override):
    a, b = cls(), _tone(cls, .25)
    b.global_volume = 14
    b.set_effect(0, 0, 0, slide)
    b.set_effect(0, 1, 0, override)
    joined = load_song_from_bytes(concatenate_songs([a, b]).to_bytes())
    assert [joined.get_note_raw(1, 0, ch).effect for ch in range(3)] == [slide, override or 'V0E', '']


@pytest.mark.parametrize('mode', [False, True])
@pytest.mark.parametrize('pickup', [0, 3])
def test_mptm_number_only_pickup_cannot_inherit_pitch(mode, pickup):
    a, middle, b = MPTMSong(), MPTMSong(), MPTMSong()
    for part in (a, middle, b):
        part.load_sample_from_raw([.25, -.25] * 64, 1)
        if mode:
            part.new_instrument('pulse', sample_idx=1)
    a.set_note(0, 0, 0, 1, 'D-4')
    b.set_note(0, 0, pickup, 1, '')
    b.set_note(0, 0, 4, 1, 'G-5')
    assert [e.period for e in b.iter_note_events()] == ['G-5']
    parts = [a, middle, b]
    before = [s.to_bytes() for s in parts]
    with pytest.raises(ValueError, match=f'Part 3, order 0, row {pickup}, channel 0.*pitch'):
        concatenate_songs(parts)
    assert [s.to_bytes() for s in parts] == before

    # The outgoing pitch on a different channel is harmless.
    a.clear_pattern(0)
    a.set_note(0, 1, 0, 1, 'D-4')
    joined = load_song_from_bytes(concatenate_songs(parts).to_bytes())
    assert [(e.order_idx, e.period) for e in joined.iter_note_events()] == [(0, 'D-4'), (2, 'G-5')]


def test_mptm_own_pitch_allows_number_only_after_join_and_outgoing_tail():
    a, b = _tone(MPTMSong, .25), _tone(MPTMSong, .5)
    a.set_sample_loop(1, 0, 128)
    b.set_note(0, 0, 1, 1, 'G-5')
    b.set_note(0, 0, 4, 1, '')
    joined = load_song_from_bytes(concatenate_songs([a, b]).to_bytes())
    events = list(joined.iter_note_events())
    assert events[0].end_sec > a.get_song_duration()
    assert [e.period for e in events[1:]] == ['G-5', 'G-5']


@pytest.mark.parametrize('cls', [IMFSong, MODSong, DIGISong])
def test_join_refuses_incompatible_mix_levels_in_both_orders(cls):
    a, b = _tone(cls, .25), _tone(cls, .25)
    if cls is IMFSong:
        b.set_amplification(4)
    else:
        a.set_n_channels(4)
        b.set_n_channels(8)
    a, b = [load_song_from_bytes(song.to_bytes()) for song in (a, b)]
    before = a.to_bytes(), b.to_bytes()
    for parts in ([a, b], [b, a]):
        with pytest.raises(ValueError, match='mix level'):
            concatenate_songs(parts)
    assert (a.to_bytes(), b.to_bytes()) == before


@pytest.mark.parametrize('cls, width', [(XMSong, 4), (MODSong, 8)])
def test_join_preserves_compatible_padding(cls, width):
    a, b = _tone(cls, .25), _tone(cls, .25)
    a.set_n_channels(width)
    b.set_n_channels(width + 2)
    joined = load_song_from_bytes(concatenate_songs([a, b]).to_bytes())
    assert joined.n_channels == width + 2
    assert [e.period for e in joined.iter_note_events()] == ['C-4', 'C-4']


def test_mptm_skipped_pitch_does_not_replace_memory():
    a, b = _tone(MPTMSong, .25), _tone(MPTMSong, .5)
    b.set_note(0, 0, 1, 1, 'G-5', 'SD6')
    b.set_note(0, 0, 4, 1, '')
    with pytest.raises(ValueError, match='Part 2.*channel 0.*pitch'):
        concatenate_songs([a, b])
    a.set_effect(0, 0, 1, 'SD6')
    joined = load_song_from_bytes(concatenate_songs([a, b]).to_bytes())
    assert not list(joined.iter_note_events())


@pytest.mark.parametrize('cls', [IMFSong, MODSong, DIGISong])
def test_inactive_mix_setting_does_not_prevent_join(cls):
    a, b = _tone(cls, .25), cls()
    if cls is IMFSong:
        b.set_amplification(4)
    else:
        a.set_n_channels(8)
        b.set_n_channels(4)
    joined = load_song_from_bytes(concatenate_songs([a, b]).to_bytes())
    assert [e.period for e in joined.iter_note_events()] == ['C-4']


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_aliased_fine_slide_cannot_be_overwritten(cls):
    incoming = _tone(cls, .25)
    incoming.global_volume = 14
    incoming.get_note_raw(0, 0, 0).effect = chr(0xe057) + 'FE'
    incoming = load_song_from_bytes(incoming.to_bytes())
    with pytest.raises(ValueError, match='fine slide'):
        concatenate_songs([cls(), incoming])


@pytest.mark.parametrize('cls', [ITSong, MPTMSong])
def test_volume_slide_recall_at_part_boundary(cls):
    a, b = cls(), _tone(cls, .25)
    b.global_volume = 14
    b.set_effect(0, 1, 0, 'W00')
    a.set_effect(0, 2, 10, 'WFE')
    concatenate_songs([a, b])  # Separate channel memory.
    a.set_effect(0, 1, 10, 'WFE')
    before = a.to_bytes(), b.to_bytes()
    with pytest.raises(ValueError, match='preserve global volume'):
        concatenate_songs([a, b])
    assert (a.to_bytes(), b.to_bytes()) == before


@pytest.mark.parametrize('period', ['', 'G-5'])
@pytest.mark.parametrize('mapped', [False, True])
def test_skipped_mptm_pickup_cannot_supply_an_instrument(period, mapped):
    a, b = MPTMSong(), MPTMSong()
    for part in (a, b):
        part.load_sample_from_raw([.25, -.25] * 64, 1)
        if mapped:
            part.new_instrument('a', sample_idx=1)
    a.set_note(0, 0, 1, 1, 'C-4')
    b.set_note(0, 0, 2, 1, period, 'SD6')
    b.set_note(0, 0, 5, 0, 'D-4')
    with pytest.raises(ValueError, match='previous song.*instrument'):
        concatenate_songs([a, b])
    assert not list(b.iter_note_events())
    assert list(b.iter_playback_rows(include_cells=True))[5].cells[0].instrument_idx == 0


def test_dsym_join_requires_compatible_command_masks():
    from nodmod import DSymSong
    left, right = DSymSong(), DSymSong()
    right.set_effect_enabled(0x32, False)
    with pytest.raises(ValueError, match='effect'):
        concatenate_songs([left, right])


def test_gt2_join_preserves_keyboard_gains_and_shared_programs():
    from nodmod import GT2Song, GT2Envelope
    left, right = _tone(GT2Song, 20), _tone(GT2Song, 30)
    left.volume_envelopes[1] = GT2Envelope('Left')
    left.get_instrument(1).volume_envelope = 1
    right.set_sample_pcm(3, bytes([10] * 64))
    right.get_instrument(1).keyboard[48] = (2, 3)
    right.new_instrument('shared', sample_idx=1)
    right.new_instrument('gain', sample_idx=3)
    right.get_instrument(3).volume = 128
    right.volume_envelopes[1] = GT2Envelope('Right')
    for i in [1, 2]:
        right.get_instrument(i).volume_envelope = 1
    before = [s.to_bytes() for s in (left, right)]
    song = load_song_from_bytes(concatenate_songs([left, right]).to_bytes())
    inst = song.get_instrument(2)
    shift, slot = inst.keyboard[48]
    assert shift == 2 and song.get_instrument(slot).volume == 128
    assert inst.volume_envelope == song.get_instrument(3).volume_envelope
    assert song.volume_envelopes[inst.volume_envelope].name == 'Right'
    assert song.get_instrument(4).volume_envelope == 0
    assert song.volume_envelopes[1].name == 'Left'
    assert [s.to_bytes() for s in (left, right)] == before


def test_gt2_join_cannot_change_existing_sample_gain_or_channel_volume():
    from nodmod import GT2Song
    left, right = _tone(GT2Song, 20), _tone(GT2Song, 30)
    left.set_sample_pcm(2, bytes([10] * 64))
    left.get_instrument(1).keyboard[48] = (0, 2)
    right.get_instrument(1).volume = 128
    joined = load_song_from_bytes(concatenate_songs([left, right]).to_bytes())
    assert [joined.get_instrument(i).volume for i in [2, 3]] == [256, 128]
    right.channel_volumes[1] = 128
    with pytest.raises(ValueError, match='channel_volumes'):
        concatenate_songs([left, right])


def test_dsym_join_renumbers_full_native_jump():
    from nodmod import DSymSong
    song = DSymSong()
    song.set_effect(0, 0, 1, '0BFFF')
    joined = concatenate_songs([song, DSymSong()])
    assert joined.get_note_raw(0, 1, 0).effect == 'B01'
    assert song.get_note_raw(0, 1, 0).effect == '0BFFF'
