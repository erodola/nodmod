"""Played-order comparisons where the same cells or PCM can have different consequences."""
from array import array

import pytest

import nodmod as n

_PCM = bytes([20, 40, 236, 216] * 64)
_IT = (n.ITSong, n.MPTMSong)


def _reload(song):
    return n.load_song_from_bytes(song.to_bytes())


def _pulse(cls, channel=0, row=0):
    song = cls()
    if cls in (n.XMSong, n.IMFSong, n.AMSSong):
        song.load_sample_from_raw(song.new_instrument(), _PCM, 1)
    elif cls in _IT:
        song.load_sample_from_raw(_PCM, 1)
    else:
        song.set_sample_pcm(1, array('b', _PCM))
    song.set_note(0, channel, row, 1, 'C-4')
    return song


def _check_visits(a, b, visits):
    for unordered in (False, True):
        assert [d.visit_idx for d in a.musical_diff(b, ignore_channel_order=unordered)] == visits


@pytest.mark.parametrize('cls', [n.IMFSong, n.MODSong, n.DIGISong, n.XMSong])
def test_gain_at_first_attack(cls):
    a = _pulse(cls, row=1)
    if cls != n.IMFSong:
        a.set_n_channels(4)
    b = a.copy()
    _check_visits(a, b, [])
    if cls == n.IMFSong:
        b.set_amplification(4)
    else:
        b.set_n_channels(8)
    for x, y in ((a, b), (_reload(b), _reload(a))):
        _check_visits(x, y, [] if cls == n.XMSong else [1])


def _bank(cls, check=None):
    song = cls()
    for i in (1, 2):
        song.load_sample_from_raw(_PCM, 1)
        song.set_sample_loop(i, 0, len(_PCM))
        if check is not None:
            song.new_instrument('Pulse', 1)
            inst = song.instruments[-1]
            inst.new_note_action = 1
            inst.duplicate_check_type = check
            inst.duplicate_check_action = 0
    song.set_note(0, 0, 0, 1, 'C-5')
    return song


@pytest.mark.parametrize('cls', _IT)
@pytest.mark.parametrize('check', [0, 2, 3])
def test_duplicate_checks_follow_voices(cls, check):
    a = _bank(cls, check)
    a.set_note(0, 0, 4, 1, 'D-5')
    b = a.copy()
    if check == 2:
        b.instruments[0].keyboard[62] = (62, 2)
    else:
        b.set_note(0, 0, 4, 2, 'D-5')
    assert next(a.iter_note_events()).end_sec == pytest.approx(0.48 if check else 7.68)
    assert next(b.iter_note_events()).end_sec == pytest.approx(7.68)
    _check_visits(_reload(a), _reload(b), [4] if check else [])
    if check == 2:
        b.instruments[0].keyboard[60] = (60, 2)
    else:
        b.set_note(0, 0, 0, 2, 'C-5')
    _check_visits(a, b, [])


@pytest.mark.parametrize('cls', _IT)
def test_duplicate_of_background_voice(cls):
    a = _bank(cls, 3)
    a.set_note(0, 0, 2, 2, 'D-5')
    a.set_note(0, 0, 4, 1, 'E-5')
    b = a.copy()
    b.set_note(0, 0, 4, 2, 'E-5')
    # Both keep one background voice, but the surviving attacks differ.
    assert next(a.iter_note_events()).end_sec == pytest.approx(0.48)
    assert next(b.iter_note_events()).end_sec == pytest.approx(7.68)
    _check_visits(a, b, [4])


@pytest.mark.parametrize('cls', _IT)
def test_duplicate_checks_survive_bank_permutation(cls):
    a = _bank(cls, 2)
    a.instruments[1].keyboard[62] = (62, 2)
    a.set_note(0, 0, 2, 2, 'D-5')
    a.set_note(0, 0, 4, 1, 'C-5')
    b = a.copy()
    b.instruments.reverse()
    b.samples.reverse()
    for instrument in b.instruments:
        instrument.keyboard = [(pitch, 3 - sample) for pitch, sample in instrument.keyboard]
    for row, slot, pitch in ((0, 2, 'C-5'), (2, 1, 'D-5'), (4, 2, 'C-5')):
        b.set_note(0, 0, row, slot, pitch)
    _check_visits(_reload(a), _reload(b), [])


@pytest.mark.parametrize('cls', _IT)
def test_number_only_after_sample_has_ended(cls):
    a = _pulse(cls)
    a.load_sample_from_raw(_PCM, 1)
    b = a.copy()
    a.set_note(0, 0, 4, 1, '')
    b.set_note(0, 0, 4, 2, '')
    assert [len(list(s.iter_note_events())) for s in (a, b)] == [2, 2]
    _check_visits(a, b, [])


@pytest.mark.parametrize('cls', _IT)
def test_compatible_glide_can_restart_without_another_note(cls):
    a = _bank(cls)
    a.flags |= 0x20
    assert a.uses_compatible_gxx
    b = a.copy()
    a.set_note(0, 0, 4, 1, 'D-5', 'G08')
    b.set_note(0, 0, 4, 2, 'D-5', 'G08')
    assert [len(list(s.iter_note_events())) for s in (a, b)] == [1, 1]
    _check_visits(a, b, [4])


@pytest.mark.parametrize('cls', _IT)
@pytest.mark.parametrize('period,effect', [('', ''), ('D-5', 'G08')])
def test_sample_identity_on_retrigger_or_glide(cls, period, effect):
    a = _bank(cls)
    a.set_note(0, 0, 4, 1, period, effect)
    b = a.copy()
    b.set_note(0, 0, 4, 2, period, effect)
    assert [len(list(s.iter_note_events())) for s in (a, b)] == [1, 2]
    _check_visits(a, b, [4])
    b.set_note(0, 0, 0, 2, 'C-5')
    _check_visits(a, b, [])


@pytest.mark.parametrize('cls', [n.Composer669Song, n.OKTSong, n.SFXSong, n.STPSong, n.AMSSong, n.MEDSong, n.MODSong])
def test_permutation_respects_implicit_panning(cls):
    a = _pulse(cls)
    same = 2 if cls == n.Composer669Song else 3
    for channel in (1, same):
        b = _pulse(cls, channel)
        for x, y in ((a, b), (_reload(a), _reload(b))):
            assert x.musical_diff(y)
            assert bool(x.musical_diff(y, ignore_channel_order=True)) == (channel != same)


def test_matching_explicit_pan_overrides_channel_default():
    a, b = _pulse(n.AMSSong), _pulse(n.AMSSong, 1)
    for song in (a, b):
        song.set_sample_panning(1, 1, 8)
    assert not _reload(a).musical_diff(_reload(b), ignore_channel_order=True)


def test_split_channels_share_hardware_pan():
    a = n.OKTSong()
    a.set_sample_pcm(1, array('b', _PCM))
    for channel in (0, 1):
        a.set_channel_split(channel, True)
    b, c = a.copy(), a.copy()
    for index, song in enumerate((a, b, c)):
        song.set_note(0, index, 0, 1, 'C-4')
    assert not a.musical_diff(b, ignore_channel_order=True)
    assert a.musical_diff(c, ignore_channel_order=True)


@pytest.mark.parametrize('cls', _IT)
@pytest.mark.parametrize('effect', ['WFE', 'W01', 'W04', 'V40', ''])
def test_first_row_volume_dependency(cls, effect):
    a = _pulse(cls, row=2)
    a.set_effect(0, 0, 0, effect)
    b = a.copy()
    b.global_volume = 14
    for unordered in (False, True):
        result = _reload(a).musical_diff(_reload(b), ignore_channel_order=unordered, max_differences=1)
        if effect == 'V40':
            assert not result
        else:
            assert (result[0].visit_idx, result[0].detail) == (0, 'global_volume')


@pytest.mark.parametrize('cls', [*_IT, n.XMSong])
def test_global_slide_recall_uses_channel_memory(cls):
    a = _pulse(cls)
    slide = 'H' if cls == n.XMSong else 'W'
    a.set_effect(0, 1, 1, slide + '04')
    a.set_effect(0, 1, 4, slide + '00')
    b = a.copy()
    b.set_effect(0, 1, 4, '')
    b.set_effect(0, 2, 4, slide + '00')
    _check_visits(a, b, [4])
    b.set_effect(0, 1, 1, '')
    b.set_effect(0, 2, 1, slide + '04')
    _check_visits(a, b, [])


@pytest.mark.parametrize('cls', _IT)
def test_fine_slide_order_relative_to_reset(cls):
    a = _pulse(cls, row=2)
    b = a.copy()
    for channel in (0, 1):
        a.set_effect(0, channel, 0, 'WFE' if channel else 'V0E')
        b.set_effect(0, channel, 0, 'V0E' if channel else 'WFE')
    _check_visits(a, b, [0])


@pytest.mark.parametrize('cls', [*_IT, n.XMSong])
def test_first_pitch_slide_uses_mode(cls):
    a = _pulse(cls)
    if cls == n.XMSong:
        sample = a.get_sample(1, 1)
        sample.loop_type, sample.repeat_len = 1, len(_PCM)
    else:
        a.set_sample_loop(1, 0, len(_PCM))
    b = a.copy()
    if cls == n.XMSong:
        b.set_linear_frequency(not a.uses_linear_frequency)
    else:
        b.set_linear_slides(not a.uses_linear_slides)
    _check_visits(a, b, [])
    for song in (a, b):
        song.set_effect(0, 1, 2, '110' if cls == n.XMSong else 'F10')  # No note on this channel.
        song.set_effect(0, 0, 4, '110' if cls == n.XMSong else 'F10')
    _check_visits(_reload(a), _reload(b), [4])
    _check_visits(a, a.copy(), [])


@pytest.mark.parametrize('loop', [False, True])
def test_xm_duplicate_planes_compare_in_frames(loop):
    a = n.XMSong()
    a.load_sample_from_raw(a.new_instrument(), _PCM * 4, 1)
    a.set_note(0, 0, 1, 1, 'C-5')
    sample = a.get_sample(1, 1)
    if loop:
        sample.repeat_point, sample.repeat_len, sample.loop_type = 32, 640, 1
    b = a.copy()
    stereo = b.get_sample(1, 1)
    stereo.is_stereo = True
    stereo.waveform_right = stereo.waveform[:]
    _check_visits(a, b, [])
    _check_visits(_reload(a), _reload(b), [])
    if loop:
        stereo.repeat_point += 1
        change, = a.musical_diff(b)
        assert (change.a, change.b) == ((32, 672), (33, 673))
        stereo.repeat_point -= 1
    stereo.waveform_right[671] += 1
    change, = a.musical_diff(b)
    assert 'waveform_right[671]' in change.detail


@pytest.mark.parametrize('unordered', [False, True])
def test_scan_changed_planes_once_per_comparison(monkeypatch, unordered):
    from nodmod._musical_diff import _PCM as Plane

    calls = 0
    original = Plane.frames

    def counted(self):
        nonlocal calls
        calls += 1
        yield from original(self)

    monkeypatch.setattr(Plane, 'frames', counted)
    a = n.ITSong()
    a.load_sample_from_raw(_PCM * 16, 1)
    for row in range(64):
        a.set_note(0, 0, row, 1, 'C-5')
    b = a.copy()
    assert a.musical_diff(b, ignore_channel_order=unordered) == []
    assert calls == 0
    b.samples[0].waveform[-1] += 1
    changes = a.musical_diff(b, ignore_channel_order=unordered)
    assert [d.visit_idx for d in changes] == list(range(64))
    assert all('waveform[4095]' in d.detail and (d.a, d.b) == (-40 * 256, -39 * 256) for d in changes)
    assert calls == 2
    for limit in (1, 8):
        assert a.musical_diff(b, ignore_channel_order=unordered, max_differences=limit) == changes[:limit]
    assert calls == 6
    b.samples[0].waveform[0] += 1
    first, = a.musical_diff(b, ignore_channel_order=unordered, max_differences=1)
    assert 'waveform[0]' in first.detail


@pytest.mark.parametrize('cls', [*_IT, n.XMSong])
def test_slide_after_one_shot_ends_ignores_mode(cls):
    song = _pulse(cls)
    effect = '110' if cls == n.XMSong else 'F10'
    song.set_effect(0, 0, 4, effect)
    song.set_note(0, 0, 8, 1, 'C-4', effect)
    changed = song.copy()
    if cls == n.XMSong:
        changed.set_linear_frequency(not song.uses_linear_frequency)
    else:
        changed.set_linear_slides(not song.uses_linear_slides)
    _check_visits(_reload(song), _reload(changed), [8])


@pytest.mark.parametrize('cls, effect, same', [
    (n.AMSSong, '0808', True), (n.MODSong, '880', True), (n.MODSong, 'E88', True),
    (n.MEDSong, '2E00', True), (n.MEDSong, '2E40', False),
])
def test_panning_command_overrides_default_side(cls, effect, same):
    a, b = _pulse(cls), _pulse(cls, 1)
    for channel, song in enumerate((a, b)):
        song.set_effect(0, channel, 0, effect)
        song.set_note(0, channel, 5, 1, 'G-4')
    assert bool(_reload(a).musical_diff(_reload(b), ignore_channel_order=True)) != same


def test_unmapped_it_cell_does_not_override_or_slide_volume():
    a = n.ITSong()
    a.load_sample_from_raw(_PCM, 1)
    a.new_instrument('a', sample_idx=1)
    a.new_instrument('unmapped')
    a.set_note(0, 0, 2, 1, 'C-4')
    a.set_note(0, 1, 0, 2, 'D-4', 'V40')
    b = a.copy()
    b.global_volume = 14
    assert _reload(a).musical_diff(_reload(b), max_differences=1)[0].visit_idx == 0
    a.set_effect(0, 1, 0, 'W04')
    b = a.copy()
    b.set_effect(0, 1, 0, '')
    b.set_effect(0, 2, 0, 'W04')
    for unordered in (False, True):
        diff = _reload(a).musical_diff(_reload(b), max_differences=1, ignore_channel_order=unordered)
        assert diff[0].visit_idx == 0


def test_xm_duplicate_planes_at_slide_after_sample_end():
    a = n.XMSong()
    a.load_sample_from_raw(a.new_instrument(), _PCM * 3, 1)
    a.set_note(0, 0, 0, 1, 'C-5')
    a.set_effect(0, 0, 1, '110')
    b = a.copy()
    stereo = b.get_sample(1, 1)
    stereo.is_stereo = True
    stereo.waveform_right = stereo.waveform[:]
    _check_visits(_reload(a), _reload(b), [])
    b.set_linear_frequency(not a.uses_linear_frequency)
    _check_visits(_reload(a), _reload(b), [])


@pytest.mark.parametrize('cls,first,second,match', [
    (n.AMSSong, '0808', '0103', False), (n.AMSSong, '0103', '0808', True),
    (n.AMSSong, '0808', '0C30', True), (n.MEDSong, '', '2E00', True),
    (n.MEDSong, '2E00', '0103', True), (n.MEDSong, '', '2E40', False),
])
def test_played_pan_across_columns(cls, first, second, match):
    a, b = _pulse(cls), _pulse(cls, 1)
    for channel, song in enumerate((a, b)):
        song.set_note(0, channel, 0, 1, 'C-4', first, effect2=second)
    assert bool(_reload(a).musical_diff(_reload(b), ignore_channel_order=True)) != match


@pytest.mark.parametrize('cls', [*_IT, n.XMSong])
def test_empty_slide_memory_does_not_use_mode(cls):
    a = _pulse(cls)
    if cls is n.XMSong:
        sample = a.get_sample(1, 1)
        sample.loop_type, sample.repeat_len = 1, len(_PCM)
        a.set_effect(0, 0, 4, '100')
        a.set_effect(0, 0, 5, '310')
        b = a.copy()
        b.set_linear_frequency(not a.uses_linear_frequency)
    else:
        a.set_sample_loop(1, 0, len(_PCM))
        a.set_effect(0, 0, 4, 'F00')
        a.set_effect(0, 0, 5, 'G10')
        b = a.copy()
        b.set_linear_slides(not a.uses_linear_slides)
    _check_visits(_reload(a), _reload(b), [])


def test_skipped_pitch_command_does_not_use_mode():
    a = n.ITSong()
    a.load_sample_from_raw(_PCM, 1)
    a.set_sample_loop(1, 0, len(_PCM))
    a.new_instrument('a', sample_idx=1)
    a.new_instrument('unmapped')
    a.set_note(0, 0, 0, 1, 'C-4')
    a.set_note(0, 0, 4, 2, 'D-4', 'F10')
    b = a.copy()
    b.set_linear_slides(not a.uses_linear_slides)
    _check_visits(_reload(a), _reload(b), [])


@pytest.mark.parametrize('cls', [*_IT, n.XMSong])
def test_one_tick_row_allows_fine_but_not_ordinary_pitch_slides(cls):
    a = _pulse(cls)
    a.set_default_speed(1)
    if cls is n.XMSong:
        sample = a.get_sample(1, 1)
        sample.loop_type, sample.repeat_len = 1, len(_PCM)
        a.set_effect(0, 0, 4, '110')
        a.set_effect(0, 0, 6, 'E12')
        b = a.copy()
        b.set_linear_frequency(not a.uses_linear_frequency)
    else:
        a.set_sample_loop(1, 0, len(_PCM))
        a.set_effect(0, 0, 4, 'F10')
        a.set_effect(0, 0, 6, 'FF2')
        b = a.copy()
        b.set_linear_slides(not a.uses_linear_slides)
    _check_visits(_reload(a), _reload(b), [6])


@pytest.mark.parametrize('cls', _IT)
@pytest.mark.parametrize('compatible', [False, True])
@pytest.mark.parametrize('command', ['G10', 'FE0', 'FF0'])
def test_pitch_parameter_memory(cls, compatible, command):
    a = _pulse(cls)
    a.flags = a.flags | 0x20 if compatible else a.flags & ~0x20
    a.set_sample_loop(1, 0, len(_PCM))
    a.set_effect(0, 0, 2, command)
    a.set_effect(0, 0, 4, 'F00')
    b = a.copy()
    b.set_linear_slides(not a.uses_linear_slides)
    _check_visits(_reload(a), _reload(b), [4] if command == 'G10' and not compatible else [])
