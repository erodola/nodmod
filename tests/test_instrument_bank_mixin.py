"""The shared instrument bank (#295 B1): one resize_pattern, set_n_channels and remove_channel for
IMF, DBM, MDL, AMS and XM; the instrument list of IT."""
import pytest

from nodmod import AMSSong, DBMSong, IMFSong, ITSong, MDLSong, MPTMSong, XMSong
from nodmod._instrument_bank import _InstrumentBankMixin, _InstrumentListMixin

BANK = [IMFSong, DBMSong, MDLSong, AMSSong, XMSong]


def _song(cls):
    song = cls()
    if not song.pattern_seq:
        song.add_pattern()
    song.set_n_channels(4)
    return song


@pytest.mark.parametrize('cls', BANK)
def test_one_implementation(cls):
    for name in ('resize_pattern', 'iter_samples', '_volume_targets', 'remove_unused_instruments',
                 'get_used_instruments', 'clear_pattern'):
        if cls is DBMSong and name in ('iter_samples', '_volume_targets'):
            continue                       # one sample per instrument
        if cls in (MDLSong, AMSSong) and name == 'remove_unused_instruments':
            continue                       # their own rules
        assert name not in cls.__dict__, name
        assert issubclass(cls, _InstrumentBankMixin)
    if cls is not XMSong:
        for name in ('set_n_channels', 'remove_channel'):
            assert name not in cls.__dict__, name


def test_it_instrument_list():
    assert issubclass(ITSong, _InstrumentListMixin)
    assert not issubclass(ITSong, _InstrumentBankMixin)
    assert 'remove_instrument' not in ITSong.__dict__
    assert MPTMSong.remove_instrument is _InstrumentListMixin.remove_instrument


@pytest.mark.parametrize('cls', BANK)
def test_resize_to_same_rows_is_no_edit(cls):
    """A resize to the rows the pattern has runs no edit hook, in every format (IMF and DBM ran it)."""
    song = _song(cls)
    rows = song._get_sequence_pattern(0).n_rows
    calls = []
    song._on_mutation = lambda: calls.append(1)
    song.resize_pattern(0, rows)
    assert calls == []
    song.resize_pattern(0, 32 if rows != 32 else 48)
    assert calls == [1]


@pytest.mark.parametrize('cls', [IMFSong, DBMSong])
def test_resize_to_same_rows_keeps_placeholder(cls):
    """A placeholder written into behind the song's back stays one after a resize to its rows."""
    song = _song(cls)
    pat = song._get_sequence_pattern(0)
    flag = '_unstored' if cls is IMFSong else '_dbm_skipped'
    setattr(pat, flag, True if cls is IMFSong else b'')
    song._placeholder_scan = None
    pat.data[0][0].period = 'C-4'          # not through the API: no edit hook runs
    song.resize_pattern(0, pat.n_rows)
    assert song._is_placeholder(pat)


@pytest.mark.parametrize('cls', [IMFSong, MDLSong, AMSSong, DBMSong, XMSong])
def test_set_n_channels_drops_mutes_of_dropped_channels(cls):
    """A channel dropped by set_n_channels and added again is not muted (AMS kept its in-memory mute)."""
    song = _song(cls)
    song.set_channel_enabled(3, False)
    song.set_n_channels(3)
    song.set_n_channels(4)
    assert song.is_channel_enabled(3)


@pytest.mark.parametrize('cls, text', [(IMFSong, 'expected 1-32'), (MDLSong, 'expected 1-32'),
                                       (AMSSong, 'expected 1-32'), (DBMSong, 'DBM supports 1-128'),
                                       (XMSong, 'expected 1-127')])
def test_channel_count_messages_kept(cls, text):
    song = _song(cls)
    with pytest.raises(ValueError, match=text):
        song.set_n_channels(0)


def test_dbm_shrink_keeps_echo_settings_past_the_channels():
    song = _song(DBMSong)
    song._dspe = ([0, 1, 0, 1, 0, 0], 0, 0)
    song.set_n_channels(2)
    assert song._dspe[0] == [0, 1, 0, 0]


@pytest.mark.parametrize('cls, label', [(IMFSong, 'IMF'), (MDLSong, 'MDL'), (AMSSong, 'AMS'), (XMSong, 'XM')])
def test_volume_target_message(cls, label):
    with pytest.raises(TypeError, match=f'^{label} samples are \\(instrument, sample\\) pairs'):
        _song(cls)._volume_targets(3, None)


@pytest.mark.parametrize('cls, reported', [(IMFSong, False), (MDLSong, False), (AMSSong, True), (XMSong, True)])
def test_iter_samples_finetune_hook(cls, reported):
    assert cls._sample_view_finetune(type('S', (), {'finetune': 5})()) == (5 if reported else 0)
