# Split a song into stems

`song.split_stems()` returns an editable song for each channel that plays a
pitched note. Each copy keeps the original module format, channel positions
and mute settings. Global commands stay on their original channels, including
those that carry only timing effects.

```python
from nodmod import MODSong

song = MODSong()
song.load_sample_from_raw([0.25, -0.25] * 64, 1)
song.load_sample_from_raw([0.5, -0.5] * 32, 2)
song.set_note(0, 0, 0, 1, "C-4")
song.set_note(0, 1, 0, 2, "E-4")
song.set_note(0, 1, 4, 0, "F-4")  # recalls sample 2
song.set_effect(0, 3, 2, "F96")   # tempo change on a third channel

channels = song.split_stems()
assert list(channels) == [0, 1]
for channel, stem in channels.items():
    assert stem.timestamp() == song.timestamp()
    assert stem.get_song_duration() == song.get_song_duration()
    stem.save(f"channel-{channel}.mod")

samples = song.split_stems(by="sample", prune_unused=False)
assert samples[2].get_note(0, 4, 1).instrument_idx == 2
```

## Choosing a grouping

| `by` | Dictionary keys in the original song |
| --- | --- |
| `"channel"` (default) | 0-based channels with pitched notes, including muted channels |
| `"instrument"` | 1-based instrument numbers, including numbers set without a note, or sample numbers in sample mode |
| `"sample"` | 1-based sample numbers. For instruments with several samples, each pitch selects its sample through the keyboard map. Numbering follows `iter_samples()` across instruments. |

The keys follow the rows visited by `iter_playback_rows()`. A song with no
matching cells gives an empty dictionary. Use `extract_subsong()` first to
work on a hidden subsong. A channel stem keeps that channel's entire column.
A sound stem keeps the matching cells of the played rows. A note that recalls
a number follows the last number on its channel in playback order, even
across a jump. If the supplying note belongs to another sample stem, the
copy can make the recalled number explicit.

By default, each copy removes unused instruments and samples and renumbers
the references to them. An instrument's sample map still counts as a
reference. Pass `prune_unused=False` to keep every slot and its number.
For `by="instrument"`, look up labels on the original song. Use
`song.get_sample(key).name` for MOD and other songs in sample mode, or
`song.get_instrument(key).name` in instrument mode. The same key may no
longer exist in the stem.
Editing one stem leaves the source and the other stems unchanged.

## Label reopened stems by the original sound

XM events number samples within each instrument. Sample stems use the
song-wide numbers from `iter_samples()`. Build the lookup before pruning.
Here the first instrument has two samples and the second has one. The
second instrument's first sample has stem key 3.

```python
from nodmod import XMSong, load_song_from_bytes

source = XMSong()
for label, count in (("Pair", 2), ("Solo", 1)):
    instrument = source.new_instrument(label)
    for i in range(count):
        source.load_sample_from_raw(instrument, bytes([20 + i, 40] * 32), 1)

source.set_note_rc(0, 1, 0, 1, "C-5")
source.set_note_rc(0, 8, 1, 2, "D-5")
source.set_sequence([0, 0])
source.detach_pattern(1)
source.set_note_rc(1, 8, 1, 2, "E-5")
assert source.get_cell(sequence_idx=0, row=8, channel=1).period == "D-5"
assert source.get_cell(sequence_idx=1, row=8, channel=1).period == "E-5"

keys = {(s.instrument_idx, s.instrument_sample_idx): s.sample_idx
        for s in source.iter_samples()}
labels = {s.sample_idx: source.get_instrument(s.instrument_idx).name
          for s in source.iter_samples()}
attacks = {}
for event in source.iter_note_events():
    key = keys[event.instrument_idx, event.sample_idx]
    attacks.setdefault(key, []).append((event.start_sec, event.channel, event.period))

for prune in (True, False):
    stems = source.split_stems(by="sample", prune_unused=prune)
    assert stems.keys() == attacks.keys()
    for key, stem in stems.items():
        reopened = load_song_from_bytes(stem.to_bytes())
        assert reopened.get_duration() == source.get_duration()
        assert [(e.start_sec, e.channel, e.period) for e in reopened.iter_note_events()] == attacks[key]
        print(key, labels[key], len(reopened.instruments))
    assert labels[3] == "Solo"
    assert len(stems[3].instruments) == (1 if prune else 2)
```

`set_note_rc` takes the order position, row and channel in that order.
Detaching the second occurrence lets its pitch change independently.
The attack check catches a missing trigger even if the song still ends
on time. It checks the event model. For critical edits also listen to
or independently render each saved stem, including any loop transition.

## Timing and limits

Each stem must play the same rows at exactly the same times as the source.
If two orders share a pattern but recall different instruments, the split
can give one order a separate pattern. It raises `ValueError` if that copy
cannot fit, if a loop needs the same cell in one order to belong to different
stems on successive visits, or if removing cells would change the timing.
The split also refuses edits that change which global volume commands
play through instrument memory or competing effect columns. Playback has
the usual limit of 250,000 rows. The split refuses to expand sparse patterns
by more than a million cells.

Stems separate tracker cells. A removed trigger can let the preceding sound
ring longer, and a slide can lose the note it started from. Mixing rendered
stems can therefore sound different from rendering the original song.
