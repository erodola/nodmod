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
