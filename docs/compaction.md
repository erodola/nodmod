# Compact a song

`song.compact()` edits the song in place and returns a `CompactReport`.
`optimize()` is an alias. To preview the result, work on a copy. The original
file stays untouched until you save over it.

```python
from array import array
from nodmod import MODSong, load_song_from_bytes

song = MODSong()
song.set_sample_pcm(1, array("b", [0, 60, 0, -60] * 64))
song.set_note(0, 0, 0, 1, "C-5")
song.duplicate_pattern(0)

small = song.copy()
report = small.compact()
assert song.pattern_seq == [0, 1]
assert small.pattern_seq == [0, 0]
assert report.patterns_merged == 1
assert report.bytes_saved == 1024
assert not small.compact().actions

saved = small.to_bytes()
assert report.bytes_after == len(saved)
assert not song.musical_diff(load_song_from_bytes(saved))
```

## Choosing passes

All switches are keyword-only. You can combine them, for example
`song.compact(trim_samples=False, remove_empty_channels=True)`.

| Switch | Default | What it can change |
| --- | --- | --- |
| `prune_unreachable_orders` | Off | Discard orders never visited from the start of each sequence, including hidden subsongs. |
| `remove_unused_patterns` | On | Remove patterns outside the order lists and renumber the rest. |
| `strip_noop_effects` | Off | Remove local volume settings on permanently silent MOD and XM channels, or selected local effects on disabled S3M channels. |
| `remove_empty_channels` | Off | Drop trailing channels that are empty in every stored pattern, including all effect and volume columns. |
| `merge_patterns` | On | Share identical patterns and update stored and editable orders in every sequence. |
| `remove_unused_instruments` | On | Remove unreferenced instruments from the end of the bank and clear eligible interior slots. |
| `remove_unused_samples` | On | Remove unused samples or empty their slots, respecting all stored notes and keyboard maps. |
| `trim_samples` | On | Cut unplayed frames past a forward or ping-pong loop in MOD, XM, S3M, IT and MPTM. |
| `reduce_bit_depth` | On | Store 16-bit XM, S3M, IT and MPTM PCM as 8-bit when every value on both planes is divisible by 256. |
| `stereo_to_mono` | On | Store identical left and right IT and MPTM sample planes once. |

The default keeps all orders, even those past an end marker. Sharing a pattern
means editing either order later affects both. Use `detach_pattern()` to make a
separate copy again. A successful pass can replace objects in the song, so
get fresh references to its patterns, instruments and samples after compaction.

The optional channel, effect and jump edits can expand sparse patterns into
grids. If that could allocate more than a million cells, the pass is skipped
and the reason appears in `report.skipped`.

**Order pruning can delete music.** Only enable it if you want to keep playback
from each sequence's normal starting point. The pass supports MOD, XM, S3M,
IT, MPTM and DBM. It follows jumps through end markers. In one sequence it
adjusts position jumps and restart targets when earlier orders disappear.
With multiple sequences it trims only unvisited tails, so shared jumps keep
their destinations. Disabling `remove_unused_patterns` keeps any patterns
left unreferenced unless they merge with duplicates.

## Reading the report

`bytes_before` and `bytes_after` measure the default `to_bytes()` output,
which can differ from the original file size. `bytes_saved` is the difference.
`pcm_bytes_saved` counts uncompressed sample data, including removed sounds.
`actions` lists edits in pass order and the file size before and after each
successful pass. Indices refer to the song at the start of that pass.
`skipped` gives reasons for disabled, inapplicable or rejected edits.

The counters are `patterns_merged`, `patterns_removed`, `orders_removed`,
`channels_removed`, `effects_removed`, `instruments_removed`, `samples_removed`,
`samples_trimmed`, `samples_reduced` and `samples_made_mono`. Each counts its
own pass. An emptied slot counts as a removal. Samples discarded as part of
an instrument contribute to PCM savings.

## Safety checks and limits

The song must already be saveable. Each pass works on a copy. nodmod rejects
a larger file, a failed reload, or a mismatch in simulated playback, including
row and tick timing, loop entry and resolved note events. Default passes
also check alternate starts, including music behind an end marker or a jump.
The explicit order-pruning pass can still discard those starts. It checks sounds
and commands after reloading the same format. The simulation limit is
250,000 rows per sequence. These checks cover nodmod's playback model.
Individual trackers can interpret the same module differently.

Referenced instrument and sample numbers stay fixed. Interior XM instruments
and unused S3M samples retain headers that can affect playback compatibility.
Offset and reverse commands can make sample
edits unsafe across pattern boundaries. Other reasons to leave data alone
include sustain loops, very short loops with interpolation-sensitive tails,
MOD loops starting at frame zero, placeholder
patterns and unsupported encodings. Fixed channel layouts stay intact, as
do MOD and DIGI channel counts when pitched notes could change mix levels.
