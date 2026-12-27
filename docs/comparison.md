# Compare played rows

Use `diff()` to inspect stored fields and `musical_diff()` to compare two songs
of the same format in playback order. A pattern can occupy a different slot
and still play at exactly the same times.

```python
from nodmod import MODSong, musical_diff

original = MODSong()
original.load_sample_from_raw([0.25, -0.25] * 64, 1)
original.set_note(0, 0, 4, 1, "C-4")
original.set_effect(0, 1, 0, "F05")

edited = original.copy()
edited.set_effect(0, 1, 0, "")
edited.set_effect(0, 3, 0, "F05")
assert original.diff(edited)
assert musical_diff(original, edited) == []

edited.set_note(0, 0, 4, 1, "D-4")
change, = original.musical_diff(edited, max_differences=1)
assert change.visit_idx == 4
assert (change.a, change.b) == ("C-4", "D-4")
print(change.time_seconds, change.kind, change.detail)
```

A visit counts from zero, including repeated rows. The time is the row start
in the first song. `time_sec` and `time_seconds` give the same value.
Use `time_tol` for the absolute tolerance on timestamps in seconds
(default 0.0001). Set `ignore_channel_order=True` to allow a consistent
permutation of channels with matching settings, including panning.

The comparison follows the selected sequence until playback repeats. It
checks timing, global commands, note and effect columns, and the samples
selected by instrument memory and note maps. It can read PCM for sounds
that play. Titles, sample names and unused slots do not affect the result.
A changed cell reports its first differing field.

An empty list means the modeled rows agree. The comparison does not mix
audio, simulate every effect interaction or check other subsongs. Different
commands can sound alike, and a format's playback quirks can change the
sound even when the modeled fields agree. For critical edits, also compare
independent renders of the saved files.
