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
Use a Boolean for this switch. The comparison includes each format's
implicit stereo positions when channels have no explicit pan.

The comparison follows the selected sequence until playback repeats. It
checks timing, global commands, note and effect columns, and the samples
selected by instrument memory and note maps. It can read PCM for sounds
that play. Titles, sample names and unused slots do not affect the result.
A changed cell reports its first differing field.

An empty subclass that inherits its format unchanged can be compared to
the ordinary song returned by a reload. Subclasses with custom codec
behavior require a matching implementation. A consistent renumbering
of a sound bank is allowed, but two identical waveforms can still have
different effects on a running voice. For example, a duplicate check
can cut one voice while letting the other continue.

For source coordinates, look up the visit on each side. Pattern and order
numbers can differ even when the row times agree.

```python
from itertools import islice

for side in (original, edited):
    row = next(islice(side.iter_playback_rows(), change.visit_idx, None), None)
    if row is not None:
        print(row.sequence_idx, row.pattern_idx, row.row)
```

Pruning unreachable orders can rewrite a position jump from `B02` to
`B01` while keeping the same destination music. The comparison reports
the changed command. Omit `max_differences` when reviewing such edits so
you can also see any later changes.

An empty list means the modeled rows agree. The comparison does not mix
audio, simulate every effect interaction or check other subsongs. Different
commands can sound alike, and a format's playback quirks can change the
sound even when the modeled fields agree. For critical edits, also compare
independent renders of the saved files.
