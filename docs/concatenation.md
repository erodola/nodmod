# Join songs of one format

`concatenate_songs([intro, main])` returns an editable song of the same
class. The inputs stay unchanged. For a medley, pass three or more songs in
the order you want them to play.

```python
from math import isclose
from nodmod import XMSong, concatenate_songs, load_song_from_bytes

intro = XMSong()
intro.load_sample_from_raw(intro.new_instrument("intro"), [0.25, -0.25] * 64, 1)
intro.set_note(0, 0, 0, 1, "C-4")
intro.set_position_jump(0, 1, 15, 0)  # loop after 16 rows when played alone

main = XMSong()
main.load_sample_from_raw(main.new_instrument("main"), [0.5, -0.5] * 64, 1)
main.set_default_tempo(145)
main.set_note(0, 0, 0, 1, "G-4")

joined = concatenate_songs([intro, main])
assert joined.get_note_raw(1, 0, 0).instrument_idx == 2
assert main.get_note_raw(0, 0, 0).instrument_idx == 1
saved = load_song_from_bytes(joined.to_bytes())
assert isclose(saved.get_song_duration(), intro.get_song_duration() + main.get_song_duration())
assert saved.get_loop_info().loop_start_order == 1
joined.save("joined.xm")
```

## What happens at a join

The first song supplies the title and header. Shorter channel layouts are
padded to the widest where the format allows it. The join keeps the pattern
pools and sound banks, including unused instruments and samples. In a
fixed-size bank it fills free slots, reserving even silent ones that a
pattern names. IT keyboards keep sharing their samples. A note that recalls
a previous instrument keeps its zero in the stored pattern.

Padding a sounding MOD or DIGI part can change its mix level. The join
refuses incompatible levels, including conflicting IMF amplification.
An incoming MPTM instrument without a pitch can trigger an extra attack
using the preceding part's pitch. Supply an explicit pitch when that
attack is intentional. A global volume reset must take effect before
an incoming fine slide or the join is refused.

Playback runs through each song up to the point where it would repeat.
Position jumps move with their target orders, counting any skip markers
before those markers are removed. A terminal jump in an earlier song
continues into the next part. The last song keeps its own jumps and, where
the format stores one, its restart position relative to its new start.

Changed speed, tempo and global volume are restored on the incoming first
row using free effect columns. An existing command there takes precedence.
If the pattern is reused, the join can give that order a separate copy.
The function checks the played rows, speeds, tempos and row times both in
memory and after saving and reloading. Allow for floating-point rounding
when comparing durations.

Channels play continuously. Sustained notes can ring across the join, and
channel effects can remember earlier parameters. For a clean stop, end
those notes in the outgoing song and give the incoming notes explicit
instruments and effect parameters. A note that would inherit an instrument
from an earlier part raises `ValueError`.

## Limits

Use two or more songs of the same class. Mixed formats raise `TypeError`.
The only overflow policy is `on_overflow="raise"`. The join fails if the
banks, patterns, orders or commands cannot fit, or if playback would change.
The usual playback limit of 250,000 rows applies to the combined song.
The join refuses to expand pattern grids by more than a million cells,
including channel padding. It also checks for global volume commands
activated or suppressed by pitch memory or competing effect columns.

Use one sequence per song. Extract a subsong first if there are playable
orders beyond an end marker. MED needs a single section without play
sequence commands. MOD needs 31 sample slots. Channel settings and playback
modes must be compatible, including IT sample versus instrument mode.
IT plugin routing and stored sounds outside the MDL or DBM instrument bank
are unsupported.
