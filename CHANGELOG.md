# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Fixed
- AMS `resize_pattern` to the row count a pattern already has changes nothing (#269): a loaded pattern's grid is no longer built, as in the other formats.
- AMS `scale_tempo` scales the tempo a cell plays when a `0Fxx` comes after a `2D`-`3F` command in the cell (#256). A cell's commands play in order into one effect slot: a `2D`-`3F` changes the parameter of the command holding it, and a `0Fxx` after it takes the slot with its own parameter. The cell's last `2D`-`3F` was scaled instead: `('0110', '2D05', '0F80')` became `('0110', '2D80', '0F80')` with a factor of 1.0, and a factor of 1.5 raised `ValueError`. The `0Fxx` is now scaled (`0FC0` for 1.5); a `2D`-`3F` after it still gives the tempo and is the one scaled. Checked against openmpt123.
- DBM `save()` / `to_bytes()` raise `TypeError` for an `instrument_idx` of `False` or `0.0` on a cell holding something, as they do for `True` and `1.0` (#256). Only a non-zero instrument number was checked.
- DBM `save()` keeps the pattern names (the `PNAM` chunk) once a pattern of 0 or more than 4096 rows, which players skip, is written into (#262). `PNAM` names the patterns played, in order (players read no name for a skipped one), so the names were dropped: kept as stored, they would have moved to the wrong patterns. The pattern written into now gets an empty name and the others keep theirs (checked with libopenmpt's pattern names). Names are still dropped once patterns are added, removed or reordered.
- DBM `resize_pattern` to the row count a pattern has changes nothing, as in the other formats since #259 (#269). On a pattern of 0 or more than 4096 rows (not played, standing as an empty 64-row pattern), `resize_pattern(seq, 64)` made it a played one: 64 rows of silence were added to the song and saved. It also no longer builds the grid of a loaded pattern.
- AMS `set_pattern_name` refuses to name a pattern standing for one a Velvet Studio file lacks (empty, not played) (#269). Such a pattern is left out of the saved file (#253), so `save()` dropped the name; the file stores a name with its pattern, and storing it would make the orders naming it play 64 empty rows. Written into, the pattern is the song's own and can be named; a name of `''` is still accepted.

### Changed
- Every song class's `copy()` is now typed to return the class it is called on, so a type checker sees a subclass's copy as that subclass, as MOD, S3M, XM and IT already did (#269).
- MDL `set_note` docs: the effects and the volume given are written as they are, so a volume given can stop a speed, tempo, jump, break, loop or row delay that the cell played (a cell with a volume plays one of its two effects); `set_volume` checks the volume it writes and refuses such a volume (#261).
- MOD (other than `FLT8` / `EXO8`): a played order byte of `0xFF` that names no pattern the file stores (the file size does not fit 256 patterns) ends the song (#263). It was skipped, so playback went on with the next order: orders `0, 0xFF, 1` played patterns 0 and 1 (1.86 s), where players stop after pattern 0 (0.62 s, as `openmpt123 --info` reports). It now ends the song as the end of the order list does: playback goes on at the restart position when the file sets a usable one, and a jump past it plays the orders there. `get_song_duration`, `iter_playback_rows`, `timestamp` and the other timing calls follow it (rows after it, reached by a jump, keep their order as `sequence_idx`), a load warning names the orders, and the byte is saved back as it is. A file whose size fits 256 patterns stores pattern 255, which is played, as before; `0xFE` and the other order bytes naming no stored pattern are still skipped. In `FLT8` / `EXO8`, whose orders name 4-channel halves, `0xFE` and `0xFF` name pattern 127 and are skipped, as before; 15-sample Soundtracker modules have no orders past 63.
- ULT, DIGI and PTM `scale_tempo()`, `set_default_tempo()` and `set_default_speed()` write the starting tempo or speed into the first pattern played (#269). They took the first order's pattern, which can be a placeholder for a pattern the file does not store (skipped by players): written into, it was played from then on, before the song's own first pattern (`scale_tempo(1.2)` on a song whose first order names such a pattern made it last 12.80 s instead of 6.40 s). In MOD, a first order byte of 128 or more naming no stored pattern made them raise `IndexError`. Orders before the first pattern played are now passed over, as for AMS in 1.2.3 (#242); a song that plays no pattern keeps its tempo in `scale_tempo()`, and `set_default_tempo()` / `set_default_speed()` raise `ValueError` for it. The other formats store the starting tempo in their header.
- MOD `FLT8` / `EXO8`: orders past the song length of 128 and up (which name no pattern such a file stores) no longer make `load()` drop all of them (#269), so hidden patterns other orders there name were not saved: orders `0` then `2, 130` past the song length, with 2 stored patterns, saved 1 pattern and all-zero orders. They are kept and saved back, as in other MODs since 1.2.3 (#260); an odd byte is saved as the even one below it, as the other `FLT8` orders.
- `probe_file` and `detect_format` on a `gzip.GzipFile` reading a stream that cannot seek (a pipe, an HTTP body) raised `OSError: GzipFile could seek to its end, but not back.` for most modules larger than 64 KiB (#254): every S3M, IT, MPTM, DigiBooster Pro, Digitrakker, AMS and MED probe, MPTM and MED detection, and a module whose header check fails on its first 64 KiB (some MTM, 669, MOD and DIGI files). Over 4,261 test modules, 1,229 failed to probe that way and 375 failed detection; they now give what they give from a path. Such a file says it can seek, but reads forward to get to its end and cannot come back; the rest of it is now read instead, the first time more than the first 64 KiB is needed. A `GzipFile` reading a file that can seek is read only as far as needed and put back, as before.
- `probe_file` and `detect_format` put a `tempfile.NamedTemporaryFile`, and any other file object that can seek but is not an `io.IOBase` (a reader of one's own), back where it was (#254): it was left at its end, so a `load_song` after them read nothing and failed. A `NamedTemporaryFile` is also read only as far as needed (its first 64 KiB and the headers they point to), as other files are since 1.2.2; it was read whole. A reader of one's own is still read whole, with `read()` and no size.
- `probe_file` and `detect_format` no longer read the whole of a DigiBooster Pro file larger than 64 KiB that they refuse for the counts in its `INFO` chunk (too many channels or instruments) when that chunk is in its first 64 KiB (#254); the rest of the file does not change the result.
- Views pickled by nodmod 1.2.1 and earlier load with the fields added since then set to their defaults (#255). A `CellView` from 1.2.0 (without `effect3` and `effect4`), or an `EffectView` without `column`, loaded without an error but lacked those fields, so reading them, `repr()`, `==` and `hash()` raised `AttributeError`. Names in such a pickle that are not fields are dropped, as for cells.
- Two internal checks in the sample encoders (#255): XM delta encoding reads an iterator of values once (it read it twice, which gave wrong deltas), and a PTM save takes the sample width of data that has not been decoded yet from it only when the PTM loader stored it. Songs loaded and edited through the API were not affected.

### Changed
- The README's Performance section describes what is read lazily since 1.2.2 (#257): patterns of every format keep only their stored cells while lengths, used samples, `iter_cells()`, `iter_effects()`, `to_ascii()`, `diff()`, `copy()` and an unchanged save read them; XM, PTM, DigiBooster Pro, Digitrakker, AMS and MED sample data, and compressed IT and MPTM samples, are decoded when first read; probing reads the first 64 KiB of a file. It named only XM, S3M and IT patterns and XM and IT samples.
- `benchmarks/micro.py --compare` sums up time and memory ratios in rows of their own (`all time`, `all memory`) instead of one `all` row mixing speedups and memory reductions, and with `--filter` lists only the matching cases among those in one run only (#257). A `--corpus` folder that does not exist is named in the packed-sample cases' skip reason (it read `under --corpus (unset)`). `benchmarks/scan.py` refuses `--repeat` below 1 when parsing its arguments (with `--repeat 0` every file was reported refused), and prints `-` for the files per minute of a format scanned in no measurable time instead of dividing by zero.
- Documentation (#270): the README badge and the docs index count 21 formats; the README's cell classes name `MEDNote` and its benchmark paragraph twelve built-song formats; the MOD-style `load_sample` lists in `docs/formats.md` and `docs/usage.md` name MED; the API reference says `nodmod.medsong.tempo_to_bpm` is not in `nodmod.__all__`; and `MODSong.copy()`, `S3MSong.copy()` and `XMSong.copy()` show `-> MODSong` (`S3MSong`, `XMSong`) instead of a private type variable (`_MODSongT`), as `ITSong.copy()` did; any `copy()` returning the song's own class now does.

## [1.2.3] - 2026-12-13

### Fixed
- `copy()` on a subclass of `MODSong`, `S3MSong` or `XMSong` returns an instance of that subclass, as the other formats' `copy()` does (#229, from #232). These three now copy the whole song as `copy.deepcopy()` does, so a subclass's own attributes and `load_warnings` are kept and a subclass whose constructor takes arguments can be copied; their `copy()` is annotated to return the song's own class, so type checkers see `MySong().copy()` as a `MySong`.
- MOD: a StarTrekker `FLT8` / `EXO8` song holds at most 64 patterns (#234). Its orders name 4-channel halves, pattern `n` as `2n`, so from pattern 64 on the saved order bytes were 128 and up: the file saved without an error (up to 128 patterns, order bytes up to 254), but a reload kept only 64 patterns and read the orders past them as patterns 128, 130, … `add_pattern`, `insert_pattern`, `duplicate_pattern` and `copy_pattern_from` now raise `ValueError` for the 65th pattern, and `save()` / `to_bytes()` raise `OverflowError` (as for more than 128 patterns in other MODs) for a song tagged `FLT8` / `EXO8` that has more than 64 patterns. Other 8-channel MODs (`8CHN`, `CD81`, `OCTA`, ...) keep their 128.
- MOD: `MODSong.load()` raised `IndexError` on a 31-sample module whose song length byte is above 128, and `load_song` and `probe_file` refused it ("Invalid MOD song length … (expected 0-128)") (#235). Such a file is now read with a song length of 128: all 128 orders are played, and `load_warnings` says so; `probe_file` gives a warning instead of an error, so `load_song` loads it too. It is saved with a song length of 128; the other bytes are unchanged.
- `copy_row` onto the same row and `copy_channel_data` onto the same channel of the same pattern (also from another order that plays it) erased that row or channel instead of leaving it as it was: the destination was emptied before the source was read (#245). Both now leave it unchanged in every format, without building the grid of a loaded pattern, and MPTM parameter-control events on it stay where they are.
- An S3M pattern standing for one the file lacks (an order naming a pattern past those stored, skipped by players) stays played once written into, even when cleared again (#243): `clear_pattern` made it a skipped placeholder again, `get_effective_row_count` went back from 64 to 0, and `save()` dropped it. As for AMS in 1.2.2 (#215), it is a pattern of the song's own from then on, saved and played as an empty 64-row pattern. STM, STX, PTM, 669, FAR and ULT placeholders follow the same rule.
- DBM effect helpers with `if_occupied='free_channel'` no longer write a global command where it stops one the row plays (#244). A cell plays one of its two effects, and a speed, tempo, jump, break, loop or row delay it loses moves to the first channel of its row whose effect is free, unless the row already has that command (any `Exx` for an `Exx`). The free channel chosen could be that one, or the command written could be one that drops it: `set_pattern_delay(..., 2, if_occupied='free_channel')` on a row whose cell holds `('B01', 'E62')` wrote `EE2`, and the `E62` loop no longer played. The nearest free channel where the moved commands keep playing is chosen (a moved loop stays on its channel, whose loop start it uses), except for a moved command of the kind written, which the new one replaces; with none, `ValueError`. Rows without such a command take the nearest free channel, as before.
- DBM effect helpers no longer stop a command the row plays, move a loop to another channel, or write a command that does not play, under any `if_occupied` policy (#251). Writing into the free cell that receives a lost command stopped it or pushed it on: with `('B01', 'E62')` on channel 2, the `E62` loop plays from channel 0, and `set_pattern_delay(0, 0, 0, 2)` there dropped it (any `Exx` on the row drops a lost `Exx`), while `set_speed(0, 0, 0, 3)` moved it to channel 1, which loops from its own loop start. A command moving within its own cell counted as playing whatever channel it landed on: `set_pattern_break` on a cell holding `E62` in its second column moved the loop from channel 0 to channel 1, and `set_pattern_loop(..., if_occupied='second_column')` next to a `B01` wrote a loop that played on another channel. `if_occupied='free_channel'` could put a row delay left of an `EEx` on the row, where it does not play (only the rightmost one counts). The helpers now read the row as playback does: `'free_channel'` picks the nearest free channel where everything plays (a row delay right of the others), and the other policies, or `'free_channel'` when no channel fits or the effect is not a global one, raise `ValueError`. A command of the kind written may still replace one (a loop replaces a moved loop). A command already in the cell's second column counts as written only where it plays on its row: `set_pattern_loop(0, 0, 0, 2)` on `('B01', 'E62')`, whose loop plays from channel 1, returned 0 without writing, and `set_pattern_delay` on a cell holding `EE2` left of another `EEx` returned without writing a delay that plays; they are now written where they play or refused, as other writes. Rows where no cell loses a command and no row delay is written are written as before.
- `AMSSong.clear_channel_notes` no longer makes a cell play a global effect that a channel effect in it kept from playing (#242): `('0E62', '0110')` became `('0E62', '')`, and the loop the portamento had dropped played (7.68 s became 7.92 s). A cell's global effects go with the channel effect holding its effect slot, since none of them played. A channel effect that `2D`-`3F` commands after it make a speed, tempo, jump, break, loop or row delay stays with them: `('0E31', '0401', '3FEE')` plays a row delay of 14 rows, and became empty.
- `AMSSong.set_note` with an effect of `''` keeps a `2D`-`3F` command that changes the parameter of a global effect the cell keeps, as `clear_channel_notes` does (#242): `set_note(..., effect='', effect2='')` on `('0F60', '2D80')` kept the tempo but not its parameter, so the cell played 96 BPM instead of 128. One that changes a channel effect, or an effect written in the same call, is still cleared.
- `AMSSong.scale_tempo` on an Extreme's Tracker song writes the starting tempo into the first pattern played (#242). It took the pattern of the first order naming a stored one, which can be a pattern standing for one the file lacks (not played); written into, it was played from then on, before the song's own first pattern. Only a Velvet Studio file that ends before a pattern its orders name, given a 1.x `version`, has such patterns: Extreme's Tracker files load the patterns they lack as empty ones, which are played.
- `MDLSong.scale_volume` keeps the speed, tempo, jump, break, loop or row delay each cell plays (#233). A cell without a volume plays a second-column volume slide from its volume column when it fits there, and `G01`-`G03` (`H01`-`H03`) slide by 0, which does not: `G08` next to `E61` scaled by 0.1 became `G01`, which made the loop stop playing (65 rows became 64), and a slide scaled up from there could make one start playing. Such a slide now stops at the value nearest the scaled one that keeps the cell's timing (`G04` there), with a note. A volume `scale_volume` would write into a cell where it makes the cell play the other of its two effects (a cell with a volume plays only the higher-ranked one) is not written, with the note for notes that have no free column.
- MOD: a StarTrekker `FLT8` / `EXO8` order byte of 128 or above was kept as it was, as a pattern number (130 named pattern 130), without a load warning, and `save()` / `to_bytes()` then failed with a bare `ValueError` from `bytearray` (#248). Such a byte names a 4-channel half like the others, pattern `n` being `2n` (130 is pattern 65), past the 64 patterns such a file can store: it is now read so, with a load warning, and the order is skipped in playback as other orders naming a pattern the song does not have, and saved back as the byte it was (an odd byte as the even one below it, as below 128). nodmod before 1.2.3 saved `FLT8` songs with more than 64 patterns that way (#234): when the file size shows the file stores those patterns, they are read, and `save()` refuses the song with the `OverflowError` for more than 64. `save()` also raises a `ValueError` naming the order for an order it cannot write (below 0, or above 255, above 127 for `FLT8` / `EXO8`), instead of failing on the byte.
- DIGI, OKT, IMF and STP placeholder patterns (an order naming a pattern the file lacks, skipped by players) stay played once written into, even when cleared again, as S3M ones since #243 (#249): `clear_pattern` made such a pattern a skipped placeholder again, `get_effective_row_count` went back from 64 to 0, and `save()` dropped it. It is a pattern of the song's own from then on, saved and played as an empty pattern. The same goes for an IMF pattern stored with 0 or more than 4096 rows (read as a blank placeholder that is not played and saves back as stored): written into, it was an ordinary 64-row pattern, and cleared again, it was skipped and saved as the stored one.
- `duplicate_pattern` and `insert_pattern` of a placeholder pattern (an order naming a pattern the file lacks, skipped by players) made another skipped placeholder, in S3M, STM, STX, PTM, 669, FAR, ULT, DIGI, OKT, IMF and STP songs, and so did `copy_pattern_from` from one, but in IMF and STP (#250): `duplicate_pattern(1)` on an S3M song whose order 1 names a pattern the file lacks gave effective row counts of `[64, 0, 0]`, and the copy was not saved. The copy is now a new pattern of the song's own, saved and played as an empty pattern; as for a pattern added after it, the file then stores the placeholder itself too, so it is played as an empty pattern (except in FAR and STP, which store each pattern in its own slot). An IMF pattern stored with 0 or more than 4096 rows, which is not played, gives an ordinary 64-row copy too.
- AMS `set_note` and MDL `clear_channel_notes` / `set_note` no longer make a cell start playing a speed, tempo, jump, break, loop or row delay it did not play (#252). Clearing a column with `''` (or the volume) kept a global effect that the other column had kept from playing, and it started playing: AMS `set_note(..., effect='', effect2='')` on `('0E62', '0110')` (the portamento outranks the loop) left `'0E62'`, and 7.68 s became 7.92 s; MDL `clear_channel_notes` or `set_note(..., '', '')` on `('E61', 'G01')` left `E61`, and 7.68 s became 7.80 s. As `AMSSong.clear_channel_notes` does since #242, such a command, in a column the call keeps or clears, is now dropped (with the AMS `2D`-`3F` commands after it), so these calls change the timing commands a cell plays only through the effects they write (and, in MDL, a volume they give). AMS `set_note` with `''` also keeps a channel effect that `2D`-`3F` commands make one of these, with them: `('0E31', '3FEE')` plays a row delay, and became empty. In 20,000 random cells for each call, none changes its timing (227 did for AMS `set_note` with four `''`). Checked against openmpt123.
- AMS: a Velvet Studio file that ends before patterns its orders name saves them unplayed (#253). They load as empty patterns that are not played (players skip orders naming a pattern the file does not store), but `save()` stored them as empty ones, which were played: the saved song played longer (7.68 s became 15.36 s, also in openmpt123). While they stay empty, they are now left out of the file when no stored pattern comes after them (the orders keep naming them, past the patterns stored, as in the file loaded: an unchanged save is that file storing fewer patterns); one before a stored pattern (after `add_pattern`, for example) is stored empty, and the orders naming it are written as patterns past those stored, so pattern numbers do not change. Saved as Extreme's Tracker 1.x too. The reloaded song plays as the one saved (checked with openmpt123), and the load warning now says so.
- DBM: a pattern stored with 0 or more than 4096 rows (read as a blank 64-row placeholder that is not played and saves back as stored) stays played once written into, even when cleared again, and its copies are played (#258), as IMF ones since #249 and #250. Cleared again, it was skipped and saved as the stored one (`get_effective_row_count` went back from 64 to 0), and `duplicate_pattern` and `insert_pattern` of one made another skipped pattern, which was saved as a copy of the stored bytes. It is now an ordinary pattern from then on, saved and played as an empty 64-row pattern, and so is the copy. One that is never written into saves back as stored, as before.
- FAR and OKT `resize_pattern` of a placeholder pattern (an order naming a pattern the file lacks, skipped by players) kept it a skipped placeholder, so it was not played and `save()` dropped the resize (#259): on a FAR song whose order 1 names such a pattern, `resize_pattern(1, 32)` left `get_effective_row_count(1)` at 0. As in IMF and STP, a placeholder resized to another row count is now a pattern of the song's own, saved and played with its rows, as one written into, also when resized back. Likewise a 669 placeholder given another speed or break row (`set_pattern_speed`, `set_break_row`), which was lost the same way. A resize to the rows the pattern has (in S3M, STM, STX, PTM, 669, ULT and DIGI, whose patterns have 64 rows, the only one) changes nothing and leaves a placeholder skipped, now also in IMF, where it made it a pattern of the song's own.
- MOD (other than `FLT8` / `EXO8`): order bytes of 128 and up (#260). The patterns a file stores are counted as players count them: an order byte from 128 on counts only when the file size fits the patterns up to the highest byte of all 128 orders (a file whose orders past the song length are `0xFF` can store 256 patterns), not when it fits those up to the highest played order. Orders `0, 130, 1` with `131` past the song length, in a file sized for 131 patterns, read 131 and played pattern 130 (players read 2 and skip that order); a file storing 256 patterns read its samples from inside the pattern data. Patterns from 128 on are read only when a played order names one, with a load warning that `save()` refuses more than 128 (`remove_unused_patterns()` renumbers them); a file storing more with no order playing them loads its first 128, with a load warning. A played order naming a pattern the file does not store now gives a load warning (it is skipped in playback and saved back as it is). Orders past the song length of 128 and up no longer make `load()` drop all of them, so the hidden patterns other orders there name stayed in the song but were not saved: they are kept and saved back as they are (`[0, 1]` played with `3, 0xFF` past them saves back byte for byte), and `remove_unused_patterns()` keeps them. `save()` also stored the patterns up to the highest order byte, 128 and up included (`FLT8` / `EXO8`: 64 and up, as halves): a song whose orders are `0, 130, 1` with a pattern 2 no order names stored it, and players, which stop at pattern 1, read the samples from it. It now stores the patterns up to the highest order below 128 (64).

### Added
- OctaMED modules, `MMD0` (MED 3, OctaMED 1-4) and `MMD1` (OctaMED Professional 3-4), are loaded, edited, saved and timed by `MEDSong` (`.med`, `.mmd0`, `.mmd1`) (#53). It follows `MODSong`'s sample calls: up to 63 instruments of 8-bit samples (`MEDSample`, with MED's transpose, hold, decay, default pitch and MIDI settings), blocks with their own row count (`MMD0` 1-256, `MMD1` 1-3200) and track count (16 and 64 at most), notes `C-4` to `B-9` (`D-9` in `MMD0`), and effects of four hex digits (`MEDNote`; `decode_effect(..., 'med')` names them). Tempos follow the song's tempo mode (SoundTracker-compatible, BPM with rows per beat, 8-channel; `MEDSong.tempo_to_bpm`), and `set_tempo` / `set_default_tempo` take BPM. Synthetic and hybrid instruments, and samples stored in ways nodmod does not decode, are kept as stored. Unchanged files save back byte for byte; edits that keep every structure's size are written in place, others store the file anew. Song lengths match `openmpt123 --info` on 160 corpus files (80 `MMD0`, 80 `MMD1`). `detect_format`, `probe_file` and `load_song` recognize `MMD2`, `MMD3` and `MMDC` files and refuse them with `NotImplementedError`.

## [1.2.2] - 2026-12-13

### Fixed
- MDL effect helpers that write a cell's columns themselves no longer make the cell stop playing a loop, row delay, speed, tempo, jump or break in its other column (#214): the second-column helpers (`set_volume_slide`, `set_fine_volume_slide`, `set_retrigger_volume_slide`, `set_tremolo` and `set_tremor`, which write `G`-`K`), `set_sample_offset`, and `set_volume` / `set_volume_column` (a cell with a volume plays only one of its two effects) raise `ValueError` instead, as the other helpers have since 1.2.0. For example `set_tremor` next to an `EE2` wrote `K22` and the row delay was lost.
- `MDLSong.save()` of a version 0 song (`version` below `0x10`) raises `ValueError` for empty instruments after the last one with a sample (#214): version 0 files store only samples, instrument `n` being sample `n`, so these were dropped and the reloaded song had fewer instruments. Empty instruments between ones with samples are kept, as before.
- `MDLSong.save()` counts the empty track that keeps a trailing channel that is off and empty toward the file's 65535 tracks, raising `ValueError` past them rather than `struct.error` (#214). Songs within the 255-pattern, 32-channel limits need at most 8160 tracks, so no real song reached it.
- MOD `save()` / `to_bytes()` kept the patterns that only the order entries past the song length name ("hidden" patterns) for 15-sample Soundtracker modules only (#208). For 31-sample MODs (`M.K.`, `6CHN`, `8CHN`, `FLT8` and the other tags) those entries were written as 0 and the patterns after the highest one the song plays were dropped, so a save and reload lost them; three real modules (`6CHN`, `8CHN`, `FLT8`) failed the corpus round trip. The entries are now kept and saved back for every MOD (as 4-channel halves in `FLT8` / `EXO8` files), so unchanged files keep every stored pattern and, when nothing else changes, save back byte for byte. They are still never played, and follow edits as the Soundtracker ones did: they move with the song's length and are cut off where it reaches 128 orders; `remove_unused_patterns()` removes the patterns only they name (they do not count as used) and renumbers the entries, dropping them from the first one whose pattern is gone; all of them are dropped when one names a pattern that does not exist, and by `remove_all_patterns(sequence_only=False)` (also for Soundtracker modules, whose entries could name the new patterns added after it). `convert_to_31_samples()` keeps them; it dropped them, and the patterns only they named.
- DBM: in a file without a `SMPL` chunk, sample data put into an instrument the file has (`load_sample_from_raw(..., instrument_idx=...)`, `set_sample_pcm`, `replace_sample`, `copy_sample_from(..., instrument_idx=...)`, `load_sample(..., instrument_idx=...)`) is saved; `save()` left the chunk out while the number of stored samples was unchanged, and the data was lost. Likewise, in a file without an `INST` chunk, which stored sample an instrument plays is saved when the instrument's other values are unchanged (#213).
- DBM: a file that stores no song (no `SONG` chunk, or `INFO` counting none) saves back byte for byte while unchanged, as does one without a `PATT` chunk whose `INFO` counts patterns; `save()` rewrote `INFO`, counting the empty song made up on loading and no pattern, so a file without a `SONG` chunk was saved claiming a song it did not store. An `INFO` written again (after edits that change its counts) counts the songs and patterns the file stores (#213).
- DBM `save()` refuses a bool or a float (`True`, `1.0`) in an instrument's volume, rate, panning or loop, an envelope's points, sustain or loop points, a cell's instrument number or a pattern's row count also when it equals the value loaded; such values were saved as the stored bytes (#213).

### Added
- `benchmarks/micro.py`, micro-benchmarks that need no module collection (#189): 455 cases over the bundled modules (probing, loading, lengths, used samples, `get_song_info`, `iter_cells`, `iter_effects`, `iter_playback_rows(include_cells=True)`, `to_ascii`, pattern `repr()`, `decode_effect` loops, `copy()` of loaded and of fully built songs, `diff()`, `transpose`, `scale_tempo`, `scale_volume`, untouched and edited `save()`); 32 channels x 32 patterns x 64 rows songs built through the API with a fixed seed in MOD, XM, S3M, IT, MPTM, PTM, ULT, IMF, DBM, MDL and AMS (the same, plus creation, 2,048-call `set_note` and `set_vibrato` loops, `shift_pattern`, `copy_row` and `copy_channel_data`); `detect_format` and `probe_file` on files with about 2 MB of samples; sample codecs (500 KB 16-bit and 64 KB 8-bit samples: lazy load, load and decode, untouched save, encode; IT compressed, MDL and AMS packed samples from a local corpus, skipped without one); and `tracemalloc` bytes per cell of 131,072-cell songs, as loaded and with every pattern built. Each case reports the median of repeated `perf_counter_ns` runs with the garbage collector off, a check value that must not vary, and how many patterns stay as stored and samples undecoded. `--src` times another checkout, `--json` saves a run, `--compare OLD NEW` prints old/new ratios (`--markdown` for pull requests), `--profile CASE` prints cProfile's top functions, `--filter` picks cases, `--quick` makes a short run.

### Changed
- `benchmarks/scan.py` takes the format list from one place: `--profile` accepts only the 20 format names, and `.stk` / `.m15` files (untagged Soundtracker modules) are scanned as MOD (#189).
- `detect_format`, `probe_file` and `load_song` took a valid AMS, DigiBooster Pro or Digitrakker file with `SCRM` at byte 44 and `0x10` at byte 29 for an S3M, and refused to load it (#212). Both bytes lie in their header fields: in a Velvet Studio file, whose title is 0-30 characters long, byte 29 is the speed or a count when the composer's name holds `SCRM` (a 12-character title, speed 16). A whole header of these formats now wins over the S3M type byte; an S3M whose title starts with their signature fails their header checks and is still an S3M.
- Effect helpers in cells with several effect columns (ULT, IMF, DBM, MDL, AMS) write what the cell then plays (#212). A speed, tempo, jump, break, loop or row delay that another column of the cell keeps from playing is no longer taken as already written (`set_tempo(..., if_occupied='free_channel')` on an AMS cell holding `('0F03', '0F80')` returned without writing, and the row played no tempo): it is written where it plays, or refused as other conflicts are. Writing the value another column holds where it plays is no longer refused (`set_speed(3)` on AMS `('0F03', '0F05')` raised `ValueError`; it now gives `('0F03', '0F03')`). A command that a `2D`-`3F` parameter command after it would change is refused (`set_tempo(140)` on AMS `('0F80', '2D05')` wrote `0F8C`, which played a tempo slide). When a command that is not a global effect is refused, the message no longer suggests `if_occupied='free_channel'`, which moves global effects only.
- `scale_tempo` no longer refuses a tempo command that another effect column of its cell keeps from playing (AMS `('0F20', '0F03')` by 0.5: "tempo 32 would become 16"; MDL too) (#212). It is scaled when the result fits, and left as it is otherwise.
- `AMSSong.clear_channel_notes` keeps a `2D`-`3F` command that changes a kept global effect's parameter when an empty column or a dropped channel effect sits between them (#215). `('0F60', '', '2D80')` and `('0F60', '0110', '2D80')` became `('0F60', '', '')`, which plays 96 BPM instead of 128. It follows which command holds the cell's effect slot, so a `2D`-`3F` that changes a removed channel effect still goes.
- `AMSSong.scale_tempo` on an Extreme's Tracker file whose first row slides the tempo (`('0F80', '2D05')`) writes the starting tempo again (#215): the slide was taken for a set tempo, so none was written and the song played slower instead of faster. It goes on a free channel left of the slide, since a tempo set after it on the row stops it (as openmpt123 plays it); with no free channel there, `ValueError`.
- An AMS pattern standing for one the file lacks (not played) stays played once written into, even when cleared again (#215): `clear_pattern` made it a missing pattern again, and `get_effective_row_count` went back from 64 to 0.
- `detect_format` and `probe_file` read only the start of a module (its first 64 KiB, plus the few headers an S3M, IT, MPTM or DBM file points to further on) instead of the whole file, from a path or a seekable stream (#199). A stream that cannot seek is still read to its end, and `probe_file` still reads MDL and AMS files whole (it checks them by loading them). The results are unchanged.
- `load_song` parses an MDL or AMS file once: the format check and the load each parsed it (#199).
- MOD, MTM, STP, PTM, FAR, 669, STM, STX, DigiBooster, Oktalyzer and SoundFX patterns are loaded as XM, S3M and IT ones are (#199): a pattern keeps only its stored cells until `pattern.data` is first used, and `get_song_duration`, `get_used_samples` and saving an unchanged song do not build the full grid. New patterns from `add_pattern` in these formats are built when first used too, and `get_song_duration` no longer builds ULT patterns, MPTM ones with a jump, break or tempo on a row, or S3M placeholders at the end of the pattern list. Nothing changes in what `pattern.data` holds.
- PTM sample data is decoded when first read, as XM and compressed IT data are (#199); an unchanged sample is saved from its stored bytes without being decoded.
- Saving an XM, S3M, IT, MPTM, ULT or IMF song encodes only the cells a loaded pattern stores, so an unchanged pattern's grid is not built (#200); empty cells of built patterns are written without being checked one by one. An XM sample whose data was not read since loading is saved from its stored bytes, without being decoded, and XM sample data is delta-encoded without a Python loop per value. IT, MDL and AMS sample data is written without an extra copy on little-endian machines. The bytes saved are unchanged.
- Cells have `__slots__` (#201): `Note` (`MODNote`), `XMNote`, `S3MNote`, `ITNote`, `STPNote`, `ULTNote`, `IMFNote`, `DBMNote`, `MDLNote` and `AMSNote` hold their fields only, which takes less memory per cell. **Attributes other than a cell's fields can no longer be set on it**: `note.my_flag = 1` raises `AttributeError`, and a cell has no `__dict__` (`vars(note)` raises `TypeError`). `copy.copy`, `copy.deepcopy` and pickling work as before, and cells pickled by earlier versions load (attributes other than the cell's fields are dropped; fields missing from such a pickle take their defaults). The view types (`CellView`, `RowView`, `PlaybackRowView`, `EffectView`, `SampleView`, `SongView`, `SongDifference`) have `__slots__` too, and views pickled by earlier versions load.
- `Song.copy()`, `copy.deepcopy()` of a pattern, `copy_row`, `shift_pattern` and `copy_channel_data` copy cells directly rather than one by one through `copy.deepcopy` (#201). Copies are as independent as before.
- `diff()` reads the patterns still kept as loaded (stored cells) without building their grids, so comparing two loaded songs builds none; `scale_tempo()`, `transpose()` and `remove_unused_samples()` / `remove_unused_instruments()` read them the same way and build only the patterns they change, and `scale_tempo()` keeps for its undo only what it may change (#201). `get_song_duration()` no longer builds the `timestamp()` lists, and `get_song_info()` plays the song through once instead of twice. The results are the same.
- `iter_cells()`, `iter_effects()`, `to_ascii()` and a pattern's `repr()` read the patterns still kept as loaded (stored cells) without building their grids (#202). `iter_effects()` reads the cells directly instead of going through `iter_cells()`, and without `include_empty` visits only the cells a pattern stores. `to_ascii()` and `repr()` join their lines instead of adding to a string, and each cell type makes its own `CellView`. The results are the same.
- `decode_effect()` keeps the last 4,096 effects it decoded from plain strings and returns the same `EffectInfo` (a frozen dataclass) for them again (#202). Errors are not kept: an effect or format that cannot be decoded raises `TypeError` or `ValueError` on every call, as before; other arguments (string subclasses, non-strings) are decoded each time.

## [1.2.1] - 2026-12-13

### Added
- In-memory module I/O, in every format (#184). `load_song`, every format's `load()`, `probe_file` and `detect_format` take a readable binary file object (`io.BytesIO`, an open file, a `zipfile` member, an HTTP body) besides a path, read from its current position; `probe_file` and `detect_format` put a seekable one back where it was, and streams that cannot seek are never asked to. Every format's `save()` takes a writable binary file object, written at its current position and left open; `save_ascii()` stays path-only. These calls take a keyword-only `filename` naming a file object, for the formats told apart by file name only (untagged 15-sample Soundtracker MODs), for `metadata_from_filename` and in messages; by default a file object's `name` is used, and a nameless stream leaves `metadata_from_filename` metadata as loaded. New functions for bytes, since a `bytes` argument stays a path: `load_song_from_bytes(data, *, filename="", verbose=False)`, `probe_bytes(data, *, filename="")` and `detect_format_from_bytes(data, *, filename="")`, plus `Song.to_bytes(**kwargs)`, which returns the bytes `save()` writes (keyword arguments go to `save()`). `ProbeResult.path` is a file object's or bytes' name, or `''`.
- The package ships a `py.typed` marker (PEP 561), so type checkers read nodmod's annotations (#185). mypy checks the package with the configuration in `pyproject.toml` (mypy 2.4.1: `mypy src/nodmod` reports no errors), and `tests/typing_smoke.py` checks the public API as an installed package's users see it.
- HTML documentation at https://erodola.github.io/nodmod/, built with Sphinx (autodoc, furo theme, MyST for the Markdown pages) from `docs/` (#187): a usage guide (`docs/usage.md`), the notes for each of the 20 formats with a capability matrix (`docs/formats.md`), and an API reference covering all 84 names in `nodmod.__all__`. `.github/workflows/docs.yml` builds it with warnings as errors on every pull request and push to main, and publishes it to GitHub Pages on pushes to main; `docs/requirements.txt` pins the tools. `pyproject.toml` lists the site as the `Documentation` project URL.
- Package metadata: project URLs (homepage, repository, issues, changelog), keywords, and the `Typing :: Typed`, `Topic`, `Intended Audience` and `Operating System` classifiers (#185).

### Changed
- The README is shorter and organized by topic (#187): a format-count badge and a capability matrix of the 20 formats (extensions, channels, samples or instruments, volume column, effect columns, sample loops, mutes stored in the file, several sequences) replace the list of format names; the per-format notes moved to `docs/formats.md` and the detailed index conventions (note ranges, sample tuning, `load_sample` arguments per format) to `docs/usage.md`; "New API Additions" is split into "In-memory I/O", "Inspection & Views", "Sample PCM & NumPy" and "Playback Timing"; "Project Status", "Contributing" and "Requirements" describe the current library. Its links are absolute, so they work on PyPI. Corrected on the way: STM and STX notes can be `off`; MOD-style `load_sample` takes `(fname, sample_idx=None)` and returns `(sample_idx, sample)`; IMF, DBM, MDL and AMS have `validate_samples`, `validate_sample_loop`, `sanitize_samples` and `copy_samples_from`.
- Docstrings of `Song.iter_cells`, `Song.iter_rows`, `MODSong.get_used_samples`, `Sample.validate_loop`, `Sample.sanitize_loop` and `Instrument` have a blank line before their bullet lists, so they render as lists (#187).
- `requires-python` is `>=3.10`, with no upper bound (it was `<3.15`) (#185).
- CI runs the tests twice, without NumPy and then with it, on Linux (Python 3.10-3.14), macOS and Windows (3.12), type-checks the package with mypy, and checks the built wheel and sdist: `twine check --strict`, `py.typed` in both, and the wheel installed into a clean environment, smoke-tested and type-checked as users see it (`.github/scripts/check_dist.py`). The publish workflow runs the same checks in a job without the PyPI token before publishing what it built (#186).
- The license is declared the PEP 639 way (`license = "MIT"`, `license-files = ["LICENSE"]`); building needs setuptools 77 or later (#185).
- `detect_format` and every format's `load()` and `save()` raise `TypeError` for an `int`, as `load_song`, `probe_file` and `load_sample` already did (#226): it was taken for a file descriptor, read or written and then closed. Pass a file object (`open(fd, 'rb', closefd=False)`) instead.
- Annotations, for type checkers (#185, #227): file arguments are `FileSource` (loading and probing modules, `load_sample`) and `FileTarget` (`save()`, `save_sample`), in every format: a path (`str`, `bytes`, `os.PathLike`) or a binary file object, matched as at runtime by its `read()` / `write()` (the `BinaryReader` and `BinaryWriter` protocols), so `zipfile` members, `gzip` files, temporary files and readers of one's own type-check and text streams do not; these types are importable from `nodmod.types` and documented with the base types. `filename` hints are `str | None`; `load_song` and `load_song_from_bytes` return `Song`; `iter_cells`, `iter_rows`, `iter_effects`, `iter_samples`, `iter_playback_rows` and `Song.decode_effect` have return types; tempos are `float` where formats store fractional ones (`SongView.default_tempo`, `PlaybackRowView.tempo`, `TimingSetup.tempo`); `CellView.sequence_idx` is `int | None` (None for the played rows `iter_rows(reachable_only=True)` gives past the end marker); `MPTMSong.copy()` returns `MPTMSong`; `MODSong.get_sample_from_note` and its siblings take `bytes` as well as `bytearray`. Behaviour is unchanged.

### Fixed
- MPTM `save()` / `to_bytes()` checks what the file cannot store again (#185): more than 3999 samples or 255 instruments, a tempo mode other than `'classic'`, `'alternative'` or `'modern'`, and a sequence speed outside 1-255 or tempo outside 32-1000 raise `ValueError`. Since 1.1.9 these were saved anyway, speeds and tempos clamped, and an unknown tempo mode failed with `tuple.index(x): x not in tuple`.
- `ITSong.set_sample_for_note` and `set_sample_map_range` raise `TypeError` for a note that is neither text nor an int (a bool, a float, None); it raised `AttributeError` (#185).
- `metadata_from_filename=True` with a `bytes` path (MOD, MTM, DIGI, OKT, SFX, STP) raised `TypeError`; `Song.artist_songname_from_filename` takes `bytes` and `os.PathLike` paths as well (#226).
- Error and progress messages name a `bytes` path as text (`broken.it`, not `b'broken.it'`) (#226).
- `load_sample` / `save_sample` with a binary file object, in every format (#226): a stream that has `seek` but cannot seek (a `zipfile` member of an archive read from a pipe or an HTTP body) is read from where it is; it raised `io.UnsupportedOperation`. A stream that can seek is still read from its start, and one that says it can but fails to is read from where it is. A text stream (`io.StringIO`, a file opened without `'b'`) raises `TypeError` asking for binary mode; reading one raised `ValueError` ("not a WAV file") or `UnicodeDecodeError`, and writing one a `TypeError` from the stream. `save_sample` writes the whole file to a `bytes` path (it raised `AttributeError`), to a file object with only `write()` (it raised `AttributeError` for the missing `flush()`) and to a raw stream that takes part of each write (the rest was dropped, leaving a truncated WAV), as `save()` does for modules.

## [1.2.0] - 2026-12-13

### Added
- Velvet Studio and Extreme's Tracker modules (`.ams`, Velvet Studio format versions 2.00-2.02 and Extreme's Tracker 1.x): `AMSSong` loads, edits, saves and times them, and `load_song`, `probe_file` and `detect_format` recognize them (#149); `version` tells the two apart and `save()` writes the version it says. Instruments (`AMSInstrument`) hold up to 16 samples (`AMSSample`) with a 120-note map, volume, panning and vibrato envelopes (`AMSEnvelope`), a fade-out and a vibrato amplification; sample calls take the instrument and the sample's number within it, as in IMF. Velvet Studio's packed samples are unpacked on first use and saved back as stored while unchanged, and shadow instruments keep sharing their source's data on save while both are unchanged. Extreme's Tracker files load with one instrument per sample and save back as 1.x files; what they cannot store is refused when edited. Cells are `AMSNote`, with a volume and four effect columns in Velvet Studio's notation (`decode_effect(..., 'ams')`). Timing plays a cell's commands in their stored order as the trackers do, Velvet Studio 2.02's fractional starting tempos included. Files save back byte for byte while unchanged.
- `set_effect` and `set_effect_rc` take a keyword-only `column` (`'effect'`, the default, or another of the format's effect columns: `'effect2'` in ULT, IMF, DBM and MDL, up to `'effect4'` in AMS); another column raises `ValueError`. `CellView` has `effect3` and `effect4` (None outside AMS), and `iter_effects()` gives one view per column.
- Digitrakker modules (`.mdl`, format versions 0.x and 1.x): `MDLSong` loads, edits, saves and times them, and `load_song`, `probe_file` and `detect_format` recognize them (#148). Instruments (`MDLInstrument`) hold up to 16 samples (`MDLSample`), each playing a range of notes with its own volume, panning, fade-out, vibrato and envelope choice; sample calls take the instrument and the sample's number within it, as in IMF. Samples share the file's sample bank copy-on-write: unchanged ones keep sharing what they share on save. Digitrakker's packed samples are unpacked on first use and saved back as stored while unchanged. Envelopes are numbered tables shared by the song (`MDLEnvelope`). Version 0 files load with one instrument per sample and save back as version 0. Cells are `MDLNote`, with a volume and two effect columns in Digitrakker's notation (`decode_effect(..., 'mdl')`); patterns are stored as shared tracks, which saving deduplicates. Timing plays a cell's two effects as Digitrakker files play, including tempos below 32. Unknown chunks are kept; files save back byte for byte while unchanged.
- The playback simulation takes a `tempo_command` hook (`TimingSetup`), for formats whose tempo command sets tempos below the family's lowest and has no memory (Digitrakker).
- DigiBooster Pro modules (`.dbm`): `DBMSong` loads, edits, saves and times them, and `load_song`, `probe_file` and `detect_format` recognize them (#58). Instruments (`DBMInstrument`) each have one sample (`DBMSample`), so sample calls take the instrument's number; they have a panning and volume and panning envelopes (`DBMEnvelope`). Instruments sharing stored sample data each get their own copy, and keep sharing it on save while it is unchanged; 32-bit samples read as 16-bit. A module's several songs are `sequences` of `DBMSequence`, with MPTM's calls. Cells are `DBMNote`, with two effect columns (`effect2`) in DigiBooster Pro's letters (`decode_effect(..., 'dbm')`). Timing plays a cell's two effects as DigiBooster Pro does, moving a speed, tempo, jump, break, loop or delay that fits nowhere to a free channel of its row. Echo settings, pattern names and unknown chunks are kept; files save back byte for byte while unchanged.

### Changed
- `if_occupied='second_column'` writes into the first free effect column after the first (the only one, `effect2`, outside AMS); when every column is taken it raises `ValueError` as before.
- MPTM's sequence calls (`current_sequence`, `select_sequence`, `add_sequence`, `remove_sequence`, `set_sequence_name`, `remove_unused_patterns` across sequences) now come from a mixin shared with DBM; they behave as before.
- The sample-bank documentation lists ULT among the formats whose samples are stored as S3M's.
- A DigiBooster Pro file named `.digi` now loads as a DBM module (it was refused as a damaged DIGI file), and `DIGISong.load` refuses one with a message pointing to `DBMSong`.

### Fixed
- `get_effective_row_count()` returns 0 for an order whose pattern players skip, such as the blank placeholder loaded for an order naming a pattern the file does not store (S3M, ULT, IMF and the other formats with such placeholders); it counted the placeholder's 64 rows.
- Effect helpers in ULT and IMF (and DBM, MDL and AMS): a speed, tempo, jump, break, pattern loop or row delay that the cell's other effect column would keep from playing, or a write that would keep one there from playing, raises `ValueError` (`if_occupied='free_channel'` moves the effect to a free channel instead); one that loses to the same kind of command in the other column is written there. Such writes used to succeed and the command was lost (a tempo next to a speed: in IMF always, in ULT on channel 0).
- `detect_format` / `probe_file`: an untagged 15-sample Soundtracker module (`.mod`, `.stk`, ...) whose title starts with `MTM`, or with Imago Orpheus's `IM10` at byte 60 (in a sample name), is recognized as MOD; it was taken for a damaged MTM or IMF file.

## [1.1.9] - 2026-12-11

### Added
- UltraTracker modules (`.ult`, UltraTracker 1.3-1.6): `ULTSong` loads, edits, saves and times them, and `load_song`, `probe_file` and `detect_format` recognize them (#146). Samples are S3M's (16-bit samples and ping-pong loops included, volumes 0-255, a finetune in version 4 files); cells are `ULTNote`, with no volume column and two effect columns in ProTracker's letters (`decode_effect(..., 'ult')`). Timing keeps one of a cell's two effects and can drop a speed, tempo or break that fits nowhere else. Files save back byte for byte while unchanged.
- Imago Orpheus modules (`.imf`): `IMFSong` loads, edits, saves and times them, and `load_song`, `probe_file` and `detect_format` recognize them (#147). Instruments (`IMFInstrument`) have a note-to-sample map, volume, panning and filter envelopes (`IMFEnvelope`) and a fadeout; samples (`IMFSample`) are numbered within their instrument, as in XM. Cells are `IMFNote`, with two effect columns (`effect2`) in Imago Orpheus's letters (`decode_effect(..., 'imf')`). Files save back byte for byte while unchanged.
- OpenMPT modules (`.mptm`): `MPTMSong` loads, edits, saves and times them, and `load_song`, `probe_file` and `detect_format` recognize them (#143). It is an `ITSong` with OpenMPT's limits (127 channels, 4000 patterns of up to 1024 rows, 4000 orders, 3999 samples) and additions: several order lists (`sequences` of `MPTMSequence`, `current_sequence`, `add_sequence`, `remove_sequence`, `set_sequence_name`), tempos of 32-1000 BPM with fractions, tempo modes (`set_tempo_mode`: classic, alternative, modern), time signatures and tempo swing for the song and per pattern, the `#` parameter extension and OpenMPT's extra effects, and `fade` notes. Timing follows the playback-behaviour flags stored in the file. Plugin settings, tunings, parameter-control notes and OpenMPT's other properties are kept and saved back; a loaded file reloads unchanged, and saving it again gives the same bytes.
- A second effect column, for ULT and IMF: `effect2` on its cells, `set_note(..., effect2=...)`, `set_effect2`, `if_occupied='second_column'` for the effect helpers, `CellView.effect2` (None in other formats) and `EffectView.column` (`'effect'` or `'effect2'`; `iter_effects()` gives one view per column). `scale_tempo` and `scale_volume` read both columns.

### Fixed
- IT: pattern and channel names stored after an embedded MIDI configuration are read; they were looked for inside it, so they were lost and the bytes after them were reported as extra header data that is not saved.
- IT: OpenMPT's OPL (FM synth) samples keep their 12-byte patch and are saved back as such; they were decoded as compressed audio, which read past them and could hide OpenMPT's extension data from the loader.
- Playback timing: order entries without a pattern are stepped over, so song lengths match `openmpt123` where a jump lands among them. The song starts at its first pattern, and stepping onto a skipped entry a second time ends the song; a break row pending across such entries is kept.
- IT songs with OpenMPT extension data but no samples and only empty 64-row patterns store their first pattern, so readers find the extension data after it; with nothing stored there, it was not found.
- `set_sample_loop` (and MOD's `set_sample_loop_bytes`, IT's `set_sample_sustain_loop`) raises `TypeError` for loop points that are not integers in every format, as PTM did: `True` / `False` were taken as 1 / 0, and a float was stored as it was. Integers of other types, such as NumPy's, are accepted everywhere; PTM refused them (#172).
- `STPSong.copy_sample_from` into a version 0 or 1 song refuses a sample whose name is longer than 30 characters or whose path is longer than 31, as those files store them, instead of `save()` failing later; version 2 samples can hold longer ones (#173, #175 by @Beehtrix).
- `pyproject.toml`'s description and `benchmarks/scan.py` name UltraTracker, Imago Orpheus and OpenMPT.
- Re-audit follow-ups (#181):
  - MPTM: a small song (one channel, one or two rows) saves: zero bytes after the header move OpenMPT's block to offset 0x100, as readers need (`save()` raised an internal error). A file naming a selected sequence past 255 no longer makes `probe_file` and `load_song` raise `ValueError`. An empty sequence keeps restart position 0 through a save.
  - IT: `copy_instrument_from` refuses an instrument whose samples would be numbered past 255 before copying anything; `iter_samples(include_empty=False)` keeps FM (OPL) samples.
  - ULT, IMF: an effect already in a cell's second column is not written into the first too; `if_occupied='volume_column'` errors name the effect the cell holds; a tempo or speed next to ULT's `F00` (which sets both) in the second column is refused, as over it.
- Core audit fixes (#176):
  - Playback timing: orders naming a pattern past the last one the file stores (S3M, STM, STX, 669, PTM, FAR, DIGI, OKT, SFX, STP, ULT and IMF keep placeholders for them) are stepped over, as in IT. Songs that wrap or jump onto such orders could be timed too short or far too long.
  - Format detection: `MTM` at the start of a file and `IM10` at byte 60 claim it only with a valid MTM or IMF header (a MOD whose title starts with "MTM", or with "IM10" in a sample name, was refused as MTM or IMF); damaged ones are still reported as such when no other format claims the file. A valid STM header comes before a MOD tag at byte 1080, and so does a valid 669 header when the sample headers are not valid MOD ones.
  - Second effect column (ULT, IMF): `if_occupied='free_channel'` picks a channel only when both columns are free; `if_occupied='raise'` counts an effect in either column; a speed or tempo in the second column is replaced where it is instead of being left next to the new one. `set_effect2` is on every song (formats with one column raise `NotImplementedError`), with `set_effect2_rc`.
  - `STPSong.copy_sample_from` checks names and paths in version 2 songs too (up to 30 and 256 characters, without NULs), instead of `save()` failing later.
  - Tests: `tests/test_cross_format_api_nits.py` runs without NumPy and covers ULT and IMF `save(validate_samples=)`; the save-stability test covers a song of every format.
- ULT audit fixes (#178):
  - `set_default_speed`, `set_default_tempo`, the effect helpers and `scale_tempo` follow UltraTracker's split of `Fxx` (speeds `F01`-`F2F`, tempos `F30`-`FFF`) and read both effect columns: `set_default_tempo(35)` wrote a speed, speeds of 32-47 were refused, `set_tempo` overwrote an `F20`-`F2F` speed and `scale_tempo` added a second tempo next to one in the second column. `F00` (speed 6 and tempo 125) counts as both, and `scale_tempo` refuses a song where it resets the tempo on a row without a tempo command.
  - Orders name patterns 0-253 (254 and 255 are the skip and end markers), so `add_pattern` stops at 254 patterns; a sequence naming pattern 254 or 255 was lost on reload.
  - Loading: a panning table cut by the end of the file reads as zeros (removing a channel crashed); a sample cut short gets a new header on save (a sample added after it was swallowed on reload); a sample rate of 0 plays at 8363 Hz (`get_sample_duration` divided by zero); `get_effective_row_count` works on orders naming patterns the file does not store.
  - Samples: in version 1-3 songs, `replace_sample` (a WAV or a sample object) and `copy_sample_from` resample other rates to 8363 Hz, as `load_sample` does (`save()` refused them); `replace_sample` takes the new sample's finetune unless `keep_tuning=True` and refuses stereo samples; empty slots with an edited volume, finetune, rate or file name are saved.
  - Saving: `remove_channel` and `swap_channels` keep each channel's stored track with it; samples whose stored address runs past 32 bits no longer crash `save()`; an empty order list is saved, as loading allows; bools raise `TypeError` as channel or row indices, as `load_sample_from_raw`'s sample width and as `save()`'s `version`.
- IMF audit fixes (#179):
  - Added `IMFSong.set_key_off` (`Qxx`), `sanitize_samples`, `copy_instruments_from`, `copy_samples_from` and `get_sample_loop_type`, as in XM and ULT, and `IMFSong.order_list_raw`, the stored order list with its `+++` entries, as in S3M and IT: `remove_unused_patterns` and other order edits keep them, so `Txx` jumps stay on target, and `diff()` compares them.
  - Damaged files: a sample, pattern or instrument whose stored length or sample count does not match the bytes loaded is saved with its real one (its stale header swallowed or shifted what was added after it); patterns of 0 or more than 4096 rows are skipped in playback and saved back as stored (timing raised `IndexError`, and a huge row count could exhaust memory); a pattern past the end of a cut-off file is not played, and an instrument past it is left empty, with a load warning.
  - A stored speed of 0 plays as 6 (the song timed as 0 seconds, or raised `ZeroDivisionError` with a tempo command).
  - Channels: `add_channel` refuses counts that are not positive integers; `remove_channel`, `set_n_channels` and `swap_channels` refuse to leave a disabled channel last, which `save()` refused later; muting a disabled channel leaves it disabled; `save()` refuses channel statuses above 2.
  - Names are checked when they are set (`set_songname`, and `name` in `load_sample` and `load_sample_from_raw`), not at `save()`, and non-Latin-1 names warn once, at `save()`; `load_sample_from_raw` refuses a bool `sample_width`.
  - `resize_pattern` and `copy_pattern_from` on a pattern the file does not store save it; an envelope without points refuses a sustain or loop point; `set_sample_loop` with length 0 turns the loop off, and a ping-pong loop turned off has its flag and endpoints cleared in the saved file.
  - `IMFSong.set_volume_column` and `ULTSong.set_volume_column` take the same arguments as in other formats (they still raise `NotImplementedError`).
- MPTM and IT audit fixes (#177):
  - MPTM: each sequence keeps its own restart position through a save (`get_restart_position` / `set_restart_position` act on the selected one); a sequence's out-of-range speed or tempo is clamped on load, with a warning, instead of making `save()` fail.
  - MPTM tempo swing is fitted to the rows per beat on load (missing factors are 1, extra ones dropped, the rest normalized), in memory as well as on save, so a song times the same before and after a reload; clearing a pattern's time signature clears its swing.
  - MPTM `scale_tempo` scales tempos above 255 (up to 1000), `Txx` commands extended by `#xx` and every sequence's starting tempo.
  - MPTM effects decode with their own format, `'mptm'` (`decode_effect(..., 'mptm')`): OpenMPT's `#`, `\`, `:`, `+` and `*` have names; errors list them and name MPTM in place of IT.
  - MPTM pattern edits (clearing, resizing, shifting and copying rows, channels and patterns, a smaller `n_channels`) move, copy or remove the parameter-control notes in the cells they change; `remove_all_patterns(sequence_only=False)` empties every sequence, not only the selected one.
  - MPTM: a song with no patterns and no samples keeps its properties (tempo mode and the like) through a save; `add_sample` and `add_instrument` stop at 3999 samples and 255 instruments; `probe_file` reads the order count, speed and tempo from OpenMPT's data, past the IT header's 256 orders and 255 BPM. A damaged OpenMPT block raises a load warning instead of `IndexError`.
  - IT: a smaller `n_channels` drops the channel names past it (they made the channel count grow back on reload); keyboard maps refuse samples above 255, which IT cannot store; a MIDI configuration the header announces is read only if it fits before the first data.
  - IT: OpenMPT's FM (OPL) samples hold their patch in `ITSample.opl_patch`, which `diff()` compares; `set_sample_pcm` clears it, `replace_sample` takes it from an FM sample, and `has_data` and `view().n_samples` count FM samples.

## [1.1.8] - 2026-12-10

### Added
- Soundtracker Pro II modules (`.stp`, versions 0-2): `STPSong` loads, edits, saves and times them as OpenMPT plays them, and `load_song`, `probe_file` and `detect_format` recognize them (#151). Cells and samples are MOD's (`STPNote`, `STPSample`), with patterns of 1-4096 rows each and Soundtracker Pro II's four-digit effects (`decode_effect(..., 'stp')`, such as `'4F06'`); the header's speed has a fraction of quarter ticks (`set_default_speed(speed, fraction=...)`) and the tempo comes from a CIA timer value. No restart position is stored: there are no restart-position calls and `view().restart_position` is None, as in MTM. Files save back byte for byte while unchanged.
- Farandole Composer modules (`.far`): `FARSong` loads, edits, saves and times them as OpenMPT plays them, and `load_song`, `probe_file` and `detect_format` recognize them (#145). Cells and samples are S3M's, with 16 channels, patterns of 2-256 rows and Farandole's one-digit effects (`decode_effect(..., 'far')`); songs play at a fixed tempo, and channels switched off in the header are muted, effects included. Files save back byte for byte while unchanged.
- PolyTracker modules (`.ptm`): `PTMSong` loads, edits, saves and times them as OpenMPT plays them, and `load_song`, `probe_file` and `detect_format` recognize them (#144). Cells and samples are S3M's (16-bit samples and ping-pong loops included); effects use ProTracker's letters with S3M-style fine slides plus PolyTracker's own `G`-`N` (`decode_effect(..., 'ptm')`). No restart position is stored: there are no restart-position calls and `view().restart_position` is None, as in S3M. Files save back byte for byte while unchanged.
- SoundFX modules (`.sfx`, `.sfx2`, `.mms`; SoundFX 1.x, 2.0 and MultiMedia Sound): `SFXSong` loads, edits, saves and times them as OpenMPT plays them, and `load_song`, `probe_file` and `detect_format` recognize them (#150). Cells and samples are MOD's; effects are SoundFX's own (`decode_effect(..., 'sfx')`), with `'stp'` (stop) and `'brk'` (pattern break) as notes, and the tempo comes from the header's timer value; the restart position is `restart_position`, `get_restart_position` and `set_restart_position`. Files save back byte for byte while unchanged.

### Changed
- `get_effective_row_count(sequence_idx, include_loops=True)` has one implementation for every format, on the playback simulation `iter_playback_rows()` and `timestamp()` use, so it follows each format's rules (#107). It counts the rows a pattern plays until a jump, a break or its end, with row delays (`EEx` / `SEx`) and pattern loops (`E6x` / `SBx`, unless `include_loops=False`). Counts change where the old per-format code differed from playback: MOD, XM, MTM and DIGI now count row delays; S3M and IT expand pattern loops and take `include_loops`; MTM no longer expands `E6x`, which MultiTracker does not play; STM/STX `Bxx` waits for the pattern's end, as it plays; S3M ignores effects on disabled channels; FT2's loop quirks apply in XM. It no longer copies the pattern on each call (about 2.5 times faster).

### Fixed
- `set_note(..., volume=True)` in S3M, STM, STX and 669 raises `TypeError` instead of storing volume 1 (#168).
- `scale_volume(channel=...)` no longer changes the default volume of empty sample slots that only notes on that channel name: nothing plays there, and some formats do not store such slots, so the change did not survive a save (#168).
- Core audit fixes (#169):
  - A new pattern must get a number the order list can name: S3M songs stop at 254 patterns (orders name 0-253; a pattern 254 came back as a `+++` skip marker), OKT songs at 254 and XM songs at 256 (more crashed `save()`), and SFX, DIGI and OKT count every pattern, including ones the file would not store, so `add_pattern` no longer goes past pattern 255.
  - 669 `replace_sample` with a sample object at another rate keeps the slot's loop when `keep_loop=True` (it was scaled as if it were the new sample's), and refuses a negative rate (it hung); S3M, STM and STX refuse a negative rate too.
  - S3M `replace_sample` into an empty slot sets the sample's loop and 16-bit flags, so the song reloads unchanged.
  - STM and STX `resize_pattern` check the order-list position, as in the other formats.
  - OKT `set_sample_pcm` and `replace_sample` keep a cut loop in whole words, so the song still saves.
  - 669 `transpose` treats `D#8` as out of range for samples 33-64 (669 stores it only with samples 1-32), so `out_of_range` decides instead of `save()` failing.
  - IT `load_sample(name=...)` refuses names longer than 25 characters, as `set_sample_name` does; IT `get_sample`, `get_instrument` and XM `get_instrument` refuse `True`/`False` (`TypeError`), and `set_sequence` refuses them as pattern numbers.
- Release polish (#170): the package description names all 14 formats; `benchmarks/scan.py` and the local-corpus test cover SFX (`.mms` included), PTM, FAR and STP; README notes and docstrings that listed the formats sharing a feature (sample-bank calls, sample durations, volume column, 16-bit samples, mutes stored in the file) name the new ones.
- DIGI timing: a break or jump to another order ends a running pattern loop (`E6x`), as OpenMPT plays DigiBooster files; the loop went on counting, so some song lengths and `iter_playback_rows()` differed from OpenMPT's.
- Cross-format API (#164, #165 by @Beehtrix): `save()` in S3M, STM, STX and 669 takes `validate_samples=` (keyword only, default False) as MOD, MTM, DIGI and OKT do; `resize_pattern` in MOD, DIGI and MTM checks the order-list position, as in the other formats, and its first argument is now named `sequence_idx` like theirs (`pattern=` still works, with a `DeprecationWarning`); docstrings and README notes name every format that shares the code.
- S3M, STM, STX, 669 and IT read and write WAV files through the same code as MOD and XM (#156). Their `load_sample` / `save_sample` now take a `pathlib.Path` or other `os.PathLike` (they raised `AttributeError`) and binary file objects such as `io.BytesIO`, and `load_sample` reads 32/64-bit float WAVs, WAVs with more than two channels (mixed to mono; IT keeps stereo as before), RF64 files and files whose `fmt` chunk comes after the audio, which it refused. 24- and 32-bit stereo WAVs loaded into S3M, STM, STX and 669 are mixed down before they are reduced to 16 bits, as in MOD and XM, so some values differ by 1 from before. Error messages for unreadable files are those of MOD and XM.
- Text outside Latin-1 in MTM song names and messages, 669 messages and sample names, and IT messages is saved as `?` with a `UserWarning`, as names in the other formats are, instead of silently (#163).
- OKT `set_channel_split` keeps channel mutes (`set_channel_enabled`) on the same channels: splitting moved a mute onto the channel before it, and joining left mutes on removed or shifted channels (#160).
- 669 `load_sample` resamples a WAV to 8363 Hz, the rate every 669 sample plays at, so it keeps its pitch (a 44.1 kHz WAV played 5.3 times too slow), and cuts a name from the file name to 12 characters, as 669 stores them; `set_sample_name` and `load_sample(name=...)` refuse longer names instead of `save()` (#158). `replace_sample` with a sample object at another rate resamples it too (its loop scaled with it), unless `keep_tuning=True`.
- S3M sample flags (#157): a 16-bit sample put in by `load_sample`, `load_sample_from_raw` or `copy_sample_from` gets its 16-bit flag, so the song reloads unchanged; STM and 669, whose files store no flags, no longer get a loop flag from `set_sample_loop` that a reload loses; STM, STX and 669 reduce a 16-bit WAV to 8 bits before the sample is stored. `add_channel` in S3M and XM invalidates the instrument-memory cache, as the other channel edits do.
- Effect codec (#162): `format_named_effect` takes format names as `decode_effect` does (`'MOD'`, `'.mod'`, `'STX'`, `'.669'`), names the format as given in its errors, and refuses values that do not fit the effect (a decimal pattern break above row 99 wrote four characters, such as `D105`); DIGI `E40` (`stop_sample`) writes back. `set_speed` takes 1-255 in S3M and IT (`Axx`), as `set_default_speed` does, instead of 1-31. `scale_tempo` no longer formats a tempo it has already refused.
- Limits are checked on the edit instead of failing at `save()` (#161):
  - `insert_pattern`, `duplicate_pattern`, `copy_pattern_from` and `add_pattern` respect the format's order and pattern limits, as `add_to_sequence` and `set_sequence` did: a MOD, MTM, DIGI, OKT, STM, STX or 669 song no longer reaches 129 orders, an S3M or XM song 257.
  - STM and STX refuse 16-bit samples in `load_sample_from_raw`; STM, STX and 669 refuse a 16-bit sample object in `replace_sample` (a 669 replacement also keeps 669's fixed rate and volume).
  - STM sample rates are 1-65535 Hz and names at most 12 characters, in `set_sample_rate`, `set_sample_name`, `load_sample_from_raw` and `load_sample`; `load_sample` resamples a WAV above 65535 Hz and cuts its file name to 12 characters, so the song reloads unchanged.
  - 669 `set_note` refuses `D#8` with samples 33-64; OKT `set_sample_loop` refuses odd loop points; MTM `copy_pattern_from` refuses a pattern whose row count differs from the song's.
  - `set_restart_position(True)` (MOD, XM) and sample indices given as `True`/`False` raise `TypeError` instead of being read as 1 and 0.
- `set_volume_column` works on STM, STX (volume 0-64) and 669 (0-15), whose cells hold a volume: `'volume'` was refused there (#159). Emptying a 669 note's volume (`command=None`) is refused, as a 669 note always has one (before, it was accepted and the song could not be saved). Formats without a volume column (MOD, MTM, DIGI, OKT) say so in their own name instead of "MOD has no volume column".
- WAV reading: a truncated `fmt` chunk raises `ValueError` (it raised `struct.error`), and RF64 audio ends at the size its `ds64` chunk gives, so chunks after the audio are no longer read as audio (#156).

## [1.1.7] - 2026-12-09

### Changed (breaking)

- `MTMSong`, `DIGISong` and `OKTSong` no longer subclass `MODSong` (#141): they share MOD's ProTracker-style cells, effects and samples through an internal base class, without MOD's own API. `isinstance(song, MODSong)` is False for them, and MOD's Soundtracker support (`convert_to_31_samples`, `soundtracker_version`, `soundtracker_tempo`, `n_sample_slots`), period tables (`PERIOD_TABLE`, `INV_PERIOD_TABLE`, `period_to_note`, `note_to_period`, `PAL_CLOCK`, `NTSC_SR`), 8-bit byte helpers (`get_sample_pcm_i8`, `set_sample_pcm_i8`, `set_sample_loop_bytes`), raw-cell decoders (`get_sample_from_note`, `get_effect_from_note`, `get_period_from_note`) and restart-position calls (`restart_position`, `get_restart_position`, `set_restart_position`, which only returned None or refused) are gone from them. Their `view().restart_position` is None (it was 0) and `get_song_info()` has no `restart_position` key (it was None), as for other formats that store none; they still restart at order 0. Error messages name the format (`MTM supports 1-32`, not `MOD supports`).
- `STMSong`, `STXSong` and `Composer669Song` no longer subclass `S3MSong`, and `STXSong` no longer subclasses `STMSong` (#142): they share S3M's cells, effects and samples through an internal base class (STX and STM share Scream Tracker 2's speed byte and timing through another). `isinstance(song, S3MSong)` is False for all three and `isinstance(stx, STMSong)` is False. S3M's channel table and header fields (`channel_settings`, `raw_channel_slots`, `compact_to_raw_channel`, `raw_to_compact_channel`, `default_panning`, `sig1`, `song_type`, `tracker_version`, `flags`, `master_volume`, ...) are gone from them, and so is `set_default_channel_panning`, which only refused; Muting a channel works as before (in memory, as in MOD). Error messages name the format, and STM and STX refuse more than 128 orders when the order list is edited, as they store at most 128 (before, the edit was accepted and `save` refused it; 669 already checked its 128).

### Changed

- `Song.diff()`'s comparison engine lives in `nodmod/_diff.py` (#138); `diff()` and its results are unchanged.
- The named effect helpers (`set_vibrato`, `set_volume`, ... and the code that writes them) live in `nodmod/_effect_helpers.py`, mixed into `Song` (#139); every helper keeps its signature, documentation and behaviour. `song.py` is down from about 2,650 to 1,930 lines.
- MOD and S3M (and the formats built on them) share their sample-bank and pattern/channel helpers through `nodmod/_sample_bank.py` (#140): `get_sample`, `set_sample`, `list_samples`, `remove_sample`, `keep_sample`, `remove_unused_samples`, `copy_sample_from`, `copy_samples_from`, `get_sample_pcm`, `set_sample_pcm`, `replace_sample`, `clear_pattern`, `clear_channel` and `clear_channel_notes`. In the MOD family this brings S3M's behaviour: `copy_sample_from` copies the whole sample (Oktalyzer's `sample_type` and the header details MTM and DIGI files keep were lost before), and `copy_samples_from` raises ValueError, copying nothing, when a source sample is empty or there are not enough free slots (before, an empty source made it return the same slot twice, for example `[1, 1]`).

### Fixed

- `replace_sample(idx, 'file.wav')` in STM, STX and 669 reduces a 16-bit or stereo WAV to 8-bit mono, as `load_sample` does; before, it stored a 16-bit sample that `save` then refused.
- S3M: writing PCM into an empty slot with `set_sample_pcm` sets the sample's 16-bit and loop flags at once (they were set only on the next write, so `diff` after a save and reload reported `flags`).
- `diff(max_differences=...)` refuses a bool or non-integer limit (`True` acted as 1, `2.5` was accepted).
- `copy_samples_from` with a source index out of range says "source" in the error, as `copy_sample_from` does.

## [1.1.6] - 2026-12-09

### Added

- `XMSong.set_sample_loop()` takes the loop type as a name (`'none'`, `'forward'`, `'pingpong'` or `'bidi'`, any case) as well as `Sample.LOOP_*`, and defaults to a forward loop, like `ITSong` (#110). Contributed in #122 by @dinsesh-builds.
- `XMSong.restart_position`, `get_restart_position()` and `set_restart_position()`, the calls `MODSong` (and MTM, 669, DIGI, OKT) has (#109; `set_song_restart` still works). `None` restarts at order 0; an order position outside the list raises `IndexError` as before (MOD raises `ValueError`), and a position that is not an int raises `TypeError` (in `set_song_restart` too). A stored position past the end of the order list (after orders were removed) restarts at 0, as playback does: the getters and `view()` report 0, and `get_restart_position(raw=True)` the stored value. XM's `get_song_info()` gains a `restart_position` key. Contributed in #123 by @dinsesh-builds.
- XM sample views from `iter_samples()` carry `instrument_idx` and `instrument_sample_idx`, the pair `get_sample()` takes; `sample_idx` is still the flattened index (#105). Other formats leave them `None`. Contributed in #127 by @dinsesh-builds.
- `get_sample_duration()` in XM, S3M (and STM, STX, 669) and IT, as in MOD (#135): how long a sample plays, in seconds, at a note, by default the note `get_sample_rate()` refers to (`C-5`; S3M `C-4`, STM and STX `C-2`). Rates are taken as OpenMPT plays them: a stored rate of 0 as 8363 Hz, and S3M and STX rates under 1024 Hz at 1024 Hz, IT rates under 256 Hz at 256 Hz; a negative rate raises `ValueError`. Other notes are scaled by equal temperament (OpenMPT's periods are within 0.3%; durations match openmpt123's renders), loops are not counted, and pending sample data is not decoded. `period=None` means the default note in every format, and a note outside the format's range raises `ValueError`. Players cap very high pitches, so extreme notes play longer than this. XM: `get_sample_duration(inst_idx, sample_idx, period='C-5')`. The issue's `sample_rate=` override is not included: `frames / rate` gives that.
- S3M (and STM, STX, 669) sample-bank helpers, as in MOD (#135): `copy_samples_from`, `keep_sample`, `validate_sample_loop`, `validate_samples` and `sanitize_samples`. They follow these formats' loop rules rather than MOD's: a loop is on when its length is above 0, the start an off loop keeps from the file is left alone, and Adlib instruments are skipped (and never taken as free slots). In S3M and STX, as OpenMPT plays them, a loop ending before frame 2 does not play, so validation refuses it and sanitizing turns it off, and a loop starting past the end plays the last frame, which sanitizing keeps as a 1-frame loop there; STM and 669 play the first and save the second as no loop. Sanitizing leaves how every sample plays unchanged. `copy_samples_from` copies nothing unless every source sample has data and there are enough free slots.

### Fixed

- MTM samples play `C-5` at 8363 Hz, as OpenMPT (and MultiTracker) plays them, not MOD's 8287 Hz: `get_sample_duration()` was 0.9% long, `load_sample()` and `replace_sample()` resampled WAVs to 8287 Hz (so they played 0.9% sharp), and `save_sample()` wrote WAVs at MOD's rate. `MTMSong.load_sample_from_raw()` now defaults to 8363 Hz too.
- MOD (and MTM, DIGI, OKT) `get_sample_duration()` and `save_sample()` accept `period=None` (`C-5`) and lower case, and refuse a note outside the format with a `ValueError` that is still a `KeyError`, as before.
- `S3MSong.copy_sample_from()` no longer overwrites an Adlib instrument when it looks for an empty slot.
- `S3MSong`, `STMSong` and `ITSong.save_sample()` write a sample whose stored rate is 0 at 8363 Hz, the rate it plays at, not 1 Hz.

### Changed

- MOD (and MTM, DIGI, OKT) resolve sample memory with the code XM, S3M and IT use (`InstrumentMemoryMixin`) instead of their own copy (#97). Resolved `get_note()`, `iter_cells()`, `iter_rows()` and `get_used_samples()` give the same results (checked on 816 files), with caches about 60 times smaller (they hold only cells whose sample differs from the stored one). `get_used_samples()` now scans the cells on every call, as in the other formats, so it also sees direct `pattern.data` edits: a first call is about 3 times faster (sequence scope), and repeated calls on an unchanged song are no longer free.
- The package's exports are explicit (#103): `nodmod/__init__.py` imports each public name and lists them in `__all__`, and the format modules import their siblings directly (`from .types import Sample`) rather than through the package, so the import order in `__init__.py` no longer matters (before, almost any reordering broke `import nodmod`). Every `nodmod.X` name is unchanged; `from nodmod import *` now gives the 50 public names only, no longer the submodules (`types`, `song`, `modsong`, ...), which shadowed modules such as the standard library's `types` in the importing file.

### Deprecated

- `XMSong.get_pattern_duration()`, which was never implemented and only raised `NotImplementedError`, now also issues a `DeprecationWarning` and will be removed in 2.0 (#108). The time an order position plays comes from `iter_playback_rows()`: `sum(r.end_sec - r.start_sec for r in song.iter_playback_rows() if r.sequence_idx == i)`, which the error message gives too (the warning is hidden by Python's default filters outside `__main__` and test runs).

## [1.1.5] - 2026-12-09

### Fixed

- `render()` no longer overwrites and deletes a module next to the WAV with the same name (#91): `song.render("music/song.wav")` saved its temporary module as `music/song.mod`, the most likely name of the song's own file, and deleted it afterwards. It now renders in a private temporary folder. `render(cleanup=False)` still keeps the module next to the WAV, and raises `FileExistsError` rather than overwrite a file there; an existing WAV is replaced only once the render succeeds.
- `XMSong.iter_samples()` no longer decodes every sample to report its length (#94): like the other formats, it reads the stored length, so a scan that only lists samples stays as fast as loading.
- `transpose_note` and `note_in_range` take notes from `C-0` to `B-9` in every format (#95): they stopped at octaves 1-8, so S3M and STX notes in octaves 0 and 9 raised `ValueError`. Integer bounds of `note_in_range` keep their meaning (`note_to_index` values), and `note_to_index` / `index_to_note` keep their 0-95 range.
- `load_song()` reads the file once (#92): format detection, the support check and the loader share the bytes, where it opened and read the whole file three times. Each format's own `load()` still reads the file itself.
- `S3MSample.dsk` holds the sample header's byte 29 as loaded (#134); it was always 0, while the byte itself was kept in a private attribute (it is saved as before, and `_reserved_byte` still reads and writes it).
- `XMSong.copy()` and `remove_instrument()` keep `n_instruments` equal to the number of instruments (#134).
- S3M tests that read files from a hard-coded Windows path use the repository's `music/` folder, so they run everywhere; the MOD sample API checks run under pytest (#134).

### Changed

- The effect helpers take `if_occupied` as a keyword-only argument of their own and return the channel the writer reports (#106). Before, the decorator stored the policy and the written channel on the song while a helper ran. Calls and results are unchanged; `if_occupied` now shows in each helper's signature (`help()`, IDEs), and helpers leave no state on the song.
- nodmod has no required dependencies (#96): `pydub` and `audioop-lts` are gone. MOD and XM `load_sample`, `save_sample` and MOD `load_sample_from_raw` read, convert, resample and write WAV files with the standard library, reproducing the `audioop` arithmetic pydub used, so samples and WAV files come out byte for byte as before. Tests compare with hashes made by pydub itself (and ffmpeg, which pydub used for the files its own parser could not read). WAV files that load the same as before: 8/16/24/32-bit PCM, any number of channels, extensible headers, 32-bit float (pydub needed ffmpeg for it; it is no longer needed), RF64, padded and unpadded odd-sized chunks, and fmt chunks after the data. Paths, `os.PathLike` and binary file objects are accepted as before. Differences:
  - 64-bit float WAVs load (pydub failed).
  - Extensible headers with float data load correctly; pydub read the float bits as integers.
  - Compressed encodings (A-law, ADPCM, ...), which pydub handed to ffmpeg, and 12/20-bit data, which pydub read as garbage, raise `ValueError`: convert them to PCM first. A file that is not a WAV raises `ValueError`.
  - Mixing 3 or more channels at full negative level no longer overflows (pydub raised `OverflowError`).
  - A trailing partial frame is dropped rather than raising, an empty 24-bit WAV loads as an empty sample, and `force_sample_rate` <= 0 raises `ValueError` (was `audioop.error`).

## [1.1.4] - 2026-12-09

### Fixed

- IT and XM files saved by OpenMPT keep the data it stores after the samples (#112): its instrument and song properties (`XTPM` / `STPM`, which hold the playback-compatibility settings), and in XM also the song message, MIDI configuration, pattern and channel names and plugin settings. nodmod used to drop them, so a re-saved file could play differently in OpenMPT (one IT file went from 30:03 to 19:09). The data is saved back as stored; if the instrument count changes, the per-instrument properties are dropped with a warning, and OpenMPT's channel count follows added or removed channels. Other data after an IT file's samples is reported in `load_warnings`. All 528 IT files of the test corpus keep their OpenMPT length and subsong count when re-saved. So do all 336 XM files.
- MTM, DIGI, OKT and STX files whose bytes 1080-1083 happen to read like a MOD tag (in a sample name, say) load as what they are (#114). The MOD tag used to be checked first, so such a file loaded as a `MODSong` full of garbage.
- XM, IT, MTM and DIGI samples whose stored length runs far past the end of a damaged file load only the data the file holds, as OpenMPT does (#113): a sample over 0x40000 frames is cut to the frames present (an IT-compressed one to 8 frames a byte), with a `load_warnings` entry. A 4-byte corruption could make nodmod allocate gigabytes, take minutes to load, and save a 4 GB file. Shorter samples still keep their length, the missing part silent, as in OpenMPT. No file of the test corpus is affected.
- Limits and derived fields are handled at the edit, not at `save()` (#115): STM samples over 65,535 frames and MOD samples over 131,070 bytes are refused by `set_sample_pcm`, `replace_sample` and `load_sample_from_raw` (the slot is left as it was); an S3M/STX sample's `flags` follow its loop when `set_sample_pcm`, `replace_sample` or `set_sample_loop` changes it; `load_sample` leaves `filename` empty in STM and 669, which cannot store it; a MOD's `format_tag` follows `add_channel` / `remove_channel`. So `diff` finds nothing after a save and reload.
- MOD cell sample numbers are read as OpenMPT reads them (#115): the first byte's top 3 bits, which only damaged files set, are ignored (with a `load_warnings` entry). Such files loaded sample numbers up to 255 and could not be saved.
- NumPy (#115): `set_sample_pcm` takes a list of NumPy `int8` scalars (it raised `OverflowError`); `to_numpy(dtype=...)` returns the float type asked for, and refuses an integer type with `normalized=True` (it ignored the dtype).
- `EnvelopePoint` has a `repr`, so diffs of envelopes are readable (#115).
- STM, STX and 669 channels can be muted (#116): `set_channel_enabled` keeps the mute in memory, as in MOD and MTM (the formats store none), and `render()` honours it. They raised `NotImplementedError`. OKT's `set_volume_slide` writes `V5x` / `V4x` (it raised `NotImplementedError`).
- MTM, DIGI and OKT take MOD's `save(validate_samples=...)` and `load(metadata_from_filename=...)` (#117). `save` silently ignored any keyword, `validate_samples` included, and now refuses unknown ones as the other formats do; `load` raised `TypeError`. OKT stores no title, so the file name gives only its artist.
- XM timing with an empty order list follows OpenMPT (#120): pattern 0 plays, as in FastTracker 2, unless the header shows a tracker that allows an empty song (OpenMPT, an FT2 clone, a newer ModPlug), when nothing plays. It always played pattern 0. The song and tracker name fields are saved as loaded while their text is unchanged, since OpenMPT reads their exact bytes to tell which tracker made a file.
- IT songs without instruments keep their `compatible_with` value when saved (#119); it was raised to 0x200 (needed only for instruments, which are written in the IT 2.x layout), so 8 such files of the test corpus showed a `diff` after a reload.

### Changed

- The opt-in corpus test (`NODMOD_CORPUS_DIR`) covers every format nodmod reads (#118): for each file, save and reload must leave `diff` empty, re-saving nodmod's output must give the same bytes, and with `openmpt123` installed the song length must match OpenMPT's (it compared IT lengths only). It passes on all 2,379 files of the test corpus (2 refused as unsupported are skipped).
- README (#119): note ranges and the note that plays a sample at its base rate for every format (STM and STX number octaves as Scream Tracker 2 stores them, so their `C-2` is OpenMPT's `C-5`); muting in every format; what the corpus checks cover.

## [1.1.3] - 2026-12-08

### Added

- S3M files with Adlib (OPL2 FM) instruments load and save (#78): the instrument's 12 OPL2 register bytes are `sample.opl_registers` (`sample.is_adlib` is True), kept as stored; volume, rate and name edit as for PCM samples. Such files used to be refused.
- Composer 669 and UNIS 669 (`.669`) modules (#57): `Composer669Song` loads, edits, saves and times them (`load_song` and `probe_file` detect them). It is an `S3MSong` with 669's limits (8 channels, 64 8-bit samples, 0-15 volumes, one-digit effects); each pattern's starting speed and break row are `set_pattern_speed` / `set_break_row`, and the timing places them in the pattern as OpenMPT does. Song lengths match OpenMPT's on 150 669 files.
- DigiBooster 1.x (`.digi`) modules (#87): `DIGISong` loads, edits, saves and times them (`load_song` and `probe_file` detect them). It is a `MODSong` with DigiBooster's layout (1-8 channels, 31 8-bit samples of up to 4 GB, packed or plain patterns); a pattern loop does not start while another channel's loop runs, as OpenMPT plays them. Song lengths match OpenMPT's on 149 DigiBooster files.
- Oktalyzer (`.okt`, `.okta`) modules (#55): `OKTSong` loads, edits, saves and times them (`load_song` and `probe_file` detect them). It is a `MODSong` with Oktalyzer's layout: 4 hardware channels that can each be split in two (`set_channel_split`), 36 samples with a channel type, patterns of 1-128 rows, base-32 effect letters (`S` speed, `P` position jump, `V` volume) and a fixed tempo. Song lengths match OpenMPT's on 150 Oktalyzer files.
- Scream Tracker Music Interface Kit (`.stx`, often named `.stm`) modules (#88): `STXSong` loads, edits, saves and times them (`load_song` and `probe_file` detect them by content). It is an `STMSong` in S3M's file layout; unchanged patterns and sample headers save back as stored. Song lengths match OpenMPT's on the 10 STX files of the test corpus, which nodmod refused before.
- MTM files with 16-bit samples, more than 31 samples (cells name 1-63) or patterns of other than 64 rows load and save (#89). `MTMSong.rows_per_pattern` / `set_rows_per_pattern(n)` give every pattern 1-64 rows, and `set_sample_pcm` takes 16-bit data.

### Fixed

- S3M, IT and STM timing (#90): a `Bxx` that jumps past the order list's end marker (`---`, STM `99`) plays the orders stored there, as OpenMPT does, instead of restarting the song. Their rows report `sequence_idx=None` in `iter_playback_rows()`, since they are not in `pattern_seq`. The song still ends at an end marker reached in order, and a jump onto one restarts it.

## [1.1.2] - 2026-12-08

### Added

- NumPy support for sample data (optional: `pip install nodmod[numpy]`): `sample.to_numpy(normalized=True, dtype=None, right=False)` and `nodmod.pcm.pcm_to_numpy`; `set_sample_pcm`, `as_pcm` and `floats_to_pcm` take NumPy arrays and convert them without a Python loop, with the same rounding as plain floats (`int8` / `int16` arrays are integer samples, float arrays normalized ones).

- `song.scale_tempo(factor)`: the whole song `factor` times as fast (starting tempo and every tempo command; S3M/IT tempo slides). `song.scale_volume(factor, sample= | instrument= | channel=)`: one sample, instrument or channel louder or quieter (MOD/XM/S3M: default volumes, set-volume values in the volume column and `Cxx`, and volume slides, following which sample each cell plays; IT: sample, instrument or channel volume and `Mxx` / `Nxy`). Both return notes on what did not scale exactly.

- Scream Tracker 2 (`.stm`) modules: `STMSong` loads, edits, saves and times them (`load_song` and `probe_file` detect them). It is an `S3MSong` with STM's limits (4 channels, 31 8-bit samples, 64 patterns); `Axy` sets the speed and Scream Tracker 2's tick length (`nodmod.playback.st2_tempo`), and `Bxx` waits for the end of the pattern, as OpenMPT plays them. Song lengths match OpenMPT's on 231 STM files.
- MultiTracker (`.mtm`) modules: `MTMSong` loads, edits, saves and times them (`load_song` and `probe_file` detect them). It is a `MODSong` with MTM's layout (1-32 channels, per-channel panning, song message); saving stores each distinct track once. The timing ignores the commands MultiTracker does not play (`8xx`, `E6x` loops, ...) and follows its speed/tempo rule (speed commands set tempo 125, tempo commands speed 6) when OpenMPT does. Song lengths match OpenMPT's on 206 MTM files.

### Changed

- Scanning is faster again (#82), with identical results on the whole test corpus (every cell field, samples, saved bytes, played rows and timing, used samples and instruments): median load + `get_song_duration()` + `get_used_samples()` per file went from 8.8 to 6.8 ms (MOD), 10.7 to 6.3 ms (XM), 13.7 to 7.2 ms (S3M) and 13.9 to 6.9 ms (IT) on one core. XM, S3M and IT patterns keep only their stored cells until `pattern.data` is first used, and the playback simulation no longer rebuilds per-row tempo lists or scans loop counters on every row. Code that reads every cell pays about what it did before.
- NumPy arrays of other integer types (`int32`, `uint8`, ...) given as sample data are refused with a message (cast to `int8` / `int16`, or to floats); in 1.1.1 they were read as normalized floats.

## [1.1.1] - 2026-12-07

### Added

- `song.diff(other)` lists what differs between two songs of the same format: song fields, pattern shapes and cells, instrument fields (envelopes included) and samples (sample data: the first differing frame). Each difference is a `SongDifference(section, index, field, a, b)`; `max_differences=1` answers "do they differ?" quickly, `waveforms=False` skips sample data. File-layout details are not compared.
- MOD and XM `set_channel_enabled(channel, enabled)` / `is_channel_enabled(channel)`, as IT and S3M have: a mute kept in memory (the formats cannot store one) that `render()` honours; saving, timing and analysis still see every note. `mute_channel` (deprecated) now points to it.
- Effect helpers take `if_occupied='replace' | 'raise' | 'volume_column' | 'free_channel'` for cells that already hold an effect: refuse, move the effect to the volume column when it has an exact equivalent (XM, IT), or move a global effect (speed, tempo, jumps, global volume) to the nearest channel with a free effect column. Helpers now return the channel written to (`None` for the volume column); they used to return `None`.
- `get_sample_pcm(...)` / `set_sample_pcm(...)` in every format (XM: `(instrument, sample, ...)`), without NumPy: integer data (`array('b')` / `array('h')`), raw little-endian bytes, or floats in `[-1.0, 1.0]` with one documented rule (divide or multiply by 128 / 32768, round halves up, clip), exact both ways. `set_sample_pcm` keeps the sample's name, volume, tuning and loop (cut to the new length). The conversions are in `nodmod.pcm` (`pcm_to_floats`, `floats_to_pcm`, `as_pcm`). The older `load_sample_from_raw` and `get/set_sample_pcm_i8` are unchanged.
- `benchmarks/scan.py`: how fast nodmod scans a folder of modules (load, length, used samples; median CPU time per file and format), with `--profile FORMAT`.

### Changed

- Scanning is 1.5 to 4 times faster, with identical results on the whole test corpus (cells, samples, saved bytes, played rows and timing, used samples and instruments): median load + `get_song_duration()` + `get_used_samples()` per file went from 13 to 9 ms (MOD), 27 to 11.5 ms (XM), 33 to 17 ms (S3M) and 59 to 15 ms (IT).
  - Sample data from XM files and compressed IT samples is decoded when first read (`Sample.waveform` is now a property; lengths, `view()` and used-sample queries do not decode). Songs still copy, pickle, compare and save as before.
  - The IT decompressor reads 32-bit words instead of one bit at a time; S3M unsigned samples convert at C speed (load and save); S3M patterns no longer copy the rest of the file each.
  - Used-sample and used-instrument queries (XM, S3M, IT) walk the pattern columns once instead of resolving every cell into a note object.
  - The playback simulation parses each distinct effect once, skips empty cells and effects that do not affect timing, and no longer rebuilds its loop state on every row.

## [1.1.0] - 2026-12-07

### Added

- XM `set_sample_rate(instrument, sample, hz)` / `get_sample_rate(...)`: tune a sample by the rate at which `C-5` plays it (nodmod sets the relative note and finetune); IT `get_sample_rate(sample)`.
- MOD `set_default_speed` / `set_default_tempo` (write or update the `Fxx` on the first row; MOD files store no starting speed or tempo) and `default_speed` / `default_tempo`, as XM, S3M and IT have.
- XM songs with up to 127 channels (`XMSong.MAX_CHANNELS`), as OpenMPT writes them; saving more than 32 warns that FastTracker 2 plays only 32.
- `song.view()` gives the same fields for every format: `default_speed`, `default_tempo`, `restart_position`, `tracker` (the program that wrote the file), `n_samples`, `n_instruments`, `n_used_samples`, `n_used_instruments`.
- `iter_playback_rows(include_cells=True)`: each played row carries its cells, in the order they are heard (loops and jumps included); cells without a sample or instrument number report the one their channel last used in played order (`resolved=False` for the stored numbers).
- `song.transpose(semitones, *, sequence_idx=None, channels=None, rows=None, instruments=None, out_of_range='raise')`: moves notes, each stored pattern once, keeping effects and note off / cut / fade; notes leaving the format's range raise (before anything changes), clamp or are skipped.
- S3M gets the editing calls the other formats have: `load_sample` / `save_sample` (WAV), `load_sample_from_raw`, `remove_sample`, `set_sample_name`, `set_sample_volume`, `set_sample_loop`, `set_sample_rate` / `get_sample_rate`, `set_default_speed`, `set_default_tempo` and `set_default_channel_panning` (0-64, as in IT).
- `replace_sample(idx, wav_or_sample, *, keep_loop=True, keep_tuning=False)` (XM: `replace_sample(instrument_idx, sample_idx, ...)`): new audio in an existing sample, keeping its slot, name, volume and the notes and instruments that play it.
- `remove_unused_patterns()`, `remove_unused_instruments()` (XM, IT) and `remove_unused_samples()`: remove what the song does not use and renumber the rest and every reference to it; each returns the old-to-new mapping.
- `set_volume_column(seq, channel, row, command, value)` writes named volume-column commands (`'vibrato_depth'`, `'panning'`, `'volume_slide_up'`, ...; see `Song.VOLUME_COLUMN_COMMANDS`) in XM and IT without touching the effect column.
- `decode_effect` (and `iter_effects()`, and the new `song.decode_effect(text)`) also says what an effect does: `name` (as in `EFFECT_CODES`, e.g. `'vibrato'`; MOD/XM `Fxx` is `'speed'` or `'tempo'` by value, S3M/IT `DxF` / `DFy` fine slides, `S9x` surround or reverb) and `value`, with `format_named_effect(fmt, name, value)` writing the same text. Commands no helper writes have names too (`amiga_filter`, `coarse_panning`, `tempo_slide_up` / `_down`, ...).
- Multi-channel MODs: files tagged `xCHN`, `xxCH`, `xxCN`, `TDZx`, `FLT8` (StarTrekker's split patterns), `OKTA`, `OCTA`, `CD61`, `CD81`, `M&K!` and `N.T.` load and save back with their tag; `MODSong.n_channels` is 1-32, and `add_channel` / `remove_channel` / `set_n_channels` change it. `probe_file` reports the channel count. Song lengths match OpenMPT's on the 15 multi-channel MODs of the test corpus.
- 15-sample Soundtracker MODs: recognized by OpenMPT's header and pattern checks (also by `probe_file`, and for files without an extension), with the Soundtracker version guessed as OpenMPT does (`MODSong.soundtracker_version`, also `view().tracker`). Timing follows each version's effect meanings and the header's CIA tempo (`soundtracker_tempo`). Saving writes the 15-sample layout back (loop starts in bytes, orders past the song length kept); `convert_to_31_samples()` turns one into an `M.K.` module that plays the same. New module `nodmod.soundtracker` holds the heuristics.

### Changed

- XM files load about twice as fast (a 17 MB file in 0.26 s): sample deltas are decoded without a Python loop per sample value, pattern cells are unpacked without a call per byte, and patterns are no longer filled twice. `Pattern(n_rows, n_channels, note_class)` takes the class of its empty cells.

### Fixed

- MOD timing follows the tracker's rules, as OpenMPT does: NoiseTracker (`N.T.`, `M&K!`, `FEST`) and StarTrekker (`FLT4`/`FLT8`/`EXO4`/`EXO8`) modules play every `Fxx` as a speed, StarTrekker ignores `Exy` and caps the speed at 31, and NoiseTracker modules (including `M.K.` files that only use NoiseTracker's commands) break to row 0 on every `Dxx`.

- XM: a volume-column panning of 64 (`p64`) was saved as a panning slide; it is now saved as the rightmost position (`p60`).

## [1.0.9] - 2026-12-07

### Added

- IT editing API on `ITSong`: channels (`add_channel`, `remove_channel`, `clear_channel`, `set_channel_enabled`, `set_default_channel_panning`, `set_default_channel_volume`, `set_channel_name`), patterns (`resize_pattern`, `clear_pattern`), song settings (`set_default_speed`, `set_default_tempo`, `set_linear_slides`, `set_instrument_mode`), samples (`load_sample` / `save_sample` for WAV files with stereo and sample rate, `load_sample_from_raw`, `new_sample`, `duplicate_sample`, `copy_sample_from`, loops, sustain loops, volume, panning, C-5 rate, auto-vibrato) and instruments (`new_instrument`, `duplicate_instrument`, `copy_instrument_from`, keyboard maps, volume / panning / pitch envelopes, new note action, fadeout, filter, random variation).
- Named effect helpers on every song (`set_vibrato`, `set_volume_slide`, `set_portamento`, `set_reverb`, `set_surround`, `set_filter_cutoff`, `set_new_note_action`, `set_channel_volume`, `set_panbrello`, ...) that write the right command for the song's format, check their arguments, and raise `NotImplementedError` when the format lacks the effect. `nodmod.effects.EFFECT_CODES` and `format_named_effect()` expose the per-format command table.
- S3M and IT `get_bpm()` / `get_ticks_per_row()` read `Txx` / `Axx`.
- `clear_channel_notes(channel)` on every format: removes a channel's notes and channel effects, keeping global effects (speed, tempo, jumps, breaks, loops, delays, global volume) so the timing does not change. S3M gets `set_channel_enabled` / `is_channel_enabled` (IT gets `is_channel_enabled`) for a reversible mute.
- `set_speed` / `set_tempo` as the names of the speed and tempo helpers (`set_ticks_per_row` / `set_bpm` remain as aliases); `default_speed` / `default_tempo` properties on IT and S3M (XM's names).
- Every effect helper's `help()` describes its arguments; README sections "Indices and coordinates" (octave numbers and sample tuning per format, direct `pattern.data` edits, what the iterators visit) and "Playback Timing"; docstrings for the XM instrument and sample setters.
- `decode_effect(effect, fmt)` decodes an effect of any format (command, argument, nibbles, extended sub-command); `is_speed_effect` / `is_tempo_effect` take a `fmt` argument, and every song has `is_speed_effect(effect)` / `is_tempo_effect(effect)` for its own format.

### Changed

- The effect helpers' first parameter is now called `sequence_idx` (it is an order-list position, as in `set_note`); `pattern=` still works with a `DeprecationWarning`.
- `mute_channel` is deprecated (it deletes notes): use `clear_channel_notes`, or `set_channel_enabled` for a reversible mute on IT and S3M.
- `set_note` without an `effect` now keeps the cell's effect (it used to keep only some effects, differently per format); `effect=''` clears channel effects and keeps global ones.
- One rule per format decides which effects are global (`Song.GLOBAL_EFFECTS`): MOD/XM no longer treat `Cxx` and every `Exx` as global, S3M keeps `SBx`/`SEx`/`Vxx`, IT keeps `S6x`/`Vxx`/`Wxx`. The effect helpers refuse to replace a global effect with a different command (`ValueError`) instead of silently changing the song.
- XM `set_volume` writes the volume column, as in IT and S3M, leaving the effect column free (MOD still writes `Cxx`).
- IT instrument mode creates one instrument per sample only when note cells reference samples (a fresh song gets exactly the instruments you add).
- `load()`, `save()`, `save_ascii()` and `render()` no longer print unless `verbose=True`.
- Loaded songs and `artist_songname_from_filename` leave `artist` empty when the file or filename has none, instead of `'Unknown Artist'`.
- Names with characters outside Latin-1 are saved with `?` in every format, with a `UserWarning` (XM raised `UnicodeEncodeError`; MOD wrote UTF-8, which other trackers show garbled). MOD names load as 8-bit text (Latin-1), as in the other formats, so any name saves back byte for byte.
- `swap_channels` also swaps the channels' settings in S3M and IT (panning, volume, name, enabled flag), and checks both indices before changing anything.
- `set_note` and `set_effect` check what they write and raise `ValueError` for a note, effect or sample/instrument number the format cannot store (e.g. `'ZZZ'`, `'F0'`, `'H-5'`, sample 32 in MOD); notes and effects are stored in upper case. Before, such cells were accepted and failed at `save()`, or were saved as something else. `save()` errors for cells edited directly through `pattern.data` now name the pattern, row and channel.

### Fixed

- MOD, XM and S3M playback timing (`timestamp`, `iter_playback_rows`, `get_song_duration`) now follows the same rules as OpenMPT, through one engine shared with IT (`nodmod.playback`). Song lengths now match OpenMPT's on every MOD/XM/S3M file tested, up from 14 mismatches. Fixed along the way:
  - a jump back to rows already played ends the song (MOD used to stop, S3M played a self-jump 6 times);
  - a jump past the order list continues at the restart position;
  - `Bxx` to the right of `Dxx` goes to row 0;
  - a break past the last row goes to row 0 of the next pattern (`D70` gave a length of 0);
  - `Dxx` works in single-order songs;
  - S3M: `SBx` pattern loops (one loop for all channels, reset at each new pattern), `Bxx` counting `+++` entries, the leftmost non-zero `SEx` winning, breaks past row 63 being ignored, and effects on disabled channels being ignored (as in Scream Tracker 3);
  - XM: FT2's `E60` quirk (after a loop, the next pattern starts at the loop row), a loop overriding a `Dxx` to its left, the restart position, and orders naming missing patterns being skipped;
  - MOD: a break on a row with `EEx` skips its target row, a loop after a row delay skips its first row, the restart position, and OpenMPT's VBlank-timing detection for old Amiga modules.
- S3M: orders naming patterns the file does not store are skipped when playing and are not saved as empty patterns (re-saving used to make such songs longer); patterns are read until row 64 regardless of the packed-length field, which some trackers write wrong (ModPlug Tracker files lost the last cell).
- XM: damaged files no longer crash the loader with `IndexError`. A file cut short loads what it has (missing patterns and instruments are empty, missing sample data is silent) and lists what is missing in the new `XMSong.load_warnings`; a damaged header raises a clear `NotImplementedError`. Pattern headers longer than 9 bytes and patterns with a row count of 0 (64 rows) load as in FT2 and OpenMPT. XM sample data also loads faster.
- XM: effect types 16-35 (`G`-`Z`) load and save as their letters, and later types keep their value. Types FT2 does not use (`I`, `J`, `M`, `N`, `O`, `Q`, `S`, `U`, `V`, `W`, `Y`, `Z`) used to fail at save or be saved as arpeggio (`0xx`).
- S3M: command bytes past `Z` load, play as OpenMPT plays them and save unchanged, as in IT. Note bytes with a semitone past `B` (written by some trackers) load as OpenMPT reads them instead of failing.
- MOD: files with data after the last sample, or patterns listed only past the song length, load as in OpenMPT instead of failing with "Unexpected extra patterns"; a file cut short loads with silent padding and lists what is missing in the new `MODSong.load_warnings`. Periods not in the note table load as the nearest note instead of failing.
- WAV import keeps the original pitch in every format (the note `C-5` plays the sample at the WAV's rate, as in IT): MOD `load_sample` resamples to the C-5 rate (`NTSC_SR`), XM `load_sample` sets the relative note and finetune from the rate, and XM `save_sample` writes the sample's own rate instead of 8363 Hz. XM no longer corrupts 24- and 32-bit WAVs (they become 16-bit). A WAV too long for a MOD sample fails at `load_sample` instead of at `save()`, and `save()` names an over-long sample instead of failing with `OverflowError`; saving no longer pads odd-length samples inside the song.
- S3M/IT: editing the order list (`add_to_sequence`, `remove_pattern`, `set_sequence`, ...) no longer drops the `+++` entries, which shifted the targets of `Bxx` jumps, or the orders after the first `---` (IT subsongs).
- `copy_pattern_from` refuses a song of another format (`TypeError`) and fits the pattern to this song's channel count (empty channels are added or dropped; a `ValueError` if notes would be lost). It used to copy foreign cells and channel counts that failed at `save()` or broke playback.
- `iter_effects(decoded=True)` decodes effects for the song's format: S3M/IT commands past `F` and XM's `G`-`Z` were reported with empty fields, and S3M/IT `Sxy` / XM `Xxy` were not marked as extended.
- Clearer errors: reading an order that names a missing pattern; IT `add_pattern` past pattern 253 (it used to fail only at `save()`); `set_filter_cutoff` on MOD/XM/S3M (named the internal "midi macro" effect); `copy_instrument_from` / `copy_sample_from` with a song of another format (`AttributeError`s); saving a MOD with no orders (`OverflowError`); `sustain=True` in envelope setters (meant point 1). `detect_format` / `load_song` no longer report any file of 1084 bytes or more as a MOD with an unsupported tag.
- Effect helpers wrote MOD/XM commands into S3M and IT songs (e.g. `set_volume_slide` wrote `Axx`, which is "set speed" in S3M/IT); IT `set_bpm` / `set_ticks_per_row` wrote `Fxx`.
- IT timing ignores cells whose instrument maps the note to no sample, effects included, as Impulse Tracker and OpenMPT do; command bytes past `Z` are read as OpenMPT reads them, and saved unchanged instead of failing or turning into letter commands.
- IT songs keep empty trailing channels when saved; playback rows report the tempo a `Txx` row plays at; used-sample and used-instrument scans leave out numbers that are not stored; `transpose_note` covers IT's C-0 to B-9; empty samples keep their stereo flag.
- IT sample headers claiming more than OpenMPT's maximum length are cut to it (a damaged 1 KB file could use gigabytes of memory).
- XM files keep the padding of their song and tracker names: zero-padded names (e.g. Skale Tracker files) were re-padded with spaces, which changes how OpenMPT plays them.
- S3M/IT `set_fine_volume_slide` rejected values that S3M/IT cannot express (`0` wrote `D0F`, a normal slide down; `-15` wrote `DFF`, a fine slide up).
- `import nodmod` no longer exports the standard-library modules used internally.

## [1.0.8] - 2026-12-07

### Added

- IT (Impulse Tracker) loading and saving: `ITSong`, with `ITNote`, `ITSample`, `ITInstrument`, and `ITEnvelope`. Covers the header, order list, song message, edit history, MIDI configuration, pattern and channel names, IT 2.x and IT 1.x instruments, IT 2.14/2.15 compressed and stereo samples (saved uncompressed), and patterns with variable row counts. `load_song()` and `probe_file()` detect IT files. Read APIs, instrument memory (note cut and fade never take the latched instrument), and used-resource scans work.
- IT playback timing: `timestamp()`, `iter_playback_rows()`, `get_song_duration()`, `get_effective_row_count()` and reachable-scope scans, following Impulse Tracker's rules as OpenMPT implements them (speed, tempo and tempo slides, jumps, breaks, row and tick delays, per-channel pattern loops). Song lengths match `openmpt123` on 89 real IT files and on edge-case tests; tempo slides are timed tick by tick, matching the rendered audio.
- The local corpus test (`NODMOD_CORPUS_DIR`) loads and round-trips `.it` files (re-saving nodmod's own output must give identical bytes), checks playback timing and the read APIs for every format, and compares IT song lengths with `openmpt123` when it is installed.

### Fixed

- `to_ascii()` no longer raises `IndexError` on songs whose order list refers to a pattern that is not stored; such entries are skipped, as in `iter_cells()` and `iter_rows()` (seen in real XMs, see #47).

## [1.0.7] - 2026-12-07

### Changed

- S3M: `timestamp()` now reports cumulative **row-end** times, like MOD and XM (it used to report row-start times). Code that read S3M timestamps as row starts should use `iter_playback_rows()` (`start_sec` / `end_sec`) or subtract the row duration.
- XM and S3M read APIs now resolve channel instrument memory by default, like MOD sample memory: `get_note()`, `get_note_rc()`, `iter_cells()`, `iter_rows()` (sequence and reachable), `get_used_samples()` and XM `get_used_instruments()` report the instrument a note cell without one actually plays with (the last instrument latched on its channel). Each takes `resolved=False` for the previous raw behavior. `get_note()` returns a detached copy when the resolved instrument differs from the stored one; use the setters or the new `get_note_raw()` to edit cells (#19, #20).

### Added

- `XMSong.get_note_raw()` and `S3MSong.get_note_raw()` return the stored cell exactly as in the file.
- `Song.invalidate_caches()` refreshes resolved views (MOD sample memory, XM/S3M instrument memory) after editing `pattern.data` directly; nodmod's own mutators already do this.
- Opt-in local corpus tests (`tests/test_local_corpus.py`): set `NODMOD_CORPUS_DIR` to a folder of real `.mod`/`.xm`/`.s3m` files to check that playback simulation terminates, durations are consistent, and save/reload preserves the music. Skipped by default.

### Fixed


- S3M: `get_song_duration()` and `get_song_info()["duration_seconds"]` were one row short (including any `SEx` delay on that row) because of the row-start convention; they now match MOD/XM and the last `iter_playback_rows()` `end_sec` (#39).

## [1.0.6] - 2026-12-07

### Fixed


- S3M: `timestamp()`, `iter_playback_rows()`, `get_song_duration()` and `get_song_info()` no longer hang on songs whose order list loops back to an earlier position (`Bxx` with a target below the current order). A backward jump now ends playback simulation, matching MOD and XM, so looping songs report a single pass. Self-jump repetition limits are unchanged. Reported in #36 by @petrisi.
- S3M: modules with a non-standard DOS EOF marker at header byte 28 (e.g. `0x00` instead of `0x1A`) now load; the `SCRM` magic and type byte still identify the format. The original byte is preserved on save, and `probe_file()` reports it as a warning instead of an error. Example: "Starshine" by Purple Motion (ModArchive #60693).
- XM: effects with a zero parameter stored in packed cells without the parameter byte (written by FastTracker 2 and by nodmod itself) now load as their canonical 3-character text, e.g. `C00` instead of `C`. Previously these effects changed text across a save/reload; playback timing was unaffected.

## [1.0.5] - 2026-04-11

### API Stability

All public APIs in this release are considered stable.

### Added

- Added Python compatibility guardrail tests ensuring `import nodmod` does not require `pydub` at module import time and that WAV APIs fail with clear scoped messages when optional dependencies are missing.
- Added fixture-hash WAV stability tests (`tests/test_wav_fixture_hashes.py`) asserting deterministic sample load/save behavior for MOD/XM on a canonical WAV fixture.

### Changed

- Expanded declared and tested Python support to `3.10` through `3.14`.
- Added conditional runtime dependency `audioop-lts` for Python `>=3.13`.
- Moved `pydub` imports from module import-time to WAV-only code paths in `modsong` and `xmsong` to avoid import-time failures on Python versions where `audioop` is absent.
- Updated CI test matrix to run on Python `3.10`, `3.11`, `3.12`, `3.13`, and `3.14`.

### Documentation

- Updated release metadata references in README and project version fields for `v1.0.5`.

## [1.0.4] - 2026-04-08

### Changed

- Updated package/runtime metadata to `v1.0.4`.
- Clarified current tested Python support as 3.11 and 3.12 in README.
- Restricted package install metadata to Python `>=3.11,<3.13` to match current validated support.
- Updated CI to test both Python 3.11 and 3.12.
- Set the publish workflow to use a dedicated `pypi` GitHub Actions environment for Trusted Publishing.

## [1.0.3] - 2026-04-06

### API Stability

All public APIs in this release are considered stable.

### Added

- Added MOD regression coverage for fixed four-channel reporting, unreferenced-pattern save behavior, and decoded note helper values.
- Added XM regressions for explicit `get_pattern_duration(...)` failure mode and header instrument-count serialization from live instruments.
- Added filename parsing coverage for multi-dash names (`artist - song - extra.ext`) to preserve full song titles.

### Changed

- MOD channel reporting is now invariant at four channels (`MODSong.n_channels`) even when no patterns are present.
- XM set-volume byte encoding now uses a contiguous, clamped `0x10..0x50` mapping for values `0..64`.
- XM save now serializes instrument count from the live `instruments` list.
- MOD now relies on the shared base-class ASCII save path (`Song.save_ascii(...)`) instead of a duplicated override.
- Repository ignore rules now include local `plans/` workspace artifacts.

### Fixed


- `artist_songname_from_filename(...)` now splits on the first separator only, preserving titles containing additional ` - ` substrings.
- S3M timestamp tuples now preserve effective row speed/BPM values by removing a dead overwrite.
- `XMSong.get_pattern_duration(...)` now raises `NotImplementedError` explicitly instead of returning `None`.

### Testing

- Sample waveform comparisons in MOD/XM/S3M round-trip helpers now assert full waveform equality rather than head/tail signatures.

### Documentation

- Clarified timing API semantics across Song/MOD/XM/S3M (`timestamp` and `iter_playback_rows`), including current format-specific behavior and reserved playback parameters.
- Added inline MOD timing/effect notes for PAL/NTSC constants and Dxx decimal-BCD row-break decoding.

## [1.0.2] - 2026-04-05

### API Stability

All public APIs in this release are considered stable.

### Added

- Added explicit raw MOD note access via `get_note_raw(...)`, plus `resolved` flags on MOD traversal/resource helpers where applicable.
- Added loop-safety APIs for MOD sample workflows: `Sample.validate_loop`, `Sample.sanitize_loop`, `MODSong.validate_samples`, `MODSong.sanitize_samples`, plus strict save gate `MODSong.save(..., validate_samples=True)`.
- Added Ruff lint configuration and CI lint workflow.

### Changed

- MOD read APIs now expose effective sample-memory semantics by default (`get_note`, `iter_cells`, `iter_rows`, `get_used_samples`): note rows with raw sample `00` inherit the last latched sample on that channel.
- `MODSong.load(...)` now reads `songname` from the MOD header by default; filename-derived metadata is now opt-in via `metadata_from_filename=True`.

### Performance

- MOD effective-sample resolution now uses mutation-versioned lazy caches: rebuild on first read after mutation, then O(1) lookups until the next mutation.

### Testing

- Added explicit MOD tests for sample-only latch semantics (sample-without-note updates channel memory; latch survives empty rows and pattern boundaries).
- Added dedicated tests for loop metadata validation/sanitization and strict save-time loop validation.

### Documentation

- README updated for `v1.0.2`, including release highlights and API stability link.

## [1.0.1] - 2026-04-04

### API Stability

All public APIs in this release are considered stable.

### Added

- Loader convenience API: `load_song(...)` with automatic MOD/XM/S3M dispatch.
- Motif-analysis traversal APIs: `RowView`/`iter_rows(...)`, `EffectView`/`iter_effects(...)`, and playback timeline `iter_playback_rows(...)`.
- Reachability-aware resource scans for used samples and XM instruments (`scope=sequence|reachable`, `order=first_use|sorted`).
- Extended `CellView` parity fields for XM/S3M volume-column and S3M volume semantics.

### Fixed


- Base traversal APIs now skip invalid sequence pattern indices instead of failing on malformed `pattern_seq` entries.
- XM sample I/O test now uses temporary paths and no longer assumes a pre-existing `dev/` directory in CI.

### Testing

- Added fixture-based equivalence tests that compare convenience APIs against manual workflows on the canonical MOD/XM/S3M songs in `music/`.

### Documentation

- README expanded with release highlights and usage examples for motif-analysis traversal and reachability helpers.

## [1.0.0] - 2026-04-03

### API Stability

All public APIs in this release are considered stable.

### Added

- MOD restart-position metadata support with normalized/raw accessors and round-trip persistence.
- In-memory ASCII dumps via `to_ascii(...)` and `save_ascii(...)` delegation.
- Direct MOD PCM i8 sample helpers for byte-exact import/export and explicit loop-byte setters.
- MOD effect codec helpers in `nodmod.effects` (`decode_mod_effect`, `encode_mod_effect`, nibble helpers).
- Canonical row/channel note and effect wrappers (`*_rc`) while preserving legacy method signatures.
- Immutable traversal/snapshot APIs in `nodmod.views` (`SongView`, `CellView`, `SampleView`, iterators).
- Lightweight probing APIs in `nodmod.probe` (`detect_format`, `probe_file`, structured `ProbeResult`).

### Documentation

- README updated with examples for all new API families introduced for 1.0.0.
