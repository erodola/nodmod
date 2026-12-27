# Usage guide

How nodmod addresses patterns, cells, samples and instruments, and how it reads and writes files. The [API reference](api/index.rst) lists every call; [Supported formats](formats.md) has each format's details.

## Loading and saving

`load_song` detects the format from the file's content and returns the matching song class (`MODSong`, `XMSong`, ..., all subclasses of `Song`); every format's class can also load and save on its own (`ITSong().load(path)`), or start an empty song (`S3MSong()`).

```python
from nodmod import load_song, probe_file

song = load_song("music/catch_22.xm")
print(type(song).__name__, song.songname)

info = probe_file("music/spice_it_up.mod")      # format, support and metadata, without loading the song
print(info.detected_format, info.supported, info.metadata)

song.save("music/copy.xm")
```

### In memory

`load_song`, every format's `load()`, `probe_file` and `detect_format` take a readable binary file object (an open file, `io.BytesIO`, a `zipfile` member, an HTTP body) besides a path; `save()` takes a writable one. For bytes, use `load_song_from_bytes`, `probe_bytes`, `detect_format_from_bytes` and `Song.to_bytes()`:

```python
import io
import zipfile
from nodmod import load_song, load_song_from_bytes, probe_bytes

buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w") as zf:
    zf.write("music/catch_22.xm", "song.xm")

with zipfile.ZipFile(buffer) as zf, zf.open("song.xm") as member:
    song = load_song(member)              # also Song.load, probe_file and detect_format

data = song.to_bytes()                    # the bytes save() writes
song.save(io.BytesIO())                   # save() writes to any binary file object, left open
again = load_song_from_bytes(data)
print(probe_bytes(data).detected_format)  # 'xm'
```

- A file object is read from its current position to the end (seeking is not needed); `probe_file` and `detect_format` put a seekable one back where it was (one that says it can seek but then fails, such as a `gzip` file reading a pipe, is left where the read left it). They read one that cannot seek (a pipe) only as far as they need (`detect_format`: its first 64 KiB, or to its end without keeping it for an IT file with an MPTM version, compressed or not; a zip archive is read to its end, its directory being there), and leave it there, as they do one that says it can seek but cannot go back to the module's start (one that seeks to its end and only then fails to come back raises `OSError`); an object of one's own whose `read()` takes no size is read to its end. `save()` writes at the object's current position and leaves it open. `save_ascii()` takes a path only.
- File objects must be binary: a text stream (`open(path)` without `'b'`, `io.StringIO`) raises `TypeError`. A path is a `str`, `bytes` or `os.PathLike`; a file descriptor number raises `TypeError`.
- A keyword-only `filename=` names a file object or bytes: only its extension matters for telling formats apart (the untagged 15-sample Soundtracker MODs are recognized by their name), and it feeds `metadata_from_filename` and messages. By default a file object's `name` is used.
- A `bytes` argument to `load_song` or `probe_file` is still a path; `ProbeResult.path` is a file object's or bytes' name, or `''`.

### Compressed modules

`load_song`, `load_song_from_bytes`, `probe_file`, `probe_bytes`, `detect_format` and `detect_format_from_bytes` unwrap a module stored in a compressed container. They use the standard library only:

| Container | Told by its first bytes | Usual names |
|---|---|---|
| gzip | `1F 8B 08` | `.gz`, `.mdz`, `.xmz`, `.s3z`, `.itz` |
| bzip2 | `BZh` | `.bz2` |
| xz | `FD 37 7A 58 5A 00` | `.xz` |
| zip | `PK 03 04` | `.zip` |

```python
from nodmod import load_song, probe_file

song = load_song("songs/tune.mdz")                 # a gzip-compressed .mod
info = probe_file("songs/pack.zip")
print(info.detected_format, info.container)        # 'xm' 'zip'
raw = probe_file("songs/tune.mdz", decompress=False)   # the bytes as they are: no module
```

- Containers are told by their content, not their name, so bytes and file objects (seekable or not) work as paths do. `probe_file` and `detect_format` put a seekable file object back where it was.
- The module goes by the container's name without its extension, for the formats told by their name (untagged 15-sample Soundtracker MODs): `song.mod.gz`, `song.mod.bz2` and `song.mod.xz` hold `song.mod`; `.mdz`, `.xmz`, `.s3z` and `.itz` files hold `.mod`, `.xm`, `.s3m` and `.it` modules. In a zip archive, the module goes by its member's name.
- A ZIP archive must hold one module. Folders and system metadata are excluded first, even `__MACOSX/theme.mod` and `._theme.mod`. Ordinary module names such as `readme_theme.mod` remain eligible. The reader also ignores text, readme files, images, icons and programs. With no candidate or several candidates, `load_song` raises `ValueError`. To pick one member, open it with `zipfile` and pass it on.
- One layer is unwrapped: a container inside a container is not a module.
- `max_uncompressed_size` (keyword-only, default 64 MiB, a positive int) is the most bytes a container may decompress to. Decompression is incremental and stops one byte past it, with `ValueError`, whatever the container's headers declare, so a small file inflating to gigabytes is refused at a bounded memory cost. `detect_format` and `probe_file` decompress only what they read (the first 64 KiB, and more where a header check needs it), so a container whose module is larger than `max_uncompressed_size`, or whose checksum is wrong past what the probe reads, can probe as supported and still fail to load. Past the limit, all six functions raise `ValueError`. So do they for an xz file or an LZMA-compressed zip member whose LZMA dictionary is larger than `max_uncompressed_size` and 64 MiB (that of xz's highest preset): the decoder allocates the whole dictionary before decompressing anything.
- A damaged container makes `load_song` raise `ValueError` (bytes after the end of a gzip or bzip2 stream, such as padding, are ignored; after an xz stream, only stream padding is, null bytes in multiples of 4, as `xz -d` takes them). Detection and probes take a container they cannot read (damaged, or cut short where they read), and a zip archive that does not hold one module (a `.docx`, `.xlsx` or `.jar` file), for a file that is not a module: `detect_format` returns None, and `probe_file` an unsupported result whose `errors` say why and whose `container` names the container.
- `decompress=False` (keyword-only) reads the bytes as they are, as before. `ProbeResult.container` is `'gzip'`, `'bzip2'`, `'xz'` or `'zip'`, or None for a module that was not in one.
- Other archives (`.rar`, `.7z`, `.lha`, PowerPacker and XPK) are not read, and `save()` writes no container: compress `song.to_bytes()` with `gzip.compress()` and the like.

For in-memory input, `load_song_from_bytes`, `probe_bytes` and `detect_format_from_bytes` accept two additional positive byte limits. `max_input_bytes` checks the whole buffer before copying it. `max_decompressed_bytes` caps the bytes read from a compressed container, subject also to `max_uncompressed_size`. The tighter limit applies. A probe can finish before reading the whole module. Apply the limits again when loading it.

## Choose a dump position

Probe metadata varies by format. An IT or S3M header can count markers
and padding. For `dump --sequence`, use the zero-based positions in
`info --json`'s sequence. For `dump --pattern`, use the stored pattern
number. Two positions can name the same pattern.

This example runs the CLI in process, keeping JSON separate from diagnostics.
Status 0 means success, 1 means at least one input failed, and 2 means
invalid arguments. A mixed probe still returns records in input order.

```python
import json
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from nodmod import ITSong
from nodmod.__main__ import main

track = ITSong()
track.save("single.it")
out, errors = StringIO(), StringIO()
with redirect_stdout(out), redirect_stderr(errors):
    status = main(["probe", "single.it", "missing.it", "--json"])
records = json.loads(out.getvalue())
assert status == 1 and "missing.it" in errors.getvalue()
assert [item["supported"] for item in records] == [True, False]
assert records[0]["metadata"]["order_count"] == 2

for orders in ([0], [0, 0]):
    track.set_sequence(orders)
    track.save("orders.it")
    out = StringIO()
    with redirect_stdout(out):
        assert main(["info", "orders.it", "--json"]) == 0
    info = json.loads(out.getvalue())
    assert info["sequence"] == orders
    for position, pattern in enumerate(info["sequence"]):
        with redirect_stdout(StringIO()):
            assert main(["dump", "orders.it", "--sequence", str(position)]) == 0
        assert pattern == 0
```

## Titles and artists

`set_songname()` and `set_artist()` change the in-memory song. Only MPTM, GDM (32 characters), MDL (20 characters), GTK and GT2 (160 characters) and AMS 2.x (30 characters) save an artist. AMS 1.x rejects a nonempty artist. In other formats an artist can appear in `song.view()` or JSON and disappear on reload.

For plain ASCII titles, these are the limits when using `set_songname()` and saving. A longer title can be shortened without warning or raise `ValueError` on edit or save.

| Format | Title length | Longer title |
| --- | ---: | --- |
| MOD, XM, STM, STX, MTM | 20 | Truncated |
| IT, MPTM | 26 | Truncated |
| S3M | 28 | Truncated |
| DIGI | 32 | Truncated |
| DSM, PTM | 28 | Rejected |
| GDM, DSMI AMF, GTK, GT2 | 32 | Rejected |
| DTM | 128 | Rejected |
| DSym | 255 | Rejected |
| Asylum AMF | No title | Rejected |
| PSM | 59 legacy, 256 chunked | Rejected |
| AMS | 30 | Rejected |
| IMF | 31 | Rejected |
| ULT, MDL | 32 | Rejected |
| 669 | 36 | Rejected (first line of the message) |
| FAR | 40 | Rejected |
| DBM | 44 | Rejected |
| MED | Variable | Stored in a separate text field |
| OKT, SFX, STP | 0 | No title field |

`probe_file()` and `probe_bytes()` report `metadata["songname"]` for IT, MPTM, PTM, FAR, ULT, IMF, DBM, MDL, AMS, DTM, DSym, GTK, GT2 and MED. A missing key says nothing about whether the file has a title. Load the song to read fields the probe omits. To verify an edit, compare the requested text with the saved bytes after reloading. This also catches character substitutions and trimmed spaces.

```python
from nodmod import load_song_from_bytes

def retitle(song, title):
    edited = song.copy()
    edited.set_songname(title)
    data = edited.to_bytes()
    if load_song_from_bytes(data).songname != title:
        raise ValueError("The saved title differs from the requested title")
    return data
```

## Indices and coordinates

- **Implicit playback.** An XM with an empty order list can still play pattern 0. In that case `iter_playback_rows()` reports `pattern_idx=0` and `sequence_idx=None`. Add a sequence position before using the cell writers.
- **Pattern loops.** Place the start and repeat commands on the same channel. In formats that track each channel's loop separately, `if_occupied='free_channel'` raises `ValueError` when moving the command would change which loop it controls.
- **Sample loops.** In IT and MPTM, `song.validate_samples()` checks both regular and sustain loops. Use `song.sanitize_samples()` to shorten loops that overshoot the sample or turn off empty ones.
- **Sequence position vs pattern.** `song.pattern_seq` is the order list: position `i` plays stored pattern `pattern_seq[i]`. Cell functions (`set_note`, `set_effect`, `get_note`, the effect helpers) take a *sequence position* and edit the stored pattern behind it, so every position that plays the same pattern changes too. `add_pattern()` appends a new pattern *and* a new sequence position and returns the pattern's index in `song.patterns`; `insert_pattern()` and `duplicate_pattern()` copy an existing pattern.
- **Argument order.** Writers take `(sequence_idx, channel, row, ...)`: `set_note`, `set_effect`, `clear_note` and every effect helper. Readers take `(sequence_idx, row, channel)`: `get_note`, `get_note_raw`. The `*_rc` variants (`set_note_rc`, `set_effect_rc`, `clear_note_rc`, `get_note_rc`) all take `(sequence_idx, row, channel)`. For a variable typed as `Song`, pass the first four arguments to `set_note` and `set_note_rc` positionally, as in `song.set_note_rc(0, 4, 1, 1, period="C-4")`. The fourth argument has different keyword names on concrete formats, such as `sample_idx=` on MOD and `instrument_idx=` on XM, IT, ULT and AMS.
- **Copying channels.** `copy_channel_data(src_sequence_idx, src_channel, dst_sequence_idx, dst_channel)` replaces the entire destination channel, including global effects. It copies from row 0 up to the shorter pattern's length. Copying 8 rows into a 24-row pattern clears rows 8–23 in that channel. Copying the other way discards source rows 8–23 from the copy. Neither pattern changes length. Copying a channel onto itself through another order leaves it intact.
- **Index bases.** Sequence positions, channels and rows are 0-based. Sample and instrument numbers are 1-based, as in trackers (`0` in a cell means "none"); `song.samples[0]` is sample 1.
- **Notes.** A cell's `period` field holds the note name (`"C-5"`, or `"off"` / `"cut"` / `"fade"`). `set_note` accepts lower case and checks the note against the format's range: 15-sample MOD `C-4`-`B-6`, 31-sample MOD, DIGI and SFX `C-2`-`B-8` (SFX also `stp` and `brk`), XM `C-1`-`B-8` and `off`, S3M and PTM `C-0`-`B-9` and `off` (a note cut in PTM), IT and MPTM `C-0`-`B-9`, `off`, `cut` and `fade`, MTM `C#3`-`D#8`, 669 `C-3`-`D#8`, FAR `C-3`-`B-8`, STP `C#2`-`B-9`, ULT `C-2`-`B-9`, IMF `C-1`-`B-9` and `off`, DBM `C#1`-`B-9` and `off`, MDL `C-0`-`B-9` and `off`, AMS `C-0`-`B-9` (Extreme's Tracker files `C-2`-`B-9`) and `off`, OKT `C-4`-`B-6`, STM `C-0`-`B-5` and `off`, STX `C-0`-`B-9` and `off`, MED `C-4`-`B-9` (`MMD0` files `C-4`-`D-9`, `MMD3` files `C-2`-`B-7`). With default tuning, a sample plays at its base rate on `C-4` in S3M, FAR, PTM, ULT, MDL, AMS, DSM, GDM, AMF, PSM, DTM, GTK and GT2, on `C-2` in STM and STX, and on `C-5` in the remaining formats. Even formats that share a note type can differ. For example, 669 and S3M use `S3MNote`, but 669's `C-5` corresponds to S3M's `C-4`.
- **Atari and Acorn modules.** [Digital Tracker](dtm.rst) has three note and volume layouts. In [Graoumf Tracker](graoumf.rst), GTK notes address samples directly and GT2 notes use instrument keyboards. [Digital Symphony](dsym.rst) expands shared tracks into independent patterns on load.
- **DOS module notes.** DSM accepts `C-0`–`B-9` and GDM accepts `C-0`–`B-7`. DSMI AMF accepts `C-0`–`F#9` and Asylum AMF accepts `C#0`–`B-9`. PSM accepts `C-0`–`C-8` in regular chunked files, `B-1`–`B-8` in Sinaria and `B-1`–`B-9` in PSM16. Of these layouts, DSMI and both chunked PSM layouts also accept `off`.
- **Single visits.** Use `get_cell(sequence_idx, row, channel)` for a stored snapshot and `get_note` for instrument memory. A filtered transpose edits a shared cell once if any selected visit matches. Call `detach_pattern(sequence_idx)` first to limit the edit to one visit. It replaces that order in place and returns the new pattern index. A skipped placeholder, a missing pattern that would become active, a full pattern pool or an STP copy that would change fractional speed raises `ValueError` before the edit.
- **Played notes.** Use `event.sequence_idx` in the sequence you played. It can be `None` for hidden orders or MED sections outside the selected sequence's first occurrence. `event.order_idx` counts raw markers. An event identifies the triggering row, which can retrigger an earlier pitch.
- **Sample pitch.** Each format tunes samples differently: MOD by `finetune` (-8 to 7 eighths of a semitone; `C-5` plays at `MODSong.NTSC_SR` = 8287 Hz), XM by `relative_note` and `finetune` (1/128 semitone; `C-5` plays at 8363 Hz when both are 0), DSM, GDM, AMF, PSM, DTM, GTK and GT2 by the rate of `C-4`, S3M by `c2spd` (the rate of ST3's `C-4`), PTM by `c2spd` (the rate of its `C-4`, PolyTracker's "C4 speed"), ULT by `c2spd` (the rate of its `C-4`; version 4 files store it, older ones play at 8363 Hz) and a `finetune` in 32768ths of a semitone, IT and IMF by `c5speed` (the rate of `C-5`), DBM by `rate` (`C-5` plays at `rate * 8303 / 8363` Hz), MDL by `rate` (the rate of its `C-4`), AMS by `rate` (the rate of its `C-4`), `relative_note` and `finetune` (ProTracker's eighths of a semitone), STM and STX by `c2spd` (the rate of their `C-2`), MTM, DIGI and SFX by `finetune` in MOD's eighths of a semitone (MTM's `C-5` plays at 8363 Hz, DIGI's and SFX's at MOD's rate), STP at MOD's rate with a `finetune` in 16ths of a semitone (-16 to 15, stored in version 2 files only), MED at MOD's rate with MOD's `finetune` and a `transpose` in semitones. 669, FAR and OKT samples have no tuning of their own: 669 plays `C-5` at 8363 Hz, FAR `C-4` (Farandole's octaves; `C-5` in MOD's numbering) at 8363 Hz, and OKT at MOD's rate with finetune 0. `load_sample` sets these from the WAV's rate, so `C-5` (`C-4` in S3M, PTM, ULT, MDL and AMS, `C-2` in STM and STX; FAR resamples to 8363 Hz) plays a loaded WAV at its own pitch.
- **Effect values are hexadecimal**, as in trackers: `T96` is tempo 150, `A06` is speed 6. The named helpers take plain integers and write the hex text for you.
- **Panning.** The panning effect helper (`set_panning`) takes 0-255 in every format. Header and sample settings use each format's own scale: IT channel, sample and instrument panning 0-64; XM sample panning 0-255.
- **Global effects.** Speed, tempo, jumps, breaks, pattern loops and delays, and global volume act on the whole song (`Song.GLOBAL_EFFECTS` lists them per format). `set_note` without an `effect` keeps the cell's effect; `clear_channel_notes` keeps global effects; the effect helpers refuse to replace a global effect with a different command.
- **IT and MPTM stereo samples.** Set `sample.is_stereo = True` when assigning the left and right channels to `sample.waveform` and `sample.waveform_right`. Both channels need the same frame count and sample width. Set `sample.is_16bit = True` for two `array('h')` channels or `False` for two `array('b')` channels. For mono, set `is_stereo = False` and `waveform_right = None`. Calling `song.set_sample_pcm()` replaces the audio with mono data.
- **IT and MPTM keyboards.** Each entry is a pair `(played_note, sample_idx)`. Use note names or `song.note_index("C-5")` (60, counting from `C-0`). The generic `note_to_index("C-5")` returns 48, which addresses `C-4` here. `set_sample_map_range()` and `set_sample_map_all()` reset each affected key to its own pitch, even when the sample stays the same. Apply pitch changes afterwards, for example `song.set_sample_for_note(1, "C-5", 2, play_note="G-5")`.
- **Removing samples and instruments.** IT `remove_sample` / `remove_instrument` empty the slot and keep the numbering, so other references stay valid. To drop what the song does not use, call `remove_unused_patterns()`, then `remove_unused_instruments()` (XM, IT, MPTM, IMF, DBM, MDL and AMS), then `remove_unused_samples()`: each renumbers the rest and the references to them (order list, notes, sample maps and keyboards) and returns the old-to-new numbers.
- **Sample files.** `load_sample` / `save_sample` read and write WAV files (8/16/24/32-bit PCM and 32/64-bit float, any number of channels, RIFF or RF64) and Amiga IFF 8SVX files (8-bit mono, with their name, volume and loop), given as a path, an `os.PathLike` or a binary file object, in every format; `load_sample` tells them apart by their header bytes, and `save_sample` takes a keyword-only `file_format` (`'wav'`, `'8svx'`, and `'its'` in IT and MPTM; `None`, the default, picks it from the target's extension, and WAV for any other extension or a file object without a name). IT and MPTM `load_sample` also reads Impulse Tracker `.its` samples. Instruments save and load with their samples through `save_instrument(instrument_idx, target, *, file_format=None)` / `load_instrument(source)`: FastTracker II `.xi` files in XM, Impulse Tracker `.iti` files in IT and MPTM (see [Formats](formats.md)). Their arguments follow each format's structure: MOD `load_sample(fname, sample_idx=None)` (the next empty slot by default; returns `(sample_idx, sample)`, as in MTM, DIGI, OKT, SFX, STP and MED), XM `load_sample(instrument_idx, fname)` (samples live inside instruments), S3M `load_sample(fname, sample_idx=None, name=None)` (also STM, STX, 669, PTM, FAR, ULT, DSM, GDM, AMF, PSM, DTM, GTK and GT2), IT and MPTM `load_sample(fname, name=None)` (returns the new sample's number), IMF, MDL and AMS `load_sample(instrument_idx, fname, name=None)` (returns the sample's number within the instrument), DBM `load_sample(fname, name=None, *, instrument_idx=None)` (an instrument's one sample; returns the instrument's number). `replace_sample` puts new audio (a WAV or 8SVX file, an `.its` file in IT and MPTM, or a sample object) into an existing sample and keeps its name, volume and whatever plays it, and by default its loop (`keep_loop`); `keep_tuning=True` also keeps its tuning.
- **Editing cells directly.** `song.patterns[p].data[channel][row]` is the stored note object; changing it skips the checks `set_note` makes, and needs `song.invalidate_caches()` afterwards so resolved views (sample and instrument memory) see the change. `save()` reports cells it cannot write by pattern, row and channel.
- **Iterating.** `iter_cells()`, `iter_rows()` and `iter_effects()` walk the order list, so a pattern played at several positions is visited once per position (each view has `sequence_idx` and `pattern_idx`). `sequence_only=False` visits every stored pattern once instead (`sequence_idx` is `-1`). `iter_playback_rows()` follows what actually plays, jumps and loops included; with `include_cells=True` each row carries its cells, with sample and instrument memory followed in played order. ULT, IMF, DBM and MDL cells have a second effect column: `CellView.effect2` holds it (None in other formats), and `iter_effects()` gives one view per column, the second with `column='effect2'`. AMS and MED cells have four (MED's second to fourth are a block's command pages, which `MMD0` files cannot store): `CellView.effect3` and `effect4` hold the third and fourth (None in other formats).
- **Loop points and subsongs.** `get_loop_info()` tells whether the song loops, why playback ended and how long its intro and loop are. `discover_subsongs()` lists the song and the subsongs in its order list: from the first order naming a stored pattern that none of those before it played, again and again until every one is played (MPTM, DBM and PSM: in each sequence, the selected one first). No order is left out, so a pattern left over in the order list is a subsong too. A subsong that jumps or runs into an earlier one plays on in it, and counts its orders and time: `visited_orders` shows them. Players that list subsongs may instead cut such a subsong where the earlier one begins. `extract_subsong(start_order)` returns one as a song of its own, with its jumps and restart position renumbered, and with `prune_unused=True` (the default) without the patterns, instruments and samples it does not use. Orders are positions in the **stored order list**, which `Bxx` counts: in songs with `+++` or `---` entries (S3M, IT, ...) these are not indices in `pattern_seq`. Position `o` before the first `---` is `pattern_seq[i]`, `i` being the number of entries of `order_list_raw[:o]` other than `+++`.
- **Muting.** `clear_channel_notes(ch)` edits the patterns. `set_channel_enabled(ch, False)` mutes a channel reversibly, keeping its notes: IT, MPTM, S3M, FAR, IMF and MDL store the mute in the file (in S3M and FAR a muted channel's effects stop too, so its speed, tempo and jump commands no longer count); the other formats have no such flag, so the mute is kept in memory, `render()` leaves the channel's notes out (its speed, tempo and jump effects still play), and `save()` writes every note. `mute_channel` is a deprecated alias of `clear_channel_notes`.

## Note events

`iter_note_events()` plays the song as `iter_playback_rows()` does and yields one `NoteEvent` per note heard, for piano rolls, MIDI export or analysis:

```python
for event in song.iter_note_events():
    print(f"{event.start_sec:.3f}-{event.end_sec:.3f}", event.channel, event.midi_note, event.volume, event.end_reason)
```

- **Times** count from the start of playback and follow speed, tempo, loops, row delays, note delays, cuts and retriggers to the tick. A note ends when it can no longer be heard: `end_reason` is `'retrigger'`, `'note_off'`, `'note_cut'`, `'note_fade'`, `'sample_end'`, `'volume_zero'` or `'song_end'`.
- **One event per note struck.** Tone portamento, volume changes and a silence in the middle keep the note going; a retrigger command starts new ones. Notes never heard and muted channels give none. IT and MPTM notes left sounding by New Note Actions overlap the channel's next note.
- **Pitch and volume** are the same in every format: `midi_note` 60 is the note that plays a sample at 8363 Hz (`C-5` in MOD, XM, IT and most other formats; `C-4` in S3M, FAR, PTM, ULT, MDL, AMS, DSM, GDM, AMF, PSM, DTM, GTK and GT2; `C-2` in STM and STX), with note maps and relative notes applied; `volume` is 0-64. `period` is the triggered pitch. A retrigger can inherit that pitch even when its own cell has an empty `period`.
- **Order:** by start, then channel. An event comes out once every note that started before it has ended, so a long note holds back those after it.
- **Other songs in the file:** `start_order` starts at a later position of the order list (a hidden subsong), `sequence` plays another sequence (MPTM, DBM, PSM), neither changing the song.

Sample ends follow the note's pitch, not pitch slides or vibrato, and global and channel volumes are not applied; the method's documentation lists every approximation.

## JSON and MIDI export

```python
import io
import json
from nodmod import load_song

song = load_song("music/catch_22.xm")
snapshot = json.loads(song.to_json())
assert snapshot == song.to_dict()
assert snapshot["duration_seconds"] == song.get_loop_info().total_seconds
output = io.BytesIO()
song.save_midi(output, ppq=960)
assert output.getvalue() == song.to_midi(ppq=960)
```

### Snapshot schema 1

`to_dict()` returns a detached snapshot. `to_json(indent=2)` formats it for reading. Both accept the same three selection flags.

* `schema_version` is 1. Song fields include `format`, `songname`, `artist`, `message`, `n_channels`, `default_speed`, `default_tempo` and `duration_seconds`.
* `pattern_seq` lists stored pattern numbers in order. `sequences`, `current_sequence` and `sections` describe the order lists and selection at snapshot time. MPTM saves the selection in the module. DBM, MED and PSM reopen with sequence 0 selected. Use `select_sequence(index)` to resume editing another sequence. MED playback follows the section list.
* `patterns` holds each stored pattern once, with `pattern_idx`, `n_rows`, `n_channels` and `cells`. Each cell has the stored note and effect fields plus its zero-based row and channel. Empty cells are omitted unless `include_empty_cells=True`. With `sequence_only=True`, patterns appear at first use in the selected order list, followed by any remaining references in other sequences.
* `samples` uses the indices from `iter_samples()`. Length and loop points count frames. Set `include_waveforms=True` to add `pcm_base64`, one base64 string per channel, left first. Decode each string to signed little-endian PCM of `sample_width` bytes per value. The default leaves deferred PCM data undecoded.
* `instruments` lists instrument settings in slot order with the format's native maps and envelopes. `envelopes` holds shared envelope tables. Keep the original module for editing and playback. File layout and private extension data are outside this schema.

### MIDI timing and channels

`to_midi()` returns a type 1 Standard MIDI File. `save_midi()` writes the same bytes to a binary stream or path. The tempo track follows played rows. Note starts and ends use the times from `iter_note_events()`, rounded to MIDI ticks. All tracks end at the song duration rounded to the same clock. `ppq` sets ticks per quarter note (1–32767, default 480).

`channel_mode="by_channel"` groups notes by tracker channel. `"by_instrument"` groups them by instrument number. Each group of 16 uses another MIDI port. A receiver that ignores ports may combine channels. Overlapping notes with the same pitch on one MIDI channel may share a release. Velocity scales the starting volume to 1–127, including a minimum of 1 for a note that fades in. Pitches outside 0–127 are omitted. MIDI carries no sample audio, patch selection or effect automation.

### Timing and effect names

`song.get_duration()` returns the same seconds as `get_song_duration()`. Row and note times, loop times and subsong durations have read-only `*_seconds` aliases for their `*_sec` fields. `song.get_effect_descriptions()` describes each named effect in the song's format. Pass an effect string, `EffectInfo` or `EffectView` to `decode_effect` with the format name. Structured inputs are decoded from their raw text.

## Used samples and instruments

`get_used_samples()` (and `get_used_instruments()` in the instrument formats) take a `scope` and an `order`:

```python
from nodmod import load_song

mod = load_song("music/spice_it_up.mod")
xm = load_song("music/catch_22.xm")
print(mod.get_used_samples(scope="reachable", order="first_use"))
print(xm.get_used_instruments(scope="sequence", order="sorted"))
print(xm.get_used_samples(scope="reachable", order="sorted"))   # XM: flattened sample indices
```

- `scope="sequence"` inspects every row in sequence-referenced patterns.
- `scope="reachable"` inspects rows actually visited during playback flow.
