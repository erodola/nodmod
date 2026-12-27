# NodMOD

[![CI](https://github.com/erodola/nodmod/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/erodola/nodmod/actions/workflows/ci.yml?query=branch%3Amain)
[![Ruff](https://github.com/erodola/nodmod/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/erodola/nodmod/actions/workflows/lint.yml?query=branch%3Amain)
[![Docs](https://github.com/erodola/nodmod/actions/workflows/docs.yml/badge.svg?branch=main&event=push)](https://erodola.github.io/nodmod/)
[![Release](https://img.shields.io/github/v/release/erodola/nodmod?sort=semver)](https://github.com/erodola/nodmod/releases/latest)
[![Python versions](https://img.shields.io/pypi/pyversions/nodmod)](https://pypi.org/project/nodmod/)
[![License](https://img.shields.io/pypi/l/nodmod)](https://pypi.org/project/nodmod/)
[![Last Commit](https://img.shields.io/github/last-commit/erodola/nodmod)](https://github.com/erodola/nodmod/commits/main)
[![Formats](https://img.shields.io/badge/formats-29-4c8bf5)](https://github.com/erodola/nodmod/blob/main/docs/formats.md)

NodMOD is a Python library for reading, editing, and writing tracker modules in 29 formats, including MOD, XM, IT and MPTM.

The project is built around direct programmatic editing. You load or create a song, manipulate patterns, notes, samples, instruments, and effects in Python, then save the result back to disk or to memory. It needs nothing outside the Python standard library.

**Documentation:** <https://erodola.github.io/nodmod/>: a usage guide, the notes for each format, and the API reference for every public class and function.

## Supported Formats

| Format | Class | Extensions | Channels | Samples / instruments | Volume column | Effect columns | Sample loops | Mutes stored in file | Multiple sequences |
|---|---|---|---|---|---|---|---|---|---|
| MOD | `MODSong` | `.mod` (`.stk`, `.m15`) | 4; 1-32 tagged multi-channel | 15 or 31 samples | — | 1 | forward | — | — |
| XM | `XMSong` | `.xm` | 1-127 (FT2: 32) | instruments of samples | full (volume + commands) | 1 | forward, ping-pong | — | — |
| S3M | `S3MSong` | `.s3m` | 1-32 | 99 samples (PCM 8/16-bit, mono/stereo; Adlib) | volume 0-64 | 1 | forward | yes | — |
| IT | `ITSong` | `.it` | 1-64 | samples, or instruments of samples | full (volume + commands) | 1 | forward, ping-pong; sustain | yes | — |
| STM | `STMSong` | `.stm` | 4 | 31 samples | volume 0-64 | 1 | forward | — | — |
| STX | `STXSong` | `.stx` (often `.stm`) | 4 | 96 samples | volume 0-64 | 1 | forward | — | — |
| MTM | `MTMSong` | `.mtm` | 1-32 | 63 samples | — | 1 | forward | — | — |
| 669 | `Composer669Song` | `.669` | 8 | 64 samples | volume 0-15 | 1 | forward | — | — |
| DIGI | `DIGISong` | `.digi` | 1-8 | 31 samples | — | 1 | forward | — | — |
| OKT | `OKTSong` | `.okt`, `.okta` | 4-8 (4 splittable) | 36 samples | — | 1 | forward | — | — |
| SFX | `SFXSong` | `.sfx`, `.sfx2`, `.mms` | 4 | 15 or 31 samples | — | 1 | forward | — | — |
| DSM | `DSMSong` | `.dsm` | 1-16 | 255 samples | volume 0-64 | 1 | forward | — | — |
| GDM | `GDMSong` | `.gdm` | 1-32 | 256 sample headers, 255 addressable | — | 4 | forward | — | — |
| AMF | `AMFSong` | `.amf` | 1-32 by version, Asylum 8 | DSMI 255 samples, Asylum 64 | DSMI 0-64 | 1 | forward | — | — |
| PSM | `PSMSong` | `.psm` | 1-32 | 255 samples | volume 0-64 | 1 | forward | — | chunked PSM |
| PTM | `PTMSong` | `.ptm` | 1-32 | 255 samples | volume 0-64 | 1 | forward, ping-pong | — | — |
| FAR | `FARSong` | `.far` | 16 | 64 samples | volume 0-15 | 1 | forward | yes | — |
| STP | `STPSong` | `.stp` | as stored (4 in a new song) | 255 samples | — | 1 | forward | — | — |
| ULT | `ULTSong` | `.ult` | 1-32 | 255 samples | — | 2 | forward, ping-pong | — | — |
| IMF | `IMFSong` | `.imf` | 1-32 | instruments of up to 255 samples | — | 2 | forward, ping-pong | yes | — |
| MPTM | `MPTMSong` | `.mptm` | 1-127 | samples, or instruments of samples | full (volume + commands) | 1 | forward, ping-pong; sustain | yes | yes (up to 50) |
| DBM | `DBMSong` | `.dbm` | 1-128 | instruments of one sample | — | 2 | forward, ping-pong | — | yes (up to 50) |
| MDL | `MDLSong` | `.mdl` | 1-32 | instruments of up to 16 samples | volume 1-255 | 2 | forward, ping-pong | yes | — |
| AMS | `AMSSong` | `.ams` | 1-32 | instruments of up to 16 samples | volume 0-63 | 4 | forward, ping-pong | — | — |
| DTM | `DTMSong` | `.dtm` | 1-32 | 63 samples | 2.04 0-62, 2.06 1-64 | 1 | forward | — | — |
| DSym | `DSymSong` | `.dsym`, `.dsyn`, `.dysn` | 1-8 | 63 samples | — | 1 | forward | — | — |
| GTK | `GTKSong` | `.gtk` | 1-32 | 255 samples | v4 0-64 | 1 | forward | — | — |
| GT2 | `GT2Song` | `.gt2` | 1-32 | 255 samples and 255 instruments | volume 0-64 | 1 | forward, ping-pong | — | — |
| MED | `MEDSong` | `.med`, `.mmd0`-`.mmd3`, `.mmdc` | 1-16 (MMD0), 1-64 (MMD1-MMD3) | 63 samples, 8/16-bit, mono/stereo; synthetic and hybrid instruments (`MEDSynth`; packed samples kept as stored) | — | 1 (MMD1-MMD3: 4, with 3 command pages) | forward | — | yes (MMD2, MMD3: play sequences) |

Digital Tracker (DTM) and Graoumf Tracker (GTK and GT2) use `C-4` for middle C. Digital Symphony (DSym) uses `C-5`. GT2 notes select instruments whose keyboards map pitches to samples.

MOD covers ProTracker, the 15-sample Soundtrackers and multi-channel variants; 669 covers Composer 669 and UNIS 669, SFX SoundFX 1.x and 2.0 and MultiMedia Sound, AMS Velvet Studio and Extreme's Tracker, MED OctaMED's MMD0, MMD1, MMD2 and MMD3 modules, and MMDC ones (MMD0 modules with packed blocks, saved unpacked as MMD0). The format is detected from the file's content, so the extensions are only the usual ones. A "full" volume column holds a volume or a command; the other formats with one hold only a volume. A mute kept in the file is saved by `set_channel_enabled`; elsewhere it lives in memory and only `render()` honours it.

Each format's details (limits, effects, timing rules, what is kept as stored) are in [docs/formats.md](https://github.com/erodola/nodmod/blob/main/docs/formats.md), also in the [hosted docs](https://erodola.github.io/nodmod/formats.html).

## What It Does

- Load and save all 29 formats, edited or newly created (including IT compressed and stereo samples, and S3M stereo samples and Adlib instruments), from and to files or memory
- Create, duplicate, resize, clear, and reorder patterns; transpose a song, pattern, channel or instrument (`transpose`)
- Edit notes, effects, rows, channels, samples, and XM, IT, MPTM, IMF, DBM, MDL and AMS instruments and their envelopes; notes, effects and sample numbers are checked as they are written
- Write effects by name (`set_vibrato`, `set_volume_slide`, `set_reverb`, ...) in each format's own syntax, and decode them (`decode_effect`)
- Import and export WAV and Amiga 8SVX samples at their original pitch (every format; IT and S3M keep stereo both ways, MED on export), Impulse Tracker `.its` samples, and instruments with their samples as FastTracker II `.xi` (XM) and Impulse Tracker `.iti` files (IT, MPTM); replace a sample's audio in place (`replace_sample`)
- Read and write sample data as integers or normalized floats, the same way in every format, with NumPy arrays or without NumPy (`get_sample_pcm`, `set_sample_pcm`, `sample.to_numpy()`)
- Remove unused patterns, instruments and samples, renumbering everything that refers to them
- Compare two songs field by field and cell by cell (`diff`)
- Make a sample, instrument or channel louder or quieter, or the whole song faster or slower (`scale_volume`, `scale_tempo`)
- Mute a channel without deleting its notes, in every format (`set_channel_enabled`)
- Load, probe and save modules in memory: from and to binary file objects (`io.BytesIO`, ZIP members, HTTP bodies) or bytes (`load_song_from_bytes`, `probe_bytes`, `song.to_bytes()`)
- Load and probe compressed modules as they are: gzip (`.gz`, `.mdz`, `.xmz`, `.s3z`, `.itz`), bzip2, xz and single-module zip files, with a size limit against decompression bombs
- Export human-readable ASCII dumps for inspection
- Compute playback timing: played rows, row timestamps, and song durations, following each tracker's rules
- Render modules to WAV through external tools when available
- Validate/sanitize sample-loop metadata before strict saves (`validate_samples`, `sanitize_samples`, `save(..., validate_samples=True)`), in every format (`Sample.validate_loop` / `sanitize_loop` work everywhere)

## Installation

```bash
pip install nodmod            # or: uv add nodmod
pip install "nodmod[numpy]"   # optional: sample data as NumPy arrays
```

Check it with `python -c "import nodmod; print(nodmod.__version__)"`. For development from source:

```bash
git clone https://github.com/erodola/nodmod.git
cd nodmod
uv venv
uv pip install -e .
```

## Inspect files from the terminal

```sh
python -m nodmod probe first.mod second.xm --json
python -m nodmod info first.mod
python -m nodmod dump first.mod --sequence 2
python -m nodmod dump first.mod --pattern 0
```

These commands only read files. `probe` checks headers and keeps going after
an error. `info` loads one song and includes its playback duration. Add
`--json` for an array of probe results or a single info object. `dump`
prints tracker rows in order. Select one zero-based order position with
`--sequence` or one stored pattern with `--pattern`. Input errors go to
stderr and return exit code 1. Invalid command syntax returns 2.

In probe JSON, check `supported` and `detected_format` for each path.
In info JSON, `format` names the loaded format. A MOD header's
`metadata.n_samples` counts slots, while `info` counts populated samples.
When piping a batch through another command, use `set -o pipefail` in
shells that support it to keep a failed probe visible.

Raw order counts can include markers and padding. Use the positions in
`info --json`'s sequence when choosing a dump position. See the
[mixed-input example](https://erodola.github.io/nodmod/usage.html#choose-a-dump-position)
and [how to label reopened sample stems](https://erodola.github.io/nodmod/stems.html#label-reopened-stems-by-the-original-sound).

## Quick Start

```python
from nodmod import load_song

song = load_song("music/spice_it_up.mod")   # any of the 29 formats, detected from the file
print(song.songname, song.get_song_duration())

# Channels and rows are 0-based. Remove the notes of channels 2 and 3, keeping
# speed, tempo, jumps and loops so the song's timing does not change:
song.clear_channel_notes(2)
song.clear_channel_notes(3)
song.save("music/ch1_2.mod")
```

```python
from nodmod import S3MSong

song = S3MSong()
song.set_n_channels(8)

# Cells are addressed by sequence (order-list) position, channel and row.
# Naming them avoids mixing up the order (see "Indices and coordinates").
song.set_note(0, channel=0, row=0, instrument_idx=1, period="C-4", effect="A03", volume=32)
song.set_note(0, channel=1, row=4, instrument_idx=2, period="G-4", volume=40)
song.set_tempo(0, channel=2, row=0, bpm=150)        # writes T96 (S3M effect values are hex)

song.save("music/sketch.s3m")
```

```python
import math
from nodmod import ITSong

song = ITSong()
song.set_n_channels(4)
song.set_default_tempo(140)

# A sample from a WAV file (song.load_sample("kick.wav")) or from raw floats:
wave = [0.8 * math.sin(2 * math.pi * i / 40) for i in range(4000)]
smp = song.load_sample_from_raw(wave, sample_width=2, c5speed=44100, name="sine")
song.set_sample_loop(smp, 0, 4000)

lead = song.new_instrument("lead", sample_idx=smp)   # every note plays the sine
song.set_volume_envelope(lead, [(0, 64), (20, 40), (60, 0)], sustain=1)
song.set_instrument_new_note_action(lead, "fade")      # let notes ring into each other

for step, note in enumerate(["C-5", "E-5", "G-5", "C-6"]):
    song.set_note(0, channel=0, row=step * 4, instrument_idx=lead, period=note)
song.set_vibrato(0, channel=0, row=8, speed=6, depth=3)  # written as H63 in IT
song.set_reverb(0, channel=1, row=0)                     # S99
song.set_filter_cutoff(0, channel=2, row=0, cutoff=90)   # Z5A

song.save("music/sketch.it")
```

```python
from nodmod import XMSong
from nodmod.types import XMSample
import array

song = XMSong()
song.set_n_channels(4)

inst = song.new_instrument("Lead")
smp = XMSample()
smp.waveform = array.array('b', [0, 10, -10, 0])
song.add_sample(inst, smp)
song.set_sample_map_all(inst, 1)

song.set_note(0, channel=0, row=0, instrument_idx=inst, period="C-4")
song.set_volume(0, channel=0, row=0, volume=48)        # XM volume column
song.set_global_volume(0, channel=1, row=0, volume=64)

song.save("music/lead.xm")
```

## In-memory I/O

`load_song`, every format's `load()`, `probe_file` and `detect_format` take a readable binary file object besides a path, and `save()` a writable one. For bytes there are `load_song_from_bytes`, `probe_bytes`, `detect_format_from_bytes` and `Song.to_bytes()`:

```python
import io, zipfile
from nodmod import load_song, load_song_from_bytes, probe_bytes

with zipfile.ZipFile("mods.zip") as zf, zf.open("song.xm") as member:
    song = load_song(member)              # also Song.load, probe_file and detect_format
data = song.to_bytes()                    # the bytes save() writes; song.save(io.BytesIO()) works too
again = load_song_from_bytes(data)
print(probe_bytes(data).detected_format)  # 'xm'
```

A file object is read from its current position (`probe_file` and `detect_format` put a seekable one back), and `save()` writes at its current position and leaves it open. A `filename=` keyword names a file object or bytes when only the name tells the format (untagged 15-sample Soundtracker MODs) and for `metadata_from_filename`; by default a file object's `name` is used. A `bytes` argument to `load_song` or `probe_file` is still a path.

## Compressed modules

`load_song`, `load_song_from_bytes`, `probe_file`, `probe_bytes`, `detect_format` and `detect_format_from_bytes` unwrap a module stored in a gzip (`.gz`, and `.mdz`, `.xmz`, `.s3z`, `.itz`), bzip2 (`.bz2`), xz (`.xz`) or single-module zip container, told by its first bytes, so bytes and file objects work too. `ProbeResult.container` names the container. Decompression stops past `max_uncompressed_size` bytes (default 64 MiB) with `ValueError`; `decompress=False` reads the bytes as they are. See the [usage guide](https://erodola.github.io/nodmod/usage.html#compressed-modules) for the details.

```python
from nodmod import load_song, probe_file

song = load_song("songs/tune.mdz")                       # a gzip-compressed .mod
print(probe_file("songs/pack.zip").container)            # 'zip'
```

## Indices and coordinates

- **Writing notes.** The fourth argument to `set_note` is `sample_idx` in MOD and `instrument_idx` in XM, IT and S3M. S3M accepts `volume=` on the same call. For a volume edit that also works in MOD, IT and XM, use `set_volume(sequence_idx, channel, row, volume)`.
- **Sequence position vs pattern.** `song.pattern_seq` is the order list: position `i` plays stored pattern `pattern_seq[i]`. Cell functions (`set_note`, `set_effect`, `get_note`, the effect helpers) take a *sequence position* and edit the stored pattern behind it, so every position that plays the same pattern changes too. `add_pattern()` appends a new pattern *and* a new sequence position and returns the pattern's index in `song.patterns`; `insert_pattern()` and `duplicate_pattern()` copy an existing pattern.
- **Argument order.** Writers take `(sequence_idx, channel, row, ...)`: `set_note`, `set_effect`, `clear_note` and every effect helper. Readers take `(sequence_idx, row, channel)`: `get_note`, `get_note_raw`. The `*_rc` variants (`set_note_rc`, `set_effect_rc`, `clear_note_rc`, `get_note_rc`) all take `(sequence_idx, row, channel)`. Concrete writers accept `channel=` and `row=` by name. When the type is the shared `Song`, pass the first four arguments to `set_note` and `set_note_rc` positionally for static type checking.
- **Index bases.** Sequence positions, channels and rows are 0-based. Sample and instrument numbers are 1-based, as in trackers (`0` in a cell means "none"); `song.samples[0]` is sample 1.
- **Notes.** A cell's `period` field holds the note name (`"C-5"`, or `"off"` / `"cut"` / `"fade"`), checked against the format's range. Most formats share one octave numbering, where `C-5` plays a sample at its base rate; S3M, MDL and AMS call that note `C-4`, STM and STX `C-2`.
- **Effect values are hexadecimal**, as in trackers: `T96` is tempo 150, `A06` is speed 6. The named helpers take plain integers and write the hex text for you.
- **Editing cells directly.** `song.patterns[p].data[channel][row]` is the stored note object; changing it skips the checks `set_note` makes, and needs `song.invalidate_caches()` afterwards so resolved views (sample and instrument memory) see the change.

The [usage guide](https://erodola.github.io/nodmod/usage.html#indices-and-coordinates) ([source](https://github.com/erodola/nodmod/blob/main/docs/usage.md)) has the rest: each format's note range and sample tuning, the `load_sample` arguments per format, panning scales, global effects, removing unused samples and instruments, iteration order and muting.

### Editing one repeat

`get_cell(sequence_idx, row, channel)` takes an immutable snapshot of the stored cell without expanding a sparse pattern. Use `get_note` to resolve instrument memory or `get_note_raw` for direct access to the live note.

```python
from nodmod import XMSong

song = XMSong()
song.set_note_rc(0, 8, 1, 1, "C-5")
song.set_sequence([0, 0])
before = song.get_cell(1, row=8, channel=1)
song.detach_pattern(1)  # replace the second visit with a fresh copy, keeping all order positions
song.transpose(2, sequence_idx=1)
assert song.get_cell(0, 8, 1).period == before.period == "C-5"
assert song.get_cell(1, 8, 1).period == "D-5"
```

`detach_pattern` returns the new stored pattern index. Keep editing at the same sequence position. Without detaching, a transpose filtered by instrument changes a shared cell once if **any** selected visit matches, and every visit hears the edit.

For a played note, `event.sequence_idx` locates the triggering row in the played sequence. Select that sequence before editing. A hidden order has `sequence_idx=None`. The raw `event.order_idx` counts markers, and a retrigger can inherit its pitch from an earlier row.

## Core Model

Every format's class (the Class column above) derives from `Song`, which holds the calls shared by all formats. A song has `patterns` (`Pattern`, a grid of cells per channel) and an order list (`pattern_seq`); cells are `Note` objects or a format's own (`XMNote`, `S3MNote`, `ITNote`, `STPNote`, `ULTNote`, `IMFNote`, `DBMNote`, `MDLNote`, `AMSNote`, `MEDNote`); samples are `Sample` objects or a format's own (`XMSample`, `S3MSample`, `ITSample`, ...); the instrument formats have `Instrument` (XM), `ITInstrument` and `ITEnvelope` (IT and MPTM), and `IMFInstrument`, `DBMInstrument`, `MDLInstrument` and `AMSInstrument` with their envelopes; MPTM, DBM and MED keep their order lists as `MPTMSequence`, `DBMSequence` and `MEDSequence`; an OctaMED synthetic or hybrid instrument's sound is a `MEDSynth`. The API is intentionally close to tracker structure rather than trying to hide it behind a higher-level composition DSL. The [API reference](https://erodola.github.io/nodmod/api/index.html) documents every class and function.

## Inspection & Views

Read-only views have the same fields in every format:

```python
from nodmod import load_song

song = load_song("music/catch_22.xm")
summary = song.view()                                   # SongView: name, tracker, speed, tempo, counts...
print(summary.default_tempo, summary.tracker)
cells = list(song.iter_cells(sequence_only=True))       # CellView per cell, in order-list order
rows = list(song.iter_rows(sequence_only=True))
effects = list(song.iter_effects(sequence_only=True, include_empty=False))
samples = list(song.iter_samples(include_empty=False))
cell = song.get_note_rc(0, 8, 1)                        # (sequence_idx, row, channel)
print(song.decode_effect('F7D').name)                   # 'tempo'
text = song.to_ascii(sequence_only=True, include_headers=False)   # ASCII dump, in memory
```

`get_used_samples()` (and `get_used_instruments()` in the instrument formats) list what a song plays: `scope="sequence"` inspects every row in sequence-referenced patterns, `scope="reachable"` only the rows actually visited during playback.

```python
print(song.get_used_instruments(scope="sequence", order="sorted"))
print(song.get_used_samples(scope="reachable", order="first_use"))
```

`probe_file` (and `probe_bytes`) report a file's format, whether nodmod supports it, and lightweight metadata, without loading the song:

```python
from nodmod import probe_file

probe = probe_file("music/spice_it_up.mod")
print(probe.detected_format, probe.supported, probe.metadata)
```

Effect text decodes and encodes in every format (`decode_effect(text, fmt)`, `format_named_effect`), and MOD-style effects have their own codecs:

```python
from nodmod import decode_mod_effect, encode_mod_effect

info = decode_mod_effect("E6F")
assert info.extended_cmd == "E6"
assert encode_mod_effect("F", 125) == "F7D"
```

## Sample PCM & NumPy

**Stereo samples.** Calling `set_sample_pcm` with a single channel replaces both channels with mono audio. In XM, pass the second channel with `right=` and supply the same number of frames on each side. In IT and MPTM, use `replace_sample` with a stereo sample object of the same format to retain both channels.

Sample data, in every format and without NumPy: `get_sample_pcm` gives `array('b')` / `array('h')` or, with `normalized=True`, floats in `[-1.0, 1.0)`; `set_sample_pcm` takes either (or raw little-endian bytes) and keeps the sample's name, volume, tuning and loop. Integers become floats divided by 128 (8-bit) or 32768 (16-bit), and floats become integers multiplied back, rounded and clipped, so the round trip is exact (`nodmod.pcm` has the conversions):

```python
from nodmod import load_song

song = load_song("music/spice_it_up.mod")
floats = song.get_sample_pcm(1, normalized=True)    # XM, IMF, MDL, AMS: get_sample_pcm(instrument, sample, ...)
song.set_sample_pcm(1, [v * 0.5 for v in floats])   # 6 dB quieter
# XM, S3M, IT, MPTM, MTM, PTM, FAR, ULT, IMF, DBM, MDL, AMS, GDM, MED, DTM, DSym, GTK v2–4 and GT2 support 16-bit PCM.
# Use set_sample_pcm(..., floats, sample_width=2) to store floats at that width.
```

NumPy is optional (`pip install "nodmod[numpy]"`). `sample.to_numpy()` gives the data as a `float32` array in `[-1.0, 1.0)` (`normalized=False`: the integers as `int8` / `int16`; `right=True`: the right channel of a stereo XM, IT, MPTM, S3M or MED sample), and `set_sample_pcm` takes NumPy arrays: `int8` / `int16` arrays are integer samples, float arrays normalized ones, quantized with the rule above (`float32` and `float64` give the same integers as plain Python floats). Arrays convert without a Python loop:

```python
import numpy as np

audio = song.get_sample(1).to_numpy()            # float32, one value per frame
fade = np.linspace(1.0, 0.0, len(audio))
song.set_sample_pcm(1, audio * fade)             # quantized back to the sample's 8 bits
raw = song.get_sample(1).to_numpy(normalized=False)   # int8
```

WAV and 8SVX files load and save in every format (`load_sample`, `save_sample`, `replace_sample`; see the usage guide for each format's arguments). `load_sample` tells them apart by their header bytes; `save_sample` picks the type from the keyword `file_format` (`'wav'`, `'8svx'`, `'its'` in IT and MPTM) or, with `file_format=None`, from the target's extension (WAV for any other). Instruments, with their samples, save and load as `.xi` files in XM and `.iti` files in IT and MPTM:

```python
import io

buffer = io.BytesIO()
it_song = load_song("music/sketch.it")
xm_song = load_song("music/lead.xm")
song.save_sample(1, "kick.8svx")                      # 8SVX, from the extension (8-bit mono samples)
song.save_sample(1, buffer, file_format="wav")        # a file object: the type is named
idx = it_song.load_sample("snare.its")                # an Impulse Tracker sample, with its loops and vibrato
it_song.save_instrument(1, "lead.iti")                # the instrument and the samples its note map names
new = xm_song.load_instrument("pad.xi")               # a new instrument with its samples; returns its index
```

MOD also has raw signed 8-bit helpers:

```python
pcm = song.get_sample_pcm_i8(1)
song.set_sample_pcm_i8(1, pcm, reset_meta=False)
song.set_sample_loop_bytes(1, start_byte=128, length_byte=256)
```

## JSON and MIDI export

Use JSON to inspect stored patterns and MIDI to follow the notes in playback order.

```python
from nodmod import load_song

song = load_song("music/catch_22.xm")
snapshot = song.to_dict(sequence_only=True)
print(snapshot["duration_seconds"], len(snapshot["patterns"]))
text = song.to_json(indent=2)
song.save_midi("music/sketch.mid", channel_mode="by_instrument")
```

The [usage guide](https://erodola.github.io/nodmod/usage.html#json-and-midi-export) covers the schema, optional PCM data and MIDI timing.

## Playback Timing

`get_song_duration()`, `timestamp()` and `iter_playback_rows()` play the song the way its tracker does (`nodmod.playback` holds the shared engine, `<Format>Song._timing_setup` each format's rules):

- speed and tempo commands (MOD/XM `Fxx`, S3M/IT `Axx` / `Txx` with tempo slides and `T00` memory), position jumps, pattern breaks, row delays (`EEx` / `SEx`, IT `S6x`) and pattern loops (`E6x` / `SBx`), with each tracker's quirks: FastTracker 2's `E60` bug, ProTracker's break-on-delayed-row, Scream Tracker 3's single loop for all channels and its disabled channels, MOD files written for VBlank timing (every `Fxx` sets the speed), the restart position;
- the song ends when a row would play again in the same state (a backward jump ends it); order entries without a pattern are stepped over, except a MOD order byte of `0xFF` naming no stored pattern, which ends the song (the song starts at its first pattern, and stepping onto a skipped entry a second time ends it); a jump past the order list continues at the restart position. In S3M, IT and STM files a `Bxx` can jump past the `---` end marker to orders stored after it; those rows have `sequence_idx=None`, as they are not in `pattern_seq`.

`iter_playback_rows()` yields one view per played row with `sequence_idx`, `pattern_idx`, `row`, start and end time, `speed` and `tempo`. `timestamp()` returns lists of `(end_time, speed, tempo)`, one list per stretch of rows played in a row (a new list starts at every order change, jump, break or loop).

```python
playback = list(song.iter_playback_rows(max_steps=250_000))
first = playback[0]
print(first.sequence_idx, first.pattern_idx, first.row, first.start_sec, first.end_sec)
for row in song.iter_playback_rows(include_cells=True):   # cells in the order they are heard
    pass
for event in song.iter_note_events():                     # the notes heard, with their start and end times
    print(event.channel, event.start_sec, event.end_sec, event.midi_note, event.sample_idx, event.volume)
```

`iter_note_events()` plays the same rows and yields a `NoteEvent` per note: when it starts and ends (`end_reason`: another note, a key-off, a cut, the end of its sample, ...), its pitch, instrument, sample and volume. See [Usage](https://github.com/erodola/nodmod/blob/main/docs/usage.md#note-events).

### Loop points and subsongs

```python
info = song.get_loop_info()
print(info.loops, info.termination_reason, info.intro_sec, info.loop_sec)   # intro_sec + loop_sec == get_song_duration()
for sub in song.discover_subsongs():                      # the song itself, then the ones hidden in its order list
    print(sub.start_order, sub.duration_sec, sub.loops)
    alone = song.extract_subsong(sub.start_order, sequence=sub.sequence_idx)   # a song of its own, to edit and save
```

A song loops when playback comes back to a row it played: by a jump (`'backward_jump'`), or from the end of its order list at the restart position (`'order_wrap'`). `start_order` is a position in the stored order list, as `Bxx` counts it, not an index in `pattern_seq`.

### Timing & verification

Playback timing is checked against `openmpt123` (libopenmpt) as an external reference. Song lengths match `openmpt123 --info` on every file tested that nodmod loads: 311 MOD (including 15 multi-channel and 6 15-sample Soundtracker modules), 336 XM, 296 S3M (5 with Adlib instruments), 528 IT, 231 STM, 10 STX, 206 MTM, 150 669, 149 DigiBooster, 150 Oktalyzer, 42 SoundFX, 59 PolyTracker, 37 Farandole, 3 Soundtracker Pro II, 91 UltraTracker, 9 Imago Orpheus, 70 MPTM, 39 DigiBooster Pro, 47 Digitrakker, 27 Velvet Studio / Extreme's Tracker and 334 OctaMED (80 MMD0, 80 MMD1, 80 MMD2, 80 MMD3, and 14 MMDC timed as the MMD0 files they unpack to, since `openmpt123` does not load MMDC files; multi-song OctaMED files are compared on their first song) files from The Mod Archive, the Moduli collection, modland and OpenMPT's player test cases; each also saves and reloads with nothing changed (`diff` finds no difference), and saving nodmod's own file again gives the same bytes. MMDC blocks unpack byte for byte as libxmp's MMDC decoder and nuade's (a C translation of UADE's MMDC player) unpack them. `tests/test_local_corpus.py` checks all of this for a folder of your own modules (`NODMOD_CORPUS_DIR=... pytest tests/test_local_corpus.py`; the length check needs `openmpt123`). The files nodmod refuses are formats it does not support yet: IT ADPCM samples. The reference rounds each tick down to whole samples at 48 kHz, which makes its lengths up to about 0.13% shorter than nodmod's at high tempos and with STM's fractional tempos (the STM, STX, MTM, 669, DigiBooster, Oktalyzer, SoundFX, PolyTracker, Farandole, Soundtracker Pro II, UltraTracker, Imago Orpheus, MPTM, DigiBooster Pro, Digitrakker, Velvet Studio and OctaMED comparisons apply the same rounding, and then match exactly). Tempo slides are timed tick by tick, as they actually play; the reference times a tempo-slide row at its final tempo, and the comparison does the same. nodmod plays every IT file with Impulse Tracker's rules, so pattern-loop edge cases can differ from the reference in IT files made with old ModPlug Tracker versions, which it plays with legacy ModPlug rules. For S3M, nodmod reads which tracker wrote the file from the header and follows that tracker's rules.

## Writing Effects

Effects can be written as raw text (`song.set_effect(0, channel, row, "H63")`) or through named helpers that write the right command for the song's format. Every helper takes `(sequence_idx, channel, row, ...)` (see "Indices and coordinates"), checks its arguments, and documents them in `help()`:

| Helper | What it does | MOD / XM | S3M / IT |
| --- | --- | --- | --- |
| `set_speed(…, ticks)` / `set_tempo(…, bpm)` (aliases `set_ticks_per_row` / `set_bpm`) | speed (MOD/XM 1-31, S3M/IT 1-255) / tempo | `Fxx` | `Axx` / `Txx` |
| `set_volume(…, volume)` | note volume 0-64 | MOD `Cxx`, XM volume column | volume column |
| `set_volume_slide(…, slide)`, `set_fine_volume_slide` | volume up (+) or down (−) | `Axy`, `EAx`/`EBx` | `Dxy`, `DxF`/`DFx` |
| `set_portamento(…, slide)`, `set_fine_portamento`, `set_extra_fine_portamento` | pitch up (+) or down (−) | `1xx`/`2xx`, `E1x`/`E2x`, XM `X1x`/`X2x` | `Fxx`/`Exx`, `FFx`/`EFx`, `FEx`/`EEx` |
| `set_tone_portamento(…, speed)`, `set_glissando` | glide to the note | `3xx`, `E3x` | `Gxx`, `S1x` |
| `set_vibrato(…, speed, depth)`, `set_fine_vibrato`, `set_tremolo`, `set_panbrello` | pitch / volume / panning wobble | `4xy`, —, `7xy`, — | `Hxy`, `Uxy`, `Rxy`, IT `Yxy` |
| `set_arpeggio(…, note1, note2)` | chord arpeggio | `0xy` | `Jxy` |
| `set_tremor`, `set_retrigger`, `set_retrigger_volume_slide` | gate / repeat the note | XM `Txy`, `E9x`, XM `Rxy` | `Ixy`, `Q0x`, `Qxy` |
| `set_note_cut(…, tick)`, `set_note_delay`, `set_pattern_delay`, `set_fine_pattern_delay` | cut / delay notes and rows | `ECx`, `EDx`, `EEx`, — | `SCx`, `SDx`, `SEx`, IT `S6x` |
| `set_position_jump`, `set_pattern_break`, `set_pattern_loop` | song structure | `Bxx`, `Dxx`, `E6x` | `Bxx`, `Cxx`, `SBx` |
| `set_panning(…, 0-255)`, `set_panning_slide`, `set_surround` | stereo position | `8xx`, XM `Pxy`, — | IT `Xxx` / S3M `S8x`, IT `Pxy`, `S91` |
| `set_global_volume`, `set_global_volume_slide`, `set_channel_volume`, `set_channel_volume_slide` | mix levels | XM `Gxx`, `Hxy`, — | `Vxx`, IT `Wxy`, `Mxx`, `Nxy` |
| `set_reverb(…, on=True)` | per-channel reverb (ModPlug extension; needs a player with reverb) | — | `S99` / `S98` |
| `set_filter_cutoff(…, 0-127)`, `set_new_note_action` | IT resonant filter, overlapping notes | — | IT `Zxx`, `S73`-`S76` |
| `set_sample_offset`, `set_finetune`, `set_vibrato_waveform`, `set_tremolo_waveform` | sample start, tuning, LFO shapes | `9xx`, `E5x`, `E4x`, `E7x` | `Oxx`, `S2x`, `S3x`, `S4x` |

Helpers whose effect a format does not have raise `NotImplementedError`; out-of-range values raise `ValueError`. `nodmod.effects.EFFECT_CODES` lists the command used for every effect name and format. Helper values are plain integers (`set_tempo(..., 150)` writes `T96` in S3M/IT); raw effect text is hexadecimal. A helper overwrites the cell's effect, except a global effect of another kind (speed, tempo, jump, break, loop, delay, global volume), which it refuses to replace. In dense songs, `if_occupied=` chooses what happens when the cell already holds an effect: `'raise'`, `'volume_column'` (XM/IT: put it in the volume column when that column has the exact same effect; AMS: an even volume into the cell's volume), `'free_channel'` (speed, tempo, jumps and other global effects: use the nearest channel with a free effect column) or `'second_column'` (ULT, IMF, DBM and MDL: put it in the cell's second effect column when that one is free; AMS, GDM and MED use the next free one of their four). Helpers return the channel they wrote to (`None` for the volume column):

```python
from nodmod import ULTSong, XMSong

xm = XMSong()
xm.set_effect(0, 0, 0, "481"); xm.set_effect(0, 1, 0, "481")        # vibratos on channels 0 and 1
xm.set_tempo(0, 0, 0, 140, if_occupied='free_channel')            # -> 2: channels 0 and 1 are busy
xm.set_volume_slide(0, 0, 0, -4, if_occupied='volume_column')     # -> None: d4 next to the cell's 481

ult = ULTSong()
ult.set_effect(0, 1, 4, "A04")
ult.set_tempo(0, 1, 4, 150, if_occupied='second_column')          # ULT: F96 in effect2
```

The volume column (XM, IT, MPTM; S3M, STM, STX and PTM hold only a volume, 0-64, 669 and FAR one of 0-15, MDL one of 1-255 and AMS one of 0-63) is written with `set_volume_column(…, command, value)`, which leaves the effect column alone, so a cell can carry both: for example `song.set_volume_column(0, 0, 8, 'vibrato_depth', 4)` next to a `Jxy` arpeggio. `Song.VOLUME_COLUMN_COMMANDS` lists the commands (`volume`, `panning`, volume slides, portamento, vibrato, panning slides) with their range in XM, IT, MPTM, S3M, STM, PTM, 669 and FAR (STX takes STM's `volume`, 0-64; MDL and AMS take only `volume`, in the ranges above); `None` empties the column.

To read effects back, `decode_effect(text, fmt)` (or `song.decode_effect(text)`, and `iter_effects(decoded=True)`) gives the command, the argument and its nibbles, the sub-command of extended effects (`Exy`, XM `Xxy`, S3M/IT `Sxy`), and what the effect does: its `name` as in `EFFECT_CODES` (`'speed'` or `'tempo'` for MOD/XM `Fxx` by value, `'surround'` or `'reverb'` for `S9x`, ...) and its `value`, such that `format_named_effect(fmt, name, value)` writes the same text (a pattern break with non-decimal digits, such as `D0A`, gives the row players compute and is written back in decimal digits, `D10`); `song.is_speed_effect(text)` / `song.is_tempo_effect(text)` know each format's commands.

## Tempo and Volume

`scale_tempo(factor)` plays the whole song `factor` times as fast: the starting tempo and every tempo command are multiplied (S3M/IT tempo slides too), speeds stay, so the same rows play and each lasts `1 / factor` as long. A tempo that would leave 32-255 raises `ValueError` and leaves the song unchanged. MOD files store no starting tempo, so a `Fxx` is written on the first row.

`scale_volume(factor, sample=... | instrument=... | channel=...)` makes one sample, instrument or channel louder or quieter. In MOD, XM and S3M a note plays at its sample's default volume unless the volume column or `Cxx` sets another, so both are scaled: for a sample, its default volume and every set-volume value that applies to its notes (followed through the order list, as each channel's instrument carries across rows); for a channel, the values in that channel, plus the default volume of samples only that channel plays, or a scaled volume written where an instrument number resets it. Volume slides are scaled with them, so fades keep their shape. IT has volume controls for this, which are scaled instead: the sample's or instrument's global volume, or the channel volume and its `Mxx` / `Nxy` commands.

Both return a list of notes on anything not scaled exactly, empty when everything was: values that reached the maximum (64 for volumes, so a factor above 1 can only raise volumes below it), cells that set the volume of other samples too when their pattern plays again, MOD notes with no free effect column, or a song whose duration did not scale by the factor (tempo slides and tempos held at the limits):

```python
song = load_song("music/catch_22.xm")
song.scale_tempo(1.1)                          # 10% faster
song.scale_volume(0.5, instrument=3)           # instrument 3 at half volume
notes = song.scale_volume(0.7, channel=0)      # XM: sample=(instrument, sample)
```

Tested by rendering with `openmpt123`, with only the scaled sample or channel audible, on 100 files of each format (the 32 to 88 per format and test where that sample or channel plays in the first minute): halving a sample gives a median level of 0.500 in every format, halving a channel 0.500 to 0.502 (MOD: 0.534, as MOD notes with no free effect column keep their volume).

## Rendering, Diffs and Dumps

ASCII dumps are available for every format, to a file or as a string (`to_ascii`):

```python
song.save_ascii("music/debug.txt")
```

Rendering can target mono or multi-channel output when `openmpt123` or a compatible `ffmpeg` build is available:

```python
song.render("music/render.wav", channels=2)
song.set_channel_enabled(1, False)       # MOD/XM/...: a mute kept in memory, honoured by render()
song.render("music/no_bass.wav")
```

`diff` lists what an edit changed:

```python
before = song.copy()
song.transpose(12, channels=[0])
for difference in before.diff(song):
    print(difference)                    # cell (pattern 0, channel 0, row 4) period: 'C-4' != 'C-5'
```

To check a layout edit, compare played rows with `musical_diff()`. It follows
instrument memory, compares sample data and ignores unused patterns. Try
[compaction](https://erodola.github.io/nodmod/compaction.html) on a copy to see which passes saved space.

```python
candidate = song.copy()
report = candidate.compact()
print(report.bytes_saved, report.skipped)
for change in song.musical_diff(candidate, max_differences=1):
    print(change.visit_idx, change.time_seconds, change.detail)
```

See [playback comparison](https://erodola.github.io/nodmod/comparison.html) for what the check covers.
Use [`song.split_stems()`](https://erodola.github.io/nodmod/stems.html) for synchronized stems or
[`concatenate_songs()`](https://erodola.github.io/nodmod/concatenation.html) to join songs of the same format.

Removing what a song does not use renumbers everything that refers to it:

```python
song.remove_unused_patterns(); song.remove_unused_instruments(); song.remove_unused_samples()
```

## Performance

Scanning a collection (load a file, then `get_song_duration()` and `get_used_samples()`) takes a median of 2-8 ms per file on one core, measured on the corpus above:

| format | load | length | used samples | files per minute |
|---|---|---|---|---|
| MOD | 3.4 ms | 2.0 ms | 1.4 ms | ~7,600 |
| XM | 3.4 ms | 2.1 ms | 0.6 ms | ~6,700 |
| S3M | 3.5 ms | 2.6 ms | 0.8 ms | ~7,700 |
| IT | 3.3 ms | 2.6 ms | 0.7 ms | ~5,100 |
| STM | 1.1 ms | 0.9 ms | 0.2 ms | ~22,000 |
| MTM | 2.8 ms | 3.0 ms | 2.1 ms | ~5,800 |

Sample data loaded from XM, PTM, DigiBooster Pro, Digitrakker, AMS and MED files, and compressed IT and MPTM samples, is decoded the first time it is read, so a scan that never looks at the audio never pays for it (lengths, `view()` and the used-sample queries do not decode). In the same way, patterns loaded in every format keep only the cells the file stores until `pattern.data` is first used: lengths, used samples, `iter_cells()`, `iter_effects()`, `to_ascii()`, `diff()`, `copy()` and saving an unchanged pattern read those cells directly. Reading every cell of the grid (for example `iter_rows()` over the whole song) builds each pattern's grid once. `detect_format` and `probe_file` read only the start of a file (its first 64 KiB and the headers it points to), except Digitrakker and AMS files, which `probe_file` checks by loading them. `benchmarks/scan.py FOLDER` measures your own collection (`--profile it` shows where the time goes). Songs pickle, so a scan spreads over cores with a process pool:

```python
from concurrent.futures import ProcessPoolExecutor
from nodmod import load_song

def scan(path):
    song = load_song(path)
    return path, song.get_song_duration(), song.get_used_samples()

# with ProcessPoolExecutor() as pool:          # one process per core
#     results = list(pool.map(scan, paths, chunksize=16))
```

`benchmarks/micro.py` times the library's core workflows without a module collection: the bundled modules, 32-channel songs built through the API in twelve formats, sample codecs, and the memory a loaded song takes per cell (`tracemalloc`). It reports the median of repeated runs, timed with the garbage collector off, plus a check value per case so a faster version can be seen to give the same results. One copy of the script times any checkout, so two versions can be compared (with the same Python, on a quiet machine; alternate the runs to even out drift):

```
python3 benchmarks/micro.py --src ../nodmod-old --json old.json      # --quick: a short run
python3 benchmarks/micro.py --src . --json new.json
python3 benchmarks/micro.py --compare old.json new.json --markdown   # old/new ratio per case
python3 benchmarks/micro.py --profile fx.s3m.iter_effects            # cProfile of one case
```

## Requirements

- Python 3.10 or later (tested on 3.10 to 3.14); no other packages (WAV, 8SVX and instrument files are read and written with the standard library)
- Optional: NumPy, to pass sample data as NumPy arrays
- Optional: `openmpt123` or `ffmpeg` for WAV rendering

## Project Status

nodmod reads, edits, writes and times 29 tracker formats. The same API covers cells, named effects, samples and playback timing. Each format also exposes its native features. We check song lengths and saved audio against independent playback (see “Timing & verification”). Formats not in the table above, and IT ADPCM-compressed samples, are not supported. Each release's changes, deprecations included, are listed in the [changelog](https://github.com/erodola/nodmod/blob/main/CHANGELOG.md).

## Contributing

Before starting on an issue, see [CONTRIBUTING.md](https://github.com/erodola/nodmod/blob/main/CONTRIBUTING.md): it explains how to check that nobody is already working on it.

Useful contributions include:

- bug reports with a module that loads, saves, times or renders wrong (`tests/test_local_corpus.py` runs the round-trip and length checks on a folder of your own files)
- bug fixes and behavioral cleanup
- round-trip and timing coverage for more files in any of the 29 formats
- better public examples and documentation
- support for more tracker operations and formats

Before sending a change, run the tests, the linter, the type checker and the docs build:

```bash
uv run --with pytest python -m pytest -q tests
uvx ruff check src tests benchmarks
uv run --with mypy==2.4.1 mypy src/nodmod
uv run --python 3.12 --with-requirements docs/requirements.txt sphinx-build -W --keep-going -b html docs docs/_build/html
```

A change to a loader or writer should also pass the oracle tier, `tests/test_oracle_openmpt.py`, on a folder of real modules in the formats it touches. It is left out of the default run; with `openmpt123` (libopenmpt) installed, run it with `-m oracle`:

```bash
NODMOD_ORACLE_DIR=~/modules uv run --with pytest python -m pytest -q -m oracle tests/test_oracle_openmpt.py
```

The gate compares each original with an untouched save, then compares the uncompacted save
with the result of default compaction. It checks every subsong's duration and streams
48 kHz, 16-bit stereo PCM twice, once through the first traversal and once through a repeat.
Both frame count and content must match. Reloading and compacting again must leave the bytes unchanged.

Each run covers up to 1,800 seconds (`NODMOD_ORACLE_FULL_SECONDS`) and each file up to
256 starts (`NODMOD_ORACLE_SUBSONGS`). Capped comparisons, unsupported inputs and unstable
originals are reported as skips. Use `-rsx` to see reasons and documented losses.
The 60-second `NODMOD_ORACLE_END_TIME` setting applies only to edit previews.
The suite also checks compressed samples, containers, edits and metadata.
`NODMOD_CORPUS_DIR` supplies a fallback folder shared with `tests/test_local_corpus.py`.

## Reference Material

Large collections of legal-to-study modules can be found at [The Mod Archive](https://modarchive.org/) and [Amiga Music Preservation](https://amp.dascene.net/).

Good players and editors for checking output include [XMPlay](https://www.un4seen.com/), [Qmmp](https://qmmp.ylsoftware.com/), and [MilkyTracker](https://milkytracker.org/downloads/).

## License

MIT License. See [LICENSE](https://github.com/erodola/nodmod/blob/main/LICENSE).
