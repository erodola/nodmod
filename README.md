# NodMOD

[![CI](https://github.com/erodola/nodmod/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/erodola/nodmod/actions/workflows/ci.yml?query=branch%3Amain)
[![Ruff](https://github.com/erodola/nodmod/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/erodola/nodmod/actions/workflows/lint.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/erodola/nodmod?sort=semver)](https://github.com/erodola/nodmod/releases/latest)
[![Python versions](https://img.shields.io/pypi/pyversions/nodmod)](https://pypi.org/project/nodmod/)
[![License](https://img.shields.io/pypi/l/nodmod)](https://pypi.org/project/nodmod/)
[![Last Commit](https://img.shields.io/github/last-commit/erodola/nodmod)](https://github.com/erodola/nodmod/commits/main)
[![Formats](https://img.shields.io/badge/formats-MOD%20%7C%20XM%20%7C%20S3M%20%7C%20IT%20%7C%20STM%20%7C%20STX%20%7C%20MTM%20%7C%20669%20%7C%20DIGI%20%7C%20OKT%20%7C%20SFX%20%7C%20PTM%20%7C%20FAR%20%7C%20STP%20%7C%20ULT%20%7C%20IMF%20%7C%20MPTM%20%7C%20DBM%20%7C%20MDL%20%7C%20AMS-4c8bf5)](https://github.com/erodola/nodmod)

NodMOD is a Python library for reading, editing, and writing tracker modules.

It currently focuses on these classic formats:

- MOD
- XM
- S3M
- IT
- STM (Scream Tracker 2)
- STX (Scream Tracker Music Interface Kit)
- MTM (MultiTracker)
- 669 (Composer 669 and UNIS 669)
- DIGI (DigiBooster 1.x)
- OKT (Oktalyzer)
- SFX (SoundFX 1.x and 2.0, MultiMedia Sound)
- PTM (PolyTracker)
- FAR (Farandole Composer)
- STP (Soundtracker Pro II)
- ULT (UltraTracker)
- IMF (Imago Orpheus)
- MPTM (OpenMPT)
- DBM (DigiBooster Pro)
- MDL (Digitrakker)
- AMS (Velvet Studio and Extreme's Tracker)

The project is built around direct programmatic editing. You load or create a song, manipulate patterns, notes, samples, instruments, and effects in Python, then save the result back to disk.

## What It Does

- Load MOD, XM, S3M, IT, STM, STX, MTM, 669, DigiBooster, Oktalyzer, SoundFX, PolyTracker, Farandole, Soundtracker Pro II, UltraTracker, Imago Orpheus, OpenMPT, DigiBooster Pro, Digitrakker, Velvet Studio and Extreme's Tracker files (including IT compressed and stereo samples, and S3M Adlib instruments)
- Save edited or newly created MOD, XM, S3M, IT, STM, STX, MTM, 669, DigiBooster, Oktalyzer, SoundFX, PolyTracker, Farandole, Soundtracker Pro II, UltraTracker, Imago Orpheus, OpenMPT, DigiBooster Pro, Digitrakker, Velvet Studio and Extreme's Tracker files
- Create, duplicate, resize, clear, and reorder patterns; transpose a song, pattern, channel or instrument (`transpose`)
- Edit notes, effects, rows, channels, samples, and XM, IT, MPTM, IMF, DBM, MDL and AMS instruments and their envelopes; notes, effects and sample numbers are checked as they are written
- Write effects by name (`set_vibrato`, `set_volume_slide`, `set_reverb`, ...) in each format's own syntax, and decode them (`decode_effect`)
- Import and export WAV samples at their original pitch (every format; IT keeps stereo), and replace a sample's audio in place (`replace_sample`)
- Read and write sample data as integers or normalized floats, the same way in every format, with NumPy arrays or without NumPy (`get_sample_pcm`, `set_sample_pcm`, `sample.to_numpy()`)
- Remove unused patterns, instruments and samples, renumbering everything that refers to them
- Compare two songs field by field and cell by cell (`diff`)
- Make a sample, instrument or channel louder or quieter, or the whole song faster or slower (`scale_volume`, `scale_tempo`)
- Mute a channel without deleting its notes, in every format (`set_channel_enabled`)
- Load, probe and save modules in memory: from and to binary file objects (`io.BytesIO`, ZIP members, HTTP bodies) or bytes (`load_song_from_bytes`, `probe_bytes`, `song.to_bytes()`)
- Export human-readable ASCII dumps for inspection
- Compute playback timing: played rows, row timestamps, and song durations, following each tracker's rules
- Render modules to WAV through external tools when available
- Validate/sanitize sample-loop metadata before strict saves (`validate_samples`, `sanitize_samples`, `save(..., validate_samples=True)`), in every format but XM, IT and MPTM (`Sample.validate_loop` / `sanitize_loop` work everywhere)

## Installation

From PyPI (recommended):

```bash
uv add nodmod
```

or:

```bash
pip install nodmod
```

Verify with:

```bash
source .venv/bin/activate  # macOS/Linux
# OR
.venv\Scripts\activate     # Windows

python -c "import nodmod; print('nodmod installed successfully!')"
```

For development from source:

```bash
git clone https://github.com/erodola/nodmod.git
cd nodmod
uv venv
uv pip install -e .
```

## Quick Start

```python
from nodmod import load_song

song = load_song("music/spice_it_up.mod")   # MOD, XM, S3M, IT, STM, STX, MTM, 669, DIGI, OKT, SFX, PTM, FAR, STP, ULT, IMF, MPTM, DBM, MDL or AMS, detected from the file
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

## Indices and coordinates

- **Sequence position vs pattern.** `song.pattern_seq` is the order list: position `i` plays stored pattern `pattern_seq[i]`. Cell functions (`set_note`, `set_effect`, `get_note`, the effect helpers) take a *sequence position* and edit the stored pattern behind it, so every position that plays the same pattern changes too. `add_pattern()` appends a new pattern *and* a new sequence position and returns the pattern's index in `song.patterns`; `insert_pattern()` and `duplicate_pattern()` copy an existing pattern.
- **Argument order.** Writers take `(sequence_idx, channel, row, ...)`: `set_note`, `set_effect`, `clear_note` and every effect helper. Readers take `(sequence_idx, row, channel)`: `get_note`, `get_note_raw`. The `*_rc` variants (`set_note_rc`, `set_effect_rc`, `clear_note_rc`, `get_note_rc`) all take `(sequence_idx, row, channel)`. Passing `channel=` and `row=` by name works everywhere and avoids mix-ups.
- **Index bases.** Sequence positions, channels and rows are 0-based. Sample and instrument numbers are 1-based, as in trackers (`0` in a cell means "none"); `song.samples[0]` is sample 1.
- **Notes.** A cell's `period` field holds the note name (`"C-5"`, or `"off"` / `"cut"` / `"fade"`). `set_note` accepts lower case and checks the note against the format's range: MOD, DIGI and SFX `C-2`-`B-8` (SFX also `stp` and `brk`), XM `C-1`-`B-8` and `off`, S3M and PTM `C-0`-`B-9` and `off` (a note cut in PTM), IT and MPTM `C-0`-`B-9`, `off`, `cut` and `fade`, MTM `C#3`-`D#8`, 669 `C-3`-`D#8`, FAR `C-3`-`B-8`, STP `C#2`-`B-9`, ULT `C-2`-`B-9`, IMF `C-1`-`B-9` and `off`, DBM `C#1`-`B-9` and `off`, MDL `C-0`-`B-9` and `off`, AMS `C-0`-`B-9` (Extreme's Tracker files `C-2`-`B-9`) and `off`, OKT `C-4`-`B-6`, STM `C-0`-`B-5`, STX `C-0`-`B-9`. MOD, XM, IT, MPTM, MTM, 669, DIGI, OKT, SFX, PTM, STP, ULT, IMF and DBM share one octave numbering, where `C-5` is the note that plays a sample at its base rate (ProTracker calls it `C-2`, FastTracker 2 `C-4`). S3M uses Scream Tracker 3's numbers, where that note is `C-4` (MDL and AMS number notes the same way), and STM and STX the octaves Scream Tracker 2 stores, where it is `C-2` (both are `C-5` in MOD's numbering). So formats that share cells can number notes differently: `Composer669Song` uses S3M's cells, yet its `C-5` is an S3M `C-4`.
- **Sample pitch.** Each format tunes samples differently: MOD by `finetune` (-8 to 7 eighths of a semitone; `C-5` plays at `MODSong.NTSC_SR` = 8287 Hz), XM by `relative_note` and `finetune` (1/128 semitone; `C-5` plays at 8363 Hz when both are 0), S3M by `c2spd` (the rate of ST3's `C-4`), PTM by `c2spd` (the rate of its `C-4`, PolyTracker's "C4 speed"), ULT by `c2spd` (the rate of its `C-4`; version 4 files store it, older ones play at 8363 Hz) and a `finetune` in 32768ths of a semitone, IT and IMF by `c5speed` (the rate of `C-5`), DBM by `rate` (`C-5` plays at `rate * 8303 / 8363` Hz), MDL by `rate` (the rate of its `C-4`), AMS by `rate` (the rate of its `C-4`), `relative_note` and `finetune` (ProTracker's eighths of a semitone), STM and STX by `c2spd` (the rate of their `C-2`), MTM, DIGI and SFX by `finetune` in MOD's eighths of a semitone (MTM's `C-5` plays at 8363 Hz, DIGI's and SFX's at MOD's rate), STP at MOD's rate with a `finetune` in 16ths of a semitone (-16 to 15, stored in version 2 files only). 669, FAR and OKT samples have no tuning of their own: 669 plays `C-5` at 8363 Hz, FAR `C-4` (Farandole's octaves; `C-5` in MOD's numbering) at 8363 Hz, and OKT at MOD's rate with finetune 0. `load_sample` sets these from the WAV's rate, so `C-5` (`C-4` in S3M, PTM, ULT, MDL and AMS, `C-2` in STM and STX; FAR resamples to 8363 Hz) plays a loaded WAV at its own pitch.
- **Effect values are hexadecimal**, as in trackers: `T96` is tempo 150, `A06` is speed 6. The named helpers take plain integers and write the hex text for you.
- **Panning.** The panning effect helper (`set_panning`) takes 0-255 in every format. Header and sample settings use each format's own scale: IT channel, sample and instrument panning 0-64; XM sample panning 0-255.
- **Global effects.** Speed, tempo, jumps, breaks, pattern loops and delays, and global volume act on the whole song (`Song.GLOBAL_EFFECTS` lists them per format). `set_note` without an `effect` keeps the cell's effect; `clear_channel_notes` keeps global effects; the effect helpers refuse to replace a global effect with a different command.
- **Removing samples and instruments.** IT `remove_sample` / `remove_instrument` empty the slot and keep the numbering, so other references stay valid. To drop what the song does not use, call `remove_unused_patterns()`, then `remove_unused_instruments()` (XM, IT, MPTM, IMF, DBM, MDL and AMS), then `remove_unused_samples()`: each renumbers the rest and the references to them (order list, notes, sample maps and keyboards) and returns the old-to-new numbers.
- **Sample files.** `load_sample` / `save_sample` read and write WAV files, given as a path, an `os.PathLike` or a binary file object, in every format (8/16/24/32-bit PCM and 32/64-bit float, any number of channels, RIFF or RF64); their arguments follow each format's structure: MOD `load_sample(fname, sample_idx)`, XM `load_sample(instrument_idx, fname)` (samples live inside instruments), S3M `load_sample(fname, sample_idx=None, name=None)`, IT and MPTM `load_sample(fname, name=None)` (returns the new sample's number), IMF, MDL and AMS `load_sample(instrument_idx, fname, name=None)` (returns the sample's number within the instrument), DBM `load_sample(fname, name=None, *, instrument_idx=None)` (an instrument's one sample; returns the instrument's number). `replace_sample` puts new audio (a WAV or a sample object) into an existing sample and keeps its name, volume and whatever plays it, and by default its loop (`keep_loop`); `keep_tuning=True` also keeps its tuning.
- **Editing cells directly.** `song.patterns[p].data[channel][row]` is the stored note object; changing it skips the checks `set_note` makes, and needs `song.invalidate_caches()` afterwards so resolved views (sample and instrument memory) see the change. `save()` reports cells it cannot write by pattern, row and channel.
- **Iterating.** `iter_cells()`, `iter_rows()` and `iter_effects()` walk the order list, so a pattern played at several positions is visited once per position (each view has `sequence_idx` and `pattern_idx`). `sequence_only=False` visits every stored pattern once instead (`sequence_idx` is `-1`). `iter_playback_rows()` follows what actually plays, jumps and loops included; with `include_cells=True` each row carries its cells, with sample and instrument memory followed in played order. ULT, IMF, DBM and MDL cells have a second effect column: `CellView.effect2` holds it (None in other formats), and `iter_effects()` gives one view per column, the second with `column='effect2'`. AMS cells have four: `CellView.effect3` and `effect4` hold the third and fourth (None in other formats).
- **Muting.** `clear_channel_notes(ch)` edits the patterns. `set_channel_enabled(ch, False)` mutes a channel reversibly, keeping its notes: IT, MPTM, S3M, FAR, IMF and MDL store the mute in the file (in S3M and FAR a muted channel's effects stop too, so its speed, tempo and jump commands no longer count); the other formats have no such flag, so the mute is kept in memory, `render()` leaves the channel's notes out (its speed, tempo and jump effects still play), and `save()` writes every note. `mute_channel` is a deprecated alias of `clear_channel_notes`.

## Core Model

At a high level, the library exposes a small set of central objects:

- `MODSong` for MOD modules
- `XMSong` for XM modules
- `S3MSong` for S3M modules
- `ITSong` for IT modules
- `STMSong` for Scream Tracker 2 modules (S3M's cells and samples, STM's limits)
- `STXSong` for Scream Tracker Music Interface Kit modules (STM's music in S3M's file layout)
- `MTMSong` for MultiTracker modules (MOD's cells and samples, MTM's layout)
- `Composer669Song` for Composer 669 and UNIS 669 modules (S3M's cells and samples, 669's limits)
- `DIGISong` for DigiBooster 1.x modules (MOD's cells and samples, DigiBooster's layout)
- `OKTSong` for Oktalyzer modules (MOD's cells and samples, Oktalyzer's layout)
- `SFXSong` for SoundFX modules (MOD's cells and samples, SoundFX's effects and layout)
- `PTMSong` for PolyTracker modules (S3M's cells and samples, ProTracker's effect letters, PolyTracker's layout)
- `FARSong` for Farandole Composer modules (S3M's cells and samples, Farandole's effects and layout)
- `STPSong` for Soundtracker Pro II modules (MOD's cells and samples, with `STPNote` and `STPSample`; Soundtracker Pro II's effects and layout)
- `ULTSong` for UltraTracker modules (S3M's samples, `ULTNote` cells with two effect columns, ProTracker's effect letters, UltraTracker's layout)
- `IMFSong` for Imago Orpheus modules (instruments with sample maps and envelopes, `IMFNote` cells with two effect columns, Imago Orpheus's effect letters)
- `MPTMSong` for OpenMPT modules (everything `ITSong` offers, plus several order lists, `MPTMSequence`, and OpenMPT's tempo modes, time signatures and swing)
- `DBMSong` for DigiBooster Pro modules (instruments with one sample each and envelopes, `DBMNote` cells with two effect columns, several songs as `DBMSequence`)
- `MDLSong` for Digitrakker modules (instruments whose samples play note ranges, shared envelopes, `MDLNote` cells with a volume and two effect columns)
- `AMSSong` for Velvet Studio and Extreme's Tracker modules (instruments with note maps and envelopes, `AMSNote` cells with a volume and four effect columns)
- `Pattern` for pattern data
- `Note`, `XMNote`, `S3MNote`, `ITNote`, `STPNote`, `ULTNote`, `IMFNote`, `DBMNote`, `MDLNote` and `AMSNote` for note cells
- `Sample`, `XMSample`, `S3MSample`, `ITSample`, `STPSample`, `IMFSample`, `DBMSample`, `MDLSample` and `AMSSample` for waveform data
- `Instrument` for XM instruments and sample maps
- `ITInstrument` and `ITEnvelope` for IT (and MPTM) instruments, keyboard maps, and envelopes
- `IMFInstrument` and `IMFEnvelope` for IMF instruments, sample maps, and envelopes
- `DBMInstrument` and `DBMEnvelope` for DBM instruments and envelopes
- `MDLInstrument` and `MDLEnvelope` for MDL instruments and envelopes
- `AMSInstrument` and `AMSEnvelope` for AMS instruments, note maps and envelopes

The API is intentionally close to tracker structure rather than trying to hide it behind a higher-level composition DSL.

## Format Notes

- MOD notes reference samples directly.
- MOD songs have 4 channels (ProTracker), or 1 to 32 in multi-channel modules tagged `xCHN`, `xxCH` / `xxCN`, `TDZx`, `FLT8`, `OKTA` / `OCTA`, `CD61` / `CD81` (written by FastTracker, TakeTracker, StarTrekker, Oktalyzer, Octalyser). `n_channels` gives the count, and `add_channel` / `remove_channel` / `set_n_channels` change it. A file is saved with the tag it was loaded with as long as that tag still names the channel count; otherwise 4 channels are saved as `M.K.` and others as `6CHN`, `12CH`, and so on. ProTracker itself plays only 4-channel modules.
- 15-sample Soundtracker modules (Ultimate Soundtracker and the Soundtrackers after it) have no format tag; nodmod recognizes them by checking that their header and patterns hold valid values, and guesses which version wrote them (`soundtracker_version`), since versions read some effects differently (Ultimate Soundtracker has only `1xy` arpeggio and `2xy` pitch bend; later ones read `Dxy` as a volume slide). Cells keep the effects as stored, and timing uses what they mean in that version, with the header's CIA tempo (`soundtracker_tempo`). They are saved back as 15-sample modules (`n_sample_slots == 15`); `convert_to_31_samples()` rewrites one as a ProTracker `M.K.` module that plays the same.
- MOD read APIs (`get_note`, `iter_cells`, `iter_rows`, `get_used_samples`) resolve sample-memory semantics by default: note rows with sample `00` inherit the last latched sample in the same channel.
- In MOD, sample-only rows (sample set with empty note) are valid and update that channel's latched sample for later note rows.
- MOD sample slots expose loop safety helpers (`Sample.validate_loop`, `Sample.sanitize_loop`, `MODSong.validate_samples`, `MODSong.sanitize_samples`) and `save(..., validate_samples=True)` for strict pre-save validation. MTM, DIGI, OKT, SFX and STP share them, and S3M (and STM, STX, 669, PTM, FAR and ULT) has the same sample-bank calls (`validate_samples`, `validate_sample_loop`, `sanitize_samples`, `copy_samples_from`, `keep_sample`), with these formats' loop rules: a loop is on when its length is above 0, and in S3M and STX it must end at frame 2 or later to play.
- `get_sample_duration` gives how long a sample plays, in seconds, at a note (by default the note `get_sample_rate` refers to): MOD and IT `(sample_idx, period='C-5')` (MTM, DIGI, OKT, SFX, STP, MPTM and DBM too; DBM's `sample_idx` is the instrument's number), XM and IMF `(inst_idx, sample_idx, period='C-5')`, MDL and AMS `(inst_idx, sample_idx, period='C-4')`, S3M `(sample_idx, period=None)` (`C-4`, also in PTM, FAR and ULT; STM and STX `C-2`, 669 `C-5`). A rate of 0 plays at 8363 Hz, S3M and STX rates under 1024 Hz at 1024 Hz, and IT rates under 256 Hz at 256 Hz.
- Use `get_note_raw(...)` (and `resolved=False` where available) when you need exact raw MOD cell sample nibbles.
- XM notes reference instruments, and instruments contain samples.
- What an XM file stores after its last sample (OpenMPT's extension chunks: song message, MIDI configuration, pattern and channel names, plugin settings, and instrument and song properties) is kept as stored and saved back after the samples. If the song's instrument count changes, the per-instrument properties are dropped, with a warning.
- S3M notes reference sample / instrument slots directly for PCM modules.
- IT notes reference instruments in instrument mode (`ITSong.uses_instruments`, used by most IT files) and samples directly in sample mode. Each `ITInstrument.keyboard` entry maps one of the 120 notes (`C-0` to `B-9`) to a `(note, sample_idx)` pair.
- IT cells can hold note off (`off`), note cut (`cut`), and note fade (`fade`); the volume column uses `vol_cmd`/`vol_val` like XM, with IT's command letters (see `ITNote`).
- XM, S3M, and IT read APIs (`get_note`, `iter_cells`, `iter_rows`, `get_used_samples`, and XM `get_used_instruments`) resolve instrument memory by default: a note cell without an instrument (`0`) reports the instrument last latched on that channel. Key-off (`off`), IT note cut and fade, and empty cells never take the latched instrument; instrument-only cells update it. Pass `resolved=False`, or use `get_note_raw(...)`, for the stored cell values.
- Resolved results are cached and refreshed by every nodmod mutator; if you edit `pattern.data` directly, call `song.invalidate_caches()` afterwards.
- MOD sample slots are 1-based in the public API.
- XM instrument indices and XM sample indices are 1-based in the public API.
- S3M sample slots are 1-based in the public API.
- IT instrument and sample indices are 1-based in the public API.
- Pattern order and pattern storage are separate concepts, as they are in tracker files.

Current S3M scope:

- PCM S3M modules are supported for load, edit, save, and round-trip tests.
- Samples are edited with the same calls as in the other formats: `load_sample` / `save_sample` (WAV; stereo is mixed to mono), `load_sample_from_raw`, `remove_sample`, `set_sample_name` / `_volume` / `_loop` / `_rate`; the song with `set_default_speed` / `set_default_tempo` and `set_default_channel_panning`.
- Adlib (OPL2 FM) instruments load and save as stored: `sample.is_adlib` is True, `sample.opl_registers` holds the 12 OPL2 register bytes (`instrument_type` 2 for melody, 3-7 for drums), and `volume`, `c2spd`, `name` edit as for PCM samples. They have no waveform, so sample-data calls (`set_sample_pcm`, `save_sample`, ...) refuse them. Patterns, timing and analysis treat them like any instrument, and `render()` plays them through the external renderer's OPL emulation, which plays melody instruments only.

Current IT scope:

- IT modules load and save with their header, order list, song message, edit history, MIDI configuration, pattern and channel names, instruments (IT 2.x and IT 1.x layouts; always saved in the IT 2.x layout), samples, and patterns.
- IT 2.14 / 2.15 compressed samples and stereo samples are decoded (`ITSample.waveform`, plus `waveform_right` for stereo). Samples are saved uncompressed, so saved files can be larger than the originals.
- Order entries that refer to a pattern that is not stored are kept and skipped during traversal and playback. `+++` entries and the orders after the first `---` (subsongs) are kept when the order list is edited.
- OpenMPT's extension data after the samples and patterns (instrument and song properties, such as playback-compatibility settings) is kept as stored and saved back at the end of the file. If the song's instrument count changes, the per-instrument part no longer fits and is dropped, with a warning. Other data nodmod does not model (such as ModPlug plugin settings before the first pattern or sample) is reported in `ITSong.load_warnings` and not saved.
- Read APIs, instrument memory, used-resource scans (sequence and reachable scope), and note editing work.
- Editing API: channels (`add_channel`, `remove_channel`, `set_channel_enabled`, `set_default_channel_panning`, ...), patterns (`resize_pattern` up to 1024 rows, `clear_pattern`), song settings (`set_default_speed`, `set_default_tempo`, `set_instrument_mode`), samples (`load_sample` / `save_sample` for WAV, `load_sample_from_raw`, loops and sustain loops, volume, panning, C-5 rate, auto-vibrato) and instruments (`new_instrument`, keyboard maps, volume / panning / pitch envelopes, new note action, filter, fadeout, copying between songs).
- As in Impulse Tracker, a cell whose instrument maps its note to no sample is ignored, effects included. Effect command bytes past `Z` (meaningless in IT, but stored by some trackers) load as private-use characters (`U+E000` + command) so they save unchanged.
- ADPCM-compressed samples (a rare ModPlug extension) are rejected explicitly.

Current STM scope (Scream Tracker 2):

- `STMSong` has S3M's cells and samples with Scream Tracker 2's limits (it is not an `S3MSong` since 1.1.7: S3M's channel table, header fields and `set_default_channel_panning` are not there): 4 channels, 31 8-bit samples, up to 64 patterns of 64 rows, notes `C-0`-`B-5`, effects `A`-`J` (S3M's letters; `K`-`O` load and save but do nothing). Cells, samples and the editing API are S3M's; adding channels and 16-bit samples are refused (`load_sample` and `replace_sample` reduce a 16-bit WAV to 8 bits; a WAV above 65535 Hz is resampled to 65535 Hz, and its name is cut to the 12 characters an STM sample header stores).
- `Axy` sets both the speed (`x`) and the tick length, which Scream Tracker 2 works out from both digits (`A60`, the default, plays at about 125 BPM; `nodmod.playback.st2_tempo(0x60)` gives the tempo). There is no tempo command: `set_tempo`, `set_default_tempo` and `scale_tempo` raise `NotImplementedError`; `set_speed(..., ticks)` writes `Ax0` and `set_default_speed` changes the header's `tempo_byte`.
- Files from Scream Tracker 2.0-2.1 (`version_minor` below 21) store `Axy` and `tempo_byte` as decimal digits; cells keep the stored byte, and the helpers write it the way the file's version reads it.
- `Bxx` jumps when the pattern ends (or at the pattern's first `Cxx` break), not at once.

Current STX scope (Scream Tracker Music Interface Kit):

- `STXSong` is Scream Tracker 2 music stored in Scream Tracker 3's file layout (S3M packed patterns and sample headers), as STM2STX wrote it (not an `STMSong` or `S3MSong` since 1.1.7): STM's channels, patterns, effects, timing and editing API, with `Axy` always read as hex, notes `C-0`-`B-9`, volumes stored only when set and up to 96 8-bit samples. STX files are often named `.stm`; `load_song` and `probe_file` tell them apart by content, and `STMSong().load` refuses them with a message naming `STXSong`.
- Effects are read from the command byte's low four bits, volumes above 64 play as 64, and cells on channels past the fourth are ignored. Unchanged patterns and sample headers save back as stored, in either STM2STX pattern format (1.0, with a size before each pattern, or 1.1).

Current MTM scope (MultiTracker):

- `MTMSong` has MOD's cells and samples with MTM's file layout: 1-32 channels, 63 samples (8- or 16-bit), up to 256 patterns of 1-64 rows, notes `C#3`-`D#8` (MOD's octave numbers), ProTracker's effects. Cells, samples and the editing API are MOD's; each channel also has a starting panning (`channel_panning`, 0-15; `set_default_channel_panning(ch, 0-255)`), and the song message is `message`. There is no restart position. It is not a `MODSong` (since 1.1.7): MOD's own calls (format tag, Soundtracker conversion, restart position, period tables, 8-bit byte helpers) are not there.
- MultiTracker does not play `8xx` (`set_panning` writes `E8x`), `E0x`, `E3x`, `E4x`, `E6x` pattern loops, `E7x` or `EFx`: they load and save, and the timing ignores them. ProTracker's break-on-delayed-row and `Bxx`-after-`Dxx` quirks do not apply.
- In MultiTracker, speed commands reset the tempo to 125 and tempo commands the speed to 6. nodmod applies this rule to files that have both kinds of command but never on the same row. `scale_tempo` first writes those implied commands out as `Fxx` (which plays the same), so they scale too.
- Patterns are stored as tracks that patterns share; saving stores each distinct track once, so saved files are often smaller. Every pattern has the same number of rows: `rows_per_pattern` (64 in files MultiTracker writes) and `set_rows_per_pattern(n)`, which resizes them all (`resize_pattern` is refused). Samples of 2 bytes or less are saved empty, as players read no data for them.
- 16-bit samples load and save as `array('h')` waveforms (`set_sample_pcm` takes 8- or 16-bit data). Cells name samples 1-63; sample headers past the 63rd, which no cell can play, are kept as stored. No file tested uses these three variants.

Current 669 scope (Composer 669 and UNIS 669):

- `Composer669Song` has S3M's cells and samples with 669's limits (it is not an `S3MSong` since 1.1.7; see STM): 8 channels, 64 unsigned 8-bit samples with names of up to 12 characters (no volume or rate of their own: they play at 8363 Hz, and `load_sample` resamples a WAV to it), up to 128 patterns of 64 rows and 128 orders, notes `C-3`-`D#8` (MOD's octave numbers). Cells, samples and the editing API are S3M's, with these rules: a note always has a sample and a volume, a cell can hold a volume alone, and volumes are 0-15 (`set_volume`, `set_note(..., volume=)`; `scale_volume` stops at 15).
- Effects are a letter and one hex digit, `A00`-`A0F`: `A`/`B` portamento up/down, `C` tone portamento, `D` frequency adjust, `E` vibrato, `F` speed; UNIS 669 (`signature == 'JN'`) adds `G00`/`G01` balance slides and `H` retrigger. `I`-`P` load and save but do nothing.
- Each pattern starts at its own speed and ends after its break row, both stored in the header: `get_pattern_speed` / `set_pattern_speed(seq, 1-15)` and `get_break_row` / `set_break_row(seq, 0-63)`. The tempo is fixed (31.2 ticks a second, as at tempo 78), so `set_tempo`, `set_default_speed` and `scale_tempo` are refused, and there are no jump or break commands.
- The song message is three lines of 36 characters (`message`); its first line is the title (`songname`). The restart position is `restart_position`.
- Bytes the player ignores (in empty cells, after the order list's end) are saved back unchanged.

Current DigiBooster scope (DigiBooster 1.x, `.digi`):

- `DIGISong` has MOD's cells and samples with DigiBooster's layout: 1-8 channels, 31 8-bit samples of up to 4 GB, up to 256 patterns of 64 rows, ProTracker's notes and effects. Cells, samples and the editing API are MOD's (it is not a `MODSong`, see MTM); there is no restart position. Patterns are packed when `pack_patterns` is True (the loaded file's choice is kept).
- DigiBooster's own commands load and save: `E3x` plays the sample backwards, `E40` stops it (`decode_effect` names it `stop_sample`, and `set_vibrato_waveform` refuses waveform 0), `E8x` is the high byte of the next `9xx` sample offset; `8xx` is its "robot" effect, not a panning, so `set_panning` is refused.
- Timing follows ProTracker without its MOD-only quirks (break on a delayed row, `Bxx` after `Dxx`), and a pattern loop does not start while another channel's loop is running. `DIGISong` refuses DigiBooster Pro (`.dbm`) files with a message pointing to `DBMSong` (`load_song` loads them as DBM).

Current Oktalyzer scope (`.okt`, `.okta`):

- `OKTSong` has MOD's cells and samples with Oktalyzer's layout (it is not a `MODSong`, see MTM): 4 hardware channels, each of which can be split in two (4-8 channels; `set_channel_split(hardware_channel, split)`, `channel_split`), 36 8-bit samples with a `sample_type` (0 split channels, 1 unsplit, 2 both; `set_sample_type`), patterns of 1-128 rows, notes `C-4` to `B-6` with a sample. There is no song title, restart position or tempo command.
- Effects are Oktalyzer's command numbers written in base 32 (`0`-`V`) with a byte: `1`/`2` portamento, `A`/`B`/`C` arpeggios, `D`/`U`/`L`/`H` note slides, `F` filter, `P` position jump, `R` release, `S01`-`S1F` speed and `V00`-`V40` volume (`V4x`-`V7x` slides). `set_speed`, `set_volume`, `set_position_jump` and `scale_volume` write them; the tempo is fixed at 125 BPM.
- Timing: `Sxx` sets the speed and `Pxx` jumps; orders past the patterns the file stores are skipped. Samples keep their stored data and header length while unchanged (a header can store an odd length); a new or changed sample of odd length gets a zero byte at its end, since Oktalyzer stores whole words.

Current SoundFX scope (SoundFX 1.x and 2.0, MultiMedia Sound; `.sfx`, `.sfx2`):

- `SFXSong` has MOD's cells and samples with SoundFX's layout (it is not a `MODSong`, see MTM): 4 channels, 64-row patterns, 15 samples (SoundFX 1.x, `SONG`) or 31 (SoundFX 2.0, `SO31`; `SFXSong(31)`, `convert_to_31_samples()`, `n_sample_slots`) of up to 128 KB (131070 bytes without a loop; loops are whole words, at least 4 bytes), a restart position (`restart_position`, `get_restart_position`, `set_restart_position`) and no song title.
- Effects are SoundFX's own: `1xy` arpeggio, `2x0` / `20y` portamento down / up, `3xx` / `4xx` filter on / off, `5xx` / `6xx` raise / lower the volume from the sample's, `7xy` / `8xy` note slides (`x` semitones at speed `y`) and `9xy` (an automatic slide). `set_arpeggio` and `set_portamento` write them; `decode_effect(..., 'sfx')` names the others. Two cells fill the whole cell and are notes in nodmod: `'stp'` stops the note and `'brk'` ends the pattern (`set_pattern_break(seq, channel, row, 0)` writes it; a break always goes to row 0). Neither takes a sample or an effect, and `clear_channel_notes` keeps a channel's breaks. `scale_volume` scales `5xx` / `6xx` with the sample's volume.
- Timing: every row lasts 6 ticks, and the header's timer value gives the tempo (`14565 * 122 / timer`, 122 BPM by default; `set_default_tempo` and `scale_tempo` change it); there is no speed or tempo command. The "Operation Stealth" conversions whose first sample is `BASSE2.AMI` or `PRA1.AMI` read `brk` cells as `stp`.
- Bytes the player ignores (in special cells, sample data past the played length, after the samples) are saved back unchanged.

Current PolyTracker scope (`.ptm`):

- `PTMSong` has S3M's cells (a note, a sample 1-255, a volume column 0-64 and an effect) and samples (`c2spd`, 8- or 16-bit) with PolyTracker's layout: 1-32 channels (`add_channel`, `remove_channel`, each with a starting panning: `set_default_channel_panning`, 0-255 in 16 steps), up to 128 patterns of 64 rows, 256 orders and 255 samples. Loops can be forward or ping-pong (`set_sample_loop(..., loop_type='pingpong')`, `get_sample_loop_type`). There is no restart position.
- Effects use ProTracker's letters `0`-`F`, but portamento and volume slides work as in S3M: `1Fx` / `2Fx` are fine portamentos, `1Ex` / `2Ex` extra fine ones and `AxF` / `AFy` fine volume slides; `E8x` sets the panning. PolyTracker's own commands follow: `Gxx` global volume (0-64), `Hxy` retrigger with volume change, `Ixy` fine vibrato, `Jxy` / `Kxy` note slides up / down, `Lxy` / `Mxy` the same retriggering the note and `Nxx` a sample offset played backwards. `decode_effect(..., 'ptm')` names them.
- Timing: `Bxx`, `Dxx` (a decimal row), `E6x`, `EEx` and `Fxx` (speed below `F20`, tempo from it) play as in ProTracker, without its MOD-only quirks. The file stores no starting speed or tempo: a song starts at speed 6 and tempo 125, and `set_default_speed` / `set_default_tempo` write `Fxx` on its first row, as in MOD.
- A loop plays one frame shorter than the end PolyTracker stores; `repeat_len` is the loop that plays, and nodmod stores a new loop's end one frame later to match. Unchanged patterns, cells and samples are saved back byte for byte, with what the player ignores (commands past `N`, volumes over 64, header bytes).

Current Farandole Composer scope (`.far`):

- `FARSong` has S3M's cells and samples with Farandole's layout: 16 channels (each with a starting panning, `set_default_channel_panning`, 0-255 in 16 steps, and an on/off switch, `set_channel_enabled`), up to 254 patterns that orders can name (files hold 256) of 2-256 rows (`add_pattern(n_rows)`, `resize_pattern`), 255 orders with a restart position, and 64 samples (8- or 16-bit, forward loops). A note (`C-3` to `B-8`, Farandole's octaves) always has a sample; a cell's volume is 0-15 and can stand alone. Samples have no rate of their own: `C-4` plays them at 8363 Hz (`load_sample` resamples to it), and a sample's volume (0-64) is stored in steps of 4 (`scale_volume` keeps them so; a cell volume `v` plays as `v * 64 / 15`). The song message is kept in lines of 132 characters.
- Effects are a command and one hex digit, written `X0Y`: `10y` / `20y` fine pitch slides, `30y` portamento over `y` rows, `40y` retrigger, `50y` / `60y` vibrato depth / speed, `70y` / `80y` volume slides, `90y` sustained vibrato, `A0y` volume portamento, `B0y` panning, `C0y` note offset, `D0y` / `E0y` fine tempo and `F0y` speed. `decode_effect(..., 'far')` names them.
- Timing: every Farandole file plays at a fixed tempo (32 ticks a second, as at tempo 80), so only the speed changes (`set_default_speed`, `F0y`); `set_default_tempo`, `set_tempo` and `scale_tempo` are refused. A pattern's stored break row ends it one row early when a channel has a free effect column for the break; a resized pattern plays whole. A channel switched off plays no effect.
- Unchanged patterns, cells and samples are saved back byte for byte, with what the player ignores (break and tempo bytes, a sample number without a note, header bytes).

Current Soundtracker Pro II scope (`STP3`, versions 0-2; `.stp`):

- `STPSong` has MOD's cells and samples with Soundtracker Pro II's layout (it is not a `MODSong`, see MTM): the channels the file stores (4 in a new song; `add_channel` and `remove_channel` are refused), up to 256 patterns of 1-4096 rows each, at most 128 of them stored in version 1 and 2 files (`add_pattern(n_rows)`, `resize_pattern`; version 0 files give every pattern the header's row count), 128 orders and 255 samples (8-bit, forward loops). A note is `C#2` to `B-9` and the sample number 1-255. There is no song title and no restart position. New songs are version 2 (`version`).
- Effects are four hex digits, a command byte and a parameter byte, as Soundtracker Pro II shows them (`'4F06'`, `'0C20'`); `decode_effect(..., 'stp')` names them and `format_named_effect` writes them. `4Fxx` sets the speed below `4F20` and the tempo from it, `0Fxy` the speed `x` with a fraction of `y` quarter ticks, `Fxyz` the tempo from a CIA timer value (`443250 / xyz` BPM, at most 255). `12xx` breaks to row `xx` in hex, `14xx` jumps, `4E6x` / `4EEx` are ProTracker's pattern loop and delay. Volume slides (`0Dxy`, `1Dxy`) store the step down in `x` and the step up in `y`.
- Timing: the header holds the starting speed with its fraction (`set_default_speed(speed, fraction=0-3)`, `speed_fraction`) and a CIA timer value for the tempo (`set_default_tempo`; 3546 is 125 BPM). A fractional speed plays as an extra tick on every fourth, every other or three in four rows; the tick is added on the first channel without a played command, scanning the patterns in the order the file stores them, so the fraction carries from one stored pattern to the next. `remove_unused_patterns` keeps that order, and keeps an unplayed pattern that sets the fraction in the file under a number no order can name, so the song plays the same. A break or jump to another order ends a running pattern loop.
- Samples have a name of up to 30 characters and a file path (`filename`, up to 31 characters, 256 in version 2); version 2 samples also have a `finetune` (`set_sample_finetune`). Samples can store loop sequences (played by `16xx`-`19xx`): they are kept as stored, and `repeat_point` / `repeat_len` are the header's loop. Unchanged patterns, samples, scripts and the drum pad are saved back byte for byte, with what the player ignores.

Current UltraTracker scope (`MAS_UTrack_V001`-`V004`, UltraTracker 1.3-1.6; `.ult`):

- `ULTSong` has S3M's samples with UltraTracker's layout: 1-32 channels (each with a starting panning in version 3 and later files, `set_default_channel_panning`, 0-255 in 16 steps; older files pan channels left and right in turn), up to 256 patterns of 64 rows, 256 orders and 255 samples (8- or 16-bit, forward or ping-pong loops, which play until the note is released). A sample's volume is 0-255, and version 4 files store its rate (`c2spd`, the rate of `C-4`) and a `finetune` in 32768ths of a semitone (`set_sample_finetune`); older files play every sample at 8363 Hz (`load_sample` resamples to it). A note is `C-2` to `B-9` and the sample number 1-255. The song message is kept in lines of 32 characters. New songs are version 4 (`version`); there is no restart position.
- Cells (`ULTNote`) have no volume column but two effect columns, `effect` and `effect2`, both in ProTracker's letters: `set_note(..., effect, effect2)` and `set_effect2` write the second, and so do the effect helpers with `if_occupied='second_column'`. `scale_tempo` and `scale_volume` read both. `Fxx` sets the speed up to `F2F` and the tempo from `F30` (`F00`: speed 6, tempo 125), `Bxx` the panning (`B0x`), `Cxx` a volume of 0-255 (`set_volume`), `9xx` starts the sample at `xx * 1024`, `Dxx` breaks to a decimal row and `E8x` (version 4) adds `x` ticks to the row; `0xy` plays from version 3, `7xy` from version 4. `decode_effect(..., 'ult')` names them.
- Timing: the song starts at speed 6 and tempo 125 (the file stores none: `set_default_speed` and `set_default_tempo` write `Fxx` on the first row). A cell plays one effect, and the other moves to the volume column when it fits there; a speed, tempo or break that fits nowhere goes to the first channel of its row whose effect column is free, which is often the cell itself, so it is lost. A repeated event in a stored track moves that command on its first row only.
- Unchanged tracks and samples are saved back byte for byte, with their repeated events and what the player ignores; edited tracks store each run of equal cells as one repeated event.

Current Imago Orpheus scope (`IM10`; `.imf`):

- `IMFSong` has instruments in the manner of XM and IT, with Imago Orpheus's layout: 1-32 channels, each with a name of up to 11 characters, a starting panning (0-255, `set_default_channel_panning`), chorus and reverb sends and a status: playing, muted (`set_channel_enabled`) or disabled (`channel_status` 2; the song has the channels up to the last one not disabled). Up to 255 patterns of 1-256 rows (`add_pattern(n_rows)`, `resize_pattern`), 256 orders (`+++` entries are kept and skipped) and 255 instruments. An instrument (`IMFInstrument`) has a name of up to 31 characters, up to 255 samples, a map of the 120 notes to them (`set_sample_for_note`, `set_sample_map_range`, `set_sample_map_all`), volume, panning and filter envelopes of up to 16 points (`IMFEnvelope`, `set_volume_envelope`, `set_panning_envelope`, `set_filter_envelope`) and a fadeout. Samples (`IMFSample`) are numbered within their instrument, as in XM (`get_sample(inst, smp)`, `load_sample_from_raw(inst, raw, width)`): 8- or 16-bit, forward or ping-pong loops, a volume of 0-64, an optional panning and a rate (`c5speed`, the rate of `C-5`). A note is `C-1` to `B-9` or `off`. The header also holds the slide mode (`set_linear_slides`) and the amplification (`set_amplification`, 4-127).
- Cells (`IMFNote`) have no volume column but two effect columns, `effect` and `effect2`, in Imago Orpheus's letters (`1`-`9`, `A`-`Z`; the few commands past `Z` are kept as unnamed characters): `set_note(..., effect, effect2)` and `set_effect2` write the second, and so do the effect helpers with `if_occupied='second_column'`; `scale_tempo` and `scale_volume` read both. `1xx` sets the speed, `2xx` the tempo (`20x` / `21x` slide it), `Cxx` a volume of 0-64 (`set_volume`), `Txx` jumps, `Uxx` breaks to a hex row, `XAx` is the pattern loop and `XBx` the row delay. `decode_effect(..., 'imf')` names them.
- Timing: the header holds the starting speed and tempo (`set_default_speed`, `set_default_tempo`). Playback follows rules close to IT's: `100` and `200` do nothing (no speed 0, no tempo memory), `XE4`-`XEF` play as a row delay, a pattern loop jumping back from a delayed row skips the loop's first row, and disabled channels play no global effects. Both effects of a cell play only when one of them fits the volume column; otherwise only one plays (of two speeds, the first).
- Unchanged patterns, instruments and samples are saved back byte for byte, with what the player ignores.

Current OpenMPT scope (`.mptm`):

- `MPTMSong` is an `ITSong` (everything in the IT scope applies) with OpenMPT's limits: up to 127 channels, 4000 patterns of 1-1024 rows, 3999 samples and 255 instruments. A note is `C-0` to `B-9`, `off`, `cut` or `fade`. The extra effects `#xx` (parameter extension: after a `Txx`, `Bxx` or `Cxx`, in the next row of the channel, it extends the value, so `T01` `#F4` is tempo 500), `\xx` (smooth MIDI macro), `:xy` (delay-cut) and `+xx` / `*xx` (finetune), and the volume column's offset (`o0`-`o9`), are edited and saved like the others; `decode_effect(..., 'mptm')` names them all (`parameter_extension`, `smooth_midi_macro`, `delay_cut`, `channel_finetune`, `smooth_channel_finetune`), and `MPTMSong.decode_effect` uses it.
- Sequences: a song has up to 50 order lists (`sequences`, each an `MPTMSequence` with a name, its orders, start speed, start tempo and restart position) of up to 4000 orders each. `current_sequence` (or `select_sequence`) picks the one that `pattern_seq`, `order_list_raw`, `initial_speed`, `initial_tempo` and `restart_position` refer to, and so editing, timing and playback; `add_sequence(name, copy_of=)`, `remove_sequence` and `set_sequence_name` manage them, and `remove_unused_patterns` keeps the patterns any of them plays.
- Tempo: 32-1000 BPM, fractions included (`set_default_tempo(125.5)`), in one of three tempo modes (`set_tempo_mode`): `'classic'` (IT's), `'alternative'` (a tick lasts 1/tempo seconds) or `'modern'` (a row lasts 60 / (tempo x rows per beat) seconds whatever the speed). `set_time_signature(rows_per_beat, rows_per_measure)` sets the song's (IT's row highlights) and `set_tempo_swing` a swing factor per row of a beat (`SWING_UNITY` = 1; normalized to average 1); a pattern can have its own (`set_pattern_time_signature`, `set_pattern_tempo_swing`). Swing and time signatures change timing in modern mode.
- Timing follows the playback-behaviour flags OpenMPT stores with the song (upgraded by the version that saved it), so pattern loops, tempo limits and jumps play as in the OpenMPT version that made the file.
- Kept as loaded and saved back: plugin settings (the header's mix-plugin data), tunings, parameter-control (PC) notes (with their pattern, row and channel; the cell API does not show them, and they move with their channel when channels are removed or swapped), OpenMPT's playback-behaviour flags and its other song and instrument properties. A loaded file reloads unchanged and saving it again gives the same bytes; files are not byte-identical to OpenMPT's own output. Files of OpenMPT 1.17.02.46-48, which store order lists in an older layout, are refused.

Current DigiBooster Pro scope (`DBM0`, versions 0-3; `.dbm`):

- `DBMSong` has instruments, each with exactly one sample, so sample calls take the instrument's number, the one notes use (`get_sample(3)`, `set_sample_loop(3, start, length)`, `load_sample_from_raw(raw, width)` returns a new instrument's number). 1-128 channels, up to 1024 patterns of 1-1024 rows (`add_pattern(n_rows)`, `resize_pattern`; loaded patterns of 1025-4096 rows play, can be edited and save with their rows) and 255 instruments. An instrument (`DBMInstrument`) has a name of up to 30 characters, a panning (-128 left to 128 right, `set_instrument_panning`), volume and panning envelopes of up to 32 points with two sustain points and a loop (`DBMEnvelope`, `set_volume_envelope`, `set_panning_envelope`, `clear_envelope`; panning values are -128..128 in version 3 files, 0-64 before; `copy_instrument_from` converts them, as `(v3 + 128) / 4`, and refuses values that do not convert exactly) and its sample (`DBMSample`: 8- or 16-bit, forward or ping-pong loops, a volume of 0-64 and a `rate`; `C-5` plays it at `rate * 8303 / 8363` Hz). Several instruments can share one stored sample: each gets its own copy of the data, and on save an instrument whose data is unchanged keeps sharing it, a changed one is stored again (in its old place if no other instrument uses it), and stored samples no instrument uses any more are dropped (those unused in the loaded file are kept). 32-bit samples read as 16-bit (their top 16 bits) and save back as stored while unchanged. A note is `C#1` to `B-9` or `off` (DigiBooster's lowest stored note means "no note").
- Songs: a module holds up to 50 songs (`sequences`, each a `DBMSequence` with a name of up to 44 characters and up to 1024 orders), managed as in MPTM (`current_sequence`, `select_sequence`, `add_sequence`, `remove_sequence`, `set_sequence_name`). There is no restart position. Orders naming a pattern the file does not have, or one of 0 or more than 4096 rows, are skipped.
- Cells (`DBMNote`) have no volume column but two effect columns, `effect` and `effect2`, with commands `0`-`9` and `A`-`Z`: ProTracker's `0`-`F` (`E3x` plays backwards, `E4x` stops the sample, `E50` / `E51` turn the channel off / on, `E7x` starts the sample at `x * 65536`), `Gxx` global volume, `Hxy` global volume slide, `Kxx` key off (`set_key_off`), `Lxx` envelope position, `Pxy` panning slide, `Vxx` echo on/off and `W`-`Z` echo delay, feedback, mix and cross (commands past `Z` are kept as unnamed characters). `set_note(..., effect, effect2)`, `set_effect2` and `if_occupied='second_column'` write the second column; `scale_tempo` and `scale_volume` read both. `Fxx` sets the speed below `F20` and the tempo from `F20`, `Dxx` breaks to a decimal row; `AxF` / `AFx` and `1Fx` / `2Fx` are fine slides too, and `1Ex` / `2Ex` extra fine portamentos (`set_extra_fine_portamento`). `decode_effect(..., 'dbm')` names them.
- Timing: the song starts at speed 6 and tempo 125 (the file stores none: `set_default_speed` and `set_default_tempo` write `Fxx` on the first row). A cell plays one of its effects, and the other as a volume command when it fits there; when it does not, the lower-ranked one is lost, and a lost speed, tempo, jump, break, pattern loop or row delay moves to the first channel of its row whose effect is free (a `Cxx` or `8xx` there makes room). Of several `EEx` row delays on a row, the rightmost counts; a pattern loop jumping back from a delayed row continues one row after its start.
- Kept as loaded and saved back in their place: echo settings (`DSPE`, which follow channels removed or swapped), pattern names (`PNAM`, dropped once patterns are removed or reordered), `MPEG` and unknown chunks. Unchanged files save back byte for byte.

Current Digitrakker scope (`DMDL`, format versions 0.x and 1.x; `.mdl`):

- `MDLSong` follows `IMFSong`'s instrument calls: samples belong to instruments and are numbered within them (`get_sample(instrument, sample)`, `load_sample_from_raw(instrument, raw, width)`, `set_sample_loop(instrument, sample, start, length)`). 1-32 channels, up to 255 patterns of 1-256 rows (64 in version 0 files), 255 orders and 255 instruments. An instrument (`MDLInstrument`) has a name of up to 32 characters and up to 16 samples (`MDLSample`), each playing a range of notes: a sample plays the notes after the previous sample's last note up to its own (`set_sample_last_note`, `get_sample_note_range`, `set_sample_map_range`), and has its own volume (0-255) and panning (0-127), each used when switched on (`set_sample_volume`, `set_sample_panning`; None switches it off), fade-out (0-65535), automatic vibrato and envelope choice. The sample's name (32 characters), file name (8), `rate` (the rate `C-4` plays it at), loop (forward or ping-pong) and 8- or 16-bit data live in the file's sample bank, which several instruments can share: each sample gets its own copy, and on save a sample whose bank part is unchanged keeps sharing it, a changed one is stored again (in its old place if no other sample uses it), and stored samples no sample uses any more are dropped (those unused in the loaded file are kept). Digitrakker's packed samples are unpacked when first read and saved back packed while unchanged; changed ones are saved unpacked.
- Envelopes are numbered tables the song's samples share, up to 64 of each kind (`volume_envelopes`, `panning_envelopes`, `pitch_envelopes`): up to 15 points of value 0-63, 1-255 ticks apart, with a sustain point and a loop (`MDLEnvelope`). `set_volume_envelope(instrument, points, ...)` (and `set_panning_envelope`, `set_pitch_envelope`) reuses an equal table or stores a new one and points the instrument's samples (or one, `sample_idx=`) at it; `clear_envelope` switches it off.
- Version 0 files have no instruments: each sample is played by its number. They load as instrument `n` holding sample `n`, one sample covering every note, and save back as version 0 files (`song.version`); an instrument that does not fit there (a name, more than one sample, a panning, an envelope...) is refused on save.
- Cells (`MDLNote`) have a volume (`volume`: 1-255, 0 for none; `set_note(..., volume=...)`, `set_volume`) and two effect columns in Digitrakker's notation: the first holds commands `1`-`F`, the second `G`-`L` and `7`-`F` (each refuses the other's own commands). `1xx`/`2xx` portamento (`1Fx`/`2Fx` fine, `1Ex`/`2Ex` extra fine), `3xx` tone portamento, `4xy` vibrato, `5xy` arpeggio, `7xx` tempo (1-255), `8xx` panning (0-127), `9xx` envelope switch, `Bxx` jump, `Cxx` global volume (0-255), `Dxx` break to a decimal row, `Exy` extended commands (`E1x`/`E2x` panning slides, `E6x` loop, `EAx`/`EBx` global volume slides, `EEx` row delay...), `Fxx` speed (1-255); `Gxx`/`Hxx` volume slides (four times finer: `set_volume_slide` writes the slide times 4; `GFx`/`HFx` fine), `Ixy` retrigger, `Jxy` tremolo, `Kxy` tremor. `0xx` is a parameter without a command: `EFx` in the first column starts the sample at `x` * 65536 plus the second column's parameter * 256 (`set_sample_offset` writes both). `set_effect2`, `set_note(..., effect2=...)` and `if_occupied='second_column'` write the second column; `decode_effect(..., 'mdl')` names the commands.
- Patterns are stored as tracks, one per channel, that patterns with equal channels share; cells are edited per pattern as usual, and saving stores each distinct track once (unchanged ones as they were). Patterns have names (`pattern_names`, `set_pattern_name`, 16 characters).
- The song has a title (32 characters), a composer (`artist`, 20), a message, a starting speed (1-255), tempo (4-255) and global volume (0-255), a restart position (`set_restart_position`), and for each channel a name (8 characters), a panning (0-127) and an on/off switch (`set_channel_enabled`; a channel that is off is muted and still plays its effects).
- Timing: a cell plays one of its effects, and the other as a volume command when it fits there and the cell has no volume; otherwise the lower-ranked one is lost (a speed, tempo, jump or break that loses does not play). `7xx` sets any tempo from 1; `700` raises a tempo below 32 to 32. Of several `EEx` row delays on a row, the leftmost counts; a pattern loop jumping back from a delayed row continues one row after its start.
- Text is stored one byte per character (Latin-1 here); Digitrakker shows it in code page 437, so `save()` warns when it writes characters outside ASCII. Unknown and repeated chunks are kept in their place; unchanged files save back byte for byte.

Current Velvet Studio and Extreme's Tracker scope (`AMShdr`, format versions 2.00-2.02, and `Extreme`, 1.x; `.ams`):

- `AMSSong` reads both trackers' files; `version` tells them apart (`0x202` for Velvet Studio 2.02, the default for new songs; `0x1xx` for Extreme's Tracker 1.xx), and `save()` writes the version it says. It follows `IMFSong`'s instrument calls: samples belong to instruments and are numbered within them (`get_sample(instrument, sample)`, `load_sample_from_raw(instrument, raw, width)`, `set_sample_loop(instrument, sample, start, length)`). 1-32 channels, up to 1024 patterns of 1-256 rows (64 in Extreme's Tracker files), 65535 orders and 255 instruments.
- An instrument (`AMSInstrument`) has a name of up to 30 characters, up to 16 samples (`AMSSample`) and a note map saying which sample each of its 120 notes plays (`set_sample_for_note`, `set_sample_map_range`, `set_sample_map_all`; 2.00 files map `C-1` to `B-8` only). It has volume, panning and vibrato envelopes (`AMSEnvelope`: up to 63 points at most 511 ticks apart, of value 0-127 or 0-255, each with a curve to the next, a sustain point, a loop and a switch that leaves the loop when the note is released; `set_volume_envelope`, `set_panning_envelope`, `set_vibrato_envelope`, `clear_envelope`), a fade-out (0-4095) and a vibrato amplification (0-3). A sample has a name (22 characters), a volume (0-127), a panning (1-15; 0 uses the channel's), a finetune (ProTracker's, set as -8..7), a `rate` (the rate `C-4` plays it at) and a relative note, the rate it was recorded at (`sampled_rate`, shown by Velvet Studio only), a forward or ping-pong loop, a switch that plays it backwards, and 8- or 16-bit data. Velvet Studio's packed samples are unpacked when first read and saved back packed while unchanged; changed ones are saved unpacked.
- A Velvet Studio "shadow" instrument plays another instrument's sample data with its own settings. Here each sample has its own data; on save, an instrument loaded as a shadow stays one while its data and its source's are both unchanged, and stores its own data once either changes.
- Extreme's Tracker files have no instruments: notes name samples. They load as instrument `n` holding sample `n`, playing every note, and save back as 1.x files. What they cannot store is refused when it is edited: instrument names, a second sample in an instrument, note maps, envelopes, fade-outs, ping-pong loops, reversed samples, relative notes, a composer, a starting speed or tempo, linear slides, patterns of other than 64 rows, notes below `C-2`. Setting `version` to `0x202` turns such a song into a Velvet Studio one.
- Cells (`AMSNote`) have a note (`C-0` to `B-9`, `C-2` to `B-9` in Extreme's Tracker files, or `off`), an instrument, a volume (`volume`: 0-63, -1 for none; it plays as Velvet Studio's volume `2 * volume`, of 127) and four effect columns, `effect` to `effect4`, in Velvet Studio's notation: a command byte (`00`-`3F`) and a parameter byte, as four hex digits. `00`-`0F` are ProTracker's commands (`0Cxx` sets a volume of 0-127, `0Dxx` breaks to a row written as two decimal digits, `0Exy` extended commands such as `0E6x` loop and `0EEx` row delay, `0Fxx` sets the speed below `0F20` and the tempo from there); `10`-`2C` are Velvet Studio's own (`11`/`12` extra fine portamento, `13` retrigger with volume slide, `18` panning slide, `1Cxx` channel volume, `1Dxx` break to a row written in hex, `20` key off, `2Axy` global volume slide, `2Cxx` global volume, 0-127); `decode_effect(..., 'ams')` names them. `set_effect(..., column='effect3')`, `set_note(..., effect3=..., effect4=...)` and `set_effect2` write the other columns, and `if_occupied='second_column'` writes into the next free one. A file can store up to two volumes in a cell: the second shows as a `0Cxx` effect. A cell with more than four effects (which no file in the test corpus has) keeps them as stored while it is unchanged, and the load warns. `set_volume` writes `0Cxx` (0-127), `set_volume_column` the cell's volume (and `if_occupied='volume_column'` puts an even volume there); `set_pattern_break` writes `0Dxx` up to row 63 and `1Dxx` beyond.
- The song has a title (30 characters), a composer (`artist`, 30), a message (lines of 74 characters, 76 in Extreme's Tracker files), a starting speed (1-255) and tempo (32-255; Velvet Studio 2.02 stores it in 1/256 BPM steps, so `initial_tempo` can be a float such as `128.69921875`), linear or Amiga slides (`set_linear_slides`), channel names (11 characters) and pattern names (`pattern_names`, `set_pattern_name`, 10 characters). Extreme's Tracker files start at speed 6 and 125 BPM.
- Timing: a cell's commands play in the order stored (for a cell nodmod writes, the volume and then `effect` to `effect4`). When several of them set the cell's effect, one ranked lower than the one before it is dropped: a break ranks above a jump, a speed and then a tempo, and pattern loops and row delays rank low, so `0F87` then `0F06` sets the speed only, and a volume slide next to `0EE2` drops the row delay. Commands `2D`-`3F` change the parameter of the command before them (a tempo command left below `0F20` that way slides the tempo). `0F00` does nothing. Of several row delays on a row, the leftmost counts. Pattern loops follow Impulse Tracker's rules, except that a loop jumping back from a row with a row delay continues one row after its start. A header tempo below 32 plays as 32.
- Text is stored one byte per character (Latin-1 here); the trackers show it in code page 437, so `save()` warns when it writes characters outside ASCII. Unchanged files save back byte for byte.

For most day-to-day use, the practical rule is simple: sequence positions, rows, and channels behave like normal Python indices, while tracker sample and instrument slots follow tracker conventions.

## Playback Timing

`get_song_duration()`, `timestamp()` and `iter_playback_rows()` play the song the way its tracker does (`nodmod.playback` holds the shared engine, `<Format>Song._timing_setup` each format's rules):

- speed and tempo commands (MOD/XM `Fxx`, S3M/IT `Axx` / `Txx` with tempo slides and `T00` memory), position jumps, pattern breaks, row delays (`EEx` / `SEx`, IT `S6x`) and pattern loops (`E6x` / `SBx`), with each tracker's quirks: FastTracker 2's `E60` bug, ProTracker's break-on-delayed-row, Scream Tracker 3's single loop for all channels and its disabled channels, MOD files written for VBlank timing (every `Fxx` sets the speed), the restart position;
- the song ends when a row would play again in the same state (a backward jump ends it); order entries without a pattern are stepped over (the song starts at its first pattern, and stepping onto a skipped entry a second time ends it); a jump past the order list continues at the restart position. In S3M, IT and STM files a `Bxx` can jump past the `---` end marker to orders stored after it; those rows have `sequence_idx=None`, as they are not in `pattern_seq`.

`iter_playback_rows()` yields one view per played row with `sequence_idx`, `pattern_idx`, `row`, start and end time, `speed` and `tempo`. `timestamp()` returns lists of `(end_time, speed, tempo)`, one list per stretch of rows played in a row (a new list starts at every order change, jump, break or loop).

### Timing & verification

Playback timing is checked against `openmpt123` (libopenmpt) as an external reference. Song lengths match `openmpt123 --info` on every file tested that nodmod loads: 311 MOD (including 15 multi-channel and 6 15-sample Soundtracker modules), 336 XM, 296 S3M (5 with Adlib instruments), 528 IT, 231 STM, 10 STX, 206 MTM, 150 669, 149 DigiBooster, 150 Oktalyzer, 42 SoundFX, 59 PolyTracker, 37 Farandole, 3 Soundtracker Pro II, 91 UltraTracker, 9 Imago Orpheus, 70 MPTM, 39 DigiBooster Pro, 47 Digitrakker and 27 Velvet Studio / Extreme's Tracker files from The Mod Archive, the Moduli collection, modland and OpenMPT's player test cases; each also saves and reloads with nothing changed (`diff` finds no difference), and saving nodmod's own file again gives the same bytes. `tests/test_local_corpus.py` checks all of this for a folder of your own modules (`NODMOD_CORPUS_DIR=... pytest tests/test_local_corpus.py`; the length check needs `openmpt123`). The files nodmod refuses are formats it does not support yet: IT ADPCM samples. The reference rounds each tick down to whole samples at 48 kHz, which makes its lengths up to about 0.13% shorter than nodmod's at high tempos and with STM's fractional tempos (the STM, STX, MTM, 669, DigiBooster, Oktalyzer, SoundFX, PolyTracker, Farandole, Soundtracker Pro II, UltraTracker, Imago Orpheus, MPTM, DigiBooster Pro, Digitrakker and Velvet Studio comparisons apply the same rounding, and then match exactly). Tempo slides are timed tick by tick, as they actually play; the reference times a tempo-slide row at its final tempo, and the comparison does the same. nodmod plays every IT file with Impulse Tracker's rules, so pattern-loop edge cases can differ from the reference in IT files made with old ModPlug Tracker versions, which it plays with legacy ModPlug rules. For S3M, nodmod reads which tracker wrote the file from the header and follows that tracker's rules.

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

Sample data loaded from XM files and compressed IT samples is decoded the first time it is read, so a scan that never looks at the audio never pays for it (lengths, `view()` and the used-sample queries do not decode). In the same way, XM, S3M and IT patterns keep only the cells the file stores until `pattern.data` is first used: lengths and used samples read those cells directly. Reading every cell (for example `iter_rows()` over the whole song) costs about what it did before, since each pattern's grid is then built once. `benchmarks/scan.py FOLDER` measures your own collection (`--profile it` shows where the time goes). Songs pickle, so a scan spreads over cores with a process pool:

```python
from concurrent.futures import ProcessPoolExecutor
from nodmod import load_song

def scan(path):
    song = load_song(path)
    return path, song.get_song_duration(), song.get_used_samples()

# with ProcessPoolExecutor() as pool:          # one process per core
#     results = list(pool.map(scan, paths, chunksize=16))
```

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

Helpers whose effect a format does not have raise `NotImplementedError`; out-of-range values raise `ValueError`. `nodmod.effects.EFFECT_CODES` lists the command used for every effect name and format. Helper values are plain integers (`set_tempo(..., 150)` writes `T96` in S3M/IT); raw effect text is hexadecimal. A helper overwrites the cell's effect, except a global effect of another kind (speed, tempo, jump, break, loop, delay, global volume), which it refuses to replace. In dense songs, `if_occupied=` chooses what happens when the cell already holds an effect: `'raise'`, `'volume_column'` (XM/IT: put it in the volume column when that column has the exact same effect; AMS: an even volume into the cell's volume), `'free_channel'` (speed, tempo, jumps and other global effects: use the nearest channel with a free effect column) or `'second_column'` (ULT, IMF, DBM and MDL: put it in the cell's second effect column when that one is free; AMS: in the next free one of its four). Helpers return the channel they wrote to (`None` for the volume column):

```python
song.set_tempo(0, 0, 0, 140, if_occupied='free_channel')            # -> 2 if channels 0 and 1 are busy
song.set_volume_slide(0, 3, 8, -4, if_occupied='volume_column')     # XM: d4 next to the cell's effect
ult.set_tempo(0, 1, 4, 150, if_occupied='second_column')           # ULT: F96 in effect2
```

The volume column (XM, IT, MPTM; S3M, STM, STX and PTM hold only a volume, 0-64, 669 and FAR one of 0-15, MDL one of 1-255 and AMS one of 0-63) is written with `set_volume_column(…, command, value)`, which leaves the effect column alone, so a cell can carry both: for example `song.set_volume_column(0, 0, 8, 'vibrato_depth', 4)` next to a `Jxy` arpeggio. `Song.VOLUME_COLUMN_COMMANDS` lists the commands (`volume`, `panning`, volume slides, portamento, vibrato, panning slides) with each format's range; `None` empties the column.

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

## Extras

ASCII dumps are available for every format:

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

## New API Additions

Recent enhancements add inspection-focused, additive APIs without breaking existing method signatures.
The `v1.0.3` release hardens MOD/XM/S3M edge-case behavior, including fixed MOD channel invariants, XM serialization correctness, and timing/documentation consistency improvements.

`v1.1.0` adds editing and reading helpers that work the same in every format:

```python
from nodmod import load_song

song = load_song("music/catch_22.xm")
song.transpose(-12, channels=[2])                       # each stored pattern once
song.set_volume_column(0, 0, 8, 'vibrato_depth', 4)     # XM / IT volume column
print(song.view().default_tempo, song.view().tracker)   # same fields in every format
for row in song.iter_playback_rows(include_cells=True): # cells in the order they are heard
    pass
print(song.decode_effect('F7D').name)                   # 'tempo'
song.remove_unused_patterns(); song.remove_unused_instruments(); song.remove_unused_samples()
```

```python
from nodmod import MODSong

song = MODSong()
song.set_restart_position(3)            # normalized view
raw = song.get_restart_position(raw=True)  # exact MOD header byte
```

```python
# The *_rc variants take (sequence_idx, row, channel), like the readers
song.set_note_rc(0, 8, 1, 4, "C-4", "F06")
song.set_effect_rc(0, 8, 1, "B01")
cell = song.get_note_rc(0, 8, 1)
```

```python
from nodmod import decode_mod_effect, encode_mod_effect

info = decode_mod_effect("E6F")
assert info.extended_cmd == "E6"
assert encode_mod_effect("F", 125) == "F7D"
```

```python
# Immutable snapshots for read-only analysis
summary = song.view()
cells = list(song.iter_cells(sequence_only=True))
rows = list(song.iter_rows(sequence_only=True))
effects = list(song.iter_effects(sequence_only=True, include_empty=False))
samples = list(song.iter_samples(include_empty=False))
```

Sample data, in every format and without NumPy: `get_sample_pcm` gives `array('b')` / `array('h')` or, with `normalized=True`, floats in `[-1.0, 1.0)`; `set_sample_pcm` takes either (or raw little-endian bytes) and keeps the sample's name, volume, tuning and loop. Integers become floats divided by 128 (8-bit) or 32768 (16-bit), and floats become integers multiplied back, rounded and clipped, so the round trip is exact (`nodmod.pcm` has the conversions):

```python
song = load_song("music/spice_it_up.mod")
floats = song.get_sample_pcm(1, normalized=True)    # XM, IMF, MDL, AMS: get_sample_pcm(instrument, sample, ...)
song.set_sample_pcm(1, [v * 0.5 for v in floats])   # 6 dB quieter
# XM, S3M, IT, MPTM, MTM, PTM, FAR, ULT, IMF, DBM, MDL and AMS can store floats as 16-bit: set_sample_pcm(..., floats, sample_width=2)
```

### Numeric sample workflows (NumPy)

NumPy is optional (`pip install nodmod[numpy]`). `sample.to_numpy()` gives the data as a `float32` array in `[-1.0, 1.0)` (`normalized=False`: the integers as `int8` / `int16`; `right=True`: an IT stereo sample's right channel), and `set_sample_pcm` takes NumPy arrays: `int8` / `int16` arrays are integer samples, float arrays normalized ones, quantized with the rule above (`float32` and `float64` give the same integers as plain Python floats). Arrays convert without a Python loop:

```python
import numpy as np

song = load_song("music/spice_it_up.mod")
audio = song.get_sample(1).to_numpy()            # float32, one value per frame
fade = np.linspace(1.0, 0.0, len(audio))
song.set_sample_pcm(1, audio * fade)             # quantized back to the sample's 8 bits
raw = song.get_sample(1).to_numpy(normalized=False)   # int8
```

```python
# MOD raw signed 8-bit PCM helpers
pcm = song.get_sample_pcm_i8(1)
song.set_sample_pcm_i8(1, pcm, reset_meta=False)
song.set_sample_loop_bytes(1, start_byte=128, length_byte=256)
```

```python
from nodmod import probe_file

probe = probe_file("music/demo.mod")
print(probe.detected_format, probe.supported, probe.metadata)
```

```python
# In-memory I/O: binary file objects or bytes instead of paths
import io, zipfile
from nodmod import load_song, load_song_from_bytes

with zipfile.ZipFile("mods.zip") as zf, zf.open("song.xm") as member:
    song = load_song(member)              # also Song.load, probe_file and detect_format
data = song.to_bytes()                    # the bytes save() writes; song.save(io.BytesIO()) works too
again = load_song_from_bytes(data)        # probe_bytes(data) and detect_format_from_bytes(data) too
```

A file object is read from its current position (`probe_file` and `detect_format` put a seekable one back), and `save()` writes at its current position and leaves it open. A `filename=` keyword names a file object or bytes when only the name tells the format (untagged 15-sample Soundtracker MODs) and for `metadata_from_filename`; by default a file object's `name` is used. A `bytes` argument to `load_song` or `probe_file` is still a path.

```python
# In-memory ASCII dump (no temp files needed)
text = song.to_ascii(sequence_only=True, include_headers=False)
```

```python
# Playback-aware row timeline with source coordinates
playback = list(song.iter_playback_rows(max_steps=250_000))
first = playback[0]
print(first.sequence_idx, first.pattern_idx, first.row, first.start_sec, first.end_sec)
```

```python
# Reachability-aware used-resource scans
mod_used = song.get_used_samples(scope="reachable", order="first_use")
xm_insts = xm_song.get_used_instruments(scope="sequence", order="sorted")
xm_samples = xm_song.get_used_samples(scope="reachable", order="sorted")
s3m_used = s3m_song.get_used_samples(scope="reachable", order="sorted")
```

```python
# One-call loading with format dispatch
from nodmod import load_song

song = load_song("music/demo.mod")
```

Scope semantics:

- `scope="sequence"` inspects every row in sequence-referenced patterns.
- `scope="reachable"` inspects rows actually visited during playback flow.

## Requirements

- Python 3.10, 3.11, 3.12, 3.13, or 3.14; no other packages (WAV samples are read and written with the standard library)
- Optional: NumPy, to pass sample data as NumPy arrays
- Optional: `openmpt123` or `ffmpeg` for WAV rendering

## Project Status

This is an editing-focused library, not yet a full tracker toolkit. The codebase is strongest in direct manipulation of existing songs and in generating small-to-medium scripted edits. The public API is still evolving.

## Contributing

Useful contributions include:

- bug fixes and behavioral cleanup
- stronger round-trip coverage for MOD, XM, S3M, and IT files
- better public examples
- support for more tracker operations and formats

## Reference Material

Large collections of legal-to-study modules can be found at [The Mod Archive](https://modarchive.org/) and [Amiga Music Preservation](https://amp.dascene.net/).

Good players and editors for checking output include [XMPlay](https://www.un4seen.com/), [Qmmp](https://qmmp.ylsoftware.com/), and [MilkyTracker](https://milkytracker.org/downloads/).

## License

MIT License. See [LICENSE](LICENSE).
