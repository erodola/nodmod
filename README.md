# NodMOD

[![CI](https://github.com/erodola/nodmod/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/erodola/nodmod/actions/workflows/ci.yml?query=branch%3Amain)
[![Ruff](https://github.com/erodola/nodmod/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/erodola/nodmod/actions/workflows/lint.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/erodola/nodmod?sort=semver)](https://github.com/erodola/nodmod/releases/tag/v1.0.8)
[![Python versions](https://img.shields.io/pypi/pyversions/nodmod)](https://pypi.org/project/nodmod/)
[![License](https://img.shields.io/pypi/l/nodmod)](https://pypi.org/project/nodmod/)
[![Last Commit](https://img.shields.io/github/last-commit/erodola/nodmod)](https://github.com/erodola/nodmod/commits/main)
[![Formats](https://img.shields.io/badge/formats-MOD%20%7C%20XM%20%7C%20S3M%20%7C%20IT-4c8bf5)](https://github.com/erodola/nodmod)

NodMOD is a Python library for reading, editing, and writing tracker modules.

It currently focuses on these classic formats:

- MOD
- XM
- S3M
- IT

The project is built around direct programmatic editing. You load or create a song, manipulate patterns, notes, samples, instruments, and effects in Python, then save the result back to disk.

## What It Does

- Load MOD, XM, S3M, and IT files (including IT compressed and stereo samples)
- Save edited or newly created MOD, XM, S3M, and IT files
- Create, duplicate, resize, clear, and reorder patterns
- Edit notes, effects, rows, channels, samples, XM and IT instruments, and IT envelopes
- Write effects by name (`set_vibrato`, `set_volume_slide`, `set_reverb`, ...) in each format's own syntax
- Import and export WAV samples (MOD, XM, IT; IT keeps stereo and the sample rate)
- Export human-readable ASCII dumps for inspection
- Compute playback timing: played rows, row timestamps, and song durations
- Render modules to WAV through external tools when available
- Validate/sanitize MOD sample-loop metadata before strict saves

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
from nodmod import MODSong

song = MODSong()
song.load("music/spice_it_up.mod")

# MOD channels are 0-based (0-3)
song.mute_channel(2)
song.mute_channel(3)

song.save("music/ch1_2.mod")
```

```python
from nodmod import XMSong
from nodmod.types import XMSample

song = XMSong()
song.set_n_channels(4)

inst = song.new_instrument("Lead")
smp = XMSample()
import array

smp.waveform = array.array('b', [0, 10, -10, 0])
song.add_sample(inst, smp)
song.set_sample_map_all(inst, 1)

song.set_note(0, 0, 0, inst, "C-4", "")
song.set_sample_panning(inst, 1, 192)
song.set_global_volume(0, 0, 0, 64)

song.save("music/lead.xm")
```

```python
from nodmod import S3MSong

song = S3MSong()
song.set_n_channels(8)

song.set_note(0, 0, 0, 1, "C-4", effect="A03", volume=32)
song.set_note(0, 1, 4, 2, "G-4", effect="T96", volume=40)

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
    song.set_note(0, 0, step * 4, lead, note)          # (sequence position, channel, row, ...)
song.set_vibrato(0, 0, 8, speed=6, depth=3)              # written as H63 in IT
song.set_reverb(0, 0, 0)                                 # S99
song.set_filter_cutoff(0, 1, 0, 90)                      # Z5A

song.save("music/sketch.it")
print(song.get_song_duration())
```

## Core Model

At a high level, the library exposes a small set of central objects:

- `MODSong` for MOD modules
- `XMSong` for XM modules
- `S3MSong` for S3M modules
- `ITSong` for IT modules
- `Pattern` for pattern data
- `Note`, `XMNote`, `S3MNote`, and `ITNote` for note cells
- `Sample`, `XMSample`, `S3MSample`, and `ITSample` for waveform data
- `Instrument` for XM instruments and sample maps
- `ITInstrument` and `ITEnvelope` for IT instruments, keyboard maps, and envelopes

The API is intentionally close to tracker structure rather than trying to hide it behind a higher-level composition DSL.

## Format Notes

- MOD notes reference samples directly.
- MOD read APIs (`get_note`, `iter_cells`, `iter_rows`, `get_used_samples`) resolve sample-memory semantics by default: note rows with sample `00` inherit the last latched sample in the same channel.
- In MOD, sample-only rows (sample set with empty note) are valid and update that channel's latched sample for later note rows.
- MOD sample slots expose loop safety helpers (`Sample.validate_loop`, `Sample.sanitize_loop`, `MODSong.validate_samples`, `MODSong.sanitize_samples`) and `save(..., validate_samples=True)` for strict pre-save validation.
- Use `get_note_raw(...)` (and `resolved=False` where available) when you need exact raw MOD cell sample nibbles.
- XM notes reference instruments, and instruments contain samples.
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
- Adlib / OPL S3M instruments are detected and rejected explicitly; they are not supported yet.

Current IT scope:

- IT modules load and save with their header, order list, song message, edit history, MIDI configuration, pattern and channel names, instruments (IT 2.x and IT 1.x layouts; always saved in the IT 2.x layout), samples, and patterns.
- IT 2.14 / 2.15 compressed samples and stereo samples are decoded (`ITSample.waveform`, plus `waveform_right` for stereo). Samples are saved uncompressed, so saved files can be larger than the originals.
- Order entries that refer to a pattern that is not stored are kept and skipped during traversal, as OpenMPT skips them when playing.
- Data nodmod does not model (such as ModPlug / OpenMPT plugin settings) is reported in `ITSong.load_warnings` and not saved.
- Read APIs, instrument memory, used-resource scans (sequence and reachable scope), and note editing work.
- Editing API: channels (`add_channel`, `remove_channel`, `set_channel_enabled`, `set_default_channel_panning`, ...), patterns (`resize_pattern` up to 1024 rows, `clear_pattern`), song settings (`set_default_speed`, `set_default_tempo`, `set_instrument_mode`), samples (`load_sample` / `save_sample` for WAV, `load_sample_from_raw`, loops and sustain loops, volume, panning, C-5 rate, auto-vibrato) and instruments (`new_instrument`, keyboard maps, volume / panning / pitch envelopes, new note action, filter, fadeout, copying between songs).
- Playback timing (`timestamp`, `iter_playback_rows`, durations) follows Impulse Tracker's rules as OpenMPT implements them: `Axx`, `Txx` (including tempo slides and `T00` memory), `Bxx`, `Cxx`, `SEx`, `S6x` and per-channel `SBx` pattern loops. A song ends when a row would be played again with the same pattern-loop counters, which is how OpenMPT measures song length.
- Tested on 529 IT files (389 real songs, including 300 from The Mod Archive's charts, and OpenMPT's 140 IT player test cases): all load, save, reload unchanged, and their lengths match OpenMPT's (`openmpt123 --info`). Tempo slides are timed tick by tick, as they actually play; OpenMPT's reported length times a row with a tempo slide at its final tempo, so for those rows nodmod's value follows the rendered audio instead (the comparison above uses OpenMPT's convention).
- As in Impulse Tracker, a cell whose instrument maps its note to no sample is ignored, effects included. Effect command bytes past `Z` (meaningless in IT, but stored by some trackers) load as private-use characters (`U+E000` + command) so they save unchanged.
- Files that OpenMPT identifies as made with old ModPlug Tracker versions play with legacy ModPlug rules in OpenMPT; nodmod always uses Impulse Tracker's rules, so pattern-loop edge cases can differ for those files.
- ADPCM-compressed samples (a rare ModPlug extension) are rejected explicitly.

For most day-to-day use, the practical rule is simple: sequence positions, rows, and channels behave like normal Python indices, while tracker sample and instrument slots follow tracker conventions.

## Writing Effects

Effects can be written as raw text (`song.set_effect(0, channel, row, "H63")`) or through named helpers that write the right command for the song's format. Every helper takes `(sequence_position, channel, row, ...)`:

| Helper | What it does | MOD / XM | S3M / IT |
| --- | --- | --- | --- |
| `set_ticks_per_row(…, ticks)` / `set_bpm(…, bpm)` | speed / tempo | `Fxx` | `Axx` / `Txx` |
| `set_volume(…, volume)` | note volume 0-64 | `Cxx` | volume column |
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

Helpers whose effect a format does not have raise `NotImplementedError`; out-of-range values raise `ValueError`. `nodmod.effects.EFFECT_CODES` lists the command used for every effect name and format.

## Extras

ASCII dumps are available for every format:

```python
song.save_ascii("music/debug.txt")
```

Rendering can target mono or multi-channel output when `openmpt123` or a compatible `ffmpeg` build is available:

```python
song.render("music/render.wav", channels=2)
```

## New API Additions

Recent enhancements add inspection-focused, additive APIs without breaking existing method signatures.
The `v1.0.3` release hardens MOD/XM/S3M edge-case behavior, including fixed MOD channel invariants, XM serialization correctness, and timing/documentation consistency improvements.

```python
from nodmod import MODSong

song = MODSong()
song.set_restart_position(3)            # normalized view
raw = song.get_restart_position(raw=True)  # exact MOD header byte
```

```python
# Canonical coordinate order: (sequence_idx, row, channel, ...)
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

- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- pydub 0.25.1+
- `audioop-lts` is pulled automatically on Python 3.13+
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
