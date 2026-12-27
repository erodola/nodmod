Graoumf Tracker
===============

:class:`nodmod.GTKSong` reads and writes table-based GTK versions 1–4.
:class:`nodmod.GT2Song` handles chunk-based GT2 versions 1–4 and 6–9.
Each constructor creates a version 4 song with four channels and one
blank 64-row pattern. Loading a song retains its binary layout, available
as ``song.version``. Coverage for GTK 2–3 and GT2 2, 6, 7 and 9 rests on
synthetic modules. Empty GT2 directories without patterns are unsupported.

Both layouts allow 1–32 channels, up to 256 orders and 256 patterns with
1–256 rows each. The reader limits the combined grid to 1,048,576 cells
and a GT2 file to 4,096 chunks. Every GTK pattern has the same height.
GTK derives its pattern count from the highest pattern number in the
order list, so remove unused trailing patterns before saving.

Samples and instruments
-----------------------

A GTK note selects a sample directly. A GT2 note selects an instrument
with a 128-key map. Each entry is a signed semitone offset and a sample
number. Sample and instrument numbers start at 1. In a keyboard map,
sample 0 is silent. Key 48 is ``C-4`` (MIDI 60), the sample's base pitch.

.. code-block:: python

    from array import array
    from nodmod import GT2Song, load_song_from_bytes

    song = GT2Song()
    song.set_sample_pcm(2, array("b", [0, 40, 0, -40] * 16))
    song.set_sample_loop(2, 0, 64, "pingpong")
    lead = song.new_instrument("Lead", sample_idx=2)
    song.get_instrument(lead).keyboard[48] = (2, 2)
    song.set_note(0, 1, 0, lead, "C-4", volume=32)
    restored = load_song_from_bytes(song.to_bytes())
    event = next(restored.iter_note_events())
    assert (event.sample_idx, event.midi_note) == (2, 62)

GT2 reads the starting note volume from the instrument at the mapped
sample's number (256 for full volume, also the default for an absent
slot). The sample volume scales the result. For example, with sample 2
above, setting instrument 1's volume leaves the starting level alone.
This matters when packing slots or applying volume slides.
Use ``scale_volume(0.5, sample=2)`` to halve the global gain for sample
2. To halve a single channel's levels and slides while leaving every
sample's gain intact, use ``scale_volume(0.5, channel=0)``.

PCM is decoded on demand. GTK v1 stores 8-bit mono at 8363 Hz. Later
GTK versions also allow 16-bit mono. GT2 supports 8- and 16-bit mono or
stereo, with a second plane available via
``song.get_sample_pcm(2, right=True)``. Loop coordinates are in frames
per channel. In legacy sample headers a loop ending at or before byte
two means no loop. Replacing audio clears a retained loop if shortening
the sample puts its end within those two bytes. GT2 also supports
ping-pong loops. External sample
references and unsupported sample coding are rejected.

Effects and timing
------------------

GTK pitches span ``C-2`` to ``B-6``. GT2 uses ``C#0`` to ``B-9`` since zero
is empty. Use ``set_volume`` for a ``Wxx`` effect (0–64). GTK v4 and GT2
also support a volume column (0–64, or -1 to clear it). ``X00`` through
``XFF`` pan left to right. ``Dx0`` slides up and ``D0y`` slides down.
Editing a pitch preserves the original volume and effect bytes, including
levels between the normalized steps.

``Axx`` sets ticks per row and ``Txx`` sets beats per minute. A position
jump (``Bxx``) selects an order and a pattern break (``Cxx``) uses a
hexadecimal row number. GTK begins at speed 6 and 125 BPM. Its default
speed and tempo setters write commands in the first row. GT2 stores
these settings independently (speed 1–255, tempo 32–255 BPM).

GT2's ``channel_volumes`` list uses 4096 for normal gain. Saving an edit
creates the volume table if needed. Versions 1–4 store initial
``channel_panning`` values from 0 (left) through 2048 (center) to 4095
(right). For versions 6–9, use panning effects instead. Saving a change
to the header panning list in those versions raises ``ValueError``.

Envelopes and extensions
------------------------

GT2's ``volume_envelopes``, ``pitch_envelopes`` and ``panning_envelopes``
are dictionaries of numbered :class:`nodmod.GT2Envelope` objects. Set
the instrument's ``volume_envelope``, ``tone_envelope`` or
``panning_envelope`` to select a program. Zero disables it. The program's
``data`` holds native instruction bytes and ``key_off`` is a byte offset.
These programs are editable and preserved without interpreting their
instructions during note-event analysis.

Extended instruments can contain inline ``volume_points`` as up to 64
(tick, level) pairs, starting at tick 0 and using levels from 0 to 4096.
Note events approximate these volume curves by linear interpolation for
curves up to 4096 ticks. Additional mixing, pattern extensions and
unknown chunks are retained as opaque data. Their playback effects and
references inside them are outside the timing and editing model.
