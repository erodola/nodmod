Digital Symphony
================

:class:`nodmod.DSymSong` reads and writes Acorn Archimedes Digital Symphony
versions 0 and 1. New songs use version 1, four channels, one blank
64-row pattern and 63 sample slots. The signature identifies the format
even if a file has no extension. The usual extension is ``.dsym``.

.. code-block:: python

    from nodmod import DSymSong, load_song_from_bytes

    song = DSymSong()
    song.set_default_tempo(125)
    song.set_effect(0, 1, 4, "903")
    song.set_effect_enabled(0x09, False)
    restored = load_song_from_bytes(song.to_bytes())
    assert restored.get_note_raw(0, 4, 1).effect == "903"
    assert not restored.get_effect_enabled(0x09)

Orders and tracks
-----------------

Each of up to 4,096 orders stores one track reference per channel. A
track holds 64 rows. Several channels and orders can name the same track.
When loading a file, nodmod gives each order its own editable pattern.
Changing a cell in one of those patterns leaves the other copies alone.
If you deliberately reuse a pattern index in ``pattern_seq`` while editing,
all its occurrences still refer to that pattern until the next load.

A save keeps unmodified order and track blocks, including their original
compression. A sequence or note edit rebuilds the table, sharing identical
tracks and using a special reference for silence. Only patterns in the
sequence are stored. The format allows 1–8 channels and 4,096 distinct
tracks. To bound memory use, nodmod accepts at most 262,144 nonempty
cells across the sequence, counting repeated track references separately.

Notes and effects
-----------------

* Notes range from ``C-4`` to ``B-6``. Middle C (MIDI 60) is ``C-5``.
  Sample numbers run from 1 to 63. Zero recalls the channel's last sample.
* Write short commands such as ``C20`` for volume 32, ``E62`` for two
  pattern repeats and ``D12`` to break to row 18. Pattern breaks use
  hexadecimal row numbers.
* The full form has two hexadecimal command digits and three parameter
  digits. This preserves commands that combine pitch and volume slides.
  The command ranges from ``00`` to ``3F`` and the parameter from
  ``000`` to ``FFF``. A command that fits the short form is shown that way.
* ``F01`` through ``FFF`` set speed in ticks per row. Tempo uses a
  separate command in eighths of a BPM. For example, ``2F3E8`` sets
  125 BPM. Playback rounds positive settings to a whole BPM in 1–255.
  The default speed and tempo setters write commands on the first row.
* ``set_panning`` takes 0 (left) to 255 (right), mapped to seven positions.
  Native command ``30001`` is left, ``30004`` center and ``30007`` right.
  ``set_sample_offset`` takes steps of 256 frames, two native offset units.
  The raw argument counts 128-frame units. For example, ``903`` retains
  argument 3, but playback rounds down to frame 256 and the decoded
  effect's ``value`` is 1.
* ``2Bxxx`` combines a row break with a jump to the current order in
  free effect columns. A jump to its right resets the target row to zero.
  ``32000`` stops the sounding note.

The command mask can disable individual commands without erasing any
cells. For instance, ``song.get_effect_enabled(0x2F)`` tells whether tempo
commands play. Use ``song.set_effect_enabled(0x2F, True)`` to enable them
throughout the module. Editing a cell leaves the mask alone.

Sample storage and limits
-------------------------

Sample lengths and forward loop points are in frames and must be even.
When importing a WAV yields an odd frame count after resampling, nodmod
appends a frame of silence. Loops play when longer than two frames. The title occupies at most
255 bytes and each sample name at most 127. The song's ``message``
stores its separate comment text.

The loader accepts signed 8-bit and little-endian 16-bit PCM, logarithmic
samples, LZW-packed differences, and sigma-delta streams with linear or
logarithmic levels. Logarithmic levels expand to signed 16-bit samples.
Reading lengths, visiting notes and saving an untouched song leave the
waveforms undecoded. Replacing audio writes linear PCM at the supplied
width. Unchanged audio retains its original encoding even after inspection.

Packed orders, tracks, samples and message share a decompression budget
(default 64 MiB). For packed tables the budget also counts four bytes per
additional nonempty cell copied from a shared track. Use
``max_decompressed_bytes`` on :func:`nodmod.load_song_from_bytes` or
``DSymSong.load`` to limit expansion. The probe checks the header and
track references. Loading validates the complete streams.
