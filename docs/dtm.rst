Digital Tracker
===============

:class:`nodmod.DTMSong` reads and writes Digital Tracker and Digital Home
Studio modules (``.dtm``). New songs use version ``'2.04'``, four channels
and one blank 64-row pattern. Loading adopts the file's layout, available
as ``song.version``. There are 63 sample slots, up to 32 channels, 128 orders
and 128 patterns of 1–1,024 rows each.

.. code-block:: python

    from array import array
    from nodmod import DTMSong, load_song_from_bytes

    song = DTMSong()
    song.set_sample_pcm(1, array("b", [0, 40, -40, 0] * 16))
    song.set_sample_loop(1, 0, 64)
    song.set_note(0, 1, 8, 1, "C-4", volume=32)
    song.set_speed(0, 0, 0, 3)
    saved = song.to_bytes()
    restored = load_song_from_bytes(saved)
    assert restored.get_note_raw(0, 8, 1).volume == 32
    assert restored.to_bytes() == saved

Notes and effects
-----------------

Middle C (MIDI 60) is ``C-4`` and plays at the sample's base rate.
Choose a layout with the ``version`` keyword when constructing a song.

* ``'legacy'`` stores periods, with pitches from ``C-1`` through ``B-7``.
  Reading a nonstandard period gives the nearest note. Editing the
  other columns preserves the original period.
* ``'2.04'`` accepts ``C-0`` through ``D-8`` and volume column values 0–62.
* ``'2.06'`` accepts ``C#0`` through ``B-8``, ``off`` and volume column
  values 1–64. In a timed track, the last nonzero value in each column
  determines the cell for that row. Editing the cell replaces its events
  with one event at the start of the row. Other rows retain their timed
  events. Copying or swapping entire channels also carries their sub-row
  timing. A pattern can hold up to 65,535 ticks.

Use ``volume=-1`` to clear the volume column. The legacy layout has only
an effect column for volume. In every version ``set_volume`` writes an
effect from ``C00`` (silent) to ``C40`` (full volume). Version 2.06 also
supports ``G`` and ``H`` for global volume and its slide, ``P`` for panning
slide, ``R`` for retrigger, ``T`` for tremor and ``Y`` for panbrello.
For example, ``decode_effect('G40', 'dtm')`` and
``decode_effect('G40', 'dtm206')`` both identify global volume.
``scale_volume`` scales both the volume column and volume effects, limiting
each to its own range. For example, scaling a 2.06 volume column down
to zero leaves it at 1. Use ``C00`` to silence the row.

Timing and loops
----------------

``F01`` through ``F1F`` set ticks per row. ``F20`` through ``FFF`` set BPM.
On files with the ``SV19`` tempo extension, ``default_tempo`` includes
the fractional BPM. ``scale_tempo`` uses the full value. Assigning to
``initial_tempo`` sets whole BPM and clears the fraction.

A jump (``Bxx``) and break (``Dxx``) can select both the next order and
its starting row. For example, ``B02`` followed on the same row by ``D62``
jumps to order 2, row 62. Each channel has its own ``E6x`` loop counter.
Completing a loop advances its target to the following row. When a
pattern delay (``EEx``) coincides with a loop jump, playback resumes one
row after the loop start.

Sample storage
--------------

Instruments use slots 1–63. Each holds a :class:`nodmod.DTMSample`.
Use ``song.get_sample_pcm(1)`` for a copy of the mono or left channel
and ``song.get_sample_pcm(1, right=True)`` for the right channel.
PCM is signed 8- or 16-bit. On disk, 16-bit values are big-endian and
stereo channels are interleaved. Lengths and forward loop coordinates
in Python use frames. A loop needs at least two frames.

To replace both planes, write the left plane first. ``set_sample_pcm``
resets a stereo slot to mono. Use matching frame counts and widths.

.. code-block:: python

    from array import array
    from nodmod import DTMSong, load_song_from_bytes

    song = DTMSong()
    song.set_sample_pcm(1, array("h", [1000, -1000] * 32))
    sample = song.get_sample(1)
    sample.waveform_right = array("h", [500, -500] * 32)
    sample.is_stereo = True
    restored = load_song_from_bytes(song.to_bytes())
    assert restored.get_sample_pcm(1, right=True) == sample.waveform_right

Reading a sample's name or length and saving the module leave its PCM
undecoded. A legacy module can override all instrument rates with one
common rate. Retuning a slot writes the effective rates separately.
A save preserves unknown chunks and opaque instrument extensions,
including envelope data. Titles allow up to 128 Latin-1 bytes and sample
names up to 22.
