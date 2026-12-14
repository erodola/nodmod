MED (OctaMED MMD0-MMD3, MMDC)
=============================

Format notes: `MED in Supported formats <../formats.html#med>`__ (what the format stores, how nodmod edits and times it).

.. automodule:: nodmod.medsong
   :no-members:

.. autoclass:: nodmod.MEDSong
   :members:
   :inherited-members: Song

.. autoclass:: nodmod.MEDNote
   :members:

.. autoclass:: nodmod.MEDSample
   :members:

.. autoclass:: nodmod.MEDSequence
   :members:

.. autoclass:: nodmod.MEDSynth
   :members:

The function below is importable from ``nodmod.medsong`` (``from nodmod.medsong import tempo_to_bpm``);
it is not in ``nodmod.__all__``. :meth:`~nodmod.MEDSong.tempo_to_bpm` gives the same for a song's own tempo mode.

.. autofunction:: nodmod.medsong.tempo_to_bpm
