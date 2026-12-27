Song (base class)
=================

Every format's song class derives from :class:`~nodmod.Song`, which holds the calls shared by
all formats: the order list and patterns, cell reading and writing, the named effect helpers,
iteration and views, playback timing, scaling, diffs, ASCII dumps and rendering. The format
pages list each class's own calls and the ones it overrides.

.. autoclass:: nodmod.Song
   :members:
   :inherited-members:

.. autofunction:: nodmod.musical_diff

.. autofunction:: nodmod.concatenate_songs
