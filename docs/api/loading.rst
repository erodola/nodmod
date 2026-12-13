Loading and probing
===================

:func:`~nodmod.load_song` detects the format from the file's content (and, for the few
formats without a signature, its name) and returns the matching ``Song`` subclass. Every
function here takes a path, an ``os.PathLike`` or a readable binary file object; the
``*_bytes`` variants take the module's bytes.

.. autofunction:: nodmod.load_song

.. autofunction:: nodmod.load_song_from_bytes

.. autofunction:: nodmod.probe_file

.. autofunction:: nodmod.probe_bytes

.. autofunction:: nodmod.detect_format

.. autofunction:: nodmod.detect_format_from_bytes

.. autoclass:: nodmod.ProbeResult
   :members:
