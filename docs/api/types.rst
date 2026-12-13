Patterns, cells and samples
===========================

The base types the formats build on. Format-specific cells, samples and instruments
(``XMNote``, ``ITInstrument``, ``DBMSample``, ...) are documented on their format's page.

.. autoclass:: nodmod.Pattern
   :members:

.. autoclass:: nodmod.Note
   :members:

.. autoclass:: nodmod.MODNote

.. autoclass:: nodmod.Sample
   :members:

.. autoclass:: nodmod.EnvelopePoint
   :members:

File arguments
--------------

What loading, probing and saving take, for modules and WAV samples alike: a path or a binary
file object. Any object with ``read()`` (``write()`` to save) is taken for a file object, so
these are protocols: an open file, ``io.BytesIO``, a ``zipfile`` member, a ``gzip`` file or a
reader of your own all match, and text streams do not. They are importable from
``nodmod.types`` to annotate your own code (``from nodmod.types import FileSource``); they are
not in ``nodmod.__all__``.

.. autodata:: nodmod.types.FilePath
   :no-value:

.. autodata:: nodmod.types.FileSource
   :no-value:

.. autodata:: nodmod.types.FileTarget
   :no-value:

.. autoclass:: nodmod.types.BinaryReader()
   :members:

.. autoclass:: nodmod.types.BinaryWriter()
   :members:
