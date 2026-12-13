Sample data (PCM)
=================

Conversions between the sample data formats nodmod accepts: ``array('b')`` / ``array('h')``
integers, floats in ``[-1.0, 1.0)``, little-endian bytes and (optionally) NumPy arrays. The
``get_sample_pcm`` / ``set_sample_pcm`` song calls use them.

.. automodule:: nodmod.pcm
   :no-members:

.. autofunction:: nodmod.as_pcm

.. autofunction:: nodmod.pcm_to_floats

.. autofunction:: nodmod.floats_to_pcm

.. autofunction:: nodmod.pcm_to_numpy
