Effects
=======

Decoding and writing effect-column text in each format's own syntax. The ``Song.set_*``
effect helpers (``set_vibrato``, ``set_tempo``, ...) use these tables.

.. automodule:: nodmod.effects
   :no-members:

.. py:data:: EFFECT_CODES
   :module: nodmod
   :type: dict[str, dict[str, str]]

   For every format (``'mod'``, ``'xm'``, ``'s3m'``, ``'it'``, ...), a ``dict`` from each named
   effect (``'vibrato'``, ``'volume_slide'``, ``'reverb'``, ...) to the format string that writes
   it in that format's effect column.

.. autofunction:: nodmod.decode_effect

.. autofunction:: nodmod.format_named_effect

.. autoclass:: nodmod.EffectInfo
   :members:

.. autofunction:: nodmod.is_speed_effect

.. autofunction:: nodmod.is_tempo_effect

.. autofunction:: nodmod.decode_mod_effect

.. autofunction:: nodmod.encode_mod_effect

.. autofunction:: nodmod.split_xy

.. autofunction:: nodmod.merge_xy
