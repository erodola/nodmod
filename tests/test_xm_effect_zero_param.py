"""XM effects with a zero parameter must load as 3-char text (e.g. 'C00').

Packed XM cells may store the effect type without the parameter byte when the
parameter is zero. nodmod's writer does this, and so do common trackers; the
loader used to return just the letter ('C'), so effects changed text across a
save/reload.
"""
from __future__ import annotations

import os

from nodmod import XMSong
from .test_helpers import assert_true

EFFECTS = ["800", "300", "400", "C00", "A00", "R00", "900", "E00", "600", "B00", "F00"]


def test_xm_zero_param_effects_roundtrip(tmp_dir: str) -> None:
    song = XMSong()
    song.n_channels = 1
    for row, effect in enumerate(EFFECTS):
        song.set_effect(0, 0, row, effect)
    path = os.path.join(tmp_dir, "zero_param.xm")
    song.save(path, verbose=False)

    reloaded = XMSong()
    reloaded.load(path, verbose=False)
    got = [reloaded.patterns[0].data[0][row].effect for row in range(len(EFFECTS))]
    assert_true(got == EFFECTS, f"XM zero-parameter effects should keep their 3-char form, got {got}")
