"""Effective instrument memory for XM (#19) and S3M (#20) read APIs.

A note cell without an instrument (``instrument_idx == 0``) plays with the
instrument most recently latched on its channel. These tests port the MOD
sample-memory suite to XM and S3M and add the ``off`` rule both formats need.
"""
from __future__ import annotations

import random

from nodmod import S3MSong, XMSample, XMSong
from .test_helpers import assert_true

FORMATS = (XMSong, S3MSong)


def _song(cls, n_patterns: int = 1, n_channels: int = 2):
    song = cls()
    song.n_channels = n_channels
    for _ in range(n_patterns - 1):
        song.add_pattern()
    return song


def _used(song, **kwargs) -> list[int]:
    """Instrument-level usage: XM instruments, S3M samples (S3M has no separate instrument layer)."""
    if isinstance(song, XMSong):
        return song.get_used_instruments(**kwargs)
    return song.get_used_samples(**kwargs)


def _eff(song, seq: int, row: int, ch: int) -> int:
    return song.get_note(seq, row, ch).instrument_idx


# -- rules ----------------------------------------------------------------


def test_note_without_instrument_recalls_latch_and_raw_is_untouched() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 0, 3, "C-5")
        song.set_note(0, 0, 4, 0, "E-5")
        song.set_note(0, 0, 8, 0, "G-5")
        name = cls.__name__
        assert_true(_eff(song, 0, 4, 0) == 3 and _eff(song, 0, 8, 0) == 3, f"{name}: note rows should recall instrument 3")
        assert_true(song.get_note(0, 4, 0, resolved=False).instrument_idx == 0, f"{name}: resolved=False must stay raw")
        assert_true(song.get_note_raw(0, 4, 0).instrument_idx == 0, f"{name}: get_note_raw must stay raw")
        assert_true(song.get_note(0, 4, 0).period == "E-5", f"{name}: resolved note keeps its period")


def test_first_note_without_instrument_resolves_to_zero() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 2, 0, "C-5")
        assert_true(_eff(song, 0, 2, 0) == 0, f"{cls.__name__}: nothing latched yet should resolve to 0")


def test_instrument_only_cell_latches() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 0, 5, "")
        song.set_note(0, 0, 1, 0, "D-4")
        assert_true(_eff(song, 0, 0, 0) == 5, f"{cls.__name__}: instrument-only cell keeps its raw instrument")
        assert_true(_eff(song, 0, 1, 0) == 5, f"{cls.__name__}: instrument-only cell should latch")


def test_empty_and_off_cells_do_not_take_or_clear_latch() -> None:
    for cls in FORMATS:
        song = _song(cls)
        name = cls.__name__
        song.set_note(0, 0, 0, 2, "C-5")
        song.set_note(0, 0, 1, 0, "off")
        song.set_note(0, 0, 3, 0, "C-5")
        assert_true(_eff(song, 0, 1, 0) == 0, f"{name}: key-off must not take the latched instrument")
        assert_true(_eff(song, 0, 2, 0) == 0, f"{name}: empty cell must not take the latched instrument")
        assert_true(_eff(song, 0, 3, 0) == 2, f"{name}: latch must survive empty and key-off cells")


def test_latch_is_per_channel() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 0, 1, "C-5")
        song.set_note(0, 1, 0, 7, "C-5")
        song.set_note(0, 0, 1, 0, "D-5")
        song.set_note(0, 1, 1, 0, "D-5")
        assert_true(_eff(song, 0, 1, 0) == 1 and _eff(song, 0, 1, 1) == 7, f"{cls.__name__}: latch must be channel-local")


def test_latch_carries_across_patterns_in_sequence_order() -> None:
    for cls in FORMATS:
        song = _song(cls, n_patterns=2)
        song.set_note(0, 0, 63, 4, "C-5")
        song.set_note(1, 0, 0, 0, "C-5")
        assert_true(_eff(song, 1, 0, 0) == 4, f"{cls.__name__}: latch should carry into the next order")


def test_pattern_reuse_depends_on_sequence_context() -> None:
    for cls in FORMATS:
        song = _song(cls, n_patterns=3)
        song.set_note(0, 0, 0, 1, "C-5")
        song.set_note(1, 0, 0, 2, "C-5")
        song.set_note(2, 0, 0, 0, "E-5")  # pattern 2 has a note with no instrument
        song.set_sequence([0, 2, 1, 2])
        name = cls.__name__
        assert_true(_eff(song, 1, 0, 0) == 1, f"{name}: pattern 2 after pattern 0 should resolve to 1")
        assert_true(_eff(song, 3, 0, 0) == 2, f"{name}: pattern 2 after pattern 1 should resolve to 2")


def test_reachable_scope_follows_played_order() -> None:
    for cls in FORMATS:
        song = _song(cls, n_patterns=3)
        song.set_note(0, 0, 0, 1, "C-5")
        song.set_effect(0, 1, 0, "B02")  # order 0 jumps to order 2 after row 0
        song.set_note(1, 0, 0, 9, "C-5")  # order 1 is never played
        song.set_note(2, 0, 0, 0, "E-5")
        name = cls.__name__
        assert_true(_eff(song, 2, 0, 0) == 9, f"{name}: sequence scope should latch skipped order 1")
        played = [r for r in song.iter_rows(reachable_only=True) if r.sequence_idx == 2 and r.row == 0]
        assert_true(played and played[0].cells[0].instrument_idx == 1, f"{name}: reachable scope should skip order 1")
        assert_true(_used(song, scope="reachable") == [1], f"{name}: reachable used samples")
        assert_true(_used(song, scope="sequence") == [1, 9], f"{name}: sequence used samples")


# -- API surface ----------------------------------------------------------


def test_iter_cells_and_iter_rows_resolved_and_raw() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 0, 3, "C-5")
        song.set_note(0, 0, 1, 0, "D-5")
        name = cls.__name__
        cell = next(c for c in song.iter_cells() if c.row == 1 and c.channel == 0)
        raw_cell = next(c for c in song.iter_cells(resolved=False) if c.row == 1 and c.channel == 0)
        assert_true(cell.instrument_idx == 3 and raw_cell.instrument_idx == 0, f"{name}: iter_cells resolved/raw")
        pool_cell = next(c for c in song.iter_cells(sequence_only=False) if c.row == 1 and c.channel == 0)
        assert_true(pool_cell.instrument_idx == 0, f"{name}: pattern-pool iteration has no context and stays raw")
        row = next(r for r in song.iter_rows() if r.row == 1)
        raw_row = next(r for r in song.iter_rows(resolved=False) if r.row == 1)
        assert_true(row.cells[0].instrument_idx == 3 and raw_row.cells[0].instrument_idx == 0, f"{name}: iter_rows")


def test_get_note_returns_stored_object_unless_resolution_differs() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 0, 3, "C-5")
        song.set_note(0, 0, 1, 0, "D-5")
        name = cls.__name__
        assert_true(song.get_note(0, 0, 0) is song.get_note_raw(0, 0, 0), f"{name}: unchanged cell should be the stored object")
        resolved = song.get_note(0, 1, 0)
        assert_true(resolved is not song.get_note_raw(0, 1, 0), f"{name}: resolved cell should be a detached copy")
        assert_true(song.get_note_rc(0, 1, 0).instrument_idx == 3, f"{name}: get_note_rc follows get_note")


def test_used_resources_resolved_vs_raw() -> None:
    for cls in FORMATS:
        song = _song(cls)
        song.set_note(0, 0, 0, 0, "C-5")  # nothing latched yet
        song.set_note(0, 0, 1, 2, "")     # instrument-only latch
        song.set_note(0, 1, 2, 4, "C-5")
        song.set_note(0, 0, 3, 0, "E-5")
        name = cls.__name__
        assert_true(_used(song) == [2, 4], f"{name}: resolved used samples")
        assert_true(_used(song, resolved=False) == [2, 4], f"{name}: raw used samples")
        assert_true(_used(song, order="first_use") == [2, 4], f"{name}: first-use order")


def test_xm_used_samples_resolve_through_keymap() -> None:
    song = _song(XMSong)
    inst = song.new_instrument("split")
    song.add_sample(inst, XMSample())
    song.add_sample(inst, XMSample())
    keymap = [0] * 96
    for i in range(48, 96):
        keymap[i] = 1
    song.instruments[inst - 1].sample_map = keymap
    song.set_note(0, 0, 0, inst, "C-1")   # low note -> local sample 0
    song.set_note(0, 0, 1, 0, "C-7")      # high note, no instrument -> local sample 1 via latch
    flat = [i for i, _ in enumerate((s for ins in song.instruments for s in ins.samples), start=1)]
    first_flat = sum(len(i.samples) for i in song.instruments[: inst - 1]) + 1
    assert_true(song.get_used_samples() == [first_flat, first_flat + 1], "XM resolved notes should map through the keymap")
    assert_true(song.get_used_samples(resolved=False) == [first_flat], "XM raw used samples ignore instrument-less notes")
    assert_true(len(flat) >= 2, "XM split instrument should expose two samples")
    assert_true(song.get_used_instruments() == [inst], "XM used instruments")


def test_cache_invalidated_by_mutators() -> None:
    for cls in FORMATS:
        song = _song(cls, n_patterns=2)
        name = cls.__name__
        song.set_note(0, 0, 0, 3, "C-5")
        song.set_note(1, 0, 0, 0, "D-5")
        assert_true(_eff(song, 1, 0, 0) == 3, f"{name}: initial resolution")
        song.set_note(0, 0, 10, 6, "C-5")
        assert_true(_eff(song, 1, 0, 0) == 6, f"{name}: set_note should invalidate")
        song.clear_pattern(0)
        assert_true(_eff(song, 1, 0, 0) == 0, f"{name}: clear_pattern should invalidate")
        song.set_note(1, 1, 0, 8, "C-5")
        song.swap_channels(0, 1)
        assert_true(_eff(song, 1, 0, 0) == 8 and _eff(song, 1, 0, 1) == 0, f"{name}: swap_channels should invalidate")
        song.clear_channel(0)
        assert_true(_used(song) == [], f"{name}: clear_channel should invalidate")
        song.set_note(0, 0, 0, 5, "C-5")
        song.set_note(0, 0, 1, 0, "C-5")
        song.clear_channel_notes(0)
        assert_true(_used(song) == [], f"{name}: clear_channel_notes should invalidate")
        song.set_note(0, 1, 0, 2, "C-5")
        song.set_note(0, 1, 1, 0, "C-5")
        song.set_sequence([1, 0])
        assert_true(_eff(song, 1, 1, 1) == 2, f"{name}: set_sequence should invalidate")
        song.n_channels = 1
        assert_true(_used(song) == [], f"{name}: channel resize should invalidate")


def test_invalidate_caches_after_direct_pattern_edit() -> None:
    from nodmod import MODSong

    for cls in (XMSong, S3MSong, MODSong):
        song = cls() if cls is MODSong else _song(cls)
        song.set_note(0, 0, 0, 3, "C-5" if cls is not MODSong else "C-2")
        song.set_note(0, 0, 1, 0, "D-5" if cls is not MODSong else "D-2")
        name = cls.__name__
        assert_true(_eff(song, 0, 1, 0) == 3, f"{name}: initial resolution")
        song.patterns[song.pattern_seq[0]].data[0][0].instrument_idx = 5  # direct edit bypasses setters
        song.invalidate_caches()
        assert_true(_eff(song, 0, 1, 0) == 5, f"{name}: invalidate_caches should refresh resolution")


# -- randomized cross-check against an independent oracle ------------------


def _oracle(song) -> tuple[dict, list[int], dict, list[int]]:
    """Reference resolution recomputed from raw cells, independent of nodmod's cache."""

    def walk(rows):
        latched: dict[int, int] = {}
        eff: dict = {}
        first: list[int] = []
        for key, pat, row in rows:
            for ch in range(pat.n_channels):
                note = pat.data[ch][row]
                raw, period = note.instrument_idx, note.period
                if raw > 0:
                    latched[ch] = raw
                    value = raw
                elif period not in ("", "off"):
                    value = latched.get(ch, 0)
                else:
                    value = raw
                eff[(*key, ch)] = value
                if value > 0 and value not in first:
                    first.append(value)
        return eff, first

    seq_rows = [
        ((s, r), song.patterns[p], r)
        for s, p in enumerate(song.pattern_seq)
        if 0 <= p < len(song.patterns)
        for r in range(song.patterns[p].n_rows)
    ]
    reach_rows = [((pr.visit_idx,), song.patterns[pr.pattern_idx], pr.row) for pr in song.iter_playback_rows()]
    seq_eff, seq_first = walk(seq_rows)
    reach_eff, reach_first = walk(reach_rows)
    return seq_eff, seq_first, reach_eff, reach_first


_PERIODS = ["", "", "off", "C-4", "D#5", "G-3", "A-6"]
_EFFECTS = ["", "", "", "B00", "B01", "B02", "C10", "A06"]


def _mutate(rng: random.Random, song) -> None:
    n_seq = len(song.pattern_seq)
    seq, row, ch = rng.randrange(n_seq), rng.randrange(64), rng.randrange(song.n_channels)
    op = rng.randrange(12)
    if op <= 3:
        song.set_note(seq, ch, row, rng.choice([0, 0, 0, 1, 2, 3, 4]), rng.choice(_PERIODS))
    elif op == 4:
        song.clear_note(seq, ch, row)
    elif op == 5:
        song.set_effect(seq, ch, row, rng.choice(_EFFECTS))
    elif op == 6:
        song.copy_row(seq, row, rng.randrange(n_seq), rng.randrange(64))
    elif op == 7 and song.n_channels > 1:
        song.swap_channels(0, song.n_channels - 1)
    elif op == 8 and len(song.patterns) < 6:
        song.add_pattern()
    elif op == 9:
        song.set_sequence([rng.randrange(len(song.patterns)) for _ in range(rng.randint(1, 6))])
    elif op == 10:
        song.clear_channel(ch)
    else:
        song.n_channels = rng.randint(1, 3)


def test_randomized_mutations_match_oracle() -> None:
    for cls in FORMATS:
        rng = random.Random(1234)
        song = _song(cls, n_patterns=3, n_channels=3)
        for step in range(250):
            _mutate(rng, song)
            if step % 5:
                continue
            seq_eff, seq_first, reach_eff, reach_first = _oracle(song)
            for (s, r, c), value in seq_eff.items():
                assert_true(_eff(song, s, r, c) == value, f"{cls.__name__} step {step}: get_note mismatch at {(s, r, c)}")
            cells = {(v.sequence_idx, v.row, v.channel): v.instrument_idx for v in song.iter_cells()}
            assert_true(cells == seq_eff, f"{cls.__name__} step {step}: iter_cells mismatch")
            reach = {}
            for visit, rv in enumerate(song.iter_rows(reachable_only=True)):
                for c, cell in enumerate(rv.cells):
                    reach[(visit, c)] = cell.instrument_idx
            assert_true(reach == reach_eff, f"{cls.__name__} step {step}: reachable iter_rows mismatch")
            assert_true(_used(song, order="first_use") == seq_first, f"{cls.__name__} step {step}: used (sequence)")
            assert_true(
                _used(song, scope="reachable", order="first_use") == reach_first,
                f"{cls.__name__} step {step}: used (reachable)",
            )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK: test_instrument_memory.py")
