"""The registry of formats (#295 B8) and the detection rules built on it."""

from __future__ import annotations

import nodmod
from nodmod import _formats, loader, probe


def test_registry_names_every_format_once() -> None:
    names = [spec.name for spec in _formats.FORMATS]
    assert len(names) == len(set(names)) == 21
    assert set(_formats.BY_NAME) == set(names)


def test_song_types_come_from_the_registry() -> None:
    assert loader._SONG_TYPES == {spec.name: getattr(nodmod, spec.song_class) for spec in _formats.FORMATS}


def test_every_format_has_one_probe_of_its_kind() -> None:
    tables = {'head': probe._HEAD_PROBES, 'seeking': probe._SEEKING_PROBES, 'whole': probe._WHOLE_PROBES}
    for spec in _formats.FORMATS:
        assert [kind for kind, table in tables.items() if spec.name in table] == [spec.probe_kind]
        assert tables[spec.probe_kind][spec.name].__name__ == spec.probe
    assert sum(len(table) for table in tables.values()) == 21


def test_extension_fallback_and_corpus_extensions() -> None:
    assert probe._EXTENSION_FORMATS[0] == (('.mod',), 'mod')
    assert [fmt for _, fmt in probe._EXTENSION_FORMATS] == [spec.name for spec in _formats.FORMATS]
    assert _formats.EXTENSIONS == {
        '.mod', '.xm', '.s3m', '.it', '.stm', '.stx', '.mtm', '.669', '.digi', '.okt', '.okta', '.sfx', '.sfx2',
        '.mms', '.ptm', '.far', '.stp', '.ult', '.imf', '.mptm', '.dbm', '.mdl', '.ams', '.med', '.mmd0',
        '.mmd1', '.mmd2', '.mmd3', '.mmdc'}
    for spec in _formats.FORMATS:
        for ext in spec.extensions:
            assert nodmod.detect_format_from_bytes(b'\x00' * 16, filename=f'x{ext}') == spec.name
            assert nodmod.detect_format_from_bytes(b'\x00' * 16, filename=ext) == spec.name   # (a bare name)


def test_detection_rules_are_ordered_data() -> None:
    rules = probe._DETECTION_RULES
    assert {name for _, name, _ in rules} == set(_formats.BY_NAME)
    tiers = [tier for tier, _, _ in rules]
    assert tiers == sorted(tiers, key=['signature', 'weak', 'damaged'].index)
    order = [name for tier, name, _ in rules if tier == 'signature']
    assert order[:4] == ['xm', 'mptm', 'it', 's3m']        # MPTM before IT: both start with IMPM
    # Start-of-file signatures come before the MOD tag at byte 1080.
    first_mod = next(i for i, (_, name, _) in enumerate(rules) if name == 'mod')
    assert all(i < first_mod for i, (tier, _, _) in enumerate(rules) if tier == 'signature')
