"""The files the openmpt123 oracle tier takes from its folder (#351)."""
from __future__ import annotations

import os

from nodmod import MEDSong, MODSong

from . import test_oracle_openmpt as oracle


def test_oracle_takes_octamed_files_whatever_their_name(tmp_path) -> None:
    names = {'song.med': 0, 'song.mmd1': 1, 'med.song': 2, 'noextension': 3, 'song.bin': 1}
    for name, version in names.items():
        song = MEDSong()
        song.version = version
        (tmp_path / name).write_bytes(song.to_bytes())
    (tmp_path / 'README.md').write_text('MMD1 files')
    (tmp_path / 'short').write_bytes(b'MM')
    files = oracle._oracle_files(str(tmp_path))
    assert sorted(p.name for p in files) == ['med.song', 'noextension', 'song.bin', 'song.med', 'song.mmd1']
    text = oracle.missing_formats(files)
    assert '20 of 21 formats' in text and ' med' not in text.split(';')[0] and text.endswith('OctaMED versions: MMDC')
    (tmp_path / 'song.mod').write_bytes(MODSong().to_bytes())
    os.remove(tmp_path / 'med.song')
    text = oracle.missing_formats(oracle._oracle_files(str(tmp_path)))
    assert '19 of 21 formats' in text and text.endswith('OctaMED versions: MMD2, MMDC')
