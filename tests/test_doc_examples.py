"""Run Markdown and reStructuredText Python examples in document order with disposable input and output files."""
import gzip
import importlib.util
import re
import subprocess
import textwrap
import zipfile
from pathlib import Path

import pytest

from nodmod import ITSong, MODSong, XMSong, load_song

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / 'README.md', *(path for path in sorted((ROOT / 'docs').rglob('*'))
                              if path.suffix in ('.md', '.rst') and '_build' not in path.parts)]
CODE = re.compile(r'^\s*```(?:python|py)\s*\n(.*?)^\s*```\s*$', re.M | re.S)


RST_CODE = re.compile(r'^\.\. code-block:: (?:py|python)[ \t]*\n\n((?:(?:[ \t]+[^\n]*)?\n)+)', re.M)


@pytest.mark.parametrize('page', PAGES, ids=lambda path: str(path.relative_to(ROOT)))
def test_python_examples(page, tmp_path, monkeypatch):
    text = page.read_text(encoding='utf-8')
    blocks = ([textwrap.dedent(body) for body in RST_CODE.findall(text + '\n')]
              if page.suffix == '.rst' else CODE.findall(text))
    if not blocks:
        return
    monkeypatch.chdir(tmp_path)
    Path('music').mkdir()
    Path('songs').mkdir()
    mod = MODSong()
    mod.load_sample_from_raw([0.25, -0.25] * 512, 1)
    mod.save('music/spice_it_up.mod')
    Path('songs/tune.mdz').write_bytes(gzip.compress(mod.to_bytes()))
    xm = XMSong()
    for _ in range(3):
        xm.load_sample_from_raw(xm.new_instrument('Test'), bytes(512), 1)
    xm.set_note(0, 0, 0, 3, 'C-5')
    xm.save('music/catch_22.xm')
    xm.save_instrument(1, 'pad.xi')
    for path in ('mods.zip', 'songs/pack.zip'):
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('song.xm', xm.to_bytes())
    it = ITSong()
    it.load_sample_from_raw(bytes(512), 1)
    it.new_instrument('Test', sample_idx=1)
    it.save_sample(1, 'snare.its')

    def render(args, **kwargs):
        # Exercise the public render call up to the optional external process.
        assert load_song(args[1]).patterns
        Path(args[1] + '.wav').write_bytes(b'RIFF')
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, 'run', render)
    scope = {}
    for i, block in enumerate(blocks, 1):
        if 'import numpy' in block and importlib.util.find_spec('numpy') is None:
            continue  # the second CI pass installs NumPy
        exec(compile(block, f'{page.name} example {i}', 'exec'), scope)
