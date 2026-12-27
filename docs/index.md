# nodmod

nodmod is a Python library for reading, editing and writing tracker modules in 29 formats, including MOD, XM, S3M and IT (see [Supported formats](formats.md)). You load or create a song, edit its patterns, notes, effects, samples and instruments in Python, and save it back, to a file or to memory. It has no dependencies outside the standard library; NumPy is optional.

```bash
pip install nodmod
```

```python
from nodmod import load_song

song = load_song("music/spice_it_up.mod")     # the format is detected from the file
print(song.songname, song.get_song_duration())

song.clear_channel_notes(2)                   # channels and rows are 0-based
song.save("music/edited.mod")
```

- [Usage guide](usage.md): loading and saving (also in memory), and how patterns, cells, samples and instruments are addressed.
- [Supported formats](formats.md): what each of the 29 formats supports, and its details.
- [Compare played rows](comparison.md) and [compact a copy](compaction.md).
- [Split synchronized stems](stems.md) and [join compatible songs](concatenation.md).
- [API reference](api/index.rst): every class and function in `nodmod.__all__`.

The source, the README with more examples, and the issue tracker are on [GitHub](https://github.com/erodola/nodmod); releases are on [PyPI](https://pypi.org/project/nodmod/), and the [changelog](https://github.com/erodola/nodmod/blob/main/CHANGELOG.md) lists what changed in each.

```{toctree}
:hidden:
:maxdepth: 2

usage
comparison
compaction
stems
concatenation
formats
dtm
dsym
graoumf
api/index
```
