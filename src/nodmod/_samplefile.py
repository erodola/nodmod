"""Standalone sample and instrument files: picking the type and applying 8SVX metadata (#236).

Saving: ``file_format`` names the type (``'wav'``, ``'its'``, ``'8svx'``, ``'xi'``, ``'iti'``); with
``None`` the target's extension picks it (case-insensitive). An unknown extension, an in-memory
target, or an extension naming a type this format or this sample cannot take gives the method's
default type (WAV for samples), so calls without ``file_format`` write what they wrote before #236.
Only an explicit ``file_format`` the method cannot write raises ``ValueError``.

Loading: :func:`nodmod._wav.read_wav` reads 8SVX files too, by their header bytes. A format's
``load_sample`` decorated with :func:`loads_sample_files` then gives the new sample the 8SVX
file's name, volume and loop (moved with the audio when the format resamples it), and can hand
``.its`` files (``IMPS``) to a loader of the format's own.
"""

from __future__ import annotations

import functools
import inspect
import io
import os
import sys
import warnings
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from . import _iff8svx, _module_io, _wav
from ._song_util import _user_stacklevel

_EXTENSIONS = {
    '.wav': 'wav', '.its': 'its', '.8svx': '8svx', '.iff': '8svx', '.svx': '8svx',
    '.xi': 'xi', '.iti': 'iti',
}
KNOWN_TYPES = ('wav', 'its', '8svx', 'xi', 'iti')
_NAME_LENGTHS = (40, 32, 31, 30, 28, 26, 25, 22, 20, 12, 8)

_F = TypeVar('_F', bound=Callable[..., Any])


class _Inferred(str):
    """A file type picked from the target's extension: :func:`write` falls back to WAV where the
    sample cannot be stored that way, as an unknown extension does."""


def resolve(target, file_format: str | None, allowed: tuple[str, ...], what: str) -> str:
    """The file type to write: ``file_format``, or the one ``target``'s extension names
    (``allowed[0]`` for an unknown extension, an in-memory target, or a type not in ``allowed``).

    Raises ValueError for an explicit ``file_format`` ``what`` cannot write here, naming the ones it can.
    """
    if file_format is None:
        ext = os.path.splitext(_wav.source_name(target))[1].lower()
        kind = _EXTENSIONS.get(ext, allowed[0])
        return _Inferred(kind if kind in allowed else allowed[0])
    else:
        if not isinstance(file_format, str):
            raise TypeError(f"file_format must be a string or None, not {type(file_format).__name__}.")
        kind = file_format.lower()
    if kind not in allowed:
        names = ', '.join(repr(k) for k in allowed)
        raise ValueError(f"{what} cannot write {kind!r} files here (it writes {names}).")
    return kind


def _loop_of(smp, above: int | None = None) -> tuple[int, int]:
    """A sample's loop as (start, length), (0, 0) when it has none.

    With ``above``, a sample without a loop type loops when its length is above it (the song's rule);
    else its family's rule applies.
    """
    start, length = int(getattr(smp, 'repeat_point', 0)), int(getattr(smp, 'repeat_len', 0))
    loop_type = getattr(smp, 'loop_type', None)
    if loop_type is not None:
        on = loop_type != 0 and length > 0
    elif above is not None:
        on = length > above
    elif hasattr(smp, 'c2spd'):            # S3M family: a loop is on when its length is above 0
        on = length > 0
    elif _is_med_sample(smp):               # MED: a loop of 2 frames (1 word) or more, cut at the sample's end, is on
        on = min(length, smp._loop_frames() - start) > 1
    else:                                   # ProTracker family: 2 frames or fewer is no loop
        on = length > 2
    return (start, length) if on else (0, 0)


def loop_starts_inside(smp) -> bool:
    """Whether a sample's loop starts before its last frame ends: one starting at or past the end plays
    as no loop (saves and 8SVX files drop it). An OPL instrument, which has no frames, is not checked."""
    if getattr(smp, 'is_adlib', False) or getattr(smp, 'opl_patch', None) is not None:
        return True
    return smp.repeat_point < smp._frame_count()


def _is_med_sample(smp) -> bool:
    med = sys.modules.get('nodmod.medsong')     # (not imported: no MED sample exists without it)
    return med is not None and isinstance(smp, med.MEDSample)


def write(target, audio: _wav.WavAudio, smp, kind: str, *, volume_max: int | None = 64,
          name: str | None = None, loop_above: int | None = None) -> None:
    """Write ``audio`` (a sample's data, ``smp`` for its metadata; ``name`` for the sample's name if
    given) as a WAV or 8SVX file."""
    if kind == 'wav' or (isinstance(kind, _Inferred) and (audio.width != 1 or audio.channels != 1
                                                           or not 1 <= audio.rate <= 0xFFFF)):
        _wav.write_wav(target, audio)       # (an extension 8SVX cannot take: a WAV, as before #236)
        return
    if audio.width != 1:
        raise ValueError(f"8SVX files hold 8-bit samples; this sample is {8 * audio.width}-bit "
                         "(save it as 'wav', or convert it to 8 bits first).")
    if audio.channels != 1:
        raise ValueError("8SVX files hold mono samples; this sample is stereo (save it as 'wav').")
    frames = len(smp.waveform)
    start, length = _loop_of(smp, loop_above)
    if length and frames and len(audio.samples) != frames:      # resampled: the loop moves with the audio
        ratio = len(audio.samples) / frames
        start, length = round(start * ratio), round(length * ratio)
    n = len(audio.samples)
    start = max(0, min(start, n))           # (a negative loop start counts from the first frame)
    length = max(0, min(length, n - start))
    volume = _iff8svx.FULL_VOLUME
    if volume_max and getattr(smp, 'use_volume', True):
        volume = round(min(volume_max, max(0, int(getattr(smp, 'volume', volume_max)))) * _iff8svx.FULL_VOLUME
                       / volume_max)
    data = _iff8svx.write(audio.samples, audio.rate, (getattr(smp, 'name', '') if name is None else name) or '', volume, start, length)
    _module_io.write(target, data)


# ---- loading ------------------------------------------------------------------------------------------

@dataclass
class _Capture:
    stereo: bool
    svx: _iff8svx.Svx | None = None


_ACTIVE: ContextVar[_Capture | None] = ContextVar('nodmod_sample_file', default=None)


def audio_from_8svx(data: bytes, source) -> _wav.WavAudio:
    """An 8SVX file's audio, for :func:`nodmod._wav.read_wav` (its metadata goes to the active load)."""
    svx = _iff8svx.read(data, repr(source) if not _module_io.is_reader(source) else
                        (repr(_wav.source_name(source)) if _wav.source_name(source) else 'The 8SVX data'))
    capture = _ACTIVE.get()
    for text in svx.warnings:
        warnings.warn(text, stacklevel=_user_stacklevel())
    channels = svx.channels
    if len(channels) == 2 and not (capture is not None and capture.stereo):
        warnings.warn(f"{_wav.source_name(source) or 'The 8SVX data'} is a stereo 8SVX file; "
                      "only its left channel is loaded.", stacklevel=_user_stacklevel())
        channels = channels[:1]
    if capture is not None and capture.svx is None:
        capture.svx = svx
    if len(channels) == 2:
        samples = [v for frame in zip(channels[0], channels[1]) for v in frame]
    else:
        samples = list(channels[0])
    return _wav.WavAudio(samples, 1, len(channels), svx.rate)


def _set_name(song, addr: tuple, name: str) -> None:
    for n in (len(name),) + tuple(n for n in _NAME_LENGTHS if n < len(name)):
        try:
            song.set_sample_name(*addr, name[:n].rstrip(' '))
            return
        except ValueError:
            continue


def _apply(song, addr: tuple, svx: _iff8svx.Svx, volume_max: int | None) -> None:
    """Give a loaded sample the 8SVX file's name, volume and loop."""
    if svx.name:
        _set_name(song, addr, svx.name)
    if volume_max:
        try:
            song.set_sample_volume(*addr, min(volume_max, round(svx.volume * volume_max / _iff8svx.FULL_VOLUME)))
        except NotImplementedError:         # (669: samples have no volume)
            pass
    if svx.loop_length:
        frames = len(song.get_sample(*addr).waveform)
        ratio = frames / svx.frames if svx.frames else 1.0
        start = min(frames, round(svx.loop_start * ratio))
        length = min(frames - start, round(svx.loop_length * ratio))
        if song._SAMPLE_FILE_LOOP_WORDS:        # loops stored in words: the loop the file will keep
            start, length = start & ~1, (start + length) // 2 * 2 - (start & ~1)
        if length > 0:
            try:
                song.set_sample_loop(*addr, start, length)
            except ValueError as exc:
                try:                          # formats that store loops in words
                    song.set_sample_loop(*addr, start & ~1, (start + length) // 2 * 2 - (start & ~1))
                except ValueError:
                    warnings.warn(f"The 8SVX file's loop is not kept: {exc}", stacklevel=_user_stacklevel())


def _head(source) -> tuple[bytes, Any]:
    """The first 4 bytes of a sample file, and the source to read it whole from afterwards
    (a stream that cannot seek back is read here, and given as a ``BytesIO`` with its name)."""
    if _module_io.is_reader(source):
        if (isinstance(source, io.IOBase) and _module_io.seekable(source) and _module_io.seeks_back(source)
                and _module_io.try_seek(source, 0)):
            _module_io.check_binary(source, 'rb')
            head = _module_io.as_read_bytes(source.read(4), source)
            if _module_io.try_seek(source, 0):
                return head, source
            data = head + _module_io.as_read_bytes(source.read(), source)    # (it said it could go back)
        else:                                 # a stream that cannot go back (a pipe, gzip over one): buffered
            data = _wav._read_bytes(source)
        copy = io.BytesIO(data)
        name = getattr(source, 'name', None)
        if isinstance(name, (str, bytes, os.PathLike)):
            copy.name = name
        return data[:4], copy
    with open(os.fspath(source), 'rb') as handle:
        return handle.read(4), source


def loads_sample_files(where: Callable[[Any, dict], tuple], *, stereo: bool | Callable[[Any], bool] = False,
                       its: str | None = None) -> Callable[[_F], _F]:
    """Decorate a format's ``load_sample`` so it loads 8SVX files with their metadata (and ``.its``
    files, through the method named ``its``, called as ``its(data, name)``).

    ``where(result, arguments)`` gives the setter address of the loaded sample (``(sample_idx,)`` or
    ``(instrument_idx, sample_idx)``); ``stereo`` says whether the format keeps stereo samples. The
    volume maps to the song's ``_SAMPLE_FILE_VOLUME_MAX`` (full volume; None: the format has none).
    Only the outermost decorated call applies the metadata (a subclass's ``load_sample`` that calls
    its base's applies it after its own changes).
    """
    def decorate(fn: _F) -> _F:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if _ACTIVE.get() is not None:
                return fn(self, *args, **kwargs)
            arguments = signature.bind(self, *args, **kwargs).arguments
            if its is not None:
                head, source = _head(arguments['fname'])
                if head == b'IMPS':
                    return getattr(self, its)(_wav._read_bytes(source), arguments.get('name'))
                if source is not arguments['fname']:
                    arguments['fname'] = source
                    args, kwargs = (), {k: v for k, v in arguments.items() if k != 'self'}
            capture = _Capture(stereo(self) if callable(stereo) else stereo)
            token = _ACTIVE.set(capture)
            try:
                result = fn(self, *args, **kwargs)
            finally:
                _ACTIVE.reset(token)
            if capture.svx is not None:
                svx = capture.svx
                if arguments.get('name') is not None:
                    svx = _iff8svx.Svx(svx.channels, svx.rate, '', svx.volume, svx.loop_start, svx.loop_length)
                _apply(self, where(result, arguments), svx, self._SAMPLE_FILE_VOLUME_MAX)
            return result
        return wrapper  # type: ignore[return-value]
    return decorate
