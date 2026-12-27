"""Read-only tracker module inspection via python -m nodmod."""
from __future__ import annotations

import argparse
import errno
import json
import os
import sys
from contextlib import suppress
from dataclasses import asdict
from typing import TYPE_CHECKING, TextIO

from .probe import ProbeResult, probe_file

if TYPE_CHECKING:
    from .song import Song

_STATUS = 'Exit status is 0 on success, 1 for input errors and 2 for invalid arguments.'


def _text(value: object) -> str:
    """Escape terminal controls in untrusted paths and song fields."""
    return ''.join(ch if ch.isprintable() else ascii(ch)[1:-1] for ch in str(value))


def _write_line(line: str, stream: TextIO) -> None:
    """Keep printable characters on redirected, limited-encoding streams."""
    try:
        print(line, file=stream)
    except UnicodeEncodeError:
        # Several distinct code pages report the generic codec name "charmap".
        encoding = getattr(stream, 'encoding', None) or 'ascii'
        print(line.encode(encoding, 'backslashreplace').decode(encoding), file=stream)


def _output(line: str | None = None) -> None:
    """Write a line or flush buffered output, normalizing Windows pipe errors."""
    try:
        if line is None:
            sys.stdout.flush()
        else:
            _write_line(line, sys.stdout)
    except OSError as error:
        # Windows can report EINVAL when a pipe reader exits. Only translate
        # errors from stdout, since EINVAL on an input file is a real failure.
        if sys.platform == 'win32' and error.errno == errno.EINVAL:
            raise BrokenPipeError(errno.EPIPE, 'Broken pipe') from error
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='python -m nodmod', description=__doc__, epilog=_STATUS)
    commands = parser.add_subparsers(dest='command', required=True)
    probe = commands.add_parser('probe', help='check files without loading their patterns', epilog=_STATUS)
    probe.add_argument('paths', metavar='path', nargs='+')
    info = commands.add_parser('info', help='show song details and playback duration', epilog=_STATUS)
    info.add_argument('path')
    for cmd in (probe, info):
        cmd.add_argument('--json', action='store_true', help='write machine-readable JSON')
    dump = commands.add_parser('dump', help='print tracker rows in order', epilog=_STATUS)
    dump.add_argument('path')
    selector = dump.add_mutually_exclusive_group()
    selector.add_argument('--sequence', type=int, metavar='IDX', help='one order-list position (0-based)')
    selector.add_argument('--pattern', type=int, metavar='IDX', help='one stored pattern number (0-based)')
    return parser


def _probe(paths: list[str], as_json: bool) -> int:
    failed = False
    records = []
    for path in paths:
        try:
            result = probe_file(path)
        except (OSError, ValueError, RuntimeError) as error:
            result = ProbeResult(path, None, False, None, (), (str(error),), {})
        if not result.supported:
            failed = True
            _write_line(f"{_text(path)}: {_text(', '.join(result.errors) or 'unsupported file')}", sys.stderr)
        if as_json:
            records.append(asdict(result))
        else:
            # Keep checking inputs even after the consumer has stopped reading.
            with suppress(BrokenPipeError):
                _print_probe(path, result)
    if as_json:
        with suppress(BrokenPipeError):
            _output(json.dumps(records))
    return int(failed)


def _print_probe(path: str, result: ProbeResult) -> None:
    status = 'supported' if result.supported else 'unsupported'
    _output(f"{_text(path)}: {result.detected_format or 'unknown'} ({status})")
    for name, value in result.metadata.items():
        _output(f"  {name}: {_text(value)}")
    for warning in result.warnings:
        _output(f"  warning: {_text(warning)}")


def _dump(song: Song, sequence: int | None, pattern: int | None) -> None:
    entries = song._ascii_pattern_entries(pattern is None)
    if sequence is not None:
        entries = [pair for pair in entries if pair[0] == sequence]
        if not entries:
            raise ValueError(f'No pattern at sequence position {sequence}')
    if pattern is not None:
        if not 0 <= pattern < len(song.patterns):
            raise ValueError(f'No stored pattern {pattern}')
        entries = [(None, pattern)]
    for line in song._ascii_lines(entries, True):
        _output(_text(line))


def main(argv: list[str] | None = None) -> int:
    """Return zero on success or one if any input failed inspection."""
    args = _parser().parse_args(argv)
    if args.command == 'probe':
        return _probe(args.paths, args.json)

    from .loader import load_song
    try:
        song = load_song(args.path)
        if args.command == 'dump':
            _dump(song, args.sequence, args.pattern)
        else:
            info = asdict(song.view())
            info.update(n_orders=len(song.pattern_seq), duration_seconds=song.get_duration(),
                        warnings=song.load_warnings)
            if args.json:
                _output(json.dumps(info))
            else:
                for name, value in info.items():
                    _output(f"{name}: {_text(value)}")
    except BrokenPipeError:
        raise  # The output consumer closed its pipe. The input did not fail.
    except (OSError, ValueError, RuntimeError, IndexError) as error:
        _write_line(f"{_text(args.path)}: {_text(error)}", sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    status = 0
    try:
        status = main()
        _output()
    except BrokenPipeError:
        # A short reader such as head is done. Redirect the interpreter's
        # final flush too, without changing signal handlers for library users.
        with open(os.devnull, 'wb') as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
    sys.exit(status)
