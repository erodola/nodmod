"""Read-only inspection from the terminal."""
import json
import subprocess
import sys

import pytest

from nodmod import MODSong, load_song
from nodmod.__main__ import main
from .test_format_contract import formats, populated


def run(*args):
    return subprocess.run([sys.executable, '-m', 'nodmod', *args], text=True, capture_output=True)


@formats
def test_cli_formats(spec, tmp_path, capsys):
    path = tmp_path / ('test.' + spec.name)
    song = populated(spec)
    payload = song.to_bytes()
    path.write_bytes(payload)
    assert main(['probe', str(path), '--json']) == 0
    probe, = json.loads(capsys.readouterr().out)
    assert probe['supported'] and not probe['errors']
    assert main(['info', '--json', str(path)]) == 0
    info = json.loads(capsys.readouterr().out)
    loaded = load_song(path)
    assert info['duration_seconds'] == pytest.approx(loaded.get_duration())
    assert info['n_channels'] == loaded.n_channels
    assert info['n_orders'] == len(loaded.pattern_seq)
    assert main(['dump', str(path)]) == 0
    assert capsys.readouterr().out.rstrip() == loaded.to_ascii(include_headers=True).rstrip()
    assert path.read_bytes() == payload


def test_probe_continues_after_bad_input(tmp_path):
    missing = tmp_path / 'absent'
    bad = tmp_path / 'unknown'
    bad.write_bytes(b'unknown data')
    good = tmp_path / 'with space.mod'
    MODSong().save(good)
    result = run('probe', missing, bad, good, '--json')
    assert result.returncode == 1
    assert 'absent' in result.stderr and 'unknown' in result.stderr
    assert 'Traceback' not in result.stderr
    records = json.loads(result.stdout)
    assert [r['supported'] for r in records] == [False, False, True]
    assert records[0]['errors'] and records[1]['errors']
    assert records[2]['detected_format'] == 'mod'
    assert run('probe', good).returncode == 0


def test_dump_order_or_pool(tmp_path, capsys):
    song = MODSong()
    song.add_pattern()
    song.set_sequence([1, 0])
    song.set_note(0, 0, 0, 1, 'D-4')
    path = str(tmp_path / 'song.mod')
    song.save(path)
    assert main(['dump', path, '--sequence', '0']) == 0
    result = capsys.readouterr().out
    assert 'unique pattern 1' in result and 'D-4' in result and result.count('# Pattern') == 1
    assert main(['dump', path, '--pattern', '0']) == 0
    result = capsys.readouterr().out
    assert 'pool 0' in result and 'D-4' not in result
    for option in ('--sequence', '--pattern'):
        for index in ('-1', '2'):
            assert main(['dump', path, option, index]) == 1
            out, err = capsys.readouterr()
            assert not out and index in err and 'Traceback' not in err


def test_text_and_errors(tmp_path, capsys):
    path = str(tmp_path / 'escape.mod')
    song = MODSong()
    song.set_songname('demo\x1b[2J')
    song.save(path)
    assert main(['info', path]) == 0
    result = capsys.readouterr().out
    assert 'demo' in result and '\x1b' not in result
    for mode in ('info', 'dump'):
        for name in (str(tmp_path), path + '.missing'):
            assert main([mode, name]) == 1
            out, err = capsys.readouterr()
            assert not out and err and 'Traceback' not in err
    assert run('dump', path, '--sequence', '0', '--pattern', '0').returncode == 2


def test_dump_stops_quietly_when_reader_closes_pipe(tmp_path):
    path = tmp_path / 'long.mod'
    song = MODSong()
    song.set_sequence([0] * 128)
    song.save(path)
    with subprocess.Popen([sys.executable, '-m', 'nodmod', 'dump', path],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout.readline()
        process.stdout.close()  # As when piping a large dump to head.
        status = process.wait(timeout=20)
        errors = process.stderr.read()
        assert (status, errors) == (0, b'')


@pytest.mark.parametrize('buffering', [[], ['-u']])
@pytest.mark.parametrize('options', [[], ['--json']])
def test_probe_failure_survives_closed_output(tmp_path, buffering, options):
    with subprocess.Popen([sys.executable, *buffering, '-m', 'nodmod', 'probe', tmp_path / 'missing', *options],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        process.stdout.close()
        status = process.wait(timeout=20)
        errors = process.stderr.read()
        assert status == 1, errors.decode(errors='replace')
        assert b'missing' in errors and b'BrokenPipe' not in errors and b'Traceback' not in errors


def test_windows_closed_pipe_on_stdout_only(monkeypatch, tmp_path):
    import errno

    class ClosedOutput:
        def write(self, text):
            raise OSError(errno.EINVAL, "Invalid argument")

    with monkeypatch.context() as patch:
        patch.setattr(sys, 'platform', 'win32')
        patch.setattr(sys, 'stdout', ClosedOutput())
        assert main(['probe', str(tmp_path / 'absent'), '--json']) == 1


@pytest.mark.parametrize('as_json', [False, True])
@pytest.mark.parametrize('missing', [False, True])
@pytest.mark.parametrize('encoding', ['ascii', 'cp1251'])
def test_restricted_output_preserves_probe_batch(tmp_path, monkeypatch, as_json, missing, encoding):
    from nodmod import ITSong

    first = tmp_path / 'café.it'
    second = tmp_path / 'next.mod'
    if not missing:
        song = ITSong()
        song.set_songname('Café')
        song.save(first)
    MODSong().save(second)
    monkeypatch.setenv('PYTHONIOENCODING', encoding)
    options = ['--json'] if as_json else []
    result = run('probe', first, second, *options)
    assert result.returncode == int(missing)
    assert 'Traceback' not in result.stderr
    if as_json:
        records = json.loads(result.stdout)
        assert [r['path'] for r in records] == [str(first), str(second)]
        assert [r['supported'] for r in records] == [not missing, True]
    else:
        assert r'caf\xe9.it' in result.stdout and 'next.mod' in result.stdout
    if not missing:
        result = run('info', first, *options)
        assert result.returncode == 0
        if as_json:
            assert json.loads(result.stdout)['songname'] == 'Café'
        else:
            assert r'Caf\xe9' in result.stdout


def test_help_explains_status_codes():
    for args in ([], ['probe'], ['dump'], ['info']):
        result = run(*args, '--help')
        assert result.returncode == 0
        assert '0 on success' in result.stdout and '2 for invalid arguments' in result.stdout


@pytest.mark.parametrize('command', ['probe', 'info', 'dump'])
def test_ascii_diagnostics_for_missing_input(command, tmp_path, capsys, monkeypatch):
    import io

    errors = io.BytesIO()
    monkeypatch.setattr(sys, 'stderr', io.TextIOWrapper(errors, encoding='ascii', write_through=True))
    paths = ['café.missing']
    if command == 'probe':
        valid = tmp_path / 'good.mod'
        valid.write_bytes(MODSong().to_bytes())
        paths.append(str(valid))
    assert main([command, *paths]) == 1
    assert r'caf\xe9.missing' in errors.getvalue().decode('ascii')
    if command == 'probe':
        assert 'good.mod' in capsys.readouterr().out
