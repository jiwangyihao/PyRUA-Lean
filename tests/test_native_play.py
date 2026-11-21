'''Native episode supervision boundaries, without a model or simulator.'''

from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import subprocess
import sys

import pytest

from pyrualean import native_play
from pyrualean.native_play import _publish, _read_object, _shutdown


_CHILD = '''
import signal
import sys
import time
from pathlib import Path

marker = Path(sys.argv[1])
peer = sys.argv[2]
stopped = False

def stop(_signum, _frame):
    global stopped
    stopped = True

signal.signal(signal.SIGTERM, signal.SIG_IGN if sys.argv[3] == 'ignore' else stop)
print('ready', flush=True)
while not stopped:
    time.sleep(0.01)
marker.write_text('stopped', encoding='utf-8')
if peer:
    deadline = time.monotonic() + 20
    while not Path(peer).exists():
        if time.monotonic() >= deadline:
            raise SystemExit(3)
        time.sleep(0.01)
'''


@contextlib.contextmanager
def _child(marker, *, peer=None, ignore=False):
    process = subprocess.Popen(
        [sys.executable, '-u', '-c', _CHILD, str(marker),
         str(peer) if peer is not None else '', 'ignore' if ignore else 'stop'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        assert process.stdout is not None
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=10), 'Child did not become ready'
        assert process.stdout.readline().strip() == 'ready'
        yield process
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


@pytest.mark.skipif(os.name != 'posix', reason='POSIX process-group lifecycle')
def test_shutdown_signals_both_owners_before_waiting_for_drain(tmp_path):
    host_marker = tmp_path / 'host-stopped'
    robot_marker = tmp_path / 'robot-stopped'
    with _child(host_marker, peer=robot_marker) as host, _child(robot_marker) as robot:
        forced = _shutdown({'harness': host, 'robot': robot}, grace=10)
        assert forced == {'harness': False, 'robot': False}
        assert host.returncode == robot.returncode == 0
        assert host_marker.read_text() == robot_marker.read_text() == 'stopped'


@pytest.mark.skipif(os.name != 'posix', reason='POSIX process-group lifecycle')
def test_shutdown_does_not_claim_graceful_cleanup_after_forced_kill(tmp_path):
    marker = tmp_path / 'ignored-term'
    with _child(marker, ignore=True) as process:
        forced = _shutdown({'robot': process}, grace=0.05)
        assert forced == {'robot': True}
        assert process.returncode == -signal.SIGKILL
        assert not marker.exists()


_BAD_RECORDS = [
    json.dumps({'episode_id': 'one'})[:-1] + ',' + json.dumps({'episode_id': 'two'})[1:],
    json.dumps({'deadline_ms': float('nan')}),
    json.dumps({'deadline_ms': float('inf')}),
    '[]',
]


@pytest.mark.parametrize('payload', _BAD_RECORDS)
def test_episode_evidence_requires_an_unambiguous_json_object(tmp_path, payload):
    path = tmp_path / 'record.json'
    path.write_text(payload, encoding='utf-8')
    with pytest.raises(ValueError):
        _read_object(path)


def test_publication_preserves_existing_episode_evidence(tmp_path):
    path = tmp_path / 'result.json'
    _publish(path, {'episode_id': 'first'})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        _publish(path, {'episode_id': 'replacement'})
    assert path.read_bytes() == original


def _episode_args(tmp_path, *extra):
    return native_play._parser().parse_args([
        '--robot', 'robocasa', '--task', 'fixture', '--seed', '7', '--suite', 'fixture-suite',
        '--out', str(tmp_path / 'episode'), '--provider', 'fixture', '--model', 'fixture',
        '--python', sys.executable, '--launcher', sys.executable, *extra,
    ])


@pytest.mark.parametrize('style', [None, 'native', 'cells'])
def test_service_argv_preserves_native_and_forwards_only_cells(tmp_path, monkeypatch, style):
    extra = [] if style is None else ['--prompt-style', style]
    args = _episode_args(tmp_path, *extra, '--', '--env-only')
    launches = []

    def capture(argv, **kwargs):
        launches.append(argv)
        raise OSError('deliberate fixture stop before any process starts')

    monkeypatch.setattr(native_play.shutil, 'which', lambda value: value)
    monkeypatch.setenv('PYRUALEAN_JOB_DEADLINE_MS', '100000000')
    monkeypatch.setattr(native_play.time, 'time', lambda: 0)
    monkeypatch.setattr(native_play.subprocess, 'Popen', capture)
    assert native_play.run_episode(args) == 2
    expected = [
        sys.executable, '-m', 'pyrualean.robot_service', '--robot', 'robocasa',
        '--task', 'fixture', '--seed', '7', '--out', str(args.out / 'robot'),
        '--ready-file', str(args.out / 'control' / 'ready.json'), '--primitives', 'no-vla',
        '--budget-s', '7200.0', '--max-turns', '40',
        '--token-env', native_play.TOKEN_ENV, '--host', '127.0.0.1', '--port', '0',
        '--absolute-deadline-ms', '98440000',
        '--suite', 'fixture-suite',
    ]
    if style == 'cells':
        expected += ['--prompt-style', 'cells']
    assert launches == [expected + ['--env-only']]


@pytest.mark.parametrize('override', [
    ['--prompt-style', 'cells'], ['--prompt-style=cells'],
    ['--prompt-style', 'native'], ['--prompt-style=native'],
])
def test_backend_cannot_override_owned_prompt_style(tmp_path, monkeypatch, override):
    args = _episode_args(tmp_path, '--', *override)
    monkeypatch.setattr(native_play.shutil, 'which', lambda value: value)
    with pytest.raises(ValueError, match='owned episode contract'):
        native_play.run_episode(args)
    assert not args.out.exists()


@pytest.mark.parametrize('requested', ['native', 'cells'])
@pytest.mark.parametrize('published', ['absent', 'native', 'cells', 'unknown', '', None])
def test_ready_prompt_style_must_match_request(tmp_path, monkeypatch, requested, published):
    args = _episode_args(tmp_path, '--prompt-style', requested)
    robot_out = (args.out / 'robot').resolve()
    ready = {
        'schema': native_play.READY_SCHEMA, 'protocol': native_play.PROTOCOL,
        'robot': args.robot, 'primitives': args.primitives, 'token_env': native_play.TOKEN_ENV,
        'max_turns': args.max_turns, 'episode_id': 'fixture', 'out_dir': str(robot_out),
        'mcp_url': 'http://127.0.0.1:12345/mcp', 'deadline_ms': 1000,
    }
    if published != 'absent':
        ready['prompt_style'] = published
    monkeypatch.setattr(native_play.time, 'time', lambda: 0)
    effective = 'native' if published == 'absent' else published
    if effective == requested:
        native_play._validate_ready(ready, args, robot_out)
    else:
        with pytest.raises(ValueError, match='prompt style'):
            native_play._validate_ready(ready, args, robot_out)


def test_native_launcher_rejects_unknown_prompt_style(tmp_path):
    with pytest.raises(SystemExit):
        _episode_args(tmp_path, '--prompt-style', 'unknown')


def test_scheduler_deadline_reserves_startup_cleanup_and_slack(tmp_path, monkeypatch):
    args = _episode_args(tmp_path)
    monkeypatch.setattr(native_play.time, 'time', lambda: 1000)
    monkeypatch.setenv('PYRUALEAN_JOB_DEADLINE_MS', str((1000 + 21600) * 1000))
    assert native_play._absolute_deadline(args) == (1000 + 20040) * 1000
    assert args.budget_s == 7200 and args.max_turns == 40
    monkeypatch.setenv('PYRUALEAN_JOB_DEADLINE_MS', 'bad')
    with pytest.raises(ValueError, match='scheduler job deadline'):
        native_play._absolute_deadline(args)
    monkeypatch.setenv('PYRUALEAN_JOB_DEADLINE_MS', '1000001')
    with pytest.raises(TimeoutError, match='no time left'):
        native_play._absolute_deadline(args)


def test_backend_cannot_override_absolute_cap(tmp_path, monkeypatch):
    args = _episode_args(tmp_path, '--', '--absolute-deadline-ms', '9999999999999')
    monkeypatch.setattr(native_play.shutil, 'which', lambda value: value)
    with pytest.raises(ValueError, match='owned episode contract'):
        native_play.run_episode(args)
