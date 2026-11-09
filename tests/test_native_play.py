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
