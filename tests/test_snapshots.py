"""Offline socket/ledger regressions for both supported snapshot hosts.

The RGB bytes are encoded recorded artifacts from the scripted backend; these
fixtures exercise actual RobotBase, host serialization, sockets and ledgers,
not a replacement production capture function or a simulator-success claim.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from PIL import Image

from pyrualean import snapshots
from pyrualean.libero import LiberoRobot
from pyrualean.robot_service import RobotSurface, _RateLimitServer
from pyrualean.sdk_ptc_surface import BUDGET_ERROR, HostControlServer, SdkPtcSurface

pytestmark = pytest.mark.skipif(not hasattr(socket, 'SO_PEERCRED'),
                                reason='Linux PID-authenticated control sockets')


def call(surface, method, *args, **kwargs):
    return surface.execute_tool('robot_call', dict(method=method, args=list(args), kwargs=kwargs))


@contextmanager
def running_host(kind, backend, out, *, robot_cls=LiberoRobot):
    episode_id = uuid.uuid4().hex
    robo = robot_cls(backend, primitives='no-vla')
    if kind == 'v2':
        surface = SdkPtcSurface(robo, out, 'no-vla', episode_id)
        server = HostControlServer(surface, episode_id, 'fixture-snapshot-token')
        address = '\0' + server.start()[1:]
        close = server.close
    else:
        surface = RobotSurface(robo, episode_id=episode_id, out_dir=out, primitives='no-vla')
        surface.set_deadline(60)
        server = _RateLimitServer(surface, 'fixture-snapshot-token')
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        address = server.address

        def close():
            server.shutdown()
            server.server_close()
            thread.join()

    def request(operation='observe_snapshot', **fields):
        payload = dict(episode_id=episode_id, token='fixture-snapshot-token', operation=operation)
        payload.update(fields)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(3)
            client.connect(address)
            client.sendall((json.dumps(payload) + '\n').encode())
            client.shutdown(socket.SHUT_WR)
            with client.makefile('rb') as stream:
                return json.loads(stream.readline())

    try:
        yield surface, request, address
    finally:
        close()
        surface.drain()


def begin(kind, request):
    assert request('claim')['ok']
    if kind == 'v2':
        assert request('program_begin')['ok']


def recorded_rgb(backend, monkeypatch, *, size=(32, 24)):
    """Distinct camera/step colours catch accidental latest-frame reads."""
    reads = []

    def artifact(name, step=-1):
        reads.append((name, step))
        actual_step = len(backend.steps) - 1 if step == -1 else step
        red = 20 + actual_step * 7
        green = 90 if 'wrist' in name else 40
        image = Image.new('RGB', size, (red, green, 120))
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return buffer.getvalue()

    monkeypatch.setattr(backend, 'artifact', artifact)
    return reads


def decode(image):
    data = base64.b64decode(image['data'], validate=True)
    with Image.open(io.BytesIO(data)) as value:
        return value.format, value.convert('RGB').copy(), len(data)


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_capture_is_off_until_private_request_and_never_a_public_tool(kind, backend, tmp_path, monkeypatch):
    reads = recorded_rgb(backend, monkeypatch)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        result = call(surface, 'move_to', [0.1, 0.1, 0.6])
        assert not result.images and 'system1_snapshot' not in result.result
        assert reads == []
        assert not surface._snapshots.enabled
        tools = surface.get_tools_spec()
        assert [tool['name'] for tool in tools] == ['robot_call', 'robot_get', 'finish']
        methods = tools[0]['input_schema']['properties']['method']['enum']
        assert 'observe_snapshot' not in methods
        initial = request()
        assert initial['ok'] and initial['images'] == [] and 'note' in initial
        assert surface._snapshots.enabled and reads == []
        result = call(surface, 'move_to', [0.2, 0.1, 0.6])
        observed = request(**result.result['system1_snapshot'])
        assert len(observed['images']) == 2


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_real_rgb_action_identity_and_all_ledgers_are_unchanged_by_observer(kind, backend, tmp_path, monkeypatch):
    reads = recorded_rgb(backend, monkeypatch)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        assert request(options={'cameras': ['agentview', 'wrist'], 'format': 'image/png'})['ok']
        result = call(surface, 'move_to', [0.1, 0.2, 0.5])
        identity = result.result['system1_snapshot']
        before = (surface.calls, getattr(surface, 'executions_used', 0), backend.env_steps(),
                  len(surface.robo._ledger), list(backend.calls))
        files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
        observed = request(**identity)
        assert observed['ok'] and not observed['terminal'] and 'note' not in observed
        assert {key: observed[key] for key in identity} == identity
        assert observed['state']['step'] == len(backend.steps) - 1
        assert observed['available_cameras'] == ['agentview', 'wrist']
        assert observed['configured_cameras'] == ['agentview', 'wrist']
        assert [image['name'] for image in observed['images']] == observed['configured_cameras']
        step = observed['state']['step']
        for index, image in enumerate(observed['images']):
            fmt, rgb, _ = decode(image)
            assert image['mimeType'] == 'image/png' and fmt == 'PNG'
            assert rgb.getpixel((0, 0)) == (20 + step * 7, 40 if index == 0 else 90, 120)
        assert request(**identity) == observed
        assert (surface.calls, getattr(surface, 'executions_used', 0), backend.env_steps(),
                len(surface.robo._ledger), list(backend.calls)) == before
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == files
        assert len(reads) == 2 and all(read_step == step for _, read_step in reads)
        assert not result.images and all(block['type'] != 'image' for block in result.content_blocks)
        if kind == 'v2':
            assert request('program_end')['executions_used'] == 1
            assert request()['sequence'] == identity['sequence']


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_socket_authentication_pid_binding_and_request_limits(kind, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, address):
        assert request() == {'ok': False}
        assert request('claim', token='wrong') == {'ok': False}
        assert request('claim', token=['not a string']) == {'ok': False}
        assert request('claim', episode_id='other') == {'ok': False}
        assert request('claim')['ok']
        child = subprocess.run([sys.executable, '-c', '''
import json, socket, sys
with socket.socket(socket.AF_UNIX) as client:
    client.connect(chr(0) + sys.argv[1])
    client.sendall((json.dumps(dict(operation='observe_snapshot',
        token='fixture-snapshot-token', episode_id=sys.argv[2])) + chr(10)).encode())
    client.shutdown(socket.SHUT_WR)
    print(client.makefile().read())
''', address[1:], surface.episode_id], capture_output=True, text=True, check=True)
        assert json.loads(child.stdout) == {'ok': False}
        assert not surface._snapshots.enabled
        assert request(padding='x' * 4096) == {'ok': False}
        assert request(unexpected=1) == {'ok': False}
        assert request()['ok']


@pytest.mark.parametrize('options', [
    {'format': 'text/plain'}, {'format': []}, {'resolution': 'ultra'},
    {'maxImages': 4}, {'maxImages': True}, {'maxImages': 0},
    {'maxImageBytes': snapshots.MAX_IMAGE_BYTES + 1}, {'maxImageBytes': 0},
    {'captureTimeoutMs': 0}, {'captureTimeoutMs': 10001}, {'jpegQuality': 101},
    {'cameras': ['unknown']}, {'cameras': ['agentview', 'agentview']},
    {'cameras': 'agentview'}, {'surprise': True}, None,
])
@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_invalid_options_fail_without_enabling_capture(kind, options, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        assert request('claim')['ok']
        assert request(options=options) == {'ok': False}
        assert not surface._snapshots.enabled


@pytest.mark.parametrize('fields', [
    {'program': 1}, {'sequence': 1}, {'program': True, 'sequence': 1},
    {'program': 1, 'sequence': 0}, {'program': -1, 'sequence': 1},
    {'program': None, 'sequence': None},
])
@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_invalid_action_identifiers_are_rejected(kind, fields, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (_, request, _):
        assert request('claim')['ok']
        assert request(**fields) == {'ok': False}


@pytest.mark.parametrize('kind', ['v1', 'v2'])
@pytest.mark.parametrize('mime,fmt', [('image/png', 'PNG'), ('image/jpeg', 'JPEG'), ('image/webp', 'WEBP')])
def test_configured_formats_resolutions_and_camera_order(kind, mime, fmt, backend, tmp_path, monkeypatch):
    recorded_rgb(backend, monkeypatch, size=(700, 500))
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options={'cameras': ['wrist', 'agentview'], 'format': mime,
                         'resolution': 'medium', 'jpegQuality': 70})
        identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        observed = request(**identity)
        assert 'note' not in observed
        assert [image['name'] for image in observed['images']] == ['wrist', 'agentview']
        for image in observed['images']:
            actual, rgb, size = decode(image)
            assert actual == fmt and image['mimeType'] == mime
            assert rgb.size == (384, 274)
            assert size <= snapshots.MAX_IMAGE_BYTES


@pytest.mark.parametrize('kind', ['v1', 'v2'])
@pytest.mark.parametrize('failure', ['bad-bytes', 'oversize-output', 'oversize-source', 'exception'])
def test_failed_capture_returns_explicit_note_and_no_fabricated_images(kind, failure, backend, tmp_path, monkeypatch):
    if failure == 'bad-bytes':
        monkeypatch.setattr(backend, 'artifact', lambda *a, **kw: b'not an RGB image')
    elif failure == 'oversize-source':
        monkeypatch.setattr(snapshots, 'MAX_SOURCE_BYTES', 10)
    elif failure == 'exception':
        def fail(*args, **kwargs):
            raise OSError('recorded camera unavailable')
        monkeypatch.setattr(backend, 'artifact', fail)
    options = {'maxImageBytes': 1} if failure == 'oversize-output' else {}
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options=options)
        result = call(surface, 'move_to', [0.1, 0.1, 0.5])
        observed = request(**result.result['system1_snapshot'])
        assert observed['ok'] and observed['images'] == []
        assert observed['note'].startswith('Snapshot unavailable:')
        assert observed['state']['step'] == len(backend.steps) - 1
        assert not result.images and 'error' not in result.result


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_faulted_action_has_new_identity_without_reusing_healthy_images(kind, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request()
        healthy = call(surface, 'move_to', [0, 0, 0.6]).result['system1_snapshot']
        assert request(**healthy)['images']
        backend.error_next = {'error': 'motion fault'}
        failed = call(surface, 'move_to', [0, 0, 0.5]).result
        identity = failed['system1_snapshot']
        assert 'error' in failed and identity['sequence'] > healthy['sequence']
        observed = request(**identity)
        assert observed['ok'] and observed['images'] == [] and 'Action failed' in observed['note']
        assert request(**healthy)['images']


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_cached_snapshot_remains_available_at_finish_and_timeout(kind, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request()
        identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        observed = request(**identity)
        surface.robo._stop_reason = 'timeout'
        if kind == 'v1':
            surface.close_admission('timeout')
        timed_out = request(**identity)
        assert timed_out['ok'] and timed_out['terminal']
        assert timed_out['state'] == observed['state'] and timed_out['images'] == observed['images']


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_observer_timeout_does_not_hold_action_or_control_locks(kind, backend, tmp_path, monkeypatch):
    original = backend.artifact
    entered, release, observer_started = threading.Event(), threading.Event(), threading.Event()

    def blocked_image(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, 'artifact', blocked_image)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options={'captureTimeoutMs': 200})
        first = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        assert entered.wait(1)
        try:
            with ThreadPoolExecutor(2) as pool:
                def observe():
                    observer_started.set()
                    return request(**first)
                waiting = pool.submit(observe)
                assert observer_started.wait(1)
                # This returns while the cache worker is still blocked in I/O.
                second = pool.submit(call, surface, 'move_to', [0, 0, 0.6]).result(1)
                assert 'error' not in second.result and not release.is_set()
                if kind == 'v2':
                    assert request('program_end')['executions_used'] == 1
                unavailable = waiting.result(1)
                assert unavailable['images'] == [] and 'timed out' in unavailable['note']
                assert request(**first) == unavailable
        finally:
            release.set()


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_snapshot_during_next_motion_reads_pinned_previous_step(kind, backend, tmp_path, monkeypatch):
    recorded_rgb(backend, monkeypatch)
    execute = backend.execute_tool
    entered, release = threading.Event(), threading.Event()

    def blocked_move(name, arguments):
        if name == 'move_to' and len(backend.steps) >= 2:
            entered.set()
            assert release.wait(5)
        return execute(name, arguments)

    monkeypatch.setattr(backend, 'execute_tool', blocked_move)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request()
        first = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        observed = request(**first)
        with ThreadPoolExecutor(1) as pool:
            next_action = pool.submit(call, surface, 'move_to', [0, 0, 0.6])
            try:
                assert entered.wait(1)
                assert request(**first) == observed
            finally:
                release.set()
            second = next_action.result(2).result['system1_snapshot']
        latest = request(**second)
        assert latest['state']['step'] == observed['state']['step'] + 1
        assert latest['images'][0]['data'] != observed['images'][0]['data']
        assert request(**first) == observed
        wrong_program = request(program=first['program'] + 100, sequence=first['sequence'])
        assert wrong_program['images'] == [] and 'note' in wrong_program


def test_v2_show_display_and_finish_contract_survives_private_capture(backend, tmp_path):
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request()
        assert not call(surface, 'show', 'agentview').images
        assert not call(surface, 'display', [[[1, 2, 3]]]).images
        identity = call(surface, 'move_to', [0.1, 0.1, 0.5]).result['system1_snapshot']
        before = surface.calls, len(surface.robo._ledger), surface.executions_used
        assert request(**identity)['images']
        assert (surface.calls, len(surface.robo._ledger), surface.executions_used) == before
        assert surface.robo._show_requests == ['agentview'] and len(surface._displayed) == 1
        ended = request('program_end')
        assert ended['executions_used'] == 1 and len(ended['images']) == 2
        assert [image['name'] for image in ended['images']] == ['agentview_high.png', 'display_0']
        assert decode(ended['images'][1])[1].getpixel((0, 0)) == (1, 2, 3)
        assert request()['images']
        assert request('program_begin')['ok']
        finished = surface.execute_tool('finish', {'status': 'success', 'summary': 'declared'})
        assert finished.result['episode']['terminal'] and not finished.images
        assert request()['terminal'] and request()['images']
        end = request('program_end')
        assert end['images'] == [] and not end['counted'] and end['executions_used'] == 1
        assert request('program_begin') == {'ok': False}


def test_v2_execution_budget_does_not_count_private_observations(backend, tmp_path):
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        surface.max_executions = 1
        begin('v2', request)
        request()
        identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        assert request(**identity)['images']
        assert request('program_end')['executions_used'] == 1
        assert request('program_begin')['budget_exhausted']
        assert request(**identity)['images']
        refused = call(surface, 'move_to', [0, 0, 0.6])
        assert refused.result['error'] == BUDGET_ERROR
        assert request()['terminal'] and request()['images']
        surface.execute_tool('finish', {'status': 'failure', 'summary': 'budget'})
        assert request('program_end')['executions_used'] == 1


def test_v1_show_is_still_consumed_only_by_explicit_show(backend, tmp_path):
    with running_host('v1', backend, tmp_path) as (surface, request, _):
        begin('v1', request)
        request()
        identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        shown = call(surface, 'show', 'agentview')
        assert len(shown.images) == 1
        before = surface.calls, len(surface.robo._ledger)
        surface.robo.show('wrist')
        assert request(**identity)['images']
        assert surface.robo._show_requests == ['wrist']
        assert (surface.calls, len(surface.robo._ledger)) == before
        assert surface.robo._take_show_requests() == ['wrist']
        assert call(surface, 'state').images == []


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_cache_is_bounded_and_settings_do_not_relabel_old_frames(kind, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options={'maxImages': 1})
        first = None
        for _ in range(snapshots.MAX_CACHED_ACTIONS + 1):
            identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
            if first is None:
                first = identity
            assert len(request(**identity)['images']) == 1
        assert len(surface._snapshots._records) == snapshots.MAX_CACHED_ACTIONS
        expired = request(**first)
        assert expired['images'] == [] and 'note' in expired
        assert request(**identity)['images']
        changed = request(options={'maxImages': 1, 'format': 'image/png'})
        assert changed['images'] == [] and 'note' in changed
        assert request(**identity)['images'] == []
        next_identity = call(surface, 'move_to', [0, 0, 0.6]).result['system1_snapshot']
        latest = request(**next_identity)
        assert len(latest['images']) == 1 and latest['images'][0]['mimeType'] == 'image/png'


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_terminal_artifact_exception_settles_and_worker_recovers(kind, backend, tmp_path, monkeypatch):
    from pyrualean._backend import EpisodeFinished

    original = backend.artifact
    failed = [False]

    def terminal_once(*args, **kwargs):
        if not failed[0]:
            failed[0] = True
            raise EpisodeFinished('recorded artifact unavailable at terminal')
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, 'artifact', terminal_once)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request()
        first = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        unavailable = request(**first)
        assert unavailable['images'] == [] and 'EpisodeFinished' in unavailable['note']
        second = call(surface, 'move_to', [0, 0, 0.6]).result['system1_snapshot']
        assert request(**second)['images']


@pytest.mark.parametrize('kind', ['v1', 'v2'])
@pytest.mark.parametrize('limit', ['MAX_TOTAL_BYTES', 'MAX_SOURCE_PIXELS'])
def test_aggregate_bytes_and_source_pixel_limits(kind, limit, backend, tmp_path, monkeypatch):
    monkeypatch.setattr(snapshots, limit, 1)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request()
        identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        unavailable = request(**identity)
        assert unavailable['ok'] and unavailable['images'] == []
        assert 'limit' in unavailable['note']


@pytest.mark.parametrize('kind', ['v1', 'v2'])
@pytest.mark.parametrize('terminal', ['finished', 'backend_terminal'])
def test_terminal_response_preserves_the_last_real_frame(kind, terminal, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request()
        if terminal == 'backend_terminal':
            backend.terminated = True
        identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        observed = request(**identity)
        if terminal == 'finished':
            surface.execute_tool('finish', {'status': 'success', 'summary': 'declared'})
        final = request(**identity)
        assert final['ok'] and final['terminal'] and final['images']
        assert final['images'] == observed['images'] and final['state'] == observed['state']


def test_v2_program_end_barrier_does_not_serialize_snapshot_requests(backend, tmp_path, monkeypatch):
    execute = backend.execute_tool
    moving, release, ending = threading.Event(), threading.Event(), threading.Event()

    def blocked_move(name, arguments):
        if name == 'move_to' and len(backend.steps) >= 2:
            moving.set()
            assert release.wait(5)
        return execute(name, arguments)

    monkeypatch.setattr(backend, 'execute_tool', blocked_move)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request()
        first = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        observed = request(**first)
        program_end = surface.program_end

        def blocked_end():
            ending.set()
            return program_end()

        monkeypatch.setattr(surface, 'program_end', blocked_end)
        with ThreadPoolExecutor(3) as pool:
            action = pool.submit(call, surface, 'move_to', [0, 0, 0.6])
            try:
                assert moving.wait(1)
                end = pool.submit(request, 'program_end')
                assert ending.wait(1)
                assert not end.done()
                assert pool.submit(request, **first).result(1) == observed
            finally:
                release.set()
            assert 'error' not in action.result(2).result
            assert end.result(2)['executions_used'] == 1


def test_v2_close_rejects_queued_work_and_drains_accepted_action(backend, tmp_path, monkeypatch):
    execute = backend.execute_tool
    moving, release = threading.Event(), threading.Event()

    def blocked_move(name, arguments):
        if name == 'move_to':
            moving.set()
            assert release.wait(5)
        return execute(name, arguments)

    monkeypatch.setattr(backend, 'execute_tool', blocked_move)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        with ThreadPoolExecutor(2) as pool:
            action = pool.submit(call, surface, 'move_to', [0, 0, 0.5])
            try:
                assert moving.wait(1)
                surface.stop_admission()
                refused = pool.submit(call, surface, 'move_to', [0, 0, 0.6]).result(1)
                assert 'closing' in refused.result['error']
                with pytest.raises(TimeoutError, match='not drained'):
                    surface.drain(timeout_s=0)
                assert not action.done()
            finally:
                release.set()
            action.result(2)
            surface.drain(timeout_s=1)
        assert surface.calls == 1



@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_text_mode_has_action_state_without_any_camera_discovery_or_image_work(kind, backend, tmp_path, monkeypatch):
    class TextOnlyRobot(LiberoRobot):
        def __getattribute__(self, name):
            if name in {'CAMERAS', 'IMAGE_ARTIFACTS', 'cameras', 'image', 'artifact'}:
                raise AssertionError(f'Text mode must not access {name}')
            return super().__getattribute__(name)

    def no_images(*args, **kwargs):
        raise AssertionError('Text mode must not discover, read or encode images')

    monkeypatch.setattr(snapshots.SnapshotCache, '_discover_cameras', no_images)
    monkeypatch.setattr(snapshots, '_encode_rgb', no_images)
    monkeypatch.setattr(backend, 'artifact', no_images)
    with running_host(kind, backend, tmp_path, robot_cls=TextOnlyRobot) as (surface, request, _):
        begin(kind, request)
        initial = request(options={'mode': 'text', 'cameras': ['not-discovered']})
        assert initial['ok'] and initial['images'] == []
        result = call(surface, 'move_to', [0.1, 0.2, 0.5])
        identity = result.result['system1_snapshot']
        before = (surface.calls, getattr(surface, 'executions_used', 0),
                  len(surface.robo._ledger), backend.env_steps(), list(backend.calls))
        observed = request(**identity)
        assert observed['ok'] and 'note' not in observed
        assert observed['program'] == identity['program'] and observed['sequence'] == identity['sequence']
        assert observed['state']['step'] == len(backend.steps) - 1
        assert observed['images'] == observed['available_cameras'] == observed['configured_cameras'] == []
        assert request(**identity) == observed
        assert (surface.calls, getattr(surface, 'executions_used', 0),
                len(surface.robo._ledger), backend.env_steps(), list(backend.calls)) == before
        assert surface._snapshots._worker is None
        assert not surface._snapshots._cameras_discovered
        backend.error_next = {'error': 'text-only motion fault'}
        failed = call(surface, 'move_to', [0.1, 0.2, 0.6]).result
        fault = request(**failed['system1_snapshot'])
        assert 'Action failed' in fault['note'] and fault['images'] == []
        assert surface._snapshots._worker is None


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_text_vision_mode_changes_invalidate_old_captures(kind, backend, tmp_path, monkeypatch):
    reads = recorded_rgb(backend, monkeypatch)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options={'mode': 'vision'})
        visual_identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        assert request(**visual_identity)['images']
        before = list(reads)
        request(options={'mode': 'text'})
        assert request(**visual_identity)['images'] == []
        text_identity = call(surface, 'move_to', [0, 0, 0.6]).result['system1_snapshot']
        text = request(**text_identity)
        assert 'note' not in text and text['state']['step'] == len(backend.steps) - 1
        assert text['images'] == text['available_cameras'] == text['configured_cameras'] == []
        assert reads == before
        request(options={'mode': 'vision'})
        assert request(**text_identity)['images'] == []
        next_identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        assert request(**next_identity)['images']
        assert len(reads) == len(before) + 2


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_invalid_mode_is_rejected_without_enabling_capture(kind, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        assert request('claim')['ok']
        assert request(options={'mode': 'audio'}) == {'ok': False}
        assert not surface._snapshots.enabled and not surface._snapshots._cameras_discovered


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_rejected_claim_does_not_pin_peer_before_different_pid_claim(kind, backend, tmp_path):
    with running_host(kind, backend, tmp_path) as (surface, request, address):
        child = subprocess.run([sys.executable, '-c', '''
import json, socket, sys
with socket.socket(socket.AF_UNIX) as client:
    client.connect(chr(0) + sys.argv[1])
    client.sendall((json.dumps(dict(operation='claim', unexpected=True,
        token='fixture-snapshot-token', episode_id=sys.argv[2])) + chr(10)).encode())
    client.shutdown(socket.SHUT_WR)
    print(client.makefile().read())
''', address[1:], surface.episode_id], capture_output=True, text=True, check=True)
        assert json.loads(child.stdout) == {'ok': False}
        # The rightful host is a different kernel-reported PID, not a simulated
        # dispatch argument. Invalid claims must not consume its ownership slot.
        assert request('claim')['ok']
        assert request(options={'mode': 'text'})['ok']



@pytest.mark.parametrize('mode', ['text', 'vision'])
@pytest.mark.parametrize('prior_action', [False, True])
def test_v2_final_snapshot_is_fresh_for_completed_read_only_program(mode, prior_action, backend, tmp_path, monkeypatch):
    reads = recorded_rgb(backend, monkeypatch)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request(options={'mode': mode})
        previous = None
        if prior_action:
            identity = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
            previous = request(**identity)
            assert request('program_end')['program'] == identity['program']
            assert request('program_begin')['ok']
        # A policy read of historical step zero is not final-state evidence.
        assert call(surface, 'state', step=0).result['value']['step'] == 0
        before = surface.calls, len(surface.robo._ledger), backend.env_steps()
        backend_before, images_before = list(backend.calls), len(reads)
        ended = request('program_end')
        final = request()
        assert final['ok'] and 'note' not in final
        assert final['program'] == ended['program']
        assert final['state']['step'] == len(backend.steps) - 1
        assert (surface.calls, len(surface.robo._ledger), backend.env_steps()) == before
        assert backend.calls == backend_before + [(surface.robo.STATE_TOOL, {'step': -1})]
        assert ended['executions_used'] == (2 if prior_action else 1)
        if mode == 'vision':
            assert len(final['images']) == 2
            assert len(reads) == images_before + 2
            assert all(step == final['state']['step'] for _, step in reads[images_before:])
        else:
            assert final['images'] == final['available_cameras'] == final['configured_cameras'] == []
            assert len(reads) == images_before and not surface._snapshots._cameras_discovered
        if previous is not None:
            assert final['sequence'] > previous['sequence']
            assert final['program'] > previous['program']
            assert request(program=previous['program'], sequence=previous['sequence']) == previous
        assert request('program_end') == {'ok': False}
        assert request() == final


def test_v2_final_snapshot_fills_mixed_window_if_capture_enabled_after_action(backend, tmp_path, monkeypatch):
    recorded_rgb(backend, monkeypatch)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        assert 'system1_snapshot' not in call(surface, 'move_to', [0, 0, 0.5]).result
        assert not call(surface, 'show', 'agentview').images
        assert request()['ok']
        before_calls, before_steps = surface.calls, backend.env_steps()
        ended = request('program_end')
        final = request()
        assert final['program'] == ended['program'] and final['images'] and 'note' not in final
        assert len(ended['images']) == 1 and ended['images'][0]['name'] == 'agentview_high.png'
        assert surface.robo._show_requests == []
        assert (surface.calls, backend.env_steps()) == (before_calls, before_steps)
        assert ended['executions_used'] == 1


@pytest.mark.parametrize('failure', ['missing', 'fault', 'terminal'])
def test_v2_final_state_read_failure_is_explicit_for_current_program(failure, backend, tmp_path, monkeypatch):
    from pyrualean._backend import EpisodeFinished

    def unreadable(name, arguments):
        assert name == LiberoRobot.STATE_TOOL and arguments == {'step': -1}
        if failure == 'terminal':
            raise EpisodeFinished('timeout')
        if failure == 'missing':
            raise FileNotFoundError('recorded observation is absent')
        return {'error': 'recorded-state transport failed'}

    monkeypatch.setattr(backend, 'execute_tool', unreadable)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request()
        if failure == 'terminal':
            surface.robo._stop_reason = 'timeout'
        ended = request('program_end')
        final = request()
        assert ended['ok'] and final['ok'] and final['program'] == ended['program']
        assert final['state'] is None and final['images'] == [] and 'Snapshot unavailable:' in final['note']
        assert final['terminal'] is (failure == 'terminal')
        assert surface.calls == len(surface.robo._ledger) == ended['executions_used'] == 0


def test_v2_final_state_timeout_releases_barrier_and_cannot_publish_late_state(backend, tmp_path, monkeypatch):
    execute = backend.execute_tool
    entered, release, completed = threading.Event(), threading.Event(), threading.Event()

    def blocked_state(name, arguments):
        if name == LiberoRobot.STATE_TOOL and not entered.is_set():
            entered.set()
            assert release.wait(5)
            result = execute(name, arguments)
            completed.set()
            return result
        return execute(name, arguments)

    monkeypatch.setattr(backend, 'execute_tool', blocked_state)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request(options={'captureTimeoutMs': 50})
        with ThreadPoolExecutor(2) as pool:
            ending = pool.submit(request, 'program_end')
            try:
                assert entered.wait(1)
                ended = ending.result(1)
                expired = request()
                assert expired['program'] == ended['program'] and expired['state'] is None
                assert expired['images'] == [] and 'timed out' in expired['note']
                assert request('program_begin')['ok']
                # The timed-out state reader cannot keep the robot serial lock.
                motion = pool.submit(call, surface, 'move_to', [0, 0, 0.5]).result(1)
                assert 'error' not in motion.result and not release.is_set()
            finally:
                release.set()
            assert completed.wait(1)
            assert request(program=expired['program'], sequence=expired['sequence']) == expired


def test_v2_final_state_read_holds_program_barrier_until_state_is_frozen(backend, tmp_path, monkeypatch):
    execute = backend.execute_tool
    entered, release = threading.Event(), threading.Event()
    recorded_rgb(backend, monkeypatch)

    def gated_state(name, arguments):
        if name == LiberoRobot.STATE_TOOL:
            entered.set()
            assert release.wait(5)
        return execute(name, arguments)

    monkeypatch.setattr(backend, 'execute_tool', gated_state)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request()
        with ThreadPoolExecutor(2) as pool:
            ending = pool.submit(request, 'program_end')
            try:
                assert entered.wait(1) and surface._serial.locked()
                starting = pool.submit(request, 'program_begin')
                assert not ending.done()
            finally:
                release.set()
            ended = ending.result(2)
            assert starting.result(2)['program'] == ended['program'] + 1
        final = request()
        assert final['program'] == ended['program'] and final['state']['step'] == 0 and final['images']
        next_action = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        assert request(**next_action)['state']['step'] == 1
        assert request(program=final['program'], sequence=final['sequence']) == final


def test_v2_finish_only_program_gets_terminal_final_evidence_without_budget(backend, tmp_path):
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        request()
        surface.execute_tool('finish', {'status': 'success', 'summary': 'declared'})
        ended = request('program_end')
        final = request()
        assert final['ok'] and final['terminal'] and final['program'] == ended['program']
        assert final['state']['step'] == 0 and final['images'] and 'note' not in final
        assert ended['executions_used'] == len(surface.robo._ledger) == backend.env_steps() == 0



def test_sdk_mcp_cancellation_retains_owned_worker_until_drain(backend, tmp_path, monkeypatch):
    from pyrualean.mcp_server import _execute_tool

    execute = backend.execute_tool
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def blocked_move(name, arguments):
        if name == 'move_to':
            entered.set()
            assert release.wait(5)
            try:
                return execute(name, arguments)
            finally:
                finished.set()
        return execute(name, arguments)

    monkeypatch.setattr(backend, 'execute_tool', blocked_move)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)

        async def scenario():
            arguments = {'method': 'move_to', 'args': [[0, 0, 0.5]], 'kwargs': {}}
            active = asyncio.create_task(_execute_tool(surface, 'robot_call', arguments))
            try:
                assert await asyncio.to_thread(entered.wait, 1)
                active.cancel()
                await asyncio.sleep(0)
                assert not active.done() and not finished.is_set()
                surface.stop_admission()
                refused = await _execute_tool(surface, 'robot_call', arguments)
                assert 'closing' in refused.result['error']
                active.cancel()
                await asyncio.sleep(0)
                assert not active.done()
                with pytest.raises(TimeoutError, match='not drained'):
                    surface.drain(timeout_s=0)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await active
            assert finished.is_set()
            surface.drain(timeout_s=1)

        asyncio.run(scenario())
        assert surface.calls == 1
        assert sum(name == 'move_to' for name, _ in backend.calls) == 1



def private_recorded_rgb(backend, monkeypatch):
    """Offline immutable source: record at action completion, never on image reads."""
    frames, reads = {}, []
    execute = backend.execute_tool

    def record(step):
        buffer = io.BytesIO()
        Image.new('RGB', (768, 768), (20 + step * 7, 180, 90)).save(buffer, format='PNG')
        frames[step] = buffer.getvalue()

    record(0)

    def recorded_execute(name, arguments):
        result = execute(name, arguments)
        step = result.result.get('step')
        if type(step) is int and step not in frames:
            record(step)
        return result

    def snapshot_image(camera, *, step):
        assert camera == 'agentview_right' and type(step) is int and step >= 0
        reads.append((camera, step))
        return frames[step]

    monkeypatch.setattr(backend, 'execute_tool', recorded_execute)
    monkeypatch.setattr(backend, 'snapshot_cameras', ('agentview_right',), raising=False)
    monkeypatch.setattr(backend, 'snapshot_image', snapshot_image, raising=False)
    return frames, reads


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_private_camera_is_not_discovered_without_explicit_backend_negotiation(kind, backend, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Unnegotiated private image source was consulted')

    monkeypatch.setattr(backend, 'snapshot_image', forbidden, raising=False)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        assert request(options={'cameras': ['agentview', 'wrist', 'agentview_right'],
                                'maxImages': 3}) == {'ok': False}
        assert not surface._snapshots.enabled
        observed = request()
        assert observed['configured_cameras'] == ['agentview', 'wrist']
        assert 'agentview_right' not in observed['available_cameras']


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_private_camera_keeps_native_resolution_without_changing_default_or_public_surface(kind, backend, tmp_path, monkeypatch):
    ordinary_reads = recorded_rgb(backend, monkeypatch, size=(256, 256))
    frames, private_reads = private_recorded_rgb(backend, monkeypatch)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        call(surface, 'move_to', [0, 0, 0.5])
        assert ordinary_reads == private_reads == []
        default = request()
        assert default['configured_cameras'] == ['agentview', 'wrist']
        identity = call(surface, 'move_to', [0, 0, 0.55]).result['system1_snapshot']
        assert len(request(**identity)['images']) == 2 and private_reads == []
        request(options={'cameras': ['agentview', 'wrist', 'agentview_right'],
                         'maxImages': 3, 'resolution': 'high', 'format': 'image/png'})
        result = call(surface, 'move_to', [0, 0, 0.6])
        identity = result.result['system1_snapshot']
        observed = request(**identity)
        step = observed['state']['step']
        assert 'note' not in observed
        assert [image['name'] for image in observed['images']] == ['agentview', 'wrist', 'agentview_right']
        assert [decode(image)[1].size for image in observed['images']] == [(256, 256), (256, 256), (768, 768)]
        assert base64.b64decode(observed['images'][2]['data']) == frames[step]
        assert private_reads == [('agentview_right', step)]
        assert [recorded_step for _, recorded_step in ordinary_reads[-2:]] == [step, step]
        assert request(**identity) == observed and private_reads == [('agentview_right', step)]
        assert 'error' not in result.result and result.images == []
        assert all(camera != 'agentview_right' for camera, _ in surface.robo.IMAGE_ARTIFACTS)
        tools = surface.get_tools_spec()
        assert [tool['name'] for tool in tools] == ['robot_call', 'robot_get', 'finish']
        methods = tools[0]['input_schema']['properties']['method']['enum']
        assert 'snapshot_image' not in methods and 'observe_snapshot' not in methods


@pytest.mark.parametrize('kind', ['v1', 'v2'])
@pytest.mark.parametrize('failure', ['missing', 'exception', 'corrupt'])
def test_failed_private_frame_is_explicit_and_never_reuses_a_healthy_step(kind, failure, backend, tmp_path, monkeypatch):
    recorded_rgb(backend, monkeypatch, size=(256, 256))
    _, reads = private_recorded_rgb(backend, monkeypatch)
    healthy_source = backend.snapshot_image
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options={'cameras': ['agentview', 'wrist', 'agentview_right'],
                         'maxImages': 3, 'resolution': 'high', 'format': 'image/png'})
        first = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        healthy = request(**first)
        assert len(healthy['images']) == 3

        def failed_source(camera, *, step):
            reads.append((camera, step))
            if failure == 'corrupt':
                return b'not a recorded RGB PNG'
            if failure == 'missing':
                raise FileNotFoundError('No snapshot recorded for this exact step')
            raise RuntimeError('Native capture unavailable')

        monkeypatch.setattr(backend, 'snapshot_image', failed_source)
        result = call(surface, 'move_to', [0, 0, 0.55])
        unavailable = request(**result.result['system1_snapshot'])
        assert unavailable['images'] == [] and unavailable['note'].startswith('Snapshot unavailable:')
        assert unavailable['state']['step'] == healthy['state']['step'] + 1
        assert reads[-1] == ('agentview_right', unavailable['state']['step'])
        assert 'error' not in result.result and result.images == []
        assert request(**first) == healthy
        monkeypatch.setattr(backend, 'snapshot_image', healthy_source)
        third = call(surface, 'move_to', [0, 0, 0.6]).result['system1_snapshot']
        latest = request(**third)
        assert latest['images'][2]['data'] != healthy['images'][2]['data']
        assert request(**result.result['system1_snapshot']) == unavailable


@pytest.mark.parametrize('kind', ['v1', 'v2'])
def test_private_source_reads_completed_step_while_next_action_has_advanced(kind, backend, tmp_path, monkeypatch):
    recorded_rgb(backend, monkeypatch, size=(256, 256))
    frames, reads = private_recorded_rgb(backend, monkeypatch)
    execute, source = backend.execute_tool, backend.snapshot_image
    reading, moving = threading.Event(), threading.Event()
    release_read, release_move = threading.Event(), threading.Event()

    def delayed_source(camera, *, step):
        if step == 1:
            reading.set()
            assert release_read.wait(5)
        return source(camera, step=step)

    def next_action(name, arguments):
        result = execute(name, arguments)
        if name == 'move_to' and result.result['step'] == 2:
            moving.set()
            assert release_move.wait(5)
        return result

    monkeypatch.setattr(backend, 'snapshot_image', delayed_source)
    monkeypatch.setattr(backend, 'execute_tool', next_action)
    with running_host(kind, backend, tmp_path) as (surface, request, _):
        begin(kind, request)
        request(options={'cameras': ['agentview', 'wrist', 'agentview_right'], 'maxImages': 3,
                         'resolution': 'high', 'format': 'image/png', 'captureTimeoutMs': 10000})
        first = call(surface, 'move_to', [0, 0, 0.5]).result['system1_snapshot']
        with ThreadPoolExecutor(1) as pool:
            try:
                assert reading.wait(2)
                action = pool.submit(call, surface, 'move_to', [0, 0, 0.6])
                assert moving.wait(2)
                assert len(backend.steps) - 1 == 2
                release_read.set()
                observed = request(**first)
                assert observed['state']['step'] == 1
                assert base64.b64decode(observed['images'][2]['data']) == frames[1]
                assert reads == [('agentview_right', 1)]
            finally:
                release_read.set()
                release_move.set()
            second = action.result(2).result['system1_snapshot']
        latest = request(**second)
        assert latest['state']['step'] == 2
        assert base64.b64decode(latest['images'][2]['data']) == frames[2]
        assert request(**first) == observed


@pytest.mark.parametrize('declared', [['agentview_right'], ('agentview',), ('agentview_right', 'agentview_right'), (None,)])
def test_invalid_private_camera_declaration_does_not_enable_capture(declared, backend, monkeypatch):
    monkeypatch.setattr(backend, 'snapshot_cameras', declared, raising=False)
    monkeypatch.setattr(backend, 'snapshot_image', lambda *args, **kwargs: b'', raising=False)
    cache = snapshots.SnapshotCache(LiberoRobot(backend, primitives='no-vla'), lambda value: value)
    with pytest.raises(ValueError, match='private backend snapshot cameras'):
        cache.observe(episode_id='fixture', terminal=False)
    assert not cache.enabled and cache._worker is None


def test_host_control_interrupt_action_cancels_active_motion_without_closing_episode(backend, tmp_path, monkeypatch):
    entered, cancelled = threading.Event(), threading.Event()
    original_execute = backend.execute_tool

    def blocking_execute(name, arguments):
        if name == 'move_to' and not entered.is_set():
            entered.set()
            assert cancelled.wait(5)
            backend.cancelled = True
            try:
                return original_execute(name, arguments)
            finally:
                backend.cancelled = False
        return original_execute(name, arguments)

    def cancel():
        cancelled.set()

    monkeypatch.setattr(backend, 'execute_tool', blocking_execute)
    monkeypatch.setattr(backend, 'cancel', cancel)
    with running_host('v2', backend, tmp_path) as (surface, request, _):
        begin('v2', request)
        with ThreadPoolExecutor(1) as pool:
            action = pool.submit(call, surface, 'move_to', [0.1, 0.1, 0.6])
            assert entered.wait(2)
            reply = request('interrupt_action')
            assert reply['ok'] is True
            assert reply['interrupted'] is True
            first = action.result(2)
        assert 'EpisodeFinished: cancelled' in first.result['error']
        assert first.result['episode']['terminal'] is False
        assert first.result['episode']['reason'] is None
        # Episode remains live and subsequent actions succeed cleanly.
        second = call(surface, 'move_to', [0.1, 0.1, 0.65])
        assert 'error' not in second.result
        assert second.result['episode']['terminal'] is False
        idle_reply = request('interrupt_action')
        assert idle_reply['ok'] is True
        assert idle_reply['interrupted'] is False
