'''Deterministic Robot-service regressions; fixtures are not simulator-success evidence.'''

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean import robot_service as service_mod
from pyrualean._backend import EpisodeFinished
from pyrualean._robot import RobotBase
from pyrualean.hosts.common import stop_all
from pyrualean.libero import LiberoRobot
from pyrualean.mcp_server import ArmMcpServer, _execute_tool
from pyrualean.robot_service import PROTOCOL, RobotResult, RobotService, RobotSurface, canonical_json
from pyrualean.robots import get_adapter


def call(surface, method, *args, **kwargs):
    return surface.execute_tool('robot_call', {'method': method, 'args': list(args), 'kwargs': kwargs})


@dataclass
class RichValue:
    values: np.ndarray
    raw: bytes

    @property
    def count(self):
        return self.values.size


class DataRobot(RobotBase):
    RESULT_TYPES = (RichValue,)

    def values(self):
        return RichValue(np.arange(20000), b'complete bytes')

    def special(self):
        return np.array([np.nan, np.inf, -np.inf])

    def signed_zero(self):
        return {'scalar': -0.0, 'array': np.array([-0.0, 0.0, -1.5])}


def test_complete_values_computed_properties_and_matching_mcp_json(backend):
    surface = RobotSurface(DataRobot(backend))
    result = call(surface, 'values')
    assert result.result['value']['values'] == list(range(20000))
    assert result.result['value']['count'] == 20000
    assert result.result['value']['raw'] == {
        'encoding': 'base64', 'data': base64.b64encode(b'complete bytes').decode(),
    }
    text = result.content_blocks[0]['text']
    assert len(text) > 20000
    assert json.loads(text) == result.structured_content
    assert call(surface, 'special').result['value'] == ['NaN', 'Infinity', '-Infinity']


def test_negative_zero_never_reaches_the_lossless_program_wire(backend):
    surface = RobotSurface(DataRobot(backend))
    result = call(surface, 'signed_zero')
    value = result.result['value']
    assert value == {'scalar': 0.0, 'array': [0.0, 0.0, -1.5]}
    assert [np.signbit(item) for item in (value['scalar'], *value['array'])] == [False, False, False, True]
    assert '-0.0' not in result.content_blocks[0]['text']


@pytest.mark.parametrize('tool,arguments', [
    ('python', {'code': 'raise AssertionError'}),
    ('mcp__pyrualean__robot_get', {'property': 'task'}),
    ('robot_call', {'method': '_stop_episode', 'args': [], 'kwargs': {}}),
    ('robot_call', {'method': 'pi0_pick', 'args': [], 'kwargs': {}}),
    ('robot_call', {'method': 'state', 'args': {}, 'kwargs': {}}),
    ('robot_call', {'method': 'state', 'args': [], 'kwargs': {'unexpected': 1}}),
    ('robot_call', {'method': 'state', 'args': [], 'kwargs': {}, 'extra': 1}),
    ('robot_get', {'property': '__dict__'}),
    ('robot_get', {'property': 'CAMERAS'}),
])
def test_allowlists_and_real_signature_binding_reject_before_backend(backend, tool, arguments):
    surface = RobotSurface(LiberoRobot(backend, primitives='no-vla'), primitives='no-vla')
    before = len(backend.calls)
    result = surface.execute_tool(tool, arguments).result
    assert result['error'].split(':')[0] in {'ValueError', 'TypeError'}
    assert not result['episode']['terminal']
    assert len(backend.calls) == before


@pytest.mark.parametrize('name', ['/proc/self/environ', '../result.json', 'foo/../../secret'])
def test_artifact_names_cannot_escape_recorded_observations(backend, name):
    result = call(RobotSurface(LiberoRobot(backend)), 'artifact', name).result
    assert result['error'].startswith('ValueError:')


def test_manifest_digest_binds_no_vla_surface_and_is_copy_safe(backend):
    surface = RobotSurface(LiberoRobot(backend, primitives='no-vla'), primitives='no-vla')
    metadata = surface.metadata
    assert metadata['protocol'] == PROTOCOL
    encoded = canonical_json(metadata['surface_manifest']).encode('utf-8')
    assert hashlib.sha256(encoded).hexdigest() == metadata['surface_digest']
    specs = surface.get_tools_spec()
    assert [spec['name'] for spec in specs] == ['robot_call', 'robot_get', 'finish']
    assert 'pi0_pick' not in specs[0]['input_schema']['properties']['method']['enum']
    specs.clear()
    assert len(surface.get_tools_spec()) == 3


def test_finish_validation_is_recoverable_and_closes_all_admission(backend):
    surface = RobotSurface(LiberoRobot(backend))
    for arguments in ({'status': 'maybe', 'summary': 'no'},
                      {'status': 'success', 'summary': {}},
                      {'status': 'success', 'summary': 'x', 'extra': 0}):
        bad = surface.execute_tool('finish', arguments).result
        assert 'error' in bad and not bad['episode']['terminal']
        assert surface.finish is None
    assert 'value' in call(surface, 'state').result
    finished = surface.execute_tool('finish', {'status': 'success', 'summary': 'declared'}).result
    assert finished == {'ok': True, 'status': 'success', 'summary': 'declared',
                        'episode': {'id': surface.episode_id, 'terminal': True,
                                    'reason': 'finished'}}
    surface.cancel()
    assert not backend.cancelled
    assert surface.episode['reason'] == 'finished'
    before = len(backend.calls)
    for tool, arguments in [('robot_call', {'method': 'state', 'args': [], 'kwargs': {}}),
                            ('robot_get', {'property': 'task'}),
                            ('finish', {'status': 'stuck', 'summary': 'second'})]:
        rejected = surface.execute_tool(tool, arguments).result
        assert rejected['error'].startswith('RuntimeError:')
        assert rejected['episode']['terminal']
    assert len(backend.calls) == before
    assert surface.finish == {'status': 'success', 'summary': 'declared'}


def test_hidden_success_never_polled_or_exposed_at_finish(backend, monkeypatch):
    from pyrualean.robodojo import RobodojoRobot

    def hidden():
        pytest.fail('Policy surface must not poll hidden benchmark success')

    monkeypatch.setattr(backend, 'solved', hidden)
    surface = RobotSurface(RobodojoRobot(backend, primitives='no-vla'), primitives='no-vla')
    assert 'done' not in surface.properties
    assert 'error' in surface.execute_tool('robot_get', {'property': 'done'}).result
    result = surface.execute_tool('finish', {'status': 'failure', 'summary': 'cannot tell'}).result
    assert set(result) == {'ok', 'status', 'summary', 'episode'}
    assert result['episode']['reason'] == 'finished'


def test_explicit_images_consumed_once_and_arrays_stay_values(backend, monkeypatch):
    robo = LiberoRobot(backend)
    monkeypatch.setattr(robo, 'image', lambda *a, **kw: np.zeros((2, 3, 3), dtype=np.uint8))
    surface = RobotSurface(robo)
    image_array = call(surface, 'image', 'agentview')
    assert image_array.images == []
    assert image_array.result['value'] == [[[0, 0, 0]] * 3] * 2
    shown = call(surface, 'show', 'agentview')
    assert len(shown.images) == 1 and shown.images[0].startswith(b'\x89PNG')
    assert [block['type'] for block in shown.content_blocks] == ['text', 'image']
    assert call(surface, 'state').images == []
    assert call(surface, 'show', 'unknown').images == []


def test_failed_show_does_not_leak_into_next_call(backend, monkeypatch):
    robo = LiberoRobot(backend)

    def failing_image(*args, **kwargs):
        raise OSError('camera failed')

    monkeypatch.setattr(robo, 'image', failing_image)
    surface = RobotSurface(robo)
    assert 'OSError:' in call(surface, 'show', 'agentview').result['error']
    assert robo._take_show_requests() == []
    assert 'value' in call(surface, 'state').result


def test_backend_terminal_response_has_no_hidden_verdict(backend):
    class TerminalRobot(DataRobot):
        def end(self):
            raise EpisodeFinished('private benchmark result must not appear')

    surface = RobotSurface(TerminalRobot(backend))
    result = call(surface, 'end').result
    assert result['episode']['reason'] == 'backend_terminal'
    assert 'private benchmark' not in canonical_json(result)
    assert 'error' in call(surface, 'values').result


def test_live_done_read_latches_terminal(backend):
    backend._solved = True
    surface = RobotSurface(LiberoRobot(backend))
    result = surface.execute_tool('robot_get', {'property': 'done'}).result
    assert result['value'] is True
    assert result['episode']['terminal']


class BlockingRobot(RobotBase):
    def block(self):
        return self._backend.block()


class BlockingBackend:
    def __init__(self):
        self.entered = threading.Event()
        self.interrupted = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0
        self.active = 0
        self.max_active = 0

    def block(self):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            assert self.release.wait(5), 'test worker never released'
            return self.calls
        finally:
            self.active -= 1
            self.finished.set()

    def cancel(self):
        self.interrupted.set()


def test_serialized_calls_and_cancelled_queue_never_replay():
    backend = BlockingBackend()
    surface = RobotSurface(BlockingRobot(backend))
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(call, surface, 'block')
        try:
            assert backend.entered.wait(2)
            queued = pool.submit(call, surface, 'block')
            surface.cancel()
            drained = threading.Event()
            drain = pool.submit(lambda: (surface.drain(), drained.set()))
            assert not drained.is_set()
            assert surface.uncertain_effects
        finally:
            backend.release.set()
        assert first.result(2).result['episode']['terminal']
        assert 'error' in queued.result(2).result
        drain.result(2)
    assert backend.finished.is_set() and backend.calls == backend.max_active == 1


def test_async_request_cancellation_drains_actual_worker():
    async def scenario():
        backend = BlockingBackend()
        surface = RobotSurface(BlockingRobot(backend))
        task = asyncio.create_task(_execute_tool(
            surface, 'robot_call', {'method': 'block', 'args': [], 'kwargs': {}}
        ))
        try:
            assert await asyncio.to_thread(backend.entered.wait, 2)
            task.cancel()
            assert await asyncio.to_thread(backend.interrupted.wait, 2)
            assert not task.done()
        finally:
            backend.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert backend.finished.is_set()
        assert surface.uncertain_effects and backend.calls == 1
    asyncio.run(scenario())


def test_deadline_is_enforced_at_admission_without_watchdog(backend, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(service_mod.time, 'monotonic', lambda: clock[0])
    surface = RobotSurface(LiberoRobot(backend))
    surface.set_deadline(1)
    with pytest.raises(RuntimeError, match='immutable'):
        surface.set_deadline(100)
    clock[0] = 11.0
    result = call(surface, 'state').result
    assert result['episode']['reason'] == 'timeout'
    assert backend.cancelled and backend.calls == []


def make_service(tmp_path, monkeypatch, backend, *, cleanup_error=False, card_error=False):
    events = []
    adapter = get_adapter('libero')

    def boot(cell, out, *, rpent_root=None, vla_enabled=True, **options):
        assert service_mod.TOKEN_ENV not in service_mod.os.environ
        events.append(('boot', vla_enabled, options))
        return backend, [SimpleNamespace(stop=lambda: events.append('daemon'))]

    def dump_card(toolkit, cell, out):
        if card_error:
            raise RuntimeError('card failed')
        png = out / 'initial.png'
        png.write_bytes(backend.artifact('agentview_high.png'))
        return SimpleNamespace(images={'agentview': str(png)}, max_env_steps=600,
                               render=lambda: '# Task\nfixture task')

    def conclude():
        events.append('conclude')
        backend._solved = True

    def close():
        events.append('toolkit.close')
        if cleanup_error:
            raise OSError('close failed')

    backend.conclude, backend.close = conclude, close
    host = SimpleNamespace(boot=boot, dump_card=dump_card, make_backend=lambda toolkit: toolkit)
    selected = SimpleNamespace(**vars(adapter), host_module=lambda: host)
    monkeypatch.setattr(service_mod, 'get_adapter', lambda name: selected)
    monkeypatch.setenv(service_mod.TOKEN_ENV, 'private-service-test-token')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    service = RobotService(SimpleNamespace(), tmp_path / 'robot', primitives='no-vla', budget_s=60)
    return service, events


def test_service_publishes_private_ready_and_authoritative_final_result(tmp_path, monkeypatch, backend):
    service, events = make_service(tmp_path, monkeypatch, backend)
    ready_file = tmp_path / 'control' / 'ready.json'
    ready = service.start(ready_file)
    try:
        assert ready == json.loads(ready_file.read_text())
        assert ready['schema'] == 'pyrualean-robot-service-v1'
        assert ready_file.stat().st_mode & 0o777 == 0o600
        assert ready['protocol'] == PROTOCOL
        assert ready['out_dir'] == str((tmp_path / 'robot').resolve())
        assert 'private-service-test-token' not in ready_file.read_text()
        assert ready['token_env'] == service_mod.TOKEN_ENV
        assert events[0] == ('boot', False, {})
        for image in ready['images']:
            data = base64.b64decode(image['data'])
            assert image['mimeType'] == 'image/png'
            assert hashlib.sha256(data).hexdigest() == image['sha256']
            assert image['data'] not in ready['prompt']
        declaration = service.surface.execute_tool('finish', {'status': 'failure', 'summary': 'claim'})
        assert declaration.result['ok'] is True
    finally:
        final = service.close()
    assert not backend.cancelled
    assert final['environment_success'] is True
    assert final['finish']['status'] == 'failure'
    assert final['episode_id'] == ready['episode_id']
    assert final['status'] == 'completed' and final['reason'] == 'finished'
    assert final['cleanup_complete'] and final['cleanup_errors'] == []
    assert events[-3:] == ['conclude', 'toolkit.close', 'daemon']
    assert service.close() == final
    assert events.count('conclude') == events.count('toolkit.close') == 1
    assert json.loads((tmp_path / 'robot' / 'result.json').read_text()) == final


def test_cleanup_failure_retains_verdict_and_is_not_reported_as_clean(tmp_path, monkeypatch, backend):
    service, events = make_service(tmp_path, monkeypatch, backend, cleanup_error=True)
    service.start(tmp_path / 'ready.json')
    service.surface.execute_tool('finish', {'status': 'success', 'summary': 'done'})
    final = service.close()
    assert final['environment_success'] is True
    assert final['status'] == 'error' and not final['cleanup_complete']
    assert any('close failed' in error for error in final['cleanup_errors'])
    assert events[-1] == 'daemon'


def test_startup_failure_closes_returned_resources_and_writes_no_ready(tmp_path, monkeypatch, backend):
    service, events = make_service(tmp_path, monkeypatch, backend, card_error=True)
    ready = tmp_path / 'ready.json'
    with pytest.raises(RuntimeError, match='card failed'):
        service.start(ready)
    assert not ready.exists()
    result = json.loads((tmp_path / 'robot' / 'result.json').read_text())
    assert result['environment_success'] is None and result['status'] == 'error'
    assert backend.cancelled and events[-2:] == ['toolkit.close', 'daemon']


def test_missing_secret_is_rejected_before_host_boot(tmp_path, monkeypatch, backend):
    service, events = make_service(tmp_path, monkeypatch, backend)
    monkeypatch.delenv(service_mod.TOKEN_ENV)
    with pytest.raises(ValueError, match='token'):
        service.start(tmp_path / 'ready.json')
    assert events == [] and not (tmp_path / 'robot').exists()


def test_service_rejects_non_loopback_bindings(tmp_path):
    with pytest.raises(ValueError, match='loopback'):
        RobotService(None, tmp_path, host='0.0.0.0')


def test_mcp_transport_auth_complete_json_images_and_forbidden_calls(backend, monkeypatch):
    import httpx

    robo = LiberoRobot(backend, primitives='no-vla')
    monkeypatch.setattr(robo, 'image', lambda *a, **kw: np.zeros((2, 3, 3), dtype=np.uint8))
    surface = RobotSurface(robo, primitives='no-vla')
    server = ArmMcpServer(surface, token='private-transport-test-token')
    url = server.start()
    headers = {'Accept': 'application/json, text/event-stream',
               'Authorization': 'Bearer private-transport-test-token'}
    try:
        with httpx.Client(trust_env=False, timeout=5) as client:
            request = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list', 'params': {}}
            assert client.post(url, json=request).status_code == 401
            assert client.post(url, json=request, headers={**headers,
                               'Authorization': 'Bearer wrong'}).status_code == 401
            assert client.post(url, json=request, headers={**headers,
                               'Origin': 'https://untrusted.invalid'}).status_code == 403
            specs = client.post(url, json=request, headers=headers).json()['result']['tools']
            assert [spec['name'] for spec in specs] == ['robot_call', 'robot_get', 'finish']
            request.update(method='tools/call', params={'name': 'robot_call',
                           'arguments': {'method': 'show', 'args': ['agentview'], 'kwargs': {}}})
            result = client.post(url, json=request, headers=headers).json()['result']
            assert result['isError'] is False
            assert json.loads(result['content'][0]['text']) == result['structuredContent']
            assert result['content'][1]['type'] == 'image'
            request['params']['arguments']['method'] = '_stop_episode'
            rejected = client.post(url, json=request, headers=headers).json()['result']
            assert rejected['isError'] is True
            assert not rejected['structuredContent']['episode']['terminal']
    finally:
        surface.cancel()
        surface.drain()
        server.stop()


def test_stop_all_reports_every_failure_and_continues():
    order = []

    def fail(name):
        order.append(name)
        raise OSError(name)

    errors = stop_all(SimpleNamespace(close=lambda: fail('toolkit')), [
        SimpleNamespace(stop=lambda: fail('first')), SimpleNamespace(stop=lambda: fail('last')),
    ])
    assert order == ['toolkit', 'last', 'first']
    assert len(errors) == 3


def test_native_bridge_cancellation_wakes_work_without_fabricating_verdict():
    from pyrualean.hosts.robodojo_native import NativeToolkit
    from pyrualean.hosts.xpolicylab_bridge import Bridge, BridgeEnv, EpisodeOver

    bridge = Bridge(poll_s=0.01)
    bridge.update_obs({'state': {}, 'vision': {}})
    toolkit = NativeToolkit.__new__(NativeToolkit)
    toolkit._primitives = SimpleNamespace(env=BridgeEnv(bridge), cancelled=threading.Event())
    toolkit._lock = threading.Lock()

    def worker():
        with toolkit._lock, pytest.raises(EpisodeOver):
            bridge.step({'action': 'test'})

    with ThreadPoolExecutor(1) as pool:
        active = pool.submit(worker)
        with bridge._cv:
            assert bridge._cv.wait_for(lambda: bridge._action is not None, 2)
        toolkit.cancel_active_and_wait()
        active.result(2)
    assert toolkit._primitives.cancelled.is_set()
    assert bridge.over is None
    assert bridge.get_action() == []
    bridge.episode_end({'success': True})
    assert bridge.verdict(timeout_s=0) == {'success': True}


def test_robocoliseum_service_parser_separates_mcp_and_bridge_addresses():
    args = service_mod.parse_args([
        '--robot', 'robocoliseum', '--out', '/tmp/test-robot',
        '--ready-file', '/tmp/test-ready', '--host', '127.0.0.1', '--port', '0',
        '--bridge-host', '0.0.0.0', '--bridge-port', '8998',
    ])
    assert (args.host, args.port) == ('127.0.0.1', 0)
    assert (args.bridge_host, args.bridge_port) == ('0.0.0.0', 8998)


def test_robot_result_matches_structured_content_on_errors():
    payload = {'error': 'ValueError: rejected',
               'episode': {'id': 'test', 'terminal': False, 'reason': None}}
    result = RobotResult(payload)
    assert json.loads(result.content_blocks[0]['text']) == result.structured_content == payload


def test_service_close_drains_before_verdict_and_cleanup(tmp_path, monkeypatch, backend):
    service, events = make_service(tmp_path, monkeypatch, backend)
    service.start(tmp_path / 'ready.json')
    entered, interrupted, release = threading.Event(), threading.Event(), threading.Event()
    executions = []

    def state():
        executions.append('state')
        entered.set()
        assert release.wait(5)
        return {'effect': 'observed after interruption'}

    def cancel():
        backend.cancelled = True
        interrupted.set()

    monkeypatch.setattr(service.surface.robo, 'state', state)
    monkeypatch.setattr(backend, 'cancel', cancel)
    with ThreadPoolExecutor(2) as pool:
        worker = pool.submit(call, service.surface, 'state')
        try:
            assert entered.wait(2)
            closer = pool.submit(service.close)
            assert interrupted.wait(2)
            assert 'conclude' not in events and 'toolkit.close' not in events
            assert not closer.done()
        finally:
            release.set()
        worker.result(2)
        result = closer.result(5)
    assert executions == ['state']
    assert result['uncertain_effects'] and result['reason'] == 'cancelled'
    assert events[-3:] == ['conclude', 'toolkit.close', 'daemon']


def test_cancel_failure_remains_visible_and_prevents_clean_cleanup_claim(
    tmp_path, monkeypatch, backend
):
    service, _ = make_service(tmp_path, monkeypatch, backend)
    service.start(tmp_path / 'ready.json')

    def cancel():
        raise OSError('cancel was not confirmed')

    monkeypatch.setattr(backend, 'cancel', cancel)
    result = service.close()
    assert not result['cleanup_complete']
    assert any('cancel was not confirmed' in error for error in result['cleanup_errors'])


def test_surface_deadline_watcher_uses_fixed_readiness_budget(tmp_path, monkeypatch, backend):
    service, _ = make_service(tmp_path, monkeypatch, backend)
    service.budget_s = 0.02
    ready = service.start(tmp_path / 'ready.json')
    final = service.wait()
    assert final['deadline_ms'] == ready['deadline_ms']
    assert final['reason'] == 'timeout' and backend.cancelled


def test_unknown_verdict_is_null_not_false(tmp_path, monkeypatch, backend):
    service, _ = make_service(tmp_path, monkeypatch, backend)
    backend.final_verdict = lambda: None
    service.start(tmp_path / 'ready.json')
    service.surface.execute_tool('finish', {'status': 'success', 'summary': 'claim'})
    result = service.close()
    assert result['environment_success'] is None
    assert result['errors'] and result['status'] == 'error'


def test_anyio_scope_cancellation_drains_without_spinning():
    import anyio

    async def scenario():
        backend = BlockingBackend()
        surface = RobotSurface(BlockingRobot(backend))
        completed = threading.Event()

        async def request():
            try:
                await _execute_tool(
                    surface, 'robot_call', {'method': 'block', 'args': [], 'kwargs': {}}
                )
            finally:
                completed.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(request)
            try:
                assert await asyncio.to_thread(backend.entered.wait, 2)
                tasks.cancel_scope.cancel()
                with anyio.CancelScope(shield=True):
                    assert await asyncio.to_thread(backend.interrupted.wait, 2)
                    assert not completed.is_set()
            finally:
                backend.release.set()
        assert completed.is_set() and backend.finished.is_set()
        assert backend.calls == 1

    asyncio.run(scenario())


def test_hidden_success_flag_does_not_create_a_new_policy_metadata_channel(backend):
    class HiddenRobot(DataRobot):
        ABSENT_MEMBERS = frozenset({'done'})

    robo = HiddenRobot(backend)
    robo._done = True
    surface = RobotSurface(robo)
    result = call(surface, 'values').result
    assert result['episode'] == {'id': surface.episode_id, 'terminal': False, 'reason': None}
    assert 'value' in result
    finish = surface.execute_tool('finish', {'status': 'stuck', 'summary': 'unknown'}).result
    assert finish['episode']['reason'] == 'finished'
