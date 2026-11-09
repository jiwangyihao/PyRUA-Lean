'''Host boundary fixtures for service startup, ownership, and scheduler GPU allocation.'''

from __future__ import annotations

import contextlib
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest


def fake_rpent(monkeypatch, robot, *, fail_toolkit=False, fail_cleanup=False):
    seen = {}
    sam3 = object()
    stopped = []

    def stop():
        stopped.append('daemon')
        if fail_cleanup:
            raise OSError('daemon cleanup failed')

    daemon = SimpleNamespace(stop=stop)

    def init_runtime(args, out, events, components):
        seen['components'] = components
        runtime = {}
        if components is None or 'sam3' in components:
            runtime['sam3_client'] = sam3
        return [daemon], runtime

    def toolkit(**kwargs):
        seen['toolkit'] = kwargs
        if fail_toolkit:
            raise RuntimeError('toolkit construction failed')
        return SimpleNamespace(close=lambda: stopped.append('toolkit'))

    modules = {}
    for name in ('robots', f'robots.{robot}', f'robots.{robot}.robot_spec',
                 f'robots.{robot}.toolkit', 'rpent', 'rpent.dashboard',
                 'rpent.dashboard.events', 'rpent.robots', 'rpent.robots.robot_spec',
                 'rpent.utils', 'rpent.utils.logging', 'rpent.memory'):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules[f'robots.{robot}.robot_spec'].get_robot_spec = lambda: SimpleNamespace(
        init_runtime=init_runtime
    )
    modules[f'robots.{robot}.robot_spec'].get_toolkit = toolkit
    modules[f'robots.{robot}.toolkit'].RoboTwinToolkit = toolkit
    modules[f'robots.{robot}.toolkit'].RoboDojoToolkit = toolkit
    modules['rpent.dashboard.events'].NullDashboardEventSink = lambda: None
    modules['rpent.robots.robot_spec'].RunConfig = lambda **kw: SimpleNamespace(**kw)
    modules['rpent.utils.logging'].init_output_dir = lambda *a, **kw: None
    modules['rpent.memory'].MemoryManager = lambda **kw: None
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    return seen, sam3, stopped


@pytest.mark.parametrize('robot,expected', [
    ('libero', {'env', 'sam3'}), ('robodojo', {'env', 'sam3'}),
    ('robotwin', {'env'}), ('robocasa', {'env'}),
])
def test_no_vla_boot_preserves_perception_and_existing_full_default(
    tmp_path, monkeypatch, robot, expected
):
    host = importlib.import_module(f'pyrualean.hosts.rpent_{robot}')
    seen, sam3, _ = fake_rpent(monkeypatch, robot)
    monkeypatch.setattr(host, 'resolve_rpent_root', lambda root=None: tmp_path)
    monkeypatch.delenv('RLDX_MODEL_PATH', raising=False)
    if robot == 'robodojo':
        monkeypatch.setattr(host, '_connect_without_reset', contextlib.nullcontext)
        monkeypatch.setattr(host, '_support_arm_default', lambda: False)
        monkeypatch.setattr(host, 'register_home', lambda toolkit: None)
    cell = SimpleNamespace(suite='target', task='test', seed=0, max_episode_steps=100,
                           cuda_device=None, libero_type='modified', tag='test')
    host.boot(cell, tmp_path / 'no-vla', vla_enabled=False)
    assert seen['components'] == expected
    runtime = seen['toolkit'].get('runtime_kwargs', seen['toolkit'].get('primitives_kwargs'))
    if 'sam3' in expected:
        assert runtime['sam3_client'] is sam3
    host.boot(cell, tmp_path / 'full', vla_endpoint='fixture:1234')
    assert seen['components'] is None
    host.boot(cell, tmp_path / 'env-only', env_only=True, vla_enabled=False)
    assert seen['components'] == {'env'}


@pytest.mark.parametrize('robot', ['libero', 'robocasa', 'robotwin', 'robodojo'])
def test_toolkit_startup_failure_retains_cleanup_errors(tmp_path, monkeypatch, robot):
    host = importlib.import_module(f'pyrualean.hosts.rpent_{robot}')
    _, _, stopped = fake_rpent(monkeypatch, robot, fail_toolkit=True, fail_cleanup=True)
    monkeypatch.setattr(host, 'resolve_rpent_root', lambda root=None: tmp_path)
    if robot == 'robodojo':
        monkeypatch.setattr(host, '_connect_without_reset', contextlib.nullcontext)
        monkeypatch.setattr(host, '_support_arm_default', lambda: False)
    cell = SimpleNamespace(suite='target', task='test', seed=0, max_episode_steps=100,
                           cuda_device=None, libero_type='modified', tag='test')
    with pytest.raises(RuntimeError, match='toolkit construction') as caught:
        host.boot(cell, tmp_path / 'episode', vla_enabled=False)
    assert stopped == ['daemon']
    assert any('daemon cleanup failed' in error for error in caught.value.cleanup_errors)


def test_native_final_verdict_does_not_promote_abandonment_to_failure():
    from pyrualean.hosts.robodojo_native import NativeBackend

    bridge = SimpleNamespace(over=None)
    toolkit = SimpleNamespace(_primitives=SimpleNamespace(env=SimpleNamespace(bridge=bridge)),
                              solved=lambda: True)
    backend = NativeBackend(toolkit)
    assert backend.final_verdict() is None
    bridge.over = {'abandoned': True, 'success': False}
    assert backend.final_verdict() is None
    bridge.over = {'success': True}
    assert backend.final_verdict() is True


def test_geniesim_final_verdict_remains_unknown_without_benchmark_scores():
    from pyrualean.hosts.geniesim_robocoliseum import Backend

    toolkit = SimpleNamespace(verdict=None, solved=lambda: False)
    backend = Backend(toolkit)
    assert backend.final_verdict() is None
    toolkit.verdict = {'instruction': 'no score yet'}
    assert backend.final_verdict() is None
    toolkit.verdict = {'E2E': 0.0}
    assert backend.final_verdict() is False


def test_geniesim_borrowed_session_is_never_added_to_owned_daemons(tmp_path):
    from pyrualean.hosts.geniesim_robocoliseum import boot

    toolkit = object()
    borrowed = SimpleNamespace(next_toolkit=lambda out: toolkit,
                               stop=lambda: pytest.fail('caller-owned session stopped'))
    actual, daemons = boot(None, tmp_path, session=borrowed)
    assert actual is toolkit and daemons == []


def test_official_robodojo_refuses_unimplemented_vla_before_startup(tmp_path):
    from pyrualean.robot_service import RobotService

    with pytest.raises(ValueError, match='no-vla'):
        RobotService(None, tmp_path, robot='robodojo_xpl', primitives='full')


@pytest.mark.parametrize('allocation', ['5', '3,7', 'GPU-allocated-uuid', ''])
@pytest.mark.parametrize('command', [
    ['/selected/python', '/rpent/env_server.py', '--cuda-device', '0', '--task', 'test'],
    ['/selected/python', '/rpent/sam3_server.py', '--cuda-device=0', '--port', '1234'],
    ['/selected/python', '-m', 'pyrualean.hosts.robodojo_env_server',
     '/rpent/env_server.py', '--cuda-device', '0'],
])
def test_rpent_children_preserve_scheduler_mask_and_constructor(
    monkeypatch, allocation, command
):
    from pyrualean.hosts import common

    captured = []

    class Daemon:
        def __init__(self, name, cmd, **options):
            captured.append((name, cmd, options))

    module = ModuleType('rpent.utils.daemon')
    module.ProcessDaemon = Daemon
    monkeypatch.setitem(sys.modules, 'rpent.utils.daemon', module)
    monkeypatch.setattr(common, 'resolve_rpent_root', lambda root=None: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', allocation)
    original = Daemon.__init__
    with common.preserve_rpent_cuda_allocation():
        Daemon('owned', command, env_overrides={'CUDA_VISIBLE_DEVICES': '0', 'KEEP': 'yes'},
               cwd='/owned', log_path='/owned/log')
    assert Daemon.__init__ is original
    name, cmd, options = captured[0]
    assert name == 'owned' and cmd[:2] == command[:2]
    assert '--cuda-device' not in cmd and '--cuda-device=0' not in cmd
    assert options['env_overrides'] == {'CUDA_VISIBLE_DEVICES': allocation, 'KEEP': 'yes'}
    assert options['cwd'] == '/owned' and options['log_path'] == '/owned/log'


def test_rpent_constructor_restored_on_failed_boot(monkeypatch):
    from pyrualean.hosts import common

    class Daemon:
        def __init__(self, name, cmd, **options):
            raise RuntimeError('launch failed')

    module = ModuleType('rpent.utils.daemon')
    module.ProcessDaemon = Daemon
    monkeypatch.setitem(sys.modules, 'rpent.utils.daemon', module)
    monkeypatch.setattr(common, 'resolve_rpent_root', lambda root=None: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '7')
    original = Daemon.__init__
    with pytest.raises(RuntimeError, match='launch failed'), common.preserve_rpent_cuda_allocation():
        Daemon('owned', ['python', 'env_server.py', '--cuda-device', '0'])
    assert Daemon.__init__ is original


@pytest.mark.parametrize('benchmark_stop_fails', [False, True])
def test_owned_geniesim_listener_failure_reaches_stop_all_after_remaining_cleanup(
    tmp_path, benchmark_stop_fails
):
    import json

    from pyrualean.hosts.common import stop_all
    from pyrualean.hosts.geniesim_robocoliseum import Session, _OwnedSession

    events = []

    def stop_listener():
        events.append('listener.stop')
        raise OSError('listener shutdown failed')

    def stop_benchmark():
        events.append('benchmark.stop')
        if benchmark_stop_fails:
            raise OSError('benchmark shutdown failed')

    session = Session.__new__(Session)
    session.out_dir = tmp_path
    session.bridge = SimpleNamespace(drain=lambda: events.append('bridge.drain'))
    session.server = SimpleNamespace(stop=stop_listener)
    session.benchmark = SimpleNamespace(
        wait=lambda timeout: False,
        details=lambda: [{'result': {'scores': {'E2E': 1.0}}}],
        stop=stop_benchmark,
    )
    other_owned = SimpleNamespace(stop=lambda: events.append('other.stop'))
    errors = stop_all(None, [other_owned, _OwnedSession(session)])

    assert events == ['bridge.drain', 'listener.stop', 'benchmark.stop', 'other.stop']
    assert len(errors) == 1
    assert 'server.stop: OSError: listener shutdown failed' in errors[0]
    benchmark_error = 'benchmark.stop: OSError: benchmark shutdown failed'
    assert (benchmark_error in errors[0]) == benchmark_stop_fails
    assert json.loads((tmp_path / 'run_scores.json').read_text())[0]['E2E'] == 1.0
