"""Offline recording contracts only: these fixtures are not models, motion, or film evidence."""
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import demo_baseline
import demo_camera


@dataclass
class _Cell:
    suite: str
    task: int
    seed: int
    max_episode_steps: int
    cuda_device: int
    libero_type: str = 'pro'


@pytest.fixture
def original_libero(tmp_path, monkeypatch):
    import pyrualean
    from pyrualean import hosts

    source = tmp_path / 'original'
    (source / 'src').mkdir(parents=True)
    play_file = source / 'src/play.py'
    host_file = source / 'src/rpent_libero.py'
    play_file.write_text('offline original-play provenance fixture')
    host_file.write_text('offline original-LIBERO-host provenance fixture')
    token = tmp_path / 'gateway-token'
    token.write_text('offline-not-a-real-capability')
    token.chmod(0o600)
    gateway = tmp_path / 'gateway.json'
    gateway.write_text(json.dumps(dict(model='offline-model', base_url='http://127.0.0.1:1/v1',
                                      main_reasoning_effort='high', gateway_session_id='offline-session',
                                      token_file=str(token))))
    manifest = tmp_path / 'model-manifest.json'
    manifest.write_text('{"offline_fixture":true}')
    profile = dict(model_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   pi05_revision='6222623f635769bfc73c9472e29fab9b7fd8e027',
                   sam3_revision='3c879f39826c281e95690f02c7821c4de09afae7')
    environment = {'PI05_CHECKPOINT_PATH': str(tmp_path / 'operator-pi05'),
                   'SAM3_CHECKPOINT_PATH': str(tmp_path / 'operator-sam3/sam3.pt')}
    pinned_calls = []

    def pinned_libero(path):
        pinned_calls.append(path)
        if path != manifest:
            raise ValueError('Missing operator manifest fixture')
        return profile, environment

    monkeypatch.setitem(sys.modules, 'libero_policy', SimpleNamespace(pinned_libero=pinned_libero))
    for key in environment:
        monkeypatch.setenv(key, '/not-the-manifest-selection')
    captured, commands = {}, []
    outcome = dict(status='completed', environment_success=True, stateful_calls=2, env_steps=3,
                   generation={'errors': []}, tool_turns=2)

    def play_episode(cell, directory, **options):
        captured.update(cell=cell, options=options, environment={key: os.environ[key] for key in environment})
        directory.mkdir()
        result = dict(outcome, robot=options['robot'], suite=cell.suite, task=cell.task, seed=cell.seed,
                      model=options['model'], reasoning_effort=options['reasoning_effort'],
                      host={'primitive_set': options['primitives'], 'boot_options': options['boot_options']})
        (directory / 'result.json').write_text(json.dumps(result))
        (directory / 'calls.jsonl').write_text('{"offline_fixture":true}\n')
        return result

    monkeypatch.setattr(pyrualean, 'play', SimpleNamespace(__file__=str(play_file), play_episode=play_episode), raising=False)
    monkeypatch.setattr(hosts, 'rpent_libero', SimpleNamespace(__file__=str(host_file), Cell=_Cell), raising=False)

    def check_output(command, **kwargs):
        commands.append(command)
        assert kwargs == {'text': True}
        if command[0] == 'git':
            return 'offline-original-revision\n'
        assert command[0] == 'nvidia-smi'
        return 'offline-gpu\n'

    monkeypatch.setattr(demo_baseline.subprocess, 'check_output', check_output)
    args = SimpleNamespace(robot='libero', suite='libero_10_swap', task=4, seed=2,
                           source=source, revision='offline-original-revision', gpu=0, gpu_uuid='offline-gpu',
                           gateway=gateway, model='offline-model', effort='high', out=tmp_path / 'native-take',
                           episode='offline-original-libero', max_steps=1200, turns=40, budget_s=300,
                           rpent=tmp_path / 'rpent', request_timeout_s=30, primitives='full',
                           vla_manifest=manifest, vla_model_path=None, assets=None)
    return SimpleNamespace(args=args, captured=captured, commands=commands, profile=profile,
                           environment=environment, pinned_calls=pinned_calls, outcome=outcome)


@pytest.mark.parametrize('seed', [2, 3])
@pytest.mark.parametrize('success', [False, True])
def test_original_libero_uses_native_host_and_manifest_environment(original_libero, seed, success):
    launch = original_libero
    launch.args.seed = seed
    launch.outcome['environment_success'] = success
    assert demo_baseline.run(launch.args) == (0 if success else 2)
    cell, options = launch.captured['cell'], launch.captured['options']
    assert (cell.suite, cell.task, cell.seed, cell.libero_type) == ('libero_10_swap', 4, seed, 'pro')
    assert type(cell.task) is int and cell.max_episode_steps == 1200 and cell.cuda_device == 0
    assert options['robot'] == 'libero' and options['primitives'] == 'full'
    assert options['arm'] == 'cells' and options['max_attempts'] == 1
    assert options['boot_options'] == {'env_only': False}
    assert options['max_turns'] == options['max_programs'] == 40 and options['budget_s'] == 300
    assert options['reasoning_effort'] == 'high'
    assert options['openai_options']['request_timeout_s'] == 30
    assert launch.captured['environment'] == launch.environment
    assert launch.pinned_calls == [launch.args.vla_manifest]
    header = json.loads((launch.args.out / 'launch.json').read_bytes())
    qualification = json.loads((launch.args.out / 'qualification.json').read_bytes())
    for record in (header, qualification):
        assert (record['robot'], record['suite'], record['task'], record['seed']) == ('libero', 'libero_10_swap', 4, seed)
        assert type(record['task']) is int and record['no_vla'] is False
        assert record['pi05_profile'] == launch.profile
        assert record['policy_environment'] == launch.environment
        assert not {'rldx_profile', 'rldx_environment', 'vla_model_path'} & record.keys()
        assert record['max_episode_steps'] == 1200
    assert qualification['qualified'] is success and qualification['environment_success'] is success
    assert qualification['launch_sha256'] == hashlib.sha256((launch.args.out / 'launch.json').read_bytes()).hexdigest()
    assert not (launch.args.out / 'empty-memory').exists()
    result = json.loads((launch.args.out / 'original/result.json').read_bytes())
    assert result['host']['boot_options'] == {'env_only': False}
    assert 'pi05_profile' not in result  # Never rewrite the frozen original's result.


@pytest.mark.parametrize('field,value', [('primitives', 'no-vla'), ('vla_manifest', None),
    ('vla_model_path', Path('/not-a-manifest-selected-path')), ('suite', None),
    ('task', True), ('task', -1), ('task', 4.5), ('task', 'not-an-integer')])
def test_original_libero_rejects_unsupported_selection_before_launch(original_libero, field, value):
    launch = original_libero
    setattr(launch.args, field, value)
    with pytest.raises(ValueError):
        demo_baseline.run(launch.args)
    assert launch.commands == [] and launch.captured == {}
    assert not launch.args.out.exists()


def _baseline_argv(tmp_path):
    args = []
    for name in ('source', 'gateway', 'out', 'rpent'):
        args.extend(['--' + name, str(tmp_path / name)])
    for name in ('revision', 'gpu-uuid', 'model', 'effort', 'episode'):
        args.extend(['--' + name, 'offline'])
    for name in ('seed', 'gpu', 'turns', 'budget-s', 'max-steps', 'request-timeout-s'):
        args.extend(['--' + name, '1'])
    return args


def test_original_libero_cli_needs_no_robocasa_or_checkpoint_options(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(demo_baseline, 'run', lambda args: seen.append(args) or 0)
    monkeypatch.setattr(demo_baseline.os, 'umask', lambda value: 0)
    assert demo_baseline.main([*_baseline_argv(tmp_path), '--robot', 'libero', '--suite', 'libero_10_swap',
                               '--task', '4', '--primitives', 'full', '--vla-manifest', str(tmp_path / 'manifest')]) == 0
    assert seen[0].robot == 'libero' and seen[0].suite == 'libero_10_swap'
    assert seen[0].task == 4 and type(seen[0].task) is int
    assert seen[0].assets is None and seen[0].vla_model_path is None


@pytest.mark.parametrize('extra', [[], ['--suite', 'libero_10_swap', '--task', 'word']])
def test_original_libero_cli_rejects_missing_cell_or_named_task(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(demo_baseline.os, 'umask', lambda value: 0)
    with pytest.raises(SystemExit) as error:
        demo_baseline.main([*_baseline_argv(tmp_path), '--robot', 'libero', *extra])
    assert error.value.code == 2


class _Remote:
    """In-memory fixture of the already-existing private worker read protocol."""

    def __init__(self, env):
        self.env = env
        self.messages = []

    def send(self, message):
        self.messages.append(message)

    def recv(self):
        command, data = self.messages[-1]
        if command == 'env_call':
            assert data == {'target': 'robosuite', 'method': '__getattribute__', 'args': ['timestep']}
            return self.env.native_step
        assert command == 'get_sim_state' and data is None
        return np.asarray([self.env.sim_time, 123.0])


class _Worker:
    def __init__(self, env):
        self.parent_remote = _Remote(env)


class _NativeEnv:
    """Structural single-env fixture; its values must never leave this test's tmp_path."""

    num_envs = 1
    auto_reset = False
    ignore_terminations = False

    def __init__(self):
        self.env = SimpleNamespace(workers=[_Worker(self)])
        self.elapsed_steps = np.zeros(1, dtype=np.int32)
        self.native_step = 0
        self.sim_time = 0.0
        self.actions = []
        self.step_results = []
        self.step_bounds = []
        self.render_calls = []
        self.bad_camera = None
        self.advance_render = False
        self.double_step = False
        self.bypass_step_hook = False
        self.native_error = None
        self.chunk_result = None

    def reset(self):
        self.elapsed_steps[:] = 0
        # The native reset settles before policy step zero; native counters are
        # intentionally not zero so a recorder cannot synthesize simulator time.
        self.native_step, self.sim_time = 15, 0.75
        self.reset_result = ({'state': np.asarray([[15]])}, {'offline_fixture': 'reset'})
        return self.reset_result

    def step(self, actions, auto_reset=True):
        began = demo_camera.clock()
        self.actions.append((actions, auto_reset))
        self.elapsed_steps += 1
        self.native_step += 2 if self.double_step else 1
        self.sim_time += 0.05
        if self.native_error is not None:
            raise self.native_error
        result = ({'state': np.asarray([[self.native_step]])}, np.asarray([float(self.elapsed_steps[0])]),
                  np.asarray([self.elapsed_steps[0] == 2]), np.asarray([self.elapsed_steps[0] == 3]),
                  {'offline_fixture': int(self.elapsed_steps[0])})
        self.step_results.append(result)
        self.step_bounds.append((began, demo_camera.clock()))
        return result

    def chunk_step(self, actions):
        results = []
        for index in range(actions.shape[1]):
            action = actions[:, index]
            result = (_NativeEnv.step(self, action, auto_reset=False) if self.bypass_step_hook
                      else self.step(action, auto_reset=False))
            results.append(result)
        self.chunk_result = ([r[0] for r in results], np.stack([r[1] for r in results], axis=1),
                             np.stack([r[2] for r in results], axis=1), np.stack([r[3] for r in results], axis=1),
                             [r[4] for r in results])
        return self.chunk_result

    def render_camera(self, name, *, height, width, depth):
        self.render_calls.append((self.native_step, name, height, width, depth))
        if name == self.bad_camera:
            return None
        if self.advance_render:
            self.native_step += 1
            self.sim_time += 0.05
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[:height // 2, :, 0] = 240
        rgb[height // 2:, :, 2] = 240
        return rgb


class _Facade:
    """The frozen facade's chunk selection/stripping contract, without torch/RPC."""

    def __init__(self, env, *, meta):
        self._env, self._meta = env, meta

    def reset(self):
        obs, info = self._env.reset()
        return {key: value[0] for key, value in obs.items()}, info

    def step(self, action):
        obs, reward, term, trunc, info = self._env.step(np.asarray(action)[None])
        return {key: value[0] for key, value in obs.items()}, reward[0], term[0], trunc[0], info

    def chunk_step(self, actions, *, return_all_frames=False):
        observations, reward, term, trunc, info = self._env.chunk_step(np.asarray(actions)[None])
        observations = [{key: value[0] for key, value in obs.items()} for obs in observations]
        return (observations if return_all_frames else observations[-1], reward[0], term[0], trunc[0], info)


@pytest.fixture
def camera_capture(tmp_path):
    (tmp_path / 'images').mkdir()
    args = SimpleNamespace(out=tmp_path, episode='offline-capture', main_size=64, wrist_size=64)
    frames = io.StringIO()
    env = _NativeEnv()
    capture = demo_camera._LiberoCapture(env, args, frames)
    capture.install()
    return SimpleNamespace(env=env, capture=capture, args=args, frames=frames,
                           rows=lambda: [json.loads(line) for line in frames.getvalue().splitlines()])


def test_libero_native_hook_preserves_identity_actions_flags_and_real_clock_bounds(camera_capture):
    take = camera_capture
    assert take.env.reset() is take.env.reset_result
    action = np.asarray([[1.0, 2.0, 3.0]])
    assert take.env.step(action) is take.env.step_results[-1]
    chunk = np.asarray([[[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    before = take.capture.seen
    take.capture.begin_chunk()
    result = take.env.chunk_step(chunk)
    take.capture.check_chunk(before, chunk[0])
    assert result is take.env.chunk_result
    assert not take.capture.failed and len(take.env.actions) == 3
    assert take.env.actions[0][0] is action and take.env.actions[0][1] is True
    np.testing.assert_array_equal(take.env.actions[1][0], chunk[:, 0])
    np.testing.assert_array_equal(take.env.actions[2][0], chunk[:, 1])
    assert [reset for _, reset in take.env.actions] == [True, False, False]
    np.testing.assert_array_equal(result[2], [[True, False]])
    np.testing.assert_array_equal(result[3], [[False, True]])
    rows = take.rows()
    assert [row['event'] for row in rows] == ['reset', 'step', 'step', 'step']
    assert [row['step'] for row in rows] == [0, 1, 2, 3]
    assert [row['native_step'] for row in rows] == [15, 16, 17, 18]
    assert rows[0]['sim_time_s'] == 0.75 and rows[-1]['sim_time_s'] == take.env.sim_time
    assert [row['mono_ns'] for row in rows] == sorted({row['mono_ns'] for row in rows})
    for row, (began, ended) in zip(rows[1:], take.env.step_bounds):
        assert row['physics_begin']['mono_ns'] <= began['mono_ns'] <= ended['mono_ns'] <= row['physics_return']['mono_ns'] <= row['mono_ns']
        assert row['physics_begin']['unix_ns'] <= began['unix_ns'] <= ended['unix_ns'] <= row['physics_return']['unix_ns'] <= row['unix_ns']
    for row in rows:
        assert set(row['views']) == {'main', 'wrist'}
        for name, view in row['views'].items():
            assert view['camera'] == demo_camera.LIBERO_CAMERAS[name]
            path = take.args.out / view['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == view['sha256']
            with Image.open(path) as image:
                assert image.size == (64, 64)
                rgb = np.asarray(image)
            assert rgb[0, 0, 2] > 200 and rgb[-1, 0, 0] > 200  # Exactly one native vertical flip.
    assert len(take.env.render_calls) == 8


def test_libero_hook_keeps_startup_resets_but_invalidates_mid_take_reset(camera_capture):
    take = camera_capture
    take.env.reset()
    take.env.reset()
    assert [row['reset_index'] for row in take.rows()] == [0, 1]
    take.env.step(np.zeros((1, 7)))
    assert take.env.reset() is take.env.reset_result
    assert take.capture.failed
    assert [row['event'] for row in take.rows()] == ['reset', 'reset', 'step']
    assert (take.args.out / 'camera-error.json').is_file()


@pytest.mark.parametrize('failure', ['camera', 'render_motion', 'unobservable_timestep', 'double_step', 'external_step'])
def test_libero_capture_fails_closed_without_replaying_or_replacing_results(camera_capture, failure):
    take = camera_capture
    take.env.reset()
    if failure == 'camera':
        take.env.bad_camera = 'robot0_eye_in_hand'
    elif failure == 'render_motion':
        take.env.advance_render = True
    elif failure == 'unobservable_timestep':
        take.env.env.workers[0].parent_remote.recv = lambda: None
    elif failure == 'double_step':
        take.env.double_step = True
    else:
        take.env.native_step += 1
    assert take.env.step(np.zeros((1, 7))) is take.env.step_results[-1]
    assert take.capture.failed and len(take.env.actions) == 1
    assert len(take.rows()) == 1
    error = json.loads((take.args.out / 'camera-error.json').read_bytes())
    assert error['kind'] == 'step' and error['step_after_last_pair'] == 1
    assert take.env.step(np.zeros((1, 7))) is take.env.step_results[-1]
    assert len(take.env.actions) == 2 and len(take.rows()) == 1


def test_libero_native_error_is_not_retried_or_suppressed(camera_capture):
    take = camera_capture
    take.env.reset()
    native_error = RuntimeError('offline native exception after entering a step')
    take.env.native_error = native_error
    with pytest.raises(RuntimeError) as raised:
        take.env.step(np.zeros((1, 7)))
    assert raised.value is native_error
    assert take.capture.failed and len(take.env.actions) == 1 and len(take.rows()) == 1


@pytest.fixture
def native_serve(tmp_path, monkeypatch):
    root = tmp_path / 'rpent'
    source = root / 'robots/libero/env_server.py'
    source.parent.mkdir(parents=True)
    source.write_text('# offline native facade provenance fixture\n')
    capture = tmp_path / 'capture'
    capture.mkdir()
    args = SimpleNamespace(robot='libero', rpent=root, out=capture, episode='offline-camera',
                           main_size=64, wrist_size=64, slip_target=None)
    env = _NativeEnv()
    observed = {}
    module = SimpleNamespace(LiberoEnvFacade=_Facade)
    def main():
        facade = module.LiberoEnvFacade(env, meta={'suite': 'libero_10_swap', 'task': 4, 'seed': observed.get('seed', 2)})
        observed['argv'] = list(sys.argv)
        observed['reset_result'] = facade.reset()
        observed['reset_coverage'] = (capture / 'camera-coverage.json').read_bytes()
        observed['result'] = facade.chunk_step([[1.0] * 7, [2.0] * 7, [3.0] * 7],
                                               return_all_frames=observed.get('all_frames', False))
    module.main = main
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda loaded: None))
    monkeypatch.setattr(demo_camera.importlib.util, 'spec_from_file_location', lambda name, path: spec)
    monkeypatch.setattr(demo_camera.importlib.util, 'module_from_spec', lambda selected: module)
    monkeypatch.setattr(sys, 'argv', ['offline'])
    monkeypatch.setenv('PI05_CHECKPOINT_PATH', str(tmp_path / 'pi05'))
    monkeypatch.setenv('SAM3_CHECKPOINT_PATH', str(tmp_path / 'sam3/sam3.pt'))
    return SimpleNamespace(args=args, env=env, observed=observed, source=source)


@pytest.mark.parametrize('all_frames', [False, True])
@pytest.mark.parametrize('seed', [2, 3])
def test_libero_facade_keeps_both_chunk_return_modes_and_native_header(native_serve, all_frames, seed):
    take = native_serve
    take.observed.update(all_frames=all_frames, seed=seed)
    native_args = ['--suite', 'libero_10_swap', '--task', '4', '--seed', str(seed), '--parent-watch', '--port', '19']
    demo_camera.serve(take.args, native_args)
    result = take.observed['result']
    assert isinstance(result, tuple) and len(result) == 5
    assert isinstance(result[0], list if all_frames else dict)
    if all_frames:
        assert len(result[0]) == 3
    np.testing.assert_array_equal(result[1], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(result[2], [False, True, False])
    np.testing.assert_array_equal(result[3], [False, False, True])
    assert result[4] is take.env.chunk_result[4]
    assert len(take.env.actions) == 3 and all(reset is False for _, reset in take.env.actions)
    assert take.observed['argv'] == [str(take.source), *native_args]
    header = json.loads((take.args.out / 'camera.json').read_bytes())
    assert (header['robot'], header['suite'], header['task'], header['seed']) == ('libero', 'libero_10_swap', 4, seed)
    assert header['cameras'] == {'main': 'agentview', 'wrist': 'robot0_eye_in_hand'}
    assert header['source_sha256'] == hashlib.sha256(take.source.read_bytes()).hexdigest()
    assert header['policy_environment'] == {key: os.environ[key] for key in ('PI05_CHECKPOINT_PATH', 'SAM3_CHECKPOINT_PATH')}
    rows = [json.loads(line) for line in (take.args.out / 'frames.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [0, 1, 2, 3]
    assert header['mono_ns'] < rows[0]['mono_ns']
    assert not (take.args.out / 'camera-error.json').exists()


def test_libero_facade_rejects_unobserved_chunk_without_changing_native_result(native_serve):
    take = native_serve
    take.env.bypass_step_hook = True
    demo_camera.serve(take.args, [])
    assert len(take.env.actions) == 3 and len(take.observed['result']) == 5
    error = json.loads((take.args.out / 'camera-error.json').read_bytes())
    assert error['kind'] == 'chunk_step'
    rows = (take.args.out / 'frames.jsonl').read_text().splitlines()
    assert len(rows) == 1  # No fabricated intermediate frames or times.


@pytest.mark.parametrize('field,value', [('num_envs', 2), ('auto_reset', True), ('ignore_terminations', True)])
def test_libero_capture_rejects_unsupported_native_semantics(tmp_path, field, value):
    env = _NativeEnv()
    setattr(env, field, value)
    with pytest.raises(ValueError):
        demo_camera._LiberoCapture(env, SimpleNamespace(out=tmp_path, main_size=64, wrist_size=64), io.StringIO())


@pytest.fixture
def camera_wrapper(tmp_path, monkeypatch):
    launches = []
    class ProcessDaemon:
        def __init__(self, name, cmd, *args, **kwargs):
            launches.append((name, cmd, args, kwargs))
    module = ModuleType('rpent.utils.daemon')
    module.ProcessDaemon = ProcessDaemon
    for name in ('rpent', 'rpent.utils'):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, 'rpent.utils.daemon', module)
    root = tmp_path / 'rpent'
    for robot in ('libero', 'robocasa'):
        path = root / 'robots' / robot / 'env_server.py'
        path.parent.mkdir(parents=True)
        path.write_text('# offline env selection fixture\n')
    entry = tmp_path / 'entry.py'
    entry.write_text('# offline wrapped entry fixture\n')
    args = SimpleNamespace(robot='libero', rpent=root, out=tmp_path / 'capture', episode='offline-wrap',
                           main_size=64, wrist_size=64, slip_target=None)
    monkeypatch.setattr(sys, 'argv', ['offline'])
    monkeypatch.setattr(sys, 'path', list(sys.path))
    return SimpleNamespace(args=args, launches=launches, daemon=ProcessDaemon,
                           original_init=ProcessDaemon.__init__, entry=entry)


@pytest.mark.parametrize('robot', ['libero', 'robocasa'])
def test_camera_wrap_selects_only_owned_env_and_preserves_vla_sam3_spawn(camera_wrapper, monkeypatch, robot):
    take = camera_wrapper
    take.args.robot = robot
    source = demo_camera.original(take.args)
    native = ['python-native', str(source), '--suite', 'libero_10_swap', '--task', '4', '--parent-watch', '--port', '19']
    vla = ['python-vla', '/operator/pi05_vla_server.py', '--parent-watch']
    sam3 = ['python-sam3', '/operator/sam3_server.py', '--parent-watch']
    kwargs = {'env_overrides': {'LIBERO_TYPE': 'pro'}, 'pass_fds': (19,), 'log_path': 'offline-native.log'}
    def run_path(path, *, run_name):
        assert path == str(take.entry) and run_name == '__main__'
        assert sys.argv == [str(take.entry), '--robot', robot]
        take.daemon('env_server', native, **kwargs)
        take.daemon('vla_server', vla, **kwargs)
        take.daemon('sam3_server', sam3, **kwargs)
        if robot == 'libero':
            (take.args.out / 'images').mkdir()
            with (take.args.out / 'frames.jsonl').open('x', encoding='utf-8') as frames:
                env = _NativeEnv()
                observer = demo_camera._LiberoCapture(env, take.args, frames)
                observer.install()
                env.reset()
        else:
            (take.args.out / 'frames.jsonl').write_text('{"offline_fixture":true}\n')
    monkeypatch.setattr(demo_camera.runpy, 'run_path', run_path)
    demo_camera.wrap(take.args, [str(take.entry), '--robot', robot])
    env_cmd = take.launches[0][1]
    assert env_cmd[0] == native[0] and env_cmd[2] == 'serve'
    assert env_cmd[env_cmd.index('--robot') + 1] == robot
    assert env_cmd[env_cmd.index('--') + 1:] == native[2:]
    assert take.launches[1][1] is vla and take.launches[2][1] is sam3
    assert all(launch[3] == kwargs for launch in take.launches)
    assert take.daemon.__init__ is take.original_init
    header = json.loads((take.args.out / 'launch.json').read_bytes())
    assert header['robot'] == robot
    terminal = json.loads((take.args.out / 'capture-result.json').read_bytes())
    assert terminal['server_spawns'] == 1 and terminal['nonempty_camera_journal_without_reported_error'] is True


@pytest.mark.parametrize('failure', ['wrong_native_source', 'duplicate_env', 'missing_frames', 'camera_error'])
def test_camera_wrap_invalidates_incomplete_or_unowned_recording(camera_wrapper, monkeypatch, failure):
    take = camera_wrapper
    native = ['python-native', str(demo_camera.original(take.args)), '--parent-watch']
    if failure == 'wrong_native_source':
        native[1] = str(take.args.rpent / 'robots/robocasa/env_server.py')
    def run_path(path, *, run_name):
        take.daemon('env_server', native)
        if failure == 'duplicate_env':
            take.daemon('env_server', native)
        if failure != 'missing_frames':
            (take.args.out / 'frames.jsonl').write_text('{"offline_fixture":true}\n')
        if failure == 'camera_error':
            (take.args.out / 'camera-error.json').write_text('{"offline_fixture":true}\n')
    monkeypatch.setattr(demo_camera.runpy, 'run_path', run_path)
    with pytest.raises((ValueError, RuntimeError)):
        demo_camera.wrap(take.args, [str(take.entry)])
    assert take.daemon.__init__ is take.original_init
    assert (take.args.out / 'capture-result.json').is_file()


@pytest.mark.parametrize('robot', [None, 'libero'])
def test_camera_cli_robot_selection_is_explicit_and_robocasa_default(tmp_path, monkeypatch, robot):
    seen = []
    monkeypatch.setattr(demo_camera, 'wrap', lambda args, rest: seen.append((args, rest)))
    monkeypatch.setattr(demo_camera.os, 'umask', lambda value: 0)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    argv = ['camera', 'wrap', '--out', str(tmp_path / 'capture'), '--episode', 'offline', '--rpent', str(tmp_path)]
    if robot is not None:
        argv.extend(['--robot', robot])
    monkeypatch.setattr(sys, 'argv', [*argv, '--', 'entry.py'])
    demo_camera.main()
    assert seen[0][0].robot == (robot or 'robocasa') and seen[0][1] == ['entry.py']


def test_camera_cli_refuses_robocasa_disturbance_on_libero(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['camera', 'wrap', '--out', str(tmp_path / 'capture'), '--episode', 'offline',
                                    '--rpent', str(tmp_path), '--robot', 'libero', '--slip-target', 'cup', '--', 'entry.py'])
    with pytest.raises(SystemExit) as error:
        demo_camera.main()
    assert error.value.code == 2 and not (tmp_path / 'capture').exists()


def test_libero_coverage_is_withheld_until_chunk_completion(camera_capture):
    take = camera_capture
    proof = take.args.out / 'camera-coverage.json'
    take.env.reset()
    assert proof.is_file()
    before = take.capture.seen
    take.capture.begin_chunk()
    assert not proof.exists()
    actions = np.asarray([[[1.0] * 7, [2.0] * 7]])
    result = take.env.chunk_step(actions)
    assert result is take.env.chunk_result and not proof.exists()
    take.capture.check_chunk(before, actions[0])
    coverage = json.loads(proof.read_bytes())
    assert coverage['operation_complete'] is True and coverage['journal_rows'] == 3
    assert coverage['journal_sha256'] == hashlib.sha256(take.frames.getvalue().encode()).hexdigest()
    assert coverage['final_observed'] == {'reset_index': 0, 'step': 2, 'native_step': 17, 'sim_time_s': take.env.sim_time}
    assert len(take.env.actions) == 2 and not take.capture.failed


@pytest.mark.parametrize('change', [None, 'missing', 'stale_receipt', 'truncated_journal', 'hash', 'rows',
    'last_clock', 'step', 'native_step', 'sim_time_s', 'reset_index', 'incomplete'])
def test_libero_coverage_binds_exact_journal_and_final_state(native_serve, change):
    take = native_serve
    demo_camera.serve(take.args, [])
    journal = take.args.out / 'frames.jsonl'
    path = take.args.out / 'camera-coverage.json'
    coverage = demo_camera.validate_libero_capture_coverage(journal, take.args.episode)
    assert coverage['journal_rows'] == 4 and coverage['final_observed']['step'] == 3
    assert coverage['final_observed']['native_step'] == take.env.native_step
    assert coverage['final_observed']['sim_time_s'] == take.env.sim_time
    if change is None:
        assert len(take.env.actions) == 3
        return
    if change == 'missing':
        path.unlink()
    elif change == 'stale_receipt':
        path.write_bytes(take.observed['reset_coverage'])
    elif change == 'truncated_journal':
        journal.write_bytes(b'\n'.join(journal.read_bytes().splitlines()[:-1]) + b'\n')
    else:
        if change == 'hash':
            coverage['journal_sha256'] = '0' * 64
        elif change == 'rows':
            coverage['journal_rows'] -= 1
        elif change == 'last_clock':
            coverage['last_capture_mono_ns'] -= 1
        elif change == 'incomplete':
            coverage['operation_complete'] = False
        else:
            coverage['final_observed'][change] += 1
        path.write_text(json.dumps(coverage))
    with pytest.raises((OSError, ValueError)):
        demo_camera.validate_libero_capture_coverage(journal, take.args.episode)
    assert len(take.env.actions) == 3  # Validation never reruns or reconstructs motion.


@pytest.mark.parametrize('failure_at', ['image', 'coverage'])
def test_libero_wrap_rejects_lost_error_receipt_after_valid_reset(camera_wrapper, monkeypatch, failure_at):
    import errno

    take = camera_wrapper
    native = ['python-native', str(demo_camera.original(take.args)), '--parent-watch']
    observed = {}

    def run_path(path, *, run_name):
        take.daemon('env_server', native)
        (take.args.out / 'images').mkdir()
        journal = take.args.out / 'frames.jsonl'
        with journal.open('x', encoding='utf-8') as frames:
            env = _NativeEnv()
            capture = demo_camera._LiberoCapture(env, take.args, frames)
            capture.install()
            assert env.reset() is env.reset_result
            initial = demo_camera.validate_libero_capture_coverage(journal, take.args.episode)
            assert initial['journal_rows'] == 1 and initial['final_observed']['step'] == 0
            original_open = Path.open
            denied = []

            def no_space(file, *args, **kwargs):
                image_write = file.parent == take.args.out / 'images'
                coverage_write = file.name == 'camera-coverage.json'
                if (file.name == 'camera-error.json'
                        or (failure_at == 'image' and image_write)
                        or (failure_at == 'coverage' and coverage_write)):
                    denied.append(file.name)
                    raise OSError(errno.ENOSPC, 'offline transient disk-full fixture')
                return original_open(file, *args, **kwargs)

            # Space returns before wrap inspects artifacts. The already-executed
            # action must neither be retried nor replaced when both writes fail.
            with monkeypatch.context() as transient:
                transient.setattr(Path, 'open', no_space)
                assert env.step(np.zeros((1, 7))) is env.step_results[-1]
            assert capture.failed and len(env.actions) == 1
            assert 'camera-error.json' in denied and len(denied) == 2
            assert not (take.args.out / 'camera-error.json').exists()
            assert not (take.args.out / 'camera-coverage.json').exists()
            observed.update(env=env, rows=capture.row_count)

    monkeypatch.setattr(demo_camera.runpy, 'run_path', run_path)
    with pytest.raises(RuntimeError, match='Do not reuse the recording or replay an action'):
        demo_camera.wrap(take.args, [str(take.entry)])
    terminal = json.loads((take.args.out / 'capture-result.json').read_bytes())
    assert terminal['program_ok'] is True
    assert terminal['nonempty_camera_journal_without_reported_error'] is False
    assert terminal['libero_coverage'] is None and terminal['libero_coverage_error']
    assert len(observed['env'].actions) == 1
    assert observed['rows'] == (1 if failure_at == 'image' else 2)
    assert (take.args.out / 'frames.jsonl').stat().st_size > 0
    assert take.daemon.__init__ is take.original_init
