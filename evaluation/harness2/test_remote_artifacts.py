"""Exercise RoboCasa's public artifact calls through the same JSON boundary as a real run."""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import os
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from episode import RemoteBackend
from remote_bridge import Simulator
from pyrualean.robocasa import RobocasaRobot
from test_rldx_policy import pinned_checkpoint


def test_success_criteria_reads_session_file_without_redirecting_step_reads(tmp_path):
    (tmp_path / 'success_criteria.md').write_text('the episode predicate')
    (tmp_path / 'step-2').mkdir()
    (tmp_path / 'step-2/success_criteria.md').write_text('step-specific bytes')

    class Files:
        def artifact(self, name, step=-1):
            directory = tmp_path if step is None else tmp_path / f'step-{step}'
            return (directory / name).read_bytes()

    bridge = Simulator(SimpleNamespace(root=tmp_path))
    bridge.toolkit, bridge.episode, bridge.backend = object(), 'fixture', Files()
    client = RemoteBackend('http://127.0.0.1', 'fixture', 'unused-in-process')
    client.rpc = lambda op, **args: bridge.dispatch(json.loads(json.dumps(dict(op=op, episode='fixture', **args))))
    robot = RobocasaRobot(client, primitives='no-vla')
    assert robot.success_criteria() == 'the episode predicate'
    assert robot.artifact('success_criteria.md', step=2) == b'step-specific bytes'


@dataclass
class _Card:
    images: dict


class _NativeToolkit:
    """Offline camera/recording boundary, not evidence of a live simulator run."""

    def __init__(self):
        self.step = self.frames = self.actions = self.closed = self.stopped = self.boots = 0
        self.render_calls = []
        self.meta_calls = []
        self.render_error = None
        self.render_hook = None
        self.native_camera = 'robot0_agentview_right'
        self.shape = (768, 768, 3)
        self.dtype = np.uint8
        self.advance = True
        self.result_step = None
        self.results = []
        self.state = SimpleNamespace(latest_record=lambda: SimpleNamespace(step_idx=self.step),
                                     load_bytes=self.load_bytes)
        self._primitives = SimpleNamespace(env=self, recorded_frame_count=lambda: self.frames)

    def execute_tool(self, name, arguments):
        if name != 'view_env_state':
            self.actions += 1
            self.step += int(self.advance)
            self.frames += 7
        result = {'step': self.step if self.result_step is None else self.result_step,
                  'state': {'recorded': self.step}, 'task_language': 'fixture task',
                  'log': {'result': {'physical_action_count': self.actions}}}
        self.results.append(result)
        return SimpleNamespace(result=result)

    def get_camera_meta(self, camera, *, height, width):
        self.meta_calls.append((camera, height, width))
        return {'camera_name': self.native_camera, 'height': height, 'width': width,
                'intrinsic': np.eye(3), 'extrinsic_cam2world': np.eye(4)}

    def render_camera(self, camera, *, height, width, depth):
        assert self.bridge.lock._is_owned()
        self.render_calls.append((self.step, self.frames, camera, height, width, depth))
        if self.render_error is not None:
            raise self.render_error
        pixels = np.zeros(self.shape, dtype=self.dtype)
        pixels[:] = 20 + self.step
        pixels[0, 0] = 80 + self.step
        if self.render_hook is not None:
            self.render_hook()
        return pixels

    def load_bytes(self, name, step=-1):
        directory = self.out if step is None else self.out / f'step-{step}'
        return (directory / name).read_bytes()

    def solved(self):
        return False

    def close(self):
        self.closed += 1

    def stop(self):
        self.stopped += 1


@pytest.fixture
def native_bridge(tmp_path, monkeypatch, request):
    from pyrualean.hosts import rpent_robocasa

    native = _NativeToolkit()
    mode = getattr(request, 'param', 'no-vla')
    args = SimpleNamespace(root=tmp_path, gpu=0, rpent=tmp_path, assets=tmp_path, primitives=mode)
    if mode == 'full':
        checkpoint = request.getfixturevalue('pinned_checkpoint')
        args.vla_model_path, args.vla_manifest = checkpoint.root, checkpoint.manifest
        for key in ('RLDX_MAX_CHUNKS', 'RLDX_ACTION_STEPS_PER_CHUNK', 'RLDX_SETTLE_PATIENCE'):
            monkeypatch.setenv(key, '1')
    bridge = Simulator(args)
    native.bridge = bridge

    def boot(cell, out, **options):
        assert options['vla_enabled'] is (mode == 'full')
        native.boot_options = options
        native.boot_environment = {key: os.environ.get(key)
                                   for key in ('RLDX_MAX_CHUNKS', 'RLDX_ACTION_STEPS_PER_CHUNK', 'RLDX_SETTLE_PATIENCE')}
        native.boots += 1
        native.out = out
        return native, [native]

    def dump_card(toolkit, cell, out):
        images = {}
        for camera in ('agentview', 'navview', 'wrist'):
            path = out / f'{camera}.png'
            Image.new('RGB', (256, 256), (20, 40, 120)).save(path)
            images[camera] = str(path)
        return _Card(images)

    monkeypatch.setattr(rpent_robocasa, 'boot', boot)
    monkeypatch.setattr(rpent_robocasa, 'dump_card', dump_card)
    try:
        yield bridge, native
    finally:
        bridge.close()


def _start(bridge, **options):
    return bridge.dispatch(dict(op='start', episode='fixture', task='PrepareCoffee', seed=0, **options))


def _move(bridge):
    return bridge.dispatch(dict(op='execute', episode='fixture', name='move_to', arguments={}))


def _snapshot(bridge, step):
    return bridge.dispatch(dict(op='snapshot_image', episode='fixture', camera='agentview_right', step=step))


def _capture_events(bridge):
    return [row for line in bridge.audit.read_text().splitlines()
            if (row := json.loads(line))['event'].startswith('snapshot_image')]


@pytest.mark.parametrize('option', [None, 0, 1, 'true', [], {}])
def test_stereo_option_is_boolean_before_resource_creation(native_bridge, option):
    bridge, native = native_bridge
    with pytest.raises(ValueError, match='boolean'):
        _start(bridge, stereo_observation=option)
    assert native.boots == native.closed == native.stopped == 0
    assert list(bridge.args.root.iterdir()) == []


@pytest.mark.parametrize('options', [{}, {'stereo_observation': False}])
def test_default_bridge_never_discovers_or_renders_private_camera(native_bridge, options):
    bridge, native = native_bridge
    response = _start(bridge, **options)
    assert 'snapshot_cameras' not in response
    assert _move(bridge) == native.results[-1]
    assert native.meta_calls == native.render_calls == []
    assert not list(bridge.args.root.glob('.snapshots-*'))
    with pytest.raises(ValueError, match='negotiated'):
        _snapshot(bridge, 1)
    assert _capture_events(bridge) == []


def test_stereo_negotiates_private_native_rgb_without_changing_pair_hash(native_bridge):
    bridge, native = native_bridge
    response = _start(bridge, stereo_observation=True)
    assert response['snapshot_cameras'] == ['agentview_right']
    assert list(response['card']['images']) == ['agentview', 'navview', 'wrist']
    initial, images = response['initial'], response['card']['images']
    expected_hash = hashlib.sha256(json.dumps(
        {'state': initial.get('state'), 'task_progress': initial.get('task_progress'),
         'task_language': initial.get('task_language'),
         'images': {name: image['sha256'] for name, image in images.items()}},
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert response['pair_hash'] == expected_hash
    frame = _snapshot(bridge, 0)
    data = base64.b64decode(frame['data'], validate=True)
    assert frame == dict(episode='fixture', step=0, camera='agentview_right', mimeType='image/png',
                         data=frame['data'], sha256=hashlib.sha256(data).hexdigest())
    with Image.open(io.BytesIO(data)) as image:
        assert (image.format, image.mode, image.size) == ('PNG', 'RGB', (768, 768))
        assert image.getpixel((0, 0)) == (80, 80, 80)
        assert image.getpixel((0, 767)) == (20, 20, 20)
    assert native.actions == native.frames == 0
    assert native.render_calls == [(0, 0, 'agentview_right', 768, 768, False)]
    private_path = bridge._snapshot_images[('fixture', 0)][0]
    assert private_path.parent.parent == bridge.args.root
    assert private_path.parent != native.out
    assert private_path.stat().st_mode & 0o077 == 0
    assert private_path.parent.stat().st_mode & 0o077 == 0
    for name in ('0.png', '../.snapshots-fixture/0.png'):
        with pytest.raises((FileNotFoundError, ValueError)):
            bridge.dispatch(dict(op='artifact', episode='fixture', name=name, step=0))
    event, = _capture_events(bridge)
    assert set(event) == {'event', 'time_ns', 'monotonic_ns', 'episode', 'step', 'camera',
                          'native_camera', 'width', 'height', 'sha256', 'physics_steps'}
    assert event['sha256'] == frame['sha256'] and event['physics_steps'] == 0
    assert event['native_camera'] == 'robot0_agentview_right'
    assert event['width'] == event['height'] == 768
    assert frame['data'] not in bridge.audit.read_text()


@pytest.mark.parametrize('failure', ['camera', 'size', 'dtype', 'exception', 'step', 'physics'])
def test_stereo_boot_failure_refuses_negotiation_and_cleans_owned_simulator(native_bridge, failure):
    bridge, native = native_bridge
    if failure == 'camera':
        native.native_camera = 'robot0_agentview_left'
    elif failure == 'size':
        native.shape = (256, 256, 3)
    elif failure == 'dtype':
        native.dtype = np.float32
    elif failure == 'exception':
        native.render_error = RuntimeError('SECRET camera bytes and credentials')
    elif failure == 'step':
        native.render_hook = lambda: setattr(native, 'step', 1)
    else:
        native.render_hook = lambda: setattr(native, 'frames', 1)
    with pytest.raises(RuntimeError, match='Stereo snapshot initialization failed') as error:
        _start(bridge, stereo_observation=True)
    assert 'SECRET' not in str(error.value)
    assert native.boots == native.closed == native.stopped == 1
    assert bridge.toolkit is None and bridge.daemons == [] and not bridge._stereo_observation
    assert not bridge._snapshot_images
    event, = _capture_events(bridge)
    assert set(event) == {'event', 'time_ns', 'monotonic_ns', 'episode', 'step', 'camera', 'error'}
    assert event['event'] == 'snapshot_image_error' and event['step'] == 0
    assert event['error'] in ('RuntimeError', 'ValueError')
    assert 'SECRET' not in bridge.audit.read_text()
    with pytest.raises(ValueError, match='owned episode'):
        _snapshot(bridge, 0)


def test_failed_capture_preserves_physical_return_without_retry_or_frame_substitution(native_bridge):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    initial = _snapshot(bridge, 0)
    native.render_error = RuntimeError('SECRET pixels unavailable')
    result = _move(bridge)
    assert result == native.results[-1] and result['step'] == 1
    assert result['log']['result']['physical_action_count'] == native.actions == 1
    with pytest.raises(FileNotFoundError, match='exact step'):
        _snapshot(bridge, 1)
    assert _snapshot(bridge, 0) == initial
    native.render_error = None
    assert _move(bridge)['step'] == 2
    assert _snapshot(bridge, 2)['sha256'] != initial['sha256']
    with pytest.raises(FileNotFoundError):
        _snapshot(bridge, 1)
    assert native.actions == 2 and len(native.render_calls) == 3
    failure, = [event for event in _capture_events(bridge) if event['event'] == 'snapshot_image_error']
    assert failure['step'] == 1 and failure['error'] == 'RuntimeError'
    assert 'SECRET' not in bridge.audit.read_text()


@pytest.mark.parametrize('fields', [
    {}, {'step': None}, {'step': True}, {'step': False}, {'step': -1}, {'step': 0.0},
    {'step': 'latest'}, {'step': 0, 'camera': 'wrist'}, {'step': 0, 'episode': 'other'},
])
def test_snapshot_rejects_nonexact_or_cross_episode_requests_without_render(native_bridge, fields):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    request = dict(op='snapshot_image', episode='fixture', camera='agentview_right')
    request.update(fields)
    with pytest.raises(ValueError):
        bridge.dispatch(request)
    assert len(native.render_calls) == 1


def test_missing_and_corrupt_snapshot_never_render_on_read(native_bridge):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    with pytest.raises(FileNotFoundError):
        _snapshot(bridge, 1)
    path, _ = bridge._snapshot_images[('fixture', 0)]
    path.write_bytes(b'corrupt stored frame')
    with pytest.raises(ValueError, match='checksum'):
        _snapshot(bridge, 0)
    assert len(native.render_calls) == 1


@pytest.mark.parametrize('failure', ['duplicate', 'stale', 'wrong-step', 'physics', 'record'])
def test_stale_or_changed_identity_cannot_publish_a_snapshot(native_bridge, failure):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    if failure == 'duplicate':
        with bridge.lock:
            assert not bridge._record_snapshot(0, initial=True)
        missing_step = 0
    else:
        if failure == 'stale':
            native.advance = False
        elif failure == 'wrong-step':
            native.result_step = 40
        elif failure == 'physics':
            native.render_hook = lambda: setattr(native, 'frames', native.frames + 1)
        else:
            native.render_hook = lambda: setattr(native, 'step', native.step + 1)
        result = _move(bridge)
        assert result == native.results[-1] and native.actions == 1
        missing_step = result['step']
    with pytest.raises(FileNotFoundError):
        _snapshot(bridge, missing_step)
    assert _capture_events(bridge)[-1]['event'] == 'snapshot_image_error'


def test_exact_snapshot_is_readable_while_later_native_capture_holds_action_lock(native_bridge):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    _move(bridge)
    first = _snapshot(bridge, 1)
    entered, release = threading.Event(), threading.Event()

    def blocked_capture():
        entered.set()
        assert release.wait(5)

    native.render_hook = blocked_capture
    with ThreadPoolExecutor(2) as pool:
        action = pool.submit(_move, bridge)
        try:
            assert entered.wait(2)
            assert not action.done()
            assert pool.submit(_snapshot, bridge, 1).result(1) == first
            with pytest.raises(FileNotFoundError):
                pool.submit(_snapshot, bridge, 2).result(1)
            assert native.actions == 2 and len(native.render_calls) == 3
        finally:
            release.set()
        assert action.result(2)['step'] == 2
    assert _snapshot(bridge, 1) == first
    assert _snapshot(bridge, 2)['sha256'] != first['sha256']
    assert len(native.render_calls) == 3


def test_closed_episode_cannot_serve_private_frames(native_bridge):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    frame = _snapshot(bridge, 0)
    bridge.close()
    assert not bridge._stereo_observation and not bridge._snapshot_images
    with pytest.raises(ValueError, match='owned episode'):
        _snapshot(bridge, frame['step'])
    assert len(native.render_calls) == 1
    bridge.dispatch(dict(op='start', episode='other', task='PrepareCoffee', seed=0, stereo_observation=True))
    with pytest.raises(ValueError, match='owned episode'):
        _snapshot(bridge, 0)
    other = bridge.dispatch(dict(op='snapshot_image', episode='other', camera='agentview_right', step=0))
    assert other['episode'] == 'other' and other['step'] == 0
    assert len(native.render_calls) == 2


def test_snapshot_audit_precedes_tool_end_and_failure_does_not_replace_it(native_bridge):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    _move(bridge)
    native.render_error = RuntimeError('SECRET private camera transport detail')
    result = _move(bridge)
    rows = [json.loads(line) for line in bridge.audit.read_text().splitlines()]
    assert [row['event'] for row in rows] == [
        'boot_begin', 'snapshot_image', 'boot_end',
        'tool_begin', 'snapshot_image', 'tool_end',
        'tool_begin', 'snapshot_image_error', 'tool_end',
    ]
    assert rows[4]['step'] == 1 and rows[4]['physics_steps'] == 7
    assert rows[-1]['value'] == result == native.results[-1]
    assert rows[-2]['step'] == 2 and rows[-2]['error'] == 'RuntimeError'
    assert 'SECRET' not in bridge.audit.read_text()


@pytest.mark.parametrize('failure', ['all-post-action-writes', 'tool-end-only'])
def test_post_action_audit_outage_returns_result_but_never_publishes_frame(native_bridge, monkeypatch, failure):
    bridge, native = native_bridge
    _start(bridge, stereo_observation=True)
    initial = _snapshot(bridge, 0)
    write_event = bridge.event

    def audit(kind, **fields):
        if native.actions and (failure == 'all-post-action-writes' or kind == 'tool_end'):
            with pytest.raises(FileNotFoundError):
                _snapshot(bridge, 1)
            raise OSError('private ledger unavailable')
        write_event(kind, **fields)

    monkeypatch.setattr(bridge, 'event', audit)
    result = _move(bridge)
    assert result == native.results[-1] and result['step'] == 1
    assert result['log']['result']['physical_action_count'] == native.actions == 1
    with pytest.raises(FileNotFoundError):
        _snapshot(bridge, 1)
    assert _snapshot(bridge, 0) == initial
    assert not any(row['event'] == 'tool_end' for row in map(json.loads, bridge.audit.read_text().splitlines()))
    status = bridge.dispatch(dict(op='close', episode='fixture'))
    assert status['env_steps'] == 7
    assert status['cleanup_errors'] == (['episode_end audit: OSError'] if failure == 'all-post-action-writes' else [])
    assert bridge.toolkit is None and not bridge.daemons and not bridge._snapshot_images
    bridge.close()
    assert native.closed == native.stopped == 1


def test_private_store_collision_is_audited_and_refuses_boot(native_bridge):
    bridge, native = native_bridge
    (bridge.args.root / '.snapshots-fixture').mkdir()
    with pytest.raises(RuntimeError, match='Stereo snapshot initialization failed'):
        _start(bridge, stereo_observation=True)
    assert native.closed == native.stopped == 1 and not native.render_calls
    event, = _capture_events(bridge)
    assert event['event'] == 'snapshot_image_error' and event['error'] == 'FileExistsError'


@pytest.mark.parametrize('native_bridge', ['full'], indirect=True)
def test_full_bridge_requires_matching_host_opt_in_and_pins_native_boot(native_bridge, pinned_checkpoint):
    bridge, native = native_bridge
    response = _start(bridge, primitives='full')
    assert response['primitives'] == 'full' and response['no_vla'] is False and response['vla_enabled'] is True
    assert response['rldx_profile'] == pinned_checkpoint.profile
    assert native.boot_options['vla_enabled'] is True and native.boot_options['env_only'] is False
    assert native.boot_options['vla_model_path'] == str(pinned_checkpoint.root)
    environment = {'RLDX_MAX_CHUNKS': '40', 'RLDX_ACTION_STEPS_PER_CHUNK': '8', 'RLDX_SETTLE_PATIENCE': '999'}
    assert native.boot_environment == environment
    boot = next(json.loads(row) for row in bridge.audit.read_text().splitlines()
                if json.loads(row)['event'] == 'boot_begin')
    assert boot['no_vla'] is False and boot['rldx_profile'] == pinned_checkpoint.profile
    assert boot['rldx_environment'] == environment
    for name in ('rldx_skill', 'rldx_arm'):
        assert bridge.dispatch(dict(op='execute', episode='fixture', name=name, arguments={})) == native.results[-1]
    assert native.actions == 2 and native.boots == 1
    assert native.meta_calls == native.render_calls == []
    assert 'snapshot_cameras' not in response


@pytest.mark.parametrize('native_bridge', ['full'], indirect=True)
@pytest.mark.parametrize('options', [{}, {'primitives': 'no-vla'}])
def test_full_bridge_refuses_missing_host_opt_in_before_boot(native_bridge, options):
    bridge, native = native_bridge
    with pytest.raises(ValueError, match='matching explicit'):
        _start(bridge, **options)
    assert native.boots == native.actions == 0
    assert list(bridge.args.root.iterdir()) == []


def test_default_bridge_refuses_full_request_even_with_ambient_model(native_bridge, monkeypatch):
    bridge, native = native_bridge
    monkeypatch.setenv('RLDX_MODEL_PATH', '/ambient-path-does-not-opt-in')
    with pytest.raises(ValueError, match='matching explicit'):
        _start(bridge, primitives='full')
    assert native.boots == 0 and list(bridge.args.root.iterdir()) == []


@pytest.mark.parametrize('name', ['rldx_skill', 'rldx_arm'])
def test_default_bridge_refuses_full_tool_names_without_actuation(native_bridge, name):
    bridge, native = native_bridge
    response = _start(bridge)
    assert not {'primitives', 'no_vla', 'vla_enabled', 'rldx_profile'} & response.keys()
    with pytest.raises(ValueError, match='no-VLA'):
        bridge.dispatch(dict(op='execute', episode='fixture', name=name, arguments={}))
    assert native.actions == 0 and native.boot_options['vla_enabled'] is False
    assert 'vla_model_path' not in native.boot_options and 'env_only' not in native.boot_options


@pytest.mark.parametrize('native_bridge', ['full'], indirect=True)
@pytest.mark.parametrize('field', ['vla_model_path', 'vla_manifest', 'vla_endpoint', 'rldx_profile',
                                  'RLDX_MAX_CHUNKS', 'env_only'])
def test_bridge_rpc_cannot_select_model_endpoint_manifest_or_limits(native_bridge, field):
    bridge, native = native_bridge
    with pytest.raises(ValueError, match='operator-pinned'):
        _start(bridge, primitives='full', **{field: 'untrusted-rpc-value'})
    assert native.boots == native.actions == 0 and list(bridge.args.root.iterdir()) == []


@pytest.mark.parametrize('native_bridge', ['full'], indirect=True)
@pytest.mark.parametrize('change', ['manifest', 'installed_file'])
def test_bridge_revalidates_pinned_installation_immediately_before_boot(native_bridge, pinned_checkpoint, change):
    bridge, native = native_bridge
    if change == 'manifest':
        pinned_checkpoint.manifest.write_text(json.dumps(pinned_checkpoint.records, indent=2))
    else:
        (pinned_checkpoint.root / 'model-00001-of-00001.safetensors').write_bytes(b'truncated')
    with pytest.raises(ValueError):
        _start(bridge, primitives='full')
    assert native.boots == native.actions == 0 and list(bridge.args.root.iterdir()) == []


@pytest.mark.parametrize('options', [dict(primitives='full'), dict(primitives='no-vla', vla_model_path='model')])
def test_bridge_rejects_incomplete_operator_pinning_at_initialization(tmp_path, options):
    with pytest.raises(ValueError):
        Simulator(SimpleNamespace(root=tmp_path, **options))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('primitives', ['no-vla', 'full'])
def test_native_robot_and_sdk_surface_expose_only_selected_primitives(tmp_path, primitives):
    from episode import interface_tools
    from pyrualean.sdk_ptc_surface import SdkPtcSurface

    robot = RobocasaRobot(SimpleNamespace(), primitives=primitives)
    surface = SdkPtcSurface(robot, tmp_path, primitives, 'offline-primitive-surface')
    names = {tool['name'] for tool in interface_tools(surface)}
    if primitives == 'full':
        assert {'rldx_skill', 'rldx_arm'} <= names
    else:
        assert not {'rldx_skill', 'rldx_arm'} & names
    assert 'move_to' in names and 'show' in names
