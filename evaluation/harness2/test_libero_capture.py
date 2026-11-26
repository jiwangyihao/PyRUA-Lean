"""Offline recording contracts only; fixture bytes/actions are never physical evidence."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import episode
import libero_policy
import remote_bridge
from libero_policy import PI05_REPO, PI05_REVISION, SAM3_REPO, SAM3_REVISION, pinned_libero, validate_libero_profile
from pyrualean.libero import LiberoRobot, STATEFUL_TOOLS
from pyrualean.sdk_ptc_surface import SdkPtcSurface


def _file_record(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    weight = path.suffix in {'.safetensors', '.pt'}
    return dict(path=name, local_path=str(path), expected_local_path=str(path),
                size=len(data), expected_size=len(data), sha256=digest,
                expected_sha256=digest if weight else None,
                upstream_git_blob_id=hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest(),
                status='verified')


@pytest.fixture
def libero_manifest(tmp_path):
    pi05, sam3 = tmp_path / 'pi05', tmp_path / 'sam3'
    pi05.mkdir()
    sam3.mkdir()
    resources = [
        dict(repo_id=PI05_REPO, revision=PI05_REVISION, local_directory=str(pi05), status='verified', files=[
            _file_record(pi05, '.gitattributes', b'*.safetensors filter=lfs\n'),
            _file_record(pi05, 'metadata.pt', b'offline metadata fixture'),
            _file_record(pi05, 'model.safetensors', b'offline weight fixture'),
            _file_record(pi05, 'physical-intelligence/libero/norm_stats.json', b'{"offline": true}')]),
        dict(repo_id=SAM3_REPO, revision=SAM3_REVISION, local_directory=str(sam3), status='verified', files=[
            _file_record(sam3, 'sam3.pt', b'offline segmentation fixture')]),
    ]
    manifest = tmp_path / 'resource-manifest.json'
    document = {'schema_version': 1, 'resources': resources}
    manifest.write_text(json.dumps(document))
    profile = dict(model_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   pi05_revision=PI05_REVISION, sam3_revision=SAM3_REVISION)
    environment = dict(PI05_CHECKPOINT_PATH=str(pi05), SAM3_CHECKPOINT_PATH=str(sam3 / 'sam3.pt'))
    return SimpleNamespace(path=manifest, document=document, pi05=pi05, sam3=sam3,
                           profile=profile, environment=environment)


def test_installed_single_file_format_binds_original_manifest_and_both_paths(libero_manifest, monkeypatch):
    fixture = libero_manifest
    monkeypatch.setenv('PI05_CHECKPOINT_PATH', '/ambient/not-selected')
    monkeypatch.setenv('SAM3_CHECKPOINT_PATH', '/ambient/not-selected.pt')
    monkeypatch.setenv('OPENPI_DATA_HOME', '/operator/cache')
    assert not (fixture.pi05 / 'config.json').exists()
    assert not (fixture.pi05 / 'model.safetensors.index.json').exists()
    assert pinned_libero(fixture.path) == (fixture.profile, fixture.environment)
    assert os.environ['PI05_CHECKPOINT_PATH'] == '/ambient/not-selected'
    assert os.environ['SAM3_CHECKPOINT_PATH'] == '/ambient/not-selected.pt'
    assert os.environ['OPENPI_DATA_HOME'] == '/operator/cache'
    fixture.document['source_sha256'] = '0' * 64
    fixture.path.write_text(json.dumps(fixture.document))
    profile, _ = pinned_libero(fixture.path)
    assert profile['model_manifest_sha256'] == hashlib.sha256(fixture.path.read_bytes()).hexdigest()
    assert profile['model_manifest_sha256'] != fixture.document['source_sha256']


@pytest.mark.parametrize('change', [
    'list_document', 'missing_resource', 'duplicate_resource', 'wrong_repo', 'wrong_revision',
    'unverified_resource', 'relative_root', 'empty_files', 'duplicate_file', 'traversal', 'absolute',
    'local_path', 'expected_local_path', 'wrong_size', 'float_size', 'wrong_expected_size',
    'bad_sha', 'expected_sha', 'git_blob', 'unverified_file', 'missing_weight_digest',
    'missing_metadata', 'missing_normalization', 'missing_sam3',
])
def test_manifest_rejects_unverified_or_inconsistent_bindings(libero_manifest, change):
    fixture = libero_manifest
    document = fixture.document
    resources = document['resources']
    resource = resources[0]
    item = resource['files'][0]
    if change == 'list_document':
        document = resources
    elif change == 'missing_resource':
        resources.pop()
    elif change == 'duplicate_resource':
        resources.append(dict(resource))
    elif change == 'wrong_repo':
        resource['repo_id'] = 'other/repository'
    elif change == 'wrong_revision':
        resource['revision'] = 'f' * 40
    elif change == 'unverified_resource':
        resource['status'] = 'downloaded'
    elif change == 'relative_root':
        resource['local_directory'] = 'pi05'
    elif change == 'empty_files':
        resource['files'] = []
    elif change == 'duplicate_file':
        resource['files'].append(dict(item))
    elif change == 'traversal':
        item['path'] = '../escaped'
    elif change == 'absolute':
        item['path'] = item['local_path']
    elif change in {'local_path', 'expected_local_path'}:
        item[change] = str(fixture.sam3 / '.gitattributes')
    elif change == 'wrong_size':
        item['size'] += 1
        item['expected_size'] = item['size']
    elif change == 'float_size':
        item['size'] = float(item['size'])
    elif change == 'wrong_expected_size':
        item['expected_size'] += 1
    elif change == 'bad_sha':
        item['sha256'] = 'A' * 64
    elif change == 'expected_sha':
        item['expected_sha256'] = 'b' * 64
    elif change == 'git_blob':
        item['upstream_git_blob_id'] = '0' * 40
    elif change == 'unverified_file':
        item['status'] = 'downloaded'
    elif change == 'missing_weight_digest':
        resource['files'][2]['expected_sha256'] = None
    elif change in {'missing_metadata', 'missing_normalization'}:
        name = 'metadata.pt' if change == 'missing_metadata' else 'physical-intelligence/libero/norm_stats.json'
        resource['files'] = [row for row in resource['files'] if row['path'] != name]
    elif change == 'missing_sam3':
        resources[1]['files'] = [_file_record(fixture.sam3, 'other.pt', b'wrong weight')]
    fixture.path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        pinned_libero(fixture.path)


@pytest.mark.parametrize('change', ['missing', 'metadata_bytes', 'small_weight_bytes', 'escaped_symlink'])
def test_manifest_checks_installed_files(libero_manifest, change, tmp_path):
    fixture = libero_manifest
    path = fixture.pi05 / '.gitattributes'
    if change == 'missing':
        path.unlink()
    elif change == 'metadata_bytes':
        path.write_bytes(b'x' * path.stat().st_size)
    elif change == 'small_weight_bytes':
        path = fixture.pi05 / 'model.safetensors'
        path.write_bytes(b'x' * path.stat().st_size)
    else:
        outside = tmp_path / 'outside'
        outside.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(outside)
    with pytest.raises((ValueError, FileNotFoundError)):
        pinned_libero(fixture.path)


def test_large_published_weights_are_never_loaded_or_rehashed(libero_manifest, monkeypatch):
    fixture = libero_manifest
    large = set()
    for resource in fixture.document['resources']:
        for item in resource['files']:
            if item['path'] not in {'model.safetensors', 'sam3.pt'}:
                continue
            path = Path(item['local_path'])
            # Sparse, explicitly offline fixture: no real checkpoint bytes are created.
            item['size'] = item['expected_size'] = libero_policy._METADATA_LIMIT + 1
            with path.open('wb') as stream:
                stream.truncate(item['size'])
            large.add(path)
    fixture.path.write_text(json.dumps(fixture.document))
    original = Path.open

    def bounded_open(path, mode='r', *args, **kwargs):
        if path in large and 'r' in mode:
            pytest.fail('Boot reread a published multi-GB weight')
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', bounded_open)
    first = pinned_libero(fixture.path)
    assert pinned_libero(fixture.path) == first


def test_indexed_weight_mapping_must_exactly_cover_recorded_shards(libero_manifest):
    fixture = libero_manifest
    resource = fixture.document['resources'][0]
    resource['files'] = [row for row in resource['files'] if row['path'] != 'model.safetensors']
    (fixture.pi05 / 'model.safetensors').unlink()
    resource['files'].extend([
        _file_record(fixture.pi05, 'model-1.safetensors', b'offline shard one'),
        _file_record(fixture.pi05, 'model-2.safetensors', b'offline shard two'),
        _file_record(fixture.pi05, 'model.safetensors.index.json', json.dumps({
            'weight_map': {'a': 'model-1.safetensors', 'b': 'model-2.safetensors'}}).encode())])
    fixture.path.write_text(json.dumps(fixture.document))
    assert pinned_libero(fixture.path)[1] == fixture.environment
    resource['files'][-1] = _file_record(fixture.pi05, 'model.safetensors.index.json', json.dumps({
        'weight_map': {'a': 'model-1.safetensors', 'b': 'not-recorded.safetensors'}}).encode())
    fixture.path.write_text(json.dumps(fixture.document))
    with pytest.raises(ValueError, match='shard index'):
        pinned_libero(fixture.path)


@pytest.mark.parametrize('field,value', [('model_manifest_sha256', 'A' * 64),
                                         ('pi05_revision', 'f' * 40), ('sam3_revision', 'f' * 40),
                                         ('max_chunks', 40)])
def test_profile_requires_exact_pinned_pair(libero_manifest, field, value):
    with pytest.raises(ValueError):
        validate_libero_profile(dict(libero_manifest.profile, **{field: value}))
    assert validate_libero_profile(libero_manifest.profile) == libero_manifest.profile


class _Toolkit:
    """Offline native boundary; no fixture output is a claimed simulator observation."""
    def __init__(self):
        self.step = self.frames = self.closed = self.solved_calls = 0
        self.success = False
        self.calls = []
        self.state = SimpleNamespace(artifact_path=lambda name, step=0: self.out / name,
                                     load_bytes=lambda name, step=-1: (self.out / name).read_bytes())
        self._primitives = SimpleNamespace(recorded_frame_count=lambda: self.frames)

    def execute_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == 'view_camera_meta':
            return SimpleNamespace(result=dict(camera_meta={'camera_name': arguments['camera'],
                'height': 256, 'width': 256, 'intrinsic': [[2, 0, 1], [0, 2, 1], [0, 0, 1]]}))
        if name == 'back_project':
            result = dict(step=self.step, camera=arguments['camera'], resolution=arguments['resolution'])
            if 'row_range' in arguments:
                result.update(center_xyz=[0.2, 0.3, 0.4], median_xyz=[0.21, 0.31, 0.41], n_valid=12)
            else:
                result.update(world_xyz=[0.1, 0.2, 0.3], pixel=[arguments['row'], arguments['col']],
                              image_size=[256, 256])
            return SimpleNamespace(result=result)
        if name == 'segment':
            return SimpleNamespace(result=dict(found=True, world_xyz=[0.1, 0.2, 0.3], score=0.9,
                                               step=self.step, camera=arguments.get('camera', 'agentview')))
        if name in STATEFUL_TOOLS:
            self.step += 1
            self.frames += 7
        return SimpleNamespace(result=dict(step=self.step, task_language='offline two-mug fixture',
            terminated=False, truncated=False, success=True,
            state=dict(robot0_eef_pos=[0.1, 0.2, 0.3], robot0_eef_quat=[0, 0, 0, 1],
                       robot0_gripper_qpos=[0.02, -0.02], object_names=['mug_1', 'mug_2'],
                       private_object_pose=[9, 8, 7]),
            log={'result': {'success': True, 'native_fixture': True}}))

    def solved(self):
        self.solved_calls += 1
        return self.success

    def close(self):
        self.closed += 1

    def cancel_active_and_wait(self):
        return None


@pytest.fixture
def private_libero(tmp_path, monkeypatch, libero_manifest):
    from pyrualean.hosts import rpent_libero

    root = tmp_path / 'bridge'
    root.mkdir()
    toolkit = _Toolkit()
    captures = []
    monkeypatch.setenv('PI05_CHECKPOINT_PATH', '/ambient-wrong-pi05')
    monkeypatch.setenv('SAM3_CHECKPOINT_PATH', '/ambient-wrong-sam3.pt')
    monkeypatch.setenv('OPENPI_DATA_HOME', '/operator-openpi-cache')

    def boot(cell, out, *, rpent_root=None, env_only=False, vla_endpoint=None, sam3_endpoint=None):
        # Exact frozen boot signature deliberately rejects RoboCasa/model kwargs.
        captures.append(dict(cell=cell, options=dict(rpent_root=rpent_root, env_only=env_only,
                             vla_endpoint=vla_endpoint, sam3_endpoint=sam3_endpoint),
                             environment={key: os.environ[key] for key in libero_manifest.environment},
                             openpi_data_home=os.environ['OPENPI_DATA_HOME']))
        toolkit.out = out
        for name in ('agentview_high.png', 'wrist_high.png'):
            Image.new('RGB', (4, 4), (30, 60, 90)).save(out / name)
        return toolkit, []

    monkeypatch.setattr(rpent_libero, 'boot', boot)
    args = SimpleNamespace(root=root, robot='libero', primitives='full', vla_manifest=libero_manifest.path,
                           rpent=tmp_path / 'rpent', gpu=0)
    bridge = remote_bridge.Simulator(args)
    try:
        yield SimpleNamespace(bridge=bridge, toolkit=toolkit, captures=captures, manifest=libero_manifest)
    finally:
        bridge.close()


def _start(bridge, **changes):
    request = dict(op='start', episode='offline-libero', robot='libero', suite='libero_10_swap', task=4,
                   seed=2, primitives='full', max_env_steps=1000)
    request.update(changes)
    return bridge.dispatch(request)


def _client(bridge):
    client = episode.RemoteBackend('http://127.0.0.1:1', 'offline-libero', 'offline-not-a-capability')
    client.robot, client.primitives = 'libero', 'full'
    client.rpc = lambda op, **options: bridge.dispatch(json.loads(json.dumps(dict(op=op, episode=client.episode, **options))))
    return client


def test_native_private_boot_and_recorded_identity(private_libero):
    fixture = private_libero
    initial = _start(fixture.bridge)
    capture = fixture.captures[0]
    assert capture['cell'].suite == 'libero_10_swap' and type(capture['cell'].task) is int
    assert capture['cell'].task == 4 and capture['cell'].seed == 2 and capture['cell'].libero_type == 'pro'
    assert capture['options'] == dict(rpent_root=str(fixture.bridge.args.rpent), env_only=False,
                                      vla_endpoint=None, sam3_endpoint=None)
    assert capture['environment'] == fixture.manifest.environment
    assert capture['openpi_data_home'] == '/operator-openpi-cache'
    assert episode._capture_profile(initial, 'libero', 'libero_10_swap', 4, 2, 'full') == fixture.manifest.profile
    assert initial['card']['suite'] == initial['suite'] == 'libero_10_swap'
    assert initial['card']['task'] == initial['task'] == 4
    assert set(initial['card']['images']) == {'agentview', 'wrist'}
    assert 'rldx_profile' not in initial and initial['no_vla'] is False
    assert initial['policy_environment'] == fixture.manifest.environment
    expected = hashlib.sha256(json.dumps({
        'state': initial['initial']['state'], 'task_progress': initial['initial'].get('task_progress'),
        'task_language': initial['initial']['task_language'],
        'images': {name: image['sha256'] for name, image in initial['card']['images'].items()}},
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert initial['pair_hash'] == expected
    boot = json.loads(fixture.bridge.audit.read_text().splitlines()[0])
    assert boot['event'] == 'boot_begin' and boot['robot'] == 'libero'
    assert boot['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
    assert initial['boot_id'] == boot['boot_id']
    assert boot['task'] == boot['cell']['task'] == 4 and boot['seed'] == 2
    assert boot['pi05_profile'] == fixture.manifest.profile and boot['policy_environment'] == fixture.manifest.environment
    assert boot['boot_options'] == capture['options'] and boot['vla_enabled'] is True


def test_libero_surface_preserves_native_state_segmentation_and_solved(private_libero, tmp_path):
    fixture = private_libero
    _start(fixture.bridge)
    client = _client(fixture.bridge)
    robot = LiberoRobot(client, primitives='full')
    state = asdict(robot.state())
    assert state['object_names'] == ('mug_1', 'mug_2') and 'private_object_pose' not in state
    assert robot.segment('offline mug').found is True
    surface = SdkPtcSurface(robot, tmp_path / 'surface', 'full', 'offline-libero')
    assert {'pi0_pick', 'pi0_doubled', 'segment'} <= surface.methods
    assert not {'rldx_skill', 'rldx_arm', 'success_criteria'} & surface.methods
    text = episode.prompt_for(SimpleNamespace(render=lambda: 'offline task'), surface, 'reg-ts', '', 'full', 'libero')
    assert 'frozen Pi0.5 VLA' in text and 'SAM3' in text and 'RLDX' not in text
    assert 'No VLA is available.' not in text
    assert "Only the environment's success flag establishes task success" in text
    assert client.solved() is False  # Native envelope success=True is not the episode predicate.
    fixture.toolkit.success = True
    assert client.solved() is True and fixture.toolkit.solved_calls >= 2
    for name in ('pi0_pick', 'pi0_doubled'):
        result = client.execute_tool(name, {'fixture_only': True})
        assert result['log']['result'] == {'success': True, 'native_fixture': True}
    events = [json.loads(line) for line in fixture.bridge.audit.read_text().splitlines()]
    actions = [row for row in events if row['event'] == 'tool_end' and row['name'].startswith('pi0_')]
    assert [(row['env_steps_before'], row['env_steps_after']) for row in actions] == [(0, 7), (7, 14)]
    assert all(row['pi05_profile'] == fixture.manifest.profile for row in actions)
    assert client.rpc('close')['success'] is True
    assert fixture.toolkit.closed == 1


def test_libero_camera_meta_and_projection_use_native_readonly_tools(private_libero):
    fixture = private_libero
    _start(fixture.bridge)
    robot = LiberoRobot(_client(fixture.bridge), primitives='full')
    metadata = robot.camera_meta('wrist', step=0)
    assert metadata == {'camera_name': 'wrist', 'height': 256, 'width': 256,
                        'intrinsic': [[2, 0, 1], [0, 2, 1], [0, 0, 1]]}
    point = robot.back_project(5, 6, camera='wrist', resolution='low', step=0)
    assert point.world_xyz == (0.1, 0.2, 0.3) and point.pixel == (5, 6)
    assert point.camera == 'wrist' and point.resolution == 'low' and point.step == 0
    assert point.image_size == (256, 256)
    region = robot.region_center((5, 8), (6, 10), camera='wrist', resolution='low',
                                 z_min=0.1, z_max=0.5, step=0)
    assert region.center_xyz == (0.2, 0.3, 0.4) and region.median_xyz == (0.21, 0.31, 0.41)
    assert region.n_valid == 12 and region.camera == 'wrist' and region.step == 0
    assert fixture.toolkit.calls[-3:] == [
        ('view_camera_meta', {'camera': 'wrist', 'step': 0}),
        ('back_project', {'row': 5, 'col': 6, 'camera': 'wrist', 'resolution': 'low', 'step': 0}),
        ('back_project', {'row_range': [5, 8], 'col_range': [6, 10], 'camera': 'wrist',
                          'resolution': 'low', 'step': 0, 'z_min': 0.1, 'z_max': 0.5}),
    ]
    assert fixture.toolkit.step == fixture.toolkit.frames == 0
    events = [json.loads(line) for line in fixture.bridge.audit.read_text().splitlines()]
    reads = [row for row in events if row['event'] == 'tool_end']
    assert [row['name'] for row in reads] == ['view_camera_meta', 'back_project', 'back_project']
    assert all(row['env_steps_before'] == row['env_steps_after'] == 0 for row in reads)


@pytest.mark.parametrize('changes', [
    {'robot': 'robocasa'}, {'primitives': 'no-vla'}, {'suite': 'target'}, {'task': '4'}, {'task': True},
    {'seed': True}, {'max_env_steps': 0}, {'stereo_observation': True},
    {'pi05_profile': {}}, {'rldx_profile': {}}, {'policy_environment': {}},
    {'vla_endpoint': '127.0.0.1:9000'}, {'sam3_endpoint': '127.0.0.1:9001'},
])
def test_bridge_refuses_mixed_or_unsolicited_start_before_boot(private_libero, changes):
    with pytest.raises(ValueError):
        _start(private_libero.bridge, **changes)
    assert not private_libero.captures and private_libero.bridge.toolkit is None


@pytest.mark.parametrize('name', ['rldx_skill', 'rldx_arm', 'back_project_batch', 'query_world_map',
                                 'debug_simulation', 'reset', 'execute_code'])
def test_libero_bridge_never_exposes_other_robot_or_debug_tools(private_libero, name):
    _start(private_libero.bridge)
    count = len(private_libero.toolkit.calls)
    with pytest.raises(ValueError, match='outside'):
        private_libero.bridge.dispatch(dict(op='execute', episode='offline-libero', name=name, arguments={}))
    assert len(private_libero.toolkit.calls) == count


def test_bridge_revalidates_manifest_before_boot(private_libero):
    fixture = private_libero
    fixture.manifest.path.write_text(fixture.manifest.path.read_text() + '\n')
    with pytest.raises(ValueError, match='changed before'):
        _start(fixture.bridge)
    assert not fixture.captures and not (fixture.bridge.args.root / 'offline-libero').exists()


@pytest.mark.parametrize('changes', [{'primitives': 'no-vla'}, {'vla_model_path': '/other'}, {'vla_manifest': None}])
def test_libero_bridge_requires_explicit_full_manifest(libero_manifest, tmp_path, changes):
    fields = dict(root=tmp_path, robot='libero', primitives='full', vla_manifest=libero_manifest.path)
    fields.update(changes)
    with pytest.raises(ValueError):
        remote_bridge.Simulator(SimpleNamespace(**fields))


@pytest.mark.parametrize('change', ['robot', 'suite', 'task', 'seed', 'card_task', 'card_robot', 'rldx_profile', 'missing_pi05',
                                   'revision', 'no_vla', 'vla_enabled', 'environment', 'sam3_path'])
def test_host_rejects_mismatching_or_mixed_negotiation(private_libero, change):
    fixture = private_libero
    initial = _start(fixture.bridge)
    if change == 'robot':
        initial['robot'] = 'robocasa'
    elif change == 'suite':
        initial['suite'] = 'libero_10'
    elif change == 'task':
        initial['task'] = '4'
    elif change == 'seed':
        initial['seed'] = 3
    elif change == 'card_task':
        initial['card']['task'] = '4'
    elif change == 'card_robot':
        initial['card']['robot'] = 'robocasa'
    elif change == 'rldx_profile':
        initial['rldx_profile'] = {}
    elif change == 'missing_pi05':
        initial.pop('pi05_profile')
    elif change == 'revision':
        initial['pi05_profile'] = dict(initial['pi05_profile'], pi05_revision='f' * 40)
    elif change == 'no_vla':
        initial['no_vla'] = True
    elif change == 'vla_enabled':
        initial['vla_enabled'] = 1
    elif change == 'environment':
        initial['policy_environment']['OPENPI_DATA_HOME'] = '/unsolicited'
    elif change == 'sam3_path':
        initial['policy_environment']['SAM3_CHECKPOINT_PATH'] = str(fixture.manifest.sam3)
    with pytest.raises(ValueError):
        episode._capture_profile(initial, 'libero', 'libero_10_swap', 4, 2, 'full')


@pytest.mark.parametrize('mode', ['no-vla', 'full'])
def test_robocasa_refuses_unsolicited_pi05_profile(libero_manifest, mode):
    with pytest.raises(ValueError, match='unsolicited'):
        episode._capture_profile({'pi05_profile': libero_manifest.profile}, 'robocasa', 'target', 'PrepareCoffee', 0, mode)
    assert episode._capture_profile({}, 'robocasa', 'target', 'PrepareCoffee', 0, 'no-vla') is None


def _episode_argv(tmp_path):
    argv = ['--simulator-url', 'http://127.0.0.1:1', '--episode', 'offline-libero', '--arm', 'offline-arm',
            '--variant', 'reg-ts']
    for key in ('bridge-token-file', 'gateway-ready', 'launch', 'node', 'out'):
        argv.extend(['--' + key, str(tmp_path / key)])
    return argv


def test_episode_cli_selects_integer_libero_task_and_preserves_robocasa_defaults(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(episode, 'run', lambda args: seen.append(args) or 0)
    for options in ([], ['--robot', 'libero', '--suite', 'libero_10_swap', '--task', '4', '--primitives', 'full']):
        with pytest.raises(SystemExit) as error:
            episode.main(_episode_argv(tmp_path) + options)
        assert error.value.code == 0
    assert seen[0].robot == 'robocasa' and seen[0].suite == 'target' and seen[0].task == 'PrepareCoffee'
    assert seen[0].primitives == 'no-vla'
    assert seen[1].robot == 'libero' and seen[1].task == 4 and type(seen[1].task) is int


@pytest.mark.parametrize('extra', [['--monitor', mode] for mode in ('text', 'vision', 'admission')]
                         + [['--stereo-observation'], ['--task', 'PrepareCoffee'], ['--suite', 'target'],
                            ['--primitives', 'no-vla']])
def test_episode_cli_rejects_unsupported_libero_paths_before_dispatch(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(episode, 'run', lambda args: pytest.fail('Invalid LIBERO selection dispatched'))
    with pytest.raises(SystemExit) as error:
        episode.main(_episode_argv(tmp_path) + ['--robot', 'libero', '--suite', 'libero_10_swap',
                     '--task', '4', '--primitives', 'full'] + extra)
    assert error.value.code == 2 and not (tmp_path / 'out').exists()


def test_libero_bridge_cli_needs_no_robocasa_assets_or_model_path(tmp_path, monkeypatch):
    seen = []
    token = tmp_path / 'token'
    token.write_text('offline-token-' * 4)
    token.chmod(0o600)

    class Parsed(Exception):
        pass

    def inspect_args(args):
        seen.append(args)
        raise Parsed

    monkeypatch.setattr(remote_bridge, 'Simulator', inspect_args)
    with pytest.raises(Parsed):
        remote_bridge.main(['--root', str(tmp_path / 'root'), '--rpent', str(tmp_path / 'rpent'), '--gpu', '0',
                            '--token-file', str(token), '--robot', 'libero', '--primitives', 'full',
                            '--vla-manifest', str(tmp_path / 'resource-manifest.json')])
    assert seen[0].robot == 'libero' and seen[0].assets is None and seen[0].vla_model_path is None


@pytest.mark.parametrize('success', [False, True])
@pytest.mark.parametrize('status_injection', ['none', 'rldx_profile', 'pi05_profile', 'robot', 'code_repository'])
def test_episode_records_native_identity_profile_surface_and_actual_success(
        private_libero, tmp_path, monkeypatch, success, status_injection):
    from pyrualean import sdk_ptc_surface, mcp_server

    fixture = private_libero
    fixture.toolkit.success = success
    client = _client(fixture.bridge)
    monkeypatch.setattr(episode, 'RemoteBackend', lambda *args: client)
    monkeypatch.setattr(sdk_ptc_surface, 'HostControlServer', lambda *args: SimpleNamespace(
        start=lambda: str(tmp_path / 'offline.socket'), close=lambda: None))
    monkeypatch.setattr(mcp_server, 'ArmMcpServer', lambda *args, **kwargs: SimpleNamespace(
        start=lambda: 'http://127.0.0.1:1', stop=lambda: None))
    monkeypatch.setattr(episode, 'ThreadingHTTPServer', lambda *args: SimpleNamespace(
        server_port=1, serve_forever=lambda: None, shutdown=lambda: None, server_close=lambda: None))
    token = tmp_path / 'bridge-token'
    token.write_text('offline-bridge-token')
    token.chmod(0o600)
    gateway_token = tmp_path / 'gateway-token'
    gateway_token.write_text('offline-gateway-token')
    gateway = tmp_path / 'gateway.json'
    gateway.write_text(json.dumps(dict(model='offline-model', base_url='http://127.0.0.1:1/v1',
                                      token_file=str(gateway_token))))
    captures = []
    native_rpc = client.rpc
    status_replies = []
    unrelated = tmp_path / 'unrelated-repository'
    if status_injection == 'code_repository':
        unrelated.mkdir()
        (unrelated / 'not-selected.ts').write_text('// offline archive-boundary fixture\n')
    injected_values = {
        'rldx_profile': dict(model_manifest_sha256='0' * 64, max_chunks=40,
                             action_steps_per_chunk=8, settle_patience=999),
        'pi05_profile': dict(fixture.manifest.profile, model_manifest_sha256='0' * 64),
        'robot': 'robocasa', 'code_repository': str(unrelated),
    }

    def status_rpc(operation, **options):
        value = native_rpc(operation, **options)
        if operation == 'status' and captures:
            if status_injection != 'none':
                value = {**value, status_injection: injected_values[status_injection]}
            status_replies.append(value)
        return value

    client.rpc = status_rpc

    def launch(command, **options):
        captures.append(options)
        Path(command[command.index('--out') + 1]).write_text(json.dumps({'status': 'completed', 'errors': []}))
        return SimpleNamespace(pid=1, poll=lambda: 0, wait=lambda **kwargs: 0)

    monkeypatch.setattr(episode.subprocess, 'Popen', launch)
    args = SimpleNamespace(robot='libero', suite='libero_10_swap', task=4, seed=2, primitives='full',
        monitor='none', evolution='none', out=tmp_path / 'episode', bridge_token_file=token,
        simulator_url='http://127.0.0.1:1', episode='offline-libero', arm='offline-arm', variant='reg-ts',
        gateway_ready=gateway, system1_backend='openai-decisions', launch=tmp_path / 'launch.js', patch=[],
        max_env_steps=1000, budget_s=180, max_turns=40, max_executions=40, extra_prompt='',
        node=tmp_path / 'node', code_repo=None)
    assert episode.run(args) == (0 if status_injection == 'none' else 1)
    assert len(status_replies) == 1
    records = {name: json.loads((args.out / name).read_text())
               for name in ('episode.json', 'initial.json', 'command.json', 'control/ready.json')}
    for value in records.values():
        assert value['robot'] == 'libero' and value['suite'] == 'libero_10_swap'
        assert value['task'] == 4 and type(value['task']) is int and value['no_vla'] is False
        assert value['pi05_profile'] == fixture.manifest.profile and 'rldx_profile' not in value
        assert value['policy_environment'] == fixture.manifest.environment
    record, ready = records['episode.json'], records['control/ready.json']
    assert record['success'] is success and record['final_environment']['success'] is success
    assert record['success_source'] == 'simulator_predicate'
    if status_injection == 'none':
        assert record['status'] == 'completed' and not record['errors']
    else:
        assert status_injection in status_replies[0]
        assert record['status'] == 'infrastructure_error'
        assert len(record['errors']) == 1 and 'Bridge status' in record['errors'][0]
    assert record['code_repository'] == str(args.out / 'control' / 'code-repo')
    assert 'repository_archive' not in record and not (args.out / 'repository-after').exists()
    assert fixture.toolkit.solved_calls >= 2
    assert record['pair_hash'] == records['initial.json']['pair_hash']
    surface = ready['surface_manifest']
    assert surface['robot'] == 'libero' and surface['pi05_profile'] == fixture.manifest.profile
    assert {'pi0_pick', 'pi0_doubled', 'segment'} <= {tool['name'] for tool in surface['interface']['tools']}
    assert 'frozen Pi0.5 VLA' in ready['prompt'] and 'RLDX' not in ready['prompt']
    assert 'PI05_CHECKPOINT_PATH' not in captures[0]['env']  # Only native simulator children need node-local paths.
    assert 'SAM3_CHECKPOINT_PATH' not in captures[0]['env']


@pytest.mark.parametrize('reply', [None, {}, {'success': 1}, {'success': False, 'env_steps': True},
                                   {'success': False, 'env_steps': -1}, {'success': False, 'rldx_profile': {}}])
def test_environment_status_rejects_non_native_or_unsolicited_fields(reply):
    with pytest.raises(ValueError, match='Bridge status'):
        episode._environment_status(reply)


@pytest.mark.parametrize('steps', [None, 0, 42])
def test_environment_status_preserves_only_valid_native_fields(steps):
    reply = {'success': False, 'env_steps': steps}
    assert episode._environment_status(reply) == reply
    close = {**reply, 'cleanup_errors': ['offline cleanup fixture']}
    assert episode._environment_status(close, closing=True) == close
    with pytest.raises(ValueError, match='Bridge status'):
        episode._environment_status(close)
    with pytest.raises(ValueError, match='cleanup errors'):
        episode._environment_status({**close, 'cleanup_errors': 'not a list'}, closing=True)
