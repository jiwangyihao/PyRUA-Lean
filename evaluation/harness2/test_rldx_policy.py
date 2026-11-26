"""Offline checkpoint/launch contracts only; fixture bytes are not a VLA or physical evidence."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import demo_baseline
from rldx_policy import RLDX_LIMITS, apply_profile, negotiated_profile, pinned_model, primitive_mode, validate_profile


@pytest.fixture
def pinned_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp('rldx-manifest')
    root = directory / 'checkpoint'
    root.mkdir()
    contents = {'config.json': b'{}',
                'model.safetensors.index.json': b'{"weight_map":{"fixture.weight":"model-00001-of-00001.safetensors"}}',
                'model-00001-of-00001.safetensors': b'offline-contract-fixture-not-real-weights'}
    files = []
    for name, data in contents.items():
        (root / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        files.append(dict(path=name, bytes=len(data), sha256=digest,
                          upstream_lfs_sha256=digest if name.endswith('.safetensors') else None,
                          git_blob_id=hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()))
    records = [dict(repository='RLWRLD/RLDX-1-FT-RC365', requested_revision='a' * 40,
                    resolved_revision='a' * 40, path=str(root), support_only=False,
                    include_patterns=None, exclude_patterns=None, files=files)]
    manifest = directory / 'model-manifest.json'
    manifest.write_text(json.dumps(records))
    profile = dict(model_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), **RLDX_LIMITS)
    return SimpleNamespace(root=root, manifest=manifest, records=records, profile=profile, contents=contents)


def test_pinned_model_binds_resolved_operator_path_and_exact_manifest_bytes(pinned_checkpoint):
    fixture = pinned_checkpoint
    alias = fixture.root.parent / 'selected-checkpoint'
    alias.symlink_to(fixture.root, target_is_directory=True)
    root, profile = pinned_model('full', alias, fixture.manifest)
    assert root == fixture.root and profile == fixture.profile
    fixture.manifest.write_text(json.dumps(fixture.records, indent=2))
    _, reformatted = pinned_model('full', fixture.root, fixture.manifest)
    assert reformatted['model_manifest_sha256'] != profile['model_manifest_sha256']
    assert reformatted == dict(model_manifest_sha256=hashlib.sha256(fixture.manifest.read_bytes()).hexdigest(),
                               **RLDX_LIMITS)


@pytest.mark.parametrize('mutation', ['wrong_root', 'support_only', 'duplicate_root', 'empty_files',
                                       'traversal', 'absolute', 'duplicate_file', 'bad_size', 'bad_digest',
                                       'wrong_lfs_identity', 'missing_config'])
def test_pinned_model_rejects_unbound_or_malformed_manifest(pinned_checkpoint, mutation):
    fixture = pinned_checkpoint
    record = fixture.records[0]
    if mutation == 'wrong_root':
        record['path'] = str(fixture.root.parent)
    elif mutation == 'support_only':
        record['support_only'] = True
    elif mutation == 'duplicate_root':
        fixture.records.append(dict(record))
    elif mutation == 'empty_files':
        record['files'] = []
    elif mutation == 'traversal':
        record['files'][0]['path'] = '../config.json'
    elif mutation == 'absolute':
        record['files'][0]['path'] = str(fixture.root / 'config.json')
    elif mutation == 'duplicate_file':
        record['files'].append(dict(record['files'][0]))
    elif mutation == 'bad_size':
        record['files'][0]['bytes'] = True
    elif mutation == 'bad_digest':
        record['files'][0]['sha256'] = 'A' * 64
    elif mutation == 'wrong_lfs_identity':
        record['files'][-1]['upstream_lfs_sha256'] = '0' * 64
    else:
        record['files'].pop(0)
    fixture.manifest.write_text(json.dumps(fixture.records))
    with pytest.raises(ValueError):
        pinned_model('full', fixture.root, fixture.manifest)


@pytest.mark.parametrize('mutation', ['missing', 'size', 'same_size_metadata', 'unrecorded_shard'])
def test_pinned_model_checks_installed_files_not_just_manifest_text(pinned_checkpoint, mutation):
    fixture = pinned_checkpoint
    config = fixture.root / 'config.json'
    if mutation == 'missing':
        config.unlink()
    elif mutation == 'size':
        (fixture.root / 'model-00001-of-00001.safetensors').write_bytes(b'truncated')
    elif mutation == 'same_size_metadata':
        config.write_bytes(b'[]')
    else:
        path = fixture.root / 'model.safetensors.index.json'
        data = b'{"weight_map":{"fixture.weight":"not-recorded.safetensors"}}'
        path.write_bytes(data)
        row = fixture.records[0]['files'][1]
        row.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        fixture.manifest.write_text(json.dumps(fixture.records))
    with pytest.raises(ValueError):
        pinned_model('full', fixture.root, fixture.manifest)


@pytest.mark.parametrize('primitives,model,manifest', [('no-vla', 'model', None), ('no-vla', None, 'manifest'),
                                                       ('full', None, None), ('full', 'model', None),
                                                       ('full', None, 'manifest')])
def test_pinned_model_requires_both_explicit_paths_and_full_opt_in(primitives, model, manifest):
    with pytest.raises(ValueError):
        pinned_model(primitives, model, manifest)


def test_environment_never_auto_enables_vla(monkeypatch):
    monkeypatch.setenv('RLDX_MODEL_PATH', '/untrusted-ambient-checkpoint')
    monkeypatch.setenv('PYRUALEAN_PRIMITIVES', 'full')
    assert pinned_model('no-vla', None, None) == (None, None)
    with pytest.raises(ValueError, match='require'):
        pinned_model('full', None, None)


@pytest.mark.parametrize('value', [None, True, '', 'vla', [], {}])
def test_unknown_primitive_modes_are_not_opt_in(value):
    with pytest.raises(ValueError, match='primitives'):
        primitive_mode(value)


@pytest.mark.parametrize('field,value', [('max_chunks', 70), ('max_chunks', 40.0),
                                         ('action_steps_per_chunk', True), ('settle_patience', 5),
                                         ('model_manifest_sha256', 'A' * 64), ('model_manifest_sha256', 'a' * 63)])
def test_profile_refuses_changed_limits_and_invalid_manifest_identity(pinned_checkpoint, field, value):
    profile = dict(pinned_checkpoint.profile, **{field: value})
    with pytest.raises(ValueError):
        validate_profile(profile)


def test_profile_requires_exact_fields_and_overwrites_ambient_limits(pinned_checkpoint, monkeypatch):
    profile = pinned_checkpoint.profile
    for key in RLDX_LIMITS:
        monkeypatch.setenv('RLDX_' + key.upper(), '1')
    expected = {'RLDX_MAX_CHUNKS': '40', 'RLDX_ACTION_STEPS_PER_CHUNK': '8', 'RLDX_SETTLE_PATIENCE': '999'}
    assert apply_profile(profile) == expected
    assert {key: os.environ[key] for key in expected} == expected
    for malformed in (None, [], {**profile, 'extra': 1}, {key: val for key, val in profile.items() if key != 'max_chunks'}):
        with pytest.raises(ValueError):
            validate_profile(malformed)


def test_negotiation_is_backward_compatible_only_for_no_vla(pinned_checkpoint):
    assert negotiated_profile({}, 'no-vla') is None
    reply = dict(primitives='full', no_vla=False, vla_enabled=True, rldx_profile=pinned_checkpoint.profile)
    assert negotiated_profile(reply, 'full') == pinned_checkpoint.profile
    with pytest.raises(ValueError, match='unsolicited'):
        negotiated_profile(reply, 'no-vla')
    with pytest.raises(ValueError, match='agree'):
        negotiated_profile({}, 'full')


@dataclass
class _Cell:
    suite: str
    task: str
    seed: int
    max_episode_steps: int
    cuda_device: int


@pytest.fixture
def original_launch(tmp_path, monkeypatch):
    import pyrualean
    from pyrualean import hosts

    source = tmp_path / 'original-checkout'
    (source / 'src').mkdir(parents=True)
    play_file, host_file = source / 'src/play.py', source / 'src/rpent_robocasa.py'
    play_file.write_text('original play fixture')
    host_file.write_text('original host fixture')
    token = tmp_path / 'token'
    token.write_text('offline-only')
    token.chmod(0o600)
    gateway = tmp_path / 'gateway.json'
    gateway.write_text(json.dumps(dict(model='offline-model', base_url='http://127.0.0.1:1/v1',
                                      main_reasoning_effort='high', gateway_session_id='offline-session',
                                      token_file=str(token))))
    captured = {}
    outcome = dict(status='completed', environment_success=False, stateful_calls=1, generation={'errors': []})

    def play_episode(cell, directory, **options):
        captured.update(cell=cell, options=options, environment={key: os.environ.get(key)
                        for key in ('RLDX_MAX_CHUNKS', 'RLDX_ACTION_STEPS_PER_CHUNK', 'RLDX_SETTLE_PATIENCE')})
        directory.mkdir()
        result = {**outcome, 'host': {'primitive_set': options['primitives'], 'boot_options': options['boot_options']}}
        (directory / 'result.json').write_text(json.dumps(result))
        (directory / 'calls.jsonl').write_text('{}\n')
        return result

    monkeypatch.setattr(pyrualean, 'play', SimpleNamespace(__file__=str(play_file), play_episode=play_episode), raising=False)
    monkeypatch.setattr(hosts, 'rpent_robocasa', SimpleNamespace(__file__=str(host_file), Cell=_Cell), raising=False)
    commands = []
    def check_output(command, **kwargs):
        commands.append(command)
        if command[0] == 'git':
            return 'offline-revision\n'
        assert command[0] == 'nvidia-smi'
        return 'offline-gpu\n'
    monkeypatch.setattr(demo_baseline.subprocess, 'check_output', check_output)
    for key in RLDX_LIMITS:
        monkeypatch.setenv('RLDX_' + key.upper(), '1')
    args = SimpleNamespace(source=source, revision='offline-revision', gpu=0, gpu_uuid='offline-gpu',
                           gateway=gateway, model='offline-model', effort='high', out=tmp_path / 'take',
                           episode='original-offline', task='ScrubCuttingBoard', seed=2, max_steps=1200,
                           turns=40, budget_s=300, rpent=tmp_path / 'rpent', assets=tmp_path / 'assets',
                           request_timeout_s=30)
    return SimpleNamespace(args=args, captured=captured, outcome=outcome, commands=commands)


@pytest.mark.parametrize('full', [False, True])
@pytest.mark.parametrize('success', [False, True])
def test_original_baseline_pins_native_boot_without_rewriting_policy(original_launch, pinned_checkpoint, full, success, monkeypatch):
    launch, checkpoint = original_launch, pinned_checkpoint
    launch.outcome['environment_success'] = success
    monkeypatch.setenv('RLDX_MODEL_PATH', '/not-the-operator-selected-checkpoint')
    if full:
        launch.args.primitives = 'full'
        launch.args.vla_model_path, launch.args.vla_manifest = checkpoint.root, checkpoint.manifest
    assert demo_baseline.run(launch.args) == (0 if success else 2)
    options = launch.captured['options']
    assert options['arm'] == 'cells' and options['max_attempts'] == 1
    assert options['primitives'] == ('full' if full else 'no-vla')
    assert options['boot_options']['env_only'] is not full
    assert 'vla_enabled' not in options['boot_options']  # Frozen 20dbb21 boots VLA via env_only=False.
    header = json.loads((launch.args.out / 'launch.json').read_bytes())
    receipt = json.loads((launch.args.out / 'qualification.json').read_bytes())
    assert header['no_vla'] is not full and receipt['no_vla'] is not full
    assert receipt['qualified'] is success and receipt['environment_success'] is success
    if full:
        assert options['boot_options']['vla_model_path'] == str(checkpoint.root)
        expected_environment = {'RLDX_MAX_CHUNKS': '40', 'RLDX_ACTION_STEPS_PER_CHUNK': '8', 'RLDX_SETTLE_PATIENCE': '999'}
        assert launch.captured['environment'] == expected_environment
        for value in (header, receipt):
            assert value['rldx_profile'] == checkpoint.profile
            assert value['rldx_environment'] == expected_environment
            assert value['vla_model_path'] == str(checkpoint.root)
        assert receipt['launch_sha256'] == hashlib.sha256((launch.args.out / 'launch.json').read_bytes()).hexdigest()
    else:
        assert 'vla_enabled' not in options['boot_options'] and 'vla_model_path' not in options['boot_options']
        assert set(launch.captured['environment'].values()) == {'1'}
        for value in (header, receipt):
            assert 'rldx_profile' not in value and 'rldx_environment' not in value and 'launch_sha256' not in value


@pytest.mark.parametrize('failure', ['missing_opt_in', 'missing_manifest', 'size'])
def test_original_rejects_unpinned_full_mode_before_process_or_output(original_launch, pinned_checkpoint, failure):
    launch, checkpoint = original_launch, pinned_checkpoint
    launch.args.vla_model_path, launch.args.vla_manifest = checkpoint.root, checkpoint.manifest
    if failure != 'missing_opt_in':
        launch.args.primitives = 'full'
    if failure == 'missing_manifest':
        launch.args.vla_manifest = None
    elif failure == 'size':
        (checkpoint.root / 'model-00001-of-00001.safetensors').write_bytes(b'bad')
    with pytest.raises(ValueError):
        demo_baseline.run(launch.args)
    assert launch.commands == [] and launch.captured == {}
    assert not launch.args.out.exists()


@pytest.mark.parametrize('primitives', [None, 'no-vla', 'full'])
def test_baseline_cli_explicit_primitive_mode(tmp_path, monkeypatch, primitives):
    seen = []
    monkeypatch.setattr(demo_baseline, 'run', lambda args: seen.append(args) or 0)
    argv = []
    for name in ('source', 'gateway', 'out', 'rpent', 'assets'):
        argv.extend(['--' + name, str(tmp_path / name)])
    for name in ('revision', 'gpu-uuid', 'model', 'effort', 'episode', 'task'):
        argv.extend(['--' + name, 'offline'])
    for name in ('seed', 'gpu', 'turns', 'budget-s', 'max-steps', 'request-timeout-s'):
        argv.extend(['--' + name, '1'])
    if primitives is not None:
        argv.extend(['--primitives', primitives])
    assert demo_baseline.main(argv) == 0
    assert seen[0].primitives == (primitives or 'no-vla')
    assert seen[0].vla_model_path is None and seen[0].vla_manifest is None
