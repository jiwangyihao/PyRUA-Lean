#!/usr/bin/env python3
"""Register a controller gateway and bind its SSH-forwarded route on DAG.

Only metadata leaves the controller through ``export``. The operator provisions
one run-scoped capability separately over SSH stdin and mirrors that gateway's
ledger. ``bind`` never contacts a provider or performs a model inference. It
requires a real target stage_runtime.py result, not a relocated controller one.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import subprocess
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import UUID

from round2_gate import HERE, PACKAGES, REPO, digest, private_json, source_digest, verify_runtime
from stage_runtime import DISTRIBUTIONS, NODE_PROBE, probe_python

MODEL = 'openai-codex/gpt-6-astra'
DECISIONS_MODEL = 'openai/gpt-6-luna-decisions'
CHAT_POLICY = {'schema': 'pyrualean-chat-transport-v1', 'protocol': 'sse',
               'max_dispatches': 1, 'retry_policy': 'block_before_dispatch'}
METADATA_SCHEMA = 'pyrualean-dag-gateway-registration-v1'
MARKER_SCHEMA = 'pyrualean-gateway-session-v1'
MAX_METADATA_BYTES = 64 * 1024
MAX_STARTUP_LEDGER_BYTES = 1024 * 1024


def _absolute(path: Path, *, exists: bool = True) -> Path:
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=exists) != path:
        raise ValueError('Use canonical absolute paths without symlinks')
    return path


def _private_dir(path: Path) -> Path:
    path = _absolute(path)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError('Expected an owner-private directory')
    return path


def _private_file(path: Path) -> Path:
    path = _absolute(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError('Expected an owner-private regular file')
    _private_dir(path.parent)
    return path


def _json(path: Path) -> dict:
    path = _private_file(path)
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError('Metadata exceeds its size bound')
    value = private_json(path)
    if not isinstance(value, dict):
        raise ValueError('Expected a metadata object')
    return value


def _write_json(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', value):
        raise ValueError('Invalid run identifier')
    return value


def _sha(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('Invalid SHA-256 binding')
    return value


def _loopback(base_url: str) -> int:
    try:
        location = urlsplit(base_url)
        port = location.port
    except (TypeError, ValueError):
        raise ValueError('Expected an explicit HTTP IPv4 loopback /v1 URL') from None
    if (not port or location.scheme != 'http' or location.hostname != '127.0.0.1'
            or base_url != f'http://127.0.0.1:{port}/v1'):
        raise ValueError('Expected an explicit HTTP IPv4 loopback /v1 URL')
    return port


def _capability(path: Path) -> str:
    path = _private_file(path)
    if path.stat().st_nlink != 1 or path.stat().st_size not in (64, 65):
        raise ValueError('Expected a unique run-scoped capability file')
    value = path.read_text(encoding='ascii')
    if not re.fullmatch(r'[0-9a-f]{64}\n?', value):
        raise ValueError('Invalid local gateway capability format')
    return value.rstrip('\n')


def _identity(info: dict) -> dict:
    """Explicit allowlist: never propagate native diagnostic/account fields."""
    if not isinstance(info, dict):
        raise ValueError('Invalid gateway identity')
    session = info.get('gateway_session_id')
    try:
        parsed = UUID(session) if isinstance(session, str) else None
    except ValueError:
        parsed = None
    provider = info.get('decisions_auth_provider')
    probe = info.get('decisions_probe')
    policy = info.get('chat_transport')
    if (parsed is None or parsed.version != 4 or str(parsed) != session
            or info.get('model') != MODEL or info.get('decisions_model') != DECISIONS_MODEL
            or not isinstance(provider, str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', provider)
            or info.get('decisions_model_verified') is not True
            or info.get('decisions_status') not in ('unprobed', 'available')
            or not isinstance(probe, dict) or probe.get('status') not in ('not_requested', 'passed')
            or policy != CHAT_POLICY or type(policy.get('max_dispatches')) is not int):
        raise ValueError('Gateway lacks the exact native model, Decisions provider or single-dispatch policy')
    if probe['status'] == 'passed' and info['decisions_status'] != 'available':
        raise ValueError('Inconsistent Decisions probe state')
    return {'gateway_session_id': session, 'model': MODEL, 'chat_transport': dict(CHAT_POLICY),
            'decisions_model': DECISIONS_MODEL, 'decisions_auth_provider': provider,
            'decisions_model_verified': True, 'decisions_status': info['decisions_status'],
            'decisions_probe': {'status': probe['status']}}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Gateway redirects are forbidden')


def _request(opener, url: str, capability: str | None, method: str = 'GET') -> tuple[int, dict, dict]:
    headers = {'accept': 'application/json'}
    if capability is not None:
        headers['authorization'] = 'Bearer ' + capability
    data = None if method == 'GET' else b'{}'
    if data is not None:
        headers['content-type'] = 'application/json'
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(request, timeout=10) as response:
            if response.status != 200:
                return response.status, {}, {}
            raw = response.read(MAX_METADATA_BYTES + 1)
            if len(raw) > MAX_METADATA_BYTES:
                raise ValueError('Gateway metadata exceeds its size bound')
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError('Invalid gateway metadata response')
            return response.status, value, dict(response.headers.items())
    except HTTPError as error:
        status = error.code
        error.close()
        return status, {}, {}
    except (URLError, OSError):
        raise ValueError('Forwarded loopback gateway is unreachable') from None


def verify_gateway(base_url: str, capability: str, expected: dict, controller_port: int) -> dict:
    """No inference: authenticated catalog/health plus negative route guards."""
    _loopback(base_url)
    expected = _identity(expected)
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    for path, method in (('/models', 'GET'), ('/chat/completions', 'POST'), ('/decisions', 'POST')):
        for unauthorized in (None, secrets.token_hex(32)):
            status, _, _ = _request(opener, base_url + path, unauthorized, method)
            if status != 401:
                raise ValueError('Model route is not protected by the local capability')
    status, catalog, headers = _request(opener, base_url + '/models', capability)
    models = catalog.get('data')
    session_header = next((v for k, v in headers.items() if k.lower() == 'x-pyrua-gateway-session'), None)
    if (status != 200 or session_header != expected['gateway_session_id']
            or not isinstance(models, list) or len(models) != 2
            or any(not isinstance(row, dict) for row in models)
            or {row.get('id') for row in models} != {MODEL, DECISIONS_MODEL}):
        raise ValueError('Authenticated native model catalog or gateway session differs')
    status, health, _ = _request(opener, base_url[:-3] + '/healthz', capability)
    if (status != 200 or health.get('ready') is not True or _identity(health) != expected
            or health.get('decisions_url') != f'http://127.0.0.1:{controller_port}/v1/decisions'):
        raise ValueError('Forwarded health and registered gateway identity differ')
    return {'kind': 'ssh-loopback-forward', 'gateway_location': 'controller',
            'base_url': base_url, 'controller_port': controller_port,
            'gateway_session_id': expected['gateway_session_id'], 'authenticated_models_status': 200,
            'missing_and_invalid_capability_status': 401, 'health_public_loopback': True,
            'model_calls': 0}


def _marker(session: str) -> dict:
    return {'type': 'gateway-session', 'schema': MARKER_SCHEMA, 'gateway_session_id': session}


def _ledger_snapshot(path: Path, session: str) -> dict:
    path = _private_file(path)
    if not 0 < path.stat().st_size <= MAX_STARTUP_LEDGER_BYTES:
        raise ValueError('Expected a fresh dedicated gateway ledger')
    raw = path.read_bytes()
    if not raw.endswith(b'\n'):
        raise ValueError('Controller ledger has an incomplete record')
    rows = [json.loads(line) for line in raw.splitlines()]
    if (rows[0] != _marker(session) or any(not isinstance(row, dict) for row in rows)
            or sum(row.get('type') == 'gateway-session' for row in rows) != 1
            or any(row.get('type') == 'request' and
                   row.get('attribution', {}).get('x-pyrua-role') != 'decisions-probe' for row in rows)):
        raise ValueError('Ledger is not the unused dedicated controller session')
    return {'prefix_bytes': len(raw), 'prefix_sha256': hashlib.sha256(raw).hexdigest()}


def _verify_mirror(path: Path, metadata: dict) -> None:
    path = _private_file(path)
    snapshot = metadata['ledger']
    with path.open('rb') as stream:
        raw = stream.read(snapshot['prefix_bytes'])
        if (len(raw) != snapshot['prefix_bytes'] or not raw.endswith(b'\n')
                or hashlib.sha256(raw).hexdigest() != snapshot['prefix_sha256']
                or json.loads(raw.splitlines()[0]) != _marker(metadata['gateway']['gateway_session_id'])):
            raise ValueError('Ledger mirror does not contain the registered controller session prefix')
        # A genuine prefix cannot authorize a concatenated ledger from another
        # gateway. Ordinary request/result appends remain valid as it is mirrored.
        for line in stream:
            if not line.endswith(b'\n'):
                raise ValueError('Ledger mirror contains an incomplete appended record')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Ledger mirror contains an invalid appended record')
            if row.get('type') == 'gateway-session':
                raise ValueError('Ledger mirror contains a second gateway session marker')


def _phase(path: Path) -> dict:
    phase = _json(path)
    if phase.get('passed') is not True:
        raise ValueError('Controller Phase A has not passed')
    for field in ('source_sha256', 'release_manifest_sha256', 'verification_sha256'):
        _sha(phase.get(field))
    return phase


def _metadata(value: dict, run_id: str) -> dict:
    expected_keys = {'schema', 'run_id', 'controller_hostname', 'controller_port', 'gateway', 'phase_a', 'ledger'}
    if (set(value) != expected_keys or value['schema'] != METADATA_SCHEMA
            or value['run_id'] != _identifier(run_id)
            or not isinstance(value['controller_hostname'], str)
            or not re.fullmatch(r'[A-Za-z0-9_.-]{1,253}', value['controller_hostname'])
            or type(value['controller_port']) is not int or not 1 <= value['controller_port'] <= 65535
            or value['gateway'] != _identity(value['gateway'])):
        raise ValueError('Invalid or inconsistent controller registration metadata')
    if (not isinstance(value['phase_a'], dict)
            or set(value['phase_a']) != {'source_sha256', 'release_manifest_sha256', 'receipt_sha256'}):
        raise ValueError('Invalid Phase A registration binding')
    for value_hash in value['phase_a'].values():
        _sha(value_hash)
    ledger = value['ledger']
    if (not isinstance(ledger, dict) or set(ledger) != {'prefix_bytes', 'prefix_sha256'}
            or type(ledger['prefix_bytes']) is not int or not 0 < ledger['prefix_bytes'] <= MAX_STARTUP_LEDGER_BYTES):
        raise ValueError('Invalid registered ledger prefix')
    _sha(ledger['prefix_sha256'])
    return value


def export_metadata(args) -> dict:
    """Controller only: register one unused gateway without exporting secrets."""
    run_id = _identifier(args.run_id)
    ready_path = _private_file(args.ready)
    ready = _json(ready_path)
    phase_path = _private_file(args.phase_a)
    phase = _phase(phase_path)
    if phase['source_sha256'] != source_digest():
        raise ValueError('Controller source differs from the Phase A tested source')
    runtime = phase_path.parent / 'runtime'
    verify_runtime(runtime, phase['release_manifest_sha256'])
    if (digest(runtime / 'verification.json') != phase['verification_sha256']
            or digest(phase_path.parent / 'release/SHA256SUMS') != phase['release_manifest_sha256']):
        raise ValueError('Controller Phase A release or runtime differs')
    identity = _identity(ready)
    port = _loopback(ready.get('base_url'))
    if (ready.get('decisions_url') != ready['base_url'] + '/decisions'
            or ready.get('omp_version') != '19.2.0'
            or ready.get('token_file') != str(ready_path.parent / 'bearer.token')
            or ready.get('ledger') != str(ready_path.parent / 'requests.jsonl')):
        raise ValueError('Controller gateway has inconsistent native/local bindings')
    registration = ready_path.parent / 'dag-registration.json'
    if registration.exists() or registration.is_symlink():
        raise ValueError('Controller gateway is already registered to a run')
    destination = _absolute(args.out, exists=False)
    _private_dir(destination.parent)
    if destination.exists() or destination == registration:
        raise ValueError('Use a new metadata export file')
    verify_gateway(ready['base_url'], _capability(Path(ready['token_file'])), identity, port)
    metadata = _metadata({'schema': METADATA_SCHEMA, 'run_id': run_id,
                          'controller_hostname': socket.gethostname(), 'controller_port': port,
                          'gateway': identity, 'phase_a': {
                              'source_sha256': phase['source_sha256'],
                              'release_manifest_sha256': phase['release_manifest_sha256'],
                              'receipt_sha256': digest(phase_path)},
                          'ledger': _ledger_snapshot(Path(ready['ledger']), identity['gateway_session_id'])}, run_id)
    _write_json(registration, metadata)
    _write_json(destination, metadata)
    return metadata


def _release_inventory(release: Path, expected_sha256: str) -> dict[str, str]:
    if digest(release / 'SHA256SUMS') != expected_sha256:
        raise ValueError('Target release checksum manifest differs from controller Phase A')
    files = {}
    for line in (release / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected, name = line.split(maxsplit=1)
        rel = Path(name)
        if (rel.is_absolute() or '..' in rel.parts or len(rel.parts) < 3
                or rel.parts[0] != 'packages' or rel.parts[1] not in PACKAGES
                or rel.as_posix() != name or name in files):
            raise ValueError('Invalid or duplicate target release entry')
        _sha(expected)
        path = release / rel
        if path.resolve(strict=True) != path or not path.is_file() or digest(path) != expected:
            raise ValueError('Target release bytes differ from tested release')
        files[name] = expected
    if {Path(name).parts[1] for name in files} != set(PACKAGES):
        raise ValueError('Incomplete target release')
    return files


def validate_target_runtime(study: Path, release_sha256: str) -> dict:
    """Read the real staged bytes and rerun its isolated product-resolution probes."""
    root = study / 'runtime'
    _private_dir(root)
    verification = verify_runtime(root, release_sha256)
    files = _release_inventory(study / 'release', release_sha256)
    manifest = private_json(root / 'manifest.json')
    if {entry['path']: entry['sha256'] for entry in manifest['files']} != files:
        raise ValueError('Staged inventory differs from the exact controller release')
    for package in PACKAGES:
        for directory, children, names in os.walk(root / 'packages' / package, followlinks=False):
            directory = Path(directory)
            if directory == root / 'packages' / package and 'node_modules' in children:
                children.remove('node_modules')
            if any((directory / name).is_symlink() for name in children):
                raise ValueError('Unmanifested package directory link')
            if any((directory / name).relative_to(root).as_posix() not in files for name in names):
                raise ValueError('Unmanifested staged package bytes')
    provenance = _json(root / 'python/provenance.json')
    observed = verification['python']
    if (verification.get('model_calls') != 0 or verification.get('simulator_calls') != 0
            or provenance.get('schema') != 'pyrualean-python-provenance-v1'
            or observed.get('version') != '3.10.21' or observed.get('implementation') != 'CPython'
            or observed.get('prefix') != str(root / 'python/libs')
            or observed.get('base_prefix') != str(root / 'python/base')
            or provenance.get('version') != observed['version']
            or provenance.get('implementation') != observed['implementation']
            or provenance.get('base_prefix') != observed['base_prefix']
            or provenance.get('libs') != {'prefix': observed['prefix'], 'distributions': observed['packages']}
            or any(observed['packages'].get(name) != version for name, version in DISTRIBUTIONS.items())):
        raise ValueError('Target Python provenance does not satisfy the staged contract')
    python = root / 'python/libs/bin/python3'
    if not python.resolve(strict=True).is_relative_to(root / 'python/base'):
        raise ValueError('Target Python escapes the staged standalone base')
    if probe_python(python) != observed:
        raise ValueError('Actual target Python differs from the staging verification')
    result = subprocess.run([str(root / 'bin/node'), '--input-type=module', '--eval', NODE_PROBE, str(root)],
                            check=True, capture_output=True, text=True, cwd=root,
                            env={'PATH': os.defpath, 'HOME': str(root / 'home')}, timeout=60)
    resolution = json.loads(result.stdout)
    if (resolution != verification['actual_product_resolution'] or resolution['deploymentRoot'] != str(root)
            or resolution['pythonExecutable'] != str(python)):
        raise ValueError('Actual target Node/peer/product resolution differs from staging')
    return {'hostname': socket.gethostname(), 'root': str(root), 'source_checkout': str(REPO),
            'verification_sha256': digest(root / 'verification.json'),
            'python_executable_sha256': digest(python), 'node_sha256': verification['node_sha256'],
            'model_patch': str(HERE / 'model/cordis.patch.yml'),
            'model_patch_sha256': digest(HERE / 'model/cordis.patch.yml')}


def _study(path: Path) -> Path:
    study = _private_dir(path)
    if study.is_relative_to(Path('/tmp')) or study.is_relative_to(REPO) or REPO.is_relative_to(study):
        raise ValueError('Study must be outside /tmp and separate from the actual source checkout')
    return study


def _target_paths(study: Path, capability: Path, ledger: Path) -> None:
    _private_file(capability)
    _private_file(ledger)
    if capability.is_relative_to(study) or capability.is_relative_to(REPO):
        raise ValueError('Provision the capability outside the study/source artifacts')
    if not ledger.is_relative_to(study) or ledger.is_relative_to(study / 'gateway'):
        raise ValueError('Mirror the dedicated controller ledger inside the study, outside gateway/')


def _target_ready(metadata: dict, base_url: str, capability: Path, ledger: Path, metadata_sha256: str) -> dict:
    return {'schema': 'pyrualean-dag-gateway-ready-v1', 'run_id': metadata['run_id'], **metadata['gateway'],
            'base_url': base_url, 'decisions_url': base_url + '/decisions', 'token_file': str(capability),
            'gateway_location': 'controller', 'ledger': str(ledger),
            'controller_metadata_sha256': metadata_sha256,
            'ledger_provenance': {'kind': 'controller-session-mirror', 'replication': 'operator-ssh',
                                  'authoritative_location': 'controller',
                                  'gateway_session_id': metadata['gateway']['gateway_session_id'], **metadata['ledger']}}


def _validate_source_phase(study: Path, metadata: dict) -> dict:
    path = study / 'source-phase-a.json'
    phase = _phase(path)
    if (digest(path) != metadata['phase_a']['receipt_sha256']
            or any(phase[key] != metadata['phase_a'][key] for key in ('source_sha256', 'release_manifest_sha256'))
            or source_digest() != phase['source_sha256']):
        raise ValueError('Unaltered controller Phase A receipt, release or source digest differs')
    return phase


def bind(args) -> dict:
    study = _study(args.study)
    metadata = _metadata(_json(args.metadata), args.run_id)
    if metadata['controller_hostname'] == socket.gethostname():
        raise ValueError('Direct-DAG binding must run on the target, not the Phase A controller')
    base_url = args.base_url
    _loopback(base_url)
    _target_paths(study, args.capability_file, args.ledger_mirror)
    capability = _capability(args.capability_file)
    phase = _validate_source_phase(study, metadata)
    for path in (study / 'gateway', study / 'stage-b.json', study / 'episodes'):
        if path.exists() or path.is_symlink():
            raise ValueError('Target gateway binding and episode output must be fresh')
    runtime = validate_target_runtime(study, phase['release_manifest_sha256'])
    _verify_mirror(args.ledger_mirror, metadata)
    transport = verify_gateway(base_url, capability, metadata['gateway'], metadata['controller_port'])
    metadata_sha256 = digest(args.metadata)
    ready = _target_ready(metadata, base_url, args.capability_file, args.ledger_mirror, metadata_sha256)
    directory = study / 'gateway'
    directory.mkdir(mode=0o700)
    # Copy only the validated allowlisted registration; never copy a controller ready.json.
    with (directory / 'controller-metadata.json').open('xb') as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(args.metadata.read_bytes())
    if (digest(directory / 'controller-metadata.json') != metadata_sha256
            or _json(directory / 'controller-metadata.json') != metadata):
        raise ValueError('Controller registration changed while binding')
    _write_json(directory / 'ready.json', ready)
    (study / 'episodes').mkdir(mode=0o700)
    gate = {'schema': 'pyrualean-round2-stage-b-v1', 'deployment': 'direct-dag', 'run_id': metadata['run_id'],
            'bound_at': datetime.now(timezone.utc).isoformat(), 'phase_a': phase,
            'phase_a_location': {'role': 'controller', 'hostname': metadata['controller_hostname'],
                                 'receipt': str(study / 'source-phase-a.json'),
                                 'receipt_sha256': metadata['phase_a']['receipt_sha256']},
            'packages': str(study / 'runtime/packages'), 'verification_sha256': runtime['verification_sha256'],
            'release_manifest_sha256': phase['release_manifest_sha256'],
            'gateway_ready': str(directory / 'ready.json'), 'gateway_sha256': digest(directory / 'ready.json'),
            'output_parent': str(study / 'episodes'), 'target_runtime': runtime, 'transport': transport,
            'controller_gateway_metadata': str(directory / 'controller-metadata.json'),
            'controller_gateway_metadata_sha256': metadata_sha256}
    _write_json(study / 'stage-b.json', gate)
    return gate


def require_target_binding(gate: dict, *, packages: Path, gateway_ready: Path) -> None:
    """Additional offline checks on every direct-DAG Stage-B consumer."""
    study = _study(packages.parent.parent)
    metadata_path = study / 'gateway/controller-metadata.json'
    if (gate['controller_gateway_metadata'] != str(metadata_path)
            or digest(metadata_path) != gate['controller_gateway_metadata_sha256']):
        raise ValueError('Controller registration changed after target binding')
    metadata = _metadata(_json(metadata_path), gate['run_id'])
    if metadata['controller_hostname'] == socket.gethostname():
        raise ValueError('Direct-DAG authorization is not portable to the controller')
    phase = _validate_source_phase(study, metadata)
    if (gate['phase_a'] != phase or gate['phase_a_location'] != {
            'role': 'controller', 'hostname': metadata['controller_hostname'],
            'receipt': str(study / 'source-phase-a.json'), 'receipt_sha256': metadata['phase_a']['receipt_sha256']}):
        raise ValueError('Phase A controller/target provenance differs')
    ready = _json(gateway_ready)
    capability, ledger = Path(ready['token_file']), Path(ready['ledger'])
    _target_paths(study, capability, ledger)
    _capability(capability)
    _loopback(ready['base_url'])
    if (gateway_ready != study / 'gateway/ready.json'
            or gate['output_parent'] != str(study / 'episodes')
            or ready != _target_ready(metadata, ready['base_url'], capability, ledger, digest(metadata_path))):
        raise ValueError('Target gateway, capability or controller ledger mirror binding differs')
    _verify_mirror(ledger, metadata)
    target = gate['target_runtime']
    root = study / 'runtime'
    if target != {'hostname': socket.gethostname(), 'root': str(root), 'source_checkout': str(REPO),
                  'verification_sha256': digest(root / 'verification.json'),
                  'python_executable_sha256': digest(root / 'python/libs/bin/python3'),
                  'node_sha256': digest(root / 'bin/node'), 'model_patch': str(HERE / 'model/cordis.patch.yml'),
                  'model_patch_sha256': digest(HERE / 'model/cordis.patch.yml')}:
        raise ValueError('Target host, interpreter, Node, source checkout or model overlay differs')
    if gate['transport'] != {'kind': 'ssh-loopback-forward', 'gateway_location': 'controller',
                             'base_url': ready['base_url'], 'controller_port': metadata['controller_port'],
                             'gateway_session_id': metadata['gateway']['gateway_session_id'],
                             'authenticated_models_status': 200, 'missing_and_invalid_capability_status': 401,
                             'health_public_loopback': True, 'model_calls': 0}:
        raise ValueError('Target transport provenance differs')
    _release_inventory(study / 'release', phase['release_manifest_sha256'])


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    export = sub.add_parser('export', help='Controller: export allowlisted run registration, never a capability')
    export.add_argument('--ready', type=Path, required=True)
    export.add_argument('--phase-a', type=Path, required=True)
    export.add_argument('--run-id', required=True)
    export.add_argument('--out', type=Path, required=True)
    target = sub.add_parser('bind', help='DAG: verify the actual loopback forward and fresh target staging')
    target.add_argument('--study', type=Path, required=True)
    target.add_argument('--metadata', type=Path, required=True)
    target.add_argument('--run-id', required=True)
    target.add_argument('--base-url', required=True)
    target.add_argument('--capability-file', type=Path, required=True)
    target.add_argument('--ledger-mirror', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = export_metadata(args) if args.operation == 'export' else bind(args)
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        # No raw network, provider, subprocess output, capability or paths in CLI diagnostics.
        parser.exit(1, 'DAG gateway registration/binding rejected; inspect the private inputs and local forward.\n')
    print(json.dumps({'operation': args.operation, 'run_id': result['run_id'], 'verified': True}))


if __name__ == '__main__':
    main()
