"""Offline protocol tests, not controller Phase A or real target staging evidence."""
from __future__ import annotations

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

import pytest

import dag_gateway as dag
import round2_gate as gate


def private_parents(path):
    missing = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700)


def dump(path, value):
    private_parents(path.parent)
    path.write_text(json.dumps(value) + '\n')
    path.chmod(0o600)


def put(path, data):
    private_parents(path.parent)
    path.write_bytes(data)
    path.chmod(0o600)


def identity():
    return {'gateway_session_id': str(uuid4()), 'model': dag.MODEL, 'chat_transport': dict(dag.CHAT_POLICY),
            'decisions_model': dag.DECISIONS_MODEL, 'decisions_auth_provider': 'openai-sg',
            'decisions_model_verified': True, 'decisions_status': 'unprobed',
            'decisions_probe': {'status': 'not_requested'}}


@pytest.fixture
def gateway_server():
    state = SimpleNamespace(identity=identity(), capability='a' * 64, requests=[], unprotected=False,
                            redirect=False, session_header=None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.reply()

        def do_POST(self):
            self.reply()

        def reply(self):
            raw = self.rfile.read(int(self.headers.get('content-length', '0')))
            authorization = self.headers.get('authorization')
            state.requests.append((self.command, self.path, authorization, raw))
            authorized = authorization == 'Bearer ' + state.capability
            if self.path == '/healthz':
                status, body = 200, {'ready': True, **state.identity,
                                     'decisions_url': f'http://127.0.0.1:{state.controller_port}/v1/decisions'}
            elif not authorized and not state.unprotected:
                status, body = 401, {'error': {'code': 'unauthorized'}}
            elif state.redirect:
                self.send_response(307)
                self.send_header('location', 'http://example.invalid/v1/models')
                self.end_headers()
                return
            elif self.path == '/v1/models':
                status, body = 200, {'object': 'list', 'data': [
                    {'id': dag.MODEL, 'object': 'model', 'owned_by': 'openai-codex'},
                    {'id': dag.DECISIONS_MODEL, 'object': 'model', 'owned_by': 'openai'}]}
            else:
                status, body = 400, {'error': {'code': 'invalid_request'}}
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(payload)))
            self.send_header('x-pyrua-gateway-session', state.session_header or state.identity['gateway_session_id'])
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    state.controller_port = server.server_port
    state.url = f'http://127.0.0.1:{server.server_port}/v1'
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def deployment(monkeypatch, gateway_server):
    with TemporaryDirectory(prefix='dag-binding-unit-', dir='/var/tmp') as directory:
        root = Path(directory)
        study, source = root / 'study', root / 'source'
        study.mkdir(mode=0o700)
        source.mkdir(mode=0o700)
        here = source / 'evaluation/harness2'
        put(here / 'model/cordis.patch.yml', b'fixture-overlay\n')
        for module in (dag, gate):
            monkeypatch.setattr(module, 'REPO', source)
            monkeypatch.setattr(module, 'HERE', here)
            monkeypatch.setattr(module, 'source_digest', lambda: 'b' * 64)
        runtime = study / 'runtime'
        files = []
        for name in gate.PACKAGES:
            relative = f'packages/{name}/lib/index.js'
            data = f'export const name = {json.dumps(name)};\n'.encode()
            put(study / 'release' / relative, data)
            put(runtime / relative, data)
            files.append({'path': relative, 'type': 'file', 'sha256': hashlib.sha256(data).hexdigest()})
        put(study / 'release/SHA256SUMS', ''.join(f"{e['sha256']}  {e['path']}\n" for e in files).encode())
        release_hash = dag.digest(study / 'release/SHA256SUMS')
        put(runtime / 'bin/node', b'unit-test-node-bytes-not-an-executable')
        put(runtime / 'python/base/bin/python3', b'unit-test-python-bytes-not-an-executable')
        private_parents(runtime / 'python/libs/bin')
        (runtime / 'python/libs/bin/python3').symlink_to(runtime / 'python/base/bin/python3')
        observed = {'version': '3.10.21', 'implementation': 'CPython', 'prefix': str(runtime / 'python/libs'),
                    'base_prefix': str(runtime / 'python/base'), 'packages': dict(dag.DISTRIBUTIONS)}
        resolution = {'node': '24.10.0', 'deploymentRoot': str(runtime),
                      'pythonExecutable': str(runtime / 'python/libs/bin/python3'), 'peers': {}}
        dump(runtime / 'manifest.json', {'schema': 'native-atomic-deployment-v1',
                                        'source_release_manifest_sha256': release_hash, 'files': files})
        dump(runtime / 'python/provenance.json', {'schema': 'pyrualean-python-provenance-v1',
            'version': observed['version'], 'implementation': observed['implementation'],
            'base_prefix': observed['base_prefix'],
            'libs': {'prefix': observed['prefix'], 'distributions': observed['packages']}})
        verification = {'schema': 'pyrualean-harness2-staging-verification-v1', 'root': str(runtime),
                        'release_manifest_sha256': release_hash, 'verified_release_files': len(files),
                        'manifest_sha256': dag.digest(runtime / 'manifest.json'),
                        'python_provenance_sha256': dag.digest(runtime / 'python/provenance.json'),
                        'node_sha256': dag.digest(runtime / 'bin/node'), 'python': observed,
                        'actual_product_resolution': resolution, 'model_calls': 0, 'simulator_calls': 0}
        dump(runtime / 'verification.json', verification)
        # Deliberately different: controller and target staging receipts must not be conflated.
        phase = {'passed': True, 'source_sha256': 'b' * 64, 'release_manifest_sha256': release_hash,
                 'verification_sha256': 'c' * 64, 'results': {'unit_fixture': True}}
        dump(study / 'source-phase-a.json', phase)
        cap = root / 'capabilities/run.token'
        put(cap, gateway_server.capability.encode())
        ledger = study / 'controller-ledger/requests.jsonl'
        put(ledger, (json.dumps(dag._marker(gateway_server.identity['gateway_session_id'])) + '\n').encode())
        metadata = {'schema': dag.METADATA_SCHEMA, 'run_id': 'unit-run', 'controller_hostname': 'controller-test',
                    'controller_port': gateway_server.controller_port, 'gateway': deepcopy(gateway_server.identity),
                    'phase_a': {'source_sha256': phase['source_sha256'], 'release_manifest_sha256': release_hash,
                                'receipt_sha256': dag.digest(study / 'source-phase-a.json')},
                    'ledger': dag._ledger_snapshot(ledger, gateway_server.identity['gateway_session_id'])}
        metadata_path = root / 'controller-metadata.json'
        dump(metadata_path, metadata)
        probes = []

        def python_probe(binary):
            probes.append(('python', binary))
            return deepcopy(observed)

        def node_probe(argv, **kwargs):
            probes.append(('node', argv, kwargs))
            return SimpleNamespace(stdout=json.dumps(resolution))

        monkeypatch.setattr(dag, 'probe_python', python_probe)
        monkeypatch.setattr(dag.subprocess, 'run', node_probe)
        args = SimpleNamespace(study=study, metadata=metadata_path, run_id='unit-run', base_url=gateway_server.url,
                               capability_file=cap, ledger_mirror=ledger)
        yield SimpleNamespace(root=root, study=study, source=source, runtime=runtime, phase=phase,
                              metadata=metadata, verification=verification, args=args, probes=probes,
                              gateway=gateway_server)


@pytest.mark.parametrize('url', ['https://127.0.0.1:123/v1', 'http://localhost:123/v1',
    'http://[::1]:123/v1', 'http://127.0.0.2:123/v1', 'http://example.invalid:123/v1',
    'http://127.0.0.1/v1', 'http://127.0.0.1:0/v1', 'http://127.0.0.1:99999/v1',
    'http://u:p@127.0.0.1:123/v1', 'http://127.0.0.1:123/v1?x=1',
    'http://127.0.0.1:123/v1#x', 'http://127.0.0.1:123/v1/', ' http://127.0.0.1:123/v1'])
def test_rejects_remote_ambiguous_and_decorated_urls(url):
    with pytest.raises(ValueError, match='loopback'):
        dag._loopback(url)


def test_actual_forward_round_trip_proves_auth_and_instance_without_inference(gateway_server, monkeypatch):
    g = gateway_server
    # The controller's reported URL is not the target SSH listening port.
    g.controller_port = 12345 if g.controller_port != 12345 else 12346
    monkeypatch.setenv('http_proxy', 'http://example.invalid:99')
    monkeypatch.setenv('HTTP_PROXY', 'http://example.invalid:99')
    result = dag.verify_gateway(g.url, g.capability, g.identity, g.controller_port)
    assert result['authenticated_models_status'] == 200 and result['health_public_loopback'] is True
    assert result['gateway_session_id'] == g.identity['gateway_session_id']
    assert result['controller_port'] == g.controller_port
    assert result['model_calls'] == 0
    posts = [r for r in g.requests if r[0] == 'POST']
    assert len(posts) == 4 and all(r[3] == b'{}' and r[2] != 'Bearer ' + g.capability for r in posts)
    assert {r[1] for r in g.requests} == {'/v1/models', '/v1/chat/completions', '/v1/decisions', '/healthz'}


@pytest.mark.parametrize('change', ['unprotected', 'wrong-capability', 'session', 'provider', 'policy', 'redirect'])
def test_forward_rejects_unprotected_wrong_instance_and_inconsistent_native_policy(gateway_server, change):
    g = gateway_server
    expected = deepcopy(g.identity)
    capability = g.capability
    if change == 'unprotected':
        g.unprotected = True
    elif change == 'wrong-capability':
        capability = 'f' * 64
    elif change == 'session':
        g.session_header = str(uuid4())
    elif change == 'provider':
        g.identity['decisions_auth_provider'] = 'openai'
    elif change == 'policy':
        g.identity['chat_transport']['max_dispatches'] = 2
    else:
        g.redirect = True
    with pytest.raises(ValueError):
        dag.verify_gateway(g.url, capability, expected, g.controller_port)


def test_metadata_identity_projection_excludes_secrets_accounts_paths_and_diagnostics():
    raw = identity()
    raw.update(token='private-bearer', account='private-account', token_file='/private/controller/cap',
               directory='/private/controller', ledger='/private/controller/requests.jsonl',
               decisions_auth_candidates=[{'account': 'private-account'}], decisions_last_error={'raw': 'private'})
    raw['decisions_probe']['untrusted'] = 'private-provider-error'
    result = dag._identity(raw)
    assert 'private' not in json.dumps(result)
    assert set(result) == {'gateway_session_id', 'model', 'chat_transport', 'decisions_model',
                           'decisions_auth_provider', 'decisions_model_verified', 'decisions_status', 'decisions_probe'}
    raw['chat_transport']['max_dispatches'] = True
    with pytest.raises(ValueError):
        dag._identity(raw)


def test_export_is_allowlisted_run_scoped_and_never_prints_capability(deployment, capsys):
    d = deployment
    phase = dict(d.phase, verification_sha256=dag.digest(d.runtime / 'verification.json'))
    dump(d.study / 'phase-a.json', phase)
    directory = d.root / 'controller-gateway'
    put(directory / 'bearer.token', d.gateway.capability.encode())
    put(directory / 'requests.jsonl', d.args.ledger_mirror.read_bytes())
    ready = {**d.gateway.identity, 'base_url': d.gateway.url, 'decisions_url': d.gateway.url + '/decisions',
             'omp_version': '19.2.0', 'token_file': str(directory / 'bearer.token'),
             'ledger': str(directory / 'requests.jsonl'), 'account': 'not-exportable', 'pid': 123}
    dump(directory / 'ready.json', ready)
    args = SimpleNamespace(ready=directory / 'ready.json', phase_a=d.study / 'phase-a.json',
                           run_id='unit-export', out=d.root / 'safe-export.json')
    value = dag.export_metadata(args)
    serialized = args.out.read_text()
    assert value == json.loads(serialized) == json.loads((directory / 'dag-registration.json').read_text())
    assert d.gateway.capability not in serialized and str(d.root) not in serialized
    assert 'not-exportable' not in serialized and 'token_file' not in serialized and 'account' not in serialized
    assert capsys.readouterr().out == ''
    with pytest.raises(ValueError, match='already registered'):
        dag.export_metadata(SimpleNamespace(**{**vars(args), 'run_id': 'another-run', 'out': d.root / 'again.json'}))


def test_bind_preserves_controller_receipt_and_distinguishes_target_provenance(deployment):
    d = deployment
    source_bytes = (d.study / 'source-phase-a.json').read_bytes()
    result = dag.bind(d.args)
    ready = json.loads((d.study / 'gateway/ready.json').read_text())
    assert (d.study / 'source-phase-a.json').read_bytes() == source_bytes
    assert result['phase_a'] == d.phase
    assert result['verification_sha256'] != d.phase['verification_sha256']
    assert result['phase_a_location']['role'] == 'controller'
    assert result['target_runtime']['source_checkout'] == str(d.source)
    assert result['packages'] == str(d.runtime / 'packages')
    assert ready['ledger'] == str(d.args.ledger_mirror)
    assert ready['ledger_provenance']['authoritative_location'] == 'controller'
    assert ready['ledger_provenance']['kind'] == 'controller-session-mirror'
    assert ready['token_file'] == str(d.args.capability_file)
    assert ready['decisions_url'] == d.gateway.url + '/decisions'
    assert 'pid' not in ready and 'directory' not in ready
    assert d.probes[0] == ('python', d.runtime / 'python/libs/bin/python3')
    assert d.probes[1][1][0] == str(d.runtime / 'bin/node')
    assert d.probes[1][1][-1] == str(d.runtime)
    assert d.probes[1][2]['cwd'] == d.runtime
    for path in (d.study / 'stage-b.json', d.study / 'gateway/ready.json', d.study / 'gateway/controller-metadata.json'):
        assert path.stat().st_mode & 0o077 == 0
        assert d.gateway.capability not in path.read_text()
    assert gate.require_stage_b(d.study / 'stage-b.json', packages=d.runtime / 'packages',
        gateway_ready=d.study / 'gateway/ready.json', out=d.study / 'episodes/new',
        node=d.runtime / 'bin/node', model_patch=dag.HERE / 'model/cordis.patch.yml') == result
    with pytest.raises(ValueError, match='fresh'):
        dag.bind(d.args)


@pytest.mark.parametrize('change', ['wrong-run', 'source-receipt', 'source-hash', 'release-hash', 'ledger', 'same-controller', 'metadata-extra', 'cap-mode', 'cap-inside-study'])
def test_bind_rejects_unregistered_or_unprotected_inputs_without_receipts(deployment, change):
    d = deployment
    if change == 'wrong-run':
        d.args.run_id = 'another-run'
    elif change == 'source-receipt':
        dump(d.study / 'source-phase-a.json', dict(d.phase, passed=False))
    elif change in ('source-hash', 'release-hash'):
        key = 'source_sha256' if change == 'source-hash' else 'release_manifest_sha256'
        d.metadata['phase_a'][key] = 'e' * 64
        dump(d.args.metadata, d.metadata)
    elif change == 'ledger':
        put(d.args.ledger_mirror, (json.dumps(dag._marker(str(uuid4()))) + '\n').encode())
    elif change == 'same-controller':
        d.metadata['controller_hostname'] = dag.socket.gethostname()
        dump(d.args.metadata, d.metadata)
    elif change == 'metadata-extra':
        d.metadata['token_file'] = '/must-not-be-imported'
        dump(d.args.metadata, d.metadata)
    elif change == 'cap-mode':
        d.args.capability_file.chmod(0o644)
    else:
        cap = d.study / 'run.token'
        put(cap, d.args.capability_file.read_bytes())
        d.args.capability_file = cap
    with pytest.raises(ValueError):
        dag.bind(d.args)
    assert not (d.study / 'stage-b.json').exists()
    assert not (d.study / 'gateway').exists()
    assert not d.gateway.requests


@pytest.mark.parametrize('change', ['node', 'package', 'provenance', 'verification-root', 'manifest-release', 'release-bytes', 'extra-package-byte', 'actual-python', 'actual-node'])
def test_actual_target_runtime_rejects_transplanted_receipts_or_changed_bytes(deployment, monkeypatch, change):
    d = deployment
    if change == 'node':
        put(d.runtime / 'bin/node', b'changed-node')
    elif change == 'package':
        put(d.runtime / f'packages/{gate.PACKAGES[0]}/lib/index.js', b'changed-code')
    elif change == 'provenance':
        dump(d.runtime / 'python/provenance.json', {'schema': 'forged'})
    elif change == 'verification-root':
        dump(d.runtime / 'verification.json', dict(d.verification, root='/controller/runtime'))
    elif change == 'manifest-release':
        manifest = json.loads((d.runtime / 'manifest.json').read_text())
        manifest['source_release_manifest_sha256'] = 'd' * 64
        dump(d.runtime / 'manifest.json', manifest)
        dump(d.runtime / 'verification.json', dict(d.verification, manifest_sha256=dag.digest(d.runtime / 'manifest.json')))
    elif change == 'release-bytes':
        put(d.study / f'release/packages/{gate.PACKAGES[0]}/lib/index.js', b'not-the-tested-release')
    elif change == 'extra-package-byte':
        put(d.runtime / f'packages/{gate.PACKAGES[0]}/lib/extra.js', b'not-in-inventory')
    elif change == 'actual-python':
        monkeypatch.setattr(dag, 'probe_python', lambda _: {'version': '3.11.0'})
    else:
        monkeypatch.setattr(dag.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='{}'))
    with pytest.raises(ValueError):
        dag.bind(d.args)
    assert not (d.study / 'stage-b.json').exists()
    assert not d.gateway.requests


def test_gate_keeps_source_manifest_node_overlay_and_mirror_bound(deployment):
    d = deployment
    result = dag.bind(d.args)
    kwargs = dict(packages=d.runtime / 'packages', gateway_ready=d.study / 'gateway/ready.json',
                  out=d.study / 'episodes/new', node=d.runtime / 'bin/node', model_patch=dag.HERE / 'model/cordis.patch.yml')
    authorization = d.study / 'stage-b.json'
    other_node = d.root / 'other-node'
    put(other_node, (d.runtime / 'bin/node').read_bytes())
    with pytest.raises(ValueError, match='Selected Node'):
        gate.require_stage_b(authorization, **{**kwargs, 'node': other_node})
    other_patch = d.root / 'other.patch.yml'
    put(other_patch, (dag.HERE / 'model/cordis.patch.yml').read_bytes())
    with pytest.raises(ValueError, match='Selected model overlay'):
        gate.require_stage_b(authorization, **{**kwargs, 'model_patch': other_patch})
    dump(authorization, {**result, 'phase_a': dict(result['phase_a'], release_manifest_sha256='d' * 64)})
    with pytest.raises(ValueError, match='different release manifests'):
        gate.require_stage_b(authorization, **kwargs)
    dump(authorization, result)
    put(d.args.ledger_mirror, b'')
    with pytest.raises(ValueError, match='registered controller session prefix'):
        gate.require_stage_b(authorization, **kwargs)


@pytest.mark.parametrize('after_bind', [False, True])
@pytest.mark.parametrize('same_session', [False, True])
def test_mirror_rejects_concatenated_ledgers_at_bind_and_stage_b(deployment, after_bind, same_session):
    d = deployment
    if after_bind:
        dag.bind(d.args)
    session = d.gateway.identity['gateway_session_id'] if same_session else str(uuid4())
    appended = [dag._marker(session), {'type': 'request', 'id': 'foreign-request'},
                {'type': 'result', 'id': 'foreign-request', 'status': 'completed'}]
    put(d.args.ledger_mirror, d.args.ledger_mirror.read_bytes()
        + ''.join(json.dumps(row) + '\n' for row in appended).encode())
    with pytest.raises(ValueError, match='second gateway session marker'):
        if after_bind:
            gate.require_stage_b(d.study / 'stage-b.json', packages=d.runtime / 'packages',
                gateway_ready=d.study / 'gateway/ready.json', out=d.study / 'episodes/new')
        else:
            dag.bind(d.args)
    if not after_bind:
        assert not (d.study / 'stage-b.json').exists()
        assert not d.gateway.requests


def test_mirror_allows_ordinary_session_appends_at_bind_and_stage_b(deployment):
    d = deployment
    request = {'type': 'request', 'id': 'current-request', 'model': dag.MODEL}
    put(d.args.ledger_mirror, d.args.ledger_mirror.read_bytes() + (json.dumps(request) + '\n').encode())
    result = dag.bind(d.args)
    response = {'type': 'result', 'id': 'current-request', 'status': 'completed'}
    put(d.args.ledger_mirror, d.args.ledger_mirror.read_bytes() + (json.dumps(response) + '\n').encode())
    assert gate.require_stage_b(d.study / 'stage-b.json', packages=d.runtime / 'packages',
        gateway_ready=d.study / 'gateway/ready.json', out=d.study / 'episodes/new') == result


def test_startup_ledger_rejects_history_and_duplicate_session_markers(deployment):
    d = deployment
    path = d.args.ledger_mirror
    original = path.read_bytes()
    for extra in (dag._marker(d.gateway.identity['gateway_session_id']),
                  {'type': 'request', 'attribution': {'x-pyrua-role': 'previous-episode'}}):
        put(path, original + (json.dumps(extra) + '\n').encode())
        with pytest.raises(ValueError, match='unused dedicated'):
            dag._ledger_snapshot(path, d.gateway.identity['gateway_session_id'])


def test_capability_rejects_symlink_and_shared_hardlink(deployment):
    d = deployment
    link = d.args.capability_file.parent / 'linked.token'
    link.symlink_to(d.args.capability_file)
    with pytest.raises(ValueError, match='without symlinks'):
        dag._capability(link)
    link.unlink()
    os.link(d.args.capability_file, link)
    with pytest.raises(ValueError, match='unique run-scoped'):
        dag._capability(d.args.capability_file)
