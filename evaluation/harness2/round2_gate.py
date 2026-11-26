"""Provenance checks for round-two runs. Not a substitute for operator authorization."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PACKAGES = ('dsh-code-evolution', 'dsh-ptc-system1', 'dsh-pyrualean')
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def digest(path: Path) -> str:
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_files(repo: Path = REPO) -> list[Path]:
    """Allowlisted inputs shared by provenance hashing and direct-DAG transport."""
    files = {repo / 'pyproject.toml', repo / 'LICENSE', repo / 'NOTICE'}
    for package in PACKAGES:
        root = repo / 'packages' / package
        files.update(root / name for name in ('package.json', 'tsconfig.json', 'cordis.patch.yml'))
        files.update(root.glob('*lock.yaml'))
        for folder in ('src', 'tests'):
            files.update(f for f in (root / folder).rglob('*') if f.is_file())
    for folder in ('src/pyrualean', 'tests', 'integrations/dsh-sdk-coordinator',
                   'integrations/xpolicylab/PyRUA_Lean'):
        files.update(p for p in (repo / folder).rglob('*') if p.is_file() and
                     '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo'))
    for folder in (repo / 'evaluation/harness2', repo / 'evaluation/harness2/model'):
        files.update(p for p in folder.iterdir() if p.is_file() and
                     (p.suffix in ('.py', '.ts', '.mjs', '.yml', '.lock') or p.name in ('package.json', 'adjudication.md')))
    return sorted(files)


def source_digest(repo: Path = REPO) -> str:
    """Hash product, deployment, evaluation and test inputs, never node_modules or run directories."""
    h = hashlib.sha256()
    for p in source_files(repo):
        h.update(p.relative_to(repo).as_posix().encode() + b'\0' + bytes.fromhex(digest(p)))
    return h.hexdigest()


def private_json(path: Path) -> dict:
    s = path.lstat()
    if path.is_symlink() or not path.is_file() or s.st_uid != os.geteuid() or s.st_mode & 0o077:
        raise ValueError(f'Expected owner-private regular file: {path}')
    return json.loads(path.read_bytes())


def require_stage_b(authorization: Path, *, packages: Path, gateway_ready: Path, out: Path,
                    node: Path | None = None, model_patch: Path | None = None) -> dict:
    """Reject stale inputs before any provider request, simulator dispatch or output mkdir."""
    gate = private_json(Path(authorization))
    if gate.get('schema') != 'pyrualean-round2-stage-b-v1' or gate.get('phase_a', {}).get('passed') is not True:
        raise ValueError('Phase A has not passed')
    expected_sources = gate['phase_a']['source_sha256']
    if source_digest() != expected_sources:
        raise ValueError('Source tree differs from the tested release')
    if gate['phase_a'].get('release_manifest_sha256') != gate['release_manifest_sha256']:
        raise ValueError('Phase A and Stage B bind different release manifests')
    packages = Path(packages).resolve(strict=True)
    ready = Path(gateway_ready).resolve(strict=True)
    parent = Path(gate['output_parent']).resolve(strict=True)
    output = Path(out).resolve()
    if output == parent or not output.is_relative_to(parent) or output.exists():
        raise ValueError('Use a new output directory below the approved parent')
    if packages != Path(gate['packages']) or ready != Path(gate['gateway_ready']) or digest(ready) != gate['gateway_sha256']:
        raise ValueError('Different runtime or gateway than the bound release')
    root = packages.parent
    if node is not None and Path(node).resolve(strict=True) != root / 'bin/node':
        raise ValueError('Selected Node is not the tested staged binary')
    if model_patch is not None and Path(model_patch).resolve(strict=True) != HERE / 'model/cordis.patch.yml':
        raise ValueError('Selected model overlay is not the tested gateway overlay')
    if packages.name != 'packages' or digest(root / 'verification.json') != gate['verification_sha256']:
        raise ValueError('Runtime verification receipt differs')
    verify_runtime(root, gate['release_manifest_sha256'])
    if gate.get('deployment') == 'direct-dag':
        from dag_gateway import require_target_binding
        require_target_binding(gate, packages=packages, gateway_ready=ready)
    return gate


def verify_runtime(root: Path, release_manifest_sha256: str) -> dict:
    """Verify the locally staged receipt and every manifested product byte."""
    verification = private_json(root / 'verification.json')
    manifest = root / 'manifest.json'
    if (verification.get('schema') != 'pyrualean-harness2-staging-verification-v1'
            or verification.get('root') != str(root)
            or verification['release_manifest_sha256'] != release_manifest_sha256
            or digest(manifest) != verification['manifest_sha256']
            or digest(root / 'python/provenance.json') != verification['python_provenance_sha256']
            or (root / 'bin/node').resolve(strict=True) != root / 'bin/node'
            or digest(root / 'bin/node') != verification['node_sha256']):
        raise ValueError('Staged manifest, interpreter provenance or Node binary differs')
    inventory = private_json(manifest)
    if (inventory.get('schema') != 'native-atomic-deployment-v1'
            or inventory.get('source_release_manifest_sha256') != release_manifest_sha256):
        raise ValueError('Staged inventory binds a different release')
    seen = set()
    for entry in inventory['files']:
        rel = Path(entry['path'])
        if (len(rel.parts) < 3 or rel.parts[0] != 'packages' or rel.parts[1] not in PACKAGES or '..' in rel.parts
                or rel in seen or entry['type'] != 'file' or (root / rel).resolve(strict=True) != root / rel
                or digest(root / rel) != entry['sha256']):
            raise ValueError('Manifested package file changed or escaped its release')
        seen.add(rel)
    if {p.parts[1] for p in seen} != set(PACKAGES) or len(seen) != verification['verified_release_files']:
        raise ValueError('Incomplete staged package inventory')
    return verification
