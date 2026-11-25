"""Build/test a fresh round-two release, stage it, and serve its loopback gateway.

Run with the checkout's development Python. `prepare` is offline as regards model
and simulator; uv may download the pinned interpreter/wheels. `serve` owns its
Bun child for its entire lifetime. Neither command starts a robot episode.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from round2_gate import HERE, PACKAGES, REPO, digest, private_json, source_digest
from stage_runtime import stage, write_json


def checked(argv, *, cwd, env, log):
    start = time.monotonic()
    with log.open('xb') as f:
        run = subprocess.run([str(a) for a in argv], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    result = dict(exit_code=run.returncode, elapsed_s=round(time.monotonic() - start, 3), log=str(log), sha256=digest(log))
    if run.returncode:
        raise RuntimeError(f'Command failed ({run.returncode}); see {log}')
    return result


def coordinator_check(coordinator, env, work):
    migration = REPO / 'integrations/dsh-sdk-coordinator'
    if digest(coordinator / 'reproduction/sdk_ptc_surface.py') != digest(migration / 'sdk_ptc_surface.py'):
        raise ValueError('Coordinator SDK PTC adapter differs from the audited source')
    checked(['patch', '--batch', '--dry-run', '--reverse', '-p1', '-i', migration / 'coordinator.patch'],
            cwd=coordinator, env=env, log=work / 'coordinator-patch.log')
    # Check the real manifest selected by the same function as prepare-sdk, not a fixture.
    code = '''from pathlib import Path
import hashlib,json,os
from reproduction import atomic_controller as controller
from pyrualean_coordinator import profiles
root=Path(os.environ['PYRUALEAN_COORDINATOR_ROOT']).resolve(strict=True)
if not all(Path(m.__file__).resolve().is_relative_to(root) for m in (controller,profiles)):
    raise ValueError('Imported a different coordinator')
files=profiles.source_manifest(root,provider='nv',sdk_snapshot=True)
controller.validate_sdk_snapshot_sources(files)
if files['pyrualean/sdk_ptc_surface.py'].resolve().parent != Path(os.environ['PYRUALEAN_SDK_PTC_SOURCE_ROOT'])/'src/pyrualean':
    raise ValueError('Coordinator selected a different robot source')
print(json.dumps({k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in sorted(files.items())},sort_keys=True))'''
    return checked([sys.executable, '-B', '-c', code], cwd=coordinator, env=env, log=work / 'coordinator-sources.json')


def prepare(args):
    out = args.out.resolve()
    coord = args.coordinator.resolve(strict=True)
    if out.is_relative_to(REPO) or out.is_relative_to(coord) or out.is_relative_to(Path('/tmp')):
        raise ValueError('Use a new sandbox-visible output outside both worktrees, e.g. /var/tmp/study-...')
    out.mkdir(mode=0o700, parents=True)
    env = dict(os.environ, PATH=str(args.node.resolve(strict=True).parent) + os.pathsep + os.environ['PATH'],
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join((str(REPO/'src'), str(coord))),
               PYRUALEAN_COORDINATOR_ROOT=str(coord), PYRUALEAN_SDK_PTC_SOURCE_ROOT=str(REPO))
    probe = source_digest()
    work, release = out / 'build', out / 'release'
    work.mkdir(); release.mkdir()
    results = {'coordinator': coordinator_check(coord, env, work)}
    for name in ('NOTICE', 'LICENSE'):
        shutil.copy2(REPO / name, work / name)
    for name in PACKAGES:
        src = REPO / 'packages' / name
        dst = work / 'packages' / name
        dst.mkdir(parents=True)
        for folder in ('src', 'tests'):
            shutil.copytree(src / folder, dst / folder)
        for item in ('README.md', 'NOTICE', 'LICENSE', 'tsconfig.json', 'package.json', 'cordis.patch.yml'):
            shutil.copy2(src / item, dst / item)
        (dst / 'node_modules').symlink_to((src / 'node_modules').resolve(strict=True), target_is_directory=True)
    def compile_one(name):
        pkg = work / 'packages' / name
        return checked([args.node, pkg/'node_modules/typescript/bin/tsc', '-p', 'tsconfig.json', '--pretty', 'false'],
                       cwd=pkg, env=env, log=work / (name + '.build.log'))
    # Cross-package integration tests run only after all lib directories exist.
    with ThreadPoolExecutor(max_workers=len(PACKAGES)) as pool:
        results['builds'] = dict(zip(PACKAGES, pool.map(compile_one, PACKAGES)))
    def test_one(name):
        pkg = work / 'packages' / name
        return checked([args.node, '--test', '--test-reporter=tap', *sorted((pkg/'tests').glob('*.test.mjs'))],
                       cwd=pkg, env=env, log=work / (name + '.tap'))
    failures = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {name: pool.submit(test_one, name) for name in PACKAGES}
        jobs['python'] = pool.submit(checked, [sys.executable, '-B', '-m', 'pytest', '-q'], cwd=REPO, env=env, log=work/'pytest.log')
        trace_tests = sorted(HERE.glob('*.test.mjs'))
        if trace_tests:
            jobs['observers'] = pool.submit(checked, [args.node, '--test', '--test-reporter=tap', *trace_tests],
                                             cwd=HERE, env=env, log=work/'observer-tests.tap')
        tests = sorted(f for f in (HERE/'model').glob('*.test.*') if f.suffix in ('.mjs','.ts','.js'))
        if tests:
            jobs['gateway'] = pool.submit(checked, [args.bun, 'test', *tests], cwd=HERE/'model', env=env, log=work/'gateway-tests.log')
        for name, job in jobs.items():
            try:
                results[name] = job.result()
            except Exception as exc:
                failures[name] = str(exc)
    if failures or probe != source_digest():
        write_json(out/'phase-a.json', dict(passed=False, results=results, failures=failures, source_changed=probe != source_digest()))
        raise RuntimeError(f'Phase A did not pass; see {out}/phase-a.json')
    for name in PACKAGES:
        src = work / 'packages' / name
        dest = release / 'packages' / name
        dest.mkdir(parents=True)
        shutil.copytree(src / 'lib', dest / 'lib')
        for item in ('package.json', 'cordis.patch.yml', 'LICENSE', 'NOTICE'):
            shutil.copy2(src / item, dest / item)
    manifest = release/'SHA256SUMS'
    with manifest.open('x') as f:
        for path in sorted((release/'packages').rglob('*')):
            if path.is_file():
                f.write(f'{digest(path)}  {path.relative_to(release).as_posix()}\n')
    stage(argparse.Namespace(release=release, release_manifest_sha256=digest(manifest), out=out/'runtime',
                             peer_packages=REPO/'packages', node=args.node, uv=args.uv, python_base=args.python_base))
    phase = dict(passed=True, source_sha256=probe, results=results, release_manifest_sha256=digest(manifest),
                 verification_sha256=digest(out/'runtime/verification.json'))
    write_json(out/'phase-a.json', phase)
    print(json.dumps({'phase_a':str(out/'phase-a.json'),'packages':str(out/'runtime/packages')}), flush=True)


def serve(args):
    root = args.root.resolve(strict=True)
    phase = private_json(root/'phase-a.json'); runtime=root/'runtime'
    if phase.get('passed') is not True or phase['source_sha256'] != source_digest() or digest(runtime/'verification.json') != phase['verification_sha256']:
        raise ValueError('Not the tested source and staged runtime')
    directory = root/'gateway'; directory.mkdir(mode=0o700)
    command = [str(args.bun), str(HERE/'model/gateway.ts'), str(directory)]
    if args.allow_chat_only:
        command.append('--allow-chat-only')
    # Route selection/probe is inside the native gateway; no upstream credential is read by this script.
    if args.probe_decisions:
        command.append('--probe-decisions')
    output = root/'episodes'; output.mkdir(mode=0o700)
    with (directory/'startup.log').open('xb') as log:
        proc = subprocess.Popen(command, cwd=HERE/'model', stdout=log, stderr=subprocess.STDOUT)
        def stop(*_):
            raise KeyboardInterrupt
        old = signal.signal(signal.SIGTERM, stop)
        try:
            ready = directory/'ready.json'; deadline=time.monotonic()+90
            while not ready.exists():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'Gateway not ready; see {directory}/startup.log')
                time.sleep(.1)
            info = private_json(ready)
            from urllib.parse import urlsplit
            location=urlsplit(info['base_url'])
            if location.scheme!='http' or location.hostname!='127.0.0.1' or not location.port or location.path!='/v1':
                raise ValueError('Gateway is not loopback-bound')
            health_url=f'http://127.0.0.1:{location.port}/healthz'
            with build_opener(ProxyHandler({})).open(health_url, timeout=5) as response:
                health=json.load(response)
            if health.get('ready') is not True or health.get('model') != info['model'] or health.get('decisions_url') != info.get('decisions_url'):
                raise ValueError('Gateway health/ready identity mismatch')
            write_json(root/'stage-b.json', dict(schema='pyrualean-round2-stage-b-v1', phase_a=phase, packages=str(runtime/'packages'),
                       verification_sha256=phase['verification_sha256'], release_manifest_sha256=phase['release_manifest_sha256'],
                       gateway_ready=str(ready), gateway_sha256=digest(ready), output_parent=str(output)))
            print(f'ROUND2_READY {root}/stage-b.json', flush=True)
            if proc.wait(): raise RuntimeError('Owned gateway exited abnormally')
        finally:
            signal.signal(signal.SIGTERM,old)
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='op',required=True)
    prep=sub.add_parser('prepare'); prep.add_argument('--out',type=Path,required=True); prep.add_argument('--coordinator',type=Path,required=True)
    prep.add_argument('--node',type=Path,required=True); prep.add_argument('--uv',type=Path,required=True); prep.add_argument('--python-base',type=Path)
    run=sub.add_parser('serve'); run.add_argument('--root',type=Path,required=True)
    run.add_argument('--allow-chat-only',action='store_true'); run.add_argument('--probe-decisions',action='store_true')
    for parser in (prep,run): parser.add_argument('--bun',type=Path,required=True)
    args=p.parse_args(); (prepare if args.op=='prepare' else serve)(args)


if __name__ == '__main__':
    main()
