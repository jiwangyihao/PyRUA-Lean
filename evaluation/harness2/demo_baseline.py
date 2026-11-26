"""Run the original PyRUA-Lean cells arm for an explicitly selected demo qualification.

The transport records the node's wall and monotonic clocks. A rejected request
ends the take before the original runtime's 429 retry loop; it is not a robot
failure. The policy, prompt, tool implementation and success predicate are the
ones imported from the explicitly selected original checkout.
Default no-vla RoboCasa behavior is unchanged. Full RoboCasa binds the historical
RLDX limits; explicit LIBERO binds Pi0.5/SAM3 from its integrity manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from rldx_policy import apply_profile, pinned_model, primitive_mode


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


class StopTake(BaseException):
    """Let play_episode run its finally block without retrying an unserved take."""


def run(args):
    robot = getattr(args, 'robot', 'robocasa')
    if robot not in ('robocasa', 'libero'):
        raise ValueError('Unsupported recording robot')
    primitives = primitive_mode(getattr(args, 'primitives', 'no-vla'))
    suite = getattr(args, 'suite', None)
    task = args.task
    policy_environment = None
    if robot == 'libero':
        from libero_policy import pinned_libero

        if primitives != 'full' or getattr(args, 'vla_model_path', None) is not None:
            raise ValueError('LIBERO recording requires full primitives and manifest-selected Pi0.5/SAM3')
        if not isinstance(suite, str) or not suite.strip():
            raise ValueError('LIBERO recording requires an explicit suite')
        if isinstance(task, bool) or not isinstance(task, (int, str)):
            raise ValueError('LIBERO task must be an integer')
        task = int(task)
        if task < 0:
            raise ValueError('LIBERO task must be nonnegative')
        profile, policy_environment = pinned_libero(getattr(args, 'vla_manifest', None))
        os.environ.update(policy_environment)
    else:
        suite = suite or 'target'
        if getattr(args, 'assets', None) is None:
            raise ValueError('RoboCasa recording requires an assets directory')
        model_path, profile = pinned_model(primitives, getattr(args, 'vla_model_path', None),
                                           getattr(args, 'vla_manifest', None))
        rldx_environment = apply_profile(profile) if profile is not None else None
    import httpx
    from pyrualean import play
    if robot == 'libero':
        from pyrualean.hosts import rpent_libero as host
    else:
        from pyrualean.hosts import rpent_robocasa as host

    source = args.source.resolve(strict=True)
    if any(not Path(m.__file__).resolve().is_relative_to(source / 'src') for m in (play, host)):
        raise ValueError('Not running the requested original checkout')
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != args.revision:
        raise ValueError('Original revision differs from plan')
    gpu_uuid = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid',
                                        '--format=csv,noheader'], text=True).strip()
    if gpu_uuid != args.gpu_uuid:
        raise ValueError('Wrong GPU')
    ready = json.loads(args.gateway.read_bytes())
    model = ready['model']
    effort = ready.get('main_reasoning_effort', args.effort)
    url = urlsplit(ready['base_url'])
    if (url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port or url.path != '/v1'
            or url.query or url.fragment or url.username or url.password or model != args.model):
        raise ValueError('Wrong gateway or model')
    if effort != args.effort:
        raise ValueError('Wrong gateway reasoning effort')
    key = Path(ready['token_file'])
    if key.is_symlink() or key.stat().st_mode & 0o077:
        raise ValueError('Insecure local gateway capability')
    directory = args.out.resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    episode = directory / 'original'
    boot_options = {'env_only': primitives == 'no-vla'}
    if robot == 'robocasa':
        memory = directory / 'empty-memory'
        memory.mkdir(mode=0o700)
        (memory / 'MEMORY.md').touch(mode=0o600)
        boot_options.update(memory_dir=str(memory), robocasa_assets_path=str(args.assets))
        if profile is not None:
            boot_options['vla_model_path'] = str(model_path)
    cell = host.Cell(suite=suite, task=task, seed=args.seed, max_episode_steps=args.max_steps,
                     cuda_device=args.gpu)
    header = {'schema': 'pyrua-demo-native-qualification-v1', 'episode': args.episode,
              'node': socket.gethostname(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
              'robot': robot, 'suite': suite, 'task': task, 'seed': args.seed,
              'arm': 'original-1.0/cells', 'no_vla': primitives == 'no-vla',
              'revision': commit, 'source_module_sha256': digest(Path(play.__file__)),
              'model': model, 'reasoning_effort': effort, 'gpu_uuid': gpu_uuid,
              'max_programs': args.turns, 'max_turns': args.turns, 'budget_s': args.budget_s,
              'max_episode_steps': args.max_steps,
              'gateway_session': ready['gateway_session_id'], 'started_unix_ns': time.time_ns(),
              'started_monotonic_ns': time.monotonic_ns()}
    if policy_environment is not None:
        header.update(pi05_profile=profile, policy_environment=policy_environment)
    elif profile is not None:
        header.update(rldx_profile=profile, vla_model_path=str(model_path), rldx_environment=rldx_environment)
    write_new(directory / 'launch.json', header)
    terminal = None
    requests = 0
    with (directory / 'request-clocks.jsonl').open('x', encoding='utf-8') as log, httpx.Client(
            trust_env=False, follow_redirects=False, headers={'Authorization': 'Bearer ' + key.read_text().strip(),
            'x-pyrua-episode': args.episode, 'x-pyrua-role': 'main'}) as client:
        def event(name, **fields):
            print(json.dumps({'event': name, 'unix_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(),
                              **fields}, allow_nan=False), file=log, flush=True)

        def post(endpoint, body, timeout):
            nonlocal requests, terminal
            if (endpoint != ready['base_url']+'/chat/completions' or body.get('model') != model
                    or body.get('reasoning_effort') != effort or terminal is not None):
                raise StopTake('Unexpected or repeated request after terminal transport event')
            requests += 1
            event('main_request_start', request=requests, model=model, reasoning_effort=effort)
            try:
                response = client.post(endpoint, json=body, timeout=timeout)
            except httpx.RequestError as exc:
                terminal = {'kind': 'transport_error', 'error_class': type(exc).__name__}
                event('main_request_end', request=requests, **terminal)
                raise StopTake(type(exc).__name__) from None
            if not response.is_success:
                terminal = {'kind': 'http_error', 'http_status': response.status_code}
                event('main_request_end', request=requests, **terminal)
                raise StopTake(f'Gateway HTTP {response.status_code}')
            try:
                payload = response.json()
            except ValueError:
                terminal = {'kind': 'invalid_response', 'http_status': response.status_code}
                event('main_request_end', request=requests, **terminal)
                raise StopTake('Gateway returned invalid JSON') from None
            event('main_request_end', request=requests, kind_of_result='response',
                  http_status=response.status_code, usage=payload.get('usage'))
            return response.status_code, payload

        result = play.play_episode(cell, episode, arm='cells', model=model, reasoning_effort=effort,
            runtime='openai', budget_s=args.budget_s, max_turns=args.turns, max_programs=args.turns,
            max_attempts=1, primitives=primitives, robot=robot, rpent_root=str(args.rpent),
            base_url=ready['base_url'], boot_options=boot_options,
            openai_options={'transport': post, 'retries': 0,
            'extra_body': {'reasoning_effort': effort}, 'max_tokens': None,
            'request_timeout_s': args.request_timeout_s})
    passed = (terminal is None and result.get('status') == 'completed' and result.get('environment_success') is True
              and (result.get('stateful_calls') or 0) > 0 and not result.get('generation', {}).get('errors'))
    receipt = {**header, 'ended_unix_ns': time.time_ns(), 'ended_monotonic_ns': time.monotonic_ns(),
               'transport_terminal': terminal, 'actual_requests': requests, 'host_status': result.get('status'),
               'environment_success': result.get('environment_success'), 'stateful_calls': result.get('stateful_calls'),
               'env_steps': result.get('env_steps'), 'tool_turns': result.get('tool_turns'),
               'policy_wall_s': result.get('policy_wall_s'), 'original_result': str(episode/'result.json'),
               'result_sha256': digest(episode/'result.json'), 'calls_sha256': digest(episode/'calls.jsonl'),
               'request_clocks_sha256': digest(directory/'request-clocks.jsonl'), 'qualified': passed}
    if profile is not None:
        receipt['launch_sha256'] = digest(directory / 'launch.json')
    write_new(directory / 'qualification.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('episode', 'qualified', 'actual_requests', 'transport_terminal',
                                               'environment_success', 'stateful_calls', 'host_status')}), flush=True)
    return 0 if passed else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'gateway', 'out', 'rpent'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('revision', 'gpu-uuid', 'model', 'effort', 'episode', 'task'):
        parser.add_argument('--'+name, required=True)
    for name in ('seed', 'gpu', 'turns', 'budget-s', 'max-steps', 'request-timeout-s'):
        parser.add_argument('--'+name, type=int, required=True)
    parser.add_argument('--robot', choices=('robocasa', 'libero'), default='robocasa')
    parser.add_argument('--suite', help='Required native suite for LIBERO; RoboCasa defaults to target')
    parser.add_argument('--assets', type=Path, help='Required only for RoboCasa')
    parser.add_argument('--primitives', choices=('no-vla', 'full'), default='no-vla')
    parser.add_argument('--vla-model-path', type=Path, help='Operator-pinned installed RLDX checkpoint root')
    parser.add_argument('--vla-manifest', type=Path, help='Existing integrity manifest for the selected robot models')
    os.umask(0o077)
    args = parser.parse_args(argv)
    if args.robot == 'libero':
        if not args.suite:
            parser.error('--robot libero requires --suite')
        try:
            args.task = int(args.task)
        except ValueError:
            parser.error('--robot libero requires an integer --task')
    elif args.assets is None:
        parser.error('--robot robocasa requires --assets')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
