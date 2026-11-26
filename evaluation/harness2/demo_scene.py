"""Demo Step 1: observe a real no-VLA RoboCasa reset. Not an episode score or footage of motion."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path


def canonical(value):
    def arrays(x):
        if hasattr(x, 'tolist'):
            return x.tolist()
        raise TypeError(type(x).__name__)
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      default=arrays, allow_nan=False).encode('utf-8')


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def reset(args):
    from PIL import Image, ImageStat
    from pyrualean.hosts import rpent_robocasa as host
    from pyrualean.hosts.common import stop_all

    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    module = Path(host.__file__).resolve()
    if not module.is_relative_to(args.source.resolve()):
        raise ValueError(f'Unexpected host module: {module}')
    gpu_uuid = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid',
                                        '--format=csv,noheader'], text=True).strip()
    if gpu_uuid != args.gpu_uuid:
        raise ValueError('GPU identity differs from the selected slot')
    cell = host.Cell(suite='target', task=args.task, seed=args.seed, cuda_device=args.gpu,
                     max_episode_steps=args.max_steps)
    memory = out / 'empty-memory'
    memory.mkdir(mode=0o700)
    (memory / 'MEMORY.md').touch(mode=0o600)
    toolkit, daemons = None, []
    receipt = {'schema': 'pyrua-demo-reset-v1', 'role': args.role, 'host': socket.gethostname(),
               'gpu': args.gpu, 'gpu_uuid': gpu_uuid, 'cell': dataclasses.asdict(cell),
               'source_file': str(module), 'source_sha256': hashlib.sha256(module.read_bytes()).hexdigest(),
               'rpent': str(args.rpent.resolve()), 'no_vla': True, 'task_completed': None,
               'model_requests': 0, 'physical_primitives': 0, 'started_unix_ns': time.time_ns(),
               'started_monotonic_ns': time.monotonic_ns()}
    try:
        toolkit, daemons = host.boot(cell, out, rpent_root=str(args.rpent), env_only=True,
                                     robocasa_assets_path=str(args.assets), memory_dir=str(memory))
        card = host.dump_card(toolkit, cell, out)
        value = toolkit.execute_tool('view_env_state', {'step': 0}).result
        if value.get('step') != 0 or not isinstance(value.get('state'), dict):
            raise ValueError('Missing native step-zero state')
        # Do not hash output paths or different boot times into a scene identity.
        state = {k: value.get(k) for k in ('state', 'task_progress', 'task_language')}
        views = {}
        for name, path in sorted(card.images.items()):
            p = Path(path)
            with Image.open(p) as im:
                rgb = im.convert('RGB')
                stats = ImageStat.Stat(rgb)
                if max(stats.stddev) < 2 or max(stats.mean) < 2:
                    raise ValueError(f'Unusable native camera: {name}')
                views[name] = {'path': str(p.relative_to(out)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                               'width': im.width, 'height': im.height, 'mean_rgb': stats.mean}
        if not {'agentview', 'wrist'} <= views.keys():
            raise ValueError('Need both main and wrist views')
        scene = {'state': state, 'images': {n: v['sha256'] for n, v in views.items()}}
        receipt.update(task_language=card.task_language, images=views, state_step=0,
                       state_sha256=hashlib.sha256(canonical(state)).hexdigest(),
                       scene_sha256=hashlib.sha256(canonical(scene)).hexdigest(),
                       initial_success=bool(toolkit.is_solved()) if callable(getattr(toolkit, 'is_solved', None)) else None,
                       observation_complete_unix_ns=time.time_ns())
    except Exception as exc:
        receipt['error_class'] = type(exc).__name__
        raise
    finally:
        try:
            receipt['cleanup_errors'] = stop_all(toolkit, daemons) if toolkit is not None or daemons else []
        finally:
            receipt['ended_unix_ns'] = time.time_ns()
            receipt['ended_monotonic_ns'] = time.monotonic_ns()
            write_new(out / 'reset-receipt.json', receipt)
    if receipt['cleanup_errors']:
        raise RuntimeError('Simulator did not close cleanly')
    print(json.dumps({'role': args.role, 'seed': args.seed, 'scene_sha256': receipt['scene_sha256'],
                      'receipt': str(out / 'reset-receipt.json')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', choices=('original-1.0', 'harness-2.0'), required=True)
    for name in ('out', 'source', 'rpent', 'assets'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--max-steps', type=int, required=True)
    os.umask(0o077)
    reset(p.parse_args())


if __name__ == '__main__':
    main()
