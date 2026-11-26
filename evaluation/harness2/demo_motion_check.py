"""Controlled no-model motion to commission the demo camera/clock pipeline, never a policy trial.

Launch under demo_camera.py wrap in a fresh process with the selected checkout on PYTHONPATH.
The explicit stationary intervals test holding the last image, not LLM or robot latency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path


def stamp():
    return {'mono_ns': time.monotonic_ns(), 'unix_ns': time.time_ns()}


def state(toolkit):
    row = toolkit.execute_tool('view_env_state', {'step': -1}).result
    body = row['state']
    fingers = body['robot0_gripper_qpos']
    assert len(fingers) == 2 and all(math.isfinite(float(v)) for v in fingers)
    return {'step': int(row['step']), 'opening_m': sum(abs(float(v)) for v in fingers),
            'eef_pos': list(map(float, body['robot0_eef_pos'])),
            'base_pos': list(map(float, body['robot0_base_pos']))}


def main():
    from pyrualean.hosts import rpent_robocasa as host
    from pyrualean.hosts.common import stop_all

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'rpent', 'assets', 'source'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--arm', choices=('baseline', 'harness'), required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--episode', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if not Path(host.__file__).resolve().is_relative_to(args.source.resolve()):
        raise RuntimeError('Loaded an unexpected host module')
    gpu = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid',
                                   '--format=csv,noheader'], text=True).strip()
    if gpu != args.gpu_uuid:
        raise RuntimeError('Selected GPU changed')
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    mem = out / 'empty-memory'
    mem.mkdir(mode=0o700)
    (mem / 'MEMORY.md').touch(mode=0o600)
    cell = host.Cell(task='StackBowlsCabinet', suite='target', seed=5, cuda_device=args.gpu,
                     max_episode_steps=10000)
    receipt = {'schema': 'pyrua-demo-camera-check-v1', 'purpose': 'engineering-only', 'episode': args.episode,
               'arm': args.arm, 'host': socket.gethostname(), 'gpu_uuid': gpu, 'task': cell.task, 'seed': cell.seed,
               'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
               'model_requests': 0, 'no_vla': True, 'qualified_policy_episode': False, 'spans': []}
    tk, daemons = None, []
    try:
        tk, daemons = host.boot(cell, out, rpent_root=str(args.rpent), env_only=True,
                                robocasa_assets_path=str(args.assets), memory_dir=str(mem))
        card = host.dump_card(tk, cell, out)
        if not {'agentview', 'wrist'} <= card.images.keys():
            raise ValueError('Required recorded camera not available')
        receipt['native_initial_images'] = {n: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                            for n, p in card.images.items()}
        first = state(tk)
        if first['step'] != 0 or not 0 < first['opening_m'] < 0.07:
            raise ValueError('Unexpected initial step/opening, no command sent')
        receipt['initial_state'] = first
        start = stamp()
        receipt['start'] = start
        time.sleep(1)  # Explicit capture acceptance dwell; no policy runs in this process.
        before = state(tk)
        if before != first:
            raise RuntimeError('State changed during the measured stationary interval')
        begin = stamp()
        receipt['spans'].append({'kind': 'stationary-check', 'start': start, 'end': begin})
        cmd = {'gripper': -1.0, 'steps': 24}
        tk.execute_tool('set_gripper', cmd)  # Exactly one native motion. Never retry.
        end = stamp()
        receipt['spans'].append({'kind': 'action', 'label': 'set_gripper', 'args': cmd, 'start': begin, 'end': end})
        after = state(tk)
        receipt['final_state'] = after
        if (after['step'] != first['step'] + 1 or after['opening_m'] <= first['opening_m']
                or math.dist(after['eef_pos'], first['eef_pos']) > 0.015
                or math.dist(after['base_pos'], first['base_pos']) > 0.015):
            raise RuntimeError('Native measurements do not verify stationary gripper opening')
        time.sleep(1)
        if state(tk) != after:
            raise RuntimeError('State changed during the final stationary interval')
        stop = stamp()
        receipt['spans'].append({'kind': 'stationary-check', 'start': end, 'end': stop})
        receipt['end'] = stop
    except BaseException as exc:
        receipt['error'] = type(exc).__name__
        raise
    finally:
        try:
            cleanup = stop_all(tk, daemons) if tk is not None or daemons else []
            receipt['cleanup_errors'] = cleanup
        finally:
            with (out / 'motion-check.json').open('x', encoding='utf-8') as f:
                json.dump(receipt, f, indent=2, allow_nan=False)
                f.write('\n')
    if cleanup:
        raise RuntimeError('Unclean simulator shutdown')
    print(f"Recorded {args.arm}: step {first['step']} -> {after['step']}; "
          f"{first['opening_m']:.5f} -> {after['opening_m']:.5f} m", flush=True)


if __name__ == '__main__':
    main()
