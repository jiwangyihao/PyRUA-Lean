"""Build an engineering-only edit from two demo_motion_check + demo_camera runs.

Usage: python demo_check_edit.py RUN_ROOT NEW_EDIT_DIR
Expects baseline-{robot,frames} and harness-{robot,frames} from two sequential runs.
Produces no success claim, model event, speedup, or final demo film.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record):
    with path.open('x', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def check(condition, error):
    if not condition:
        raise ValueError(error)


def take(root, arm, edit_dir):
    capture = root / (arm + '-frames')
    action_path = root / (arm + '-robot') / 'motion-check.json'
    motion = load(action_path)
    journal = capture / 'frames.jsonl'
    header = load(capture / 'camera.json')
    terminal = load(capture / 'capture-result.json')
    check(motion['purpose'] == 'engineering-only' and motion['model_requests'] == 0
          and motion['qualified_policy_episode'] is False and motion['no_vla'] is True
          and motion['arm'] == arm and 'error' not in motion and not motion['cleanup_errors'],
          'Not a clean model-free instrumentation take')
    check(header['episode'] == terminal['episode'] == motion['episode'] and header['boot_id'] == motion['boot_id']
          and header['host'] == motion['host'] and terminal['program_ok'] is True
          and terminal['nonempty_camera_journal_without_reported_error'] is True
          and terminal['server_spawns'] == 1 and not (capture/'camera-error.json').exists(), 'Camera attribution or terminal failure')
    spans = motion['spans']
    check([e['kind'] for e in spans] == ['stationary-check', 'action', 'stationary-check'], 'Expected one native action')
    act = spans[1]
    check(act['label'] == 'set_gripper' and act['args'] == {'gripper': -1.0, 'steps': 24}, 'Unknown motion check')
    start, end = motion['start']['mono_ns'], motion['end']['mono_ns']
    a, b = act['start']['mono_ns'], act['end']['mono_ns']
    check(start < a < b < end and start == spans[0]['start']['mono_ns'] and end == spans[-1]['end']['mono_ns']
          and spans[0]['end']['mono_ns'] == a and spans[-1]['start']['mono_ns'] == b, 'Invalid stationary windows')
    check(motion['initial_state']['step'] == 0 and motion['final_state']['step'] == 1
          and motion['final_state']['opening_m'] > motion['initial_state']['opening_m'], 'No observed opening')
    rows = [json.loads(row) for row in journal.read_text().splitlines()]
    resets = [r for r in rows if r['event'] == 'reset']
    steps = [r for r in rows if r['event'] == 'step']
    check(resets and rows == resets + steps and all(r['step'] == r['native_step'] == 0 for r in resets)
          and [r['reset_index'] for r in resets] == list(range(len(resets))) and resets[-1]['mono_ns'] <= start,
          'Reset or unrecorded operation inside the take')
    check(len(steps) == act['args']['steps'] and all(r['step'] == r['native_step'] == i
          and r['reset_index'] == resets[-1]['reset_index'] for i, r in enumerate(steps, 1)), 'Missing or duplicated physical step')
    prev = a
    for r in steps:
        begin, done = r['physics_begin'], r['physics_return']
        check(prev <= begin['mono_ns'] <= done['mono_ns'] <= r['mono_ns'] <= b, 'Frame outside its native action')
        check(begin['unix_ns'] <= done['unix_ns'] <= r['unix_ns'], 'Non-monotone wall clock')
        prev = r['mono_ns']
    def ref(p):
        return {'path': os.path.relpath(p, edit_dir), 'sha256': sha(p)}
    frames = []
    for r in [resets[-1], *steps]:
        entry = {'mono_ns': max(start, r['mono_ns']), 'capture_mono_ns': r['mono_ns'], 'physics_step': r['native_step']}
        for name in ('main', 'wrist'):
            view = r['views'][name]
            path = (capture / view['path']).resolve(strict=True)
            check(path.is_relative_to(capture) and sha(path) == view['sha256'], 'Camera file identity mismatch')
            entry[name] = os.path.relpath(path, edit_dir)
        frames.append(entry)
    record = {'schema': 'pyrua-demo-take-v1', 'episode': motion['episode'], 'arm': arm,
              'model': 'none', 'effort': 'none', 'no_vla': True, 'task': motion['task'], 'seed': motion['seed'],
              'boot_id': motion['boot_id'], 'started_ns': start, 'ended_ns': end, 'frames': frames,
              'events': [{'kind': 'action', 'label': '夹爪张开', 'start_ns': a, 'end_ns': b, 'source': ref(action_path)}],
              'verification': {'schema': 'pyrua-demo-verification-v1', 'real_capture': True, 'normal_model_run': False,
                               'clock': 'node_monotonic_ns', 'capture': ref(journal)},
              'engineering_measurements': {'physics_steps': len(steps), 'opening_before_m': motion['initial_state']['opening_m'],
                       'opening_after_m': motion['final_state']['opening_m'], 'stationary_before_ns': a-start,
                       'stationary_after_ns': end-b, 'intentional_dwell_is_not_model_latency': True}}
    return record, (motion['task'], motion['seed'], motion['gpu_uuid'], motion['boot_id'], motion['native_initial_images'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_root', type=Path)
    p.add_argument('edit_dir', type=Path)
    args = p.parse_args()
    root, out = args.run_root.resolve(strict=True), args.edit_dir.resolve()
    left, lkey = take(root, 'baseline', out)
    right, rkey = take(root, 'harness', out)
    check(lkey == rkey and left['episode'] != right['episode'], 'Unmatched native scene, GPU, clock or episode')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(out/'left.json', left)
    write(out/'right.json', right)
    write(out/'plan.json', {'schema': 'pyrua-demo-edit-v1', 'mode': 'acceptance', 'title': '双相机与物理步时钟检查',
                            'fps': 30, 'speed': 1, 'intro_s': 0.6, 'outro_s': 0.8,
                            'segments': [{'title': '固定姿态张开夹爪', 'left': 'left.json', 'right': 'right.json'}]})
    print(json.dumps({'plan': str(out/'plan.json'), 'plan_sha256': sha(out/'plan.json'),
                      'takes': [left['engineering_measurements'], right['engineering_measurements']]}))


if __name__ == '__main__':
    main()
