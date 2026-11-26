"""Observe one private RPent RoboCasa env server. No product checkout is modified.

  python demo_camera.py wrap --out NEW_DIR --episode ID --rpent RPENT -- SCRIPT [args...]

For a matched T1A pair, pass the same --slip-target OBJECT to both recordings.
Only that free body is displaced, once, at the next physical step after a
native bilateral grasp lifts it by 25 mm. The default is observation only.

The wrapped program must boot and stop exactly one local no-VLA environment.
Use a separate process/directory for each take. The parent-watch pipe, reserved
listener FD, original GPU selection, seed, simulator and agent-facing camera
observations are unchanged. This records additional native renders; include
that overhead in both arms' measured wall times. Missing frames invalidate a
take, never turn a completed physical step into a retry.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import runpy
import socket
import sys
import time
from pathlib import Path

CAMERAS = {'main': 'robot0_agentview_left', 'wrist': 'robot0_eye_in_hand'}


def clock():
    return {'mono_ns': time.monotonic_ns(), 'unix_ns': time.time_ns()}


def receipt(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def original(args):
    return args.rpent.resolve(strict=True) / 'robots/robocasa/env_server.py'


class _SlipAfterLift:
    """One trial-local intervention; never expose simulator state to the policy."""

    lift_m = 0.025
    shift_x_m = 0.12

    def __init__(self, env, target):
        self.target = target
        self.obj = env.objects[target]
        self.joint, = self.obj.joints
        data = env.sim.data
        if data.get_joint_qpos(self.joint).shape != (7,) or data.get_joint_qvel(self.joint).shape != (6,):
            raise ValueError(f'Disturbance target is not a single free body: {target}')
        self.first_step = None
        self.first_z = None
        self.spent = False

    def before_step(self, env, episode):
        if self.spent:
            return None
        gripper = env.robots[0].gripper
        if not env._check_grasp(gripper, self.obj):
            self.first_step = None
            return None
        sim = env.sim
        native_step = int(env.timestep)
        pose = sim.data.get_joint_qpos(self.joint)
        z = float(pose[2])
        if self.first_step is None:
            self.first_step, self.first_z = native_step, z
            return None
        if native_step <= self.first_step or z - self.first_z < self.lift_m:
            return None

        # Before the next native step, not after it: obs, reward, success and
        # both camera views must all see the same altered simulation state.
        # At a control boundary qpos has been integrated; cached xpos and
        # contacts may still describe the last integration substep.
        sim.forward()
        if not env._check_grasp(gripper, self.obj):
            self.first_step = None
            return None
        self.spent = True
        start = clock()
        sim_time = float(sim.data.time)
        before = sim.data.get_body_xpos(self.obj.root_body).copy()
        shifted = pose.copy()
        shifted[0] += self.shift_x_m
        sim.data.set_joint_qpos(self.joint, shifted)
        sim.forward()  # rebuild world transforms and contacts without advancing time
        after = sim.data.get_body_xpos(self.obj.root_body).copy()
        delta = after - before
        detached = not env._check_grasp(gripper, self.obj)
        if (not detached or float(sim.data.time) != sim_time or
                not all(math.isclose(a, b, abs_tol=1e-8, rel_tol=0)
                        for a, b in zip(delta, (self.shift_x_m, 0.0, 0.0)))):
            raise RuntimeError(f'Slip mismatch: delta_m={delta.tolist()}, detached={detached}, '
                               f'sim_time_s={sim_time}->{float(sim.data.time)}')
        end = clock()
        return {'episode': episode, 'kind': 'disturbance', 'outcome': 'applied', 'physical': True,
                'start_ns': start['mono_ns'], 'end_ns': end['mono_ns'],
                'start_unix_ns': start['unix_ns'], 'end_unix_ns': end['unix_ns'],
                'disturbance_spec': {'operation': 'slip_after_lift', 'target': self.target,
                                     'parameters': {'world_delta_m': [self.shift_x_m, 0.0, 0.0],
                                                    'orientation_and_velocity': 'unchanged'},
                                     'trigger': {'contact': 'uninterrupted_native_bilateral_grasp',
                                                 'min_lift_m': self.lift_m, 'limit': 1}},
                'contact_start_step': self.first_step, 'before_native_step': native_step + 1,
                'sim_time_s': sim_time, 'held_lift_m': z - self.first_z,
                'before_xyz_m': before.tolist(), 'after_xyz_m': after.tolist(), 'detached': detached}


def serve(args, rest):
    import numpy as np
    from PIL import Image

    source = original(args)
    spec = importlib.util.spec_from_file_location('demo_owned_robocasa_env', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    facade = module.RoboCasaEnvFacade
    dims = {'main': args.main_size, 'wrist': args.wrist_size}
    capture = args.out.resolve(strict=True)
    frames = (capture / 'frames.jsonl').open('x', encoding='utf-8', buffering=1)
    (capture / 'images').mkdir(mode=0o700)
    receipt(capture / 'camera.json', {'schema': 'pyrua-demo-camera-v1', 'episode': args.episode,
            'host': socket.gethostname(), 'boot_id': boot_id(), 'pid': os.getpid(), **clock(),
            'cameras': CAMERAS, 'side_pixels': dims, 'origin': 'top-left (native render vertically flipped once)',
            'source_file': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()})

    class RecordedFacade(facade):
        _seen = -1
        _reset_index = -1
        _failed = False
        _slip = None

        def _record(self, kind, begin, returned):
            if self._failed:
                return
            try:
                if kind == 'reset':
                    # RPent can reset during startup more than once before the first command.
                    # Keep every observation. Never splice a reset into a moving take.
                    if self._seen > 0:
                        raise ValueError('Scene reset after the first physical step')
                    self._reset_index += 1
                    step = 0
                else:
                    if self._seen < 0:
                        raise ValueError('Physical step before the initial reset')
                    step = self._seen + 1
                native = int(self.env.timestep)
                sim_time = float(self.env.sim.data.time)
                if native != step or not math.isfinite(sim_time):
                    raise ValueError(f'Unexpected native identity: observer {step}, simulator {native}')
                views = {}
                for key, name in CAMERAS.items():
                    side = dims[key]
                    rgb = self.render_camera(name, height=side, width=side, depth=False)
                    if not isinstance(rgb, np.ndarray) or rgb.shape != (side, side, 3) or rgb.dtype != np.uint8:
                        raise ValueError('Non-native RGB view')
                    path = Path('images') / f'{self._reset_index:03d}-{step:07d}-{key}.jpg'
                    with io.BytesIO() as data:
                        Image.fromarray(np.ascontiguousarray(rgb[::-1])).save(data, 'JPEG', quality=92, subsampling=0)
                        blob = data.getvalue()
                    with (capture / path).open('xb') as f:
                        f.write(blob)
                    views[key] = {'camera': name, 'path': path.as_posix(), 'sha256': hashlib.sha256(blob).hexdigest(),
                                  'width': side, 'height': side}
                if int(self.env.timestep) != native or float(self.env.sim.data.time) != sim_time:
                    raise ValueError('Native state advanced between camera views')
                row = {'event': kind, 'reset_index': self._reset_index, 'step': step, 'native_step': native,
                       'sim_time_s': sim_time, 'physics_begin': begin, 'physics_return': returned, 'views': views, **clock()}
                frames.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                self._seen = step
            except Exception as exc:
                self._failed = True
                try:
                    receipt(capture / 'camera-error.json', {'step_after_last_pair': self._seen + 1,
                            'kind': kind, 'error': type(exc).__name__, 'detail': str(exc)[:300], **clock()})
                except OSError:
                    pass  # A consumer must also join the final step count to the independent motion receipt.

        def reset(self):
            begin = clock()
            result = super().reset()
            if args.slip_target is not None:
                if self._seen > 0 or (self._slip is not None and self._slip.spent):
                    raise RuntimeError('Cannot rearm a disturbance during a take')
                self._slip = _SlipAfterLift(self.env, args.slip_target)
            self._record('reset', begin, clock())
            return result

        def step(self, flat_action):
            begin = clock()
            if self._slip is not None and not self._failed:
                try:
                    event = self._slip.before_step(self.env, args.episode)
                    if event is not None:
                        receipt(capture / 'disturbance.json', event)
                except Exception as exc:
                    self._failed = True
                    receipt(capture / 'disturbance-error.json', {'episode': args.episode,
                            'error': type(exc).__name__, 'detail': str(exc), **clock()})
                    raise
            result = super().step(flat_action)
            self._record('step', begin, clock())
            return result

    module.RoboCasaEnvFacade = RecordedFacade
    sys.argv = [str(source), *rest]
    try:
        module.main()
    finally:
        frames.close()


def wrap(args, rest):
    from rpent.utils.daemon import ProcessDaemon

    script = Path(rest[0]).resolve(strict=True)
    source = original(args).resolve(strict=True)
    own = Path(__file__).resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    old_init = ProcessDaemon.__init__
    count = 0

    def init(daemon, name, cmd, *a, **kw):
        nonlocal count
        if name == 'env_server':
            if count or len(cmd) < 2 or Path(cmd[1]).resolve() != source:
                raise ValueError('This recorder requires one owned native RoboCasa env_server')
            count += 1
            cmd = [cmd[0], str(own), 'serve', '--rpent', str(args.rpent.resolve()), '--out', str(out),
                   '--episode', args.episode, '--main-size', str(args.main_size), '--wrist-size', str(args.wrist_size),
                   *(['--slip-target', args.slip_target] if args.slip_target is not None else []),
                   '--', *cmd[2:]]
        return old_init(daemon, name, cmd, *a, **kw)

    receipt(out / 'launch.json', {'schema': 'pyrua-demo-camera-launch-v1', 'episode': args.episode,
            'boot_id': boot_id(), 'entry': str(script), 'entry_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
            'slip_target': args.slip_target,
            'recorder_sha256': hashlib.sha256(own.read_bytes()).hexdigest(), **clock()})
    ProcessDaemon.__init__ = init
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *rest[1:]]
    program_ok = False
    try:
        try:
            runpy.run_path(str(script), run_name='__main__')
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        program_ok = True
    finally:
        ProcessDaemon.__init__ = old_init
        journal = out / 'frames.jsonl'
        valid = count == 1 and journal.is_file() and journal.stat().st_size > 0 and not (out/'camera-error.json').exists()
        slip_ok = args.slip_target is None or ((out/'disturbance.json').is_file() and
                                              not (out/'disturbance-error.json').exists())
        receipt(out / 'capture-result.json', {'episode': args.episode, 'program_ok': program_ok,
                'server_spawns': count, 'nonempty_camera_journal_without_reported_error': valid,
                'required_disturbance_applied': slip_ok if args.slip_target is not None else None, **clock()})
    if not valid or not slip_ok:
        raise RuntimeError(f'Capture failed; see {out}. Do not reuse the recording or replay an action.')


def main():
    args = sys.argv[1:]
    if '--' not in args:
        raise SystemExit('Expected -- separating the recording options and owned program/arguments')
    sep = args.index('--')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('op', choices=('wrap', 'serve'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rpent', type=Path, required=True)
    p.add_argument('--episode', required=True)
    p.add_argument('--main-size', type=int, default=768)
    p.add_argument('--wrist-size', type=int, default=320)
    p.add_argument('--slip-target', metavar='OBJECT', help='apply a measured one-shot slip to this task object')
    a = p.parse_args(args[:sep]); rest = args[sep+1:]
    if not rest or not a.episode or not all(64 <= side <= 1536 for side in (a.main_size, a.wrist_size)):
        p.error('Missing owned command/episode or camera size outside 64..1536')
    os.umask(0o077)
    sys.path.insert(0, str(a.rpent.resolve(strict=True)))
    (wrap if a.op == 'wrap' else serve)(a, rest)


if __name__ == '__main__':
    main()
