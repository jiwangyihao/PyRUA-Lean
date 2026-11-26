"""Observe one private RPent RoboCasa or LIBERO env server. No product checkout is modified.

  python demo_camera.py wrap --out NEW_DIR --episode ID --rpent RPENT -- SCRIPT [args...]

For a matched T1A pair, pass the same --slip-target OBJECT to both recordings.
Only that free body is displaced, once, at the next physical step after a
native bilateral grasp lifts it by 25 mm. The default is observation only.

The wrapped program must boot and stop exactly one local environment.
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
import inspect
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
LIBERO_CAMERAS = {'main': 'agentview', 'wrist': 'robot0_eye_in_hand'}


def clock():
    return {'mono_ns': time.monotonic_ns(), 'unix_ns': time.time_ns()}


def receipt(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def original(args):
    robot = getattr(args, 'robot', 'robocasa')
    if robot not in ('robocasa', 'libero'):
        raise ValueError('Unsupported recording robot')
    return args.rpent.resolve(strict=True) / 'robots' / robot / 'env_server.py'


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


class _LiberoCapture:
    """Observe the native single-env step seam; never replace the chunk algorithm."""

    def __init__(self, env, args, frames):
        import numpy as np
        from PIL import Image

        if env.num_envs != 1 or len(env.env.workers) != 1 or env.auto_reset or env.ignore_terminations:
            raise ValueError('Recording requires one native LIBERO env without automatic resets or ignored terminations')
        self.env, self.args, self.frames = env, args, frames
        self.np, self.Image = np, Image
        self.capture = args.out.resolve(strict=True)
        self.dims = {'main': args.main_size, 'wrist': args.wrist_size}
        self.seen = -1
        self.reset_index = -1
        self.last_native = None
        self.failed = False
        self.coverage_path = self.capture / 'camera-coverage.json'
        self.journal_hash = hashlib.sha256()
        self.row_count = 0
        self.last_capture_ns = None
        self.in_chunk = False

    def fail(self, kind, exc):
        if self.failed:
            return
        self.failed = True
        try:
            self.coverage_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            receipt(self.capture / 'camera-error.json', {'step_after_last_pair': self.seen + 1,
                    'kind': kind, 'error': type(exc).__name__, 'detail': str(exc)[:300], **clock()})
        except OSError:
            pass  # Positive coverage was invalidated before the native operation.

    def _native_state(self):
        # These are existing private worker messages, not a policy-visible RPC.
        # ControlEnv.get_sim_state returns sim.get_state().flatten(): time is
        # its first element. Do not expose or retain the remaining simulator state.
        remote = self.env.env.workers[0].parent_remote
        remote.send(('env_call', {'target': 'robosuite', 'method': '__getattribute__', 'args': ['timestep']}))
        native = remote.recv()
        if isinstance(native, bool) or not isinstance(native, (int, self.np.integer)) or native < 0:
            raise ValueError('Unobservable native LIBERO timestep')
        remote.send(('get_sim_state', None))
        state = remote.recv()
        if not isinstance(state, self.np.ndarray) or state.ndim != 1 or not state.size:
            raise ValueError('Unobservable native LIBERO simulation time')
        sim_time = float(state[0])
        if not math.isfinite(sim_time) or sim_time < 0:
            raise ValueError('Invalid native LIBERO simulation time')
        return int(native), sim_time

    def _elapsed(self):
        elapsed = self.np.asarray(self.env.elapsed_steps)
        if elapsed.shape != (1,) or not self.np.issubdtype(elapsed.dtype, self.np.integer) or elapsed[0] < 0:
            raise ValueError('Unobservable LIBERO episode step count')
        return int(elapsed[0])

    def _invalidate_coverage(self, kind):
        # Deletion needs no free data blocks. If it cannot be done, fail before
        # native motion, never leave a successful old receipt covering new motion.
        try:
            self.coverage_path.unlink(missing_ok=True)
        except OSError as exc:
            self.fail(kind, exc)
            raise

    def _publish_coverage(self):
        if self.failed or self.in_chunk:
            return
        step = self._elapsed()
        native = self._native_state()
        if step != self.seen or native != self.last_native or self.row_count < 1:
            raise ValueError('Final observed LIBERO state is not covered by the camera journal')
        self.frames.flush()
        receipt(self.coverage_path, {'schema': 'pyrua-demo-libero-camera-coverage-v1',
                'robot': 'libero', 'episode': self.args.episode, 'operation_complete': True,
                'journal_sha256': self.journal_hash.hexdigest(), 'journal_rows': self.row_count,
                'last_capture_mono_ns': self.last_capture_ns,
                'final_observed': {'reset_index': self.reset_index, 'step': step,
                                   'native_step': native[0], 'sim_time_s': native[1]}, **clock()})

    def begin_chunk(self):
        self._invalidate_coverage('chunk_step')
        self.in_chunk = True

    def _record(self, kind, begin, returned):
        if self.failed:
            return
        try:
            step = self._elapsed()
            native, sim_time = self._native_state()
            if kind == 'reset':
                if self.seen > 0 or step != 0:
                    raise ValueError('Scene reset after physical motion or nonzero native reset count')
                self.reset_index += 1
            elif (self.seen < 0 or step != self.seen + 1 or self.last_native is None
                    or native != self.last_native[0] + 1 or sim_time <= self.last_native[1]):
                raise ValueError('Unobserved or duplicated native LIBERO physical step')
            views = {}
            for key, name in LIBERO_CAMERAS.items():
                side = self.dims[key]
                rgb = self.env.render_camera(name, height=side, width=side, depth=False)
                if not isinstance(rgb, self.np.ndarray) or rgb.shape != (side, side, 3) or rgb.dtype != self.np.uint8:
                    raise ValueError(f'Missing native LIBERO RGB camera: {name}')
                path = Path('images') / f'{self.reset_index:03d}-{step:07d}-{key}.jpg'
                with io.BytesIO() as data:
                    self.Image.fromarray(self.np.ascontiguousarray(rgb[::-1])).save(data, 'JPEG', quality=92, subsampling=0)
                    blob = data.getvalue()
                with (self.capture / path).open('xb') as f:
                    f.write(blob)
                views[key] = {'camera': name, 'path': path.as_posix(), 'sha256': hashlib.sha256(blob).hexdigest(),
                              'width': side, 'height': side}
            if self._native_state() != (native, sim_time) or self._elapsed() != step:
                raise ValueError('Native state advanced between LIBERO camera views')
            row = {'event': kind, 'reset_index': self.reset_index, 'step': step, 'native_step': native,
                   'sim_time_s': sim_time, 'physics_begin': begin, 'physics_return': returned, 'views': views, **clock()}
            encoded = json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n'
            self.frames.write(encoded)
            self.frames.flush()
            self.journal_hash.update(encoded.encode('utf-8'))
            self.row_count += 1
            self.last_capture_ns = row['mono_ns']
            self.seen, self.last_native = step, (native, sim_time)
            self._publish_coverage()
        except Exception as exc:
            self.fail(kind, exc)

    def install(self):
        native_reset, native_step = self.env.reset, self.env.step

        def reset(*a, **kw):
            self._invalidate_coverage('reset')
            begin = clock()
            try:
                result = native_reset(*a, **kw)
            except BaseException as exc:
                self.fail('reset', exc)
                raise
            self._record('reset', begin, clock())
            return result

        def step(*a, **kw):
            self._invalidate_coverage('step')
            if not self.failed:
                try:
                    if self.last_native is None or self._native_state() != self.last_native:
                        raise ValueError('Native LIBERO state changed outside an observed operation')
                except Exception as exc:
                    self.fail('step', exc)
            begin = clock()
            try:
                result = native_step(*a, **kw)
            except BaseException as exc:
                self.fail('step', exc)
                raise
            self._record('step', begin, clock())
            return result

        # LiberoEnv.chunk_step calls self.step(..., auto_reset=False). Preserve
        # that implementation, every action, return object and termination flag.
        self.env.reset, self.env.step = reset, step

    def check_chunk(self, before, actions):
        self.in_chunk = False
        if self.failed:
            return
        try:
            if self.seen - before != len(actions) or self._elapsed() != self.seen or self._native_state() != self.last_native:
                raise ValueError('LIBERO chunk contains unobservable physical steps')
            self._publish_coverage()
        except Exception as exc:
            self.fail('chunk_step', exc)


def _serve_libero(args, rest):
    if args.slip_target is not None:
        raise ValueError('LIBERO recording does not support disturbances')
    source = original(args)
    capture = args.out.resolve(strict=True)
    frames = (capture / 'frames.jsonl').open('x', encoding='utf-8', buffering=1)
    try:
        (capture / 'images').mkdir(mode=0o700)
        spec = importlib.util.spec_from_file_location('demo_owned_libero_env', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        facade = module.LiberoEnvFacade

        class RecordedFacade(facade):
            def __init__(self, env, *, meta):
                super().__init__(env, meta=meta)
                self._camera = _LiberoCapture(env, args, frames)
                if (not isinstance(meta.get('suite'), str) or not meta['suite']
                        or type(meta.get('task')) is not int or type(meta.get('seed')) is not int):
                    raise ValueError('Missing native LIBERO cell identity')
                environment = {key: os.environ[key] for key in ('PI05_CHECKPOINT_PATH', 'SAM3_CHECKPOINT_PATH')}
                if not all(Path(value).is_absolute() for value in environment.values()):
                    raise ValueError('Missing manifest-selected LIBERO policy environment')
                env_source = Path(inspect.getfile(type(env))).resolve(strict=True)
                worker_source = Path(inspect.getfile(type(env.env.workers[0]))).resolve(strict=True)
                receipt(capture / 'camera.json', {'schema': 'pyrua-demo-camera-v1', 'episode': args.episode,
                        'host': socket.gethostname(), 'boot_id': boot_id(), 'pid': os.getpid(), **clock(),
                        'robot': 'libero', 'suite': meta['suite'], 'task': meta['task'], 'seed': meta['seed'],
                        'policy_environment': environment, 'cameras': LIBERO_CAMERAS, 'side_pixels': self._camera.dims,
                        'origin': 'top-left (native render vertically flipped once)',
                        'step_source': 'LiberoEnv.elapsed_steps', 'native_step_source': 'robosuite.timestep',
                        'sim_time_source': 'ControlEnv.get_sim_state (native MjSimState time)',
                        'reset_semantics': 'native reset including its native settling steps',
                        'source_file': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                        'environment_source_file': str(env_source),
                        'environment_source_sha256': hashlib.sha256(env_source.read_bytes()).hexdigest(),
                        'worker_source_file': str(worker_source),
                        'worker_source_sha256': hashlib.sha256(worker_source.read_bytes()).hexdigest()})
                self._camera.install()

            def chunk_step(self, actions, *, return_all_frames=False):
                before = self._camera.seen
                self._camera.begin_chunk()
                try:
                    result = super().chunk_step(actions, return_all_frames=return_all_frames)
                except BaseException as exc:
                    self._camera.fail('chunk_step', exc)
                    raise
                self._camera.check_chunk(before, actions)
                return result

        module.LiberoEnvFacade = RecordedFacade
        sys.argv = [str(source), *rest]
        module.main()
    except BaseException as exc:
        if not (capture / 'camera-error.json').exists():
            receipt(capture / 'camera-error.json', {'kind': 'serve', 'error': type(exc).__name__,
                    'detail': str(exc)[:300], **clock()})
        raise
    finally:
        frames.close()


def serve(args, rest):
    if getattr(args, 'robot', 'robocasa') == 'libero':
        return _serve_libero(args, rest)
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


def validate_libero_capture_coverage(journal, episode):
    """Require positive, final-state coverage; a nonempty old journal is not proof."""
    coverage = json.loads(journal.with_name('camera-coverage.json').read_bytes())
    if (not isinstance(coverage, dict) or coverage.get('schema') != 'pyrua-demo-libero-camera-coverage-v1'
            or coverage.get('robot') != 'libero' or coverage.get('episode') != episode
            or coverage.get('operation_complete') is not True):
        raise ValueError('Missing completed LIBERO camera coverage')
    digest = hashlib.sha256()
    rows = 0
    last = None
    with journal.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                raise ValueError('Empty LIBERO camera journal row')
            last = json.loads(line)
            rows += 1
    if (rows < 1 or type(coverage.get('journal_rows')) is not int or coverage['journal_rows'] != rows
            or coverage.get('journal_sha256') != digest.hexdigest() or not isinstance(last, dict)
            or last.get('event') not in ('reset', 'step')
            or type(coverage.get('last_capture_mono_ns')) is not int
            or coverage['last_capture_mono_ns'] != last.get('mono_ns')):
        raise ValueError('LIBERO camera coverage does not bind the complete journal')
    observed = coverage.get('final_observed')
    if not isinstance(observed, dict):
        raise ValueError('Missing final observed LIBERO state')
    for key in ('reset_index', 'step', 'native_step'):
        if type(observed.get(key)) is not int or observed[key] < 0 or observed[key] != last.get(key):
            raise ValueError(f'LIBERO camera coverage final state mismatch: {key}')
    sim_time = observed.get('sim_time_s')
    if (type(sim_time) not in (float, int) or not math.isfinite(sim_time) or sim_time < 0
            or sim_time != last.get('sim_time_s') or type(coverage.get('mono_ns')) is not int
            or coverage['mono_ns'] < coverage['last_capture_mono_ns']):
        raise ValueError('LIBERO camera coverage final native time mismatch')
    return coverage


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
                raise ValueError('This recorder requires one owned native environment server')
            count += 1
            cmd = [cmd[0], str(own), 'serve', '--rpent', str(args.rpent.resolve()), '--out', str(out),
                   '--robot', getattr(args, 'robot', 'robocasa'), '--episode', args.episode,
                   '--main-size', str(args.main_size), '--wrist-size', str(args.wrist_size),
                   *(['--slip-target', args.slip_target] if args.slip_target is not None else []),
                   '--', *cmd[2:]]
        return old_init(daemon, name, cmd, *a, **kw)

    receipt(out / 'launch.json', {'schema': 'pyrua-demo-camera-launch-v1', 'episode': args.episode,
            'boot_id': boot_id(), 'entry': str(script), 'entry_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
            'robot': getattr(args, 'robot', 'robocasa'), 'slip_target': args.slip_target,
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
        coverage = coverage_error = None
        if getattr(args, 'robot', 'robocasa') == 'libero':
            try:
                coverage = validate_libero_capture_coverage(journal, args.episode)
            except (OSError, ValueError, TypeError) as exc:
                coverage_error = f'{type(exc).__name__}: {exc}'[:300]
                valid = False
        slip_ok = args.slip_target is None or ((out/'disturbance.json').is_file() and
                                              not (out/'disturbance-error.json').exists())
        receipt(out / 'capture-result.json', {'episode': args.episode, 'program_ok': program_ok,
                'server_spawns': count, 'nonempty_camera_journal_without_reported_error': valid,
                'required_disturbance_applied': slip_ok if args.slip_target is not None else None,
                **({'libero_coverage': coverage, 'libero_coverage_error': coverage_error}
                   if getattr(args, 'robot', 'robocasa') == 'libero' else {}), **clock()})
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
    p.add_argument('--robot', choices=('robocasa', 'libero'), default='robocasa')
    p.add_argument('--main-size', type=int, default=768)
    p.add_argument('--wrist-size', type=int, default=320)
    p.add_argument('--slip-target', metavar='OBJECT', help='apply a measured one-shot slip to this task object')
    a = p.parse_args(args[:sep]); rest = args[sep+1:]
    if not rest or not a.episode or not all(64 <= side <= 1536 for side in (a.main_size, a.wrist_size)):
        p.error('Missing owned command/episode or camera size outside 64..1536')
    if a.robot == 'libero' and a.slip_target is not None:
        p.error('--slip-target is only supported for RoboCasa')
    os.umask(0o077)
    sys.path.insert(0, str(a.rpent.resolve(strict=True)))
    (wrap if a.op == 'wrap' else serve)(a, rest)


if __name__ == '__main__':
    main()
