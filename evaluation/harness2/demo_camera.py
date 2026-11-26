"""Observe one private RPent RoboCasa env server. No product checkout is modified.

  python demo_camera.py wrap --out NEW_DIR --episode ID --rpent RPENT -- SCRIPT [args...]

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
            self._record('reset', begin, clock())
            return result

        def step(self, flat_action):
            begin = clock()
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
                   '--', *cmd[2:]]
        return old_init(daemon, name, cmd, *a, **kw)

    receipt(out / 'launch.json', {'schema': 'pyrua-demo-camera-launch-v1', 'episode': args.episode,
            'boot_id': boot_id(), 'entry': str(script), 'entry_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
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
        receipt(out / 'capture-result.json', {'episode': args.episode, 'program_ok': program_ok,
                'server_spawns': count, 'nonempty_camera_journal_without_reported_error': valid, **clock()})
    if not valid:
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
    a = p.parse_args(args[:sep]); rest = args[sep+1:]
    if not rest or not a.episode or not all(64 <= side <= 1536 for side in (a.main_size, a.wrist_size)):
        p.error('Missing owned command/episode or camera size outside 64..1536')
    os.umask(0o077)
    sys.path.insert(0, str(a.rpent.resolve(strict=True)))
    (wrap if a.op == 'wrap' else serve)(a, rest)


if __name__ == '__main__':
    main()
