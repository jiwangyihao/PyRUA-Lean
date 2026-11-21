# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0.

'''Supervise one native-PTC episode without owning a model or tool loop.

The Python child owns the robot. The installed DeepSeek client owns its Harness.
Only their identity-bound results are combined; neither process is replayed.
'''

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

TOKEN_ENV = 'PYRUALEAN_ROBOT_TOKEN'
READY_SCHEMA = 'pyrualean-robot-service-v1'
PROTOCOL = 'pyrualean-native-ptc-v1'
_SERVICE_OWNED = frozenset({
    '--robot', '--task', '--seed', '--suite', '--out', '--ready-file',
    '--primitives', '--prompt-style', '--budget-s', '--max-turns', '--token-env', '--host', '--port',
    '--absolute-deadline-ms',
})


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not number > 0:
        raise argparse.ArgumentTypeError('must be a finite positive number')
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if not number > 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def _nonempty(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError('must not be empty')
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='pyrualean play',
        description='Run one Robot episode through the official DeepSeek native PTC executor.',
    )
    parser.add_argument('--robot', required=True, type=_nonempty)
    parser.add_argument('--task', required=True, type=_nonempty)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--suite', type=_nonempty)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--provider', type=_nonempty, required=True)
    parser.add_argument('--model', type=_nonempty, required=True)
    parser.add_argument('--reasoning', type=_nonempty, default='high')
    parser.add_argument('--primitives', choices=('no-vla', 'full'), default='no-vla')
    parser.add_argument('--prompt-style', choices=('native', 'cells'), default='native')
    parser.add_argument('--budget-s', type=_positive_float, default=7200.0)
    parser.add_argument('--max-turns', type=_positive_int, default=40)
    parser.add_argument('--python', type=_nonempty, default=sys.executable,
                        help='Interpreter with this package and the selected robot stack installed')
    parser.add_argument('--launcher', type=_nonempty, default='pyrualean-dsh',
                        help='Installed native PTC client executable')
    parser.add_argument('--launcher-arg', action='append', default=[],
                        help='Prefix argument for the client executable; repeat as needed')
    parser.add_argument('--home', type=Path, help='Explicit DeepSeek home; defaults to private run state')
    parser.add_argument('--patch', type=Path, action='append', default=[],
                        help='Official Harness configuration overlay; repeat as needed')
    parser.add_argument('--startup-timeout-s', type=_positive_float, default=900.0)
    parser.add_argument('--shutdown-timeout-s', type=_positive_float, default=600.0,
                        help='Separate cleanup grace, not extra policy time')
    parser.add_argument('backend_args', nargs=argparse.REMAINDER,
                        help='Robot-specific startup arguments after --')
    return parser


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON member in episode evidence')
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError('Non-finite JSON number in episode evidence')


def _read_object(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as stream:
        value = json.load(
            stream, object_pairs_hook=_object_pairs, parse_constant=_reject_constant,
        )
    if not isinstance(value, dict):
        raise ValueError('Episode evidence must be a JSON object')
    return value


def _publish(path: Path, value: dict[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent, prefix='.' + path.name + '-',
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write(chr(10))
            stream.flush()
            os.fsync(stream.fileno())
        # Exclusive publication never overwrites an existing result.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _Interrupted(Exception):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__('Episode supervision interrupted')


@contextlib.contextmanager
def _interrupts():
    received: list[int] = []
    previous = {}

    def receive(signum, _frame):
        if not received:
            received.append(signum)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, receive)
    try:
        yield received
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _check_interrupt(received: list[int]) -> None:
    if received:
        raise _Interrupted(received[0])


def _signal_owned(process: subprocess.Popen, signum: int) -> None:
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        if os.name == 'posix':
            os.killpg(process.pid, signum)
        else:
            process.send_signal(signum)


def _shutdown(processes: dict[str, subprocess.Popen], grace: float) -> dict[str, bool]:
    forced = {name: False for name in processes}
    # Signal both owners before waiting: an MCP drain may need backend cancellation.
    for process in processes.values():
        _signal_owned(process, signal.SIGTERM)
    deadline = time.monotonic() + grace
    for name, process in processes.items():
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            forced[name] = True
            _signal_owned(process, signal.SIGKILL)
            process.wait(timeout=10.0)
    return forced


def _validate_ready(ready: dict[str, Any], args, robot_out: Path) -> None:
    expected = {
        'schema': READY_SCHEMA, 'protocol': PROTOCOL, 'robot': args.robot,
        'primitives': args.primitives, 'token_env': TOKEN_ENV, 'max_turns': args.max_turns,
    }
    if any(ready.get(key) != value for key, value in expected.items()):
        raise ValueError('Robot readiness does not match the requested episode contract')
    if ready.get('prompt_style', 'native') != args.prompt_style:
        raise ValueError('Robot readiness does not match the requested prompt style')
    if type(ready.get('max_turns')) is not int:
        raise ValueError('Invalid readiness generation allowance')
    if not isinstance(ready.get('episode_id'), str) or not ready['episode_id'].strip():
        raise ValueError('Missing episode identity in readiness')
    if not isinstance(ready.get('out_dir'), str):
        raise ValueError('Missing robot output identity in readiness')
    if Path(ready['out_dir']).resolve() != robot_out:
        raise ValueError('Robot readiness is bound to another output directory')
    endpoint = urlsplit(ready.get('mcp_url', ''))
    if (endpoint.scheme not in ('http', 'https')
            or endpoint.hostname not in ('127.0.0.1', 'localhost', '::1')
            or endpoint.port is None or endpoint.username is not None
            or endpoint.password is not None or endpoint.query or endpoint.fragment):
        raise ValueError('Robot readiness must supply a credential-free loopback endpoint')
    deadline = ready.get('deadline_ms')
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError('Invalid robot episode deadline')
    if not deadline > time.time() * 1000:
        raise TimeoutError('Robot episode deadline expired before Harness launch')


def _await_ready(process, path: Path, args, robot_out: Path, received) -> dict[str, Any]:
    deadline = time.monotonic() + args.startup_timeout_s
    while True:
        _check_interrupt(received)
        if path.is_file():
            ready = _read_object(path)
            _validate_ready(ready, args, robot_out)
            return ready
        if process.poll() is not None:
            raise RuntimeError('Robot service exited before readiness; see robot-service.log')
        if time.monotonic() >= deadline:
            raise TimeoutError('Robot service startup deadline reached')
        time.sleep(0.05)


def _absolute_deadline(args) -> int:
    '''Cap at job start + timeout_s - startup grace - shutdown grace - 60 s slack.'''
    inherited = os.environ.get('PYRUALEAN_JOB_DEADLINE_MS')
    if inherited is not None:
        try:
            job_deadline_ms = int(inherited)
        except ValueError:
            raise ValueError('Invalid scheduler job deadline') from None
        cap = job_deadline_ms - math.ceil((args.startup_timeout_s + args.shutdown_timeout_s + 60) * 1000)
    else:
        # Standalone callers retain the existing startup + policy + cleanup bound.
        cap = int(time.time() * 1000 + (args.startup_timeout_s + args.budget_s) * 1000)
    if cap <= time.time() * 1000:
        raise TimeoutError('Scheduler budget has no time left before cleanup')
    return cap


def run_episode(args) -> int:
    launcher = shutil.which(args.launcher)
    interpreter = shutil.which(args.python)
    if launcher is None or interpreter is None:
        raise ValueError('Robot interpreter or pyrualean-dsh launcher is not executable')
    patches = [path.expanduser().resolve() for path in args.patch]
    if any(not path.is_file() for path in patches):
        raise ValueError('A requested Harness overlay does not exist')
    backend_args = list(args.backend_args)
    if backend_args[:1] == ['--']:
        backend_args.pop(0)
    if any(part.split('=', 1)[0] in _SERVICE_OWNED for part in backend_args):
        raise ValueError('Backend arguments may not override the owned episode contract')
    absolute_deadline_ms = _absolute_deadline(args)

    root = args.out.expanduser().resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    control = root / 'control'
    control.mkdir(mode=0o700)
    robot_out = root / 'robot'
    host_out = root / 'harness'
    host_out.mkdir(mode=0o700)
    ready_file = control / 'ready.json'
    host_result_file = host_out / 'harness-result.json'
    home = args.home.expanduser().resolve() if args.home else control / 'dsh-home'
    environment = dict(os.environ)
    environment[TOKEN_ENV] = secrets.token_urlsafe(32)
    service_argv = [
        interpreter, '-m', 'pyrualean.robot_service', '--robot', args.robot,
        '--task', args.task, '--seed', str(args.seed), '--out', str(robot_out),
        '--ready-file', str(ready_file), '--primitives', args.primitives,
        '--budget-s', str(args.budget_s), '--max-turns', str(args.max_turns),
        '--token-env', TOKEN_ENV, '--host', '127.0.0.1', '--port', '0',
        '--absolute-deadline-ms', str(absolute_deadline_ms),
    ]
    if args.suite is not None:
        service_argv += ['--suite', args.suite]
    if args.prompt_style == 'cells':
        service_argv += ['--prompt-style', 'cells']
    service_argv += backend_args
    host_argv = [
        launcher, *args.launcher_arg, '--ready-file', str(ready_file),
        '--provider', args.provider, '--model', args.model, '--reasoning', args.reasoning,
        '--home', str(home), '--out', str(host_result_file),
    ]
    for patch in patches:
        host_argv += ['--patch', str(patch)]

    started = time.monotonic()
    processes: dict[str, subprocess.Popen] = {}
    ready = None
    errors: list[str] = []
    forced: dict[str, bool] = {}
    interrupted = None
    with _interrupts() as received, contextlib.ExitStack() as files:
        robot_log = files.enter_context((root / 'robot-service.log').open('xb'))
        host_log = files.enter_context((root / 'harness.log').open('xb'))
        try:
            processes['robot'] = subprocess.Popen(
                service_argv, stdin=subprocess.DEVNULL, stdout=robot_log,
                stderr=subprocess.STDOUT, env=environment, start_new_session=True,
            )
            ready = _await_ready(processes['robot'], ready_file, args, robot_out, received)
            _check_interrupt(received)
            processes['harness'] = subprocess.Popen(
                host_argv, stdin=subprocess.DEVNULL, stdout=host_log,
                stderr=subprocess.STDOUT, env=environment, start_new_session=True,
            )
            cleanup_deadline = time.monotonic() + max(0.0, absolute_deadline_ms / 1000 - time.time())
            while True:
                _check_interrupt(received)
                try:
                    processes['harness'].wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if processes['robot'].poll() not in (None, 0):
                        raise RuntimeError('Robot service failed while the Harness was active')
                    if time.monotonic() >= cleanup_deadline:
                        break  # Drain both owners inside the already reserved cleanup grace.
            if processes['harness'].returncode not in (None, 0):
                errors.append('Harness client returned a nonzero exit status')
        except _Interrupted as error:
            interrupted = error.signum
        except Exception as error:
            errors.append(type(error).__name__ + ': ' + str(error))
        finally:
            try:
                forced = _shutdown(processes, args.shutdown_timeout_s)
            except Exception as error:
                errors.append('Cleanup ' + type(error).__name__ + ': ' + str(error))
            environment.pop(TOKEN_ENV, None)

    if any(forced.values()):
        errors.append('An owned process required forced termination; cleanup is not confirmed')
    if any(process.returncode not in (0,) for process in processes.values()):
        errors.append('An owned process did not exit successfully')
    robot_result = None
    host_result = None
    if ready is not None:
        try:
            robot_result = _read_object(robot_out / 'result.json')
            host_result = _read_object(host_result_file)
            if any(record.get('episode_id') != ready['episode_id']
                   for record in (robot_result, host_result)):
                raise ValueError('Final results belong to another episode')
            if 'environment_success' not in robot_result:
                raise ValueError('Robot result has no authoritative verdict field')
            if type(robot_result['environment_success']) not in (bool, type(None)):
                raise ValueError('Robot verdict must be boolean or unknown')
            if robot_result.get('cleanup_errors'):
                errors.append('Robot runtime reported cleanup errors')
        except Exception as error:
            robot_result = host_result = None
            errors.append('Evidence ' + type(error).__name__ + ': ' + str(error))
    else:
        errors.append('No identity-bound robot readiness was delivered')

    rate_limit_unresolved = (robot_result is not None and robot_result.get('rate_limit_unresolved') is True
                            or host_result is not None and host_result.get('cancellation') == 'rate_limit_unresolved')
    supervision = {
        'schema': 'pyrualean-native-supervision-v1',
        'episode_id': ready['episode_id'] if ready else None,
        'status': 'cancelled' if interrupted else ('rate_limit_unresolved' if rate_limit_unresolved
                  else 'infrastructure_error' if errors else 'completed'),
        'requested': {'robot': args.robot, 'task': args.task, 'seed': args.seed,
                      'suite': args.suite, 'primitives': args.primitives,
                      'provider': args.provider, 'model': args.model},
        'returncodes': {name: process.returncode for name, process in processes.items()},
        'forced_termination': forced, 'signal': interrupted, 'errors': errors,
        'wall_s': time.monotonic() - started,
        'robot_result': 'robot/result.json', 'harness_result': 'harness/harness-result.json',
    }
    _publish(root / 'supervision.json', supervision)
    if robot_result is not None and host_result is not None:
        aggregate = dict(robot_result)
        aggregate['harness_result'] = host_result
        aggregate['supervision'] = supervision
        _publish(root / 'result.json', aggregate)
    print(json.dumps({
        'status': supervision['status'], 'episode_id': supervision['episode_id'],
        'environment_success': robot_result['environment_success'] if robot_result else None,
        'out': str(root),
    }, ensure_ascii=False))
    if interrupted:
        return 128 + interrupted
    return 2 if errors and not rate_limit_unresolved else 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return run_episode(args)
    except (OSError, ValueError) as error:
        print('Native PTC launch failed: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
