"""Versioned DSH v2 program-window surface and private host control.

Deployment uses ``SdkPtcSurface(robo, out, primitives, episode_id)`` and
``HostControlServer(surface, episode_id, token)`` directly; there is no dependency
on the external experiment coordinator. Its ``sdk_ptc_surface.py`` imports these
classes as well. Only program_end materializes show/display images. The private
observe_snapshot operation is opt-in and reads the action-indexed cache shared
with the native v1 service; it never opens/counts a program or invokes a tool.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import inspect
import json
import socket
import socketserver
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ._backend import EpisodeFinished
from .arms import _to_png
from .prompt import _public_members, api_reference, vla_hidden
from .robot_service import RobotResult, _tools_spec, canonical_json, json_value
from .snapshots import SnapshotCache, snapshot_request

PROTOCOL = 'pyrualean-dsh-surface-v2'
BUDGET_ERROR = 'call budget exhausted: the episode is over, call finish'


class SdkPtcSurface:
    """Retained robot with v2 owned program windows and deferred show images.

    Backend terminal is evidence, not a tool-admission cutoff: finish and host
    shutdown own admission, matching the coordinator's v2 lifecycle.
    """

    def __init__(self, robo: Any, out: str | Path, primitives: str,
                 episode_id: str, max_executions: int = 40):
        self.robo, self.episode_id = robo, episode_id
        hidden, _ = vla_hidden(type(robo), primitives)
        members = {name: member for name, member in _public_members(type(robo)).items()
                   if name not in hidden}
        self.methods = {name for name, member in members.items() if inspect.isfunction(member)}
        self.properties = {name for name, member in members.items() if isinstance(member, property)}
        self._serial = threading.Lock()
        self._finish: dict[str, Any] | None = None
        self.calls = 0
        self._snapshots = SnapshotCache(robo, json_value)
        self.out = Path(out)
        self.evidence = self.out / 'harness-tool-calls.jsonl'
        self.max_executions = max_executions
        self.executions_used = 0
        self.programs = 0
        self._condition = threading.Condition()
        self._closing = False
        self._active = 0
        self._window: dict[str, Any] | None = None
        self._displayed: list[Any] = []
        self._budget_stopped = False
        self._snapshot_terminal = False
        self.methods.add('display')
        contract = dict(
            success='A JSON object with the complete returned value under value.',
            error='A JSON object with an error string; Python exceptions are type-qualified and MCP isError is true.',
            dataclasses='All fields and public computed properties, recursively serialized.',
            arrays='Complete nested JSON arrays, never truncated or stringified.',
            bytes={'encoding': 'base64', 'data': 'base64-encoded bytes'},
            nonfinite=['NaN', 'Infinity', '-Infinity'],
            feedback='pure',
            lifecycle='Serialize accepted calls; reject calls after finish or closing; drain before snapshot and teardown.',
            episode='Every result carries episode {id, terminal, reason}; terminal is evidence only.',
            images='show/display are materialized once at program_end, never in nested tool results.',
            execution='Non-finish programs count at program_end; robot calls require an open program window.')
        manifest = dict(protocol=PROTOCOL, mode='ptc',
                        tools=_tools_spec(self.methods, self.properties),
                        api_reference=api_reference(type(robo), primitives=primitives),
                        result_contract=contract)
        self._metadata = dict(protocol=PROTOCOL, surface_manifest=manifest,
                              surface_digest=hashlib.sha256(canonical_json(manifest).encode()).hexdigest())

    @property
    def metadata(self) -> dict[str, Any]:
        return copy.deepcopy(self._metadata)

    @property
    def finish(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._finish)

    def get_tools_spec(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._metadata['surface_manifest']['tools'])

    def _episode(self, *, poll_backend: bool = True) -> dict[str, Any]:
        reason = getattr(self.robo, '_stop_reason', None)
        if self._finish is not None:
            reason = 'finished'
        elif reason not in {'timeout', 'cancelled', 'closing', 'call_budget'}:
            if self._closing:
                reason = 'closing'
            else:
                done = getattr(self.robo, '_done', False) or getattr(self.robo, '_truncated', False)
                if not done and poll_backend:
                    done = self.robo._reported_success()
                reason = 'backend_terminal' if done else None
        return dict(id=self.episode_id, terminal=reason is not None, reason=reason)

    def _result(self, value: dict[str, Any]) -> RobotResult:
        episode = self._episode()
        self._snapshot_terminal |= episode['terminal']
        return RobotResult(dict(value, episode=episode))

    def _admission_error(self, reason: str) -> RobotResult:
        return self._result({'error': 'Episode is closing' if reason == 'closing'
                             else 'RuntimeError: Episode already finished'})

    def observe_snapshot(self, *, options: Any = None, program: int | None = None,
                         sequence: int | None = None) -> dict[str, Any]:
        # Do not poll benchmark success here: an observer must never wait on a
        # backend operation while the next action owns the robot.
        result = self._snapshots.observe(episode_id=self.episode_id,
                                         terminal=self._snapshot_terminal,
                                         options=options, program=program, sequence=sequence)
        result['terminal'] = self._snapshot_terminal or self._episode(poll_backend=False)['terminal']
        return result

    def program_begin(self) -> dict[str, Any]:
        with self._serial, self._condition:
            if self._window is not None or self._closing or self._finish is not None:
                return {'ok': False}
            self.programs += 1
            self._window = {'program': self.programs, 'counted': False}
            return dict(ok=True, episode_id=self.episode_id, program=self.programs,
                        executions_used=self.executions_used,
                        budget_exhausted=self.executions_used >= self.max_executions)

    def program_end(self) -> dict[str, Any]:
        # This is the quiescence barrier for all accepted nested calls. Image
        # observers have an independent cache and never acquire this lock.
        with self._serial:
            if self._window is None:
                return {'ok': False}
            window, self._window = self._window, None
            if window['counted']:
                self.executions_used += 1
            self._snapshots.capture_final(window['program'])
            images, errors = [], []
            requested = self.robo._take_show_requests()
            for name in self.robo._show_artifacts(requested):
                try:
                    data = self.robo.artifact(name)
                    images.append(dict(name=name, mimeType='image/png',
                                       data=base64.b64encode(data).decode('ascii')))
                except Exception:
                    # Match ArmToolkit's omission of unavailable recorded show artifacts.
                    continue
            displayed, self._displayed = self._displayed, []
            for index, item in enumerate(displayed):
                try:
                    import numpy as np
                    data = _to_png(np.asarray(item))
                    images.append(dict(name=f'display_{index}', mimeType='image/png',
                                       data=base64.b64encode(data).decode('ascii')))
                except Exception as error:
                    errors.append(f'{type(error).__name__}: {error}')
            return dict(ok=True, episode_id=self.episode_id, **window,
                        executions_used=self.executions_used, images=images, image_errors=errors)

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> RobotResult:
        record_start = len(self.robo._ledger) if self._snapshots.enabled else None
        try:
            if self._window is None:
                raise RuntimeError('Robot calls require an open program window')
            if name in {'robot_call', 'robot_get'}:
                if self.executions_used >= self.max_executions:
                    if not self._budget_stopped:
                        self._budget_stopped = True
                        self.robo._stop_episode('call_budget')
                    return self._result({'error': BUDGET_ERROR})
                self._window['counted'] = True
            if name == 'robot_call':
                method = arguments['method']
                if method not in self.methods:
                    raise ValueError('Method is not in the exposed robot API')
                args, kwargs = arguments['args'], arguments['kwargs']
                if not isinstance(args, list) or not isinstance(kwargs, dict):
                    raise TypeError('args must be an array and kwargs an object')
                if method == 'display':
                    if len(args) != 1 or kwargs or not isinstance(args[0], list):
                        raise TypeError('display requires one nested-list image array')
                    self._displayed.append(args[0])
                    value = None
                else:
                    function = getattr(self.robo, method)
                    inspect.signature(function).bind(*args, **kwargs)
                    value = function(*args, **kwargs)
                result = {'value': json_value(value)}
            elif name == 'robot_get':
                prop = arguments['property']
                if prop not in self.properties:
                    raise ValueError('Property is not in the exposed robot API')
                result = {'value': json_value(getattr(self.robo, prop))}
            elif name == 'finish':
                status = arguments['status']
                if status not in {'success', 'failure', 'stuck'}:
                    raise ValueError('Invalid finish status')
                finish = dict(status=status, summary=str(arguments['summary']))
                if 'done' not in self.robo.ABSENT_MEMBERS:
                    finish['environment_terminated'] = self.robo._reported_success()
                self._finish = finish
                result = dict(ok=True, **finish)
            else:
                raise ValueError('Unknown native robot tool')
        except (Exception, EpisodeFinished) as error:
            result = {'error': f'{type(error).__name__}: {error}'}
        snapshot = self._snapshots.after_action(record_start, program=self.programs,
                                                error=result.get('error'))
        if snapshot is not None:
            result['system1_snapshot'] = snapshot
        return self._result(result)

    def _record(self, event: dict[str, Any]) -> None:
        with self.evidence.open('a', encoding='utf-8') as stream:
            stream.write(canonical_json(event) + '\n')

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> RobotResult:
        # Waiting for serial is not admission. Check before and after acquiring
        # it so shutdown/finish reject queued work without replaying actions.
        with self._condition:
            reason = 'closing' if self._closing else 'finished' if self._finish is not None else None
        if reason is not None:
            return self._admission_error(reason)
        with self._serial:
            with self._condition:
                reason = 'closing' if self._closing else 'finished' if self._finish is not None else None
                if reason is None:
                    self._active += 1
                    self.calls += 1
                    index = self.calls
            if reason is not None:
                return self._admission_error(reason)
            started = time.monotonic()
            try:
                self._record(dict(event='start', index=index, tool=name,
                                  arguments=arguments, time=time.time()))
                result = self._execute_tool(name, arguments)
                self._record(dict(event='end', index=index, tool=name,
                                  error=result.result.get('error'),
                                  elapsed_s=time.monotonic() - started, time=time.time()))
                return result
            except BaseException as error:
                self._record(dict(event='raised', index=index, tool=name,
                                  error_type=type(error).__name__, error=str(error),
                                  elapsed_s=time.monotonic() - started, time=time.time()))
                raise
            finally:
                with self._condition:
                    self._active -= 1
                    self._condition.notify_all()

    def stop_admission(self) -> None:
        with self._condition:
            self._closing = True

    def interrupt_active(self, *, timeout_s: float = 15.0) -> dict[str, Any]:
        """Interrupt an in-flight backend tool call without closing the episode."""
        cancel = getattr(self.robo._backend, 'cancel', None)
        deadline = time.monotonic() + timeout_s
        cancelled = False
        while True:
            with self._condition:
                active = self._active > 0
            if not active:
                return dict(ok=True, episode_id=self.episode_id, interrupted=cancelled)
            if callable(cancel):
                cancel()
                cancelled = True
            with self._condition:
                if self._active == 0:
                    return dict(ok=True, episode_id=self.episode_id, interrupted=cancelled)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return dict(ok=False, episode_id=self.episode_id, interrupted=cancelled,
                                error='Timed out waiting for active robot tool to interrupt')
                self._condition.wait(timeout=min(0.05, remaining))

    def drain(self, *, cancel: Callable[[], Any] | None = None,
              timeout_s: float | None = None) -> None:
        self.stop_admission()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            with self._condition:
                if self._active == 0:
                    self._snapshots.close()
                    return
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('Accepted robot work has not drained')
            if cancel is not None:
                cancel()
            with self._condition:
                if self._active:
                    remaining = 0.1 if deadline is None else max(0, min(0.1, deadline - time.monotonic()))
                    self._condition.wait(timeout=remaining)

    def close(self, cancel: Callable[[], Any]) -> None:
        self.drain(cancel=cancel)

    def write_ledger(self) -> None:
        self.robo._ledger.write_jsonl(self.out / 'calls.jsonl')


class HostControlServer:
    """Bounded authenticated lines; claim pins SO_PEERCRED to the host PID.

    Threaded requests keep an observer timeout or slow reader from blocking
    program admission, teardown barriers, or another cached observer response.
    """

    def __init__(self, surface: SdkPtcSurface, episode_id: str, token: str):
        self.surface, self.episode_id, self.token = surface, episode_id, token
        self.pid: int | None = None
        self._claim_lock = threading.Lock()
        self.address = '@pyrualean-host-control-' + episode_id
        if len(self.address.encode()) > 107 or '\x00' in self.address:
            raise ValueError('Episode id is too long or invalid for an abstract Unix socket')
        owner = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(5)
                reply = {'ok': False}
                try:
                    data = self.rfile.readline(4097)
                    if len(data) > 4096 or not data.endswith(b'\n'):
                        raise ValueError('Invalid control request')
                    pid, _, _ = struct.unpack('3i', self.request.getsockopt(
                        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i')))
                    reply = owner.handle_request(json.loads(data), pid)
                except (Exception, EpisodeFinished):
                    pass
                try:
                    self.wfile.write((canonical_json(reply) + '\n').encode())
                except OSError:
                    pass

        class Server(socketserver.ThreadingUnixStreamServer):
            # close() must drain accepted program_end handlers before the owner
            # tears down the backend; observer waits are separately bounded.
            daemon_threads = False
            block_on_close = True

        self.server = Server('\x00' + self.address[1:], Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={'poll_interval': 0.05}, daemon=True)

    def handle_request(self, request: Any, pid: int) -> dict[str, Any]:
        if (not isinstance(request, dict) or request.get('episode_id') != self.episode_id
                or not isinstance(request.get('token'), str)
                or not hmac.compare_digest(request['token'].encode(), self.token.encode())):
            return {'ok': False}
        operation = request.get('operation')
        if operation != 'observe_snapshot' and set(request) != {'episode_id', 'token', 'operation'}:
            return {'ok': False}
        with self._claim_lock:
            if operation == 'claim' and self.pid is None:
                self.pid = pid
            if self.pid != pid:
                return {'ok': False}
        if operation == 'claim':
            return dict(ok=True, episode_id=self.episode_id)
        if operation == 'program_begin':
            return self.surface.program_begin()
        if operation == 'program_end':
            return self.surface.program_end()
        if operation == 'interrupt_action':
            return self.surface.interrupt_active()
        if operation == 'observe_snapshot':
            return snapshot_request(self.surface, request)
        return {'ok': False}

    def start(self) -> str:
        self.thread.start()
        return self.address

    def close(self) -> None:
        if self.thread.ident is not None:
            self.server.shutdown()
            self.thread.join()
        self.server.server_close()
