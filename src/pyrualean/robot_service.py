# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0.

'''Persistent, authenticated Robot MCP service for the official native PTC host.

Python owns one real backend and Robot, not a planner or a code interpreter.
The ready document is a private control artifact, outside the policy workspace.
``finish`` is a declaration; only the backend supplies the final verdict.
'''

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import hmac
import inspect
import io
import ipaddress
import json
import math
import os
import re
import signal
import socket
import socketserver
import struct
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from . import arms
from ._backend import EpisodeFinished, Ledger
from ._robot import PRIMITIVE_SETS
from .hosts.common import RpentBackend, stop_all
from .mcp_server import ArmMcpServer
from .prompt import _public_members, api_reference, knowledge_text, vla_hidden
from .robots import ROBOTS, get_adapter
from .snapshots import SnapshotCache, snapshot_request

PROTOCOL = 'pyrualean-native-ptc-v1'
READY_SCHEMA = 'pyrualean-robot-service-v1'
RESULT_SCHEMA = 'pyrualean-robot-result-v1'
TOKEN_ENV = 'PYRUALEAN_ROBOT_TOKEN'
PROMPT_STYLES = ('native', 'cells')


def canonical_json(value: Any) -> str:
    '''Canonical manifest JSON: sorted keys, compact UTF-8, finite JSON numbers.'''
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def json_value(value: Any) -> Any:
    '''Complete Robot values, including dataclass computed properties and arrays.'''
    if is_dataclass(value) and not isinstance(value, type):
        result = {field.name: json_value(getattr(value, field.name)) for field in fields(value)}
        for cls in reversed(type(value).__mro__):
            for name, member in vars(cls).items():
                if not name.startswith('_') and isinstance(member, property):
                    result[name] = json_value(getattr(value, name))
        return result
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, bytes):
        return {'encoding': 'base64', 'data': base64.b64encode(value).decode('ascii')}
    if hasattr(value, 'tolist'):
        return json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else 'Infinity' if value > 0 else '-Infinity'
    if isinstance(value, float) and value == 0.0:
        # The native program wire accepts lossless JSON only, which has no negative zero.
        return 0.0
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported robot return value: {type(value).__name__}')


def _png(value: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    if isinstance(value, bytes):
        with Image.open(io.BytesIO(value)) as image:
            image.save(buffer, format='PNG')
    else:
        Image.fromarray(value).save(buffer, format='PNG')
    return buffer.getvalue()


def _atomic_json(path: Path, value: Any) -> None:
    '''Publish a complete control document by rename, never a partially written file.'''
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(canonical_json(value) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class RobotResult:
    '''The same complete JSON appears in MCP text and structured content.'''

    def __init__(self, result: dict[str, Any], images: list[bytes] | None = None):
        self.result = result
        self.images = images or []

    @property
    def structured_content(self) -> dict[str, Any]:
        return self.result

    @property
    def content_blocks(self) -> list[dict[str, Any]]:
        blocks = [{'type': 'text', 'text': canonical_json(self.result)}]
        blocks.extend({
            'type': 'image',
            'source': {'type': 'base64', 'media_type': 'image/png',
                       'data': base64.b64encode(image).decode('ascii')},
        } for image in self.images)
        return blocks


def _tools_spec(methods: set[str], properties: set[str],
                prompt_style: str = 'native') -> list[dict[str, Any]]:
    return [
        {
            'name': 'robot_call',
            'description': 'Invoke one documented robo method using positional args and keyword '
                           'kwargs. Returns its complete JSON value or an error. '
                           'No source code is accepted.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'method': {'type': 'string', 'enum': sorted(methods)},
                    'args': {'type': 'array', 'items': {}},
                    'kwargs': {'type': 'object', 'additionalProperties': True},
                },
                'required': ['method', 'args', 'kwargs'], 'additionalProperties': False,
            },
        },
        {
            'name': 'robot_get',
            'description': 'Read a documented robo property; constants are listed in the API '
                           'reference.',
            'input_schema': {
                'type': 'object',
                'properties': {'property': {'type': 'string', 'enum': sorted(properties)}},
                'required': ['property'], 'additionalProperties': False,
            },
        },
        {
            'name': 'finish',
            'description': (
                'End the episode. Call it once the task predicate has fired '
                '(a tool result showed terminated=true) or when you cannot make progress, then stop.'
                if prompt_style == 'cells' else
                'End this episode. Success is determined by the original benchmark, '
                'not this declaration.'
            ),
            'input_schema': {
                'type': 'object',
                'properties': {
                    'status': {'type': 'string', 'enum': ['success', 'failure', 'stuck']},
                    'summary': {'type': 'string'},
                },
                'required': ['status', 'summary'], 'additionalProperties': False,
            },
        },
    ]


class RobotSurface:
    '''Exactly three tools over one retained Robot, with serialized admission and drain.

    Cancellation is intentionally synchronous: callers must run it off the MCP
    event loop. The cancellation event is not a substitute for worker completion.
    '''

    validates_arguments = True

    def __init__(self, robo: Any, *, episode_id: str | None = None,
                 primitives: str = 'full', out_dir: Path | None = None,
                 prompt_style: str = 'native'):
        if prompt_style not in PROMPT_STYLES:
            raise ValueError('Unknown prompt style')
        self.robo = robo
        self.episode_id = episode_id or uuid.uuid4().hex
        self.out_dir = out_dir
        hidden, _ = vla_hidden(type(robo), primitives)
        members = {name: member for name, member in _public_members(type(robo)).items()
                   if name not in hidden}
        self.methods = {name for name, member in members.items() if inspect.isfunction(member)}
        self.properties = {name for name, member in members.items() if isinstance(member, property)}
        manifest = {
            'protocol': PROTOCOL,
            'robot': f'{type(robo).__module__}.{type(robo).__qualname__}',
            'primitives': primitives,
            'tools': _tools_spec(self.methods, self.properties, prompt_style),
            'api_reference': api_reference(type(robo), primitives=primitives),
            'result_contract': {
                'success': 'Complete JSON value under value; finish returns ok, status, summary.',
                'error': 'Type-qualified error string; MCP isError is true.',
                'episode': {'id': 'episode identifier', 'terminal': 'boolean',
                            'reason': 'null|finished|backend_terminal|timeout|cancelled|closing'},
                'dataclasses': 'All fields and public computed properties recursively serialized.',
                'arrays': 'Complete nested JSON arrays, never truncated or stringified.',
                'bytes': {'encoding': 'base64', 'data': 'base64-encoded bytes'},
                'nonfinite': ['NaN', 'Infinity', '-Infinity'],
                'images': 'PNG image blocks only after explicit show; consumed once.',
                'feedback': 'pure',
                'lifecycle': 'Serialize calls; refuse after terminal/closing; cancel and drain '
                             'actual workers before snapshots or teardown; never replay actions.',
            },
        }
        self._metadata = {
            'protocol': PROTOCOL, 'surface_manifest': manifest,
            'surface_digest': hashlib.sha256(canonical_json(manifest).encode('utf-8')).hexdigest(),
        }
        self._serial = threading.Lock()
        self._state = threading.Lock()
        self.terminal = threading.Event()
        self._cancel_done = threading.Event()
        self._cancel_done.set()
        self._cancel_started = False
        self._active = False
        self._reason: str | None = None
        self._finish: dict[str, str] | None = None
        self._deadline: float | None = None
        self._absolute_deadline: float | None = None
        self._deadline_epoch_ms: int | None = None
        self._pause_started: float | None = None
        self._pause_started_epoch_ms: float | None = None
        self.rate_limit_pause_ms = 0.0
        self.rate_limited_attempts = 0
        self.rate_limit_unresolved = False
        self.calls = 0
        self.uncertain_effects = False
        self.errors: list[str] = []
        self.cleanup_errors: list[str] = []
        self._snapshots = SnapshotCache(robo, json_value)

    @property
    def metadata(self) -> dict[str, Any]:
        return copy.deepcopy(self._metadata)

    @property
    def finish(self) -> dict[str, str] | None:
        with self._state:
            return copy.deepcopy(self._finish)

    @property
    def episode(self) -> dict[str, Any]:
        with self._state:
            return {'id': self.episode_id, 'terminal': self._reason is not None,
                    'reason': self._reason}

    def get_tools_spec(self) -> list[dict[str, Any]]:
        return self.metadata['surface_manifest']['tools']

    def set_deadline(self, budget_s: float, absolute_deadline_ms: int | None = None) -> None:
        with self._state:
            if self._deadline is not None:
                raise RuntimeError('Episode deadline is immutable')
            now, epoch = time.monotonic(), time.time() * 1000
            self._deadline = now + budget_s
            self._deadline_epoch_ms = int(epoch + budget_s * 1000)
            self._absolute_deadline = (self._deadline if absolute_deadline_ms is None
                                       else now + (absolute_deadline_ms - epoch) / 1000)

    def _effective_deadline(self, now: float) -> float:
        active = 0 if self._pause_started is None else max(0, now - self._pause_started)
        return min(self._absolute_deadline, self._deadline + self.rate_limit_pause_ms / 1000 + active)

    def _finish_pause(self, now: float) -> None:
        if self._pause_started is not None:
            self.rate_limit_pause_ms += max(0, min(now, self._absolute_deadline) - self._pause_started) * 1000
            self._pause_started = self._pause_started_epoch_ms = None

    def rate_limit_control(self, operation: str) -> dict[str, Any]:
        '''Host-only control. No Robot/MCP tool dispatches this method.'''
        with self._state:
            now = time.monotonic()
            if operation == 'begin':
                if self._pause_started is not None:
                    raise ValueError('Rate-limit wait already active')
                if self._reason is not None or now >= self._effective_deadline(now):
                    self.rate_limit_unresolved = True
                else:
                    self.rate_limited_attempts += 1
                    self._pause_started, self._pause_started_epoch_ms = now, time.time() * 1000
            elif operation == 'end':
                if now >= self._absolute_deadline and self._pause_started is not None:
                    self.rate_limit_unresolved = True
                self._finish_pause(now)
            elif operation != 'claim':
                raise ValueError('Unknown rate-limit control operation')
            return {'ok': True, 'episode_id': self.episode_id,
                    'rate_limit_pause_ms': self.rate_limit_pause_ms,
                    'rate_limit_pause_started_at_ms': self._pause_started_epoch_ms,
                    'rate_limit_unresolved': self.rate_limit_unresolved}

    def observe_snapshot(self, *, options: Any = None, program: int | None = None,
                         sequence: int | None = None) -> dict[str, Any]:
        '''Authenticated host-only cache read, never a Robot/MCP tool call.'''
        result = self._snapshots.observe(episode_id=self.episode_id,
                                         terminal=self.episode['terminal'], options=options,
                                         program=program, sequence=sequence)
        result['terminal'] = self.episode['terminal']
        return result

    def expire_deadline(self) -> float | None:
        '''Recheck under the same lock as begin/end before committing a timeout.'''
        with self._state:
            if self._deadline is None or self._reason is not None:
                return None
            now = time.monotonic()
            remaining = self._effective_deadline(now) - now
            if remaining > 0:
                return remaining
            self.rate_limit_unresolved |= (self._pause_started is not None
                                          or self.rate_limit_pause_ms > 0 and now >= self._absolute_deadline)
            self._reason = 'timeout'
        self.cancel('timeout')
        return None

    def close_admission(self, reason: str = 'closing') -> None:
        if reason not in {'finished', 'backend_terminal', 'timeout', 'cancelled', 'closing'}:
            raise ValueError('Invalid terminal reason')
        with self._state:
            if self._reason is None:
                self._reason = reason
                self.terminal.set()

    def cancel(self, reason: str = 'cancelled') -> None:
        if reason not in {'timeout', 'cancelled', 'closing'}:
            raise ValueError('Invalid cancellation reason')
        with self._state:
            # A normal finish must never become benchmark abandonment.
            if self._reason in {'finished', 'backend_terminal'} or self._cancel_started:
                return
            self._reason = self._reason or reason
            self._cancel_started = True
            now = time.monotonic()
            if self._absolute_deadline is not None and now >= self._absolute_deadline:
                self.rate_limit_unresolved |= self._pause_started is not None or self.rate_limit_pause_ms > 0
            if self._pause_started is not None:
                self.rate_limit_unresolved |= reason == 'timeout'
                self._finish_pause(now)
            self._cancel_done.clear()
            self.uncertain_effects |= self._active
            self.robo._stop_reason = reason
            self.terminal.set()
        try:
            self.robo._backend.cancel()
        except BaseException as exc:
            with self._state:
                self.cleanup_errors.append(f'backend.cancel: {type(exc).__name__}: {exc}')
        finally:
            self._cancel_done.set()

    def drain(self) -> None:
        with self._serial:
            pass
        self._cancel_done.wait()
        self._snapshots.close()

    def _backend_terminal(self) -> bool:
        if self.robo._truncated or ('done' in self.properties and self.robo._done):
            return True
        over = getattr(self.robo._backend, 'episode_over', None)
        return bool(over()) if callable(over) else False

    def _invoke(self, name: str, arguments: Any) -> dict[str, Any]:
        required = {'robot_call': {'method', 'args', 'kwargs'},
                    'robot_get': {'property'}, 'finish': {'status', 'summary'}}
        if name not in required:
            raise ValueError('Unknown robot tool')
        if not isinstance(arguments, dict) or set(arguments) != required[name]:
            raise TypeError('Tool arguments must contain exactly the documented fields')
        if name == 'robot_call':
            method, args, kwargs = arguments['method'], arguments['args'], arguments['kwargs']
            if not isinstance(method, str) or method not in self.methods:
                raise ValueError('Method is not in the exposed robot API')
            if not isinstance(args, list) or not isinstance(kwargs, dict):
                raise TypeError('args must be an array and kwargs an object')
            if not all(isinstance(key, str) for key in kwargs):
                raise TypeError('kwargs keys must be strings')
            function = getattr(self.robo, method)
            bound = inspect.signature(function).bind(*args, **kwargs)
            if method == 'artifact':
                artifact = bound.arguments.get('name')
                if (not isinstance(artifact, str) or Path(artifact).is_absolute()
                        or '..' in Path(artifact).parts):
                    raise ValueError('artifact name must stay inside the recorded observation')
            return {'value': json_value(function(*args, **kwargs))}
        if name == 'robot_get':
            prop = arguments['property']
            if not isinstance(prop, str) or prop not in self.properties:
                raise ValueError('Property is not in the exposed robot API')
            return {'value': json_value(getattr(self.robo, prop))}
        status, summary = arguments['status'], arguments['summary']
        if not isinstance(status, str) or status not in {'success', 'failure', 'stuck'}:
            raise ValueError('Invalid finish status')
        if not isinstance(summary, str):
            raise TypeError('summary must be a string')
        with self._state:
            if self._reason is not None:
                raise RuntimeError('Episode is closing')
            self._finish = {'status': status, 'summary': summary}
            self._reason = 'finished'
            self.terminal.set()
        return {'ok': True, 'status': status, 'summary': summary}

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> RobotResult:
        with self._serial:
            self.expire_deadline()
            with self._state:
                if self._reason is not None:
                    return RobotResult({'error': 'RuntimeError: Episode is terminal',
                                        'episode': {'id': self.episode_id, 'terminal': True,
                                                    'reason': self._reason}})
                self._active = name == 'robot_call'
            images: list[bytes] = []
            record_start = len(self.robo._ledger)
            try:
                if self._backend_terminal():
                    raise EpisodeFinished('backend_terminal')
                payload = self._invoke(name, arguments)
                cameras = self.robo._take_show_requests()
                if name == 'robot_call' and arguments.get('method') == 'show':
                    for camera in cameras:
                        images.append(_png(self.robo.image(camera,
                                                          resolution=self.robo.SHOW_RESOLUTION)))
                live_done = (name == 'robot_get' and arguments.get('property') == 'done'
                             and payload.get('value') is True)
                if name != 'finish' and (live_done or self._backend_terminal()):
                    self.close_admission('backend_terminal')
            except EpisodeFinished:
                self.close_admission('backend_terminal')
                payload = {'error': 'EpisodeFinished: Episode is terminal'}
            except Exception as exc:
                payload = {'error': f'{type(exc).__name__}: {exc}'}
            except BaseException as exc:
                self.errors.append(f'worker: {type(exc).__name__}: {exc}')
                self.close_admission()
                payload = {'error': f'{type(exc).__name__}: Robot worker stopped'}
            finally:
                # Never carry a failed show request into a later call.
                self.robo._take_show_requests()
                if any(record.stateful and not record.ok
                       for record in self.robo._ledger.records[record_start:]):
                    self.uncertain_effects = True
                with self._state:
                    self._active = False
            payload['episode'] = self.episode
            snapshot = self._snapshots.after_action(record_start, error=payload.get('error'))
            if snapshot is not None:
                payload['system1_snapshot'] = snapshot
            self.calls += 1
            if self.out_dir is not None:
                try:
                    record = {'index': self.calls, 'tool': name, 'arguments': arguments,
                              'error': payload.get('error'), 'episode': payload['episode']}
                    with (self.out_dir / 'tool-calls.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(canonical_json(record) + '\n')
                except Exception as exc:
                    self.errors.append(f'tool trace: {type(exc).__name__}: {exc}')
                    self.uncertain_effects = True
                    self.close_admission()
                    payload['episode'] = self.episode
            return RobotResult(payload, images)


class _RateLimitServer(socketserver.ThreadingUnixStreamServer):
    '''A PID-bound, credential-authenticated host channel, never an MCP surface.

    Claim runs before inference. SO_PEERCRED is kernel supplied: Node policy
    subprocesses cannot reuse the host's claim even if they learn its token.
    '''
    daemon_threads = True

    def __init__(self, surface: RobotSurface, secret: str):
        self.surface, self.secret = surface, secret
        self.owner_pid: int | None = None
        self.claim_lock = threading.Lock()
        self.address = '\0pyrualean-rate-limit-' + surface.episode_id
        super().__init__(self.address, _RateLimitHandler)

    def dispatch(self, peer_pid: int, request: Any) -> dict[str, Any]:
        if (not isinstance(request, dict)
                or not {'episode_id', 'token', 'operation'} <= set(request)
                or request['episode_id'] != self.surface.episode_id
                or not isinstance(request['token'], str)
                or not hmac.compare_digest(request['token'].encode(), self.secret.encode())):
            raise ValueError('Unauthorized')
        if (request['operation'] != 'observe_snapshot'
                and set(request) != {'episode_id', 'token', 'operation'}):
            raise ValueError('Invalid control request')
        with self.claim_lock:
            if request['operation'] == 'claim' and self.owner_pid is None:
                self.owner_pid = peer_pid
            if self.owner_pid != peer_pid:
                raise ValueError('Unauthorized')
        if request['operation'] == 'observe_snapshot':
            return snapshot_request(self.surface, request)
        return self.surface.rate_limit_control(request['operation'])


class _RateLimitHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(5)
        try:
            peer_pid, _, _ = struct.unpack('3i', self.request.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i')))
            data = self.rfile.readline(4097)
            if len(data) > 4096 or not data.endswith(b'\n'):
                raise ValueError('Invalid control request')
            result = self.server.dispatch(peer_pid, json.loads(data))
        except (ValueError, TypeError, KeyError, OSError):
            result = {'ok': False}
        self.wfile.write((canonical_json(result) + '\n').encode())


def _prompt(adapter: Any, card: Any, primitives: str, max_turns: int, budget_s: float) -> str:
    contract = f'''# Native programmatic robot control
Protocol: {PROTOCOL}. Use the official native JavaScript PTC executor and its
generated SDK bindings. robot_call takes method, args and kwargs; robot_get reads
a documented property. Python signatures below describe the Robot API, not a
Python execution tool. Do not invoke Python, shell, another agent or external
network tools. Arrays and dataclasses are complete JSON values, bytes are
base64 objects, and nonfinite values are strings NaN/Infinity/-Infinity.
Check errors before using values. An episode.terminal response ends admission.

Only an explicit robot_call of show returns display image blocks. Ordinary
actions do not attach images; image and world_map return arrays for calculations.
Do not print base64 image data to the planner. The initial images are attachments.
Budget: {max_turns} model generations, {budget_s:g} seconds,
{card.max_env_steps} simulator steps. Call finish with status success, failure or
stuck and a summary when finished. The declaration does not determine the
benchmark verdict. Never reset the environment or inspect other episodes,
credentials, simulator source or task-definition files.'''
    knowledge_primitives = primitives if adapter.robot_cls.VLA_PRIMITIVES else 'full'
    return '\n\n'.join([
        contract, card.render(), api_reference(adapter.robot_cls, primitives=primitives),
        knowledge_text(adapter.knowledge, primitives=knowledge_primitives),
    ])


def _cells_contract(adapter: Any, card: Any, primitives: str) -> str:
    '''Keep the Python-cells framing, adapting only incompatible executor claims.'''
    words = arms.robot_words(adapter, primitives)
    # Keep each adapter's camera examples, but only show attaches MCP images.
    words['show_examples'] = re.sub(
        r'`robo\.(?:show|image)\(([^()]*)\)`',
        lambda match: ('`await tools.mcp__pyrualean__robot_call('
                       '{method: "show", args: [' + match[1] + '], kwargs: {}})`'),
        words['show_examples'],
    )
    feedback = arms.FEEDBACK_NOTES['cells']['pure'].replace(
        'stdout, stderr, the exception if any, and the value of a trailing expression.',
        'console output and the exception if any.',
    ).replace(
        '`print(robo.state())`',
        '`console.log(await tools.mcp__pyrualean__robot_call('
        '{method: "state", args: [], kwargs: {}}))`',
    )
    images = arms.IMAGE_NOTES['on-demand'].replace(
        'to see a current camera view, or '
        '`display(image)` to show any image array you built (a crop, an '
        'overlay, a picture you kept in memory), when you need to look before ',
        'to see a current camera view when you need to look before ',
    ).format(show_examples=words['show_examples'])
    contract = arms.CELLS_CONTRACT.replace(
        '''`python(code)`.  Each call executes your code in a persistent Python session
(like a notebook): `robo` (a `{cls}` bound to the live simulator{svc_nl}), `np`, `math`, `time`,
`log(value)` and `display(image)` are predefined, and every variable,
function or import you create stays
available in later calls: helpers you define once can be called directly in
any later call, without re-defining or re-importing them.''',
        '''`run_code`.  Each call executes your code in a fresh TypeScript program.
`robo` is a `{cls}` bound to the live simulator{svc_nl}; call its methods through
`await tools.mcp__pyrualean__robot_call({{method, args, kwargs}})` and read its
properties through `await tools.mcp__pyrualean__robot_get({{property}})`.
Nothing persists between calls: helpers must be re-defined in each program.''',
    ).replace(
        '''The session is sandboxed: you may import `numpy`, `math`, `time`, `json`,
`re`, `PIL` and other pure-computation modules, but not `os`, `sys`,
`subprocess`, `pathlib` or networking, and `open` only works inside your
workspace; code that reaches for Python internals (`__globals__`,
`__subclasses__`, ...) is refused.''',
        '''Programs run in a sandbox: use TypeScript for pure computation, not
Python imports, NumPy, shell, networking or filesystem writes.
Python signatures in the API reference describe `robo`; results come back as complete JSON values (dataclasses as objects, arrays as nested lists, bytes as base64 objects, nonfinite numbers as strings).''',
    ).replace(
        '''Your working directory is a scratch workspace: you may keep notes or helper
files there.  Do not read files outside it and do not use the shell to reach
the simulator; every action goes through `python`.''',
        '''Your working directory is read-only: you cannot keep notes or helper
files there.  Do not read files outside it and do not use the shell to reach
the simulator; every action goes through `run_code`.''',
    )
    scoring_head, scoring_tail = arms.SCORING_NOTES['live']['cells']
    return contract.format(
        feedback_note=feedback, image_note=images,
        scoring_head=scoring_head, scoring_tail=scoring_tail,
        ending_note=arms.ENDING_NOTES['calls'].format(
            tool='run_code', max_env_steps=card.max_env_steps,
        ),
        **words,
    )


def render_prompt(adapter: Any, card: Any, primitives: str, max_turns: int,
                  budget_s: float, style: str = 'native') -> str:
    '''Render either style offline, without booting a robot or changing its surface.

    Native is the original prompt byte-for-byte. Cells retains the calls-budget
    framing (no numeric call allowance or wall-clock note), with no guide append.
    '''
    if style == 'native':
        return _prompt(adapter, card, primitives, max_turns, budget_s)
    if style != 'cells':
        raise ValueError('Unknown prompt style')
    knowledge_primitives = primitives if adapter.robot_cls.VLA_PRIMITIVES else 'full'
    return '\n\n'.join([
        _cells_contract(adapter, card, primitives).rstrip(),
        '# API reference (the `robo` object)\n\n'
        + api_reference(adapter.robot_cls, primitives=primitives),
        knowledge_text(adapter.knowledge, primitives=knowledge_primitives).strip(),
        card.render(),
    ])


class RobotService:
    '''Own the resources returned by a host, not an externally supplied bridge/session.

    ``start`` boots once and publishes readiness; ``wait`` waits for finish, a
    backend terminal call, or the pause-aware deadline, then returns ``close``'s result.
    ``close`` is idempotent and drains before conclusion, snapshots and teardown.
    '''

    def __init__(self, cell: Any, out_dir: str | Path, *, robot: str = 'libero',
                 primitives: str = 'full', budget_s: float = 300.0, max_turns: int = 30,
                 token_env: str = TOKEN_ENV, host: str = '127.0.0.1', port: int = 0,
                 rpent_root: str | None = None, boot_options: dict[str, Any] | None = None,
                 prompt_style: str = 'native', absolute_deadline_ms: int | None = None):
        if primitives not in PRIMITIVE_SETS:
            raise ValueError('Unknown primitive set')
        if prompt_style not in PROMPT_STYLES:
            raise ValueError('Unknown prompt style')
        if robot in {'robodojo_xpl', 'robodojo_xpl_rgb'} and primitives != 'no-vla':
            raise ValueError('The official RoboDojo hosts require --primitives no-vla')
        if not math.isfinite(budget_s) or budget_s <= 0:
            raise ValueError('budget_s must be positive and finite')
        if absolute_deadline_ms is not None and (type(absolute_deadline_ms) is not int or absolute_deadline_ms <= 0):
            raise ValueError('absolute_deadline_ms must be a positive epoch millisecond integer')
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns <= 0:
            raise ValueError('max_turns must be a positive integer')
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', token_env):
            raise ValueError('token_env must be an environment variable name')
        host = '127.0.0.1' if host == 'localhost' else host
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError('Robot MCP must bind to a loopback address')
        if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
            raise ValueError('Invalid MCP port')
        self.cell, self.robot, self.primitives = cell, robot, primitives
        self.prompt_style = prompt_style
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.budget_s, self.max_turns = budget_s, max_turns
        self.absolute_deadline_ms = absolute_deadline_ms
        self.token_env, self.host, self.port = token_env, host, port
        self.rpent_root, self.boot_options = rpent_root, dict(boot_options or {})
        self.episode_id = uuid.uuid4().hex
        self.ledger = Ledger()
        self.surface: RobotSurface | None = None
        self.backend: Any = None
        self.toolkit: Any = None
        self.daemons: list[Any] = []
        self.server: ArmMcpServer | None = None
        self.ready: dict[str, Any] | None = None
        self.errors: list[str] = []
        self._secret = ''
        self._result: dict[str, Any] | None = None
        self._close_lock = threading.Lock()
        self._watcher: threading.Thread | None = None
        self._rate_limit_server: _RateLimitServer | None = None
        self._rate_limit_thread: threading.Thread | None = None
        self._started = False
        self._started_at_ms: int | None = None
        self._stop_requested = False
        self._closing = False
        self._startup_cleanup_errors: list[str] = []

    def _error(self, where: str, exc: BaseException) -> str:
        text = f'{where}: {type(exc).__name__}: {exc}'
        return text.replace(self._secret, '[redacted]') if self._secret else text

    def start(self, ready_file: str | Path) -> dict[str, Any]:
        if self._started:
            raise RuntimeError('Robot service cannot be restarted or replayed')
        secret = os.environ.get(self.token_env, '')
        if not secret or any(ord(char) <= 32 or ord(char) >= 127 for char in secret):
            raise ValueError('Supply a nonempty printable ASCII Robot token through token_env')
        self._secret = secret
        ready_path = Path(ready_file).expanduser().resolve()
        workspace = self.out_dir / 'workspace'
        if ready_path == workspace or workspace in ready_path.parents:
            raise ValueError('Ready document must be outside the policy workspace')
        if ready_path.exists():
            raise FileExistsError('Ready file already exists; use a fresh episode path')
        if any((self.out_dir / name).exists() for name in
               ('result.json', 'card.json', 'tool-calls.jsonl', 'surface-contract.json')):
            raise FileExistsError('Output directory contains an earlier episode')
        self.out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._started, self._started_at_ms = True, int(time.time() * 1000)
        try:
            adapter = get_adapter(self.robot)
            host = adapter.host_module()
            options = dict(self.boot_options)
            if 'vla_enabled' in inspect.signature(host.boot).parameters:
                options['vla_enabled'] = self.primitives == 'full'
            # Simulator/VLA children need no copy of the MCP credential. The
            # launcher's separate environment retains it for the official host.
            inherited_token = os.environ.pop(self.token_env, None)
            try:
                from contextlib import nullcontext

                from .hosts.common import preserve_rpent_cuda_allocation

                allocation = (preserve_rpent_cuda_allocation(self.rpent_root)
                              if adapter.host.startswith('pyrualean.hosts.rpent_')
                              else nullcontext())
                with allocation:
                    self.toolkit, self.daemons = host.boot(
                        self.cell, self.out_dir, rpent_root=self.rpent_root, **options
                    )
            finally:
                if inherited_token is not None:
                    os.environ[self.token_env] = inherited_token
            factory = getattr(host, 'make_backend', None)
            self.backend = factory(self.toolkit) if callable(factory) else RpentBackend(self.toolkit)
            robo = adapter.robot_cls(self.backend, ledger=self.ledger, primitives=self.primitives)
            self.surface = RobotSurface(robo, episode_id=self.episode_id,
                                        primitives=self.primitives, out_dir=self.out_dir,
                                        prompt_style=self.prompt_style)
            card = host.dump_card(self.toolkit, self.cell, self.out_dir)
            images = []
            for path in card.images.values():
                image = _png(Path(path).read_bytes())
                images.append({'mimeType': 'image/png',
                               'data': base64.b64encode(image).decode('ascii'),
                               'sha256': hashlib.sha256(image).hexdigest()})
            prompt = render_prompt(adapter, card, self.primitives, self.max_turns,
                                   self.budget_s, self.prompt_style)
            metadata = self.surface.metadata
            _atomic_json(self.out_dir / 'surface-contract.json', metadata)
            self.server = ArmMcpServer(self.surface, host=self.host, port=self.port, token=secret)
            url = self.server.start()
            self.surface.set_deadline(self.budget_s, self.absolute_deadline_ms)
            deadline_ms = self.surface._deadline_epoch_ms
            self._rate_limit_server = _RateLimitServer(self.surface, secret)
            self._rate_limit_thread = threading.Thread(
                target=self._rate_limit_server.serve_forever, kwargs={'poll_interval': 0.05},
                daemon=True, name='robot-rate-limit-control')
            self._rate_limit_thread.start()
            document = {
                'schema': READY_SCHEMA, 'episode_id': self.episode_id, 'mcp_url': url,
                'token_env': self.token_env, 'robot': self.robot, 'primitives': self.primitives,
                **metadata, 'prompt': prompt, 'images': images, 'deadline_ms': deadline_ms,
                'max_turns': self.max_turns, 'out_dir': str(self.out_dir),
                'absolute_deadline_ms': self.absolute_deadline_ms or deadline_ms,
                'rate_limit_control_socket': '@' + self._rate_limit_server.address[1:],
            }
            if self.prompt_style == 'cells':
                document['prompt_style'] = 'cells'
            _atomic_json(ready_path, document)
            self.ready = document
            self._watcher = threading.Thread(target=self._watch_deadline, daemon=True,
                                             name='robot-deadline')
            self._watcher.start()
            return copy.deepcopy(document)
        except BaseException as exc:
            self.errors.append(self._error('startup', exc))
            self._startup_cleanup_errors.extend(getattr(exc, 'cleanup_errors', []))
            self.close('closing')
            raise

    def _watch_deadline(self) -> None:
        assert self.surface is not None
        while not self.surface.terminal.is_set():
            remaining = self.surface.expire_deadline()
            if remaining is None:
                return
            self.surface.terminal.wait(remaining)

    def wait(self) -> dict[str, Any]:
        if self.ready is None or self.surface is None:
            raise RuntimeError('Robot service is not ready')
        while not self.surface.terminal.wait(0.1):
            if self._stop_requested:
                self.surface.cancel()
        return self.close()

    def close(self, reason: str = 'cancelled') -> dict[str, Any]:
        with self._close_lock:
            if self._result is not None:
                return copy.deepcopy(self._result)
            if not self._started:
                raise RuntimeError('Robot service has not been started')
            surface = self.surface
            self._closing = True
            if surface is not None:
                surface.cancel(reason)
                surface.close_admission(reason)
                surface.drain()
                if self._watcher is not None and self._watcher is not threading.current_thread():
                    self._watcher.join()
            if self._rate_limit_server is not None:
                if self._rate_limit_thread is not None and self._rate_limit_thread.is_alive():
                    self._rate_limit_server.shutdown()
                self._rate_limit_server.server_close()
                if self._rate_limit_thread is not None and self._rate_limit_thread.ident is not None:
                    self._rate_limit_thread.join()
            cleanup_errors = list(self._startup_cleanup_errors)
            if surface is not None:
                cleanup_errors.extend(surface.cleanup_errors)
            if self.server is not None:
                try:
                    self.server.stop()
                except BaseException as exc:
                    cleanup_errors.append(self._error('mcp.stop', exc))
            success: bool | None = None
            steps: int | None = None
            if self.backend is not None and self.ready is not None:
                try:
                    conclude = getattr(self.backend, 'conclude', None)
                    if callable(conclude):
                        conclude()
                    verdict = getattr(self.backend, 'final_verdict', self.backend.solved)()
                    if verdict is not None and not isinstance(verdict, bool):
                        raise TypeError('Benchmark verdict must be boolean or unavailable')
                    success = verdict
                    if verdict is None:
                        self.errors.append('verdict: RuntimeError: No authoritative benchmark verdict')
                except BaseException as exc:
                    self.errors.append(self._error('verdict', exc))
                try:
                    steps = self.backend.env_steps()
                except BaseException as exc:
                    self.errors.append(self._error('env_steps', exc))
            if surface is not None:
                self.errors.extend(surface.errors)
            try:
                self.ledger.write_jsonl(self.out_dir / 'calls.jsonl')
            except BaseException as exc:
                self.errors.append(self._error('ledger', exc))
            cleanup_errors.extend(stop_all(self.toolkit, self.daemons))
            if self._secret:
                cleanup_errors = [error.replace(self._secret, '[redacted]')
                                  for error in cleanup_errors]
            terminal_reason = surface.episode['reason'] if surface is not None else reason
            status = ('error' if self.errors or cleanup_errors else
                      'rate_limit_unresolved' if surface and surface.rate_limit_unresolved else terminal_reason
                      if terminal_reason in {'cancelled', 'timeout'} else 'completed')
            result = {
                'schema': RESULT_SCHEMA, 'protocol': PROTOCOL, 'episode_id': self.episode_id,
                'robot': self.robot, 'primitives': self.primitives, 'status': status,
                'suite': getattr(self.cell, 'suite', None),
                'task': getattr(self.cell, 'task', None),
                'seed': getattr(self.cell, 'seed', None),
                'reason': terminal_reason, 'finish': surface.finish if surface else None,
                'environment_success': success, 'env_steps': steps,
                'calls': surface.calls if surface else 0,
                'stateful_calls': self.ledger.stateful_calls(),
                'uncertain_effects': surface.uncertain_effects if surface else False,
                'errors': self.errors, 'cleanup_errors': cleanup_errors,
                'cleanup_complete': not cleanup_errors,
                'started_at_ms': self._started_at_ms, 'ended_at_ms': int(time.time() * 1000),
                'deadline_ms': self.ready['deadline_ms'] if self.ready else None,
                'absolute_deadline_ms': self.ready['absolute_deadline_ms'] if self.ready else self.absolute_deadline_ms,
                'rate_limit_pause_ms': surface.rate_limit_pause_ms if surface else 0,
                'rate_limited_attempts': surface.rate_limited_attempts if surface else 0,
                'rate_limit_unresolved': surface.rate_limit_unresolved if surface else False,
                'effective_deadline_ms': min(self.ready['absolute_deadline_ms'],
                    self.ready['deadline_ms'] + surface.rate_limit_pause_ms) if self.ready and surface else None,
                'max_turns': self.max_turns, 'out_dir': str(self.out_dir),
                **(surface.metadata if surface else {}),
            }
            _atomic_json(self.out_dir / 'result.json', result)
            self._result = result
            return copy.deepcopy(result)


class _ServiceParser(argparse.ArgumentParser):
    _host_arguments = False

    def add_argument(self, *args: Any, **kwargs: Any) -> Any:
        # Host connection addresses are distinct from the authenticated MCP listener.
        if self._host_arguments:
            args = tuple('--bridge-' + arg[2:] if arg in {'--host', '--port'} else arg
                         for arg in args)
        return super().add_argument(*args, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    '''Parse shared service flags plus the selected host's actual startup/cell flags.'''
    preliminary = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    preliminary.add_argument('--robot', choices=ROBOTS, default='libero')
    selected, _ = preliminary.parse_known_args(argv)
    host = get_adapter(selected.robot).host_module()
    parser = _ServiceParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--robot', choices=ROBOTS, default='libero')
    host.add_cell_args(parser)
    parser._host_arguments = True
    host.add_boot_args(parser)
    parser._host_arguments = False
    if selected.robot == 'robocoliseum':
        parser.add_argument('--max-episode-steps', type=int, default=200)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ready-file', required=True, type=Path)
    parser.add_argument('--primitives', choices=PRIMITIVE_SETS, default='full')
    parser.add_argument('--prompt-style', choices=PROMPT_STYLES, default='native')
    parser.add_argument('--budget-s', type=float, default=300.0)
    parser.add_argument('--absolute-deadline-ms', type=int)
    parser.add_argument('--max-turns', type=int, default=30)
    parser.add_argument('--token-env', default=TOKEN_ENV)
    parser.add_argument('--host', default='127.0.0.1', help='loopback MCP listener address')
    parser.add_argument('--port', type=int, default=0, help='MCP port; 0 selects an unused port')
    parser.add_argument('--rpent-root')
    parser.add_argument('--env-only', action='store_true',
                        help='explicitly omit learned services; not implied by no-vla')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    host = get_adapter(args.robot).host_module()
    host_args = copy.copy(args)
    if hasattr(args, 'bridge_host'):
        host_args.host, host_args.port = args.bridge_host, args.bridge_port
    options = host.boot_options(host_args)
    options['env_only'] = args.env_only
    service: RobotService | None = None
    previous: dict[int, Any] = {}

    def interrupt(signum: int, frame: Any) -> None:
        # Do not acquire locks or wait for workers inside a Python signal
        # handler: it may interrupt the main thread while it holds that lock.
        if service is not None and service._closing:
            return
        if service is None or service.ready is None:
            raise KeyboardInterrupt
        service._stop_requested = True

    try:
        service = RobotService(
            host.cell_from_args(args), args.out, robot=args.robot, primitives=args.primitives,
            budget_s=args.budget_s, max_turns=args.max_turns, token_env=args.token_env,
            host=args.host, port=args.port, rpent_root=args.rpent_root, boot_options=options,
            prompt_style=args.prompt_style,
            absolute_deadline_ms=args.absolute_deadline_ms,
        )
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, interrupt)
        service.start(args.ready_file)
        result = service.wait()
        return 1 if result['status'] == 'error' else 0
    except (Exception, KeyboardInterrupt) as exc:
        message = (service._error('robot service', exc) if service is not None
                   else f'robot service: {type(exc).__name__}: {exc}')
        print(message, file=sys.stderr)
        if service is not None and service._started:
            service.close()
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
