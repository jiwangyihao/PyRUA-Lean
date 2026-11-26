"""Private, opt-in observations of recorded robot actions.

Only ``after_action`` runs under the surface's robot lock. It freezes the
already-recorded state and its absolute step index; a single lazy daemon reads
that step's artifacts or negotiated backend snapshots and encodes RGB off the
action path. Neither observers nor image encoding acquire the robot lock, call a
policy tool, or consume show().
Timeouts abandon results, not robot actions. A stalled artifact read occupies at
most one worker per surface, never an unbounded chain of replacement workers.
"""

from __future__ import annotations

import base64
import copy
import io
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from ._backend import EpisodeFinished, raise_for_error, unwrap

MAX_IMAGES = 3
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = MAX_IMAGES * MAX_IMAGE_BYTES
MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_SOURCE_PIXELS = 16 * 1024 * 1024
MAX_CACHED_ACTIONS = 8
_FORMATS = {'image/png': 'PNG', 'image/jpeg': 'JPEG', 'image/webp': 'WEBP'}


@dataclass(frozen=True)
class SnapshotOptions:
    cameras: tuple[str, ...]
    resolution: str = 'low'
    format: str = 'image/jpeg'
    jpeg_quality: int = 75
    max_images: int = 2
    max_image_bytes: int = MAX_IMAGE_BYTES
    capture_timeout_ms: int = 2000
    mode: str = 'vision'

    @classmethod
    def parse(cls, value: Any, available: tuple[str, ...]) -> SnapshotOptions:
        if not isinstance(value, dict) or set(value) - {
            'cameras', 'resolution', 'format', 'jpegQuality', 'maxImages',
            'maxImageBytes', 'captureTimeoutMs', 'mode',
        }:
            raise ValueError('Invalid snapshot options')
        mode = value.get('mode', 'vision')
        if mode not in ('text', 'vision'):
            raise ValueError('Invalid snapshot mode')

        def integer(key: str, default: int, maximum: int) -> int:
            result = value.get(key, default)
            if type(result) is not int or not 1 <= result <= maximum:
                raise ValueError(f'Invalid snapshot {key}')
            return result

        count = integer('maxImages', 2, MAX_IMAGES)
        cameras = value.get('cameras')
        if cameras is None:
            # Preserve the adapter's main view, preferring one wrist/hand view
            # next when present, without encoding any environment camera names.
            preferred = list(available[:1])
            preferred.extend(name for name in available[1:]
                             if any(part in name.lower() for part in ('wrist', 'hand')))
            preferred.extend(name for name in available if name not in preferred)
            cameras = preferred[:count]
        if (not isinstance(cameras, list) or len(cameras) > count
                or any(not isinstance(name, str) or not name
                       or mode == 'vision' and name not in available for name in cameras)
                or len(set(cameras)) != len(cameras)):
            raise ValueError('Invalid snapshot cameras')
        resolution = value.get('resolution', 'low')
        mime = value.get('format', 'image/jpeg')
        if resolution not in ('low', 'medium', 'high') or not isinstance(mime, str) or mime not in _FORMATS:
            raise ValueError('Invalid snapshot resolution or MIME type')
        return cls(tuple(cameras) if mode == 'vision' else (), resolution, mime,
                   integer('jpegQuality', 75, 100), count,
                   integer('maxImageBytes', MAX_IMAGE_BYTES, MAX_IMAGE_BYTES),
                   integer('captureTimeoutMs', 2000, 10000), mode)


@dataclass
class _Snapshot:
    program: int
    sequence: int
    options: SnapshotOptions
    state: Any
    step: int | None
    deadline: float
    images: tuple[dict[str, str], ...] = ()
    note: str | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    state_reader: Callable[[], Any] | None = None
    state_ready: threading.Event = field(default_factory=threading.Event)


def _encode_rgb(data: bytes, options: SnapshotOptions) -> bytes:
    from PIL import Image

    if not isinstance(data, bytes) or len(data) > MAX_SOURCE_BYTES:
        raise ValueError('Recorded image exceeds the source byte limit')
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > MAX_SOURCE_PIXELS:
            raise ValueError('Recorded image exceeds the source pixel limit')
        image = source.convert('RGB')
    size = {'low': 256, 'medium': 384, 'high': 2048}[options.resolution]
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    kwargs = {'quality': options.jpeg_quality} if options.format != 'image/png' else {}
    image.save(buffer, format=_FORMATS[options.format], **kwargs)
    data = buffer.getvalue()
    if len(data) > options.max_image_bytes:
        raise ValueError('Encoded image exceeds maxImageBytes')
    return data


class SnapshotCache:
    """Bounded action-indexed snapshots, disabled until observe_snapshot opts in."""

    def __init__(self, robo: Any, serialize: Callable[[Any], Any]):
        self.robo, self._serialize = robo, serialize
        self.available: tuple[str, ...] = ()
        self._snapshot_cameras: tuple[str, ...] = ()
        self._cameras_discovered = False
        self._condition = threading.Condition()
        self._options: SnapshotOptions | None = None
        self._records: OrderedDict[int, _Snapshot] = OrderedDict()
        self._pending: OrderedDict[int, _Snapshot] = OrderedDict()
        self._worker: threading.Thread | None = None
        self._sequence = 0
        self._program = 0
        self._closed = False

    def _discover_cameras(self) -> tuple[str, ...]:
        declared = getattr(self.robo, 'CAMERAS', ())
        artifacts = getattr(self.robo, 'IMAGE_ARTIFACTS', {})
        available = tuple(dict.fromkeys(
            [name for name in declared if isinstance(name, str)]
            + [key[0] for key in artifacts if isinstance(key, tuple) and len(key) == 2]
        ))
        extra = getattr(self.robo._backend, 'snapshot_cameras', ())
        if (not isinstance(extra, tuple)
                or any(not isinstance(name, str) or not name or name in available for name in extra)
                or len(set(extra)) != len(extra)
                or extra and not callable(getattr(self.robo._backend, 'snapshot_image', None))):
            raise ValueError('Invalid private backend snapshot cameras')
        self._snapshot_cameras = extra
        return available + extra

    @property
    def enabled(self) -> bool:
        return self._options is not None and not self._closed

    def after_action(self, record_start: int | None, *, program: int = 0,
                     error: str | None = None) -> dict[str, int] | None:
        """Freeze action evidence before the caller releases its serial lock."""
        if record_start is None:
            return None
        records = self.robo._ledger.records[record_start:]
        if not any(record.stateful for record in records):
            return None
        with self._condition:
            self._sequence += 1
            self._program = program
            sequence, options = self._sequence, self._options
        if options is None:
            return None
        note = None
        state, step = None, None
        try:
            state, step = self._freeze_state(self.robo._last_state)
            if error is not None or any(record.stateful and not record.ok for record in records):
                raise ValueError('Action failed; observation is not safe for admission')
        except (Exception, EpisodeFinished) as exc:
            note = f'Snapshot unavailable: {type(exc).__name__}: {exc}'
        record = _Snapshot(program, sequence, options, state, step,
                           time.monotonic() + options.capture_timeout_ms / 1000, note=note)
        record.state_ready.set()
        if note is not None or options.mode == 'text':
            record.ready.set()
        with self._condition:
            if self._closed or options != self._options:
                return {'program': program, 'sequence': sequence}
            self._publish_locked(record)
        return {'program': program, 'sequence': sequence}

    def _freeze_state(self, value: Any) -> tuple[Any, int]:
        state = self._serialize(value)
        step = state.get('step') if isinstance(state, dict) else None
        if type(step) is not int or step < 0:
            raise ValueError('Observation has no absolute recorded step')
        return state, step

    def _read_current_state(self) -> Any:
        # This is the backend's recorded-state reader, not a Robot/MCP tool:
        # no Robot ledger entry, simulation action, show request or budget use.
        tool = self.robo.STATE_TOOL
        payload, envelope = unwrap(self.robo._backend.execute_tool(tool, {'step': -1}), tool)
        observation = envelope if envelope is not None else payload
        raise_for_error(tool, observation)
        return self.robo._state_from_envelope(observation)

    def capture_final(self, program: int) -> None:
        """Freeze a fresh final state while program_end holds its serial barrier.

        The bounded wait covers the actual state read, not image encoding. A
        late or stuck read is invalidated before releasing the barrier, so it
        cannot publish a later program's state as this program's evidence.
        """
        with self._condition:
            if self._options is None or self._closed:
                return
            latest = self._records.get(self._sequence)
            if latest is not None and latest.program == program:
                return
            self._sequence += 1
            self._program = program
            record = _Snapshot(program, self._sequence, self._options, None, None,
                               time.monotonic() + self._options.capture_timeout_ms / 1000,
                               state_reader=self._read_current_state)
            self._publish_locked(record)
        record.state_ready.wait(max(0, record.deadline - time.monotonic()))
        with self._condition:
            if not record.state_ready.is_set():
                record.note = 'Snapshot unavailable: TimeoutError: Final recorded-state capture timed out'
                record.ready.set()
                record.state_ready.set()

    def _publish_locked(self, record: _Snapshot) -> None:
        self._records[record.sequence] = record
        if not record.ready.is_set():
            self._pending[record.sequence] = record
        while len(self._records) > MAX_CACHED_ACTIONS:
            key, removed = self._records.popitem(last=False)
            self._pending.pop(key, None)
            if not removed.ready.is_set():
                removed.note = 'Snapshot expired from the bounded action cache'
                removed.ready.set()
                removed.state_ready.set()
        if self._pending and self._worker is None:
            self._worker = threading.Thread(target=self._run, daemon=True,
                                            name='robot-observation-cache')
            self._worker.start()
        self._condition.notify_all()

    def _artifact_name(self, camera: str, options: SnapshotOptions) -> str:
        artifacts = self.robo.IMAGE_ARTIFACTS
        for resolution in dict.fromkeys((options.resolution, 'high', 'medium', 'low')):
            name = artifacts.get((camera, resolution))
            if isinstance(name, str):
                return name
        raise ValueError(f'No recorded RGB artifact for camera {camera!r}')

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or bool(self._pending))
                if self._closed:
                    return
                _, record = self._pending.popitem(last=False)
            images: list[dict[str, str]] = []
            note = None
            total = 0
            try:
                if time.monotonic() >= record.deadline or record.ready.is_set():
                    raise TimeoutError('Snapshot capture timed out')
                if record.state_reader is not None:
                    state, step = self._freeze_state(record.state_reader())
                    with self._condition:
                        if record.ready.is_set() or time.monotonic() >= record.deadline:
                            raise TimeoutError('Final recorded-state capture timed out')
                        record.state, record.step = state, step
                        record.state_reader = None
                        record.state_ready.set()
                if record.options.mode == 'vision' and not record.options.cameras:
                    raise ValueError('No recorded cameras are available')
                for camera in record.options.cameras:
                    if time.monotonic() >= record.deadline or record.ready.is_set():
                        raise TimeoutError('Snapshot capture timed out')
                    # Both sources are pinned before the action lock releases;
                    # the private interface never adds a public robot method.
                    if camera in self._snapshot_cameras:
                        source = self.robo._backend.snapshot_image(camera, step=record.step)
                    else:
                        source = self.robo._backend.artifact(
                            self._artifact_name(camera, record.options), step=record.step)
                    if record.ready.is_set():
                        break
                    if time.monotonic() >= record.deadline:
                        raise TimeoutError('Snapshot capture timed out')
                    data = _encode_rgb(source, record.options)
                    total += len(data)
                    if total > MAX_TOTAL_BYTES:
                        raise ValueError('Snapshot exceeds the total byte limit')
                    images.append({'name': camera, 'mimeType': record.options.format,
                                   'data': base64.b64encode(data).decode('ascii')})
                if time.monotonic() >= record.deadline:
                    raise TimeoutError('Snapshot capture timed out')
            except (Exception, EpisodeFinished) as exc:
                note = f'Snapshot unavailable: {type(exc).__name__}: {exc}'
                images = []
            with self._condition:
                # A timeout, eviction or close may have already settled it.
                if not record.ready.is_set():
                    record.images, record.note = tuple(images), note
                    record.ready.set()
                    record.state_ready.set()

    def observe(self, *, episode_id: str, terminal: bool, options: Any = None,
                program: int | None = None, sequence: int | None = None) -> dict[str, Any]:
        if ((program is None) != (sequence is None)
                or program is not None and (type(program) is not int or program < 0
                                             or type(sequence) is not int or sequence < 1)):
            raise ValueError('Snapshot program and sequence must be paired nonnegative integers')
        with self._condition:
            parsed = None
            if options is not None or self._options is None:
                settings = options if options is not None else {}
                if not isinstance(settings, dict):
                    raise ValueError('Invalid snapshot options')
                mode = settings.get('mode', 'vision')
                if mode == 'vision' and not self._cameras_discovered and not self._closed:
                    self.available = self._discover_cameras()
                    self._cameras_discovered = True
                parsed = SnapshotOptions.parse(settings, self.available if mode == 'vision' else ())
            if not self._closed and parsed is not None:
                configured = parsed
                if self._options != configured:
                    for pending in self._records.values():
                        if not pending.ready.is_set():
                            pending.note = 'Snapshot settings changed before capture completed'
                            pending.ready.set()
                            pending.state_ready.set()
                    self._records.clear()
                    self._pending.clear()
                    self._options = configured
            selected = self._sequence if sequence is None else sequence
            record = self._records.get(selected)
            current_program = self._program if program is None else program
            response = dict(ok=True, episode_id=episode_id, terminal=terminal,
                            program=current_program, sequence=selected, images=[],
                            available_cameras=list(self.available) if self._options
                            and self._options.mode == 'vision' else [],
                            configured_cameras=list(self._options.cameras) if self._options else [])
            if record is None or record.program != current_program:
                response['note'] = ('Snapshot capture closed' if self._closed else
                                    'No cached snapshot for this action; capture starts after an action')
                return response
        # Only the observer waits, never the robot lock or the control acceptor.
        record.ready.wait(max(0, record.deadline - time.monotonic()))
        with self._condition:
            if not record.ready.is_set():
                record.note = 'Snapshot unavailable: TimeoutError: Snapshot capture timed out'
                record.ready.set()
                record.state_ready.set()
            state, images, note = record.state, record.images, record.note
        response['state'] = copy.deepcopy(state)
        response['images'] = [dict(image) for image in images]
        if note is not None:
            response['note'] = note
        return response

    def close(self) -> None:
        """Stop scheduling; never wait for a stuck read or tear down the backend."""
        with self._condition:
            self._closed = True
            self._pending.clear()
            for record in self._records.values():
                if not record.ready.is_set():
                    record.note = 'Snapshot capture closed'
                    record.ready.set()
                    record.state_ready.set()
            self._condition.notify_all()


def snapshot_request(surface: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Dispatch only after the enclosing server's token and peer-PID checks."""
    if set(request) - {'operation', 'episode_id', 'token', 'options', 'program', 'sequence'}:
        raise ValueError('Invalid snapshot request')
    if ('program' in request) != ('sequence' in request):
        raise ValueError('Snapshot program and sequence must be paired')
    if 'options' in request and not isinstance(request['options'], dict):
        raise ValueError('Invalid snapshot options')
    if 'program' in request and (type(request['program']) is not int or
                                 type(request['sequence']) is not int):
        raise ValueError('Invalid snapshot action identity')
    return surface.observe_snapshot(options=request.get('options'),
                                    program=request.get('program'), sequence=request.get('sequence'))
