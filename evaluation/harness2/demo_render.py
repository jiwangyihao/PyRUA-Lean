"""Faithful, local-only Chinese paired-take renderer (Pillow + ffmpeg/ffprobe).

Usage: demo_render.py PLAN_JSON OUTPUT.mp4 [--receipt PATH] [--font CJK_FONT]
Both outputs must be fresh. Acceptance filenames must start with acceptance-;
acceptance is explicitly a no-model engineering check, not a policy comparison.

Paths in plans are relative to the plan; image/evidence paths are relative to the
containing take. Times are integer node-monotonic nanoseconds, never RPC arrival
or simulator time. Each take has its own origin. All source elapsed time is mapped
continuously at one shared rate; an optional common focus interval runs at 1x.
Only past observed images are shown, without temporal interpolation or cropping.
The receipt includes source hashes, the exact rational replay map, selected-frame
runs, quantitative cards and live displayed values with units, ffprobe facts, and
an explicitly pending human visual-QA checklist.

Normalizer evidence contract (all modes):
  verification = {schema:"pyrua-demo-verification-v1", real_capture:true,
    clock:"node_monotonic_ns", capture:{path,sha256}, normal_model_run:false}
capture points to deployed frames.jsonl with sibling camera.json. Image hashes,
dimensions, camera-header episode/boot_id, native-operation clocks and all raw
in-range observations are checked. A first image carried to started_ns retains
capture_mono_ns <= started_ns; every other frame keeps its original timestamp.
Every event cites source:{path,sha256}; values are displayed only after event end.
Acceptance requires model/effort "none" and only action/disturbance events.

Formal modes set normal_model_run:true and cite verification.qualification with
{path,sha256}. Qualification schema is pyrua-demo-model-qualification-v1 with
matching episode/arm/task/seed/model/effort/boot_id/no_vla, started_ns/ended_ns
enclosing the take, qualified:true, environment_success:true,
host_status:"completed", transport_terminal:null, positive actual_requests and
stateful_calls, and source:{path,sha256} pointing to the raw result. That last
source path is relative to the qualification JSON. Native baseline receipts
(pyrua-demo-native-qualification-v1) are accepted with their original field names.
Full RLDX is eligible only for async_admission: both takes, their qualifications
and underlying results must bind the same exact rldx_profile (checkpoint manifest
SHA-256, max_chunks=40, action_steps_per_chunk=8, settle_patience=999). Native
original results instead bind the qualification's hashed launch and calls ledger
to the full robot's checkpoint configuration. Legacy no_vla:true is unchanged.
Full LIBERO Pi0.5/SAM3 is eligible only for evolution. Both takes and their
qualifications bind robot, suite, integer task/seed and the same pi05_profile;
the original baseline binds its hashed launch environment and native calls.
Harness qualification.bridge:{path,sha256}, relative to the qualification,
binds the recorded boot, actual Pi0.5 environment-step motion and clean successful
completion to the resulting host. LIBERO requires qualified successful cold and
warm runs; the existing no-VLA evolution outcome admissions are unchanged.
LIBERO also requires camera-coverage.json: a positive native final-observation
receipt matching the complete frames journal, not merely absence of an error log.
Formal event sources identify one exact record: source.pointer is an RFC6901
JSON pointer (default root); JSONL additionally needs a 1-based source.line.
The selected record must match episode, kind, start_ns, end_ns and value (including
absence). early_stop/admit/reuse/disturbance require source outcomes respectively
stopped/admitted/completed_hit/applied. Forks copy their source outcome explicitly.
Provided fork_id/artifact_id/version_sha256/fork_name/code_name must also match.
Both arms need measured main/action intervals. Async admission needs actual
foreground / prewrite-or-fork overlap and a completed physical continuation:
admit carries actual_judgment:true, execution_completed:true, run_id/call_id,
action_call_ids, action_spans, independent_physical_actions and execution_span
with raw refs. Handoffs become visible only at the source-bound host completion
execution_span.end_ns, never at dispatch or a bridge-clock endpoint.
An admission judgment alone is not an executed handoff.

Early-stop pairs need exactly one source-backed physical disturbance on each
side, with physical:true and identical disturbance_spec:{operation,target,
parameters,trigger}; operation/target are nonempty strings, parameters/trigger
nonempty objects. The harness stop must follow its applied disturbance.

Evolution segments declare phase:"cold" then one or more phase:"warm". Cold
requires at least two distinct fork_id values with outcome:"completed" and
positive interval overlap; each binds artifact_id and a lowercase 64-hex
version_sha256. Warm uses distinct seeds without changing task/model/effort and
requires outcome:"completed_hit", positive integer value, and artifact/version
identical to a completed cold fork. Normalized warm events carry that outcome.
Unsupported or hash-correct but mismatched formal records are rejected; these
additional formal gates do not alter the no-model engineering input contract.
Hashed provenance is attribution, not independent proof of a model's quality;
the receipt deliberately leaves human visual/evidence review pending.
Formal outros allocate at least four seconds per matched pair, with cold/warm
cards kept separate. All deltas are Harness minus Baseline for that pair only.
Unknown stop confirmation, invalidity, direct child wait or typed main output
tokens remain unknown, not zero. Executor-interruption feedback is not a physical
halt measurement. Interval unions/intersections exclude double-counted overlap.

No capture assets belong in this source directory. Rendering is opt-in; importing
this module does not invoke ffmpeg, inspect a robot, or make a network request.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

if __package__:
    from . import demo_metric_cards as metrics
    from . import demo_camera
    from . import libero_policy
else:
    import demo_metric_cards as metrics
    import demo_camera
    import libero_policy

NS = 1_000_000_000
FPS = 30
WIDTH, HEIGHT = 1920, 1080
MODES = {"acceptance", "early_stop", "async_admission", "evolution"}
KINDS = {"main", "action", "prewrite", "fork", "decision", "admit", "early_stop",
         "disturbance", "reuse", "tokens"}
LABELS = {"main": "主模型", "action": "动作", "prewrite": "预写", "fork": "分支",
          "decision": "决策", "admit": "接纳", "early_stop": "提前结束",
          "disturbance": "扰动", "reuse": "复用", "tokens": "token"}
COLORS = {"main": "#a2a9b7", "action": "#46cb83", "prewrite": "#58a6ff",
          "fork": "#58a6ff"}
PANEL_X = (24, 972)
PANEL_W = 924
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
)


class InputError(ValueError):
    """An input cannot support a faithful, attributable rendering."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InputError(message)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _bad_constant(value: str) -> None:
    raise InputError(f"Non-finite JSON number: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, parse_constant=_bad_constant, object_pairs_hook=_unique_object)
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def text(value: Any, name: str) -> str:
    require(isinstance(value, str) and bool(value.strip()), f"{name} must be nonempty text")
    require(all(ord(c) >= 32 for c in value), f"{name} contains control characters")
    return value


def integer(value: Any, name: str, minimum: int = 0) -> int:
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def number(value: Any, name: str, positive: bool = False) -> Fraction:
    require(type(value) in (int, float) and math.isfinite(value), f"{name} must be finite")
    result = Fraction(str(value))
    require(result > 0 if positive else result >= 0, f"{name} is out of range")
    return result


def local_path(parent: Path, value: Any, name: str) -> Path:
    raw = text(value, name)
    require("://" not in raw, f"{name} must be a local path")
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else parent / path).resolve(strict=True)


def ratio(value: Fraction | int) -> dict:
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator}


@dataclass(frozen=True)
class Frame:
    mono_ns: int
    capture_mono_ns: int
    main: Path
    wrist: Path
    main_sha256: str
    wrist_sha256: str
    main_size: tuple[int, int]
    wrist_size: tuple[int, int]


@dataclass(frozen=True)
class Event:
    index: int
    kind: str
    start_ns: int
    end_ns: int
    label: str
    value: int | float | None
    raw: dict


@dataclass
class Take:
    path: Path
    sha256: str
    raw: dict
    frames: list[Frame]
    events: list[Event]
    sources: list[dict] | None = None

    @property
    def started_ns(self) -> int:
        return self.raw["started_ns"]

    @property
    def duration_ns(self) -> int:
        return self.raw["ended_ns"] - self.started_ns


@dataclass(frozen=True)
class Span:
    source_start_ns: Fraction
    source_end_ns: Fraction
    rate: Fraction
    first_frame: int
    frame_count: int
    focus: bool = False

    def source_at(self, frame: int) -> Fraction:
        require(self.first_frame <= frame < self.first_frame + self.frame_count,
                "Frame outside replay span")
        return min(self.source_end_ns,
                   self.source_start_ns + Fraction((frame - self.first_frame) * NS, FPS) * self.rate)

    def receipt(self) -> dict:
        exact_seconds = (self.source_end_ns - self.source_start_ns) / NS / self.rate
        return {"first_frame": self.first_frame, "stop_frame_exclusive": self.first_frame + self.frame_count,
                "source_start_ns": ratio(self.source_start_ns), "source_end_ns": ratio(self.source_end_ns),
                "speed": ratio(self.rate), "focus": self.focus,
                "continuous_rule": "min(source_end_ns, source_start_ns + (frame-first_frame)*1e9/30*speed)",
                "rounding_hold_s": ratio(Fraction(self.frame_count, FPS) - exact_seconds)}


@dataclass
class Segment:
    title: str
    left: Take
    right: Take
    spans: list[Span]
    first_frame: int
    terminal_frame: int
    phase: str | None = None

    @property
    def duration_ns(self) -> int:
        return max(self.left.duration_ns, self.right.duration_ns)


@dataclass
class Plan:
    path: Path
    sha256: str
    raw: dict
    segments: list[Segment]
    intro_frames: int
    outro_frames: int
    frame_count: int


def make_spans(duration_ns: int, speed: Fraction, focus: Any,
               first_frame: int = 0) -> list[Span]:
    require(duration_ns > 0 and speed > 0, "Duration and playback speed must be positive")
    cuts = [(Fraction(0), Fraction(duration_ns), speed, False)]
    if focus is not None:
        require(isinstance(focus, list) and len(focus) == 2, "focus_s must be [start,end]")
        a, b = (number(value, "focus_s") * NS for value in focus)
        require(0 <= a < b <= duration_ns, "focus_s is outside the common source interval")
        cuts = [(Fraction(0), a, speed, False), (a, b, Fraction(1), True),
                (b, Fraction(duration_ns), speed, False)]
    result = []
    for start, end, rate, is_focus in cuts:
        if start == end:
            continue
        frames = math.ceil((end - start) * FPS / (NS * rate))
        result.append(Span(start, end, rate, first_frame, frames, is_focus))
        first_frame += frames
    return result


def observed_index(offsets_ns: list[int], elapsed_ns: Fraction | int) -> int:
    """-1 means no past observation: never borrow a future first frame."""
    return bisect_right(offsets_ns, elapsed_ns) - 1


def union_elapsed(events: list[Event], kind: str, started_ns: int,
                  elapsed_ns: Fraction | int) -> Fraction:
    """Per-kind union, not a sum that double-counts concurrent calls."""
    end = started_ns + elapsed_ns
    intervals = sorted((e.start_ns, min(e.end_ns, end)) for e in events
                       if e.kind == kind and e.start_ns < end and e.end_ns > e.start_ns)
    total, previous_end = Fraction(0), Fraction(started_ns)
    for a, b in intervals:
        total += max(Fraction(0), b - max(a, previous_end))
        previous_end = max(previous_end, b)
    return total


def current_elapsed(events: list[Event], kind: str, absolute_ns: Fraction | int) -> Fraction:
    intervals = sorted((e.start_ns, e.end_ns) for e in events if e.kind == kind and e.start_ns < e.end_ns)
    merged: list[list[int]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in merged:
        if a <= absolute_ns < b:
            return Fraction(absolute_ns - a)
    return Fraction(0)


def pack_lanes(events: list[Event]) -> tuple[dict[int, int], int]:
    ends: list[int] = []
    result = {}
    for event in sorted(events, key=lambda e: (e.start_ns, e.end_ns, e.index)):
        lane = next((i for i, end in enumerate(ends) if end <= event.start_ns), len(ends))
        end = max(event.start_ns + 1, event.end_ns)
        if lane == len(ends):
            ends.append(end)
        else:
            ends[lane] = end
        result[event.index] = lane
    return result, max(1, len(ends))


def validate_rldx_profile(value: Any) -> dict:
    limits = {"max_chunks": 40, "action_steps_per_chunk": 8, "settle_patience": 999}
    require(isinstance(value, dict) and set(value) == {"model_manifest_sha256", *limits},
            "RLDX needs the exact checkpoint/parameter profile")
    require(isinstance(value["model_manifest_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", value["model_manifest_sha256"]) is not None,
            "RLDX model_manifest_sha256 must be lowercase SHA-256")
    for key, expected in limits.items():
        require(type(value[key]) is int and value[key] == expected, f"RLDX profile mismatch: {key}")
    return value


def _libero_take(raw: dict) -> bool:
    return raw.get("robot") == "libero" or "pi05_profile" in raw


def _libero_identity(raw: dict) -> dict:
    require(raw.get("robot") == "libero" and raw.get("no_vla") is False,
            "LIBERO Pi0.5 requires robot:libero and no_vla:false")
    require("rldx_profile" not in raw, "Pi0.5 and RLDX profiles are mutually exclusive")
    text(raw.get("suite"), "LIBERO suite")
    integer(raw.get("task"), "LIBERO task")
    integer(raw.get("seed"), "LIBERO seed")
    try:
        return libero_policy.validate_libero_profile(raw.get("pi05_profile"))
    except ValueError as error:
        raise InputError(str(error)) from error


def validate_policy_pair(left: dict, right: dict, mode: str) -> None:
    require(type(left.get("no_vla")) is bool and type(right.get("no_vla")) is bool,
            "Every take must explicitly declare boolean no_vla")
    require(left["no_vla"] == right["no_vla"], "Pair mismatch: no_vla")
    if _libero_take(left) or _libero_take(right):
        require(mode == "evolution", "Full LIBERO Pi0.5 takes are only eligible for evolution")
        require(same_json(_libero_identity(left), _libero_identity(right)), "Pair mismatch: pi05_profile")
        for key in ("robot", "suite", "task", "seed"):
            require(same_json(left[key], right[key]), f"Pair mismatch: {key}")
    elif not left["no_vla"]:
        require(mode == "async_admission", "Full RLDX takes are only eligible for async_admission")
        require(same_json(validate_rldx_profile(left.get("rldx_profile")),
                          validate_rldx_profile(right.get("rldx_profile"))), "Pair mismatch: rldx_profile")


def policy_label(raw: dict) -> str:
    if raw["no_vla"]:
        return "no-VLA"
    return "Pi0.5 / SAM3 · LIBERO · 匹配检查点" if _libero_take(raw) else "RLDX · 匹配检查点 / 参数"


def load_take(path: Path) -> Take:
    from PIL import Image

    raw = read_json(path)
    require(raw.get("schema") == "pyrua-demo-take-v1", f"Wrong take schema: {path}")
    for key in ("episode", "arm", "model", "effort", "boot_id"):
        text(raw.get(key), key)
    require(raw["arm"] in {"baseline", "harness"}, "Unknown take arm")
    integer(raw.get("seed"), "seed")
    require(type(raw.get("no_vla")) is bool, "Every take must explicitly declare boolean no_vla")
    if _libero_take(raw):
        _libero_identity(raw)
    else:
        text(raw.get("task"), "task")
        if not raw["no_vla"]:
            validate_rldx_profile(raw.get("rldx_profile"))
    start = integer(raw.get("started_ns"), "started_ns")
    end = integer(raw.get("ended_ns"), "ended_ns")
    require(end > start, "Take must have a positive measured duration")
    frames_raw = raw.get("frames")
    require(isinstance(frames_raw, list) and bool(frames_raw), "Take requires observed camera pairs")
    frames = []
    previous = start - 1
    image_info = {}
    for item in frames_raw:
        require(isinstance(item, dict), "Invalid frame record")
        timestamp = integer(item.get("mono_ns"), "frame mono_ns")
        require(start <= timestamp <= end and timestamp > previous, "Frames must be ordered within the take")
        captured = integer(item.get("capture_mono_ns", timestamp), "capture_mono_ns")
        require(captured == timestamp or (not frames and timestamp == start and captured <= start),
                "Only the first past observation may be carried to the take boundary")
        paths = [local_path(path.parent, item.get(camera), camera) for camera in ("main", "wrist")]
        require(paths[0] != paths[1], "Main and wrist must be distinct camera image files")
        for image_path in paths:
            if image_path not in image_info:
                with Image.open(image_path) as image:
                    require(not getattr(image, "is_animated", False), "Frame assets must be still images")
                    require(image.width > 0 and image.height > 0, "Empty camera image")
                    size = image.size
                    image.verify()
                image_info[image_path] = (digest(image_path), size)
        frames.append(Frame(timestamp, captured, *paths, image_info[paths[0]][0], image_info[paths[1]][0],
                            image_info[paths[0]][1], image_info[paths[1]][1]))
        previous = timestamp
    events_raw = raw.get("events")
    require(isinstance(events_raw, list), "Take events must be a list (empty is allowed)")
    events = []
    for index, item in enumerate(events_raw):
        require(isinstance(item, dict) and item.get("kind") in KINDS, "Unknown event kind")
        a = integer(item.get("start_ns"), "event start_ns")
        b = integer(item.get("end_ns"), "event end_ns")
        require(start <= a <= b <= end, "Events must be measured within their take")
        label = text(item.get("label"), "event label")
        value = item.get("value")
        if value is not None:
            require(type(value) in (int, float) and math.isfinite(value), "Event value must be finite numeric")
        for key in ("code_name", "fork_name"):
            if key in item:
                text(item[key], key)
        events.append(Event(index, item["kind"], a, b, label, value, item))
    return Take(path, digest(path), raw, frames, events)


def load_plan(path: Path) -> Plan:
    path = path.resolve(strict=True)
    raw = read_json(path)
    require(raw.get("schema") == "pyrua-demo-edit-v1", "Wrong plan schema")
    require(raw.get("mode") in MODES, "Unknown plan mode")
    text(raw.get("title"), "title")
    require(type(raw.get("fps")) is int and raw["fps"] == FPS, "Only fps:30 is supported")
    speed = number(raw.get("speed"), "speed", positive=True)
    intro = math.ceil(number(raw.get("intro_s"), "intro_s") * FPS)
    outro = math.ceil(number(raw.get("outro_s"), "outro_s") * FPS)
    entries = raw.get("segments")
    require(isinstance(entries, list) and bool(entries), "Plan needs at least one paired segment")
    cursor, segments = intro, []
    for entry in entries:
        require(isinstance(entry, dict), "Invalid segment")
        title = text(entry.get("title"), "segment title")
        left = load_take(local_path(path.parent, entry.get("left"), "left"))
        right = load_take(local_path(path.parent, entry.get("right"), "right"))
        require(left.raw["arm"] == "baseline" and right.raw["arm"] == "harness",
                "Pair order must be baseline left, harness right")
        require(left.path != right.path and left.raw["episode"] != right.raw["episode"],
                "Pair requires two separate recorded takes")
        for key in ("task", "seed", "model", "effort", "no_vla"):
            require(left.raw[key] == right.raw[key], f"Pair mismatch: {key}")
        validate_policy_pair(left.raw, right.raw, raw["mode"])
        for take in (left, right):
            validate_evidence(take, raw["mode"])
        for camera in ("main_size", "wrist_size"):
            sizes = {getattr(frame, camera) for take in (left, right) for frame in take.frames}
            require(len(sizes) == 1, f"Pair must have stable matching {camera}")
        spans = make_spans(max(left.duration_ns, right.duration_ns), speed, entry.get("focus_s"), cursor)
        terminal = spans[-1].first_frame + spans[-1].frame_count
        segments.append(Segment(title, left, right, spans, cursor, terminal, entry.get("phase")))
        cursor = terminal + 1  # One explicit endpoint sample, not another interval of source time.
    if raw["mode"] != "acceptance":
        validate_formal_segments(segments, raw["mode"])
        require(outro >= 4 * FPS * len(segments), "Formal outro needs at least four seconds per paired metric card")
    return Plan(path, digest(path), raw, segments, intro, outro, cursor + outro)


def camera_box(x: int, camera: str) -> tuple[int, int, int, int]:
    return (x + 16, 226, x + 908, 626) if camera == "main" else (x + 16, 658, x + 304, 836)


def event_caption(event: Event, absolute_ns: Fraction | int) -> str:
    names = [event.raw[key] for key in ("fork_name", "code_name") if key in event.raw]
    caption = " · ".join(names + [event.label])
    if event.value is not None and event.end_ns <= absolute_ns:
        unit = event.raw.get("unit")
        if unit == "probability":
            measured = f"概率={event.value * 100:g}%"
        elif unit == "tokens" and event.raw.get("token_kind") == "output" and event.raw.get("value_scope") == "main":
            measured = f"主模型输出={event.value:g} token"
        elif unit == "calls" and event.kind == "reuse":
            measured = f"已完成调用={event.value:g} 次"
        else:
            measured = f"测量值={event.value:g} {unit or '（单位未知）'}"
        caption += " · " + measured
    return f"{LABELS[event.kind]} · {caption}"


class Painter:
    def __init__(self, plan: Plan, font_path: Path):
        from PIL import Image, ImageDraw, ImageFont

        self.Image, self.ImageDraw = Image, ImageDraw
        self.plan = plan
        self.fonts = {size: ImageFont.truetype(str(font_path), size) for size in (13, 16, 18, 20, 24, 28, 32, 40, 52)}
        masks = [self.fonts[24].getmask(c) for c in "工程验收无模型录制左右"]
        signatures = {(mask.size, bytes(mask)) for mask in masks}
        require(len(signatures) == len(masks), "Selected font lacks required distinct Chinese glyphs")
        self.offsets = {take.path: [f.mono_ns - take.started_ns for f in take.frames]
                        for segment in plan.segments for take in (segment.left, segment.right)}
        self.metrics = {} if self.acceptance else {
            take.path: metrics.TakeMetrics(take) for segment in plan.segments for take in (segment.left, segment.right)}
        self.metric_cards = [] if self.acceptance else [
            metrics.pair_card(self.metrics[segment.left.path], self.metrics[segment.right.path],
                              plan.raw["mode"], segment.phase, segment.title, segment.left.raw["seed"])
            for segment in plan.segments]
        if plan.raw['mode'] == 'evolution':
            for card, segment in zip(self.metric_cards, plan.segments):
                card['task_outcomes'] = {arm: next(ref['task_outcome'] for ref in take.sources
                                                  if 'task_outcome' in ref)
                                         for arm, take in (('baseline', segment.left), ('harness', segment.right))}
        self.live_metrics: dict[Path, dict] = {}
        self.groups = [("实测动作", {"action"}), ("标注事件", {"disturbance"})] if self.acceptance else [
            ("主模型", {"main"}), ("动作", {"action"}), ("预写", {"prewrite"}), ("分支", {"fork"}),
            ("事件", KINDS - {"main", "action", "prewrite", "fork"})]
        self.lanes = {}
        for segment in plan.segments:
            for take in (segment.left, segment.right):
                for label, kinds in self.groups:
                    lanes, count = pack_lanes([e for e in take.events if e.kind in kinds])
                    require(count <= 10, "More than ten overlapping timeline lanes; input cannot fit faithfully")
                    self.lanes[take.path, label] = (lanes, count)

    @property
    def acceptance(self) -> bool:
        return self.plan.raw["mode"] == "acceptance"

    def line(self, draw, xy, content: str, size: int = 20, color: str = "#e6edf3",
             width: int | None = None) -> None:
        font = self.fonts[size]
        if width is not None and font.getlength(content) > width:
            lo, hi = 0, len(content)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if font.getlength(content[:mid] + "…") <= width:
                    lo = mid
                else:
                    hi = mid - 1
            content = content[:lo] + "…"
        draw.text(xy, content, font=font, fill=color, anchor="lt")

    @lru_cache(maxsize=16)
    def fitted_image(self, path: Path, sha256: str, width: int, height: int):
        require(digest(path) == sha256, f"Camera asset changed after validation: {path}")
        with self.Image.open(path) as source:
            image = source.convert("RGB")
        scale = min(width / image.width, height / image.height)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        return image.resize(size, self.Image.Resampling.LANCZOS)

    def camera(self, canvas, draw, box, frame: Frame | None, camera: str) -> None:
        x0, y0, x1, y1 = box
        draw.rectangle(box, fill="#000000")
        if frame is None:
            self.line(draw, (x0 + 20, y0 + (y1 - y0) // 2), "尚无已观测图像", 20, "#a2a9b7")
            return
        image = self.fitted_image(getattr(frame, camera), getattr(frame, camera + "_sha256"), x1 - x0, y1 - y0)
        canvas.paste(image, (x0 + (x1 - x0 - image.width) // 2, y0 + (y1 - y0 - image.height) // 2))

    def timeline(self, draw, take: Take, x: int, elapsed_ns: Fraction, common_ns: int) -> None:
        start_x, end_x = x + 100, x + 900
        width = end_x - start_x
        def position(offset):
            return start_x + float(Fraction(offset, common_ns)) * width
        shown = min(elapsed_ns, take.duration_ns)
        absolute = take.started_ns + shown
        for row, (label, kinds) in enumerate(self.groups):
            y = 866 + row * 27
            self.line(draw, (x + 16, y + 2), label, 16, "#a2a9b7")
            draw.rectangle((start_x, y, position(take.duration_ns), y + 21), fill="#283142")
            lanes, count = self.lanes[take.path, label]
            for event in take.events:
                if event.kind not in kinds or event.start_ns > absolute:
                    continue
                left = position(event.start_ns - take.started_ns)
                right = position(min(event.end_ns, absolute) - take.started_ns)
                top = y + lanes[event.index] * 21 / count
                color = COLORS.get(event.kind, "#e8b365")
                draw.rectangle((left, top, max(left + 1, right), top + 21 / count - 1), fill=color)
            cursor = position(shown)
            draw.line((cursor, y - 1, cursor, y + 22), fill="#ffffff", width=2)
        tick_y = 1004
        for offset in (0, common_ns // 2, common_ns):
            px = position(offset)
            self.line(draw, (min(px, end_x - 70), tick_y), f"{offset / NS:.1f}s", 13, "#a2a9b7")
        if elapsed_ns >= take.duration_ns:
            self.line(draw, (x + 16, 1030), "已结束 · 轴上结束后空白不计为等待", 16, "#e8b365", PANEL_W - 32)
        else:
            self.line(draw, (x + 16, 1030), "各层独立；重叠可并行，不相加为总时间", 16, "#a2a9b7", PANEL_W - 32)

    def panel(self, canvas, draw, segment: Segment, take: Take, side: int,
              elapsed_ns: Fraction) -> tuple[int, bool]:
        x = PANEL_X[side]
        draw.rounded_rectangle((x, 140, x + PANEL_W, 1056), radius=12, fill="#17202f")
        ended = elapsed_ns >= take.duration_ns
        shown = min(elapsed_ns, take.duration_ns)
        index = observed_index(self.offsets[take.path], shown)
        frame = take.frames[index] if index >= 0 else None
        role = ("录制 A", "录制 B")[side] if self.acceptance else ("Baseline · 原版", "Harness · 配置")[side]
        self.line(draw, (x + 16, 151), role + (" · 已结束" if ended else ""), 28,
                  "#e8b365" if ended else "#e6edf3", 440)
        self.line(draw, (x + 460, 156), f"本 take 墙钟 {float(shown / NS):.1f} / {take.duration_ns / NS:.1f}s",
                  20, width=448)
        self.line(draw, (x + 16, 193), "主相机 · 原始观测全幅适配（不裁剪）", 18, "#a2a9b7", 860)
        self.camera(canvas, draw, camera_box(x, "main"), frame, "main")
        self.line(draw, (x + 16, 635), "腕部相机 · 独立保留区域", 18, "#a2a9b7", 300)
        self.camera(canvas, draw, camera_box(x, "wrist"), frame, "wrist")
        sx, sw = x + 324, 580
        if frame is None:
            observation = "尚无观测；不提前展示未来帧"
        else:
            age = (take.started_ns + shown - frame.capture_mono_ns) / NS
            offset = (frame.capture_mono_ns - take.started_ns) / NS
            when = f"起点前 {-offset:.2f}s" if offset < 0 else f"{offset:.2f}s"
            observation = f"实拍于 {when} · 观测龄 {float(age):.2f}s"
        self.line(draw, (sx, 636), observation, 18, "#a2a9b7", sw)
        if self.acceptance:
            self.line(draw, (sx, 663), "本 take：累计 / 当前连续段（实测并集）", 16, "#a2a9b7", sw)
            total = union_elapsed(take.events, "action", take.started_ns, shown) / NS
            current = current_elapsed(take.events, "action", take.started_ns + shown) / NS if not ended else Fraction(0)
            self.line(draw, (sx, 688), f"动作  {float(total):.2f}s / {float(current):.2f}s", 18, COLORS["action"], sw)
        else:
            self.live_metric_lines(draw, take, segment.phase, shown, sx, sw)
        absolute = take.started_ns + shown
        seen = [e for e in take.events if (e.start_ns if e.kind in COLORS else e.end_ns) <= absolute]
        if seen:
            mechanism = {"early_stop": "early_stop", "async_admission": "admit", "evolution": "reuse"}.get(self.plan.raw["mode"])
            if self.plan.raw["mode"] == "evolution" and segment.phase == "cold":
                mechanism = "fork"
            relevant = [e for e in seen if e.kind == mechanism]
            recent = max(relevant or seen, key=lambda e: (e.start_ns, e.index))
            self.line(draw, (sx, 790), event_caption(recent, absolute), 16, "#e8b365", sw)
            named = [e for e in seen if e.kind in {"prewrite", "fork"}]
            if named:
                self.line(draw, (sx, 814), event_caption(max(named, key=lambda e: (e.start_ns, e.index)), absolute),
                          16, "#58a6ff", sw)
        elif self.acceptance:
            self.line(draw, (sx, 735), "仅展示实拍动作 / 静止保持；不评估策略", 18, "#e8b365", sw)
        if not ended and not any(e.start_ns <= take.started_ns + shown < e.end_ns for e in take.events):
            idle = "当前无活动状态标注；画面按最后观测保持" if self.acceptance else "当前无活动状态标注（不推断为模型等待）"
            self.line(draw, (sx, 841), idle, 13, "#a2a9b7", sw)
        self.timeline(draw, take, x, elapsed_ns, segment.duration_ns)
        return index, ended

    def measured_line(self, draw, xy, content: str, size: int, width: int) -> None:
        for fitted in (28, 24, 20, 18):
            if fitted <= size and self.fonts[fitted].getlength(content) <= width:
                self.line(draw, xy, content, fitted)
                return
        raise InputError("Measured values cannot fit legibly; refusing to truncate a numeric label")

    def live_metric_lines(self, draw, take: Take, phase: str | None, shown: Fraction, x: int, width: int) -> None:
        mode = self.plan.raw["mode"]
        values = self.metrics[take.path].records(metrics.live_keys(mode, phase), shown)
        self.live_metrics[take.path] = values
        value = lambda key: values[key]["display"]
        if mode == "early_stop":
            lines = [f"模型 / 执行累计  {value('main')} / {value('action')}",
                     f"扰动→确认停机  {value('stop_latency')}",
                     f"扰动→执行中断反馈  {value('feedback_latency')}",
                     f"已识别无效动作  {value('invalid_actions')} / {value('invalid_time')}"]
        elif mode == "async_admission":
            lines = [f"模型 / 执行累计  {value('main')} / {value('action')}",
                     f"模型等待·无执行  {value('model_wait')}",
                     f"动作间隔·均值/中位  {value('gap_mean')} / {value('gap_median')}",
                     f"已执行接续  {value('handoffs')}"]
        else:
            lines = [f"至少两支分支重叠  {value('fork_overlap')}",
                     f"分支∩主模型  {value('fork_main_overlap')}",
                     f"直接子任务等待  {value('child_wait')}",
                     f"已知主输出  {value('main_output_tokens')}"]
            if phase == "warm":
                lines[-1] += f" · 完成复用 {value('reuse_hits')}"
        for row, line in enumerate(lines):
            self.measured_line(draw, (x, 665 + row * 29), line, 20, width)

    def frame(self, segment: Segment, elapsed_ns: Fraction, rate: Fraction,
              focus: bool = False) -> tuple[Any, list[tuple[int, bool]]]:
        canvas = self.Image.new("RGB", (WIDTH, HEIGHT), "#0d1420")
        draw = self.ImageDraw.Draw(canvas)
        title = "工程验收·无模型 — " + self.plan.raw["title"] if self.acceptance else self.plan.raw["title"]
        self.line(draw, (24, 14), title, 32, "#e8b365" if self.acceptance else "#e6edf3", 1860)
        meta = segment.left.raw
        self.line(draw, (24, 58), f"{segment.title} · {meta['task']} · seed={meta['seed']} · {policy_label(meta)}", 24, width=1840)
        mode = "非策略比较；无模型成功或收益结论" if self.acceptance else f"model={meta['model']} · effort={meta['effort']}"
        self.line(draw, (24, 99), mode, 18, "#a2a9b7", 1140)
        playback = "共同焦点 1×" if focus else f"共同播放 {float(rate):g}×"
        self.line(draw, (1180, 99), f"{playback} · 共同源时间 {float(elapsed_ns / NS):.2f}s", 20, width=710)
        selected = [self.panel(canvas, draw, segment, take, side, elapsed_ns)
                    for side, take in enumerate((segment.left, segment.right))]
        self.line(draw, (24, 1061), "墙钟来自各 take 的节点单调钟；无新观测保持上次实拍图，不推断中间运动；结束后冻结计时。",
                  13, "#a2a9b7", 1860)
        return canvas, selected

    def card(self, outro: bool, segment_index: int = 0):
        if outro and not self.acceptance:
            return self.quantitative_card(segment_index)
        canvas = self.Image.new("RGB", (WIDTH, HEIGHT), "#0d1420")
        draw = self.ImageDraw.Draw(canvas)
        heading = "工程验收·无模型" if self.acceptance else self.plan.raw["title"]
        self.line(draw, (100, 210), heading, 52, "#e8b365" if self.acceptance else "#e6edf3", 1720)
        if self.acceptance:
            lines = ["真实录制 / 静止保持 · 仅核对采集、对时、排版与导出", "不是模型演示、策略比较、成功率或反事实收益证据"]
        else:
            policies = " / ".join(dict.fromkeys(policy_label(segment.left.raw) for segment in self.plan.segments))
            lines = [f"相同任务 / seed / model / effort；每段独立配对，{policies}", "仅显示来源中已有的事件与测量；不外推速度收益或成功率"]
        lines += ["共同墙钟起点、共同播放速度；焦点区间双方均为 1×", "不跳过等待，不补造机器人运动；无新观测时保持已观测图像",
                  "已结束的一侧冻结本 take 计时，不把结束后的画面保持算作等待"]
        if outro:
            lines += ["实测数字作用域：该 take / 该事件；并行状态计时不可直接相加", "证据来源、完整标签与逐段回放映射见同名 receipt；人工视觉 QA 尚待确认"]
        for row, line in enumerate(lines):
            self.line(draw, (100, 340 + row * 65), line, 28, "#a2a9b7", 1720)
        return canvas

    def quantitative_card(self, index: int):
        card = self.metric_cards[index]
        canvas = self.Image.new("RGB", (WIDTH, HEIGHT), "#0d1420")
        draw = self.ImageDraw.Draw(canvas)
        phase = {"cold": "冷启动", "warm": "热复用"}.get(card["phase"], "独立配对")
        self.line(draw, (80, 70), f"{phase} · 本对实测数字  {index + 1}/{len(self.metric_cards)}", 40, width=1760)
        meta = self.plan.segments[index].left.raw
        self.line(draw, (80, 132), f"{card['title']} · seed={card['seed']} · {policy_label(meta)}", 24, width=1760)
        self.line(draw, (80, 178), "Δ = Harness − Baseline；只描述本对，不外推提速、节省或成功率", 24, "#e8b365", 1760)
        if 'task_outcomes' in card:
            def task_label(arm):
                outcome = card['task_outcomes'][arm]
                task = '成功' if outcome['success'] else '未完成'
                return task + ('（达到调用上限）' if outcome['host_status'] == 'call_budget' else '')
            self.line(draw, (80, 212), f"模拟器任务结果（{meta['task']}）：原版 " + task_label('baseline')
                      + ' ｜ Harness ' + task_label('harness'), 20, width=1760)
        for x, label, width in ((80, "指标 / 单位", 560), (650, "Baseline", 350),
                                (1060, "Harness", 350), (1470, "本对 Δ", 350)):
            self.line(draw, (x, 244), label, 28, "#a2a9b7", width)
        for row, key in enumerate(card["keys"]):
            y = 310 + row * 82
            draw.line((80, y - 16, 1840, y - 16), fill="#283142", width=1)
            self.line(draw, (80, y), card["baseline"][key]["label"], 28, width=550)
            for x, arm in ((650, "baseline"), (1060, "harness"), (1470, "pair_delta")):
                self.measured_line(draw, (x, y), card[arm][key]["display"], 28, 350)
        notes = ["未知 ≠ 0；仅计已观测证据。重叠时间按并集 / 交集，不直接相加。",
                 "等待不含未标注空档或结束后的冻结；反馈不等于物理停机；输出 token 仅已知请求。",
                 "完整数值、单位、动作间隔样本数与原始引用见 receipt；人工视觉 QA 待确认。"]
        for row, line in enumerate(notes):
            self.line(draw, (80, 862 + row * 46), line, 24, "#a2a9b7", 1760)
        return canvas


def source_snapshot(take: Take) -> dict:
    return {"path": str(take.path), "sha256": take.sha256, "normalized": take.raw,
            "verified_sources": take.sources,
            "frames": [{"index": i, "mono_ns": f.mono_ns, "capture_mono_ns": f.capture_mono_ns,
                        "main": str(f.main), "wrist": str(f.wrist),
                        "main_sha256": f.main_sha256, "wrist_sha256": f.wrist_sha256,
                        "main_size": list(f.main_size), "wrist_size": list(f.wrist_size)}
                       for i, f in enumerate(take.frames)],
            "metric_sources": [{"event_index": e.index, "kind": e.kind, "label": e.label,
                                "value": e.value, "unit": e.raw.get("unit"),
                                "value_scope": e.raw.get("value_scope"), "token_kind": e.raw.get("token_kind"),
                                "scope": "this event in this take",
                                "start_ns": e.start_ns, "end_ns": e.end_ns,
                                "source": e.raw.get("source")}
                               for e in take.events if e.value is not None]}


def add_run(runs: list[dict], frame: int, selected: tuple[int, bool]) -> None:
    index, ended = selected
    if (runs and runs[-1]["observation_index"] == index and runs[-1]["ended"] == ended
            and runs[-1]["stop_frame_exclusive"] == frame):
        runs[-1]["stop_frame_exclusive"] = frame + 1
    else:
        runs.append({"first_frame": frame, "stop_frame_exclusive": frame + 1,
                     "observation_index": index, "ended": ended})


def add_metric_run(runs: list[dict], frame: int, values: dict) -> None:
    if runs and runs[-1]["stop_frame"] == frame and runs[-1]["values"] == values:
        runs[-1]["stop_frame"] = frame + 1
    else:
        runs.append({"first_frame": frame, "stop_frame": frame + 1, "values": values})


def encode(plan: Plan, painter: Painter, destination: Path, ffmpeg: str) -> tuple[list[str], list[dict]]:
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
               "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
               "-movflags", "+faststart", "-f", "mp4", str(destination)]
    maps = []
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors) as process:
            assert process.stdin is not None
            try:
                if plan.intro_frames:
                    image = painter.card(False).tobytes()
                    for _ in range(plan.intro_frames):
                        process.stdin.write(image)
                for segment in plan.segments:
                    runs: list[list[dict]] = [[], []]
                    metric_runs: list[list[dict]] = [[], []]
                    for span in segment.spans:
                        for frame in range(span.first_frame, span.first_frame + span.frame_count):
                            image, selected = painter.frame(segment, span.source_at(frame), span.rate, span.focus)
                            process.stdin.write(image.tobytes())
                            for side in (0, 1):
                                add_run(runs[side], frame, selected[side])
                                if not painter.acceptance:
                                    take = (segment.left, segment.right)[side]
                                    add_metric_run(metric_runs[side], frame, painter.live_metrics[take.path])
                    last = segment.spans[-1]
                    image, selected = painter.frame(segment, Fraction(segment.duration_ns), last.rate, last.focus)
                    process.stdin.write(image.tobytes())
                    for side in (0, 1):
                        add_run(runs[side], segment.terminal_frame, selected[side])
                        if not painter.acceptance:
                            take = (segment.left, segment.right)[side]
                            add_metric_run(metric_runs[side], segment.terminal_frame, painter.live_metrics[take.path])
                    maps.append({"title": segment.title, "first_frame": segment.first_frame,
                                 "terminal_endpoint_hold_frame": segment.terminal_frame,
                                 "source_duration_ns": segment.duration_ns,
                                 "spans": [span.receipt() for span in segment.spans],
                                 "left": source_snapshot(segment.left), "right": source_snapshot(segment.right),
                                 "observation_runs": {"left": runs[0], "right": runs[1]},
                                 "live_metric_runs": {"left": metric_runs[0], "right": metric_runs[1]}})
                if plan.outro_frames:
                    image, previous_card = None, None
                    count = 1 if painter.acceptance else len(plan.segments)
                    for frame in range(plan.outro_frames):
                        card_index = frame * count // plan.outro_frames
                        if card_index != previous_card:
                            image = painter.card(True, card_index).tobytes()
                            previous_card = card_index
                        process.stdin.write(image)
                process.stdin.close()
                status = process.wait()
            except BaseException as exc:
                process.kill()
                process.wait()
                if isinstance(exc, BrokenPipeError):
                    errors.seek(0)
                    raise InputError("ffmpeg stopped: " + errors.read().decode("utf-8", "replace")) from exc
                raise
            errors.seek(0)
            require(status == 0, "ffmpeg failed: " + errors.read().decode("utf-8", "replace"))
    return command, maps


def probe_clip(path: Path, ffprobe: str, expected_frames: int) -> tuple[list[str], dict]:
    command = [ffprobe, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    facts = json.loads(result.stdout)
    streams = facts.get("streams", [])
    require(len(streams) == 1 and streams[0].get("codec_type") == "video", "Clip must contain one video stream")
    video = streams[0]
    expected = {"codec_name": "h264", "pix_fmt": "yuv420p", "width": WIDTH, "height": HEIGHT}
    for key, value in expected.items():
        require(video.get(key) == value, f"ffprobe {key}: expected {value}, got {video.get(key)}")
    for key in ("r_frame_rate", "avg_frame_rate"):
        require(Fraction(video.get(key, "0/1")) == FPS, f"ffprobe {key} is not 30 fps")
    require(int(video.get("nb_read_frames", -1)) == expected_frames, "Encoded frame count differs from replay map")
    return command, facts


def fresh_path(path: Path) -> Path:
    path = path.expanduser().absolute()
    path = path.parent.resolve(strict=True) / path.name
    require(not os.path.lexists(path), f"Output already exists (never overwritten): {path}")
    return path


def check_output_name(mode: str, output: Path) -> None:
    require(output.suffix.lower() == ".mp4", "Output must have an .mp4 extension")
    if mode == "acceptance":
        require(output.name.startswith("acceptance-"), "Engineering checks require an acceptance- filename")
        require(not re.search(r"(?:^|[^a-z0-9])t[123](?:[^a-z0-9]|$)", output.stem, re.I),
                "Acceptance must not use official-looking T1/T2/T3 filenames")


def confirm_inputs_unchanged(plan: Plan) -> None:
    require(digest(plan.path) == plan.sha256, "Plan changed during rendering")
    checked = set()
    for segment in plan.segments:
        for take in (segment.left, segment.right):
            require(digest(take.path) == take.sha256, f"Take changed during rendering: {take.path}")
            validate_evidence(take, plan.raw["mode"])
            for frame in take.frames:
                for camera in ("main", "wrist"):
                    path = getattr(frame, camera)
                    if path not in checked:
                        require(digest(path) == getattr(frame, camera + "_sha256"), f"Image changed during rendering: {path}")
                        checked.add(path)


def render(plan_path: Path, output: Path, receipt_path: Path | None = None,
           font_path: Path | None = None) -> dict:
    output = fresh_path(output)
    receipt_path = fresh_path(receipt_path if receipt_path is not None else output.with_name(output.name + ".receipt.json"))
    require(output != receipt_path, "Clip and receipt paths must differ")
    plan = load_plan(plan_path)
    check_output_name(plan.raw["mode"], output)
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    require(ffmpeg is not None and ffprobe is not None, "Install ffmpeg and ffprobe locally")
    if font_path is None:
        font_path = next((Path(p) for p in FONT_CANDIDATES if Path(p).is_file()), None)
    require(font_path is not None, "No Chinese font found; supply --font CJK_FONT")
    font_path = font_path.expanduser().resolve(strict=True)
    painter = Painter(plan, font_path)
    font_sha256 = digest(font_path)
    metrics_path = Path(metrics.__file__).resolve()
    metrics_sha256 = digest(metrics_path)
    with tempfile.TemporaryDirectory(prefix=".demo-render-", dir=output.parent) as working:
        temporary_clip = Path(working) / "encoded.mp4"
        encode_command, maps = encode(plan, painter, temporary_clip, ffmpeg)
        probe_command, facts = probe_clip(temporary_clip, ffprobe, plan.frame_count)
        confirm_inputs_unchanged(plan)
        require(digest(font_path) == font_sha256, "Display font changed during rendering")
        require(digest(metrics_path) == metrics_sha256, "Metric implementation changed during rendering")
        clip_sha256 = digest(temporary_clip)
        receipt = {
            "schema": "pyrua-demo-render-receipt-v1", "mode": plan.raw["mode"],
            "engineering_only": plan.raw["mode"] == "acceptance",
            "output": str(output), "clip_sha256": clip_sha256, "clip_bytes": temporary_clip.stat().st_size,
            "plan": {"path": str(plan.path), "sha256": plan.sha256, "normalized": plan.raw},
            "renderer": {"path": str(Path(__file__).resolve()), "sha256": digest(Path(__file__)),
                         "metrics": {"path": str(metrics_path), "sha256": metrics_sha256},
                         "font": str(font_path), "font_sha256": font_sha256},
            "video": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frame_count": plan.frame_count,
                      "duration_s": ratio(Fraction(plan.frame_count, FPS)),
                      "intro_frames": plan.intro_frames, "outro_frames": plan.outro_frames},
            "quantitative_cards": painter.metric_cards,
            "encode_command": encode_command,
            "probe": {"command": probe_command, "input_sha256": clip_sha256, "facts": facts,
                      "note": "Probed private temporary clip; publication uses a hard link to identical bytes."},
            "replay": {"frame_ranges": "zero-based, stop exclusive", "source_unit": "elapsed nanoseconds from each take.started_ns",
                       "sampling": "latest frame with mono_ns <= take.started_ns + min(common_elapsed_ns,take_duration_ns); -1 is black",
                       "timers": "clamped at own take end; per-state interval unions, never sums of overlapping calls",
                       "no_temporal_interpolation": True, "segments": maps},
            "layout": {"left": {camera: camera_box(PANEL_X[0], camera) for camera in ("main", "wrist")},
                       "right": {camera: camera_box(PANEL_X[1], camera) for camera in ("main", "wrist")},
                       "fit": "full aspect ratio, letterboxed, no crop; no HUD drawn inside camera rectangles",
                       "timeline_colors": {"main": "grey", "action": "green", "prewrite/fork": "blue"}},
            "qa": {"ffprobe": "passed", "visual_review": "pending human review",
                   "required_visual_checks": ["Chinese glyphs legible; no truncated critical labels",
                                              "Both main views preserve full gripper/scene; wrist stays in reserved area",
                                              "No future observation, fabricated motion, or missing wait interval",
                                              "Overlapping timeline lanes visible; focus and rate labels correct",
                                              "Finished side visibly ended, not counted as waiting",
                                              "Acceptance has no model/policy/comparative benefit claims"],
                   "metric_source_location": "quantitative_cards; replay.segments[].{left,right}.metric_sources; replay.segments[].live_metric_runs",
                   "claims": "Only supplied measured events, own-node-clock durations and single-pair differences; no speedup, success-rate, or counterfactual estimates"}}
        with tempfile.TemporaryDirectory(prefix=".demo-receipt-", dir=receipt_path.parent) as receipt_work:
            temporary_receipt = Path(receipt_work) / "receipt.json"
            with temporary_receipt.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
            published = []
            try:
                for source, destination in ((temporary_clip, output), (temporary_receipt, receipt_path)):
                    os.link(source, destination)  # Atomic no-clobber publication; no shell interpolation.
                    published.append((source, destination))
            except BaseException:
                for source, destination in published:
                    if destination.exists() and os.path.samestat(source.stat(), destination.lstat()):
                        destination.unlink()
                raise
    return {"output": str(output), "receipt": str(receipt_path), "clip_sha256": clip_sha256,
            "frames": plan.frame_count, "visual_qa": "pending"}


def verified_source(take: Take, reference: Any, name: str) -> dict:
    require(isinstance(reference, dict), f"{name} needs a local path/sha256 evidence reference")
    expected = reference.get("sha256")
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            f"{name} needs a lowercase SHA-256")
    path = local_path(take.path.parent, reference.get("path"), name)
    require(path != take.path, f"{name} cannot cite the normalized take itself")
    require(path.is_file() and digest(path) == expected, f"{name} source digest mismatch: {path}")
    return {"path": str(path), "sha256": expected}


def selected_source_record(path: Path, reference: dict) -> dict:
    with path.open(encoding="utf-8") as stream:
        if "line" in reference:
            wanted = integer(reference["line"], "source.line", 1)
            selected = next((line for index, line in enumerate(stream, 1) if index == wanted), None)
            require(selected is not None, "Source line does not exist")
            record = json.loads(selected, parse_constant=_bad_constant, object_pairs_hook=_unique_object)
        else:
            record = json.load(stream, parse_constant=_bad_constant, object_pairs_hook=_unique_object)
    pointer = reference.get("pointer", "")
    require(isinstance(pointer, str) and (pointer == "" or pointer.startswith("/")),
            "source.pointer must be an RFC6901 JSON pointer")
    for token in pointer.split("/")[1:]:
        require(re.search(r"~(?![01])", token) is None, "Invalid JSON pointer escape")
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(record, dict):
            require(key in record, "Source pointer key does not exist")
            record = record[key]
        elif isinstance(record, list):
            require(re.fullmatch(r"0|[1-9][0-9]*", key) is not None and int(key) < len(record),
                    "Source pointer array index does not exist")
            record = record[int(key)]
        else:
            raise InputError("Source pointer traverses a non-container")
    require(isinstance(record, dict), "Source selector must identify one event record")
    return record


def same_json(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def verified_metric_fields(take: Take, event: Event, record: dict) -> list[dict]:
    """Bind semantics as well as numbers; references never copy private log bodies."""
    fields = ("unit", "value_scope", "token_kind", "run_id", "call_id", "physical", "clock", "execution_span",
              "actual_judgment", "execution_completed", "stopped_early", "action_call_ids",
              "action_spans", "independent_physical_actions", "stop_confirmed", "confirmed_stop_ns",
              "confirmation_clock", "stop_confirmation_sources", "invalid_action",
              "invalid_action_evidence", "child_wait_intervals")
    for key in fields:
        if key in event.raw:
            require(same_json(event.raw[key], record.get(key)), f"Formal event source mismatch: {key}")
    for key in ("unit", "value_scope", "token_kind", "run_id", "call_id", "clock"):
        if key in event.raw:
            text(event.raw[key], key)
    for key in ("physical", "actual_judgment", "execution_completed", "stopped_early", "stop_confirmed", "invalid_action"):
        if key in event.raw:
            require(type(event.raw[key]) is bool, f"{key} must be a boolean")
    if event.raw.get("unit") == "probability":
        require(event.value is not None and 0 <= event.value <= 1, "Probability must be in [0,1], not a latency")
    if event.kind == "tokens" and event.raw.get("unit") == "tokens" and event.raw.get("value_scope") == "main" and event.raw.get("token_kind") == "output":
        integer(event.value, "main output tokens")
        for key in ("run_id", "call_id"):
            text(event.raw.get(key), key)

    dependencies = []
    def bind_refs(references, name):
        require(isinstance(references, list) and bool(references), f"{name} needs independent raw references")
        bound = []
        for ref in references:
            require(isinstance(ref, dict) and ("line" in ref or "pointer" in ref), f"{name} needs exact raw selectors")
            source = verified_source(take, ref, name)
            selected_source_record(Path(source["path"]), ref)  # Check selector existence; retain no raw body.
            source.update({key: ref[key] for key in ("line", "pointer") if key in ref})
            dependencies.append(source)
            bound.append((source["path"], source["sha256"], source.get("line"), source.get("pointer", "")))
        return set(bound)

    if event.kind == "admit":
        require(metrics.executed_handoff(event.raw),
                "Admit needs actual judgment and completed independently observed physical continuation; a positive decision is not a handoff")
        execution = event.raw["execution_span"]
        require(take.started_ns <= event.start_ns == execution["start_ns"] < execution["end_ns"] <= take.raw["ended_ns"]
                and event.end_ns <= execution["end_ns"],
                "Admit execution span must bind dispatch and completed host execution within the take")
        host_refs = bind_refs(execution["raw_sources"], "admit host execution span")
        for span in event.raw["action_spans"]:
            host_refs.update(bind_refs(span["raw_sources"], "admit action span"))
        for span in event.raw["independent_physical_actions"]:
            refs = bind_refs(span["raw_sources"], "admit physical action")
            if span.get("name") in {"rldx_skill", "rldx_arm"}:
                macro = span.get("rldx_execution")
                require(take.raw.get("no_vla") is False and isinstance(macro, dict)
                        and same_json(macro.get("rldx_profile"), take.raw.get("rldx_profile")),
                        "RLDX physical action profile differs from the qualified take")
            require(bool(refs - host_refs), "Admit physical action needs independent evidence, not the host span alone")
    if "child_wait_intervals" in event.raw:
        waits = event.raw["child_wait_intervals"]
        require(isinstance(waits, list), "child_wait_intervals must be measured intervals")
        for span in waits:
            require(isinstance(span, dict) and span.get("clock") == "node_monotonic_ns",
                    "Child wait requires the take's native node clock, not a materialization proxy")
            start = integer(span.get("start_ns"), "child wait start_ns")
            end = integer(span.get("end_ns"), "child wait end_ns")
            require(take.started_ns <= start <= end <= event.end_ns <= take.raw["ended_ns"],
                    "Child wait must be measured within the take and disclosed by event completion")
            bind_refs(span.get("raw_sources"), "child wait")
    if event.raw.get("invalid_action") is True:
        require(event.kind == "action" and event.raw.get("physical") is True,
                "Invalid-action metrics require positively identified physical execution")
        text(event.raw.get("call_id"), "invalid action call_id")
        bind_refs(event.raw.get("invalid_action_evidence"), "invalid action")
    if event.raw.get("stop_confirmed") is True:
        require(event.kind == "early_stop" and event.raw.get("confirmation_clock") == "node_monotonic_ns"
                and type(event.raw.get("confirmed_stop_ns")) is int and event.raw["confirmed_stop_ns"] == event.end_ns,
                "Physical stop confirmation requires its own same-node endpoint; executor feedback alone is insufficient")
        bind_refs(event.raw.get("stop_confirmation_sources"), "physical stop confirmation")
    return dependencies


def verified_event_source(take: Take, event: Event) -> dict:
    reference = event.raw.get("source")
    source = verified_source(take, reference, f"events[{event.index}].source")
    record = selected_source_record(Path(source["path"]), reference)
    expected = {"episode": take.raw["episode"], "kind": event.kind,
                "start_ns": event.start_ns, "end_ns": event.end_ns}
    for key, value in expected.items():
        require(type(record.get(key)) is type(value) and record[key] == value,
                f"Formal event source mismatch: {key}")
    measured = record.get("value")
    if event.value is None:
        require(measured is None, "Formal event omits the source measurement")
    else:
        require(type(measured) in (int, float) and math.isfinite(measured) and measured == event.value,
                "Formal event source mismatch: value")
    outcomes = {"early_stop": "stopped", "admit": "admitted", "reuse": "completed_hit", "disturbance": "applied"}
    if event.kind in outcomes:
        outcome = outcomes[event.kind]
        require(record.get("outcome") == outcome and event.raw.get("outcome", outcome) == outcome,
                f"Formal {event.kind} source does not prove outcome:{outcome}")
    if event.kind == "fork":
        text(event.raw.get("outcome"), "fork outcome")
        require(event.raw["outcome"] == record.get("outcome"), "Fork outcome differs from its source")
    for key in ("fork_id", "artifact_id", "version_sha256", "fork_name", "code_name"):
        if key in event.raw:
            text(event.raw[key], key)
            require(event.raw[key] == record.get(key), f"Formal event source mismatch: {key}")
    if event.kind == "disturbance":
        require(event.raw.get("physical") is True and record.get("physical") is True,
                "Disturbance requires an actually applied physical operation")
        spec = event.raw.get("disturbance_spec")
        require(isinstance(spec, dict), "Physical disturbance requires disturbance_spec")
        for key in ("operation", "target"):
            text(spec.get(key), f"disturbance_spec.{key}")
        for key in ("parameters", "trigger"):
            require(isinstance(spec.get(key), dict) and bool(spec[key]), f"disturbance_spec.{key} must be nonempty")
        require(same_json(spec, record.get("disturbance_spec")), "Physical disturbance spec differs from source")
    if event.kind == "reuse":
        integer(event.value, "completed reuse hits", 1)
        text(event.raw.get("artifact_id"), "reuse artifact_id")
        require(isinstance(event.raw.get("version_sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", event.raw["version_sha256"]) is not None,
                "Completed reuse must identify an exact version_sha256")
    dependencies = verified_metric_fields(take, event, record)
    if dependencies:
        source["dependencies"] = dependencies
    for key in ("line", "pointer"):
        if key in reference:
            source[key] = reference[key]
    return source


def validate_formal_segments(segments: list[Segment], mode: str) -> None:
    """Cross-take constraints; called only after each event's source is bound."""
    if mode == "early_stop":
        for segment in segments:
            disturbances = [[e for e in take.events if e.kind == "disturbance"] for take in (segment.left, segment.right)]
            require(all(len(events) == 1 for events in disturbances),
                    "Early-stop pairs require exactly one measured physical disturbance per side")
            left, right = (events[0] for events in disturbances)
            require(same_json(left.raw["disturbance_spec"], right.raw["disturbance_spec"]),
                    "Early-stop pair physical disturbances are not matched")
            require(any(e.kind == "early_stop" and e.start_ns >= right.end_ns for e in segment.right.events),
                    "Harness early stop must follow the measured physical disturbance")
    if mode != "evolution":
        return
    require(len(segments) >= 2 and segments[0].phase == "cold"
            and all(segment.phase == "warm" for segment in segments[1:]),
            "Evolution requires an initial phase:cold followed by phase:warm segments")
    cold = segments[0]
    if any(_libero_take(take.raw) for segment in segments for take in (segment.left, segment.right)):
        for segment in segments:
            validate_policy_pair(segment.left.raw, segment.right.raw, mode)
            for key in ("robot", "suite", "task", "pi05_profile"):
                require(same_json(segment.left.raw[key], cold.left.raw[key]),
                        f"LIBERO evolution changes {key} across seeds")
    forks = [e for e in cold.right.events if e.kind == "fork" and e.raw.get("outcome") == "completed"]
    require(len(forks) >= 2, "Cold evolution requires at least two genuinely completed forks")
    versions, fork_ids = set(), set()
    for event in forks:
        fork_id = text(event.raw.get("fork_id"), "completed fork_id")
        require(fork_id not in fork_ids, "Completed cold forks must have distinct identities")
        fork_ids.add(fork_id)
        artifact = text(event.raw.get("artifact_id"), "completed fork artifact_id")
        version = event.raw.get("version_sha256")
        require(isinstance(version, str) and re.fullmatch(r"[0-9a-f]{64}", version) is not None,
                "Completed cold forks must identify exact version_sha256 values")
        versions.add((artifact, version))
    require(any(max(a.start_ns, b.start_ns) < min(a.end_ns, b.end_ns)
                for index, a in enumerate(forks) for b in forks[index + 1:]),
            "Cold completed forks must have measured temporal overlap")
    seeds = {cold.left.raw["seed"]}
    for warm in segments[1:]:
        require(warm.left.raw["seed"] not in seeds, "Warm evolution must use a distinct seed")
        seeds.add(warm.left.raw["seed"])
        for key in ("task", "model", "effort"):
            require(warm.left.raw[key] == cold.left.raw[key], f"Evolution changes {key} across seeds")
        hits = [e for e in warm.right.events if e.kind == "reuse"]
        require(bool(hits), "Warm evolution requires completed reuse hits")
        for event in hits:
            integer(event.value, "warm completed hits", 1)
            require(event.raw.get("outcome") == "completed_hit"
                    and (event.raw.get("artifact_id"), event.raw.get("version_sha256")) in versions,
                    "Warm hit must complete against an unchanged cold artifact version")


def validate_capture(take: Take, reference: dict) -> list[dict]:
    capture = verified_source(take, reference, "verification.capture")
    capture_path = Path(capture["path"])
    header_path = capture_path.parent / "camera.json"
    header = read_json(header_path)
    require(header.get("schema") == "pyrua-demo-camera-v1", "Capture needs a deployed camera.json header")
    for key in ("episode", "boot_id"):
        require(header.get(key) == take.raw[key], f"Camera header mismatch: {key}")
    text(header.get("host"), "camera host")
    require(integer(header.get("mono_ns"), "camera header mono_ns") <= take.started_ns,
            "Camera was initialized after the take started")
    rows = {}
    previous = -1
    with capture_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line, parse_constant=_bad_constant, object_pairs_hook=_unique_object)
            require(isinstance(row, dict) and row.get("event") in {"reset", "step"},
                    f"Unexpected capture row at {capture_path}:{line_number}")
            timestamp = integer(row.get("mono_ns"), "capture mono_ns")
            require(timestamp > previous, "Raw capture timestamps must be strictly increasing")
            previous = timestamp
            require(isinstance(row.get("physics_begin"), dict) and isinstance(row.get("physics_return"), dict),
                    "Capture row lacks native-operation clock boundaries")
            a = integer(row["physics_begin"].get("mono_ns"), "physics_begin.mono_ns")
            b = integer(row["physics_return"].get("mono_ns"), "physics_return.mono_ns")
            require(a <= b <= timestamp, "Capture is not timestamped after its native operation")
            rows[timestamp] = row
    expected = [timestamp for timestamp in rows if take.started_ns <= timestamp <= take.raw["ended_ns"]]
    earlier = [timestamp for timestamp in rows if timestamp < take.started_ns]
    if earlier and (not expected or expected[0] > take.started_ns):
        expected.insert(0, max(earlier))
    require([frame.capture_mono_ns for frame in take.frames] == expected,
            "Normalized take must preserve every in-range observation and the latest available pre-start pair")
    for frame in take.frames:
        row = rows[frame.capture_mono_ns]
        views = row.get("views")
        require(isinstance(views, dict), "Capture row lacks paired views")
        for camera in ("main", "wrist"):
            view = views.get(camera)
            require(isinstance(view, dict), f"Capture row lacks {camera}")
            source_path = local_path(capture_path.parent, view.get("path"), f"capture {camera}")
            require(view.get("sha256") == getattr(frame, camera + "_sha256"), "Normalized image differs from recorded image")
            require((view.get("width"), view.get("height")) == getattr(frame, camera + "_size"),
                    "Normalized image dimensions differ from capture metadata")
            require(digest(source_path) == view["sha256"], f"Raw camera image changed: {source_path}")
    sources = [capture, {"path": str(header_path.resolve()), "sha256": digest(header_path)}]
    if _libero_take(take.raw):
        for key in ("robot", "suite", "task", "seed"):
            require(same_json(header.get(key), take.raw[key]), f"LIBERO camera identity mismatch: {key}")
        sources[1]["policy_environment"] = _libero_environment(header)
        require(header.get("step_source") == "LiberoEnv.elapsed_steps", "LIBERO camera needs its native physical counter")
        physical_steps, prior = 0, None
        for row in rows.values():
            reset = integer(row.get("reset_index"), "LIBERO capture reset_index")
            step = integer(row.get("step"), "LIBERO capture step")
            native = integer(row.get("native_step"), "LIBERO capture native_step")
            sim_time = number(row.get("sim_time_s"), "LIBERO capture native time")
            require(sim_time >= 0, "LIBERO capture native time must be nonnegative")
            if row["event"] == "reset":
                require(physical_steps == 0 and step == 0 and reset == (0 if prior is None else prior[0] + 1),
                        "LIBERO capture needs a zero-step reset before motion, never a reset after motion")
            else:
                require(prior is not None and reset == prior[0] and step == prior[1] + 1
                        and native == prior[2] + 1 and sim_time > prior[3],
                        "LIBERO capture has missing, duplicated or unmatched native physical steps")
                physical_steps += 1
            prior = (reset, step, native, sim_time)
        coverage_path = capture_path.with_name("camera-coverage.json")
        try:
            coverage_sha256 = digest(coverage_path)
            coverage = demo_camera.validate_libero_capture_coverage(capture_path, take.raw["episode"])
        except (OSError, ValueError) as error:
            raise InputError(f"LIBERO capture coverage: {error}") from error
        coverage_ref = verified_source(take, {"path": str(coverage_path), "sha256": coverage_sha256},
                                       "LIBERO capture coverage")
        coverage_ref["final_observed"] = coverage["final_observed"]
        require(physical_steps == coverage["final_observed"]["step"], "LIBERO capture final physical count mismatch")
        coverage_ref["physical_steps"] = physical_steps
        sources.append(coverage_ref)
    return sources


def validate_native_rldx(take: Take, qualification: dict, proof_path: Path,
                         result: dict, result_path: Path) -> list[dict]:
    """Bind unmodified original results to the actual launch, robot and call ledger."""
    profile = take.raw["rldx_profile"]
    launch_ref = verified_source(take, {"path": str(proof_path.parent / "launch.json"),
                                       "sha256": qualification.get("launch_sha256")}, "RLDX launch")
    launch = read_json(Path(launch_ref["path"]))
    for key in ("schema", "episode", "arm", "task", "seed", "model", "reasoning_effort", "boot_id", "no_vla"):
        require(same_json(launch.get(key), qualification.get(key)), f"RLDX launch mismatch: {key}")
    require(same_json(validate_rldx_profile(launch.get("rldx_profile")), profile),
            "RLDX launch mismatch: rldx_profile")
    environment = {"RLDX_MAX_CHUNKS": "40", "RLDX_ACTION_STEPS_PER_CHUNK": "8", "RLDX_SETTLE_PATIENCE": "999"}
    require(launch.get("rldx_environment") == qualification.get("rldx_environment") == environment,
            "RLDX launch must attest the pinned effective parameters")
    checkpoint = text(launch.get("vla_model_path"), "RLDX vla_model_path")
    require(Path(checkpoint).is_absolute() and qualification.get("vla_model_path") == checkpoint,
            "RLDX checkpoint selection mismatch")
    host = result.get("host") or {}
    options = host.get("boot_options") or {}
    require(result.get("robot") == "robocasa" and host.get("primitive_set") == "full"
            and options.get("env_only") is False
            and ("vla_enabled" not in options or options["vla_enabled"] is True)
            and options.get("vla_model_path") == checkpoint, "Native result RLDX robot/checkpoint mismatch")
    for key in ("model", "reasoning_effort"):
        require(result.get(key) == qualification.get(key), f"Native result mismatch: {key}")
    if "no_vla" in result:
        require(result["no_vla"] is False, "Native result contradicts full RLDX")
    if "rldx_profile" in result:
        require(same_json(validate_rldx_profile(result["rldx_profile"]), profile), "Native result RLDX profile mismatch")
    calls_ref = verified_source(take, {"path": str(result_path.parent / "calls.jsonl"),
                                      "sha256": qualification.get("calls_sha256")}, "RLDX actual calls")
    calls = []
    with Path(calls_ref["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line, parse_constant=_bad_constant, object_pairs_hook=_unique_object)
                require(isinstance(row, dict), "RLDX calls ledger needs native records")
                if row.get("tool") in {"rldx_skill", "rldx_arm"}:
                    calls.append(row)
    instruction = result.get("task_language")
    require(isinstance(instruction, str) and bool(instruction.strip()), "Native result needs live task_language")
    actuating = False
    for call in calls:
        arguments, summary = call.get("kwargs"), call.get("summary")
        require(isinstance(arguments, dict) and arguments.get("prompt") == instruction
                and isinstance(summary, dict) and call.get("stateful") is True,
                "RLDX actual call must bind the live task and native result")
        # Requested defaults (notably max_chunks=70) may be overridden by the
        # hashed launch's environment. Never confuse the request with the cap.
        for key in ("max_chunks", "n_action_steps", "settle_patience"):
            integer(arguments.get(key), f"RLDX requested {key}", 1)
        if call.get("ok") is not True or call.get("error"):
            continue
        chunks = integer(summary.get("chunks"), "RLDX native chunks")
        steps = integer(summary.get("steps_applied"), "RLDX native steps_applied")
        require(chunks <= profile["max_chunks"] and steps <= chunks * profile["action_steps_per_chunk"]
                and type(call.get("env_steps")) is int and call["env_steps"] == steps,
                "RLDX actual call exceeds or contradicts pinned parameters")
        if "effective_max_chunks" in summary:
            require(summary["effective_max_chunks"] == profile["max_chunks"], "RLDX effective_max_chunks mismatch")
        require(summary.get("status") in {"cap", "success", "settled"}, "RLDX actual call lacks an actuating result")
        actuating |= steps > 0
    require(actuating, "Full RLDX needs an actual actuating macro, not only a launch declaration")
    return [launch_ref, calls_ref]


def _libero_environment(record: dict) -> dict:
    environment = record.get("policy_environment")
    require(isinstance(environment, dict)
            and set(environment) == {"PI05_CHECKPOINT_PATH", "SAM3_CHECKPOINT_PATH"},
            "LIBERO needs the exact Pi0.5/SAM3 checkpoint environment")
    for key, value in environment.items():
        require(Path(text(value, key)).is_absolute(), f"LIBERO checkpoint must be absolute: {key}")
    require(Path(environment["SAM3_CHECKPOINT_PATH"]).name == "sam3.pt",
            "LIBERO SAM3 checkpoint must select sam3.pt")
    return environment


def _libero_private_boot(options: Any) -> None:
    require(isinstance(options, dict) and options.get("env_only") is False
            and ("vla_enabled" not in options or options["vla_enabled"] is True),
            "LIBERO needs a full native policy boot")
    require(set(options) <= {"rpent_root", "env_only", "vla_enabled", "vla_endpoint", "sam3_endpoint"}
            and all(options.get(key) is None for key in ("vla_endpoint", "sam3_endpoint")),
            "LIBERO must launch private Pi0.5/SAM3 servers, not alternate endpoints or checkpoints")


def _libero_records(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line, parse_constant=_bad_constant, object_pairs_hook=_unique_object)
                require(isinstance(row, dict), "LIBERO ledger needs native records")
                yield row


def _libero_call_succeeded(payload: Any) -> bool:
    return (isinstance(payload, dict) and not payload.get("error") and not payload.get("interrupted")
            and payload.get("code") != "tool_cancelled"
            and ("success" not in payload or payload["success"] is True))


def _validate_native_libero(take: Take, qualification: dict, proof_path: Path,
                            result: dict, result_path: Path) -> list[dict]:
    launch_ref = verified_source(take, {"path": str(proof_path.parent / "launch.json"),
                                       "sha256": qualification.get("launch_sha256")}, "LIBERO launch")
    launch = read_json(Path(launch_ref["path"]))
    require(same_json(_libero_identity(launch), take.raw["pi05_profile"]), "LIBERO launch profile mismatch")
    for key in ("schema", "episode", "arm", "robot", "suite", "task", "seed", "model",
                "reasoning_effort", "boot_id", "no_vla"):
        require(same_json(launch.get(key), qualification.get(key)), f"LIBERO launch mismatch: {key}")
    require(same_json(_libero_environment(launch), _libero_environment(qualification)),
            "LIBERO launch checkpoint environment mismatch")
    host = result.get("host")
    require(isinstance(host, dict) and host.get("primitive_set") == "full", "LIBERO native primitive set mismatch")
    _libero_private_boot(host.get("boot_options"))
    calls_ref = verified_source(take, {"path": str(result_path.parent / "calls.jsonl"),
                                      "sha256": qualification.get("calls_sha256")}, "LIBERO actual calls")
    actuating, stateful, steps = False, 0, 0
    for call in _libero_records(Path(calls_ref["path"])):
        stateful += call.get("stateful") is True
        if call.get("env_steps") is not None:
            steps += integer(call["env_steps"], "LIBERO native env_steps")
        if call.get("tool") not in {"pi0_pick", "pi0_doubled"}:
            continue
        require(call.get("stateful") is True and isinstance(call.get("kwargs"), dict),
                "LIBERO Pi0.5 call must be a native stateful primitive")
        if call.get("ok") is True and not call.get("error") and _libero_call_succeeded(call.get("summary")):
            actuating |= integer(call.get("env_steps"), "LIBERO Pi0.5 env_steps") > 0
    require(actuating, "LIBERO needs an actual successful actuating Pi0.5 primitive")
    require(same_json(result.get("stateful_calls"), stateful)
            and same_json(qualification.get("stateful_calls"), stateful)
            and same_json(result.get("env_steps"), steps)
            and same_json(qualification.get("env_steps"), steps),
            "LIBERO native calls contradict the qualified result totals")
    return [launch_ref, calls_ref]


def _validate_bridge_libero(take: Take, qualification: dict, proof_path: Path, result: dict) -> list[dict]:
    reference = qualification.get("bridge")
    require(isinstance(reference, dict), "LIBERO harness qualification needs its raw bridge ledger")
    reference = {**reference, "path": str(local_path(proof_path.parent, reference.get("path"), "LIBERO bridge"))}
    bridge_ref = verified_source(take, reference, "LIBERO bridge")
    rows = [row for row in _libero_records(Path(bridge_ref["path"])) if row.get("episode") == take.raw["episode"]]
    boots = [row for row in rows if row.get("event") == "boot_begin"]
    ready = [row for row in rows if row.get("event") == "boot_end"]
    ends = [row for row in rows if row.get("event") == "episode_end"]
    require(len(boots) == len(ready) == len(ends) == 1, "LIBERO needs one complete native bridge episode")
    boot, terminal = boots[0], ends[0]
    require(boot.get("boot_id") == take.raw["boot_id"], "LIBERO bridge clock boot_id mismatch")
    cell = boot.get("cell")
    require(isinstance(cell, dict), "LIBERO bridge boot needs its native cell")
    identity = {**boot, **{key: cell.get(key) for key in ("suite", "task", "seed")}}
    require(same_json(_libero_identity(identity), take.raw["pi05_profile"]), "LIBERO bridge boot profile mismatch")
    for key in ("robot", "suite", "task", "seed"):
        require(same_json(identity.get(key), take.raw[key])
                and (key not in boot or same_json(boot[key], take.raw[key])), f"LIBERO bridge boot mismatch: {key}")
    require(boot.get("primitives") == "full" and boot.get("vla_enabled") is True,
            "LIBERO bridge must record its full policy boot")
    _libero_private_boot(boot.get("boot_options"))
    environment = _libero_environment(qualification)
    require(same_json(_libero_environment(boot), environment)
            and same_json(_libero_environment(result), environment), "LIBERO bridge/host checkpoint environment mismatch")
    previous = -1
    for row in rows:
        require(same_json(_libero_identity(row), take.raw["pi05_profile"]), "LIBERO bridge record profile mismatch")
        for key in ("robot", "suite", "task", "seed"):
            require(same_json(row.get(key), take.raw[key]), f"LIBERO bridge record mismatch: {key}")
        require(row.get("boot_id") == take.raw["boot_id"], "LIBERO bridge record boot_id mismatch")
        timestamp = integer(row.get("monotonic_ns"), "LIBERO bridge monotonic_ns")
        require(timestamp > previous, "LIBERO bridge clocks must be strictly ordered")
        previous = timestamp
    require(boot["monotonic_ns"] < ready[0]["monotonic_ns"] < terminal["monotonic_ns"],
            "LIBERO bridge boot and completion clocks are inconsistent")
    final = result.get("final_environment")
    require(isinstance(final, dict) and terminal.get("success") is True and final.get("success") is True
            and terminal.get("cleanup_errors") == [] and final.get("cleanup_errors") == [],
            "LIBERO bridge and host must record successful clean completion")
    total = integer(terminal.get("env_steps"), "LIBERO bridge final env_steps", 1)
    require(same_json(result.get("env_steps"), total) and same_json(final.get("env_steps"), total),
            "LIBERO bridge and host final environment steps differ")
    actuating, begin = False, None
    for row in rows:
        if row.get("event") == "tool_begin":
            begin = row
        elif row.get("event") == "tool_end":
            if row.get("name") in {"pi0_pick", "pi0_doubled"}:
                require(begin is not None and begin.get("name") == row["name"],
                        "LIBERO Pi0.5 motion needs its matching native tool begin")
                before = integer(row.get("env_steps_before"), "LIBERO env_steps_before")
                after = integer(row.get("env_steps_after"), "LIBERO env_steps_after")
                require(before <= after <= total, "LIBERO Pi0.5 steps contradict the native bridge total")
                value = row.get("value")
                payload = value
                if isinstance(value, dict) and isinstance(value.get("log"), dict) and "state" in value:
                    payload = value["log"].get("result")
                actuating |= (after > before and _libero_call_succeeded(payload) and _libero_call_succeeded(value)
                              and ready[0]["monotonic_ns"] < begin["monotonic_ns"]
                              and row["monotonic_ns"] < terminal["monotonic_ns"]
                              and take.started_ns <= begin["monotonic_ns"] < row["monotonic_ns"] <= take.raw["ended_ns"])
            begin = None
    require(actuating, "LIBERO harness needs native successful positive-step Pi0.5 motion within the take")
    return [bridge_ref]


def validate_qualification(take: Take, reference: dict, *, evolution=False) -> list[dict]:
    proof = verified_source(take, reference, "verification.qualification")
    proof_path = Path(proof["path"])
    qualification = read_json(proof_path)
    native = qualification.get("schema") == "pyrua-demo-native-qualification-v1"
    require(native or qualification.get("schema") == "pyrua-demo-model-qualification-v1",
            "Unknown model qualification schema")
    for key in ("episode", "task", "seed", "model", "boot_id", "no_vla"):
        require(same_json(qualification.get(key), take.raw[key]), f"Qualification identity mismatch: {key}")
    libero = _libero_take(take.raw)
    if libero:
        require(evolution, "Full LIBERO Pi0.5 takes are only eligible for evolution")
        require(native == (take.raw["arm"] == "baseline"),
                "LIBERO qualification schema must match the native baseline or bridge harness arm")
        profile = _libero_identity(take.raw)
        require(same_json(_libero_identity(qualification), profile), "Qualification identity mismatch: pi05_profile")
        for key in ("robot", "suite"):
            require(same_json(qualification.get(key), take.raw[key]), f"Qualification identity mismatch: {key}")
    elif take.raw["no_vla"] is False:
        profile = validate_rldx_profile(take.raw.get("rldx_profile"))
        require(same_json(validate_rldx_profile(qualification.get("rldx_profile")), profile),
                "Qualification identity mismatch: rldx_profile")
    effort_key = "reasoning_effort" if native else "effort"
    require(qualification.get(effort_key) == take.raw["effort"], "Qualification effort mismatch")
    expected_arm = "original-1.0/cells" if native else take.raw["arm"]
    require(qualification.get("arm") == expected_arm and (not native or take.raw["arm"] == "baseline"),
            "Qualification arm mismatch")
    success = qualification.get('environment_success')
    status = qualification.get('host_status')
    require(type(success) is bool and 'transport_terminal' in qualification
            and qualification['transport_terminal'] is None,
            'Model execution and the simulator verdict are required, not a transport failure')
    if evolution and not libero:
        require(status in {'completed', 'call_budget'} and qualification.get('qualified') is (success and status == 'completed'),
                'Evolution footage needs an observed terminal task outcome')
    else:
        require(qualification.get('qualified') is True and success and status == 'completed',
                'This film requires normal qualified task completion')
    integer(qualification.get("actual_requests"), "qualification actual_requests", 1)
    integer(qualification.get("stateful_calls"), "qualification stateful_calls", 1)
    a_key, b_key = ("started_monotonic_ns", "ended_monotonic_ns") if native else ("started_ns", "ended_ns")
    a = integer(qualification.get(a_key), a_key)
    b = integer(qualification.get(b_key), b_key)
    require(a <= take.started_ns < take.raw["ended_ns"] <= b, "Take clocks fall outside the qualified run")
    if native:
        source = {"path": qualification.get("original_result"), "sha256": qualification.get("result_sha256")}
    else:
        source = qualification.get("source")
    require(isinstance(source, dict), "Qualification must cite a raw result source")
    source = dict(source)
    source["path"] = str(local_path(proof_path.parent, source.get("path"), "qualification source"))
    raw_result = verified_source(take, source, "qualification source")
    require(raw_result["path"] != proof["path"], "Qualification cannot cite itself")
    dependencies = []
    if evolution or take.raw["no_vla"] is False:
        result = read_json(Path(raw_result['path']))
        require(result.get('status') == status and result.get('environment_success' if native else 'success') is success
                and result.get('task') == take.raw['task'] and result.get('seed') == take.raw['seed'],
                'Task outcome shown in the film differs from the native result')
        raw_result['task_outcome'] = {'success': success, 'host_status': status}
        if libero:
            raw_result["policy_environment"] = _libero_environment(qualification)
            raw_result["physical_steps"] = integer(result.get("env_steps"), "LIBERO result env_steps", 1)
            if native and "env_steps_total" in result:
                require(same_json(result["env_steps_total"], raw_result["physical_steps"]),
                        "LIBERO native final frame counter differs from its complete call ledger")
            for key in ("robot", "suite", "task", "seed", "model"):
                require(same_json(result.get(key), take.raw[key]), f"LIBERO raw result mismatch: {key}")
            require(result.get("reasoning_effort" if native else "main_reasoning_effort") == take.raw["effort"],
                    "LIBERO raw result effort mismatch")
            require("rldx_profile" not in result and ("no_vla" not in result or result["no_vla"] is False),
                    "LIBERO raw result contradicts full Pi0.5")
            if not native or "pi05_profile" in result:
                require(same_json(_libero_identity(result), profile), "LIBERO raw result profile mismatch")
            generation = result.get("generation") or {}
            require(isinstance(generation, dict) and not generation.get("errors")
                    and all(not result.get(key) for key in ("error", "errors", "host_errors", "cleanup_errors")),
                    "LIBERO footage requires clean model and host completion")
            if "returncode" in generation:
                require(type(generation["returncode"]) is int and generation["returncode"] == 0,
                        "LIBERO footage requires a clean model exit")
            if native:
                dependencies = _validate_native_libero(take, qualification, proof_path, result, Path(raw_result["path"]))
            else:
                require(result.get("episode") == take.raw["episode"] and type(result.get("exit_code")) is int
                        and result["exit_code"] == 0, "LIBERO footage requires its clean completed host")
                dependencies = _validate_bridge_libero(take, qualification, proof_path, result)
        elif take.raw["no_vla"] is False:
            if native:
                dependencies = validate_native_rldx(take, qualification, proof_path, result, Path(raw_result["path"]))
            else:
                require(result.get("no_vla") is False
                        and same_json(validate_rldx_profile(result.get("rldx_profile")), profile),
                        "Raw result identity mismatch: rldx_profile/no_vla")
    return [proof, raw_result, *dependencies]


def validate_evidence(take: Take, mode: str) -> None:
    verification = take.raw.get("verification")
    require(isinstance(verification, dict) and verification.get("schema") == "pyrua-demo-verification-v1",
            "Take needs normalizer verification: pyrua-demo-verification-v1")
    require(verification.get("real_capture") is True and verification.get("clock") == "node_monotonic_ns",
            "Take must bind real node-monotonic camera evidence")
    validate_policy_pair(take.raw, take.raw, mode)
    sources = validate_capture(take, verification.get("capture"))
    if mode == "acceptance":
        require(take.raw["model"] == "none" and take.raw["effort"] == "none"
                and verification.get("normal_model_run") is False,
                "Acceptance is an explicit no-model engineering check")
        require(all(e.kind in {"action", "disturbance"} for e in take.events),
                "No synthetic model, decision, admission, early-stop, reuse or token events in acceptance")
    else:
        require(take.raw["model"].lower() not in {"none", "mock", "fixture", "synthetic"}
                and verification.get("normal_model_run") is True,
                "Formal modes require normal real-model evidence on both arms")
        qualified = validate_qualification(take, verification.get('qualification'), evolution=mode == 'evolution')
        if _libero_take(take.raw):
            require(same_json(sources[1]["policy_environment"], qualified[1]["policy_environment"]),
                    "LIBERO camera and qualified policy checkpoint environment mismatch")
            require(sources[2]["physical_steps"] == qualified[1]["physical_steps"],
                    "LIBERO camera coverage physical steps differ from the qualified episode")
        sources += qualified
        require(any(e.kind == "main" and e.end_ns > e.start_ns for e in take.events)
                and any(e.kind == "action" and e.end_ns > e.start_ns for e in take.events),
                "Formal takes need measured model and action intervals")
        if take.raw["arm"] == "harness" and mode != "evolution":
            mechanism = {"early_stop": "early_stop", "async_admission": "admit"}[mode]
            require(any(e.kind == mechanism for e in take.events), f"Missing genuine {mechanism} evidence")
            if mode == "async_admission":
                blue = [e for e in take.events if e.kind in {"prewrite", "fork"}]
                foreground = [e for e in take.events if e.kind in {"main", "action"}]
                require(any(max(a.start_ns, b.start_ns) < min(a.end_ns, b.end_ns)
                            for a in blue for b in foreground),
                        "Async admission needs measured preparation/foreground overlap")
    for event in take.events:
        source = (verified_source(take, event.raw.get("source"), f"events[{event.index}].source")
                  if mode == "acceptance" else verified_event_source(take, event))
        sources.append(source)
    if take.sources is not None:
        require(take.sources == sources, "Evidence changed during rendering")
    take.sources = sources


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="pyrua-demo-edit-v1 JSON; take paths are relative to it")
    parser.add_argument("output", type=Path, help="fresh .mp4; acceptance requires an acceptance- filename")
    parser.add_argument("--receipt", type=Path, help="fresh JSON receipt (default OUTPUT.mp4.receipt.json)")
    parser.add_argument("--font", type=Path, help="Chinese-capable TrueType/OpenType font; auto-detect Noto/WenQuanYi otherwise")
    args = parser.parse_args()
    try:
        result = render(args.plan, args.output, args.receipt, args.font)
    except (InputError, OSError, ImportError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"demo_render: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
