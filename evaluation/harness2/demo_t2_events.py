"""Evidence-only T2 normalization; importing this module never runs an episode.

API: collect_t2(run_root: Path) -> list[dict]. ``run_root/host`` (or a legacy
flat host directory) contains episode.json, trace.jsonl, control/host-result.json,
and repository-after/{modules,.evolution-audit/*.json}. Original files are never
modified. An absent measurement yields no completed event, NOT a zero count.
Malformed evidence raises EvidenceError without quoting private record contents.

Cold attribution requires a closed native subagent run, a unique product
materialization for its symbol, and a returned-source digest matching both the
published audit and archived module. The product seq/callId must join exactly one
native harness2/plugin-event marker in the same root session/call. Fork completion
and any observed dispatcher return must precede that materialization boundary,
not merely the later run_code end. Captures without that native boundary are
unobserved. The returned-source digest comes from the
original child's structured_output invocation or the optional observer below;
a materialized catalog entry or a completed subagent alone is insufficient.
Repeated producers are attributed only when their returned versions distinguish
one accepted producer; equal or unobserved candidate versions remain ambiguous.

Warm attribution additionally requires proof/t2-runtime.jsonl from the OPTIONAL
live observer. Product usage nonces have no call identity or monotonic timestamp
by themselves. No timestamp-nearest join or wall-clock conversion is permitted.
A positive completedCounts value is a completed invocation even if the enclosing
program later fails; partial coverage is explicitly a lower bound. Entry counts,
catalog lookups, missing completion counters, and changed modules are not hits.
The observer's start/end manifests, per-call manifests, original usage journals,
and episode before/after hashes must agree, with no module mutation in the run.

runtime_observer_source() returns an ES module for a parent-controlled capture.
Write that text to a runtime .mjs file OUTSIDE the checkout and load its absolute
path with a Cordis patch entry (after the code-evolution patch)::

    - insert:
        - id: harness2-t2-evidence
          name: /absolute/runtime/t2-observer.mjs

It exports name='harness2-t2-evidence', inject=['codeEvolution','tools']; set
PYRUALEAN_T2_EVIDENCE=/absolute/run/host/proof/t2-runtime.jsonl and the existing
PYRUALEAN_MODEL_EPISODE. The output must not exist. Capture through normal Cordis
plugin disposal or orderly Node exit (observer/end); copy it and the normal
repository-after archive. Abrupt termination without a healthy end is unobserved.
The observer only delegates existing dispatcher/governance/tool calls. It never
selects work, changes arguments/results, submits model calls, or writes the code
repository. Observer I/O failures invalidate the proof, not product execution.
Only public identities, local hrtime timestamps and digests are persisted; no
source, prompt, reasoning, tool arguments/results or exception messages are kept.

Output records use existing renderer kinds fork/reuse and include raw_sources
with run-root-relative paths, whole-file SHA256 and exact JSON pointer/JSONL line.
The parent persists these DERIVED records, then cites their own file/record as
renderer source; raw_sources are not a substitute for that renderer contract.
Forks carry fork_id (= native runId), fork_name, artifact_id (= symbol ID), and
version_sha256 (= SHA256 of module bytes). Reuse value/unit/value_scope are a
positive integer / 'calls' / 'completed_function_invocations'. Its point timestamp
is the actual usage-journal receipt, not an invented per-function execution span.
Native enclosing call/stream intervals are separately referenced. The observed
execute-to-materialized window is reported as timing.execute_to_materialized,
separately from product waitMs (a performance.now duration). Neither is direct
child wait. Direct child wait and full-vs-streaming comparisons remain unobserved;
no counterfactual speedup is computed. This collector makes no task-success or
video-qualification claim.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any


_RUNTIME_SCHEMA = "pyrua-demo-t2-runtime-v1"
_MATERIALIZED = "plugin:dsh-code-evolution/materialized"
_SHA = re.compile(r"[0-9a-f]{64}\Z")


class EvidenceError(ValueError):
    """An original evidence file is malformed or cannot be safely identified."""


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and len(value) <= 1024


def _ns(value: Any) -> int | None:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value):
        return int(value)
    return None


def _pointer(*parts: Any) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def _symbol(value: Any) -> tuple[str, str] | None:
    if not _text(value) or "." not in value or any(c.isspace() for c in value):
        return None
    module, name = value.rsplit(".", 1)
    path = PurePosixPath(module)
    if (not module or path.is_absolute() or str(path) != module or "\\" in module
            or any(part in {".", ".."} or part.startswith(".") for part in path.parts)
            or not name.replace("$", "_").isidentifier()):
        return None
    return module, name


@dataclass(frozen=True)
class _Record:
    data: dict
    source: dict

    def ref(self, *parts: Any) -> dict:
        return {**self.source, "pointer": self.source.get("pointer", "") + _pointer(*parts)}


class _Files:
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self.digests: dict[Path, str] = {}

    def path(self, path: Path) -> Path:
        # Evidence must travel with the capture; never follow a live repository,
        # a symlink, or an absolute path embedded in an episode/result record.
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            raise EvidenceError("Evidence path escapes the run root") from None
        cursor = self.root
        for part in relative.parts:
            cursor /= part
            if cursor.is_symlink():
                raise EvidenceError("Symlink evidence is not supported")
        return path

    def ref(self, path: Path, pointer: str = "", line: int | None = None) -> dict:
        path = self.path(path)
        if path not in self.digests:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            self.digests[path] = digest.hexdigest()
        result = {"path": path.relative_to(self.root).as_posix(),
                  "sha256": self.digests[path], "pointer": pointer}
        if line is not None:
            result["line"] = line
        return result

    def json(self, path: Path) -> Any:
        path = self.path(path)
        try:
            body = path.read_bytes()
            self.digests[path] = hashlib.sha256(body).hexdigest()
            return json.loads(body)
        except (ValueError, UnicodeError):
            raise EvidenceError("Malformed JSON evidence") from None

    def jsonl(self, path: Path, project) -> list[_Record]:
        path = self.path(path)
        if not path.is_file():
            return []
        projected = []
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    digest.update(line)
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise EvidenceError("JSONL evidence record is not an object")
                    selected = project(value)
                    if selected is not None:
                        projected.append((number, selected))
        except (ValueError, UnicodeError):
            raise EvidenceError("Malformed JSONL evidence") from None
        self.digests[path] = digest.hexdigest()
        return [_Record(data, self.ref(path, line=number)) for number, data in projected]


def _trace_projection(row: dict) -> dict:
    result = {key: row[key] for key in (
        "event", "episode", "monotonicNs", "runId", "id", "label", "stopReason",
        "host", "pid", "sessionId", "agentId", "callId", "name", "nested",
        "plugin_type", "seq", "call_id",
    ) if key in row}
    frame = row.get("frame")
    if row.get("event") == "agent/assistant-stream" and isinstance(frame, dict):
        result["frame"] = {key: frame[key] for key in ("type", "attemptId") if key in frame}
    if row.get("event") == "tools/execute-start" and row.get("name") == "structured_output":
        arguments = row.get("arguments")
        pointer = "/arguments/source"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = None
            pointer = "/arguments"
        if isinstance(arguments, dict) and isinstance(arguments.get("source"), str):
            result["source_sha256"] = hashlib.sha256(arguments["source"].encode()).hexdigest()
            result["source_pointer"] = pointer
    return result


def _product_events(files: _Files, host: Path) -> list[_Record]:
    path = host / "control" / "host-result.json"
    if not path.is_file():
        return []
    native = files.json(path)
    run = native.get("run_result") if isinstance(native, dict) else None
    events = run.get("events") if isinstance(run, dict) else None
    if not isinstance(events, list):
        return []
    selected = []
    for index, event in enumerate(events):
        if not isinstance(event, dict) or event.get("type") != _MATERIALIZED:
            continue
        data = event.get("data")
        if isinstance(data, dict):
            payload = {key: data[key] for key in (
                "callId", "originalSha256", "executableSha256", "handoff", "waitMs",
                "implemented", "improved", "reused",
            ) if key in data}
            selected.append(_Record({**payload, "seq": event.get("seq")},
                                    files.ref(path, _pointer("run_result", "events", index))))
    return selected


def _audit_projection(row: dict) -> dict:
    selected = {key: row[key] for key in (
        "kind", "version", "runId", "coverage", "outcome", "counts", "completedCounts",
        "modulePath", "operation", "previousDigest", "nextDigest", "txId",
    ) if key in row}
    if row.get("kind") != "runtime-usage":
        after, before = row.get("after"), row.get("before")
        selected["source_verified"] = (
            isinstance(after, str) and hashlib.sha256(after.encode()).hexdigest() == row.get("nextDigest")
            and (before is None and row.get("previousDigest") is None
                 or isinstance(before, str) and hashlib.sha256(before.encode()).hexdigest() == row.get("previousDigest"))
        )
    return selected


def _audits(files: _Files, repository: Path) -> dict[str, _Record]:
    directory = files.path(repository / ".evolution-audit")
    if not directory.is_dir():
        return {}
    result = {}
    for path in sorted(directory.glob("*.json")):
        row = files.json(path)
        if not isinstance(row, dict):
            raise EvidenceError("Audit record is not an object")
        result[path.name] = _Record(_audit_projection(row), files.ref(path))
    return result


def _module(files: _Files, repository: Path, module: str, digest: str) -> dict | None:
    candidates = [repository / (module + suffix) for suffix in (".py", ".ts")]
    present = [files.path(path) for path in candidates if path.exists()]
    if len(present) != 1:
        return None
    ref = files.ref(present[0])
    return ref if ref["sha256"] == digest else None


def _groups(records: list[_Record], key) -> dict[Any, list[_Record]]:
    result: dict[Any, list[_Record]] = defaultdict(list)
    for row in records:
        result[key(row.data)].append(row)
    return result


def _interval(start: _Record, end: _Record) -> tuple[int, int] | None:
    a, b = _ns(start.data.get("monotonicNs")), _ns(end.data.get("monotonicNs"))
    return (a, b) if a is not None and b is not None and a <= b else None


def _calls(trace: list[_Record], children: set[str]) -> dict[str, tuple[_Record, _Record]]:
    relevant = [row for row in trace if row.data.get("event") in {"tools/execute-start", "tools/execute-end"}
                and row.data.get("name") == "run_code" and row.data.get("nested") is False
                and row.data.get("sessionId") not in children and _text(row.data.get("callId"))]
    calls = {}
    for call, rows in _groups(relevant, lambda row: row["callId"]).items():
        starts = [row for row in rows if row.data["event"] == "tools/execute-start"]
        ends = [row for row in rows if row.data["event"] == "tools/execute-end"]
        if (len(starts) == len(ends) == 1 and _interval(starts[0], ends[0]) is not None
                and _text(starts[0].data.get("sessionId"))
                and starts[0].data.get("sessionId") == ends[0].data.get("sessionId")):
            calls[call] = (starts[0], ends[0])
    return calls


def _materialization_commits(trace: list[_Record], products: dict, calls: dict) -> dict[str, _Record]:
    def sequence(value):
        return type(value) is int and 0 <= value <= 9_007_199_254_740_991

    markers = [row for row in trace if row.data.get("event") == "harness2/plugin-event"]
    by_sequence = _groups([row for row in markers if _text(row.data.get("sessionId"))
                           and sequence(row.data.get("seq"))],
                          lambda row: (row["sessionId"], row["seq"]))
    by_call = _groups([row for row in markers if row.data.get("plugin_type") == _MATERIALIZED
                       and _text(row.data.get("call_id"))], lambda row: row["call_id"])
    products_by_sequence = _groups([row for row in products.values() if sequence(row.data.get("seq"))],
        lambda row: (calls[row["callId"]][0].data["sessionId"], row["seq"]))
    result = {}
    for call_id, product in products.items():
        candidates = by_call.get(call_id, [])
        if len(candidates) != 1 or not sequence(product.data.get("seq")):
            continue
        marker = candidates[0]
        session = calls[call_id][0].data["sessionId"]
        key = (session, product.data["seq"])
        if (marker.data.get("sessionId") != session or not sequence(marker.data.get("seq"))
                or marker.data["seq"] != product.data["seq"] or len(by_sequence.get(key, [])) != 1
                or len(products_by_sequence.get(key, [])) != 1):
            continue
        start, end = _interval(*calls[call_id])
        timestamp = _ns(marker.data.get("monotonicNs"))
        if (timestamp is not None and start <= timestamp <= end
                and calls[call_id][0].source["line"] < marker.source["line"] < calls[call_id][1].source["line"]):
            result[call_id] = marker
    return result


def _materialization_window(product: _Record, call: tuple[_Record, _Record], marker: _Record | None) -> dict:
    if marker is None:
        return {"status": "unobserved"}
    start, _ = _interval(*call)
    end = _ns(marker.data["monotonicNs"])
    return {"status": "observed", "start_ns": start, "end_ns": end, "value": end - start,
            "unit": "ns", "clock": "node_monotonic_ns",
            "measurement_scope": "execute_to_materialized_notification_not_child_wait",
            "raw_sources": [call[0].ref(), marker.ref(), product.ref()]}


def _streams(trace: list[_Record], children: set[str]) -> list[dict] | None:
    relevant = [row for row in trace if row.data.get("event") == "agent/assistant-stream"
                and row.data.get("sessionId") not in children
                and row.data.get("frame", {}).get("type") in {"start", "end"}]
    if not relevant:
        return None
    streams = []
    for (session, attempt), rows in _groups(relevant, lambda row: (row.get("sessionId"), row["frame"].get("attemptId"))).items():
        if not _text(session) or not _text(attempt):
            return None
        starts = [row for row in rows if row.data["frame"]["type"] == "start"]
        ends = [row for row in rows if row.data["frame"]["type"] == "end"]
        if len(starts) != 1 or len(ends) != 1:
            return None
        interval = _interval(starts[0], ends[0])
        if interval is None:
            return None
        streams.append({"start_ns": interval[0], "end_ns": interval[1],
                        "raw_sources": [starts[0].ref(), ends[0].ref()]})
    return streams


def _union(intervals: list[tuple[int, int]]) -> int:
    total, last = 0, None
    for start, end in sorted(intervals):
        total += max(0, end - max(start, last if last is not None else start))
        last = end if last is None else max(last, end)
    return total


def _timing(episode: _Record, materialized: _Record, interval: tuple[int, int], streams: list[dict] | None,
            materialization_window: dict | None = None) -> dict:
    mode = episode.data.get("evolution")
    result = {
        "mode": {"status": "observed", "value": mode, "raw_sources": [episode.ref("evolution")]}
                if mode in {"full", "streaming"} else {"status": "unobserved"},
        "child_wait": {"status": "unobserved"},
        "full_vs_streaming": {"status": "unobserved", "reason": "single_capture_no_counterfactual"},
        "materialization_wait": {"status": "unobserved"},
        "execute_to_materialized": materialization_window if materialization_window is not None else {"status": "unobserved"},
        "main_stream_overlap": {"status": "unobserved"},
    }
    wait = materialized.data.get("waitMs")
    if type(wait) in (int, float) and math.isfinite(wait) and wait >= 0:
        result["materialization_wait"] = {"status": "observed", "value": wait, "unit": "ms",
            "clock": "node_performance_now_duration", "measurement_scope": "materialization_not_child_wait",
            "raw_sources": [materialized.ref("data", "waitMs")]}
    if streams is not None:
        a, b = interval
        intersections = [(max(a, row["start_ns"]), min(b, row["end_ns"])) for row in streams
                         if max(a, row["start_ns"]) < min(b, row["end_ns"])]
        result["main_stream_overlap"] = {"status": "observed", "value": _union(intersections),
            "unit": "ns", "clock": "node_monotonic_ns", "main_stream_intervals": streams,
            "measurement_scope": "native_interval_intersection_not_child_wait"}
    return result


def _snapshot(value: Any) -> bool:
    return (isinstance(value, dict) and all(isinstance(value.get(key), dict) for key in ("modules", "audit"))
            and all(_text(name) and _sha(digest) for key in ("modules", "audit") for name, digest in value[key].items()))


def _observer(files: _Files, host: Path, episode: dict, identities: set[tuple],
              bounds: tuple[int, int] | None) -> list[_Record]:
    def project(row):
        return {key: row[key] for key in (
            "schema", "event", "episode", "monotonicNs", "host", "boot_id", "pid", "mode",
            "healthy", "before", "after", "callId", "sessionId", "runId", "childId",
            "fork_name", "artifact_id", "source_sha256", "audit_name", "audit_sha256",
        ) if key in row}
    rows = files.jsonl(host / "proof" / "t2-runtime.jsonl", project)
    if not rows:
        return []
    starts = [row for row in rows if row.data.get("event") == "observer/start"]
    ends = [row for row in rows if row.data.get("event") == "observer/end"]
    if len(starts) != 1 or len(ends) != 1 or rows[0] is not starts[0] or rows[-1] is not ends[0]:
        return []
    header, terminal = starts[0].data, ends[0].data
    if (any(row.data.get("schema") != _RUNTIME_SCHEMA or row.data.get("episode") != episode["episode"] for row in rows)
            or any(row.data.get("event") == "observer/error" for row in rows)
            or terminal.get("healthy") is not True or not _snapshot(header.get("before"))
            or not _snapshot(terminal.get("after")) or not _text(header.get("boot_id"))
            or (header.get("host"), header.get("pid")) not in identities
            or header.get("mode") != episode.get("evolution")):
        return []
    previous = None
    for row in rows:
        current = _ns(row.data.get("monotonicNs"))
        if current is None or previous is not None and current < previous:
            return []
        previous = current
    if (bounds is None or _ns(header.get("monotonicNs")) > bounds[0]
            or _ns(terminal.get("monotonicNs")) < bounds[1]):
        return []
    return rows


def _usage_valid(row: dict) -> bool:
    counts, done, coverage = row.get("counts"), row.get("completedCounts"), row.get("coverage")
    if (type(row.get("version")) is not int or row["version"] != 2
            or row.get("kind") != "runtime-usage" or not _text(row.get("runId"))
            or row.get("outcome") not in {"succeeded", "failed", "aborted"}
            or not isinstance(counts, dict) or not isinstance(done, dict) or coverage not in {"complete", "partial"}):
        return False
    if any(_symbol(symbol) is None or type(count) is not int or count < 0 for symbol, count in counts.items()):
        return False
    if any(symbol not in counts or type(count) is not int or not 0 <= count <= counts[symbol] for symbol, count in done.items()):
        return False
    return coverage != "complete" or counts.keys() == done.keys()


def _unchanged_audit(before: dict, after: dict, audits: dict[str, _Record], module: str) -> bool:
    if any(after.get(name) != digest for name, digest in before.items()):
        return False
    for name, digest in after.items():
        if before.get(name) == digest:
            continue
        record = audits.get(name)
        if record is None or record.source["sha256"] != digest:
            return False
        if record.data.get("kind") != "runtime-usage":
            # An unknown mutation record prevents a claim of unchanged state.
            if not _text(record.data.get("modulePath")) or record.data["modulePath"] == module:
                return False
    return True


def _submission_label(child, submitted_by_child, products, after):
    """An optional SDK label may be absent. Resolve only an exact, unique published source."""
    submissions = submitted_by_child.get(child, ())
    if len(submissions) != 1:
        return None
    digest = submissions[0].data['source_sha256']
    matches = []
    for product in products.values():
        for field, operation in (('implemented', 'implement'), ('improved', 'improve')):
            for symbol in product.data.get(field) or ():
                parsed = _symbol(symbol)
                if parsed and after.get(parsed[0]) == digest:
                    matches.append(f'{operation}: {symbol}')
    return matches[0] if len(matches) == 1 else None


def collect_t2(run_root: Path) -> list[dict]:
    """Read a CLOSED capture and return only attributable completed T2 events.

    Empty output means no qualifying measurement, not zero work or task failure.
    Returned raw_sources are relative to run_root, including with the flat layout.
    This function performs no writes, process launches, remote I/O, or model calls.
    """
    files = _Files(Path(run_root))
    host = files.root / "host" if (files.root / "host").is_dir() else files.root
    ep_path = host / "episode.json"
    raw_episode = files.json(ep_path)
    if not isinstance(raw_episode, dict) or not _text(raw_episode.get("episode")):
        raise EvidenceError("Missing episode identity")
    episode = _Record({key: raw_episode[key] for key in (
        "episode", "evolution", "repository_before", "repository_after", "runtime_usage_new", "usage_before",
    ) if key in raw_episode}, files.ref(ep_path))
    if isinstance(episode.data.get("runtime_usage_new"), list):
        episode.data["runtime_usage_new"] = [_audit_projection(row) if isinstance(row, dict) else None
                                           for row in episode.data["runtime_usage_new"]]
    del raw_episode
    ep = episode.data
    trace = [row for row in files.jsonl(host / "trace.jsonl", _trace_projection)
             if row.data.get("episode") == ep["episode"]]
    identities = {(row.data.get("host"), row.data.get("pid")) for row in trace
                  if row.data.get("event") == "agent/created" and _text(row.data.get("host"))
                  and type(row.data.get("pid")) is int}
    # One original native process only: no merged clocks or invented conversion.
    if len(identities) != 1:
        return []
    timestamps = [_ns(row.data.get("monotonicNs")) for row in trace]
    valid_times = [value for value in timestamps if value is not None]
    if valid_times != sorted(valid_times):
        raise EvidenceError("Native trace monotonic clock moves backwards")
    starts = [row for row in trace if row.data.get("event") == "subagent/start"]
    children = {row.data["id"] for row in starts if _text(row.data.get("id"))}
    calls = _calls(trace, children)
    materialized = _product_events(files, host)
    materialized_calls = _groups(materialized, lambda row: row.get("callId"))
    products = {call: rows[0] for call, rows in materialized_calls.items()
                if call in calls and len(rows) == 1}
    commits = _materialization_commits(trace, products, calls)
    repository = host / "repository-after"
    audits = _audits(files, repository)
    before, after = ep.get("repository_before"), ep.get("repository_after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return []
    observer = _observer(files, host, ep, identities, (valid_times[0], valid_times[-1]) if valid_times else None)
    streams = _streams(trace, children)
    native_ends = _groups([row for row in trace if row.data.get("event") == "subagent/end"], lambda row: row.get("runId"))
    native_starts = _groups(starts, lambda row: row.get("runId"))
    submitted_by_child = _groups([row for row in trace if row.data.get('event') == 'tools/execute-start'
                                  and row.data.get('name') == 'structured_output' and 'source_sha256' in row.data],
                                 lambda row: row.get('sessionId'))
    fork_labels = {row.data.get('runId'): row.data.get('label') or
                   _submission_label(row.data.get('id'), submitted_by_child, products, after) for row in starts}
    labels = _groups(starts, lambda row: fork_labels[row.get('runId')])
    returned = _groups([row for row in observer if row.data.get("event") == "dispatcher/returned"], lambda row: row.get("runId"))
    attributed_sources = {}
    results = []
    for run_id, fork_starts in native_starts.items():
        ends = native_ends.get(run_id, [])
        if not _text(run_id) or len(fork_starts) != 1 or len(ends) != 1:
            continue
        start, end = fork_starts[0], ends[0]
        label, child = fork_labels[run_id], start.data.get('id')
        interval = _interval(start, end)
        if (not _text(label) or ": " not in label or not _text(child) or child != end.data.get("id")
                or end.data.get("stopReason") != "completed" or interval is None):
            continue
        operation, symbol = label.split(": ", 1)
        parsed = _symbol(symbol)
        if operation not in {"implement", "improve"} or parsed is None:
            continue
        module, _ = parsed
        field = "implemented" if operation == "implement" else "improved"
        matching = [record for record in products.values() if isinstance(record.data.get(field), list)
                    and record.data[field].count(symbol) == 1]
        if len(matching) != 1:
            continue
        product = matching[0]
        call_id = product.data["callId"]
        call = calls[call_id]
        commit = commits.get(call_id)
        if commit is None:
            continue
        committed_ns = _ns(commit.data["monotonicNs"])
        if interval[1] > committed_ns or end.source["line"] >= commit.source["line"]:
            continue
        digests, source_refs = set(), []
        submitted = submitted_by_child.get(child, ())
        if len(submitted) == 1:
            row = submitted[0]
            timestamp = _ns(row.data.get("monotonicNs"))
            if timestamp is not None and interval[0] <= timestamp <= interval[1]:
                digests.add(row.data["source_sha256"])
                source_refs.append({**row.ref(), "pointer": row.data["source_pointer"]})
        bound = returned.get(run_id, [])
        if len(bound) > 1:
            continue
        if len(bound) == 1:
            row = bound[0]
            timestamp = _ns(row.data.get("monotonicNs"))
            if (row.data.get("childId") != child or row.data.get("fork_name") != label
                    or row.data.get("artifact_id") != symbol or not _sha(row.data.get("source_sha256"))
                    or timestamp is None or not interval[1] <= timestamp <= committed_ns):
                continue
            digests.add(row.data["source_sha256"])
            source_refs.extend([row.ref(), observer[0].ref(), observer[-1].ref()])
        if len(digests) != 1:
            continue
        digest = next(iter(digests))
        attributed_sources[run_id] = digest
        if before.get(module) == digest or after.get(module) != digest:
            continue
        publications = [row for row in audits.values() if row.data.get("modulePath") == module
                        and row.data.get("operation") == operation and row.data.get("nextDigest") == digest
                        and row.data.get("previousDigest") == before.get(module) and row.data.get("source_verified") is True]
        module_ref = _module(files, repository, module, digest)
        if len(publications) != 1 or module_ref is None:
            continue
        results.append({"episode": ep["episode"], "kind": "fork", "start_ns": interval[0], "end_ns": interval[1],
            "label": label, "outcome": "completed", "fork_id": run_id, "fork_name": label,
            "artifact_id": symbol, "version_sha256": digest, "call_id": product.data["callId"],
            "clock": "node_monotonic_ns", "measurement_scope": "native_subagent_lifetime",
            "raw_sources": [start.ref(), end.ref(), product.ref(), commit.ref(), publications[0].ref(), module_ref,
                            *(row.ref() for row in call), episode.ref("repository_before"),
                            episode.ref("repository_after"), *source_refs],
            "timing": _timing(episode, product, interval, streams, _materialization_window(product, call, commit))})
    unambiguous = []
    for event in results:
        for peer in labels[event["fork_name"]]:
            peer_id = peer.data.get("runId")
            if peer_id == event["fork_id"]:
                continue
            ends = native_ends.get(peer_id, [])
            if (len(ends) == 1 and _text(ends[0].data.get("stopReason"))
                    and ends[0].data["stopReason"] != "completed"):
                continue
            if peer_id in attributed_sources and attributed_sources[peer_id] != event["version_sha256"]:
                continue
            break
        else:
            unambiguous.append(event)
    results = unambiguous
    if observer:
        results.extend(_reuse(files, ep, episode, observer, calls, products, commits, audits, repository))
    identity_refs = [row.ref() for row in trace if row.data.get("event") == "agent/created"
                     and (row.data.get("host"), row.data.get("pid")) in identities]
    node, pid = next(iter(identities))
    clock_identity = {"host": node, "pid": pid, "raw_sources": identity_refs}
    if observer:
        clock_identity = {**clock_identity, "boot_id": observer[0].data["boot_id"],
                          "raw_sources": [*identity_refs, observer[0].ref()]}
    for event in results:
        event["clock_identity"] = clock_identity
        event["raw_sources"].extend(clock_identity["raw_sources"])
    return sorted(results, key=lambda row: (row["start_ns"], row["end_ns"], row["kind"], row["artifact_id"]))


def _reuse(files: _Files, ep: dict, episode: _Record, observer: list[_Record], calls: dict,
           products: dict, commits: dict[str, _Record], audits: dict[str, _Record], repository: Path) -> list[dict]:
    initial, terminal = observer[0], observer[-1]
    baseline, final = initial.data["before"], terminal.data["after"]
    actual_audits = {name: row.source["sha256"] for name, row in audits.items()}
    if final["audit"] != actual_audits or not isinstance(ep.get("runtime_usage_new"), list):
        return []
    new_usage = _groups([_Record(_audit_projection(row), episode.ref("runtime_usage_new", index))
                        for index, row in enumerate(ep["runtime_usage_new"]) if isinstance(row, dict)], lambda row: row.get("runId"))
    receipts = _groups([row for row in observer if row.data.get("event") == "usage/recorded"], lambda row: row.get("runId"))
    call_ends = _groups([row for row in observer if row.data.get("event") == "call/end"], lambda row: row.get("callId"))
    result = []
    for run_id, receipts_for_run in receipts.items():
        usage_rows = new_usage.get(run_id, [])
        if not _text(run_id) or len(receipts_for_run) != 1 or len(usage_rows) != 1 or not _usage_valid(usage_rows[0].data):
            continue
        receipt, usage = receipts_for_run[0], usage_rows[0]
        name = "usage-" + hashlib.sha256(run_id.encode()).hexdigest() + ".json"
        audit = audits.get(name)
        if (audit is None or name in baseline["audit"] or receipt.data.get("audit_name") != name
                or receipt.data.get("audit_sha256") != audit.source["sha256"] or usage.data != audit.data):
            continue
        call_id = receipt.data.get("callId")
        closed = call_ends.get(call_id, [])
        if call_id not in calls or call_id not in products or len(closed) != 1:
            continue
        closed = closed[0]
        call = calls[call_id]
        a, b = _interval(*call)
        timestamp = _ns(receipt.data.get("monotonicNs"))
        close_ns = _ns(closed.data.get("monotonicNs"))
        commit = commits.get(call_id)
        if commit is not None and timestamp is not None and timestamp < _ns(commit.data["monotonicNs"]):
            continue
        if (timestamp is None or close_ns is None or not a <= timestamp <= b or close_ns < timestamp
                or receipt.data.get("sessionId") != call[0].data.get("sessionId")
                or closed.data.get("sessionId") != call[0].data.get("sessionId")
                or not _snapshot(closed.data.get("before")) or not _snapshot(closed.data.get("after"))):
            continue
        for symbol, count in usage.data["completedCounts"].items():
            if count <= 0:
                continue
            module, _ = _symbol(symbol)
            digest = ep["repository_before"].get(module)
            snapshots = [ep["repository_after"], baseline["modules"], final["modules"],
                         closed.data["before"]["modules"], closed.data["after"]["modules"]]
            if (not _sha(digest) or any(snapshot.get(module) != digest for snapshot in snapshots)
                    or not _unchanged_audit(baseline["audit"], final["audit"], audits, module)
                    or not _unchanged_audit(closed.data["before"]["audit"], closed.data["after"]["audit"], audits, module)):
                continue
            module_ref = _module(files, repository, module, digest)
            if module_ref is None:
                continue
            result.append({"episode": ep["episode"], "kind": "reuse", "start_ns": timestamp, "end_ns": timestamp,
                "label": "Completed reuse: " + symbol, "outcome": "completed_hit", "value": count,
                "unit": "calls", "value_scope": "completed_function_invocations",
                "value_is_lower_bound": usage.data["coverage"] == "partial", "coverage": usage.data["coverage"],
                "artifact_id": symbol, "version_sha256": digest, "code_name": symbol,
                "usage_run_id": run_id, "call_id": call_id, "enclosing_program_outcome": usage.data["outcome"],
                "clock": "node_monotonic_ns", "measurement_scope": "persisted_usage_receipt",
                "enclosing_call": {"start_ns": a, "end_ns": b, "raw_sources": [row.ref() for row in call]},
                "raw_sources": [receipt.ref(), audit.ref(), usage.ref(), products[call_id].ref(), module_ref,
                                initial.ref(), terminal.ref(), closed.ref(), episode.ref("repository_before"),
                                episode.ref("repository_after"), *(row.ref() for row in call),
                                *([commit.ref()] if commit is not None else [])],
                "timing": _timing(episode, products[call_id], (timestamp, timestamp), None,
                                  _materialization_window(products[call_id], call, commit))})
    return result


def runtime_observer_source() -> str:
    """Return the opt-in, observer-only Cordis ES module documented above."""
    return _RUNTIME_OBSERVER


_RUNTIME_OBSERVER = r'''import { AsyncLocalStorage } from 'node:async_hooks'
import { createHash } from 'node:crypto'
import { closeSync, existsSync, lstatSync, mkdirSync, openSync, readFileSync, readdirSync, writeSync } from 'node:fs'
import { hostname } from 'node:os'
import { dirname, join, relative } from 'node:path'

export const name = 'harness2-t2-evidence'
export const inject = ['codeEvolution', 'tools']
export function apply(ctx) {
  const path = process.env.PYRUALEAN_T2_EVIDENCE
  const episode = process.env.PYRUALEAN_MODEL_EPISODE
  if (!path || !episode) throw new Error('T2 evidence path and episode are required')
  const service = ctx.codeEvolution
  const dispatcher = service.getDispatcher()
  const governance = service.governance
  const originalUsage = governance.recordUsage
  if (!dispatcher || typeof originalUsage !== 'function') throw new Error('T2 observation API unavailable')
  const hash = value => createHash('sha256').update(value).digest('hex')
  const now = () => process.hrtime.bigint().toString()
  const bootId = readFileSync('/proc/sys/kernel/random/boot_id', 'utf8').trim()
  mkdirSync(dirname(path), {recursive: true, mode: 0o700})
  const fd = openSync(path, 'wx', 0o600)
  let failed = false
  let closed = false
  const write = value => {
    const body = Buffer.from(JSON.stringify({schema: 'pyrua-demo-t2-runtime-v1', episode, monotonicNs: now(), ...value}) + '\n')
    let offset = 0
    while (offset < body.length) {
      const count = writeSync(fd, body, offset, body.length - offset)
      if (count <= 0) throw new Error('Incomplete evidence write')
      offset += count
    }
  }
  // Observation failures must never replace a product result or exception.
  // No healthy terminal receipt means the offline collector rejects this proof.
  const observe = operation => {
    if (closed) return undefined
    try { return operation() }
    catch {
      failed = true
      try { write({event: 'observer/error'}) } catch {}
      return undefined
    }
  }
  const snapshot = () => {
    const modules = {}, audit = {}
    const visit = directory => {
      if (lstatSync(directory).isSymbolicLink()) throw new Error('Symlink repository')
      for (const name of readdirSync(directory).sort()) {
        if (name.startsWith('.')) continue
        const path = join(directory, name)
        const stat = lstatSync(path)
        if (stat.isSymbolicLink()) throw new Error('Symlink module')
        if (stat.isDirectory()) visit(path)
        else if (stat.isFile() && /\.(py|ts)$/.test(name)) {
          modules[relative(service.repoDir, path).replace(/\.(py|ts)$/, '')] = hash(readFileSync(path))
        }
      }
    }
    if (existsSync(service.repoDir)) visit(service.repoDir)
    const directory = join(service.repoDir, '.evolution-audit')
    if (existsSync(directory)) {
      if (lstatSync(directory).isSymbolicLink()) throw new Error('Symlink audit directory')
      for (const name of readdirSync(directory).sort()) {
        if (!name.endsWith('.json')) continue
        const path = join(directory, name)
        const stat = lstatSync(path)
        if (stat.isSymbolicLink() || !stat.isFile()) throw new Error('Invalid audit file')
        audit[name] = hash(readFileSync(path))
      }
    }
    return {modules, audit}
  }
  observe(() => write({event: 'observer/start', host: hostname(), pid: process.pid, boot_id: bootId,
    mode: process.env.DSH_CODE_EVOLUTION_STREAMING === '0' ? 'full' : 'streaming', before: snapshot()}))
  const forkScope = new AsyncLocalStorage()
  const callScope = new AsyncLocalStorage()
  ctx.on('subagent/start', info => {
    observe(() => {
      const scope = forkScope.getStore()
      if (scope) scope.forks.push({runId: info.runId, childId: info.id, fork_name: info.label})
    })
  })
  const invoke = (operation, input) => {
    const scope = {forks: []}
    return forkScope.run(scope, async () => {
      const output = await dispatcher[operation](input)
      observe(() => {
        const symbol = operation === 'implement' ? `${input.modulePath}.${input.declaration.name}` : input.targetSymbol.id
        if (scope.forks.length !== 1 || typeof output?.source !== 'string') return
        const fork = scope.forks[0]
        if (fork.fork_name !== `${operation}: ${symbol}`) return
        write({event: 'dispatcher/returned', ...fork, artifact_id: symbol, source_sha256: hash(output.source)})
      })
      return output
    })
  }
  const observedDispatcher = {name: dispatcher.name,
    implement: input => invoke('implement', input), improve: input => invoke('improve', input)}
  service.setDispatcher(observedDispatcher)
  const observedUsage = async function(input) {
    const result = await originalUsage.call(this, input)
    observe(() => {
      const scope = callScope.getStore()
      if (!scope || typeof input.runId !== 'string') return
      const auditName = `usage-${hash(input.runId)}.json`
      const path = join(service.repoDir, '.evolution-audit', auditName)
      if (lstatSync(path).isSymbolicLink()) throw new Error('Symlink usage record')
      write({event: 'usage/recorded', callId: scope.callId, sessionId: scope.sessionId,
        runId: input.runId, audit_name: auditName, audit_sha256: hash(readFileSync(path))})
    })
    return result
  }
  governance.recordUsage = observedUsage
  ctx.on('tools/execute', (exec, next) => {
    if (exec.name !== 'run_code' || exec.parent !== undefined) return next()
    const scope = observe(() => ({callId: exec.callId, sessionId: exec.agent.session.id, before: snapshot()}))
    if (!scope) return next()
    return callScope.run(scope, async () => {
      try { return await next() }
      finally { observe(() => write({event: 'call/end', ...scope, after: snapshot()})) }
    })
  })
  const finish = () => {
    if (closed) return
    observe(() => write({event: 'observer/end', healthy: !failed, after: snapshot()}))
    closed = true
    try { closeSync(fd) } catch {}
  }
  // Synchronous exit observation also covers hosts that close with process.exit
  // instead of disposing their Cordis root. Never intercept signals or exit codes.
  process.once('exit', finish)
  ctx.effect(() => () => {
    finish()
    process.removeListener('exit', finish)
    try { if (service.getDispatcher() === observedDispatcher) service.setDispatcher(dispatcher) } catch {}
    try { if (governance.recordUsage === observedUsage) governance.recordUsage = originalUsage } catch {}
  })
}
'''
