#!/usr/bin/env python3
"""Walk a finite, controller-authorized T3 plan on this node (no scheduling).

Usage: python -m evaluation.harness2.t3_node_batch --plan PLAN --checkpoint DIR
Resume with the same arguments. DIR is private, durable storage outside every
attempt. Its atomic checkpoint binds the exact plan bytes, limits, PID/start-time
identities and JSON events. A claimed path is never launched again, even when a
crash occurred before its PID was saved. Events are also printed as JSON lines;
the checkpoint is authoritative if a crash interrupts delivery to stdout.

Candidate-valid outcomes, including failures, await controller acceptance. This
command never awards scientific credit, deletes outputs or creates new attempts.
Archivers run concurrently in a bounded subprocess executor; only its backlog
limit, not controller acceptance, can delay the next execution. Interrupted or
uncertain archives are preserved, not silently restarted.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
from dataclasses import dataclass
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time
from urllib.parse import urlsplit


IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,71}\Z")
SHA256 = re.compile(r"[a-f0-9]{64}\Z")
MIN_GPU_FREE_MIB = 32768
EVENTS = {"T3_EXECUTION_STARTED", "T3_EXECUTION_TERMINAL", "T3_ARCHIVE_READY",
          "T3_BATCH_BLOCKED", "T3_BATCH_COMPLETE"}
RUNTIME_ENV = {"LANG", "LC_ALL", "TZ", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
               "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH",
               "LIBRARY_PATH", "MUJOCO_GL", "PYOPENGL_PLATFORM", "EGL_DEVICE_ID", "DISPLAY",
               "XAUTHORITY", "SSL_CERT_FILE", "SSL_CERT_DIR", "CUDA_HOME", "VK_ICD_FILENAMES",
               "ROBOT_PLATFORM", "NO_ALBUMENTATIONS_UPDATE", "OMNI_KIT_ACCEPT_EULA",
               "SAM3_CHECKPOINT_PATH", "ROBODOJO_ASSETS_ROOT", "ROBOCASA_ASSETS_PATH",
               "ROBOTWIN_ASSETS_PATH", "LINGBOT_ROBOT_CONFIG"}


class Blocked(Exception):
    """An operational stop, never a scientific verdict or permission to replay."""

    def __init__(self, reason, execution_id=None):
        super().__init__(reason)
        self.reason, self.execution_id = reason, execution_id


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode(data):
    def invalid(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=invalid)


def read_bytes(path, *, private=False, limit=64 * 1024 * 1024):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected regular file")
        if private and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError("Expected owner-private file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Input exceeds bound")
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def document(path):
    return decode(read_bytes(path))


def real_path(value, *, exists=True):
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        raise ValueError("Expected absolute path")
    path = Path(value)
    if path.resolve(strict=exists) != path:
        raise ValueError("Paths must be canonical, with no symlink components")
    if not exists:
        path.parent.resolve(strict=True)
    return path


def overlaps(left, right):
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


@dataclass(frozen=True)
class Attempt:
    case_id: str
    execution_id: str
    spec_path: Path
    spec_sha256: str
    out: Path
    spec: dict
    raw: bytes


@dataclass(frozen=True)
class Plan:
    value: dict
    sha256: str
    attempts: tuple[Attempt, ...]


def load_plan(path):
    raw = read_bytes(path, limit=16 * 1024 * 1024)
    plan = decode(raw)
    if (not isinstance(plan, dict) or plan.get("schema") != "t3-node-batch-plan-v1"
            or set(plan) != {"schema", "worker_id", "pythonpath", "coordinator_root",
                             "source_root", "archive", "entries"}
            or not IDENTITY.fullmatch(plan.get("worker_id", ""))):
        raise ValueError("Expected fixed t3-node-batch-plan-v1")
    source, coordinator = (real_path(plan[key]) for key in ("source_root", "coordinator_root"))
    expected = [source, source / "src", coordinator, source / "evaluation/harness2"]
    if plan["pythonpath"] != os.pathsep.join(map(str, expected)):
        raise ValueError("PYTHONPATH must contain exactly the frozen runtime roots")
    for root in expected:
        if not real_path(str(root)).is_dir():
            raise ValueError("Missing runtime directory")
    archive = plan["archive"]
    if not isinstance(archive, dict) or set(archive) != {"script", "destination", "keyring", "recipient"}:
        raise ValueError("Invalid archive configuration")
    for key in ("script", "destination", "keyring"):
        real_path(archive[key])
    if not re.fullmatch(r"[A-Fa-f0-9]{40}(?:[A-Fa-f0-9]{24})?", archive["recipient"]):
        raise ValueError("Archive recipient must be a full fingerprint")
    if not isinstance(plan["entries"], list) or not plan["entries"]:
        raise ValueError("Plan needs a finite nonempty entries list")
    attempts, executions, cases, outputs, specs = [], set(), set(), [], set()
    for entry in plan["entries"]:
        if not isinstance(entry, dict) or set(entry) != {"case_id", "attempts"}:
            raise ValueError("Invalid fixed entry")
        case_id = entry["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in cases:
            raise ValueError("Duplicate or invalid case identity")
        cases.add(case_id)
        if not isinstance(entry["attempts"], list) or not entry["attempts"]:
            raise ValueError("Every entry requires pre-authorized attempts")
        first_spec = None
        for item in entry["attempts"]:
            if not isinstance(item, dict) or set(item) != {"execution_id", "spec_path", "spec_sha256", "out"}:
                raise ValueError("Invalid fixed attempt")
            execution_id = item["execution_id"]
            if not isinstance(execution_id, str) or not IDENTITY.fullmatch(execution_id) or execution_id in executions:
                raise ValueError("Duplicate or invalid execution identity")
            spec_path = real_path(item["spec_path"])
            spec_raw = read_bytes(spec_path, private=True, limit=1024 * 1024)
            if not SHA256.fullmatch(item["spec_sha256"]) or digest(spec_raw) != item["spec_sha256"]:
                raise ValueError("Supplied spec SHA differs")
            spec = decode(spec_raw)
            if (spec.get("schema") != "t3-episode-spec-v1" or spec.get("execution_id") != execution_id
                    or spec.get("case", {}).get("case_id") != case_id
                    or spec.get("model_route", {}).get("capability_binding") !=
                    {"execution_id": execution_id, "model": spec["case"].get("model")}):
                raise ValueError("Case/execution/capability identity differs")
            # A retry may change its execution/capability, never its scientific case or limits.
            fixed = {key: spec.get(key) for key in ("case", "protocol_sha256", "runtime", "limits")}
            if first_spec is not None and fixed != first_spec:
                raise ValueError("Attempts change the frozen case/runtime/limits")
            first_spec = fixed
            runtime = spec["runtime"]
            for key in ("python", "host_python"):
                interpreter = Path(runtime.get(key, runtime.get("python", "")))
                if not interpreter.is_absolute() or not interpreter.is_file() or not os.access(interpreter, os.X_OK):
                    raise ValueError("Declared interpreter is not executable")
            out = real_path(item["out"], exists=False)
            if (spec_path in specs or any(overlaps(out, other) for other in outputs)
                    or any(overlaps(out, root) for root in (source, coordinator, Path(archive["destination"])))
                    or spec_path.is_relative_to(out)):
                raise ValueError("Attempt outputs/specs must be unique and disjoint")
            executions.add(execution_id)
            specs.add(spec_path)
            outputs.append(out)
            attempts.append(Attempt(case_id, execution_id, spec_path, item["spec_sha256"], out, spec, spec_raw))
    for attempt in attempts:
        capability = real_path(attempt.spec["model_route"]["capability_file"])
        if any(capability.is_relative_to(root) for root in (*outputs, source, coordinator, Path(archive["destination"]))):
            raise ValueError("Capability is inside an output/source/archive tree")
        if any(attempt.spec_path.is_relative_to(root) for root in outputs):
            raise ValueError("Spec is inside an attempt output")
    return Plan(plan, digest(raw), tuple(attempts))


def environment(plan, attempt):
    # No inherited provider keys, Python overrides, proxy settings or shell startup.
    supplied = attempt.spec["runtime"].get("environment", {})
    if (not isinstance(supplied, dict) or not set(supplied) <= RUNTIME_ENV
            or any(not isinstance(value, str) or "\0" in value for value in supplied.values())):
        raise Blocked("unsafe_runtime_environment", attempt.execution_id)
    value = {"PATH": str(Path(attempt.spec["runtime"]["python"]).parent) + ":/usr/local/bin:/usr/bin:/bin",
             "LANG": "C.UTF-8", "PYTHONPATH": plan.value["pythonpath"], "PYTHONNOUSERSITE": "1",
             "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "NO_PROXY": "127.0.0.1,localhost,::1"}
    value.update(supplied)
    return value


def gpu_admission(attempt):
    """Observe the selected GPU before each launch; this is not a reservation."""
    selector = attempt.spec["runtime"].get("environment", {}).get("CUDA_VISIBLE_DEVICES")
    if not isinstance(selector, str) or not selector.strip() or "," in selector:
        raise Blocked("gpu_binding_unverified", attempt.execution_id)
    child_device = attempt.spec["runtime"].get("cell", {}).get("cuda_device")
    if child_device is not None and str(child_device) != selector:
        raise Blocked("gpu_binding_override_conflict", attempt.execution_id)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free,compute_mode",
             "--format=csv,noheader,nounits", "--id=" + selector],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True, timeout=10,
        )
        lines = result.stdout.strip().splitlines()
        if len(lines) != 1:
            raise ValueError("Expected one selected GPU")
        uuid, free, mode = (value.strip() for value in lines[0].split(","))
        if not uuid.startswith("GPU-") or not free.isdecimal():
            raise ValueError("Unverified GPU identity or free memory")
        free_mib = int(free)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise Blocked("gpu_admission_unavailable", attempt.execution_id) from None
    if mode != "Default":
        raise Blocked("gpu_compute_mode_unavailable", attempt.execution_id)
    if free_mib < MIN_GPU_FREE_MIB:
        raise Blocked("hard_gpu_memory_stop", attempt.execution_id)
    return dict(selector=selector, uuid=uuid, free_mib=free_mib, compute_mode=mode,
                minimum_free_mib=MIN_GPU_FREE_MIB, observed_unix=time.time(), exclusive=False)


IMPORT_PROBE = r'''
import importlib, json, pathlib, sys
p = json.load(sys.stdin)
s, c = pathlib.Path(p['source_root']), pathlib.Path(p['coordinator_root'])
modules = {
 'evaluation.harness2.t3_episode': s / 'evaluation/harness2/t3_episode.py',
 'evaluation.harness2.t3_surfaces': s / 'evaluation/harness2/t3_surfaces.py',
 'evaluation.harness2.round2_gate': s / 'evaluation/harness2/round2_gate.py',
 'pyrualean': s / 'src/pyrualean/__init__.py',
 'reproduction.coordinated_pyrua': c / 'reproduction/coordinated_pyrua.py',
 'reproduction.sdk_host': c / 'reproduction/sdk_host.py',
 'reproduction.harness_robot_host': c / 'reproduction/harness_robot_host.py',
 'reproduction.harness_surface': c / 'reproduction/harness_surface.py',
}
for name in ('robots', 'play', 'hosts.common', 'mcp_server', 'sdk_ptc_surface', 'robot_service'):
 modules['pyrualean.' + name] = s / ('src/pyrualean/' + name.replace('.', '/') + '.py')
for name, expected in modules.items():
 m = importlib.import_module(name)
 if pathlib.Path(m.__file__).resolve() != expected:
  raise ValueError('Frozen module origin differs: ' + name)
for name, expected in [('pyrualean_coordinator', c / 'pyrualean_coordinator'),
                       ('reproduction', c / 'reproduction'), ('pyrualean', s / 'src/pyrualean')]:
 m = importlib.import_module(name)
 if set(map(lambda x: str(pathlib.Path(x).resolve()), m.__path__)) != {str(expected)}:
  raise ValueError('Frozen package search path differs: ' + name)
importlib.import_module('evaluation.harness2.t3_episode').validate_spec(p['spec'])
adapter = importlib.import_module('pyrualean.robots').get_adapter(p['spec']['runtime']['robot'])
for m in (importlib.import_module(adapter.robot_cls.__module__), adapter.host_module()):
 expected = s / ('src/' + m.__name__.replace('.', '/') + '.py')
 if not m.__name__.startswith('pyrualean.') or pathlib.Path(m.__file__).resolve() != expected:
  raise ValueError('Selected adapter/host escaped the frozen source')
print('T3_IMPORTS_VERIFIED')
'''


def verify_imports(plan, attempt):
    runtime = attempt.spec["runtime"]
    payload = canonical(dict(source_root=plan.value["source_root"],
                             coordinator_root=plan.value["coordinator_root"], spec=attempt.spec))
    for python in dict.fromkeys((runtime.get("host_python", runtime["python"]), runtime["python"])):
        try:
            result = subprocess.run([python, "-B", "-s", "-c", IMPORT_PROBE], input=payload,
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    cwd=plan.value["source_root"], env=environment(plan, attempt), timeout=90)
        except (OSError, subprocess.TimeoutExpired):
            raise Blocked("runtime_import_probe_failed", attempt.execution_id) from None
        if result.returncode or result.stdout.strip() != "T3_IMPORTS_VERIFIED":
            raise Blocked("runtime_import_binding_failed", attempt.execution_id)


def gateway_health(attempt):
    route = attempt.spec["model_route"]
    endpoint = urlsplit(route["base_url"])
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.path != "/v1" or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
        raise Blocked("gateway_route_invalid", attempt.execution_id)
    try:
        capability = real_path(route["capability_file"])
        token = read_bytes(capability, private=True, limit=8192).decode("ascii").strip()
        if not 16 <= len(token) <= 512 or any(ch.isspace() for ch in token):
            raise ValueError("Malformed capability")
        connection = http.client.HTTPConnection("127.0.0.1", endpoint.port, timeout=15)
        try:
            connection.request("GET", "/healthz", headers={"Authorization": "Bearer " + token})
            response = connection.getresponse()
            raw = response.read(1024 * 1024 + 1)
            if response.status != 200 or len(raw) > 1024 * 1024:
                raise ValueError("Unavailable health")
            health = decode(raw)
        finally:
            connection.close()
            token = None
        if (health.get("schema") != "t3-gateway-health-v1" or health.get("execution_id") != attempt.execution_id
                or health.get("model") != attempt.spec["case"]["model"]):
            raise ValueError("Gateway scope differs")
        budget = health["budget"]
        for key in ("spent_usd", "budget_usd", "upstream_incremental_spend_usd", "storage_available_bytes"):
            number = budget[key]
            if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
                raise ValueError("Unverified budget")
        for key in ("budget_blocked", "storage_blocked", "admission_blocked"):
            if type(budget[key]) is not bool:
                raise ValueError("Unverified budget state")
    except Exception:
        # Never serialize gateway response bodies, request headers or exception strings.
        raise Blocked("gateway_binding_or_budget_unavailable", attempt.execution_id) from None
    if budget["storage_blocked"]:
        raise Blocked("hard_storage_stop", attempt.execution_id)
    if budget["budget_blocked"] or budget["admission_blocked"] or budget["spent_usd"] >= budget["budget_usd"]:
        raise Blocked("hard_budget_stop", attempt.execution_id)
    return {key: budget[key] for key in ("spent_usd", "budget_usd", "upstream_incremental_spend_usd",
                                       "storage_available_bytes", "budget_blocked", "storage_blocked", "admission_blocked")}


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def process_identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        return {"pid": pid, "start_ticks": int(fields[19]), "boot_id": boot_id(), "state": fields[0]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def identity_key(value):
    return value["pid"], value["start_ticks"], value["boot_id"]


def alive(identity):
    current = process_identity(identity["pid"])
    return current is not None and identity_key(current) == identity_key(identity) and current["state"] != "Z"


def children(pid):
    result = set()
    try:
        for path in Path(f"/proc/{pid}/task").glob("*/children"):
            with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                result.update(map(int, path.read_text().split()))
    except (FileNotFoundError, ProcessLookupError):
        # The task directory can disappear during iteration; retain earlier children.
        pass
    return result


def observe(record):
    known = {identity_key(item): item for item in record["identities"]}
    pending = [item["pid"] for item in known.values() if alive(item)]
    visited = set()
    while pending:
        pid = pending.pop()
        if pid in visited:
            continue
        visited.add(pid)
        for child in children(pid):
            identity = process_identity(child)
            if identity is not None:
                known[identity_key(identity)] = identity
                pending.append(child)
    updated = list(known.values())
    changed = record["identities"] != updated
    record["identities"] = updated
    return changed


def signal_identity(identity, signum):
    # PID descriptors close the PID-reuse race between checking and signalling.
    if not alive(identity):
        return
    try:
        fd = os.pidfd_open(identity["pid"])
        try:
            if alive(identity):
                signal.pidfd_send_signal(fd, signum)
        finally:
            os.close(fd)
    except ProcessLookupError:
        pass


class Checkpoint:
    def __init__(self, root, plan, limits):
        self.root, self.plan = Path(root), plan
        self.root.mkdir(mode=0o700, exist_ok=True)
        real_path(str(self.root))
        info = self.root.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Checkpoint directory must be owner-private")
        self.lock = os.open(self.root / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.path = self.root / "checkpoint.json"
            archive_hash = digest(read_bytes(plan.value["archive"]["script"]))
            if self.path.exists():
                self.state = decode(read_bytes(self.path, private=True))
                if (self.state.get("schema") != "t3-node-batch-checkpoint-v1"
                        or self.state.get("plan_sha256") != plan.sha256 or self.state.get("limits") != limits
                        or self.state.get("archive_script_sha256") != archive_hash
                        or set(self.state.get("attempts", {})) != {a.execution_id for a in plan.attempts}):
                    raise ValueError("Checkpoint does not bind this plan and operational limits")
            else:
                self.state = dict(schema="t3-node-batch-checkpoint-v1", plan_sha256=plan.sha256,
                                  worker_id=plan.value["worker_id"], limits=limits, events=[],
                                  archive_script_sha256=archive_hash,
                                  attempts={a.execution_id: {"phase": "planned"} for a in plan.attempts})
                self.save()
            for attempt in plan.attempts:
                target = self.spec_path(attempt)
                if target.exists():
                    if read_bytes(target, private=True) != attempt.raw:
                        raise ValueError("Pinned spec copy changed")
                else:
                    self.exclusive(target, attempt.raw)
        except BaseException:
            os.close(self.lock)
            raise

    def exclusive(self, path, data):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.sync_directory()

    def sync_directory(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def spec_path(self, attempt):
        return self.root / (attempt.execution_id + ".spec.json")

    def save(self):
        temporary = self.root / ("checkpoint." + str(time.time_ns()) + ".tmp")
        self.exclusive(temporary, (canonical(self.state) + "\n").encode())
        os.replace(temporary, self.path)
        self.sync_directory()

    def emit(self, event, **fields):
        if event not in EVENTS:
            raise ValueError("Unknown event")
        row = dict(event=event, schema="t3-node-batch-event-v1", worker_id=self.plan.value["worker_id"],
                   plan_sha256=self.plan.sha256, sequence=len(self.state["events"]) + 1,
                   unix_ns=time.time_ns(), **fields)
        self.state["events"].append(row)
        self.save()
        print(canonical(row), flush=True)

    def close(self):
        os.close(self.lock)


def terminal_result(attempt, record):
    """Validate delivery/stop bindings only; frozen scientific postflight is external."""
    root = record.get("process")
    if root is None:
        raise Blocked("unknown_launch_ownership", attempt.execution_id)
    if alive(root):
        raise Blocked("execution_still_running", attempt.execution_id)
    try:
        outcome_raw = read_bytes(attempt.out / "outcome.json")
        outcome = decode(outcome_raw)
        evidence_raw = read_bytes(attempt.out / "evidence.json")
        evidence = decode(evidence_raw)
        ownership_raw = read_bytes(attempt.out / "owned-processes.json")
        ownership = decode(ownership_raw)
        supervisor = document(attempt.out / "supervisor.json")
        visible = dict(attempt.spec, model_route=dict(attempt.spec["model_route"]))
        visible["model_route"].pop("capability_file", None)
        if document(attempt.out / "control/spec.json") != visible:
            raise ValueError("Frozen public spec differs")
        if (outcome.get("schema") != "t3-episode-outcome-v1" or outcome.get("case") != attempt.spec["case"]
                or outcome.get("execution_id") != attempt.execution_id
                or outcome.get("protocol_sha256") != attempt.spec["protocol_sha256"]
                or outcome.get("limits") != attempt.spec["limits"]
                or supervisor.get("execution_id") != attempt.execution_id
                or supervisor.get("runtime", {}).get("pid") != root["pid"]
                or evidence.get("schema") != "t3-local-evidence-v1"
                or evidence.get("execution_id") != attempt.execution_id or evidence.get("case") != attempt.spec["case"]
                or evidence.get("protocol_sha256") != attempt.spec["protocol_sha256"]
                or outcome.get("evidence", {}).get("manifest") != {"path": "evidence.json", "sha256": digest(evidence_raw)}):
            raise ValueError("Terminal identity/hash binding differs")
        if record.get("outcome_sha256") not in (None, digest(outcome_raw)):
            raise ValueError("Previously terminal outcome changed")
        files = {row["path"]: row for row in evidence["files"]}
        if files.get("owned-processes.json", {}).get("sha256") != digest(ownership_raw):
            raise ValueError("Ownership proof is not in terminal evidence")
        if ownership.get("remaining") != [] or not isinstance(ownership.get("observed"), list):
            raise ValueError("Descendant stop proof is incomplete")
        identities = list(record.get("identities", []))
        for item in ownership["observed"]:
            if type(item.get("pid")) is not int or item["pid"] <= 0 or type(item.get("start_ticks")) is not int:
                raise ValueError("Invalid descendant identity")
            identities.append(dict(item, boot_id=root["boot_id"]))
        if (attempt.out / "worker-launch.json").exists() and not ownership["observed"]:
            raise ValueError("Launched worker has no observed descendants")
        if any(alive(item) for item in identities):
            raise ValueError("Owned process remains alive")
        candidate = outcome.get("candidate_status") == "valid"
        if candidate:
            if (outcome.get("status") not in {"valid", "unverified"} or outcome.get("errors") != []
                    or type(outcome.get("observed_environment_success")) is not bool):
                raise ValueError("Ambiguous candidate terminal")
        elif outcome.get("status") != "infrastructure_error" or outcome.get("candidate_status") is not None:
            raise ValueError("Unrecognized terminal classification")
        systemic_path = attempt.out / "robot/systemic-errors.json"
        systemic = bool(document(systemic_path)) if systemic_path.exists() else False
        relay_path = attempt.out / "relay.json"
        relay = document(relay_path) if relay_path.exists() else {}
        statuses = [row.get("upstream_status") for row in relay.get("records", [])]
        statuses.extend(item.get("status") for row in relay.get("records", []) for item in row.get("attempts", []))
        hard_stop = "hard_storage_stop" if 507 in statuses else "hard_budget_stop" if 402 in statuses else None
        if hard_stop is None and any(
                isinstance(error, str) and error.startswith("episode: OutOfMemoryError:")
                and "CUDA out of memory" in error for error in outcome.get("errors", [])):
            hard_stop = "hard_gpu_memory_stop"
    except Exception:
        raise Blocked("terminal_or_stopped_descendant_proof_unverified", attempt.execution_id) from None
    return dict(candidate=candidate, status=outcome["status"], outcome_sha256=digest(outcome_raw),
                evidence_sha256=digest(evidence_raw), ownership_sha256=digest(ownership_raw),
                observed_environment_success=outcome.get("observed_environment_success"), systemic=systemic,
                stopped_identities=identities, hard_stop=hard_stop)


class Batch:
    def __init__(self, plan, checkpoint, *, poll_seconds=0.2):
        self.plan, self.checkpoint = plan, checkpoint
        self.records = checkpoint.state["attempts"]
        self.limits = checkpoint.state["limits"]
        self.poll_seconds = poll_seconds
        self.processes = {}
        self.interrupted = None
        self.active = None
        self.by_id = {a.execution_id: a for a in plan.attempts}
        self.baseline_children = {identity_key(item) for pid in children(os.getpid())
                                  if (item := process_identity(pid)) is not None}

    def interrupt(self, signum, _frame):
        self.interrupted = signum

    def ownership_gate(self, attempt=None):
        saved_unknown = self.checkpoint.state.get("unknown_child_identities", [])
        # Reparenting across worker restarts removes these processes from children().
        # Their saved identities remain a stop condition, never signalling authority.
        if any(alive(item) for item in saved_unknown):
            raise Blocked("unknown_adopted_child_ownership", attempt.execution_id if attempt else None)
        known = set(self.baseline_children)
        for execution_id, record in self.records.items():
            for owned in (record, record.get("archive", {})):
                known.update(identity_key(item) for item in owned.get("identities", []))
            if (record["phase"] in {"claimed", "running"}
                    and (attempt is None or execution_id != attempt.execution_id)):
                raise Blocked("other_execution_ownership_unsettled", execution_id)
        unknown = [item for pid in children(os.getpid()) if (item := process_identity(pid)) is not None
                   and item["state"] != "Z" and identity_key(item) not in known]
        if unknown:
            identities = {identity_key(item): item for item in saved_unknown}
            identities.update((identity_key(item), item) for item in unknown)
            self.checkpoint.state["unknown_child_identities"] = list(identities.values())
            self.checkpoint.save()
            raise Blocked("unknown_adopted_child_ownership", attempt.execution_id if attempt else None)

    def storage(self, attempt):
        for root in {attempt.out.parent, self.checkpoint.root, Path(self.plan.value["archive"]["destination"])}:
            space = os.statvfs(root)
            if space.f_bavail * space.f_frsize < self.limits["min_free_bytes"]:
                raise Blocked("hard_storage_stop", attempt.execution_id)

    def pending(self):
        pending, controller = [], []
        for entry in self.plan.value["entries"]:
            candidates = [a["execution_id"] for a in entry["attempts"]
                          if self.records[a["execution_id"]].get("candidate") is True]
            if candidates:
                controller.extend(candidates)
            else:
                pending.append(dict(case_id=entry["case_id"], attempts=[
                    dict(execution_id=a["execution_id"], out=a["out"], phase=self.records[a["execution_id"]]["phase"])
                    for a in entry["attempts"]]))
        return dict(pending_entries=pending, pending_controller_acceptance=controller,
                    candidate_terminal_count=len(controller),
                    archive_count=sum(r.get("archive", {}).get("phase") == "ready" for r in self.records.values()),
                    pending_archives=[key for key, r in self.records.items()
                                      if r.get("phase") == "terminal" and r.get("archive", {}).get("phase") != "ready"],
                    scientific_acceptance_claimed=False)

    def spawn(self, attempt, record, command, kind):
        record.update(phase="claimed", started_unix=time.time(), identities=[])
        self.checkpoint.save()  # Write-ahead claim: even a pre-exec crash must never replay.
        stdout = self.checkpoint.root / (attempt.execution_id + "." + kind + ".stdout.log")
        stderr = self.checkpoint.root / (attempt.execution_id + "." + kind + ".stderr.log")
        try:
            with stdout.open("xb") as output, stderr.open("xb") as errors:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
                                           cwd=self.plan.value["source_root"], env=environment(self.plan, attempt),
                                           start_new_session=True)
            identity = process_identity(process.pid)  # Capture before poll/wait can reap a short-lived child.
            if identity is None:
                raise Blocked("spawn_identity_unobservable", attempt.execution_id)
            record.update(phase="running", process=identity, identities=[identity],
                          stdout=str(stdout), stderr=str(stderr), exit_code=None, exit_code_observed=False)
            self.processes[(attempt.execution_id, kind)] = process
            self.checkpoint.save()
        except OSError:
            raise Blocked("subprocess_launch_failed", attempt.execution_id) from None
        return identity

    def stopped(self, attempt, record, kind):
        if not record.get("process"):
            raise Blocked("unknown_launch_ownership", attempt.execution_id)
        if observe(record):
            self.checkpoint.save()
        process = self.processes.get((attempt.execution_id, kind))
        if process is not None:
            code = process.poll()
            if code is None:
                return False
            if not record.get("exit_code_observed"):
                record.update(exit_code=code, exit_code_observed=True)
                self.checkpoint.save()
        elif alive(record["process"]):
            return False
        return True

    def archive_ready(self, attempt, archive):
        if any(alive(item) for item in archive["identities"]):
            raise Blocked("archive_descendants_unstopped", attempt.execution_id)
        if archive.get("exit_code_observed") and archive["exit_code"] != 0:
            raise Blocked("archive_process_failed", attempt.execution_id)
        try:
            value = decode(read_bytes(archive["stdout"], limit=1024 * 1024))
            receipt_path = real_path(value["receipt"])
            destination = Path(self.plan.value["archive"]["destination"])
            if receipt_path.parent != destination:
                raise ValueError("Receipt escaped destination")
            raw = read_bytes(receipt_path)
            receipt = decode(raw)
            if value != dict(receipt, receipt=str(receipt_path)):
                raise ValueError("Archive stdout differs from receipt")
            ciphertext = real_path(receipt["archive"])
            record = self.records[attempt.execution_id]
            if (receipt.get("schema") != "t3-encrypted-attempt-archive-v1"
                    or receipt.get("execution_id") != attempt.execution_id or receipt.get("case_id") != attempt.case_id
                    or receipt.get("source") != str(attempt.out) or ciphertext.parent != destination
                    or not SHA256.fullmatch(receipt.get("archive_sha256", ""))
                    or receipt.get("archive_bytes") != ciphertext.stat().st_size
                    or receipt.get("outcome_sha256") != record["outcome_sha256"]
                    or receipt.get("evidence_sha256") != record["evidence_sha256"]
                    or receipt.get("recipient_fingerprint") != self.plan.value["archive"]["recipient"]
                    or receipt.get("source_deleted") is not False or receipt.get("scientific_credit_claimed") is not False):
                raise ValueError("Archive receipt binding differs")
            if archive.get("receipt_sha256") not in (None, digest(raw)):
                raise ValueError("Previously ready receipt changed")
            if receipt.get("archiver_sha256") != self.checkpoint.state["archive_script_sha256"]:
                raise ValueError("Archive tool changed")
        except Exception:
            raise Blocked("archive_receipt_unverified", attempt.execution_id) from None
        if archive.get("phase") == "ready":
            return
        archive.update(phase="ready", receipt=str(receipt_path), receipt_sha256=digest(raw),
                       archive=receipt["archive"], archive_sha256=receipt["archive_sha256"])
        self.checkpoint.emit("T3_ARCHIVE_READY", case_id=attempt.case_id, execution_id=attempt.execution_id,
                             pid=archive["process"]["pid"], exit_code=archive["exit_code"],
                             exit_code_observed=archive["exit_code_observed"], receipt=str(receipt_path),
                             receipt_sha256=digest(raw), archive=receipt["archive"],
                             archive_sha256=receipt["archive_sha256"], outcome_sha256=record["outcome_sha256"],
                             controller_restored=False, scientific_acceptance_claimed=False)

    def pump_archives(self, *, start=True):
        running = 0
        pending = []
        for attempt in self.plan.attempts:
            record = self.records[attempt.execution_id]
            archive = record.get("archive", {})
            if archive.get("phase") in {"claimed", "running"}:
                if self.stopped(attempt, archive, "archive"):
                    self.archive_ready(attempt, archive)
                else:
                    running += 1
                    if time.time() - archive["started_unix"] > self.limits["archive_timeout_seconds"]:
                        raise Blocked("archive_timeout", attempt.execution_id)
            elif archive.get("phase") == "pending":
                pending.append((attempt, archive))
            elif record["phase"] == "terminal" and archive.get("phase") != "ready":
                raise Blocked("unknown_archive_checkpoint_phase", attempt.execution_id)
        if running > self.limits["archive_workers"]:
            raise Blocked("archive_concurrency_exceeds_plan_bound")
        if not start or self.interrupted:
            return
        for attempt, archive in pending[:self.limits["archive_workers"] - running]:
            config = self.plan.value["archive"]
            if digest(read_bytes(config["script"])) != self.checkpoint.state["archive_script_sha256"]:
                raise Blocked("archive_tool_changed", attempt.execution_id)
            python = attempt.spec["runtime"].get("host_python", attempt.spec["runtime"]["python"])
            command = [python, "-B", config["script"], "--episode", str(attempt.out),
                       "--destination", config["destination"], "--keyring", config["keyring"],
                       "--recipient", config["recipient"], "--execution-id", attempt.execution_id]
            self.spawn(attempt, archive, command, "archive")

    def backlog(self):
        return sum(record.get("phase") == "terminal" and record.get("archive", {}).get("phase") != "ready"
                   for record in self.records.values())

    def accept_terminal(self, attempt):
        record = self.records[attempt.execution_id]
        result = terminal_result(attempt, record)
        was_terminal = record["phase"] == "terminal"
        record.update(result, phase="terminal")
        record.setdefault("archive", {"phase": "pending"})
        if not was_terminal:
            self.checkpoint.emit("T3_EXECUTION_TERMINAL", case_id=attempt.case_id, execution_id=attempt.execution_id,
                                 pid=record["process"]["pid"], process=record["process"],
                                 exit_code=record["exit_code"], exit_code_observed=record["exit_code_observed"],
                                 outcome_sha256=result["outcome_sha256"], status=result["status"],
                                 candidate_status="valid" if result["candidate"] else None,
                                 observed_environment_success=result["observed_environment_success"],
                                 pending_controller_acceptance=result["candidate"], execution_position_released=True,
                                 ownership_sha256=result["ownership_sha256"], scientific_acceptance_claimed=False)
        return result

    def execute(self, attempt):
        record = self.records[attempt.execution_id]
        if record["phase"] == "planned":
            if attempt.out.exists() or attempt.out.is_symlink():
                raise Blocked("existing_attempt_path_not_replayable", attempt.execution_id)
            while self.backlog() >= self.limits["max_unarchived"]:
                self.tick()
            self.tick(sleep=False)
            self.storage(attempt)
            if digest(read_bytes(attempt.spec_path, private=True)) != attempt.spec_sha256:
                raise Blocked("spec_sha_changed", attempt.execution_id)
            verify_imports(self.plan, attempt)
            record["gateway_budget_before"] = gateway_health(attempt)
            record["gpu_admission"] = gpu_admission(attempt)
            if self.interrupted:
                raise Blocked("interrupted_before_launch", attempt.execution_id)
            runtime = attempt.spec["runtime"]
            command = [runtime.get("host_python", runtime["python"]), "-B", "-m", "evaluation.harness2.t3_episode",
                       "--spec", str(self.checkpoint.spec_path(attempt)), "--out", str(attempt.out)]
            self.active = attempt.execution_id
            identity = self.spawn(attempt, record, command, "episode")
            self.checkpoint.emit("T3_EXECUTION_STARTED", case_id=attempt.case_id, execution_id=attempt.execution_id,
                                 spec_sha256=attempt.spec_sha256, out=str(attempt.out), pid=identity["pid"],
                                 process=identity, argv=command, gpu_admission=record["gpu_admission"])
        elif record["phase"] not in {"claimed", "running", "terminal"}:
            raise Blocked("unknown_checkpoint_phase", attempt.execution_id)
        if record["phase"] != "terminal":
            self.active = attempt.execution_id
            while not self.stopped(attempt, record, "episode"):
                self.tick()
                self.storage(attempt)
                timeout = sum(attempt.spec["limits"][key] for key in
                              ("startup_seconds", "policy_seconds", "shutdown_seconds")) + 120
                if time.time() - record["started_unix"] > timeout:
                    raise Blocked("episode_supervisor_timeout", attempt.execution_id)
            self.ownership_gate(attempt)
        self.active = None
        result = self.accept_terminal(attempt)
        self.pump_archives()  # The execution position is already released; no archive wait here.
        if result["hard_stop"]:
            raise Blocked(result["hard_stop"], attempt.execution_id)
        gateway_health(attempt)  # A final case's hard budget/storage stop still blocks completion.
        if result["systemic"]:
            raise Blocked("systemic_tool_failure", attempt.execution_id)
        return result["candidate"]

    def tick(self, *, sleep=True):
        if self.interrupted:
            raise Blocked("interrupted")
        self.pump_archives()
        if sleep:
            time.sleep(self.poll_seconds)

    def stop_owned(self, *, kinds=("episode", "archive")):
        """Gracefully stop supervisors, then signal only exact observed identities."""
        records = []
        for attempt in self.plan.attempts:
            record = self.records[attempt.execution_id]
            for kind, owned in (("episode", record), ("archive", record.get("archive", {}))):
                if kind in kinds and owned.get("phase") in {"claimed", "running"} and owned.get("process"):
                    observe(owned)
                    records.append((attempt, kind, owned))
                    signal_identity(owned["process"], signal.SIGTERM)
        self.checkpoint.save()
        for attempt, kind, record in records:
            grace = attempt.spec["limits"]["shutdown_seconds"] if kind == "episode" else 30
            deadline = time.monotonic() + grace
            while alive(record["process"]) and time.monotonic() < deadline:
                if observe(record):
                    self.checkpoint.save()
                time.sleep(self.poll_seconds)
            observe(record)
            for identity in reversed(record["identities"]):
                signal_identity(identity, signal.SIGKILL)
            process = self.processes.get((attempt.execution_id, kind))
            if process is not None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    record.update(exit_code=process.wait(timeout=5), exit_code_observed=True)
            record["remaining_identities"] = [identity for identity in record["identities"] if alive(identity)]
        self.checkpoint.save()

    def run(self):
        failure = None
        cleanup_failure = None
        try:
            # All supplied specs/interpreters are checked before any scientific execution.
            for attempt in self.plan.attempts:
                if self.interrupted:
                    raise Blocked("interrupted")
                verify_imports(self.plan, attempt)
            # A durable 'terminal' flag alone is never sufficient after a crash.
            for attempt in self.plan.attempts:
                record = self.records[attempt.execution_id]
                if record["phase"] == "terminal":
                    self.accept_terminal(attempt)
                    if record.get("archive", {}).get("phase") == "ready":
                        self.archive_ready(attempt, record["archive"])
            for entry in self.plan.value["entries"]:
                for supplied in entry["attempts"]:
                    attempt = self.by_id[supplied["execution_id"]]
                    if self.records[attempt.execution_id]["phase"] != "terminal":
                        self.ownership_gate(attempt)
                    if self.execute(attempt):
                        break
                else:
                    raise Blocked("authorized_attempts_exhausted", entry["attempts"][-1]["execution_id"])
            while self.backlog():
                self.tick()
            self.ownership_gate()
            self.checkpoint.emit("T3_BATCH_COMPLETE", **self.pending())
            return 0
        except Blocked as error:
            failure = error
        except Exception as error:
            failure = Blocked("worker_error_" + type(error).__name__, self.active)
        try:
            # Budget/exhaustion stops end execution, not delivery of stopped evidence.
            self.stop_owned(kinds=("episode",))
            for attempt in self.plan.attempts:
                record = self.records[attempt.execution_id]
                if record["phase"] in {"claimed", "running"} and record.get("process") and not alive(record["process"]):
                    with contextlib.suppress(Blocked):
                        self.accept_terminal(attempt)
            while self.backlog() and not self.interrupted:
                self.pump_archives()
                if self.backlog():
                    time.sleep(self.poll_seconds)
        except Blocked as error:
            cleanup_failure = error.reason
        except Exception as error:
            cleanup_failure = "cleanup_" + type(error).__name__
        finally:
            try:
                self.stop_owned(kinds=("archive",))
            except Exception as error:
                cleanup_failure = "archive_cleanup_" + type(error).__name__
        self.checkpoint.emit("T3_BATCH_BLOCKED", reason=failure.reason, execution_id=failure.execution_id,
                             cleanup_failure=cleanup_failure, **self.pending())
        return 130 if self.interrupted else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--archive-workers", type=int, default=1)
    parser.add_argument("--max-unarchived", type=int, default=2)
    parser.add_argument("--archive-timeout-seconds", type=float, default=3600)
    parser.add_argument("--min-free-bytes", type=int, default=1024 ** 3)
    args = parser.parse_args(argv)
    if (not 1 <= args.archive_workers <= args.max_unarchived or args.min_free_bytes < 0
            or not math.isfinite(args.archive_timeout_seconds) or args.archive_timeout_seconds <= 0):
        parser.error("Require positive bounded archive concurrency/backlog/timeout and nonnegative storage reserve")
    os.umask(0o077)
    checkpoint = None
    plan = None
    previous = {}
    try:
        if sys.platform != "linux" or not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise ValueError("Linux PID descriptors are required")
        # Retain orphaned owned children for observation, never broad process killing.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:
            raise OSError("Cannot become a child subreaper")
        plan = load_plan(args.plan)
        root = real_path(str(args.checkpoint.absolute()), exists=False)
        if any(overlaps(root, path) for path in [*(a.out for a in plan.attempts),
                Path(plan.value["source_root"]), Path(plan.value["coordinator_root"]), Path(plan.value["archive"]["destination"])]):
            raise ValueError("Checkpoint must be outside all runtime/output/archive trees")
        limits = dict(archive_workers=args.archive_workers, max_unarchived=args.max_unarchived,
                      archive_timeout_seconds=args.archive_timeout_seconds, min_free_bytes=args.min_free_bytes)
        checkpoint = Checkpoint(root, plan, limits)
        batch = Batch(plan, checkpoint)
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, batch.interrupt)
        return batch.run()
    except Exception as error:
        # Deliberately exclude exception text, private spec contents and credentials.
        fields = dict(plan_sha256=plan.sha256, worker_id=plan.value["worker_id"],
                      pending_entries=plan.value["entries"]) if plan is not None else dict(plan=str(args.plan))
        print(canonical(dict(event="T3_BATCH_BLOCKED", schema="t3-node-batch-event-v1",
                             reason="initialization_" + type(error).__name__, scientific_acceptance_claimed=False,
                             **fields)), flush=True)
        return 2
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if checkpoint is not None:
            checkpoint.close()


if __name__ == "__main__":
    raise SystemExit(main())
