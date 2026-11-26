"""Run one T3 episode on this node using the official, manifested DSH SDK.

Usage: python -m evaluation.harness2.t3_episode --spec SPEC.json --out FRESH_DIR

The supervisor keeps the model-route capability in memory.  A clean simulator
interpreter owns boot, tools, final verdict and cleanup; only the SDK receives a
new relay capability.  No coordinator admission, scheduler, model loop, retry or
robot replay is introduced.  Controller-side raw model evidence is joined by
execution identity and relay body hashes before an otherwise valid candidate is
scored; outcome.json remains unverified until that postflight has occurred.

Runtime dependencies: the selected simulator interpreter and adapter dependencies,
PyRUA-Lean, importable reproduction/{coordinated_pyrua,sdk_host,harness_robot_host,
harness_surface} and their pyrualean_coordinator support, and a frozen DSH
native-atomic-deployment-v1 (including interface-v3 executors).  The source tree's
trace.patch.yml is an observer, not a T1/T2 overlay.  Requested 40/100 budgets are
passed unchanged; an older SDK rejecting them is an infrastructure error.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import signal
import socket
import stat
import statistics
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

sys.dont_write_bytecode = True

VARIANTS = ("native", "per-call", "reg-ts", "inj-ts", "reg-ts-persist",
            "reg-py-json", "reg-py-numpy")
BENCHMARK_ROBOTS = {"robodojo_xpl_rgb": "robodojo_xpl_rgb", "robotwin": "robotwin",
                    "robocasa_composite": "robocasa"}
CASE_FIELDS = {"case_id", "instance_id", "benchmark", "task", "seed", "evaluation_seed",
               "layout_id", "dimension", "appearance", "model", "variant", "repeat"}
SAFE_ENV = {"LANG", "LC_ALL", "TZ", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
            "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH",
            "LIBRARY_PATH", "MUJOCO_GL", "PYOPENGL_PLATFORM", "EGL_DEVICE_ID",
            "DISPLAY", "XAUTHORITY", "SSL_CERT_FILE", "SSL_CERT_DIR", "CUDA_HOME",
            "VK_ICD_FILENAMES", "ROBOT_PLATFORM", "NO_ALBUMENTATIONS_UPDATE",
            "OMNI_KIT_ACCEPT_EULA", "SAM3_CHECKPOINT_PATH", "ROBODOJO_ASSETS_ROOT",
            "ROBOCASA_ASSETS_PATH", "ROBOTWIN_ASSETS_PATH", "LINGBOT_ROBOT_CONFIG"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON field: " + key)
        value[key] = item
    return value


def _constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_pairs,
                      parse_constant=_constant)


def verify_t3_runtime(sdk):
    """Verify the pinned current staging contract, never a legacy manifest fallback."""
    from .round2_gate import verify_runtime

    root = Path(sdk["root"])
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("SDK root must be an absolute real directory")
    expected_paths = {"node": root / "bin/node",
                      "launcher": root / "packages/dsh-pyrualean/lib/launch.js"}
    for key, expected in expected_paths.items():
        if Path(sdk[key]) != expected or expected.resolve(strict=True) != expected:
            raise ValueError("SDK executable escaped the frozen staged runtime: " + key)
    for key, filename in (("manifest_sha256", "manifest.json"),
                          ("verification_sha256", "verification.json")):
        if not re.fullmatch(r"[a-f0-9]{64}", sdk.get(key, "")) or digest_file(root / filename) != sdk[key]:
            raise ValueError("SDK staging evidence differs: " + key)
    release_sha = sdk.get("release_manifest_sha256", "")
    if not re.fullmatch(r"[a-f0-9]{64}", release_sha):
        raise ValueError("Missing pinned SDK release manifest")
    receipt = verify_runtime(root, release_sha)
    if not os.access(expected_paths["node"], os.X_OK):
        raise ValueError("Staged Node executable is not executable")
    return receipt


def validate_spec(spec):
    if not isinstance(spec, dict) or spec.get("schema") != "t3-episode-spec-v1":
        raise ValueError("Expected t3-episode-spec-v1")
    case, runtime, limits, route = (spec.get(key) for key in
                                    ("case", "runtime", "limits", "model_route"))
    if not isinstance(case, dict) or not CASE_FIELDS <= case.keys():
        raise ValueError("Incomplete paired case identity")
    if (case["benchmark"] not in BENCHMARK_ROBOTS or case["variant"] not in VARIANTS
            or case["model"] not in {"gpt-6-astra", "gpt-6.2-astra"}
            or type(case["seed"]) is not int or type(case["repeat"]) is not int
            or case["repeat"] < 0
            or case["evaluation_seed"] is not None and type(case["evaluation_seed"]) is not int
            or case["appearance"] not in {None, "standard", "randomized"}):
        raise ValueError("Unsupported or malformed case identity")
    for key in ("case_id", "instance_id", "task"):
        if not isinstance(case[key], str) or not case[key].strip():
            raise ValueError("Missing case field: " + key)
    execution = spec.get("execution_id")
    if not isinstance(execution, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,72}", execution):
        raise ValueError("Execution identity must fit the private host-control socket")
    if not isinstance(spec.get("protocol_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", spec["protocol_sha256"]):
        raise ValueError("Missing frozen protocol hash")
    if not isinstance(limits, dict):
        raise ValueError("Missing shared limits")
    for name in ("max_turns", "max_executions"):
        if type(limits.get(name)) is not int or limits[name] not in {40, 100}:
            raise ValueError(name + " must be the configured 40 or 100 cap")
    if limits["max_turns"] != limits["max_executions"]:
        raise ValueError("T3 requires the same generation and execution cap")
    for name in ("policy_seconds", "startup_seconds", "shutdown_seconds"):
        if type(limits.get(name)) not in (int, float) or not math.isfinite(limits[name]) or limits[name] <= 0:
            raise ValueError("Invalid positive wall limit: " + name)
    if not isinstance(runtime, dict) or runtime.get("robot") != BENCHMARK_ROBOTS[case["benchmark"]]:
        raise ValueError("Benchmark and registered adapter disagree")
    python = runtime.get("python")
    if not isinstance(python, str) or not Path(python).is_absolute():
        raise ValueError("Simulator interpreter must be absolute")
    host_python = runtime.get("host_python", python)
    if not isinstance(host_python, str) or not Path(host_python).is_absolute():
        raise ValueError("Robot-owner interpreter must be absolute")
    environment = runtime.get("environment", {})
    if (not isinstance(environment, dict) or not set(environment) <= SAFE_ENV
            or any(not isinstance(value, str) or "\0" in value for value in environment.values())):
        raise ValueError("Runtime environment must contain only explicit nonsecret runtime settings")
    root = runtime.get("rpent_root")
    if root is not None and (not isinstance(root, str) or not Path(root).is_absolute()):
        raise ValueError("RPent root must be absolute or null")
    cell, boot = runtime.get("cell"), runtime.get("boot_options")
    if not isinstance(cell, dict) or not isinstance(boot, dict):
        raise ValueError("Cell and boot_options must be exact host keyword objects")
    if cell.get("task") != case["task"] or type(cell.get("seed")) is not int or cell["seed"] != case["seed"]:
        raise ValueError("Host cell disagrees with task/seed identity")
    if any(value is not None for key, value in boot.items() if key.endswith("_endpoint")) or boot.get("bridge") is not None:
        raise ValueError("T3 must boot a fresh owned simulator, never attach to an existing service")
    if boot.get("memory_dir") is not None:
        raise ValueError("T3 requires a fresh zero-shot memory directory")
    if "rpent_root" in boot:
        raise ValueError("rpent_root belongs in runtime, not boot_options")
    if runtime["robot"] in {"robotwin", "robocasa"} and boot.get("vla_enabled") is not False:
        raise ValueError("RPent variants must explicitly disable the VLA")
    if runtime["robot"] == "robodojo_xpl_rgb" and boot.get("eval_seed") != case["evaluation_seed"]:
        raise ValueError("RoboDojo evaluation seed must be explicit and identity-bound")
    if not isinstance(runtime.get("sdk"), dict):
        raise ValueError("Missing frozen SDK deployment")
    if not isinstance(route, dict) or not isinstance(route.get("provider"), str) or not route["provider"]:
        raise ValueError("Missing model route provenance")
    endpoint = urlsplit(route.get("base_url", ""))
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
            or endpoint.path != "/v1"):
        raise ValueError("ResponsesRelay requires a capability-bound literal loopback /v1 gateway")
    if route.get("capability_binding") != {"execution_id": execution, "model": case["model"]}:
        raise ValueError("Gateway capability must be bound to this execution and model")
    key_path = route.get("capability_file")
    if not isinstance(key_path, str) or not Path(key_path).is_absolute():
        raise ValueError("Model capability must be supplied by a private absolute file")
    return spec


def public_spec(spec):
    result = json.loads(canonical(spec))
    result["model_route"].pop("capability_file", None)
    return result


def load_capability(path, forbidden):
    path = Path(path)
    resolved = path.resolve(strict=True)
    if any(resolved.is_relative_to(root.resolve()) for root in forbidden):
        raise ValueError("Capability file must be outside policy/output/source workspaces")
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise ValueError("Capability must be an owner-private regular file")
        value = stream.read(8193)
    if len(value) > 8192:
        raise ValueError("Capability exceeds its private input bound")
    token = value.decode("ascii").strip()
    if len(token) < 16 or any(character.isspace() for character in token):
        raise ValueError("Invalid model capability")
    return token


def child_environment(runtime, out):
    """Allowlist, not a blacklist: no upstream key or unrelated inherited secret."""
    environment = {key: os.environ[key] for key in SAFE_ENV if key in os.environ}
    environment.update(runtime.get("environment", {}))
    python = Path(runtime["python"])
    environment.update(PATH=str(python.parent) + ":/usr/local/bin:/usr/bin:/bin",
                       HOME=str(out / "home"), TMPDIR=str(out / "tmp"),
                       XDG_CACHE_HOME=str(out / "cache"), PYTHONNOUSERSITE="1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       TORCH_HOME=str(out / "cache" / "torch"),
                       TORCH_EXTENSIONS_DIR=str(out / "cache" / "torch_extensions"),
                       TOKENIZERS_PARALLELISM="false", NO_PROXY="127.0.0.1,localhost,::1")
    # Import locations only, never arbitrary environment values.  Production
    # deployment supplies these packages through its immutable PYTHONPATH.
    roots = {str(Path(__file__).resolve().parents[2])}
    for name in ("pyrualean", "reproduction", "pyrualean_coordinator"):
        found = __import__(name)
        if getattr(found, "__file__", None):
            roots.add(str(Path(found.__file__).resolve().parent.parent))
        else:
            roots.update(str(Path(path).resolve().parent) for path in found.__path__)
    environment["PYTHONPATH"] = os.pathsep.join(sorted(roots))
    if "CONDA_PREFIX" in os.environ and Path(os.environ["CONDA_PREFIX"]).resolve() == python.parent.parent.resolve():
        environment["CONDA_PREFIX"] = str(python.parent.parent)
    return environment


def versions():
    packages = {}
    for name in ("pyrualean", "numpy", "pillow", "mcp", "uvicorn", "httpx"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(host=socket.gethostname(), pid=os.getpid(), python=sys.executable,
                python_version=sys.version, platform=platform.platform(), packages=packages)


def _pid_identity(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        tail = raw[raw.rfind(")") + 2:].split()
        return int(tail[19]), tail[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def _children(pid):
    result = set()
    try:
        for path in Path(f"/proc/{pid}/task").glob("*/children"):
            with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                result.update(int(value) for value in path.read_text().split())
    except (FileNotFoundError, ProcessLookupError):
        # The task directory can disappear during iteration; retain earlier children.
        pass
    return result


class OwnedChildren:
    """Linux subreaper plus PID/start-time identities, never host-wide pkill."""

    def __init__(self):
        if sys.platform != "linux":
            raise RuntimeError("T3 owned descendant supervision requires Linux")
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Cannot own orphaned simulator children")
        self.baseline = _children(os.getpid())
        self.known = {}

    def observe(self):
        pending = list(_children(os.getpid()) - self.baseline)
        visited = set()
        while pending:
            pid = pending.pop()
            if pid in visited:
                continue
            visited.add(pid)
            identity = _pid_identity(pid)
            if identity is None:
                continue
            self.known.setdefault(pid, identity[0])
            pending.extend(_children(pid))

    def alive(self):
        self.observe()
        return [pid for pid, start in self.known.items()
                if (current := _pid_identity(pid)) is not None
                and current[0] == start and current[1] != "Z"]

    def signal(self, signum):
        for pid in reversed(self.alive()):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signum)

    def settle(self, grace=5):
        survivors = self.alive()
        if survivors:
            self.signal(signal.SIGTERM)
        deadline = time.monotonic() + grace
        while self.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        forced = self.alive()
        if forced:
            self.signal(signal.SIGKILL)
        deadline = time.monotonic() + 5
        while self.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        for pid in self.known:
            with contextlib.suppress(ChildProcessError, ProcessLookupError):
                os.waitpid(pid, os.WNOHANG)
        return dict(observed=[dict(pid=pid, start_ticks=start) for pid, start in sorted(self.known.items())],
                    term_sent=survivors, kill_sent=forced, remaining=self.alive())


def _send(sock, value):
    sock.sendall((canonical(value) + "\n").encode())


def _receive(sock):
    data = bytearray()
    while b"\n" not in data:
        part = sock.recv(65536)
        if not part:
            raise EOFError("Private supervisor channel closed")
        data.extend(part)
        if len(data) > 1024 * 1024:
            raise ValueError("Private supervisor message exceeded bound")
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=_constant)


def bounded(operation, deadline, name):
    """Wait for actual work; timeout is an ownership failure, never a verdict."""
    result, errors = [], []

    def run():
        try:
            result.append(operation())
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, name="t3-" + name, daemon=True)
    thread.start()
    thread.join(max(0, deadline - time.monotonic()))
    if thread.is_alive():
        raise TimeoutError(name + " did not settle before the shared shutdown deadline")
    if errors:
        raise errors[0]
    return result[0]


class EvidenceBackend:
    """Record actual primitive inputs/results before policy-facing truncation."""

    def __init__(self, backend, path, execution_id, failures, stopped):
        self._backend, self.path = backend, path
        self.execution_id, self.failures = execution_id, failures
        self.stopped = stopped
        self.calls = 0
        self.path.touch(exist_ok=False)

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def _record(self, value):
        from pyrualean.robot_service import json_value

        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(canonical(dict(execution_id=self.execution_id,
                                        **json_value(value))) + "\n")

    def execute_tool(self, name, arguments):
        from reproduction.episode import systemic_tool_failure

        self.calls += 1
        index = self.calls
        self._record(dict(event="start", index=index, tool=name,
                          arguments=arguments, at=time.time()))
        try:
            result = self._backend.execute_tool(name, arguments)
            payload = getattr(result, "result", result)
            self._record(dict(event="result", index=index, tool=name,
                              result=payload, at=time.time()))
            failure = systemic_tool_failure({"result": payload})
            if failure:
                self.failures.append("Backend infrastructure failure: " + canonical(failure))
            return result
        except BaseException as error:
            self._record(dict(event="raised", index=index, tool=name,
                              error=f"{type(error).__name__}: {error}", at=time.time()))
            from pyrualean._backend import EpisodeFinished
            expected_cancel = self.stopped.is_set() and (
                isinstance(error, EpisodeFinished) or
                (type(error).__module__ == "pyrualean.hosts.robodojo_native"
                 and type(error).__name__ == "Cancelled"))
            if not expected_cancel:
                self.failures.append("Backend raised unexpectedly: " + type(error).__name__)
            raise


def final_verdict(backend, robot):
    """Read uncoerced benchmark evidence, then require the backend to agree.

    Existing RPent backends bool-coerce missing values.  T3 must not turn that
    into an observed failure (or turn a truthy malformed value into success).
    """
    toolkit = backend.toolkit
    if robot == "robodojo_xpl_rgb":
        bridge = toolkit._primitives.env.bridge
        raw = bridge.over
        if not isinstance(raw, dict) or raw.get("abandoned") or type(raw.get("success")) is not bool:
            return dict(success=None, score=None, source="robodojo-client-final-verdict", raw=raw)
        value = raw["success"]
        official = backend.final_verdict()
        score = raw.get("total_score")
    elif robot == "robotwin":
        raw = toolkit._primitives.status()
        value = raw.get("eval_success") if isinstance(raw, dict) else None
        official = backend.solved() if type(value) is bool else None
        score = None
    elif robot == "robocasa":
        latest = toolkit.state.latest_record()
        raw = dict(latest.extras) if latest is not None else None
        value = raw.get("success") if isinstance(raw, dict) else None
        official = backend.solved() if type(value) is bool else None
        score = None
    else:
        raise ValueError("No T3 benchmark verdict contract for " + robot)
    if type(value) is not bool:
        return dict(success=None, score=None, source="backend-final-verdict", raw=raw)
    if type(official) is not bool or official != value:
        raise ValueError("Backend verdict disagrees with uncoerced benchmark evidence")
    if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
        raise ValueError("Official process score is nonnumeric or nonfinite")
    return dict(success=value, score=score, source="backend-final-verdict", raw=raw)


def dojo_score(robot_out, spec, success):
    """Read the official per-layout score only after its client has exited."""
    host = read_json(robot_out / "host.json")
    case = spec["case"]
    bench = Path(host["bench"])
    if (bench.resolve() != (robot_out / "bench").resolve()
            or host.get("eval_seed") != case["evaluation_seed"]
            or host.get("layout") != case["seed"] or not isinstance(host.get("run_id"), str)):
        raise ValueError("Official RoboDojo host identity mismatch")
    resume = read_json(robot_out.parent / "dojo-selection.json")
    if (resume.get("run_id") != host["run_id"] or resume.get("task_name") != case["task"]
            or resume.get("eval_seed") != case["evaluation_seed"]
            or resume.get("policy_name") != "PyRUA_Lean"):
        raise ValueError("Official RoboDojo result identity mismatch")
    result_path = Path(resume["save_dir"]) / "_result.json"
    if (not result_path.resolve().is_relative_to(bench.resolve())
            or result_path.parent.name != host["run_id"]):
        raise ValueError("Official RoboDojo score escaped this run")
    result = read_json(result_path)
    details = result.get("details")
    if not isinstance(details, dict):
        raise ValueError("Official RoboDojo result has no details")
    selected = [row for row in details.values() if isinstance(row, dict)
                and type(row.get("layout_id")) is int and row["layout_id"] == case["seed"]]
    if len(selected) != 1 or len(details) != 1:
        raise ValueError("Official RoboDojo result is not the single selected layout")
    detail = selected[0]
    score = detail.get("score")
    if (type(success) is not bool or type(detail.get("success")) is not bool
            or detail["success"] != success or type(score) not in (int, float)
            or not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Official RoboDojo success/score is missing or inconsistent")
    return dict(schema="t3-official-score-v1", case=case, execution_id=spec["execution_id"],
                score=score, scale="normalized_0_to_1", detail=detail,
                source=dict(path=result_path.relative_to(robot_out.parent).as_posix(),
                            sha256=digest_file(result_path)), run_id=host["run_id"])


def _worker(spec_path, out, channel_fd):
    from pyrualean.robots import get_adapter
    from pyrualean.play import _conclude, _make_backend
    from pyrualean.hosts.common import stop_all, preserve_rpent_cuda_allocation
    from pyrualean.mcp_server import ArmMcpServer
    from pyrualean.sdk_ptc_surface import HostControlServer
    from pyrualean.robot_service import json_value
    from reproduction.sdk_host import write_launch_files
    from .t3_surfaces import create_surface
    import secrets

    spec = read_json(spec_path)
    channel = socket.socket(fileno=channel_fd)
    os.set_inheritable(channel_fd, False)
    started = time.monotonic()
    policy_start = policy_end = shutdown_deadline = None
    toolkit = backend = surface = arm = robo = mcp = control = process = None
    daemons, errors, secret_values = [], [], []
    stop = threading.Event()
    watch_end = threading.Event()
    cancelled = []
    cancel_lock = threading.Lock()
    record = dict(schema="t3-worker-evidence-v1", case=spec["case"], execution_id=spec["execution_id"],
                  protocol_sha256=spec["protocol_sha256"], spec_sha256=digest_file(spec_path),
                  runtime=versions(), limits=spec["limits"], errors=errors, no_replay=True,
                  ownership=dict(admission_closed=False, drained=False, servers_stopped=False,
                                 simulator_stopped=False), observed_environment_success=None)
    controls, workspace, robot_out = out / "control", out / "workspace", out / "robot"
    original_cwd = Path.cwd()
    signals = {}

    def failure(stage, error):
        message = f"{stage}: {type(error).__name__}: {error}"
        for secret in secret_values:
            message = message.replace(secret, "[REDACTED]")
        errors.append(message)

    def cancel():
        stop.set()
        if surface is not None:
            surface.stop_admission()
        with cancel_lock:
            if backend is None or cancelled:
                return

            def action():
                try:
                    backend.cancel()
                except BaseException as error:
                    failure("cancel", error)

            thread = threading.Thread(target=action, name="t3-cancel", daemon=True)
            cancelled.append(thread)
            thread.start()

    def interrupted(signum, _frame):
        cancel()
        raise InterruptedError("Worker received " + signal.Signals(signum).name)

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signals[signum] = signal.signal(signum, interrupted)
        adapter = get_adapter(spec["runtime"]["robot"])
        host = adapter.host_module()
        cell = host.Cell(**spec["runtime"]["cell"])
        boot = dict(spec["runtime"]["boot_options"])
        record["runtime"].update(adapter=adapter.name, adapter_module=adapter.robot_cls.__module__,
                                  host_module=host.__name__, host_file_sha256=digest_file(host.__file__))
        sdk = spec["runtime"]["sdk"]
        node_version = subprocess.run([sdk["node"], "--version"], check=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      timeout=10, env={"PATH": "/usr/bin:/bin"})
        record["runtime"].update(sdk=sdk, node_version=node_version.stdout.decode().strip(),
                                  simulator_interpreter_requested=spec["runtime"]["python"])
        # All implicit relative caches and host artifacts belong to this episode.
        os.chdir(workspace)
        allocation = (preserve_rpent_cuda_allocation(spec["runtime"]["rpent_root"])
                      if adapter.name in {"robotwin", "robocasa"} else contextlib.nullcontext())
        with allocation:
            toolkit, daemons = host.boot(cell, robot_out, rpent_root=spec["runtime"]["rpent_root"], **boot)
        backend = EvidenceBackend(_make_backend(host, toolkit), robot_out / "backend-calls.jsonl",
                                  spec["execution_id"], errors, stop)
        card = host.dump_card(toolkit, cell, robot_out)
        if adapter.name == "robodojo_xpl_rgb":
            dojo_host = read_json(robot_out / "host.json")
            selections = list((robot_out / "bench" / "eval_result" / "RoboDojo" /
                               spec["case"]["task"]).rglob("_resume_" + dojo_host["run_id"] + ".json"))
            if len(selections) != 1:
                raise ValueError("Missing or ambiguous fresh RoboDojo layout manifest")
            # The official client can update/remove its resume file after exit.
            save(out / "dojo-selection.json", read_json(selections[0]))
        surface, robo, arm, metadata, prompt = create_surface(
            adapter, card, backend, robot_out, workspace, spec, stop)
        save(controls / "surface.json", metadata)
        (out / "prompt.txt").write_text(prompt, encoding="utf-8")
        robot_token, control_token = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        secret_values.extend((robot_token, control_token))
        mcp = ArmMcpServer(surface, host="127.0.0.1", token=robot_token)
        mcp_url = mcp.start(ready_timeout_s=min(30, spec["limits"]["startup_seconds"]))
        if spec["case"]["variant"] != "native":
            control = HostControlServer(surface, spec["execution_id"], control_token)
            control.start()
        images = []
        for name, source in card.images.items():
            image = Path(source)
            if not image.resolve().is_relative_to(out):
                raise ValueError("Task-card image escaped the owned episode output")
            data = image.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Task card did not provide a PNG image")
            images.append(dict(name=name, data=base64.b64encode(data).decode("ascii"), mime_type="image/png"))
        record["startup_s"] = time.monotonic() - started
        _send(channel, {"phase": "policy_ready", "execution_id": spec["execution_id"]})
        route = _receive(channel)
        if route.get("execution_id") != spec["execution_id"]:
            raise ValueError("Private relay reply identity mismatch")
        secret_values.append(route["capability"])
        deadline_ms = route["deadline_ms"]
        record["policy_deadline_ms"] = deadline_ms
        policy_start = time.monotonic()
        request = dict(mode="pyrua" if spec["case"]["variant"] == "native" else "ptc",
                       episode_id=spec["execution_id"], remote_workspace=str(workspace),
                       mcp_url=mcp_url, prompt=prompt, images=images,
                       max_turns=spec["limits"]["max_turns"], deadline_ms=deadline_ms,
                       absolute_deadline_ms=deadline_ms, policy_clock_url=route["policy_clock_url"],
                       provider_url=route["base_url"], model=spec["case"]["model"])
        ready, patch, home = write_launch_files(controls, request, dict(metadata, vla_enabled=False), control)
        deployment = spec["runtime"]["sdk"]
        command = [deployment["node"], deployment["launcher"], "--ready-file", str(ready),
                   "--provider", "atomic-relay", "--model", spec["case"]["model"],
                   "--reasoning", "high", "--home", str(home), "--out", str(controls / "host-result.json"),
                   "--patch", str(patch), "--patch", str(Path(__file__).with_name("trace.patch.yml"))]
        environment = {key: value for key, value in os.environ.items() if key in {"LANG", "LC_ALL", "TZ", "TMPDIR"}}
        environment.update(PATH=str(Path(deployment["node"]).parent) + ":/usr/local/bin:/usr/bin:/bin",
                           HOME=str(home), ATOMIC_RELAY_CAPABILITY=route["capability"],
                           PYRUALEAN_ROBOT_TOKEN=robot_token,
                           PYRUALEAN_DSH_PTC_VARIANT=spec["case"]["variant"],
                           PYRUALEAN_MODEL_EPISODE=spec["execution_id"],
                           PYRUALEAN_BENCH_TRACE=str(out / "trace.jsonl"))
        if control is not None:
            environment["PYRUALEAN_HOST_CONTROL_TOKEN"] = control_token
        save(out / "launch.json", dict(argv=command, cwd=str(workspace), environment_keys=sorted(environment),
                                       execution_id=spec["execution_id"], model=spec["case"]["model"],
                                       variant=spec["case"]["variant"], reasoning="high", limits=spec["limits"]))
        record["surface_digest"] = metadata["surface_digest"]

        def watch():
            while not watch_end.wait(0.05):
                if time.time() * 1000 >= deadline_ms:
                    cancel()
                    return

        watcher = threading.Thread(target=watch, name="t3-policy-deadline", daemon=True)
        watcher.start()
        with (out / "sdk.stdout.log").open("xb") as stdout, (out / "sdk.stderr.log").open("xb") as stderr:
            process = subprocess.Popen(command, cwd=workspace, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
            record["runtime"]["sdk_launcher_pid"] = process.pid
            # Clock and robot admission stop at the same policy deadline.  The
            # launcher gets only shutdown time to write its native terminal record.
            left = max(0, deadline_ms / 1000 - time.time())
            try:
                process.wait(timeout=left + min(30, spec["limits"]["shutdown_seconds"] / 4))
            except subprocess.TimeoutExpired:
                raise TimeoutError("Official SDK did not settle at its policy deadline")
            record["sdk_exit_code"] = process.returncode
        policy_end = time.monotonic()
        record["policy_wall_s"] = policy_end - policy_start
    except BaseException as error:
        failure("episode", error)
    finally:
        watch_end.set()
        if policy_end is None and policy_start is not None:
            policy_end = time.monotonic()
            record["policy_wall_s"] = policy_end - policy_start
        # Finalization shares one wall allowance, not N independent timeouts.
        shutdown_deadline = time.monotonic() + spec["limits"]["shutdown_seconds"]
        if policy_start is not None:
            shutdown_deadline = min(shutdown_deadline,
                                    policy_start + spec["limits"]["policy_seconds"] + spec["limits"]["shutdown_seconds"])
        for signum in signals:
            signal.signal(signum, signal.SIG_IGN)
        try:
            if surface is not None:
                surface.stop_admission()
                record["ownership"]["admission_closed"] = True
            if process is not None and process.poll() is None:
                cancel()
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=max(0, min(5, shutdown_deadline - time.monotonic())))
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    failure("sdk_shutdown", RuntimeError("Owned SDK required SIGKILL"))
            if errors or stop.is_set():
                cancel()
            if surface is not None:
                bounded(lambda: surface.drain(cancel=cancel if stop.is_set() else None,
                                              timeout_s=max(0, shutdown_deadline-time.monotonic())),
                        shutdown_deadline, "actual-worker-drain")
                for thread in cancelled:
                    thread.join(max(0, shutdown_deadline - time.monotonic()))
                    if thread.is_alive():
                        raise TimeoutError("Backend cancellation did not settle")
                record["ownership"]["drained"] = True
            if control is not None:
                bounded(control.close, shutdown_deadline, "host-control-stop")
            if mcp is not None:
                mcp.stop(timeout_s=max(0, shutdown_deadline - time.monotonic()))
            record["ownership"]["servers_stopped"] = True
            if backend is not None and record["ownership"]["drained"]:
                bounded(lambda: _conclude(backend), shutdown_deadline, "benchmark-conclude")
                verdict = bounded(lambda: final_verdict(backend, spec["runtime"]["robot"]),
                                  shutdown_deadline, "benchmark-verdict")
                save(out / "verdict.json", dict(schema="t3-backend-verdict-v1", case=spec["case"],
                                                execution_id=spec["execution_id"], **json_value(verdict)))
                record["observed_environment_success"] = verdict["success"]
                record["score"] = verdict["score"]
                record["env_steps"] = backend.env_steps()
                record["finish"] = surface.finish
                record["primitive_calls"] = len(robo._ledger)
                robo._ledger.write_jsonl(robot_out / "calls.jsonl")
                from reproduction.episode import recorded_systemic_tool_errors
                systemic = recorded_systemic_tool_errors(robot_out)
                save(robot_out / "systemic-errors.json", systemic)
                if systemic:
                    errors.append("Primitive ledger contains infrastructure failures; see systemic-errors.json")
                record["executions"] = (surface.executions_used if arm is None else
                                          sum(turn["tool"] == "python" for turn in arm.turns))
                if arm is not None:
                    save(robot_out / "tool-turns.json", arm.turns)
                    save(robot_out / "sandbox-flags.json", arm.sandbox_flags)
        except BaseException as error:
            failure("finalization", error)
        try:
            # Never snapshot after a failed drain.  Teardown may still interrupt
            # the stuck work; supervisor then reaps only this episode's children.
            cleanup = bounded(lambda: stop_all(toolkit, daemons), shutdown_deadline, "simulator-stop")
            errors.extend("simulator_stop: " + message for message in cleanup)
            record["ownership"]["simulator_stopped"] = not cleanup
            if spec["runtime"]["robot"] == "robodojo_xpl_rgb" and not cleanup:
                client_codes = [daemon.proc.poll() for daemon in daemons if hasattr(daemon, "proc")]
                if not client_codes or any(code != 0 for code in client_codes):
                    raise RuntimeError("Official RoboDojo client did not exit cleanly")
                score = dojo_score(robot_out, spec, record.get("observed_environment_success"))
                save(out / "score.json", score)
                record["score"] = score["score"]
                record["official_score_evidence"] = "score.json"
        except BaseException as error:
            failure("cleanup", error)
        leaked = redact_leaks(out, secret_values)
        if leaked:
            errors.append("Episode capabilities were redacted from: " + ", ".join(leaked))
        record["wall_s"] = time.monotonic() - started
        record["policy_wall_s"] = record.get("policy_wall_s")
        save(out / "worker.json", record)
        os.chdir(original_cwd)
        for signum, previous in signals.items():
            signal.signal(signum, previous)
        channel.close()
    return 2 if errors else 0


def usage_totals(records):
    attempts = [attempt for row in records if row.get("path") == "/v1/responses"
                for attempt in row.get("attempts", []) if attempt.get("generation_budget_charged") is True]
    fields = {"input_tokens": [], "cached_input_tokens": [], "output_tokens": [], "reasoning_tokens": []}
    missing = 0
    for attempt in attempts:
        usage = attempt.get("usage", {}) if attempt.get("usage_status") == "reported" else {}
        values = dict(input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                      cached_input_tokens=usage.get("cached_input_tokens"),
                      reasoning_tokens=usage.get("reasoning_output_tokens"))
        for key, container, subkey in (("cached_input_tokens", "input_tokens_details", "cached_tokens"),
                                       ("reasoning_tokens", "output_tokens_details", "reasoning_tokens")):
            if values[key] is None and isinstance(usage.get(container), dict):
                values[key] = usage[container].get(subkey)
        known = {key: value if type(value) is int and value >= 0 else None for key, value in values.items()}
        missing += any(value is None for value in known.values())
        for key, value in known.items():
            fields[key].append(value)
    total = {key: sum(values) if values and all(value is not None for value in values) else None
             for key, values in fields.items()}
    return dict(total, observed_cost_usd=None, complete=bool(attempts) and missing == 0,
                missing_attempts=missing)


def policy_deadline_exchange(row, worker, host):
    """Only an observed cancellation at the shared policy bound is expected."""
    deadline = worker.get("policy_deadline_ms")
    attempts = row.get("attempts", [])
    if (host.get("status") != "timeout" or type(deadline) is not int
            or row.get("cancelled") != "request_deadline" or len(attempts) != 1
            or type(row.get("request_deadline_ms")) is not int
            or abs(row["request_deadline_ms"] - deadline) > 1000):
        return False
    attempt = attempts[0]
    ended = attempt.get("ended_at")
    status = attempt.get("status")
    return (type(ended) in (int, float) and ended * 1000 >= deadline
            and (status is None or type(status) is int and 200 <= status < 300)
            and attempt.get("error_type") in {"TimeoutError", "ConnectionResetError",
                                              "RemoteDisconnected", "ConnectionAbortedError"})


def normalize(spec, worker, host, relay, errors, evidence, wall_s, code_lengths=()):
    """Only complete identity-bound candidates reach controller verification."""
    errors = list(errors) + list(worker.get("errors", []))
    mode = "direct" if spec["case"]["variant"] == "native" else "ptc"
    policy = host.get("policy") if isinstance(host.get("policy"), dict) else {}
    counts = policy.get("counts") if isinstance(policy.get("counts"), dict) else {}
    observed = worker.get("observed_environment_success")
    if worker.get("case") != spec["case"] or worker.get("execution_id") != spec["execution_id"]:
        errors.append("Worker case/execution evidence identity mismatch")
    if worker.get("protocol_sha256") != spec["protocol_sha256"] or worker.get("limits") != spec["limits"]:
        errors.append("Worker protocol or budget identity mismatch")
    if relay.get("execution_id") != spec["execution_id"] or relay.get("model") != spec["case"]["model"]:
        errors.append("Model relay execution/model identity mismatch")
    if (host.get("schema") != "pyrualean-dsh-result-v2" or host.get("episode_id") != spec["execution_id"]
            or host.get("mode") != mode or policy.get("episode_id") != spec["execution_id"]
            or policy.get("mode") != mode or policy.get("session_id") != host.get("session_id")
            or not host.get("session_id") or policy.get("surface_digest") != worker.get("surface_digest")):
        errors.append("Official host/policy evidence identity mismatch")
    route = host.get("requested_route", {})
    if route != {"provider": "atomic-relay", "model": spec["case"]["model"], "reasoning": "high"}:
        errors.append("Official SDK changed the requested model route or reasoning")
    runtime_report = policy.get("ptc_runtime", {})
    if not isinstance(runtime_report, dict) or runtime_report.get("variant") != spec["case"]["variant"]:
        errors.append("Official SDK runtime did not attest the selected interface variant")
    if policy.get("startup_verified") is not True:
        errors.append("Official SDK did not verify startup")
    if host.get("status") not in {"completed", "call_budget", "timeout"}:
        errors.append("Host did not terminate by valid policy completion, call budget or timeout")
    if host.get("errors") != []:
        errors.append("Official SDK reported an infrastructure failure; see host-result.json")
    cleanup = host.get("cleanup")
    if not isinstance(cleanup, dict) or cleanup.get("host_closed") is not True:
        errors.append("Official SDK host cleanup is unverified")
    if policy.get("mcp_fiber_disposal") != {"state": "settled", "error": None}:
        errors.append("Official SDK MCP fiber did not settle")
    if worker.get("ownership") != dict(admission_closed=True, drained=True, servers_stopped=True,
                                       simulator_stopped=True):
        errors.append("Actual robot worker ownership did not settle")
    if type(observed) is not bool:
        errors.append("No observed boolean backend verdict; model finish is not a verdict")
    expected_exit = 124 if host.get("status") == "timeout" else 0
    if worker.get("sdk_exit_code") != expected_exit or host.get("exit_code") != expected_exit:
        errors.append("Official SDK terminal exit code mismatch")
    for field, cap in (("admitted_generations", "max_turns"), ("executions", "max_executions")):
        count = counts.get(field)
        if type(count) is not int or not 0 <= count <= spec["limits"][cap]:
            errors.append("Unobserved or exceeded SDK counter: " + field)
    generations = relay.get("generations")
    if type(generations) is not int or not 0 < generations <= spec["limits"]["max_turns"]:
        errors.append("Unobserved or exceeded actual model generation count")
    records = relay.get("records", [])
    failed_rows = [row for row in records if row.get("error_type")
                   or any(attempt.get("error_type") for attempt in row.get("attempts", []))]
    independent = [row for row in failed_rows if not policy_deadline_exchange(row, worker, host)]
    if relay.get("failed") is not False and (independent or not failed_rows):
        errors.append("Model relay encountered an infrastructure failure")
    if generations != counts.get("admitted_generations"):
        errors.append("SDK and transport generation counts disagree")
    executions = worker.get("executions")
    if type(executions) is not int or executions != counts.get("executions"):
        errors.append("SDK and actual worker execution counts disagree")
    for row in records:
        if row.get("model") != spec["case"]["model"] or not row.get("request_sha256"):
            errors.append("Model request evidence is not identity/hash bound")
        if row in independent:
            errors.append("Model transport attempt failed independently of the policy deadline")
    if not evidence.get("local_complete"):
        errors.append("Required local raw evidence is incomplete")
    candidate = not errors
    status = "unverified" if candidate and evidence.get("gateway_pending") else "valid" if candidate else "infrastructure_error"
    return dict(schema="t3-episode-outcome-v1", case=spec["case"], execution_id=spec["execution_id"],
                protocol_sha256=spec["protocol_sha256"], status=status,
                candidate_status="valid" if candidate else None,
                environment_success=observed if status == "valid" else None,
                observed_environment_success=observed if type(observed) is bool else None,
                score=worker.get("score") if status == "valid" else None,
                observed_score=worker.get("score"), wall_s=wall_s,
                policy_wall_s=worker.get("policy_wall_s"),
                metrics=dict(model_generations=generations if type(generations) is int else None,
                             executions=executions if type(executions) is int else None,
                             primitive_calls=worker.get("primitive_calls"),
                             code_chars_median=statistics.median(code_lengths) if code_lengths else None),
                usage=usage_totals(records), evidence=evidence, errors=errors,
                runtime=worker.get("runtime"), host_status=host.get("status"),
                limits=spec["limits"])


def evidence_files(out):
    """Hash only owned regular files; never follow host source/runtime symlinks."""
    files = []
    for directory, directories, names in os.walk(out, followlinks=False):
        directories[:] = sorted(name for name in directories if not (Path(directory) / name).is_symlink())
        for name in sorted(names):
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            files.append(dict(path=path.relative_to(out).as_posix(), bytes=path.stat().st_size,
                              sha256=digest_file(path)))
    return files


def redact_leaks(out, secrets):
    """Archive safety check, not success laundering: any leak invalidates the run."""
    leaked = []
    needles = [value.encode() for value in secrets if value]
    for directory, directories, names in os.walk(out, followlinks=False):
        directories[:] = [name for name in directories if not (Path(directory) / name).is_symlink()]
        for name in names:
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            # Scan across chunk boundaries without loading simulator videos in RAM.
            found, carry = False, b""
            maximum = max(map(len, needles), default=1)
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    data = carry + block
                    if any(needle in data for needle in needles):
                        found = True
                        break
                    carry = data[-maximum:]
            if found:
                data = path.read_bytes()
                for needle in needles:
                    data = data.replace(needle, b"[REDACTED]")
                path.write_bytes(data)
                leaked.append(path.relative_to(out).as_posix())
    return leaked


def run(spec_path, out):
    from reproduction.coordinated_pyrua import ResponsesRelay

    class NoReplayRelay(ResponsesRelay):
        def publish(self, index, record):
            super().publish(index, record)
            if any(attempt.get("network_error_stage") for attempt in record.get("attempts", [])):
                # The reusable relay otherwise retries undelivered network errors.
                # T3's gateway has already recorded this possibly-started attempt.
                with self.lock:
                    self.failed = True


    spec = validate_spec(read_json(spec_path))
    out = Path(out).absolute()
    # No reuse even after a boot failure: a fresh execution requires a new output.
    out.mkdir(mode=0o700)
    out = out.resolve(strict=True)
    started = time.monotonic()
    errors, secrets, relay, process, owned, relay_summary = [], [], None, None, None, {}
    worker = host = {}
    control = child_channel = None
    interrupted = []
    old_signals = {}
    terminal_deadline = started + spec["limits"]["startup_seconds"]
    policy_started = False
    for name in ("control", "workspace", "robot", "home", "tmp", "cache", "model"):
        (out / name).mkdir(mode=0o700)
    visible_spec = public_spec(spec)
    frozen = out / "control" / "spec.json"
    save(frozen, visible_spec)
    save(out / "supervisor.json", dict(schema="t3-supervisor-v1", execution_id=spec["execution_id"],
                                       runtime=versions(), source_sha256=digest_file(__file__),
                                       surface_source_sha256=digest_file(Path(__file__).with_name("t3_surfaces.py")),
                                       no_replay=True, gateway_evidence="controller-postflight-required"))

    def interrupt(signum, _frame):
        interrupted.append(signum)

    try:
        key = load_capability(spec["model_route"]["capability_file"],
                              [out, Path(__file__).resolve().parents[2]])
        secrets.append(key)
        verify_t3_runtime(spec["runtime"]["sdk"])
        environment = child_environment(spec["runtime"], out)
        if any(secret in value for value in environment.values() for secret in secrets):
            raise ValueError("Simulator environment would expose a model credential")
        owned = OwnedChildren()
        control, child_channel = socket.socketpair()
        for signum in (signal.SIGTERM, signal.SIGINT):
            old_signals[signum] = signal.signal(signum, interrupt)
        command = [spec["runtime"].get("host_python", spec["runtime"]["python"]),
                   "-B", "-m", "evaluation.harness2.t3_episode",
                   "--worker-spec", str(frozen), "--out", str(out),
                   "--channel-fd", str(child_channel.fileno())]
        save(out / "worker-launch.json", dict(argv=command, environment_keys=sorted(environment),
                                              cwd=str(out / "workspace"), execution_id=spec["execution_id"]))
        with (out / "worker.stdout.log").open("xb") as stdout, (out / "worker.stderr.log").open("xb") as stderr:
            process = subprocess.Popen(command, cwd=out / "workspace", env=environment,
                                       pass_fds=(child_channel.fileno(),), stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
            child_channel.close()
            child_channel = None
            startup_deadline = started + spec["limits"]["startup_seconds"]
            terminal_deadline = startup_deadline
            channel_open = True
            while process.poll() is None:
                owned.observe()
                if interrupted:
                    raise InterruptedError("Supervisor interrupted by " + signal.Signals(interrupted[0]).name)
                if time.monotonic() >= terminal_deadline:
                    raise TimeoutError("Worker exceeded " + ("policy/shutdown" if policy_started else "startup") + " bound")
                readable, _, _ = select.select([control] if channel_open else [], [], [], 0.05)
                if readable:
                    try:
                        message = _receive(control)
                    except EOFError:
                        channel_open = False
                        continue
                    if policy_started or message != {"phase": "policy_ready", "execution_id": spec["execution_id"]}:
                        raise ValueError("Unexpected or replayed worker readiness")
                    policy_started = True
                    deadline = time.monotonic() + spec["limits"]["policy_seconds"]
                    relay = NoReplayRelay(spec["model_route"]["base_url"], key, out / "model",
                                          max_turns=spec["limits"]["max_turns"],
                                          budget_s=spec["limits"]["policy_seconds"],
                                          payload_bytes=256 * 1024 * 1024, chunk_bytes=64 * 1024,
                                          model=spec["case"]["model"], retry_rate_limits=False,
                                          absolute_deadline=deadline, unified_retry=False)
                    secrets.append(relay.capability)
                    relay.policy_deadline = deadline
                    base = relay.start()
                    terminal_deadline = deadline + spec["limits"]["shutdown_seconds"]
                    _send(control, dict(execution_id=spec["execution_id"], capability=relay.capability,
                                        base_url=base, policy_clock_url=relay.policy_clock_url,
                                        deadline_ms=int((time.time() + max(0, deadline-time.monotonic())) * 1000)))
            if process.returncode != 0:
                errors.append("Worker exited unsuccessfully: " + str(process.returncode))
    except BaseException as error:
        message = f"{type(error).__name__}: {error}"
        for secret in secrets:
            message = message.replace(secret, "[REDACTED]")
        errors.append(message)
    finally:
        for signum in old_signals:
            signal.signal(signum, signal.SIG_IGN)
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                process.send_signal(signal.SIGTERM)
            shutdown_end = time.monotonic() + spec["limits"]["shutdown_seconds"]
            if policy_started:
                shutdown_end = min(terminal_deadline, shutdown_end)
            while process.poll() is None and time.monotonic() < shutdown_end:
                owned.observe()
                time.sleep(0.05)
        if control is not None:
            control.close()
        if child_channel is not None:
            child_channel.close()
        if relay is not None:
            try:
                relay.close()
            except Exception as error:
                errors.append("Relay close: " + type(error).__name__)
            relay_summary = dict(schema="t3-relay-evidence-v1", execution_id=spec["execution_id"],
                                 model=spec["case"]["model"], generations=relay.calls,
                                 failed=relay.failed, exhausted=relay.exhausted,
                                 records=relay.records, raw_gateway_pending=True)
        save(out / "relay.json", relay_summary)
        if owned is not None:
            cleanup = owned.settle()
            save(out / "owned-processes.json", cleanup)
            if cleanup["term_sent"] or cleanup["remaining"]:
                errors.append("Owned descendants outlived worker cleanup; see owned-processes.json")
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1)
        for signum, previous in old_signals.items():
            signal.signal(signum, previous)
        for path, label in ((out / "worker.json", "worker"), (out / "control" / "host-result.json", "host")):
            try:
                value = read_json(path)
                if not isinstance(value, dict):
                    raise ValueError("Evidence is not a JSON object")
                if label == "worker":
                    worker = value
                else:
                    host = value
            except (OSError, ValueError) as error:
                errors.append(f"Missing/invalid {label} evidence: {type(error).__name__}")
        if worker and worker.get("spec_sha256") != digest_file(frozen):
            errors.append("Worker did not bind its frozen spec bytes")
        leaked = redact_leaks(out, secrets)
        if leaked:
            errors.append("Credential leakage redacted from owned artifacts: " + ", ".join(leaked))
        code_lengths = []
        trace = out / "trace.jsonl"
        if trace.is_file():
            try:
                for line in trace.read_text().splitlines():
                    entry = json.loads(line)
                    if entry.get("episode") != spec["execution_id"]:
                        raise ValueError("Trace execution identity mismatch")
                    if (entry.get("event") == "tools/execute-start" and entry.get("nested") is False
                            and entry.get("name") in {"python", "run_code"}):
                        code = entry.get("arguments", {}).get("code")
                        if isinstance(code, str):
                            code_lengths.append(len(code))
            except (OSError, ValueError, TypeError) as error:
                errors.append("Invalid raw SDK trace: " + type(error).__name__)
        required = {"control/spec.json", "control/ready.json", "control/surface.json", "control/host-result.json",
                    "control/policy-state.json", "prompt.txt", "launch.json", "trace.jsonl", "verdict.json",
                    "worker.json", "relay.json", "owned-processes.json", "robot/calls.jsonl",
                    "robot/backend-calls.jsonl", "robot/harness-tool-calls.jsonl", "robot/systemic-errors.json"}
        if spec["runtime"]["robot"] == "robodojo_xpl_rgb":
            required.update({"score.json", "dojo-selection.json"})
        files = evidence_files(out)
        available = {item["path"] for item in files}
        manifest = dict(schema="t3-local-evidence-v1", case=spec["case"], execution_id=spec["execution_id"],
                        protocol_sha256=spec["protocol_sha256"], files=files,
                        missing=sorted(required - available), gateway_pending=True)
        save(out / "evidence.json", manifest)
        evidence = dict(manifest={"path": "evidence.json", "sha256": digest_file(out / "evidence.json")},
                        local_complete=not manifest["missing"], gateway_pending=True,
                        gateway_join=dict(execution_id=spec["execution_id"], relay_path="relay.json",
                                          relay_sha256=digest_file(out / "relay.json")))
        outcome = normalize(spec, worker, host, relay_summary, errors, evidence,
                            time.monotonic() - started, code_lengths)
        save(out / "outcome.json", outcome)
    print(json.dumps(outcome, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if outcome.get("candidate_status") == "valid" else 2


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--spec", type=Path)
    choice.add_argument("--worker-spec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--channel-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.worker_spec is not None:
        if args.channel_fd is None:
            parser.error("Private worker channel is required")
        return _worker(args.worker_spec, args.out.resolve(strict=True), args.channel_fd)
    return run(args.spec, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
