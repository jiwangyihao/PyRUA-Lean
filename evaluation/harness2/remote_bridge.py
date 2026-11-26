"""Isolated, loopback-only RPent bridge; no provider credentials or ambient VLA opt-in.

Run under the simulator's Python environment. The controller must reach this
listener through an SSH local forward, never expose it on a public interface.
Each start uses a new output directory and creates its own simulator process.
Full primitives require an operator-pinned manifest and matching host opt-in:
RoboCasa additionally requires its RLDX path; LIBERO derives Pi0.5/SAM3 paths
from the verified resource manifest and starts private native policy servers.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rldx_policy import apply_profile, pinned_model, primitive_mode
from libero_policy import pinned_libero


_SNAPSHOT_CAMERA = "agentview_right"
_SNAPSHOT_NATIVE_CAMERA = "robot0_agentview_right"
_SNAPSHOT_SIZE = 768


def json_value(value):
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, bytes):
        return {"encoding": "base64", "data": base64.b64encode(value).decode()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported simulator result: {type(value).__name__}")


class Simulator:
    def __init__(self, args):
        self.args = args
        self.robot = getattr(args, "robot", "robocasa")
        if self.robot not in ("robocasa", "libero"):
            raise ValueError("Unsupported recording robot")
        self.primitives = primitive_mode(getattr(args, "primitives", "no-vla"))
        self.vla_model_path = self.rldx_profile = self.pi05_profile = None
        self.policy_environment = {}
        if self.robot == "libero":
            if self.primitives != "full" or getattr(args, "vla_model_path", None) is not None:
                raise ValueError("LIBERO requires --primitives full and manifest-derived checkpoint paths")
            self.pi05_profile, self.policy_environment = pinned_libero(getattr(args, "vla_manifest", None))
        else:
            self.vla_model_path, self.rldx_profile = pinned_model(
                self.primitives, getattr(args, "vla_model_path", None), getattr(args, "vla_manifest", None))
        self.policy_fields = ({"pi05_profile": self.pi05_profile} if self.pi05_profile is not None else
                              {"rldx_profile": self.rldx_profile} if self.rldx_profile is not None else {})
        self.identity = {}
        if self.robot == "libero":
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            if re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", boot_id) is None:
                raise ValueError("LIBERO bridge requires the actual Linux boot identity")
            self.identity.update(robot=self.robot, no_vla=False, boot_id=boot_id)
        self.lock = threading.RLock()
        self.toolkit = None
        self.daemons = []
        self.episode = None
        self.audit = args.root / "bridge.jsonl"
        self._stereo_observation = False
        self._snapshot_dir = None
        self._snapshot_lock = threading.Lock()
        self._snapshot_images = {}
        self._snapshot_attempts = set()

    def event(self, kind, **value):
        row = {"event": kind, "time_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
               "episode": self.episode, **self.identity, **self.policy_fields, **value}
        with self.audit.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def _snapshot_identity(self):
        step = self.toolkit.state.latest_record().step_idx
        physics_steps = self.backend.env_steps()
        if type(step) is not int or step < 0 or type(physics_steps) is not int or physics_steps < 0:
            raise ValueError("Snapshot has no native recorded identity")
        return step, physics_steps

    def _record_snapshot(self, step, *, previous=None, initial=False):
        """Called only under the action lock; failure never replaces an action result."""
        episode = self.episode
        key = (episode, step) if type(step) is int and step >= 0 else None
        try:
            if key is None:
                raise ValueError("Snapshot requires an absolute recorded step")
            with self._snapshot_lock:
                if key in self._snapshot_attempts:
                    raise ValueError("Duplicate snapshot step")
                self._snapshot_attempts.add(key)
            if initial:
                self._snapshot_dir.mkdir(mode=0o700)
            if isinstance(previous, Exception):
                raise previous
            before = self._snapshot_identity()
            if before[0] != step or (initial and step != 0):
                raise ValueError("Snapshot does not match the completed recorded step")
            if not initial and (previous is None or step <= previous[0] or before[1] < previous[1]):
                raise ValueError("Snapshot step did not advance with the completed action")

            import numpy as np
            from PIL import Image

            env = self.toolkit._primitives.env
            meta = env.get_camera_meta(_SNAPSHOT_CAMERA, height=_SNAPSHOT_SIZE, width=_SNAPSHOT_SIZE)
            if (not isinstance(meta, dict) or meta.get("camera_name") != _SNAPSHOT_NATIVE_CAMERA
                    or type(meta.get("height")) is not int or meta["height"] != _SNAPSHOT_SIZE
                    or type(meta.get("width")) is not int or meta["width"] != _SNAPSHOT_SIZE):
                raise ValueError("Snapshot camera calibration identity mismatch")
            pixels = env.render_camera(_SNAPSHOT_CAMERA, height=_SNAPSHOT_SIZE,
                                       width=_SNAPSHOT_SIZE, depth=False)
            if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                    or pixels.shape != (_SNAPSHOT_SIZE, _SNAPSHOT_SIZE, 3)):
                raise ValueError("Snapshot camera did not return native RGB")
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format="PNG")
            data = buffer.getvalue()
            if self._snapshot_identity() != before or self.episode != episode:
                raise ValueError("Snapshot changed native identity during capture")
            digest = hashlib.sha256(data).hexdigest()
            path = self._snapshot_dir / f"{step}.png"
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                stream.write(data)
            self.event("snapshot_image", step=step, camera=_SNAPSHOT_CAMERA,
                       native_camera=_SNAPSHOT_NATIVE_CAMERA, width=_SNAPSHOT_SIZE,
                       height=_SNAPSHOT_SIZE, sha256=digest, physics_steps=before[1])
            # The caller publishes only after recording the completed action.
            return path, digest
        except Exception as error:
            with self._snapshot_lock:
                self._snapshot_images.pop(key, None)
            try:
                self.event("snapshot_image_error", step=step if key is not None else None,
                           camera=_SNAPSHOT_CAMERA, error=type(error).__name__)
            except Exception:
                # Audit I/O failure also leaves this frame unpublished. It must
                # never turn an already completed physical action into a retry.
                pass
            return None

    def _snapshot_image(self, request):
        step, camera, episode = request.get("step"), request.get("camera"), request.get("episode")
        if type(step) is not int or step < 0 or camera != _SNAPSHOT_CAMERA:
            raise ValueError("Snapshot requires the negotiated camera and an absolute integer step")
        key = (episode, step)
        with self._snapshot_lock:
            if not self._stereo_observation or self.toolkit is None or episode != self.episode:
                raise ValueError("No matching negotiated snapshot episode")
            image = self._snapshot_images.get(key)
            if image is None:
                raise FileNotFoundError("No snapshot recorded for this exact step")
        path, digest = image
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Recorded snapshot checksum mismatch")
        with self._snapshot_lock:
            if (not self._stereo_observation or episode != self.episode
                    or self._snapshot_images.get(key) is not image):
                raise ValueError("Snapshot no longer belongs to the owned episode")
        return {"episode": episode, "step": step, "camera": camera, "mimeType": "image/png",
                "data": base64.b64encode(data).decode(), "sha256": digest}

    def _clear_snapshots(self):
        with self._snapshot_lock:
            self._stereo_observation = False
            self._snapshot_dir = None
            self._snapshot_images.clear()
            self._snapshot_attempts.clear()

    def start(self, request):
        if set(request) - {"op", "episode", "robot", "task", "suite", "seed", "max_env_steps",
                           "stereo_observation", "primitives"}:
            raise ValueError("Unexpected start fields; checkpoint and limits are operator-pinned")
        if request.get("robot", "robocasa") != self.robot:
            raise ValueError("Bridge robot requires matching explicit operator and host selection")
        if primitive_mode(request.get("primitives", "no-vla")) != self.primitives:
            raise ValueError("Bridge primitives require matching explicit operator and host opt-in")
        stereo_observation = request.get("stereo_observation", False)
        if type(stereo_observation) is not bool:
            raise ValueError("stereo_observation must be a boolean")
        suite, task = request.get("suite", "target"), request["task"]
        if self.robot == "libero":
            if stereo_observation:
                raise ValueError("LIBERO recording does not support stereo/System-1 observations")
            if (not isinstance(suite, str) or not suite.startswith("libero_")
                    or type(task) is not int or task < 0
                    or type(request.get("seed")) is not int
                    or type(request.get("max_env_steps", 1200)) is not int
                    or request.get("max_env_steps", 1200) <= 0):
                raise ValueError("LIBERO requires a native suite, integer task/seed and positive step limit")
        elif not isinstance(task, str) or not task or not isinstance(suite, str) or suite.startswith("libero_"):
            raise ValueError("RoboCasa requires a named task and RoboCasa suite")
        if self.toolkit is not None:
            raise RuntimeError("Close the owned episode before starting another")
        episode = request["episode"]
        if not isinstance(episode, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", episode):
            raise ValueError("Invalid episode identifier")
        if self.rldx_profile is not None:
            model_path, profile = pinned_model(self.primitives, self.args.vla_model_path, self.args.vla_manifest)
            if model_path != self.vla_model_path or profile != self.rldx_profile:
                raise ValueError("Pinned RLDX profile changed before simulator boot")
            rldx_environment = apply_profile(profile)
        if self.robot == "libero":
            profile, environment = pinned_libero(self.args.vla_manifest)
            if profile != self.pi05_profile or environment != self.policy_environment:
                raise ValueError("Pinned Pi0.5/SAM3 profile changed before simulator boot")
            # Native private servers inherit these; preserve operator OPENPI_DATA_HOME.
            os.environ.update(environment)
            from pyrualean.hosts.rpent_libero import Cell, boot, dump_card
        else:
            from pyrualean.hosts.rpent_robocasa import Cell, boot, dump_card
        out = self.args.root / episode
        out.mkdir(mode=0o700)
        self.episode = episode
        cell = Cell(task=task, suite=suite, seed=int(request["seed"]), cuda_device=self.args.gpu,
                    max_episode_steps=int(request.get("max_env_steps", 1200)))
        if self.robot == "libero":
            self.identity.update(suite=cell.suite, task=cell.task, seed=cell.seed)
            boot_options = dict(rpent_root=str(self.args.rpent), env_only=False,
                                vla_endpoint=None, sam3_endpoint=None)
        else:
            memory = out / "empty-memory"
            memory.mkdir(mode=0o700)
            (memory / "MEMORY.md").write_text("", encoding="utf-8")
        self.event("boot_begin", cell=dataclasses.asdict(cell), no_vla=self.primitives == "no-vla",
                   **({"primitives": "full", "vla_enabled": True} if self.pi05_profile is not None else {}),
                   **({"rldx_environment": rldx_environment} if self.rldx_profile is not None else {}),
                   **({"policy_environment": self.policy_environment, "boot_options": boot_options}
                      if self.pi05_profile is not None else {}),
                   host=os.uname().nodename, bridge_pid=os.getpid())
        started = time.monotonic()
        if self.robot == "libero":
            self.toolkit, self.daemons = boot(cell, out, **boot_options)
        else:
            self.toolkit, self.daemons = boot(
                cell, out, rpent_root=str(self.args.rpent), vla_enabled=self.primitives == "full",
                robocasa_assets_path=str(self.args.assets), memory_dir=str(memory),
                **({"env_only": False, "vla_model_path": str(self.vla_model_path)}
                   if self.rldx_profile is not None else {}))
        self.backend = __import__("pyrualean.hosts.common", fromlist=["RpentBackend"]).RpentBackend(self.toolkit)
        card = dataclasses.asdict(dump_card(self.toolkit, cell, out))
        images = {}
        for camera, path in card["images"].items():
            data = Path(path).read_bytes()
            images[camera] = {"data": base64.b64encode(data).decode(),
                              "sha256": hashlib.sha256(data).hexdigest(), "mimeType": "image/png"}
        card["images"] = images
        initial = json_value(self.toolkit.execute_tool("view_env_state", {"step": 0}).result)
        pair_hash = hashlib.sha256(json.dumps(
            {"state": initial.get("state"), "task_progress": initial.get("task_progress"),
             "task_language": initial.get("task_language"),
             "images": {name: value["sha256"] for name, value in images.items()}},
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if stereo_observation:
            try:
                # Sibling to the toolkit output: generic artifacts cannot reach
                # these private, immutable episode/absolute-step PNGs.
                self._snapshot_dir = self.args.root / f".snapshots-{episode}"
                frame = self._record_snapshot(initial.get("step"), initial=True)
                if frame is None:
                    raise RuntimeError("Initial native snapshot unavailable")
                with self._snapshot_lock:
                    self._snapshot_images[(episode, 0)] = frame
                    self._stereo_observation = True
            except Exception:
                from pyrualean.hosts.common import stop_all
                try:
                    stop_all(self.toolkit, self.daemons)
                finally:
                    self.toolkit, self.daemons = None, []
                    self._clear_snapshots()
                raise RuntimeError("Stereo snapshot initialization failed") from None
        self.event("boot_end", elapsed_s=time.monotonic()-started, pair_hash=pair_hash,
                   image_hashes={name: value["sha256"] for name, value in images.items()})
        response = {"episode": episode, "card": card, "initial": initial, "pair_hash": pair_hash,
                    "boot_s": time.monotonic()-started, **self.identity, **self.policy_fields}
        if self.primitives == "full":
            response.update(primitives="full", no_vla=False, vla_enabled=True)
        if self.pi05_profile is not None:
            response["policy_environment"] = dict(self.policy_environment)
        if stereo_observation:
            response["snapshot_cameras"] = [_SNAPSHOT_CAMERA]
        return response

    def dispatch(self, request):
        operation = request["op"]
        if operation == "start":
            with self.lock:
                return self.start(request)
        if self.toolkit is None or request.get("episode") != self.episode:
            raise ValueError("No matching owned episode")
        if operation == "snapshot_image":
            # Immutable completed steps are readable while the next action owns
            # the action lock. Retrieval never asks the simulator to render.
            return self._snapshot_image(request)
        if operation == "artifact":
            # Exact pinned steps remain readable during the next action. Do not
            # take the action lock: that would serialize private snapshots.
            name = request["name"]
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError("Artifact must be a basename")
            # None selects a session file (e.g. success_criteria.md); -1 selects the latest recorded step.
            step = request.get("step", -1)
            if step is not None and type(step) is not int:
                raise ValueError("Artifact step must be an integer or null")
            data = self.backend.artifact(name, step=step)
            return {"data": base64.b64encode(data).decode(),
                    "sha256": hashlib.sha256(data).hexdigest()}
        if operation == "cancel":
            self.backend.cancel()
            return None
        with self.lock:
            if operation == "execute":
                name = request["name"]
                if self.robot == "libero":
                    from pyrualean.libero import STATEFUL_TOOLS
                    allowed = set(STATEFUL_TOOLS) | {"view_env_state", "view_camera_meta", "segment", "back_project"}
                else:
                    from pyrualean.robocasa import STATEFUL_TOOLS
                    allowed = set(STATEFUL_TOOLS) | {"view_env_state", "back_project_batch", "query_world_map"}
                if name not in allowed or (self.primitives == "no-vla" and name in {"rldx_skill", "rldx_arm"}):
                    label = "no-VLA" if self.primitives == "no-vla" else "full"
                    raise ValueError(f"Tool is outside the {label} robot backend")
                started = time.monotonic()
                env_steps_before = self.backend.env_steps() if self.robot == "libero" else None
                self.event("tool_begin", name=name, arguments=request["arguments"])
                previous = None
                capture = self._stereo_observation and name in STATEFUL_TOOLS
                if capture:
                    try:
                        previous = self._snapshot_identity()
                    except Exception as error:
                        previous = error
                value = json_value(self.backend.execute_tool(name, request["arguments"]).result)
                step_evidence = ({"env_steps_before": env_steps_before,
                                  "env_steps_after": self.backend.env_steps()} if self.robot == "libero" else {})
                frame = None
                if capture:
                    step = value.get("step") if isinstance(value, dict) else None
                    frame = self._record_snapshot(step, previous=previous)
                try:
                    self.event("tool_end", name=name, elapsed_s=time.monotonic()-started, value=value, **step_evidence)
                except OSError:
                    if not capture:
                        raise
                    # Already executed. Return the real result, not a retriable
                    # RPC error. Without the end receipt this frame is unusable.
                else:
                    if frame is not None:
                        with self._snapshot_lock:
                            self._snapshot_images[(self.episode, step)] = frame
                return value
            if operation == "status":
                return {"success": self.backend.solved(), "env_steps": self.backend.env_steps()}
            if operation == "close":
                status = {"success": self.backend.solved(), "env_steps": self.backend.env_steps()}
                from pyrualean.hosts.common import stop_all
                errors = stop_all(self.toolkit, self.daemons)
                try:
                    self.event("episode_end", **status, cleanup_errors=errors)
                except OSError as exc:
                    if not self._stereo_observation:
                        raise
                    # The simulator is already stopped. Surface the missing receipt
                    # to the caller without retaining a dead toolkit or retrying close.
                    errors.append(f"episode_end audit: {type(exc).__name__}")
                finally:
                    self.toolkit, self.daemons = None, []
                    self._clear_snapshots()
                return {**status, "cleanup_errors": errors}
            raise ValueError("Unknown bridge operation")

    def close(self):
        if self.toolkit is not None:
            self.dispatch({"op": "close", "episode": self.episode})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rpent", type=Path, required=True)
    parser.add_argument("--assets", type=Path, help="Required only for RoboCasa")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, help="Exclusive owner-private receipt for a directly launched bridge")
    parser.add_argument("--robot", choices=("robocasa", "libero"), default="robocasa")
    parser.add_argument("--primitives", choices=("no-vla", "full"), default="no-vla")
    parser.add_argument("--vla-model-path", type=Path, help="Operator-pinned installed RLDX checkpoint root")
    parser.add_argument("--vla-manifest", type=Path, help="Verified node model/resource manifest")
    args = parser.parse_args(argv)
    if args.robot == "robocasa" and args.assets is None:
        parser.error("--assets is required for RoboCasa")
    os.umask(0o077)
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.token_file.stat().st_mode & 0o077:
        raise ValueError("Bridge capability file must be owner-private")
    token = args.token_file.read_text(encoding="ascii").strip()
    if len(token) < 32:
        raise ValueError("Bridge capability must contain at least 32 characters")
    sim = Simulator(args)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            credentials = self.headers.get_all("Authorization", [])
            if (len(credentials) != 1 or not credentials[0].isascii()
                    or not hmac.compare_digest(credentials[0], "Bearer " + token)
                    or self.headers.get("Origin") is not None):
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":false,"error":"Unauthorized"}')
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if self.path != "/rpc" or not 0 < length <= 1024 * 1024:
                    raise ValueError("Invalid request")
                request = json.loads(self.rfile.read(length))
                value = {"ok": True, "value": sim.dispatch(request)}
                status = 200
            except Exception as error:
                value = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                sim.event("error", error=value["error"])
                status = 400
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    def shutdown(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    ready = {"event": "bridge_ready", "host": "127.0.0.1", "port": server.server_port,
             "root": str(args.root), "pid": os.getpid(), "node": os.uname().nodename, "gpu": args.gpu,
             **sim.identity, **sim.policy_fields}
    if sim.primitives == "full":
        ready.update(primitives="full", no_vla=False, vla_enabled=True)
    if sim.pi05_profile is not None:
        ready["policy_environment"] = dict(sim.policy_environment)
    if args.ready_file is not None:
        with args.ready_file.open("x", encoding="utf-8") as stream:
            print(json.dumps(ready), file=stream)
    print(json.dumps(ready), flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        sim.close()
        server.server_close()


if __name__ == "__main__":
    main()
