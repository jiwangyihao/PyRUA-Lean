"""Isolated, loopback-only RPent simulator bridge; no model credentials or VLA.

Run under the simulator's Python environment. The controller must reach this
listener through an SSH local forward, never expose it on a public interface.
Each start uses a new output directory and creates its own simulator process.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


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
        self.lock = threading.RLock()
        self.toolkit = None
        self.daemons = []
        self.episode = None
        self.audit = args.root / "bridge.jsonl"

    def event(self, kind, **value):
        row = dict(event=kind, time_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                   episode=self.episode, **value)
        with self.audit.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def start(self, request):
        from pyrualean.hosts.rpent_robocasa import Cell, boot, dump_card
        if self.toolkit is not None:
            raise RuntimeError("Close the owned episode before starting another")
        episode = request["episode"]
        if not isinstance(episode, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", episode):
            raise ValueError("Invalid episode identifier")
        out = self.args.root / episode
        out.mkdir(mode=0o700)
        self.episode = episode
        cell = Cell(task=request["task"], suite=request.get("suite", "target"),
                    seed=int(request["seed"]), cuda_device=self.args.gpu,
                    max_episode_steps=int(request.get("max_env_steps", 1200)))
        memory = out / "empty-memory"
        memory.mkdir(mode=0o700)
        (memory / "MEMORY.md").write_text("", encoding="utf-8")
        self.event("boot_begin", cell=dataclasses.asdict(cell), no_vla=True,
                   host=os.uname().nodename, bridge_pid=os.getpid())
        started = time.monotonic()
        self.toolkit, self.daemons = boot(
            cell, out, rpent_root=str(self.args.rpent), vla_enabled=False,
            robocasa_assets_path=str(self.args.assets), memory_dir=str(memory))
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
        self.event("boot_end", elapsed_s=time.monotonic()-started, pair_hash=pair_hash,
                   image_hashes={name: value["sha256"] for name, value in images.items()})
        return {"episode": episode, "card": card, "initial": initial, "pair_hash": pair_hash,
                "boot_s": time.monotonic()-started}

    def dispatch(self, request):
        operation = request["op"]
        if operation == "start":
            with self.lock:
                return self.start(request)
        if self.toolkit is None or request.get("episode") != self.episode:
            raise ValueError("No matching owned episode")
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
                from pyrualean.robocasa import STATEFUL_TOOLS
                allowed = set(STATEFUL_TOOLS) | {"view_env_state", "back_project_batch", "query_world_map"}
                if name not in allowed or name in {"rldx_skill", "rldx_arm"}:
                    raise ValueError("Tool is outside the no-VLA robot backend")
                started = time.monotonic()
                self.event("tool_begin", name=name, arguments=request["arguments"])
                value = json_value(self.backend.execute_tool(name, request["arguments"]).result)
                self.event("tool_end", name=name, elapsed_s=time.monotonic()-started, value=value)
                return value
            if operation == "status":
                return {"success": self.backend.solved(), "env_steps": self.backend.env_steps()}
            if operation == "close":
                status = {"success": self.backend.solved(), "env_steps": self.backend.env_steps()}
                from pyrualean.hosts.common import stop_all
                errors = stop_all(self.toolkit, self.daemons)
                self.event("episode_end", **status, cleanup_errors=errors)
                self.toolkit, self.daemons = None, []
                return {**status, "cleanup_errors": errors}
            raise ValueError("Unknown bridge operation")

    def close(self):
        if self.toolkit is not None:
            self.dispatch({"op": "close", "episode": self.episode})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rpent", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, help="Exclusive owner-private receipt for a directly launched bridge")
    args = parser.parse_args()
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
             "root": str(args.root), "pid": os.getpid(), "node": os.uname().nodename, "gpu": args.gpu}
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
