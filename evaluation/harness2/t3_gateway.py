#!/usr/bin/env python3
"""Private T3 Responses forwarding with execution-bound auth and complete wire evidence.

No scheduler, model loop, request replay, account failover, or payload rewriting.
The original upstream capability and the signing key remain on the controller.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = {"gpt-6-astra": ("g6", 19225), "gpt-6.2-astra": ("g62", 19226)}
RATES = {"gpt-6-astra": (12.5, 1.0, 50.0), "gpt-6.2-astra": (10.0, 0.4, 40.0)}
TERMINALS = {"response.completed", "response.incomplete", "response.failed"}
IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}\Z")
MAX_REQUEST = 48 * 1024 * 1024
MAX_EVENT = 8 * 1024 * 1024


def private_secret(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="ascii") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o777 != 0o600 or info.st_uid != os.geteuid():
            raise ValueError("Capability must be an owned mode-0600 regular file")
        value = stream.read(1025).strip()
    if not 32 <= len(value) <= 1024 or any(ord(c) <= 32 or ord(c) >= 127 for c in value):
        raise ValueError("Invalid capability encoding")
    return value


def exclusive_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def execution_capability(key, execution_id, model):
    if not IDENTITY.fullmatch(execution_id) or model not in MODELS:
        raise ValueError("Invalid execution identity or model")
    message = f"t3.{execution_id}.{MODELS[model][0]}"
    signature = hmac.new(key.encode("ascii"), message.encode("ascii"), hashlib.sha256).hexdigest()
    return message + "." + signature


def capability_identity(key, capability):
    parts = capability.split(".")
    if len(parts) != 4 or parts[0] != "t3" or not IDENTITY.fullmatch(parts[1]):
        return None
    model = next((name for name, (code, _) in MODELS.items() if code == parts[2]), None)
    if model is None:
        return None
    expected = execution_capability(key, parts[1], model)
    return (parts[1], model) if hmac.compare_digest(capability, expected) else None


def usage_values(value, model):
    unknown = dict(input_tokens=None, cached_input_tokens=None, output_tokens=None,
                   reasoning_tokens=None, observed_cost_usd=None, complete=False)
    if not isinstance(value, dict):
        return unknown
    incoming, outgoing = value.get("input_tokens"), value.get("output_tokens")
    if any(type(n) is not int or not 0 <= n <= 2**53 - 1 for n in (incoming, outgoing)) or incoming + outgoing == 0:
        return unknown
    input_details, output_details = value.get("input_tokens_details"), value.get("output_tokens_details")
    cached = input_details.get("cached_tokens") if isinstance(input_details, dict) else None
    reasoning = output_details.get("reasoning_tokens") if isinstance(output_details, dict) else None
    result = dict(unknown, input_tokens=incoming, output_tokens=outgoing)
    if type(reasoning) is int and 0 <= reasoning <= outgoing:
        result["reasoning_tokens"] = reasoning
    if type(cached) is not int or not 0 <= cached <= incoming:
        return result
    input_rate, cached_rate, output_rate = RATES[model]
    cost = (((incoming - cached) * input_rate + cached * cached_rate) * (2 if incoming > 272000 else 1)
            + outgoing * output_rate * (1.5 if incoming > 272000 else 1)) / 1e6
    return dict(result, cached_input_tokens=cached, observed_cost_usd=cost, complete=True)


class ResponseMeter:
    """Observe complete SSE events without modifying their bytes or imputing usage."""

    def __init__(self, content_type, model):
        self.sse = "text/event-stream" in content_type
        self.model = model
        self.pending = b""
        self.data = []
        self.oversized = False
        self.terminal_seen = False
        self.response_id = None
        self.reported_model = None
        self.usage = usage_values(None, model)

    def document(self, raw):
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError):
            return
        if not isinstance(value, dict):
            return
        terminal = isinstance(value.get("type"), str) and value["type"] in TERMINALS
        response = value.get("response") if terminal else value
        if not isinstance(response, dict):
            return
        terminal |= isinstance(response.get("status"), str) and response["status"] in {"completed", "incomplete", "failed"}
        if terminal:
            self.terminal_seen = True
            self.response_id = response.get("id") if isinstance(response.get("id"), str) else None
            self.reported_model = response.get("model") if isinstance(response.get("model"), str) else None
            self.usage = usage_values(response.get("usage"), self.model)

    def line(self, line):
        if not line:
            if self.data:
                self.document(b"\n".join(self.data))
                self.data.clear()
        elif line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
            self.data.append(line[5:].lstrip())
            if sum(map(len, self.data)) > MAX_EVENT:
                self.oversized = True
                self.data.clear()

    def feed(self, data):
        if self.oversized:
            return
        self.pending += data
        if self.sse:
            while b"\n" in self.pending:
                line, self.pending = self.pending.split(b"\n", 1)
                self.line(line.rstrip(b"\r"))
        if len(self.pending) > MAX_EVENT:
            self.oversized = True
            self.pending = b""
            self.data.clear()

    def finish(self):
        if not self.oversized:
            if self.sse:
                if self.pending:
                    self.line(self.pending.rstrip(b"\r"))
                self.line(b"")
            else:
                self.document(self.pending)


class Gateway:
    def __init__(self, root, upstream_capability, *, limit_usd=1500.0, routes=None, timeout_s=1800.0,
                 min_free_bytes=8 * 1024**3):
        if not math.isfinite(limit_usd) or limit_usd <= 0:
            raise ValueError("Model admission threshold must be positive")
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.raw = self.root / "raw"
        self.raw.mkdir(mode=0o700)
        self.key = secrets.token_hex(32)
        self.key_file = self.root / "bearer.token"
        fd = os.open(self.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(self.key + "\n")
        self.upstream_capability = upstream_capability
        self.routes = {model: entry[1] for model, entry in MODELS.items()} if routes is None else dict(routes)
        if not self.routes or any(model not in MODELS or type(port) is not int or not 0 < port < 65536
                                  for model, port in self.routes.items()):
            raise ValueError("Unsupported loopback upstream route")
        self.timeout_s, self.limit_usd = timeout_s, limit_usd
        self.min_free_bytes = min_free_bytes
        self.lock = threading.Lock()
        self.ledger = self.root / "requests.jsonl"
        with self.ledger.open("x"):
            pass
        self.starting = {model: self.health(model) for model in self.routes}
        exclusive_json(self.root / "initial-budget.json", self.starting)

    def health(self, model):
        connection = http.client.HTTPConnection("127.0.0.1", self.routes[model], timeout=10)
        try:
            connection.request("GET", "/healthz")
            response = connection.getresponse()
            value = json.loads(response.read(1024 * 1024))
            spent, budget = value.get("spent_usd"), value.get("budget_usd")
            if (response.status != 200 or value.get("ok") is not True or value.get("source") != "sub2api"
                    or type(value.get("budget_blocked")) is not bool
                    or any(type(n) not in (float, int) or not math.isfinite(n) or n < 0 for n in (spent, budget))):
                raise ValueError("Upstream budget evidence unavailable")
            return {"spent_usd": spent, "budget_usd": budget, "budget_blocked": value.get("budget_blocked") is True}
        finally:
            connection.close()

    def budget(self, model):
        current = self.health(model)
        delta = current["spent_usd"] - self.starting[model]["spent_usd"]
        if delta < 0:
            raise ValueError("Upstream accounting was reset")
        space = os.statvfs(self.root)
        available = space.f_bavail * space.f_frsize
        storage_blocked = available < self.min_free_bytes
        return dict(current, upstream_incremental_spend_usd=delta, storage_available_bytes=available,
                    storage_blocked=storage_blocked,
                    admission_blocked=current["budget_blocked"] or current["spent_usd"] >= current["budget_usd"]
                    or delta >= self.limit_usd or storage_blocked)

    def record(self, value):
        with self.lock, self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def reply(self, status, value):
                raw = json.dumps(value, allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.close_connection = True

            def authenticate(self):
                values = self.headers.get_all("Authorization", [])
                if self.headers.get("Origin") is not None or len(values) != 1 or not values[0].startswith("Bearer "):
                    return None
                supplied = values[0][7:]
                if not supplied.isascii() or len(supplied) > 512:
                    return None
                identity = capability_identity(owner.key, supplied)
                return identity if identity and identity[1] in owner.routes else None

            def do_GET(self):
                identity = self.authenticate()
                if identity is None:
                    return self.reply(401, {"error": {"code": "unauthorized"}})
                execution_id, model = identity
                if self.path == "/v1/models":
                    return self.reply(200, {"object": "list", "data": [{"id": model, "object": "model"}]})
                if self.path == "/healthz":
                    try:
                        return self.reply(200, {"schema": "t3-gateway-health-v1", "execution_id": execution_id,
                                                "model": model, "budget": owner.budget(model)})
                    except Exception:
                        return self.reply(503, {"error": {"code": "budget_unavailable"}})
                return self.reply(404, {"error": {"code": "not_found"}})

            def do_POST(self):
                self.connection.settimeout(90)
                identity = self.authenticate()
                if identity is None:
                    return self.reply(401, {"error": {"code": "unauthorized"}})
                if self.path not in {"/v1/responses", "/v1/responses/compact"}:
                    return self.reply(404, {"error": {"code": "not_found"}})
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                    return self.reply(400, {"error": {"code": "content_length_required"}})
                try:
                    length = int(lengths[0])
                    if not 0 < length <= MAX_REQUEST:
                        raise ValueError()
                except ValueError:
                    return self.reply(413, {"error": {"code": "request_size"}})
                execution_id, model = identity
                request_id = secrets.token_hex(16)
                directory = owner.raw / execution_id / request_id
                directory.mkdir(parents=True, mode=0o700)
                request_path, response_path = directory / "request.body", directory / "response.body"
                row = {"schema": "t3-model-request-v1", "event": "request_started", "execution_id": execution_id,
                       "request_id": request_id, "model": model, "path": self.path, "started_unix": time.time(),
                       "upstream_sent": False, "request_complete": False, "response_complete": False,
                       "request_bytes": 0, "response_bytes": 0, "upstream_http_status": None,
                       "request_body": str(request_path), "response_body": str(response_path)}
                owner.record(row)
                request_hash, response_hash = hashlib.sha256(), hashlib.sha256()
                connection = None
                meter = None
                headers_sent = False
                try:
                    with request_path.open("xb") as target:
                        while row["request_bytes"] < length:
                            chunk = self.rfile.read1(min(65536, length - row["request_bytes"]))
                            if not chunk:
                                raise EOFError("Incomplete request")
                            target.write(chunk)
                            request_hash.update(chunk)
                            row["request_bytes"] += len(chunk)
                        target.flush()
                        os.fsync(target.fileno())
                    row["request_complete"] = True
                    body = request_path.read_bytes()
                    payload = json.loads(body)
                    if not isinstance(payload, dict) or payload.get("model") != model:
                        row["gateway_refusal"] = "model_scope_mismatch"
                        return self.reply(403, {"error": {"code": "model_scope_mismatch"}})
                    row["budget_before"] = owner.budget(model)
                    if row["budget_before"]["admission_blocked"]:
                        storage = row["budget_before"]["storage_blocked"]
                        code = "t3_storage_headroom" if storage else "t3_budget_exhausted"
                        row["gateway_refusal"] = code
                        print(("T3_STORAGE_STOP " if storage else "T3_BUDGET_STOP ")
                              + json.dumps({"model": model, **row["budget_before"]}), flush=True)
                        return self.reply(507 if storage else 402, {"error": {"code": code}})
                    connection = http.client.HTTPConnection("127.0.0.1", owner.routes[model], timeout=owner.timeout_s)
                    # No forwarding of downstream credentials, cookies, or arbitrary headers.
                    headers = {"Authorization": "Bearer " + owner.upstream_capability,
                               "Content-Type": "application/json", "Accept-Encoding": "identity"}
                    if self.headers.get("Accept"):
                        headers["Accept"] = self.headers["Accept"]
                    if self.headers.get("OpenAI-Beta"):
                        headers["OpenAI-Beta"] = self.headers["OpenAI-Beta"]
                    row["upstream_sent"] = True
                    owner.record(dict(row, event="upstream_dispatching", request_sha256=request_hash.hexdigest()))
                    connection.request("POST", self.path, body=body, headers=headers)
                    response = connection.getresponse()
                    row["upstream_http_status"] = response.status
                    content_type = response.getheader("Content-Type", "application/octet-stream")
                    meter = ResponseMeter(content_type, model)
                    self.send_response(response.status)
                    for key in ("Content-Type", "Content-Length", "Content-Encoding", "Retry-After", "x-request-id"):
                        if response.getheader(key) is not None:
                            self.send_header(key, response.getheader(key))
                    self.send_header("x-t3-request-id", request_id)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                    self.close_connection = True
                    with response_path.open("xb") as target:
                        while chunk := response.read1(65536):
                            target.write(chunk)
                            response_hash.update(chunk)
                            row["response_bytes"] += len(chunk)
                            meter.feed(chunk)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        target.flush()
                        os.fsync(target.fileno())
                    if response.length not in (None, 0):
                        raise http.client.IncompleteRead(b"", response.length)
                    row["response_complete"] = True
                    meter.finish()
                except Exception as error:
                    row["error_type"] = type(error).__name__
                    if not headers_sent:
                        try:
                            self.reply(502, {"error": {"code": "t3_forwarding_failed"}, "request_id": request_id})
                        except OSError:
                            pass
                finally:
                    if connection is not None:
                        connection.close()
                    for body_path in (request_path, response_path):
                        if body_path.exists():
                            try:
                                with body_path.open("rb") as stored:
                                    os.fsync(stored.fileno())
                            except OSError as error:
                                row["evidence_error_type"] = type(error).__name__
                                row["response_complete"] = False
                    row.update(event="request_finished", finished_unix=time.time(), request_sha256=request_hash.hexdigest(),
                               response_sha256=response_hash.hexdigest(), automatic_replay=False,
                               usage=meter.usage if meter else usage_values(None, model),
                               response_terminal_seen=meter.terminal_seen if meter else False,
                               response_id=meter.response_id if meter else None,
                               reported_model=meter.reported_model if meter else None)
                    exclusive_json(directory / "receipt.json", row)
                    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                    owner.record(row)

        return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--out", type=Path, required=True)
    serve.add_argument("--upstream-capability-file", type=Path, required=True)
    serve.add_argument("--limit-usd", type=float, default=1500.0)
    serve.add_argument("--port", type=int, default=0)
    mint = commands.add_parser("capability")
    mint.add_argument("--ready", type=Path, required=True)
    mint.add_argument("--execution-id", required=True)
    mint.add_argument("--model", choices=MODELS, required=True)
    mint.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "capability":
        ready = json.loads(args.ready.read_bytes())
        capability = execution_capability(private_secret(ready["signing_key_file"]), args.execution_id, args.model)
        with args.out.open("x", encoding="ascii") as stream:
            stream.write(capability + "\n")
        print(json.dumps({"schema": "t3-execution-capability-v1", "execution_id": args.execution_id,
                          "model": args.model, "capability_file": str(args.out)}))
        return
    owner = Gateway(args.out, private_secret(args.upstream_capability_file), limit_usd=args.limit_usd)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), owner.handler())
    ready = {"schema": "t3-gateway-ready-v1", "event": "t3_gateway_ready", "pid": os.getpid(),
             "base_url": f"http://127.0.0.1:{server.server_port}/v1", "models": list(owner.routes),
             "signing_key_file": str(owner.key_file.resolve()), "signing_key_controller_only": True,
             "ledger": str(owner.ledger.resolve()), "raw_root": str(owner.raw.resolve()),
             "admission_threshold_usd_per_model": args.limit_usd, "initial_budget": owner.starting,
             "model_failover": False, "request_replay": False}
    exclusive_json(owner.root / "ready.json", ready)
    print(json.dumps(ready), flush=True)
    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
