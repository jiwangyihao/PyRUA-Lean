"""Consumer-visible security, transport and accounting boundaries of the T3 gateway."""
from contextlib import contextmanager
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from t3_gateway import Gateway, ResponseMeter, capability_identity, execution_capability, usage_values

MODEL = "gpt-6-astra"


@contextmanager
def running_gateway(tmp_path, *, response_body=None, truncated=False):
    state = {"requests": [], "spent": 10.0}
    if response_body is None:
        response_body = (
            'data: {"type":"response.output_text.delta","delta":"好"}\n\n'
            'data: {"type":"response.completed","response":{"id":"resp-test",'
            '"model":"gpt-6-astra","status":"completed","usage":{"input_tokens":100,'
            '"input_tokens_details":{"cached_tokens":40},"output_tokens":20,'
            '"output_tokens_details":{"reasoning_tokens":5}}}}\n\n'
        ).encode()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            body = json.dumps({"ok": True, "source": "sub2api", "spent_usd": state["spent"],
                               "budget_usd": 4000, "budget_blocked": False}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state["requests"].append({"body": body, "authorization": self.headers.get("Authorization"),
                                      "path": self.path})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(response_body) + (23 if truncated else 0)))
            self.end_headers()
            self.wfile.write(response_body)
            self.wfile.flush()
            self.close_connection = True

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, kwargs={"poll_interval": 0.01})
    upstream_thread.start()
    finished = threading.Event()

    class ObservedGateway(Gateway):
        def record(self, value):
            super().record(value)
            if value["event"] == "request_finished":
                finished.set()

    try:
        owner = ObservedGateway(tmp_path / "gateway", "upstream-secret-not-for-node",
                                routes={MODEL: upstream.server_port}, limit_usd=5, min_free_bytes=0)
        server = ThreadingHTTPServer(("127.0.0.1", 0), owner.handler())
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield owner, server.server_port, state, finished, response_body
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    finally:
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)


def request(port, capability, body, *, path="/v1/responses", extra_headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json", **(extra_headers or {})}
    if capability is not None:
        headers["Authorization"] = "Bearer " + capability
    try:
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        try:
            raw = response.read()
        except http.client.IncompleteRead as error:
            raw = error.partial
        return response.status, raw
    finally:
        connection.close()


def receipts(owner):
    return [json.loads(p.read_bytes()) for p in owner.raw.glob("*/*/receipt.json")]


def test_execution_capability_cannot_be_rebound_to_another_model_or_case():
    key = "a" * 64
    token = execution_capability(key, "case-a1", MODEL)
    assert capability_identity(key, token) == ("case-a1", MODEL)
    assert capability_identity(key, token.replace("case-a1", "case-a2")) is None
    assert capability_identity(key, token.replace(".g6.", ".g62.")) is None
    assert capability_identity("b" * 64, token) is None
    with pytest.raises(ValueError):
        execution_capability(key, "../escape", MODEL)


def test_unauthorized_origin_and_model_mismatch_never_reach_upstream(tmp_path):
    with running_gateway(tmp_path) as (owner, port, state, finished, _):
        body = json.dumps({"model": MODEL, "input": "payload"}).encode()
        assert request(port, None, body)[0] == 401
        token = execution_capability(owner.key, "scope-a1", MODEL)
        assert request(port, token, body, extra_headers={"Origin": "https://example.com"})[0] == 401
        wrong = json.dumps({"model": "gpt-6.2-astra", "input": "payload"}).encode()
        assert request(port, token, wrong)[0] == 403
        assert finished.wait(5)
        assert state["requests"] == []
        row = receipts(owner)[0]
        assert row["upstream_sent"] is False
        assert row["gateway_refusal"] == "model_scope_mismatch"


def test_raw_forwarding_preserves_bytes_and_binds_complete_receipt(tmp_path):
    with running_gateway(tmp_path) as (owner, port, state, finished, upstream_body):
        token = execution_capability(owner.key, "paired-case-a1", MODEL)
        raw = b'{ "model": "gpt-6-astra", "input": "spacing remains unchanged", "stream": true }'
        status, output = request(port, token, raw)
        assert status == 200 and output == upstream_body
        assert finished.wait(5)
        assert state["requests"] == [{"body": raw, "authorization": "Bearer upstream-secret-not-for-node",
                                       "path": "/v1/responses"}]
        row = receipts(owner)[0]
        assert row["execution_id"] == "paired-case-a1" and row["model"] == MODEL
        assert Path(row["request_body"]).read_bytes() == raw
        assert Path(row["response_body"]).read_bytes() == upstream_body
        assert row["request_sha256"] == hashlib.sha256(raw).hexdigest()
        assert row["response_sha256"] == hashlib.sha256(upstream_body).hexdigest()
        assert row["request_complete"] and row["response_complete"] and row["response_terminal_seen"]
        assert row["usage"]["cached_input_tokens"] == 40
        assert row["usage"]["observed_cost_usd"] == pytest.approx((60 * 12.5 + 40 + 20 * 50) / 1e6)
        for path in owner.raw.rglob("*"):
            if path.is_file():
                assert token.encode() not in path.read_bytes()
                assert b"upstream-secret-not-for-node" not in path.read_bytes()


def test_truncated_response_keeps_received_bytes_and_is_not_replayed(tmp_path):
    partial = b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
    with running_gateway(tmp_path, response_body=partial, truncated=True) as (owner, port, state, finished, _):
        token = execution_capability(owner.key, "interrupted-a1", MODEL)
        status, output = request(port, token, json.dumps({"model": MODEL}).encode())
        assert status == 200 and output == partial
        assert finished.wait(5)
        row = receipts(owner)[0]
        assert len(state["requests"]) == 1
        assert row["automatic_replay"] is False
        assert row["response_complete"] is False and row["response_terminal_seen"] is False
        assert row["error_type"] == "IncompleteRead"
        assert Path(row["response_body"]).read_bytes() == partial
        assert row["response_sha256"] == hashlib.sha256(partial).hexdigest()
        assert row["usage"]["observed_cost_usd"] is None


def test_missing_or_malformed_usage_does_not_turn_into_zero_cost():
    for details in (None, [], ["bad"], {"cached_tokens": -1}, {"cached_tokens": 101}):
        value = usage_values({"input_tokens": 100, "output_tokens": 2,
                              "input_tokens_details": details}, MODEL)
        assert value["input_tokens"] == 100 and value["output_tokens"] == 2
        assert value["observed_cost_usd"] is None and value["complete"] is False
    for value in (None, {}, {"input_tokens": 0, "output_tokens": 0},
                  {"input_tokens": 2**60, "output_tokens": 1}):
        assert usage_values(value, MODEL)["observed_cost_usd"] is None
    meter = ResponseMeter("text/event-stream", MODEL)
    data = ('data: {"type":[],"status":{}}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed",'
            '"usage":{"input_tokens":1,"output_tokens":1,"input_tokens_details":["bad"]}}}\n\n').encode()
    for byte in data:
        meter.feed(bytes([byte]))
    meter.finish()
    assert meter.terminal_seen and meter.usage["complete"] is False


def test_budget_and_storage_thresholds_stop_before_any_upstream_dispatch(tmp_path):
    with running_gateway(tmp_path) as (owner, port, state, finished, _):
        token = execution_capability(owner.key, "budget-a1", MODEL)
        body = json.dumps({"model": MODEL}).encode()
        state["spent"] = 15.0
        assert request(port, token, body)[0] == 402
        assert finished.wait(5)
        finished.clear()
        state["spent"] = 10.0
        owner.min_free_bytes = 2**100
        assert request(port, token, body)[0] == 507
        assert finished.wait(5)
        assert state["requests"] == []
        assert {r["gateway_refusal"] for r in receipts(owner)} == {"t3_budget_exhausted", "t3_storage_headroom"}
