#!/usr/bin/env python3
"""Offline T3 acceptance; never launch a policy, replay a request, or remove evidence.

node-export --episode DIR --archive-receipt FILE --output FILE hashes every indexed
regular file without traversing symlinks, checks stopped PID/start-time ownership,
and exports essential original bytes in base64. Run it on the execution node.

controller-credit --spec FILE --node-export FILE --archive-receipt FILE
  --gateway-root DIR --source-root FROZEN_SOURCE --receipt FILE --outcome FILE
  --accepted FILE
uses the ORIGINAL archive receipt and gateway journal/raw directory, not a summary.
FROZEN_SOURCE is the trusted controller copy of the source used by the episode.
Optional --controller-archive FILE --keyring DIR decrypts and streams the complete
archive through hash verification, without extracting files or deleting evidence.
Without that pair, the receipt explicitly attests node verification, NOT controller
restoration. A pending result writes no outcome/credit; repair evidence delivery and
repeat postflight, never model execution. Unknown usage is reported, never imputed.
Output files are exclusive/immutable; ledger appends are serialized with flock.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tarfile
import types


REQUIRED = {
    "control/spec.json", "control/ready.json", "control/surface.json",
    "control/host-result.json", "control/policy-state.json", "prompt.txt",
    "launch.json", "trace.jsonl", "verdict.json", "worker.json", "relay.json",
    "model/model-requests.json",
    "owned-processes.json", "supervisor.json", "worker-launch.json",
    "robot/calls.jsonl", "robot/backend-calls.jsonl", "robot/harness-tool-calls.jsonl",
    "robot/systemic-errors.json",
}
HOSTS = {"robodojo_xpl_rgb": "xpolicylab_robodojo_rgb", "robotwin": "rpent_robotwin",
         "robocasa_composite": "rpent_robocasa"}
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
HASH = re.compile(r"[0-9a-f]{64}\Z")
IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")


class Pending(ValueError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def require(condition, code, detail):
    if not condition:
        raise Pending(code, detail)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def same(left, right):
    # JSON equality must not confuse true with 1 (including nested identities).
    return encoded(left) == encoded(right)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "duplicate_json_key", key)
        value[key] = item
    return value


def _constant(value):
    raise Pending("invalid_json", "Nonfinite constant: " + value)


def parse(raw, label):
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, UnicodeError) as error:
        if isinstance(error, Pending):
            raise
        raise Pending("invalid_json", label + ": " + str(error)) from error


def relative(name):
    require(isinstance(name, str) and name and "\\" not in name and "\0" not in name,
            "unsafe_path", str(name))
    path = PurePosixPath(name)
    require(not path.is_absolute() and all(part not in {"", ".", ".."} for part in name.split("/")),
            "unsafe_path", name)
    return path


@contextlib.contextmanager
def directory_fd(path):
    """openat each component: O_NOFOLLOW on the leaf alone is insufficient."""
    absolute = Path(os.path.abspath(path))
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in absolute.parts[1:]:
            new_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new_fd
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def regular(path):
    path = Path(path)
    with directory_fd(path.parent) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "not_regular", str(path))
        yield stream


def read_bytes(path):
    with regular(path) as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read()
        after = os.fstat(stream.fileno())
    require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns), "evidence_changed", str(path))
    return raw


def hash_stream(stream):
    digest, size = hashlib.sha256(), 0
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def hash_file(path):
    with regular(path) as stream:
        before = os.fstat(stream.fileno())
        result = hash_stream(stream)
        after = os.fstat(stream.fileno())
    require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns), "evidence_changed", str(path))
    return result


def blob(raw):
    return {"sha256": sha(raw), "bytes": len(raw), "base64": base64.b64encode(raw).decode("ascii")}


def unblob(value, label):
    require(isinstance(value, dict), "missing_raw_bytes", label)
    try:
        raw = base64.b64decode(value["base64"], validate=True)
    except (KeyError, ValueError, TypeError) as error:
        raise Pending("invalid_raw_encoding", label) from error
    require(value.get("sha256") == sha(raw) and type(value.get("bytes")) is int
            and value["bytes"] == len(raw), "raw_hash_mismatch", label)
    return raw


def index_files(manifest):
    require(isinstance(manifest.get("files"), list), "missing_index", "evidence.json files")
    index = {}
    for item in manifest["files"]:
        require(isinstance(item, dict), "invalid_index", "Non-object entry")
        name = str(relative(item.get("path")))
        require(name not in index and name not in {"evidence.json", "outcome.json"},
                "duplicate_index", name)
        require(isinstance(item.get("sha256"), str) and HASH.fullmatch(item["sha256"])
                and type(item.get("bytes")) is int and item["bytes"] >= 0, "invalid_index", name)
        index[name] = {"sha256": item["sha256"], "bytes": item["bytes"]}
    return index


def essential_names(index):
    # Include ALL indexed JSON/JSONL, not just summaries selected by the exporter.
    return {name for name in index if name.endswith((".json", ".jsonl"))} | (REQUIRED & index.keys())


def ownership(documents, *, live=False):
    worker, owned = documents["worker.json"], documents["owned-processes.json"]
    require(same(worker.get("ownership"), dict(admission_closed=True, drained=True,
                servers_stopped=True, simulator_stopped=True)), "ownership_unsettled", "worker ownership")
    require(owned.get("remaining") == [] and isinstance(owned.get("observed"), list)
            and owned["observed"], "ownership_unsettled", "Missing stopped descendant identities")
    seen = set()
    for item in owned["observed"]:
        pid, ticks = item.get("pid"), item.get("start_ticks")
        require(type(pid) is int and pid > 0 and type(ticks) is int and ticks >= 0 and pid not in seen,
                "invalid_ownership", "PID/start-time identity")
        seen.add(pid)
        if live:
            try:
                text = Path(f"/proc/{pid}/stat").read_text()
            except (FileNotFoundError, ProcessLookupError):
                continue
            tail = text[text.rfind(")") + 2:].split()
            require(int(tail[19]) != ticks or tail[0] == "Z", "owner_still_running", str(pid))
    require(worker.get("runtime", {}).get("pid") in seen, "invalid_ownership", "Worker PID was not observed")


def archive_binding(receipt, outcome, outcome_raw, evidence_raw):
    require(receipt.get("schema") == "t3-encrypted-attempt-archive-v1", "archive_schema", "Original receipt required")
    require(receipt.get("execution_id") == outcome.get("execution_id")
            and receipt.get("case_id") == outcome.get("case", {}).get("case_id"), "archive_identity", "case/execution")
    require(receipt.get("outcome_sha256") == sha(outcome_raw)
            and receipt.get("evidence_sha256") == sha(evidence_raw), "archive_source_hash", "outcome/evidence")
    require(receipt.get("source_deleted") is False and receipt.get("scientific_credit_claimed") is False,
            "archive_contract", "Archive is not retained and uncredited")
    require(isinstance(receipt.get("archive_sha256"), str) and HASH.fullmatch(receipt["archive_sha256"])
            and type(receipt.get("archive_bytes")) is int and receipt["archive_bytes"] > 0
            and isinstance(receipt.get("archiver_sha256"), str) and HASH.fullmatch(receipt["archiver_sha256"])
            and isinstance(receipt.get("recipient_fingerprint"), str)
            and re.fullmatch(r"[0-9A-F]{40,64}", receipt["recipient_fingerprint"]),
            "archive_contract", "Missing ciphertext/encryption/source provenance")


def node_export(episode, archive_receipt):
    root = Path(os.path.abspath(episode))
    outcome_raw, evidence_raw = read_bytes(root / "outcome.json"), read_bytes(root / "evidence.json")
    outcome, manifest = parse(outcome_raw, "outcome"), parse(evidence_raw, "evidence")
    receipt_raw = read_bytes(archive_receipt)
    receipt = parse(receipt_raw, "archive receipt")
    archive_binding(receipt, outcome, outcome_raw, evidence_raw)
    require(receipt.get("source") == str(root), "archive_source", str(root))
    require(receipt.get("node") == os.uname().nodename, "wrong_export_node", str(receipt.get("node")))
    require(manifest.get("schema") == "t3-local-evidence-v1"
            and same(manifest.get("case"), outcome.get("case"))
            and manifest.get("execution_id") == outcome.get("execution_id")
            and manifest.get("protocol_sha256") == outcome.get("protocol_sha256"),
            "manifest_identity", "case/execution/protocol")
    require(outcome.get("evidence", {}).get("manifest") ==
            {"path": "evidence.json", "sha256": sha(evidence_raw)}, "manifest_binding", "outcome manifest")
    index = index_files(manifest)
    require(REQUIRED <= index.keys() and manifest.get("missing") == [], "missing_evidence",
            ", ".join(sorted(REQUIRED - index.keys())) or str(manifest.get("missing")))
    documents = {name: parse(read_bytes(root / name), name) for name in ("worker.json", "owned-processes.json")}
    require(documents["worker.json"].get("runtime", {}).get("host") == os.uname().nodename,
            "wrong_export_node", "worker host")
    ownership(documents, live=True)
    names, raw_files = essential_names(index), {"outcome.json": blob(outcome_raw), "evidence.json": blob(evidence_raw)}
    for name, expected in index.items():
        if name in names:
            raw = read_bytes(root / name)
            actual = {"sha256": sha(raw), "bytes": len(raw)}
            raw_files[name] = blob(raw)
        else:
            actual = hash_file(root / name)
        require(actual == expected, "source_hash_mismatch", name)
    ciphertext = hash_file(receipt["archive"])
    require(ciphertext == {"sha256": receipt["archive_sha256"], "bytes": receipt["archive_bytes"]},
            "ciphertext_hash_mismatch", receipt["archive"])
    require(read_bytes(root / "outcome.json") == outcome_raw and read_bytes(root / "evidence.json") == evidence_raw,
            "evidence_changed", "Terminal documents changed during export")
    ownership(documents, live=True)
    source = dict(schema="t3-source-verification-v1", execution_id=outcome["execution_id"],
                  case_id=outcome["case"]["case_id"], node=os.uname().nodename, source=str(root),
                  evidence_sha256=sha(evidence_raw), outcome_sha256=sha(outcome_raw),
                  archive_receipt_sha256=sha(receipt_raw), ciphertext=ciphertext,
                  verified_files=len(index), verified_plaintext_bytes=sum(v["bytes"] for v in index.values()),
                  indexed_regular_files_verified=True, source_symlinks_followed=False,
                  stopped_ownership_verified=True, archive_fully_restored_on_controller=False)
    return dict(schema="t3-node-export-v1", execution_id=outcome["execution_id"],
                case_id=outcome["case"]["case_id"], files=raw_files,
                archive_receipt=blob(receipt_raw), source_verification=blob(encoded(source)))


def frozen_module(root, name):
    path = Path(root) / "evaluation" / "harness2" / (name + ".py")
    raw = read_bytes(path)
    module = types.ModuleType("_t3_postflight_frozen_" + name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module, sha(raw)


def identity(document, spec, label, *, protocol=False, limits=False):
    require(same(document.get("case"), spec["case"]) and document.get("execution_id") == spec["execution_id"],
            "case_identity", label)
    if protocol:
        require(document.get("protocol_sha256") == spec["protocol_sha256"], "protocol_identity", label)
    if limits:
        require(same(document.get("limits"), spec["limits"]), "budget_identity", label)


def json_lines(raw, label):
    require(not raw or raw.endswith(b"\n"), "incomplete_jsonl", label)
    result = []
    for number, line in enumerate(raw.splitlines(), 1):
        require(bool(line.strip()), "invalid_jsonl", f"{label}:{number}")
        value = parse(line, f"{label}:{number}")
        require(isinstance(value, dict), "invalid_jsonl", f"{label}:{number}")
        result.append(value)
    return result


def verify_verdict(spec, docs, raw_files, index, source):
    verdict, worker = docs["verdict.json"], docs["worker.json"]
    identity(verdict, spec, "verdict")
    success = verdict.get("success")
    raw = verdict.get("raw")
    field = "eval_success" if spec["case"]["benchmark"] == "robotwin" else "success"
    require(verdict.get("schema") == "t3-backend-verdict-v1" and verdict.get("source") == "backend-final-verdict"
            and type(success) is bool and isinstance(raw, dict) and type(raw.get(field)) is bool
            and raw[field] is success and worker.get("observed_environment_success") is success,
            "backend_verdict", "An uncoerced backend boolean must agree with the worker")
    if spec["case"]["benchmark"] != "robodojo_xpl_rgb":
        require(worker.get("score") is None and verdict.get("score") is None,
                "unexpected_score", "Only Dojo has an official score")
        return
    require(not raw.get("abandoned"), "dojo_abandoned", "No benchmark verdict")
    case = spec["case"]
    for key, expected in (("task_name", case["task"]), ("eval_seed", case["evaluation_seed"]), ("layout", case["seed"])):
        require(same(raw.get(key), expected), "dojo_verdict_identity", key)
    require(case.get("layout_id") == case["seed"], "dojo_layout_identity", "layout_id/seed")
    for name in ("score.json", "dojo-selection.json", "robot/host.json"):
        require(name in docs, "missing_evidence", name)
    score, selection, host = (docs[name] for name in ("score.json", "dojo-selection.json", "robot/host.json"))
    identity(score, spec, "score")
    require(score.get("schema") == "t3-official-score-v1" and score.get("scale") == "normalized_0_to_1"
            and worker.get("official_score_evidence") == "score.json", "dojo_score_contract", "official score")
    run_id = host.get("run_id")
    require(isinstance(run_id, str) and run_id and "/" not in run_id
            and run_id == selection.get("run_id") == score.get("run_id")
            and raw.get("trial_id") == case["task"] + "-" + run_id, "dojo_run_identity", "run/trial")
    require(host.get("bench") == str(PurePosixPath(source) / "robot/bench")
            and same(host.get("eval_seed"), case["evaluation_seed"]) and same(host.get("layout"), case["seed"])
            and selection.get("task_name") == case["task"] and selection.get("policy_name") == "PyRUA_Lean"
            and same(selection.get("eval_seed"), case["evaluation_seed"])
            and selection.get("config_name") == spec["runtime"]["cell"].get("suite"),
            "dojo_host_identity", "host/selection")
    source_ref = score.get("source", {})
    name = str(relative(source_ref.get("path")))
    require(name in raw_files and name in index and source_ref.get("sha256") == index[name]["sha256"],
            "dojo_source_hash", name)
    path = PurePosixPath(name)
    require(path.is_relative_to("robot/bench") and path.name == "_result.json" and path.parent.name == run_id
            and selection.get("save_dir") == str(PurePosixPath(source) / path.parent), "dojo_score_path", name)
    result = docs[name]
    details = result.get("details")
    require(isinstance(details, dict) and len(details) == 1, "dojo_score_detail", "Exactly one official layout required")
    detail = next(iter(details.values()))
    require(isinstance(detail, dict) and type(detail.get("layout_id")) is int and detail["layout_id"] == case["seed"]
            and detail.get("success") is success and same(detail, score.get("detail")), "dojo_score_detail", "layout/success")
    number = detail.get("score")
    require(type(number) in (int, float) and math.isfinite(number) and 0 <= number <= 1
            and number == score.get("score") == worker.get("score"), "dojo_score_value", "Official per-layout score")


def response_evidence(raw, model, path, allow_partial):
    """Strictly inspect the wire, including contradictory terminal SSE documents."""
    sse = raw.lstrip().startswith((b"event:", b"data:", b":"))
    documents, pending = [], []
    if sse:
        for line in raw.splitlines():
            if not line:
                if pending:
                    documents.append(parse(b"\n".join(pending), "SSE event"))
                    pending = []
            elif line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                pending.append(line[5:].lstrip())
        if pending and not allow_partial:
            documents.append(parse(b"\n".join(pending), "SSE terminal event"))
    elif raw:
        try:
            documents.append(parse(raw, "response body"))
        except Pending:
            if not allow_partial:
                raise
    terminals, ids = [], set()
    for value in documents:
        require(isinstance(value, dict), "invalid_response", "Non-object provider event")
        response = value.get("response", value)
        require(isinstance(response, dict), "invalid_response", "Non-object response")
        if "model" in response:
            require(response["model"] == model, "wrong_response_model", str(response["model"]))
        if isinstance(response.get("id"), str):
            ids.add(response["id"])
        terminal = value.get("type") in {"response.completed", "response.incomplete", "response.failed"}
        terminal |= response.get("status") in {"completed", "incomplete", "failed"}
        compact = path == "/v1/responses/compact" and response.get("object") == "response.compaction"
        if terminal or compact:
            require(value.get("type") != "response.failed" and response.get("status") != "failed",
                    "provider_failure", "Provider terminal failure is not a policy verdict")
            terminals.append(response)
    require(len(ids) <= 1 and len(terminals) <= 1, "contradictory_response", "Duplicate terminal or response identity")
    if not allow_partial:
        require(len(terminals) == 1, "missing_response_terminal", path)
    response = terminals[0] if terminals else None
    if response is not None:
        # The official compaction object has no required model field. Its model
        # is bound by the authenticated dispatch and exact request bytes instead.
        compact_identity = (path == "/v1/responses/compact"
                            and response.get("object") == "response.compaction" and "model" not in response)
        require((response.get("model") == model or compact_identity)
                and isinstance(response.get("id"), str) and response["id"],
                "response_identity", "Missing provider model/id")
    return response, "text/event-stream" if sse else "application/json"


def usage_totals(usages):
    missing = sum(not row["complete"] for row in usages)
    result = {key: sum(row[key] for row in usages) if usages and all(row[key] is not None for row in usages) else None
              for key in TOKEN_FIELDS + ("observed_cost_usd",)}
    return dict(result, complete=bool(usages) and missing == 0, missing_attempts=missing,
                dispatched_requests=len(usages))


def gateway_join(root, spec, relay, worker, host, normalizer, gateway):
    root = Path(root)
    execution, model = spec["execution_id"], spec["case"]["model"]
    require(IDENTITY.fullmatch(execution), "execution_path", execution)
    # Other executions may append while this snapshot is read. Hash only the exact
    # selected original journal lines; an unfinished line remains pending.
    with regular(root / "requests.jsonl") as stream:
        journal_raw = stream.read(os.fstat(stream.fileno()).st_size)
    journal = json_lines(journal_raw, "gateway journal")
    groups, selected_lines = defaultdict(list), []
    for value, raw_line in zip(journal, journal_raw.splitlines(keepends=True)):
        if value.get("execution_id") == execution:
            rid = value.get("request_id")
            require(isinstance(rid, str) and IDENTITY.fullmatch(rid), "gateway_request_identity", str(rid))
            groups[rid].append(value)
            selected_lines.append(raw_line)
    directory = root / "raw" / execution
    with directory_fd(directory) as fd:
        entries = set(os.listdir(fd))
    require(entries == set(groups) and groups, "gateway_journal_multiplicity", "Raw directories and journal identities differ")
    attempts = defaultdict(list)
    request_numbers = set()
    for row in relay.get("records", []):
        number = row.get("request")
        require(type(number) is int and number > 0 and number not in request_numbers,
                "relay_request_multiplicity", str(number))
        request_numbers.add(number)
        require(row.get("path") in {"/v1/responses", "/v1/responses/compact"}
                and row.get("model") == model and row.get("method") == "POST", "relay_request_identity", str(row.get("request")))
        require(isinstance(row.get("attempts"), list) and row["attempts"]
                and row.get("upstream_attempts") == len(row["attempts"]), "relay_attempt_multiplicity", str(row.get("request")))
        seen = set()
        for attempt in row["attempts"]:
            number = attempt.get("attempt")
            require(type(number) is int and number > 0 and number not in seen
                    and attempt.get("request") == row.get("request"), "relay_attempt_identity", str(number))
            seen.add(number)
            deadline = normalizer.policy_deadline_exchange(row, worker, host)
            response_hash = attempt.get("response_sha256")
            if response_hash is None and deadline and attempt.get("response_bytes", 0) == 0:
                response_hash = sha(b"")
            require(isinstance(response_hash, str) and HASH.fullmatch(response_hash), "missing_relay_response_hash", str(number))
            attempts[(row["path"], row.get("request_sha256"), response_hash)].append((row, attempt, deadline))
    receipts, usages, usage_pending, matched = [], [], [], Counter()
    response_ids = set()
    for rid in sorted(groups):
        events = groups[rid]
        require([event.get("event") for event in events] ==
                ["request_started", "upstream_dispatching", "request_finished"],
                "gateway_attempt_multiplicity", rid + ": missing/duplicate/unfinished journal phases")
        start, dispatch, finish = events
        raw_receipt = read_bytes(directory / rid / "receipt.json")
        receipt = parse(raw_receipt, rid + "/receipt")
        require(same(finish, receipt), "gateway_receipt_journal_mismatch", rid)
        for event in events:
            require(event.get("schema") == "t3-model-request-v1" and event.get("execution_id") == execution
                    and event.get("request_id") == rid and event.get("model") == model,
                    "gateway_identity", rid)
            for key in ("path", "started_unix", "request_body", "response_body"):
                require(same(event.get(key), receipt.get(key)), "gateway_journal_contradiction", rid + ": " + key)
        require(start.get("upstream_sent") is False and dispatch.get("upstream_sent") is True
                and receipt.get("upstream_sent") is True and receipt.get("automatic_replay") is False
                and receipt.get("request_complete") is True and not receipt.get("evidence_error_type")
                and not receipt.get("gateway_refusal"), "gateway_dispatch_evidence", rid)
        raw_request = read_bytes(directory / rid / "request.body")
        require(sha(raw_request) == receipt.get("request_sha256") == dispatch.get("request_sha256")
                and len(raw_request) == receipt.get("request_bytes") == dispatch.get("request_bytes"),
                "gateway_request_hash", rid)
        request = parse(raw_request, rid + "/request")
        require(isinstance(request, dict) and request.get("model") == model, "wrong_request_model", rid)
        try:
            raw_response = read_bytes(directory / rid / "response.body")
        except FileNotFoundError:
            require(receipt.get("response_bytes") == 0 and receipt.get("response_sha256") == sha(b""),
                    "missing_gateway_response", rid)
            raw_response = b""
        require(sha(raw_response) == receipt.get("response_sha256") and len(raw_response) == receipt.get("response_bytes"),
                "gateway_response_hash", rid)
        key = receipt["path"], sha(raw_request), sha(raw_response)
        candidates = attempts.get(key, [])
        # Equal bytes may legitimately occur more than once. Preserve multiplicity,
        # but never guess which contradictory status/timeout attempt they represent.
        signatures = {(item[1].get("status"), item[2]) for item in candidates}
        require(candidates and len(signatures) == 1 and matched[key] < len(candidates),
                "gateway_relay_join", rid + ": hashes or attempt multiplicity differ")
        row, attempt, deadline = candidates[matched[key]]
        matched[key] += 1
        require(attempt.get("upstream_may_have_started") is True
                and (attempt.get("status") == receipt.get("upstream_http_status") or deadline and attempt.get("status") is None)
                and row.get("request_bytes") == len(raw_request)
                and attempt.get("response_bytes", 0) == len(raw_response), "gateway_relay_contradiction", rid)
        if not deadline:
            require(receipt.get("response_complete") is True and not receipt.get("error_type")
                    and attempt.get("upstream_complete") is True and row.get("delivery") == "complete"
                    and type(receipt.get("upstream_http_status")) is int and 200 <= receipt["upstream_http_status"] < 300,
                    "delivery_unverified", rid + ": recover evidence only; do not replay the model")
        else:
            require(receipt.get("upstream_http_status") is None or
                    type(receipt.get("upstream_http_status")) is int and 200 <= receipt["upstream_http_status"] < 300,
                    "deadline_transport_failure", rid)
        response, content_type = response_evidence(raw_response, model, receipt["path"], deadline)
        meter = gateway.ResponseMeter(content_type, model)
        meter.feed(raw_response)
        if receipt.get("response_complete") is True:
            meter.finish()
        for key_name, expected in (("usage", meter.usage), ("response_id", meter.response_id),
                                   ("reported_model", meter.reported_model), ("response_terminal_seen", meter.terminal_seen)):
            require(same(receipt.get(key_name), expected), "gateway_wire_contradiction", rid + ": " + key_name)
        if response is not None:
            require(response["id"] not in response_ids, "duplicate_provider_response", response["id"])
            response_ids.add(response["id"])
        usage = gateway.usage_values(response.get("usage") if response else None, model)
        # Some gateway versions mark cache-known usage complete without reasoning.
        # Preserve those raw receipts, but do not silently call partial usage known.
        usage["complete"] = all(type(usage.get(key)) is int and usage[key] >= 0 for key in TOKEN_FIELDS)
        if not usage["complete"]:
            usage["observed_cost_usd"] = None
            usage_pending.append({"request_id": rid, "reason": "provider_usage_missing_or_partial"})
        usages.append(usage)
        if attempt.get("usage_status") == "reported" and response is not None:
            local_usage = attempt.get("usage") or {}
            provider_usage = response.get("usage")
            provider_usage = provider_usage if isinstance(provider_usage, dict) else {}
            require(isinstance(local_usage, dict), "relay_usage_contradiction", rid + ": malformed usage")
            for field in ("input_tokens", "output_tokens"):
                require(local_usage.get(field) == provider_usage.get(field), "relay_usage_contradiction", rid + ": " + field)
            for field, container, nested in (("cached_input_tokens", "input_tokens_details", "cached_tokens"),
                                             ("reasoning_output_tokens", "output_tokens_details", "reasoning_tokens")):
                value = local_usage.get(field)
                if value is None:
                    value = (local_usage.get(container) or {}).get(nested)
                require(value == (provider_usage.get(container) or {}).get(nested),
                        "relay_usage_contradiction", rid + ": " + field)
        receipts.append(dict(request_id=rid, path=receipt["path"], receipt_sha256=sha(raw_receipt),
                             request_sha256=sha(raw_request), response_sha256=sha(raw_response),
                             response_id=response.get("id") if response else None,
                             model_binding="provider-reported" if response and response.get("model") else "authenticated-request-only",
                             policy_deadline_exchange=deadline, usage=usage))
    require(matched == Counter({key: len(value) for key, value in attempts.items()}),
            "missing_gateway_attempt", "Every relay attempt must join exactly once")
    generation_attempts = sum(attempt.get("generation_budget_charged") is True
                              for values in attempts.values() for _, attempt, _ in values)
    require(generation_attempts == relay.get("generations"), "generation_multiplicity", "Relay budget count differs from attempts")
    return dict(requests=receipts, journal_sha256=sha(b"".join(selected_lines)),
                journal_lines=len(selected_lines), usage=usage_totals(usages), usage_pending_reasons=usage_pending,
                compaction_requests=sum(row["path"] == "/v1/responses/compact" for row in receipts))


def restore_archive(ciphertext, keyring, receipt, index, raw_files):
    require(hash_file(ciphertext) == {"sha256": receipt["archive_sha256"], "bytes": receipt["archive_bytes"]},
            "controller_ciphertext_hash", str(ciphertext))
    expected = dict(index, **{name: {"sha256": sha(raw_files[name]), "bytes": len(raw_files[name])}
                             for name in ("evidence.json", "outcome.json")})
    observed = {}
    with regular(ciphertext) as encrypted:
        process = subprocess.Popen(["gpg", "--homedir", str(keyring), "--batch", "--no-auto-key-retrieve", "--decrypt"],
                                   stdin=encrypted, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|gz") as archive:
                for member in archive:
                    name = member.name[2:] if member.name.startswith("./") else member.name
                    if name == "." and member.isdir():
                        continue
                    relative(name.rstrip("/") if member.isdir() else name)
                    if member.isdir() or member.issym():
                        continue  # Source links are retained but NEVER traversed.
                    require(member.isfile() and name in expected and name not in observed,
                            "controller_archive_member", name)
                    require(member.size == expected[name]["bytes"], "controller_archive_size", name)
                    with archive.extractfile(member) as stream:
                        observed[name] = hash_stream(stream)
                    require(observed[name] == expected[name], "controller_archive_hash", name)
            # Drain the encryption stream so gpg can validate its final integrity packet.
            while process.stdout.read(1024 * 1024):
                pass
            require(process.wait() == 0, "controller_decryption", "gpg integrity/exit failure")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
                process.wait()
    require(observed.keys() == expected.keys(), "controller_archive_missing", str(sorted(expected.keys() - observed.keys())))
    return dict(archive_sha256=receipt["archive_sha256"], verified_files=len(observed),
                verified_plaintext_bytes=sum(row["bytes"] for row in observed.values()))


def verify_controller(spec_path, export_path, archive_receipt, gateway_root, source_root,
                      *, controller_archive=None, keyring=None):
    expected_raw, export_raw, receipt_raw = (read_bytes(path) for path in (spec_path, export_path, archive_receipt))
    spec, exported, archive = (parse(raw, label) for raw, label in
                              ((expected_raw, "expected spec"), (export_raw, "node export"), (receipt_raw, "archive receipt")))
    normalizer, normalizer_sha = frozen_module(source_root, "t3_episode")
    gateway, gateway_sha = frozen_module(source_root, "t3_gateway")
    normalizer.validate_spec(spec)
    require(exported.get("schema") == "t3-node-export-v1" and exported.get("execution_id") == spec["execution_id"]
            and exported.get("case_id") == spec["case"]["case_id"], "export_identity", "case/execution")
    require(unblob(exported.get("archive_receipt"), "archive receipt") == receipt_raw,
            "archive_receipt_mismatch", "Original receipt bytes differ")
    source_raw = unblob(exported.get("source_verification"), "source verification")
    source = parse(source_raw, "source verification")
    require(isinstance(exported.get("files"), dict), "missing_evidence", "Exported raw files")
    raw_files = {str(relative(name)): unblob(value, name) for name, value in exported["files"].items()}
    require({"outcome.json", "evidence.json"} <= raw_files.keys(), "missing_evidence", "outcome/evidence")
    original, manifest = (parse(raw_files[name], name) for name in ("outcome.json", "evidence.json"))
    archive_binding(archive, original, raw_files["outcome.json"], raw_files["evidence.json"])
    identity(original, spec, "outcome", protocol=True, limits=True)
    identity(manifest, spec, "manifest", protocol=True)
    require(manifest.get("schema") == "t3-local-evidence-v1" and manifest.get("missing") == []
            and manifest.get("gateway_pending") is True, "manifest_contract", "Incomplete or changed manifest")
    index = index_files(manifest)
    require(REQUIRED <= index.keys(), "missing_evidence", ", ".join(sorted(REQUIRED - index.keys())))
    require(essential_names(index) | {"outcome.json", "evidence.json"} == raw_files.keys(),
            "export_file_set", "Missing or unindexed essential raw bytes")
    for name, raw in raw_files.items():
        if name in index:
            require(index[name] == {"sha256": sha(raw), "bytes": len(raw)}, "raw_index_hash", name)
    require(source.get("schema") == "t3-source-verification-v1"
            and source.get("execution_id") == spec["execution_id"] and source.get("case_id") == spec["case"]["case_id"]
            and source.get("source") == archive.get("source") and source.get("node") == archive.get("node")
            and source.get("outcome_sha256") == archive["outcome_sha256"]
            and source.get("evidence_sha256") == archive["evidence_sha256"]
            and source.get("archive_receipt_sha256") == sha(receipt_raw)
            and same(source.get("ciphertext"), {"sha256": archive["archive_sha256"], "bytes": archive["archive_bytes"]})
            and source.get("verified_files") == len(index)
            and source.get("verified_plaintext_bytes") == sum(v["bytes"] for v in index.values())
            and source.get("indexed_regular_files_verified") is True and source.get("source_symlinks_followed") is False
            and source.get("stopped_ownership_verified") is True
            and source.get("archive_fully_restored_on_controller") is False, "source_receipt", "Node verification receipt differs")
    docs = {name: parse(raw, name) for name, raw in raw_files.items() if name.endswith(".json")}
    for name, raw in raw_files.items():
        if name.endswith(".jsonl"):
            json_lines(raw, name)
    require(same(docs["control/spec.json"], normalizer.public_spec(spec)), "spec_identity", "Frozen public spec differs")
    worker, host, relay = docs["worker.json"], docs["control/host-result.json"], docs["relay.json"]
    require(isinstance(docs["model/model-requests.json"], list) and isinstance(relay.get("records"), list)
            and same(docs["model/model-requests.json"], relay["records"]),
            "model_request_records_mismatch", "model/model-requests.json must exactly match relay.json records")
    identity(worker, spec, "worker", protocol=True, limits=True)
    require(worker.get("spec_sha256") == sha(raw_files["control/spec.json"]), "spec_hash", "worker frozen bytes")
    supervisor = docs["supervisor.json"]
    host_name = HOSTS[spec["case"]["benchmark"]]
    host_sha = hash_file(Path(source_root) / "src/pyrualean/hosts" / (host_name + ".py"))["sha256"]
    surface_sha = hash_file(Path(source_root) / "evaluation/harness2/t3_surfaces.py")["sha256"]
    runtime = worker.get("runtime", {})
    require(supervisor.get("execution_id") == spec["execution_id"] and supervisor.get("no_replay") is True
            and worker.get("no_replay") is True and supervisor.get("source_sha256") == normalizer_sha
            and supervisor.get("surface_source_sha256") == surface_sha
            and runtime.get("host_module") == "pyrualean.hosts." + host_name
            and runtime.get("host_file_sha256") == host_sha and same(runtime.get("sdk"), spec["runtime"]["sdk"])
            and runtime.get("adapter") == spec["runtime"]["robot"] and runtime.get("host") == source["node"],
            "runtime_source_identity", "Frozen normalizer/surface/host/SDK differs")
    ownership(docs)
    require(same(docs["control/policy-state.json"], host.get("policy")), "policy_evidence", "Host/policy-state mismatch")
    ready, surface, launch = (docs[name] for name in ("control/ready.json", "control/surface.json", "launch.json"))
    surface_digest = sha(normalizer.canonical(surface.get("surface_manifest")).encode())
    require(surface.get("surface_digest") == ready.get("surface_digest") == worker.get("surface_digest") == surface_digest
            and same(ready.get("surface_manifest"), surface.get("surface_manifest")), "surface_identity", "Manifest/digest")
    # The frozen producer writes this flag for PTC only. Direct mode remains
    # no-VLA through validate_spec's explicit boot contract and the bound worker.
    direct = spec["case"]["variant"] == "native"
    no_vla_ready = (("vla_enabled" not in ready or ready["vla_enabled"] is False)
                    if direct else ready.get("vla_enabled") is False)
    require(no_vla_ready, "vla_mode", "Ready contradicts the frozen no-VLA execution mode")
    require(ready.get("episode_id") == spec["execution_id"]
            and ready.get("mode") == host.get("mode") == ("direct" if direct else "ptc")
            and ready.get("schema") == "pyrualean-dsh-ready-v2"
            and ready.get("max_turns") == spec["limits"]["max_turns"]
            and ready.get("max_executions") == spec["limits"]["max_executions"]
            and ready.get("absolute_deadline_ms") == ready.get("deadline_ms") == worker.get("policy_deadline_ms")
            and launch.get("execution_id") == spec["execution_id"] and launch.get("model") == spec["case"]["model"]
            and launch.get("variant") == spec["case"]["variant"] and launch.get("reasoning") == "high"
            and same(launch.get("limits"), spec["limits"]), "launch_identity", "Ready/launch route, limits or deadline")
    require(docs["worker-launch.json"].get("execution_id") == spec["execution_id"], "launch_identity", "Worker launch")
    require(docs["robot/systemic-errors.json"] == [], "systemic_backend_errors", "Backend recorded infrastructure failure")
    verify_verdict(spec, docs, raw_files, index, source["source"])
    lengths = []
    for entry in json_lines(raw_files["trace.jsonl"], "trace"):
        require(entry.get("episode") == spec["execution_id"], "trace_identity", "Wrong episode")
        if entry.get("event") == "tools/execute-start" and entry.get("nested") is False and entry.get("name") in {"python", "run_code"}:
            code = entry.get("arguments", {}).get("code")
            if isinstance(code, str):
                lengths.append(len(code))
    evidence = dict(manifest={"path": "evidence.json", "sha256": sha(raw_files["evidence.json"])},
                    local_complete=True, gateway_pending=True,
                    gateway_join=dict(execution_id=spec["execution_id"], relay_path="relay.json", relay_sha256=sha(raw_files["relay.json"])))
    require(type(original.get("wall_s")) in (int, float) and math.isfinite(original["wall_s"]) and original["wall_s"] >= 0,
            "invalid_wall_time", "outcome wall_s")
    recomputed = normalizer.normalize(spec, worker, host, relay, [], evidence, original["wall_s"], lengths)
    require(same(original, recomputed), "normalizer_mismatch", "Original outcome does not match frozen normalization")
    require(recomputed.get("candidate_status") == "valid", "candidate_unverified", "; ".join(recomputed.get("errors", [])))
    joined = gateway_join(gateway_root, spec, relay, worker, host, normalizer, gateway)
    require((controller_archive is None) == (keyring is None), "restoration_arguments", "Ciphertext and keyring must be supplied together")
    restored = restore_archive(controller_archive, keyring, archive, index, raw_files) if controller_archive is not None else None
    evidence = dict(evidence, gateway_pending=False, archive=archive)
    outcome = normalizer.normalize(spec, worker, host, relay, [], evidence, original["wall_s"], lengths)
    require(outcome["status"] == "valid", "candidate_unverified", str(outcome["errors"]))
    outcome["usage"] = joined["usage"]
    receipt = dict(schema="t3-postflight-verification-v2", case_id=spec["case"]["case_id"], execution_id=spec["execution_id"],
                   protocol_sha256=spec["protocol_sha256"], expected_spec_sha256=sha(expected_raw), node_export_sha256=sha(export_raw),
                   archive=archive, archive_receipt_sha256=sha(receipt_raw), source_verification_sha256=sha(source_raw),
                   normalizer_sha256=normalizer_sha, gateway_parser_sha256=gateway_sha,
                   surface_source_sha256=surface_sha, host_source_sha256=host_sha,
                   verification_level="controller-full-archive-restoration" if restored else "node-full-index-and-controller-essential-bytes",
                   node_full_file_hash_verification=True, archive_fully_restored_on_controller=restored is not None,
                   controller_restoration=restored, verified_files=len(index),
                   verified_plaintext_bytes=sum(v["bytes"] for v in index.values()), gateway=joined,
                   observed_environment_success=outcome["environment_success"], observed_score=outcome["score"],
                   normalized_outcome_sha256=sha(encoded(outcome)), pending_reasons=[],
                   model_calls_for_verification=0, model_replay_allowed=False, source_deleted=False)
    return outcome, receipt


def immutable_json(path, value):
    path, raw = Path(path), encoded(value)
    with directory_fd(path.parent) as parent:
        try:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        except FileExistsError:
            require(read_bytes(path) == raw, "immutable_output_conflict", str(path))
            return sha(raw)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(parent)
    return sha(raw)


def credit(outcome, receipt, *, accepted, receipt_path, outcome_path):
    """Hold the ledger lock across duplicate checks, immutable publication and append."""
    require(outcome.get("status") == "valid" and type(outcome.get("environment_success")) is bool
            and receipt.get("pending_reasons") == [] and receipt.get("normalized_outcome_sha256") == sha(encoded(outcome)),
            "not_verified", "Only a completely checked normalized outcome can be credited")
    targets = [Path(os.path.abspath(path)) for path in (accepted, receipt_path, outcome_path)]
    require(len(set(targets)) == 3, "output_path_collision", "Ledger, receipt and outcome must be distinct")
    ledger, receipt_path, outcome_path = targets
    with directory_fd(ledger.parent) as parent:
        fd = os.open(ledger.name, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        with os.fdopen(fd, "r+b") as stream:
            require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "not_regular", str(ledger))
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            existing, cases = json_lines(stream.read(), "accepted ledger"), set()
            found = None
            for row in existing:
                case_id = row.get("case", {}).get("case_id")
                require(isinstance(case_id, str) and case_id not in cases, "duplicate_ledger_case", str(case_id))
                cases.add(case_id)
                if case_id == outcome["case"]["case_id"]:
                    found = row
            if found is not None:
                require(found.get("execution_id") == outcome["execution_id"], "second_valid_attempt_refused", outcome["case"]["case_id"])
                for key in ("case", "protocol_sha256", "limits", "status", "environment_success", "score", "metrics"):
                    require(same(found.get(key), outcome.get(key)), "same_execution_conflict", key)
                old_archive = found.get("evidence", {}).get("archive", {})
                for key in ("archive_sha256", "outcome_sha256", "evidence_sha256"):
                    require(old_archive.get(key) == receipt["archive"][key], "same_execution_conflict", key)
                for key in TOKEN_FIELDS + ("observed_cost_usd",):
                    require(same(found.get("usage", {}).get(key), outcome["usage"].get(key)), "same_execution_conflict", key)
                return dict(status="valid", credited=False, idempotent=True, execution_id=outcome["execution_id"],
                            case_id=outcome["case"]["case_id"], controller_postflight=found.get("evidence", {}).get("controller_postflight"))
            receipt_hash = immutable_json(receipt_path, receipt)
            final = dict(outcome, evidence=dict(outcome["evidence"], controller_postflight={"path": str(receipt_path), "sha256": receipt_hash}))
            immutable_json(outcome_path, final)
            stream.write(encoded(final))
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(parent)
    return dict(status="valid", credited=True, idempotent=False, execution_id=outcome["execution_id"],
                case_id=outcome["case"]["case_id"], controller_postflight=final["evidence"]["controller_postflight"],
                verification_level=receipt["verification_level"], usage=outcome["usage"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    node = commands.add_parser("node-export", help="Verify stopped node source and export essential original bytes")
    for flag in ("episode", "archive-receipt", "output"):
        node.add_argument("--" + flag, type=Path, required=True)
    controller = commands.add_parser("controller-credit", help="Verify original controller evidence and credit exactly once")
    for flag in ("spec", "node-export", "archive-receipt", "gateway-root", "source-root", "receipt", "outcome", "accepted"):
        controller.add_argument("--" + flag, type=Path, required=True)
    controller.add_argument("--controller-archive", type=Path)
    controller.add_argument("--keyring", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "node-export":
            require(not Path(os.path.abspath(args.output)).is_relative_to(Path(os.path.abspath(args.episode))),
                    "export_inside_source", "Export must not mutate the archived episode")
            exported = node_export(args.episode, args.archive_receipt)
            digest = immutable_json(args.output, exported)
            result = dict(status="exported", execution_id=exported["execution_id"], output=str(args.output), sha256=digest,
                          archive_fully_restored_on_controller=False, scientific_credit_claimed=False)
        else:
            outcome, receipt = verify_controller(args.spec, args.node_export, args.archive_receipt,
                args.gateway_root, args.source_root, controller_archive=args.controller_archive, keyring=args.keyring)
            result = credit(outcome, receipt, accepted=args.accepted, receipt_path=args.receipt, outcome_path=args.outcome)
        print(encoded(result).decode(), end="")
        return 0
    except (Pending, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, tarfile.TarError) as error:
        reason = dict(code=error.code, detail=error.detail) if isinstance(error, Pending) else dict(code=type(error).__name__, detail=str(error))
        print(encoded(dict(status="unverified", pending_reasons=[reason], model_replay_allowed=False,
                           model_calls_for_verification=0, scientific_credit_claimed=False)).decode(), end="")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
