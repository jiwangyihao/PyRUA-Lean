#!/usr/bin/env python3
"""Collect one explicit T3 wave without scheduling, model replay or source deletion.

Usage: t3_collect.py --plan collection-wave.json --state private-new-directory
The same plan and state resume interrupted read-only delivery. Verifier refusals
remain pending; restarting does not retry them. checkpoint.json is the durable
record of cursors, work and emitted events (stdout is only a notification stream).
Progress counts accepted ledger cases, never completed workers or planned runs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import ctypes
import errno
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path, PurePosixPath
import queue
import re
import selectors
import shlex
import stat
import struct
import subprocess
import sys
import uuid

try:
    from evaluation.harness2 import t3_postflight as postflight
except ModuleNotFoundError:  # Direct invocation beside the existing verifier.
    import t3_postflight as postflight


IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}\Z")
HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}\Z")
CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}\Z")
EVENTS = {"T3_EXECUTION_STARTED", "T3_EXECUTION_TERMINAL", "T3_ARCHIVE_READY",
          "T3_BATCH_BLOCKED", "T3_BATCH_COMPLETE"}
MAX_LINE = 8 * 1024 * 1024
TRANSFER_ATTEMPTS = 3
VERIFIER_TIMEOUT = 1800


def require(condition, code, detail="Collection contract refused"):
    postflight.require(condition, code, detail)


def absolute(value):
    require(isinstance(value, str) and value.startswith("/") and "\\" not in value
            and not any(ord(c) < 32 for c in value), "unsafe_path")
    path = PurePosixPath(value)
    require(str(path) == value and not any(p in {".", "..", ""} for p in value.split("/")[1:]), "unsafe_path")
    return Path(value)


def identity(value):
    require(isinstance(value, str) and IDENTITY.fullmatch(value), "invalid_identity")
    return value


def sha256(value):
    require(isinstance(value, str) and postflight.HASH.fullmatch(value), "invalid_sha256")
    return value


def private_write(path, raw):
    with postflight.directory_fd(path.parent) as parent:
        fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(parent)


def sync_directory(path):
    with postflight.directory_fd(path) as fd:
        os.fsync(fd)


@dataclass(frozen=True)
class Plan:
    value: dict
    sha256: str
    workers: dict
    attempts: dict
    specs: dict
    postflight_sha256: str


def _ssh_master(value, host=None, *, live=True):
    reference = value.get("ssh_master")
    if reference is None:
        return None
    require(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, "ssh_master_binding")
    raw = postflight.read_bytes(absolute(reference["path"]))
    require(postflight.sha(raw) == sha256(reference["sha256"]), "ssh_master_binding")
    binding = postflight.parse(raw, "SSH master binding")
    require(isinstance(binding, dict) and binding.get("schema") == "t3-ssh-master-binding-v1"
            and binding.get("host_key_checking") == "yes" and binding.get("agent_forwarding") is False,
            "ssh_master_binding")
    require(isinstance(binding.get("ssh_host"), str) and HOST.fullmatch(binding["ssh_host"])
            and isinstance(binding.get("node_hostname"), str) and binding["node_hostname"], "ssh_master_binding")
    require(host is None or binding["ssh_host"] == host, "ssh_master_host")
    path = absolute(binding.get("control_path"))
    expected = binding.get("socket_identity")
    fields = ("device", "inode", "uid", "ctime_ns")
    require(isinstance(expected, dict) and set(expected) == set(fields)
            and all(type(expected[key]) is int and expected[key] >= 0 for key in fields), "ssh_master_binding")
    if not live:
        return binding
    try:
        with postflight.directory_fd(path.parent) as parent:
            parent_info = os.fstat(parent)
            require(parent_info.st_uid == os.getuid() and parent_info.st_mode & 0o077 == 0,
                    "ssh_master_private_parent")
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
    except OSError as error:
        raise postflight.Pending("ssh_master_unavailable", type(error).__name__) from None
    require(stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0,
            "ssh_master_identity")
    require((info.st_dev, info.st_ino, info.st_uid, info.st_ctime_ns)
            == tuple(expected[key] for key in fields), "ssh_master_identity")
    return binding


def load_plan(path):
    raw = postflight.read_bytes(path)
    value = postflight.parse(raw, "collection plan")
    require(isinstance(value, dict) and value.get("schema") == "t3-collection-plan-v1", "collection_plan_schema")
    for name in ("study_root", "accepted", "gateway_root", "source_root", "controller_postflight",
                 "controller_python", "node_postflight", "node_receipts", "node_archives"):
        absolute(value.get(name))
    for name in ("study_root", "gateway_root", "source_root"):
        with postflight.directory_fd(value[name]):
            pass
    prefix = value.get("ssh_prefix")
    require(isinstance(prefix, list) and prefix and prefix[0] in {"ssh", "/usr/bin/ssh"}, "ssh_transport")
    options, index = {}, 1
    allowed = {"BatchMode", "StrictHostKeyChecking", "ForwardAgent", "ControlMaster", "ControlPath",
               "IPQoS", "Compression", "ConnectTimeout", "ConnectionAttempts", "ProxyUseFdpass", "ProxyCommand"}
    while index < len(prefix):
        flag = prefix[index]
        if flag in {"-T", "-x"}:
            index += 1
            continue
        require(flag == "-o" and index + 1 < len(prefix), "ssh_transport")
        option = prefix[index + 1]
        require(isinstance(option, str) and "=" in option and not any(ord(c) < 32 for c in option), "ssh_transport")
        key, item = option.split("=", 1)
        require(key in allowed and key not in options and item, "ssh_transport")
        options[key] = item
        index += 2
    require(options.get("BatchMode") == "yes" and options.get("StrictHostKeyChecking") == "yes"
            and options.get("ForwardAgent") == "no" and options.get("ControlMaster") == "no"
            and "-T" in prefix and "-x" in prefix, "ssh_transport")
    # ProxyCommand is operator-supplied transport, never derived from worker data.
    require(isinstance(value.get("workers"), list) and value["workers"], "workers_missing")
    workers, attempts, specs, logs, outputs = {}, {}, {}, set(), set()
    for worker in value["workers"]:
        require(isinstance(worker, dict), "worker_shape")
        worker_id = identity(worker.get("worker_id"))
        sha256(worker.get("plan_sha256"))
        require(worker_id not in workers and isinstance(worker.get("ssh_host"), str)
                and HOST.fullmatch(worker["ssh_host"]) and ".." not in worker["ssh_host"], "worker_binding")
        log = absolute(worker.get("event_log"))
        require(log not in logs, "duplicate_event_log")
        with postflight.directory_fd(log.parent):
            pass
        logs.add(log)
        require(isinstance(worker.get("attempts"), dict) and worker["attempts"], "attempts_missing")
        for execution, attempt in worker["attempts"].items():
            identity(execution)
            require(execution not in attempts and isinstance(attempt, dict), "duplicate_execution")
            identity(attempt.get("case_id"))
            source = absolute(attempt.get("node_out"))
            require(source not in outputs and source not in {Path(value["node_archives"]), Path(value["node_receipts"])}, "source_collision")
            require(not any(source.is_relative_to(Path(value[key])) or Path(value[key]).is_relative_to(source)
                            for key in ("node_archives", "node_receipts")), "source_collision")
            spec_raw = postflight.read_bytes(absolute(attempt.get("spec")))
            require(postflight.sha(spec_raw) == sha256(attempt.get("spec_sha256")), "spec_hash")
            spec = postflight.parse(spec_raw, "expected spec")
            require(spec.get("schema") == "t3-episode-spec-v1" and spec.get("execution_id") == execution
                    and spec.get("case", {}).get("case_id") == attempt["case_id"], "spec_identity")
            runtime = spec.get("runtime", {})
            absolute(runtime.get("host_python", runtime.get("python")))
            attempts[execution] = dict(attempt, worker_id=worker_id, execution_id=execution, spec_value=spec)
            specs[execution] = spec_raw
            outputs.add(source)
        workers[worker_id] = worker
    if options.get("ControlPath") == "none":
        require(value.get("ssh_master") is None, "ssh_master_binding")
    else:
        hosts = {worker["ssh_host"] for worker in workers.values()}
        require(len(hosts) == 1, "ssh_master_host")
        binding = _ssh_master(value, next(iter(hosts)), live=False)
        require(binding is not None, "ssh_master_binding")
        require(options.get("ControlPath") == binding["control_path"]
                and options.get("ProxyCommand") == "/bin/false"
                and options.get("ProxyUseFdpass") == "no", "ssh_transport")
    return Plan(value, postflight.sha(raw), workers, attempts, specs,
                postflight.sha(postflight.read_bytes(value["controller_postflight"])))


def accepted_cases(plan):
    try:
        with postflight.regular(plan.value["accepted"]) as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            rows = postflight.json_lines(stream.read(), "accepted ledger")
    except FileNotFoundError:
        return {}
    cases = {}
    for row in rows:
        require(isinstance(row, dict), "accepted_ledger_shape")
        case = identity(row.get("case", {}).get("case_id"))
        identity(row.get("execution_id"))
        require(case not in cases and row.get("status") == "valid"
                and type(row.get("environment_success")) is bool, "accepted_ledger_conflict")
        cases[case] = row
    return cases


class State:
    def __init__(self, root, plan):
        self.root, self.plan = absolute(str(Path(root).absolute())), plan
        protected = [Path(plan.value[key]) for key in ("accepted", "controller_postflight", "controller_python")]
        protected += [Path(w["event_log"]) for w in plan.workers.values()]
        protected += [Path(a["spec"]) for a in plan.attempts.values()]
        require(not any(p == self.root or p.is_relative_to(self.root) for p in protected), "state_input_collision")
        require(not any(self.root == Path(plan.value[key]) or self.root.is_relative_to(Path(plan.value[key]))
                        or Path(plan.value[key]).is_relative_to(self.root) for key in ("gateway_root", "source_root")), "state_input_collision")
        with postflight.directory_fd(self.root.parent):
            pass
        existed = self.root.exists()
        self.path = self.root / "checkpoint.json"
        require(not existed or self.path.exists(), "state_not_new_or_resumable")
        if not existed:
            self.root.mkdir(mode=0o700)
            sync_directory(self.root.parent)
        with postflight.directory_fd(self.root) as fd:
            info = os.fstat(fd)
            require(info.st_uid == os.getuid() and not info.st_mode & 0o077, "state_not_private")
            self.lock = os.open("lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if existed:
                self.value = postflight.parse(postflight.read_bytes(self.path), "collector checkpoint")
                require(self.value.get("schema") == "t3-collection-state-v1"
                        and self.value.get("plan_sha256") == plan.sha256
                        and self.value.get("postflight_sha256") == plan.postflight_sha256
                        and set(self.value.get("workers", {})) == set(plan.workers), "checkpoint_plan_binding")
            else:
                self.value = dict(schema="t3-collection-state-v1", plan_sha256=plan.sha256,
                                  postflight_sha256=plan.postflight_sha256, events=[], work={},
                                  workers={key: dict(offset=0, seen_size=0, seen_sha256=postflight.sha(b""),
                                      inode=None, events={}, executions={}, terminal=None, refused=False)
                                      for key in plan.workers})
                self.save()
            for name in ("specs", "artifacts"):
                (self.root / name).mkdir(mode=0o700, exist_ok=True)
                with postflight.directory_fd(self.root / name):
                    pass
            for execution, raw in plan.specs.items():
                target = self.spec_path(execution)
                if target.exists():
                    require(postflight.read_bytes(target) == raw, "checkpoint_spec_binding")
                else:
                    private_write(target, raw)
            for execution, work in self.value["work"].items():
                require(execution in plan.attempts and work.get("worker_id") == plan.attempts[execution]["worker_id"], "checkpoint_work_binding")
                if work["phase"] == "running":
                    work["phase"] = "queued"  # Only read-only transfer/postflight can resume.
            self.save()
        except BaseException:
            os.close(self.lock)
            raise

    def spec_path(self, execution):
        return self.root / "specs" / (execution + ".json")

    def save(self):
        temporary = self.root / ("checkpoint-" + uuid.uuid4().hex + ".tmp")
        private_write(temporary, postflight.encoded(self.value))
        os.replace(temporary, self.path)
        sync_directory(self.root)

    def emit(self, event, **fields):
        return self.emit_many([dict(event=event, **fields)])[0]

    def emit_many(self, events):
        rows = []
        for fields in events:
            row = dict(schema="t3-collection-event-v1", sequence=len(self.value["events"]) + 1,
                       plan_sha256=self.plan.sha256, model_replay_allowed=False, **fields)
            self.value["events"].append(row)
            rows.append(row)
        self.save()
        for row in rows:
            print(postflight.encoded(row).decode(), end="", flush=True)
        return rows

    def close(self):
        os.close(self.lock)


# Exact original bytes only. openat prevents ancestor or leaf symlinks from
# redirecting an allowlisted remote path. This program never imports study code.
FETCH = '''import os, stat, sys
path = sys.argv[1]
fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    parts = path.split("/")[1:]
    for part in parts[:-1]:
        new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        os.close(fd)
        fd = new
    source = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
finally:
    os.close(fd)
with os.fdopen(source, "rb") as stream:
    before = os.fstat(stream.fileno())
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("not regular")
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
    after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError("source changed")
'''


class Transport:
    def __init__(self, plan):
        self.plan = plan
        self.hosts = {w["ssh_host"] for w in plan.workers.values()}

    def remote_argv(self, host, argv):
        require(host in self.hosts, "host_not_allowed")
        _ssh_master(self.plan.value, host)
        return [*self.plan.value["ssh_prefix"], host, shlex.join(argv)]

    def command(self, argv, root, label, *, remote=None):
        command = self.remote_argv(remote, argv) if remote is not None else argv
        stdout, stderr = root / (label + ".stdout"), root / (label + ".stderr")
        # Private original diagnostics are retained, never copied into event logs.
        with stdout.open("xb") as output, stderr.open("xb") as errors:
            os.chmod(stdout, 0o600)
            os.chmod(stderr, 0o600)
            try:
                result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
                                        timeout=VERIFIER_TIMEOUT)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = None
            output.flush()
            errors.flush()
            os.fsync(output.fileno())
            os.fsync(errors.fileno())
        sync_directory(root)
        return code, stdout, stderr

    def fetch(self, host, source, destination, *, allowed, digest=None, size=None):
        require(source in allowed, "remote_path_not_allowed")
        for attempt in range(1, TRANSFER_ATTEMPTS + 1):
            label = destination.name + ".transfer-" + str(attempt)
            code, output, _ = self.command(["/usr/bin/python3", "-B", "-c", FETCH, source], destination.parent, label, remote=host)
            if code != 0:
                continue
            actual = postflight.hash_file(output)
            require(digest is None or actual["sha256"] == digest, "transfer_hash_mismatch", destination.name)
            require(size is None or actual["bytes"] == size, "transfer_size_mismatch", destination.name)
            os.rename(output, destination)
            sync_directory(destination.parent)
            return actual
        raise postflight.Pending("transport_exhausted", destination.name)


def response(code, path, stage):
    require(code is not None, "verifier_timeout", stage)
    raw = postflight.read_bytes(path)
    require(raw.strip(), "verifier_no_response", stage)
    value = postflight.parse(raw, stage + " response")
    require(isinstance(value, dict), "verifier_response_shape", stage)
    if code != 0 or value.get("status") == "unverified":
        reasons = value.get("pending_reasons", [])
        require(isinstance(reasons, list) and reasons, "verifier_process_failed", stage)
        # Preserve the verifier's exact reason privately; only safe reason codes
        # and a hash of its detail enter public collector notifications.
        raise postflight.Pending("postflight_refused", postflight.encoded(reasons).decode())
    return value


def matching_acceptance(plan, attempt, event):
    row = accepted_cases(plan).get(attempt["case_id"])
    if row is None or row["execution_id"] != attempt["execution_id"]:
        return None
    archive = row.get("evidence", {}).get("archive", {})
    require(archive.get("archive_sha256") == event["archive_sha256"]
            and archive.get("outcome_sha256") == event["outcome_sha256"]
            and archive.get("archive") == event["archive"] and archive.get("source") == attempt["node_out"], "same_execution_conflict")
    pointer = row.get("evidence", {}).get("controller_postflight", {})
    proof_raw = postflight.read_bytes(absolute(pointer.get("path")))
    require(postflight.sha(proof_raw) == pointer.get("sha256"), "accepted_receipt_hash")
    proof = postflight.parse(proof_raw, "accepted receipt")
    require(proof.get("execution_id") == attempt["execution_id"] and proof.get("case_id") == attempt["case_id"]
            and proof.get("expected_spec_sha256") == attempt["spec_sha256"]
            and proof.get("archive_receipt_sha256") == event["receipt_sha256"], "same_execution_conflict")
    return row


def archive_paths(plan, attempt, event):
    receipt, archive = absolute(event.get("receipt")), absolute(event.get("archive"))
    execution = attempt["execution_id"]
    require(receipt.parent == Path(plan.value["node_archives"])
            and re.fullmatch(re.escape(execution) + r"-[0-9]+\.receipt\.json", receipt.name), "archive_receipt_path")
    base = str(receipt)[:-len(".receipt.json")]
    require(str(archive) == base + ".tar.gpg", "archive_ciphertext_path")
    return {str(receipt), str(archive), base + ".tar.stderr.log", base + ".gpg.stderr.log",
            attempt["node_out"] + "/outcome.json", attempt["node_out"] + "/evidence.json"}


def collect_archive(plan, state, work, transport):
    execution = work["event"]["execution_id"]
    attempt, event = plan.attempts[execution], work["event"]
    host = plan.workers[attempt["worker_id"]]["ssh_host"]
    root = state.root / "artifacts" / (execution + "-" + uuid.uuid4().hex)
    root.mkdir(mode=0o700)
    sync_directory(root.parent)
    stage = "original-receipt"
    try:
        allowed = archive_paths(plan, attempt, event)
        receipt_path, outcome_path, evidence_path = root / "archive-receipt.json", root / "original-outcome.json", root / "evidence.json"
        files = {receipt_path.name: transport.fetch(host, event["receipt"], receipt_path, allowed=allowed, digest=event["receipt_sha256"])}
        receipt = postflight.parse(postflight.read_bytes(receipt_path), "archive receipt")
        require(isinstance(receipt, dict) and receipt.get("source") == attempt["node_out"]
                and receipt.get("archive") == event["archive"] and receipt.get("archive_sha256") == event["archive_sha256"]
                and receipt.get("execution_id") == execution and receipt.get("case_id") == attempt["case_id"], "archive_event_binding")
        stage = "original-outcome"
        files[outcome_path.name] = transport.fetch(host, attempt["node_out"] + "/outcome.json", outcome_path, allowed=allowed, digest=event["outcome_sha256"])
        outcome_raw = postflight.read_bytes(outcome_path)
        outcome = postflight.parse(outcome_raw, "original outcome")
        postflight.identity(outcome, attempt["spec_value"], "outcome", protocol=True, limits=True)
        require(outcome.get("schema") == "t3-episode-outcome-v1" and outcome.get("status") == work["terminal"]["status"]
                and outcome.get("candidate_status") == work["terminal"]["candidate_status"], "terminal_outcome_binding")
        require("observed_environment_success" in work["terminal"]
                and postflight.same(outcome.get("observed_environment_success"),
                                    work["terminal"]["observed_environment_success"]),
                "terminal_verdict_binding", "observed_environment_success")
        stage = "original-evidence"
        files[evidence_path.name] = transport.fetch(host, attempt["node_out"] + "/evidence.json", evidence_path, allowed=allowed,
                                                   digest=sha256(receipt.get("evidence_sha256")))
        evidence_raw = postflight.read_bytes(evidence_path)
        postflight.archive_binding(receipt, outcome, outcome_raw, evidence_raw)
        evidence = postflight.parse(evidence_raw, "original evidence")
        postflight.identity(evidence, attempt["spec_value"], "evidence", protocol=True)
        require(outcome.get("evidence", {}).get("manifest") == {"path": "evidence.json", "sha256": postflight.sha(evidence_raw)}, "manifest_binding")
        index = postflight.index_files(evidence)
        require(index.get("owned-processes.json", {}).get("sha256") == work["terminal"]["ownership_sha256"],
                "terminal_ownership_binding", "owned-processes.json")
        if matching_acceptance(plan, attempt, event) is not None:
            return dict(event="credited", execution_id=execution, case_id=attempt["case_id"], idempotent=True, credited=False,
                        artifact=str(root.relative_to(state.root)))
        if outcome.get("status") == "infrastructure_error" and outcome.get("candidate_status") is None:
            stage = "infrastructure-retention"
            ciphertext = root / "original.tar.gpg"
            files[ciphertext.name] = transport.fetch(host, event["archive"], ciphertext, allowed=allowed,
                                                     digest=receipt["archive_sha256"], size=receipt["archive_bytes"])
            base = event["receipt"][:-len(".receipt.json")]
            for suffix in (".tar.stderr.log", ".gpg.stderr.log"):
                files[suffix[1:]] = transport.fetch(host, base + suffix, root / suffix[1:], allowed=allowed)
            metadata = dict(schema="t3-collected-unscored-v1", execution_id=execution, case_id=attempt["case_id"],
                            node=host, original_receipt=event["receipt"], original_archive=event["archive"],
                            receipt_sha256=event["receipt_sha256"], archive_sha256=event["archive_sha256"],
                            outcome_sha256=event["outcome_sha256"], evidence_sha256=postflight.sha(evidence_raw),
                            status="unscored", scientific_credit_claimed=False, model_replay_allowed=False,
                            files=files, archive_fully_restored_on_controller=False, source_deleted=False)
            private_write(root / "retention.json", postflight.encoded(metadata))
            return dict(event="archived-unscored", execution_id=execution, case_id=attempt["case_id"],
                        artifact=str(root.relative_to(state.root)), scientific_credit_claimed=False)
        require(outcome.get("candidate_status") == "valid" and outcome.get("status") in {"unverified", "valid"}, "outcome_classification")
        prior = accepted_cases(plan).get(attempt["case_id"])
        require(prior is None or prior["execution_id"] == execution, "second_valid_attempt_refused")
        stage = "node-export"
        remote_export = str(Path(plan.value["node_receipts"]) / (execution + "-collect-" + uuid.uuid4().hex + ".json"))
        runtime = attempt["spec_value"]["runtime"]
        code, stdout, _ = transport.command([runtime.get("host_python", runtime.get("python")), "-B", plan.value["node_postflight"],
            "node-export", "--episode", attempt["node_out"], "--archive-receipt", event["receipt"], "--output", remote_export], root, "node-export", remote=host)
        exported = response(code, stdout, stage)
        require(exported.get("status") == "exported" and exported.get("execution_id") == execution
                and exported.get("output") == remote_export and exported.get("scientific_credit_claimed") is False
                and exported.get("archive_fully_restored_on_controller") is False, "node_export_response_binding")
        allowed.add(remote_export)
        export_path = root / "node-export.json"
        stage = "export-transfer"
        transport.fetch(host, remote_export, export_path, allowed=allowed, digest=sha256(exported.get("sha256")))
        stage = "controller-credit"
        require(postflight.sha(postflight.read_bytes(plan.value["controller_postflight"])) == plan.postflight_sha256, "postflight_source_changed")
        require(postflight.read_bytes(state.spec_path(execution)) == plan.specs[execution], "checkpoint_spec_binding")
        code, stdout, _ = transport.command([plan.value["controller_python"], "-B", plan.value["controller_postflight"],
            "controller-credit", "--spec", str(state.spec_path(execution)), "--node-export", str(export_path),
            "--archive-receipt", str(receipt_path), "--gateway-root", plan.value["gateway_root"],
            "--source-root", plan.value["source_root"], "--receipt", str(root / "postflight.json"),
            "--outcome", str(root / "accepted-outcome.json"), "--accepted", plan.value["accepted"]], root, "controller-credit")
        result = response(code, stdout, stage)
        require(result.get("status") == "valid" and result.get("execution_id") == execution
                and result.get("case_id") == attempt["case_id"], "credit_response_binding")
        require(matching_acceptance(plan, attempt, event) is not None, "credit_missing_from_ledger")
        return dict(event="credited", execution_id=execution, case_id=attempt["case_id"],
                    credited=result.get("credited") is True, idempotent=result.get("idempotent") is True,
                    artifact=str(root.relative_to(state.root)))
    except Exception as error:
        # A controller may have appended the ledger before its SSH/process reply
        # was lost. The ledger, not subprocess stdout, decides actual credit.
        if stage == "controller-credit":
            with contextlib.suppress(Exception):
                if matching_acceptance(plan, attempt, event) is not None:
                    return dict(event="credited", execution_id=execution, case_id=attempt["case_id"],
                                idempotent=True, credited=False, artifact=str(root.relative_to(state.root)))
        reason = dict(code=error.code, detail=error.detail) if isinstance(error, postflight.Pending) else dict(code=type(error).__name__, detail=str(error))
        reasons = [reason]
        if reason["code"] == "postflight_refused":
            with contextlib.suppress(Exception):
                reasons = postflight.parse(reason["detail"], "refusal")
        private_write(root / "pending.json", postflight.encoded(dict(stage=stage, pending_reasons=reasons, model_replay_allowed=False)))
        public = [dict(code=r["code"] if isinstance(r.get("code"), str) and CODE.fullmatch(r["code"]) else "verifier_refused",
                       detail_sha256=postflight.sha(postflight.encoded(r.get("detail")))) for r in reasons if isinstance(r, dict)]
        return dict(event="pending", execution_id=execution, case_id=attempt["case_id"], stage=stage,
                    pending_reasons=public, diagnostic=str((root / "pending.json").relative_to(state.root)))


class Watcher:
    """Inotify and completion wakeups, with timed rescans on resource exhaustion."""
    MASK = 0x00000002 | 0x00000004 | 0x00000008 | 0x00000040 | 0x00000080 | 0x00000100 | 0x00000200 | 0x00000400 | 0x00000800
    INVALID = 0x00000400 | 0x00000800 | 0x00002000 | 0x00008000
    RESCAN_SECONDS = 1.0
    RESOURCE_ERRORS = {errno.EMFILE, errno.ENFILE, errno.ENOSPC}

    def __init__(self, plan):
        require(sys.platform == "linux", "linux_inotify_required")
        libc = ctypes.CDLL(None, use_errno=True)
        libc.inotify_init1.argtypes, libc.inotify_init1.restype = [ctypes.c_int], ctypes.c_int
        libc.inotify_add_watch.argtypes, libc.inotify_add_watch.restype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int
        self.fd = self.read_pipe = self.write_pipe = -1
        self.selector = None
        self.resource_errno = None
        self.parents, self.names, self.directory_ids = {}, {}, {}
        try:
            self.fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
            if self.fd < 0:
                self.resource_errno = ctypes.get_errno()
                if self.resource_errno not in self.RESOURCE_ERRORS:
                    raise OSError(self.resource_errno, "inotify_init1")
            for worker_id, worker in plan.workers.items():
                path = Path(worker["event_log"])
                # Bind parent identities before scanning, including absent logs.
                with postflight.directory_fd(path.parent) as parent:
                    info = os.fstat(parent)
                    self.directory_ids[worker_id] = (path.parent, info.st_dev, info.st_ino)
                    if self.fd < 0:
                        continue
                    wd = libc.inotify_add_watch(self.fd, os.fsencode("/proc/self/fd/" + str(parent)), self.MASK)
                if wd < 0:
                    self.resource_errno = ctypes.get_errno()
                    if self.resource_errno not in self.RESOURCE_ERRORS:
                        raise OSError(self.resource_errno, "inotify_add_watch")
                    os.close(self.fd)
                    self.fd = -1
                    self.parents.clear()
                    self.names.clear()
                    continue
                self.parents.setdefault(wd, set()).add(worker_id)
                self.names[(wd, os.fsencode(path.name))] = worker_id
            self.read_pipe, self.write_pipe = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
            self.selector = selectors.DefaultSelector()
            if self.fd >= 0:
                self.selector.register(self.fd, selectors.EVENT_READ, "inotify")
            self.selector.register(self.read_pipe, selectors.EVENT_READ, "completion")
            self.mode = "inotify" if self.fd >= 0 else "timed-rescan"
        except BaseException:
            self.close()
            raise

    def wake(self):
        with contextlib.suppress(BlockingIOError):
            os.write(self.write_pipe, b"x")

    def wait(self):
        changed, invalid = set(), set()
        for key, _ in self.selector.select(self.RESCAN_SECONDS if self.fd < 0 else None):
            if key.data == "completion":
                while True:
                    try:
                        os.read(self.read_pipe, 65536)
                    except BlockingIOError:
                        break
                continue
            while True:
                try:
                    raw = os.read(self.fd, 65536)
                except BlockingIOError:
                    break
                offset = 0
                while offset < len(raw):
                    wd, mask, _, length = struct.unpack_from("iIII", raw, offset)
                    name = raw[offset + 16:offset + 16 + length].split(b"\0", 1)[0]
                    offset += 16 + length
                    if mask & 0x00004000:  # Queue overflow: rescan all pinned prefixes.
                        changed.update(worker for workers in self.parents.values() for worker in workers)
                    if mask & self.INVALID:
                        invalid.update(self.parents.get(wd, ()))
                    worker = self.names.get((wd, name))
                    if worker is not None:
                        changed.add(worker)
        if self.fd < 0:
            for worker, (path, device, inode) in self.directory_ids.items():
                try:
                    with postflight.directory_fd(path) as parent:
                        info = os.fstat(parent)
                        same_parent = (info.st_dev, info.st_ino) == (device, inode)
                except (OSError, postflight.Pending):
                    same_parent = False
                (changed if same_parent else invalid).add(worker)
        return changed, invalid

    def close(self):
        if self.selector is not None:
            self.selector.close()
        for fd in (self.fd, self.read_pipe, self.write_pipe):
            if fd >= 0:
                os.close(fd)


class Collector:
    def __init__(self, plan, state, *, concurrency=2, transport=None):
        require(type(concurrency) is int and 1 <= concurrency <= 8, "collection_concurrency")
        self.plan, self.state, self.concurrency = plan, state, concurrency
        self.transport = transport if transport is not None else Transport(plan)
        self.completed, self.running = queue.SimpleQueue(), {}

    def refuse(self, worker_id, code):
        worker = self.state.value["workers"][worker_id]
        if worker["refused"]:
            return
        worker["refused"] = True
        self.state.emit_many([
            dict(event="pending", worker_id=worker_id, pending_reasons=[dict(code=code)]),
            dict(event="worker-blocked", worker_id=worker_id, reason=code, terminal_event=False)])

    def consume(self, worker_id, event):
        expected, worker = self.plan.workers[worker_id], self.state.value["workers"][worker_id]
        require(isinstance(event, dict) and event.get("schema") == "t3-node-batch-event-v1"
                and event.get("worker_id") == worker_id and event.get("plan_sha256") == expected["plan_sha256"], "event_worker_binding")
        sequence = event.get("sequence")
        require(type(sequence) is int and sequence > 0 and type(event.get("unix_ns")) is int and event["unix_ns"] > 0, "event_sequence")
        digest = postflight.sha(postflight.encoded(event))
        previous = worker["events"].get(str(sequence))
        if previous is not None:
            require(previous == digest, "duplicate_event_conflict")
            return
        require(sequence == len(worker["events"]) + 1, "event_sequence_gap")
        require(worker["terminal"] is None, "event_after_worker_terminal")
        kind = event.get("event")
        require(kind in EVENTS, "event_kind")
        execution = event.get("execution_id")
        attempt = self.plan.attempts.get(execution) if isinstance(execution, str) else None
        if kind in {"T3_EXECUTION_STARTED", "T3_EXECUTION_TERMINAL", "T3_ARCHIVE_READY"}:
            require(attempt is not None and attempt["worker_id"] == worker_id and event.get("case_id") == attempt["case_id"], "event_execution_binding")
            record = worker["executions"].get(execution, {})
            if kind == "T3_EXECUTION_STARTED":
                require(not record and event.get("spec_sha256") == attempt["spec_sha256"]
                        and event.get("out") == attempt["node_out"], "event_start_binding")
                worker["executions"][execution] = dict(started=True)
            elif kind == "T3_EXECUTION_TERMINAL":
                require(record.get("started") is True and "terminal" not in record
                        and event.get("execution_position_released") is True
                        and event.get("scientific_acceptance_claimed") is False, "event_terminal_binding")
                sha256(event.get("outcome_sha256"))
                sha256(event.get("ownership_sha256"))
                candidate = event.get("candidate_status") == "valid"
                require((candidate and event.get("status") in {"valid", "unverified"}
                         and type(event.get("observed_environment_success")) is bool)
                        or (event.get("candidate_status") is None and event.get("status") == "infrastructure_error"), "event_terminal_classification")
                require(event.get("pending_controller_acceptance") is candidate, "event_terminal_binding")
                require("observed_environment_success" in event
                        and (event["observed_environment_success"] is None or type(event["observed_environment_success"]) is bool),
                        "event_terminal_binding")
                record["terminal"] = {key: event.get(key) for key in (
                    "status", "candidate_status", "outcome_sha256", "ownership_sha256", "observed_environment_success")}
            else:
                terminal = record.get("terminal")
                require(terminal is not None and not record.get("archive") and event.get("outcome_sha256") == terminal["outcome_sha256"]
                        and event.get("controller_restored") is False and event.get("scientific_acceptance_claimed") is False, "event_archive_binding")
                for key in ("receipt_sha256", "archive_sha256", "outcome_sha256"):
                    sha256(event.get(key))
                archive_paths(self.plan, attempt, event)
                record["archive"] = True
                self.state.value["work"][execution] = dict(phase="queued", worker_id=worker_id, event=event, terminal=terminal)
        else:
            require(event.get("scientific_acceptance_claimed") is False, "event_completion_binding")
            if kind == "T3_BATCH_BLOCKED":
                require(execution is None or (attempt is not None and attempt["worker_id"] == worker_id), "blocked_execution_binding")
                require(isinstance(event.get("reason"), str) and CODE.fullmatch(event["reason"]), "blocked_reason")
            self.bind_summary(worker_id, event)
            # Publication below may checkpoint before scan advances its cursor.
            # Persist the event identity first so re-reading that line is a no-op.
            worker["events"][str(sequence)] = digest
            worker["terminal"] = kind
            notifications = []
            if kind == "T3_BATCH_BLOCKED":
                notifications.append(dict(event="worker-blocked", worker_id=worker_id, execution_id=execution,
                                          reason=event["reason"], terminal_event=True,
                                          cleanup_failed=event.get("cleanup_failure") is not None))
            for key, record in worker["executions"].items():
                if not record.get("archive"):
                    code = "terminal_archive_missing" if "terminal" in record else "execution_terminal_missing"
                    notifications.append(dict(event="pending", worker_id=worker_id, execution_id=key,
                                              pending_reasons=[dict(code=code)]))
            self.state.emit_many(notifications)
        worker["events"][str(sequence)] = digest

    def bind_summary(self, worker_id, event):
        worker = self.state.value["workers"][worker_id]
        executions = worker["executions"]
        candidates = {key for key, row in executions.items() if row.get("terminal", {}).get("candidate_status") == "valid"}
        pending_archives = {key for key, row in executions.items() if "terminal" in row and not row.get("archive")}
        for field, expected in (("pending_controller_acceptance", candidates), ("pending_archives", pending_archives)):
            values = event.get(field)
            require(isinstance(values, list) and all(isinstance(v, str) for v in values)
                    and len(values) == len(set(values)) and set(values) == expected, "event_summary_binding")
        require(type(event.get("candidate_terminal_count")) is int and event["candidate_terminal_count"] == len(candidates)
                and type(event.get("archive_count")) is int and event["archive_count"] == sum(bool(r.get("archive")) for r in executions.values()), "event_summary_binding")
        entries = event.get("pending_entries")
        require(isinstance(entries, list), "event_summary_binding")
        seen = set()
        for entry in entries:
            case = entry.get("case_id")
            require(case not in seen and isinstance(entry.get("attempts"), list), "event_summary_binding")
            seen.add(case)
            listed = [item.get("execution_id") for item in entry["attempts"] if isinstance(item, dict)]
            allowed = {key for key, attempt in self.plan.attempts.items()
                       if attempt["worker_id"] == worker_id and attempt["case_id"] == case}
            require(len(listed) == len(entry["attempts"]) == len(set(listed))
                    and set(listed) == allowed, "event_summary_binding")
            for item in entry["attempts"]:
                attempt = self.plan.attempts.get(item.get("execution_id"))
                require(attempt is not None and attempt["worker_id"] == worker_id and attempt["case_id"] == case
                        and item.get("out") == attempt["node_out"] and item.get("phase") in {"planned", "claimed", "running", "terminal"}, "event_summary_binding")
        expected_cases = {a["case_id"] for a in self.plan.attempts.values() if a["worker_id"] == worker_id}
        require(seen == expected_cases - {self.plan.attempts[key]["case_id"] for key in candidates}, "event_summary_binding")
        if event["event"] == "T3_BATCH_COMPLETE":
            require(not pending_archives and not entries, "incomplete_worker_completion")

    def scan(self, worker_id):
        worker = self.state.value["workers"][worker_id]
        if worker["refused"]:
            return
        try:
            with postflight.regular(self.plan.workers[worker_id]["event_log"]) as stream:
                info = os.fstat(stream.fileno())
                inode = [info.st_dev, info.st_ino]
                require(worker["inode"] in (None, inode), "event_log_replaced")
                require(info.st_size >= worker["seen_size"], "event_log_truncated")
                # Pin *all* observed bytes, including an unfinished last line.
                digest, remaining = hashlib.sha256(), worker["seen_size"]
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    require(chunk, "event_log_truncated")
                    digest.update(chunk)
                    remaining -= len(chunk)
                require(digest.hexdigest() == worker["seen_sha256"], "event_log_rewritten")
                end = info.st_size
                remaining = end - worker["seen_size"]
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    require(chunk, "event_log_truncated")
                    digest.update(chunk)
                    remaining -= len(chunk)
                # Pin the snapshot before consume can durably publish terminal
                # notifications. Its old cursor can safely re-read duplicates.
                worker.update(inode=inode, seen_size=end, seen_sha256=digest.hexdigest())
                stream.seek(worker["offset"])
                while stream.tell() < end:
                    raw = stream.readline(min(MAX_LINE + 1, end - stream.tell()))
                    require(len(raw) <= MAX_LINE, "event_line_too_large")
                    if not raw.endswith(b"\n"):
                        break
                    if raw.lstrip().startswith(b"{"):
                        event = postflight.parse(raw, "console JSON")
                        kind, schema = event.get("event"), event.get("schema")
                        # Console wrappers may emit arbitrary JSON metadata.
                        # A known batch event name or any batch-schema claim
                        # crosses the typed boundary and must validate fully.
                        if ((isinstance(kind, str) and kind in EVENTS)
                                or (isinstance(schema, str) and schema.startswith("t3-node-batch-"))):
                            self.consume(worker_id, event)
                    worker["offset"] = stream.tell()
                if worker["terminal"] is not None:
                    require(worker["offset"] == end, "terminal_log_partial_line")
            self.state.save()
        except FileNotFoundError:
            if worker["inode"] is not None:
                self.refuse(worker_id, "event_log_missing")
        except Exception as error:
            code = error.code if isinstance(error, postflight.Pending) else "event_log_" + type(error).__name__
            self.refuse(worker_id, code)

    def progress(self):
        cases = accepted_cases(self.plan)
        wave = {a["case_id"] for a in self.plan.attempts.values()}
        return dict(accepted_cases=len(cases), wave_cases=len(wave), wave_accepted_cases=len(wave & cases.keys()),
                    wave_pending_cases=sorted(wave - cases.keys()))

    def finish(self):
        workers, work = self.state.value["workers"], self.state.value["work"]
        if not all(row["terminal"] is not None or row["refused"] for row in workers.values()):
            return None
        if any(row["phase"] in {"queued", "running"} for row in work.values()):
            return None
        progress = self.progress()
        blocked = sorted(key for key, row in workers.items() if row["refused"] or row["terminal"] == "T3_BATCH_BLOCKED")
        pending = sum(row.get("result", {}).get("event") == "pending" for row in work.values())
        pending += sum(row["refused"] for row in workers.values())
        pending += sum(not execution.get("archive") for row in workers.values() for execution in row["executions"].values())
        complete = not blocked and not pending and not progress["wave_pending_cases"]
        fields = dict(status="scientifically-complete" if complete else "blocked-or-pending", scope="listed-wave-only",
                      blocked_workers=blocked, pending_events=pending, scientific_complete=complete, **progress)
        previous = self.state.value.get("completion")
        if previous != fields:
            self.state.value["completion"] = fields
            self.state.emit("wave-complete", **fields)
        return 0 if complete else 2

    def run(self):
        # Registration precedes even the initial scan, avoiding scan/watch races.
        watcher = Watcher(self.plan)
        executor = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="t3-collection")
        try:
            self.state.value["watcher"] = dict(mode=watcher.mode, resource_errno=watcher.resource_errno,
                rescan_seconds=watcher.RESCAN_SECONDS if watcher.fd < 0 else None)
            self.state.save()
            if watcher.fd < 0:
                print(f"t3_collect: inotify resource errno {watcher.resource_errno}; "
                      f"rescanning pinned logs every {watcher.RESCAN_SECONDS:g}s", file=sys.stderr, flush=True)
            changed = set(self.plan.workers)
            while True:
                for worker_id in sorted(changed):
                    self.scan(worker_id)
                while not self.completed.empty():
                    execution, future = self.completed.get()
                    self.running.pop(execution)
                    try:
                        result = future.result()
                    except Exception as error:
                        # Even local setup failure settles this delivery as
                        # pending; it never licenses a model retry or loses the
                        # remaining already-known archive work.
                        result = dict(event="pending", execution_id=execution,
                                      case_id=self.plan.attempts[execution]["case_id"], stage="collection-setup",
                                      pending_reasons=[dict(code="collection_" + type(error).__name__)])
                    self.state.value["work"][execution].update(phase="settled", result=result)
                    self.state.emit(**result, **self.progress())
                for execution, work in self.state.value["work"].items():
                    if len(self.running) >= self.concurrency:
                        break
                    if work["phase"] != "queued":
                        continue
                    work["phase"] = "running"
                    self.state.save()
                    future = executor.submit(collect_archive, self.plan, self.state, work, self.transport)
                    self.running[execution] = future
                    def completed(future, execution=execution):
                        self.completed.put((execution, future))
                        watcher.wake()
                    future.add_done_callback(completed)
                result = self.finish()
                if result is not None:
                    return result
                changed, invalid = watcher.wait()
                for worker_id in invalid:
                    self.refuse(worker_id, "event_watch_invalidated")
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            watcher.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args(argv)
    os.umask(0o077)
    state = None
    try:
        plan = load_plan(args.plan)
        state = State(args.state, plan)
        return Collector(plan, state, concurrency=args.concurrency).run()
    except (Exception, KeyboardInterrupt) as error:
        code = error.code if isinstance(error, postflight.Pending) else "collector_" + type(error).__name__
        if state is not None:
            state.emit("pending", pending_reasons=[dict(code=code)])
        else:
            print(postflight.encoded(dict(schema="t3-collection-event-v1", event="pending",
                pending_reasons=[dict(code=code)], model_replay_allowed=False)).decode(), end="", flush=True)
        return 2
    finally:
        if state is not None:
            state.close()


if __name__ == "__main__":
    raise SystemExit(main())
