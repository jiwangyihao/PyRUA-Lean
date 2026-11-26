"""Isolated collector contracts, using real postflight and encrypted tiny fixtures.

The local transport executes the same fixed read-only/node-export commands on a
fixture node represented by tmp_path. It never substitutes scientific judgment,
launches a model/simulator, or touches any live study directory.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import errno
import json
import os
from pathlib import Path
import shlex
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest

from evaluation.harness2 import t3_collect as collect, t3_episode, t3_postflight as postflight
from evaluation.harness2.test_t3_postflight import EpisodeFixture, SOURCE, encryption


SSH = ["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ForwardAgent=no", "-o", "ControlMaster=no", "-o", "ControlPath=none"]


def put(path, value):
    path.write_bytes(postflight.encoded(value))


class LocalTransport(collect.Transport):
    """Run real transport/export/verifier commands against the isolated node."""
    def __init__(self, plan):
        super().__init__(plan)
        self.calls = []

    def remote_argv(self, host, argv):
        collect.require(host in self.hosts, "host_not_allowed")
        return argv

    def command(self, argv, root, label, *, remote=None):
        self.calls.append(label)
        return super().command(argv, root, label, remote=remote)


class Wave:
    def __init__(self, root, encryption, *, infrastructure=False, execution="execution-1"):
        root.mkdir()
        self.root = root
        self.episode = EpisodeFixture(root / "node", encryption, execution=execution)
        self.execution = self.episode.spec["execution_id"]
        self.case = self.episode.spec["case"]["case_id"]
        # Only the fixture interpreter changes, not the verifier or normalizer.
        self.episode.spec["runtime"].update(python=sys.executable, host_python=sys.executable)
        self.episode.docs["control/spec.json"] = t3_episode.public_spec(self.episode.spec)
        self.episode.docs["worker.json"]["spec_sha256"] = postflight.sha(postflight.encoded(self.episode.docs["control/spec.json"]))
        if infrastructure:
            self.episode.docs["worker.json"]["errors"] = ["Isolated transport failure"]
        self.episode.materialize(export=False)
        self.worker_id = "isolated-worker"
        self.log = root / "events.jsonl"
        self.receipts = root / "receipts"
        self.receipts.mkdir()
        self.plan_path = root / "collection.json"
        self.state_path = root / "state"
        self.value = dict(schema="t3-collection-plan-v1", study_root=str(root), accepted=str(self.episode.ledger),
                          gateway_root=str(self.episode.gateway), source_root=str(SOURCE),
                          controller_postflight=str(Path(postflight.__file__).resolve()), controller_python=sys.executable,
                          ssh_prefix=SSH, node_postflight=str(Path(postflight.__file__).resolve()),
                          node_receipts=str(self.receipts), node_archives=str(self.episode.archive_path.parent),
                          workers=[dict(worker_id=self.worker_id, plan_sha256="a" * 64, event_log=str(self.log),
                                        ssh_host="isolated-node", attempts={self.execution: dict(case_id=self.case,
                                            spec=str(self.episode.spec_path), spec_sha256=postflight.sha(self.episode.spec_path.read_bytes()),
                                            node_out=str(self.episode.episode))})])
        put(self.plan_path, self.value)
        self.plan = collect.load_plan(self.plan_path)

    def event(self, kind, sequence, **fields):
        return dict(schema="t3-node-batch-event-v1", event=kind, worker_id=self.worker_id,
                    plan_sha256="a" * 64, sequence=sequence, unix_ns=sequence, **fields)

    def rows(self, *, blocked=False):
        attempt = self.value["workers"][0]["attempts"][self.execution]
        outcome = json.loads((self.episode.episode / "outcome.json").read_bytes())
        receipt = json.loads(self.episode.archive_receipt.read_bytes())
        candidate = outcome["candidate_status"] == "valid"
        common = dict(case_id=self.case, execution_id=self.execution)
        started = self.event("T3_EXECUTION_STARTED", 1, **common, spec_sha256=attempt["spec_sha256"],
                             out=attempt["node_out"], pid=2147483647,
                             process=dict(pid=2147483647, start_ticks=1, boot_id="isolated"), argv=[])
        terminal = self.event("T3_EXECUTION_TERMINAL", 2, **common, pid=2147483647,
                              process=started["process"], exit_code=0, exit_code_observed=True,
                              outcome_sha256=receipt["outcome_sha256"], status=outcome["status"],
                              candidate_status=outcome["candidate_status"],
                              observed_environment_success=outcome["observed_environment_success"],
                              pending_controller_acceptance=candidate, execution_position_released=True,
                              ownership_sha256=postflight.sha((self.episode.episode / "owned-processes.json").read_bytes()),
                              scientific_acceptance_claimed=False)
        archive = self.event("T3_ARCHIVE_READY", 3, **common, pid=2147483647, exit_code=0, exit_code_observed=True,
                             receipt=str(self.episode.archive_receipt), receipt_sha256=postflight.sha(self.episode.archive_receipt.read_bytes()),
                             archive=receipt["archive"], archive_sha256=receipt["archive_sha256"],
                             outcome_sha256=receipt["outcome_sha256"], controller_restored=False, scientific_acceptance_claimed=False)
        pending_entries = [] if candidate else [dict(case_id=self.case, attempts=[dict(
            execution_id=self.execution, out=attempt["node_out"], phase="terminal")])]
        ending = self.event("T3_BATCH_BLOCKED" if blocked or not candidate else "T3_BATCH_COMPLETE", 4,
                            pending_entries=pending_entries, pending_controller_acceptance=[self.execution] if candidate else [],
                            candidate_terminal_count=int(candidate), archive_count=1, pending_archives=[],
                            scientific_acceptance_claimed=False)
        if ending["event"] == "T3_BATCH_BLOCKED":
            ending.update(reason="authorized_attempts_exhausted", execution_id=self.execution, cleanup_failure=None)
        return [started, terminal, archive, ending]

    def append(self, *rows):
        with self.log.open("ab") as stream:
            for row in rows:
                stream.write(postflight.encoded(row))
            stream.flush()
            os.fsync(stream.fileno())

    def open(self, *, transport=None):
        state = collect.State(self.state_path, self.plan)
        delivery = transport or LocalTransport(self.plan)
        return state, collect.Collector(self.plan, state, transport=delivery)


@pytest.fixture
def wave_factory(tmp_path, encryption):
    def make(name="wave", **kwargs):
        return Wave(tmp_path / name, encryption, **kwargs)
    return make


@pytest.fixture
def wave(wave_factory):
    return wave_factory()


def run(wave, *, transport=None):
    state, collector = wave.open(transport=transport)
    try:
        return collector.run(), copy.deepcopy(state.value), collector.transport
    finally:
        state.close()


def reasons(state):
    return [reason["code"] for event in state["events"] if event["event"] == "pending"
            for reason in event["pending_reasons"]]


def test_real_credit_duplicate_events_and_restart(wave):
    rows = wave.rows()
    wave.append(*rows[:3], *rows[:3], rows[3], rows[3])
    code, state, transport = run(wave)
    assert code == 0
    assert len(collect.accepted_cases(wave.plan)) == 1
    assert transport.calls.count("node-export") == transport.calls.count("controller-credit") == 1
    assert [r["event"] for r in state["events"]] == ["credited", "wave-complete"]
    completion = state["completion"]
    assert completion["scope"] == "listed-wave-only"
    assert completion["accepted_cases"] == completion["wave_accepted_cases"] == completion["wave_cases"] == 1
    assert completion["scientific_complete"] is True
    ledger = wave.episode.ledger.read_bytes()
    code, resumed, delivery = run(wave)
    assert code == 0 and delivery.calls == []
    assert resumed["events"] == state["events"]
    assert wave.episode.ledger.read_bytes() == ledger


@pytest.mark.parametrize("field,value,reason", [
    ("worker_id", "other-worker", "event_worker_binding"),
    ("plan_sha256", "b" * 64, "event_worker_binding"),
    ("schema", "t3-node-batch-event-v2", "event_worker_binding"),
    ("sequence", 2, "event_sequence_gap"),
    ("sequence", True, "event_sequence"),
    ("execution_id", "other-execution", "event_execution_binding"),
    ("case_id", "other-case", "event_execution_binding"),
    ("spec_sha256", "b" * 64, "event_start_binding"),
    ("out", "/unlisted/source", "event_start_binding"),
])
def test_exact_worker_attempt_and_sequence_bindings(wave, field, value, reason):
    row = wave.rows()[0]
    row[field] = value
    wave.append(row)
    code, state, transport = run(wave)
    assert code == 2 and transport.calls == []
    assert reason in reasons(state)
    assert not wave.episode.ledger.exists()
    assert state["completion"]["scientific_complete"] is False


def test_conflicting_duplicate_is_not_a_second_event(wave):
    started = wave.rows()[0]
    changed = dict(started, unix_ns=99)
    wave.append(started, changed)
    code, state, _ = run(wave)
    assert code == 2 and "duplicate_event_conflict" in reasons(state)


@pytest.mark.parametrize("field,value,reason", [
    ("receipt", "/unlisted/execution-1-123.receipt.json", "archive_receipt_path"),
    ("archive", "/unlisted/execution-1-123.tar.gpg", "archive_ciphertext_path"),
    ("outcome_sha256", "0" * 64, "event_archive_binding"),
    ("controller_restored", True, "event_archive_binding"),
])
def test_archive_event_exact_path_and_terminal_bindings(wave, field, value, reason):
    rows = wave.rows()
    rows[2][field] = value
    wave.append(*rows)
    code, state, transport = run(wave)
    assert code == 2 and reason in reasons(state) and transport.calls == []
    assert not wave.episode.ledger.exists()


def test_event_receipt_hash_checked_on_original_bytes(wave):
    rows = wave.rows()
    rows[2]["receipt_sha256"] = "0" * 64
    wave.append(*rows)
    code, state, transport = run(wave)
    assert code == 2 and "transfer_hash_mismatch" in reasons(state)
    assert "node-export" not in transport.calls
    assert not wave.episode.ledger.exists()
    assert list(wave.state_path.glob("artifacts/*/archive-receipt.json.transfer-1.stdout"))


def test_partial_line_resumes_from_durable_cursor(wave):
    rows = wave.rows()
    terminal = postflight.encoded(rows[1])
    wave.append(rows[0])
    with wave.log.open("ab") as stream:
        stream.write(terminal[:37])
    state, collector = wave.open()
    collector.scan(wave.worker_id)
    cursor = copy.deepcopy(state.value["workers"][wave.worker_id])
    assert cursor["offset"] == len(postflight.encoded(rows[0]))
    assert cursor["seen_size"] == cursor["offset"] + 37
    assert set(cursor["events"]) == {"1"}
    state.close()
    with wave.log.open("ab") as stream:
        stream.write(terminal[37:])
    wave.append(*rows[2:])
    code, state, transport = run(wave)
    assert code == 0 and transport.calls.count("controller-credit") == 1
    assert state["workers"][wave.worker_id]["offset"] == wave.log.stat().st_size


@pytest.mark.parametrize("change,reason", [("truncate", "event_log_truncated"),
                                           ("rewrite", "event_log_rewritten"),
                                           ("replace", "event_log_replaced")])
def test_changed_observed_logs_are_refused_on_restart(wave, change, reason):
    wave.append(wave.rows()[0])
    state, collector = wave.open()
    collector.scan(wave.worker_id)
    state.close()
    if change == "truncate":
        wave.log.write_bytes(b"")
    elif change == "rewrite":
        raw = wave.log.read_bytes()
        wave.log.write_bytes(raw.replace(b'"unix_ns":1', b'"unix_ns":2'))
    else:
        other = wave.root / "replacement"
        other.write_bytes(wave.log.read_bytes())
        os.replace(other, wave.log)
    code, state, transport = run(wave)
    assert code == 2 and reason in reasons(state) and transport.calls == []


def test_partial_bytes_are_pinned_even_before_first_newline(wave):
    wave.log.write_bytes(b'{"schema":"t3-')
    state, collector = wave.open()
    collector.scan(wave.worker_id)
    state.close()
    wave.log.write_bytes(b'{"schema":"t4-')
    code, state, _ = run(wave)
    assert code == 2 and "event_log_rewritten" in reasons(state)


def test_plan_bytes_bind_restart_not_just_decoded_json(wave):
    state, _ = wave.open()
    state.close()
    wave.plan_path.write_bytes(wave.plan_path.read_bytes() + b"\n")
    changed = collect.load_plan(wave.plan_path)
    with pytest.raises(postflight.Pending, match="checkpoint_plan_binding"):
        collect.State(wave.state_path, changed)


def test_unrelated_existing_state_directory_is_not_claimed(wave):
    wave.state_path.mkdir(mode=0o700)
    (wave.state_path / "unrelated").write_text("preserve")
    with pytest.raises(postflight.Pending, match="state_not_new_or_resumable"):
        wave.open()
    assert (wave.state_path / "unrelated").read_text() == "preserve"


def test_running_delivery_restarts_but_does_not_duplicate_committed_credit(wave):
    wave.append(*wave.rows())
    state, collector = wave.open()
    collector.scan(wave.worker_id)
    work = state.value["work"][wave.execution]
    work["phase"] = "running"
    state.save()
    result = collect.collect_archive(wave.plan, state, work, collector.transport)
    assert result["event"] == "credited" and result["credited"] is True
    # Simulate the durable ledger append succeeding immediately before a crash,
    # without fabricating acceptance or marking the in-flight work as settled.
    original = wave.episode.ledger.read_bytes()
    state.close()
    code, resumed, transport = run(wave)
    assert code == 0
    assert transport.calls == ["archive-receipt.json.transfer-1", "original-outcome.json.transfer-1", "evidence.json.transfer-1"]
    assert "node-export" not in transport.calls and "controller-credit" not in transport.calls
    assert resumed["work"][wave.execution]["result"]["idempotent"] is True
    assert wave.episode.ledger.read_bytes() == original


def test_queued_work_survives_collector_restart(wave):
    wave.append(*wave.rows())
    state, collector = wave.open()
    collector.scan(wave.worker_id)
    assert state.value["work"][wave.execution]["phase"] == "queued"
    state.close()
    code, state, transport = run(wave)
    assert code == 0 and transport.calls.count("controller-credit") == 1


def test_blocked_worker_settles_known_archives_without_scientific_completion(wave):
    wave.append(*wave.rows(blocked=True))
    code, state, transport = run(wave)
    assert code == 2 and transport.calls.count("controller-credit") == 1
    assert state["completion"]["wave_accepted_cases"] == 1
    assert state["completion"]["scientific_complete"] is False
    assert state["completion"]["blocked_workers"] == [wave.worker_id]
    assert any(row["event"] == "worker-blocked" and row["terminal_event"] is True for row in state["events"])


def test_blocked_without_terminal_archive_reports_pending(wave):
    started = wave.rows()[0]
    blocked = wave.event("T3_BATCH_BLOCKED", 2, execution_id=wave.execution, reason="unknown_launch_ownership",
                         cleanup_failure="unobservable", pending_entries=[dict(case_id=wave.case, attempts=[dict(
                             execution_id=wave.execution, out=started["out"], phase="running")])],
                         pending_controller_acceptance=[], candidate_terminal_count=0, archive_count=0,
                         pending_archives=[], scientific_acceptance_claimed=False)
    wave.append(started, blocked)
    code, state, transport = run(wave)
    assert code == 2 and transport.calls == []
    assert "execution_terminal_missing" in reasons(state)
    assert state["completion"]["accepted_cases"] == 0
    code, resumed, _ = run(wave)
    assert code == 2 and resumed["events"] == state["events"]


def test_real_node_postflight_refusal_is_precise_durable_and_not_retried(wave, capsys):
    wave.append(*wave.rows())
    frame = wave.episode.episode / "frame.bin"
    original = frame.read_bytes()
    frame.write_bytes(b"SECRET_FIXTURE_VALUE")
    code, state, transport = run(wave)
    assert code == 2 and "source_hash_mismatch" in reasons(state)
    pending = next(row for row in state["events"] if row["event"] == "pending")
    assert pending["stage"] == "node-export"
    assert transport.calls.count("node-export") == 1 and "controller-credit" not in transport.calls
    diagnostic = json.loads((wave.state_path / pending["diagnostic"]).read_bytes())
    assert diagnostic["pending_reasons"][0]["detail"] == "frame.bin"
    assert pending["pending_reasons"][0]["detail_sha256"] == postflight.sha(postflight.encoded("frame.bin"))
    assert "SECRET_FIXTURE_VALUE" not in capsys.readouterr().out
    assert not wave.episode.ledger.exists()
    frame.write_bytes(original)
    code, resumed, delivery = run(wave)
    assert code == 2 and delivery.calls == [] and resumed["events"] == state["events"]


def test_real_controller_refusal_does_not_become_failure_or_credit(wave):
    wave.append(*wave.rows())
    (wave.episode.exchanges[0]["directory"] / "response.body").write_bytes(b"corrupted wire body")
    code, state, transport = run(wave)
    assert code == 2 and transport.calls.count("node-export") == transport.calls.count("controller-credit") == 1
    pending = next(row for row in state["events"] if row["event"] == "pending")
    assert pending["stage"] == "controller-credit"
    assert pending["pending_reasons"] and "postflight_refused" not in reasons(state)
    assert not wave.episode.ledger.exists()
    assert state["completion"]["wave_pending_cases"] == [wave.case]


def test_original_infrastructure_archive_is_retained_and_unscored(wave_factory):
    wave = wave_factory(infrastructure=True)
    rows = wave.rows()
    assert rows[1]["status"] == "infrastructure_error" and rows[1]["candidate_status"] is None
    wave.append(*rows)
    code, state, transport = run(wave)
    assert code == 2 and "node-export" not in transport.calls and "controller-credit" not in transport.calls
    unscored = next(row for row in state["events"] if row["event"] == "archived-unscored")
    root = wave.state_path / unscored["artifact"]
    assert (root / "original.tar.gpg").read_bytes() == wave.episode.archive_path.read_bytes()
    assert (root / "archive-receipt.json").read_bytes() == wave.episode.archive_receipt.read_bytes()
    assert (root / "original-outcome.json").read_bytes() == (wave.episode.episode / "outcome.json").read_bytes()
    metadata = json.loads((root / "retention.json").read_bytes())
    assert metadata["status"] == "unscored" and metadata["scientific_credit_claimed"] is False
    assert metadata["archive_fully_restored_on_controller"] is False and metadata["source_deleted"] is False
    for name, expected in metadata["files"].items():
        assert postflight.hash_file(root / name) == expected
    assert wave.episode.episode.exists() and not wave.episode.ledger.exists()


def test_transfer_failure_is_bounded_and_retains_each_diagnostic(wave):
    wave.append(*wave.rows())
    wave.episode.archive_receipt.unlink()  # Isolated fixture fault, never live evidence.
    code, state, transport = run(wave)
    assert code == 2 and "transport_exhausted" in reasons(state)
    assert len(transport.calls) == collect.TRANSFER_ATTEMPTS
    assert len(list(wave.state_path.glob("artifacts/*/archive-receipt.json.transfer-*.stderr"))) == collect.TRANSFER_ATTEMPTS
    assert not wave.episode.ledger.exists()


@pytest.mark.parametrize("error_number", [errno.EMFILE, errno.ENFILE, errno.ENOSPC])
def test_notification_exhaustion_still_collects_late_events(wave, monkeypatch, error_number):
    def unavailable(_flags):
        collect.ctypes.set_errno(error_number)
        return -1

    libc = SimpleNamespace(inotify_init1=unavailable, inotify_add_watch=lambda *_: -1)
    monkeypatch.setattr(collect.ctypes, "CDLL", lambda *_, **__: libc)
    watcher = collect.Watcher(wave.plan)
    try:
        wave.append(*wave.rows())
        changed, invalid = watcher.wait()
        assert changed == {wave.worker_id} and invalid == set()
    finally:
        watcher.close()
    code, state, _ = run(wave)
    assert code == 0 and state["completion"]["scientific_complete"] is True
    assert collect.accepted_cases(wave.plan)[wave.case]["execution_id"] == wave.execution
    assert state["watcher"]["mode"] == "timed-rescan"
    assert state["watcher"]["resource_errno"] == error_number


def test_inotify_observes_creation_after_registration(wave):
    watcher = collect.Watcher(wave.plan)
    try:
        wave.append(wave.rows()[0])
        changed, invalid = watcher.wait()
        assert changed == {wave.worker_id} and invalid == set()
    finally:
        watcher.close()


def test_unlisted_log_cannot_feed_a_listed_worker(wave):
    unrelated = wave.root / "other-events.jsonl"
    unrelated.write_bytes(b"".join(postflight.encoded(row) for row in wave.rows()))
    state, collector = wave.open()
    try:
        collector.scan(wave.worker_id)
        assert state.value["work"] == {} and state.value["workers"][wave.worker_id]["events"] == {}
    finally:
        state.close()


def test_completion_callback_wakes_without_further_file_events(wave):
    class GatedTransport(LocalTransport):
        def __init__(self, plan):
            super().__init__(plan)
            self.entered, self.release = threading.Event(), threading.Event()

        def command(self, argv, root, label, *, remote=None):
            if label == "node-export":
                self.entered.set()
                assert self.release.wait(30)
            return super().command(argv, root, label, remote=remote)

    wave.append(*wave.rows())
    transport = GatedTransport(wave.plan)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run, wave, transport=transport)
        try:
            assert transport.entered.wait(30)
            assert not future.done()
        finally:
            transport.release.set()
        code, state, _ = future.result(timeout=60)
    assert code == 0 and state["completion"]["scientific_complete"] is True


def test_transport_uses_fixed_host_allowlist_and_quoted_argv(wave):
    transport = collect.Transport(wave.plan)
    argv = ["/usr/bin/python3", "-B", "-c", "print('safe')", "/fixed/path with space;$(false)"]
    command = transport.remote_argv("isolated-node", argv)
    assert command[:-2] == SSH and command[-2] == "isolated-node"
    assert shlex.split(command[-1]) == argv
    with pytest.raises(postflight.Pending, match="host_not_allowed"):
        transport.remote_argv("other-node", argv)
    with pytest.raises(postflight.Pending, match="remote_path_not_allowed"):
        transport.fetch("isolated-node", "/unlisted/path", wave.root / "output", allowed=set())


@pytest.mark.parametrize("execution,reason", [("execution-1", "same_execution_conflict"),
                                              ("execution-2", "second_valid_attempt_refused")])
def test_other_accepted_attempt_conflicts_without_second_credit(wave_factory, execution, reason):
    first = wave_factory("first")
    first.append(*first.rows())
    assert run(first)[0] == 0
    second = wave_factory("second", execution=execution)
    # Both a changed source for one execution and a distinct valid execution of
    # an accepted logical case must conflict, never append another credit.
    second.value["accepted"] = str(first.episode.ledger)
    put(second.plan_path, second.value)
    second.plan = collect.load_plan(second.plan_path)
    second.append(*second.rows())
    original = first.episode.ledger.read_bytes()
    code, state, transport = run(second)
    assert code == 2 and reason in reasons(state)
    assert "controller-credit" not in transport.calls
    assert first.episode.ledger.read_bytes() == original


def test_log_snapshot_and_blocked_notifications_checkpoint_together(wave):
    rows = wave.rows(blocked=True)
    wave.append(*rows)
    state, collector = wave.open()
    try:
        collector.scan(wave.worker_id)
        saved = json.loads((wave.state_path / "checkpoint.json").read_bytes())
        cursor = saved["workers"][wave.worker_id]
        assert cursor["inode"] == [wave.log.stat().st_dev, wave.log.stat().st_ino]
        assert cursor["seen_sha256"] == postflight.sha(wave.log.read_bytes())
        assert cursor["events"]["4"] == postflight.sha(postflight.encoded(rows[3]))
        # Re-reading a terminal line after a crash between publication and the
        # cursor update is idempotent, while the entire observed file is pinned.
        state.value["workers"][wave.worker_id]["offset"] -= len(postflight.encoded(rows[3]))
        state.save()
    finally:
        state.close()
    code, resumed, _ = run(wave)
    assert code == 2
    assert sum(row["event"] == "worker-blocked" for row in resumed["events"]) == 1


@pytest.mark.parametrize("infrastructure", [False, True])
@pytest.mark.parametrize("field,value,reason", [
    ("observed_environment_success", True, "terminal_verdict_binding"),
    ("ownership_sha256", "0" * 64, "terminal_ownership_binding"),
])
def test_terminal_payload_must_match_originals_after_restart(wave_factory, infrastructure, field, value, reason):
    wave = wave_factory(infrastructure=infrastructure)
    rows = wave.rows()
    assert rows[1][field] != value
    rows[1][field] = value
    wave.append(*rows)
    state, collector = wave.open()
    try:
        collector.scan(wave.worker_id)
        terminal = state.value["work"][wave.execution]["terminal"]
        assert terminal[field] == value
        assert "observed_environment_success" in terminal
        assert state.value["work"][wave.execution]["phase"] == "queued"
    finally:
        state.close()
    code, resumed, transport = run(wave)
    assert code == 2 and reason in reasons(resumed)
    assert "node-export" not in transport.calls and "controller-credit" not in transport.calls
    assert not wave.episode.ledger.exists()
    assert not any(row["event"] in {"credited", "archived-unscored"} for row in resumed["events"])
    assert wave.episode.archive_path.exists() and wave.episode.episode.exists()


@pytest.mark.parametrize("field,value,reason", [
    ("observed_environment_success", True, "terminal_verdict_binding"),
    ("ownership_sha256", "0" * 64, "terminal_ownership_binding"),
])
def test_existing_acceptance_cannot_bypass_terminal_payload_binding(wave, field, value, reason):
    rows = wave.rows()
    wave.append(*rows)
    assert run(wave)[0] == 0
    original_ledger = wave.episode.ledger.read_bytes()
    # A fresh collector must not call a contradictory event an idempotent
    # success merely because this execution already has scientific acceptance.
    wave.state_path = wave.root / "second-state"
    rows[1][field] = value
    wave.log.write_bytes(b"".join(postflight.encoded(row) for row in rows))
    code, state, transport = run(wave)
    assert code == 2 and reason in reasons(state)
    assert "node-export" not in transport.calls and "controller-credit" not in transport.calls
    assert not any(row["event"] == "credited" for row in state["events"])
    assert wave.episode.ledger.read_bytes() == original_ledger


def test_console_metadata_prefix_allows_late_typed_events(wave):
    # Actual wrapper shapes from collector-console-prefixes.json, rebound only
    # to this isolated worker. The unrelated third record prevents a spelling
    # allowlist from substituting for the typed-event framing boundary.
    wave.append(
        dict(event="T3_DIRECT_RESOURCE_CHECK", free_mib=125734, utilization_percent=94,
             compute_mode="Default", exclusive_lease=False),
        dict(event="T3_PLAN_VALIDATED", worker_id=wave.worker_id, plan_sha256="a" * 64,
             case_count=1, authorized_attempts=1, model_calls=0),
        dict(event="arbitrary-console-metadata", schema="console-diagnostic-v9",
             worker_id="unrelated", plan_sha256="not-a-batch-binding", sequence=900))
    prefix_size = wave.log.stat().st_size
    scanned = threading.Event()

    class ObservedCollector(collect.Collector):
        def scan(self, worker_id):
            super().scan(worker_id)
            scanned.set()

    state = collect.State(wave.state_path, wave.plan)
    collector = ObservedCollector(wave.plan, state, transport=LocalTransport(wave.plan))
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(collector.run)
            assert scanned.wait(30)
            assert not future.done()
            cursor = state.value["workers"][wave.worker_id]
            assert cursor["events"] == {} and cursor["offset"] == prefix_size
            wave.append(*wave.rows())
            assert future.result(timeout=60) == 0
        assert set(state.value["workers"][wave.worker_id]["events"]) == {"1", "2", "3", "4"}
        assert [row["event"] for row in state.value["events"]] == ["credited", "wave-complete"]
    finally:
        state.close()


@pytest.mark.parametrize("kind,schema,reason", [
    ("T3_EXECUTION_STARTED", None, "event_worker_binding"),
    ("T3_EXECUTION_STARTED", "console-diagnostic-v9", "event_worker_binding"),
    ("arbitrary-console-metadata", "t3-node-batch-event-v1", "event_kind"),
    ("arbitrary-console-metadata", "t3-node-batch-event-v99", "event_worker_binding"),
])
def test_batch_claims_cannot_hide_as_console_metadata(wave, kind, schema, reason):
    row = wave.rows()[0]
    row["event"] = kind
    if schema is None:
        row.pop("schema")
    else:
        row["schema"] = schema
    wave.append(row)
    code, state, transport = run(wave)
    assert code == 2 and reason in reasons(state)
    assert transport.calls == [] and not wave.episode.ledger.exists()


@pytest.fixture
def master_wave(wave):
    with tempfile.TemporaryDirectory(prefix="t3-master-") as directory, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        control = Path(directory) / "control"
        listener.bind(str(control))
        control.chmod(0o600)
        info = control.lstat()
        binding = dict(schema="t3-ssh-master-binding-v1", ssh_host="isolated-node",
                       node_hostname=os.uname().nodename, control_path=str(control),
                       socket_identity=dict(device=info.st_dev, inode=info.st_ino,
                                            uid=info.st_uid, ctime_ns=info.st_ctime_ns),
                       host_key_checking="yes", agent_forwarding=False)
        binding_path = wave.root / "master.json"
        put(binding_path, binding)
        wave.value["ssh_prefix"] = ["ControlPath=" + str(control) if item == "ControlPath=none" else item
                                    for item in SSH] + ["-o", "ProxyCommand=/bin/false", "-o", "ProxyUseFdpass=no"]
        wave.value["ssh_master"] = dict(path=str(binding_path), sha256=postflight.sha(binding_path.read_bytes()))
        put(wave.plan_path, wave.value)
        wave.plan = collect.load_plan(wave.plan_path)
        yield SimpleNamespace(wave=wave, control=control, listener=listener,
                              binding=binding, binding_path=binding_path)


class BoundLocalTransport(LocalTransport):
    def remote_argv(self, host, argv):
        collect.Transport.remote_argv(self, host, argv)
        return argv


def test_bound_master_collects_and_verifies_original_evidence(master_wave):
    wave = master_wave.wave
    wave.append(*wave.rows())
    code, state, _transport = run(wave, transport=BoundLocalTransport(wave.plan))
    assert code == 0 and state["completion"]["scientific_complete"] is True
    accepted = [json.loads(line) for line in wave.episode.ledger.read_text().splitlines()]
    assert [row["execution_id"] for row in accepted] == [wave.execution]
    assert wave.episode.episode.exists() and wave.episode.archive_path.exists()
    master_wave.control.unlink()
    historical = collect.load_plan(wave.plan_path)
    assert collect.matching_acceptance(historical, historical.attempts[wave.execution], wave.rows()[2]) == accepted[0]


@pytest.mark.parametrize("change,reason", [("replace", "ssh_master_identity"),
                                           ("remove", "ssh_master_unavailable"),
                                           ("public-parent", "ssh_master_private_parent"),
                                           ("binding-bytes", "ssh_master_binding")])
def test_changed_master_refuses_delivery_without_scientific_credit(master_wave, change, reason):
    wave, control = master_wave.wave, master_wave.control
    replacement = None
    if change in {"replace", "remove"}:
        control.unlink()
        if change == "replace":
            replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            replacement.bind(str(control))
            control.chmod(0o600)
    elif change == "public-parent":
        control.parent.chmod(0o755)
    else:
        master_wave.binding_path.write_bytes(master_wave.binding_path.read_bytes() + b" ")
    try:
        wave.append(*wave.rows())
        code, state, _transport = run(wave, transport=BoundLocalTransport(wave.plan))
        assert code == 2 and reason in reasons(state)
        assert not wave.episode.ledger.exists()
        assert wave.episode.episode.exists() and wave.episode.archive_path.exists()
    finally:
        if replacement is not None:
            replacement.close()


@pytest.mark.parametrize("change,reason", [("wrong-host", "ssh_master_host"),
                                           ("missing-binding", "ssh_master_binding"),
                                           ("network-fallback", "ssh_transport")])
def test_master_plan_rejects_misbound_or_reconnecting_transport(master_wave, change, reason):
    wave = master_wave.wave
    if change == "wrong-host":
        master_wave.binding["ssh_host"] = "other-node"
        put(master_wave.binding_path, master_wave.binding)
        wave.value["ssh_master"]["sha256"] = postflight.sha(master_wave.binding_path.read_bytes())
    elif change == "missing-binding":
        del wave.value["ssh_master"]
    else:
        wave.value["ssh_prefix"] = ["ProxyCommand=none" if item == "ProxyCommand=/bin/false" else item
                                    for item in wave.value["ssh_prefix"]]
    put(wave.plan_path, wave.value)
    with pytest.raises(postflight.Pending, match=reason):
        collect.load_plan(wave.plan_path)
    assert not wave.episode.ledger.exists()
