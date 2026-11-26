"""Finite-plan lifecycle tests; no model, simulator, gateway or GPU is launched."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from evaluation.harness2 import t3_node_batch as batch


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    path.chmod(0o600)
    return path.read_bytes()


@pytest.fixture
def make_plan(tmp_path):
    def make(count=2, attempts=2):
        source, coordinator = tmp_path / "source", tmp_path / "coordinator"
        for directory in (source / "src", source / "evaluation/harness2", coordinator,
                          tmp_path / "archives", tmp_path / "keyring", tmp_path / "outputs", tmp_path / "specs"):
            directory.mkdir(parents=True, exist_ok=True)
        archive_script = tmp_path / "archive.py"
        archive_script.write_text("# Test fixture; subprocess dispatch is intercepted.\n")
        plan = dict(schema="t3-node-batch-plan-v1", worker_id="worker-a", source_root=str(source),
                    coordinator_root=str(coordinator),
                    pythonpath=os.pathsep.join(map(str, (source, source / "src", coordinator, source / "evaluation/harness2"))),
                    archive=dict(script=str(archive_script), destination=str(tmp_path / "archives"),
                                 keyring=str(tmp_path / "keyring"), recipient="A" * 40), entries=[])
        for case_index in range(count):
            case_id = f"case-{case_index}"
            entry = dict(case_id=case_id, attempts=[])
            for attempt_index in range(attempts):
                execution_id = f"exec-{case_index}-a{attempt_index + 1}"
                capability = tmp_path / (execution_id + ".token")
                capability.write_text("private-capability-never-in-argv-or-logs\n")
                capability.chmod(0o600)
                spec = dict(schema="t3-episode-spec-v1", execution_id=execution_id, protocol_sha256="b" * 64,
                            case=dict(case_id=case_id, instance_id=f"instance-{case_index}", benchmark="robotwin",
                                      model="gpt-6.2-astra", task="stack", variant="reg-ts", seed=case_index,
                                      evaluation_seed=None, layout_id=None, dimension="spatial", appearance="standard",
                                      repeat=1),
                            runtime=dict(robot="robotwin", python=sys.executable, host_python=sys.executable,
                                         rpent_root=None, cell=dict(task="stack", seed=case_index),
                                         boot_options=dict(vla_enabled=False), environment={"CUDA_VISIBLE_DEVICES": "0"}, sdk={}),
                            model_route=dict(provider="test", base_url="http://127.0.0.1:12345/v1",
                                             capability_file=str(capability),
                                             capability_binding=dict(execution_id=execution_id, model="gpt-6.2-astra")),
                            limits=dict(max_turns=40, max_executions=40, policy_seconds=1,
                                        startup_seconds=1, shutdown_seconds=0.01))
                spec_path = tmp_path / "specs" / (execution_id + ".json")
                raw = save(spec_path, spec)
                entry["attempts"].append(dict(execution_id=execution_id, spec_path=str(spec_path),
                                               spec_sha256=batch.digest(raw), out=str(tmp_path / "outputs" / execution_id)))
            plan["entries"].append(entry)
        path = tmp_path / "plan.json"
        save(path, plan)
        return path, batch.load_plan(path)
    return make


@pytest.fixture
def checkpoint_factory(tmp_path):
    opened = []

    def make(plan, backlog=2, workers=1, name="checkpoint"):
        checkpoint = batch.Checkpoint(tmp_path / name, plan, dict(archive_workers=workers, max_unarchived=backlog,
                                                                 archive_timeout_seconds=60, min_free_bytes=0))
        opened.append(checkpoint)
        return checkpoint
    yield make
    for checkpoint in opened:
        if checkpoint.lock is not None:
            checkpoint.close()
            checkpoint.lock = None


def terminal_files(attempt, pid, *, candidate=True, success=False, remaining=None, systemic=False, status=None,
                   errors=None):
    out = attempt.out
    out.mkdir(mode=0o700)
    public = copy.deepcopy(attempt.spec)
    public["model_route"].pop("capability_file")
    save(out / "control/spec.json", public)
    save(out / "supervisor.json", dict(schema="t3-supervisor-v1", execution_id=attempt.execution_id,
                                        runtime=dict(pid=pid)))
    ownership = dict(observed=[dict(pid=pid + 10000, start_ticks=123)],
                     term_sent=[], kill_sent=[], remaining=[] if remaining is None else remaining)
    raw = save(out / "owned-processes.json", ownership)
    save(out / "worker-launch.json", dict(execution_id=attempt.execution_id))
    save(out / "robot/systemic-errors.json", ["simulator-disconnected"] if systemic else [])
    save(out / "relay.json", dict(records=[] if status is None else [dict(attempts=[dict(status=status)])]))
    evidence = dict(schema="t3-local-evidence-v1", execution_id=attempt.execution_id, case=attempt.spec["case"],
                    protocol_sha256=attempt.spec["protocol_sha256"], files=[dict(path="owned-processes.json", sha256=batch.digest(raw))])
    evidence_raw = save(out / "evidence.json", evidence)
    outcome = dict(schema="t3-episode-outcome-v1", execution_id=attempt.execution_id, case=attempt.spec["case"],
                   protocol_sha256=attempt.spec["protocol_sha256"], limits=attempt.spec["limits"],
                   candidate_status="valid" if candidate else None,
                   status="unverified" if candidate else "infrastructure_error",
                   observed_environment_success=success if candidate else None,
                   errors=errors if errors is not None else ([] if candidate else ["Transient simulator startup failure"]),
                   evidence=dict(manifest=dict(path="evidence.json", sha256=batch.digest(evidence_raw)), local_complete=True))
    save(out / "outcome.json", outcome)


class ChildPool:
    """Test-only Popen boundary: real filesystem evidence, deterministic processes."""

    def __init__(self, plan, monkeypatch):
        self.plan = plan
        self.by_id = {a.execution_id: a for a in plan.attempts}
        self.children = {}
        self.launches = []
        self.outcomes = {}
        self.archive_polls = 3
        self.archive_code = 0
        self.max_archive_live = 0
        self.pid = 700000
        monkeypatch.setattr(batch, "verify_imports", lambda plan, attempt: None)
        monkeypatch.setattr(batch, "gateway_health", lambda attempt: dict(admission_blocked=False))
        monkeypatch.setattr(batch, "gpu_admission", lambda attempt: dict(free_mib=65536, exclusive=False))
        monkeypatch.setattr(batch, "process_identity", self.identity)
        monkeypatch.setattr(batch, "children", lambda pid: set())
        monkeypatch.setattr(batch.subprocess, "Popen", self.popen)
        monkeypatch.setattr(batch, "signal_identity", self.signal)

    def identity(self, pid):
        child = self.children.get(pid)
        if child is None:
            return None
        return dict(pid=pid, start_ticks=pid * 10, boot_id="test-boot", state="S" if child.returncode is None else "Z")

    def signal(self, identity, signum):
        child = self.children.get(identity["pid"])
        if child is not None and child.returncode is None:
            child.returncode = -signum

    def popen(self, command, **kwargs):
        self.pid += 1
        archive = "--episode" in command
        spec = None if archive else batch.document(command[command.index("--spec") + 1])
        execution_id = command[command.index("--execution-id") + 1] if archive else spec["execution_id"]
        attempt = self.by_id[execution_id]
        pool = self

        class Child:
            def __init__(self):
                self.pid = pool.pid
                self.returncode = None
                self.polls = pool.archive_polls if archive else 1

            def poll(self):
                if self.returncode is None:
                    self.polls -= 1
                    if self.polls <= 0:
                        self.returncode = pool.archive_code if archive else (0 if pool.outcomes.get(execution_id, {}).get("candidate", True) else 2)
                return self.returncode

            def wait(self, timeout=None):
                if self.returncode is None:
                    self.returncode = 0
                return self.returncode

        child = Child()
        child.archive = archive
        self.children[child.pid] = child
        self.launches.append((execution_id, "archive" if archive else "episode", list(command), kwargs))
        if archive:
            destination = Path(self.plan.value["archive"]["destination"])
            ciphertext = destination / (execution_id + ".tar.gpg")
            ciphertext.write_bytes(b"test ciphertext")
            receipt = dict(schema="t3-encrypted-attempt-archive-v1", execution_id=execution_id,
                           case_id=attempt.case_id, source=str(attempt.out), archive=str(ciphertext),
                           archive_sha256=batch.digest(ciphertext.read_bytes()), archive_bytes=ciphertext.stat().st_size,
                           outcome_sha256=batch.digest((attempt.out / "outcome.json").read_bytes()),
                           evidence_sha256=batch.digest((attempt.out / "evidence.json").read_bytes()),
                           recipient_fingerprint=self.plan.value["archive"]["recipient"],
                           archiver_sha256=batch.digest(Path(self.plan.value["archive"]["script"]).read_bytes()),
                           source_deleted=False, scientific_credit_claimed=False)
            receipt_path = destination / (execution_id + ".receipt.json")
            save(receipt_path, receipt)
            kwargs["stdout"].write(json.dumps(dict(receipt, receipt=str(receipt_path))).encode())
            self.max_archive_live = max(self.max_archive_live, sum(c.archive and c.returncode is None for c in self.children.values()))
        else:
            terminal_files(attempt, child.pid, **self.outcomes.get(execution_id, {}))
        return child

    def episodes(self):
        return [execution_id for execution_id, kind, _, _ in self.launches if kind == "episode"]


def worker(plan, checkpoint):
    return batch.Batch(plan, checkpoint, poll_seconds=0)


def test_valid_failure_is_pending_acceptance_never_retried(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    assert pool.episodes() == ["exec-0-a1", "exec-1-a1"]
    event = checkpoint.state["events"][-1]
    assert event["event"] == "T3_BATCH_COMPLETE"
    assert event["candidate_terminal_count"] == 2
    assert event["archive_count"] == 2
    assert event["pending_controller_acceptance"] == pool.episodes()
    assert event["scientific_acceptance_claimed"] is False
    terminal = [row for row in checkpoint.state["events"] if row["event"] == "T3_EXECUTION_TERMINAL"]
    assert all(row["observed_environment_success"] is False and row["pending_controller_acceptance"] for row in terminal)
    assert all(row["exit_code"] == 0 and row["exit_code_observed"] for row in terminal)
    assert all(row["execution_position_released"] for row in terminal)
    assert all(a.out.exists() for a in plan.attempts if a.execution_id in pool.episodes())


def test_preexisting_path_is_never_replayed(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan()
    plan.attempts[0].out.mkdir()
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    blocked = checkpoint.state["events"][-1]
    assert blocked["reason"] == "existing_attempt_path_not_replayable"
    assert [entry["case_id"] for entry in blocked["pending_entries"]] == ["case-0", "case-1"]


@pytest.mark.parametrize("phase", ["claimed", "running"])
def test_uncertain_write_ahead_claim_never_replays_even_without_output(make_plan, checkpoint_factory, monkeypatch, phase):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    checkpoint.state["attempts"]["exec-0-a1"] = dict(phase=phase)
    checkpoint.save()
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == "unknown_launch_ownership"


def test_resume_reconciles_terminal_bytes_not_running_flag(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    attempt = plan.attempts[0]
    terminal_files(attempt, 1234, success=False)
    identity = dict(pid=1234, start_ticks=55, boot_id="old-boot", state="S")
    checkpoint.state["attempts"][attempt.execution_id] = dict(phase="running", process=identity, identities=[identity],
                                                            started_unix=0, exit_code=None, exit_code_observed=False)
    checkpoint.save()
    assert worker(plan, checkpoint).run() == 0
    assert pool.episodes() == []
    terminal = next(row for row in checkpoint.state["events"] if row["event"] == "T3_EXECUTION_TERMINAL")
    assert terminal["pid"] == 1234
    assert terminal["exit_code"] is None and terminal["exit_code_observed"] is False
    assert terminal["pending_controller_acceptance"] is True


def test_resume_of_completed_checkpoint_launches_nothing(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    launch_count = len(pool.launches)
    checkpoint.close()
    checkpoint.lock = None
    resumed = checkpoint_factory(plan)
    assert worker(plan, resumed).run() == 0
    assert len(pool.launches) == launch_count
    assert resumed.state["events"][-1]["candidate_terminal_count"] == 1


def test_missing_stopped_descendant_proof_blocks_retry(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    pool.outcomes["exec-0-a1"] = dict(candidate=False, remaining=[999])
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    assert checkpoint.state["events"][-1]["reason"] == "terminal_or_stopped_descendant_proof_unverified"
    assert plan.attempts[0].out.exists()
    assert not plan.attempts[1].out.exists()


def test_stopped_infrastructure_failure_uses_only_next_authorized_attempt(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    pool.outcomes["exec-0-a1"] = dict(candidate=False)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    assert pool.episodes() == ["exec-0-a1", "exec-0-a2"]
    assert checkpoint.state["events"][-1]["archive_count"] == 2
    assert checkpoint.state["events"][-1]["candidate_terminal_count"] == 1


def test_attempt_exhaustion_stops_with_precise_pending_cases(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=2, attempts=1)
    pool = ChildPool(plan, monkeypatch)
    pool.outcomes["exec-0-a1"] = dict(candidate=False)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    blocked = checkpoint.state["events"][-1]
    assert blocked["reason"] == "authorized_attempts_exhausted"
    assert blocked["archive_count"] == 1
    assert blocked["candidate_terminal_count"] == 0
    assert [entry["case_id"] for entry in blocked["pending_entries"]] == ["case-0", "case-1"]


def test_systemic_failure_blocks_remaining_authority(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    pool.outcomes["exec-0-a1"] = dict(candidate=False, systemic=True)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    assert checkpoint.state["events"][-1]["reason"] == "systemic_tool_failure"


@pytest.mark.parametrize("backlog, archive_before_next", [(1, True), (2, False)])
def test_archive_backpressure_is_bounded_without_holding_execution(make_plan, checkpoint_factory, monkeypatch,
                                                                  backlog, archive_before_next):
    _, plan = make_plan(count=3, attempts=1)
    pool = ChildPool(plan, monkeypatch)
    pool.archive_polls = 5
    checkpoint = checkpoint_factory(plan, backlog=backlog)
    assert worker(plan, checkpoint).run() == 0
    events = checkpoint.state["events"]
    first_archive = next(i for i, row in enumerate(events) if row["event"] == "T3_ARCHIVE_READY")
    next_execution = next(i for i, row in enumerate(events)
                          if row["event"] == "T3_EXECUTION_STARTED" and row["execution_id"] == "exec-1-a1")
    assert (first_archive < next_execution) is archive_before_next
    assert pool.max_archive_live == 1
    for i in range(len(events)):
        terminal_count = sum(row["event"] == "T3_EXECUTION_TERMINAL" for row in events[:i + 1])
        archive_count = sum(row["event"] == "T3_ARCHIVE_READY" for row in events[:i + 1])
        assert terminal_count - archive_count <= backlog


def test_archive_failure_never_retries_candidate_or_claims_completion(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=2, attempts=1)
    pool = ChildPool(plan, monkeypatch)
    pool.archive_code = 2
    checkpoint = checkpoint_factory(plan, backlog=1)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    blocked = checkpoint.state["events"][-1]
    assert blocked["reason"] == "archive_process_failed"
    assert blocked["candidate_terminal_count"] == 1
    assert blocked["archive_count"] == 0
    assert blocked["pending_archives"] == ["exec-0-a1"]


@pytest.mark.parametrize("reason", ["hard_budget_stop", "hard_storage_stop", "gateway_binding_or_budget_unavailable"])
def test_preflight_hard_stops_launch_nothing(make_plan, checkpoint_factory, monkeypatch, reason):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)

    def refuse(attempt):
        raise batch.Blocked(reason, attempt.execution_id)
    monkeypatch.setattr(batch, "gateway_health", refuse)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == reason
    assert checkpoint.state["attempts"]["exec-0-a1"]["phase"] == "planned"


@pytest.mark.parametrize("status, reason", [(402, "hard_budget_stop"), (507, "hard_storage_stop")])
def test_recorded_budget_storage_stop_is_not_retried_after_gateway_recovers(make_plan, checkpoint_factory, monkeypatch,
                                                                         status, reason):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    pool.outcomes["exec-0-a1"] = dict(candidate=False, status=status)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    assert checkpoint.state["events"][-1]["reason"] == reason
    assert checkpoint.state["events"][-1]["archive_count"] == 1


@pytest.mark.parametrize("output,reason", [
    ("GPU-test, 32767, Default\n", "hard_gpu_memory_stop"),
    ("GPU-test, N/A, Default\n", "gpu_admission_unavailable"),
    ("GPU-test, -1, Default\n", "gpu_admission_unavailable"),
    ("", "gpu_admission_unavailable"),
    ("GPU-a, 65536, Default\nGPU-b, 65536, Default\n", "gpu_admission_unavailable"),
    ("GPU-test, 65536, Exclusive_Process\n", "gpu_compute_mode_unavailable"),
])
def test_unavailable_gpu_preserves_unclaimed_attempt(make_plan, checkpoint_factory, monkeypatch, output, reason):
    _, plan = make_plan()
    admit = batch.gpu_admission
    pool = ChildPool(plan, monkeypatch)
    monkeypatch.setattr(batch, "gpu_admission", admit)
    monkeypatch.setattr(batch.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout=output, stderr=""))
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == reason
    assert checkpoint.state["attempts"]["exec-0-a1"]["phase"] == "planned"
    assert not any(attempt.out.exists() for attempt in plan.attempts)


def test_gpu_capacity_is_rechecked_between_episodes(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=2, attempts=1)
    admit = batch.gpu_admission
    pool = ChildPool(plan, monkeypatch)
    monkeypatch.setattr(batch, "gpu_admission", admit)
    observations = iter(("GPU-test, 32768, Default\n", "GPU-test, 23, Default\n"))
    monkeypatch.setattr(batch.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout=next(observations), stderr=""))
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    assert checkpoint.state["events"][-1]["reason"] == "hard_gpu_memory_stop"
    assert checkpoint.state["attempts"]["exec-1-a1"]["phase"] == "planned"
    assert not plan.attempts[1].out.exists()
    assert checkpoint.state["events"][-1]["archive_count"] == 1


def test_cuda_oom_is_archived_without_automatic_retry(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    pool.outcomes["exec-0-a1"] = dict(
        candidate=False, errors=["episode: OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB."])
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    assert checkpoint.state["events"][-1]["reason"] == "hard_gpu_memory_stop"
    assert checkpoint.state["events"][-1]["archive_count"] == 1
    assert all(checkpoint.state["attempts"][attempt.execution_id]["phase"] == "planned"
               for attempt in plan.attempts[1:])


def test_budget_stop_after_last_candidate_blocks_completion_but_archives(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    calls = []

    def health(attempt):
        calls.append(attempt.execution_id)
        if len(calls) == 2:
            raise batch.Blocked("hard_budget_stop", attempt.execution_id)
        return {}
    monkeypatch.setattr(batch, "gateway_health", health)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == ["exec-0-a1"]
    event = checkpoint.state["events"][-1]
    assert event["candidate_terminal_count"] == event["archive_count"] == 1
    assert event["pending_entries"] == []
    assert event["reason"] == "hard_budget_stop"


def test_environment_has_no_inherited_secrets_or_python_override(make_plan, monkeypatch):
    _, plan = make_plan(count=1)
    monkeypatch.setenv("OPENAI_API_KEY", "never-inherit")
    monkeypatch.setenv("PYTHONPATH", "/host/unpinned")
    env = batch.environment(plan, plan.attempts[0])
    assert "OPENAI_API_KEY" not in env
    assert env["PYTHONPATH"] == plan.value["pythonpath"]
    plan.attempts[0].spec["runtime"]["environment"]["PYTHONPATH"] = "/untrusted"
    with pytest.raises(batch.Blocked, match="unsafe_runtime_environment"):
        batch.environment(plan, plan.attempts[0])


def test_launch_uses_declared_official_cli_and_never_capability_bytes(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1, attempts=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    _, _, command, kwargs = pool.launches[0]
    assert command[:5] == [sys.executable, "-B", "-m", "evaluation.harness2.t3_episode", "--spec"]
    assert batch.read_bytes(command[5]) == plan.attempts[0].raw
    assert kwargs["start_new_session"] is True
    assert kwargs["env"]["PYTHONPATH"] == plan.value["pythonpath"]
    token = Path(plan.attempts[0].spec["model_route"]["capability_file"]).read_text().strip()
    assert token not in json.dumps(command)
    assert token not in json.dumps(checkpoint.state)
    for path in checkpoint.root.glob("*.log"):
        assert token.encode() not in path.read_bytes()


@pytest.mark.parametrize("change", ["hash", "case", "execution", "duplicate-output", "nested-output", "pythonpath", "public-spec"])
def test_plan_rejects_invalid_hash_identity_and_paths(make_plan, change):
    path, _ = make_plan()
    value = batch.document(path)
    first, second = value["entries"][0]["attempts"]
    if change == "hash":
        first["spec_sha256"] = "0" * 64
    elif change == "case":
        value["entries"][0]["case_id"] = "other-case"
    elif change == "execution":
        first["execution_id"] = "other-execution"
    elif change in {"duplicate-output", "nested-output"}:
        second["out"] = first["out"] if change == "duplicate-output" else first["out"] + "/nested"
        if change == "nested-output":
            Path(first["out"]).mkdir()
    elif change == "pythonpath":
        value["pythonpath"] += os.pathsep + "/unfrozen"
    else:
        Path(first["spec_path"]).chmod(0o644)
    save(path, value)
    with pytest.raises((ValueError, FileNotFoundError)):
        batch.load_plan(path)


def test_checkpoint_rejects_plan_changes(make_plan, checkpoint_factory):
    path, plan = make_plan(count=1)
    checkpoint = checkpoint_factory(plan)
    checkpoint.close()
    checkpoint.lock = None
    value = batch.document(path)
    value["worker_id"] = "different-worker"
    save(path, value)
    changed = batch.load_plan(path)
    with pytest.raises(ValueError, match="does not bind"):
        checkpoint_factory(changed)


def test_spec_mutation_after_plan_load_blocks_launch(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    plan.attempts[0].spec_path.write_bytes(plan.attempts[0].raw + b" ")
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == "spec_sha_changed"


def health_value(attempt):
    return dict(schema="t3-gateway-health-v1", execution_id=attempt.execution_id, model=attempt.spec["case"]["model"],
                budget=dict(spent_usd=1, budget_usd=20, upstream_incremental_spend_usd=1,
                            storage_available_bytes=100000, budget_blocked=False, storage_blocked=False, admission_blocked=False))


def health_connection(monkeypatch, value, requests):
    class Connection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1"

        def request(self, method, path, headers):
            requests.append((method, path, headers))

        def getresponse(self):
            class Response:
                status = 200

                def read(self, size):
                    return json.dumps(value).encode()
            return Response()

        def close(self):
            pass
    monkeypatch.setattr(batch.http.client, "HTTPConnection", Connection)


@pytest.mark.parametrize("change, reason", [("execution", "gateway_binding_or_budget_unavailable"),
                                           ("model", "gateway_binding_or_budget_unavailable"),
                                           ("unknown-budget", "gateway_binding_or_budget_unavailable"),
                                           ("budget", "hard_budget_stop"), ("storage", "hard_storage_stop")])
def test_health_requires_exact_binding_and_known_budget(make_plan, monkeypatch, change, reason):
    _, plan = make_plan(count=1)
    attempt = plan.attempts[0]
    value = health_value(attempt)
    if change == "execution":
        value["execution_id"] = "another-attempt"
    elif change == "model":
        value["model"] = "another-model"
    elif change == "unknown-budget":
        value["budget"]["admission_blocked"] = None
    else:
        value["budget"][change + "_blocked"] = True
    requests = []
    health_connection(monkeypatch, value, requests)
    with pytest.raises(batch.Blocked, match=reason):
        batch.gateway_health(attempt)
    assert requests[0][:2] == ("GET", "/healthz")
    assert requests[0][2]["Authorization"].startswith("Bearer ")


@pytest.mark.parametrize("change", ["public", "symlink", "oversize"])
def test_capability_is_read_privately_without_following_symlinks(make_plan, monkeypatch, change):
    _, plan = make_plan(count=1)
    attempt = plan.attempts[0]
    path = Path(attempt.spec["model_route"]["capability_file"])
    if change == "public":
        path.chmod(0o644)
    elif change == "symlink":
        real = path.with_suffix(".real")
        path.rename(real)
        path.symlink_to(real)
    else:
        path.write_text("x" * 8193)
    requests = []
    health_connection(monkeypatch, health_value(attempt), requests)
    with pytest.raises(batch.Blocked, match="gateway_binding_or_budget_unavailable"):
        batch.gateway_health(attempt)
    assert requests == []


def test_import_probe_rejects_failed_or_different_origins(make_plan, monkeypatch):
    _, plan = make_plan(count=1)
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="module origin differs")
    monkeypatch.setattr(batch.subprocess, "run", run)
    with pytest.raises(batch.Blocked, match="runtime_import_binding_failed"):
        batch.verify_imports(plan, plan.attempts[0])
    command, options = calls[0]
    assert command[:4] == [sys.executable, "-B", "-s", "-c"]
    assert options["env"]["PYTHONPATH"] == plan.value["pythonpath"]
    assert options["stderr"] == subprocess.DEVNULL
    assert json.loads(options["input"])["spec"]["execution_id"] == "exec-0-a1"


def test_pid_reuse_is_not_signalled(monkeypatch):
    owned = dict(pid=555, start_ticks=100, boot_id="boot", state="S")
    replacement = dict(owned, start_ticks=101)
    monkeypatch.setattr(batch, "process_identity", lambda pid: replacement)
    monkeypatch.setattr(batch.os, "pidfd_open", lambda pid: pytest.fail("Reused PID must not be opened"))
    batch.signal_identity(owned, signal.SIGTERM)


def test_pid_identity_is_checked_again_after_pidfd_open(monkeypatch):
    owned = dict(pid=555, start_ticks=100, boot_id="boot", state="S")
    identities = iter([owned, dict(owned, start_ticks=101)])
    closed = []
    monkeypatch.setattr(batch, "process_identity", lambda pid: next(identities))
    monkeypatch.setattr(batch.os, "pidfd_open", lambda pid: 77)
    monkeypatch.setattr(batch.os, "close", closed.append)
    monkeypatch.setattr(batch.signal, "pidfd_send_signal", lambda *args: pytest.fail("Replacement PID must not be signalled"))
    batch.signal_identity(owned, signal.SIGTERM)
    assert closed == [77]


def test_unknown_adopted_child_blocks_without_global_killing(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    driver = worker(plan, checkpoint)
    unknown = dict(pid=999, start_ticks=777, boot_id="test-boot", state="S")
    monkeypatch.setattr(batch, "children", lambda pid: {999} if pid == os.getpid() else set())
    monkeypatch.setattr(batch, "process_identity", lambda pid: unknown if pid == 999 else pool.identity(pid))
    monkeypatch.setattr(batch, "signal_identity", lambda *args: pytest.fail("Unknown child is not owned"))
    assert driver.run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == "unknown_adopted_child_ownership"
    assert checkpoint.state["unknown_child_identities"] == [unknown]


@pytest.mark.parametrize("completed", [False, True])
def test_resumed_worker_rechecks_saved_unknown_identity_without_direct_children(
        make_plan, checkpoint_factory, monkeypatch, completed):
    _, plan = make_plan(count=1, attempts=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    if completed:
        assert worker(plan, checkpoint).run() == 0
    unknown = dict(pid=999, start_ticks=777, boot_id="test-boot", state="S")
    checkpoint.state["unknown_child_identities"] = [unknown]
    checkpoint.save()
    event_count, launch_count = len(checkpoint.state["events"]), len(pool.launches)
    checkpoint.close()
    checkpoint.lock = None
    monkeypatch.setattr(batch, "children", lambda pid: set())
    monkeypatch.setattr(batch, "process_identity", lambda pid: unknown if pid == 999 else pool.identity(pid))
    monkeypatch.setattr(batch, "signal_identity", lambda *args: pytest.fail("Saved unknown identity is not signalling authority"))
    resumed = checkpoint_factory(plan)
    assert worker(plan, resumed).run() == 2
    assert len(pool.launches) == launch_count
    assert resumed.state["unknown_child_identities"] == [unknown]
    assert resumed.state["events"][-1]["reason"] == "unknown_adopted_child_ownership"
    assert all(row["event"] != "T3_BATCH_COMPLETE" for row in resumed.state["events"][event_count:])


def test_sigterm_preserves_claim_and_stops_only_owned_processes(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    driver = worker(plan, checkpoint)
    attempt = plan.attempts[0]
    command = [sys.executable, "-B", "-m", "evaluation.harness2.t3_episode", "--spec",
               str(checkpoint.spec_path(attempt)), "--out", str(attempt.out)]
    record = checkpoint.state["attempts"][attempt.execution_id]
    identity = driver.spawn(attempt, record, command, "episode")
    observed = []

    def stop(value, signum):
        observed.append((value, signum))
        pool.signal(value, signum)
    monkeypatch.setattr(batch, "signal_identity", stop)
    driver.interrupt(signal.SIGTERM, None)
    assert driver.run() == 130
    assert observed and all(batch.identity_key(value) == batch.identity_key(identity) for value, _ in observed)
    assert record["process"] == identity
    assert record["exit_code"] == -signal.SIGTERM
    assert attempt.out.exists()
    assert checkpoint.state["events"][-1]["event"] == "T3_BATCH_BLOCKED"


def test_resume_later_attempt_does_not_block_on_already_terminal_case(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=2, attempts=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    driver = worker(plan, checkpoint)
    first, second = plan.attempts
    assert driver.execute(first) is True
    identity = dict(pid=1234, start_ticks=55, boot_id="old-boot", state="S")
    terminal_files(second, identity["pid"])
    checkpoint.state["attempts"][second.execution_id] = dict(phase="running", process=identity, identities=[identity],
                                                            started_unix=0, exit_code=None, exit_code_observed=False)
    checkpoint.save()
    # Preserve the already-owned archiver's Popen handle while simulating a resumed cursor.
    assert driver.run() == 0
    assert pool.episodes() == [first.execution_id]
    assert checkpoint.state["events"][-1]["candidate_terminal_count"] == 2


def test_live_observed_descendant_defeats_remaining_empty_claim(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    attempt = plan.attempts[0]
    terminal_files(attempt, 1234)
    identity = dict(pid=1234, start_ticks=55, boot_id="test-boot", state="S")
    checkpoint.state["attempts"][attempt.execution_id] = dict(phase="running", process=identity, identities=[identity],
                                                            started_unix=0, exit_code=None, exit_code_observed=False)
    child = dict(pid=11234, start_ticks=123, boot_id="test-boot", state="S")
    monkeypatch.setattr(batch, "process_identity", lambda pid: child if pid == child["pid"] else None)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == "terminal_or_stopped_descendant_proof_unverified"


def test_all_pre_authorized_specs_are_checked_before_launch(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan()
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    checked = []

    def verify(plan, attempt):
        checked.append(attempt.execution_id)
        if attempt.execution_id == "exec-0-a2":
            raise batch.Blocked("runtime_import_binding_failed", attempt.execution_id)
    monkeypatch.setattr(batch, "verify_imports", verify)
    assert worker(plan, checkpoint).run() == 2
    assert checked == ["exec-0-a1", "exec-0-a2"]
    assert pool.episodes() == []


def test_changed_terminal_bytes_block_resume_without_replay(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    launched = len(pool.launches)
    path = plan.attempts[0].out / "outcome.json"
    path.write_bytes(path.read_bytes() + b" ")
    assert worker(plan, checkpoint).run() == 2
    assert len(pool.launches) == launched
    assert checkpoint.state["events"][-1]["reason"] == "terminal_or_stopped_descendant_proof_unverified"


def test_ready_receipt_bytes_are_reconciled_on_resume(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    launched = len(pool.launches)
    archive = checkpoint.state["attempts"]["exec-0-a1"]["archive"]
    receipt = Path(archive["receipt"])
    receipt.write_bytes(receipt.read_bytes() + b" ")
    assert worker(plan, checkpoint).run() == 2
    assert len(pool.launches) == launched
    assert checkpoint.state["events"][-1]["reason"] == "archive_receipt_unverified"


def test_local_storage_reserve_stops_before_launch(make_plan, checkpoint_factory, monkeypatch):
    _, plan = make_plan(count=1)
    pool = ChildPool(plan, monkeypatch)
    checkpoint = checkpoint_factory(plan)
    checkpoint.state["limits"]["min_free_bytes"] = 1

    class Empty:
        f_bavail = 0
        f_frsize = 4096
    monkeypatch.setattr(batch.os, "statvfs", lambda path: Empty())
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["events"][-1]["reason"] == "hard_storage_stop"


@pytest.mark.parametrize("reader_name", ["batch", "episode"])
@pytest.mark.parametrize("error_type", [FileNotFoundError, ProcessLookupError, PermissionError])
@pytest.mark.parametrize("partial", [False, True])
def test_task_directory_exit_race_preserves_children_and_ownership_errors(
        tmp_path, monkeypatch, reader_name, error_type, partial):
    from evaluation.harness2 import t3_episode as episode

    reader = batch.children if reader_name == "batch" else episode._children
    pid = 2147483647
    task_root = Path(f"/proc/{pid}/task")
    children_file = tmp_path / "children"
    children_file.write_text("991000001 991000002\n")
    original_glob = Path.glob

    def disappearing_directory(path, pattern):
        if path != task_root or pattern != "*/children":
            yield from original_glob(path, pattern)
            return
        if partial:
            yield children_file
        raise error_type("task-directory iteration interrupted")

    monkeypatch.setattr(Path, "glob", disappearing_directory)
    if error_type is PermissionError:
        with pytest.raises(PermissionError):
            reader(pid)
    else:
        assert reader(pid) == ({991000001, 991000002} if partial else set())


def test_conflicting_child_gpu_is_rejected_before_claim(make_plan, checkpoint_factory, monkeypatch):
    path, _ = make_plan(count=1, attempts=1)
    value = batch.document(path)
    item = value["entries"][0]["attempts"][0]
    spec = batch.document(item["spec_path"])
    spec["runtime"]["environment"]["CUDA_VISIBLE_DEVICES"] = "2"
    spec["runtime"]["cell"]["cuda_device"] = 0
    item["spec_sha256"] = batch.digest(save(Path(item["spec_path"]), spec))
    save(path, value)
    plan = batch.load_plan(path)
    admit = batch.gpu_admission
    pool = ChildPool(plan, monkeypatch)
    monkeypatch.setattr(batch, "gpu_admission", admit)
    monkeypatch.setattr(batch.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout="GPU-test, 65536, Default\n", stderr=""))
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 2
    assert pool.episodes() == []
    assert checkpoint.state["attempts"][plan.attempts[0].execution_id]["phase"] == "planned"
    assert checkpoint.state["events"][-1]["reason"] == "gpu_binding_override_conflict"
    assert not plan.attempts[0].out.exists()


def test_prepared_nonzero_gpu_is_launchable_by_admission(
        make_plan, checkpoint_factory, monkeypatch, tmp_path):
    import shutil
    from argparse import Namespace

    monkeypatch.syspath_prepend(str(Path(batch.__file__).parent))
    from evaluation.harness2 import t3_prepare

    _, original = make_plan(count=1, attempts=1)
    template = copy.deepcopy(original.attempts[0].spec)
    template["case"].update(suite="demo_randomized", max_turns=40, max_executions=40, budget_s=1)
    manifest = tmp_path / "manifest.json"
    manifest_raw = save(manifest, dict(schema="t3-case-manifest-v1", phase="pilot",
        benchmark=template["case"]["benchmark"], protocol_sha256=template["protocol_sha256"],
        cases=[template["case"]]))
    template_path, placement_path = tmp_path / "template.json", tmp_path / "placement.json"
    save(template_path, template)
    worker_id = "prepared-gpu-worker"
    inputs = tmp_path / "node-inputs"
    save(placement_path, dict(schema="t3-worker-placement-v1", worker_id=worker_id,
        ssh_host="test-host", gpu=2, source_root=original.value["source_root"],
        coordinator_root=original.value["coordinator_root"], node_input_root=str(inputs),
        work_parent=str(tmp_path / "outputs"), model_base_url="http://127.0.0.1:12345/v1",
        sdk={}, archive=original.value["archive"]))
    key = tmp_path / "signing-key"
    key.write_text("0" * 64)
    key.chmod(0o600)
    ready, selected, accepted = tmp_path / "ready.json", tmp_path / "selected.json", tmp_path / "accepted.jsonl"
    save(ready, dict(schema="t3-gateway-ready-v1", signing_key_controller_only=True, signing_key_file=str(key)))
    save(selected, [template["case"]["case_id"]])
    accepted.write_text("")
    prepared = tmp_path / "prepared"
    receipt = t3_prepare.prepare(Namespace(manifest=manifest, manifest_sha256=batch.digest(manifest_raw),
        template=template_path, placement=placement_path, gateway_ready=ready, accepted=accepted,
        case_ids=selected, out=prepared, attempts=1, claimed=None, selection=None))
    shutil.copytree(prepared / worker_id, inputs / worker_id)
    plan = batch.load_plan(Path(receipt["remote_plan"]))
    admit = batch.gpu_admission
    pool = ChildPool(plan, monkeypatch)
    monkeypatch.setattr(batch, "gpu_admission", admit)
    monkeypatch.setattr(batch.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout="GPU-test, 65536, Default\n", stderr=""))
    checkpoint = checkpoint_factory(plan)
    assert worker(plan, checkpoint).run() == 0
    assert pool.episodes() == [plan.attempts[0].execution_id]
    assert checkpoint.state["events"][-1]["candidate_terminal_count"] == 1
