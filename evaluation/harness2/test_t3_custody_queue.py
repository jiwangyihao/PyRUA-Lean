"""Isolated queue qualification: real GPG, postflight, collector and node stages.

The SSH-convention adapter invokes the production node endpoint on temporary
local data. It does not fabricate acceptance, restoration or stage completion.
Nothing here contacts a model, simulator, cluster or provider. Run explicitly:
python -m pytest evaluation/harness2/test_t3_custody_queue.py
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import uuid

import pytest

from evaluation.harness2 import t3_collect as collect, t3_custody_queue as custody
from evaluation.harness2 import t3_episode, t3_postflight as pf, t3_retention as retention
from evaluation.harness2.test_t3_collect import LocalTransport, SSH
from evaluation.harness2.test_t3_postflight import EpisodeFixture, SOURCE, encryption, put


class Fixture:
    def __init__(self, root, work, encryption, *, success=False, credit=True, live=False, infrastructure=False):
        self.case = EpisodeFixture(root, encryption, success=success)
        self.root, self.work = root, work
        self.case.episode.rmdir()
        self.case.episode = work / "episode"
        self.case.episode.mkdir(mode=0o700)
        self.case.spec["runtime"].update(python=sys.executable, host_python=sys.executable)
        self.case.docs["control/spec.json"] = t3_episode.public_spec(self.case.spec)
        self.case.docs["worker.json"]["spec_sha256"] = pf.sha(pf.encoded(self.case.docs["control/spec.json"]))
        self.case.docs["worker-launch.json"]["cwd"] = str(self.case.episode)
        self.case.docs["supervisor.json"]["runtime"] = dict(host=os.uname().nodename,
                                                           pid=os.getpid() if live else 2147483646)
        if infrastructure:
            self.case.docs["worker.json"]["errors"] = ["Isolated transport failure"]
        self.case.materialize()
        if credit:
            self.credit()
        self.execution = self.case.spec["execution_id"]
        self.case_id = self.case.spec["case"]["case_id"]
        self.controller = root / "retained"
        self.receipts = root / "node-receipts"
        self.plans = root / "plans"
        for path in (self.controller, self.receipts, self.plans):
            path.mkdir(mode=0o700)
        adapter = root / "local_transport.py"
        adapter.write_text("import subprocess, sys\nassert sys.argv[1] == 'fixture.invalid'\n"
                           "raise SystemExit(subprocess.call(sys.argv[2], shell=True))\n")
        self.defaults = dict(gateway_root=str(self.case.gateway), controller_parent=str(self.controller),
                             controller_keyring=str(encryption[0]), recipient=encryption[1],
                             ssh_prefix=[sys.executable, str(adapter)], node_tool=str(Path(retention.__file__).absolute()),
                             node_work_parent=str(work), node_archive_parent=str(self.case.archive_path.parent),
                             node_receipts_parent=str(self.receipts))
        self.entry = dict(execution_id=self.execution, case_id=self.case_id, retention_id="execution-1-custody",
                          ssh_host="fixture.invalid", node_python=sys.executable, episode=str(self.case.episode),
                          source=dict(kind="manual", postflight=str(self.case.receipt_path), node_export=str(self.case.export_path),
                                      archive_receipt=str(self.case.archive_receipt), node_archive_receipt=str(self.case.archive_receipt)))
        self.auth_path = self.plans / "authorization.json"
        self.auth = dict(schema="t3-evidence-storage-authorization-v1", study_root=str(root),
                         user_response=dict(evidence_storage="accepted_verified_reclaim"),
                         node_work_parent=str(work), node_archive_parent=str(self.case.archive_path.parent),
                         scope=dict(accepted_cases_only=True, complete_encrypted_custody_and_original_byte_verification_required=True,
                                    plaintext_workspaces=True, redundant_controller_large_copies=True),
                         wildcard_deletion_allowed=False, model_or_provider_or_budget_changes_authorized=False,
                         implementation_and_targeted_verification_required_before_reclamation=True)
        put(self.auth_path, self.auth)
        self.value = dict(schema="t3-custody-plan-v1", study_root=str(root), authorization=str(self.auth_path),
                          accepted=str(self.case.ledger), controller_python=sys.executable,
                          retention_tool=str(Path(retention.__file__).absolute()), defaults=self.defaults, collectors=[], entries=[self.entry])
        self.plan_path = self.plans / "custody.json"
        self.state_path = root / "custody-state"
        self.operation = self.controller / self.entry["retention_id"]
        self.publish()

    def credit(self):
        outcome, receipt = self.case.verify()
        return self.case.credit(outcome, receipt)

    def publish(self):
        put(self.plan_path, self.value)

    def open(self, **kwargs):
        plan = custody.load_plan(self.plan_path)
        state = custody.State(self.state_path, plan)
        return state, custody.CustodyQueue(plan, state, **kwargs)

    def run(self, **kwargs):
        state, runner = self.open(**kwargs)
        try:
            code = runner.run()
            return code, json.loads(pf.encoded(state.value))
        finally:
            state.close()

    def source_exists(self):
        return self.case.episode.is_dir() and (self.case.gateway / "raw" / self.execution).is_dir()

    def collector(self, name="collector", *, select=True):
        log = self.root / (name + "-events.jsonl")
        worker = "isolated-worker"
        plan_path = self.plans / (name + ".json")
        state_path = self.root / (name + "-state")
        value = dict(schema="t3-collection-plan-v1", study_root=str(self.root), accepted=str(self.case.ledger),
                     gateway_root=str(self.case.gateway), source_root=str(SOURCE),
                     controller_postflight=str(Path(pf.__file__).absolute()), controller_python=sys.executable,
                     ssh_prefix=SSH, node_postflight=str(Path(pf.__file__).absolute()),
                     node_receipts=str(self.receipts), node_archives=str(self.case.archive_path.parent),
                     workers=[dict(worker_id=worker, plan_sha256="a" * 64, event_log=str(log), ssh_host="fixture.invalid",
                                   attempts={self.execution: dict(case_id=self.case_id, spec=str(self.case.spec_path),
                                       spec_sha256=pf.sha(self.case.spec_path.read_bytes()), node_out=str(self.case.episode))})])
        put(plan_path, value)
        plan = collect.load_plan(plan_path)
        state = collect.State(state_path, plan)
        self.value["collectors"].append(dict(plan=str(plan_path), state=str(state_path)))
        if select:
            self.entry["source"] = dict(kind="collector", state=str(state_path))
        self.publish()
        archive = json.loads(self.case.archive_receipt.read_bytes())
        outcome = json.loads((self.case.episode / "outcome.json").read_bytes())
        candidate = outcome.get("candidate_status") == "valid"
        common = dict(case_id=self.case_id, execution_id=self.execution)
        def event(kind, sequence, **fields):
            return dict(schema="t3-node-batch-event-v1", event=kind, sequence=sequence, unix_ns=sequence,
                        worker_id=worker, plan_sha256="a" * 64, **fields)
        rows = [event("T3_EXECUTION_STARTED", 1, **common, out=str(self.case.episode),
                      spec_sha256=pf.sha(self.case.spec_path.read_bytes())),
                event("T3_EXECUTION_TERMINAL", 2, **common, execution_position_released=True,
                      scientific_acceptance_claimed=False, outcome_sha256=archive["outcome_sha256"],
                      ownership_sha256=pf.sha((self.case.episode / "owned-processes.json").read_bytes()),
                      candidate_status=outcome["candidate_status"], status=outcome["status"],
                      observed_environment_success=outcome["observed_environment_success"], pending_controller_acceptance=candidate),
                event("T3_ARCHIVE_READY", 3, **common, receipt=str(self.case.archive_receipt),
                      receipt_sha256=pf.sha(self.case.archive_receipt.read_bytes()), archive=archive["archive"],
                      archive_sha256=archive["archive_sha256"], outcome_sha256=archive["outcome_sha256"],
                      controller_restored=False, scientific_acceptance_claimed=False)]
        end = dict(pending_controller_acceptance=[self.execution] if candidate else [], pending_archives=[],
                   candidate_terminal_count=int(candidate), archive_count=1, scientific_acceptance_claimed=False,
                   pending_entries=[] if candidate else [dict(case_id=self.case_id,
                       attempts=[dict(execution_id=self.execution, out=str(self.case.episode), phase="terminal")])])
        if not candidate:
            end.update(reason="authorized_attempts_exhausted", execution_id=self.execution)
        rows.append(event("T3_BATCH_COMPLETE" if candidate else "T3_BATCH_BLOCKED", 4, **end))
        log.write_bytes(b"".join(pf.encoded(row) for row in rows))
        return SimpleNamespace(plan=plan, state=state, root=state_path, log=log)


@pytest.fixture
def make_queue(tmp_path, encryption):
    if not Path("/dev/shm").is_dir() or not os.access("/dev/shm", os.W_OK):
        pytest.skip("Production source reclamation requires private /dev/shm workspaces")
    workspaces = []
    def make(**kwargs):
        workspace = tempfile.TemporaryDirectory(prefix="t3-queue-test-", dir="/dev/shm")
        workspaces.append(workspace)
        return Fixture(tmp_path / ("study-" + str(len(workspaces))), Path(workspace.name), encryption, **kwargs)
    yield make
    for workspace in workspaces:
        workspace.cleanup()


def record(state, fixture):
    return state["entries"][fixture.execution]


def collect_all(reader, transport=None):
    try:
        return collect.Collector(reader.plan, reader.state, transport=transport or LocalTransport(reader.plan)).run()
    finally:
        reader.state.close()


def checkpoint_read_action(monkeypatch, path, action):
    """Interpose after the real reader's initial fstat, with its inode still open."""
    real_fdopen, identity = os.fdopen, retention.inode(path.stat())
    armed = True
    class ReadAction:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def fileno(self):
            return self.stream.fileno()
        def read(self, *args):
            action()
            return self.stream.read(*args)
    def fdopen(fd, *args, **kwargs):
        nonlocal armed
        stream = real_fdopen(fd, *args, **kwargs)
        if armed and retention.inode(os.fstat(fd)) == identity:
            armed = False
            return ReadAction(stream)
        return stream
    monkeypatch.setattr(os, "fdopen", fdopen)


@pytest.mark.parametrize("success", [False, True])
def test_real_completed_sequence_preserves_all_protected_scopes(make_queue, success):
    fixture = make_queue(success=success)
    ledger = fixture.case.ledger.read_bytes()
    original_archive = pf.hash_file(fixture.case.archive_path)
    original_receipt = fixture.case.archive_receipt.read_bytes()
    sentinels = []
    for root in (fixture.work / "failed-attempt", fixture.case.gateway / "raw" / "unlisted-execution",
                 fixture.root.parent / "other-study"):
        root.mkdir()
        path = root / "preserve.bin"
        path.write_bytes(b"not authorized for cleanup")
        sentinels.append(path)
    unaccepted = dict(fixture.entry, execution_id="unaccepted-attempt", retention_id="unaccepted-custody",
                      episode=str(fixture.work / "failed-attempt"))
    fixture.value["entries"].append(unaccepted)
    fixture.publish()
    code, state = fixture.run(concurrency=2)
    assert code == 0
    result = record(state, fixture)
    assert result["phase"] == "complete" and set(result["results"]) == set(custody.STAGES)
    assert state["entries"]["unaccepted-attempt"]["phase"] == "ineligible"
    assert state["completion"]["scope"] == "listed-sources-only"
    assert state["completion"]["scientific_credit_claimed"] is False
    assert not fixture.source_exists() and not fixture.case.episode.exists()
    assert not fixture.case.export_path.exists()
    retained = json.loads((fixture.operation / "retention.json").read_bytes())
    assert retained["binding"]["environment_success"] is success
    assert not Path(retained["wire"]["local_archive"]).exists()
    assert pf.hash_file(Path(retained["node_transfer"]["archive"])) == retained["wire"]["ciphertext"]
    assert pf.hash_file(fixture.case.archive_path) == original_archive
    assert fixture.case.archive_receipt.read_bytes() == original_receipt
    assert fixture.case.ledger.read_bytes() == ledger
    assert fixture.case.receipt_path.is_file() and (fixture.operation / "local-copy-proof.json").is_file()
    assert all(path.read_bytes() == b"not authorized for cleanup" for path in sentinels)
    assert (fixture.state_path / "configs" / (fixture.execution + ".json")).is_file()


def test_no_acceptance_never_stages_and_later_real_acceptance_can_resume(make_queue):
    fixture = make_queue(credit=False)
    code, state = fixture.run()
    assert code == 0 and record(state, fixture)["phase"] == "ineligible"
    assert fixture.source_exists() and not fixture.operation.exists()
    assert not fixture.case.ledger.exists()
    assert list((fixture.state_path / "jobs").iterdir()) == []
    fixture.credit()
    code, state = fixture.run()
    assert code == 0 and record(state, fixture)["phase"] == "complete"


def test_accepted_row_cannot_race_unsettled_collector(make_queue):
    fixture = make_queue(credit=False)
    reader = fixture.collector()
    credited, release = threading.Event(), threading.Event()
    class GatedCredit(LocalTransport):
        def command(self, argv, root, label, *, remote=None):
            result = super().command(argv, root, label, remote=remote)
            if label == "controller-credit":
                credited.set()
                assert release.wait(30)
            return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        delivery = pool.submit(collect_all, reader, GatedCredit(reader.plan))
        try:
            assert credited.wait(30)
            assert fixture.case.ledger.exists()  # Genuine controller acceptance already committed.
            state, runner = fixture.open()
            try:
                _, rows, settled = runner.scan()
                assert fixture.case_id in rows and settled is False
                assert record(state.value, fixture)["phase"] == "waiting"
                assert fixture.source_exists() and not fixture.operation.exists()
                result = pool.submit(runner.run)
                release.set()
                assert delivery.result(timeout=60) == 0
                assert result.result(timeout=120) == 0
            finally:
                release.set()
                state.close()
        finally:
            release.set()
    assert not fixture.case.episode.exists()


def test_all_listed_duplicate_readers_settle_before_source_deletion(make_queue):
    fixture = make_queue(credit=False)
    original = fixture.collector("original")
    assert collect_all(original) == 0
    duplicate = fixture.collector("duplicate", select=False)
    fetched, release = threading.Event(), threading.Event()
    class GatedRead(LocalTransport):
        def fetch(self, host, source, destination, **kwargs):
            result = super().fetch(host, source, destination, **kwargs)
            if source == str(fixture.case.episode / "outcome.json"):
                fetched.set()
                assert release.wait(30)
            return result
    with ThreadPoolExecutor(max_workers=1) as pool:
        delivery = pool.submit(collect_all, duplicate, GatedRead(duplicate.plan))
        try:
            assert fetched.wait(30)
            state, runner = fixture.open()
            try:
                _, _, settled = runner.scan()
                assert settled is False and not fixture.operation.exists() and fixture.source_exists()
            finally:
                state.close()
        finally:
            release.set()
        assert delivery.result(timeout=60) == 0
    code, state = fixture.run()
    assert code == 0 and record(state, fixture)["phase"] == "complete"
    binding = json.loads(Path(record(state, fixture)["source_binding"]["path"]).read_bytes())
    assert len(binding["readers"]) == 2


@pytest.mark.parametrize("corrupt_binding", [False, True])
def test_atomic_collector_checkpoint_publication_waits_for_every_reader(make_queue, monkeypatch, corrupt_binding):
    fixture = make_queue(credit=False)
    original = fixture.collector("original")
    assert collect_all(original) == 0
    duplicate = fixture.collector("duplicate", select=False)
    publication_lock = threading.RLock()
    save_checkpoint = duplicate.state.save
    def save_under_guard():
        with publication_lock:
            save_checkpoint()
    monkeypatch.setattr(duplicate.state, "save", save_under_guard)

    fetched, release = threading.Event(), threading.Event()
    reading, published, waiting = threading.Event(), threading.Event(), threading.Event()
    queue_thread = []
    class GatedRead(LocalTransport):
        def fetch(self, host, source, destination, **kwargs):
            result = super().fetch(host, source, destination, **kwargs)
            if source == str(fixture.case.episode / "outcome.json"):
                fetched.set()
                assert release.wait(30)
            return result
    def pause_read():
        reading.set()
        assert published.wait(30)
    real_wait = collect.Watcher.wait
    def observe_wait(watcher):
        if queue_thread == [threading.get_ident()]:
            waiting.set()
        return real_wait(watcher)
    monkeypatch.setattr(collect.Watcher, "wait", observe_wait)
    state, runner = fixture.open()
    def run_queue():
        queue_thread.append(threading.get_ident())
        return runner.run()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            delivery = pool.submit(collect_all, duplicate, GatedRead(duplicate.plan))
            try:
                assert fetched.wait(30)
                assert fixture.case.ledger.exists()  # The first reader genuinely credited it.
                # Keep a bad publication observable: ordinary producer rescans
                # must not replace it before the queue can validate its binding.
                with publication_lock:
                    checkpoint = duplicate.root / "checkpoint.json"
                    old_inode = retention.inode(checkpoint.stat())
                    checkpoint_read_action(monkeypatch, checkpoint, pause_read)
                    result = pool.submit(run_queue)
                    assert reading.wait(30)
                    if corrupt_binding:
                        # Publish bad binding bytes through the same atomic protocol;
                        # deferring the old inode must not exempt the new document.
                        replacement = dict(duplicate.state.value, plan_sha256="0" * 64)
                        temporary = duplicate.root / "invalid-checkpoint.tmp"
                        collect.private_write(temporary, pf.encoded(replacement))
                        os.replace(temporary, checkpoint)
                        collect.sync_directory(duplicate.root)
                    else:
                        duplicate.state.save()  # Real producer fsync + os.replace.
                    assert retention.inode(checkpoint.stat()) != old_inode
                    published.set()
                    assert waiting.wait(30)  # The raced read deferred rather than refusing.
                    if corrupt_binding:
                        assert result.result(timeout=30) == 2
                        assert record(state.value, fixture)["reason"] == "collector_checkpoint_binding"
                    else:
                        assert record(state.value, fixture)["phase"] == "waiting"
                        assert not state.value.get("input_refusal")
                    assert fixture.source_exists() and not fixture.operation.exists()
                    assert list((fixture.state_path / "jobs").iterdir()) == []
                release.set()
                assert delivery.result(timeout=60) == 0
                if not corrupt_binding:
                    assert result.result(timeout=120) == 0
                    assert record(state.value, fixture)["phase"] == "complete"
                    binding = json.loads(Path(record(state.value, fixture)["source_binding"]["path"]).read_bytes())
                    assert len(binding["readers"]) == 2
                    assert not fixture.case.episode.exists()
                else:
                    assert fixture.source_exists() and not fixture.operation.exists()
            finally:
                published.set()
                release.set()
    finally:
        state.close()


@pytest.mark.parametrize(("change", "code"), [
    ("in-place", "evidence_changed"), ("ctime-only", "evidence_changed"),
    ("permissions", "evidence_changed"), ("symlink", "collector_checkpoint_unsafe"),
    ("parent", "parent_replaced"), ("renamed", "evidence_changed"),
])
def test_collector_checkpoint_read_rejects_nonpublication_changes(tmp_path, monkeypatch, change, code):
    root = tmp_path / "collector"
    root.mkdir(mode=0o700)
    path = root / "checkpoint.json"
    raw = pf.encoded(dict(progress=1))
    collect.private_write(path, raw)
    before = path.stat()
    def mutate():
        if change == "in-place":
            path.write_bytes(pf.encoded(dict(progress=2)))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1))
        elif change == "ctime-only":
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert path.stat().st_ctime_ns != before.st_ctime_ns
        elif change == "permissions":
            path.chmod(0o644)
        elif change == "symlink":
            target = root / "other.json"
            collect.private_write(target, raw)
            path.unlink()
            path.symlink_to(target)
        elif change == "parent":
            root.rename(tmp_path / "displaced")
            root.mkdir(mode=0o700)
            collect.private_write(path, raw)
        else:
            path.rename(root / "still-linked.json")
            collect.private_write(path, raw)
    checkpoint_read_action(monkeypatch, path, mutate)
    with pytest.raises(pf.Pending, match=code):
        custody._collector_checkpoint(path)


@pytest.mark.parametrize(("raw", "code"), [(b"{", "invalid_json"), (b"[]\n", "document_shape")])
def test_collector_checkpoint_read_rejects_stable_invalid_documents(tmp_path, raw, code):
    root = tmp_path / "collector"
    root.mkdir(mode=0o700)
    path = root / "checkpoint.json"
    collect.private_write(path, raw)
    with pytest.raises(pf.Pending, match=code):
        custody._collector_checkpoint(path)


@pytest.mark.parametrize(("change", "code"), [
    ("spec", "collector_spec_changed"), ("receipt", "collector_receipt_binding"),
    ("settled", "collector_checkpoint_changed"),
])
def test_collector_binding_changes_never_start_custody(make_queue, change, code):
    fixture = make_queue(credit=False)
    reader = fixture.collector()
    assert collect_all(reader) == 0
    state, runner = fixture.open()
    try:
        if change == "spec":
            path = reader.root / "specs" / (fixture.execution + ".json")
            path.write_bytes(path.read_bytes() + b" ")
        elif change == "receipt":
            artifact = reader.state.value["work"][fixture.execution]["result"]["artifact"]
            path = reader.root / artifact / "archive-receipt.json"
            path.write_bytes(path.read_bytes() + b" ")
        else:
            assert runner.scan()[2] is True
            assert record(state.value, fixture)["phase"] == "ready"
            reader.state.value["completion"]["pending_events"] += 1
            reader.state.save()
        assert runner.run() == 2
        assert record(state.value, fixture)["reason"] == code
        assert fixture.source_exists() and not fixture.operation.exists()
        assert list((fixture.state_path / "jobs").iterdir()) == []
    finally:
        state.close()


def test_immutable_evidence_still_rejects_atomic_replace(tmp_path, monkeypatch):
    path, temporary = tmp_path / "evidence.json", tmp_path / "replacement.json"
    collect.private_write(path, pf.encoded(dict(immutable=True)))
    collect.private_write(temporary, path.read_bytes())
    checkpoint_read_action(monkeypatch, path, lambda: os.replace(temporary, path))
    with pytest.raises(pf.Pending, match="evidence_changed"):
        custody.document(path)


def test_duplicate_artifact_is_not_guessed_as_manual_source(make_queue):
    fixture = make_queue()
    manual = dict(fixture.entry["source"])
    reader = fixture.collector()
    assert collect_all(reader) == 0
    code, state = fixture.run()
    assert code == 2 and record(state, fixture)["reason"] == "collector_original_source_required"
    assert fixture.source_exists() and fixture.case.export_path.is_file()
    assert not fixture.operation.exists()
    # A new explicit plan/state, not a retry of the settled refusal, may name
    # the original manual receipts. Its collector barrier still applies.
    fixture.entry["source"] = manual
    fixture.state_path = fixture.root / "explicit-manual-state"
    fixture.publish()
    assert fixture.run()[0] == 0


def test_unaccepted_infrastructure_failure_stays_unscored(make_queue):
    fixture = make_queue(credit=False, infrastructure=True)
    reader = fixture.collector()
    assert collect_all(reader) == 2
    code, state = fixture.run()
    assert code == 0 and record(state, fixture)["phase"] == "ineligible"
    assert state["collectors_settled"] is True
    assert not fixture.case.ledger.exists() and fixture.source_exists() and not fixture.operation.exists()
    checkpoint = json.loads((reader.root / "checkpoint.json").read_bytes())
    assert checkpoint["completion"]["pending_events"] == 0
    assert checkpoint["completion"]["scientific_complete"] is False
    assert checkpoint["work"][fixture.execution]["result"]["event"] == "archived-unscored"


def test_live_source_refusal_is_durable_and_never_retried(make_queue):
    fixture = make_queue(live=True)
    code, state = fixture.run()
    assert code == 2 and record(state, fixture)["phase"] == "blocked"
    assert fixture.source_exists()
    jobs = sorted((fixture.state_path / "jobs").iterdir())
    code, resumed = fixture.run()
    assert code == 2 and sorted((fixture.state_path / "jobs").iterdir()) == jobs
    assert record(resumed, fixture)["diagnostic"] == record(state, fixture)["diagnostic"]
    assert not (fixture.operation / "reclamation.json").exists()


@pytest.mark.parametrize("source", ["postflight", "node_export", "archive_receipt"])
def test_original_source_tampering_is_blocked_before_any_job(make_queue, source):
    fixture = make_queue()
    path = Path(fixture.entry["source"][source])
    path.write_bytes(path.read_bytes() + b" ")
    code, state = fixture.run()
    assert code == 2 and record(state, fixture)["phase"] == "blocked"
    assert fixture.source_exists() and not fixture.operation.exists()
    assert list((fixture.state_path / "jobs").iterdir()) == []


@pytest.mark.parametrize("corruption", ["receipt", "response", "source"])
def test_genuine_retain_then_tampering_never_licenses_reclaim(make_queue, monkeypatch, corruption):
    fixture = make_queue()
    real = custody.run_stage
    def tamper(command, job, lock):
        result = real(command, job, lock)
        if command[3] == "retain":
            if corruption == "receipt":
                path = fixture.operation / "retention.json"
                receipt = json.loads(path.read_bytes())
                receipt["retention_id"] = "other-execution-custody"
                put(path, receipt)
            elif corruption == "response":
                response = json.loads((job / "stdout.json").read_bytes())
                response["result"]["retention_id"] = "other-execution-custody"
                put(job / "stdout.json", response)
            else:
                fixture.case.export_path.write_bytes(fixture.case.export_path.read_bytes() + b" ")
        return result
    monkeypatch.setattr(custody, "run_stage", tamper)
    code, state = fixture.run()
    assert code == 2 and record(state, fixture)["phase"] == "blocked"
    assert fixture.source_exists() and not (fixture.operation / "reclamation.json").exists()
    assert len(list((fixture.state_path / "jobs").iterdir())) == 1


def test_low_space_refusal_is_precise_and_durable(make_queue, monkeypatch):
    fixture = make_queue()
    with monkeypatch.context() as context:
        context.setattr(custody.os, "fstatvfs", lambda _: SimpleNamespace(f_bavail=1, f_frsize=4096))
        code, state = fixture.run()
    assert code == 2 and record(state, fixture)["reason"] == "insufficient_staging_space"
    diagnostic = json.loads(Path(record(state, fixture)["diagnostic"]["path"]).read_bytes())
    assert "available=4096" in diagnostic["reason"]["detail"] and "required=" in diagnostic["reason"]["detail"]
    assert fixture.source_exists() and not fixture.operation.exists()
    assert fixture.run()[0] == 2
    assert list((fixture.state_path / "jobs").iterdir()) == []


def test_restart_after_local_eviction_uses_only_local_revalidation(make_queue, monkeypatch):
    fixture = make_queue()
    assert fixture.run()[0] == 0
    assert not fixture.case.export_path.exists()
    before = {p.name: p.read_bytes() for p in fixture.operation.glob("*.json")}
    stages = []
    real = custody.run_stage
    def observe(command, job, lock):
        stages.append(command[3])
        return real(command, job, lock)
    monkeypatch.setattr(custody, "run_stage", observe)
    code, state = fixture.run()
    assert code == 0 and stages == ["reclaim-local"]
    assert record(state, fixture)["restart_validation"] is True
    assert {p.name: p.read_bytes() for p in fixture.operation.glob("*.json")} == before


@pytest.mark.parametrize("finish_record", ["process", "receipt-only", "partial-stdout"])
def test_completed_local_eviction_recovers_lost_queue_checkpoint(make_queue, finish_record):
    fixture = make_queue()
    state, runner = fixture.open()
    try:
        snapshots, rows, settled = runner.scan()
        assert settled
        for stage in custody.STAGES:
            runner.guard_source(fixture.execution, snapshots, rows)
            assert record(state.value, fixture)["stage"] == stage
            job = retention.new_directory(state.root / "jobs", uuid.uuid4().hex)
            command = runner.command(fixture.execution)
            state.transition(fixture.execution, "running", job=str(job))
            custody.run_stage(command, job, state.lock)
            if stage != "reclaim-local":
                runner.finish_job(fixture.execution, job)
                assert record(state.value, fixture)["phase"] == "ready"
            elif finish_record != "process":
                (job / "process.json").unlink()
                if finish_record == "receipt-only":
                    (job / "stdout.json").unlink()
                else:
                    (job / "stdout.json").write_bytes(b'{"status":"compl')
            # For the last real completed subprocess, deliberately do not call
            # finish_job: simulate losing the controller before its checkpoint.
    finally:
        state.close()
    assert not fixture.case.export_path.exists()
    code, resumed = fixture.run()
    assert code == 0 and record(resumed, fixture)["phase"] == "complete"
    if finish_record == "process":
        assert record(resumed, fixture)["restart_validation"] is True
    else:
        assert record(resumed, fixture)["interrupted_completion"] is True


@pytest.mark.parametrize("target", ["retention.json", "reclamation.json", "local-copy-proof.json", "local-copy-reclamation.json"])
def test_restart_rejects_receipt_tampering_without_replaying_cleanup(make_queue, target):
    fixture = make_queue()
    assert fixture.run()[0] == 0
    archive = pf.hash_file(fixture.case.archive_path)
    path = fixture.operation / target
    path.write_bytes(path.read_bytes() + b" ")
    jobs = sorted((fixture.state_path / "jobs").iterdir())
    code, state = fixture.run()
    assert code == 2 and record(state, fixture)["phase"] == "blocked"
    assert sorted((fixture.state_path / "jobs").iterdir()) == jobs
    assert pf.hash_file(fixture.case.archive_path) == archive


@pytest.mark.parametrize("change", ["study", "scope", "node-parent", "wildcard"])
def test_authorization_must_match_exact_study_and_scope(make_queue, change):
    fixture = make_queue()
    if change == "study":
        fixture.auth["study_root"] = str(fixture.root.parent / "other-study")
    elif change == "scope":
        fixture.auth["scope"]["redundant_controller_large_copies"] = False
    elif change == "node-parent":
        fixture.auth["node_work_parent"] = "/dev/shm/another-study"
    else:
        fixture.auth["wildcard_deletion_allowed"] = True
    put(fixture.auth_path, fixture.auth)
    with pytest.raises(pf.Pending, match="authorization_"):
        custody.load_plan(fixture.plan_path)
    assert fixture.source_exists() and not fixture.operation.exists()


def test_changed_plan_and_unrelated_existing_state_are_not_adopted(make_queue):
    fixture = make_queue(credit=False)
    fixture.state_path.mkdir(mode=0o700)
    (fixture.state_path / "unrelated").write_text("preserve")
    with pytest.raises(pf.Pending, match="state_not_new_or_resumable"):
        fixture.open()
    fixture.state_path = fixture.root / "new-state"
    assert fixture.run()[0] == 0
    fixture.plan_path.write_bytes(fixture.plan_path.read_bytes() + b" ")
    with pytest.raises(pf.Pending, match="checkpoint_plan_binding"):
        fixture.open()
    assert (fixture.root / "custody-state" / "unrelated").read_text() == "preserve"


@pytest.mark.parametrize("number", [errno.EMFILE, errno.ENFILE, errno.ENOSPC])
def test_exhausted_inotify_uses_existing_completion_fallback(make_queue, monkeypatch, number):
    fixture = make_queue()
    def exhausted(_):
        ctypes.set_errno(number)
        return -1
    libc = SimpleNamespace(inotify_init1=exhausted, inotify_add_watch=lambda *_: -1)
    monkeypatch.setattr(collect.ctypes, "CDLL", lambda *_, **__: libc)
    code, state = fixture.run()
    assert code == 0 and record(state, fixture)["phase"] == "complete"
    assert state["watcher"]["mode"] == "timed-rescan" and state["watcher"]["resource_errno"] == number


def test_cli_is_finite_fixed_scope_and_never_scores_missing_entries(make_queue, capsys):
    fixture = make_queue(credit=False)
    assert custody.main(["--plan", str(fixture.plan_path), "--state", str(fixture.state_path), "--concurrency", "1"]) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["schema"] == "t3-custody-completion-v1"
    assert result["executions"]["ineligible"] == [fixture.execution]
    assert result["accepted_ledger_modified"] is False and result["scientific_credit_claimed"] is False
    assert not fixture.case.ledger.exists() and fixture.source_exists()
