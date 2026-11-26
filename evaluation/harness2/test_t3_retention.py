"""Isolated retention contracts: real tar/GPG and the production node endpoint.

No model, simulator, gateway server, scheduler, SSH host or live study is used.
The only transport substitute dispatches to the actual node operation in-process;
the CLI test also exercises its stdio protocol in real subprocesses. Test source
and archives are fresh private temporary trees, including a small /dev/shm tree.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import pytest

from evaluation.harness2 import t3_postflight as pf, t3_retention as retention
from evaluation.harness2.test_t3_postflight import EpisodeFixture, encryption, put


class EndpointTransport:
    """Exercise the same node handler, filesystem guards and receipt publication."""

    def __init__(self, cfg, operation):
        self.cfg, self.operation = cfg, operation

    def call(self, action, request, ciphertext=None):
        if ciphertext is None:
            return retention.node_action(action, request, io.BytesIO())
        with Path(ciphertext).open("rb") as stream:
            return retention.node_action(action, request, stream)


@pytest.fixture
def make_attempt(tmp_path, encryption):
    if not Path("/dev/shm").is_dir() or not os.access("/dev/shm", os.W_OK):
        pytest.skip("The production reclaim contract requires a private /dev/shm source")
    workspaces = []

    def make(*, success=False, supervisor="stopped", timeout=False):
        root = tmp_path / ("case-" + str(len(workspaces)))
        workspace = tempfile.TemporaryDirectory(prefix="t3-retention-test-", dir="/dev/shm")
        workspaces.append(workspace)
        work = Path(workspace.name)
        case = EpisodeFixture(root, encryption, success=success, timeout=timeout)
        case.episode.rmdir()
        case.episode = work / "episode"
        case.episode.mkdir(mode=0o700)
        case.docs["worker-launch.json"]["cwd"] = str(case.episode)
        if supervisor != "unknown":
            case.docs["supervisor.json"]["runtime"] = dict(host=os.uname().nodename,
                                                          pid=os.getpid() if supervisor == "live" else 2147483646)
        case.materialize()
        outcome, receipt = case.verify()
        case.credit(outcome, receipt)
        controller = root / "retained"
        controller.mkdir(mode=0o700)
        node_receipts = root / "node-receipts"
        node_receipts.mkdir(mode=0o700)
        cfg = dict(schema="t3-retention-config-v1", case_id=case.spec["case"]["case_id"],
                   execution_id=case.spec["execution_id"], retention_id="execution-1-wire-1",
                   accepted=str(case.ledger), postflight=str(case.receipt_path), node_export=str(case.export_path),
                   archive_receipt=str(case.archive_receipt), gateway_root=str(case.gateway),
                   controller_parent=str(controller), controller_keyring=str(encryption[0]), recipient=encryption[1],
                   ssh_prefix=["ssh", "-T", "-o", "BatchMode=yes"], ssh_host="fixture.invalid",
                   node_python=sys.executable, node_tool=str(Path(retention.__file__).absolute()),
                   episode=str(case.episode), node_work_parent=str(work), node_archive_parent=str(root / "archives"),
                   node_receipts_parent=str(node_receipts), node_archive_receipt=str(case.archive_receipt))
        return SimpleNamespace(case=case, cfg=cfg, work=work, root=root,
                               operation=controller / cfg["retention_id"], keyring=encryption[0])

    yield make
    for workspace in workspaces:
        workspace.cleanup()


def retain(attempt):
    return retention.retain(attempt.cfg, transport_factory=EndpointTransport)


def reclaim(attempt):
    return retention.reclaim(attempt.cfg, transport_factory=EndpointTransport)


def raw_source(attempt):
    return attempt.case.gateway / "raw" / attempt.cfg["execution_id"]


def decrypted_files(path, keyring):
    raw = subprocess.run(["gpg", "--homedir", str(keyring), "--batch", "--decrypt", str(path)],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        return {member.name.removeprefix("./"): archive.extractfile(member).read()
                for member in archive if member.isfile()}


@pytest.mark.parametrize("success", [False, True])
def test_retention_and_explicit_scoped_reclamation(make_attempt, success):
    attempt = make_attempt(success=success)
    case = attempt.case
    ledger_before = case.ledger.read_bytes()
    source_archive_before = case.archive_path.read_bytes()
    raw_before = {path.relative_to(raw_source(attempt)).as_posix(): path.read_bytes()
                  for path in raw_source(attempt).rglob("*") if path.is_file()}
    failed_raw = case.gateway / "raw" / "failed-upstream-502-a2"
    failed_raw.mkdir()
    (failed_raw / "response.body").write_bytes(b"upstream bridge 502")
    failed_node = attempt.work / "failed-upstream-502-a2"
    failed_node.mkdir()
    (failed_node / "outcome.json").write_bytes(b'{"status":"infrastructure_error"}\n')
    outside = case.root / "absent-external-source"
    outside.mkdir()
    (outside / "input.bin").write_bytes(b"immutable runtime/input sentinel")

    receipt = retain(attempt)
    assert receipt["binding"]["status"] == "valid"
    assert receipt["binding"]["environment_success"] is success
    assert receipt["source_deleted"] is False
    assert case.episode.is_dir() and raw_source(attempt).is_dir()
    assert (attempt.operation / "bundle").is_dir()  # No source or staging deletion by default.
    assert case.ledger.read_bytes() == ledger_before
    ciphertext = Path(receipt["node_transfer"]["archive"])
    assert pf.hash_file(ciphertext) == receipt["wire"]["ciphertext"]
    assert receipt["wire"]["controller_restoration"]["archive_sha256"] == pf.hash_file(ciphertext)["sha256"]
    decoded = decrypted_files(ciphertext, attempt.keyring)
    for name, raw in raw_before.items():
        assert decoded["raw/" + attempt.cfg["execution_id"] + "/" + name] == raw
    index = pf.parse(decoded["gateway-index.json"], "gateway index")
    assert pf.same(index, receipt["gateway"])
    assert decoded["gateway-journal.jsonl"] == pf.unblob(receipt["gateway"]["journal"], "journal")
    assert decoded["node-export.json"] == case.export_path.read_bytes()
    immutable_before = (attempt.operation / "retention.json").read_bytes()

    done = reclaim(attempt)
    assert done["node_source_deleted"] is True and done["gateway_source_deleted"] is True
    assert not case.episode.exists() and not raw_source(attempt).exists()
    assert not (attempt.operation / "bundle").exists()
    assert (attempt.operation / "reclamation-intent.json").is_file()
    assert (attempt.operation / "retention.json").read_bytes() == immutable_before
    assert case.ledger.read_bytes() == ledger_before
    assert case.archive_path.read_bytes() == source_archive_before
    assert (failed_raw / "response.body").read_bytes() == b"upstream bridge 502"
    assert (failed_node / "outcome.json").is_file()
    assert (outside / "input.bin").read_bytes() == b"immutable runtime/input sentinel"
    assert ciphertext.is_file() and case.archive_receipt.is_file()
    assert reclaim(attempt) == done
    assert retain(attempt) == receipt
    assert decrypted_files(ciphertext, attempt.keyring) == decoded


def test_policy_timeout_receipts_remain_replayable_not_rejected_as_pending(make_attempt):
    attempt = make_attempt(timeout=True)
    receipt = retain(attempt)
    assert receipt["gateway"]["requests"][0]["policy_deadline_exchange"] is True
    assert receipt["binding"]["environment_success"] is False
    assert reclaim(attempt)["gateway_source_deleted"] is True


@pytest.mark.parametrize("field,value", [
    ("case_id", "different-case"), ("execution_id", "failed-upstream-502-a2"),
    ("execution_id", "../execution-1"), ("retention_id", "../escape"),
    ("node_work_parent", "/tmp"), ("recipient", "A" * 40),
])
def test_wrong_ids_parent_and_recipient_refuse_without_removal(make_attempt, field, value):
    attempt = make_attempt()
    attempt.cfg[field] = value
    with pytest.raises((pf.Pending, OSError)):
        retain(attempt)
    assert attempt.case.episode.is_dir()
    assert (attempt.case.gateway / "raw" / "execution-1").is_dir()


@pytest.mark.parametrize("field", ["episode", "node_archive_parent", "node_archive_receipt", "postflight", "node_export", "archive_receipt"])
def test_wrong_source_and_receipt_paths_fail_closed(make_attempt, field):
    attempt = make_attempt()
    attempt.cfg[field] += "-wrong"
    with pytest.raises((pf.Pending, OSError)):
        retain(attempt)
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()


@pytest.mark.parametrize("value", [1, 0, "false", None])
def test_accepted_outcome_requires_genuine_bool(make_attempt, value):
    attempt = make_attempt()
    accepted = pf.parse(attempt.case.ledger.read_bytes(), "accepted")
    accepted["environment_success"] = value
    put(attempt.case.ledger, accepted)
    with pytest.raises(pf.Pending, match="not_accepted"):
        retain(attempt)
    assert not attempt.operation.exists()


@pytest.mark.parametrize("which", ["postflight", "node_export", "archive_receipt", "outcome", "evidence", "ciphertext", "frame", "extra"])
def test_original_receipt_source_and_ciphertext_hashes_are_bound(make_attempt, which):
    attempt = make_attempt()
    path = {"postflight": attempt.case.receipt_path, "node_export": attempt.case.export_path,
            "archive_receipt": attempt.case.archive_receipt, "outcome": attempt.case.episode / "outcome.json",
            "evidence": attempt.case.episode / "evidence.json", "ciphertext": attempt.case.archive_path,
            "frame": attempt.case.episode / "frame.bin", "extra": attempt.case.episode / "unindexed.bin"}[which]
    path.write_bytes((path.read_bytes() if path.exists() else b"") + b" ")
    with pytest.raises(pf.Pending):
        retain(attempt)
    assert not (attempt.operation / "retention.json").exists()
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()


@pytest.mark.parametrize("body", ["request.body", "response.body", "receipt.json"])
def test_changed_model_wire_receipts_or_body_refuse(make_attempt, body):
    attempt = make_attempt()
    path = raw_source(attempt) / "request-1" / body
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(pf.Pending, match="gateway_.*binding"):
        retain(attempt)
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()


def append_journal(attempt, execution, event="request_started"):
    with (attempt.case.gateway / "requests.jsonl").open("ab") as stream:
        stream.write(pf.encoded(dict(execution_id=execution, request_id="additional-request", event=event)))


def test_pending_execution_request_refuses_retention(make_attempt):
    attempt = make_attempt()
    append_journal(attempt, attempt.cfg["execution_id"])
    with pytest.raises(pf.Pending, match="gateway_pending_or_changed"):
        retain(attempt)
    assert not (attempt.operation / "retention.json").exists()
    assert raw_source(attempt).is_dir()


def test_unrelated_model_traffic_does_not_invalidate_selected_journal(make_attempt):
    attempt = make_attempt()

    class OtherTraffic(EndpointTransport):
        def call(self, action, request, ciphertext=None):
            if action in {"install", "verify", "reclaim"}:
                append_journal(attempt, "unrelated-execution")
            return super().call(action, request, ciphertext)

    original = retention.gateway_snapshot(attempt.cfg, retention.load_acceptance(attempt.cfg))
    receipt = retention.retain(attempt.cfg, transport_factory=OtherTraffic)
    assert receipt["gateway"] == original
    assert retention.reclaim(attempt.cfg, transport_factory=OtherTraffic)["gateway_source_deleted"] is True
    assert b"unrelated-execution" in (attempt.case.gateway / "requests.jsonl").read_bytes()


@pytest.mark.parametrize("state,reason", [("live", "owner_still_running"), ("unknown", "unknown_supervisor_ownership")])
def test_live_or_unknown_supervisor_refuses(make_attempt, state, reason):
    attempt = make_attempt(supervisor=state)
    with pytest.raises(pf.Pending, match=reason):
        retain(attempt)
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()


def test_live_worker_start_identity_is_checked(make_attempt):
    attempt = make_attempt()
    exported = json.loads(attempt.case.export_path.read_bytes())
    stat_text = Path(f"/proc/{os.getpid()}/stat").read_text()
    ticks = int(stat_text[stat_text.rfind(")") + 2:].split()[19])
    worker = pf.parse(pf.unblob(exported["files"]["worker.json"], "worker"), "worker")
    worker["runtime"]["pid"] = os.getpid()
    exported["files"]["worker.json"] = pf.blob(pf.encoded(worker))
    exported["files"]["owned-processes.json"] = pf.blob(pf.encoded(dict(
        observed=[dict(pid=os.getpid(), start_ticks=ticks)], remaining=[])))
    with pytest.raises(pf.Pending, match="owner_still_running"):
        retention.supervisor_stopped(exported)


@pytest.mark.parametrize("which", ["gateway", "node", "pending", "node-ciphertext", "wire-ciphertext"])
def test_reclaim_rechecks_changed_source_pending_and_both_archives(make_attempt, which):
    attempt = make_attempt()
    receipt = retain(attempt)
    if which == "pending":
        append_journal(attempt, attempt.cfg["execution_id"])
    else:
        path = {"gateway": raw_source(attempt) / "request-1" / "request.body",
                "node": attempt.case.episode / "frame.bin", "node-ciphertext": attempt.case.archive_path,
                "wire-ciphertext": Path(receipt["node_transfer"]["archive"])}[which]
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(pf.Pending):
        reclaim(attempt)
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()
    assert not (attempt.operation / "reclamation.json").exists()


def test_conflicting_node_destination_is_not_overwritten_and_errors_retained(make_attempt):
    attempt = make_attempt()
    destination = Path(attempt.cfg["node_archive_parent"]) / attempt.cfg["retention_id"]
    destination.mkdir(mode=0o700)
    (destination / "sentinel").write_bytes(b"not ours")
    with pytest.raises(FileExistsError):
        retain(attempt)
    assert (destination / "sentinel").read_bytes() == b"not ours"
    assert (attempt.operation / "bundle").is_dir()
    assert list(attempt.operation.glob("*.tar.gpg"))
    assert not (attempt.operation / "retention.json").exists()
    assert raw_source(attempt).is_dir()


def test_bad_partial_transfer_is_kept_never_published(make_attempt):
    attempt = make_attempt()
    acceptance = retention.load_acceptance(attempt.cfg)
    expected = b"complete ciphertext bytes"
    request = dict(retention.request_for(attempt.cfg, acceptance),
                   ciphertext=dict(sha256=pf.sha(expected), bytes=len(expected)), gateway_sha256="a" * 64)
    with pytest.raises(pf.Pending, match="ciphertext_hash_mismatch"):
        retention.node_action("install", request, io.BytesIO(expected[:5]))
    destination = Path(attempt.cfg["node_archive_parent"]) / attempt.cfg["retention_id"]
    assert (destination / "gateway.tar.gpg.partial").read_bytes() == expected[:5]
    assert not (destination / "gateway.tar.gpg").exists()
    assert not (destination / "transfer.json").exists()
    assert attempt.case.episode.is_dir()


def test_missing_original_member_proof_blocks_reclamation(make_attempt):
    attempt = make_attempt()
    receipt = retain(attempt)
    del receipt["wire"]["expected_members_sha256"]
    put(attempt.operation / "retention.json", receipt)
    with pytest.raises(pf.Pending, match="Missing original-member verification"):
        reclaim(attempt)
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()
    assert not (attempt.operation / "reclamation-intent.json").exists()


def test_receipts_are_atomic_immutable_and_idempotent(make_attempt):
    attempt = make_attempt()
    first = retain(attempt)
    before = (attempt.operation / "retention.json").read_bytes()
    assert retain(attempt) == first
    assert (attempt.operation / "retention.json").read_bytes() == before
    with pytest.raises(pf.Pending, match="immutable_output_conflict"):
        retention.publish(attempt.operation / "retention.json", {"changed": True})
    assert (attempt.operation / "retention.json").read_bytes() == before
    assert not list(attempt.operation.glob(".retention.json.*.partial"))


@pytest.mark.parametrize("kind", ["root-link", "body-link", "body-hardlink", "traversal", "metadata-in-source", "overlap"])
def test_symlinks_traversal_and_protected_parents_refuse(make_attempt, kind):
    attempt = make_attempt()
    body = raw_source(attempt) / "request-1" / "request.body"
    outside = attempt.root / "outside-body"
    outside.write_bytes(body.read_bytes())
    if kind == "root-link":
        alias = attempt.root / "gateway-alias"
        alias.symlink_to(attempt.case.gateway, target_is_directory=True)
        attempt.cfg["gateway_root"] = str(alias)
    elif kind in {"body-link", "body-hardlink"}:
        body.unlink()
        if kind == "body-link":
            body.symlink_to(outside)
        else:
            os.link(outside, body)
    elif kind == "traversal":
        attempt.cfg["episode"] = str(attempt.case.episode) + "/../episode"
    elif kind == "metadata-in-source":
        attempt.cfg["accepted"] = str(raw_source(attempt) / "accepted.jsonl")
    else:
        attempt.cfg["node_receipts_parent"] = str(attempt.case.episode)
    with pytest.raises((OSError, pf.Pending)):
        retain(attempt)
    assert attempt.case.episode.is_dir()
    assert outside.read_bytes()


def test_pinned_parent_replacement_refuses_even_identical_contents(tmp_path):
    parent = tmp_path / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    with retention.Directory(child) as pinned:
        parent.rename(tmp_path / "old-parent")
        (parent / "child").mkdir(parents=True)
        with pytest.raises(pf.Pending, match="parent_replaced"):
            pinned.check()
    assert (tmp_path / "old-parent" / "child").is_dir()
    assert child.is_dir()


@pytest.mark.parametrize("fault", ["truncate", "replace", "extra", "missing"])
def test_staging_only_corruption_never_publishes_retention(make_attempt, monkeypatch, fault):
    attempt = make_attempt()
    original_copy = retention.copy_gateway
    original_body = raw_source(attempt) / "request-1" / "request.body"
    original_bytes = original_body.read_bytes()

    def corrupt_staging(cfg, gateway, bundle):
        original_copy(cfg, gateway, bundle)
        staged = bundle / "raw" / cfg["execution_id"] / "request-1" / "request.body"
        if fault == "truncate":
            staged.write_bytes(staged.read_bytes()[:-1])
        elif fault == "replace":
            raw = staged.read_bytes()
            staged.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        elif fault == "extra":
            staged.with_name("unindexed.body").write_bytes(b"not in the original gateway tree")
        else:
            staged.unlink()

    monkeypatch.setattr(retention, "copy_gateway", corrupt_staging)
    with pytest.raises(pf.Pending, match="staging_source_mismatch"):
        retain(attempt)
    assert original_body.read_bytes() == original_bytes
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()
    assert not (attempt.operation / "retention.json").exists()
    assert not (Path(attempt.cfg["node_archive_parent"]) / attempt.cfg["retention_id"]).exists()
    assert (attempt.operation / "bundle").is_dir()


def test_changed_gateway_directory_identity_during_transfer_blocks(make_attempt):
    attempt = make_attempt()

    class ReplaceGateway(EndpointTransport):
        def call(self, action, request, ciphertext=None):
            result = super().call(action, request, ciphertext)
            if action == "install":
                original = raw_source(attempt)
                saved = original.with_name("old-execution")
                original.rename(saved)
                shutil.copytree(saved, original)
            return result

    with pytest.raises(pf.Pending, match="source_changed"):
        retention.retain(attempt.cfg, transport_factory=ReplaceGateway)
    assert attempt.case.episode.is_dir() and raw_source(attempt).is_dir()
    assert not (attempt.operation / "retention.json").exists()


def test_node_public_key_export_never_exports_secret_material(make_attempt):
    attempt = make_attempt()
    attempt.cfg["node_public_keyring"] = str(attempt.keyring)
    receipt = retain(attempt)
    public_keyring = attempt.operation / "public-keyring"
    result = subprocess.run(["gpg", "--homedir", str(public_keyring), "--batch", "--with-colons", "--list-secret-keys"],
                            check=True, capture_output=True, text=True)
    assert not any(line.startswith(("sec:", "ssb:")) for line in result.stdout.splitlines())
    assert receipt["node_transfer"]["recipient"] == attempt.cfg["recipient"]
    assert receipt["wire"]["controller_restoration"]["verified_files"] > 0


def test_full_cli_and_real_stdio_transport(make_attempt, capsys):
    attempt = make_attempt()
    # An isolated local SSH-convention adapter: receives host, then the quoted
    # remote command. It invokes the real _node endpoint, not a synthetic reply.
    adapter = attempt.root / "local_transport.py"
    adapter.write_text("import subprocess, sys\nassert sys.argv[1] == 'fixture.invalid'\n"
                       "raise SystemExit(subprocess.call(sys.argv[2], shell=True))\n")
    attempt.cfg["ssh_prefix"] = [sys.executable, str(adapter)]
    config_path = attempt.root / "retention-config.json"
    put(config_path, attempt.cfg)
    assert retention.main(["retain", "--config", str(config_path)]) == 0
    retained = json.loads(capsys.readouterr().out)
    assert retained["status"] == "complete" and retained["result"]["source_deleted"] is False
    assert raw_source(attempt).is_dir()
    assert retention.main(["reclaim", "--config", str(config_path)]) == 0
    reclaimed = json.loads(capsys.readouterr().out)
    assert reclaimed["status"] == "complete" and reclaimed["result"]["gateway_source_deleted"] is True
    assert not raw_source(attempt).exists() and not attempt.case.episode.exists()


def test_cli_refusal_reports_no_credit_or_replay(make_attempt, capsys):
    attempt = make_attempt()
    attempt.cfg["execution_id"] = "unaccepted-failed-attempt"
    config_path = attempt.root / "retention-config.json"
    put(config_path, attempt.cfg)
    assert retention.main(["reclaim", "--config", str(config_path)]) == 2
    failure = json.loads(capsys.readouterr().out)
    assert failure["status"] == "blocked" and failure["model_replay_allowed"] is False
    assert failure["scientific_credit_claimed"] is False
    assert attempt.case.episode.is_dir()


def test_mount_fence_rejects_mount_roots_without_modification(tmp_path):
    with retention.Directory("/") as root:
        with pytest.raises(pf.Pending, match="unsafe_source_mount"):
            retention.reject_mounts(root.fd)
    with retention.Directory(tmp_path) as ordinary:
        retention.reject_mounts(ordinary.fd)
