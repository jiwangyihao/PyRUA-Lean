#!/usr/bin/env python3
"""Finite, explicitly authorized T3 data custody; never schedule scientific work.

CLI: t3_custody_queue.py --plan FILE --state NEW_OR_IDENTICAL_STATE --concurrency N

The t3-custody-plan-v1 document names study_root, authorization, accepted,
controller_python, retention_tool, defaults, collectors and entries. Defaults
are the retention configuration's gateway_root, controller_parent,
controller_keyring, recipient, ssh_prefix, node_tool, node_work_parent,
node_archive_parent and node_receipts_parent (optional node_public_keyring).
Collectors are {plan, state} pairs. Each entry explicitly names execution_id,
case_id, retention_id, ssh_host, node_python, episode and source. A manual source
names postflight, node_export, archive_receipt and node_archive_receipt; a
collector source names one listed state directory. No paths are discovered by
searching artifacts, no cases/resources are generated, and no ledger is written.

All listed collectors must durably finish their reader work before any custody
job starts. An active checkpoint replaced during a pinned read remains not-ready
until the next watcher scan; settled checkpoints are bound against later changes.
Missing acceptance remains ineligible, including when a collector reports zero
pending events. Accepted valid failures are eligible. Each bounded job invokes
only retain, reclaim, or reclaim-local, in that order. Failures are durable and
never automatically retried. Reopening identical state validates completed local
eviction through reclaim-local without needing evicted copies.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import queue
import signal
import stat
import subprocess
import sys
from types import SimpleNamespace
import uuid

try:
    from evaluation.harness2 import t3_collect as collect, t3_postflight as pf, t3_retention as retention
except ModuleNotFoundError:
    import t3_collect as collect
    import t3_postflight as pf
    import t3_retention as retention


DEFAULTS = {"gateway_root", "controller_parent", "controller_keyring", "recipient", "ssh_prefix",
            "node_tool", "node_work_parent", "node_archive_parent", "node_receipts_parent"}
SOURCE_FILES = ("postflight", "node_export", "archive_receipt")
STAGES = ("retain", "reclaim", "reclaim-local")
RECEIPTS = {"retain": "retention.json", "reclaim": "reclamation.json",
            "reclaim-local": "local-copy-reclamation.json"}
MINIMUM_FREE_BYTES = 1024 ** 3
SPACE_MARGIN_BYTES = 64 * 1024 ** 2
STAGE_TIMEOUT_SECONDS = 1800


def require(condition, code, detail="Custody queue contract refused"):
    pf.require(condition, code, detail)


def document(path):
    raw = pf.read_bytes(path)
    value = pf.parse(raw, str(path))
    require(isinstance(value, dict), "document_shape", str(path))
    return value, pf.sha(raw)


def file_ref(path):
    return dict(path=str(path), **pf.hash_file(path))


def disjoint(a, b):
    a, b = Path(a), Path(b)
    return a != b and not a.is_relative_to(b) and not b.is_relative_to(a)


def authorization(value):
    path = retention.under(value["authorization"], value["study_root"])
    auth, digest = document(path)
    require(auth.get("schema") == "t3-evidence-storage-authorization-v1"
            and auth.get("study_root") == value["study_root"]
            and auth.get("user_response", {}).get("evidence_storage") == "accepted_verified_reclaim",
            "authorization_binding", str(path))
    require(auth.get("wildcard_deletion_allowed") is False
            and auth.get("model_or_provider_or_budget_changes_authorized") is False,
            "authorization_scope", "No wildcard deletion or scientific changes")
    scope = auth.get("scope", {})
    require(all(scope.get(key) is True for key in (
        "accepted_cases_only", "complete_encrypted_custody_and_original_byte_verification_required",
        "plaintext_workspaces", "redundant_controller_large_copies")), "authorization_scope")
    for key in ("node_work_parent", "node_archive_parent"):
        require(auth.get(key) == value["defaults"][key], "authorization_binding", key)
    return digest


@dataclass(frozen=True)
class Plan:
    path: Path
    value: dict
    sha256: str
    authorization_sha256: str
    tool_sha256: str
    collectors: dict
    entries: dict


def load_plan(path):
    path = retention.absolute(str(Path(path).absolute()))
    value, digest = document(path)
    require(value.get("schema") == "t3-custody-plan-v1", "custody_plan_schema")
    for key in ("study_root", "authorization", "accepted", "controller_python", "retention_tool"):
        retention.absolute(value.get(key))
    with retention.Directory(value["study_root"], owned=True):
        pass
    defaults = value.get("defaults")
    require(isinstance(defaults, dict) and DEFAULTS <= defaults.keys()
            and defaults.keys() <= DEFAULTS | {"node_public_keyring"}, "custody_defaults")
    for key in DEFAULTS - {"recipient", "ssh_prefix"}:
        retention.absolute(defaults[key])
    for key in ("gateway_root", "controller_parent"):
        retention.under(defaults[key], value["study_root"])
        with retention.Directory(defaults[key], owned=True):
            pass
    retention.under(value["accepted"], value["study_root"])
    auth_digest = authorization(value)
    tool_digest = pf.hash_file(value["retention_tool"])["sha256"]
    require(tool_digest == pf.hash_file(Path(retention.__file__).absolute())["sha256"],
            "retention_tool_binding", "Use the existing retention implementation, not an arbitrary job")
    require(isinstance(value.get("collectors"), list) and isinstance(value.get("entries"), list), "custody_plan_shape")
    collectors = {}
    for descriptor in value["collectors"]:
        require(isinstance(descriptor, dict) and set(descriptor) == {"plan", "state"}, "collector_descriptor")
        state = str(retention.under(descriptor["state"], value["study_root"]))
        plan_path = retention.under(descriptor["plan"], value["study_root"])
        require(state not in collectors, "duplicate_collector")
        with retention.Directory(state, owned=True):
            pass
        source_plan = collect.load_plan(plan_path)
        for key, expected in (("study_root", value["study_root"]), ("accepted", value["accepted"]),
                              ("gateway_root", defaults["gateway_root"]),
                              ("node_archives", defaults["node_archive_parent"]),
                              ("node_receipts", defaults["node_receipts_parent"])):
            require(source_plan.value[key] == expected, "collector_plan_binding", key)
        collectors[state] = (plan_path, source_plan)
    entries, retention_ids, sources = {}, set(), set()
    for entry in value["entries"]:
        require(isinstance(entry, dict) and set(entry) == {
            "execution_id", "case_id", "retention_id", "ssh_host", "node_python", "episode", "source"}, "entry_shape")
        execution = retention.token(entry["execution_id"])
        for key in ("case_id", "retention_id"):
            retention.token(entry[key])
        require(execution not in entries and entry["retention_id"] not in retention_ids
                and (entry["ssh_host"], entry["episode"]) not in sources, "duplicate_entry")
        source = entry["source"]
        require(isinstance(source, dict), "source_descriptor")
        if source.get("kind") == "manual":
            require(set(source) == {"kind", *SOURCE_FILES, "node_archive_receipt"}, "manual_source_descriptor")
            for key in SOURCE_FILES:
                retention.under(source[key], value["study_root"])
            fields = {key: source[key] for key in (*SOURCE_FILES, "node_archive_receipt")}
        else:
            require(source.get("kind") == "collector" and set(source) == {"kind", "state"}
                    and source.get("state") in collectors, "collector_source_descriptor")
            cp = collectors[source["state"]][1]
            require(execution in cp.attempts, "collector_execution_missing", execution)
            # These syntactic paths only validate the common configuration. The
            # actual artifact and original remote receipt come from settled work.
            fields = {key: str(Path(source["state"]) / (key + ".json")) for key in SOURCE_FILES}
            fields["node_archive_receipt"] = str(Path(defaults["node_receipts_parent"]) / (execution + ".json"))
        cfg = dict(defaults, **{key: entry[key] for key in entry if key != "source"}, **fields,
                   accepted=value["accepted"], schema="t3-retention-config-v1")
        retention.config(cfg)
        for _, cp in collectors.values():
            for other_execution, attempt in cp.attempts.items():
                worker = cp.workers[attempt["worker_id"]]
                if other_execution != execution:
                    require((worker["ssh_host"], attempt["node_out"]) != (entry["ssh_host"], entry["episode"]),
                            "collector_source_alias", other_execution)
                    continue
                runtime = attempt["spec_value"]["runtime"]
                require(attempt["case_id"] == entry["case_id"] and attempt["node_out"] == entry["episode"]
                        and worker["ssh_host"] == entry["ssh_host"]
                        and runtime.get("host_python", runtime.get("python")) == entry["node_python"],
                        "collector_entry_binding", execution)
        entries[execution] = entry
        retention_ids.add(entry["retention_id"])
        sources.add((entry["ssh_host"], entry["episode"]))
    return Plan(path, value, digest, auth_digest, tool_digest, collectors, entries)


def accepted_rows(plan):
    rows = collect.accepted_cases(plan)
    require(len({row["execution_id"] for row in rows.values()}) == len(rows), "accepted_execution_conflict")
    return rows


def _collector_checkpoint(path):
    """Read one published inode; only a demonstrated unlink/replacement can wait."""
    def unchanged(left, right):
        require((left.st_size, left.st_mtime_ns, left.st_mode, left.st_uid, left.st_gid) ==
                (right.st_size, right.st_mtime_ns, right.st_mode, right.st_uid, right.st_gid),
                "evidence_changed", str(path))
        # Atomic replacement unlinks the open inode, changing ctime but not its
        # bytes. A ctime change without that link transition is still corruption.
        require((left.st_ctime_ns, left.st_nlink) == (right.st_ctime_ns, right.st_nlink)
                or (left.st_nlink == 1 and right.st_nlink == 0), "evidence_changed", str(path))

    def safe(info):
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and not info.st_mode & 0o077 and info.st_nlink in {0, 1},
                "collector_checkpoint_unsafe", str(path))

    with retention.Directory(path.parent, owned=True) as parent:
        require(not os.fstat(parent.fd).st_mode & 0o077, "state_not_private", str(path.parent))
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent.fd)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            safe(before)
            raw = stream.read()
            after = os.fstat(stream.fileno())
            unchanged(before, after)
            current = os.stat(path.name, dir_fd=parent.fd, follow_symlinks=False)
            safe(current)
            replaced = retention.inode(current) != retention.inode(before)
            if replaced:
                # Publication may occur between fstat and the directory lookup.
                # Verify the pinned inode really was unlinked, not renamed away
                # or modified in place, before treating this scan as not-ready.
                unlinked = os.fstat(stream.fileno())
                unchanged(after, unlinked)
                require(unlinked.st_nlink == 0, "evidence_changed", str(path))
            else:
                unchanged(after, current)
                require(before.st_nlink == after.st_nlink == current.st_nlink == 1,
                        "evidence_changed", str(path))
        parent.check()
        info = os.fstat(parent.fd)
        require(info.st_uid == os.getuid() and not info.st_mode & 0o077, "state_not_private", str(path.parent))
    # Even a superseded publication must parse and pass the collector bindings;
    # neither malformed bytes nor arbitrary evidence_changed errors are ignored.
    value = pf.parse(raw, str(path))
    require(isinstance(value, dict), "document_shape", str(path))
    return value, pf.sha(raw), not replaced


def collector_snapshots(plan):
    """A completion flag alone is not settlement; inspect every listed reader."""
    completed = {}
    snapshots, settled = {}, True
    for root, (path, cp) in plan.collectors.items():
        require(pf.hash_file(path)["sha256"] == cp.sha256, "collector_plan_changed", str(path))
        require(pf.hash_file(cp.value["controller_postflight"])["sha256"] == cp.postflight_sha256,
                "collector_tool_changed", root)
        for execution, attempt in cp.attempts.items():
            require(pf.read_bytes(attempt["spec"]) == cp.specs[execution]
                    and pf.read_bytes(Path(root) / "specs" / (execution + ".json")) == cp.specs[execution],
                    "collector_spec_changed", execution)
        checkpoint, digest, published = _collector_checkpoint(Path(root) / "checkpoint.json")
        require(checkpoint.get("schema") == "t3-collection-state-v1"
                and checkpoint.get("plan_sha256") == cp.sha256
                and checkpoint.get("postflight_sha256") == cp.postflight_sha256
                and set(checkpoint.get("workers", {})) == set(cp.workers), "collector_checkpoint_binding", root)
        work = checkpoint.get("work")
        require(isinstance(work, dict) and work.keys() <= cp.attempts.keys(), "collector_work_binding", root)
        for execution, item in work.items():
            require(item.get("phase") in {"queued", "running", "settled"}
                    and item.get("worker_id") == cp.attempts[execution]["worker_id"], "collector_work_binding", execution)
            if item["phase"] == "settled":
                result = item.get("result", {})
                require(result.get("execution_id") == execution
                        and result.get("case_id") == cp.attempts[execution]["case_id"]
                        and result.get("event") in {"credited", "pending", "archived-unscored"},
                        "collector_result_binding", execution)
        ended = all(worker.get("terminal") in {"T3_BATCH_COMPLETE", "T3_BATCH_BLOCKED"}
                    or worker.get("refused") is True for worker in checkpoint["workers"].values())
        done = checkpoint.get("completion")
        all_settled = all(item["phase"] == "settled" for item in work.values())
        if done is not None:
            require(isinstance(done, dict) and done.get("scope") == "listed-wave-only"
                    and type(done.get("pending_events")) is int and done["pending_events"] >= 0
                    and ended and all_settled, "collector_completion_binding", root)
            # A superseded completion still binds the next publication, but
            # cannot release the barrier until a non-raced scan observes it.
            completed[root] = digest
        settled = settled and published and ended and all_settled and done is not None
        snapshots[root] = checkpoint
    return snapshots, settled, completed


def reader_bindings(plan, entry, snapshots):
    result = {}
    for root, (_, cp) in plan.collectors.items():
        if entry["execution_id"] in cp.attempts:
            work = snapshots[root]["work"].get(entry["execution_id"])
            require(work is None or work["phase"] == "settled", "reader_not_settled", root)
            result[root] = dict(plan_sha256=cp.sha256,
                                spec_sha256=cp.attempts[entry["execution_id"]]["spec_sha256"],
                                work_sha256=pf.sha(pf.encoded(work)))
    return result


def source_config(plan, entry, snapshots, accepted):
    source = entry["source"]
    if source["kind"] == "manual":
        files = {key: source[key] for key in (*SOURCE_FILES, "node_archive_receipt")}
    else:
        root = source["state"]
        cp = plan.collectors[root][1]
        attempt = cp.attempts[entry["execution_id"]]
        work = snapshots[root]["work"].get(entry["execution_id"], {})
        result, event = work.get("result", {}), work.get("event", {})
        require(work.get("phase") == "settled" and result.get("event") == "credited",
                "collector_not_credited", entry["execution_id"])
        require(event.get("schema") == "t3-node-batch-event-v1" and event.get("event") == "T3_ARCHIVE_READY"
                and event.get("execution_id") == entry["execution_id"] and event.get("case_id") == entry["case_id"]
                and event.get("worker_id") == attempt["worker_id"]
                and event.get("plan_sha256") == cp.workers[attempt["worker_id"]]["plan_sha256"], "collector_event_binding")
        collect.archive_paths(cp, attempt, event)
        require(pf.same(collect.matching_acceptance(cp, attempt, event), accepted), "collector_acceptance_binding")
        artifact = pf.relative(result.get("artifact"))
        require(len(artifact.parts) == 2 and artifact.parts[0] == "artifacts"
                and artifact.name.startswith(entry["execution_id"] + "-"), "collector_artifact_binding")
        directory = Path(root) / artifact
        with retention.Directory(directory, owned=True):
            pass
        files = dict(postflight=str(directory / "postflight.json"), node_export=str(directory / "node-export.json"),
                     archive_receipt=str(directory / "archive-receipt.json"), node_archive_receipt=event["receipt"])
        require(accepted.get("evidence", {}).get("controller_postflight", {}).get("path") == files["postflight"],
                "collector_original_source_required", "An idempotent duplicate artifact is not the accepted original; list its manual sources")
        require(pf.hash_file(files["archive_receipt"])["sha256"] == event["receipt_sha256"], "collector_receipt_binding")
    return retention.config(dict(plan.value["defaults"], **{key: entry[key] for key in entry if key != "source"},
                                 **files, accepted=plan.value["accepted"], schema="t3-retention-config-v1"))


def staging_estimate(cfg, acceptance):
    # Retain copies plaintext and writes a padded tar/gzip/GPG ciphertext.
    # Both reclamation stages stream verification; local eviction writes only
    # original-bound metadata, never a downloaded archive or extracted tree.
    gateway = retention.gateway_snapshot(cfg, acceptance)
    _, members = retention.bundle_members(cfg, acceptance, gateway)
    padded = sum(((item["bytes"] + 511) // 512 + 4) * 512 for item in members.values())
    reserve = 4 * padded + SPACE_MARGIN_BYTES
    metadata = sum(len(raw) for raw in acceptance["raw"].values()) + len(pf.encoded(gateway))
    return dict(retain=reserve, reclaim=SPACE_MARGIN_BYTES,
                **{"reclaim-local": 4 * metadata + SPACE_MARGIN_BYTES})


class State:
    def __init__(self, root, plan):
        self.root = retention.under(str(Path(root).absolute()), plan.value["study_root"])
        self.plan = plan
        protected = [plan.path, Path(plan.value["authorization"]), Path(plan.value["accepted"]),
                     Path(plan.value["retention_tool"]), Path(plan.value["controller_python"])]
        protected += [Path(e["source"][key]) for e in plan.entries.values() if e["source"]["kind"] == "manual"
                      for key in SOURCE_FILES]
        for directory, (path, cp) in plan.collectors.items():
            protected += [path, Path(directory)] + [Path(a["spec"]) for a in cp.attempts.values()]
            protected += [Path(w["event_log"]) for w in cp.workers.values()]
        roots = [Path(plan.value["defaults"][key]) for key in ("gateway_root", "controller_parent", "controller_keyring")]
        require(all(disjoint(self.root, path) for path in roots)
                and all(disjoint(self.root, path) for path in protected), "state_input_collision")
        with retention.Directory(self.root.parent, owned=True):
            pass
        existed = os.path.lexists(self.root)
        self.path = self.root / "checkpoint.json"
        require(not existed or os.path.lexists(self.path), "state_not_new_or_resumable")
        if not existed:
            self.root.mkdir(mode=0o700)
            collect.sync_directory(self.root.parent)
        self.guard = retention.Directory(self.root, owned=True)
        self.lock = -1
        try:
            require(not os.fstat(self.guard.fd).st_mode & 0o077, "state_not_private")
            self.lock = os.open("lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=self.guard.fd)
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            identity = dict(schema="t3-custody-state-v1", plan_sha256=plan.sha256,
                            authorization_sha256=plan.authorization_sha256, retention_tool_sha256=plan.tool_sha256)
            if existed:
                self.value, _ = document(self.path)
                require(all(self.value.get(key) == val for key, val in identity.items())
                        and set(self.value.get("entries", {})) == set(plan.entries), "checkpoint_plan_binding")
            else:
                self.value = dict(identity, entries={key: dict(phase="waiting", stage="retain") for key in plan.entries}, events=[])
            for name in ("configs", "bindings", "jobs", "diagnostics"):
                (self.root / name).mkdir(mode=0o700, exist_ok=True)
                with retention.Directory(self.root / name, owned=True):
                    pass
            self.save()
        except BaseException:
            self.close()
            raise

    def save(self):
        self.guard.check()
        temporary = "checkpoint-" + uuid.uuid4().hex + ".tmp"
        with os.fdopen(self.guard.create(temporary), "wb") as stream:
            stream.write(pf.encoded(self.value))
            stream.flush()
            os.fsync(stream.fileno())
        self.guard.check()
        os.replace(temporary, self.path.name, src_dir_fd=self.guard.fd, dst_dir_fd=self.guard.fd)
        os.fsync(self.guard.fd)

    def transition(self, execution, phase, **fields):
        record = self.value["entries"][execution]
        record.update(phase=phase, **fields)
        self.value.pop("completion", None)  # A restart must earn a fresh completion.
        if phase not in {"blocked", "ineligible"}:
            record.pop("reason", None)
        event = dict(sequence=len(self.value["events"]) + 1, execution_id=execution, phase=phase,
                     stage=record["stage"], model_replay_allowed=False, scientific_credit_claimed=False)
        self.value["events"].append(event)
        self.save()
        print(pf.encoded(dict(schema="t3-custody-event-v1", **event)).decode(), end="", flush=True)

    def block(self, execution, error):
        record = self.value["entries"][execution]
        if record["phase"] == "blocked":
            return
        reason = dict(code=error.code, detail=error.detail) if isinstance(error, pf.Pending) else dict(code=type(error).__name__, detail=str(error))
        path = self.root / "diagnostics" / (execution + "-" + uuid.uuid4().hex + ".json")
        retention.publish(path, dict(execution_id=execution, stage=record["stage"], reason=reason,
                                     partial_evidence_preserved=True, model_replay_allowed=False, scientific_credit_claimed=False))
        self.transition(execution, "blocked", diagnostic=file_ref(path), reason=reason["code"])

    def close(self):
        if self.lock >= 0:
            os.close(self.lock)
            self.lock = -1
        self.guard.__exit__()


def run_stage(command, job, lock):
    """Keep the queue lock in the child too, so orphaned work fences restart."""
    with retention.Directory(job, owned=True) as directory:
        with os.fdopen(directory.create("stdout.json"), "wb") as out, os.fdopen(directory.create("stderr.log"), "wb") as err:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                       start_new_session=True, pass_fds=(lock,))
            timed_out = False
            try:
                code = process.wait(timeout=STAGE_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                out.flush()
                err.flush()
                os.fsync(out.fileno())
                os.fsync(err.fileno())
        retention.publish(job / "process.json", dict(schema="t3-custody-process-v1", command=command,
                                                     returncode=code, timed_out=timed_out))
    return job


def receipt_identity(cfg, binding, stage, result):
    operation = Path(cfg["controller_parent"]) / cfg["retention_id"]
    require(isinstance(result, dict), "stage_result_shape", stage)
    if stage == "retain":
        require(result.get("schema") == "t3-evidence-retention-v1" and result.get("retention_id") == cfg["retention_id"]
                and pf.same(result.get("binding"), binding)
                and pf.same(result.get("allowed_parents"), retention.allowed_parents(cfg))
                and result.get("source_deleted") is False and result.get("model_replay_allowed") is False
                and result.get("scientific_credit_claimed") is False, "retention_result_binding")
        restoration = result.get("wire", {}).get("controller_restoration", {})
        require(type(restoration.get("verified_files")) is int and restoration["verified_files"] > 0
                and restoration.get("archive_sha256") == result.get("wire", {}).get("ciphertext", {}).get("sha256"),
                "retention_restoration_binding")
        return
    require(result.get("execution_id") == cfg["execution_id"] and result.get("case_id") == cfg["case_id"]
            and result.get("accepted_ledger_modified") is False
            and result.get("retention_sha256") == pf.hash_file(operation / "retention.json")["sha256"], "stage_result_binding", stage)
    if stage == "reclaim":
        require(result.get("schema") == "t3-evidence-reclamation-v1" and result.get("node_source_deleted") is True
                and result.get("gateway_source_deleted") is True
                and result.get("intent_sha256") == pf.hash_file(operation / "reclamation-intent.json")["sha256"]
                and result.get("node_reclamation_sha256") == pf.hash_file(operation / "node-reclamation.json")["sha256"],
                "reclamation_result_binding")
        intent, _ = document(operation / "reclamation-intent.json")
        node, _ = document(operation / "node-reclamation.json")
        require(pf.same(intent.get("binding"), binding) and intent.get("node_source") == cfg["episode"]
                and intent.get("gateway_source") == str(Path(cfg["gateway_root"]) / "raw" / cfg["execution_id"])
                and node.get("execution_id") == cfg["execution_id"] and node.get("case_id") == cfg["case_id"]
                and node.get("source") == cfg["episode"] and node.get("source_deleted") is True, "reclamation_identity")
    else:
        require(result.get("schema") == "t3-local-copy-reclamation-v1" and result.get("retention_id") == cfg["retention_id"]
                and result.get("config_sha256") == pf.sha(pf.encoded(cfg)) and pf.same(result.get("binding"), binding)
                and result.get("reclamation_sha256") == pf.hash_file(operation / "reclamation.json")["sha256"]
                and result.get("intent_sha256") == pf.hash_file(operation / "local-copy-reclamation-intent.json")["sha256"]
                and result.get("proof_sha256") == pf.hash_file(operation / "local-copy-proof.json")["sha256"]
                and result.get("local_wire_ciphertext_deleted") is True and result.get("node_export_deleted") is True
                and result.get("remote_ciphertexts_preserved") is True, "local_reclamation_result_binding")


class CustodyQueue:
    def __init__(self, plan, state, *, concurrency=1):
        require(type(concurrency) is int and 1 <= concurrency <= 8, "custody_concurrency")
        self.plan, self.state, self.concurrency = plan, state, concurrency
        self.running, self.reserved = {}, {}
        self.completed = queue.SimpleQueue()

    def guard_plan(self):
        require(pf.hash_file(self.plan.path)["sha256"] == self.plan.sha256, "custody_plan_changed")
        require(authorization(self.plan.value) == self.plan.authorization_sha256, "authorization_changed")
        require(pf.hash_file(self.plan.value["retention_tool"])["sha256"] == self.plan.tool_sha256, "retention_tool_changed")

    def bind(self, execution, snapshots, accepted):
        entry = self.plan.entries[execution]
        cfg = source_config(self.plan, entry, snapshots, accepted)
        acceptance = retention.load_acceptance(cfg)
        require(pf.same(acceptance["accepted"], accepted), "accepted_changed", execution)
        binding = dict(schema="t3-custody-source-v1", execution_id=execution, case_id=entry["case_id"],
                       source=entry["source"], binding=acceptance["binding"],
                       files={key: file_ref(cfg[key]) for key in SOURCE_FILES},
                       readers=reader_bindings(self.plan, entry, snapshots), staging_bytes=staging_estimate(cfg, acceptance))
        config_path = self.state.root / "configs" / (execution + ".json")
        binding_path = self.state.root / "bindings" / (execution + ".json")
        retention.publish(config_path, cfg)
        retention.publish(binding_path, binding)
        self.state.transition(execution, "ready", config=file_ref(config_path), source_binding=file_ref(binding_path), results={})

    def bound(self, execution):
        record = self.state.value["entries"][execution]
        for key in ("config", "source_binding"):
            require(file_ref(record[key]["path"]) == record[key], "queue_binding_changed", key)
        cfg, _ = document(record["config"]["path"])
        binding, _ = document(record["source_binding"]["path"])
        retention.config(cfg)
        require(cfg["execution_id"] == execution and binding.get("execution_id") == execution
                and binding.get("case_id") == self.plan.entries[execution]["case_id"], "queue_binding_identity")
        return cfg, binding

    def check_results(self, execution, cfg, binding):
        record = self.state.value["entries"][execution]
        results = record.get("results", {})
        preceding = set(STAGES[:STAGES.index(record["stage"])])
        require(preceding <= results.keys() <= preceding | {record["stage"]}, "queue_result_order")
        for stage, result in results.items():
            require(stage in STAGES, "queue_result_stage")
            for key in ("receipt", "response", "process"):
                require(file_ref(result[key]["path"]) == result[key], "queue_result_changed", stage + ":" + key)
            receipt, _ = document(result["receipt"]["path"])
            response, _ = document(result["response"]["path"])
            require(response.get("status") == "complete" and pf.same(response.get("result"), receipt), "stage_receipt_mismatch", stage)
            receipt_identity(cfg, binding["binding"], stage, receipt)
            if stage == "reclaim-local":
                require(receipt.get("study_root") == self.plan.value["study_root"], "local_reclamation_study")

    def guard_source(self, execution, snapshots, rows):
        cfg, binding = self.bound(execution)
        row = rows.get(cfg["case_id"])
        require(row is not None and pf.sha(pf.encoded(row)) == binding["binding"]["accepted_sha256"], "accepted_changed", execution)
        require(pf.same(reader_bindings(self.plan, self.plan.entries[execution], snapshots), binding["readers"]),
                "reader_binding_changed", execution)
        local_done = Path(cfg["controller_parent"]) / cfg["retention_id"] / RECEIPTS["reclaim-local"]
        evicted = self.state.value["entries"][execution]["stage"] == "reclaim-local" and os.path.lexists(local_done)
        for key, reference in binding["files"].items():
            # Only reclaim-local may establish completed eviction, using its
            # preserved proof AND a fresh remote ciphertext verification.
            if key == "node_export" and evicted:
                continue
            require(file_ref(reference["path"]) == reference, "source_file_changed", key)
        self.check_results(execution, cfg, binding)
        return cfg, binding

    def command(self, execution):
        record = self.state.value["entries"][execution]
        command = [self.plan.value["controller_python"], "-B", self.plan.value["retention_tool"],
                   record["stage"], "--config", record["config"]["path"]]
        if record["stage"] == "reclaim-local":
            command += ["--study-root", self.plan.value["study_root"]]
        return command

    def finish_job(self, execution, job):
        record = self.state.value["entries"][execution]
        stage = record["stage"]
        try:
            process, _ = document(job / "process.json")
            require(process.get("schema") == "t3-custody-process-v1"
                    and process.get("command") == self.command(execution), "stage_process_binding")
            require(process.get("timed_out") is False, "stage_timeout", stage)
            response, _ = document(job / "stdout.json")
            require(type(process.get("returncode")) is int and process["returncode"] == 0
                    and response.get("status") == "complete", "stage_refused", str(response))
            cfg, binding = self.bound(execution)
            path = Path(cfg["controller_parent"]) / cfg["retention_id"] / RECEIPTS[stage]
            receipt, _ = document(path)
            require(pf.same(response.get("result"), receipt), "stage_receipt_mismatch", stage)
            receipt_identity(cfg, binding["binding"], stage, receipt)
            if stage == "reclaim-local":
                require(receipt.get("study_root") == self.plan.value["study_root"], "local_reclamation_study")
            self.check_results(execution, cfg, binding)
            record["results"][stage] = dict(receipt=file_ref(path), response=file_ref(job / "stdout.json"),
                                            process=file_ref(job / "process.json"))
            if stage == STAGES[-1]:
                self.state.transition(execution, "complete")
            else:
                self.state.transition(execution, "ready", stage=STAGES[STAGES.index(stage) + 1])
        except Exception as error:
            self.state.block(execution, error)

    def resume(self):
        for execution, record in self.state.value["entries"].items():
            require(record.get("phase") in {"waiting", "ready", "running", "complete", "blocked", "ineligible"}
                    and record.get("stage") in STAGES, "checkpoint_phase_binding", execution)
            if record["phase"] == "complete":
                self.state.transition(execution, "ready", stage="reclaim-local", restart_validation=True)
            elif record["phase"] == "ineligible":
                self.state.transition(execution, "waiting")
            elif record["phase"] == "running":
                job = retention.under(record["job"], str(self.state.root / "jobs"), direct=True)
                if os.path.lexists(job / "process.json"):
                    self.finish_job(execution, job)
                    if record["phase"] == "complete":
                        self.state.transition(execution, "ready", stage="reclaim-local", restart_validation=True)
                    continue
                try:
                    if os.path.lexists(job / "stdout.json"):
                        raw = pf.read_bytes(job / "stdout.json")
                        if raw.strip():
                            try:
                                response = pf.parse(raw, "interrupted response")
                            except pf.Pending as error:
                                require(error.code == "invalid_json", error.code, error.detail)
                                response = None  # A killed stdout write is not a stage result.
                            if response is not None:
                                require(isinstance(response, dict) and response.get("status") == "complete",
                                        "stage_refused", str(response))
                    cfg, _ = self.bound(execution)
                    receipt = Path(cfg["controller_parent"]) / cfg["retention_id"] / RECEIPTS[record["stage"]]
                    require(os.path.lexists(receipt), "interrupted_stage", "No durable completed receipt; partial evidence retained")
                    # Idempotent stage validation is allowed only with the
                    # completed receipt, never for a known refusal or partial.
                    self.state.transition(execution, "ready", interrupted_completion=True)
                except Exception as error:
                    self.state.block(execution, error)

    def scan(self):
        self.guard_plan()
        snapshots, settled, checkpoints = collector_snapshots(self.plan)
        for root, digest in self.state.value.get("collector_checkpoints", {}).items():
            require(checkpoints.get(root) == digest, "collector_checkpoint_changed", root)
        self.state.value["collector_checkpoints"] = checkpoints
        self.state.value["collectors_settled"] = settled
        rows = accepted_rows(self.plan)
        if not settled:
            self.state.save()
            return snapshots, rows, False
        for execution, record in self.state.value["entries"].items():
            if record["phase"] != "waiting":
                continue
            row = rows.get(self.plan.entries[execution]["case_id"])
            if row is None or row["execution_id"] != execution:
                self.state.transition(execution, "ineligible", reason="not_the_accepted_execution", scientific_credit_claimed=False)
                continue
            try:
                self.bind(execution, snapshots, row)
            except Exception as error:
                self.state.block(execution, error)
        return snapshots, rows, True

    def launch(self, execution, snapshots, rows, executor, watcher):
        try:
            self.guard_plan()
            cfg, binding = self.guard_source(execution, snapshots, rows)
            record = self.state.value["entries"][execution]
            amount = binding["staging_bytes"][record["stage"]]
            if record["stage"] == "reclaim-local" and os.path.lexists(Path(cfg["controller_parent"]) / cfg["retention_id"] / RECEIPTS["reclaim-local"]):
                amount = SPACE_MARGIN_BYTES
            needed = MINIMUM_FREE_BYTES + amount + sum(self.reserved.values())
            # Diagnostics/checkpoints and ciphertext staging can be on different
            # mounts even inside one study. Reserve headroom on both, not just /.
            for path in (cfg["controller_parent"], str(self.state.root)):
                with retention.Directory(path, owned=True) as parent:
                    space = os.fstatvfs(parent.fd)
                    available = space.f_bavail * space.f_frsize
                if available < needed:
                    if self.running:
                        return  # Wait for bounded existing jobs to release space.
                    raise pf.Pending("insufficient_staging_space",
                                     f"available={available}; required={needed}; stage={record['stage']}; filesystem={path}")
            job = retention.new_directory(self.state.root / "jobs", uuid.uuid4().hex)
            command = self.command(execution)
            retention.publish(job / "invocation.json", dict(execution_id=execution, stage=record["stage"], command=command,
                                                           config_sha256=record["config"]["sha256"], reserved_bytes=amount))
            self.state.transition(execution, "running", job=str(job))
            future = executor.submit(run_stage, command, job, self.state.lock)
            self.running[execution] = future
            self.reserved[execution] = amount
            def completed(future):
                self.completed.put((execution, job, future))
                watcher.wake()
            future.add_done_callback(completed)
        except Exception as error:
            self.state.block(execution, error)

    def finish(self):
        if self.running or any(r["phase"] not in {"complete", "blocked", "ineligible"} for r in self.state.value["entries"].values()):
            return None
        if not self.state.value.get("collectors_settled") and not self.state.value.get("input_refusal"):
            return None
        fields = {phase: sorted(key for key, row in self.state.value["entries"].items() if row["phase"] == phase)
                  for phase in ("complete", "blocked", "ineligible")}
        result = dict(schema="t3-custody-completion-v1", status="blocked" if fields["blocked"] or self.state.value.get("input_refusal") else "complete",
                      scope="listed-sources-only", plan_sha256=self.plan.sha256, collectors_settled=self.state.value.get("collectors_settled", False),
                      executions=fields, accepted_ledger_modified=False, scientific_credit_claimed=False, model_replay_allowed=False)
        self.state.value["completion"] = result
        self.state.save()
        print(pf.encoded(result).decode(), end="", flush=True)
        return 0 if result["status"] == "complete" else 2

    def refuse_inputs(self, error):
        self.state.value["input_refusal"] = str(error)
        for execution, record in self.state.value["entries"].items():
            if record["phase"] != "running":
                self.state.block(execution, error)
        self.state.save()

    def run(self):
        watched = [Path(self.plan.value[key]) for key in ("accepted", "authorization", "retention_tool")]
        watched += [self.plan.path]
        for root, (path, cp) in self.plan.collectors.items():
            watched += [Path(root) / "checkpoint.json", path]
            watched += [Path(a["spec"]) for a in cp.attempts.values()]
        # Use exactly the collector's inotify/completion pipe implementation,
        # including its exhausted-inotify timed rescan and pinned-parent checks.
        watcher = collect.Watcher(SimpleNamespace(workers={str(n): dict(event_log=str(path)) for n, path in enumerate(watched)}))
        executor = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="t3-custody")
        try:
            self.state.value["watcher"] = dict(mode=watcher.mode, resource_errno=watcher.resource_errno,
                                               rescan_seconds=watcher.RESCAN_SECONDS if watcher.fd < 0 else None)
            self.state.save()
            self.resume()
            while True:
                while not self.completed.empty():
                    execution, job, future = self.completed.get()
                    self.running.pop(execution)
                    self.reserved.pop(execution)
                    try:
                        future.result()
                        self.finish_job(execution, job)
                    except Exception as error:
                        self.state.block(execution, error)
                if self.state.value.get("input_refusal"):
                    self.refuse_inputs(pf.Pending("input_refusal", self.state.value["input_refusal"]))
                else:
                    try:
                        snapshots, rows, settled = self.scan()
                        if settled:
                            for execution, record in self.state.value["entries"].items():
                                if len(self.running) >= self.concurrency:
                                    break
                                if record["phase"] == "ready":
                                    self.launch(execution, snapshots, rows, executor, watcher)
                    except Exception as error:
                        self.refuse_inputs(error)
                result = self.finish()
                if result is not None:
                    return result
                _, invalid = watcher.wait()
                if invalid:
                    self.refuse_inputs(pf.Pending("custody_watch_invalidated", ",".join(sorted(invalid))))
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            watcher.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args(argv)
    os.umask(0o077)
    state = None
    try:
        plan = load_plan(args.plan)
        state = State(args.state, plan)
        return CustodyQueue(plan, state, concurrency=args.concurrency).run()
    except (pf.Pending, OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
        print(pf.encoded(dict(status="blocked", reason=str(error), partial_evidence_preserved=True,
                             accepted_ledger_modified=False, scientific_credit_claimed=False, model_replay_allowed=False)).decode(), end="", flush=True)
        return 2
    finally:
        if state is not None:
            state.close()


if __name__ == "__main__":
    raise SystemExit(main())
