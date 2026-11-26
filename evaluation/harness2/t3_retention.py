#!/usr/bin/env python3
"""Retain an accepted T3 attempt's gateway wire evidence; reclaim only explicitly.

Controller CLI::

    python t3_retention.py retain --config retention.json
    python t3_retention.py reclaim --config retention.json
    python t3_retention.py reclaim-local --config retention.json --study-root /study

The JSON configuration (schema t3-retention-config-v1) requires case_id,
execution_id, retention_id (fresh operation identity), accepted (existing ledger),
postflight (original verification receipt), node_export (original export),
archive_receipt (controller copy of original node archive receipt), gateway_root,
controller_parent (existing owner-private retention directory), controller_keyring
(existing per-study secret/public keyring), recipient (full fingerprint),
ssh_prefix (argv excluding host/remote command), ssh_host, node_python,
node_tool (this file deployed beside t3_postflight.py and t3_archive.py), episode,
node_work_parent (strict descendant of /dev/shm), node_archive_parent,
node_receipts_parent, and node_archive_receipt (original receipt on node).
Optional node_public_keyring exports ONLY the pinned PUBLIC key from the node
into a fresh operation-local encryption keyring. Decryption always stays on the
controller. The default encryption keyring is controller_keyring. No key is
created or rotated. No configuration value is interpreted as a shell fragment;
SSH's remote argv is shell-quoted. All supplied filesystem paths are absolute,
normalized and symlink-free; the episode must be a direct child of work_parent.

retain creates controller_parent/retention_id and a fresh, owner-private
node_archive_parent/retention_id. It copies exactly gateway_root/raw/execution_id
into a bundle with the original accepted/export/postflight/archive metadata and
selected original journal lines, then uses t3_archive.archive and
t3_postflight.restore_archive. Every decrypted regular member must match an index
derived from the ORIGINAL gateway snapshot and original metadata, never the staged
copy. The receipt binds that expected-member index; reclamation re-decrypts and
checks it again before any source removal. Ciphertext is
streamed through the supplied SSH transport, fsynced, hashed and published with
an exclusive hard-link commit. retention.json is the immutable controller
receipt. Failed operations keep staging files, stderr and partial ciphertext;
a new retention_id is required after an incomplete retain, never a model retry.
A completed retain is idempotent and never deletes anything.

reclaim is separate authorization. It rechecks the accepted row, live stopped
ownership, original node archive and retained wire ciphertext; durably publishes
reclamation-intent.json BEFORE removing anything. Only the exact episode, raw
execution subtree and this operation's hash-bound temporary plaintext bundle can
be removed. Directory-fd operations never follow links;
node source symlink *leaves*, which the existing archiver preserves, are recorded
and unlinked rather than traversed. Gateway links, source/ancestor links,
hardlinks, mounted descendants, path replacement and unknown/live owners fail
closed. An atomic quarantine rename precedes descriptor-relative removal.
Interrupted quarantines are retained for explicit operator recovery, not guessed
or recursively retried. Successful node and controller reclamation receipts are
immutable. The accepted ledger, gateway journal, capabilities, inputs, runtime,
checkpoints, and every other attempt are never modified. The node archive retains
its existing postflight verification level; this tool does not claim it restored
that archive on the controller. _node is the internal SSH transport endpoint.

reclaim-local is finalization, only AFTER a completed reclaim. It revalidates both
remote ciphertexts and the original-member wire restoration, publishes durable
original-bound small proof and an immutable intent, then removes ONLY the local
wire ciphertext and configured original node export inside the explicit study.
Its completed receipt supports repeat verification without those large files;
an interrupted operation is never resumed automatically. Restore the originals
from the receipt's remote locations/index before using retain or reclaim again.
No missing-file fallback is added to either source-based command.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import uuid

try:
    from evaluation.harness2 import t3_archive as archiver, t3_postflight as pf
except ModuleNotFoundError:
    import t3_archive as archiver
    import t3_postflight as pf


IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}\Z")
NODE_FIELDS = ("case_id", "execution_id", "retention_id", "episode", "node_work_parent",
               "node_archive_parent", "node_receipts_parent", "node_archive_receipt", "recipient")
PATH_FIELDS = ("accepted", "postflight", "node_export", "archive_receipt", "gateway_root",
               "controller_parent", "controller_keyring", "node_python", "node_tool", "episode",
               "node_work_parent", "node_archive_parent", "node_receipts_parent", "node_archive_receipt")


def require(condition, code, detail):
    pf.require(condition, code, detail)


def absolute(value):
    require(isinstance(value, str) and value.startswith("/") and not value.startswith("//")
            and "\0" not in value and "\\" not in value and str(Path(value)) == value
            and ".." not in Path(value).parts, "unsafe_path", str(value))
    return Path(value)


def under(value, parent, *, direct=False):
    path, root = absolute(value), absolute(parent)
    require(path != root and path.is_relative_to(root) and (not direct or path.parent == root),
            "outside_allowed_parent", str(path))
    return path


def token(value):
    require(isinstance(value, str) and IDENTITY.fullmatch(value), "invalid_identity", str(value))
    return value


def inode(info):
    return [info.st_dev, info.st_ino]


class Directory:
    """Pin an open directory and every ancestor; reject path replacement on use."""

    def __init__(self, path, *, owned=False):
        self.path, self.chain = absolute(str(path)), []
        self.fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            self.chain.append(inode(os.fstat(self.fd)))
            for part in self.path.parts[1:]:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=self.fd)
                os.close(self.fd)
                self.fd = fd
                self.chain.append(inode(os.fstat(fd)))
            info = os.fstat(self.fd)
            if owned:
                require(info.st_uid == os.getuid() and not info.st_mode & 0o022,
                        "unowned_directory", str(self.path))
        except BaseException:
            os.close(self.fd)
            raise

    def check(self):
        with Directory(self.path) as current:
            require(current.chain == self.chain, "parent_replaced", str(self.path))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        os.close(self.fd)

    def create(self, name, mode=0o600):
        require(Path(name).name == name and name not in {"", ".", ".."}, "unsafe_path", name)
        self.check()
        return os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                       mode, dir_fd=self.fd)


def publish(path, value):
    """Atomic, durable, no-clobber publication; identical completed outputs are reusable."""
    path, raw = absolute(str(path)), pf.encoded(value)
    with Directory(path.parent, owned=True) as parent:
        try:
            existing = pf.read_bytes(path)
        except FileNotFoundError:
            existing = None
        if existing is not None:
            require(existing == raw, "immutable_output_conflict", str(path))
            return pf.sha(raw)
        temporary = "." + path.name + "." + uuid.uuid4().hex + ".partial"
        with os.fdopen(parent.create(temporary), "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        parent.check()
        try:
            os.link(temporary, path.name, src_dir_fd=parent.fd, dst_dir_fd=parent.fd, follow_symlinks=False)
        except FileExistsError:
            require(pf.read_bytes(path) == raw, "immutable_output_conflict", str(path))
        os.fsync(parent.fd)
        os.unlink(temporary, dir_fd=parent.fd)
        os.fsync(parent.fd)
        parent.check()
    return pf.sha(raw)


def new_directory(parent, name):
    token(name)
    with Directory(parent, owned=True) as root:
        root.check()
        os.mkdir(name, 0o700, dir_fd=root.fd)
        os.fsync(root.fd)
        root.check()
    return Path(parent) / name


def file_record(fd):
    before = os.fstat(fd)
    require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_uid == os.getuid(),
            "unsafe_source_file", "Expected an owned, non-hardlinked regular file")
    digest, size = hashlib.sha256(), 0
    while chunk := os.read(fd, 1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
    after = os.fstat(fd)
    require((inode(before), before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (inode(after), after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            "source_changed", "Regular file changed while hashing")
    return dict(kind="file", identity=inode(before), mode=stat.S_IMODE(before.st_mode), uid=before.st_uid,
                gid=before.st_gid, mtime_ns=before.st_mtime_ns, ctime_ns=before.st_ctime_ns,
                sha256=digest.hexdigest(), bytes=size)


def reject_mounts(fd, *, boundary=None, descendants=True):
    # st_dev alone misses bind mounts on the same filesystem. Never descend into
    # a mounted input/runtime tree, even if its bytes appeared in the source index.
    target = os.readlink(f"/proc/self/fd/{fd}")
    require(not target.endswith(" (deleted)"), "source_changed", target)
    root = absolute(target)
    rows = Path("/proc/self/mountinfo").read_text().splitlines()
    require(rows, "unknown_mount_ownership", target)
    for row in rows:
        fields = row.split()
        require(len(fields) >= 7, "unknown_mount_ownership", target)
        mounted = Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields[4]))
        require(not (mounted == root or (descendants and mounted.is_relative_to(root))
                     or (boundary is not None and mounted.is_relative_to(boundary) and root.is_relative_to(mounted))),
                "unsafe_source_mount", str(mounted))


def tree(directory, *, links=False):
    """Hash the exact owned tree, retaining link metadata without following links."""
    entries = {}
    device = os.fstat(directory.fd).st_dev
    reject_mounts(directory.fd)

    def visit(fd, prefix):
        before = os.fstat(fd)
        require(before.st_dev == device and before.st_uid == os.getuid(), "unsafe_source_directory", prefix)
        names = sorted(os.listdir(fd))
        for name in names:
            relative = prefix + name
            pf.relative(relative)
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
                try:
                    require(inode(info) == inode(os.fstat(child)), "source_changed", relative)
                    entries[relative] = dict(kind="directory", identity=inode(info), mode=stat.S_IMODE(info.st_mode),
                                             uid=info.st_uid, gid=info.st_gid, mtime_ns=info.st_mtime_ns,
                                             ctime_ns=info.st_ctime_ns)
                    visit(child, relative + "/")
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode):
                child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fd)
                try:
                    entries[relative] = file_record(child)
                    require(entries[relative]["identity"] == inode(info), "source_changed", relative)
                finally:
                    os.close(child)
            elif stat.S_ISLNK(info.st_mode) and links:
                entries[relative] = dict(kind="symlink", identity=inode(info), target=os.readlink(name, dir_fd=fd),
                                         uid=info.st_uid, gid=info.st_gid, mtime_ns=info.st_mtime_ns,
                                         ctime_ns=info.st_ctime_ns)
            else:
                raise pf.Pending("unsafe_source_entry", relative)
        after = os.fstat(fd)
        require(names == sorted(os.listdir(fd)) and before.st_mtime_ns == after.st_mtime_ns
                and before.st_ctime_ns == after.st_ctime_ns, "source_changed", prefix)

    directory.check()
    visit(directory.fd, "")
    directory.check()
    info = os.fstat(directory.fd)
    return dict(root_identity=inode(info), root_metadata=dict(mode=stat.S_IMODE(info.st_mode),
                uid=info.st_uid, gid=info.st_gid, mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns), entries=entries)


def hashes(snapshot):
    return {name: {key: value[key] for key in ("sha256", "bytes")}
            for name, value in snapshot["entries"].items() if value["kind"] == "file"}


def config(value):
    require(isinstance(value, dict) and value.get("schema") == "t3-retention-config-v1", "config_schema", "retention config")
    for key in ("case_id", "execution_id", "retention_id"):
        token(value.get(key))
    for key in PATH_FIELDS:
        absolute(value.get(key))
    require(re.fullmatch(r"[0-9A-F]{40,64}", value.get("recipient", "")), "recipient", "Pinned full fingerprint required")
    require(isinstance(value.get("ssh_prefix"), list) and value["ssh_prefix"]
            and all(isinstance(word, str) and word and "\0" not in word for word in value["ssh_prefix"]),
            "ssh_prefix", "Supply an argv prefix, not shell text")
    require(isinstance(value.get("ssh_host"), str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", value["ssh_host"]),
            "ssh_host", "Explicit assigned SSH host required")
    if "node_public_keyring" in value:
        absolute(value["node_public_keyring"])
    under(value["node_work_parent"], "/dev/shm")
    under(value["episode"], value["node_work_parent"], direct=True)
    receipt_parent = absolute(value["node_archive_receipt"]).parent
    require(str(receipt_parent) in {value["node_archive_parent"], value["node_receipts_parent"]},
            "outside_allowed_parent", "Node original receipt")
    roots = [absolute(value[key]) for key in ("controller_parent", "gateway_root", "controller_keyring")]
    require(all(not (a == b or a.is_relative_to(b) or b.is_relative_to(a))
                for i, a in enumerate(roots) for b in roots[i + 1:]), "overlapping_paths", "Controller roots")
    for key in ("accepted", "postflight", "node_export", "archive_receipt"):
        path = absolute(value[key])
        require(not any(path == root or path.is_relative_to(root) for root in roots[:2]),
                "protected_metadata_path", key)
    work = absolute(value["node_work_parent"])
    for key in ("node_archive_parent", "node_receipts_parent"):
        parent = absolute(value[key])
        require(not (parent == work or parent.is_relative_to(work) or work.is_relative_to(parent)),
                "overlapping_paths", key)
    return value


def acceptance_metadata(cfg):
    """Revalidate the accepted row and preserved originals, never scientific judgment."""
    with pf.regular(cfg["accepted"]) as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
        rows = pf.json_lines(stream.read(), "accepted ledger")
    selected = [row for row in rows if row.get("case", {}).get("case_id") == cfg["case_id"]
                or row.get("execution_id") == cfg["execution_id"]]
    require(len(selected) == 1, "accepted_identity", "Exactly one accepted case/execution is required")
    accepted = selected[0]
    require(accepted.get("case", {}).get("case_id") == cfg["case_id"]
            and accepted.get("execution_id") == cfg["execution_id"] and accepted.get("status") == "valid"
            and type(accepted.get("environment_success")) is bool, "not_accepted", "Case, execution, valid status and genuine bool")
    raw = {key: pf.read_bytes(cfg[key]) for key in ("postflight", "archive_receipt")}
    verification, archive = (pf.parse(raw[key], key) for key in ("postflight", "archive_receipt"))
    pointer = accepted.get("evidence", {}).get("controller_postflight")
    require(pf.same(pointer, dict(path=cfg["postflight"], sha256=pf.sha(raw["postflight"]))),
            "postflight_binding", "Accepted original verification receipt")
    normalized = dict(accepted, evidence=dict(accepted["evidence"]))
    del normalized["evidence"]["controller_postflight"]
    require(verification.get("schema") == "t3-postflight-verification-v2"
            and verification.get("case_id") == cfg["case_id"] and verification.get("execution_id") == cfg["execution_id"]
            and verification.get("normalized_outcome_sha256") == pf.sha(pf.encoded(normalized))
            and verification.get("pending_reasons") == []
            and verification.get("node_full_file_hash_verification") is True
            and verification.get("model_replay_allowed") is False
            and verification.get("source_deleted") is False
            and type(verification.get("observed_environment_success")) is bool
            and verification["observed_environment_success"] is accepted["environment_success"],
            "postflight_binding", "Verification identity, status, outcome hash or stopped source differs")
    require(accepted["evidence"].get("gateway_pending") is False
            and pf.same(accepted["evidence"].get("archive"), archive)
            and pf.same(verification.get("archive"), archive)
            and verification.get("archive_receipt_sha256") == pf.sha(raw["archive_receipt"]),
            "archive_binding", "Accepted/postflight/archive bindings differ")
    require(archive.get("source") == cfg["episode"] and archive.get("recipient_fingerprint") == cfg["recipient"],
            "archive_binding", "Source or pinned recipient differs")
    under(archive["archive"], cfg["node_archive_parent"], direct=True)
    binding = dict(case_id=cfg["case_id"], execution_id=cfg["execution_id"], status="valid",
                   environment_success=accepted["environment_success"], accepted_sha256=pf.sha(pf.encoded(accepted)),
                   normalized_outcome_sha256=verification["normalized_outcome_sha256"],
                   postflight_sha256=pf.sha(raw["postflight"]), archive_receipt_sha256=pf.sha(raw["archive_receipt"]),
                   node_export_sha256=verification["node_export_sha256"],
                   source_verification_sha256=verification["source_verification_sha256"], archive=archive)
    return dict(binding=binding, accepted=accepted, verification=verification, raw=raw)


def load_acceptance(cfg):
    """Source-based operations deliberately require the original, complete node export."""
    acceptance = acceptance_metadata(cfg)
    raw, verification = acceptance["raw"], acceptance["verification"]
    raw["node_export"] = pf.read_bytes(cfg["node_export"])
    require(pf.sha(raw["node_export"]) == verification["node_export_sha256"], "archive_binding", "Original node export hash")
    exported, archive = pf.parse(raw["node_export"], "node export"), acceptance["binding"]["archive"]
    require(exported.get("schema") == "t3-node-export-v1" and exported.get("case_id") == cfg["case_id"]
            and exported.get("execution_id") == cfg["execution_id"]
            and pf.unblob(exported.get("archive_receipt"), "archive receipt") == raw["archive_receipt"],
            "export_binding", "Original node export")
    original_raw = pf.unblob(exported["files"]["outcome.json"], "original outcome")
    evidence_raw = pf.unblob(exported["files"]["evidence.json"], "original evidence")
    pf.archive_binding(archive, pf.parse(original_raw, "original outcome"), original_raw, evidence_raw)
    source_raw = pf.unblob(exported["source_verification"], "source verification")
    require(pf.sha(source_raw) == verification.get("source_verification_sha256"), "export_binding", "Source verification")
    return dict(acceptance, exported=exported, original_raw=original_raw, evidence_raw=evidence_raw,
                ownership_raw=pf.unblob(exported["files"]["owned-processes.json"], "ownership"))


def journal(root, execution):
    # Snapshot an append-only journal. Only selected lines enter this operation's
    # stability hash. An incomplete/unparseable tail is unknown, never ignored.
    with pf.regular(Path(root) / "requests.jsonl") as stream:
        raw = stream.read(os.fstat(stream.fileno()).st_size)
    rows = pf.json_lines(raw, "gateway journal")
    selected = [(row, line) for row, line in zip(rows, raw.splitlines(keepends=True))
                if row.get("execution_id") == execution]
    return [row for row, _ in selected], b"".join(line for _, line in selected)


def gateway_snapshot(cfg, acceptance):
    execution, expected = cfg["execution_id"], acceptance["verification"]["gateway"]
    root = Path(cfg["gateway_root"]) / "raw" / execution
    rows, selected_raw = journal(cfg["gateway_root"], execution)
    require(pf.sha(selected_raw) == expected.get("journal_sha256") and len(rows) == expected.get("journal_lines"),
            "gateway_pending_or_changed", execution)
    requests = expected.get("requests")
    require(isinstance(requests, list) and requests, "gateway_pending_or_changed", "Missing model-wire receipts")
    ids = [token(row.get("request_id")) for row in requests]
    require(len(set(ids)) == len(ids), "gateway_identity", "Duplicate request ID")
    with Directory(root, owned=True) as directory:
        snapshot = tree(directory)
        require(set(os.listdir(directory.fd)) == set(ids), "gateway_pending_or_changed", "Raw requests differ")
        raw_receipts = {}
        for item in requests:
            rid = item["request_id"]
            events = [row for row in rows if row.get("request_id") == rid]
            require([row.get("event") for row in events] == ["request_started", "upstream_dispatching", "request_finished"],
                    "gateway_pending_or_changed", rid)
            raw = pf.read_bytes(root / rid / "receipt.json")
            receipt = pf.parse(raw, "gateway receipt")
            require(pf.sha(raw) == item["receipt_sha256"] and pf.same(events[-1], receipt)
                    and receipt.get("execution_id") == execution and receipt.get("request_id") == rid
                    and receipt.get("request_complete") is True and receipt.get("automatic_replay") is False,
                    "gateway_receipt_binding", rid)
            for body in ("request", "response"):
                name = rid + "/" + body + ".body"
                observed = hashes(snapshot).get(name)
                if observed is None and body == "response":
                    observed = dict(sha256=pf.sha(b""), bytes=0)
                require(observed == dict(sha256=item[body + "_sha256"], bytes=receipt.get(body + "_bytes")),
                        "gateway_body_binding", name)
            raw_receipts[rid] = pf.blob(raw)
        require(pf.same(tree(directory), snapshot), "source_changed", str(root))
    require(journal(cfg["gateway_root"], execution)[1] == selected_raw, "gateway_pending_or_changed", execution)
    return dict(tree=snapshot, requests=requests, receipts=raw_receipts, journal=pf.blob(selected_raw))


def supervisor_stopped(exported):
    documents = {name: pf.parse(pf.unblob(exported["files"][name], name), name)
                 for name in ("worker.json", "owned-processes.json", "supervisor.json")}
    pf.ownership(documents, live=True)
    runtime = documents["supervisor.json"].get("runtime", {})
    pid = runtime.get("pid")
    require(runtime.get("host") == os.uname().nodename and type(pid) is int and pid > 0,
            "unknown_supervisor_ownership", "Original supervisor PID/host required")
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        pass
    else:
        # No supervisor start-time exists in the frozen producer: refuse PID reuse
        # too, rather than guessing that a live process is unrelated.
        require(text[text.rfind(")") + 2:].split()[0] == "Z", "owner_still_running", str(pid))
    return dict(supervisor_pid=pid, supervisor_stopped=True,
                owned_processes_sha256=exported["files"]["owned-processes.json"]["sha256"])


def node_paths(request):
    cfg, binding = request["node"], request["binding"]
    for key in ("case_id", "execution_id", "retention_id"):
        token(cfg[key])
    require(binding.get("case_id") == cfg["case_id"] and binding.get("execution_id") == cfg["execution_id"]
            and binding.get("status") == "valid" and type(binding.get("environment_success")) is bool,
            "not_accepted", "Node operation requires accepted bindings")
    under(cfg["node_work_parent"], "/dev/shm")
    under(cfg["episode"], cfg["node_work_parent"], direct=True)
    work = absolute(cfg["node_work_parent"])
    for key in ("node_archive_parent", "node_receipts_parent"):
        parent = absolute(cfg[key])
        require(not (parent == work or parent.is_relative_to(work) or work.is_relative_to(parent)),
                "overlapping_paths", key)
    archive = binding["archive"]
    require(archive.get("source") == cfg["episode"] and archive.get("execution_id") == cfg["execution_id"]
            and archive.get("case_id") == cfg["case_id"] and archive.get("node") == os.uname().nodename
            and archive.get("recipient_fingerprint") == cfg["recipient"], "archive_binding", "Node/source identity")
    under(archive["archive"], cfg["node_archive_parent"], direct=True)
    require(str(absolute(cfg["node_archive_receipt"]).parent) in
            {cfg["node_archive_parent"], cfg["node_receipts_parent"]}, "outside_allowed_parent", "Node receipt")
    require(pf.hash_file(Path(__file__).absolute())["sha256"] == request["tool_sha256"],
            "tool_identity", "Controller and node retention implementations differ")
    return cfg, binding


@contextlib.contextmanager
def node_parents(cfg):
    with contextlib.ExitStack() as stack:
        guards = {key: stack.enter_context(Directory(cfg[key], owned=True))
                  for key in ("node_work_parent", "node_archive_parent", "node_receipts_parent")}
        yield guards
        for directory in guards.values():
            directory.check()


def original_archive(cfg, binding):
    raw = pf.read_bytes(cfg["node_archive_receipt"])
    require(pf.sha(raw) == binding["archive_receipt_sha256"] and pf.same(pf.parse(raw, "archive receipt"), binding["archive"]),
            "archive_binding", "Original node receipt differs")
    archive = binding["archive"]
    require(pf.hash_file(archive["archive"]) == dict(sha256=archive["archive_sha256"], bytes=archive["archive_bytes"]),
            "ciphertext_hash_mismatch", archive["archive"])


def inspect_node(cfg, binding):
    original_archive(cfg, binding)
    with Directory(cfg["episode"], owned=True) as source:
        exported = pf.node_export(cfg["episode"], cfg["node_archive_receipt"])
        require(pf.sha(pf.encoded(exported)) == binding["node_export_sha256"], "source_changed", "Original node export differs")
        stopped = supervisor_stopped(exported)
        snapshot = tree(source, links=True)
        manifest = pf.parse(pf.unblob(exported["files"]["evidence.json"], "evidence"), "evidence")
        expected = pf.index_files(manifest)
        expected.update({name: {key: exported["files"][name][key] for key in ("sha256", "bytes")}
                         for name in ("outcome.json", "evidence.json")})
        require(hashes(snapshot) == expected, "source_changed", "Unindexed or changed source regular files")
        supervisor_stopped(exported)
    return dict(schema="t3-retention-node-source-v1", binding=binding, tree=snapshot,
                stopped_ownership=stopped, archive_fully_restored_on_controller=False)


def retained_node(cfg, request):
    path = Path(cfg["node_archive_parent"]) / cfg["retention_id"]
    with Directory(path, owned=True) as directory:
        receipt = pf.parse(pf.read_bytes(path / "transfer.json"), "wire transfer")
        expected = dict(schema="t3-wire-transfer-v1", binding=request["binding"],
                        archive=str(path / "gateway.tar.gpg"), ciphertext=request["ciphertext"],
                        gateway_sha256=request["gateway_sha256"], recipient=cfg["recipient"])
        require(pf.same(receipt, expected), "immutable_output_conflict", str(path))
        require(pf.hash_file(path / "gateway.tar.gpg") == request["ciphertext"], "ciphertext_hash_mismatch", str(path))
        directory.check()
    return receipt


def install_node(cfg, request, stream):
    destination = new_directory(cfg["node_archive_parent"], cfg["retention_id"])
    with Directory(destination, owned=True) as directory:
        with os.fdopen(directory.create("gateway.tar.gpg.partial"), "wb") as output:
            digest, size = hashlib.sha256(), 0
            while chunk := stream.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                require(size <= request["ciphertext"]["bytes"], "ciphertext_hash_mismatch", "Oversized transfer")
            output.flush()
            os.fsync(output.fileno())
        require(dict(sha256=digest.hexdigest(), bytes=size) == request["ciphertext"],
                "ciphertext_hash_mismatch", "Incomplete or changed wire ciphertext")
        directory.check()
        os.link("gateway.tar.gpg.partial", "gateway.tar.gpg", src_dir_fd=directory.fd,
                dst_dir_fd=directory.fd, follow_symlinks=False)
        os.fsync(directory.fd)
        os.unlink("gateway.tar.gpg.partial", dir_fd=directory.fd)
        os.fsync(directory.fd)
        receipt = dict(schema="t3-wire-transfer-v1", binding=request["binding"],
                       archive=str(destination / "gateway.tar.gpg"), ciphertext=request["ciphertext"],
                       gateway_sha256=request["gateway_sha256"], recipient=cfg["recipient"])
        publish(destination / "transfer.json", receipt)
    return retained_node(cfg, request)


def remove_tree(source, snapshot, quarantine, before_remove=None):
    """Rename only a pinned source; unlink relative to pinned directory descriptors."""
    with Directory(source.parent, owned=True) as parent, Directory(source, owned=True) as root:
        require(pf.same(tree(root, links=True), snapshot), "source_changed", str(source))
        if before_remove is not None:
            before_remove()
        parent.check()
        root.check()
        os.mkdir(quarantine, 0o700, dir_fd=parent.fd)
        holding = os.open(quarantine, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent.fd)
        try:
            # The fresh private quarantine has no destination to replace.
            os.rename(source.name, "source", src_dir_fd=parent.fd, dst_dir_fd=holding)
            os.fsync(parent.fd)
            os.fsync(holding)
            require(inode(os.stat("source", dir_fd=holding, follow_symlinks=False)) == snapshot["root_identity"],
                    "source_changed", "Quarantine source identity differs")
            if before_remove is not None:
                before_remove()

            reject_mounts(root.fd)

            def erase(fd, prefix):
                expected_names = {name[len(prefix):].split("/", 1)[0] for name in snapshot["entries"] if name.startswith(prefix)}
                require(set(os.listdir(fd)) == expected_names, "source_changed", prefix)
                for name in sorted(expected_names):
                    relative, entry = prefix + name, snapshot["entries"][prefix + name]
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    require(inode(info) == entry["identity"], "source_changed", relative)
                    if entry["kind"] == "directory":
                        child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                        try:
                            require(inode(os.fstat(child)) == entry["identity"], "source_changed", relative)
                            erase(child, relative + "/")
                        finally:
                            os.close(child)
                        os.rmdir(name, dir_fd=fd)
                    else:
                        if entry["kind"] == "file":
                            child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                            try:
                                require(pf.same(file_record(child), entry), "source_changed", relative)
                            finally:
                                os.close(child)
                        else:
                            require(stat.S_ISLNK(info.st_mode) and os.readlink(name, dir_fd=fd) == entry["target"],
                                    "source_changed", relative)
                        require(inode(os.stat(name, dir_fd=fd, follow_symlinks=False)) == entry["identity"],
                                "source_changed", relative)
                        os.unlink(name, dir_fd=fd)
                os.fsync(fd)

            parent.check()
            erase(root.fd, "")
            os.rmdir("source", dir_fd=holding)
            os.fsync(holding)
        finally:
            os.close(holding)
        os.rmdir(quarantine, dir_fd=parent.fd)
        os.fsync(parent.fd)
        parent.check()


def node_reclamation_records(cfg, request):
    base = Path(cfg["node_receipts_parent"]) / (cfg["retention_id"] + ".reclaim")
    intent = dict(schema="t3-node-reclamation-intent-v1", binding=request["binding"],
                  retention_sha256=request["retention_sha256"], controller_intent_sha256=request["intent_sha256"],
                  source=cfg["episode"], source_verification=request["source"],
                  retained_wire=retained_node(cfg, request), allowed_parents={key: cfg[key] for key in
                  ("node_work_parent", "node_archive_parent", "node_receipts_parent")})
    complete = dict(schema="t3-node-reclamation-v1", intent_sha256=pf.sha(pf.encoded(intent)),
                    execution_id=cfg["execution_id"], case_id=cfg["case_id"], source=cfg["episode"], source_deleted=True)
    return base, intent, complete


def verify_reclaimed_node(cfg, request):
    """Read-only finalization prerequisite; never turn a missing receipt into deletion."""
    original_archive(cfg, request["binding"])
    base, intent, complete = node_reclamation_records(cfg, request)
    require(pf.read_bytes(Path(str(base) + ".intent.json")) == pf.encoded(intent)
            and pf.read_bytes(Path(str(base) + ".json")) == pf.encoded(complete)
            and not os.path.lexists(cfg["episode"])
            and not os.path.lexists(Path(cfg["node_work_parent"]) / (".reclaim-" + cfg["retention_id"])),
            "node_reclamation_unverified", cfg["episode"])
    return complete


def reclaim_node(cfg, request):
    retained_node(cfg, request)
    original_archive(cfg, request["binding"])
    base, intent, complete = node_reclamation_records(cfg, request)
    done = Path(str(base) + ".json")
    if done.exists():
        require(pf.same(pf.parse(pf.read_bytes(done), "node reclamation"), complete)
                and not os.path.lexists(cfg["episode"]), "immutable_output_conflict", str(done))
        return complete
    observed = inspect_node(cfg, request["binding"])
    require(pf.same(observed, request["source"]), "source_changed", cfg["episode"])
    publish(Path(str(base) + ".intent.json"), intent)
    # Evidence is already hash-bound; retain these original documents in memory
    # solely to repeat the live process test after the atomic rename.
    exported = pf.node_export(cfg["episode"], cfg["node_archive_receipt"])
    remove_tree(Path(cfg["episode"]), observed["tree"], ".reclaim-" + cfg["retention_id"],
                lambda: supervisor_stopped(exported))
    publish(done, complete)
    return complete


def node_action(action, request, stream):
    cfg, binding = node_paths(request)
    with node_parents(cfg):
        if action == "inspect":
            return inspect_node(cfg, binding)
        if action == "install":
            original_archive(cfg, binding)
            return install_node(cfg, request, stream)
        if action == "verify":
            original_archive(cfg, binding)
            return retained_node(cfg, request)
        if action == "verify-reclaimed":
            return verify_reclaimed_node(cfg, request)
        if action == "reclaim":
            return reclaim_node(cfg, request)
        if action == "public-key":
            with Directory(cfg["node_public_keyring"], owned=True) as keyring:
                result = subprocess.run(["gpg", "--homedir", str(keyring.path), "--batch", "--export", cfg["recipient"]],
                                        check=True, capture_output=True)
                keyring.check()
            require(result.stdout, "public_key_missing", cfg["recipient"])
            return dict(public_key=pf.blob(result.stdout), recipient=cfg["recipient"])
        raise ValueError("Unknown node operation")


class SSH:
    def __init__(self, cfg, operation):
        self.cfg, self.operation = cfg, operation

    def call(self, action, request, ciphertext=None):
        import shlex
        command = self.cfg["ssh_prefix"] + [self.cfg["ssh_host"], shlex.join(
            [self.cfg["node_python"], "-B", self.cfg["node_tool"], "_node", action])]
        stem = self.operation / (action + "-" + uuid.uuid4().hex)
        with open(str(stem) + ".stdout.log", "xb") as output, open(str(stem) + ".stderr.log", "xb") as error:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=error)
            try:
                process.stdin.write(pf.encoded(request))
                if ciphertext is not None:
                    with pf.regular(ciphertext) as source:
                        shutil.copyfileobj(source, process.stdin, 1024 * 1024)
                process.stdin.close()
                code = process.wait()
            finally:
                if not process.stdin.closed:
                    process.stdin.close()
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                for log in (output, error):
                    log.flush()
                    os.fsync(log.fileno())
        result = pf.parse(pf.read_bytes(str(stem) + ".stdout.log"), "node operation")
        require(code == 0 and result.get("status") == "complete", "node_operation_failed", str(stem))
        return result["result"]


def request_for(cfg, acceptance):
    node = {key: cfg[key] for key in NODE_FIELDS}
    if "node_public_keyring" in cfg:
        node["node_public_keyring"] = cfg["node_public_keyring"]
    return dict(node=node, binding=acceptance["binding"], tool_sha256=pf.hash_file(Path(__file__).absolute())["sha256"])


def copy_gateway(cfg, gateway, bundle):
    source = Path(cfg["gateway_root"]) / "raw" / cfg["execution_id"]
    destination = bundle / "raw" / cfg["execution_id"]
    destination.mkdir(parents=True, mode=0o700)
    for name, item in gateway["tree"]["entries"].items():
        path = destination / name
        if item["kind"] == "directory":
            path.mkdir(mode=item["mode"])
        else:
            with pf.regular(source / name) as incoming, path.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            os.chmod(path, item["mode"])
            os.utime(path, ns=(item["mtime_ns"], item["mtime_ns"]))
        os.chown(path, item["uid"], item["gid"], follow_symlinks=False)
    for name, item in reversed(list(gateway["tree"]["entries"].items())):
        if item["kind"] == "directory":
            os.utime(destination / name, ns=(item["mtime_ns"], item["mtime_ns"]))
    metadata = gateway["tree"]["root_metadata"]
    os.chmod(destination, metadata["mode"])
    os.chown(destination, metadata["uid"], metadata["gid"], follow_symlinks=False)
    os.utime(destination, ns=(metadata["mtime_ns"], metadata["mtime_ns"]))
    with Directory(source, owned=True) as directory:
        require(pf.same(tree(directory), gateway["tree"]), "source_changed", str(source))


def write_raw(path, raw):
    with Directory(path.parent, owned=True) as parent:
        with os.fdopen(parent.create(path.name), "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(parent.fd)


def bundle_metadata(acceptance, gateway):
    """Small original documents; the large node export is indexed separately."""
    return {
        "outcome.json": acceptance["original_raw"], "evidence.json": acceptance["evidence_raw"],
        "owned-processes.json": acceptance["ownership_raw"],
        "accepted.json": pf.encoded(acceptance["accepted"]), "postflight.json": acceptance["raw"]["postflight"],
        "node-archive-receipt.json": acceptance["raw"]["archive_receipt"],
        "gateway-journal.jsonl": pf.unblob(gateway["journal"], "gateway journal"),
        "gateway-index.json": pf.encoded(gateway),
    }


def bundle_members(cfg, acceptance, gateway):
    """Derive expected regular members from originals, never from staging bytes."""
    metadata = dict(bundle_metadata(acceptance, gateway), **{"node-export.json": acceptance["raw"]["node_export"]})
    prefix = "raw/" + cfg["execution_id"] + "/"
    expected = {prefix + name: value for name, value in hashes(gateway["tree"]).items()}
    expected.update({name: dict(sha256=pf.sha(raw), bytes=len(raw)) for name, raw in metadata.items()})
    return metadata, expected


def encrypt_bundle(cfg, acceptance, gateway, operation, transport, request):
    metadata, expected = bundle_members(cfg, acceptance, gateway)
    bundle = new_directory(operation, "bundle")
    copy_gateway(cfg, gateway, bundle)
    for name, raw in metadata.items():
        write_raw(bundle / name, raw)
    keyring = Path(cfg["controller_keyring"])
    if "node_public_keyring" in cfg:
        exported = transport.call("public-key", request)
        require(exported.get("recipient") == cfg["recipient"], "recipient", "Node public key")
        keyring = new_directory(operation, "public-keyring")
        public_key = pf.unblob(exported["public_key"], "node public key")
        write_raw(operation / "recipient.public.gpg", public_key)
        with (operation / "key-import.stderr.log").open("xb") as error:
            subprocess.run(["gpg", "--homedir", str(keyring), "--batch", "--import"], input=public_key,
                           stdout=subprocess.DEVNULL, stderr=error, check=True)
    with Directory(bundle, owned=True) as directory, Directory(keyring, owned=True) as key_guard:
        before = tree(directory)
        require(hashes(before) == expected, "staging_source_mismatch", "Bundle differs from the original gateway snapshot or metadata")
        archived = archiver.archive(bundle, operation, keyring, cfg["recipient"], cfg["execution_id"])
        require(pf.same(tree(directory), before), "source_changed", "Gateway bundle changed during encryption")
        key_guard.check()
    archive_raw = pf.read_bytes(archived["receipt"])
    archive = pf.parse(archive_raw, "gateway archive")
    restored = pf.restore_archive(archive["archive"], cfg["controller_keyring"], archive, expected,
                                  {"outcome.json": acceptance["original_raw"], "evidence.json": acceptance["evidence_raw"]})
    return dict(local_archive=archive["archive"], archive_receipt=pf.blob(archive_raw),
                ciphertext=dict(sha256=archive["archive_sha256"], bytes=archive["archive_bytes"]),
                controller_restoration=restored, expected_members_sha256=pf.sha(pf.encoded(expected)),
                temporary_bundle=dict(path=str(bundle), tree=before))


@contextlib.contextmanager
def operation_lock(cfg):
    with Directory(cfg["controller_parent"], owned=True) as parent:
        fd = os.open("." + cfg["execution_id"] + ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                     0o600, dir_fd=parent.fd)
        try:
            require(stat.S_ISREG(os.fstat(fd).st_mode), "unsafe_lock", cfg["execution_id"])
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parent.check()
            yield parent
            parent.check()
        finally:
            os.close(fd)


def allowed_parents(cfg):
    return dict(controller=cfg["controller_parent"], gateway_raw=str(Path(cfg["gateway_root"]) / "raw"),
                node_work=cfg["node_work_parent"], node_archive=cfg["node_archive_parent"], node_receipts=cfg["node_receipts_parent"])


def receipt_members(cfg, acceptance, receipt, expected):
    require(receipt.get("schema") == "t3-evidence-retention-v1" and receipt.get("retention_id") == cfg["retention_id"]
            and pf.same(receipt.get("binding"), acceptance["binding"])
            and pf.same(receipt.get("allowed_parents"), allowed_parents(cfg))
            and receipt.get("source_deleted") is False, "retention_binding", "Immutable retention receipt differs")
    wire = receipt["wire"]
    operation = Path(cfg["controller_parent"]) / cfg["retention_id"]
    local_archive = under(wire["local_archive"], str(operation), direct=True)
    archive = pf.parse(pf.unblob(wire["archive_receipt"], "wire archive receipt"), "wire archive receipt")
    pf.archive_binding(archive, pf.parse(acceptance["original_raw"], "original outcome"),
                       acceptance["original_raw"], acceptance["evidence_raw"])
    require(archive.get("archive") == str(local_archive) and archive.get("source") == str(operation / "bundle")
            and archive.get("recipient_fingerprint") == cfg["recipient"]
            and pf.same(wire["ciphertext"], dict(sha256=archive["archive_sha256"], bytes=archive["archive_bytes"])),
            "retention_binding", "Wire archive receipt differs")
    require(pf.same(wire.get("controller_restoration"), dict(archive_sha256=wire["ciphertext"]["sha256"],
                    verified_files=len(expected), verified_plaintext_bytes=sum(row["bytes"] for row in expected.values()))),
            "retention_binding", "Original-member restoration totals differ")
    require(wire.get("expected_members_sha256") == pf.sha(pf.encoded(expected)),
            "retention_binding", "Missing original-member verification; use a fresh retention identity")
    return local_archive, archive


def check_receipt(cfg, acceptance, receipt):
    _, expected = bundle_members(cfg, acceptance, receipt["gateway"])
    local_archive, archive = receipt_members(cfg, acceptance, receipt, expected)
    wire = receipt["wire"]
    # Reclamation cannot rely on a claimed successful restore of staging bytes.
    # Recheck the decrypted members against the original source-derived index.
    restored = pf.restore_archive(local_archive, cfg["controller_keyring"], archive, expected,
                                  {"outcome.json": acceptance["original_raw"], "evidence.json": acceptance["evidence_raw"]})
    require(pf.same(restored, wire["controller_restoration"]), "retention_binding", "Wire restoration differs")
    return dict(ciphertext=wire["ciphertext"], gateway_sha256=pf.sha(pf.encoded(receipt["gateway"])))


def retain(cfg, *, transport_factory=SSH):
    cfg = config(cfg)
    with operation_lock(cfg), Directory(cfg["gateway_root"], owned=True) as gateway_root:
        acceptance = load_acceptance(cfg)
        operation = Path(cfg["controller_parent"]) / cfg["retention_id"]
        path = operation / "retention.json"
        if os.path.lexists(path):
            receipt = pf.parse(pf.read_bytes(path), "retention receipt")
            request = dict(request_for(cfg, acceptance), **check_receipt(cfg, acceptance, receipt))
            result = transport_factory(cfg, operation).call("verify", request)
            require(pf.same(result, receipt["node_transfer"]), "retention_binding", "Node transfer receipt")
            return receipt
        operation = new_directory(cfg["controller_parent"], cfg["retention_id"])
        transport, request = transport_factory(cfg, operation), request_for(cfg, acceptance)
        source = transport.call("inspect", request)
        gateway = gateway_snapshot(cfg, acceptance)
        wire = encrypt_bundle(cfg, acceptance, gateway, operation, transport, request)
        require(pf.same(gateway_snapshot(cfg, acceptance), gateway), "source_changed", "Gateway changed during encryption")
        transfer_request = dict(request, ciphertext=wire["ciphertext"], gateway_sha256=pf.sha(pf.encoded(gateway)))
        transferred = transport.call("install", transfer_request, wire["local_archive"])
        require(pf.same(transport.call("verify", transfer_request), transferred), "ciphertext_hash_mismatch", "Node transfer changed")
        require(pf.same(transport.call("inspect", request), source), "source_changed", "Node source changed during retention")
        require(pf.same(load_acceptance(cfg)["binding"], acceptance["binding"]), "accepted_changed", cfg["execution_id"])
        require(pf.same(gateway_snapshot(cfg, acceptance), gateway), "source_changed", "Gateway changed during transfer")
        gateway_root.check()
        receipt = dict(schema="t3-evidence-retention-v1", retention_id=cfg["retention_id"], binding=acceptance["binding"],
                       allowed_parents=allowed_parents(cfg), gateway=gateway, wire=wire, node_transfer=transferred,
                       node_source=source, source_deleted=False, model_replay_allowed=False,
                       scientific_credit_claimed=False)
        publish(path, receipt)
        return receipt


def reclaim_staging(operation, wire):
    """Remove only this tool's exact temporary plaintext copy, explicitly on reclaim."""
    staging = wire["temporary_bundle"]
    path = under(staging["path"], str(operation), direct=True)
    require(path.name == "bundle", "retention_binding", "Unexpected staging path")
    marker = operation / "staging-reclamation.json"
    done = dict(schema="t3-retention-staging-reclamation-v1", bundle=str(path),
                tree_sha256=pf.sha(pf.encoded(staging["tree"])), source_deleted=True)
    if os.path.lexists(marker):
        require(pf.same(pf.parse(pf.read_bytes(marker), "staging reclamation"), done)
                and not os.path.lexists(path), "immutable_output_conflict", str(marker))
        return
    publish(operation / "staging-reclamation-intent.json",
            dict(done, schema="t3-retention-staging-reclamation-intent-v1", source_deleted=False))
    remove_tree(path, staging["tree"], ".staging-reclaim")
    publish(marker, done)


def reclaim(cfg, *, transport_factory=SSH):
    cfg = config(cfg)
    with operation_lock(cfg), Directory(cfg["gateway_root"], owned=True) as gateway_root:
        acceptance = load_acceptance(cfg)
        operation = Path(cfg["controller_parent"]) / cfg["retention_id"]
        receipt_raw = pf.read_bytes(operation / "retention.json")
        receipt = pf.parse(receipt_raw, "retention receipt")
        request = dict(request_for(cfg, acceptance), **check_receipt(cfg, acceptance, receipt),
                       retention_sha256=pf.sha(receipt_raw), source=receipt["node_source"])
        transport = transport_factory(cfg, operation)
        require(pf.same(transport.call("verify", request), receipt["node_transfer"]), "retention_binding", "Node ciphertext")
        raw_source = Path(cfg["gateway_root"]) / "raw" / cfg["execution_id"]
        intent = dict(schema="t3-reclamation-intent-v1", retention_sha256=pf.sha(receipt_raw), binding=acceptance["binding"],
                      allowed_parents=allowed_parents(cfg), gateway_source=str(raw_source), node_source=cfg["episode"],
                      node_transfer=receipt["node_transfer"], node_archive=acceptance["binding"]["archive"],
                      explicit_reclaim=True)
        request["intent_sha256"] = pf.sha(pf.encoded(intent))
        done_path = operation / "reclamation.json"
        if os.path.lexists(done_path):
            done = pf.parse(pf.read_bytes(done_path), "reclamation")
            node_done = pf.parse(pf.read_bytes(operation / "node-reclamation.json"), "node reclamation")
            require(done.get("schema") == "t3-evidence-reclamation-v1"
                    and done.get("execution_id") == cfg["execution_id"] and done.get("case_id") == cfg["case_id"]
                    and done.get("retention_sha256") == pf.sha(receipt_raw)
                    and done.get("intent_sha256") == request["intent_sha256"]
                    and done.get("node_reclamation_sha256") == pf.sha(pf.encoded(node_done))
                    and done.get("gateway_source_deleted") is True and done.get("node_source_deleted") is True
                    and done.get("accepted_ledger_modified") is False and not os.path.lexists(raw_source)
                    and pf.read_bytes(operation / "reclamation-intent.json") == pf.encoded(intent),
                    "immutable_output_conflict", str(done_path))
            require(pf.same(transport.call("reclaim", request), node_done), "node_reclamation_unverified", cfg["episode"])
            reclaim_staging(operation, receipt["wire"])
            return done
        require(pf.same(gateway_snapshot(cfg, acceptance), receipt["gateway"]), "source_changed", "Gateway changed since retention")
        request["intent_sha256"] = publish(operation / "reclamation-intent.json", intent)
        node_done = transport.call("reclaim", request)
        require(node_done.get("source_deleted") is True and node_done.get("source") == cfg["episode"]
                and node_done.get("execution_id") == cfg["execution_id"] and node_done.get("case_id") == cfg["case_id"],
                "node_reclamation_unverified", cfg["episode"])
        publish(operation / "node-reclamation.json", node_done)
        reclaim_staging(operation, receipt["wire"])
        require(pf.same(load_acceptance(cfg)["binding"], acceptance["binding"]), "accepted_changed", cfg["execution_id"])
        require(pf.same(gateway_snapshot(cfg, acceptance), receipt["gateway"]), "source_changed", "Gateway changed before reclaim")

        def closed_gateway():
            require(journal(cfg["gateway_root"], cfg["execution_id"])[1] == pf.unblob(receipt["gateway"]["journal"], "journal"),
                    "gateway_pending_or_changed", cfg["execution_id"])
            gateway_root.check()

        remove_tree(raw_source, receipt["gateway"]["tree"], ".reclaim-" + cfg["retention_id"], closed_gateway)
        done = dict(schema="t3-evidence-reclamation-v1", retention_sha256=pf.sha(receipt_raw),
                    intent_sha256=request["intent_sha256"], execution_id=cfg["execution_id"], case_id=cfg["case_id"],
                    node_source_deleted=True, gateway_source_deleted=True,
                    node_reclamation_sha256=pf.sha(pf.encoded(node_done)), accepted_ledger_modified=False)
        publish(done_path, done)
        return done


def local_copy_paths(cfg, study_root, receipt):
    study = absolute(str(study_root))
    require(study != Path("/"), "unsafe_study_root", str(study))
    operation = under(cfg["controller_parent"], str(study)) / cfg["retention_id"]
    for key in ("accepted", "postflight", "archive_receipt", "node_export", "gateway_root"):
        under(cfg[key], str(study))
    wire = under(receipt["wire"]["local_archive"], str(operation), direct=True)
    require(re.fullmatch(re.escape(cfg["execution_id"]) + r"-[0-9]+\.tar\.gpg", wire.name),
            "local_copy_path", "Not this attempt's generated wire ciphertext")
    paths = {"wire": wire, "node_export": absolute(cfg["node_export"])}
    protected = [absolute(cfg[key]) for key in ("accepted", "postflight", "archive_receipt", "controller_keyring",
                 "gateway_root", "node_archive_parent", "node_receipts_parent", "node_tool", "node_python")]
    protected_names = {"keys", "keyring", "keyrings", "input", "inputs", "runtime", "runtimes", "checkpoint",
                       "checkpoints", "plans", "config", "configs", "source", "sources", "src"}
    for path in paths.values():
        under(str(path), str(study))
        require(not any(path == item or path.is_relative_to(item) for item in protected)
                and not protected_names.intersection(path.relative_to(study).parts[:-1]),
                "protected_local_path", str(path))
    require(len(set(paths.values())) == 2, "local_copy_path", "Distinct local copies required")
    return study, operation, paths


def local_prior_reclamation(cfg, acceptance, receipt, receipt_raw, operation):
    """Require every existing immutable completion, not merely absent sources."""
    wire = receipt["wire"]
    raw_source = Path(cfg["gateway_root"]) / "raw" / cfg["execution_id"]
    intent = dict(schema="t3-reclamation-intent-v1", retention_sha256=pf.sha(receipt_raw), binding=acceptance["binding"],
                  allowed_parents=allowed_parents(cfg), gateway_source=str(raw_source), node_source=cfg["episode"],
                  node_transfer=receipt["node_transfer"], node_archive=acceptance["binding"]["archive"], explicit_reclaim=True)
    node_intent = dict(schema="t3-node-reclamation-intent-v1", binding=acceptance["binding"],
                       retention_sha256=pf.sha(receipt_raw), controller_intent_sha256=pf.sha(pf.encoded(intent)),
                       source=cfg["episode"], source_verification=receipt["node_source"], retained_wire=receipt["node_transfer"],
                       allowed_parents={key: cfg[key] for key in ("node_work_parent", "node_archive_parent", "node_receipts_parent")})
    node_done = dict(schema="t3-node-reclamation-v1", intent_sha256=pf.sha(pf.encoded(node_intent)),
                     execution_id=cfg["execution_id"], case_id=cfg["case_id"], source=cfg["episode"], source_deleted=True)
    done = dict(schema="t3-evidence-reclamation-v1", retention_sha256=pf.sha(receipt_raw),
                intent_sha256=pf.sha(pf.encoded(intent)), execution_id=cfg["execution_id"], case_id=cfg["case_id"],
                node_source_deleted=True, gateway_source_deleted=True,
                node_reclamation_sha256=pf.sha(pf.encoded(node_done)), accepted_ledger_modified=False)
    staging = wire["temporary_bundle"]
    require(staging["path"] == str(operation / "bundle"), "retention_binding", "Unexpected staging path")
    staged_done = dict(schema="t3-retention-staging-reclamation-v1", bundle=staging["path"],
                       tree_sha256=pf.sha(pf.encoded(staging["tree"])), source_deleted=True)
    originals = {"retention.json": receipt_raw, "reclamation-intent.json": pf.encoded(intent),
                 "reclamation.json": pf.encoded(done), "node-reclamation.json": pf.encoded(node_done),
                 "staging-reclamation.json": pf.encoded(staged_done), "staging-reclamation-intent.json": pf.encoded(
                     dict(staged_done, schema="t3-retention-staging-reclamation-intent-v1", source_deleted=False))}
    sidecar = Path(wire["local_archive"]).with_suffix("").with_suffix(".receipt.json")
    originals[sidecar.name] = pf.unblob(wire["archive_receipt"], "wire archive receipt")
    for name, raw in originals.items():
        require(pf.read_bytes(operation / name) == raw, "prior_reclamation_unverified", name)
    for path in (raw_source, operation / "bundle", operation / ".staging-reclaim",
                 raw_source.parent / (".reclaim-" + cfg["retention_id"])):
        require(not os.path.lexists(path), "prior_reclamation_unverified", str(path))
    require(journal(cfg["gateway_root"], cfg["execution_id"])[1] == pf.unblob(receipt["gateway"]["journal"], "gateway journal"),
            "gateway_pending_or_changed", cfg["execution_id"])
    request = dict(request_for(cfg, acceptance), ciphertext=wire["ciphertext"],
                   gateway_sha256=pf.sha(pf.encoded(receipt["gateway"])), retention_sha256=pf.sha(receipt_raw),
                   source=receipt["node_source"], intent_sha256=pf.sha(pf.encoded(intent)))
    return dict(request=request, node_done=node_done, reclamation_sha256=pf.sha(pf.encoded(done)),
                preserved={str(operation / name): dict(sha256=pf.sha(raw), bytes=len(raw)) for name, raw in originals.items()})


def local_original_proof(cfg, acceptance, receipt, preserved):
    _, expected = bundle_members(cfg, acceptance, receipt["gateway"])
    return dict(schema="t3-local-copy-original-proof-v1", binding=acceptance["binding"], config_sha256=pf.sha(pf.encoded(cfg)),
                original_documents={name: pf.blob(raw) for name, raw in {
                    "outcome.json": acceptance["original_raw"], "evidence.json": acceptance["evidence_raw"],
                    "owned-processes.json": acceptance["ownership_raw"]}.items()},
                source_verification=acceptance["exported"]["source_verification"],
                node_export=dict(sha256=pf.sha(acceptance["raw"]["node_export"]), bytes=len(acceptance["raw"]["node_export"])),
                wire_members=expected, controller_restoration=receipt["wire"]["controller_restoration"], preserved=preserved)


def local_proof_acceptance(cfg, receipt, proof):
    """Explicit finalized validation from independently original-bound small metadata."""
    acceptance = acceptance_metadata(cfg)
    require(proof.get("schema") == "t3-local-copy-original-proof-v1"
            and proof.get("config_sha256") == pf.sha(pf.encoded(cfg))
            and pf.same(proof.get("binding"), acceptance["binding"]), "local_proof_binding", "Original proof identity/config")
    originals = proof["original_documents"]
    require(set(originals) == {"outcome.json", "evidence.json", "owned-processes.json"}, "local_proof_binding", "Original document set")
    raw = {name: pf.unblob(value, name) for name, value in originals.items()}
    acceptance.update(original_raw=raw["outcome.json"], evidence_raw=raw["evidence.json"], ownership_raw=raw["owned-processes.json"])
    archive = acceptance["binding"]["archive"]
    pf.archive_binding(archive, pf.parse(raw["outcome.json"], "original outcome"), raw["outcome.json"], raw["evidence.json"])
    episode_members = pf.index_files(pf.parse(raw["evidence.json"], "original evidence"))
    require(pf.same(episode_members.get("owned-processes.json"), dict(sha256=pf.sha(raw["owned-processes.json"]),
                    bytes=len(raw["owned-processes.json"]))), "local_proof_binding", "Original ownership index")
    source_raw = pf.unblob(proof["source_verification"], "source verification")
    source = pf.parse(source_raw, "source verification")
    require(pf.sha(source_raw) == acceptance["binding"]["source_verification_sha256"]
            and source.get("schema") == "t3-source-verification-v1"
            and source.get("case_id") == cfg["case_id"] and source.get("execution_id") == cfg["execution_id"]
            and source.get("source") == cfg["episode"] and source.get("node") == archive["node"]
            and source.get("evidence_sha256") == archive["evidence_sha256"]
            and source.get("outcome_sha256") == archive["outcome_sha256"]
            and source.get("archive_receipt_sha256") == acceptance["binding"]["archive_receipt_sha256"]
            and pf.same(source.get("ciphertext"), dict(sha256=archive["archive_sha256"], bytes=archive["archive_bytes"]))
            and source.get("verified_files") == len(episode_members)
            and source.get("verified_plaintext_bytes") == sum(item["bytes"] for item in episode_members.values())
            and source.get("indexed_regular_files_verified") is True and source.get("source_symlinks_followed") is False
            and source.get("stopped_ownership_verified") is True and source.get("archive_fully_restored_on_controller") is False,
            "local_proof_binding", "Original source verification differs")
    episode_members.update({name: dict(sha256=pf.sha(raw[name]), bytes=len(raw[name])) for name in ("outcome.json", "evidence.json")})
    require(pf.same(hashes(receipt["node_source"]["tree"]), episode_members)
            and pf.same(receipt["node_source"]["binding"], acceptance["binding"]), "local_proof_binding", "Original node member index")
    exported = proof["node_export"]
    require(exported.get("sha256") == acceptance["binding"]["node_export_sha256"]
            and type(exported.get("bytes")) is int and exported["bytes"] > 0, "local_proof_binding", "Original export descriptor")
    metadata = bundle_metadata(acceptance, receipt["gateway"])
    expected = {"raw/" + cfg["execution_id"] + "/" + name: value for name, value in hashes(receipt["gateway"]["tree"]).items()}
    expected.update({name: dict(sha256=pf.sha(value), bytes=len(value)) for name, value in metadata.items()})
    expected["node-export.json"] = exported
    require(pf.same(expected, proof["wire_members"])
            and pf.same(proof["controller_restoration"], receipt["wire"]["controller_restoration"]),
            "local_proof_binding", "Original wire-member/restoration proof differs")
    receipt_members(cfg, acceptance, receipt, expected)
    return acceptance, episode_members


def local_restore_index(cfg, receipt, proof, episode_members, operation):
    archive, wire = receipt["binding"]["archive"], receipt["wire"]
    remote_wire = receipt["node_transfer"]["archive"]
    return dict(ssh_host=cfg["ssh_host"], ssh_prefix=cfg["ssh_prefix"], recipient=cfg["recipient"],
                controller_keyring=cfg["controller_keyring"], original_member_index=str(operation / "local-copy-proof.json"),
                episode=dict(archive=archive["archive"], receipt=cfg["node_archive_receipt"],
                             ciphertext=dict(sha256=archive["archive_sha256"], bytes=archive["archive_bytes"]),
                             original_members=episode_members,
                             archive_fully_restored_on_controller=receipt["node_source"]["archive_fully_restored_on_controller"]),
                wire=dict(archive=remote_wire, transfer_receipt=str(Path(remote_wire).parent / "transfer.json"),
                          ciphertext=wire["ciphertext"], controller_restoration=proof["controller_restoration"],
                          local_destination=wire["local_archive"]),
                node_export=dict(archive=remote_wire, member="node-export.json", destination=cfg["node_export"], **proof["node_export"]),
                source_commands_require_restoration=True)


def rename_noreplace(source_fd, source, destination_fd, destination):
    """Linux atomic no-clobber quarantine, including a racing destination creation."""
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    require(rename is not None, "quarantine_unsupported", "renameat2(RENAME_NOREPLACE) is required")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(source_fd, os.fsencode(source), destination_fd, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), source)


def local_file_record(parent, name, fd, study, expected=None, *, renamed=False):
    parent.check()
    reject_mounts(fd, boundary=study.path)
    info = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
    require(inode(info) == inode(os.fstat(fd)) and info.st_dev == os.fstat(study.fd).st_dev,
            "source_changed", str(parent.path / name))
    os.lseek(fd, 0, os.SEEK_SET)
    record = file_record(fd)
    current = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
    require(inode(current) == record["identity"]
            and (current.st_size, current.st_mtime_ns, current.st_ctime_ns, current.st_nlink) ==
                (record["bytes"], record["mtime_ns"], record["ctime_ns"], 1),
            "source_changed", str(parent.path / name))
    if expected is not None:
        # rename changes ctime, but cannot excuse any other identity/metadata/byte change.
        observed, original = dict(record), dict(expected)
        if renamed:
            observed.pop("ctime_ns")
            original.pop("ctime_ns")
        require(pf.same(observed, original), "source_changed", str(parent.path / name))
    parent.check()
    return record


def remove_local_copies(targets, parents, files, study, before_unlink):
    """Stage BOTH exact files before unlinking either; interrupted state is retained."""
    with contextlib.ExitStack() as stack:
        holdings = {}
        for role, target in targets.items():
            path, quarantine = Path(target["path"]), Path(target["quarantine"])
            parent = parents[role]
            local_file_record(parent, path.name, files[role], study, target["record"])
            os.mkdir(quarantine.name, 0o700, dir_fd=parent.fd)
            os.fsync(parent.fd)
            holding = stack.enter_context(Directory(quarantine, owned=True))
            require(not os.listdir(holding.fd), "local_reclamation_interrupted", str(quarantine))
            rename_noreplace(parent.fd, path.name, holding.fd, "source")
            os.fsync(parent.fd)
            os.fsync(holding.fd)
            local_file_record(holding, "source", files[role], study, target["record"], renamed=True)
            holdings[role] = holding
        before_unlink()
        for role, target in targets.items():
            holding = holdings[role]
            require(os.listdir(holding.fd) == ["source"], "source_changed", str(holding.path))
            local_file_record(holding, "source", files[role], study, target["record"], renamed=True)
        for role, target in targets.items():
            holding = holdings[role]
            local_file_record(holding, "source", files[role], study, target["record"], renamed=True)
            os.unlink("source", dir_fd=holding.fd)
            os.fsync(holding.fd)
        for role, target in targets.items():
            parents[role].check()
            holdings[role].check()
            os.rmdir(Path(target["quarantine"]).name, dir_fd=parents[role].fd)
            os.fsync(parents[role].fd)


def reclaim_local(cfg, study_root, *, transport_factory=SSH):
    cfg = config(cfg)
    operation = Path(cfg["controller_parent"]) / cfg["retention_id"]
    receipt_raw = pf.read_bytes(operation / "retention.json")
    receipt = pf.parse(receipt_raw, "retention receipt")
    study_path, operation, paths = local_copy_paths(cfg, study_root, receipt)
    proof_path, intent_path, done_path = (operation / name for name in
                                        ("local-copy-proof.json", "local-copy-reclamation-intent.json", "local-copy-reclamation.json"))
    with Directory(study_path, owned=True) as study, operation_lock(cfg), contextlib.ExitStack() as stack:
        operation_guard = stack.enter_context(Directory(operation, owned=True))
        parents = {role: stack.enter_context(Directory(path.parent, owned=True)) for role, path in paths.items()}
        transport = transport_factory(cfg, operation)
        completed = os.path.lexists(done_path)
        if completed:
            proof_raw, intent_raw = pf.read_bytes(proof_path), pf.read_bytes(intent_path)
            proof, intent = pf.parse(proof_raw, "local original proof"), pf.parse(intent_raw, "local reclamation intent")
            targets = intent["targets"]
        else:
            require(not os.path.lexists(proof_path) and not os.path.lexists(intent_path), "local_reclamation_interrupted",
                    "Original proof/intent exists without completion; preserve all copies for explicit recovery")
            files, targets = {}, {}
            for role, path in paths.items():
                quarantine = path.parent / (".local-copy-reclaim-" + cfg["retention_id"] + "-" + role)
                require(not os.path.lexists(quarantine), "local_reclamation_interrupted", str(quarantine))
                fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parents[role].fd)
                stack.callback(os.close, fd)
                files[role] = fd
                targets[role] = dict(path=str(path), quarantine=str(quarantine), parent_chain=parents[role].chain,
                                     record=local_file_record(parents[role], path.name, fd, study))
            acceptance = load_acceptance(cfg)
            check_receipt(cfg, acceptance, receipt)
            prior = local_prior_reclamation(cfg, acceptance, receipt, receipt_raw, operation)
            proof = local_original_proof(cfg, acceptance, receipt, prior["preserved"])
            proof_raw = pf.encoded(proof)
        acceptance, episode_members = local_proof_acceptance(cfg, receipt, proof)
        prior = local_prior_reclamation(cfg, acceptance, receipt, receipt_raw, operation)
        require(pf.same(proof["preserved"], prior["preserved"]), "local_proof_binding", "Immutable prior receipts changed")
        require(set(targets) == set(paths), "local_copy_path", "Exactly two deletion targets required")
        expected_hashes = {"wire": receipt["wire"]["ciphertext"], "node_export": proof["node_export"]}
        for role, path in paths.items():
            target = targets[role]
            require(target["path"] == str(path)
                    and target["quarantine"] == str(path.parent / (".local-copy-reclaim-" + cfg["retention_id"] + "-" + role))
                    and pf.same(target["parent_chain"], parents[role].chain)
                    and pf.same({key: target["record"][key] for key in ("sha256", "bytes")}, expected_hashes[role]),
                    "local_copy_path", "Exact path, identity or original ciphertext/export hash differs")
        restore = local_restore_index(cfg, receipt, proof, episode_members, operation)
        expected_intent = dict(schema="t3-local-copy-reclamation-intent-v1", execution_id=cfg["execution_id"],
                               case_id=cfg["case_id"], retention_id=cfg["retention_id"], study_root=str(study_path),
                               study_chain=study.chain, config_sha256=pf.sha(pf.encoded(cfg)), binding=acceptance["binding"],
                               retention_sha256=pf.sha(receipt_raw), reclamation_sha256=prior["reclamation_sha256"],
                               proof_sha256=pf.sha(proof_raw), targets=targets, restore=restore, explicit_reclaim_local=True)
        done = dict(expected_intent, schema="t3-local-copy-reclamation-v1", intent_sha256=pf.sha(pf.encoded(expected_intent)),
                    local_wire_ciphertext_deleted=True, node_export_deleted=True, accepted_ledger_modified=False,
                    remote_ciphertexts_preserved=True, scientific_credit_claimed=False, model_replay_allowed=False)

        def revalidate():
            study.check()
            operation_guard.check()
            for parent in parents.values():
                parent.check()
                reject_mounts(parent.fd, boundary=study_path, descendants=False)
            current, _ = local_proof_acceptance(cfg, receipt, proof)
            observed = local_prior_reclamation(cfg, current, receipt, receipt_raw, operation)
            require(pf.same(observed, prior), "local_proof_binding", "Prior custody changed")
            require(pf.same(transport.call("verify-reclaimed", prior["request"]), prior["node_done"]),
                    "node_reclamation_unverified", "Remote ciphertexts or completion differ")

        revalidate()
        if completed:
            require(intent_raw == pf.encoded(expected_intent) and pf.read_bytes(done_path) == pf.encoded(done),
                    "immutable_output_conflict", str(done_path))
            require(all(not os.path.lexists(target[key]) for target in targets.values() for key in ("path", "quarantine")),
                    "local_reclamation_interrupted", "Completed copies/quarantines must remain absent")
            return done
        publish(proof_path, proof)
        publish(intent_path, expected_intent)

        def before_unlink():
            require(pf.read_bytes(proof_path) == proof_raw and pf.read_bytes(intent_path) == pf.encoded(expected_intent),
                    "immutable_output_conflict", "Finalization proof/intent changed")
            revalidate()

        remove_local_copies(targets, parents, files, study, before_unlink)
        require(all(not os.path.lexists(target[key]) for target in targets.values() for key in ("path", "quarantine")),
                "local_reclamation_interrupted", "Copies reappeared during finalization")
        publish(done_path, done)
        return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("retain", "reclaim", "reclaim-local"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "reclaim-local":
            command.add_argument("--study-root", type=Path, required=True)
    node = commands.add_parser("_node", help=argparse.SUPPRESS)
    node.add_argument("action", choices=("inspect", "install", "verify", "verify-reclaimed", "reclaim", "public-key"))
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "_node":
            request = sys.stdin.buffer.readline(16 * 1024 * 1024 + 1)
            require(request.endswith(b"\n") and len(request) <= 16 * 1024 * 1024, "transport_request", "Bounded complete JSON request")
            result = node_action(args.action, pf.parse(request, "node request"), sys.stdin.buffer)
        else:
            value = pf.parse(pf.read_bytes(args.config), "retention config")
            if args.command == "reclaim-local":
                require(str(args.config.absolute()) != value.get("node_export"), "protected_local_path", "Configuration is not an export")
                result = reclaim_local(value, args.study_root)
            else:
                result = (retain if args.command == "retain" else reclaim)(value)
        print(pf.encoded(dict(status="complete", result=result)).decode(), end="")
        return 0
    except (pf.Pending, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError,
            RuntimeError, subprocess.SubprocessError, tarfile.TarError) as error:
        print(pf.encoded(dict(status="blocked", reason=str(error), model_replay_allowed=False,
                             partial_evidence_preserved=True, scientific_credit_claimed=False)).decode(), end="")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
