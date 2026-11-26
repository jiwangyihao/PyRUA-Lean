#!/usr/bin/env python3
"""Archive one stopped T3 attempt; no scoring, replay, scheduler or source deletion."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def archive(episode, destination, keyring, recipient, execution_id):
    episode = episode.resolve(strict=True)
    destination = destination.resolve(strict=True)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", execution_id):
        raise ValueError("Invalid execution identity")
    if destination == episode or destination.is_relative_to(episode):
        raise ValueError("Archive destination must be outside the episode")
    outcome_path, evidence_path = episode / "outcome.json", episode / "evidence.json"
    outcome = json.loads(outcome_path.read_bytes())
    if outcome.get("execution_id") != execution_id:
        raise ValueError("Outcome belongs to a different execution")
    evidence = json.loads(evidence_path.read_bytes())
    if (evidence.get("execution_id") != execution_id or evidence.get("case") != outcome.get("case")
            or outcome.get("evidence", {}).get("manifest", {}).get("sha256") != sha256(evidence_path)):
        raise ValueError("Local evidence identity or hash differs")
    ownership_path = episode / "owned-processes.json"
    if ownership_path.exists():
        ownership = json.loads(ownership_path.read_bytes())
        if ownership.get("remaining") != []:
            raise ValueError("Owned descendants are not confirmed stopped")
    elif (episode / "worker-launch.json").exists():
        raise ValueError("Launched worker has no stopped-descendant evidence")
    stamp = str(time.time_ns())
    base = destination / (execution_id + "-" + stamp)
    partial = base.with_suffix(".tar.gpg.partial")
    final = base.with_suffix(".tar.gpg")
    receipt_path = base.with_suffix(".receipt.json")
    tar_error, encryption_error = base.with_suffix(".tar.stderr.log"), base.with_suffix(".gpg.stderr.log")
    outcome_hash, evidence_hash = sha256(outcome_path), sha256(evidence_path)
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    tar = encryption = None
    started = time.monotonic()
    try:
        with os.fdopen(fd, "wb") as output, tar_error.open("xb") as tar_log, encryption_error.open("xb") as gpg_log:
            tar = subprocess.Popen(
                ["tar", "--hard-dereference", "--sort=name", "--numeric-owner", "-czf", "-", "-C", str(episode), "."],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=tar_log)
            try:
                encryption = subprocess.Popen(
                    ["gpg", "--homedir", str(keyring), "--batch", "--trust-model", "always", "--compress-algo", "none",
                     "--cipher-algo", "AES256", "--recipient", recipient, "--encrypt"],
                    stdin=tar.stdout, stdout=output, stderr=gpg_log)
                tar.stdout.close()
                encryption_code = encryption.wait()
                tar_code = tar.wait()
                if encryption_code or tar_code:
                    raise RuntimeError(f"Archive pipeline failed: tar={tar_code}, encryption={encryption_code}")
            finally:
                for child in (tar, encryption):
                    if child is not None and child.poll() is None:
                        child.terminate()
                        child.wait(timeout=30)
            output.flush()
            os.fsync(output.fileno())
        if sha256(outcome_path) != outcome_hash or sha256(evidence_path) != evidence_hash:
            raise ValueError("Terminal evidence changed during archiving")
        os.rename(partial, final)
        receipt = {"schema": "t3-encrypted-attempt-archive-v1", "execution_id": execution_id,
                   "case_id": outcome["case"]["case_id"], "source": str(episode), "archive": str(final),
                   "archive_sha256": sha256(final), "archive_bytes": final.stat().st_size,
                   "outcome_sha256": outcome_hash, "evidence_sha256": evidence_hash,
                   "recipient_fingerprint": recipient, "node": os.uname().nodename,
                   "archiver_sha256": sha256(Path(__file__).resolve()),
                   "source_deleted": False, "scientific_credit_claimed": False,
                   "elapsed_s": time.monotonic() - started}
        with receipt_path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        directory_fd = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return dict(receipt, receipt=str(receipt_path))
    except BaseException:
        # Partial ciphertext and stderr are diagnostic evidence, never a valid archive.
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--keyring", type=Path, required=True)
    parser.add_argument("--recipient", required=True)
    parser.add_argument("--execution-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Fa-f0-9]{40,64}", args.recipient):
        parser.error("recipient must be a pinned full fingerprint")
    os.umask(0o077)
    print(json.dumps(archive(args.episode, args.destination, args.keyring, args.recipient, args.execution_id)), flush=True)


if __name__ == "__main__":
    main()
