#!/usr/bin/env python3
"""Prepare explicit T3 node plans; no dispatch, resource selection or model calls."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

from t3_gateway import execution_capability, private_secret


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def remote_path(value):
    if not isinstance(value, str):
        raise ValueError("Remote path must be a string")
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or str(path) != value or "\0" in value:
        raise ValueError("Remote path must be absolute and canonical")
    return path


def write_new(path, raw):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def prepare(args):
    manifest_raw = args.manifest.read_bytes()
    if digest(manifest_raw) != args.manifest_sha256:
        raise ValueError("Frozen manifest bytes differ")
    manifest = json.loads(manifest_raw)
    if manifest.get("schema") != "t3-case-manifest-v1":
        raise ValueError("Invalid manifest")
    if manifest.get("phase") == "confirmation":
        if args.selection is None:
            raise ValueError("Confirmation requires the explicit benchmark-selection record")
        selection = json.loads(args.selection.read_bytes())
        if (selection.get("schema") != "t3-benchmark-selection-v1"
                or selection.get("selected_benchmark") != manifest.get("benchmark")
                or selection.get("confirmation_manifest_sha256") != args.manifest_sha256):
            raise ValueError("Selection does not authorize this confirmation manifest")
    elif manifest.get("phase") != "pilot":
        raise ValueError("Unknown experimental phase")
    cases = {row["case_id"]: row for row in manifest["cases"]}
    if len(cases) != len(manifest["cases"]):
        raise ValueError("Duplicate source case")
    requested = json.loads(args.case_ids.read_bytes())
    if (not isinstance(requested, list) or not requested or any(not isinstance(x, str) for x in requested)
            or len(set(requested)) != len(requested) or not set(requested) <= cases.keys()):
        raise ValueError("Provide distinct existing frozen case IDs")
    accepted = [json.loads(line) for line in args.accepted.read_text().splitlines() if line]
    accepted_ids = set()
    for row in accepted:
        key = row["case"]["case_id"]
        if row.get("status") != "valid" or type(row.get("environment_success")) is not bool or key in accepted_ids:
            raise ValueError("Accepted ledger is not a unique valid-case ledger")
        accepted_ids.add(key)
    claimed = set(json.loads(args.claimed.read_bytes())) if args.claimed else set()
    if set(requested) & (accepted_ids | claimed):
        raise ValueError("Selected case was already accepted or dispatched")
    if not 1 <= args.attempts <= 3:
        raise ValueError("Prepare one to three explicit attempts; no unlimited retry authority")
    template = json.loads(args.template.read_bytes())
    placement = json.loads(args.placement.read_bytes())
    if placement.get("schema") != "t3-worker-placement-v1":
        raise ValueError("Invalid explicit worker placement")
    worker = placement["worker_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,71}", worker):
        raise ValueError("Invalid worker identity")
    if type(placement["gpu"]) is not int or placement["gpu"] < 0:
        raise ValueError("GPU must be selected explicitly by the operator")
    source, coordinator = (remote_path(placement[key]) for key in ("source_root", "coordinator_root"))
    remote_root = remote_path(placement["node_input_root"]) / worker
    work_parent = remote_path(placement["work_parent"])
    gateway = json.loads(args.gateway_ready.read_bytes())
    if gateway.get("schema") != "t3-gateway-ready-v1" or gateway.get("signing_key_controller_only") is not True:
        raise ValueError("Use the dedicated controller gateway")
    key = private_secret(gateway["signing_key_file"])
    output = args.out.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use a fresh private directory outside the source worktree")
    output.mkdir(mode=0o700, parents=True)
    tree = output / worker
    tree.mkdir(mode=0o700)
    entries, input_refs = [], []
    # Source order, not outcome-dependent ordering or the caller's input order.
    chosen = [row for row in manifest["cases"] if row["case_id"] in set(requested)]
    for case in chosen:
        if (case["benchmark"] != template["case"]["benchmark"]
                or template["protocol_sha256"] != manifest["protocol_sha256"]):
            raise ValueError("Template changes benchmark or protocol")
        if (case["max_turns"] != template["limits"]["max_turns"]
                or case["max_executions"] != template["limits"]["max_executions"]
                or case["budget_s"] != template["limits"]["policy_seconds"]):
            raise ValueError("Template changes frozen scientific budgets")
        attempts = []
        for ordinal in range(1, args.attempts + 1):
            case_digest = case["case_id"].removeprefix("case-")
            execution = f"t3-{case_digest}-a{ordinal}"
            spec = copy.deepcopy(template)
            spec.update(case=case, execution_id=execution)
            spec.pop("lineage", None)
            runtime = spec["runtime"]
            runtime["sdk"] = copy.deepcopy(placement["sdk"])
            runtime["environment"]["CUDA_VISIBLE_DEVICES"] = str(placement["gpu"])
            # Launchers may replace the inherited mask; keep the physical ordinal.
            runtime["cell"].update(task=case["task"], seed=case["seed"], suite=case["suite"],
                                  cuda_device=placement["gpu"])
            if runtime["robot"] == "robodojo_xpl_rgb":
                runtime["boot_options"]["eval_seed"] = case["evaluation_seed"]
            spec["model_route"] = {
                "provider": "sub2api62" if case["model"] == "gpt-6.2-astra" else "sub2api",
                "base_url": placement["model_base_url"],
                "capability_file": str(remote_root / "capabilities" / (execution + ".token")),
                "capability_binding": {"execution_id": execution, "model": case["model"]},
            }
            if ordinal > 1:
                spec["retry_policy"] = {
                    "predecessor_execution_id": f"t3-{case_digest}-a{ordinal - 1}",
                    "requires_infrastructure_failure_and_stopped_ownership": True,
                    "valid_policy_outcomes_must_not_be_retried": True,
                }
            spec_raw = encoded(spec)
            spec_relative = Path("specs") / (execution + ".json")
            capability_relative = Path("capabilities") / (execution + ".token")
            capability = (execution_capability(key, execution, case["model"]) + "\n").encode()
            write_new(tree / spec_relative, spec_raw)
            write_new(tree / capability_relative, capability)
            attempts.append({"execution_id": execution, "spec_path": str(remote_root / spec_relative.as_posix()),
                             "spec_sha256": digest(spec_raw), "out": str(work_parent / execution)})
            input_refs.append({"case_id": case["case_id"], "execution_id": execution,
                               "spec_sha256": digest(spec_raw)})
        entries.append({"case_id": case["case_id"], "attempts": attempts})
    del key
    plan = {"schema": "t3-node-batch-plan-v1", "worker_id": worker,
            "pythonpath": ":".join(map(str, (source, source / "src", coordinator, source / "evaluation/harness2"))),
            "source_root": str(source), "coordinator_root": str(coordinator),
            "archive": placement["archive"], "entries": entries}
    plan_raw = encoded(plan)
    write_new(tree / "plan.json", plan_raw)
    archive = output / (worker + ".inputs.tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tree, arcname=worker)
    receipt = {"schema": "t3-prepared-batch-v1", "worker_id": worker, "ssh_host": placement["ssh_host"],
               "gpu": placement["gpu"], "benchmark": manifest["benchmark"], "phase": manifest["phase"],
               "manifest": {"path": str(args.manifest), "sha256": args.manifest_sha256},
               "case_ids": [row["case_id"] for row in chosen], "attempt_inputs": input_refs,
               "plan_sha256": digest(plan_raw), "remote_plan": str(remote_root / "plan.json"),
               "remote_input_parent": str(remote_root.parent), "input_archive": str(archive),
               "input_archive_sha256": digest(archive.read_bytes()), "scoped_capabilities_included": True,
               "upstream_credentials_or_signing_key_included": False, "model_calls": 0, "dispatch_performed": False}
    write_new(output / "preparation.json", encoded(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "template", "placement", "gateway-ready", "accepted", "case-ids", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--claimed", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(prepare(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
