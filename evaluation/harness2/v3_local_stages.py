"""Read-only V3 stage replay for the sealed RecycleBottlesByType seed4 -> seed3 case.

Run: python3 -B evaluation/harness2/v3_local_stages.py
Exit zero means the retained evidence is internally consistent, NOT task success.
No model, simulator, subprocess, network, source copy, or historical-file writes.
The initial empty publication join is not a zero-publication observation: retain
historical versions and join native outputs, persisted audits and materialization.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat


COHORT = Path("/var/tmp/pyrua-harness2-demos/evidence/pyrua-siwc-high-qi-1e249/novla-d515f80-v321-r1")
PUBLIC = Path("/mnt/data")
V3 = COHORT / "v3"
HOST = "postflight-data/cold-harness/harness/host/"
AUDIT = HOST + "repository-after/.evolution-audit/"
PROOF = HOST + "proof/"
COLD = "novla-d515f80-v321-r1-v3-recycle-cold-s4-harness"
WARM = "novla-d515f80-v321-r1-v3-recycle-warm-s3-harness"
REVISION = "d515f8053222a918d472ed621141eaccb0f7f3bf"
PINNED = {
    "registration.json": "ec4f1cf1e8f29981bc0801d4eb948938ecd31077818b7e1e844d0d3898846859",
    "cold-harness-terminal.json": "ff10944d13ba308a9a0b1a242c14fa2866098307b60493961323d89372e57819",
    "cold-source-approval.json": "c6f07adbc1e5f6ad59f974c0380ae2a6a460bb4a772acf8033b7c3b4ff3133de",
    "cold-publication-history.json": "7055b7a5e2bc3a391a4041c9ed5c420fc53751bf36de659801b59182271bc9e5",
    "cold-publication-history-v2.json": "c2253db5ea8f3b0ca99ce6c57beed29a96832f7d939719f66a6254cda3ff1dac",
    "cold-native-publication-inputs.json": "3b452eb59d48bed1a39c60f489b922a6324e84a1d9dc5676612c46622322288f",
    "nonqualifying-comparison.json": "7022398e9635a06bf95b4fad705490cb2824674280b63b5054094d1bccdcdc16",
    "nonqualifying-performance-seal.json": "836d5bc97f9bde2a9f0734564a0813df43a688a7aedde8092d3994a55a3d8e5d",
}
AUDIT_FILES = (
    "d3be2721-a61f-4f1d-b465-25b8ac774ea2-0.json",
    "d3be2721-a61f-4f1d-b465-25b8ac774ea2-1.json",
    "c1bfa732-6c47-4f72-bb16-6153e96c83f3-0.json",
    "c7a8a843-5aa9-437c-b59b-fb87c580b14c-0.json",
    "613e64b7-1752-44ae-a9d0-3b462d63d892-0.json",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class LocalEvidence:
    """Only explicit local names are opened; paths embedded in JSON are labels."""

    def __init__(self, root):
        self.root = Path(root)
        require(self.root.is_absolute() and ".." not in self.root.parts, "absolute local root required")
        require(any(self.root.is_relative_to(base) for base in (COHORT, PUBLIC)), "root outside local scope")
        self.receipts = {}

    def read(self, relative, expected=None):
        name = Path(relative)
        require(not name.is_absolute() and ".." not in name.parts, "relative evidence name required")
        path = self.root / name
        # Walk with O_NOFOLLOW, including every parent, so even a changed symlink
        # cannot redirect a read to a node path or an external mounted tree.
        directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in path.parts[1:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(descriptor, "rb") as stream:
                require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "regular local file required")
                data = stream.read()
        finally:
            os.close(directory)
        digest = hashlib.sha256(data).hexdigest()
        require(expected is None or digest == expected, f"evidence digest mismatch: {relative}")
        self.receipts[relative] = {"path": str(path), "sha256": digest, "bytes": len(data)}
        return data

    def json(self, relative, expected=None):
        return json.loads(self.read(relative, expected))

    def jsonl(self, relative, expected=None):
        return [(line, json.loads(text)) for line, text in
                enumerate(self.read(relative, expected).splitlines(), 1) if text.strip()]


def stage_diagnostic(*, publication_count=None, publication_receipt_complete=False,
                     eligible=None, snapshot_created=None, transfer_attempted=None,
                     delivered=None, transfer_failed=None, policy_started=None,
                     discovered=None, called=None, physical_effect=None):
    """Classify observations, never upgrade missing receipts into actual absence.

    Boolean false is an explicit observation, not a default. A closed never-started
    policy makes its discovery/call/effect stages not_run, not failed simulations.
    Controls exercise this function only; they are not new robot experiments.
    """
    for value in (publication_receipt_complete, eligible, snapshot_created, transfer_attempted,
                  delivered, transfer_failed, policy_started, discovered, called, physical_effect):
        require(value is None or type(value) is bool, "stage observations must be bool or null")
    require(publication_count is None or (type(publication_count) is int and publication_count >= 0),
            "publication count must be a nonnegative integer or null")
    require(not (delivered is True and (transfer_attempted is False or transfer_failed is True)),
            "contradictory delivery receipts")
    require(not (transfer_failed is True and transfer_attempted is not True),
            "transfer failure requires an attempted-transfer receipt")
    require(not (policy_started is False and any(value is True for value in
                (discovered, called, physical_effect))), "downstream observation contradicts non-launch")
    if publication_count:
        publication = "observed"
    elif publication_count == 0 and publication_receipt_complete:
        publication = "observed_none"
    else:
        publication = "unknown_missing_publication_receipt"
    if delivered is True:
        transfer = "delivered"
    elif transfer_failed is True:
        transfer = "failed"
    elif transfer_attempted is False:
        transfer = ("not_attempted_source_refused" if eligible is False else
                    "eligible_undelivered" if eligible is True else "not_attempted_eligibility_unknown")
    elif delivered is False and eligible is True:
        transfer = "eligible_undelivered"
    elif transfer_attempted is True:
        transfer = "attempted_delivery_unknown"
    else:
        transfer = "unknown_missing_transfer_receipt"

    def observed(value):
        return "observed" if value is True else "observed_none" if value is False else "unknown"

    return {
        "publication": publication,
        "source_eligibility": "eligible" if eligible is True else "refused" if eligible is False else "unknown",
        "immutable_snapshot": observed(snapshot_created),
        "transfer": transfer,
        "warm_launch": "launched" if policy_started is True else "not_launched" if policy_started is False else "unknown",
        "warm_discovery": "not_run" if policy_started is False else observed(discovered),
        "warm_call": "not_run" if policy_started is False else observed(called),
        "warm_physical_effect": "not_run" if policy_started is False else observed(physical_effect),
    }


def publication_join(publication, audit, native, submitted, trace, source):
    """Join a version, not only the terminal module digest. No function-effect inference."""
    digest = publication["source_sha256"]
    module = publication["module_path"]
    root_call = publication["root_call_id"]
    require(hashlib.sha256(source).hexdigest() == digest, "published source digest mismatch")
    require(audit["modulePath"] == module and audit["operation"] == publication["operation"]
            and audit["nextDigest"] == digest
            and audit.get("previousDigest") == publication["previous_digest"], "publication audit mismatch")
    require(hashlib.sha256(audit["after"].encode()).hexdigest() == digest, "audit source mismatch")
    outputs = [row for row in native["native_structured_source_hashes"]
               if row["session_id"] == publication["child_id"] and row["source_sha256"] == digest]
    require(len(outputs) == 1 and outputs[0] == publication["source_output"], "native output join not unique")
    materializations = [row for row in native["native_materializations"]
                        if row["data"]["callId"] == root_call]
    require(len(materializations) == 1 and materializations[0] == publication["native_materialization"],
            "native materialization join not unique")
    snapshots = [(line, row) for line, row in submitted
                 if row["event"] == "program/materialization-snapshot"
                 and row["native_seq"] == materializations[0]["seq"]
                 and any(call["call_id"] == root_call for call in row["active_calls"])
                 and row["modules"].get(module + ".ts", {}).get("sha256") == digest]
    endings = [(line, row) for line, row in submitted
               if row["event"] == "program/executor-ended" and row["call_id"] == root_call]
    starts = [(line, row) for line, row in trace
              if row["event"] == "subagent/start" and row.get("runId") == publication["fork_id"]
              and row.get("id") == publication["child_id"]]
    ends = [(line, row) for line, row in trace
            if row["event"] == "subagent/end" and row.get("runId") == publication["fork_id"]
            and row.get("id") == publication["child_id"] and row.get("stopReason") == "completed"]
    commits = [(line, row) for line, row in trace
               if row["event"] == "harness2/plugin-event"
               and row.get("plugin_type") == "plugin:dsh-code-evolution/materialized"
               and row.get("seq") == materializations[0]["seq"] and row.get("call_id") == root_call]
    require(len(snapshots) == len(endings) == len(starts) == len(ends) == len(commits) == 1,
            "publication lifetime or executor join not unique")
    require(int(starts[0][1]["monotonicNs"]) == publication["start_ns"]
            and int(ends[0][1]["monotonicNs"]) == publication["end_ns"]
            and int(commits[0][1]["monotonicNs"]) == publication["publication_commit_notification_ns"],
            "native lifetime or publication time mismatch")
    require(publication["start_ns"] <= int(outputs[0]["monotonic_ns"]) <= publication["end_ns"]
            <= publication["publication_commit_notification_ns"]
            <= int(snapshots[0][1]["monotonic_ns"]) <= int(endings[0][1]["monotonic_ns"]),
            "publication chronology mismatch")
    return {
        key: publication[key] for key in ("artifact_id", "operation", "source_sha256",
                                          "previous_digest", "fork_id", "root_call_id")
    } | {
        "materialization_seq": materializations[0]["seq"],
        "materialization_snapshot_line": snapshots[0][0],
        "executor_ended_line": endings[0][0],
        "per_function_physical_effect": "unknown_not_inferred_from_same_root_motion",
    }


def replay():
    evidence = LocalEvidence(V3)
    docs = {name: evidence.json(name, digest) for name, digest in PINNED.items()}
    registration = docs["registration.json"]
    terminal = docs["cold-harness-terminal.json"]["public_result"]
    refusal = docs["cold-source-approval.json"]
    history = docs["cold-publication-history-v2.json"]
    comparison = docs["nonqualifying-comparison.json"]
    seal = docs["nonqualifying-performance-seal.json"]
    warm = evidence.json("resource-release-originals/operators/claims/" + WARM + ".closed.json",
                         "9fd9120fdca0f7f9a2df06401b212984c501b0b5a16ce9e2d8e9a4634f11556d")
    submitted = evidence.jsonl(PROOF + "submitted-programs.jsonl",
                              "a59f4e8561df7db08300cd5e02ab18f05553f223068c598f501d903afdc3fa54")
    trace = evidence.jsonl(HOST + "trace.public.jsonl",
                          "171937ee3ee0f67fe1afcce345d0394833a623a765a870ee14175bacaf6cfb05")
    require(registration["task"] == refusal["task"] == terminal["task"] == "RecycleBottlesByType",
            "task identity mismatch")
    require(registration["source_commit"] == refusal["source_commit"] == REVISION, "revision mismatch")
    require(terminal["episode"] == refusal["producer_episode"] == history["episode"] == COLD,
            "producer identity mismatch")
    require([(r["phase"], r["arm"], r["seed"]) for r in registration["sequence"]] ==
            [("cold", "harness", 4), ("cold", "native", 4), ("warm", "harness", 3), ("warm", "native", 3)],
            "registered cross-seed order mismatch")
    require(terminal["status"] == "call_budget" and terminal["success"] is False
            and terminal["executions_used"] == registration["budgets"]["max_executions"] == 40,
            "actual producer was not the sealed failed 40/40 run")
    require(refusal["eligible_for_warm"] is False and refusal["task_success"] is False
            and refusal["no_source_copy_authorized"] is True and refusal["immutable_snapshot"] is None,
            "source-refusal receipt mismatch")
    require(warm["outcome"]["episode"] == WARM and warm["outcome"]["policy_started"] is False
            and warm["gpu_never_acquired"] is True and warm["outcome"]["environment_success"] is None,
            "closed non-launch receipt mismatch")
    require(seal["warm_skill_copies"] == 0 and comparison["warm_comparison"] is None
            and comparison["qualified_for_positive_film"] is False, "sealed negative disposition mismatch")
    publications = history["native_source_version_publications"]
    require(len(publications) == len(AUDIT_FILES), "publication inventory changed")
    joined = []
    for publication, filename in zip(publications, AUDIT_FILES):
        require(re.fullmatch(r"[0-9a-f]{64}", publication["source_sha256"]), "invalid source digest")
        audit = evidence.json(AUDIT + filename, publication["audit"]["sha256"])
        source = evidence.read(PROOF + "program-sources/" + publication["source_sha256"] + ".ts")
        joined.append(publication_join(publication, audit, docs["cold-native-publication-inputs.json"],
                                       submitted, trace, source))
    public = LocalEvidence(PUBLIC)
    budget = public.json("pyrua-novla-d515f80-v3-cold-budget-comparison.json",
                         "b9fdebc7a6ae3961f5d11a0f33a5f4fea611cdf3281c4175371516be891a7624")
    require(budget["current"]["executions_used"] == 40 and budget["historical"]["executions_used"] == 41
            and budget["historical"]["execution_limit"] == 60, "historical-budget label mismatch")
    return {
        "schema": "pyrua.local.v3-stage-check.v1", "diagnostic_only": True,
        "task": registration["task"], "cold_seed": 4, "warm_seed": 3,
        "producer": terminal, "profile": {k: registration[k] for k in ("models", "budgets", "attempts")},
        "stages": stage_diagnostic(publication_count=len(joined), eligible=False, snapshot_created=False,
                                   transfer_attempted=False, delivered=False, policy_started=False),
        "published_versions": joined,
        "unjoined_native_outputs": history["native_outputs_without_publication_join"],
        "observed_publication_gap": {
            "initial_join_count": len(docs["cold-publication-history.json"]["native_return_and_persisted_audit_versions"]),
            "initial_join_status": stage_diagnostic(publication_count=0)["publication"],
            "corrected_join_count": len(joined),
            "limitation": history["initial_attempt"]["limitation"],
        },
        "published_author_overlap": history["actual_distinct_published_author_overlap"],
        "warm_simulator_success": warm["outcome"]["environment_success"],
        "cold_main_wait": {"value": None, "reason": comparison["timing_semantics"]["harness_main_wait"]},
        "historical_not_counterfactual": budget,
        "qualified_for_positive_claim": False,
        "evidence": list(evidence.receipts.values()) + list(public.receipts.values()),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
