"""Offline stage controls, not new recordings, policy trials, or runtime evidence."""
from copy import deepcopy
import hashlib
import json

import pytest

from v3_local_stages import LocalEvidence, publication_join, stage_diagnostic


def test_refused_source_is_not_a_failed_transfer_or_failed_warm_simulation():
    result = stage_diagnostic(publication_count=5, eligible=False, snapshot_created=False,
                              transfer_attempted=False, delivered=False, policy_started=False)
    assert result == {
        "publication": "observed", "source_eligibility": "refused",
        "immutable_snapshot": "observed_none", "transfer": "not_attempted_source_refused",
        "warm_launch": "not_launched", "warm_discovery": "not_run",
        "warm_call": "not_run", "warm_physical_effect": "not_run",
    }


def test_eligible_but_undelivered_control_is_not_source_refusal():
    # Explicit local classification control, NOT a claim about any real episode.
    result = stage_diagnostic(publication_count=2, eligible=True, snapshot_created=True,
                              transfer_attempted=False, delivered=False, policy_started=False)
    assert result["source_eligibility"] == "eligible"
    assert result["immutable_snapshot"] == "observed"
    assert result["transfer"] == "eligible_undelivered"
    assert result["warm_discovery"] == result["warm_physical_effect"] == "not_run"


def test_approval_only_cannot_prove_consumer_delivery_or_non_delivery():
    result = stage_diagnostic(eligible=True, snapshot_created=True)
    assert result["transfer"] == "unknown_missing_transfer_receipt"
    assert result["warm_launch"] == result["warm_physical_effect"] == "unknown"


def test_transfer_failure_requires_an_actual_attempt():
    result = stage_diagnostic(eligible=True, snapshot_created=True, transfer_attempted=True,
                              delivered=False, transfer_failed=True, policy_started=False)
    assert result["transfer"] == "failed"
    with pytest.raises(ValueError, match="attempted-transfer"):
        stage_diagnostic(transfer_failed=True)


def test_attempt_without_delivery_receipt_stays_unknown():
    assert stage_diagnostic(eligible=True, transfer_attempted=True)["transfer"] == "attempted_delivery_unknown"


def test_delivered_but_not_launched_is_distinct_from_undelivered():
    result = stage_diagnostic(eligible=True, snapshot_created=True, delivered=True,
                              transfer_attempted=True, policy_started=False)
    assert result["transfer"] == "delivered"
    assert result["warm_launch"] == "not_launched"
    assert result["warm_call"] == "not_run"


def test_missing_publication_receipt_is_not_zero_publications():
    assert stage_diagnostic(publication_count=0)["publication"] == "unknown_missing_publication_receipt"
    assert stage_diagnostic()["publication"] == "unknown_missing_publication_receipt"
    assert stage_diagnostic(publication_count=0, publication_receipt_complete=True)["publication"] == "observed_none"


def test_running_warm_discovery_call_and_effect_are_separate_observations():
    result = stage_diagnostic(policy_started=True, discovered=True, called=False)
    assert result["warm_discovery"] == "observed"
    assert result["warm_call"] == "observed_none"
    assert result["warm_physical_effect"] == "unknown"
    result = stage_diagnostic(policy_started=True, called=True, physical_effect=False)
    assert result["warm_call"] == "observed"
    assert result["warm_physical_effect"] == "observed_none"


@pytest.mark.parametrize("facts", [
    {"policy_started": False, "called": True},
    {"delivered": True, "transfer_attempted": False},
    {"delivered": True, "transfer_attempted": True, "transfer_failed": True},
    {"eligible": "false"},
    {"publication_count": False},
])
def test_conflicting_or_nonboolean_observations_are_rejected(facts):
    with pytest.raises(ValueError):
        stage_diagnostic(**facts)


def version_fixture():
    """Small observed-schema unit fixture; deliberately no execution of its source."""
    source = b"published-version-one"
    digest = hashlib.sha256(source).hexdigest()
    output = {"session_id": "child", "source_sha256": digest, "monotonic_ns": "15"}
    materialization = {"seq": 7, "data": {"callId": "root"}}
    publication = {
        "artifact_id": "skills/pick.pick", "module_path": "skills/pick", "operation": "implement",
        "source_sha256": digest, "previous_digest": None, "root_call_id": "root",
        "child_id": "child", "fork_id": "fork", "source_output": output,
        "native_materialization": materialization, "start_ns": 10, "end_ns": 20,
        "publication_commit_notification_ns": 30,
    }
    audit = {"modulePath": "skills/pick", "operation": "implement", "nextDigest": digest,
             "after": source.decode()}
    native = {"native_structured_source_hashes": [output], "native_materializations": [materialization]}
    submitted = [(1, {
        "event": "program/materialization-snapshot", "native_seq": 7, "monotonic_ns": "31",
        "active_calls": [{"call_id": "root"}], "modules": {"skills/pick.ts": {"sha256": digest}},
    }), (2, {"event": "program/executor-ended", "call_id": "root", "monotonic_ns": "40"})]
    trace = [(3, {"event": "subagent/start", "id": "child", "runId": "fork", "monotonicNs": "10"}),
             (4, {"event": "subagent/end", "id": "child", "runId": "fork", "monotonicNs": "20",
                  "stopReason": "completed"}),
             (5, {"event": "harness2/plugin-event", "plugin_type": "plugin:dsh-code-evolution/materialized",
                  "call_id": "root", "seq": 7, "monotonicNs": "30"})]
    return publication, audit, native, submitted, trace, source


def test_version_join_keeps_published_version_without_claiming_physical_effect():
    fixture = version_fixture()
    result = publication_join(*fixture)
    assert result["source_sha256"] == fixture[0]["source_sha256"]
    assert result["materialization_snapshot_line"] == 1
    assert result["per_function_physical_effect"] == "unknown_not_inferred_from_same_root_motion"


def test_improvement_is_a_new_version_not_an_unchanged_reuse_hit():
    publication, audit, *rest = version_fixture()
    previous = hashlib.sha256(b"previous-version").hexdigest()
    publication.update(operation="improve", previous_digest=previous)
    audit.update(operation="improve", previousDigest=previous)
    result = publication_join(publication, audit, *rest)
    assert result["operation"] == "improve"
    assert result["previous_digest"] != result["source_sha256"]


@pytest.mark.parametrize("damage", ["source", "output", "duplicate_commit", "failed_author", "snapshot", "chronology"])
def test_missing_or_mismatched_join_is_not_promoted_to_publication(damage):
    publication, audit, native, submitted, trace, source = deepcopy(version_fixture())
    if damage == "source":
        source = b"different source"
    elif damage == "output":
        native["native_structured_source_hashes"] = []
    elif damage == "duplicate_commit":
        native["native_materializations"].append(deepcopy(native["native_materializations"][0]))
    elif damage == "failed_author":
        trace[1][1]["stopReason"] = "failed"
    elif damage == "snapshot":
        submitted[0][1]["modules"]["skills/pick.ts"]["sha256"] = "0" * 64
    else:
        submitted[0][1]["monotonic_ns"] = "50"
    with pytest.raises(ValueError):
        publication_join(publication, audit, native, submitted, trace, source)


def test_local_reader_rejects_external_roots():
    with pytest.raises(ValueError, match="outside local scope"):
        LocalEvidence("/not-in-permitted-local-roots")


def test_local_reader_hashes_bytes_and_treats_embedded_paths_as_labels(tmp_path, monkeypatch):
    # Limit this test to its own directory without changing the production allowlist.
    monkeypatch.setattr("v3_local_stages.PUBLIC", tmp_path)
    evidence = LocalEvidence(tmp_path)
    raw = b'{"node_path":"/opaque-node-label/not-opened"}\n'
    (tmp_path / "receipt.json").write_bytes(raw)
    assert evidence.json("receipt.json") == json.loads(raw)
    assert evidence.receipts["receipt.json"]["sha256"] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="digest mismatch"):
        evidence.read("receipt.json", "0" * 64)
    with pytest.raises(ValueError, match="relative evidence"):
        evidence.read("../receipt.json")


def test_local_reader_rejects_leaf_and_parent_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr("v3_local_stages.PUBLIC", tmp_path)
    evidence = LocalEvidence(tmp_path)
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "receipt.json").write_text("{}", encoding="utf-8")
    (tmp_path / "leaf.json").symlink_to(actual / "receipt.json")
    (tmp_path / "parent").symlink_to(actual, target_is_directory=True)
    for name in ("leaf.json", "parent/receipt.json"):
        with pytest.raises(OSError):
            evidence.json(name)
