"""Offline synthetic protocol fixtures, NEVER robot/task/performance evidence.

Suggested parent check: pytest -q evaluation/harness2/test_demo_t2_events.py
No provider, simulator, GPU, SSH or network access is used by these tests.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from demo_t2_events import EvidenceError, collect_t2, runtime_observer_source


def _hash(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
    path.write_text(body)
    return _hash(body)


def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _trace(event: str, timestamp: int, **fields) -> dict:
    return dict(event=event, monotonicNs=str(timestamp), episode="unit-episode", at=10**15 - timestamp, **fields)


def _proof(event: str, timestamp: int, **fields) -> dict:
    return dict(schema="pyrua-demo-t2-runtime-v1", event=event, monotonicNs=str(timestamp), episode="unit-episode", **fields)


def _capture(root: Path, *, warm: bool = False, flat: bool = False) -> dict:
    host = root if flat else root / "host"
    repository = host / "repository-after"
    audit_dir = repository / ".evolution-audit"
    sources = {f"skills/{name}": f"async def {name}():\n    return {number}\n" for number, name in enumerate(("a", "b"), 1)}
    modules = {module: _hash(source) for module, source in sources.items()}
    audit_digests = {}
    for module, source in sources.items():
        path = repository / (module + ".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        name = "tx-" + module.rsplit("/", 1)[1] + "-0.json"
        audit_digests[name] = _json(audit_dir / name, dict(txId=name[:-7], operation="implement", modulePath=module,
            previousDigest=None, nextDigest=modules[module], before=None, after=source))
    symbols = [f"{module}.{module.rsplit('/', 1)[1]}" for module in sources]
    episode = dict(episode="unit-episode", evolution="streaming", repository_before=modules.copy() if warm else {},
                   repository_after=modules.copy(), usage_before=[], runtime_usage_new=[])
    trace = [
        _trace("agent/created", 10, host="unit-host", pid=123, sessionId="root"),
        _trace("agent/assistant-stream", 100, sessionId="root", frame=dict(type="start", attemptId="main-1")),
        _trace("agent/assistant-stream", 640, sessionId="root", frame=dict(type="end", attemptId="main-1")),
        _trace("tools/execute-start", 650, sessionId="root", callId="call-1", name="run_code", nested=False),
        _trace("harness2/plugin-event", 700, sessionId="root", plugin_type="plugin:dsh-code-evolution/materialized",
               seq=42, call_id="call-1"),
        _trace("tools/execute-end", 900, sessionId="root", callId="call-1", name="run_code", nested=False),
        _trace("agent/disposed", 950, sessionId="root"),
    ]
    if not warm:
        for name, start, submit, end in (("a", 200, 400, 500), ("b", 300, 550, 600)):
            trace.extend([
                _trace("subagent/start", start, runId="fork-" + name, id="child-" + name, label=f"implement: skills/{name}.{name}"),
                _trace("tools/execute-start", submit, sessionId="child-" + name, callId="structured-" + name,
                       name="structured_output", nested=False, arguments=dict(source=sources["skills/" + name], summary="private summary")),
                _trace("subagent/end", end, runId="fork-" + name, id="child-" + name, stopReason="completed"),
            ])
    trace.sort(key=lambda row: int(row["monotonicNs"]))
    product = dict(type="plugin:dsh-code-evolution/materialized", seq=42, time=-900000,
        data=dict(callId="call-1", originalSha256="a" * 64, executableSha256="b" * 64, handoff=True, waitMs=12.5,
                  implemented=[] if warm else symbols, improved=[], reused=symbols if warm else []))
    state = dict(root=root, host=host, repository=repository, sources=sources, modules=modules, episode=episode,
                 trace=trace, products=[product], proof=[], audit_digests=audit_digests, warm=warm)
    if warm:
        usage = dict(kind="runtime-usage", version=2, runId="usage-1", outcome="succeeded", coverage="complete",
                     counts={symbols[0]: 2, symbols[1]: 1}, completedCounts={symbols[0]: 2, symbols[1]: 1})
        name = "usage-" + _hash(usage["runId"]) + ".json"
        digest = _json(audit_dir / name, usage)
        initial = dict(modules=modules.copy(), audit=audit_digests.copy())
        final = dict(modules=modules.copy(), audit={**audit_digests, name: digest})
        state.update(usage=usage, usage_name=name)
        episode["runtime_usage_new"] = [deepcopy(usage)]
        state["proof"] = [
            _proof("observer/start", 0, host="unit-host", pid=123, boot_id="unit-boot", mode="streaming", before=deepcopy(initial)),
            _proof("usage/recorded", 800, callId="call-1", sessionId="root", runId="usage-1", audit_name=name, audit_sha256=digest),
            _proof("call/end", 910, callId="call-1", sessionId="root", before=deepcopy(initial), after=deepcopy(final)),
            _proof("observer/end", 1000, healthy=True, after=deepcopy(final)),
        ]
    _persist(state)
    return state


def _persist(state: dict) -> None:
    host = state["host"]
    _json(host / "episode.json", state["episode"])
    _jsonl(host / "trace.jsonl", state["trace"])
    _json(host / "control" / "host-result.json", dict(run_result=dict(events=state["products"])))
    if state["proof"]:
        _jsonl(host / "proof" / "t2-runtime.jsonl", state["proof"])


def _update_usage(state: dict) -> None:
    state["episode"]["runtime_usage_new"] = [deepcopy(state["usage"])]
    name = state["usage_name"]
    digest = _json(state["repository"] / ".evolution-audit" / name, state["usage"])
    for row in state["proof"]:
        if row["event"] == "usage/recorded":
            row["audit_sha256"] = digest
        if "after" in row:
            row["after"]["audit"][name] = digest
    _persist(state)


def _assert_sources(root: Path, records: list[dict]) -> None:
    for record in records:
        for ref in record["raw_sources"]:
            path = root / ref["path"]
            assert path.is_file()
            assert _hash(path.read_bytes()) == ref["sha256"]
            assert "pointer" in ref
            if path.suffix not in {".json", ".jsonl"}:
                assert ref["pointer"] == ""
                continue
            if path.suffix == ".jsonl":
                assert type(ref["line"]) is int and ref["line"] >= 1
                value = json.loads(path.read_text().splitlines()[ref["line"] - 1])
            else:
                value = json.loads(path.read_text())
            for token in ref["pointer"].split("/")[1:]:
                key = token.replace("~1", "/").replace("~0", "~")
                value = value[int(key)] if isinstance(value, list) else value[key]


@pytest.mark.parametrize("flat", [False, True])
def test_cold_exact_original_forks_modules_and_native_overlap(tmp_path, flat):
    state = _capture(tmp_path, flat=flat)
    events = collect_t2(tmp_path)
    assert [(row["fork_id"], row["artifact_id"], row["start_ns"], row["end_ns"]) for row in events] == [
        ("fork-a", "skills/a.a", 200, 500), ("fork-b", "skills/b.b", 300, 600)]
    assert max(row["start_ns"] for row in events) < min(row["end_ns"] for row in events)
    for event in events:
        assert event["outcome"] == "completed"
        module = event["artifact_id"].rsplit(".", 1)[0]
        assert event["version_sha256"] == state["modules"][module]
        assert event["fork_name"] == "implement: " + event["artifact_id"]
        assert event["timing"]["main_stream_overlap"]["value"] == 300
        assert event["timing"]["materialization_wait"]["value"] == 12.5
        window = event["timing"]["execute_to_materialized"]
        assert window["status"] == "observed"
        assert (window["start_ns"], window["end_ns"], window["value"], window["unit"]) == (650, 700, 50, "ns")
        assert window["measurement_scope"] == "execute_to_materialized_notification_not_child_wait"
        assert all(ref in event["raw_sources"] for ref in window["raw_sources"])
        assert event["timing"]["child_wait"] == {"status": "unobserved"}
        assert event["timing"]["full_vs_streaming"]["status"] == "unobserved"
        assert "value" not in event
    _assert_sources(tmp_path, events)


@pytest.mark.parametrize("finished_ns", [700, 800])
def test_cold_fork_finishing_after_publication_but_before_call_end_is_rejected(tmp_path, finished_ns):
    state = _capture(tmp_path)
    end = next(row for row in state["trace"] if row.get("runId") == "fork-b" and row["event"] == "subagent/end")
    end["monotonicNs"] = str(finished_ns)  # Publication=700; enclosing run_code end=900.
    # Even tied timestamps cannot reverse the original native journal ordering.
    state["trace"].remove(end)
    state["trace"].append(end)
    state["trace"].sort(key=lambda row: int(row["monotonicNs"]))
    _persist(state)
    events = collect_t2(tmp_path)
    assert [row["fork_id"] for row in events] == ["fork-a"]
    assert events[0]["timing"]["execute_to_materialized"]["end_ns"] == 700
    _assert_sources(tmp_path, events)


def test_cold_dispatcher_return_after_publication_cannot_fall_back_to_submitted_body(tmp_path):
    state = _capture(tmp_path)
    state["proof"] = [
        _proof("observer/start", 0, host="unit-host", pid=123, boot_id="unit-boot", mode="streaming", before=dict(modules={}, audit={})),
        _proof("dispatcher/returned", 800, runId="fork-b", childId="child-b", fork_name="implement: skills/b.b",
               artifact_id="skills/b.b", source_sha256=state["modules"]["skills/b"]),
        _proof("observer/end", 1000, healthy=True, after=dict(modules=state["modules"], audit=state["audit_digests"])),
    ]
    _persist(state)
    assert [row["fork_id"] for row in collect_t2(tmp_path)] == ["fork-a"]


@pytest.mark.parametrize("fault", ["missing_marker", "missing_product_seq", "missing_native_seq", "wrong_seq",
                                  "wrong_session", "wrong_call", "wrong_type", "duplicate_marker", "repeated_seq",
                                  "noninteger_seq", "no_clock", "before_execute", "after_execute"])
def test_cold_materialization_must_join_one_native_commit_by_session_seq_and_call(tmp_path, fault):
    state = _capture(tmp_path)
    marker = next(row for row in state["trace"] if row["event"] == "harness2/plugin-event")
    if fault == "missing_marker":
        state["trace"].remove(marker)
    elif fault == "missing_product_seq":
        state["products"][0].pop("seq")
    elif fault == "missing_native_seq":
        marker.pop("seq")
    elif fault == "wrong_seq":
        marker["seq"] = 43
    elif fault == "wrong_session":
        marker["sessionId"] = "other-session"
    elif fault == "wrong_call":
        marker["call_id"] = "another-call"
    elif fault == "wrong_type":
        marker["plugin_type"] = "plugin:dsh-ptc-system1/admission"
    elif fault == "duplicate_marker":
        state["trace"].append(deepcopy(marker))
    elif fault == "repeated_seq":
        state["trace"].append({**marker, "call_id": "another-call"})
    elif fault == "noninteger_seq":
        state["products"][0]["seq"] = 42.0
    elif fault == "no_clock":
        marker.pop("monotonicNs")
    else:
        marker["monotonicNs"] = "600" if fault == "before_execute" else "901"
    state["trace"].sort(key=lambda row: int(row.get("monotonicNs", "700")))
    _persist(state)
    assert collect_t2(tmp_path) == []


def test_warm_execute_to_materialized_window_is_separate_from_direct_child_wait(tmp_path):
    _capture(tmp_path, warm=True)
    events = collect_t2(tmp_path)
    assert len(events) == 2
    for event in events:
        window = event["timing"]["execute_to_materialized"]
        assert (window["start_ns"], window["end_ns"], window["value"]) == (650, 700, 50)
        assert event["timing"]["child_wait"] == {"status": "unobserved"}
        assert all(ref in event["raw_sources"] for ref in window["raw_sources"])
    _assert_sources(tmp_path, events)


def test_warm_receipt_before_native_materialization_is_rejected(tmp_path):
    state = _capture(tmp_path, warm=True)
    state["proof"][1]["monotonicNs"] = "680"
    _persist(state)
    assert collect_t2(tmp_path) == []


@pytest.mark.parametrize("fault", ["stopped", "no_end", "no_clock", "wrong_child", "catalog_only", "no_source", "wrong_source", "no_audit", "changed_module"])
def test_cold_rejects_unproven_completed_artifacts(tmp_path, fault):
    state = _capture(tmp_path)
    if fault in {"stopped", "wrong_child"}:
        end = next(row for row in state["trace"] if row.get("runId") == "fork-a" and row["event"] == "subagent/end")
        end.update({"stopReason": "aborted"} if fault == "stopped" else {"id": "wrong"})
    elif fault == "no_end":
        state["trace"] = [row for row in state["trace"] if not (row.get("runId") == "fork-a" and row["event"] == "subagent/end")]
    elif fault == "no_clock":
        for row in state["trace"]:
            if row.get("runId") == "fork-a":
                row.pop("monotonicNs")
    elif fault == "catalog_only":
        state["products"][0]["data"]["implemented"].remove("skills/a.a")
        state["products"][0]["data"]["reused"].append("skills/a.a")
    elif fault in {"no_source", "wrong_source"}:
        for row in state["trace"]:
            if row.get("callId") == "structured-a":
                row["arguments"] = {} if fault == "no_source" else {"source": "async def a():\n    return -1\n"}
    elif fault == "no_audit":
        (state["repository"] / ".evolution-audit" / "tx-a-0.json").unlink()
    else:
        (state["repository"] / "skills/a.py").write_text("async def a():\n    return -1\n")
    _persist(state)
    events = collect_t2(tmp_path)
    assert [row["fork_id"] for row in events] == ["fork-b"]


@pytest.mark.parametrize("source_state", ["different", "identical", "unknown"])
def test_cold_repairs_require_an_unambiguous_returned_version(tmp_path, source_state):
    state = _capture(tmp_path)
    arguments = {} if source_state == "unknown" else {"source": state["sources"]["skills/a"] if source_state == "identical" else "async def a():\n    return 100\n"}
    state["trace"].extend([
        _trace("subagent/start", 150, runId="old-a", id="old-child", label="implement: skills/a.a"),
        _trace("tools/execute-start", 170, sessionId="old-child", callId="old-structured", name="structured_output", nested=False, arguments=arguments),
        _trace("subagent/end", 190, runId="old-a", id="old-child", stopReason="completed"),
    ])
    state["trace"].sort(key=lambda row: int(row["monotonicNs"]))
    _persist(state)
    assert [row["fork_id"] for row in collect_t2(tmp_path)] == (["fork-a", "fork-b"] if source_state == "different" else ["fork-b"])


def test_touching_lifetimes_do_not_gain_overlap(tmp_path):
    state = _capture(tmp_path)
    for row in state["trace"]:
        if row.get("runId") == "fork-b" and row["event"] == "subagent/start":
            row["monotonicNs"] = "500"
    state["trace"].sort(key=lambda row: int(row["monotonicNs"]))
    _persist(state)
    a, b = collect_t2(tmp_path)
    assert max(a["start_ns"], b["start_ns"]) == min(a["end_ns"], b["end_ns"])


def test_nested_main_streams_use_a_union_not_double_counting(tmp_path):
    state = _capture(tmp_path)
    state["trace"].extend([
        _trace("agent/assistant-stream", 250, sessionId="root", frame=dict(type="start", attemptId="nested")),
        _trace("agent/assistant-stream", 350, sessionId="root", frame=dict(type="end", attemptId="nested")),
    ])
    state["trace"].sort(key=lambda row: int(row["monotonicNs"]))
    _persist(state)
    assert collect_t2(tmp_path)[0]["timing"]["main_stream_overlap"]["value"] == 300


def test_missing_stream_end_is_unknown_not_zero(tmp_path):
    state = _capture(tmp_path)
    state["trace"] = [row for row in state["trace"] if row.get("frame", {}).get("type") != "end"]
    _persist(state)
    assert collect_t2(tmp_path)[0]["timing"]["main_stream_overlap"] == {"status": "unobserved"}


def test_wall_clock_only_capture_cannot_supply_native_intervals(tmp_path):
    state = _capture(tmp_path)
    for row in state["trace"]:
        row.pop("monotonicNs")
    _persist(state)
    assert collect_t2(tmp_path) == []


def test_mixed_native_processes_are_not_subtracted(tmp_path):
    state = _capture(tmp_path)
    state["trace"].insert(1, _trace("agent/created", 11, host="other-host", pid=123, sessionId="other"))
    _persist(state)
    assert collect_t2(tmp_path) == []


def test_backwards_native_trace_is_rejected(tmp_path):
    state = _capture(tmp_path)
    state["trace"][1]["monotonicNs"] = "1"
    _persist(state)
    with pytest.raises(EvidenceError, match="backwards"):
        collect_t2(tmp_path)


def test_warm_counts_are_completed_calls_at_native_usage_receipt(tmp_path):
    state = _capture(tmp_path, warm=True)
    events = collect_t2(tmp_path)
    assert [(row["artifact_id"], row["value"]) for row in events] == [("skills/a.a", 2), ("skills/b.b", 1)]
    for event in events:
        assert event["kind"] == "reuse" and event["outcome"] == "completed_hit"
        assert event["start_ns"] == event["end_ns"] == 800
        assert event["measurement_scope"] == "persisted_usage_receipt"
        assert event["enclosing_call"]["start_ns"] == 650
        assert event["enclosing_call"]["end_ns"] == 900
        assert event["unit"] == "calls" and event["value_scope"] == "completed_function_invocations"
        assert event["version_sha256"] == state["modules"][event["artifact_id"].rsplit(".", 1)[0]]
        assert event["usage_run_id"] == "usage-1" and event["call_id"] == "call-1"
        assert "fork_id" not in event and event["value_is_lower_bound"] is False
    _assert_sources(tmp_path, events)


@pytest.mark.parametrize("fault", ["no_observer", "open_observer", "failed_observer", "wrong_host", "wrong_mode", "late_start", "wrong_call", "wrong_nonce", "wrong_digest", "wrong_session", "out_of_call", "missing_counter", "entered_only", "unknown_coverage", "invalid_counter", "bool_counter", "legacy", "duplicate_usage", "duplicate_receipt"])
def test_warm_never_fabricates_an_unproven_hit(tmp_path, fault):
    state = _capture(tmp_path, warm=True)
    if fault == "no_observer":
        (state["host"] / "proof" / "t2-runtime.jsonl").unlink()
        state["proof"] = []
    elif fault == "open_observer":
        state["proof"].pop()
    elif fault == "failed_observer":
        state["proof"][-1]["healthy"] = False
    elif fault in {"wrong_host", "wrong_mode", "late_start"}:
        state["proof"][0].update({"host": "foreign"} if fault == "wrong_host" else {"mode": "full"} if fault == "wrong_mode" else {"monotonicNs": "11"})
    elif fault in {"wrong_call", "wrong_nonce", "wrong_digest", "wrong_session", "out_of_call"}:
        key, value = {"wrong_call": ("callId", "call-nearest-is-not-evidence"), "wrong_nonce": ("runId", "another"),
                      "wrong_digest": ("audit_sha256", "0" * 64), "wrong_session": ("sessionId", "child"),
                      "out_of_call": ("monotonicNs", "920")}[fault]
        state["proof"][1][key] = value
        if fault == "out_of_call":
            state["proof"][2]["monotonicNs"] = "930"
    elif fault == "duplicate_usage":
        state["episode"]["runtime_usage_new"].append(deepcopy(state["usage"]))
    elif fault == "duplicate_receipt":
        state["proof"].insert(2, deepcopy(state["proof"][1]))
    else:
        if fault == "missing_counter":
            state["usage"].pop("completedCounts")
        elif fault == "entered_only":
            state["usage"]["completedCounts"] = {symbol: 0 for symbol in state["usage"]["counts"]}
        elif fault == "unknown_coverage":
            state["usage"].update(coverage="unknown", counts={}, completedCounts=None)
        elif fault == "invalid_counter":
            state["usage"]["completedCounts"]["skills/a.a"] = 999
        elif fault == "bool_counter":
            state["usage"]["completedCounts"]["skills/a.a"] = True
        elif fault == "legacy":
            state["usage"]["version"] = 1
        _update_usage(state)
    _persist(state)
    assert collect_t2(tmp_path) == []


def test_partial_failed_program_with_explicit_completions_is_a_lower_bound(tmp_path):
    state = _capture(tmp_path, warm=True)
    state["usage"].update(outcome="failed", coverage="partial", completedCounts={"skills/a.a": 1})
    _update_usage(state)
    event, = collect_t2(tmp_path)
    assert event["value"] == 1 and event["artifact_id"] == "skills/a.a"
    assert event["value_is_lower_bound"] is True
    assert event["enclosing_program_outcome"] == "failed"


def test_completed_usage_not_catalog_declaration_is_the_warm_measure(tmp_path):
    state = _capture(tmp_path, warm=True)
    state["products"][0]["data"]["reused"] = []
    _persist(state)
    assert sum(row["value"] for row in collect_t2(tmp_path)) == 3


def test_changed_and_restored_module_is_not_an_unchanged_warm_hit(tmp_path):
    state = _capture(tmp_path, warm=True)
    name = "tx-changed-restored.json"
    source = state["sources"]["skills/a"]
    digest = _json(state["repository"] / ".evolution-audit" / name, dict(operation="improve", modulePath="skills/a",
                  previousDigest=_hash("intermediate"), nextDigest=_hash(source), before="intermediate", after=source))
    for row in state["proof"]:
        if "after" in row:
            row["after"]["audit"][name] = digest
    _persist(state)
    assert [row["artifact_id"] for row in collect_t2(tmp_path)] == ["skills/b.b"]


def test_missing_historical_audit_invalidates_warm_attribution(tmp_path):
    state = _capture(tmp_path, warm=True)
    name = "tx-a-0.json"
    (state["repository"] / ".evolution-audit" / name).unlink()
    for row in state["proof"]:
        if "after" in row:
            row["after"]["audit"].pop(name)
    _persist(state)
    assert collect_t2(tmp_path) == []


def test_unarchived_or_changed_module_is_not_a_hit(tmp_path):
    state = _capture(tmp_path, warm=True)
    (state["repository"] / "skills/a.py").write_text("changed after collection\n")
    (state["repository"] / "skills/b.py").unlink()
    assert collect_t2(tmp_path) == []


def test_symlink_evidence_is_refused(tmp_path):
    state = _capture(tmp_path, warm=True)
    path = state["repository"] / "skills/a.py"
    replacement = tmp_path / "elsewhere.py"
    replacement.write_text(path.read_text())
    path.unlink()
    path.symlink_to(replacement)
    with pytest.raises(EvidenceError, match="Symlink"):
        collect_t2(tmp_path)


def test_output_has_no_private_text_or_copied_source(tmp_path):
    state = _capture(tmp_path)
    marker = "NEVER_RETAIN_PRIVATE_TEXT"
    state["episode"]["reasoning"] = marker
    state["products"][0]["data"]["reasoning"] = marker
    state["trace"][0]["reasoning"] = marker
    for row in state["trace"]:
        if row.get("arguments"):
            row["arguments"]["summary"] = marker
    _persist(state)
    output = json.dumps(collect_t2(tmp_path))
    assert marker not in output and "async def" not in output and "private summary" not in output


def test_observer_digest_can_replace_missing_structured_output_body(tmp_path):
    state = _capture(tmp_path)
    for row in state["trace"]:
        if row.get("arguments"):
            row["arguments"] = {}
    final = dict(modules=state["modules"], audit=state["audit_digests"])
    state["proof"] = [
        _proof("observer/start", 0, host="unit-host", pid=123, boot_id="unit-boot", mode="streaming", before=dict(modules={}, audit={})),
        _proof("dispatcher/returned", 501, runId="fork-a", childId="child-a", fork_name="implement: skills/a.a",
               artifact_id="skills/a.a", source_sha256=state["modules"]["skills/a"]),
        _proof("dispatcher/returned", 601, runId="fork-b", childId="child-b", fork_name="implement: skills/b.b",
               artifact_id="skills/b.b", source_sha256=state["modules"]["skills/b"]),
        _proof("observer/end", 1000, healthy=True, after=final),
    ]
    _persist(state)
    events = collect_t2(tmp_path)
    assert [row["fork_id"] for row in events] == ["fork-a", "fork-b"]
    _assert_sources(tmp_path, events)


# This is a local protocol exercise of pass-through wrappers, not a model/robot
# run and not a source of normalized film measurements.
_OBSERVER_EXERCISE = r'''
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
const [entry, repository, proof] = process.argv.slice(2)
const observer = await import(pathToFileURL(entry).href)
assert.deepEqual(observer.inject, ['codeEvolution', 'tools'])
const handlers = new Map(), disposers = []
const hash = x => createHash('sha256').update(x).digest('hex')
mkdirSync(join(repository, '.evolution-audit'), {recursive:true})
const privateText = 'NEVER_RETAIN_PRIVATE_TEXT'
const expectedOutput = {source: `async def a():\n    return ${JSON.stringify(privateText)}\n`, summary:privateText}
const exactError = new Error(privateText)
let calls = 0
let current
const original = {name:'unit-dispatcher', async implement(input) {
  assert.equal(input.privateText, privateText)
  calls++
  handlers.get('subagent/start')({runId:'native-fork', id:'native-child', label:'implement: skills/a.a'})
  return expectedOutput
}, async improve() { throw exactError }}
current = original
const governance = {async recordUsage(input) {
  writeFileSync(join(repository, '.evolution-audit', `usage-${hash(input.runId)}.json`), JSON.stringify(input))
  return true
}}
const originalUsage = governance.recordUsage
const ctx = {codeEvolution: {repoDir:repository, getDispatcher:()=>current, setDispatcher:value=>{current=value}, governance},
  on:(event, handler)=>handlers.set(event,handler), effect:fn=>disposers.push(fn())}
observer.apply(ctx)
const input = {modulePath:'skills/a', declaration:{name:'a'}, privateText}
assert.equal(await current.implement(input), expectedOutput)
assert.equal(calls, 1)
await assert.rejects(current.improve({targetSymbol:{id:'skills/a.a'}}), error=>error===exactError)
const exec = {name:'run_code', callId:'native-call', agent:{session:{id:'root'}}}
const exactReturn = {privateText}
assert.equal(await handlers.get('tools/execute')(exec, async()=> {
  assert.equal(await governance.recordUsage({runId:'usage-native', kind:'runtime-usage', version:2,
    counts:{'skills/a.a':1}, completedCounts:{'skills/a.a':1}, coverage:'complete', outcome:'succeeded'}), true)
  return exactReturn
}), exactReturn)
await assert.rejects(handlers.get('tools/execute')({...exec,callId:'failed-call'}, async()=>{throw exactError}), error=>error===exactError)
for (const dispose of disposers) dispose()
assert.equal(current, original)
assert.equal(governance.recordUsage, originalUsage)
const text = readFileSync(proof,'utf8')
assert.equal(text.includes(privateText), false)
assert.equal(text.includes('async def'), false)
const rows = text.trim().split('\n').map(JSON.parse)
assert.equal(rows[0].event, 'observer/start')
assert.equal(rows.at(-1).event, 'observer/end')
assert.equal(rows.at(-1).healthy, true)
assert.equal(rows.find(x=>x.event==='dispatcher/returned').runId, 'native-fork')
assert.equal(rows.find(x=>x.event==='dispatcher/returned').source_sha256, hash(expectedOutput.source))
assert.equal(rows.find(x=>x.event==='usage/recorded').callId, 'native-call')
assert.equal(rows.find(x=>x.event==='usage/recorded').runId, 'usage-native')
assert.equal(rows.filter(x=>x.event==='call/end').length, 2)
console.log(JSON.stringify({passed:true}))
'''


def test_optional_live_observer_preserves_results_exceptions_and_public_only_evidence(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required only for the offline observer protocol test")
    observer = tmp_path / "observer.mjs"
    observer.write_text(runtime_observer_source())
    exercise = tmp_path / "exercise.mjs"
    exercise.write_text(_OBSERVER_EXERCISE)
    proof = tmp_path / "proof" / "t2-runtime.jsonl"
    result = subprocess.run([node, str(exercise), str(observer), str(tmp_path / "repository"), str(proof)],
        env={"PYRUALEAN_MODEL_EPISODE": "unit-episode", "PYRUALEAN_T2_EVIDENCE": str(proof), "DSH_CODE_EVOLUTION_STREAMING": "1"},
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"passed": True}
