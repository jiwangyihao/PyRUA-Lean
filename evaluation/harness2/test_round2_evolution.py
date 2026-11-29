"""Offline protocol/evidence tests only; these are not Stage-B runtime evidence."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import time

import pytest
import yaml

from mechanism import EXAMPLES, PUBLISH_SCRIPT, VARIANTS, controlled_prompt
from round2_evolution import (
    MODEL, CHAT_TRANSPORT_POLICY, apply_transport_receipt, chat_transport_receipt, evaluate_gates, fork_metrics, fresh_output, interval_union, make_plan,
    observed_schema, parse_sse, schema_trace_provenance, single_attempt_completed, stream_attempt_counts, strict_json, usage_metrics,
)


def test_evolution_overlay_applies_implementer_effort_policy():
    class CordisConfig(yaml.SafeLoader):
        pass

    # Cordis evaluates !!js scalars. A plain ternary containing ': ' can
    # instead become a YAML mapping, silently preventing plugin activation.
    CordisConfig.add_constructor('tag:yaml.org,2002:js',
                                 lambda loader, node: {'js': loader.construct_scalar(node)})
    root = Path(__file__).resolve().parents[2]
    overlay = root / 'packages/dsh-code-evolution/cordis.patch.yml'
    entries = yaml.load(overlay.read_text(), Loader=CordisConfig)
    [plugin] = [p for group in entries for p in group['insert'] if p['id'] == 'code-evolution']
    expression = plugin['config']['subagentReasoning']['js']
    probe = """
        const { expression, cases } = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
        const resolve = new Function('process', 'return (' + expression + ')');
        const efforts = cases.map(([parent, override]) => resolve({env: {
            DSH_CODE_EVOLUTION_SUBAGENT_REASONING: parent ?? undefined,
            DSH_CODE_EVOLUTION_IMPLEMENTER_REASONING: override ?? undefined,
        }}));
        process.stdout.write(JSON.stringify(efforts));
    """
    cases = [('high', None), ('xhigh', None), ('medium', None), ('high', 'low'), ('high', 'xhigh'), (None, None)]
    result = subprocess.run(['node', '-e', probe], check=True, capture_output=True, text=True,
                            input=json.dumps({'expression': expression, 'cases': cases}))
    assert json.loads(result.stdout) == ['high', 'xhigh', 'medium', 'low', 'xhigh', None]


def test_fixed_pair_order_and_repository_isolation():
    plan = make_plan()
    rows = plan["episodes"]
    assert len(rows) == 12
    assert [(row["variant"], row["phase"]) for row in rows[:4]] == [
        ("reg-ts", "cold"), ("reg-py-json", "cold"), ("reg-ts", "warm"), ("reg-py-json", "warm")]
    assert [row["evolution"] for row in rows[4:]] == ["full", "streaming"] * 4
    assert plan["automatic_retries"] == 0 and plan["warm_unconditional"] is True
    assert {(row["task"], row["seed"]) for row in rows} == {("PrepareCoffee", 1)}
    assert all(row["extra_prompt"] == "" for row in rows[:4])
    assert all(row["budget_s"] == 600 for row in rows[:4])
    assert all(row["budget_s"] == 180 for row in rows[4:])
    pairs = {}
    for row in rows:
        key = (row["cohort"], row["variant"], row["evolution"])
        pairs.setdefault(key, []).append(row)
    assert len({pair[0]["repository"] for pair in pairs.values()}) == 6
    for cold, warm in pairs.values():
        assert cold["phase"] == "cold" and warm["phase"] == "warm"
        assert cold["repository"] == warm["repository"]
        assert cold["extra_prompt_sha256"] == warm["extra_prompt_sha256"]
    for variant in VARIANTS:
        full = pairs[("controlled", variant, "full")][0]
        stream = pairs[("controlled", variant, "streaming")][0]
        assert full["extra_prompt"] == stream["extra_prompt"]
        assert full["repository"] != stream["repository"]
    assert plan["schema_smoke"]["order"] == list(VARIANTS) * 5
    assert plan["schema_smoke"]["execute_generated_code"] is False


def test_independent_language_probe_cannot_omit_a_control_or_reuse_another_seed():
    plan = make_plan("controlled", variant="reg-py-json", seed=2)
    rows = plan["episodes"]
    assert [(r["evolution"], r["phase"]) for r in rows] == [
        ("full", "cold"), ("streaming", "cold"), ("full", "warm"), ("streaming", "warm")]
    assert {(r["seed"], r["variant"]) for r in rows} == {(2, "reg-py-json")}
    assert len({r["extra_prompt_sha256"] for r in rows}) == 1
    assert rows[0]["repository"] == rows[2]["repository"] != rows[1]["repository"] == rows[3]["repository"]
    assert set(plan["order"]).isdisjoint(make_plan("controlled")["order"])
    with pytest.raises(ValueError, match="separate gate reports"):
        evaluate_gates([rows[0], dict(rows[0], seed=1)], None)
    with pytest.raises(ValueError, match="controlled pair"):
        make_plan("natural", variant="reg-py-json")


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_budgets_are_not_preregistered(value):
    with pytest.raises(ValueError):
        make_plan(natural_budget_s=value)


def test_controlled_examples_are_inline_not_structured_fields():
    for variant in VARIANTS:
        prompt = controlled_prompt(variant)
        assert "@module" in EXAMPLES[variant] and "@improve" in EXAMPLES[variant]
        assert "COMPOSITION" in EXAMPLES[variant]
        assert "never declare/improve JSON fields" in prompt
        assert "structured run_code declare array" not in prompt
        assert "artificial waits" in prompt
    assert EXAMPLES["reg-ts"].count("declare async function") == 3
    assert "async def" in EXAMPLES["reg-py-json"]
    assert "writeModule" in PUBLISH_SCRIPT
    assert "eval(" not in PUBLISH_SCRIPT and "new Function" not in PUBLISH_SCRIPT


def test_controlled_examples_have_actual_product_async_flags(tmp_path):
    parser = Path(__file__).resolve().parents[2] / "packages/dsh-code-evolution/lib/parser.js"
    script = tmp_path / "parse-controlled-examples.mjs"
    script.write_text("""import { pathToFileURL } from 'node:url';
const { parseDeclarativeCodeBlock } = await import(pathToFileURL(process.argv[2]).href);
let input = ''; for await (const chunk of process.stdin) input += chunk;
const examples = JSON.parse(input);
const result = {};
for (const [variant, source] of Object.entries(examples)) {
  const parsed = parseDeclarativeCodeBlock(variant === 'reg-ts' ? 'typescript' : 'python', source, {}, {strictImproveContract: true});
  result[variant] = parsed.declarations.map(({name, isAsync}) => ({name, isAsync}));
}
process.stdout.write(JSON.stringify(result));
""", encoding="utf-8")
    result = subprocess.run(["node", str(script), str(parser)], input=json.dumps(EXAMPLES),
                            capture_output=True, text=True, check=True, timeout=30)
    parsed = json.loads(result.stdout)
    assert parsed == {
        "reg-ts": [{"name": name, "isAsync": True} for name in ("readBenchState", "showBenchViews", "openBenchGripper")],
        "reg-py-json": [{"name": name, "isAsync": True} for name in ("read_bench_state", "show_bench_views", "open_bench_gripper")],
    }


def usage(run_id="r1", counts=None, completed=None, coverage="complete", outcome="succeeded", version=2):
    return dict(version=version, kind="runtime-usage", runId=run_id, outcome=outcome,
                counts={"skills/a.a": 1} if counts is None else counts,
                completedCounts={"skills/a.a": 1} if completed is None else completed,
                coverage=coverage)


def test_body_completions_do_not_depend_on_enclosing_program_success():
    journals = [usage(outcome="failed", counts={"skills/a.a": 2, "skills/b.b": 1},
                      completed={"skills/a.a": 1, "skills/b.b": 0})]
    before = {"skills/a": "a" * 64, "skills/b": "b" * 64}
    result = usage_metrics(journals, before, before, set())
    assert result["counts"] == {"skills/a.a": 2, "skills/b.b": 1}
    assert result["completedCounts"] == {"skills/a.a": 1, "skills/b.b": 0}
    assert result["warm_entered"] == 3 and result["warm_completed"] == 1
    assert result["enclosing_program_outcomes"] == {"failed": 1}
    assert result["warm_versions"][0]["module_sha256"] == "a" * 64


def test_unknown_or_partial_completion_is_not_filled_with_zero():
    unknown = usage(run_id="r2", counts={}, coverage="unknown", outcome="aborted")
    unknown["completedCounts"] = None
    result = usage_metrics([usage(), unknown], {"skills/a": "v"}, {"skills/a": "v"}, set())
    assert result["completedCounts"] is None
    assert result["warm_completed"] is None
    assert result["warm_completed_lower_bound"] == 1
    assert result["warm_versions"][0]["completed"] is None
    assert usage_metrics(None, {}, {}, None)["coverage"] == "unknown"
    assert usage_metrics([usage(version=1)], {}, {}, set())["invalid_or_legacy_records"] == 1


def test_mutation_even_back_to_same_digest_forbids_version_credit():
    before = {"skills/a": "same"}
    result = usage_metrics([usage()], before, before, {"skills/a"})
    assert result["warm_versions"] == [] and result["warm_entered"] == 0
    assert usage_metrics([usage()], before, before, None)["version_attribution_available"] is False


def test_duplicate_and_invalid_counters_cannot_inflate_reuse():
    result = usage_metrics([usage(), usage()], {"skills/a": "x"}, {"skills/a": "x"}, set())
    assert result["counts"] == {"skills/a.a": 1}
    assert result["invalid_or_legacy_records"] == 1
    bad = usage(completed={"skills/a.a": 2})
    assert usage_metrics([bad], {}, {}, set())["coverage"] == "unknown"
    assert usage_metrics([usage(counts={"skills/a.a": True})], {}, {}, set())["coverage"] == "unknown"


def test_closed_fork_intersections_not_summed_overlapping_waits():
    trace = [
        dict(event="agent/assistant-stream", sessionId="parent", at=0, frame=dict(type="start", attemptId="s")),
        dict(event="subagent/start", id="child1", runId="f1", label="implement: skills/a.a", at=10),
        dict(event="subagent/start", id="child2", runId="f2", label="implement: skills/b.b", at=20),
        dict(event="agent/assistant-stream", sessionId="parent", at=30, frame=dict(type="end", attemptId="s")),
        dict(event="tools/execute-start", callId="c", name="run_code", nested=False, at=30),
        dict(event="subagent/end", runId="f1", stopReason="completed", at=50),
        dict(event="subagent/end", runId="f2", stopReason="aborted", at=60),
    ]
    events = [dict(type="plugin:dsh-code-evolution/materialized", time=70,
                   data=dict(callId="c", waitMs=40, implemented=["skills/a.a"], improved=[], reused=[])),
              dict(type="plugin:dsh-code-evolution/task-repair", data=dict(
                  flightId="flight", taskId="task", symbolId="skills/b.b", modulePath="skills/b",
                  operation="implement", label="implement: skills/b.b", attempt=2,
                  decision="relaunch", category="dependency_changed", truncated=False))]
    result = fork_metrics(trace, events)
    assert result["child_wait_ms"] == 30
    assert result["fork_main_overlap_ms"] == 20
    assert result["fork_work_ms"] == 80
    assert result["peak_closed_fork_concurrency"] == 2
    assert result["repair_categories"] == {"dependency_changed": 1}
    assert result["cancelled_forks_with_unknown_reason"] == 1
    # The child overlapped the parent, but legacy events cannot prove its work was handed off.
    assert result["materialization_handoffs"][0]["handoff"] is None
    events[0]["data"].update(handoff=False, originalSha256="a" * 64)
    assert fork_metrics(trace, events)["materialization_handoffs"] == [dict(
        call_id="c", source_sha256="a" * 64, handoff=False, implementations=1, improvements=0)]
    incomplete = fork_metrics(trace[:-1], events)
    assert incomplete["child_wait_ms"] is None and incomplete["fork_work_ms"] is None
    assert interval_union([(0, 10), (5, 20), (20, 30)]) == 30


def sse_tool(arguments='{"code":"return 1","description":"Compute"}', *, done=True, finish="tool_calls", reasoning=False):
    chunks = []
    if reasoning:
        chunks.append(dict(choices=[dict(index=0, delta=dict(reasoning_content="NEVER_PERSIST_PRIVATE_REASONING"))]))
    chunks.extend([
        dict(id="response1", choices=[dict(index=0, delta=dict(tool_calls=[dict(index=0, id="call1", type="function",
            function=dict(name="run_code", arguments=arguments[:12]))]))]),
        dict(id="response1", choices=[dict(index=0, delta=dict(tool_calls=[dict(index=0,
            function=dict(arguments=arguments[12:]))]), finish_reason=finish)]),
        dict(choices=[], usage=dict(prompt_tokens=10, completion_tokens=20, total_tokens=30)),
    ])
    lines = []
    for row in chunks:
        lines.extend([("data: " + json.dumps(row) + "\n").encode(), b"\n"])
    if done:
        lines.extend([b"data: [DONE]\n", b"\n"])
    return lines


def test_complete_stream_parse_drops_private_output():
    parsed = parse_sse(sse_tool(reasoning=True), time.monotonic() + 30)
    assert parsed["outcome"] == "parsed"
    assert parsed["arguments"] == {"code": "return 1", "description": "Compute"}
    assert parsed["sse_done"] is True
    assert parsed["usage"]["total_tokens"] == 30
    assert "NEVER_PERSIST_PRIVATE_REASONING" not in json.dumps(parsed)


@pytest.mark.parametrize("arguments", [
    '{"code":"return 1","description":"ok"} trailing',
    '{"code":"return 1","description":"ok","code":"return 2"}',
    '{"code":"return 1","description":"ok"' + " " * 300,
    '{"code":"","description":"ok"}',
])
def test_malformed_arguments_are_not_repaired(arguments):
    result = parse_sse(sse_tool(arguments), time.monotonic() + 30)
    assert result["outcome"] == "malformed_arguments"
    assert result["arguments"] is None


def test_missing_terminator_and_token_limit_are_not_model_success():
    assert parse_sse(sse_tool(done=False), time.monotonic() + 30)["outcome"] == "incomplete_or_non_tool_response"
    assert parse_sse(sse_tool(finish="length"), time.monotonic() + 30)["outcome"] == "incomplete_or_non_tool_response"
    expired = parse_sse(sse_tool(), time.monotonic() - 1)
    assert expired["outcome"] == "transport_or_stream_error"
    assert expired["error_class"] == "TimeoutError"
    assert expired["arguments"] is None
    with pytest.raises(ValueError):
        strict_json('{"value": NaN}')


def sse_events(*events):
    return [line for event in events
            for line in (("data: " + json.dumps(event) + "\n").encode(), b"\n")]


def test_streamed_provider_error_is_not_a_json_or_transport_failure():
    stream = sse_events(
        dict(id="response1", choices=[dict(index=0, delta=dict(role="assistant"))]),
        dict(error=dict(message="NEVER_PERSIST_UPSTREAM_BODY", code="private-provider-detail")),
    )
    result = parse_sse(stream, time.monotonic() + 30)
    assert result["outcome"] == "provider_stream_error"
    assert result["failure_code"] == "provider_stream_error"
    assert result["provider_error_count"] == 1
    assert result["tool_argument_deltas"] == result["tool_call_count"] == 0
    assert result["finish_reason_count"] == result["sse_done_count"] == 0
    assert result["chunks"] == 2
    assert result["response_id"] == "response1"
    assert result["arguments"] is None
    assert "NEVER_PERSIST" not in json.dumps(result)
    assert "private-provider-detail" not in json.dumps(result)


def test_provider_failure_retains_partial_argument_fingerprint_not_content():
    partial = '{"code":"return \'private-雪\'","description":"Incomplete"' + " \n" * 255
    stream = sse_events(dict(id="response1", choices=[dict(index=0, delta=dict(tool_calls=[
        dict(index=0, id="call1", function=dict(name="run_code", arguments=partial))]))]),
        dict(error=dict(message="NEVER_PERSIST_UPSTREAM_BODY")))
    result = parse_sse(stream, time.monotonic() + 30)
    assert result["outcome"] == "provider_stream_error"
    assert result["argument_bytes"] == len(partial.encode())
    assert result["arguments_sha256"] == hashlib.sha256(partial.encode()).hexdigest()
    assert result["tool_argument_deltas"] == 1
    assert result["arguments_json_valid"] is False
    assert result["arguments_end_in_object_close"] is False
    assert result["upstream_sequence_gaps"] is None
    assert result["argument_boundary"] == "gateway_chat_sse"
    assert result["arguments"] is None
    assert "private-" not in json.dumps(result)
    assert "NEVER_PERSIST" not in json.dumps(result)


def test_incomplete_stream_keeps_closed_json_distinct_from_success():
    result = parse_sse(sse_tool(done=False), time.monotonic() + 30)
    assert result["outcome"] == "incomplete_or_non_tool_response"
    assert result["arguments_json_valid"] is True
    assert result["arguments_end_in_object_close"] is True
    assert result["finish_reason_count"] == 1
    assert result["sse_done_count"] == 0
    assert result["arguments"] is None


def test_repeated_finish_and_done_markers_remain_failures_with_counts():
    terminal = dict(choices=[dict(index=0, delta={}, finish_reason="tool_calls")])
    result = parse_sse(sse_tool(done=False) + sse_events(terminal), time.monotonic() + 30)
    assert result["outcome"] == "stream_protocol_error"
    assert result["failure_code"] == "repeated_completion_finish"
    assert result["finish_reason_count"] == 2
    assert result["arguments_json_valid"] is True
    assert result["arguments"] is None
    result = parse_sse(sse_tool() + [b"data: [DONE]\n", b"\n"], time.monotonic() + 30)
    assert result["outcome"] == "stream_protocol_error"
    assert result["failure_code"] == "repeated_sse_done"
    assert result["sse_done_count"] == 2
    assert result["arguments"] is None


def test_native_retry_tail_cannot_replace_an_abandoned_tool_call():
    partial = '{"code":"return 1","description":"Incomplete"' + " " * 255
    first = dict(index=0, id="abandoned", function=dict(name="run_code", arguments=partial))
    retry = dict(index=1, id="retry", function=dict(name="run_code", arguments='{"code":"return 2","description":"Complete"}'))
    result = parse_sse(sse_events(
        dict(choices=[dict(index=0, delta=dict(tool_calls=[first]))]),
        dict(choices=[dict(index=0, delta=dict(tool_calls=[retry]), finish_reason="tool_calls")]),
    ) + [b"data: [DONE]\n", b"\n"], time.monotonic() + 30)
    assert result["outcome"] == "stream_protocol_error"
    assert result["failure_code"] == "unexpected_tool_call"
    assert result["arguments_json_valid"] is False
    assert result["arguments_sha256"] == hashlib.sha256(partial.encode()).hexdigest()
    assert result["arguments"] is None


def test_malformed_sse_and_late_deltas_do_not_masquerade_as_provider_errors():
    result = parse_sse([b'data: {"NEVER_PERSIST_PRIVATE_BODY":\n', b"\n"], time.monotonic() + 30)
    assert result["outcome"] == "stream_protocol_error"
    assert result["failure_code"] == "invalid_sse_json"
    assert result["provider_error_count"] == 0
    assert "NEVER_PERSIST" not in json.dumps(result)
    late = dict(choices=[dict(index=0, delta=dict(tool_calls=[dict(index=0, function=dict(arguments=" "))]))])
    result = parse_sse(sse_tool(done=False) + sse_events(late), time.monotonic() + 30)
    assert result["failure_code"] == "delta_after_completion_finish"
    assert result["arguments"] is None


def test_blocked_replay_retains_first_argument_fingerprint_without_provider_refusal():
    partial = '{"code":"return 1","description":"Incomplete"' + " " * 255
    stream = sse_events(dict(choices=[dict(index=0, delta=dict(tool_calls=[
        dict(index=0, id="abandoned", function=dict(name="run_code", arguments=partial))]))]),
        dict(error=dict(code="chat_retry_blocked", message="PRIVATE_DETAIL")))
    result = parse_sse(stream, time.monotonic() + 30)
    assert result["outcome"] == "transport_replay_blocked"
    assert result["failure_code"] == "chat_retry_blocked"
    assert result["blocked_replay_count"] == 1
    assert result["provider_error_count"] == 0
    assert result["refusal"] is False
    assert result["sse_done"] is False
    assert result["arguments_sha256"] == hashlib.sha256(partial.encode()).hexdigest()
    assert result["arguments_json_valid"] is False
    assert result["arguments"] is None
    assert "PRIVATE_DETAIL" not in json.dumps(result)


@pytest.mark.parametrize("code", ["chat_request_aborted", "chat_stream_interrupted"])
def test_local_termination_is_not_provider_error_or_success(code):
    stream = [*sse_tool(done=False), *sse_events(dict(error=dict(code=code)))]
    result = parse_sse(stream, time.monotonic() + 30)
    assert result["arguments_json_valid"] is True
    assert result["outcome"] == "transport_or_stream_error"
    assert result["failure_code"] == code
    assert result["provider_error_count"] == 0
    assert result["arguments"] is None


def test_disconnect_keeps_partial_evidence_and_never_credits_complete_json():
    def disconnected():
        yield from sse_tool(done=False)
        raise ConnectionError("PRIVATE_DETAIL")
    result = parse_sse(disconnected(), time.monotonic() + 30)
    assert result["outcome"] == "transport_or_stream_error"
    assert result["error_class"] == "ConnectionError"
    assert result["arguments_json_valid"] is True
    assert result["argument_bytes"] > 0
    assert result["tool_argument_deltas"] == 2
    assert result["arguments"] is None
    assert "PRIVATE_DETAIL" not in json.dumps(result)


def completed_transport():
    return dict(observed=True, **CHAT_TRANSPORT_POLICY, dispatched_attempts=1, automatic_retries=0,
                blocked_retries=0, first_attempt_outcome="response", first_http_status=200, status="completed")


def test_transport_receipt_requires_identity_join_and_keeps_blocked_attempts(tmp_path):
    ledger = tmp_path / "requests.jsonl"
    gateway = dict(ledger=str(ledger))
    request = dict(type="request", id="request1", model=MODEL, stream=True,
                   attribution={"x-pyrua-request-id": "episode1"})
    transport = completed_transport()
    result = dict(type="result", id="request1", status="completed", transport=transport)
    def persist(rows):
        ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    persist([request, result])
    receipt = chat_transport_receipt(gateway, "request1", "episode1")
    assert single_attempt_completed(receipt)
    assert receipt["result_sha256"]
    for request_id, episode in [(None, "episode1"), ("request2", "episode1"), ("request1", "episode2")]:
        unknown = chat_transport_receipt(gateway, request_id, episode)
        assert unknown["automatic_retries"] is None
        assert not single_attempt_completed(unknown)
    result["status"] = "retry-blocked"
    transport["blocked_retries"] = 1
    transport["first_http_status"] = 429
    persist([request, result])
    blocked = chat_transport_receipt(gateway, "request1", "episode1")
    assert blocked["observed"] is True
    assert blocked["blocked_retries"] == 1
    assert blocked["automatic_retries"] == 0
    assert blocked["first_http_status"] == 429
    assert blocked["upstream_failure_cause"] is None
    assert not single_attempt_completed(blocked)
    for rows in ([request], [request, result, result], [request, dict(result, transport={})]):
        persist(rows)
        unknown = chat_transport_receipt(gateway, "request1", "episode1")
        assert unknown["automatic_retries"] is None
        assert not single_attempt_completed(unknown)


@pytest.mark.parametrize("wire_outcome,counter", [
    ("provider_stream_error", "provider_stream_errors"),
    ("stream_protocol_error", "stream_protocol_errors"),
    ("malformed_arguments", "malformed_arguments"),
])
def test_blocked_retry_cannot_erase_prior_wire_fault_or_counter(tmp_path, wire_outcome, counter):
    streams = {
        "provider_stream_error": sse_events(dict(error=dict(message="PRIVATE_PROVIDER_DETAIL"))),
        "stream_protocol_error": [b'data: {invalid-json}\n', b'\n'],
        "malformed_arguments": sse_tool('{"code":"return 1","description":"Incomplete"'),
    }
    record = parse_sse(streams[wire_outcome], time.monotonic() + 30)
    record.pop("arguments")
    assert record["outcome"] == wire_outcome
    ledger = tmp_path / "requests.jsonl"
    request = dict(type="request", id="request1", model=MODEL, stream=True,
                   attribution={"x-pyrua-request-id": "episode1"})
    result = dict(type="result", id="request1", status="retry-blocked",
                  transport=dict(completed_transport(), blocked_retries=1))
    ledger.write_text(json.dumps(request) + "\n" + json.dumps(result) + "\n")
    transport = chat_transport_receipt(dict(ledger=str(ledger)), "request1", "episode1")
    apply_transport_receipt(record, transport)
    assert record["outcome"] == "transport_replay_blocked"
    assert record["wire_outcome"] == wire_outcome
    assert record["transport_verdict"] == "replay_blocked"
    assert record["transport"]["blocked_retries"] == 1
    summary = stream_attempt_counts([record])
    assert summary[counter] == 1
    assert summary["wire_outcomes"] == {wire_outcome: 1}
    assert summary["complete_valid_calls"] == 0
    assert summary["passed"] is False
    assert "PRIVATE_PROVIDER_DETAIL" not in json.dumps(record)


def write_schema_trace(path, *, variant="reg-ts", evolution="none", parameters=None):
    if parameters is None:
        parameters = dict(type="object", properties={"code": {"type": "string"}, "description": {"type": "string"}},
                          required=["code", "description"], additionalProperties=False)
    row = dict(event="harness2/run-code-schema", schema="pyrualean-observed-run-code-v1", source="llm/stream",
        episode="unit-fixture", variant=variant, evolution=evolution, provider="omp-codex", model=MODEL,
        tool=dict(name="run_code", description="Official-schema fixture for offline testing only", parameters=parameters))
    path.write_text(json.dumps(row) + "\n")
    return row


def test_actual_schema_observation_required_and_obsolete_fields_rejected(tmp_path):
    path = tmp_path / "trace.jsonl"
    row = write_schema_trace(path)
    assert observed_schema(path, "reg-ts", False) == row["tool"]
    with pytest.raises(ValueError):
        observed_schema(path, "reg-py-json", False)
    row["tool"]["parameters"]["properties"]["improve"] = {"oneOf": [{"type": "string"}]}
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        observed_schema(path, "reg-ts", False)


def test_schema_provenance_binds_product_launch_not_task_success(tmp_path):
    path = tmp_path / "trace.jsonl"
    write_schema_trace(path)
    packages = tmp_path / "packages"
    (tmp_path / "episode.json").write_text(json.dumps(dict(episode="unit-fixture", variant="reg-ts",
        no_vla=True, evolution="none", success=False, status="timeout")))
    (tmp_path / "command.json").write_text(json.dumps(dict(argv=["node", str(packages / "dsh-pyrualean/lib/launch.js")])))
    assert len(schema_trace_provenance(path, packages, "reg-ts", False)) == 3
    with pytest.raises(ValueError):
        schema_trace_provenance(path, tmp_path / "different-packages", "reg-ts", False)


def complete_gate_rows():
    rows = []
    for planned in make_plan()["episodes"]:
        row = deepcopy(planned)
        row.update(evidence_complete=True, startup_verified=True, bridge_complete=True, identity_matches=True,
            pair_hash="pair", motions=1, tool_call_error_observations=0, malformed_response_observations=0,
            outcomes={"status": "completed", "simulator_success": False},
            accepted_declarations=3, improved=1, forks_started=4, repeated_fork_labels=0, repair_events=[],
            repository_before={"skills/a": "digest"}, repository_after={"skills/a": "digest"},
            child_wait_ms=1000 if row["evolution"] == "full" else 500, fork_main_overlap_ms=100,
            usage=dict(warm_entered=1, warm_completed_lower_bound=1, enclosing_program_outcomes={"succeeded": 1}))
        rows.append(row)
    return rows


def complete_stream_report():
    return dict(schema="pyrualean-round2-t2-stream-v1", passed=True, executed_generated_code=False, automatic_retries=0,
        attempts=[dict(index=index + 1, variant=variant, outcome="complete_valid_tool_call", sse_done=True,
                       schema_valid=True, syntax_valid=True, finish_reason="tool_calls", executed=False,
                       transport=completed_transport())
                  for index, variant in enumerate(list(VARIANTS) * 5)])


def test_t2_gates_do_not_claim_task_efficacy_or_stage_c_authorization():
    result = evaluate_gates(complete_gate_rows(), complete_stream_report())
    assert result["passed"] is True
    assert result["stage_c_authorized"] is False
    assert evaluate_gates([], None)["passed"] is False


def test_missing_motion_wrong_pairs_and_extra_repairs_fail_closed():
    rows = complete_gate_rows()
    controlled = next(row for row in rows if row["cohort"] == "controlled" and row["variant"] == "reg-ts" and row["evolution"] == "streaming" and row["phase"] == "cold")
    controlled.update(motions=None, bridge_complete=False, pair_hash="different", forks_started=5, repeated_fork_labels=1)
    result = evaluate_gates(rows, complete_stream_report())
    assert result["passed"] is False
    assert result["gates"]["controlled/reg-ts/wait_reduction"] is False
    assert result["gates"]["controlled/reg-ts/no_excess_repairs"] is False
    assert result["gates"]["controlled/reg-ts/streaming/cold"] is False


def test_claimed_smoke_pass_cannot_hide_a_failed_attempt():
    smoke = complete_stream_report()
    smoke["attempts"][2]["outcome"] = "http_error"
    result = evaluate_gates(complete_gate_rows(), smoke)
    assert result["gates"]["stream_json/10_sequential_actual_calls"] is False


@pytest.mark.parametrize("transport", [None, {}, dict(automatic_retries=0),
                                     dict(completed_transport(), blocked_retries=1),
                                     dict(completed_transport(), observed=False)])
def test_claimed_smoke_pass_cannot_hide_unknown_or_blocked_native_replay(transport):
    smoke = complete_stream_report()
    smoke["attempts"][0]["transport"] = transport
    assert evaluate_gates(complete_gate_rows(), smoke)["gates"]["stream_json/10_sequential_actual_calls"] is False


def test_new_output_paths_refuse_repository_or_existing_root(tmp_path):
    assert fresh_output(tmp_path / "fresh") == tmp_path / "fresh"
    with pytest.raises(FileExistsError):
        fresh_output(tmp_path)
    with pytest.raises(ValueError):
        fresh_output(Path(__file__).resolve().parent / "new-report")
    with pytest.raises(ValueError):
        fresh_output(Path("relative-report"))


def test_native_capture_is_separate_and_binds_zero_execution(tmp_path):
    from round2_evolution import sha256
    path = tmp_path / "trace.jsonl"
    write_schema_trace(path)
    packages = tmp_path / "packages"
    patch = tmp_path / "model.patch.yml"
    patch.write_text("# offline fixture\n")
    receipt = dict(schema="pyrualean-round2-native-schema-session-v1", captured=True,
                   variant="reg-ts", packages=str(packages.resolve()), provider_requests=0, executed_tools=0,
                   trace_sha256=sha256(path), release_manifest_sha256="release", node_sha256="node",
                   model_patch_sha256=sha256(patch))
    receipt_path = tmp_path / "schema-session.json"
    receipt_path.write_text(json.dumps(receipt))
    assert len(schema_trace_provenance(path, packages, "reg-ts", False,
               release_sha256="release", node_sha256="node", model_patch=patch)) == 2
    with pytest.raises(ValueError):
        schema_trace_provenance(path, packages, "reg-ts", True)
    with pytest.raises(ValueError):
        schema_trace_provenance(path, packages, "reg-ts", False, node_sha256="other-node")
    receipt["provider_requests"] = 1
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        schema_trace_provenance(path, packages, "reg-ts", False)


def test_fallback_guard_does_not_dispatch_adapter_or_construct_schema():
    from round2_evolution import SCHEMA_GUARD, SCHEMA_SESSION
    guarded_stream = SCHEMA_GUARD.split("ctx.on('llm/stream', request => {", 1)[1]
    assert "request.tools?.find" in guarded_stream
    assert "throw new Error('Schema-only capture stops before provider dispatch')" in guarded_stream
    assert "return next(" not in guarded_stream
    assert "new PtcExecutor" not in SCHEMA_GUARD
    assert "scope.tools.guard" in SCHEMA_GUARD
    assert "scope.tools.restrict({allow: []})" in SCHEMA_GUARD
    assert "new DeepSeekHarness" in SCHEMA_SESSION
    assert "session.getWorkingDirectory()" in SCHEMA_SESSION

