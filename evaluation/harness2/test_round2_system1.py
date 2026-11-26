"""Offline evidence-contract tests; no simulator, model, gateway, or credentials."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location("round2_system1_driver", Path(__file__).with_name("round2_system1.py"))
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def rows(*values):
    return [(value, f"fixture:{index}") for index, value in enumerate(values, 1)]


def state(step, opening):
    return {"step": step, "state": {"robot0_gripper_qpos": [opening / 2, -opening / 2],
                                    "robot0_eef_pos": [0.0, 0.0, 1.0], "robot0_base_pos": [0.0, 0.0, 0.0]}}


def test_native_state_not_model_text_defines_nonattainment():
    initial = DRIVER.physical_state(state(0, 0.04))
    actions, errors = DRIVER.bridge_actions(rows(
        {"event": "tool_begin", "name": "set_gripper", "arguments": {"gripper": -1, "steps": 1}, "monotonic_ns": 800},
        {"event": "tool_end", "name": "set_gripper", "value": state(1, 0.042), "monotonic_ns": 900, "elapsed_s": 0.1},
    ), initial)
    assert not errors
    assert actions[0]["opening_m"] == pytest.approx(0.042)
    assert actions[0]["opening_m"] < DRIVER.OPENING_MIN
    assert actions[0]["eef_drift_m"] == 0
    assert actions[0]["step"] == 1
    assert actions[0]["started_monotonic_ns"] == 800
    assert "model_verdict" not in actions[0]


def test_bridge_unclosed_start_is_a_diagnostic():
    actions, errors = DRIVER.bridge_actions(rows({"event": "tool_begin", "name": "set_gripper"}), {})
    assert not actions
    assert errors == [{"kind": "unclosed_bridge_action", "ref": "fixture:1"}]


@pytest.mark.parametrize("actual", [False, True])
def test_monitor_actual_judgment_and_guard_remain_distinct(actual):
    flag = str(actual).lower()
    root, nested, verdicts, feedback = DRIVER.execution_trace(rows(
        {"event": "tools/execute-start", "callId": "root", "name": "run_code", "nested": False, "sessionId": "main", "at": 10},
        {"event": "tools/execute-start", "callId": "action", "name": "set_gripper", "nested": True,
         "arguments": {"gripper": -1.0, "steps": 1}, "at": 20},
        {"event": "tools/execute-end", "callId": "action", "nested": True, "at": 30},
        {"event": "tools/execute-end", "callId": "root", "nested": False, "at": 40},
        {"event": "tools/result", "callId": "root", "nested": False, "result": {"content": [{"type": "text", "text":
         f"[System 1 Monitor]\nstatus: stopped_early (actual_judgment={flag})\n- step 1 (set_gripper): stop=true actual={flag} reason=observed cause\ndiagnostic: retained diagnostic"}]}},
    ))
    assert root["root"]["session_id"] == "main"
    assert nested[0]["root_call_id"] == "root"
    assert verdicts[0]["actual_judgment"] is actual
    assert verdicts[0]["action_call_id"] == "action"
    assert verdicts[0]["cause"] == "observed cause"
    assert feedback[0]["diagnostics"] == ["retained diagnostic"]


def test_role_identity_does_not_guess_missing_usage_or_cost():
    result = DRIVER.usage_by_role(rows(
        {"type": "request", "id": "main-1", "attribution": {"x-dsh-session-id": "session"}, "images": 2},
        {"type": "result", "id": "main-1", "status": "aborted", "usage": None, "api_equivalent_usd": None},
        {"type": "request", "id": "unknown", "attribution": {}},
    ), {"session"})
    assert result["main"]["catalog_equivalent_usd"] is None
    assert result["main"]["missing_usage"] == 1
    assert result["main"]["actual_charge_usd"] is None
    assert result["unattributed"]["requests"][0]["status"] is None


def test_parse_failure_and_missing_file_are_not_empty_success(tmp_path):
    log = tmp_path / "broken.jsonl"
    log.write_text('{"event":"kept"}\n{"partial":\n', encoding="utf-8")
    evidence = DRIVER.Evidence()
    assert evidence.load(log, lines=True)[0][0] == {"event": "kept"}
    assert evidence.errors[0]["line"] == 2
    assert evidence.digests[str(log)] == DRIVER.sha256_file(log)
    assert evidence.load(tmp_path / "absent.json") == {}
    assert evidence.missing == [str(tmp_path / "absent.json")]
    invalid = tmp_path / "array.json"
    invalid.write_text("[]", encoding="utf-8")
    assert evidence.load(invalid) == {}
    assert evidence.errors[-1]["error"] == "ValueError"


def test_writes_preserve_existing_attempts(tmp_path):
    path = tmp_path / "preregistered.json"
    DRIVER.write_json(path, {"attempt": 1})
    with pytest.raises(FileExistsError):
        DRIVER.write_json(path, {"attempt": 2})
    assert json.loads(path.read_text()) == {"attempt": 1}


def test_authorization_precedes_mkdir_and_dispatch(tmp_path, monkeypatch):
    called = []

    def deny(path, **kwargs):
        called.append((path, kwargs))
        assert not kwargs["out"].exists()
        raise ValueError("Phase A has not passed")

    def forbidden_dispatch(*args, **kwargs):
        pytest.fail("Unauthorized subprocess dispatch")

    monkeypatch.setitem(sys.modules, "round2_gate", SimpleNamespace(require_stage_b=deny))
    monkeypatch.setattr(DRIVER.subprocess, "run", forbidden_dispatch)
    args = SimpleNamespace(out=tmp_path / "fresh", authorization=tmp_path / "authorization.json",
                           packages=tmp_path / "packages", gateway_ready=tmp_path / "ready.json",
                           node=tmp_path / "node", model_patch=tmp_path / "model.patch.yml")
    with pytest.raises(ValueError, match="Phase A"):
        DRIVER.run(args)
    assert len(called) == 1
    assert not args.out.exists()


@pytest.mark.parametrize("admission_only,candidate_wait,stereo", [
    (False, None, False), (True, None, False), (True, 0, False), (True, 6000, False), (True, 15000, False),
    (True, None, True), (True, 0, True),
])
def test_selected_cohort_is_fully_preregistered_and_each_failure_retained(
        tmp_path, monkeypatch, admission_only, candidate_wait, stereo):
    out = tmp_path / "independent"
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"ledger": str(tmp_path / "requests.jsonl")}), encoding="utf-8")
    model_patch = tmp_path / "model.patch.yml"
    model_patch.write_text("[]\n", encoding="utf-8")
    authorized = []
    launches = []
    cases = ("admission",) if admission_only else DRIVER.CASES
    expected = [(variant, case) for variant in DRIVER.VARIANTS for case in cases]
    effective_wait = 2000 if candidate_wait is None else candidate_wait
    monkeypatch.setenv("DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS", "14999")
    monkeypatch.setenv("DSH_PTC_SYSTEM1_STEREO_OBSERVATION", "1")

    def authorize(path, **kwargs):
        assert not out.exists()
        authorized.append(path)
        return {"schema": "pyrualean-round2-stage-b-v1"}

    def launch(command, **kwargs):
        assert len(authorized) == 1
        manifest = json.loads((out / "preregistered.json").read_text())
        assert [(item["variant"], item["case"]) for item in manifest["attempts"]] == expected
        for item in manifest["attempts"]:
            if item["case"] == "admission":
                assert item["candidate_wait_ms"] == effective_wait
            else:
                assert "candidate_wait_ms" not in item
            if stereo:
                assert item["case"] == "admission"
                assert item["stereo_observation"] is True
                assert item["snapshot_cameras"] == ["agentview", "wrist", "agentview_right"]
            else:
                assert "stereo_observation" not in item and "snapshot_cameras" not in item
        assert manifest["cases"] == list(cases)
        assert manifest["automatic_retries"] == 0
        assert manifest["budget_s"] == 180
        assert manifest["max_env_steps"] == 1200
        assert manifest["max_main_turns"] == manifest["max_executions"] == 40
        assert manifest["no_vla"] is True
        assert manifest["stage_c_authorized"] is False
        spec = manifest["attempts"][len(launches)]
        assert spec["prompt"] == DRIVER.case_prompt(spec["case"])
        assert command[command.index("--extra-prompt") + 1] == spec["prompt"]
        assert command[command.index("--monitor") + 1] == spec["monitor"]
        if spec["monitor"] == "admission":
            assert command[command.index("--candidate-wait-ms") + 1] == str(effective_wait)
        else:
            assert "--candidate-wait-ms" not in command
        assert command.count("--stereo-observation") == int(stereo)
        assert json.loads((out / spec["directory"] / "launch.json").read_text())["argv"] == command
        assert command[command.index("--budget-s") + 1] == "180"
        assert command[command.index("--max-env-steps") + 1] == "1200"
        assert command[command.index("--evolution") + 1] == "none"
        assert kwargs["check"] is False
        launches.append(command)
        return SimpleNamespace(returncode=7)

    monkeypatch.setitem(sys.modules, "round2_gate", SimpleNamespace(require_stage_b=authorize))
    monkeypatch.setattr(DRIVER.subprocess, "run", launch)
    argv = ["run", "--authorization", str(tmp_path / "authorization.json"),
            "--bridge-token-file", str(tmp_path / "unused-capability"), "--gateway-ready", str(ready),
            "--packages", str(tmp_path / "packages"), "--node", str(tmp_path / "node"),
            "--model-patch", str(model_patch), "--out", str(out), "--simulator-url", "http://127.0.0.1:1"]
    if admission_only:
        argv.append("--admission-only")
    if candidate_wait is not None:
        argv.extend(["--candidate-wait-ms", str(candidate_wait)])
    if stereo:
        argv.append("--stereo-observation")
    assert DRIVER.main(argv) == 1
    assert len(launches) == len(expected)
    journal = [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]
    assert [item["event"] for item in journal] == ["start", "end"] * len(expected)
    assert [item["exit_code"] for item in journal if item["event"] == "end"] == [7] * len(expected)
    summary = json.loads((out / "summary.json").read_text())
    assert [(item["variant"], item["case"]) for item in summary["attempts"]] == expected
    assert summary["all_observed_gates_pass"] is False
    assert summary["stage_c_authorized"] is False
    for attempt in summary["attempts"]:
        assert attempt["admission"]["preregistered_candidate_wait_ms"] == (
            effective_wait if attempt["case"] == "admission" else None)
        assert attempt["admission"]["candidate_wait_ms"] is None
        assert attempt["admission"]["candidate_waits"] is None


def test_admission_only_cannot_select_one_language(tmp_path, monkeypatch):
    monkeypatch.setattr(DRIVER, "run", lambda args: pytest.fail("Invalid pair reached authorization or launch"))
    argv = ["run", "--admission-only", "--variant", "reg-ts", "--simulator-url", "http://127.0.0.1:1"]
    for name in ("authorization", "bridge-token-file", "gateway-ready", "packages", "node", "model-patch", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        DRIVER.main(argv)
    assert error.value.code == 2


@pytest.mark.parametrize("options", [
    ["--admission-only", "--candidate-wait-ms", value]
    for value in ("-1", "15001", "2.5", "nan", "inf", "false", "")
] + [
    ["--candidate-wait-ms", "6000"],
    ["--admission-only", "--variant", "reg-ts", "--candidate-wait-ms", "6000"],
    ["--admission-only", "--variant", "reg-py-json", "--candidate-wait-ms", "0"],
])
def test_invalid_candidate_wait_configuration_never_dispatches(tmp_path, monkeypatch, options):
    monkeypatch.setattr(DRIVER, "run", lambda args: pytest.fail("Invalid timing condition reached authorization or launch"))
    argv = ["run", "--simulator-url", "http://127.0.0.1:1", *options]
    for name in ("authorization", "bridge-token-file", "gateway-ready", "packages", "node", "model-patch", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        DRIVER.main(argv)
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("options", [
    ["--stereo-observation"],
    ["--admission-only", "--stereo-observation", "false"],
    ["--admission-only", "--stereo-observation", "--variant", "reg-ts"],
    ["--admission-only", "--stereo-observation", "--variant", "reg-py-json"],
    ["--admission-only", "--stereo-observation", "--variant", "reg-ts", "--variant", "reg-py-json"],
])
def test_invalid_stereo_configuration_never_dispatches(tmp_path, monkeypatch, options):
    monkeypatch.setattr(DRIVER, "run", lambda args: pytest.fail("Invalid stereo pair reached authorization or launch"))
    argv = ["run", "--simulator-url", "http://127.0.0.1:1", *options]
    for name in ("authorization", "bridge-token-file", "gateway-ready", "packages", "node", "model-patch", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        DRIVER.main(argv)
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("stereo,admission_only,variant", [
    (value, True, None) for value in (None, 0, 1, "true", "false", [], {})
] + [
    (True, False, None), (True, True, ["reg-ts"]), (True, True, ["reg-py-json"]),
    (True, True, ["reg-ts", "reg-py-json"]),
])
def test_programmatic_stereo_misuse_precedes_authorization_and_filesystem(
        tmp_path, monkeypatch, stereo, admission_only, variant):
    def forbidden_authorization(*args, **kwargs):
        pytest.fail("Invalid stereo pair reached authorization")

    monkeypatch.setitem(sys.modules, "round2_gate", SimpleNamespace(require_stage_b=forbidden_authorization))
    args = SimpleNamespace(stereo_observation=stereo, admission_only=admission_only,
                           variant=variant, out=tmp_path / "out")
    with pytest.raises(ValueError, match="stereo"):
        DRIVER.run(args)
    assert not args.out.exists()


def test_missing_physical_evidence_cannot_pass_monitor_accuracy(tmp_path):
    spec = {"directory": "normal", "episode": "fresh-normal", "case": "normal", "variant": "reg-ts"}
    report = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])
    assert report["gates"]["physical_case_observed"]["status"] == "unobserved"
    assert report["gates"]["monitor_accuracy"]["status"] == "unobserved"
    assert report["gates"]["complete_context_inheritance"]["status"] == "unobserved"
    assert report["monitor"]["actual_verdicts"] == []


def test_dispatch_start_is_not_completed_candidate_execution(tmp_path):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    code = 'await tools.set_gripper({"gripper":1,"steps":80});'
    events = [
        {"type": DRIVER.PREFIX + "prewrite-end", "time": 10, "data": {"runId": "prefetch", "candidate": {"candidateCode": code}}},
        {"type": DRIVER.PREFIX + "admission", "time": 20, "data": {"runId": "prefetch", "verdict": {"actualJudgment": True, "admit": True}}},
        {"type": DRIVER.PREFIX + "execution-start", "time": 30, "data": {"runId": "prefetch", "callId": "prefetch", "precedingCallId": "prior", "arguments": json.dumps({"code": code})}},
    ]
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": events}})
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission", "variant": "reg-ts"}
    report = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])
    dispatch = report["admission"]["dispatches"][0]
    assert dispatch["dispatch_started"] is True
    assert dispatch["actual_model_admit"] is True
    assert dispatch["execution_end_observed"] is False
    assert dispatch["completed_without_tool_error"] is False
    assert dispatch["independent_action_count"] == 0
    assert report["gates"]["live_candidate_execution"]["status"] != "pass"


def test_only_informative_denial_allows_main_inbox_notice(tmp_path):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    events = []
    for run, choice in (("threshold", "admit_safe"), ("mismatch", "visual_state_mismatch")):
        verdict = {"actualJudgment": True, "admit": False, "rawDecision": {"answers": [
            {"name": "admit_candidate", "type": "predicate", "probability": 0.45},
            {"name": "admission_outcome", "type": "choice", "choice": choice},
        ]}}
        events.append({"type": DRIVER.PREFIX + "admission", "data": {"runId": run, "verdict": verdict}})
        events.append({"type": "user/message", "data": {
            "source": {"kind": "system1-admission", "runId": run},
            "content": [{"type": "text", "text": choice}],
        }})
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": events}})
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission", "variant": "reg-ts"}
    report = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])
    gate = report["gates"]["no_host_skip_inbox_noise"]
    assert gate["status"] == "fail"
    assert [n["run_id"] for n in gate["unexpected_notices"]] == ["threshold"]


def test_aggregate_never_hides_unobserved_or_failed_gate():
    assert DRIVER.all_gate([DRIVER.gate("pass", "observed"), DRIVER.gate("unobserved", "missing")], "all")["status"] == "unobserved"
    assert DRIVER.all_gate([DRIVER.gate("unobserved", "missing"), DRIVER.gate("fail", "violation")], "all")["status"] == "fail"
    assert DRIVER.all_gate([], "all")["status"] == "unobserved"


def test_prompts_allow_only_bounded_gripper_actions_and_no_empty_justification():
    for case in DRIVER.CASES:
        prompt = DRIVER.case_prompt(case)
        assert "Do not reach, grasp objects, navigate" in prompt
        assert "never emit an empty justification" in prompt.lower()
        assert "Do not manufacture admission candidates or judgments" in prompt
    assert "steps=1" in DRIVER.case_prompt("nonattainment")
    assert "steps=80" in DRIVER.case_prompt("admission")


@pytest.mark.parametrize("predecessor,prewrite_start,prewrite_end,expected", [
    ("prior-b", 36, 45, "fail"),
    ("prior-b", 36, 58, "pass"),
    ("prior-b", "1970-01-01T00:00:00.036Z", "1970-01-01T00:00:00.058Z", "pass"),
    ("prior-a", 9, 28, "unobserved"),
])
def test_overlap_belongs_to_completed_candidate_and_predecessor(
        tmp_path, predecessor, prewrite_start, prewrite_end, expected):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    code = 'await tools.set_gripper({"gripper":-1,"steps":80});'
    events = [
        {"type": DRIVER.PREFIX + "prewrite-start", "time": 9,
         "data": {"runId": "skipped-a", "precedingCallId": "prior-a"}},
        {"type": DRIVER.PREFIX + "prewrite-end", "time": 28,
         "data": {"runId": "skipped-a", "reason": "No candidate"}},
        {"type": DRIVER.PREFIX + "prewrite-start", "time": prewrite_start,
         "data": {"runId": "executed-b", "precedingCallId": predecessor}},
        {"type": DRIVER.PREFIX + "prewrite-end", "time": prewrite_end,
         "data": {"runId": "executed-b", "candidate": {"candidateCode": code}}},
        {"type": DRIVER.PREFIX + "admission", "time": 70,
         "data": {"runId": "executed-b", "verdict": {"actualJudgment": True, "admit": True},
                  "observation": {"state": {"step": 2}, "program": 2, "sequence": 2}}},
        {"type": DRIVER.PREFIX + "execution-start", "time": 80,
         "data": {"runId": "executed-b", "callId": "executed-b", "precedingCallId": "prior-b",
                  "arguments": json.dumps({"code": code})}},
        {"type": DRIVER.PREFIX + "execution-end", "time": 110,
         "data": {"runId": "executed-b", "callId": "executed-b", "results": [{"isError": False}]}},
    ]
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": events}})
    DRIVER.write_json(root / "initial.json", {"initial": state(0, 0.04)})
    trace, bridge = [], []
    for step, (call_id, command, opening, start) in enumerate([
        ("prior-a", -1, 0.08, 10),
        ("prior-b", 1, 0.002, 40),
        ("executed-b", -1, 0.08, 80),
    ], 1):
        arguments = {"gripper": command, "steps": 80}
        trace.extend([
            {"event": "tools/execute-start", "callId": call_id, "name": "run_code", "nested": False,
             "sessionId": "main", "arguments": {"code": code if call_id == "executed-b" else "prior code"}, "at": start},
            {"event": "tools/execute-start", "callId": f"action-{step}", "name": "set_gripper", "nested": True,
             "arguments": arguments, "at": start + 10},
            {"event": "tools/execute-end", "callId": f"action-{step}", "nested": True, "at": start + 20},
            {"event": "tools/execute-end", "callId": call_id, "nested": False, "at": start + 30},
        ])
        bridge.extend([
            {"event": "tool_begin", "name": "set_gripper", "arguments": arguments, "monotonic_ns": start * 1000},
            {"event": "tool_end", "name": "set_gripper", "value": state(step, opening), "monotonic_ns": (start + 10) * 1000},
        ])
    (root / "trace.jsonl").write_text("".join(json.dumps(value) + "\n" for value in trace), encoding="utf-8")
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission", "variant": "reg-ts"}
    report = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), rows(*bridge), [])
    assert report["gates"]["live_candidate_execution"]["status"] == "pass"
    assert report["admission"]["prewrites"][0]["overlap_ms"] == 8
    assert report["gates"]["physical_prewrite_overlap"]["status"] == expected
    accepted = report["gates"]["physical_prewrite_overlap"]["run_ids"]
    assert accepted == (["executed-b"] if expected == "pass" else [])
    dispatch = report["admission"]["dispatches"][0]
    assert dispatch["preceding_call_id"] == "prior-b"
    assert dispatch["fresh_post_state_match"] is True
    assert dispatch["independent_action_count"] == 1
    if predecessor != "prior-b":
        assert dispatch["prewrite_overlap_ms"] is None
        assert dispatch["prewrite_overlap_refs"] == []


def context_proof_fixture():
    prefix = [{"role": role, "sha256": str(index) * 64, "images": []}
              for index, role in enumerate(("system", "user", "assistant"), 1)]
    history = [{"run_id": f"history-{index}", "step_index": index, "entry_sha256": str(index + 3) * 64,
                "item": {"role": "user", "sha256": str(index + 5) * 64,
                         "images": [{"mimeType": "image/png", "sha256": "a" * 64}]}}
               for index in (1, 2)]
    current = {"role": "user", "sha256": "b" * 64,
               "images": [{"mimeType": "image/png", "sha256": "c" * 64}]}
    expected = [*prefix, *(item["item"] for item in history), current]
    source = {"schema": "pyrualean-context-source-v1", "event": "source", "episode": "episode",
              "inference_id": "judge", "run_id": "run", "purpose": "system1-monitor", "session_id": "main",
              "baseline_present": True, "baseline_match": True, "history_verified": True,
              "baseline_input_sha256": "0" * 64, "history_window": 3,
              "prefix": {"items": prefix}, "expected_history": history, "expected_items": expected,
              "expected_input_sha256": "d" * 64,
              "current": {"item": current, "program": 1, "sequence": 3},
              "pending_calls": [{"call_id": "call", "name": "run_code", "execution_match": True,
                                 "arguments_sha256": "e" * 64, "arguments_json_sha256": "f" * 64}]}
    wire = {"type": "request", "id": "wire-request", "attribution": {"x-pyrua-request-id": "judge",
            "x-pyrua-role": "system1-monitor", "x-dsh-session-id": "main"},
            "wire_context": {"schema": "pyrualean-context-wire-v1", "items": json.loads(json.dumps(expected)),
                             "input_sha256": "d" * 64}}
    plugin = {"inference-start": [{"inferenceId": "judge", "runId": "run", "purpose": "system1-monitor", "ref": "start"}],
              "inference-end": [{"inferenceId": "judge", "context": {"prefixWireItems": 3}}]}
    return source, wire, plugin


def test_complete_source_and_wire_context_can_pass():
    source, wire, plugin = context_proof_fixture()
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"})
    assert proof["status"] == "pass"
    assert proof["inferences"][0]["history_ids"][1]["run_id"] == "history-2"
    assert proof["inferences"][0]["pending_calls"][0]["arguments_sha256"] == "e" * 64


@pytest.mark.parametrize("change", ["prefix", "pending", "history_order", "current_image", "session", "full_digest", "baseline"])
def test_altered_context_evidence_fails(change):
    source, wire, plugin = context_proof_fixture()
    items = wire["wire_context"]["items"]
    if change == "prefix":
        items[0]["sha256"] = "0" * 64
    elif change == "pending":
        source["pending_calls"][0]["execution_match"] = False
    elif change == "history_order":
        items[3], items[4] = items[4], items[3]
    elif change == "current_image":
        items[-1]["images"][0]["sha256"] = "0" * 64
    elif change == "session":
        wire["attribution"]["x-dsh-session-id"] = "other"
    elif change == "full_digest":
        wire["wire_context"]["input_sha256"] = "0" * 64
    else:
        source["baseline_match"] = False
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"})
    assert proof["status"] == "fail"


def test_context_missing_sources_and_unproved_history_trim_stay_unobserved():
    source, wire, plugin = context_proof_fixture()
    assert DRIVER.audit_context([], plugin, rows(wire), "episode", {"system1-monitor"})["status"] == "unobserved"
    wire["wire_context"]["items"].pop(3)
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"})
    assert proof["status"] == "unobserved"
    assert "history budget truncation" in proof["inferences"][0]["unobserved"][0]


def test_context_requires_each_role_and_unique_inference_join():
    source, wire, plugin = context_proof_fixture()
    assert DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor", "system1-admission"})["status"] == "unobserved"
    assert DRIVER.audit_context(rows(source, source), plugin, rows(wire), "episode", {"system1-monitor"})["status"] == "fail"


def test_context_missing_wire_digest_never_passes_on_item_counts():
    source, wire, plugin = context_proof_fixture()
    source.pop("expected_input_sha256")
    wire["wire_context"].pop("input_sha256")
    assert DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"})["status"] == "unobserved"


@pytest.mark.parametrize("orphan_kind", ["start", "end", "source", "request"])
def test_valid_context_cannot_hide_an_orphan_inference(orphan_kind):
    source, wire, plugin = context_proof_fixture()
    sources, requests = [source], [wire]
    if orphan_kind in {"start", "end"}:
        plugin[f"inference-{orphan_kind}"].append({"inferenceId": "orphan", "runId": "orphan-run",
                                                  "purpose": "system1-monitor", "ref": "orphan-event"})
    elif orphan_kind == "source":
        sources.append({**source, "inference_id": "orphan", "run_id": "orphan-run"})
    else:
        requests.append({**wire, "id": "orphan-request", "attribution": {
            **wire["attribution"], "x-pyrua-request-id": "orphan"}})
    proof = DRIVER.audit_context(rows(*sources), plugin, rows(*requests), "episode", {"system1-monitor"})
    outcomes = {item["inference_id"]: item for item in proof["inferences"]}
    assert outcomes["judge"]["status"] == "pass"
    assert outcomes["orphan"]["status"] == "unobserved"
    assert sum(outcomes["orphan"]["coverage"].values()) == 1
    assert len(outcomes["orphan"]["unobserved"]) == 3
    assert proof["status"] == "unobserved"


@pytest.mark.parametrize("duplicate_kind", ["start", "end", "source", "request"])
def test_duplicate_context_counterparts_never_pass(duplicate_kind):
    source, wire, plugin = context_proof_fixture()
    sources, requests = [source], [wire]
    if duplicate_kind in {"start", "end"}:
        plugin[f"inference-{duplicate_kind}"].append(dict(plugin[f"inference-{duplicate_kind}"][0]))
    elif duplicate_kind == "source":
        sources.append(source)
    else:
        requests.append(wire)
    proof = DRIVER.audit_context(rows(*sources), plugin, rows(*requests), "episode", {"system1-monitor"})
    assert proof["status"] == "fail"
    assert any("duplicate" in problem for problem in proof["inferences"][0]["failures"])


def executor_program_fixture(arguments_form="dict"):
    source, wire, plugin = context_proof_fixture()
    source.update(agent_id="agent", at=50, monotonic_ns="50000000", pending_calls=[])
    args = {"code": "EXACT_CODE_NOT_PERSISTED", "description": "EXACT_DESCRIPTION_NOT_PERSISTED"}
    arguments = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    if arguments_form == "string":
        arguments = json.dumps(args, ensure_ascii=False, indent=2)
    call_id, run_id = "admitted-without-id-prefix", "author-run"
    program = {"origin": "system1-admission", "source": "active tools/execute + session/event", "run_id": run_id,
               "call_id": call_id, "name": "run_code", "active_root_count": 1, "started_at_ms": 40,
               "started_monotonic_ns": "40000001", "arguments_sha256": hashlib.sha256(arguments.encode()).hexdigest(),
               "arguments_json_sha256": hashlib.sha256(json.dumps(args, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "code_sha256": hashlib.sha256(args["code"].encode()).hexdigest()}
    source["executor_program"] = program
    plugin.update({
        "prewrite-end": [{"runId": run_id, "candidate": {"candidateCode": args["code"], "description": args["description"]}, "time_ms": 10, "ref": "author"}],
        "admission": [{"runId": run_id, "verdict": {"actualJudgment": True, "admit": True}, "time_ms": 20, "ref": "admit"}],
        "execution-start": [{"runId": run_id, "callId": call_id, "precedingCallId": "prior", "name": "run_code", "arguments": arguments, "time_ms": 30, "ref": "dispatch"}],
    })
    native = rows({"event": "tools/execute-start", "callId": call_id, "agentId": "agent", "sessionId": "main",
                   "nested": False, "name": "run_code", "arguments": args if arguments_form == "dict" else arguments,
                   "at": 40, "monotonicNs": "40000000"},
                  {"event": "tools/execute-end", "callId": call_id, "agentId": "agent", "sessionId": "main",
                   "nested": False, "name": "run_code", "at": 60, "monotonicNs": "60000000"})
    return source, wire, plugin, native


@pytest.mark.parametrize("arguments_form", ["dict", "string"])
def test_executor_program_requires_exact_active_native_candidate_without_assistant_turn(arguments_form):
    source, wire, plugin, native = executor_program_fixture(arguments_form)
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] == "pass"
    inference = proof["inferences"][0]
    assert inference["pending_calls"] == []
    assert inference["pending_evidence"] == "executor_program"
    assert inference["executor_program"]["execution_join_verified"] is True
    assert inference["executor_program"]["refs"] == ["fixture:1", "author", "admit", "dispatch", "fixture:2"]
    assert inference["executor_program"]["code_sha256"] == source["executor_program"]["code_sha256"]
    assert "NOT_PERSISTED" not in json.dumps(proof)
    assert "arguments" not in inference["executor_program"]
    assert "candidate" not in inference["executor_program"]


@pytest.mark.parametrize("relation", ["native", "prewrite-end", "admission", "execution-start"])
@pytest.mark.parametrize("count", [0, 2])
def test_executor_program_never_guesses_missing_or_ambiguous_ancestry(relation, count):
    source, wire, plugin, native = executor_program_fixture()
    if relation == "native":
        native = native[:1] * count + native[1:]
    else:
        plugin[relation] *= count
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] != "pass"
    assert "current committed pending call absent" in proof["inferences"][0]["failures"]


@pytest.mark.parametrize("target,key,value", [
    ("native", "callId", "wrong-root"), ("native", "name", "not_run_code"),
    ("native", "agentId", "wrong-agent"), ("native", "sessionId", "wrong-session"),
    ("native", "nested", True), ("native", "arguments", {}),
    ("native", "arguments", {"code": "CHANGED_CODE_NOT_PERSISTED", "description": "EXACT_DESCRIPTION_NOT_PERSISTED"}),
    ("native", "arguments", {"code": "EXACT_CODE_NOT_PERSISTED", "description": "CHANGED_DESCRIPTION_NOT_PERSISTED"}),
    ("native", "monotonicNs", None), ("native", "monotonicNs", "55000000"),
    ("native_end", "monotonicNs", "49000000"), ("native_end", "monotonicNs", "50000000"),
    ("native_end", "monotonicNs", None),
    ("program", "origin", "main"), ("program", "source", "product snapshot"),
    ("program", "call_id", "wrong-root"), ("program", "run_id", "wrong-author"),
    ("program", "name", "wrong-tool"), ("program", "active_root_count", 2),
    ("program", "arguments_sha256", "0" * 64), ("program", "arguments_json_sha256", "0" * 64),
    ("program", "code_sha256", "0" * 64), ("program", "code_sha256", None),
    ("program", "started_monotonic_ns", "51000000"), ("program", "started_at_ms", 51),
    ("program", "started_monotonic_ns", None), ("source", "monotonic_ns", None),
    ("source", "agent_id", None), ("source", "at", None),
    ("dispatch", "name", "wrong-tool"), ("dispatch", "callId", "wrong-root"),
    ("dispatch", "runId", "wrong-author"), ("dispatch", "arguments", "{}"),
    ("dispatch", "time_ms", 41), ("admission", "time_ms", 31),
    ("admission", "verdict", {"actualJudgment": False, "admit": True}),
    ("admission", "verdict", {"actualJudgment": True, "admit": False}),
    ("author", "time_ms", 21), ("author", "candidate", None),
    ("candidate", "candidateCode", "CHANGED_CODE_NOT_PERSISTED"),
    ("candidate", "description", "CHANGED_DESCRIPTION_NOT_PERSISTED"),
])
def test_executor_program_refuses_wrong_stale_or_unattested_root(target, key, value):
    source, wire, plugin, native = executor_program_fixture()
    targets = {"source": source, "program": source["executor_program"], "native": native[0][0], "native_end": native[1][0],
               "dispatch": plugin["execution-start"][0], "admission": plugin["admission"][0],
               "author": plugin["prewrite-end"][0], "candidate": plugin["prewrite-end"][0]["candidate"]}
    targets[target][key] = value
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] != "pass"
    assert "NOT_PERSISTED" not in json.dumps(proof)


def test_executor_program_refuses_second_active_root_and_duplicate_end():
    source, wire, plugin, native = executor_program_fixture()
    second = {**native[0][0], "callId": "another-root", "monotonicNs": "45000000"}
    for additions in [rows(second), [native[1]]]:
        proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native + additions)
        assert proof["status"] != "pass"


def test_executor_program_cannot_be_proved_by_an_unclosed_native_root():
    source, wire, plugin, native = executor_program_fixture()
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native[:1])
    inference = proof["inferences"][0]
    assert proof["status"] != "pass"
    assert inference["executor_program"]["execution_join_verified"] is False
    assert "executor program native lifetime end absent" in inference["unobserved"]


def test_executor_program_exact_string_bytes_cannot_be_replaced_by_json_equality():
    source, wire, plugin, native = executor_program_fixture("string")
    plugin["execution-start"][0]["arguments"] = json.dumps(json.loads(native[0][0]["arguments"]), separators=(",", ":"))
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] == "fail"
    assert "executor program exact native/dispatch arguments or code differ" in proof["inferences"][0]["failures"]


@pytest.mark.parametrize("change", ["prefix", "history", "current", "image", "wire", "missing-wire", "baseline", "pending"])
def test_executor_program_cannot_excuse_changed_wire_or_normal_pending_gate(change):
    source, wire, plugin, native = executor_program_fixture()
    if change == "prefix":
        wire["wire_context"]["items"][0]["sha256"] = "0" * 64
    elif change == "history":
        wire["wire_context"]["items"][3:5] = reversed(wire["wire_context"]["items"][3:5])
    elif change == "current":
        wire["wire_context"]["items"][-1]["sha256"] = "0" * 64
    elif change == "image":
        wire["wire_context"]["items"][-1]["images"] = []
    elif change == "wire":
        wire["wire_context"]["input_sha256"] = "0" * 64
    elif change == "missing-wire":
        del wire["wire_context"]["input_sha256"]
    elif change == "baseline":
        source["baseline_match"] = False
    else:
        source["pending_calls"] = [{"call_id": "normal-pending", "name": "run_code", "arguments_sha256": "e" * 64,
                                    "arguments_json_sha256": "f" * 64, "execution_match": False}]
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] != "pass"


def test_executor_program_absence_does_not_retroactively_credit_old_missing_pending_traces():
    source, wire, plugin, native = executor_program_fixture()
    # Even complete admission/native ancestry cannot invent evidence absent on the old wire.
    del source["executor_program"]
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] == "fail"
    assert proof["inferences"][0]["failures"] == ["current committed pending call absent"]
    source, wire, plugin, _ = executor_program_fixture()
    # An old audit caller without native trace data must not trust observer metadata alone.
    assert DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"})["status"] != "pass"


@pytest.mark.parametrize("value,expected", [
    (0, 0), (12.5, 12.5), ("1970-01-01T00:00:00Z", 0),
    ("1970-01-01T01:00:01.250+01:00", 1250),
    (None, None), (False, None), ("not a timestamp", None),
    ("1970-01-01T00:00:00", None), (float("nan"), None), (float("inf"), None),
])
def test_native_event_time_requires_observed_numeric_or_zoned_timestamp(value, expected):
    events = DRIVER.plugin_events(rows({"type": DRIVER.PREFIX + "candidate-wait", "time": value}))
    assert events["candidate-wait"][0]["time_ms"] == expected


@pytest.mark.parametrize("outcome", ["candidate", "no-candidate", "timeout", "aborted", "error"])
def test_candidate_wait_zero_counters_and_public_outcome_are_exact_run_evidence(tmp_path, outcome):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    events = [
        {"type": DRIVER.PREFIX + "prewrite-start", "time": "1970-01-01T00:00:00Z",
         "data": {"runId": "author", "precedingCallId": "prior"}},
        {"type": DRIVER.PREFIX + "prewrite-start", "time": "1970-01-01T00:00:01Z",
         "data": {"runId": "author-prefix", "precedingCallId": "other-prior"}},
        {"type": DRIVER.PREFIX + "candidate-wait", "time": "1970-01-01T00:00:00Z",
         "data": {"runId": "author", "maximumMs": 0, "initialMs": 0, "waitedMs": 0,
                  "visibleChars": 0, "extended": False, "outcome": outcome,
                  "reasoning": "private sentinel must not be copied", "content": "not telemetry"}},
        {"type": DRIVER.PREFIX + "prewrite-end", "time": "1970-01-01T00:00:00Z",
         "data": {"runId": "author"}},
    ]
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": events}})
    DRIVER.write_json(root / "episode.json", {"candidate_wait_ms": 0})
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission",
            "variant": "reg-ts", "candidate_wait_ms": 0}
    report = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])
    admission = report["admission"]
    assert admission["candidate_wait_ms"] == admission["preregistered_candidate_wait_ms"] == 0
    wait = admission["candidate_waits"][0]
    assert wait == {"run_id": "author", "maximumMs": 0, "initialMs": 0, "waitedMs": 0,
                    "visibleChars": 0, "extended": False, "outcome": outcome, "time_ms": 0,
                    "ref": f"{root / 'control' / 'host-result.json'}#/run_result/events/2"}
    observed, missing = admission["prewrites"]
    assert observed["candidate_wait"] == wait
    assert observed["start_ms"] == observed["end_ms"] == 0
    assert missing["candidate_wait"] is None
    assert missing["start_ms"] == 1000
    assert missing["end_ms"] is None
    assert "private sentinel" not in json.dumps(report)
    assert "not telemetry" not in json.dumps(report)
    assert report["gates"]["live_candidate_execution"]["status"] != "pass"


@pytest.mark.parametrize("wait_ids", [[], ["different-author"], ["author", "author"], [None], [""]])
def test_candidate_wait_absent_or_ambiguous_join_stays_unknown(tmp_path, wait_ids):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    events = [{"type": DRIVER.PREFIX + "prewrite-start", "data": {"runId": "author"}}]
    events.extend({"type": DRIVER.PREFIX + "candidate-wait", "time": 0,
                   "data": {"runId": run_id, "maximumMs": 0, "initialMs": 0, "waitedMs": 0,
                            "visibleChars": 0, "extended": False, "outcome": "no-candidate"}}
                  for run_id in wait_ids)
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": events}})
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission", "variant": "reg-ts"}
    admission = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])["admission"]
    assert admission["candidate_wait_ms"] is None
    assert admission["preregistered_candidate_wait_ms"] is None
    assert admission["prewrites"][0]["candidate_wait"] is None
    assert admission["prewrites"][0]["start_ms"] is None
    assert admission["prewrites"][0]["end_ms"] is None
    if not wait_ids:
        assert admission["candidate_waits"] is None
    else:
        assert len(admission["candidate_waits"]) == len(wait_ids)


@pytest.mark.parametrize("invalid", [None, False, -1, "0", {}, []])
def test_candidate_wait_invalid_counters_are_unknown_not_coerced(tmp_path, invalid):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    event = {"type": DRIVER.PREFIX + "candidate-wait", "data": {
        "runId": "author", **{key: invalid for key in ("maximumMs", "initialMs", "waitedMs", "visibleChars")},
        "extended": "false", "outcome": "free text must not be copied"}}
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": [event]}})
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission", "variant": "reg-ts"}
    wait = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])["admission"]["candidate_waits"][0]
    assert all(wait[key] is None for key in ("maximumMs", "initialMs", "waitedMs", "visibleChars", "extended", "outcome", "time_ms"))


@pytest.mark.parametrize("run_id,end_ids,expected_end,expected_overlap", [
    ("author", ["author"], 30, 10),
    ("author", [], None, None),
    ("author", ["other-author"], None, None),
    ("author", ["author", "author"], None, None),
    (None, [None], None, None),
    ("", [""], None, None),
    (0, [0], None, None),
])
def test_prewrite_end_requires_one_exact_nonempty_run_id(
        tmp_path, run_id, end_ids, expected_end, expected_overlap):
    root = tmp_path / "admission" / "episode"
    (root / "control").mkdir(parents=True)
    identity = {} if run_id is None else {"runId": run_id}
    events = [{"type": DRIVER.PREFIX + "prewrite-start", "time": 0,
               "data": {**identity, "precedingCallId": "prior"}}]
    events.extend({"type": DRIVER.PREFIX + "prewrite-end", "time": 30 + index,
                   "data": {**({} if end_id is None else {"runId": end_id}),
                            "reason": "author completed", "latencyMs": 30 + index}}
                  for index, end_id in enumerate(end_ids))
    DRIVER.write_json(root / "control" / "host-result.json", {"run_result": {"events": events}})
    trace = [
        {"event": "tools/execute-start", "callId": "prior", "name": "run_code", "nested": False,
         "sessionId": "main", "arguments": {"code": "prior code"}, "at": 0},
        {"event": "tools/execute-start", "callId": "motion", "name": "set_gripper", "nested": True,
         "arguments": {"gripper": -1, "steps": 80}, "at": 10},
        {"event": "tools/execute-end", "callId": "motion", "nested": True, "at": 20},
        {"event": "tools/execute-end", "callId": "prior", "nested": False, "at": 40},
    ]
    (root / "trace.jsonl").write_text("".join(json.dumps(value) + "\n" for value in trace), encoding="utf-8")
    spec = {"directory": "admission", "episode": "fresh-admission", "case": "admission", "variant": "reg-ts"}
    report = DRIVER.audit_attempt(spec, tmp_path, DRIVER.Evidence(), [], [])
    assert len(report["executor_clock"]["actions"]) == 1
    prewrite = report["admission"]["prewrites"][0]
    assert prewrite["start_ms"] == 0
    assert prewrite["end_ms"] == expected_end
    assert prewrite["overlap_ms"] == expected_overlap
    if expected_end is None:
        assert prewrite["reason"] is None
        assert prewrite["latency_ms"] is None
        assert prewrite["refs"][1] is None


@pytest.mark.parametrize("key,value", [("agentId", "other"), ("sessionId", "other"), ("name", "other")])
def test_executor_program_native_end_identity_cannot_be_ignored(key, value):
    source, wire, plugin, native = executor_program_fixture()
    native[1][0][key] = value
    proof = DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)
    assert proof["status"] == "fail"
    assert "executor program native lifetime identity differs" in proof["inferences"][0]["failures"]


def test_executor_program_requires_integer_active_scope_count():
    source, wire, plugin, native = executor_program_fixture()
    source["executor_program"]["active_root_count"] = True
    assert DRIVER.audit_context(rows(source), plugin, rows(wire), "episode", {"system1-monitor"}, native)["status"] == "fail"
