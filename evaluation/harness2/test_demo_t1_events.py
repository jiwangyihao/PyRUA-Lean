"""Synthetic offline contract fixtures, not performance evidence; no model/GPU use."""
import hashlib
import json
from pathlib import Path

import pytest

from demo_t1_events import collect_t1


EPISODE = "t1-contract"
# Above IEEE-754's exact integer range: native nanoseconds must remain integers.
BASE = 9_007_199_254_740_993
PREFIX = "plugin:dsh-ptc-system1/"
CODE = 'await tools.set_gripper({gripper:1,steps:1})'
DESCRIPTION = "candidate action"
PRIVATE = "PRIVATE_MODEL_TEXT_MUST_NOT_ESCAPE"


def decision(admission=False):
    if admission:
        return {"answers": [
            {"type": "predicate", "name": "admit_candidate", "probability": 0.99},
            {"type": "choice", "name": "admission_outcome", "choice": "admit_safe"},
        ]}
    return {"answers": [
        {"type": "predicate", "name": "must_stop", "probability": 0.99},
        {"type": "choice", "name": "fault_category", "choice": "target_mismatch_or_drift"},
        {"type": "predicate", "name": "evidence_insufficient_or_corrupt", "probability": 0},
    ]}


def state(step, opening):
    return {"step": step, "state": {"robot0_eef_pos": [0, 0, 1],
            "robot0_gripper_qpos": [opening / 2, -opening / 2], "robot0_base_pos": [0, 0, 0]}}


class Capture:
    def __init__(self, path):
        self.path = path
        self.events = []
        self.trace = [{"event": "agent/created", "episode": EPISODE, "sessionId": "session",
                       "agentId": "agent", "host": "host-node", "monotonicNs": str(BASE)}]
        self.bridge = []
        self.context = []
        self.metadata = {"episode": EPISODE}
        self.initial = {"episode": EPISODE, "initial": state(0, 0.04)}

    def plugin(self, kind, when, **data):
        event = {"type": PREFIX + kind, "seq": len(self.events) + 1,
                 "time": "2099-01-01T00:00:00Z", "data": data}
        self.events.append(event)
        observer = {"event": "harness2/plugin-event", "episode": EPISODE, "sessionId": "session",
                    "monotonicNs": str(BASE + when), "plugin_type": event["type"], "seq": event["seq"]}
        for public, native in (("run_id", "runId"), ("inference_id", "inferenceId"),
                               ("call_id", "callId"), ("preceding_call_id", "precedingCallId")):
            if native in data:
                observer[public] = data[native]
        self.trace.append(observer)
        return event

    def inference(self, run, ident, purpose, start, end, raw=None):
        provider = "omp-codex" if purpose == "system1-prewrite" else "openai-decisions"
        self.plugin("inference-start", start, runId=run, inferenceId=ident, purpose=purpose,
                    config={"provider": provider}, tools=[])
        self.plugin("inference-end", end, runId=run, inferenceId=ident, purpose=purpose,
                    provider=provider, status="completed", rawDecision=raw,
                    latencyMs=999999.25, response=PRIVATE)

    def root(self, call, start, end, *, code="predecessor", action=True, feedback=None, error=False):
        identity = {"episode": EPISODE, "sessionId": "session", "agentId": "agent"}
        args = {"code": code, **({"description": DESCRIPTION} if code == CODE else {})}
        self.trace += [dict(identity, event="tools/execute-start", callId=call, name="run_code", nested=False,
                            arguments=json.dumps(args), monotonicNs=str(BASE + start))]
        if action:
            name = "set_gripper"
            arguments = {"gripper": 1 if call == "candidate" else -1, "steps": 1}
            for event, offset in (("tools/execute-start", 10), ("tools/execute-end", 20), ("tools/result", 21)):
                row = dict(identity, event=event, callId=call + "/action", name=name, nested=True,
                           monotonicNs=str(BASE + start + offset))
                if event == "tools/execute-start":
                    row["arguments"] = arguments
                if event == "tools/result":
                    row["result"] = {"isError": False, "content": []}
                self.trace.append(row)
        self.trace += [dict(identity, event="tools/execute-end", callId=call, name="run_code", nested=False,
                            monotonicNs=str(BASE + end)),
                       dict(identity, event="tools/result", callId=call, name="run_code", nested=False,
                            monotonicNs=str(BASE + end + 1), result={"isError": error,
                            "content": [{"type": "text", "text": feedback}] if feedback else []})]

    def motion(self, gripper, step, opening):
        # A different native epoch; no host-minus-bridge subtraction is meaningful.
        self.bridge += [
            {"event": "tool_begin", "episode": EPISODE, "name": "set_gripper", "monotonic_ns": step * 10,
             "arguments": {"gripper": gripper, "steps": 1}},
            {"event": "tool_end", "episode": EPISODE, "name": "set_gripper", "monotonic_ns": step * 10 + 5,
             "value": state(step, opening)},
        ]

    def save(self, journal=False):
        host = self.path / "host"
        (host / "control").mkdir(parents=True, exist_ok=True)
        (self.path / "sim").mkdir(exist_ok=True)
        (host / "episode.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        (host / "initial.json").write_text(json.dumps(self.initial), encoding="utf-8")
        if journal:
            file = host / "control/dsh-home/sessions/main/session.v4.jsonl"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("".join(json.dumps(x) + "\n" for x in self.events), encoding="utf-8")
        else:
            (host / "control/host-result.json").write_text(json.dumps({"run_result": {"events": self.events},
                                                                      "reasoning": PRIVATE}), encoding="utf-8")
        self.trace.sort(key=lambda x: int(x["monotonicNs"]) if isinstance(x.get("monotonicNs"), (int, str)) else BASE)
        for file, rows in ((host / "trace.jsonl", self.trace), (host / "context-proof.jsonl", self.context),
                           (self.path / "sim/bridge.jsonl", self.bridge)):
            file.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        return self.path


def admitted(path):
    capture = Capture(path)
    capture.plugin("prewrite-start", 5, runId="run", precedingCallId="predecessor")
    capture.inference("run", "author", "system1-prewrite", 15, 60)
    capture.plugin("prewrite-end", 65, runId="run", candidate={"candidateCode": CODE,
                   "description": DESCRIPTION, "assumedContextSummary": PRIVATE})
    capture.inference("run", "admission", "system1-admission", 110, 120, decision(True))
    capture.plugin("admission", 125, runId="run", verdict={"admit": True, "actualJudgment": True,
                   "evaluator": "openai-decisions", "rawDecision": decision(True), "reason": PRIVATE})
    capture.plugin("execution-start", 130, runId="run", callId="candidate", precedingCallId="predecessor",
                   name="run_code", arguments=json.dumps({"code": CODE, "description": DESCRIPTION}))
    capture.plugin("execution-end", 202, runId="run", callId="candidate", concluded=False,
                   results=[{"callId": "candidate", "isError": False, "content": [{"type": "text", "text": PRIVATE}]}])
    capture.root("predecessor", 10, 100)
    capture.root("candidate", 131, 200, code=CODE)
    capture.motion(-1, 1, 0.08)
    capture.motion(1, 2, 0.01)
    return capture


def root_binding(capture):
    native = next(v for v in capture.trace if v.get("event") == "tools/execute-start" and v.get("callId") == "root")
    arguments = json.loads(native["arguments"])
    canonical = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"call_id": "root", "name": "run_code", "execution_match": True,
            "arguments_sha256": hashlib.sha256(native["arguments"].encode()).hexdigest(),
            "arguments_json_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "code_sha256": hashlib.sha256(arguments["code"].encode()).hexdigest()}


def stopped(path):
    capture = Capture(path)
    capture.inference("monitor", "judge", "system1-monitor", 40, 60, decision())
    feedback = ("[System 1 Monitor]\nstatus: stopped_early (actual_judgment=true)\n"
                "- step 1 (set_gripper): stop=true actual=true reason=fault_category=target_mismatch_or_drift; "
                "must_stop=0.99; capture_fault=0; stop=true")
    capture.root("root", 10, 100, feedback=feedback, error=True)
    capture.motion(-1, 1, 0.042)
    common = {"schema": "pyrualean-context-source-v1", "episode": EPISODE, "agent_id": "agent"}
    capture.context = [dict(common, event="source", run_id="monitor", inference_id="judge",
                            purpose="system1-monitor", session_id="session", monotonic_ns=str(BASE + 45), current={"step": 1},
                            pending_calls=[root_binding(capture)]),
                       dict(common, event="judgment", monotonic_ns=str(BASE + 65),
                            entry={"run_id": "monitor", "step_index": 1, "entry_sha256": "a" * 64})]
    return capture


def select(reference):
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    raw = path.read_text(encoding="utf-8")
    value = json.loads(raw.splitlines()[reference["line"] - 1] if "line" in reference else raw)
    for part in reference["pointer"].split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def event_of(events, kind):
    return next(event for event in events if event["kind"] == kind)


def test_admit_requires_real_execution_and_independent_motion(tmp_path):
    events = collect_t1(admitted(tmp_path).save())
    event = event_of(events, "admit")
    assert event["start_ns"] == event["end_ns"] == BASE + 131
    assert event["actual_judgment"] is True and event["execution_completed"] is True
    assert (event["run_id"], event["call_id"]) == ("run", "candidate")  # No ID convention.
    assert event["action_call_ids"] == ["candidate/action"]
    assert event["action_spans"][0]["root_call_id"] == "candidate"
    physical = event["independent_physical_actions"][0]
    assert physical["action_call_id"] == "candidate/action"
    assert physical["motion_observed"] is True
    assert physical["clock"] == "bridge_monotonic_ns"
    assert event["action_spans"][0]["clock"] == "host_monotonic_ns"
    assert physical["start_ns"] == 20  # Not shifted onto the host epoch.
    assert event["code_sha256"] == hashlib.sha256(CODE.encode()).hexdigest()
    assert PRIVATE not in json.dumps(events) and CODE not in json.dumps(events)
    for item in events:
        assert item["raw_sources"]
        for ref in item["raw_sources"]:
            assert isinstance(select(ref), dict)
        for side in ("start", "end"):
            boundary = item["timing"][side]
            raw = select(boundary["source"])
            assert int(raw[boundary["field"][1:]]) == item[side + "_ns"]
    for ref in physical["raw_sources"]:
        assert isinstance(select(ref), dict)


@pytest.mark.parametrize("fault", ["host-guard", "wrong-code", "wrong-call", "tool-error", "bridge-error",
                                   "wrong-arguments", "missing-motion", "no-state-change", "missing-state",
                                   "ambiguous-dispatch", "unclosed-bridge", "other-episode", "non-decisions"])
def test_admission_negative_controls(tmp_path, fault):
    capture = admitted(tmp_path)
    data = {e["type"][len(PREFIX):]: e["data"] for e in capture.events}
    if fault == "host-guard":
        data["admission"]["verdict"]["actualJudgment"] = False
    elif fault == "wrong-code":
        data["execution-start"]["arguments"] = json.dumps({"code": "different", "description": DESCRIPTION})
    elif fault == "wrong-call":
        data["execution-end"]["results"][0]["callId"] = "unrelated"
    elif fault == "tool-error":
        data["execution-end"]["results"][0]["isError"] = True
    elif fault == "bridge-error":
        capture.bridge[-1]["value"]["error"] = "failed"
    elif fault == "wrong-arguments":
        capture.bridge[-2]["arguments"]["steps"] = 2
    elif fault == "missing-motion":
        capture.bridge = capture.bridge[:2]
    elif fault == "no-state-change":
        capture.bridge[-1]["value"] = state(2, 0.08)
    elif fault == "missing-state":
        capture.bridge[-1]["value"] = {"step": 2}
    elif fault == "ambiguous-dispatch":
        capture.events.append(next(e.copy() for e in capture.events if e["type"] == PREFIX + "execution-start"))
    elif fault == "unclosed-bridge":
        capture.bridge.pop()
    elif fault == "other-episode":
        capture.bridge[-1]["episode"] = "different"
    elif fault == "non-decisions":
        next(e for e in capture.events if e["type"] == PREFIX + "inference-start" and e["data"]["purpose"] == "system1-admission")["data"]["config"]["provider"] = "chat"
    assert not any(e["kind"] == "admit" for e in collect_t1(capture.save()))


def test_read_only_candidate_is_not_a_handoff(tmp_path):
    capture = admitted(tmp_path)
    capture.trace = [v for v in capture.trace if v.get("callId") != "candidate/action"]
    capture.bridge = capture.bridge[:2]
    assert not any(e["kind"] == "admit" for e in collect_t1(capture.save()))


def rldx_admitted(path):
    capture = admitted(path)
    profile = {"model_manifest_sha256": "a" * 64, "max_chunks": 40,
               "action_steps_per_chunk": 8, "settle_patience": 999}
    capture.metadata.update(no_vla=False, rldx_profile=dict(profile))
    capture.initial.update(no_vla=False, primitives="full", vla_enabled=True, rldx_profile=dict(profile))
    instruction = "Scrub the cutting board."
    capture.initial["initial"]["task_language"] = instruction
    code = "await tools.rldx_skill({})"
    for event in capture.events:
        if event["type"] == PREFIX + "prewrite-end":
            event["data"]["candidate"]["candidateCode"] = code
        elif event["type"] == PREFIX + "execution-start":
            event["data"]["arguments"] = json.dumps({"code": code, "description": DESCRIPTION})
    for row in capture.trace:
        if row.get("callId") == "candidate" and row["event"] == "tools/execute-start":
            row["arguments"] = json.dumps({"code": code, "description": DESCRIPTION})
        if row.get("callId") == "candidate/action":
            row["name"] = "rldx_skill"
            if row["event"] == "tools/execute-start":
                row["arguments"] = {}
            elif row["event"] == "tools/result":
                row["result"] = {"isError": False, "content": [], "structuredContent": {"value": {
                    "status": "cap", "chunks_used": 40, "steps_applied": 320, "max_chunks": 40,
                    "instruction": instruction, "base_clip": None}}}
    capture.bridge[-2].update(name="rldx_skill", arguments={"prompt": instruction, "base_clip": None,
                             "max_chunks": 70, "force_reset": False, "n_action_steps": 8,
                             "settle_patience": 999, "settle_eps": 0.012})
    capture.bridge[-1]["name"] = "rldx_skill"
    capture.bridge[-1]["value"]["log"] = {"command": {"action": "rldx_skill", **capture.bridge[-2]["arguments"]}, "result": {
        "status": "cap", "chunks": 40, "steps_applied": 320, "effective_max_chunks": 40,
        "effective_prompt": instruction, "base_clip": None}}
    capture.bridge.insert(0, {"event": "boot_begin", "episode": EPISODE, "no_vla": False,
                             "rldx_profile": dict(profile), "rldx_environment": {
                                 "RLDX_MAX_CHUNKS": "40", "RLDX_ACTION_STEPS_PER_CHUNK": "8",
                                 "RLDX_SETTLE_PATIENCE": "999"}})
    return capture


@pytest.mark.parametrize("identity", ["command", "tool", "both"])
def test_real_rldx_macro_binds_nested_result_absolute_step_and_independent_motion(tmp_path, identity):
    capture = rldx_admitted(tmp_path)
    log = capture.bridge[-1]["value"]["log"]
    if identity in ("tool", "both"):
        log["tool"] = "rldx_skill"
    if identity == "tool":
        del log["command"]
    events = collect_t1(capture.save())
    event = event_of(events, "admit")
    physical = event["independent_physical_actions"][0]
    assert event["action_call_ids"] == ["candidate/action"]
    assert physical["name"] == "rldx_skill" and physical["native_step"] == 2
    assert physical["motion_observed"] is True
    assert physical["clock"] == "bridge_monotonic_ns" and physical["start_ns"] == 20
    assert event["action_spans"][0]["start_ns"] == BASE + 141
    assert event["execution_span"]["end_ns"] == BASE + 200
    proof = physical["rldx_execution"]
    assert proof["steps_applied"] == 320 and proof["chunks"] == proof["effective_max_chunks"] == 40
    assert proof["rldx_profile"] == capture.metadata["rldx_profile"]
    assert {Path(ref["path"]).name for ref in physical["raw_sources"]} == {"bridge.jsonl", "episode.json", "initial.json"}
    assert PRIVATE not in json.dumps(events) and "Scrub the cutting board." not in json.dumps(events)
    for reference in physical["raw_sources"]:
        assert isinstance(select(reference), dict)


@pytest.mark.parametrize("fault", ["action", "instruction", "different-request", "numeric-type", "bool-type",
                                   "missing-argument", "extra-argument", "malformed-command", "conflicting-tool", "no-identity"])
def test_rldx_result_cannot_borrow_another_native_command(tmp_path, fault):
    capture = rldx_admitted(tmp_path)
    log = capture.bridge[-1]["value"]["log"]
    log["tool"] = "rldx_skill"  # A matching legacy marker must not mask an invalid command.
    changes = {"action": ("action", "rldx_arm"), "instruction": ("prompt", "Another task."),
               "different-request": ("max_chunks", 40), "numeric-type": ("n_action_steps", 8.0),
               "bool-type": ("force_reset", 0), "extra-argument": ("unknown", None)}
    if fault in changes:
        key, value = changes[fault]
        log["command"][key] = value
    elif fault == "missing-argument":
        del log["command"]["base_clip"]
    elif fault == "malformed-command":
        log["command"] = None
    elif fault == "conflicting-tool":
        log["tool"] = "rldx_arm"
    else:
        del log["tool"], log["command"]
    assert not any(e["kind"] == "admit" for e in collect_t1(capture.save()))


@pytest.mark.parametrize("fault", ["missing-native-result", "missing-host-result", "mismatched-result", "wrong-instruction",
                                   "unmatched-arguments", "missing-motion", "non-actuating", "unchanged-state",
                                   "missing-state", "old-step", "wrong-cap", "wrong-status", "missing-profile",
                                   "wrong-checkpoint", "wrong-parameters", "missing-boot", "wrong-environment"])
def test_rldx_admission_requires_matched_actuating_native_macro(tmp_path, fault):
    capture = rldx_admitted(tmp_path)
    end = capture.bridge[-1]["value"]
    native = end["log"]["result"]
    host_result = next(v["result"] for v in capture.trace
                       if v.get("callId") == "candidate/action" and v["event"] == "tools/result")
    value = host_result["structuredContent"]["value"]
    if fault == "missing-native-result":
        del end["log"]["result"]
    elif fault == "missing-host-result":
        del host_result["structuredContent"]
    elif fault == "mismatched-result":
        value["steps_applied"] = 319
    elif fault == "wrong-instruction":
        capture.bridge[-2]["arguments"]["prompt"] = "Unrelated task."
    elif fault == "unmatched-arguments":
        capture.bridge[-2]["arguments"]["settle_eps"] = 0.02
    elif fault == "missing-motion":
        capture.bridge = capture.bridge[:-2]
    elif fault == "non-actuating":
        native.update(chunks=0, steps_applied=0)
        value.update(chunks_used=0, steps_applied=0)
    elif fault == "unchanged-state":
        end["state"] = state(2, 0.08)["state"]
    elif fault == "missing-state":
        del end["state"]
    elif fault == "old-step":
        end["step"] = 1
    elif fault == "wrong-cap":
        native["effective_max_chunks"] = value["max_chunks"] = 70
    elif fault == "wrong-status":
        native["status"] = value["status"] = "error"
    elif fault == "missing-profile":
        del capture.metadata["rldx_profile"]
    elif fault == "wrong-checkpoint":
        capture.initial["rldx_profile"]["model_manifest_sha256"] = "b" * 64
    elif fault == "wrong-parameters":
        capture.metadata["rldx_profile"]["action_steps_per_chunk"] = 4
    elif fault == "missing-boot":
        capture.bridge.pop(0)
    else:
        capture.bridge[0]["rldx_environment"]["RLDX_MAX_CHUNKS"] = "70"
    assert not any(e["kind"] == "admit" for e in collect_t1(capture.save()))


@pytest.mark.parametrize("field", ["prompt", "base_clip", "max_chunks", "force_reset",
                                   "n_action_steps", "settle_patience", "settle_eps"])
def test_rldx_bridge_arguments_cannot_borrow_missing_request_defaults(tmp_path, field):
    capture = rldx_admitted(tmp_path)
    del capture.bridge[-2]["arguments"][field]
    assert not any(e["kind"] == "admit" for e in collect_t1(capture.save()))


@pytest.mark.parametrize("field,value", [("max_chunks", 70.0), ("max_chunks", "70"),
                                          ("n_action_steps", 8.0), ("settle_patience", 999.0),
                                          ("force_reset", 0), ("settle_eps", "0.012")])
def test_rldx_bridge_arguments_must_already_have_native_types(tmp_path, field, value):
    capture = rldx_admitted(tmp_path)
    capture.bridge[-2]["arguments"][field] = value
    assert not any(e["kind"] == "admit" for e in collect_t1(capture.save()))


def test_native_default_expansion_preserves_exact_explicit_arguments(tmp_path):
    capture = admitted(tmp_path)
    start = next(v for v in capture.trace if v.get("callId") == "candidate/action" and v["event"] == "tools/execute-start")
    del start["arguments"]["steps"]
    capture.bridge[-2]["arguments"]["steps"] = 10
    assert event_of(collect_t1(capture.save()), "admit")["call_id"] == "candidate"


@pytest.mark.parametrize("unreported", [False, True])
def test_unrelated_host_prevalidation_failure_does_not_discard_matched_execution(tmp_path, unreported):
    capture = rldx_admitted(tmp_path)
    identity = {"episode": EPISODE, "sessionId": "session", "agentId": "agent", "nested": True,
                "callId": "predecessor/invalid", "name": "move_to"}
    payload = {"value": {}} if unreported else {"error": "ValueError: target exceeds 0.3 m reach"}
    capture.trace.extend([
        dict(identity, event="tools/execute-start", monotonicNs=str(BASE + 40), arguments={"xyz": [20, 20, 20]}),
        dict(identity, event="tools/execute-end", monotonicNs=str(BASE + 45)),
        dict(identity, event="tools/result", monotonicNs=str(BASE + 46),
             result={"isError": not unreported, "content": [{"type": "text", "text": json.dumps(payload)}]}),
    ])
    assert any(e["kind"] == "admit" for e in collect_t1(capture.save())) is (not unreported)


def test_three_positive_judgments_without_dispatch_are_not_handoffs(tmp_path):
    capture = Capture(tmp_path)
    for index in range(3):
        run = f"skip-{index}"
        capture.inference(run, f"judge-{index}", "system1-admission", index * 10 + 1, index * 10 + 5, decision(True))
        capture.plugin("admission", index * 10 + 6, runId=run, verdict={"actualJudgment": True,
                       "admit": True, "evaluator": "openai-decisions", "rawDecision": decision(True)})
        capture.plugin("admission", index * 10 + 7, runId=run, verdict={"actualJudgment": False,
                       "admit": False, "evaluator": "host-admission", "reason": "Host skipped a non-action candidate"})
    events = collect_t1(capture.save())
    assert len([e for e in events if e["kind"] == "decision"]) == 3
    assert not any(e["kind"] in {"admit", "early_stop"} for e in events)


def cancelled(path):
    capture = Capture(path)
    capture.plugin("prewrite-start", 1, runId="cancel", precedingCallId="root")
    capture.plugin("prewrite-end", 9, runId="cancel", reason=PRIVATE)
    capture.plugin("candidate-wait", 10, runId="cancel", outcome="aborted")
    return capture


def test_prewrite_cancellation_is_retained_without_model_text(tmp_path):
    events = collect_t1(cancelled(tmp_path).save())
    assert len(events) == 1
    assert events[0]["outcome"] == "cancelled"
    assert (events[0]["start_ns"], events[0]["end_ns"]) == (BASE + 1, BASE + 9)
    assert PRIVATE not in json.dumps(events)


@pytest.mark.parametrize("fault", ["absent", "duplicate", "seq", "episode", "session", "float", "reversed"])
def test_prewrite_timing_fails_closed(tmp_path, fault):
    capture = cancelled(tmp_path)
    observation = capture.trace[1]
    if fault == "absent":
        capture.trace = capture.trace[:1]
    elif fault == "duplicate":
        capture.trace.append(observation.copy())
    elif fault == "seq":
        observation["seq"] = 900
    elif fault == "episode":
        observation["episode"] = "different"
    elif fault == "session":
        observation["sessionId"] = "different"
    elif fault == "float":
        observation["monotonicNs"] = float(BASE)
    elif fault == "reversed":
        observation["monotonicNs"] = str(BASE + 999)
    assert collect_t1(capture.save()) == []


def test_direct_native_plugin_clocks_are_bound_exactly(tmp_path):
    capture = cancelled(tmp_path)
    for event, observed in zip(capture.events, capture.trace[1:]):
        event.update(episode=EPISODE, monotonicNs=observed["monotonicNs"])
    capture.trace = capture.trace[:1]
    event = collect_t1(capture.save())[0]
    assert event["start_ns"] == BASE + 1
    assert event["timing"]["start"]["source"]["pointer"] == "/run_result/events/0"


def test_journal_fallback_keeps_line_provenance(tmp_path):
    events = collect_t1(cancelled(tmp_path).save(journal=True))
    assert events[0]["outcome"] == "cancelled"
    refs = [r for r in events[0]["raw_sources"] if r["path"].endswith("session.v4.jsonl")]
    assert [r["line"] for r in refs] == [1, 2, 3]
    assert all(select(r)["type"].startswith(PREFIX) for r in refs)


def test_native_stop_and_decision_are_joined_to_one_primitive(tmp_path):
    events = collect_t1(stopped(tmp_path).save())
    event = event_of(events, "early_stop")
    assert event["outcome"] == "stopped" and event["actual_judgment"] is True
    assert (event["run_id"], event["call_id"], event["step_index"], event["action_call_id"]) == ("monitor", "root", 1, "root/action")
    assert event["start_ns"] == event["end_ns"] == BASE + 101
    assert event["cause"] == "target_mismatch_or_drift"
    assert "stop_confirmed" not in event and "confirmed_stop_ns" not in event
    assert event["physical_primitive"]["native_step"] == 1
    assert event["decision_evidence"]["accepted_judgment_ns"] == BASE + 65
    for ref in event["raw_sources"]:
        assert isinstance(select(ref), dict)


def test_historical_monitor_interval_is_not_full_request_latency(tmp_path):
    capture = stopped(tmp_path)
    capture.trace = [r for r in capture.trace if r["event"] != "harness2/plugin-event"]
    events = collect_t1(capture.save())
    judged = event_of(events, "decision")
    assert judged["timing"]["basis"] == "context_source_to_accepted_judgment"
    assert (judged["start_ns"], judged["end_ns"]) == (BASE + 45, BASE + 65)
    assert event_of(events, "early_stop")["outcome"] == "stopped"


@pytest.mark.parametrize("fault", ["guard", "run", "step", "session", "judgment", "cause", "physical", "not-stopped", "late-judgment"])
def test_stop_requires_live_identity_matched_decision_and_feedback(tmp_path, fault):
    capture = stopped(tmp_path)
    result = next(v for v in capture.trace if v["event"] == "tools/result" and v["callId"] == "root")
    if fault == "guard":
        result["result"]["content"][0]["text"] = result["result"]["content"][0]["text"].replace("actual_judgment=true", "actual_judgment=false").replace("actual=true", "actual=false")
    elif fault == "run":
        capture.context[0]["run_id"] = "unrelated"
    elif fault == "step":
        capture.context[0]["current"]["step"] = 99
    elif fault == "session":
        capture.context[0]["session_id"] = "unrelated"
    elif fault == "judgment":
        capture.context[1]["entry"]["step_index"] = 2
    elif fault == "cause":
        result["result"]["content"][0]["text"] = result["result"]["content"][0]["text"].replace("must_stop=0.99", "must_stop=0.5")
    elif fault == "physical":
        capture.bridge = []
    elif fault == "not-stopped":
        result["result"]["content"][0]["text"] = result["result"]["content"][0]["text"].replace("status: stopped_early (actual_judgment=true)", "status: ok")
    elif fault == "late-judgment":
        capture.context[1]["monotonic_ns"] = str(BASE + 150)
    assert not any(e["kind"] == "early_stop" for e in collect_t1(capture.save()))


def executor_binding(capture):
    proof = root_binding(capture)
    proof.pop("execution_match")
    return {**proof, "origin": "system1-admission", "source": "active tools/execute + session/event",
            "run_id": "admitted-run", "active_root_count": 1, "started_monotonic_ns": str(BASE + 10)}


@pytest.mark.parametrize("fault", ["absent", "empty", "false", "unverified", "wrong-call", "wrong-name",
                                   "wrong-digest", "duplicate", "foreign-executor", "wrong-executor-digest"])
def test_stop_rejects_absent_or_contradictory_root_binding(tmp_path, fault):
    capture = stopped(tmp_path)
    source = capture.context[0]
    proof = source["pending_calls"][0]
    if fault == "absent":
        source.pop("pending_calls")
    elif fault == "empty":
        source["pending_calls"] = []
    elif fault == "false":
        proof["execution_match"] = False
    elif fault == "unverified":
        proof["execution_match"] = None
    elif fault == "wrong-call":
        proof["call_id"] = "different-root"
    elif fault == "wrong-name":
        proof["name"] = "different-tool"
    elif fault == "wrong-digest":
        proof["arguments_json_sha256"] = "0" * 64
    elif fault == "duplicate":
        source["pending_calls"].append(proof.copy())
    elif fault == "foreign-executor":
        source["executor_program"] = {**executor_binding(capture), "call_id": "different-root"}
    elif fault == "wrong-executor-digest":
        source["executor_program"] = {**executor_binding(capture), "arguments_json_sha256": "0" * 64}
    assert not any(e["kind"] == "early_stop" for e in collect_t1(capture.save()))


@pytest.mark.parametrize("stale_pending", [False, True])
def test_monitor_can_bind_independently_observed_admitted_executor(tmp_path, stale_pending):
    capture = stopped(tmp_path)
    source = capture.context[0]
    source["pending_calls"] = ([{"call_id": "finished-predecessor", "execution_match": None}]
                               if stale_pending else [])
    source["executor_program"] = executor_binding(capture)
    assert event_of(collect_t1(capture.save()), "early_stop")["call_id"] == "root"


def test_skipped_and_missing_measurements_are_not_zero_success(tmp_path):
    capture = Capture(tmp_path)
    capture.plugin("admission", 1, runId="skip", verdict={"actualJudgment": False, "admit": False,
                   "evaluator": "host-admission", "latencyMs": 0})
    assert collect_t1(capture.save()) == []
    assert collect_t1(tmp_path / "missing") == []


def test_malformed_evidence_cannot_partially_certify_a_handoff(tmp_path):
    root = admitted(tmp_path).save()
    with (root / "sim/bridge.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"partial":\n')
    with pytest.raises(ValueError, match="Malformed T1 evidence"):
        collect_t1(root)


def test_parallel_code_evolution_subagent_structured_output_does_not_break_handoff_join(tmp_path):
    capture = admitted(tmp_path)
    sub = {"episode": EPISODE, "sessionId": "sub-session-1", "agentId": "code-evo-implementer-1"}
    capture.trace += [
        dict(sub, event="tools/execute-start", callId="sub-call-1", name="structured_output",
             nested=False, arguments="{}", monotonicNs=str(BASE + 12)),
        dict(sub, event="tools/execute-end", callId="sub-call-1", name="structured_output",
             nested=False, monotonicNs=str(BASE + 15)),
        dict(sub, event="tools/result", callId="sub-call-1", name="structured_output",
             nested=False, monotonicNs=str(BASE + 16), result={"isError": False, "content": []}),
    ]
    event = event_of(collect_t1(capture.save()), "admit")
    assert event["call_id"] == "candidate"
    assert event["action_call_ids"] == ["candidate/action"]


def test_strict_schema_null_optional_tool_fields_preserve_early_stop_join(tmp_path):
    from round2_system1 import executor_argument_identity

    capture = stopped(tmp_path)
    source = next(v for v in capture.context if v.get("event") == "source")
    native = next(v for v in capture.trace if v.get("event") == "tools/execute-start" and v.get("callId") == "root")
    base_args = json.loads(native["arguments"])
    raw_model_args = json.dumps({
        **base_args,
        "timeoutMs": None,
        "sandbox_permissions": None,
        "justification": None,
    })
    _, expected = executor_argument_identity(raw_model_args)
    source["pending_calls"][0]["arguments_sha256"] = expected["arguments_sha256"]
    source["pending_calls"][0]["arguments_json_sha256"] = expected["arguments_json_sha256"]
    source["pending_calls"][0]["code_sha256"] = expected["code_sha256"]
    assert event_of(collect_t1(capture.save()), "early_stop")["call_id"] == "root"
