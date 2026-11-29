"""Offline, evidence-only T1 events. Import with evaluation/harness2 on sys.path.

    from demo_t1_events import collect_t1
    events = collect_t1(Path("/owned/run"))

Inputs are host/{episode.json,initial.json,trace.jsonl,context-proof.jsonl},
host/control/host-result.json (run_result.events), and sim/bridge.jsonl. A missing
host-result event array permits the existing session.v4.jsonl journal fallback.
Malformed evidence raises ValueError; missing evidence never becomes a zero.
The caller writes these derived records to its evidence file and binds renderer
source pointers to them. raw_sources always select original records by absolute
path, SHA-256 and exact JSON pointer / JSONL line. No files are written here.

Clock contract: event timestamps are integer HOST monotonic nanoseconds. They
are NOT converted from ISO time, Date.now(), latencyMs, or remote clocks. Native
plugin timestamps may be monotonicNs/monotonic_ns on the event (with episode), or
an independently recorded host/trace.jsonl row of this exact shape:
  event="harness2/plugin-event", episode, sessionId, monotonicNs,
  plugin_type=<full plugin type>, seq=<native seq, when present>,
  run_id, inference_id/call_id/preceding_call_id when present in native data.
All identities and native seq must match uniquely; timing records identify the
actual source field. Older monitor captures additionally support the measured
context-source -> accepted-judgment interval, explicitly NOT full request latency.
Historical prewrites lacking native endpoints are unobserved, not reconstructed.

Physical primitives use a complete ordered native method/argument join, with
adapter defaults expanded and explicitly host-rejected pre-validation calls
excluded only when no bridge call matches. RLDX additionally binds the live task,
absolute recorded step, actual result and pinned profile. When the native log
records a command, its action and every typed argument must match the bridge call.
Independent changing bridge state is required; an actuator name or temporal proximity is not proof.
Bridge clocks remain separate from host clocks. No physical halt, task success,
recovery, qualification or matched disturbance is inferred here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from round2_system1 import (
    Evidence, MOTIONS, PREFIX, bridge_actions, canonical, execution_trace,
    executor_argument_identity, load_events, physical_state, texts, tool_name,
)

HOST_CLOCK = "host_monotonic_ns"
BRIDGE_CLOCK = "bridge_monotonic_ns"
FAULTS = {"none", "tool_or_runtime_error", "grasp_or_object_lost", "collision_or_stuck",
          "target_mismatch_or_drift", "safety_violation"}
ADMISSION_OUTCOMES = {"admit_safe", "precondition_violated", "visual_state_mismatch",
                      "redundant_or_already_done", "unsafe_action", "insufficient_evidence"}
POSE_FIELDS = {"robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2,
               "robot0_base_pos": 3, "robot0_base_quat": 4}
IDENTITIES = {"run_id": "runId", "inference_id": "inferenceId", "call_id": "callId",
              "preceding_call_id": "precedingCallId"}
CAUSE = re.compile(r"fault_category=([a-z_]+); must_stop=([0-9.eE+-]+); "
                   r"capture_fault=([0-9.eE+-]+); stop=(true|false)")
RLDX = {"rldx_skill", "rldx_arm"}
# Literal adapter defaults, never inferred from a nearby bridge call. Data-
# dependent prompt text comes only from the episode's initial native state.
DEFAULTS = {
    "set_gripper": {"gripper": 1.0, "steps": 10},
    "release": {"steps": 10},
    "move_to": {"gripper": "hold", "step_clip": 0.02, "max_steps": 200, "tol": 0.012},
    "move_delta": {"gripper": "hold", "step_clip": 0.02, "max_steps": 80},
    "rotate_pitch": {"target_pitch": 0.6, "gripper": 1.0, "n": 12},
    "scripted_grasp": {"approach_z": 0.10, "grasp_z_offset": 0.0, "step_clip": 0.02},
    "navigate_to": {"tol": 0.20, "max_steps": 300, "gripper": "hold"},
    "move_base": {"forward": 0.0, "lateral": 0.0, "turn": 0.0, "steps": 10, "gripper": "hold"},
    "rldx_skill": {"base_clip": None, "max_chunks": 70, "force_reset": False,
                   "n_action_steps": 8, "settle_patience": 999, "settle_eps": 0.012},
    "rldx_arm": {"base_clip": 0.1, "max_chunks": 70, "force_reset": False,
                 "n_action_steps": 8, "settle_patience": 999, "settle_eps": 0.012},
}
COORDINATES = {"move_to": ("xyz", 3), "move_delta": ("dxyz", 3),
               "scripted_grasp": ("xyz", 3), "navigate_to": ("xy", 2)}


def _one(values):
    return values[0] if len(values) == 1 else None


def _id(value):
    return isinstance(value, str) and bool(value) and all(ord(c) >= 32 for c in value)


def _ns(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return int(value)
    return None


def _clock(value, ref):
    present = [(key, _ns(value[key])) for key in ("monotonicNs", "monotonic_ns") if key in value]
    if not present or any(ns is None for _, ns in present) or len({ns for _, ns in present}) != 1:
        return None
    key, ns = present[0]
    return {"ns": ns, "ref": ref, "field": "/" + key}


class _Sources:
    def __init__(self, evidence):
        self.evidence = evidence

    def ref(self, identity, suffix=""):
        if "#/" in identity or identity.endswith("#"):
            path, pointer = identity.split("#", 1)
            result = {"path": path, "sha256": self.evidence.digests[path], "pointer": pointer + suffix}
        else:
            path, line = identity.rsplit(":", 1)
            result = {"path": path, "sha256": self.evidence.digests[path],
                      "line": int(line), "pointer": suffix}
        return result

    def refs(self, *identities):
        return [self.ref(ref) for ref in dict.fromkeys(ref for ref in identities if ref)]

    def boundary(self, value):
        return {"source": self.ref(value["ref"]), "field": value["field"]}

    def event(self, episode, kind, label, start, end, refs, basis, **fields):
        if not start or not end or end["ns"] < start["ns"]:
            return None
        return {"episode": episode, "kind": kind, "start_ns": start["ns"], "end_ns": end["ns"],
                "label": label, "clock": HOST_CLOCK, **fields,
                "timing": {"basis": basis, "clock": HOST_CLOCK,
                           "start": self.boundary(start), "end": self.boundary(end)},
                "raw_sources": self.refs(*refs, start["ref"], end["ref"])}


def _plugins(rows, trace, episode):
    plugins = []
    sessions = {v.get("sessionId") for v, _ in trace if v.get("event") == "agent/created"}
    sessions.discard(None)
    observations = [(v, r) for v, r in trace if v.get("event") == "harness2/plugin-event"]
    counts = Counter((v.get("type"), v.get("seq"), canonical({k: (v.get("data") or {}).get(k)
                     for k in IDENTITIES.values()})) for v, _ in rows if isinstance(v.get("data"), dict))
    for index, (value, ref) in enumerate(rows):
        kind, data = value.get("type", ""), value.get("data")
        if not isinstance(kind, str) or not kind.startswith(PREFIX) or not isinstance(data, dict):
            continue
        key = (kind, value.get("seq"), canonical({k: data.get(k) for k in IDENTITIES.values()}))
        stamp = None
        if counts[key] == 1:
            matches = [(v, r) for v, r in observations
                       if v.get("episode") == episode and v.get("sessionId") in sessions
                       and v.get("plugin_type") == kind
                       and ("seq" not in value or (type(v.get("seq")) is int and v["seq"] == value["seq"]))
                       and all(v.get(out) == data.get(native) for out, native in IDENTITIES.items())]
            if len(matches) == 1:
                stamp = _clock(*matches[0])
            elif not matches and value.get("episode") == episode:
                stamp = _clock(value, ref)
        plugins.append({"kind": kind[len(PREFIX):], "data": data, "ref": ref,
                        "index": index, "clock": stamp})
    return plugins


def _decoded(value, purpose):
    """Select public structured Decisions answers, never response/reasoning text."""
    if not isinstance(value, dict) or not isinstance(value.get("answers"), list):
        return None
    answers = value["answers"]
    names = ({"must_stop", "fault_category", "evidence_insufficient_or_corrupt"}
             if purpose == "system1-monitor" else {"admit_candidate", "admission_outcome"})
    if len(answers) != len(names) or any(not isinstance(a, dict) for a in answers):
        return None
    if {a.get("name") for a in answers} != names:
        return None
    result = {}
    for answer in answers:
        name = answer["name"]
        choices = FAULTS if name == "fault_category" else ADMISSION_OUTCOMES if name == "admission_outcome" else None
        if choices is not None:
            if answer.get("type") != "choice" or answer.get("choice") not in choices:
                return None
            result[name] = answer["choice"]
        else:
            probability = answer.get("probability")
            if (answer.get("type") != "predicate" or type(probability) not in (int, float)
                    or not math.isfinite(probability) or not 0 <= probability <= 1):
                return None
            result[name] = probability
    return result


def _inferences(plugins):
    pairs = []
    for start in plugins:
        d = start["data"]
        if (start["kind"] != "inference-start" or not _id(d.get("inferenceId"))
                or not _id(d.get("runId"))
                or d.get("purpose") not in {"system1-monitor", "system1-admission"}
                or (d.get("config") or {}).get("provider") != "openai-decisions"):
            continue
        same = [p for p in plugins if p["data"].get("inferenceId") == d["inferenceId"]]
        end = _one([p for p in same if p["kind"] == "inference-end"])
        if not end or len([p for p in same if p["kind"] == "inference-start"]) != 1:
            continue
        e = end["data"]
        if (end["index"] <= start["index"] or e.get("provider") != "openai-decisions"
                or any(e.get(k) != d[k] for k in ("runId", "inferenceId", "purpose"))
                or e.get("status") not in {"completed", "aborted", "error"}):
            continue
        decoded = _decoded(e.get("rawDecision"), d["purpose"])
        if e["status"] == "completed" and decoded is None:
            continue
        pairs.append({"start": start, "end": end, "decoded": decoded,
                      "run_id": d["runId"], "inference_id": d["inferenceId"], "purpose": d["purpose"]})
    return pairs


def _serial_trace(rows):
    """Verify serial root/nested tool execution per (sessionId, agentId).

    Parallel Code Evolution subagents execute `structured_output` on their own
    sessionId/agentId while the root agent's `run_code` is open; scoping by
    owner preserves strict serial root enforcement for each agent without
    falsely invalidating full-stack traces.
    """
    current = {}
    starts, ends, results = {}, set(), set()
    for value, _ in rows:
        kind, call = value.get("event"), value.get("callId")
        if kind not in {"tools/execute-start", "tools/execute-end", "tools/result"}:
            continue
        if not _id(call) or type(value.get("nested")) is not bool:
            return False
        owner = (value.get("sessionId"), value.get("agentId"))
        if kind == "tools/execute-start":
            if call in starts:
                return False
            starts[call] = value
            if not value["nested"]:
                if owner in current:
                    return False
                current[owner] = call
            elif owner not in current:
                return False
        else:
            start = starts.get(call)
            if not start or any(value.get(k) != start.get(k) for k in ("name", "nested", "sessionId", "agentId")):
                return False
            seen = ends if kind == "tools/execute-end" else results
            if call in seen:
                return False
            seen.add(call)
            if kind == "tools/execute-end" and not value["nested"]:
                if current.get(owner) != call:
                    return False
                del current[owner]
    return set(starts) == ends == results and not current


def _pose(value):
    state = value.get("state") if isinstance(value, dict) else None
    if not isinstance(state, dict):
        return {}
    return {key: coords for key, size in POSE_FIELDS.items()
            if isinstance(coords := state.get(key), list) and len(coords) == size
            and all(type(v) in (int, float) and math.isfinite(v) for v in coords)}


def _native_arguments(name, arguments, instruction, *, bridge=False):
    """Reproduce the adapter's normalization, not arbitrary subset matching."""
    if name not in DEFAULTS or not isinstance(arguments, dict):
        return None
    defaults = DEFAULTS[name]
    coordinate = COORDINATES.get(name)
    allowed = set(defaults) | ({coordinate[0]} if coordinate else set())
    if bridge and name in RLDX:
        # _skill_kwargs emits every field, already typed. Missing native data
        # must never be repaired from defaults intended for the nested request.
        allowed.add("prompt")
        if (set(arguments) != allowed or not isinstance(instruction, str) or not instruction.strip()
                or arguments["prompt"] != instruction or type(arguments["force_reset"]) is not bool):
            return None
        if any(type(arguments[key]) is not int or arguments[key] < 1
               for key in ("max_chunks", "n_action_steps", "settle_patience")):
            return None
        for key in ("base_clip", "settle_eps"):
            value = arguments[key]
            if key == "base_clip" and value is None:
                continue
            if type(value) is not float or not math.isfinite(value) or value <= 0:
                return None
        return arguments
    if set(arguments) - allowed:
        return None
    result = {**defaults, **arguments}
    try:
        for key, default in defaults.items():
            value = result[key]
            if key == "gripper" and default == "hold" and value in (None, "hold"):
                result[key] = "hold"
            elif key == "force_reset":
                result[key] = bool(value)
            elif key == "base_clip" and value is None:
                result[key] = None
            elif type(default) is int:
                result[key] = int(value)
            else:
                result[key] = float(value)
                if not math.isfinite(result[key]):
                    return None
        if coordinate:
            key, size = coordinate
            values = result.get(key)
            if not isinstance(values, list) or len(values) not in ({2, 3} if name == "navigate_to" else {size}):
                return None
            result[key] = [float(v) for v in values[:size]]
            if not all(math.isfinite(v) for v in result[key]):
                return None
    except (ValueError, TypeError, OverflowError):
        return None
    if name in RLDX:
        if not isinstance(instruction, str) or not instruction.strip():
            return None
        result["prompt"] = instruction
    return result


def _call_payload(call, by_ref):
    result = by_ref.get(call.get("result_ref"), {}).get("result") or {}
    candidates = []
    if isinstance(result.get("structuredContent"), dict):
        candidates.append(result["structuredContent"])
    for text in texts(result):
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            candidates.append(value)
    return candidates[0] if candidates and all(v == candidates[0] for v in candidates) else {}


def _host_rejected(call, by_ref):
    payload = _call_payload(call, by_ref)
    error = payload.get("error")
    return (isinstance(error, str) and error.startswith(("ValueError:", "TypeError:"))
            and "value" not in payload and "system1_snapshot" not in payload)


def _macro_result(action, call, by_ref, instruction, profile):
    """Native Skill projection + absolute bridge step; never a macro-name claim."""
    if (not isinstance(profile, dict) or set(profile) != {"model_manifest_sha256", "max_chunks",
            "action_steps_per_chunk", "settle_patience"}
            or not isinstance(profile.get("model_manifest_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", profile["model_manifest_sha256"]) is None
            or any(type(profile.get(k)) is not int or profile[k] != v for k, v in
                   (("max_chunks", 40), ("action_steps_per_chunk", 8), ("settle_patience", 999)))):
        return None
    raw = by_ref.get(action["end_ref"], {}).get("value") or {}
    log = raw.get("log") or {}
    if not isinstance(log, dict) or not ("command" in log or "tool" in log):
        return None
    if "command" in log:
        expected_command = {"action": call["name"], **action["arguments"]}
        if not isinstance(log["command"], dict) or canonical(log["command"]) != canonical(expected_command):
            return None
    native = log.get("result")
    payload = _call_payload(call, by_ref)
    value = payload.get("value", payload)
    if (call.get("is_error") is not False or payload.get("error") or action.get("error")
            or type(raw.get("step")) is not int or raw["step"] < 1
            or log.get("tool", call["name"]) != call["name"] or not isinstance(native, dict)
            or not isinstance(value, dict)):
        return None
    chunks, steps, limit = (native.get(k) for k in ("chunks", "steps_applied", "effective_max_chunks"))
    if (type(chunks) is not int or not 0 < chunks <= profile["max_chunks"]
            or type(steps) is not int or not 0 < steps <= chunks * profile["action_steps_per_chunk"]
            or type(limit) is not int or limit != profile["max_chunks"]
            or native.get("status") not in {"cap", "success", "settled"}
            or native.get("effective_prompt", instruction) != instruction):
        return None
    expected = {"status": native["status"], "chunks_used": chunks, "steps_applied": steps,
                "max_chunks": limit, "instruction": instruction,
                "base_clip": native.get("base_clip", action["arguments"].get("base_clip"))}
    if any(value.get(key) != item for key, item in expected.items()):
        return None
    return {"steps_applied": steps, "chunks": chunks, "effective_max_chunks": limit,
            "arguments_sha256": hashlib.sha256(canonical(action["arguments"]).encode()).hexdigest(),
            "result_sha256": hashlib.sha256(canonical(native).encode()).hexdigest(),
            "rldx_profile": profile}


def _physical(trace, bridge, initial, initial_ref, sources, profile=None, profile_refs=()):
    roots, nested, verdicts, feedback = execution_trace(trace)
    actions, diagnostics = bridge_actions(bridge, physical_state(initial))
    calls = [n for n in nested if n["name"] in MOTIONS]
    by_ref = {r: v for v, r in trace + bridge}
    instruction = initial.get("task_language")
    matched, cursor = [], 0
    aligned = _serial_trace(trace) and not diagnostics and bool(actions)
    if aligned:
        for call in calls:
            expected = _native_arguments(call["name"], call["arguments"], instruction)
            action = actions[cursor] if cursor < len(actions) else None
            if (action and expected is not None and action["name"] == call["name"]
                    and _native_arguments(action["name"], action["arguments"], instruction, bridge=True) == expected):
                matched.append((action, call))
                cursor += 1
            elif not _host_rejected(call, by_ref):
                aligned = False
                break
        aligned = aligned and cursor == len(actions)
    prior, prior_step, prior_ref = _pose(initial), initial.get("step"), initial_ref
    observations = {}
    for value, ref in bridge:
        if value.get("event") != "tool_end":
            continue
        raw = value.get("value")
        pose = _pose(raw)
        if not pose:
            continue
        shared = prior.keys() & pose.keys()
        changed = sorted(k for k in shared if prior[k] != pose[k])
        step = raw.get("step")
        known = bool(shared) and type(step) is int and type(prior_step) is int and step > prior_step
        observations[ref] = {"motion_observed": bool(changed) if known else None,
                             "changed_state_fields": changed if known else [], "before_ref": prior_ref}
        prior, prior_step, prior_ref = pose, step, ref
    joined = []
    if aligned:
        for action, call in matched:
            root = roots.get(call["root_call_id"], {})
            start = _clock(by_ref.get(call.get("start_ref"), {}), call.get("start_ref"))
            end = _clock(by_ref.get(call.get("end_ref"), {}), call.get("end_ref"))
            a, b = _ns(action.get("started_monotonic_ns")), _ns(action.get("ended_monotonic_ns"))
            root_a, root_b = _ns(root.get("start_monotonic_ns")), _ns(root.get("end_monotonic_ns"))
            if (not start or not end or root_a is None or root_b is None or a is None or b is None
                    or not root_a <= start["ns"] < end["ns"] <= root_b or not a < b):
                continue
            macro = _macro_result(action, call, by_ref, instruction, profile) if call["name"] in RLDX else None
            if call["name"] in RLDX and macro is None:
                continue
            observed = observations.get(action["end_ref"], {})
            identity = {"root_call_id": call["root_call_id"], "name": call["name"]}
            host = {**identity, "call_id": call["call_id"], "start_ns": start["ns"], "end_ns": end["ns"],
                    "clock": HOST_CLOCK, "raw_sources": sources.refs(call["start_ref"], call["end_ref"], call.get("result_ref"))}
            physical = {**identity, "action_call_id": call["call_id"], "start_ns": a, "end_ns": b,
                        "clock": BRIDGE_CLOCK, "native_step": action.get("step"),
                        "raw_sources": sources.refs(action["begin_ref"], action["end_ref"], observed.get("before_ref"))}
            if macro is not None:
                physical["rldx_execution"] = macro
                physical["raw_sources"] += sources.refs(*profile_refs)
            if observed.get("motion_observed") is not None:
                physical.update(motion_observed=observed["motion_observed"], changed_state_fields=observed["changed_state_fields"])
            joined.append({"call": call, "bridge": action, "host": host, "physical": physical})
    return roots, nested, verdicts, feedback, joined, by_ref


def _observer_root(source, roots, by_ref):
    """Identity/digest proof chooses the root; temporal enclosure only checks it.

    An admitted executor can be absent from the model's pending tool messages.
    Such older messages have execution_match:null and are not active bindings;
    an explicit false match or conflicting active proof is a contradiction.
    """
    pending = source.get("pending_calls", [])
    if not isinstance(pending, list) or any(not isinstance(p, dict) for p in pending):
        return None
    if any(p.get("execution_match") is not True and p.get("execution_match") is not None for p in pending):
        return None
    proofs = [p for p in pending if p.get("execution_match") is True]
    if len(proofs) > 1:
        return None
    program = source.get("executor_program")
    if "executor_program" in source:
        if (not isinstance(program, dict) or program.get("origin") != "system1-admission"
                or program.get("source") != "active tools/execute + session/event"
                or type(program.get("active_root_count")) is not int or program["active_root_count"] != 1
                or not _id(program.get("run_id"))):
            return None
        entered, observed = _ns(program.get("started_monotonic_ns")), _ns(source.get("monotonic_ns"))
        if entered is None or observed is None or entered > observed:
            return None
        proofs.append(program)
    elif len(pending) != 1:
        return None
    if not proofs or not all(_id(p.get("call_id")) for p in proofs):
        return None
    call_ids = {p["call_id"] for p in proofs}
    root = roots.get(next(iter(call_ids))) if len(call_ids) == 1 else None
    if not root:
        return None
    native = by_ref[root["start_ref"]]
    try:
        _, hashes = executor_argument_identity(native.get("arguments"))
    except (TypeError, ValueError, UnicodeError):
        return None
    for proof in proofs:
        exact_keys = ("arguments_sha256", "code_sha256") if proof.get("origin") == "system1-admission" else ("code_sha256",)
        if (proof.get("name") != native.get("name")
                or proof.get("arguments_json_sha256") != hashes["arguments_json_sha256"]
                or any(key in proof and proof[key] != hashes[key] for key in exact_keys)):
            return None
    return root


def _monitor_joins(pairs, contexts, roots, nested, verdicts, joined, by_ref):
    result = {}
    for pair in pairs:
        if pair["purpose"] != "system1-monitor" or pair["end"]["data"]["status"] != "completed":
            continue
        source = _one([(v, r) for v, r in contexts if v.get("event") == "source"
                       and v.get("run_id") == pair["run_id"] and v.get("inference_id") == pair["inference_id"]
                       and v.get("purpose") == "system1-monitor"])
        if source is None:
            continue
        value, ref = source
        stamp = _clock(value, ref)
        if not stamp:
            continue
        root = _observer_root(value, roots, by_ref)
        if not root:
            continue
        active = [r for r in roots.values() if _ns(r.get("start_monotonic_ns")) is not None
                  and _ns(r.get("end_monotonic_ns")) is not None
                  and int(r["start_monotonic_ns"]) <= stamp["ns"] <= int(r["end_monotonic_ns"])
                  and r.get("session_id") == value.get("session_id")
                  and by_ref[r["start_ref"]].get("agentId") == value.get("agent_id")]
        if len(active) != 1 or active[0]["call_id"] != root["call_id"]:
            continue
        step = (value.get("current") or {}).get("step")
        action = _one([a for a in joined if a["call"]["root_call_id"] == root["call_id"]
                       and type(step) is int and a["bridge"].get("step") == step])
        if not action:
            continue
        ordered = [n for n in nested if n["root_call_id"] == root["call_id"] and n["name"] in MOTIONS]
        index = next(i for i, n in enumerate(ordered, 1) if n["call_id"] == action["call"]["call_id"])
        judgment = _one([(v, r) for v, r in contexts if v.get("event") == "judgment"
                         and v.get("agent_id") == value.get("agent_id")
                         and (v.get("entry") or {}).get("run_id") == pair["run_id"]
                         and (v.get("entry") or {}).get("step_index") == index])
        verdict = _one([v for v in verdicts if v["root_call_id"] == root["call_id"] and v["step_index"] == index
                        and tool_name(v["tool"]) == action["call"]["name"] and v["actual_judgment"] is True])
        accepted = _clock(*judgment) if judgment else None
        if (not verdict or not accepted or not stamp["ns"] <= accepted["ns"] <= int(root["end_monotonic_ns"])):
            continue
        match = CAUSE.fullmatch(verdict["cause"])
        decoded = pair["decoded"]
        if (not match or match[1] != decoded["fault_category"]
                or float(match[2]) != decoded["must_stop"]
                or float(match[3]) != decoded["evidence_insufficient_or_corrupt"]
                or (match[4] == "true") != verdict["stop"]):
            continue
        result[pair["inference_id"]] = {"source": stamp, "accepted": accepted, "root": root,
                                        "action": action, "step_index": index, "verdict": verdict}
    return result


def _prewrites(plugins, episode, sources):
    result = []
    for start in plugins:
        d = start["data"]
        if start["kind"] != "prewrite-start" or not _id(d.get("runId")) or not _id(d.get("precedingCallId")):
            continue
        same = [p for p in plugins if p["data"].get("runId") == d["runId"]]
        end = _one([p for p in same if p["kind"] == "prewrite-end"])
        if not end or len([p for p in same if p["kind"] == "prewrite-start"]) != 1 or end["index"] <= start["index"]:
            continue
        candidate = end["data"].get("candidate") or {}
        code = candidate.get("candidateCode")
        wait = _one([p for p in same if p["kind"] == "candidate-wait"])
        inference = _one([p for p in same if p["kind"] == "inference-end" and p["data"].get("purpose") == "system1-prewrite"])
        outcome = "completed" if isinstance(code, str) and bool(code.strip()) else "ended_without_candidate"
        if outcome != "completed":
            status = wait["data"].get("outcome") if wait else None
            outcome = {"aborted": "cancelled", "timeout": "timeout", "no-candidate": "declined", "error": "error"}.get(status, outcome)
            if outcome == "ended_without_candidate" and inference:
                outcome = {"aborted": "cancelled", "error": "error"}.get(inference["data"].get("status"), outcome)
            if outcome == "ended_without_candidate":
                reason = end["data"].get("reason")
                if reason == "Author declined to propose a next program":
                    outcome = "declined"
                elif reason in {"Superseded by a newer root execution", "System 1 admission disposed",
                                "System 1 monitor scope disposed", "Admission scope settled", "Candidate consumed"}:
                    outcome = "cancelled"
        event = sources.event(episode, "prewrite", "异步预写" + ("（已取消）" if outcome == "cancelled" else ""),
                              start["clock"], end["clock"], [p["ref"] for p in (start, end, wait, inference) if p],
                              "native_plugin_event", outcome=outcome, run_id=d["runId"], preceding_call_id=d["precedingCallId"])
        if event:
            if outcome == "completed":
                event["candidate_sha256"] = hashlib.sha256(code.encode()).hexdigest()
            result.append(event)
    return result


def _decisions(pairs, monitors, episode, sources):
    result = []
    for pair in pairs:
        start, end = pair["start"], pair["end"]
        a, b, basis = start["clock"], end["clock"], "native_plugin_event"
        refs = [start["ref"], end["ref"]]
        monitor = monitors.get(pair["inference_id"])
        if (not a or not b) and monitor:
            a, b, basis = monitor["source"], monitor["accepted"], "context_source_to_accepted_judgment"
        status = end["data"]["status"]
        event = sources.event(episode, "decision", "Decisions 接纳判断" if pair["purpose"] == "system1-admission" else "Decisions 动作判断",
                              a, b, refs, basis, run_id=pair["run_id"], inference_id=pair["inference_id"],
                              purpose=pair["purpose"], outcome="cancelled" if status == "aborted" else status,
                              actual_judgment=status == "completed", provider="openai-decisions")
        if event:
            if status == "completed":
                event["decision"] = pair["decoded"]
            if monitor:
                event.update(call_id=monitor["root"]["call_id"], step_index=monitor["step_index"],
                             action_call_id=monitor["action"]["call"]["call_id"])
            result.append(event)
    return result


def _admissions(plugins, pairs, roots, nested, feedback, joined, by_ref, episode, sources):
    result = []
    for dispatch in plugins:
        d = dispatch["data"]
        run, call = d.get("runId"), d.get("callId")
        if dispatch["kind"] != "execution-start" or not _id(run) or not _id(call):
            continue
        same = [p for p in plugins if p["data"].get("runId") == run]
        start = _one([p for p in same if p["kind"] == "prewrite-start"])
        author = _one([p for p in same if p["kind"] == "prewrite-end"])
        admission = _one([p for p in same if p["kind"] == "admission"])
        end = _one([p for p in same if p["kind"] == "execution-end"])
        root = roots.get(call)
        decision = _one([p for p in pairs if p["run_id"] == run and p["purpose"] == "system1-admission"])
        if not all((start, author, admission, end, root, decision)) or len([p for p in plugins if p["kind"] == "execution-start"
                and (p["data"].get("runId") == run or p["data"].get("callId") == call)]) != 1:
            continue
        if not start["index"] < author["index"] < admission["index"] < dispatch["index"] < end["index"]:
            continue
        verdict = admission["data"].get("verdict") or {}
        if (verdict.get("actualJudgment") is not True or verdict.get("admit") is not True
                or verdict.get("evaluator") != "openai-decisions" or decision["end"]["data"]["status"] != "completed"
                or not author["index"] < decision["start"]["index"] < decision["end"]["index"] < admission["index"]
                or _decoded(verdict.get("rawDecision"), "system1-admission") != decision["decoded"]
                or decision["decoded"].get("admission_outcome") != "admit_safe"
                or start["data"].get("precedingCallId") != d.get("precedingCallId")
                or not _id(d.get("precedingCallId")) or d["precedingCallId"] not in roots):
            continue
        results = end["data"].get("results")
        if (end["data"].get("callId") != call or end["data"].get("error")
                or not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict)
                or results[0].get("callId") != call or results[0].get("isError") is not False):
            continue
        root_raw = by_ref[root["start_ref"]]
        root_result = _one([(v, r) for r, v in by_ref.items() if v.get("event") == "tools/result"
                            and v.get("callId") == call and v.get("nested") is False])
        if (not root_result or (root_result[0].get("result") or {}).get("isError") is True
                or any(f["root_call_id"] == call and f["stopped_early"] for f in feedback)
                or root["name"] != "run_code" or root_raw.get("name") != d.get("name")):
            continue
        candidate = author["data"].get("candidate") or {}
        code = candidate.get("candidateCode")
        if not isinstance(code, str) or not code.strip():
            continue
        expected = {"code": code, **({"description": candidate["description"]} if "description" in candidate else {})}
        try:
            dispatched, hashes = executor_argument_identity(d.get("arguments"))
            executed, native_hashes = executor_argument_identity(root_raw.get("arguments"))
        except (TypeError, ValueError, UnicodeError):
            continue
        if dispatched != expected or executed != expected or hashes["code_sha256"] != native_hashes["code_sha256"]:
            continue
        calls = [n for n in nested if n["root_call_id"] == call and n["name"] in MOTIONS]
        actions = [a for a in joined if a["call"]["root_call_id"] == call]
        if (not calls or len(actions) != len(calls) or any(a["bridge"].get("error") or a["call"].get("is_error") is True for a in actions)):
            continue
        moving = [a for a in actions if a["physical"].get("motion_observed") is True]
        a = _clock(root_raw, root["start_ref"])
        b = _clock(by_ref.get(root.get("end_ref"), {}), root.get("end_ref"))
        if not moving or not a or not b or a["ns"] >= b["ns"]:
            continue
        predecessor = roots[d["precedingCallId"]]
        preceding_end = _ns(predecessor.get("end_monotonic_ns"))
        if (preceding_end is None or preceding_end > a["ns"]
                or predecessor.get("session_id") != root.get("session_id")):
            continue
        chronology = [p["clock"] for p in (start, author, decision["start"], decision["end"], admission, dispatch)
                      if p["clock"]]
        observed_times = [stamp["ns"] for stamp in chronology]
        if (observed_times != sorted(observed_times) or any(ns > a["ns"] for ns in observed_times)
                or end["clock"] and end["clock"]["ns"] < b["ns"]):
            continue
        refs = [p["ref"] for p in (start, author, admission, dispatch, end, decision["start"], decision["end"])]
        refs += [root["start_ref"], root["end_ref"], root_result[1]]
        refs += [stamp["ref"] for stamp in chronology]
        refs += [predecessor["start_ref"], predecessor["end_ref"]]
        if end["clock"]:
            refs.append(end["clock"]["ref"])
        refs += [ref for action in actions for ref in (action["call"]["start_ref"], action["call"]["end_ref"],
                 action["call"].get("result_ref"), action["bridge"]["begin_ref"], action["bridge"]["end_ref"])]
        event = sources.event(episode, "admit", "接纳并执行候选动作", a, a, refs, "canonical_execution_started",
                              outcome="admitted", run_id=run, call_id=call, preceding_call_id=d["precedingCallId"],
                              actual_judgment=True, execution_completed=True, code_sha256=hashes["code_sha256"],
                              arguments_json_sha256=hashes["arguments_json_sha256"],
                              action_call_ids=[x["call"]["call_id"] for x in moving],
                              executed_action_call_ids=[x["call"]["call_id"] for x in actions],
                              action_spans=[x["host"] for x in moving], independent_physical_actions=[x["physical"] for x in moving],
                              execution_span={"start_ns": a["ns"], "end_ns": b["ns"], "clock": HOST_CLOCK,
                                              "raw_sources": sources.refs(root["start_ref"], root["end_ref"], root_result[1])},
                              decision_evidence={"inference_id": decision["inference_id"], "provider": "openai-decisions",
                                                 "decision": decision["decoded"], "raw_sources": sources.refs(admission["ref"], decision["end"]["ref"])})
        result.append(event)
    return result


def _stops(pairs, monitors, feedback, by_ref, episode, sources):
    result = []
    for pair in pairs:
        monitor = monitors.get(pair["inference_id"])
        if not monitor or monitor["verdict"]["stop"] is not True:
            continue
        root, action = monitor["root"], monitor["action"]
        report = _one([f for f in feedback if f["root_call_id"] == root["call_id"]
                       and f["stopped_early"] and f["actual_judgment"]])
        if not report:
            continue
        raw = by_ref.get(report["ref"], {})
        statuses = [line for block in texts(raw.get("result")) if "[System 1 Monitor]" in block
                    for line in block.splitlines() if line.startswith("status:")]
        if statuses != ["status: stopped_early (actual_judgment=true)"]:
            continue
        stamp = _clock(raw, report["ref"])
        if not stamp or stamp["ns"] < monitor["accepted"]["ns"]:
            continue
        decision = pair["decoded"]
        refs = [pair["start"]["ref"], pair["end"]["ref"], monitor["source"]["ref"], monitor["accepted"]["ref"],
                root["start_ref"], root["end_ref"], report["ref"], action["call"]["start_ref"], action["call"]["end_ref"],
                action["bridge"]["begin_ref"], action["bridge"]["end_ref"]]
        event = sources.event(episode, "early_stop", "Decisions 提前停止执行", stamp, stamp, refs,
                              "native_executor_stopped_early_feedback", outcome="stopped", run_id=pair["run_id"],
                              call_id=root["call_id"], action_call_id=action["call"]["call_id"], step_index=monitor["step_index"],
                              native_step=action["bridge"].get("step"), actual_judgment=True, stopped_early=True,
                              cause=decision["fault_category"], action_span=action["host"], physical_primitive=action["physical"],
                              native_stop_evidence={"status": "stopped_early", "actual_judgment": True,
                                                    "feedback_observed_ns": stamp["ns"], "clock": HOST_CLOCK,
                                                    "raw_sources": sources.refs(report["ref"], root["end_ref"])},
                              decision_evidence={"inference_id": pair["inference_id"], "run_id": pair["run_id"],
                                                 "provider": "openai-decisions", "decision": decision,
                                                 "source_observed_ns": monitor["source"]["ns"],
                                                 "accepted_judgment_ns": monitor["accepted"]["ns"], "clock": HOST_CLOCK,
                                                 "raw_sources": sources.refs(pair["start"]["ref"], pair["end"]["ref"],
                                                                             monitor["source"]["ref"], monitor["accepted"]["ref"])})
        result.append(event)
    return result


def collect_t1(run_root: Path) -> list[dict]:
    """Return only measured T1 records; no success, recovery or film claim."""
    root = Path(run_root).resolve()
    evidence = Evidence()
    episode_path = root / "host" / "episode.json"
    metadata = evidence.load(episode_path)
    episode = metadata.get("episode")
    if not _id(episode):
        if evidence.errors:
            raise ValueError("Invalid T1 episode evidence")
        return []
    _, native, _ = load_events(root / "host", evidence)
    trace = evidence.load(root / "host" / "trace.jsonl", lines=True)
    contexts = evidence.load(root / "host" / "context-proof.jsonl", lines=True)
    bridge = evidence.load(root / "sim" / "bridge.jsonl", lines=True)
    initial_path = root / "host" / "initial.json"
    initial_doc = evidence.load(initial_path)
    if evidence.errors:
        raise ValueError("Malformed T1 evidence: " + ", ".join(sorted({e["path"] for e in evidence.errors})))
    # Never align a different episode's primitive or observation by temporal proximity.
    trace = [(v, r) for v, r in trace if v.get("episode") == episode]
    contexts = [(v, r) for v, r in contexts if v.get("episode") == episode
                and v.get("schema") == "pyrualean-context-source-v1"]
    bridge = [(v, r) for v, r in bridge if v.get("episode") == episode]
    native = [(v, r) for v, r in native if isinstance(v, dict) and v.get("episode", episode) == episode]
    sources = _Sources(evidence)
    plugins = _plugins(native, trace, episode)
    pairs = _inferences(plugins)
    initial = initial_doc.get("initial") or {}
    if initial_doc.get("episode") != episode:
        initial = {}
    initial_ref = str(initial_path) + "#/initial" if initial else None
    profile, profile_refs = None, ()
    if metadata.get("no_vla") is False:
        candidate = metadata.get("rldx_profile")
        boot = _one([(v, r) for v, r in bridge if v.get("event") == "boot_begin"])
        environment = {"RLDX_MAX_CHUNKS": "40", "RLDX_ACTION_STEPS_PER_CHUNK": "8", "RLDX_SETTLE_PATIENCE": "999"}
        if (isinstance(candidate, dict) and initial_doc.get("no_vla") is False
                and initial_doc.get("primitives") == "full" and initial_doc.get("vla_enabled") is True
                and initial_doc.get("rldx_profile") == candidate and boot
                and boot[0].get("no_vla") is False and boot[0].get("rldx_profile") == candidate
                and boot[0].get("rldx_environment") == environment):
            profile = candidate
            profile_refs = (str(episode_path) + "#", str(initial_path) + "#", boot[1])
    roots, nested, verdicts, feedback, joined, by_ref = _physical(
        trace, bridge, initial, initial_ref, sources, profile, profile_refs)
    monitors = _monitor_joins(pairs, contexts, roots, nested, verdicts, joined, by_ref)
    events = _prewrites(plugins, episode, sources) + _decisions(pairs, monitors, episode, sources)
    events += _admissions(plugins, pairs, roots, nested, feedback, joined, by_ref, episode, sources)
    events += _stops(pairs, monitors, feedback, by_ref, episode, sources)
    return sorted(events, key=lambda e: (e["start_ns"], e["end_ns"], e["kind"], e.get("run_id", "")))
