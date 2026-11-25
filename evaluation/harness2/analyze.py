"""Aggregate observed harness2 episode evidence without inventing missing metrics.

Input roots are only explicit new experiment directories. Gateway ledgers are
explicit paths and requests join by episode headers, never by prior fleet state.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


def jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values, probability):
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered)-1)*probability
    lo, hi = math.floor(at), math.ceil(at)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(at-lo)


def sum_known(values):
    return sum(values) if values and all(value is not None for value in values) else None


def interval_union_ms(intervals):
    result = 0
    end = None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            result += stop-start
        elif stop > end:
            result += stop-end
        end = max(end or stop, stop)
    return result


def summarize_episode(path, gateway_requests, bridge_events, adjudications):
    row = json.loads(path.read_text())
    root = path.parent
    trace = jsonl(root / "trace.jsonl")
    native_path = root / "control" / "host-result.json"
    native = json.loads(native_path.read_text()) if native_path.exists() else {}
    events = (native.get("run_result") or {}).get("events", [])
    # Native custom System1 events are durable; unavailable remains unavailable.
    event_counts = Counter(event.get("type") for event in events)
    forks = [event for event in trace if event.get("event") == "subagent/start"]
    fork_ends = {event["runId"]: event for event in trace if event.get("event") == "subagent/end"}
    fork_ids = {event["id"] for event in forks}
    requests = gateway_requests.get(row["episode"], [])
    sessions = defaultdict(list)
    for request in requests:
        attribution = request.get("attribution", {})
        role = attribution.get("x-pyrua-role")
        session = attribution.get("x-dsh-session-id")
        role = role or ("code-evolution-fork" if session in fork_ids else "main")
        sessions[role].append(request)
    costs = {}
    for role, calls in sessions.items():
        results = [call.get("result") or {} for call in calls]
        costs[role] = dict(requests=len(calls),
                           completed=sum(item.get("status") == "completed" for item in results),
                           prompt_tokens=sum_known([(item.get("usage") or {}).get("prompt_tokens") for item in results]),
                           completion_tokens=sum_known([(item.get("usage") or {}).get("completion_tokens") for item in results]),
                           api_equivalent_usd=sum_known([item.get("api_equivalent_usd") for item in results]),
                           known_api_equivalent_usd=sum(item["api_equivalent_usd"] for item in results if item.get("api_equivalent_usd") is not None),
                           image_inputs=sum(call.get("images", 0) for call in calls),
                           actual_charge_usd=None,
                           missing_usage=sum(item.get("usage") is None for item in results))
    stream_starts, stream_intervals, tool_starts, action_intervals = {}, [], {}, []
    root_tool_starts = {}
    for event in trace:
        kind = event.get("event")
        if kind == "agent/assistant-stream":
            frame = event["frame"]
            if event.get("sessionId") in fork_ids:
                continue
            if frame["type"] == "start":
                stream_starts[frame["attemptId"]] = event["at"]
            if frame["type"] == "end" and frame["attemptId"] in stream_starts:
                stream_intervals.append((stream_starts.pop(frame["attemptId"]), event["at"]))
        elif kind == "tools/execute-start":
            if event.get("nested"):
                tool_starts[event["callId"]] = (event["at"], event["name"])
            else:
                root_tool_starts[event["callId"]] = event["at"]
        elif kind == "tools/execute-end" and event.get("callId") in tool_starts:
            start, name = tool_starts.pop(event["callId"])
            action_intervals.append((start, event["at"]))
    fork_intervals = [(start["at"], fork_ends[start["runId"]]["at"])
                      for start in forks if start["runId"] in fork_ends]
    concurrency = []
    for start, end in fork_intervals:
        concurrency.extend([(start, 1), (end, -1)])
    active = peak = 0
    for _, delta in sorted(concurrency):
        active += delta
        peak = max(peak, active)
    early = 0
    for start in forks:
        if any(begin <= start["at"] < end for begin, end in stream_intervals):
            early += 1
    admissions = [event.get("data", {}) for event in events
                  if event.get("type") == "plugin:dsh-ptc-system1/admission"]
    admission_verdicts = [item.get("verdict", {}) for item in admissions]
    observed_stops = []
    for event in trace:
        if event.get("event") != "tools/result" or event.get("nested"):
            continue
        for block in (event.get("result") or {}).get("content", []):
            if (block.get("type") == "text" and "[System 1 Monitor]" in block.get("text", "")
                    and "status: stopped_early" in block.get("text", "")):
                observed_stops.append(block["text"])
    audit_records = []
    code_repo = Path(row.get("code_repository", root / "workspace" / ".code-evolution"))
    if code_repo.exists():
        for audit in (code_repo / ".evolution-audit").glob("*.json"):
            audit_records.append(json.loads(audit.read_text()))
    materialized_events = [event for event in events
                           if event.get("type") == "plugin:dsh-code-evolution/materialized"]
    materialized = [event.get("data", {}) for event in materialized_events]
    reused = sum(len(item.get("reused", [])) for item in materialized)
    implemented = sum(len(item.get("implemented", [])) for item in materialized)
    improved = sum(len(item.get("improved", [])) for item in materialized)
    previous_modules = row.get("repository_before", {})
    cross_episode_reused = sum(identifier.rsplit(".", 1)[0] in previous_modules
                               for item in materialized for identifier in item.get("reused", []))
    wait_windows = []
    for event in materialized_events:
        begin = root_tool_starts.get(event.get("data", {}).get("callId"))
        end = event.get("time")
        if begin is not None and isinstance(end, (int, float)) and end >= begin:
            wait_windows.append((begin, end))
    intersections = [(max(a, c), min(b, d)) for a, b in wait_windows for c, d in fork_intervals
                     if max(a, c) < min(b, d)]
    exposed_child_ms = (interval_union_ms(intersections)
                        if materialized_events and len(wait_windows) == len(materialized_events) else None)
    backend = bridge_events.get(row["episode"])
    tool_ends = [event for event in backend or [] if event.get("event") == "tool_end"]
    motion_names = {"move_to", "move_delta", "rotate_pitch", "set_gripper", "release", "scripted_grasp", "navigate_to", "move_base"}
    motions = [event for event in tool_ends if event.get("name") in motion_names]
    usage_counts, completed_counts = Counter(), Counter()
    journals = row.get("runtime_usage_new", [])
    complete_meter = bool(journals) and all(j.get("coverage") == "complete" and isinstance(j.get("completedCounts"), dict) for j in journals)
    for journal in journals:
        usage_counts.update(journal.get("counts", {}))
        if isinstance(journal.get("completedCounts"), dict):
            completed_counts.update(journal["completedCounts"])
    unchanged = {module: digest for module, digest in previous_modules.items()
                 if row.get("repository_after", {}).get(module) == digest}
    versioned_reuse = [{"function": identifier, "module_sha256": unchanged[identifier.rsplit(".", 1)[0]], "invocations": count,
                        "completed": completed_counts[identifier] if complete_meter else None}
                       for identifier, count in sorted(usage_counts.items()) if identifier.rsplit(".", 1)[0] in unchanged]
    reused_invocations = sum(item["invocations"] for item in versioned_reuse)
    all_invocations = sum(usage_counts.values())
    reviews = adjudications.get(row["episode"], [])
    eligible_stops = sum("actual_judgment=true" in text for text in observed_stops)
    fallback_stops = sum("actual_judgment=false" in text for text in observed_stops)
    valid_stops = sum(item.get("classification") == "valid_stop" for item in reviews)
    false_stops = sum(item.get("classification") == "false_alarm" for item in reviews)
    unresolved_stops = max(0, eligible_stops-valid_stops-false_stops)
    row.update(
        model=costs, model_request_count=len(requests),
        api_equivalent_usd=sum_known([item["api_equivalent_usd"] for item in costs.values()]),
        known_api_equivalent_usd=sum(item["known_api_equivalent_usd"] for item in costs.values()),
        startup_verified=(native.get("policy") or {}).get("startup_verified") is True,
        fork_stop_reasons=dict(Counter(item.get("stopReason") for item in fork_ends.values())),
        actual_charge_usd=None, forks_started=len(forks), forks_settled=len(fork_ends),
        forks_started_during_main_stream=early, peak_fork_concurrency=peak,
        main_decode_ms=interval_union_ms(stream_intervals) if stream_intervals else None,
        robot_rpc_ms=interval_union_ms(action_intervals) if action_intervals else None,
        simulator_recorded_tool_count=len(tool_ends) if backend is not None else None,
        simulator_motion_count=len(motions) if backend is not None else None,
        simulator_tool_wall_ms=sum(event["elapsed_s"]*1000 for event in tool_ends) if backend is not None else None,
        simulation_execution_ms=sum(event["elapsed_s"]*1000 for event in motions) if backend is not None else None,
        primitive_execution_ms=sum(event["primitive_elapsed_s"]*1000 for event in motions if event.get("primitive_elapsed_s") is not None) if backend is not None else None,
        fork_work_ms=sum(end-start for start, end in fork_intervals) if fork_intervals else 0,
        exposed_materialization_ms=sum_known([item.get("waitMs") for item in materialized]),
        exposed_fork_wait_ms=exposed_child_ms,
        exposed_fork_wait_method="Union of actual fork lifetimes intersected with root tools/execute to materialized intervals; unavailable when joins are missing",
        materialized_programs=len(materialized), streaming_handoffs=sum(item.get("handoff") is True for item in materialized),
        reused_functions=reused, implemented_functions=implemented, improved_functions=improved,
        function_reuse_rate=reused/(reused+implemented+improved) if reused+implemented+improved else None,
        admission_decisions=len(admission_verdicts),
        admission_hits=sum(verdict.get("admit") is True for verdict in admission_verdicts),
        actual_admission_judgments=sum(verdict.get("actualJudgment") is True for verdict in admission_verdicts),
        early_stop_feedback_count=len(observed_stops),
        early_stop_actual_judgments=eligible_stops, host_fallback_stops=fallback_stops,
        effective_early_stops=valid_stops, false_early_stops=false_stops, unresolved_early_stops=unresolved_stops,
        effective_early_stop_fraction=valid_stops/eligible_stops if eligible_stops and not unresolved_stops else None,
        effective_early_stop_bounds=[valid_stops/eligible_stops, (valid_stops+unresolved_stops)/eligible_stops] if eligible_stops else None,
        classified_only_effective_fraction=valid_stops/(valid_stops+false_stops) if valid_stops+false_stops else None,
        stop_adjudications=reviews,
        cross_episode_reused_functions=cross_episode_reused,
        runtime_function_invocations=all_invocations if "runtime_usage_new" in row else None,
        runtime_function_completions=sum(completed_counts.values()) if complete_meter else None,
        cross_episode_completed_hits=sum(item["completed"] for item in versioned_reuse) if complete_meter else None,
        function_completion_coverage="complete" if complete_meter else "unavailable_or_partial",
        cross_episode_versioned_reuse=versioned_reuse,
        cross_episode_reused_invocations=reused_invocations if "runtime_usage_new" in row else None,
        cross_episode_reuse_rate=reused_invocations/all_invocations if previous_modules and all_invocations else None,
        code_audit_records=len(audit_records),
        native_event_counts=dict(event_counts), trace_events=len(trace),
        evidence_directory=str(root),
    )
    row["evidence_sha256"] = {name: file_sha256(root / name)
        for name in ("episode.json", "initial.json", "trace.jsonl", "calls.jsonl", "command.json", "control/host-result.json")
        if (root / name).is_file()}
    initial_path = root / "initial.json"
    if initial_path.is_file():
        initial = json.loads(initial_path.read_text())
        row["initial_image_sha256"] = {camera: image["sha256"] for camera, image in initial.get("card", {}).get("images", {}).items()}
    row["host_errors"] = [{key: (str(value).splitlines()[0] if key == "message" else value)
                           for key, value in error.items() if key in {"phase", "name", "code", "message"}}
                          for error in row.get("host_errors", [])]
    row.pop("runtime_usage_new", None)
    return row


def aggregate(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[(row["cohort"], row["arm"], row["variant"])].append(row)
    result = []
    for (cohort, arm, variant), rows in sorted(groups.items()):
        walls = [row["policy_wall_s"] for row in rows if row.get("policy_wall_s") is not None]
        results = [row for row in rows if isinstance(row.get("success"), bool)]
        decisions = sum(row["admission_decisions"] for row in rows)
        stopped = sum(row["early_stop_feedback_count"] > 0 for row in rows)
        eligible = sum(row["early_stop_actual_judgments"] for row in rows)
        valid = sum(row["effective_early_stops"] for row in rows)
        false = sum(row["false_early_stops"] for row in rows)
        unresolved = sum(row["unresolved_early_stops"] for row in rows)
        summary = dict(cohort=cohort, arm=arm, variant=variant, attempts=len(rows), episodes=len(rows),
                       environment_outcomes=len(results), unavailable_outcomes=len(rows)-len(results),
                       prestart_infrastructure_refusals=sum(not row["startup_verified"] for row in rows),
                       poststart_failures=sum(row["startup_verified"] and row["status"] not in {"completed", "call_budget", "timeout"} for row in rows),
                       successes=sum(row["success"] for row in results),
                       success_rate=(sum(row["success"] for row in results)/len(rows) if cohort == "scored" else None),
                       success_denominator="all planned attempts (intention-to-treat); unknown is not success",
                       mean_wall_s=statistics.mean(walls) if walls else None, p95_wall_s=quantile(walls, .95),
                       api_equivalent_usd=sum_known([row["api_equivalent_usd"] for row in rows]),
                       known_api_equivalent_usd=sum(row["known_api_equivalent_usd"] for row in rows),
                       forks=sum(row["forks_started"] for row in rows),
                       early_stop_rate=stopped/len(rows),
                       early_stop_eligible=eligible, effective_stops=valid, false_stops=false, unresolved_stops=unresolved,
                       effective_early_stop_fraction=valid/eligible if eligible and not unresolved else None,
                       effective_early_stop_bounds=[valid/eligible, (valid+unresolved)/eligible] if eligible else None,
                       classified_only_effective_fraction=valid/(valid+false) if valid+false else None,
                       actual_admission_judgments=sum(row["actual_admission_judgments"] for row in rows),
                       admission_decisions=decisions,
                       forks_started_during_main_stream=sum(row["forks_started_during_main_stream"] for row in rows),
                       peak_fork_concurrency=max(row["peak_fork_concurrency"] for row in rows),
                       streaming_handoffs=sum(row["streaming_handoffs"] for row in rows),
                       admission_hit_rate=sum(row["admission_hits"] for row in rows)/decisions if decisions else None)
        for field in ("main_decode_ms", "exposed_fork_wait_ms", "exposed_materialization_ms", "simulation_execution_ms", "robot_rpc_ms", "cross_episode_reuse_rate"):
            values = [row[field] for row in rows if row.get(field) is not None]
            summary["mean_"+field] = statistics.mean(values) if values else None
            summary["p95_"+field] = quantile(values, .95)
            summary["n_"+field] = len(values)
        roles = defaultdict(list)
        for row in rows:
            for role, usage in row["model"].items():
                roles[role].append(usage)
        summary["model_by_role"] = {
            role: {"requests": sum(value["requests"] for value in values),
                   "prompt_tokens": sum_known([value["prompt_tokens"] for value in values]),
                   "completion_tokens": sum_known([value["completion_tokens"] for value in values]),
                   "api_equivalent_usd": sum_known([value["api_equivalent_usd"] for value in values]),
                   "known_api_equivalent_usd": sum(value["known_api_equivalent_usd"] for value in values),
                   "image_inputs": sum(value["image_inputs"] for value in values),
                   "missing_usage": sum(value["missing_usage"] for value in values)}
            for role, values in sorted(roles.items())
        }
        result.append(summary)
    return result


def render(data):
    def show(value):
        if value is None:
            return "unavailable"
        return f"{value:.3f}" if isinstance(value, float) else str(value)
    def table(headers, records):
        return ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"] + [
            "| " + " | ".join(show(value) for value in record) + " |" for record in records]
    lines = ["# T1/T2 real no-VLA simulator ablation", "",
             "Only newly launched episodes are included. Success is the simulator predicate, never a model claim. "
             "Scored attempts and controlled diagnostics are separate cohorts. Native PTC rows are shared comparators for T1 and T2, not duplicated independent trials.", "",
             "Codex subscription charges are not observable. Dollar figures are catalog-equivalent token accounting, not invoices. "
             "A known subtotal does not fill in unreported usage from cancelled requests.", ""]
    for cohort in ("scored", "diagnostic"):
        groups = [row for row in data["aggregate"] if row["cohort"] == cohort]
        if not groups:
            continue
        lines += [f"## {cohort.title()} attempts", ""]
        lines += table(["Arm", "Variant", "n (all)", "ITT success", "Mean policy s", "P95 policy s", "Complete catalog $", "Known catalog subtotal $", "Forks", "Early-stop rate", "Admission hits/decisions"],
            [[row["arm"], row["variant"], row["attempts"], row["success_rate"], row["mean_wall_s"], row["p95_wall_s"],
              row["api_equivalent_usd"], row["known_api_equivalent_usd"], row["forks"], row["early_stop_rate"], row["admission_hit_rate"]] for row in groups])
        lines += ["", "### Measured latency components (milliseconds)", "",
                  "Main decode is the observed main assistant-stream interval (including provider latency). "
                  "Child wait is the union of actual fork lifetimes intersected with the admitted root execute→materialized interval. "
                  "Materialization also includes publication, validation and assembly; it is not interchangeable with child wait. "
                  "Simulator motion wall is measured remotely, including observation recording. Components can overlap and must not be added as a serial budget.", ""]
        lines += table(["Arm / variant", "Main mean/P95", "Child wait mean/P95", "Materialization mean/P95", "Simulator motion mean/P95", "Local robot-call mean/P95"],
            [[row["arm"]+" / "+row["variant"]] + [f"{show(row['mean_'+field])} / {show(row['p95_'+field])} (n={row['n_'+field]})"
                for field in ("main_decode_ms", "exposed_fork_wait_ms", "exposed_materialization_ms", "simulation_execution_ms", "robot_rpc_ms")] for row in groups])
        lines += ["", "### Main / monitor / prewrite / admission / fork accounting", ""]
        lines += table(["Arm / variant", "Role", "Requests", "Input tokens", "Output tokens", "Image inputs", "Complete catalog $", "Known subtotal $", "Missing usage"],
            [[row["arm"]+" / "+row["variant"], role, usage["requests"], usage["prompt_tokens"], usage["completion_tokens"],
              usage["image_inputs"], usage["api_equivalent_usd"], usage["known_api_equivalent_usd"], usage["missing_usage"]]
             for row in groups for role, usage in row["model_by_role"].items()])
        lines += ["", "### Branch activation and independently adjudicated stops", ""]
        lines += table(["Arm / variant", "Fork starts during main stream", "Peak fork concurrency", "Streaming handoffs", "Actual admission judgments", "Eligible stops", "Valid / false / unresolved", "Effective fraction", "Bounds", "Warm runtime reuse mean"],
            [[row["arm"]+" / "+row["variant"], row["forks_started_during_main_stream"], row["peak_fork_concurrency"], row["streaming_handoffs"],
              row["actual_admission_judgments"], row["early_stop_eligible"], f"{row['effective_stops']} / {row['false_stops']} / {row['unresolved_stops']}",
              row["effective_early_stop_fraction"], row["effective_early_stop_bounds"], row["mean_cross_episode_reuse_rate"]] for row in groups])
        lines.append("")
    lines += ["## Interpretation limits", "",
              "- Every planned attempt remains in its cohort denominator, including malformed model output and assembly/planner failures. Infrastructure refusals are separately counted, never silently discarded.",
              "- Mean/P95 uses observed launched-policy wall time, including failures. Small n and differing action trajectories do not establish a speedup or statistical significance.",
              "- Zero declarations/forks means the natural policy did not exercise the mechanism. Controlled predeclared-function diagnostics are not task-success evidence.",
              "- Cross-episode runtime reuse requires matching pre/post module digests plus new measured invocation journals. Declaration/catalog reuse is separately reported and is not execution reuse.",
              "- Stop effectiveness retains inconclusive and unreviewed cases in its denominator. The primary fraction is unavailable when unresolved cases remain; bounds and classified-only values remain in JSON.",
              "- No VLA is loaded or exposed. GPU and model-gateway resources are shared; these are not exclusive-resource speed measurements.",
              "- Reviewer-only requests and their costs are separate from episode accounting.", "", "## Pair checks", "", "```json", json.dumps(data["pairs"], indent=2), "```", "",
              "## Per-episode evidence", ""]
    lines += table(["Episode", "Cohort", "Status", "Environment success", "Policy s", "Robot calls / env frames", "Remote tool calls / motions", "Evidence"],
        [[row["episode"], row["cohort"], row["status"], row.get("success"), row.get("policy_wall_s"),
          f"{row.get('robot_calls')} / {row.get('env_steps', (row.get('final_environment') or {}).get('env_steps'))}",
          f"{row['simulator_recorded_tool_count']} / {row['simulator_motion_count']}", row["evidence_directory"]] for row in data["episodes"]])
    lines += ["", "Full sanitized per-episode metrics, role accounting, versioned reuse IDs, error categories, and artifact SHA-256 values are in `metrics.json`. Complete raw traces remain in the private evidence directories above.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--diagnostic-root", type=Path, action="append", default=[])
    parser.add_argument("--gateway-ledger", type=Path, action="append", required=True)
    parser.add_argument("--bridge-ledger", type=Path, action="append", default=[])
    parser.add_argument("--adjudications", type=Path, action="append", default=[])
    parser.add_argument("--case-map", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request_by_id = {}
    for ledger in args.gateway_ledger:
        for row in jsonl(ledger):
            if row.get("type") == "request":
                previous = request_by_id.get(row["id"], {})
                request_by_id[row["id"]] = {**previous, **row}
            elif row.get("type") == "result" and row["id"] in request_by_id:
                request_by_id[row["id"]]["result"] = row
    gateway = defaultdict(list)
    for row in request_by_id.values():
        episode = row.get("attribution", {}).get("x-pyrua-episode")
        if episode:
            gateway[episode].append(row)
    bridge = defaultdict(list)
    for ledger in args.bridge_ledger:
        with ledger.open() as stream:
            for line in stream:
                value = json.loads(line)
                selected = {key: value[key] for key in ("event", "name", "elapsed_s") if key in value}
                selected["primitive_elapsed_s"] = ((value.get("value") or {}).get("log") or {}).get("elapsed_s") if isinstance(value.get("value"), dict) else None
                bridge[value.get("episode")].append(selected)
    case_map = {}
    for source in args.case_map:
        for item in json.loads(source.read_text()):
            if item["case_id"] in case_map and case_map[item["case_id"]] != item["episode"]:
                raise ValueError("Conflicting adjudication case identity")
            case_map[item["case_id"]] = item["episode"]
    reviews = defaultdict(list)
    seen_cases = set()
    for source in args.adjudications:
        for item in jsonl(source):
            if item["case_id"] in seen_cases:
                raise ValueError("Duplicate stop adjudication would inflate its denominator")
            seen_cases.add(item["case_id"])
            reviews[case_map[item["case_id"]]].append(item)
    episodes, seen = [], {}
    for root, diagnostic in [(path, False) for path in args.root] + [(path, True) for path in args.diagnostic_root]:
        for path in sorted(root.glob("*/episode.json")):
            row = summarize_episode(path, gateway, bridge, reviews)
            if row["episode"] in seen:
                if seen[row["episode"]] != row["evidence_sha256"]["episode.json"]:
                    raise ValueError("Conflicting episode identity across evidence roots")
                continue
            seen[row["episode"]] = row["evidence_sha256"]["episode.json"]
            row["cohort"] = "diagnostic" if diagnostic or "smoke" in row["arm"] else "scored"
            episodes.append(row)
    pairs = defaultdict(list)
    for row in episodes:
        if row.get("pair_hash"):
            pairs[(row["task"], row["seed"], row["variant"])].append(row)
    pair_checks = [dict(task=key[0], seed=key[1], variant=key[2], arms=[row["arm"] for row in rows],
                        initial_hashes=sorted({row["pair_hash"] for row in rows}),
                        matched=len({row["pair_hash"] for row in rows}) == 1)
                   for key, rows in sorted(pairs.items())]
    data = dict(schema="pyrualean-harness2-ablation-v1", episodes=episodes,
                aggregate=aggregate(episodes), pairs=pair_checks,
                source_sha256={str(path): file_sha256(path) for path in
                    [*args.gateway_ledger, *args.bridge_ledger, *args.adjudications, *args.case_map]})
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.out / "report.md").write_text(render(data))
    print(json.dumps(data["aggregate"], indent=2))


if __name__ == "__main__":
    main()
