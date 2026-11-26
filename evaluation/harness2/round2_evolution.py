"""Preregistered round-two T2 Stage-B cohorts and non-executing stream check.

Commands:
  protocol                         print the fixed protocol; no dispatch or writes
  run --cohort natural|controlled|all ...   authorized NEW real-simulator episodes
  stream-smoke ...                  10 actual gateway requests, TS/Python 5+5
  report --roots ... --out ...      offline, new evidence-hashed gate report

Stage A authorization is mandatory before either online command. No automatic
retries, old services, historical report updates, or generated-code execution in
the stream check. The smoke uses observed official llm/stream tool schemas, not
an approximation. Its baseline/evolution schema traces may come from independent
new Stage-B episodes; their task outcomes do not affect schema eligibility.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from mechanism import SEEDS, VARIANTS, controlled_prompt, publish_seed


MODEL = "openai-codex/gpt-6-astra"
TASK = "PrepareCoffee"
SEED = 1
MOTIONS = {"move_to", "move_delta", "rotate_pitch", "set_gripper", "release",
           "scripted_grasp", "navigate_to", "move_base"}
WAIT_REDUCTION_MS = 250
WAIT_REDUCTION_FRACTION = 0.10
MAX_ARGUMENT_BYTES = 256 * 1024
REPORT_SCHEMA = "pyrualean-round2-t2-gates-v1"
CHAT_TRANSPORT_POLICY = dict(schema="pyrualean-chat-transport-v1", protocol="sse", max_dispatches=1,
                             retry_policy="block_before_dispatch")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def save(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fresh_output(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("Output must be an absolute, new, out-of-repository directory")
    target = path.resolve()
    source = Path(__file__).resolve().parents[2]
    if target == source or source in target.parents or any((parent / ".git").exists() for parent in (target, *target.parents)):
        raise ValueError("Reports and run artifacts must stay outside every repository")
    if target.exists():
        raise FileExistsError("Never overwrite/resume a cohort; use a new preregistered root")
    return target


def authorization(args) -> dict:
    # Main owns the shared authority. Import lazily: offline readers need no gate.
    from round2_gate import require_stage_b
    return require_stage_b(args.authorization, packages=args.packages,
                           gateway_ready=args.gateway_ready, out=args.out,
                           node=args.node, model_patch=args.model_patch)


def verify_release(packages: Path, manifest: Path, expected: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha256(manifest) != expected:
        raise ValueError("Selected release manifest digest mismatch")
    seen = set()
    for line in manifest.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        relative = Path(filename)
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "packages":
            raise ValueError("Release manifest escapes the package root")
        if filename in seen:
            raise ValueError("Duplicate release manifest path")
        seen.add(filename)
        if sha256(packages.joinpath(*relative.parts[1:])) != digest:
            raise ValueError("Staged package bytes differ from the release manifest")
    required = {"packages/dsh-pyrualean/lib/launch.js", "packages/dsh-code-evolution/lib/store.js"}
    if not required <= seen:
        raise ValueError("Release manifest omits required staged entrypoints")
    return dict(packages=str(packages.resolve()), checksum_manifest=str(manifest.resolve()),
                release_manifest_sha256=expected, verified_files=len(seen))


def make_plan(cohort: str = "all", natural_budget_s: float = 600, controlled_budget_s: float = 180, *,
              variant: str | None = None, seed: int = SEED) -> dict:
    if cohort not in {"all", "natural", "controlled"}:
        raise ValueError("Unknown cohort")
    if variant is not None and (cohort != "controlled" or variant not in VARIANTS):
        raise ValueError("A single language can be selected only for a controlled pair")
    if type(seed) is not int or seed < 0:
        raise ValueError("The simulator seed must be a nonnegative integer")
    variants = (variant,) if variant is not None else VARIANTS
    for value in (natural_budget_s, controlled_budget_s):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Budgets must be positive and finite")
    episodes = []
    for group in ("natural", "controlled"):
        if cohort not in {"all", group}:
            continue
        for phase in ("cold", "warm"):
            for variant in variants:
                for arm in (("streaming",) if group == "natural" else ("full", "streaming")):
                    episode = f"round2-t2-{group}-{variant}-{arm}-{phase}-s{seed}"
                    prompt = "" if group == "natural" else controlled_prompt(variant)
                    episodes.append(dict(episode=episode, cohort=group, phase=phase, variant=variant,
                        evolution=arm, task=TASK, seed=seed, monitor="none", no_vla=True,
                        budget_s=natural_budget_s if group == "natural" else controlled_budget_s,
                        max_turns=40, max_executions=40, max_env_steps=1200,
                        repository=f"repositories/{group}-{variant}-{arm}", extra_prompt=prompt,
                        extra_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    return dict(schema="pyrualean-round2-t2-protocol-v1", cohort=cohort, episodes=episodes,
        model=MODEL, reasoning_effort="low", automatic_retries=0, warm_unconditional=True,
        order=[row["episode"] for row in episodes], task=TASK, seed=seed, variants=list(variants),
        seed_sha256={v: hashlib.sha256(SEEDS[v].encode()).hexdigest() for v in variants},
        wait_reduction_min_ms=WAIT_REDUCTION_MS, wait_reduction_min_fraction=WAIT_REDUCTION_FRACTION,
        schema_smoke=dict(total_requests=10, per_language=5, sequential=True, execute_generated_code=False,
                          order=[variant for _ in range(5) for variant in VARIANTS], timeout_s=120, max_output_tokens=4096),
        qualifications=[
            "Natural pairs have no extra prompt and start from empty, private per-language repositories.",
            "Warm always reuses only its own cold repository, even after cold failure; never a retry.",
            "Controlled full/stream have identical per-language prompts, seed bytes, task, seed and budgets; private repositories never cross arms or languages.",
            "Full uses the same safe executor with full-trigger + legacy layer barriers; streaming also changes the DAG schedule. This is not a trigger-only isolation.",
            "Fixed order and n=1 per cell are mechanism evidence, not statistically estimated efficacy or a provider-cache-controlled latency experiment.",
            "Cross-language timings are descriptive only. Parent/fork/simulator intervals overlap and must not be summed.",
            "Only unchanged pre/post module versions with no intervening mutation receive warm version attribution. Entries and completed returns are distinct from enclosing program success.",
            "Missing joins/counters/bridge evidence remain unavailable. Task success is a separate simulator predicate; controlled diagnostics intentionally finish stuck.",
            "Stage C remains closed until Main verifies every T1 and T2 Stage-B gate; old 0/18 results are not efficacy evidence.",
        ])


def repository_snapshot(repository: Path) -> dict:
    return dict(modules={str(path.relative_to(repository).with_suffix("")): sha256(path)
                         for path in sorted(repository.rglob("*"))
                         if path.is_file() and not path.is_symlink() and path.suffix in {".py", ".ts"}},
                audit={path.name: sha256(path) for path in sorted((repository / ".evolution-audit").glob("*.json"))
                       if path.is_file() and not path.is_symlink()})


def run_cohort(args) -> int:
    out = fresh_output(args.out)
    receipt = authorization(args)  # Before mkdir, bootstrap or model/simulator work.
    release = verify_release(args.packages, args.checksum_manifest, args.checksum_sha256)
    plan = make_plan(args.cohort, args.natural_budget_s, args.controlled_budget_s, variant=args.variant, seed=args.seed)
    plan.update(release=release, authorization_sha256=sha256(args.authorization),
                gateway_ready_sha256=sha256(args.gateway_ready), node_sha256=sha256(args.node),
                model_patch_sha256=sha256(args.model_patch),
                sources={name: sha256(Path(__file__).with_name(name)) for name in
                         ("round2_evolution.py", "mechanism.py", "episode.py", "trace.mjs")})
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True)
    save(out / "preregistered.json", plan)
    save(out / "authorization.json", receipt)
    save(out / "runtime-selection.json", dict(schema="pyrualean-harness2-runtime-selection-v1",
        variants={variant: {"evolution": dict(release, reason="Round-two preregistered Stage-B T2 cohort")}
                  for variant in plan["variants"]}))
    (out / "repositories").mkdir(mode=0o700)
    (out / "attempts").mkdir(mode=0o700)
    if args.cohort in {"controlled", "all"}:
        for variant in plan["variants"]:
            for arm in ("full", "streaming"):
                publish_seed(args.node, args.packages.resolve(), out, variant, arm)
    for row in plan["episodes"]:
        repository = out / row["repository"]
        save(out / "attempts" / f"{row['episode']}-before.json", repository_snapshot(repository))
        command = [sys.executable, str(Path(__file__).with_name("episode.py")),
            "--simulator-url", args.simulator_url, "--bridge-token-file", str(args.bridge_token_file),
            "--gateway-ready", str(args.gateway_ready), "--launch", str(args.packages / "dsh-pyrualean/lib/launch.js"),
            "--node", str(args.node), "--patch", str(args.model_patch),
            "--patch", str(args.packages / "dsh-code-evolution/cordis.patch.yml"),
            "--out", str(out / row["episode"]), "--episode", row["episode"],
            "--arm", f"round2-t2-{row['cohort']}-{row['evolution']}-{row['phase']}",
            "--variant", row["variant"], "--evolution", row["evolution"], "--monitor", "none",
            "--code-repo", str(repository), "--task", row["task"], "--seed", str(row["seed"]),
            "--budget-s", str(row["budget_s"]), "--max-env-steps", str(row["max_env_steps"])]
        if row["extra_prompt"]:
            command += ["--extra-prompt", row["extra_prompt"]]
        save(out / "attempts" / f"{row['episode']}-launch.json", {"argv": command})
        print(json.dumps(dict(event="round2_t2_start", episode=row["episode"])), flush=True)
        start = time.monotonic()
        # episode.py owns durable evidence. Never echo provider output or replay
        # after a failure; all preregistered warm attempts still get their turn.
        launch_error = None
        try:
            result = subprocess.run(command, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            exit_code = result.returncode
        except OSError as error:
            exit_code, launch_error = None, type(error).__name__
        save(out / "attempts" / f"{row['episode']}.json", dict(episode=row["episode"],
             exit_code=exit_code, launch_error_class=launch_error, driver_wall_s=time.monotonic() - start))
        print(json.dumps(dict(event="round2_t2_end", episode=row["episode"], exit_code=exit_code)), flush=True)
    # No summary manufactures local motion evidence from a remote log. Operators
    # copy their NEW bridge ledger and invoke `report` when it is available.
    return 0 if all(load(out / "attempts" / f"{row['episode']}.json")["exit_code"] == 0 for row in plan["episodes"]) else 1


def interval_union(intervals) -> float:
    total, end = 0.0, None
    for begin, stop in sorted(intervals):
        if stop < begin:
            raise ValueError("Negative evidence interval")
        if end is None or begin >= end:
            total += stop - begin
        elif stop > end:
            total += stop - end
        end = stop if end is None else max(end, stop)
    return total


def intersection_ms(left, right) -> float:
    return interval_union((max(a, c), min(b, d)) for a, b in left for c, d in right if max(a, c) < min(b, d))


def fork_metrics(trace: list[dict], events: list[dict]) -> dict:
    starts = [row for row in trace if row.get("event") == "subagent/start"]
    ends = {row["runId"]: row for row in trace if row.get("event") == "subagent/end" and "runId" in row}
    children = {row.get("id") for row in starts}
    stream_starts, streams, tool_starts = {}, [], {}
    for row in trace:
        if row.get("event") == "agent/assistant-stream" and row.get("sessionId") not in children:
            frame = row["frame"]
            if frame.get("type") == "start":
                stream_starts[frame["attemptId"]] = row["at"]
            elif frame.get("type") == "end" and frame.get("attemptId") in stream_starts:
                streams.append((stream_starts.pop(frame["attemptId"]), row["at"]))
        if row.get("event") == "tools/execute-start" and not row.get("nested") and row.get("name") == "run_code":
            tool_starts[row["callId"]] = row["at"]
    lifetimes, forks = [], []
    for start in starts:
        end = ends.get(start.get("runId"))
        valid = end is not None and isinstance(start.get("at"), (int, float)) and end.get("at", -1) >= start["at"]
        if valid:
            lifetimes.append((start["at"], end["at"]))
        stop = end.get("stopReason") if end else None
        forks.append(dict(run_id=start.get("runId"), child_session=start.get("id"), label=start.get("label"),
            start_ms=start.get("at"), end_ms=end.get("at") if end else None, stop_reason=stop,
            diagnostic_sha256=hashlib.sha256(str(end["diagnostic"]).encode()).hexdigest() if end and end.get("diagnostic") else None,
            cancel_reason=end.get("cancelCategory") if end else None))
    materialized_events = [row for row in events if row.get("type") == "plugin:dsh-code-evolution/materialized"]
    materialized = [row["data"] for row in materialized_events]
    windows = []
    for row in materialized_events:
        begin, end = tool_starts.get(row["data"].get("callId")), row.get("time")
        if isinstance(begin, (int, float)) and isinstance(end, (int, float)) and end >= begin:
            windows.append((begin, end))
    joins_complete = len(lifetimes) == len(starts)
    waits_complete = bool(materialized) and len(windows) == len(materialized) and joins_complete
    active = peak = 0
    for _, delta in sorted([(a, 1) for a, b in lifetimes] + [(b, -1) for a, b in lifetimes]):
        active += delta
        peak = max(peak, active)
    repairs = [{key: row.get("data", {}).get(key) for key in
                ("flightId", "taskId", "symbolId", "modulePath", "operation", "label", "attempt", "decision", "category", "truncated")}
               for row in events if row.get("type") == "plugin:dsh-code-evolution/task-repair"]
    labels = Counter(row.get("label") for row in starts if str(row.get("label", "")).startswith(("implement:", "improve:")))
    return dict(forks_started=len(starts), forks_settled=sum(row.get("runId") in ends for row in starts), forks=forks,
        fork_intervals_complete=joins_complete, peak_closed_fork_concurrency=peak,
        fork_stop_reasons=dict(Counter(str(row["stop_reason"]) for row in forks)),
        cancelled_forks_with_unknown_reason=sum(row["stop_reason"] in {"aborted", "cancelled"} and row["cancel_reason"] is None for row in forks),
        repair_categories=dict(Counter(str(row["category"]) for row in repairs)),
        fork_work_ms=sum(b - a for a, b in lifetimes) if joins_complete else None,
        main_stream_ms=interval_union(streams) if streams and not stream_starts else None,
        fork_main_overlap_ms=intersection_ms(lifetimes, streams) if streams and not stream_starts and joins_complete else None,
        child_wait_ms=intersection_ms(lifetimes, windows) if waits_complete else None,
        child_wait_method="Union of closed native fork lifetimes intersected with root run_code execute-to-materialized windows (shared host wall clock)",
        materialization_wait_ms=sum(row["waitMs"] for row in materialized) if materialized and all(isinstance(row.get("waitMs"), (int, float)) for row in materialized) else None,
        accepted_declarations=sum(len(row.get("implemented", [])) for row in materialized),
        declaration_measure="Accepted materialized implementations; lower bound, not attempted stub count",
        improved=sum(len(row.get("improved", [])) for row in materialized),
        materialized_reused=sum(len(row.get("reused", [])) for row in materialized),
        materialized_programs=len(materialized), repair_events=repairs,
        materialization_handoffs=[dict(call_id=r.get("callId"), source_sha256=r.get("originalSha256"),
            handoff=r.get("handoff") if type(r.get("handoff")) is bool else None,
            implementations=len(r.get("implemented", [])), improvements=len(r.get("improved", []))) for r in materialized],
        repeated_fork_labels=sum(count - 1 for count in labels.values()),
        repair_reason_coverage="observed" if repairs else "no repair event observed; duplicate-label causes, if any, unknown")


def usage_metrics(journals: list[dict] | None, before: dict, after: dict, mutated: set[str] | None) -> dict:
    entered, completed, coverage, outcomes = Counter(), Counter(), Counter(), Counter()
    complete_measurement = journals is not None and bool(journals)
    seen = set()
    invalid = 0
    for row in journals or []:
        run_id = row.get("runId")
        counts, done, measured = row.get("counts"), row.get("completedCounts"), row.get("coverage")
        valid = row.get("version") == 2 and isinstance(counts, dict) and measured in {"complete", "partial", "unknown"}
        valid = valid and (done is None or isinstance(done, dict)) and isinstance(run_id, str) and bool(run_id) and run_id not in seen
        valid = valid and (measured != "unknown" or counts == {} and done is None)
        if valid:
            valid = all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in counts.values())
            valid = valid and (done is None or all(key in counts and isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= counts[key] for key, n in done.items()))
        if not valid:
            invalid += 1
            complete_measurement = False
            continue
        seen.add(run_id)
        entered.update(counts)
        if done is not None:
            completed.update(done)
        coverage[measured] += 1
        outcomes[str(row.get("outcome", "unknown"))] += 1
        complete_measurement &= measured == "complete" and done is not None
    versions = []
    if mutated is not None:
        unchanged = {module: digest for module, digest in before.items()
                     if after.get(module) == digest and module not in mutated}
        for symbol, count in sorted(entered.items()):
            module = symbol.rsplit(".", 1)[0]
            if module in unchanged:
                versions.append(dict(function=symbol, module_sha256=unchanged[module], entered=count,
                    completed=completed[symbol] if complete_measurement else None,
                    observed_completed_lower_bound=completed[symbol]))
    return dict(version=2, counts=dict(entered), completedCounts=dict(completed) if complete_measurement else None,
        coverage="complete" if complete_measurement else "partial" if entered or completed else "unknown",
        coverage_records=dict(coverage), invalid_or_legacy_records=invalid, enclosing_program_outcomes=dict(outcomes),
        observed_completed_lower_bound=dict(completed), warm_versions=versions,
        warm_entered=sum(row["entered"] for row in versions),
        warm_completed=sum(row["completed"] for row in versions) if complete_measurement and mutated is not None else None,
        warm_completed_lower_bound=sum(row["observed_completed_lower_bound"] for row in versions),
        version_attribution_available=mutated is not None,
        version_rule="Same before/after digest AND no module mutation during this episode; no successful-program proxy")


def evidence_errors(trace: list[dict], episode: dict) -> dict:
    tool_errors, malformed = set(), set()
    for index, row in enumerate(trace):
        if row.get("event") != "tools/result":
            continue
        texts = [block.get("text", "") for block in (row.get("result") or {}).get("content", []) if block.get("type") == "text"]
        for text in texts:
            if "ToolCallError" in text:
                tool_errors.add(row.get("callId", index))
            if "MALFORMED_RESPONSE" in text:
                malformed.add(row.get("callId", index))
    error_codes = []
    for error in episode.get("host_errors", []):
        if not isinstance(error, dict):
            continue
        text = str(error.get("code", "")) + " " + str(error.get("message", ""))
        error_codes.append(error.get("code") or error.get("name"))
        if "MALFORMED_RESPONSE" in text:
            malformed.add("host")
        if "ToolCallError" in text:
            tool_errors.add("host")
    return dict(tool_call_error_observations=len(tool_errors), malformed_response_observations=len(malformed),
                host_error_codes=error_codes,
                count_qualification="Distinct result call IDs plus host error evidence; propagation can repeat a single underlying fault")


def summarize_episode(root: Path, planned: dict, bridge: list[dict]) -> dict:
    directory = root / planned["episode"]
    required = ("episode.json", "trace.jsonl", "control/host-result.json", "initial.json")
    missing = [name for name in required if not (directory / name).is_file()]
    row = {key: planned[key] for key in ("episode", "cohort", "phase", "variant", "evolution", "task", "seed", "budget_s", "repository", "extra_prompt_sha256")}
    row.update(evidence_directory=str(directory), missing_evidence=missing,
               evidence_sha256={name: sha256(directory / name) for name in (*required, "calls.jsonl", "command.json") if (directory / name).is_file()})
    if missing:
        row.update(evidence_complete=False, outcomes={"status": "evidence_missing", "simulator_success": None})
        return row
    episode, native = load(directory / "episode.json"), load(directory / "control/host-result.json")
    trace = jsonl(directory / "trace.jsonl")
    events = (native.get("run_result") or {}).get("events", [])
    row.update(fork_metrics(trace, events))
    row.update(evidence_errors(trace, episode))
    observed_bridge = [event for event in bridge if event.get("episode") == planned["episode"]]
    bridge_complete = any(event.get("event") == "episode_end" for event in observed_bridge)
    motion_events = [event for event in observed_bridge if event.get("event") == "tool_end" and event.get("name") in MOTIONS]
    before_path = root / "attempts" / f"{planned['episode']}-before.json"
    mutated = None
    if before_path.is_file():
        before_receipt = load(before_path)
        row["evidence_sha256"]["repository-before-receipt"] = sha256(before_path)
        archive = directory / "repository-after" / ".evolution-audit"
        if archive.is_dir():
            mutated = set()
            for path in archive.glob("*.json"):
                if before_receipt.get("audit", {}).get(path.name) == sha256(path):
                    continue
                audit = load(path)
                if audit.get("kind") != "runtime-usage" and isinstance(audit.get("modulePath"), str):
                    mutated.add(audit["modulePath"])
    row["usage"] = usage_metrics(episode.get("runtime_usage_new"), episode.get("repository_before", {}), episode.get("repository_after", {}), mutated)
    row.update(evidence_complete=True, startup_verified=(native.get("policy") or {}).get("startup_verified") is True,
        identity_matches=all(episode.get(key) == planned[key] for key in ("episode", "variant", "task", "seed", "evolution"))
                         and episode.get("no_vla") is True and episode.get("monitor") == "none"
                         and episode.get("code_repository") == str((root / planned["repository"]).resolve()),
        release_manifest_sha256=(episode.get("runtime_selection") or {}).get("release_manifest_sha256"),
        pair_hash=episode.get("pair_hash"), repository_before=episode.get("repository_before", {}),
        repository_after=episode.get("repository_after", {}), mutated_modules=sorted(mutated) if mutated is not None else None,
        bridge_complete=bridge_complete, motions=len(motion_events) if bridge_complete else None,
        motion_wall_ms=sum(event["elapsed_s"] * 1000 for event in motion_events) if bridge_complete else None,
        outcomes=dict(status=episode.get("status"), exit_code=episode.get("exit_code"),
                      simulator_success=episode.get("success"), success_source=episode.get("success_source"),
                      policy_wall_s=episode.get("policy_wall_s"), env_steps=(episode.get("final_environment") or {}).get("env_steps")))
    return row


def evaluate_gates(rows: list[dict], stream_report: dict | None) -> dict:
    cells = {(row["cohort"], row["variant"], row["evolution"], row["phase"]): row for row in rows}
    if len(cells) != len(rows) or len({row.get("seed") for row in rows}) > 1:
        raise ValueError("Independent seeds/duplicate cells require separate gate reports")
    gates, comparisons = {}, []
    def available(row):
        return bool(row and row.get("evidence_complete") and row.get("startup_verified") and row.get("bridge_complete") and row.get("identity_matches"))
    def physical(row):
        return (available(row) and row.get("motions", 0) > 0 and row.get("tool_call_error_observations") == 0
                and row.get("malformed_response_observations") == 0
                and row.get("outcomes", {}).get("status") in {"completed", "call_budget", "timeout"}
                and row.get("usage", {}).get("enclosing_program_outcomes", {}).get("succeeded", 0) > 0)
    def reuse(row):
        return physical(row) and row["usage"]["warm_entered"] > 0 and row["usage"]["warm_completed_lower_bound"] > 0
    for variant in VARIANTS:
        cold, warm = [cells.get(("natural", variant, "streaming", phase)) for phase in ("cold", "warm")]
        matched = bool(cold and warm and cold.get("pair_hash") and cold.get("pair_hash") == warm.get("pair_hash") and cold.get("repository_after") == warm.get("repository_before"))
        gates[f"natural/{variant}/activation"] = physical(cold) and cold.get("accepted_declarations", 0) > 0 and cold.get("forks_started", 0) > 0
        gates[f"natural/{variant}/warm_reuse"] = matched and reuse(warm)
        for arm in ("full", "streaming"):
            cold, warm = [cells.get(("controlled", variant, arm, phase)) for phase in ("cold", "warm")]
            matched = bool(cold and warm and cold.get("pair_hash") and cold.get("pair_hash") == warm.get("pair_hash") and cold.get("repository_after") == warm.get("repository_before"))
            gates[f"controlled/{variant}/{arm}/cold"] = physical(cold) and cold.get("accepted_declarations", 0) >= 3 and cold.get("improved", 0) >= 1
            gates[f"controlled/{variant}/{arm}/warm"] = matched and reuse(warm)
            if arm == "streaming":
                gates[f"controlled/{variant}/no_excess_repairs"] = bool(available(cold) and cold.get("forks_started") == 4 and cold.get("repeated_fork_labels") == 0 and not cold.get("repair_events"))
        full, stream = [cells.get(("controlled", variant, arm, "cold")) for arm in ("full", "streaming")]
        fair = bool(full and stream and full.get("pair_hash") and full.get("pair_hash") == stream.get("pair_hash")
                    and full.get("repository_before") == stream.get("repository_before")
                    and full["extra_prompt_sha256"] == stream["extra_prompt_sha256"] and full["budget_s"] == stream["budget_s"])
        a, b = (full or {}).get("child_wait_ms"), (stream or {}).get("child_wait_ms")
        reduction = a - b if a is not None and b is not None else None
        passes = bool(fair and physical(full) and physical(stream) and a is not None and a > 0 and b is not None
                      and reduction >= WAIT_REDUCTION_MS and reduction / a >= WAIT_REDUCTION_FRACTION
                      and (stream.get("fork_main_overlap_ms") or 0) > 0)
        gates[f"controlled/{variant}/wait_reduction"] = passes
        comparisons.append(dict(variant=variant, matched= fair, full_child_wait_ms=a, streaming_child_wait_ms=b,
             reduction_ms=reduction, reduction_fraction=reduction / a if reduction is not None and a else None,
             minimum_ms=WAIT_REDUCTION_MS, minimum_fraction=WAIT_REDUCTION_FRACTION, passed=passes))
    attempts = (stream_report or {}).get("attempts", [])
    gates["stream_json/10_sequential_actual_calls"] = bool(stream_report and stream_report.get("schema") == "pyrualean-round2-t2-stream-v1" and stream_report.get("passed") is True
        and stream_report.get("executed_generated_code") is False and stream_report.get("automatic_retries") == 0
        and len(attempts) == 10 and [row.get("variant") for row in attempts] == [variant for _ in range(5) for variant in VARIANTS]
        and all(row.get("outcome") == "complete_valid_tool_call" and row.get("sse_done") is True
                and row.get("schema_valid") is True and row.get("syntax_valid") is True
                and row.get("finish_reason") == "tool_calls" and row.get("executed") is False
                and single_attempt_completed(row.get("transport"))
                and row.get("index") == index + 1 for index, row in enumerate(attempts)))
    return dict(gates=gates, passed=all(gates.values()), comparisons=comparisons,
                stage_c_authorized=False, scope="T2 only; Main must verify T1 gates and Stage-C benchmark eligibility separately")


def report(args) -> int:
    out = fresh_output(args.out)
    roots = [path.resolve() for path in args.roots]
    bridge = [row for path in args.bridge_events for row in jsonl(path)]
    plans = [load(root / "preregistered.json") for root in roots]
    if any(plan.get("schema") != "pyrualean-round2-t2-protocol-v1" for plan in plans):
        raise ValueError("Only new round-two preregistered T2 roots are eligible")
    if len({plan["release"]["release_manifest_sha256"] for plan in plans}) != 1 or len({plan["model_patch_sha256"] for plan in plans}) != 1:
        raise ValueError("Cannot pool different staged releases or model patches")
    names = [row["episode"] for plan in plans for row in plan["episodes"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate cells/attempts cannot be pooled or cherry-picked")
    rows = [summarize_episode(root, row, bridge) for root, plan in zip(roots, plans) for row in plan["episodes"]]
    stream_report = load(args.stream_report) if args.stream_report else None
    expected_release = plans[0]["release"]["release_manifest_sha256"]
    if any(row.get("evidence_complete") and row.get("release_manifest_sha256") != expected_release for row in rows):
        raise ValueError("Observed episode artifacts do not match the preregistered release")
    if stream_report and stream_report.get("release_manifest_sha256") != expected_release:
        raise ValueError("Stream evidence belongs to a different release")
    result = dict(schema=REPORT_SCHEMA, episodes=rows, **evaluate_gates(rows, stream_report),
                  qualifications=plans[0]["qualifications"], outcomes_are_separate=True,
                  evidence_sha256={str(path): sha256(path) for path in
                    [*(root / "preregistered.json" for root in roots), *args.bridge_events,
                     *([args.stream_report] if args.stream_report else [])]})
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True)
    save(out / "gates.json", result)
    print(json.dumps(dict(report=str(out / "gates.json"), sha256=sha256(out / "gates.json"), passed=result["passed"])))
    return 0 if result["passed"] else 1


# Uses the actual staged public validator and TypeScript AST parser; no eval,
# transpiled execution, robot tools, provider emulation, or source persistence.
VALIDATE_SCRIPT = '''import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
const require = createRequire(`${process.argv[2]}/dsh-pyrualean/package.json`);
const { validateJsonSchemaValue } = await import(pathToFileURL(require.resolve('@deepseek-ai/dsh-tools')).href);
const evoRequire = createRequire(`${process.argv[2]}/dsh-code-evolution/package.json`);
const ts = (await import(pathToFileURL(evoRequire.resolve('typescript')).href)).default;
let text = ''; for await (const chunk of process.stdin) text += chunk;
const { schema, arguments: args, variant } = JSON.parse(text);
const violations = validateJsonSchemaValue(schema, args);
let syntax = null;
if (variant === 'reg-ts' && typeof args.code === 'string') {
  const tree = ts.createSourceFile('stream-check.ts', `async function check() {\\n${args.code}\\n}`, ts.ScriptTarget.Latest, true);
  syntax = tree.parseDiagnostics.length === 0;
}
process.stdout.write(JSON.stringify({schema_valid: violations.length === 0, violation_count: violations.length, syntax_valid: syntax}));
'''


def observed_schema(path: Path, variant: str, evolution: bool) -> dict:
    rows = [row for row in jsonl(path) if row.get("event") == "harness2/run-code-schema"
            and row.get("schema") == "pyrualean-observed-run-code-v1" and row.get("source") == "llm/stream"
            and row.get("variant") == variant and (row.get("evolution") in {"streaming", "full"} if evolution else row.get("evolution") == "none")]
    if not rows:
        raise ValueError("No eligible actual official run_code schema observation")
    schemas = {digest_json(row["tool"]): row["tool"] for row in rows}
    if len(schemas) != 1:
        raise ValueError("Observed schema changed within the supplied trace")
    schema = next(iter(schemas.values()))
    parameters = schema.get("parameters", {})
    if schema.get("name") != "run_code" or set(parameters.get("required", [])) != {"code", "description"}:
        raise ValueError("Observed transport is not the expected baseline-equivalent run_code")
    def union(value):
        return isinstance(value, dict) and (any(key in value for key in ("oneOf", "anyOf")) or any(union(item) for item in value.values())) or isinstance(value, list) and any(union(item) for item in value)
    if union(parameters) or {"declare", "improve"} & parameters.get("properties", {}).keys():
        raise ValueError("Observed schema still contains obsolete evolution fields or union constraints")
    if any(row.get("model") != MODEL or row.get("provider") != "omp-codex" for row in rows):
        raise ValueError("Observed schema came from a different model route")
    return schema


def schema_trace_provenance(path: Path, packages: Path, variant: str, evolution: bool, *,
                            release_sha256: str | None = None, node_sha256: str | None = None,
                            model_patch: Path | None = None) -> dict:
    """Bind an observation to the actual launch, even if that task later failed."""
    root = path.resolve().parent
    capture_path = root / "schema-session.json"
    if capture_path.is_file():
        capture = load(capture_path)
        if (evolution or capture.get("schema") != "pyrualean-round2-native-schema-session-v1"
                or capture.get("captured") is not True or capture.get("variant") != variant
                or capture.get("packages") != str(packages.resolve())
                or capture.get("provider_requests") != 0 or capture.get("executed_tools") != 0
                or capture.get("trace_sha256") != sha256(path)):
            raise ValueError("Protected native schema-capture provenance mismatch")
        if (release_sha256 is not None and capture.get("release_manifest_sha256") != release_sha256
                or node_sha256 is not None and capture.get("node_sha256") != node_sha256
                or model_patch is not None and capture.get("model_patch_sha256") != sha256(model_patch)):
            raise ValueError("Native schema capture belongs to different launch inputs")
        return {str(candidate): sha256(candidate) for candidate in (path.resolve(), capture_path)}
    episode_path, command_path = root / "episode.json", root / "command.json"
    episode, command = load(episode_path), load(command_path)
    argv = command.get("argv", [])
    expected_launch = (packages / "dsh-pyrualean/lib/launch.js").resolve()
    if len(argv) < 2 or Path(argv[1]).resolve() != expected_launch:
        raise ValueError("Schema observation did not use this staged product launch")
    if node_sha256 is not None and sha256(Path(argv[0])) != node_sha256:
        raise ValueError("Schema observation used a different Node binary")
    if model_patch is not None and not any(argv[index] == "--patch" and Path(argv[index + 1]).resolve() == model_patch.resolve()
                                          for index in range(len(argv) - 1)):
        raise ValueError("Schema observation did not use the bound model patch")
    observed_release = (episode.get("runtime_selection") or {}).get("release_manifest_sha256")
    if release_sha256 is not None and evolution and observed_release != release_sha256:
        raise ValueError("Evolution schema observation used a different release")
    if episode.get("variant") != variant or episode.get("no_vla") is not True:
        raise ValueError("Schema observation variant/environment mismatch")
    if (episode.get("evolution") in {"full", "streaming"}) != evolution:
        raise ValueError("Schema observation baseline/evolution identity mismatch")
    observations = [row for row in jsonl(path) if row.get("event") == "harness2/run-code-schema"]
    if any(row.get("episode") != episode.get("episode") for row in observations):
        raise ValueError("Schema trace episode identity mismatch")
    return {str(candidate): sha256(candidate) for candidate in (path.resolve(), episode_path, command_path)}


def strict_json(text: str):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate JSON key")
            value[key] = item
        return value
    def constant(_):
        raise ValueError("Non-finite JSON constant")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


class StreamProtocolError(ValueError):
    """Fixed diagnostic code only; never attach an upstream body or message."""

def chat_transport_receipt(gateway: dict, request_id: str | None, episode: str) -> dict:
    """Join the private ledger by exact request identity; never infer zero retries."""
    unknown = dict(observed=False, automatic_retries=None, blocked_retries=None, dispatched_attempts=None)
    if not request_id or not isinstance(gateway.get("ledger"), str):
        return unknown
    try:
        rows = [row for row in jsonl(Path(gateway["ledger"])) if row.get("id") == request_id]
    except (OSError, ValueError):
        return unknown
    requests = [row for row in rows if row.get("type") == "request"]
    results = [row for row in rows if row.get("type") == "result"]
    if len(requests) != 1 or len(results) != 1:
        return unknown
    request, result = requests[0], results[0]
    if (request.get("model") != MODEL or request.get("stream") is not True
            or request.get("attribution", {}).get("x-pyrua-request-id") != episode):
        return unknown
    transport = result.get("transport")
    if not isinstance(transport, dict) or any(transport.get(key) != value for key, value in CHAT_TRANSPORT_POLICY.items()):
        return unknown
    counts = {key: transport.get(key) for key in ("automatic_retries", "blocked_retries", "dispatched_attempts")}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        return unknown
    if counts["dispatched_attempts"] > 1 or counts["automatic_retries"] != 0:
        return unknown
    status = result.get("status")
    outcome, http_status = transport.get("first_attempt_outcome"), transport.get("first_http_status")
    if (status not in {"completed", "provider-error", "empty-response", "incomplete-stream", "retry-blocked",
                       "aborted", "stream-error", "cancelled", "gateway-error"}
            or outcome not in {"not_dispatched", "pending", "response", "transport_error"}
            or (http_status is not None and (type(http_status) is not int or not 100 <= http_status <= 599))):
        return unknown
    return dict(observed=True, **CHAT_TRANSPORT_POLICY, **counts, status=status,
                first_attempt_outcome=outcome, first_http_status=http_status,
                upstream_failure_cause=None, result_sha256=digest_json(result))


def single_attempt_completed(receipt) -> bool:
    return bool(isinstance(receipt, dict) and receipt.get("observed") is True
                and all(receipt.get(key) == value for key, value in CHAT_TRANSPORT_POLICY.items())
                and receipt.get("dispatched_attempts") == 1 and receipt.get("automatic_retries") == 0
                and receipt.get("blocked_retries") == 0 and receipt.get("status") == "completed"
                and receipt.get("first_attempt_outcome") == "response" and receipt.get("first_http_status") == 200)


def apply_transport_receipt(record: dict, transport: dict) -> None:
    # Transport can invalidate success, but must not erase an earlier wire fault.
    record["wire_outcome"] = record["outcome"]
    record["transport"] = transport
    if transport.get("blocked_retries"):
        record["transport_verdict"] = "replay_blocked"
        record["outcome"] = "transport_replay_blocked"
    elif single_attempt_completed(transport):
        record["transport_verdict"] = "single_attempt_completed"
    else:
        record["transport_verdict"] = "single_attempt_failed" if transport.get("observed") else "unverified"
        if record["wire_outcome"] == "complete_valid_tool_call":
            record["outcome"] = "transport_integrity_unverified"


def stream_attempt_counts(attempts: list[dict]) -> dict:
    wire = Counter(row["wire_outcome"] for row in attempts)
    return dict(passed=all(row["outcome"] == "complete_valid_tool_call" for row in attempts),
                complete_valid_calls=sum(row["outcome"] == "complete_valid_tool_call" for row in attempts),
                wire_outcomes=dict(wire), malformed_arguments=wire["malformed_arguments"],
                provider_stream_errors=wire["provider_stream_error"],
                stream_protocol_errors=wire["stream_protocol_error"])



def parse_sse(lines, deadline: float) -> dict:
    """Consume SSE; retain argument fingerprints even when the stream fails."""
    calls, finish, usage, response_id = {}, None, None, None
    done, refusal, chunks, pending = False, False, 0, []
    finish_count, done_count, provider_errors, blocked_replays = 0, 0, 0, 0

    def consume(data):
        nonlocal done, finish, usage, response_id, refusal, chunks
        nonlocal finish_count, done_count, provider_errors, blocked_replays
        if data == "[DONE]":
            done_count += 1
            if done:
                raise StreamProtocolError("repeated_sse_done")
            done = True
            return
        if done:
            raise StreamProtocolError("data_after_sse_done")
        try:
            value = strict_json(data)
        except ValueError:
            raise StreamProtocolError("invalid_sse_json") from None
        if not isinstance(value, dict):
            raise StreamProtocolError("invalid_sse_envelope")
        chunks += 1
        if value.get("error") is not None:
            error = value["error"]
            if isinstance(error, dict):
                code = error.get("code")
                if code == "chat_retry_blocked":
                    blocked_replays += 1
                    raise StreamProtocolError(code)
                if code in ("chat_request_aborted", "chat_stream_interrupted"):
                    raise StreamProtocolError(code)
            provider_errors += 1
            raise StreamProtocolError("provider_stream_error")
        candidate_id = value.get("id")
        if isinstance(candidate_id, str) and re.fullmatch(r"[\w.:/-]{1,200}", candidate_id):
            response_id = candidate_id
        if isinstance(value.get("usage"), dict):
            usage = {key: count if type(count) is int and count >= 0 else None
                     for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                     for count in (value["usage"].get(key),)}
        choices = value.get("choices", [])
        if not isinstance(choices, list):
            raise StreamProtocolError("invalid_choices")
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                raise StreamProtocolError("unexpected_completion_choice")
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise StreamProtocolError("invalid_completion_delta")
            refusal |= bool(delta.get("refusal"))
            if finish is not None and delta:
                raise StreamProtocolError("delta_after_completion_finish")
            if choice.get("finish_reason") is not None:
                finish_count += 1
                if finish_count > 1:
                    raise StreamProtocolError("repeated_completion_finish")
                reason = choice["finish_reason"]
                finish = reason if reason in ("tool_calls", "stop", "length", "content_filter", "function_call") else "unknown"
            # Never append content, reasoning, or unknown output to evidence.
            fragments = delta.get("tool_calls", [])
            if not isinstance(fragments, list):
                raise StreamProtocolError("invalid_tool_deltas")
            for fragment in fragments:
                if not isinstance(fragment, dict):
                    raise StreamProtocolError("invalid_tool_delta")
                index = fragment.get("index")
                if type(index) is not int or index != 0:
                    raise StreamProtocolError("unexpected_tool_call")
                call = calls.setdefault(index, {"id": "", "name": "", "arguments": "", "deltas": 0})
                function = fragment.get("function") or {}
                if not isinstance(function, dict):
                    raise StreamProtocolError("invalid_function_delta")
                for key, part in (("id", fragment.get("id")), ("name", function.get("name")), ("arguments", function.get("arguments"))):
                    if part is not None:
                        if not isinstance(part, str):
                            raise StreamProtocolError("non_text_tool_delta")
                        call[key] += part
                        if key == "arguments" and part:
                            call["deltas"] += 1
                if len(call["arguments"].encode()) > MAX_ARGUMENT_BYTES:
                    raise StreamProtocolError("argument_bound_exceeded")

    failure = None
    transport_error_class = None
    try:
        for raw in lines:
            if time.monotonic() > deadline:
                raise TimeoutError("Preregistered request deadline elapsed")
            if len(raw) > MAX_ARGUMENT_BYTES * 4:
                raise StreamProtocolError("oversized_sse_line")
            try:
                line = raw.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError:
                raise StreamProtocolError("invalid_sse_encoding") from None
            if not line:
                if pending:
                    consume("\n".join(pending))
                    pending.clear()
            elif line.startswith("data:"):
                pending.append(line[5:].lstrip(" "))
            elif not line.startswith((":", "event:", "id:", "retry:")):
                raise StreamProtocolError("non_sse_payload")
        if pending:
            consume("\n".join(pending))
    except StreamProtocolError as error:
        failure = str(error)
    except Exception as error:
        # Preserve the first attempt's partial fingerprint on disconnect/deadline.
        # The exception's body/message is never evidence-safe.
        failure = "transport_or_stream_error"
        transport_error_class = type(error).__name__
    result = dict(sse_done=done, sse_done_count=done_count, finish_reason=finish,
                  finish_reason_count=finish_count, provider_error_count=provider_errors,
                  blocked_replay_count=blocked_replays,
                  refusal=refusal, chunks=chunks, response_id=response_id, usage=usage,
                  tool_call_count=len(calls), tool_argument_deltas=sum(call["deltas"] for call in calls.values()),
                  argument_boundary="gateway_chat_sse", upstream_sequence_gaps=None)
    # Chat SSE has no upstream sequence numbers. A count/hash is not a proof that
    # the provider delivered every chunk or that its native retry was lossless.
    if 0 in calls:
        text = calls[0]["arguments"]
        encoded = text.encode()
        result.update(argument_bytes=len(encoded), arguments_sha256=hashlib.sha256(encoded).hexdigest(),
                      longest_whitespace_run=max((len(value) for value in re.findall(r"\s+", text)), default=0),
                      arguments_end_in_object_close=text.rstrip().endswith("}"))
        try:
            args = strict_json(text)
            result["arguments_json_valid"] = True
        except (ValueError, TypeError):
            args = None
            result["arguments_json_valid"] = False
    else:
        args = None
    if failure:
        if failure in ("chat_request_aborted", "chat_stream_interrupted") or transport_error_class:
            outcome = "transport_or_stream_error"
        else:
            outcome = "transport_replay_blocked" if blocked_replays else "provider_stream_error" if provider_errors else "stream_protocol_error"
        return dict(result, outcome=outcome, failure_code=failure, arguments=None,
                    **({"error_class": transport_error_class} if transport_error_class else {}))
    if not done or finish != "tool_calls" or refusal or len(calls) != 1:
        return dict(result, outcome="incomplete_or_non_tool_response", arguments=None)
    call = calls[0]
    if call["name"] != "run_code" or not call["id"]:
        return dict(result, outcome="wrong_tool_identity", arguments=None)
    if not isinstance(args, dict) or not isinstance(args.get("code"), str) or not args["code"].strip() or not isinstance(args.get("description"), str) or not args["description"].strip():
        return dict(result, outcome="malformed_arguments", arguments=None)
    return dict(result, outcome="parsed", arguments=args)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


@contextmanager
def request_deadline(seconds: float):
    """The Linux CLI's absolute deadline also interrupts a blocked SSE readline."""
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("Refusing to replace an existing process deadline")
    previous = signal.getsignal(signal.SIGALRM)
    def expired(_signum, _frame):
        raise TimeoutError("Preregistered request deadline elapsed")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def stream_smoke(args) -> int:
    out = fresh_output(args.out)
    receipt = authorization(args)
    release = verify_release(args.packages, args.checksum_manifest, args.checksum_sha256)
    traces = {"reg-ts": (args.baseline_ts, args.evolution_ts), "reg-py-json": (args.baseline_python, args.evolution_python)}
    schemas = {}
    schema_evidence = {}
    for variant, (baseline_path, candidate_path) in traces.items():
        baseline, candidate = observed_schema(baseline_path, variant, False), observed_schema(candidate_path, variant, True)
        provenance = dict(release_sha256=args.checksum_sha256, node_sha256=sha256(args.node), model_patch=args.model_patch)
        schema_evidence.update(schema_trace_provenance(baseline_path, args.packages, variant, False, **provenance))
        schema_evidence.update(schema_trace_provenance(candidate_path, args.packages, variant, True, **provenance))
        if baseline["parameters"] != candidate["parameters"]:
            raise ValueError("Actual baseline/evolution argument schemas differ")
        schemas[variant] = candidate
    gateway = load(args.gateway_ready)
    if gateway.get("chat_transport") != CHAT_TRANSPORT_POLICY:
        raise ValueError("Stream check requires a fresh single-attempt SSE chat gateway")
    base = urlsplit(gateway["base_url"])
    if base.scheme != "http" or base.hostname not in {"127.0.0.1", "localhost", "::1"} or base.username or base.password or base.query or base.fragment:
        raise ValueError("Stream check requires the approved authenticated loopback gateway")
    token_path = Path(gateway["token_file"])
    if token_path.stat().st_mode & 0o077:
        raise ValueError("Gateway local capability file must be owner-private")
    # The only credential here is the local gateway capability, never an upstream
    # provider secret. It is used only in memory and never recorded or echoed.
    token = token_path.read_text(encoding="ascii").strip()
    if not token:
        raise ValueError("Gateway local capability is empty")
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True)
    save(out / "authorization.json", receipt)
    plan = make_plan()["schema_smoke"]
    plan.update(schema="pyrualean-round2-t2-stream-plan-v1", release=release, model=MODEL,
        driver_automatic_retries=0, chat_transport=CHAT_TRANSPORT_POLICY,
        authorization_sha256=sha256(args.authorization), gateway_ready_sha256=sha256(args.gateway_ready),
        node_sha256=sha256(args.node), model_patch_sha256=sha256(args.model_patch),
        schema_sources=schema_evidence,
        schemas=schemas, source_sha256=sha256(Path(__file__)), validator_sha256=hashlib.sha256(VALIDATE_SCRIPT.encode()).hexdigest())
    save(out / "preregistered.json", plan)
    validator = out / "validate-tool-arguments.mjs"
    with validator.open("x", encoding="utf-8") as stream:
        stream.write(VALIDATE_SCRIPT)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    attempts = []
    for index, variant in enumerate(plan["order"]):
        count = 4 + index
        language = "TypeScript" if variant == "reg-ts" else "Python"
        prompt = (f"Call run_code exactly once with a fresh {language} async-function BODY, code and a short description. "
                  f"The pure program must compute squares of integers 1 through {count} and return a JSON object with values and total. "
                  "Use only language builtins. Do not access tools, filesystem, network, hardware, imports, shell, eval, exec or dynamic compilation. "
                  "Do not include reasoning, optional transport parameters, declarations, or improvement fields. This is a serialization diagnostic, not robot execution.")
        payload = dict(model=MODEL, messages=[{"role": "user", "content": prompt}],
            tools=[{"type": "function", "function": schemas[variant]}],
            tool_choice={"type": "function", "function": {"name": "run_code"}}, stream=True,
            stream_options={"include_usage": True}, reasoning_effort="low", max_completion_tokens=4096)
        label = f"round2-t2-schema-{index + 1:02d}-{variant}"
        request = Request(gateway["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(), method="POST", headers={
                "Authorization": "Bearer " + token, "Content-Type": "application/json", "Accept": "text/event-stream",
                "x-pyrua-episode": label, "x-pyrua-role": "t2-stream-schema", "x-pyrua-request-id": label})
        started = time.monotonic()
        record = dict(index=index + 1, variant=variant, episode=label, request_sha256=digest_json(payload),
                      schema_sha256=digest_json(schemas[variant]), executed=False)
        try:
            with request_deadline(120):
                with opener.open(request, timeout=120) as response:
                    record["http_status"] = response.status
                    request_id = response.headers.get("x-request-id", "")
                    if re.fullmatch(r"[\w.:/-]{1,200}", request_id):
                        record["gateway_request_id"] = request_id
                    if response.headers.get_content_type() != "text/event-stream":
                        raise ValueError("Provider did not return an SSE stream")
                    parsed = parse_sse(response, started + 120)
            arguments = parsed.pop("arguments")
            record.update(parsed)
            if arguments is not None:
                checked = subprocess.run([str(args.node), str(validator), str(args.packages.resolve())],
                    input=json.dumps(dict(schema=schemas[variant]["parameters"], arguments=arguments, variant=variant)),
                    text=True, capture_output=True, check=False, timeout=15)
                if checked.returncode:
                    record.update(outcome="validator_error", validator_exit_code=checked.returncode)
                else:
                    validation = strict_json(checked.stdout)
                    if variant == "reg-py-json":
                        try:
                            ast.parse("async def stream_check():\n" + "\n".join("    " + line for line in arguments["code"].splitlines()))
                            validation["syntax_valid"] = True
                        except (SyntaxError, ValueError):
                            validation["syntax_valid"] = False
                    record.update(validation)
                    record["outcome"] = "complete_valid_tool_call" if validation["schema_valid"] and validation["syntax_valid"] else "invalid_schema_or_syntax"
                    record["code_sha256"] = hashlib.sha256(arguments["code"].encode()).hexdigest()
        except HTTPError as error:
            record.update(outcome="http_error", http_status=error.code)
            request_id = error.headers.get("x-request-id", "")
            if re.fullmatch(r"[\w.:/-]{1,200}", request_id):
                record["gateway_request_id"] = request_id
        except Exception as error:
            # Error messages can contain provider bodies. Store class only.
            record.update(outcome="transport_or_stream_error", error_class=type(error).__name__)
        transport = chat_transport_receipt(gateway, record.get("gateway_request_id"), label)
        apply_transport_receipt(record, transport)
        record["elapsed_ms"] = (time.monotonic() - started) * 1000
        attempts.append(record)
        save(out / f"attempt-{index + 1:02d}.json", record)
        print(json.dumps({key: record[key] for key in ("index", "variant", "outcome")}), flush=True)
    observed_transport = all(row["transport"]["observed"] for row in attempts)
    result = dict(schema="pyrualean-round2-t2-stream-v1", attempts=attempts, driver_automatic_retries=0,
        automatic_retries=sum(row["transport"]["automatic_retries"] for row in attempts) if observed_transport else None,
        blocked_retries=sum(row["transport"]["blocked_retries"] for row in attempts) if observed_transport else None,
        transport_receipts_complete=observed_transport,
        release_manifest_sha256=args.checksum_sha256, executed_generated_code=False,
        **stream_attempt_counts(attempts),
        evidence_sha256={path.name: sha256(path) for path in sorted(out.glob("*.json"))},
        qualification="Ten sequential actual gateway requests (5 TS + 5 Python), fresh independent prompts; no tool execution, task-success claim, fallback, or driver retry. Native replay is blocked before dispatch and fails the call; dispatched and blocked retries come from identity-joined gateway receipts, never assumed zero. Missing receipts remain unknown. Only single-attempt complete SSE + JSON + actual product-schema + language-syntax validation pass. No content/reasoning deltas persisted.")
    save(out / "stream-report.json", result)
    return 0 if result["passed"] else 1


# Both programs below are trusted driver sources, never model-generated. They
# mount the real product runtime and executor, not reconstructed schema objects.
SCHEMA_GUARD = '''import { appendFileSync } from 'node:fs';
export const name = 'round2-schema-only-guard';
export const inject = ['agents', 'tools'];
export function apply(ctx) {
  const entered = new WeakSet();
  ctx.on('agent/created', async ({agent}) => {
    await agent.ctx.inject(['tools'], scope => {
      scope.tools.restrict({allow: []});
      scope.tools.guard(() => 'Schema-only capture prohibits every tool execution');
    });
  });
  ctx.on('agent/pre-step', async ({agent}, next) => {
    if (entered.has(agent)) return {kind: 'reject'};
    const decision = await next();
    if (decision.kind === 'enter') entered.add(agent);
    return decision;
  });
  ctx.on('llm/stream', request => {
    const tool = request.tools?.find(tool => tool.name === 'run_code');
    if (!tool) throw new Error('Native runtime did not expose run_code');
    const record = {event: 'harness2/run-code-schema', schema: 'pyrualean-observed-run-code-v1',
      source: 'llm/stream', capture_mode: 'native-schema-only', at: Date.now(),
      episode: process.env.PYRUALEAN_MODEL_EPISODE, sessionId: request.sessionId,
      variant: process.env.PYRUALEAN_DSH_PTC_VARIANT, evolution: 'none',
      provider: request.provider, model: request.model,
      tool: {name: tool.name, description: tool.description, parameters: tool.parameters}};
    appendFileSync(process.env.PYRUALEAN_BENCH_TRACE, JSON.stringify(record) + '\\n', {mode: 0o600});
    // Deliberate stop, NOT a provider response or a successful model completion.
    // In particular, never invoke next()/the adapter or produce reasoning.
    throw new Error('Schema-only capture stops before provider dispatch');
  });
}
'''

SCHEMA_SESSION = '''import { readFile, writeFile, stat } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
const request = JSON.parse(await readFile(process.argv[2], 'utf8'));
const require = createRequire(`${request.packages}/dsh-pyrualean/package.json`);
const { DeepSeekHarness } = await import(pathToFileURL(require.resolve('@deepseek-ai/dsh-sdk-client')).href);
const gateway = JSON.parse(await readFile(request.gatewayReady, 'utf8'));
if ((await stat(gateway.token_file)).mode & 0o077) throw new Error('Local gateway capability is not private');
const token = (await readFile(gateway.token_file, 'utf8')).trim();
const env = Object.fromEntries(['PATH', 'LANG', 'LC_ALL', 'TZ', 'HOME', 'TMPDIR'].flatMap(key => process.env[key] === undefined ? [] : [[key, process.env[key]]]));
Object.assign(env, {PYRUALEAN_DSH_MODE: 'ptc', PYRUALEAN_DSH_PTC_VARIANT: request.variant,
  PYRUALEAN_MODEL_BASE_URL: gateway.base_url, PYRUALEAN_MODEL_API_KEY: token,
  PYRUALEAN_MODEL_EXTERNAL_CREDENTIALS: '1', PYRUALEAN_MODEL_EPISODE: request.episode,
  PYRUALEAN_BENCH_TRACE: request.trace});
const harness = new DeepSeekHarness({profile: 'sdk-minimal',
  patches: [request.modelPatch, `${request.packages}/dsh-pyrualean/cordis.patch.yml`, request.capturePatch],
  dshHome: request.home, cwd: request.workspace, processCwd: request.workspace, env,
  provider: 'omp-codex', model: 'openai-codex/gpt-6-astra', reasoningEffort: 'low',
  initializeTimeoutMs: 30000, requestTimeoutMs: 90000});
let closing, status = {closed: false, finish_reason: null, error_class: null};
const close = () => closing ??= harness.close();
const timer = setTimeout(() => { void close().catch(() => {}); }, 120000);
try {
  const session = harness.session(`round2-schema-${randomUUID()}`);
  await session.getWorkingDirectory();
  const result = await session.run('Schema-only diagnostic. Do not call tools or generate code.');
  status.finish_reason = result.finishReason;
} catch (error) { status.error_class = error?.name ?? 'Error'; }
finally {
  clearTimeout(timer);
  try { await close(); status.closed = true; }
  catch (error) { status.cleanup_error_class = error?.name ?? 'Error'; }
}
// Native events/finalResponse/notifications may contain arbitrary content. Do
// not copy them; the guard stopped before model dispatch and saved only schema.
await writeFile(request.result, JSON.stringify(status), {flag: 'wx', mode: 0o600});
'''


def schema_capture(args) -> int:
    """Fallback only: native single-step sessions, zero provider/tool execution."""
    out = fresh_output(args.out)
    authority = authorization(args)
    release = verify_release(args.packages, args.checksum_manifest, args.checksum_sha256)
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True)
    save(out / "authorization.json", authority)
    save(out / "preregistered.json", dict(schema="pyrualean-round2-native-schema-plan-v1", release=release,
        variants=list(VARIANTS), provider_requests=0, executed_tools=0, automatic_retries=0,
        sandbox="read-only", max_model_steps=1, process_deadline_s=180,
        authorization_sha256=sha256(args.authorization), gateway_ready_sha256=sha256(args.gateway_ready),
        node_sha256=sha256(args.node), model_patch_sha256=sha256(args.model_patch),
        driver_sha256=sha256(Path(__file__)), guard_sha256=hashlib.sha256(SCHEMA_GUARD.encode()).hexdigest(),
        session_source_sha256=hashlib.sha256(SCHEMA_SESSION.encode()).hexdigest()))
    guard, launcher = out / "schema-guard.mjs", out / "native-session.mjs"
    for path, source in ((guard, SCHEMA_GUARD), (launcher, SCHEMA_SESSION)):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(source)
    captures = []
    for variant in VARIANTS:
        directory = out / variant
        directory.mkdir(mode=0o700)
        (directory / "workspace").mkdir(mode=0o700)
        patch = directory / "capture.patch.yml"
        # The last overlay disables only the robot episode host, retaining the
        # product's real variant runtime and official PTC transport. Guards forbid
        # execution even if a future SDK path tries to dispatch a tool.
        with patch.open("x", encoding="utf-8") as stream:
            stream.write("- id: pyrualean-episode\n  disabled: true\n"
                         "- id: sandbox-policy\n  config:\n    mode: read-only\n    additionalWritableRoots: []\n"
                         "- insert:\n    - id: round2-schema-only-guard\n      name: " + json.dumps(str(guard)) + "\n")
        request = dict(packages=str(args.packages.resolve()), gatewayReady=str(args.gateway_ready.resolve()),
            modelPatch=str(args.model_patch.resolve()), capturePatch=str(patch), variant=variant,
            episode=f"round2-t2-native-schema-{variant}", trace=str(directory / "trace.jsonl"),
            home=str(directory / "dsh-home"), workspace=str(directory / "workspace"), result=str(directory / "capture-result.json"))
        request_path = directory / "request.json"
        save(request_path, request)
        command = [str(args.node.resolve()), str(launcher), str(request_path)]
        save(directory / "command.json", dict(argv=command, profile="sdk-minimal", patches=[request["modelPatch"],
             str(args.packages.resolve() / "dsh-pyrualean/cordis.patch.yml"), str(patch)]))
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True) as process:
            try:
                exit_code = process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    exit_code = process.wait()
        trace = directory / "trace.jsonl"
        observed = jsonl(trace)
        result_path = directory / "capture-result.json"
        status = load(result_path) if result_path.is_file() else {}
        captured = (exit_code == 0 and status.get("closed") is True and len(observed) == 1
                    and observed[0].get("capture_mode") == "native-schema-only")
        if captured:
            observed_schema(trace, variant, False)
        capture = dict(schema="pyrualean-round2-native-schema-session-v1", captured=captured,
            variant=variant, packages=str(args.packages.resolve()), release_manifest_sha256=args.checksum_sha256,
            provider_requests=0, executed_tools=0, sandbox="read-only", model_request_intercepted=True if captured else None,
            status=status, exit_code=exit_code, trace_sha256=sha256(trace) if trace.is_file() else None,
            node_sha256=sha256(args.node), model_patch_sha256=sha256(args.model_patch),
            guard_sha256=sha256(guard), session_source_sha256=sha256(launcher), command_sha256=sha256(directory / "command.json"),
            qualification="Real native DSH assembled request, deliberately stopped before adapter dispatch; not a successful model response or an episode outcome")
        save(directory / "schema-session.json", capture)
        captures.append(capture)
        print(json.dumps(dict(variant=variant, captured=captured, trace=str(trace))), flush=True)
    return 0 if all(row["captured"] for row in captures) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    protocol = commands.add_parser("protocol", help="Print preregistered protocol only; no network or filesystem writes")
    run = commands.add_parser("run", help="Run authorized real-simulator cohort, never retrying an episode")
    smoke = commands.add_parser("stream-smoke", help="Ten actual streamed calls, parse only; never executes returned code")
    capture = commands.add_parser("schema-capture", help="Fallback native schema-only sessions; zero provider requests and zero tool execution")
    for online in (run, smoke, capture):
        online.add_argument("--authorization", type=Path, required=True)
        online.add_argument("--packages", type=Path, required=True)
        online.add_argument("--checksum-manifest", type=Path, required=True)
        online.add_argument("--checksum-sha256", required=True)
        online.add_argument("--gateway-ready", type=Path, required=True)
        online.add_argument("--node", type=Path, required=True)
        online.add_argument("--model-patch", type=Path, required=True)
        online.add_argument("--out", type=Path, required=True)
    for planner in (protocol, run):
        planner.add_argument("--cohort", choices=("natural", "controlled", "all"), default="all")
        planner.add_argument("--variant", choices=VARIANTS, help="One controlled language; both schedules and cold/warm remain mandatory")
        planner.add_argument("--seed", type=int, default=SEED)
        planner.add_argument("--natural-budget-s", type=float, default=600)
        planner.add_argument("--controlled-budget-s", type=float, default=180)
    run.add_argument("--simulator-url", required=True)
    run.add_argument("--bridge-token-file", type=Path, required=True)
    for name in ("baseline-ts", "baseline-python", "evolution-ts", "evolution-python"):
        smoke.add_argument("--" + name, type=Path, required=True, help="Official new Stage-B trace.jsonl containing observed run_code schema")
    summary = commands.add_parser("report", help="Read new cohort evidence only; write a NEW out-of-repo gate report")
    summary.add_argument("--roots", type=Path, nargs="+", required=True)
    summary.add_argument("--bridge-events", type=Path, nargs="*", default=[])
    summary.add_argument("--stream-report", type=Path)
    summary.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {"run", "stream-smoke", "schema-capture"}:
        for name in ("authorization", "packages", "checksum_manifest", "gateway_ready", "node", "model_patch"):
            setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.command == "protocol":
        print(json.dumps(make_plan(args.cohort, args.natural_budget_s, args.controlled_budget_s, variant=args.variant, seed=args.seed), indent=2))
        return 0
    if args.command == "run":
        return run_cohort(args)
    if args.command == "stream-smoke":
        return stream_smoke(args)
    if args.command == "schema-capture":
        return schema_capture(args)
    return report(args)


if __name__ == "__main__":
    raise SystemExit(main())
