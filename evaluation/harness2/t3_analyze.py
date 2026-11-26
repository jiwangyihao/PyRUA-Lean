"""Analyze a frozen T3 manifest and explicitly supplied normalized outcome JSONL.

Usage::

    python evaluation/harness2/t3_analyze.py --manifest cases.json \
        --results outcomes.jsonl --out NEW_DIRECTORY --protocol execution-protocol.json \
        --seed 20261126 --bootstrap-samples 20000 --permutations 20000

No simulator, provider, historic ledger, or third-party statistics package is used.
The manifest must have schema ``t3-case-manifest-v1``, an explicit ``phase``
(pilot or confirmation), and ``cases`` from the T3 implementation contract.
Every case includes ``canonical_task``: actual task X and X_random share X;
other benchmarks use canonical_task=task. Actual backend task labels survive.
Optional ``primary_contrasts`` explicitly replaces the frozen six contrasts.
Optional ``robodojo_dimensions`` names all five official dimensions; otherwise
observed labels are retained and absent dimensions retain unknown target mass.
RoboDojo requires ``task_roster`` (dimension -> canonical task names). Pilot
scores describe that exploratory frozen subset, not the official 42-task score.
Confirmation requires all 42 tasks and ``matrix`` with models/variants/repeats;
repeats may be explicit integer labels or a positive count of observed labels.
Each confirmation canonical task has five distinct native layouts; Generalization
has exactly two standard and three randomized layouts, not five pooled draws.
``baseline_references`` is historical metadata, never a matched control. A
reference with benchmark/model/variant, source, success_rate, and
estimand="primary_success_rate" permits a labelled descriptive subtraction.
An optional external ``noninferiority_margin`` (manifest or CLI, success-rate
proportion) adds directional tests in its own Holm family; no margin is fitted.

Repeated outcomes are averaged inside original instances. Task blocks, including
both Generalization appearances, are resampled within capability dimensions.
Task-cluster sign flips require cluster-level sign symmetry/exchangeability;
bootstrap CIs require independent, representative tasks within each stratum.
Singleton strata cannot estimate task-sampling uncertainty. Wilson intervals
are only descriptive for raw, unweighted episode counts, not primary weights.
No noninferiority margin or equivalence conclusion is inferred from the data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import sys


MODELS = ("gpt-6-astra", "gpt-6.2-astra")
VARIANTS = ("native", "per-call", "reg-ts", "inj-ts", "reg-ts-persist", "reg-py-json", "reg-py-numpy")
BENCHMARKS = ("robodojo_xpl_rgb", "robotwin", "robocasa_composite")
DOJO_DIMENSIONS = ("Generalization", "Memory", "Precision", "Long-Horizon", "Open")
DOJO_TASK_COUNTS = {"Generalization": 12, "Memory": 6, "Precision": 8, "Long-Horizon": 8, "Open": 8}
CONTRASTS = (
    ("reg-ts", "per-call"), ("inj-ts", "reg-ts"),
    ("reg-ts-persist", "reg-ts"), ("reg-py-json", "reg-ts"),
    ("reg-py-numpy", "reg-py-json"), ("native", "reg-ts"),
)
CASE_FIELDS = (
    "case_id", "instance_id", "benchmark", "task", "canonical_task", "seed", "evaluation_seed",
    "layout_id", "dimension", "appearance", "model", "variant", "repeat",
)
INSTANCE_FIELDS = ("benchmark", "task", "canonical_task", "seed", "evaluation_seed", "layout_id", "dimension", "appearance")
USAGE_FIELDS = ("observed_cost_usd", "input_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens", "reasoning_tokens")
METRICS = USAGE_FIELDS + ("turns", "executions", "primitive_calls", "code_chars_median", "wall_s", "policy_wall_s")
REQUIRED_ACCOUNTING = ("observed_cost_usd", "input_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens", "wall_s")


class InputError(ValueError):
    """Input cannot be analyzed without changing its identity or interpretation."""


@dataclass
class Dataset:
    manifest: dict
    cases: dict
    valid: dict
    attempts: dict
    groups: dict
    contrasts: list
    issues: list
    protocol: dict


def _require(condition, message):
    if not condition:
        raise InputError(message)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise InputError(f"nonfinite JSON number: {value}")


def _json(text, label):
    try:
        return json.loads(text, object_pairs_hook=_object_pairs, parse_constant=_invalid_constant)
    except (ValueError, TypeError) as exc:
        raise InputError(f"{label}: {exc}") from exc


def _read_source(path):
    payload = path.read_bytes()
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: input is not UTF-8") from exc
    return text, {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}


def _validate_case(case):
    _require(isinstance(case, dict), "each manifest case must be an object")
    missing = set(CASE_FIELDS) - set(case)
    _require(not missing, f"manifest case missing fields: {sorted(missing)}")
    for field in ("case_id", "instance_id", "task", "canonical_task"):
        _require(_text(case[field]), f"case {field} must be a nonempty string")
    _require(case["benchmark"] in BENCHMARKS, f"unknown benchmark: {case['benchmark']}")
    _require(case["model"] in MODELS, f"unknown model: {case['model']}")
    _require(case["variant"] in VARIANTS, f"unknown variant: {case['variant']}")
    _require(_integer(case["seed"]), "seed must be an integer")
    _require(case["evaluation_seed"] is None or _integer(case["evaluation_seed"]), "evaluation_seed must be integer or null")
    _require(_integer(case["repeat"]) and case["repeat"] >= 0, "repeat must be a nonnegative integer")
    _require(case["layout_id"] is None or _text(case["layout_id"]) or _integer(case["layout_id"]), "layout_id must be a string, integer, or null")
    _require(case["dimension"] is None or _text(case["dimension"]), "dimension must be a string or null")
    _require(case["appearance"] in (None, "standard", "randomized"), "appearance must be standard, randomized, or null")
    if case["benchmark"] == "robodojo_xpl_rgb":
        _require(case["dimension"] in DOJO_DIMENSIONS, "RoboDojo dimension must be an exact official source label")
        if case["dimension"] == "Generalization":
            _require(case["appearance"] in ("standard", "randomized"), "Generalization requires the true appearance stratum")
            backend_task = case["canonical_task"] + ("_random" if case["appearance"] == "randomized" else "")
            _require(case["task"] == backend_task, "Generalization task/appearance must match canonical_task and its _random backend task")
        else:
            _require(case["appearance"] is None, "non-Generalization RoboDojo appearance must be null")
            _require(case["canonical_task"] == case["task"], "non-Generalization canonical_task must equal task")
    else:
        _require(case["canonical_task"] == case["task"], "non-RoboDojo canonical_task must equal task")


def _validate_outcome(row, cases, seen_executions, valid):
    _require(isinstance(row, dict) and row.get("schema") == "t3-episode-outcome-v1", "outcome schema must be t3-episode-outcome-v1")
    case = row.get("case")
    _require(isinstance(case, dict) and _text(case.get("case_id")), "outcome must contain its full case")
    case_id = case["case_id"]
    _require(case_id in cases, f"unknown outcome case_id: {case_id}")
    _require(case == cases[case_id], f"outcome case does not exactly match manifest: {case_id}")
    # Python considers True == 1; check the copied identity's types as well.
    _validate_case(case)
    _require(json.dumps(case, sort_keys=True) == json.dumps(cases[case_id], sort_keys=True), f"outcome case identity types differ: {case_id}")
    execution = row.get("execution_id")
    _require(_text(execution), f"missing execution_id for {case_id}")
    _require(execution not in seen_executions, f"duplicate execution_id: {execution}")
    seen_executions.add(execution)
    status = row.get("status")
    _require(status in ("valid", "infrastructure_error", "unverified"), f"unknown status for {execution}: {status}")
    _require("environment_success" in row, f"missing environment_success: {execution}")
    if status == "valid":
        _require(isinstance(row["environment_success"], bool), f"valid outcome needs boolean environment_success: {execution}")
        _require(case_id not in valid, f"multiple valid outcomes for {case_id}; retries cannot be selected or averaged")
        valid[case_id] = row
    else:
        _require(row["environment_success"] is None, f"nonvalid outcome cannot be scored: {execution}")
        _require(row.get("score") is None, f"nonvalid outcome cannot provide process Score: {execution}")
    for field in ("wall_s", "policy_wall_s", "score"):
        value = row.get(field)
        _require(value is None or (_number(value) and (field == "score" or value >= 0)), f"invalid {field}: {execution}")
    metrics = row.get("metrics", {})
    usage = row.get("usage", {})
    _require(isinstance(metrics, dict) and isinstance(usage, dict), f"metrics and usage must be objects: {execution}")
    for field in ("model_generations", "executions", "primitive_calls"):
        value = metrics.get(field)
        _require(value is None or (_integer(value) and value >= 0), f"invalid {field}: {execution}")
    value = metrics.get("code_chars_median")
    _require(value is None or (_number(value) and value >= 0), f"invalid code_chars_median: {execution}")
    for field in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "missing_attempts"):
        value = usage.get(field)
        _require(value is None or (_integer(value) and value >= 0), f"invalid usage.{field}: {execution}")
    value = usage.get("observed_cost_usd")
    _require(value is None or (_number(value) and value >= 0), f"invalid observed_cost_usd: {execution}")
    _require("complete" not in usage or isinstance(usage["complete"], bool), f"usage.complete must be boolean: {execution}")
    if usage.get("complete") is True:
        _require(usage.get("missing_attempts") == 0, f"complete usage requires explicit zero missing_attempts: {execution}")
    if usage.get("input_tokens") is not None and usage.get("cached_input_tokens") is not None:
        _require(usage["cached_input_tokens"] <= usage["input_tokens"], f"cached input exceeds total input: {execution}")
    errors = row.get("errors", [])
    _require(isinstance(errors, list) and all(isinstance(error, str) for error in errors), f"errors must be strings: {execution}")
    _require(row.get("failure_category") is None or _text(row["failure_category"]), f"failure_category must be a string: {execution}")


def _validate_roster(manifest, planned):
    dojo = [case for case in planned if case["benchmark"] == "robodojo_xpl_rgb"]
    if not dojo:
        return {}
    roster = manifest.get("task_roster")
    _require(isinstance(roster, dict), "RoboDojo requires an explicit frozen task_roster")
    _require(set(roster) <= set(DOJO_DIMENSIONS), "task_roster dimension must be an exact official source label")
    canonical_seen = set()
    for dimension, tasks in roster.items():
        _require(isinstance(tasks, list) and all(_text(task) for task in tasks), f"invalid task_roster for {dimension}")
        _require(len(tasks) == len(set(tasks)), f"duplicate canonical task in task_roster: {dimension}")
        _require(not canonical_seen.intersection(tasks), "canonical task appears in multiple roster dimensions")
        canonical_seen.update(tasks)
    observed = defaultdict(set)
    appearances = defaultdict(set)
    layout_instances = defaultdict(dict)
    for case in dojo:
        _require(case["canonical_task"] in roster.get(case["dimension"], []),
                 f"case canonical task is absent from frozen task_roster: {case['canonical_task']}")
        observed[case["dimension"]].add(case["canonical_task"])
        appearances[case["canonical_task"]].add(case["appearance"])
        if manifest["phase"] == "confirmation":
            # Native seed identifies the layout; evaluation_seed does not create
            # another layout. Model/arm/repeat rows must refer to the same instance.
            layouts = layout_instances[case["canonical_task"]]
            layout = (case["appearance"], case["seed"])
            _require(layout not in layouts or layouts[layout] == case["instance_id"],
                     f"confirmation native layout has multiple source instances: {case['canonical_task']}/{layout}")
            layouts[layout] = case["instance_id"]
    if manifest["phase"] == "confirmation":
        _require(set(roster) == set(DOJO_DIMENSIONS), "confirmation requires the full five-dimension RoboDojo task_roster")
        for dimension, count in DOJO_TASK_COUNTS.items():
            _require(len(roster[dimension]) == count, f"confirmation task_roster requires {count} canonical tasks in {dimension}")
            missing = set(roster[dimension]) - observed[dimension]
            _require(not missing, f"confirmation missing canonical tasks in {dimension}: {sorted(missing)}")
        for task in roster["Generalization"]:
            _require(appearances[task] == {"standard", "randomized"}, f"confirmation requires both Generalization appearances for {task}")
        for dimension, tasks in roster.items():
            expected_layouts = {"standard": 2, "randomized": 3} if dimension == "Generalization" else {None: 5}
            for task in tasks:
                counts = Counter(appearance for appearance, _ in layout_instances[task])
                _require(dict(counts) == expected_layouts,
                         f"confirmation frozen layout design requires {expected_layouts} distinct native layouts for {task}; found {dict(counts)}")
    return roster


def _validate_matrix(manifest, planned, expected_models, required_arms):
    matrix = manifest.get("matrix")
    if matrix is None and manifest["phase"] == "pilot":
        return
    _require(isinstance(matrix, dict), "confirmation requires an explicit matrix with models/variants/repeats")
    for field, allowed in (("models", MODELS), ("variants", VARIANTS)):
        values = matrix.get(field)
        _require(isinstance(values, list) and values and all(value in allowed for value in values), f"invalid matrix.{field}")
        _require(len(values) == len(set(values)), f"duplicate matrix.{field}")
    _require(set(matrix["models"]) == set(expected_models), "matrix.models does not cover the protocol models")
    _require(required_arms <= set(matrix["variants"]), "matrix.variants omits arms required by the frozen primary contrasts")
    declared_repeats = matrix.get("repeats")
    observed_repeats = {case["repeat"] for case in planned}
    if _integer(declared_repeats):
        _require(declared_repeats > 0 and len(observed_repeats) == declared_repeats,
                 "matrix repeat count does not match planned repeat labels")
        repeats = observed_repeats
    else:
        _require(isinstance(declared_repeats, list) and declared_repeats and all(_integer(repeat) and repeat >= 0 for repeat in declared_repeats), "matrix.repeats must be a positive count or nonempty integer-label array")
        _require(len(declared_repeats) == len(set(declared_repeats)), "duplicate matrix repeat labels")
        repeats = set(declared_repeats)
    for benchmark in sorted({case["benchmark"] for case in planned}):
        cases = [case for case in planned if case["benchmark"] == benchmark]
        conditions = {(case["model"], case["variant"]) for case in cases}
        expected_conditions = set(itertools.product(matrix["models"], matrix["variants"]))
        _require(conditions == expected_conditions, f"incomplete planned condition coverage for {benchmark}: matrix models/variants do not match cases")
        source_instances = {case["instance_id"] for case in cases}
        expected_grid = set(itertools.product(source_instances, repeats))
        for model, variant in sorted(expected_conditions):
            grid = {(case["instance_id"], case["repeat"]) for case in cases if (case["model"], case["variant"]) == (model, variant)}
            _require(grid == expected_grid, f"incomplete planned instance/repeat coverage for {benchmark}/{model}/{variant}")


def validate_inputs(manifest, results, protocol=None):
    _require(isinstance(manifest, dict) and manifest.get("schema") == "t3-case-manifest-v1", "manifest schema must be t3-case-manifest-v1")
    _require(manifest.get("phase") in ("pilot", "confirmation"), "manifest.phase must explicitly be pilot or confirmation")
    planned = manifest.get("cases")
    _require(isinstance(planned, list) and planned, "manifest.cases must be a nonempty array")
    supplied_protocol = protocol is not None
    protocol = {} if protocol is None else protocol
    _require(isinstance(protocol, dict), "protocol must be an object")
    if supplied_protocol:
        _require(protocol.get("schema") == "t3-execution-protocol-v1", "unsupported execution protocol schema")
    analysis = protocol.get("analysis", {})
    _require(isinstance(analysis, dict), "protocol.analysis must be an object")
    contrasts = manifest.get("primary_contrasts", analysis.get("prespecified_interface_contrasts_per_model", CONTRASTS))
    _require(isinstance(contrasts, (list, tuple)) and contrasts, "primary_contrasts must be nonempty")
    seen_contrasts = set()
    for pair in contrasts:
        _require(isinstance(pair, (list, tuple)) and len(pair) == 2, "each contrast must name two arms")
        _require(all(arm in VARIANTS for arm in pair) and pair[0] != pair[1], f"invalid primary contrast: {pair}")
        identity = tuple(sorted(pair))
        _require(identity not in seen_contrasts, f"duplicate primary contrast: {pair}")
        seen_contrasts.add(identity)
    contrasts = [tuple(pair) for pair in contrasts]
    cases, identities, physical_ids, logical_ids = {}, {}, {}, set()
    groups = defaultdict(lambda: defaultdict(list))
    for case in planned:
        _validate_case(case)
        case_id, instance_id = case["case_id"], case["instance_id"]
        _require(case_id not in cases, f"duplicate manifest case_id: {case_id}")
        physical = tuple(case[field] for field in INSTANCE_FIELDS)
        _require(instance_id not in identities or identities[instance_id] == physical, f"instance identity changes across arms/models/repeats: {instance_id}")
        _require(physical not in physical_ids or physical_ids[physical] == instance_id, f"same physical instance has multiple instance_ids: {instance_id}")
        logical = (instance_id, case["model"], case["variant"], case["repeat"])
        _require(logical not in logical_ids, f"duplicate logical condition/repeat: {logical}")
        identities[instance_id], physical_ids[physical] = physical, instance_id
        logical_ids.add(logical)
        cases[case_id] = case
        groups[(case["benchmark"], case["model"], case["variant"])][instance_id].append(case)
    canonical_dimensions = defaultdict(set)
    for case in planned:
        canonical_dimensions[(case["benchmark"], case["canonical_task"])].add(case["dimension"])
    for identity, labels in canonical_dimensions.items():
        _require(len(labels) == 1, f"canonical task assigned to multiple dimensions: {identity}")
    benchmarks = sorted({case["benchmark"] for case in planned})
    if manifest["phase"] == "confirmation":
        _require(len(benchmarks) == 1, "confirmation must use one selected benchmark; do not pool candidate suites")
    # A truncated results file is allowed. A differently paired manifest is not.
    for benchmark in benchmarks:
        grids = []
        for key, instances in groups.items():
            if key[0] == benchmark:
                grids.append((key, {(case["instance_id"], case["repeat"]) for rows in instances.values() for case in rows}))
        for key, grid in grids[1:]:
            _require(grid == grids[0][1], f"unmatched planned instance/repeat grid: {key} versus {grids[0][0]}")
    dimensions = manifest.get("robodojo_dimensions")
    if dimensions is not None:
        _require(isinstance(dimensions, list) and len(dimensions) == 5 and all(_text(d) for d in dimensions), "robodojo_dimensions must contain five true labels")
        _require(set(dimensions) == set(DOJO_DIMENSIONS), "robodojo_dimensions must be the five exact official source labels")
    observed_dimensions = {case["dimension"] for case in planned if case["benchmark"] == "robodojo_xpl_rgb"}
    _require(len(observed_dimensions) <= 5, "RoboDojo has more than five capability dimensions")
    _require(len({d.casefold() for d in observed_dimensions}) == len(observed_dimensions), "RoboDojo dimension aliases would change weights")
    if dimensions is not None:
        _require(observed_dimensions <= set(dimensions), "observed RoboDojo dimension does not match the declared true labels")
    roster = _validate_roster(manifest, planned)
    references = manifest.get("baseline_references", [])
    _require(isinstance(references, list) and all(isinstance(ref, dict) for ref in references), "baseline_references must be a list of historical metadata objects")
    for ref in references:
        rate = ref.get("success_rate")
        _require(rate is None or (_number(rate) and 0 <= rate <= 1), "historical success_rate must be a proportion, not percent")
    seen_executions, valid, attempts = set(), {}, defaultdict(list)
    for row in results:
        _validate_outcome(row, cases, seen_executions, valid)
        attempts[row["case"]["case_id"]].append(row)
    issues = []
    required_arms = {"native", "reg-ts"} if manifest["phase"] == "pilot" else {arm for pair in contrasts for arm in pair}
    expected_models = protocol.get("models", MODELS)
    _require(isinstance(expected_models, (list, tuple)) and expected_models and all(model in MODELS for model in expected_models), "protocol models are invalid")
    _validate_matrix(manifest, planned, expected_models, required_arms)
    for benchmark in benchmarks:
        for model in expected_models:
            present = {key[2] for key in groups if key[:2] == (benchmark, model)}
            missing = sorted(required_arms - present)
            if missing:
                issues.append(f"{benchmark}/{model}: absent planned arms {', '.join(missing)}")
    weighted_groups = {}
    for key in sorted(groups):
        instances = {
            instance_id: {"case": sorted(rows, key=lambda row: row["repeat"])[0],
                          "cases": sorted(rows, key=lambda row: row["repeat"]), "weight": 0.0}
            for instance_id, rows in sorted(groups[key].items())
        }
        if key[0] != "robodojo_xpl_rgb":
            for instance in instances.values():
                instance["weight"] = 1 / len(instances)
        else:
            by_dimension = defaultdict(lambda: defaultdict(list))
            for instance_id, instance in instances.items():
                case = instance["case"]
                by_dimension[case["dimension"]][case["canonical_task"]].append(instance_id)
            if len(by_dimension) != 5:
                issues.append(f"{'/'.join(key)}: {5 - len(by_dimension)} capability dimensions absent; target mass remains unknown")
            for dimension, tasks in sorted(by_dimension.items()):
                missing_tasks = set(roster[dimension]) - set(tasks)
                if missing_tasks:
                    issues.append(f"{'/'.join(key)}/{dimension}: missing frozen canonical tasks {sorted(missing_tasks)}; their weight remains unknown")
                for task, ids in sorted(tasks.items()):
                    strata = defaultdict(list)
                    for instance_id in ids:
                        appearance = instances[instance_id]["case"]["appearance"] if dimension == "Generalization" else None
                        strata[appearance].append(instance_id)
                    expected_strata = ("standard", "randomized") if dimension == "Generalization" else (None,)
                    for appearance in expected_strata:
                        members = strata.get(appearance, [])
                        if not members:
                            issues.append(f"{'/'.join(key)}/{dimension}/{task}: missing {appearance} appearance; its half remains unknown")
                            continue
                        weight = 1 / (5 * len(roster[dimension]) * len(expected_strata) * len(members))
                        for instance_id in members:
                            instances[instance_id]["weight"] = weight
        weighted_groups[key] = instances
    return Dataset(manifest, cases, valid, attempts, weighted_groups, contrasts, sorted(set(issues)), protocol)


def metric_value(row, metric):
    if metric == "success":
        return float(row["environment_success"])
    if metric == "score":
        return row.get("score")
    usage = row.get("usage", {})
    if metric == "uncached_input_tokens":
        incoming, cached = usage.get("input_tokens"), usage.get("cached_input_tokens")
        return incoming - cached if incoming is not None and cached is not None else None
    if metric in USAGE_FIELDS:
        return usage.get(metric)
    if metric in ("wall_s", "policy_wall_s"):
        return row.get(metric)
    return row.get("metrics", {}).get("model_generations" if metric == "turns" else metric)


def metric_complete(row, metric):
    if metric_value(row, metric) is None:
        return False
    return metric not in USAGE_FIELDS or (row.get("usage", {}).get("complete") is True and row.get("usage", {}).get("missing_attempts") == 0)


def _rng(seed, *labels):
    key = json.dumps([seed, *labels], sort_keys=True, separators=(",", ":"))
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(), "big"))


def _quantile(ordered, probability):
    at = (len(ordered) - 1) * probability
    low, high = math.floor(at), math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def wilson(successes, total, alpha):
    if not total:
        return None
    z = statistics.NormalDist().inv_cdf(1 - alpha / 2)
    p, z2 = successes / total, z * z
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / (1 + z2 / total)
    return [max(0.0, center - half), min(1.0, center + half)]


def _cluster_blocks(instances, values):
    strata = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for instance_id, value in sorted(values.items()):
        instance = instances[instance_id]
        case, weight = instance["case"], instance["weight"]
        stratum = case["dimension"] or "__suite__"
        task = case["canonical_task"]
        block = strata[stratum][task]
        block[0] += weight * value
        block[1] += weight
    blocks = {label: [tuple(block) for _, block in sorted(tasks.items())] for label, tasks in sorted(strata.items())}
    return blocks


def clustered_inference(instances, values, *, seed, label, bootstrap_samples, permutations, alpha,
                        test=False, alternative="two-sided", null_value=0.0):
    blocks = _cluster_blocks(instances, values)
    total_weight = math.fsum(weight for group in blocks.values() for _, weight in group)
    estimate = math.fsum(numerator for group in blocks.values() for numerator, _ in group) / total_weight if total_weight else None
    counts = {stratum: len(group) for stratum, group in blocks.items()}
    result = {"estimate": estimate, "n_instances": len(values), "target_weight": total_weight,
              "task_clusters": sum(counts.values()), "clusters_by_stratum": counts,
              "ci": None, "ci_status": "no_complete_instances", "p_raw": None,
              "p_status": "not_requested", "confidence_level": 1 - alpha}
    if not blocks:
        return result
    if min(counts.values()) < 2:
        result["ci_status"] = "unavailable_singleton_task_stratum"
    else:
        rng = _rng(seed, label, "cluster_bootstrap")
        prepared = [(group, math.fsum(weight for _, weight in group) / total_weight) for group in blocks.values()]
        draws = []
        for _ in range(bootstrap_samples):
            value = 0.0
            for group, mass in prepared:
                numerator, denominator = 0.0, 0.0
                for _ in range(len(group)):
                    n, d = group[rng.randrange(len(group))]
                    numerator += n
                    denominator += d
                value += mass * numerator / denominator
            draws.append(value)
        draws.sort()
        result.update(ci=[_quantile(draws, alpha / 2), _quantile(draws, 1 - alpha / 2)], ci_status="task_cluster_percentile_bootstrap")
    if test:
        contributions = [(numerator - null_value * weight) / total_weight for group in blocks.values() for numerator, weight in group]
        if len(contributions) < 2:
            result["p_status"] = "unavailable_fewer_than_two_tasks"
        else:
            rng = _rng(seed, label, "cluster_sign_flip")
            observed = estimate - null_value
            threshold = abs(observed) if alternative == "two-sided" else observed
            extreme = 0
            for _ in range(permutations):
                permuted = math.fsum(value if rng.getrandbits(1) else -value for value in contributions)
                statistic = abs(permuted) if alternative == "two-sided" else permuted
                if statistic + 1e-12 >= threshold:
                    extreme += 1
            result.update(p_raw=(extreme + 1) / (permutations + 1),
                          p_status=f"task_cluster_{alternative}_sign_flip_add_one", null_value=null_value,
                          permutation_extreme=extreme, permutation_draws=permutations)
    return result


def _complete_instance_values(dataset, instances, metric):
    values = {}
    for instance_id, instance in instances.items():
        rows = [dataset.valid.get(case["case_id"]) for case in instance["cases"]]
        if all(row is not None and metric_complete(row, metric) for row in rows):
            values[instance_id] = statistics.fmean(metric_value(row, metric) for row in rows)
    return values


def _observed_target(dataset, instances, metric):
    contributions, weights = [], []
    for instance in instances.values():
        weight = instance["weight"] / len(instance["cases"])
        for case in instance["cases"]:
            row = dataset.valid.get(case["case_id"])
            if row is not None and metric_complete(row, metric):
                contributions.append(weight * metric_value(row, metric))
                weights.append(weight)
    numerator, mass = math.fsum(contributions), min(1.0, math.fsum(weights))
    return min(mass, numerator) if metric == "success" else numerator, mass


def _summary_metrics(rows, expected):
    result = {}
    for metric in METRICS:
        observed = [metric_value(row, metric) for row in rows if metric_value(row, metric) is not None]
        complete = [metric_value(row, metric) for row in rows if metric_complete(row, metric)]
        result[metric] = {
            "expected_records": expected, "observed_n": len(observed), "complete_n": len(complete),
            "partial_n": len(observed) - len(complete), "missing_n": expected - len(observed),
            "complete": bool(expected) and len(complete) == expected,
            "observed_subtotal": math.fsum(observed) if observed and metric != "code_chars_median" else None,
            "total": math.fsum(complete) if expected and len(complete) == expected and metric != "code_chars_median" else None,
            "observed_mean": statistics.fmean(observed) if observed else None,
            "observed_median": statistics.median(observed) if observed else None,
            "complete_record_mean": statistics.fmean(complete) if complete else None,
            "complete_record_median": statistics.median(complete) if complete else None,
        }
    return result


def _failure_summary(rows):
    valid_failures = [row for row in rows if row["status"] == "valid" and not row["environment_success"]]
    operational = [row for row in rows if row["status"] != "valid"]
    return {
        "valid_environment_failures": len(valid_failures),
        "valid_failures_by_task": dict(sorted(Counter(row["case"]["task"] for row in valid_failures).items())),
        "valid_failures_by_canonical_task": dict(sorted(Counter(row["case"]["canonical_task"] for row in valid_failures).items())),
        "valid_failures_by_dimension": dict(sorted(Counter(row["case"]["dimension"] or "not_applicable" for row in valid_failures).items())),
        "valid_failure_categories": dict(sorted(Counter(row.get("failure_category") or "unclassified_no_adjudicated_category" for row in valid_failures).items())),
        "operational_attempts_by_status": dict(sorted(Counter(row["status"] for row in operational).items())),
        "operational_diagnostic_strings": dict(sorted(Counter(error for row in operational for error in row.get("errors", [])).items())),
        "classification_note": "Failure categories are supplied evidence, not guessed from diagnostic text. Operational errors are not environment failures.",
    }


def _breakdowns(dataset, instances, alpha):
    groups = defaultdict(list)
    for instance in instances.values():
        case = instance["case"]
        for level, label in (("dimension", case["dimension"]), ("task", case["task"]),
                             ("canonical_task", case["canonical_task"]), ("appearance", case["appearance"])):
            if label is not None:
                groups[(level, label)].extend(instance["cases"])
    result = []
    for (level, label), cases in sorted(groups.items()):
        rows = [dataset.valid[case["case_id"]] for case in cases if case["case_id"] in dataset.valid]
        successes = sum(row["environment_success"] for row in rows)
        result.append({"level": level, "label": label, "planned_cases": len(cases), "valid_cases": len(rows),
                       "successes": successes, "pooled_success_rate": successes / len(rows) if rows else None,
                       "descriptive_unweighted_wilson_ci": wilson(successes, len(rows), alpha), "exploratory": True})
    return result


def _repeat_summary(dataset, instances, options, label):
    repeats = sorted({case["repeat"] for instance in instances.values() for case in instance["cases"]})
    summaries = []
    for first, second in itertools.combinations(repeats, 2):
        planned, differences, discordant = 0, {}, 0
        for instance_id, instance in instances.items():
            by_repeat = {case["repeat"]: case for case in instance["cases"]}
            if first not in by_repeat or second not in by_repeat:
                continue
            planned += 1
            a = dataset.valid.get(by_repeat[first]["case_id"])
            b = dataset.valid.get(by_repeat[second]["case_id"])
            if a is not None and b is not None:
                difference = int(b["environment_success"]) - int(a["environment_success"])
                differences[instance_id] = difference
                discordant += difference != 0
        inference = clustered_inference(instances, differences, label=[*label, "repeats", first, second], **options)
        summaries.append({"first_repeat": first, "second_repeat": second, "planned_instances": planned,
                          "paired_instances": len(differences), "discordant_instances": discordant,
                          "discordance_rate": discordant / len(differences) if differences else None,
                          "unweighted_mean_success_difference": statistics.fmean(differences.values()) if differences else None,
                          "weighted_difference_inference": inference})
    return {"repeat_labels": repeats, "pairs": summaries,
            "interpretation": "Observed repeat differences only. Two repeats do not certify low variance, stability, or absence of an effect."}


def summarize_group(dataset, key, instances, options):
    cases = [case for instance in instances.values() for case in instance["cases"]]
    rows = [dataset.valid[case["case_id"]] for case in cases if case["case_id"] in dataset.valid]
    attempts = sorted((row for case in cases for row in dataset.attempts.get(case["case_id"], [])), key=lambda row: row["execution_id"])
    successes = sum(row["environment_success"] for row in rows)
    contribution, observed_weight = _observed_target(dataset, instances, "success")
    design_weight = math.fsum(instance["weight"] for instance in instances.values())
    complete = len(rows) == len(cases) and math.isclose(design_weight, 1.0, abs_tol=1e-12)
    bounds = [max(0.0, contribution), min(1.0, contribution + max(0.0, 1 - observed_weight))]
    values = _complete_instance_values(dataset, instances, "success")
    inference = clustered_inference(instances, values, label=[*key, "success"], **options)
    score_contribution, score_weight = _observed_target(dataset, instances, "score")
    scores = [row["score"] for row in rows if row.get("score") is not None]
    summary = {
        "benchmark": key[0], "model": key[1], "variant": key[2], "planned_cases": len(cases),
        "estimand": ("exploratory_frozen_task_subset_macro" if dataset.manifest["phase"] == "pilot" else "official_42_task_macro") if key[0] == "robodojo_xpl_rgb" else "frozen_manifest_instance_mean",
        "valid_cases": len(rows), "missing_cases": len(cases) - len(rows),
        "missing_case_ids": sorted(case["case_id"] for case in cases if case["case_id"] not in dataset.valid),
        "planned_instances": len(instances), "complete_instances": len(values),
        "coverage": len(rows) / len(cases), "primary_complete": complete,
        "successes": successes, "pooled_success_rate": successes / len(rows) if rows else None,
        "pooled_descriptive_wilson_ci": wilson(successes, len(rows), options["alpha"]),
        "primary_success_rate": contribution if complete else None,
        "observed_only_primary_rate": contribution / observed_weight if observed_weight else None,
        "primary_success_bounds": bounds, "observed_target_weight": observed_weight,
        "planned_target_weight": design_weight, "unrepresented_target_weight": max(0.0, 1 - design_weight),
        "task_cluster_inference": inference,
        "ci_estimand": "complete-instance observed subset; conditional on exclusions when incomplete",
        "headroom": {"observed_only": 1 - contribution / observed_weight if observed_weight else None,
                     "full_target_bounds": [1 - bounds[1], 1 - bounds[0]]},
        "process_score": {"observed_cases": len(scores), "observed_target_weight": score_weight,
                          "primary_weighted_mean": score_contribution if len(scores) == len(cases) and math.isclose(design_weight, 1.0, abs_tol=1e-12) else None,
                          "observed_only_weighted_mean": score_contribution / score_weight if score_weight else None,
                          "pooled_mean": statistics.fmean(scores) if scores else None,
                          "pooled_median": statistics.median(scores) if scores else None,
                          "note": "Official process Score in source units; never substituted for binary success."},
        "failures": _failure_summary(attempts), "exploratory_breakdowns": _breakdowns(dataset, instances, options["alpha"]),
        "repeat_variability": _repeat_summary(dataset, instances, options, list(key)),
        "instances": [{"instance_id": instance_id, "task": instance["case"]["task"],
                       "canonical_task": instance["case"]["canonical_task"],
                       "dimension": instance["case"]["dimension"], "appearance": instance["case"]["appearance"],
                       "primary_weight": instance["weight"], "repeats": [case["repeat"] for case in instance["cases"]],
                       "complete_repeat_mean_success": values.get(instance_id)} for instance_id, instance in instances.items()],
    }
    operational = [row for row in attempts if row["status"] != "valid"]
    resources = {"benchmark": key[0], "model": key[1], "variant": key[2],
                 "valid": _summary_metrics(rows, len(cases)),
                 "operational_failed_attempts": _summary_metrics(operational, len(operational)),
                 "all_recorded_attempts": _summary_metrics(attempts, len(attempts)),
                 "recorded_attempts": len(attempts), "operational_attempts": len(operational),
                 "missing_valid_cases": len(cases) - len(rows),
                 "usage_incomplete_executions": [row["execution_id"] for row in attempts if not all(metric_complete(row, field) for field in REQUIRED_ACCOUNTING if field in USAGE_FIELDS)],
                 "usage_missing_attempts_reported": sum(row.get("usage", {}).get("missing_attempts") or 0 for row in attempts),
                 "usage_missing_attempts_unknown_records": sum(row.get("usage", {}).get("missing_attempts") is None for row in attempts)}
    return summary, resources


def _paired_discordance(dataset, left, right):
    counts = Counter({"both_success": 0, "a_only_success": 0, "b_only_success": 0, "both_failure": 0})
    planned = 0
    for instance_id, instance in left.items():
        a_cases = {case["repeat"]: case for case in instance["cases"]}
        b_cases = {case["repeat"]: case for case in right[instance_id]["cases"]}
        for repeat, case in a_cases.items():
            planned += 1
            a, b = dataset.valid.get(case["case_id"]), dataset.valid.get(b_cases[repeat]["case_id"])
            if a is None or b is None:
                continue
            success_a, success_b = a["environment_success"], b["environment_success"]
            category = "both_success" if success_a and success_b else "a_only_success" if success_a else "b_only_success" if success_b else "both_failure"
            counts[category] += 1
    matched = sum(counts.values())
    return {**counts, "planned_repeat_pairs": planned, "observed_repeat_pairs": matched,
            "unobserved_repeat_pairs": planned - matched,
            "discordance_rate": (counts["a_only_success"] + counts["b_only_success"]) / matched if matched else None,
            "note": "Descriptive matched-repeat counts; inference aggregates repeats and clusters by task."}


def _comparisons(dataset, summaries, options, noninferiority_margin=None):
    by_key = {(row["benchmark"], row["model"], row["variant"]): row for row in summaries}
    suite_models = sorted({key[:2] for key in dataset.groups})
    comparisons = []
    for benchmark, model in suite_models:
        for a, b in dataset.contrasts:
            a_key, b_key = (benchmark, model, a), (benchmark, model, b)
            outcomes = ("success", "observed_cost_usd") + (("success_noninferiority",) if noninferiority_margin is not None else ())
            for outcome in outcomes:
                row = {"benchmark": benchmark, "model": model, "a": a, "b": b, "outcome": outcome,
                       "direction": "a minus b", "exploratory": dataset.manifest["phase"] == "pilot",
                       "full_manifest_difference": None, "full_manifest_difference_bounds": None,
                       "p_raw": None, "p_holm": None, "status": "skipped_absent_manifest_arm"}
                is_noninferiority = outcome == "success_noninferiority"
                if is_noninferiority:
                    row["noninferiority_margin"] = noninferiority_margin
                    row["alternative"] = "A minus B is greater than minus the explicitly supplied margin"
                if a_key not in dataset.groups or b_key not in dataset.groups:
                    row["absent_arms"] = [key[2] for key in (a_key, b_key) if key not in dataset.groups]
                    comparisons.append(row)
                    continue
                left, right = dataset.groups[a_key], dataset.groups[b_key]
                metric = "success" if is_noninferiority else outcome
                a_values = _complete_instance_values(dataset, left, metric)
                b_values = _complete_instance_values(dataset, right, metric)
                differences = {instance_id: a_values[instance_id] - b_values[instance_id] for instance_id in sorted(a_values.keys() & b_values.keys())}
                inference = clustered_inference(left, differences, label=[benchmark, model, a, b, outcome], test=True,
                                                alternative="greater" if is_noninferiority else "two-sided",
                                                null_value=-noninferiority_margin if is_noninferiority else 0.0, **options)
                full = len(differences) == len(left) and math.isclose(sum(item["weight"] for item in left.values()), 1.0, abs_tol=1e-12)
                row.update(status="complete_matched_outcomes" if full else "incomplete_complete_pair_sensitivity_only",
                           planned_instances=len(left), paired_complete_instances=len(differences),
                           excluded_instance_ids=sorted(left.keys() - differences.keys()),
                           paired_target_weight=inference["target_weight"], inference=inference,
                           observed_complete_pair_difference=inference["estimate"],
                           full_manifest_difference=inference["estimate"] if full else None,
                           p_raw=inference["p_raw"])
                if metric == "success":
                    a_summary, b_summary = by_key[a_key], by_key[b_key]
                    a_low, a_high = a_summary["primary_success_bounds"]
                    b_low, b_high = b_summary["primary_success_bounds"]
                    row["full_manifest_difference_bounds"] = [max(-1.0, a_low - b_high), min(1.0, a_high - b_low)]
                    row["paired_repeat_discordance"] = _paired_discordance(dataset, left, right)
                    row["instance_differences"] = {"a_higher": sum(value > 0 for value in differences.values()),
                                                   "b_higher": sum(value < 0 for value in differences.values()),
                                                   "tied": sum(value == 0 for value in differences.values()),
                                                   "mean_absolute_repeat_mean_difference": statistics.fmean(abs(value) for value in differences.values()) if differences else None}
                comparisons.append(row)
    families = defaultdict(list)
    for row in comparisons:
        families[(row["model"], row["outcome"])].append(row)
    for (model, outcome), rows in families.items():
        # Unavailable contrasts reserve p=1 slots; absent arms never silently
        # shrink the frozen family. Pilot suites are corrected together.
        ordered = sorted(rows, key=lambda row: (row["p_raw"] if row["p_raw"] is not None else 1.0, row["benchmark"], row["a"], row["b"]))
        running = 0.0
        for index, row in enumerate(ordered):
            adjusted = min(1.0, (len(rows) - index) * (row["p_raw"] if row["p_raw"] is not None else 1.0))
            running = max(running, adjusted)
            row.update(holm_family=f"{model}/{outcome}", holm_family_size=len(rows))
            if row["p_raw"] is not None:
                row["p_holm"] = running
    return comparisons


def _planning(dataset, alpha, target_power, planning_n, discordances, iccs, effects):
    result = []
    normal = statistics.NormalDist()
    for benchmark, model in sorted({key[:2] for key in dataset.groups}):
        key = next(key for key in dataset.groups if key[:2] == (benchmark, model))
        instances = dataset.groups[key]
        mass = sum(item["weight"] for item in instances.values())
        weights = [item["weight"] / mass for item in instances.values()]
        effective_ratio = 1 / sum(weight * weight for weight in weights) / len(weights)
        tasks = Counter((item["case"]["dimension"], item["case"]["canonical_task"]) for item in instances.values())
        sizes = list(tasks.values())
        n = planning_n or len(instances)
        mean_size = n / len(sizes)
        cv2 = statistics.pvariance(sizes) / statistics.fmean(sizes) ** 2 if len(sizes) > 1 else 0.0
        family_size = len(dataset.contrasts) * len({key[0] for key in dataset.groups if key[1] == model})
        for correction, level in (("nominal", alpha), ("bonferroni_family_sensitivity", alpha / family_size)):
            z = normal.inv_cdf(1 - level / 2)
            for discordance in discordances:
                for icc in iccs:
                    design_effect = max(1.0, 1 + ((1 + cv2) * mean_size - 1) * icc)
                    effective_n = n * effective_ratio / design_effect
                    se = math.sqrt(discordance / effective_n)
                    mde = (z + normal.inv_cdf(target_power)) * se
                    powers = []
                    for effect in effects:
                        feasible = effect <= discordance
                        power = 1 - normal.cdf(z - effect / se) + normal.cdf(-z - effect / se) if feasible else None
                        powers.append({"effect": effect, "approximate_power": power, "feasible_given_discordance": feasible})
                    result.append({"benchmark": benchmark, "model": model, "planned_instances": n,
                                   "assumed_task_clusters": len(sizes), "weight_effective_n_ratio": effective_ratio,
                                   "assumed_discordance": discordance, "assumed_task_icc": icc,
                                   "design_effect": design_effect, "effective_n": effective_n,
                                   "multiplicity": correction, "two_sided_alpha": level, "target_power": target_power,
                                   "approximate_mde": mde, "mde_feasible_given_discordance": mde <= discordance,
                                   "power_sensitivity": powers})
    return {"method": "Normal approximation for paired binary mean differences, Var(D) approximately discordance; Kish weight factor and unequal-task-size design effect.",
            "assumptions": ["Discordance and task ICC are sensitivity assumptions, not estimates from two repeats.",
                            "Repeated model outcomes do not multiply the independent instance count.",
                            "Task count and relative task sizes are held fixed when planning_n changes; this models more instances within the same task structure.",
                            "The Kish/design-effect approximation does not replace simulation for a final stratified clustered design.",
                            "Bonferroni is a conservative planning proxy for Holm, not the observed Holm rejection threshold.",
                            "MDE and power are planning sensitivities, never evidence of empirical effect absence."],
            "scenarios": result}


def _recommendation(data):
    reasons = []
    if data["phase"] == "pilot":
        reasons.append("Pilot comparisons are exploratory and cannot establish a final interface default.")
    if data["status"] != "complete":
        reasons.append("Incomplete outcome/design/accounting coverage prevents a definitive default claim.")
    if reasons:
        return {"status": "insufficient_evidence", "variant": None, "reasons": reasons,
                "equivalence_or_noninferiority_claim": False}
    # A stricter-than-NI, reference-relative rule: require demonstrated success
    # superiority AND lower cost, never interpret nonsignificance as equality.
    alpha = data["settings"]["alpha"]
    supports = defaultdict(set)
    lookups = {(row["model"], row["a"], row["b"], row["outcome"]): row for row in data["comparisons"]}
    for row in data["comparisons"]:
        if row["outcome"] != "success" or "reg-ts" not in (row["a"], row["b"]):
            continue
        cost = lookups[(row["model"], row["a"], row["b"], "observed_cost_usd")]
        sign = 1 if row["b"] == "reg-ts" else -1
        candidate = row["a"] if sign == 1 else row["b"]
        if all(item.get("status") == "complete_matched_outcomes" and item.get("p_holm") is not None and item["p_holm"] < alpha and item.get("inference", {}).get("ci") is not None for item in (row, cost)):
            if sign * row["full_manifest_difference"] > 0 and sign * cost["full_manifest_difference"] < 0:
                supports[row["model"]].add(candidate)
    models = sorted({row["model"] for row in data["success_rates"]})
    common = set.intersection(*(supports[model] for model in models)) if models else set()
    if len(common) == 1:
        return {"status": "supported_reference_relative_candidate", "variant": next(iter(common)),
                "reasons": ["This candidate improves success and cost versus reg-ts in every observed model under separate Holm outcome families.",
                            "This conservative reference-relative rule does not prove a global optimum across arms or models, and was not a registered noninferiority rule."],
                "equivalence_or_noninferiority_claim": False}
    return {"status": "insufficient_evidence", "variant": None,
            "reasons": ["No unique arm has demonstrated both success superiority and lower cost versus reg-ts in every model.",
                        "The default rule requires success superiority and lower cost; directional NI tests, if explicitly requested, do not establish equivalence or a global optimum."],
            "equivalence_or_noninferiority_claim": False}


def _baseline_comparisons(manifest, summaries):
    result = []
    for reference in manifest.get("baseline_references", []):
        rows = [row for row in summaries if all(reference.get(field) == row[field] for field in ("benchmark", "model", "variant"))]
        for row in rows:
            usable = reference.get("estimand") == "primary_success_rate" and _text(reference.get("source")) and reference.get("success_rate") is not None and row["primary_success_rate"] is not None
            if manifest["phase"] == "pilot" and row["benchmark"] == "robodojo_xpl_rgb":
                usable = False
            result.append({"benchmark": row["benchmark"], "model": row["model"], "variant": row["variant"],
                           "source": reference.get("source"), "historical_success_rate": reference.get("success_rate"),
                           "descriptive_delta_pp": 100 * (row["primary_success_rate"] - reference["success_rate"]) if usable else None,
                           "note": "Unpaired historical reference, not a matched control; comparability is not established by subtraction."})
    return result


def analyze(manifest, results, *, protocol=None, seed=20261126, bootstrap_samples=20000, permutations=20000,
            alpha=0.05, target_power=0.8, planning_n=None, discordances=(0.1, 0.3, 0.5),
            iccs=(0.0, 0.1, 0.3), effects=(0.05, 0.1), noninferiority_margin=None):
    _require(_integer(seed), "seed must be an integer")
    _require(_integer(bootstrap_samples) and bootstrap_samples > 0, "bootstrap_samples must be positive")
    _require(_integer(permutations) and permutations > 0, "permutations must be positive")
    _require(_number(alpha) and 0 < alpha < 1, "alpha must be between zero and one")
    _require(_number(target_power) and 0.5 < target_power < 1, "target_power must be between 0.5 and one")
    _require(planning_n is None or (_integer(planning_n) and planning_n > 0), "planning_n must be positive")
    _require(bool(discordances) and all(_number(q) and 0 < q <= 1 for q in discordances), "planning discordance must be in (0,1]")
    _require(bool(iccs) and all(_number(icc) and 0 <= icc <= 1 for icc in iccs), "planning ICC must be in [0,1]")
    _require(bool(effects) and all(_number(effect) and 0 < effect <= 1 for effect in effects), "planning effects must be in (0,1]")
    dataset = validate_inputs(manifest, results, protocol)
    declared_margin = manifest.get("noninferiority_margin")
    if declared_margin is not None:
        _require(noninferiority_margin is None or noninferiority_margin == declared_margin,
                 "CLI and manifest noninferiority margins disagree")
        noninferiority_margin = declared_margin
    _require(noninferiority_margin is None or (_number(noninferiority_margin) and 0 < noninferiority_margin < 1),
             "noninferiority_margin must be an explicit success proportion in (0,1)")
    options = dict(seed=seed, bootstrap_samples=bootstrap_samples, permutations=permutations, alpha=alpha)
    summaries, resources = [], []
    for key, instances in dataset.groups.items():
        summary, resource = summarize_group(dataset, key, instances, options)
        summaries.append(summary)
        resources.append(resource)
    outcome_complete = len(dataset.valid) == len(dataset.cases) and not dataset.issues
    accounting_complete = all(all(resource["valid"][metric]["complete"] and resource["all_recorded_attempts"][metric]["complete"] for metric in REQUIRED_ACCOUNTING) for resource in resources)
    missing_ids = sorted(dataset.cases.keys() - dataset.valid.keys())
    missing_by_status = Counter()
    for case_id in missing_ids:
        attempts = dataset.attempts.get(case_id, [])
        status = "not_attempted" if not attempts else "infrastructure_or_unverified_only"
        missing_by_status[status] += 1
    data = {
        "schema": "t3-paired-analysis-v1", "phase": manifest["phase"],
        "status": "complete" if outcome_complete and accounting_complete else "incomplete",
        "exploratory": manifest["phase"] == "pilot",
        "settings": {**options, "target_power": target_power, "noninferiority_margin": noninferiority_margin},
        "coverage": {"planned_cases": len(dataset.cases), "valid_cases": len(dataset.valid),
                     "fraction": len(dataset.valid) / len(dataset.cases), "missing_case_ids": missing_ids,
                     "missing_by_status": dict(sorted(missing_by_status.items())),
                     "recorded_attempts": sum(len(rows) for rows in dataset.attempts.values()),
                     "operational_attempts": sum(row["status"] != "valid" for rows in dataset.attempts.values() for row in rows),
                     "outcome_complete": outcome_complete, "accounting_complete": accounting_complete,
                     "design_issues": dataset.issues},
        "weighting": {"robodojo_xpl_rgb": "1/5 per true capability dimension; equal canonical tasks within dimension; Generalization halves standard/randomized within each canonical task; equal original instances within task/appearance; equal planned repeats within instance.",
                      "other_benchmarks": "Equal original instances within each benchmark, then equal planned repeats within instance. Benchmarks are never pooled.",
                      "missing": "Unobserved repetitions and unrepresented dimension/appearance mass retain [0,1] success bounds; unknown is not failure.",
                      "cluster_unit": "canonical_task within benchmark and dimension; standard X and randomized X_random, their layouts and evaluation seeds remain one task block"},
        "primary_contrasts": [list(pair) for pair in dataset.contrasts],
        "contrast_source": "explicit manifest.primary_contrasts" if "primary_contrasts" in manifest else "execution protocol" if protocol else "embedded frozen T3 six",
        "success_rates": summaries, "cost_tokens": resources,
        "comparisons": _comparisons(dataset, summaries, options, noninferiority_margin),
        "planning": _planning(dataset, alpha, target_power, planning_n, discordances, iccs, effects),
        "baseline_references": manifest.get("baseline_references", []),
        "baseline_comparisons": _baseline_comparisons(manifest, summaries),
        "source_manifest_refs": manifest.get("source_manifest_refs", []),
        "task_roster": manifest.get("task_roster"), "matrix": manifest.get("matrix"),
        "protocol_sha256": manifest.get("protocol_sha256"),
        "attempts": [{"case_id": case_id, "execution_id": row["execution_id"], "status": row["status"],
                      "environment_success": row["environment_success"], "usage_complete": row.get("usage", {}).get("complete"),
                      "errors": row.get("errors", []), "evidence": row.get("evidence")}
                     for case_id in sorted(dataset.attempts) for row in sorted(dataset.attempts[case_id], key=lambda row: row["execution_id"])],
    }
    data["recommendation"] = _recommendation(data)
    return data


def _show(value, percent=False):
    if value is None:
        return "unknown"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_show(item, percent) for item in value) + "]"
    if isinstance(value, float):
        return f"{100 * value:.2f}%" if percent else f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] + ["| " + " | ".join(_show(value) for value in row) + " |" for row in rows]


def main_doc_snippet(data):
    recommendation = data["recommendation"]
    decision = recommendation["variant"] or "not established — insufficient evidence"
    lines = ["## T3 no-VLA interface ablation", "", f"Final configuration: **{decision}**.",
             f"Status: **{data['status'].upper()}**; phase: **{data['phase']}" + (" (exploratory)**." if data["exploratory"] else "**."),
             "No cross-benchmark pooling; missing outcomes are bounded, not scored as failures.", ""]
    if data["phase"] == "pilot" and any(row["benchmark"] == "robodojo_xpl_rgb" for row in data["success_rates"]):
        lines += ["RoboDojo pilot SR is an exploratory frozen-task subset macro score, not the official 42-task score or a matched paper comparison.", ""]
    lines += _table(["Benchmark", "Model", "Arm", "Valid/planned", "Primary SR", "Full-target bounds", "Mean observed USD"],
                    [[row["benchmark"], row["model"], row["variant"], f"{row['valid_cases']}/{row['planned_cases']}",
                      _show(row["primary_success_rate"], True), _show(row["primary_success_bounds"], True),
                      resource["valid"]["observed_cost_usd"]["observed_mean"]]
                     for row, resource in zip(data["success_rates"], data["cost_tokens"])])
    lines += ["", "Conclusion: " + " ".join(recommendation["reasons"]),
              "USD means use observed records only; partial accounting is not a complete cost estimate. Pooled SR and process Score are separate secondary quantities in REPORT.md."]
    if data["baseline_comparisons"]:
        lines += ["", "Historical paper/source comparisons (unpaired; not matched causal controls):"]
        for row in data["baseline_comparisons"]:
            lines.append(f"- {row['benchmark']}/{row['model']}/{row['variant']}: descriptive Δ={_show(row['descriptive_delta_pp'])} pp; source={_show(row['source'])}.")
    else:
        lines += ["", "Original-paper no-VLA Δ: unavailable; no compatible, sourced baseline reference was supplied. No historical result was invented or used as a paired control."]
    return "\n".join(lines) + "\n"


def render_report(data):
    coverage, settings = data["coverage"], data["settings"]
    lines = ["# T3 paired interface analysis", "", f"**{data['status'].upper()} — {data['phase']}" + ("; EXPLORATORY**" if data["exploratory"] else "**"), "",
             f"Validated outcomes: {coverage['valid_cases']}/{coverage['planned_cases']} ({100 * coverage['fraction']:.2f}%). Recorded attempts: {coverage['recorded_attempts']}; operational failed/unverified attempts: {coverage['operational_attempts']}.",
             "Infrastructure/unverified attempts are retained for operational cost and timing, never counted as environment failures. More than one valid result for a case is rejected; no best-of-retry selection.",
             "Incomplete reports provide full-target bounds and explicitly conditional complete-pair sensitivity estimates, not definitive effect or default claims.", "", "## Coverage and estimands", ""]
    lines += ["- " + issue for issue in coverage["design_issues"]]
    if data["phase"] == "pilot" and any(row["benchmark"] == "robodojo_xpl_rgb" for row in data["success_rates"]):
        lines += ["RoboDojo pilot primary SR is an exploratory frozen-task subset macro score, not the official 42-task score. No matched paper comparison or official-score historical delta is computed.", ""]
    lines += [f"- Outcome/design complete: {coverage['outcome_complete']}; usage/cost/wall accounting complete: {coverage['accounting_complete']}.",
              "- " + data["weighting"]["robodojo_xpl_rgb"], "- " + data["weighting"]["other_benchmarks"],
              "- Unobserved success is bounded by zero/one without imputing an outcome. Complete-pair exclusion sensitivity may be selected and cannot recover full-manifest effects.",
              "- Full missing-case IDs, true dimension/task/appearance labels and weights, and retained attempt evidence are in analysis.json.", ""]
    lines += _table(["Benchmark", "Model", "Arm", "Estimand", "Valid/planned", "Primary SR", "Observed-only weighted SR", "Full-target bounds", "Task-cluster CI (complete instances)", "Pooled SR", "Descriptive pooled Wilson"],
                    [[row["benchmark"], row["model"], row["variant"], row["estimand"], f"{row['valid_cases']}/{row['planned_cases']}",
                      _show(row["primary_success_rate"], True), _show(row["observed_only_primary_rate"], True),
                      _show(row["primary_success_bounds"], True), _show(row["task_cluster_inference"]["ci"], True),
                      _show(row["pooled_success_rate"], True), _show(row["pooled_descriptive_wilson_ci"], True)] for row in data["success_rates"]])
    lines += ["", "Wilson intervals above are descriptive for ordinary unweighted episode counts only. They ignore repeat/task dependence and are not inferential CIs for weighted primary rates.",
              "Task-cluster CIs are unavailable with any singleton task stratum; a zero-width bootstrap from one task would not measure uncertainty.", "", "## Prespecified benchmark-level comparisons", "",
              f"Direction is A−B. Positive success differences favor A; negative cost differences favor A. Seed={settings['seed']}; bootstrap={settings['bootstrap_samples']}; sign flips={settings['permutations']}; alpha={settings['alpha']}.",
              "Repeated results are averaged inside original instances before inference. One sign per canonical_task is shared by all its instances/appearances (X and X_random remain one task). Tasks are resampled within suite/dimension strata, preserving stratum mass. Sign-flip inference assumes symmetric/exchangeable independent task blocks under the null. Primary cost contrasts use the same benchmark weights as success; resource accounting also reports unweighted per-attempt summaries.",
              "Monte Carlo p=(1+extreme)/(B+1). Holm is separate per model and outcome family (success versus observed USD, plus optional directional NI). Skipped/unavailable contrasts reserve p=1 family slots. Candidate-suite pilot comparisons are exploratory and corrected together; confirmation has exactly one selected benchmark. Dimension/task breakdowns are descriptive/exploratory, not extra primary families.",
              f"Explicit noninferiority margin: {_show(settings['noninferiority_margin'])}. When supplied, the directional null is A−B <= −margin; cluster sign flips at that boundary assume symmetric cluster errors around the boundary shift. These tests form a separate Holm family and do not establish two-sided equivalence. Without a supplied margin no NI test is performed.", ""]
    lines += _table(["Benchmark", "Model", "A − B", "Outcome", "Complete instances", "Observed pair Δ", "Full-target Δ bounds", "Task-cluster CI", "Raw p", "Holm p", "Family n", "Status"],
                    [[row["benchmark"], row["model"], row["a"] + " − " + row["b"], row["outcome"], row.get("paired_complete_instances"),
                      row.get("observed_complete_pair_difference"), row["full_manifest_difference_bounds"], row.get("inference", {}).get("ci"),
                      row["p_raw"], row["p_holm"], row["holm_family_size"], row["status"]] for row in data["comparisons"]])
    lines += ["", "### Paired discordance (descriptive matched repeats)", ""]
    discordant = [row for row in data["comparisons"] if row["outcome"] == "success" and "paired_repeat_discordance" in row]
    lines += _table(["Benchmark/model", "A − B", "Observed/planned pairs", "Both success", "A only", "B only", "Both failure", "Discordance"],
                    [[row["benchmark"] + "/" + row["model"], row["a"] + " − " + row["b"],
                      f"{row['paired_repeat_discordance']['observed_repeat_pairs']}/{row['paired_repeat_discordance']['planned_repeat_pairs']}",
                      *[row["paired_repeat_discordance"][field] for field in ("both_success", "a_only_success", "b_only_success", "both_failure", "discordance_rate")]] for row in discordant])
    lines += ["", "## Resource accounting", "", "All valid episodes, including valid environment failures, enter valid-attempt summaries. Operational failed attempts are separate and also included in all-recorded totals. Unsubmitted/future attempts cannot be accounted by this input snapshot.",
              "Every metric has observed mean/median/subtotal and complete-record counts. Partial usage may contribute an explicitly observed subtotal, never a zero-filled complete total or a cost contrast. Uncached input is total input minus cached input only when both are known. USD is the normalized observed_cost_usd evidence, not a pricing estimate or an invoice assertion.",
              "Code length is the mean/median of episode-level code_chars_median, not a reconstructed pooled distribution of individual programs. Turns means model_generations.", ""]
    for scope in ("valid", "operational_failed_attempts", "all_recorded_attempts"):
        lines += [f"### {scope}", ""]
        lines += _table(["Benchmark/model/arm", "Metric", "Observed / expected", "Complete records", "Partial records", "Observed mean", "Observed median", "Observed subtotal", "Complete total"],
                        [["/".join(resource[field] for field in ("benchmark", "model", "variant")), metric,
                          f"{summary['observed_n']}/{summary['expected_records']}", summary["complete_n"], summary["partial_n"],
                          summary["observed_mean"], summary["observed_median"], summary["observed_subtotal"], summary["total"]]
                         for resource in data["cost_tokens"] for metric, summary in resource[scope].items()])
        lines.append("")
    lines += ["## Process Score (secondary, separate from success)", ""]
    lines += _table(["Benchmark/model/arm", "Observed cases", "Primary weighted Score", "Observed-only weighted Score", "Pooled Score mean", "Pooled Score median"],
                    [["/".join(row[field] for field in ("benchmark", "model", "variant")), *[row["process_score"][field] for field in ("observed_cases", "primary_weighted_mean", "observed_only_weighted_mean", "pooled_mean", "pooled_median")]] for row in data["success_rates"]])
    lines += ["", "## Pilot/readout: repeat differences, headroom, and failures", "",
              "Two repeats do not certify low variance. These are observed repeat differences, not variance-component estimates or evidence of effect absence. Headroom is one minus SR with missingness bounds; no ceiling/floor threshold was fitted to observed arm wins.", ""]
    lines += _table(["Benchmark/model/arm", "Observed-only headroom", "Full-target headroom bounds", "Environment failures", "Operational failures"],
                    [["/".join(row[field] for field in ("benchmark", "model", "variant")), _show(row["headroom"]["observed_only"], True),
                      _show(row["headroom"]["full_target_bounds"], True), row["failures"]["valid_environment_failures"],
                      sum(row["failures"]["operational_attempts_by_status"].values())] for row in data["success_rates"]])
    lines += [""] + _table(["Benchmark/model/arm", "Repeat B−A", "Paired/planned instances", "Discordance", "Weighted Δ", "Task-cluster CI"],
                           [["/".join(row[field] for field in ("benchmark", "model", "variant")), f"{pair['second_repeat']}−{pair['first_repeat']}",
                             f"{pair['paired_instances']}/{pair['planned_instances']}", pair["discordance_rate"],
                             pair["weighted_difference_inference"]["estimate"], pair["weighted_difference_inference"]["ci"]]
                            for row in data["success_rates"] for pair in row["repeat_variability"]["pairs"]])
    for row in data["success_rates"]:
        failures = row["failures"]
        lines += ["", "- " + "/".join(row[field] for field in ("benchmark", "model", "variant")) + ": environment failures by task " + _show(json.dumps(failures["valid_failures_by_task"], sort_keys=True)) + "; supplied categories " + _show(json.dumps(failures["valid_failure_categories"], sort_keys=True)) + "; operational statuses " + _show(json.dumps(failures["operational_attempts_by_status"], sort_keys=True)) + "."]
    lines += ["", "Unclassified failures remain unclassified; diagnostics are not silently turned into adjudicated failure mechanisms.", "", "## Planning MDE / power sensitivity (not post-hoc evidence)", "", data["planning"]["method"], ""]
    lines += ["- " + assumption for assumption in data["planning"]["assumptions"]]
    lines += [""] + _table(["Benchmark/model", "n", "Assumed q", "Assumed ICC", "Multiplicity", "Effective n", "MDE", "MDE feasible", "Effect: power"],
                           [[row["benchmark"] + "/" + row["model"], row["planned_instances"], row["assumed_discordance"], row["assumed_task_icc"],
                             row["multiplicity"], row["effective_n"], _show(row["approximate_mde"], True), row["mde_feasible_given_discordance"],
                             "; ".join(f"{_show(power['effect'], True)}: {_show(power['approximate_power'])}" for power in row["power_sensitivity"])] for row in data["planning"]["scenarios"]])
    lines += ["", "## Default recommendation and main-document fill-in", "", main_doc_snippet(data), "## Reproducibility", "",
              "analysis.json retains settings, input hashes, full coverage, weighting, conditional inference, separate operational attempts, supplied historical metadata, and planning assumptions. Results are sorted before seeded calculations; input line order does not select a retry or change the inferential sample.",
              "CIs are marginal percentile task-cluster intervals, not simultaneous intervals. Holm adjusts tests, not CIs. No equivalence/noninferiority claim is made from nonsignificance. Any supported alternative is reference-relative, not a certified all-arm optimum.", ""]
    return "\n".join(lines)


def _csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(data, out):
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (out / "analysis.json").write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out / "REPORT.md").write_text(render_report(data), encoding="utf-8")
    (out / "MAIN_DOC_SNIPPET.md").write_text(main_doc_snippet(data), encoding="utf-8")
    success_rows = []
    for row in data["success_rates"]:
        ci, wilson_ci = row["task_cluster_inference"]["ci"], row["pooled_descriptive_wilson_ci"]
        success_rows.append({"benchmark": row["benchmark"], "model": row["model"], "variant": row["variant"],
                             "phase": data["phase"], "analysis_status": data["status"],
                             "estimand": row["estimand"],
                             "planned_cases": row["planned_cases"], "valid_cases": row["valid_cases"], "missing_cases": row["missing_cases"],
                             "successes": row["successes"], "primary_complete": row["primary_complete"],
                             "primary_success_rate": row["primary_success_rate"], "observed_only_primary_rate": row["observed_only_primary_rate"],
                             "primary_bound_low": row["primary_success_bounds"][0], "primary_bound_high": row["primary_success_bounds"][1],
                             "task_cluster_ci_low": ci[0] if ci else None, "task_cluster_ci_high": ci[1] if ci else None,
                             "task_cluster_ci_status": row["task_cluster_inference"]["ci_status"],
                             "pooled_success_rate": row["pooled_success_rate"],
                             "descriptive_wilson_low": wilson_ci[0] if wilson_ci else None, "descriptive_wilson_high": wilson_ci[1] if wilson_ci else None,
                             "weighted_process_score": row["process_score"]["primary_weighted_mean"],
                             "pooled_process_score": row["process_score"]["pooled_mean"]})
    _csv(out / "success_rates.csv", success_rows)
    cost_rows = []
    for resource in data["cost_tokens"]:
        for scope in ("valid", "operational_failed_attempts", "all_recorded_attempts"):
            for metric, summary in resource[scope].items():
                cost_rows.append({"benchmark": resource["benchmark"], "model": resource["model"], "variant": resource["variant"],
                                  "scope": scope, "metric": metric, "phase": data["phase"], "analysis_status": data["status"], **summary})
    _csv(out / "cost_tokens.csv", cost_rows)


def _floats(value):
    try:
        return tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, help="explicit normalized outcome JSONL; an empty file is a valid incomplete snapshot")
    parser.add_argument("--out", type=Path, required=True, help="fresh nonexistent output directory")
    parser.add_argument("--protocol", type=Path, help="frozen execution protocol; absent means the embedded frozen six contrasts")
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--noninferiority-margin", type=float, help="explicit externally justified success proportion; never inferred from observed wins")
    parser.add_argument("--target-power", type=float, default=0.8)
    parser.add_argument("--planning-n", type=int, help="assumed original instances, not repeated episodes; default is manifest count")
    parser.add_argument("--planning-discordances", type=_floats, default=(0.1, 0.3, 0.5))
    parser.add_argument("--planning-iccs", type=_floats, default=(0.0, 0.1, 0.3))
    parser.add_argument("--planning-effects", type=_floats, default=(0.05, 0.1))
    args = parser.parse_args(argv)
    try:
        _require(not args.out.exists(), f"output directory already exists: {args.out}")
        manifest_text, manifest_source = _read_source(args.manifest)
        results_text, results_source = _read_source(args.results)
        manifest = _json(manifest_text, str(args.manifest))
        results = [_json(line, f"{args.results}:{number}") for number, line in enumerate(results_text.splitlines(), 1) if line.strip()]
        sources = {"manifest": manifest_source, "results": results_source}
        protocol = None
        if args.protocol:
            protocol_text, sources["protocol"] = _read_source(args.protocol)
            protocol = _json(protocol_text, str(args.protocol))
            if isinstance(manifest, dict) and manifest.get("protocol_sha256"):
                _require(manifest["protocol_sha256"] == sources["protocol"]["sha256"], "manifest protocol_sha256 does not match supplied protocol")
        data = analyze(manifest, results, protocol=protocol, seed=args.seed, bootstrap_samples=args.bootstrap_samples,
                       permutations=args.permutations, alpha=args.alpha, target_power=args.target_power,
                       planning_n=args.planning_n, discordances=args.planning_discordances, iccs=args.planning_iccs,
                       effects=args.planning_effects, noninferiority_margin=args.noninferiority_margin)
        data["input_sources"] = sources
        write_reports(data, args.out)
    except (InputError, OSError) as exc:
        print(f"t3_analyze: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": data["status"], "phase": data["phase"], "valid_cases": data["coverage"]["valid_cases"],
                      "planned_cases": data["coverage"]["planned_cases"], "report": str(args.out / "REPORT.md"),
                      "recommendation": data["recommendation"]["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
