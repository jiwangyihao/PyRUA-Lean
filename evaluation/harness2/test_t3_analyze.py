"""Isolated CLI tests using synthetic normalized-contract fixtures, never simulators."""
import copy
import csv
import hashlib
import json

import pytest

from t3_analyze import main


MODELS = ("gpt-6-astra", "gpt-6.2-astra")
ARMS = ("native", "per-call", "reg-ts", "inj-ts", "reg-ts-persist", "reg-py-json", "reg-py-numpy")


def manifest(*, phase="pilot", benchmark="robotwin", arms=("native", "reg-ts"), instances=None, repeats=(0, 1)):
    if instances is None:
        instances = [{"id": f"instance-{index}", "task": f"task-{index}"} for index in range(4)]
    cases = []
    for model in MODELS:
        for arm in arms:
            for seed, instance in enumerate(instances):
                for repeat in instance.get("repeats", repeats):
                    identity = f"{benchmark}/{instance['id']}"
                    cases.append({"case_id": f"{identity}/{model}/{arm}/{repeat}", "instance_id": identity,
                                  "benchmark": benchmark, "task": instance["task"], "seed": seed,
                                  "canonical_task": instance.get("canonical_task", instance["task"]),
                                  "evaluation_seed": seed + 100, "layout_id": None,
                                  "dimension": instance.get("dimension"), "appearance": instance.get("appearance"),
                                  "model": model, "variant": arm, "repeat": repeat})
    planned = {"schema": "t3-case-manifest-v1", "phase": phase, "cases": cases}
    if benchmark == "robodojo_xpl_rgb":
        planned["task_roster"] = {
            dimension: sorted({case["canonical_task"] for case in cases if case["dimension"] == dimension})
            for dimension in ("Generalization", "Memory", "Precision", "Long-Horizon", "Open")
        }
    if phase == "confirmation":
        planned["matrix"] = {"models": list(MODELS), "variants": list(arms), "repeats": list(repeats)}
    return planned


def outcome(case, success=True, *, cost=1.0, execution_id=None, status="valid"):
    return {"schema": "t3-episode-outcome-v1", "case": copy.deepcopy(case),
            "execution_id": execution_id or f"execution/{case['case_id']}", "status": status,
            "environment_success": success if status == "valid" else None, "score": None,
            "wall_s": 10.0, "policy_wall_s": 8.0,
            "metrics": {"model_generations": 3, "executions": 2, "primitive_calls": 4, "code_chars_median": 40.0},
            "usage": {"input_tokens": 100, "cached_input_tokens": 25, "output_tokens": 20,
                      "reasoning_tokens": 5, "observed_cost_usd": cost, "complete": True, "missing_attempts": 0},
            "evidence": {"fixture": "normalized contract only"}, "errors": []}


def run(tmp_path, planned, outcomes, *, name="out", extra=(), expect=0):
    manifest_path, results_path = tmp_path / "manifest.json", tmp_path / "results.jsonl"
    manifest_path.write_text(json.dumps(planned), encoding="utf-8")
    results_path.write_text("".join(json.dumps(row) + "\n" for row in outcomes), encoding="utf-8")
    out = tmp_path / name
    code = main(["--manifest", str(manifest_path), "--results", str(results_path), "--out", str(out),
                 "--seed", "7301", "--bootstrap-samples", "39", "--permutations", "63", *extra])
    assert code == expect
    if expect:
        assert not out.exists()
        return None
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def group(data, *, arm="native", model=MODELS[0], benchmark="robotwin", section="success_rates"):
    return next(row for row in data[section] if (row["benchmark"], row["model"], row["variant"]) == (benchmark, model, arm))


def comparison(data, *, a="native", b="reg-ts", model=MODELS[0], outcome_name="success", benchmark="robotwin"):
    return next(row for row in data["comparisons"] if (row["benchmark"], row["model"], row["a"], row["b"], row["outcome"]) == (benchmark, model, a, b, outcome_name))


def test_cli_emits_all_reports_deterministically_and_labels_pilot(tmp_path):
    planned = manifest()
    rows = [outcome(case, (case["seed"] + case["repeat"]) % 2 == 0) for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    again = run(tmp_path, planned, rows, name="again")
    assert data == again
    files = {"REPORT.md", "MAIN_DOC_SNIPPET.md", "analysis.json", "success_rates.csv", "cost_tokens.csv"}
    assert {path.name for path in (tmp_path / "out").iterdir()} == files
    for name in files:
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / "again" / name).read_bytes()
    assert data["status"] == "complete"
    assert data["phase"] == "pilot"
    assert data["exploratory"] is True
    assert data["coverage"]["fraction"] == 1
    assert group(data)["primary_success_rate"] == 0.5
    assert group(data)["task_cluster_inference"]["task_clusters"] == 4
    assert data["recommendation"]["status"] == "insufficient_evidence"
    report = (tmp_path / "out" / "REPORT.md").read_text()
    assert "EXPLORATORY" in report
    assert "Two repeats do not certify low variance" in report
    assert "Wilson intervals above are descriptive" in report
    assert "No historical result was invented" in report
    assert data["input_sources"]["manifest"]["sha256"] == hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    assert data["input_sources"]["results"]["sha256"] == hashlib.sha256((tmp_path / "results.jsonl").read_bytes()).hexdigest()


def test_input_order_does_not_change_weighting_inference_or_retry_handling(tmp_path):
    planned = manifest()
    rows = [outcome(case, case["seed"] % 3 == 0) for case in planned["cases"]]
    rows.append(outcome(planned["cases"][0], status="infrastructure_error", execution_id="failed-earlier", cost=0.2))
    first = run(tmp_path, planned, rows)
    planned["cases"].reverse()
    second = run(tmp_path, planned, list(reversed(rows)), name="reordered")
    first.pop("input_sources")
    second.pop("input_sources")
    assert first == second
    assert first["coverage"]["operational_attempts"] == 1
    assert first["coverage"]["valid_cases"] == len(planned["cases"])


def test_repeats_are_averaged_within_instances_not_counted_as_independent_trials(tmp_path):
    planned = manifest(instances=[{"id": "a", "task": "a", "repeats": (0, 1)},
                                  {"id": "b", "task": "b", "repeats": (0,)}])
    rows = [outcome(case, case["task"] == "b" and case["variant"] == "native") for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    native = group(data)
    assert native["primary_success_rate"] == 0.5
    assert native["pooled_success_rate"] == pytest.approx(1 / 3)
    assert native["task_cluster_inference"]["n_instances"] == 2
    contrast = comparison(data)
    assert contrast["full_manifest_difference"] == 0.5
    assert contrast["paired_complete_instances"] == 2
    assert contrast["paired_repeat_discordance"]["observed_repeat_pairs"] == 3
    assert contrast["paired_repeat_discordance"]["a_only_success"] == 1
    assert contrast["paired_repeat_discordance"]["discordance_rate"] == pytest.approx(1 / 3)
    assert native["repeat_variability"]["pairs"][0]["planned_instances"] == 1
    assert data["planning"]["scenarios"][0]["planned_instances"] == 2


def test_infrastructure_is_not_failure_and_missing_case_keeps_full_target_bounds(tmp_path):
    planned = manifest(instances=[{"id": "a", "task": "a"}, {"id": "b", "task": "b"}])
    missing = planned["cases"][0]
    rows = [outcome(case) for case in planned["cases"] if case["case_id"] != missing["case_id"]]
    rows += [outcome(missing, status="infrastructure_error", execution_id="infra-1", cost=0.4),
             outcome(missing, status="unverified", execution_id="infra-2", cost=0.6)]
    data = run(tmp_path, planned, rows)
    native = group(data)
    assert data["status"] == "incomplete"
    assert data["coverage"]["missing_case_ids"] == [missing["case_id"]]
    assert native["valid_cases"] == 3
    assert native["pooled_success_rate"] == 1
    assert native["primary_success_rate"] is None
    assert native["primary_success_bounds"] == [0.75, 1.0]
    assert native["failures"]["valid_environment_failures"] == 0
    assert native["headroom"]["full_target_bounds"] == [0.0, 0.25]
    contrast = comparison(data)
    assert contrast["status"] == "incomplete_complete_pair_sensitivity_only"
    assert contrast["full_manifest_difference"] is None
    assert contrast["full_manifest_difference_bounds"] == [-0.25, 0.0]
    assert contrast["paired_complete_instances"] == 1
    assert contrast["paired_repeat_discordance"]["observed_repeat_pairs"] == 3
    resources = group(data, section="cost_tokens")
    assert resources["valid"]["observed_cost_usd"]["observed_subtotal"] == 3
    assert resources["valid"]["observed_cost_usd"]["total"] is None
    assert resources["operational_failed_attempts"]["observed_cost_usd"]["total"] == 1
    assert resources["all_recorded_attempts"]["observed_cost_usd"]["total"] == 4
    assert "INCOMPLETE" in (tmp_path / "out" / "REPORT.md").read_text()
    assert data["recommendation"]["variant"] is None
    completed = run(tmp_path, planned, rows + [outcome(missing)], name="completed")
    assert completed["coverage"]["outcome_complete"] is True
    assert completed["coverage"]["operational_attempts"] == 2
    completed_resources = group(completed, section="cost_tokens")
    assert completed_resources["valid"]["observed_cost_usd"]["total"] == 4
    assert completed_resources["all_recorded_attempts"]["observed_cost_usd"]["total"] == 5


def test_empty_results_are_a_real_incomplete_report_not_free_or_failed_episodes(tmp_path):
    planned = manifest()
    data = run(tmp_path, planned, [])
    assert data["status"] == "incomplete"
    assert data["coverage"]["fraction"] == 0
    assert group(data)["primary_success_bounds"] == [0.0, 1.0]
    assert group(data)["pooled_success_rate"] is None
    assert group(data)["pooled_descriptive_wilson_ci"] is None
    assert comparison(data)["full_manifest_difference_bounds"] == [-1.0, 1.0]
    assert group(data, section="cost_tokens")["valid"]["observed_cost_usd"]["observed_subtotal"] is None
    assert group(data, section="cost_tokens")["valid"]["observed_cost_usd"]["observed_mean"] is None
    assert data["coverage"]["missing_by_status"] == {"not_attempted": len(planned["cases"])}


def test_robodojo_weights_dimensions_tasks_and_generalization_halves_not_raw_episodes(tmp_path):
    instances = [{"id": f"spatial-a-{i}", "task": "spatial-a", "dimension": "Memory"} for i in range(9)]
    instances += [{"id": "spatial-b", "task": "spatial-b", "dimension": "Memory"}]
    instances += [{"id": f"other-{i}", "task": f"other-{i}", "dimension": name}
                  for i, name in enumerate(("Precision", "Long-Horizon", "Open"))]
    instances += [{"id": f"general-standard-{i}", "task": "general-task", "dimension": "Generalization", "appearance": "standard"} for i in range(3)]
    instances += [{"id": "general-randomized", "task": "general-task_random", "canonical_task": "general-task", "dimension": "Generalization", "appearance": "randomized"}]
    planned = manifest(benchmark="robodojo_xpl_rgb", instances=instances)
    rows = [outcome(case, case["task"] == "spatial-a" or case["appearance"] == "standard") for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    native = group(data, benchmark="robodojo_xpl_rgb")
    assert native["primary_complete"] is True
    assert native["primary_success_rate"] == pytest.approx(0.2)
    assert native["pooled_success_rate"] == pytest.approx(12 / 17)
    weights = {row["instance_id"]: row["primary_weight"] for row in native["instances"]}
    assert weights["robodojo_xpl_rgb/spatial-a-0"] == pytest.approx(0.1 / 9)
    assert weights["robodojo_xpl_rgb/spatial-b"] == pytest.approx(0.1)
    assert weights["robodojo_xpl_rgb/general-standard-0"] == pytest.approx(0.1 / 3)
    assert weights["robodojo_xpl_rgb/general-randomized"] == pytest.approx(0.1)
    assert {row["dimension"] for row in native["instances"]} == {instance["dimension"] for instance in instances}
    assert native["task_cluster_inference"]["ci"] is None
    assert native["task_cluster_inference"]["ci_status"] == "unavailable_singleton_task_stratum"
    assert native["task_cluster_inference"]["clusters_by_stratum"]["Generalization"] == 1
    assert {row["canonical_task"] for row in native["instances"] if row["dimension"] == "Generalization"} == {"general-task"}
    assert {row["task"] for row in native["instances"] if row["dimension"] == "Generalization"} == {"general-task", "general-task_random"}
    assert native["pooled_descriptive_wilson_ci"] is not None


def test_robodojo_missing_dimensions_or_appearance_retain_unknown_mass(tmp_path):
    planned = manifest(benchmark="robodojo_xpl_rgb", instances=[
        {"id": "standard-only", "task": "general", "dimension": "Generalization", "appearance": "standard"}])
    data = run(tmp_path, planned, [outcome(case) for case in planned["cases"]])
    native = group(data, benchmark="robodojo_xpl_rgb")
    assert native["coverage"] == 1
    assert native["primary_complete"] is False
    assert native["planned_target_weight"] == pytest.approx(0.1)
    assert native["unrepresented_target_weight"] == pytest.approx(0.9)
    assert native["primary_success_rate"] is None
    assert native["primary_success_bounds"] == pytest.approx([0.1, 1])
    assert data["status"] == "incomplete"
    assert any("4 capability dimensions absent" in issue for issue in data["coverage"]["design_issues"])
    assert any("missing randomized appearance" in issue for issue in data["coverage"]["design_issues"])


def test_task_cluster_bootstrap_keeps_generalization_appearances_together(tmp_path):
    instances = []
    dimensions = ("Memory", "Precision", "Long-Horizon", "Open", "Generalization")
    for dimension in dimensions:
        for task in range(2):
            appearances = ("standard", "randomized") if dimension == "Generalization" else (None,)
            for appearance in appearances:
                canonical_task = f"{dimension}-{task}"
                backend_task = canonical_task + ("_random" if appearance == "randomized" else "")
                instances.append({"id": f"{dimension}-{task}-{appearance}", "task": backend_task,
                                  "canonical_task": canonical_task, "dimension": dimension, "appearance": appearance})
    planned = manifest(benchmark="robodojo_xpl_rgb", instances=instances)
    rows = [outcome(case, case["canonical_task"].endswith("-0") and case["variant"] == "native") for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    native = group(data, benchmark="robodojo_xpl_rgb")
    assert native["primary_success_rate"] == pytest.approx(0.5)
    inference = comparison(data, benchmark="robodojo_xpl_rgb")["inference"]
    assert inference["task_clusters"] == 10
    assert inference["n_instances"] == 12
    assert inference["clusters_by_stratum"] == {dimension: 2 for dimension in dimensions}
    assert inference["ci"] is not None
    assert inference["p_raw"] == (1 + inference["permutation_extreme"]) / 64


def test_partial_usage_is_not_zero_and_excluded_from_cost_inference(tmp_path):
    planned = manifest()
    rows = [outcome(case) for case in planned["cases"]]
    rows[0]["usage"].update(complete=False, missing_attempts=1, observed_cost_usd=0.25,
                            cached_input_tokens=None, output_tokens=None)
    rows[1]["usage"].update(complete=False, missing_attempts=2, observed_cost_usd=None)
    data = run(tmp_path, planned, rows)
    resources = group(data, section="cost_tokens")
    cost = resources["valid"]["observed_cost_usd"]
    assert cost["complete"] is False
    assert cost["total"] is None
    assert cost["observed_subtotal"] == 6.25
    assert cost["observed_mean"] == pytest.approx(6.25 / 7)
    assert cost["complete_record_mean"] == 1
    assert cost["complete_n"] == 6
    assert cost["partial_n"] == 1
    assert cost["missing_n"] == 1
    assert resources["valid"]["uncached_input_tokens"]["missing_n"] == 1
    assert resources["valid"]["uncached_input_tokens"]["observed_mean"] == 75
    assert resources["usage_missing_attempts_reported"] == 3
    assert len(resources["usage_incomplete_executions"]) == 2
    assert data["coverage"]["outcome_complete"] is True
    assert data["coverage"]["accounting_complete"] is False
    assert data["status"] == "incomplete"
    assert comparison(data, outcome_name="observed_cost_usd")["paired_complete_instances"] == 3
    assert comparison(data, outcome_name="observed_cost_usd")["full_manifest_difference"] is None
    assert resources["valid"]["code_chars_median"]["observed_mean"] == 40
    assert resources["valid"]["code_chars_median"]["total"] is None
    with (tmp_path / "out" / "cost_tokens.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    csv_cost = next(row for row in csv_rows if row["model"] == MODELS[0] and row["variant"] == "native" and row["scope"] == "valid" and row["metric"] == "observed_cost_usd")
    assert csv_cost["total"] == ""
    assert csv_cost["partial_n"] == "1"
    assert csv_cost["analysis_status"] == "incomplete"


def test_all_valid_failures_contribute_timing_cost_and_failure_distribution(tmp_path):
    planned = manifest()
    rows = [outcome(case, False, cost=2) for case in planned["cases"]]
    rows[0]["failure_category"] = "execution_limit"
    data = run(tmp_path, planned, rows)
    native = group(data)
    assert native["primary_success_rate"] == 0
    assert native["failures"]["valid_environment_failures"] == 8
    assert native["failures"]["valid_failures_by_task"] == {f"task-{i}": 2 for i in range(4)}
    assert native["failures"]["valid_failure_categories"] == {"execution_limit": 1, "unclassified_no_adjudicated_category": 7}
    assert group(data, section="cost_tokens")["valid"]["observed_cost_usd"]["total"] == 16
    assert group(data, section="cost_tokens")["valid"]["wall_s"]["observed_mean"] == 10
    assert data["recommendation"]["status"] == "insufficient_evidence"


def test_success_and_official_process_score_remain_separate(tmp_path):
    planned = manifest()
    rows = [outcome(case, False) for case in planned["cases"]]
    for row in rows:
        row["score"] = 42.0
    data = run(tmp_path, planned, rows)
    native = group(data)
    assert native["primary_success_rate"] == 0
    assert native["process_score"]["primary_weighted_mean"] == 42
    assert native["process_score"]["pooled_mean"] == 42
    assert "Score (secondary, separate from success)" in (tmp_path / "out" / "REPORT.md").read_text()


def test_frozen_six_holm_families_are_per_model_and_outcome(tmp_path):
    planned = manifest(phase="confirmation", arms=ARMS)
    rows = [outcome(case, (case["seed"] + ARMS.index(case["variant"])) % 3 == 0,
                    cost=1 + 0.1 * ARMS.index(case["variant"])) for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    assert data["status"] == "complete"
    assert len(data["comparisons"]) == 24
    for model in MODELS:
        for outcome_name in ("success", "observed_cost_usd"):
            family = [row for row in data["comparisons"] if row["model"] == model and row["outcome"] == outcome_name]
            assert len(family) == 6
            running = 0
            for index, row in enumerate(sorted(family, key=lambda row: (row["p_raw"], row["benchmark"], row["a"], row["b"]))):
                running = max(running, min(1, (6 - index) * row["p_raw"]))
                assert row["p_holm"] == pytest.approx(running)
                assert row["holm_family_size"] == 6
                assert row["holm_family"] == f"{model}/{outcome_name}"
                assert row["p_raw"] == (row["inference"]["permutation_extreme"] + 1) / 64
                assert row["p_raw"] > 0


def test_absent_pilot_arms_are_skipped_not_failed_or_used_to_shrink_holm_family(tmp_path):
    planned = manifest()
    rows = [outcome(case, case["variant"] == "native") for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    family = [row for row in data["comparisons"] if row["model"] == MODELS[0] and row["outcome"] == "success"]
    assert sum(row["status"] == "skipped_absent_manifest_arm" for row in family) == 5
    assert all(row["exploratory"] for row in family)
    for row in family:
        assert row["holm_family_size"] == 6
        if row["status"] == "skipped_absent_manifest_arm":
            assert row["p_raw"] is None and row["p_holm"] is None
    native = comparison(data)
    assert native["p_holm"] == min(1, 6 * native["p_raw"])


def test_incomplete_confirmation_is_not_inferred_to_be_pilot(tmp_path):
    planned = manifest(phase="confirmation", arms=ARMS)
    data = run(tmp_path, planned, [outcome(case) for case in planned["cases"] if case["variant"] in ("native", "reg-ts")])
    assert data["phase"] == "confirmation"
    assert data["exploratory"] is False
    assert data["status"] == "incomplete"
    assert data["coverage"]["fraction"] == pytest.approx(2 / 7)
    assert data["coverage"]["design_issues"] == []
    assert data["recommendation"]["variant"] is None
    assert "INCOMPLETE — confirmation" in (tmp_path / "out" / "REPORT.md").read_text()


def test_explicit_primary_contrasts_and_margin_do_not_create_equivalence_by_nonsignificance(tmp_path):
    planned = manifest(phase="confirmation")
    planned["primary_contrasts"] = [["native", "reg-ts"]]
    rows = [outcome(case, False) for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    assert data["status"] == "complete"
    assert data["contrast_source"] == "explicit manifest.primary_contrasts"
    assert len(data["comparisons"]) == 4
    assert comparison(data)["holm_family_size"] == 1
    assert comparison(data)["p_holm"] == 1
    assert data["settings"]["noninferiority_margin"] is None
    assert data["recommendation"]["status"] == "insufficient_evidence"
    assert data["recommendation"]["equivalence_or_noninferiority_claim"] is False
    with_margin = run(tmp_path, planned, rows, name="margin", extra=("--noninferiority-margin", "0.05"))
    ni = comparison(with_margin, outcome_name="success_noninferiority")
    assert ni["noninferiority_margin"] == 0.05
    assert ni["inference"]["null_value"] == -0.05
    assert ni["inference"]["p_status"] == "task_cluster_greater_sign_flip_add_one"
    assert ni["holm_family"] == f"{MODELS[0]}/success_noninferiority"
    assert ni["holm_family_size"] == 1
    planned["noninferiority_margin"] = 0.1
    run(tmp_path, planned, rows, name="conflict", extra=("--noninferiority-margin", "0.05"), expect=2)


def test_pilot_benchmarks_are_separate_and_confirmation_cannot_pool_them(tmp_path):
    planned = manifest()
    planned["cases"] += manifest(benchmark="robocasa_composite")["cases"]
    rows = [outcome(case, case["benchmark"] == "robotwin") for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    assert group(data)["primary_success_rate"] == 1
    assert group(data, benchmark="robocasa_composite")["primary_success_rate"] == 0
    assert len(data["success_rates"]) == 8
    assert comparison(data)["holm_family_size"] == 12
    planned["phase"] = "confirmation"
    run(tmp_path, planned, rows, name="cannot-pool", expect=2)


def test_planning_sensitivity_uses_assumptions_not_repeat_count_or_empirical_absence(tmp_path):
    planned = manifest()
    data = run(tmp_path, planned, [outcome(case) for case in planned["cases"]], extra=(
        "--planning-n", "40", "--planning-discordances", "0.1", "--planning-iccs", "0,0.5", "--planning-effects", "0.05,0.2"))
    scenarios = [row for row in data["planning"]["scenarios"] if row["model"] == MODELS[0] and row["multiplicity"] == "nominal"]
    independent, correlated = scenarios
    assert independent["planned_instances"] == 40
    assert independent["assumed_task_clusters"] == 4
    assert independent["effective_n"] == 40
    assert correlated["effective_n"] < independent["effective_n"]
    assert correlated["approximate_mde"] > independent["approximate_mde"]
    assert independent["power_sensitivity"][0]["approximate_power"] is not None
    assert independent["power_sensitivity"][1]["approximate_power"] is None
    assert independent["power_sensitivity"][1]["feasible_given_discordance"] is False
    assert any("not estimates from two repeats" in note for note in data["planning"]["assumptions"])


def test_sourced_historical_baselines_are_only_descriptive_unpaired_references(tmp_path):
    planned = manifest()
    planned["baseline_references"] = [{"benchmark": "robotwin", "model": MODELS[0], "variant": "native",
                                       "source": "paper/table-3", "estimand": "primary_success_rate", "success_rate": 0.4}]
    rows = [outcome(case, case["seed"] % 2 == 0) for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    reference = data["baseline_comparisons"][0]
    assert reference["descriptive_delta_pp"] == pytest.approx(10)
    assert "Unpaired historical reference" in reference["note"]
    assert len(data["comparisons"]) == 24
    assert "paper/table-3" in (tmp_path / "out" / "MAIN_DOC_SNIPPET.md").read_text()


@pytest.mark.parametrize("kind,expected_error", [
    ("duplicate_case", "duplicate manifest case_id"),
    ("duplicate_logical", "duplicate logical condition/repeat"),
    ("duplicate_physical", "same physical instance has multiple instance_ids"),
    ("duplicate_execution", "duplicate execution_id"),
    ("duplicate_valid", "multiple valid outcomes"),
    ("unknown_case", "unknown outcome case_id"),
    ("changed_case", "does not exactly match manifest"),
    ("missing_phase", "manifest.phase must explicitly"),
    ("unmatched_grid", "unmatched planned instance/repeat grid"),
    ("invalid_scored", "nonvalid outcome cannot be scored"),
    ("bad_cached", "cached input exceeds total input"),
    ("bad_usage_complete", "complete usage requires explicit zero missing_attempts"),
])
def test_identity_and_completeness_errors_fail_without_report(tmp_path, capsys, kind, expected_error):
    planned = manifest()
    rows = [outcome(case) for case in planned["cases"]]
    if kind == "duplicate_case":
        planned["cases"].append(copy.deepcopy(planned["cases"][0]))
    elif kind == "duplicate_logical":
        duplicate = copy.deepcopy(planned["cases"][0])
        duplicate["case_id"] = "duplicate-logical"
        planned["cases"].append(duplicate)
    elif kind == "duplicate_physical":
        duplicate = copy.deepcopy(planned["cases"][0])
        duplicate.update(case_id="duplicate-physical", instance_id="physical-alias")
        planned["cases"].append(duplicate)
    elif kind == "duplicate_execution":
        rows.append(copy.deepcopy(rows[0]))
    elif kind == "duplicate_valid":
        rows.append(outcome(planned["cases"][0], False, execution_id="retry-after-valid-failure"))
    elif kind == "unknown_case":
        rows[0]["case"]["case_id"] = "not-in-manifest"
    elif kind == "changed_case":
        rows[0]["case"]["seed"] += 1
    elif kind == "missing_phase":
        planned.pop("phase")
    elif kind == "unmatched_grid":
        planned["cases"].pop(0)
        rows.pop(0)
    elif kind == "invalid_scored":
        rows[0]["status"] = "infrastructure_error"
    elif kind == "bad_cached":
        rows[0]["usage"]["cached_input_tokens"] = 101
    elif kind == "bad_usage_complete":
        rows[0]["usage"]["missing_attempts"] = 1
    run(tmp_path, planned, rows, expect=2)
    assert expected_error in capsys.readouterr().err


def test_protocol_hash_is_checked_and_input_contract_is_frozen(tmp_path, capsys):
    protocol = {"schema": "t3-execution-protocol-v1", "models": list(MODELS),
                "analysis": {"prespecified_interface_contrasts_per_model": [["native", "reg-ts"]]}}
    protocol_path = tmp_path / "execution-protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    planned = manifest(phase="confirmation")
    planned["protocol_sha256"] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    rows = [outcome(case) for case in planned["cases"]]
    data = run(tmp_path, planned, rows, extra=("--protocol", str(protocol_path)))
    assert data["contrast_source"] == "execution protocol"
    assert data["primary_contrasts"] == [["native", "reg-ts"]]
    assert data["input_sources"]["protocol"]["sha256"] == planned["protocol_sha256"]
    planned["protocol_sha256"] = "0" * 64
    run(tmp_path, planned, rows, name="mismatch", extra=("--protocol", str(protocol_path)), expect=2)
    assert "protocol_sha256 does not match" in capsys.readouterr().err


def test_out_directory_must_be_fresh_and_existing_files_are_untouched(tmp_path, capsys):
    planned = manifest()
    run(tmp_path, planned, [])
    before = {path.name: path.read_bytes() for path in (tmp_path / "out").iterdir()}
    code = main(["--manifest", str(tmp_path / "manifest.json"), "--results", str(tmp_path / "results.jsonl"), "--out", str(tmp_path / "out")])
    assert code == 2
    assert "already exists" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in (tmp_path / "out").iterdir()} == before


@pytest.mark.parametrize("raw,error", [
    ('{"schema":"t3-case-manifest-v1","schema":"other"}', "duplicate JSON member"),
    ('{"schema":"t3-case-manifest-v1","phase":"pilot","cases":NaN}', "nonfinite JSON number"),
])
def test_ambiguous_or_nonfinite_json_is_rejected(tmp_path, capsys, raw, error):
    (tmp_path / "manifest.json").write_text(raw)
    (tmp_path / "results.jsonl").write_text("")
    code = main(["--manifest", str(tmp_path / "manifest.json"), "--results", str(tmp_path / "results.jsonl"), "--out", str(tmp_path / "out")])
    assert code == 2
    assert not (tmp_path / "out").exists()
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("kind,expected_error", [
    ("missing_canonical", "manifest case missing fields"),
    ("independent_randomized", "task/appearance must match canonical_task"),
    ("dimension_alias", "exact official source label"),
    ("non_generalization_appearance", "non-Generalization RoboDojo appearance must be null"),
])
def test_canonical_task_and_source_label_errors_are_not_silently_normalized(tmp_path, capsys, kind, expected_error):
    planned = manifest(benchmark="robodojo_xpl_rgb", instances=[
        {"id": "standard", "task": "task-x", "canonical_task": "task-x", "dimension": "Generalization", "appearance": "standard"},
        {"id": "randomized", "task": "task-x_random", "canonical_task": "task-x", "dimension": "Generalization", "appearance": "randomized"},
    ])
    if kind == "missing_canonical":
        planned["cases"][0].pop("canonical_task")
    elif kind == "independent_randomized":
        for case in planned["cases"]:
            if case["appearance"] == "randomized":
                case["canonical_task"] = case["task"]
    elif kind == "dimension_alias":
        planned["cases"][0]["dimension"] = "generalization"
    else:
        planned["cases"][0]["dimension"] = "Memory"
    run(tmp_path, planned, [], expect=2)
    assert expected_error in capsys.readouterr().err


def test_evaluation_seed_is_not_collapsed_into_native_layout_seed(tmp_path):
    planned = manifest(instances=[{"id": "eval-0", "task": "same-task"}, {"id": "eval-1", "task": "same-task"}])
    for case in planned["cases"]:
        case["evaluation_seed"] = case["seed"]
        case["seed"] = 17
        case["layout_id"] = 17
    rows = [outcome(case, case["evaluation_seed"] == 1) for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    native = group(data)
    assert native["primary_success_rate"] == 0.5
    assert native["planned_instances"] == 2
    assert native["task_cluster_inference"]["task_clusters"] == 1
    assert native["task_cluster_inference"]["ci"] is None


def test_default_can_support_a_reference_relative_candidate_without_claiming_global_optimality(tmp_path):
    planned = manifest(phase="confirmation", instances=[{"id": f"task-{i}", "task": f"task-{i}"} for i in range(12)])
    planned["primary_contrasts"] = [["native", "reg-ts"]]
    rows = [outcome(case, case["variant"] == "native", cost=0.5 if case["variant"] == "native" else 1.0) for case in planned["cases"]]
    data = run(tmp_path, planned, rows, extra=("--permutations", "1023"))
    assert data["status"] == "complete"
    assert data["recommendation"]["status"] == "supported_reference_relative_candidate"
    assert data["recommendation"]["variant"] == "native"
    assert any("does not prove a global optimum" in reason for reason in data["recommendation"]["reasons"])
    assert data["recommendation"]["equivalence_or_noninferiority_claim"] is False


def official_dojo_manifest():
    instances = []
    for dimension, count in (("Generalization", 12), ("Memory", 6), ("Precision", 8), ("Long-Horizon", 8), ("Open", 8)):
        for task in range(count):
            canonical_task = f"{dimension}-task-{task:02d}"
            for layout in range(5):
                appearance = ("standard" if layout < 2 else "randomized") if dimension == "Generalization" else None
                backend_task = canonical_task + ("_random" if appearance == "randomized" else "")
                instances.append({"id": f"{canonical_task}/layout-{layout}", "task": backend_task,
                                  "canonical_task": canonical_task, "dimension": dimension, "appearance": appearance})
    planned = manifest(phase="confirmation", benchmark="robodojo_xpl_rgb", instances=instances, repeats=(0,))
    planned["primary_contrasts"] = [["native", "reg-ts"]]
    return planned


def test_official_42_task_confirmation_keeps_missing_randomized_results_at_planned_weight(tmp_path):
    planned = official_dojo_manifest()
    rows = [outcome(case, case["appearance"] == "standard") for case in planned["cases"]]
    data = run(tmp_path, planned, rows)
    native = group(data, benchmark="robodojo_xpl_rgb")
    assert data["status"] == "complete"
    assert native["estimand"] == "official_42_task_macro"
    assert native["planned_instances"] == 210
    assert native["task_cluster_inference"]["task_clusters"] == 42
    assert native["primary_success_rate"] == pytest.approx(0.1)
    assert native["pooled_success_rate"] == pytest.approx(24 / 210)
    general = [row for row in native["instances"] if row["canonical_task"] == "Generalization-task-00"]
    assert len(general) == 5
    assert sum(row["primary_weight"] for row in general if row["appearance"] == "standard") == pytest.approx(1 / 120)
    assert sum(row["primary_weight"] for row in general if row["appearance"] == "randomized") == pytest.approx(1 / 120)
    missing_rows = [row for row in rows if not (row["case"]["model"] == MODELS[0] and row["case"]["variant"] == "native"
                                              and row["case"]["canonical_task"] == "Generalization-task-00" and row["case"]["appearance"] == "randomized")]
    incomplete = run(tmp_path, planned, missing_rows, name="missing-results")
    native = group(incomplete, benchmark="robodojo_xpl_rgb")
    assert native["primary_success_rate"] is None
    assert native["primary_success_bounds"] == pytest.approx([0.1, 0.1 + 1 / 120])
    assert incomplete["status"] == "incomplete"
    assert incomplete["recommendation"]["variant"] is None


@pytest.mark.parametrize("omission,error", [
    ("task", "confirmation missing canonical tasks"),
    ("appearance", "confirmation requires both Generalization appearances"),
    ("condition", "incomplete planned condition coverage"),
    ("repeat", "incomplete planned instance/repeat coverage"),
    ("matrix", "confirmation requires an explicit matrix"),
])
def test_confirmation_rejects_a_truncated_manifest_instead_of_calling_it_complete(tmp_path, capsys, omission, error):
    planned = official_dojo_manifest()
    if omission == "task":
        planned["cases"] = [case for case in planned["cases"] if case["canonical_task"] != "Memory-task-00"]
    elif omission == "appearance":
        planned["cases"] = [case for case in planned["cases"] if not (case["canonical_task"] == "Generalization-task-00" and case["appearance"] == "randomized")]
    elif omission == "condition":
        planned["cases"] = [case for case in planned["cases"] if case["variant"] == "native"]
    elif omission == "repeat":
        planned["matrix"]["repeats"] = [0, 1]
    else:
        planned.pop("matrix")
    run(tmp_path, planned, [], expect=2)
    assert error in capsys.readouterr().err


def test_robodojo_pilot_is_a_subset_macro_not_an_official_paper_delta(tmp_path):
    planned = official_dojo_manifest()
    planned["phase"] = "pilot"
    planned["cases"] = [case for case in planned["cases"] if case["canonical_task"].endswith("-00")]
    planned["task_roster"] = {dimension: [tasks[0]] for dimension, tasks in planned["task_roster"].items()}
    planned["baseline_references"] = [{"benchmark": "robodojo_xpl_rgb", "model": MODELS[0], "variant": "native",
                                       "source": "paper/table-3", "estimand": "primary_success_rate", "success_rate": 0.4}]
    data = run(tmp_path, planned, [outcome(case) for case in planned["cases"]])
    assert group(data, benchmark="robodojo_xpl_rgb")["estimand"] == "exploratory_frozen_task_subset_macro"
    assert data["baseline_comparisons"][0]["descriptive_delta_pp"] is None
    assert "not the official 42-task score" in (tmp_path / "out" / "MAIN_DOC_SNIPPET.md").read_text()
    assert data["recommendation"]["status"] == "insufficient_evidence"


@pytest.mark.parametrize("canonical_task,layout", [
    ("Generalization-task-00", 4),
    ("Generalization-task-00", 1),
    ("Memory-task-00", 4),
])
def test_confirmation_rejects_uniform_single_layout_omission_with_complete_remaining_results(tmp_path, capsys, canonical_task, layout):
    planned = official_dojo_manifest()
    missing_instance = f"robodojo_xpl_rgb/{canonical_task}/layout-{layout}"
    planned["cases"] = [case for case in planned["cases"] if case["instance_id"] != missing_instance]
    assert len({case["instance_id"] for case in planned["cases"]}) == 209
    rows = [outcome(case, case["appearance"] == "standard") for case in planned["cases"]]
    run(tmp_path, planned, rows, expect=2)
    assert "confirmation frozen layout design" in capsys.readouterr().err


def test_uniformly_missing_results_against_210_layout_manifest_retain_bounds(tmp_path):
    planned = official_dojo_manifest()
    missing_instance = "robodojo_xpl_rgb/Generalization-task-00/layout-4"
    rows = [outcome(case, case["appearance"] == "standard") for case in planned["cases"]
            if case["instance_id"] != missing_instance]
    data = run(tmp_path, planned, rows)
    assert data["status"] == "incomplete"
    assert data["coverage"]["fraction"] == pytest.approx(209 / 210)
    for summary in data["success_rates"]:
        assert summary["planned_instances"] == 210
        assert summary["valid_cases"] == 209
        assert summary["primary_success_rate"] is None
        assert summary["primary_success_bounds"] == pytest.approx([0.1, 0.1 + 1 / 360])
    assert data["recommendation"]["variant"] is None
