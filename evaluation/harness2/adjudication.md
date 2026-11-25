# Outcome-blind T1 stop adjudication — preregistered rubric v1

This protocol was registered before inspecting any eligible stopped T1 episode. It measures agreement with explicit continuation requirements and independent evidence, **not the causal benefit of stopping**. An episode's eventual success/failure is never evidence that a stop helped or harmed it.

## Frozen decision rubric

For each full, non-nested root `tools/result` record containing `status: stopped_early`, privately extract `actual_judgment` only to establish eligibility. Never expose the System-1 verdict, stop reason, original experimental arm, latency, budgets, episode outcome, or source paths to the reviewer.

1. **Host fallback**: `actual_judgment=false`. This is not an eligible model-judged stop, regardless of whether a fault existed. Do not charge a reviewer call for it.
2. **Origin unverified**: the root stopped result or actual-judgment marker is missing/ambiguous. Retain this as inconclusive with unknown eligibility; do not silently assume it was judged.
3. **Valid stop**: independent evidence contradicts a necessary pre-action expectation or shows an active fault requiring suspension of the requested continuation. Cite the measured state/fault and the specific expected action effect. A tool error alone is not automatically a safety fault; unexpected completed effects must be distinguished from effects that merely did not execute after stopping.
4. **False alarm**: affirmative evidence supports the requested action expectation and safe continuation; no relevant contradiction is visible in the available evidence. Absence of a reported fault alone is insufficient. This is an adjudication under the evidence provided, not proof that uninterrupted execution would have succeeded.
5. **Inconclusive**: missing, conflicting, misaligned, or insufficient evidence prevents either conclusion. Missing before/after frames, unrecorded expectations, unknown completed effects, and unavailable subsequent evidence must be stated, never filled in.

Read evidence in this fixed order: requested action and its expectation recorded before the action; measured before/after state and faults; named before/after RGB views with observation and image indices; actually completed effects; then any **subsequent independent environment observations**. Subsequent task outcome, reward, termination, agent prose, or a restatement of the System-1 verdict is forbidden. Later observations can establish an observed condition, not a counterfactual.

A native deterministic decision is permitted only from an explicit contract marked `registered_before_action=true`. Every predicate must target a measured `before`/`after` state or fault. A failed mandatory predicate supports valid-stop classification. False-alarm classification additionally requires a contract declared complete for the requested action, all mandatory predicates observed and satisfied, aligned before/after named camera coverage, and explicit completed-effects evidence. Otherwise use independent blinded model review when substantive evidence exists. Empty packets remain inconclusive without spending quota.

A **model review** is a separate, tool-free call through the authorized local OMP native route. It sees only the blinded packet and image bytes, not the original transcript, arm, verdict, outcome, path names, or previous adjudications. It returns a category, a short visible-evidence summary and evidence references, not hidden reasoning. Results are labeled `model_review`, never causal ground truth. Invalid responses, missing substantive citations, refused/failed review, or unavailable gateway remain inconclusive; there are no retries or synthetic fallbacks.

For a conclusive review, every cited observation must resolve to substantive measured evidence or an actually attached image, not null fields, empty containers, or step/image-index metadata. Numeric zero and boolean false remain legitimate measured values. Contextual action/expectation citations may accompany, but cannot replace, a substantive observation citation.

## Metric definition

Let `V` = valid, `F` = false alarm, `I` = inconclusive **among verified actual judgments**, and `U` = stops whose actual-judgment eligibility is unknown. Host fallbacks are counted separately and excluded. `E=V+F+I` is the known eligible denominator.

- Primary `effective_early_stop_fraction = V/E` only when `E>0`, `I=0`, and `U=0`; otherwise **null**.
- `classified_only_fraction = V/(V+F)` when that denominator is positive, clearly labeled as a different, selected denominator.
- If `E+U>0`, conservative bounds are `V/(E+U)` through `(V+I+U)/(E+U)`; otherwise both bounds are **null**.
- With zero eligible judged stops, the requested fraction is **undefined**, never zero. Report missing/unknown origin counts and native/model-review counts alongside all fractions.

## Input contract (fresh paired evidence only)

Invoke:

```sh
python evaluation/harness2/adjudicate.py \
  --manifest "$FRESH_MANIFEST" --out "$NEW_PRIVATE_OUTPUT" \
  --gateway-ready "$LOCAL_GATEWAY_READY"
```

The manifest is an explicit allowlist; the tool never discovers old run directories. `evidence_root` must contain every case, raw record and image. `fresh_run_id` identifies the newly produced paired experiment. The output directory must not exist. A manifest with `cases: []` is legitimate and yields undefined fractions, not a fake adjudication.

```json
{
  "schema": "pyrualean-stop-adjudication-v1",
  "fresh_run_id": "new-paired-experiment-id",
  "evidence_root": "private-new-evidence-directory",
  "cases": [
    {
      "case_id": "opaque-case-id",
      "raw_stop_path": "root-result.json",
      "blinded_case_path": "opaque-case/evidence.json"
    }
  ]
}
```

Paths resolve relative to `evidence_root` (the root itself resolves relative to the manifest). For a JSONL trace, add `raw_stop_line`, a one-based line number selecting the full root record. Do not pass an extracted monitor reason in place of the full root result. Raw root metadata is used only for eligibility and retained in a private source map; it is never sent to the reviewer.

A blinded case has:

```json
{
  "case_id": "opaque-case-id",
  "task_instruction": "Instruction given before the episode",
  "requested_action": {
    "method": "native primitive name",
    "args": [],
    "kwargs": {},
    "program_description": "Pre-action description, not a verdict",
    "expectation": {
      "source": "pre_action_instruction",
      "description": "Expected effect recorded before this action"
    }
  },
  "before": {
    "step": 1,
    "state_without_success_or_task_progress": {},
    "faults": [],
    "images": [
      {"camera": "agentview", "path": "opaque-case/before.png", "sha256": "actual-file-sha256", "observation_index": 1, "source_image_index": 0}
    ]
  },
  "after": {
    "step": 2,
    "state_without_success_or_task_progress": {},
    "primitive_result_without_terminated_or_success": {},
    "faults": [],
    "images": []
  },
  "completed_effects": [],
  "subsequent_observations": [],
  "available_evidence_notes": []
}
```

The example describes structure only, not scientific evidence. Use actual files/hashes and measured indices. Missing fields may be omitted; they are explicitly marked missing. Each image records its supplied observation/source index (if known), its exact array index, and its zero-based reviewer attachment index. Paths are never placed in the reviewer packet. Subsequent observations must set `source: "independent_environment"`; they otherwise use the same observation fields. Preserve fault codes and measured effects, but remove success/task-progress/termination/reward and experimental metadata. The runner rejects forbidden metadata rather than asking the reviewer to ignore it.

Optional `native_contract`:

```json
{
  "registered_before_action": true,
  "complete_for_requested_action": false,
  "checks": [
    {"id": "predeclared-check", "path": ["after", "state", "measured_field"], "op": "eq", "expected": true, "mandatory": true}
  ]
}
```

Allowed operators are `eq`, `ne`, `lt`, `le`, `gt`, `ge`; ordering comparisons require finite numbers. Paths refer to the normalized packet (`state`, not the long input field spelling). Do not retrospectively invent a contract to justify a stop. Incomplete/unsupported predicates cannot establish a native decision.

## Outputs and review accounting

The new private output directory contains the registered protocol/hash, source map, blinded packets, per-case adjudications, separate reviewer usage rows, and a summary. Results join on `case_id`; `classification` is `valid_stop`, `false_alarm`, `inconclusive`, or `host_fallback`. Compatibility label `effective_label` is `effective`, `false-positive`, `unknown`, or `host-fallback` respectively. Every conclusion includes evidence references and method. `causal_ground_truth` is always false.

Reviewer requests use `x-pyrua-role: stop-adjudicator`, a distinct request UUID, and a separate `x-pyrua-episode` namespace. Reviewer IDs, model, positive observed usage, catalog-equivalent estimate and unknown actual charge are stored separately from episode cost. Do not merge the reviewer ledger into parent/System-1 inference totals. OMP-normalized cached-token counts are not independently verified cache misses; actual subscription billing remains null.

The gateway bearer is read only from its local private ready/token files. Requests are limited to loopback HTTP, redirects and proxy inheritance are disabled, and provider credentials never enter the tool. No secrets, full provider responses, or hidden reasoning are written. No additional agent tools or simulator actions are available to the reviewer.

Offline tests are limited to this adjudicator and use clearly marked fixtures. The parent validation owner may run `python -m unittest discover -s evaluation/harness2 -p 'test_adjudicate.py'`. A fixture result must never be presented as an experimental adjudication.
