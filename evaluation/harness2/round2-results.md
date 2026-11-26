# Round two: mechanism acceptance (no VLA)

**Stage C is not authorized.** Passing a transport probe, executing a program, and satisfying the simulator task are three different outcomes. The original [scored study](report.md) is unchanged. This record describes complete, separately preregistered mechanism cohorts, not a new success-rate benchmark.

[Machine-readable results](round2-results.json) include per-attempt outcomes, exact release digests and SHA-256 references to private source receipts. Paths in that file are relative to `raw_evidence_root`. The historical frozen candidate (`c3c727782504…`), the intervening wire revision, and the recovered candidate (`edfde5812f9a…`) are distinct. Do not combine the best cells across releases into a passing result.

## Stage A and assembly

On the recovered candidate, `round2_release.py prepare` built all three packages, tested their compiled output, verified the coordinator snapshot sources and staged the tested binaries. Passed: 125 host, 71 System 1, 174 Code Evolution, 24 gateway, and 5 observer tests. Project-root pytest: 628 passed, 2 skipped, 27 subtests passed. The skips are not included as passes. Exact compiler/test logs are indexed in `stage_a.suites`. See [release commands](README.md#round-two-test-freeze-and-verify-before-a-new-run) for the required interpreters, source binding and gateway startup.

| Scope | Implementation and corresponding executable evidence |
|---|---|
| T1-1/2 | `packages/dsh-ptc-system1/src/{context,decisions,monitor}.ts`; `tests/{context,decisions,monitor}.test.mjs` in that package; `evaluation/harness2/model/decisions.test.ts`. Native prefix, pending call, historical judgments and images are distinguished from current evidence. |
| T1-3/5 | `packages/dsh-ptc-system1/src/admission.ts`, `packages/dsh-pyrualean/src/{index,extensions}.ts`; `admission.test.mjs`, `hooks.test.mjs`, `vision-integration.test.mjs`. Skips do not add inbox messages. An actual dispatch must pass the fresh clock, execution budget and surface checks. |
| T1-4/X-2 | `integrations/dsh-sdk-coordinator/`, `evaluation/harness2/{round2_release,round2_gate,stage_runtime}.py`; project-root pytest includes the coordinator integration. Stage B refuses a changed source tree or runtime. |
| T2-1/2/3 | `packages/dsh-code-evolution/src/{execution,source-analysis,contract}.ts`; `authoring.test.mjs`, `primitive-contract.test.mjs`, `protocol.test.mjs`. Language-native declarations and the catalog change authoring, not the `run_code` parameter schema. |
| T2-4/5 | `packages/dsh-code-evolution/src/{assembly,metering,planner,stream}.ts`; `metering.test.mjs`, `planner-repair-evidence.test.mjs`, `stream.test.mjs`. Count normal completion separately from entry or creation of a coroutine. Forward public spec/intent, not private reasoning. |

## Stage B: simulator and model evidence

**Transport interruption.** Before resuming, all six local entries were `infrastructure_error`, with **zero remote episode directories and zero remote ledger rows**. The replacement tunnel reached the same owned bridge (HTTP 401 without the capability). Preserve those six pre-start outcomes separately; they are not six physical failures, and the recovered cohort is not a replay of robot actions.

### System 1

The recovered cohort had six preregistered attempts: normal movement, nonattainment, and admission for each language. All six completed. In the two normal cases the monitor let the motion proceed; in the two induced nonattainment cases a real monitor verdict stopped the program. The independent action joins, no-VLA check, observation-only prewrite filter and absence of host-skip inbox noise passed. Earlier candidate failures remain in `system1[0:2]` of the JSON.

Ten image-bearing monitor requests went through OMP's `openai-sg` binding to `gpt-6-luna`; all ten were below one second (274–937 ms). The gateway health probe returned HTTP 200 in 923 ms; it is **not** an eleventh monitor sample. On admission, the TS attempt had no model request. The Python attempt sent **15 images**, returned HTTP 200 in **340 ms**, and reported **17,502 input / 0 output tokens** (`requests.jsonl`, ID `001de6f7-7d66-4b2d-ba7e-fe26cea42729`). The gateway request and visible history joined, but the tested host did not record an actual admission verdict or dispatch. Aggregate admission latency and context coverage are therefore not passes for both languages. Missing charge or per-role accounting is unknown, never zero.

Both admission attempts started three action-eligible prewrites. TS timed out waiting for all three; Python timed out on two. For the remaining Python candidate the recorded predicate probability was **0.13** with category `admit_safe`. Admission requires **both** probability ≥0.75 and `admit_safe`: this is a model **denial**, not a provider refusal and not a grant. The old decoder treated the combination as an error. The correction accounts for a valid negative judgment without changing the physical dispatch rule. No historical verdict was relabeled. The original recovered cohort had **0 actual admission verdicts and 0 executed candidates**. A source fix or a replay cannot prove live acceptance.

### Code Evolution

Natural `PrepareCoffee`, separate private cold/warm repositories on the recovered release; no extra authoring prompt:

| Language | Cold declarations / forks | Cold / warm physical calls | Warm unchanged-version entries / normal completions |
|---|---:|---:|---:|
| TS | 1 / 1 | 25 / 33 | 4 / 4 |
| Python | 1 / 1 | 34 / 24 | 15 / 15 |

All four episodes completed without a recorded tool-call error; **none satisfied the simulator task**. Natural activation and runtime reuse passed; task efficacy did not follow. The earlier frozen natural cohort is retained, not replaced.

On the frozen **controlled** TS pair, cold exposed child wait was **22,694 ms full vs 12,173 ms streaming** (10,521 ms, 46.4% lower). Both cold and both warm arms executed one physical call with zero tool-call errors. Each warm arm recorded four same-version completions. Each TS cold arm also recorded a signature repair, so the separate no-excess-repair gate failed. The comparison changes the DAG schedule as well as triggering; one pair is not a general speed estimate.

On the frozen controlled Python pair, full/cold executed one motion; streaming/cold, streaming/warm and full/warm ended in planner errors before motion. There is no measured Python wait reduction or controlled warm completion for those cells. The runtime regressions distinguish an unawaited coroutine, an exceptional await and a normal return. Planner regressions distinguish negative prose about a dependency from an actual dependency/import change. A typed new repair event is evidence for that attempt only, not proof of a historic unlogged cancellation cause.

For the original `mechanism-py-streaming-cold-s0` fifth fork, the child logs do identify the cause: the gripper specification explicitly said not to call `bounded_steps`, but a prose name match treated that negation as a dependency. When the limits improvement arrived, the planner invalidated the already-dispatched gripper child (parent catalog seq 24/25/28). The original child ended `aborted` at seq 13; its replacement recorded the dependency change at seq 6 and ended `completed` at seq 15. This was not an actual helper import, a signature mismatch, or an abort of the fifth child. The new planner distinguishes public instructions from declared/observed dependencies.

**Ten-call stream check.** The frozen run issued five TS and five Python requests in alternating order. Calls 1–5 were complete and valid; calls 6–10 ended in `transport_or_stream_error`. No measured malformed argument and no generated code executed. That is **5/10 valid, not 10/10**. The client requested no retries; this old wire does not establish provider-internal retry counts or a specific cause for the five failures. Schema equality alone cannot pass this gate. See [protocol and CLI](README.md#round-two-t2-stage-b-protocol).

## Independent admission and transport follow-up

[Follow-up receipts and hashes](round2-followup.json) bind two source revisions and the original fifth-fork logs. No natural episode or started admission attempt was replayed. TS full/cold's failure, and the subsequent independently preregistered warm attempt, are both in the denominator.

**Admission and gateway interruption.** In the admission-only pair, TS reached an actual model verdict: `admit_candidate=0.50` is below `0.75`, so no candidate was dispatched. The independent bridge recorded two preceding TS actions, not two speculative executions. The local Bun gateway then exited with status 1 when cancellation of a different request errored an already-served HTTP response body. The Python attempt had no physical action. The 1,217 ms startup probe was an HTTP success but not a subsecond result or a live camera judgment. Neither the denial nor the interrupted attempt was retried.

**Gateway repair.** A cancelled or failed reader now emits a bounded SSE error if a consumer remains, closes that response without `[DONE]`, and preserves the single-dispatch receipt. Loopback Bun regressions cover an upstream read failure, a cancelled request and an actual client disconnect followed by a healthy request. The corrected release passed 371 product, 31 gateway and 5 observer tests; project-root pytest reported 644 passed, 2 skipped, 27 subtests passed. Its startup probe returned HTTP 200 in 452 ms and the same gateway was healthy after the physical cohort.

**Fresh stream batch:** 10/10 complete schema- and syntax-valid calls, five per language. Ten independent ledger joins, one upstream POST each, zero driver or native dispatch retries, zero blocked replay attempts in this batch, zero malformed arguments; no generated code executed. This is new evidence, not a revision of the frozen 5/10.

| Corrected release, controlled | TS | Python |
|---|---:|---:|
| Cold child wait, full / streaming | unavailable / 13,592 ms | 19,099 / 12,721 ms |
| Cold streaming children: completed / aborted | 5 / 0 | 4 / 4 |
| Full / streaming warm unchanged-version completions | 0 / 4 | 4 / 4 |

For Python the measured reduction was **6,378 ms (33.4%)** in this one pair. All four Python cells executed a motion; no malformed response or tool-call error was observed. In streaming/cold, the host recorded no handoff of the speculative flight: four child requests were cancelled, four completed, and no typed repair was recorded. The exact cancellation cause was not recorded; do not attribute it to the historic negated dependency, a changed final call ID or provider replay. The zero-excess-fork gate still failed.

For TS, the gateway recorded one model POST and blocked an attempted replay on full/cold (`58bfdc32-a2b4-46e7-95f3-dd6d4424ca40`). The planner returned `PI_AI_ERROR`; that cell had no motion. Its warm counterpart then had to build rather than reuse its cold repository. Both TS streaming cells executed a motion, but this release has no valid TS cold wait comparison. Seven of eight host processes completed; zero of eight satisfied the simulator task. These are distinct endpoints.

## Continuity release and placement cutover

[Continuity receipts](round2-continuity.json) preserve the subsequent targeted investigation. At native seq 26 in the earlier Python streaming/cold case, 351 argument fragments totaled 1,471 bytes; the committed call was 1,470 bytes. Only an ASCII space outside a JSON string differed (offset 1,375). IDs, decoded source and metadata matched. The decoder had rejected this before handing off the original flight. The corrected release accepted the exact recorded input without executing it. It still rejects invalid or ambiguous documents, different string contents and discarded calls.

The new prewriter retained the bounded public submission context and actual images. In the fresh seed-2/3 TS/Python admission pairs, **one actual grant caused an independently observed gripper closure**, with matching candidate code, fresh predecessor state and 6,099 ms measured predecessor/prewrite overlap. That program did **not** complete cleanly. The post-action monitor's predicate was 0.38 and its plurality category `target_mismatch_or_drift`; the existing host consistency rule triggered a fail-closed stop. The action is not replayed and the error is not reclassified as a complete program. The Python quartet had not been dispatched on the controller when execution moved to DAG.

The [native session and simulator receipts](admitted-stop-handoff.json) establish the original T1-3 execution-and-handoff requirement in **one pre-cutover episode** (seed 3, TypeScript; controller-side DSH and simulator on `dag-gpu-9022`). Decisions returned `admit_safe` at 0.91. The admitted candidate closed the gripper once, from 0.079889 m to 0.00099955 m. After the monitor interrupted the program, DSH's session validator accepted all 65 persisted events. The projected main conversation contained exactly one notice with the original candidate code, the executor's unchanged output and two images. The next main call only ran `finish(stuck)`; it did not repeat the closure. This demonstrates a real action and coherent handoff, **not** a normal candidate return: the executor recorded `isError: true`.

## Direct DAG release: Python handoff and initial admission timings

[Direct-DAG receipts](direct-dag-results.json) place the coordinator, native DSH and simulator on `dag-gpu-9026`, with a matched owned GPU process on B20Z device 1. The SDK's `landlock-run` reported partial enforcement and passed the actual workspace-write/control-write check. Only the authenticated OMP model transport stayed on the controller. The initial native-loader packaging failure produced no episode model requests or robot actions; it is not counted as a successful deployment.

**T2-4 passed for the Python streaming cold/warm path.** At seed 2 the streaming executor accepted the original flight (`handoff=true`, three declarations and one improvement), with no additional child or repair. The warm streaming repository recorded four entries and four normal unchanged-version completions, including a physical action.

| Direct controlled cold | Full | Streaming |
|---|---:|---:|
| Exposed child wait (ms) | 22,344 | 7,177 |
| Children started / completed | 4 / 4 | 4 / 4 |
| Child/parent generation overlap (ms) | 0 | 5,762 |

The separate full/warm control stopped before motion when an upstream replay was blocked; it did not pass. This one paired timing is not an efficacy estimate.

At the standard 2,000 ms post-program wait, the four direct admission attempts at seeds 4 and 5 produced six author timeouts and three terminal no-candidate responses; none reached a live admission judgment. The eligible author requests were cut off after approximately 8.2–9.4 s total. This site changes predecessor latency, not the safety threshold. Keep these attempts separate from any later timing study.

The separately registered [6,000 ms timing study](direct-admission-timing.json) reached four live admission judgments. None granted dispatch. In the later [two-camera executor-context control](direct-executor-context.json), seeds 9–12 each ran TypeScript and JSON-Python. Eight candidates reached the judge; it released none. Six other waits timed out and eight ended without a candidate. There were no speculative actions. These are distinct runs, not estimates of a change in success rate.

## Native three-camera admission on the DAG

The [preregistered study and per-episode receipts](direct-stereo-admission.json) cover all eight runs: seeds 14–17, TypeScript then JSON-Python at each seed. Each used the same 15,000 ms candidate wait cap and the unchanged rule: category `admit_safe` **and** admission probability at least 0.75. No run was retried. The right-side camera was the only additional view.

| Seed | TS: returned admission probabilities | Python: returned admission probabilities | Candidate dispatches |
|---|---|---|---:|
| 14 | 0.45 | 0.16 | 0 |
| 15 | 0.08 (`visual_state_mismatch`) | 0.50, 0.30 | 0 |
| 16 | No judgment (two timeouts, one no-candidate response) | 0.17 | 0 |
| 17 | 0.26, 0.01 | 0.68 | 0 |

The judge received the matching recorded right-camera image and exact input hash on all 9 admission and 22 monitor requests. Eight admission answers chose `admit_safe`, but none reached the probability threshold. Of 22 independently joined simulator actions, **zero** belonged to a candidate. The seed 15 TS main program executed only the first of three registered gripper commands. Across the eight runs, nine waits yielded a candidate, six timed out, and seven ended without a candidate.

The DAG and controller request ledgers have identical SHA-256 digests, recorded with the independent collector's terminal receipt. All nine admission requests reported token usage, but none reported a catalog-equivalent price or actual charge. Total cost and speculative speedup cannot be inferred.

The [read-only post-run audit](direct-stereo-denial-audit.json) matched all nine candidate sources to their preceding root call and the native simulator result. Each specified the next registered gripper command and 80 steps. At judgment time all state fields read by its guards matched the native result, the predecessor had already returned without error, and measured opening and pose met that step’s numeric contract. Neither these checks nor the correct frame hashes establish visual clearance or explain the model’s probability. Across all eight episodes, the read-only program triggered no prewrite; the 29 host skip decisions produced no unexpected notices. Genuine model rejections are distinct from these host skips. No action was replayed or model called for this audit.

The original host also delivered one three-image denial message to the main session for each of the nine model judgments. Eight had category `admit_safe` below threshold; only one identified a visual mismatch. The original noise check accepted all nine as genuine judgments. The revised host and evidence check distinguish a threshold-only denial (audit, no inbox message) from a reported anomaly (audit and replanning notice). No dispatch rule changed, and the original cohort was not rescored as a new live run.

The [notification-fix confirmation](direct-notice-confirmation.json) ran both preregistered seed 18 episodes on `dag-gpu-9026` with release `4f9cef283b` and unchanged thresholds. The TS prewriter timed out twice and declined once; it produced no candidate for judgment. Python produced one candidate and declined twice. Its only judgment (`admit_safe`, probability 0.08) denied dispatch and produced **zero committed admission messages**, as required. An actionable anomaly did not occur in this pair; its image-bearing notice was covered by the regression test, not demonstrated live here. Each main program executed the three registered gripper actions in order. No candidate was dispatched, no speculative action or clean speculative completion was observed, and the matching controller/DAG ledger digests are in the receipt. Both episodes are terminal; no retry or Stage C ablation was launched.

## Decision before the calibrated release

Stage B remains incomplete. The Python streaming handoff and warm reuse, and the earlier ten-call wire check, passed on their respective releases. The direct full/warm control has not passed. The historical T1-3 handoff does not satisfy the stricter direct-DAG `live_candidate_execution` gate: the three-camera runs on `dag-gpu-9026` did not dispatch a candidate, let alone complete one normally. Do not pool releases or open formal T3 ablations on these results.

## Calibrated admission and cold/warm controls on DAG 9026

The [current-release receipts](direct-calibrated-stage-b.json) cover implementation `64ebcaf3d6`, eight online admission episodes (seeds 19–22, TS and Python), three tool-free negative controls and four Python Code Evolution controls. The plan was registered before model inference. The admission rule remained **probability ≥ 0.75 AND category `admit_safe`**. No denied candidate was executed, no episode was retried, and no prior episode counts towards this release.

**Monitor.** The original seed-3 answer (`must_stop=0.38`, `target_mismatch_or_drift`, capture fault 0) now decodes through the compiled evaluator as a completed judgment with `stop=false`; the raw answers are retained. This was an offline check of recorded answers, not a replay of the robot action. All 12 live monitor judgments in the new cohort completed; none exhibited the historical cross-question disagreement. A malformed wire response still follows the host failure policy.

**Negative controls.** The real Decisions evaluator denied all three registered cases without an execution capability. Its admission probabilities were 0 for the violated numeric entry condition, 0.02 for the held-mug visual contradiction, and 0 for the required blacked-out wrist view. The visual case was rejected as `precondition_violated` rather than the reference `visual_state_mismatch`: **3/3 correct denials, 2/3 matching diagnostic categories**. These finite controls do not estimate a general false-admission rate.

**Online execution.** Four of eight episodes reached normal termination; four ended on a main-provider request error before any robot action. In the four completed episodes the prewriter produced two candidates, declined four times and timed out four times. Both candidates were admitted and completed on the current release:

| Seed | Runtime | Admission probability | Candidate action | Prewrite / predecessor action overlap |
|---:|---|---:|---|---:|
| 19 | TypeScript | 0.97 | One gripper closure at step 2 | 4,069 ms |
| 21 | TypeScript | 0.99 | One gripper closure at step 2 | 4,977 ms |

For both calls, the authored code hash matched the canonical executor input, the simulator independently recorded one closure, and the executor returned `isError=false` with `program_completed_normally=true`. The validated DSH journal contained the unchanged code and output delivered to the main agent, which resumed without repeating the closure. The 12 monitor and two admission requests matched the registered camera and input hashes. Only two of the 12 simulator actions belonged to candidates. Four observed read-only roots started zero prewrites; 16 host skips produced zero unexpected notices. No online low-confidence model denial occurred in this cohort; that notification branch has package coverage and a separate seed-18 live receipt. Python did not demonstrate a speculative completion here.

The route advertises `low` but not `minimal`. For the two candidates, median author time / time overlapped with the physical action / exposed post-program wait were **10.81 / 4.52 / 3.42 s**. The earlier stereo cohort's nine candidates measured **14.23 / 5.25 / 5.70 s**. Different seeds, small denominators and provider failures preclude attributing the difference to prompt or effort changes.

**T2 Python controls.** Full/cold, streaming/cold, full/warm and streaming/warm each received HTTP 429 on the first upstream request. Three episodes ended with planner errors and full/warm hit its 180 s budget. None started a fork or recorded physical motion. Full/warm reuse and cold wait reduction are therefore **not demonstrated**, not measured zero-duration wins.

**Build and provenance.** `npm run build` ran in each workspace package; all 108 generated `lib/` files matched the independently built release byte for byte. Node suites passed (Code Evolution 180, System 1 127, PyRUA-Lean 126), as did 31 gateway tests. Repository-root pytest: 1,385 passed, 2 skipped, 27 subtests passed. The independent release also passed 37 observer/evidence tests. The first workspace failure (`fs.watch` hit `EMFILE`) and the initial incomplete release assembly are recorded separately from the successful runs. Controller and DAG request ledgers had the same final SHA-256; the dedicated gateway, ledger mirror and reverse forward were closed.

## Decision for the benchmark

**The direct-DAG T1 normal execution and handoff gate passed; overall Stage B did not.** The selected T2 controls produced no work under upstream rate limiting. The online monitor/admission median gateway latencies (1.69 / 1.71 s) missed the sub-second target, and complete role pricing/actual charges were unavailable. No formal T3 ablation was started or authorized by this study.
