# T1/T2 real no-VLA simulator ablation

## Executive summary

- **0/18 distinct scored episodes achieved the simulator predicate.** TypeScript has paired seeds 0 and 1; Python has seed 0. The same three native-baseline episodes are referenced by both T1 (12 comparison rows) and T2 (9 rows), but are not counted twice in the 18-episode union. Sixteen setup/smoke/mechanism diagnostic episodes are separate.
- All initial state/RGB pair hashes match within task/seed/variant. The scored deadline was 300 seconds with 40 program/turn slots. No VLA was loaded or exposed. The official DSH loop and real OMP Codex route were used.
- Natural-task evolution policies emitted no function demand/forks. Therefore the natural-task wall differences do **not** demonstrate a streaming/DAG speedup. The Python streaming scored row is a retained post-start malformed-model-JSON failure (15.696 s, zero robot effects), not a successful fast solution.
- Scored admission had **0 accepted candidates and 0 model admission judgments**; all recorded decisions were host-side rejection/guard paths. Stale final-program snapshot identities and short candidate windows are retained as observed limitations. Main's later fixed-snapshot production replay is linked in `admission-replay-evidence.json`, explicitly outside efficacy statistics.
- The 16 actual-judgment stops received independent, outcome-blind review: **0 confirmed effective, 2 model-adjudicated false alarms, 14 inconclusive**. Primary effectiveness remains unavailable; bounds are [0, 0.875], and classified-only 0/2 must not be presented as overall accuracy. Reviewer-only catalog-equivalent cost was $0.64320; actual subscription charge is unavailable. The original two inconclusive reviews retain their missing-before-RGB / masked-origin prompt limitation; no cases were rerun.
- Controlled predeclared-function diagnostics exercised real native forks. TypeScript cold streaming started 4/4 forks before main block completion (peak 4) and had 2.877 s measured exposed fork overlap versus 13.497 s for full-trigger legacy scheduling. **Streaming TypeScript generated invalid primitive calls and performed no motion**, so its shorter wall time is not successful execution speedup. The primitive-contract drift was fixed only after the frozen scored runs.
- Fixed-runtime Python controlled cold full/streaming both performed the real five-frame gripper sequence; streaming started four forks during main output plus one repair fork. Full warm reused unchanged module versions with five recorded wrapper invocations and real robot effects. Streaming warm had a retained malformed-JSON failure and no effects; no warm success/reuse claim is made for it. Python async wrapper counts prove invocation/coroutine creation, not necessarily awaited body entry.

## Evidence and limitations

Complete private traces, commands, source/module hashes, role-level accounting, sensor indices and backend archives remain addressable through `metrics.json` and `study-provenance.json`. Actual subscription dollar charges, usage for cancelled requests lacking a final usage record, causal early-stop validity, and statistical performance significance remain unavailable. Known cost subtotals never replace missing usage. Public replay-safe commands and safety boundaries are in `README.md`. No scored episode was retried after a verdict.

Only newly launched episodes are included. Success is the simulator predicate, never a model claim. Scored attempts and controlled diagnostics are separate cohorts. Native PTC rows are shared comparators for T1 and T2, not duplicated independent trials.

Codex subscription charges are not observable. Dollar figures are catalog-equivalent token accounting, not invoices. A known subtotal does not fill in unreported usage from cancelled requests.

## Scored attempts

| Arm | Variant | n (all) | ITT success | Mean policy s | P95 policy s | Complete catalog $ | Known catalog subtotal $ | Forks | Early-stop rate | Admission hits/decisions |
|---|---|---|---|---|---|---|---|---|---|---|
| evolution-full | reg-py-json | 1 | 0.000 | 274.168 | 274.168 | 0.540 | 0.540 | 0 | 0.000 | unavailable |
| evolution-full | reg-ts | 2 | 0.000 | 238.673 | 293.959 | unavailable | 1.347 | 0 | 0.000 | unavailable |
| evolution-streaming | reg-py-json | 1 | 0.000 | 15.696 | 15.696 | 0.020 | 0.020 | 0 | 0.000 | unavailable |
| evolution-streaming | reg-ts | 2 | 0.000 | 227.486 | 230.891 | 1.257 | 1.257 | 0 | 0.000 | unavailable |
| native-ptc | reg-py-json | 1 | 0.000 | 209.274 | 209.274 | 0.435 | 0.435 | 0 | 0.000 | unavailable |
| native-ptc | reg-ts | 2 | 0.000 | 170.336 | 172.938 | 0.953 | 0.953 | 0 | 0.000 | unavailable |
| system1-admission | reg-py-json | 1 | 0.000 | 98.682 | 98.682 | unavailable | 0.844 | 0 | 1.000 | 0.000 |
| system1-admission | reg-ts | 2 | 0.000 | 53.963 | 59.846 | unavailable | 1.004 | 0 | 1.000 | 0.000 |
| system1-text | reg-py-json | 1 | 0.000 | 56.071 | 56.071 | 0.215 | 0.215 | 0 | 1.000 | unavailable |
| system1-text | reg-ts | 2 | 0.000 | 49.102 | 49.102 | 0.550 | 0.550 | 0 | 1.000 | unavailable |
| system1-vision | reg-py-json | 1 | 0.000 | 89.353 | 89.353 | 0.317 | 0.317 | 0 | 1.000 | unavailable |
| system1-vision | reg-ts | 2 | 0.000 | 79.040 | 81.559 | 0.768 | 0.768 | 0 | 1.000 | unavailable |

### Measured latency components (milliseconds)

Main decode is the observed main assistant-stream interval (including provider latency). Child wait is the union of actual fork lifetimes intersected with the admitted root execute→materialized interval. Materialization also includes publication, validation and assembly; it is not interchangeable with child wait. Simulator motion wall is measured remotely, including observation recording. Components can overlap and must not be added as a serial budget.

| Arm / variant | Main mean/P95 | Child wait mean/P95 | Materialization mean/P95 | Simulator motion mean/P95 | Local robot-call mean/P95 |
|---|---|---|---|---|---|
| evolution-full / reg-py-json | 115845 / 115845.000 (n=1) | 0 / 0.000 (n=1) | 239.324 / 239.324 (n=1) | 35906.645 / 35906.645 (n=1) | 142979 / 142979.000 (n=1) |
| evolution-full / reg-ts | 104098 / 129545.500 (n=2) | 0 / 0.000 (n=2) | 17.239 / 19.193 (n=2) | 33326.043 / 39169.796 (n=2) | 122349 / 148944.900 (n=2) |
| evolution-streaming / reg-py-json | 14661 / 14661.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 0 / 0.000 (n=1) | unavailable / unavailable (n=0) |
| evolution-streaming / reg-ts | 91277 / 94466.600 (n=2) | 0 / 0.000 (n=2) | 18.788 / 18.975 (n=2) | 35073.785 / 35394.625 (n=2) | 125333.500 / 125355.550 (n=2) |
| native-ptc / reg-py-json | 76908 / 76908.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 34682.610 / 34682.610 (n=1) | 121935 / 121935.000 (n=1) |
| native-ptc / reg-ts | 64627 / 64848.400 (n=2) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 29440.526 / 29881.119 (n=2) | 95359.500 / 97174.350 (n=2) |
| system1-admission / reg-py-json | 37749 / 37749.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 8073.402 / 8073.402 (n=1) | 39022 / 39022.000 (n=1) |
| system1-admission / reg-ts | 27342.500 / 27601.250 (n=2) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 5932.776 / 10066.425 (n=2) | 17475.500 / 18542.450 (n=2) |
| system1-text / reg-py-json | 22488 / 22488.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 10260.200 / 10260.200 (n=1) | 20130 / 20130.000 (n=1) |
| system1-text / reg-ts | 26754.500 / 27600.050 (n=2) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 3298.636 / 4547.152 (n=2) | 18022.500 / 18338.850 (n=2) |
| system1-vision / reg-py-json | 33944 / 33944.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 14389.399 / 14389.399 (n=1) | 34129 / 34129.000 (n=1) |
| system1-vision / reg-ts | 37331 / 39774.500 (n=2) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 12065.429 / 12599.325 (n=2) | 24246 / 24697.800 (n=2) |

### Main / monitor / prewrite / admission / fork accounting

| Arm / variant | Role | Requests | Input tokens | Output tokens | Image inputs | Complete catalog $ | Known subtotal $ | Missing usage |
|---|---|---|---|---|---|---|---|---|
| evolution-full / reg-py-json | main | 13 | 229688 | 2122 | 133 | 0.540 | 0.540 | 0 |
| evolution-full / reg-ts | main | 30 | unavailable | unavailable | 272 | unavailable | 1.347 | 1 |
| evolution-streaming / reg-py-json | main | 1 | 12146 | 107 | 3 | 0.020 | 0.020 | 0 |
| evolution-streaming / reg-ts | main | 29 | 478867 | 4009 | 242 | 1.257 | 1.257 | 0 |
| native-ptc / reg-py-json | main | 12 | 191648 | 1314 | 86 | 0.435 | 0.435 | 0 |
| native-ptc / reg-ts | main | 24 | 358616 | 2862 | 162 | 0.953 | 0.953 | 0 |
| system1-admission / reg-py-json | main | 8 | 119609 | 742 | 45 | 0.471 | 0.471 | 0 |
| system1-admission / reg-py-json | system1-monitor | 4 | 4897 | 300 | 8 | 0.064 | 0.064 | 0 |
| system1-admission / reg-py-json | system1-prewrite | 8 | unavailable | unavailable | 0 | unavailable | 0.309 | 4 |
| system1-admission / reg-ts | main | 12 | 154395 | 1244 | 45 | 0.778 | 0.778 | 0 |
| system1-admission / reg-ts | system1-monitor | 2 | 2461 | 127 | 4 | 0.031 | 0.031 | 0 |
| system1-admission / reg-ts | system1-prewrite | 12 | unavailable | unavailable | 0 | unavailable | 0.195 | 10 |
| system1-text / reg-py-json | main | 5 | 66213 | 450 | 23 | 0.204 | 0.204 | 0 |
| system1-text / reg-py-json | system1-monitor | 1 | 701 | 76 | 0 | 0.011 | 0.011 | 0 |
| system1-text / reg-ts | main | 11 | 138080 | 1151 | 39 | 0.529 | 0.529 | 0 |
| system1-text / reg-ts | system1-monitor | 2 | 1402 | 138 | 0 | 0.021 | 0.021 | 0 |
| system1-vision / reg-py-json | main | 7 | 96935 | 684 | 29 | 0.270 | 0.270 | 0 |
| system1-vision / reg-py-json | system1-monitor | 3 | 3672 | 221 | 6 | 0.048 | 0.048 | 0 |
| system1-vision / reg-ts | main | 15 | 197695 | 1499 | 59 | 0.705 | 0.705 | 0 |
| system1-vision / reg-ts | system1-monitor | 4 | 4888 | 286 | 8 | 0.063 | 0.063 | 0 |

### Branch activation and independently adjudicated stops

| Arm / variant | Fork starts during main stream | Peak fork concurrency | Streaming handoffs | Actual admission judgments | Eligible stops | Valid / false / unresolved | Effective fraction | Bounds | Warm runtime reuse mean |
|---|---|---|---|---|---|---|---|---|---|
| evolution-full / reg-py-json | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| evolution-full / reg-ts | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| evolution-streaming / reg-py-json | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| evolution-streaming / reg-ts | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| native-ptc / reg-py-json | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| native-ptc / reg-ts | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| system1-admission / reg-py-json | 0 | 0 | 0 | 0 | 4 | 0 / 0 / 4 | unavailable | [0.0, 1.0] | unavailable |
| system1-admission / reg-ts | 0 | 0 | 0 | 0 | 2 | 0 / 0 / 2 | unavailable | [0.0, 1.0] | unavailable |
| system1-text / reg-py-json | 0 | 0 | 0 | 0 | 1 | 0 / 0 / 1 | unavailable | [0.0, 1.0] | unavailable |
| system1-text / reg-ts | 0 | 0 | 0 | 0 | 2 | 0 / 0 / 2 | unavailable | [0.0, 1.0] | unavailable |
| system1-vision / reg-py-json | 0 | 0 | 0 | 0 | 3 | 0 / 1 / 2 | unavailable | [0.0, 0.6666666666666666] | unavailable |
| system1-vision / reg-ts | 0 | 0 | 0 | 0 | 4 | 0 / 1 / 3 | unavailable | [0.0, 0.75] | unavailable |

## Diagnostic attempts

| Arm | Variant | n (all) | ITT success | Mean policy s | P95 policy s | Complete catalog $ | Known catalog subtotal $ | Forks | Early-stop rate | Admission hits/decisions |
|---|---|---|---|---|---|---|---|---|---|---|
| diagnostic-system1-admission | reg-ts | 1 | unavailable | 13.142 | 13.142 | unavailable | 0.129 | 0 | 0.000 | 0.000 |
| evolution-full | reg-ts | 2 | unavailable | 50.619 | 60.868 | 1.158 | 1.158 | 4 | 0.000 | unavailable |
| evolution-full-mechanism-smoke-cold | reg-py-json | 1 | unavailable | 48.114 | 48.114 | 0.690 | 0.690 | 4 | 0.000 | unavailable |
| evolution-full-mechanism-smoke-warm | reg-py-json | 1 | unavailable | 26.873 | 26.873 | 0.176 | 0.176 | 0 | 0.000 | unavailable |
| evolution-streaming | reg-ts | 2 | unavailable | 29.408 | 32.430 | 1.118 | 1.118 | 4 | 0.000 | unavailable |
| evolution-streaming-mechanism-smoke-cold | reg-py-json | 1 | unavailable | 44.301 | 44.301 | unavailable | 0.696 | 5 | 0.000 | unavailable |
| evolution-streaming-mechanism-smoke-warm | reg-py-json | 1 | unavailable | 16.742 | 16.742 | 0.020 | 0.020 | 0 | 0.000 | unavailable |
| evolution-streaming-smoke | reg-py-json | 1 | unavailable | 27.971 | 27.971 | 0.992 | 0.992 | 6 | 0.000 | unavailable |
| evolution-streaming-smoke | reg-ts | 1 | unavailable | 31.972 | 31.972 | unavailable | 0.447 | 6 | 0.000 | unavailable |
| native-ptc-smoke | reg-py-json | 1 | unavailable | 19.353 | 19.353 | 0.125 | 0.125 | 0 | 0.000 | unavailable |
| native-ptc-smoke | reg-ts | 3 | unavailable | 7.681 | 19.526 | unavailable | 0.143 | 0 | 0.000 | unavailable |
| system1-vision-smoke | reg-ts | 1 | unavailable | 0.716 | 0.716 | unavailable | 0 | 0 | 0.000 | unavailable |

### Measured latency components (milliseconds)

Main decode is the observed main assistant-stream interval (including provider latency). Child wait is the union of actual fork lifetimes intersected with the admitted root execute→materialized interval. Materialization also includes publication, validation and assembly; it is not interchangeable with child wait. Simulator motion wall is measured remotely, including observation recording. Components can overlap and must not be added as a serial budget.

| Arm / variant | Main mean/P95 | Child wait mean/P95 | Materialization mean/P95 | Simulator motion mean/P95 | Local robot-call mean/P95 |
|---|---|---|---|---|---|
| diagnostic-system1-admission / reg-ts | 9749 / 9749.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 558 / 558.000 (n=1) |
| evolution-full / reg-ts | 23297 / 27468.500 (n=2) | 6748.500 / 12822.150 (n=2) | 6812.896 / 12899.387 (n=2) | 449.338 / 452.241 (n=2) | 16146.500 / 16762.550 (n=2) |
| evolution-full-mechanism-smoke-cold / reg-py-json | 19194 / 19194.000 (n=1) | 15615 / 15615.000 (n=1) | 16373.512 / 16373.512 (n=1) | 457.124 / 457.124 (n=1) | 9699 / 9699.000 (n=1) |
| evolution-full-mechanism-smoke-warm / reg-py-json | 14189 / 14189.000 (n=1) | 0 / 0.000 (n=1) | 374.527 / 374.527 (n=1) | 438.944 / 438.944 (n=1) | 9112 / 9112.000 (n=1) |
| evolution-streaming / reg-ts | 21937 / 23441.800 (n=2) | 1438.500 / 2733.150 (n=2) | 1496.432 / 2792.446 (n=2) | 0 / 0.000 (n=2) | 4677 / 4892.100 (n=2) |
| evolution-streaming-mechanism-smoke-cold / reg-py-json | 19190 / 19190.000 (n=1) | 12515 / 12515.000 (n=1) | 13209.754 / 13209.754 (n=1) | 487.902 / 487.902 (n=1) | 8930 / 8930.000 (n=1) |
| evolution-streaming-mechanism-smoke-warm / reg-py-json | 15696 / 15696.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 0 / 0.000 (n=1) | unavailable / unavailable (n=0) |
| evolution-streaming-smoke / reg-py-json | 20247 / 20247.000 (n=1) | 0 / 0.000 (n=1) | 185.593 / 185.593 (n=1) | 0 / 0.000 (n=1) | unavailable / unavailable (n=0) |
| evolution-streaming-smoke / reg-ts | 16351 / 16351.000 (n=1) | 3259 / 3259.000 (n=1) | 3289.862 / 3289.862 (n=1) | 659.839 / 659.839 (n=1) | 9553 / 9553.000 (n=1) |
| native-ptc-smoke / reg-py-json | 6360 / 6360.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 646.608 / 646.608 (n=1) | 10480 / 10480.000 (n=1) |
| native-ptc-smoke / reg-ts | 10130 / 10130.000 (n=1) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 439.505 / 439.505 (n=1) | 8940 / 8940.000 (n=1) |
| system1-vision-smoke / reg-ts | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | unavailable / unavailable (n=0) | 0 / 0.000 (n=1) | unavailable / unavailable (n=0) |

### Main / monitor / prewrite / admission / fork accounting

| Arm / variant | Role | Requests | Input tokens | Output tokens | Image inputs | Complete catalog $ | Known subtotal $ | Missing usage |
|---|---|---|---|---|---|---|---|---|
| diagnostic-system1-admission / reg-ts | main | 2 | 24278 | 233 | 6 | 0.129 | 0.129 | 0 |
| diagnostic-system1-admission / reg-ts | system1-prewrite | 2 | unavailable | unavailable | 0 | unavailable | 0 | 2 |
| evolution-full / reg-ts | code-evolution-fork | 4 | 50125 | 653 | 0 | 0.534 | 0.534 | 0 |
| evolution-full / reg-ts | main | 6 | 86191 | 1629 | 22 | 0.624 | 0.624 | 0 |
| evolution-full-mechanism-smoke-cold / reg-py-json | code-evolution-fork | 4 | 50369 | 623 | 0 | 0.535 | 0.535 | 0 |
| evolution-full-mechanism-smoke-cold / reg-py-json | main | 2 | 25662 | 653 | 6 | 0.156 | 0.156 | 0 |
| evolution-full-mechanism-smoke-warm / reg-py-json | main | 3 | 41071 | 428 | 9 | 0.176 | 0.176 | 0 |
| evolution-streaming / reg-ts | code-evolution-fork | 4 | 50073 | 690 | 0 | 0.535 | 0.535 | 0 |
| evolution-streaming / reg-ts | main | 6 | 81691 | 1421 | 18 | 0.583 | 0.583 | 0 |
| evolution-streaming-mechanism-smoke-cold / reg-py-json | code-evolution-fork | 5 | unavailable | unavailable | 0 | unavailable | 0.539 | 1 |
| evolution-streaming-mechanism-smoke-cold / reg-py-json | main | 2 | 25677 | 671 | 6 | 0.157 | 0.157 | 0 |
| evolution-streaming-mechanism-smoke-warm / reg-py-json | main | 1 | 12556 | 119 | 3 | 0.020 | 0.020 | 0 |
| evolution-streaming-smoke / reg-py-json | code-evolution-fork | 6 | 75179 | 1064 | 0 | 0.805 | 0.805 | 0 |
| evolution-streaming-smoke / reg-py-json | main | 3 | 37959 | 665 | 9 | 0.187 | 0.187 | 0 |
| evolution-streaming-smoke / reg-ts | code-evolution-fork | 6 | unavailable | unavailable | 0 | unavailable | 0.171 | 3 |
| evolution-streaming-smoke / reg-ts | main | 2 | 24364 | 653 | 6 | 0.276 | 0.276 | 0 |
| native-ptc-smoke / reg-py-json | main | 1 | 11893 | 131 | 3 | 0.125 | 0.125 | 0 |
| native-ptc-smoke / reg-ts | main | 2 | 23493 | 261 | 6 | 0.143 | 0.143 | 0 |

### Branch activation and independently adjudicated stops

| Arm / variant | Fork starts during main stream | Peak fork concurrency | Streaming handoffs | Actual admission judgments | Eligible stops | Valid / false / unresolved | Effective fraction | Bounds | Warm runtime reuse mean |
|---|---|---|---|---|---|---|---|---|---|
| diagnostic-system1-admission / reg-ts | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| evolution-full / reg-ts | 0 | 3 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | 0.500 |
| evolution-full-mechanism-smoke-cold / reg-py-json | 0 | 2 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | 0.000 |
| evolution-full-mechanism-smoke-warm / reg-py-json | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | 1.000 |
| evolution-streaming / reg-ts | 4 | 4 | 1 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | 0.500 |
| evolution-streaming-mechanism-smoke-cold / reg-py-json | 4 | 3 | 1 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | 0.000 |
| evolution-streaming-mechanism-smoke-warm / reg-py-json | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| evolution-streaming-smoke / reg-py-json | 6 | 4 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| evolution-streaming-smoke / reg-ts | 6 | 3 | 1 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| native-ptc-smoke / reg-py-json | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| native-ptc-smoke / reg-ts | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |
| system1-vision-smoke / reg-ts | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | unavailable | unavailable | unavailable |

## Interpretation limits

- Every planned attempt remains in its cohort denominator, including malformed model output and assembly/planner failures. Infrastructure refusals are separately counted, never silently discarded.
- Mean/P95 uses observed launched-policy wall time, including failures. Small n and differing action trajectories do not establish a speedup or statistical significance.
- Zero declarations/forks means the natural policy did not exercise the mechanism. Controlled predeclared-function diagnostics are not task-success evidence.
- Cross-episode runtime reuse requires matching pre/post module digests plus new measured invocation journals. Declaration/catalog reuse is separately reported and is not execution reuse.
- Stop effectiveness retains inconclusive and unreviewed cases in its denominator. The primary fraction is unavailable when unresolved cases remain; bounds and classified-only values remain in JSON.
- No VLA is loaded or exposed. GPU and model-gateway resources are shared; these are not exclusive-resource speed measurements.
- Reviewer-only requests and their costs are separate from episode accounting.

## Pair checks

```json
[
  {
    "task": "PrepareCoffee",
    "seed": 0,
    "variant": "reg-py-json",
    "arms": [
      "native-ptc-smoke",
      "evolution-streaming-smoke",
      "native-ptc",
      "evolution-full",
      "evolution-streaming",
      "system1-admission",
      "system1-text",
      "system1-vision",
      "evolution-full-mechanism-smoke-cold",
      "evolution-full-mechanism-smoke-warm",
      "evolution-streaming-mechanism-smoke-cold",
      "evolution-streaming-mechanism-smoke-warm"
    ],
    "initial_hashes": [
      "62bf61e9a0a4b065cf330815d73d6ea41a29e77b9264a90e1910c20449285a01"
    ],
    "matched": true
  },
  {
    "task": "PrepareCoffee",
    "seed": 0,
    "variant": "reg-ts",
    "arms": [
      "native-ptc-smoke",
      "native-ptc-smoke",
      "evolution-streaming-smoke",
      "native-ptc",
      "evolution-full",
      "evolution-streaming",
      "system1-admission",
      "system1-text",
      "system1-vision",
      "system1-vision-smoke",
      "native-ptc-smoke"
    ],
    "initial_hashes": [
      "62bf61e9a0a4b065cf330815d73d6ea41a29e77b9264a90e1910c20449285a01"
    ],
    "matched": true
  },
  {
    "task": "PrepareCoffee",
    "seed": 1,
    "variant": "reg-ts",
    "arms": [
      "native-ptc",
      "system1-admission",
      "system1-text",
      "system1-vision",
      "evolution-full",
      "evolution-streaming",
      "evolution-full",
      "evolution-full",
      "evolution-streaming",
      "evolution-streaming",
      "diagnostic-system1-admission"
    ],
    "initial_hashes": [
      "d8acd584fb9ce7236a43c7df3a564af85d01b5bae5c0f4625bdc0a56aced703e"
    ],
    "matched": true
  }
]
```

## Per-episode evidence

| Episode | Cohort | Status | Environment success | Policy s | Robot calls / env frames | Remote tool calls / motions | Evidence |
|---|---|---|---|---|---|---|---|
| baseline-py-smoke-001 | diagnostic | completed | False | 19.353 | 5 / 10 | 3 / 1 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/baseline-py-smoke-001 |
| baseline-ts-smoke-002 | diagnostic | planner_error | False | 0.665 | 0 / 0 | None / None | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/baseline-ts-smoke-002 |
| baseline-ts-smoke-003 | diagnostic | completed | False | 21.611 | 5 / 5 | 3 / 1 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/baseline-ts-smoke-003 |
| evolution-py-smoke-001 | diagnostic | completed | False | 27.971 | 0 / 0 | 1 / 0 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/evolution-py-smoke-001 |
| evolution-ts-smoke-001 | diagnostic | completed | False | 31.972 | 5 / 10 | 3 / 1 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/evolution-ts-smoke-001 |
| native-ptc-reg-py-json-s0 | scored | completed | False | 209.274 | 37 / 755 | 26 / 12 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/native-ptc-reg-py-json-s0 |
| native-ptc-reg-ts-s0 | scored | completed | False | 173.227 | 30 / 629 | 19 / 9 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/native-ptc-reg-ts-s0 |
| paired0-evolution-full-reg-py-json-s0 | scored | completed | False | 274.168 | 48 / 733 | 32 / 20 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-evolution-full-reg-py-json-s0 |
| paired0-evolution-full-reg-ts-s0 | scored | completed | False | 177.243 | 32 / 585 | 22 / 9 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-evolution-full-reg-ts-s0 |
| paired0-evolution-streaming-reg-py-json-s0 | scored | planner_error | False | 15.696 | 0 / 0 | 1 / 0 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-evolution-streaming-reg-py-json-s0 |
| paired0-evolution-streaming-reg-ts-s0 | scored | completed | False | 231.269 | 41 / 766 | 27 / 14 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-evolution-streaming-reg-ts-s0 |
| paired0-system1-admission-reg-py-json-s0 | scored | completed | False | 98.682 | 19 / 167 | 10 / 4 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-system1-admission-reg-py-json-s0 |
| paired0-system1-admission-reg-ts-s0 | scored | completed | False | 60.500 | 10 / 236 | 6 / 2 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-system1-admission-reg-ts-s0 |
| paired0-system1-text-reg-py-json-s0 | scored | completed | False | 56.071 | 11 / 235 | 6 / 2 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-system1-text-reg-py-json-s0 |
| paired0-system1-text-reg-ts-s0 | scored | completed | False | 49.102 | 10 / 37 | 6 / 1 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-system1-text-reg-ts-s0 |
| paired0-system1-vision-reg-py-json-s0 | scored | completed | False | 89.353 | 15 / 314 | 10 / 4 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-system1-vision-reg-py-json-s0 |
| paired0-system1-vision-reg-ts-s0 | scored | completed | False | 76.240 | 11 / 256 | 7 / 3 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/paired0-system1-vision-reg-ts-s0 |
| system1-vision-ts-smoke-001 | diagnostic | planner_error | False | 0.716 | 0 / 0 | 1 / 0 | /var/tmp/pyrua-harness2-SimBench-f0n8J2Sc/system1-vision-ts-smoke-001 |
| t1-seed1-native-ptc-reg-ts-s1 | scored | completed | False | 167.444 | 33 / 627 | 21 / 12 | /var/tmp/pyrua-harness2-AdmissionPair-seed1-VeKZ0U/t1-seed1-native-ptc-reg-ts-s1 |
| t1-seed1-release-system1-admission-reg-ts-s1 | scored | completed | False | 47.426 | 10 / 26 | 7 / 1 | /var/tmp/pyrua-harness2-AdmissionPair-seed1-VeKZ0U/t1-seed1-release-system1-admission-reg-ts-s1 |
| t1-seed1-release-system1-text-reg-ts-s1 | scored | completed | False | 49.102 | 9 / 101 | 6 / 2 | /var/tmp/pyrua-harness2-AdmissionPair-seed1-VeKZ0U/t1-seed1-release-system1-text-reg-ts-s1 |
| t1-seed1-release-system1-vision-reg-ts-s1 | scored | completed | False | 81.839 | 12 / 286 | 9 / 3 | /var/tmp/pyrua-harness2-AdmissionPair-seed1-VeKZ0U/t1-seed1-release-system1-vision-reg-ts-s1 |
| t1-seed1-evolutionpair-evolution-full-reg-ts-s1 | scored | timeout | False | 300.102 | 57 / 792 | 36 / 24 | /var/tmp/pyrua-harness2-EvolutionPair-p7C9F4AG/t1-seed1-evolutionpair-evolution-full-reg-ts-s1 |
| t1-seed1-evolutionpair-evolution-streaming-reg-ts-s1 | scored | completed | False | 223.703 | 43 / 692 | 30 / 20 | /var/tmp/pyrua-harness2-EvolutionPair-p7C9F4AG/t1-seed1-evolutionpair-evolution-streaming-reg-ts-s1 |
| baseline-ts-smoke-001 | diagnostic | planner_error | False | 0.766 | 0 / 0 | None / None | /tmp/pyrua-harness2-SimBench-f0n8J2Sc/baseline-ts-smoke-001 |
| mechanism-py-full-cold-s0 | diagnostic | completed | False | 48.114 | 6 / 5 | 4 / 1 | /var/tmp/pyrua-mechanism-python-SimBench-20261126/mechanism-py-full-cold-s0 |
| mechanism-py-full-warm-s0 | diagnostic | completed | False | 26.873 | 6 / 5 | 4 / 1 | /var/tmp/pyrua-mechanism-python-SimBench-20261126/mechanism-py-full-warm-s0 |
| mechanism-py-streaming-cold-s0 | diagnostic | completed | False | 44.301 | 6 / 5 | 4 / 1 | /var/tmp/pyrua-mechanism-python-SimBench-20261126/mechanism-py-streaming-cold-s0 |
| mechanism-py-streaming-warm-s0 | diagnostic | planner_error | False | 16.742 | 0 / 0 | 1 / 0 | /var/tmp/pyrua-mechanism-python-SimBench-20261126/mechanism-py-streaming-warm-s0 |
| t2-mechanism-evolutionpair-full-cold-reg-ts-s1 | diagnostic | completed | False | 62.006 | 10 / 5 | 6 / 1 | /var/tmp/pyrua-T2Mechanism-EvolutionPair-fM1lz3Ry/t2-mechanism-evolutionpair-full-cold-reg-ts-s1 |
| t2-mechanism-evolutionpair-full-warm-reg-ts-s1 | diagnostic | completed | False | 39.231 | 11 / 5 | 7 / 1 | /var/tmp/pyrua-T2Mechanism-EvolutionPair-fM1lz3Ry/t2-mechanism-evolutionpair-full-warm-reg-ts-s1 |
| t2-mechanism-evolutionpair-streaming-cold-reg-ts-s1 | diagnostic | completed | False | 32.765 | 3 / 0 | 3 / 0 | /var/tmp/pyrua-T2Mechanism-EvolutionPair-fM1lz3Ry/t2-mechanism-evolutionpair-streaming-cold-reg-ts-s1 |
| t2-mechanism-evolutionpair-streaming-warm-reg-ts-s1 | diagnostic | completed | False | 26.050 | 3 / 0 | 3 / 0 | /var/tmp/pyrua-T2Mechanism-EvolutionPair-fM1lz3Ry/t2-mechanism-evolutionpair-streaming-warm-reg-ts-s1 |
| diagnostic-admission-current-poststate-reg-ts-s1 | diagnostic | completed | False | 13.142 | 1 / 0 | None / None | /var/tmp/pyrua-harness2-AdmissionPair-diagnostic-VTFNgu/diagnostic-admission-current-poststate-reg-ts-s1 |

Full sanitized per-episode metrics, role accounting, versioned reuse IDs, error categories, and artifact SHA-256 values are in `metrics.json`. Complete raw traces remain in the private evidence directories above.
