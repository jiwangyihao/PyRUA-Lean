# dsh-ptc-system1

Model-agnostic **System 1** execution-time monitor and early-stop guard for official DSH `0.2.2-rc.1` PTC (`run_code`) execution.

## Design

- **Zero domain coupling**: `dsh-ptc-system1` hardcodes no robot primitives and adds zero model-visible tools.
- **Declarative primitive registration**: Domain plugins (such as `dsh-pyrualean`) declare which PTC sub-calls should be monitored via `ctx.ptcSystem1.registerMonitoredActions(owner, specs)`, with optional `match(args)` filters and `captureObservation(...)` hooks.
- **Model selection**: the default `chat` evaluator uses the DSH LLM service with no tools. Set `DSH_PTC_SYSTEM1_BACKEND=openai-decisions` to use the gateway's `PYRUALEAN_DECISIONS_URL` with its **local** bearer (`PYRUALEAN_MODEL_API_KEY`), or install a custom evaluator with `setEvaluator`. Do not pass a Platform key to the host. The prewriter remains a separate, tool-free chat call.
- **Non-blocking step evaluation + immediate early stop**:
  - Hooks `tools/execute` on `run_code` to fuse a run-local `AbortController` into `exec.signal`.
  - Hooks `tools/post-execute` on nested calls (`exec.parent !== undefined`) matching declared primitives to dispatch System 1 asynchronously.
  - On `stop: true` (or fail-closed error, recorded with `actualJudgment: false`), synchronously blocks further sub-calls in `tools/pre-execute`, hard-aborts the running PTC program, drains all started System 1 evaluations, and appends `[System 1 Monitor]` evidence (plus latest observation images when captured) to `run_code` feedback.

## Observation and continuation admission

`DSH_PTC_SYSTEM1_OBSERVATION=vision` enables private, PID/token-authenticated action snapshots on PTC hosts. Images are named, ordered, bounded, and tied to a completed action rather than whichever camera frame is latest. `text` mode retrieves state without reading cameras. Configure cameras, resolution, format, quality and capture timeout under `observation`; missing evidence yields a diagnostic and follows `failClosed`, never a fabricated image. Snapshots do not consume a robot action, drain `show()`, or appear as nested PTC images. Normal program-end feedback and stop feedback coexist.

`DSH_PTC_SYSTEM1_ADMISSION=1` also enables read-only prewriting during eligible programs. The prewriter returns source and its assumptions, not an executable tool call. Only after normal program end, using actual post-state and images, can a separate positive verdict enqueue the candidate through the same serial executor. Stop, finish, failure, terminal state, stale identity, budget expiry or cancellation discards outstanding work. The default is one chained candidate. A physical effect already accepted by a backend cannot be rolled back; the host waits for the program-end drain. Disabling admission preserves the single-program schedule.

The prewriter snapshots the complete visible main-session prefix **at submission**, including the runtime contract, prior calls/results and available images. It uses the same bounded public projection as the judge: no private reasoning, restored offloaded images, invented results, or silently excerpted safety constraints. An oversized prefix declines through the normal audit-only fallback. `contextMaxBytes`/`contextMaxImages`/`contextMaxPixels` bound that prefix; `admission.maxContextChars` bounds the submitted program and any additional host-only contract (a contract already in the prefix is not duplicated). Candidates must be self-contained and separate observed facts from unverified preconditions and in-code guards; missing evidence is never proof of safety. The fresh post-state admission decision remains independent. `prewriteTimeoutMs` is the total authoring cap, while `candidateWaitMs` caps additional waiting after normal program completion; both remain bounded by the episode clock.

Auxiliary records retain attribution, latency and reported provider usage. Missing usage or an unknown price is not zero. Accepted candidates are host-originated continuations with explicit records and normal program accounting, never fabricated assistant messages. The built-in evaluator and prewriter cannot call tools, access the workspace or publish pending functions.

The judge receives the committed visible conversation, including images and the current program. An unanswered tool call is labeled as in-progress evidence, not given a fabricated tool result. The last `recentJudgmentsWindow` judgments (default 3) and their named views are appended before the current observation, subject to the configured context and image limits. Private reasoning is not part of this projection. Inference records contain context counts and a prefix digest, model decisions, latency and available usage; they do not copy raw images or conversation text.

With PyRUA, observation-only and finish programs do not start prewriting. A known no-VLA host marks the desynchronization flag as inapplicable; missing configuration never suppresses a fault. A candidate must pass the real admission decision and a fresh host clock, surface and execution-budget check before dispatch. `counts.admitted_speculative_executions` counts actual host-confirmed executions, not candidate authoring or main model generations. Routine skips stay in the audit trail, not the agent inbox.
