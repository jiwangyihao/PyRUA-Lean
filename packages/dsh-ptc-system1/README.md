# dsh-ptc-system1

Model-agnostic **System 1** execution-time monitor and early-stop guard for official DSH `0.2.2-rc.1` PTC (`run_code`) execution.

## Design

- **Zero domain coupling**: `dsh-ptc-system1` hardcodes no robot primitives and adds zero model-visible tools.
- **Declarative primitive registration**: Domain plugins (such as `dsh-pyrualean`) declare which PTC sub-calls should be monitored via `ctx.ptcSystem1.registerMonitoredActions(owner, specs)`, with optional `match(args)` filters and `captureObservation(...)` hooks.
- **Model-agnostic System 1 backend**: Defaults to `SubagentForkSystem1Evaluator` (configurable `provider`, `model`, `reasoningEffort`, `agentPreset` — supports JEV or any fast System 1 model), or replace via `ctx.ptcSystem1.setEvaluator(...)`.
- **Non-blocking step evaluation + immediate early stop**:
  - Hooks `tools/execute` on `run_code` to fuse a run-local `AbortController` into `exec.signal`.
  - Hooks `tools/post-execute` on nested calls (`exec.parent !== undefined`) matching declared primitives to dispatch System 1 asynchronously.
  - On `stop: true` (or fail-closed error, recorded with `actualJudgment: false`), synchronously blocks further sub-calls in `tools/pre-execute`, hard-aborts the running PTC program, drains all started System 1 evaluations, and appends `[System 1 Monitor]` evidence (plus latest observation images when captured) to `run_code` feedback.
