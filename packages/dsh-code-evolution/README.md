# dsh-code-evolution

Layered on-disk evolving code repository and declarative composition plugin for official DSH `0.2.2-rc.1` PTC execution.

## Workflow

1. **Layered On-Disk Store (`LayeredCodeStore`)**: Organizes modules across ordered layers (default `primitives -> skills -> workflows`), enforces downward/same-layer imports only, statically rejects cycles and syntax errors, uses CAS digests + atomic fsync/rename + `.evolution-audit/` journals.
2. **Host Primitive Contract**: Host plugins (such as `dsh-pyrualean`) register their live execution primitives (`robo.*` / `tools.*`, language, and API declarations) via `ctx.codeEvolution.registerPrimitiveContract(...)`, so both the Main Agent and dispatched Implementer/Improver sub-agents write natural host primitive calls.
3. **Declarative Code Block Resolution**:
   - **Reuse**: Call or import existing functions on disk directly (or declare an already-present function without `@improve`) — zero sub-agent overhead.
   - **Improve**: Annotate `# @improve skills/pick.grasp: <guidance>` (or pass structured `improve`) — dispatches an Improver sub-agent, validates syntax/DAG/CAS, and persists the refactored function to disk.
   - **Implement**: declare a missing Python stub or TypeScript `declare function`, or use structured `declare`. As soon as a declaration is complete, an isolated fork can begin. Reusing an existing function needs no implementer.
4. The official PTC pipeline admits the call before the repository can change. `reg-ts` and `reg-py-json` run the dependency closure from validated module bytes, inside the ordinary worker/process; robot bindings are not replaced.

## Streaming and publication

Split JSON strings, Unicode escapes, inline directives, and completed elements of `declare`/`improve` are consumed from DSH `agent/assistant-stream`. Forks inherit committed history; their assignments supplement it with visible current-turn text and already discovered declarations. They can submit structured source, not execute robot or filesystem tools. `# === COMPOSITION ===` or `// === COMPOSITION ===` can close the declaration section early. Calls without stream events use the same resolver.

Independent modules generate concurrently (default 8). Only a declared dependency or a write to the same module introduces a wait; a higher layer alone does not. Until admission, generated modules and repairs live in memory. A cancelled, retried, or mismatched attempt has no publication authority. Handoff checks committed call identity and arguments, verifies signatures and the dependency graph, and publishes a CAS-guarded journal transaction. Readers recover a committed transaction before exposing a new snapshot.

Set `DSH_CODE_EVOLUTION_STREAMING=0` for the full-call comparison, `DSH_CODE_EVOLUTION_MAX_CONCURRENT` for the child limit, and `DSH_CODE_EVOLUTION_STRICT_IMPROVE=1` to require directions and signatures. Syntax, CAS and contract failures give the repair attempt the specific error. Example:

```python
# @improve skills/approach.approach [parameterize] -> def approach(target, clearance=0.05): expose clearance as an optional argument
# === COMPOSITION ===
await approach(target, clearance=0.08)
```

The bundle includes the fork services missing from `sdk-minimal`; set `DSH_CODE_EVOLUTION_EXTERNAL_FORK=1` if the profile already supplies them. PyRUA installs the scoped executor. Other custom hosts must construct their PTC executor with `service.executionScope(scope)` and select `service.wrapExecutor(inner, scope)`. `subagentProvider` and `subagentModel` can override the inherited model; an independent preset cannot be combined with an inherited fork. For comparisons, start each arm from an independent copy of the same repository snapshot.

## Operator-triggered governance

`code-evolution-governance analyze --repo DIR --language python` is read-only. Analysis uses audit history and observed runtime invocations, not textual references or model scores, to flag candidates for review. Obtain a proposed refactor via `service.governance.propose({analysis,agent,signal})`. Applying requires the approved plan ID, a named actor and unchanged snapshot: `code-evolution-governance apply --repo DIR --language python --analysis analysis.json --plan plan.json --approve ID --actor NAME`. Governance uses the same compiler, layer/DAG, CAS and publication checks as ordinary submissions. It does not automatically prune functions.
