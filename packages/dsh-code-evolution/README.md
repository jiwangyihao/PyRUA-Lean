# dsh-code-evolution

Layered on-disk evolving code repository and declarative composition plugin for official DSH `0.2.2-rc.1` PTC execution.

## Workflow

1. **Layered On-Disk Store (`LayeredCodeStore`)**: Organizes modules across ordered layers (default `primitives -> skills -> workflows`), enforces downward/same-layer imports only, statically rejects cycles and syntax errors, uses CAS digests + atomic fsync/rename + `.evolution-audit/` journals.
2. **Host Primitive Contract**: Host plugins (such as `dsh-pyrualean`) register their live execution primitives (`robo.*` / `tools.*`, language, and API declarations) via `ctx.codeEvolution.registerPrimitiveContract(...)`, so both the Main Agent and dispatched Implementer/Improver sub-agents write natural host primitive calls.
3. **Declarative Code Block Resolution**:
   - **Reuse**: Call an unambiguous catalog function by its bare function name directly (or declare an already-present function without `@improve`) — zero sub-agent overhead. Static repository imports can disambiguate names; TypeScript dynamic `import()` is not repository lookup.
   - **Improve**: Annotate an inline `@improve` directive with an explicit `generalize` or `parameterize` direction, target signature and guidance — dispatches an Improver sub-agent, validates syntax/DAG/CAS, and persists the refactored function to disk.
   - **Implement**: declare a missing Python stub or TypeScript `declare function` inside `code`; use `async def` / `declare async function` for an async helper. As soon as a declaration is complete, an isolated fork can begin while the main model continues writing composition calls. Reusing an existing function needs no implementer.
4. The official PTC pipeline admits the call before the repository can change. `reg-ts` and `reg-py-json` run the dependency closure from validated module bytes, inside the ordinary worker/process; robot bindings are not replaced.

Prefer declarations when a multi-step task has two or more reusable subprocedures; reuse a matching catalog function directly or parameterize it instead of duplicating it. Do not invoke `@improve` mid-episode on physical slips, missed grasps, or simple parameter adjustments—retry with adjusted call arguments or direct inline recovery and keep `@module` skills focused on genuinely reusable multi-phase procedures.

The main-agent base system prompt stays frozen for prefix KV-cache stability; catalog updates are appended as tail `developer` messages (`source.kind = 'code-evolution'`, `form = 'catalog'`) listing ordered layers, signatures, and short purposes. `maxCatalogPromptChars` bounds the entire automatic catalog excerpt (default 4000; environment `DSH_CODE_EVOLUTION_MAX_CATALOG_PROMPT_CHARS`; zero disables injection, not on-demand repository tools). This is prompt text only: the baseline `run_code` tool name, description, parameters and required fields remain unchanged, with no injected `declare`, `improve`, `oneOf` or alternate schema mode. Existing programmatic structured parser/resolver inputs and the complete on-demand catalog remain supported, but structured inputs are not advertised as model tool fields.

## Streaming and publication

Split JSON strings, Unicode escapes and inline declarations/directives are consumed from DSH `agent/assistant-stream`. Forks inherit committed history; their assignments supplement it only with visible current-turn text and the public signatures/docstrings or improvement guidance already discovered in the current call. They can submit structured source, not execute robot or filesystem tools. `# === COMPOSITION ===` or `// === COMPOSITION ===` can close the declaration section early. Calls without stream events use the same resolver.

**Public intent, not private reasoning:** state a brief public plan in 1–3 visible lines and supply 1–3 precise docstring/JSDoc lines per helper (input frames/units/tolerances where relevant, return structure and failure behavior). With no visible text, streaming forks use those public declarations and improvement guidance; private `reasoning-delta` payloads are never accessed, buffered, summarized, forwarded to children, audited or copied into code. `maxPublicIntentChars` bounds this supplemental intent, including labels (default 2000; environment `DSH_CODE_EVOLUTION_MAX_PUBLIC_INTENT_CHARS`; zero disables the supplement). This does not truncate the helper's own callable contract or the inherited visible conversation.

Independent modules generate concurrently (default 8). Only a declared dependency or a write to the same module introduces a wait; a higher layer alone does not. Until admission, generated modules and repairs live in memory. A cancelled, retried, or mismatched attempt has no publication authority. Handoff checks committed call identity and arguments, verifies signatures and the dependency graph, and publishes a CAS-guarded journal transaction. Readers recover a committed transaction before exposing a new snapshot.

With the shipped Cordis patch, implementer and improver forks **inherit the parent's reasoning effort** (e.g., `high`) by default so compiler forks remain KV-cache isomorphic with the main agent (sharing the CFG Lark `submit_module_code` tool definition and frozen prefix). Set `DSH_CODE_EVOLUTION_IMPLEMENTER_REASONING` only when explicitly running an A/B override without changing the main model's effort.

At block completion, an exact argument match remains the fast path. A fully decoded JSON document may differ only in insignificant JSON whitespace outside strings; both documents must be valid, have unique decoded member names in every object (including nested metadata), and match every other code unit (including program source, metadata and key order). This comparison never replays callbacks, replaces an incomplete stream, changes committed-call identity, or revives discarded work.

Declare true helper dependencies explicitly: put `# @depends primitives/base.base` (Python) or `// @depends primitives/base.base` (TypeScript) immediately before the dependent declaration or `@improve`, using actual function IDs from the catalog or current call. Programmatic `dependsOn` and concrete module imports also establish dependencies. Prose mentions in docstrings/specs/guidance, including instructions not to call a helper, never imply a dependency.

Set `DSH_CODE_EVOLUTION_STREAMING=0` for the full-call comparison, `DSH_CODE_EVOLUTION_MAX_CONCURRENT` for the child limit, and `DSH_CODE_EVOLUTION_STRICT_IMPROVE=1` to require directions and signatures. Syntax, CAS and contract failures give the repair attempt the specific error. Minimal language-specific authoring examples (implementations are supplied by compiler forks):

`@module` selects the destination for a declaration; it does **not** publish a handwritten function body. A Python declaration contains only its docstring and `...` (or `pass`), not an implementation. Ordinary inline definitions and local variables last for one `run_code` call; validated repository functions are supplied again when referenced in later calls. They are not `tools.<name>` robot bindings. TypeScript asyncness is an explicit contract: `declare function f(): Promise<T>` is not `declare async function f(): Promise<T>`. Match the async modifier in declarations, implementations and `@improve` targets; a Promise return annotation alone does not change it.

```python
# @module skills/offset_height
async def offset_height(z_m: float, clearance_m: float) -> float:
    """World-frame height and clearance in meters; return their sum.
    Reject non-finite inputs with ValueError.
    """
    ...
# === COMPOSITION ===
height_m = await offset_height(0.10, 0.05)
```

```typescript
// @module skills/offset_height
/** World-frame height and clearance in meters; return their sum.
 * Reject non-finite inputs with RangeError. */
declare async function offsetHeight(zM: number, clearanceM: number): Promise<number>;
// === COMPOSITION ===
const heightM = await offsetHeight(0.10, 0.05);
```

Once the helper appears in the catalog, a later call can reuse it without declarations or imports:

```python
height_m = await offset_height(0.20, 0.03)
```

```typescript
const heightM = await offsetHeight(0.20, 0.03);
```

On a later call, improve that existing function rather than creating a duplicate:

```python
# @improve skills/offset_height.offset_height [parameterize] -> async def offset_height(z_m: float, clearance_m: float = 0.05) -> float: Default clearance to 0.05 meters; keep validation and return semantics.
# === COMPOSITION ===
height_m = await offset_height(0.10)
```

```typescript
// @improve skills/offset_height.offsetHeight [parameterize] -> async function offsetHeight(zM: number, clearanceM?: number): Promise<number> -- Default clearance to 0.05 meters; keep validation and return semantics.
// === COMPOSITION ===
const heightM = await offsetHeight(0.10);
```

The bundle includes the fork services missing from `sdk-minimal`; set `DSH_CODE_EVOLUTION_EXTERNAL_FORK=1` if the profile already supplies them. PyRUA installs the scoped executor. Other custom hosts must construct their PTC executor with `service.executionScope(scope)` and select `service.wrapExecutor(inner, scope)`. `subagentProvider` and `subagentModel` can override the inherited model; an independent preset cannot be combined with an inherited fork. For comparisons, start each arm from an independent copy of the same repository snapshot.

Hosts using `createCodeEvolutionService()` directly must also call `service.attachScope(agent.ctx)` for each main-agent scope and dispose that attachment with the agent; the plugin's `apply()` lifecycle does this automatically. This installs fresh catalog assembly in both streaming and full-call modes without replacing tools or changing sandbox admission.

## Operator-triggered governance

`code-evolution-governance analyze --repo DIR --language python` is read-only. Analysis uses audit history and observed runtime invocations, not textual references or model scores, to flag candidates for review. Obtain a proposed refactor via `service.governance.propose({analysis,agent,signal})`. Applying requires the approved plan ID, a named actor and unchanged snapshot: `code-evolution-governance apply --repo DIR --language python --analysis analysis.json --plan plan.json --approve ID --actor NAME`. Governance uses the same compiler, layer/DAG, CAS and publication checks as ordinary submissions. It does not automatically prune functions.

Runtime metering observes **function bodies**, including recursive/internal calls, rather than exported-wrapper invocations. `entered` advances when a body starts; `completed` advances only on normal return/exhaustion after its original `finally` blocks. Python coroutine/generator construction alone does not enter a body. JavaScript async bodies start immediately, but rejected returned thenables do not complete. Synchronous functions that return a coroutine/Promise complete their own body; that is not completion of the returned asynchronous operation. Generator early close/throw is not a normal completion unless the original body suppresses it and returns normally. Instrumentation preserves docstrings/directives, return values and exception handling; it does not await otherwise unawaited work.

The one end-of-program marker is `__code_evolution_usage_<nonce>:{"version":2,"coverage":"complete","counts":{"skills/move.move":[2,1]}}`, where each tuple is `[entered,completed]`. It is removed from application-visible logs. Each snapshot is bounded to 1,000 function IDs of at most 256 characters; pending bodies, unsupported exported shapes, or capacity omissions yield `coverage:"partial"`. Only actually instrumented IDs receive zero counters. Missing, malformed, duplicate or truncated snapshots (including hard process termination) yield `coverage:"unknown"`, never fabricated zeros.

`.evolution-audit/usage-<sha256(runId)>.json` now writes `{"kind":"runtime-usage","version":2,"timestamp":"...","runId":"...","outcome":"failed","coverage":"complete","counts":{"skills/move.move":2},"completedCounts":{"skills/move.move":1}}`. `counts` always means body entries; `completedCounts` records normal completions independently of the enclosing PTC outcome, including failed/aborted programs. Unknown snapshots use `counts:{}` and `completedCounts:null`. Historical v1 entry-only records remain unchanged and readable; even v1 `outcome:"succeeded"` cannot establish successful function completions. Analysis exposes `recordedRuns`, `measuredRuns`, `completeRuns`, `partialRuns`, `unknownRuns`, `legacyRuns`, `completionMeasuredRuns`, `completionUnknownRuns`, and `completionCoverage` (`unknown`, `partial`, or `measured-runs-only`). Aggregated `completedCounts` is null if never measured and otherwise a measured lower bound when coverage is partial. Missing IDs are unknown, not zero; `unobservedFunctions` includes only IDs with an explicit measured zero. Journals do not identify source revisions: version-specific reuse attribution must separately prove unchanged module digests and no intervening mutation.
