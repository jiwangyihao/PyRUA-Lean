# dsh-code-evolution

Layered on-disk evolving code repository and declarative composition plugin for official DSH `0.2.2-rc.1` PTC execution.

## Workflow

1. **Layered On-Disk Store (`LayeredCodeStore`)**: Organizes modules across ordered layers (default `primitives -> skills -> workflows`), enforces downward/same-layer imports only, statically rejects cycles and syntax errors, uses CAS digests + atomic fsync/rename + `.evolution-audit/` journals.
2. **Host Primitive Contract**: Host plugins (such as `dsh-pyrualean`) register their live execution primitives (`robo.*` / `tools.*`, language, and API declarations) via `ctx.codeEvolution.registerPrimitiveContract(...)`, so both the Main Agent and dispatched Implementer/Improver sub-agents write natural host primitive calls.
3. **Declarative Code Block Resolution**:
   - **Reuse**: Call or import existing functions on disk directly (or declare an already-present function without `@improve`) — zero sub-agent overhead.
   - **Improve**: Annotate `# @improve skills/pick.grasp: <guidance>` (or pass structured `improve`) — dispatches an Improver sub-agent, validates syntax/DAG/CAS, and persists the refactored function to disk.
   - **Implement**: Declare a missing function stub (`def foo(...): """spec""" ...` / `declare function foo(...): ...` or structured `declare`) — dispatches Implementer sub-agents in layer order and persists new modules to disk.
4. **Seamless Runtime Injection**: Topologically binds resolved modules into `run_code` so evolved multi-layer functions execute inside sandboxed Python or TypeScript PTC runtimes against live host primitives (and are automatically monitored step-by-step if `dsh-ptc-system1` is also mounted).
