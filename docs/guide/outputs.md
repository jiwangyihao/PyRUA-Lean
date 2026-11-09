# Output Files

Native `play` requires a fresh run directory. Robot evidence, official
Harness evidence and process supervision have separate owners.

| Path | Contents and owner |
|---|---|
| `control/ready.json` | Python readiness: episode identity, authenticated loopback URL, credential environment-variable name, capability manifest/digest, task prompt, initial images and fixed deadline. It never contains the credential value. |
| `robot/result.json` | Python's final robot record, including the authoritative `environment_success`, task identity, terminal reason and cleanup errors. |
| `robot/surface-contract.json` | The robot capability manifest and its protocol/digest metadata. |
| `robot/tool-calls.jsonl` | Robot surface call evidence. |
| `robot/calls.jsonl` | Primitive ledger written by the Python runtime. |
| `harness/harness-result.json` | Native SDK result, events, available usage provenance, declared outcome and lifecycle evidence. It does not overwrite the robot verdict. |
| `harness/policy-state.json` | Plugin admission, generation/program/subcall and terminal-state evidence. |
| `supervision.json` | Parent process outcomes, errors, signals, forced termination and component-result paths. |
| `result.json` | Aggregate robot record with separate `harness_result` and `supervision` objects, published only after both component records can be read and bound to the ready episode identity. |
| `robot-service.log`, `harness.log` | Output of the two supervised processes. |

Backend-specific videos, state snapshots, task cards and images live under
the robot output directory when that host produces them. Their availability
depends on the selected robot stack. Official benchmark clients may also
keep their own records. Do not assume every backend writes `episode.mp4`.

Control files are not policy workspace files. The initial image bytes in
readiness are registered through the official attachment service rather
than inserted into the model prompt as base64 text.

## Reading outcomes

Keep these questions separate:

- Did the benchmark report success, failure, or no authoritative verdict?
- What did the model declare through `finish`?
- How did the official SDK end the turn?
- Did both owned processes exit, and was backend cleanup confirmed?

`environment_success: true` and `false` are benchmark outcomes. A missing
or null verdict is unknown. A crash, timeout or failed startup alone does
not justify inventing a false benchmark verdict. Conversely, a model's
successful `finish` does not justify inventing a true verdict.

Preserve native SDK blocked/error reasons, including failures after a valid
finish. Forced termination is recorded as unconfirmed cleanup. Public
SDK disposal evidence is not a substitute for an MCP transport-closure
acknowledgement that the published API does not expose.

The aggregate may be absent after startup or evidence-validation failure.
Inspect `supervision.json`, the component records and logs instead of
treating a missing aggregate as a failed robot task.

## Tables and usage

```bash
pyrualean summarize runs/demo runs/other
pyrualean summarize --json runs/demo runs/other
```

Pass episode directories, not an unrelated parent directory. Summary
statistics report unknown outcomes separately; the native success-rate
denominator contains known verdicts only. Retain the planned cohort size
and unresolved count when reporting an experiment.

Provider usage stays in the native Harness evidence with its provenance.
Do not infer missing token usage from program/subcall counts, or assume
the summary utility normalizes every provider-specific SDK event format.
Legacy offline policy utilities retain their own artifact layouts.

Deterministic fixture artifacts are integration evidence only. They are
not real-model or simulator benchmark results.
