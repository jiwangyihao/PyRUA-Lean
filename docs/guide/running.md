# Running Episodes

On this fork's `next` branch, `pyrualean play` supervises one Python Robot
Runtime and one official DeepSeek Harness client. The official AgentLoop
owns model requests; its native PTC executor runs TypeScript programs in
the official Node runtime. Python owns the robot, not a second planner loop.

Install the robot stack and the
[native Harness package](native-package.md), then configure
an available provider/model route through the official Harness interface.

```bash
pyrualean play --robot libero --suite libero_spatial_swap --task 7 --seed 2 --provider deepseek-official --model deepseek-v4-flash --out runs/demo -- --cuda-device 0
pyrualean summarize runs/demo
```

This route is an example, not the paper's planner configuration or a verified
benchmark result. `--robot`, `--task`, `--provider`, `--model` and a fresh
`--out` directory are required. Pass `--seed` explicitly; its default is `0`.
Robot-specific startup arguments go after `--`. See the
[CLI reference](cli.md) for the complete common interface.

## Programs and robot state

Only `run_code` is directly model-callable. The generated program SDK exposes
three robot bindings: `robot_call`, `robot_get` and `finish`, namespaced by the
official MCP bridge. Use the generated declarations rather than inventing
bindings or calling robot tools directly from the model.

The initial integration uses the Node runtime's per-call async function
bodies. JavaScript variables do not persist between programs. The Python
Robot instance and simulator remain alive across calls for the episode.
There is no Python-cell mode or alternate executor selector.

Ordinary calls preserve complete structured values. Intermediate values stay
inside the program unless it prints or returns them. Initial observations
are registered as image attachments. A successful explicit `show` supplies
image content through the official PTC projection; ordinary array results
are not silently converted to images.

## Budgets and terminal state

| Limit | Scope |
|---|---|
| `--max-turns` | Model-generation allowance; default `40`. Program and nested robot-call counts are recorded separately. |
| `--budget-s` | Policy time, including model and robot work; default `7200` seconds. A fixed deadline starts at robot readiness. |
| `--startup-timeout-s` | Wait for robot readiness; default `900` seconds. |
| `--shutdown-timeout-s` | Cleanup grace; default `600` seconds, not extra policy time. |

An invalid `finish` remains recoverable. A valid terminal response closes
later robot-call and model-step admission, including when the enclosing
program subsequently fails. Preserve the native SDK's blocked/error reason;
do not reinterpret it as ordinary completion.

The model's declared outcome and the benchmark verdict are different fields.
Only the robot backend determines `environment_success` in the final robot
record. Missing verdicts stay unknown rather than becoming failures.

## VLA and ownership

`--primitives no-vla` is the default. It excludes VLA methods and their
operating guidance while preserving required perception. It is not the
same as simulator-only startup. Select `--primitives full` deliberately
when the corresponding model weights and services are available.

Supported backend options, including shared model-server endpoints, belong
after `--`. Their availability depends on the selected host. Externally
supplied services remain caller-owned; episode cleanup must not stop them.

## Outputs and cancellation

The run separates robot evidence, native Harness evidence and supervision:
`robot/result.json`, `harness/harness-result.json` and `supervision.json`.
The root aggregate is published only after both component records are read
and bound to the same episode. Keep original SDK events, usage provenance
and cleanup uncertainty alongside the benchmark verdict.

Signals and deadlines close admission and drain owned work before teardown.
Forced process termination is recorded as unconfirmed cleanup. A settled
SDK lifecycle does not prove an MCP transport closure that the published
API cannot observe. See the package guide for the exact security and
observability boundaries; tool filtering is not filesystem or network
isolation.

## Offline policy utilities

`card`, `prompt` and `run` remain offline Robot-library utilities. They do
not restore the removed `--arm`/`--runtime` choices, and `generate` is not
part of the native online entry point. Use `run` with an existing Python
policy file and inspect its own command help for backend options.

Deterministic integration fixtures exercise the official executor and real
MCP transport without proving real model quality or simulator success.
Keep those results separate from any subsequent real robot-stack run.
