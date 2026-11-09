# Command-Line Reference

This fork's `next` branch exposes one online execution path: the official
DeepSeek Harness AgentLoop, native PTC executor and Node runtime, connected to
the Python Robot Runtime. `play` has no `--runtime` or `--arm` selector.

## Commands

| Command | Purpose |
|---|---|
| `pyrualean play` | Supervise one native-PTC episode through the installed `pyrualean-dsh` client. |
| `pyrualean api` | Print the Python Robot library reference; this is not the generated TypeScript SDK. |
| `pyrualean prompt` | Render the retained offline Python policy prompt. |
| `pyrualean card` | Create a task card through the existing offline host utility. |
| `pyrualean run` | Execute an existing Python policy file through the offline host utility. |
| `pyrualean summarize` | Read episode results and report outcomes, including unknown verdicts separately. |
| `pyrualean compare` | Compare metric files using the existing evaluation utility. |

`generate` is not an online entry point on this branch. The offline utilities
do not select another Harness execution mode. Their options remain separate
from the native `play` interface; inspect each command's `--help`.

## Native `play`

Install the Python robot stack and the
[native Harness package](native-package.md) first.
The package targets DSH `0.2.2-rc.1` and Node `>=24.9.0`.
Configure the selected provider through the official Harness interface.

```bash
pyrualean play --robot libero --suite libero_spatial_swap --task 7 --seed 2 --provider deepseek-official --model deepseek-v4-flash --out runs/demo -- --cuda-device 0
```

The provider and model above illustrate route selection, not a benchmark
configuration or a promise of model availability. Model access, robot assets
and backend prerequisites must already be available.

| Option | Meaning and default |
|---|---|
| `--robot` | Required adapter name. There is no implicit robot selection for `play`. |
| `--task` | Required task identifier; interpreted by the selected robot host. |
| `--suite` | Optional suite, task configuration or split. |
| `--seed` | Scene seed; default `0`. Pass it explicitly for reproducible runs. |
| `--out` | Required fresh run directory. Existing directories are refused. |
| `--provider`, `--model` | Required official Harness provider route and model identifier. |
| `--reasoning` | Requested reasoning effort; default `high`. Must suit the chosen route. |
| `--primitives` | `no-vla` by default, or `full`. No-VLA filtering does not mean simulator-only startup or removal of required perception. |
| `--budget-s` | Positive finite policy budget; default `7200` seconds. The fixed deadline is established at robot readiness. |
| `--max-turns` | Positive model-generation allowance; default `40`, not a count of Python cells or robot subcalls. |
| `--python` | Robot interpreter; defaults to the interpreter running this CLI. It needs this package and the chosen robot stack. |
| `--launcher` | Installed host client executable; default `pyrualean-dsh`. |
| `--launcher-arg` | Repeatable prefix argument for that executable, for example a compiled client path when launching through Node. |
| `--home` | Explicit DeepSeek home; otherwise private state under the new run's control directory. |
| `--patch` | Repeatable official Harness configuration overlay. These are trusted host configuration, not policy input. |
| `--startup-timeout-s` | Readiness wait; default `900` seconds. |
| `--shutdown-timeout-s` | Separate cleanup grace; default `600` seconds. It does not extend policy time. |

Put robot-specific startup options after `--`. For example, `--cuda-device`,
`--rpent-root`, model-server endpoints and simulator step limits belong to the
selected host, not the common Harness parser. Backend arguments may not
override the supervisor-owned transport, identity or episode-budget options.

## Credentials, results and shutdown

The supervisor generates a per-episode Robot transport credential in
`PYRUALEAN_ROBOT_TOKEN`. The readiness file contains its environment-variable
name, not its value. Provider credentials are configured separately through
the official Harness provider. Legacy Codex, Claude and in-process OpenAI
runtime environment selectors do not select a `play` runtime on this branch.

The run keeps separate `robot/result.json`, `harness/harness-result.json` and
`supervision.json` records. An aggregate `result.json` is published only when
both component results can be read and bound to the same episode. Inspect
the native Harness outcome and cleanup evidence separately from the robot's
authoritative `environment_success`; a model's `finish` declaration is not
that verdict. Missing verdicts remain unknown.

Cancellation signals the owned processes and waits for cleanup. Forced
termination is recorded as unconfirmed cleanup, not graceful success.
Consult the package guide for the published SDK's transport-observability
and sandbox limitations. Offline fixture checks are not real simulator
success evidence.

## Focused development checks

```bash
pip install -e '.[dev]'
python -m pytest -q tests/test_robot_service.py tests/test_robot_service_hosts.py tests/test_native_play.py tests/test_evaluation.py
```

These checks exercise local component behavior. Installed-plugin loading and
official executor/MCP integration are separate checks described in the
package guide.
