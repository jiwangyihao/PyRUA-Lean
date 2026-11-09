# Agent Configuration

The `next` branch uses one online runtime: the official DeepSeek Harness
AgentLoop with its native PTC executor and Node runtime. Python owns the
persistent Robot Runtime and benchmark lifecycle, not a second model loop.
There are no Codex, Claude, native-tool or Python-cell runtime selectors.

## Version and installation boundary

The native package targets DSH `0.2.2-rc.1`, Node `>=24.9.0`,
Cordis `4.1.0` and scoped `@deepseek-ai/schemastery` `3.19.0`.
Install the Python `runtime` extra in the robot-stack environment and follow
the [package guide](native-package.md) for the compiled
Harness bundle, launcher and installed-host checks.

The package overlays the official `sdk-minimal` profile. It replaces the
native executor with official PTC/Node components and disables unrelated
model-facing filesystem, working-directory, shell and MCP resource tools.
The required host filesystem, subprocess, sandbox, attachment, session and
model services remain official implementations.

## Provider and model selection

`play` requires explicit `--provider` and `--model` values:

```bash
pyrualean play --robot libero --suite libero_spatial_swap --task 7 --seed 2 --provider deepseek-official --model deepseek-v4-flash --reasoning high --out runs/demo -- --cuda-device 0
```

This is an example route, not a reproduced paper configuration. Configure
credentials and any custom endpoint through the official Harness provider
interface. The stock DeepSeek provider uses `DEEPSEEK_API_KEY`.
The selected route must support image input when observations are supplied.
Reasoning effort must be appropriate for that route.

There is no PyRUA-specific `--base-url`, `--api-key-env` or `--openai-*`
transport configuration on the native entry point. Use repeatable `--patch`
options for supported official provider overlays, not a private model loop
or a replacement executor. Patches are trusted host code.

## Ownership and credentials

Each episode owns a fresh Harness lifecycle and Python Robot Runtime.
`--home` selects an explicit DeepSeek home; by default the supervisor uses
private state under the fresh run directory. Do not reset an existing user
profile or reuse a previous readiness document to replay uncertain actions.

The supervisor generates a Robot transport token in
`PYRUALEAN_ROBOT_TOKEN`. Readiness carries only the environment-variable
name. This credential is separate from provider credentials and must not
enter model input, program environment, persisted patches or results.

The published MCP client does not provide general response-body redaction.
This integration is restricted to the owned authenticated loopback Robot
service, whose authorization failures use a constant response. It does not
claim protection against an arbitrary service deliberately echoing a
credential in an error response.

## Execution and security limits

Only `run_code` is directly callable by the model. Robot methods are reached
through the official generated program SDK and MCP bridge. Both Python
admission and Harness policy enforce terminal state; failed `finish`
validation remains recoverable.

The bundle selects the official read-only sandbox policy rather than
silently inheriting `danger-full-access`. Tool visibility is not filesystem
read isolation, network isolation or a credential-confidentiality boundary.
Consult the package guide and the official sandbox backend's observed
enforcement before running untrusted policies on a credential-rich host.

Cancellation closes the whole owned Harness and separately drains Python
work. Public SDK disposal evidence must not be described as an unobservable
MCP transport-closure acknowledgement. Preserve cleanup uncertainty and
native blocked/error reasons.

## Verification scope

Component tests, package imports, base-profile initialization, installed
plugin loading and executor/MCP integration establish different boundaries.
Passing one does not establish the others. Deterministic provider/backend
fixtures are not evidence of real model quality or simulator success.
See [Running Episodes](running.md), [Output Files](outputs.md) and the
package guide for the corresponding records and verification procedure.
