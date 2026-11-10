# Native PTC PyRUA-Lean bundle

This package targets the published **DSH 0.2.2-rc.1**, **Cordis 4.1.0**,
**Schemastery 3.19.0**, and **Node >=24.9.0**. Runtime entry points are compiled
JavaScript under `lib/`; nothing imports the official checkout or `src/` from a
published dependency. Shared host services are exact peer/dev dependencies.
The SDK client is the official same-version launcher dependency.
This fork is Apache-2.0 licensed. The packed package includes copies of the
repository's `LICENSE` and `NOTICE`; official DSH dependencies retain their
own licenses.

## Composition and ownership

`cordis.patch.yml` overlays the official **sdk-minimal** profile. It disables
the native executor, filesystem tools, working-directory tool, persistent shell
tools, optional MCP resource tools, and general model-request retries. It retains the
standard AgentLoop, model/session/attachment services, filesystem, subprocess,
working-directory and sandbox services, and installs the official Node PTC
runtime and PTC executor. The Agent-scoped executor also pins serial programs
and serial subcalls. There is no fallback executor and no private model loop.
Published PTC configuration exposes `maxParallelSubCalls`, not the unpublished
checkout's `maxSubCallsPerMinute`. Episode model generations are bounded by
the Agent admission policy; program/subcall counts remain separate evidence.

The episode hook re-issues failed requests only for `RATE_LIMIT`, `TRANSPORT`,
`TIMEOUT` or `SERVER`, and only when that attempt produced no model output.
A `finish` chunk and usage whose token counts are all zero are not output;
every other chunk is. The episode hook never re-issues other failure codes or
failures after output. The general `llm-retry` plugin remains disabled.

`RATE_LIMIT` is waited out without an attempt cap while the episode remains
open. Its base delay is `min(120 s, 5 s * 2**min(n - 1, 5))`, multiplied by
`0.5 + random()` for jitter: 5, 10, 20, 40, 80, 120, 120 seconds before jitter.
`TRANSPORT`, `TIMEOUT` and `SERVER` share a separate allowance of at most ten
re-issues per model request, waiting `min(60 s, 2 s * n)` for the nth such
failure: 2, 4, ..., 20 seconds. The eleventh transient failure is not re-issued.
The two per-request backoff counts stay independent and reset at each admitted
step; cumulative policy counters do not reset.

All waits are bounded by the remaining episode time and stop on cancellation
or a closed admission gate. These no-output failures do not consume the
40-generation allowance, while `provider_attempts` still counts every started
attempt. `policy-state.json` records `counts.rate_limited_attempts`,
`counts.rate_limit_wait_ms`, `counts.transient_failed_attempts` and
`counts.transient_wait_ms`. Failure counters include eligible attempts that
were not re-issued; wait counters sum the scheduled integer-millisecond delays.

The SDK's existing image-offload handler remains enabled. An output-free
`IMAGE_OFFLOAD_REQUIRED` rejection with a positive safe-integer `offloadImages`
is local request preparation, not a provider generation. Each such attempt
increments `counts.image_offload_attempts` once and does not consume the
40-generation allowance; `provider_attempts` still includes it. Any output or
nonzero token usage prevents this exemption. This does not add provider retries,
raise the generation limit, extend the deadline, or replay robot programs.

Only `run_code` is model-callable. MCP contributes exactly
`mcp__pyrualean__robot_call`, `mcp__pyrualean__robot_get`, and
`mcp__pyrualean__finish` to the **official generated program SDK**. Their JSON
schemas and descriptions must match the authenticated service's complete
manifest before model admission. Inherited capabilities are masked, unexpected
Agent-local tools fail admission, and subsequent changes fail closed. The
manifest's `no-vla` method allowlist is enforced by the Python service, not by
handwritten per-primitive JavaScript bindings.

The MCP client is mounted on the episode Agent context, not the global host.
It fails on initial discovery errors and never reconnects automatically.
The published bridge accepts literal headers, not credential-template options.
Immediately before construction, the plugin resolves the reference through
the official credential service into a validated in-memory Authorization
header. That header is not written to a patch, readiness document, model
context, program environment or result. The Python service must publish
no repeated task prompt as MCP server instructions. Initial PNGs are checksum
validated and submitted as SDK encoded-image blocks: official attachment
admission checks the actual bytes and model's image capability. MCP images and
complete structured values use the official bridge/projection unchanged.

The published bridge does **not** provide general credential redaction. Its
HTTP errors can contain response-body text, which startup logging preserves.
This integration accepts only the owned service's private loopback readiness
document; that service returns constant `Unauthorized` auth failures and does
not reflect Authorization. Malformed/non-ASCII credential bytes are rejected
with generic errors before SDK header construction. An arbitrary endpoint
that echoes Authorization in an error body is outside this supported boundary
and could leak through the dependency's error/log paths.

A valid terminal response latches both nested-call and pre-step admission. An
invalid `finish` with nonterminal episode metadata is recoverable. A program
suffix throwing after a valid finish cannot reopen the episode. DSH can report
`blocked` here: the MCP bridge does not provide `concludeTurn()` to discovered
tools, and this package **does not relabel that result as `completed`**.
`finish(status, summary)` is the model's declaration, never benchmark scoring.

## Security boundary

The explicit official sandbox policy is **read-only**, not sdk-minimal's
`danger-full-access` default. Startup accepts reported `full` enforcement from
`bwrap` or `landlock-run`, or `partial` only from `landlock-run`, **only after a
functional probe under that confinement passes**. The workspace sentinel must
remain readable with exact content, and file creation (including in the OS temp
directory), append, truncate, rename, unlink, mkdir, symlink and hard-link
mutations must be denied. Other runners/labels or any failed probe fail closed
before credential resolution, MCP startup or model inference.

The ABI-4 Landlock fallback does not mediate device ioctl or metadata changes
such as chmod/utime; content and namespace mutations are kernel-denied. The
probe observes chmod without requiring its denial, and never relabels
`partial` as `full`. The `sandbox` record in `policy-state.json` is `null` until
verification, then records the actual enforcement, runner, workspace visibility,
content-mutation denials and observed metadata-mutation denial.

The Node runtime additionally clears the program's inherited environment.
Control files, SDK home, credentials and backend output are kept outside a
fresh, otherwise empty policy workspace. There are no model-facing filesystem
or shell capabilities.

**These are not claims of filesystem-read or network isolation.** The stock
read-only sandbox restricts writes, not host reads or networking. Backend
selection also affects process visibility (for example, Landlock is not a PID
namespace). Node programs are ordinary JavaScript with ordinary Node APIs.
Tool filtering and an empty workspace do not make the host safe for hostile
code, hide all existing files, or prevent a malicious policy from seeking
other local services. Run in a dedicated disposable account/container with
only the episode's necessary files and independently enforced network/process
restrictions when those confidentiality boundaries are required. Do not use
this profile to run untrusted policies on a credential-rich workstation.
Operator `--patch` files are trusted host code, not sandboxed policy input.

## Build and focused checks

From this package directory, with Node >=24.9 and a package manager available:

```sh
pnpm install
pnpm run build
pnpm test
npm pack --ignore-scripts
```

The parent integrator runs these after all implementation work lands. The
authoring worker does not run installation, builds, tests or formatting.
`npm pack` normally runs `prepack` (build); `--ignore-scripts` above avoids a
second build after the explicit one. The tarball includes compiled `lib`,
metadata, the bundle patch, this guide, `LICENSE`, and `NOTICE`. The pinned
DSH development dependency supplies the local `dsh` command used below.
Do not publish the package to npm.

`tests/*.test.mjs` use local, deterministic **policy fixtures**, not a model,
simulator, MCP server or copied executor. They cover image wire data, canonical
manifests/discovery, complete structured arrays, direct-tool rejection,
failed-finish recovery, backend terminal metadata, failed program suffixes,
generation limits and lifecycle utilities. They are not evidence of a real
robot episode.

## Installed-host loading smoke

Use a **new** DSH home; never reset a populated user profile. Both Node
>=24.9 and `pnpm` must be on `PATH`: the official plugin manager invokes
`pnpm` as a subprocess, even when the parent invoked its package manager
by an absolute path.

From this package directory after building and packing:

```sh
export PACKAGE_ROOT="$PWD"
export DSH_HOME="$(mktemp -d)"
"$PACKAGE_ROOT/node_modules/.bin/dsh" --profile pyrualean-loading --from-default-profile sdk-minimal --dump-config
"$PACKAGE_ROOT/node_modules/.bin/dsh" plugin --profile pyrualean-loading add "$PACKAGE_ROOT/dsh-pyrualean-0.1.0-next.3.tgz"
```

If pnpm reports blocked dependency build scripts, inspect the named scripts
and make an explicit decision in this disposable profile. The exercised
Linux installation needed the subprocess helper, Koffi and node-pty scripts;
it did not need the Google provider or protobuf installation scripts:

```sh
cd "$DSH_HOME/profiles/pyrualean-loading"
pnpm approve-builds @deepseek-ai/dsh-subprocess-local koffi node-pty '!@google/genai' '!protobufjs'
cd "$PACKAGE_ROOT"
"$PACKAGE_ROOT/node_modules/.bin/dsh" plugin --profile pyrualean-loading add "$PACKAGE_ROOT/dsh-pyrualean-0.1.0-next.3.tgz"
```

This is a scoped decision for the inspected versions, not blanket approval
for arbitrary dependency scripts or another platform.

Adding the dependency does not by itself select its bundle. In
`$DSH_HOME/profiles/pyrualean-loading/package.json`, preserve the dependency
and other metadata, and set only `dsh.profile.bundles` to this ordered array:

```json
[
  "@deepseek-ai/dsh-sdk-minimal",
  "dsh-pyrualean"
]
```

Then inspect the effective composition and schema:

```sh
"$PACKAGE_ROOT/node_modules/.bin/dsh" --profile pyrualean-loading --dump-config
"$PACKAGE_ROOT/node_modules/.bin/dsh" --profile pyrualean-loading --dump-config-schema
```

Require `x-cordis.complete` to be true with no unresolved-plugin diagnostics,
and require schema entries for `pyrualean-episode`, `ptc-runtime` and
`tool-executor-ptc`. The episode entry must resolve to the **installed**
package's compiled `lib/index.js`. A successful schema dump containing only
the base SDK entries does not prove that this plugin loaded.

Inspect the effective configuration for disabled native/shell/filesystem/
resource tools, explicit read-only sandbox policy, and the official PTC/Node
rows. This proves loading and composition only, not MCP execution, runtime
admission, sandbox enforcement, or benchmark success.

### Host peers required by the installed launcher

The generated profile uses `autoInstallPeers: false`. A schema dump can
succeed while a standalone installed launcher still lacks its SDK client's
runtime peers. Keep shared services host-provided; do not work around this
with private imports or copies inside this plugin.

The exercised DSH `0.2.2-rc.1` profile used the following explicit peer
provisioning. Run it inside the disposable profile created above:

```sh
cd "$DSH_HOME/profiles/pyrualean-loading"
pnpm add @deepseek-ai/cordis@4.1.0 @deepseek-ai/cordis-plugin-group@1.1.0 @deepseek-ai/dsh-sdk-protocol@0.2.2-rc.1 @deepseek-ai/dsh-llm@0.2.2-rc.1 @deepseek-ai/dsh-session@0.2.2-rc.1 @deepseek-ai/dsh-attachment@0.2.2-rc.1 @deepseek-ai/dsh-scope@0.2.2-rc.1 @deepseek-ai/dsh-session-persistence@0.2.2-rc.1 @deepseek-ai/dsh-fs@0.2.2-rc.1 @deepseek-ai/dsh-sandbox@0.2.2-rc.1 @deepseek-ai/dsh-shell@0.2.2-rc.1 @deepseek-ai/dsh-ptc-runtime@0.2.2-rc.1 @deepseek-ai/dsh-bash-local@0.2.2-rc.1 @deepseek-ai/dsh-anonymous-user-id@0.2.2-rc.1 @deepseek-ai/dsh-compaction@0.2.2-rc.1 @deepseek-ai/dsh-deepseek-account@0.2.2-rc.1 @deepseek-ai/dsh-llm-deepseek@0.2.2-rc.1 @deepseek-ai/dsh-session-query@0.2.2-rc.1 @deepseek-ai/dsh-session-telemetry@0.2.2-rc.1 @deepseek-ai/dsh-session-title-llm@0.2.2-rc.1 @deepseek-ai/dsh-spill@0.2.2-rc.1 @deepseek-ai/dsh-workflow@0.2.2-rc.1 @deepseek-ai/dsh-jobs@0.2.2-rc.1 @deepseek-ai/dsh-util-workspace-path@0.2.2-rc.1
cd "$PACKAGE_ROOT"
```

This list records the working published dependency closure, not a claim
that every optional provider or product feature was exercised. During setup,
pnpm also reported an upstream OpenTelemetry API peer-version warning; it
was not hidden or resolved by changing the product's DSH pin.

Run the integration smoke using the installed entry point under
`$DSH_HOME/profiles/pyrualean-loading/node_modules/dsh-pyrualean/lib/launch.js`,
not only the development checkout's `lib/launch.js`. Preserve fresh episode
identities and keep fixture evidence separate from real simulator runs.

## Launch client and parent boundary

The parent's Python supervisor starts a fresh real service, waits for its
private readiness file, keeps the token in the named environment variable,
and calls this installed package's binary or `lib/launch.js`:

```sh
node lib/launch.js --ready-file /episode/control/ready.json --provider deepseek-official --model deepseek-v4-flash --out /episode/harness/harness-result.json
```

`pyrualean-dsh` is the equivalent installed bin. The selected route must support
images if the service publishes initial observations or explicit image calls.
Optional flags are `--reasoning EFFORT`, `--home DIRECTORY`, and repeatable
`--patch FILE`; patches are ordered and the product safety overlay is applied
last. There are no execution-mode selectors. Custom provider patches must use
the official provider adapter interface.

`--out FILE` is **required** and names the explicit host-result JSON file,
not a directory or the Python benchmark result. The client writes:

- The requested result file (the parent uses `harness/harness-result.json`):
  `pyrualean-dsh-result-v1`, matching `episode_id`, requested route, unchanged
  `run_result` (including every raw Session event,
  SDK terminal reason, notification and provider usage field), partial
  notifications on transport failure, policy record, cancellation and cleanup
  evidence, and the client exit code. No aggregate usage estimate replaces
  provider provenance.
- Adjacent `policy-state.json`: admission/terminal evidence, manifest digest, startup
  proof, admitted-generation/provider-attempt/program-result/subcall-result counts,
  rate-limit/transient-failure attempt and scheduled-wait counts, declared embodied
  outcome and public MCP Fiber-disposal observations. Actual MCP transport closure
  is explicitly unobservable.
- Adjacent `dsh-home/`: default official SDK home, unless `--home` is explicit.
- An adjacent private `workspace-*` directory, separate from all control,
  backend and credential files. It is removed only after owned-host closure;
  unconfirmed host shutdown retains it and records its location.

There is no default host-result path derived from the service's `out_dir`.
`robot/result.json` belongs exclusively to Python and is never written here.
Existing output files and a repeated readiness document are refused. An
owner-private `ready.json.dsh-claim` is deliberately retained even after a
failed launch: start a **new service/episode**, rather than replay uncertain
robot effects. The SDK session ID is fresh; no resume/reset API is invoked.

Exit 1 indicates infrastructure/setup/native-error or an observed teardown failure;
124 indicates the fixed episode deadline, and 130 indicates signal
cancellation. Exit 0 means only that the host activity had no observed error;
it does not mean benchmark success or confirmed transport cleanup. SIGINT/SIGTERM and
deadline cancellation close and await the **entire owned Harness**, because
the SDK has no per-session cancel/close operation. Signal handlers do not exit
immediately: the client collects cleanup evidence and records the requested
host-result file before exiting. The parent must still stop and drain the
Python service and inspect its independent cleanup/result.

Published `0.2.2-rc.1` exposes no MCP status/closure handle and no
`startupTimeoutMs`/`closeTimeoutMs` configuration. Awaited strict plugin
activation plus manifest comparison establishes initial tool discovery;
the owned SDK's fixed episode deadline bounds startup and active work.
Teardown bounds and awaits the public `Fiber.dispose()` and `Fiber.await()`.
The result records that exact observation, not a transport acknowledgment:
`mcp_transport_closure` remains `unobservable`, and `cleanup.complete` remains
`null` when no failure was observed. A known failure makes it `false`, never
`true`. Only the parent can add independent Python-side drain evidence.

## Executor/MCP integration smoke versus real runs

After the installed-host loading smoke, exercise the same `lib/launch.js`
against a fresh authenticated Python **Streamable HTTP** robot service.
For deterministic integration verification, the parent owns the local
test-only provider fixture, implemented through the installed public
`LlmAdapter` API, and the real authenticated Python service with a fixture
Robot/backend. This must still use the installed official AgentLoop, PTC
executor, Node process and MCP bridge. No fake SDK wire peer or replacement
executor establishes this integration, and no fixture provider is mounted
by the production bundle.

Required integration assertions:

1. The first model request sees only `run_code` plus the generated three-tool
   program SDK and durable initial image attachments, not image base64 text.
2. Direct robot tool requests fail. Program calls receive complete arrays,
   dataclass/computed fields, explicit nonfinite/bytes encoding and explicit-
   show images. In no-VLA mode, excluded methods remain unavailable while
   required perception still works.
3. A failed finish can be followed by a robot call and valid finish. A valid
   finish then a thrown suffix/later nested call cannot trigger more backend
   actions or a later model request. Preserve DSH's actual blocked/error
   reason and inspect the separate declared outcome.
4. Deadline/signal cancellation reaps the owned host and records public Fiber
   disposal plus explicitly unobservable MCP transport closure. The parent
   verifies Python worker drain before final snapshots/teardown.
5. The robot secret does not appear in any prompt, SDK event, result, patch
   or program environment. This does not prove the broader OS confidentiality
   boundary described above.

Only a separate run against the **real provider and real simulator/backend**
can establish real model/simulator behavior or benchmark success. Record
fixture integration and real runs separately, including exactly which checks
were exercised; absent credentials/simulator prerequisites are not a pass.

### Owned-service credential and artifact checks

`tests/owned-service.integration.mjs` is intentionally outside the ordinary
unit-test glob. It starts no service, provider, model loop or simulator.
The parent supplies a live owned Python service for the pre-run cases and
the official executor/MCP fixture's actual output for the post-run cases.
Keep the service's named token environment variable in the verifier's
environment without printing it. Point these variables at that fresh episode:

```sh
export PYRUALEAN_SMOKE_READY_FILE="$EPISODE/control/ready.json"
export PYRUALEAN_SMOKE_RESULT_FILE="$EPISODE/harness/harness-result.json"
export PYRUALEAN_SMOKE_ARTIFACT_DIR="$EPISODE"
node --test --test-name-pattern='owned service|malformed token' tests/owned-service.integration.mjs
```

The pre-run cases send missing/wrong authorization to the real Python HTTP
endpoint, require the constant `Unauthorized` response, and reject a malformed
token containing the actual fixture secret without including that secret in
diagnostic serialization. Failure assertions do not print returned bodies.
These probes do not call a robot primitive or prove executor behavior.

Next the parent runs its official AgentLoop/PTC/MCP fixture and independently
drains Python. After its artifacts are flushed, run:

```sh
node --test --test-name-pattern='persisted artifacts|cleanup evidence' tests/owned-service.integration.mjs
```

The post-run cases scan generated regular files for the secret bytes and
check that unknown transport closure was not promoted to success or used
to rewrite the SDK ending. Dependency/external symlinks are not traversed.
If the explicit SDK home lies outside the episode root, repeat the artifact
case with `PYRUALEAN_SMOKE_ARTIFACT_DIR` set to that home. These are fixture
integration checks, not evidence of a real model or simulator result.

