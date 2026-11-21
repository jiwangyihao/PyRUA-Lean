# Unified PyRUA-Lean DSH bundle

Version `0.1.0-next.8` targets official DSH `0.2.2-rc.1`, Cordis `4.1.0`,
Schemastery `3.19.0`, and Node >=24.9.0. The package carries the repository's
Apache-2.0 LICENSE and NOTICE; DSH dependencies retain their own licenses.

## One host, two execution surfaces

The node-local robot host supplies the robot, relay, policy clock, workspace,
ready document and provider patch. This package starts the official
`sdk-minimal` host and adds episode policy, not a model loop or executor copy.

- `mode: ptc`: only `run_code` is model-callable. A scoped official PTC executor
  exposes exactly `tools.mcp__pyrualean__robot_call`, `robot_get`, and `finish`.
  By default the official Node runtime uses fresh TypeScript programs, serial
  subcalls, and its default 120000/600000 ms timeout limits.
- `mode: direct`: the official native executor calls only
  `mcp__pyrualean__python` and `mcp__pyrualean__finish`. The Python service owns
  its persistent cells, execution budget, and per-cell timeout.

Both modes retain official compaction-basic, image-offload, token-meter,
attachment-local defaults, and provider image limits. Parallel tool calls are
limited to one. The system persona is empty. Initial task text is unchanged.
Filesystem/shell/resource tools are masked; no alternate execution path exists.
`llm-retry` is disabled: only the relay retries provider requests. There are
no plugin request retries, rate-limit socket, or image-offload exemptions.

### PTC variants

`PYRUALEAN_DSH_PTC_VARIANT` selects the PTC variant, or `native` in direct mode.
Missing or `per-call` keeps next.5 execution and model-visible text unchanged. `persist` uses the
official Node `persistent-in-memory` REPL, owned by the episode's single Agent:
no top-level return, and declarations survive until Agent disposal. `adapter`
keeps fresh Node programs and injects `robot.call(method, args = [], kwargs = {})`,
`robot.get(property)`, `robot.finish(status, summary)` and `print(...values)`.
These call the executor's original guarded `tools` bindings: call/get unwrap
`structuredContent.value`; finish omits only the returned acknowledgement's
episode block. Errors, MCP evidence, budgets and finish semantics are unchanged.
Print and all five console methods use compact JSON for nonstrings.
Adapter revision `robot-adapter-v2` rejects malformed arguments inside the program
with `TypeError`, before any tool binding is invoked: method/property must be
non-empty strings, args an array, kwargs a plain object, and finish status/summary
strings. Positional method arguments belong inside args, for example
`robot.call('move_delta', [[dx, dy, dz], -1])`, not in the kwargs position.

`python-stdlib` and `python-libs` select the official experimental Python runtime
with fresh async-function bodies and top-level await/return. Both use
`maxWallMs=600000`, `cpuSeconds=3600`, `addressSpaceMb=16384`,
`maxLogBytes=maxValueBytes=16777216`, `graceMs=3000`; per-call timeout overrides
are unsupported. Interpreter paths are resolved from the installed plugin's
manifested deployment root, never the workspace or ready input. Both use
isolated CPython 3.10.21, with no user/system site packages. Stdlib has no
third-party distributions; libs adds numpy 1.26.4, Pillow 12.3.0,
opencv-python 4.11.0.86 (cv2 4.11.0), scipy 1.15.3 and
scikit-image 0.25.2 plus required dependencies. Full distributions are frozen
in deployment `python/provenance.json`.
The v6 publisher copies only RECORD-verified installed wheel members from B;
distribution names and source RECORD hashes are recorded individually in the receipt.

The final overlay enables exactly one runtime; unknown variants fail startup.
The variant-aware guard writes `ptc_runtime` into `policy-state.json` before
startup verification, and the launcher copies it into its `--out` result.
The report binds runtime version, language, execution mode, retention,
adapter revision and Python interpreter/packages.

### Interface v3 variants

`reg-ts`, `inj-ts`, `reg-ts-persist`, `reg-py-json` and `reg-py-numpy` require a
ready manifest with `interface` (`registered` or `injected`, data mode `json` or
`ndarray`, and one tool per robo method/property plus `finish`, each with its
Python signature and positional parameter names). The plugin does not load the
MCP client: it opens a private MCP connection to the same host endpoint and
registers each tool natively under its bare name, so no `mcp__` name reaches the
model. A method call forwards its named arguments as `robot_call` kwargs, a
property as `robot_get`, and `finish` unchanged; the program receives the bare
robot value (no MCP envelope or episode block), and a host error rejects as
`ToolCallError` with the host's message. Episode evidence is still validated
per response, counted, and recorded; a successful finish concludes the turn.

Each variant prepends one trusted line (revision `interface-v3-prelude-v1`):
TypeScript variants define global `print` and route console methods to compact
JSON; `inj-ts` also defines a frozen global `robo` that maps positional and
trailing-options arguments onto the registered tools, and its SDK section
declares `robo` instead of `tools`. Python variants use the `libs` interpreter
and wrap `tools`: numpy values in arguments become JSON (`reg-py-json`) or
tagged raw-byte arrays `{"__ndarray__", "dtype", "shape"}` (`reg-py-numpy`), whose
results decode back to writable `numpy.ndarray`; `reg-py-json` also prints
nonstrings as compact JSON. Feedback is compact, drops the Landlock advisory,
keeps only model-code stack frames, and subtracts the prelude line from line
numbers. The runtime report is `pyrualean-ptc-runtime-v2` with `interface`,
`data_mode` and `prelude_revision`.

`native` (direct mode) registers `python` and `finish` through the official
`createMcpToolDefinition` over the same private connection: MCP results, images
and finish semantics are unchanged, only the names lose their prefix. Its report
is `pyrualean-direct-interface-v1`.


## Ready v2 and launch

The private ready file uses `pyrualean-dsh-ready-v2` and includes:
`mode`, `episode_id`, loopback `mcp_url`, `surface_manifest`, `surface_digest`,
`prompt`, PNG `images`, `deadline_ms`, `absolute_deadline_ms`, loopback
`policy_clock_url` ending in `/v1/policy-clock`,
`capability_env: ATOMIC_RELAY_CAPABILITY`, `max_turns: 40`,
`max_executions: 40`, absolute `out_dir`, and absolute `workspace`.

The manifest uses `protocol: pyrualean-dsh-surface-v2`, matching `mode`,
exactly that mode's raw MCP tools with descriptions/input schemas,
`api_reference`, and `result_contract`. Its SHA256 is Python canonical JSON
(sorted Unicode scalar keys, compact separators, UTF-8 without ASCII escaping).
The shared host contract restricts manifest numbers to safe integers; float
literals are rejected to avoid Python/JavaScript numeric serialization drift.
Initial PNGs require canonical base64, PNG magic, and decoded-byte SHA256.

Only PTC has non-null `host_control_socket`
(`@pyrualean-host-control-EPISODE_ID`) and
`host_control_token_env: PYRUALEAN_HOST_CONTROL_TOKEN`. Direct uses null for both.
The MCP URL is unauthenticated; relay capability is used only for the provider
and policy clock. Host control has a separate token and PID-pinned claim.

```sh
node lib/launch.js --ready-file /episode/control/ready.json \
  --provider atomic-relay --model MODEL --reasoning high \
  --home /episode/control/dsh-home --out /episode/control/host-result.json \
  --patch /episode/control/provider.patch.yml
```

The launcher derives `PYRUALEAN_DSH_MODE` from readiness, passes
`ATOMIC_RELAY_CAPABILITY` and the PTC-only `PYRUALEAN_HOST_CONTROL_TOKEN`, and
uses `ready.workspace` for both host and session cwd. Ready/control files,
result, provider patch and SDK home must be outside that workspace (physical
path checks also prevent directory-symlink escapes). The robot host owns
workspace artifacts; this launcher never deletes them. A private retained
`.dsh-claim` prevents replay of an uncertain episode. Operator patches are
trusted code; the product overlay is last.

## Admission and timing

`agent/pre-step` counts 40 admitted steps, not provider stream starts.
Compaction and official image-offload reattempts are not extra steps.
The Python surfaces own the execution budget: direct cells report their cell
number; PTC `program_end` supplies `executions_used`. Finish-only PTC programs
are not executions. Robot terminal state is evidence, not an admission stop.
A successful finish calls the registry's `concludeTurn()` through the
`tools/execute` waterfall; re-normalization preserves that marker, and final
`tools/result` records finish and rejects later steps. Direct finish is
`{ok:true,status,summary}` (optional `environment_terminated`); only PTC also
requires matching terminal episode metadata. A declaration is not a verdict.
Direct results are decoded from text, without requiring `structuredContent`.
If a successful direct finish's long summary is prefix-truncated mid-JSON,
the acknowledged declaration is retained from its admitted call arguments.

Both plugin and launcher poll the Bearer-authenticated policy clock. Only
`atomic-rate-limit-clock-v1` evidence supplies `deadline_ms`,
`absolute_deadline_ms`, and `rate_limit_unresolved`. Read/parse failure falls
back to frozen readiness, never the last extended deadline. The initial
absolute cap is never increased. Expiry cancels admission and the Agent; the
launcher closes the entire owned SDK host. No pause is inferred locally.

Since `0.1.0-next.5`, after readiness validation and before any model request,
the plugin configures one process-global undici Agent. Both `headersTimeout`
and `bodyTimeout` are `Math.max(1, Math.min(2_147_483_647,
ready.absolute_deadline_ms - Date.now()))`, sampled once; repeated `apply()`
calls do not replace it. This removes Node's default 300-second response-header
and body-idle limits, which otherwise interrupt slow generation or a relay's
429 / Retry-After wait even while the policy clock still permits the episode.
The authenticated policy clock still controls cancellation and the absolute
deadline; the plugin does not add retries or infer rate-limit pauses.
`policy-state.json` records the configured timeouts and the previous dispatcher
timeouts under `transport`.
For undici Agents, the previous values are the constructor options or undici's
300000 ms defaults; unknown dispatcher implementations are recorded as `null`
rather than guessed. The dependency is pinned to `undici@8.11.2`, whose global
dispatcher setter also updates `Symbol.for('undici.globalDispatcher.1')` used
by Node's built-in `fetch`; the plugin does not replace `fetch`.

The frozen pnpm deployment has no direct `undici` symlink beside the installed
plugin, but its existing `.pnpm/node_modules/undici` hoist resolves the same
`undici@8.11.2` for the plugin's plain import. No dependency reinstall or
provider-specific `createRequire` fallback is needed in that layout.

## PTC feedback and images

`tools/execute` wraps each top-level `run_code` with `program_begin`, then
`program_end` in `finally`, including failure, timeout and cancellation. Each
control request is one authenticated JSON line, at most 4096 bytes, with a
5-second deadline. Program-end responses may be larger because they contain
PNG images. No cleanup operation reuses the cancelled tool signal.

`tools/post-execute` replaces only the outer result content with PyRUA-style
JSON: cell index, head/tail-trimmed stdout (8000), optional JSON value (4000),
optional exception (4000), elapsed seconds rounded to two decimals, image
names and image errors. It uses two-space JSON and a 20000-character prefix
cut followed by `\n[truncated]`. Unicode trimming counts characters, not UTF-16
units. The published executor has no raw-result event: failed-run captured
stdout is recovered from its `\nCaptured output:\n` section, and the appended
`File sandbox:` footer is removed from exception text. Literal copies of
these executor delimiters in user error/log text are inherently ambiguous.
Only `adapter` uses compact outer feedback and removes the exact informational
line `landlock-run: partial enforcement (older Landlock ABI)` from projected
stdout. Raw captured logs and sandbox evidence retain it; all other messages
and the existing 8000/4000/20000 truncation limits remain unchanged.

Program-end images are saved as one batch through official
`ctx.attachments.saveImages`; durable image blocks follow the feedback text.
Nested robot results must contain no image blocks. They therefore do not
activate PTC's deferred image user-message path. Direct images use the official
MCP bridge unchanged. `tools/ptc-dispatch-log` summarizes each nested text
block exceeding 65536 characters as SHA256, character count, and a 512-character
preview; program/model-visible values remain complete.

## Sandbox and security limits

Both modes require `workspace-write` rooted at `ready.workspace`, with no
additional writable roots. Startup performs a functional probe: workspace
read, create, append, rename and unlink must succeed; create and append in
the host control directory must be denied. Host-side checks independently
confirm inside mutation, unchanged outside sentinel, and preserved original
workspace entries. Probe files are removed. Only full bwrap/Landlock or
partial Landlock labels are accepted, without upgrading partial to full.
The v2 probe records workspace visibility/writability and control-write denial.

This is not read, network, or process isolation. Official workspace-write
may permit platform temporary areas; the probe deliberately tests the actual
control directory instead of claiming all outside paths are denied. Controls
must be placed outside any writable temporary grant. PTC programs retain
ordinary Node APIs but the official runtime clears inherited environment.
Direct Python execution remains host-owned. Use dedicated disposable
accounts/containers with independent confidentiality boundaries; never run
hostile policies on a credential-rich workstation.

## Results and local verification

`policy-state.json` records `pyrualean-dsh-policy-v2`, mode/episode/session,
stop_reason, finish, sandbox evidence, terminal evidence, and counts
`admitted_generations`, `executions`, `run_code_calls`, `robot_calls`.
The requested output is `pyrualean-dsh-result-v2`: status, finish_reason,
phase-tagged errors, policy snapshot, exit_code and retained SDK evidence.
Generation limit maps to call_budget; deadline to timeout; clock exhaustion
to rate_limit_unresolved; normal finish/tool-free turn to completed; SDK or
infrastructure errors to planner_error. Exit codes are 0, 1, 124 (timeout),
and 130 (signal). Python still owns the benchmark verdict and service drain.
Persisted rate-limit-unresolved evidence takes precedence over a concurrent
launcher's failed clock read and frozen-deadline cancellation. Explicit signal
cancellation retains exit 130.
Public Fiber disposal is recorded; actual MCP transport closure remains
unobservable, never invented as successful cleanup.

The final host result is atomically written in bounded chunks, with a hard
64 MiB document limit. Event payloads/arguments exceeding 1 MiB of compact
JSON UTF-8 are replaced in this final evidence projection by
`{omitted: true, sha256, bytes, preview}`; preview is the first complete UTF-8
characters within 256 bytes. If needed, the payload threshold is lowered further
to fit the document bound. Every event envelope, identity/timing field, counter,
policy and `ptc_runtime` is retained. Unsummarizable metadata exceeding the limit
fails explicitly rather than silently dropping events or publishing oversized JSON.
This projection runs only after the SDK turn and disposal: actual bindings, robot
calls, model feedback, runtime configuration and policy accounting are untouched.
Small results keep the original two-space JSON bytes. This prevents large nested
display arguments (retained in both dispatch events and SDK notifications) from
overflowing V8's maximum string length during final serialization.

```sh
npm run build
node --test tests/*.test.mjs
```

These tests use only local fakes and loopback HTTP servers: no SDK host, real
provider, external network, robot, scheduler or campaign. They verify
ready/discovery, admission, clocks, control response validation, hook ordering,
attachment admission calls, feedback, patch mode selection, result mapping,
sandbox probes, and delayed-header/body fetches through the global dispatcher. Real
Cordis startup, OS confinement and end-to-end host cancellation/image delivery
need separately authorized integration verification on the frozen deployment.
