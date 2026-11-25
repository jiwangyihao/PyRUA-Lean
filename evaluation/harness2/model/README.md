# Local OMP Codex model transport for Harness 2

This directory supplies **only the model transport** for official DSH. DSH still owns the parent agent, forks, sessions, streamed tool-call interpretation, tool execution, cancellation, and episode policy. No OMP agent loop runs here.

## Version and credential boundary

The native implementation is resolved through this directory's installed packages, not a workstation-specific `omp` binary, source checkout, executable extraction, or absolute module path:

- `@oh-my-pi/pi-ai`: **19.2.0**
- `@oh-my-pi/pi-coding-agent`: **19.2.0**
- `@oh-my-pi/pi-utils`: **19.2.0**
- The committed `bun.lock` also fixes the transitive `@oh-my-pi/pi-catalog` at **19.2.0** and dependency integrity records.

Install with `bun install --frozen-lockfile --ignore-scripts`. Do not substitute an arbitrary global OMP package, relax the exact versions, regenerate the lockfile, or use an unlocked install for a comparison run. Upgrading any of these creates a different transport/catalog condition and requires new validation. The original installed CLI was independently identified as OMP 19.2.0, and its catalog advertised `openai-codex/gpt-6-astra` with text and image input.

`gateway.ts` uses native `Settings.loadReadOnly`, `discoverAuthStorage`, `ModelRegistry`, and `createAuthGatewayRouter`. OMP handles provider credential selection and OAuth refresh. The wrapper does not parse, export, copy, print, or remotely transmit OMP credential files or credential databases. A configured OMP broker is used through the native resolver; otherwise native local credential resolution applies. An unavailable configured broker is an error, not a reason to copy credentials or silently choose another provider.

The registry ignores local model overrides, uses a new private per-run catalog cache, and refreshes in **offline** mode. It selects exactly `openai-codex/gpt-6-astra`; no fuzzy alias, role fallback, alternate provider, or online catalog refresh is introduced by the wrapper. `ready.json` records the actual resolved model capacities and catalog prices. These local pins do not freeze the upstream model weights, provider availability, account allocation, or subscription limits.

Why not the CLI gateway? In the examined version, `omp auth-gateway stdio` collects an SSE response into one output line after completion, destroying the T2 overlap window. `omp auth-gateway serve` requires a configured broker. The native router gives this wrapper real streaming without creating or modifying a broker or other OMP service.

## Start a new private gateway

Requirements: Bun with support for the pinned native packages; the observed run used **Bun 1.3.14**. Official DSH health/episode clients require **Node >=24.9**; the recorded health run used **Node 24.12.0** and DSH **0.2.2-rc.1**. Select the appropriate runtime on `PATH` rather than embedding a machine-specific Node path in tracked files. Install the repository's existing DSH package dependencies as required by the parent evaluation harness.

From the repository root:

```sh
cd evaluation/harness2/model
bun install --frozen-lockfile --ignore-scripts
RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pyrualean-model.XXXXXXXX")"
chmod 700 "$RUN_DIR"
bun gateway.ts "$RUN_DIR"
```

The directory must already exist and must be new: the ledger, bearer, and ready file are created exclusively. Omitting the directory argument makes a private temporary directory automatically.

The server binds **only `127.0.0.1`**, with an OS-assigned port. Its startup JSON prints nonsecret metadata, including the ready directory and `token_file` path, but **never the bearer**. Runtime files include:

| File | Meaning |
| --- | --- |
| `ready.json` | Endpoint, exact model, native version, resolved capacities/prices, token-file path, ledger path, and PID |
| `bearer.token` | Random per-run local gateway bearer; mode `0600`; not an OMP/provider token |
| `requests.jsonl` | Request/result accounting without prompts, image bytes, authorization headers, or native account context |
| `catalog.db` | Private native catalog cache, not a copied credential store |

Every inference/model-list route requires the random bearer, checked before model routing. Only `/healthz` is unauthenticated and exposes no credential information. The wrapper does not expose broker/account/usage-administration routes. Browser-origin inference requests are rejected. Requests are bounded by a 32 MiB body limit and a 300-second gateway deadline; episode and DSH limits may be stricter.

Keep the gateway and DSH local. Only the simulator connection should cross an SSH loopback tunnel. Do not copy this runtime directory wholesale to a GPU host, publish the bearer, include it in command-line arguments or reports, or enable shell tracing around credential loading. Stop only the gateway process created for this run, after its consumers have finished. Do not inspect or terminate unrelated prior services.

## Connect the official DSH parent and forks

Use `cordis.patch.yml` as an operator provider overlay, before the product episode overlay. Select:

- Provider: `omp-codex`
- Model: `openai-codex/gpt-6-astra`
- `PYRUALEAN_MODEL_BASE_URL`: the `base_url` from this run's `ready.json`
- `PYRUALEAN_MODEL_API_KEY`: contents of that ready file's `token_file`, read locally
- **`PYRUALEAN_MODEL_EXTERNAL_CREDENTIALS=1`** when composing with `dsh-pyrualean`, because the product overlay already installs `credentials-local`
- Optional `PYRUALEAN_MODEL_EPISODE`: a nonsecret episode identifier, using letters, digits, `_`, `-`, `.`, `:`, or `/`

Standalone `health.mjs` does not set the external-credentials flag and therefore receives its own credential service. Do not mount two credential services in an episode host.

Load connection values inside the local driver; do not print the resulting environment:

```js
import { readFile } from 'node:fs/promises'

const ready = JSON.parse(await readFile(process.env.PYRUALEAN_MODEL_READY, 'utf8'))
const dshEnv = {
  ...process.env,
  PYRUALEAN_MODEL_BASE_URL: ready.base_url,
  PYRUALEAN_MODEL_API_KEY: await readFile(ready.token_file, 'utf8'),
  PYRUALEAN_MODEL_EXTERNAL_CREDENTIALS: '1',
  PYRUALEAN_MODEL_EPISODE: episodeId,
}
// Pass dshEnv to the official DSH host. Do not pass it to the remote simulator.
```

The overlay uses DSH's official `dsh-llm-pi-ai` OpenAI-completions adapter, with streaming usage enabled and text/image modalities. It does not replace the normal agent loop. `attribution.mjs` uses DSH's native `llm-pi-ai/request-headers` waterfall to add model-hidden accounting headers:

- `x-dsh-session-id`: the actual parent or fork session ID supplied by DSH
- `x-pyrua-request-id`: a fresh local UUID for that inference invocation
- `x-pyrua-role`: native call purpose, only when DSH supplies one
- `x-pyrua-episode`: the optional episode label above

These appear in each ledger request's `attribution` object. Join request/result rows by gateway `id`; join forks to their parent using DSH session/subagent events, not prompt heuristics or inferred roles. The response `x-request-id` is the gateway ledger ID. Native `response_id` is also recorded. If an auxiliary call has no native session/purpose, its missing attribution remains missing; do not invent it. A single-active-episode time window is a coarser alternative for episode totals.

## Streaming and usage semantics

Images pass through the native OpenAI/OMP codecs; the wrapper counts image blocks but does not log their contents. Tool arguments are forwarded incrementally, not reconstructed as fake deltas after generation. The SSE accounting filter processes complete lines as they arrive and never waits for the full response.

OMP 19.2.0 initializes Codex usage counters to zero even if the provider omits its usage record. Such all-zero counters are **unverifiable**, not measured free usage. `usage.mjs` removes them from streaming and non-streaming responses and retains `usage: null`, `usage_source: null`, and `api_equivalent_usd: null` in the gateway ledger. Positive observed counters pass through unchanged. If cache-token details are absent from the normalized chat usage object, the gateway leaves the price estimate unknown. However, OMP itself defaults an omitted raw Codex cache count to zero and always emits `cached_tokens`; the wrapper cannot distinguish that default from a reported cache miss. Catalog estimates therefore use the **OMP-normalized cache count**, not independently verified cache-hit/miss evidence. Use this ledger as the wrapper's accounting record; a downstream adapter's own default zero counters/prices are not proof of measured usage.

`requests.jsonl` result rows include status, HTTP status, elapsed time, first received chunk time, first tool-argument delta time, delta count, usage, and catalog-equivalent price. `first_chunk_ms` can refer to an initial protocol/role chunk: **do not report it as model-token TTFT**. Failed/cancelled streams can have unknown usage; do not fill those gaps with zero.

### Subscription cost versus API-equivalent price

The frozen native catalog observed for GPT-6 Astra was:

| Quantity | USD per million tokens |
| --- | ---: |
| Input | 10 |
| Output | 50 |
| Cache read | 1 |
| Cache write | 0 |

Observed model capacities were 922,000 context tokens and 128,000 maximum output tokens. These are capabilities, not the health run's request cap or a guarantee that upstream versions remain unchanged. Preserve each run's actual `ready.json` alongside its report.

For a positive chat usage record with an OMP-normalized cached-input count, the gateway computes:

```text
api_equivalent_usd =
  ((prompt_tokens - cached_tokens) * input_price
   + cached_tokens * cache_read_price
   + completion_tokens * output_price) / 1,000,000
```

This is a **catalog-equivalent estimate**, not an invoice or an incremental API charge. `billing_mode` is `codex-subscription`; `actual_charge_usd` and `subscription_allocation_usd` are **null**. No subscription allocation rule or invoice was available. Reports must not relabel this estimate as actual spending, imply zero monetary cost, or silently sum unknown charges as zero. Separate parent/fork/System-1 categories using trace attribution and disclose incomplete attribution or usage.

## Recorded real health evidence

The completed health inference used a **new real RoboCasa365 Composite PrepareCoffee seed-0 agent-view PNG** supplied by the simulator evaluation. It used the official DSH `sdk-minimal` main agent and one real `read_image` tool, with shell and mutating file tools disabled. It did not move the robot.

- DSH session: `session-2b428be1f9354ea49e5182f81de76887`
- First request started: `2026-11-25T17:00:54.934Z`
- Overall DSH run: **9,856 ms**, finish reason `completed`
- Calls: **2** real model inferences, **1** real image-read tool
- First request: **26** tool-argument deltas; first at **2,755 ms**, request completed at **3,234 ms**
- Second request: **1** image block; request completed at **6,003 ms**
- Final answer identified the coffee machine/drip tray, foreground robot gripper, and cups/pitcher, then proposed a conservative observation without claiming success.

| Gateway request ID | Prompt tokens | Completion tokens | OMP-reported cached input | Catalog-equivalent USD |
| --- | ---: | ---: | ---: | ---: |
| `020d29cc-a1a6-4278-b596-cf97612602af` | 259 | 39 | 0 | 0.00454 |
| `6bd29923-7d64-481e-a8b7-9a42bc36bf97` | 630 | 73 | 0 | 0.00995 |
| Total | 889 | 112 | 0 | **0.01449** |

The cached-input zeros above are OMP-reported normalized values, not independently verified cache misses. The **$0.01449** catalog-equivalent total is conditional on those normalized counts; it is not a cache-audit result.

Actual subscription charge remains **null**. Missing and wrong local bearers were separately observed returning **401**, with zero inference rows before the real health invocation.

Evidence was written to `health.json` in the generated directory named `pyrualean-model-health-8DTeL7`, and `requests.jsonl` in `pyrualean-model-uJ5hd2`, beneath the runtime temporary directory. These are evidence identifiers, **not required installation paths**; temporary artifacts may not survive cleanup. The parent report should retain sanitized evidence, not bearer files.

This health result proves the local authentication/model/tool-stream/image transport path, **not** RoboCasa task success, T1 early-stop quality, admission correctness, T2 fork overlap, or any ablation performance. The per-fork attribution hook and missing-usage filter were added after this positive-count health run. The filter's three targeted offline fixtures passed; the health inference was deliberately not repeated. Do not describe the original health run as validation of later code paths.

## Optional bounded health invocation and offline checks

Run a new health inference only when the evaluation owner authorizes it and supplies a new genuine simulator image; it consumes subscription quota:

```sh
# From evaluation/harness2/model, with Node >=24.9 selected on PATH:
node health.mjs "$RUN_DIR/ready.json" "$NEW_SIMULATOR_PNG"
```

The wrapper uses a 1,200-output-token DSH request cap and a 180-second run deadline. It writes a fresh private DSH home/workspace and `health.json`; it never uses a previous episode or pretends a fixture image is a real scene. Provider support determines which token-limit fields can be honored; the run deadline is also enforced locally.

The missing-usage regression is offline and performs no model or simulator requests:

```sh
node --test usage.test.mjs
```

Its three cases cover unknown/all-zero usage, preservation of positive counters and price, and fragmented SSE that delivers a tool delta before completion while removing only unverifiable usage. Broader code validation and experimental acceptance remain with the parent evaluation owner.
