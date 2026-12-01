# Local OMP chat and Decisions transport for Harness 2

This directory supplies **only the model transport** for official DSH. DSH still owns the parent agent, forks, sessions, streamed tool-call interpretation, tool execution, cancellation, and episode policy. No OMP agent loop runs here.

## Version and credential boundary

The native model/router implementation is resolved through this directory's installed packages, not a workstation-specific `omp` binary, source checkout, or executable extraction. The opt-in SIWC route additionally loads the already-installed OAuth-only helper described below; it never loads the plugin's SG provider or transport.

- `@oh-my-pi/pi-ai`: **19.2.0**
- `@oh-my-pi/pi-coding-agent`: **19.2.0**
- `@oh-my-pi/pi-utils`: **19.2.0**
- The committed `bun.lock` also fixes the transitive `@oh-my-pi/pi-catalog` at **19.2.0** and dependency integrity records.

Install with `bun install --frozen-lockfile --ignore-scripts`. Do not substitute an arbitrary global OMP package, relax the exact versions, regenerate the lockfile, or use an unlocked install for a comparison run. Upgrading any of these creates a different transport/catalog condition and requires new validation. The original installed CLI was independently identified as OMP 19.2.0, and its catalog advertised `openai-codex/gpt-6-astra` with text and image input.

`gateway.ts` uses native `Settings.loadReadOnly`, `discoverAuthStorage`, `ModelRegistry`, and `createAuthGatewayRouter` for chat. Decisions uses the installed `resolveGatewayApiKey`, `buildGatewayApiKeyResolver`, and `withAuth` interfaces with the selected auth-provider identity. OMP owns stored OAuth refresh. Legacy chat and Decisions retain their existing selection/rotation policy; opt-in SIWC resolves one native stored OAuth row without sibling rotation. The wrapper does not parse, export, copy, print, or remotely transmit OMP credential files or credential databases. A configured OMP broker is used through native discovery; an unavailable configured broker is an error, not permission to copy credentials or bypass discovery. Upstream credentials remain inside this local process and are never sent to DSH.

The registry ignores local model overrides, uses a new private per-run catalog cache, and refreshes in **offline** mode. Chat defaults to `openai-codex/gpt-6-astra` (non-SG OAuth); `--main-model openai/gpt-6-astra` selects the official OpenAI Platform Responses API (`api: openai-responses`, `billing_mode: openai-api-key`, stateless `PI_OPENAI_STATEFUL=0` with shared `prompt_cache_key` and tail `developer` normalization for full high-effort KV-cache parity); `--main-model openai-siwc-sg/gpt-6-astra` selects opt-in SIWC. Decisions still resolves `registry.find('openai', 'gpt-6-luna-decisions')` because `getAll()` excludes judge models. The latter must have `api: openai-decisions`, wire `requestModelId: gpt-6-luna`, official `/v1` base URL and image input. No fuzzy model fallback or online catalog refresh is introduced. `ready.json` records resolved capacities, route state and catalog prices. These pins do not freeze upstream model weights, permissions, availability, allocation, or subscription limits.

> **Recommended cost-controlled split**: Run `--main-model openai-codex/gpt-6-astra --decisions-auth-provider openai` so heavy Main/Prewriter/Subagent generation stays on non-SG Codex OAuth while the paid `openai` Platform API key is reserved strictly for lightweight System 1 Decisions (`gpt-6-luna`). See [../RECIPE.md](../RECIPE.md) for the complete deployment recipe.

Why not the CLI gateway? In the examined version, `omp auth-gateway stdio` collects an SSE response into one output line after completion, destroying the T2 overlap window. `omp auth-gateway serve` requires a configured broker. The native router gives this wrapper real streaming without creating or modifying a broker or other OMP service.

For benchmark chat generation the native router streams SSE and permits one upstream generation POST per downstream request. If the provider adapter tries to replay after emitting tool arguments, the gateway terminates that stream instead of appending the next attempt to the abandoned prefix. The ledger distinguishes dispatches, blocked replays and the first observed transport result. This does not disable credential refresh or change the Decisions route. A missing receipt cannot establish zero retries; a provider rejection is never converted into a completed tool call.

Once HTTP headers have been sent, a local abort or a failed upstream read is a terminal `chat_request_aborted` or `chat_stream_interrupted` SSE error, respectively, if the client is still listening. There is no success finish or `[DONE]` frame. The ledger distinguishes these events from provider refusals and blocked replays; an interrupted consumer does not terminate other requests or the Bun server.

## Opt-in SIWC: standard Responses, high by default

`openai-siwc-sg` is **only the OMP OAuth credential namespace** here. Its suffix does not enable SG. The sole upstream main model remains `gpt-6-astra`; native OMP rebuilds that model for `api: openai-responses`, preserving the original Astra context/output capacities, input modalities, thinking capability and catalog prices. SIWC and Codex share the existing `codex-subscription` billing class. Catalog-equivalent token estimates are not a second model, a different subscription price, or an invoice.

The only generation destination is **HTTPS `POST https://api.openai.com/v1/responses`**, using ordinary Responses JSON and standard Responses SSE. Native OMP supplies normal message/image/function-tool conversion; no SG system prompt, SG tool encoding, output stripping, SG adapter, WebSocket, polling, alternate endpoint or fallback route is installed. Generation requests require the exact URL/method and `redirect: error`; redirects cannot forward OAuth. A successful HTTP response must contain a standard Responses event stream. The gateway records the declared media type separately: a missing or incorrect label neither validates nor disqualifies the body. SSE observation preserves the original bytes and records only safe event counts/terminal status, not content.

SIWC requires the operator's existing installed `~/.omp/plugins/node_modules/omp-codex-sg/src/siwc-auth.ts` helper (examined package **0.15.16**, whose manifest requires **Bun >=1.4.4**). The gateway loads only `createSiwcOAuth` and registers it with this gateway's native OMP OAuth registry before storage discovery. It does not load the extension entrypoint or `siwc.ts` SG adapter, read plugin configuration, start a login flow, or discover models online. If the helper or stored SIWC OAuth source is unavailable, startup fails rather than switching providers. Legacy startup does not load this optional helper.

Native `storage.oauth.accounts` supplies a read-only account list; one active account (otherwise the first in native storage order) is selected once for the gateway lifetime. Every main request uses native `oauth.accessById` for **that exact row**, allowing normal expiry refresh but never a sibling credential. Account identifiers/tokens stay in process and are absent from artifacts. Request-time auth-recovery re-resolution and `limits.rotate` are blocked before any refresh/rotation, as is a second generation dispatch. Decisions receives the original storage and retains its distinct, already-working auth/readiness path.

By default, all SIWC requests use **`reasoning.effort: high` at the provider**. The local chat API defaults an omitted `reasoning_effort` to `high` and rejects a different explicit value before OAuth lookup. The recording-only exception below requires a separate CLI opt-in. `ready.json` and `/healthz` expose `code_evolution_low` (false unless opted in), `main_reasoning_effort: high` (the root/default effort), `main_reasoning_efforts` (the allowed levels), `main_auth_provider: openai-siwc-sg`, `main_api: openai-responses`, and `main_wire` (declared policy). Hosts must use `ready.model` and `ready.main_reasoning_effort` rather than infer either from the local DSH provider label `omp-codex`.

For an explicitly authorized recording, add **`--code-evolution-low`** to the SIWC gateway command. It is rejected unless `--main-model openai-siwc-sg/gpt-6-astra` is also selected; no environment variable enables the gateway flag. Only an **explicit** local `reasoning_effort: low` qualifies, and only with all of these request headers:

- `x-dsh-session-id`: exactly `code-evo-implementer-<UUIDv4>` or `code-evo-improver-<UUIDv4>`, with the canonical lowercase, hyphenated UUIDv4 and RFC variant produced by native `randomUUID()`.
- `x-pyrua-episode` and `x-pyrua-request-id`: both nonempty safe attribution IDs (1–200 letters/digits/underscores, `.`, `:`, `/`, or `-`).
- `x-pyrua-role` is **not required**: native code-evolution forks normally supply no purpose. If present, it must equal the session's `implementer` or `improver` role; a conflicting purpose is rejected.

Root, unattributed, malformed-UUID, other-role and S1 requests remain high-only. An omitted effort still means high, even for a qualifying fork. Unknown efforts are rejected, not coerced. Role/session claims in prompts, messages, body metadata or other headers cannot qualify a request. These headers come from the existing native attribution hook on the private, bearer-authenticated loopback gateway; the opt-in does not create a public identity or authentication mechanism.

Bind **`PYRUALEAN_CODE_EVOLUTION_LOW=1` only when `ready.code_evolution_low === true`**, together with `PYRUALEAN_MODEL_SELECTOR=ready.model` and `PYRUALEAN_MODEL_REASONING_EFFORT=high`. `cordis.patch.yml` then advertises exactly low + high for the SIWC selector while retaining the high root default. Any other flag value, selector or bound effort preserves the old advertised levels. An environment-only opt-in cannot change gateway admission. The validated effort travels in the existing request-local transport scope through native encoding to the **final HTTPS Responses body**, not a mutable global or a re-read of the encoded body's effort. Mixed concurrent root/fork work therefore keeps separate efforts. Opted-in `main_wire` declares `reasoning_effort: request-local`, `default_reasoning_effort: high`, allowed low/high levels and the restricted low scope; an unopted gateway retains its prior high-only wire policy.

SIWC wire shaping forces `store:false`, `stream:true`, and removes unsupported SIWC controls, including output/sampling limits, metadata, background/conversation state, cache-retention options, service tier and `stream_options`. Native Responses chaining is disabled for this process (`PI_OPENAI_STATEFUL=0`); any unexpected `previous_response_id` fails rather than dropping conversation history. Compaction triggers and hosted `tool_search` are rejected. A strict header allowlist keeps only OAuth authorization, JSON/SSE types and hashed session routing: no Codex, SG, organization, project, account, cookie or caller `Host` headers. Body `prompt_cache_key`, `session-id`, `session_id`, and `thread-id` share the same SHA-256-derived run/session key. The caller's arbitrary cache key is not forwarded, and cache keys are not logged. Native request compression is disabled before shaping so the final wire is ordinary JSON.

The SIWC cache key is exactly **64 lowercase hex characters**, retaining the full 256-bit SHA-256 digest. Only the shared helper's `s1-` namespace prefix is omitted for SIWC: native OMP rewrites keys longer than 64 characters, so the old 67-character form could not survive the native router. The gateway overwrites the caller's key before native parsing, and the final body plus both session headers must carry this exact gateway-derived digest. Decisions retains its existing `s1-` key unchanged. The native-router regression asserts the exact body/header identity without increasing its timeout.

For the real demo films, from `evaluation/harness2/model`, use a fresh existing private directory:

```sh
RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pyrualean-siwc.XXXXXXXX")"
chmod 700 "$RUN_DIR"
bun gateway.ts "$RUN_DIR" \
  --main-model openai-siwc-sg/gpt-6-astra \
  --decisions-auth-provider openai-sg \
  --decisions-auth-origin https://api.openai.com
```

This keeps the verified `openai-sg` Platform Decisions credential separate from SIWC main inference. It does **not** trigger an inference probe. Only the evaluation owner may add `--probe-decisions` or send the authorized local multimodal probe/episodes. The local probe still targets `/v1/chat/completions`, with `model: openai-siwc-sg/gpt-6-astra`, `reasoning_effort: high`, and an ordinary `image_url` data-PNG block. Do not expose a raw `/v1/responses` route to DSH. Without `--main-model`, historical Codex experiments retain their original selection.

For evidence, join request/result rows in `requests.jsonl` by `id`. SIWC request rows include `main_auth_provider`, `code_evolution_low` and the validated `main_reasoning_effort` for that request. Result rows include `main_reasoning_effort` from the final wire receipt (null if wire preparation was never observed), plus `wire:{schema,credential_namespace,api,protocol,method,url,model,reasoning_effort,images,http_status,response_format,response_status,sse_events}`. The result effort and image count come from the **final serialized provider request**, not merely the client's requested values. `wire.response_status` records a validated standard terminal event (`completed`, `incomplete`, `failed`, or `error`); unobserved fields remain null. A real success requires `transport.dispatched_attempts:1`, `blocked_retries:0`, upstream HTTP 200, at least one validated Responses event, `response_status:completed`, and a completed local result. `ready.json`, `/healthz` and `main_wire` describe policy, never proof of a request. The authorized `health.mjs` probe binds the ready selector/default effort and records that effort plus the opt-in flag; it is a root probe, not a low-fork admission probe. There are no upstream tokens, authorization headers, account/credential identifiers, image bytes, prompt/tool text or raw errors in these receipts. Existing historical chat evidence below is not SIWC validation.

SIWC receipts also include `stage`, `failure_stage`, and `error_code`. The stage advances through `native_route`, `oauth_resolve`, `native_encode`, `wire_prepare`, `upstream_dispatch`, `upstream_headers`, and `upstream_sse`; the first failed stage is retained even when the native router converts the exception into an HTTP-200 in-band error. Pre-wire failures leave wire model/URL/method and provider HTTP status null and actual dispatch count zero. `error_code` retains only a fixed allowlist of local/standard error codes; unknown codes stay null, and native exception messages, causes, headers and account context are never recorded. These categories distinguish a local/native construction failure from a provider rejection without making a second inference request.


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
| `ready.json` | Exact main selector/endpoint, `code_evolution_low` flag, optional SIWC default/allowed-effort and wire policy, Decisions URL/model/auth-provider name and initial route/probe state, native version, capacities/prices, token-file path, ledger path, and PID |
| `bearer.token` | Random per-run local gateway bearer; mode `0600`; not an OMP/provider token |
| `requests.jsonl` | Request/result accounting without prompts, image bytes, authorization headers, or native account context |
| `catalog.db` | Private native catalog cache, not a copied credential store |

Every inference/model-list route requires the random bearer, checked before model routing or provider credential lookup. Only `/healthz` is unauthenticated; it exposes nonsecret route/provider/probe diagnostics, never accounts or credentials. The wrapper does not expose broker/account/usage-administration routes. Browser-origin requests to every protected route are rejected, including `/v1/models`. Both protocols have a 128 MiB serialized request-body cap (declared and streamed bodies); the upstream JSON response and SSE frame limits remain unchanged; chat has a 300-second gateway deadline and Decisions a 30-second upstream deadline including retries. Episode and DSH limits may be stricter. Upstream error bodies and credential-bearing headers are not forwarded or logged.

Keep the gateway and DSH local. Only the simulator connection should cross an SSH loopback tunnel. Do not copy this runtime directory wholesale to a GPU host, publish the bearer, include it in command-line arguments or reports, or enable shell tracing around credential loading. Stop only the gateway process created for this run, after its consumers have finished. Do not inspect or terminate unrelated prior services.

## Decisions authentication, startup and explicit probe

The native upstream is fixed to **`https://api.openai.com/v1/decisions`**. There is no client-controlled provider, URL, header, redirect, or proxy override. HTTPS redirects are errors, never followed with a bearer. Catalog endpoints must have exactly the official origin and `/v1` path with no userinfo, query or fragment.

Default candidate order is `openai`, `openai-sg`, `openai-siwc-sg`, with concrete stored API-key sources preferred over stored OAuth sources. `storage.keys.source` supplies nonsecret source metadata; the wrapper never enumerates credential rows. The actual stored account must be returned with native provenance by OMP, including after refresh/rotation. Missing/paused sources and ambient env/config/runtime overrides are not eligible. OAuth expiry and account permission/rotation remain OMP's responsibility; a local source check is **not** proof of endpoint permission.

**A provider name is not an audience proof.** A candidate needs official-origin catalog routes or an explicit operator-authorized origin binding. Unknown aliases (including `openai-sg` / `openai-siwc-sg` when absent from the pinned catalog) are rejected by default. A known proxy/nonofficial route is rejected even with an override. A proxy credential must not be repurposed for OpenAI. Register a verified Platform credential through official OMP tooling rather than copying any bearer into this repository, an environment variable, DSH, or a command line.

Options, all nonsecret:

| Option | Meaning |
| --- | --- |
| `--decisions-auth-provider ID` / `PYRUA_DECISIONS_AUTH_PROVIDER` | Restrict selection to that provider; never silently fall through to another provider |
| `--decisions-auth-origin https://api.openai.com` / `PYRUA_DECISIONS_AUTH_ORIGIN` | With an explicit provider only, authorize an otherwise uncatalogued alias after independently verifying its credential audience; this is not an upstream URL override |
| `--probe-decisions` | Explicitly perform a minimal text-only permission/wire probe; consumes Platform usage and is attributed `decisions-probe` |
| `--allow-chat-only` | Permit startup when no verified Decisions route is available or an explicitly requested probe fails; chat remains usable, but Decisions requests still fail explicitly, never become chat requests |

CLI values override their corresponding environment values. No probe, credential refresh or inference is initiated by Decisions route construction. Without `--probe-decisions`, an eligible route is **`unprobed`**, not experimentally validated. Startup otherwise fails closed if Decisions cannot be configured. A bare provider override does not establish the audience of an unknown alias.

For a previously registered, verified official `openai` provider, explicitly request a startup probe:

```sh
# From evaluation/harness2/model; RUN_DIR is a fresh private directory as above.
bun gateway.ts "$RUN_DIR" --decisions-auth-provider openai --probe-decisions
```

For legacy chat-only operation, use `bun gateway.ts "$RUN_DIR" --allow-chat-only`. For a separately verified custom Platform alias, add both `--decisions-auth-provider VERIFIED_ALIAS` and `--decisions-auth-origin https://api.openai.com`; **do not** use this binding for a third-party proxy key. None of these options accepts a provider secret.

`ready.json` and live `/healthz` report `decisions_url`, `decisions_model`, `decisions_auth_provider`, `decisions_status` (`unavailable`, `unprobed`, `available`), `decisions_probe`, `decisions_model_verified`, `decisions_auth_candidates`, `decisions_last_error`, limits and billing metadata. Candidate diagnostics distinguish `eligible`, `no_concrete_stored_auth`, `unverified_audience`, and `audience_mismatch`; proof is `catalog` or `operator`. `ready.json` is the startup snapshot; `/healthz` reflects subsequent requests and native account/provider rotation. Failed startup prints only sanitized route diagnostics and a fixed error code. `/healthz` is a metadata check, **not another inference probe**. An actual request can change an unprobed route to available, but does not retroactively mark the startup probe passed.

Within an eligible provider, native `withAuth` refreshes/rotates on authentication failure. Default selection may then try the next **already verified** candidate on 401/403; every attempt records only provider name and status. An explicit provider override stays pinned. The native judgment retry schedule (three attempts, 500 ms exponential backoff, provider retry hint capped at 5 s) is used for 408/429/5xx and transport failures, within the request deadline. Provider responses are never included in retry exceptions.

## Decisions wire and usage contract

`POST /v1/decisions` uses the same **local** bearer as chat. The DSH evaluator receives only that bearer and the local `decisions_url`, never a Platform credential. Add the usual nonsecret role/session/episode headers for ledger attribution. Accepted models are `openai/gpt-6-luna-decisions` and `gpt-6-luna`; upstream always receives `gpt-6-luna`.

The installed `pi-ai/src/judgment/openai-decisions.ts` defines the native questions/answers (and links the OpenAI Decisions API reference). Its convenience encoder flattens state into one user message; this route deliberately does **not** use that encoder. It validates and preserves the original multi-turn `input` structure:

```json
{
  "model": "gpt-6-luna",
  "input": [
    { "role": "developer", "content": "Original application-visible instructions" },
    { "role": "user", "content": [{ "type": "input_text", "text": "Current evidence" }] }
  ],
  "questions": [
    { "type": "predicate", "name": "must_stop", "instructions": "Is there clear positive evidence of physical failure?" },
    { "type": "choice", "name": "fault", "instructions": "Select the observed category.", "choices": [{ "value": "none" }, { "value": "collision", "description": "An observed collision" }] }
  ],
  "prompt_cache_key": "s1-session-example"
}
```

Messages accept system/developer/user/assistant roles, string content or `input_text`/`input_image` blocks (assistant `output_text` with empty/absent annotations also accepted). Images must be embedded PNG/JPEG/WebP/GIF data URLs with readable dimensions, not remote URLs or file handles. Committed tool history accepts closed `function_call` / `function_call_output` pairs; outputs may be text or typed text/image arrays. An executing/unanswered call must instead be represented as public assistant text containing its exact call/code; no synthetic successful tool output or private reasoning/encrypted blocks is accepted. No message rewriting, summarization, prompt logging or implicit history truncation occurs in the gateway.

Local bounds: 8,192 input items, 4 Mi characters of message/tool text, 16 uniquely named questions, 64 options/levels per question, 128 images, 8 MiB per image / 24 MiB aggregate decoded image bytes, 16 Mi pixels per image / 128 Mi pixels aggregate, plus the 128 MiB serialized request-body cap. A question has `type`, `name`, `instructions`; `choice` adds unique `choices: [{value, description?}]`, `score` adds `levels: [{label}]`. Invalid or over-budget requests fail **before** credential lookup. An absent cache key is derived deterministically from the validated `x-dsh-session-id`; provided keys are preserved and bounded to 256 characters.

Native answers remain an array keyed by `name`: predicate `{type, name, probability}`; choice `{type, name, choice, confidence, probabilities:[{value, probability}]}`; score `{type, name, score, confidence, probabilities:[{value, probability}]}`. Refusals preserve only `{type:'refusal', name}` and are not fabricated judgments. Names, discriminants, finite probabilities, distribution coverage/sum and chosen-category consistency are checked. Unknown response fields, refusal prose, raw errors and upstream headers are removed. Malformed responses are explicit 502 errors, not a fallback to chat or a hardware admission.

The success envelope includes `model`, `answers`, optional safe `id`, `usage`, `usage_source`, `cost`, `api_equivalent_usd`, `actual_charge_usd:null`, and `billing_mode:'openai-platform-decisions'`. `usage` is null unless positive integral input usage was observed. Accepted provider counters use Responses keys first (with the installed codec's chat-style fallback); output is zero under the non-generative Decisions contract. A reported cache counter is retained as `input_tokens_details.cached_tokens`; absent cache is **not** changed to zero. The pinned catalog has input $0.10 / million, output $0, and cacheRead $0, but the latter alone does not prove a free cache tariff. Estimates are null if cache is missing or positive with an unverified zero cache tariff; a reported zero cache count prices all observed input at $0.10 / million. A known estimate is `cost:{amount, currency:'USD'}`; otherwise `cost:null`. Estimates are not invoices.

Ledger request/result rows retain model, images, role/session attribution, elapsed milliseconds, attempts, observed usage and estimate; result rows do so even for malformed answers with observed usage. Attempts retain only provider/status. No prompt, code, image bytes, private reasoning, credential IDs, headers, or raw API errors enter the ledger.

Each validated Decisions request also records a gateway-computed `wire_context:{schema:'pyrualean-context-wire-v1',input_sha256,items:[{sha256,role?,type?,call_id?,name?,images:[{mimeType,sha256}]}]}` before upstream dispatch. This is independent of any evaluator/client-supplied hash. Canonicalization recursively sorts object keys, preserves array order and exact strings, omits undefined object fields, and replaces each `input_image` block with exactly `{type:'input_image',mimeType,sha256}` where the image hash covers decoded bytes (transport `detail` is deliberately excluded). Per-item SHA-256 covers UTF-8 canonical JSON; `input_sha256` covers the normalized full input array. Only hashes and bounded structural identifiers are persisted, never canonical content. The independent SDK-source observer can compare ordered committed-prefix hashes and image identities against this actual-wire witness using `attribution['x-pyrua-request-id']` as the inference ID, with session/episode attribution retained.

Deterministic offline checks (no auth discovery, billing, network or simulator) are:

```sh
bun test gateway-policy.test.ts chat-transport.test.ts siwc.test.ts decisions.test.ts
node --test usage.test.mjs
```

The narrow offline regression command for scoped SIWC effort admission is `bun test gateway-policy.test.ts siwc.test.ts`. It exercises CLI defaults, the actual overlay expressions, invalid/missing native identities without secret echo, and interleaved native root/S1/implementer/improver dispatch through the final Responses boundary, using only the existing credential and SSE fixtures. It does not start a gateway, authenticate, or contact a model/simulator.
Native-router success fixtures include visible message or tool output: an empty `response.completed` is eligible for native empty-completion retries and is not an effort-isolation success fixture.

The real post-stage-A gate remains an authorized **multimodal** request using fresh simulator imagery and a registered safe Platform credential, with valid answers/observed usage and measured latency. The optional text probe cannot establish that gate, System-1 accuracy, admission safety, or the sub-second latency target. Existing recorded chat evidence below is unchanged and is not evidence for the new route.

## Connect the official DSH parent and forks

Use `cordis.patch.yml` as an operator provider overlay, before the product episode overlay. Select:

- Provider: `omp-codex`
- Model: this run's `ready.model` (`openai-codex/gpt-6-astra` by default, or the opt-in SIWC selector); reasoning effort: `ready.main_reasoning_effort` where present
- `PYRUALEAN_MODEL_BASE_URL`: the `base_url` from this run's `ready.json`
- `PYRUALEAN_MODEL_API_KEY`: contents of that ready file's `token_file`, read locally
- **`PYRUALEAN_MODEL_EXTERNAL_CREDENTIALS=1`** when composing with `dsh-pyrualean`, because the product overlay already installs `credentials-local`
- Optional `PYRUALEAN_MODEL_EPISODE`: a nonsecret episode identifier, using letters, digits, `_`, `-`, `.`, `:`, or `/`
- `PYRUALEAN_MODEL_SELECTOR` and `PYRUALEAN_MODEL_REASONING_EFFORT`: bind the ready selector and, when present, its root/default effort.
- `PYRUALEAN_CODE_EVOLUTION_LOW`: set to `1` only for `ready.code_evolution_low === true`; otherwise unset or set `0`. This overlay opt-in also requires the exact SIWC selector and a bound `high` root effort.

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

`completed` is a gateway transport status, not proof that every emitted tool call is executable. In pinned OMP 19.2.0, Codex's whitespace-loop recovery can drop an incomplete tool call from its native accumulator and retry internally after its argument deltas have already escaped. The append-only chat encoder retains those earlier calls, so a later valid call does not make the whole response valid.

DSH must continue rejecting the incomplete calls; the wrapper must not repair JSON, discard emitted calls, synthesize success or hide retries by buffering the full response. The native fix must make replay compatible with an append-only consumer, for example by refusing recovery after tool deltas have been emitted. A separately validated, versioned SDK change is required before claiming this path fixed. `codexSseMaxAttempts` only bounds pre-response SSE attempts, not this mid-stream recovery; the pinned gateway exposes no applicable retry control.

The observed `llm/stream` schema is before SDK wire conversion, not an upstream-bound schema snapshot. DSH's adapter selects its constrained-sampling policy, and OMP subsequently performs JSON-schema draft conversion, Responses sanitization and conditional strict adaptation. Local schema equality/validation alone cannot establish an upstream decoding cause. No outbound body capture or private reasoning is needed or permitted for these diagnostics.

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
