// Run with: bun gateway.ts [new-private-output-directory] [--main-model openai-siwc-sg/gpt-6-astra] [--code-evolution-low] [--probe-decisions] [--allow-chat-only]
// OMP owns credential selection/refresh; DSH owns the agent/tool loop.
import { appendFileSync, chmodSync, closeSync, mkdtempSync, openSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve, join } from 'node:path'
import { randomBytes, randomUUID } from 'node:crypto'
import { createAuthGatewayRouter } from '@oh-my-pi/pi-ai/auth-gateway'
import { ModelRegistry } from '@oh-my-pi/pi-coding-agent/config/model-registry'
import { Settings } from '@oh-my-pi/pi-coding-agent/config/settings'
import { discoverAuthStorage } from '@oh-my-pi/pi-coding-agent/session/auth-broker-config'
import { setLogForwarder } from '@oh-my-pi/pi-utils/logger'
import { observedUsage, catalogEquivalentUsd, suppressUnknownUsage, chatUsageStream } from './usage.mjs'
import { createDecisionsRoute } from './decisions-route'
import { DECISIONS_SELECTOR } from './decisions-wire'
import { attribution as requestAttribution, cleanChatErrors, GatewayError, gatewayError, gatewayOptions, guardRequest, MAX_REQUEST_BODY_BYTES, OPENAI_MAIN_SELECTOR, readJsonBody, safeId, SIWC_MAIN_SELECTOR } from './gateway-policy'
import { CHAT_TRANSPORT_POLICY, chatResponseStream, createChatAttempt, createChatTransport, DEFAULT_MAIN_BACKOFF_POLICY, DEFAULT_PREWRITE_BACKOFF_POLICY } from './chat-transport'
import { createSiwcTransport, createSiwcWireReceipt, prepareCodexChat, prepareSiwcChat, recordSiwcFailure, registerSiwcOAuth, resolveSiwcCacheSession, siwcEvidence, siwcModel, SIWC_POLICY, SIWC_REASONING_EFFORT, type SiwcReasoningEffort } from './siwc'

async function main() {
const options = gatewayOptions(process.argv.slice(2), process.env)
const directory = options.directory ? resolve(options.directory) : mkdtempSync(join(tmpdir(), 'pyrualean-model-'))
const ledger = openSync(join(directory, 'requests.jsonl'), 'wx', 0o600)
chmodSync(directory, 0o700)
const bearer = randomBytes(32).toString('hex')
const expectedAuthorization = Buffer.from(`Bearer ${bearer}`)
const tokenFile = join(directory, 'bearer.token')
writeFileSync(tokenFile, bearer, { flag: 'wx', mode: 0o600 })
const record = (value: unknown) => appendFileSync(ledger, JSON.stringify(value) + '\n')
const gatewaySessionId = randomUUID()
record({ type: 'gateway-session', schema: 'pyrualean-gateway-session-v1', gateway_session_id: gatewaySessionId })
// Never persist native log context: it can contain account/credential identifiers.
setLogForwarder({
  emit(event) { record({ type: 'omp-log', at: event.timestamp.toISOString(), level: event.level }) },
  flush() {},
})
const useSiwc = options.mainModel === SIWC_MAIN_SELECTOR
const useOpenAi = options.mainModel === OPENAI_MAIN_SELECTOR
if (useSiwc) {
  await registerSiwcOAuth()
}
if (useSiwc || useOpenAi) {
  // Native Responses chaining must not truncate input or collide across forked prewrite/code-evo sessions.
  // This process serves one main route; Decisions does not use Responses state.
  process.env.PI_OPENAI_STATEFUL = '0'
}
const settings = await Settings.loadReadOnly({ cwd: directory })
const storage = await discoverAuthStorage(undefined, { settings, retryUnreachableBroker: false })
const registry = new ModelRegistry(storage, undefined, {
  settings, ignoreLocalModelConfig: true, cacheDbPath: join(directory, 'catalog.db'),
})
await registry.refresh('offline')
const selector = options.mainModel
const mainAuthProvider = useSiwc ? SIWC_POLICY.credential_namespace : useOpenAi ? 'openai' : 'openai-codex'
const model = useSiwc ? siwcModel(registry.find('openai-codex', 'gpt-6-astra')) :
  registry.getAvailableForProviders(new Set([useOpenAi ? 'openai' : 'openai-codex']))
    .find(candidate => `${candidate.provider}/${candidate.id}` === selector)
if (!model || !model.input.includes('image')) throw new GatewayError(503, 'main_vision_route_unavailable')
if (useOpenAi && model.api !== 'openai-responses') throw new GatewayError(503, 'main_openai_responses_required')
if (!useSiwc && !useOpenAi && model.api !== 'openai-codex-responses') throw new GatewayError(503, 'main_non_sg_codex_required')
const mainEvidence = useSiwc ? siwcEvidence(options.codeEvolutionLow) : {
  code_evolution_low: false,
  main_reasoning_effort: SIWC_REASONING_EFFORT,
  main_reasoning_efforts: [SIWC_REASONING_EFFORT],
  main_auth_provider: mainAuthProvider,
  main_api: model.api,
}
// getAll() excludes judge models; resolve the pinned Decisions catalog row directly.
const decisions = createDecisionsRoute({
  storage, model: registry.find('openai', 'gpt-6-luna-decisions'),
  providerModels: provider => registry.getProviderModels(provider),
  authProvider: options.authProvider, authOrigin: options.authOrigin, record,
})
if (options.probe) await decisions.probe()
record({ type: 'decisions-route', ...decisions.snapshot() })
if (!decisions.available() && !options.allowChatOnly) {
  console.error(JSON.stringify({ ready: false, ...decisions.snapshot() }))
  storage.close()
  closeSync(ledger)
  throw new GatewayError(503, 'decisions_unavailable_use_verified_auth_or_explicit_allow_chat_only')
}
// Keep all generation attempts at the supported fetch boundary. Native websocket
// recovery bypasses fetch; this model-local override does not touch auth or schema.
const chatModel = useOpenAi
  ? { ...model, preferWebsockets: false, compat: { ...model.compat, statefulResponses: false, storeResponses: false } }
  : { ...model, preferWebsockets: false }
const chatTransport = createChatTransport()
const siwcTransport = useSiwc ? createSiwcTransport(storage) : undefined
const router = createAuthGatewayRouter({
  storage: siwcTransport?.storage ?? storage,
  resolveModel: id => id === selector ? chatModel : undefined,
  listModels: () => [chatModel],
  fetch: siwcTransport?.fetch ?? chatTransport.fetch,
})
const prices = model.cost
const billingMode = useOpenAi ? 'openai-api-key' : 'codex-subscription'
const billing = useOpenAi ? {
  source: 'omp-catalog-19.2.0', mode: billingMode, actual_charge_usd: null,
  subscription_allocation_usd: null, catalog_usd_per_million_tokens: prices,
  note: 'Catalog-equivalent token estimate billed to the configured official OpenAI API key.',
} : {
  source: 'omp-catalog-19.2.0', mode: billingMode, actual_charge_usd: null,
  subscription_allocation_usd: null, catalog_usd_per_million_tokens: prices,
  note: 'Catalog-equivalent token price is not a subscription invoice or an incremental API charge.',
}
const active = new Set<AbortController>()
const episodeRootSessions = new Map<string, string>()

const chatTransportPolicy = Object.freeze({
  ...CHAT_TRANSPORT_POLICY,
  max_dispatches: 1 + DEFAULT_MAIN_BACKOFF_POLICY.maxRetries,
  retry_policy: 'pre_response_backoff_only',
  pre_response_backoff: {
    main: DEFAULT_MAIN_BACKOFF_POLICY,
    prewrite: DEFAULT_PREWRITE_BACKOFF_POLICY,
  },
})

const server = Bun.serve({
  hostname: '127.0.0.1', port: 0, idleTimeout: 255, maxRequestBodySize: MAX_REQUEST_BODY_BYTES,
  error() { return gatewayError(new GatewayError(502, 'gateway_request_failed')) },
  async fetch(request, bunServer): Promise<Response> {
    const path = new URL(request.url).pathname
    if (request.method === 'GET' && path === '/healthz') return Response.json({ ready: true, gateway_session_id: gatewaySessionId, model: selector, billing, ...mainEvidence,
      chat_transport: chatTransportPolicy,
      decisions_url: `http://127.0.0.1:${server.port}/v1/decisions`, ...decisions.snapshot() }, { headers: { 'cache-control': 'no-store' } })
    const denied = guardRequest(request, expectedAuthorization)
    if (denied) return denied
    if (request.method === 'GET' && path === '/v1/models') {
      const listed = await router.route(request, 'local-dsh')
      if (!listed.ok) return listed
      const body = await listed.json()
      if (decisions.available()) body.data.push({ id: DECISIONS_SELECTOR, object: 'model', owned_by: 'openai' })
      return Response.json(body, { headers: { 'cache-control': 'no-store', 'x-pyrua-gateway-session': gatewaySessionId } })
    }
    if (path === '/v1/decisions') return decisions.route(request)
    bunServer.timeout(request, 900)
    let body: any
    try { body = await readJsonBody(request) } catch (error) { return gatewayError(error) }
    if (body?.model !== selector || !Array.isArray(body.messages)) return gatewayError(new GatewayError(400, 'invalid_chat_request'))
    let effort: SiwcReasoningEffort = SIWC_REASONING_EFFORT
    try {
      const cacheSession = resolveSiwcCacheSession(gatewaySessionId, request.headers, body, episodeRootSessions)
      effort = useSiwc
        ? prepareSiwcChat(body, cacheSession, request.headers, options.codeEvolutionLow)
        : prepareCodexChat(body, cacheSession, request.headers)
    }
    catch (error) { return gatewayError(error) }
    const id = randomUUID()
    const started = Date.now()
    const attribution = requestAttribution(request.headers)
    const isPrewrite = attribution['x-pyrua-role'] === 'system1-prewrite'
    const controller = new AbortController()
    const attempt = createChatAttempt(controller, isPrewrite ? DEFAULT_PREWRITE_BACKOFF_POLICY : DEFAULT_MAIN_BACKOFF_POLICY)
    const wire = useSiwc ? createSiwcWireReceipt() : undefined
    active.add(controller)
    const signal = AbortSignal.any([request.signal, controller.signal, AbortSignal.timeout(isPrewrite ? 300_000 : 900_000)])
    const images = (body.messages ?? []).flatMap((message: any) => Array.isArray(message?.content) ? message.content : [])
      .filter((block: any) => block?.type === 'image_url').length
    record({ type: 'request', id, started_at: new Date(started).toISOString(), model: selector, images, stream: body.stream === true,
      main_reasoning_effort: effort,
      main_auth_provider: mainAuthProvider,
      main_api: model.api,
      code_evolution_low: useSiwc ? options.codeEvolutionLow : false,
      attribution })
    let usage: any = null
    let responseId: string | null = null
    let toolDeltas = 0
    let firstToolDeltaAt: number | null = null
    let firstChunkAt: number | null = null
    let finished = false
    const finish = (status: string, httpStatus: number) => {
      if (finished) return
      finished = true
      if (wire && status === 'completed' && wire.response_status !== 'completed') status = 'incomplete-stream'
      if (wire && status !== 'completed') recordSiwcFailure(wire)
      active.delete(controller)
      record({ type: 'result', id, response_id: responseId, status, http_status: httpStatus,
        transport: attempt.snapshot(), ...(wire ? { main_reasoning_effort: wire.reasoning_effort, wire } : {}),
        elapsed_ms: Date.now() - started, rate_limit_backoff_ms: attempt.backoffMs(),
        first_chunk_ms: firstChunkAt === null ? null : firstChunkAt - started,
        first_tool_delta_ms: firstToolDeltaAt === null ? null : firstToolDeltaAt - started,
        tool_argument_deltas: toolDeltas, usage, usage_source: usage === null ? null : 'omp-provider-response',
        api_equivalent_usd: catalogEquivalentUsd(usage, prices), actual_charge_usd: null, billing_mode: billingMode })
    }
    const observe = (data: any) => {
      responseId = safeId(typeof data.id === 'string' ? data.id : null) ?? responseId
      if (data.usage != null) usage = observedUsage(data.usage)
      for (const choice of data.choices ?? []) for (const call of choice.delta?.tool_calls ?? []) {
        if (typeof call.function?.arguments === 'string' && call.function.arguments.length) {
          toolDeltas++
          firstToolDeltaAt ??= Date.now()
        }
      }
    }
    try {
      // Request usage; do not synthesize or zero-fill counters if upstream omits them.
      if (body.stream === true) body.stream_options = { ...body.stream_options, include_usage: true }
      const routeChat = () => router.route(new Request(request.url, {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body), signal,
      }), 'local-dsh')
      const upstream = siwcTransport && wire ? await siwcTransport.run(attempt, wire, effort, routeChat) :
        await chatTransport.run(attempt, routeChat)
      if (attempt.retryBlocked()) {
        await upstream.body?.cancel().catch(() => {})
        finish('retry-blocked', 502)
        return gatewayError(new GatewayError(502, 'chat_retry_blocked'), id)
      }
      // Never forward native error bodies or provider/account-bearing headers.
      const headers = new Headers({ 'content-type': upstream.headers.get('content-type') ?? 'application/json',
        'x-request-id': id, 'x-pyrua-billing-mode': billingMode, 'cache-control': 'no-store' })
      if (!upstream.ok) {
        await upstream.body?.cancel().catch(() => {})
        finish('provider-error', upstream.status)
        return gatewayError(new GatewayError(upstream.status, 'chat_upstream_failed'), id)
      }
      if (!upstream.body) { finish('empty-response', upstream.status); return gatewayError(new GatewayError(502, 'chat_empty_response'), id) }
      if (!upstream.headers.get('content-type')?.includes('text/event-stream')) {
        const value = await readJsonBody(upstream)
        if (!value || typeof value !== 'object' || 'error' in value || (wire && wire.response_status !== 'completed')) {
          if (wire) recordSiwcFailure(wire, value && typeof value === 'object' && 'error' in value ? value.error : undefined)
          finish('provider-error', 502)
          return gatewayError(new GatewayError(502, 'chat_upstream_failed'), id)
        }
        suppressUnknownUsage(value)
        observe(value)
        finish('completed', upstream.status)
        return Response.json(value, { status: upstream.status, headers })
      }
      let doneSeen = false
      let errorSeen = false
      headers.delete('content-length')
      const reader = upstream.body.pipeThrough(cleanChatErrors(wire ? code => recordSiwcFailure(wire, { code }) : undefined)).pipeThrough(chatUsageStream((value: any) => {
        errorSeen ||= value.error != null
        observe(value)
      }, () => { doneSeen = true })).getReader()
      const stream = chatResponseStream(reader, {
        signal, attempt, keepaliveIntervalMs: 15_000,
        onEnd(status) {
          finish(status === 'end' ? errorSeen ? 'provider-error' : doneSeen ? 'completed' : 'incomplete-stream' : status, upstream.status)
        },
        onChunk() { firstChunkAt ??= Date.now() },
        onCancel() { controller.abort() },
      })
      return new Response(stream, { status: upstream.status, headers })
    } catch (error) {
      if (wire) recordSiwcFailure(wire, error)
      if (attempt.retryBlocked()) {
        finish('retry-blocked', 502)
        return gatewayError(new GatewayError(502, 'chat_retry_blocked'), id)
      }
      finish(signal.aborted ? 'aborted' : 'gateway-error', signal.aborted ? 499 : 502)
      return Response.json({ error: { message: 'Native OMP request failed; inspect request status in the private ledger.', request_id: id } }, { status: signal.aborted ? 499 : 502 })
    }
  },
})
const ready = { base_url: `http://127.0.0.1:${server.port}/v1`, gateway_session_id: gatewaySessionId, model: selector, ...mainEvidence,
  token_file: tokenFile, pid: process.pid, directory, ledger: join(directory, 'requests.jsonl'),
  chat_transport: chatTransportPolicy,
  omp_version: '19.2.0', input: model.input, context_window: model.contextWindow, max_tokens: model.maxTokens, billing,
  decisions_url: `http://127.0.0.1:${server.port}/v1/decisions`, ...decisions.snapshot() }
writeFileSync(join(directory, 'ready.json'), JSON.stringify(ready, null, 2) + '\n', { flag: 'wx', mode: 0o600 })
console.log(JSON.stringify({ ready: true, ...ready }))
async function close() {
  decisions.close()
  for (const controller of active) controller.abort()
  await server.stop(true)
  router.close()
  storage.close()
  closeSync(ledger)
  process.exit(0)
}
process.once('SIGTERM', close)
process.once('SIGINT', close)
}
await main().catch(error => {
  // Discovery/refresh errors can carry native context. Never print the thrown value.
  console.error(JSON.stringify({ ready: false, code: error instanceof GatewayError ? error.code : 'gateway_startup_failed' }))
  process.exit(1)
})
