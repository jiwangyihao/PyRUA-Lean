// Run with: bun gateway.ts [new-private-output-directory]
// OMP owns OAuth lookup/refresh and provider codecs; DSH owns the agent/tool loop.
import { appendFileSync, chmodSync, closeSync, mkdtempSync, openSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve, join } from 'node:path'
import { randomBytes, randomUUID, timingSafeEqual } from 'node:crypto'
import { createAuthGatewayRouter } from '@oh-my-pi/pi-ai/auth-gateway'
import { ModelRegistry } from '@oh-my-pi/pi-coding-agent/config/model-registry'
import { Settings } from '@oh-my-pi/pi-coding-agent/config/settings'
import { discoverAuthStorage } from '@oh-my-pi/pi-coding-agent/session/auth-broker-config'
import { setLogForwarder } from '@oh-my-pi/pi-utils/logger'
import { observedUsage, catalogEquivalentUsd, suppressUnknownUsage, chatUsageStream } from './usage.mjs'

const directory = process.argv[2] ? resolve(process.argv[2]) : mkdtempSync(join(tmpdir(), 'pyrualean-model-'))
const ledger = openSync(join(directory, 'requests.jsonl'), 'wx', 0o600)
chmodSync(directory, 0o700)
const bearer = randomBytes(32).toString('hex')
const expectedAuthorization = Buffer.from(`Bearer ${bearer}`)
const tokenFile = join(directory, 'bearer.token')
writeFileSync(tokenFile, bearer, { flag: 'wx', mode: 0o600 })
const record = (value: unknown) => appendFileSync(ledger, JSON.stringify(value) + '\n')
// Never persist native log context: it can contain account/credential identifiers.
setLogForwarder({
  emit(event) { record({ type: 'omp-log', at: event.timestamp.toISOString(), level: event.level }) },
  flush() {},
})
const settings = await Settings.loadReadOnly({ cwd: directory })
const storage = await discoverAuthStorage(undefined, { settings, retryUnreachableBroker: false })
const registry = new ModelRegistry(storage, undefined, {
  settings, ignoreLocalModelConfig: true, cacheDbPath: join(directory, 'catalog.db'),
})
await registry.refresh('offline')
const selector = 'openai-codex/gpt-6-astra'
const model = registry.getAvailableForProviders(new Set(['openai-codex']))
  .find(candidate => `${candidate.provider}/${candidate.id}` === selector)
if (!model || !model.input.includes('image')) throw new Error('OMP GPT-6 Astra vision route is unavailable')
const router = createAuthGatewayRouter({
  storage,
  resolveModel: id => id === selector ? model : undefined,
  listModels: () => [model],
})
const prices = model.cost
const billing = {
  source: 'omp-catalog-19.2.0', mode: 'codex-subscription', actual_charge_usd: null,
  subscription_allocation_usd: null, catalog_usd_per_million_tokens: prices,
  note: 'Catalog-equivalent token price is not a subscription invoice or an incremental API charge.',
}
const active = new Set<AbortController>()
const safeId = (value: string | null) => value && /^[\w.:/-]{1,200}$/.test(value) ? value : null

const server = Bun.serve({
  hostname: '127.0.0.1', port: 0, idleTimeout: 255, maxRequestBodySize: 32 * 1024 * 1024,
  async fetch(request) {
    const path = new URL(request.url).pathname
    if (request.method === 'GET' && path === '/healthz') return Response.json({ ready: true, model: selector, billing })
    const suppliedAuthorization = Buffer.from(request.headers.get('authorization') ?? '')
    if (suppliedAuthorization.length !== expectedAuthorization.length || !timingSafeEqual(suppliedAuthorization, expectedAuthorization)) {
      return new Response('Unauthorized', { status: 401 })
    }
    if (request.method === 'GET' && path === '/v1/models') return router.route(request, 'local-dsh')
    // No broker/account/usage administration or arbitrary upstream destinations are exposed.
    if (request.method !== 'POST' || path !== '/v1/chat/completions') return new Response('Not found', { status: 404 })
    if (request.headers.has('origin')) return new Response('Browser access is not allowed', { status: 403 })
    let body: any
    try { body = await request.json() } catch { return new Response('Invalid JSON', { status: 400 }) }
    if (body?.model !== selector) return new Response('Only the configured Codex model is allowed', { status: 400 })
    const id = randomUUID()
    const started = Date.now()
    const controller = new AbortController()
    active.add(controller)
    const signal = AbortSignal.any([request.signal, controller.signal, AbortSignal.timeout(300_000)])
    const attribution = Object.fromEntries([
      'x-pyrua-episode', 'x-pyrua-role', 'x-pyrua-request-id',
      'x-dsh-session-id', 'x-dsh-agent-id', 'x-dsh-request-id',
    ].map(key => [key, safeId(request.headers.get(key))]).filter(([, value]) => value !== null))
    const images = (body.messages ?? []).flatMap((message: any) => Array.isArray(message.content) ? message.content : [])
      .filter((block: any) => block.type === 'image_url').length
    record({ type: 'request', id, started_at: new Date(started).toISOString(), model: selector, images, stream: body.stream === true, attribution })
    let usage: any = null
    let responseId: string | null = null
    let toolDeltas = 0
    let firstToolDeltaAt: number | null = null
    let firstChunkAt: number | null = null
    let finished = false
    const finish = (status: string, httpStatus: number) => {
      if (finished) return
      finished = true
      active.delete(controller)
      record({ type: 'result', id, response_id: responseId, status, http_status: httpStatus,
        elapsed_ms: Date.now() - started, first_chunk_ms: firstChunkAt === null ? null : firstChunkAt - started,
        first_tool_delta_ms: firstToolDeltaAt === null ? null : firstToolDeltaAt - started,
        tool_argument_deltas: toolDeltas, usage, usage_source: usage === null ? null : 'omp-provider-response',
        api_equivalent_usd: catalogEquivalentUsd(usage, prices), actual_charge_usd: null, billing_mode: 'codex-subscription' })
    }
    const observe = (data: any) => {
      if (typeof data.id === 'string') responseId = data.id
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
      const upstream = await router.route(new Request(request.url, {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body), signal,
      }), 'local-dsh')
      const headers = new Headers(upstream.headers)
      headers.set('x-request-id', id)
      headers.set('x-pyrua-billing-mode', 'codex-subscription')
      headers.delete('x-litellm-response-cost') // Not an actual subscription charge.
      if (!upstream.body) { finish('empty-response', upstream.status); return new Response(null, { status: upstream.status, headers }) }
      if (!upstream.headers.get('content-type')?.includes('text/event-stream')) {
        let bytes = await upstream.arrayBuffer()
        try {
          const value = JSON.parse(new TextDecoder().decode(bytes))
          if (suppressUnknownUsage(value)) {
            bytes = new TextEncoder().encode(JSON.stringify(value)).buffer
            headers.delete('content-length')
          }
          observe(value)
        } catch { /* Preserve non-JSON provider errors. */ }
        finish(upstream.ok ? 'completed' : 'provider-error', upstream.status)
        return new Response(bytes, { status: upstream.status, headers })
      }
      let doneSeen = false
      let errorSeen = false
      headers.delete('content-length')
      const reader = upstream.body.pipeThrough(chatUsageStream((value: any) => {
        errorSeen ||= value.error != null
        observe(value)
      }, () => { doneSeen = true })).getReader()
      const stream = new ReadableStream<Uint8Array>({
        async pull(output) {
          try {
            const next = await reader.read()
            if (next.done) {
              finish(errorSeen ? 'provider-error' : doneSeen ? 'completed' : 'incomplete-stream', upstream.status)
              output.close()
              return
            }
            firstChunkAt ??= Date.now()
            output.enqueue(next.value) // Real deltas pass through without response-wide buffering.
          } catch (error) {
            finish(signal.aborted ? 'aborted' : 'stream-error', upstream.status)
            controller.abort()
            output.error(error)
          }
        },
        async cancel(reason) {
          controller.abort(reason)
          finish('cancelled', upstream.status)
          await reader.cancel(reason)
        },
      })
      return new Response(stream, { status: upstream.status, headers })
    } catch {
      finish(signal.aborted ? 'aborted' : 'gateway-error', signal.aborted ? 499 : 502)
      return Response.json({ error: { message: 'Native OMP request failed; inspect request status in the private ledger.', request_id: id } }, { status: signal.aborted ? 499 : 502 })
    }
  },
})
const ready = { base_url: `http://127.0.0.1:${server.port}/v1`, model: selector,
  token_file: tokenFile, pid: process.pid, directory, ledger: join(directory, 'requests.jsonl'),
  omp_version: '19.2.0', input: model.input, context_window: model.contextWindow, max_tokens: model.maxTokens, billing }
writeFileSync(join(directory, 'ready.json'), JSON.stringify(ready, null, 2) + '\n', { flag: 'wx', mode: 0o600 })
console.log(JSON.stringify({ ready: true, ...ready }))
async function close() {
  for (const controller of active) controller.abort()
  await server.stop(true)
  router.close()
  storage.close()
  closeSync(ledger)
  process.exit(0)
}
process.once('SIGTERM', close)
process.once('SIGINT', close)
