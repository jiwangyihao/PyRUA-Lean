import { randomUUID } from 'node:crypto'
import type { Model } from '@oh-my-pi/pi-ai'
import type { AuthSource } from '@oh-my-pi/pi-ai/auth/types'
import type { FetchImpl } from '@oh-my-pi/pi-utils'
import { withAuth, type ApiKeyResolver } from '@oh-my-pi/pi-ai/auth-retry'
import { buildGatewayApiKeyResolver, resolveGatewayApiKey, type AuthGatewayCredentialOptions } from '@oh-my-pi/pi-ai/auth-gateway'
import { ProviderHttpError } from '@oh-my-pi/pi-ai/error'
import { getRetryAfterMsFromHeaders } from '@oh-my-pi/pi-ai/utils/retry-after'
import { attribution, GatewayError, gatewayError, readJsonBody, sessionCacheKey } from './gateway-policy'
import {
  DECISIONS_BASE_URL, DECISIONS_BILLING_MODE, DECISIONS_LIMITS, DECISIONS_MODEL, DECISIONS_SELECTOR,
  decisionsCost, decisionsResponse, decisionsUsage, validateDecisionsBody, type DecisionsBody, type DecisionsUsage,
} from './decisions-wire'
import { decisionsWireContext } from './decisions-evidence'

interface ProviderFacts {
  provider: string
  source?: AuthSource
  baseUrls: readonly string[]
}
interface Candidate {
  provider: string
  auth_kind: 'api_key' | 'oauth'
  audience_verification: 'catalog' | 'operator'
}
interface CandidateDiagnostic {
  provider: string
  auth_kind: string | null
  status: 'eligible' | 'no_concrete_stored_auth' | 'unverified_audience' | 'audience_mismatch'
  audience_verification: 'catalog' | 'operator' | null
}

export function officialDecisionsBaseUrl(value: string) {
  try {
    const url = new URL(value)
    return url.origin === 'https://api.openai.com' && !url.username && !url.password &&
      !url.search && !url.hash && (url.pathname === '/v1' || url.pathname === '/v1/')
  } catch { return false }
}

// An OpenAI-looking alias is NOT an audience proof. Explicit origin binding is
// the operator's authorization, and cannot override contradictory catalog facts.
export function selectDecisionsCandidates(facts: ProviderFacts[], override?: string, authorizedOrigin?: string) {
  const candidates: Candidate[] = [], diagnostics: CandidateDiagnostic[] = []
  for (const fact of facts) {
    if (override && fact.provider !== override) continue
    const { source } = fact
    let proof: Candidate['audience_verification'] | null = null
    let status: CandidateDiagnostic['status'] = 'eligible'
    if (fact.baseUrls.length && fact.baseUrls.some(url => !officialDecisionsBaseUrl(url))) status = 'audience_mismatch'
    else if (fact.baseUrls.length) proof = 'catalog'
    else if (override === fact.provider && authorizedOrigin === 'https://api.openai.com') proof = 'operator'
    else status = 'unverified_audience'
    if (status === 'eligible' && (!source?.concrete || (source.kind !== 'api_key' && source.kind !== 'oauth'))) status = 'no_concrete_stored_auth'
    diagnostics.push({ provider: fact.provider, auth_kind: source?.kind ?? null, status, audience_verification: proof })
    if (status === 'eligible') candidates.push({ provider: fact.provider, auth_kind: source!.kind as Candidate['auth_kind'], audience_verification: proof! })
  }
  // OMP still selects/refreshes/rotates accounts within each provider; prefer
  // stored API-key providers before OAuth providers without opening the pool.
  candidates.sort((left, right) => Number(left.auth_kind === 'oauth') - Number(right.auth_kind === 'oauth'))
  return { candidates, diagnostics }
}

export interface DecisionsRouteOptions {
  storage: AuthGatewayCredentialOptions['storage']
  model: Model | undefined
  providerModels: (provider: string) => readonly Model[]
  authProvider?: string
  authOrigin?: string
  record: (value: unknown) => void
  fetchImpl?: FetchImpl
  sleep?: (milliseconds: number, signal: AbortSignal) => Promise<void>
}

async function sleep(milliseconds: number, signal: AbortSignal) {
  signal.throwIfAborted()
  const { promise, resolve, reject } = Promise.withResolvers<void>()
  const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve() }, milliseconds)
  const abort = () => { clearTimeout(timer); reject(new GatewayError(499, 'request_aborted')) }
  signal.addEventListener('abort', abort, { once: true })
  await promise
}

export function createDecisionsRoute(options: DecisionsRouteOptions) {
  const model = options.model
  const validModel = model?.provider === 'openai' && model.id === 'gpt-6-luna-decisions' &&
    model.api === 'openai-decisions' && model.requestModelId === DECISIONS_MODEL &&
    officialDecisionsBaseUrl(model.baseUrl) && model.input.includes('image')
  const providerIds = options.authProvider ? [options.authProvider] : ['openai', 'openai-sg', 'openai-siwc-sg']
  const selection = selectDecisionsCandidates(providerIds.map(provider => ({
    provider, source: options.storage.keys.source(provider, { env: 'aliases' }),
    baseUrls: options.providerModels(provider).map(candidate => candidate.baseUrl),
  })), options.authProvider, options.authOrigin)
  const candidates = validModel ? selection.candidates : []
  let bound = candidates[0]?.provider ?? null
  let availability: 'unavailable' | 'unprobed' | 'available' = candidates.length ? 'unprobed' : 'unavailable'
  let probe: { status: 'not_requested' | 'passed' | 'failed'; http_status?: number; elapsed_ms?: number } = { status: 'not_requested' }
  let lastFailure: { code: string; http_status: number } | null = null
  const active = new Set<AbortController>()
  const snapshot = () => ({
    decisions_model: DECISIONS_SELECTOR, decisions_auth_provider: bound,
    decisions_status: availability, decisions_probe: { ...probe }, decisions_last_error: lastFailure,
    decisions_auth_candidates: selection.diagnostics,
    decisions_model_verified: Boolean(validModel), decisions_limits: DECISIONS_LIMITS,
    decisions_billing: {
      mode: DECISIONS_BILLING_MODE, source: 'omp-catalog-19.2.0',
      catalog_usd_per_million_tokens: validModel ? model!.cost : null,
      actual_charge_usd: null, cache_tariff: 'zero_catalog_cache_rate_is_not_verified_free_input',
    },
  })
  const available = () => availability !== 'unavailable'

  async function dispatch(body: DecisionsBody, signal: AbortSignal, sessionId: string, attempt: (provider: string, status: number) => void) {
    if (!model || !candidates.length) throw new GatewayError(503, 'decisions_unavailable')
    const serialized = JSON.stringify(body)
    for (const candidate of candidates) {
      signal.throwIfAborted()
      // Recheck source metadata on every request. Never quietly switch to an
      // environment/config override after the startup audience decision.
      const source = options.storage.keys.source(candidate.provider, { env: 'aliases' })
      if (!source?.concrete || (source.kind !== 'api_key' && source.kind !== 'oauth')) continue
      const authModel: Model = { ...model, provider: candidate.provider, baseUrl: DECISIONS_BASE_URL }
      const credentials = { storage: options.storage }
      const initialKey = await resolveGatewayApiKey(credentials, authModel, sessionId, signal, 'local-dsh')
      if ('status' in initialKey) {
        attempt(candidate.provider, initialKey.status)
        if (initialKey.status === 401 || initialKey.status === 403) continue
        throw new GatewayError(503, 'decisions_auth_unavailable')
      }
      if (!Number.isSafeInteger(initialKey.credentialId)) continue
      const nativeResolver = buildGatewayApiKeyResolver(credentials, authModel, sessionId, initialKey, signal, 'openai-decisions', 'local-dsh')
      const resolver: ApiKeyResolver = async context => {
        const resolved = await nativeResolver(context)
        // An env/config fallback has no stored credential provenance, including
        // when it appears during refresh/rotation rather than initial selection.
        return resolved && typeof resolved === 'object' && Number.isSafeInteger(resolved.credentialId) ? resolved : undefined
      }
      try {
        const payload = await withAuth(resolver, async key => {
          for (let retry = 0; ; retry++) {
            signal.throwIfAborted()
            const current = options.storage.keys.source(candidate.provider, { env: 'aliases' })
            if (!current?.concrete || (current.kind !== 'api_key' && current.kind !== 'oauth')) throw new GatewayError(503, 'decisions_auth_unavailable')
            let response: Response
            try {
              response = await (options.fetchImpl ?? fetch)(`${DECISIONS_BASE_URL}/decisions`, {
                method: 'POST', redirect: 'error', signal,
                headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json', accept: 'application/json' },
                body: serialized,
              })
            } catch {
              if (signal.aborted) throw new GatewayError(499, 'request_aborted')
              if (retry >= 2) throw new GatewayError(502, 'decisions_transport_failed')
              await (options.sleep ?? sleep)(Math.min(5000, 500 * 2 ** retry), signal)
              continue
            }
            attempt(candidate.provider, response.status)
            if (response.ok) {
              try { return await readJsonBody(response, 1024 * 1024) }
              catch { throw new GatewayError(502, 'invalid_decisions_response') }
            }
            // Never read or retain an error body, redirect location, arbitrary
            // upstream headers, or account metadata in an exception/log/response.
            const retryMs = getRetryAfterMsFromHeaders(response.headers)
            await response.body?.cancel().catch(() => {})
            const transient = response.status === 408 || response.status === 429 || response.status >= 500
            if (transient && retry < 2) {
              await (options.sleep ?? sleep)(Math.min(5000, retryMs ?? 500 * 2 ** retry), signal)
              continue
            }
            const headers = new Headers()
            if (retryMs !== undefined && Number.isFinite(retryMs)) headers.set('retry-after-ms', String(Math.min(5000, Math.max(0, retryMs))))
            throw new ProviderHttpError('Decisions upstream request failed', response.status, { headers })
          }
        }, { signal, isAuthError: error => error instanceof ProviderHttpError && [401, 403, 429].includes(error.status) })
        bound = candidate.provider
        return payload
      } catch (error) {
        if (signal.aborted) throw new GatewayError(499, 'request_aborted')
        if (error instanceof ProviderHttpError && [401, 403].includes(error.status)) continue
        if (error instanceof GatewayError) throw error
        throw new GatewayError(error instanceof ProviderHttpError && error.status === 429 ? 429 : 502, 'decisions_upstream_failed')
      }
    }
    throw new GatewayError(503, 'decisions_auth_unavailable')
  }

  async function route(request: Request) {
    const started = Date.now(), id = randomUUID(), tags = attribution(request.headers)
    if (request.signal.aborted) return gatewayError(new GatewayError(499, 'request_aborted'), id)
    let validated: { body: DecisionsBody; images: number }
    try { validated = validateDecisionsBody(await readJsonBody(request), tags['x-dsh-session-id']) }
    catch (error) { return gatewayError(request.signal.aborted ? new GatewayError(499, 'request_aborted') : error, id) }
    const { body, images } = validated
    const wireContext = decisionsWireContext(body.input)
    const controller = new AbortController()
    active.add(controller)
    const signal = AbortSignal.any([request.signal, controller.signal, AbortSignal.timeout(30_000)])
    options.record({ type: 'request', id, started_at: new Date(started).toISOString(), model: DECISIONS_SELECTOR,
      images, stream: false, attribution: tags, billing_mode: DECISIONS_BILLING_MODE, wire_context: wireContext })
    let attempts = 0, usage: DecisionsUsage | null = null, responseId: string | null = null
    let upstreamStatus: number | null = null
    let attemptedProvider: string | null = null
    const finish = (status: string, httpStatus: number) => options.record({
      type: 'result', id, response_id: responseId, status, http_status: httpStatus, upstream_http_status: upstreamStatus,
      elapsed_ms: Date.now() - started, model: DECISIONS_SELECTOR, images, attribution: tags,
      auth_provider: attemptedProvider, attempts, usage, usage_source: usage === null ? null : 'openai-platform-response',
      api_equivalent_usd: model ? decisionsCost(usage, model.cost) : null,
      actual_charge_usd: null, billing_mode: DECISIONS_BILLING_MODE,
    })
    try {
      const payload = await dispatch(body, signal, sessionCacheKey(tags['x-dsh-session-id'] ?? 'local-decisions'), (provider, status) => {
        attempts++; upstreamStatus = status; attemptedProvider = provider
        options.record({ type: 'decisions-attempt', id, provider, http_status: status, attempt: attempts })
      })
      // Preserve observed billing even if an otherwise successful response has
      // invalid/refused answers; usage is not a success indicator.
      if (payload !== null && typeof payload === 'object') usage = decisionsUsage((payload as { usage?: unknown }).usage)
      const response = decisionsResponse(payload, body.questions, model!.cost)
      responseId = response.id ?? null
      availability = 'available'; lastFailure = null
      finish('completed', 200)
      return Response.json(response, { headers: {
        'x-request-id': id, 'x-pyrua-billing-mode': DECISIONS_BILLING_MODE, 'cache-control': 'no-store',
      } })
    } catch (error) {
      const clean = signal.aborted ? new GatewayError(499, 'request_aborted')
        : error instanceof GatewayError ? error : new GatewayError(502, 'decisions_upstream_failed')
      lastFailure = { code: clean.code, http_status: clean.status }
      if (clean.status === 503) availability = 'unavailable'
      finish(clean.code, clean.status)
      return gatewayError(clean, id)
    } finally { active.delete(controller) }
  }

  async function runProbe() {
    const started = Date.now()
    const response = await route(new Request('http://127.0.0.1/v1/decisions', {
      method: 'POST', headers: { 'content-type': 'application/json', 'x-pyrua-role': 'decisions-probe' },
      body: JSON.stringify({ model: DECISIONS_MODEL, input: [{ role: 'user', content: 'A local transport permission check.' }],
        questions: [{ type: 'predicate', name: 'transport_check', instructions: 'Is this a transport permission check?' }] }),
    }))
    const result = await response.json()
    const passed = response.ok && result.answers?.[0]?.type === 'predicate'
    probe = { status: passed ? 'passed' : 'failed', http_status: response.status, elapsed_ms: Date.now() - started }
    if (!passed) availability = 'unavailable'
    return passed
  }

  return { route, snapshot, available, probe: runProbe, close() { for (const controller of active) controller.abort() } }
}
