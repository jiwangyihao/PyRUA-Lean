import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { getBundledModel } from '@oh-my-pi/pi-catalog/models'
import type { AuthApiKeyOptions, AuthSource } from '@oh-my-pi/pi-ai/auth/types'
import type { ResolvedApiKey } from '@oh-my-pi/pi-ai/auth-retry'
import { setLogForwarder } from '@oh-my-pi/pi-utils/logger'
import { createDecisionsRoute, officialDecisionsBaseUrl, selectDecisionsCandidates, type DecisionsRouteOptions } from './decisions-route'
import { DECISIONS_BASE_URL, DECISIONS_LIMITS, DECISIONS_MODEL, DECISIONS_SELECTOR, decisionsCost, decisionsResponse, decisionsUsage, validateDecisionsBody } from './decisions-wire'
import { decisionsWireContext } from './decisions-evidence'

// Only installed code/catalog plus in-memory synthetic storage/transport. This
// file never imports gateway.ts, discovers auth, or calls a network fetch.
setLogForwarder({ emit() {}, flush() {} })
const model = getBundledModel('openai', 'gpt-6-luna-decisions')
const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII='
const prices = { input: .1, output: 0, cacheRead: 0 }
const question = { type: 'predicate' as const, name: 'must_stop', instructions: 'Is there clear evidence of a physical failure?' }
const body = () => ({ model: DECISIONS_SELECTOR, input: [{ role: 'user', content: [{ type: 'input_text', text: 'Public observation' }, { type: 'input_image', image_url: png }] }], questions: [question] })
const payload = () => ({ id: 'decision-fixture', model: DECISIONS_MODEL, answers: [{ type: 'predicate', name: 'must_stop', probability: .1 }],
  usage: { input_tokens: 1000, output_tokens: 0, input_tokens_details: { cached_tokens: 0 }, total_tokens: 1000 } })
const request = (value: unknown = body(), signal?: AbortSignal) => new Request('http://127.0.0.1/v1/decisions', {
  method: 'POST', body: JSON.stringify(value), signal, headers: { 'content-type': 'application/json', 'x-pyrua-role': 'system1-monitor',
    'x-dsh-session-id': 'session-fixture', 'x-pyrua-request-id': 'inference-fixture', 'x-pyrua-episode': 'episode-fixture',
    'x-pyrua-context-sha256': 'untrusted-client-digest' },
})
function fixture(overrides: Partial<DecisionsRouteOptions> = {}) {
  const records: any[] = [], resolved: { provider: string; force: boolean }[] = []
  const storage = {
    keys: {
      source: (provider: string): AuthSource | undefined => provider === 'openai' ? { kind: 'api_key', concrete: true } : undefined,
      async getWithCredential(provider: string, _session?: string, options?: AuthApiKeyOptions): Promise<ResolvedApiKey> {
        resolved.push({ provider, force: options?.forceRefresh === true })
        return { apiKey: 'synthetic-test-bearer', credentialId: 1 }
      },
    },
    limits: { async rotate() { return { switched: false } } },
  } as unknown as DecisionsRouteOptions['storage']
  const route = createDecisionsRoute({ storage, model, providerModels: provider => provider === 'openai' ? [model] : [],
    record: value => records.push(value), fetchImpl: async () => Response.json(payload()), sleep: async () => {}, ...overrides })
  return { ...route, records, resolved, storage }
}

test('native multi-turn input, public tool history and images preserve structure/cache prefix', () => {
  const input = [
    { role: 'system', content: 'Original instructions' }, { role: 'developer', content: 'Safety constraints' },
    { role: 'user', content: [{ type: 'input_text', text: 'Original task' }, { type: 'input_image', image_url: png }] },
    { role: 'assistant', content: [{ type: 'output_text', text: 'Inspecting the scene', annotations: [] }] },
    { type: 'function_call', call_id: 'call-1', name: 'camera', arguments: '{}' },
    { type: 'function_call_output', call_id: 'call-1', output: [{ type: 'input_text', text: 'Camera result' }, { type: 'input_image', image_url: png }] },
    { role: 'assistant', content: 'Currently running public code: await tools.move({x:1})' },
    ...body().input,
  ]
  const original = JSON.stringify(input)
  const value = { ...body(), input, prompt_cache_key: 's1-session-fixture' }
  const checked = validateDecisionsBody(value)
  assert.equal(checked.body.model, DECISIONS_MODEL)
  assert.equal(checked.images, 3)
  assert.equal(checked.body.input, input)
  assert.equal(JSON.stringify(checked.body.input), original)
  assert.equal(checked.body.prompt_cache_key, value.prompt_cache_key)
  assert.equal(validateDecisionsBody(body(), 'session-1').body.prompt_cache_key, validateDecisionsBody(body(), 'session-1').body.prompt_cache_key)
})

test('wire evidence hashes actual ordered content and decoded images without exposing their contents', () => {
  const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
  const imageHash = hash(Buffer.from(png.split(',')[1], 'base64'))
  const input: Record<string, unknown>[] = [
    { role: 'system', content: 'Public system instructions' },
    { role: 'user', content: [{ type: 'input_text', text: 'Public image observation' }, { type: 'input_image', image_url: png, detail: 'high' }] },
    { type: 'function_call', name: 'run_code', call_id: 'call-fixture', arguments: '{"code":"await tools.move({x:1})"}' },
    { type: 'function_call_output', call_id: 'call-fixture', output: 'Public result' },
  ]
  // Independently authored canonical representation: every key is in sorted
  // order; image transport fields are replaced by MIME and decoded-byte hash.
  const normalized = [
    { content: 'Public system instructions', role: 'system' },
    { content: [{ text: 'Public image observation', type: 'input_text' }, { mimeType: 'image/png', sha256: imageHash, type: 'input_image' }], role: 'user' },
    { arguments: '{"code":"await tools.move({x:1})"}', call_id: 'call-fixture', name: 'run_code', type: 'function_call' },
    { call_id: 'call-fixture', output: 'Public result', type: 'function_call_output' },
  ]
  const evidence = decisionsWireContext(validateDecisionsBody({ ...body(), input }).body.input)
  assert.equal(evidence.schema, 'pyrualean-context-wire-v1')
  assert.equal(evidence.input_sha256, hash(JSON.stringify(normalized)))
  assert.deepEqual(evidence.items.map(item => item.sha256), normalized.map(item => hash(JSON.stringify(item))))
  assert.deepEqual(evidence.items[1].images, [{ mimeType: 'image/png', sha256: imageHash }])
  assert.equal(evidence.items[2].call_id, 'call-fixture')
  assert.equal(evidence.items[2].name, 'run_code')
  assert.deepEqual(decisionsWireContext(input.map(item => Object.fromEntries(Object.entries(item).reverse()))), evidence)
  assert.notEqual(decisionsWireContext([...input].reverse()).input_sha256, evidence.input_sha256)
  assert.notEqual(decisionsWireContext([{ ...input[0], content: 'Changed public instructions' }, ...input.slice(1)]).items[0].sha256, evidence.items[0].sha256)
  const serialized = JSON.stringify(evidence)
  for (const content of ['Public system instructions', 'Public image observation', 'Public result', 'await tools.move', 'base64', 'image_url']) {
    assert.equal(serialized.includes(content), false)
  }
})

test('request guard rejects bad model, body, questions, private reasoning, open calls and image bounds', () => {
  const bad: unknown[] = [null, [], { ...body(), model: 'openai-codex/gpt-6-astra' }, { ...body(), stream: true },
    { ...body(), input: [] }, { ...body(), questions: [] }, { ...body(), questions: [question, question] },
    { ...body(), questions: [{ ...question, instructions: '' }] }, { ...body(), prompt_cache_key: 'x'.repeat(257) },
    { ...body(), questions: [{ type: 'choice', name: 'fault', instructions: '?', choices: [{ value: 'same' }, { value: 'same' }] }] },
    { ...body(), input: [{ type: 'reasoning', summary: [], encrypted_content: 'untrusted' }] },
    { ...body(), input: [{ role: 'assistant', content: [{ type: 'reasoning', text: 'private' }] }] },
    { ...body(), input: [{ type: 'function_call', call_id: 'pending', name: 'run_code', arguments: '{}' }] },
    { ...body(), input: [{ type: 'function_call_output', call_id: 'missing', output: 'not real' }] },
    { ...body(), input: [{ role: 'user', content: [{ type: 'input_image', image_url: 'https://example.invalid/image.png' }] }] },
    { ...body(), input: [{ role: 'user', content: [{ type: 'input_image', image_url: 'data:image/png;base64,ZmFrZQ==' }] }] },
    { ...body(), input: [{ role: 'user', content: Array.from({ length: 129 }, () => ({ type: 'input_image', image_url: png })) }] },
    { ...body(), input: [{ role: 'user', content: 'x'.repeat(DECISIONS_LIMITS.textChars + 1) }] },
  ]
  for (const value of bad) assert.throws(() => validateDecisionsBody(value), { status: 400 })
  // The original 100000 x 1 header was only 100000 pixels, below the
  // 16 Mi-pixel cap. Exercise the actual area boundary, not a side limit.
  const imageAt = (width: number, height: number) => {
    const header = Buffer.from(png.split(',')[1], 'base64')
    header.writeUInt32BE(width, 16)
    header.writeUInt32BE(height, 20)
    return { type: 'input_image', image_url: `data:image/png;base64,${header.toString('base64')}` }
  }
  const withImages = (images: object[]) => ({ ...body(), input: [{ role: 'user', content: images }] })
  const atLimit = imageAt(4096, 4096)
  assert.equal(4096 * 4096, DECISIONS_LIMITS.imagePixels)
  assert.doesNotThrow(() => validateDecisionsBody(withImages([atLimit])))
  assert.throws(() => validateDecisionsBody(withImages([imageAt(4097, 4096)])), { status: 400 })
  const aggregateLimit = DECISIONS_LIMITS.totalImagePixels / DECISIONS_LIMITS.imagePixels
  assert.doesNotThrow(() => validateDecisionsBody(withImages(Array.from({ length: aggregateLimit }, () => atLimit))))
  assert.throws(() => validateDecisionsBody(withImages(Array.from({ length: aggregateLimit + 1 }, () => atLimit))), { status: 400 })
})

test('observed usage and cache-safe catalog prices never assume missing counters are free', () => {
  for (const value of [null, {}, { input_tokens: 0 }, { input_tokens: -1 }, { input_tokens: 10.5 },
    { input_tokens: 10, output_tokens: 1 }, { input_tokens: 10, input_tokens_details: { cached_tokens: 11 } },
    { input_tokens: 10, total_tokens: 11 }]) assert.equal(decisionsUsage(value), null)
  const usage = decisionsUsage(payload().usage)
  assert.equal(decisionsCost(usage, prices), .0001)
  assert.equal(decisionsCost(decisionsUsage({ input_tokens: 1000 }), prices), null)
  assert.equal(decisionsCost(decisionsUsage({ input_tokens: 1000, input_tokens_details: { cached_tokens: 500 } }), prices), null)
  assert.equal(decisionsCost(decisionsUsage({ input_tokens: 1000, input_tokens_details: { cached_tokens: 500 } }), { ...prices, cacheRead: .01 }), .000055)
  assert.deepEqual(decisionsUsage({ prompt_tokens: 10, completion_tokens: 0, prompt_tokens_details: { cached_tokens: 0 } }),
    { input_tokens: 10, output_tokens: 0, input_tokens_details: { cached_tokens: 0 } })
})

test('native answer validation rejects nonfinite, incomplete or contradictory responses; refusal text is stripped', () => {
  const choice = { type: 'choice' as const, name: 'fault', instructions: '?', choices: [{ value: 'none' }, { value: 'collision' }] }
  const answer = { type: 'choice', name: 'fault', choice: 'none', confidence: .9, probabilities: [{ value: 'none', probability: .9 }, { value: 'collision', probability: .1 }] }
  const response = decisionsResponse({ ...payload(), answers: [answer], unexpected: 'untrusted' }, [choice], prices)
  assert.deepEqual(response.answers, [answer])
  assert.deepEqual(response.cost, { amount: .0001, currency: 'USD' })
  assert.equal('unexpected' in response, false)
  for (const answers of [[], [answer, answer], [{ ...answer, choice: 'collision' }], [{ ...answer, confidence: Infinity }],
    [{ ...answer, probabilities: [{ value: 'none', probability: NaN }] }]]) {
    assert.throws(() => decisionsResponse({ ...payload(), answers }, [choice], prices), { status: 502 })
  }
  assert.throws(() => decisionsResponse({ ...payload(), answers: [{ type: 'predicate', name: 'must_stop', probability: -1 }] }, [question], prices), { status: 502 })
  assert.deepEqual(decisionsResponse({ ...payload(), answers: [{ type: 'refusal', name: 'must_stop', reason: 'untrusted body' }] }, [question], prices).answers,
    [{ type: 'refusal', name: 'must_stop' }])
})

test('origin and audience selection rejects proxy credentials, misleading names and env fallback', () => {
  for (const url of ['http://api.openai.com/v1', 'https://api.openai.com.evil.invalid/v1', 'https://user@api.openai.com/v1',
    'https://api.openai.com/v1?key=x', 'https://api.openai.com/v1#fragment', 'https://api.openai.com:444/v1', 'https://proxy.example.invalid/v1']) {
    assert.equal(officialDecisionsBaseUrl(url), false)
  }
  assert.equal(officialDecisionsBaseUrl(DECISIONS_BASE_URL), true)
  const key: AuthSource = { kind: 'api_key', concrete: true }
  const facts = [
    { provider: 'openai', source: { kind: 'oauth', concrete: true } as AuthSource, baseUrls: [DECISIONS_BASE_URL] },
    { provider: 'openai-sg', source: key, baseUrls: [] },
    { provider: 'openai-siwc-sg', source: key, baseUrls: ['https://proxy.example.invalid/v1'] },
    { provider: 'platform-key', source: key, baseUrls: [DECISIONS_BASE_URL] },
    { provider: 'environment-key', source: { kind: 'env', concrete: true } as AuthSource, baseUrls: [DECISIONS_BASE_URL] },
  ]
  const selection = selectDecisionsCandidates(facts)
  assert.deepEqual(selection.candidates.map(candidate => candidate.provider), ['platform-key', 'openai'])
  assert.equal(selection.diagnostics.find(row => row.provider === 'openai-sg')?.status, 'unverified_audience')
  assert.equal(selectDecisionsCandidates(facts, 'openai-sg').candidates.length, 0)
  assert.equal(selectDecisionsCandidates(facts, 'openai-sg', 'https://api.openai.com').candidates[0].audience_verification, 'operator')
  assert.equal(selectDecisionsCandidates(facts, 'openai-siwc-sg', 'https://api.openai.com').candidates.length, 0)
})

test('startup does not resolve credentials or bill; validated requests preserve input and account images/session/usage', async () => {
  let sends = 0
  let observedWireInput: Record<string, unknown>[] | undefined
  const fixtureValue = fixture({ fetchImpl: async (url, init) => {
    sends++
    assert.equal(String(url), `${DECISIONS_BASE_URL}/decisions`)
    assert.equal(init?.redirect, 'error')
    assert.deepEqual(Object.keys(init!.headers as object).sort(), ['accept', 'authorization', 'content-type'])
    assert.equal(new Headers(init!.headers).get('authorization'), 'Bearer synthetic-test-bearer')
    const forwarded = JSON.parse(init!.body as string)
    observedWireInput = forwarded.input
    assert.deepEqual(forwarded.input, body().input)
    assert.equal(forwarded.model, DECISIONS_MODEL)
    assert.match(forwarded.prompt_cache_key, /^s1-/)
    return Response.json({ ...payload(), secret_untrusted_extra: 'not forwarded' }, { headers: { 'x-upstream-private': 'not forwarded' } })
  } })
  assert.equal(sends, 0)
  assert.equal(fixtureValue.resolved.length, 0)
  assert.equal(fixtureValue.snapshot().decisions_status, 'unprobed')
  const response = await fixtureValue.route(request())
  assert.equal(response.status, 200)
  assert.equal(response.headers.has('x-upstream-private'), false)
  const result = await response.json()
  assert.equal('secret_untrusted_extra' in result, false)
  assert.equal(result.api_equivalent_usd, .0001)
  assert.ok(observedWireInput)
  const requestRow = fixtureValue.records.find(row => row.type === 'request')
  assert.deepEqual(requestRow.wire_context, decisionsWireContext(observedWireInput))
  assert.equal(requestRow.attribution['x-pyrua-request-id'], 'inference-fixture')
  assert.equal(requestRow.attribution['x-pyrua-episode'], 'episode-fixture')
  const ledger = fixtureValue.records.find(row => row.type === 'result')
  assert.equal(ledger.images, 1)
  assert.equal(ledger.attribution['x-dsh-session-id'], 'session-fixture')
  assert.equal(ledger.attribution['x-pyrua-role'], 'system1-monitor')
  assert.equal(ledger.billing_mode, 'openai-platform-decisions')
  assert.equal(ledger.actual_charge_usd, null)
  assert.equal(ledger.usage.input_tokens, 1000)
  assert.equal(ledger.attempts, 1)
  assert.ok(ledger.elapsed_ms >= 0)
  const serialized = JSON.stringify(fixtureValue.records)
  assert.equal(serialized.includes('synthetic-test-bearer'), false)
  assert.equal(serialized.includes('Public observation'), false)
  assert.equal(serialized.includes('base64'), false)
  assert.equal(serialized.includes('untrusted-client-digest'), false)
  assert.equal(fixtureValue.snapshot().decisions_status, 'available')
})

test('invalid requests and unsafe model/audience never reach credential lookup or fetch', async () => {
  let sends = 0
  const value = fixture({ fetchImpl: async () => { sends++; throw new Error('must not run') } })
  assert.equal((await value.route(request({ ...body(), model: 'unapproved' }))).status, 400)
  assert.equal(value.resolved.length, 0)
  assert.equal(sends, 0)
  const unsafe = fixture({ model: { ...model, baseUrl: 'https://proxy.example.invalid/v1' }, fetchImpl: async () => { sends++; throw new Error('must not run') } })
  assert.equal(unsafe.available(), false)
  assert.equal((await unsafe.route(request())).status, 503)
  assert.equal(unsafe.resolved.length, 0)
  assert.equal(sends, 0)
  const unbound = fixture({ authProvider: 'openai-sg', fetchImpl: async () => { sends++; throw new Error('must not run') } })
  assert.equal((await unbound.route(request())).status, 503)
  assert.equal(unbound.resolved.length, 0)
})

for (const refreshChangesBearer of [false, true]) {
  test(`OMP withAuth refreshes then rotates after 401 (${refreshChangesBearer ? 'new' : 'unchanged'} bearer) without duplicate sends or leaked bodies`, async () => {
    const value = fixture()
    let rotated = false, refreshed = false, refreshes = 0, rotations = 0
    const events: string[] = [], sent: string[] = []
    value.storage.keys.getWithCredential = async (_provider, _session, options) => {
      if (options?.forceRefresh) { refreshes++; refreshed = refreshChangesBearer; events.push('refresh-same') }
      else events.push(rotated ? 'resolve-sibling' : 'resolve-initial')
      return { apiKey: rotated ? 'synthetic-sibling' : refreshed ? 'synthetic-refreshed' : 'synthetic-first', credentialId: rotated ? 2 : 1 }
    }
    value.storage.limits.rotate = async () => { rotations++; rotated = true; events.push('rotate'); return { switched: true } }
    const records: any[] = []
    const route = createDecisionsRoute({ storage: value.storage, model, providerModels: () => [model], record: row => records.push(row),
      fetchImpl: async (_url, init) => {
        const authorization = new Headers(init?.headers).get('authorization')!
        sent.push(authorization)
        if (authorization !== 'Bearer synthetic-sibling') return new Response('untrusted-private-error-body', { status: 401 })
        return Response.json(payload())
      }, sleep: async () => {},
    })
    assert.equal((await route.route(request())).status, 200)
    assert.equal(refreshes, 1)
    assert.equal(rotations, 1)
    assert.deepEqual(events, ['resolve-initial', 'refresh-same', 'rotate', 'resolve-sibling'])
    // Native acceptRetryKey rejects already-attempted bearer bytes. Refresh
    // still occurs, but only a newly minted bearer gets the same-account send.
    assert.deepEqual(sent, refreshChangesBearer
      ? ['Bearer synthetic-first', 'Bearer synthetic-refreshed', 'Bearer synthetic-sibling']
      : ['Bearer synthetic-first', 'Bearer synthetic-sibling'])
    assert.equal(new Set(sent).size, sent.length)
    assert.equal(records.find(row => row.type === 'result').attempts, sent.length)
    assert.equal(JSON.stringify(records).includes('untrusted-private-error-body'), false)
  })
}

test('permission failure moves only to next verified candidate; explicit override never selects another provider', async () => {
  const value = fixture()
  value.storage.keys.source = () => ({ kind: 'api_key', concrete: true })
  value.storage.keys.getWithCredential = async provider => ({ apiKey: `synthetic-${provider}`, credentialId: provider === 'openai' ? 1 : 2 })
  const attempted: string[] = []
  const configuration: DecisionsRouteOptions = { storage: value.storage, model, providerModels: () => [model], record() {}, sleep: async () => {},
    fetchImpl: async (_url, init) => {
      const key = new Headers(init?.headers).get('authorization')!
      attempted.push(key)
      return key === 'Bearer synthetic-openai' ? new Response('private permission error', { status: 403 }) : Response.json(payload())
    },
  }
  const automatic = createDecisionsRoute(configuration)
  assert.equal((await automatic.route(request())).status, 200)
  assert.equal(automatic.snapshot().decisions_auth_provider, 'openai-sg')
  attempted.length = 0
  const explicit = createDecisionsRoute({ ...configuration, authProvider: 'openai' })
  const failure = await explicit.route(request())
  assert.equal(failure.status, 503)
  assert.ok(attempted.every(key => key === 'Bearer synthetic-openai'))
  assert.equal((await failure.text()).includes('private permission'), false)
})

test('stored provenance is required after lookup, and ambient source changes cannot send a key', async () => {
  const value = fixture()
  let sends = 0
  value.storage.keys.getWithCredential = async () => ({ apiKey: 'synthetic-env-without-provenance' })
  const route = createDecisionsRoute({ storage: value.storage, model, providerModels: () => [model], record() {}, fetchImpl: async () => { sends++; return Response.json(payload()) } })
  assert.equal((await route.route(request())).status, 503)
  assert.equal(sends, 0)
  value.storage.keys.source = () => ({ kind: 'env', concrete: true })
  assert.equal((await route.route(request())).status, 503)
  assert.equal(sends, 0)
})

test('transient failures use bounded backoff and sanitized status; redirects never follow', async () => {
  let calls = 0
  const delays: number[] = []
  const value = fixture({ sleep: async ms => { delays.push(ms) }, fetchImpl: async () => {
    calls++
    return calls < 3 ? new Response('raw upstream error', { status: calls === 1 ? 429 : 503, headers: { 'retry-after': '9999' } }) : Response.json(payload())
  } })
  assert.equal((await value.route(request())).status, 200)
  assert.equal(calls, 3)
  assert.deepEqual(delays, [5000, 5000])
  const redirect = fixture({ fetchImpl: async (_url, init) => {
    assert.equal(init?.redirect, 'error')
    return new Response(null, { status: 307, headers: { location: 'https://other.invalid/private', 'x-private': 'private-value' } })
  } })
  const failure = await redirect.route(request())
  assert.equal(failure.status, 502)
  assert.equal(failure.headers.has('location'), false)
  assert.equal((await failure.text()).includes('other.invalid'), false)
})

test('malformed successful responses preserve observed billable usage without successful judgment', async () => {
  const value = fixture({ fetchImpl: async () => Response.json({ ...payload(), answers: [] }) })
  assert.equal((await value.route(request())).status, 502)
  const result = value.records.find(row => row.type === 'result')
  assert.equal(result.usage.input_tokens, 1000)
  assert.equal(result.api_equivalent_usd, .0001)
  assert.equal(result.status, 'invalid_decisions_response')
  const unknown = fixture({ fetchImpl: async () => Response.json({ ...payload(), usage: undefined }) })
  const response = await (await unknown.route(request())).json()
  assert.equal(response.usage, null)
  assert.equal(response.cost, null)
})

test('probe is explicit, minimal, attributed and does not accept refusals as a passed gate', async () => {
  const value = fixture({ fetchImpl: async (_url, init) => {
    const sent = JSON.parse(init!.body as string)
    assert.equal(sent.input.length, 1)
    assert.equal(sent.questions[0].name, 'transport_check')
    return Response.json({ ...payload(), answers: [{ type: 'predicate', name: 'transport_check', probability: 1 }] })
  } })
  assert.equal(value.snapshot().decisions_probe.status, 'not_requested')
  assert.equal(await value.probe(), true)
  assert.equal(value.snapshot().decisions_probe.status, 'passed')
  assert.equal(value.records.find(row => row.type === 'request').attribution['x-pyrua-role'], 'decisions-probe')
  const refused = fixture({ fetchImpl: async () => Response.json({ ...payload(), answers: [{ type: 'refusal', name: 'transport_check', reason: 'raw refusal' }] }) })
  assert.equal(await refused.probe(), false)
  assert.equal(refused.snapshot().decisions_status, 'unavailable')
})

test('caller cancellation stops before any auth resolution or model request', async () => {
  const controller = new AbortController()
  controller.abort()
  let calls = 0
  const value = fixture({ fetchImpl: async () => { calls++; return Response.json(payload()) } })
  assert.equal((await value.route(request(body(), controller.signal))).status, 499)
  assert.equal(value.resolved.length, 0)
  assert.equal(calls, 0)
})
