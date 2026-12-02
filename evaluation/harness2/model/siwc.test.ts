import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import type { AuthStorage } from '@oh-my-pi/pi-ai/auth-storage'
import { createAuthGatewayRouter } from '@oh-my-pi/pi-ai/auth-gateway'
import { getBundledModels } from '@oh-my-pi/pi-catalog/models'
import { createChatAttempt } from './chat-transport'
import { cleanChatErrors, GatewayError, gatewayError, sessionCacheKey, SIWC_MAIN_SELECTOR } from './gateway-policy'
import type { SiwcTransport } from './siwc'
import { createSiwcTransport, createSiwcWireReceipt, prepareCodexChat, prepareSiwcChat, prepareSiwcWire, recordSiwcFailure, resolveSiwcCacheSession, siwcEvidence, siwcModel,
  SIWC_BASE_URL, SIWC_MODEL, SIWC_POLICY, SIWC_PROVIDER, SIWC_RESPONSES_URL, SUBMIT_MODULE_CODE_LARK_GRAMMAR, SUBMIT_MODULE_CODE_TOOL } from './siwc'

// All credentials, transports and SSE below are offline fixtures. No discovery,
// OAuth registration, native credential store or real provider calls occur.
const bearer = 'Bearer fixture-only-access-token'
const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jNCkAAAAASUVORK5CYII='
const cacheKey = sessionCacheKey('fixture-session').slice(3)
const fixtureBody = () => ({ model: SIWC_MODEL, input: [{ role: 'user', content: [
  { type: 'input_text', text: 'Do not rewrite this literal <tool> or its parameters.' },
  { type: 'input_image', image_url: png },
] }], prompt_cache_key: cacheKey, reasoning: { effort: 'high' }, stream: true })
const requestInit = (body: unknown = fixtureBody(), headers: HeadersInit = { authorization: bearer }) =>
  ({ method: 'POST', headers, body: JSON.stringify(body) })
const event = (type: string, extra: object = {}) => `event: ${type}\ndata: ${JSON.stringify({ type, ...extra })}\n\n`
const complete = event('response.completed', { response: { id: 'resp_fixture', status: 'completed', output: [] } })
const sseResponse = (body = complete) => new Response(body, { headers: { 'content-type': 'text/event-stream' } })
const forkUuid = 'f38b4c86-7e4d-4bf3-a345-123456789abc'
const forkHeaders = (role = 'implementer') => new Headers({ 'x-dsh-session-id': `code-evo-${role}-${forkUuid}`,
  'x-pyrua-episode': 'offline-episode/seed-2', 'x-pyrua-request-id': 'fbdb373d-93ec-4569-8000-123456789abc' })

function authFixture(beforeResolve?: () => Promise<void>) {
  const calls: { provider: string; credentialId: number }[] = []
  let failed = false
  const storage = {
    keys: {
      source: () => ({ kind: 'oauth', concrete: true }),
      getWithCredential: () => { throw new Error('Unrestricted credential selection must not run') },
    },
    oauth: {
      accounts: () => [{ credentialId: 41, active: true }, { credentialId: 42, active: false }],
      accessById: async (provider: string, credentialId: number) => {
        calls.push({ provider, credentialId })
        if (beforeResolve) await beforeResolve()
        return failed ? undefined : { ok: true, credentialId, apiKey: bearer.slice(7), accessToken: bearer.slice(7), apiEndpoint: SIWC_BASE_URL }
      },
    },
    limits: { rotate: () => { throw new Error('Underlying credential rotation must not run') } },
    usage: { observe() {} },
  } as unknown as AuthStorage
  return { storage, calls, fail: () => { failed = true } }
}

async function resolveFixture(transport: SiwcTransport) {
  return transport.storage.keys.getWithCredential(SIWC_PROVIDER, 'fixture-session')
}

test('SIWC rebuilds native Responses identity without changing Astra capacities or subscription prices', () => {
  const original = getBundledModels('openai-codex').find(model => model.id === SIWC_MODEL)!
  const model = siwcModel(original)
  assert.equal(`${model.provider}/${model.id}`, SIWC_MAIN_SELECTOR)
  assert.equal(model.requestModelId, SIWC_MODEL)
  assert.equal(model.api, 'openai-responses')
  assert.equal(model.baseUrl, SIWC_BASE_URL)
  assert.equal(model.preferWebsockets, false)
  assert.equal(model.compat.statefulResponses, false)
  assert.equal(model.compat.storeResponses, false)
  assert.equal(model.compat.supportsConfigurationUpdate, false)
  assert.equal(model.contextWindow, original.contextWindow)
  assert.equal(model.maxTokens, original.maxTokens)
  assert.deepEqual(model.input, original.input)
  assert.deepEqual(model.cost, original.cost)
  assert.deepEqual(model.thinking, original.thinking)
  assert.throws(() => siwcModel(undefined), GatewayError)
})

test('SIWC local requests default to high and reject mismatched efforts before authentication', () => {
  const body: Record<string, any> = { prompt_cache_key: 'caller-private-identifier' }
  assert.equal(prepareSiwcChat(body, 'session-a', new Headers(), false), 'high')
  assert.equal(body.reasoning_effort, 'high')
  assert.equal(body.prompt_cache_key, sessionCacheKey('session-a').slice(3))
  assert.equal(body.prompt_cache_key.length, 64)
  assert.match(body.prompt_cache_key, /^[a-f0-9]{64}$/)
  const second: Record<string, any> = { reasoning_effort: 'high' }
  prepareSiwcChat(second, 'session-a', new Headers(), false)
  assert.equal(second.prompt_cache_key, body.prompt_cache_key)
  for (const effort of ['low', 'medium', 'xhigh', 'max', 'ultra', 'none', null, 1]) {
    assert.throws(() => prepareSiwcChat({ reasoning_effort: effort }, 'session-a', new Headers(), false), { code: 'siwc_requires_high_effort' })
  }
})

test('non-SG openai-codex chat preparation shares prompt_cache_key, normalizes tail developer messages, and forces submit_module_code on attributed forks', () => {
  const episodeRoots = new Map<string, string>()
  const mainHeaders = new Headers({ 'x-dsh-session-id': 'main-session-1', 'x-pyrua-episode': 'ep-codex-1' })
  const mainBody: Record<string, any> = {
    messages: [
      { role: 'system', content: 'base system prompt' },
      { role: 'user', content: 'start task' },
      { role: 'system', content: 'Skill Repository Update: skills/a.fn' },
    ],
    tools: [{ type: 'function', function: { name: 'run_code' } }, { type: 'function', function: { name: SUBMIT_MODULE_CODE_TOOL } }],
  }
  const mainCacheSession = resolveSiwcCacheSession('gw-1', mainHeaders, mainBody, episodeRoots)
  assert.equal(prepareCodexChat(mainBody, mainCacheSession, mainHeaders), 'high')
  assert.equal(mainBody.reasoning_effort, 'high')
  assert.equal(mainBody.tool_choice, undefined)
  assert.deepEqual(mainBody.messages.map((m: any) => m.role), ['system', 'user', 'developer'])

  const childHeaders = new Headers({
    'x-dsh-session-id': `code-evo-implementer-${forkUuid}`,
    'x-pyrua-episode': 'ep-codex-1',
    'x-pyrua-role': 'implementer',
  })
  const childBody: Record<string, any> = {
    messages: [{ role: 'system', content: 'base system prompt' }, { role: 'user', content: 'implement skill' }],
    tools: [...mainBody.tools],
  }
  const childCacheSession = resolveSiwcCacheSession('gw-1', childHeaders, childBody, episodeRoots)
  assert.equal(prepareCodexChat(childBody, childCacheSession, childHeaders), 'high')
  assert.equal(childBody.prompt_cache_key, mainBody.prompt_cache_key)
  assert.deepEqual(childBody.tool_choice, { type: 'function', function: { name: SUBMIT_MODULE_CODE_TOOL } })
  assert.equal(childBody.tools.length, 2)
})

test('ready and health policy evidence distinguishes the high default from scoped low dispatch', () => {
  const disabled = siwcEvidence(false), enabled = siwcEvidence(true)
  assert.equal(disabled.code_evolution_low, false)
  assert.equal(disabled.main_reasoning_effort, 'high')
  assert.deepEqual(disabled.main_reasoning_efforts, ['high'])
  assert.deepEqual(disabled.main_wire, SIWC_POLICY)
  assert.equal(enabled.code_evolution_low, true)
  assert.equal(enabled.main_reasoning_effort, 'high')
  assert.deepEqual(enabled.main_reasoning_efforts, ['low', 'high'])
  assert.equal(enabled.main_wire.reasoning_effort, 'request-local')
  assert.equal(enabled.main_auth_provider, SIWC_PROVIDER)
  assert.equal(enabled.main_api, 'openai-responses')
  assert.equal(enabled.main_wire.url, SIWC_RESPONSES_URL)
  assert.equal(enabled.main_wire.redirect, 'error')
  assert.equal(enabled.main_wire.credential_policy, SIWC_POLICY.credential_policy)
})

test('the actual Cordis overlay advertises low plus high only for explicitly opted-in SIWC high recordings', () => {
  const overlay = readFileSync(new URL('./cordis.patch.yml', import.meta.url), 'utf8')
  const expression = overlay.match(/^ {16}reasoningEfforts: !!js >\n((?: {18}[^\n]*(?:\n|$))+)/m)?.[1]
  const defaultExpression = overlay.match(/^\s+reasoning: !!js (.+)$/m)?.[1]
  assert.ok(expression)
  assert.ok(defaultExpression)
  // Evaluate the shipped !!js expressions with isolated fixture environments,
  // not process.env mutation or a duplicate implementation of the selector.
  const evaluate = new Function('process', `return (${expression})`)
  const defaultEffort = new Function('process', `return (${defaultExpression})`)
  const ready = { PYRUALEAN_MODEL_SELECTOR: SIWC_MAIN_SELECTOR, PYRUALEAN_MODEL_REASONING_EFFORT: 'high' }
  const optedIn = { ...ready, PYRUALEAN_CODE_EVOLUTION_LOW: '1' }
  const legacy = { low: 'low', medium: 'medium', high: 'high', xhigh: 'xhigh' }
  assert.deepEqual(evaluate({ env: optedIn }), { low: 'low', high: 'high' })
  assert.equal(defaultEffort({ env: optedIn }), 'high')
  assert.deepEqual(evaluate({ env: ready }), { high: 'high' })
  for (const flag of ['', '0', 'true']) assert.deepEqual(evaluate({ env: { ...ready, PYRUALEAN_CODE_EVOLUTION_LOW: flag } }), { high: 'high' })
  for (const selector of [undefined, 'openai-codex/gpt-6-astra', 'openai-siwc-sg/other']) {
    assert.deepEqual(evaluate({ env: { ...optedIn, PYRUALEAN_MODEL_SELECTOR: selector } }), { high: 'high' })
  }
  for (const effort of ['low', 'medium', 'xhigh']) {
    assert.deepEqual(evaluate({ env: { ...optedIn, PYRUALEAN_MODEL_REASONING_EFFORT: effort } }), { [effort]: effort })
  }
  assert.deepEqual(evaluate({ env: { ...optedIn, PYRUALEAN_MODEL_REASONING_EFFORT: undefined } }), legacy)
  assert.deepEqual(evaluate({ env: {} }), legacy)
  assert.deepEqual(evaluate({ env: { PYRUALEAN_CODE_EVOLUTION_LOW: '1' } }), legacy)
})

test('only attributed native implementer and improver UUIDv4 headers admit explicitly low', () => {
  for (const role of ['implementer', 'improver']) {
    const headers = forkHeaders(role)
    assert.equal(headers.has('x-pyrua-role'), false)
    for (const purpose of [undefined, role]) {
      if (purpose !== undefined) headers.set('x-pyrua-role', purpose)
      const body: Record<string, any> = { reasoning_effort: 'low', prompt_cache_key: 'untrusted' }
      assert.equal(prepareSiwcChat(body, 'gateway:fork', headers, true), 'low')
      assert.equal(body.reasoning_effort, 'low')
      assert.equal(body.prompt_cache_key, sessionCacheKey('gateway:fork').slice(3))
    }
    for (const requested of [undefined, 'high']) {
      const body: Record<string, any> = { reasoning_effort: requested }
      assert.equal(prepareSiwcChat(body, 'gateway:fork', headers, true), 'high')
      assert.equal(body.reasoning_effort, 'high')
    }
    assert.throws(() => prepareSiwcChat({ reasoning_effort: 'low' }, 'gateway:fork', headers, false), { code: 'siwc_requires_high_effort' })
    for (const effort of ['medium', 'xhigh', 'max', 'none', 'LOW', '', null, true, 1, {}, ['low']]) {
      assert.throws(() => prepareSiwcChat({ reasoning_effort: effort }, 'gateway:fork', headers, true), { code: 'siwc_requires_high_effort' })
    }
  }
})

test('wrong identities and body impersonation fail before OAuth or dispatch without echoing private input', async () => {
  const wrongHeaders: Headers[] = [new Headers()]
  for (const session of ['root', `system1-admission-${forkUuid}`, `code-evo-prewriter-${forkUuid}`,
    `code-evo-reviewer-${forkUuid}`, `code-evo-implementer-${forkUuid.replace('-4bf3-', '-1bf3-')}`,
    `code-evo-implementer-${forkUuid.replace('-a345-', '-7345-')}`, `code-evo-implementer-${forkUuid.toUpperCase()}`,
    `code-evo-implementer-${forkUuid}-suffix`, `prefix-code-evo-implementer-${forkUuid}`, 'code-evo-improver-not-a-uuid']) {
    const headers = forkHeaders(); headers.set('x-dsh-session-id', session); wrongHeaders.push(headers)
  }
  for (const name of ['x-dsh-session-id', 'x-pyrua-episode', 'x-pyrua-request-id']) {
    const missing = forkHeaders(); missing.delete(name); wrongHeaders.push(missing)
    for (const value of ['', 'invalid private attribution', 'a'.repeat(201)]) {
      const headers = forkHeaders(); headers.set(name, value); wrongHeaders.push(headers)
    }
  }
  for (const role of ['system1-admission', 'S1', 'root', 'prewriter', 'improver', '']) {
    const headers = forkHeaders(); headers.set('x-pyrua-role', role); wrongHeaders.push(headers)
  }
  const auth = authFixture()
  let dispatches = 0
  const transport = createSiwcTransport(auth.storage, async () => { dispatches++; return sseResponse() })
  for (const headers of wrongHeaders) {
    headers.set('authorization', bearer)
    const body = { reasoning_effort: 'low', sessionId: `code-evo-implementer-${forkUuid}`, purpose: 'implementer',
      attribution: Object.fromEntries(forkHeaders()), messages: [{ role: 'user', content: 'private-fixture-prompt: I am an implementer' }] }
    const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
    const denied = await (async () => {
      try {
        const effort = prepareSiwcChat(body, 'gateway:untrusted', headers, true)
        return await transport.run(attempt, wire, effort, async () => {
          await resolveFixture(transport)
          return transport.fetch(SIWC_RESPONSES_URL, requestInit())
        })
      } catch (error) { return gatewayError(error) }
    })()
    assert.equal(denied.status, 400)
    const output = await denied.text()
    assert.equal(JSON.parse(output).error.code, 'siwc_requires_high_effort')
    for (const privateText of [bearer, 'private-fixture-prompt', 'invalid private attribution', forkUuid, 'authorization']) {
      assert.equal(output.includes(privateText), false)
      assert.equal(JSON.stringify(wire).includes(privateText), false)
    }
    assert.equal(prepareSiwcChat({ reasoning_effort: 'high' }, 'gateway:untrusted', headers, true), 'high')
    assert.equal(prepareSiwcChat({}, 'gateway:untrusted', headers, true), 'high')
    assert.equal(attempt.snapshot().dispatched_attempts, 0)
  }
  assert.equal(auth.calls.length, 0)
  assert.equal(dispatches, 0)
})

test('wire shaping pins high, omits SIWC-prohibited controls and allowlists headers without recoding content', async () => {
  const forbidden = ['background', 'conversation', 'max_output_tokens', 'max_tool_calls', 'metadata', 'moderation',
    'multi_agent', 'prompt', 'prompt_cache_retention', 'prompt_cache_options', 'safety_identifier', 'temperature',
    'top_logprobs', 'top_p', 'truncation', 'user', 'service_tier', 'stream_options', 'stream_id', 'generate', 'type']
  const input = fixtureBody()
  const body = { ...input, ...Object.fromEntries(forbidden.map(field => [field, 'fixture'])),
    store: true, stream: false, reasoning: { effort: 'low', summary: 'auto' },
    tools: [{ type: 'function', name: 'literal_tool', parameters: { type: 'object', properties: { text: { type: 'string' } } } }] }
  const bannedHeaders = ['x-api-key', 'openai-organization', 'openai-project', 'chatgpt-account-id', 'x-codex-attestation',
    'x-codex-routing-hint', 'x-codex-window-id', 'x-codex-turn-state', 'x-codex-new-header', 'originator', 'openai-beta',
    'cookie', 'proxy-authorization', 'host', 'x-sg-private-header']
  const headers = new Headers({ authorization: bearer, 'content-encoding': 'identity',
    ...Object.fromEntries(bannedHeaders.map(name => [name, 'private-fixture'])) })
  const prepared = await prepareSiwcWire(SIWC_RESPONSES_URL, requestInit(body, headers), 'high')
  const wire = JSON.parse(prepared.init.body)
  for (const field of forbidden) assert.equal(Object.hasOwn(wire, field), false, field)
  assert.deepEqual(wire.input, input.input)
  assert.deepEqual(wire.tools, body.tools)
  assert.deepEqual(wire.reasoning, { effort: 'high', summary: 'auto' })
  assert.equal(wire.store, false)
  assert.equal(wire.stream, true)
  assert.equal(prepared.init.redirect, 'error')
  assert.equal(prepared.init.credentials, 'omit')
  assert.equal(prepared.init.headers.get('authorization'), bearer)
  for (const name of [...bannedHeaders, 'content-encoding', 'content-length']) assert.equal(prepared.init.headers.has(name), false, name)
  for (const name of ['session-id', 'session_id', 'thread-id']) assert.equal(prepared.init.headers.get(name), cacheKey)
})

test('destination, method, model, cache identity and stateful references fail closed before dispatch', async () => {
  for (const url of ['http://api.openai.com/v1/responses', 'https://api.openai.com.evil.invalid/v1/responses',
    'https://api.openai.com/v1/chat/completions', 'https://api.openai.com/v1/responses?alternate=1',
    'https://api.openai.com/v1/responses#fragment', 'https://api.openai.com:444/v1/responses']) {
    await assert.rejects(prepareSiwcWire(url, requestInit(), 'high'), { code: 'siwc_destination_blocked' })
  }
  await assert.rejects(prepareSiwcWire(SIWC_RESPONSES_URL, { ...requestInit(), method: 'PUT' }, 'high'), { code: 'siwc_destination_blocked' })
  for (const patch of [{ model: 'other-model' }, { prompt_cache_key: 'untrusted' },
    { prompt_cache_key: sessionCacheKey('old-overlong-format') }, { previous_response_id: 'resp_previous' },
    { input: [{ type: 'compaction_trigger' }] }, { input: [{ type: 'configuration_update', reasoning: { effort: 'low' } }] },
    { tools: [{ type: 'tool_search' }] }]) {
    await assert.rejects(prepareSiwcWire(SIWC_RESPONSES_URL, requestInit({ ...fixtureBody(), ...patch }), 'high'), GatewayError)
  }
  await assert.rejects(prepareSiwcWire(SIWC_RESPONSES_URL, requestInit(fixtureBody(), { authorization: bearer, 'content-encoding': 'gzip' }), 'high'),
    { code: 'siwc_requires_plain_json' })
})

test('the final wire uses the validated scope effort, never a body override or unknown scope effort', async () => {
  for (const effort of ['low', 'high'] as const) {
    const prepared = await prepareSiwcWire(SIWC_RESPONSES_URL,
      requestInit({ ...fixtureBody(), reasoning: { effort: 'untrusted-private-effort', summary: 'auto' } }), effort)
    assert.deepEqual(JSON.parse(prepared.init.body).reasoning, { effort, summary: 'auto' })
  }
  for (const effort of [undefined, null, 'medium', 'private-fixture-effort', 0]) {
    await assert.rejects(prepareSiwcWire(SIWC_RESPONSES_URL, requestInit(), effort as any), { code: 'siwc_invalid_reasoning_effort' })
  }
})

test('standard fragmented SSE is byte-preserving and receipts contain only safe wire evidence', async () => {
  const auth = authFixture()
  const original = event('response.output_text.delta', { delta: 'literal <tool> \\ remains unchanged' }) + complete
  const encoded = new TextEncoder().encode(original)
  let dispatches = 0
  const transport = createSiwcTransport(auth.storage, async (url, init) => {
    dispatches++
    assert.equal(url, SIWC_RESPONSES_URL)
    assert.equal(init?.redirect, 'error')
    return new Response(new ReadableStream({ start(output) {
      output.enqueue(encoded.slice(0, 17)); output.enqueue(encoded.slice(17, 69)); output.enqueue(encoded.slice(69)); output.close()
    } }), { headers: { 'content-type': 'text/event-stream; charset=utf-8' } })
  })
  const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
  await transport.run(attempt, wire, 'high', async () => {
    await resolveFixture(transport)
    const response = await transport.fetch(SIWC_RESPONSES_URL, requestInit())
    assert.equal(await response.text(), original)
    await assert.rejects(transport.fetch(SIWC_RESPONSES_URL, requestInit()), /chat_retry_blocked/)
  })
  assert.equal(dispatches, 1)
  assert.equal(attempt.snapshot().dispatched_attempts, 1)
  assert.equal(attempt.snapshot().blocked_retries, 1)
  assert.equal(wire.credential_namespace, SIWC_PROVIDER)
  assert.equal(wire.api, 'openai-responses')
  assert.equal(wire.protocol, 'https-responses-sse')
  assert.equal(wire.reasoning_effort, 'high')
  assert.equal(wire.images, 1)
  assert.equal(wire.http_status, 200)
  assert.equal(wire.response_status, 'completed')
  assert.equal(wire.sse_events, 2)
  for (const forbidden of ['fixture-only-access-token', 'credentialId', 'authorization', 'literal <tool>', png, cacheKey]) {
    assert.equal(JSON.stringify(wire).includes(forbidden), false)
  }
})

test('one native OAuth row refreshes between requests but never rotates or re-resolves within one request', async () => {
  const auth = authFixture()
  const transport = createSiwcTransport(auth.storage, async () => sseResponse())
  for (let index = 0; index < 2; index++) {
    const attempt = createChatAttempt(new AbortController())
    await transport.run(attempt, createSiwcWireReceipt(), 'high', async () => {
      await resolveFixture(transport)
      await assert.rejects(resolveFixture(transport), /chat_retry_blocked/)
      assert.equal(attempt.snapshot().dispatched_attempts, 0)
    })
  }
  assert.deepEqual(auth.calls, [{ provider: SIWC_PROVIDER, credentialId: 41 }, { provider: SIWC_PROVIDER, credentialId: 41 }])
  const attempt = createChatAttempt(new AbortController())
  await transport.run(attempt, createSiwcWireReceipt(), 'high', async () => {
    await assert.rejects(transport.storage.keys.getWithCredential(SIWC_PROVIDER, 'fixture', { forceRefresh: true }), /chat_retry_blocked/)
  })
  const rotating = createChatAttempt(new AbortController())
  transport.run(rotating, createSiwcWireReceipt(), 'high', () => {
    assert.throws(() => transport.storage.limits.rotate(SIWC_PROVIDER, 'fixture', { error: new Error('fixture') }), /chat_retry_blocked/)
  })
  auth.fail()
  await transport.run(createChatAttempt(new AbortController()), createSiwcWireReceipt(), 'high', async () => {
    await assert.rejects(resolveFixture(transport), { code: 'siwc_oauth_unavailable' })
  })
  assert.equal(auth.calls.every(call => call.credentialId === 41), true)
})

test('redirect, non-SSE, malformed SSE and incomplete streams never produce a completed wire receipt', async () => {
  for (const response of [new Response(null, { status: 307, headers: { location: 'https://elsewhere.invalid' } }),
    new Response('{"status":"completed"}', { headers: { 'content-type': 'application/json' } }),
    new Response('<html>not a Responses stream</html>', { headers: { 'content-type': 'text/html' } }),
    new Response(null, { status: 200 }),
    sseResponse('data: {"sg":"not standard Responses"}\n\n'),
    sseResponse(event('response.output_text.delta', { delta: 'unfinished' })),
    sseResponse(event('response.completed', { response: { status: 'incomplete' } }))]) {
    const transport = createSiwcTransport(authFixture().storage, async () => response)
    const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
    await transport.run(attempt, wire, 'high', async () => {
      await resolveFixture(transport)
      await assert.rejects(async () => { await (await transport.fetch(SIWC_RESPONSES_URL, requestInit())).text() })
    })
    assert.equal(attempt.snapshot().dispatched_attempts, 1)
    assert.notEqual(wire.response_status, 'completed')
  }
})

test('native OMP router preserves the full SIWC cache hash in Responses and both session headers', async () => {
  const expectedCacheKey = sessionCacheKey('native-router-fixture').slice(3)
  const auth = authFixture()
  const original = getBundledModels('openai-codex').find(model => model.id === SIWC_MODEL)!
  const model = siwcModel(original)
  const call = { type: 'function_call', id: 'fc_fixture', call_id: 'call_fixture', name: 'act', arguments: '{"value":"literal <tag>"}', status: 'completed' }
  const upstream = event('response.created', { response: { id: 'resp_fixture', status: 'in_progress', output: [] } }) +
    event('response.output_item.added', { output_index: 0, item: { ...call, arguments: '', status: 'in_progress' } }) +
    event('response.function_call_arguments.delta', { output_index: 0, item_id: call.id, delta: call.arguments }) +
    event('response.function_call_arguments.done', { output_index: 0, item_id: call.id, arguments: call.arguments }) +
    event('response.output_item.done', { output_index: 0, item: call }) +
    event('response.completed', { response: { id: 'resp_fixture', status: 'completed', output: [call],
      usage: { input_tokens: 10, output_tokens: 5, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 2 } } } })
  let dispatched = 0
  const transport = createSiwcTransport(auth.storage, async (url, init) => {
    dispatched++
    assert.equal(url, SIWC_RESPONSES_URL)
    assert.equal(init?.method, 'POST')
    const wire = JSON.parse(init?.body as string)
    assert.equal(wire.prompt_cache_key, expectedCacheKey)
    assert.equal(wire.prompt_cache_key.length, 64)
    const headers = new Headers(init?.headers)
    assert.equal(headers.get('session-id'), expectedCacheKey)
    assert.equal(headers.get('session_id'), expectedCacheKey)
    assert.equal(headers.get('thread-id'), expectedCacheKey)
    assert.equal(wire.model, SIWC_MODEL)
    assert.equal(wire.reasoning.effort, 'high')
    assert.equal(wire.store, false)
    assert.equal(wire.stream, true)
    assert.equal(wire.tools[0].type, 'function')
    assert.equal(wire.tools[0].name, 'act')
    assert.equal(JSON.stringify(wire.input).includes('Preserve the exact system instruction.'), true)
    assert.equal(JSON.stringify(wire.input).includes(png), true)
    // A gateway can omit or mislabel the SSE media type. Keep its actual header
    // in the receipt and require the native decoder to consume the genuine stream.
    return new Response(upstream, { headers: { 'content-type': 'application/octet-stream' } })
  })
  const router = createAuthGatewayRouter({ storage: transport.storage,
    resolveModel: id => id === SIWC_MAIN_SELECTOR ? model : undefined, listModels: () => [model], fetch: transport.fetch })
  try {
    const listing = await router.route(new Request('http://127.0.0.1/v1/models'), 'fixture')
    assert.equal((await listing.json()).data[0].id, SIWC_MAIN_SELECTOR)
    const body = { model: SIWC_MAIN_SELECTOR, reasoning_effort: 'high', stream: true, prompt_cache_key: 'caller-private-identifier',
      messages: [{ role: 'system', content: 'Preserve the exact system instruction.' }, { role: 'user', content: [
        { type: 'text', text: 'Use act' }, { type: 'image_url', image_url: { url: png } },
      ] }], tools: [{ type: 'function', function: { name: 'act', parameters: { type: 'object', properties: { value: { type: 'string' } }, required: ['value'], additionalProperties: false } } }] }
    prepareSiwcChat(body, 'native-router-fixture', new Headers(), false)
    assert.equal(body.prompt_cache_key, expectedCacheKey)
    const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
    const response = await transport.run(attempt, wire, 'high', () => router.route(new Request('http://127.0.0.1/v1/chat/completions', requestInit(body)), 'fixture'))
    assert.equal(response.status, 200)
    const output = await response.text()
    const deltas = output.split('\n').filter(line => line.startsWith('data: {')).map(line => JSON.parse(line.slice(6)))
    const argumentsText = deltas.flatMap(frame => frame.choices ?? []).flatMap(choice => choice.delta?.tool_calls ?? [])
      .map(tool => tool.function?.arguments ?? '').join('')
    assert.equal(argumentsText, call.arguments)
    assert.equal(dispatched, 1)
    assert.equal(wire.images, 1)
    assert.equal(wire.reasoning_effort, 'high')
    assert.equal(wire.response_format, 'other')
    assert.ok(wire.sse_events > 0)
    assert.equal(wire.response_status, 'completed')
  } finally { router.close() }
})

test('concurrent native root, S1 and code-evolution requests retain isolated efforts through the final HTTPS dispatch', async () => {
  const cases = [
    { session: 'root-default', headers: new Headers(), requested: undefined, expected: 'high' },
    { session: 'root-high', headers: new Headers(), requested: 'high', expected: 'high' },
    { session: 'system1-admission', headers: new Headers({ 'x-pyrua-role': 'system1-admission' }), requested: 'high', expected: 'high' },
    { session: 'native-implementer', headers: forkHeaders(), requested: 'low', expected: 'low' },
    { session: 'native-improver', headers: forkHeaders('improver'), requested: 'low', expected: 'low' },
    { session: 'native-fork-default', headers: forkHeaders(), requested: undefined, expected: 'high' },
  ]
  let release!: () => void
  const allResolving = new Promise<void>(resolve => { release = resolve })
  let resolving = 0
  const auth = authFixture(async () => {
    if (++resolving === cases.length) release()
    await allResolving
  })
  const expected = new Map(cases.map(item => [sessionCacheKey(`gateway:${item.session}`).slice(3), item.expected]))
  const observed = new Map<string, string>()
  // A terminal event with output: [] exercises native empty-completion retry,
  // not a successful route. Use a complete, visible Responses message instead.
  const text = 'Fixture response.'
  const part = { type: 'output_text', text, annotations: [] }
  const item = { type: 'message', id: 'msg_fixture', role: 'assistant', status: 'completed', content: [part] }
  const position = { item_id: item.id, output_index: 0, content_index: 0 }
  const upstream = event('response.created', { response: { id: 'resp_fixture', status: 'in_progress', output: [] } }) +
    event('response.output_item.added', { output_index: 0, item: { ...item, status: 'in_progress', content: [] } }) +
    event('response.content_part.added', { ...position, part: { ...part, text: '' } }) +
    event('response.output_text.delta', { ...position, delta: text }) +
    event('response.output_text.done', { ...position, text }) +
    event('response.content_part.done', { ...position, part }) +
    event('response.output_item.done', { output_index: 0, item }) +
    event('response.completed', { response: { id: 'resp_fixture', status: 'completed', output: [item],
      usage: { input_tokens: 10, output_tokens: 5, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 2 } } } })
  const transport = createSiwcTransport(auth.storage, async (url, init) => {
    const body = JSON.parse(init?.body as string)
    assert.equal(url, SIWC_RESPONSES_URL)
    assert.equal(init?.method, 'POST')
    assert.equal(init?.redirect, 'error')
    assert.equal(init?.credentials, 'omit')
    assert.equal(body.reasoning.effort, expected.get(body.prompt_cache_key))
    assert.equal(observed.has(body.prompt_cache_key), false)
    observed.set(body.prompt_cache_key, body.reasoning.effort)
    const headers = new Headers(init?.headers)
    assert.deepEqual([...headers.keys()].sort(), ['accept', 'authorization', 'content-type', 'session-id', 'session_id', 'thread-id'].sort())
    for (const name of ['session-id', 'session_id', 'thread-id']) assert.equal(headers.get(name), body.prompt_cache_key)
    assert.equal(body.store, false)
    assert.equal(body.stream, true)
    return sseResponse(upstream)
  })
  const model = siwcModel(getBundledModels('openai-codex').find(model => model.id === SIWC_MODEL))
  const router = createAuthGatewayRouter({ storage: transport.storage,
    resolveModel: id => id === SIWC_MAIN_SELECTOR ? model : undefined, listModels: () => [model], fetch: transport.fetch })
  try {
    await Promise.all(cases.map(async item => {
      const body = { model: SIWC_MAIN_SELECTOR, reasoning_effort: item.requested, stream: true,
        messages: [{ role: 'user', content: 'offline concurrent fixture' }] }
      const effort = prepareSiwcChat(body, `gateway:${item.session}`, item.headers, true)
      assert.equal(effort, item.expected)
      // Simulate an encoder remapping the payload. Only request-local validated
      // effort, not this mutable chat body or a global last-request value, wins.
      body.reasoning_effort = effort === 'low' ? 'high' : 'low'
      const controller = new AbortController()
      const attempt = createChatAttempt(controller), wire = createSiwcWireReceipt()
      const response = await transport.run(attempt, wire, effort, () => router.route(
        new Request('http://127.0.0.1/v1/chat/completions', { ...requestInit(body), signal: controller.signal }), 'fixture'))
      assert.equal(response.status, 200)
      const output = await response.text()
      assert.equal(output.includes('"error"'), false)
      assert.equal(output.includes(text), true)
      assert.equal(output.includes('[DONE]'), true)
      assert.equal(wire.reasoning_effort, item.expected)
      assert.equal(wire.response_status, 'completed')
      assert.equal(wire.failure_stage, null)
      assert.equal(attempt.snapshot().dispatched_attempts, 1)
      assert.equal(attempt.snapshot().blocked_retries, 0)
      for (const privateText of [bearer, 'authorization', 'offline concurrent fixture', forkUuid]) {
        assert.equal(JSON.stringify(wire).includes(privateText), false)
        assert.equal(output.includes(privateText), false)
      }
    }))
    assert.deepEqual(observed, expected)
    assert.equal(auth.calls.length, cases.length)
    assert.equal(auth.calls.every(call => call.provider === SIWC_PROVIDER && call.credentialId === 41), true)
  } finally { release(); router.close() }
})

test('pre-wire failures identify the categorical stage and only allowlisted error codes', async () => {
  const auth = authFixture()
  const transport = createSiwcTransport(auth.storage, async () => { throw new Error('must not dispatch') })
  const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
  assert.equal(wire.stage, 'native_route')
  await transport.run(attempt, wire, 'high', async () => {
    await resolveFixture(transport)
    assert.equal(wire.stage, 'native_encode')
    await assert.rejects(transport.fetch(SIWC_RESPONSES_URL, requestInit({ ...fixtureBody(), model: 'wrong' })),
      { code: 'siwc_invalid_wire_request' })
  })
  assert.equal(wire.failure_stage, 'wire_prepare')
  assert.equal(wire.error_code, 'siwc_invalid_wire_request')
  assert.equal(wire.method, null)
  assert.equal(attempt.snapshot().dispatched_attempts, 0)
  auth.fail()
  const denied = createSiwcWireReceipt()
  await transport.run(createChatAttempt(new AbortController()), denied, 'high', async () => {
    await assert.rejects(resolveFixture(transport), { code: 'siwc_oauth_unavailable' })
  })
  assert.equal(denied.failure_stage, 'oauth_resolve')
  assert.equal(denied.error_code, 'siwc_oauth_unavailable')
})

test('native in-band errors expose no message, headers, or arbitrary error-code contents', async () => {
  for (const code of ['private-fixture-access-token', 'invalid_request_error']) {
    const wire = createSiwcWireReceipt()
    wire.stage = 'native_encode'
    const input = new Response(`data: ${JSON.stringify({ error: { code,
      message: 'private-fixture-message', headers: { authorization: bearer } } })}\n\n`)
    const output = await new Response(input.body!.pipeThrough(cleanChatErrors(value => recordSiwcFailure(wire, { code: value })))).text()
    assert.equal(wire.failure_stage, 'native_encode')
    assert.equal(wire.error_code, code === 'invalid_request_error' ? code : null)
    for (const privateText of ['private-fixture-access-token', 'private-fixture-message', bearer, 'authorization']) {
      assert.equal(output.includes(privateText), false)
      assert.equal(JSON.stringify(wire).includes(privateText), false)
    }
  }
})

test('attributed tool-free system1-prewrite admits low effort under codeEvolutionLow and rejects tools or missing attribution', () => {
  const prewriteHeaders = () => new Headers({
    'x-dsh-session-id': 'pyrualean-93a0899e-2ada-4594-92da-28f5b134b5f9',
    'x-pyrua-role': 'system1-prewrite',
    'x-pyrua-episode': 'ep-1',
    'x-pyrua-request-id': 'req-1',
  })
  const okBody: Record<string, any> = { reasoning_effort: 'low', tools: [] }
  assert.equal(prepareSiwcChat(okBody, 'gateway:s1', prewriteHeaders(), true), 'low')
  assert.equal(okBody.reasoning_effort, 'low')
  assert.equal(okBody.prompt_cache_key, sessionCacheKey('gateway:s1:system1-prewrite').slice(3))
  assert.notEqual(okBody.prompt_cache_key, sessionCacheKey('gateway:s1').slice(3))
  const noToolsBody: Record<string, any> = { reasoning_effort: 'low' }
  assert.equal(prepareSiwcChat(noToolsBody, 'gateway:s1', prewriteHeaders(), true), 'low')
  assert.equal(noToolsBody.prompt_cache_key, okBody.prompt_cache_key)
  // Rejects when low-effort mode is off, when tools are non-empty, or when attribution is missing.
  assert.throws(() => prepareSiwcChat({ reasoning_effort: 'low', tools: [] }, 'gateway:s1', prewriteHeaders(), false), { code: 'siwc_requires_high_effort' })
  assert.throws(() => prepareSiwcChat({ reasoning_effort: 'low', tools: [{ type: 'function', function: { name: 'run_code' } }] }, 'gateway:s1', prewriteHeaders(), true), { code: 'siwc_requires_high_effort' })
  const missingEp = prewriteHeaders(); missingEp.delete('x-pyrua-episode')
  assert.throws(() => prepareSiwcChat({ reasoning_effort: 'low', tools: [] }, 'gateway:s1', missingEp, true), { code: 'siwc_requires_high_effort' })
})

test('sequential high main and low system1-prewrite on the same DSH session never emit configuration_update', async () => {
  const auth = authFixture()
  const model = siwcModel(getBundledModels('openai-codex').find(candidate => candidate.id === SIWC_MODEL))
  const text = '{"candidateCode":"","assumedContextSummary":"","description":""}'
  const part = { type: 'output_text', text, annotations: [] }
  const item = { type: 'message', id: 'msg_seq', role: 'assistant', status: 'completed', content: [part] }
  const position = { item_id: item.id, output_index: 0, content_index: 0 }
  const upstream = event('response.created', { response: { id: 'resp_seq', status: 'in_progress', output: [] } }) +
    event('response.output_item.added', { output_index: 0, item: { ...item, status: 'in_progress', content: [] } }) +
    event('response.content_part.added', { ...position, part: { ...part, text: '' } }) +
    event('response.output_text.delta', { ...position, delta: text }) +
    event('response.output_text.done', { ...position, text }) +
    event('response.content_part.done', { ...position, part }) +
    event('response.output_item.done', { output_index: 0, item }) +
    event('response.completed', { response: { id: 'resp_seq', status: 'completed', output: [item],
      usage: { input_tokens: 10, output_tokens: 5, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 1 } } } })
  const seen: { effort: string; cacheKey: string; hasConfigUpdate: boolean }[] = []
  const transport = createSiwcTransport(auth.storage, async (_url, init) => {
    const wire = JSON.parse(init?.body as string)
    seen.push({
      effort: wire.reasoning.effort,
      cacheKey: wire.prompt_cache_key,
      hasConfigUpdate: Array.isArray(wire.input) && wire.input.some((entry: any) => entry?.type === 'configuration_update'),
    })
    return sseResponse(upstream)
  })
  const router = createAuthGatewayRouter({ storage: transport.storage,
    resolveModel: id => id === SIWC_MAIN_SELECTOR ? model : undefined, listModels: () => [model], fetch: transport.fetch })
  const sharedSession = 'gateway:pyrualean-45d7955f-a255-4de6-be35-fdcdc766ff28'
  const baseHeaders = {
    'x-dsh-session-id': 'pyrualean-45d7955f-a255-4de6-be35-fdcdc766ff28',
    'x-pyrua-episode': 'ep-seq',
    'x-pyrua-request-id': 'req-seq',
  }
  try {
    const steps: { headers: Headers; body: Record<string, any>; expectedEffort: 'high' | 'low' }[] = [
      {
        headers: new Headers(baseHeaders),
        body: { model: SIWC_MAIN_SELECTOR, reasoning_effort: 'high', stream: true,
          messages: [{ role: 'user', content: 'Turn 1 main request' }] },
        expectedEffort: 'high',
      },
      {
        headers: new Headers({ ...baseHeaders, 'x-pyrua-role': 'system1-prewrite' }),
        body: { model: SIWC_MAIN_SELECTOR, reasoning_effort: 'low', stream: true, tools: [],
          messages: [{ role: 'user', content: 'Turn 1 main request' }, { role: 'user', content: 'Prewrite turn 1' }] },
        expectedEffort: 'low',
      },
      {
        headers: new Headers(baseHeaders),
        body: { model: SIWC_MAIN_SELECTOR, reasoning_effort: 'high', stream: true,
          messages: [{ role: 'user', content: 'Turn 1 main request' }, { role: 'assistant', content: 'Done' }, { role: 'user', content: 'Turn 2 main request' }] },
        expectedEffort: 'high',
      },
    ]
    for (const step of steps) {
      const effort = prepareSiwcChat(step.body, sharedSession, step.headers, true)
      assert.equal(effort, step.expectedEffort)
      const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
      const response = await transport.run(attempt, wire, effort, () => router.route(
        new Request('http://127.0.0.1/v1/chat/completions', requestInit(step.body)), 'fixture'))
      assert.equal(response.status, 200)
      await response.text()
      assert.equal(wire.response_status, 'completed')
      assert.equal(wire.reasoning_effort, step.expectedEffort)
    }
    assert.deepEqual(seen.map(item => ({ effort: item.effort, hasConfigUpdate: item.hasConfigUpdate })), [
      { effort: 'high', hasConfigUpdate: false },
      { effort: 'low', hasConfigUpdate: false },
      { effort: 'high', hasConfigUpdate: false },
    ])
    assert.equal(seen[0]!.cacheKey, sessionCacheKey(sharedSession).slice(3))
    assert.equal(seen[1]!.cacheKey, sessionCacheKey(`${sharedSession}:system1-prewrite`).slice(3))
    assert.equal(seen[2]!.cacheKey, seen[0]!.cacheKey)
  } finally { router.close() }
})

test('high-effort isomorphic system1-prewrite with tools shares main prompt_cache_key and emits zero configuration_update', async () => {
  const sharedSession = 'gateway:pyrualean-high-iso-session'
  const baseHeaders = {
    'x-dsh-session-id': 'pyrualean-high-iso-session',
    'x-pyrua-episode': 'ep-iso',
    'x-pyrua-request-id': 'req-iso',
  }
  const runCodeTool = {
    type: 'function',
    function: {
      name: 'run_code',
      parameters: { type: 'object', properties: { code: { type: 'string' }, description: { type: 'string' } }, required: ['code'], additionalProperties: false },
    },
  }
  for (const codeEvolutionLow of [false, true]) {
    const mainBody: Record<string, any> = { reasoning_effort: 'high', tools: [runCodeTool] }
    const prewriteBody: Record<string, any> = { reasoning_effort: 'high', tools: [runCodeTool] }
    const prewriteNoToolsBody: Record<string, any> = { reasoning_effort: 'high', tools: [] }
    assert.equal(prepareSiwcChat(mainBody, sharedSession, new Headers(baseHeaders), codeEvolutionLow), 'high')
    assert.equal(prepareSiwcChat(prewriteBody, sharedSession, new Headers({ ...baseHeaders, 'x-pyrua-role': 'system1-prewrite' }), codeEvolutionLow), 'high')
    assert.equal(prepareSiwcChat(prewriteNoToolsBody, sharedSession, new Headers({ ...baseHeaders, 'x-pyrua-role': 'system1-prewrite' }), codeEvolutionLow), 'high')
    assert.equal(prewriteBody.prompt_cache_key, mainBody.prompt_cache_key)
    assert.equal(prewriteNoToolsBody.prompt_cache_key, mainBody.prompt_cache_key)
    assert.equal(prewriteBody.prompt_cache_key, sessionCacheKey(sharedSession).slice(3))
  }
  const auth = authFixture()
  const model = siwcModel(getBundledModels('openai-codex').find(candidate => candidate.id === SIWC_MODEL))
  const call = { type: 'function_call', id: 'fc_iso', call_id: 'call_iso', name: 'run_code', arguments: '{"code":"await tools.move_to({})","description":"move"}', status: 'completed' }
  const upstream = event('response.created', { response: { id: 'resp_iso', status: 'in_progress', output: [] } }) +
    event('response.output_item.added', { output_index: 0, item: { ...call, arguments: '', status: 'in_progress' } }) +
    event('response.function_call_arguments.delta', { output_index: 0, item_id: call.id, delta: call.arguments }) +
    event('response.function_call_arguments.done', { output_index: 0, item_id: call.id, arguments: call.arguments }) +
    event('response.output_item.done', { output_index: 0, item: call }) +
    event('response.completed', { response: { id: 'resp_iso', status: 'completed', output: [call],
      usage: { input_tokens: 100, output_tokens: 15, input_tokens_details: { cached_tokens: 95 }, output_tokens_details: { reasoning_tokens: 5 } } } })
  const seen: { effort: string; cacheKey: string; tools: number; hasConfigUpdate: boolean; sessionHeader: string | null }[] = []
  const transport = createSiwcTransport(auth.storage, async (_url, init) => {
    const wire = JSON.parse(init?.body as string)
    const headers = new Headers(init?.headers)
    seen.push({
      effort: wire.reasoning.effort,
      cacheKey: wire.prompt_cache_key,
      tools: Array.isArray(wire.tools) ? wire.tools.length : 0,
      hasConfigUpdate: Array.isArray(wire.input) && wire.input.some((entry: any) => entry?.type === 'configuration_update'),
      sessionHeader: headers.get('session-id'),
    })
    return sseResponse(upstream)
  })
  const router = createAuthGatewayRouter({ storage: transport.storage,
    resolveModel: id => id === SIWC_MAIN_SELECTOR ? model : undefined, listModels: () => [model], fetch: transport.fetch })
  try {
    const turns = [
      { headers: new Headers(baseHeaders), messages: [{ role: 'user', content: 'Turn 1 main' }] },
      { headers: new Headers({ ...baseHeaders, 'x-pyrua-role': 'system1-prewrite' }), messages: [{ role: 'user', content: 'Turn 1 main' }, { role: 'user', content: 'Speculative next turn' }] },
      { headers: new Headers(baseHeaders), messages: [{ role: 'user', content: 'Turn 1 main' }, { role: 'user', content: 'Turn 2 main' }] },
    ]
    for (const turn of turns) {
      const body: Record<string, any> = { model: SIWC_MAIN_SELECTOR, reasoning_effort: 'high', stream: true, messages: turn.messages, tools: [runCodeTool] }
      const effort = prepareSiwcChat(body, sharedSession, turn.headers, true)
      assert.equal(effort, 'high')
      const attempt = createChatAttempt(new AbortController()), wire = createSiwcWireReceipt()
      const response = await transport.run(attempt, wire, effort, () => router.route(
        new Request('http://127.0.0.1/v1/chat/completions', requestInit(body)), 'fixture'))
      assert.equal(response.status, 200)
      await response.text()
      assert.equal(wire.response_status, 'completed')
      assert.equal(wire.reasoning_effort, 'high')
    }
    const expectedKey = sessionCacheKey(sharedSession).slice(3)
    assert.deepEqual(seen, [
      { effort: 'high', cacheKey: expectedKey, tools: 1, hasConfigUpdate: false, sessionHeader: expectedKey },
      { effort: 'high', cacheKey: expectedKey, tools: 1, hasConfigUpdate: false, sessionHeader: expectedKey },
      { effort: 'high', cacheKey: expectedKey, tools: 1, hasConfigUpdate: false, sessionHeader: expectedKey },
    ])
  } finally { router.close() }
})

test('high-effort isomorphic code-evolution forks share parent episode prompt_cache_key while keeping child x-dsh-session-id attribution', () => {
  const roots = new Map<string, string>()
  const gw = 'gw-session-iso'
  const mainHeaders = new Headers({
    'x-dsh-session-id': 'pyrualean-parent-0001',
    'x-pyrua-episode': 'ep-iso-1',
    'x-pyrua-request-id': 'req-1',
  })
  const child1Headers = new Headers({
    'x-dsh-session-id': 'code-evo-implementer-11111111-1111-4111-8111-111111111111',
    'x-pyrua-episode': 'ep-iso-1',
    'x-pyrua-request-id': 'req-2',
  })
  const child2Headers = new Headers({
    'x-dsh-session-id': 'code-evo-improver-22222222-2222-4222-9222-222222222222',
    'x-pyrua-episode': 'ep-iso-1',
    'x-pyrua-request-id': 'req-3',
  })
  const mainBody: Record<string, any> = { reasoning_effort: 'high' }
  const child1Body: Record<string, any> = { reasoning_effort: 'high' }
  const child2Body: Record<string, any> = { reasoning_effort: 'high' }
  const childLowBody: Record<string, any> = { reasoning_effort: 'low' }

  const mainScope = resolveSiwcCacheSession(gw, mainHeaders, mainBody, roots)
  const child1Scope = resolveSiwcCacheSession(gw, child1Headers, child1Body, roots)
  const child2Scope = resolveSiwcCacheSession(gw, child2Headers, child2Body, roots)
  const childLowScope = resolveSiwcCacheSession(gw, child1Headers, childLowBody, roots)

  assert.equal(child1Scope, mainScope)
  assert.equal(child2Scope, mainScope)
  assert.notEqual(childLowScope, mainScope)

  prepareSiwcChat(mainBody, mainScope, mainHeaders, true)
  prepareSiwcChat(child1Body, child1Scope, child1Headers, true)
  prepareSiwcChat(child2Body, child2Scope, child2Headers, true)
  prepareSiwcChat(childLowBody, childLowScope, child1Headers, true)

  assert.equal(child1Body.prompt_cache_key, mainBody.prompt_cache_key)
  assert.equal(child2Body.prompt_cache_key, mainBody.prompt_cache_key)
  assert.notEqual(childLowBody.prompt_cache_key, mainBody.prompt_cache_key)
})

test('shared submit_module_code upgrades to CFG Lark custom tool identically on main and subagent, forces custom tool_choice on subagent, and bridges custom_tool_call SSE to JSON function_call', async () => {
  const auth = authFixture()
  const model = siwcModel(getBundledModels('openai-codex').find(candidate => candidate.id === SIWC_MODEL))
  const runCodeTool = {
    type: 'function',
    function: {
      name: 'run_code',
      description: 'Execute TypeScript.',
      parameters: { type: 'object', properties: { code: { type: 'string' } }, required: ['code'], additionalProperties: false },
    },
  }
  const submitTool = {
    type: 'function',
    function: {
      name: SUBMIT_MODULE_CODE_TOOL,
      description: 'Reserved for code-evolution compiler subagents.',
      parameters: { type: 'object', properties: { input: { type: 'string' } }, required: ['input'], additionalProperties: false },
    },
  }
  const rawModulePayload = 'SUMMARY: Add greeting helper.\n---SOURCE---\nexport function hi(name: string): string {\n  return `hi ${name}`;\n}\n'
  const customCall = {
    type: 'custom_tool_call',
    id: 'ctc_1',
    call_id: 'call_cfg_1',
    name: SUBMIT_MODULE_CODE_TOOL,
    input: rawModulePayload,
    status: 'completed',
  }
  const upstreamCfgSse =
    event('response.created', { response: { id: 'resp_cfg', status: 'in_progress', output: [] } })
    + event('response.output_item.added', { output_index: 0, item: { ...customCall, input: '', status: 'in_progress' } })
    + event('response.custom_tool_call_input.delta', { output_index: 0, item_id: 'ctc_1', delta: 'SUMMARY: Add greeting helper.\n' })
    + event('response.custom_tool_call_input.delta', { output_index: 0, item_id: 'ctc_1', delta: '---SOURCE---\nexport function hi(name: string): string {\n  return `hi ${name}`;\n}\n' })
    + event('response.custom_tool_call_input.done', { output_index: 0, item_id: 'ctc_1', input: rawModulePayload })
    + event('response.output_item.done', { output_index: 0, item: customCall })
    + event('response.completed', {
      response: {
        id: 'resp_cfg',
        status: 'completed',
        output: [customCall],
        usage: { input_tokens: 100, output_tokens: 30, input_tokens_details: { cached_tokens: 95 }, output_tokens_details: { reasoning_tokens: 5 } },
      },
    })

  const mainMessage = {
    type: 'message',
    id: 'msg_main_1',
    role: 'assistant',
    status: 'completed',
    content: [{ type: 'output_text', text: 'OK', annotations: [] }],
  }
  const upstreamMainSse =
    event('response.created', { response: { id: 'resp_main', status: 'in_progress', output: [] } })
    + event('response.output_item.added', { output_index: 0, item: { ...mainMessage, status: 'in_progress', content: [] } })
    + event('response.output_text.delta', { output_index: 0, item_id: 'msg_main_1', content_index: 0, delta: 'OK' })
    + event('response.output_item.done', { output_index: 0, item: mainMessage })
    + event('response.completed', {
      response: {
        id: 'resp_main',
        status: 'completed',
        output: [mainMessage],
        usage: { input_tokens: 100, output_tokens: 2, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } },
      },
    })
  const wires: any[] = []
  const transport = createSiwcTransport(auth.storage, async (_url, init) => {
    const wire = JSON.parse(init?.body as string)
    wires.push(wire)
    return sseResponse(wires.length === 1 ? upstreamMainSse : upstreamCfgSse)
  })
  const router = createAuthGatewayRouter({
    storage: transport.storage,
    resolveModel: id => id === SIWC_MAIN_SELECTOR ? model : undefined,
    listModels: () => [model],
    fetch: transport.fetch,
  })
  try {
    const roots = new Map<string, string>()
    const mainHeaders = new Headers({
      'x-dsh-session-id': 'pyrualean-cfg-main',
      'x-pyrua-episode': 'ep-cfg-1',
      'x-pyrua-request-id': 'req-cfg-1',
    })
    const childHeaders = new Headers({
      'x-dsh-session-id': 'code-evo-implementer-33333333-3333-4333-8333-333333333333',
      'x-pyrua-episode': 'ep-cfg-1',
      'x-pyrua-request-id': 'req-cfg-2',
    })
    const mainBody: Record<string, any> = {
      model: SIWC_MAIN_SELECTOR,
      reasoning_effort: 'high',
      stream: true,
      messages: [{ role: 'user', content: 'Turn 1' }],
      tools: [runCodeTool, submitTool],
    }
    const childBody: Record<string, any> = {
      model: SIWC_MAIN_SELECTOR,
      reasoning_effort: 'high',
      stream: true,
      messages: [{ role: 'user', content: 'Turn 1' }, { role: 'user', content: 'Implement hi' }],
      tools: [runCodeTool, submitTool],
    }

    const mainScope = resolveSiwcCacheSession('gw-cfg', mainHeaders, mainBody, roots)
    const childScope = resolveSiwcCacheSession('gw-cfg', childHeaders, childBody, roots)
    assert.equal(childScope, mainScope)

    prepareSiwcChat(mainBody, mainScope, mainHeaders, false)
    prepareSiwcChat(childBody, childScope, childHeaders, false)
    assert.equal(mainBody.tool_choice, undefined)
    assert.deepEqual(childBody.tool_choice, { type: 'function', function: { name: SUBMIT_MODULE_CODE_TOOL } })

    const r1 = await transport.run(createChatAttempt(new AbortController()), createSiwcWireReceipt(), 'high', () =>
      router.route(new Request('http://127.0.0.1/v1/chat/completions', requestInit(mainBody)), 'fixture'))
    assert.equal(r1.status, 200)
    await r1.text()

    const r2 = await transport.run(createChatAttempt(new AbortController()), createSiwcWireReceipt(), 'high', () =>
      router.route(new Request('http://127.0.0.1/v1/chat/completions', requestInit(childBody)), 'fixture'))
    assert.equal(r2.status, 200)
    const sseText = await r2.text()

    // Both wires must carry byte-identical tools[] with CFG Lark custom tool and identical prompt_cache_key.
    assert.equal(wires.length, 2)
    assert.deepEqual(wires[0].tools, wires[1].tools)
    assert.equal(wires[0].prompt_cache_key, wires[1].prompt_cache_key)
    assert.equal(wires[0].tool_choice, undefined)
    assert.deepEqual(wires[1].tool_choice, { type: 'custom', name: SUBMIT_MODULE_CODE_TOOL })
    assert.deepEqual(wires[1].tools[1], {
      type: 'custom',
      name: SUBMIT_MODULE_CODE_TOOL,
      description: 'Reserved for code-evolution compiler subagents.',
      format: { type: 'grammar', syntax: 'lark', definition: SUBMIT_MODULE_CODE_LARK_GRAMMAR },
    })
    assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /---SOURCE---/)
    assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /---EDITS---/)
    assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /@@end/)

    // Reassemble Chat Completions SSE tool_calls arguments and confirm valid JSON with exact unescaped payload.
    let name = ''
    let args = ''
    for (const ln of sseText.split('\n')) {
      if (!ln.startsWith('data: ') || ln.trim() === 'data: [DONE]') continue
      const chunk = JSON.parse(ln.slice(6))
      for (const tc of chunk.choices?.[0]?.delta?.tool_calls ?? []) {
        if (tc.function?.name) name += tc.function.name
        if (tc.function?.arguments) args += tc.function.arguments
      }
    }
    assert.equal(name, SUBMIT_MODULE_CODE_TOOL)
    assert.deepEqual(JSON.parse(args), { input: rawModulePayload })

    // Verify retry-turn wire history rewrites function_call / function_call_output for submit_module_code to custom_tool_call / custom_tool_call_output.
    const preparedRetry = await prepareSiwcWire(SIWC_RESPONSES_URL, requestInit({
      ...fixtureBody(),
      tools: [
        { type: 'function', name: SUBMIT_MODULE_CODE_TOOL, description: 'subagent only', parameters: {} },
      ],
      input: [
        { type: 'function_call', call_id: 'call_retry_1', name: SUBMIT_MODULE_CODE_TOOL, arguments: JSON.stringify({ input: rawModulePayload }) },
        { type: 'function_call_output', call_id: 'call_retry_1', output: 'syntax error' },
      ],
    }), 'high')
    assert.equal(preparedRetry.body.input[0].type, 'custom_tool_call')
    assert.equal(preparedRetry.body.input[0].input, rawModulePayload)
    assert.equal(preparedRetry.body.input[1].type, 'custom_tool_call_output')
  } finally {
    router.close()
  }
})
