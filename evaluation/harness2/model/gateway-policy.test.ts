import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { attribution, cleanChatErrors, GatewayError, gatewayError, gatewayOptions, guardRequest, LEGACY_MAIN_SELECTOR, normalizeTailDeveloperMessages, OPENAI_MAIN_SELECTOR, readJsonBody, sessionCacheKey, SIWC_MAIN_SELECTOR } from './gateway-policy'

const expected = Buffer.from('Bearer local-test-bearer-not-a-provider-credential')
const request = (path: string, headers: HeadersInit = {}, method = 'POST') => new Request(`http://127.0.0.1${path}`, { method, headers })

test('chat, Decisions and models share fail-closed bearer, browser and route guards', () => {
  for (const [path, method] of [['/v1/chat/completions', 'POST'], ['/v1/decisions', 'POST'], ['/v1/models', 'GET']]) {
    assert.equal(guardRequest(request(path, {}, method), expected)?.status, 401)
    assert.equal(guardRequest(request(path, { authorization: 'Bearer wrong' }, method), expected)?.status, 401)
    const headers = { authorization: expected.toString() }
    assert.equal(guardRequest(request(path, headers, method), expected), undefined)
    assert.equal(guardRequest(request(path, { ...headers, origin: 'null' }, method), expected)?.status, 403)
  }
  for (const path of ['/v1/accounts', '/v1/credentials', '/v1/snapshot', '/v1/responses', '/decisions']) {
    assert.equal(guardRequest(request(path, { authorization: expected.toString() }), expected)?.status, 404)
  }
  assert.equal(guardRequest(request('/v1/decisions', { authorization: expected.toString() }, 'GET'), expected)?.status, 404)
})

test('bounded reader rejects malformed and oversized JSON, including chunked bodies', async () => {
  await assert.rejects(readJsonBody(new Response('{')), { code: 'invalid_json' })
  await assert.rejects(readJsonBody(new Response('{}', { headers: { 'content-length': '100' } }), 4), { status: 413 })
  const encoded = new TextEncoder().encode('{"too":"large"}')
  let cancelled = false
  const response = new Response(new ReadableStream({
    start(output) { output.enqueue(encoded) }, cancel() { cancelled = true },
  }))
  await assert.rejects(readJsonBody(response, 4), { status: 413 })
  assert.equal(cancelled, true)
  assert.deepEqual(await readJsonBody(new Response('{"ok":true}')), { ok: true })
})

test('long local transcripts above 32 MiB are accepted only as requests', async () => {
  const block = new Uint8Array(1024 * 1024).fill(32)
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < 33; i++) controller.enqueue(block)
      controller.enqueue(new TextEncoder().encode('{"messages":[]}'))
      controller.close()
    },
  })
  assert.deepEqual(await readJsonBody(new Request('http://localhost/', { method: 'POST', body: stream })), { messages: [] })
  const oversize = new Request('http://localhost/', { method: 'POST', headers: { 'content-length': String(128 * 1024 * 1024 + 1) } })
  await assert.rejects(readJsonBody(oversize), { status: 413 })
  await assert.rejects(readJsonBody(new Response('{}', { headers: { 'content-length': String(32 * 1024 * 1024 + 1) } })), { status: 413 })
})

test('CLI probing and chat-only operation require explicit opt-in; origin is not a destination override', () => {
  assert.deepEqual(gatewayOptions([], {}), { directory: undefined, mainModel: LEGACY_MAIN_SELECTOR, authProvider: undefined, authOrigin: undefined, probe: false, allowChatOnly: false, codeEvolutionLow: false })
  const options = gatewayOptions(['--probe-decisions', '/tmp/private-fixture', '--allow-chat-only', '--decisions-auth-provider', 'platform-alias', '--decisions-auth-origin', 'https://api.openai.com'], {})
  assert.equal(options.probe, true)
  assert.equal(options.allowChatOnly, true)
  assert.equal(options.authProvider, 'platform-alias')
  assert.equal(options.directory, '/tmp/private-fixture')
  assert.equal(gatewayOptions([], { PYRUA_DECISIONS_AUTH_PROVIDER: 'openai' }).authProvider, 'openai')
  for (const args of [['--probe'], ['--decisions-auth-provider'], ['--decisions-auth-origin', 'https://api.openai.com'],
    ['--decisions-auth-provider', 'platform', '--decisions-auth-origin', 'https://proxy.example.invalid']]) {
    assert.throws(() => gatewayOptions(args, {}), GatewayError)
  }
})

test('main model selection is explicit, exact and independent of Decisions auth', () => {
  const options = gatewayOptions(['--main-model', SIWC_MAIN_SELECTOR, '--decisions-auth-provider', 'openai-sg',
    '--decisions-auth-origin', 'https://api.openai.com'], {})
  assert.equal(options.mainModel, SIWC_MAIN_SELECTOR)
  assert.equal(options.authProvider, 'openai-sg')
  assert.equal(options.authOrigin, 'https://api.openai.com')
  assert.equal(options.probe, false)
  assert.equal(gatewayOptions(['--main-model', LEGACY_MAIN_SELECTOR], {}).mainModel, LEGACY_MAIN_SELECTOR)
  assert.equal(gatewayOptions(['--main-model', OPENAI_MAIN_SELECTOR], {}).mainModel, OPENAI_MAIN_SELECTOR)
  assert.equal(gatewayOptions([], { PYRUA_MAIN_MODEL: SIWC_MAIN_SELECTOR }).mainModel, LEGACY_MAIN_SELECTOR)
  for (const args of [['--main-model'], ['--main-model', 'gpt-6-astra'], ['--main-model', 'openai-sg/gpt-6-astra'],
    ['--main-model', 'openai-siwc-sg/other'], ['--main-model', '--allow-chat-only']]) {
    assert.throws(() => gatewayOptions(args, {}), GatewayError)
  }
})

test('code-evolution low is an explicit SIWC-only CLI opt-in, never an ambient environment switch', () => {
  assert.equal(gatewayOptions(['--main-model', SIWC_MAIN_SELECTOR], {}).codeEvolutionLow, false)
  assert.equal(gatewayOptions(['--main-model', SIWC_MAIN_SELECTOR], { PYRUALEAN_CODE_EVOLUTION_LOW: '1' }).codeEvolutionLow, false)
  const enabled = gatewayOptions(['--code-evolution-low', '--main-model', SIWC_MAIN_SELECTOR], {})
  assert.equal(enabled.codeEvolutionLow, true)
  assert.equal(enabled.probe, false)
  assert.equal(enabled.allowChatOnly, false)
  for (const args of [['--code-evolution-low'], ['--main-model', LEGACY_MAIN_SELECTOR, '--code-evolution-low'], ['--main-model', OPENAI_MAIN_SELECTOR, '--code-evolution-low']]) {
    assert.throws(() => gatewayOptions(args, {}), { code: 'code_evolution_low_requires_siwc' })
  }
  assert.throws(() => gatewayOptions(['--main-model', SIWC_MAIN_SELECTOR, '--code-evolution-low=1'], {}), { code: 'invalid_gateway_option' })
})

test('attribution is allowlisted, cache identity stable and no secret headers are retained', () => {
  const tags = attribution(new Headers({ authorization: expected.toString(), 'x-dsh-session-id': 'session-1',
    'x-pyrua-role': 'system1-admission', 'x-pyrua-request-id': 'not a valid id', cookie: 'untrusted' }))
  assert.deepEqual(tags, { 'x-pyrua-role': 'system1-admission', 'x-dsh-session-id': 'session-1' })
  assert.equal(sessionCacheKey('session-1'), sessionCacheKey('session-1'))
  assert.notEqual(sessionCacheKey('session-1'), sessionCacheKey('session-2'))
})

test('unknown exceptions and SSE provider errors never expose raw upstream diagnostics', async () => {
  const raw = 'untrusted-upstream-private-context'
  assert.equal((await gatewayError(new Error(raw)).text()).includes(raw), false)
  const lines = ['data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"abc"}}]}}]}\n\n',
    `data: {"error":{"message":"${raw}","headers":{"authorization":"untrusted"}}}\n\n`,
    `event: error\ndata: {"message":"${raw}"}\n\n`, `data: ${raw}\n\n`, 'data: [DONE]\n\n']
  const output = new Response(new ReadableStream({ start(controller) {
    for (const line of lines) {
      controller.enqueue(new TextEncoder().encode(line.slice(0, 10)))
      controller.enqueue(new TextEncoder().encode(line.slice(10)))
    }
    controller.close()
  } }).pipeThrough(cleanChatErrors()))
  const text = await output.text()
  assert.equal(text.includes(raw), false)
  assert.equal(text.includes('authorization'), false)
  assert.equal(text.includes('"arguments":"abc"'), true)
  assert.equal(text.includes('[DONE]'), true)
  assert.equal(text.includes('upstream_error'), true)
})

test('normalizeTailDeveloperMessages keeps leading system messages intact and converts non-leading system updates to developer', () => {
  const messages = [
    { role: 'system', content: 'immutable system prompt' },
    { role: 'user', content: 'task prompt' },
    { role: 'assistant', content: 'calling tool' },
    { role: 'tool', tool_call_id: 'c1', content: 'result' },
    { role: 'system', content: 'Skill Repository Update: skills/bump.bump' },
    { role: 'developer', content: 'already developer' },
  ]
  normalizeTailDeveloperMessages(messages)
  assert.deepEqual(messages.map(m => m.role), ['system', 'user', 'assistant', 'tool', 'developer', 'developer'])
})
