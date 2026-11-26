import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { CHAT_TRANSPORT_POLICY, chatResponseStream, createChatAttempt, createChatTransport } from './chat-transport'

// No provider or credential discovery. The served-stream regression uses loopback only.
const url = 'https://generation.example.invalid/responses'
const bytes = (value: string) => new TextEncoder().encode(value)
const text = (value: Uint8Array) => new TextDecoder().decode(value)

function streamFixture() {
  let source!: ReadableStreamDefaultController<Uint8Array>
  let cancelled = false
  const input = new ReadableStream<Uint8Array>({
    start(controller) { source = controller },
    cancel() { cancelled = true },
  })
  return { input, push: (value: string) => source.enqueue(bytes(value)), close: () => source.close(),
    fail: () => source.error(new Error('PRIVATE_UPSTREAM_DETAIL')), cancelled: () => cancelled }
}

test('generation fetch remains identity-preserving and scoped across concurrent requests', async () => {
  const received: unknown[][] = []
  const transport = createChatTransport(async (input, init) => { received.push([input, init]); return new Response('ok') })
  const first = createChatAttempt(new AbortController()), second = createChatAttempt(new AbortController())
  const init = { method: 'POST', body: 'public-fixture-body' }
  await Promise.all([
    transport.run(first, async () => { await Promise.resolve(); await transport.fetch(url, init) }),
    transport.run(second, async () => { await Promise.resolve(); await transport.fetch(url, init) }),
  ])
  assert.equal(received.length, 2)
  for (const row of received) { assert.equal(row[0], url); assert.equal(row[1], init) }
  assert.equal(first.snapshot().dispatched_attempts, 1)
  assert.equal(second.snapshot().dispatched_attempts, 1)
  assert.throws(() => transport.fetch(url, init), /chat_transport_scope_missing/)
  assert.equal(received.length, 2)
})

test('an abandoned partial call stays visible but replay cannot dispatch or complete it', async () => {
  const controller = new AbortController()
  const attempt = createChatAttempt(controller)
  const source = streamFixture()
  let dispatched = 0
  const transport = createChatTransport(async () => { dispatched++; return new Response(source.input) })
  const response = await transport.run(attempt, () => transport.fetch(url, { method: 'POST' }))
  const ends: string[] = []
  let chunks = 0
  const downstream = chatResponseStream(response.body!.getReader(), {
    signal: controller.signal, attempt, onEnd: status => ends.push(status),
    onChunk() { chunks++ }, onCancel() { controller.abort() },
  }).getReader()
  // Match the escaped incomplete call before OMP drops its accumulator. Even
  // a subsequent valid response must never make these bytes a completed call.
  const partial = 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"abandoned","function":{"name":"run_code","arguments":"{\\\"code\\\":\\\"return 1\\\" "}}]}}]}\n\n'
  source.push(partial)
  const first = await downstream.read()
  assert.equal(text(first.value!), partial)
  assert.equal(chunks, 1)
  assert.deepEqual(ends, []) // Incremental delivery, not end-of-call buffering.
  await assert.rejects(transport.run(attempt, () => transport.fetch(url, { method: 'POST' })), /chat_retry_blocked/)
  const failure = await downstream.read()
  assert.match(text(failure.value!), /"code":"chat_retry_blocked"/)
  assert.equal(text(failure.value!).includes('[DONE]'), false)
  assert.equal((await downstream.read()).done, true)
  assert.deepEqual(ends, ['retry-blocked'])
  assert.equal(dispatched, 1)
  assert.equal(source.cancelled(), true)
  assert.deepEqual(attempt.snapshot(), {
    ...CHAT_TRANSPORT_POLICY, dispatched_attempts: 1, blocked_retries: 1, automatic_retries: 0,
    first_attempt_outcome: 'response', first_http_status: 200, upstream_failure_cause: null,
  })
})

test('pre-response HTTP and transport failures retain primary evidence on blocked retry', async () => {
  for (const mode of ['http', 'network']) {
    const controller = new AbortController(), attempt = createChatAttempt(controller)
    let dispatched = 0
    const transport = createChatTransport(async () => {
      dispatched++
      if (mode === 'network') throw new Error('PRIVATE_PROVIDER_DETAIL')
      return new Response('PRIVATE_PROVIDER_DETAIL', { status: 429 })
    })
    await transport.run(attempt, () => transport.fetch(url)).catch(() => {})
    await assert.rejects(transport.run(attempt, () => transport.fetch(url)), /chat_retry_blocked/)
    assert.equal(dispatched, 1)
    assert.equal(attempt.snapshot().first_attempt_outcome, mode === 'http' ? 'response' : 'transport_error')
    assert.equal(attempt.snapshot().first_http_status, mode === 'http' ? 429 : null)
    assert.equal(JSON.stringify(attempt.snapshot()).includes('PRIVATE_PROVIDER_DETAIL'), false)
  }
})

test('normal streaming including provider refusal is unchanged and not classified as replay', async () => {
  const controller = new AbortController(), attempt = createChatAttempt(controller)
  const source = streamFixture(), ends: string[] = []
  const transport = createChatTransport(async () => new Response(source.input))
  const response = await transport.run(attempt, () => transport.fetch(url))
  const downstream = chatResponseStream(response.body!.getReader(), {
    signal: controller.signal, attempt, onEnd: status => ends.push(status), onChunk() {}, onCancel() { controller.abort() },
  }).getReader()
  const first = 'data: {"choices":[{"delta":{"refusal":"Cannot assist"}}]}\n\n'
  source.push(first)
  assert.equal(text((await downstream.read()).value!), first)
  assert.deepEqual(ends, [])
  const tail = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
  source.push(tail)
  source.close()
  assert.equal(text((await downstream.read()).value!), tail)
  assert.equal((await downstream.read()).done, true)
  assert.deepEqual(ends, ['end'])
  assert.equal(attempt.snapshot().blocked_retries, 0)
})

for (const [cause, status, code] of [
  ['abort', 'aborted', 'chat_request_aborted'],
  ['read', 'stream-error', 'chat_stream_interrupted'],
] as const) test(`served ${cause} fails only that response, with no retry or successful end`, async () => {
  const controller = new AbortController(), attempt = createChatAttempt(controller)
  const source = streamFixture(), ends: string[] = []
  const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch(req) {
    if (new URL(req.url).pathname === '/health') return new Response('ready')
    const body = chatResponseStream(source.input.getReader(), { signal: controller.signal, attempt,
      onEnd: value => ends.push(value), onChunk() {}, onCancel() { controller.abort() } })
    return new Response(body, { headers: { 'content-type': 'text/event-stream' } })
  } })
  try {
    const first = 'data: {"choices":[]}\n\n'
    source.push(first)
    const body = (await fetch(server.url)).body!.getReader()
    assert.equal(text((await body.read()).value!), first)
    if (cause === 'abort') controller.abort()
    else source.fail()
    const rest = text((await body.read()).value!)
    assert.equal(JSON.parse(rest.slice('data: '.length)).error.code, code)
    assert.doesNotMatch(rest, /\[DONE\]|PRIVATE_UPSTREAM_DETAIL/)
    assert.equal((await body.read()).done, true)
    assert.deepEqual(ends, [status])
    assert.equal(attempt.snapshot().blocked_retries, 0)
    if (cause === 'abort') assert.equal(source.cancelled(), true)
    assert.equal(await (await fetch(new URL('/health', server.url))).text(), 'ready')
  } finally { await server.stop(true) }
})

test('disconnecting one HTTP consumer releases its reader and leaves the server available', async () => {
  const client = new AbortController(), source = streamFixture()
  const ended = Promise.withResolvers<string>()
  const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch(req) {
    if (new URL(req.url).pathname === '/health') return new Response('ready')
    const controller = new AbortController()
    return new Response(chatResponseStream(source.input.getReader(), {
      signal: AbortSignal.any([controller.signal, req.signal]), attempt: createChatAttempt(controller),
      onEnd: status => ended.resolve(status), onChunk() {}, onCancel() { controller.abort() },
    }), { headers: { 'content-type': 'text/event-stream' } })
  } })
  try {
    source.push('data: {"choices":[]}\n\n')
    const response = await fetch(server.url, { signal: client.signal })
    const reader = response.body!.getReader()
    assert.equal((await reader.read()).done, false)
    client.abort()
    assert.ok(['aborted', 'cancelled'].includes(await ended.promise))
    assert.equal(source.cancelled(), true)
    assert.equal(await (await fetch(new URL('/health', server.url))).text(), 'ready')
  } finally { await server.stop(true) }
})
