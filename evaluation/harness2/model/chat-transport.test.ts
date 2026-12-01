import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { CHAT_TRANSPORT_POLICY, chatResponseStream, createChatAttempt, createChatTransport, parseRetryAfterMs } from './chat-transport'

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

test('pre-response 429 backoff honors retry-after, succeeds without leaking body, and still blocks post-2xx replay', async () => {
  const controller = new AbortController()
  const sleeps: number[] = []
  const attempt = createChatAttempt(controller, {
    maxRetries: 3,
    maxSingleDelayMs: 360_000,
    maxTotalDelayMs: 600_000,
    baseDelayMs: 5_000,
    jitterMs: () => 500,
    sleep: async (ms) => { sleeps.push(ms) },
  })
  let calls = 0
  const transport = createChatTransport(async () => {
    calls++
    if (calls === 1) {
      return new Response('{"error":{"type":"rate_limit_error","code":"turn_rate_limit_exceeded","message":"PRIVATE_RATE_DETAIL"}}', {
        status: 429,
        headers: { 'retry-after': '12' },
      })
    }
    return new Response('ok', { status: 200 })
  })
  const response = await transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' }))
  assert.equal(response.status, 200)
  assert.equal(calls, 2)
  assert.deepEqual(sleeps, [12_500])
  const snap = attempt.snapshot()
  assert.equal(snap.retry_policy, 'pre_response_backoff_only')
  assert.equal(snap.dispatched_attempts, 2)
  assert.equal(snap.automatic_retries, 1)
  assert.equal(snap.first_http_status, 429)
  assert.equal(snap.last_http_status, 200)
  assert.equal(snap.backoff_events?.length, 1)
  assert.equal(snap.backoff_events?.[0].http_status, 429)
  assert.equal(snap.backoff_events?.[0].retry_after_ms, 12_000)
  assert.equal(JSON.stringify(snap).includes('PRIVATE_RATE_DETAIL'), false)
  // Post-2xx replay initiated by caller/SDK is still strictly blocked.
  await assert.rejects(transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' })), /chat_retry_blocked/)
  assert.equal(calls, 2)
  assert.equal(attempt.snapshot().blocked_retries, 1)
})

test('terminal quota errors, x-should-retry=false, and oversized retry-after fail fast with zero retries', async () => {
  const cases: Array<{ name: string; status: number; headers?: HeadersInit; body: string }> = [
    { name: 'credit_balance_exhausted', status: 429, body: '{"error":{"code":"credit_balance_exhausted"}}' },
    { name: 'insufficient_quota', status: 429, body: '{"error":{"type":"insufficient_quota"}}' },
    { name: 'x-should-retry-false', status: 429, headers: { 'x-should-retry': 'false' }, body: '{"error":{"code":"rate_limit"}}' },
    { name: 'oversized-retry-after', status: 429, headers: { 'retry-after': '50000' }, body: '{"error":{"code":"turn_rate_limit_exceeded"}}' },
  ]
  for (const item of cases) {
    const controller = new AbortController()
    let slept = false, calls = 0
    const attempt = createChatAttempt(controller, {
      maxRetries: 3, maxSingleDelayMs: 360_000, maxTotalDelayMs: 600_000,
      jitterMs: () => 0, sleep: async () => { slept = true },
    })
    const transport = createChatTransport(async () => {
      calls++
      return new Response(item.body, { status: item.status, headers: item.headers })
    })
    const res = await transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' }))
    assert.equal(res.status, item.status, item.name)
    assert.equal(calls, 1, item.name)
    assert.equal(slept, false, item.name)
    assert.equal(attempt.snapshot().automatic_retries, 0, item.name)
  }
})

test('aborting during pre-response 429 backoff cancels immediately without dispatching a retry', async () => {
  const controller = new AbortController()
  const reqAbort = new AbortController()
  let calls = 0
  const attempt = createChatAttempt(controller, {
    maxRetries: 3, maxSingleDelayMs: 60_000, maxTotalDelayMs: 120_000, jitterMs: () => 0,
  })
  const transport = createChatTransport(async () => {
    calls++
    return new Response('{"error":{"code":"turn_rate_limit_exceeded"}}', { status: 429, headers: { 'retry-after': '30' } })
  })
  const pending = transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}', signal: reqAbort.signal }))
  await new Promise(resolve => setTimeout(resolve, 25))
  assert.equal(attempt.isBackingOff(), true)
  reqAbort.abort()
  await assert.rejects(pending, /chat_request_aborted/)
  assert.equal(calls, 1)
  assert.equal(attempt.isBackingOff(), false)
  assert.equal(attempt.snapshot().backoff_events?.length, 1)
})

test('chatResponseStream emits SSE keepalive comments only while backing off and never triggers onChunk', async () => {
  const controller = new AbortController()
  const releaseSleep = Promise.withResolvers<void>()
  const attempt = createChatAttempt(controller, {
    maxRetries: 2, maxSingleDelayMs: 60_000, maxTotalDelayMs: 120_000, jitterMs: () => 0,
    sleep: async () => { await releaseSleep.promise },
  })
  const source = streamFixture()
  let chunks = 0, ends: string[] = []
  const transport = createChatTransport(async () => {
    if (attempt.snapshot().dispatched_attempts === 1) {
      return new Response('{"error":{"code":"turn_rate_limit_exceeded"}}', { status: 429, headers: { 'retry-after': '1' } })
    }
    return new Response('ok', { status: 200 })
  })
  const dispatchPromise = transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' }))
  const downstream = chatResponseStream(source.input.getReader(), {
    signal: controller.signal, attempt, keepaliveIntervalMs: 15,
    onEnd: status => ends.push(status), onChunk() { chunks++ }, onCancel() { controller.abort() },
  }).getReader()
  const first = await downstream.read()
  assert.equal(text(first.value!), ': keepalive\n\n')
  assert.equal(chunks, 0)
  releaseSleep.resolve()
  assert.equal((await dispatchPromise).status, 200)
  source.push('data: {"choices":[]}\n\n')
  source.close()
  let sawData = false
  while (true) {
    const next = await downstream.read()
    if (next.done) break
    if (text(next.value!).includes('data: {"choices":[]}')) sawData = true
  }
  assert.equal(sawData, true)
  assert.equal(chunks, 1)
  assert.deepEqual(ends, ['end'])
})

test('parseRetryAfterMs handles retry-after-ms, numeric seconds, HTTP-date, and ratelimit headers', () => {
  const now = Date.UTC(2026, 11, 1, 15, 0, 0)
  assert.equal(parseRetryAfterMs(new Headers({ 'retry-after-ms': '2500' }), now), 2500)
  assert.equal(parseRetryAfterMs(new Headers({ 'retry-after': '197' }), now), 197_000)
  assert.equal(parseRetryAfterMs(new Headers({ 'retry-after': 'Tue, 01 Dec 2026 15:01:00 GMT' }), now), 60_000)
  assert.equal(parseRetryAfterMs(new Headers({ 'x-ratelimit-reset-after': '42' }), now), 42_000)
  assert.equal(parseRetryAfterMs(new Headers({}), now), undefined)
})

test('hung pre-headers fetch times out at attemptHeadersTimeoutMs, retries cleanly, and still blocks post-2xx replay', async () => {
  const controller = new AbortController()
  const sleeps: number[] = []
  const attempt = createChatAttempt(controller, {
    maxRetries: 2,
    maxSingleDelayMs: 60_000,
    maxTotalDelayMs: 120_000,
    attemptHeadersTimeoutMs: 25,
    baseDelayMs: 100,
    jitterMs: () => 0,
    sleep: async (ms) => { sleeps.push(ms) },
  })
  let calls = 0
  const transport = createChatTransport(async (_input, init) => {
    calls++
    if (calls === 1) {
      return await new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new Error('aborted_by_headers_timeout')), { once: true })
      })
    }
    return new Response('ok', { status: 200 })
  })
  const res = await transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' }))
  assert.equal(res.status, 200)
  assert.equal(calls, 2)
  assert.deepEqual(sleeps, [100])
  const snap = attempt.snapshot()
  assert.equal(snap.first_attempt_outcome, 'transport_error')
  assert.equal(snap.automatic_retries, 1)
  assert.equal(snap.last_http_status, 200)
  assert.equal(snap.backoff_events?.length, 1)
  assert.equal(snap.backoff_events?.[0].http_status, 0)
  await assert.rejects(transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' })), /chat_retry_blocked/)
})

test('transient pre-headers network error retries cleanly while caller abort fails immediately', async () => {
  const controller = new AbortController()
  let calls = 0
  const attempt = createChatAttempt(controller, {
    maxRetries: 2,
    maxSingleDelayMs: 60_000,
    maxTotalDelayMs: 120_000,
    baseDelayMs: 50,
    jitterMs: () => 0,
    sleep: async () => {},
  })
  const transport = createChatTransport(async () => {
    calls++
    if (calls === 1) throw new Error('ECONNRESET')
    return new Response('ok', { status: 200 })
  })
  const res = await transport.run(attempt, () => transport.fetch(url, { method: 'POST', body: '{}' }))
  assert.equal(res.status, 200)
  assert.equal(calls, 2)
  assert.equal(attempt.snapshot().automatic_retries, 1)
  assert.equal(attempt.snapshot().backoff_events?.[0].http_status, 0)
})
