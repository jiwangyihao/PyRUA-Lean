import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { CHAT_TRANSPORT_POLICY, chatResponseStream, createChatAttempt, createChatTransport } from './chat-transport'

// Synthetic transport only. No auth discovery, gateway process or network calls.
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
  return { input, push: (value: string) => source.enqueue(bytes(value)), close: () => source.close(), cancelled: () => cancelled }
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

test('client abort is distinct from replay and closes a stalled native encoder', async () => {
  const controller = new AbortController(), attempt = createChatAttempt(controller)
  const source = streamFixture(), ends: string[] = []
  const downstream = chatResponseStream(source.input.getReader(), {
    signal: controller.signal, attempt, onEnd: status => ends.push(status), onChunk() {}, onCancel() { controller.abort() },
  }).getReader()
  const pending = downstream.read()
  controller.abort()
  await assert.rejects(pending, /Chat stream interrupted/)
  assert.deepEqual(ends, ['aborted'])
  assert.equal(attempt.snapshot().blocked_retries, 0)
  assert.equal(source.cancelled(), true)
})
