import test from 'node:test'
import assert from 'node:assert/strict'
import { observedUsage, catalogEquivalentUsd, suppressUnknownUsage, chatUsageStream } from './usage.mjs'

const prices = { input: 10, output: 50, cacheRead: 1 }
const missingUsageFixture = {
  id: 'fixture-only', object: 'chat.completion.chunk', choices: [],
  // Matches OMP 19.2.0's wire encoding when upstream omitted the usage object.
  usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, prompt_tokens_details: { cached_tokens: 0 } },
}

test('missing upstream usage is unknown, never a measured zero-dollar request', () => {
  assert.equal(observedUsage(undefined), null)
  assert.equal(observedUsage(missingUsageFixture.usage), null)
  assert.equal(catalogEquivalentUsd(missingUsageFixture.usage, prices), null)
  const response = structuredClone(missingUsageFixture)
  assert.equal(suppressUnknownUsage(response), true)
  assert.equal(Object.hasOwn(response, 'usage'), false)
  assert.equal(observedUsage(response.usage), null)
})

test('positive provider counters and catalog-equivalent price remain unchanged', () => {
  const usage = { prompt_tokens: 259, completion_tokens: 39, total_tokens: 298, prompt_tokens_details: { cached_tokens: 0 } }
  const response = { usage }
  assert.equal(observedUsage(usage), usage)
  assert.equal(suppressUnknownUsage(response), false)
  assert.equal(response.usage, usage)
  assert.equal(catalogEquivalentUsd(usage, prices), 0.00454)
  assert.equal(catalogEquivalentUsd({ prompt_tokens: 259, completion_tokens: 39 }, prices), null)
})

test('SSE forwards a real delta before completion and strips only unverifiable usage', async () => {
  let source
  const records = []
  let done = false
  const input = new ReadableStream({ start(controller) { source = controller } })
  const reader = input.pipeThrough(chatUsageStream(value => records.push(value), () => { done = true })).getReader()
  const encoder = new TextEncoder()
  const decoder = new TextDecoder()
  const delta = { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '{"code":"' } }] } }] }
  const firstLine = `data: ${JSON.stringify(delta)}\n`
  source.enqueue(encoder.encode(firstLine + '\n'))
  const first = await reader.read()
  assert.equal(decoder.decode(first.value), firstLine)
  assert.equal(done, false)
  assert.deepEqual(records, [delta])
  // Fragment the unknown-usage record across arbitrary transport boundaries.
  const tail = encoder.encode(`data: ${JSON.stringify(missingUsageFixture)}\n\ndata: [DONE]\n\n`)
  for (let offset = 0; offset < tail.length; offset += 3) source.enqueue(tail.slice(offset, offset + 3))
  source.close()
  let received = decoder.decode(first.value)
  for (;;) {
    const next = await reader.read()
    if (next.done) break
    received += decoder.decode(next.value)
  }
  assert.equal(done, true)
  assert.equal(received.includes('"usage"'), false)
  assert.equal(received.startsWith(firstLine), true)
  assert.equal(received.endsWith('data: [DONE]\n\n'), true)
  assert.equal(records.length, 2)
  assert.equal(observedUsage(records[1].usage), null)
  assert.equal(catalogEquivalentUsd(records[1].usage, prices), null)
})
