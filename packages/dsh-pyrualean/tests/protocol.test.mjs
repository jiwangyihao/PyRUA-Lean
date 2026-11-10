import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { test } from 'node:test'
import { assertSurface, canonicalJson, digestManifest, EpisodeGate, initialContent, isModelOutput, PROTOCOL, READY_SCHEMA, robotResponse, validateReady } from '../lib/protocol.js'

const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aOc8AAAAASUVORK5CYII='
function ready() {
  const manifest = {
    protocol: PROTOCOL, robot: 'fixture.Robot', primitives: 'no-vla', api_reference: 'Fixture only.', result_contract: 'complete JSON',
    tools: ['robot_call', 'robot_get', 'finish'].map(name => ({ name, description: name, input_schema: { type: 'object', additionalProperties: false } })),
  }
  return {
    schema: READY_SCHEMA, protocol: PROTOCOL, episode_id: 'test-episode', mcp_url: 'http://127.0.0.1:12345/mcp',
    token_env: 'PYRUALEAN_ROBOT_TOKEN', robot: 'fixture', primitives: 'no-vla', surface_manifest: manifest, surface_digest: digestManifest(manifest),
    prompt: 'A deterministic policy fixture, not a simulator.', images: [], deadline_ms: Date.now() + 60_000, max_turns: 2, out_dir: '/tmp/test-episode',
  }
}
function response(value, { terminal = false, reason = null } = {}) {
  return { isError: false, value: { content: [], structuredContent: { ...value, episode: { id: 'test-episode', terminal, reason } } } }
}

test('readiness rejects wrong protocol, expired deadlines, digest drift, unsafe endpoints and token names', () => {
  const value = ready()
  assert.equal(validateReady(value), value)
  for (const override of [
    { protocol: 'legacy' }, { schema: 'legacy' }, { deadline_ms: 0 }, { max_turns: 0 },
    { surface_digest: '0'.repeat(64) }, { mcp_url: 'http://example.com:1234/mcp' },
    { mcp_url: 'http://secret@127.0.0.1:1234/mcp' }, { token_env: 'PATH' },
  ]) assert.throws(() => validateReady({ ...value, ...override }))
})

test('canonical manifest ordering matches Python Unicode scalar ordering', () => {
  assert.equal(canonicalJson({ z: '雪', a: { q: 1, b: null } }), '{"a":{"b":null,"q":1},"z":"雪"}')
  const later = String.fromCodePoint(0x10000)
  const earlier = String.fromCodePoint(0xe000)
  assert.equal(canonicalJson({ [later]: 1, [earlier]: 2 }), `{${JSON.stringify(earlier)}:2,${JSON.stringify(later)}:1}`)
  assert.throws(() => canonicalJson({ bad: Infinity }))
})

test('initial images are validated and delivered as SDK image blocks, never base64 prompt text', () => {
  const image = { mimeType: 'image/png', data: png, sha256: createHash('sha256').update(Buffer.from(png, 'base64')).digest('hex') }
  const value = validateReady({ ...ready(), images: [image] })
  const blocks = initialContent(value)
  assert.equal(blocks[1].type, 'image')
  assert.equal(blocks[1].data, png)
  assert.ok(!blocks[0].text.includes(png))
  assert.throws(() => validateReady({ ...value, images: [{ ...image, sha256: '0'.repeat(64) }] }))
  assert.throws(() => validateReady({ ...value, images: [{ ...image, data: `${png} ` }] }))
})

test('discovery must match all three complete schemas and reject additional tools', () => {
  const value = ready()
  const definitions = value.surface_manifest.tools.map(tool => ({ name: `mcp__pyrualean__${tool.name}`, description: tool.description, parameters: tool.input_schema }))
  assert.doesNotThrow(() => assertSurface(value, definitions))
  assert.throws(() => assertSurface(value, [...definitions, { name: 'shell', description: '', parameters: {} }]))
  assert.throws(() => assertSurface(value, definitions.map((tool, index) => index ? tool : { ...tool, parameters: {} })))
})

test('complete structured arrays, dataclass fields and explicit special values pass untouched', () => {
  const data = { value: { array: Array.from({ length: 20_000 }, (_, index) => index), computed: 47, nested: { nan: 'NaN', bytes: { encoding: 'base64', data: 'AAE=' } } } }
  const result = response(data)
  assert.equal(robotResponse(result), result.value.structuredContent)
  assert.equal(robotResponse(result).value.array.length, 20_000)
  assert.deepEqual(robotResponse(result).value, data.value)
})

test('failed finish remains recoverable, successful finish is not benchmark success', () => {
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__finish', response({ error: 'builtins.ValueError: invalid status' }))
  assert.equal(gate.embodied.terminal, false)
  assert.equal(gate.admitTool('mcp__pyrualean__robot_get', true), undefined)
  gate.observe('mcp__pyrualean__finish', response({ ok: true, status: 'success', summary: 'Declared, not scored.' }, { terminal: true, reason: 'finished' }))
  assert.equal(gate.embodied.terminal, true)
  assert.equal(gate.embodied.declaration.status, 'success')
  assert.ok(!('solved' in gate.snapshot()))
  assert.ok(!('benchmark_success' in gate.snapshot()))
  assert.equal(gate.admitStep(), false)
  assert.match(gate.admitTool('mcp__pyrualean__robot_call', true), /episode_terminal/)
})

test('bridge error text preserves failed-finish recovery without parsing exception wording', () => {
  const gate = new EpisodeGate(ready())
  const envelope = { error: 'builtins.ValueError: invalid finish', episode: { id: 'test-episode', terminal: false, reason: null } }
  gate.observe('mcp__pyrualean__finish', { isError: true, error: { message: JSON.stringify(envelope) } })
  assert.equal(gate.denial(), undefined)
  gate.observe('mcp__pyrualean__robot_call', { isError: true, error: { message: 'socket closed; effects uncertain' } })
  assert.equal(gate.stopReason, 'robot_transport_error')
  assert.equal(gate.embodied.terminal, false)
})

test('terminal latch survives failed program suffix and prevents every later admission', () => {
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__finish', response({ ok: true, status: 'failure', summary: 'Stopped.' }, { terminal: true, reason: 'finished' }))
  gate.observe('run_code', { isError: true, error: { message: 'suffix threw' } })
  assert.equal(gate.embodied.reason, 'finished')
  assert.equal(gate.embodied.declaration.status, 'failure')
  for (const name of ['run_code', 'mcp__pyrualean__finish', 'mcp__pyrualean__robot_get']) assert.ok(gate.admitTool(name, name !== 'run_code'))
  assert.equal(gate.admitStep(), false)
})

test('direct robot calls, foreign episodes, extra capabilities and generations are refused', () => {
  const gate = new EpisodeGate(ready())
  assert.ok(gate.admitTool('mcp__pyrualean__robot_call', false))
  assert.ok(gate.admitTool('shell', true))
  assert.equal(gate.admitTool('run_code', false), undefined)
  assert.equal(gate.admitStep(), true)
  assert.equal(gate.admitStep(), true)
  assert.equal(gate.admitStep(), false)
  assert.equal(gate.stopReason, 'generation_limit')
  assert.equal(gate.programResults, 0)
  const foreign = new EpisodeGate(ready())
  foreign.observe('mcp__pyrualean__finish', { isError: false, value: { structuredContent: { episode: { id: 'other', terminal: true, reason: 'finished' } } } })
  assert.equal(foreign.embodied.terminal, false)
  assert.equal(foreign.stopReason, 'invalid_robot_response')
})

test('backend terminal metadata closes admission independently of model finish', () => {
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__robot_call', response({ error: 'fixture.BackendTerminal' }, { terminal: true, reason: 'backend_terminal' }))
  assert.equal(gate.embodied.reason, 'backend_terminal')
  assert.equal(gate.embodied.declaration, null)
  assert.equal(gate.admitStep(), false)
})

test('image preparation preserves forty chargeable attempts, but not a forty-first', () => {
  const now = 1_000
  const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 3_600_000, max_turns: 40 })
  const rejected = {
    type: 'finish',
    reason: { kind: 'error', failure: { code: 'IMAGE_OFFLOAD_REQUIRED', message: 'Image preparation failed', offloadImages: 10 } },
  }
  for (let step = 0; step < 40; step++) {
    assert.equal(gate.admitStep(now), true)
    if (step === 20 || step === 30) {
      assert.equal(gate.beginProviderAttempt(), true)
      assert.equal(gate.attemptHasOutput, false)
      gate.observeModelChunk({ type: 'usage', usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0 } })
      assert.equal(gate.observeModelChunk(rejected), true)
      assert.equal(gate.observeModelChunk(rejected), false)
    }
    assert.equal(gate.beginProviderAttempt(), true)
    gate.observeModelChunk({ type: 'text-delta', index: 0, text: 'Model response' })
    assert.equal(gate.attemptHasOutput, true)
  }
  const counts = gate.snapshot().counts
  assert.equal(counts.admitted_generations, 40)
  assert.equal(counts.provider_attempts, 42)
  assert.equal(counts.image_offload_attempts, 2)
  assert.equal(gate.stopReason, null)
  assert.equal(gate.beginProviderAttempt(), false)
  assert.equal(gate.stopReason, 'generation_limit')
})

test('partial output and positive usage cannot receive an image preparation exemption', () => {
  const now = 1_000
  for (const output of [
    { type: 'text-delta', index: 0, text: 'Partial response' },
    { type: 'usage', usage: { inputTokens: 1, outputTokens: 0 } },
  ]) {
    const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 60_000, max_turns: 1 })
    assert.equal(gate.admitStep(now), true)
    assert.equal(gate.beginProviderAttempt(), true)
    gate.observeModelChunk(output)
    assert.equal(gate.attemptHasOutput, true)
    assert.equal(gate.observeModelChunk({
      type: 'finish',
      reason: { kind: 'error', failure: { code: 'IMAGE_OFFLOAD_REQUIRED', message: 'Image preparation failed', offloadImages: 10 } },
    }), false)
    assert.equal(gate.imageOffloadAttempts, 0)
    assert.equal(gate.beginProviderAttempt(), false)
    assert.equal(gate.stopReason, 'generation_limit')
  }
})

test('only a positive integer image-offload rejection qualifies for the exemption', () => {
  const now = 1_000
  for (const failure of [
    { code: 'TRANSPORT', offloadImages: 10 },
    { code: 'IMAGE_OFFLOAD_REQUIRED' },
    { code: 'IMAGE_OFFLOAD_REQUIRED', offloadImages: 0 },
    { code: 'IMAGE_OFFLOAD_REQUIRED', offloadImages: 1.5 },
  ]) {
    const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 60_000, max_turns: 1 })
    assert.equal(gate.admitStep(now), true)
    assert.equal(gate.beginProviderAttempt(), true)
    assert.equal(gate.observeModelChunk({
      type: 'finish',
      reason: { kind: 'error', failure: { message: 'Fixture request failure', ...failure } },
    }), false)
    assert.equal(gate.imageOffloadAttempts, 0)
    assert.equal(gate.beginProviderAttempt(), false)
  }
})

test('rate limits follow the capped upstream schedule without spending extra generations', () => {
  const now = 1_000
  const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 3_600_000 })
  assert.equal(gate.admitStep(now), true)
  for (const expected of [5_000, 10_000, 20_000, 40_000, 80_000, 120_000, 120_000]) {
    gate.providerAttempts++
    assert.equal(gate.rateLimitPause(() => 0.5, now), expected)
  }
  assert.equal(gate.denial(now), undefined)
  const counts = gate.snapshot().counts
  assert.equal(counts.admitted_generations, 1)
  assert.equal(counts.provider_attempts, 7)
  assert.equal(counts.rate_limited_attempts, 7)
  assert.equal(counts.rate_limit_wait_ms, 395_000)
})

test('rate-limit jitter spans half to one-and-a-half times the base and rounds milliseconds', () => {
  const now = 1_000
  for (const sample of [0, 0.5, 1]) {
    const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 3_600_000 })
    assert.equal(gate.admitStep(now), true)
    for (const base of [5_000, 10_000, 20_000, 40_000, 80_000, 120_000, 120_000]) {
      assert.equal(gate.rateLimitPause(() => sample, now), Math.round(base * (0.5 + sample)))
    }
  }
  const rounded = new EpisodeGate({ ...ready(), deadline_ms: now + 60_000 })
  assert.equal(rounded.admitStep(now), true)
  assert.equal(rounded.rateLimitPause(() => 0.500125, now), 5_001)
  assert.equal(rounded.rateLimitWaitMs, 5_001)
})

test('transient failures schedule ten re-issues and count the unretried eleventh failure', () => {
  const now = 1_000
  const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 3_600_000 })
  assert.equal(gate.admitStep(now), true)
  for (const expected of [2_000, 4_000, 6_000, 8_000, 10_000, 12_000, 14_000, 16_000, 18_000, 20_000]) {
    gate.providerAttempts++
    assert.equal(gate.transientPause(now), expected)
  }
  gate.providerAttempts++
  assert.equal(gate.transientPause(now), undefined)
  const counts = gate.snapshot().counts
  assert.equal(counts.admitted_generations, 1)
  assert.equal(counts.provider_attempts, 11)
  assert.equal(counts.transient_failed_attempts, 11)
  assert.equal(counts.transient_wait_ms, 110_000)
})

test('mixed failure schedules stay independent and reset on each admitted step', () => {
  const now = 1_000
  const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 3_600_000 })
  assert.equal(gate.admitStep(now), true)
  assert.deepEqual([
    gate.rateLimitPause(() => 0.5, now), gate.transientPause(now),
    gate.rateLimitPause(() => 0.5, now), gate.transientPause(now),
    gate.rateLimitPause(() => 0.5, now), gate.transientPause(now),
  ], [5_000, 2_000, 10_000, 4_000, 20_000, 6_000])
  assert.equal(gate.admitStep(now), true)
  assert.equal(gate.transientPause(now), 2_000)
  assert.equal(gate.rateLimitPause(() => 0.5, now), 5_000)
  assert.equal(gate.admittedGenerations, 2)
  assert.equal(gate.rateLimitedAttempts, 4)
  assert.equal(gate.rateLimitWaitMs, 40_000)
  assert.equal(gate.transientFailedAttempts, 4)
  assert.equal(gate.transientWaitMs, 14_000)
})

test('both waits are bounded by the deadline and expired failures are still counted', () => {
  const now = 1_000
  const rate = new EpisodeGate({ ...ready(), deadline_ms: now + 1_234 })
  const transient = new EpisodeGate({ ...ready(), deadline_ms: now + 1_234 })
  assert.equal(rate.admitStep(now), true)
  assert.equal(transient.admitStep(now), true)
  assert.equal(rate.rateLimitPause(() => 1, now), 1_234)
  assert.equal(transient.transientPause(now), 1_234)
  assert.equal(rate.rateLimitPause(() => 0.5, now + 1_234), undefined)
  assert.equal(transient.transientPause(now + 1_234), undefined)
  assert.equal(rate.stopReason, 'deadline')
  assert.equal(transient.stopReason, 'deadline')
  assert.equal(rate.rateLimitedAttempts, 2)
  assert.equal(rate.rateLimitWaitMs, 1_234)
  assert.equal(transient.transientFailedAttempts, 2)
  assert.equal(transient.transientWaitMs, 1_234)
})

test('a closed gate records eligible failures without sampling jitter or adding waits', () => {
  const now = 1_000
  const gate = new EpisodeGate({ ...ready(), deadline_ms: now + 60_000 })
  gate.close('host_disposed')
  assert.equal(gate.rateLimitPause(() => { throw new Error('Unexpected jitter sample') }, now), undefined)
  assert.equal(gate.transientPause(now), undefined)
  assert.equal(gate.rateLimitedAttempts, 1)
  assert.equal(gate.transientFailedAttempts, 1)
  assert.equal(gate.rateLimitWaitMs, 0)
  assert.equal(gate.transientWaitMs, 0)
})

test('only finish chunks and entirely zero token usage are not model output', () => {
  const zero = { inputTokens: 0, outputTokens: 0, totalTokens: 0 }
  for (const chunk of [
    { type: 'usage', usage: zero },
    { type: 'usage', usage: { inputTokens: 0, outputTokens: 0 } },
    { type: 'usage', usage: { ...zero, cacheReadTokens: 0, cacheWriteTokens: 0, reasoningTokens: 0 } },
    { type: 'finish', reason: { kind: 'error', failure: { message: 'Fixture rate limit', code: 'RATE_LIMIT' } } },
  ]) assert.equal(isModelOutput(chunk), false)
  for (const chunk of [
    { type: 'text-delta', index: 0, text: 'text' },
    { type: 'text-delta', index: 0, text: '' },
    { type: 'reasoning-delta', index: 0, text: '' },
    { type: 'tool-call-delta', index: 0, id: 'fixture-call', argumentsDelta: '' },
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'block-end', index: 0, block: { type: 'text', text: '' } },
  ]) assert.equal(isModelOutput(chunk), true)
  for (const key of ['inputTokens', 'outputTokens', 'totalTokens', 'cacheReadTokens', 'cacheWriteTokens', 'reasoningTokens']) {
    assert.equal(isModelOutput({ type: 'usage', usage: { ...zero, [key]: 1 } }), true)
  }
})
