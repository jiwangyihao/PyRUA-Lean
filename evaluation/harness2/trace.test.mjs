import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { apply } from './trace.mjs'

test('trace bytes exclude reasoning in native fork lifecycle and stream envelopes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'pyrua-trace-privacy-'))
  const path = join(directory, 'trace.jsonl')
  const previous = process.env.PYRUALEAN_BENCH_TRACE
  const episode = process.env.PYRUALEAN_MODEL_EPISODE
  process.env.PYRUALEAN_BENCH_TRACE = path
  process.env.PYRUALEAN_MODEL_EPISODE = 'offline-privacy-fixture'
  const listeners = new Map()
  const sentinel = 'REASONING_SENTINEL_MUST_NEVER_REACH_TRACE_BYTES'
  try {
    apply({ on(name, listener) { listeners.set(name, listener) }, get() { return undefined } })
    const identity = { runId: 'run1', id: 'child1', provider: 'fork', local: true }
    listeners.get('subagent/start')({ ...identity, label: 'implement: skills/a.a', prompt: sentinel })
    listeners.get('subagent/end')({ ...identity, stopReason: 'completed', diagnostic: sentinel,
      lastAssistantMessage: { role: 'assistant', content: [
        { type: 'reasoning', text: sentinel }, { type: 'text', text: 'public completion' },
      ] }, reasoning: sentinel })
    const agent = { id: 'parent', session: { id: 'session1' } }
    listeners.get('agent/assistant-stream')({ agent, frame: { type: 'chunk', attemptId: 'attempt1',
      chunk: { type: 'reasoning-delta', text: sentinel } } })
    listeners.get('agent/assistant-stream')({ agent, frame: { type: 'chunk', attemptId: 'attempt1',
      chunk: { type: 'block-end', block: { type: 'reasoning', text: sentinel } } } })
    const request = { sessionId: 'session1', provider: 'omp-codex', model: 'openai-codex/gpt-6-astra',
      tools: [{ name: 'run_code', description: 'Execute code', parameters: { type: 'object' } }],
      messages: [{ role: 'assistant', content: [{ type: 'reasoning', text: sentinel }] }],
      system: sentinel }
    const original = JSON.stringify(request)
    const stream = Symbol('native-stream')
    assert.equal(listeners.get('llm/stream')(request, () => stream), stream)
    assert.equal(JSON.stringify(request), original, 'schema observation must not mutate the request')
    const bytes = await readFile(path, 'utf8')
    assert.ok(!bytes.includes(sentinel), 'all persisted trace bytes must be reasoning-free')
    assert.ok(!bytes.includes('lastAssistantMessage'))
    const records = bytes.trim().split('\n').map(line => JSON.parse(line))
    const end = records.find(row => row.event === 'subagent/end')
    assert.deepEqual(Object.keys(end).sort(), ['event', 'at', 'monotonicNs', 'episode', 'runId', 'id', 'provider', 'local', 'stopReason'].sort())
    assert.equal(end.stopReason, 'completed')
    assert.deepEqual(records.find(row => row.event === 'harness2/run-code-schema').tool, request.tools[0])
  } finally {
    if (previous === undefined) delete process.env.PYRUALEAN_BENCH_TRACE
    else process.env.PYRUALEAN_BENCH_TRACE = previous
    if (episode === undefined) delete process.env.PYRUALEAN_MODEL_EPISODE
    else process.env.PYRUALEAN_MODEL_EPISODE = episode
    await rm(directory, { recursive: true, force: true })
  }
})
