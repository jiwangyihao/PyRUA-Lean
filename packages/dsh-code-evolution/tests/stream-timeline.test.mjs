import assert from 'node:assert/strict'
import { mkdtemp, readdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { performance } from 'node:perf_hooks'
import { setTimeout as delay } from 'node:timers/promises'
import { test } from 'node:test'
import { EvolutionFlight } from '../lib/planner.js'
import { resolveAndEvolveCode } from '../lib/resolver.js'
import { LayeredCodeStore } from '../lib/store.js'
import { StreamingCodeEvolutionSession } from '../lib/stream.js'

const definitions = [
  '# @layer primitives\n# @module primitives/a\ndef a(value: int) -> int:\n    """Independent arithmetic helper."""\n    ...\n# === COMPOSITION ===\n',
  '# @layer skills\n# @module skills/b\ndef b(value: int) -> int:\n    """Independent numeric skill."""\n    ...\n# === COMPOSITION ===\n',
  '# @layer workflows\n# @module workflows/c\ndef c(value: int) -> int:\n    """Independent numeric workflow."""\n    ...\n# === COMPOSITION ===\n',
  '# @improve primitives/existing.existing: Handle additional integer values generally.\n\n',
]
const composition = ['# Slow composition decoding, part one.\n', '# Slow composition decoding, part two.\n', '# Slow composition decoding, part three.\n', 'result = a(1) + b(2) + c(3) + existing(4)\n']
const code = definitions.join('') + composition.join('')

async function seed(root) {
  const store = new LayeredCodeStore(root, 'python')
  await store.writeModule({
    modulePath: 'primitives/existing', source: 'def existing(value: int) -> int:\n    return value\n',
    expectedDigest: null, operation: 'implement', reason: 'Timeline fixture',
  })
  return store
}

function timedDispatcher() {
  const started = []
  const finished = []
  const firstLaunch = Promise.withResolvers()
  let active = 0
  let maxActive = 0
  async function run(input, kind) {
    const name = kind === 'implement' ? input.declaration.name : input.targetSymbol.name
    started.push({ name, kind, time: performance.now(), context: input.streamingContext })
    if (started.length === 1) firstLaunch.resolve()
    maxActive = Math.max(maxActive, ++active)
    try {
      await delay(450, undefined, { signal: input.signal })
      finished.push({ name, time: performance.now() })
      return {
        source: `${kind === 'implement' ? input.declaration.signature : 'def existing(value: int) -> int'}:\n    return value + 1\n`,
        summary: `Implemented ${name}`,
      }
    } finally { active-- }
  }
  return {
    started, finished, firstLaunch: firstLaunch.promise, get maxActive() { return maxActive },
    dispatcher: { name: 'deterministic-timeline', implement: input => run(input, 'implement'), improve: input => run(input, 'improve') },
  }
}

test('50ms streaming timeline starts three independent cross-layer declarations and an improvement before decoding ends', { timeout: 15_000 }, async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'code-evo-stream-timeline-'))
  let manager
  try {
    const store = await seed(join(dir, 'streamed'))
    const baselineStore = await seed(join(dir, 'baseline'))
    const timed = timedDispatcher()
    const agent = { id: 'timeline-agent', session: {} }
    const options = { store, dispatcher: timed.dispatcher, primitiveContract: null, agent, signal: new AbortController().signal, maxConcurrentSubagents: 8 }
    manager = new StreamingCodeEvolutionSession({ language: 'python', createFlight: (parent, signal) => new EvolutionFlight({ ...options, agent: parent, signal }) })
    manager.handleFrame(agent, { type: 'start', attemptId: 'timeline', revision: 1, turn: 1, step: 1 })
    let frameIndex = 0
    let revision = 1
    const push = chunk => manager.handleFrame(agent, { type: 'chunk', attemptId: 'timeline', revision: ++revision, index: frameIndex++, time: Date.now(), chunk })
    const delta = argumentsDelta => push({ type: 'tool-call-delta', index: 2, id: 'timeline-call', name: 'run_code', argumentsDelta })
    push({ type: 'text-delta', index: 0, text: 'Each requested helper is independent; use reusable arithmetic functions.' })
    push({ type: 'reasoning-delta', index: 1, text: 'PRIVATE_INTERNAL_TRACE' })
    delta('{"code":"')
    const definitionDecodeTimes = []
    for (const definition of definitions) {
      await delay(50)
      definitionDecodeTimes.push(performance.now())
      delta(JSON.stringify(definition).slice(1, -1))
      // Withhold later signatures until the first has independently dispatched. A
      // decoder waiting for a second definition or the block end cannot pass.
      if (definitionDecodeTimes.length === 1) await timed.firstLaunch
    }
    for (const piece of composition) {
      await delay(50)
      delta(JSON.stringify(piece).slice(1, -1))
    }
    delta('"}')
    const blockEnd = performance.now()
    const toolCall = { type: 'tool-call', id: 'timeline-call', name: 'run_code', arguments: JSON.stringify({ code }) }
    push({ type: 'block-end', index: 2, block: toolCall })
    manager.handleSessionEvent(agent.session, { type: 'assistant/message', seq: 11, data: { turn: 1, step: 1, message: { content: [toolCall] }, stream: [] } })
    manager.handleFrame(agent, { type: 'end', attemptId: 'timeline', revision: ++revision, index: frameIndex, outcome: { kind: 'committed', eventType: 'assistant/message', seq: 11 } })

    assert.equal(timed.started.length, 4)
    assert.equal(timed.maxActive, 4, 'independent improvements and cross-layer tasks have no global barrier')
    assert.ok(timed.started.every(start => start.time < blockEnd))
    assert.ok(timed.started.find(start => start.name === 'a').time < definitionDecodeTimes[1], 'the first fork starts before later signatures are decoded')
    assert.ok(timed.started.every(start => !start.context.includes('PRIVATE_INTERNAL_TRACE')))
    assert.ok(timed.started.every(start => start.context.includes('Each requested helper is independent')))
    assert.equal((await store.listModules()).length, 1, 'generation has not published new modules')
    assert.equal((await readdir(join(store.rootDir, '.evolution-audit'))).length, 1, 'generation has not published audit records')

    const executionStart = performance.now()
    const lease = manager.take(agent, 'timeline-call', { code }, options.signal)
    assert.ok(lease)
    let result
    try { result = await resolveAndEvolveCode(code, { ...options, flight: lease.flight }) }
    finally { lease.release() }
    const streamingWait = performance.now() - executionStart
    assert.ok(timed.started.every(start => start.time < executionStart))
    assert.equal(timed.started.length, 4, 'handoff does not dispatch a second copy')
    assert.equal(result.summary.implemented.length, 3)
    assert.equal(result.summary.improved.length, 1)
    assert.ok(result.executableCode.includes('result = a(1)'))

    const baseline = timedDispatcher()
    const baselineStart = performance.now()
    await resolveAndEvolveCode(code, { ...options, store: baselineStore, dispatcher: baseline.dispatcher })
    const baselineWait = performance.now() - baselineStart
    const streamExposedGeneration = Math.max(0, Math.max(...timed.finished.map(item => item.time)) - executionStart)
    const baselineExposedGeneration = Math.max(...baseline.finished.map(item => item.time)) - baselineStart
    t.diagnostic(JSON.stringify({ maxConcurrent: timed.maxActive, streamedDecodeToExecutionMs: streamingWait, baselineDecodeToExecutionMs: baselineWait, streamedExposedGenerationMs: streamExposedGeneration, baselineExposedGenerationMs: baselineExposedGeneration }))
    assert.ok(streamExposedGeneration + 100 < baselineExposedGeneration, `streamed generation wait ${streamExposedGeneration}ms vs baseline ${baselineExposedGeneration}ms`)
    assert.ok(streamingWait < baselineWait, `decode-to-execution wait ${streamingWait}ms vs non-streamed ${baselineWait}ms`)
  } finally {
    manager?.dispose()
    await manager?.drain()
    await rm(dir, { recursive: true, force: true })
  }
})
