import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Session, SessionId, pluginRecordOf } from '@deepseek-ai/dsh-session'
import { EvolutionFlight } from '../lib/planner.js'
import { LayeredCodeStore } from '../lib/store.js'

async function setup(t, language = 'python') {
  const dir = await mkdtemp(join(tmpdir(), 'planner-evidence-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const store = new LayeredCodeStore(join(dir, 'repo'), language)
  const session = Session.create(SessionId(`planner-${dir.split('/').at(-1)}`))
  return { store, session }
}

function flight(t, store, session, dispatcher, extra = {}) {
  const current = new EvolutionFlight({ store, dispatcher, primitiveContract: null, agent: { id: session.id, session }, signal: new AbortController().signal, ...extra })
  t.after(async () => { current.abort(); await current.drain() })
  return current
}

function repairEvents(session) {
  return session.snapshotEvents().flatMap(event => {
    const record = pluginRecordOf(event)
    return record?.type === 'plugin:dsh-code-evolution/task-repair' ? [record.data] : []
  })
}

async function gate(promise, signal) {
  signal.throwIfAborted()
  const stopped = Promise.withResolvers()
  const abort = () => stopped.reject(signal.reason)
  signal.addEventListener('abort', abort, { once: true })
  try { await Promise.race([promise, stopped.promise]) } finally { signal.removeEventListener('abort', abort) }
}

const primitiveContract = { owner: 'registered-host', language: 'python', globalName: 'tools', declarationText: 'Registered primitives', toolNames: ['state', 'show', 'set_gripper'], callConvention: 'named-object' }
const bounds = 'def bounded_steps(steps: int, maximum: int = 20) -> int:\n    return max(1, min(maximum, int(steps)))\n'
const generated = {
  read_bench_state: 'async def read_bench_state() -> dict:\n    return await tools.state({})\n',
  show_bench_views: 'async def show_bench_views() -> None:\n    await tools.show({"camera": "agentview"})\n    await tools.show({"camera": "wrist"})\n',
  open_bench_gripper: 'async def open_bench_gripper(steps: int) -> dict:\n    return await tools.set_gripper({"gripper": -1.0, "steps": steps})\n',
}
const requests = [
  { name: 'read_bench_state', layer: 'primitives', modulePath: 'primitives/bench_state', signature: 'async def read_bench_state() -> dict:', spec: 'Return await tools.state({}). No cross-helper dependencies.', isAsync: true },
  { name: 'show_bench_views', layer: 'skills', modulePath: 'skills/bench_camera', signature: 'async def show_bench_views() -> None:', spec: 'Show the two cameras. No cross-helper dependencies.', isAsync: true },
  { name: 'open_bench_gripper', layer: 'primitives', modulePath: 'primitives/bench_gripper', signature: 'async def open_bench_gripper(steps: int) -> dict:', spec: 'Return await tools.set_gripper({"gripper": -1.0, "steps": steps}). Do not call bounded_steps. No cross-helper dependencies.', isAsync: true },
]
const improvement = { target: 'primitives/bench_limits.bounded_steps', guidance: 'Parameterize the maximum.', targetSignature: 'def bounded_steps(steps: int, maximum: int = 20) -> int', direction: 'parameterize' }

for (const explicitEmpty of [false, true]) test(`negative guidance never creates a fifth fork (explicit empty dependencies: ${explicitEmpty})`, { timeout: 15000 }, async t => {
  const { store, session } = await setup(t)
  await store.writeModule({ modulePath: 'primitives/bench_limits', source: bounds, expectedDigest: null, operation: 'implement', reason: 'Seed helper' })
  const declarations = requests.map(request => ({ ...request, ...(explicitEmpty ? { dependsOn: [] } : {}) }))
  const started = Promise.withResolvers(), release = Promise.withResolvers(), improved = Promise.withResolvers()
  const calls = [], aborted = []
  const current = flight(t, store, session, {
    name: 'negative-guidance-regression',
    async implement(input) {
      calls.push({ kind: 'implement', input })
      if (calls.filter(call => call.kind === 'implement').length === 3) started.resolve()
      input.signal.addEventListener('abort', () => aborted.push(input.declaration.name), { once: true })
      await gate(release.promise, input.signal)
      return { source: generated[input.declaration.name], summary: 'Independent registered helper' }
    },
    async improve(input) {
      calls.push({ kind: 'improve', input })
      improved.resolve()
      return { source: bounds, summary: 'Parameterized bounds' }
    },
  }, { primitiveContract })
  current.addDeclarations(declarations)
  await started.promise
  current.addImprovements([improvement])
  await improved.promise
  release.resolve()
  const result = await current.finalize('', { declare: declarations, improve: [improvement] })
  assert.equal(calls.length, 4)
  assert.ok(calls.every(call => call.input.lastError === null))
  assert.deepEqual(aborted, [])
  assert.deepEqual(repairEvents(session), [])
  assert.equal(result.summary.implemented.length, 3)
  assert.equal(result.summary.improved.length, 1)
})

test('explicit positive dependency waits for the improved source without a speculative repair', { timeout: 15000 }, async t => {
  const { store, session } = await setup(t)
  await store.writeModule({ modulePath: 'primitives/bench_limits', source: bounds, expectedDigest: null, operation: 'implement', reason: 'Seed helper' })
  const better = bounds.replace('return max', '# Validated new version\n    return max')
  const request = { ...requests[2], spec: 'Use the bounds helper.', dependsOn: ['primitives/bench_limits.bounded_steps'] }
  const calls = []
  const current = flight(t, store, session, {
    name: 'positive-dependency-regression',
    async implement(input) {
      calls.push('implement')
      assert.equal(input.dependencyModules[0].source, better)
      return { source: 'from primitives.bench_limits import bounded_steps\n' + generated.open_bench_gripper.replace('"steps": steps', '"steps": bounded_steps(steps)'), summary: 'Uses validated dependency' }
    },
    async improve() { calls.push('improve'); return { source: better, summary: 'New bounds' } },
  }, { primitiveContract })
  await current.finalize('', { declare: [request], improve: [improvement] })
  assert.deepEqual(calls, ['improve', 'implement'])
  assert.deepEqual(repairEvents(session), [])
})

test('a late actual import still invalidates an affected candidate and records the real dependency change', { timeout: 15000 }, async t => {
  const { store, session } = await setup(t)
  const high = { name: 'higher', layer: 'skills', signature: 'def higher(value)', spec: 'Reusable result.' }
  const low = { name: 'lower', layer: 'primitives', signature: 'def lower(value)', spec: 'Reusable arithmetic.' }
  const calls = []
  const current = flight(t, store, session, {
    name: 'parsed-import-regression',
    async implement(input) {
      calls.push(input)
      return { source: input.declaration.name === 'higher' ? 'from primitives.lower import lower\ndef higher(value):\n    return lower(value)\n' : 'def lower(value):\n    return value\n', summary: 'Actual source dependency' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  })
  current.addDeclarations([high])
  await current.drain()
  current.addDeclarations([low])
  await current.finalize('', { declare: [high, low] })
  assert.equal(calls.filter(input => input.declaration.name === 'higher').length, 2)
  const events = repairEvents(session)
  assert.equal(events.length, 1)
  assert.equal(events[0].category, 'dependency_changed')
  assert.equal(events[0].decision, 'relaunch')
  assert.equal(events[0].attempt, 2)
  assert.equal(events[0].label, 'implement: skills/higher.higher')
})

for (const category of ['primitive_contract', 'signature', 'source_validation', 'unknown']) test(`repair evidence reports ${category} without source or raw error text`, { timeout: 15000 }, async t => {
  const { store, session } = await setup(t)
  let attempts = 0
  const current = flight(t, store, session, {
    name: 'typed-repair-evidence',
    async implement() {
      if (++attempts === 1) {
        if (category === 'unknown') throw new Error('PRIVATE_ERROR_BODY_MUST_NOT_BE_RECORDED')
        return { source: category === 'primitive_contract' ? 'async def read_bench_state() -> dict:\n    return await tools.state()\n'
          : category === 'signature' ? 'def wrong_name():\n    return 1\n' : 'def broken(', summary: 'Invalid first attempt' }
      }
      return { source: generated.read_bench_state, summary: 'Validated repair' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  }, { primitiveContract, maxRepairAttempts: 1 })
  await current.finalize('', { declare: [requests[0]] })
  const events = repairEvents(session)
  assert.equal(events.length, 1)
  const event = events[0]
  assert.equal(event.category, category)
  assert.equal(event.decision, 'relaunch')
  assert.equal(event.attempt, 2)
  assert.equal(event.symbolId, 'primitives/bench_state.read_bench_state')
  assert.equal(event.label, 'implement: primitives/bench_state.read_bench_state')
  assert.equal(event.truncated, false)
  assert.match(event.flightId, /^[0-9a-f-]{36}$/)
  assert.deepEqual(Object.keys(event).sort(), ['attempt', 'category', 'decision', 'flightId', 'label', 'modulePath', 'operation', 'symbolId', 'taskId', 'truncated'].sort())
  assert.ok(JSON.stringify(event).length < 8192)
  assert.doesNotMatch(JSON.stringify(event), /PRIVATE_ERROR_BODY|async def|Previous validation|reasoning/)
})

test('exhausted primitive repair records the attempted bound without publishing source', { timeout: 15000 }, async t => {
  const { store, session } = await setup(t)
  const current = flight(t, store, session, {
    name: 'bounded-repair-evidence',
    async implement() { return { source: generated.read_bench_state.replace('state({})', 'state()'), summary: 'Invalid source' } },
    async improve() { throw new Error('Unexpected improvement') },
  }, { primitiveContract, maxRepairAttempts: 0 })
  await assert.rejects(current.finalize('', { declare: [requests[0]] }), /tools\.state/)
  const events = repairEvents(session)
  assert.equal(events.length, 1)
  assert.equal(events[0].decision, 'exhausted')
  assert.equal(events[0].attempt, 1)
  assert.equal(events[0].category, 'primitive_contract')
  assert.equal((await store.listModules()).length, 0)
})

test('publication CAS conflict records a typed relaunch and preserves concurrent additions', { timeout: 15000 }, async t => {
  const { store, session } = await setup(t)
  const original = await store.writeModule({ modulePath: 'primitives/bench_state', source: generated.read_bench_state, expectedDigest: null, operation: 'implement', reason: 'Seed helper' })
  let attempts = 0
  const addition = '\ndef concurrent_helper():\n    return 1\n'
  const current = flight(t, store, session, {
    name: 'conflict-evidence',
    async implement() { throw new Error('Unexpected implementation') },
    async improve(input) {
      if (++attempts === 1) {
        await store.writeModule({ modulePath: 'primitives/bench_state', source: original.record.source + addition, expectedDigest: original.record.digest, operation: 'improve', reason: 'Concurrent addition' })
      } else assert.match(input.record.source, /def concurrent_helper/)
      return { source: input.record.source + '\n# Revised helper documentation\n', summary: 'Preserve current source' }
    },
  }, { primitiveContract, maxRepairAttempts: 1 })
  await current.finalize('', { improve: [{ target: 'primitives/bench_state.read_bench_state', guidance: 'Generalize helper documentation.' }] })
  assert.equal(attempts, 2)
  assert.match((await store.readModule('primitives/bench_state')).source, /def concurrent_helper/)
  const events = repairEvents(session)
  assert.equal(events.length, 1)
  assert.equal(events[0].category, 'cas_conflict')
  assert.equal(events[0].decision, 'relaunch')
  assert.equal(events[0].attempt, 2)
  assert.equal(events[0].label, 'improve: primitives/bench_state.read_bench_state')
})
