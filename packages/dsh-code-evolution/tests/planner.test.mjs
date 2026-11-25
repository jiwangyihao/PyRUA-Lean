import assert from 'node:assert/strict'
import { lstat, mkdtemp, readFile, readdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { EvolutionFlight } from '../lib/planner.js'
import { LayeredCodeStore } from '../lib/store.js'
import { resolveAndEvolveCode } from '../lib/resolver.js'

const source = (name, body = 'value') => `export function ${name}(value: number): number { return ${body}; }\n`
const declaration = (name, layer = 'skills', extra = {}) => ({ name, layer, signature: `function ${name}(value: number): number`, spec: 'Compute a reusable numeric result.', ...extra })

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), 'evolution-planner-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  return new LayeredCodeStore(join(dir, 'repo'), 'typescript')
}

function flight(t, store, dispatcher, options = {}) {
  const result = new EvolutionFlight({ store, dispatcher, agent: { id: 'main' }, signal: new AbortController().signal, primitiveContract: null, ...options })
  t.after(async () => { result.abort(); await result.drain() })
  return result
}

async function waitGate(gate, signal) {
  signal.throwIfAborted()
  const aborted = Promise.withResolvers()
  const onAbort = () => aborted.reject(signal.reason)
  signal.addEventListener('abort', onAbort, { once: true })
  try { await Promise.race([gate.promise, aborted.promise]) } finally { signal.removeEventListener('abort', onAbort) }
}

async function seed(store, name = 'seeded') {
  return store.writeModule({ modulePath: `skills/${name}`, source: source(name), expectedDigest: null, operation: 'implement', reason: 'Fixture seed' })
}

test('stream discovery runs independent improvements and all layers together, then hands off exactly once', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  await seed(store)
  const beforeAudits = await readdir(join(store.rootDir, '.evolution-audit'))
  const release = Promise.withResolvers()
  const started = Promise.withResolvers()
  const calls = []
  let active = 0
  let maximum = 0
  const work = async (input, name) => {
    calls.push({ name, context: input.streamingContext })
    active++
    maximum = Math.max(maximum, active)
    if (calls.length === 4) started.resolve()
    try { await waitGate(release, input.signal) } finally { active-- }
    return { source: source(name, 'value + 1'), summary: name }
  }
  const current = flight(t, store, {
    name: 'parallel-fixture',
    implement: input => work(input, input.declaration.name),
    improve: input => work(input, input.targetSymbol.name),
  })
  const declarations = [declaration('primitiveA', 'primitives'), declaration('skillB'), declaration('workflowC', 'workflows')]
  const improvements = [{ target: 'skills/seeded.seeded', guidance: 'Generalize the numeric calculation.' }]
  current.addDeclarations([declarations[0]], 'Visible streamed prefix before the second declaration')
  current.addImprovements(improvements)
  current.addDeclarations(declarations.slice(1), 'Visible streamed prefix and current signatures')
  await started.promise
  assert.equal(maximum, 4)
  assert.ok(calls.every(call => /Visible streamed prefix/.test(call.context)))
  assert.deepEqual(await readdir(join(store.rootDir, '.evolution-audit')), beforeAudits)
  assert.deepEqual((await store.listModules()).map(record => record.modulePath), ['skills/seeded'])
  release.resolve()
  await current.drain()
  assert.deepEqual(await readdir(join(store.rootDir, '.evolution-audit')), beforeAudits)
  const result = await current.finalize('const result = workflowC(2)', { declare: declarations, improve: improvements })
  assert.equal(calls.length, 4)
  assert.equal(result.summary.implemented.length, 3)
  assert.equal(result.summary.improved.length, 1)
  assert.equal((await current.finalize('const result = workflowC(2)', { declare: declarations, improve: improvements })), result)
  const newAudits = (await readdir(join(store.rootDir, '.evolution-audit'))).filter(name => !beforeAudits.includes(name))
  assert.equal(newAudits.length, 4)
  const audits = await Promise.all(newAudits.map(async name => JSON.parse(await readFile(join(store.rootDir, '.evolution-audit', name), 'utf8'))))
  assert.equal(new Set(audits.map(audit => audit.txId)).size, 1)
})

test('configured concurrency cap admits new work as individual children finish', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const declarations = Array.from({ length: 5 }, (_, i) => declaration(`function${i}`))
  const started = declarations.map(() => Promise.withResolvers())
  const gates = declarations.map(() => Promise.withResolvers())
  let count = 0
  let active = 0
  let maximum = 0
  const current = flight(t, store, {
    name: 'bounded-fixture',
    async implement(input) {
      const index = count++
      active++
      maximum = Math.max(maximum, active)
      started[index].resolve()
      try { await waitGate(gates[index], input.signal) } finally { active-- }
      return { source: source(input.declaration.name), summary: 'Implemented' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  }, { maxConcurrentSubagents: 2 })
  current.addDeclarations(declarations)
  await Promise.all([started[0].promise, started[1].promise])
  assert.equal(count, 2)
  gates[0].resolve()
  await started[2].promise
  assert.equal(count, 3)
  gates[1].resolve()
  gates[2].resolve()
  await Promise.all([started[3].promise, started[4].promise])
  gates[3].resolve()
  gates[4].resolve()
  const result = await current.finalize('', { declare: declarations })
  assert.equal(maximum, 2)
  assert.equal(result.summary.implemented.length, 5)
})

test('forward symbol dependencies wait for in-memory results and same-module writes form a chain', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const firstGate = Promise.withResolvers()
  const independentStarted = Promise.withResolvers()
  const seen = []
  const high = declaration('high', 'workflows', { dependsOn: ['primitives/shared.second'] })
  const first = declaration('first', 'primitives', { modulePath: 'primitives/shared' })
  const second = declaration('second', 'primitives', { modulePath: 'primitives/shared' })
  const independent = declaration('independent')
  const current = flight(t, store, {
    name: 'dependency-fixture',
    async implement(input) {
      const name = input.declaration.name
      seen.push(name)
      if (name === 'first') await waitGate(firstGate, input.signal)
      if (name === 'independent') independentStarted.resolve()
      if (name === 'second') assert.match(input.existingModuleSource, /function first/)
      if (name === 'high') {
        assert.deepEqual(input.dependencyModules.map(mod => mod.modulePath), ['primitives/shared'])
        assert.match(input.dependencyModules[0].source, /function second/)
        return { source: `import { second } from '../primitives/shared.js'\n${source('high', 'second(value)')}`, summary: name }
      }
      return { source: (input.existingModuleSource ?? '') + source(name), summary: name }
    },
    async improve() { throw new Error('Unexpected improvement') },
  })
  current.addDeclarations([high])
  current.addDeclarations([first, second, independent])
  await independentStarted.promise
  assert.ok(seen.includes('first'))
  assert.ok(!seen.includes('second'))
  assert.ok(!seen.includes('high'))
  firstGate.resolve()
  const result = await current.finalize('', { declare: [high, first, second, independent] })
  assert.ok(seen.indexOf('first') < seen.indexOf('second'))
  assert.ok(seen.indexOf('second') < seen.indexOf('high'))
  assert.deepEqual((await store.readModule('primitives/shared')).functions.map(fn => fn.name), ['first', 'second'])
  assert.ok(result.modules.findIndex(mod => mod.modulePath === 'primitives/shared') < result.modules.findIndex(mod => mod.modulePath === 'workflows/high'))
})

test('abandoned speculative work aborts children and does not initialize even the repository root', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const started = Promise.withResolvers()
  const gate = Promise.withResolvers()
  let observedAbort = false
  const current = flight(t, store, {
    name: 'aborted-fixture',
    async implement(input) {
      started.resolve()
      try { await waitGate(gate, input.signal) } finally { observedAbort = input.signal.aborted }
      return { source: source(input.declaration.name), summary: 'Never published' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  })
  const declarations = [declaration('abandoned')]
  current.addDeclarations(declarations)
  await started.promise
  current.abort(new Error('Attempt abandoned'))
  await current.drain()
  assert.equal(observedAbort, true)
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
  await assert.rejects(current.finalize('', { declare: declarations }), /Attempt abandoned/)
})

test('handoff rejects altered final declarations without publishing buffered output', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const current = flight(t, store, {
    name: 'binding-fixture',
    async implement(input) { return { source: source(input.declaration.name), summary: 'Buffered' } },
    async improve() { throw new Error('Unexpected improvement') },
  })
  const original = declaration('bound')
  current.addDeclarations([original])
  await current.drain()
  await assert.rejects(current.finalize('', { declare: [{ ...original, spec: 'Different final meaning.' }] }), /does not match a streamed/)
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
})

test('signature mismatches receive precise lastError and repair within the configured bound', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const attempts = []
  const current = flight(t, store, {
    name: 'signature-fixture',
    async implement(input) {
      attempts.push(input)
      return { source: attempts.length === 1 ? 'export async function checked(wrong: string): Promise<number> { return 0; }\n' : source('checked'), summary: 'Repaired' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  }, { maxRepairAttempts: 1 })
  const declarations = [declaration('checked')]
  const result = await current.finalize('', { declare: declarations })
  assert.equal(attempts.length, 2)
  assert.match(attempts[1].lastError, /signature|async|expected|actual/i)
  assert.match(attempts[1].declaration.spec, /Previous validation error to fix/)
  assert.equal(result.summary.implemented.length, 1)
  assert.equal((await store.readModule('skills/checked')).source, source('checked'))
})

test('repair exhaustion leaves no modules, audit, or initialization files', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  let attempts = 0
  const current = flight(t, store, {
    name: 'failed-signature-fixture',
    async implement() { attempts++; return { source: source('wrongName'), summary: 'Wrong target' } },
    async improve() { throw new Error('Unexpected improvement') },
  }, { maxRepairAttempts: 1 })
  await assert.rejects(current.finalize('', { declare: [declaration('requiredName')] }), /requiredName/)
  assert.equal(attempts, 2)
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
})

test('late parsed imports invalidate only the dependent candidate and use the newly discovered source', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const calls = []
  const low = declaration('lower', 'primitives')
  const high = declaration('higher', 'skills', { spec: 'Compute the result from a repository import.' })
  const current = flight(t, store, {
    name: 'late-edge-fixture',
    async implement(input) {
      calls.push(input)
      return { source: input.declaration.name === 'higher' ? `import { lower } from '../primitives/lower.js'\n${source('higher', 'lower(value)')}` : source('lower'), summary: 'Implemented' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  }, { maxRepairAttempts: 1 })
  current.addDeclarations([high])
  await current.drain()
  assert.equal(calls.length, 1)
  current.addDeclarations([low])
  await current.drain()
  const higherCalls = calls.filter(input => input.declaration.name === 'higher')
  assert.equal(higherCalls.length, 2)
  assert.match(higherCalls[1].lastError, /Dependency graph changed/)
  assert.equal(higherCalls[1].dependencyModules[0].source, source('lower'))
  await current.finalize('', { declare: [high, low] })
  assert.equal(calls.length, 3)
})

test('cycle and upward explicit dependencies fail without child dispatch or repository writes', { timeout: 10000 }, async t => {
  for (const declarations of [
    [declaration('cycleA', 'skills', { dependsOn: ['cycleB'] }), declaration('cycleB', 'skills', { dependsOn: ['cycleA'] })],
    [declaration('bottom', 'primitives', { dependsOn: ['top'] }), declaration('top', 'workflows')],
  ]) {
    const store = await fixture(t)
    let dispatched = 0
    const current = flight(t, store, {
      name: 'invalid-graph-fixture',
      async implement() { dispatched++; throw new Error('Must not dispatch') },
      async improve() { dispatched++; throw new Error('Must not dispatch') },
    })
    await assert.rejects(current.finalize('', { declare: declarations }), /Circular|Layer violation/)
    assert.equal(dispatched, 0)
    await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
  }
})

test('late generated import errors repair the offending module, not independent work', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const calls = []
  const current = flight(t, store, {
    name: 'late-import-fixture',
    async implement(input) {
      calls.push(input)
      if (input.declaration.name === 'bottom' && !input.lastError) return { source: `import { upper } from '../workflows/upper.js'\n${source('bottom', 'upper(value)')}`, summary: 'Illegal upward import' }
      return { source: source(input.declaration.name), summary: 'Valid' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  }, { maxRepairAttempts: 1 })
  await current.finalize('', { declare: [declaration('bottom', 'primitives'), declaration('upper', 'workflows')] })
  assert.equal(calls.filter(input => input.declaration.name === 'upper').length, 1)
  const repairs = calls.filter(input => input.declaration.name === 'bottom')
  assert.equal(repairs.length, 2)
  assert.match(repairs[1].lastError, /Layer violation/)
})

test('late CAS conflicts regenerate against the actual module and preserve concurrent additions', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const original = await seed(store)
  const calls = []
  const current = flight(t, store, {
    name: 'cas-repair-fixture',
    async implement() { throw new Error('Unexpected implementation') },
    async improve(input) {
      calls.push(input)
      return { source: input.record.source.replace(/return value(?: \+ \d+)?;/, 'return value + 2;'), summary: 'Generalized seed' }
    },
  }, { maxRepairAttempts: 1 })
  const improvements = [{ target: 'skills/seeded.seeded', guidance: 'Generalize the numeric result.' }]
  current.addImprovements(improvements)
  await current.drain()
  assert.equal(calls.length, 1)
  await store.writeModule({ modulePath: 'skills/seeded', source: source('seeded', 'value + 10') + source('concurrentHelper'), expectedDigest: original.record.digest, operation: 'improve', reason: 'Concurrent writer' })
  const result = await current.finalize('', { improve: improvements })
  assert.equal(calls.length, 2)
  assert.match(calls[1].lastError, /CAS conflict/)
  assert.match(calls[1].record.source, /concurrentHelper/)
  assert.match((await store.readModule('skills/seeded')).source, /concurrentHelper/)
  assert.equal(result.summary.improved.length, 1)
})

test('existing declarations coalesce with improvements and never launch duplicate implementers', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  await seed(store)
  let implementsCount = 0
  let improvesCount = 0
  const current = flight(t, store, {
    name: 'reuse-fixture',
    async implement() { implementsCount++; throw new Error('Existing target must be reused') },
    async improve() { improvesCount++; return { source: 'export function seeded(value: number, scale: number): number { return value * scale; }\n', summary: 'Improved' } },
  })
  const declarations = [declaration('seeded')]
  const improvements = [{ target: 'seeded', guidance: 'Parameterize the multiplier.', direction: 'parameterize', targetSignature: 'function seeded(value: number, scale: number): number' }]
  current.addDeclarations(declarations)
  current.addDeclarations(declarations)
  current.addImprovements(improvements)
  const result = await current.finalize('', { declare: declarations, improve: improvements })
  assert.equal(implementsCount, 0)
  assert.equal(improvesCount, 1)
  assert.deepEqual(result.summary.reused, [])
  assert.equal(result.summary.improved.length, 1)
})

test('nonstream resolver uses the same bounded planner and avoids initialization for pure composition', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  let calls = 0
  const options = { store, agent: { id: 'fallback' }, signal: new AbortController().signal, primitiveContract: null,
    dispatcher: { name: 'fallback-fixture', async implement(input) { calls++; return { source: source(input.declaration.name), summary: 'Fallback' } }, async improve() { throw new Error('Unexpected improvement') } } }
  const plain = await resolveAndEvolveCode('const untouched = 1', options)
  assert.equal(plain.executableCode, 'const untouched = 1')
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
  const result = await resolveAndEvolveCode('const composed = fallback(1)', { ...options, declare: [declaration('fallback')] })
  assert.equal(calls, 1)
  assert.equal(result.summary.implemented.length, 1)
  assert.match(result.executableCode, /fallback/)
})

test('nonstream same-module mutations retain interleaved declaration and improvement order', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  await store.writeModule({ modulePath: 'skills/shared', source: source('seeded'), expectedDigest: null, operation: 'implement', reason: 'Seed shared module' })
  const order = []
  const current = flight(t, store, {
    name: 'ordered-fallback-fixture',
    async implement(input) {
      order.push('implement')
      return { source: input.existingModuleSource + source('added'), summary: 'Added' }
    },
    async improve(input) {
      order.push('improve')
      assert.match(input.record.source, /function added/)
      return { source: input.record.source.replace('return value;', 'return value + 1;'), summary: 'Improved' }
    },
  })
  await current.finalize([
    '// @module skills/shared',
    'declare function added(value: number): number;',
    '// @improve skills/shared.seeded: Generalize the numerical result.',
    'const result = added(seeded(2));',
  ].join('\n'))
  assert.deepEqual(order, ['implement', 'improve'])
})

test('identical declarations with qualified module aliases coalesce into one implementation', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  let calls = 0
  const current = flight(t, store, {
    name: 'alias-fixture',
    async implement() { calls++; return { source: source('aliased'), summary: 'Coalesced' } },
    async improve() { throw new Error('Unexpected improvement') },
  })
  const declarations = [declaration('aliased'), declaration('aliased', 'skills', { modulePath: 'skills/aliased' })]
  current.addDeclarations(declarations)
  const result = await current.finalize('', { declare: declarations })
  assert.equal(calls, 1)
  assert.equal(result.summary.implemented.length, 1)
})

test('same-module children cannot drop prior functions and receive a targeted preservation repair', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const attempts = []
  const declarations = [declaration('first', 'skills', { modulePath: 'skills/shared' }), declaration('second', 'skills', { modulePath: 'skills/shared' })]
  const current = flight(t, store, {
    name: 'preservation-fixture',
    async implement(input) {
      attempts.push(input)
      return { source: (input.lastError ? input.existingModuleSource : '') + source(input.declaration.name), summary: 'Preserved' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  }, { maxRepairAttempts: 1 })
  await current.finalize('', { declare: declarations })
  assert.equal(attempts.length, 3)
  assert.match(attempts[2].lastError, /first/)
  assert.deepEqual((await store.readModule('skills/shared')).functions.map(fn => fn.name), ['first', 'second'])
})

test('default concurrency is eight and the ninth child waits for an available slot', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const release = Promise.withResolvers()
  const full = Promise.withResolvers()
  let started = 0
  let active = 0
  let maximum = 0
  const current = flight(t, store, {
    name: 'default-cap-fixture',
    async implement(input) {
      started++
      active++
      maximum = Math.max(maximum, active)
      if (started === 8) full.resolve()
      try { await waitGate(release, input.signal) } finally { active-- }
      return { source: source(input.declaration.name), summary: 'Bounded' }
    },
    async improve() { throw new Error('Unexpected improvement') },
  })
  const declarations = Array.from({ length: 9 }, (_, index) => declaration(`bounded${index}`))
  current.addDeclarations(declarations)
  await full.promise
  assert.equal(started, 8)
  release.resolve()
  await current.finalize('', { declare: declarations })
  assert.equal(started, 9)
  assert.equal(maximum, 8)
})

test('abandonment cancels a flight waiting for another publisher without waiting for that publisher', { timeout: 10000 }, async t => {
  const { watch } = await import('node:fs')
  const { withRepositoryLock } = await import('../lib/store-transaction.js')
  const store = await fixture(t)
  await store.init()
  const held = Promise.withResolvers()
  const release = Promise.withResolvers()
  const holding = withRepositoryLock(store.rootDir, undefined, async () => { held.resolve(); await release.promise })
  await held.promise
  const waiting = Promise.withResolvers()
  const watcher = watch(store.rootDir, (_event, filename) => {
    if (filename?.toString().startsWith('.evolution-lock.owner-')) waiting.resolve()
  })
  let dispatched = 0
  const current = flight(t, store, {
    name: 'blocked-snapshot-fixture',
    async implement() { dispatched++; throw new Error('Cancelled snapshot must not dispatch') },
    async improve() { throw new Error('Unexpected improvement') },
  })
  try {
    current.addDeclarations([declaration('cancelled')])
    await waiting.promise
    current.abort(new Error('Abandoned while waiting for publication lock'))
    await current.drain()
    assert.equal(dispatched, 0)
  } finally {
    watcher.close()
    release.resolve()
    await holding
  }
  assert.deepEqual(await store.listModules(), [])
  assert.deepEqual((await readdir(store.rootDir)).filter(name => name.startsWith('.evolution-lock')), [])
})

test('handoff rejects reversed same-symbol improvements without publishing the discovery-order result', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const original = await seed(store)
  const beforeAudits = (await readdir(join(store.rootDir, '.evolution-audit'))).sort()
  const first = { target: 'skills/seeded.seeded', direction: 'parameterize', guidance: 'Parameterize with an offset.', targetSignature: 'function seeded(value: number, offset: number): number' }
  const second = { target: 'skills/seeded.seeded', direction: 'parameterize', guidance: 'Parameterize with a scale.', targetSignature: 'function seeded(value: number, scale: number): number' }
  const dispatcher = order => ({
    name: 'handoff-order-fixture',
    async implement() { throw new Error('Unexpected implementation') },
    async improve(input) {
      order.push(input.request.guidance)
      const expression = input.request.targetSignature.includes('offset') ? 'value + offset' : 'value * scale'
      return { source: `export ${input.request.targetSignature} { return ${expression}; }\n`, summary: input.request.guidance }
    },
  })
  const discoveredOrder = []
  const current = flight(t, store, dispatcher(discoveredOrder))
  current.addImprovements([first])
  await current.drain()
  current.addImprovements([second])
  await current.drain()
  assert.deepEqual(discoveredOrder, [first.guidance, second.guidance])
  await assert.rejects(current.finalize('', { improve: [second, first] }), /reorders streamed mutations for skills\/seeded/)
  assert.equal((await store.readModule('skills/seeded')).digest, original.record.digest)
  assert.deepEqual((await readdir(join(store.rootDir, '.evolution-audit'))).sort(), beforeAudits)
  await assert.rejects(lstat(join(store.rootDir, '.evolution-transaction.json')), { code: 'ENOENT' })

  const fallbackOrder = []
  const fallback = flight(t, store, dispatcher(fallbackOrder))
  await fallback.finalize('', { improve: [second, first] })
  assert.deepEqual(fallbackOrder, [second.guidance, first.guidance])
  assert.match((await store.readModule('skills/seeded')).source, /offset: number/)
})

test('benchmark legacy mode restores improvement and layer barriers without changing default DAG parallelism', { timeout: 10000 }, async t => {
  for (const legacyBatchScheduling of [true, false]) {
    const store = await fixture(t)
    const original = await seed(store)
    const names = ['seeded', 'benchmarkLow', 'benchmarkHigh']
    const gates = Object.fromEntries(names.map(name => [name, Promise.withResolvers()]))
    const started = Object.fromEntries(names.map(name => [name, Promise.withResolvers()]))
    const startedAt = new Map()
    const finishedAt = new Map()
    const order = []
    let active = 0
    let maximum = 0
    const work = async (input, name) => {
      order.push(name)
      startedAt.set(name, performance.now())
      active++
      maximum = Math.max(maximum, active)
      started[name].resolve()
      try { await waitGate(gates[name], input.signal) } finally {
        active--
        finishedAt.set(name, performance.now())
      }
      return { source: source(name, 'value + 1'), summary: name }
    }
    const current = flight(t, store, {
      name: 'legacy-comparison-fixture',
      implement: input => work(input, input.declaration.name),
      improve: input => work(input, input.targetSymbol.name),
    }, { legacyBatchScheduling })
    // Reverse declaration layer order deliberately: the legacy rank barrier, not
    // arrival order or an explicit dependency, must select the lower layer first.
    const completion = current.finalize('', {
      declare: [declaration('benchmarkHigh', 'workflows'), declaration('benchmarkLow', 'primitives')],
      improve: [{ target: 'skills/seeded.seeded', guidance: 'Generalize the seeded calculation.' }],
    })
    if (legacyBatchScheduling) {
      await started.seeded.promise
      assert.deepEqual(order, ['seeded'])
      gates.seeded.resolve()
      await started.benchmarkLow.promise
      assert.deepEqual(order, ['seeded', 'benchmarkLow'])
      assert.ok(startedAt.get('benchmarkLow') >= finishedAt.get('seeded'))
      assert.equal((await store.readModule('skills/seeded')).digest, original.record.digest)
      gates.benchmarkLow.resolve()
      await started.benchmarkHigh.promise
      assert.deepEqual(order, ['seeded', 'benchmarkLow', 'benchmarkHigh'])
      assert.ok(startedAt.get('benchmarkHigh') >= finishedAt.get('benchmarkLow'))
      gates.benchmarkHigh.resolve()
    } else {
      await Promise.all(Object.values(started).map(signal => signal.promise))
      assert.equal(active, 3)
      assert.equal(finishedAt.size, 0)
      for (const gate of Object.values(gates)) gate.resolve()
    }
    const result = await completion
    assert.equal(maximum, legacyBatchScheduling ? 1 : 3)
    assert.equal(result.summary.implemented.length, 2)
    assert.equal(result.summary.improved.length, 1)
    if (!legacyBatchScheduling) assert.ok(Math.max(...startedAt.values()) <= Math.min(...finishedAt.values()))
  }
})

test('legacy phases retain parallel modules, the configured cap, and same-module serialization', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  await seed(store, 'firstSeed')
  await seed(store, 'secondSeed')
  const improvementGate = Promise.withResolvers()
  const implementationGate = Promise.withResolvers()
  const improvementsStarted = Promise.withResolvers()
  const implementationsStarted = Promise.withResolvers()
  const improvements = []
  const implementations = []
  let active = 0
  let maximum = 0
  const current = flight(t, store, {
    name: 'legacy-phase-concurrency-fixture',
    async improve(input) {
      improvements.push(input.targetSymbol.name)
      active++
      maximum = Math.max(maximum, active)
      if (improvements.length === 2) improvementsStarted.resolve()
      try { await waitGate(improvementGate, input.signal) } finally { active-- }
      return { source: source(input.targetSymbol.name, 'value + 1'), summary: 'Improved' }
    },
    async implement(input) {
      implementations.push(input.declaration.name)
      active++
      maximum = Math.max(maximum, active)
      if (implementations.length === 2) implementationsStarted.resolve()
      if (input.declaration.name === 'second') assert.match(input.existingModuleSource, /function first/)
      try { await waitGate(implementationGate, input.signal) } finally { active-- }
      return { source: (input.existingModuleSource ?? '') + source(input.declaration.name), summary: 'Implemented' }
    },
  }, { legacyBatchScheduling: true, maxConcurrentSubagents: 2 })
  const completion = current.finalize('', {
    declare: [
      declaration('first', 'primitives', { modulePath: 'primitives/shared' }),
      declaration('second', 'primitives', { modulePath: 'primitives/shared' }),
      declaration('independent', 'primitives'),
    ],
    improve: ['firstSeed', 'secondSeed'].map(name => ({ target: `skills/${name}.${name}`, guidance: 'Generalize this calculation.' })),
  })
  await improvementsStarted.promise
  assert.equal(active, 2)
  assert.deepEqual(implementations, [])
  improvementGate.resolve()
  await implementationsStarted.promise
  assert.deepEqual(implementations, ['first', 'independent'])
  assert.equal(active, 2)
  implementationGate.resolve()
  await completion
  assert.deepEqual(implementations, ['first', 'independent', 'second'])
  assert.equal(maximum, 2)
})

test('legacy mode rejects later-phase dependencies promptly while the DAG scheduler can satisfy them', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  const original = await seed(store)
  const beforeAudits = (await readdir(join(store.rootDir, '.evolution-audit'))).sort()
  const order = []
  const dispatcher = {
    name: 'legacy-reverse-dependency-fixture',
    async implement(input) {
      order.push(input.declaration.name)
      return { source: source(input.declaration.name), summary: 'Dependency' }
    },
    async improve(input) {
      order.push(input.targetSymbol.name)
      assert.equal(input.dependencyModules[0].modulePath, 'primitives/benchmarkLow')
      return { source: `import { benchmarkLow } from '../primitives/benchmarkLow.js'\n${source('seeded', 'benchmarkLow(value)')}`, summary: 'Improved using new dependency' }
    },
  }
  const requests = {
    declare: [declaration('benchmarkLow', 'primitives')],
    improve: [{ target: 'skills/seeded.seeded', guidance: 'Generalize using the requested dependency.', dependsOn: ['primitives/benchmarkLow.benchmarkLow'] }],
  }
  const legacy = flight(t, store, dispatcher, { legacyBatchScheduling: true })
  await assert.rejects(legacy.finalize('', requests), /Legacy batch scheduling cannot satisfy reverse dependency:.*later phase/)
  assert.deepEqual(order, [])
  assert.equal((await store.readModule('skills/seeded')).digest, original.record.digest)
  assert.deepEqual((await readdir(join(store.rootDir, '.evolution-audit'))).sort(), beforeAudits)
  const dag = flight(t, store, dispatcher)
  await dag.finalize('', requests)
  assert.deepEqual(order, ['benchmarkLow', 'seeded'])
})

test('legacy benchmark scheduling refuses incremental admission before finalization', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  let calls = 0
  const current = flight(t, store, {
    name: 'legacy-nonstream-fixture',
    async implement() { calls++; throw new Error('Unexpected implementation') },
    async improve() { calls++; throw new Error('Unexpected improvement') },
  }, { legacyBatchScheduling: true })
  assert.throws(() => current.addDeclarations([declaration('notStreamed')]), /nonstream finalization only/)
  assert.throws(() => current.addImprovements([{ target: 'seeded', guidance: 'Generalize.' }]), /nonstream finalization only/)
  await current.drain()
  assert.equal(calls, 0)
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
})
