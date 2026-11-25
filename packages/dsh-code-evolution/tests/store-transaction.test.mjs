import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { lstat, mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { LayeredCodeStore } from '../lib/store.js'

const source = (name, body = 'value') => `export function ${name}(value: number): number { return ${body}; }\n`
const write = (modulePath, text, expectedDigest = null) => ({ modulePath, source: text, expectedDigest, operation: 'implement', reason: 'Transaction fixture' })

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), 'evolution-transaction-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  return new LayeredCodeStore(join(dir, 'repo'), 'typescript')
}

async function audits(store) {
  const names = await readdir(join(store.rootDir, '.evolution-audit'))
  return Promise.all(names.map(async name => JSON.parse(await readFile(join(store.rootDir, '.evolution-audit', name), 'utf8'))))
}

test('all read APIs leave a missing repository entirely absent', async t => {
  const store = await fixture(t)
  assert.deepEqual(await store.listModules(), [])
  assert.deepEqual(await store.searchFunctions('anything'), [])
  assert.equal(await store.findFunction('missing'), undefined)
  assert.deepEqual(await store.topologicalModules(), [])
  await assert.rejects(store.readModule('skills/missing'), { code: 'ENOENT' })
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
})

test('batch validates dependencies against the entire prospective snapshot and audits one transaction', async t => {
  const store = await fixture(t)
  const results = await store.writeBatch([
    write('skills/higher', `import { lower } from '../primitives/lower.js'\n${source('higher', 'lower(value)')}`),
    write('primitives/lower', source('lower')),
  ])
  assert.deepEqual(results.map(result => result.record.modulePath), ['skills/higher', 'primitives/lower'])
  assert.ok(results.every(result => result.previousDigest === null))
  assert.deepEqual((await store.topologicalModules(['skills/higher'])).map(record => record.modulePath), ['primitives/lower', 'skills/higher'])
  const records = await audits(store)
  assert.equal(records.length, 2)
  assert.equal(new Set(records.map(record => record.txId)).size, 1)
  for (const record of records) {
    assert.equal(record.nextDigest, (await store.readModule(record.modulePath)).digest)
    assert.equal(record.before, null)
    assert.equal(typeof record.after, 'string')
  }
  await assert.rejects(lstat(join(store.rootDir, '.evolution-transaction.json')), { code: 'ENOENT' })
})

test('invalid batch syntax, graph, and stale read sets never partially mutate modules or audits', async t => {
  const store = await fixture(t)
  const original = await store.writeModule(write('skills/original', source('original')))
  const before = await audits(store)
  const invalidBatches = [
    [write('skills/original', source('original', 'value + 1'), original.record.digest), write('skills/broken', 'export function broken( {')],
    [write('skills/original', source('original', 'value + 1'), original.record.digest), write('skills/missing', `import { absent } from './absent.js'\n${source('missing', 'absent(value)')}`)],
    [write('skills/a', `import { b } from './b.js'\n${source('a', 'b(value)')}`), write('skills/b', `import { a } from './a.js'\n${source('b', 'a(value)')}`)],
    [write('primitives/upward', `import { original } from '../skills/original.js'\n${source('upward', 'original(value)')}`)],
  ]
  for (const batch of invalidBatches) {
    await assert.rejects(store.writeBatch(batch), /syntax|Unresolved|Circular|Layer violation/i)
    assert.equal((await store.readModule('skills/original')).digest, original.record.digest)
    assert.deepEqual((await store.listModules()).map(record => record.modulePath), ['skills/original'])
    assert.deepEqual(await audits(store), before)
  }
  await assert.rejects(store.writeBatch([write('skills/newFunction', source('newFunction'))], {
    expectedDigests: { 'skills/original': '0'.repeat(64) },
  }), /CAS conflict on skills\/original/)
  assert.deepEqual((await store.listModules()).map(record => record.modulePath), ['skills/original'])
  assert.deepEqual(await audits(store), before)
})

test('two independent store instances cannot both win the same CAS', async t => {
  const store = await fixture(t)
  const original = await store.writeModule(write('skills/shared', source('shared')))
  const other = new LayeredCodeStore(store.rootDir, 'typescript')
  const results = await Promise.allSettled([
    store.writeModule(write('skills/shared', source('shared', 'value + 1'), original.record.digest)),
    other.writeModule(write('skills/shared', source('shared', 'value + 2'), original.record.digest)),
  ])
  assert.equal(results.filter(result => result.status === 'fulfilled').length, 1)
  assert.match(results.find(result => result.status === 'rejected').reason.message, /CAS conflict/)
  assert.equal((await audits(store)).length, 2)
})

function contender(t, store, digest, increment) {
  const ready = Promise.withResolvers()
  const result = Promise.withResolvers()
  const program = `
    import { LayeredCodeStore } from ${JSON.stringify(new URL('../lib/store.js', import.meta.url).href)};
    const store = new LayeredCodeStore(process.argv[1], 'typescript');
    process.once('message', async () => {
      try {
        const result = await store.writeModule({ modulePath: 'skills/shared', expectedDigest: process.argv[2],
          source: 'export function shared(value: number): number { return value + ' + process.argv[3] + '; }\\n',
          operation: 'improve', reason: 'Concurrent process' });
        process.send({ done: true, digest: result.record.digest });
      } catch (error) { process.send({ done: true, error: error.message }); }
      process.disconnect();
    });
    process.send({ ready: true });
  `
  const child = spawn(process.execPath, ['--input-type=module', '-e', program, store.rootDir, digest, String(increment)], { stdio: ['ignore', 'ignore', 'pipe', 'ipc'] })
  let stderr = ''
  child.stderr.on('data', data => { stderr += data })
  child.on('error', error => { ready.reject(error); result.reject(error) })
  child.on('message', message => {
    if (message.ready) ready.resolve()
    if (message.done) result.resolve(message)
  })
  child.on('exit', code => { if (code !== 0) { const error = new Error(`CAS contender exited ${code}: ${stderr}`); ready.reject(error); result.reject(error) } })
  t.after(() => { if (child.exitCode === null) child.kill() })
  return { ready: ready.promise, result: result.promise, start: () => child.send('go') }
}

test('cross-process lock guards CAS through durable publication, not only within one JS instance', { timeout: 15000 }, async t => {
  const store = await fixture(t)
  const original = await store.writeModule(write('skills/shared', source('shared')))
  const children = [contender(t, store, original.record.digest, 1), contender(t, store, original.record.digest, 2)]
  await Promise.all(children.map(child => child.ready))
  children.forEach(child => child.start())
  const outcomes = await Promise.all(children.map(child => child.result))
  assert.equal(outcomes.filter(outcome => !outcome.error).length, 1)
  assert.match(outcomes.find(outcome => outcome.error).error, /CAS conflict/)
  assert.equal((await audits(store)).length, 2)
  assert.equal((await store.readModule('skills/shared')).digest, outcomes.find(outcome => !outcome.error).digest)
})

test('speculative flights overlay a committed crash journal without replaying it', { timeout: 10000 }, async t => {
  const { EvolutionFlight } = await import('../lib/planner.js')
  const store = await fixture(t)
  await store.init()
  const txId = randomUUID()
  const files = [
    { path: 'primitives/recovered.ts', source: source('recovered') },
    { path: 'skills/dependent.ts', source: `import { recovered } from '../primitives/recovered.js'\n${source('dependent', 'recovered(value)')}` },
    { path: `.evolution-audit/${txId}-0.json`, source: JSON.stringify({ txId, modulePath: 'primitives/recovered', nextDigest: store.prepareModule('primitives/recovered', source('recovered')).digest, after: source('recovered') }) },
  ]
  // Simulate a crash after the commit decision and the first module's rename.
  const journalPath = join(store.rootDir, '.evolution-transaction.json')
  const journalBytes = JSON.stringify({ version: 1, files })
  await writeFile(journalPath, journalBytes)
  await writeFile(join(store.rootDir, 'primitives/recovered.ts'), source('recovered'))
  const directories = ['', 'primitives', 'skills', 'workflows', '.evolution-audit']
  const physicalEntries = () => Promise.all(directories.map(async directory => [directory, (await readdir(join(store.rootDir, directory))).sort()]))
  const beforeEntries = await physicalEntries()
  const started = Promise.withResolvers()
  let observedAbort = false
  const current = new EvolutionFlight({
    store, agent: { id: 'speculative-crash-reader' }, signal: new AbortController().signal, primitiveContract: null,
    dispatcher: {
      name: 'journal-overlay-fixture',
      async implement(input) {
        input.signal.throwIfAborted()
        const stopped = Promise.withResolvers()
        const onAbort = () => stopped.reject(input.signal.reason)
        input.signal.addEventListener('abort', onAbort, { once: true })
        started.resolve(input)
        try {
          await stopped.promise
          throw new Error('Speculative child unexpectedly resumed')
        } finally {
          observedAbort = input.signal.aborted
          input.signal.removeEventListener('abort', onAbort)
        }
      },
      async improve() { throw new Error('Unexpected improvement') },
    },
  })
  try {
    current.addDeclarations([{ name: 'pendingHelper', layer: 'workflows', signature: 'function pendingHelper(value: number): number', spec: 'Use the journal-backed dependency.', dependsOn: ['skills/dependent.dependent'] }])
    const input = await started.promise
    assert.equal(input.dependencyModules[0].modulePath, 'skills/dependent')
    assert.equal(input.dependencyModules[0].source, files[1].source)
    // Repository tools used by speculative children must be nonmutating too.
    assert.equal((await store.readModule('skills/dependent')).source, files[1].source)
    assert.deepEqual((await store.searchFunctions('dependent')).map(fn => fn.id), ['skills/dependent.dependent'])
    assert.deepEqual((await store.topologicalModules()).map(record => record.modulePath), ['primitives/recovered', 'skills/dependent'])
    current.abort(new Error('Abandoned speculative crash-journal reader'))
    await current.drain()
    assert.equal(observedAbort, true)
    assert.equal(await readFile(journalPath, 'utf8'), journalBytes)
    assert.equal(await readFile(join(store.rootDir, 'primitives/recovered.ts'), 'utf8'), source('recovered'))
    assert.deepEqual(await physicalEntries(), beforeEntries)
    await assert.rejects(lstat(join(store.rootDir, 'skills/dependent.ts')), { code: 'ENOENT' })
    await assert.rejects(lstat(join(store.rootDir, 'workflows/pendingHelper.ts')), { code: 'ENOENT' })
  } finally {
    current.abort()
    await current.drain()
  }
  // Explicit initialization still recovers the durable transaction completely.
  await store.init()
  const snapshot = await store.topologicalModules()
  assert.deepEqual(snapshot.map(record => record.modulePath), ['primitives/recovered', 'skills/dependent'])
  assert.equal((await audits(store))[0].txId, txId)
  await assert.rejects(lstat(journalPath), { code: 'ENOENT' })
})

test('failed publication remains recoverable and readers cannot observe its partial snapshot', async t => {
  const store = await fixture(t)
  await store.init()
  // An actual filesystem failure after journaling, rather than a mocked write API.
  await mkdir(join(store.rootDir, 'skills/blocked.ts'))
  await assert.rejects(store.writeBatch([
    write('skills/first', source('first')),
    write('skills/blocked', source('blocked')),
  ]), /directory|EISDIR|ENOTDIR/i)
  const committed = await store.listModules()
  assert.deepEqual(committed.map(record => record.modulePath), ['skills/blocked', 'skills/first'])
  assert.ok((await lstat(join(store.rootDir, '.evolution-transaction.json'))).isFile())
  assert.ok((await lstat(join(store.rootDir, 'skills/blocked.ts'))).isDirectory())
  await rm(join(store.rootDir, 'skills/blocked.ts'), { recursive: true })
  await store.init()
  const recovered = await store.listModules()
  assert.deepEqual(recovered.map(record => record.modulePath), ['skills/blocked', 'skills/first'])
  assert.equal((await audits(store)).length, 2)
  await assert.rejects(lstat(join(store.rootDir, '.evolution-transaction.json')), { code: 'ENOENT' })
})

test('a crashed lock holder is reaped without treating a live holder as stale', { timeout: 10000 }, async t => {
  const store = await fixture(t)
  await store.init()
  const exited = Promise.withResolvers()
  const child = spawn(process.execPath, ['-e', ''], { stdio: 'ignore' })
  child.once('error', exited.reject)
  child.once('exit', exited.resolve)
  const pid = child.pid
  await exited.promise
  const lock = join(store.rootDir, '.evolution-lock')
  await mkdir(lock)
  await mkdir(join(lock, `owner-${pid}-${randomUUID()}`))
  await store.writeModule(write('skills/afterCrash', source('afterCrash')))
  assert.equal((await store.listModules()).length, 1)
  await assert.rejects(lstat(lock), { code: 'ENOENT' })
})

test('pre-aborted transactions and symlinked audit destinations never publish', async t => {
  const store = await fixture(t)
  const aborted = new AbortController()
  aborted.abort(new Error('Publication cancelled'))
  await assert.rejects(store.writeBatch([write('skills/never', source('never'))], { signal: aborted.signal }), /Publication cancelled/)
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
  await store.init()
  const outside = join(store.rootDir, '..', 'outside')
  await mkdir(outside)
  await rm(join(store.rootDir, '.evolution-audit'), { recursive: true })
  await symlink(outside, join(store.rootDir, '.evolution-audit'))
  await assert.rejects(store.writeModule(write('skills/never', source('never'))), /Symlink forbidden/)
  assert.deepEqual(await readdir(outside), [])
  assert.deepEqual(await store.listModules(), [])
})

test('Python package imports resolve all imported submodules before DAG and layer validation', async t => {
  const fixtureStore = await fixture(t)
  const store = new LayeredCodeStore(fixtureStore.rootDir, 'python')
  const helper = 'def helper(value):\n    return value\n'
  const other = 'def other(value):\n    return value\n'
  const consumer = 'from primitives.nested import helper, other\n\ndef consumer(value):\n    return helper.helper(value) + other.other(value)\n'
  const results = await store.writeBatch([
    write('skills/consumer', consumer),
    write('primitives/nested/helper', helper),
    write('primitives/nested/other', other),
  ])
  assert.deepEqual(results[0].record.imports, ['primitives/nested/helper', 'primitives/nested/other'])
  assert.deepEqual((await store.readModule('skills/consumer')).imports, ['primitives/nested/helper', 'primitives/nested/other'])
  assert.deepEqual((await store.topologicalModules(['skills/consumer'])).map(record => record.modulePath), ['primitives/nested/helper', 'primitives/nested/other', 'skills/consumer'])
  const before = await audits(store)
  await assert.rejects(store.writeBatch([
    write('skills/cycle', 'from skills.nested import child\n\ndef cycle(value):\n    return child.child(value)\n'),
    write('skills/nested/child', 'from skills.cycle import cycle\n\ndef child(value):\n    return cycle(value)\n'),
  ]), /Circular dependency/)
  assert.deepEqual(await audits(store), before)
})
