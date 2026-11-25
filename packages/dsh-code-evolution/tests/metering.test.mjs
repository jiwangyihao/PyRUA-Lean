import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { assembleExecutableCode, usagePrefix } from '../lib/assembly.js'
import { MAX_METER_FUNCTIONS, MAX_METER_RECORD_CHARS, parseRuntimeUsage } from '../lib/metering.js'
import { analyzeGovernance, recordGovernanceUsage } from '../lib/governance.js'
import { LayeredCodeStore } from '../lib/store.js'

const nonce = 'body-semantics'
const prefix = usagePrefix(nonce)
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor

async function fixture(t, language, source) {
  const root = await mkdtemp(join(tmpdir(), 'evolution-metering-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const store = new LayeredCodeStore(root, language)
  await store.writeModule({ modulePath: 'skills/meter', source, expectedDigest: null, operation: 'implement', reason: 'metering regression' })
  return store
}

async function execute(store, composition, metered = true) {
  const code = assembleExecutableCode(store, await store.topologicalModules(), composition, null, metered ? nonce : undefined)
  const logs = []
  let result
  if (store.language === 'typescript') {
    const tools = { events: [] }
    try { result = { value: await new AsyncFunction('tools', 'console', code)(tools, { log: line => logs.push(line) }), error: null } }
    catch (error) { result = { value: null, error: error.name } }
    result.events = tools.events
  } else {
    const program = `import asyncio, json\nclass Tools:\n    def __init__(self): self.events=[]\nasync def run(tools):\n${code.split('\n').map(line => '    ' + line).join('\n')}\ntools=Tools()\ntry:\n    result={"value":asyncio.run(run(tools)),"error":None}\nexcept BaseException as error:\n    result={"value":None,"error":type(error).__name__}\nresult["events"]=tools.events\nprint("__test_result:"+json.dumps(result))`
    const process = spawnSync('python3', ['-I', '-B', '-c', program], { encoding: 'utf8', timeout: 5000 })
    assert.equal(process.status, 0, process.stderr)
    for (const line of process.stdout.trimEnd().split('\n')) {
      if (line.startsWith('__test_result:')) result = JSON.parse(line.slice('__test_result:'.length))
      else logs.push(line)
    }
  }
  return { result, logs, usage: parseRuntimeUsage(logs, prefix).usage }
}

function pairs(usage) {
  assert.notEqual(usage.completedCounts, null)
  return Object.fromEntries(Object.entries(usage.counts).map(([id, entered]) => [id.split('.').at(-1), [entered, usage.completedCounts[id]]]))
}

for (const language of ['typescript', 'python']) test(`${language}: body counters preserve multiple returns, finally overrides, recursion, docs, and locals`, async t => {
  const source = language === 'typescript' ? `
export function normal(n) { "use strict"; if (n < 0) return -1; if (n > 0) return n; }
export function recursive(n) { return n ? recursive(n - 1) + 1 : 0; }
export function rescued() { try { throw Error('caught'); } finally { return 7; } }
export function failed() { try { return 1; } finally { throw Error('final'); } }
export function overwritten() { try { return 1; } finally { return 2; } }
export function cancelledReturn() { for (let i = 0; i < 1; i++) { try { return 9; } finally { break; } } }
export function nested(n) { var copy = n; const inner = () => { return copy + 1 }; return inner(); }
export const arrow = n => n + 2;
export function empty() {}
` : `
def normal(n):
    """Original function documentation."""
    if n < 0: return -1
    if n > 0: return n

def recursive(n):
    return recursive(n - 1) + 1 if n else 0

def rescued():
    try: raise ValueError('caught')
    finally: return 7

def failed():
    try: return 1
    finally: raise ValueError('final')

def overwritten():
    try: return 1
    finally: return 2

def cancelledReturn():
    for i in range(1):
        try: return 9
        finally: break

def nested(n):
    copy = n
    def inner(): return copy + 1
    return inner()

def arrow(n): return n + 2

def empty(): pass
`
  const store = await fixture(t, language, source)
  const composition = language === 'typescript' ? `
const result = [normal(-1), normal(0) ?? null, normal(2), recursive(3), rescued(), overwritten(), cancelledReturn() ?? null, nested(8), arrow(3), empty() ?? null];
try { failed() } catch {}
return result;
` : `
assert normal.__doc__ == 'Original function documentation.'
result = [normal(-1), normal(0), normal(2), recursive(3), rescued(), overwritten(), cancelledReturn(), nested(8), arrow(3), empty()]
try: failed()
except ValueError: pass
return result
`
  const actual = await execute(store, composition)
  assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
  assert.deepEqual(actual.result.value, [-1, null, 2, 3, 7, 2, null, 9, 5, null])
  assert.equal(actual.logs.length, 1)
  assert.equal(actual.usage.coverage, 'complete')
  assert.deepEqual(pairs(actual.usage), { normal: [3, 3], recursive: [4, 4], rescued: [1, 1], failed: [1, 0], overwritten: [1, 1], cancelledReturn: [1, 1], nested: [1, 1], arrow: [1, 1], empty: [1, 1] })
})

test('typescript: returned thenables settle outside original catch/finally; rejected promises never complete', async t => {
  const store = await fixture(t, 'typescript', `
export async function returned(value) { try { return value; } catch { tools.events.push('caught'); return 99; } finally { tools.events.push('finally'); } }
export async function awaited(value) { return await value; }
export async function overwritten() { try { return { then(resolve) { resolve(1) } }; } finally { return { then(resolve) { resolve(2) } }; } }
export const arrow = async value => value;
export function wrapper(value) { return awaited(value); }
`)
  const composition = `
const yes = { then(resolve) { tools.events.push('resolve'); resolve(4) } };
const no = { then(_resolve, reject) { tools.events.push('reject'); reject(Error('no')) } };
const values = [await returned(yes), await awaited(yes), await overwritten(), await arrow(yes)];
try { await returned(no) } catch { tools.events.push('outer') }
try { await awaited(no) } catch { tools.events.push('outer') }
values.push(await wrapper(yes));
return values;
`
  const actual = await execute(store, composition)
  assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
  assert.deepEqual(actual.result.value, [4, 4, 2, 4, 4])
  assert.equal(actual.result.events.includes('caught'), false)
  assert.equal(actual.usage.coverage, 'complete')
  assert.deepEqual(pairs(actual.usage), { returned: [2, 1], awaited: [3, 2], overwritten: [1, 1], arrow: [1, 1], wrapper: [1, 1] })
})

test('python: awaiting drives entry, rejection is not completion, and synchronous coroutine creation is separate', async t => {
  const store = await fixture(t, 'python', `
async def awaited(value):
    """Keep the coroutine docstring."""
    return await value

def wrapper(value): return awaited(value)

async def never(value): return await value
`)
  const composition = `
class Value:
    def __init__(self, fail=False): self.fail=fail
    def __await__(self):
        if False: yield
        if self.fail: raise ValueError('no')
        return 4
assert awaited.__doc__ == 'Keep the coroutine docstring.'
unused = never(Value())
unused.close()
created = wrapper(Value())
created.close()
values = [await awaited(Value()), await wrapper(Value())]
try: await awaited(Value(True))
except ValueError: pass
return values
`
  const actual = await execute(store, composition)
  assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
  assert.deepEqual(actual.result.value, [4, 4])
  assert.deepEqual(pairs(actual.usage), { awaited: [3, 2], wrapper: [2, 2], never: [0, 0] })
  assert.equal(actual.usage.coverage, 'complete')
})

for (const language of ['typescript', 'python']) test(`${language}: suspended unawaited work is partial, never fabricated completion`, async t => {
  const source = language === 'typescript' ? 'export async function pending(value) { return await value; }' : 'async def pending(value):\n    return await value\n'
  const store = await fixture(t, language, source)
  const composition = language === 'typescript' ? 'pending(new Promise(() => {})); return 3;' : `
class Pending:
    def __await__(self):
        yield 'paused'
coroutine = pending(Pending())
assert coroutine.send(None) == 'paused'
tools.events.append('suspended')
return 3
`
  const actual = await execute(store, composition)
  assert.equal(actual.result.value, 3)
  assert.equal(actual.usage.coverage, 'partial')
  assert.deepEqual(pairs(actual.usage), { pending: [1, 0] })
})

for (const language of ['typescript', 'python']) test(`${language}: generators count exhaustion, not construction, yielded values, or early close`, async t => {
  const source = language === 'typescript' ? `
export function* sequence() { try { const sent = yield 1; yield sent; return 9; } finally { tools.events.push('closed'); } }
export function* unused() { yield 99; }
export function* delegated() { return yield* sequence(); }
export function* finalYield() { try { return 8; } finally { yield 2; } }
export function* rescued() { try { yield 1; } finally { return 7; } }
` : `
def sequence():
    try:
        sent = yield 1
        yield sent
        return 9
    finally: tools.events.append('closed')

def unused(): yield 99

def delegated(): return (yield from sequence())

def finalYield():
    try: return 8
    finally: yield 2

def rescued():
    try: yield 1
    finally: return 7
`
  const store = await fixture(t, language, source)
  const composition = language === 'typescript' ? `
unused();
const exhausted = sequence();
const values = [exhausted.next().value, exhausted.next(4).value, exhausted.next().value];
const closed = sequence(); closed.next(); closed.return();
const thrown = sequence(); thrown.next(); try { thrown.throw(Error('injected')) } catch {}
const delegatedIterator = delegated(); values.push(delegatedIterator.next().value, delegatedIterator.next(5).value, delegatedIterator.next().value);
const interruptedFinally = finalYield(); values.push(interruptedFinally.next().value); interruptedFinally.return();
const normalFinally = finalYield(); values.push(normalFinally.next().value, normalFinally.next().value);
const overriddenClose = rescued(); overriddenClose.next(); values.push(overriddenClose.return().value);
return values;
` : `
unused()
exhausted = sequence()
values = [next(exhausted), exhausted.send(4)]
try: next(exhausted)
except StopIteration as done: values.append(done.value)
closed = sequence()
next(closed)
closed.close()
thrown = sequence()
next(thrown)
try: thrown.throw(ValueError('injected'))
except ValueError: pass
delegated_iterator = delegated()
values.extend([next(delegated_iterator), delegated_iterator.send(5)])
try: next(delegated_iterator)
except StopIteration as done: values.append(done.value)
interrupted_finally = finalYield()
values.append(next(interrupted_finally))
interrupted_finally.close()
normal_finally = finalYield()
values.append(next(normal_finally))
try: next(normal_finally)
except StopIteration as done: values.append(done.value)
overridden_close = rescued()
next(overridden_close)
overridden_close.close()
return values
`
  const actual = await execute(store, composition)
  assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
  assert.equal(actual.result.error, null)
  assert.equal(actual.usage.coverage, 'complete')
  assert.deepEqual(pairs(actual.usage), { sequence: [4, 2], unused: [0, 0], delegated: [1, 1], finalYield: [2, 1], rescued: [1, 1] })
})

for (const language of ['typescript', 'python']) test(`${language}: async generators preserve send/throw/close and normal exhaustion`, async t => {
  const store = await fixture(t, language, language === 'typescript' ? `
export async function* values() { try { yield 1; yield 2; } finally { tools.events.push('closed'); } }
export async function* unused() { yield 9; }
` : `
async def values():
    try:
        yield 1
        yield 2
    finally: tools.events.append('closed')

async def unused(): yield 9
`)
  const composition = language === 'typescript' ? `
unused();
const seen = [];
for await (const value of values()) seen.push(value);
const closed = values(); await closed.next(); await closed.return();
const thrown = values(); await thrown.next(); try { await thrown.throw(Error('injected')) } catch {}
return seen;
` : `
unused()
seen = [value async for value in values()]
closed = values()
await closed.__anext__()
await closed.aclose()
thrown = values()
await thrown.__anext__()
try: await thrown.athrow(ValueError('injected'))
except ValueError: pass
return seen
`
  const actual = await execute(store, composition)
  assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
  assert.deepEqual(actual.result.value, [1, 2])
  assert.equal(actual.usage.coverage, 'complete')
  assert.deepEqual(pairs(actual.usage), { values: [3, 1], unused: [0, 0] })
})

for (const language of ['typescript', 'python']) test(`${language}: failed enclosing programs retain completed function evidence`, async t => {
  const store = await fixture(t, language, language === 'typescript'
    ? 'export function good() { return 1; } export function bad() { throw Error("failure"); }'
    : 'def good(): return 1\ndef bad(): raise ValueError("failure")\n')
  const actual = await execute(store, language === 'typescript' ? 'good(); bad();' : 'good()\nbad()')
  assert.notEqual(actual.result.error, null)
  assert.equal(actual.usage.coverage, 'complete')
  assert.deepEqual(pairs(actual.usage), { good: [1, 1], bad: [1, 0] })
  await recordGovernanceUsage(store, { runId: nonce, outcome: 'failed', ...actual.usage })
  const analysis = await analyzeGovernance(store)
  assert.equal(analysis.usage.completedCounts['skills/meter.good'], 1)
  assert.equal(analysis.usage.completedCounts['skills/meter.bad'], 0)
  assert.equal(analysis.usage.failedRuns, 1)
})

for (const language of ['typescript', 'python']) test(`${language}: process termination without finally is unknown rather than zero`, async t => {
  const store = await fixture(t, language, language === 'typescript' ? 'export function entered() { return 1; }' : 'def entered(): return 1\n')
  const composition = language === 'typescript' ? 'entered(); process.exit(0);' : 'entered()\nimport os\nos._exit(0)'
  const code = assembleExecutableCode(store, await store.topologicalModules(), composition, null, nonce)
  const command = language === 'typescript'
    ? ['node', ['--input-type=module', '-e', `await (async () => {${code}\n})()`]]
    : ['python3', ['-I', '-B', '-c', `import asyncio\nasync def run():\n${code.split('\n').map(line => '    '+line).join('\n')}\nasyncio.run(run())`]]
  const process = spawnSync(command[0], command[1], { encoding: 'utf8', timeout: 5000 })
  assert.equal(process.status, 0, process.stderr)
  const usage = parseRuntimeUsage(process.stdout.trimEnd() ? process.stdout.trimEnd().split('\n') : [], prefix).usage
  assert.deepEqual(usage, { counts: {}, completedCounts: null, coverage: 'unknown' })
  await recordGovernanceUsage(store, { runId: nonce, outcome: 'aborted', ...usage })
  const analysis = await analyzeGovernance(store)
  assert.equal(analysis.usage.recordedRuns, 1)
  assert.equal(analysis.usage.measuredRuns, 0)
  assert.equal(analysis.usage.completedCounts, null)
  assert.equal(analysis.usage.unknownRuns, 1)
  assert.deepEqual(analysis.unobservedFunctions, [])
})

test('usage records are bounded, validated, and stripped without disrupting program output', () => {
  const record = prefix + JSON.stringify({ version: 2, coverage: 'partial', counts: { 'skills/meter.run': [3, 2] } })
  const parsed = parseRuntimeUsage(['application output', record], prefix)
  assert.deepEqual(parsed.logs, ['application output'])
  assert.deepEqual(pairs(parsed.usage), { run: [3, 2] })
  for (const records of [[], [record, record], [prefix+'{'], [prefix+' '.repeat(MAX_METER_RECORD_CHARS + 1)],
    [prefix+JSON.stringify({ version: 2, coverage: 'complete', counts: { 'skills/meter.run': [1, 2] } })],
    [prefix+JSON.stringify({ version: 2, coverage: 'complete', counts: { 'skills/meter.run': [-1, 0] } })],
    [prefix+JSON.stringify({ version: 1, counts: { 'skills/meter.run': 1 } })],
    [prefix+JSON.stringify({ version: 2, coverage: 'complete', counts: Object.fromEntries(Array.from({ length: MAX_METER_FUNCTIONS + 1 }, (_, i) => [`skills/meter.f${i}`, [0, 0]])) })]]) {
    const result = parseRuntimeUsage(['keep', ...records], prefix)
    assert.deepEqual(result.logs, ['keep'])
    assert.deepEqual(result.usage, { counts: {}, completedCounts: null, coverage: 'unknown' })
  }
})

test('legacy v1 journals retain entries but never infer completion from program success', async t => {
  const store = await fixture(t, 'python', 'def used(): return 1\ndef untouched(): return 2\n')
  const runId = 'historical-entry-only'
  const path = join(store.rootDir, '.evolution-audit', `usage-${createHash('sha256').update(runId).digest('hex')}.json`)
  const original = JSON.stringify({ kind: 'runtime-usage', version: 1, timestamp: '2025-01-01T00:00:00Z', runId, outcome: 'succeeded', counts: { 'skills/meter.used': 3 } })
  await writeFile(path, original)
  const legacy = await analyzeGovernance(store)
  assert.equal(legacy.usage.counts['skills/meter.used'], 3)
  assert.equal(legacy.usage.completedCounts, null)
  assert.equal(legacy.usage.completionCoverage, 'unknown')
  assert.equal(legacy.usage.completionUnknownRuns, 1)
  assert.equal(legacy.usage.legacyRuns, 1)
  assert.deepEqual(legacy.unobservedFunctions, [])
  await recordGovernanceUsage(store, { runId: 'measured-failure', outcome: 'failed', counts: { 'skills/meter.used': 2 }, completedCounts: { 'skills/meter.used': 1 }, coverage: 'complete' })
  const mixed = await analyzeGovernance(store)
  assert.equal(mixed.usage.counts['skills/meter.used'], 5)
  assert.equal(mixed.usage.completedCounts['skills/meter.used'], 1)
  assert.equal(mixed.usage.completionCoverage, 'partial')
  assert.equal(mixed.usage.completionMeasuredRuns, 1)
  assert.equal(mixed.usage.completionUnknownRuns, 1)
  assert.equal(await readFile(path, 'utf8'), original, 'historical evidence must remain byte-identical')
  const files = (await readdir(join(store.rootDir, '.evolution-audit'))).filter(name => name.startsWith('usage-'))
  assert.equal(files.length, 2)
})

test('typescript: program-returned promises settle before the sole final snapshot', async t => {
  const store = await fixture(t, 'typescript', 'export async function returned(value) { return value; }')
  for (const fail of [false, true]) {
    const composition = `return returned({ then(resolve, reject) { ${fail ? "reject(Error('no'))" : 'resolve(8)'} } });`
    const actual = await execute(store, composition)
    assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
    assert.equal(actual.logs.length, 1)
    assert.equal(actual.usage.coverage, 'complete')
    assert.deepEqual(pairs(actual.usage), { returned: [1, fail ? 0 : 1] })
  }
})

for (const language of ['typescript', 'python']) test(`${language}: runtime capacity omissions are partial and never exported as zero hits`, async t => {
  const source = Array.from({ length: MAX_METER_FUNCTIONS + 1 }, (_, i) => language === 'typescript'
    ? `export function f${i}() { return ${i}; }`
    : `def f${i}(): return ${i}`).join('\n')
  const store = await fixture(t, language, source)
  const actual = await execute(store, `return [f0(), f${MAX_METER_FUNCTIONS}()]`)
  assert.deepEqual(actual.result.value, [0, MAX_METER_FUNCTIONS])
  assert.equal(actual.logs.length, 1)
  assert.ok(actual.logs[0].length < MAX_METER_RECORD_CHARS)
  assert.equal(actual.usage.coverage, 'partial')
  assert.equal(Object.keys(actual.usage.counts).length, MAX_METER_FUNCTIONS)
  assert.equal(actual.usage.counts['skills/meter.f0'], 1)
  assert.equal(actual.usage.completedCounts['skills/meter.f0'], 1)
  assert.equal(Object.hasOwn(actual.usage.counts, `skills/meter.f${MAX_METER_FUNCTIONS}`), false)
  assert.equal(Object.hasOwn(actual.usage.completedCounts, `skills/meter.f${MAX_METER_FUNCTIONS}`), false)
})

for (const language of ['typescript', 'python']) test(`${language}: instrumentation bindings do not shadow authored parameters and locals`, async t => {
  const store = await fixture(t, language, language === 'typescript'
    ? 'export function collision(__ce_body_enter) { const __ce_result = __ce_body_enter; return this.offset + arguments[0] + __ce_result; }'
    : 'def collision(_ce_body_meter):\n    return _ce_body_meter + 1\n')
  const composition = language === 'typescript' ? 'return collision.call({offset: 1}, 3)' : 'return collision(3)'
  const actual = await execute(store, composition)
  assert.deepEqual(actual.result, (await execute(store, composition, false)).result)
  assert.equal(actual.result.value, language === 'typescript' ? 7 : 4)
  assert.deepEqual(pairs(actual.usage), { collision: [1, 1] })
})

test('typescript: export aliases meter the implementation body and recursive calls', async t => {
  const store = await fixture(t, 'typescript', 'function local(n) { return n ? local(n - 1) + 1 : 0; } export { local as named };')
  const actual = await execute(store, 'return named(3)')
  assert.equal(actual.result.value, 3)
  assert.equal(actual.usage.coverage, 'complete')
  assert.deepEqual(pairs(actual.usage), { named: [4, 4] })
})

test('PTC handoff journals failed, partial, and hard-aborted metered runs but leaves unmetered runs alone', async t => {
  const { Context } = await import('@deepseek-ai/cordis')
  const { ToolCallId } = await import('@deepseek-ai/dsh-llm')
  const { PtcExecutor } = await import('@deepseek-ai/dsh-tool-executor-ptc')
  const { Session, SessionId } = await import('@deepseek-ai/dsh-session')
  const { ToolsService } = await import('@deepseek-ai/dsh-tools')
  const { createCodeEvolutionService } = await import('../lib/index.js')
  const root = await mkdtemp(join(tmpdir(), 'evolution-metering-handoff-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const repoDir = join(root, 'repository'), ctx = new Context()
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return root } })
  ctx.provide('ptcRuntime', {
    language: 'typescript', programFormat: 'function-body', retainsState: false, isolation: 'test',
    resolve: request => ({ ...request, timeoutMs: 10000, sandboxPolicy: { mode: 'read-only', workspaceRoot: root } }),
    release: async () => {},
    async run(spec) {
      if (spec.program.includes('process.exit')) {
        const process = spawnSync('node', ['--input-type=module', '-e', `await (async () => {${spec.program}\n})()`], { encoding: 'utf8', timeout: 5000 })
        assert.equal(process.status, 0, process.stderr)
        return { logs: process.stdout.trimEnd() ? process.stdout.trimEnd().split('\n') : [], error: { kind: 'abort', message: 'Test worker exited before a final snapshot' } }
      }
      const logs = []
      try { return { logs, value: await new AsyncFunction('console', spec.program)({ log: line => logs.push(line) }) } }
      catch { return { logs, error: { kind: 'exception', message: 'Expected test program failure' } } }
    },
  })
  const tools = await ctx.plugin(ToolsService)
  t.after(() => tools.dispose())
  const service = createCodeEvolutionService(ctx, { repoDir, language: 'typescript', streaming: false })
  const session = Session.create(SessionId('metering-handoff')), agent = { id: session.id, session, ctx, options: {} }
  const executor = service.wrapExecutor(new PtcExecutor(service.executionScope(ctx), { maxParallelSubCalls: 1 }, () => 1), ctx)
  const run = (id, code) => executor.execute({ agent, signal: new AbortController().signal, calls: [{ type: 'tool-call', name: 'run_code', id: ToolCallId(id), arguments: JSON.stringify({ code, description: id }) }] })
  const plain = await run('unmetered', 'return 1')
  assert.equal(plain.results[0].result.isError, false)
  const beforeUsage = await readdir(join(repoDir, '.evolution-audit')).catch(error => { if (error.code === 'ENOENT') return []; throw error })
  assert.equal(beforeUsage.some(name => name.startsWith('usage-')), false)
  const store = new LayeredCodeStore(repoDir, 'typescript')
  await store.writeModule({ modulePath: 'skills/meter', source: 'export function good() { return 1; } export function bad() { throw Error("expected"); } export async function pending(value) { return await value; }', expectedDigest: null, operation: 'implement', reason: 'metering handoff regression' })
  const failed = await run('failed', 'good(); bad();')
  assert.equal(failed.results[0].result.isError, true)
  const aborted = await run('hard-abort', 'good(); process.exit(0);')
  assert.equal(aborted.results[0].result.isError, true)
  const partial = await run('partial', 'pending(new Promise(() => {})); return 1;')
  assert.equal(partial.results[0].result.isError, false)
  assert.deepEqual(partial.results[0].result.value.logs, [])
  const names = (await readdir(join(repoDir, '.evolution-audit'))).filter(name => name.startsWith('usage-'))
  assert.equal(names.length, 3)
  const records = await Promise.all(names.map(name => readFile(join(repoDir, '.evolution-audit', name), 'utf8').then(JSON.parse)))
  assert.ok(records.every(record => record.version === 2))
  const failure = records.find(record => record.outcome === 'failed')
  assert.equal(failure.coverage, 'complete')
  assert.equal(failure.counts['skills/meter.bad'], 1)
  assert.equal(failure.completedCounts['skills/meter.bad'], 0)
  assert.equal(failure.completedCounts['skills/meter.good'], 1)
  const abort = records.find(record => record.outcome === 'aborted')
  assert.equal(abort.coverage, 'unknown')
  assert.deepEqual(abort.counts, {})
  assert.equal(abort.completedCounts, null)
  const pending = records.find(record => record.outcome === 'succeeded')
  assert.equal(pending.coverage, 'partial')
  assert.equal(pending.counts['skills/meter.pending'], 1)
  assert.equal(pending.completedCounts['skills/meter.pending'], 0)
})
