import assert from 'node:assert/strict'
import { lstat, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { PrimitiveContractValidationError, validatePrimitiveContract } from '../lib/contract.js'
import { EvolutionFlight } from '../lib/planner.js'
import { LayeredCodeStore } from '../lib/store.js'

const contract = language => ({ owner: 'registered-host', language, globalName: 'tools', declarationText: 'Registered primitives', toolNames: ['state', 'move'], callConvention: 'named-object' })
const definition = (language, name, call) => language === 'python'
  ? `async def ${name}():\n    return await ${call}\n`
  : `export async function ${name}(): Promise<unknown> { return await ${call}; }\n`
const declaration = (language, name, extra = {}) => ({ name, layer: 'skills', signature: language === 'python' ? `async def ${name}()` : `async function ${name}(): Promise<unknown>`, isAsync: true, spec: 'Read the registered host.', ...extra })

async function fixture(t, language) {
  const dir = await mkdtemp(join(tmpdir(), 'primitive-contract-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  return new LayeredCodeStore(join(dir, 'repo'), language)
}

function flight(t, store, dispatcher, extra = {}) {
  const current = new EvolutionFlight({ store, dispatcher, agent: { id: 'main' }, signal: new AbortController().signal, primitiveContract: contract(store.language), ...extra })
  t.after(async () => { current.abort(); await current.drain() })
  return current
}

for (const language of ['typescript', 'python']) {
  const invalid = [
    'tools.state()', 'tools.move(1, 2, 3)', 'tools.nonexistent({})', 'tools.state([])',
    'tools.state("wrong")', 'tools.state(1)', 'tools.state(-1)',
    ...(language === 'python' ? [
      'tools.state(None)', 'tools.state(True)', 'tools.state((1, 2))', 'tools.state({1, 2})',
      'tools.state(b"bytes")', 'tools.state(f"{value}")', 'tools.state([x for x in values])',
      'tools.state(*(args,))', 'tools.state(**args)', 'tools.state(args={})', 'tools.state({}, extra=1)',
    ] : [
      'tools.state(null)', 'tools.state(undefined)', 'tools.state(false)', 'tools.state(1n)',
      'tools.state(/pattern/)', 'tools.state(`value=${value}`)', 'tools.state(([] as any))',
      'tools.state(...args)', 'tools?.state?.()', 'tools["nonexistent"]({})', '(tools).state()',
    ]),
  ]
  test(`${language}: registered calls reject known bad shapes and members with structured repair locations`, () => {
    for (const call of invalid) {
      assert.throws(() => validatePrimitiveContract(language, definition(language, 'read', call), contract(language), 'skills/read'), error => {
        assert.ok(error instanceof PrimitiveContractValidationError, call)
        assert.equal(error.sourceName, 'skills/read')
        assert.ok(error.violations.length > 0, call)
        assert.ok(error.violations.every(v => v.line >= 1 && v.column >= 1), call)
        assert.match(error.message, /skills\/read:\d+:\d+: tools\./)
        assert.match(error.message, /named arguments|listed primitive/)
        return true
      }, call)
    }
  })

  test(`${language}: named objects and dynamic arguments remain supported`, () => {
    const calls = ['tools.state({})', 'tools.move(args)', 'tools.move(build_args())', 'tools[key](args)', ...(language === 'python'
      ? ['tools.move({**args})', 'tools.move({key: value for key, value in pairs})']
      : ['tools.move({...args})', 'tools.move(({value: 1} as const))'])]
    for (const call of calls) assert.doesNotThrow(() => validatePrimitiveContract(language, definition(language, 'read', call), contract(language)), call)
  })

  test(`${language}: positional, any, missing and absent primitive contracts remain unchanged`, () => {
    const source = definition(language, 'read', 'tools.nonexistent()')
    for (const callConvention of [undefined, 'positional', 'any']) {
      assert.doesNotThrow(() => validatePrimitiveContract(language, source, { ...contract(language), callConvention }))
    }
    assert.doesNotThrow(() => validatePrimitiveContract(language, source, null))
  })

  test(`${language}: checks use the declared global and never execute candidate source`, () => {
    const prefix = language === 'python' ? 'import nonexistent_private_package\nraise RuntimeError("must never execute")\n' : 'import "nonexistent-private-package";\nthrow new Error("must never execute");\n'
    assert.doesNotThrow(() => validatePrimitiveContract(language, prefix + definition(language, 'read', 'tools.state({})'), contract(language)))
    assert.doesNotThrow(() => validatePrimitiveContract(language, definition(language, 'read', 'tools.nonexistent()'), { ...contract(language), globalName: 'host' }))
    assert.throws(() => validatePrimitiveContract(language, definition(language, 'read', 'host.state()'), { ...contract(language), globalName: 'host' }), /host\.state/)
  })

  for (const call of ['tools.state()', 'tools.move(1, 2, 3)', 'tools.nonexistent({})']) {
    test(`${language}: planner repairs ${call} before publishing or supplying a dependent`, { timeout: 15000 }, async t => {
      const store = await fixture(t, language)
      const attempts = []
      const current = flight(t, store, {
        name: 'primitive-repair-fixture',
        async implement(input) {
          attempts.push(input)
          if (input.declaration.name === 'dependent') {
            assert.equal(input.dependencyModules.length, 1)
            assert.equal(input.dependencyModules[0].source, definition(language, 'read', 'tools.state({})'))
            return { source: definition(language, 'dependent', 'tools.state({})'), summary: 'Dependent sees validated source' }
          }
          if (!input.lastError) return { source: definition(language, 'read', call), summary: 'Invalid candidate' }
          assert.match(input.lastError, /skills\/read:\d+:\d+/)
          assert.equal((await store.listModules()).length, 0)
          return { source: definition(language, 'read', 'tools.state({})'), summary: 'Repaired actual source' }
        },
        async improve() { throw new Error('Unexpected improvement') },
      }, { maxRepairAttempts: 1 })
      const result = await current.finalize('', { declare: [declaration(language, 'read'), declaration(language, 'dependent', { dependsOn: ['skills/read.read'] })] })
      assert.equal(attempts.filter(input => input.declaration.name === 'read').length, 2)
      assert.equal(attempts.filter(input => input.declaration.name === 'dependent').length, 1)
      assert.equal(result.summary.implemented.length, 2)
      assert.equal((await store.readModule('skills/read')).source, definition(language, 'read', 'tools.state({})'))
    })
  }

  test(`${language}: every repair response is validated and exhaustion never publishes`, { timeout: 15000 }, async t => {
    const store = await fixture(t, language)
    let calls = 0
    const current = flight(t, store, {
      name: 'invalid-repair-fixture',
      async implement() { return { source: definition(language, 'read', ++calls === 1 ? 'tools.state()' : 'tools.nonexistent({})'), summary: 'Still invalid' } },
      async improve() { throw new Error('Unexpected improvement') },
    }, { maxRepairAttempts: 1 })
    await assert.rejects(current.finalize('', { declare: [declaration(language, 'read')] }), /tools\.nonexistent/)
    assert.equal(calls, 2)
    await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
  })

  test(`${language}: improvement validates proposed source, not the previously valid file`, { timeout: 15000 }, async t => {
    const store = await fixture(t, language)
    const before = definition(language, 'read', 'tools.state({})')
    await store.writeModule({ modulePath: 'skills/read', source: before, expectedDigest: null, operation: 'implement', reason: 'Seed valid source' })
    const attempts = []
    const current = flight(t, store, {
      name: 'primitive-improvement-fixture',
      async implement() { throw new Error('Unexpected implementation') },
      async improve(input) {
        attempts.push(input)
        if (!input.lastError) return { source: definition(language, 'read', 'tools.state()'), summary: 'Invalid proposed source' }
        assert.match(input.lastError, /tools\.state/)
        assert.equal((await store.readModule('skills/read')).source, before)
        return { source: definition(language, 'read', 'tools.move({})'), summary: 'Repaired improvement' }
      },
    }, { maxRepairAttempts: 1 })
    await current.finalize('', { improve: [{ target: 'skills/read.read', guidance: 'Use the registered move primitive.' }] })
    assert.equal(attempts.length, 2)
    assert.equal((await store.readModule('skills/read')).source, definition(language, 'read', 'tools.move({})'))
  })

  test(`${language}: invalid declared reuse is repaired while valid reuse stays fork-free`, { timeout: 15000 }, async t => {
    const store = await fixture(t, language)
    await store.writeModule({ modulePath: 'skills/read', source: definition(language, 'read', 'tools.state()'), expectedDigest: null, operation: 'implement', reason: 'Legacy invalid source' })
    const attempts = []
    const dispatcher = {
      name: 'reuse-repair-fixture',
      async implement(input) {
        attempts.push(input)
        assert.match(input.lastError, /tools\.state/)
        return { source: definition(language, 'read', 'tools.state({})'), summary: 'Repair legacy source' }
      },
      async improve() { throw new Error('Unexpected improvement') },
    }
    const first = await flight(t, store, dispatcher).finalize('', { declare: [declaration(language, 'read')] })
    assert.equal(attempts.length, 1)
    assert.deepEqual(first.summary.reused, [])
    const second = await flight(t, store, dispatcher).finalize('', { declare: [declaration(language, 'read')] })
    assert.equal(attempts.length, 1)
    assert.deepEqual(second.summary.reused, ['skills/read.read'])
  })

  test(`${language}: undeclared legacy snapshot cannot bypass validation during hot reuse`, { timeout: 15000 }, async t => {
    const store = await fixture(t, language)
    const original = await store.writeModule({ modulePath: 'skills/read', source: definition(language, 'read', 'tools.state()'), expectedDigest: null, operation: 'implement', reason: 'Legacy invalid source' })
    const current = flight(t, store, {
      name: 'no-mutation-fixture',
      async implement() { throw new Error('No declaration to repair') },
      async improve() { throw new Error('No requested improvement') },
    })
    await assert.rejects(current.finalize('await read()'), /skills\/read:\d+:\d+: tools\.state/)
    assert.equal((await store.readModule('skills/read')).digest, original.record.digest)
  })
}

test('TypeScript host detection respects lexical declarations, parameters, blocks, imports and catch bindings', () => {
  const valid = [
    'export function f(tools: any) { tools.nonexistent(); }',
    'export function f({tools}: any) { tools.nonexistent(); }',
    'export function f(tools: any) { return () => tools.nonexistent(); }',
    'export function f() { { const tools: any = {}; tools.nonexistent(); } }',
    'export function f() { try {} catch (tools) { tools.nonexistent(); } }',
    'export function f() { for (const tools of values) tools.nonexistent(); }',
    'import tools from "local"; export function f() { tools.nonexistent(); }',
    'export function f(undefined: any) { tools.state(undefined); }',
    'const text = "tools.state()"; // tools.nonexistent()\nexport function f() { return text; }',
  ]
  for (const source of valid) assert.doesNotThrow(() => validatePrimitiveContract('typescript', source, contract('typescript')), source)
  for (const source of [
    'function local(tools: any) { tools.nonexistent(); }\nexport function host() { tools.state(); }',
    'type tools = { local: true }; export function host() { tools.state(); }',
    'declare const tools: any; export function host() { tools.state(); }',
    'import type { tools } from "types"; export function host() { tools.state(); }',
  ]) assert.throws(() => validatePrimitiveContract('typescript', source, contract('typescript')), /tools\.state/)
})

test('Python host detection respects function, closure, comprehension, lambda, import and exception scopes', () => {
  const valid = [
    'def f(tools):\n    return tools.nonexistent()\n',
    'def f(tools):\n    def inner():\n        return tools.nonexistent()\n    return inner\n',
    'def f():\n    tools = local\n    return tools.nonexistent()\n',
    'def f():\n    return [tools.nonexistent() for tools in alternatives]\n',
    'def f():\n    return lambda tools: tools.nonexistent()\n',
    'import local as tools\ndef f():\n    return tools.nonexistent()\n',
    'def f():\n    try:\n        work()\n    except Exception as tools:\n        tools.nonexistent()\n',
    'def f(tools):\n    def inner():\n        nonlocal tools\n        return tools.nonexistent()\n    return inner\n',
    'text = "tools.state()"\n# tools.nonexistent()\ndef f():\n    return text\n',
  ]
  for (const source of valid) assert.doesNotThrow(() => validatePrimitiveContract('python', source, contract('python')), source)
  for (const source of [
    'def local(tools):\n    tools.nonexistent()\ndef host():\n    tools.state()\n',
    'def f(tools=tools.state()):\n    return tools\n',
    'def f():\n    [tools.nonexistent() for tools in alternatives]\n    tools.state()\n',
    'class Local:\n    tools = local\n    def f(self):\n        return tools.state()\n',
    'def outer(tools):\n    def inner():\n        global tools\n        return tools.state()\n    return inner\n',
  ]) assert.throws(() => validatePrimitiveContract('python', source, contract('python')), /tools\.state/)
})
