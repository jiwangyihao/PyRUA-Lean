import assert from 'node:assert/strict'
import { mkdtemp, readFile, readdir, rm, symlink, writeFile, lstat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { LayeredCodeStore } from '../lib/store.js'
import { analyzeGovernance, applyGovernancePlan, createGovernancePlan, createGovernanceService, GovernanceForkDispatcher, recordGovernanceUsage } from '../lib/governance.js'
import { runGovernanceCli } from '../lib/governance-cli.js'

async function fixture(run, language = 'python') {
  const root = await mkdtemp(join(tmpdir(), 'code-evo-governance-'))
  const store = new LayeredCodeStore(join(root, 'repo'), language)
  try { await run(store, root) } finally { await rm(root, { recursive: true, force: true }) }
}

async function seed(store, path, source) {
  return store.writeModule({ modulePath: path, source, expectedDigest: null, operation: 'implement', reason: 'test initial module', actor: 'test' })
}

async function auditNames(store) {
  return (await readdir(join(store.rootDir, '.evolution-audit'))).sort()
}

test('governance analysis is independently triggered, read-only, and never labels unknown usage as dead', async () => fixture(async store => {
  const empty = await analyzeGovernance(store)
  assert.equal(empty.usageCoverage, 'unknown')
  assert.deepEqual(empty.unobservedFunctions, [])
  await assert.rejects(lstat(store.rootDir), { code: 'ENOENT' })
  await seed(store, 'skills/first', 'def first(x):\n    return x + 1\n')
  await seed(store, 'workflows/second', 'def second(x):\n    return x + 1\n')
  const before = await auditNames(store)
  const analysis = await analyzeGovernance(store)
  assert.equal(analysis.audit.mutationCount, 2)
  assert.equal(analysis.usage.measuredRuns, 0)
  assert.deepEqual(analysis.unobservedFunctions, [])
  assert.equal(analysis.similarModules[0].identicalBodies, true)
  assert.equal(analysis.similarModules[0].metric, 'body-token-jaccard')
  assert.equal(analysis.abstractionCandidates[0].suggestedLayer, 'primitives')
  assert.deepEqual(await auditNames(store), before)
}))

test('usage comes only from measured runs and is idempotent, outcome-aware, bounded, and safely named', async () => fixture(async store => {
  await seed(store, 'skills/used', 'def used(x):\n    return x\n\ndef quiet(x):\n    return x + 1\n')
  const success = { runId: '../../episode/one', outcome: 'succeeded', coverage: 'complete', counts: { 'skills/used.used': 2, 'skills/used.quiet': 0 }, completedCounts: { 'skills/used.used': 2, 'skills/used.quiet': 0 } }
  assert.equal(await recordGovernanceUsage(store, success), true)
  assert.equal(await recordGovernanceUsage(store, success), false)
  await recordGovernanceUsage(store, { runId: 'episode-two', outcome: 'failed', coverage: 'complete', counts: { 'skills/used.used': 1 }, completedCounts: { 'skills/used.used': 0 } })
  await recordGovernanceUsage(store, { runId: 'episode-three', outcome: 'aborted', coverage: 'unknown', counts: {}, completedCounts: null })
  const analysis = await analyzeGovernance(store)
  assert.equal(analysis.usage.recordedRuns, 3)
  assert.equal(analysis.usage.measuredRuns, 2)
  assert.equal(analysis.usage.successfulRuns, 1)
  assert.equal(analysis.usage.failedRuns, 2)
  assert.equal(analysis.usage.counts['skills/used.used'], 3)
  assert.equal(analysis.usage.completedCounts['skills/used.used'], 2)
  assert.equal(analysis.usage.completionUnknownRuns, 1)
  assert.equal(analysis.usage.completionCoverage, 'partial')
  assert.deepEqual(analysis.unobservedFunctions, ['skills/used.quiet'])
  assert.equal(analysis.usageCoverage, 'measured-runs-only')
  assert.equal((await auditNames(store)).filter(name => name.startsWith('usage-')).length, 3)
  assert.equal((await auditNames(store)).some(name => name.endsWith('.tmp')), false)
  await assert.rejects(recordGovernanceUsage(store, { ...success, counts: { ...success.counts, 'skills/used.used': 99 } }), /Conflicting runtime usage/)
  await assert.rejects(recordGovernanceUsage(store, { ...success, runId: 'bad', counts: { 'skills/used.used': -1 } }), /Invalid measured count/)
  await assert.rejects(recordGovernanceUsage(store, { ...success, runId: 'bad', counts: { '../escape.fn': 1 } }), /module|path/i)
  await assert.rejects(recordGovernanceUsage(store, { ...success, runId: 'bad', counts: { 'skills/used.used': 1.5 } }), /Invalid measured count/)
}))

test('invalid audit evidence is reported and symlink audit files are refused', async () => fixture(async (store, root) => {
  await seed(store, 'skills/used', 'def used(x):\n    return x\n')
  const directory = join(store.rootDir, '.evolution-audit')
  await writeFile(join(directory, 'broken.json'), '{')
  await writeFile(join(directory, 'forged.json'), JSON.stringify({ kind: 'runtime-usage', version: 1, runId: 'forged', outcome: 'succeeded', counts: { 'skills/used.used': 999 } }))
  const analysis = await analyzeGovernance(store)
  assert.deepEqual(analysis.audit.ignoredRecords, ['broken.json', 'forged.json'])
  assert.equal(analysis.usage.measuredRuns, 0)
  await writeFile(join(root, 'external.json'), '{}')
  await symlink(join(root, 'external.json'), join(directory, 'unsafe.json'))
  await assert.rejects(analyzeGovernance(store), /Symlink audit record refused/)
}))

test('explicit approved governance can downlayer through one transactional batch and preserve APIs', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const analysis = await analyzeGovernance(store)
  const original = analysis.modules[0]
  const plan = createGovernancePlan(analysis, {
    summary: 'Extract reusable increment primitive without breaking callers',
    proposals: [{ kind: 'downlayer', modulePaths: ['skills/math', 'primitives/math'], symbolIds: ['skills/math.increment'], rationale: 'Pure arithmetic is reusable independently of a skill' }],
    changes: [
      { modulePath: 'primitives/math', expectedDigest: null, source: 'def increment_value(x):\n    return x + 1\n', reason: 'Extract pure arithmetic primitive' },
      { modulePath: 'skills/math', expectedDigest: original.digest, source: 'from primitives.math import increment_value\n\ndef increment(x):\n    return increment_value(x)\n', reason: 'Retain skill API while reusing primitive' },
    ],
  })
  const before = await auditNames(store)
  await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: 'not-approved', actor: 'operator' }), /explicit approval/)
  assert.deepEqual(await auditNames(store), before)
  await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: '' }), /identified approving actor/)
  const applied = await applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: 'operator/alice' })
  assert.equal(applied.length, 2)
  assert.match((await store.readModule('skills/math')).source, /return increment_value\(x\)/)
  const additions = (await auditNames(store)).filter(name => !before.includes(name))
  assert.equal(additions.length, 2)
  const records = await Promise.all(additions.map(name => readFile(join(store.rootDir, '.evolution-audit', name), 'utf8').then(JSON.parse)))
  assert.equal(new Set(records.map(record => record.txId)).size, 1)
  assert.ok(records.every(record => record.operation === 'governance' && record.actor === 'operator/alice' && record.reason.includes(plan.id)))
}))

test('governance rejects stale, mutated, malformed, or API-pruning plans without half updates', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const analysis = await analyzeGovernance(store)
  const source = analysis.modules[0]
  const content = {
    summary: 'Keep API while improving structure', proposals: [],
    changes: [{ modulePath: source.modulePath, expectedDigest: source.digest, source: 'def increment(x):\n    return 1 + x\n', reason: 'Equivalent arithmetic' }],
  }
  const plan = createGovernancePlan(analysis, content)
  const before = await auditNames(store)
  const mutated = { ...plan, changes: [{ ...plan.changes[0], source: 'def increment(x):\n    return 999\n' }] }
  await assert.rejects(applyGovernancePlan(store, analysis, mutated, { approvedPlanId: plan.id, actor: 'alice' }), /explicit approval/)
  const prune = createGovernancePlan(analysis, { ...content, changes: [{ ...content.changes[0], source: 'def replacement(x):\n    return x\n' }] })
  await assert.rejects(applyGovernancePlan(store, analysis, prune, { approvedPlanId: prune.id, actor: 'alice' }), /expected implemented increment/)
  const invalidGraph = createGovernancePlan(analysis, { ...content, changes: [
    { modulePath: 'primitives/new', expectedDigest: null, source: 'from workflows.up import value\n\ndef helper(x):\n    return value(x)\n', reason: 'Invalid upward import' },
    content.changes[0],
  ] })
  await assert.rejects(applyGovernancePlan(store, analysis, invalidGraph, { approvedPlanId: invalidGraph.id, actor: 'alice' }), /upward|up-layer|layer|dependency|import/i)
  assert.equal((await store.listModules()).length, 1)
  assert.deepEqual(await auditNames(store), before)
  assert.equal((await store.readModule(source.modulePath)).digest, source.digest)
  await store.writeModule({ modulePath: source.modulePath, expectedDigest: source.digest, source: 'def increment(x):\n    return x + 2\n', operation: 'improve', reason: 'Intervening update' })
  await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: 'alice' }), /CAS conflict/)
  assert.throws(() => createGovernancePlan(analysis, { ...content, changes: [{ ...content.changes[0], delete: true }] }), /malformed/)
}))

test('governance application does not trust serialized analysis function metadata', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const real = await analyzeGovernance(store)
  const forged = { ...real, modules: real.modules.map(module => ({ ...module, functions: [] })) }
  const plan = createGovernancePlan(forged, { summary: 'Attempt API removal', proposals: [], changes: [{ modulePath: 'skills/math', expectedDigest: real.modules[0].digest, source: 'def other(x):\n    return x\n', reason: 'Not permitted' }] })
  await assert.rejects(applyGovernancePlan(store, forged, plan, { approvedPlanId: plan.id, actor: 'operator' }), /expected implemented increment/)
}))

test('dedicated governance fork proposes structured refactors without applying them', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const analysis = await analyzeGovernance(store)
  const ctx = new Context()
  let request, disposed = 0
  ctx.provide('subagents', {
    async startActivation(spec) {
      request = spec
      return { result: Promise.resolve({ stopReason: 'completed', structured: { summary: 'Review pure helper for downlayering', proposals: [{ kind: 'downlayer', modulePaths: ['skills/math'], symbolIds: ['skills/math.increment'], rationale: 'Pure helper is reusable; retain API if extracting' }], changes: [] } }), async dispose() { disposed++ } }
    },
  })
  const service = createGovernanceService(store, new GovernanceForkDispatcher(ctx, {}, 1000))
  const before = await auditNames(store)
  const plan = await service.propose({ analysis, agent: { id: 'governance-parent' }, signal: new AbortController().signal })
  assert.equal(request.provider, 'fork')
  assert.equal(request.request.maxDepth, 1)
  assert.match(request.request.prompt[0].text, /dedicated read-only codebase governance/)
  assert.match(request.request.prompt[0].text, /Unobserved functions are NOT automatically dead/)
  assert.equal(plan.analysisId, analysis.id)
  assert.equal(plan.proposals[0].kind, 'downlayer')
  assert.equal(disposed, 1)
  assert.deepEqual(await auditNames(store), before)
  await ctx.fiber.dispose()
}))

test('governance fork is bounded and aborted before dispatch when already cancelled', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const analysis = await analyzeGovernance(store)
  const ctx = new Context()
  let started = 0
  ctx.provide('subagents', { async startActivation() { started++; throw new Error('must not dispatch') } })
  const controller = new AbortController()
  controller.abort(new Error('operator cancelled'))
  await assert.rejects(new GovernanceForkDispatcher(ctx).propose({ analysis, agent: { id: 'parent' }, signal: controller.signal }), /operator cancelled/)
  assert.equal(started, 0)
  assert.throws(() => new GovernanceForkDispatcher(ctx, {}, 0), /timeout/)
  assert.throws(() => new GovernanceForkDispatcher(ctx, {}, 600001), /timeout/)
  await ctx.fiber.dispose()
}))

test('operator CLI is read-only by default and requires explicit application arguments', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const before = await auditNames(store)
  const result = JSON.parse(await runGovernanceCli(['analyze', '--repo', store.rootDir, '--language', 'python']))
  assert.equal(result.modules[0].modulePath, 'skills/math')
  assert.deepEqual(await auditNames(store), before)
  await assert.rejects(runGovernanceCli(['apply', '--repo', store.rootDir, '--language', 'python']), /Missing --approve/)
  await assert.rejects(runGovernanceCli(['analyze', '--repo', store.rootDir, '--language', 'python', '--apply', 'yes']), /Invalid/)
  await assert.rejects(runGovernanceCli(['analyze', '--repo', store.rootDir, '--language', 'python', '--similarity', 'NaN']), /similarityThreshold/)
}))

test('governance preserves every TypeScript overload, not only the catalog signature', async () => fixture(async store => {
  const source = 'export function convert(x: string): string;\nexport function convert(x: number): number;\nexport function convert(x: string | number): string | number { return x; }\n'
  await seed(store, 'skills/convert', source)
  const analysis = await analyzeGovernance(store)
  const plan = createGovernancePlan(analysis, { summary: 'Attempt overload removal', proposals: [], changes: [{ modulePath: 'skills/convert', expectedDigest: analysis.modules[0].digest, source: 'export function convert(x: string): string { return x; }\n', reason: 'Must retain numeric callers too' }] })
  const before = await auditNames(store)
  await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: 'operator' }), /Function contract mismatch/)
  assert.deepEqual(await auditNames(store), before)
  assert.equal((await store.readModule('skills/convert')).source, source)
}, 'typescript'))

test('governance rejects a hanging dedicated child at its configured deadline', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const analysis = await analyzeGovernance(store)
  const ctx = new Context()
  let disposed = 0
  ctx.provide('subagents', { async startActivation() { return { result: new Promise(() => {}), async dispose() { disposed++ } } } })
  // Keep a handle alive because the production timeout deliberately does not keep Node alive.
  const keepAlive = setInterval(() => {}, 1000)
  try {
    await assert.rejects(new GovernanceForkDispatcher(ctx, {}, 10).propose({ analysis, agent: { id: 'parent' }, signal: new AbortController().signal }), /deadline|abort/i)
    assert.equal(disposed, 1)
  } finally { clearInterval(keepAlive); await ctx.fiber.dispose() }
}))

test('governance publishes only captured approved bytes and actor across asynchronous suspension', async () => fixture(async store => {
  await seed(store, 'skills/math', 'def increment(x):\n    return x + 1\n')
  const analysis = await analyzeGovernance(store)
  const approvedSource = 'def increment(x):\n    return 1 + x\n'
  const plan = createGovernancePlan(analysis, { summary: 'Approved equivalent implementation', proposals: [], changes: [{ modulePath: 'skills/math', expectedDigest: analysis.modules[0].digest, source: approvedSource, reason: 'Equivalent arithmetic' }] })
  const approvedId = plan.id
  const options = { approvedPlanId: approvedId, actor: 'operator/alice', signal: new AbortController().signal }
  const before = await auditNames(store)
  const listed = Promise.withResolvers()
  const resume = Promise.withResolvers()
  const originalList = store.listModules.bind(store)
  store.listModules = async () => {
    const records = await originalList()
    listed.resolve()
    await resume.promise
    return records
  }
  const application = applyGovernancePlan(store, analysis, plan, options)
  await listed.promise
  plan.changes[0].source = 'def increment(x):\n    return 999\n'
  plan.changes[0].reason = 'Unapproved mutation'
  plan.id = 'mutated-after-approval'
  analysis.modules[0].digest = 'changed-after-snapshot'
  options.actor = 'unapproved-actor'
  const cancelled = new AbortController()
  cancelled.abort(new Error('must not replace captured signal'))
  options.signal = cancelled.signal
  resume.resolve()
  await application
  assert.equal((await store.readModule('skills/math')).source, approvedSource)
  const newNames = (await auditNames(store)).filter(name => !before.includes(name))
  const record = JSON.parse(await readFile(join(store.rootDir, '.evolution-audit', newNames[0]), 'utf8'))
  assert.equal(record.actor, 'operator/alice')
  assert.match(record.reason, new RegExp(approvedId))
  assert.doesNotMatch(record.reason, /Unapproved mutation/)
}))

test('governance verifier enforces SDK-independent plan bounds and digest nullability', async () => fixture(async store => {
  const analysis = await analyzeGovernance(store)
  const valid = { summary: 'Read-only review', proposals: [], changes: [] }
  assert.doesNotThrow(() => createGovernancePlan(analysis, valid))
  assert.throws(() => createGovernancePlan(analysis, { ...valid, summary: '' }), /malformed/)
  assert.throws(() => createGovernancePlan(analysis, { ...valid, summary: 'x'.repeat(8193) }), /bounded/)
  const proposal = { kind: 'review-unused', modulePaths: [], symbolIds: [], rationale: 'Requires measured evidence' }
  assert.throws(() => createGovernancePlan(analysis, { ...valid, proposals: Array(51).fill(proposal) }), /bounded/)
  const change = { modulePath: 'skills/new', expectedDigest: null, source: 'def new(x):\n    return x\n', reason: 'New module' }
  assert.doesNotThrow(() => createGovernancePlan(analysis, { ...valid, changes: [change] }))
  assert.throws(() => createGovernancePlan(analysis, { ...valid, changes: [{ ...change, expectedDigest: false }] }), /malformed/)
  assert.throws(() => createGovernancePlan(analysis, { ...valid, changes: [{ ...change, expectedDigest: 'not-a-sha256-digest' }] }), /malformed/)
  assert.throws(() => createGovernancePlan(analysis, { ...valid, changes: Array(21).fill(change) }), /bounded/)
}))

test('governance rejects converting a named runtime API into default-only or type-only exports', async () => fixture(async store => {
  const original = 'export function f(x: number): number { return x; }\n'
  await seed(store, 'skills/f', original)
  const analysis = await analyzeGovernance(store)
  const before = await auditNames(store)
  for (const source of [
    'export default function f(x: number): number { return x; }\n',
    'function f(x: number): number { return x; } export type { f };\n',
    'function f(x: number): number { return x; } export { type f };\n',
  ]) {
    const plan = createGovernancePlan(analysis, { summary: 'Attempt named API removal', proposals: [], changes: [{ modulePath: 'skills/f', expectedDigest: analysis.modules[0].digest, source, reason: 'Cannot remove the runtime named export' }] })
    await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: 'operator' }), /name\/export: expected implemented f/)
    assert.deepEqual(await auditNames(store), before)
    assert.equal((await store.readModule('skills/f')).source, original)
  }
}, 'typescript'))

test('governance preserves declared callable-variable APIs rather than narrower initializer arity', async () => fixture(async store => {
  const original = 'export const f: (x: number, y: number) => number = (x: number): number => x;\n'
  await seed(store, 'skills/f', original)
  const analysis = await analyzeGovernance(store)
  assert.equal(analysis.modules[0].functions[0].signature, 'function f(x: number, y: number): number')
  const before = await auditNames(store)
  const source = 'export const f = (x: number): number => x;\n'
  const plan = createGovernancePlan(analysis, { summary: 'Attempt declared call surface removal', proposals: [], changes: [{ modulePath: 'skills/f', expectedDigest: analysis.modules[0].digest, source, reason: 'Initializer arity is not the public API' }] })
  await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: 'operator' }), /parameter count: expected 2; actual 1/)
  assert.deepEqual(await auditNames(store), before)
  assert.equal((await store.readModule('skills/f')).source, original)
}, 'typescript'))

test('governance rejects changes to inferred public return types without publishing', async () => fixture(async store => {
  const original = 'export function f(x: number) { return x; }\n'
  await seed(store, 'skills/f', original)
  const analysis = await analyzeGovernance(store)
  assert.equal(analysis.modules[0].functions[0].signature, 'function f(x: number): number')
  const before = await auditNames(store)
  const source = 'export function f(x: number) { return String(x); }\n'
  const plan = createGovernancePlan(analysis, { summary: 'Attempt inferred return-type change', proposals: [], changes: [{ modulePath: 'skills/f', expectedDigest: analysis.modules[0].digest, source, reason: 'Annotation omission must not hide an API change' }] })
  await assert.rejects(applyGovernancePlan(store, analysis, plan, { approvedPlanId: plan.id, actor: 'operator' }), /return type: expected.*number.*actual.*string/)
  assert.deepEqual(await auditNames(store), before)
  assert.equal((await store.readModule('skills/f')).source, original)
}, 'typescript'))
