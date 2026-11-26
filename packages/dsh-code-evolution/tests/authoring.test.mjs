import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { SystemPrompt, renderPrompt } from '@deepseek-ai/dsh-system-prompt'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { ToolsService } from '@deepseek-ai/dsh-tools'
import { createCodeEvolutionService, formatCatalogSummary } from '../lib/index.js'
import { LayeredCodeStore } from '../lib/store.js'
import { parseDeclarativeCodeBlock } from '../lib/parser.js'
import { parseFunctionSignature } from '../lib/contract.js'
import { StreamingDeclarationParser } from '../lib/stream-parser.js'
import { validateModuleSyntax } from '../lib/indexer.js'
import { unfinishedTurnContext } from '../lib/fork-context.js'

async function setup(t, language, config = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'evolution-authoring-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const ctx = new Context()
  const promptPlugin = await ctx.plugin(SystemPrompt, { includeHarnessIdentity: false })
  const toolsPlugin = await ctx.plugin(ToolsService)
  t.after(async () => { await toolsPlugin.dispose(); await promptPlugin.dispose() })
  ctx.provide('ptcRuntime', {
    language, programFormat: language === 'typescript' ? 'function-body' : 'script', retainsState: false, isolation: 'test',
    resolve: request => request, async release() {},
    async run() { throw new Error('Prompt/schema tests must not execute a PTC program') },
  })
  const service = createCodeEvolutionService(ctx, { repoDir: join(dir, 'repo'), language, ...config })
  for (const definition of service.repositoryTools()) ctx.tools.register(definition)
  const baseline = new PtcExecutor(ctx, { maxParallelSubCalls: 1 }, () => 1)
  const wrapped = service.wrapExecutor(new PtcExecutor(service.executionScope(ctx), { maxParallelSubCalls: 1 }, () => 1), ctx)
  ctx.tools.setExecutor(wrapped)
  const detach = service.attachScope(ctx)
  t.after(detach)
  return { ctx, service, baseline, wrapped, detach, store: new LayeredCodeStore(service.repoDir, language) }
}

for (const language of ['python', 'typescript']) {
  test(`${language}: authoring examples are valid inline declarations/improvements and leave the exact SDK schema unchanged`, async t => {
    const { ctx, baseline, wrapped } = await setup(t, language)
    const definitions = ctx.tools.definitions()
    const before = baseline.describe(definitions)
    assert.deepEqual(wrapped.describe(definitions), before)
    const assembly = await ctx.systemPrompt.assemble()
    assert.deepEqual(assembly.tools, before.schemas)
    const root = assembly.tools.find(tool => tool.name === 'run_code')
    assert.ok(root)
    assert.ok(!Object.hasOwn(root.parameters.properties, 'declare'))
    assert.ok(!Object.hasOwn(root.parameters.properties, 'improve'))
    assert.doesNotMatch(JSON.stringify(root.parameters), /"oneOf"/)
    const guidance = assembly.sections.find(section => section.name === 'code-evolution:authoring')
    assert.equal(guidance.interpolate, false)
    assert.match(guidance.text, /two or more reusable subprocedures/)
    assert.match(guidance.text, /1–3.*docstring\/JSDoc/)
    assert.match(guidance.text, /Reuse a semantically matching function/)
    assert.ok(guidance.text.includes(`${language === 'python' ? '#' : '//'} @depends primitives/base.base`))
    assert.match(guidance.text, /Prose mentions, including negative guidance, do not declare dependencies/)
    assert.match(guidance.text, /@module.*does not save a handwritten function body/)
    assert.match(guidance.text, /bare function name without redeclaring or copying/)
    assert.match(guidance.text, language === 'python'
      ? /only its docstring and \.\.\. \(or pass\), not an implementation body/
      : /Dynamic import\(\) does not load repository helpers/)
    const examples = [...guidance.text.matchAll(/```(python|typescript)\n([\s\S]*?)\n```/g)]
    assert.equal(examples.length, 3)
    for (const [index, [, exampleLanguage, code]] of examples.entries()) {
      assert.equal(exampleLanguage, language)
      validateModuleSyntax(language, code, `example.${language === 'python' ? 'py' : 'ts'}`)
      const expected = parseDeclarativeCodeBlock(language, code, {}, { strictImproveContract: true })
      assert.equal(expected.declarations.length, index === 0 ? 1 : 0)
      assert.equal(expected.improvements.length, index === 2 ? 1 : 0)
      if (index === 0) {
        assert.equal(expected.declarations[0].isAsync, true)
        assert.match(expected.declarations[0].spec, /World-frame.*meters/)
        assert.match(expected.declarations[0].spec, /Reject non-finite/)
        assert.ok(expected.declarations[0].spec.split('\n').length <= 3)
        assert.match(expected.compositionCode, /await offset/)
      } else if (index === 1) {
        assert.equal(expected.compositionCode, code)
        assert.doesNotMatch(code, /@module|@improve|\bimport\b|\btools\./)
        assert.match(code, language === 'python' ? /await offset_height\(0\.20, 0\.03\)/ : /await offsetHeight\(0\.20, 0\.03\)/)
      } else {
        assert.deepEqual(expected.improvements[0].direction, ['parameterize'])
        assert.match(expected.improvements[0].targetSignature, /clearance/)
        assert.match(expected.improvements[0].guidance, /Default clearance/)
        assert.equal(parseFunctionSignature(language, expected.improvements[0].targetSignature).isAsync, true)
      }
      const declarations = [], improvements = []
      const parser = new StreamingDeclarationParser(language, {
        declarations: items => declarations.push(...items), improvements: items => improvements.push(...items),
      }, true)
      for (const character of code) parser.push(character)
      parser.finish()
      assert.deepEqual(declarations, expected.declarations)
      assert.deepEqual(improvements, expected.improvements)
    }
    assert.deepEqual(wrapped.describe(definitions), before)
    assert.deepEqual(ctx.tools.definitions(), definitions)
  })

  for (const streaming of [false, true]) test(`${language}, streaming=${streaming}: every main prompt assembly sees fresh bounded repository contents without surface drift`, async t => {
    const K = 512
    const { ctx, service, baseline, wrapped, store, detach } = await setup(t, language, { streaming, maxCatalogPromptChars: K })
    const definitions = ctx.tools.definitions()
    const baselineSchema = baseline.describe(definitions)
    const empty = await ctx.systemPrompt.assemble()
    assert.match(renderPrompt(empty), /Repository is empty.*Declare reusable helpers/)
    assert.deepEqual(empty.tools, baselineSchema.schemas)
    const source = language === 'python'
      ? 'async def probe(value: float) -> float:\n    """Version one {{kept_literal}} in meters."""\n    return value\n'
      : '/** Version one {{kept_literal}} in meters. */\nexport async function probe(value: number): Promise<number> { return value; }\n'
    const first = await store.writeModule({ modulePath: 'skills/probe', source, expectedDigest: null, operation: 'implement', reason: 'public catalog fixture' })
    const populated = await ctx.systemPrompt.assemble()
    const catalog = populated.sections.find(section => section.name === 'code-evolution:catalog')
    assert.ok(catalog.text.length <= K)
    assert.match(renderPrompt(populated), /skills\/probe\.probe/)
    assert.match(renderPrompt(populated), /Version one \{\{kept_literal\}\}/)
    assert.doesNotMatch(renderPrompt(populated), /Repository is empty/)
    assert.equal(await service.formatCatalogSummary(), catalog.text)
    const updatedSource = language === 'python'
      ? 'async def probe(value: float, tolerance: float = 0.02) -> float:\n    """Version two {{kept_literal}} in meters."""\n    return value + tolerance\n'
      : '/** Version two {{kept_literal}} in meters. */\nexport async function probe(value: number, tolerance = 0.02): Promise<number> { return value + tolerance; }\n'
    await store.writeModule({ modulePath: 'skills/probe', source: updatedSource, expectedDigest: first.record.digest, operation: 'improve', reason: 'public catalog update' })
    const refreshed = await ctx.systemPrompt.assemble()
    assert.match(renderPrompt(refreshed), /Version two \{\{kept_literal\}\}/)
    assert.match(renderPrompt(refreshed), /tolerance/)
    assert.doesNotMatch(renderPrompt(refreshed), /Version one/)
    assert.equal(refreshed.sections.filter(section => section.name === 'code-evolution:catalog').length, 1)
    assert.ok(refreshed.sections.find(section => section.name === 'code-evolution:catalog').text.length <= K)
    assert.deepEqual(refreshed.tools, baselineSchema.schemas)
    assert.deepEqual(wrapped.describe(definitions), baselineSchema)
    const afterDefinitions = ctx.tools.definitions()
    assert.equal(afterDefinitions.length, definitions.length)
    for (const [index, definition] of definitions.entries()) assert.equal(afterDefinitions[index], definition)
    detach()
    const detached = await ctx.systemPrompt.assemble()
    assert.ok(!detached.sections.some(section => section.name === 'code-evolution:catalog'))
    assert.deepEqual(detached.tools, baselineSchema.schemas)
  })
}

test('catalog bounds include headers, empty hints, purposes and truncation markers, including zero and tiny K', async t => {
  const layers = ['primitives', 'skills', 'workflows']
  const module = { layer: 'skills', functions: Array.from({ length: 80 }, (_, index) => ({
    id: `skills/long.function_${index}`, signature: `async def function_${index}(value: float) -> float`, doc: 'Purpose in meters.\nNot part of the first-line purpose.'.repeat(100),
  })) }
  for (const K of [0, 1, 32, 128, 512, 4000]) {
    assert.ok(formatCatalogSummary([], layers, K).length <= K)
    assert.ok(formatCatalogSummary([module], layers, K).length <= K)
  }
  assert.match(formatCatalogSummary([module], layers, 512), /Catalog truncated/)
  assert.doesNotMatch(formatCatalogSummary([module], layers, 512), /Not part of/)
  assert.equal(formatCatalogSummary([module], layers, 0), '')
  assert.match(formatCatalogSummary([], layers), /primitives -> skills -> workflows/)
  assert.ok(formatCatalogSummary([module], layers).length > 4000, 'two-argument callers retain the complete catalog')
  const { ctx, service } = await setup(t, 'python', { maxCatalogPromptChars: 0 })
  assert.match(await service.formatCatalogSummary(), /Repository is empty/, 'disabling prompt injection does not disable repository inspection')
  assert.ok(!(await ctx.systemPrompt.assemble()).sections.some(section => section.name === 'code-evolution:catalog'))
  for (const value of [-1, 0.5, NaN, Infinity]) {
    assert.throws(() => formatCatalogSummary([], layers, value), /non-negative integer/)
    for (const key of ['maxCatalogPromptChars', 'maxPublicIntentChars']) {
      assert.throws(() => createCodeEvolutionService(new Context(), { [key]: value }), /non-negative integer/)
    }
  }
})

test('unfinished-turn fork context never reads private blocks or assistant stream payloads', () => {
  let privateReads = 0
  const privateBlock = { type: 'reasoning', get text() { privateReads++; throw new Error('private payload accessed') } }
  const event = {
    type: 'assistant/message',
    msg: { role: 'assistant', content: [privateBlock, { type: 'text', text: 'Visible public intent only.' }] },
    get stream() { privateReads++; throw new Error('private stream accessed') },
  }
  const session = { snapshotEvents: () => [event], deriveEventMessage: value => value.msg }
  assert.deepEqual(unfinishedTurnContext(session).map(block => block.type), ['text'])
  assert.match(unfinishedTurnContext(session)[0].text, /Visible public intent only/)
  assert.equal(privateReads, 0)
})

test('TypeScript catalog surfaces compact referenced option/return contracts and direct-call guidance without bloating', async t => {
  const { ctx, service, store } = await setup(t, 'typescript', { maxCatalogPromptChars: 4000 })
  const source = [
    'export interface GraspOptions { closeSteps?: number; openSteps?: number; }',
    'export interface GraspResult { ok: boolean; stage: string; opening: number | null; }',
    '/** Open, approach rim, descend, close, and lift. */',
    'export async function graspRim(rimXYZ: number[], clearanceM: number): Promise<any> {',
    '  return graspRimWithOptions(rimXYZ, clearanceM);',
    '}',
    '/** Configurable variant of graspRim. */',
    'export async function graspRimWithOptions(rimXYZ: number[], clearanceM: number, options: GraspOptions = {}): Promise<GraspResult> {',
    '  return { ok: true, stage: "lift", opening: 0.04 };',
    '}',
  ].join('\n')
  await store.writeModule({ modulePath: 'skills/rim_grasp', source, expectedDigest: null, operation: 'implement', reason: 'catalog contract fixture' })
  const catalog = await service.formatCatalogSummary()
  assert.match(catalog, /skills\/rim_grasp\.graspRim:.*\[returns \{ ok: boolean; stage: string; opening: number \| null \}\]/)
  assert.match(catalog, /skills\/rim_grasp\.graspRimWithOptions:.*GraspOptions=\{ closeSteps\?: number; openSteps\?: number \}/)
  assert.match(catalog, /GraspResult=\{ ok: boolean; stage: string; opening: number \| null \}/)
  const assembled = await ctx.systemPrompt.assemble()
  const guidance = assembled.sections.find(section => section.name === 'code-evolution:authoring')
  assert.match(guidance.text, /do NOT call code_repo_read just to inspect/)
})

test('code-evolution executor strips explicit null optional run_code control args without affecting valid or invalid non-null values', async t => {
  const { service } = await setup(t, 'typescript')
  const seen = []
  const wrapped = service.wrapExecutor({
    describe: tools => ({ schemas: tools, sections: [] }),
    async execute(input) {
      seen.push(input.calls.map(c => JSON.parse(c.arguments)))
      return { results: [], concluded: false, additionalContexts: [] }
    },
  }, new Context())
  await wrapped.execute({
    agent: { id: 'a1' },
    signal: new AbortController().signal,
    calls: [{
      type: 'tool-call', id: 'c1', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 1', description: 'test', timeoutMs: null, sandbox_permissions: null, justification: null }),
    }, {
      type: 'tool-call', id: 'c2', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 2', description: 'test2', timeoutMs: 5000, sandbox_permissions: 'workspace-write', justification: 'ok' }),
    }],
  })
  assert.deepEqual(seen[0][0], { code: 'return 1', description: 'test' })
  assert.deepEqual(seen[0][1], { code: 'return 2', description: 'test2', timeoutMs: 5000, sandbox_permissions: 'workspace-write', justification: 'ok' })
})
