import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { ToolCallId } from '@deepseek-ai/dsh-llm'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import { SystemPrompt, renderPrompt } from '@deepseek-ai/dsh-system-prompt'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { ToolsService } from '@deepseek-ai/dsh-tools'
import { createCodeEvolutionService, formatCatalogSummary, SUBMIT_MODULE_CODE_TOOL, SUBMIT_MODULE_CODE_TOOL_SCHEMA } from '../lib/index.js'
import { LayeredCodeStore } from '../lib/store.js'
import { parseDeclarativeCodeBlock } from '../lib/parser.js'
import { parseFunctionSignature } from '../lib/contract.js'
import { StreamingDeclarationParser } from '../lib/stream-parser.js'
import { validateModuleSyntax } from '../lib/indexer.js'
import { unfinishedTurnContext } from '../lib/fork-context.js'
import { buildImplementPrompt, buildImprovePrompt } from '../lib/subagent.js'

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
    const expectedWrapped = {
      schemas: [...before.schemas, SUBMIT_MODULE_CODE_TOOL_SCHEMA],
      ...(before.knownNames !== undefined ? { knownNames: [...before.knownNames, SUBMIT_MODULE_CODE_TOOL] } : {}),
    }
    assert.deepEqual(wrapped.describe(definitions), expectedWrapped)
    const assembly = await ctx.systemPrompt.assemble()
    assert.deepEqual(assembly.tools, expectedWrapped.schemas)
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
    assert.deepEqual(wrapped.describe(definitions), expectedWrapped)
    assert.deepEqual(ctx.tools.definitions(), definitions)
  })

  for (const streaming of [false, true]) test(`${language}, streaming=${streaming}: system prompt catalog stays byte-immutable mid-episode while live repository and tail developer updates stay fresh`, async t => {
    const K = 512
    const { ctx, service, baseline, wrapped, store, detach } = await setup(t, language, { streaming, maxCatalogPromptChars: K })
    const definitions = ctx.tools.definitions()
    const baselineSchema = baseline.describe(definitions)
    const expectedWrapped = {
      schemas: [...baselineSchema.schemas, SUBMIT_MODULE_CODE_TOOL_SCHEMA],
      ...(baselineSchema.knownNames !== undefined ? { knownNames: [...baselineSchema.knownNames, SUBMIT_MODULE_CODE_TOOL] } : {}),
    }
    const empty = await ctx.systemPrompt.assemble()
    const initialRendered = renderPrompt(empty)
    assert.match(initialRendered, /Repository is empty.*Declare reusable helpers/)
    assert.deepEqual(empty.tools, expectedWrapped.schemas)
    const source = language === 'python'
      ? 'async def probe(value: float) -> float:\n    """Version one {{kept_literal}} in meters."""\n    return value\n'
      : '/** Version one {{kept_literal}} in meters. */\nexport async function probe(value: number): Promise<number> { return value; }\n'
    const first = await store.writeModule({ modulePath: 'skills/probe', source, expectedDigest: null, operation: 'implement', reason: 'public catalog fixture' })
    // Same attached episode scope MUST keep the system prompt byte-identical so KV-cache never invalidates mid-episode.
    const sameEpisodeAfterWrite = await ctx.systemPrompt.assemble()
    assert.equal(renderPrompt(sameEpisodeAfterWrite), initialRendered)
    assert.match(await service.formatCatalogSummary(), /skills\/probe\.probe/)
    assert.match(await service.formatCatalogSummary(), /Version one \{\{kept_literal\}\}/)
    // A fresh episode scope (warm start) snapshots the persisted repository once at episode start.
    detach()
    const detachWarm = service.attachScope(ctx)
    t.after(detachWarm)
    const populated = await ctx.systemPrompt.assemble()
    const warmRendered = renderPrompt(populated)
    const catalog = populated.sections.find(section => section.name === 'code-evolution:catalog')
    assert.ok(catalog.text.length <= K)
    assert.match(warmRendered, /skills\/probe\.probe/)
    assert.match(warmRendered, /Version one \{\{kept_literal\}\}/)
    assert.doesNotMatch(warmRendered, /Repository is empty/)
    assert.equal(await service.formatCatalogSummary(), catalog.text)
    const updatedSource = language === 'python'
      ? 'async def probe(value: float, tolerance: float = 0.02) -> float:\n    """Version two {{kept_literal}} in meters."""\n    return value + tolerance\n'
      : '/** Version two {{kept_literal}} in meters. */\nexport async function probe(value: number, tolerance = 0.02): Promise<number> { return value + tolerance; }\n'
    await store.writeModule({ modulePath: 'skills/probe', source: updatedSource, expectedDigest: first.record.digest, operation: 'improve', reason: 'public catalog update' })
    const sameWarmAfterImprove = await ctx.systemPrompt.assemble()
    assert.equal(renderPrompt(sameWarmAfterImprove), warmRendered)
    assert.match(await service.formatCatalogSummary(), /Version two \{\{kept_literal\}\}/)
    assert.match(await service.formatCatalogSummary(), /tolerance/)
    assert.equal(sameWarmAfterImprove.sections.filter(section => section.name === 'code-evolution:catalog').length, 1)
    assert.ok(sameWarmAfterImprove.sections.find(section => section.name === 'code-evolution:catalog').text.length <= K)
    assert.deepEqual(sameWarmAfterImprove.tools, expectedWrapped.schemas)
    assert.deepEqual(wrapped.describe(definitions), expectedWrapped)
    const afterDefinitions = ctx.tools.definitions()
    assert.equal(afterDefinitions.length, definitions.length)
    for (const [index, definition] of definitions.entries()) assert.equal(afterDefinitions[index], definition)
    detachWarm()
    const detached = await ctx.systemPrompt.assemble()
    assert.ok(!detached.sections.some(section => section.name === 'code-evolution:catalog'))
    assert.deepEqual(detached.tools, expectedWrapped.schemas)
  })

  test(`${language}: compiling a new skill appends a bounded tail developer/message after tool/result without mutating system prompt`, async t => {
    const dir = await mkdtemp(join(tmpdir(), 'evolution-dev-delta-'))
    t.after(() => rm(dir, { recursive: true, force: true }))
    const workspaceDir = join(dir, 'workspace')
    const ctx = new Context()
    const promptPlugin = await ctx.plugin(SystemPrompt, { includeHarnessIdentity: false })
    const toolsPlugin = await ctx.plugin(ToolsService)
    t.after(async () => { await toolsPlugin.dispose(); await promptPlugin.dispose() })
    ctx.provide('workingDirectory', { async ensure() { return workspaceDir } })
    ctx.provide('ptcRuntime', {
      language, programFormat: language === 'typescript' ? 'function-body' : 'script', retainsState: false, isolation: 'test',
      resolve: request => ({ ...request, timeoutMs: 10_000, sandboxPolicy: { mode: 'read-only', workspaceRoot: workspaceDir } }), async release() {},
      async run() { return { logs: ['ok'], value: 42 } },
    })
    const service = createCodeEvolutionService(ctx, { repoDir: join(dir, 'private-repo'), language, streaming: false, maxCatalogPromptChars: 1024 })
    service.setDispatcher({
      name: 'mock-delta-dispatcher',
      async implement() {
        return {
          summary: 'Implemented bump helper.',
          source: language === 'python'
            ? 'async def bump(value: float, delta: float = 0.1) -> float:\n    """Add delta to value."""\n    return value + delta\n'
            : '/** Add delta to value. */\nexport async function bump(value: number, delta?: number): Promise<number> { return value + (delta ?? 0.1); }\n',
        }
      },
      async improve() { throw new Error('unexpected improve') },
    })
    const wrapped = service.wrapExecutor(new PtcExecutor(service.executionScope(ctx), { maxParallelSubCalls: 1 }, () => 1), ctx)
    ctx.tools.setExecutor(wrapped)
    const detach = service.attachScope(ctx)
    t.after(detach)

    const beforePrompt = renderPrompt(await ctx.systemPrompt.assemble())
    const session = Session.create(SessionId(`dev-delta-${language}`))
    const agent = { id: `agent-${language}`, session, ctx, options: {} }
    const code = language === 'python'
      ? '# @module skills/bump\nasync def bump(value: float, delta: float = 0.1) -> float:\n    """Add delta to value."""\n    ...\n# === COMPOSITION ===\nawait bump(1.0)\n'
      : '// @module skills/bump\n/** Add delta to value. */\ndeclare async function bump(value: number, delta?: number): Promise<number>;\n// === COMPOSITION ===\nawait bump(1.0);\n'
    const execResult = await wrapped.execute({
      agent,
      log: { turn: 2, step: 3 },
      signal: new AbortController().signal,
      calls: [{ type: 'tool-call', id: ToolCallId('call_delta_1'), name: 'run_code', arguments: JSON.stringify({ code, description: 'compile bump' }) }],
    })
    assert.equal(execResult.results[0].result.isError, false, JSON.stringify(execResult.results[0].result))

    const afterPrompt = renderPrompt(await ctx.systemPrompt.assemble())
    assert.equal(afterPrompt, beforePrompt, 'system prompt must remain byte-identical after compiling a new skill')

    const events = session.snapshotEvents()
    const toolResultIdx = events.findIndex(event => event.type === 'tool/result')
    const devIdx = events.findIndex(event => event.type === 'developer/message')
    assert.ok(toolResultIdx >= 0, 'expected tool/result event')
    assert.ok(devIdx > toolResultIdx, 'developer/message catalog delta must be appended strictly after tool/result')
    const devEvent = events[devIdx]
    assert.equal(devEvent.data.turn, 2)
    assert.equal(devEvent.data.step, 3)
    assert.deepEqual(devEvent.data.message.source, { kind: 'code-evolution', form: 'catalog' })
    const devText = devEvent.data.message.content[0].text
    assert.ok(devText.length <= 1024)
    assert.match(devText, /Skill Repository Update/)
    assert.match(devText, /skills\/bump\.bump/)
    assert.match(devText, /Add delta to value/)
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
  const scope = new Context()
  scope.provide('ptcRuntime', { sandboxMode: 'workspace-write' })
  const wrapped = service.wrapExecutor({
    describe: tools => ({ schemas: tools, sections: [] }),
    async execute(input) {
      seen.push(input.calls.map(c => JSON.parse(c.arguments)))
      return { results: [], concluded: false, additionalContexts: [] }
    },
  }, scope)
  await wrapped.execute({
    agent: { id: 'a1' },
    signal: new AbortController().signal,
    calls: [{
      type: 'tool-call', id: 'c1', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 1', description: 'test', timeoutMs: null, sandbox_permissions: null, justification: null }),
    }, {
      type: 'tool-call', id: 'c2', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 2', description: 'test2', timeoutMs: 5000, sandbox_permissions: 'workspace-write', justification: 'ok' }),
    }, {
      type: 'tool-call', id: 'c3', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 3', description: 'strict-schema noop default', timeoutMs: 120000, sandbox_permissions: 'workspace-write', justification: '' }),
    }, {
      type: 'tool-call', id: 'c4', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 4', description: 'real escalation without justification must stay unstripped', sandbox_permissions: 'danger-full-access', justification: '' }),
    }, {
      type: 'tool-call', id: 'c5', name: 'run_code',
      arguments: JSON.stringify({ code: 'return 5', description: 'blank justification with null permissions', sandbox_permissions: null, justification: '   ' }),
    }],
  })
  assert.deepEqual(seen[0][0], { code: 'return 1', description: 'test' })
  assert.deepEqual(seen[0][1], { code: 'return 2', description: 'test2', timeoutMs: 5000, sandbox_permissions: 'workspace-write', justification: 'ok' })
  assert.deepEqual(seen[0][2], { code: 'return 3', description: 'strict-schema noop default', timeoutMs: 120000 })
  assert.deepEqual(seen[0][3], { code: 'return 4', description: 'real escalation without justification must stay unstripped', sandbox_permissions: 'danger-full-access', justification: '' })
  assert.deepEqual(seen[0][4], { code: 'return 5', description: 'blank justification with null permissions' })
})

for (const language of ['python', 'typescript']) {
  test(`${language}: authoring guidance covers parameterization, rule-based guards, structured diagnostics, and @improve over raw-primitive fallback`, async t => {
    const { ctx } = await setup(t, language)
    const assembled = await ctx.systemPrompt.assemble()
    const guidance = assembled.sections.find(section => section.name === 'code-evolution:authoring')
    assert.ok(guidance)
    assert.match(guidance.text, /cleanly parameterized signatures/)
    assert.match(guidance.text, language === 'python'
      ? /optional keyword parameters \(or a trailing opts dict\) with sensible defaults/
      : /optional trailing opts object with sensible defaults/)
    assert.match(guidance.text, /rule-based runtime guards and structured outcomes/)
    assert.match(guidance.text, /non-arrival, stall, lost contact\/hold, premature termination/)
    assert.match(guidance.text, /ok\/reached, failedStage, reason/)
    assert.match(guidance.text, /Before invoking a cataloged function for the first time in the current session/)
    assert.match(guidance.text, /NEVER invoke `@improve` in response to a physical slip, missed target, alignment retry, external disturbance, or minor parameter tweak/)
    assert.match(guidance.text, /Use @improve with an explicit generalize or parameterize direction/)
    assert.match(guidance.text, /abandoning skills for repeated raw primitive turns/)
    assert.match(guidance.text, /cohesive multi-stage, rule-guarded action phases/)
    assert.match(guidance.text, /< 3s` micro-actions/)
    assert.match(guidance.text, /multi-iteration micro-segment `move_to` loops/)
    assert.match(guidance.text, /practical contact tolerances/)
    assert.match(guidance.text, /maximize continuous physical execution time per turn/)
    assert.match(guidance.text, /actively use concise `@module` declarations/)
    assert.match(guidance.text, /passing tuned parameters or options/)
    assert.doesNotMatch(guidance.text, /When the repository catalog is empty, do NOT pay/)
    assert.doesNotMatch(guidance.text, /@improve\s+\[error-handling\]/)
    assert.doesNotMatch(guidance.text, /gripper|0\.28m|set_gripper|pickAndPlace|skewer|RoboCasa|on_table|counter/i)
  })
}

test('subagent implementer and improver prompts encourage rule-based error handling and parameterization while preserving concise native-primitive code', () => {
  const base = {
    language: 'typescript',
    primitiveContract: null,
    catalogSummary: 'Repository is empty.',
    agent: {},
    signal: new AbortController().signal,
  }
  const implementPrompt = buildImplementPrompt({
    ...base,
    layer: 'skills',
    modulePath: 'skills/safe_place',
    existingModuleSource: null,
    declaration: {
      name: 'placeItem',
      signature: 'async function placeItem(destination: number[], opts?: PlaceOptions): Promise<PlaceResult>',
      spec: 'Place held item with clearance, hold verification, and diagnostics.',
      isAsync: true,
    },
  })
  const improvePrompt = buildImprovePrompt({
    ...base,
    record: {
      layer: 'skills',
      modulePath: 'skills/safe_place',
      filePath: '/repo/skills/safe_place.ts',
      language: 'typescript',
      source: 'export async function placeItem(destination: number[]) { return { ok: true } }',
      digest: 'abc123',
      imports: [],
      functions: [],
    },
    targetSymbol: {
      id: 'skills/safe_place.placeItem',
      layer: 'skills',
      modulePath: 'skills/safe_place',
      name: 'placeItem',
      isAsync: true,
      signature: 'async function placeItem(destination: number[])',
      doc: '',
      filePath: '/repo/skills/safe_place.ts',
      digest: 'abc123',
    },
    guidance: 'Add opts with sensible defaults, mid-carry hold check, and structured diagnostics.',
    request: {
      target: 'skills/safe_place.placeItem',
      direction: ['generalize', 'parameterize'],
      targetSignature: 'async function placeItem(destination: number[], opts?: PlaceOptions): Promise<PlaceResult>',
      guidance: 'Add opts with sensible defaults, mid-carry hold check, and structured diagnostics.',
    },
  })

  for (const prompt of [implementPrompt, improvePrompt]) {
    assert.match(prompt, /bloated class hierarchies/)
    assert.match(prompt, /unrequested duplicate \*WithOptions/)
    assert.match(prompt, /rule-based runtime error handling and parameterization/)
    assert.match(prompt, /arrival\/progress\/stall/)
    assert.match(prompt, /held-state or post-action verification|contact\/hold or post-action verification/)
    assert.match(prompt, /honor every optional parameter or opts field with explicit safe defaults/)
    assert.match(prompt, /structured diagnostic fields/)
    assert.match(prompt, /Preserve native primitive efficiency/)
    assert.match(prompt, /NEVER artificially slice a single smooth motion into multi-iteration micro-segment loops/)
    assert.match(prompt, /step_clip`, `tol`, `max_steps`/)
    assert.match(prompt, /practical contact tolerances/)
    assert.match(prompt, /parameter defaults, tunable option fields, and return\/failure diagnostic fields/)
    assert.match(prompt, /respect primitive postconditions and tolerance-based partial-progress results/)
    assert.match(prompt, /redundant state resets when the desired state already holds/)
    assert.doesNotMatch(prompt, /sprawling option interfaces, or redundant defensive boilerplate/)
    assert.doesNotMatch(prompt, /gripper|0\.28m|set_gripper|pickAndPlace|skewer|RoboCasa|on_table|counter/i)
  }

  // Initial @module prompt targets a clean, lean baseline without speculative edge-case bloat.
  assert.match(implementPrompt, /20–50 lines/)
  assert.match(implementPrompt, /speculative retry loops for unseen edge cases/)
  assert.match(implementPrompt, /incremental edits are not allowed when creating a new module/)

  // @improve prompt teaches gradual cross-scene generalization and hashline incremental editing rules.
  assert.match(improvePrompt, /20–60 lines/)
  assert.match(improvePrompt, /cross-scene differences and observed failure modes/)
  assert.match(improvePrompt, /INCREMENTAL HASHLINE EDITING/)
  assert.match(improvePrompt, /Keep ranges TIGHT/)
  assert.match(improvePrompt, /Use `insert_after` \/ `insert_before` for pure additions/)
  assert.match(improvePrompt, /Body is ONLY final literal lines/)
  assert.match(improvePrompt, /All line refs refer to the ORIGINAL annotated snapshot/)
  assert.match(improvePrompt, /hashline-annotated\):\n1#[ZPMQVRWSNKTXJBYH]{2}\|export async function placeItem/)
})

test('TypeScript catalog expands multi-field Options + structured diagnostic Result interfaces, inline object-literal types, and vague-return shapes cleanly', async t => {
  const { service, store } = await setup(t, 'typescript', { maxCatalogPromptChars: 8000 })
  const source = [
    'export type StageName = "precheck" | "approach" | "release";',
    'export interface PlaceOptions {',
    '  clearanceZ?: number;',
    '  retreatZ?: number;',
    '  tol?: number;',
    '  maxSteps?: number;',
    '  stepClip?: number;',
    '  releaseSteps?: number;',
    '  verifyHold?: boolean;',
    '}',
    'export interface PlaceResult {',
    '  ok: boolean;',
    '  reached: boolean;',
    '  released: boolean;',
    '  failedStage?: string;',
    '  reason?: string;',
    '  finalPosition?: number[];',
    '}',
    '/** Move held item above destination, descend, release, and optionally retreat; defaults: clearanceZ=0.12, tol=0.02, maxSteps=120, stepClip=0.05, releaseSteps=12, verifyHold=true. */',
    'export async function placeItem(destination: number[], opts: PlaceOptions = {}): Promise<PlaceResult> {',
    '  return { ok: true, reached: true, released: true, finalPosition: destination };',
    '}',
    '/** Inline-typed variant with multi-line options and diagnostics. */',
    'export async function placeInline(',
    '  destination: number[],',
    '  opts?: {',
    '    clearanceZ?: number; // meters above target',
    '    retreatZ?: number;',
    '    tol?: number;',
    '    maxSteps?: number;',
    '  },',
    '): Promise<{',
    '  ok: boolean;',
    '  failedStage?: StageName;',
    '  reason?: string;',
    '}> {',
    '  return { ok: true };',
    '}',
    '/** Vague-return skill surfacing diagnostic keys from return literals. */',
    'export async function checkedStep(target: number[]): Promise<Record<string, unknown>> {',
    '  if (!target.length) return { ok: false, failedStage: "precheck", reason: "empty target" } as Record<string, unknown>;',
    '  return { ok: true, finalPosition: target };',
    '}',
    'export interface BaseMotionOptions { tol?: number; stepClip?: number; }',
    'export interface TransitOptions extends BaseMotionOptions { clearanceZ?: number; }',
    '/** Move with inherited motion options. */',
    'export async function transitTo(target: number[], opts: TransitOptions = {}): Promise<{ ok: boolean }> {',
    '  return { ok: true };',
    '}',
  ].join('\n')
  await store.writeModule({ modulePath: 'skills/place_ops', source, expectedDigest: null, operation: 'implement', reason: 'parameterized catalog contract fixture' })
  const catalog = await service.formatCatalogSummary()

  const placeLine = catalog.split('\n').find(line => line.includes('skills/place_ops.placeItem:'))
  assert.ok(placeLine)
  for (const field of ['clearanceZ?: number', 'retreatZ?: number', 'tol?: number', 'maxSteps?: number', 'stepClip?: number', 'releaseSteps?: number', 'verifyHold?: boolean']) {
    assert.ok(placeLine.includes(field), `expected option field ${field} in ${placeLine}`)
  }
  for (const field of ['ok: boolean', 'reached: boolean', 'released: boolean', 'failedStage?: string', 'reason?: string', 'finalPosition?: number[]']) {
    assert.ok(placeLine.includes(field), `expected result field ${field} in ${placeLine}`)
  }
  assert.ok(placeLine.includes('verifyHold=true.'), 'full 1-line JSDoc with defaults should remain intact')

  const inlineLine = catalog.split('\n').find(line => line.includes('skills/place_ops.placeInline:'))
  assert.ok(inlineLine)
  assert.doesNotMatch(inlineLine, /meters above target/)
  assert.match(inlineLine, /opts\?: \{ clearanceZ\?: number; retreatZ\?: number; tol\?: number; maxSteps\?: number \}/)
  assert.match(inlineLine, /Promise<\{ ok: boolean; failedStage\?: StageName; reason\?: string \}>/)
  assert.match(inlineLine, /StageName="precheck" \| "approach" \| "release"/)

  const checkedLine = catalog.split('\n').find(line => line.includes('skills/place_ops.checkedStep:'))
  assert.ok(checkedLine)
  assert.match(checkedLine, /\[returns \{ ok, failedStage, reason, finalPosition \}\]/)

  const transitLine = catalog.split('\n').find(line => line.includes('skills/place_ops.transitTo:'))
  assert.ok(transitLine)
  assert.match(transitLine, /TransitOptions=BaseMotionOptions & \{ clearanceZ\?: number \}/)
  assert.match(transitLine, /BaseMotionOptions=\{ tol\?: number; stepClip\?: number \}/)
})

test('Python catalog preserves optional keyword defaults and informative 1-line docstrings cleanly', async t => {
  const { service, store } = await setup(t, 'python', { maxCatalogPromptChars: 4000 })
  const source = [
    'async def place_item(',
    '    destination: list[float],',
    '    *,',
    '    clearance_z: float = 0.12,',
    '    retreat_z: float | None = None,',
    '    tol: float = 0.02,',
    '    max_steps: int = 120,',
    '    step_clip: float = 0.05,',
    '    verify_hold: bool = True,',
    ') -> dict[str, object]:',
    '    """Place held item with clearance, hold check, and optional retreat; returns {ok, reached, released, failed_stage, reason, final_position} with safe defaults.',
    '',
    '    Extra paragraph omitted from catalog.',
    '    """',
    '    return {"ok": True, "reached": True, "released": True, "failed_stage": None, "reason": None, "final_position": destination}',
  ].join('\n')
  await store.writeModule({ modulePath: 'skills/place_ops', source, expectedDigest: null, operation: 'implement', reason: 'python parameterized catalog fixture' })
  const catalog = await service.formatCatalogSummary()
  const line = catalog.split('\n').find(entry => entry.includes('skills/place_ops.place_item:'))
  assert.ok(line)
  for (const snippet of [
    'clearance_z: float=0.12',
    'retreat_z: float | None=None',
    'tol: float=0.02',
    'max_steps: int=120',
    'step_clip: float=0.05',
    'verify_hold: bool=True',
    'returns {ok, reached, released, failed_stage, reason, final_position} with safe defaults.',
  ]) {
    assert.ok(line.includes(snippet), `expected ${snippet} in ${line}`)
  }
  assert.doesNotMatch(catalog, /Extra paragraph omitted/)
})
