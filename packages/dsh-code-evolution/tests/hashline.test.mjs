import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { createUserMessage, LlmAdapter, LlmRuntime } from '@deepseek-ai/dsh-llm'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import { assertSupportedJsonSchema, ToolArgsError, ToolsService } from '@deepseek-ai/dsh-tools'
import {
  apply as applyCodeEvolution,
  applyHashlineEdits,
  computeFileTag,
  computeLineHash,
  EvolutionFlight,
  formatHashlines,
  HASHLINE_ALPHABET,
  HASHLINE_BOF_REF,
  HASHLINE_EDIT_ITEM_SCHEMA,
  HashlineEditError,
  LayeredCodeStore,
  MODULE_EDIT_SCHEMA,
  MODULE_IMPROVE_SCHEMA,
  parseHashlineEditBlocks,
  parseLineRef,
  parseModuleCodeSubmission,
  resolveImproveSubmission,
  SubagentForkDispatcher,
  SUBMIT_MODULE_CODE_LARK_GRAMMAR,
  SUBMIT_MODULE_CODE_TOOL,
  SUBMIT_MODULE_CODE_TOOL_SCHEMA,
} from '../lib/index.js'
import { clearMainRequestTemplate } from '../lib/fork.js'

const refOf = (lines, oneBased) => `${oneBased}#${computeLineHash(lines[oneBased - 1])}`

test('computeLineHash, computeFileTag, formatHashlines, and parseLineRef are deterministic and tolerant', () => {
  const h1 = computeLineHash('  const tol = 0.02;  ')
  const h2 = computeLineHash('const tol = 0.02;')
  const hEmpty = computeLineHash('')
  assert.equal(h1.length, 2)
  assert.equal(h1, h2, 'whitespace-only indentation changes must not alter hash')
  assert.equal(hEmpty.length, 2)
  for (const tag of [h1, hEmpty, computeLineHash('return { ok: true };')]) {
    assert.ok([...tag].every(ch => HASHLINE_ALPHABET.includes(ch)), `tag ${tag} must use HASHLINE_ALPHABET`)
  }

  const source = 'export function add(a: number, b: number): number {\n  return a + b;\n}\n'
  const fileTag = computeFileTag(source)
  assert.match(fileTag, /^[0-9a-f]{4}$/)
  assert.equal(fileTag, computeFileTag(source.replace(/\n/g, '\r\n')))

  const formatted = formatHashlines(source)
  const outLines = formatted.split('\n')
  assert.equal(outLines.length, 3, 'trailing newline must not create a phantom 4th line')
  assert.equal(outLines[0], `1#${computeLineHash('export function add(a: number, b: number): number {')}|export function add(a: number, b: number): number {`)
  assert.equal(outLines[1], `2#${computeLineHash('  return a + b;')}|  return a + b;`)
  assert.equal(outLines[2], `3#${computeLineHash('}')}|}`)
  assert.equal(formatHashlines(''), '')

  assert.deepEqual(parseLineRef(`12#${h1}`), { line: 12, hash: h1 })
  assert.deepEqual(parseLineRef(`  12#${h1.toLowerCase()}|const tol = 0.02; `), { line: 12, hash: h1 })
  assert.deepEqual(parseLineRef(HASHLINE_BOF_REF), { line: 0, hash: 'BOF', isBof: true })
  assert.deepEqual(parseLineRef(' 0#bof|top '), { line: 0, hash: 'BOF', isBof: true })
  assert.throws(() => parseLineRef('bad-ref'), err => err instanceof HashlineEditError && err.code === 'invalid_ref')
  assert.throws(() => parseLineRef('0#ZP'), err => err instanceof HashlineEditError && err.code === 'invalid_ref')
})

test('applyHashlineEdits supports single/multi-line replace, deletion, insert_after, 0#BOF prepend, insert_before, and bottom-to-top batching', () => {
  const origLines = [
    'export async function step(x: number): Promise<number> {',
    '  const scale = 1;',
    '  const offset = 0;',
    '  const temp = x * scale;',
    '  const out = temp + offset;',
    '  return out;',
    '}',
  ]
  const original = origLines.join('\n') + '\n'

  // 1. Single-line replace
  const r1 = applyHashlineEdits(original, [
    { op: 'replace', start_ref: refOf(origLines, 2), end_ref: null, lines: ['  const scale = 2;'] },
  ])
  assert.equal(r1, origLines.map((l, i) => (i === 1 ? '  const scale = 2;' : l)).join('\n') + '\n')

  // 2. Multi-line range replace
  const r2 = applyHashlineEdits(original, [
    { op: 'replace', start_ref: refOf(origLines, 4), end_ref: refOf(origLines, 5), lines: ['  const out = x * scale + offset;'] },
  ])
  assert.equal(r2, [origLines[0], origLines[1], origLines[2], '  const out = x * scale + offset;', origLines[5], origLines[6]].join('\n') + '\n')

  // 3. Line deletion via lines: []
  const r3 = applyHashlineEdits(original, [
    { op: 'replace', start_ref: refOf(origLines, 3), end_ref: refOf(origLines, 4), lines: [] },
  ])
  assert.equal(r3, [origLines[0], origLines[1], origLines[4], origLines[5], origLines[6]].join('\n') + '\n')

  // 4. insert_after mid-file + 0#BOF prepend + insert_before + replace in ONE atomic batch (unordered input)
  const r4 = applyHashlineEdits(original, [
    { op: 'insert_before', start_ref: refOf(origLines, 7), end_ref: null, lines: ['  // end'] },
    { op: 'replace', start_ref: refOf(origLines, 5), end_ref: refOf(origLines, 6), lines: ['  return temp + offset;'] },
    { op: 'insert_after', start_ref: refOf(origLines, 4), end_ref: null, lines: ['  // after line 4'] },
    { op: 'insert_after', start_ref: '0#BOF', end_ref: null, lines: ['// file header'] },
  ])
  assert.equal(r4, [
    '// file header',
    origLines[0],
    origLines[1],
    origLines[2],
    origLines[3],
    '  // after line 4',
    '  return temp + offset;',
    '  // end',
    origLines[6],
  ].join('\n') + '\n')

  // 5. insert_before line 1 prepends cleanly without 0#BOF
  const r5 = applyHashlineEdits('line1\nline2', [
    { op: 'insert_before', start_ref: `1#${computeLineHash('line1')}`, end_ref: null, lines: ['line0'] },
  ])
  assert.equal(r5, 'line0\nline1\nline2', 'must preserve absence of trailing newline')

  // 6. 0#BOF insert_after works on empty file
  assert.equal(
    applyHashlineEdits('', [{ op: 'insert_after', start_ref: '0#BOF', end_ref: null, lines: ['export const x = 1;'] }]),
    'export const x = 1;',
  )

  // 7. Deleting all lines yields empty string
  assert.equal(
    applyHashlineEdits('only\n', [{ op: 'replace', start_ref: `1#${computeLineHash('only')}`, end_ref: null, lines: [] }]),
    '',
  )
})

test('applyHashlineEdits strips accidental LINE#HASH| prefixes only when every non-empty line in that edit has one', () => {
  const original = 'const a = 1;\nconst b = 2;\n'
  const ref1 = `1#${computeLineHash('const a = 1;')}`
  const ref2 = `2#${computeLineHash('const b = 2;')}`

  // Every non-empty line carries LINE#HASH| -> stripped defensively
  const stripped = applyHashlineEdits(original, [{
    op: 'replace',
    start_ref: ref1,
    end_ref: ref2,
    lines: ['1#ZP|const a = 10;', '', '2#KV|const b = 20;'],
  }])
  assert.equal(stripped, 'const a = 10;\n\nconst b = 20;\n')

  // Mixed lines (not all prefixed) -> preserved verbatim
  const kept = applyHashlineEdits(original, [{
    op: 'replace',
    start_ref: ref1,
    end_ref: null,
    lines: ['const label = "1#ZP|keep";', '1#ZP|notAllPrefixed'],
  }])
  assert.equal(kept, 'const label = "1#ZP|keep";\n1#ZP|notAllPrefixed\nconst b = 2;\n')
})

test('applyHashlineEdits atomically rejects hash mismatches, overlaps, out-of-range, and invalid ops with actionable diagnostics', () => {
  const lines = ['line one', 'line two', 'line three', 'line four']
  const original = lines.join('\n') + '\n'
  const wrongHashFor = line => (computeLineHash(line) === 'ZZ' ? 'PP' : 'ZZ')

  // Multi-mismatch atomic rejection reports EVERY mismatched ref with current lineNum#actualHash|actualLine
  assert.throws(
    () => applyHashlineEdits(original, [
      { op: 'replace', start_ref: `1#${wrongHashFor(lines[0])}`, end_ref: null, lines: ['new one'] },
      { op: 'replace', start_ref: refOf(lines, 2), end_ref: `4#${wrongHashFor(lines[3])}`, lines: ['new tail'] },
    ]),
    err => {
      assert.ok(err instanceof HashlineEditError)
      assert.equal(err.code, 'hash_mismatch')
      assert.equal(err.mismatches.length, 2)
      assert.ok(err.message.includes(`1#${computeLineHash(lines[0])}|line one`))
      assert.ok(err.message.includes(`4#${computeLineHash(lines[3])}|line four`))
      assert.ok(err.message.includes(`tag=${computeFileTag(original)}`))
      return true
    },
  )

  // Overlapping replace ranges
  assert.throws(
    () => applyHashlineEdits(original, [
      { op: 'replace', start_ref: refOf(lines, 1), end_ref: refOf(lines, 3), lines: ['a'] },
      { op: 'replace', start_ref: refOf(lines, 3), end_ref: refOf(lines, 4), lines: ['b'] },
    ]),
    err => err instanceof HashlineEditError && err.code === 'overlap',
  )

  // insert_after k + insert_before (k+1) target the exact same inter-line gap -> overlap rejection
  assert.throws(
    () => applyHashlineEdits(original, [
      { op: 'insert_after', start_ref: refOf(lines, 2), end_ref: null, lines: ['x'] },
      { op: 'insert_before', start_ref: refOf(lines, 3), end_ref: null, lines: ['y'] },
    ]),
    err => err instanceof HashlineEditError && err.code === 'overlap',
  )

  // Insertion anchored to a line inside a replace range -> overlap rejection
  assert.throws(
    () => applyHashlineEdits(original, [
      { op: 'replace', start_ref: refOf(lines, 2), end_ref: refOf(lines, 3), lines: ['z'] },
      { op: 'insert_after', start_ref: refOf(lines, 2), end_ref: null, lines: ['w'] },
    ]),
    err => err instanceof HashlineEditError && err.code === 'overlap',
  )

  // Out-of-range line
  assert.throws(
    () => applyHashlineEdits(original, [
      { op: 'replace', start_ref: '99#ZP', end_ref: null, lines: ['nope'] },
    ]),
    err => err instanceof HashlineEditError && err.code === 'out_of_range',
  )

  // Reversed range
  assert.throws(
    () => applyHashlineEdits(original, [
      { op: 'replace', start_ref: refOf(lines, 3), end_ref: refOf(lines, 2), lines: ['nope'] },
    ]),
    err => err instanceof HashlineEditError && err.code === 'invalid_edit',
  )

  // 0#BOF forbidden on replace and insert_before; empty lines forbidden on insert_after
  assert.throws(
    () => applyHashlineEdits(original, [{ op: 'replace', start_ref: '0#BOF', end_ref: null, lines: ['x'] }]),
    err => err instanceof HashlineEditError && err.code === 'invalid_edit',
  )
  assert.throws(
    () => applyHashlineEdits(original, [{ op: 'insert_before', start_ref: '0#BOF', end_ref: null, lines: ['x'] }]),
    err => err instanceof HashlineEditError && err.code === 'invalid_edit',
  )
  assert.throws(
    () => applyHashlineEdits(original, [{ op: 'insert_after', start_ref: refOf(lines, 1), end_ref: null, lines: [] }]),
    err => err instanceof HashlineEditError && err.code === 'invalid_edit',
  )
})

test('MODULE_IMPROVE_SCHEMA is strict JSON schema valid and parseModuleCodeSubmission supports CFG ---EDITS---, ---SOURCE---, and strict exclusions', () => {
  assertSupportedJsonSchema(MODULE_IMPROVE_SCHEMA)
  assertSupportedJsonSchema(HASHLINE_EDIT_ITEM_SCHEMA)
  assert.equal(MODULE_IMPROVE_SCHEMA.additionalProperties, false)
  assert.deepEqual(MODULE_IMPROVE_SCHEMA.required, ['summary', 'edits', 'source'])
  assert.equal(HASHLINE_EDIT_ITEM_SCHEMA.additionalProperties, false)
  assert.deepEqual(HASHLINE_EDIT_ITEM_SCHEMA.required, ['op', 'start_ref', 'end_ref', 'lines'])
  assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /---SOURCE---/)
  assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /---EDITS---/)
  assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /@@end/)

  // Verify CFG EDIT_HEADER and EDIT_LINE token regexes directly so Lark DFA stays exact.
  const headerRe = new RegExp(`^(?:${/EDIT_HEADER: \/(.+)\//.exec(SUBMIT_MODULE_CODE_LARK_GRAMMAR)[1]})$`)
  const editLineRe = new RegExp(`^(?:${/EDIT_LINE: \/(.+)\//.exec(SUBMIT_MODULE_CODE_LARK_GRAMMAR)[1]})$`)
  assert.equal(headerRe.test('@@replace 12#ZP'), true)
  assert.equal(headerRe.test('@@replace 12#ZP 15#KV'), true)
  assert.equal(headerRe.test('@@insert_after 0#BOF'), true)
  assert.equal(headerRe.test('@@insert_after 3#RN'), true)
  assert.equal(headerRe.test('@@insert_before 1#YH'), true)
  assert.equal(headerRe.test('@@insert_before 0#BOF'), false)
  assert.equal(headerRe.test('@@replace 0#ZP'), false)
  assert.equal(editLineRe.test(''), true)
  assert.equal(editLineRe.test('const msg = `val=${x}`;'), true)
  assert.equal(editLineRe.test('@dataclass'), true)
  assert.equal(editLineRe.test('  @@indented'), true)
  assert.equal(editLineRe.test('@@end'), false)
  assert.equal(editLineRe.test('@@replace 1#ZP'), false)
  assert.equal(editLineRe.test('```ts'), false)

  const cfgEdits = [
    'SUMMARY: Guard approach offset and preserve decorator.',
    '---EDITS---',
    '@@replace 2#ZP 3#KV',
    '@decorator',
    'const msg = `val=${x}`;',
    '@@end',
    '@@insert_after 5#RN',
    'return { ok: true };',
    '@@end',
    '@@replace 8#YH',
    '@@end',
  ].join('\n')

  const parsedBlocks = parseHashlineEditBlocks(cfgEdits.split('---EDITS---\n')[1])
  assert.deepEqual(parsedBlocks, [
    { op: 'replace', start_ref: '2#ZP', end_ref: '3#KV', lines: ['@decorator', 'const msg = `val=${x}`;'] },
    { op: 'insert_after', start_ref: '5#RN', end_ref: null, lines: ['return { ok: true };'] },
    { op: 'replace', start_ref: '8#YH', end_ref: null, lines: [] },
  ])

  const parsedImprove = parseModuleCodeSubmission({ input: cfgEdits }, MODULE_IMPROVE_SCHEMA)
  assert.deepEqual(parsedImprove, {
    summary: 'Guard approach offset and preserve decorator.',
    source: null,
    edits: parsedBlocks,
  })

  // Escape hatch: full ---SOURCE--- also accepted by MODULE_IMPROVE_SCHEMA
  const parsedRewrite = parseModuleCodeSubmission(
    { input: 'SUMMARY: Full rewrite.\n---SOURCE---\nexport const v = 1;\n' },
    MODULE_IMPROVE_SCHEMA,
  )
  assert.deepEqual(parsedRewrite, { summary: 'Full rewrite.', source: 'export const v = 1;\n', edits: null })

  // Brand-new @module schema FORBIDS edits
  assert.equal(parseModuleCodeSubmission({ input: cfgEdits }, MODULE_EDIT_SCHEMA), undefined)
  assert.equal(
    parseModuleCodeSubmission({ summary: 'nope', edits: parsedBlocks, source: null }, MODULE_EDIT_SCHEMA),
    undefined,
  )

  // Mutual exclusion: both source & edits OR neither are rejected
  assert.equal(
    parseModuleCodeSubmission({ summary: 'both', edits: parsedBlocks, source: 'export const x = 1;' }, MODULE_IMPROVE_SCHEMA),
    undefined,
  )
  assert.equal(
    parseModuleCodeSubmission({ summary: 'neither', edits: null, source: null }, MODULE_IMPROVE_SCHEMA),
    undefined,
  )
  assert.throws(
    () => resolveImproveSubmission({ summary: 'both', edits: parsedBlocks, source: 'export const x = 1;' }, 'const a = 1;\n'),
    err => err instanceof HashlineEditError && err.code === 'invalid_edit',
  )
})

test('end-to-end @improve via SubagentForkDispatcher applies hashline edits and performs 1-shot retry after hash mismatch', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'hashline-e2e-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const store = new LayeredCodeStore(join(dir, 'repo'), 'typescript')
  const initialSource = [
    '/** Keep helper untouched. */',
    'export function keepHelper(v: number): number {',
    '  return v + 1;',
    '}',
    '/** Move smoothly with tolerance. */',
    'export async function moveSafe(target: number[], tol = 0.02): Promise<{ ok: boolean; tol: number }> {',
    '  return { ok: target.length === 3, tol };',
    '}',
  ].join('\n') + '\n'
  const lines = initialSource.trimEnd().split('\n')
  await store.writeModule({
    modulePath: 'skills/motion',
    source: initialSource,
    expectedDigest: null,
    operation: 'implement',
    reason: 'seed skill',
  })

  const ctx = new Context()
  const session = Session.create(SessionId('hashline-noniso-parent'))
  const parentAgent = { id: session.id, session, ctx, options: {} }
  const seenPrompts = []
  let attempts = 0
  const wrongHash = computeLineHash(lines[5]) === 'ZZ' ? 'PP' : 'ZZ'

  ctx.provide('subagents', {
    async startActivation(spec) {
      attempts++
      seenPrompts.push(spec.request.prompt.map(b => b.text).join('\n'))
      assert.deepEqual(spec.request.outputSchema, MODULE_IMPROVE_SCHEMA)
      if (attempts === 1) {
        // Attempt 1 submits stale/wrong hash -> should trigger 1-shot retry with exact mismatch + fresh hashlines
        return {
          result: Promise.resolve({
            stopReason: 'completed',
            structured: {
              summary: 'Tighten validation with bad hash.',
              source: null,
              edits: [{ op: 'replace', start_ref: `6#${wrongHash}`, end_ref: null, lines: ['export async function moveSafe(target: number[], tol = 0.015): Promise<{ ok: boolean; tol: number }> {'] }],
            },
          }),
          async dispose() {},
        }
      }
      // Attempt 2 uses exact fresh hash anchor from retry prompt
      return {
        result: Promise.resolve({
          stopReason: 'completed',
          structured: {
            summary: 'Clamp tolerance to practical minimum and add finite-target guard.',
            source: null,
            edits: [
              { op: 'replace', start_ref: refOf(lines, 6), end_ref: null, lines: ['export async function moveSafe(target: number[], tol = 0.015): Promise<{ ok: boolean; tol: number }> {', '  const safeTol = Math.max(0.01, tol);'] },
              { op: 'replace', start_ref: refOf(lines, 7), end_ref: null, lines: ['  return { ok: target.length === 3 && target.every(Number.isFinite), tol: safeTol };'] },
            ],
          },
        }),
        async dispose() {},
      }
    },
  })

  const dispatcher = new SubagentForkDispatcher(ctx)
  const flight = new EvolutionFlight({
    store,
    dispatcher,
    primitiveContract: null,
    agent: parentAgent,
    signal: new AbortController().signal,
    maxRepairAttempts: 0, // Prove SubagentForkDispatcher's own 1-shot hashline retry succeeds without needing EvolutionFlight relaunch!
  })
  t.after(async () => { flight.abort(); await flight.drain() })

  const result = await flight.finalize('', {
    improve: [{
      target: 'skills/motion.moveSafe',
      direction: ['generalize', 'parameterize'],
      guidance: 'Default tol to 0.015, clamp to >= 0.01, and reject non-finite coordinates.',
    }],
  })

  assert.equal(attempts, 2, 'must perform exactly 1 retry turn after hash mismatch')
  assert.match(seenPrompts[0], /hashline-annotated/)
  assert.ok(seenPrompts[0].includes(`6#${computeLineHash(lines[5])}|${lines[5]}`))
  assert.match(seenPrompts[1], /Hashline mismatch/)
  assert.ok(seenPrompts[1].includes(`6#${computeLineHash(lines[5])}|${lines[5]}`))
  assert.equal(result.summary.improved.length, 1)

  const persisted = await store.readModule('skills/motion')
  assert.match(persisted.source, /export function keepHelper\(v: number\): number \{\n  return v \+ 1;\n\}/)
  assert.match(persisted.source, /const safeTol = Math\.max\(0\.01, tol\);/)
  assert.match(persisted.source, /target\.every\(Number\.isFinite\)/)
})

test('isomorphic @improve fork handles submit_module_code ---EDITS--- with in-fork 1-shot hash mismatch retry and forbids ---EDITS--- on brand-new @module', async t => {
  const ctx = new Context()
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('agents', {})
  const llmPlugin = await ctx.plugin(LlmRuntime)
  const toolsPlugin = await ctx.plugin(ToolsService)
  const evoPlugin = await ctx.plugin({ name: 'code-evolution', inject: ['tools'], apply: applyCodeEvolution }, { registerRepoTools: false })
  class StubAdapter extends LlmAdapter {
    async resolveModel(provider, model) {
      return { provider, id: model, name: model, reasoning: { efforts: [{ id: 'high', name: 'High' }], defaultEffort: 'high' } }
    }
    async *stream() {
      yield { type: 'text-delta', index: 0, text: 'ok' }
      yield { type: 'finish', reason: { kind: 'stop' } }
    }
  }
  const disposeAdapter = ctx.llm.registerAdapter(['main-provider'], new StubAdapter())
  t.after(async () => {
    disposeAdapter()
    clearMainRequestTemplate(ctx)
    await evoPlugin.dispose()
    await toolsPlugin.dispose()
    await llmPlugin.dispose()
  })

  const parentSession = Session.create(SessionId('hashline-iso-parent'))
  // Capture main request template through the real llm/stream hook registered by apply().
  for await (const _chunk of ctx.llm.stream({
    provider: 'main-provider',
    model: 'main-model',
    reasoningEffort: 'high',
    system: 'MAIN_SYS',
    tools: [
      { name: 'run_code', description: 'Run PTC', parameters: { type: 'object', properties: { code: { type: 'string' } }, required: ['code'] } },
      SUBMIT_MODULE_CODE_TOOL_SCHEMA,
    ],
    messages: [createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Turn 1' }] })],
    sessionId: parentSession.id,
    signal: new AbortController().signal,
  })) { /* drain */ }

  const parentAgent = {
    id: parentSession.id,
    session: parentSession,
    ctx,
    options: { provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' },
    model: { current: () => ({ provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' }) },
  }

  const original = 'export async function act(x: number): Promise<number> {\n  return x;\n}\n'
  const origLines = original.trimEnd().split('\n')
  const wrongHash = computeLineHash(origLines[1]) === 'ZZ' ? 'PP' : 'ZZ'
  let toolErrors = []
  let mode = 'improve'

  ctx.provide('subagents', {
    async startActivation(spec) {
      const registeredTools = new Map()
      const guards = []
      const resultListeners = []
      const childScope = {
        tools: {
          restrict() {},
          setExecutor() {},
          register(def) { registeredTools.set(def.name, def); return () => registeredTools.delete(def.name) },
          guard(fn) { guards.push(fn); return () => {} },
        },
        on(event, listener) {
          if (event === 'tools/result') resultListeners.push(listener)
          return () => {}
        },
      }
      const childAgent = {
        id: spec.childId,
        ctx: {
          inject(_deps, cb) {
            cb(childScope)
            return Promise.resolve()
          },
        },
      }
      await ctx.parallel('agent/created', { agent: childAgent })
      const submitDef = registeredTools.get(SUBMIT_MODULE_CODE_TOOL)
      assert.ok(submitDef, 'isomorphic child must register submit_module_code')

      let concluded = false
      const fakeExec = { name: SUBMIT_MODULE_CODE_TOOL, parent: undefined, concludeTurn() { concluded = true } }
      assert.equal(guards.every(g => g(fakeExec) === undefined), true, 'guard must allow initial submit_module_code call')

      if (mode === 'improve') {
        // Attempt 1: bad hash -> throws ToolArgsError with exact current line + fresh hashlines, does NOT conclude turn
        const badPayload = `SUMMARY: Double x.\n---EDITS---\n@@replace 2#${wrongHash}\n  return x * 2;\n@@end`
        await assert.rejects(
          async () => submitDef.execute({ input: badPayload }, fakeExec),
          err => {
            assert.ok(err instanceof ToolArgsError)
            toolErrors.push(err.message)
            assert.ok(err.message.includes(`2#${computeLineHash(origLines[1])}|  return x;`))
            assert.match(err.message, /Fresh hashline-annotated module source/)
            return true
          },
        )
        assert.equal(concluded, false, 'turn must remain open for 1-shot retry after first hash mismatch')
        assert.equal(guards.every(g => g(fakeExec) === undefined), true, 'guard must allow 1-shot retry after ToolArgsError')

        // Attempt 2: corrected hash -> applies atomically, concludes turn, records resolved source
        const goodPayload = `SUMMARY: Double x.\n---EDITS---\n@@replace ${refOf(origLines, 2)}\n  return x * 2;\n@@end`
        const res = await submitDef.execute({ input: goodPayload }, fakeExec)
        assert.deepEqual(res, { recorded: true })
        assert.equal(concluded, true)
        for (const listener of resultListeners) listener(fakeExec, { isError: false })
        assert.equal(guards.some(g => typeof g(fakeExec) === 'string'), true, 'guard must block extra calls once recorded')
      } else {
        // Brand-new @module rejects ---EDITS--- with explicit guidance
        const editsOnNew = `SUMMARY: Try edits.\n---EDITS---\n@@insert_after 0#BOF\nexport const y = 1;\n@@end`
        await assert.rejects(
          async () => submitDef.execute({ input: editsOnNew }, fakeExec),
          err => {
            assert.ok(err instanceof ToolArgsError)
            assert.match(err.message, /Incremental hashline edits are not allowed when creating a new module/)
            return true
          },
        )
        assert.equal(concluded, false)
        const fullSource = 'SUMMARY: Create y.\n---SOURCE---\nexport const y = 1;\n'
        await submitDef.execute({ input: fullSource }, fakeExec)
        assert.equal(concluded, true)
        for (const listener of resultListeners) listener(fakeExec, { isError: false })
      }

      return {
        result: Promise.resolve({ stopReason: 'completed', output: [] }),
        async dispose() {},
      }
    },
  })

  const dispatcher = ctx.codeEvolution.getDispatcher()
  const improved = await dispatcher.improve({
    language: 'typescript',
    record: {
      layer: 'skills',
      modulePath: 'skills/act',
      filePath: '/repo/skills/act.ts',
      language: 'typescript',
      source: original,
      digest: 'd1',
      imports: [],
      functions: [],
    },
    targetSymbol: {
      id: 'skills/act.act',
      layer: 'skills',
      modulePath: 'skills/act',
      name: 'act',
      isAsync: true,
      signature: 'async function act(x: number): Promise<number>',
      doc: '',
      filePath: '/repo/skills/act.ts',
      digest: 'd1',
    },
    guidance: 'Return x * 2.',
    primitiveContract: null,
    catalogSummary: '',
    agent: parentAgent,
    signal: new AbortController().signal,
  })
  assert.equal(toolErrors.length, 1)
  assert.equal(improved.summary, 'Double x.')
  assert.equal(improved.source, 'export async function act(x: number): Promise<number> {\n  return x * 2;\n}\n')

  mode = 'implement'
  const created = await dispatcher.implement({
    language: 'typescript',
    layer: 'skills',
    modulePath: 'skills/new_mod',
    declaration: { name: 'y', signature: 'const y: number', spec: 'Export y = 1.' },
    existingModuleSource: null,
    primitiveContract: null,
    catalogSummary: '',
    agent: parentAgent,
    signal: new AbortController().signal,
  })
  assert.equal(created.source, 'export const y = 1;\n')
})
