import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { pluginRecordOf, Session, SessionId } from '@deepseek-ai/dsh-session'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { ToolsService } from '@deepseek-ai/dsh-tools'
import { createAssistantMessage, ToolCallId } from '@deepseek-ai/dsh-llm'
import { createCodeEvolutionService } from '../lib/index.js'

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor

async function setupEnv(t) {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-spec-evo-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const workspace = join(dir, 'workspace')
  await mkdir(workspace, { recursive: true })
  const ctx = new Context()
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return workspace } })
  ctx.provide('ptcRuntime', {
    language: 'typescript',
    programFormat: 'function-body',
    retainsState: false,
    isolation: 'test',
    resolve: request => ({ ...request, timeoutMs: 10_000, sandboxPolicy: { mode: 'read-only', workspaceRoot: workspace } }),
    async release() {},
    async run(request) {
      const logs = []
      const value = await new AsyncFunction('console', request.program)({ log: text => logs.push(text) })
      return { logs, ...(value === undefined ? {} : { value }) }
    },
  })
  const toolsPlugin = await ctx.plugin(ToolsService)
  t.after(async () => { await toolsPlugin.dispose() })
  const service = createCodeEvolutionService(ctx, { repoDir: join(dir, 'repo'), language: 'typescript', streaming: true })
  const detach = service.attachScope(ctx)
  t.after(detach)
  const executor = service.wrapExecutor(new PtcExecutor(service.executionScope(ctx), { maxParallelSubCalls: 1 }, () => 1), ctx)
  const session = Session.create(SessionId('spec-evo-session'))
  const agent = { id: session.id, session, ctx, options: {} }
  return { dir, ctx, service, executor, session, agent }
}

test('speculative prewrite streaming compiles declare/@improve in parallel without touching main attempts and hands off on Fast Path and Race Path', async t => {
  const { service, executor, session, agent } = await setupEnv(t)
  const implementCalls = []
  const improveCalls = []
  const subagentGate = Promise.withResolvers()
  const subagentStarted = Promise.withResolvers()

  service.setDispatcher({
    name: 'test-dispatcher',
    async implement(input) {
      implementCalls.push(input.declaration.name)
      subagentStarted.resolve(input.declaration.name)
      await subagentGate.promise
      return {
        source: `/** Multi-stage helper. */\nexport async function ${input.declaration.name}(x: number): Promise<number> { return x + 10; }\n`,
        summary: `implemented ${input.declaration.name}`,
      }
    },
    async improve(input) {
      improveCalls.push(input.targetSymbol.name)
      return {
        source: `/** Improved multi-stage helper. */\nexport async function ${input.targetSymbol.name}(x: number, boost?: number): Promise<number> { return x + (boost ?? 20); }\n`,
        summary: `improved ${input.targetSymbol.name}`,
      }
    },
  })

  // 1) Start a speculative prewrite stream declaring a brand-new skill while main execution is running.
  const declareCode = [
    '// @module skills/multi_step',
    '/** Multi-stage helper. */',
    'declare async function multiStep(x: number): Promise<number>;',
    '// === COMPOSITION ===',
    'return await multiStep(5);',
  ].join('\n')
  const declareArgs = { code: declareCode, description: 'Declare and run multiStep' }
  const declareArgsJson = JSON.stringify(declareArgs)
  const callId1 = ToolCallId('s1-prefetch-declare-1')
  const specStream = service.beginSpeculativeStream(agent, callId1)
  assert.ok(specStream)

  specStream.push({ type: 'block-start', index: 0, blockType: 'tool-call' })
  // Stream in chunks so declaration finishes before composition completes.
  const split = Math.floor(declareArgsJson.length * 0.75)
  specStream.push({ type: 'tool-call-delta', index: 0, id: ToolCallId('model-temp-id'), name: 'run_code', argumentsDelta: declareArgsJson.slice(0, split) })
  // Implementer subagent MUST start in parallel DURING prewrite streaming!
  assert.equal(await subagentStarted.promise, 'multiStep')
  assert.deepEqual(implementCalls, ['multiStep'])
  // Disk repository MUST remain untouched before admission & materialization!
  assert.deepEqual(await service.listModules(), [])

  specStream.push({ type: 'tool-call-delta', index: 0, id: ToolCallId('model-temp-id'), name: 'run_code', argumentsDelta: declareArgsJson.slice(split) })
  specStream.push({ type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('model-temp-id'), name: 'run_code', arguments: declareArgsJson } })
  specStream.complete(declareArgs)

  subagentGate.resolve()
  // Fast-Path adoption via materialize() using callId1!
  const execResult1 = await executor.execute({
    agent,
    signal: new AbortController().signal,
    calls: [{ type: 'tool-call', id: callId1, name: 'run_code', arguments: declareArgsJson }],
  })
  assert.equal(execResult1.results[0].result.isError, false)
  assert.equal(execResult1.results[0].result.value.result, 15)
  assert.deepEqual(implementCalls, ['multiStep'], 'materialize must adopt the pre-warmed speculative flight with zero duplicate calls')
  const materialized1 = session.snapshotEvents().map(pluginRecordOf).filter(Boolean).filter(e => e.type === 'plugin:dsh-code-evolution/materialized').at(-1).data
  assert.equal(materialized1.handoff, true)
  assert.deepEqual(materialized1.implemented, ['skills/multi_step.multiStep'])

  // 2) Race-Path adoption: speculative prewrite streams @improve, then Race-Won chunks are replayed through agent/assistant-stream.
  const improveCode = [
    '// @improve skills/multi_step.multiStep [parameterize] -> async function multiStep(x: number, boost?: number): Promise<number> -- Add boost parameter.',
    '// === COMPOSITION ===',
    'return await multiStep(5, 30);',
  ].join('\n')
  const improveArgs = { code: improveCode, description: 'Improve and run multiStep' }
  const improveArgsJson = JSON.stringify(improveArgs)
  const callId2 = ToolCallId('s1-prefetch-improve-2')
  const specStream2 = service.beginSpeculativeStream(agent, callId2)
  specStream2.push({ type: 'block-start', index: 0, blockType: 'tool-call' })
  specStream2.push({ type: 'tool-call-delta', index: 0, id: ToolCallId('model-temp-2'), name: 'run_code', argumentsDelta: improveArgsJson })
  specStream2.push({ type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('model-temp-2'), name: 'run_code', arguments: improveArgsJson } })
  specStream2.complete(improveArgs)

  // Simulate dsh-agent-loop publishing Race-Won assistant-stream frames with callId2:
  // StreamingCodeEvolutionSession MUST NOT launch a duplicate improver fork!
  const toolCallBlock2 = { type: 'tool-call', id: callId2, name: 'run_code', arguments: improveArgsJson }
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'start', attemptId: 'att-2', revision: 1, turn: 2, step: 1 } })
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'chunk', attemptId: 'att-2', revision: 2, index: 0, time: Date.now(), chunk: { type: 'block-start', index: 0, blockType: 'tool-call' } } })
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'chunk', attemptId: 'att-2', revision: 3, index: 1, time: Date.now(), chunk: { type: 'tool-call-delta', index: 0, id: callId2, name: 'run_code', argumentsDelta: improveArgsJson } } })
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'chunk', attemptId: 'att-2', revision: 4, index: 2, time: Date.now(), chunk: { type: 'block-end', index: 0, block: toolCallBlock2 } } })
  const committed = session.append('assistant/message', { turn: 2, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'p', model: 'm' }, content: [toolCallBlock2] }) }, { surfaceOp: 'append' })
  agent.ctx.emit('session/event', session, committed)
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'end', attemptId: 'att-2', revision: 5, index: 3, outcome: { kind: 'committed', eventType: 'assistant/message', seq: committed.seq } } })

  const execResult2 = await executor.execute({
    agent,
    log: { turn: 2, step: 1 },
    signal: new AbortController().signal,
    calls: [toolCallBlock2],
  })
  assert.equal(execResult2.results[0].result.isError, false, JSON.stringify(execResult2.results[0].result))
  assert.equal(execResult2.results[0].result.value.result, 35)
  assert.deepEqual(improveCalls, ['multiStep'], 'Race-Path replay must reuse the speculative flight with zero duplicate subagent launches')
  const materialized2 = session.snapshotEvents().map(pluginRecordOf).filter(Boolean).filter(e => e.type === 'plugin:dsh-code-evolution/materialized').at(-1).data
  assert.equal(materialized2.handoff, true)
  assert.deepEqual(materialized2.improved, ['skills/multi_step.multiStep'])
})

test('denied or outraced speculative evolution flight aborts cleanly with zero disk writes and never cancels main agent flight', async t => {
  const { dir, service, executor, session, agent } = await setupEnv(t)
  const aborted = []
  const started = new Map()
  const releases = new Map()
  service.setDispatcher({
    name: 'abort-check-dispatcher',
    implement(input) {
      const name = input.declaration.name
      started.get(name)?.resolve()
      return new Promise((resolve, reject) => {
        input.signal.addEventListener('abort', () => {
          aborted.push(name)
          reject(new Error(`aborted:${name}`))
        }, { once: true })
        releases.get(name)?.promise.then(() => resolve({
          source: `export async function ${name}(): Promise<number> { return 42; }\n`,
          summary: `implemented ${name}`,
        }))
      })
    },
    async improve() { throw new Error('unused') },
  })
  for (const name of ['mainSkill', 'specSkill']) {
    started.set(name, Promise.withResolvers())
    releases.set(name, Promise.withResolvers())
  }

  // Main Agent starts streaming mainSkill via agent/assistant-stream
  const mainCode = '// @module skills/main_skill\ndeclare async function mainSkill(): Promise<number>;\n// === COMPOSITION ===\nreturn await mainSkill();'
  const mainArgsJson = JSON.stringify({ code: mainCode, description: 'main' })
  const mainCallId = ToolCallId('main-call-1')
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'start', attemptId: 'att-main', revision: 1, turn: 1, step: 1 } })
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'chunk', attemptId: 'att-main', revision: 2, index: 0, time: Date.now(), chunk: { type: 'tool-call-delta', index: 0, id: mainCallId, name: 'run_code', argumentsDelta: mainArgsJson } } })
  await started.get('mainSkill').promise

  // Concurrent speculative prewrite starts streaming specSkill
  const specCode = '// @module skills/spec_skill\ndeclare async function specSkill(): Promise<number>;\n// === COMPOSITION ===\nreturn await specSkill();'
  const specArgsJson = JSON.stringify({ code: specCode, description: 'spec' })
  const specCallId = ToolCallId('s1-prefetch-denied')
  const specStream = service.beginSpeculativeStream(agent, specCallId)
  specStream.push({ type: 'tool-call-delta', index: 0, id: ToolCallId('tmp'), name: 'run_code', argumentsDelta: specArgsJson })
  specStream.push({ type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('tmp'), name: 'run_code', arguments: specArgsJson } })
  specStream.complete({ code: specCode, description: 'spec' })
  await started.get('specSkill').promise

  // Now speculative candidate is denied/outraced -> abortSpeculativeStream!
  service.abortSpeculativeStream(specCallId, new Error('Denied by admission'))
  await Promise.resolve()
  assert.deepEqual(aborted, ['specSkill'], 'only speculative flight must abort; main flight must stay intact')

  // Verify zero disk writes for spec_skill
  const repoEntries = await readdir(join(dir, 'repo')).catch(() => [])
  assert.deepEqual(repoEntries, [])

  // Complete Main Agent's own flight & execute cleanly!
  releases.get('mainSkill').resolve()
  const mainCallBlock = { type: 'tool-call', id: mainCallId, name: 'run_code', arguments: mainArgsJson }
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'chunk', attemptId: 'att-main', revision: 3, index: 1, time: Date.now(), chunk: { type: 'block-end', index: 0, block: mainCallBlock } } })
  const committed = session.append('assistant/message', { turn: 1, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'p', model: 'm' }, content: [mainCallBlock] }) }, { surfaceOp: 'append' })
  agent.ctx.emit('session/event', session, committed)
  agent.ctx.emit('agent/assistant-stream', { agent, frame: { type: 'end', attemptId: 'att-main', revision: 4, index: 2, outcome: { kind: 'committed', eventType: 'assistant/message', seq: committed.seq } } })

  const result = await executor.execute({ agent, log: { turn: 1, step: 1 }, signal: new AbortController().signal, calls: [mainCallBlock] })
  assert.equal(result.results[0].result.value.result, 42)
  const mods = await service.listModules()
  assert.deepEqual(mods.map(m => m.modulePath), ['skills/main_skill'])
})
