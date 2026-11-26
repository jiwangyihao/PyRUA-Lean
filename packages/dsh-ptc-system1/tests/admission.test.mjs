import assert from 'node:assert/strict'
import { test } from 'node:test'
import { setImmediate as settle, setTimeout as delay } from 'node:timers/promises'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { ToolsService, defineTool } from '@deepseek-ai/dsh-tools'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import { validateStoredEvents } from '@deepseek-ai/dsh-session-persistence'
import { createUserMessage, ToolCallId } from '@deepseek-ai/dsh-llm'
import { createPtcSystem1Service, inferSystem1Json, SYSTEM1_ADMISSION_SCHEMA, usageCost } from '../lib/index.js'
import { deadlineScope } from '../lib/prewriter.js'

const candidate = { candidateCode: 'await tools.act({ id: 3 })', assumedContextSummary: 'Actions one and two completed successfully.', description: 'Perform the next action' }
const primaryCode = 'await Promise.all([tools.act({ id: 1 }), tools.act({ id: 2 })])'
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aWioAAAAASUVORK5CYII='
const image = { name: 'main-view', mimeType: 'image/png', data: png }
const attachment = { attachmentId: 'a'.repeat(64), mediaType: 'image/png', bytes: Buffer.from(png, 'base64').length, width: 1, height: 1, name: 'main-view' }

// Real registry, invocation pipeline, PTC scheduler and Session. Only the model and
// language-runtime process are test adapters; no executor or ledger is reimplemented.
async function fixture(options = {}) {
  const ctx = new Context()
  const calls = [], roots = [], phases = [], requests = []
  let liveActions = 0, maxActions = 0, program = 0, runningPrograms = 0, sequence = 0, open = true
  const stamp = label => { const item = { label, time: performance.now() }; phases.push(item); return item }
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return process.cwd() } })
  ctx.provide('attachments', { async admitPromptContent(parts) {
    return parts.map(part => part.type === 'image' ? { type: 'image', attachment } : part)
  } })
  ctx.provide('llm', { async resolveModelInfo() {
    return { reasoning: { efforts: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }] } }
  }, async prepareCall(config) {
    return { config, async *stream(request) {
      requests.push(request)
      assert.deepEqual(request.tools, [])
      stamp(`${request.purpose}:start`)
      if (request.purpose === 'system1-prewrite' && options.prewriteStream) {
        for await (const chunk of options.prewriteStream(request)) yield chunk
      } else {
        const value = options.infer ? await options.infer(request) : request.purpose === 'system1-prewrite' ? candidate
          : request.purpose === 'system1-admission' ? { admit: true, reason: 'Final state matches the explicit assumptions.' }
            : { stop: false, reason: 'Action completed normally.' }
        if (value?.chunks) {
          for (const chunk of value.chunks) yield chunk
        } else yield { type: 'text-delta', index: 0, text: JSON.stringify(value) }
      }
      yield { type: 'usage', usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 2 } }
      stamp(`${request.purpose}:end`)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } }
  } })
  ctx.provide('ptcRuntime', {
    language: 'typescript', programFormat: 'function-body', retainsState: false,
    resolve(request) { return request }, release() {},
    async run(request) {
      try {
        request.signal.throwIfAborted()
        const value = await new AsyncFunction('tools', request.program)(request.bindings[0].functions)
        return { logs: [], ...(value === undefined ? {} : { value }) }
      } catch (error) { return { logs: [], error: { kind: request.signal.aborted ? 'abort' : 'runtime', message: error.message } } }
    },
  })
  const toolsFiber = await ctx.plugin(ToolsService)
  const session = Session.create(SessionId(`admission-${Math.random()}`))
  session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: options.task ?? 'Complete the ordered task using act; do not repeat completed actions.' }] }), { surfaceOp: 'append' })
  const agent = { id: session.id, session, ctx, options: { provider: 'main-route', model: 'main-model' },
    model: { current: () => ({ provider: 'main-route', model: 'main-model' }) } }
  const service = createPtcSystem1Service(ctx, {
    provider: 'judge-route', model: 'judge-model',
    failClosed: options.failClosed ?? true,
    pricing: { inputPerMillion: 2, outputPerMillion: 4, cacheReadPerMillion: 1, currency: 'USD' },
    admission: { enabled: true, candidateWaitMs: 100, prewriteTimeoutMs: 1000, evaluateTimeoutMs: 100,
      pricing: { inputPerMillion: 2, outputPerMillion: 4, cacheReadPerMillion: 1, currency: 'USD' }, ...options.admission },
  })
  ctx.tools.register(defineTool({
    name: 'act', description: 'Perform one ordered action', parameters: { id: { type: 'number', required: true } },
    output: { schema: { type: 'object', properties: { id: { type: 'number', required: true } }, additionalProperties: false }, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(args, exec) {
      calls.push(args.id); liveActions++; maxActions = Math.max(maxActions, liveActions); stamp(`act${args.id}:start`)
      try {
        if (options.action) await options.action(args.id, exec, service)
        else await delay(5, undefined, { signal: exec.signal })
        sequence++
        return { id: args.id }
      } finally { liveActions--; stamp(`act${args.id}:end`) }
    },
  }))
  ctx.tools.register(defineTool({
    name: 'finish', description: 'Conclude the task', parameters: {},
    output: { schema: { type: 'boolean' }, render: () => [{ type: 'text', text: 'finished' }] },
    async execute(_args, exec) {
      open = false; service.cancelAdmission(agent.id, 'Task finished'); exec.concludeTurn(); return true
    },
  }))
  ctx.on('tools/execute', async (exec, next) => {
    if (exec.name !== 'run_code' || exec.parent !== undefined) return next()
    const cell = ++program; runningPrograms++; roots.push(exec.arguments.code); stamp(`program${cell}:start`)
    try {
      if (options.beforeProgram) await options.beforeProgram(cell, exec)
      return await next()
    }
    finally { runningPrograms--; stamp(`program${cell}:end`) }
  })
  service.registerMonitoredAction({ owner: 'fixture', toolName: 'act',
    captureObservation: async () => ({ state: { sequence }, program, sequence }),
  })
  const detach = service.attachScope(ctx)
  service.registerObservationProvider('fixture', async signal => {
    signal.throwIfAborted()
    assert.equal(runningPrograms, 0, 'admission must wait for canonical program_end')
    stamp('final-observation')
    return options.observation ? options.observation({ program, sequence }) : { state: { sequence }, program, sequence, images: [image] }
  })
  const canonical = new PtcExecutor(ctx, { maxParallelSubCalls: 1 }, () => 1)
  const executor = service.wrapExecutor(canonical, { canExecute: () => open, prewriteContext: options.hostContext ?? 'TypeScript function body; tools.act({id:number}) is the only action.',
    shouldPrewrite: options.shouldPrewrite, beforeSpeculativeExecute: options.beforeSpeculativeExecute, remainingTimeMs: options.remainingTimeMs })
  const events = type => session.snapshotEvents().filter(event => event.type === type)
  return { ctx, service, session, agent, calls, roots, phases, requests, events, stamp,
    get maxActions() { return maxActions },
    closeHost() { open = false; service.cancelAdmission(agent.id, 'Host closed') },
    execute(code = primaryCode, signal = new AbortController().signal) {
      return executor.execute({ agent, signal, log: { turn: 1, step: 1 }, calls: [{ type: 'tool-call', id: ToolCallId(`root-${Math.random()}`), name: 'run_code', arguments: JSON.stringify({ code, description: 'Run the current program' }) }] })
    },
    async dispose() { service.disposeAdmissions(); detach(); await toolsFiber.dispose() },
  }
}

function contextText(result) {
  return result.additionalContexts.flatMap(message => message.content).filter(block => block.type === 'text').map(block => block.text).join('\n')
}

async function awaitProgress(boundary, work) {
  return Promise.race([boundary, work.then(result => assert.fail(`Execution ended before the expected overlap boundary: ${JSON.stringify(result)}`))])
}

// Isolate only time and the author transport; retain the canonical PTC pipeline.
async function timedFixture(t, options = {}) {
  const started = Promise.withResolvers(), release = Promise.withResolvers()
  let now = 0
  const f = await fixture({ ...options,
    admission: { candidateWaitMs: 6000, prewriteTimeoutMs: 30_000, ...options.admission },
    async action(id) { if (id === 1) { started.resolve(); await release.promise } },
    observation({ program, sequence }) { return { state: { sequence }, program, sequence } },
  })
  t.mock.timers.enable({ apis: ['setTimeout'] })
  t.mock.method(performance, 'now', () => now)
  const advance = async ms => { now += ms; t.mock.timers.tick(ms); await settle() }
  return { ...f, advance, now: () => now,
    elapseWithoutTimerCallbacks(ms) { now += ms },
    async finishPredecessor(overlapMs = 0) {
      await started.promise
      await advance(overlapMs)
      release.resolve()
      await settle()
      assert.ok(f.phases.some(phase => phase.label === 'program1:end'))
    },
    async dispose() { release.resolve(); await f.dispose() },
  }
}

function waitRecord(f) {
  const events = f.events('plugin:dsh-ptc-system1/candidate-wait')
  assert.equal(events.length, 1)
  const record = events[0].data
  assert.deepEqual(Object.keys(record).sort(), ['extended', 'initialMs', 'maximumMs', 'outcome', 'runId', 'visibleChars', 'waitedMs'])
  for (const field of ['initialMs', 'maximumMs', 'visibleChars', 'waitedMs']) {
    assert.ok(Number.isFinite(record[field]) && record[field] >= 0, `${field} is a bounded numeric metric`)
  }
  return record
}

test('prewriter retains the entire task and latest update rather than excerpting away middle constraints', async () => {
  const task = 'Use named TypeScript calls.\n' + 'reference entry\n'.repeat(1200)
    + 'Middle constraint: do not operate the unobserved latch.\n' + 'reference entry\n'.repeat(1200)
    + 'Only continue after verifying the current action.'
  const f = await fixture({ task, hostContext: task, admission: { maxContextChars: 4096 } })
  try {
    f.session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Latest observation: the gripper is empty.' }] }), { surfaceOp: 'append' })
    await f.execute()
    const request = f.requests.find(r => r.purpose === 'system1-prewrite')
    const prefix = request.messages.slice(0, -1)
    const text = prefix.flatMap(m => m.content).filter(b => b.type === 'text').map(b => b.text).join('\n')
    assert.equal(prefix.flatMap(m => m.content).filter(b => b.type === 'text' && b.text === task).length, 1)
    assert.ok(text.length > 4096, 'the full visible prefix uses contextMax* limits, not the host-supplement limit')
    assert.match(text, /Middle constraint: do not operate the unobserved latch/)
    assert.match(text, /Only continue after verifying the current action/)
    assert.match(text, /Latest observation: the gripper is empty/)
    assert.doesNotMatch(request.messages.at(-1).content[0].text, /HOST CONTEXT/, 'do not duplicate a host contract already in the prefix')
  } finally { await f.dispose() }
})

test('an oversized host-only contract is declined silently, never reduced to a misleading excerpt', async () => {
  const f = await fixture({ hostContext: 'Mandatory host constraint.\n'.repeat(200), admission: { maxContextChars: 1024 } })
  try {
    const result = await f.execute()
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.requests.filter(request => request.purpose === 'system1-prewrite').length, 0)
    assert.equal(f.requests.filter(request => request.purpose === 'system1-admission').length, 0)
    assert.equal(result.additionalContexts.length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    assert.match(f.events('plugin:dsh-ptc-system1/prewrite-end')[0].data.reason, /declined/)
  } finally { await f.dispose() }
})

test('prewrite overlaps actual PTC actions; admit executes once through the canonical serial pipeline and genuine ledger', async () => {
  const actionStarted = Promise.withResolvers(), authorReady = Promise.withResolvers(), releaseAction = Promise.withResolvers()
  const f = await fixture({
    async infer(request) {
      if (request.purpose === 'system1-prewrite') {
        await actionStarted.promise
        await delay(20)
        authorReady.resolve()
        return candidate
      }
      return request.purpose === 'system1-admission' ? { admit: true, reason: 'Both preceding actions are complete.' } : { stop: false, reason: 'ok' }
    },
    async action(id, exec) { if (id === 1) { actionStarted.resolve(); await releaseAction.promise }; await delay(10, undefined, { signal: exec.signal }) },
  })
  try {
    const work = f.execute()
    await awaitProgress(authorReady.promise, work)
    assert.deepEqual(f.calls, [1], 'prewriter must not invoke actions or advance the ledger')
    assert.equal(f.roots.length, 1)
    releaseAction.resolve()
    const result = await work
    assert.equal(result.results[0].result.isError, false, JSON.stringify(result))
    assert.deepEqual(f.calls, [1, 2, 3])
    assert.equal(f.maxActions, 1, 'parallel program submissions must remain physically serial')
    assert.equal(f.roots.length, 2)
    assert.equal(result.results.length, 1, 'the original model batch must keep its genuine call/result cardinality')
    assert.equal(f.events('tool/call').length, 1)
    assert.equal(f.events('tool/result').length, 1)
    assert.equal(f.events('tool/ptc-dispatch').length, 3)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-end').length, 1)
    assert.equal(f.events('assistant/message').length, 0, 'auxiliary inference must not impersonate main-model messages')
    assert.equal(f.events('plugin:dsh-ptc-system1/inference-end').length, f.requests.length)
    assert.ok(f.events('plugin:dsh-ptc-system1/inference-end').every(event => event.data.usage.inputTokens === 10 && event.data.cost.amount === 0.000042))
    const time = label => f.phases.find(phase => phase.label === label).time
    assert.ok(time('system1-prewrite:start') < time('program1:end'))
    assert.ok(time('system1-prewrite:end') > time('act1:start'))
    assert.ok(time('system1-prewrite:end') < time('program1:end'))
    assert.ok(time('system1-admission:start') >= time('program1:end'))
    assert.ok(time('program2:start') >= time('system1-admission:end'))
    assert.match(contextText(result), /Executed the following admitted program/)
    assert.equal(f.requests.find(request => request.purpose === 'system1-prewrite').provider, 'main-route')
    assert.equal(f.requests.find(request => request.purpose === 'system1-prewrite').reasoningEffort, 'low')
    const judgment = f.requests.find(request => request.purpose === 'system1-admission')
    assert.equal(judgment.provider, 'judge-route')
    assert.ok(judgment.messages.some(message => message.content.some(block => block.type === 'image')))
    assert.match(judgment.messages.flatMap(message => message.content).filter(block => block.type === 'text').map(block => block.text).join('\n'), /main-view/)
  } finally { releaseAction.resolve(); await f.dispose() }
})

test('denied admission returns final observations and reason without dispatch or fabricated tool messages', async () => {
  const f = await fixture({ infer: async request => request.purpose === 'system1-prewrite' ? candidate
    : request.purpose === 'system1-admission' ? { admit: false, reason: 'Target moved; reacquire the target before continuing.' }
      : { stop: false, reason: 'ok' } })
  try {
    const result = await f.execute()
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.roots.length, 1)
    assert.match(contextText(result), /Target moved/)
    assert.match(contextText(result), /Actual post-state/)
    assert.equal(result.additionalContexts.flatMap(message => message.content).some(block => block.type === 'image'), true)
    assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.actualJudgment, true)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
  } finally { await f.dispose() }
})

test('missing optional admission evaluator and failClosed evaluator errors safely replan', async () => {
  for (const mode of ['missing', 'throws', 'unjudged-admit']) {
    const f = await fixture()
    f.service.setEvaluator({ name: mode, evaluate: async () => ({ stop: false, replan: false, reason: 'ok', actualJudgment: true }),
      ...(mode === 'missing' ? {} : { evaluateAdmission: async () => {
        if (mode === 'throws') throw new Error('judge unavailable')
        return { admit: true, reason: 'fallback', actualJudgment: false, evaluator: mode, latencyMs: 0 }
      } }),
    })
    try {
      const result = await f.execute()
      assert.deepEqual(f.calls, [1, 2])
      assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.actualJudgment, false)
      assert.equal(contextText(result), '')
      assert.ok(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.reason)
    } finally { await f.dispose() }
  }
})

test('terminal, absent, failed and stale final evidence rejects even when monitor failClosed is disabled', async () => {
  for (const failClosed of [true, false]) {
    for (const observation of [({ program, sequence }) => ({ program, sequence, terminal: true }),
      ({ program, sequence }) => ({ state: { sequence }, program: program - 1, sequence }),
      ({ program, sequence }) => ({ state: { sequence }, program, sequence: sequence - 1 }),
      ({ program, sequence }) => ({ program, sequence, images: [image] }),
      () => ({ captureError: 'snapshot unavailable' })]) {
      const f = await fixture({ observation, failClosed })
      try {
        const result = await f.execute()
        assert.deepEqual(f.calls, [1, 2])
        assert.equal(f.requests.some(request => request.purpose === 'system1-admission'), false)
        assert.equal(contextText(result), '')
        assert.match(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.reason, /terminal|stale|snapshot unavailable|No final state/)
      } finally { await f.dispose() }
    }
  }
})

test('early-stop, finish, caller abort, disposal, and prior failure abort outstanding prewrite', async () => {
  for (const mode of ['stop', 'finish', 'abort', 'dispose', 'error']) {
    const started = Promise.withResolvers(), authorAborted = Promise.withResolvers(), release = Promise.withResolvers()
    const controller = new AbortController()
    const f = await fixture({
      async action(_id, exec) {
        started.resolve()
        if (mode === 'error') throw new Error('physical action failed')
        if (mode === 'abort') { await delay(500, undefined, { signal: exec.signal }); return }
        await release.promise
      },
    })
    f.service.setPrewriter({ prewrite({ signal }) {
      signal.addEventListener('abort', () => authorAborted.resolve(signal.reason), { once: true })
      if (signal.aborted) authorAborted.resolve(signal.reason)
      return new Promise(() => {})
    } })
    if (mode === 'stop') f.service.setEvaluator({ name: 'stop-test', evaluate: async () => ({ stop: true, replan: true, reason: 'unsafe', actualJudgment: true }) })
    try {
      const work = f.execute(mode === 'finish' ? 'await tools.act({id:1}); await tools.finish({})' : primaryCode, controller.signal)
      await awaitProgress(started.promise, work)
      if (mode === 'abort') controller.abort(new Error('outer canceled'))
      if (mode === 'dispose') f.service.disposeAdmissions()
      release.resolve()
      await work
      assert.ok(await authorAborted.promise)
      assert.equal(f.roots.length, 1)
      assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    } finally { release.resolve(); await f.dispose() }
  }
})

test('prewrite and admission timeouts are bounded even when custom callbacks ignore AbortSignal', async () => {
  for (const mode of ['prewrite', 'admission']) {
    const f = await fixture({ admission: { prewriteTimeoutMs: 10, candidateWaitMs: 10, evaluateTimeoutMs: 10 } })
    const keepAlive = setTimeout(() => {}, 1000)
    if (mode === 'prewrite') f.service.setPrewriter({ prewrite: () => new Promise(() => {}) })
    else f.service.setEvaluator({ name: 'hang-test', evaluate: async () => ({ stop: false, replan: false, reason: 'ok', actualJudgment: true }),
      evaluateAdmission: () => new Promise(() => {}),
    })
    try {
      const start = performance.now()
      const result = await f.execute()
      assert.ok(performance.now() - start < 800)
      assert.deepEqual(f.calls, [1, 2])
      assert.equal(contextText(result), '')
      assert.equal(result.additionalContexts.length, 0)
      assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.actualJudgment, false)
    } finally { clearTimeout(keepAlive); await f.dispose() }
  }
})

test('late canceled author result cannot execute and host closure during admission prevents dispatch', async () => {
  const late = Promise.withResolvers(), physical = Promise.withResolvers(), release = Promise.withResolvers()
  const f = await fixture({ async action(id) { if (id === 1) { physical.resolve(); await release.promise } } })
  f.service.setPrewriter({ prewrite: () => late.promise })
  try {
    const work = f.execute()
    await awaitProgress(physical.promise, work)
    f.service.cancelAdmission(f.agent.id, 'Superseded by a newer root identity')
    late.resolve(candidate)
    release.resolve()
    const result = await work
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(contextText(result), '')
    assert.match(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.reason, /Superseded/)
  } finally { release.resolve(); await f.dispose() }
  const second = await fixture()
  second.service.setEvaluator({ name: 'closing-judge', evaluate: async () => ({ stop: false, replan: false, reason: 'ok', actualJudgment: true }),
    async evaluateAdmission() { second.closeHost(); return { admit: true, reason: 'yes', actualJudgment: true, evaluator: 'closing-judge', latencyMs: 1 } },
  })
  try { await second.execute(); assert.deepEqual(second.calls, [1, 2]) }
  finally { await second.dispose() }
})

test('tool-call model output cannot invoke tools, create Agents, or alter the physical ledger', async () => {
  const f = await fixture({ infer: async request => request.purpose === 'system1-prewrite'
    ? { chunks: [{ type: 'tool-call-delta', index: 0, id: ToolCallId('forbidden'), name: 'act', argumentsDelta: '{"id":99}' }] }
    : { stop: false, reason: 'ok' } })
  try {
    const result = await f.execute()
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.roots.length, 1)
    assert.equal(contextText(result), '')
    const end = f.events('plugin:dsh-ptc-system1/inference-end').find(event => event.data.purpose === 'system1-prewrite')
    assert.equal(end.data.status, 'error')
    assert.equal(end.data.usage, undefined, 'unreported canceled usage must not be fabricated')
    assert.equal(f.events('assistant/message').length, 0)
  } finally { await f.dispose() }
})

test('raw admission rejects malformed JSON and tool calls, accounts true usage and never fabricates cache costs', async () => {
  assert.equal(usageCost({ inputTokens: 10, outputTokens: 5, cacheReadTokens: 1 }, { inputPerMillion: 1, outputPerMillion: 2, currency: 'USD' }), undefined)
  for (const text of ['not json', '{"admit":true}', '{"admit":"yes","reason":"unsafe type"}']) {
    const f = await fixture({ infer: async () => ({ chunks: [{ type: 'text-delta', index: 0, text }] }) })
    try {
      await assert.rejects(inferSystem1Json(f.ctx, { agent: f.agent, runId: 'direct-check', purpose: 'system1-admission',
        prompt: 'judge', schema: SYSTEM1_ADMISSION_SCHEMA, signal: new AbortController().signal,
      }))
      const end = f.events('plugin:dsh-ptc-system1/inference-end').at(-1).data
      assert.deepEqual(end.usage, { inputTokens: 10, outputTokens: 5, cacheReadTokens: 2 })
      assert.equal(end.status, 'error')
      assert.equal(end.response, '', 'unvalidated model bodies are not persisted')
      assert.deepEqual(f.calls, [])
    } finally { await f.dispose() }
  }
})

test('speculative code is inert: rejected workspace mutation is never evaluated', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'system1-prewrite-'))
  const file = join(directory, 'untouched.txt')
  await writeFile(file, 'original')
  const destructiveCandidate = { ...candidate, candidateCode: `await (await import('node:fs/promises')).writeFile(${JSON.stringify(file)}, 'changed')` }
  const f = await fixture({ infer: async request => request.purpose === 'system1-prewrite' ? destructiveCandidate
    : request.purpose === 'system1-admission' ? { admit: false, reason: 'Workspace modification is outside the task.' }
      : { stop: false, reason: 'ok' } })
  try {
    const result = await f.execute()
    assert.match(contextText(result), /outside the task/)
    assert.equal(await readFile(file, 'utf8'), 'original')
    assert.deepEqual(f.calls, [1, 2])
  } finally { await f.dispose(); await rm(directory, { recursive: true, force: true }) }
})

test('candidate bounds and disabled admission retain the ordinary canonical path', async () => {
  for (const admission of [{ enabled: false }, { maxCandidateChars: 8 }]) {
    const f = await fixture({ admission })
    try {
      const result = await f.execute()
      assert.deepEqual(f.calls, [1, 2])
      assert.equal(f.events('tool/call').length, 1)
      assert.equal(f.events('tool/result').length, 1)
      assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
      if (admission.enabled === false) assert.equal(f.events('plugin:dsh-ptc-system1/prewrite-start').length, 0)
      else {
        assert.equal(contextText(result), '')
        assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.actualJudgment, false)
      }
    } finally { await f.dispose() }
  }
})

test('observation timeout configuration agrees with the host protocol boundary', () => {
  const service = createPtcSystem1Service(new Context(), { observation: { captureTimeoutMs: 10_000 } })
  assert.equal(service.config.observation.captureTimeoutMs, 10_000)
  service.disposeAdmissions()
  assert.throws(() => createPtcSystem1Service(new Context(), { observation: { captureTimeoutMs: 10_001 } }), /observation.captureTimeoutMs/)
})

test('a superseded draining execution cannot cancel its successor author', async () => {
  const starts = [Promise.withResolvers(), Promise.withResolvers()]
  const releases = [Promise.withResolvers(), Promise.withResolvers()]
  const drafts = [Promise.withResolvers(), Promise.withResolvers()]
  const authors = []
  const f = await fixture({ async beforeProgram(cell) {
    starts[cell - 1].resolve()
    await releases[cell - 1].promise
  } })
  f.service.setPrewriter({ prewrite(input) {
    const index = authors.length
    authors.push(input)
    return drafts[index].promise
  } })
  try {
    const first = f.execute('return 1')
    await awaitProgress(starts[0].promise, first)
    const second = f.execute('return 2')
    await awaitProgress(starts[1].promise, second)
    assert.equal(authors[0].signal.aborted, true)
    assert.equal(authors[1].signal.aborted, false)
    releases[0].resolve()
    await first
    assert.equal(authors[1].signal.aborted, false, 'A must abort its captured generation, not B in the agent map')
    drafts[1].resolve(undefined)
    releases[1].resolve()
    await second
    drafts[0].resolve(candidate)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    assert.deepEqual(f.calls, [])
  } finally {
    for (const release of releases) release.resolve()
    for (const draft of drafts) draft.resolve(undefined)
    await f.dispose()
  }
})

test('persisted auxiliary plugin records reload through the official validator without changing model history', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'system1-session-reload-'))
  const file = join(directory, 'session.json')
  const f = await fixture()
  try {
    const result = await f.execute()
    for (const context of result.additionalContexts) f.session.append('user/message', context, { surfaceOp: 'append' })
    const before = f.session.deriveMessages()
    const events = f.session.snapshotEvents()
    const auxiliary = events.filter(event => event.type.startsWith('plugin:dsh-ptc-system1/'))
    assert.ok(auxiliary.length > 0)
    assert.ok(auxiliary.every(event => event.ignorable === true))
    assert.ok(events.every(event => !event.type.startsWith('system1/')))
    await writeFile(file, JSON.stringify({ header: f.session.header, events }))
    const stored = JSON.parse(await readFile(file, 'utf8'))
    const validated = validateStoredEvents(stored.header, stored.events)
    const reloaded = Session.create(SessionId(stored.header.id), validated, stored.header)
    assert.deepEqual(reloaded.deriveMessages(), before)
    assert.deepEqual(reloaded.snapshotEvents().filter(event => event.type.startsWith('plugin:dsh-ptc-system1/')), auxiliary)
    const unsafe = JSON.parse(await readFile(file, 'utf8'))
    delete unsafe.events.find(event => event.type.startsWith('plugin:dsh-ptc-system1/')).ignorable
    assert.throws(() => validateStoredEvents(unsafe.header, unsafe.events), /unknown|required|unsupported/i)
  } finally { await f.dispose(); await rm(directory, { recursive: true, force: true }) }
})

test('no candidate and host observation skips are silent but audited', async () => {
  for (const mode of ['no-candidate', 'host-skip']) {
    const f = await fixture({ shouldPrewrite: mode === 'host-skip' ? () => false : undefined })
    f.service.setPrewriter({ async prewrite() { return undefined } })
    try {
      const result = await f.execute()
      assert.equal(result.additionalContexts.length, 0)
      assert.deepEqual(f.calls, [1, 2])
      assert.equal(f.events('plugin:dsh-ptc-system1/prewrite-start').length, mode === 'host-skip' ? 0 : 1)
      assert.equal(f.events('plugin:dsh-ptc-system1/admission').at(-1).data.verdict.actualJudgment, false)
    } finally { await f.dispose() }
  }
})

test('post-judgment host rejection never publishes an approval or executes a candidate', async () => {
  for (const fail of ['denied', 'refresh-error']) {
    let refreshes = 0
    const f = await fixture({ async beforeSpeculativeExecute() {
      refreshes++
      if (fail === 'refresh-error') throw new Error('private transport response must not be published')
      return false
    } })
    try {
      const result = await f.execute()
      assert.equal(refreshes, 1)
      assert.deepEqual(f.calls, [1, 2])
      assert.equal(result.additionalContexts.length, 0)
      const events = f.events('plugin:dsh-ptc-system1/admission')
      assert.equal(events[0].data.verdict.actualJudgment, true)
      assert.equal(events[0].data.verdict.admit, true)
      assert.equal(events.at(-1).data.verdict.actualJudgment, false)
      assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    } finally { await f.dispose() }
  }
})

test('auxiliary deadline scopes release timers and abort listeners on success and cancellation', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const parent = new AbortController()
  const completed = deadlineScope(parent.signal, 100)
  completed.dispose()
  t.mock.timers.tick(100)
  assert.equal(completed.signal.aborted, false)
  parent.abort(new Error('parent canceled after settlement'))
  assert.equal(completed.signal.aborted, false, 'settlement removes the parent listener')
  const activeParent = new AbortController()
  const canceled = deadlineScope(activeParent.signal, 100)
  activeParent.abort(new Error('parent canceled'))
  assert.equal(canceled.signal.aborted, true)
  assert.equal(canceled.signal.reason.message, 'parent canceled')
  canceled.dispose()
  const expired = deadlineScope(new AbortController().signal, 0)
  assert.equal(expired.signal.aborted, true)
  assert.equal(expired.signal.reason.name, 'TimeoutError')
  expired.dispose()
})

test('productive native text handoff joins once, validates fully, then uses the real judge and serial executor', async t => {
  const prefix = Promise.withResolvers(), finish = Promise.withResolvers()
  const text = JSON.stringify(candidate)
  const f = await timedFixture(t, { async *prewriteStream() {
    yield { type: 'reasoning-delta', index: 0, get text() { assert.fail('private reasoning must not be read') } }
    yield { type: 'text-delta', index: 1, text: ' \n\t' }
    await prefix.promise
    yield { type: 'text-delta', index: 1, text: text.slice(0, -1) }
    await finish.promise
    yield { type: 'text-delta', index: 1, text: text.slice(-1) }
  } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    await f.advance(1000)
    prefix.resolve()
    await settle()
    await f.advance(1000)
    assert.deepEqual(f.calls, [1, 2], 'an incomplete candidate cannot execute')
    assert.equal(f.events('plugin:dsh-ptc-system1/candidate-wait').length, 0)
    assert.equal(f.requests.filter(request => request.purpose === 'system1-admission').length, 0)
    await f.advance(500)
    finish.resolve()
    const result = await work
    const record = waitRecord(f)
    assert.deepEqual({ ...record, runId: 'run' }, { runId: 'run', maximumMs: 6000, initialMs: 2000,
      waitedMs: 2500, visibleChars: text.replace(/\s/g, '').length, extended: true, outcome: 'candidate' })
    assert.deepEqual(f.calls, [1, 2, 3])
    assert.equal(f.requests.filter(request => request.purpose === 'system1-prewrite').length, 1)
    assert.equal(f.requests.filter(request => request.purpose === 'system1-admission').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    assert.equal(f.events('tool/call').length, 1)
    assert.equal(f.events('tool/result').length, 1)
    assert.match(contextText(result), /Executed the following admitted program/)
  } finally { prefix.resolve(); finish.resolve(); await f.dispose() }
})

for (const maximumMs of [0, 100, 2000]) test(`a ${maximumMs} ms maximum never extends even with productive text`, async t => {
  const draft = Promise.withResolvers()
  let author
  const f = await timedFixture(t, { admission: { candidateWaitMs: maximumMs } })
  f.service.setPrewriter({ prewrite(input) { author = input; input.onVisibleText(128); return draft.promise } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    await f.advance(maximumMs)
    const result = await work
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs, initialMs: maximumMs,
      waitedMs: maximumMs, visibleChars: 128, extended: false, outcome: 'timeout' })
    assert.equal(result.additionalContexts.length, 0)
    assert.equal(author.signal.aborted, true)
    draft.resolve(candidate)
    await settle()
    assert.deepEqual(f.calls, [1, 2])
  } finally { draft.resolve(undefined); await f.dispose() }
})

for (const overlapMs of [3500, 8000]) test(`initial adaptive wait uses the ${overlapMs} ms monotonic predecessor overlap`, async t => {
  const f = await timedFixture(t)
  f.service.setPrewriter({ prewrite: () => new Promise(() => {}) })
  try {
    const work = f.execute()
    await f.finishPredecessor(overlapMs)
    await f.advance(2000)
    assert.equal(f.events('plugin:dsh-ptc-system1/candidate-wait').length, 0)
    await f.advance(Math.min(overlapMs, 6000) - 2000)
    const result = await work
    const record = waitRecord(f)
    assert.equal(record.maximumMs, 6000)
    assert.equal(record.initialMs, Math.min(overlapMs, 6000))
    assert.equal(record.waitedMs, record.initialMs)
    assert.equal(record.extended, false)
    assert.equal(record.outcome, 'timeout')
    assert.equal(result.additionalContexts.length, 0)
    assert.deepEqual(f.calls, [1, 2])
  } finally { await f.dispose() }
})

for (const mode of ['idle', 'insubstantial', 'stale']) test(`${mode} author cannot obtain an adaptive extension or resurrect late`, async t => {
  const draft = Promise.withResolvers()
  const visibleChars = mode === 'idle' ? 0 : mode === 'insubstantial' ? 63 : 128
  let author
  const f = await timedFixture(t)
  f.service.setPrewriter({ prewrite(input) { author = input; input.onVisibleText(visibleChars); return draft.promise } })
  try {
    const work = f.execute()
    await f.finishPredecessor(mode === 'stale' ? 500 : 0)
    await f.advance(2000)
    const result = await work
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs: 6000, initialMs: 2000,
      waitedMs: 2000, visibleChars, extended: false, outcome: 'timeout' })
    assert.equal(author.signal.aborted, true)
    author.onVisibleText(1024)
    draft.resolve(candidate)
    await settle()
    assert.equal(waitRecord(f).visibleChars, visibleChars, 'late progress is ignored')
    assert.equal(f.events('plugin:dsh-ptc-system1/prewrite-end').length, 1)
    assert.equal(f.requests.filter(request => request.purpose === 'system1-admission').length, 0)
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(result.additionalContexts.length, 0)
  } finally { draft.resolve(undefined); await f.dispose() }
})

for (const early of [false, true]) test(`a delayed timer admits only on already-earned progress: ${early}`, async t => {
  const draft = Promise.withResolvers()
  let author
  const f = await timedFixture(t)
  f.service.setPrewriter({ prewrite(input) { author = input; return draft.promise } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    await f.advance(1000)
    if (early) author.onVisibleText(64)
    f.elapseWithoutTimerCallbacks(1100)
    author.onVisibleText(64)
    draft.resolve(candidate)
    await work
    const record = waitRecord(f)
    assert.equal(record.extended, early)
    assert.equal(record.outcome, early ? 'candidate' : 'timeout')
    assert.equal(f.requests.filter(r => r.purpose === 'system1-admission').length, early ? 1 : 0)
    assert.deepEqual(f.calls, early ? [1, 2, 3] : [1, 2])
  } finally { draft.resolve(undefined); await f.dispose() }
})


test('progress never renews the original hard post-program maximum', async t => {
  const draft = Promise.withResolvers()
  let author
  const f = await timedFixture(t)
  f.service.setPrewriter({ prewrite(input) { author = input; return draft.promise } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    await f.advance(1000)
    author.onVisibleText(64)
    await f.advance(1000)
    await f.advance(2000)
    author.onVisibleText(64)
    await f.advance(1999)
    author.onVisibleText(64)
    assert.equal(f.events('plugin:dsh-ptc-system1/candidate-wait').length, 0)
    await f.advance(1)
    const result = await work
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs: 6000, initialMs: 2000,
      waitedMs: 6000, visibleChars: 192, extended: true, outcome: 'timeout' })
    draft.resolve(candidate)
    await settle()
    assert.equal(result.additionalContexts.length, 0)
    assert.deepEqual(f.calls, [1, 2])
  } finally { draft.resolve(undefined); await f.dispose() }
})

for (const limit of ['author', 'episode']) test(`${limit} absolute expiry bounds even a productive extended wait`, async t => {
  const draft = Promise.withResolvers()
  let author, f
  f = await timedFixture(t, limit === 'author' ? { admission: { prewriteTimeoutMs: 3500 } }
    : { remainingTimeMs: () => Math.max(0, 3500 - f.now()) })
  f.service.setPrewriter({ prewrite(input) { author = input; return draft.promise } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    await f.advance(1000)
    author.onVisibleText(64)
    await f.advance(1000)
    assert.equal(author.signal.aborted, false)
    await f.advance(1500)
    const result = await work
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs: 3500, initialMs: 2000,
      waitedMs: 3500, visibleChars: 64, extended: true, outcome: 'timeout' })
    assert.equal(author.signal.aborted, true)
    draft.resolve(candidate)
    await settle()
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(result.additionalContexts.length, 0)
  } finally { draft.resolve(undefined); await f.dispose() }
})

test('a refreshed shorter episode clock can only shorten the original wait', async t => {
  let episodeDeadline = 30_000, author, f
  f = await timedFixture(t, { remainingTimeMs: () => Math.max(0, episodeDeadline - f.now()) })
  f.service.setPrewriter({ prewrite(input) { author = input; return new Promise(() => {}) } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    await f.advance(1000)
    author.onVisibleText(64)
    episodeDeadline = 2500
    await f.advance(1000)
    await f.advance(500)
    const result = await work
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs: 6000, initialMs: 2000,
      waitedMs: 2500, visibleChars: 64, extended: true, outcome: 'timeout' })
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(result.additionalContexts.length, 0)
  } finally { await f.dispose() }
})

for (const mode of ['caller-abort', 'canceled-generation']) test(`${mode} interrupts a productive extension and ignores late progress`, async t => {
  const caller = new AbortController(), draft = Promise.withResolvers()
  let author
  const f = await timedFixture(t)
  f.service.setPrewriter({ prewrite(input) { author = input; return draft.promise } })
  try {
    const work = f.execute(undefined, caller.signal)
    await f.finishPredecessor()
    await f.advance(1000)
    author.onVisibleText(64)
    await f.advance(1000)
    await f.advance(250)
    if (mode === 'caller-abort') caller.abort(new Error('caller ended'))
    else f.service.cancelAdmission(f.agent.id, 'generation superseded')
    const result = await work
    author.onVisibleText(1024)
    draft.resolve(candidate)
    await settle()
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs: 6000, initialMs: 2000,
      waitedMs: 2250, visibleChars: 64, extended: true, outcome: 'aborted' })
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(result.additionalContexts.length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
  } finally { draft.resolve(undefined); await f.dispose() }
})

for (const mode of ['no-candidate', 'error']) test(`${mode} author settles immediately without a second inference or inbox noise`, async t => {
  const f = await timedFixture(t)
  f.service.setPrewriter({ async prewrite() { return mode === 'no-candidate' ? undefined : { ...candidate, description: '' } } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    const result = await work
    const record = waitRecord(f)
    assert.equal(record.outcome, mode)
    assert.equal(record.waitedMs, 0)
    assert.equal(record.extended, false)
    assert.equal(result.additionalContexts.length, 0)
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.requests.filter(request => request.purpose === 'system1-admission').length, 0)
  } finally { await f.dispose() }
})

test('pending identity exists before a synchronous author cancellation hook', async t => {
  const f = await timedFixture(t)
  let author
  f.service.setPrewriter({ async prewrite(input) {
    author = input
    f.service.cancelAdmission(f.agent.id, 'synchronous author cancellation')
    input.onVisibleText(128)
    return candidate
  } })
  try {
    const work = f.execute()
    await f.finishPredecessor()
    const result = await work
    assert.equal(author.signal.aborted, true)
    assert.equal(f.events('plugin:dsh-ptc-system1/prewrite-end')[0].data.candidate, undefined)
    assert.equal(f.requests.filter(request => request.purpose === 'system1-admission').length, 0)
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(result.additionalContexts.length, 0)
  } finally { await f.dispose() }
})

for (const limit of ['author', 'episode']) test(`${limit} already expired at the join means exactly zero waiting`, async t => {
  let remaining = 30_000, author
  const f = await timedFixture(t, limit === 'author' ? { admission: { prewriteTimeoutMs: 1000 } }
    : { remainingTimeMs: () => remaining })
  f.service.setPrewriter({ prewrite(input) { author = input; input.onVisibleText(128); return new Promise(() => {}) } })
  try {
    const work = f.execute()
    if (limit === 'episode') remaining = 0
    await f.finishPredecessor(limit === 'author' ? 2000 : 0)
    const result = await work
    assert.deepEqual(waitRecord(f), { runId: author.runId, maximumMs: 0, initialMs: 0,
      waitedMs: 0, visibleChars: 128, extended: false, outcome: 'timeout' })
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(result.additionalContexts.length, 0)
  } finally { await f.dispose() }
})

test('a candidate validated within its author lifetime remains ready after a long predecessor', async t => {
  const f = await timedFixture(t, { admission: { prewriteTimeoutMs: 1000 } })
  f.service.setPrewriter({ async prewrite() { return candidate } })
  try {
    const work = f.execute()
    await f.finishPredecessor(3500)
    await work
    const record = waitRecord(f)
    assert.equal(record.outcome, 'candidate')
    assert.equal(record.initialMs, 3500)
    assert.equal(record.waitedMs, 0)
    assert.equal(record.extended, false)
    assert.deepEqual(f.calls, [1, 2, 3])
  } finally { await f.dispose() }
})
