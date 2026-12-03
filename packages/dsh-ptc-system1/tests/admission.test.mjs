import assert from 'node:assert/strict'
import { test } from 'node:test'
import { setImmediate as settle, setTimeout as delay } from 'node:timers/promises'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { ToolBatchExecutionError, ToolsService, defineTool } from '@deepseek-ai/dsh-tools'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { Session, SessionId, SessionStore } from '@deepseek-ai/dsh-session'
import { validateStoredEvents } from '@deepseek-ai/dsh-session-persistence'
import { BlockAssembler, createAssistantMessage, createUserMessage, LlmAdapter, LlmRuntime, markAgentLoopRequest, ToolCallId } from '@deepseek-ai/dsh-llm'
import { Config, createPtcSystem1Service, decisionsInput, inferSystem1Json, mainVisibleMessages, OpenAIDecisionsSystem1Evaluator, SYSTEM1_ADMISSION_SCHEMA, usageCost } from '../lib/index.js'
import { buildAdmissionPrompt } from '../lib/evaluator.js'
import { deadlineScope, ReadOnlySystem1Prewriter } from '../lib/prewriter.js'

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
  const rootExecutions = [], sources = []
  ctx.on('system1/context-source', source => {
    sources.push({ ...source, prefix: mainVisibleMessages(source.agent) })
  })
  let liveActions = 0, maxActions = 0, program = 0, runningPrograms = 0, sequence = 0, open = true
  const stamp = label => { const item = { label, time: performance.now() }; phases.push(item); return item }
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return process.cwd() } })
  ctx.provide('attachments', { async admitPromptContent(parts) {
    return parts.map(part => part.type === 'image' ? { type: 'image', attachment } : part)
  } })
  ctx.provide('llm', { async resolveModelInfo() {
    return options.modelInfo ?? { reasoning: { efforts: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }] } }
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
  const agent = { id: session.id, session, ctx, options: { provider: 'main-route', model: 'main-model', ...(options.reasoningEffort ? { reasoningEffort: options.reasoningEffort } : {}) },
    model: { current: () => ({ provider: 'main-route', model: 'main-model', ...(options.reasoningEffort ? { reasoningEffort: options.reasoningEffort } : {}) }) } }
  const service = createPtcSystem1Service(ctx, {
    provider: 'judge-route', model: 'judge-model',
    failClosed: options.failClosed ?? true,
    pricing: { inputPerMillion: 2, outputPerMillion: 4, cacheReadPerMillion: 1, currency: 'USD' },
    admission: { enabled: true, candidateWaitMs: 100, prewriteTimeoutMs: 1000, evaluateTimeoutMs: 100, maxChainedPrograms: 1,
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
    rootExecutions.push({ callId: exec.callId, name: exec.name,
      arguments: typeof exec.arguments === 'string' ? exec.arguments : JSON.stringify(exec.arguments) })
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
  const delegate = options.dispatch ? { describe: tools => canonical.describe(tools), execute: input => options.dispatch(input, canonical) } : canonical
  const executor = service.wrapExecutor(delegate, { canExecute: () => open, prewriteContext: options.hostContext ?? 'TypeScript function body; tools.act({id:number}) is the only action.',
    shouldPrewrite: options.shouldPrewrite, isActionProgram: options.isActionProgram, beforeSpeculativeExecute: options.beforeSpeculativeExecute, remainingTimeMs: options.remainingTimeMs })
  const events = type => session.snapshotEvents().filter(event => event.type === type)
  return { ctx, service, session, agent, calls, roots, phases, requests, events, stamp, rootExecutions, sources, canonical, executor,
    get maxActions() { return maxActions },
    closeHost() { open = false; service.cancelAdmission(agent.id, 'Host closed') },
    execute(code = primaryCode, signal = new AbortController().signal, callId = ToolCallId(`root-${Math.random()}`)) {
      return executor.execute({ agent, signal, log: { turn: 1, step: 1 }, calls: [{ type: 'tool-call', id: callId, name: 'run_code', arguments: JSON.stringify({ code, description: 'Run the current program' }) }] })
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

for (const routeEffort of ['high', 'medium', undefined]) test(`prewriter preserves Main Agent route reasoningEffort=${routeEffort ?? 'default'} without downgrading to minimal/low`, async () => {
  const modelInfo = { reasoning: { efforts: [{ id: 'minimal', name: 'Minimal' }, { id: 'low', name: 'Low' }, { id: 'high', name: 'High' }] } }
  const f = await fixture({ modelInfo, reasoningEffort: routeEffort })
  try {
    const prefix = mainVisibleMessages(f.agent)
    const pending = new ReadOnlySystem1Prewriter(f.ctx).prewrite({
      agent: f.agent, runId: 'effort-preservation', currentCode: primaryCode,
      context: 'TypeScript function body; tools.act({id:number}) is the only action.',
      signal: new AbortController().signal,
    })
    f.session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Late observation after author submission.' }] }), { surfaceOp: 'append' })
    assert.deepEqual(await pending, candidate)
    assert.equal(f.requests.length, 1)
    const request = f.requests[0]
    assert.equal(request.purpose, 'system1-prewrite')
    assert.equal(request.reasoningEffort, routeEffort)
    assert.equal(Object.hasOwn(request, 'reasoningEffort'), routeEffort !== undefined)
    assert.deepEqual(request.tools, [])
    assert.deepEqual(request.messages.slice(0, -1), prefix, 'async preparation cannot advance the captured main prefix')
    const prompt = request.messages.at(-1).content[0].text
    assert.match(prompt, /minimal 1-line factual guard note/)
    assert.match(prompt, /Do NOT summarize prior context/)
    assert.match(prompt, /do NOT demand unprovable negative visual guarantees/)
    assert.match(prompt, /brief action label/)
    assert.match(prompt, /idiomatic executable code/)
    assert.match(prompt, /cohesive, multi-step, guard-checked physical continuation/)
    assert.doesNotMatch(prompt, /~5-15 lines/)
    assert.doesNotMatch(prompt, /execute one bounded physical step/)
    assert.match(prompt, /fresh admission evidence or checked in code before the dependent action/)
    assert.match(prompt, /concrete physical action primitive/)
    assert.match(prompt, /Do not mask errors, fabricate progress or add artificial waits/)
    assert.doesNotMatch(prompt, /Late observation after author submission/)
    assert.deepEqual(f.calls, [], 'authoring never executes its candidate')
    assert.deepEqual(f.roots, [])
    assert.equal(f.events('assistant/message').length, 0)
  } finally { await f.dispose() }
})

test('prewriter accepts a compact decline without executing or publishing it', async () => {
  const f = await fixture({ infer: () => ({ candidateCode: '', assumedContextSummary: '', description: '' }) })
  try {
    const result = await new ReadOnlySystem1Prewriter(f.ctx).prewrite({
      agent: f.agent, runId: 'compact-decline', currentCode: primaryCode,
      context: 'TypeScript function body; tools.act({id:number}) is the only action.',
      signal: new AbortController().signal,
    })
    assert.equal(result, undefined)
    assert.equal(f.requests.length, 1)
    assert.match(f.requests[0].messages.at(-1).content[0].text, /return all three fields as empty strings instead of an explanatory narrative/)
    assert.deepEqual(f.calls, [])
    assert.equal(f.events('assistant/message').length, 0)
  } finally { await f.dispose() }
})

test('prewrite overlaps actual PTC actions; admit executes once through the canonical serial pipeline and genuine ledger', async () => {
  const actionStarted = Promise.withResolvers(), authorReady = Promise.withResolvers(), releaseAction = Promise.withResolvers()
  const f = await fixture({
    reasoningEffort: 'high',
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
    assert.equal(f.requests.find(request => request.purpose === 'system1-prewrite').reasoningEffort, 'high')
    const judgment = f.requests.find(request => request.purpose === 'system1-admission')
    assert.equal(judgment.provider, 'judge-route')
    assert.ok(judgment.messages.some(message => message.content.some(block => block.type === 'image')))
    assert.match(judgment.messages.flatMap(message => message.content).filter(block => block.type === 'text').map(block => block.text).join('\n'), /main-view/)
  } finally { releaseAction.resolve(); await f.dispose() }
})

function currentEvidence(request) {
  const text = request.messages.at(-1).content.find(block => block.type === 'text').text
  return JSON.parse(text.split('CURRENT STEP EVIDENCE:\n')[1].split('\n')[0])
}

test('a canonically admitted root supplies its exact executing program without changing the committed main prefix', async () => {
  const proposed = { ...candidate, candidateCode: '// Exact candidate: "cup" \\ path Ω\nawait tools.act({ id: 3 });', description: 'Admitted "third" action' }
  const f = await fixture()
  f.service.setPrewriter({ async prewrite() { return proposed } })
  const callId = ToolCallId('s1-prefetch-main-owned-not-a-grant')
  f.session.append('assistant/message', { turn: 1, step: 1, stream: [], message: createAssistantMessage({
    source: { provider: 'main-route', model: 'main-model' }, content: [
      { type: 'reasoning', text: 'PRIVATE_PARENT_REASONING' },
      { type: 'tool-call', id: callId, name: 'run_code', arguments: JSON.stringify({ code: primaryCode, description: 'Run the current program' }) },
    ],
  }) }, { surfaceOp: 'append' })
  try {
    const result = await f.execute(primaryCode, new AbortController().signal, callId)
    assert.equal(result.results[0].result.isError, false)
    assert.deepEqual(f.calls, [1, 2, 3])
    const requests = f.requests.filter(request => request.purpose === 'system1-monitor')
    const sources = f.sources.filter(source => source.purpose === 'system1-monitor')
    assert.equal(requests.length, 3)
    assert.equal(sources.length, 3)
    for (const index of [0, 1]) {
      assert.equal(Object.hasOwn(sources[index].input, 'executorProgram'), false)
      assert.equal(Object.hasOwn(currentEvidence(requests[index]), 'executorProgram'), false)
    }
    const expected = { origin: 'system1-admission', ...f.rootExecutions[1] }
    assert.deepEqual(sources[2].input.executorProgram, expected)
    const evidence = currentEvidence(requests[2])
    assert.deepEqual(evidence.executorProgram, expected)
    assert.equal(Object.keys(evidence).at(-1), 'executorProgram')
    assert.deepEqual(Object.keys(evidence.executorProgram), ['origin', 'callId', 'name', 'arguments'])
    assert.equal(JSON.parse(evidence.executorProgram.arguments).code, proposed.candidateCode)
    const started = f.events('plugin:dsh-ptc-system1/execution-start')[0].data
    assert.equal(expected.callId, started.callId)
    assert.equal(expected.arguments, started.arguments)
    assert.ok(f.events('plugin:dsh-ptc-system1/admission').some(event => event.data.runId === started.runId
      && event.data.verdict.admit && event.data.verdict.actualJudgment))
    for (let index = 0; index < requests.length; index++) {
      assert.equal(JSON.stringify(requests[index].messages.slice(0, sources[index].prefix.length)), JSON.stringify(sources[index].prefix))
    }
    assert.equal(f.events('assistant/message').length, 1, 'only the genuine main turn exists')
    assert.equal(f.events('tool/call').length, 1)
    assert.equal(f.events('tool/result').length, 1)
    assert.equal(JSON.stringify(sources[2].prefix).includes('executorProgram'), false)
    const audit = JSON.stringify(f.events('plugin:dsh-ptc-system1/inference-end'))
    assert.doesNotMatch(audit, /executorProgram|PRIVATE_PARENT_REASONING|Exact candidate|data:image|base64/)
    assert.ok(!audit.includes(png))
    // Even an exact replay of a genuinely admitted ID has no authority outside its executor lifetime.
    await f.canonical.execute({ agent: f.agent, signal: new AbortController().signal,
      calls: [{ type: 'tool-call', id: expected.callId, name: expected.name, arguments: expected.arguments }] })
    const replay = f.sources.filter(source => source.purpose === 'system1-monitor').at(-1)
    assert.equal(Object.hasOwn(replay.input, 'executorProgram'), false)
  } finally { await f.dispose() }
})

test('each chained admission receives only its own canonical program', async () => {
  const f = await fixture({ admission: { maxChainedPrograms: 2 } })
  let next = 3
  f.service.setPrewriter({ async prewrite() { return { ...candidate, candidateCode: `await tools.act({ id: ${next++} })` } } })
  try {
    await f.execute()
    assert.deepEqual(f.calls, [1, 2, 3, 4])
    const inputs = f.sources.filter(source => source.purpose === 'system1-monitor').map(source => source.input)
    assert.deepEqual(inputs.slice(2).map(input => input.executorProgram), f.rootExecutions.slice(1).map(root => ({ origin: 'system1-admission', ...root })))
    assert.notEqual(inputs[2].executorProgram.callId, inputs[3].executorProgram.callId)
    assert.equal(inputs.every(input => input.step.stepIndex === (input.step.args.id === 2 ? 2 : 1)), true)
  } finally { await f.dispose() }
})

for (const mismatch of ['call-id', 'arguments', 'agent', 'session']) test(`admitted execution identity mismatch fails closed: ${mismatch}`, async () => {
  const f = await fixture({ async dispatch(input, canonical) {
    if (input.log) return canonical.execute(input)
    let changed = input
    if (mismatch === 'call-id') changed = { ...input, calls: [{ ...input.calls[0], id: ToolCallId('different-root') }] }
    if (mismatch === 'arguments') changed = { ...input, calls: [{ ...input.calls[0], arguments: JSON.stringify({ code: 'await tools.act({ id: 4 })', description: candidate.description }) }] }
    if (mismatch === 'agent') changed = { ...input, agent: { ...input.agent } }
    const originalSession = input.agent.session
    if (mismatch === 'session') input.agent.session = Session.create(originalSession.id)
    try { return await canonical.execute(changed) }
    finally { input.agent.session = originalSession }
  } })
  try {
    await f.execute()
    assert.equal(f.rootExecutions.length, 2)
    const inputs = f.sources.filter(source => source.purpose === 'system1-monitor').map(source => source.input)
    assert.equal(inputs.length, 3)
    assert.ok(inputs.every(input => !Object.hasOwn(input, 'executorProgram')))
  } finally { await f.dispose() }
})

for (const mode of ['cancel', 'dispose', 'caller-abort', 'throw', 'late-callback']) test(`admitted program authority is revoked on ${mode}`, async () => {
  const replayReady = Promise.withResolvers(), replayRelease = Promise.withResolvers()
  const caller = new AbortController()
  const dispatchFailure = new Error('Executor rejected the dispatch')
  let replay, captured
  const f = await fixture({ async dispatch(input, canonical) {
    if (input.log) return canonical.execute(input)
    captured = input
    if (mode === 'cancel') f.service.cancelAdmission(input.agent.id, 'Canceled admitted scope')
    if (mode === 'dispose') f.service.disposeAdmissions()
    if (mode === 'caller-abort') caller.abort(new Error('Caller canceled the admitted dispatch'))
    if (mode === 'throw') throw dispatchFailure
    if (mode === 'late-callback') {
      replay = (async () => { replayReady.resolve(); await replayRelease.promise; return canonical.execute(input) })()
    }
    return canonical.execute(input)
  } })
  try {
    if (mode === 'throw') await assert.rejects(f.execute(primaryCode, caller.signal), error =>
      error instanceof ToolBatchExecutionError && error.cause === dispatchFailure && error.partial.results.length > 0)
    else await f.execute(primaryCode, caller.signal)
    assert.ok(captured)
    if (mode === 'late-callback') {
      await replayReady.promise
      replayRelease.resolve()
      await replay
    } else await f.canonical.execute({ ...captured, signal: new AbortController().signal })
    const inputs = f.sources.filter(source => source.purpose === 'system1-monitor').map(source => source.input)
    assert.equal(inputs.at(-1).executorProgram, undefined)
    if (mode !== 'late-callback') assert.ok(inputs.every(input => !Object.hasOwn(input, 'executorProgram')))
    else assert.deepEqual(inputs[2].executorProgram, { origin: 'system1-admission', ...f.rootExecutions[1] })
  } finally { replayRelease.resolve(); await replay; await f.dispose() }
})

test('a newer ordinary root cannot borrow a superseded candidate context or its pending action', async () => {
  const started = [Promise.withResolvers(), Promise.withResolvers()]
  const released = [Promise.withResolvers(), Promise.withResolvers()]
  const f = await fixture({ shouldPrewrite: (_input, code) => code === primaryCode,
    async action(id) {
      if (id < 3) return
      started[id - 3].resolve()
      await released[id - 3].promise
    },
  })
  try {
    const older = f.execute()
    await awaitProgress(started[0].promise, older)
    const newer = f.execute('await tools.act({ id: 4 })')
    await awaitProgress(started[1].promise, newer)
    released[0].resolve()
    await older
    released[1].resolve()
    await newer
    const inputs = f.sources.filter(source => source.purpose === 'system1-monitor').map(source => source.input)
    assert.deepEqual(inputs.map(input => [input.step.args.id, input.step.stepIndex]), [[1, 1], [2, 2], [3, 1], [4, 1]])
    assert.ok(inputs.every(input => !Object.hasOwn(input, 'executorProgram')))
    assert.notEqual(inputs[2].runId, inputs[3].runId)
  } finally { for (const release of released) release.resolve(); await f.dispose() }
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

for (const outcome of ['admit_safe', 'visual_state_mismatch']) test(`Decisions denial with ${outcome} preserves audit and only reports a replan reason`, async () => {
  const f = await fixture()
  const rawDecision = { answers: [
    { type: 'predicate', name: 'admit_candidate', probability: 0.45 },
    { type: 'choice', name: 'admission_outcome', choice: outcome, confidence: 0.9,
      probabilities: [outcome, ...['admit_safe', 'visual_state_mismatch'].filter(value => value !== outcome)]
        .map((value, i) => ({ value, probability: i === 0 ? 0.9 : 0.1 })) },
  ] }
  f.service.setEvaluator({ name: 'judge', evaluate: async () => ({ stop: false, replan: false, reason: 'ok', actualJudgment: true }),
    evaluateAdmission: async () => ({ admit: false, reason: `admission_outcome=${outcome}`, actualJudgment: true,
      evaluator: 'judge', latencyMs: 1, rawDecision }),
  })
  try {
    const result = await f.execute()
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    const [audit] = f.events('plugin:dsh-ptc-system1/admission')
    assert.equal(audit.data.verdict.admit, false)
    assert.deepEqual(audit.data.verdict.rawDecision, rawDecision)
    if (outcome === 'admit_safe') assert.deepEqual(result.additionalContexts, [])
    else {
      assert.match(contextText(result), /visual_state_mismatch/)
      assert.ok(result.additionalContexts.some(message => message.content.some(block => block.type === 'image')))
    }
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
      assert.equal(f.phases.some(phase => phase.label === 'final-observation'), false)
      assert.deepEqual(f.events('plugin:dsh-ptc-system1/candidate-wait').map(event => event.data.outcome),
        mode === 'host-skip' ? [] : ['no-candidate'])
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
      assert.ok(f.sources.filter(source => source.purpose === 'system1-monitor').every(source => !Object.hasOwn(source.input, 'executorProgram')))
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

test('canonical admitted execution delivers the same exact root context through the Decisions monitor', async t => {
  const saved = { PYRUALEAN_MODEL_API_KEY: process.env.PYRUALEAN_MODEL_API_KEY, PYRUALEAN_DECISIONS_URL: process.env.PYRUALEAN_DECISIONS_URL }
  process.env.PYRUALEAN_MODEL_API_KEY = 'LOCAL_DECISIONS_FIXTURE_BEARER'
  process.env.PYRUALEAN_DECISIONS_URL = 'http://127.0.0.1:19321/v1/decisions'
  t.after(() => {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key]
      else process.env[key] = value
    }
  })
  const f = await fixture({ observation: ({ program, sequence }) => ({ state: { sequence }, program, sequence }) })
  const requests = []
  f.service.setEvaluator(new OpenAIDecisionsSystem1Evaluator(f.ctx, {}, id => f.service.recentJudgments(id), async (_url, init) => {
    const body = JSON.parse(init.body)
    requests.push({ body, purpose: init.headers['x-pyrua-role'] })
    return Response.json({ model: 'gpt-6-luna', answers: body.questions.map(question => question.type === 'predicate'
      ? { type: 'predicate', name: question.name, probability: question.name === 'admit_candidate' ? 0.95 : 0.01 }
      : { type: 'choice', name: question.name, choice: question.choices[0].value, confidence: 0.9,
          probabilities: question.choices.map((choice, index) => ({ value: choice.value, probability: index === 0 ? 0.9 : 0.1 / (question.choices.length - 1) })) }),
      usage: { input_tokens: 1000, output_tokens: 0, input_tokens_details: { cached_tokens: 200 }, total_tokens: 1000 },
      cost: null, billing_mode: 'openai-platform-decisions' })
  }))
  try {
    await f.execute()
    assert.deepEqual(f.calls, [1, 2, 3])
    const monitors = requests.filter(request => request.purpose === 'system1-monitor')
    const sources = f.sources.filter(source => source.purpose === 'system1-monitor')
    assert.equal(monitors.length, 3)
    for (let index = 0; index < monitors.length; index++) {
      const wire = monitors[index].body.input
      const prefix = await decisionsInput(f.ctx, sources[index].prefix, new AbortController().signal)
      assert.equal(JSON.stringify(wire.slice(0, prefix.length)), JSON.stringify(prefix))
      const evidence = JSON.parse(wire.at(-1).content[0].text.split('CURRENT STEP EVIDENCE:\n')[1].split('\n')[0])
      if (index < 2) assert.equal(Object.hasOwn(evidence, 'executorProgram'), false)
      else {
        const expected = { origin: 'system1-admission', ...f.rootExecutions[1] }
        assert.deepEqual(evidence.executorProgram, expected)
        assert.deepEqual(sources[index].input.executorProgram, expected)
        assert.equal(Object.keys(evidence).at(-1), 'executorProgram')
        assert.ok(!wire.some(item => item.call_id === expected.callId))
      }
    }
    assert.equal(f.events('assistant/message').length, 0)
    assert.equal(f.events('tool/call').length, 1)
    assert.equal(f.events('tool/result').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    const ends = f.events('plugin:dsh-ptc-system1/inference-end')
    assert.doesNotMatch(JSON.stringify(ends), /executorProgram|LOCAL_DECISIONS_FIXTURE_BEARER|data:image|base64/)
    const judgments = JSON.stringify(ends.filter(event => event.data.purpose !== 'system1-prewrite'))
    assert.doesNotMatch(judgments, /candidateCode/)
    assert.ok(!judgments.includes(candidate.candidateCode))
  } finally { await f.dispose() }
})

test('a changed post-grant batch cannot execute different code', async () => {
  const f = await fixture({ admission: { maxChainedPrograms: 2 }, shouldPrewrite(input) {
    if (input.log) return true
    input.calls[0].arguments = JSON.stringify({ code: 'await tools.act({ id: 4 })', description: candidate.description })
    return false
  } })
  try {
    await f.execute()
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    const sources = f.sources.filter(source => source.purpose === 'system1-monitor')
    assert.equal(sources.length, 2)
    assert.ok(sources.every(source => !Object.hasOwn(source.input, 'executorProgram')))
  } finally { await f.dispose() }
})

for (const mode of ['cancel', 'dispose']) test(`a ${mode} between the grant and native dispatch cannot reactivate its context`, async () => {
  const f = await fixture({ admission: { maxChainedPrograms: 2 }, shouldPrewrite(input) {
    if (input.log) return true
    if (mode === 'cancel') f.service.cancelAdmission(input.agent.id, 'Canceled before native dispatch')
    else f.service.disposeAdmissions()
    return false
  } })
  try {
    await f.execute()
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    assert.deepEqual(f.calls, [1, 2])
    const sources = f.sources.filter(source => source.purpose === 'system1-monitor')
    assert.equal(sources.length, 2)
    assert.ok(sources.every(source => !Object.hasOwn(source.input, 'executorProgram')))
  } finally { await f.dispose() }
})

test('inline execution-start cancellation cannot submit or reauthorize the candidate', async () => {
  const f = await fixture()
  const store = new SessionStore(f.ctx)
  const leave = store.enter(f.session)
  store.announce(f.session)
  let cancellations = 0
  const off = f.ctx.on('session/event', (session, event) => {
    if (session.id === f.agent.id && event.type === 'plugin:dsh-ptc-system1/execution-start') {
      cancellations++
      f.service.cancelAdmission(f.agent.id, 'Host canceled before native execution')
    }
  })
  try {
    const result = await f.execute()
    assert.equal(cancellations, 1)
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.rootExecutions.length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-end')[0].data.results.length, 0)
    assert.ok(f.sources.every(source => !Object.hasOwn(source.input, 'executorProgram')))
    assert.equal(result.additionalContexts.length, 0)
  } finally { off(); leave(); await f.dispose() }
})

test('post-action monitor settlement and admission evaluation run concurrently rather than serially', async t => {
  const monitorDelayMs = 80
  const admissionDelayMs = 80
  let monitorStartedAt = 0, admissionStartedAt = 0
  let seenSummary = null
  const f = await fixture({
    admission: { candidateWaitMs: 500, evaluateTimeoutMs: 500, maxChainedPrograms: 1 },
    action: async () => {},
  })
  f.service.setPrewriter({ async prewrite() { return candidate } })
  f.service.setEvaluator({
    name: 'parallel-timing-judge',
    async evaluate(input) {
      if (input.step.stepIndex === 2) {
        monitorStartedAt = performance.now()
        await delay(monitorDelayMs, undefined, { signal: input.signal })
      }
      return { stop: false, replan: false, reason: 'ok', actualJudgment: true }
    },
    async evaluateAdmission(input) {
      admissionStartedAt = performance.now()
      seenSummary = input.previousRunSummary
      await delay(admissionDelayMs, undefined, { signal: input.signal })
      return { admit: true, reason: 'Fresh post-state matches assumptions.', actualJudgment: true, evaluator: 'parallel-timing-judge', latencyMs: admissionDelayMs }
    },
  })
  try {
    const result = await f.execute()
    const program1End = f.phases.find(phase => phase.label === 'program1:end').time
    const program2Start = f.phases.find(phase => phase.label === 'program2:start').time
    const interProgramPauseMs = program2Start - program1End
    t.diagnostic(JSON.stringify({ monitorDelayMs, admissionDelayMs, interProgramPauseMs: Number(interProgramPauseMs.toFixed(2)) }))
    assert.equal(result.results[0].result.isError, false)
    assert.deepEqual(f.calls, [1, 2, 3])
    assert.ok(seenSummary, 'evaluateAdmission must receive previousRunSummary')
    assert.equal(seenSummary.steps.length, 2, 'previousRunSummary must snapshot all executed steps')
    assert.equal(seenSummary.stoppedEarly, false)
    assert.ok(admissionStartedAt >= program1End, 'admission must not start before canonical program_end')
    assert.ok(admissionStartedAt < monitorStartedAt + monitorDelayMs,
      `admission should start concurrently with monitor settlement (admission=${admissionStartedAt.toFixed(1)}, monitorEnd=${(monitorStartedAt + monitorDelayMs).toFixed(1)})`)
    assert.ok(interProgramPauseMs < monitorDelayMs + admissionDelayMs - 25,
      `expected parallel pause ~max(${monitorDelayMs},${admissionDelayMs})ms, got ${interProgramPauseMs.toFixed(1)}ms`)
    assert.equal(f.events('plugin:dsh-ptc-system1/candidate-wait').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/admission').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.admit, true)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-end').length, 1)
  } finally { await f.dispose() }
})

test('fail-closed: slow monitor stop=true blocks dispatch even when concurrent admission returned admit=true faster', async () => {
  let admissionReturned = false
  const f = await fixture({
    admission: { candidateWaitMs: 500, evaluateTimeoutMs: 500, maxChainedPrograms: 1 },
    action: async () => {},
  })
  f.service.setPrewriter({ async prewrite() { return candidate } })
  f.service.setEvaluator({
    name: 'slow-stop-judge',
    async evaluate(input) {
      if (input.step.stepIndex === 2) {
        await delay(90, undefined, { signal: input.signal })
        return { stop: true, replan: true, reason: 'Delayed visual fault detected during settle', actualJudgment: true }
      }
      return { stop: false, replan: false, reason: 'ok', actualJudgment: true }
    },
    async evaluateAdmission(input) {
      await delay(15, undefined, { signal: input.signal })
      admissionReturned = true
      return { admit: true, reason: 'Fast admission returned admit=true before slow monitor stop', actualJudgment: true, evaluator: 'slow-stop-judge', latencyMs: 15 }
    },
  })
  try {
    const result = await f.execute()
    assert.equal(admissionReturned, true, 'admission should have resolved before slow monitor finished')
    assert.deepEqual(f.calls, [1, 2], 'speculative candidate must NEVER dispatch when monitor settles with stop=true')
    assert.equal(f.roots.length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    const admissionEvents = f.events('plugin:dsh-ptc-system1/admission')
    assert.equal(admissionEvents.length, 1)
    assert.equal(admissionEvents[0].data.verdict.admit, false)
    assert.match(admissionEvents[0].data.verdict.reason, /Delayed visual fault detected during settle/)
    assert.equal(f.service.lastRunSummary(f.agent.id).stoppedEarly, true)
    assert.equal(result.additionalContexts.length, 0)
  } finally { await f.dispose() }
})

test('fail-closed: monitor stop=true during settle immediately aborts slower in-flight concurrent admission', async () => {
  const admissionAborted = Promise.withResolvers()
  const f = await fixture({
    admission: { candidateWaitMs: 500, evaluateTimeoutMs: 2000, maxChainedPrograms: 1 },
    action: async () => {},
  })
  f.service.setPrewriter({ async prewrite() { return candidate } })
  f.service.setEvaluator({
    name: 'fast-stop-judge',
    async evaluate(input) {
      if (input.step.stepIndex === 2) {
        await delay(25, undefined, { signal: input.signal })
        return { stop: true, replan: true, reason: 'Gripper slipped during step 2', actualJudgment: true }
      }
      return { stop: false, replan: false, reason: 'ok', actualJudgment: true }
    },
    async evaluateAdmission(input) {
      input.signal.addEventListener('abort', () => admissionAborted.resolve(input.signal.reason), { once: true })
      if (input.signal.aborted) admissionAborted.resolve(input.signal.reason)
      await delay(1500, undefined, { signal: input.signal })
      return { admit: true, reason: 'should have been aborted', actualJudgment: true, evaluator: 'fast-stop-judge', latencyMs: 1500 }
    },
  })
  try {
    const started = performance.now()
    await f.execute()
    const elapsed = performance.now() - started
    assert.ok(await admissionAborted.promise, 'concurrent admission signal must abort immediately on monitor latchStop')
    assert.ok(elapsed < 400, `expected prompt abort instead of waiting for slow admission, got ${elapsed.toFixed(1)}ms`)
    assert.deepEqual(f.calls, [1, 2])
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.admit, false)
    assert.match(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.reason, /Gripper slipped/)
  } finally { await f.dispose() }
})

test('default admission.maxChainedPrograms is 3 while explicit maxChainedPrograms=1 chains once', async () => {
  assert.equal(Config({}).admission.maxChainedPrograms, 3)
  const f = await fixture({ admission: { maxChainedPrograms: undefined } })
  let nextId = 3
  f.service.setPrewriter({ async prewrite() { return { ...candidate, candidateCode: `await tools.act({ id: ${nextId++} })` } } })
  try {
    await f.execute()
    assert.deepEqual(f.calls, [1, 2, 3, 4, 5], 'default maxChainedPrograms should chain 3 admitted programs')
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 3)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-end').length, 3)
  } finally { await f.dispose() }
  const single = await fixture({ admission: { maxChainedPrograms: 1 } })
  try {
    await single.execute()
    assert.deepEqual(single.calls, [1, 2, 3], 'explicit maxChainedPrograms: 1 must remain intact')
    assert.equal(single.events('plugin:dsh-ptc-system1/execution-start').length, 1)
  } finally { await single.dispose() }
})

test('prewriter prompt authorizes concise calls to documented workspace and catalog evolved skills', async () => {
  const f = await fixture()
  try {
    await new ReadOnlySystem1Prewriter(f.ctx).prewrite({
      agent: f.agent, runId: 'skill-prompt-check', currentCode: primaryCode,
      context: 'TypeScript function body.', signal: new AbortController().signal,
    })
    const prompt = f.requests[0].messages.at(-1).content[0].text
    assert.match(prompt, /\.\/skills\/\.\.\./)
    assert.match(prompt, /evolved skill modules/i)
  } finally { await f.dispose() }
})

test('admission prompt judges candidate directly from shared context without feeding a prose ASSUMED START CONTEXT summary', () => {
  const prompt = buildAdmissionPrompt({
    candidateCode: 'if (!s.success) await tools.move_delta({ dxyz: [0, 0, -0.05] });',
    assumedContextSummary: 'PROSE_SUMMARY_SENTINEL: Fresh views must prove clear space beneath the bottle without tipping.',
    actualPostState: { state: { step: 1, success: false }, images: [image] },
    previousRunSummary: { runId: 's1-prev', stoppedEarly: false, stopReason: null, actualJudgment: false, steps: [], verdicts: [], errors: [] },
    policy: '',
    signal: new AbortController().signal,
    agent: {},
    runId: 's1-adm-check',
  })
  assert.doesNotMatch(prompt, /ASSUMED START CONTEXT/)
  assert.doesNotMatch(prompt, /PROSE_SUMMARY_SENTINEL/)
  assert.doesNotMatch(prompt, /"actualJudgment":false/)
  assert.doesNotMatch(prompt, /OPERATOR POLICY:/)
  assert.match(prompt, /exact committed main-agent conversation context above/)
  assert.match(prompt, /CANDIDATE CODE:\n/)
  assert.match(prompt, /PREVIOUS RUN:\n/)
  assert.match(prompt, /CURRENT STEP: ACTUAL POST STATE:\n/)
  const stoppedPrompt = buildAdmissionPrompt({
    candidateCode: 'await tools.move_delta({ dxyz: [0, 0, 0.1] });',
    assumedContextSummary: 'ignored',
    actualPostState: { state: { step: 2, success: false } },
    previousRunSummary: { runId: 's1-prev-stop', stoppedEarly: true, stopReason: 'collision', actualJudgment: true, steps: [], verdicts: [], errors: [] },
    policy: 'Keep upright.',
    signal: new AbortController().signal,
    agent: {},
    runId: 's1-adm-stop-check',
  })
  assert.match(stoppedPrompt, /OPERATOR POLICY:\nKeep upright\./)
  assert.match(stoppedPrompt, /"stoppedEarly":true/)
  assert.match(stoppedPrompt, /"stopActualJudgment":true/)
})

test('default admission.prewriteTimeoutMs is 45000 in Config and cordis.patch.yml', async () => {
  assert.equal(Config({}).admission.prewriteTimeoutMs, 45_000)
  const overlay = await readFile(new URL('../cordis.patch.yml', import.meta.url), 'utf8')
  assert.match(overlay, /DSH_PTC_SYSTEM1_PREWRITE_TIMEOUT_MS \?\? 45000/)
})

// Real LlmRuntime + ToolsService + PtcExecutor race fixture for isomorphic prewriting and llm/stream races.
async function raceFixture(options = {}) {
  const ctx = new Context()
  const calls = [], roots = [], adapterRequests = [], reservedCallIds = [], evoEvents = []
  let program = 0, sequence = 0, open = true
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return process.cwd() } })
  ctx.provide('attachments', { async admitPromptContent(parts) {
    return parts.map(part => part.type === 'image' ? { type: 'image', attachment } : part)
  } })
  const llmFiber = await ctx.plugin(LlmRuntime)
  class TestAdapter extends LlmAdapter {
    async resolveModel(provider, model) {
      return { provider, id: model, name: model, reasoning: { efforts: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }], defaultEffort: 'high' } }
    }
    async *stream(request) {
      adapterRequests.push(request)
      for await (const chunk of options.onStream(request)) yield chunk
    }
  }
  const disposeAdapter = ctx.llm.registerAdapter(['main-route', 'judge-route'], new TestAdapter())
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
  if (options.mockCodeEvolution) {
    ctx.provide('codeEvolution', {
      beginSpeculativeStream(_agent, callId) {
        evoEvents.push({ type: 'begin', callId })
        return {
          push(chunk) { evoEvents.push({ type: 'push', callId, chunkType: chunk.type }) },
          complete(args) { evoEvents.push({ type: 'complete', callId, args }) },
          abort(reason) { evoEvents.push({ type: 'abort', callId, reason: reason instanceof Error ? reason.message : String(reason) }) },
        }
      },
      abortSpeculativeStream(callId, reason) {
        evoEvents.push({ type: 'abort-service', callId, reason: reason instanceof Error ? reason.message : String(reason) })
      },
    })
  }
  const toolsFiber = await ctx.plugin(ToolsService)
  const session = Session.create(SessionId(`race-${Math.random()}`))
  session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Complete multi-step action task.' }] }), { surfaceOp: 'append' })
  const agent = {
    id: session.id,
    session,
    ctx,
    options: { provider: 'main-route', model: 'gpt-6-astra', reasoningEffort: 'high' },
    model: { current: () => ({ provider: 'main-route', model: 'gpt-6-astra', reasoningEffort: 'high' }) },
  }
  const service = createPtcSystem1Service(ctx, {
    provider: 'judge-route',
    model: 'gpt-6-luna',
    ...(options.postBodySettleMs !== undefined ? { postBodySettleMs: options.postBodySettleMs } : {}),
    admission: {
      enabled: true,
      candidateWaitMs: 5000,
      prewriteTimeoutMs: 45_000,
      evaluateTimeoutMs: 5000,
      maxChainedPrograms: 2,
      ...options.admission,
    },
  })
  if (options.evaluator) service.setEvaluator(options.evaluator)
  ctx.tools.register(defineTool({
    name: 'act', description: 'Perform action', parameters: { id: { type: 'number', required: true } },
    output: { schema: { type: 'object', properties: { id: { type: 'number', required: true } }, additionalProperties: false }, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    async execute(args, exec) {
      calls.push(args.id)
      if (options.action) await options.action(args.id, exec)
      else await delay(5, undefined, { signal: exec.signal })
      sequence++
      return { id: args.id }
    },
  }))
  ctx.on('tools/execute', async (exec, next) => {
    if (exec.name !== 'run_code' || exec.parent !== undefined) return next()
    program++
    roots.push({ callId: exec.callId, code: exec.arguments.code })
    return next()
  })
  service.registerMonitoredAction({ owner: 'race-fixture', toolName: 'act', captureObservation: async () => ({ state: { sequence }, program, sequence }) })
  const detach = service.attachScope(ctx)
  service.registerObservationProvider('race-fixture', async signal => {
    signal.throwIfAborted()
    return { state: { sequence }, program, sequence, images: [image] }
  })
  const mainTools = [
    { name: 'run_code', description: 'Run TS code', parameters: { type: 'object', properties: { code: { type: 'string' }, description: { type: 'string' } }, required: ['code'] } },
    { name: 'code_repo_search', description: 'Search repo', parameters: { type: 'object', properties: { query: { type: 'string' } } } },
  ]
  const canonical = new PtcExecutor(ctx, { maxParallelSubCalls: 1 }, () => 1)
  const executor = service.wrapExecutor(canonical, {
    canExecute: () => open,
    isActionProgram: code => code.includes('tools.act(') && !code.includes('tools.finish('),
    beforeSpeculativeExecute: async (_signal, callId) => { reservedCallIds.push(callId); return true },
  })
  async function runMainStream(signal = new AbortController().signal) {
    const req = markAgentLoopRequest(Object.freeze({
      provider: 'main-route',
      model: 'gpt-6-astra',
      reasoningEffort: 'high',
      system: 'Exact Main Agent system prompt with Code Evolution catalog.',
      tools: mainTools,
      messages: session.deriveMessages(),
      sessionId: session.id,
      signal,
    }))
    const chunks = []
    const assembler = new BlockAssembler()
    for await (const chunk of ctx.llm.stream(req)) {
      chunks.push(chunk)
      assembler.push(chunk)
    }
    return { chunks, assembler, blocks: assembler.blocks(), finish: assembler.finish }
  }
  return {
    ctx, service, session, agent, calls, roots, adapterRequests, reservedCallIds, evoEvents, mainTools, executor,
    events: type => session.snapshotEvents().filter(e => e.type === type),
    runMainStream,
    execute(code, callId = ToolCallId(`main-call-${Math.random()}`), signal = new AbortController().signal) {
      return executor.execute({
        agent, signal, log: { turn: 1, step: 1 },
        calls: [{ type: 'tool-call', id: callId, name: 'run_code', arguments: JSON.stringify({ code, description: 'Main turn program' }) }],
      })
    },
    async dispose() {
      service.disposeAdmissions()
      detach()
      disposeAdapter()
      await toolsFiber.dispose()
      await llmFiber.dispose()
    },
  }
}

test('isomorphic Main-Agent prewriter mirrors exact system, tools, high reasoningEffort, captures read-only run_code, declines non-root tools/text, and drives speculative evolution stream', async () => {
  let prewriteMode = 'run_code'
  const f = await raceFixture({
    mockCodeEvolution: true,
    admission: { maxChainedPrograms: 1 },
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        if (prewriteMode === 'run_code') {
          const args = JSON.stringify({ code: 'await tools.act({ id: 3 }); await tools.act({ id: 4 });', description: 'Multi-step continuation' })
          yield { type: 'block-start', index: 0, blockType: 'tool-call' }
          yield { type: 'tool-call-delta', index: 0, id: ToolCallId('pw-call-1'), name: 'run_code', argumentsDelta: args }
          yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('pw-call-1'), name: 'run_code', arguments: args } }
          yield { type: 'finish', reason: { kind: 'tool-calls' } }
          return
        }
        if (prewriteMode === 'non_root_tool') {
          const args = JSON.stringify({ query: 'grasp' })
          yield { type: 'block-start', index: 0, blockType: 'tool-call' }
          yield { type: 'tool-call-delta', index: 0, id: ToolCallId('pw-call-2'), name: 'code_repo_search', argumentsDelta: args }
          yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('pw-call-2'), name: 'code_repo_search', arguments: args } }
          yield { type: 'finish', reason: { kind: 'tool-calls' } }
          return
        }
        yield { type: 'text-delta', index: 0, text: 'Need fresh camera view first.' }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      if (request.purpose === 'system1-admission') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ admit: true, reason: 'Fresh post-state matches.' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      // Initial Main Agent turn so admission coordinator captures exact Main-Agent llm/stream envelope.
      const mainArgs = JSON.stringify({ code: 'await tools.act({ id: 1 })', description: 'Turn 1' })
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index: 0, id: ToolCallId('main-turn-1'), name: 'run_code', argumentsDelta: mainArgs }
      yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('main-turn-1'), name: 'run_code', arguments: mainArgs } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
    },
    async action(id) {
      // Let fast prewrite finish BEFORE act(1) ends -> triggers Fast Path with isomorphic prewriter!
      if (id === 1) await delay(40)
    },
  })
  try {
    const turn1 = await f.runMainStream()
    assert.equal(turn1.blocks[0].name, 'run_code')
    // Execute Turn 1 -> Fast Path chains the multi-step prewritten program [3, 4]!
    const res1 = await f.execute('await tools.act({ id: 1 })', ToolCallId('main-turn-1'))
    assert.equal(res1.results[0].result.isError, false)
    assert.deepEqual(f.calls, [1, 3, 4])

    const prewriteReq = f.adapterRequests.find(r => r.purpose === 'system1-prewrite')
    assert.ok(prewriteReq)
    assert.equal(prewriteReq.provider, 'main-route')
    assert.equal(prewriteReq.model, 'gpt-6-astra')
    assert.equal(prewriteReq.reasoningEffort, 'high')
    assert.equal(prewriteReq.system, 'Exact Main Agent system prompt with Code Evolution catalog.')
    assert.deepEqual(prewriteReq.tools, f.mainTools)
    assert.equal(prewriteReq.sessionId, f.session.id)
    const promptText = prewriteReq.messages.at(-1).content[0].text
    assert.match(promptText, /cohesive, multi-step, guard-checked physical continuation/)
    assert.match(promptText, /single-phase/)
    assert.match(promptText, /Avoid `< 3s` micro-actions/)
    assert.match(promptText, /multi-iteration micro-segment `move_to` loops/)
    assert.match(promptText, /clean verifiable runtime state preconditions/)
    assert.match(promptText, /@improve/)
    assert.match(promptText, /@module/)
    assert.doesNotMatch(promptText, /~5-15 lines/)
    // Open run_code call is already in the isomorphic prefix; avoid duplicating currentCode in the tail prompt.
    const prefixCarriesOpenCall = prewriteReq.messages.slice(0, -1).some(m =>
      m.content.some(b => b.type === 'text' && b.text.includes('CURRENT COMMITTED TOOL CALL') && b.text.includes('tools.act')),
    )
    if (prefixCarriesOpenCall) assert.doesNotMatch(promptText, /CURRENT SUBMITTED PROGRAM/)
    assert.ok(f.evoEvents.some(e => e.type === 'begin'))
    assert.ok(f.evoEvents.some(e => e.type === 'complete'))

    // Verify non-run_code tool call and text-only response are clean read-only declines.
    const author = new ReadOnlySystem1Prewriter(f.ctx, f.service.config)
    const template = {
      sessionId: f.session.id, provider: 'main-route', model: 'gpt-6-astra',
      reasoningEffort: 'high', system: 'Exact Main Agent system prompt with Code Evolution catalog.', tools: f.mainTools,
    }
    prewriteMode = 'non_root_tool'
    const declinedTool = await author.prewrite({ agent: f.agent, runId: 'decline-tool', currentCode: 'await tools.act({ id: 1 })', context: '', signal: new AbortController().signal, mainRequest: template })
    assert.equal(declinedTool, undefined)
    assert.ok(f.evoEvents.some(e => e.type === 'abort' && e.callId === 'decline-tool'))

    prewriteMode = 'text_only'
    const declinedText = await author.prewrite({ agent: f.agent, runId: 'decline-text', currentCode: 'await tools.act({ id: 1 })', context: '', signal: new AbortController().signal, mainRequest: template })
    assert.equal(declinedText, undefined)
    assert.ok(f.evoEvents.some(e => e.type === 'abort' && e.callId === 'decline-text'))
  } finally { await f.dispose() }
})

test('speculative race Case 1: in-flight prewriter is NOT aborted at action end, wins race against slower Main Agent, aborts Main Agent, yields valid run_code chunks, and executes cleanly', async () => {
  const prewriteRelease = Promise.withResolvers()
  const prewriteStarted = Promise.withResolvers()
  const mainTurn2Started = Promise.withResolvers()
  const mainTurn2Aborted = Promise.withResolvers()
  let prewriteAborted = false
  let mainStreamCount = 0
  let prewriteCount = 0

  const f = await raceFixture({
    mockCodeEvolution: true,
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        prewriteCount++
        if (prewriteCount > 1) {
          yield { type: 'text-delta', index: 0, text: 'Task phase complete; inspect next view.' }
          yield { type: 'finish', reason: { kind: 'stop' } }
          return
        }
        prewriteStarted.resolve()
        request.signal?.addEventListener('abort', () => { prewriteAborted = true }, { once: true })
        await prewriteRelease.promise
        request.signal?.throwIfAborted()
        const args = JSON.stringify({ code: 'await tools.act({ id: 20 });', description: 'Speculative race winner' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('pw-race-win'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('pw-race-win'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      if (request.purpose === 'system1-admission') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ admit: true, reason: 'Fresh post-state approves race candidate.' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      if (mainStreamCount === 1) {
        const args = JSON.stringify({ code: 'await tools.act({ id: 10 });', description: 'Turn 1' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('main-1'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('main-1'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      // Turn 2 fresh Main Agent (Racer A): emits a partial chunk then hangs until aborted by Racer B!
      mainTurn2Started.resolve()
      request.signal?.addEventListener('abort', () => mainTurn2Aborted.resolve(request.signal.reason), { once: true })
      yield { type: 'text-delta', index: 0, text: 'FRESH_MAIN_BUFFERED_TEXT_MUST_BE_DISCARDED' }
      await new Promise((_resolve, reject) => {
        if (request.signal?.aborted) reject(request.signal.reason)
        else request.signal?.addEventListener('abort', () => reject(request.signal.reason), { once: true })
      })
    },
    async action(id) {
      if (id === 10) await prewriteStarted.promise
    },
  })
  try {
    await f.runMainStream()
    // Execute Turn 1 while prewriter is STILL IN FLIGHT. Must return immediately (no 5000ms candidateWaitMs stall!) and NOT abort prewriter!
    const t0 = performance.now()
    const res1 = await f.execute('await tools.act({ id: 10 });', ToolCallId('main-1'))
    const turn1Elapsed = performance.now() - t0
    assert.equal(res1.results[0].result.isError, false)
    assert.ok(turn1Elapsed < 1000, `Turn 1 must return immediately to race instead of blocking on candidateWaitMs (took ${turn1Elapsed}ms)`)
    assert.equal(prewriteAborted, false, 'in-flight prewriter must NOT be aborted when Turn 1 finishes cleanly')
    assert.deepEqual(f.calls, [10])

    // Start Turn 2 Main Agent llm/stream (Racer A) in parallel with in-flight Racer B!
    const turn2Promise = f.runMainStream()
    await mainTurn2Started.promise
    // Now Racer B finishes first and passes admission!
    prewriteRelease.resolve()
    const turn2 = await turn2Promise
    assert.ok(await mainTurn2Aborted.promise, 'Racer A must be immediately aborted when Racer B wins')
    assert.equal(turn2.finish.kind, 'tool-calls')
    assert.equal(turn2.blocks.length, 1)
    assert.equal(turn2.blocks[0].type, 'tool-call')
    assert.equal(turn2.blocks[0].name, 'run_code')
    assert.equal(JSON.parse(turn2.blocks[0].arguments).code, 'await tools.act({ id: 20 });')
    assert.doesNotMatch(JSON.stringify(turn2.chunks), /FRESH_MAIN_BUFFERED_TEXT_MUST_BE_DISCARDED/)

    const wonCallId = turn2.blocks[0].id
    assert.deepEqual(f.reservedCallIds, [wonCallId], 'beforeSpeculativeExecute must reserve exact yielded callId')
    assert.equal(f.events('plugin:dsh-ptc-system1/admission').filter(e => e.data.verdict.admit).length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start')[0].data.callId, wonCallId)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start')[0].data.precedingCallId, 'main-1')

    // Now simulate dsh-agent-loop dispatching the yielded run_code call!
    const res2 = await f.execute('await tools.act({ id: 20 });', wonCallId)
    assert.equal(res2.results[0].result.isError, false)
    assert.deepEqual(f.calls, [10, 20])
    const execEnd = f.events('plugin:dsh-ptc-system1/execution-end')
    assert.equal(execEnd.length, 1)
    assert.equal(execEnd[0].data.callId, wonCallId)
    assert.equal(execEnd[0].data.results[0].isError, false)
  } finally { prewriteRelease.resolve(); await f.dispose() }
})

test('speculative race Case 2: Racer B denied by admission immediately flushes Racer A buffered chunks and streams the rest live with zero extra wait', async () => {
  const prewriteRelease = Promise.withResolvers()
  const prewriteStarted = Promise.withResolvers()
  const mainChunk1Sent = Promise.withResolvers()
  const mainChunk2Release = Promise.withResolvers()
  let mainStreamCount = 0

  const f = await raceFixture({
    mockCodeEvolution: true,
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        prewriteStarted.resolve()
        await prewriteRelease.promise
        const args = JSON.stringify({ code: 'await tools.act({ id: 99 });', description: 'Denied candidate' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('pw-deny'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('pw-deny'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      if (request.purpose === 'system1-admission') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ admit: false, reason: 'Object drifted; replan.' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      if (mainStreamCount === 1) {
        const args = JSON.stringify({ code: 'await tools.act({ id: 1 });', description: 'Turn 1' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('main-1'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('main-1'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      yield { type: 'block-start', index: 0, blockType: 'text' }
      yield { type: 'text-delta', index: 0, text: 'FRESH_PART_1:' }
      mainChunk1Sent.resolve()
      await mainChunk2Release.promise
      yield { type: 'text-delta', index: 0, text: 'FRESH_PART_2' }
      yield { type: 'block-end', index: 0, block: { type: 'text', text: 'FRESH_PART_1:FRESH_PART_2' } }
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
    async action() { await prewriteStarted.promise },
  })
  try {
    await f.runMainStream()
    await f.execute('await tools.act({ id: 1 });', ToolCallId('main-1'))

    // Consume Turn 2 stream incrementally to prove FRESH_PART_1 flushes immediately upon Racer B denial!
    const req2 = markAgentLoopRequest(Object.freeze({
      provider: 'main-route', model: 'gpt-6-astra', reasoningEffort: 'high',
      system: 'Exact Main Agent system prompt with Code Evolution catalog.',
      tools: f.mainTools, messages: f.session.deriveMessages(), sessionId: f.session.id, signal: new AbortController().signal,
    }))
    const iter = f.ctx.llm.stream(req2)[Symbol.asyncIterator]()
    const firstChunkPromise = iter.next()
    await mainChunk1Sent.promise
    // Deny Racer B while Racer A is still awaiting FRESH_PART_2!
    prewriteRelease.resolve()
    const first = await firstChunkPromise
    assert.equal(first.done, false)
    assert.equal(first.value.type, 'block-start')
    const second = await iter.next()
    assert.deepEqual(second.value, { type: 'text-delta', index: 0, text: 'FRESH_PART_1:' })
    // Now release the rest of Racer A live!
    mainChunk2Release.resolve()
    const rest = []
    for (;;) {
      const item = await iter.next()
      if (item.done) break
      rest.push(item.value)
    }
    assert.ok(rest.some(c => c.type === 'text-delta' && c.text === 'FRESH_PART_2'))
    assert.equal(rest.at(-1).type, 'finish')
    assert.equal(f.reservedCallIds.length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/admission')[0].data.verdict.admit, false)
    assert.ok(f.evoEvents.some(e => e.type === 'abort-service'), 'denied race candidate must abort speculative evolution stream')
  } finally { prewriteRelease.resolve(); mainChunk2Release.resolve(); await f.dispose() }
})

test('speculative race Case 3: fresh Main Agent finishing first immediately aborts in-flight prewriter and delivers Main Agent chunks', async () => {
  const prewriteStarted = Promise.withResolvers()
  const prewriteAborted = Promise.withResolvers()
  let mainStreamCount = 0

  const f = await raceFixture({
    mockCodeEvolution: true,
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        prewriteStarted.resolve()
        request.signal?.addEventListener('abort', () => prewriteAborted.resolve(request.signal.reason), { once: true })
        await new Promise((_resolve, reject) => {
          if (request.signal?.aborted) reject(request.signal.reason)
          else request.signal?.addEventListener('abort', () => reject(request.signal.reason), { once: true })
        })
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      const args = JSON.stringify({ code: `await tools.act({ id: ${mainStreamCount} });`, description: `Main turn ${mainStreamCount}` })
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index: 0, id: ToolCallId(`main-${mainStreamCount}`), name: 'run_code', argumentsDelta: args }
      yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId(`main-${mainStreamCount}`), name: 'run_code', arguments: args } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
    },
    async action() { await prewriteStarted.promise },
  })
  try {
    await f.runMainStream()
    await f.execute('await tools.act({ id: 1 });', ToolCallId('main-1'))
    const turn2 = await f.runMainStream()
    assert.ok(await prewriteAborted.promise, 'in-flight prewriter must abort immediately when Racer A finishes first')
    assert.equal(turn2.blocks[0].id, 'main-2')
    assert.equal(JSON.parse(turn2.blocks[0].arguments).code, 'await tools.act({ id: 2 });')
    assert.equal(f.reservedCallIds.length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
  } finally { await f.dispose() }
})

for (const fault of ['early-stop', 'runtime-error']) test(`speculative race Case 4: predecessor ${fault} aborts in-flight prewriter immediately and does NOT arm a race`, async () => {
  const prewriteStarted = Promise.withResolvers()
  const prewriteAborted = Promise.withResolvers()
  let mainStreamCount = 0

  const f = await raceFixture({
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        prewriteStarted.resolve()
        request.signal?.addEventListener('abort', () => prewriteAborted.resolve(request.signal.reason), { once: true })
        await new Promise((_resolve, reject) => {
          if (request.signal?.aborted) reject(request.signal.reason)
          else request.signal?.addEventListener('abort', () => reject(request.signal.reason), { once: true })
        })
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify(fault === 'early-stop' ? { stop: true, reason: 'Grasp slipped' } : { stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      const args = JSON.stringify({ code: `await tools.act({ id: ${mainStreamCount} });`, description: `Main ${mainStreamCount}` })
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index: 0, id: ToolCallId(`main-${mainStreamCount}`), name: 'run_code', argumentsDelta: args }
      yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId(`main-${mainStreamCount}`), name: 'run_code', arguments: args } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
    },
    async action() {
      await prewriteStarted.promise
      if (fault === 'runtime-error') throw new Error('Simulated actuator fault')
    },
  })
  try {
    await f.runMainStream()
    await f.execute('await tools.act({ id: 1 });', ToolCallId('main-1'))
    assert.ok(await prewriteAborted.promise, `prewriter must abort immediately on predecessor ${fault}`)
    // Turn 2 runs straight through Main Agent without any race or admission call!
    const turn2 = await f.runMainStream()
    assert.equal(turn2.blocks[0].id, 'main-2')
    assert.equal(f.adapterRequests.filter(r => r.purpose === 'system1-admission').length, 0)
    assert.equal(f.reservedCallIds.length, 0)
  } finally { await f.dispose() }
})

test('live race mode detaches slow post-body monitor settle after postBodySettleMs and still cancels Racer B fail-closed on late stop', async () => {
  const monitorRelease = Promise.withResolvers()
  const prewriteStarted = Promise.withResolvers()
  const prewriteRelease = Promise.withResolvers()
  const mainTurn2Started = Promise.withResolvers()
  let mainStreamCount = 0

  const f = await raceFixture({
    postBodySettleMs: 25,
    async *onStream(request) {
      if (request.purpose === 'system1-monitor') {
        await monitorRelease.promise
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: true, reason: 'Late background visual slip' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      if (request.purpose === 'system1-prewrite') {
        prewriteStarted.resolve()
        await prewriteRelease.promise
        request.signal?.throwIfAborted()
        const args = JSON.stringify({ code: 'await tools.act({ id: 99 });', description: 'Unsafe speculative continuation' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('pw-late-stop'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('pw-late-stop'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      if (request.purpose === 'system1-admission') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ admit: true, reason: 'Should be canceled by late monitor stop' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      if (mainStreamCount === 1) {
        const args = JSON.stringify({ code: 'await tools.act({ id: 1 });', description: 'Turn 1' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('main-1'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('main-1'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      mainTurn2Started.resolve()
      await delay(60)
      const args = JSON.stringify({ code: 'await tools.act({ id: 2 });', description: 'Main recovery turn 2' })
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index: 0, id: ToolCallId('main-2'), name: 'run_code', argumentsDelta: args }
      yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('main-2'), name: 'run_code', arguments: args } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
    },
    async action(id) {
      if (id === 1) await prewriteStarted.promise
    },
  })
  try {
    await f.runMainStream()
    const t0 = performance.now()
    const res1 = await f.execute('await tools.act({ id: 1 });', ToolCallId('main-1'))
    const elapsed = performance.now() - t0
    assert.equal(res1.results[0].result.isError, false)
    assert.ok(elapsed < 250, `clean body exit must detach slow monitor instead of stalling (took ${elapsed.toFixed(1)}ms)`)
    // Start Turn 2 immediately while Turn 1's background monitor is still in flight.
    const turn2Promise = f.runMainStream()
    await mainTurn2Started.promise
    // Background monitor returns stop=true during the race -> Racer B is canceled fail-closed!
    monitorRelease.resolve()
    await delay(10)
    prewriteRelease.resolve()
    const turn2 = await turn2Promise
    assert.equal(turn2.blocks[0].id, 'main-2', 'Racer A (Main recovery) must win when detached monitor latches stop')
    assert.equal(f.reservedCallIds.length, 0)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
  } finally { monitorRelease.resolve(); prewriteRelease.resolve(); await f.dispose() }
})

test('speculative race mode enforces maxChainedPrograms across race-won turns and resets on the next Main Agent turn', async () => {
  let prewriteCount = 0
  let mainStreamCount = 0
  const f = await raceFixture({
    admission: { maxChainedPrograms: 2 },
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        prewriteCount++
        await delay(25)
        const args = JSON.stringify({ code: `await tools.act({ id: ${100 + prewriteCount} });`, description: `Race chain ${prewriteCount}` })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId(`pw-chain-${prewriteCount}`), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId(`pw-chain-${prewriteCount}`), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      if (request.purpose === 'system1-admission') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ admit: true, reason: 'Admitted in chain test' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      if (mainStreamCount > 1) await delay(80)
      const args = JSON.stringify({ code: `await tools.act({ id: ${mainStreamCount} });`, description: `Main turn ${mainStreamCount}` })
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index: 0, id: ToolCallId(`main-chain-${mainStreamCount}`), name: 'run_code', argumentsDelta: args }
      yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId(`main-chain-${mainStreamCount}`), name: 'run_code', arguments: args } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
    },
  })
  try {
    // Turn 1: Main executes act(1); prewrite 1 is in-flight when act(1) finishes -> enters race.
    await f.runMainStream()
    await f.execute('await tools.act({ id: 1 });', ToolCallId('main-chain-1'))
    // Race 1: prewrite 1 wins (chain depth becomes 1 < 2 -> starts prewrite 2).
    const r1 = await f.runMainStream()
    assert.ok(r1.blocks[0].id.startsWith('s1-prefetch-'), 'first race handoff should win')
    await f.execute(JSON.parse(r1.blocks[0].arguments).code, r1.blocks[0].id)
    // Race 2: prewrite 2 wins (chain depth becomes 2 == maxChainedPrograms -> MUST NOT start prewrite 3!).
    const r2 = await f.runMainStream()
    assert.ok(r2.blocks[0].id.startsWith('s1-prefetch-'), 'second race handoff should win')
    await f.execute(JSON.parse(r2.blocks[0].arguments).code, r2.blocks[0].id)
    assert.equal(prewriteCount, 2, 'must stop starting prewrites once race chain hits maxChainedPrograms=2')
    // Turn 4: Control MUST return to Main Agent (no racing prewrite).
    const r3 = await f.runMainStream()
    assert.equal(r3.blocks[0].id, 'main-chain-4', 'Main Agent must regain control after maxChainedPrograms race handoffs')
    // Executing Main Agent's tool call resets raceChainCounts -> prewrite 3 starts again!
    await f.execute(JSON.parse(r3.blocks[0].arguments).code, r3.blocks[0].id)
    assert.equal(prewriteCount, 3, 'Main Agent turn must reset race chain counter')
  } finally { await f.dispose() }
})

test('wrapExecutor attaches static ptc-system1:execution prompt section once without mutating inner sections', async () => {
  const ctx = new Context()
  const service = createPtcSystem1Service(ctx, { admission: { enabled: true } })
  try {
    const innerSections = [{ name: 'tools:sdk', order: 5000, text: 'sdk', interpolate: false }]
    const inner = {
      sections: innerSections,
      describe: tools => ({ schemas: tools }),
      execute: async () => ({ results: [], concluded: false, additionalContexts: [] }),
    }
    const wrapped = service.wrapExecutor(inner, { canExecute: () => true })
    assert.equal(innerSections.length, 1)
    assert.equal(wrapped.sections.length, 2)
    assert.equal(wrapped.sections[1].name, 'ptc-system1:execution')
    assert.equal(wrapped.sections[1].order, 5050)
    assert.equal(wrapped.sections[1].interpolate, false)
    assert.match(wrapped.sections[1].text, /approach -> grasp -> lift -> carry/)
    assert.match(wrapped.sections[1].text, /Avoid `< 3s` micro-actions/)
    assert.match(wrapped.sections[1].text, /multi-iteration micro-segment `move_to` loops/)
    assert.match(wrapped.sections[1].text, /practical contact tolerances/)
    assert.doesNotMatch(wrapped.sections[1].text, /RoboCasa|skewer|on_table|counter/i)
    const rewrapped = service.wrapExecutor(wrapped, { canExecute: () => true })
    assert.equal(rewrapped.sections.length, 2, 'must not duplicate ptc-system1:execution section')
  } finally {
    service.disposeAdmissions()
  }
})

test('admission Config defaults evaluateTimeoutMs to 25_000 and decide() surfaces externalCancelReason on mid-flight monitor stop', async () => {
  const { Config } = await import('../lib/index.js')
  const parsed = Config({ admission: {} })
  assert.equal(parsed.admission.evaluateTimeoutMs, 25_000)

  const admissionStarted = Promise.withResolvers()
  const f = await fixture({
    admission: { evaluateTimeoutMs: 5000, candidateWaitMs: 500 },
    async infer(request) {
      if (request.purpose === 'system1-prewrite') return candidate
      if (request.purpose === 'system1-admission') {
        admissionStarted.resolve()
        await new Promise((_resolve, reject) => {
          if (request.signal?.aborted) reject(request.signal.reason)
          else request.signal?.addEventListener('abort', () => reject(request.signal.reason), { once: true })
        })
      }
      return { stop: false, reason: 'ok' }
    },
  })
  try {
    const work = f.execute()
    await admissionStarted.promise
    f.service.cancelAdmission(f.agent.id, 'fault_category=collision_or_stuck; must_stop=0.97; stop=true')
    await work
    const adm = f.events('plugin:dsh-ptc-system1/admission').at(-1)
    assert.equal(adm.data.verdict.admit, false)
    assert.match(adm.data.verdict.reason, /fault_category=collision_or_stuck; must_stop=0\.97/)
    assert.doesNotMatch(adm.data.verdict.reason, /Admission fallback: Error/)
  } finally {
    await f.dispose()
  }
})

test('cleanupRacing preserves pending externalCancelReason instead of overwriting with generic main-won race reason', async () => {
  const prewriteStarted = Promise.withResolvers()
  const mainRelease = Promise.withResolvers()
  let mainStreamCount = 0

  const f = await raceFixture({
    async *onStream(request) {
      if (request.purpose === 'system1-prewrite') {
        prewriteStarted.resolve()
        await new Promise((_resolve, reject) => {
          if (request.signal?.aborted) reject(request.signal.reason)
          else request.signal?.addEventListener('abort', () => reject(request.signal.reason), { once: true })
        })
        return
      }
      if (request.purpose === 'system1-monitor') {
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ stop: false, reason: 'ok' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      mainStreamCount++
      if (mainStreamCount === 2) await mainRelease.promise
      const args = JSON.stringify({ code: `await tools.act({ id: ${mainStreamCount} });`, description: `Main turn ${mainStreamCount}` })
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index: 0, id: ToolCallId(`main-${mainStreamCount}`), name: 'run_code', argumentsDelta: args }
      yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId(`main-${mainStreamCount}`), name: 'run_code', arguments: args } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
    },
    async action() { await prewriteStarted.promise },
  })
  try {
    await f.runMainStream()
    await f.execute('await tools.act({ id: 1 });', ToolCallId('main-1'))
    const turn2Promise = f.runMainStream()
    // Simulate mid-race external monitor stop reason before main stream finishes.
    f.service.cancelAdmission(f.agent.id, 'fault_category=collision_or_stuck; must_stop=0.94; stop=true')
    mainRelease.resolve()
    await turn2Promise
    const adm = f.events('plugin:dsh-ptc-system1/admission').at(-1)
    assert.equal(adm.data.verdict.admit, false)
    assert.equal(adm.data.verdict.reason, 'fault_category=collision_or_stuck; must_stop=0.94; stop=true')
  } finally {
    mainRelease.resolve()
    await f.dispose()
  }
})

test('cells with @module/@improve directives defer prewrite until onCallMaterialized fires before physical execution', async () => {
  const listeners = new Map()
  const timeline = []
  const compileDone = Promise.withResolvers()
  const evoCallId = ToolCallId('call-evo-1')
  const f = await fixture({
    beforeProgram: async (cell, exec) => {
      if (cell !== 1) return
      timeline.push('compile-wait')
      await compileDone.promise
      const cbs = listeners.get(exec.callId)
      if (cbs) {
        listeners.delete(exec.callId)
        for (const cb of cbs) cb({
          implementedCount: 1,
          improvedCount: 0,
          catalogDelta: 'Skill Repository Update: skills/demo.demoSkill(target)',
          materializedModules: [{ modulePath: 'skills/demo', source: 'export async function demoSkill(target) { return { ok: true, target } }' }],
        })
      }
    },
    action: async (id) => {
      timeline.push(`physical-run-${id}`)
    },
  })
  f.ctx.provide('codeEvolution', {
    onCallMaterialized(callId, listener) {
      let set = listeners.get(callId)
      if (!set) { set = new Set(); listeners.set(callId, set) }
      set.add(listener)
      return () => {
        const cur = listeners.get(callId)
        if (!cur) return
        cur.delete(listener)
        if (!cur.size) listeners.delete(callId)
      }
    },
  })
  let capturedMaterializedSkills
  f.service.setPrewriter({
    async prewrite(input) {
      timeline.push('prewrite-start')
      capturedMaterializedSkills = input.materializedSkills
      return candidate
    },
  })
  try {
    const evoCode = '// @module skills/demo\n// === COMPOSITION ===\nawait tools.act({ id: 1 });\n'
    const work = f.execute(evoCode, new AbortController().signal, evoCallId)
    await settle()
    // Prewrite must NOT start during compilation before onCallMaterialized fires.
    assert.deepEqual(timeline, ['compile-wait'])
    assert.equal(f.events('plugin:dsh-ptc-system1/prewrite-start').length, 0)
    compileDone.resolve()
    const result = await work
    assert.equal(timeline.indexOf('prewrite-start'), 1, 'prewrite starts right when materialization completes')
    assert.equal(timeline.indexOf('physical-run-1'), 2, 'physical execution runs immediately after materialization callback')
    assert.equal(capturedMaterializedSkills?.implementedCount, 1)
    assert.match(capturedMaterializedSkills?.catalogDelta ?? '', /demoSkill/)
    assert.equal(capturedMaterializedSkills?.materializedModules?.[0]?.modulePath, 'skills/demo')
    assert.match(capturedMaterializedSkills?.materializedModules?.[0]?.source ?? '', /export async function demoSkill/)
    assert.equal(f.events('plugin:dsh-ptc-system1/prewrite-start').length, 1)
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 1)
    assert.match(contextText(result), /Executed the following admitted program/)
  } finally {
    compileDone.resolve()
    await f.dispose()
  }
})

test('fast-path admission skips non-action candidates before capturePostObservation and evaluateAdmission', async () => {
  let captureCalls = 0
  let evaluateCalls = 0
  const prewriteDone = Promise.withResolvers()
  const f = await fixture({
    isActionProgram: code => code.includes('tools.act(') && !code.includes('tools.finish('),
    action: async () => {
      await prewriteDone.promise
      await settle()
    },
    observation: ({ program, sequence }) => {
      captureCalls++
      return { state: { sequence }, program, sequence, images: [image] }
    },
  })
  f.service.setEvaluator({
    name: 'counting-stub',
    async evaluate() {
      return { stop: false, replan: false, reason: 'ok', actualJudgment: true }
    },
    async evaluateAdmission() {
      evaluateCalls++
      return { admit: true, reason: 'should not be called', actualJudgment: true, evaluator: 'counting-stub', latencyMs: 1 }
    },
  })
  f.service.setPrewriter({
    async prewrite() {
      queueMicrotask(() => prewriteDone.resolve())
      return {
        candidateCode: 'console.log(await tools.state({}));',
        assumedContextSummary: 'Inspect state.',
        description: 'Read-only state check',
      }
    },
  })
  try {
    const result = await f.execute('await tools.act({ id: 1 });')
    assert.equal(captureCalls, 0, 'settled non-action candidate must skip observation capture')
    assert.equal(evaluateCalls, 0, 'non-action candidate must never call evaluateAdmission')
    assert.equal(f.events('plugin:dsh-ptc-system1/execution-start').length, 0)
    const admissions = f.events('plugin:dsh-ptc-system1/admission')
    assert.equal(admissions.length, 1)
    assert.equal(admissions[0].data.verdict.admit, false)
    assert.equal(admissions[0].data.verdict.evaluator, 'host-admission')
    assert.match(admissions[0].data.verdict.reason, /Host skipped a non-action candidate/)
    assert.equal(result.additionalContexts.length, 0, 'host non-action skip must not pollute main agent inbox')
  } finally {
    prewriteDone.resolve()
    await f.dispose()
  }
})
