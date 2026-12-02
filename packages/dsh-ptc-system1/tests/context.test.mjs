import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createToolResultMessage, createUserMessage, offloadedImageText, ToolCallId } from '@deepseek-ai/dsh-llm'
import { Config, createPtcSystem1Service, ReadOnlySystem1Prewriter, RunMonitorScope, SubagentForkSystem1Evaluator } from '../lib/index.js'
import { buildInTurnPrewriteContext, buildSystem1Context, decisionsInput, mainInTurnPrewritePrefix, mainIsomorphicPrewritePrefix, mainVisibleMessages, prefixImageDropCount, System1JudgeHistory } from '../lib/context.js'
import { buildSystem1Prompt, summarizeStateTransitions } from '../lib/evaluator.js'
import { admissionInput, contextFixture, currentArguments, image, judgment, monitorInput, png, signal } from './context-fixture.mjs'

for (const admission of [false, true]) test(`chat ${admission ? 'admission' : 'monitor'} shares exact public main prefix, history and current images`, async () => {
  const f = contextFixture(), requests = []
  f.ctx.llm = { async prepareCall(config) { return { config, async *stream(request) {
    requests.push(request)
    yield { type: 'reasoning-delta', index: 0, text: 'PRIVATE_OUTPUT_REASONING' }
    yield { type: 'text-delta', index: 1, text: JSON.stringify(admission ? { admit: true, reason: 'Current assumptions hold.' } : { stop: false, reason: 'Precise normal motion.' }) }
    yield { type: 'usage', usage: { inputTokens: 100, outputTokens: 12 } }
    yield { type: 'finish', reason: { kind: 'stop' }, replayState: { private: 'PRIVATE_OUTPUT_REPLAY' } }
  } } } }
  const history = [judgment('old-run', 1), judgment('old-run', 2), judgment('current-run', 3)]
  const evaluator = new SubagentForkSystem1Evaluator(f.ctx, {}, () => history)
  const verdict = await (admission ? evaluator.evaluateAdmission(admissionInput(f.agent)) : evaluator.evaluate(monitorInput(f.agent)))
  assert.equal(verdict.actualJudgment, true)
  const request = requests[0], prefix = mainVisibleMessages(f.agent)
  assert.deepEqual(request.messages.slice(0, prefix.length), prefix)
  assert.equal(request.system, '', 'must not prepend a replacement system prompt ahead of the main prefix')
  assert.deepEqual(request.tools, [])
  assert.equal(request.provider, 'main-chat')
  assert.equal(request.messages.length, prefix.length + 4)
  const appended = request.messages.slice(prefix.length)
  assert.deepEqual(appended.slice(0, -1).map(message => message.content[1].attachment.name), ['old-run-step-1-front', 'old-run-step-2-front', 'current-run-step-3-front'])
  assert.match(appended.at(-1).content[0].text, /CURRENT STEP/)
  assert.deepEqual(appended.at(-1).content.filter(block => block.type === 'image').map(block => block.attachment.name), admission ? ['post-front'] : ['current-front', 'current-wrist'])
  const serialized = JSON.stringify(request)
  const open = prefix.flatMap(message => message.content).find(block => block.text?.startsWith('CURRENT COMMITTED TOOL CALL'))
  assert.equal(JSON.parse(open.text.split('\n').slice(1).join('\n')).arguments, currentArguments)
  assert.doesNotMatch(serialized, /PRIVATE_|fake.*result|still running.*toolCallId/)
  assert.equal(request.messages.filter(message => message.role === 'tool').length, 1)
  const events = f.session.snapshotEvents().filter(event => event.type.startsWith('plugin:dsh-ptc-system1/'))
  const audit = JSON.stringify(events)
  assert.doesNotMatch(audit, /PRIVATE_|data:image|base64|authorization|Put the cup/)
  assert.ok(!audit.includes(png))
  const end = events.at(-1).data
  assert.equal(end.status, 'completed')
  assert.equal(end.context.prefixMessages, prefix.length)
  assert.equal(end.context.prefixImages, 2)
  assert.equal(end.context.historyImages, 3)
  assert.equal(end.context.currentImages, admission ? 1 : 2)
  assert.match(end.context.prefixSha256, /^[0-9a-f]{64}$/)
})

test('chat appends quoted executor program only to current evidence, preserving the prefix and all existing prompt text', async () => {
  const f = contextFixture(), requests = []
  f.ctx.llm = { async prepareCall(config) { return { config, async *stream(request) {
    requests.push(request)
    yield { type: 'text-delta', index: 0, text: '{"stop":false,"reason":"Action completed normally."}' }
    yield { type: 'finish', reason: { kind: 'stop' } }
  } } } }
  const executorProgram = { origin: 'system1-admission', callId: 'host-admitted-root', name: 'run_code',
    arguments: '{ "code": "// PRIVATE_CANDIDATE_CODE\\nawait tools.place({target: \\"pad\\"});", "description": "place" }' }
  const plain = monitorInput(f.agent)
  const input = { ...plain, executorProgram }
  const before = JSON.stringify(f.session.deriveMessages())
  const prompt = buildSystem1Prompt(input)
  assert.equal(prompt.replace(`,"executorProgram":${JSON.stringify(executorProgram)}`, ''), buildSystem1Prompt(plain))
  // Verify prior steps retain bounded non-image observationState for state-transition comparison.
  const withPrior = buildSystem1Prompt({
    ...plain,
    previousSteps: [
      { ...plain.step, stepIndex: 1, toolName: 'set_gripper', args: { gripper: 1 }, observation: { state: { gripper_opening: 0.036, held: true }, images: [image('prior-should-not-inline')] } },
    ],
  })
  const priorJson = JSON.parse(withPrior.split('PREVIOUS MONITORED STEPS:\n')[1].split('\n')[0])
  assert.equal(priorJson.length, 1)
  assert.deepEqual(priorJson[0].observationState, { gripper_opening: 0.036, held: true })
  assert.deepEqual(priorJson[0].args, { gripper: 1 })
  assert.doesNotMatch(withPrior, /prior-should-not-inline/)
  await new SubagentForkSystem1Evaluator(f.ctx).evaluate(input)
  const request = requests[0], prefix = mainVisibleMessages(f.agent)
  assert.equal(JSON.stringify(request.messages.slice(0, prefix.length)), JSON.stringify(prefix))
  const evidence = JSON.parse(request.messages.at(-1).content[0].text.split('CURRENT STEP EVIDENCE:\n')[1].split('\n')[0])
  assert.deepEqual(evidence.executorProgram, executorProgram)
  assert.equal(Object.keys(evidence).at(-1), 'executorProgram')
  assert.deepEqual(Object.keys(evidence.executorProgram), ['origin', 'callId', 'name', 'arguments'])
  assert.equal(JSON.stringify(f.session.deriveMessages()), before)
  assert.equal(request.messages.filter(message => message.role === 'tool').length, 1)
  const audit = JSON.stringify(f.session.snapshotEvents().filter(event => event.type.startsWith('plugin:dsh-ptc-system1/')))
  assert.doesNotMatch(audit, /PRIVATE_|executorProgram|host-admitted-root|data:image|base64/)
})

test('prewriter freezes the complete public prefix before async prepareCall and preserves route reasoningEffort without future observations', async () => {
  const f = contextFixture(), requests = [], preparing = Promise.withResolvers()
  const prefix = mainVisibleMessages(f.agent)
  f.agent.options = { provider: 'main-chat', model: 'main-model', reasoningEffort: 'high' }
  f.agent.model = { current: () => ({ provider: 'main-chat', model: 'main-model', reasoningEffort: 'high' }) }
  f.ctx.llm = {
    async prepareCall(config) {
      await preparing.promise
      return { config, async *stream(request) {
        requests.push(request)
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ candidateCode: '', assumedContextSummary: 'No next program proposed.', description: 'Decline' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
      } }
    },
  }
  const author = new ReadOnlySystem1Prewriter(f.ctx)
  const work = author.prewrite({ agent: f.agent, runId: 'prewrite-run', currentCode: JSON.parse(currentArguments).code,
    context: 'Host supplement: use only the registered named-object calls.', signal: signal() })
  f.session.append('tool/result', { turn: 1, step: 2, message: createToolResultMessage({ callId: 'open-call', isError: false,
    content: [{ type: 'text', text: 'LATE_PENDING_RESULT' }, { type: 'image', attachment: f.ref('late-front') }] }) }, { surfaceOp: 'append' })
  preparing.resolve()
  assert.equal(await work, undefined)
  const request = requests[0]
  assert.deepEqual(request.messages.slice(0, prefix.length), prefix)
  assert.equal(request.messages.length, prefix.length + 1)
  assert.equal(request.system, '')
  assert.deepEqual(request.tools, [])
  assert.equal(request.reasoningEffort, 'high')
  assert.deepEqual(request.messages.slice(0, 2).map(message => message.role), ['system', 'developer'])
  assert.equal(request.messages.filter(message => message.role === 'tool').length, 1)
  assert.deepEqual(request.messages.flatMap(message => message.content).filter(block => block.type === 'image')
    .map(block => block.attachment.name), ['initial-front', 'state-front'])
  const instructions = request.messages.at(-1).content[0].text
  assert.match(instructions, /Host supplement: use only the registered named-object calls/)
  assert.match(instructions, /self-contained/)
  assert.match(instructions, /Missing information is unknown, not positive evidence/)
  assert.match(instructions, /distinguish a further bounded invocation from replaying an already completed goal/)
  assert.match(instructions, /live completion, terminal-state and failure guards supported by that API/)
  assert.match(instructions, /independent admission judge must still verify fresh state and views/)
  assert.match(instructions, /If safe resumption is not established by the visible contract and context, decline/)
  assert.ok(instructions.includes(JSON.parse(currentArguments).code))
  assert.doesNotMatch(JSON.stringify(request), /PRIVATE_|LATE_PENDING_RESULT|late-front/)
  const end = f.session.snapshotEvents().find(event => event.type === 'plugin:dsh-ptc-system1/inference-end').data
  assert.equal(end.purpose, 'system1-prewrite')
  assert.equal(end.context.prefixMessages, prefix.length)
  assert.equal(end.context.prefixImages, 2)
  assert.equal(end.context.currentImages, 0)
  assert.equal(end.context.recentJudgments, 0)
  assert.doesNotMatch(JSON.stringify(end), /PRIVATE_|data:image|base64|Put the cup/)
})

test('prewriter progress exposes only non-whitespace public text counts, never reasoning or transport frames', async () => {
  const f = contextFixture(), progress = []
  const text = JSON.stringify({ candidateCode: '', assumedContextSummary: 'No next program proposed.', description: 'Decline' })
  const privateRead = () => assert.fail('private reasoning and replay payloads must not be inspected')
  f.ctx.llm = {
    async resolveModelInfo() { return {} },
    async prepareCall(config) { return { config, async *stream() {
      yield { type: 'block-start', index: 0, blockType: 'reasoning', get text() { return privateRead() } }
      yield { type: 'reasoning-delta', index: 0, get text() { return privateRead() } }
      yield { type: 'block-end', index: 0, block: { type: 'reasoning', get text() { return privateRead() }, get signature() { return privateRead() } } }
      yield { type: 'usage', usage: { inputTokens: 12, outputTokens: 3 } }
      yield { type: 'block-start', index: 1, blockType: 'text' }
      yield { type: 'text-delta', index: 1, text: ' \t\r\n' }
      yield { type: 'text-delta', index: 1, text }
      yield { type: 'block-end', index: 1, block: { type: 'text', text } }
      yield { type: 'finish', reason: { kind: 'stop' }, get replayState() { return privateRead() } }
    } } },
  }
  const author = new ReadOnlySystem1Prewriter(f.ctx)
  assert.equal(await author.prewrite({ agent: f.agent, runId: 'numeric-progress', currentCode: 'return 1',
    context: '', signal: signal(), onVisibleText: (...args) => progress.push(args) }), undefined)
  assert.deepEqual(progress, [[text.replace(/\s/g, '').length]])
  const end = f.session.snapshotEvents().find(event => event.type === 'plugin:dsh-ptc-system1/inference-end').data
  assert.equal(end.status, 'completed')
  assert.equal(end.response, text)
  assert.deepEqual(end.usage, { inputTokens: 12, outputTokens: 3 })
})

test('prewriter refuses an oversized complete prefix instead of dropping instructions or images', async () => {
  for (const config of [{ contextMaxImages: 1 }, { contextMaxBytes: 100 }, { contextMaxPixels: 1 }]) {
    const f = contextFixture()
    let prepared = 0
    f.ctx.llm = {
      async resolveModelInfo() { return {} },
      async prepareCall() { prepared++; assert.fail('an incomplete prefix must not be sent to the model') },
    }
    const author = new ReadOnlySystem1Prewriter(f.ctx, config)
    await assert.rejects(author.prewrite({ agent: f.agent, runId: 'bounded-prewrite',
      currentCode: JSON.parse(currentArguments).code, context: '', signal: signal() }), /System 1 inference failed/)
    assert.equal(prepared, 0)
  }
})

test('native wire keeps closed calls and exact current call context, without a synthetic result', async () => {
  const f = contextFixture()
  const prefix = mainVisibleMessages(f.agent)
  const wire = await decisionsInput(f.ctx, prefix, signal())
  assert.deepEqual(wire.slice(0, 2).map(item => item.role), ['system', 'developer'])
  assert.equal(wire.filter(item => item.type === 'function_call').length, 1)
  assert.equal(wire.find(item => item.type === 'function_call').call_id, 'closed-call')
  assert.equal(wire.find(item => item.type === 'function_call').arguments, '{"code":"return await tools.state({});"}')
  assert.equal(wire.filter(item => item.type === 'function_call_output').length, 1)
  assert.equal(wire.find(item => item.type === 'function_call_output').call_id, 'closed-call')
  const current = wire.at(-1).content.find(part => part.text?.startsWith('CURRENT COMMITTED TOOL CALL'))
  assert.deepEqual(JSON.parse(current.text.split('\n').slice(1).join('\n')), { id: 'open-call', name: 'run_code', arguments: currentArguments })
  assert.equal(f.reads.length, 2)
  assert.doesNotMatch(JSON.stringify(wire), /PRIVATE_/)
})

test('Responses composite ids pair multiple historical results without changing the source log', async () => {
  const f = contextFixture()
  const ids = ['call_move|fc_first', 'call_state|fc_second']
  const messages = [{ role: 'assistant', content: ids.map(id => ({ type: 'tool-call', id, name: 'run_code', arguments: '{}' })) },
    ...ids.map((id, index) => ({ role: 'tool', toolCallId: id, content: index ? [{ type: 'text', text: 'observed' }] : [] }))]
  const wire = await decisionsInput(f.ctx, messages, signal())
  assert.deepEqual(wire.map(item => [item.type, item.call_id]), [
    ['function_call','call_move'], ['function_call','call_state'], ['function_call_output','call_move'], ['function_call_output','call_state']])
  assert.deepEqual(messages[0].content.map(block => block.id), ids)
})

test('reasoning/replay getters are not consumed and offloaded images are not resurrected', async () => {
  const f = contextFixture()
  const hidden = { type: 'reasoning', get text() { assert.fail('private reasoning must not be read') } }
  const agent = { session: { deriveMessages: () => [
    { role: 'assistant', source: { kind: 'model', provider: 'p', model: 'm', get replayState() { assert.fail('private replay must not be read') } }, content: [hidden, { type: 'text', text: 'Visible public intent.' }] },
    { role: 'user', content: [{ type: 'image', attachment: f.ref('offloaded'), offloaded: true }] },
  ] } }
  const messages = mainVisibleMessages(agent)
  const wire = await decisionsInput(f.ctx, messages, signal())
  assert.equal(f.reads.length, 0)
  assert.equal(messages[0].content.length, 1)
  assert.ok(!('replayState' in messages[0].source))
  assert.match(JSON.stringify(wire), /Visible public intent/)
  assert.equal(wire.flatMap(item => item.content ?? []).filter(part => part.type === 'input_image').length, 0)
})

test('empty completed tool results remain closed protocol pairs', async () => {
  const f = contextFixture()
  const messages = mainVisibleMessages({ session: { deriveMessages: () => [
    { role: 'assistant', source: { kind: 'model', provider: 'p', model: 'm' }, content: [{ type: 'tool-call', name: 'empty', id: 'done', arguments: '{}' }] },
    { role: 'tool', toolCallId: 'done', content: [] },
  ] } })
  const wire = await decisionsInput(f.ctx, messages, signal())
  assert.deepEqual(wire[1], { type: 'function_call_output', call_id: 'done', output: '' })
})

test('episode history is ordered by actions despite out-of-order judgments, bounded across runs, and isolated', () => {
  const history = new System1JudgeHistory({ recentJudgmentsWindow: 3 })
  history.record('episode', judgment('run1', 2, 1))
  history.record('episode', judgment('run1', 1, 1))
  history.record('episode', judgment('run2', 1, 1))
  assert.deepEqual(history.recent('episode').map(entry => [entry.runId, entry.stepIndex]), [['run1', 1], ['run1', 2], ['run2', 1]])
  history.record('episode', judgment('run2', 2, 2))
  assert.deepEqual(history.recent('episode').map(entry => [entry.runId, entry.stepIndex]), [['run1', 2], ['run2', 1], ['run2', 2]])
  history.record('other-episode', judgment('other', 1))
  assert.equal(history.recent('other-episode').length, 1)
  const fallback = judgment('fallback', 1, 3)
  history.record('episode', { ...fallback, verdict: { ...fallback.verdict, actualJudgment: false } })
  assert.equal(history.recent('episode').at(-1).runId, 'run2')
  history.clear('episode')
  assert.deepEqual(history.recent('episode'), [])
  assert.equal(history.recent('other-episode').length, 1)
})

test('history releases oversized entries and obeys both byte and image budgets', () => {
  const history = new System1JudgeHistory({ historyMaxImages: 1, historyMaxBytes: 2000 })
  history.record('agent', judgment('r', 1))
  history.record('agent', judgment('r', 2))
  assert.deepEqual(history.recent('agent').map(entry => entry.stepIndex), [2])
  history.record('agent', { ...judgment('r', 3), resultText: 'too large'.repeat(1000) })
  assert.deepEqual(history.recent('agent'), [])
})

test('request windows keep mandatory prefix/current images, select newest complete judgments, and reject overflow', async () => {
  const f = contextFixture()
  const history = [judgment('r', 1), judgment('r', 2), judgment('r', 3)]
  const current = { text: 'CURRENT STEP: latest evidence.', images: [image('current')] }
  const context = await buildSystem1Context(f.ctx, f.agent, current, history, { contextMaxImages: 4 }, signal())
  assert.equal(context.stats.prefixImages, 2)
  assert.equal(context.stats.recentJudgments, 1)
  assert.equal(context.stats.images, 4)
  assert.equal(context.messages.at(-2).content[1].attachment.name, 'r-step-3-front')
  assert.equal(context.messages.at(-1).content[1].attachment.name, 'current')
  await assert.rejects(buildSystem1Context(f.ctx, f.agent, current, history, { contextMaxImages: 2 }, signal()), /prefix and current evidence/)
  await assert.rejects(buildSystem1Context(f.ctx, f.agent, current, history, { contextMaxBytes: 20 }, signal()), /context limits/)
  await assert.rejects(buildSystem1Context(f.ctx, f.agent, current, history, { contextMaxPixels: 2 }, signal()), /context limits/)
})

test('real monitor scopes share judged records across runs and retain no unbounded summary image copies', async () => {
  const f = contextFixture(), inputs = [], pending = new Map()
  const service = createPtcSystem1Service(f.ctx)
  service.setEvaluator({ name: 'ordered-fixture', evaluate(input) {
    inputs.push(input)
    const deferred = Promise.withResolvers()
    pending.set(`${input.runId}:${input.step.stepIndex}`, deferred)
    return deferred.promise
  } })
  const spec = { owner: 'robot', toolName: 'move', async captureObservation() { return { state: { moved: true }, images: [image('frame')] } } }
  const step = async run => run.recordStepAndEvaluate(spec, { name: 'move', token: Symbol(), signal: signal() }, {}, { content: [{ type: 'text', text: 'ok' }] })
  const verdict = { stop: false, replan: false, reason: 'normal', actualJudgment: true }
  const first = new RunMonitorScope(service, f.agent, signal())
  await step(first); await step(first)
  pending.get(`${first.runId}:2`).resolve(verdict)
  await Promise.resolve(); await Promise.resolve()
  pending.get(`${first.runId}:1`).resolve(verdict)
  const summary = await first.settle()
  assert.deepEqual(service.recentJudgments(f.agent.id).map(entry => entry.stepIndex), [1, 2])
  assert.ok(summary.steps.every(entry => entry.observation.images === undefined))
  const second = new RunMonitorScope(service, f.agent, signal())
  await step(second)
  assert.deepEqual(inputs.at(-1).recentJudgments.map(entry => entry.stepIndex), [1, 2])
  pending.get(`${second.runId}:1`).resolve(verdict)
  await second.settle()
  assert.equal(service.recentJudgments(f.agent.id).length, 3)
  service.clearAgentHistory(f.agent.id)
  assert.deepEqual(service.recentJudgments(f.agent.id), [])
})

for (const admission of [false, true]) test(`chat ${admission ? 'admission' : 'monitor'} emits the independent context-source hook without wire contents`, async () => {
  const f = contextFixture(), history = [judgment('prior', 1)]
  let source, observed = false
  f.ctx.parallel = async (event, value) => {
    assert.equal(event, 'system1/context-source')
    assert.equal(f.admissions.length, 0)
    source = value
    await Promise.resolve()
    observed = true
  }
  f.ctx.llm = { async prepareCall(config) {
    assert.equal(observed, true)
    return { config, async *stream() {
      yield { type: 'text-delta', index: 0, text: JSON.stringify(admission ? { admit: true, reason: 'safe' } : { stop: false, reason: 'normal' }) }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } }
  } }
  const evaluator = new SubagentForkSystem1Evaluator(f.ctx, {}, () => history)
  const input = admission ? admissionInput(f.agent) : monitorInput(f.agent)
  await (admission ? evaluator.evaluateAdmission(input) : evaluator.evaluate(input))
  assert.equal(source.input, input)
  assert.equal(source.history, history)
  assert.equal(source.agent, f.agent)
  assert.ok(!('wire' in source) && !('messages' in source))
  assert.equal(source.inferenceId, f.session.snapshotEvents().at(-1).data.inferenceId)
})

test('judgment observers see every actual attempt, including oversized entries that clear history', () => {
  const f = contextFixture(), accepted = []
  f.ctx.emit = (event, value) => {
    assert.equal(event, 'system1/judgment')
    accepted.push(value)
  }
  const service = createPtcSystem1Service(f.ctx, { historyMaxBytes: 2000 })
  const entry = judgment('run', 1)
  service.recordJudgment(f.agent.id, entry)
  assert.deepEqual(accepted, [{ agentId: f.agent.id, entry, retained: true }])
  service.recordJudgment(f.agent.id, { ...entry, stepIndex: 2, verdict: { ...entry.verdict, actualJudgment: false } })
  service.recordJudgment(f.agent.id, { ...judgment('run', 3), resultText: 'oversized'.repeat(1000) })
  assert.equal(accepted.length, 2, 'host fallback judgments are excluded, oversized actual judgments remain observable')
  assert.equal(accepted[1].entry.stepIndex, 3)
  assert.equal(accepted[1].retained, false)
  assert.deepEqual(service.recentJudgments(f.agent.id), [])
})

test('isomorphic prewriter preserves closed-turn reasoning and replayState for KV cache, handles open call cleanly, never touches private getters in audit/stats, and keeps all prefix images despite prefixMaxImages', async () => {
  const f = contextFixture(), requests = []
  const publicPrefix = mainVisibleMessages(f.agent)
  const expectedPrefixSha = (await buildSystem1Context(f.ctx, f.agent, { text: 'probe' }, [], {}, signal(), publicPrefix)).stats.prefixSha256
  // Add an already-offloaded historical image plus throwing getters on reasoning/replayState.
  const baseDerived = f.session.deriveMessages()
  const closedAssistantIndex = baseDerived.findIndex(m => m.role === 'assistant')
  const openAssistantIndex = baseDerived.length - 1
  const closedWithGetters = {
    ...baseDerived[closedAssistantIndex],
    source: {
      kind: 'model', provider: 'main-chat', model: 'main-model',
      get replayState() { assert.fail('audit/stats must never read closed replayState') },
    },
    content: baseDerived[closedAssistantIndex].content.map(block => block.type === 'reasoning'
      ? { type: 'reasoning', get text() { assert.fail('audit/stats must never read closed reasoning text') }, get signature() { assert.fail('audit/stats must never read closed reasoning signature') } }
      : block),
  }
  const openWithGetters = {
    ...baseDerived[openAssistantIndex],
    source: {
      kind: 'model', provider: 'main-chat', model: 'main-model',
      get replayState() { assert.fail('open assistant replayState must never be read') },
    },
    content: baseDerived[openAssistantIndex].content.map(block => block.type === 'reasoning'
      ? { type: 'reasoning', get text() { assert.fail('open assistant reasoning text must never be read') } }
      : block),
  }
  const offloadedMsg = { role: 'user', content: [{ type: 'image', attachment: f.ref('already-offloaded'), offloaded: true }] }
  const derivedWithGetters = baseDerived.map((m, idx) =>
    idx === closedAssistantIndex ? closedWithGetters : idx === openAssistantIndex ? openWithGetters : m)
  derivedWithGetters.splice(2, 0, offloadedMsg)

  const origDerive = f.session.deriveMessages.bind(f.session)
  f.session.deriveMessages = () => derivedWithGetters
  const getterAgent = f.agent

  f.ctx.llm = {
    async prepareCall(config) {
      return { config, async *stream(request) {
        requests.push(request)
        const args = JSON.stringify({ code: 'await tools.move({ x: 0.4 });', description: 'Continue' })
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: ToolCallId('iso-pw-1'), name: 'run_code', argumentsDelta: args }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: ToolCallId('iso-pw-1'), name: 'run_code', arguments: args } }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
      } }
    },
  }

  const mainRequest = {
    sessionId: f.session.id,
    provider: 'main-chat',
    model: 'main-model',
    system: 'Main system',
    tools: [{ name: 'run_code', description: 'Run code', parameters: { type: 'object', properties: { code: { type: 'string' } }, required: ['code'] } }],
  }

  // Configure aggressive prefixMaxImages=1: isomorphic prewriter MUST ignore it to preserve KV cache!
  const author = new ReadOnlySystem1Prewriter(f.ctx, { prefixMaxImages: 1 })
  const candidate = await author.prewrite({
    agent: getterAgent, runId: 'iso-kv-check', currentCode: JSON.parse(currentArguments).code,
    context: '', signal: signal(), mainRequest,
  })
  assert.ok(candidate)
  assert.equal(requests.length, 1)
  const sentPrefix = requests[0].messages.slice(0, -1)
  // Closed turns (including offloaded marker, reasoning block, and source.replayState) stay verbatim by reference!
  assert.equal(sentPrefix[2], offloadedMsg)
  assert.equal(sentPrefix[closedAssistantIndex + 1], closedWithGetters)
  assert.equal(sentPrefix[closedAssistantIndex + 1].content.some(b => b.type === 'reasoning'), true)
  assert.equal(Object.hasOwn(sentPrefix[closedAssistantIndex + 1].source, 'replayState'), true)
  // Open executing assistant message stays verbatim by reference (preserving reasoning, replayState, and open tool-call)
  // and is paired with a role: 'tool' in-progress background continuation message.
  const sentOpen = sentPrefix.at(-1)
  assert.equal(sentOpen.role, 'assistant')
  assert.equal(sentOpen.content.some(b => b.type === 'reasoning'), true)
  assert.equal(Object.hasOwn(sentOpen.source, 'replayState'), true)
  const openToolCall = sentOpen.content.find(b => b.type === 'tool-call')
  assert.ok(openToolCall, 'open assistant tool-call must stay intact for background in-progress continuation')
  const continuationMsg = requests[0].messages.at(-1)
  assert.equal(continuationMsg.role, 'tool')
  assert.equal(continuationMsg.toolCallId, openToolCall.id)
  assert.equal(continuationMsg.isError, false)
  assert.match(continuationMsg.content[0].text, /^\[IN PROGRESS — BACKGROUND EXECUTION/)
  // All active prefix images (2) must remain intact despite prefixMaxImages=1!
  const activeImages = sentPrefix.flatMap(m => m.content).filter(b => b.type === 'image' && !b.offloaded)
  assert.equal(activeImages.length, 2)
  assert.equal(f.reads.length, 0)

  // Verify audit logs contain zero private sentinels and match public stats.
  const events = f.session.snapshotEvents().filter(e => e.type.startsWith('plugin:dsh-ptc-system1/'))
  const audit = JSON.stringify(events)
  assert.doesNotMatch(audit, /PRIVATE_|replayState/)
  const end = events.at(-1).data
  assert.equal(end.context.prefixImages, 2)
  assert.equal(end.context.prefixMessages, sentPrefix.length)

  // Verify route mismatch falls back to mainVisibleMessages (strips closed & open reasoning/replayState and appends user prompt).
  const switchedAgent = {
    ...f.agent,
    options: { provider: 'other-provider', model: 'other-model' },
    model: { current: () => ({ provider: 'other-provider', model: 'other-model' }) },
  }
  await author.prewrite({
    agent: switchedAgent, runId: 'iso-mismatch-check', currentCode: JSON.parse(currentArguments).code,
    context: '', signal: signal(), mainRequest,
  })
  const mismatchPrefix = requests[1].messages.slice(0, -1)
  assert.equal(mismatchPrefix.flatMap(m => m.content).some(b => b.type === 'reasoning'), false)
  assert.equal(mismatchPrefix.filter(m => m.role === 'assistant').some(m => 'replayState' in m.source), false)
  assert.equal(requests[1].messages.at(-1).role, 'user')

  // Verify public prefixSha256 matches mainVisibleMessages on plain contextFixture (without extra offloaded msg).
  f.session.deriveMessages = origDerive
  const isoPlain = mainIsomorphicPrewritePrefix(f.agent)
  const builtIso = await buildSystem1Context(f.ctx, f.agent, { text: 'probe' }, [], {}, signal(), isoPlain)
  assert.equal(builtIso.stats.prefixSha256, expectedPrefixSha)
  assert.equal(builtIso.stats.prefixImages, 2)
})

test('prefixMaxImages caps prefix images to newest N without mutating session, preserves history and current images, and validates config bounds', async () => {
  const f = contextFixture()
  // Append 3 more user images so prefix has 5 un-offloaded images total: initial-front, state-front, cam-3, cam-4, cam-5.
  for (const name of ['cam-3', 'cam-4', 'cam-5']) {
    f.session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [
      { type: 'text', text: `Scene ${name}` },
      { type: 'image', attachment: f.ref(name) },
    ] }), { surfaceOp: 'append' })
  }
  const beforeSession = JSON.stringify(f.session.deriveMessages())
  const history = [judgment('r', 1), judgment('r', 2)]
  const current = { text: 'CURRENT STEP: check placement.', images: [image('current-front'), image('current-wrist')] }

  // Default (prefixMaxImages undefined) keeps all 5 prefix images.
  assert.equal(Config({}).prefixMaxImages, undefined)
  const unbounded = await buildSystem1Context(f.ctx, f.agent, current, history, {}, signal())
  assert.equal(unbounded.stats.prefixImages, 5)
  assert.equal(unbounded.stats.images, 9)

  // prefixMaxImages: 2 keeps only cam-4 and cam-5 in prefix, offloads initial-front, state-front, cam-3.
  const capped = await buildSystem1Context(f.ctx, f.agent, current, history, { prefixMaxImages: 2 }, signal())
  const cappedPrefix = capped.messages.slice(0, capped.stats.prefixMessages)
  assert.equal(capped.stats.prefixImages, 2)
  assert.equal(capped.stats.historyImages, 2)
  assert.equal(capped.stats.currentImages, 2)
  assert.equal(capped.stats.images, 6)
  assert.deepEqual(
    cappedPrefix.flatMap(m => m.content).filter(b => b.type === 'image').map(b => b.attachment.name),
    ['cam-4', 'cam-5'],
  )
  const prefixTexts = cappedPrefix.flatMap(m => m.content).filter(b => b.type === 'text').map(b => b.text)
  for (const dropped of ['initial-front', 'state-front', 'cam-3']) {
    assert.ok(prefixTexts.includes(offloadedImageText(f.ref(dropped))), `expected offloaded placeholder for ${dropped}`)
  }
  // All text messages remain intact and session is completely unmutated.
  assert.ok(prefixTexts.some(t => t.includes('Put the cup on the marked pad')))
  assert.ok(prefixTexts.some(t => t.includes('Scene cam-3')))
  assert.equal(JSON.stringify(f.session.deriveMessages()), beforeSession)
  assert.equal(f.reads.length, 0)

  // prefixMaxImages: 0 offloads all 5 prefix images while keeping history + current images.
  const zeroPrefix = await buildSystem1Context(f.ctx, f.agent, current, history, { prefixMaxImages: 0 }, signal())
  assert.equal(zeroPrefix.stats.prefixImages, 0)
  assert.equal(zeroPrefix.stats.historyImages, 2)
  assert.equal(zeroPrefix.stats.currentImages, 2)
  assert.equal(zeroPrefix.stats.images, 4)

  // Legacy JSON prewriter also ignores prefixMaxImages so prewrite never drops prefix images.
  const prewriteRequests = []
  f.ctx.llm = {
    async prepareCall(config) {
      return { config, async *stream(request) {
        prewriteRequests.push(request)
        yield { type: 'text-delta', index: 0, text: JSON.stringify({ candidateCode: '', assumedContextSummary: '', description: '' }) }
        yield { type: 'finish', reason: { kind: 'stop' } }
      } }
    },
  }
  await new ReadOnlySystem1Prewriter(f.ctx, { prefixMaxImages: 1 }).prewrite({
    agent: f.agent, runId: 'legacy-pw-no-cap', currentCode: 'await tools.state({})', context: '', signal: signal(),
  })
  assert.equal(prewriteRequests[0].messages.slice(0, -1).flatMap(m => m.content).filter(b => b.type === 'image').length, 5)

  // Service config bounds validation for prefixMaxImages (0..128 safe integer).
  for (const valid of [0, 6, 128]) {
    const svc = createPtcSystem1Service(f.ctx, { prefixMaxImages: valid })
    assert.equal(svc.config.prefixMaxImages, valid)
    svc.disposeAdmissions()
  }
  for (const invalid of [-1, 129, 1.5, Number.NaN]) {
    assert.throws(() => createPtcSystem1Service(f.ctx, { prefixMaxImages: invalid }), /Invalid System 1 prefixMaxImages/)
  }
})

test('prefixImageDropCount and buildSystem1Context preserve an identical KV-cache prefix across consecutive visual turns while respecting hard bounds', async () => {
  // Zero eviction up to cap; stride-quantized compaction above cap (stride = min(12, floor(limit/2))).
  assert.equal(prefixImageDropCount(0, 36), 0)
  assert.equal(prefixImageDropCount(36, 36), 0)
  for (let total = 37; total <= 48; total++) {
    assert.equal(prefixImageDropCount(total, 36), 12, `total=${total} should stay on drop=12 stride`)
    assert.ok(total - prefixImageDropCount(total, 36) <= 36)
  }
  for (let total = 49; total <= 60; total++) {
    assert.equal(prefixImageDropCount(total, 36), 24, `total=${total} should stay on drop=24 stride`)
    assert.ok(total - prefixImageDropCount(total, 36) <= 36)
  }
  assert.equal(prefixImageDropCount(5, 0), 5)
  assert.equal(prefixImageDropCount(3, 1), 2)
  assert.equal(prefixImageDropCount(5, 2), 3)

  // Consecutive turns below cap (limit=6, stride=3): prefix messages stay byte-for-byte immutable.
  const f = contextFixture()
  const current = { text: 'CURRENT STEP: verify progress.', images: [image('cur')] }
  const turn1 = await buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6 }, signal())
  const p1 = turn1.messages.slice(0, turn1.stats.prefixMessages)
  assert.equal(turn1.stats.prefixImages, 2)

  const appendImageTurn = name => {
    f.session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [
      { type: 'text', text: `Turn ${name}` },
      { type: 'image', attachment: f.ref(name) },
    ] }), { surfaceOp: 'append' })
  }
  appendImageTurn('t2-cam1')
  appendImageTurn('t2-cam2')
  const turn2 = await buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6 }, signal())
  const p2 = turn2.messages.slice(0, turn2.stats.prefixMessages)
  assert.equal(turn2.stats.prefixImages, 4)
  assert.deepEqual(p2.slice(0, p1.length), p1, 'turns below cap must share 100% identical prefix')

  // Crossing limit=6 (total=7 -> drop=3, keeps 4; total=8 -> drop=3, keeps 5; total=9 -> drop=3, keeps 6).
  appendImageTurn('t3-cam1')
  appendImageTurn('t3-cam2')
  appendImageTurn('t4-cam1') // total=7 -> first stride compaction (drop=3)
  const turn4 = await buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6 }, signal())
  const p4 = turn4.messages.slice(0, turn4.stats.prefixMessages)
  assert.equal(turn4.stats.prefixImages, 4)

  appendImageTurn('t5-cam1') // total=8 -> same drop=3, exact prefix match with turn4!
  const turn5 = await buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6 }, signal())
  const p5 = turn5.messages.slice(0, turn5.stats.prefixMessages)
  assert.equal(turn5.stats.prefixImages, 5)
  assert.deepEqual(p5.slice(0, p4.length), p4, 'consecutive turns within a stride must share identical prefix')

  appendImageTurn('t6-cam1') // total=9 -> same drop=3, exact prefix match with turn5!
  const turn6 = await buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6 }, signal())
  const p6 = turn6.messages.slice(0, turn6.stats.prefixMessages)
  assert.equal(turn6.stats.prefixImages, 6)
  assert.deepEqual(p6.slice(0, p5.length), p5, 'consecutive turns within a stride must remain immutable up to cap')

  // Hard contextMaxImages and contextMaxBytes bounds remain strictly enforced.
  await assert.rejects(
    buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6, contextMaxImages: 5 }, signal()),
    /prefix and current evidence exceed context limits/,
  )
  await assert.rejects(
    buildSystem1Context(f.ctx, f.agent, current, [], { prefixMaxImages: 6, contextMaxBytes: 128 }, signal()),
    /prefix and current evidence exceed context limits/,
  )
})

test('summarizeStateTransitions highlights generic boolean state regressions within-run and across runs without false positives', () => {
  // No prior states -> null.
  assert.equal(summarizeStateTransitions([], [], { active: true, progress: { far: true } }, 'run-1'), null)
  // Unchanged flags -> null (no false alarm during normal approach/repositioning).
  const step1 = { stepIndex: 1, observation: { state: { active: false, progress: { far: true } } } }
  assert.equal(summarizeStateTransitions([step1], [], { active: false, progress: { far: true } }, 'run-1'), null)
  // Direct flip prev -> curr surfaces immediately.
  const heldStep = { stepIndex: 1, observation: { state: { held: true, progress: { far: false } } } }
  assert.deepEqual(
    summarizeStateTransitions([heldStep], [], { held: false, progress: { far: true } }, 'run-1'),
    { held: { prev: true, curr: false }, 'progress.far': { prev: false, curr: true } },
  )
  // Subsequent steps after a regression keep surfacing the earlier within-run baseline.
  const droppedStep = { stepIndex: 2, observation: { state: { held: false, progress: { far: true } } } }
  assert.deepEqual(
    summarizeStateTransitions([heldStep, droppedStep], [], { held: false, progress: { far: true } }, 'run-1'),
    {
      held: { earlier: true, prev: false, curr: false },
      'progress.far': { earlier: false, prev: true, curr: true },
    },
  )
  // Step 1 of a new run compares against the preceding run's latest judgment.
  const prevRunJudgment = { runId: 'run-0', stepIndex: 3, observation: { state: { progress: { far: false } } } }
  assert.deepEqual(
    summarizeStateTransitions([], [prevRunJudgment], { progress: { far: true } }, 'run-1'),
    { 'progress.far': { prev: false, curr: true } },
  )
})

test('mainInTurnPrewritePrefix and buildInTurnPrewriteContext pair every trailing open tool-call with in-progress background tool responses and fall back cleanly when no open call exists', async () => {
  const f = contextFixture()
  // Default fixture ends with one open assistant tool-call.
  const single = mainInTurnPrewritePrefix(f.agent)
  assert.equal(single.openToolCalls.length, 1)
  const builtSingle = await buildInTurnPrewriteContext(f.ctx, f.agent, 'Draft next step.', {}, signal(), single.prefix, single.openToolCalls)
  assert.equal(builtSingle.messages.length, single.prefix.length + 1)
  assert.equal(builtSingle.messages.at(-2).role, 'assistant')
  assert.equal(builtSingle.messages.at(-1).role, 'tool')
  assert.equal(builtSingle.messages.at(-1).toolCallId, single.openToolCalls[0].id)
  assert.match(builtSingle.messages.at(-1).content[0].text, /Draft next step\./)

  // Multiple open tool-calls on the trailing assistant turn each receive a paired background response, with the prompt on the final one.
  const derived = f.session.deriveMessages()
  const lastAssistant = derived.at(-1)
  const secondCall = { type: 'tool-call', id: ToolCallId('open-call-2'), name: 'run_code', arguments: '{"code":"await tools.state({});"}' }
  const multiDerived = [...derived.slice(0, -1), { ...lastAssistant, content: [...lastAssistant.content, secondCall] }]
  const origDerive = f.session.deriveMessages.bind(f.session)
  f.session.deriveMessages = () => multiDerived
  const multi = mainInTurnPrewritePrefix(f.agent)
  assert.equal(multi.openToolCalls.length, 2)
  const builtMulti = await buildInTurnPrewriteContext(f.ctx, f.agent, 'Multi prompt.', {}, signal(), multi.prefix, multi.openToolCalls)
  assert.equal(builtMulti.messages.length, multi.prefix.length + 2)
  assert.equal(builtMulti.messages.at(-2).role, 'tool')
  assert.equal(builtMulti.messages.at(-2).toolCallId, single.openToolCalls[0].id)
  assert.doesNotMatch(builtMulti.messages.at(-2).content[0].text, /Multi prompt\./)
  assert.equal(builtMulti.messages.at(-1).role, 'tool')
  assert.equal(builtMulti.messages.at(-1).toolCallId, secondCall.id)
  assert.match(builtMulti.messages.at(-1).content[0].text, /Multi prompt\./)

  // When the session ends with a closed tool result (no open call), falls back cleanly to a user prompt.
  f.session.deriveMessages = origDerive
  f.session.append('tool/result', { turn: 1, step: 2, message: createToolResultMessage({ callId: single.openToolCalls[0].id, isError: false, content: [{ type: 'text', text: 'done' }] }) }, { surfaceOp: 'append' })
  const closed = mainInTurnPrewritePrefix(f.agent)
  assert.equal(closed.openToolCalls.length, 0)
  const builtClosed = await buildInTurnPrewriteContext(f.ctx, f.agent, 'Fallback prompt.', {}, signal(), closed.prefix, closed.openToolCalls)
  assert.equal(builtClosed.messages.at(-1).role, 'user')
  assert.equal(builtClosed.messages.at(-1).content[0].text, 'Fallback prompt.')
})

test('isomorphic prewriter injects newly materialized skills into trailing in-progress tool continuation with zero KV-cache prefix mutation', async () => {
  const f = contextFixture(), requests = []
  f.agent.options = { provider: 'main-chat', model: 'main-model', reasoningEffort: 'high' }
  f.agent.model = { current: () => ({ provider: 'main-chat', model: 'main-model', reasoningEffort: 'high' }) }
  f.ctx.llm = {
    async prepareCall(config) {
      return {
        config,
        async *stream(request) {
          requests.push(request)
          const argsJson = JSON.stringify({ code: 'return await scrubSurface({ passes: 2 });', description: 'Run scrubSurface' })
          yield { type: 'text-delta', index: 0, text: 'Call newly compiled skill once surface is cleared.' }
          yield { type: 'block-start', index: 1, blockType: 'tool-call', id: ToolCallId('spec-call-1'), name: 'run_code' }
          yield { type: 'tool-call-delta', index: 1, argumentsDelta: argsJson }
          yield {
            type: 'block-end',
            index: 1,
            block: {
              type: 'tool-call',
              id: ToolCallId('spec-call-1'),
              name: 'run_code',
              arguments: argsJson,
            },
          }
          yield { type: 'finish', reason: { kind: 'tool-calls' } }
        },
      }
    },
  }
  const beforeSession = JSON.stringify(f.session.deriveMessages())
  const { prefix, openToolCalls } = mainInTurnPrewritePrefix(f.agent)
  assert.equal(openToolCalls.length, 1)
  const compiledSource = 'export async function scrubSurface(opts?: { passes?: number }) {\n  return { ok: true, passes: opts?.passes ?? 1 }\n}'
  const author = new ReadOnlySystem1Prewriter(f.ctx)
  const candidate = await author.prewrite({
    agent: f.agent,
    runId: 'prewrite-mat-skills',
    currentCode: JSON.parse(currentArguments).code,
    context: '',
    signal: signal(),
    mainRequest: {
      sessionId: f.agent.session.id,
      provider: 'main-chat',
      model: 'main-model',
      reasoningEffort: 'high',
      system: 'MAIN SYSTEM',
      tools: [{ name: 'run_code', description: 'Run PTC', parameters: { type: 'object', properties: { code: { type: 'string' } }, required: ['code'] } }],
    },
    materializedSkills: {
      implementedCount: 1,
      improvedCount: 0,
      catalogDelta: 'Skill Repository Update: skills/scrub_surface.scrubSurface(opts?)',
      materializedModules: [{ modulePath: 'skills/scrub_surface', source: compiledSource }],
    },
  })
  assert.ok(candidate)
  assert.match(candidate.candidateCode, /scrubSurface/)
  assert.equal(JSON.stringify(f.session.deriveMessages()), beforeSession, 'session must remain untouched during prewrite')
  assert.equal(requests.length, 1)
  const req = requests[0]
  assert.deepEqual(req.messages.slice(0, prefix.length), prefix, 'Main Agent KV-cache prefix must stay 100% byte-identical')
  assert.equal(req.messages.length, prefix.length + 1)
  const trailing = req.messages.at(-1)
  assert.equal(trailing.role, 'tool')
  assert.equal(trailing.toolCallId, openToolCalls[0].id)
  const text = trailing.content[0].text
  assert.match(text, /IN PROGRESS — BACKGROUND EXECUTION/)
  assert.match(text, /NEWLY MATERIALIZED SKILLS AVAILABLE NOW/)
  assert.match(text, /skills\/scrub_surface\.scrubSurface/)
  assert.match(text, /return \{ ok: true, passes: opts\?\.passes \?\? 1 \}/)
})
