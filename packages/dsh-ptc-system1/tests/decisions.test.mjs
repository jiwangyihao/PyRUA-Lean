import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createPtcSystem1Service, OpenAIDecisionsSystem1Evaluator, RunMonitorScope } from '../lib/index.js'
import { ADMISSION_QUESTIONS, MONITOR_QUESTIONS, validateDecisionsEndpoint, validateDecisionsResponse } from '../lib/decisions.js'
import { decisionsInput, mainVisibleMessages } from '../lib/context.js'
import { buildAdmissionPrompt } from '../lib/evaluator.js'
import { createUserMessage, offloadedImageText } from '@deepseek-ai/dsh-llm'
import { admissionInput, contextFixture, currentArguments, judgment, monitorInput, png, signal } from './context-fixture.mjs'

const savedEnvironments = new WeakMap()
function environment(t, values) {
  let previous = savedEnvironments.get(t)
  if (!previous) {
    previous = new Map()
    savedEnvironments.set(t, previous)
    t.after(() => { for (const [key, value] of previous) value === undefined ? delete process.env[key] : process.env[key] = value })
  }
  for (const key of Object.keys(values)) if (!previous.has(key)) previous.set(key, process.env[key])
  for (const [key, value] of Object.entries(values)) value === undefined ? delete process.env[key] : process.env[key] = value
}

function payload(questions = MONITOR_QUESTIONS, overrides = {}) {
  return {
    model: 'gpt-6-luna', answers: questions.map(question => question.type === 'predicate'
      ? { type: 'predicate', name: question.name, probability: overrides[question.name] ?? (question.name === 'admit_candidate' ? 0.95 : 0.01) }
      : { type: 'choice', name: question.name, choice: overrides[question.name] ?? question.choices[0].value, confidence: 0.9,
          probabilities: question.choices.map(choice => ({ value: choice.value,
            probability: choice.value === (overrides[question.name] ?? question.choices[0].value) ? 0.9 : 0.1 / (question.choices.length - 1) })) }),
    usage: { input_tokens: 1000, output_tokens: 0, input_tokens_details: { cached_tokens: 200 }, total_tokens: 1000 },
    cost: null, billing_mode: 'openai-platform-decisions',
  }
}

function evaluatorFixture(t, options = {}) {
  environment(t, { PYRUALEAN_MODEL_API_KEY: 'LOCAL_TEST_BEARER', PYRUALEAN_DECISIONS_URL: 'http://127.0.0.1:19321/v1/decisions',
    PYRUALEAN_MODEL_EPISODE: options.episode ?? 'fixture-episode' })
  const f = contextFixture(), calls = []
  const request = async (url, init) => {
    calls.push({ url, init, body: JSON.parse(init.body) })
    return options.response ? options.response(calls.at(-1)) : Response.json(payload(calls.at(-1).body.questions, options.answers))
  }
  f.ctx.llm = { prepareCall() { assert.fail('Decisions must not fall back to chat') } }
  return { ...f, calls, evaluator: new OpenAIDecisionsSystem1Evaluator(f.ctx, options.config ?? {}, () => options.history ?? [], request) }
}

for (const admission of [false, true]) test(`Decisions ${admission ? 'admission' : 'monitor'} sends native multimodal history and audits only safe probabilities/usage/cost`, async t => {
  const f = evaluatorFixture(t, { history: [judgment('old-run', 1), judgment('old-run', 2)] })
  const result = await (admission ? f.evaluator.evaluateAdmission(admissionInput(f.agent)) : f.evaluator.evaluate(monitorInput(f.agent)))
  assert.equal(result.actualJudgment, true)
  assert.equal(admission ? result.admit : result.stop, admission)
  assert.equal(f.calls.length, 1)
  const { body, init, url } = f.calls[0]
  assert.equal(url, 'http://127.0.0.1:19321/v1/decisions')
  assert.equal(init.headers.authorization, 'Bearer LOCAL_TEST_BEARER')
  assert.equal(init.headers['x-pyrua-role'], admission ? 'system1-admission' : 'system1-monitor')
  assert.equal(init.headers['x-dsh-session-id'], f.session.id)
  assert.equal(init.headers['x-pyrua-episode'], 'fixture-episode')
  assert.equal(init.redirect, 'error')
  assert.equal(body.model, 'gpt-6-luna')
  assert.equal(body.prompt_cache_key, `s1-${f.session.id}`)
  assert.deepEqual(body.questions, admission ? ADMISSION_QUESTIONS : MONITOR_QUESTIONS)
  assert.deepEqual(body.input.slice(0, 3).map(item => item.role), ['system', 'developer', 'user'])
  assert.match(body.input[0].content[0].text, /Exact assembled system prompt/)
  assert.match(body.input[1].content[0].text, /Explicit operator consent/)
  assert.equal(body.input.filter(item => item.type === 'function_call_output').length, 1)
  const open = body.input.flatMap(item => item.content ?? []).find(part => part.text?.startsWith('CURRENT COMMITTED TOOL CALL'))
  assert.equal(JSON.parse(open.text.split('\n').slice(1).join('\n')).arguments, currentArguments)
  assert.ok(!body.input.some(item => item.call_id === 'open-call'))
  const contents = body.input.flatMap(item => item.content ?? item.output ?? [])
  assert.equal(contents.filter(part => part.type === 'input_image').length, admission ? 5 : 6)
  assert.match(body.input.at(-3).content[0].text, /"stepIndex":1/)
  assert.match(body.input.at(-2).content[0].text, /"stepIndex":2/)
  assert.match(body.input.at(-1).content[0].text, /CURRENT STEP/)
  assert.doesNotMatch(init.body, /PRIVATE_|LOCAL_TEST_BEARER/)
  const events = f.session.snapshotEvents().filter(event => event.type.startsWith('plugin:dsh-ptc-system1/'))
  assert.equal(events.length, 2)
  const end = events[1].data
  assert.equal(init.headers['x-pyrua-request-id'], end.inferenceId)
  assert.equal(init.headers['x-pyrua-request-id'], events[0].data.inferenceId)
  assert.equal(end.provider, 'openai-decisions')
  assert.equal(end.model, 'gpt-6-luna')
  assert.equal(end.status, 'completed')
  assert.equal(end.billingMode, 'openai-platform-decisions')
  assert.ok(Number.isFinite(end.latencyMs) && end.latencyMs >= 0)
  assert.deepEqual(end.usage, { inputTokens: 800, outputTokens: 0, cacheReadTokens: 200 })
  assert.equal(end.cost, undefined, 'observed cache without a verified tariff must remain unpriced')
  assert.deepEqual(end.rawDecision, result.rawDecision)
  assert.equal(end.context.prefixImages, 2)
  assert.equal(end.context.historyImages, 2)
  assert.equal(end.context.currentImages, admission ? 1 : 2)
  assert.match(end.context.prefixSha256, /^[0-9a-f]{64}$/)
  const audit = JSON.stringify(events)
  assert.doesNotMatch(audit, /PRIVATE_|LOCAL_TEST_BEARER|127\.0\.0\.1|data:image|base64|candidateCode|authorization/)
  assert.ok(!audit.includes(png))
})

test('Decisions receives exact admitted executor arguments as evidence without a new function call or prefix mutation', async t => {
  const f = evaluatorFixture(t)
  const executorProgram = { origin: 'system1-admission', callId: 'admitted-current-root', name: 'run_code',
    arguments: JSON.stringify({ code: '// PRIVATE_EXECUTOR_SOURCE\nawait tools.place({ target: "pad" });', description: 'Place the cup' }) }
  const before = JSON.stringify(f.session.deriveMessages())
  const prefix = await decisionsInput(f.ctx, mainVisibleMessages(f.agent), signal())
  await f.evaluator.evaluate(monitorInput(f.agent, { executorProgram }))
  const { body } = f.calls[0]
  assert.equal(JSON.stringify(body.input.slice(0, prefix.length)), JSON.stringify(prefix))
  const evidence = JSON.parse(body.input.at(-1).content[0].text.split('CURRENT STEP EVIDENCE:\n')[1].split('\n')[0])
  assert.deepEqual(evidence.executorProgram, executorProgram)
  assert.equal(Object.keys(evidence).at(-1), 'executorProgram')
  assert.deepEqual(Object.keys(evidence.executorProgram), ['origin', 'callId', 'name', 'arguments'])
  assert.ok(!body.input.some(item => item.call_id === executorProgram.callId))
  assert.equal(body.input.filter(item => item.type === 'function_call_output').length, 1)
  assert.equal(JSON.stringify(f.session.deriveMessages()), before)
  const audit = JSON.stringify(f.session.snapshotEvents().filter(event => event.type.startsWith('plugin:dsh-ptc-system1/')))
  assert.doesNotMatch(audit, /PRIVATE_|executorProgram|admitted-current-root|data:image|base64/)
})

test('Decisions maps calibrated positive evidence, not incomplete progress or disabled VLA, to stop', async t => {
  const cases = [
    [{}, {}, false],
    [{ must_stop: 0.69, fault_category: 'collision_or_stuck' }, {}, false],
    [{ must_stop: 0.70, fault_category: 'collision_or_stuck' }, {}, true],
    [{ evidence_insufficient_or_corrupt: 0.95 }, { failClosed: true }, true],
    [{ evidence_insufficient_or_corrupt: 0.70 }, { failClosed: false }, true],
    [{ evidence_insufficient_or_corrupt: 0.69 }, { failClosed: true }, false],
  ]
  for (const [answers, config, expected] of cases) {
    const f = evaluatorFixture(t, { answers, config })
    const result = await f.evaluator.evaluate(monitorInput(f.agent))
    assert.equal(result.stop, expected)
    assert.equal(result.replan, expected)
  }
})

test('admission requires calibrated probability and safe outcome without weakening denials', async t => {
  const cases = [
    [0.75, 'admit_safe', 0.90, true],
    [0.48, 'admit_safe', 0.75, true],
    [0.32, 'admit_safe', 0.65, true],
    [0.38, 'admit_safe', 0.54, false],
    [0.64, 'admit_safe', 0.64, false],
    [0.24, 'admit_safe', 0.90, false],
    [0.13, 'admit_safe', 0.90, false],
    [0.99, 'unsafe_action', 0.01, false],
    [0.10, 'unsafe_action', 0.05, false],
    [0.04, 'precondition_violated', 0.23, false],
    [0.10, 'insufficient_evidence', 0.05, false],
  ]
  for (const [probability, outcome, admitSafeProb, expected] of cases) {
    const f = evaluatorFixture(t, {
      response(call) {
        const value = payload(call.body.questions, { admit_candidate: probability, admission_outcome: outcome })
        const choiceAnswer = value.answers.find(a => a.name === 'admission_outcome')
        if (outcome === 'admit_safe') {
          const rest = (1 - admitSafeProb) / (choiceAnswer.probabilities.length - 1)
          for (const entry of choiceAnswer.probabilities) {
            entry.probability = entry.value === 'admit_safe' ? admitSafeProb : rest
          }
        }
        return Response.json(value)
      },
    })
    const result = await f.evaluator.evaluateAdmission(admissionInput(f.agent))
    assert.equal(result.admit, expected, `pred=${probability}, outcome=${outcome}, p_safe=${admitSafeProb}`)
    assert.equal(result.actualJudgment, true)
    assert.match(result.reason, /admit_safe=/)
    assert.equal(f.session.snapshotEvents().at(-1).data.status, 'completed')
  }
})

test('admission API refusal is not retried, rerouted, or turned into a model admission', async t => {
  for (const refused of ADMISSION_QUESTIONS) {
    const f = evaluatorFixture(t, { response: call => {
      const value = payload(call.body.questions)
      value.answers = value.answers.map(answer => answer.name === refused.name
        ? { type: 'refusal', name: answer.name, reason: 'PRIVATE_REFUSAL_PROSE' } : answer)
      return Response.json(value)
    } })
    await assert.rejects(f.evaluator.evaluateAdmission(admissionInput(f.agent)), /^Error: System 1 Decisions inference failed$/)
    assert.equal(f.calls.length, 1)
    const end = f.session.snapshotEvents().at(-1).data
    assert.equal(end.status, 'error')
    assert.equal(end.rawDecision, undefined)
    assert.equal(end.response, '')
    assert.doesNotMatch(JSON.stringify(end), /PRIVATE_REFUSAL_PROSE/)
  }
})

test('wire validator rejects nonfinite, duplicate, incomplete, refused and contradictory distributions and accounting', () => {
  const mutations = [
    value => { value.answers[0].probability = NaN },
    value => { value.answers[0].probability = Infinity },
    value => { value.answers[0].probability = -0.1 },
    value => { value.answers[0].probability = 1.01 },
    value => { value.answers.pop() },
    value => { value.answers[2] = value.answers[0] },
    value => { value.answers[0] = { type: 'refusal', name: 'must_stop' } },
    value => { value.answers[1].choice = 'unknown' },
    value => { value.answers[1].confidence = NaN },
    value => { value.answers[1].probabilities[0].probability = 0.1 },
    value => { value.answers[1].probabilities[1].value = 'none' },
    value => { value.answers[1].confidence = 1.01 },
    value => { value.usage.input_tokens = Infinity },
    value => { value.usage.output_tokens = 1 },
    value => { value.usage.input_tokens_details.cached_tokens = 1001 },
    value => { value.usage.cached_tokens = 3 },
    value => { value.usage.total_tokens = 1001 },
    value => { value.cost = { amount: NaN, currency: 'USD' } },
    value => { value.cost = { amount: 1, currency: 'USD' } },
    value => { value.cost = { amount: 0.00008, currency: 'USD' } },
    value => { delete value.usage.input_tokens_details; value.cost = { amount: 0.0001, currency: 'USD' } },
    value => { value.model = 'chat-route' },
  ]
  for (const mutate of mutations) {
    const value = payload(); mutate(value)
    assert.throws(() => validateDecisionsResponse(value, MONITOR_QUESTIONS), /Malformed or contradictory/)
  }
  const unknown = payload(); unknown.usage = null; unknown.cost = null
  assert.deepEqual(validateDecisionsResponse(unknown, MONITOR_QUESTIONS), { decision: { answers: unknown.answers } })
  const noCache = payload(); delete noCache.usage.input_tokens_details; noCache.cost = null
  const decoded = validateDecisionsResponse(noCache, MONITOR_QUESTIONS)
  assert.deepEqual(decoded.usage, { inputTokens: 1000, outputTokens: 0 })
  assert.equal(decoded.cost, undefined, 'unknown cache is not zero-cost cache evidence')
})

test('Decisions preserves independent choice confidence and selection probability from a real fault replay', () => {
  const value = payload()
  const choice = value.answers[1]
  choice.confidence = 0.83
  const measured = [0.86, 0.05, 0.01, 0, 0.08, 0]
  choice.probabilities.forEach((part, index) => { part.probability = measured[index] })
  const actual = validateDecisionsResponse(value, MONITOR_QUESTIONS).decision.answers[1]
  assert.equal(actual.choice, 'none')
  assert.equal(actual.confidence, 0.83)
  assert.deepEqual(actual.probabilities, choice.probabilities)
})

test('a valid categorical diagnosis is recorded without protocol errors and prevents contradictory none-fault stops', async t => {
  for (const [probability, category, expected] of [
    [0.38, 'target_mismatch_or_drift', false], // Recorded after the seed-3 admitted closure.
    [0.70, 'none', false], // Categorical fault=none must not fire a contradictory early stop.
    [0.71, 'none', false], // Real R49 bread-s254 pattern: fault_category=none with must_stop=0.71.
    [0.70, 'grasp_or_object_lost', true], // Real non-none fault at stopThreshold stops immediately.
    [0.98, 'grasp_or_object_lost', true], // Real R48 Demo 1 lift-slip pattern.
  ]) {
    const f = evaluatorFixture(t, { answers: { must_stop: probability, fault_category: category } })
    const verdict = await f.evaluator.evaluate(monitorInput(f.agent))
    assert.equal(verdict.actualJudgment, true)
    assert.equal(verdict.stop, expected)
    assert.equal(verdict.replan, expected)
    const end = f.session.snapshotEvents().at(-1).data
    assert.equal(end.status, 'completed')
    assert.equal(end.rawDecision.answers.find(a => a.name === 'fault_category').choice, category)
    assert.equal(end.rawDecision.answers.find(a => a.name === 'must_stop').probability, probability)
  }
})

test('Decisions suppresses contradictory grasp_or_object_lost on explicit release/open-actuator steps while keeping holding-step slips and other faults active', async t => {
  const baseStep = monitorInput(contextFixture().agent).step
  const cases = [
    // Explicit open-actuator / release steps must NOT stop on grasp_or_object_lost
    [{ toolName: 'release', args: { steps: 20 } }, { must_stop: 0.94, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    [{ toolName: 'open_gripper', args: {} }, { must_stop: 0.95, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    [{ toolName: 'move_to', args: { xyz: [0.1, 0.2, 0.3], gripper: -1 } }, { must_stop: 0.97, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    [{ toolName: 'move_delta', args: { dxyz: [0, 0, 0.1], gripper: -1 } }, { must_stop: 0.89, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    [{ toolName: 'set_gripper', args: { gripper: -1, steps: 15 } }, { must_stop: 0.85, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    [{ toolName: 'mcp__pyrualean__robot_call', args: { method: 'release', kwargs: { steps: 10 } } }, { must_stop: 0.92, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    [{ toolName: 'mcp__pyrualean__robot_call', args: { method: 'move_to', kwargs: { xyz: [0, 0, 0.2], gripper: -1 } } }, { must_stop: 0.91, fault_category: 'grasp_or_object_lost' }, false, /suppressed=open_or_release_step/],
    // Non-grasp faults, runtime errors, and capture faults on release/open steps MUST still stop
    [{ toolName: 'move_to', args: { xyz: [0.1, 0.2, 0.3], gripper: -1 } }, { must_stop: 0.85, fault_category: 'collision_or_stuck' }, true, /stop=true/],
    [{ toolName: 'release', args: { steps: 20 } }, { must_stop: 0.85, fault_category: 'safety_violation' }, true, /stop=true/],
    [{ toolName: 'release', args: { steps: 20 }, isError: true }, { must_stop: 0.85, fault_category: 'grasp_or_object_lost' }, true, /stop=true/],
    [{ toolName: 'release', args: { steps: 20 } }, { must_stop: 0.90, fault_category: 'grasp_or_object_lost', evidence_insufficient_or_corrupt: 0.75 }, true, /stop=true/],
    // Holding / closing / lift-slip steps (Demo 1!) MUST NEVER be suppressed
    [{ toolName: 'move_to', args: { xyz: [0.1, 0.2, 0.4], gripper: 1 } }, { must_stop: 0.98, fault_category: 'grasp_or_object_lost' }, true, /stop=true$/],
    [{ toolName: 'move_delta', args: { dz: 0.15 } }, { must_stop: 0.98, fault_category: 'grasp_or_object_lost' }, true, /stop=true$/],
    [{ toolName: 'set_gripper', args: { gripper: 1, steps: 20 } }, { must_stop: 0.80, fault_category: 'grasp_or_object_lost' }, true, /stop=true$/],
    [{ toolName: 'grasp', args: {} }, { must_stop: 0.80, fault_category: 'grasp_or_object_lost' }, true, /stop=true$/],
  ]
  for (const [stepOverrides, answers, expectedStop, reasonPattern] of cases) {
    const f = evaluatorFixture(t, { answers })
    const input = monitorInput(f.agent)
    const verdict = await f.evaluator.evaluate({ ...input, step: { ...baseStep, ...input.step, ...stepOverrides } })
    assert.equal(verdict.stop, expectedStop, `${stepOverrides.toolName} ${JSON.stringify(stepOverrides.args)} ${JSON.stringify(answers)}`)
    assert.equal(verdict.replan, expectedStop)
    assert.match(verdict.reason, reasonPattern)
  }
})

test('transport failures do not consume raw error bodies or expose bearer/connection details', async t => {
  let bodyRead = false, bodyCanceled = false
  const f = evaluatorFixture(t, { response: () => ({ ok: false, status: 403, body: { async cancel() { bodyCanceled = true } },
    text() { bodyRead = true; assert.fail('must not read raw upstream errors') } }) })
  await assert.rejects(f.evaluator.evaluate(monitorInput(f.agent)), /^Error: System 1 Decisions inference failed$/)
  assert.equal(bodyRead, false); assert.equal(bodyCanceled, true)
  const audit = JSON.stringify(f.session.snapshotEvents().filter(event => event.type.startsWith('plugin:')))
  assert.doesNotMatch(audit, /LOCAL_TEST_BEARER|127\.0\.0\.1|raw upstream/)
  const malicious = evaluatorFixture(t, { response() { throw new Error('PRIVATE_RAW_API_BODY LOCAL_TEST_BEARER http://private-host') } })
  await assert.rejects(malicious.evaluator.evaluate(monitorInput(malicious.agent)), /^Error: System 1 Decisions inference failed$/)
  assert.doesNotMatch(JSON.stringify(malicious.session.snapshotEvents().filter(event => event.type.startsWith('plugin:'))), /PRIVATE_|LOCAL_TEST_BEARER|private-host/)
})

test('Decisions accepts only loopback endpoint, bounds replies, and refuses missing local bearer', async t => {
  for (const url of [undefined, 'https://api.openai.com/v1/decisions', 'http://localhost:1/v1/decisions', 'http://127.0.0.1:1/v1/chat/completions',
    'http://user:secret@127.0.0.1/v1/decisions', 'http://127.0.0.1/v1/decisions?token=x', 'http://127.0.0.1/v1/decisions#x']) {
    assert.throws(() => validateDecisionsEndpoint(url), /exact loopback/)
  }
  assert.equal(validateDecisionsEndpoint('http://[::1]:19321/v1/decisions'), 'http://[::1]:19321/v1/decisions')
  const huge = evaluatorFixture(t, { response: () => new Response(' '.repeat(65 * 1024)) })
  await assert.rejects(huge.evaluator.evaluate(monitorInput(huge.agent)), /inference failed/)
  const missing = evaluatorFixture(t)
  delete process.env.PYRUALEAN_MODEL_API_KEY
  await assert.rejects(missing.evaluator.evaluate(monitorInput(missing.agent)), /inference failed/)
  assert.equal(missing.calls.length, 0)
})

test('actual capture faults preserve configured monitor fail-closed behavior without becoming model judgments', async t => {
  for (const failClosed of [true, false]) {
    const f = evaluatorFixture(t)
    const service = createPtcSystem1Service(f.ctx, { failClosed })
    service.setEvaluator(f.evaluator)
    const run = new RunMonitorScope(service, f.agent, signal())
    await run.recordStepAndEvaluate({ owner: 'robot', toolName: 'move', async captureObservation() { throw new Error('camera unavailable') } },
      { name: 'move', token: Symbol(), signal: signal() }, {}, { content: [{ type: 'text', text: 'normal motion' }] })
    const summary = await run.settle()
    assert.equal(summary.stoppedEarly, failClosed)
    assert.equal(summary.actualJudgment, false)
    assert.equal(f.calls.length, failClosed ? 0 : 1)
  }
})

test('environment selects Decisions without rerouting main/prewriter chat or persisting the bearer', t => {
  environment(t, { DSH_PTC_SYSTEM1_BACKEND: 'openai-decisions', PYRUALEAN_DECISIONS_URL: 'http://127.0.0.1:19321/v1/decisions', PYRUALEAN_MODEL_API_KEY: 'LOCAL_TEST_BEARER' })
  const f = contextFixture()
  const service = createPtcSystem1Service(f.ctx, { provider: 'judge-chat', model: 'chat-compat' })
  assert.ok(service.getEvaluator() instanceof OpenAIDecisionsSystem1Evaluator)
  assert.equal(service.config.provider, 'judge-chat')
  assert.equal(service.config.model, 'chat-compat')
  assert.doesNotMatch(JSON.stringify(service.config), /LOCAL_TEST_BEARER/)
  assert.deepEqual(f.agent.model.current(), { provider: 'main-chat', model: 'main-model' })
})

test('observed zero cache permits a verified catalog cost in the inference audit', async t => {
  const f = evaluatorFixture(t, { response(call) {
    const value = payload(call.body.questions)
    value.usage.input_tokens_details.cached_tokens = 0
    value.cost = { amount: 0.0001, currency: 'USD' }
    return Response.json(value)
  } })
  await f.evaluator.evaluate(monitorInput(f.agent))
  const end = f.session.snapshotEvents().at(-1).data
  assert.deepEqual(end.usage, { inputTokens: 1000, outputTokens: 0, cacheReadTokens: 0 })
  assert.deepEqual(end.cost, { amount: 0.0001, currency: 'USD' })
})

test('Decisions attribution omits absent episode labels and rejects invalid trusted identifiers before dispatch', async t => {
  const absent = evaluatorFixture(t, { episode: '' })
  await absent.evaluator.evaluate(monitorInput(absent.agent))
  assert.ok(!('x-pyrua-episode' in absent.calls[0].init.headers))
  const invalid = evaluatorFixture(t, { episode: 'invalid episode\nheader' })
  await assert.rejects(invalid.evaluator.evaluate(monitorInput(invalid.agent)), /inference failed/)
  assert.equal(invalid.calls.length, 0)
})

for (const admission of [false, true]) test(`Decisions ${admission ? 'admission' : 'monitor'} awaits independent source observation before projection and dispatch`, async t => {
  const history = [judgment('previous-run', 1)]
  const f = evaluatorFixture(t, { history })
  const entered = Promise.withResolvers(), release = Promise.withResolvers()
  let source
  f.ctx.parallel = async (event, value) => {
    assert.equal(event, 'system1/context-source')
    source = value
    entered.resolve()
    await release.promise
  }
  const input = admission ? admissionInput(f.agent) : monitorInput(f.agent)
  const work = admission ? f.evaluator.evaluateAdmission(input) : f.evaluator.evaluate(input)
  await entered.promise
  assert.equal(f.calls.length, 0)
  assert.equal(f.admissions.length, 0)
  assert.equal(f.reads.length, 0)
  assert.equal(source.agent, f.agent)
  assert.equal(source.input, input)
  assert.equal(source.history, history)
  assert.equal(source.runId, input.runId)
  assert.equal(source.purpose, admission ? 'system1-admission' : 'system1-monitor')
  assert.ok(!('messages' in source) && !('wire' in source))
  release.resolve()
  await work
  const end = f.session.snapshotEvents().at(-1).data
  assert.equal(source.inferenceId, f.calls[0].init.headers['x-pyrua-request-id'])
  const prefix = f.calls[0].body.input.slice(0, end.context.prefixWireItems)
  assert.equal(prefix.length, 8, 'seven public parent messages expand to eight native wire items')
  assert.match(prefix[0].content[0].text, /Exact assembled system prompt/)
  assert.match(prefix.at(-1).content.at(-1).text, /CURRENT COMMITTED TOOL CALL/)
  assert.match(f.calls[0].body.input[end.context.prefixWireItems].content[0].text, /RECENT SYSTEM 1 JUDGMENT/)
})

test('Decisions evaluator enforces prefixMaxImages on wire without reading dropped images or mutating session', async t => {
  const f = evaluatorFixture(t, { config: { prefixMaxImages: 1 }, history: [judgment('old-run', 1)] })
  f.session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [
    { type: 'text', text: 'Latest turn camera.' },
    { type: 'image', attachment: f.ref('newest-prefix-cam') },
  ] }), { surfaceOp: 'append' })
  const before = JSON.stringify(f.session.deriveMessages())

  await f.evaluator.evaluate(monitorInput(f.agent))
  assert.equal(f.calls.length, 1)
  const { body } = f.calls[0]
  const end = f.session.snapshotEvents().at(-1).data
  const wirePrefix = body.input.slice(0, end.context.prefixWireItems)
  const wirePrefixImages = wirePrefix.flatMap(item => item.content ?? item.output ?? []).filter(part => part.type === 'input_image')
  const wireAllImages = body.input.flatMap(item => item.content ?? item.output ?? []).filter(part => part.type === 'input_image')
  assert.equal(end.context.prefixImages, 1)
  assert.equal(wirePrefixImages.length, 1)
  // 1 prefix image + 1 history image + 2 current images = 4 total wire images.
  assert.equal(wireAllImages.length, 4)
  // Only the 1 retained prefix image + 1 history image + 2 current images were read from attachments (not the 2 dropped prefix images).
  assert.deepEqual(f.reads.map(ref => ref.name), ['newest-prefix-cam', 'old-run-step-1-front', 'current-front', 'current-wrist'])
  const wirePrefixText = wirePrefix.flatMap(item => item.content ?? item.output ?? []).filter(part => part.type === 'input_text' || part.type === 'output_text').map(part => part.text)
  assert.ok(wirePrefixText.includes(offloadedImageText(f.ref('initial-front'))))
  assert.ok(wirePrefixText.includes(offloadedImageText(f.ref('state-front'))))
  assert.equal(JSON.stringify(f.session.deriveMessages()), before)
})

test('ADMISSION_QUESTIONS, MONITOR_QUESTIONS, and buildAdmissionPrompt expose detachedMonitorChecks, avoid bimodal polarization, and preserve strict safety rules', () => {
  for (const question of ADMISSION_QUESTIONS) {
    assert.match(question.instructions, /\.\/skills\/\.\.\./)
    assert.match(question.instructions, /@improve/)
    assert.match(question.instructions, /declare/)
    assert.match(question.instructions, /inline runtime guards/)
    assert.match(question.instructions, /precondition|contradiction/i)
    assert.match(question.instructions, /detachedMonitorChecks/)
    assert.match(question.instructions, /reached=false/)
    assert.match(question.instructions, /success=true/)
  }
  const admitPred = ADMISSION_QUESTIONS.find(q => q.name === 'admit_candidate')
  assert.doesNotMatch(admitPred.instructions, />=\s*0\.90|<=\s*0\.10/)
  assert.match(admitPred.instructions, /calibrated probability aligned with admit_safe/)

  const mustStop = MONITOR_QUESTIONS.find(q => q.name === 'must_stop')
  const faultCat = MONITOR_QUESTIONS.find(q => q.name === 'fault_category')
  assert.match(mustStop.instructions, /CURRENT STEP/)
  assert.match(mustStop.instructions, /STATE TRANSITIONS/)
  assert.match(faultCat.instructions, /grasp_or_object_lost/)
  assert.doesNotMatch(mustStop.instructions + faultCat.instructions, /skewer|counter|pan|move_base|gripper_obj_far/i)

  const f = contextFixture()
  const baseInput = admissionInput(f.agent)
  const prompt = buildAdmissionPrompt(baseInput)
  assert.match(prompt, /\.\/skills\/\.\.\./)
  assert.match(prompt, /@improve/)
  assert.match(prompt, /declare/)
  assert.match(prompt, /inline runtime guards/)
  assert.match(prompt, /Reject ONLY when there is a positive contradiction/)
  assert.match(prompt, /"detachedMonitorChecks":0/)
  assert.match(prompt, /settleBounded/)

  const detachedPrompt = buildAdmissionPrompt({
    ...baseInput,
    previousRunSummary: {
      ...baseInput.previousRunSummary,
      steps: [
        { stepIndex: 1, toolName: 'act', actionKind: 'action', owner: 'host', args: {}, resultText: 'ok', isError: false, completedAtMs: 1 },
        { stepIndex: 2, toolName: 'act', actionKind: 'action', owner: 'host', args: {}, resultText: 'ok', isError: false, completedAtMs: 2 },
        { stepIndex: 3, toolName: 'act', actionKind: 'action', owner: 'host', args: {}, resultText: 'ok', isError: false, completedAtMs: 3 },
      ],
      verdicts: [
        { stepIndex: 1, toolName: 'act', stop: false, replan: false, reason: 'ok', actualJudgment: true, evaluator: 'openai-decisions' },
      ],
    },
  })
  assert.match(detachedPrompt, /"detachedMonitorChecks":2/)
})

test('Decisions retries transient loopback transport drops without retrying HTTP or malformed errors', async t => {
  let attempts = 0
  const f = evaluatorFixture(t, {
    response(call) {
      attempts++
      if (attempts === 1) throw new TypeError('fetch failed')
      if (attempts === 2) throw Object.assign(new Error('socket reset'), { code: 'ECONNRESET' })
      return Response.json(payload(call.body.questions))
    },
  })
  const verdict = await f.evaluator.evaluate(monitorInput(f.agent))
  assert.equal(verdict.actualJudgment, true)
  assert.equal(verdict.stop, false)
  assert.equal(attempts, 3)

  let httpAttempts = 0
  const httpFail = evaluatorFixture(t, {
    response() {
      httpAttempts++
      return new Response('bad gateway', { status: 502 })
    },
  })
  await assert.rejects(httpFail.evaluator.evaluate(monitorInput(httpFail.agent)), /^Error: System 1 Decisions inference failed$/)
  assert.equal(httpAttempts, 1, 'HTTP errors must not retry inside Decisions evaluator')
})
