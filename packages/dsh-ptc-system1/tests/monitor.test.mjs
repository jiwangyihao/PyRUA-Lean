import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import * as system1Plugin from '../lib/index.js'
import { SubagentForkSystem1Evaluator, createPtcSystem1Service } from '../lib/index.js'

function makePipelineScope() {
  const hooks = { 'tools/execute': [], 'tools/pre-execute': [], 'tools/post-execute': [] }
  const scope = {
    attachments: { async admitPromptContent(parts) { return parts } },
    on(event, fn) {
      hooks[event].push(fn)
      return () => {
        const idx = hooks[event].indexOf(fn)
        if (idx !== -1) hooks[event].splice(idx, 1)
      }
    },
    async runExecute(exec, body) {
      let index = 0
      const next = async () => {
        const fn = hooks['tools/execute'][index++]
        return fn ? fn(exec, next) : body(exec)
      }
      return next()
    },
    async runPre(exec) {
      let index = 0
      const next = async () => {
        const fn = hooks['tools/pre-execute'][index++]
        return fn ? fn(exec, next) : { kind: 'allow' }
      }
      return next()
    },
    async runPost(exec, result) {
      let index = 0
      const next = async () => {
        const fn = hooks['tools/post-execute'][index++]
        return fn ? fn(exec, result, next) : { kind: 'accept', content: result.content }
      }
      return next()
    },
  }
  return scope
}

test('System 1 monitor evaluates declared actions asynchronously, aborts run_code early, blocks next sub-call, and appends observation', async () => {
  const scope = makePipelineScope()
  const service = createPtcSystem1Service(scope, { policy: 'Never drop the object.' })
  service.registerMonitoredActions('pyrualean-episode', [
    {
      toolName: 'move_to',
      actionKind: 'motion',
      description: 'Move arm',
      async captureObservation() {
        return { state: { z: 0.02 }, images: [{ mimeType: 'image/png', data: 'iVBORw0KGgo=' }] }
      },
    },
  ])
  const evaluated = []
  service.setEvaluator({
    name: 'mock-system1',
    async evaluate(input) {
      evaluated.push({ step: input.step.stepIndex, tool: input.step.toolName, state: input.step.observation?.state })
      if (input.step.stepIndex === 1) {
        await new Promise(r => setTimeout(r, 15))
        return { stop: true, replan: true, reason: 'Target shifted out of gripper zone', actualJudgment: true, model: 'fast-vlm-1' }
      }
      return { stop: false, replan: false, reason: 'ok', actualJudgment: true }
    },
  })
  const detach = service.attachScope(scope)
  const agent = { id: 'main-agent-1' }
  const rootToken = Symbol('run_code')
  const rootExec = { name: 'run_code', parent: undefined, agent, token: rootToken, signal: new AbortController().signal, arguments: { code: '...' } }
  let secondPreDecision = null
  let signalAbortedInsideRunCode = false

  const rootResult = await scope.runExecute(rootExec, async exec => {
    // Step 1: monitored move_to succeeds.
    const s1 = { name: 'move_to', parent: rootToken, agent, token: Symbol('s1'), signal: exec.signal, arguments: { x: 0.3 } }
    assert.equal((await scope.runPre(s1)).kind, 'allow')
    await scope.runPost(s1, { content: [{ type: 'text', text: '{"ok":true}' }], isError: false })
    // Step 1b: unmonitored read-only tool is ignored by System 1.
    const readOnly = { name: 'get_state', parent: rootToken, agent, token: Symbol('r1'), signal: exec.signal, arguments: {} }
    await scope.runPost(readOnly, { content: [{ type: 'text', text: '{}' }], isError: false })
    // Wait for async System 1 verdict on step 1 to arrive and latch abort.
    await new Promise(r => setTimeout(r, 40))
    signalAbortedInsideRunCode = exec.signal.aborted
    // Step 2: subsequent sub-call must be denied immediately by pre-execute.
    const s2 = { name: 'move_to', parent: rootToken, agent, token: Symbol('s2'), signal: exec.signal, arguments: { x: 0.5 } }
    secondPreDecision = await scope.runPre(s2)
    return { content: [{ type: 'text', text: 'program interrupted' }], isError: true }
  })
  const finalDecision = await scope.runPost(rootExec, rootResult)
  detach()

  assert.equal(signalAbortedInsideRunCode, true)
  assert.equal(secondPreDecision.kind, 'deny')
  assert.match(secondPreDecision.reason, /Target shifted out of gripper zone/)
  assert.equal(evaluated.length, 1)
  assert.deepEqual(evaluated[0], { step: 1, tool: 'move_to', state: { z: 0.02 } })
  const summary = service.lastRunSummary('main-agent-1')
  assert.equal(summary.stoppedEarly, true)
  assert.equal(summary.actualJudgment, true)
  assert.equal(finalDecision.kind, 'accept')
  const appendedText = finalDecision.content.filter(b => b.type === 'text').map(b => b.text).join('\n')
  assert.match(appendedText, /\[System 1 Monitor\]/)
  assert.match(appendedText, /Target shifted out of gripper zone/)
  assert.equal(finalDecision.content.some(b => b.type === 'image'), true)
})

test('failClosed evaluator crash triggers fallback stop with actualJudgment=false', async () => {
  const scope = makePipelineScope()
  const service = createPtcSystem1Service(scope, { failClosed: true })
  service.registerMonitoredAction({ owner: 'demo', toolName: 'act' })
  service.setEvaluator({
    name: 'broken-system1',
    async evaluate() { throw new Error('provider 503') },
  })
  const detach = service.attachScope(scope)
  const agent = { id: 'main-agent-2' }
  const rootToken = Symbol('run')
  const rootExec = { name: 'run_code', parent: undefined, agent, token: rootToken, signal: new AbortController().signal, arguments: {} }
  await scope.runExecute(rootExec, async exec => {
    const s1 = { name: 'act', parent: rootToken, agent, token: Symbol('s1'), signal: exec.signal, arguments: {} }
    await scope.runPost(s1, { content: [{ type: 'text', text: 'done' }], isError: false })
    await new Promise(r => setTimeout(r, 20))
    return { content: [{ type: 'text', text: 'aborted' }], isError: true }
  })
  detach()
  const summary = service.lastRunSummary('main-agent-2')
  assert.equal(summary.stoppedEarly, true)
  assert.equal(summary.actualJudgment, false)
  assert.match(summary.stopReason, /provider 503/)
})

test('SubagentForkSystem1Evaluator passes configurable model/provider/preset to 0.2.2-rc.1 startActivation and real Cordis plugin boots cleanly', async () => {
  const capturedSpecs = []
  const ctx = new Context()
  ctx.provide('tools', { register() {} })
  ctx.provide('attachments', { async admitPromptContent(parts) { return parts } })
  ctx.provide('agents', {})
  ctx.provide('subagents', {
    async startActivation(spec) {
      capturedSpecs.push(spec)
      return {
        result: Promise.resolve({ stopReason: 'completed', structured: { stop: false, reason: 'Motion matches goal' } }),
        async dispose() {},
      }
    },
  })
  const fiber = await ctx.plugin(system1Plugin, { provider: 'fast-provider', model: 'system1-vlm', agentPreset: 's1-vision' })
  const svc = ctx.get('ptcSystem1')
  assert.ok(svc)
  const evaluator = svc.getEvaluator()
  assert.ok(evaluator instanceof SubagentForkSystem1Evaluator)
  const verdict = await evaluator.evaluate({
    runId: 'r1',
    step: { stepIndex: 1, toolName: 'grasp', actionKind: 'grasp', owner: 'pyrualean', args: {}, resultText: 'ok', isError: false, completedAtMs: 1 },
    previousSteps: [],
    monitoredSpec: { owner: 'pyrualean', toolName: 'grasp' },
    agent: { id: 'root' },
    signal: new AbortController().signal,
    policy: '',
  })
  assert.equal(verdict.stop, false)
  assert.equal(capturedSpecs.length, 1)
  assert.equal(capturedSpecs[0].request.agentOptions.provider, 'fast-provider')
  assert.equal(capturedSpecs[0].request.agentOptions.model, 'system1-vlm')
  assert.equal(capturedSpecs[0].request.agentPreset, 's1-vision')
  await fiber.dispose()
})
