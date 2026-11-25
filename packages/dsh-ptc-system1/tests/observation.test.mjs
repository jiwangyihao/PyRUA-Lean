import assert from 'node:assert/strict'
import { test } from 'node:test'
import { RunMonitorScope } from '../lib/monitor.js'

const verdict = (stop = false) => ({ stop, replan: stop, reason: stop ? 'Unsafe wrist view' : 'Safe', actualJudgment: true })
const deferred = () => {
  let resolve
  const promise = new Promise(done => { resolve = done })
  return { promise, resolve }
}
function fixture(evaluate, config = {}) {
  const cancellations = []
  const service = {
    config: { failClosed: true, maxInFlight: 8, evaluateTimeoutMs: 1000, policy: '', ...config },
    getEvaluator: () => ({ name: 'test-observer', evaluate }),
    cancelAdmission: (agent, reason) => cancellations.push({ agent, reason }),
  }
  const parent = new AbortController()
  const run = new RunMonitorScope(service, { id: 'test-agent' }, parent.signal)
  const exec = () => ({ name: 'move', token: Symbol('move'), signal: parent.signal })
  const result = { isError: false, content: [{ type: 'text', text: 'moved' }] }
  return { run, exec, result, parent, cancellations }
}
const action = { owner: 'robot', toolName: 'move' }

for (const failClosed of [true, false]) {
  test(`observation exceptions report diagnostics and obey failClosed=${failClosed}`, async () => {
    let calls = 0
    const f = fixture(async input => { calls++; assert.match(input.step.observation.note, /camera timed out/); return verdict() }, { failClosed })
    await f.run.recordStepAndEvaluate({ ...action, async captureObservation() { throw new Error('camera timed out') } }, f.exec(), {}, f.result)
    const summary = await f.run.settle()
    assert.equal(summary.stoppedEarly, failClosed)
    assert.equal(summary.actualJudgment, false)
    assert.equal(calls, failClosed ? 0 : 1)
    assert.match(summary.errors[0], /Observation capture failed.*camera timed out/)
    assert.match(f.run.formatFeedbackBlock(), /diagnostic: Observation capture failed/)
    assert.equal(f.cancellations.length, failClosed ? 1 : 0)
  })
}

test('capture completes before its action post-hook returns; inference remains asynchronous', async () => {
  const capture = deferred(), judgment = deferred()
  const f = fixture(() => judgment.promise)
  let returned = false
  const recording = f.run.recordStepAndEvaluate({ ...action, captureObservation: () => capture.promise }, f.exec(), {}, f.result).then(() => { returned = true })
  await Promise.resolve()
  assert.equal(returned, false)
  capture.resolve({ state: { step: 8 }, sequence: 2, program: 1, images: [] })
  await recording
  assert.equal(returned, true)
  assert.equal(f.run.verdicts.length, 0)
  assert.equal(f.run.steps[0].observation.sequence, 2)
  judgment.resolve(verdict())
  await f.run.settle()
  assert.equal(f.run.verdicts.length, 1)
})

test('first stop cancels every pending evaluation and admission, ignores late uncooperative results', async () => {
  const first = deferred(), second = deferred(), seen = []
  const f = fixture(input => { seen.push(input.signal); return input.step.stepIndex === 1 ? first.promise : second.promise })
  const observation = { state: { dropped: true }, images: [{ name: 'wrist', mimeType: 'image/png', data: 'actual-test-image' }] }
  await f.run.recordStepAndEvaluate({ ...action, captureObservation: async () => observation }, f.exec(), {}, f.result)
  await f.run.recordStepAndEvaluate(action, f.exec(), {}, f.result)
  first.resolve(verdict(true))
  const summary = await f.run.settle()
  assert.equal(summary.stoppedEarly, true)
  assert.equal(f.run.signal.aborted, true)
  assert.equal(seen[1].aborted, true)
  assert.equal(f.run.latestStopObservation, observation)
  assert.deepEqual(f.cancellations, [{ agent: 'test-agent', reason: 'Unsafe wrist view' }])
  assert.equal(summary.errors.length, 0, 'cascaded cancellation is not a second monitor failure')
  second.resolve(verdict())
  await Promise.resolve(); await Promise.resolve()
  assert.equal(f.run.summary().verdicts.length, 1, 'late canceled judgments must not mutate the summary')
})

test('maxInFlight applies backpressure without dropping action evidence, and duplicate hooks are idempotent', async () => {
  const first = deferred(), inputs = []
  const f = fixture(input => { inputs.push(input); return input.step.stepIndex === 1 ? first.promise : Promise.resolve(verdict()) }, { maxInFlight: 1 })
  const one = f.exec()
  await f.run.recordStepAndEvaluate(action, one, {}, f.result)
  await f.run.recordStepAndEvaluate(action, one, {}, f.result)
  const recording = f.run.recordStepAndEvaluate(action, f.exec(), {}, f.result)
  await Promise.resolve()
  assert.equal(inputs.length, 1)
  assert.equal(f.run.steps.length, 2)
  first.resolve(verdict())
  await recording
  await f.run.settle()
  assert.equal(inputs.length, 2)
  assert.deepEqual(f.run.verdicts.map(item => item.stepIndex), [1, 2])
})

test('timeout settles an evaluator that ignores AbortSignal, rather than hanging root completion', async () => {
  const f = fixture(() => new Promise(() => {}), { evaluateTimeoutMs: 20 })
  let deadline
  const bounded = new Promise((_, reject) => { deadline = setTimeout(() => reject(new Error('monitor failed to settle')), 1000) })
  try {
    await f.run.recordStepAndEvaluate(action, f.exec(), {}, f.result)
    const summary = await Promise.race([f.run.settle(), bounded])
    assert.equal(summary.stoppedEarly, true)
    assert.equal(summary.actualJudgment, false)
    assert.match(summary.errors[0], /evaluation failed/)
  } finally { clearTimeout(deadline) }
})

test('parent cancellation and normal completion do not synthesize a fallback or discard normal admission', async () => {
  const waiting = deferred()
  const f = fixture(() => waiting.promise)
  await f.run.recordStepAndEvaluate(action, f.exec(), {}, f.result)
  f.parent.abort(new Error('episode ended'))
  const summary = await f.run.settle()
  assert.equal(summary.stoppedEarly, false)
  assert.deepEqual(summary.verdicts, [])
  assert.deepEqual(summary.errors, [])
  assert.deepEqual(f.cancellations, [])
  const normal = fixture(async () => verdict())
  await normal.run.recordStepAndEvaluate(action, normal.exec(), {}, normal.result)
  await normal.run.settle()
  assert.deepEqual(normal.cancellations, [])
})
