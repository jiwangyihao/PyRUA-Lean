import assert from 'node:assert/strict'
import { test } from 'node:test'
import { parseLaunchArgs, resultStatus } from '../lib/launch.js'
import { armDeadline, disposeMcpFiber, errorRecord, outsideWorkspace, parsePolicyClock, PolicyClock, policyDeadline, validateHostResponse, hostControl } from '../lib/lifecycle.js'
import { EpisodeGate } from '../lib/protocol.js'
import { ready, png } from './fixtures.mjs'

test('launch CLI derives mode from ready and preserves ordered provider patches', () => {
  const args = parseLaunchArgs(['--ready-file', '/control/ready.json', '--provider', 'provider', '--model', 'model', '--reasoning', 'high', '--patch', '/a.yml', '--patch', '/b.yml', '--home', '/home/owned', '--out', '/control/harness/harness-result.json'])
  assert.deepEqual(args.patches, ['/a.yml', '/b.yml'])
  assert.equal(args.out, '/control/harness/harness-result.json')
  assert.equal(args.reasoning, 'high')
  assert.throws(() => parseLaunchArgs(['--ready-file', '/ready']))
  assert.throws(() => parseLaunchArgs(['--ready-file', '/ready', '--provider', 'p', '--model', 'm', '--out', '/harness/harness-result.json', '--mode', 'native-tools']))
})

test('launch requires an explicit nonempty host-result file without an output default', () => {
  const args = ['--ready-file', '/control/ready.json', '--provider', 'p', '--model', 'm']
  assert.throws(() => parseLaunchArgs(args), /--out is required/)
  assert.throws(() => parseLaunchArgs([...args, '--out', ' ']), /--out is required/)
  assert.equal(parseLaunchArgs([...args, '--out', '/harness/custom-result.json']).out, '/harness/custom-result.json')
})

test('control files cannot be placed inside the policy workspace', () => {
  assert.throws(() => outsideWorkspace('/tmp/work', '/tmp/work/ready.json'))
  assert.throws(() => outsideWorkspace('/tmp/work', '/tmp/work'))
  assert.throws(() => outsideWorkspace('/tmp/work', 'relative.json'))
  assert.doesNotThrow(() => outsideWorkspace('/tmp/work', '/tmp/work-controls/ready.json'))
  for (const path of ['/episode/control/ready.json', '/episode/robot/result.json', '/episode/harness/harness-result.json']) {
    assert.doesNotThrow(() => outsideWorkspace('/episode/harness/workspace-fixture', path))
  }
})

test('deadline timer is cancellable and preserves the fixed epoch', async () => {
  let fired = false
  const cancel = armDeadline(Date.now() + 5, () => { fired = true })
  cancel()
  await new Promise(resolve => setTimeout(resolve, 15))
  assert.equal(fired, false)
  armDeadline(Date.now() - 1, () => { fired = true })
  assert.equal(fired, true)
})

test('clock parsing validates the relay schema and caps the absolute deadline', () => {
  const value = { ...ready(), deadline_ms: 2000, absolute_deadline_ms: 8000 }
  const clock = { schema: 'atomic-rate-limit-clock-v1', deadline_ms: 9000, absolute_deadline_ms: 10000, rate_limit_unresolved: false }
  assert.equal(policyDeadline(value, clock), 8000)
  assert.equal(policyDeadline(value, { ...clock, deadline_ms: 3000.25 }), 3000.25)
  for (const invalid of [null, {}, { ...clock, schema: 'wrong' }, { ...clock, deadline_ms: Infinity },
    { ...clock, absolute_deadline_ms: -1 }, { ...clock, rate_limit_unresolved: 'false' }]) {
    assert.equal(policyDeadline(value, invalid), 2000)
    assert.equal(parsePolicyClock(value, invalid).rate_limit_unresolved, false)
  }
  const gate = new EpisodeGate(value)
  gate.updateClock(parsePolicyClock(value, { ...clock, rate_limit_unresolved: true }))
  assert.equal(gate.denial(1000), 'episode_closed:rate_limit_unresolved')
  const expired = new EpisodeGate(value)
  assert.equal(expired.denial(2000), 'episode_closed:deadline')
})

test('clock fetch uses capability and frozen fallback after any failed read', async () => {
  const value = ready()
  const extended = { schema: 'atomic-rate-limit-clock-v1', deadline_ms: value.deadline_ms + 10000,
    absolute_deadline_ms: value.absolute_deadline_ms, rate_limit_unresolved: false }
  let behavior = 'ok'
  const clock = new PolicyClock(value, 'fixture-capability', async (url, options) => {
    assert.equal(url, value.policy_clock_url)
    assert.equal(options.headers.Authorization, 'Bearer fixture-capability')
    assert.equal(options.redirect, 'error')
    assert.ok(options.signal instanceof AbortSignal)
    if (behavior === 'throw') throw new Error('unavailable')
    return { ok: behavior !== 'status', json: async () => {
      if (behavior === 'parse') throw new SyntaxError('invalid JSON')
      return behavior === 'shape' ? {} : extended
    } }
  })
  for (const failure of ['throw', 'status', 'parse', 'shape']) {
    behavior = 'ok'; await clock.refresh()
    assert.equal(clock.deadline(), extended.deadline_ms)
    behavior = failure; await clock.refresh()
    assert.equal(clock.deadline(), value.deadline_ms)
  }
})

test('clock watcher reports expiry and is cancellable without any network', async () => {
  for (const rate_limit_unresolved of [false, true]) {
    const value = { ...ready(), deadline_ms: Date.now() - 1 }
    const clock = new PolicyClock(value, 'fixture', async () => ({ ok: true, json: async () => ({
      schema: 'atomic-rate-limit-clock-v1', deadline_ms: value.deadline_ms,
      absolute_deadline_ms: value.absolute_deadline_ms, rate_limit_unresolved,
    }) }))
    const seen = []
    await new Promise(resolve => {
      const cancel = clock.watch(state => seen.push(state), reason => {
        seen.push(reason); cancel(); resolve()
      })
    })
    assert.equal(seen.length, 2)
    assert.equal(seen[1], rate_limit_unresolved ? 'rate_limit_unresolved' : 'deadline')
  }
  let release
  const clock = new PolicyClock(ready(), 'fixture', () => new Promise(resolve => { release = resolve }))
  let called = false
  const cancel = clock.watch(() => { called = true }, () => { called = true })
  cancel(); release({ ok: false })
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(called, false)
})

test('persisted unresolved clock evidence outranks a concurrent reader deadline fallback', async () => {
  const value = { ...ready(), deadline_ms: Date.now() - 1 }
  const pluginClock = new PolicyClock(value, 'fixture', async () => ({
    ok: true, json: async () => ({ schema: 'atomic-rate-limit-clock-v1',
      deadline_ms: value.deadline_ms, absolute_deadline_ms: value.absolute_deadline_ms, rate_limit_unresolved: true }),
  }))
  const launcherClock = new PolicyClock(value, 'fixture', async () => { throw new Error('clock temporarily unavailable') })
  const [observed, cancellation] = await Promise.all([
    pluginClock.refresh(),
    new Promise(resolve => {
      const cancel = launcherClock.watch(() => {}, reason => { cancel(); resolve(reason) })
    }),
  ])
  const gate = new EpisodeGate(value)
  gate.updateClock(observed)
  const policy = gate.snapshot()
  assert.equal(policy.stop_reason, 'rate_limit_unresolved')
  assert.equal(launcherClock.state.rate_limit_unresolved, false)
  assert.equal(cancellation, 'deadline')
  assert.equal(resultStatus(policy.stop_reason, 'aborted', true, cancellation), 'rate_limit_unresolved')
  assert.equal(resultStatus(null, 'aborted', true, cancellation), 'timeout')
  assert.equal(resultStatus(policy.stop_reason, 'aborted', true, 'signal'), 'planner_error')
})

test('host control response contracts admit images but reject mismatched identities', async () => {
  const value = ready()
  const claim = { ok: true, episode_id: value.episode_id }
  assert.equal(validateHostResponse(value, 'claim', claim), claim)
  const begin = { ...claim, program: 1, executions_used: 0, budget_exhausted: false }
  assert.equal(validateHostResponse(value, 'program_begin', begin), begin)
  const end = { ...claim, program: 1, executions_used: 1, counted: true,
    images: [{ name: 'agentview', mimeType: 'image/png', data: png }], image_errors: [] }
  assert.equal(validateHostResponse(value, 'program_end', end), end)
  for (const bad of [{ ...end, ok: false }, { ...end, episode_id: 'other' }, { ...end, program: 0 },
    { ...end, executions_used: 41 }, { ...end, image_errors: [1] },
    { ...end, images: [{ name: 'bad', mimeType: 'image/png', data: 'aaaa' }] }]) {
    assert.throws(() => validateHostResponse(value, 'program_end', bad))
  }
  await assert.rejects(hostControl(ready('direct'), 'fixture', 'claim'), /no host control channel/)
  await assert.rejects(hostControl(value, 'x'.repeat(5000), 'claim'), /Invalid host control request/)
})

test('host statuses distinguish policy exits from SDK failures', () => {
  for (const [stop, reason, failed, status] of [
    ['generation_limit', 'blocked', false, 'call_budget'],
    ['deadline', 'aborted', true, 'timeout'],
    ['rate_limit_unresolved', 'aborted', true, 'rate_limit_unresolved'],
    ['finished', 'completed', false, 'completed'],
    ['finished', 'blocked', false, 'completed'],
    [null, 'completed', false, 'completed'],
    [null, 'error', false, 'planner_error'],
    [null, 'max-tokens', false, 'planner_error'],
    [null, 'blocked', false, 'planner_error'],
    [null, 'completed', true, 'planner_error'],
    ['host_control_failed', null, false, 'planner_error'],
  ]) assert.equal(resultStatus(stop, reason, failed), status)
})


test('infrastructure and teardown causes are retained separately without success substitution', () => {
  const error = new AggregateError([new Error('SDK transport failed'), new Error('Host close unconfirmed')], 'Both operations failed')
  const record = errorRecord(error)
  assert.equal(record.name, 'AggregateError')
  assert.deepEqual(record.errors.map(error => error.message), ['SDK transport failed', 'Host close unconfirmed'])
})

test('MCP Fiber cleanup joins retained lifecycle work after observers detach', { timeout: 2_000 }, async () => {
  const observers = new Set([() => {}])
  let release
  const transition = new Promise(resolve => { release = resolve })
  const fiber = {
    uid: 1,
    inertia: transition,
    async dispose() { this.uid = null; observers.clear() },
    async await() { while (this.inertia) await this.inertia; return this },
  }
  let settled = false
  const closing = disposeMcpFiber(fiber, 500).then(() => { settled = true })
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(observers.size, 0)
  assert.equal(settled, false)
  fiber.inertia = undefined
  release()
  // Deliberately emit no status notification: public await() owns the join.
  await closing
  assert.equal(settled, true)
})

test('MCP Fiber cleanup bounds both incomplete lifecycle and an unsettled disposer', { timeout: 2_000 }, async () => {
  const pending = new Promise(() => {})
  const fiber = {
    uid: null,
    inertia: pending,
    async dispose() {},
    async await() { await this.inertia; return this },
  }
  await assert.rejects(disposeMcpFiber(fiber, 30), /MCP Fiber cleanup timed out/)
  await assert.rejects(disposeMcpFiber({ ...fiber, inertia: undefined, dispose: () => pending }, 30), /MCP Fiber cleanup timed out/)
})

test('MCP Fiber cleanup preserves rejection and does not infer disposal from a fulfilled method', async () => {
  const fiber = { uid: 1, inertia: undefined, async dispose() {}, async await() { return this } }
  const failure = new Error('Fiber disposal failed')
  await assert.rejects(disposeMcpFiber({ ...fiber, dispose: async () => { throw failure } }), error => error === failure)
  await assert.rejects(disposeMcpFiber(fiber), /did not settle after disposal/)
})

test('speculative clock refresh waits for the watcher then obtains new authoritative evidence', async () => {
  const descriptor = ready()
  const pending = Promise.withResolvers()
  const started = Promise.withResolvers()
  let reads = 0
  const expired = { schema: 'atomic-rate-limit-clock-v1', deadline_ms: Date.now() - 1,
    absolute_deadline_ms: descriptor.absolute_deadline_ms, rate_limit_unresolved: false }
  const clock = new PolicyClock(descriptor, 'fixture-capability', async () => {
    if (++reads === 1) { started.resolve(); return pending.promise }
    return { ok: true, json: async () => expired }
  })
  const watcher = clock.refresh()
  await started.promise
  const dispatch = clock.refreshFresh(new AbortController().signal)
  assert.equal(reads, 1)
  pending.resolve({ ok: true, json: async () => ({ ...expired, deadline_ms: descriptor.deadline_ms }) })
  await watcher
  assert.equal((await dispatch).deadline_ms, expired.deadline_ms)
  assert.equal(reads, 2, 'dispatch must not reuse a preexisting in-flight clock read')
})

test('speculative clock refresh rejects missing, malformed and aborted clock evidence', async () => {
  for (const response of [{ ok: false }, { ok: true, json: async () => ({}) }]) {
    const clock = new PolicyClock(ready(), 'fixture-capability', async () => response)
    await assert.rejects(clock.refreshFresh(new AbortController().signal), /Authoritative policy clock unavailable/)
  }
  const controller = new AbortController()
  controller.abort(new Error('caller canceled'))
  const clock = new PolicyClock(ready(), 'fixture-capability', async () => assert.fail('aborted refresh must not fetch'))
  await assert.rejects(clock.refreshFresh(controller.signal), /caller canceled/)
})
