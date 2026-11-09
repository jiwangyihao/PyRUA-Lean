import assert from 'node:assert/strict'
import { test } from 'node:test'
import { parseLaunchArgs } from '../lib/launch.js'
import { armDeadline, disposeMcpFiber, errorRecord, outsideWorkspace } from '../lib/lifecycle.js'

test('launch CLI has only the native PTC surface and preserves ordered provider patches', () => {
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
