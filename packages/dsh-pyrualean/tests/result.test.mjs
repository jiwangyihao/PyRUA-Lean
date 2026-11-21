import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdtemp, mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { DeepSeekHarness } from '@deepseek-ai/dsh-sdk-client'
import { launchEpisode } from '../lib/launch.js'
import { MAX_PAYLOAD_BYTES, MAX_RESULT_BYTES, writeResult } from '../lib/result.js'
import { ready } from './fixtures.mjs'

const runtimeReport = { schema: 'pyrualean-ptc-runtime-v1', variant: 'per-call', package: '@deepseek-ai/dsh-ptc-runtime-node', package_version: '0.2.2-rc.1', language: 'typescript', execution_mode: 'per-call', retains_state: false, adapter_revision: null, python: null }
const policy = { stop_reason: 'finished', counts: { admitted_generations: 30, executions: 30, run_code_calls: 30, robot_calls: 116 }, ptc_runtime: runtimeReport, mcp_fiber_disposal: { state: 'settled', error: null } }
function hostResult(argumentsValue) {
  const event = { type: 'tool/ptc-dispatch-start', seq: 1, time: 2, data: { rootCallId: 'root', parentCallId: 'parent', subCallId: 'sub', name: 'mcp__pyrualean__robot_call', counts: { robot_calls: 116 }, arguments: argumentsValue } }
  return { schema: 'pyrualean-dsh-result-v2', status: 'completed', policy, ptc_runtime: runtimeReport,
    run_result: { sessionId: 'fixture', finalResponse: 'done', finishReason: 'completed', events: [event], notifications: [{ method: 'session.event', params: { sessionId: 'fixture', event } }] }, partial_notifications: [] }
}
async function directory(t) {
  const path = await mkdtemp(join(tmpdir(), 'pyrualean-result-'))
  t.after(() => rm(path, { recursive: true, force: true }))
  return path
}

test('small results preserve native pretty JSON bytes, normalization, sharing and privacy', async t => {
  const dir = await directory(t), destination = join(dir, 'result.json')
  const shared = { quoted: 'a"b\\c\n\t', unicode: 'é🦾\ud800', values: [null, true, false, -0, NaN, Infinity] }
  const payload = { shared, again: shared, omitted: undefined, fn() {}, symbol: Symbol('x'),
    sparse: [undefined, , Symbol('x')], date: new Date('2026-11-17T00:00:00Z'),
    boxed: [new Number(3), new String('s'), new Boolean(false)], buffer: Buffer.from([0, 255]),
    custom: { toJSON(key) { return { key, value: 7 } } }, chunked: 'é🦾'.repeat(18000) }
  const value = hostResult(payload)
  await writeFile(destination, 'old', { mode: 0o600 })
  writeResult(destination, value)
  assert.equal(await readFile(destination, 'utf8'), JSON.stringify(value, null, 2) + '\n')
  assert.equal((await stat(destination)).mode & 0o077, 0)
  assert.deepEqual(await readdir(dir), ['result.json'])
})

test('oversized display arguments become exact hash-bound summaries without mutating calls', async t => {
  const dir = await directory(t), destination = join(dir, 'result.json')
  const row = Array.from({ length: 768 }, () => [17, 23, 41])
  const args = { method: 'display', args: [Array(512).fill(row)], kwargs: {} }
  const value = hostResult(args)
  const encoded = Buffer.from(JSON.stringify(args))
  assert.ok(encoded.length > MAX_PAYLOAD_BYTES)
  writeResult(destination, value)
  const output = JSON.parse(await readFile(destination, 'utf8'))
  const summary = { omitted: true, sha256: createHash('sha256').update(encoded).digest('hex'), bytes: encoded.length, preview: encoded.subarray(0, 256).toString('utf8') }
  assert.deepEqual(output.run_result.events[0].data.arguments, summary)
  assert.deepEqual(output.run_result.notifications[0].params.event.data.arguments, summary)
  assert.deepEqual(output.policy, policy)
  assert.deepEqual(output.ptc_runtime, runtimeReport)
  assert.deepEqual(output.run_result.events[0].data.counts, { robot_calls: 116 })
  assert.equal(output.run_result.events[0].data.rootCallId, 'root')
  assert.equal(value.run_result.events[0].data.arguments, args)
  assert.equal(args.args[0].length, 512)
  assert.ok((await stat(destination)).size < MAX_RESULT_BYTES)
})

test('payload threshold and preview count UTF-8 bytes, not characters', async t => {
  const destination = join(await directory(t), 'result.json')
  const text = 'é'.repeat(MAX_PAYLOAD_BYTES / 2 + 1)
  writeResult(destination, hostResult(text))
  const summary = JSON.parse(await readFile(destination, 'utf8')).run_result.events[0].data.arguments
  const encoded = Buffer.from(JSON.stringify(text))
  assert.equal(summary.bytes, encoded.length)
  assert.equal(summary.sha256, createHash('sha256').update(encoded).digest('hex'))
  const preview = Buffer.from(summary.preview)
  assert.ok(preview.length <= 256)
  assert.ok(encoded.subarray(0, preview.length).equals(preview))
  assert.ok(!summary.preview.includes('\ufffd'))
})

test('aggregate document budget lowers the payload threshold without dropping events', async t => {
  const destination = join(await directory(t), 'result.json')
  const text = 'x'.repeat(512 * 1024)
  const value = hostResult({})
  value.run_result.events = Array.from({ length: 150 }, (_, index) => ({ type: 'assistant/message', seq: index, time: index, data: { content: text, counts: { tokens: 2 } } }))
  value.run_result.notifications = []
  writeResult(destination, value)
  const output = JSON.parse(await readFile(destination, 'utf8'))
  assert.ok((await stat(destination)).size <= MAX_RESULT_BYTES)
  assert.equal(output.run_result.events.length, 150)
  for (const [index, event] of output.run_result.events.entries()) {
    assert.equal(event.seq, index)
    assert.equal(event.time, index)
    assert.deepEqual(event.data.counts, { tokens: 2 })
    assert.equal(event.data.content.omitted, true)
    assert.equal(event.data.content.bytes, text.length + 2)
  }
  assert.equal(value.run_result.events[0].data.content, text)
  assert.deepEqual(output.policy, policy)
  assert.deepEqual(output.ptc_runtime, runtimeReport)
})

test('serialization failures leave the previous result intact and no partial files', async t => {
  const dir = await directory(t), destination = join(dir, 'result.json')
  await writeFile(destination, 'prior result', { mode: 0o600 })
  const cycle = {}; cycle.self = cycle
  for (const value of [cycle, { value: 1n }, { value: Object(1n) }]) {
    assert.throws(() => writeResult(destination, value), TypeError)
    assert.equal(await readFile(destination, 'utf8'), 'prior result')
    assert.deepEqual(await readdir(dir), ['result.json'])
  }
})

test('launcher retains complete terminal policy, native result and runtime when disposal fails', async t => {
  const dir = await directory(t), workspace = join(dir, 'workspace'), controls = join(dir, 'control')
  await mkdir(workspace); await mkdir(controls)
  const input = { ...ready(), workspace, out_dir: controls }
  const readyFile = join(controls, 'ready.json'), destination = join(controls, 'host-result.json')
  await writeFile(readyFile, JSON.stringify(input), { mode: 0o600 })
  const environment = { ATOMIC_RELAY_CAPABILITY: 'fixture-capability', PYRUALEAN_HOST_CONTROL_TOKEN: 'fixture-control', PYRUALEAN_DSH_PTC_VARIANT: 'per-call' }
  const prior = Object.fromEntries(Object.keys(environment).map(key => [key, process.env[key]]))
  Object.assign(process.env, environment)
  t.after(() => { for (const [key, value] of Object.entries(prior)) { if (value === undefined) delete process.env[key]; else process.env[key] = value } })
  t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => ({ schema: 'atomic-rate-limit-clock-v1', deadline_ms: input.deadline_ms, absolute_deadline_ms: input.absolute_deadline_ms, rate_limit_unresolved: false }) }))
  let native
  t.mock.method(DeepSeekHarness.prototype, 'session', function (sessionId) {
    const writePolicy = () => writeFile(join(controls, 'policy-state.json'), JSON.stringify({ ...policy, startup_verified: true, episode_id: input.episode_id, session_id: sessionId }))
    return {
      getWorkingDirectory: async () => { await writePolicy(); return workspace },
      run: async () => {
        native = { sessionId, finalResponse: 'done', finishReason: 'completed', events: [{ type: 'turn/end', data: { reason: { kind: 'completed' } } }], notifications: [] }
        return native
      },
    }
  })
  t.mock.method(DeepSeekHarness.prototype, 'close', async () => { throw new Error('disposal fixture') })
  const launched = await launchEpisode({ readyFile, provider: 'fixture', model: 'never-called', patches: [], home: join(controls, 'home'), out: destination })
  const output = JSON.parse(await readFile(destination, 'utf8'))
  assert.equal(launched.exitCode, 1)
  assert.equal(output.status, 'planner_error')
  assert.deepEqual(output.run_result, native)
  assert.deepEqual(output.ptc_runtime, runtimeReport)
  assert.equal(output.policy.stop_reason, 'finished')
  assert.deepEqual(output.policy.counts, policy.counts)
  assert.equal(output.errors[0].phase, 'cleanup')
  assert.equal(output.errors[0].message, 'disposal fixture')
})
