import assert from 'node:assert/strict'
import { test } from 'node:test'
import { installExecutionHooks } from '../lib/index.js'
import { EpisodeGate } from '../lib/protocol.js'
import { ready, png, response, finished } from './fixtures.mjs'

function hooks(mode = 'ptc', overrides = {}) {
  const events = new Map(), calls = [], saved = [], failures = []
  const gate = new EpisodeGate(ready(mode))
  const scope = { on: (event, handler) => events.set(event, handler), attachments: { saveImages: async images => {
    saved.push(images); return images.map(image => ({ id: image.name, name: image.name }))
  } } }
  const control = async operation => {
    calls.push(operation)
    if (overrides[operation]) return overrides[operation]()
    return operation === 'program_begin'
      ? { ok: true, episode_id: 'test-episode', program: 1, executions_used: 0, budget_exhausted: false }
      : { ok: true, episode_id: 'test-episode', program: 1, executions_used: 1, counted: true,
        images: [{ name: 'agentview', mimeType: 'image/png', data: png }], image_errors: ['missing wrist'] }
  }
  installExecutionHooks(scope, gate, control, () => {}, reason => failures.push(reason))
  return { events, calls, saved, failures, gate, scope }
}
const execution = (name = 'run_code') => ({ name, token: Symbol('call'), signal: new AbortController().signal })
const accepted = async () => ({ kind: 'accept' })

test('program windows bracket dispatch and post-execute admits outer images', async () => {
  const h = hooks(), exec = execution()
  const result = { isError: false, value: { logs: ['first', 'second'], result: { value: 42 } }, content: [] }
  assert.equal(await h.events.get('tools/execute')(exec, async () => { h.calls.push('dispatch'); return result }), result)
  assert.deepEqual(h.calls, ['program_begin', 'dispatch', 'program_end'])
  const post = await h.events.get('tools/post-execute')(exec, result, accepted)
  assert.equal(post.kind, 'accept')
  const feedback = JSON.parse(post.content[0].text)
  assert.equal(feedback.cell, 1); assert.equal(feedback.stdout, 'first\nsecond')
  assert.equal(feedback.value, '{"value":42}')
  assert.deepEqual(feedback.images, ['agentview']); assert.deepEqual(feedback.image_errors, ['missing wrist'])
  assert.equal(post.content[1].type, 'image')
  assert.equal(h.saved.length, 1)
  assert.deepEqual(h.saved[0][0], { name: 'agentview', mediaType: 'image/png', data: Buffer.from(png, 'base64') })
  assert.equal(h.gate.executions, 1); assert.equal(h.gate.runCodeCalls, 1)
})

test('program end runs after throws, failure results and aborted dispatch', async () => {
  for (const behavior of ['throw', 'error', 'abort']) {
    const h = hooks(), exec = execution()
    const controller = new AbortController(); exec.signal = controller.signal
    const work = h.events.get('tools/execute')(exec, async () => {
      if (behavior === 'throw') throw new Error('runtime failed')
      if (behavior === 'abort') controller.abort()
      return { isError: true, error: { message: behavior }, content: [] }
    })
    if (behavior === 'throw') await assert.rejects(work, /runtime failed/)
    else {
      const result = await work
      const post = await h.events.get('tools/post-execute')(exec, result, accepted)
      assert.equal(JSON.parse(post.content[0].text).exception, behavior)
    }
    assert.deepEqual(h.calls, ['program_begin', 'program_end'])
  }
})

test('failed begin never dispatches and failed end fails closed', async () => {
  const begin = hooks('ptc', { program_begin: () => { throw new Error('begin failed') } })
  await assert.rejects(begin.events.get('tools/execute')(execution(), () => assert.fail('dispatched')), /begin failed/)
  assert.deepEqual(begin.calls, ['program_begin'])
  assert.deepEqual(begin.failures, ['host_control_failed'])
  const end = hooks('ptc', { program_end: () => { throw new Error('end failed') } })
  await assert.rejects(end.events.get('tools/execute')(execution(), async () => ({ isError: false, value: {}, content: [] })), /end failed/)
  assert.deepEqual(end.calls, ['program_begin', 'program_end'])
  assert.deepEqual(end.failures, ['host_control_failed'])
})

test('successful finish calls concludeTurn and reauthors the canonical success', async () => {
  for (const mode of ['ptc', 'direct']) {
    const h = hooks(mode), exec = execution('mcp__pyrualean__finish')
    if (mode === 'ptc') exec.parent = Symbol('parent')
    let concluded = false
    exec.concludeTurn = () => { concluded = true }
    const result = finished(mode)
    const returned = await h.events.get('tools/execute')(exec, async () => result)
    assert.equal(concluded, true); assert.notEqual(returned, result); assert.deepEqual(returned, result)
    h.gate.observe(exec.name, returned)
    assert.equal(h.gate.admitStep(), false)
    assert.deepEqual(h.calls, [])
    concluded = false
    await h.events.get('tools/execute')(exec, async () => response({ error: 'failed' }, mode === 'direct' ? null : undefined))
    assert.equal(concluded, false)
  }
})

test('finish-only program count comes from host; direct calls never open programs', async () => {
  const h = hooks('ptc', { program_end: () => ({ program: 1, executions_used: 0, counted: false, images: [], image_errors: [] }) })
  await h.events.get('tools/execute')(execution(), async () => ({ isError: false, value: {}, content: [] }))
  assert.equal(h.gate.executions, 0); assert.equal(h.gate.runCodeCalls, 1)
  const direct = hooks('direct'), exec = execution('mcp__pyrualean__python'), result = response({ cell: 7 }, null)
  assert.equal(await direct.events.get('tools/execute')(exec, async () => result), result)
  direct.gate.observe(exec.name, result)
  assert.equal(direct.gate.executions, 7)
  assert.deepEqual(await direct.events.get('tools/post-execute')(exec, result, accepted), { kind: 'accept' })
  assert.deepEqual(direct.calls, []); assert.deepEqual(direct.saved, [])
  assert.equal(direct.events.has('tools/ptc-dispatch-log'), false)
})

test('nested image blocks are blocked instead of using deferred PTC images', async () => {
  const h = hooks(), exec = { ...execution('mcp__pyrualean__robot_get'), parent: Symbol('program') }
  const post = await h.events.get('tools/post-execute')(exec, { isError: false, content: [{ type: 'image', attachment: {} }] }, accepted)
  assert.equal(post.kind, 'block')
  assert.ok(post.feedback.every(block => block.type === 'text'))
  assert.deepEqual(h.failures, ['invalid_robot_response'])
})

test('dispatch waterfall summarizes large text and leaves ordinary text unchanged', async () => {
  const h = hooks(), listener = h.events.get('tools/ptc-dispatch-log')
  for (const size of [65536, 65537]) {
    const content = [{ type: 'text', text: 'x'.repeat(size) }]
    const logged = await listener({}, async () => content)
    if (size === 65536) assert.equal(logged[0], content[0])
    else assert.equal(JSON.parse(logged[0].text).chars, size)
    assert.equal(content[0].text.length, size)
  }
})
