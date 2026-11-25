import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { Session, SessionId, SessionStore } from '@deepseek-ai/dsh-session'
import { SubagentForkSystem1Evaluator } from '../lib/evaluator.js'

const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aOc8AAAAASUVORK5CYII='

function inferenceFixture(session = Session.create(SessionId('vision-session'))) {
  const calls = [], admissions = []
  const ctx = {
    attachments: { async admitPromptContent(parts) {
      admissions.push(parts)
      return parts.map((part, index) => ({ type: 'image', attachment: {
        attachmentId: `image-${index}`, name: part.name, mediaType: part.mediaType,
        bytes: Buffer.from(part.data, 'base64').length, width: 1, height: 1,
      } }))
    } },
    llm: { async prepareCall(config) {
      return { config, async *stream(options) {
        calls.push(options)
        yield { type: 'block-start', index: 0, blockType: 'text' }
        yield { type: 'text-delta', index: 0, text: '{"stop":false,"reason":"The target is stable in both views"}' }
        yield { type: 'finish', reason: { kind: 'stop' } }
      } }
    } },
    subagents: { startActivation() { assert.fail('System 1 must not create a tool-capable child') } },
  }
  const agent = {
    id: 'vision-root', options: { provider: 'local-fixture', model: 'vision-fixture' },
    model: { current: () => ({ provider: 'local-fixture', model: 'vision-fixture' }) },
    session,
  }
  const input = observation => ({
    runId: 'vision-run',
    step: { stepIndex: 2, toolName: 'grasp', actionKind: 'robot_action', owner: 'pyrualean-episode', args: {},
      resultText: 'grasped', isError: false, completedAtMs: 1, observation },
    previousSteps: [], monitoredSpec: { owner: 'pyrualean-episode', toolName: 'grasp' },
    agent, signal: new AbortController().signal, policy: 'Inspect the held object.',
  })
  return { evaluator: new SubagentForkSystem1Evaluator(ctx), calls, admissions, session, input }
}

test('actual admitted camera images appear in the model prompt in their stable host order', async () => {
  const f = inferenceFixture()
  const images = ['front', 'wrist'].map(name => ({ name, mimeType: 'image/png', data: png }))
  const result = await f.evaluator.evaluate(f.input({ state: { held: true }, images, program: 1, sequence: 2 }))
  assert.equal(result.actualJudgment, true)
  assert.equal(result.stop, false)
  assert.equal(f.admissions.length, 1)
  assert.deepEqual(f.admissions[0].map(part => [part.name, part.mediaType, part.data]), images.map(image => [image.name, image.mimeType, image.data]))
  assert.equal(f.calls.length, 1)
  assert.deepEqual(f.calls[0].tools, [])
  const content = f.calls[0].messages[0].content
  assert.match(content[0].text, /Attached camera views \(in order\): front, wrist/)
  assert.deepEqual(content.slice(1).map(block => [block.type, block.attachment.name]), [['image', 'front'], ['image', 'wrist']])
  assert.equal(f.calls[0].purpose, 'system1-monitor')
  const records = f.session.snapshotEvents()
  assert.deepEqual(records.map(event => event.type), ['plugin:dsh-ptc-system1/inference-start', 'plugin:dsh-ptc-system1/inference-end'])
  assert.ok(records.every(event => event.ignorable === true))
})

test('missing captures never invent camera labels or image blocks', async () => {
  const f = inferenceFixture()
  await f.evaluator.evaluate(f.input({ state: { cameras: ['front', 'wrist'] }, images: [], note: 'capture timeout' }))
  assert.deepEqual(f.admissions, [])
  const content = f.calls[0].messages[0].content
  assert.equal(content.length, 1)
  assert.match(content[0].text, /No camera images are attached/)
  assert.doesNotMatch(content[0].text, /Attached camera views/)
  assert.match(content[0].text, /capture timeout/)
})

test('only returned views are labeled when a non-robot observer provides partial imagery', async () => {
  const f = inferenceFixture()
  await f.evaluator.evaluate(f.input({ state: { expectedCameras: ['front', 'wrist'] },
    images: [{ name: 'wrist', mimeType: 'image/png', data: png }] }))
  const text = f.calls[0].messages[0].content[0].text
  assert.match(text, /Attached camera views \(in order\): wrist(?:\n|$)/)
  assert.doesNotMatch(text, /Attached camera views \(in order\): front/)
  assert.equal(f.calls[0].messages[0].content.filter(block => block.type === 'image').length, 1)
})

test('real SessionStore-returned sessions persist vision judgments as ignorable plugin records', async () => {
  const ctx = new Context()
  const sessions = new SessionStore(ctx)
  const records = []
  const off = ctx.on('session/event', (_session, event) => { records.push(event) })
  try {
    const f = inferenceFixture(sessions.create(SessionId('stored-vision-session')))
    const verdict = await f.evaluator.evaluate(f.input({ state: { held: true }, images: [{ name: 'wrist', mimeType: 'image/png', data: png }] }))
    assert.equal(verdict.actualJudgment, true)
    assert.deepEqual(records.map(event => event.type), ['plugin:dsh-ptc-system1/inference-start', 'plugin:dsh-ptc-system1/inference-end'])
    assert.ok(records.every(event => event.ignorable === true))
    assert.equal(f.calls[0].messages[0].content.filter(block => block.type === 'image').length, 1)
  } finally { off() }
})
