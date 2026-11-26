import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { apply, boundedHistory, canonical, fingerprint, sha256, sourceWire } from './round2_context_observer.mjs'

const attachments = { readImage: async ref => ({ ref, data: Buffer.from('camera bytes') }) }
const ref = { attachmentId: 'sha256:image', mediaType: 'image/png', width: 2, height: 2, bytes: 12 }

test('native projection keeps complete public roles, images and exact pending arguments without reasoning', async () => {
  const args = '{"code":"await tools.state({});", "description":"read"}'
  const messages = [
    { role: 'system', content: [{ type: 'text', text: 'system contract' }] },
    { role: 'developer', content: [{ type: 'text', text: 'developer contract' }] },
    { role: 'user', content: [{ type: 'image', attachment: ref }] },
    { role: 'assistant', source: { replay: { reasoning: 'PRIVATE_REPLAY' } }, content: [
      { type: 'reasoning', text: 'PRIVATE_REASONING' },
      { type: 'tool-call', id: 'call_done|fc_prior', name: 'run_code', arguments: '{}' },
    ] },
    { role: 'tool', toolCallId: 'call_done|fc_prior', content: [{ type: 'text', text: 'real result' }] },
    { role: 'assistant', content: [{ type: 'tool-call', id: 'pending', name: 'run_code', arguments: args }] },
  ]
  const observed = await sourceWire(messages, attachments)
  assert.deepEqual(observed.proof.items.slice(0, 3).map(item => item.role), ['system', 'developer', 'user'])
  assert.equal(observed.proof.items[3].type, 'function_call')
  assert.equal(observed.proof.items[4].type, 'function_call_output')
  assert.deepEqual(observed.proof.items.slice(3, 5).map(item => item.call_id), ['call_done', 'call_done'])
  assert.equal(observed.proof.items[5].role, 'assistant')
  assert.equal(observed.pending.length, 1)
  assert.equal(observed.pending[0].arguments_sha256, sha256(args))
  assert.equal(observed.pending[0].arguments_json_sha256, sha256(canonical(JSON.parse(args))))
  assert.equal(observed.proof.items[2].images[0].sha256, sha256(Buffer.from('camera bytes')))
  assert.equal(JSON.stringify(observed).includes('PRIVATE_'), false)
  const changed = structuredClone(messages)
  changed[5].content[0].arguments = '{"code":"different"}'
  assert.notEqual((await sourceWire(changed, attachments)).proof.input_sha256, observed.proof.input_sha256)
})

test('wire fingerprint uses sorted keys, ordered arrays and decoded image identity', () => {
  const a = [{ role: 'user', content: [{ type: 'input_image', mimeType: 'image/png', sha256: 'a'.repeat(64) }] }]
  const b = [{ content: [{ sha256: 'a'.repeat(64), mimeType: 'image/png', type: 'input_image' }], role: 'user' }]
  assert.deepEqual(fingerprint(a), fingerprint(b))
  assert.notEqual(fingerprint(a).input_sha256,
    fingerprint([{ ...a[0], content: [{ ...a[0].content[0], sha256: 'b'.repeat(64) }] }]).input_sha256)
})

test('history selection respects K and an oversized record clears older history', () => {
  const entries = [1, 2, 3, 4].map(n => ({ run_id: `r${n}`, cache_bytes: 10, images: 1 }))
  assert.deepEqual(boundedHistory(entries, { recentJudgmentsWindow: 2 }).map(entry => entry.run_id), ['r3', 'r4'])
  assert.deepEqual(boundedHistory([...entries, { run_id: 'oversized', cache_bytes: 100, images: 1 }], { historyMaxBytes: 50 }), [])
  assert.deepEqual(boundedHistory([...entries, { run_id: 'oversized', cache_bytes: 100, images: 1 },
    { run_id: 'new', cache_bytes: 10, images: 1 }], { historyMaxBytes: 50 }).map(entry => entry.run_id), ['new'])
})

test('observer hooks produce digest-only proof and never replace the main request or executor', async () => {
  const directory = mkdtempSync(join(tmpdir(), 'round2-context-test-'))
  const oldTrace = process.env.PYRUALEAN_BENCH_TRACE
  const oldEpisode = process.env.PYRUALEAN_MODEL_EPISODE
  process.env.PYRUALEAN_BENCH_TRACE = join(directory, 'trace.jsonl')
  process.env.PYRUALEAN_MODEL_EPISODE = 'unit-context'
  try {
    const handlers = new Map()
    const ctx = { attachments, on: (name, handler) => handlers.set(name, handler) }
    apply(ctx)
    const publicPrefix = [
      { role: 'system', content: [{ type: 'text', text: 'PUBLIC_SYSTEM_NOT_PERSISTED' }] },
      { role: 'user', content: [{ type: 'text', text: 'PUBLIC_TASK_NOT_PERSISTED' }] },
    ]
    const args = { code: 'PUBLIC_CODE_NOT_PERSISTED', description: 'state' }
    const agent = { id: 'a', session: { id: 's', deriveMessages: () => [...publicPrefix,
      { role: 'assistant', source: { replay: { data: 'PRIVATE_REPLAY' } }, content: [
        { type: 'reasoning', text: 'PRIVATE_REASONING' },
        { type: 'tool-call', id: 'call', name: 'run_code', arguments: JSON.stringify(args) },
      ] }] } }
    const sentinel = Symbol('unchanged')
    assert.equal(handlers.get('llm/stream')({ sessionId: 's', messages: publicPrefix }, () => sentinel), sentinel)
    assert.equal(await handlers.get('tools/execute')({ agent, callId: 'call', name: 'run_code', arguments: args }, () => sentinel), sentinel)
    const png = Buffer.alloc(24)
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).copy(png)
    png.writeUInt32BE(2, 16)
    png.writeUInt32BE(2, 20)
    const input = { policy: '', previousSteps: [], monitoredSpec: { description: '' },
      step: { stepIndex: 1, toolName: 'set_gripper', actionKind: 'robot_action', owner: 'robot',
        args: { gripper: -1, steps: 80 }, resultText: 'PUBLIC_RESULT_NOT_PERSISTED', isError: false,
        observation: { state: { step: 1 }, program: 1, sequence: 1,
          images: [{ name: 'wrist', mimeType: 'image/png', data: png.toString('base64') }] } } }
    await handlers.get('system1/context-source')({ inferenceId: 'i', runId: 'r', purpose: 'system1-monitor',
      agent, input, history: [], config: {}, signal: new AbortController().signal })
    const text = readFileSync(join(directory, 'context-proof.jsonl'), 'utf8')
    const source = JSON.parse(text.trim())
    assert.equal(source.event, 'source')
    assert.equal(source.baseline_match, true)
    assert.equal(source.history_verified, true)
    assert.equal(source.pending_calls[0].execution_match, true)
    assert.equal(source.current.item.images.length, 1)
    assert.equal(source.expected_input_sha256.length, 64)
    assert.equal(text.includes('NOT_PERSISTED'), false)
    assert.equal(text.includes('PRIVATE_'), false)
    assert.equal(text.includes(png.toString('base64')), false)
  } finally {
    if (oldTrace === undefined) delete process.env.PYRUALEAN_BENCH_TRACE
    else process.env.PYRUALEAN_BENCH_TRACE = oldTrace
    if (oldEpisode === undefined) delete process.env.PYRUALEAN_MODEL_EPISODE
    else process.env.PYRUALEAN_MODEL_EPISODE = oldEpisode
    rmSync(directory, { recursive: true, force: true })
  }
})
