import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { buildAdmissionPrompt, buildSystem1Prompt } from '../../packages/dsh-ptc-system1/lib/evaluator.js'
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
    const png = Buffer.alloc(24)
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).copy(png)
    png.writeUInt32BE(2, 16)
    png.writeUInt32BE(2, 20)
    const input = { policy: '', previousSteps: [], monitoredSpec: { description: '' },
      step: { stepIndex: 1, toolName: 'set_gripper', actionKind: 'robot_action', owner: 'robot',
        args: { gripper: -1, steps: 80 }, resultText: 'PUBLIC_RESULT_NOT_PERSISTED', isError: false,
        observation: { state: { step: 1 }, program: 1, sequence: 1,
          images: [{ name: 'wrist', mimeType: 'image/png', data: png.toString('base64') }] } } }
    assert.equal(await handlers.get('tools/execute')({ agent, callId: 'call', name: 'run_code', arguments: args }, async () => {
      await handlers.get('system1/context-source')({ inferenceId: 'i', runId: 'r', purpose: 'system1-monitor',
        agent, input, history: [], config: {}, signal: new AbortController().signal })
      return sentinel
    }), sentinel)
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
    // The finished predecessor still corroborates an ordinary admission prefix,
    // but may not later certify a monitor's currently executing root.
    await handlers.get('system1/context-source')({ inferenceId: 'admission', runId: 'author', purpose: 'system1-admission',
      agent, input: { policy: '', candidateCode: args.code, assumedContextSummary: '', previousRunSummary: { steps: [] },
        actualPostState: input.step.observation }, history: [], config: {}, signal: new AbortController().signal })
    const admission = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim().split('\n').at(-1))
    assert.equal(admission.pending_calls[0].execution_match, true)
    assert.equal(admission.executor_program, undefined)
    await handlers.get('system1/context-source')({ inferenceId: 'stale', runId: 'r', purpose: 'system1-monitor',
      agent, input, history: [], config: {}, signal: new AbortController().signal })
    const stale = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim().split('\n').at(-1))
    assert.equal(stale.pending_calls[0].execution_match, null)
    assert.equal(stale.executor_program, undefined)
  } finally {
    if (oldTrace === undefined) delete process.env.PYRUALEAN_BENCH_TRACE
    else process.env.PYRUALEAN_BENCH_TRACE = oldTrace
    if (oldEpisode === undefined) delete process.env.PYRUALEAN_MODEL_EPISODE
    else process.env.PYRUALEAN_MODEL_EPISODE = oldEpisode
    rmSync(directory, { recursive: true, force: true })
  }
})

async function withAdmittedObserver(run, argumentsJson) {
  const directory = mkdtempSync(join(tmpdir(), 'round2-executor-context-'))
  const oldTrace = process.env.PYRUALEAN_BENCH_TRACE
  const oldEpisode = process.env.PYRUALEAN_MODEL_EPISODE
  process.env.PYRUALEAN_BENCH_TRACE = join(directory, 'trace.jsonl')
  process.env.PYRUALEAN_MODEL_EPISODE = 'executor-context'
  try {
    const handlers = new Map()
    apply({ attachments, on: (name, handler) => handlers.set(name, handler) })
    const prefix = [
      { role: 'system', content: [{ type: 'text', text: 'PUBLIC_SYSTEM_NOT_PERSISTED' }] },
      { role: 'user', content: [{ type: 'text', text: 'PUBLIC_TASK_NOT_PERSISTED' }] },
    ]
    const agent = { id: 'active-agent', session: { id: 'active-session', deriveMessages: () => prefix } }
    const args = { code: 'EXACT_CODE_NOT_PERSISTED', description: 'EXACT_DESCRIPTION_NOT_PERSISTED' }
    const argumentsString = argumentsJson ?? JSON.stringify(args)
    const exec = { agent, callId: 'admitted-without-special-id-prefix', name: 'run_code', arguments: JSON.parse(argumentsString) }
    const program = { origin: 'system1-admission', callId: exec.callId, name: exec.name, arguments: argumentsString }
    const png = Buffer.alloc(24)
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).copy(png)
    png.writeUInt32BE(2, 16)
    png.writeUInt32BE(2, 20)
    const input = { policy: '', previousSteps: [], monitoredSpec: { description: '' }, executorProgram: program,
      step: { stepIndex: 1, toolName: 'set_gripper', actionKind: 'robot_action', owner: 'robot',
        args: { gripper: -1, steps: 80 }, resultText: 'RESULT_NOT_PERSISTED', isError: false,
        observation: { state: { step: 1 }, program: 4, sequence: 7,
          images: [{ name: 'wrist', mimeType: 'image/png', data: png.toString('base64') }] } } }
    const event = (kind, data) => handlers.get('session/event')(agent.session, { type: `plugin:dsh-ptc-system1/${kind}`, data })
    const author = { runId: 'author-run', candidate: { candidateCode: args.code, description: args.description } }
    const decision = { runId: 'author-run', verdict: { admit: true, actualJudgment: true } }
    const dispatch = { runId: 'author-run', precedingCallId: 'previous', callId: exec.callId, name: exec.name, arguments: argumentsString }
    const grant = () => {
      event('prewrite-end', author)
      event('admission', decision)
      event('execution-start', dispatch)
    }
    const observe = async () => {
      await handlers.get('system1/context-source')({ inferenceId: 'monitor', runId: 'monitor-run', purpose: 'system1-monitor',
        agent, input, history: [], config: {}, signal: new AbortController().signal })
      const text = readFileSync(join(directory, 'context-proof.jsonl'), 'utf8')
      assert.equal(text.includes('NOT_PERSISTED'), false)
      assert.equal(text.includes('PRIVATE_'), false)
      assert.equal(text.includes(png.toString('base64')), false)
      return JSON.parse(text.trim().split('\n').at(-1))
    }
    const execute = (next, value = exec) => handlers.get('tools/execute')(value, next)
    handlers.get('llm/stream')({ sessionId: agent.session.id, messages: prefix }, () => {})
    await run({ handlers, prefix, agent, args, exec, program, png, input, event, author, decision, dispatch, grant, observe, execute })
  } finally {
    if (oldTrace === undefined) delete process.env.PYRUALEAN_BENCH_TRACE
    else process.env.PYRUALEAN_BENCH_TRACE = oldTrace
    if (oldEpisode === undefined) delete process.env.PYRUALEAN_MODEL_EPISODE
    else process.env.PYRUALEAN_MODEL_EPISODE = oldEpisode
    rmSync(directory, { recursive: true, force: true })
  }
}

function expectedCurrentWire(fixture, executorProgram) {
  const step = fixture.input.step
  const text = [
    'You are the asynchronous System 1 execution monitor.',
    'Inspect step #1 (set_gripper) executed inside a running PTC program.',
    'Decide whether execution is proceeding safely and consistently with the task goal, or whether the program must STOP immediately for replanning.',
    'Return ONLY JSON matching {stop: boolean, reason: string}. Do NOT call hardware or modify files. Compare prior-step and current-step physical state transitions, camera views, and the current program intent. Stop immediately for positive evidence of a physical failure—including grasp or object loss ONLY when the current program intended to grasp, hold, lift, carry, or pull a grasped object (or had previously established a grasp) and lost it (fingers collapsing shut from a prior held opening, the target object visibly absent from between the fingers or left behind during an intended lift or carry, or state/progress fields regressing from near/held to far)—as well as an unrecovered action/runtime error, collision/jam, severe deviation from the current code intent, or safety violation. Do NOT stop when no object was supposed to be held by this action—including intentional pushing, sliding, nudging, or pusher positioning with closed fingers, base movement (move_base), retracting or reorienting an already-empty gripper, normal open-gripper approach/positioning, intentional release, or unchanged far flags for an ungrasped task object—nor when an object remains visibly clamped with non-zero opening and intact proximity, for bounded-step motion that stops at max_steps while still moving safely toward its target with any held object intact, for incomplete information, or for not yet reaching the final task goal. vla_desync is not a fault when VLA is disabled or inapplicable. Explicit capture corruption is a capture fault, not task incompleteness.',
    'PREVIOUS MONITORED STEPS:\n[]',
    'CURRENT STEP EVIDENCE:\n' + JSON.stringify({ step: 1, tool: 'set_gripper', kind: 'robot_action', owner: 'robot',
      args: step.args, isError: false, result: step.resultText, observationState: step.observation.state,
      program: 4, sequence: 7, executorProgram }),
    'Attached camera views (in order): wrist',
  ].join('\n\n')
  return { role: 'user', content: [{ type: 'input_text', text },
    { type: 'input_image', mimeType: 'image/png', sha256: sha256(fixture.png) }] }
}

for (const form of ['dict', 'verbatim-string']) test(`active admitted ${form} arguments independently reproduce the exact current wire`, async () => {
  await withAdmittedObserver(async fixture => {
    if (form === 'verbatim-string') fixture.exec.arguments = fixture.program.arguments
    fixture.grant()
    await fixture.execute(async () => {
      const source = await fixture.observe()
      const { proof, wire } = await sourceWire(fixture.prefix, attachments)
      const expected = expectedCurrentWire(fixture, fixture.program)
      assert.deepEqual(source.prefix, proof)
      assert.equal(source.baseline_match, true)
      assert.deepEqual(source.pending_calls, [])
      assert.deepEqual(source.current.item, fingerprint([expected]).items[0])
      assert.equal(source.expected_input_sha256, fingerprint([...wire, expected]).input_sha256)
      assert.equal(source.executor_program.call_id, fixture.exec.callId)
      assert.equal(source.executor_program.run_id, fixture.dispatch.runId)
      assert.equal(source.executor_program.arguments_sha256, sha256(fixture.program.arguments))
      assert.equal(source.executor_program.arguments_json_sha256, sha256(canonical(fixture.args)))
      assert.equal(source.executor_program.code_sha256, sha256(fixture.args.code))
      assert.equal(source.executor_program.active_root_count, 1)
      // Product-provided snapshots, including absence, cannot certify or change expected bytes.
      for (const supplied of [undefined, { ...fixture.program, callId: 'wrong', arguments: '{"code":"PRIVATE_SNAPSHOT"}' }]) {
        fixture.input.executorProgram = supplied
        const independent = await fixture.observe()
        assert.deepEqual(independent.executor_program, source.executor_program)
        assert.equal(independent.expected_input_sha256, source.expected_input_sha256)
        const alteredWire = fingerprint([...wire, expectedCurrentWire(fixture, supplied)])
        assert.notEqual(alteredWire.input_sha256, independent.expected_input_sha256)
      }
    })
    const stale = await fixture.observe()
    assert.equal(stale.executor_program, undefined)
    assert.deepEqual(stale.current.item, fingerprint([expectedCurrentWire(fixture, undefined)]).items[0])
  }, form === 'verbatim-string' ? '{ "code": "EXACT_CODE_NOT_PERSISTED", "description": "EXACT_DESCRIPTION_NOT_PERSISTED" }' : undefined)
})

for (const change of ['unattested', 'wrong-id', 'wrong-name', 'changed-args', 'changed-candidate', 'changed-description', 'missing-candidate',
  'fallback', 'rejected', 'duplicate-author', 'duplicate-admission', 'duplicate-dispatch', 'ended', 'nested', 'ambiguous-root', 'duplicate-root', 'late-grant', 'ambiguous-grant']) {
  test(`observer refuses executor program proof for ${change}`, async () => {
    await withAdmittedObserver(async fixture => {
      if (change === 'changed-candidate') fixture.author.candidate.candidateCode = 'DIFFERENT_CODE_NOT_PERSISTED'
      if (change === 'changed-description') fixture.author.candidate.description = 'DIFFERENT_DESCRIPTION_NOT_PERSISTED'
      if (change === 'missing-candidate') delete fixture.author.candidate
      if (change === 'fallback') fixture.decision.verdict.actualJudgment = false
      if (change === 'rejected') fixture.decision.verdict.admit = false
      if (!['unattested', 'late-grant'].includes(change)) fixture.grant()
      if (change === 'duplicate-author') fixture.event('prewrite-end', fixture.author)
      if (change === 'duplicate-admission') fixture.event('admission', fixture.decision)
      if (change === 'duplicate-dispatch') fixture.event('execution-start', fixture.dispatch)
      if (change === 'ended') fixture.event('execution-end', { runId: fixture.dispatch.runId })
      if (change === 'wrong-id') fixture.exec.callId = 'not-the-admitted-call'
      if (change === 'wrong-name') fixture.exec.name = 'not_run_code'
      if (change === 'changed-args') fixture.exec.arguments.description = 'CHANGED_NOT_PERSISTED'
      if (change === 'nested') fixture.exec.parent = {}
      const inspect = async () => {
        const source = await fixture.observe()
        assert.equal(source.executor_program, undefined)
        assert.deepEqual(source.current.item, fingerprint([expectedCurrentWire(fixture, undefined)]).items[0])
      }
      await fixture.execute(async () => {
        if (change === 'late-grant') fixture.grant()
        if (change === 'ambiguous-grant') {
          fixture.event('prewrite-end', { ...fixture.author, runId: 'another-author' })
          fixture.event('admission', { ...fixture.decision, runId: 'another-author' })
          fixture.event('execution-start', { ...fixture.dispatch, runId: 'another-author' })
        }
        if (['ambiguous-root', 'duplicate-root'].includes(change)) {
          await fixture.execute(inspect, { ...fixture.exec, callId: change === 'duplicate-root' ? fixture.exec.callId : 'second-active-root' })
        } else await inspect()
      })
    })
  })
}

test('observer clears raw executor scope on failure and agent disposal', async () => {
  await withAdmittedObserver(async fixture => {
    fixture.grant()
    await assert.rejects(fixture.execute(async () => { throw new Error('ExecutorFailure') }), /ExecutorFailure/)
    assert.equal((await fixture.observe()).executor_program, undefined)
    await fixture.execute(async () => {
      fixture.handlers.get('agent/disposed')({ agent: fixture.agent })
      assert.equal((await fixture.observe()).executor_program, undefined)
    })
  })
})

test('one observed dispatch cannot attest a second executor lifetime', async () => {
  await withAdmittedObserver(async fixture => {
    fixture.grant()
    await fixture.execute(async () => assert.ok((await fixture.observe()).executor_program))
    await fixture.execute(async () => assert.equal((await fixture.observe()).executor_program, undefined))
  })
})

test('an active malformed root still makes current execution ambiguous', async () => {
  await withAdmittedObserver(async fixture => {
    fixture.grant()
    await fixture.execute(async () => {
      await fixture.execute(async () => {
        assert.equal((await fixture.observe()).executor_program, undefined)
      }, { ...fixture.exec, callId: 'malformed-concurrent-root', arguments: 'not json' })
      assert.ok((await fixture.observe()).executor_program)
    })
  })
})

test('an admitted-looking id and product snapshot do not establish dispatch authority', async () => {
  await withAdmittedObserver(async fixture => {
    fixture.exec.callId = 's1-admission-claimed-without-attestation'
    fixture.input.executorProgram = { ...fixture.program, callId: fixture.exec.callId }
    await fixture.execute(async () => assert.equal((await fixture.observe()).executor_program, undefined))
  })
})

test('disposal removes a live attested executor program', async () => {
  await withAdmittedObserver(async fixture => {
    fixture.grant()
    await fixture.execute(async () => {
      assert.ok((await fixture.observe()).executor_program)
      fixture.handlers.get('agent/disposed')({ agent: fixture.agent })
      assert.equal((await fixture.observe()).executor_program, undefined)
    })
  })
})

test('sourceWire and observer respect prefixMaxImages while verifying unwindowed main baseline', async () => {
  const reads = []
  const trackedAttachments = {
    readImage: async item => {
      reads.push(item.attachmentId)
      return { ref: item, data: Buffer.from(`bytes:${item.attachmentId}`) }
    },
  }
  const refs = [1, 2, 3].map(n => ({ attachmentId: `sha256:img-${n}`, mediaType: 'image/png', width: 2, height: 2, bytes: 12, name: `cam-${n}` }))
  const messages = [
    { role: 'system', content: [{ type: 'text', text: 'sys' }] },
    { role: 'user', content: [{ type: 'image', attachment: refs[0] }, { type: 'image', attachment: refs[1] }] },
    { role: 'user', content: [{ type: 'image', attachment: refs[2] }] },
  ]
  const windowed = await sourceWire(messages, trackedAttachments, undefined, 1)
  assert.equal(windowed.images, 1)
  assert.deepEqual(reads, ['sha256:img-3'])
  assert.equal(windowed.proof.items[1].images.length, 0)
  assert.equal(windowed.proof.items[2].images.length, 1)
  assert.match(windowed.wire[1].content[0].text, /image omitted to fit request image limits.*"cam-1"/)
  assert.match(windowed.wire[1].content[1].text, /image omitted to fit request image limits.*"cam-2"/)

  const directory = mkdtempSync(join(tmpdir(), 'round2-prefix-window-'))
  const oldTrace = process.env.PYRUALEAN_BENCH_TRACE
  const oldEpisode = process.env.PYRUALEAN_MODEL_EPISODE
  process.env.PYRUALEAN_BENCH_TRACE = join(directory, 'trace.jsonl')
  process.env.PYRUALEAN_MODEL_EPISODE = 'unit-prefix-window'
  try {
    const handlers = new Map()
    apply({ attachments: trackedAttachments, on: (name, handler) => handlers.set(name, handler) })
    const agent = { id: 'a-win', session: { id: 's-win', deriveMessages: () => messages } }
    handlers.get('llm/stream')({ sessionId: 's-win', messages }, () => {})
    const png = Buffer.alloc(24)
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).copy(png)
    png.writeUInt32BE(2, 16)
    png.writeUInt32BE(2, 20)
    const input = { policy: '', previousSteps: [], monitoredSpec: { description: '' },
      step: { stepIndex: 1, toolName: 'set_gripper', actionKind: 'robot_action', owner: 'robot',
        args: { gripper: -1 }, resultText: 'ok', isError: false,
        observation: { state: { step: 1 }, program: 1, sequence: 1,
          images: [{ name: 'wrist', mimeType: 'image/png', data: png.toString('base64') }] } } }
    await handlers.get('system1/context-source')({ inferenceId: 'i-win', runId: 'r-win', purpose: 'system1-monitor',
      agent, input, history: [], config: { prefixMaxImages: 1 }, signal: new AbortController().signal })
    const record = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim())
    assert.equal(record.baseline_match, true)
    assert.deepEqual(record.prefix, windowed.proof)

    const richInput = {
      ...input,
      previousSteps: [{
        stepIndex: 0, toolName: 'move_delta', actionKind: 'robot_action',
        args: { dx: 0.02 }, isError: false, resultText: '{"reached":true}',
        observation: { state: { gripper_opening: 0.08, on_table: true } },
      }],
    }
    await handlers.get('system1/context-source')({ inferenceId: 'i-mon-rich', runId: 'r-mon-rich', purpose: 'system1-monitor',
      agent, input: richInput, history: [], config: { prefixMaxImages: 1 }, signal: new AbortController().signal })
    const monRich = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim().split('\n').at(-1))
    const expectedMon = { role: 'user', content: [{ type: 'input_text', text: buildSystem1Prompt(richInput) },
      { type: 'input_image', mimeType: 'image/png', sha256: sha256(png) }] }
    assert.deepEqual(monRich.current.item, fingerprint([expectedMon]).items[0])

    const admitInput = {
      policy: '', candidateCode: 'await tools.set_gripper({ gripper: -1 })', assumedContextSummary: '',
      previousRunSummary: { stoppedEarly: true, actualJudgment: false, steps: [{ stepIndex: 0, toolName: 'state', observation: { images: [{ name: 'cam', mimeType: 'image/png', data: '' }] } }] },
      actualPostState: input.step.observation,
    }
    await handlers.get('system1/context-source')({ inferenceId: 'i-adm-rich', runId: 'r-adm-rich', purpose: 'system1-admission',
      agent, input: admitInput, history: [], config: { prefixMaxImages: 1 }, signal: new AbortController().signal })
    const admRich = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim().split('\n').at(-1))
    const expectedAdm = { role: 'user', content: [{ type: 'input_text', text: buildAdmissionPrompt(admitInput) },
      { type: 'input_image', mimeType: 'image/png', sha256: sha256(png) }] }
    assert.deepEqual(admRich.current.item, fingerprint([expectedAdm]).items[0])
  } finally {
    if (oldTrace === undefined) delete process.env.PYRUALEAN_BENCH_TRACE
    else process.env.PYRUALEAN_BENCH_TRACE = oldTrace
    if (oldEpisode === undefined) delete process.env.PYRUALEAN_MODEL_EPISODE
    else process.env.PYRUALEAN_MODEL_EPISODE = oldEpisode
    rmSync(directory, { recursive: true, force: true })
  }
})

test('execution_match normalizes stripped top-level null optional tool fields while rejecting non-null differences', async () => {
  const directory = mkdtempSync(join(tmpdir(), 'round2-null-args-test-'))
  const oldTrace = process.env.PYRUALEAN_BENCH_TRACE
  const oldEpisode = process.env.PYRUALEAN_MODEL_EPISODE
  process.env.PYRUALEAN_BENCH_TRACE = join(directory, 'trace.jsonl')
  process.env.PYRUALEAN_MODEL_EPISODE = 'unit-null-args'
  try {
    const handlers = new Map()
    const ctx = { attachments, on: (name, handler) => handlers.set(name, handler) }
    apply(ctx)
    const modelRawArgs = JSON.stringify({
      code: 'await tools.state({});',
      description: 'check',
      timeoutMs: null,
      sandbox_permissions: null,
      justification: null,
    })
    const runtimeArgs = { code: 'await tools.state({});', description: 'check' }
    const agent = {
      id: 'a-null',
      session: {
        id: 's-null',
        deriveMessages: () => [
          { role: 'user', content: [{ type: 'text', text: 'task' }] },
          { role: 'assistant', content: [{ type: 'tool-call', id: 'call_1|fc_1', name: 'run_code', arguments: modelRawArgs }] },
        ],
      },
    }
    const input = {
      policy: '', previousSteps: [], monitoredSpec: { description: '' },
      step: { stepIndex: 1, toolName: 'move_to', actionKind: 'robot_action', owner: 'robot',
        args: { xyz: [0, 0, 1] }, resultText: 'ok', isError: false, observation: { state: { step: 1 }, program: 1, sequence: 1, images: [] } },
    }
    await handlers.get('tools/execute')({ agent, callId: 'call_1|fc_1', name: 'run_code', arguments: runtimeArgs }, async () => {
      await handlers.get('system1/context-source')({ inferenceId: 'i-1', runId: 'r-1', purpose: 'system1-monitor',
        agent, input, history: [], config: {}, signal: new AbortController().signal })
    })
    const matched = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim())
    assert.equal(matched.pending_calls[0].execution_match, true)
    assert.equal(matched.pending_calls[0].arguments_sha256, sha256(modelRawArgs))
    assert.equal(matched.pending_calls[0].arguments_json_sha256, sha256(canonical(runtimeArgs)))

    // Non-null difference must still fail execution_match.
    await handlers.get('tools/execute')({ agent, callId: 'call_1|fc_1', name: 'run_code', arguments: { ...runtimeArgs, timeoutMs: 5000 } }, async () => {
      await handlers.get('system1/context-source')({ inferenceId: 'i-2', runId: 'r-1', purpose: 'system1-monitor',
        agent, input, history: [], config: {}, signal: new AbortController().signal })
    })
    const mismatched = JSON.parse(readFileSync(join(directory, 'context-proof.jsonl'), 'utf8').trim().split('\n').at(-1))
    assert.equal(mismatched.pending_calls[0].execution_match, false)
  } finally {
    if (oldTrace === undefined) delete process.env.PYRUALEAN_BENCH_TRACE
    else process.env.PYRUALEAN_BENCH_TRACE = oldTrace
    if (oldEpisode === undefined) delete process.env.PYRUALEAN_MODEL_EPISODE
    else process.env.PYRUALEAN_MODEL_EPISODE = oldEpisode
    rmSync(directory, { recursive: true, force: true })
  }
})
