import assert from 'node:assert/strict'
import { createHash, randomUUID } from 'node:crypto'
import { once } from 'node:events'
import { createServer } from 'node:net'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { test } from 'node:test'
import { attachOptionalExtensions } from '../lib/extensions.js'
import { installExecutionHooks } from '../lib/index.js'
import { robotTool } from '../lib/interface.js'
import { EpisodeGate } from '../lib/protocol.js'
import { createPtcSystem1Service } from '../../dsh-ptc-system1/lib/index.js'
import { png, jpeg, ready, response } from './fixtures.mjs'

// The sibling plugin must receive Sessions from its own resolved SDK module instance.
const { Session, SessionId } = await import(pathToFileURL(createRequire(new URL('../../dsh-ptc-system1/package.json', import.meta.url)).resolve('@deepseek-ai/dsh-session')).href)

const moveTool = { name: 'move_to', kind: 'method', description: 'Move arm', input_schema: { type: 'object', properties: {} }, positional: [], signature: 'move_to()' }
const readTool = { name: 'state', kind: 'method', description: 'State', input_schema: { type: 'object', properties: {} }, positional: [], signature: 'state()' }

function pipelineScope() {
  const events = new Map()
  const services = new Map()
  const ref = image => {
    const data = typeof image.data === 'string' ? Buffer.from(image.data, 'base64') : image.data
    return { attachmentId: createHash('sha256').update(data).digest('hex'), name: image.name,
      mediaType: image.mediaType, bytes: data.length, width: 1, height: 1 }
  }
  const scope = {
    get: name => services.get(name),
    attachments: {
      async saveImages(images) { return images.map(ref) },
      async admitPromptContent(parts) { return parts.map(part => part.type === 'image' ? { type: 'image', attachment: ref(part) } : part) },
    },
    on(event, handler) {
      const handlers = events.get(event) ?? []
      handlers.push(handler); events.set(event, handlers)
      return () => { const index = handlers.indexOf(handler); if (index !== -1) handlers.splice(index, 1) }
    },
    runExecute(exec, body) {
      const handlers = events.get('tools/execute') ?? []
      let index = 0
      const next = () => index < handlers.length ? handlers[index++](exec, next) : body(exec)
      return next()
    },
    runPost(exec, result) {
      const handlers = events.get('tools/post-execute') ?? []
      let index = 0
      const next = async () => index < handlers.length ? handlers[index++](exec, result, next) : { kind: 'accept', content: result.content }
      return next()
    },
  }
  return { scope, services }
}

async function snapshotHost(t, iface, faults = {}) {
  const descriptor = ready()
  descriptor.host_control_socket = `@pyrualean-integration-${randomUUID()}`
  if (iface !== 'mcp') descriptor.surface_manifest.interface = { name: iface, data_mode: 'json', tools: [moveTool, readTool] }
  const requests = [], actions = [], lifecycle = [], sockets = new Set()
  let enabled = false, program = 0, snapshotProgram = 0, sequence = 0, drained = false
  const images = ['front', 'wrist'].map(name => ({ name, mimeType: faults.snapshotMimeType ?? 'image/png', data: faults.snapshotData ?? png }))
  const server = createServer(socket => {
    sockets.add(socket); socket.on('close', () => sockets.delete(socket)); socket.on('error', () => {})
    socket.setEncoding('utf8')
    let data = ''
    socket.on('data', chunk => {
      data += chunk
      if (!data.includes('\n')) return
      const request = JSON.parse(data.slice(0, data.indexOf('\n')))
      requests.push(request)
      assert.equal(request.token, 'host-secret')
      assert.equal(request.operation, 'observe_snapshot')
      enabled = true
      if (faults.timeout && sequence) return
      const vision = request.options.mode !== 'text'
      socket.end(JSON.stringify({
        ok: true, episode_id: descriptor.episode_id, terminal: false, program: snapshotProgram, sequence,
        available_cameras: vision ? ['front', 'wrist'] : [], configured_cameras: vision ? ['front', 'wrist'] : [],
        ...(faults.missingFinalState && drained ? { images: [], note: 'Final state unavailable' }
          : sequence ? { state: faults.nullState ? null : { step: sequence, z: 0.02 }, images: faults.missing || !vision ? [] : images,
            ...(faults.missing ? { note: 'wrist camera unavailable' } : {}),
          } : { images: [], note: 'Waiting for first action snapshot' }),
      }) + '\n')
    })
  })
  server.listen(`\0${descriptor.host_control_socket.slice(1)}`)
  await once(server, 'listening')
  t.after(async () => {
    for (const socket of sockets) socket.destroy()
    await new Promise(resolve => server.close(resolve))
  })
  return {
    descriptor, requests, actions, lifecycle, images,
    isDrained: () => drained,
    async control(operation) {
      lifecycle.push(operation)
      if (operation === 'program_begin') {
        program++
        return { ok: true, episode_id: descriptor.episode_id, program, executions_used: 0, budget_exhausted: false }
      }
      assert.equal(operation, 'program_end')
      // This promise represents the host's existing accepted-action serial barrier.
      await new Promise(resolve => setTimeout(resolve, 5))
      drained = true
      return { ok: true, episode_id: descriptor.episode_id, program, executions_used: actions.length ? 1 : 0,
        counted: actions.length > 0, images: [{ name: 'front', mimeType: 'image/png', data: png }], image_errors: [] }
    },
    action() {
      assert.equal(enabled, true, 'snapshot cache must be negotiated before the first stateful action')
      sequence++
      snapshotProgram = program
      actions.push(sequence)
      return { value: { moved: true }, system1_snapshot: { program, sequence },
        episode: { id: descriptor.episode_id, terminal: false, reason: null } }
    },
  }
}

for (const iface of ['mcp', 'registered', 'injected']) {
  for (const order of ['monitor-first', 'episode-first']) {
    test(`vision capture and early-stop feedback survive ${iface}/${order}`, { timeout: 3000 }, async t => {
      const host = await snapshotHost(t, iface)
      const { scope, services } = pipelineScope()
      const gate = new EpisodeGate(host.descriptor)
      const service = createPtcSystem1Service(scope, { observation: { format: 'image/png', captureTimeoutMs: 250 } })
      services.set('ptcSystem1', service)
      const failures = [], captured = []
      service.setEvaluator({
        name: 'integration-judge',
        async evaluate(input) {
          captured.push(input)
          // Stop while the runtime is idle, not when it attempts a subsequent action.
          await new Promise(resolve => setTimeout(resolve, 10))
          return { stop: true, replan: true, actualJudgment: true, reason: 'Target slipped in wrist image' }
        },
      })
      const episode = () => installExecutionHooks(scope, gate, host.control, () => {}, reason => failures.push(reason))
      let detach
      if (order === 'monitor-first') { detach = service.attachScope(scope); episode() }
      else { episode(); detach = service.attachScope(scope) }
      const disconnect = attachOptionalExtensions(scope, scope, host.descriptor,
        iface === 'injected' ? 'inj-ts' : iface === 'registered' ? 'reg-ts' : 'per-call', iface, { hostControlToken: 'host-secret' })
      t.after(() => { disconnect(); detach() })
      const agent = { id: `${iface}-${order}` }
      const root = { name: 'run_code', token: Symbol('root'), agent, signal: new AbortController().signal, arguments: { code: 'move_to(); wait()' } }
      const result = await scope.runExecute(root, async exec => {
        const child = { name: iface === 'mcp' ? 'mcp__pyrualean__robot_call' : 'move_to', token: Symbol('move'),
          parent: root.token, agent, signal: exec.signal, arguments: iface === 'mcp' ? { method: 'move_to' } : {} }
        let toolResult
        if (iface === 'mcp') {
          const payload = host.action()
          toolResult = response(payload)
        } else {
          const wire = { async call(name, args) {
            assert.equal(name, 'robot_call'); assert.equal(args.method, 'move_to')
            return { structuredContent: host.action() }
          } }
          const definition = robotTool(moveTool, gate, wire)
          const value = await definition.execute({}, child)
          assert.deepEqual(value, { moved: true }, 'private snapshot metadata must not leak into the program value')
          toolResult = { value, content: [{ type: 'text', text: JSON.stringify(value) }], isError: false }
        }
        const nested = await scope.runPost(child, toolResult)
        assert.equal(nested.kind, 'accept')
        assert.equal(nested.content.some(block => block.type === 'image'), false)
        // An unmarked response from a registered method must never fabricate another monitored step.
        const inspection = { ...child, token: Symbol('read'), name: iface === 'mcp' ? child.name : 'state', arguments: iface === 'mcp' ? { method: 'state' } : {} }
        await scope.runPost(inspection, { value: {}, content: [{ type: 'text', text: '{}' }] })
        if (!exec.signal.aborted) await new Promise(resolve => exec.signal.addEventListener('abort', resolve, { once: true }))
        assert.match(exec.signal.reason.message, /Target slipped/)
        return { content: [{ type: 'text', text: 'Runtime interrupted' }], isError: true, error: { message: 'System 1 stopped runtime' }, value: { logs: ['action completed'] } }
      })
      assert.equal(host.isDrained(), true, 'root completion must await program_end quiescence')
      const decision = await scope.runPost(root, result)
      assert.deepEqual(failures, [])
      assert.deepEqual(host.actions, [1])
      assert.deepEqual(host.lifecycle, ['program_begin', 'program_end'])
      assert.equal(gate.executions, 1)
      assert.equal(captured.length, 1)
      assert.deepEqual(captured[0].step.observation.state, { step: 1, z: 0.02 })
      assert.deepEqual(captured[0].step.observation.images.map(image => image.name), ['front', 'wrist'])
      assert.deepEqual(host.requests.filter(request => request.sequence !== undefined).map(request => [request.program, request.sequence]), [[1, 1]])
      const text = decision.content.filter(block => block.type === 'text').map(block => block.text)
      assert.equal(text.filter(block => block.startsWith('[System 1 Monitor]')).length, 1)
      assert.ok(text.some(block => JSON.parse(block.startsWith('{') ? block : '{}').cell === 1))
      assert.equal(decision.content.filter(block => block.type === 'image').length, 2, 'program-end and stopped-step front image deduplicates; wrist remains')
      const final = await service.capturePostObservation(new AbortController().signal)
      assert.deepEqual(final.state, { step: 1, z: 0.02 })
      assert.equal(host.requests.at(-1).sequence, undefined, 'admission requests the final snapshot, not an old action tuple')
    })
  }
}

for (const failClosed of [true, false]) {
  test(`capture failure remains explicit (failClosed=${failClosed})`, async t => {
    const host = await snapshotHost(t, 'mcp', { missing: true })
    const { scope, services } = pipelineScope()
    const service = createPtcSystem1Service(scope, { failClosed, observation: { format: 'image/png' } })
    services.set('ptcSystem1', service)
    let evaluations = 0
    service.setEvaluator({ name: 'diagnostic-judge', async evaluate(input) {
      evaluations++
      assert.match(input.step.observation.captureError, /camera unavailable/)
      assert.deepEqual(input.step.observation.images, [])
      return { stop: false, replan: false, reason: 'Continue without vision by configured policy', actualJudgment: true }
    } })
    const detach = service.attachScope(scope)
    const disconnect = attachOptionalExtensions(scope, scope, host.descriptor, 'per-call', 'mcp', { hostControlToken: 'host-secret' })
    t.after(() => { detach(); disconnect() })
    const root = { name: 'run_code', token: Symbol('run'), agent: { id: `diagnostic-${failClosed}` }, signal: new AbortController().signal, arguments: {} }
    const result = await scope.runExecute(root, async exec => {
      const child = { name: 'mcp__pyrualean__robot_call', token: Symbol('action'), parent: root.token,
        agent: root.agent, signal: exec.signal, arguments: { method: 'move_to' } }
      await scope.runPost(child, response(host.action()))
      return { content: [{ type: 'text', text: 'done' }], isError: false }
    })
    const decision = await scope.runPost(root, result)
    const summary = service.lastRunSummary(root.agent.id)
    assert.equal(summary.stoppedEarly, failClosed)
    assert.equal(evaluations, failClosed ? 0 : 1)
    assert.equal(summary.actualJudgment, false)
    assert.match(decision.content.filter(block => block.type === 'text').map(block => block.text).join('\n'), /diagnostic: Observation capture failed.*camera unavailable/)
    assert.equal(decision.content.some(block => block.type === 'image'), false)
  })
}

test('explicit text ablation negotiates no cameras and accepts state-only evidence', async t => {
  const host = await snapshotHost(t, 'mcp')
  const { scope, services } = pipelineScope()
  const service = createPtcSystem1Service(scope, { observation: { mode: 'text' } })
  services.set('ptcSystem1', service)
  let evaluations = 0
  service.setEvaluator({ name: 'text-only-judge', async evaluate(input) {
    evaluations++
    assert.deepEqual(input.step.observation.state, { step: 1, z: 0.02 })
    assert.deepEqual(input.step.observation.images, [])
    assert.equal(input.step.observation.captureError, undefined)
    return { stop: false, replan: false, reason: 'State is safe', actualJudgment: true }
  } })
  installExecutionHooks(scope, new EpisodeGate(host.descriptor), host.control, () => {}, reason => assert.fail(reason))
  const detach = service.attachScope(scope)
  const disconnect = attachOptionalExtensions(scope, scope, host.descriptor, 'per-call', 'mcp', { hostControlToken: 'host-secret' })
  t.after(() => { detach(); disconnect() })
  const root = { name: 'run_code', token: Symbol('run'), agent: { id: 'text-ablation' }, signal: new AbortController().signal, arguments: {} }
  const result = await scope.runExecute(root, async exec => {
    await scope.runPost({ name: 'mcp__pyrualean__robot_call', token: Symbol('move'), parent: root.token,
      agent: root.agent, signal: exec.signal, arguments: { method: 'move_to' } }, response(host.action()))
    return { content: [{ type: 'text', text: 'done' }] }
  })
  const decision = await scope.runPost(root, result)
  assert.equal(evaluations, 1)
  assert.deepEqual(service.lastRunSummary(root.agent.id).errors, [])
  assert.equal(decision.content.filter(block => block.type === 'image').length, 1, 'only the ordinary program-end image remains')
  assert.ok(host.requests.every(request => request.options.mode === 'text'))
  const final = await service.capturePostObservation(new AbortController().signal)
  assert.equal(final.captureError, undefined)
  assert.deepEqual(final.images, [])
})

for (const failClosed of [true, false]) {
  test(`a read-only second program cannot admit from the first program snapshot (failClosed=${failClosed})`, async t => {
    const host = await snapshotHost(t, 'mcp')
    const { scope, services } = pipelineScope()
    const gate = new EpisodeGate(host.descriptor)
    const service = createPtcSystem1Service(scope, { failClosed, observation: { format: 'image/png' }, admission: { enabled: true } })
    services.set('ptcSystem1', service)
    let admissionJudgments = 0
    service.setEvaluator({
      name: 'always-approving-judge',
      async evaluate() { return { stop: false, replan: false, reason: 'Safe', actualJudgment: true } },
      async evaluateAdmission() {
        admissionJudgments++
        return { admit: true, reason: 'Approve candidate', actualJudgment: true, evaluator: 'always-approving-judge', latencyMs: 0 }
      },
    })
    service.setPrewriter({ async prewrite() {
      return { candidateCode: 'third_action()', description: 'Next physical action', assumedContextSummary: 'Program two completed safely.' }
    } })
    installExecutionHooks(scope, gate, host.control, () => {}, reason => assert.fail(reason))
    const detach = service.attachScope(scope)
    const disconnect = attachOptionalExtensions(scope, scope, host.descriptor, 'per-call', 'mcp', { hostControlToken: 'host-secret' })
    t.after(() => { disconnect(); detach(); service.disposeAdmissions() })
    const agent = { id: `stale-final-${failClosed}`, session: Session.create(SessionId(`stale-final-${failClosed}`)) }
    const signal = new AbortController().signal
    const delegate = {
      describe() { return [] },
      async execute(input) {
        const call = input.calls[0]
        const code = JSON.parse(call.arguments).code
        const root = { name: 'run_code', token: Symbol('root'), agent, signal, arguments: { code } }
        const result = await scope.runExecute(root, async exec => {
          const child = { name: 'mcp__pyrualean__robot_call', token: Symbol('child'), parent: root.token, agent, signal: exec.signal,
            arguments: { method: code === 'first_action()' ? 'move_to' : 'state' } }
          if (code === 'first_action()') await scope.runPost(child, response(host.action()))
          else {
            assert.equal(code, 'read_only_state()', 'a stale snapshot must never dispatch the speculative third action')
            await scope.runPost(child, response({ value: { step: 1 } }))
          }
          return { isError: false, content: [{ type: 'text', text: 'done' }] }
        })
        const decision = await scope.runPost(root, result)
        return { results: [{ callId: call.id, result: { ...result, content: decision.content } }], additionalContexts: [], concluded: false }
      },
    }
    const batch = code => ({ calls: [{ type: 'tool-call', id: code, name: 'run_code', arguments: JSON.stringify({ code }) }], agent, signal, log: {} })
    await delegate.execute(batch('first_action()'))
    assert.equal((await service.capturePostObservation(signal)).program, 1)
    const result = await service.wrapExecutor(delegate, { canExecute: () => true }).execute(batch('read_only_state()'))
    assert.equal(gate.runCodeCalls, 2)
    assert.deepEqual(host.actions, [1])
    assert.equal(service.lastRunSummary(agent.id).steps.length, 0)
    assert.equal(admissionJudgments, 0, 'host identity validation must precede even an approving judge')
    const final = await service.capturePostObservation(signal)
    assert.match(final.captureError, /snapshot program 1 does not match completed program 2/)
    assert.equal(final.state, undefined)
    assert.equal(final.images, undefined)
    assert.match(result.additionalContexts.flatMap(message => message.content).filter(block => block.type === 'text').map(block => block.text).join('\n'), /snapshot program 1 does not match completed program 2/)
    assert.equal(result.additionalContexts.flatMap(message => message.content).some(block => block.type === 'image'), false)
    const verdict = agent.session.snapshotEvents().find(event => event.type === 'plugin:dsh-ptc-system1/admission').data.verdict
    assert.equal(verdict.admit, false)
    assert.equal(verdict.actualJudgment, false)
  })
}

for (const order of ['monitor-first', 'episode-first']) {
  test(`PNG-only attachment rejection preserves program-end and stop feedback (${order})`, async t => {
    const host = await snapshotHost(t, 'mcp', { snapshotMimeType: 'image/jpeg', snapshotData: jpeg })
    const { scope, services } = pipelineScope()
    const gate = new EpisodeGate(host.descriptor)
    const service = createPtcSystem1Service(scope, { failClosed: true })
    services.set('ptcSystem1', service)
    const originalAdmit = scope.attachments.admitPromptContent
    let rejectedAdmissions = 0
    scope.attachments.admitPromptContent = async parts => {
      if (parts.some(part => part.type === 'image' && part.mediaType !== 'image/png')) {
        rejectedAdmissions++
        throw new Error('Attachment store only accepts image/png')
      }
      return originalAdmit(parts)
    }
    const saveImages = scope.attachments.saveImages
    scope.attachments.saveImages = async images => {
      assert.ok(images.every(image => image.mediaType === 'image/png'))
      return saveImages(images)
    }
    service.setEvaluator({ name: 'vision-admission-boundary', async evaluate(input) {
      assert.equal(input.step.observation.images[0].mimeType, 'image/jpeg')
      await scope.attachments.admitPromptContent(input.step.observation.images.map(image => ({
        type: 'image', data: image.data, mediaType: image.mimeType, name: image.name,
      })))
      assert.fail('The PNG-only store must reject the configured JPEG monitor images')
    } })
    const failures = []
    const episode = () => installExecutionHooks(scope, gate, host.control, () => {}, reason => failures.push(reason))
    let detach
    if (order === 'monitor-first') { detach = service.attachScope(scope); episode() }
    else { episode(); detach = service.attachScope(scope) }
    const disconnect = attachOptionalExtensions(scope, scope, host.descriptor, 'per-call', 'mcp', { hostControlToken: 'host-secret' })
    t.after(() => { disconnect(); detach() })
    const agent = { id: `png-only-${order}` }
    const root = { name: 'run_code', token: Symbol('run'), agent, signal: new AbortController().signal, arguments: {} }
    const result = await scope.runExecute(root, async exec => {
      await scope.runPost({ name: 'mcp__pyrualean__robot_call', token: Symbol('move'), parent: root.token,
        agent, signal: exec.signal, arguments: { method: 'move_to' } }, response(host.action()))
      return { isError: false, value: { logs: ['action complete'] }, content: [] }
    })
    const decision = await scope.runPost(root, result)
    assert.equal(decision.kind, 'accept')
    assert.deepEqual(failures, [])
    assert.equal(rejectedAdmissions, 2, 'evaluation and final delivery each reject once without losing the accepted result')
    const texts = decision.content.filter(block => block.type === 'text').map(block => block.text)
    assert.equal(JSON.parse(texts.find(text => text.startsWith('{'))).cell, 1)
    const monitor = texts.find(text => text.startsWith('[System 1 Monitor]'))
    assert.match(monitor, /stop_reason: System 1 monitor fallback stop: Attachment store only accepts image\/png/)
    assert.match(monitor, /diagnostic: Stopped-step image delivery failed: Attachment store only accepts image\/png/)
    const images = decision.content.filter(block => block.type === 'image')
    assert.equal(images.length, 1)
    assert.equal(images[0].attachment.mediaType, 'image/png')
    const summary = service.lastRunSummary(agent.id)
    assert.equal(summary.stoppedEarly, true)
    assert.equal(summary.actualJudgment, false)
    assert.ok(summary.errors.some(error => error.startsWith('Stopped-step image delivery failed:')))
  })
}

test('a null text snapshot triggers fallback stop without running the judge', async t => {
  const host = await snapshotHost(t, 'mcp', { nullState: true })
  const { scope, services } = pipelineScope()
  const service = createPtcSystem1Service(scope, { failClosed: true, observation: { mode: 'text' } })
  services.set('ptcSystem1', service)
  let evaluations = 0
  service.setEvaluator({ name: 'forbidden-null-state-judge', async evaluate() {
    evaluations++
    assert.fail('Null state must not be evaluated as a successful text observation')
  } })
  const detach = service.attachScope(scope)
  const disconnect = attachOptionalExtensions(scope, scope, host.descriptor, 'per-call', 'mcp', { hostControlToken: 'host-secret' })
  t.after(() => { disconnect(); detach() })
  const root = { name: 'run_code', token: Symbol('root'), agent: { id: 'null-state' }, signal: new AbortController().signal, arguments: {} }
  const result = await scope.runExecute(root, async exec => {
    await scope.runPost({ name: 'mcp__pyrualean__robot_call', token: Symbol('move'), parent: root.token,
      agent: root.agent, signal: exec.signal, arguments: { method: 'move_to' } }, response(host.action()))
    assert.equal(exec.signal.aborted, true)
    return { content: [{ type: 'text', text: 'interrupted' }], isError: true }
  })
  const decision = await scope.runPost(root, result)
  const summary = service.lastRunSummary(root.agent.id)
  assert.equal(evaluations, 0)
  assert.equal(summary.stoppedEarly, true)
  assert.equal(summary.actualJudgment, false)
  assert.match(summary.steps[0].observation.captureError, /missing observation evidence/)
  assert.match(decision.content.filter(block => block.type === 'text').map(block => block.text).join('\n'), /fallback stop/)
})

test('a final snapshot with no state records a real Session denial without dispatching the candidate', async t => {
  const host = await snapshotHost(t, 'mcp', { missingFinalState: true })
  const { scope, services } = pipelineScope()
  const service = createPtcSystem1Service(scope, { failClosed: false, observation: { format: 'image/png' }, admission: { enabled: true } })
  services.set('ptcSystem1', service)
  let admissionJudgments = 0
  service.setEvaluator({
    name: 'approving-judge',
    async evaluate() { return { stop: false, replan: false, reason: 'Action completed', actualJudgment: true } },
    async evaluateAdmission() {
      admissionJudgments++
      return { admit: true, reason: 'Approve candidate', actualJudgment: true, evaluator: 'approving-judge', latencyMs: 0 }
    },
  })
  service.setPrewriter({ async prewrite() {
    return { candidateCode: 'forbidden_second_action()', description: 'Next action', assumedContextSummary: 'Final state remains safe.' }
  } })
  installExecutionHooks(scope, new EpisodeGate(host.descriptor), host.control, () => {}, reason => assert.fail(reason))
  const detach = service.attachScope(scope)
  const disconnect = attachOptionalExtensions(scope, scope, host.descriptor, 'per-call', 'mcp', { hostControlToken: 'host-secret' })
  t.after(() => { disconnect(); detach(); service.disposeAdmissions() })
  const agent = { id: 'missing-final-state', session: Session.create(SessionId('missing-final-state')) }
  const signal = new AbortController().signal
  let dispatches = 0
  const delegate = {
    describe() { return [] },
    async execute(input) {
      assert.equal(++dispatches, 1, 'the denied candidate must never be dispatched')
      const root = { name: 'run_code', token: Symbol('root'), agent, signal, arguments: { code: 'first_action()' } }
      const raw = await scope.runExecute(root, async exec => {
        await scope.runPost({ name: 'mcp__pyrualean__robot_call', token: Symbol('move'), parent: root.token,
          agent, signal: exec.signal, arguments: { method: 'move_to' } }, response(host.action()))
        return { isError: false, content: [{ type: 'text', text: 'done' }] }
      })
      const decision = await scope.runPost(root, raw)
      return { results: [{ callId: input.calls[0].id, result: { ...raw, content: decision.content } }], additionalContexts: [], concluded: false }
    },
  }
  const result = await service.wrapExecutor(delegate, { canExecute: () => true }).execute({
    calls: [{ type: 'tool-call', id: 'initial-action', name: 'run_code', arguments: JSON.stringify({ code: 'first_action()' }) }], agent, signal, log: {},
  })
  assert.equal(result.results[0].result.isError, false)
  assert.equal(dispatches, 1)
  assert.deepEqual(host.actions, [1])
  assert.equal(admissionJudgments, 0)
  const event = agent.session.snapshotEvents().find(event => event.type === 'plugin:dsh-ptc-system1/admission')
  assert.equal(event.ignorable, true)
  assert.equal(event.data.verdict.admit, false)
  assert.equal(Object.hasOwn(event.data.observation, 'state'), false)
  assert.equal(event.data.observation.captureError, 'Final state unavailable')
  assert.match(result.additionalContexts.flatMap(message => message.content).filter(block => block.type === 'text').map(block => block.text).join('\n'), /Final state unavailable/)
})
