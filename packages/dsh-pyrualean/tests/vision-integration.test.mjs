import assert from 'node:assert/strict'
import { createHash, randomUUID } from 'node:crypto'
import { once } from 'node:events'
import { createServer } from 'node:net'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { ToolsService } from '@deepseek-ai/dsh-tools'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { attachOptionalExtensions } from '../lib/extensions.js'
import { admissionHost, installExecutionHooks } from '../lib/index.js'
import { robotTool } from '../lib/interface.js'
import { EpisodeGate } from '../lib/protocol.js'
import { PolicyClock } from '../lib/lifecycle.js'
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
  let enabled = false, program = 0, snapshotProgram = 0, sequence = 0, drained = false, executions = 0, counted = false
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
          : sequence ? { state: faults.nullState ? null : faults.state ?? { step: sequence, z: 0.02 }, images: faults.missing || !vision ? [] : images,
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
        program++; drained = false; counted = false
        return { ok: true, episode_id: descriptor.episode_id, program, executions_used: executions, budget_exhausted: executions >= descriptor.max_executions }
      }
      assert.equal(operation, 'program_end')
      // This promise represents the host's existing accepted-action serial barrier.
      await new Promise(resolve => setTimeout(resolve, 5))
      drained = true
      if (!faults.staleFinal && snapshotProgram !== program) { snapshotProgram = program; sequence++ }
      if (counted) executions++
      return { ok: true, episode_id: descriptor.episode_id, program, executions_used: executions,
        counted, images: [{ name: 'front', mimeType: 'image/png', data: png }], image_errors: [] }
    },
    action() {
      counted = true
      assert.equal(enabled, true, 'snapshot cache must be negotiated before the first stateful action')
      sequence++
      snapshotProgram = program
      actions.push(sequence)
      return { value: { moved: true }, system1_snapshot: { program, sequence },
        episode: { id: descriptor.episode_id, terminal: false, reason: null } }
    },
    read() {
      counted = true
      return { value: { step: sequence }, episode: { id: descriptor.episode_id, terminal: false, reason: null } }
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
    const host = await snapshotHost(t, 'mcp', { staleFinal: true })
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
    assert.equal(result.additionalContexts.length, 0, 'host identity failures stay audit-only')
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
  assert.equal(result.additionalContexts.length, 0, 'host capture failures stay audit-only')
})

async function registeredAdmission(t, mode = 'approve', faults = {}) {
  const host = await snapshotHost(t, 'registered', faults)
  const ctx = new Context()
  const gate = new EpisodeGate(host.descriptor)
  const stages = [], observations = [], snapshots = []
  let authors = 0, judgments = 0, active = 0, maxActive = 0, freshClockReads = 0
  let expired = false
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return process.cwd() } })
  ctx.provide('attachments', pipelineScope().scope.attachments)
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
  ctx.provide('ptcRuntime', {
    language: 'typescript', programFormat: 'function-body', retainsState: false,
    resolve(request) { return request }, release() {},
    async run(request) {
      try {
        request.signal.throwIfAborted()
        const value = await new AsyncFunction('tools', request.program)(request.bindings[0].functions)
        return { logs: [], ...(value === undefined ? {} : { value }) }
      } catch (error) { return { logs: [], error: { kind: 'runtime', message: error.message } } }
    },
  })
  const fiber = await ctx.plugin(ToolsService)
  const service = createPtcSystem1Service(ctx, { observation: { format: 'image/png' }, admission: { enabled: true, maxChainedPrograms: 1 } })
  ctx.provide('ptcSystem1', service)
  service.setPrewriter({ async prewrite() {
    authors++
    return mode === 'no-candidate' ? undefined : { candidateCode: mode === 'candidate-read' ? 'await tools.state({})' : 'await tools.move_to({})',
      description: 'Continue the physical task', assumedContextSummary: 'The preceding movement completed safely.' }
  } })
  service.setEvaluator({ name: 'registered-judge',
    async evaluate(input) {
      observations.push(input.observation)
      return { stop: false, replan: false, reason: 'Recorded movement succeeded', actualJudgment: true }
    },
    async evaluateAdmission(input) {
      judgments++; stages.push('judged'); observations.push(input.actualPostState)
      if (mode === 'expired') expired = true
      return { admit: mode !== 'deny', actualJudgment: true, evaluator: 'registered-judge', latencyMs: 0,
        reason: mode === 'deny' ? 'Object shifted; reacquire before moving again.' : 'Fresh observations match the intended next action.' }
    },
  })
  const clock = new PolicyClock(host.descriptor, 'fixture-only-capability', async () => {
    freshClockReads++; stages.push('clock')
    if (mode === 'budget') gate.executions = host.descriptor.max_executions
    return { ok: true, async json() { return { schema: 'atomic-rate-limit-clock-v1',
      deadline_ms: expired ? Date.now() - 1 : host.descriptor.deadline_ms,
      absolute_deadline_ms: host.descriptor.absolute_deadline_ms, rate_limit_unresolved: false } } }
  })
  const wire = { async call(name, args) {
    assert.equal(name, 'robot_call')
    active++; maxActive = Math.max(maxActive, active)
    try {
      await Promise.resolve()
      return { structuredContent: args.method === 'move_to' ? host.action() : host.read() }
    } finally { active-- }
  } }
  for (const tool of [moveTool, readTool]) ctx.tools.register(robotTool(tool, gate, wire))
  ctx.tools.guard(exec => gate.admitTool(exec.name, exec.parent !== undefined))
  const persist = () => snapshots.push(gate.snapshot())
  installExecutionHooks(ctx, gate, host.control, persist, reason => assert.fail(reason), 'reg-ts')
  const detach = service.attachScope(ctx)
  const disconnect = attachOptionalExtensions(ctx, ctx, host.descriptor, 'reg-ts', 'registered', { hostControlToken: 'host-secret' })
  const session = Session.create(SessionId(`registered-${randomUUID()}`))
  const agent = { id: session.id, session, ctx }
  const hostHooks = admissionHost(gate, clock, () => {
    stages.push('surface')
    if (mode === 'surface') throw new Error('Surface changed')
  }, persist, 'typescript')
  const executor = service.wrapExecutor(new PtcExecutor(ctx, { maxParallelSubCalls: 1 }, () => 1), hostHooks)
  t.after(async () => { disconnect(); detach(); service.disposeAdmissions(); await fiber.dispose() })
  return { host, service, gate, session, stages, snapshots, observations,
    get authors() { return authors }, get judgments() { return judgments }, get maxActive() { return maxActive },
    get freshClockReads() { return freshClockReads },
    async execute(code = 'await Promise.all([tools.move_to({}), tools.move_to({})])') {
      const result = await executor.execute({ agent, log: { turn: 1, step: 1 }, signal: new AbortController().signal,
        calls: [{ type: 'tool-call', id: `registered-root-${randomUUID()}`, name: 'run_code', arguments: JSON.stringify({ code, description: 'Exercise the registered admission host' }) }] })
      assert.equal(result.results[0].result.isError, false, JSON.stringify(result.results[0].result))
      return result
    },
  }
}

test('registered admission executes once, serially, with actual output and separate policy counts', async t => {
  const f = await registeredAdmission(t)
  f.gate.admittedGenerations = f.host.descriptor.max_turns
  const result = await f.execute()
  assert.equal(result.results[0].result.isError, false)
  assert.deepEqual(f.host.actions, [1, 2, 3])
  assert.equal(f.authors, 1); assert.equal(f.judgments, 1); assert.equal(f.maxActive, 1)
  assert.deepEqual(f.stages, ['judged', 'clock', 'surface'])
  assert.equal(f.freshClockReads, 1)
  assert.deepEqual(f.host.lifecycle, ['program_begin', 'program_end', 'program_begin', 'program_end'])
  const counts = f.gate.snapshot().counts
  assert.equal(counts.admitted_generations, 40)
  assert.equal(counts.executions, 2)
  assert.equal(counts.admitted_speculative_executions, 1)
  assert.equal(counts.run_code_calls, 2)
  assert.equal(result.additionalContexts.length, 1)
  const text = result.additionalContexts[0].content.filter(block => block.type === 'text').map(block => block.text).join('\n')
  assert.match(text, /Executed the following admitted program/)
  assert.match(text, /await tools.move_to/)
  assert.match(text, /cell/)
  assert.equal(f.session.snapshotEvents().filter(event => event.type === 'tool/call').length, 1)
  assert.equal(f.session.snapshotEvents().filter(event => event.type === 'tool/result').length, 1)
})

for (const mode of ['expired', 'budget', 'surface']) test(`registered approval is blocked by fresh ${mode} gate before dispatch`, async t => {
  const f = await registeredAdmission(t, mode)
  const result = await f.execute()
  assert.equal(f.judgments, 1)
  assert.equal(f.freshClockReads, 1)
  assert.deepEqual(f.host.actions, [1, 2])
  assert.equal(f.gate.runCodeCalls, 1)
  assert.equal(f.gate.admittedSpeculativeExecutions, 0)
  assert.equal(result.additionalContexts.length, 0)
  const verdicts = f.session.snapshotEvents().filter(event => event.type === 'plugin:dsh-ptc-system1/admission').map(event => event.data.verdict)
  assert.equal(verdicts[0].actualJudgment, true); assert.equal(verdicts[0].admit, true)
  assert.equal(verdicts.at(-1).actualJudgment, false); assert.equal(verdicts.at(-1).admit, false)
})

test('registered model denial publishes useful observations, while declined/no-op candidates stay silent', async t => {
  for (const mode of ['deny', 'no-candidate', 'candidate-read']) {
    const f = await registeredAdmission(t, mode)
    const result = await f.execute()
    assert.deepEqual(f.host.actions, [1, 2])
    assert.equal(f.freshClockReads, 0)
    assert.equal(f.gate.admittedSpeculativeExecutions, 0)
    if (mode === 'deny') {
      assert.equal(result.additionalContexts.length, 1)
      assert.match(result.additionalContexts[0].content[0].text, /Object shifted/)
      assert.ok(result.additionalContexts[0].content.some(block => block.type === 'image'))
    } else assert.equal(result.additionalContexts.length, 0)
  }
})

test('registered observation programs suppress prewrite and retain their own fresh final identities', async t => {
  const f = await registeredAdmission(t, 'no-candidate')
  await f.execute('await tools.move_to({}); await tools.state({})')
  const first = await f.service.capturePostObservation(new AbortController().signal)
  assert.equal(first.program, 1); assert.equal(first.captureError, undefined)
  const result = await f.execute('/* tools.move_to({}) */ const example = "tools.move_to({})"; await tools.state({})')
  assert.equal(f.authors, 1, 'the read-only second window must not start another author')
  assert.equal(result.additionalContexts.length, 0)
  const second = await f.service.capturePostObservation(new AbortController().signal)
  assert.equal(second.program, 2); assert.ok(second.sequence > first.sequence)
  assert.equal(second.captureError, undefined)
  assert.deepEqual(f.host.actions, [1])
})

for (const vla of [false, true, undefined]) test(`VLA snapshot annotation requires explicit disabled host mode (${vla})`, async t => {
  const state = { step: 1, vla_desync: true, collision: true, tool_error: 'physical fault remains visible' }
  const f = await registeredAdmission(t, 'no-candidate', { state })
  if (vla !== undefined) f.host.descriptor.vla_enabled = vla
  await f.execute('await tools.move_to({})')
  const final = await f.service.capturePostObservation(new AbortController().signal)
  assert.equal(final.state.vla_desync, vla === false ? undefined : true)
  assert.equal(final.state.vla_enabled, vla === false ? false : undefined)
  assert.equal(final.state.collision, true)
  assert.equal(final.state.tool_error, state.tool_error)
  assert.equal(final.program, 1)
  assert.equal(final.terminal, false)
  assert.equal(state.vla_desync, true, 'annotation must not mutate source evidence')
})
