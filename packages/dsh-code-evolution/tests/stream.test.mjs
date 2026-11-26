import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context, symbols } from '@deepseek-ai/cordis'
import { StreamingCodeEvolutionSession, evolutionArgumentsBinding } from '../lib/stream.js'

const code = '# @module skills/one\ndef one(x):\n    """Accept a value."""\n    ...\n# === COMPOSITION ===\nresult = one(1)\n'
const call = (id, args, name = 'run_code') => ({ type: 'tool-call', id, name, arguments: JSON.stringify(args) })

function harness(options = {}) {
  const flights = []
  const manager = new StreamingCodeEvolutionSession({
    language: 'python',
    ...options,
    createFlight(agent, signal) {
      const flight = {
        agent, signal, declarations: [], improvements: [], contexts: [], aborts: [], drained: false,
        addDeclarations(items, context) { this.declarations.push(...items); this.contexts.push(context) },
        addImprovements(items, context) { this.improvements.push(...items); this.contexts.push(context) },
        updateContext(context) { this.contexts.push(context) },
        abort(reason) { this.aborts.push(reason) },
        async drain() { this.drained = true },
        async finalize() { throw new Error('manager tests do not publish') },
      }
      flights.push(flight)
      return flight
    },
  })
  return { manager, flights }
}

function stream(manager, agent = { id: 'agent', session: {} }, revision = 1, attemptId = `attempt-${revision}`) {
  let index = 0
  let frameRevision = revision * 100
  manager.handleFrame(agent, { type: 'start', attemptId, revision: frameRevision, turn: 2, step: 3 })
  return {
    agent,
    frame(chunk) {
      const frame = { type: 'chunk', attemptId, revision: ++frameRevision, index: index++, time: Date.now(), chunk }
      manager.handleFrame(agent, frame)
      return frame
    },
    delta(argumentsDelta, extra = {}) {
      return this.frame({ type: 'tool-call-delta', index: 4, id: 'provisional', name: 'run_code', argumentsDelta, ...extra })
    },
    commit(calls, { seq = 17, interrupted = false, eventType = 'assistant/message', observed = true } = {}) {
      if (observed) manager.handleSessionEvent(agent.session, {
        type: 'assistant/message', seq, time: Date.now(),
        data: { turn: 2, step: 3, message: { role: 'assistant', content: calls }, stream: [], ...(interrupted ? { interrupted: true } : {}) },
      })
      manager.handleFrame(agent, { type: 'end', attemptId, revision: ++frameRevision, index, outcome: { kind: 'committed', eventType, seq } })
    },
    abandon() { manager.handleFrame(agent, { type: 'end', attemptId, revision: ++frameRevision, index, outcome: { kind: 'abandoned' } }) },
  }
}

test('late tool names, interleaved non-root calls, closed blocks and final committed identities are isolated', async () => {
  const { manager, flights } = harness()
  const s = stream(manager)
  s.frame({ type: 'reasoning-delta', index: 0, text: 'PRIVATE REASONING MUST NOT LEAK' })
  s.frame({ type: 'text-delta', index: 1, text: 'I will reuse safe helpers and implement the missing adapter.' })
  const raw = JSON.stringify({ code })
  const prefixEnd = raw.indexOf('result =')
  s.delta(raw.slice(0, prefixEnd), { name: undefined })
  s.delta(raw, { index: 9, name: 'not_run_code', id: 'unrelated' })
  assert.equal(flights.length, 0)
  const duplicate = s.delta(raw.slice(prefixEnd), { name: 'run_code' })
  manager.handleFrame(s.agent, duplicate)
  assert.equal(flights.length, 1)
  assert.equal(flights[0].declarations.length, 1)
  assert.ok(flights[0].contexts[0].includes('reuse safe helpers'))
  assert.ok(flights[0].contexts[0].includes('def one(x)'))
  assert.ok(flights[0].contexts.every(context => !context.includes('PRIVATE REASONING')))
  const finalCall = call('final-id', { code })
  s.frame({ type: 'block-end', index: 4, block: finalCall })
  s.delta('this late garbage is ignored')
  s.frame({ type: 'block-end', index: 4, block: call('wrong-second-close', { code: 'changed' }) })
  assert.equal(manager.take(s.agent, 'final-id', { code }, new AbortController().signal), undefined)
  s.commit([call('unrelated', { code }, 'not_run_code'), finalCall])
  assert.equal(manager.take(s.agent, 'provisional', { code }, new AbortController().signal), undefined)
  const original = { code }
  const lease = manager.take(s.agent, 'final-id', original, new AbortController().signal)
  assert.equal(lease.flight, flights[0])
  assert.deepEqual(original, { code }, 'handoff never mutates original executor arguments')
  assert.equal(manager.take(s.agent, 'final-id', original, new AbortController().signal), undefined)
  assert.equal(flights[0].declarations.length, 1)
  lease.release()
  manager.dispose()
  await manager.drain()
})

test('normalized JSON whitespace preserves the committed Python flight without restarting work', async () => {
  const source = '# @module skills/one\nasync def one(x):\n    """Accept a value."""\n    ...\n# === COMPOSITION ===\nresult = await one(1)\n'
  const args = {
    code: source,
    description: 'Keep "two words" and a backslash \\ unchanged.',
    sandbox_permissions: 'workspace-write',
  }
  const finalCall = call('stable-call', args)
  // The native adapter removed this one external space in the recorded failure.
  const raw = finalCall.arguments.replace(',"sandbox_permissions"', ' ,"sandbox_permissions"')
  const { manager, flights } = harness()
  const s = stream(manager)
  for (const unit of raw) s.delta(unit, { id: finalCall.id })
  assert.equal(flights.length, 1)
  assert.equal(flights[0].declarations.length, 1)
  assert.equal(flights[0].declarations[0].isAsync, true)
  s.frame({ type: 'block-end', index: 4, block: finalCall })
  assert.equal(flights[0].signal.aborted, false)
  assert.equal(manager.take(s.agent, finalCall.id, args, new AbortController().signal), undefined)
  s.commit([finalCall])
  const lease = manager.take(s.agent, finalCall.id, args, new AbortController().signal)
  assert.ok(lease)
  assert.equal(lease.flight, flights[0])
  assert.equal(flights.length, 1)
  assert.equal(flights[0].declarations.length, 1, 'completion never replays declarations')
  assert.deepEqual(flights[0].aborts, [])
  assert.equal(manager.take(s.agent, finalCall.id, args, new AbortController().signal), undefined)
  lease.release()
  manager.dispose()
  await manager.drain()
})

test('normalized completion cannot revive discarded work or bind ambiguous call identities', async () => {
  const args = { code, description: 'Keep two words.', metadata: { count: 12 } }
  const finalCall = call('stable-call', args)
  const raw = finalCall.arguments.replace(',"description"', ' ,"description"')
  for (const outcome of ['source-space', 'metadata-space', 'duplicate-key', 'invalid-token', 'duplicate-id']) {
    const { manager, flights } = harness()
    const s = stream(manager)
    s.delta(raw, { id: finalCall.id })
    assert.equal(flights.length, 1, outcome)
    let argumentsText = finalCall.arguments
    if (outcome === 'source-space') argumentsText = argumentsText.replace('Accept a value.', 'Accept  a value.')
    if (outcome === 'metadata-space') argumentsText = argumentsText.replace('Keep two words.', 'Keep  two words.')
    if (outcome === 'duplicate-key') argumentsText = `${argumentsText.slice(0, -1)},"description":"Keep two words."}`
    if (outcome === 'invalid-token') argumentsText = argumentsText.replace('"count":12', '"count":1 2')
    s.frame({ type: 'block-end', index: 4, block: { ...finalCall, arguments: argumentsText } })
    // A later matching commit cannot resurrect a block discarded at closure.
    s.commit(outcome === 'duplicate-id' ? [finalCall, finalCall] : [finalCall])
    assert.equal(manager.take(s.agent, finalCall.id, args, new AbortController().signal), undefined, outcome)
    assert.equal(flights[0].signal.aborted, true, outcome)
    assert.equal(flights[0].aborts.length, 1, outcome)
    assert.equal(flights.length, 1, outcome)
    await manager.drain()
    assert.equal(flights[0].drained, true, outcome)
    manager.dispose()
  }
})

test('two-sided duplicate metadata cannot acquire a normalized committed handoff', async () => {
  for (const metadata of [
    '"description":"first","description":"second"',
    '"metadata":{"label":"first","label":"second"}',
    '"metadata":[{"label":"first","\\u006cabel":"second"}]',
  ]) {
    const prefix = JSON.stringify({ code }).slice(0, -1)
    const argumentsText = `${prefix},${metadata}}`
    const finalCall = { type: 'tool-call', id: 'stable-call', name: 'run_code', arguments: argumentsText }
    const { manager, flights } = harness()
    const s = stream(manager)
    s.delta(`${prefix} ,${metadata}}`, { id: finalCall.id })
    assert.equal(flights.length, 1)
    s.frame({ type: 'block-end', index: 4, block: finalCall })
    s.commit([finalCall])
    assert.equal(manager.take(s.agent, finalCall.id, JSON.parse(argumentsText), new AbortController().signal), undefined)
    assert.equal(flights[0].signal.aborted, true)
    assert.equal(flights[0].aborts.length, 1)
    assert.equal(flights.length, 1)
    await manager.drain()
    assert.equal(flights[0].drained, true)
    manager.dispose()
  }
})

test('complete structured args participate in binding, including contracts and dependency lists', async () => {
  const args = {
    code: 'result = work(1)',
    declare: [{ name: 'work', signature: 'def work(x)', spec: 'accept inputs', dependsOn: ['primitives/a.a'] }],
    improve: [{ target: 'skills/a.a', guidance: 'more general', direction: ['generalize'], targetSignature: 'def a(x=None)' }],
  }
  for (const mutate of [
    value => { value.declare[0].spec = 'different spec' },
    value => { value.declare[0].dependsOn = [] },
    value => { value.improve[0].targetSignature = 'def a(x, y)' },
    value => { value.improve[0].direction = ['parameterize'] },
  ]) {
    const { manager, flights } = harness()
    const s = stream(manager)
    s.delta(JSON.stringify(args))
    s.commit([call('provisional', args)])
    const changed = structuredClone(args)
    mutate(changed)
    assert.equal(manager.take(s.agent, 'provisional', changed, new AbortController().signal), undefined)
    assert.equal(flights.length, 1)
    assert.equal(flights[0].signal.aborted, true)
    await manager.drain()
  }
  assert.equal(evolutionArgumentsBinding(args), evolutionArgumentsBinding({ improve: args.improve, declare: args.declare, code: args.code }))
  assert.equal(evolutionArgumentsBinding({ code, declare: undefined }), evolutionArgumentsBinding({ code, declare: [] }))
})

test('structured and inline duplicates dispatch once, conflicting overrides discard speculation', async () => {
  const declaration = { name: 'one', modulePath: 'skills/one', signature: 'def one(x)', spec: 'Accept a value.', isAsync: false }
  const { manager, flights } = harness()
  const s = stream(manager)
  const args = { code, declare: [declaration, declaration] }
  s.delta(JSON.stringify(args))
  assert.equal(flights[0].declarations.length, 1)
  s.commit([call('provisional', args)])
  const lease = manager.take(s.agent, 'provisional', args, new AbortController().signal)
  assert.ok(lease)
  lease.release()

  const conflict = stream(manager, s.agent, 2)
  conflict.delta(JSON.stringify({ declare: [{ ...declaration, spec: 'not the inline spec' }], code }))
  assert.equal(flights.at(-1).signal.aborted, true)
  conflict.commit([call('provisional', args)])
  assert.equal(manager.take(s.agent, 'provisional', args, new AbortController().signal), undefined)
  await manager.drain()
})

test('attempt replacement, stale revisions, agent-object identity and missing frame gaps cannot adopt flights', async () => {
  const { manager, flights } = harness()
  const first = stream(manager)
  first.delta(JSON.stringify({ code }))
  const second = stream(manager, first.agent, 2)
  assert.equal(flights[0].signal.aborted, true)
  first.commit([call('provisional', { code })])
  second.delta(JSON.stringify({ code }))
  second.commit([call('provisional', { code })])
  const replacement = { id: first.agent.id, session: first.agent.session }
  assert.equal(manager.take(replacement, 'provisional', { code }, new AbortController().signal), undefined)
  const lease = manager.take(first.agent, 'provisional', { code }, new AbortController().signal)
  assert.equal(lease.flight, flights[1])
  lease.release()

  const third = stream(manager, first.agent, 3)
  third.delta(JSON.stringify({ code }))
  manager.handleFrame(first.agent, { type: 'chunk', attemptId: 'attempt-3', revision: 302, index: 99, time: 1, chunk: { type: 'usage', usage: {} } })
  assert.equal(flights[2].signal.aborted, true)
  stream(manager, first.agent, 2).delta(JSON.stringify({ code }))
  assert.equal(flights.length, 3)
  await manager.drain()
})

test('abandoned, non-message, interrupted, unobserved and changed committed calls are never handed off', async () => {
  for (const outcome of ['abandoned', 'attempt', 'interrupted', 'unobserved', 'changed', 'absent', 'error', 'aborted']) {
    const { manager, flights } = harness()
    const s = stream(manager)
    s.delta(JSON.stringify({ code }))
    if (outcome === 'abandoned') s.abandon()
    else if (outcome === 'error' || outcome === 'aborted') s.frame({ type: 'finish', reason: { kind: outcome, error: { message: 'request failed' } } })
    else s.commit(outcome === 'absent' ? [] : [call('provisional', { code: outcome === 'changed' ? `${code}changed()` : code })], {
      eventType: outcome === 'attempt' ? 'assistant/attempt' : 'assistant/message',
      interrupted: outcome === 'interrupted', observed: outcome !== 'unobserved',
    })
    assert.equal(manager.take(s.agent, 'provisional', { code }, new AbortController().signal), undefined, outcome)
    assert.equal(flights[0].signal.aborted, true, outcome)
    await manager.drain()
    assert.equal(flights[0].drained, true, outcome)
  }
})

test('scope hooks cancel only the matching lifecycle and bridge the executor abort signal until release', async () => {
  for (const event of ['agent/error', 'agent/disposed', 'scope', 'executor']) {
    const { manager, flights } = harness()
    const ctx = new Context()
    const detach = manager.attachScope(ctx)
    const agent = { id: event, session: {} }
    ctx.emit('agent/assistant-stream', { agent, frame: { type: 'start', attemptId: 'a', revision: 1, turn: 1, step: 1 } })
    ctx.emit('agent/assistant-stream', { agent, frame: { type: 'chunk', attemptId: 'a', revision: 2, index: 0, time: 1, chunk: {
      type: 'tool-call-delta', index: 0, id: 'call', name: 'run_code', argumentsDelta: JSON.stringify({ code }),
    } } })
    assert.equal(flights.length, 1)
    ctx.emit('agent/error', { agent, turn: 0, step: 0, error: new Error('stale error') })
    assert.equal(flights[0].signal.aborted, false)
    if (event === 'executor') {
      ctx.emit('session/event', agent.session, { type: 'assistant/message', seq: 7, data: { turn: 1, step: 1, message: { content: [call('call', { code })] } } })
      ctx.emit('agent/assistant-stream', { agent, frame: { type: 'end', attemptId: 'a', revision: 3, index: 1, outcome: { kind: 'committed', eventType: 'assistant/message', seq: 7 } } })
      const execution = new AbortController()
      const lease = manager.take(agent, 'call', { code }, execution.signal)
      assert.ok(lease)
      execution.abort(new Error('executor canceled'))
      lease.release()
    } else if (event === 'scope') detach()
    else ctx.emit(event, { agent, turn: 1, step: 1, error: new Error('failed') })
    assert.equal(flights[0].signal.aborted, true, event)
    await manager.drain()
    assert.equal(flights[0].drained, true)
    if (event !== 'scope') detach()
  }
})

test('unnamed and known tools have bounded buffers; non-streaming calls safely return no lease', async () => {
  for (const name of [undefined, 'run_code']) {
    const { manager, flights } = harness({ maxArgumentChars: 16 })
    const s = stream(manager)
    s.delta(JSON.stringify({ code }), { name })
    assert.equal(flights.length, 0)
    s.commit([call('provisional', { code })])
    assert.equal(manager.take(s.agent, 'provisional', { code }, new AbortController().signal), undefined)
    manager.dispose()
    await manager.drain()
  }
  const { manager } = harness()
  assert.equal(manager.take({ id: 'no-stream' }, 'call', { code }, new AbortController().signal), undefined)
})

test('a later TypeScript signature continuation cancels the obsolete early intent before handoff', async () => {
  const { manager, flights } = harness({ language: 'typescript' })
  const s = stream(manager)
  const firstLine = 'declare function varying(): string\n'
  const rest = '  | number;\nconst result = varying();\n'
  s.delta('{"code":"' + JSON.stringify(firstLine).slice(1, -1))
  assert.equal(flights[0].declarations.length, 1)
  s.delta(JSON.stringify(rest).slice(1, -1) + '"}')
  s.commit([call('provisional', { code: firstLine + rest })])
  assert.equal(manager.take(s.agent, 'provisional', { code: firstLine + rest }, new AbortController().signal), undefined)
  assert.equal(flights[0].signal.aborted, true)
  await manager.drain()
})

test('rejected oversized and unmatched committed calls are not reparsed without an eligible flight', async (t) => {
  const parse = t.mock.method(JSON, 'parse')
  for (const oversized of [true, false]) {
    const { manager, flights } = harness({ maxArgumentChars: 32 })
    const s = stream(manager)
    const committed = call('unmatched-call', { code: oversized ? code : 'result = 1' })
    if (oversized) s.delta(committed.arguments)
    const before = parse.mock.callCount()
    s.commit([committed])
    assert.equal(parse.mock.callCount(), before, 'no full JSON parse when a bounded speculative match is impossible')
    assert.equal(flights.length, 0)
    assert.equal(manager.take(s.agent, committed.id, { code }, new AbortController().signal), undefined)
    manager.dispose()
    await manager.drain()
  }
})

test('Cordis Agent and Session projections share handoff and cancellation identity', async () => {
  const { manager, flights } = harness()
  const ctx = new Context()
  const detach = manager.attachScope(ctx)
  const session = {}
  const agent = { id: 'projected-agent', session }
  const project = target => new Proxy(target, {
    get(value, key, receiver) {
      if (key === symbols.original) return value
      if (key === 'session') return project(session)
      return Reflect.get(value, key, receiver)
    },
  })
  const emit = frame => ctx.emit('agent/assistant-stream', { agent: project(project(agent)), frame })
  emit({ type: 'start', attemptId: 'projected-1', revision: 1, turn: 1, step: 1 })
  emit({ type: 'chunk', attemptId: 'projected-1', revision: 2, index: 0, time: 1, chunk: {
    type: 'tool-call-delta', index: 0, id: 'projected-call', name: 'run_code', argumentsDelta: JSON.stringify({ code }),
  } })
  ctx.emit('session/event', project(project(session)), {
    type: 'assistant/message', seq: 7,
    data: { turn: 1, step: 1, message: { content: [call('projected-call', { code })] }, stream: [] },
  })
  emit({ type: 'end', attemptId: 'projected-1', revision: 3, index: 1, outcome: { kind: 'committed', eventType: 'assistant/message', seq: 7 } })
  assert.equal(manager.take({ id: agent.id, session }, 'projected-call', { code }, new AbortController().signal), undefined)
  const lease = manager.take(project(agent), 'projected-call', { code }, new AbortController().signal)
  assert.equal(lease?.flight, flights[0])
  lease.release()

  for (const [attemptId, revision, event] of [['projected-2', 4, 'agent/error'], ['projected-3', 6, 'agent/disposed']]) {
    emit({ type: 'start', attemptId, revision, turn: 1, step: 1 })
    emit({ type: 'chunk', attemptId, revision: revision + 1, index: 0, time: 1, chunk: {
      type: 'tool-call-delta', index: 0, id: 'projected-call', name: 'run_code', argumentsDelta: JSON.stringify({ code }),
    } })
    ctx.emit(event, { agent: project(agent), turn: 1, step: 1, error: new Error('Projected lifecycle ended') })
    assert.equal(flights.at(-1).signal.aborted, true)
  }
  emit({ type: 'start', attemptId: 'after-disposal', revision: 8, turn: 1, step: 1 })
  emit({ type: 'chunk', attemptId: 'after-disposal', revision: 9, index: 0, time: 1, chunk: {
    type: 'tool-call-delta', index: 0, id: 'projected-call', name: 'run_code', argumentsDelta: JSON.stringify({ code }),
  } })
  assert.equal(flights.length, 3)
  detach()
  await manager.drain()
})

for (const language of ['python', 'typescript']) test(`${language}: reasoning-only deltas are unread and empty visible text falls back to bounded public declaration intent`, async () => {
  const { manager, flights } = harness({ language, maxContextChars: 384 })
  const s = stream(manager)
  let privateReads = 0
  s.frame({ type: 'block-start', index: 0, blockType: 'reasoning' })
  s.frame({ type: 'reasoning-delta', index: 0, get text() { privateReads++; throw new Error('private payload read') } })
  s.frame({ type: 'block-end', index: 0, block: { type: 'reasoning', get text() { privateReads++; throw new Error('private block read') } } })
  assert.equal(flights.length, 0, 'reasoning alone cannot trigger a compiler fork')
  assert.equal(privateReads, 0)
  s.frame({ type: 'text-delta', index: 1, text: ' \n\t ' })
  const publicCode = language === 'python'
    ? 'async def measure(value: float) -> float:\n    """Return meters; reject negative values."""\n    ...\n# === COMPOSITION ===\nresult = await measure(0.25)\n'
    : '/** Return meters; reject negative values. */\ndeclare function measure(value: number): Promise<number>;\n// === COMPOSITION ===\nconst result = await measure(0.25);\n'
  const args = { description: 'Measure a public value', code: publicCode }
  for (const character of JSON.stringify(args)) s.delta(character)
  assert.equal(flights.length, 1)
  assert.match(flights[0].contexts[0], /No visible text; use the declarations/)
  assert.match(flights[0].contexts[0], /Return meters; reject negative values/)
  assert.match(flights[0].contexts[0], /measure/)
  s.commit([call('provisional', args)])
  const lease = manager.take(s.agent, 'provisional', args, new AbortController().signal)
  assert.ok(lease, 'pure code streaming remains eligible for the committed handoff')
  assert.ok(flights[0].contexts.every(context => context.length <= 384))
  assert.equal(flights[0].declarations.length, 1, 'handoff does not redeclare the helper')
  assert.equal(flights[0].aborts.length, 0)
  assert.equal(privateReads, 0)
  lease.release()
  manager.dispose()
  await manager.drain()
})

test('public intent bounds cover visible text, current specs, labels, zero and tiny budgets', async () => {
  for (const maxContextChars of [0, 1, 64, 256, 2000]) {
    const { manager, flights } = harness({ maxContextChars })
    const s = stream(manager)
    s.frame({ type: 'text-delta', index: 1, text: 'old-visible-prefix ' + 'x'.repeat(8000) + ' current-public-tail' })
    s.delta(JSON.stringify({ code }))
    s.commit([call('provisional', { code })])
    const lease = manager.take(s.agent, 'provisional', { code }, new AbortController().signal)
    assert.ok(lease)
    assert.ok(flights[0].contexts.every(context => context.length <= maxContextChars))
    assert.ok(flights[0].contexts.every(context => !context.includes('old-visible-prefix')))
    if (maxContextChars === 0) assert.ok(flights[0].contexts.every(context => context === ''))
    if (maxContextChars >= 256) {
      assert.match(flights[0].contexts[0], /current-public-tail/)
      assert.match(flights[0].contexts[0], /Accept a value/)
    }
    lease.release()
    manager.dispose()
    await manager.drain()
  }
  for (const maxContextChars of [-1, 0.5, NaN, Infinity]) assert.throws(() => harness({ maxContextChars }), /non-negative integer/)
})

for (const language of ['python', 'typescript']) test(`${language}: no-text improvement forks receive only their public target and guidance`, async () => {
  const { manager, flights } = harness({ language, maxContextChars: 512 })
  const s = stream(manager)
  s.frame({ type: 'reasoning-delta', index: 0, text: 'SYNTHETIC_PRIVATE_SENTINEL' })
  const code = language === 'python'
    ? '# @improve skills/one.one [generalize] -> def one(x): Accept finite numeric inputs.\n# === COMPOSITION ===\nresult = one(1)\n'
    : '// @improve skills/one.one [generalize] -> function one(x: number): number -- Accept finite numeric inputs.\n// === COMPOSITION ===\nconst result = one(1);\n'
  s.delta(JSON.stringify({ code }))
  s.commit([call('provisional', { code })])
  const lease = manager.take(s.agent, 'provisional', { code }, new AbortController().signal)
  assert.ok(lease)
  assert.equal(flights[0].declarations.length, 0)
  assert.equal(flights[0].improvements.length, 1)
  assert.ok(flights[0].contexts.every(context => context.length <= 512 && !context.includes('SYNTHETIC_PRIVATE_SENTINEL')))
  assert.match(flights[0].contexts[0], /skills\/one\.one/)
  assert.match(flights[0].contexts[0], /Accept finite numeric inputs/)
  lease.release()
  manager.dispose()
  await manager.drain()
})
