import { appendFileSync, mkdirSync } from 'node:fs'
import { hostname } from 'node:os'
import { dirname } from 'node:path'

export const name = 'harness2-trace'
export const inject = ['agents', 'tools']

const clockedPluginTypes = new Set([
  ...['prewrite-start', 'prewrite-end', 'candidate-wait', 'admission', 'execution-start',
    'execution-end', 'inference-start', 'inference-end'].map(kind => 'plugin:dsh-ptc-system1/' + kind),
  'plugin:dsh-code-evolution/materialized',
])

// Observer-only audit: never modifies provider requests, tool decisions, or state.
export function apply(ctx) {
  const path = process.env.PYRUALEAN_BENCH_TRACE
  if (!path) throw new Error('PYRUALEAN_BENCH_TRACE is required')
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
  const record = (event, value) => appendFileSync(path, JSON.stringify({
    event, at: Date.now(), monotonicNs: process.hrtime.bigint().toString(),
    episode: process.env.PYRUALEAN_MODEL_EPISODE, ...value,
  }) + '\n', { mode: 0o600 })
  const identity = agent => ({ agentId: agent.id, sessionId: agent.session.id })
  ctx.on('agent/created', ({ agent, source }) => {
    record('agent/created', { ...identity(agent), source, host: hostname(), pid: process.pid })
  })
  ctx.on('agent/disposed', ({ agent }) => { record('agent/disposed', identity(agent)) })
  // Timestamp the native commit notification, never project its payload into this trace.
  ctx.on('session/event', (session, entry) => {
    if (!clockedPluginTypes.has(entry.type)) return
    const data = entry.data
    record('harness2/plugin-event', { sessionId: session.id, plugin_type: entry.type,
      seq: Number.isSafeInteger(entry.seq) ? entry.seq : undefined,
      run_id: typeof data?.runId === 'string' ? data.runId : undefined,
      inference_id: typeof data?.inferenceId === 'string' ? data.inferenceId : undefined,
      call_id: typeof data?.callId === 'string' ? data.callId : undefined,
      preceding_call_id: typeof data?.precedingCallId === 'string' ? data.precedingCallId : undefined,
    })
  })
  const schemaSessions = new Set()
  ctx.on('llm/stream', (request, next) => {
    // Observe the actual, fully assembled provider-neutral request. Never create
    // another executor, modify the request, or retain messages/reasoning/auth.
    const schema = request.tools?.find(tool => tool.name === 'run_code')
    if (schema && !schemaSessions.has(request.sessionId)) {
      schemaSessions.add(request.sessionId)
      record('harness2/run-code-schema', {
        schema: 'pyrualean-observed-run-code-v1', source: 'llm/stream',
        sessionId: request.sessionId, provider: request.provider, model: request.model,
        variant: process.env.PYRUALEAN_DSH_PTC_VARIANT,
        evolution: ctx.get('codeEvolution') ? (process.env.DSH_CODE_EVOLUTION_STREAMING === '0' ? 'full' : 'streaming') : 'none',
        tool: { name: schema.name, description: schema.description, parameters: schema.parameters },
      })
    }
    return next()
  })
  ctx.on('agent/assistant-stream', ({ agent, frame }) => {
    // Streaming timestamps and public tool identities suffice for overlap metrics.
    // Do not serialize raw chunks: block-end can repeat an entire reasoning block.
    if (frame.type !== 'chunk') {
      record('agent/assistant-stream', { ...identity(agent), frame })
      return
    }
    const { chunk, ...header } = frame
    if (chunk.type === 'reasoning-delta' || chunk.blockType === 'reasoning' || chunk.block?.type === 'reasoning') return
    const compact = { type: chunk.type, index: chunk.index, blockType: chunk.blockType }
    if (chunk.block?.type === 'tool-call') compact.block = { type: 'tool-call', id: chunk.block.id, name: chunk.block.name }
    if (chunk.type === 'tool-call-delta') Object.assign(compact, { id: chunk.id, name: chunk.name })
    record('agent/assistant-stream', { ...identity(agent), frame: { ...header, chunk: compact } })
  })
  ctx.on('subagent/start', info => { record('subagent/start', {
    runId: info.runId, id: info.id, provider: info.provider, local: info.local, label: info.label,
  }) })
  ctx.on('subagent/end', info => { record('subagent/end', {
    // Native end events also contain lastAssistantMessage, including reasoning.
    // Lifecycle accounting requires identities and the terminal reason only.
    runId: info.runId, id: info.id, provider: info.provider, local: info.local, stopReason: info.stopReason,
  }) })
  ctx.on('tools/execute', async (exec, next) => {
    record('tools/execute-start', { ...identity(exec.agent), callId: exec.callId,
      name: exec.name, nested: exec.parent !== undefined, arguments: exec.arguments })
    try { return await next() }
    finally { record('tools/execute-end', { ...identity(exec.agent), callId: exec.callId,
      name: exec.name, nested: exec.parent !== undefined }) }
  })
  ctx.on('tools/result', (exec, result) => {
    // Persist attachment references, not image bodies or auth-bearing HTTP data.
    record('tools/result', { ...identity(exec.agent), callId: exec.callId,
      name: exec.name, nested: exec.parent !== undefined, result })
  })
}
