import { appendFileSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'

export const name = 'harness2-trace'
export const inject = ['agents', 'tools']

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
  ctx.on('agent/created', ({ agent, source }) => { record('agent/created', { ...identity(agent), source }) })
  ctx.on('agent/disposed', ({ agent }) => { record('agent/disposed', identity(agent)) })
  ctx.on('agent/assistant-stream', ({ agent, frame }) => {
    record('agent/assistant-stream', { ...identity(agent), frame })
  })
  ctx.on('subagent/start', info => { record('subagent/start', info) })
  ctx.on('subagent/end', info => { record('subagent/end', info) })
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
