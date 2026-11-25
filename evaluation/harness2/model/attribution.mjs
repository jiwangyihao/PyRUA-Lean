import { randomUUID } from 'node:crypto'

// Native DSH transport metadata only: no prompt inspection, agent-loop replacement,
// provider credentials, or changes to messages/tool execution.
export const name = 'harness2-model-attribution'
export function apply(ctx) {
  ctx.on('llm-pi-ai/request-headers', (request, headers, next) => {
    const prepared = next()
    if (request.provider !== 'omp-codex') return prepared
    prepared.set('x-pyrua-request-id', randomUUID())
    if (request.sessionId !== undefined) prepared.set('x-dsh-session-id', String(request.sessionId))
    if (typeof request.purpose === 'string') prepared.set('x-pyrua-role', request.purpose)
    if (process.env.PYRUALEAN_MODEL_EPISODE) prepared.set('x-pyrua-episode', process.env.PYRUALEAN_MODEL_EPISODE)
    return prepared
  })
}
