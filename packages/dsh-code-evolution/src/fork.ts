import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { SessionId } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-subagent'
import { validateJsonSchemaValue, type ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import type { CodeEvolutionConfig } from './types.js'
import { unfinishedTurnContext } from './fork-context.js'

// Agent/created runs during startActivation. Only a child reserved by THIS
// plugin instance may enter the robot host; the child gets native structured
// output, never the root PTC executor or any robot/filesystem tool.
const reserved = new WeakMap<Context, Set<string>>()
export const ownsReadOnlyFork = (ctx: Context, sessionId: string) => reserved.get(ctx)?.has(sessionId) === true

/** A late SDK acquisition must dispose itself rather than publishing an abandoned child. */
function untilAbort<T>(work: Promise<T>, signal: AbortSignal, late?: (value:T)=>Promise<void>): Promise<T> {
  const stopped = Promise.withResolvers<never>()
  const abort = () => stopped.reject(signal.reason ?? new Error('Fork aborted'))
  signal.addEventListener('abort', abort, {once:true})
  if (signal.aborted) abort()
  return Promise.race([stopped.promise, work.then(async value => {
    if (signal.aborted) { await late?.(value); signal.throwIfAborted() }
    return value
  })]).finally(()=>signal.removeEventListener('abort',abort))
}

export async function runReadOnlyFork(ctx: Context, config: CodeEvolutionConfig, work: {
  agent: Agent; signal: AbortSignal; role: string; label: string; prompt: string; schema: ObjectJsonSchema
}): Promise<unknown> {
  work.signal.throwIfAborted()
  if (config.subagentPreset) throw new Error('Fork inherits its parent preset. Configure subagentProvider/model instead of a different preset.')
  const childId = SessionId(`code-evo-${work.role}-${randomUUID()}`)
  const ids = reserved.get(ctx) ?? new Set<string>()
  reserved.set(ctx, ids)
  ids.add(childId)
  const parentEffort = (work.agent as { model?: { current?: () => { reasoningEffort?: string } | undefined } }).model?.current?.()?.reasoningEffort
  const reasoningEffort: CodeEvolutionConfig['subagentReasoning'] = config.subagentReasoning
    ?? (work.role !== 'governance' && (parentEffort === 'high' || parentEffort === 'xhigh')
      ? ('low' as NonNullable<CodeEvolutionConfig['subagentReasoning']>) : undefined)
  const agentOptions = {
    ...(config.subagentProvider ? {provider:config.subagentProvider} : {}),
    ...(config.subagentModel ? {model:config.subagentModel} : {}),
    ...(reasoningEffort ? {reasoningEffort} : {}),
  }
  try {
    const activation = await untilAbort(ctx.subagents.startActivation({
      provider:'fork', label:work.label, childId, delivery:'caller', signal:work.signal,
      request:{parent:work.agent, prompt:[{type:'text',text:work.prompt}, ...(work.role === 'governance' ? [] : unfinishedTurnContext(work.agent.session))], maxDepth:1, outputSchema:work.schema,
        ...(Object.keys(agentOptions).length ? {agentOptions} : {})},
    }), work.signal, late => late.dispose())
    let disposal: Promise<void> | undefined
    const dispose = () => disposal ??= activation.dispose()
    const onAbort = () => { void dispose().catch(() => { /* awaited in finally */ }) }
    work.signal.addEventListener('abort', onAbort, {once:true})
    try {
      if (work.signal.aborted) onAbort()
      const result = await untilAbort(activation.result, work.signal)
      work.signal.throwIfAborted()
      if (result.stopReason !== 'completed' || result.structured === undefined) throw new Error(`Code evolution ${work.role} failed: ${result.stopReason} ${result.diagnostic ?? ''}`)
      if (validateJsonSchemaValue(work.schema, result.structured).length) throw new Error(`Invalid ${work.role} structured output`)
      return result.structured
    } finally {
      work.signal.removeEventListener('abort', onAbort)
      await dispose()
    }
  } finally { ids.delete(childId) }
}
