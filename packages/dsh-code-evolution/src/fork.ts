import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { isAgentLoopRequest, markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, GenerateOptions, RequestMessage, StreamChunk } from '@deepseek-ai/dsh-llm'
import { SessionId } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-subagent'
import { validateJsonSchemaValue, type ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import type { CodeEvolutionConfig } from './types.js'
import { COMPILER_FORK_IMAGE_STUB, unfinishedTurnContext } from './fork-context.js'

export { COMPILER_FORK_IMAGE_STUB } from './fork-context.js'

// Agent/created runs during startActivation. Only a child reserved by THIS
// plugin instance may enter the robot host; the child gets native structured
// output, never the root PTC executor or any robot/filesystem tool.
const reserved = new WeakMap<Context, Set<string>>()
const strippedForkRequests = new WeakSet<object>()
export const ownsReadOnlyFork = (ctx: Context, sessionId: string) => reserved.get(ctx)?.has(sessionId) === true

function isImageLikeBlock(block: unknown): boolean {
  if (!block || typeof block !== 'object') return false
  const type = (block as { type?: unknown }).type
  return type === 'image' || type === 'image_url' || type === 'input_image'
}

/** Replace binary/attachment image blocks with a compact text stub while keeping all text, tool calls, contracts, and errors intact. */
export function stripForkContentImages<T extends ContentBlock>(content: readonly T[]): ContentBlock[] {
  let changed = false
  const next: ContentBlock[] = []
  for (const block of content) {
    if (isImageLikeBlock(block)) {
      changed = true
      next.push({ type: 'text', text: COMPILER_FORK_IMAGE_STUB })
    } else {
      next.push(block)
    }
  }
  return changed ? next : (content as unknown as ContentBlock[])
}

/** Non-mutating image strip over cloned fork request messages so compiler forks never prefill or upload historical images. */
export function stripForkMessageImages(messages: readonly RequestMessage[]): RequestMessage[] {
  let changed = false
  const next = messages.map(message => {
    if (!Array.isArray(message.content)) return message
    const content = stripForkContentImages(message.content)
    if (content === message.content) return message
    changed = true
    return { ...message, content }
  })
  return changed ? next : (messages as RequestMessage[])
}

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
  // Inherit parent reasoning effort by default; apply explicit subagentReasoning override when configured.
  const reasoningEffort: CodeEvolutionConfig['subagentReasoning'] = config.subagentReasoning
  const agentOptions = {
    ...(config.subagentProvider ? {provider:config.subagentProvider} : {}),
    ...(config.subagentModel ? {model:config.subagentModel} : {}),
    ...(reasoningEffort ? {reasoningEffort} : {}),
  }
  let offLlmStream: (() => void) | undefined
  if (typeof ctx.on === 'function') {
    try {
      offLlmStream = ctx.on('llm/stream', function (
        this: { stream?: (options: GenerateOptions) => AsyncIterable<StreamChunk> } | undefined,
        request: GenerateOptions,
        next: () => AsyncIterable<StreamChunk>,
      ) {
        if (String(request.sessionId) !== String(childId) || strippedForkRequests.has(request) || !Array.isArray(request.messages)) {
          return next()
        }
        const stripped = stripForkMessageImages(request.messages)
        if (stripped === request.messages) return next()
        const llm = (this && typeof this.stream === 'function' ? this : ctx.get?.('llm' as never)) as
          { stream?: (options: GenerateOptions) => AsyncIterable<StreamChunk> } | undefined
        if (typeof llm?.stream === 'function') {
          const nextRequest: GenerateOptions = { ...request, messages: stripped }
          if (isAgentLoopRequest(request)) markAgentLoopRequest(nextRequest)
          strippedForkRequests.add(nextRequest)
          return llm.stream(nextRequest)
        }
        if (!Object.isFrozen(request)) {
          ;(request as { messages: RequestMessage[] }).messages = stripped
        }
        return next()
      }, { prepend: true })
    } catch {
      /* Lightweight test scopes without llm/stream hooks omit it safely. */
    }
  }
  try {
    const promptBlocks: ContentBlock[] = [
      { type: 'text', text: work.prompt },
      ...(work.role === 'governance' ? [] : unfinishedTurnContext(work.agent.session, { stripImages: true })),
    ]
    const activation = await untilAbort(ctx.subagents.startActivation({
      provider:'fork', label:work.label, childId, delivery:'caller', signal:work.signal,
      request:{parent:work.agent, prompt:promptBlocks, maxDepth:1, outputSchema:work.schema,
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
  } finally {
    offLlmStream?.()
    ids.delete(childId)
  }
}
