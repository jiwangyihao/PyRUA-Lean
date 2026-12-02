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
import { SUBMIT_MODULE_CODE_TOOL } from './module-tool.js'

export { COMPILER_FORK_IMAGE_STUB } from './fork-context.js'

export interface MainRequestTemplate {
  readonly provider?: string
  readonly model?: string
  readonly reasoningEffort?: GenerateOptions['reasoningEffort']
  readonly system?: GenerateOptions['system']
  readonly tools?: readonly NonNullable<GenerateOptions['tools']>[number][]
  readonly toolHistory?: GenerateOptions['toolHistory']
  readonly messages: readonly RequestMessage[]
}

export interface ReadOnlyForkEditContext {
  readonly allowEdits: boolean
  readonly existingSource?: string
  readonly modulePath?: string
}

// Agent/created runs during startActivation. Only a child reserved by THIS
// plugin instance may enter the robot host; read-only forks never execute any
// robot or filesystem tool.
const reserved = new WeakMap<Context, Set<string>>()
const isomorphicReserved = new WeakMap<Context, Set<string>>()
const forkSchemas = new WeakMap<Context, Map<string, ObjectJsonSchema>>()
const forkEditContexts = new WeakMap<Context, Map<string, ReadOnlyForkEditContext>>()
const capturedSubmissions = new WeakMap<Context, Map<string, unknown>>()
const capturedSubmissionErrors = new WeakMap<Context, Map<string, Error>>()
const mainTemplates = new WeakMap<Context, Map<string, MainRequestTemplate>>()
const rewrittenForkRequests = new WeakSet<object>()
export const ownsReadOnlyFork = (ctx: Context, sessionId: string) => reserved.get(ctx)?.has(sessionId) === true
export const isIsomorphicReadOnlyFork = (ctx: Context, sessionId: string) => isomorphicReserved.get(ctx)?.has(sessionId) === true
export const getReadOnlyForkSchema = (ctx: Context, sessionId: string) => forkSchemas.get(ctx)?.get(sessionId)
export const getReadOnlyForkEditContext = (ctx: Context, sessionId: string) => forkEditContexts.get(ctx)?.get(sessionId)

export function recordCapturedModuleSubmission(ctx: Context, sessionId: string, value: unknown): void {
  const store = capturedSubmissions.get(ctx) ?? new Map<string, unknown>()
  capturedSubmissions.set(ctx, store)
  store.set(sessionId, value)
}

export function takeCapturedModuleSubmission(ctx: Context, sessionId: string): unknown | undefined {
  const store = capturedSubmissions.get(ctx)
  if (!store) return undefined
  const value = store.get(sessionId)
  store.delete(sessionId)
  return value
}

export function recordCapturedModuleSubmissionError(ctx: Context, sessionId: string, error: Error): void {
  const store = capturedSubmissionErrors.get(ctx) ?? new Map<string, Error>()
  capturedSubmissionErrors.set(ctx, store)
  store.set(sessionId, error)
}

export function takeCapturedModuleSubmissionError(ctx: Context, sessionId: string): Error | undefined {
  const store = capturedSubmissionErrors.get(ctx)
  if (!store) return undefined
  const value = store.get(sessionId)
  store.delete(sessionId)
  return value
}

export function recordMainRequestTemplate(ctx: Context, sessionId: string, request: GenerateOptions): void {
  if (!sessionId || !Array.isArray(request.messages) || request.messages.length === 0) return
  if (!Array.isArray(request.tools) || request.tools.length === 0) return
  const store = mainTemplates.get(ctx) ?? new Map<string, MainRequestTemplate>()
  mainTemplates.set(ctx, store)
  store.set(sessionId, {
    ...(request.provider !== undefined ? { provider: request.provider } : {}),
    ...(request.model !== undefined ? { model: request.model } : {}),
    ...(request.reasoningEffort !== undefined ? { reasoningEffort: request.reasoningEffort } : {}),
    ...(request.system !== undefined ? { system: request.system } : {}),
    tools: [...request.tools],
    ...(request.toolHistory !== undefined ? { toolHistory: request.toolHistory } : {}),
    messages: [...request.messages],
  })
}

export function getMainRequestTemplate(ctx: Context, sessionId: string): MainRequestTemplate | undefined {
  return mainTemplates.get(ctx)?.get(sessionId)
}

export function clearMainRequestTemplate(ctx: Context, sessionId?: string): void {
  if (sessionId === undefined) mainTemplates.delete(ctx)
  else mainTemplates.get(ctx)?.delete(sessionId)
}

function extractBalancedJsonObject(text: string): string | undefined {
  let start = -1
  let depth = 0
  let inString = false
  let escaped = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!
    if (inString) {
      if (escaped) {
        escaped = false
      } else if (ch === '\\') {
        escaped = true
      } else if (ch === '"') {
        inString = false
      }
      continue
    }
    if (ch === '"') {
      inString = true
      continue
    }
    if (ch === '{') {
      if (depth === 0) start = i
      depth++
    } else if (ch === '}') {
      if (depth > 0) {
        depth--
        if (depth === 0 && start >= 0) return text.slice(start, i + 1)
      }
    }
  }
  return undefined
}

/** Parse and schema-validate a plain-text JSON response returned by an isomorphic read-only compiler fork. */
export function parseStructuredTextOutput(output: readonly ContentBlock[] | undefined, schema: ObjectJsonSchema): unknown {
  const rawText = (output ?? [])
    .filter((block): block is Extract<ContentBlock, { type: 'text' }> => block.type === 'text')
    .map(block => block.text)
    .join('')
    .trim()
  if (!rawText) throw new Error('Isomorphic compiler fork returned empty output')
  const candidates: string[] = [rawText]
  const fenced = /^```(?:json)?\s*\r?\n([\s\S]*?)\r?\n```\s*$/i.exec(rawText)
  if (fenced?.[1]) candidates.push(fenced[1].trim())
  const balanced = extractBalancedJsonObject(rawText)
  if (balanced && !candidates.includes(balanced)) candidates.push(balanced)
  let parsed: unknown
  let ok = false
  for (const candidate of candidates) {
    try {
      parsed = JSON.parse(candidate)
      ok = true
      break
    } catch {
      /* Try next bounded candidate. */
    }
  }
  if (!ok || validateJsonSchemaValue(schema, parsed).length) {
    throw new Error('Invalid isomorphic compiler fork JSON output')
  }
  return parsed
}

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
  agent: Agent
  signal: AbortSignal
  role: string
  label: string
  prompt: string
  schema: ObjectJsonSchema
  allowEdits?: boolean
  existingSource?: string
  modulePath?: string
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
  const route = work.agent.model?.current?.() ?? work.agent.options
  const parentTemplate = work.role !== 'governance'
    ? getMainRequestTemplate(ctx, String(work.agent.session.id))
    : undefined
  const sameRoute = Boolean(
    parentTemplate
    && (!config.subagentProvider || config.subagentProvider === parentTemplate.provider)
    && (!config.subagentModel || config.subagentModel === parentTemplate.model)
    && (!reasoningEffort || reasoningEffort === (parentTemplate.reasoningEffort ?? route?.reasoningEffort)),
  )
  const useIsomorphic = Boolean(parentTemplate && sameRoute)
  const isoIds = isomorphicReserved.get(ctx) ?? new Set<string>()
  const schemas = forkSchemas.get(ctx) ?? new Map<string, ObjectJsonSchema>()
  forkSchemas.set(ctx, schemas)
  schemas.set(childId, work.schema)
  const editContexts = forkEditContexts.get(ctx) ?? new Map<string, ReadOnlyForkEditContext>()
  forkEditContexts.set(ctx, editContexts)
  editContexts.set(childId, {
    allowEdits: Boolean(work.allowEdits),
    ...(work.existingSource !== undefined ? { existingSource: work.existingSource } : {}),
    ...(work.modulePath !== undefined ? { modulePath: work.modulePath } : {}),
  })
  if (useIsomorphic) {
    isomorphicReserved.set(ctx, isoIds)
    isoIds.add(childId)
  }

  const ISOMORPHIC_PROMPT_HEADER = `READ-ONLY CODE EVOLUTION COMPILER FORK (CALL ONLY \`${SUBMIT_MODULE_CODE_TOOL}\` — DO NOT CALL \`run_code\`, \`finish\`, OR REPOSITORY TOOLS):`
  const submissionInstructions = work.allowEdits
    ? `Submit your updated module by calling \`${SUBMIT_MODULE_CODE_TOOL}\` exactly once.\n`
      + 'Preferred for @improve — atomic hashline edits against the annotated source below:\n'
      + 'SUMMARY: <one-sentence summary>\n'
      + '---EDITS---\n'
      + '@@replace <start_ref> [<end_ref>]\n'
      + '<replacement lines (omit lines to delete)>\n'
      + '@@end\n'
      + '@@insert_after <start_ref|0#BOF>\n'
      + '<inserted lines>\n'
      + '@@end\n'
      + '@@insert_before <start_ref>\n'
      + '<inserted lines>\n'
      + '@@end\n'
      + 'Escape hatch for full rewrite only:\n'
      + 'SUMMARY: <one-sentence summary>\n'
      + '---SOURCE---\n'
      + '<complete raw unescaped module source code (no markdown fences; in TypeScript, always prefix every requested top-level function with `export`)>'
    : `Submit your completed module by calling \`${SUBMIT_MODULE_CODE_TOOL}\` exactly once using:\nSUMMARY: <one-sentence summary>\n---SOURCE---\n<complete raw unescaped module source code (no markdown fences; in TypeScript, always prefix every requested top-level function with \`export\`)>`
  const isomorphicPromptText = useIsomorphic
    ? [
        ISOMORPHIC_PROMPT_HEADER,
        'You share the exact Main Agent context above for KV-cache efficiency. Hardware and repository execution tools are disabled in this read-only fork.',
        submissionInstructions,
        work.prompt,
      ].join('\n\n')
    : undefined

  let initialChildPrefixLen: number | undefined
  let offLlmStream: (() => void) | undefined
  if (typeof ctx.on === 'function') {
    try {
      offLlmStream = ctx.on('llm/stream', function (
        this: { stream?: (options: GenerateOptions) => AsyncIterable<StreamChunk> } | undefined,
        request: GenerateOptions,
        next: () => AsyncIterable<StreamChunk>,
      ) {
        if (String(request.sessionId) !== String(childId) || rewrittenForkRequests.has(request) || !Array.isArray(request.messages)) {
          return next()
        }
        let nextRequest: GenerateOptions | undefined
        if (useIsomorphic && parentTemplate) {
          if (initialChildPrefixLen === undefined) {
            let promptIndex = -1
            for (let i = request.messages.length - 1; i >= 0; i--) {
              const message = request.messages[i]
              if (message?.role !== 'user' || !Array.isArray(message.content)) continue
              if (message.content.some(block =>
                block.type === 'text'
                && (block.text === isomorphicPromptText || block.text.startsWith(ISOMORPHIC_PROMPT_HEADER)),
              )) {
                promptIndex = i
                break
              }
            }
            initialChildPrefixLen = promptIndex >= 0 ? promptIndex : Math.max(0, request.messages.length - 1)
          }
          const childSuffix = request.messages.slice(initialChildPrefixLen)
          const mergedMessages = [...parentTemplate.messages, ...childSuffix]
          nextRequest = {
            ...request,
            ...(parentTemplate.system !== undefined ? { system: parentTemplate.system } : {}),
            ...(parentTemplate.tools !== undefined ? { tools: [...parentTemplate.tools] } : {}),
            ...(parentTemplate.toolHistory !== undefined ? { toolHistory: parentTemplate.toolHistory } : {}),
            messages: mergedMessages,
          }
        } else {
          const stripped = stripForkMessageImages(request.messages)
          if (stripped !== request.messages) {
            nextRequest = { ...request, messages: stripped }
          }
        }
        if (!nextRequest) return next()
        const llm = (this && typeof this.stream === 'function' ? this : ctx.get?.('llm' as never)) as
          { stream?: (options: GenerateOptions) => AsyncIterable<StreamChunk> } | undefined
        if (typeof llm?.stream === 'function') {
          if (isAgentLoopRequest(request)) markAgentLoopRequest(nextRequest)
          rewrittenForkRequests.add(nextRequest)
          return llm.stream(nextRequest)
        }
        if (!Object.isFrozen(request)) {
          Object.assign(request, nextRequest)
        }
        return next()
      }, { prepend: true })
    } catch {
      /* Lightweight test scopes without llm/stream hooks omit it safely. */
    }
  }
  try {
    const promptBlocks: ContentBlock[] = useIsomorphic
      ? [{ type: 'text', text: isomorphicPromptText! }]
      : [
          { type: 'text', text: work.prompt },
          ...(work.role === 'governance' ? [] : unfinishedTurnContext(work.agent.session, { stripImages: true })),
        ]
    const activation = await untilAbort(ctx.subagents.startActivation({
      provider:'fork', label:work.label, childId, delivery:'caller', signal:work.signal,
      request:{parent:work.agent, prompt:promptBlocks, maxDepth:1,
        ...(!useIsomorphic ? { outputSchema: work.schema } : {}),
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
      if (useIsomorphic) {
        const capturedError = takeCapturedModuleSubmissionError(ctx, childId)
        if (capturedError) throw capturedError
        const captured = takeCapturedModuleSubmission(ctx, childId)
        if (captured !== undefined && !validateJsonSchemaValue(work.schema, captured).length) {
          return captured
        }
        if (result.stopReason !== 'completed') throw new Error(`Code evolution ${work.role} failed: ${result.stopReason} ${result.diagnostic ?? ''}`)
        if (result.structured !== undefined && !validateJsonSchemaValue(work.schema, result.structured).length) {
          return result.structured
        }
        return parseStructuredTextOutput(result.output, work.schema)
      }
      if (result.stopReason !== 'completed' || result.structured === undefined) throw new Error(`Code evolution ${work.role} failed: ${result.stopReason} ${result.diagnostic ?? ''}`)
      if (validateJsonSchemaValue(work.schema, result.structured).length) throw new Error(`Invalid ${work.role} structured output`)
      return result.structured
    } finally {
      work.signal.removeEventListener('abort', onAbort)
      await dispose()
    }
  } finally {
    offLlmStream?.()
    takeCapturedModuleSubmission(ctx, childId)
    takeCapturedModuleSubmissionError(ctx, childId)
    editContexts.delete(childId)
    schemas.delete(childId)
    isoIds.delete(childId)
    ids.delete(childId)
  }
}
