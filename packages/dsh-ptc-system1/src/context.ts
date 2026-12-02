import { createHash } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { createToolResultMessage, fileHandleText, offloadedImageText } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, RequestMessage, ToolCallBlock } from '@deepseek-ai/dsh-llm'
import type { System1AdmissionInput, System1Config, System1EvaluateInput, System1Image, System1JudgeHistoryEntry } from './types.js'

export interface System1Evidence {
  readonly text: string
  readonly images?: readonly System1Image[]
}

interface ContextSize {
  readonly messages: number
  readonly images: number
  readonly bytes: number
  readonly pixels: number
}

export interface System1ContextStats extends ContextSize {
  readonly recentJudgments: number
  readonly prefixMessages: number
  readonly prefixImages: number
  readonly prefixSha256: string
  readonly currentImages: number
  readonly historyImages: number
  /** Boundary in the emitted Decisions input array, independently observable at the gateway. */
  readonly prefixWireItems?: number
}

/** Opt-in in-process observation seam. Consumers must not persist private source fields. */
export interface System1ContextSource {
  readonly inferenceId: string
  readonly runId: string
  readonly purpose: 'system1-monitor' | 'system1-admission'
  readonly agent: Agent
  readonly input: System1EvaluateInput | System1AdmissionInput
  readonly history: readonly System1JudgeHistoryEntry[]
  readonly config: System1Config
  readonly signal: AbortSignal
}

declare module '@deepseek-ai/cordis' {
  interface Events {
    'system1/context-source': (source: System1ContextSource) => void | Promise<void>
    'system1/judgment': (judgment: { readonly agentId: string; readonly entry: System1JudgeHistoryEntry; readonly retained: boolean }) => void
  }
}

/** Image bytes live only in this episode-local bounded window, never in plugin records. */
export class System1JudgeHistory {
  private readonly agents = new Map<string, readonly System1JudgeHistoryEntry[]>()
  constructor(private readonly config: System1Config = {}) {}

  recent(agentId: string): readonly System1JudgeHistoryEntry[] { return this.agents.get(agentId) ?? [] }
  clear(agentId: string): void { this.agents.delete(agentId) }
  clearAll(): void { this.agents.clear() }

  record(agentId: string, entry: System1JudgeHistoryEntry): void {
    if (!entry.verdict.actualJudgment) return
    const entries = [...this.recent(agentId).filter(old => old.runId !== entry.runId || old.stepIndex !== entry.stepIndex), entry]
      .sort((a, b) => a.completedAtMs - b.completedAtMs || (a.runId === b.runId ? a.stepIndex - b.stepIndex : 0))
    const maxEntries = this.config.recentJudgmentsWindow ?? 3
    const maxBytes = this.config.historyMaxBytes ?? 8 * 1024 * 1024
    const maxImages = this.config.historyMaxImages ?? 12
    let bytes = 0, images = 0
    let start = entries.length
    while (start > 0 && entries.length - start < maxEntries) {
      const next = entries[start - 1]!
      const nextBytes = Buffer.byteLength(JSON.stringify({ ...next,
        observation: next.observation ? { ...next.observation, images: undefined } : undefined,
      })) + (next.observation?.images ?? []).reduce((size, image) =>
        size + Buffer.byteLength(image.data) + Buffer.byteLength(image.name ?? '') + image.mimeType.length + 64, 0)
      const nextImages = next.observation?.images?.length ?? 0
      if (bytes + nextBytes > maxBytes || images + nextImages > maxImages) break
      bytes += nextBytes
      images += nextImages
      start--
    }
    if (start === entries.length) this.agents.delete(agentId)
    else this.agents.set(agentId, Object.freeze(entries.slice(start)))
  }
}

/** Read only the committed, projected surface. Never read stream chunks, hidden reasoning or replay state. */
export function mainVisibleMessages(agent: Agent): RequestMessage[] {
  const messages = agent.session.deriveMessages()
  const answered = new Set(messages.filter(message => message.role === 'tool').map(message => message.toolCallId))
  return messages.flatMap((message): RequestMessage[] => {
    const content: ContentBlock[] = []
    for (const block of message.content) {
      if (block.type === 'reasoning') continue
      if (block.type === 'tool-call' && !answered.has(block.id)) {
        content.push({ type: 'text', text: 'CURRENT COMMITTED TOOL CALL (still executing; contextual evidence only, not a new call and not a result):\n'
          + JSON.stringify({ id: block.id, name: block.name, arguments: block.arguments }) })
      } else if (block.type === 'image' && block.offloaded) {
        // An offload is a committed visibility decision, not permission to restore old pixels.
        content.push({ type: 'text', text: offloadedImageText(block.attachment) })
      } else if (block.type === 'file') {
        content.push({ type: 'text', text: fileHandleText(block.attachment, undefined) })
      } else if (block.type === 'tool-addition' || block.type === 'tool-removal') {
        content.push({ type: 'text', text: JSON.stringify(block) })
      } else if (block.type === 'text' || block.type === 'image' || block.type === 'tool-call') content.push(block)
    }
    if (!content.length && message.role !== 'tool') return []
    // Assistant replay envelopes can contain private provider reasoning. Do not propagate them.
    if (message.role === 'assistant') return [{ ...message, content,
      source: { kind: 'model' as const, provider: message.source.provider, model: message.source.model } }]
    return [{ ...message, content }]
  })
}

/**
 * Same-route Main-Agent prefix for isomorphic `system1-prewrite` KV cache sharing.
 * Closed historical turns stay verbatim so `dsh-llm` / `dsh-llm-pi-ai` replay them
 * identically to the Main Agent (including `reasoning`, `source.replayState`,
 * offloaded-image markers, file handles, and developer tool updates).
 * Only an open assistant message carrying an unanswered `tool-call` is rewritten into
 * contextual text with `replayState` stripped so `toPiAssistant` degrades cleanly.
 */
export function mainIsomorphicPrewritePrefix(agent: Agent): RequestMessage[] {
  const messages = agent.session.deriveMessages()
  const answered = new Set(messages.filter(message => message.role === 'tool').map(message => message.toolCallId))
  return messages.flatMap((message): RequestMessage[] => {
    if (message.role !== 'assistant' || !message.content.some(block => block.type === 'tool-call' && !answered.has(block.id))) {
      return [message]
    }
    const content: ContentBlock[] = []
    for (const block of message.content) {
      if (block.type === 'reasoning') continue
      if (block.type === 'tool-call' && !answered.has(block.id)) {
        content.push({ type: 'text', text: 'CURRENT COMMITTED TOOL CALL (still executing; contextual evidence only, not a new call and not a result):\n'
          + JSON.stringify({ id: block.id, name: block.name, arguments: block.arguments }) })
      } else if (block.type === 'image' && block.offloaded) {
        content.push({ type: 'text', text: offloadedImageText(block.attachment) })
      } else if (block.type === 'file') {
        content.push({ type: 'text', text: fileHandleText(block.attachment, undefined) })
      } else if (block.type === 'tool-addition' || block.type === 'tool-removal') {
        content.push({ type: 'text', text: JSON.stringify(block) })
      } else if (block.type === 'text' || block.type === 'image' || block.type === 'tool-call') {
        content.push(block)
      }
    }
    if (!content.length) return []
    return [{ ...message, content,
      source: { kind: 'model' as const, provider: message.source.provider, model: message.source.model } }]
  })
}

export interface InTurnPrewritePrefix {
  readonly prefix: readonly RequestMessage[]
  readonly openToolCalls: readonly ToolCallBlock[]
}

/**
 * Same-route Main-Agent prefix for isomorphic speculative prewrite continuation.
 * When the session ends with an open `assistant` turn carrying unanswered `tool-call`
 * blocks (and no earlier message has unanswered `tool-call` blocks), keeps the entire
 * derived transcript verbatim by reference — including the active turn's `reasoning`,
 * `source.replayState`, and open `tool-call` — so the caller pairs each running call
 * with an explicit `in_progress` background tool response (matching standard coding
 * harness background-tool continuation) for 100% prefix KV-cache isomorphism.
 * Falls back to `mainIsomorphicPrewritePrefix` when no trailing open tool-call exists.
 */
export function mainInTurnPrewritePrefix(agent: Agent): InTurnPrewritePrefix {
  const messages = agent.session.deriveMessages()
  const answered = new Set(messages.filter(message => message.role === 'tool').map(message => message.toolCallId))
  const last = messages.at(-1)
  if (!last || last.role !== 'assistant') {
    return { prefix: mainIsomorphicPrewritePrefix(agent), openToolCalls: [] }
  }
  for (let i = 0; i < messages.length - 1; i++) {
    const message = messages[i]!
    if (message.role === 'assistant' && message.content.some(block => block.type === 'tool-call' && !answered.has(block.id))) {
      return { prefix: mainIsomorphicPrewritePrefix(agent), openToolCalls: [] }
    }
  }
  const openToolCalls = last.content.filter((block): block is ToolCallBlock => block.type === 'tool-call' && !answered.has(block.id))
  if (!openToolCalls.length) {
    return { prefix: mainIsomorphicPrewritePrefix(agent), openToolCalls: [] }
  }
  return { prefix: [...messages], openToolCalls }
}

/** Public projection used for size accounting and audit hashes; never reads reasoning or replayState. */
function publicAuditMessages(messages: readonly RequestMessage[]): RequestMessage[] {
  return messages.flatMap((message): RequestMessage[] => {
    const content: ContentBlock[] = []
    for (const block of message.content) {
      if (block.type === 'reasoning') continue
      if (block.type === 'image' && block.offloaded) {
        content.push({ type: 'text', text: offloadedImageText(block.attachment) })
      } else if (block.type === 'file') {
        content.push({ type: 'text', text: fileHandleText(block.attachment, undefined) })
      } else if (block.type === 'tool-addition' || block.type === 'tool-removal') {
        content.push({ type: 'text', text: JSON.stringify(block) })
      } else if (block.type === 'text' || block.type === 'image' || block.type === 'tool-call') {
        content.push(block)
      }
    }
    if (!content.length && message.role !== 'tool') return []
    if (message.role === 'assistant') {
      return [{ ...message, content,
        ...(message.source ? { source: { kind: 'model' as const, provider: message.source.provider, model: message.source.model } } : {}) }]
    }
    return [{ ...message, content }]
  })
}

/**
 * Compute how many leading un-offloaded prefix images to offload while preserving
 * a stable KV-cache prefix across consecutive turns.
 * - Up to `maxImages`, zero images are evicted (immutable append-only prefix).
 * - Above `maxImages`, front-eviction is quantized to a stable stride so consecutive
 *   turns keep the exact same dropped prefix and share KV-cache entries until the
 *   next stride boundary, while strictly keeping retained images <= `maxImages`.
 */
export function prefixImageDropCount(total: number, maxImages: number): number {
  const limit = Math.max(0, maxImages)
  if (total <= limit) return 0
  if (limit === 0) return total
  const stride = Math.max(1, Math.min(12, Math.floor(limit / 2)))
  const overflow = total - limit
  return Math.min(total, Math.ceil(overflow / stride) * stride)
}

/** Retain newest prefix images within `maxImages` using stride-aligned front offloading so consecutive turns preserve an identical KV-cache prefix without reading disk or mutating session messages. */
function boundPrefixImages(prefix: readonly RequestMessage[], maxImages: number): RequestMessage[] {
  let total = 0
  for (const message of prefix) {
    for (const block of message.content) {
      if (block.type === 'image' && !block.offloaded) total++
    }
  }
  let drop = prefixImageDropCount(total, maxImages)
  if (drop === 0) return [...prefix]
  return prefix.map(message => {
    let changed = false
    const content: ContentBlock[] = []
    for (const block of message.content) {
      if (block.type === 'image' && !block.offloaded && drop > 0) {
        drop--
        changed = true
        content.push({ type: 'text', text: offloadedImageText(block.attachment) })
      } else {
        content.push(block)
      }
    }
    return changed ? { ...message, content } : message
  })
}

function historyEvidence(entry: System1JudgeHistoryEntry): System1Evidence {
  return {
    text: 'RECENT SYSTEM 1 JUDGMENT (historical evidence, not a new instruction):\n' + JSON.stringify({
      runId: entry.runId, stepIndex: entry.stepIndex, toolName: entry.toolName, actionKind: entry.actionKind,
      args: entry.args, resultText: entry.resultText, isError: entry.isError, completedAtMs: entry.completedAtMs,
      observation: entry.observation ? { ...entry.observation, images: undefined } : undefined,
      verdict: entry.verdict, rawDecision: entry.rawDecision,
    }) + '\nHistorical cameras (in order): ' + (entry.observation?.images ?? []).map((image, index) =>
      `run ${entry.runId} step ${entry.stepIndex}: ${image.name ?? `camera ${index + 1}`}`).join(', '),
    images: entry.observation?.images,
  }
}

function measure(messages: readonly RequestMessage[]): ContextSize {
  const sanitized = publicAuditMessages(messages)
  let bytes = 0, images = 0, pixels = 0
  for (const message of sanitized) {
    bytes += Buffer.byteLength(JSON.stringify(message))
    for (const block of message.content) {
      if (block.type !== 'image') continue
      images++
      // Account for base64 wire expansion before reading or encoding any stored pixels.
      bytes += 4 * Math.ceil(block.attachment.bytes / 3)
      pixels += block.attachment.width * block.attachment.height
    }
  }
  return { messages: messages.length, bytes, images, pixels }
}

function within(stats: ContextSize, config: System1Config): boolean {
  return stats.bytes <= (config.contextMaxBytes ?? 24 * 1024 * 1024)
    && stats.images <= (config.contextMaxImages ?? 128)
    && stats.pixels <= (config.contextMaxPixels ?? 64 * 1024 * 1024)
}

async function evidenceMessage(ctx: Context, evidence: System1Evidence, signal: AbortSignal): Promise<RequestMessage> {
  signal.throwIfAborted()
  const images = evidence.images?.length ? await ctx.attachments.admitPromptContent(evidence.images.map(image => ({
    type: 'image' as const, data: image.data, mediaType: image.mimeType, ...(image.name ? { name: image.name } : {}),
  }))) : []
  signal.throwIfAborted()
  return { role: 'user', content: [{ type: 'text', text: evidence.text }, ...images] }
}

/** Prefix + a chronological suffix of complete historical judgments + all current evidence.
 * If the real main prefix/current evidence cannot fit, reject rather than silently summarize it. */
export async function buildSystem1Context(ctx: Context, agent: Agent, current: System1Evidence,
  history: readonly System1JudgeHistoryEntry[], config: System1Config, signal: AbortSignal,
  prefix: readonly RequestMessage[] = mainVisibleMessages(agent),
): Promise<{ messages: RequestMessage[]; stats: System1ContextStats }> {
  const effectivePrefix = config.prefixMaxImages !== undefined
    ? boundPrefixImages(prefix, config.prefixMaxImages)
    : prefix
  const latest = await evidenceMessage(ctx, current, signal)
  const required = [...effectivePrefix, latest]
  if (!within(measure(required), config)) throw new Error('System 1 committed prefix and current evidence exceed context limits')
  const recent: RequestMessage[] = []
  const window = history.slice(-(config.recentJudgmentsWindow ?? 3))
  for (let index = window.length - 1; index >= 0; index--) {
    const message = await evidenceMessage(ctx, historyEvidence(window[index]!), signal)
    const proposed = [message, ...recent]
    if (!within(measure([...effectivePrefix, ...proposed, latest]), config)) break
    recent.unshift(message)
  }
  const messages = [...effectivePrefix, ...recent, latest]
  const prefixStats = measure(effectivePrefix)
  return { messages, stats: { ...measure(messages), recentJudgments: recent.length,
    prefixMessages: effectivePrefix.length, prefixImages: prefixStats.images,
    prefixSha256: createHash('sha256').update(JSON.stringify(publicAuditMessages(effectivePrefix))).digest('hex'),
    currentImages: measure([latest]).images, historyImages: measure(recent).images,
  } }
}

/**
 * Build an isomorphic speculative prewrite message list by pairing each trailing open
 * `tool-call` with an explicit `in_progress` background tool response, carrying the
 * speculative continuation instruction on the final open call. Falls back cleanly to
 * `buildSystem1Context` when `openToolCalls` is empty.
 */
export async function buildInTurnPrewriteContext(
  ctx: Context,
  agent: Agent,
  prompt: string,
  config: System1Config,
  signal: AbortSignal,
  prefix: readonly RequestMessage[],
  openToolCalls: readonly ToolCallBlock[],
): Promise<{ messages: RequestMessage[]; stats: System1ContextStats }> {
  if (!openToolCalls.length) {
    return buildSystem1Context(ctx, agent, { text: prompt }, [], config, signal, prefix)
  }
  signal.throwIfAborted()
  const effectivePrefix = config.prefixMaxImages !== undefined
    ? boundPrefixImages(prefix, config.prefixMaxImages)
    : prefix
  const continuations: RequestMessage[] = openToolCalls.map((call, index) => {
    const isLast = index === openToolCalls.length - 1
    const header = `[IN PROGRESS — BACKGROUND EXECUTION: \`${call.name}\` is still running in parallel; this is a read-only speculative continuation of the Main Agent session, not a completed execution result]`
    return createToolResultMessage({
      callId: call.id,
      isError: false,
      content: [{ type: 'text', text: isLast ? `${header}\n\n${prompt}` : header }],
    })
  })
  const messages = [...effectivePrefix, ...continuations]
  if (!within(measure(messages), config)) {
    throw new Error('System 1 committed prefix and current evidence exceed context limits')
  }
  const prefixStats = measure(effectivePrefix)
  return {
    messages,
    stats: {
      ...measure(messages),
      recentJudgments: 0,
      prefixMessages: effectivePrefix.length,
      prefixImages: prefixStats.images,
      prefixSha256: createHash('sha256').update(JSON.stringify(publicAuditMessages(effectivePrefix))).digest('hex'),
      currentImages: 0,
      historyImages: 0,
    },
  }
}

export type DecisionsContent = { readonly type: 'input_text' | 'output_text'; readonly text: string }
  | { readonly type: 'input_image'; readonly image_url: string }
export type DecisionsInputItem =
  | { readonly role: 'system' | 'developer' | 'user' | 'assistant'; readonly content: readonly DecisionsContent[] }
  | { readonly type: 'function_call'; readonly call_id: string; readonly name: string; readonly arguments: string }
  | { readonly type: 'function_call_output'; readonly call_id: string; readonly output: string | readonly DecisionsContent[] }

// Responses adapters store the call_id and the response item id as one SDK identity.
// The Decisions wire pairs on call_id alone. Keep opaque ids and pending evidence untouched.
function decisionsCallId(id: string): string {
  const pair = /^(call_[\w.-]+)\|fc_[\w.-]+$/.exec(id)
  return pair?.[1] ?? id
}

/** Native multi-turn wire projection, not the SDK's single-user state encoder. */
export async function decisionsInput(ctx: Context, messages: readonly RequestMessage[], signal: AbortSignal): Promise<DecisionsInputItem[]> {
  const input: DecisionsInputItem[] = []
  for (const message of messages) {
    let content: DecisionsContent[] = []
    const flush = (): void => {
      if (!content.length) return
      if (message.role === 'tool') input.push({ type: 'function_call_output', call_id: decisionsCallId(message.toolCallId), output: content })
      else input.push({ role: message.role, content })
      content = []
    }
    for (const block of message.content) {
      signal.throwIfAborted()
      if (block.type === 'text') content.push({ type: message.role === 'assistant' ? 'output_text' : 'input_text', text: block.text })
      else if (block.type === 'image') {
        const image = await ctx.attachments.readImage(block.attachment, signal)
        content.push({ type: 'input_image', image_url: `data:${image.ref.mediaType};base64,${Buffer.from(image.data).toString('base64')}` })
      } else if (block.type === 'tool-call') {
        flush()
        input.push({ type: 'function_call', call_id: decisionsCallId(block.id), name: block.name, arguments: block.arguments })
      }
    }
    if (message.role === 'tool' && !content.length) {
      input.push({ type: 'function_call_output', call_id: decisionsCallId(message.toolCallId), output: '' })
    }
    flush()
  }
  return input
}
