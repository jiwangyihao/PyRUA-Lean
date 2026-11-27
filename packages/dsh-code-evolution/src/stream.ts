import { createHash } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent, AssistantStreamFrame } from '@deepseek-ai/dsh-agent'
import type { StreamChunk, ToolCallBlock } from '@deepseek-ai/dsh-llm/types'
import type { EvolutionFlight } from './planner.js'
import { parseDeclarativeCodeBlock } from './parser.js'
import { original } from './identity.js'
import { StreamingArgumentDecoder } from './stream-json.js'
import { StreamingDeclarationParser } from './stream-parser.js'
import type { DeclareFunctionRequest, ImproveFunctionRequest, RepoLanguage, SpeculativeEvolutionStream } from './types.js'

export type StreamingEvolutionFlight = Pick<EvolutionFlight,
  'addDeclarations' | 'addImprovements' | 'updateContext' | 'abort' | 'drain' | 'finalize'>
type SessionEvent = Parameters<Agent['session']['deriveEventMessage']>[0]
type StartFrame = Extract<AssistantStreamFrame, { type: 'start' }>

export interface StreamingCodeEvolutionOptions<Flight extends StreamingEvolutionFlight = EvolutionFlight> {
  readonly language: RepoLanguage
  readonly rootToolName?: string
  readonly strictImproveContract?: boolean
  readonly createFlight: (agent: Agent, signal: AbortSignal) => Flight
  readonly maxArgumentChars?: number
  /** Public visible text and declaration specs only, including context labels. */
  readonly maxContextChars?: number
  readonly maxBlocks?: number
  readonly maxSnippetChars?: number
}

export interface StreamingFlightLease<Flight extends StreamingEvolutionFlight = EvolutionFlight> {
  readonly flight: Flight
  /** Release the executor signal bridge after resolution succeeds or fails. */
  release(): void
}

interface StreamBlock<Flight extends StreamingEvolutionFlight> {
  readonly index: number
  kind: 'tool' | 'text' | 'other'
  id?: string
  name?: string
  closed: boolean
  disabled: boolean
  pending: string[]
  pendingSize: number
  decoder?: StreamingArgumentDecoder
  parser?: StreamingDeclarationParser
  flight?: Flight
  controller?: AbortController
  binding?: string
  finalId?: string
  taken?: boolean
  releaseSignal?: () => void
  readonly declarations: Map<string, DeclareFunctionRequest>
  readonly improvements: Map<string, ImproveFunctionRequest>
}

interface Attempt<Flight extends StreamingEvolutionFlight> {
  readonly agent: Agent
  readonly start: StartFrame
  readonly blocks: Map<number, StreamBlock<Flight>>
  readonly calls: Map<string, StreamBlock<Flight>>
  nextIndex: number
  ended: boolean
  visibleText: string
  commit?: { seq: number; calls: readonly ToolCallBlock[]; interrupted: boolean }
}

interface SpeculativeEntry<Flight extends StreamingEvolutionFlight> {
  readonly agent: Agent
  readonly callId: string
  readonly attempt: Attempt<Flight>
  boundBlock?: StreamBlock<Flight>
  completed: boolean
  taken: boolean
  aborted: boolean
}

/**
 * Speculation is read/generate-only. A flight becomes available to the executor
 * only after a matching durable assistant message, committed end frame, exact
 * agent-object identity, final call id and complete evolution-argument binding.
 * Speculative prewrite flights live in a separate table keyed by callId so they
 * never collide with or cancel the main agent's own streaming attempt.
 * No tools/execute hook, mutable tool arguments, or simulation calls live here.
 */
export class StreamingCodeEvolutionSession<Flight extends StreamingEvolutionFlight = EvolutionFlight> {
  private readonly attempts = new Map<Agent, Attempt<Flight>>()
  private readonly speculative = new Map<string, SpeculativeEntry<Flight>>()
  private readonly latestRevision = new WeakMap<Agent, number>()
  private readonly disposedAgents = new WeakSet<Agent>()
  private stopped = false
  private readonly draining = new Set<Promise<void>>()
  private readonly rootToolName: string
  private readonly maxArgumentChars: number
  private readonly maxContextChars: number
  private readonly maxBlocks: number

  constructor(private readonly options: StreamingCodeEvolutionOptions<Flight>) {
    this.rootToolName = options.rootToolName ?? 'run_code'
    this.maxArgumentChars = options.maxArgumentChars ?? 2 * 1024 * 1024
    this.maxContextChars = options.maxContextChars ?? 2000
    if (!Number.isSafeInteger(this.maxContextChars) || this.maxContextChars < 0) throw new RangeError('Public intent character budget must be a non-negative integer')
    this.maxBlocks = options.maxBlocks ?? 128
  }

  attachScope(scope: Context): () => void {
    const agents = new Set<Agent>()
    const disposers = [
      scope.on('agent/assistant-stream', ({ agent, frame }) => {
        agents.add(original(agent))
        this.handleFrame(agent, frame)
      }),
      scope.on('session/event', (session, event) => this.handleSessionEvent(session, event)),
      scope.on('agent/error', ({ agent, turn, step, error }) => {
        const attempt = this.attempts.get(original(agent))
        if (attempt?.start.turn === turn && attempt.start.step === step) this.abortAgent(agent, error)
      }),
      scope.on('agent/disposed', ({ agent }) => {
        this.disposedAgents.add(original(agent))
        this.abortAgent(agent, new Error('Agent disposed'))
        this.abortSpeculativeForAgent(agent, new Error('Agent disposed'))
        agents.delete(original(agent))
      }),
    ]
    return () => {
      for (const dispose of disposers) dispose()
      for (const agent of agents) {
        this.abortAgent(agent, new Error('Streaming scope disposed'))
        this.abortSpeculativeForAgent(agent, new Error('Streaming scope disposed'))
      }
      agents.clear()
    }
  }

  /**
   * Open an isolated speculative pre-compilation stream for a prewriter callId.
   * Never touches the main agent's live attempt table; aborts cleanly on denial or loss.
   */
  beginSpeculative(agent: Agent, callId: string): SpeculativeEvolutionStream {
    const identity = original(agent)
    if (this.stopped || !callId || this.disposedAgents.has(identity)) {
      return { push() {}, complete() {}, abort() {} }
    }
    if (this.speculative.has(callId)) this.abortSpeculative(callId, new Error('Speculative stream superseded'))
    const attempt: Attempt<Flight> = {
      agent,
      start: { type: 'start', attemptId: callId as StartFrame['attemptId'], revision: 0, turn: 0, step: 0 },
      nextIndex: 0,
      ended: false,
      visibleText: '',
      blocks: new Map(),
      calls: new Map(),
    }
    const entry: SpeculativeEntry<Flight> = {
      agent: identity,
      callId,
      attempt,
      completed: false,
      taken: false,
      aborted: false,
    }
    this.speculative.set(callId, entry)
    return {
      push: chunk => {
        if (entry.aborted || entry.completed || this.stopped || this.disposedAgents.has(identity)) return
        try {
          if (chunk.type === 'finish') {
            if (chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted') {
              this.abortSpeculative(callId, new Error(`Speculative stream finished: ${chunk.reason.kind}`))
            }
            return
          }
          this.chunk(entry.attempt, chunk, true)
        } catch (error) {
          this.abortSpeculative(callId, error)
        }
      },
      complete: args => {
        if (entry.aborted || entry.completed) return
        const expectedBinding = evolutionArgumentsBinding(args)
        if (!expectedBinding) {
          this.abortSpeculative(callId, new Error('Invalid speculative arguments'))
          return
        }
        const candidates = [...entry.attempt.blocks.values()].filter(block =>
          !block.disabled && block.kind === 'tool' && block.name === this.rootToolName)
        if (candidates.length !== 1) {
          this.abortSpeculative(callId, new Error('Speculative stream has no unique root tool block'))
          return
        }
        const block = candidates[0]!
        if (!block.flight) {
          this.abortSpeculative(callId, new Error('Speculative stream declared no evolution tasks'))
          return
        }
        if (!block.binding) {
          this.completeBlock(entry.attempt, block, {
            type: 'tool-call',
            id: callId as ToolCallBlock['id'],
            name: this.rootToolName,
            arguments: JSON.stringify(args),
          })
        }
        if (block.disabled || !block.flight || block.binding !== expectedBinding) {
          this.abortSpeculative(callId, new Error('Speculative arguments binding mismatch'))
          return
        }
        entry.completed = true
        entry.boundBlock = block
        for (const other of entry.attempt.blocks.values()) {
          if (other !== block) this.cancelBlock(other, new Error('Unused speculative block'))
        }
      },
      abort: reason => {
        this.abortSpeculative(callId, reason ?? new Error('Speculative stream aborted'))
      },
    }
  }

  abortSpeculative(callId: string, reason: unknown = new Error('Speculative stream aborted')): void {
    const entry = this.speculative.get(callId)
    if (!entry) return
    this.speculative.delete(callId)
    entry.aborted = true
    for (const block of entry.attempt.blocks.values()) {
      if (!block.taken) this.cancelBlock(block, reason)
    }
    entry.attempt.blocks.clear()
    entry.attempt.calls.clear()
  }

  private abortSpeculativeForAgent(agent: Agent, reason: unknown): void {
    const identity = original(agent)
    for (const [callId, entry] of [...this.speculative.entries()]) {
      if (entry.agent === identity) this.abortSpeculative(callId, reason)
    }
  }

  private hasReadySpeculative(agent: Agent, callId: string): boolean {
    const entry = this.speculative.get(callId)
    return !!entry && entry.completed && !entry.aborted && !entry.taken && entry.agent === original(agent) && !!entry.boundBlock?.flight
  }

  handleFrame(agent: Agent, frame: AssistantStreamFrame): void {
    const identity = original(agent)
    if (this.stopped || this.disposedAgents.has(identity)) return
    // DSH increments revision for every frame, not once per attempt.
    if (frame.revision <= (this.latestRevision.get(identity) ?? 0)) return
    if (frame.type === 'start') {
      this.latestRevision.set(identity, frame.revision)
      this.abortAgent(agent, new Error('Assistant attempt superseded'))
      this.attempts.set(identity, {
        agent, start: frame, nextIndex: 0, ended: false, visibleText: '', blocks: new Map(), calls: new Map(),
      })
      return
    }
    const attempt = this.attempts.get(identity)
    if (!attempt || attempt.ended || frame.attemptId !== attempt.start.attemptId) return
    this.latestRevision.set(identity, frame.revision)
    if (frame.index < attempt.nextIndex) return // Duplicate/late publication, never replay deltas.
    if (frame.index !== attempt.nextIndex) {
      this.abortAgent(agent, new Error('Assistant stream has a missing frame'))
      return
    }
    if (frame.type === 'end') {
      attempt.ended = true
      if (frame.outcome.kind !== 'committed' || frame.outcome.eventType !== 'assistant/message'
        || !attempt.commit || attempt.commit.seq !== frame.outcome.seq || attempt.commit.interrupted) {
        this.abortAgent(agent, new Error('Assistant attempt did not commit executable calls'))
        return
      }
      this.bindCommittedCalls(attempt)
      return
    }
    attempt.nextIndex++
    try {
      this.chunk(attempt, frame.chunk)
    } catch (error) {
      this.abortAgent(agent, error)
    }
  }

  /** Observe commits instead of using deprecated synchronous Session log reads. */
  handleSessionEvent(session: Agent['session'], event: SessionEvent): void {
    if (event.type !== 'assistant/message') return
    const identity = original(session)
    for (const attempt of this.attempts.values()) {
      if (attempt.ended || original(attempt.agent.session) !== identity
        || event.data.turn !== attempt.start.turn || event.data.step !== attempt.start.step) continue
      attempt.commit = {
        seq: event.seq,
        interrupted: event.data.interrupted === true,
        calls: event.data.message.content.filter((block): block is ToolCallBlock => block.type === 'tool-call'),
      }
    }
  }

  /**
   * A mismatched or absent stream returns undefined for the ordinary full-parser
   * path. A lease is single-use, and retains cancellation until the caller's
   * finally block releases it. Never pass assembled/replaced code to this method.
   */
  take(agent: Agent, callId: string | undefined, args: unknown, signal: AbortSignal): StreamingFlightLease<Flight> | undefined {
    if (!callId) return undefined
    const identity = original(agent)
    const attempt = this.attempts.get(identity)
    const attemptBlock = attempt?.ended ? attempt.calls.get(callId) : undefined
    if (attemptBlock && !attemptBlock.taken && !attemptBlock.disabled && attemptBlock.flight) {
      attempt!.calls.delete(callId)
      if (attemptBlock.binding !== evolutionArgumentsBinding(args) || signal.aborted) {
        this.cancelBlock(attemptBlock, signal.aborted ? signal.reason : new Error('Committed tool arguments changed before execution'))
        return undefined
      }
      attemptBlock.taken = true
      const abort = () => this.cancelBlock(attemptBlock, signal.reason)
      signal.addEventListener('abort', abort, { once: true })
      attemptBlock.releaseSignal = () => signal.removeEventListener('abort', abort)
      let released = false
      return {
        flight: attemptBlock.flight,
        release: () => {
          if (released) return
          released = true
          attemptBlock.releaseSignal?.()
          attemptBlock.releaseSignal = undefined
          attempt!.blocks.delete(attemptBlock.index)
          if (!attempt!.blocks.size && this.attempts.get(identity) === attempt) this.attempts.delete(identity)
        },
      }
    }
    const spec = this.speculative.get(callId)
    const specBlock = spec?.completed && !spec.aborted && !spec.taken && spec.agent === identity ? spec.boundBlock : undefined
    if (!spec || !specBlock || specBlock.taken || specBlock.disabled || !specBlock.flight) return undefined
    this.speculative.delete(callId)
    if (specBlock.binding !== evolutionArgumentsBinding(args) || signal.aborted) {
      this.cancelBlock(specBlock, signal.aborted ? signal.reason : new Error('Speculative tool arguments changed before execution'))
      return undefined
    }
    spec.taken = true
    specBlock.taken = true
    const abort = () => this.cancelBlock(specBlock, signal.reason)
    signal.addEventListener('abort', abort, { once: true })
    specBlock.releaseSignal = () => signal.removeEventListener('abort', abort)
    let released = false
    return {
      flight: specBlock.flight,
      release: () => {
        if (released) return
        released = true
        specBlock.releaseSignal?.()
        specBlock.releaseSignal = undefined
        spec.attempt.blocks.delete(specBlock.index)
      },
    }
  }

  abortAgent(agent: Agent, reason: unknown = new Error('Assistant stream aborted')): void {
    const identity = original(agent)
    const attempt = this.attempts.get(identity)
    if (!attempt) return
    this.attempts.delete(identity)
    for (const block of attempt.blocks.values()) this.cancelBlock(block, reason)
    attempt.blocks.clear()
    attempt.calls.clear()
  }

  dispose(): void {
    this.stopped = true
    for (const agent of this.attempts.keys()) this.abortAgent(agent, new Error('Streaming evolution disposed'))
    for (const callId of [...this.speculative.keys()]) this.abortSpeculative(callId, new Error('Streaming evolution disposed'))
  }

  /** Wait for cancellation/drain work; this method never publishes modules. */
  async drain(): Promise<void> {
    while (this.draining.size) await Promise.all(this.draining)
  }

  private block(attempt: Attempt<Flight>, index: number, kind: StreamBlock<Flight>['kind']): StreamBlock<Flight> {
    let block = attempt.blocks.get(index)
    if (block) return block
    if (attempt.blocks.size >= this.maxBlocks) throw new Error('Assistant stream block limit exceeded')
    block = {
      index, kind, closed: false, disabled: false, pending: [], pendingSize: 0,
      declarations: new Map(), improvements: new Map(),
    }
    attempt.blocks.set(index, block)
    return block
  }

  private chunk(attempt: Attempt<Flight>, chunk: StreamChunk, speculative = false): void {
    if (chunk.type === 'finish') {
      if (!speculative && (chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted')) {
        this.abortAgent(attempt.agent, new Error(`Assistant stream finished: ${chunk.reason.kind}`))
      }
      return
    }
    // Never access reasoning payloads, even when there is no visible text.
    if (chunk.type === 'usage' || chunk.type === 'reasoning-delta') return
    if (chunk.type === 'block-start') {
      this.block(attempt, chunk.index, chunk.blockType === 'tool-call' ? 'tool' : chunk.blockType === 'text' ? 'text' : 'other')
      return
    }
    if (chunk.type === 'text-delta') {
      const block = this.block(attempt, chunk.index, 'text')
      if (block.closed || block.kind !== 'text') return
      block.pendingSize += chunk.text.length
      if (this.maxContextChars) attempt.visibleText = (attempt.visibleText + chunk.text).slice(-this.maxContextChars)
      return
    }
    if (chunk.type === 'tool-call-delta') {
      const block = this.block(attempt, chunk.index, 'tool')
      if (block.closed || block.disabled || block.kind !== 'tool') return
      if (!speculative && chunk.id && this.hasReadySpeculative(attempt.agent, chunk.id)) {
        // Race-won speculative calls already have a pre-warmed flight under this callId.
        block.disabled = true
        return
      }
      block.id = chunk.id
      if (chunk.name) {
        if (block.name && block.name !== chunk.name) {
          this.cancelBlock(block, new Error('Tool name changed during streaming'))
          return
        }
        block.name = chunk.name
      }
      if (block.name && block.name !== this.rootToolName) {
        block.pending = []
        block.pendingSize = 0
        return
      }
      try {
        if (block.name === this.rootToolName) {
          this.initialize(attempt, block)
          block.decoder!.push(chunk.argumentsDelta)
        } else {
          block.pendingSize += chunk.argumentsDelta.length
          if (block.pendingSize > this.maxArgumentChars) throw new Error('Unnamed tool arguments exceed the character limit')
          if (chunk.argumentsDelta) block.pending.push(chunk.argumentsDelta)
        }
      } catch (error) {
        this.cancelBlock(block, error)
      }
      return
    }
    if (chunk.type === 'block-end') {
      const block = this.block(attempt, chunk.index, chunk.block.type === 'tool-call' ? 'tool' : chunk.block.type === 'text' ? 'text' : 'other')
      if (block.closed) return
      block.closed = true
      if (chunk.block.type === 'text' && !block.pendingSize && this.maxContextChars) {
        attempt.visibleText = (attempt.visibleText + chunk.block.text).slice(-this.maxContextChars)
      }
      if (!speculative && chunk.block.type === 'tool-call' && this.hasReadySpeculative(attempt.agent, chunk.block.id)) {
        block.disabled = true
        return
      }
      if (chunk.block.type !== 'tool-call' || chunk.block.name !== this.rootToolName) {
        this.cancelBlock(block, new Error('Stream block is not the root tool'))
        return
      }
      this.completeBlock(attempt, block, chunk.block)
    }
  }

  private initialize(attempt: Attempt<Flight>, block: StreamBlock<Flight>): void {
    if (block.decoder) return
    block.name = this.rootToolName
    block.controller = new AbortController()
    block.parser = new StreamingDeclarationParser(this.options.language, {
      declarations: items => this.declarations(attempt, block, items),
      improvements: items => this.improvements(attempt, block, items),
    }, this.options.strictImproveContract, this.options.maxSnippetChars)
    block.decoder = new StreamingArgumentDecoder({
      code: text => block.parser!.push(text),
      codeEnd: () => block.parser!.finish(),
      declaration: item => this.declarations(attempt, block, [item]),
      improvement: item => this.improvements(attempt, block, [item]),
    }, this.maxArgumentChars)
    for (const part of block.pending) block.decoder.push(part)
    block.pending = []
    block.pendingSize = 0
  }

  private flight(attempt: Attempt<Flight>, block: StreamBlock<Flight>): Flight {
    return block.flight ??= this.options.createFlight(attempt.agent, block.controller!.signal)
  }

  private declarations(attempt: Attempt<Flight>, block: StreamBlock<Flight>, items: readonly DeclareFunctionRequest[]): void {
    const fresh: DeclareFunctionRequest[] = []
    for (const item of items) {
      const key = JSON.stringify([item.modulePath ?? null, item.name])
      const previous = block.declarations.get(key)
      if (previous) {
        if (canonicalJson(previous) !== canonicalJson(item)) throw new Error('Conflicting duplicate streamed declaration')
        continue
      }
      block.declarations.set(key, item)
      fresh.push(item)
    }
    if (fresh.length) this.flight(attempt, block).addDeclarations(fresh, this.context(attempt, block))
  }

  private improvements(attempt: Attempt<Flight>, block: StreamBlock<Flight>, items: readonly ImproveFunctionRequest[]): void {
    const fresh: ImproveFunctionRequest[] = []
    for (const item of items) {
      const key = JSON.stringify([item.target, item.guidance])
      const previous = block.improvements.get(key)
      if (previous) {
        if (canonicalJson(previous) !== canonicalJson(item)) throw new Error('Conflicting duplicate streamed improvement')
        continue
      }
      block.improvements.set(key, item)
      fresh.push(item)
    }
    if (fresh.length) this.flight(attempt, block).addImprovements(fresh, this.context(attempt, block))
  }

  private context(attempt: Attempt<Flight>, block: StreamBlock<Flight>): string {
    if (!this.maxContextChars) return ''
    const textLabel = 'Current visible public intent:'
    const declarationLabel = 'Current public declarations and improvement guidance (excerpts):'
    const visible = attempt.visibleText.trim()
    const text = visible || '(No visible text; use the declarations below.)'
    const available = Math.max(0, this.maxContextChars - textLabel.length - declarationLabel.length - 3)
    const textBudget = Math.min(text.length, visible ? Math.ceil(available / 2) : available)
    const declarationBudget = available - textBudget
    let declarations = ''
    if (declarationBudget) {
      const append = (signature: string, spec: string): void => {
        const publicSpec = spec.slice(0, declarationBudget).split('\n', 3).join('\n')
        const entry = `${signature}\n${publicSpec}`.slice(0, declarationBudget)
        declarations = (declarations + (declarations ? '\n' : '') + entry).slice(-declarationBudget)
      }
      for (const item of block.declarations.values()) append(item.signature, item.spec)
      for (const item of block.improvements.values()) append(`${item.target}: ${item.targetSignature ?? '(existing signature)'}`, item.guidance)
    }
    return [textLabel, textBudget ? text.slice(-textBudget) : '', declarationLabel, declarations].join('\n').slice(0, this.maxContextChars)
  }

  private completeBlock(attempt: Attempt<Flight>, block: StreamBlock<Flight>, call: ToolCallBlock): void {
    if (block.disabled) return
    try {
      if (block.name && block.name !== call.name) throw new Error('Final tool name differs from the streamed name')
      this.initialize(attempt, block)
      const args = block.decoder!.finish(call.arguments)
      const binding = evolutionArgumentsBinding(args)
      if (!binding) throw new Error('Final root call has no valid code arguments')
      if (block.binding && block.binding !== binding) throw new Error('Final root arguments differ from the streamed arguments')
      if (!block.binding && block.flight) {
        const parsed = parseDeclarativeCodeBlock(this.options.language, args.code!, {
          declare: args.declare, improve: args.improve,
        }, { strictImproveContract: this.options.strictImproveContract })
        const declarations = new Set(parsed.declarations.map(item => canonicalJson(item)))
        const improvements = new Set(parsed.improvements.map(item => canonicalJson(item)))
        for (const declaration of block.declarations.values()) {
          if (!declarations.has(canonicalJson(declaration))) {
            throw new Error('A streamed declaration changed in the complete code block')
          }
        }
        for (const improvement of block.improvements.values()) {
          if (!improvements.has(canonicalJson(improvement))) {
            throw new Error('A streamed improvement changed in the complete code block')
          }
        }
      }
      block.binding = binding
      block.finalId = call.id
      block.name = call.name
      block.flight?.updateContext(this.context(attempt, block))
    } catch (error) {
      this.cancelBlock(block, error)
    }
  }

  private bindCommittedCalls(attempt: Attempt<Flight>): void {
    const calls = attempt.commit!.calls
    const idCounts = new Map<string, number>()
    for (const call of calls) idCounts.set(call.id, (idCounts.get(call.id) ?? 0) + 1)
    const used = new Set<StreamBlock<Flight>>()
    for (const call of calls) {
      if (call.name !== this.rootToolName || idCounts.get(call.id) !== 1 || call.arguments.length > this.maxArgumentChars) continue
      let candidates = [...attempt.blocks.values()].filter(block => !block.disabled && block.kind === 'tool'
        && !used.has(block) && (block.finalId ?? block.id) === call.id)
      if (!candidates.length) {
        // Some adapters replace provisional ids. Only an unambiguous complete
        // argument match can reconnect such a block to its committed identity.
        const eligible = [...attempt.blocks.values()].filter(block => !block.disabled && block.kind === 'tool'
          && !used.has(block) && block.binding !== undefined && block.flight !== undefined)
        if (!eligible.length) continue
        let binding: string | undefined
        try { binding = evolutionArgumentsBinding(JSON.parse(call.arguments)) } catch { /* full-parser fallback */ }
        if (binding) candidates = eligible.filter(block => block.binding === binding)
      }
      if (candidates.length !== 1) continue
      const block = candidates[0]!
      this.completeBlock(attempt, block, call)
      if (!block.disabled && block.flight) {
        used.add(block)
        attempt.calls.set(call.id, block)
      }
    }
    for (const block of attempt.blocks.values()) {
      if (!used.has(block)) this.cancelBlock(block, new Error('Speculative call is absent from the committed assistant message'))
    }
  }

  private cancelBlock(block: StreamBlock<Flight>, reason: unknown): void {
    if (block.disabled) return
    block.disabled = true
    block.releaseSignal?.()
    block.releaseSignal = undefined
    block.pending = []
    block.controller?.abort(reason)
    if (!block.flight) return
    block.flight.abort(reason)
    const draining = Promise.resolve().then(() => block.flight!.drain()).catch(() => {})
    this.draining.add(draining)
    void draining.then(() => this.draining.delete(draining))
  }
}

/** Hash all evolution-relevant arguments, including complete structured items. */
export function evolutionArgumentsBinding(args: unknown): string | undefined {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return undefined
  const value = args as { code?: unknown; declare?: unknown; improve?: unknown }
  if (typeof value.code !== 'string' || (value.declare !== undefined && !Array.isArray(value.declare))
    || (value.improve !== undefined && !Array.isArray(value.improve))) return undefined
  try {
    return createHash('sha256').update(canonicalJson({ code: value.code, declare: value.declare ?? [], improve: value.improve ?? [] })).digest('hex')
  } catch {
    return undefined
  }
}

function canonicalJson(value: unknown, depth = 0): string {
  if (depth > 64) throw new Error('Evolution arguments are too deeply nested')
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return JSON.stringify(value)
  if (typeof value === 'number' && Number.isFinite(value)) return JSON.stringify(value)
  if (Array.isArray(value)) return `[${value.map(item => canonicalJson(item, depth + 1)).join(',')}]`
  if (value && typeof value === 'object') {
    const entries = Object.entries(value).filter(([, item]) => item !== undefined).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    return `{${entries.map(([key, item]) => `${JSON.stringify(key)}:${canonicalJson(item, depth + 1)}`).join(',')}}`
  }
  throw new Error('Evolution arguments must be lossless JSON')
}
