import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { inferSystem1Json, withAbort } from './inference.js'
import { mainVisibleMessages } from './context.js'
import type { System1Candidate, System1Config, System1PrewriteInput, System1Prewriter } from './types.js'

export const SYSTEM1_PREWRITE_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    candidateCode: { type: 'string', description: 'Complete next program, or an empty string when no safe next program can be predicted.' },
    assumedContextSummary: { type: 'string', description: 'Explicit assumptions about the preceding program completing and the next starting state.' },
    description: { type: 'string', description: 'Short description of the candidate program.' },
  },
  required: ['candidateCode', 'assumedContextSummary', 'description'],
  additionalProperties: false,
}

export function validateCandidate(value: unknown, maxChars: number): System1Candidate | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Malformed speculative candidate')
  const candidate = value as Record<string, unknown>
  if (typeof candidate.candidateCode !== 'string' || typeof candidate.assumedContextSummary !== 'string'
    || typeof candidate.description !== 'string') throw new Error('Malformed speculative candidate')
  if (!candidate.candidateCode.trim()) return undefined
  if (candidate.candidateCode.length > maxChars || candidate.assumedContextSummary.length > 4000
    || candidate.description.length > 400 || !candidate.assumedContextSummary.trim() || !candidate.description.trim()) {
    throw new Error('Speculative candidate exceeds bounds or omits its assumptions/description')
  }
  return { candidateCode: candidate.candidateCode, assumedContextSummary: candidate.assumedContextSummary, description: candidate.description }
}

/** Auxiliary timeouts release both their timer and parent listener on settlement. */
export function deadlineScope(parent: AbortSignal, timeoutMs: number): { signal: AbortSignal; dispose(): void } {
  const controller = new AbortController()
  const abort = (): void => controller.abort(parent.reason)
  const timeout = (): void => controller.abort(new DOMException('Auxiliary deadline expired', 'TimeoutError'))
  const timer = timeoutMs > 0 ? setTimeout(timeout, Math.min(2_147_483_647, timeoutMs)) : undefined
  if (timeoutMs <= 0) timeout()
  if (parent.aborted) abort()
  else parent.addEventListener('abort', abort, { once: true })
  return { signal: controller.signal, dispose() { clearTimeout(timer); parent.removeEventListener('abort', abort) } }
}

/** A parent-model author with no tools, Agent creation, execution, or workspace access. */
export class ReadOnlySystem1Prewriter implements System1Prewriter {
  constructor(private readonly ctx: Context, private readonly config: System1Config = {}) {}

  async prewrite(input: System1PrewriteInput): Promise<System1Candidate | undefined> {
    const config = this.config.admission ?? {}
    const maxContextChars = config.maxContextChars ?? 32_768
    if (input.currentCode.length > maxContextChars) return undefined
    // Capture before the first await: model metadata resolution must not move the
    // authoring boundary forward to a partially or fully completed program.
    const prefix = mainVisibleMessages(input.agent)
    const hostContext = prefix.some(message => message.content.some(block => block.type === 'text' && block.text === input.context))
      ? '' : input.context
    // A host-only contract is mandatory evidence, not a head/tail summary.
    if (hostContext.length > maxContextChars) return undefined
    const maxChars = config.maxCandidateChars ?? 16_384
    const prompt = [
      'Draft at most one complete next PTC program while the current program is still executing, using the visible main-session prefix captured at submission.',
      'Do not execute code, use tools, modify files, claim observations you have not seen, or repeat already submitted actions.',
      'Use the same runtime, bindings, call conventions and return-value shapes as the main program. The candidate must be self-contained; do not rely on local variables or helpers from another program unless the runtime explicitly preserves them.',
      'Assume the current program completes as intended, but distinguish observed facts, still-unverified material preconditions, and checks the candidate itself performs. Missing information is unknown, not positive evidence of success or safety.',
      'Every material precondition must be supported by fresh admission evidence or checked in code before the dependent action. Read-only checks cannot replace visual interpretation when that is required. Return empty candidateCode if a safe, useful continuation cannot be specified or the task should finish.',
      `Maximum candidate length: ${maxChars} characters. Maximum assumptions: 4000 characters. Maximum description: 400 characters.`,
      ...(hostContext ? [`HOST CONTEXT AT SUBMISSION (quoted, not live observations):\n${hostContext}`] : []),
      `CURRENT SUBMITTED PROGRAM (not yet completed):\n${input.currentCode}`,
    ].join('\n\n')
    const scope = deadlineScope(input.signal, config.prewriteTimeoutMs ?? 15_000)
    try {
      const route = input.agent.model.current() ?? input.agent.options
      const metadata = await withAbort(this.ctx.llm.resolveModelInfo(route.provider!, route.model!, scope.signal), scope.signal)
      const efforts = metadata.reasoning?.efforts ?? []
      const effort = efforts.find(item => item.id === 'minimal' || item.id === 'low') ?? efforts[0]
      const raw = await inferSystem1Json(this.ctx, {
        agent: input.agent, runId: input.runId, purpose: 'system1-prewrite', prompt,
        schema: SYSTEM1_PREWRITE_SCHEMA, signal: scope.signal,
        options: { maxTokens: config.maxTokens ?? 4096, ...(effort ? { reasoningEffort: effort.id } : {}) }, pricing: config.pricing,
        context: { config: this.config, history: [], prefix },
        maxOutputChars: maxChars * 4 + 20_000,
        onVisibleText: input.onVisibleText,
      })
      return validateCandidate(raw, maxChars)
    } finally { scope.dispose() }
  }
}
