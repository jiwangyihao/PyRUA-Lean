import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { inferSystem1Json, withAbort } from './inference.js'
import type { System1AdmissionConfig, System1Candidate, System1PrewriteInput, System1Prewriter } from './types.js'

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
  constructor(private readonly ctx: Context, private readonly config: System1AdmissionConfig = {}) {}

  async prewrite(input: System1PrewriteInput): Promise<System1Candidate | undefined> {
    const maxContextChars = this.config.maxContextChars ?? 32_768
    if (input.currentCode.length > maxContextChars) return undefined
    const maxChars = this.config.maxCandidateChars ?? 16_384
    const prompt = [
      'Draft at most one complete next PTC program while the current program is still executing.',
      'Do not execute code, use tools, modify files, claim observations you have not seen, or repeat already submitted actions.',
      'Assume the current program completes as intended, but state every material assumption for an independent admission judge.',
      'Use only the language and bindings visible in the supplied task/interface context. Return empty candidateCode if the next action cannot be predicted safely or the task should finish.',
      `Maximum candidate length: ${maxChars} characters. Maximum assumptions: 4000 characters. Maximum description: 400 characters.`,
      `CONTEXT AT SUBMISSION (quoted, not live observations):\n${input.context.slice(0, maxContextChars)}`,
      `CURRENT SUBMITTED PROGRAM (not yet completed):\n${input.currentCode}`,
    ].join('\n\n')
    const scope = deadlineScope(input.signal, this.config.prewriteTimeoutMs ?? 15_000)
    try {
      const route = input.agent.model.current() ?? input.agent.options
      const metadata = await withAbort(this.ctx.llm.resolveModelInfo(route.provider!, route.model!, scope.signal), scope.signal)
      const efforts = metadata.reasoning?.efforts ?? []
      const effort = efforts.find(item => item.id === 'minimal' || item.id === 'low') ?? efforts[0]
      const raw = await inferSystem1Json(this.ctx, {
        agent: input.agent, runId: input.runId, purpose: 'system1-prewrite', prompt,
        schema: SYSTEM1_PREWRITE_SCHEMA, signal: scope.signal,
        options: { maxTokens: this.config.maxTokens ?? 4096, ...(effort ? { reasoningEffort: effort.id } : {}) }, pricing: this.config.pricing,
        maxOutputChars: maxChars * 4 + 20_000,
      })
      return validateCandidate(raw, maxChars)
    } finally { scope.dispose() }
  }
}
