import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { inferSystem1Json, withAbort } from './inference.js'
import { mainVisibleMessages } from './context.js'
import type { System1Candidate, System1Config, System1PrewriteInput, System1Prewriter } from './types.js'

export const SYSTEM1_PREWRITE_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    candidateCode: { type: 'string', description: 'Self-contained executable code that includes at least one concrete next physical action primitive (never a read-only inspection-only or finish-only script), or an empty string if no safe physical continuation is justified.' },
    assumedContextSummary: { type: 'string', description: 'Succinct, evidence-relevant preconditions for the next action; distinguish observed facts from unverified conditions.' },
    description: { type: 'string', description: 'Brief description of the next action, not a predicted result.' },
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
      'Draft at most one concise, complete next PTC program for the next safe canonical action while the current program is still executing, using the visible main-session prefix captured at submission.',
      'The host ONLY executes speculative candidates that invoke at least one concrete physical action primitive (such as motion, grasping, manipulation, or navigation) and do not call finish; read-only inspection-only scripts (e.g., pure state/show/perception queries without physical motion) are unconditionally skipped by the host. Therefore, either draft a safe, self-contained next physical action program (optionally with concise runtime precondition checks before acting) or decline cleanly by returning all three fields as empty strings.',
      'Do not execute code, use tools, modify files, invent observations or safety claims, predict results, or repeat already submitted actions.',
      'Use the same runtime, bindings, call conventions and return-value shapes as the main program. The candidate must be self-contained; do not rely on local variables or helpers from another program unless the runtime explicitly preserves them.',
      'In assumedContextSummary, state only succinct, evidence-relevant preconditions for the next action: distinguish observed facts, still-unverified completion of the current program and checks the candidate itself performs. Missing information is unknown, not positive evidence of success or safety. Do not narrate predicted results.',
      'Every material precondition must be supported by fresh admission evidence or checked in code before the dependent action. Read-only checks cannot replace visual interpretation when that is required. If a safe, useful physical continuation cannot be specified or the task should finish, return all three fields as empty strings instead of an explanatory narrative.',
      'Keep description to a brief action label. Use idiomatic executable code with only material checks; avoid repeated context, unnecessary wrappers and verbose commentary. Do not mask errors, fabricate progress or add artificial waits to create overlap.',
      `Maximum candidate length: ${maxChars} characters. Maximum assumptions: 4000 characters. Maximum description: 400 characters.`,
      ...(hostContext ? [`HOST CONTEXT AT SUBMISSION (quoted, not live observations):\n${hostContext}`] : []),
      `CURRENT SUBMITTED PROGRAM (not yet completed):\n${input.currentCode}`,
    ].join('\n\n')
    const scope = deadlineScope(input.signal, config.prewriteTimeoutMs ?? 15_000)
    try {
      const route = input.agent.model.current() ?? input.agent.options
      const metadata = await withAbort(this.ctx.llm.resolveModelInfo(route.provider!, route.model!, scope.signal), scope.signal)
      const efforts = metadata.reasoning?.efforts ?? []
      // Prefer an explicit minimal/low setting: some adapters' "off" omits the wire control and preserves the provider default.
      const effort = efforts.find(item => item.id === 'minimal') ?? efforts.find(item => item.id === 'low') ?? efforts[0]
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
