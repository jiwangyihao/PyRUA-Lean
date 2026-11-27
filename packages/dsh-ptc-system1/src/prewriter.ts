import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { inferSystem1Json, withAbort } from './inference.js'
import { mainVisibleMessages } from './context.js'
import type { System1Candidate, System1Config, System1PrewriteInput, System1Prewriter } from './types.js'

export const SYSTEM1_PREWRITE_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    candidateCode: { type: 'string', description: 'Self-contained executable code that includes at least one concrete next physical action primitive (never a read-only inspection-only or finish-only script), or an empty string if no safe physical continuation is justified.' },
    assumedContextSummary: { type: 'string', description: 'Minimal 1-line factual guard note (<= 1 sentence) naming only the inline runtime checks or entry condition of candidateCode; do not summarize prior context or demand unobservable visual proofs.' },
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
      'Draft one concise, self-contained next PTC program for the next safe canonical physical action while the current program is still executing, using the visible main-session prefix captured at submission.',
      'The host ONLY executes speculative candidates that invoke at least one concrete physical action primitive (such as motion, grasping, manipulation, or navigation) and do not call finish; read-only inspection-only scripts are unconditionally skipped by the host.',
      'IMPORTANT: Before your candidate ever executes, the System 1 admission judge will inspect the fresh post-action measured state and camera views after the current program finishes, and will safely deny the candidate if the visual or measured outcome does not match its starting preconditions. Every material precondition must be supported by fresh admission evidence or checked in code before the dependent action—do NOT decline merely because the current program has not finished yet or because visual verification happens at admission!',
      'Proactively draft a short, single-step, guard-checked physical continuation whenever the current program has a clear, natural next step whose target or direction is already localized/known from the visible context—for example: (1) closing the gripper after an open-gripper approach to a localized grasp pose (guarded on proximity within ~0.02-0.03 m and open fingers); (2) a short, low-speed verification lift or pull (e.g. 0.05-0.08 m, small step_clip) after a grasp/handle closure (guarded on proximity and non-empty intermediate finger opening); (3) raising to clearance height or moving to the next already-localized safe waypoint after a confirmed step (guarded on current pose/opening); (4) retreating vertically after a placement release or tabletop push (guarded on endpoint proximity and !s.success).',
      'If no safe, useful physical continuation can be specified—such as when the next target has not been localized yet, when the current program is pure exploratory perception/base repositioning without a known next waypoint, when the task should finish, or when an unresolved failure makes any next motion arbitrary—return all three fields as empty strings instead of an explanatory narrative.',
      'Do not execute code, use tools, modify files, invent observations or safety claims, predict results, or repeat already submitted actions. Use the same runtime, bindings, call conventions and return-value shapes as the main program; the candidate must be self-contained and must not rely on local variables or helpers from another program unless the runtime explicitly preserves them.',
      'When documented workspace or catalog evolved skill modules (such as `./skills/...` or listed repository functions) are available in the visible context, concisely call them directly using their documented signature instead of rewriting raw primitive sequences from scratch.',
      'For a documented iterative policy or skill macro, distinguish a further bounded invocation from replaying an already completed goal. If the visible contract and current program establish that the macro performs partial progress toward the same unfinished task, a candidate may request one further bounded invocation using the same documented task instruction, with live completion, terminal-state and failure guards supported by that API. Do not assume the predecessor succeeded, released an object or reached a waypoint; the independent admission judge must still verify fresh state and views. Prefer this contract-supported continuation over inventing low-level geometry from a predicted macro outcome. If safe resumption is not established by the visible contract and context, decline.',
      'Keep description to a brief action label. Use concise, idiomatic executable code (~5-15 lines) with realistic runtime guards (matching primitive tolerances, e.g. 0.02-0.03 m rather than razor-thin 0.012 m), execute one bounded physical step, then read `tools.state({})` and capture fresh camera view(s); avoid repeated context, unnecessary wrappers and verbose commentary. Do not mask errors, fabricate progress or add artificial waits to create overlap.',
      'In assumedContextSummary, write ONLY a minimal 1-line factual guard note (at most one short sentence) naming the concrete inline runtime checks or entry condition of candidateCode (e.g., reached waypoint proximity, expected gripper opening band, and active unfinished episode). Do NOT summarize prior context—the independent admission judge already receives the exact same committed main-session conversation context, completed predecessor run, fresh post-state, and live camera views—and do NOT demand unprovable negative visual guarantees from occluded views (such as clear space beneath a held object or zero tipping/interference). Missing information is unknown, not positive evidence of success or safety. Do not narrate predicted results or add alarming caveats about prior unrelated retries.',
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
      let producedVisible = false
      const callPrewrite = (reasoningEffort: typeof route.reasoningEffort) => inferSystem1Json(this.ctx, {
        agent: input.agent, runId: input.runId, purpose: 'system1-prewrite', prompt,
        schema: SYSTEM1_PREWRITE_SCHEMA, signal: scope.signal,
        options: { maxTokens: config.maxTokens ?? 4096, ...(reasoningEffort ? { reasoningEffort } : {}) }, pricing: config.pricing,
        context: { config: this.config, history: [], prefix },
        maxOutputChars: maxChars * 4 + 20_000,
        onVisibleText: chars => {
          producedVisible = true
          input.onVisibleText?.(chars)
        },
      })
      let raw: unknown
      try {
        raw = await callPrewrite(effort?.id as typeof route.reasoningEffort)
      } catch (error) {
        const fallback = route.reasoningEffort
        // If a gateway enforces the main route's reasoning effort (e.g., high-only) before any tokens stream, retry once with the route effort.
        if (scope.signal.aborted || producedVisible || !fallback || fallback === effort?.id) throw error
        raw = await callPrewrite(fallback)
      }
      return validateCandidate(raw, maxChars)
    } finally { scope.dispose() }
  }
}
